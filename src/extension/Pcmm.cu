#include "extension/Pcmm.h"
#include "core/Context.h"
#include "core/Container.h"
#include "extension/StcFirst.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <climits>

namespace cheddar {
namespace {
void Check(cublasStatus_t status, const char *what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(what);
}
void CheckCuda(cudaError_t status, const char *what) {
  if (status != cudaSuccess) throw std::runtime_error(what);
}

template <typename T>
void GrowDeviceBuffer(T *&ptr, std::size_t &capacity, std::size_t needed,
                      const char *what) {
  if (needed <= capacity) return;
  T *next = nullptr;
  CheckCuda(cudaMalloc(&next, needed * sizeof(T)), what);
  cudaFree(ptr);
  ptr = next;
  capacity = needed;
}

__global__ void GatherCipherComponentKernel(
    const uint32_t *const *src, const uint32_t *moduli, int primes, int prime,
    int inputs, int degree, int planes, int8_t *digits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (i >= degree || m >= inputs) return;
  const uint32_t q = moduli[prime];
  int64_t value = src[m][prime * degree + i];
  if (value > static_cast<int64_t>(q / 2u)) value -= q;
  for (int p = 0; p < planes; ++p) {
    int digit = static_cast<int>(value & 255ll);
    if (digit >= 128) digit -= 256;
    digits[p * inputs * degree + i * inputs + m] = static_cast<int8_t>(digit);
    value = (value - digit) / 256;
  }
}

__global__ void RecombineLinearKernel(
    const int32_t *products, const uint32_t *moduli, int primes, int prime,
    int degree, int rows, int a_planes, int b_planes, uint32_t *const *dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y;
  if (i >= degree || k >= rows || prime >= primes) return;
  const uint64_t q = moduli[prime];
  uint64_t result = 0;
  uint64_t radix = 1;
  const int output_planes = a_planes + b_planes - 1;
  for (int p = 0; p < output_planes; ++p) {
    int64_t digit = 0;
    for (int pa = 0; pa < a_planes; ++pa) {
      const int pb = p - pa;
      if (pb < 0 || pb >= b_planes) continue;
      const int pair = pa * b_planes + pb;
      digit += products[pair * rows * degree + k + i * rows];
    }
    const int64_t reduced = digit % static_cast<int64_t>(q);
    const int64_t term = (reduced * static_cast<int64_t>(radix)) %
                         static_cast<int64_t>(q);
    result = (result + static_cast<uint64_t>(term < 0 ? term + q : term)) % q;
    radix = (radix * 256ull) % q;
  }
  dst[k][prime * degree + i] = static_cast<uint32_t>(result);
}

void CheckLinearInputs(const Context<uint32_t> &ctx,
                       const std::vector<const Ciphertext<uint32_t> *> &x,
                       int rows, std::size_t weight_count) {
  if (x.empty() || rows <= 0 || weight_count !=
      static_cast<std::size_t>(rows) * x.size())
    throw std::invalid_argument("invalid encrypted PCMM dimensions");
  const auto np = x.front()->GetNP();
  const double scale = x.front()->GetScale();
  for (const auto *ct : x) {
    if (!ct || ct->HasRx() || !(ct->GetNP() == np) || ct->GetScale() != scale)
      throw std::invalid_argument("PCMM inputs must share NPInfo and scale");
  }
  if (np.GetNumQ() <= 0 || np.num_aux_ != 0)
    throw std::invalid_argument("PCMM requires q-only ciphertexts");
  (void)ctx;
}
}

void PcmmEngine::Validate(const PcmmShape &s) {
  if (s.rows <= 0 || s.cols <= 0 || s.inner <= 0 || s.weight_planes < 1 || s.weight_planes > 4 || s.pairs <= 0)
    throw std::invalid_argument("invalid PCMM shape");
  const int64_t bound = static_cast<int64_t>(s.pairs) * s.inner * (1ll << 14);
  if (bound >= (1ll << 31)) throw std::overflow_error("PCMM int32 accumulation bound exceeded");
}

PcmmEngine::PcmmEngine(std::size_t workspace_bytes) : workspace_bytes_(workspace_bytes) {
  Check(cublasLtCreate(&handle_), "cublasLtCreate failed");
  Check(cublasLtMatmulDescCreate(&op_, CUBLAS_COMPUTE_32I, CUDA_R_32I), "matmul descriptor failed");
  cublasOperation_t trans_a = CUBLAS_OP_T;
  cublasOperation_t trans_b = CUBLAS_OP_N;
  Check(cublasLtMatmulDescSetAttribute(op_, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), "set transA failed");
  Check(cublasLtMatmulDescSetAttribute(op_, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), "set transB failed");
  CheckCuda(cudaMalloc(&workspace_, workspace_bytes_), "PCMM workspace allocation failed");
}

PcmmEngine::~PcmmEngine() {
  cudaFree(linear_products_);
  cudaFree(linear_x_);
  cudaFree(linear_wdigits_);
  cudaFree(linear_weights_);
  cudaFree(linear_moduli_);
  cudaFree(linear_dst_);
  cudaFree(linear_src_);
  if (workspace_) cudaFree(workspace_);
  if (a_layout_) cublasLtMatrixLayoutDestroy(a_layout_);
  if (b_layout_) cublasLtMatrixLayoutDestroy(b_layout_);
  if (c_layout_) cublasLtMatrixLayoutDestroy(c_layout_);
  if (op_) cublasLtMatmulDescDestroy(op_);
  if (handle_) cublasLtDestroy(handle_);
}

void PcmmEngine::EnsureLinearScratch(std::size_t src_count,
                                     std::size_t dst_count,
                                     std::size_t moduli_count,
                                     std::size_t weight_count,
                                     std::size_t wdigits_count,
                                     std::size_t x_count,
                                     std::size_t products_count) {
  GrowDeviceBuffer(linear_src_, linear_src_capacity_, src_count,
                   "PCMM persistent source allocation failed");
  GrowDeviceBuffer(linear_dst_, linear_dst_capacity_, dst_count,
                   "PCMM persistent destination allocation failed");
  GrowDeviceBuffer(linear_moduli_, linear_moduli_capacity_, moduli_count,
                   "PCMM persistent modulus allocation failed");
  GrowDeviceBuffer(linear_weights_, linear_weight_capacity_, weight_count,
                   "PCMM persistent weight allocation failed");
  GrowDeviceBuffer(linear_wdigits_, linear_wdigits_capacity_, wdigits_count,
                   "PCMM persistent weight digit allocation failed");
  GrowDeviceBuffer(linear_x_, linear_x_capacity_, x_count,
                   "PCMM persistent input allocation failed");
  GrowDeviceBuffer(linear_products_, linear_products_capacity_, products_count,
                   "PCMM persistent product allocation failed");
}

void PcmmEngine::PreparePlan(const PcmmShape &s, int batch,
                             std::ptrdiff_t stride_a,
                             std::ptrdiff_t stride_b,
                             std::ptrdiff_t stride_c) {
  const bool same_shape = plan_ready_ && cached_batch_ == batch &&
      cached_stride_a_ == stride_a && cached_stride_b_ == stride_b &&
      cached_stride_c_ == stride_c &&
      cached_shape_.rows == s.rows && cached_shape_.cols == s.cols &&
      cached_shape_.inner == s.inner && cached_shape_.weight_planes == s.weight_planes &&
      cached_shape_.pairs == s.pairs;
  if (same_shape) return;
  if (a_layout_) cublasLtMatrixLayoutDestroy(a_layout_);
  if (b_layout_) cublasLtMatrixLayoutDestroy(b_layout_);
  if (c_layout_) cublasLtMatrixLayoutDestroy(c_layout_);
  Check(cublasLtMatrixLayoutCreate(&a_layout_, CUDA_R_8I, s.inner, s.rows, s.inner), "A layout failed");
  Check(cublasLtMatrixLayoutCreate(&b_layout_, CUDA_R_8I, s.inner, s.cols, s.inner), "B layout failed");
  Check(cublasLtMatrixLayoutCreate(&c_layout_, CUDA_R_32I, s.rows, s.cols, s.rows), "C layout failed");
  if (batch > 1) {
    const int32_t count = batch;
    Check(cublasLtMatrixLayoutSetAttribute(a_layout_, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)), "A batch failed");
    Check(cublasLtMatrixLayoutSetAttribute(b_layout_, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)), "B batch failed");
    Check(cublasLtMatrixLayoutSetAttribute(c_layout_, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)), "C batch failed");
    Check(cublasLtMatrixLayoutSetAttribute(a_layout_, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a)), "A stride failed");
    Check(cublasLtMatrixLayoutSetAttribute(b_layout_, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b)), "B stride failed");
    Check(cublasLtMatrixLayoutSetAttribute(c_layout_, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)), "C stride failed");
  }
  cublasLtMatmulPreference_t preference = nullptr;
  Check(cublasLtMatmulPreferenceCreate(&preference), "matmul preference failed");
  Check(cublasLtMatmulPreferenceSetAttribute(preference,
      CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_,
      sizeof(workspace_bytes_)), "workspace preference failed");
  cublasLtMatmulHeuristicResult_t result{};
  int returned = 0;
  Check(cublasLtMatmulAlgoGetHeuristic(handle_, op_, a_layout_, b_layout_,
      c_layout_, c_layout_, preference, 1, &result, &returned),
      "cuBLASLt heuristic query failed");
  cublasLtMatmulPreferenceDestroy(preference);
  if (returned == 0) throw std::runtime_error("cuBLASLt found no INT8 Tensor Core algorithm");
  algo_ = result.algo;
  cached_shape_ = s;
  cached_batch_ = batch;
  cached_stride_a_ = stride_a;
  cached_stride_b_ = stride_b;
  cached_stride_c_ = stride_c;
  plan_ready_ = true;
}

void PcmmEngine::Execute(const int8_t *a, const int8_t *b, int32_t *c,
                         const PcmmShape &s, cudaStream_t stream) {
  Validate(s);
  if (!a || !b || !c) throw std::invalid_argument("PCMM received a null device pointer");
  PreparePlan(s, 1, 0, 0, 0);
  const int32_t alpha = 1;
  const int32_t beta = 0;
  Check(cublasLtMatmul(handle_, op_, &alpha, a, a_layout_, b, b_layout_, &beta,
                       c, c_layout_, c, c_layout_, &algo_, workspace_, workspace_bytes_, stream),
        "PCMM cuBLASLt execution failed");
}

void PcmmEngine::ExecuteBatched(const int8_t *a, const int8_t *b, int32_t *c,
                                const PcmmShape &s, int batch,
                                std::ptrdiff_t stride_a, std::ptrdiff_t stride_b,
                                std::ptrdiff_t stride_c, cudaStream_t stream) {
  Validate(s);
  if (batch <= 0 || !a || !b || !c ||
      stride_a < 0 || stride_b < 0 ||
      stride_c < static_cast<std::ptrdiff_t>(s.rows * s.cols)) {
    throw std::invalid_argument("invalid PCMM batch arguments");
  }
  PreparePlan(s, batch, stride_a, stride_b, stride_c);
  const int32_t alpha = 1;
  const int32_t beta = 0;
  Check(cublasLtMatmul(handle_, op_, &alpha, a, a_layout_, b, b_layout_, &beta,
                       c, c_layout_, c, c_layout_, &algo_, workspace_, workspace_bytes_, stream),
        "batched PCMM cuBLASLt execution failed");
}

void PcmmEngine::ExecutePlaneProducts(const int8_t *a, const int8_t *b,
                                      int32_t *products, const PcmmShape &s,
                                      int a_planes, int b_planes,
                                      cudaStream_t stream) {
  Validate(s);
  if (!a || !b || !products || a_planes < 1 || a_planes > 4 ||
      b_planes < 1 || b_planes > 4)
    throw std::invalid_argument("invalid PCMM plane-product arguments");
  const std::ptrdiff_t a_stride = static_cast<std::ptrdiff_t>(s.inner) * s.rows;
  const std::ptrdiff_t b_stride = static_cast<std::ptrdiff_t>(s.inner) * s.cols;
  const std::ptrdiff_t c_stride = static_cast<std::ptrdiff_t>(s.rows) * s.cols;
  // For each weight plane, broadcast A and batch all input planes. This cuts
  // the common 2 x 4 plane products from eight launches to two.
  for (int pa = 0; pa < a_planes; ++pa) {
    ExecuteBatched(a + pa * a_stride, b,
                   products + static_cast<std::ptrdiff_t>(pa * b_planes) * c_stride,
                   s, b_planes, 0, b_stride, c_stride, stream);
  }
}

void PcmmEngine::EvalCiphertextLinear(
    const Context<uint32_t> &ctx,
    const std::vector<const Ciphertext<uint32_t> *> &X_cts, int rows,
    const std::vector<float> &weights, double weight_scale,
    std::vector<Ciphertext<uint32_t>> &Y_cts, bool rescale,
    cudaStream_t stream) {
  std::vector<double> converted(weights.begin(), weights.end());
  EvalCiphertextLinear(ctx, X_cts, rows, converted, weight_scale, Y_cts,
                       rescale, stream);
}

void PcmmEngine::EvalCiphertextLinear(
    const Context<uint32_t> &ctx,
    const std::vector<const Ciphertext<uint32_t> *> &X_cts, int rows,
    const std::vector<float> &weights, double weight_scale, int weight_planes,
    std::vector<Ciphertext<uint32_t>> &Y_cts, bool rescale,
    cudaStream_t stream) {
  if (weight_planes != 2)
    throw std::invalid_argument("encrypted PCMM currently requires two weight planes");
  EvalCiphertextLinear(ctx, X_cts, rows, weights, weight_scale, Y_cts,
                       rescale, stream);
}

void PcmmEngine::EvalCiphertextLinear(
    const Context<uint32_t> &ctx,
    const std::vector<const Ciphertext<uint32_t> *> &X_cts, int rows,
    const std::vector<double> &weights, double weight_scale,
    std::vector<Ciphertext<uint32_t>> &Y_cts, bool rescale,
    cudaStream_t stream) {
  CheckLinearInputs(ctx, X_cts, rows, weights.size());
  if (!(weight_scale > 0.0) || !std::isfinite(weight_scale))
    throw std::invalid_argument("PCMM weight scale must be positive");
  const int inner = static_cast<int>(X_cts.size());
  const auto np = X_cts.front()->GetNP();
  const int primes = np.GetNumQ();
  const int degree = ctx.param_.degree_;
  const int weight_planes = 2;
  std::vector<int32_t> h_weights(weights.size());
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const double scaled = std::nearbyint(weights[i] * weight_scale);
    if (scaled < INT32_MIN || scaled > INT32_MAX)
      throw std::overflow_error("PCMM weight exceeds int32");
    h_weights[i] = static_cast<int32_t>(scaled);
  }

  Y_cts.clear();
  Y_cts.reserve(rows);
  for (int k = 0; k < rows; ++k) {
    Y_cts.emplace_back(np);
    Y_cts.back().SetNumSlots(X_cts.front()->GetNumSlots());
    Y_cts.back().SetScale(X_cts.front()->GetScale() * weight_scale);
  }

  const std::size_t x_bytes = static_cast<std::size_t>(4) * inner * degree;
  const std::size_t product_count = static_cast<std::size_t>(4) * weight_planes * rows * degree;
  EnsureLinearScratch(inner, rows, primes, h_weights.size(),
                      static_cast<std::size_t>(weight_planes) * h_weights.size(),
                      x_bytes, product_count);
  auto *d_src = linear_src_;
  auto *d_dst = linear_dst_;
  auto *d_moduli = linear_moduli_;
  auto *d_weights = linear_weights_;
  std::vector<const uint32_t *> h_src(inner);
  std::vector<uint32_t *> h_dst(rows);
  for (int m = 0; m < inner; ++m) h_src[m] = X_cts[m]->bx_.data();
  for (int k = 0; k < rows; ++k) h_dst[k] = Y_cts[k].bx_.data();
  CheckCuda(cudaMemcpyAsync(d_src, h_src.data(), inner * sizeof(uint32_t *),
                            cudaMemcpyHostToDevice, stream), "PCMM source copy failed");
  CheckCuda(cudaMemcpyAsync(d_moduli, ctx.param_.GetPrimesPtr(np),
                            primes * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream),
            "PCMM modulus copy failed");
  CheckCuda(cudaMemcpyAsync(d_weights, h_weights.data(),
                            h_weights.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream), "PCMM weight copy failed");
  auto *d_wdigits = linear_wdigits_;
  StcFirst::DecomposeWeightToBalancedInt8(d_weights, static_cast<int>(h_weights.size()),
                                          weight_planes, d_wdigits, stream);

  auto *d_x = linear_x_;
  auto *d_products = linear_products_;
  for (int component = 0; component < 2; ++component) {
    for (int m = 0; m < inner; ++m)
      h_src[m] = component == 0 ? X_cts[m]->bx_.data() : X_cts[m]->ax_.data();
    for (int k = 0; k < rows; ++k)
      h_dst[k] = component == 0 ? Y_cts[k].bx_.data() : Y_cts[k].ax_.data();
    CheckCuda(cudaMemcpyAsync(d_src, h_src.data(), inner * sizeof(uint32_t *),
                              cudaMemcpyHostToDevice, stream), "PCMM component pointer copy failed");
    CheckCuda(cudaMemcpyAsync(d_dst, h_dst.data(), rows * sizeof(uint32_t *),
                              cudaMemcpyHostToDevice, stream), "PCMM destination pointer copy failed");
    for (int prime = 0; prime < primes; ++prime) {
      const int input_planes = 4;
      GatherCipherComponentKernel<<<dim3((degree + 255) / 256, inner), 256, 0, stream>>>(
          d_src, d_moduli, primes, prime, inner, degree, input_planes, d_x);
      CheckCuda(cudaGetLastError(), "PCMM input gather failed");
      PcmmShape shape{rows, degree, inner, 1, 1};
      ExecutePlaneProducts(d_wdigits, d_x, d_products, shape, weight_planes,
                           input_planes, stream);
      RecombineLinearKernel<<<dim3((degree + 255) / 256, rows, 1), 256, 0, stream>>>(
          d_products, d_moduli, primes, prime, degree, rows, weight_planes,
          input_planes, d_dst);
      CheckCuda(cudaGetLastError(), "PCMM RNS recombination failed");
    }
  }
  CheckCuda(cudaStreamSynchronize(stream), "PCMM encrypted evaluation failed");
  if (rescale) {
    if (ctx.param_.NPToLevel(np) <= 0)
      throw std::invalid_argument("PCMM rescale requires a positive level");
    for (auto &ct : Y_cts) {
      Ciphertext<uint32_t> reduced;
      ctx.Rescale(reduced, ct);
      ct = std::move(reduced);
    }
  }
}

}  // namespace cheddar
