#include "extension/Ccmm.h"
#include "core/Context.h"
#include "core/Container.h"
#include "extension/StcFirst.h"
#include "common/Basic.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace cheddar {

namespace {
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

__global__ void GatherMatrixKernel(const uint32_t *const *src,
                                   const uint32_t *moduli, int prime,
                                   int entries, int degree, int planes,
                                   int8_t *digits) {
  const int entry = blockIdx.x * blockDim.x + threadIdx.x;
  const int coefficient = blockIdx.y * blockDim.y + threadIdx.y;
  if (entry >= entries || coefficient >= degree) return;
  const uint32_t q = moduli[prime];
  int64_t value = src[entry][prime * degree + coefficient];
  if (value > static_cast<int64_t>(q / 2u)) value -= q;
  for (int p = 0; p < planes; ++p) {
    int digit = static_cast<int>(value & 255ll);
    if (digit >= 128) digit -= 256;
    digits[p * degree * entries + coefficient * entries + entry] =
        static_cast<int8_t>(digit);
    value = (value - digit) / 256;
  }
}

__global__ void RecombineProductKernel(
    const int32_t *first, const int32_t *second, const uint32_t *moduli,
    const int32_t *inv_moduli, int prime, int degree, int entries,
    int operand_planes, int output_planes, uint32_t *const *dst) {
  const int entry = blockIdx.x * blockDim.x + threadIdx.x;
  const int coefficient = blockIdx.y * blockDim.y + threadIdx.y;
  if (entry >= entries || coefficient >= degree) return;
  const uint64_t q = moduli[prime];
  uint64_t result = 0;
  uint64_t radix = 1;
  for (int p = 0; p < output_planes; ++p) {
    int64_t digit = 0;
    for (int pair = 0; pair < operand_planes; ++pair) {
      const int other = p - pair;
      if (other < 0 || other >= operand_planes) continue;
      digit += first[(pair * operand_planes + other) * degree * entries +
                     coefficient * entries + entry];
      if (second) {
        digit += second[(pair * operand_planes + other) * degree * entries +
                        coefficient * entries + entry];
      }
    }
    const int64_t reduced = digit % static_cast<int64_t>(q);
    const int64_t term = (reduced * static_cast<int64_t>(radix)) %
                         static_cast<int64_t>(q);
    result = (result + static_cast<uint64_t>(term < 0 ? term + q : term)) % q;
    radix = (radix * 256ull) % q;
  }
  // Cheddar ciphertexts store Montgomery-form limbs (a*R mod q), so a product
  // yields a*b*R^2 mod q; one Montgomery reduction restores a*b*R mod q.
  const uint32_t mont = basic::MultMontgomery<uint32_t>(
      static_cast<uint32_t>(result), 1u, static_cast<uint32_t>(q),
      inv_moduli[prime]);
  dst[entry][prime * degree + coefficient] = mont;
}
}

CcmmEngine::CcmmEngine(std::size_t workspace_bytes) : core_(workspace_bytes) {}

CcmmEngine::~CcmmEngine() {
  cudaFree(products_1_);
  cudaFree(products_0_);
  cudaFree(b_digits_);
  cudaFree(a_digits_);
  cudaFree(c_ptrs_);
  cudaFree(b_ptrs_);
  cudaFree(a_ptrs_);
  cudaFree(inv_moduli_);
  cudaFree(moduli_);
}

void CcmmEngine::EnsureScratch(std::size_t primes, std::size_t entries_a,
                               std::size_t entries_b, std::size_t entries_c,
                               std::size_t degree) {
  constexpr std::size_t planes = 4;
  GrowDeviceBuffer(moduli_, moduli_capacity_, primes,
                   "CCMM persistent modulus allocation failed");
  GrowDeviceBuffer(inv_moduli_, inv_moduli_capacity_, primes,
                   "CCMM persistent inverse modulus allocation failed");
  GrowDeviceBuffer(a_ptrs_, a_ptrs_capacity_, entries_a,
                   "CCMM persistent A pointer allocation failed");
  GrowDeviceBuffer(b_ptrs_, b_ptrs_capacity_, entries_b,
                   "CCMM persistent B pointer allocation failed");
  GrowDeviceBuffer(c_ptrs_, c_ptrs_capacity_, entries_c,
                   "CCMM persistent C pointer allocation failed");
  GrowDeviceBuffer(a_digits_, a_digits_capacity_, planes * degree * entries_a,
                   "CCMM persistent A digit allocation failed");
  GrowDeviceBuffer(b_digits_, b_digits_capacity_, planes * degree * entries_b,
                   "CCMM persistent B digit allocation failed");
  const std::size_t products = planes * planes * degree * entries_c;
  GrowDeviceBuffer(products_0_, products_capacity_, products,
                   "CCMM persistent product allocation failed");
  GrowDeviceBuffer(products_1_, products_1_capacity_, products,
                   "CCMM persistent cross-product allocation failed");
}

void CcmmEngine::Validate(const CcmmShape &s) {
  if (s.rows <= 0 || s.cols <= 0 || s.inner <= 0 || s.batch <= 0 ||
      s.digit_planes < 1 || s.digit_planes > 4) {
    throw std::invalid_argument("invalid CCMM shape");
  }
  const int64_t bound = static_cast<int64_t>(s.digit_planes) * s.inner * (1ll << 14);
  if (bound >= (1ll << 31)) throw std::overflow_error("CCMM int32 accumulation bound exceeded");
}

void CcmmEngine::ExecuteBatched(const int8_t *a, const int8_t *b, int32_t *c,
                                const CcmmShape &s, std::ptrdiff_t stride_a,
                                std::ptrdiff_t stride_b, std::ptrdiff_t stride_c,
                                cudaStream_t stream) {
  Validate(s);
  if (stride_a < static_cast<std::ptrdiff_t>(s.rows * s.inner) ||
      stride_b < static_cast<std::ptrdiff_t>(s.cols * s.inner) ||
      stride_c < static_cast<std::ptrdiff_t>(s.rows * s.cols)) {
    throw std::invalid_argument("CCMM batch strides overlap operands");
  }
  PcmmShape gemm{s.rows, s.cols, s.inner, s.digit_planes, s.digit_planes};
  core_.ExecuteBatched(a, b, c, gemm, s.batch, stride_a, stride_b, stride_c, stream);
}

void CcmmEngine::EvalCiphertextMatMul(
    const Context<uint32_t> &ctx, const EvaluationKey<uint32_t> &mult_key,
    const std::vector<const Ciphertext<uint32_t> *> &A_cts,
    const std::vector<const Ciphertext<uint32_t> *> &B_cts, int rows,
    int inner, int cols, std::vector<Ciphertext<uint32_t>> &C_cts,
    bool rescale, cudaStream_t stream) {
  if (rows <= 0 || inner <= 0 || cols <= 0 ||
      A_cts.size() != static_cast<std::size_t>(rows * inner) ||
      B_cts.size() != static_cast<std::size_t>(inner * cols))
    throw std::invalid_argument("invalid encrypted CCMM dimensions");
  const auto np = A_cts.front()->GetNP();
  const double a_scale = A_cts.front()->GetScale();
  const double b_scale = B_cts.front()->GetScale();
  for (const auto *ct : A_cts) {
    if (!ct || ct->HasRx() || !(ct->GetNP() == np) || ct->GetScale() != a_scale)
      throw std::invalid_argument("CCMM A inputs must share NPInfo and scale");
  }
  for (const auto *ct : B_cts) {
    if (!ct || ct->HasRx() || !(ct->GetNP() == np) || ct->GetScale() != b_scale)
      throw std::invalid_argument("CCMM B inputs must share NPInfo and scale");
  }
  if (np.num_aux_ != 0) throw std::invalid_argument("CCMM requires q-only ciphertexts");
  const int primes = np.GetNumQ();
  const int degree = ctx.param_.degree_;
  const int entries_a = rows * inner;
  const int entries_b = inner * cols;
  const int entries_c = rows * cols;
  C_cts.clear();
  C_cts.reserve(entries_c);
  for (int i = 0; i < entries_c; ++i) {
    C_cts.emplace_back(np, true);
    C_cts.back().SetNumSlots(A_cts.front()->GetNumSlots());
    C_cts.back().SetScale(a_scale * b_scale);
  }

  EnsureScratch(primes, entries_a, entries_b, entries_c, degree);
  auto *d_moduli = moduli_;
  auto *d_inv_moduli = inv_moduli_;
  auto *d_a_ptrs = a_ptrs_;
  auto *d_b_ptrs = b_ptrs_;
  auto *d_c_ptrs = c_ptrs_;
  CheckCuda(cudaMemcpyAsync(d_moduli, ctx.param_.GetPrimesPtr(np), primes * sizeof(uint32_t),
                            cudaMemcpyDeviceToDevice, stream), "CCMM modulus copy failed");
  CheckCuda(cudaMemcpyAsync(d_inv_moduli, ctx.param_.GetInvPrimesPtr(np), primes * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, stream), "CCMM inv modulus copy failed");
  std::vector<const uint32_t *> h_a(entries_a), h_b(entries_b);
  std::vector<uint32_t *> h_c(entries_c);
  auto *d_a = a_digits_;
  auto *d_b = b_digits_;
  auto *d_c0 = products_0_;
  auto *d_c1 = products_1_;
  const dim3 gather_block(16, 16);
  auto copy_c_ptrs = [&](int comp) {
    // cuBLASLt C layout is col-major (rows x cols): offset = c * rows + r
    for (int r = 0; r < rows; ++r) {
      for (int c_idx = 0; c_idx < cols; ++c_idx) {
        auto &ct = C_cts[r * cols + c_idx];
        h_c[c_idx * rows + r] = (comp == 0) ? ct.bx_.data()
                              : (comp == 1) ? ct.ax_.data()
                                            : ct.rx_.data();
      }
    }
    CheckCuda(cudaMemcpyAsync(d_c_ptrs, h_c.data(), entries_c * sizeof(uint32_t *),
                              cudaMemcpyHostToDevice, stream), "CCMM output pointer copy failed");
  };
  for (int prime = 0; prime < primes; ++prime) {
    const int planes = 4;
    auto run_product = [&](bool a_ax, bool b_ax, int32_t *out) {
      // A layout is col-major (inner x rows) with TRANSA=T -> A^T[r, m] at r * inner + m
      for (int i = 0; i < entries_a; ++i) {
        const auto *ct = A_cts[i]; h_a[i] = a_ax ? ct->ax_.data() : ct->bx_.data();
      }
      // B layout is col-major (inner x cols) with TRANSB=N -> B[m, c] at c * inner + m
      for (int m = 0; m < inner; ++m) {
        for (int c_idx = 0; c_idx < cols; ++c_idx) {
          const auto *ct = B_cts[m * cols + c_idx];
          h_b[c_idx * inner + m] = b_ax ? ct->ax_.data() : ct->bx_.data();
        }
      }
      CheckCuda(cudaMemcpyAsync(d_a_ptrs, h_a.data(), entries_a * sizeof(uint32_t *), cudaMemcpyHostToDevice, stream), "CCMM A pointer copy failed");
      CheckCuda(cudaMemcpyAsync(d_b_ptrs, h_b.data(), entries_b * sizeof(uint32_t *), cudaMemcpyHostToDevice, stream), "CCMM B pointer copy failed");
      GatherMatrixKernel<<<dim3((entries_a + 15) / 16, (degree + 15) / 16), gather_block, 0, stream>>>(
          d_a_ptrs, d_moduli, prime, entries_a, degree, planes, d_a);
      GatherMatrixKernel<<<dim3((entries_b + 15) / 16, (degree + 15) / 16), gather_block, 0, stream>>>(
          d_b_ptrs, d_moduli, prime, entries_b, degree, planes, d_b);
      CheckCuda(cudaGetLastError(), "CCMM input gather failed");
      PcmmShape shape{rows, cols, inner, 1, 1};
      const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(rows) * inner;
      const std::ptrdiff_t stride_b = static_cast<std::ptrdiff_t>(inner) * cols;
      const std::ptrdiff_t stride_c = static_cast<std::ptrdiff_t>(rows) * cols;
      for (int pa = 0; pa < planes; ++pa) {
        for (int pb = 0; pb < planes; ++pb) {
          const int pair = pa * planes + pb;
          core_.ExecuteBatched(d_a + pa * degree * entries_a,
                               d_b + pb * degree * entries_b,
                               out + pair * degree * entries_c, shape, degree,
                               stride_a, stride_b, stride_c, stream);
        }
      }
    };
    // 1. bx = sum_k b_A * b_B
    copy_c_ptrs(0);
    run_product(false, false, d_c0);
    RecombineProductKernel<<<dim3((entries_c + 15) / 16, (degree + 15) / 16), gather_block, 0, stream>>>(
        d_c0, nullptr, d_moduli, d_inv_moduli, prime, degree, entries_c, planes, 2 * planes - 1, d_c_ptrs);
    // 2. ax = sum_k (b_A * a_B + a_A * b_B)
    copy_c_ptrs(1);
    run_product(false, true, d_c0);
    run_product(true, false, d_c1);
    RecombineProductKernel<<<dim3((entries_c + 15) / 16, (degree + 15) / 16), gather_block, 0, stream>>>(
        d_c0, d_c1, d_moduli, d_inv_moduli, prime, degree, entries_c, planes, 2 * planes - 1, d_c_ptrs);
    // 3. rx = sum_k a_A * a_B
    copy_c_ptrs(2);
    run_product(true, true, d_c0);
    RecombineProductKernel<<<dim3((entries_c + 15) / 16, (degree + 15) / 16), gather_block, 0, stream>>>(
        d_c0, nullptr, d_moduli, d_inv_moduli, prime, degree, entries_c, planes, 2 * planes - 1, d_c_ptrs);
  }
  CheckCuda(cudaStreamSynchronize(stream), "CCMM encrypted evaluation failed");
  if (rescale) {
    for (auto &ct : C_cts) {
      Ciphertext<uint32_t> reduced;
      ctx.RelinearizeRescale(reduced, ct, mult_key);
      ct = std::move(reduced);
    }
  }
}

}  // namespace cheddar
