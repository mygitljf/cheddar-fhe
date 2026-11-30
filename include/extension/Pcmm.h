#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime_api.h>
#include <cublasLt.h>

namespace cheddar {

template <typename word> class Context;
template <typename word> class Ciphertext;

struct PcmmShape {
  int rows = 0;
  int cols = 0;
  int inner = 0;
  int weight_planes = 1;
  int pairs = 1;
};

class PcmmEngine {
 public:
  explicit PcmmEngine(std::size_t workspace_bytes = 32u << 20);
  ~PcmmEngine();
  PcmmEngine(const PcmmEngine &) = delete;
  PcmmEngine &operator=(const PcmmEngine &) = delete;

  // A and B use column-major TN layout.  A is inner x rows and B is inner x
  // cols, so C is rows x cols.  All pointers are device pointers.
  void Execute(const int8_t *a, const int8_t *b, int32_t *c,
               const PcmmShape &shape, cudaStream_t stream = nullptr);
  void ExecuteBatched(const int8_t *a, const int8_t *b, int32_t *c,
                      const PcmmShape &shape, int batch,
                      std::ptrdiff_t stride_a, std::ptrdiff_t stride_b,
                      std::ptrdiff_t stride_c, cudaStream_t stream = nullptr);

  // Evaluate every balanced-digit pair.  A and B are laid out as contiguous
  // plane-major column-major matrices.  The output is plane-pair-major and
  // remains in int32 so the caller can apply the exact RNS recombination.
  void ExecutePlaneProducts(const int8_t *a, const int8_t *b, int32_t *products,
                            const PcmmShape &shape, int a_planes, int b_planes,
                            cudaStream_t stream = nullptr);

  // Encrypted linear combination in the ciphertext RNS representation. The
  // weights are row-major K x M host values and are quantized with
  // weight_scale (2^14 is the default fixed-point scale). X_cts and all
  // outputs use the same NPInfo and scale. The operation is valid for either
  // coefficient or NTT-domain ciphertexts because it only forms R_q-linear
  // combinations of the two ciphertext components.
  void EvalCiphertextLinear(
      const Context<uint32_t> &ctx,
      const std::vector<const Ciphertext<uint32_t> *> &X_cts,
      int rows, const std::vector<float> &weights,
      double weight_scale, std::vector<Ciphertext<uint32_t>> &Y_cts,
      bool rescale = false, cudaStream_t stream = nullptr);

  void EvalCiphertextLinear(
      const Context<uint32_t> &ctx,
      const std::vector<const Ciphertext<uint32_t> *> &X_cts,
      int rows, const std::vector<double> &weights,
      double weight_scale, std::vector<Ciphertext<uint32_t>> &Y_cts,
      bool rescale = false, cudaStream_t stream = nullptr);

  void EvalCiphertextLinear(
      const Context<uint32_t> &ctx,
      const std::vector<const Ciphertext<uint32_t> *> &X_cts,
      int rows, const std::vector<float> &weights, double weight_scale,
      int weight_planes, std::vector<Ciphertext<uint32_t>> &Y_cts,
      bool rescale = false, cudaStream_t stream = nullptr);

  static void Validate(const PcmmShape &shape);
  cublasLtHandle_t handle() const { return handle_; }

 private:
  cublasLtHandle_t handle_ = nullptr;
  cublasLtMatmulDesc_t op_ = nullptr;
  cublasLtMatrixLayout_t a_layout_ = nullptr;
  cublasLtMatrixLayout_t b_layout_ = nullptr;
  cublasLtMatrixLayout_t c_layout_ = nullptr;
  cublasLtMatmulAlgo_t algo_{};
  void *workspace_ = nullptr;
  std::size_t workspace_bytes_ = 0;
  PcmmShape cached_shape_{};
  int cached_batch_ = 0;
  std::ptrdiff_t cached_stride_a_ = 0;
  std::ptrdiff_t cached_stride_b_ = 0;
  std::ptrdiff_t cached_stride_c_ = 0;
  bool plan_ready_ = false;

  // Persistent encrypted-evaluation scratch. Capacities grow monotonically so
  // steady-state calls do not enter the CUDA allocator.
  const uint32_t **linear_src_ = nullptr;
  uint32_t **linear_dst_ = nullptr;
  uint32_t *linear_moduli_ = nullptr;
  int32_t *linear_weights_ = nullptr;
  int8_t *linear_wdigits_ = nullptr;
  int8_t *linear_x_ = nullptr;
  int32_t *linear_products_ = nullptr;
  std::size_t linear_src_capacity_ = 0;
  std::size_t linear_dst_capacity_ = 0;
  std::size_t linear_moduli_capacity_ = 0;
  std::size_t linear_weight_capacity_ = 0;
  std::size_t linear_wdigits_capacity_ = 0;
  std::size_t linear_x_capacity_ = 0;
  std::size_t linear_products_capacity_ = 0;

  void PreparePlan(const PcmmShape &shape, int batch,
                   std::ptrdiff_t stride_a, std::ptrdiff_t stride_b,
                   std::ptrdiff_t stride_c);
  void EnsureLinearScratch(std::size_t src_count, std::size_t dst_count,
                           std::size_t moduli_count, std::size_t weight_count,
                           std::size_t wdigits_count, std::size_t x_count,
                           std::size_t products_count);
};

}  // namespace cheddar
