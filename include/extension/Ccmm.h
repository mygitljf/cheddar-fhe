#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>
#include "extension/Pcmm.h"

namespace cheddar {

template <typename word> class Context;
template <typename word> class Ciphertext;
template <typename word> class EvaluationKey;

struct CcmmShape {
  int rows = 128;
  int cols = 128;
  int inner = 128;
  int batch = 1;
  int digit_planes = 4;
};

class CcmmEngine {
 public:
  explicit CcmmEngine(std::size_t workspace_bytes = 32u << 20);
  ~CcmmEngine();
  CcmmEngine(const CcmmEngine &) = delete;
  CcmmEngine &operator=(const CcmmEngine &) = delete;

  // Batched SinC/PPMM core. Operands are column-major and each batch has the
  // strides supplied by the caller in int8 elements and int32 elements.
  void ExecuteBatched(const int8_t *a, const int8_t *b, int32_t *c,
                      const CcmmShape &shape, std::ptrdiff_t stride_a,
                      std::ptrdiff_t stride_b, std::ptrdiff_t stride_c,
                      cudaStream_t stream = nullptr);

  // Encrypted matrix multiplication. A is rows x inner and B is inner x
  // cols, with one degree-N ciphertext per matrix entry. The three bilinear
  // products are accumulated in RNS on the GPU and relinearized with
  // mult_key. Inputs may be in coefficient or NTT representation.
  void EvalCiphertextMatMul(
      const Context<uint32_t> &ctx,
      const EvaluationKey<uint32_t> &mult_key,
      const std::vector<const Ciphertext<uint32_t> *> &A_cts,
      const std::vector<const Ciphertext<uint32_t> *> &B_cts,
      int rows, int inner, int cols,
      std::vector<Ciphertext<uint32_t>> &C_cts,
      bool rescale = true, cudaStream_t stream = nullptr);

  static void Validate(const CcmmShape &shape);

 private:
  PcmmEngine core_;
  uint32_t *moduli_ = nullptr;
  int32_t *inv_moduli_ = nullptr;
  const uint32_t **a_ptrs_ = nullptr;
  const uint32_t **b_ptrs_ = nullptr;
  uint32_t **c_ptrs_ = nullptr;
  int8_t *a_digits_ = nullptr;
  int8_t *b_digits_ = nullptr;
  int32_t *products_0_ = nullptr;
  int32_t *products_1_ = nullptr;
  std::size_t moduli_capacity_ = 0;
  std::size_t inv_moduli_capacity_ = 0;
  std::size_t a_ptrs_capacity_ = 0;
  std::size_t b_ptrs_capacity_ = 0;
  std::size_t c_ptrs_capacity_ = 0;
  std::size_t a_digits_capacity_ = 0;
  std::size_t b_digits_capacity_ = 0;
  std::size_t products_capacity_ = 0;
  std::size_t products_1_capacity_ = 0;

  void EnsureScratch(std::size_t primes, std::size_t entries_a,
                     std::size_t entries_b, std::size_t entries_c,
                     std::size_t degree);
};

}  // namespace cheddar
