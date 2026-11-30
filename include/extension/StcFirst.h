#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cuda_runtime_api.h>

namespace cheddar {

// Metadata for the coefficient-domain boundary used by PCMM and CCMM.
// The default values are the R_2^16 -> R_2^12 route from Perseus.  Keeping
// this description independent of BootContext also lets applications prepare
// plans without allocating a ciphertext.
struct StcFirstConfig {
  int ring_log = 16;
  int split_ring_log = 12;
  int split_level = 0;
  int num_terminal_primes = 2;
  int num_main_primes = 0;
  bool bit_reverse = true;
};

class StcFirst {
 public:
  explicit StcFirst(StcFirstConfig config = {});

  const StcFirstConfig &config() const { return config_; }

  // The first two terminal primes in bootparam_35_sec128.json are the level-0
  // split product.  This check is deliberately explicit because selecting a
  // level-1 three-prime product changes every PCMM scale and key.
  void ValidateModulusLayout(const std::vector<uint32_t> &terminal_primes,
                             const std::vector<uint32_t> &main_primes) const;

  // Negacyclic coefficient ordering used by the split.  The operation is
  // involutory and applies the same permutation to every row of a matrix.
  static void BitReverse(uint32_t *data, std::size_t rows,
                         std::size_t degree);

  // Balanced base-256 decomposition.  Each output plane is signed int8 and
  // reconstructs x modulo 2^(8 * planes), with digits in [-128, 127].
  static void DecomposeBalanced(const int32_t *input, std::size_t count,
                                int planes, int8_t *output);

  static int32_t RecombineBalanced(const int8_t *digits, int planes);

  // Device-side RNS bridge used by the coefficient-domain matrix engines.
  // Residues are laid out [prime][coefficient], and output planes are laid out
  // [plane][prime][coefficient].  The launchers are asynchronous with respect
  // to the supplied CUDA stream.
  static void DecomposeRnsToBalancedInt8(const uint32_t *residues,
                                         const uint32_t *moduli, int primes,
                                         int degree, int planes, int8_t *digits,
                                         cudaStream_t stream = nullptr);
  static void DecomposeWeightToBalancedInt8(const int32_t *weights,
                                            int count, int planes,
                                            int8_t *digits,
                                            cudaStream_t stream = nullptr);
  static void RecombineInt32PlanesToRns(const int32_t *products,
                                        const uint32_t *moduli, int primes,
                                        int degree, int planes, uint32_t *out,
                                        cudaStream_t stream = nullptr);

 private:
  StcFirstConfig config_;
};

}  // namespace cheddar
