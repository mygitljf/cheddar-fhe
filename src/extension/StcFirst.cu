#include "extension/StcFirst.h"

// Clean-room implementation of the balanced base-256 coefficient bridge
// described by Perseus, arXiv:2611.04488.  It shares the mathematical layout
// only and contains no code derived from the reference implementation.

#include <algorithm>
#include <stdexcept>
#include <cuda_runtime.h>

namespace cheddar {

namespace {
__device__ int balanced_digit(int64_t value) {
  int digit = static_cast<int>(value & 255ll);
  return digit >= 128 ? digit - 256 : digit;
}

__global__ void DecomposeRnsToBalancedInt8Kernel(const uint32_t *residues,
                                     const uint32_t *moduli, int primes,
                                     int degree, int planes, int8_t *digits) {
  const int coefficient = blockIdx.x * blockDim.x + threadIdx.x;
  const int prime = blockIdx.y;
  if (coefficient >= degree || prime >= primes) return;
  const uint32_t q = moduli[prime];
  const uint32_t residue = residues[prime * degree + coefficient];
  int64_t value = residue > q / 2u ? static_cast<int64_t>(residue) - q
                                  : static_cast<int64_t>(residue);
  for (int plane = 0; plane < planes; ++plane) {
    const int digit = balanced_digit(value);
    digits[(plane * primes + prime) * degree + coefficient] =
        static_cast<int8_t>(digit);
    value = (value - digit) / 256;
  }
}

__global__ void DecomposeWeightToBalancedInt8Kernel(const int32_t *weights, int count,
                                        int planes, int8_t *digits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int64_t value = weights[i];
  for (int plane = 0; plane < planes; ++plane) {
    const int digit = balanced_digit(value);
    digits[plane * count + i] = static_cast<int8_t>(digit);
    value = (value - digit) / 256;
  }
}

__global__ void RecombineInt32PlanesToRnsKernel(const int32_t *products, const uint32_t *moduli,
                                 int primes, int degree, int planes,
                                 uint32_t *out) {
  const int coefficient = blockIdx.x * blockDim.x + threadIdx.x;
  const int prime = blockIdx.y;
  if (coefficient >= degree || prime >= primes) return;
  const uint64_t q = moduli[prime];
  uint64_t result = 0;
  uint64_t radix = 1;
  for (int plane = 0; plane < planes; ++plane) {
    const int64_t product = products[(plane * primes + prime) * degree + coefficient];
    const int64_t reduced = product % static_cast<int64_t>(q);
    const int64_t term = (reduced * static_cast<int64_t>(radix)) % static_cast<int64_t>(q);
    result = (result + static_cast<uint64_t>(term < 0 ? term + q : term)) % q;
    radix = (radix * 256ull) % q;
  }
  out[prime * degree + coefficient] = static_cast<uint32_t>(result);
}

void check_launch(const char *what) {
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(what);
}
}  // namespace

StcFirst::StcFirst(StcFirstConfig config) : config_(config) {
  if (config_.ring_log != 16 || config_.split_ring_log != 12 ||
      config_.num_terminal_primes != 2) {
    throw std::invalid_argument("StcFirst currently supports the R_2^16 to R_2^12 level-0 split");
  }
}

void StcFirst::ValidateModulusLayout(
    const std::vector<uint32_t> &terminal_primes,
    const std::vector<uint32_t> &main_primes) const {
  if (terminal_primes.size() < 2 || main_primes.empty()) {
    throw std::invalid_argument("StcFirst requires two terminal primes and at least one main prime");
  }
  if (terminal_primes[0] != 30539777u || terminal_primes[1] != 37224449u) {
    throw std::invalid_argument("unsupported level-0 terminal-prime product");
  }
}

void StcFirst::BitReverse(uint32_t *data, std::size_t rows,
                          std::size_t degree) {
  if (!data || degree == 0 || (degree & (degree - 1)) != 0) {
    throw std::invalid_argument("bit reversal requires a non-zero power-of-two degree");
  }
  unsigned bits = 0;
  while ((std::size_t(1) << bits) < degree) ++bits;
  for (std::size_t row = 0; row < rows; ++row) {
    uint32_t *r = data + row * degree;
    for (std::size_t i = 0; i < degree; ++i) {
      std::size_t j = 0;
      for (unsigned b = 0; b < bits; ++b) j |= ((i >> b) & 1u) << (bits - 1 - b);
      if (i < j) std::swap(r[i], r[j]);
    }
  }
}

void StcFirst::DecomposeBalanced(const int32_t *input, std::size_t count,
                                 int planes, int8_t *output) {
  if (!input || !output || planes < 1 || planes > 4) {
    throw std::invalid_argument("balanced decomposition needs one to four planes");
  }
  for (std::size_t i = 0; i < count; ++i) {
    int64_t value = input[i];
    for (int p = 0; p < planes; ++p) {
      int digit = static_cast<int>(value & 255);
      if (digit >= 128) digit -= 256;
      output[static_cast<std::size_t>(p) * count + i] = static_cast<int8_t>(digit);
      value = (value - digit) / 256;
    }
    if (value != 0) throw std::overflow_error("balanced decomposition exceeds requested planes");
  }
}

int32_t StcFirst::RecombineBalanced(const int8_t *digits, int planes) {
  if (!digits || planes < 1 || planes > 4) throw std::invalid_argument("invalid digit planes");
  int64_t result = 0;
  int64_t radix = 1;
  for (int p = 0; p < planes; ++p) {
    result += static_cast<int64_t>(digits[p]) * radix;
    radix *= 256;
  }
  if (result < INT32_MIN || result > INT32_MAX) throw std::overflow_error("recombined value exceeds int32");
  return static_cast<int32_t>(result);
}

void StcFirst::DecomposeRnsToBalancedInt8(
    const uint32_t *residues, const uint32_t *moduli, int primes, int degree,
    int planes, int8_t *digits, cudaStream_t stream) {
  if (!residues || !moduli || !digits || primes <= 0 || degree <= 0 ||
      planes < 1 || planes > 4)
    throw std::invalid_argument("invalid RNS decomposition arguments");
  dim3 block(256), grid((degree + block.x - 1) / block.x, primes);
  DecomposeRnsToBalancedInt8Kernel<<<grid, block, 0, stream>>>(residues, moduli, primes,
                                                    degree, planes, digits);
  check_launch("RNS decomposition kernel launch failed");
}

void StcFirst::DecomposeWeightToBalancedInt8(
    const int32_t *weights, int count, int planes, int8_t *digits,
    cudaStream_t stream) {
  if (!weights || !digits || count <= 0 || planes < 1 || planes > 4)
    throw std::invalid_argument("invalid weight decomposition arguments");
  const int block = 256;
  DecomposeWeightToBalancedInt8Kernel<<<(count + block - 1) / block, block, 0, stream>>>(
      weights, count, planes, digits);
  check_launch("weight decomposition kernel launch failed");
}

void StcFirst::RecombineInt32PlanesToRns(
    const int32_t *products, const uint32_t *moduli, int primes, int degree,
    int planes, uint32_t *out, cudaStream_t stream) {
  if (!products || !moduli || !out || primes <= 0 || degree <= 0 ||
      planes < 1 || planes > 8)
    throw std::invalid_argument("invalid RNS recombination arguments");
  dim3 block(256), grid((degree + block.x - 1) / block.x, primes);
  RecombineInt32PlanesToRnsKernel<<<grid, block, 0, stream>>>(products, moduli, primes, degree,
                                                planes, out);
  check_launch("RNS recombination kernel launch failed");
}

}  // namespace cheddar
