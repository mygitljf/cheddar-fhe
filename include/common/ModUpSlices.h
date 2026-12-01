#pragma once

#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "core/DeviceVector.h"

namespace cheddar {

template <typename word>
struct ModUpOriginalSlices {
  const word *original = nullptr;
  int start[8]{};
  int end[8]{};
  int beta = 0;
  int degree = 0;
  __host__ __device__ const word *Digit(int digit) const {
    return original + start[digit] * degree;
  }
  __host__ __device__ const word *Select(int digit, int prime_index,
                                         const word *materialized) const {
    if (original != nullptr && digit >= 0 && digit < beta &&
        prime_index >= start[digit] && prime_index < end[digit])
      return original;
    return materialized;
  }
};

template <typename word>
inline bool CanUseHoistOriginalSlices(int level, int beta, int prime_offset,
                                         int num_aux, int degree,
                                         bool /*seeded*/ = true) {
#if defined(CHEDDAR_HOIST_ORIGINAL_SLICES) && !CHEDDAR_HOIST_ORIGINAL_SLICES
  return false;
#else
  const char *env = std::getenv("CHEDDAR_HOIST_ORIGINAL_SLICES");
  if (env != nullptr && std::atoi(env) == 0) return false;
  return std::is_same_v<word, uint32_t> && level >= 0 && beta >= 1 &&
         beta <= 5 && prime_offset >= 0 && num_aux > 0 &&
         degree > 0 && degree % 1024 == 0;
#endif
}

}  // namespace cheddar
