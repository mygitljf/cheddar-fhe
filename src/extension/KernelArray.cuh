#pragma once

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace cheddar::detail {

// 96 pointers cover pointer uploads through 768 bytes and leave ample space
// for the remaining parameters on devices with the 4 KiB parameter limit.
constexpr std::size_t kMaxInlineEntries = 96;

template <typename T> struct KernelArray {
  T values[kMaxInlineEntries]{};
  const T *overflow = nullptr;

  __device__ T operator[](int i) const {
    return overflow ? overflow[i] : values[i];
  }

  static KernelArray Pack(const std::vector<T> &host, T *scratch,
                          cudaStream_t stream) {
    KernelArray result{};
    if (host.size() <= kMaxInlineEntries) {
      std::copy(host.begin(), host.end(), result.values);
    } else {
      auto status =
          cudaMemcpyAsync(scratch, host.data(), host.size() * sizeof(T),
                          cudaMemcpyHostToDevice, stream);
      if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
      result.overflow = scratch;
    }
    return result;
  }
};

inline std::size_t OverflowEntries(std::size_t size) {
  return size > kMaxInlineEntries ? size : 0;
}
} // namespace cheddar::detail
