#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <functional>

namespace cheddar::gpu {

// Assigned stream, or the legacy stream outside parallel work and capture.
cudaStream_t stream() noexcept;

// Prepare four CUDA streams and their synchronization events on this thread.
void InitializeStreams();

namespace detail {

// First prepared stream; InitializeStreams() must have been called.
cudaStream_t GetPrimaryStream() noexcept;

// Select the stream returned by gpu::stream() on this CPU thread.
void SetStream(cudaStream_t target) noexcept;

}  // namespace detail

// Submit independent indexed tasks across up to four CUDA streams from one CPU
// thread. Nested regions execute sequentially on the current stream.
void parallel_for(std::size_t task_count,
                  const std::function<void(std::size_t)> &function);

// Submit independent callbacks using the same rules as parallel_for().
template <typename... Functions>
void parallel(Functions &&...functions) {
  const std::array<std::function<void()>, sizeof...(Functions)> tasks{
      std::ref(functions)...};
  parallel_for(tasks.size(), [&](std::size_t i) { tasks[i](); });
}

}  // namespace cheddar::gpu
