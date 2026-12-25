#pragma once

#include <functional>

#include "core/Execution.h"

namespace cheddar::gpu {

// Captures GPU operations for repeated execution using CUDA Graphs.
class Graph {
 private:
  int device_ = -1;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t executable_ = nullptr;
  cudaEvent_t completion_ = nullptr;
  bool launched_ = false;

  void Reset() noexcept;

 public:
  Graph() = default;
  ~Graph();
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;

  void Capture(const std::function<void()> &function);
  void Launch(cudaStream_t target = gpu::stream());
  void Synchronize() const;
};

}  // namespace cheddar::gpu
