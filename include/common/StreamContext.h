#pragma once

#include <cuda_runtime.h>
#include <rmm/mr/device/device_memory_resource.hpp>
#include <rmm/mr/device/per_device_resource.hpp>

namespace cheddar {

// Thread-local active CUDA stream and graph-capture state owned by libcheddar.so.
cudaStream_t ActiveStream();
void SetActiveStream(cudaStream_t stream);
bool IsGraphCapturing();
void SetGraphCaptureState(cudaStream_t stream, bool capturing);
bool IsInParallelStreams();
void SetInParallelStreams(bool parallel);

inline bool UseActiveStream() {
  return IsGraphCapturing() || IsInParallelStreams();
}

inline cudaStream_t ResolveStream(cudaStream_t stream) {
  return stream == cudaStreamLegacy ? ActiveStream() : stream;
}

// Stream-ordered CUDA Graph memory resource forwarding to cudaMallocAsync /
// cudaFreeAsync on the capture stream so CUDA creates internal Graph Memory
// Nodes with exact lifetime reuse and zero persistent bump-arena VRAM bloat.
rmm::mr::device_memory_resource *GetGraphAsyncMemoryResource();

// RAII scope switching thread-local stream + RMM resource for graph capture.
class ScopedGraphCapture {
 public:
  explicit ScopedGraphCapture(cudaStream_t capture_stream);
  ~ScopedGraphCapture();
  ScopedGraphCapture(const ScopedGraphCapture &) = delete;
  ScopedGraphCapture &operator=(const ScopedGraphCapture &) = delete;

 private:
  cudaStream_t prev_stream_;
  bool prev_capturing_;
  rmm::mr::device_memory_resource *prev_mr_;
};

// Small value-passed RNS constant (up to 64 limbs = 256B for uint32_t) passed
// via __grid_constant__ to eliminate DeviceVector alloc + pageable H2D stalls.
template <typename word>
struct InlineConst {
  static constexpr int kMaxLimbs = 64;
  word vals[kMaxLimbs]{};
  int num_q = 0;
  int num_total = 0;
};

// Route 1 Subgraph CUDA Graph toggles (PRISMMOE_R1_CUDA_GRAPH and overrides).
bool R1CudaGraphBootEnabled();
bool R1CudaGraphPolyEnabled();

}  // namespace cheddar
