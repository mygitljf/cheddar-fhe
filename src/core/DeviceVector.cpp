#include "core/DeviceVector.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "common/Assert.h"
#include "common/StreamContext.h"

namespace cheddar {

namespace {

thread_local cudaStream_t g_active_stream = cudaStreamLegacy;
thread_local bool g_graph_capturing = false;
thread_local bool g_in_parallel_streams = false;

class GraphAsyncMemoryResource final : public rmm::mr::device_memory_resource {
 public:
  bool supports_streams() const noexcept override { return true; }
  bool supports_get_mem_info() const noexcept override { return false; }

 private:
  void *do_allocate(std::size_t bytes, rmm::cuda_stream_view stream) override {
    if (bytes == 0) return nullptr;
    void *ptr = nullptr;
    const cudaStream_t target =
        stream.value() == cudaStreamLegacy ? ActiveStream() : stream.value();
    const cudaError_t err = cudaMallocAsync(&ptr, bytes, target);
    if (err != cudaSuccess) {
      throw rmm::bad_alloc(std::string("GraphAsyncMemoryResource::do_allocate: ") +
                           cudaGetErrorString(err));
    }
    return ptr;
  }

  void do_deallocate(void *p, std::size_t bytes,
                     rmm::cuda_stream_view stream) override {
    if (p == nullptr || bytes == 0) return;
    const cudaStream_t target =
        stream.value() == cudaStreamLegacy ? ActiveStream() : stream.value();
    (void)cudaFreeAsync(p, target);
  }

  bool do_is_equal(const rmm::mr::device_memory_resource &other) const
      noexcept override {
    return this == &other;
  }

  std::pair<std::size_t, std::size_t> do_get_mem_info(
      rmm::cuda_stream_view) const override {
    return {0, 0};
  }
};

bool ParseToggle(const char *specific, const char *fallback, bool default_on) {
  if (specific != nullptr && specific[0] != '\0') {
    return std::strcmp(specific, "0") != 0;
  }
  if (fallback != nullptr && fallback[0] != '\0') {
    return std::strcmp(fallback, "0") != 0;
  }
  return default_on;
}

}  // namespace

cudaStream_t ActiveStream() { return g_active_stream; }

void SetActiveStream(cudaStream_t stream) { g_active_stream = stream; }

bool IsGraphCapturing() { return g_graph_capturing; }

void SetGraphCaptureState(cudaStream_t stream, bool capturing) {
  g_active_stream = stream;
  g_graph_capturing = capturing;
}

bool IsInParallelStreams() { return g_in_parallel_streams; }

void SetInParallelStreams(bool parallel) { g_in_parallel_streams = parallel; }

rmm::mr::device_memory_resource *GetGraphAsyncMemoryResource() {
  static GraphAsyncMemoryResource resource;
  return &resource;
}

ScopedGraphCapture::ScopedGraphCapture(cudaStream_t capture_stream)
    : prev_stream_(g_active_stream),
      prev_capturing_(g_graph_capturing),
      prev_mr_(rmm::mr::get_current_device_resource()) {
  rmm::mr::set_current_device_resource(GetGraphAsyncMemoryResource());
  g_active_stream = capture_stream;
  g_graph_capturing = true;
}

ScopedGraphCapture::~ScopedGraphCapture() {
  g_active_stream = prev_stream_;
  g_graph_capturing = prev_capturing_;
  rmm::mr::set_current_device_resource(prev_mr_);
}

bool R1CudaGraphBootEnabled() {
  return ParseToggle(std::getenv("PRISMMOE_R1_CUDA_GRAPH_BOOT"),
                     std::getenv("PRISMMOE_R1_CUDA_GRAPH"), true);
}

bool R1CudaGraphPolyEnabled() {
  return ParseToggle(std::getenv("PRISMMOE_R1_CUDA_GRAPH_POLY"),
                     std::getenv("PRISMMOE_R1_CUDA_GRAPH"), true);
}

template <typename word>
DvView<word>::DvView(word *data, int size, int aux_size /*= 0*/)
    : data_(data), size_(size), aux_size_(aux_size) {}

template <typename word>
word *DvView<word>::data() {
  return data_;
}

template <typename word>
const word *DvView<word>::data() const {
  return data_;
}

template <typename word>
int DvView<word>::TotalSize() const {
  return size_;
}

template <typename word>
int DvView<word>::AuxSize() const {
  return aux_size_;
}

template <typename word>
int DvView<word>::QSize() const {
  return size_ - aux_size_;
}

template <typename word>
DvConstView<word>::DvConstView(const word *data, int size, int aux_size /*= 0*/)
    : data_(data), size_(size), aux_size_(aux_size) {}

template <typename word>
const word *DvConstView<word>::data() const {
  return data_;
}

template <typename word>
int DvConstView<word>::TotalSize() const {
  return size_;
}

template <typename word>
int DvConstView<word>::AuxSize() const {
  return aux_size_;
}

template <typename word>
int DvConstView<word>::QSize() const {
  return size_ - aux_size_;
}

template <typename word>
DvConstView<word>::DvConstView(const DvView<word> &view)
    : data_(view.data()), size_(view.TotalSize()), aux_size_(view.AuxSize()) {}

template <typename word>
DeviceVector<word>::DeviceVector(int size /*= 0*/,
                                 cudaStream_t stream /*= cudaStreamLegacy*/)
    : Base(size, ResolveStream(stream)) {}

template <typename word>
void DeviceVector<word>::resize(int size) {
  AssertTrue(size >= 0, "DeviceVector::resize: size must be non-negative");
  const std::size_t new_size = static_cast<std::size_t>(size);
  const cudaStream_t target =
      UseActiveStream() ? ActiveStream() : this->stream().value();
  if (new_size == this->size() &&
      (!IsGraphCapturing() || this->stream().value() == target)) {
    return;
  }
  if (IsInParallelStreams() && new_size <= this->capacity() &&
      this->stream().value() != target) {
    // Shrinking a pre-allocated buffer from the parent stream issues no CUDA
    // work; preserve its owning stream so destruction stays parent-ordered.
    this->resize(size, this->stream());
    return;
  }
  if (this->size() == 0 && new_size > this->capacity()) {
    // Avoid RMM device_buffer::resize's unconditional 0-byte cudaMemcpyAsync.
    this->set_stream(target);
    *this = DeviceVector<word>(size, target);
    return;
  }
  this->resize(size, target);
}

template <typename word>
void DeviceVector<word>::ResetSize(int size) {
  AssertTrue(size >= 0, "DeviceVector::ResetSize: size must be non-negative");
  const std::size_t new_size = static_cast<std::size_t>(size);
  const cudaStream_t target =
      UseActiveStream() ? ActiveStream() : this->stream().value();
  if (new_size == this->size() &&
      (!IsGraphCapturing() || this->stream().value() == target)) {
    return;
  }
  if (IsInParallelStreams() && new_size <= this->capacity() &&
      this->stream().value() != target) {
    this->resize(size, this->stream());
    return;
  }
  if (new_size > this->capacity()) {
    // Discard old contents without issuing a wasted D2D cudaMemcpyAsync.
    this->set_stream(target);
    *this = DeviceVector<word>(size, target);
    return;
  }
  this->resize(size, target);
}

template <typename word>
void DeviceVector<word>::ZeroExtend(int size) {
  AssertTrue(size >= 0,
             "DeviceVector::ZeroExtend: size must be positive, but got " +
                 std::to_string(size));
  if (size == 0) return;
  auto old_size = this->size();
  resize(old_size + size);
  const cudaStream_t target =
      UseActiveStream() ? ActiveStream() : this->stream().value();
  cudaMemsetAsync(this->data() + old_size, 0, size * sizeof(word), target);
}

template <typename word>
DvView<word> DeviceVector<word>::View(int aux_size /*= 0*/,
                                      int front_offset /*= 0*/) {
  return DvView<word>(this->data() + front_offset, this->size() - front_offset,
                      aux_size);
}

template <typename word>
DvConstView<word> DeviceVector<word>::ConstView(
    int aux_size /*= 0*/, int front_offset /*= 0*/) const {
  return DvConstView<word>(this->data() + front_offset,
                           this->size() - front_offset, aux_size);
}

template <typename word>
void CopyHostToDevice(DeviceVector<word> &dst, const HostVector<word> &src) {
  dst.ResetSize(src.size());
  if (src.size() == 0) return;
  cudaMemcpyAsync(dst.data(), src.data(), src.size() * sizeof(word),
                  cudaMemcpyHostToDevice, dst.stream());
}

template <typename word>
void CopyDeviceToHost(HostVector<word> &dst, const DeviceVector<word> &src) {
  dst.resize(src.size());
  if (src.size() == 0) return;
  cudaMemcpyAsync(dst.data(), src.data(), src.size() * sizeof(word),
                  cudaMemcpyDeviceToHost, src.stream());
}

template <typename word>
void CopyDeviceToDevice(DeviceVector<word> &dst,
                        const DeviceVector<word> &src) {
  if (src.data() == dst.data() && dst.size() == src.size()) return;
  if (dst.size() != src.size()) {
    dst.ResetSize(src.size());
  }
  if (src.size() == 0 || src.data() == dst.data()) return;
  const cudaStream_t stream =
      UseActiveStream() ? ActiveStream() : dst.stream().value();
  if (!UseActiveStream()) {
    CheckTrue(dst.stream() == src.stream(),
              "CopyDeviceToDevice: Copying between different streams...");
  }
  cudaMemcpyAsync(dst.data(), src.data(), src.size() * sizeof(word),
                  cudaMemcpyDeviceToDevice, stream);
}

// Explicit instantiation of the template classes
template class DvView<int32_t>;
template class DvView<int64_t>;
template class DvView<uint32_t>;
template class DvView<uint64_t>;
template class DvView<uint32_t *>;
template class DvView<uint64_t *>;
template class DvView<const uint32_t *>;
template class DvView<const uint64_t *>;
template class DvConstView<int32_t>;
template class DvConstView<int64_t>;
template class DvConstView<uint32_t>;
template class DvConstView<uint64_t>;
template class DvConstView<uint32_t *>;
template class DvConstView<uint64_t *>;
template class DvConstView<const uint32_t *>;
template class DvConstView<const uint64_t *>;
template class DeviceVector<int32_t>;
template class DeviceVector<int64_t>;
template class DeviceVector<uint32_t>;
template class DeviceVector<uint64_t>;
template class DeviceVector<uint32_t *>;
template class DeviceVector<uint64_t *>;
template class DeviceVector<const uint32_t *>;
template class DeviceVector<const uint64_t *>;

// Explicit instantiation of the template functions
template void CopyHostToDevice(DeviceVector<int32_t> &dst,
                               const HostVector<int32_t> &src);
template void CopyHostToDevice(DeviceVector<int64_t> &dst,
                               const HostVector<int64_t> &src);
template void CopyHostToDevice(DeviceVector<uint32_t> &dst,
                               const HostVector<uint32_t> &src);
template void CopyHostToDevice(DeviceVector<uint64_t> &dst,
                               const HostVector<uint64_t> &src);
template void CopyHostToDevice(DeviceVector<uint32_t *> &dst,
                               const HostVector<uint32_t *> &src);
template void CopyHostToDevice(DeviceVector<uint64_t *> &dst,
                               const HostVector<uint64_t *> &src);
template void CopyHostToDevice(DeviceVector<const uint32_t *> &dst,
                               const HostVector<const uint32_t *> &src);
template void CopyHostToDevice(DeviceVector<const uint64_t *> &dst,
                               const HostVector<const uint64_t *> &src);
template void CopyDeviceToHost(HostVector<int32_t> &dst,
                               const DeviceVector<int32_t> &src);
template void CopyDeviceToHost(HostVector<int64_t> &dst,
                               const DeviceVector<int64_t> &src);
template void CopyDeviceToHost(HostVector<uint32_t> &dst,
                               const DeviceVector<uint32_t> &src);
template void CopyDeviceToHost(HostVector<uint64_t> &dst,
                               const DeviceVector<uint64_t> &src);
template void CopyDeviceToHost(HostVector<uint32_t *> &dst,
                               const DeviceVector<uint32_t *> &src);
template void CopyDeviceToHost(HostVector<uint64_t *> &dst,
                               const DeviceVector<uint64_t *> &src);
template void CopyDeviceToHost(HostVector<const uint32_t *> &dst,
                               const DeviceVector<const uint32_t *> &src);
template void CopyDeviceToHost(HostVector<const uint64_t *> &dst,
                               const DeviceVector<const uint64_t *> &src);
template void CopyDeviceToDevice(DeviceVector<int32_t> &dst,
                                 const DeviceVector<int32_t> &src);
template void CopyDeviceToDevice(DeviceVector<int64_t> &dst,
                                 const DeviceVector<int64_t> &src);
template void CopyDeviceToDevice(DeviceVector<uint32_t> &dst,
                                 const DeviceVector<uint32_t> &src);
template void CopyDeviceToDevice(DeviceVector<uint64_t> &dst,
                                 const DeviceVector<uint64_t> &src);
template void CopyDeviceToDevice(DeviceVector<uint32_t *> &dst,
                                 const DeviceVector<uint32_t *> &src);
template void CopyDeviceToDevice(DeviceVector<uint64_t *> &dst,
                                 const DeviceVector<uint64_t *> &src);
template void CopyDeviceToDevice(DeviceVector<const uint32_t *> &dst,
                                 const DeviceVector<const uint32_t *> &src);
template void CopyDeviceToDevice(DeviceVector<const uint64_t *> &dst,
                                 const DeviceVector<const uint64_t *> &src);

}  // namespace cheddar