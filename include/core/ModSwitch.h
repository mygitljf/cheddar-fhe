#pragma once

#include <vector>

#include "core/DeviceVector.h"
#include "core/ElementWise.h"
#include "core/NTT.h"
#include "core/Parameter.h"
#include "common/ModUpSlices.h"

namespace cheddar {

template <typename word>
struct ModUpDigitBatch {
  // A batch contains up to four ciphertexts, each with up to eight digits.
  // Keep this descriptor by value so the matrix and NTT phases can consume
  // one launch without a host-side pointer-table allocation.
  static constexpr int kMaxDigits = 32;
  static constexpr int kMaxFusedSrcLen = 15;
  word *dst[kMaxDigits]{};
  const make_signed_t<word> *src[kMaxDigits]{};
  const make_signed_t<word> *bconv[kMaxDigits]{};
  int skip_start[kMaxDigits]{};
  int skip_end[kMaxDigits]{};
  int src_len[kMaxDigits]{};
  int dst_len[kMaxDigits]{};
  int num_total_primes[kMaxDigits]{};
  int count = 0;
};

template <typename word>
class ModSwitchHandler {
 private:
  using Dv = DeviceVector<word>;

  // The order mattters here
  const int level_;
  const int num_aux_;
  const int beta_;

  const Parameter<word> &param_;
  const ElementWiseHandler<word> &elem_handler_;
  const NTTHandler<word> &ntt_handler_;

 public:
  ModSwitchHandler(const Parameter<word> &param, int level,
                   const ElementWiseHandler<word> &elem_handler,
                   const NTTHandler<word> &ntt_handler);

  // diable copying (or moving also)
  ModSwitchHandler(const ModSwitchHandler &) = delete;
  ModSwitchHandler &operator=(const ModSwitchHandler &) = delete;

  // for forwarding purposes
  ModSwitchHandler(ModSwitchHandler &&) = default;

  void PseudoModUp(DvView<word> &dst, const DvConstView<word> &src,
                   const DvConstView<word> &p_prod) const;
  void ModUp(std::vector<DvView<word>> &dst,
             const DvConstView<word> &src) const;
  ModUpOriginalSlices<word> ModUpForHoist(
      std::vector<DvView<word>> &dst, const DvConstView<word> &src,
      cudaStream_t stream = cudaStreamLegacy) const;
  void ModUpForHoistBatch(
      std::vector<std::vector<DvView<word>>> &dsts,
      const std::vector<DvConstView<word>> &srcs,
      std::vector<ModUpOriginalSlices<word>> &slices_out,
      cudaStream_t stream = cudaStreamLegacy, size_t l2_bytes = 0) const;
  ModUpOriginalSlices<word> ModUpWithOriginalSlices(
      std::vector<DvView<word>> &dst, const DvConstView<word> &src) const;
  void ModDown(DvView<word> &dst, const DvConstView<word> &src) const;
  // Apply ModDown to several independent coefficient buffers. Pointer-table
  // arguments keep the API compatible with a future fused implementation.
  void ModDownBatch(const DvView<word>* dst_views, word* const* dst_ptrs,
                    const word* const* src_ptrs, int batch_size,
                    const NPInfo& np_src,
                    cudaStream_t stream = cudaStreamLegacy,
                    size_t l2_bytes = 0) const;
  void ModDownBatch(word* const* dst_ptrs, const word* const* src_ptrs,
                    int batch_size,
                    cudaStream_t stream = cudaStreamLegacy,
                    size_t l2_bytes = 0) const;
  void RescaleBatch(const DvView<word>* dst_views, word* const* dst_ptrs,
                    const word* const* src_ptrs, int batch_size,
                    const NPInfo& np_src,
                    cudaStream_t stream = cudaStreamLegacy) const;
  void Rescale(DvView<word> &dst, const DvConstView<word> &src) const;
  void ModDownAndRescale(DvView<word> &dst, const DvConstView<word> &src) const;

  void ModDownAndRescaleBatch(
      const DvView<word>* dst_views, word* const* dst_ptrs,
      const word* const* src_ptrs, const word* const* src2_ptrs,
      word* const* scratch_ptrs, int batch_size, const NPInfo& np_src,
      cudaStream_t stream = cudaStreamLegacy, size_t l2_bytes = 0) const;

 private:
  // ModUp constants
  Dv mod_up1_;
  std::vector<DeviceVector<make_signed_t<word>>> mod_up2_;
  std::vector<int> mod_up_skip_tier_;

  // ModDown constants
  Dv mod_down1_;
  DeviceVector<make_signed_t<word>> mod_down2_;
  Dv inv_prime_prod_;
  int mod_down_skip_tier_ = 0;

  // Rescale constants
  int rescale_pad_start_;
  int rescale_pad_end_;
  int rescale_restore_start_;
  int rescale_restore_end_;

  Dv rescale1_;
  DeviceVector<make_signed_t<word>> rescale2_;
  Dv rescale_inv_prime_prod_;
  Dv rescale_padding_;
  int rescale_skip_tier_ = 0;

  // ModDownAndRescale constants
  Dv mod_down_rescale1_;
  DeviceVector<make_signed_t<word>> mod_down_rescale2_;
  Dv mod_down_rescale_inv_prime_prod_;
  Dv mod_down_rescale_padding_;
  int mod_down_rescale_skip_tier_ = 0;

  Dv entire_padding_;

  // ModUp/ModDown execute on the legacy stream and are serialized by the
  // context. Keep their transient buffers resident between calls.
  mutable Dv src_intt_scratch_;
  mutable Dv batch_src_intt_scratch_;
  mutable Dv src_extend_scratch_;
  // Destination views are independent allocations.  Keep their device
  // pointers resident so ModUp can copy all Q segments with one launch.
  mutable DeviceVector<word *> mod_up_dst_ptrs_;

  // heuristic CUDA kernel block number;
  static constexpr int block_dim_ = 256;
  static inline bool cm_populated_ = false;

  int PopulateModSwitchConstants(Dv &const1,
                                 DeviceVector<make_signed_t<word>> &const2,
                                 const std::vector<word> &src_primes,
                                 const std::vector<word> &dst_primes,
                                 int restore_start, int restore_end);
  void PopulateModDownEpilogueConstants(Dv &inv_p_prod, Dv &padding,
                                        const std::vector<word> &src_primes,
                                        const std::vector<word> &dst_primes,
                                        int restore_start, int restore_end);
  void ModUpWorker(std::vector<DvView<word>> &dst,
                   const DvConstView<word> &src, cudaStream_t stream,
                   ModUpOriginalSlices<word> *original_slices) const;

  enum class ModDownType { ModDown, Rescale, ModDownAndRescale };
  void ModDownWorker(DvView<word> &dst, const DvConstView<word> &src,
                     ModDownType type) const;
  void ModDownBatchWorker(const DvView<word>* dst_views,
                          word* const* dst_ptrs,
                          const word* const* src_ptrs, int batch_size,
                          ModDownType type, cudaStream_t stream, size_t l2_bytes = 0) const;
};

}  // namespace cheddar
