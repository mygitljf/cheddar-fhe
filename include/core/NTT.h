#pragma once

#include "core/DeviceVector.h"
#include "core/NTTLaunchConfig.h"
#include "core/Parameter.h"

namespace cheddar {

template <typename word>
struct ModUpDigitBatch;

namespace kernel {

// dst = f(dst, src, const_src, prime, montgormey)
template <typename word>
using elem_func_t = void (*)(make_signed_t<word> &, const make_signed_t<word>,
                             const word, const word, const make_signed_t<word>);

}  // namespace kernel

template <typename word>
class NTTHandler {
 private:
  using Dv = DeviceVector<word>;
  using Hv = HostVector<word>;

  static inline bool cm_populated_ = false;

  const Parameter<word> &param_;

  Dv twiddle_factors_;
  Dv twiddle_factors_msb_;
  Dv inv_twiddle_factors_;
  Dv inv_twiddle_factors_msb_;
  Dv twiddle_factors_shoup_;
  Dv inv_twiddle_factors_shoup_;
  Dv inv_degree_;
  Dv inv_degree_mont_;
  Dv montgomery_converter_;

  int GetLsbSize() const;
  int GetMsbSize() const;
  int GetLogWarpBatching() const;
  int GetStageMerging(NTTType type, Phase phase) const;
  int GetBlockDim(NTTType type, Phase phase) const;

  template <typename>
  friend class ModSwitchHandler;
  void NTTForModUpDigits(const ModUpDigitBatch<word> &batch,
                         const NPInfo &np, cudaStream_t stream,
                         bool fuse_conversion, const word *original,
                         bool skip_clamp = false) const;
  void NTTForModDownBatchWithTier(
      const DvView<word>* dst_views, word* const* dst_ptrs, int batch_size,
      const NPInfo& np_src1, const NPInfo& np_src2,
      word* const* src1_ptrs, const word* const* src2_ptrs,
      const DvConstView<word>& inv_p_prod,
      const DvConstView<word>& src2_padding,
      cudaStream_t stream,
      const make_signed_t<word>* bconv, int src_len, int skip_tier) const;

 public:
  // TODO: allow for different log_degree
  static constexpr int min_log_degree_ = 12;
  static constexpr int max_log_degree_ = 16;

  explicit NTTHandler(const Parameter<word> &param);

  // disable copying (or moving also)
  NTTHandler(const NTTHandler &) = delete;
  NTTHandler &operator=(const NTTHandler &) = delete;

  // dst = NTT(src), montgomery_conversion is false by default
  void NTT(DvView<word> &dst, const NPInfo &np, const DvConstView<word> &src,
           bool montgomery_conversion = false) const;

  // dst = INTT(src), montgomery_conversion is true by default
  void INTT(DvView<word> &dst, const NPInfo &np, const DvConstView<word> &src,
            bool montgomery_conversion = true) const;

  // dst = INTT(src) * src_const
  void INTTAndMultConst(DvView<word> &dst, const NPInfo &np,
                        const DvConstView<word> &src,
                        const DvConstView<word> &src_const,
                        bool normalize = false) const;
  void INTTAndMultConst(DvView<word> &dst, const NPInfo &np,
                        const DvConstView<word> &src,
                        const DvConstView<word> &src_const,
                        bool normalize, int prime_start, int prime_end) const;
  void INTTAndMultConstBatch(word *const *dst_ptrs,
                             const word *const *src_ptrs, int batch_size,
                             const NPInfo &np,
                             const DvConstView<word> &src_const,
                             bool normalize = false,
                             cudaStream_t stream = cudaStreamLegacy) const;

  // special variants for ModUp and ModDown/Rescale/ModDownAndRescale

  void NTTForModUp(DvView<word> &dst, const NPInfo &np, int skip_start,
                   int skip_end, const DvConstView<word> &src) const;
  void NTTForModUpDigits(const ModUpDigitBatch<word> &batch,
                         const NPInfo &np,
                         cudaStream_t stream = cudaStreamLegacy) const;
  void NTTForModDown(DvView<word> &dst, const NPInfo &np_src1,
                     const NPInfo &np_src2, const DvConstView<word> &src1,
                     const DvConstView<word> &src2,
                     const DvConstView<word> &inv_p_prod,
                     const DvConstView<word> &src2_padding =
                         DvConstView<word>(nullptr, 0)) const;
  bool UseFusedModDown(int src_len) const;
  void NTTForModDownBatch(
      const DvView<word>* dst_views, word* const* dst_ptrs, int batch_size,
      const NPInfo& np_src1, const NPInfo& np_src2,
      word* const* src1_ptrs, const word* const* src2_ptrs,
      const DvConstView<word>& inv_p_prod,
      const DvConstView<word>& src2_padding = DvConstView<word>(nullptr, 0),
      cudaStream_t stream = cudaStreamLegacy,
      const make_signed_t<word>* bconv = nullptr, int src_len = 0) const;
  void INTTForModDown(DvView<word> &dst, const NPInfo &np_src,
                      const NPInfo &np_non_intt, const DvConstView<word> &src,
                      const DvConstView<word> &src_const) const;
  void INTTForModDownBatch(
      const DvView<word>* dst_views, word* const* dst_ptrs,
      const word* const* src_ptrs, int batch_size, const NPInfo& np_src,
      const NPInfo& np_non_intt, const DvConstView<word>& src_const,
      cudaStream_t stream = cudaStreamLegacy) const;

  DvConstView<word> ImaginaryUnitConstView(const NPInfo &np) const;

 private:
  void PopulateTwiddleFactors();
};

}  // namespace cheddar
