#pragma once

#include <vector>
#include <array>

#include "core/DeviceVector.h"
#include "core/Parameter.h"
#include "core/ChaChaRegen.cuh"
#include "common/ModUpSlices.h"
#include "common/StreamContext.h"

// ElementWise functions all have the same structure, which we

namespace cheddar {

/**
 * @brief This class is just a collection of element-wise functions
 *
 * @tparam word either uint32_t or uint64_t
 */
template <typename word>
class ElementWiseHandler {
 private:
  const Parameter<word> &param_;

  static constexpr int kernel_block_dim_ = 256;
  static constexpr int max_num_poly_ = 3;
  static constexpr int max_num_accum_ = 8;
  static inline bool cm_populated_ = false;

  uint32_t PermuteAmountToGaloisFactor(int permute_amount) const;
  void AssertNPMatch(std::vector<DvView<word>> &dst, const NPInfo &np) const;

  template <bool const_accum>
  void CPAccumWorker(
      std::vector<DvView<word>> &dst, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
      const std::vector<DvConstView<word>> &common_srcs,
      const ModUpOriginalSlices<word> *original_slices = nullptr,
      const std::vector<int> *original_digits = nullptr,
      const DvConstView<word> *add_const = nullptr) const;

  void PermuteAccumWorker(
      std::vector<DvView<word>> &dst, const NPInfo &np,
      const std::vector<int> &permute_amounts,
      const std::vector<std::vector<DvConstView<word>>> &srcs) const;

 public:
  ElementWiseHandler(const Parameter<word> &param);

  // disable copying (or moving also)
  ElementWiseHandler(const ElementWiseHandler &) = delete;
  ElementWiseHandler &operator=(const ElementWiseHandler &) = delete;

  // for forwarding purposes
  ElementWiseHandler(ElementWiseHandler &&) = default;

  // ----- Basic functions ----- //
  // dst = src1 + src2
  void Add(std::vector<DvView<word>> &dst, const NPInfo &np,
           const std::vector<DvConstView<word>> &src1,
           const std::vector<DvConstView<word>> &src2) const;
  // dst = src1 - src2
  void Sub(std::vector<DvView<word>> &dst, const NPInfo &np,
           const std::vector<DvConstView<word>> &src1,
           const std::vector<DvConstView<word>> &src2) const;
  // dst = -src1
  void Neg(std::vector<DvView<word>> &dst, const NPInfo &np,
           const std::vector<DvConstView<word>> &src1) const;
  // dst = src1 * src2
  void Mult(std::vector<DvView<word>> &dst, const NPInfo &np,
            const std::vector<DvConstView<word>> &src1,
            const std::vector<DvConstView<word>> &src2) const;
  // dst = src1 * src2 (pt)
  void PMult(std::vector<DvView<word>> &dst, const NPInfo &np,
             const std::vector<DvConstView<word>> &src1,
             const DvConstView<word> &src2) const;

  // dst = src1 + const_src;
  void AddConst(std::vector<DvView<word>> &dst, const NPInfo &np,
                const std::vector<DvConstView<word>> &src1,
                const DvConstView<word> &src_const) const;
  // dst = src1 - const_src;
  void SubConst(std::vector<DvView<word>> &dst, const NPInfo &np,
                const std::vector<DvConstView<word>> &src1,
                const DvConstView<word> &src_const) const;
  // dst = const_src - src1;
  void SubOppositeConst(std::vector<DvView<word>> &dst, const NPInfo &np,
                        const std::vector<DvConstView<word>> &src1,
                        const DvConstView<word> &src_const) const;
  // dst = src1 * const_src;
  void MultConst(std::vector<DvView<word>> &dst, const NPInfo &np,
                 const std::vector<DvConstView<word>> &src1,
                 const DvConstView<word> &src_const) const;

  // Compute (a * x * y + b) directly in the three ciphertext components.
  // This is used by AXYPBZ for Q-only ciphertexts and preserves the exact
  // Montgomery/Karatsuba arithmetic of Tensor followed by AddConst.
  void TensorConstAdd(std::vector<DvView<word>> &dst, const NPInfo &np,
                      const std::vector<DvConstView<word>> &x,
                      const std::vector<DvConstView<word>> &y,
                      const DvConstView<word> &a,
                      const DvConstView<word> &b,
                      cudaStream_t stream = cudaStreamLegacy) const;

  void TensorBatch(
    std::vector<std::vector<DvView<word>>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &lhs,
    const std::vector<std::vector<DvConstView<word>>> &rhs) const;

  void Tensor(std::vector<DvView<word>> &dst, const NPInfo &np,
              const std::vector<DvConstView<word>> &src1,
              const std::vector<DvConstView<word>> &src2) const;

  void Permute(std::vector<DvView<word>> &dst, const NPInfo &np,
               int permute_amount,
               const std::vector<DvConstView<word>> &src1) const;

  // ----- Accumulation functions ----- //

  void PermuteAccum(
      std::vector<DvView<word>> &dst, const NPInfo &np,
      const std::vector<int> &permute_amounts,
      const std::vector<std::vector<DvConstView<word>>> &srcs) const;
  void Accum(std::vector<DvView<word>> &dst, const NPInfo &np,
             const std::vector<std::vector<DvConstView<word>>> &srcs) const;
  void PAccum(std::vector<DvView<word>> &dst, const NPInfo &np,
              const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
              const std::vector<DvConstView<word>> &pt_srcs,
              const ModUpOriginalSlices<word> *original_slices = nullptr,
              const std::vector<int> *original_digits = nullptr) const;
  void PAccumSeeded(std::vector<DvView<word>> &dst, const NPInfo &np,
                    const std::vector<DvConstView<word>> &bx_srcs,
                    const std::vector<std::array<uint32_t, 8>> &seeds,
                    const std::vector<int> &digits,
                    const std::vector<DvConstView<word>> &modup_srcs,
                    int front_offset, int evk_total_count,
                    const ModUpOriginalSlices<word> *original_slices = nullptr,
                    const word *p_prod = nullptr,
                    const word *orig_bx = nullptr,
                    const word *orig_ax = nullptr,
                    int permute_amount = 0, bool accumulate = false,
                    const word *identity_ax = nullptr,
                    const uint32_t *bx_packed_meta = nullptr) const;
  void MultKeyFusedStored(
      std::vector<DvView<word>> &dst, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
      const std::vector<DvConstView<word>> &pt_srcs,
      const ModUpOriginalSlices<word> *original_slices,
      const std::vector<int> *original_digits,
      const word *p_prod, const word *orig_bx, const word *orig_ax,
      int permute_amount = 0, bool accumulate = false,
      const word *identity_ax = nullptr) const;
  void MultKeyFusedStoredBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &key_srcs,
      const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
      const std::vector<ModUpOriginalSlices<word>> *original_slices,
      const std::vector<int> *original_digits,
      const word *p_prod,
      const std::vector<const word *> &orig_bxs,
      const std::vector<const word *> &orig_axs,
      int permute_amount = 0, bool accumulate = false,
      const std::vector<const word *> &identity_axs = {}) const;
  void MultKeyFusedBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &key_srcs,
      const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
      const std::vector<ModUpOriginalSlices<word>> *original_slices,
      const std::vector<int> *original_digits,
      const word *p_prod,
      const std::vector<const word *> &orig_bxs,
      const std::vector<const word *> &orig_axs,
      int permute_amount, const uint32_t *seed, int front_offset,
      bool accumulate = false,
      const std::vector<const word *> &identity_axs = {},
      const uint32_t *bx_packed_meta = nullptr) const;

  // Sum several rotations into one extended-basis output. The key vectors
  // are indexed by step, then active digit. This path is used for materialized
  // EVKs so one destination-owned gather kernel can consume up to eight steps.
  void MultKeyFusedSumBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<std::vector<DvConstView<word>>>> &key_srcs,
      const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
      const std::vector<ModUpOriginalSlices<word>> *original_slices,
      const std::vector<std::vector<int>> *original_digits,
      const word *p_prod, const std::vector<const word *> &orig_bxs,
      const std::vector<const word *> &identity_axs,
      const std::vector<int> &permute_amounts, bool add_input) const;

  // Fused multi-step gather-sum kernel for compact seeded EVKs (uint32_t).
  // Eliminates per-step uncoalesced scatter RMW on accum and amortizes PRG
  // regeneration across kBatch ciphertexts in a single launch per <=8 steps.
  void MultKeyFusedSumBatchSeeded(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &key_bx_srcs,
      const std::vector<std::array<uint32_t, 8>> &seeds,
      const std::vector<int> &active_digits,
      const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
      const std::vector<ModUpOriginalSlices<word>> *original_slices,
      const word *p_prod, const std::vector<const word *> &orig_bxs,
      const std::vector<const word *> &identity_axs,
      const std::vector<int> &permute_amounts, int front_offset,
      bool add_input,
      const std::vector<const uint32_t *> *bx_packed_metas = nullptr,
      const std::vector<std::vector<const word *>> *key_ax_ptrs = nullptr) const;
  void CAccum(std::vector<DvView<word>> &dst, const NPInfo &np,
              const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
              const std::vector<DvConstView<word>> &const_srcs,
              const DvConstView<word> *add_const = nullptr) const;

  // Cerium-style fused & batched limb kernels (bit-exact, uint4 vectorized).
  void PairPack(std::vector<DvView<word>> &dst, const NPInfo &np,
                const std::vector<DvConstView<word>> &a,
                const std::vector<DvConstView<word>> &b,
                const DvConstView<word> &src_i_unit, bool subtract = false) const;
  void PairPackSubBatch(std::vector<std::vector<DvView<word>>> &dst,
                        const NPInfo &np,
                        const std::vector<std::vector<DvConstView<word>>> &left,
                        const std::vector<std::vector<DvConstView<word>>> &right,
                        const DvConstView<word> &src_i_unit) const;

  void UnpackRI(std::vector<DvView<word>> &dst_re,
                std::vector<DvView<word>> &dst_im, const NPInfo &np,
                const std::vector<DvConstView<word>> &z,
                const std::vector<DvConstView<word>> &cj,
                const DvConstView<word> &src_i_unit) const;

  void UnpackRIBatch(std::vector<std::vector<DvView<word>>> &dst_re,
                     std::vector<std::vector<DvView<word>>> &dst_im,
                     const NPInfo &np,
                     const std::vector<std::vector<DvConstView<word>>> &zs,
                     const std::vector<std::vector<DvConstView<word>>> &cjs,
                     const DvConstView<word> &src_i_unit) const;

  void TensorConstAddZ(std::vector<DvView<word>> &dst, const NPInfo &np,
                       const std::vector<DvConstView<word>> &x,
                       const std::vector<DvConstView<word>> &y,
                       const std::vector<DvConstView<word>> *z,
                       const DvConstView<word> *a, const DvConstView<word> *b,
                       cudaStream_t stream = cudaStreamLegacy) const;

  void TensorAffineBatch(
      std::vector<std::vector<DvView<word>>> &dst, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &x,
      const std::vector<std::vector<DvConstView<word>>> &y,
      const std::vector<std::vector<DvConstView<word>>> *z,
      const DvConstView<word> *a, const DvConstView<word> *b,
      cudaStream_t stream = cudaStreamLegacy) const;

  void CAccumBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<std::vector<DvConstView<word>>>> &ct_srcs,
      const std::vector<DvConstView<word>> &const_srcs, bool inplace,
      const DvConstView<word> *add_const = nullptr) const;

  void MultConstBatch(std::vector<std::vector<DvView<word>>> &dsts,
                      const NPInfo &np,
                      const std::vector<std::vector<DvConstView<word>>> &srcs,
                      const DvConstView<word> &const_src) const;

  void AddBatch(std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
                const std::vector<std::vector<DvConstView<word>>> &lhs,
                const std::vector<std::vector<DvConstView<word>>> &rhs) const;

  void AddConstBatch(std::vector<std::vector<DvView<word>>> &dsts,
                     const NPInfo &np,
                     const std::vector<std::vector<DvConstView<word>>> &srcs,
                     const DvConstView<word> &const_src) const;

  void MultInlineConst(std::vector<DvView<word>> &dst, const NPInfo &np,
                       const std::vector<DvConstView<word>> &src,
                       const InlineConst<word> &c) const;

  void MultInlineConstBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &srcs,
      const std::vector<InlineConst<word>> &cs,
      const std::vector<int> &const_indices) const;

  void AddInlineConst(std::vector<DvView<word>> &dst, const NPInfo &np,
                      const std::vector<DvConstView<word>> &src,
                      const InlineConst<word> &c, bool copy_tail = false) const;

  void AddInlineConstBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &srcs,
      const std::vector<InlineConst<word>> &cs,
      const std::vector<int> &const_indices) const;

  void AffineInlineConstBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &srcs,
      const InlineConst<word> &a, const InlineConst<word> &b) const;

  void DoubleSubOneInlineBatch(
      std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &srcs,
      const InlineConst<word> &neg_one) const;

  void SubMultInlineConst(std::vector<DvView<word>> &dst, const NPInfo &np,
                          const std::vector<DvConstView<word>> &a,
                          const std::vector<DvConstView<word>> &b,
                          const InlineConst<word> &c) const;

  void PseudoModUpZeroExtend(std::vector<DvView<word>> &dst,
                             const NPInfo &modup_np,
                             const std::vector<DvConstView<word>> &src,
                             const DvConstView<word> &p_prod) const;

  void ModUpToMaxPair(DvView<word> &dst_bx, DvView<word> &dst_ax,
                      const DvConstView<word> &src_bx,
                      const DvConstView<word> &src_ax) const;

  void PMultAddPProd(std::vector<DvView<word>> &dst, const NPInfo &np,
                     const std::vector<DvConstView<word>> &key_src,
                     const DvConstView<word> &pt_src,
                     const DvConstView<word> &orig_bx,
                     const DvConstView<word> &p_prod) const;
  void PMultAddPProdBatch(std::vector<std::vector<DvView<word>>> &dsts,
                          const NPInfo &np,
                          const std::vector<DvConstView<word>> &key_src,
                          const std::vector<DvConstView<word>> &pt_srcs,
                          const std::vector<DvConstView<word>> &orig_bxs,
                          const DvConstView<word> &p_prod) const;

  // PERSEUS-T2: regenerate one seeded EVK polynomial on the device.
  void FillSeededAx(DeviceVector<word> &dst, const NPInfo &np,
                    const uint32_t seed[8], int digit,
                    int cached_q = -1) const;

  // SMEM+Register double-reuse multi-step hoisted rotation (INN-W2B-4B):
  // stages mod_up once in SMEM across up to 4 rotations and amortizes
  // ChaCha8 + EVK bx reads across kBatch ciphertexts in 1 kernel launch.
  void HoistedRotMultiStepSeeded(
      std::vector<std::vector<std::vector<DvView<word>>>> &dsts,
      const NPInfo &np,
      const std::vector<std::vector<DvConstView<word>>> &key_bx_srcs,
      const std::vector<std::array<uint32_t, 8>> &seeds,
      const std::vector<int> &active_digits,
      const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
      const std::vector<ModUpOriginalSlices<word>> *original_slices,
      const word *p_prod, const std::vector<const word *> &orig_bxs,
      const std::vector<int> &permute_amounts, int front_offset) const;

  // Exact lossless warp-bitpacker for seeded EVK non-random bx polynomials.
  void PackEvkBx(DeviceVector<uint32_t> &dst_packed,
                 const DvConstView<word> &src_bx, const NPInfo &np,
                 const uint32_t *packed_meta_dv) const;

  // Special functions, only use it when you know what you are doing
  void ModUpToMax(DvView<word> &dst, const DvConstView<word> &src1) const;

  void MultImaginaryUnit(std::vector<DvView<word>> &dst, const NPInfo &np,
                         const std::vector<DvConstView<word>> &src1,
                         const DvConstView<word> &src_i_unit) const;
};

}  // namespace cheddar
