#pragma once

#include <complex>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>
#include <stdexcept>

#include "core/Context.h"
#include "core/EvkMap.h"
#include "core/EvkRequest.h"
#include "common/ModUpSlices.h"

namespace cheddar {

using Message = std::vector<std::complex<double>>;
using PlainHoistMap = std::map<int, std::map<int, Message>>;

/**
 * @brief This class implements the baby-step/giant-step (BSGS) technique
 * used to efficiently evaluate multiple ciphertext rotations combined with
 * plaintext multiplications. The main use case is linear transformation.
 * This implementation supports the "Double Hoisting" technique from
 * Jean-Philippe Bossuat, Christian Mouchet, Juan Troncoso-Pastoriza, and
 * Jean-Pierre Hubaux. "Efficient Bootstrapping for Approximate Homomorphic
 * Encryption with Non-sparse Keys". Advances in Cryptology – EUROCRYPT 2021.
 *
 * @tparam word uint32_t or uint64_t
 */
template <typename word>
class HoistHandler {
 private:
  using Dv = DeviceVector<word>;
  using Ct = Ciphertext<word>;
  using Pt = Plaintext<word>;
  using Evk = EvaluationKey<word>;
  using Complex = std::complex<double>;

  int pt_level_;
  double pt_scale_;
  int plaintext_log_stride_ = 0;

  std::set<int> bs_indices_;
  std::vector<int> gs_indices_;

  static constexpr int kernel_block_dim_ = 256;
  static inline bool cm_populated_ = false;

  constexpr static int max_log_beta_ = 4;
  constexpr static int max_log_bs_ = 7;

  std::map<int, std::map<int, Pt>> hoist_pt_map_;
  struct CompactPlaintext {
    DeviceVector<word> values;
    int shift = 0;
  };
  std::map<std::pair<int, int>, CompactPlaintext> compact_plaintexts_;
  int compact_degree_ = 0;
  bool compact_drop_dense_ = false;
  void BuildCompactPlaintexts();
  void CompressPlaintexts(int log_degree);
  bool CanFuseBSGS(const Parameter<word> &param, const NPInfo &input_np) const;

  // Reused device-side pointer tables.  Their allocation used to occur on
  // every BS/GS call, creating a host-to-device micro-copy stream and a large
  // amount of allocator churn in long bootstraps.
  mutable DeviceVector<const word *> bs_modup_ptrs_;
  mutable DeviceVector<const word *> bs_key_a_ptrs_;
  mutable DeviceVector<const word *> bs_key_b_ptrs_;
  mutable DeviceVector<word *> bs_dst_b_ptrs_;
  mutable DeviceVector<word *> bs_dst_a_ptrs_;
  mutable DeviceVector<word> bs_key_extra_;
  mutable DeviceVector<word> bs_galois_factors_;
  mutable DeviceVector<const word *> gs_bx_ptrs_;
  mutable DeviceVector<const word *> gs_ax_ptrs_;
  mutable DeviceVector<const word *> gs_mx_ptrs_;
  mutable DeviceVector<word *> gs_dst_b_ptrs_;
  mutable DeviceVector<word *> gs_dst_a_ptrs_;
  mutable DeviceVector<uint32_t> bs_seeded_seeds_;
  mutable DeviceVector<uint32_t> bs_seeded_flags_;
  mutable DeviceVector<uint32_t> bs_seeded_digits_;

  // initialization-related methods
  void ExtractBSIndices(const PlainHoistMap &hoist_map);
  void CompilePlaintexts(ConstContextPtr<word> context,
                         const PlainHoistMap &hoist_map);
  std::pair<int, int> CheckStrideMinKS() const;

  // optimization-related methods
  void GSFusedPAccum(ConstContextPtr<word> context, std::map<int, Ct> &results,
                     const std::vector<int> &gs_indices,
                     const std::map<int, Ct> &bs) const;
  void BSFusedKeyMult(ConstContextPtr<word> context, std::map<int, Ct> &res,
                      std::vector<Dv> &a_modup, const Ct &a_orig,
                      const EvkMap<word> &keys, std::vector<int> &rotations,
                      const Dv &input_bx_pseudo_modup,
                      const ModUpOriginalSlices<word> *original_slices = nullptr) const;
  void EvaluateFusedBSGS(ConstContextPtr<word> context, Ct &res,
                         const Ct &input, const EvkMap<word> &evk_map) const;
  void MultPlaintext(ConstContextPtr<word> context, Ct &res, const Ct &input,
                     const Pt &pt) const;
  void FinishGiantStep(ConstContextPtr<word> context, Ct &res,
                       std::map<int, Ct> &accum, const EvkMap<word> &evk_map,
                       int input_num_slots, double input_scale,
                       bool gs_idx_0_exists) const;

  // evaluation-related methods
  void EvaluateSingleAccum(ConstContextPtr<word> context, Ct &res,
                           const std::map<int, Ct> &bs,
                           const std::map<int, Pt> &pt_map,
                           bool inplace = false) const;
  void EvaluateFinalModDown(ConstContextPtr<word> context, Ct &res,
                            Ct &final_accum, int input_num_slots,
                            double input_scale) const;
  void EvaluateMinKSBabyStep(ConstContextPtr<word> context,
                             std::map<int, Ct> &bs, const Ct &input,
                             const EvkMap<word> &evk_map) const;
  void EvaluateMinKSGiantStep(ConstContextPtr<word> context, Ct &res,
                              const std::map<int, Ct> &bs,
                              const EvkMap<word> &evk_map) const;

  void EvaluateGiantStepOptimized(ConstContextPtr<word> context, Ct &res,
                                  const std::map<int, Ct> &bs,
                                  const EvkMap<word> &evk_map) const;

 public:
  HoistHandler(ConstContextPtr<word> context, const PlainHoistMap &hoist_map,
               int pt_level, double pt_scale, bool suppress_bs_swap = false);
  HoistHandler(ConstContextPtr<word> context, const PlainHoistMap &hoist_map,
               int pt_level, double pt_scale, bool suppress_bs_swap,
               bool compress_plaintexts);

  HoistHandler(const HoistHandler &) = delete;
  HoistHandler &operator=(const HoistHandler &) = delete;
  HoistHandler(HoistHandler &&) = default;

  void AddRequiredRotations(EvkRequest &req, bool min_ks = false) const;

  void Evaluate(ConstContextPtr<word> context, Ct &res, const Ct &input,
                const EvkMap<word> &evk_map, bool min_ks = false) const;
  void EvaluateBatch(ConstContextPtr<word> context, std::vector<Ct *> &res,
                     const std::vector<const Ct *> &inputs,
                     const EvkMap<word> &evk_map, bool min_ks = false) const;
  void EvaluateBabyStep(ConstContextPtr<word> context, std::map<int, Ct> &bs,
                        const Ct &input, const EvkMap<word> &evk_map,
                        bool min_ks = false) const;
  void EvaluateGiantStep(ConstContextPtr<word> context, Ct &res,
                         const std::map<int, Ct> &bs,
                         const EvkMap<word> &evk_map,
                         bool min_ks = false) const;
};

}  // namespace cheddar
