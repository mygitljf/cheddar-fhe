#pragma once

#include <map>
#include <memory>
#include <vector>

#include "core/Context.h"
#include "core/EvkMap.h"
#include "core/EvkRequest.h"
#include "extension/BootParameter.h"
#include "extension/EvalMod.h"
#include "extension/EvalSpecialFFT.h"
#include "extension/BootExecutionPlan.h"

namespace cheddar {

enum class BootVariant {
  kNormal,             // Normal complex bootstrapping
  kImaginaryRemoving,  // Removes the imaginary part at the end
  kMergeTwoReal        // For developers' internal use
};

/**
 * @brief BootContext class for bootstrapping. This class is used to handle all
 * the precomputed data and to create an optimized computational flow for
 * bootstrapping. Minimum key-switching (min_ks) is supported, which
 * significantly reduces the number of evaluation keys at the cost of slower
 * execution time. To understand what min_ks does, refer to Kim, Jongmin, et al.
 * "ARK: Fully Homomorphic Encryption Accelerator with Runtime Data Generation
 * and Inter-Operation Key Reuse." 2022 55th IEEE/ACM International Symposium on
 * Microarchitecture (MICRO). IEEE, 2022.
 *
 * @tparam word uint32_t or uint64_t
 */
template <typename word>
class BootContext : public Context<word>,
                    public std::enable_shared_from_this<BootContext<word>> {
 private:
  using Base = Context<word>;
  using Dv = DeviceVector<word>;
  using Ct = Ciphertext<word>;
  using Pt = Plaintext<word>;
  using Evk = EvaluationKey<word>;

  void PromoteBootRotations(const EvkMap<word> &keys,
                            const std::vector<std::pair<int, int>> &rotations) const;

  int log_scaleup_;
  Constant<word> scaleup_const_;

  double cts_const_;
  double stc_const_;
  double eval_mod_gain_ = 1.0;

  DeviceVector<word> mod_max_intt_const_;

  std::map<int, EvalSpecialFFT<word>> eval_fft_;
  std::map<int, BootVariant> boot_variant_;
  std::unique_ptr<EvalMod<word>> eval_mod_;
  BootExecutionPlan execution_plan_;
  std::unique_ptr<EvalMod<word>> sparse_eval_mod_;
  std::map<int, Pt> sparse_recombine_;

  void FinishSparse(std::vector<Ct *> &res, std::vector<const Ct *> inputs,
                    int num_slots, const EvkMap<word> &keys) const;

  struct BootGraphCache;
  mutable std::unique_ptr<BootGraphCache> graph_cache_;

  BootContext(const Parameter<word> &, const BootParameter &,
              const BootExecutionPlan & = BootExecutionPlan());

  int GetBootEnabledNumSlots(int num_slots) const;
  double GetCtSConst() const;
  double GetStCConst(BootVariant variant = BootVariant::kNormal) const;
  void ModUpToMax(Ct &res, const Ct &input, const EvkMap<word> &evk_map) const;
  void ModUpToMaxBatch(std::vector<Ct *> &res,
                       const std::vector<const Ct *> &inputs,
                       const EvkMap<word> &evk_map) const;
  void CoeffToSlot(Ct &res, int num_slots, const Ct &input,
                   const EvkMap<word> &evk_map, bool min_ks = false) const;
  void CoeffToSlotBatch(std::vector<Ct *> &res, int num_slots,
                        const std::vector<const Ct *> &inputs,
                        const EvkMap<word> &evk_map, bool min_ks = false) const;
  void SlotToCoeff(Ct &res, int num_slots, const Ct &input,
                   const EvkMap<word> &evk_map, bool min_ks = false) const;
  void SlotToCoeffBatch(std::vector<Ct *> &res, int num_slots,
                        const std::vector<const Ct *> &inputs,
                        const EvkMap<word> &evk_map, bool min_ks = false) const;
  void EvaluateMod(Ct &res, const Ct &input, const Evk &mult_key) const;
  void EvaluateModBatch(const std::vector<Ct *> &res,
                        const std::vector<const Ct *> &inputs,
                        const Evk &mult_key) const;
  void TraceBatch(std::vector<Ct *> &res, int start_rot_dist, int num_accum,
                  const std::vector<const Ct *> &inputs,
                  const EvkMap<word> &evk_map) const;
  void BootLevelZeroImpl(Ct &res, const Ct &input, const EvkMap<word> &evk_map,
                         bool min_ks) const;
  void BootBatchLevelZeroImpl(std::vector<Ct *> &res,
                              const std::vector<const Ct *> &inputs,
                              const EvkMap<word> &evk_map,
                              bool min_ks) const;

  ContextPtr<word> GetContext();
  ConstContextPtr<word> GetContext() const;

 public:
  const BootParameter boot_param_;

  /**
   * @brief Creates a new instance of BootContext.
   *
   * @param param CKKS parameters
   * @param boot_param bootstrapping parameters
   * @return std::shared_ptr<BootContext<word>> a shared pointer to the new
   * BootContext instance
   */
  static std::shared_ptr<BootContext<word>> Create(
      const Parameter<word> &param, const BootParameter &boot_param);
  static std::shared_ptr<BootContext<word>> Create(
      const Parameter<word> &param, const BootParameter &boot_param,
      const BootExecutionPlan &execution_plan);

  BootContext(const BootContext &) = delete;
  BootContext &operator=(const BootContext &) = delete;

  BootContext(BootContext &&) = delete;

  virtual ~BootContext();

  void ClearGraphCache() const;

  // To perform bootstrapping, follow the following steps.

  // 1. first prepare evalmod (only once) and special fft (for each num_slots)

  /**
   * @brief Prepares homomorphic modular reduction evaluation in a BootContext
   *
   */
  void PrepareEvalMod();

  // Configure before the first bootstrap. A zero budget disables promotion.
  void SetBootCacheBudget(size_t bytes) { this->boot_cache_bytes_ = bytes; }

  /**
   * @brief Prepares homomorphic special FFT and IFFT evaluations in a
   * BootContext.
   *
   * @param num_slots number of slots in the ciphertext to be bootstrapped
   * @param variant boot variant (BootVariant::kNormal (default) /
   * BootVariant::kImaginaryRemoving / BootVariant::kMergeTwoReal)
   */
  void PrepareEvalSpecialFFT(int num_slots,
                             BootVariant variant = BootVariant::kNormal);

  // 2. Retrieve required rotation distances for performing bootstrapping.

  /**
   * @brief Add required rotation distances to an EvkRequest. The client needs
   * to create an EvkMap based on the information in the resulting EvkRequest.
   *
   * @param req EvkRequest to add the required rotation distances
   * @param num_slots number of slots in the ciphertext to be bootstrapped
   * @param min_ks whether to use minimum key-switching
   */
  void AddRequiredRotations(EvkRequest &req, int num_slots,
                            bool min_ks = false) const;

  // 3. Actual evaluation

  /**
   * @brief Perform bootstrapping. PrepareEvalMod() and PrepareEvalSpecialFFT()
   * should have been already done. Also, the client should provide all the
   * required evaluation keys in the evk_map by using the information obtained
   * from AddRequiredRotations().
   *
   * @param res bootstrapping result ciphertext
   * @param input input ciphertext
   * @param evk_map client-provided EvkMap
   * @param min_ks whether to use minimum key-switching
   */
  void Boot(Ct &res, const Ct &input, const EvkMap<word> &evk_map,
            bool min_ks = false) const;

  // Boot a same-level batch through the common prepared context.  The
  // interface keeps ownership with the caller and permits an implementation
  // to fuse CtS, EvalMod, and StC launches without changing single-boot code.
  void BootBatch(std::vector<Ct *> &res,
                 const std::vector<const Ct *> &inputs,
                 const EvkMap<word> &evk_map, bool min_ks = false) const;

  // Refine 1..8 first-pass StC-first outputs in place. Inputs are the
  // original (unmodified) ciphertexts. One application level is consumed.
  void RefineStCFirst(std::vector<Ct *> &first,
                      const std::vector<const Ct *> &inputs,
                      const EvkMap<word> &keys, int precision) const;

  // Explicit coefficient-domain boundaries for StC-first matrix operators.
  // Cheddar stores polynomial data in NTT form at normal operator boundaries.
  // These helpers make the two transforms explicit so a coefficient-domain
  // GPU operator can run between them without changing ciphertext semantics.
  double GetEvalModEndScale() const;

  void SlotToCoeffToCoeffDomain(Ct &res, int num_slots, const Ct &input,
                                const EvkMap<word> &evk_map,
                                bool min_ks = false) const;
  void SlotToCoeffToCoeffDomainAtLevel(Ct &res, int num_slots,
                                       const Ct &input,
                                       const EvkMap<word> &evk_map,
                                       int target_level,
                                       bool min_ks = false) const;
  void BootFromCoeffDomain(Ct &res, const Ct &input,
                           const EvkMap<word> &evk_map,
                           bool min_ks = false) const;

  // Other functions...

  /**
   * @brief Checks if bootstrapping is prepared for the given number of slots.
   *
   * @param num_slots number of slots in the ciphertext to be bootstrapped
   * @return true if bootstrapping is prepared for the given number of slots
   * @return false if bootstrapping is not prepared
   */
  bool IsBootPrepared(int num_slots) const;

  /**
   * @brief Performs the trace operation. For s = start_rot_dist, and n =
   * num_accum, res = (input << s) + (input << 2s) + ... + (input << ns).
   *
   * @param res result ciphertext
   * @param start_rot_dist starting rotation amount
   * @param num_accum must be a power of 2
   * @param input input ciphertext
   * @param evk_map client-provided EvkMap
   */
  void Trace(Ct &res, int start_rot_dist, int num_accum, const Ct &input,
             const EvkMap<word> &evk_map) const;
};

}  // namespace cheddar
