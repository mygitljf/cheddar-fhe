#pragma once

#include "core/Context.h"
#include "core/EvkMap.h"
#include "core/EvkRequest.h"
#include "extension/BootParameter.h"
#include "extension/LinearTransform.h"
#include "extension/BootExecutionPlan.h"

namespace cheddar {

/**
 * @brief A class for the homomorphic evaluation of special FFT
 * (SlotToCoeff/StC) and IFFT (CoeffToSlot/CtS)
 *
 * @tparam word uint32_t or uint64_t
 */
template <typename word>
class EvalSpecialFFT {
 private:
  using Ct = Ciphertext<word>;
  using Pt = Plaintext<word>;
  using Evk = EvaluationKey<word>;
  using Complex = std::complex<double>;

  const int num_slots_;
  BootParameter boot_param_;

  const double cts_const_;
  const double stc_const_;
  const bool full_slot_;
  const bool pack_real_imag_;
  const bool bs16_plan_;
  std::vector<BootFFTPhasePlan> cts_plan_;
  std::vector<BootFFTPhasePlan> stc_plan_;
  std::vector<bool> cts_explicit_bs_;
  std::vector<bool> stc_explicit_bs_;

  std::vector<LinearTransform<word>> cts_phases_;
  std::vector<LinearTransform<word>> stc_phases_;

  std::vector<StripedMatrix> plain_fft_stages_;
  std::vector<StripedMatrix> plain_ifft_stages_;

  std::pair<int, int> BSGSSplit(int num_diag, bool is_stc = false) const;
  void PopulatePlainMatrices(ConstContextPtr<word> context);
  void PreparePlaintexts(ConstContextPtr<word> context);

 public:
  EvalSpecialFFT(ConstContextPtr<word> context, const BootParameter &boot_param,
                 int num_slots, double cts_const, double stc_const);
  EvalSpecialFFT(ConstContextPtr<word> context, const BootParameter &boot_param,
                 int num_slots, double cts_const, double stc_const,
                 const BootExecutionPlan &execution_plan,
                 bool pack_cts_output = false);

  EvalSpecialFFT(const EvalSpecialFFT &) = delete;
  EvalSpecialFFT &operator=(const EvalSpecialFFT &) = delete;
  EvalSpecialFFT(EvalSpecialFFT &&) = default;

  void AddRequiredRotations(EvkRequest &req, bool min_ks = false) const;

  void EvaluateCtS(ConstContextPtr<word> context, Ct &res, const Ct &input,
                   const EvkMap<word> &evk_map, bool min_ks = false) const;
  void EvaluateStC(ConstContextPtr<word> context, Ct &res, const Ct &input,
                   const EvkMap<word> &evk_map, bool min_ks = false) const;
  void EvaluateCtSBatch(ConstContextPtr<word> context, std::vector<Ct *> &res,
                        const std::vector<const Ct *> &inputs,
                        const EvkMap<word> &evk_map, bool min_ks = false) const;
  void EvaluateStCBatch(ConstContextPtr<word> context, std::vector<Ct *> &res,
                        const std::vector<const Ct *> &inputs,
                        const EvkMap<word> &evk_map, bool min_ks = false) const;
};

}  // namespace cheddar
