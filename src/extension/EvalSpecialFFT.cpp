#include "extension/EvalSpecialFFT.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "common/Assert.h"
#include "common/CommonUtils.h"

namespace cheddar {

template <typename word>
EvalSpecialFFT<word>::EvalSpecialFFT(ConstContextPtr<word> context,
                                     const BootParameter &boot_param,
                                     int num_slots, double cts_const,
                                     double stc_const)
    : num_slots_{num_slots},
      boot_param_{boot_param},
      cts_const_{cts_const},
      stc_const_{stc_const},
      full_slot_{num_slots == context->param_.degree_ / 2},
      pack_real_imag_{!full_slot_ && !boot_param.stc_first_},
      bs16_plan_{([](int degree) {
        const char *v = std::getenv("CHEDDAR_BOOT_BS16_PLAN");
        return v ? std::atoi(v) != 0 : degree == 65536;
      })(context->param_.degree_)} {
  AssertTrue(num_slots >= 256,
             "Currently only high number of slots are supported");
  AssertTrue(IsPowOfTwo(num_slots), "Number of slots must be a power of 2");
  AssertTrue(num_slots <= context->param_.degree_ / 2,
             "Number of slots exceeds the maximum possible");
  PopulatePlainMatrices(context);
  PreparePlaintexts(context);
}

template <typename word>
EvalSpecialFFT<word>::EvalSpecialFFT(ConstContextPtr<word> context,
                                     const BootParameter &boot_param,
                                     int num_slots, double cts_const,
                                     double stc_const,
                                     const BootExecutionPlan &execution_plan,
                                     bool pack_cts_output)
    : num_slots_{num_slots}, boot_param_{boot_param},
      cts_const_{cts_const}, stc_const_{stc_const},
      full_slot_{num_slots == context->param_.degree_ / 2},
      pack_real_imag_{!full_slot_ && (!boot_param.stc_first_ || pack_cts_output)},
      bs16_plan_{([](int degree) {
        const char *v = std::getenv("CHEDDAR_BOOT_BS16_PLAN");
        return v ? std::atoi(v) != 0 : degree == 65536;
      })(context->param_.degree_)} {
  AssertTrue(num_slots >= 256, "Currently only high number of slots are supported");
  AssertTrue(IsPowOfTwo(num_slots), "Number of slots must be a power of 2");
  AssertTrue(num_slots <= context->param_.degree_ / 2,
             "Number of slots exceeds the maximum possible");
  const auto resolved = execution_plan.Resolve(Log2Ceil(num_slots),
      boot_param_.num_cts_levels_, boot_param_.num_stc_levels_);
  cts_plan_ = resolved.cts;
  stc_plan_ = resolved.stc;
  cts_explicit_bs_.resize(cts_plan_.size(), false);
  for (size_t i = 0; i < cts_plan_.size(); ++i) {
    cts_explicit_bs_[i] = execution_plan.HasExplicitBS(true, i);
  }
  stc_explicit_bs_.resize(stc_plan_.size(), false);
  for (size_t i = 0; i < stc_plan_.size(); ++i) {
    stc_explicit_bs_[i] = execution_plan.HasExplicitBS(false, i);
  }
  PopulatePlainMatrices(context);
  PreparePlaintexts(context);
}

template <typename word>
std::pair<int, int> EvalSpecialFFT<word>::BSGSSplit(int num_diag,
                                                    bool is_stc) const {
  AssertTrue(IsPowOfTwo(num_diag) || IsPowOfTwo(num_diag + 1),
             "Invalid number of diagonals for EvalSpecialFFT");
  if (num_diag <= 4) {
    return {num_diag, 1};
  }

  const char *policy = std::getenv("CHEDDAR_BSGS_SPLIT_POLICY");
  const char *fused_env = std::getenv("CHEDDAR_BSGS_FUSED");
  const bool fused_on = (fused_env == nullptr || fused_env[0] == '\0' ||
                         std::strcmp(fused_env, "0") != 0);
  if (policy == nullptr || policy[0] == '\0') {
    policy = (bs16_plan_ && fused_on) ? "sm120" : "legacy";
  }

  const bool stc_first_wide_candidate =
      is_stc && sizeof(word) == 4 && boot_param_.stc_first_ && full_slot_ &&
      num_slots_ == (1 << 15) && boot_param_.num_stc_levels_ == 3;

  if (std::strcmp(policy, "sm120") == 0) {
    // A 16-baby split keeps the low-level StC phases eligible for
    // four-CT fusion (32 babies exceed the shared descriptor limit).
    // Measured sm_120 fused BSGS split:
    // - <=8 diagonals (sparse decode phases): single giant step (zero giant KS)
    // - <=16 diagonals: bs=8, gs=2
    // - >16 diagonals: bs=16, gs=ceil(diag/16)
    if (num_diag <= 8) return {num_diag, 1};
    int bs = num_diag > 16 ? 16 : 8;
    while (bs >= num_diag) bs /= 2;
    return {bs, DivCeil(num_diag, bs)};
  }
  if (std::strcmp(policy, "sm120_bs16") == 0) {
    int bs = num_diag > 16 ? 16 : 8;
    while (bs >= num_diag) bs /= 2;
    return {bs, DivCeil(num_diag, bs)};
  }
  if (std::strcmp(policy, "sm120_gs1") == 0) {
    if (stc_first_wide_candidate && fused_on) {
      constexpr int bs = 32;
      return {bs, DivCeil(num_diag, bs)};
    }
    if (num_diag <= 16) return {num_diag, 1};
    return {16, DivCeil(num_diag, 16)};
  }
  if (std::strcmp(policy, "sm120_gs1_8") == 0) {
    if (stc_first_wide_candidate && fused_on) {
      constexpr int bs = 32;
      return {bs, DivCeil(num_diag, bs)};
    }
    if (num_diag <= 8) return {num_diag, 1};
    int bs = num_diag > 16 ? 16 : 8;
    return {bs, DivCeil(num_diag, bs)};
  }
  if (std::strcmp(policy, "wide") == 0) {
    if (stc_first_wide_candidate && fused_on) {
      constexpr int bs = 32;
      return {bs, DivCeil(num_diag, bs)};
    }
    if (num_diag == 63 || num_diag == 64) return {32, 2};
    if (num_diag == 31 || num_diag == 32) return {16, 2};
    if (num_diag == 15 || num_diag == 16) return {8, 2};
    if (num_diag == 7 || num_diag == 8) return {4, 2};
    int bs = 1 << DivCeil(Log2Ceil(num_diag), 2);
    return {bs, DivCeil(num_diag, bs)};
  }
  if (std::strcmp(policy, "ultra") == 0) {
    if (num_diag == 63 || num_diag == 64) return {32, 2};
    if (num_diag == 31 || num_diag == 32) return {32, 1};
    if (num_diag == 15 || num_diag == 16) return {16, 1};
    if (num_diag == 7 || num_diag == 8) return {8, 1};
    int bs = 1 << DivCeil(Log2Ceil(num_diag), 2);
    return {bs, DivCeil(num_diag, bs)};
  }
  if (std::strcmp(policy, "balanced") == 0) {
    if (stc_first_wide_candidate) {
      constexpr int bs = 32;
      return {bs, DivCeil(num_diag, bs)};
    }
    int bs = 8;
    if (num_diag == 7 || num_diag == 8) bs = 4;
    else if (num_diag > 64) bs = 1 << DivCeil(Log2Ceil(num_diag), 2);
    return {bs, DivCeil(num_diag, bs)};
  }

  // Legacy split policy (bs16_plan_ / Cheddar baseline).
  int bs, gs;
  if (bs16_plan_) {
    const char *variant = std::getenv("CHEDDAR_BOOT_BS16_VARIANT");
    const bool all_bs16 = variant && std::strcmp(variant, "all") == 0;
    if (num_diag == 63 || num_diag == 64) return {16, 4};
    if (num_diag == 31 || num_diag == 32)
      return all_bs16 ? std::pair<int, int>{16, 2}
                      : std::pair<int, int>{8, 4};
    if (num_diag == 15) return all_bs16 ? std::pair<int, int>{8, 2}
                                       : std::pair<int, int>{4, 4};
  }

  switch (num_diag) {
    case 7:
    case 8:
    case 15:
      // consider using bs = 5;
    case 16:
      bs = 4;
      break;
    case 31:
    case 32:
    case 63:
      // consider using bs = 9, 11;
    case 64:
      // consider using bs = 11;
      bs = 8;
      break;
    default:  // over 127, don't care actually
      bs = 1 << DivCeil(Log2Ceil(num_diag), 2);
      break;
  }
  gs = DivCeil(num_diag, bs);

  return {bs, gs};
}

template <typename word>
void EvalSpecialFFT<word>::PopulatePlainMatrices(
    ConstContextPtr<word> context) {
  int M = context->param_.degree_ * 2;
  const auto &encoder = context->encoder_;

  int num_stages = Log2Ceil(num_slots_);
  plain_fft_stages_.resize(num_stages);
  plain_ifft_stages_.resize(num_stages);

  for (int i = 0; i < num_stages; i++) {
    int stride = 1 << i;
    int stride_group_size = stride * 2;
    int st8 = stride << 3;
    int gap = M / st8;

    // Multiplication order left (0) --> right (num_stages - 1)
    auto &fft_target = plain_fft_stages_[i];
    auto &ifft_target = plain_ifft_stages_[num_stages - i - 1];

    fft_target = StripedMatrix(num_slots_, num_slots_);
    ifft_target = StripedMatrix(num_slots_, num_slots_);

    fft_target.try_emplace(0, num_slots_, Complex(0));
    fft_target.try_emplace(stride, num_slots_, Complex(0));
    if (i != num_stages - 1) {
      fft_target.try_emplace(num_slots_ - stride, num_slots_, Complex(0));
    }
    auto &fft_diag_0 = fft_target[0];
    auto &fft_diag_plus = fft_target[stride];
    auto &fft_diag_minus = fft_target[num_slots_ - stride];

    ifft_target.try_emplace(0, num_slots_, Complex(0));
    ifft_target.try_emplace(stride, num_slots_, Complex(0));
    if (i != num_stages - 1) {
      ifft_target.try_emplace(num_slots_ - stride, num_slots_, Complex(0));
    }
    auto &ifft_diag_0 = ifft_target[0];
    auto &ifft_diag_plus = ifft_target[stride];
    auto &ifft_diag_minus = ifft_target[num_slots_ - stride];

    for (int j = 0; j < stride; j++) {
      int fft_twiddle_index = (context->param_.GetGaloisFactor(j) % st8) * gap;
      int ifft_twiddle_index =
          (st8 - (context->param_.GetGaloisFactor(j) % st8)) * gap;
      Complex fft_twiddle = encoder.GetTwiddleFactor(fft_twiddle_index);
      Complex ifft_twiddle = encoder.GetTwiddleFactor(ifft_twiddle_index);

      // FFT
      // (x, y) = (x + y * twiddle, x - y * twiddle)
      fft_diag_0[j] = 1;
      fft_diag_plus[j] = fft_twiddle;
      fft_diag_minus[j + stride] = 1;
      fft_diag_0[j + stride] = -fft_twiddle;
      /* Matrix form
      fft_target[j][j] = 1;
      fft_target[j][j + stride] = fft_twiddle;
      fft_target[j + stride][j] = 1;
      fft_target[j + stride][j + stride] = -fft_twiddle;
      */

      // IFFT
      // (x, y) = (x + y, (x - y) * twiddle)
      ifft_diag_0[j] = 1;
      ifft_diag_plus[j] = 1;
      ifft_diag_minus[j + stride] = ifft_twiddle;
      ifft_diag_0[j + stride] = -ifft_twiddle;

      /* Matrix form
      ifft_target[j][j] = 1;
      ifft_target[j][j + stride] = 1;
      ifft_target[j + stride][j] = ifft_twiddle;
      ifft_target[j + stride][j + stride] = -ifft_twiddle;
      */
    }

    // For the rest, we can simply copy the values
    int num_double = Log2Ceil(num_slots_ / stride_group_size);

    for (int r = 0; r < num_double; r++) {
      std::copy(fft_diag_0.begin(),
                fft_diag_0.begin() + stride_group_size * (1 << r),
                fft_diag_0.begin() + stride_group_size * (1 << r));
      std::copy(fft_diag_plus.begin(),
                fft_diag_plus.begin() + stride_group_size * (1 << r),
                fft_diag_plus.begin() + stride_group_size * (1 << r));
      if (i != num_stages - 1) {
        std::copy(fft_diag_minus.begin(),
                  fft_diag_minus.begin() + stride_group_size * (1 << r),
                  fft_diag_minus.begin() + stride_group_size * (1 << r));
      }
      std::copy(ifft_diag_0.begin(),
                ifft_diag_0.begin() + stride_group_size * (1 << r),
                ifft_diag_0.begin() + stride_group_size * (1 << r));
      std::copy(ifft_diag_plus.begin(),
                ifft_diag_plus.begin() + stride_group_size * (1 << r),
                ifft_diag_plus.begin() + stride_group_size * (1 << r));
      if (i != num_stages - 1) {
        std::copy(ifft_diag_minus.begin(),
                  ifft_diag_minus.begin() + stride_group_size * (1 << r),
                  ifft_diag_minus.begin() + stride_group_size * (1 << r));
      }
    }
  }
}

template <typename word>
void EvalSpecialFFT<word>::PreparePlaintexts(ConstContextPtr<word> context) {
  int num_cts_phases = boot_param_.num_cts_levels_;
  int num_stc_phases = boot_param_.num_stc_levels_;
  int log_num_slots = Log2Ceil(num_slots_);

  int cts_level = boot_param_.GetCtSStartLevel();
  int stc_level = boot_param_.GetStCStartLevel();
  AssertTrue(num_cts_phases >= 2, "Use at least 2 levels for CtS");
  AssertTrue(num_stc_phases >= 2, "Use at least 2 levels for StC");

  int cts_stages_left = log_num_slots;
  int cts_stages_cumul = 0;
  double cts_const_div = std::pow(cts_const_, 1.0 / num_cts_phases);
  // std::cout << "cts_const_div: " << cts_const_div << std::endl;
  double stc_const_div = std::pow(stc_const_, 1.0 / num_stc_phases);
  // std::cout << "stc_const_div: " << stc_const_div << std::endl;

  // We will use different scaling methodology for CtS and StC
  double cts_scale = 1.0;
  for (int i = 0; i < cts_level; i++) {
    cts_scale *= context->param_.GetRescalePrimeProd(cts_level - i);
  }
  cts_scale = std::pow(cts_scale, 1.0 / num_cts_phases);

  for (int i = 0; i < num_cts_phases; i++) {
    std::cout << "CtS preparation phase " << i << std::endl;
    // CtS: high strides (num_slots / 2) --> low strides (1)
    int num_stages = cts_plan_.empty()
        ? (i == 0 ? DivCeil(cts_stages_left, num_cts_phases)
                  : cts_stages_left / (num_cts_phases - i))
        : cts_plan_.at(i).stages;
    cts_stages_left -= num_stages;

    StripedMatrix phase_matrix = plain_ifft_stages_[cts_stages_cumul];
    for (int j = cts_stages_cumul + 1; j < cts_stages_cumul + num_stages; j++) {
      phase_matrix = StripedMatrix::Mult(plain_ifft_stages_[j], phase_matrix);
    }

    // Place Wx and -iWx in separate slot ranges for packing before EvalMod.
    if (i == num_cts_phases - 1 && pack_real_imag_) {
      StripedMatrix extended(num_slots_ * 2, num_slots_ * 2);
      for (auto &[i, diag] : phase_matrix) {
        int dst_idx = i;
        if (i >= num_slots_ / 2) dst_idx += num_slots_;
        extended.try_emplace(dst_idx, num_slots_ * 2, Complex(0));
        for (int j = 0; j < num_slots_; j++) {
          extended.at(dst_idx)[j] = diag[j];
          extended.at(dst_idx)[j + num_slots_] = diag[j] * Complex(0, -1);
        }
      }
      phase_matrix = extended;
    }
    phase_matrix = StripedMatrix::Mult(phase_matrix, cts_const_div);

    int num_eff_diag = phase_matrix.GetNumDiag();
    if (i == num_cts_phases - 1) num_eff_diag += 1;
    auto [bs, gs] = BSGSSplit(num_eff_diag, /*is_stc=*/false);
    if (!cts_plan_.empty()) {
      AssertTrue(cts_plan_.at(i).effective_diagonals == num_eff_diag,
                 "CtS execution plan diagonal count mismatch");
      if (i < static_cast<int>(cts_explicit_bs_.size()) &&
          cts_explicit_bs_[i]) {
        bs = cts_plan_.at(i).bs;
        gs = cts_plan_.at(i).gs;
      }
    }
    if (std::getenv("CHEDDAR_BOOT_PRINT_PLAN") != nullptr) {
      std::cout << "  CtS phase " << i << " L=" << (cts_level - i)
                << " diag=" << num_eff_diag << " bs=" << bs << " gs=" << gs
                << std::endl;
    }

    // std::cout << "CtS phase " << i << ": bs = " << bs << ", gs = " << gs
    //          << std::endl;

    // Min-KS adjustment (can be used also for hoisting)
    int pre_rotation;
    int additional_pt_rot = -(1 << cts_stages_left);
    if (i == 0) {
      pre_rotation = (1 << cts_stages_left);
    } else if (i == num_cts_phases - 1) {
      pre_rotation = -(1 << num_stages);
      additional_pt_rot = 0;
    } else {
      pre_rotation = -((1 << num_stages) - 1) * (1 << cts_stages_left);
    }
    // std::cout << "Pre rotation: " << pre_rotation << std::endl;
    // std::cout << "Additional pt rot: " << additional_pt_rot << std::endl;

    const bool compress_plaintexts = (cts_stages_cumul > 0) || !full_slot_;
    cts_phases_.emplace_back(context, phase_matrix, cts_level - i,
                             context->param_.GetRescalePrimeProd(cts_level - i),
                             bs, gs, pre_rotation, additional_pt_rot,
                             compress_plaintexts);
    cts_stages_cumul += num_stages;
  }

  // 2. StC initialization
  int stc_stages_left = log_num_slots;
  int stc_stages_cumul = 0;
  for (int i = 0; i < num_stc_phases; i++) {
    std::cout << "StC preparation phase " << i << std::endl;
    // StC: low strides (1) --> high strides (num_slots / 2)
    int num_stages = stc_plan_.empty()
        ? stc_stages_left / (num_stc_phases - i)
        : stc_plan_.at(i).stages;
    stc_stages_left -= num_stages;

    StripedMatrix phase_matrix = plain_fft_stages_[stc_stages_cumul];
    for (int j = stc_stages_cumul + 1; j < stc_stages_cumul + num_stages; j++) {
      phase_matrix = StripedMatrix::Mult(plain_fft_stages_[j], phase_matrix);
    }

    if (i == 0 && pack_real_imag_ && !boot_param_.stc_first_) {
      StripedMatrix extended(num_slots_ * 2, num_slots_ * 2);
      for (auto &[i, diag] : phase_matrix) {
        int dst_idx = i;
        if (i >= num_slots_ / 2) dst_idx += num_slots_;
        extended.try_emplace(dst_idx, num_slots_ * 2, Complex(0));
        for (int j = 0; j < num_slots_; j++) {
          extended.at(dst_idx)[j] = diag[j];
          extended.at(dst_idx)[j + num_slots_] = diag[j] * Complex(0, 1);
        }
      }
      phase_matrix = extended;
    }
    phase_matrix = StripedMatrix::Mult(phase_matrix, stc_const_div);

    int num_eff_diag = phase_matrix.GetNumDiag();
    if (i == 0) num_eff_diag += 1;
    auto [bs, gs] = BSGSSplit(num_eff_diag, /*is_stc=*/true);
    if (!stc_plan_.empty()) {
      AssertTrue(stc_plan_.at(i).effective_diagonals == num_eff_diag,
                 "StC execution plan diagonal count mismatch");
      if (i < static_cast<int>(stc_explicit_bs_.size()) &&
          stc_explicit_bs_[i]) {
        bs = stc_plan_.at(i).bs;
        gs = stc_plan_.at(i).gs;
      }
    }
    if (std::getenv("CHEDDAR_BOOT_PRINT_PLAN") != nullptr) {
      std::cout << "  StC phase " << i << " L=" << (stc_level - i)
                << " diag=" << num_eff_diag << " bs=" << bs << " gs=" << gs
                << std::endl;
    }

    // std::cout << "StC phase " << i << ": bs = " << bs << ", gs = " << gs
    //          << std::endl;

    // Min-KS adjustment (can be used also for hoisting)
    int pre_rotation, additional_pt_rot;
    if (i == 0) {
      pre_rotation = -(1 << num_stages);
      additional_pt_rot = (1 << num_stages);
    } else if (i == num_stc_phases - 1) {
      pre_rotation = (1 << stc_stages_cumul);
      additional_pt_rot = 0;
    } else {
      pre_rotation = -((1 << num_stages) - 1) * (1 << stc_stages_cumul);
      additional_pt_rot = (1 << (num_stages + stc_stages_cumul));
    }
    // std::cout << "Pre rotation: " << pre_rotation << std::endl;
    // std::cout << "Additional pt rot: " << additional_pt_rot << std::endl;

    // double stc_scale = context->param_.GetScale(stc_level - i);
    double stc_scale = context->param_.GetRescalePrimeProd(stc_level - i);
    const bool compress_plaintexts = (stc_stages_left > 0) || !full_slot_;
    stc_phases_.emplace_back(context, phase_matrix, stc_level - i, stc_scale,
                             bs, gs, pre_rotation, additional_pt_rot,
                             compress_plaintexts);
    stc_stages_cumul += num_stages;
  }
}

template <typename word>
void EvalSpecialFFT<word>::AddRequiredRotations(EvkRequest &req,
                                                bool min_ks) const {
  for (const auto &cts_phase : cts_phases_) {
    cts_phase.AddRequiredRotations(req, min_ks);
  }
  for (const auto &stc_phase : stc_phases_) {
    stc_phase.AddRequiredRotations(req, min_ks);
  }
  if (pack_real_imag_) {
    req.AddRequest(num_slots_, boot_param_.GetEndLevel());
  }
}

template <typename word>
void EvalSpecialFFT<word>::EvaluateCtS(ConstContextPtr<word> context, Ct &res,
                                       const Ct &input,
                                       const EvkMap<word> &evk_map,
                                       bool min_ks) const {
  int num_cts_phases = cts_phases_.size();
  cts_phases_.at(0).Evaluate(context, res, input, evk_map, min_ks);
  for (int i = 1; i < num_cts_phases; i++) {
    cts_phases_.at(i).Evaluate(context, res, res, evk_map, min_ks);
  }
  if (pack_real_imag_) {
    res.SetNumSlots(num_slots_ * 2);
  }
}

template <typename word>
void EvalSpecialFFT<word>::EvaluateStC(ConstContextPtr<word> context, Ct &res,
                                       const Ct &input,
                                       const EvkMap<word> &evk_map,
                                       bool min_ks) const {
  int num_stc_phases = stc_phases_.size();
  stc_phases_.at(0).Evaluate(context, res, input, evk_map, min_ks);
  for (int i = 1; i < num_stc_phases; i++) {
    stc_phases_.at(i).Evaluate(context, res, res, evk_map, min_ks);
  }

  Ct tmp;
  if (pack_real_imag_ && !boot_param_.stc_first_) {
    res.SetNumSlots(num_slots_ * 2);
    // res += HRot(res, num_slots_)
    context->HRotAdd(res, res, res, evk_map.GetRotationKey(num_slots_),
                     num_slots_);
  }
  res.SetNumSlots(num_slots_);
}

template <typename word>
void EvalSpecialFFT<word>::EvaluateCtSBatch(
    ConstContextPtr<word> context, std::vector<Ct *> &res,
    const std::vector<const Ct *> &inputs, const EvkMap<word> &evk_map,
    bool min_ks) const {
  AssertTrue(res.size() == inputs.size(), "EvaluateCtSBatch: size mismatch");
  if (res.empty()) return;
  if (res.size() == 1) {
    EvaluateCtS(context, *res[0], *inputs[0], evk_map, min_ks);
    return;
  }
  const int num_cts_phases = static_cast<int>(cts_phases_.size());
  cts_phases_.at(0).EvaluateBatch(context, res, inputs, evk_map, min_ks);
  std::vector<const Ct *> cur(res.begin(), res.end());
  for (int i = 1; i < num_cts_phases; ++i) {
    cts_phases_.at(i).EvaluateBatch(context, res, cur, evk_map, min_ks);
  }
  if (pack_real_imag_) {
    for (Ct *ct : res) ct->SetNumSlots(num_slots_ * 2);
  }
}

template <typename word>
void EvalSpecialFFT<word>::EvaluateStCBatch(
    ConstContextPtr<word> context, std::vector<Ct *> &res,
    const std::vector<const Ct *> &inputs, const EvkMap<word> &evk_map,
    bool min_ks) const {
  AssertTrue(res.size() == inputs.size(), "EvaluateStCBatch: size mismatch");
  if (res.empty()) return;
  if (res.size() == 1) {
    EvaluateStC(context, *res[0], *inputs[0], evk_map, min_ks);
    return;
  }
  const int num_stc_phases = static_cast<int>(stc_phases_.size());
  stc_phases_.at(0).EvaluateBatch(context, res, inputs, evk_map, min_ks);
  std::vector<const Ct *> cur(res.begin(), res.end());
  for (int i = 1; i < num_stc_phases; ++i) {
    stc_phases_.at(i).EvaluateBatch(context, res, cur, evk_map, min_ks);
  }
  if (pack_real_imag_ && !boot_param_.stc_first_) {
    for (Ct *ct : res) ct->SetNumSlots(num_slots_ * 2);
    cur.assign(res.begin(), res.end());
    context->HRotAddBatch(res, cur, evk_map.GetRotationKey(num_slots_),
                          num_slots_);
  }
  for (Ct *ct : res) ct->SetNumSlots(num_slots_);
}

template class EvalSpecialFFT<uint32_t>;
template class EvalSpecialFFT<uint64_t>;

}  // namespace cheddar
