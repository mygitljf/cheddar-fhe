#include "extension/BootContext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

#include "common/Assert.h"
#include "common/CommonUtils.h"
#include "common/PrimeUtils.h"
#include "common/StreamContext.h"
#include "common/SeededKey.h"
#include "core/Execution.h"
#include "extension/BootScale.h"

namespace {

int Log2Scale(double scale) {
  // round log2(scale)
  return static_cast<int>(std::log2(scale) + 0.5);
}

inline void MixHash(uint64_t &h, uint64_t v) {
  v += 0x9e3779b97f4a7c15ULL;
  v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
  v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
  v ^= (v >> 31);
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}

template <typename word>
uint64_t FingerprintEvk(const cheddar::EvaluationKey<word> &evk) {
  uint64_t h = 0x517cc1b727220a95ULL;
  const cheddar::NPInfo np = evk.GetNP();
  MixHash(h, static_cast<uint64_t>(np.num_main_));
  MixHash(h, static_cast<uint64_t>(np.num_ter_));
  MixHash(h, static_cast<uint64_t>(np.num_aux_));
  MixHash(h, static_cast<uint64_t>(evk.GetBeta()));
  MixHash(h, static_cast<uint64_t>(evk.IsSeeded() ? 1 : 0));
  MixHash(h, static_cast<uint64_t>(evk.IsBxPacked() ? 1 : 0));
  MixHash(h, reinterpret_cast<uintptr_t>(evk.BxPackedMetaPtr()));
  for (const auto &v : evk.bx_) {
    MixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    MixHash(h, static_cast<uint64_t>(v.size()));
  }
  for (const auto &v : evk.bx_packed_) {
    MixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    MixHash(h, static_cast<uint64_t>(v.size()));
  }
  for (const auto &v : evk.ax_) {
    MixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    MixHash(h, static_cast<uint64_t>(v.size()));
  }
  MixHash(h, static_cast<uint64_t>(evk.HasHotAx() ? 1 : 0));
  for (const auto &v : evk.hot_ax_) {
    MixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    MixHash(h, static_cast<uint64_t>(v.size()));
  }
  for (const auto &v : evk.boot_ax_) {
    MixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    MixHash(h, static_cast<uint64_t>(v.size()));
  }
  if (evk.IsSeeded() && evk.Seed() != nullptr) {
    for (int i = 0; i < 8; ++i) MixHash(h, static_cast<uint64_t>(evk.Seed()[i]));
  }
  return h;
}

// The 4/3 CtS-first schedule with dense seeded keys was measured on
// sm_80 and sm_120. Keep other presets on their previous defaults.
template <typename word>
bool PreferBatchedBoot(const cheddar::Parameter<word> &param,
                       const cheddar::BootParameter &boot,
                       const cheddar::EvkMap<word> &keys) {
  if constexpr (!std::is_same_v<word, uint32_t>) return false;
  const char *fused = std::getenv("CHEDDAR_BSGS_FUSED");
  return param.degree_ == 65536 && param.dnum_ == 4 &&
         boot.num_cts_levels_ == 4 && boot.num_stc_levels_ == 3 &&
         (!fused || *fused != '0') &&
         keys.GetMultiplicationKey().IsSeeded();
}

int BootEvalModBatchWidth(bool prefer_batch) {
  const char *v = std::getenv("CHEDDAR_BOOT_EVALMOD_BATCH");
  if (v && *v) return std::max(1, std::atoi(v));
  return prefer_batch ? 2 : 1;
}

bool BootBatchGraphEnabled(bool prefer_batch) {
  const char *v = std::getenv("CHEDDAR_BOOT_BATCH_GRAPH");
  return v && *v ? std::atoi(v) != 0 : prefer_batch;
}

bool BootEvalModParallelEnabled() {
  const char *v = std::getenv("CHEDDAR_BOOT_EVALMOD_PARALLEL");
  return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

}  // namespace

namespace cheddar {

template <typename word>
struct BootContext<word>::BootGraphCache {
  struct Key {
    int batch_size = 1;
    int input_num_slots = 0;
    int num_slots = 0;
    int num_main = 0;
    int num_ter = 0;
    bool min_ks = false;
    uint64_t evk_fingerprint = 0;
    bool operator==(const Key &o) const {
      return batch_size == o.batch_size &&
             input_num_slots == o.input_num_slots &&
             num_slots == o.num_slots && num_main == o.num_main &&
             num_ter == o.num_ter && min_ks == o.min_ks &&
             evk_fingerprint == o.evk_fingerprint;
    }
  };

  struct Entry {
    Key key;
    cudaGraphExec_t exec = nullptr;
    bool uses_shared_stage = false;
    std::vector<Ciphertext<word>> own_stage_in;
    std::vector<Ciphertext<word>> own_stage_out;
    NPInfo in_np{0, 0, 0};
    NPInfo out_np{0, 0, 0};
    size_t in_bytes = 0;
    size_t out_bytes = 0;
    double out_scale = 0.0;
    ~Entry() {
      if (exec != nullptr) {
        (void)cudaGraphExecDestroy(exec);
        exec = nullptr;
      }
    }
  };

  static constexpr size_t kMaxEntries = 12;
  static constexpr size_t kMaxSharedBatch = 8;

  cudaStream_t stream = nullptr;
  cudaEvent_t ready_event = nullptr;
  cudaEvent_t in_copied_event = nullptr;
  cudaEvent_t res_ready_event = nullptr;
  cudaEvent_t done_event = nullptr;
  std::vector<Ciphertext<word>> shared_stage_in;
  std::vector<Ciphertext<word>> shared_stage_out;
  NPInfo shared_in_np{0, 0, 0};
  NPInfo shared_out_np{0, 0, 0};
  bool shared_stage_ready = false;
  std::vector<std::unique_ptr<Entry>> entries;
  std::map<std::pair<int, bool>, std::vector<std::pair<int, int>>> required_rot_cache;
  bool disabled = false;

  void EnsureSharedStage(const NPInfo &in_np, const NPInfo &out_np) {
    if (shared_stage_ready) return;
    shared_stage_in.resize(kMaxSharedBatch);
    shared_stage_out.resize(kMaxSharedBatch);
    for (size_t i = 0; i < kMaxSharedBatch; ++i) {
      shared_stage_in[i].RemoveRx();
      shared_stage_in[i].ModifyNP(in_np);
      shared_stage_out[i].RemoveRx();
      shared_stage_out[i].ModifyNP(out_np);
    }
    shared_in_np = in_np;
    shared_out_np = out_np;
    shared_stage_ready = true;
  }

  std::vector<Ciphertext<word>> &StageIn(Entry &e) {
    return e.uses_shared_stage ? shared_stage_in : e.own_stage_in;
  }
  std::vector<Ciphertext<word>> &StageOut(Entry &e) {
    return e.uses_shared_stage ? shared_stage_out : e.own_stage_out;
  }

  bool EnsureInitialized() {
    if (disabled) return false;
    gpu::InitializeStreams();
    if (stream != nullptr) return true;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&in_copied_event, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&res_ready_event, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
      DestroyResources();
      disabled = true;
      (void)cudaGetLastError();
      return false;
    }
    return true;
  }

  void ClearEntries() {
    if (stream != nullptr) {
      (void)cudaStreamSynchronize(stream);
    }
    entries.clear();
    shared_stage_in.clear();
    shared_stage_out.clear();
    shared_stage_ready = false;
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      (void)cudaDeviceGraphMemTrim(device);
    }
  }

  void DestroyResources() {
    ClearEntries();
    if (done_event != nullptr) {
      (void)cudaEventDestroy(done_event);
      done_event = nullptr;
    }
    if (res_ready_event != nullptr) {
      (void)cudaEventDestroy(res_ready_event);
      res_ready_event = nullptr;
    }
    if (in_copied_event != nullptr) {
      (void)cudaEventDestroy(in_copied_event);
      in_copied_event = nullptr;
    }
    if (ready_event != nullptr) {
      (void)cudaEventDestroy(ready_event);
      ready_event = nullptr;
    }
    if (stream != nullptr) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  ~BootGraphCache() { DestroyResources(); }
};

template <typename word>
BootContext<word>::~BootContext() {
  ClearGraphCache();
}

template <typename word>
void BootContext<word>::ClearGraphCache() const {
  if (graph_cache_) {
    graph_cache_->ClearEntries();
  }
}

template <typename word>
ContextPtr<word> BootContext<word>::GetContext() {
  return this->shared_from_this();
}

template <typename word>
ConstContextPtr<word> BootContext<word>::GetContext() const {
  return this->shared_from_this();
}

template <typename word>
std::shared_ptr<BootContext<word>> BootContext<word>::Create(
    const Parameter<word> &param, const BootParameter &boot_param) {
  boot_param.ValidateForContext(param.log_degree_,
                                param.default_encryption_level_);
  return std::shared_ptr<BootContext<word>>(
      new BootContext<word>(param, boot_param));
}

template <typename word>
std::shared_ptr<BootContext<word>> BootContext<word>::Create(
    const Parameter<word> &param, const BootParameter &boot_param,
    const BootExecutionPlan &execution_plan) {
  boot_param.ValidateForContext(param.log_degree_,
                                param.default_encryption_level_);
  return std::shared_ptr<BootContext<word>>(
      new BootContext<word>(param, boot_param, execution_plan));
}

template <typename word>
BootContext<word>::BootContext(const Parameter<word> &param,
                               const BootParameter &boot_param,
                               const BootExecutionPlan &execution_plan)
    : Base(param), execution_plan_{execution_plan}, boot_param_{boot_param} {
  this->boot_only_cache_ = std::is_same_v<word, uint32_t> &&
      !boot_param.stc_first_ && param.degree_ == 65536 && param.dnum_ == 4 &&
      param.max_level_ == 29 && boot_param.num_cts_levels_ == 4 &&
      boot_param.num_stc_levels_ == 3;
  if (this->boot_only_cache_) {
    this->boot_cache_bytes_ = HotEvkBudgetBytes();
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) ==
            cudaSuccess && major == 12)
      this->boot_hoist_l2_bytes_ = 56ULL << 20;
  }
  // Check if param and boot_param is consistent
  AssertTrue(param.max_level_ == boot_param.max_level_,
             "Parameter mismatch for BootContext");

  const double input_scale = boot_param.stc_first_
                                 ? param.GetScale(boot_param.GetInputLevel())
                                 : param.base_scale_;
  const int log_input_scale = Log2Scale(input_scale);

  std::vector<word> q0 = param.GetPrimeVector(param.LevelToNP(-1));
  double q0_prod = 1.0;
  for (word q : q0) {
    q0_prod *= q;
  }
  const int log_q0_prod = Log2Scale(q0_prod);
  AssertTrue(log_q0_prod <= 62, "Invalid q0_prod");
  AssertTrue(log_input_scale <= 62, "Invalid input scale");

  const int log_message_ratio = boot_param.log_message_ratio_;
  log_scaleup_ = log_q0_prod - log_input_scale - log_message_ratio;
  // The lift expects a message scale near q0 / message_ratio.
  const double scaleup =
      boot_param.stc_first_
          ? std::max(1.0,
                     std::round(q0_prod /
                                std::ldexp(input_scale, log_message_ratio)))
          : std::ldexp(1.0, log_scaleup_);
  AssertTrue(scaleup >= 1.0, "Invalid level zero scaleup");
  const double scaled_input = input_scale * scaleup;

  const double eval_mod_start_scale =
      GetBootEvalModStartScale(param, boot_param);
  int actual_K = (1 << boot_param.num_double_angle_) * boot_param.initial_K_;

  double eval_mod_end_scale = eval_mod_start_scale;
  int eval_mod_levels = boot_param.GetNumEvalModLevels();
  int eval_mod_start_level = boot_param.GetEvalModStartLevel();
  for (int i = 0; i < eval_mod_levels; i++) {
    eval_mod_end_scale = eval_mod_end_scale * eval_mod_end_scale /
                         param.GetRescalePrimeProd(eval_mod_start_level - i);
  }

  // See the development notes for details
  cts_const_ =
      (eval_mod_start_scale / this->param_.degree_) / (q0_prod * actual_K);
  const double output_scale = param.GetScale(boot_param.GetEndLevel());
  if (boot_param.stc_first_) {
    // StC supplies the fractional part of the normalization before the lift.
    stc_const_ = q0_prod / std::ldexp(scaled_input, log_message_ratio);
    eval_mod_gain_ =
        std::ldexp(output_scale, log_message_ratio) / eval_mod_end_scale;
  } else {
    stc_const_ = (q0_prod * output_scale) / (eval_mod_end_scale * scaled_input);
    eval_mod_gain_ = 1.0;
  }

  this->encoder_.EncodeConstant(scaleup_const_, -1, 1.0, scaleup);

  // Populating mod_max_intt_const_;

  int num_base = q0.size();
  HostVector<word> intt_const(num_base, 1);
  for (int i = 0; i < num_base; i++) {
    word mod_prime = q0[i];
    for (int j = 0; j < num_base; j++) {
      if (i != j)
        intt_const[i] = primeutil::MultMod(intt_const[i], q0[j], mod_prime);
    }
    intt_const[i] = primeutil::MultMod(
        intt_const[i], static_cast<word>(this->param_.degree_), mod_prime);
    intt_const[i] = primeutil::InvMod(intt_const[i], mod_prime);
  }
  CopyHostToDevice(mod_max_intt_const_, intt_const);
}

template <typename word>
double BootContext<word>::GetCtSConst() const {
  return cts_const_;
}

template <typename word>
double BootContext<word>::GetStCConst(BootVariant variant) const {
  return (variant == BootVariant::kImaginaryRemoving ||
          variant == BootVariant::kMergeTwoReal)
             ? stc_const_ / 2
             : stc_const_;
}

template <typename word>
int BootContext<word>::GetBootEnabledNumSlots(int num_slots) const {
  int orig_num_slots = num_slots;
  int half_degree = this->param_.degree_ / 2;
  AssertTrue(num_slots <= half_degree, "num_slots exceeds max_num_slots");
  AssertTrue(IsPowOfTwo(num_slots), "Num slots must be power of 2");
  if (!IsBootPrepared(num_slots)) {
    Warn("BootContext not prepared for num slots: " +
         std::to_string(num_slots));
    num_slots *= 2;
    while (num_slots <= half_degree) {
      if (IsBootPrepared(num_slots)) {
        Warn("Using BootContext prepared for num slots: " +
             std::to_string(num_slots));
        break;
      }
      num_slots *= 2;
    }
    if (num_slots > half_degree) {
      Fail("No BootContext available for num slots: " +
           std::to_string(orig_num_slots));
    }
  }
  return num_slots;
}

template <typename word>
void BootContext<word>::PrepareEvalMod() {
  if (eval_mod_ != nullptr) {
    Warn("EvalMod already prepared");
    return;
  }
  eval_mod_ = std::make_unique<EvalMod<word>>(GetContext(), boot_param_,
                                              eval_mod_gain_);
}

template <typename word>
void BootContext<word>::PrepareEvalSpecialFFT(int num_slots,
                                              BootVariant variant) {
  AssertTrue(IsPowOfTwo(num_slots), "Only power-of-two slots are supported");
  AssertTrue(!boot_param_.stc_first_ || variant == BootVariant::kNormal,
             "StC-first bootstrapping requires the normal variant");
  if (eval_fft_.count(num_slots)) return;
  const auto &bp = boot_param_;
  const auto &param = this->param_;
  // In the short StC-first chain, group sparse IFFT stages into three
  // phases instead of four. The saved level pays for the [1, i] plaintext
  // after EvalMod. The application still sees exactly levels 17 through 3.
  const bool packed = sizeof(word) == 4 && bp.stc_first_ &&
      param.degree_ == 65536 && param.dnum_ == 4 && num_slots <= 8192 &&
      bp.max_level_ == 29 && bp.num_cts_levels_ == 4 && bp.num_stc_levels_ == 3 &&
      bp.GetEndLevel() == 17 && bp.log_message_ratio_ == 11 &&
      !execution_plan_.HasFFTOverrides();
  if (packed) {
    BootParameter sparse(bp.max_level_, bp.num_cts_levels_ - 1,
                         bp.num_stc_levels_, bp.mod_coefficients_,
                         bp.log_message_ratio_, bp.num_double_angle_,
                         bp.initial_K_, true);
    const int merge_level = sparse.GetEndLevel();
    if (!sparse_eval_mod_) {
      // The extra top prime pair is 60 bits. Reverse the scale recurrence
      // to keep the output near 2^58 over the eight polynomial levels.
      std::vector<double> products;
      for (int l = sparse.GetEvalModStartLevel(); l > merge_level; --l)
        products.push_back(param.GetRescalePrimeProd(l));
      double start = SelectBootEvalModStartScale(products, std::ldexp(1., 58), false);
      sparse_eval_mod_ = std::make_unique<EvalMod<word>>(GetContext(), sparse, 1., start);
    }
    const double cts = GetCtSConst() * sparse_eval_mod_->start_scale_ /
                       GetBootEvalModStartScale(param, bp);
    std::vector<Complex> phases(2 * num_slots, Complex(0, 1));
    std::fill_n(phases.begin(), num_slots, Complex(1, 0));
    // With unit EvalMod gain, the effective message scale is S_end / R.
    const double scale = std::ldexp(param.GetScale(bp.GetEndLevel()),
                                    bp.log_message_ratio_) *
                         param.GetRescalePrimeProd(merge_level) /
                         sparse_eval_mod_->end_scale_;
    Pt merge;
    this->encoder_.Encode(merge, merge_level, scale, phases);
    eval_fft_.try_emplace(num_slots, GetContext(), sparse, num_slots, cts,
                          GetStCConst(variant), execution_plan_, true);
    sparse_recombine_.emplace(num_slots, std::move(merge));
  } else {
    eval_fft_.try_emplace(num_slots, GetContext(), bp, num_slots,
                          GetCtSConst(), GetStCConst(variant), execution_plan_);
  }
  boot_variant_.try_emplace(num_slots, variant);
}

template <typename word>
bool BootContext<word>::IsBootPrepared(int num_slots) const {
  return (eval_mod_ != nullptr) &&
         (eval_fft_.find(num_slots) != eval_fft_.end());
}

template <typename word>
void BootContext<word>::AddRequiredRotations(EvkRequest &req, int num_slots,
                                             bool min_ks) const {
  int max_num_slots = this->param_.degree_ / 2;
  num_slots = GetBootEnabledNumSlots(num_slots);
  // Trace and rotations for possible slot modification after StC
  for (int ns = num_slots; ns < max_num_slots; ns *= 2) {
    req.AddRequest(ns, boot_param_.GetMaxLevel());
  }
  eval_fft_.at(num_slots).AddRequiredRotations(req, min_ks);
}

template <typename word>
void BootContext<word>::ModUpToMax(Ct &res, const Ct &input,
                                   const EvkMap<word> &evk_map) const {
  const int L = this->param_.L_;
  const int alpha = this->param_.alpha_;
  const int degree = this->param_.degree_;
  NPInfo np = this->param_.LevelToNP(-1);
  AssertTrue(input.GetNP() == np, "ModUpToMax: input NP mismatch");
  AssertTrue(!input.HasRx(), "ModUpToMax: input has Rx");
  res.RemoveRx();
  res.ModifyNP(np);
  res.SetNumSlots(input.GetNumSlots());
  res.SetScale(input.GetScale());

  bool sse = this->param_.IsUsingSparseSecretEncapsulation();

  // SSE case
  const Ct *working_ct = &input;
  if (sse) {
    // Dense to sparse key-switch
    const auto &dts_key = evk_map.GetDenseToSparseKey();

    // DtS key-switch
    this->MultKey(res, input, dts_key);
    working_ct = &res;
  }
  // ModUpToMax sequence
  Dv tmp_bx(L * degree);
  int tmp_ax_num_aux = sse ? alpha : 0;
  Dv tmp_ax((L + tmp_ax_num_aux) * degree);

  DvView<word> res_bx_view = res.BxView();
  DvView<word> res_ax_view = res.AxView();
  DvView<word> tmp_bx_view = tmp_bx.View(0);
  DvView<word> tmp_ax_view = tmp_ax.View(tmp_ax_num_aux * degree);

  // Batched INTTAndMultConst (bx + ax in 1 launch) + ModUpToMaxPair (1 launch)
  NPInfo max_level_np = this->param_.LevelToNP(this->param_.max_level_);
  word *intt_dst[2] = {res_bx_view.data(), res_ax_view.data()};
  const word *intt_src[2] = {working_ct->BxConstView().data(),
                             working_ct->AxConstView().data()};
  this->ntt_handler_.INTTAndMultConstBatch(
      intt_dst, intt_src, 2, np, mod_max_intt_const_.ConstView(0), false,
      ActiveStream());
  this->elem_handler_.ModUpToMaxPair(tmp_bx_view, tmp_ax_view,
                                     res.BxConstView(), res.AxConstView());
  NPInfo max_level_ax_np = max_level_np;
  max_level_ax_np.num_aux_ = tmp_ax_num_aux;
  gpu::parallel(
      [&]() {
        this->ntt_handler_.NTT(tmp_bx_view, max_level_np, tmp_bx.ConstView(0),
                               true);
      },
      [&]() {
        this->ntt_handler_.NTT(tmp_ax_view, max_level_ax_np,
                               tmp_ax.ConstView(tmp_ax_num_aux * degree), true);
      });
  max_level_np = max_level_ax_np;

  if (sse) {
    // StD key-switch: fused PMult + tmp_bx*p_prod add (1 launch instead of 2)
    const auto &std_key = evk_map.GetSparseToDenseKey();
    const auto &std_mod_switcher = this->GetStDModSwitchHandler();
    Ct tmp_std(max_level_np);
    std::vector<DvView<word>> tmp_std_view = tmp_std.ViewVector();
    NPInfo max_level_q_np = max_level_np;
    max_level_q_np.num_aux_ = 0;
    this->elem_handler_.PMultAddPProd(
        tmp_std_view, max_level_np, std_key.ConstViewVector(0),
        tmp_ax.ConstView(tmp_ax_num_aux * degree), tmp_bx.ConstView(0),
        this->GetPProd(max_level_q_np));
    max_level_np.num_aux_ = 0;
    // ModDown
    res.ModifyNP(max_level_np);
    DvView<word> final_bx_view = res.BxView();
    DvView<word> final_ax_view = res.AxView();
    const DvView<word> result_views[2] = {final_bx_view, final_ax_view};
    word *result_ptrs[2] = {final_bx_view.data(), final_ax_view.data()};
    const word *source_ptrs[2] = {tmp_std.BxConstView().data(),
                                  tmp_std.AxConstView().data()};
    std_mod_switcher.ModDownBatch(result_views, result_ptrs, source_ptrs, 2,
                                  tmp_std.GetNP(), ActiveStream());
  } else {
    res.bx_ = std::move(tmp_bx);
    res.ax_ = std::move(tmp_ax);
    res.ModifyNP(max_level_np);
  }
}

template <typename word>
void BootContext<word>::ModUpToMaxBatch(std::vector<Ct *> &res,
                                        const std::vector<const Ct *> &inputs,
                                        const EvkMap<word> &evk_map) const {
  const size_t B = inputs.size();
  AssertTrue(res.size() == B && B > 0, "ModUpToMaxBatch: size mismatch");
  if (B == 1) {
    ModUpToMax(*res[0], *inputs[0], evk_map);
    return;
  }
  const int L = this->param_.L_;
  const int alpha = this->param_.alpha_;
  const int degree = this->param_.degree_;
  NPInfo np = this->param_.LevelToNP(-1);
  for (size_t b = 0; b < B; ++b) {
    AssertTrue(inputs[b]->GetNP() == np && !inputs[b]->HasRx(),
               "ModUpToMaxBatch: invalid input");
    res[b]->RemoveRx();
    res[b]->ModifyNP(np);
    res[b]->SetNumSlots(inputs[b]->GetNumSlots());
    res[b]->SetScale(inputs[b]->GetScale());
  }

  const bool sse = this->param_.IsUsingSparseSecretEncapsulation();
  std::vector<const Ct *> working(B, nullptr);
  if (sse) {
    const auto &dts_key = evk_map.GetDenseToSparseKey();
    this->MultKeyBatch(res, inputs, dts_key);
    for (size_t b = 0; b < B; ++b) working[b] = res[b];
  } else {
    for (size_t b = 0; b < B; ++b) working[b] = inputs[b];
  }

  const int tmp_ax_num_aux = sse ? alpha : 0;
  std::vector<Dv> tmp_bx;
  std::vector<Dv> tmp_ax;
  tmp_bx.reserve(B);
  tmp_ax.reserve(B);
  std::vector<word *> intt_dst(2 * B);
  std::vector<const word *> intt_src(2 * B);
  for (size_t b = 0; b < B; ++b) {
    tmp_bx.emplace_back(L * degree);
    tmp_ax.emplace_back((L + tmp_ax_num_aux) * degree);
    intt_dst[2 * b] = res[b]->BxView().data();
    intt_dst[2 * b + 1] = res[b]->AxView().data();
    intt_src[2 * b] = working[b]->BxConstView().data();
    intt_src[2 * b + 1] = working[b]->AxConstView().data();
  }
  this->ntt_handler_.INTTAndMultConstBatch(
      intt_dst.data(), intt_src.data(), static_cast<int>(2 * B), np,
      mod_max_intt_const_.ConstView(0), false, ActiveStream());

  NPInfo max_level_np_q = this->param_.LevelToNP(this->param_.max_level_);
  NPInfo max_level_np_qp = max_level_np_q;
  max_level_np_qp.num_aux_ = tmp_ax_num_aux;
  for (size_t b = 0; b < B; ++b) {
    DvView<word> bx_v = tmp_bx[b].View(0);
    DvView<word> ax_v = tmp_ax[b].View(tmp_ax_num_aux * degree);
    this->elem_handler_.ModUpToMaxPair(bx_v, ax_v, res[b]->BxConstView(),
                                       res[b]->AxConstView());
    this->ntt_handler_.NTT(bx_v, max_level_np_q, tmp_bx[b].ConstView(0), true);
    this->ntt_handler_.NTT(ax_v, max_level_np_qp,
                           tmp_ax[b].ConstView(tmp_ax_num_aux * degree), true);
  }

  if (sse) {
    const auto &std_key = evk_map.GetSparseToDenseKey();
    const auto &std_mod_switcher = this->GetStDModSwitchHandler();
    std::vector<Ct> tmp_std(B);
    std::vector<std::vector<DvView<word>>> tmp_std_views(B);
    std::vector<DvConstView<word>> pt_views;
    std::vector<DvConstView<word>> orig_bx_views;
    pt_views.reserve(B);
    orig_bx_views.reserve(B);
    for (size_t b = 0; b < B; ++b) {
      tmp_std[b].ModifyNP(max_level_np_qp);
      tmp_std_views[b] = tmp_std[b].ViewVector();
      pt_views.push_back(tmp_ax[b].ConstView(tmp_ax_num_aux * degree));
      orig_bx_views.push_back(tmp_bx[b].ConstView(0));
    }
    this->elem_handler_.PMultAddPProdBatch(
        tmp_std_views, max_level_np_qp, std_key.ConstViewVector(0), pt_views,
        orig_bx_views, this->GetPProd(max_level_np_q));

    // Free tmp_bx / tmp_ax before ModDownBatch to minimize peak VRAM.
    tmp_bx.clear();
    tmp_ax.clear();

    std::vector<DvView<word>> md_views;
    std::vector<word *> md_dst;
    std::vector<const word *> md_src;
    md_views.reserve(2 * B);
    md_dst.reserve(2 * B);
    md_src.reserve(2 * B);
    for (size_t b = 0; b < B; ++b) {
      res[b]->ModifyNP(max_level_np_q);
      auto bx = res[b]->BxView();
      auto ax = res[b]->AxView();
      md_views.push_back(bx);
      md_views.push_back(ax);
      md_dst.push_back(bx.data());
      md_dst.push_back(ax.data());
      md_src.push_back(tmp_std[b].BxConstView().data());
      md_src.push_back(tmp_std[b].AxConstView().data());
    }
    std_mod_switcher.ModDownBatch(md_views.data(), md_dst.data(), md_src.data(),
                                  static_cast<int>(2 * B), max_level_np_qp,
                                  ActiveStream(), this->boot_hoist_l2_bytes_);
  } else {
    for (size_t b = 0; b < B; ++b) {
      res[b]->bx_ = std::move(tmp_bx[b]);
      res[b]->ax_ = std::move(tmp_ax[b]);
      res[b]->ModifyNP(max_level_np_q);
    }
  }
}

template <typename word>
void BootContext<word>::CoeffToSlot(Ct &res, int num_slots, const Ct &input,
                                    const EvkMap<word> &evk_map,
                                    bool min_ks /*= false*/) const {
  eval_fft_.at(num_slots).EvaluateCtS(GetContext(), res, input, evk_map,
                                      min_ks);
}

template <typename word>
void BootContext<word>::CoeffToSlotBatch(std::vector<Ct *> &res, int num_slots,
                                         const std::vector<const Ct *> &inputs,
                                         const EvkMap<word> &evk_map,
                                         bool min_ks /*= false*/) const {
  eval_fft_.at(num_slots).EvaluateCtSBatch(GetContext(), res, inputs, evk_map,
                                           min_ks);
}

template <typename word>
void BootContext<word>::SlotToCoeff(Ct &res, int num_slots, const Ct &input,
                                    const EvkMap<word> &evk_map,
                                    bool min_ks /*= false*/) const {
  eval_fft_.at(num_slots).EvaluateStC(GetContext(), res, input, evk_map,
                                      min_ks);
}

template <typename word>
void BootContext<word>::SlotToCoeffBatch(std::vector<Ct *> &res, int num_slots,
                                         const std::vector<const Ct *> &inputs,
                                         const EvkMap<word> &evk_map,
                                         bool min_ks /*= false*/) const {
  eval_fft_.at(num_slots).EvaluateStCBatch(GetContext(), res, inputs, evk_map,
                                           min_ks);
}

template <typename word>
void BootContext<word>::EvaluateMod(Ct &res, const Ct &input,
                                    const Evk &mult_key) const {
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");
  this->AssertSameScale(input, eval_mod_->start_scale_);
  eval_mod_->Evaluate(GetContext(), res, input, mult_key);
  this->AssertSameScale(res, eval_mod_->end_scale_);
}

template <typename word>
void BootContext<word>::EvaluateModBatch(const std::vector<Ct *> &res,
                                         const std::vector<const Ct *> &inputs,
                                         const Evk &mult_key) const {
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");
  for (const Ct *in : inputs) {
    this->AssertSameScale(*in, eval_mod_->start_scale_);
  }
  eval_mod_->EvaluateBatch(GetContext(), res, inputs, mult_key);
  for (const Ct *out : res) {
    this->AssertSameScale(*out, eval_mod_->end_scale_);
  }
}

// The packed CtS output repeats [z, -iz]. Adding its conjugate extracts
// [2 Re z, 2 Im z] with exactly the same normalization as UnpackRI.
template <typename word>
void BootContext<word>::FinishSparse(std::vector<Ct *> &res,
                                     std::vector<const Ct *> inputs,
                                     int num_slots,
                                     const EvkMap<word> &keys) const {
  const size_t width = BootEvalModBatchWidth(
      PreferBatchedBoot(this->param_, boot_param_, keys));
  if (res.size() == 1)
    this->HConjAdd(*res[0], *inputs[0], *inputs[0], keys.GetConjugationKey());
  else
    this->HConjAddBatch(res, inputs, keys.GetConjugationKey());
  for (size_t off = 0; off < res.size(); off += width) {
    auto end = res.begin() + std::min(off + width, res.size());
    std::vector<Ct *> part(res.begin() + off, end);
    std::vector<const Ct *> src(part.begin(), part.end());
    sparse_eval_mod_->EvaluateBatch(GetContext(), part, src, keys.GetMultiplicationKey());
  }
  const auto &merge = sparse_recombine_.at(num_slots);
  for (auto *ct : res) {
    Ct product;
    this->Mult(product, *ct, merge);
    this->Rescale(*ct, product);
  }
  inputs.assign(res.begin(), res.end());
  if (res.size() == 1)
    this->HRotAdd(*res[0], *res[0], *res[0], keys.GetRotationKey(num_slots), num_slots);
  else
    this->HRotAddBatch(res, inputs, keys.GetRotationKey(num_slots), num_slots);
}

template <typename word>
void BootContext<word>::BootLevelZeroImpl(Ct &res, const Ct &input,
                                          const EvkMap<word> &evk_map,
                                          bool min_ks) const {
  int half_degree = this->param_.degree_ / 2;
  int input_num_slots = input.GetNumSlots();
  int num_slots = GetBootEnabledNumSlots(input_num_slots);
  const bool stc_first = boot_param_.stc_first_;
  const bool full_slot = (num_slots == half_degree);
  const bool separate_real_imag = stc_first || full_slot;

  // 0. Optional StC (for StC-first) + scale up on base modulus.
  Ct main_ct;
  const Ct *working_ct = &input;
  if (stc_first) {
    this->AssertSameScale(input,
                          this->param_.GetScale(boot_param_.GetInputLevel()));
    if (input_num_slots != num_slots) {
      this->Copy(main_ct, input);
      main_ct.SetNumSlots(num_slots);
      working_ct = &main_ct;
    }
    SlotToCoeff(main_ct, num_slots, *working_ct, evk_map, min_ks);
    working_ct = &main_ct;
  }

  NPInfo min_np = this->param_.LevelToNP(-1);
  AssertTrue(min_np.IsSubsetOf(working_ct->GetNP()), "Boot: Invalid input NP");
  this->MultUnsafe(main_ct, *working_ct, scaleup_const_, -1);

  // 1. ModUpToMax with optional DtS/StD key-switch + Trace
  ModUpToMax(main_ct, main_ct, evk_map);

  // Perform trace
  main_ct.SetNumSlots(half_degree);
  Trace(main_ct, num_slots, (half_degree / num_slots), main_ct, evk_map);
  main_ct.SetNumSlots(num_slots);

  // 2. Perform CtS
  CoeffToSlot(main_ct, num_slots, main_ct, evk_map, min_ks);

  // 3. Extract real/imag part and perform EvalMod
  const bool packed = sparse_recombine_.count(num_slots);
  main_ct.SetScale(packed ? sparse_eval_mod_->start_scale_ : eval_mod_->start_scale_);
  if (packed) {
    std::vector<Ct *> dst{&res};
    FinishSparse(dst, {&main_ct}, num_slots, evk_map);
  } else if (separate_real_imag) {
    const bool remove_imaginary =
        boot_variant_.at(num_slots) == BootVariant::kImaginaryRemoving;
    if (remove_imaginary) {
      this->HConjAdd(res, main_ct, main_ct, evk_map.GetConjugationKey());
      EvaluateMod(res, res, evk_map.GetMultiplicationKey());
    } else {
      Ct ct_conj;
      this->HConj(ct_conj, main_ct, evk_map.GetConjugationKey());
      this->UnpackRI(res, ct_conj, main_ct, ct_conj);
      if (BootEvalModBatchWidth(PreferBatchedBoot(
              this->param_, boot_param_, evk_map)) >= 2) {
        std::vector<Ct *> em_dst{&res, &ct_conj};
        std::vector<const Ct *> em_src{&res, &ct_conj};
        EvaluateModBatch(em_dst, em_src, evk_map.GetMultiplicationKey());
      } else if (BootEvalModParallelEnabled()) {
        gpu::parallel(
            [&]() { EvaluateMod(res, res, evk_map.GetMultiplicationKey()); },
            [&]() {
              EvaluateMod(ct_conj, ct_conj, evk_map.GetMultiplicationKey());
            });
      } else {
        EvaluateMod(res, res, evk_map.GetMultiplicationKey());
        EvaluateMod(ct_conj, ct_conj, evk_map.GetMultiplicationKey());
      }
      this->PairPack(res, res, ct_conj);
    }
  } else {
    // Can merge real and imag part using extra slots
    this->HConjAdd(res, main_ct, main_ct, evk_map.GetConjugationKey());
    EvaluateMod(res, res, evk_map.GetMultiplicationKey());
  }

  // 4. Finally, perform StC (CtS-first only)
  if (!stc_first) {
    SlotToCoeff(res, num_slots, res, evk_map, min_ks);
  }

  if (boot_variant_.at(num_slots) == BootVariant::kImaginaryRemoving) {
    // res += HConJ(res)
    this->HConjAdd(res, res, res, evk_map.GetConjugationKey());
  }
  // For kNormal of kMergeTwoReal, no additional operation is needed inside
  // this function. For kMergeTwoReal, extra ops are required after returing.

  // Restore num slots and set scale (just in case)
  res.SetNumSlots(input_num_slots);
  double final_scale = this->param_.GetScale(boot_param_.GetEndLevel());
  res.SetScale(final_scale);
}

template <typename word>
void BootContext<word>::BootBatchLevelZeroImpl(
    std::vector<Ct *> &res, const std::vector<const Ct *> &inputs,
    const EvkMap<word> &evk_map, bool min_ks) const {
  const size_t B = inputs.size();
  AssertTrue(res.size() == B && B > 0, "BootBatchLevelZeroImpl: size mismatch");
  if (B == 1) {
    BootLevelZeroImpl(*res[0], *inputs[0], evk_map, min_ks);
    return;
  }
  const int half_degree = this->param_.degree_ / 2;
  const int input_num_slots = inputs[0]->GetNumSlots();
  const int num_slots = GetBootEnabledNumSlots(input_num_slots);
  const bool stc_first = boot_param_.stc_first_;
  const bool full_slot = (num_slots == half_degree);
  const bool separate_real_imag = stc_first || full_slot;
  const NPInfo min_np = this->param_.LevelToNP(-1);

  // 0. Optional StC (for StC-first) + scale up (at L=-1, 2 limbs).
  std::vector<Ct> main_cts(B);
  std::vector<Ct *> main_ptrs(B);
  std::vector<const Ct *> main_cptrs(B);
  for (size_t b = 0; b < B; ++b) {
    main_ptrs[b] = &main_cts[b];
    main_cptrs[b] = &main_cts[b];
  }
  if (stc_first) {
    std::vector<const Ct *> stc_inputs = inputs;
    for (size_t b = 0; b < B; ++b) {
      this->AssertSameScale(
          *inputs[b], this->param_.GetScale(boot_param_.GetInputLevel()));
      if (input_num_slots != num_slots) {
        this->Copy(main_cts[b], *inputs[b]);
        main_cts[b].SetNumSlots(num_slots);
        stc_inputs[b] = &main_cts[b];
      }
    }
    SlotToCoeffBatch(main_ptrs, num_slots, stc_inputs, evk_map, min_ks);
    for (size_t b = 0; b < B; ++b) {
      AssertTrue(min_np.IsSubsetOf(main_cts[b].GetNP()),
                 "BootBatch: Invalid StC output NP");
      this->MultUnsafe(main_cts[b], main_cts[b], scaleup_const_, -1);
    }
  } else {
    for (size_t b = 0; b < B; ++b) {
      AssertTrue(min_np.IsSubsetOf(inputs[b]->GetNP()),
                 "BootBatch: Invalid input NP");
      this->MultUnsafe(main_cts[b], *inputs[b], scaleup_const_, -1);
    }
  }

  // 1. Batched ModUpToMax (DtS + INTTBatch + StD PMultAddPProdBatch + ModDownBatch).
  ModUpToMaxBatch(main_ptrs, main_cptrs, evk_map);

  // 2. Batched Trace.
  for (size_t b = 0; b < B; ++b) main_cts[b].SetNumSlots(half_degree);
  TraceBatch(main_ptrs, num_slots, (half_degree / num_slots), main_cptrs,
             evk_map);
  for (size_t b = 0; b < B; ++b) main_cts[b].SetNumSlots(num_slots);

  // 3. Batched CtS (HoistHandler::EvaluateBatch amortizing baby & giant EVKs).
  CoeffToSlotBatch(main_ptrs, num_slots, main_cptrs, evk_map, min_ks);

  // 4. Batched HConj + UnpackRI + EvalModBatch + PairPack.
  const bool packed = sparse_recombine_.count(num_slots);
  for (Ct &ct : main_cts)
    ct.SetScale(packed ? sparse_eval_mod_->start_scale_ : eval_mod_->start_scale_);
  const size_t em_chunk = BootEvalModBatchWidth(
      PreferBatchedBoot(this->param_, boot_param_, evk_map));
  if (packed) {
    FinishSparse(res, main_cptrs, num_slots, evk_map);
  } else if (separate_real_imag) {
    const bool remove_imaginary =
        boot_variant_.at(num_slots) == BootVariant::kImaginaryRemoving;
    if (remove_imaginary) {
      this->HConjAddBatch(res, main_cptrs, evk_map.GetConjugationKey());
      main_cts.clear();
      for (size_t off = 0; off < B; off += em_chunk) {
        const size_t n = std::min(em_chunk, B - off);
        std::vector<Ct *> sub_dst(res.begin() + off, res.begin() + off + n);
        std::vector<const Ct *> sub_src(sub_dst.begin(), sub_dst.end());
        EvaluateModBatch(sub_dst, sub_src, evk_map.GetMultiplicationKey());
      }
    } else {
      std::vector<Ct> conj_cts(B);
      std::vector<Ct *> conj_ptrs(B);
      for (size_t b = 0; b < B; ++b) conj_ptrs[b] = &conj_cts[b];
      this->HConjBatch(conj_ptrs, main_cptrs, evk_map.GetConjugationKey());
      std::vector<const Ct *> conj_cptrs(conj_ptrs.begin(), conj_ptrs.end());
      this->UnpackRIBatch(res, conj_ptrs, main_cptrs, conj_cptrs);
      main_cts.clear();

      std::vector<Ct *> all_em_dst;
      all_em_dst.reserve(2 * B);
      for (size_t b = 0; b < B; ++b) {
        all_em_dst.push_back(res[b]);
        all_em_dst.push_back(&conj_cts[b]);
      }
      for (size_t off = 0; off < all_em_dst.size(); off += em_chunk) {
        const size_t n = std::min(em_chunk, all_em_dst.size() - off);
        std::vector<Ct *> sub_dst(all_em_dst.begin() + off,
                                  all_em_dst.begin() + off + n);
        std::vector<const Ct *> sub_src(sub_dst.begin(), sub_dst.end());
        EvaluateModBatch(sub_dst, sub_src, evk_map.GetMultiplicationKey());
      }
      for (size_t b = 0; b < B; ++b) {
        this->PairPack(*res[b], *res[b], conj_cts[b]);
      }
    }
  } else {
    this->HConjAddBatch(res, main_cptrs, evk_map.GetConjugationKey());
    main_cts.clear();
    for (size_t off = 0; off < B; off += em_chunk) {
      const size_t n = std::min(em_chunk, B - off);
      std::vector<Ct *> sub_dst(res.begin() + off, res.begin() + off + n);
      std::vector<const Ct *> sub_src(sub_dst.begin(), sub_dst.end());
      EvaluateModBatch(sub_dst, sub_src, evk_map.GetMultiplicationKey());
    }
  }

  // 5. Batched StC (CtS-first only).
  std::vector<const Ct *> res_cptrs(res.begin(), res.end());
  if (!stc_first) {
    SlotToCoeffBatch(res, num_slots, res_cptrs, evk_map, min_ks);
  }

  if (boot_variant_.at(num_slots) == BootVariant::kImaginaryRemoving) {
    res_cptrs.assign(res.begin(), res.end());
    this->HConjAddBatch(res, res_cptrs, evk_map.GetConjugationKey());
  }

  const double final_scale = this->param_.GetScale(boot_param_.GetEndLevel());
  for (size_t b = 0; b < B; ++b) {
    res[b]->SetNumSlots(input_num_slots);
    res[b]->SetScale(final_scale);
  }
}

template <typename word>
void BootContext<word>::PromoteBootRotations(
    const EvkMap<word> &keys,
    const std::vector<std::pair<int, int>> &rotations) const {
  if (!this->boot_only_cache_) {
    this->MaybePromoteHotEvk(keys.GetMultiplicationKey(), true);
    this->MaybePromoteHotEvk(keys.GetConjugationKey(), true);
    if (this->param_.IsUsingSparseSecretEncapsulation()) {
      this->MaybePromoteHotEvk(keys.GetDenseToSparseKey(), true);
      this->MaybePromoteHotEvk(keys.GetSparseToDenseKey(), true);
    }
    for (const auto &[rot, _lvl] : rotations)
      this->MaybePromoteHotEvk(keys.GetRotationKey(rot), true);
    return;
  }
  if (!this->boot_cache_bytes_) return;
  // When 32K full-slot bootstrapping is prepared (PRISMMOE default and
  // multi-slot benchmarks), promote 32K's exact rotation set & levels directly
  // so sparse slots (256/2048/8192) running earlier never starve 32K's budget.
  std::vector<std::pair<int, int>> pinned_32k;
  const std::vector<std::pair<int, int>> *active_rots = &rotations;
  if (eval_fft_.count(32768) != 0) {
    EvkRequest req32k;
    AddRequiredRotations(req32k, 32768, /*min_ks=*/false);
    pinned_32k.reserve(req32k.size());
    for (const auto &[rot, lvl] : req32k) {
      if (rot > 0 && keys.find(rot) != keys.end()) {
        pinned_32k.emplace_back(rot, lvl);
      }
    }
    std::sort(pinned_32k.begin(), pinned_32k.end());
    if (!pinned_32k.empty()) active_rots = &pinned_32k;
  }
  auto find_level = [&](int rot) -> int {
    auto it = std::lower_bound(
        active_rots->begin(), active_rots->end(), rot,
        [](const std::pair<int, int> &p, int r) { return p.first < r; });
    return (it != active_rots->end() && it->first == rot) ? it->second : -1;
  };
  auto promote_exact = [&](int rot, int level) {
    if (level < 0) return;
    const NPInfo np = this->param_.LevelToNP(level);
    const int po = this->param_.GetMaxNumTer() - np.num_ter_;
    const int need_q = po + np.GetNumQ();
    const int digits = DivCeil(need_q, this->param_.alpha_);
    this->MaybePromoteHotEvk(keys.GetRotationKey(rot), true, digits, need_q);
  };
  // Promote complete baby-step groups in ROI order using exact per-rotation
  // Q-limb counts from EvkRequest so no VRAM is wasted on unused Q limbs:
  // 1) rot 1..15 (shared by CtS L26 [42Q, 4d] and StC L17 [24Q, 2d], 810 MiB)
  // 2) CtS L28 (256..1792, 46Q, 4d, 406 MiB)
  // 3) CtS L29 (2048..14336, 46Q, 4d, 406 MiB)
  // 4) CtS L27 (16..240, 44Q, 4d, 840 MiB, when cap >= 2680 MiB; also covers
  //    7 of StC L16 baby steps and CtS L26 / StC L17 giant steps)
  // 5) Remaining StC L16 (32..480, 22Q, 2d) and StC L15 (1024..15360, 20Q, 2d)
  // 6) Remaining requested rotations (giant steps), lowest level first.
  for (int i = 1; i <= 15; ++i) {
    promote_exact(i, find_level(i));
  }
  if (this->boot_cache_bytes_ >= (1980ULL << 20)) {
    for (int rot = 256; rot < 2048; rot += 256) {
      promote_exact(rot, find_level(rot));
    }
  }
  if (this->boot_cache_bytes_ >= (1650ULL << 20)) {
    for (int rot = 2048; rot < 16384; rot += 2048) {
      promote_exact(rot, find_level(rot));
    }
  }
  if (this->boot_cache_bytes_ >= (2680ULL << 20)) {
    for (int rot = 16; rot < 256; rot += 16) {
      promote_exact(rot, find_level(rot));
    }
  }
  for (int stride : {32, 1024}) {
    for (int i = 1; i <= 15; ++i) {
      const int rot = i * stride;
      const int lvl = find_level(rot);
      if (lvl < 0) continue;
      if (keys.GetRotationKey(rot).boot_ax_.empty()) {
        const NPInfo np = this->param_.LevelToNP(std::min(lvl, 17));
        const int po = this->param_.GetMaxNumTer() - np.num_ter_;
        const int need_q = po + np.GetNumQ();
        const int digits = DivCeil(need_q, this->param_.alpha_);
        this->MaybePromoteHotEvk(keys.GetRotationKey(rot), true, digits,
                                 need_q);
      }
    }
  }
  std::vector<std::pair<int, int>> rem;
  rem.reserve(active_rots->size());
  for (const auto &[rot, lvl] : *active_rots) {
    if (lvl >= 0 && keys.GetRotationKey(rot).boot_ax_.empty()) {
      rem.emplace_back(lvl, rot);
    }
  }
  std::sort(rem.begin(), rem.end());
  for (const auto &[lvl, rot] : rem) {
    promote_exact(rot, lvl);
  }
}

template <typename word>
void BootContext<word>::Boot(Ct &res, const Ct &input,
                             const EvkMap<word> &evk_map, bool min_ks) const {
  int input_num_slots = input.GetNumSlots();
  int num_slots = GetBootEnabledNumSlots(input_num_slots);
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");

  int input_level = this->param_.NPToLevel(input.GetNP());
  const int first_level = boot_param_.GetInputLevel();
  AssertTrue(!boot_param_.stc_first_ || input_level >= first_level,
             "Boot: insufficient input levels for StC");
  if (input_level > first_level) {
    Ct main_ct;
    this->LevelDown(main_ct, input, first_level);
    Boot(res, main_ct, evk_map, min_ks);
    return;
  }

  // 24GB-safe Stream-Ordered Subgraph CUDA Graph for level-0 Boot.
  if constexpr (std::is_same_v<word, uint32_t>) {
    if (!IsGraphCapturing() && R1CudaGraphBootEnabled() && !input.HasRx() &&
        input.GetNP().num_aux_ == 0) {
      if (!graph_cache_) {
        graph_cache_ = std::make_unique<BootGraphCache>();
      }
      auto &cache = *graph_cache_;
      if (cache.EnsureInitialized()) {
        const NPInfo in_np = input.GetNP();
        const NPInfo out_np = this->param_.LevelToNP(boot_param_.GetEndLevel());
        const double final_scale = this->param_.GetScale(boot_param_.GetEndLevel());

        // Fingerprint only the EVKs actually read by Boot(num_slots, min_ks).
        auto &rot_indices = cache.required_rot_cache[{num_slots, min_ks}];
        if (rot_indices.empty()) {
          EvkRequest req;
          AddRequiredRotations(req, num_slots, min_ks);
          for (const auto &[rot_idx, lvl] : req) {
            rot_indices.emplace_back(rot_idx, lvl);
          }
        }
        PromoteBootRotations(evk_map, rot_indices);
        uint64_t evk_fp = 0xcbf29ce484222325ULL;
        MixHash(evk_fp, FingerprintEvk(evk_map.GetMultiplicationKey()));
        MixHash(evk_fp, FingerprintEvk(evk_map.GetConjugationKey()));
        if (this->param_.IsUsingSparseSecretEncapsulation()) {
          MixHash(evk_fp, FingerprintEvk(evk_map.GetDenseToSparseKey()));
          MixHash(evk_fp, FingerprintEvk(evk_map.GetSparseToDenseKey()));
        }
        for (const auto &[rot_idx, _lvl] : rot_indices) {
          MixHash(evk_fp, static_cast<uint64_t>(rot_idx));
          MixHash(evk_fp, FingerprintEvk(evk_map.GetRotationKey(rot_idx)));
        }

        typename BootGraphCache::Key key{
            1, input_num_slots, num_slots, in_np.num_main_,
            in_np.num_ter_, min_ks, evk_fp};

        typename BootGraphCache::Entry *hit = nullptr;
        for (auto &e : cache.entries) {
          if (e->key == key) {
            hit = e.get();
            break;
          }
        }

        if (hit == nullptr) {
          if (cache.entries.size() >= BootGraphCache::kMaxEntries) {
            (void)cudaStreamSynchronize(cache.stream);
            cache.entries.erase(cache.entries.begin());
            int device = 0;
            if (cudaGetDevice(&device) == cudaSuccess) {
              (void)cudaDeviceGraphMemTrim(device);
            }
          }
          cache.EnsureSharedStage(in_np, out_np);
          auto entry = std::make_unique<typename BootGraphCache::Entry>();
          entry->key = key;
          entry->in_np = in_np;
          entry->out_np = out_np;
          entry->in_bytes = static_cast<size_t>(in_np.GetNumTotal()) *
                            this->param_.degree_ * sizeof(word);
          entry->out_bytes = static_cast<size_t>(out_np.GetNumTotal()) *
                             this->param_.degree_ * sizeof(word);
          entry->out_scale = final_scale;
          if (cache.shared_stage_ready && cache.shared_in_np == in_np &&
              cache.shared_out_np == out_np) {
            entry->uses_shared_stage = true;
          } else {
            entry->own_stage_in.resize(1);
            entry->own_stage_out.resize(1);
            entry->own_stage_in[0].RemoveRx();
            entry->own_stage_in[0].ModifyNP(in_np);
            entry->own_stage_out[0].RemoveRx();
            entry->own_stage_out[0].ModifyNP(out_np);
          }
          auto &st_in = cache.StageIn(*entry)[0];
          auto &st_out = cache.StageOut(*entry)[0];
          st_in.SetNumSlots(input_num_slots);
          st_in.SetScale(input.GetScale());
          st_out.SetNumSlots(input_num_slots);
          st_out.SetScale(final_scale);

          // Ensure async pool allocations for stage buffers settle before capture.
          (void)cudaStreamSynchronize(cudaStreamLegacy);

          cudaGraph_t graph = nullptr;
          bool ok = (cudaStreamBeginCapture(
                         cache.stream, cudaStreamCaptureModeThreadLocal) ==
                     cudaSuccess);
          if (ok) {
            {
              ScopedGraphCapture scope(cache.stream);
              try {
                Ct local_res;
                BootLevelZeroImpl(local_res, st_in, evk_map, min_ks);
                AssertTrue(local_res.GetNP() == out_np && !local_res.HasRx(),
                           "BootGraph: unexpected output NP");
                if (cudaMemcpyAsync(st_out.BxView().data(),
                                    local_res.BxConstView().data(),
                                    entry->out_bytes, cudaMemcpyDeviceToDevice,
                                    cache.stream) != cudaSuccess ||
                    cudaMemcpyAsync(st_out.AxView().data(),
                                    local_res.AxConstView().data(),
                                    entry->out_bytes, cudaMemcpyDeviceToDevice,
                                    cache.stream) != cudaSuccess) {
                  ok = false;
                }
              } catch (...) {
                ok = false;
              }
            }
            cudaError_t end_err = cudaStreamEndCapture(cache.stream, &graph);
            if (!ok || end_err != cudaSuccess || graph == nullptr) {
              ok = false;
              if (graph != nullptr) (void)cudaGraphDestroy(graph);
              (void)cudaGetLastError();
            }
          } else {
            (void)cudaGetLastError();
          }

          if (ok) {
            cudaGraphExec_t exec = nullptr;
            cudaError_t inst_err =
                cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            (void)cudaGraphDestroy(graph);
            if (inst_err == cudaSuccess && exec != nullptr) {
              entry->exec = exec;
              hit = entry.get();
              cache.entries.push_back(std::move(entry));
              if (std::getenv("PRISMMOE_R1_GRAPH_TRACE") != nullptr) {
                std::fprintf(stderr,
                             "[r1-graph] Boot captured B=1 slots=%d in_np=(%d,%d) "
                             "out_np=(%d,%d) min_ks=%d\n",
                             num_slots, in_np.num_main_, in_np.num_ter_,
                             out_np.num_main_, out_np.num_ter_,
                             min_ks ? 1 : 0);
              }
            } else {
              (void)cudaGetLastError();
              ok = false;
            }
          }

          if (!ok) {
            if (std::getenv("PRISMMOE_R1_GRAPH_TRACE") != nullptr) {
              std::fprintf(stderr,
                           "[r1-graph] Boot capture failed; falling back to eager\n");
            }
            cache.disabled = true;
            BootLevelZeroImpl(res, input, evk_map, min_ks);
            return;
          }
        }

        auto &st_in = cache.StageIn(*hit)[0];
        auto &st_out = cache.StageOut(*hit)[0];
        // Stream-ordered replay with zero host sync.
        AssertTrue(
            cudaEventRecord(cache.ready_event, cudaStreamLegacy) == cudaSuccess,
            "BootGraph: ready_event record failed");
        AssertTrue(cudaStreamWaitEvent(cache.stream, cache.ready_event, 0) ==
                       cudaSuccess,
                   "BootGraph: ready_event wait failed");
        AssertTrue(cudaMemcpyAsync(st_in.BxView().data(),
                                   input.BxConstView().data(), hit->in_bytes,
                                   cudaMemcpyDeviceToDevice,
                                   cache.stream) == cudaSuccess,
                   "BootGraph: stage_in bx copy failed");
        AssertTrue(cudaMemcpyAsync(st_in.AxView().data(),
                                   input.AxConstView().data(), hit->in_bytes,
                                   cudaMemcpyDeviceToDevice,
                                   cache.stream) == cudaSuccess,
                   "BootGraph: stage_in ax copy failed");
        if (&res == &input) {
          AssertTrue(cudaEventRecord(cache.in_copied_event, cache.stream) ==
                         cudaSuccess,
                     "BootGraph: in_copied_event record failed");
          AssertTrue(cudaStreamWaitEvent(cudaStreamLegacy,
                                         cache.in_copied_event, 0) ==
                         cudaSuccess,
                     "BootGraph: in_copied_event wait failed");
        }
        AssertTrue(cudaGraphLaunch(hit->exec, cache.stream) == cudaSuccess,
                   "BootGraph: cudaGraphLaunch failed");

        res.RemoveRx();
        res.ModifyNP(hit->out_np);
        res.SetNumSlots(input_num_slots);
        res.SetScale(hit->out_scale);
        AssertTrue(cudaEventRecord(cache.res_ready_event, cudaStreamLegacy) ==
                       cudaSuccess,
                   "BootGraph: res_ready_event record failed");
        AssertTrue(cudaStreamWaitEvent(cache.stream, cache.res_ready_event, 0) ==
                       cudaSuccess,
                   "BootGraph: res_ready_event wait failed");
        AssertTrue(cudaMemcpyAsync(res.BxView().data(),
                                   st_out.BxConstView().data(),
                                   hit->out_bytes, cudaMemcpyDeviceToDevice,
                                   cache.stream) == cudaSuccess,
                   "BootGraph: stage_out bx copy failed");
        AssertTrue(cudaMemcpyAsync(res.AxView().data(),
                                   st_out.AxConstView().data(),
                                   hit->out_bytes, cudaMemcpyDeviceToDevice,
                                   cache.stream) == cudaSuccess,
                   "BootGraph: stage_out ax copy failed");
        AssertTrue(cudaEventRecord(cache.done_event, cache.stream) ==
                       cudaSuccess,
                   "BootGraph: done_event record failed");
        AssertTrue(cudaStreamWaitEvent(cudaStreamLegacy, cache.done_event, 0) ==
                       cudaSuccess,
                   "BootGraph: done_event wait failed");
        return;
      }
    }
  }

  BootLevelZeroImpl(res, input, evk_map, min_ks);
}

template <typename word>
void BootContext<word>::BootBatch(std::vector<Ct *> &res,
                                  const std::vector<const Ct *> &inputs,
                                  const EvkMap<word> &evk_map,
                                  bool min_ks) const {
  AssertTrue(res.size() == inputs.size(), "BootBatch size mismatch");
  AssertTrue(inputs.size() >= 2 && inputs.size() <= 8,
             "BootBatch supports K in [2, 8]");
  const size_t B = inputs.size();
  for (size_t i = 0; i < B; ++i) {
    AssertTrue(res[i] != nullptr && inputs[i] != nullptr,
               "BootBatch received a null ciphertext");
  }
  auto serial_fallback = [&]() {
    for (size_t i = 0; i < B; ++i) {
      Boot(*res[i], *inputs[i], evk_map, min_ks);
    }
  };
  if constexpr (!std::is_same_v<word, uint32_t>) {
    serial_fallback();
    return;
  } else {
    if (!BootBatchGraphEnabled(
            !min_ks && PreferBatchedBoot(this->param_, boot_param_, evk_map))) {
      serial_fallback();
      return;
    }
    const int input_num_slots = inputs[0]->GetNumSlots();
    const NPInfo first_np = inputs[0]->GetNP();
    const double first_scale = inputs[0]->GetScale();
    for (size_t i = 0; i < B; ++i) {
      if (inputs[i]->HasRx() || inputs[i]->GetNP().num_aux_ != 0 ||
          !(inputs[i]->GetNP() == first_np) ||
          inputs[i]->GetNumSlots() != input_num_slots ||
          inputs[i]->GetScale() != first_scale) {
        serial_fallback();
        return;
      }
    }
    const int input_level = this->param_.NPToLevel(first_np);
    const int first_level = boot_param_.GetInputLevel();
    AssertTrue(!boot_param_.stc_first_ || input_level >= first_level,
               "BootBatch: insufficient input levels for StC");
    if (input_level > first_level) {
      std::vector<Ct> down(B);
      std::vector<const Ct *> down_ptrs(B);
      for (size_t i = 0; i < B; ++i) {
        this->LevelDown(down[i], *inputs[i], first_level);
        down_ptrs[i] = &down[i];
      }
      BootBatch(res, down_ptrs, evk_map, min_ks);
      return;
    }

    const int num_slots = GetBootEnabledNumSlots(input_num_slots);
    AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");

    if (!IsGraphCapturing() && R1CudaGraphBootEnabled()) {
      if (!graph_cache_) {
        graph_cache_ = std::make_unique<BootGraphCache>();
      }
      auto &cache = *graph_cache_;
      if (cache.EnsureInitialized()) {
        const NPInfo in_np = first_np;
        const NPInfo out_np = this->param_.LevelToNP(boot_param_.GetEndLevel());
        const double final_scale = this->param_.GetScale(boot_param_.GetEndLevel());

        auto &rot_indices = cache.required_rot_cache[{num_slots, min_ks}];
        if (rot_indices.empty()) {
          EvkRequest req;
          AddRequiredRotations(req, num_slots, min_ks);
          for (const auto &[rot_idx, lvl] : req) {
            rot_indices.emplace_back(rot_idx, lvl);
          }
        }
        PromoteBootRotations(evk_map, rot_indices);
        uint64_t evk_fp = 0xcbf29ce484222325ULL;
        MixHash(evk_fp, FingerprintEvk(evk_map.GetMultiplicationKey()));
        MixHash(evk_fp, FingerprintEvk(evk_map.GetConjugationKey()));
        if (this->param_.IsUsingSparseSecretEncapsulation()) {
          MixHash(evk_fp, FingerprintEvk(evk_map.GetDenseToSparseKey()));
          MixHash(evk_fp, FingerprintEvk(evk_map.GetSparseToDenseKey()));
        }
        for (const auto &[rot_idx, _lvl] : rot_indices) {
          MixHash(evk_fp, static_cast<uint64_t>(rot_idx));
          MixHash(evk_fp, FingerprintEvk(evk_map.GetRotationKey(rot_idx)));
        }

        typename BootGraphCache::Key key{
            static_cast<int>(B), input_num_slots, num_slots,
            in_np.num_main_, in_np.num_ter_, min_ks, evk_fp};

        typename BootGraphCache::Entry *hit = nullptr;
        for (auto &e : cache.entries) {
          if (e->key == key) {
            hit = e.get();
            break;
          }
        }

        if (hit == nullptr) {
          if (cache.entries.size() >= BootGraphCache::kMaxEntries) {
            (void)cudaStreamSynchronize(cache.stream);
            cache.entries.erase(cache.entries.begin());
            int device = 0;
            if (cudaGetDevice(&device) == cudaSuccess) {
              (void)cudaDeviceGraphMemTrim(device);
            }
          }
          cache.EnsureSharedStage(in_np, out_np);
          auto entry = std::make_unique<typename BootGraphCache::Entry>();
          entry->key = key;
          entry->in_np = in_np;
          entry->out_np = out_np;
          entry->in_bytes = static_cast<size_t>(in_np.GetNumTotal()) *
                            this->param_.degree_ * sizeof(word);
          entry->out_bytes = static_cast<size_t>(out_np.GetNumTotal()) *
                             this->param_.degree_ * sizeof(word);
          entry->out_scale = final_scale;
          if (cache.shared_stage_ready && cache.shared_in_np == in_np &&
              cache.shared_out_np == out_np &&
              B <= BootGraphCache::kMaxSharedBatch) {
            entry->uses_shared_stage = true;
          } else {
            entry->own_stage_in.resize(B);
            entry->own_stage_out.resize(B);
            for (size_t i = 0; i < B; ++i) {
              entry->own_stage_in[i].RemoveRx();
              entry->own_stage_in[i].ModifyNP(in_np);
              entry->own_stage_out[i].RemoveRx();
              entry->own_stage_out[i].ModifyNP(out_np);
            }
          }
          auto &st_in = cache.StageIn(*entry);
          auto &st_out = cache.StageOut(*entry);
          std::vector<const Ct *> st_in_ptrs(B);
          for (size_t i = 0; i < B; ++i) {
            st_in[i].SetNumSlots(input_num_slots);
            st_in[i].SetScale(first_scale);
            st_out[i].SetNumSlots(input_num_slots);
            st_out[i].SetScale(final_scale);
            st_in_ptrs[i] = &st_in[i];
          }

          (void)cudaStreamSynchronize(cudaStreamLegacy);

          cudaGraph_t graph = nullptr;
          bool ok = (cudaStreamBeginCapture(
                         cache.stream, cudaStreamCaptureModeThreadLocal) ==
                     cudaSuccess);
          if (ok) {
            {
              ScopedGraphCapture scope(cache.stream);
              try {
                std::vector<Ct> local_res(B);
                std::vector<Ct *> local_res_ptrs(B);
                for (size_t i = 0; i < B; ++i) local_res_ptrs[i] = &local_res[i];
                BootBatchLevelZeroImpl(local_res_ptrs, st_in_ptrs, evk_map,
                                       min_ks);
                for (size_t i = 0; i < B; ++i) {
                  AssertTrue(
                      local_res[i].GetNP() == out_np && !local_res[i].HasRx(),
                      "BootBatchGraph: unexpected output NP");
                  if (cudaMemcpyAsync(st_out[i].BxView().data(),
                                      local_res[i].BxConstView().data(),
                                      entry->out_bytes, cudaMemcpyDeviceToDevice,
                                      cache.stream) != cudaSuccess ||
                      cudaMemcpyAsync(st_out[i].AxView().data(),
                                      local_res[i].AxConstView().data(),
                                      entry->out_bytes, cudaMemcpyDeviceToDevice,
                                      cache.stream) != cudaSuccess) {
                    ok = false;
                    break;
                  }
                }
              } catch (...) {
                ok = false;
              }
            }
            cudaError_t end_err = cudaStreamEndCapture(cache.stream, &graph);
            if (!ok || end_err != cudaSuccess || graph == nullptr) {
              ok = false;
              if (graph != nullptr) (void)cudaGraphDestroy(graph);
              (void)cudaGetLastError();
            }
          } else {
            (void)cudaGetLastError();
          }

          if (ok) {
            cudaGraphExec_t exec = nullptr;
            cudaError_t inst_err =
                cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            (void)cudaGraphDestroy(graph);
            if (inst_err == cudaSuccess && exec != nullptr) {
              entry->exec = exec;
              hit = entry.get();
              cache.entries.push_back(std::move(entry));
              if (std::getenv("PRISMMOE_R1_GRAPH_TRACE") != nullptr) {
                std::fprintf(stderr,
                             "[r1-graph] BootBatch captured B=%zu slots=%d "
                             "in_np=(%d,%d) out_np=(%d,%d) min_ks=%d\n",
                             B, num_slots, in_np.num_main_, in_np.num_ter_,
                             out_np.num_main_, out_np.num_ter_,
                             min_ks ? 1 : 0);
              }
            } else {
              (void)cudaGetLastError();
              ok = false;
            }
          }

          if (!ok) {
            if (std::getenv("PRISMMOE_R1_GRAPH_TRACE") != nullptr) {
              std::fprintf(stderr,
                           "[r1-graph] BootBatch capture failed; falling back\n");
            }
            BootBatchLevelZeroImpl(res, inputs, evk_map, min_ks);
            return;
          }
        }

        auto &st_in = cache.StageIn(*hit);
        auto &st_out = cache.StageOut(*hit);
        bool any_alias = false;
        for (size_t i = 0; !any_alias && i < B; ++i) {
          for (size_t j = 0; j < B; ++j) {
            if (res[i] == inputs[j]) {
              any_alias = true;
              break;
            }
          }
        }
        AssertTrue(
            cudaEventRecord(cache.ready_event, cudaStreamLegacy) == cudaSuccess,
            "BootBatchGraph: ready_event record failed");
        AssertTrue(cudaStreamWaitEvent(cache.stream, cache.ready_event, 0) ==
                       cudaSuccess,
                   "BootBatchGraph: ready_event wait failed");
        for (size_t i = 0; i < B; ++i) {
          AssertTrue(cudaMemcpyAsync(st_in[i].BxView().data(),
                                     inputs[i]->BxConstView().data(),
                                     hit->in_bytes, cudaMemcpyDeviceToDevice,
                                     cache.stream) == cudaSuccess,
                     "BootBatchGraph: stage_in bx copy failed");
          AssertTrue(cudaMemcpyAsync(st_in[i].AxView().data(),
                                     inputs[i]->AxConstView().data(),
                                     hit->in_bytes, cudaMemcpyDeviceToDevice,
                                     cache.stream) == cudaSuccess,
                     "BootBatchGraph: stage_in ax copy failed");
        }
        if (any_alias) {
          AssertTrue(cudaEventRecord(cache.in_copied_event, cache.stream) ==
                         cudaSuccess,
                     "BootBatchGraph: in_copied_event record failed");
          AssertTrue(cudaStreamWaitEvent(cudaStreamLegacy,
                                         cache.in_copied_event, 0) ==
                         cudaSuccess,
                     "BootBatchGraph: in_copied_event wait failed");
        }
        AssertTrue(cudaGraphLaunch(hit->exec, cache.stream) == cudaSuccess,
                   "BootBatchGraph: cudaGraphLaunch failed");
        for (size_t i = 0; i < B; ++i) {
          res[i]->RemoveRx();
          res[i]->ModifyNP(hit->out_np);
          res[i]->SetNumSlots(input_num_slots);
          res[i]->SetScale(hit->out_scale);
        }
        AssertTrue(cudaEventRecord(cache.res_ready_event, cudaStreamLegacy) ==
                       cudaSuccess,
                   "BootBatchGraph: res_ready_event record failed");
        AssertTrue(cudaStreamWaitEvent(cache.stream, cache.res_ready_event, 0) ==
                       cudaSuccess,
                   "BootBatchGraph: res_ready_event wait failed");
        for (size_t i = 0; i < B; ++i) {
          AssertTrue(cudaMemcpyAsync(res[i]->BxView().data(),
                                     st_out[i].BxConstView().data(),
                                     hit->out_bytes, cudaMemcpyDeviceToDevice,
                                     cache.stream) == cudaSuccess,
                     "BootBatchGraph: stage_out bx copy failed");
          AssertTrue(cudaMemcpyAsync(res[i]->AxView().data(),
                                     st_out[i].AxConstView().data(),
                                     hit->out_bytes, cudaMemcpyDeviceToDevice,
                                     cache.stream) == cudaSuccess,
                     "BootBatchGraph: stage_out ax copy failed");
        }
        AssertTrue(cudaEventRecord(cache.done_event, cache.stream) ==
                       cudaSuccess,
                   "BootBatchGraph: done_event record failed");
        AssertTrue(cudaStreamWaitEvent(cudaStreamLegacy, cache.done_event, 0) ==
                       cudaSuccess,
                   "BootBatchGraph: done_event wait failed");
        return;
      }
    }

    BootBatchLevelZeroImpl(res, inputs, evk_map, min_ks);
  }
}

template <typename word>
void BootContext<word>::RefineStCFirst(std::vector<Ct *> &first,
                                       const std::vector<const Ct *> &inputs,
                                       const EvkMap<word> &keys,
                                       int precision) const {
  const size_t n = inputs.size();
  AssertTrue(boot_param_.stc_first_ && first.size() == n && n > 0 && n <= 8,
             "Invalid StC-first refinement batch");
  const int end = boot_param_.GetEndLevel();
  const double gain = std::ldexp(1., precision);
  std::vector<Ct> residual(n), second(n), sum(n);
  std::vector<Ct *> dst(n);
  std::vector<const Ct *> src(n);
  for (size_t i = 0; i < n; ++i) {
    const int level = this->param_.NPToLevel(inputs[i]->GetNP());
    AssertTrue(level >= boot_param_.GetInputLevel() && level <= end,
               "Invalid StC-first refinement level");
    // Amplify *before* LevelDown. Its rounding error is now divided by
    // gain in the correction instead of being amplified along with it.
    Ct high, down, original;
    this->MultInlineConst(high, *first[i], gain, 1.);
    this->LevelDown(down, high, level);
    this->MultInlineConst(original, *inputs[i], gain, 1.);
    this->Sub(residual[i], original, down);
    src[i] = &residual[i];
    dst[i] = &second[i];
  }
  if (n == 1)
    Boot(*dst[0], *src[0], keys);
  else
    BootBatch(dst, src, keys);
  // Align both terms at degree two, then round their sum only once.
  const double scale = this->param_.GetScale(end);
  for (size_t i = 0; i < n; ++i) {
    Ct base, correction;
    this->MultInlineConst(base, *first[i], 1., scale);
    this->MultInlineConst(correction, second[i], 1. / gain, scale);
    this->Add(sum[i], base, correction);
    src[i] = &sum[i];
  }
  this->RescaleBatch(first, src);
}

template <typename word>
double BootContext<word>::GetEvalModEndScale() const {
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");
  return eval_mod_->end_scale_;
}

template <typename word>
void BootContext<word>::SlotToCoeffToCoeffDomain(
    Ct &res, int num_slots, const Ct &input, const EvkMap<word> &evk_map,
    bool min_ks) const {
  Ct ntt_ct;
  SlotToCoeff(ntt_ct, num_slots, input, evk_map, min_ks);
  res.ModifyNP(ntt_ct.GetNP());
  res.SetNumSlots(ntt_ct.GetNumSlots());
  res.SetScale(ntt_ct.GetScale());
  auto res_bx = res.BxView();
  auto res_ax = res.AxView();
  this->ntt_handler_.INTT(res_bx, ntt_ct.GetNP(), ntt_ct.BxConstView(), true);
  this->ntt_handler_.INTT(res_ax, ntt_ct.GetNP(), ntt_ct.AxConstView(), true);
}

template <typename word>
void BootContext<word>::SlotToCoeffToCoeffDomainAtLevel(
    Ct &res, int num_slots, const Ct &input, const EvkMap<word> &evk_map,
    int target_level, bool min_ks) const {
  Ct ntt_ct, down;
  SlotToCoeff(ntt_ct, num_slots, input, evk_map, min_ks);
  this->LevelDown(down, ntt_ct, target_level);
  res.ModifyNP(down.GetNP());
  res.SetNumSlots(down.GetNumSlots());
  res.SetScale(down.GetScale());
  auto bx = res.BxView();
  auto ax = res.AxView();
  this->ntt_handler_.INTT(bx, down.GetNP(), down.BxConstView(), true);
  this->ntt_handler_.INTT(ax, down.GetNP(), down.AxConstView(), true);
}

template <typename word>
void BootContext<word>::BootFromCoeffDomain(
    Ct &res, const Ct &input, const EvkMap<word> &evk_map, bool min_ks) const {
  Ct ntt_ct;
  ntt_ct.ModifyNP(input.GetNP());
  ntt_ct.SetNumSlots(input.GetNumSlots());
  ntt_ct.SetScale(input.GetScale());
  auto ntt_bx = ntt_ct.BxView();
  auto ntt_ax = ntt_ct.AxView();
  this->ntt_handler_.NTT(ntt_bx, input.GetNP(), input.BxConstView(), true);
  this->ntt_handler_.NTT(ntt_ax, input.GetNP(), input.AxConstView(), true);

  // True Perseus StC-first continuation: input already underwent SlotToCoeff
  // before coefficient-domain PCMM, so run ModUp -> Trace -> CtS -> EvalMod
  // without a redundant trailing SlotToCoeff.
  int half_degree = this->param_.degree_ / 2;
  int input_num_slots = ntt_ct.GetNumSlots();
  int num_slots = GetBootEnabledNumSlots(input_num_slots);
  bool full_slot = (num_slots == half_degree);
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");

  Ct main_ct;
  int input_level = this->param_.NPToLevel(ntt_ct.GetNP());
  if (input_level > 0) {
    this->LevelDown(main_ct, ntt_ct, 0);
  } else {
    this->Copy(main_ct, ntt_ct);
  }

  NPInfo min_np = this->param_.LevelToNP(-1);
  AssertTrue(min_np.IsSubsetOf(main_ct.GetNP()), "BootFromCoeffDomain: Invalid input NP");
  this->MultUnsafe(main_ct, main_ct, scaleup_const_, -1);

  ModUpToMax(main_ct, main_ct, evk_map);

  main_ct.SetNumSlots(half_degree);
  Trace(main_ct, num_slots, (half_degree / num_slots), main_ct, evk_map);
  main_ct.SetNumSlots(num_slots);

  CoeffToSlot(main_ct, num_slots, main_ct, evk_map, min_ks);

  if (sparse_recombine_.count(num_slots)) {
    main_ct.SetScale(sparse_eval_mod_->start_scale_);
    std::vector<Ct *> dst{&res};
    FinishSparse(dst, {&main_ct}, num_slots, evk_map);
    res.SetNumSlots(input_num_slots);
    res.SetScale(this->param_.GetScale(boot_param_.GetEndLevel()));
    return;
  }

  main_ct.SetScale(eval_mod_->start_scale_);
  if (full_slot || boot_param_.stc_first_) {
    const bool remove_imaginary =
        boot_variant_.at(num_slots) == BootVariant::kImaginaryRemoving;
    if (remove_imaginary) {
      this->HConjAdd(res, main_ct, main_ct, evk_map.GetConjugationKey());
      EvaluateMod(res, res, evk_map.GetMultiplicationKey());
    } else {
      Ct ct_conj;
      this->HConj(ct_conj, main_ct, evk_map.GetConjugationKey());
      this->UnpackRI(res, ct_conj, main_ct, ct_conj);
      EvaluateMod(res, res, evk_map.GetMultiplicationKey());
      EvaluateMod(ct_conj, ct_conj, evk_map.GetMultiplicationKey());
      this->PairPack(res, res, ct_conj);
    }
  } else {
    this->HConjAdd(res, main_ct, main_ct, evk_map.GetConjugationKey());
    EvaluateMod(res, res, evk_map.GetMultiplicationKey());
  }
  if (boot_param_.stc_first_) {
    res.SetNumSlots(input_num_slots);
    res.SetScale(this->param_.GetScale(boot_param_.GetEndLevel()));
  } else {
    res.SetNumSlots(full_slot ? half_degree : num_slots * 2);
  }
}

template <typename word>
void BootContext<word>::Trace(Ct &res, int start_rot_dist, int num_accum,
                              const Ct &input,
                              const EvkMap<word> &evk_map) const {
  int num_slots = input.GetNumSlots();
  AssertTrue(IsPowOfTwo(num_accum), "Num accum must be power of 2");
  int log_num_accum = Log2Ceil(num_accum);

  if (num_accum == 1) {
    this->Copy(res, input);
    return;
  }

  NPInfo np = input.GetNP();
  AssertTrue(np.num_aux_ == 0, "Trace: Aux primes are not allowed");

  res.RemoveRx();
  res.ModifyNP(np);
  res.SetNumSlots(num_slots);
  res.SetScale(input.GetScale());
  std::vector<DvView<word>> res_view = res.ViewVector();

  Ct tmp;
  for (int i = 0; i < log_num_accum; i++) {
    int rot_idx = (start_rot_dist * (1 << i)) % num_slots;
    if (rot_idx < 0) rot_idx += num_slots;
    const auto &evk = evk_map.GetRotationKey(rot_idx);
    if (i == 0) {
      // res = HRot(input, rot_idx) + input
      this->HRotAdd(res, input, input, evk, rot_idx);
    } else {
      // res += HRot(res, rot_idx)
      this->HRotAdd(res, res, res, evk, rot_idx);
    }
  }
}

template <typename word>
void BootContext<word>::TraceBatch(std::vector<Ct *> &res, int start_rot_dist,
                                   int num_accum,
                                   const std::vector<const Ct *> &inputs,
                                   const EvkMap<word> &evk_map) const {
  const size_t B = inputs.size();
  AssertTrue(res.size() == B && B > 0, "TraceBatch: size mismatch");
  if (B == 1) {
    Trace(*res[0], start_rot_dist, num_accum, *inputs[0], evk_map);
    return;
  }
  const int num_slots = inputs[0]->GetNumSlots();
  AssertTrue(IsPowOfTwo(num_accum), "Num accum must be power of 2");
  const int log_num_accum = Log2Ceil(num_accum);
  if (num_accum == 1) {
    for (size_t b = 0; b < B; ++b) {
      if (res[b] != inputs[b]) this->Copy(*res[b], *inputs[b]);
    }
    return;
  }
  for (int i = 0; i < log_num_accum; ++i) {
    int rot_idx = (start_rot_dist * (1 << i)) % num_slots;
    if (rot_idx < 0) rot_idx += num_slots;
    const auto &evk = evk_map.GetRotationKey(rot_idx);
    if (i == 0) {
      this->HRotAddBatch(res, inputs, evk, rot_idx);
    } else {
      std::vector<const Ct *> cur(res.begin(), res.end());
      this->HRotAddBatch(res, cur, evk, rot_idx);
    }
  }
}

template class BootContext<uint32_t>;
template class BootContext<uint64_t>;

}  // namespace cheddar
