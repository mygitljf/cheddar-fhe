#include "extension/BootContext.h"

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
  if (evk.IsSeeded() && evk.Seed() != nullptr) {
    for (int i = 0; i < 8; ++i) MixHash(h, static_cast<uint64_t>(evk.Seed()[i]));
  }
  return h;
}

}  // namespace

namespace cheddar {

template <typename word>
struct BootContext<word>::BootGraphCache {
  struct Key {
    int input_num_slots = 0;
    int num_slots = 0;
    int num_main = 0;
    int num_ter = 0;
    bool min_ks = false;
    uint64_t evk_fingerprint = 0;
    bool operator==(const Key &o) const {
      return input_num_slots == o.input_num_slots &&
             num_slots == o.num_slots && num_main == o.num_main &&
             num_ter == o.num_ter && min_ks == o.min_ks &&
             evk_fingerprint == o.evk_fingerprint;
    }
  };

  struct Entry {
    Key key;
    cudaGraphExec_t exec = nullptr;
    Ciphertext<word> stage_in;
    Ciphertext<word> stage_out;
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

  static constexpr size_t kMaxEntries = 6;

  cudaStream_t stream = nullptr;
  cudaEvent_t ready_event = nullptr;
  cudaEvent_t in_copied_event = nullptr;
  cudaEvent_t res_ready_event = nullptr;
  cudaEvent_t done_event = nullptr;
  std::vector<std::unique_ptr<Entry>> entries;
  std::map<std::pair<int, bool>, std::vector<int>> required_rot_cache;
  bool disabled = false;

  bool EnsureInitialized() {
    if (disabled) return false;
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
  return std::shared_ptr<BootContext<word>>(
      new BootContext<word>(param, boot_param));
}

template <typename word>
std::shared_ptr<BootContext<word>> BootContext<word>::Create(
    const Parameter<word> &param, const BootParameter &boot_param,
    const BootExecutionPlan &execution_plan) {
  return std::shared_ptr<BootContext<word>>(
      new BootContext<word>(param, boot_param, execution_plan));
}

template <typename word>
BootContext<word>::BootContext(const Parameter<word> &param,
                               const BootParameter &boot_param,
                               const BootExecutionPlan &execution_plan)
    : Base(param), execution_plan_{execution_plan}, boot_param_{boot_param} {
  // Check if param and boot_param is consistent
  AssertTrue(
      param.max_level_ == boot_param.max_level_ &&
          param.default_encryption_level_ == boot_param.GetStCStartLevel(),
      "Parameter mismatch for BootContext");

  // At level 0, the scale is adjusted
  // level_zero_scale --> level_zero_scale * 2^log_scaleup_
  // which is approximately equal to q0 / message_ratio;
  // Bootstrapping assumes message is in range (-1, 1) and
  // scale : q0 = 1 : message_ratio
  // to enable correct operation in the approximate eval mod 1 operation
  // this adjustment at level 0 is for fully utilizing the available data
  // range
  double level_zero_scale = param.base_scale_;
  int log_level_zero_scale = Log2Scale(level_zero_scale);

  std::vector<word> q0 = param.GetPrimeVector(param.LevelToNP(-1));
  double q0_prod = 1.0;
  for (word q : q0) {
    q0_prod *= q;
  }
  int log_q0_prod = Log2Scale(q0_prod);
  log_scaleup_ =
      (log_q0_prod - log_level_zero_scale) - boot_param.log_message_ratio_;
  AssertTrue(log_scaleup_ >= 0, "Invalid level zero scaleup");
  level_zero_scale *= (1 << log_scaleup_);

  AssertTrue(log_q0_prod <= 62, "Invalid q0_prod");
  AssertTrue(log_level_zero_scale <= 62, "Invalid level_zero_scale");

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
      (eval_mod_start_scale / this->param_.degree_) /
      (q0_prod * actual_K);
  stc_const_ = (q0_prod * param.GetScale(boot_param.GetEndLevel())) /
               (eval_mod_end_scale * level_zero_scale);

  this->encoder_.EncodeConstant(scaleup_const_, -1, 1.0, (1 << log_scaleup_));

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
  eval_mod_ = std::make_unique<EvalMod<word>>(GetContext(), boot_param_);
}

template <typename word>
void BootContext<word>::PrepareEvalSpecialFFT(int num_slots,
                                              BootVariant variant) {
  AssertTrue(IsPowOfTwo(num_slots), "Only power-of-two slots are supported");
  // TODO: Implement PrepareBootConversionMatrices
  eval_fft_.try_emplace(num_slots, GetContext(), boot_param_, num_slots,
                        GetCtSConst(), GetStCConst(variant), execution_plan_);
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
  this->ntt_handler_.NTT(tmp_bx_view, max_level_np, tmp_bx.ConstView(0), true);
  max_level_np.num_aux_ = tmp_ax_num_aux;
  this->ntt_handler_.NTT(tmp_ax_view, max_level_np,
                         tmp_ax.ConstView(tmp_ax_num_aux * degree), true);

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
void BootContext<word>::CoeffToSlot(Ct &res, int num_slots, const Ct &input,
                                    const EvkMap<word> &evk_map,
                                    bool min_ks /*= false*/) const {
  eval_fft_.at(num_slots).EvaluateCtS(GetContext(), res, input, evk_map,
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

template <typename word>
void BootContext<word>::BootLevelZeroImpl(Ct &res, const Ct &input,
                                          const EvkMap<word> &evk_map,
                                          bool min_ks) const {
  int half_degree = this->param_.degree_ / 2;
  int input_num_slots = input.GetNumSlots();
  int num_slots = GetBootEnabledNumSlots(input_num_slots);
  bool full_slot = (num_slots == half_degree);

  // 0. Scale up
  Ct main_ct;
  NPInfo min_np = this->param_.LevelToNP(-1);
  AssertTrue(min_np.IsSubsetOf(input.GetNP()), "Boot: Invalid input NP");
  this->MultUnsafe(main_ct, input, scaleup_const_, -1);

  // 1. ModUpToMax with optional DtS/StD key-switch + Trace
  ModUpToMax(main_ct, main_ct, evk_map);

  // Perform trace
  main_ct.SetNumSlots(half_degree);
  Trace(main_ct, num_slots, (half_degree / num_slots), main_ct, evk_map);
  main_ct.SetNumSlots(num_slots);

  // 2. Perform CtS
  CoeffToSlot(main_ct, num_slots, main_ct, evk_map, min_ks);

  // 3. Extract real/imag part and perform EvalMod
  main_ct.SetScale(eval_mod_->start_scale_);
  if (full_slot) {
    const bool remove_imaginary =
        boot_variant_.at(num_slots) == BootVariant::kImaginaryRemoving;
    if (remove_imaginary) {
      this->HConjAdd(res, main_ct, main_ct, evk_map.GetConjugationKey());
      EvaluateMod(res, res, evk_map.GetMultiplicationKey());
    } else {
      Ct ct_conj;
      this->HConj(ct_conj, main_ct, evk_map.GetConjugationKey());
      // Cerium-style fused UnpackRI (1 launch vs 3) + L2-resident sequential
      // EvaluateMod at high levels (L=27..22) + fused PairPack (1 launch vs 2).
      this->UnpackRI(res, ct_conj, main_ct, ct_conj);
      EvaluateMod(res, res, evk_map.GetMultiplicationKey());
      EvaluateMod(ct_conj, ct_conj, evk_map.GetMultiplicationKey());
      this->PairPack(res, res, ct_conj);
    }
  } else {
    // Can merge real and imag part using extra slots
    this->HConjAdd(res, main_ct, main_ct, evk_map.GetConjugationKey());
    EvaluateMod(res, res, evk_map.GetMultiplicationKey());
  }

  // 4. Finally, perform StC
  SlotToCoeff(res, num_slots, res, evk_map, min_ks);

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
void BootContext<word>::Boot(Ct &res, const Ct &input,
                             const EvkMap<word> &evk_map, bool min_ks) const {
  int input_num_slots = input.GetNumSlots();
  int num_slots = GetBootEnabledNumSlots(input_num_slots);
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");

  int input_level = this->param_.NPToLevel(input.GetNP());
  if (input_level > 0) {
    Ct main_ct;
    this->LevelDown(main_ct, input, 0);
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
          for (const auto &[rot_idx, _lvl] : req) {
            rot_indices.push_back(rot_idx);
          }
        }
        uint64_t evk_fp = 0xcbf29ce484222325ULL;
        MixHash(evk_fp, FingerprintEvk(evk_map.GetMultiplicationKey()));
        MixHash(evk_fp, FingerprintEvk(evk_map.GetConjugationKey()));
        if (this->param_.IsUsingSparseSecretEncapsulation()) {
          MixHash(evk_fp, FingerprintEvk(evk_map.GetDenseToSparseKey()));
          MixHash(evk_fp, FingerprintEvk(evk_map.GetSparseToDenseKey()));
        }
        for (int rot_idx : rot_indices) {
          MixHash(evk_fp, static_cast<uint64_t>(rot_idx));
          MixHash(evk_fp, FingerprintEvk(evk_map.GetRotationKey(rot_idx)));
        }

        typename BootGraphCache::Key key{
            input_num_slots, num_slots, in_np.num_main_,
            in_np.num_ter_,  min_ks,    evk_fp};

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
          auto entry = std::make_unique<typename BootGraphCache::Entry>();
          entry->key = key;
          entry->in_np = in_np;
          entry->out_np = out_np;
          entry->in_bytes = static_cast<size_t>(in_np.GetNumTotal()) *
                            this->param_.degree_ * sizeof(word);
          entry->out_bytes = static_cast<size_t>(out_np.GetNumTotal()) *
                             this->param_.degree_ * sizeof(word);
          entry->out_scale = final_scale;
          entry->stage_in.RemoveRx();
          entry->stage_in.ModifyNP(in_np);
          entry->stage_in.SetNumSlots(input_num_slots);
          entry->stage_in.SetScale(input.GetScale());
          entry->stage_out.RemoveRx();
          entry->stage_out.ModifyNP(out_np);
          entry->stage_out.SetNumSlots(input_num_slots);
          entry->stage_out.SetScale(final_scale);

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
                BootLevelZeroImpl(local_res, entry->stage_in, evk_map, min_ks);
                AssertTrue(local_res.GetNP() == out_np && !local_res.HasRx(),
                           "BootGraph: unexpected output NP");
                if (cudaMemcpyAsync(entry->stage_out.BxView().data(),
                                    local_res.BxConstView().data(),
                                    entry->out_bytes, cudaMemcpyDeviceToDevice,
                                    cache.stream) != cudaSuccess ||
                    cudaMemcpyAsync(entry->stage_out.AxView().data(),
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
                             "[r1-graph] Boot captured slots=%d in_np=(%d,%d) "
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

        // Stream-ordered replay with zero host sync.
        AssertTrue(
            cudaEventRecord(cache.ready_event, cudaStreamLegacy) == cudaSuccess,
            "BootGraph: ready_event record failed");
        AssertTrue(cudaStreamWaitEvent(cache.stream, cache.ready_event, 0) ==
                       cudaSuccess,
                   "BootGraph: ready_event wait failed");
        AssertTrue(cudaMemcpyAsync(hit->stage_in.BxView().data(),
                                   input.BxConstView().data(), hit->in_bytes,
                                   cudaMemcpyDeviceToDevice,
                                   cache.stream) == cudaSuccess,
                   "BootGraph: stage_in bx copy failed");
        AssertTrue(cudaMemcpyAsync(hit->stage_in.AxView().data(),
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
                                   hit->stage_out.BxConstView().data(),
                                   hit->out_bytes, cudaMemcpyDeviceToDevice,
                                   cache.stream) == cudaSuccess,
                   "BootGraph: stage_out bx copy failed");
        AssertTrue(cudaMemcpyAsync(res.AxView().data(),
                                   hit->stage_out.AxConstView().data(),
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
  for (size_t i = 0; i < inputs.size(); ++i) {
    AssertTrue(res[i] != nullptr && inputs[i] != nullptr,
               "BootBatch received a null ciphertext");
    Boot(*res[i], *inputs[i], evk_map, min_ks);
  }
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

  main_ct.SetScale(eval_mod_->start_scale_);
  if (full_slot) {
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
  res.SetNumSlots(full_slot ? half_degree : num_slots * 2);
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

template class BootContext<uint32_t>;
template class BootContext<uint64_t>;

}  // namespace cheddar
