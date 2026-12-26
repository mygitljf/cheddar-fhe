#include "core/Context.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "common/Assert.h"
#include "common/CommonUtils.h"
#include "common/PrimeUtils.h"
#include "common/SeededKey.h"
#include "common/StreamContext.h"
#include "core/Execution.h"

namespace cheddar {

namespace {

template <typename word>
bool BatchCompatible(const Ciphertext<word> &first,
                     const Ciphertext<word> &candidate) {
  return first.GetNP() == candidate.GetNP() &&
         first.GetNumSlots() == candidate.GetNumSlots() &&
         first.HasRx() == candidate.HasRx() &&
         first.GetScale() == candidate.GetScale();
}

template <typename word>
bool BatchCompatible(const Ciphertext<word> &first,
                     const Ciphertext<word> &lhs,
                     const Ciphertext<word> &rhs) {
  return BatchCompatible(first, lhs) && BatchCompatible(first, rhs);
}

// Returns a consumer view of EVK bx for either dense or warp-bitpacked storage.
// For packed storage, data() points to word 0 of bx_packed_[d] while QSize()
// preserves the logical (evk_num_q - prime_offset) * degree extent so key_extra
// computes the exact EVK limb index.
template <typename word>
DvConstView<word> EvkBxViewForConsumer(const EvaluationKey<word> &key,
                                       int digit, int prime_offset,
                                       int degree) {
  if constexpr (std::is_same_v<word, uint32_t>) {
    if (key.IsBxPacked()) {
      const NPInfo knp = key.GetNP();
      const int aux_size = knp.num_aux_ * degree;
      const int total_size = (knp.GetNumTotal() - prime_offset) * degree;
      return DvConstView<word>(key.bx_packed_.at(digit).data(), total_size,
                               aux_size);
    }
  }
  return key.BxConstView(digit, prime_offset);
}

// Materialized seeded keys (including lazily promoted Hot-EVKs) use the same
// multiply as stored keys. A cold seeded key supplies only bx here and
// regenerates ax in the CUDA kernel.
template <typename word>
auto BatchKeyViews(const EvaluationKey<word> &key, const std::vector<int> &digits,
                   int prime_offset, int degree) {
  std::vector<std::vector<DvConstView<word>>> views;
  const bool has_ax = key.HasResidentAx();
  for (int d : digits) {
    views.push_back({EvkBxViewForConsumer(key, d, prime_offset, degree)});
    if (has_ax)
      views.back().push_back(key.ResidentAx().at(d).ConstView(
          key.GetNP().num_aux_ * degree, prime_offset * degree));
  }
  return views;
}

uint32_t HotEvkPromoteHitThreshold() {
  static const uint32_t hits = []() -> uint32_t {
    const char *env = std::getenv("CHEDDAR_HOT_EVK_PROMOTE_HITS");
    if (!env || env[0] == '\0') return 2u;
    const int v = std::atoi(env);
    return v <= 1 ? 1u : static_cast<uint32_t>(v);
  }();
  return hits;
}

// Stage-aware L2 batch-KS tiling budget (MiB) via CHEDDAR_W8_KS_L2_TILE_MB
// (0 = explicitly disabled; unset = auto-scale to ~80% of cudaDevAttrL2CacheSize
// rounded to 4 MiB: e.g. 72 MiB RTX 4090 -> 60 MiB, 128 MiB RTX PRO 6000 ->
// 104 MiB, 40 MiB A100 -> 32 MiB). Keeps ModUp/accum working sets L2-resident
// while aligning tiles to power-of-two kBatch widths (2, 4, 8) to avoid
// redundant EVK reads and ChaCha PRNG passes.
size_t KsL2TileBudgetBytes() {
  static const int env_override = []() -> int {
    const char *env = std::getenv("CHEDDAR_W8_KS_L2_TILE_MB");
    if (!env || env[0] == '\0') return -1;
    const int mb = std::atoi(env);
    return mb > 0 ? mb : 0;
  }();
  if (env_override >= 0) {
    return env_override > 0 ? (static_cast<size_t>(env_override) << 20) : 0;
  }
  static const size_t auto_bytes = []() -> size_t {
    int dev = 0;
    int l2_bytes = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) !=
            cudaSuccess ||
        l2_bytes <= 0) {
      (void)cudaGetLastError();
      return 0;
    }
    const size_t l2_mb = static_cast<size_t>(l2_bytes) >> 20;
    if (l2_mb == 0) return 0;
    // Target ~80-83% of L2 rounded to 4 MiB: 72->60, 128->104, 40->32.
    const size_t target_mb = ((l2_mb * 82u + 200u) / 400u) * 4u;
    const size_t clamped_mb = target_mb > 0 ? target_mb : 4u;
    return clamped_mb << 20;
  }();
  return auto_bytes;
}

bool HoistL2JointMode() {
  static const bool joint = []() -> bool {
    const char *env = std::getenv("CHEDDAR_W8_HOIST_L2_MODE");
    return env != nullptr && std::strcmp(env, "joint") == 0;
  }();
  return joint;
}

size_t FloorPow2Tile(size_t raw) {
  if (raw <= 2) return 2;
  size_t p = 2;
  while ((p << 1) <= raw && (p << 1) <= 16) p <<= 1;
  return p;
}

// Stage-aware L2 tile sizing:
// - joint_modup_accum == false: ModUp -> MultKey -> ModDown handoffs are
//   sequential (S=1 or fused-sum kernel), so peak single-stage L2 footprint per
//   CT is max(active_digits, 2) * (num_q + num_aux) * degree * word_bytes.
// - joint_modup_accum == true: ModUp is reused across multiple separate kernels
//   while accum is live, so joint footprint is (active_digits + 2) * poly_bytes.
size_t ComputeKsL2TileBatch(size_t total_B, int num_q, int num_aux,
                            int active_digits, int degree, size_t word_bytes,
                            bool joint_modup_accum = false) {
  const size_t budget = KsL2TileBudgetBytes();
  if (budget == 0 || total_B <= 2 || active_digits <= 0) return total_B;
  const size_t poly_bytes = static_cast<size_t>(num_q + num_aux) *
                            static_cast<size_t>(degree) * word_bytes;
  static const bool force_joint = []() -> bool {
    const char *env = std::getenv("CHEDDAR_W8_KS_L2_JOINT");
    if (env == nullptr || env[0] == '\0') return true;
    return std::atoi(env) != 0;
  }();
  static const int joint_min_q = []() -> int {
    const char *env = std::getenv("CHEDDAR_W8_KS_L2_JOINT_MIN_Q");
    if (env == nullptr || env[0] == '\0') return 0;
    return std::atoi(env);
  }();
  const bool use_joint =
      joint_modup_accum || (force_joint && num_q >= joint_min_q);
  const size_t factor =
      use_joint
          ? static_cast<size_t>(active_digits + 2)
          : static_cast<size_t>(active_digits > 2 ? active_digits : 2);
  const size_t per_ct = factor * poly_bytes;
  if (per_ct == 0) return total_B;
  const size_t tile = FloorPow2Tile(budget / per_ct);
  return tile < total_B ? tile : total_B;
}

}  // namespace

template <typename word>
void Context<word>::MatchResultWith(Ct &res, const Ct &a) const {
  // The ordering is important here.
  if (a.HasRx()) {
    res.ModifyNP(a.GetNP());
    res.PrepareRx();
  } else {
    res.RemoveRx();
    res.ModifyNP(a.GetNP());
  }
}

template <typename word>
void Context<word>::MatchResultWith(Ct &res, const Ct &a, const Ct &b) const {
  if (a.HasRx() || b.HasRx()) {
    res.ModifyNP(a.GetNP());
    res.PrepareRx();
  } else {
    res.RemoveRx();
    res.ModifyNP(a.GetNP());
  }
}

template <typename word>
DvConstView<word> Context<word>::GetPProd(NPInfo &np) const {
  int prime_offset = param_.GetMaxNumTer() - np.num_ter_;
  int num_q_primes = np.GetNumQ();
  return DvConstView<word>(p_prod_.data() + prime_offset, num_q_primes);
}

template <typename word>
const ModSwitchHandler<word> &Context<word>::GetDtSModSwitchHandler() const {
  AssertTrue(param_.IsUsingSparseSecretEncapsulation(),
             "Sparse secret encapsulation is not enabled");
  return mod_switch_handlers_.back();
}

template <typename word>
const ModSwitchHandler<word> &Context<word>::GetStDModSwitchHandler() const {
  AssertTrue(param_.IsUsingSparseSecretEncapsulation(),
             "Sparse secret encapsulation is not enabled");
  return mod_switch_handlers_.at(param_.max_level_);
}

template <typename word>
void Context<word>::AssertSameScale(const double &scale1,
                                    const double &scale2) const {
  static constexpr double kScaleErrorMargin = 1e-9;
  double diff = scale1 - scale2;
  diff = diff < 0 ? -diff : diff;
  AssertTrue(diff < kScaleErrorMargin * scale1,
             "Scale mismatch (" + std::to_string(scale1) + " vs " +
                 std::to_string(scale2) + ")");
}

template <typename word>
std::shared_ptr<Context<word>> Context<word>::Create(
    const Parameter<word> &param) {
  return std::shared_ptr<Context<word>>(new Context<word>(param));
}

template <typename word>
Context<word>::Context(const Parameter<word> &param)
    : param_{param},
      memory_pool_(param_),
      elem_handler_(param_),
      ntt_handler_(param_),
      encoder_(param_, ntt_handler_) {
  // 0. Set some static variables and prepare execution streams
  gpu::InitializeStreams();
  Container<word>::SetDegree(param_.degree_);
  MultiLevelCiphertext<word>::StaticInit(param_, encoder_);

  // 1. Initialize mod_switch_handlers_
  for (int level = 0; level <= param_.max_level_; level++) {
    mod_switch_handlers_.emplace_back(param_, level, elem_handler_,
                                      ntt_handler_);
  }

  // 2. Initialize p_prod_
  NPInfo np = param_.LevelToNP(param_.max_level_, param_.alpha_);
  std::vector<word> primes = param_.GetPrimeVector(np);
  int num_q_primes = np.GetNumQ();
  HostVector<word> h_p_prod(num_q_primes, 1);
  for (int i = 0; i < num_q_primes; i++) {
    word mod_prime = primes[i];
    for (int j = 0; j < np.num_aux_; j++) {
      h_p_prod[i] =
          primeutil::MultMod(h_p_prod[i], primes[num_q_primes + j], mod_prime);
    }
    h_p_prod[i] = primeutil::ToMontgomery(h_p_prod[i], mod_prime);
  }
  CopyHostToDevice(p_prod_, h_p_prod);

  // 3. Initialize level_down_consts_
  level_down_consts_.resize(param_.default_encryption_level_ + 1);
  for (int i = param_.default_encryption_level_; i > 0; i--) {
    double scale = param_.GetScale(i);
    encoder_.EncodeConstant(level_down_consts_[i], i, scale, 1.0);
  }

  if (!param_.IsUsingSparseSecretEncapsulation()) return;

  // Extra data for SSE
  mod_switch_handlers_.emplace_back(param_, -1, elem_handler_, ntt_handler_);
  np = param_.LevelToNP(-1, param_.GetSSENumAux());
  primes = param_.GetPrimeVector(np);
  num_q_primes = np.GetNumQ();
  HostVector<word> h_p_prod_dts(num_q_primes, 1);
  for (int i = 0; i < num_q_primes; i++) {
    word mod_prime = primes[i];
    for (int j = 0; j < np.num_aux_; j++) {
      h_p_prod_dts[i] = primeutil::MultMod(h_p_prod_dts[i],
                                           primes[num_q_primes + j], mod_prime);
    }
    h_p_prod_dts[i] = primeutil::ToMontgomery(h_p_prod_dts[i], mod_prime);
  }
  CopyHostToDevice(p_prod_dts_, h_p_prod_dts);
}

template <typename word>
Context<word>::~Context() {
  MultiLevelCiphertext<word>::StaticDestroy();
}

template <typename word>
void Context<word>::Copy(Ct &res, const Ct &a) const {
  if (&res == &a) return;
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());

  CopyDeviceToDevice(res.bx_, a.bx_);
  CopyDeviceToDevice(res.ax_, a.ax_);
  if (a.HasRx()) {
    CopyDeviceToDevice(res.rx_, a.rx_);
  }
}

template <typename word>
void Context<word>::Add(Ct &res, const Ct &a, const Ct &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  // MatchResultWith may allocate Rx on an aliased result. Capture ownership
  // before that mutation so the copy below uses the original operands.
  const bool a_has_rx = a.HasRx();
  const bool b_has_rx = b.HasRx();
  const bool rx_add = a_has_rx && b_has_rx;
  MatchResultWith(res, a, b);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  if (rx_add) {
    auto res_temp = res.ViewVector();
    elem_handler_.Add(res_temp, np, a.ConstViewVector(), b.ConstViewVector());
  } else {
    auto res_temp = res.ViewVector(0, true);
    elem_handler_.Add(res_temp, np, a.ConstViewVector(0, true),
                      b.ConstViewVector(0, true));
    if (a_has_rx) {
      CopyDeviceToDevice(res.rx_, a.rx_);
    } else if (b_has_rx) {
      CopyDeviceToDevice(res.rx_, b.rx_);
    }
  }
}

template <typename word>
void Context<word>::Add(Ct &res, const Ct &a, const Pt &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  MatchResultWith(res, a);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = std::vector<DvView<word>>{res.BxView()};
  elem_handler_.Add(res_temp, np, {a.BxConstView()}, {b.ConstView()});
  CopyDeviceToDevice(res.ax_, a.ax_);
  if (a.HasRx()) {
    CopyDeviceToDevice(res.rx_, a.rx_);
  }
}

template <typename word>
void Context<word>::Add(Ct &res, const Ct &a, const Const &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = std::vector<DvView<word>>{res.BxView()};
  elem_handler_.AddConst(res_temp, np, {a.BxConstView()}, b.ConstView());
  CopyDeviceToDevice(res.ax_, a.ax_);
  if (a.HasRx()) {
    CopyDeviceToDevice(res.rx_, a.rx_);
  }
}

template <typename word>
void Context<word>::Sub(Ct &res, const Ct &a, const Ct &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  bool rx_sub = a.HasRx() && b.HasRx();
  MatchResultWith(res, a, b);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  if (rx_sub) {
    auto res_temp = res.ViewVector();
    elem_handler_.Sub(res_temp, np, a.ConstViewVector(), b.ConstViewVector());
  } else {
    auto res_temp = res.ViewVector(0, true);
    elem_handler_.Sub(res_temp, np, a.ConstViewVector(0, true),
                      b.ConstViewVector(0, true));
    if (a.HasRx()) {
      CopyDeviceToDevice(res.rx_, a.rx_);
    } else if (b.HasRx()) {
      auto res_temp = std::vector<DvView<word>>{res.RxView()};
      elem_handler_.Neg(res_temp, np, {b.RxConstView()});
    }
  }
}

template <typename word>
void Context<word>::Sub(Ct &res, const Ct &a, const Pt &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  MatchResultWith(res, a);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = std::vector<DvView<word>>{res.BxView()};
  elem_handler_.Sub(res_temp, np, {a.BxConstView()}, {b.ConstView()});
  CopyDeviceToDevice(res.ax_, a.ax_);
  if (a.HasRx()) {
    CopyDeviceToDevice(res.rx_, a.rx_);
  }
}

template <typename word>
void Context<word>::Sub(Ct &res, const Ct &a, const Const &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = std::vector<DvView<word>>{res.BxView()};
  elem_handler_.SubConst(res_temp, np, {a.BxConstView()}, b.ConstView());
  CopyDeviceToDevice(res.ax_, a.ax_);
  if (a.HasRx()) {
    CopyDeviceToDevice(res.rx_, a.rx_);
  }
}

template <typename word>
void Context<word>::Sub(Ct &res, const Pt &a, const Ct &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  MatchResultWith(res, b);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = std::vector<DvView<word>>{res.BxView()};
  elem_handler_.Sub(res_temp, np, {a.ConstView()}, {b.BxConstView()});
  if (b.HasRx()) {
    auto res_temp = std::vector<DvView<word>>{res.AxView(), res.RxView()};
    elem_handler_.Neg(res_temp, np, {b.AxConstView(), b.RxConstView()});
  } else {
    auto res_temp = std::vector<DvView<word>>{res.AxView()};
    elem_handler_.Neg(res_temp, np, {b.AxConstView()});
  }
}

template <typename word>
void Context<word>::Sub(Ct &res, const Const &a, const Ct &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  MatchResultWith(res, b);
  res.SetNumSlots(b.GetNumSlots());
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = std::vector<DvView<word>>{res.BxView()};
  elem_handler_.SubOppositeConst(res_temp, np, {b.BxConstView()},
                                 a.ConstView());
  if (b.HasRx()) {
    auto res_temp = std::vector<DvView<word>>{res.AxView(), res.RxView()};
    elem_handler_.Neg(res_temp, np, {b.AxConstView(), b.RxConstView()});
  } else {
    auto res_temp = std::vector<DvView<word>>{res.AxView()};
    elem_handler_.Neg(res_temp, np, {b.AxConstView()});
  }
}

template <typename word>
void Context<word>::Neg(Ct &res, const Ct &a) const {
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = res.ViewVector();
  elem_handler_.Neg(res_temp, np, a.ConstViewVector());
}

template <typename word>
void Context<word>::Mult(Ct &res, const Ct &a, const Ct &b) const {
  AssertSameNP(a, b);
  AssertFalse(a.HasRx() || b.HasRx(),
              "Relinearization required before Mult Ct x Ct");
  res.ModifyNP(a.GetNP());
  res.PrepareRx();
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale() * b.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = res.ViewVector();
  elem_handler_.Tensor(res_temp, np, a.ConstViewVector(0, true),
                       b.ConstViewVector(0, true));
}

template <typename word>
void Context<word>::Mult(Ct &res, const Ct &a, const Pt &b) const {
  AssertSameNP(a, b);
  MatchResultWith(res, a);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale() * b.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = res.ViewVector();
  elem_handler_.PMult(res_temp, np, a.ConstViewVector(), b.ConstView());
}

template <typename word>
void Context<word>::Mult(Ct &res, const Ct &a, const Const &b) const {
  AssertSameNP(a, b);
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale() * b.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = res.ViewVector();
  elem_handler_.MultConst(res_temp, np, a.ConstViewVector(), b.ConstView());
}

template <typename word>
bool Context<word>::IsMultUnsafeCompatible(int level1, int level2) const {
  if (level1 == level2) return true;

  int min_level = Min(level1, level2);
  int max_level = Max(level1, level2);

  NPInfo min_np = param_.LevelToNP(min_level, 0);
  NPInfo max_np = param_.LevelToNP(max_level, 0);

  return min_np.IsSubsetOf(max_np);
}

template <typename word>
void Context<word>::MultUnsafe(Ct &res, const Ct &a, const Ct &b,
                               int level) const {
  AssertFalse(a.HasRx() || b.HasRx(),
              "Relinearization required before MultUnsafe Ct x Ct");
  const NPInfo &a_np = a.GetNP();
  const NPInfo &b_np = b.GetNP();
  AssertTrue(a_np.num_aux_ == 0 && b_np.num_aux_ == 0,
             "MultUnsafe Ct x Ct should be only used for ciphertexts without "
             "aux primes");
  int a_level = param_.NPToLevel(a_np);
  int b_level = param_.NPToLevel(b_np);
  if (level == -1) {
    level = Min(a_level, b_level);
  }

  // In-place operation are not possible if the levels are different
  if ((&res == &a && a_level != level) || (&res == &b && b_level != level)) {
    Ct tmp;
    MultUnsafe(tmp, a, b, level);
    res = std::move(tmp);
    return;
  }

  // Target NPInfo
  NPInfo res_np = param_.LevelToNP(level, 0);
  AssertTrue(res_np.IsSubsetOf(a_np) && res_np.IsSubsetOf(b_np),
             "Incompatible levels for MultUnsafe Ct x Ct");

  // Actual computation
  res.ModifyNP(res_np);
  res.PrepareRx();
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale() * b.GetScale());

  int a_front_ignore = a_np.num_ter_ - res_np.num_ter_;
  int b_front_ignore = b_np.num_ter_ - res_np.num_ter_;

  auto res_temp = res.ViewVector();
  elem_handler_.Tensor(res_temp, res_np,
                       a.ConstViewVector(a_front_ignore, true),
                       b.ConstViewVector(b_front_ignore, true));
}

template <typename word>
void Context<word>::MultUnsafe(Ct &res, const Ct &a, const Pt &b,
                               int level) const {
  const NPInfo &a_np = a.GetNP();
  const NPInfo &b_np = b.GetNP();
  int a_level = param_.NPToLevel(a_np);
  int b_level = param_.NPToLevel(b_np);
  if (level == -1) {
    level = Min(a_level, b_level);
  }

  // In-place operation are not possible if the levels are different
  if (&res == &a && a_level != level) {
    Ct tmp;
    MultUnsafe(tmp, a, b, level);
    res = std::move(tmp);
    return;
  }

  // Target NPInfo
  int num_aux = Min(a_np.num_aux_, b_np.num_aux_);
  NPInfo res_np = param_.LevelToNP(level, num_aux);
  AssertTrue(res_np.IsSubsetOf(a_np) && res_np.IsSubsetOf(b_np),
             "Incompatible levels for MultUnsafe Ct x Pt");

  // Actual computation
  if (a.HasRx()) {
    res.ModifyNP(res_np);
    res.PrepareRx();
  } else {
    res.RemoveRx();
    res.ModifyNP(res_np);
  }
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale() * b.GetScale());

  int a_front_ignore = a_np.num_ter_ - res_np.num_ter_;
  int b_front_ignore = b_np.num_ter_ - res_np.num_ter_;

  auto res_temp = res.ViewVector();
  elem_handler_.PMult(res_temp, res_np, a.ConstViewVector(a_front_ignore),
                      b.ConstView(b_front_ignore));
}

template <typename word>
void Context<word>::MultUnsafe(Ct &res, const Ct &a, const Const &b,
                               int level) const {
  const NPInfo &a_np = a.GetNP();
  const NPInfo &b_np = b.GetNP();
  int a_level = param_.NPToLevel(a_np);
  int b_level = param_.NPToLevel(b_np);
  if (level == -1) {
    level = Min(a_level, b_level);
  }

  // In-place operation are not possible if the levels are different
  if (&res == &a && a_level != level) {
    Ct tmp;
    MultUnsafe(tmp, a, b, level);
    res = std::move(tmp);
    return;
  }

  // Target NPInfo
  int num_aux = Min(a_np.num_aux_, b_np.num_aux_);
  NPInfo res_np = param_.LevelToNP(level, num_aux);
  AssertTrue(res_np.IsSubsetOf(a_np) && res_np.IsSubsetOf(b_np),
             "Incompatible levels for MultUnsafe Ct x Const");

  // Actual computation
  if (a.HasRx()) {
    res.ModifyNP(res_np);
    res.PrepareRx();
  } else {
    res.RemoveRx();
    res.ModifyNP(res_np);
  }
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale() * b.GetScale());

  int a_front_ignore = a_np.num_ter_ - res_np.num_ter_;
  int b_front_ignore = b_np.num_ter_ - res_np.num_ter_;

  auto res_temp = res.ViewVector();
  elem_handler_.MultConst(res_temp, res_np, a.ConstViewVector(a_front_ignore),
                          b.ConstView(b_front_ignore));
}

template <typename word>
void Context<word>::Permute(Ct &res, const Ct &a, int rot_dist) const {
  int num_slots = a.GetNumSlots();
  int rot_idx = rot_dist % num_slots;
  if (rot_idx < 0) rot_idx += num_slots;

  if (rot_idx == 0) {
    Copy(res, a);
    return;
  }
  // in-place operation is not supported
  if (&res == &a) {
    Ct tmp;
    Permute(tmp, a, rot_idx);
    res = std::move(tmp);
    return;
  }

  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());
  NPInfo np = a.GetNP();

  auto res_temp = res.ViewVector();
  elem_handler_.Permute(res_temp, np, rot_idx, a.ConstViewVector());
  // elem_handler_.PermuteAccum(res_temp, np, {rot_idx}, {a.ConstViewVector()});
}

template <typename word>
void Context<word>::PermuteConjugate(Ct &res, const Ct &a) const {
  static constexpr int conj_rot_idx = -1;
  // in-place operation is not supported
  if (&res == &a) {
    Ct tmp;
    PermuteConjugate(tmp, a);
    res = std::move(tmp);
    return;
  }

  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = res.ViewVector();
  elem_handler_.Permute(res_temp, np, conj_rot_idx, a.ConstViewVector());
}

template <typename word>
void Context<word>::MultImaginaryUnit(Ct &res, const Ct &a) const {
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();

  auto res_temp = res.ViewVector();
  elem_handler_.MultImaginaryUnit(res_temp, np, a.ConstViewVector(),
                                  ntt_handler_.ImaginaryUnitConstView(np));
}

template <typename word>
void Context<word>::PairPack(Ct &res, const Ct &a, const Ct &b) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  AssertTrue(a.HasRx() == b.HasRx(), "PairPack: HasRx mismatch");
  MatchResultWith(res, a);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale());
  NPInfo np = res.GetNP();
  auto res_temp = res.ViewVector();
  elem_handler_.PairPack(res_temp, np, a.ConstViewVector(), b.ConstViewVector(),
                         ntt_handler_.ImaginaryUnitConstView(np));
}

template <typename word>
void Context<word>::PairPackSub(Ct &res, const Ct &left, const Ct &right) const {
  AssertSameNP(left, right);
  AssertSameScale(left, right);
  AssertTrue(left.HasRx() == right.HasRx(), "PairPackSub: HasRx mismatch");
  MatchResultWith(res, left);
  res.SetNumSlots(Max(left.GetNumSlots(), right.GetNumSlots()));
  res.SetScale(left.GetScale());
  const auto np = left.GetNP();
  auto views = res.ViewVector();
  elem_handler_.PairPack(views, np, left.ConstViewVector(), right.ConstViewVector(),
                         ntt_handler_.ImaginaryUnitConstView(np), true);
}

template <typename word>
void Context<word>::PairPackSubBatch(const std::vector<Ct *> &dst,
                                     const std::vector<const Ct *> &left,
                                     const std::vector<const Ct *> &right) const {
  const size_t size = dst.size();
  AssertTrue(size == left.size() && size == right.size(), "PairPackSubBatch: size mismatch");
  if (!size) return;
  if (size == 1) return PairPackSub(*dst.front(), *left.front(), *right.front());
  const auto np = left.front()->GetNP();
  const bool rx = left.front()->HasRx();
  std::vector<std::vector<DvView<word>>> outputs(size);
  std::vector<std::vector<DvConstView<word>>> lhs(size), rhs(size);
  for (size_t index = 0; index < size; ++index) {
    AssertSameScale(*left[index], *right[index]);
    AssertTrue(left[index]->GetNP() == np && right[index]->GetNP() == np &&
                   left[index]->HasRx() == rx && right[index]->HasRx() == rx,
               "PairPackSubBatch: incompatible layout");
    MatchResultWith(*dst[index], *left[index]);
    dst[index]->SetNumSlots(Max(left[index]->GetNumSlots(), right[index]->GetNumSlots()));
    dst[index]->SetScale(left[index]->GetScale());
    outputs[index] = dst[index]->ViewVector();
    lhs[index] = left[index]->ConstViewVector();
    rhs[index] = right[index]->ConstViewVector();
  }
  elem_handler_.PairPackSubBatch(outputs, np, lhs, rhs,
                                 ntt_handler_.ImaginaryUnitConstView(np));
}

template <typename word>
void Context<word>::UnpackRI(Ct &re, Ct &im, const Ct &z, const Ct &cj) const {
  AssertSameNP(z, cj);
  AssertSameScale(z, cj);
  AssertTrue(z.HasRx() == cj.HasRx(), "UnpackRI: HasRx mismatch");
  AssertTrue(&re != &im, "UnpackRI: re and im must be distinct");
  MatchResultWith(re, z);
  MatchResultWith(im, cj);
  const int slots = Max(z.GetNumSlots(), cj.GetNumSlots());
  re.SetNumSlots(slots);
  im.SetNumSlots(slots);
  re.SetScale(z.GetScale());
  im.SetScale(z.GetScale());
  NPInfo np = re.GetNP();
  auto re_view = re.ViewVector();
  auto im_view = im.ViewVector();
  elem_handler_.UnpackRI(re_view, im_view, np, z.ConstViewVector(),
                         cj.ConstViewVector(),
                         ntt_handler_.ImaginaryUnitConstView(np));
}

template <typename word>
void Context<word>::UnpackRIBatch(std::vector<Ct *> &re, std::vector<Ct *> &im,
                                  const std::vector<const Ct *> &zs,
                                  const std::vector<const Ct *> &cjs) const {
  const size_t n = zs.size();
  AssertTrue(n == re.size() && n == im.size() && n == cjs.size(),
             "UnpackRIBatch: size mismatch");
  if (n == 0) return;
  if (n == 1) {
    UnpackRI(*re[0], *im[0], *zs[0], *cjs[0]);
    return;
  }
  const NPInfo np = zs[0]->GetNP();
  bool homogeneous = !zs[0]->HasRx() && !cjs[0]->HasRx() &&
                     (zs[0]->GetNP() == cjs[0]->GetNP());
  for (size_t i = 0; homogeneous && i < n; ++i) {
    homogeneous = (zs[i]->GetNP() == np) && (cjs[i]->GetNP() == np) &&
                  !zs[i]->HasRx() && !cjs[i]->HasRx();
  }
  if (!homogeneous) {
    for (size_t i = 0; i < n; ++i) UnpackRI(*re[i], *im[i], *zs[i], *cjs[i]);
    return;
  }
  std::vector<std::vector<DvView<word>>> re_views(n), im_views(n);
  std::vector<std::vector<DvConstView<word>>> z_views(n), cj_views(n);
  for (size_t i = 0; i < n; ++i) {
    AssertSameScale(*zs[i], *cjs[i]);
    re[i]->RemoveRx();
    re[i]->ModifyNP(np);
    im[i]->RemoveRx();
    im[i]->ModifyNP(np);
    const int slots = Max(zs[i]->GetNumSlots(), cjs[i]->GetNumSlots());
    re[i]->SetNumSlots(slots);
    im[i]->SetNumSlots(slots);
    re[i]->SetScale(zs[i]->GetScale());
    im[i]->SetScale(zs[i]->GetScale());
    re_views[i] = re[i]->ViewVector();
    im_views[i] = im[i]->ViewVector();
    z_views[i] = zs[i]->ConstViewVector();
    cj_views[i] = cjs[i]->ConstViewVector();
  }
  elem_handler_.UnpackRIBatch(re_views, im_views, np, z_views, cj_views,
                              ntt_handler_.ImaginaryUnitConstView(np));
}

template <typename word>
void Context<word>::AddInlineConst(Ct &res, const Ct &a, double number) const {
  NPInfo np = a.GetNP();
  const int level = param_.NPToLevel(np);
  if (np.GetNumTotal() > InlineConst<word>::kMaxLimbs) {
    Const c;
    encoder_.EncodeConstant(c, level, a.GetScale(), number, np.num_aux_);
    Add(res, a, c);
    return;
  }
  InlineConst<word> ic;
  encoder_.EncodeConstantHost(ic, level, a.GetScale(), number, np.num_aux_);
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale());
  if (&res == &a) {
    std::vector<DvView<word>> bx_dst{res.BxView()};
    elem_handler_.AddInlineConst(bx_dst, np, {a.BxConstView()}, ic, false);
  } else {
    auto dst_v = res.ViewVector();
    elem_handler_.AddInlineConst(dst_v, np, a.ConstViewVector(), ic, true);
  }
}

template <typename word>
void Context<word>::MultInlineConst(Ct &res, const Ct &a, double number,
                                    double const_scale) const {
  NPInfo np = a.GetNP();
  const int level = param_.NPToLevel(np);
  if (np.GetNumTotal() > InlineConst<word>::kMaxLimbs) {
    Const c;
    encoder_.EncodeConstant(c, level, const_scale, number, np.num_aux_);
    Mult(res, a, c);
    return;
  }
  InlineConst<word> ic;
  encoder_.EncodeConstantHost(ic, level, const_scale, number, np.num_aux_);
  MatchResultWith(res, a);
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale() * const_scale);
  auto dst_v = res.ViewVector();
  elem_handler_.MultInlineConst(dst_v, np, a.ConstViewVector(), ic);
}

template <typename word>
void Context<word>::MultInlineConstBatch(
    std::vector<Ct *> &res, const std::vector<const Ct *> &cts,
    const std::vector<double> &numbers,
    const std::vector<int> &const_indices) const {
  const size_t n = cts.size();
  AssertTrue(n == res.size() && n == const_indices.size(),
             "MultInlineConstBatch: size mismatch");
  if (n == 0) return;
  const NPInfo np = cts[0]->GetNP();
  const double scale = cts[0]->GetScale();
  bool fast_ok = !cts[0]->HasRx() && np.GetNumTotal() <= InlineConst<word>::kMaxLimbs;
  for (size_t i = 1; fast_ok && i < n; ++i) {
    fast_ok = !cts[i]->HasRx() && (cts[i]->GetNP() == np) &&
              (cts[i]->GetScale() == scale);
  }
  if (!fast_ok) {
    for (size_t i = 0; i < n; ++i) {
      MultInlineConst(*res[i], *cts[i], numbers.at(const_indices[i]),
                      cts[i]->GetScale());
    }
    return;
  }
  const int level = param_.NPToLevel(np);
  std::vector<InlineConst<word>> ics(numbers.size());
  for (size_t c = 0; c < numbers.size(); ++c) {
    encoder_.EncodeConstantHost(ics[c], level, scale, numbers[c], np.num_aux_);
  }
  std::vector<std::vector<DvView<word>>> dst_views(n);
  std::vector<std::vector<DvConstView<word>>> src_views(n);
  for (size_t i = 0; i < n; ++i) {
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    res[i]->SetScale(scale * scale);
    dst_views[i] = res[i]->ViewVector();
    src_views[i] = cts[i]->ConstViewVector();
  }
  elem_handler_.MultInlineConstBatch(dst_views, np, src_views, ics,
                                     const_indices);
}

template <typename word>
void Context<word>::AddInlineConstBatch(
    std::vector<Ct *> &res, const std::vector<const Ct *> &cts,
    const std::vector<double> &numbers,
    const std::vector<int> &const_indices) const {
  const size_t n = cts.size();
  AssertTrue(n == res.size() && n == const_indices.size(),
             "AddInlineConstBatch: size mismatch");
  if (n == 0) return;
  const NPInfo np = cts[0]->GetNP();
  const double scale = cts[0]->GetScale();
  bool fast_ok = !cts[0]->HasRx() && np.GetNumTotal() <= InlineConst<word>::kMaxLimbs;
  for (size_t i = 1; fast_ok && i < n; ++i) {
    fast_ok = !cts[i]->HasRx() && (cts[i]->GetNP() == np) &&
              (cts[i]->GetScale() == scale);
  }
  if (!fast_ok) {
    for (size_t i = 0; i < n; ++i) {
      AddInlineConst(*res[i], *cts[i], numbers.at(const_indices[i]));
    }
    return;
  }
  const int level = param_.NPToLevel(np);
  std::vector<InlineConst<word>> ics(numbers.size());
  for (size_t c = 0; c < numbers.size(); ++c) {
    encoder_.EncodeConstantHost(ics[c], level, scale, numbers[c], np.num_aux_);
  }
  std::vector<std::vector<DvView<word>>> dst_views(n);
  std::vector<std::vector<DvConstView<word>>> src_views(n);
  for (size_t i = 0; i < n; ++i) {
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    res[i]->SetScale(scale);
    dst_views[i] = res[i]->ViewVector();
    src_views[i] = cts[i]->ConstViewVector();
  }
  elem_handler_.AddInlineConstBatch(dst_views, np, src_views, ics,
                                    const_indices);
}

template <typename word>
void Context<word>::AffineInlineConstBatch(std::vector<Ct *> &res,
                                           const std::vector<const Ct *> &cts,
                                           double a, double b) const {
  const size_t n = cts.size();
  AssertTrue(n == res.size(), "AffineInlineConstBatch: size mismatch");
  if (n == 0) return;
  const NPInfo np = cts[0]->GetNP();
  const double scale = cts[0]->GetScale();
  bool fast_ok = !cts[0]->HasRx() && np.GetNumTotal() <= InlineConst<word>::kMaxLimbs;
  for (size_t i = 1; fast_ok && i < n; ++i) {
    fast_ok = !cts[i]->HasRx() && (cts[i]->GetNP() == np) &&
              (cts[i]->GetScale() == scale);
  }
  if (!fast_ok) {
    for (size_t i = 0; i < n; ++i) {
      MultInlineConst(*res[i], *cts[i], a, cts[i]->GetScale());
      AddInlineConst(*res[i], *res[i], b);
    }
    return;
  }
  const int level = param_.NPToLevel(np);
  InlineConst<word> ia, ib;
  encoder_.EncodeConstantHost(ia, level, scale, a, np.num_aux_);
  encoder_.EncodeConstantHost(ib, level, scale * scale, b, np.num_aux_);
  std::vector<std::vector<DvView<word>>> dst_views(n);
  std::vector<std::vector<DvConstView<word>>> src_views(n);
  for (size_t i = 0; i < n; ++i) {
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    res[i]->SetScale(scale * scale);
    dst_views[i] = res[i]->ViewVector();
    src_views[i] = cts[i]->ConstViewVector();
  }
  elem_handler_.AffineInlineConstBatch(dst_views, np, src_views, ia, ib);
}

template <typename word>
void Context<word>::DoubleSubOneInlineBatch(
    std::vector<Ct *> &res, const std::vector<const Ct *> &cts) const {
  const size_t n = cts.size();
  AssertTrue(n == res.size(), "DoubleSubOneInlineBatch: size mismatch");
  if (n == 0) return;
  const NPInfo np = cts[0]->GetNP();
  const double scale = cts[0]->GetScale();
  bool fast_ok = !cts[0]->HasRx() && np.GetNumTotal() <= InlineConst<word>::kMaxLimbs;
  for (size_t i = 1; fast_ok && i < n; ++i) {
    fast_ok = !cts[i]->HasRx() && (cts[i]->GetNP() == np) &&
              (cts[i]->GetScale() == scale);
  }
  if (!fast_ok) {
    for (size_t i = 0; i < n; ++i) {
      Add(*res[i], *cts[i], *cts[i]);
      AddInlineConst(*res[i], *res[i], -1.0);
    }
    return;
  }
  const int level = param_.NPToLevel(np);
  InlineConst<word> neg_one;
  encoder_.EncodeConstantHost(neg_one, level, scale, -1.0, np.num_aux_);
  std::vector<std::vector<DvView<word>>> dst_views(n);
  std::vector<std::vector<DvConstView<word>>> src_views(n);
  for (size_t i = 0; i < n; ++i) {
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    res[i]->SetScale(scale);
    dst_views[i] = res[i]->ViewVector();
    src_views[i] = cts[i]->ConstViewVector();
  }
  elem_handler_.DoubleSubOneInlineBatch(dst_views, np, src_views, neg_one);
}

template <typename word>
void Context<word>::SubMultInlineConst(Ct &res, const Ct &a, const Ct &b,
                                       double number,
                                       double const_scale) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  AssertTrue(a.HasRx() == b.HasRx(), "SubMultInlineConst: HasRx mismatch");
  NPInfo np = a.GetNP();
  const int level = param_.NPToLevel(np);
  if (np.GetNumTotal() > InlineConst<word>::kMaxLimbs) {
    Ct diff;
    Sub(diff, a, b);
    MultInlineConst(res, diff, number, const_scale);
    return;
  }
  InlineConst<word> ic;
  encoder_.EncodeConstantHost(ic, level, const_scale, number, np.num_aux_);
  MatchResultWith(res, a);
  res.SetNumSlots(Max(a.GetNumSlots(), b.GetNumSlots()));
  res.SetScale(a.GetScale() * const_scale);
  auto dst_v = res.ViewVector();
  elem_handler_.SubMultInlineConst(dst_v, np, a.ConstViewVector(),
                                   b.ConstViewVector(), ic);
}

template <typename word>
void Context<word>::AddBatch(std::vector<Ct *> &res,
                             const std::vector<const Ct *> &lhs,
                             const std::vector<const Ct *> &rhs) const {
  const size_t n = lhs.size();
  AssertTrue(n == res.size() && n == rhs.size(), "AddBatch: size mismatch");
  if (n == 0) return;
  if (n == 1) {
    Add(*res[0], *lhs[0], *rhs[0]);
    return;
  }
  const NPInfo np = lhs[0]->GetNP();
  bool fast_ok = !lhs[0]->HasRx() && !rhs[0]->HasRx() && (rhs[0]->GetNP() == np);
  for (size_t i = 0; fast_ok && i < n; ++i) {
    fast_ok = !lhs[i]->HasRx() && !rhs[i]->HasRx() &&
              (lhs[i]->GetNP() == np) && (rhs[i]->GetNP() == np);
  }
  if (!fast_ok) {
    for (size_t i = 0; i < n; ++i) Add(*res[i], *lhs[i], *rhs[i]);
    return;
  }
  std::vector<std::vector<DvView<word>>> dst_v(n);
  std::vector<std::vector<DvConstView<word>>> lhs_v(n), rhs_v(n);
  for (size_t i = 0; i < n; ++i) {
    AssertSameScale(*lhs[i], *rhs[i]);
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetNumSlots(Max(lhs[i]->GetNumSlots(), rhs[i]->GetNumSlots()));
    res[i]->SetScale(lhs[i]->GetScale());
    dst_v[i] = res[i]->ViewVector();
    lhs_v[i] = lhs[i]->ConstViewVector();
    rhs_v[i] = rhs[i]->ConstViewVector();
  }
  elem_handler_.AddBatch(dst_v, np, lhs_v, rhs_v);
}

template <typename word>
void Context<word>::AddConstBatch(std::vector<Ct *> &res,
                                  const std::vector<const Ct *> &cts,
                                  const Const &b) const {
  const size_t n = cts.size();
  AssertTrue(n == res.size(), "AddConstBatch: size mismatch");
  if (n == 0) return;
  if (n == 1) {
    Add(*res[0], *cts[0], b);
    return;
  }
  const NPInfo np = b.GetNP();
  bool fast_ok = true;
  for (size_t i = 0; fast_ok && i < n; ++i) {
    fast_ok = !cts[i]->HasRx() && (cts[i]->GetNP() == np);
  }
  if (!fast_ok) {
    for (size_t i = 0; i < n; ++i) Add(*res[i], *cts[i], b);
    return;
  }
  std::vector<std::vector<DvView<word>>> dst_v(n);
  std::vector<std::vector<DvConstView<word>>> src_v(n);
  for (size_t i = 0; i < n; ++i) {
    AssertSameScale(*cts[i], b);
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    res[i]->SetScale(cts[i]->GetScale());
    dst_v[i] = res[i]->ViewVector();
    src_v[i] = cts[i]->ConstViewVector();
  }
  elem_handler_.AddConstBatch(dst_v, np, src_v, b.ConstView());
}

template <typename word>
void Context<word>::MultConstBatch(std::vector<Ct *> &res,
                                   const std::vector<const Ct *> &cts,
                                   const Const &b) const {
  const size_t n = cts.size();
  AssertTrue(n == res.size(), "MultConstBatch: size mismatch");
  if (n == 0) return;
  if (n == 1) {
    Mult(*res[0], *cts[0], b);
    return;
  }
  const NPInfo np = b.GetNP();
  bool fast_ok = true;
  for (size_t i = 0; fast_ok && i < n; ++i) {
    fast_ok = !cts[i]->HasRx() && (cts[i]->GetNP() == np);
  }
  if (!fast_ok) {
    for (size_t i = 0; i < n; ++i) Mult(*res[i], *cts[i], b);
    return;
  }
  std::vector<std::vector<DvView<word>>> dst_v(n);
  std::vector<std::vector<DvConstView<word>>> src_v(n);
  for (size_t i = 0; i < n; ++i) {
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    res[i]->SetScale(cts[i]->GetScale() * b.GetScale());
    dst_v[i] = res[i]->ViewVector();
    src_v[i] = cts[i]->ConstViewVector();
  }
  elem_handler_.MultConstBatch(dst_v, np, src_v, b.ConstView());
}

template <typename word>
void Context<word>::Relinearize(Ct &res, const Ct &a, const Evk &key) const {
  AssertTrue(a.HasRx(), "Relinearize requires aux");
  MultKey(res, a, key);
}

template <typename word>
void Context<word>::AdjustLevelForMultKey(int &level, const int num_q,
                                          const int num_aux) const {
  if (level == 0) {
    // This still has some issues if alpha == num_q at level 0
    if (num_aux != param_.alpha_) {
      level = -1;  // maybe...
    }
  }
  if (level == -1) {
    AssertTrue(num_aux == num_q, "Invalid setting for DTS");
  } else {
    AssertTrue(num_aux == param_.alpha_,
               "Invalid setting for MultKeyNoModDown");
  }
}

template <typename word>
void Context<word>::MultKey(Ct &res, const Ct &a, const Evk &key,
                            int permute_amount, bool add_identity) const {
  NPInfo np = a.GetNP();
  int level = param_.NPToLevel(np);
  int num_aux = key.GetNP().num_aux_;
  int num_q = np.GetNumQ();
  AdjustLevelForMultKey(level, num_q, num_aux);
  const auto &mod_switcher =
      level == -1 ? GetDtSModSwitchHandler() : mod_switch_handlers_.at(level);

  const int prime_offset =
      ((level == -1) ? 0 : (param_.GetMaxNumTer() - np.num_ter_));
  const int padded_num_q = num_q + prime_offset;
  const int beta = DivCeil(padded_num_q, num_aux);
  int active_count = 0;
  for (int i = 0; i < beta; ++i) {
    if (Min((i + 1) * num_aux, padded_num_q) > prime_offset) ++active_count;
  }
  const NPInfo np_accum(np.num_main_, np.num_ter_, num_aux);
  const bool use_arena =
      !UseActiveStream() && np.num_aux_ == 0 && active_count > 0 && active_count <= 5;

  Ct accum;
  const word *source_ptrs[2] = {nullptr, nullptr};
  if (use_arena) {
    const size_t poly_words =
        static_cast<size_t>(num_q + num_aux) * param_.degree_;
    const size_t modup_words = static_cast<size_t>(active_count) * poly_words;
    if (ks_modup_arena_.size() < modup_words)
      ks_modup_arena_.ResetSize(static_cast<int>(modup_words));
    if (ks_accum_arena_.size() < 2u * poly_words)
      ks_accum_arena_.ResetSize(static_cast<int>(2u * poly_words));
    word *modup_ptr = ks_modup_arena_.data();
    word *acc_ptr = ks_accum_arena_.data();

    std::vector<DvView<word>> mod_up_views;
    std::vector<DvConstView<word>> mod_up_const_views;
    mod_up_views.reserve(beta);
    mod_up_const_views.reserve(beta);
    size_t slot = 0;
    for (int i = 0; i < beta; ++i) {
      if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
        mod_up_views.emplace_back(nullptr, 0, 0);
        mod_up_const_views.emplace_back(nullptr, 0, 0);
      } else {
        mod_up_views.emplace_back(modup_ptr + slot * poly_words,
                                  static_cast<int>(poly_words),
                                  num_aux * param_.degree_);
        mod_up_const_views.emplace_back(modup_ptr + slot * poly_words,
                                        static_cast<int>(poly_words),
                                        num_aux * param_.degree_);
        ++slot;
      }
    }
    DvConstView<word> p_prod =
        (level == -1) ? p_prod_dts_.ConstView(0) : GetPProd(np);
    ModUpOriginalSlices<word> original_slices;
    const bool use_original = CanUseHoistOriginalSlices<word>(
        level, beta, prime_offset, num_aux, param_.degree_, key.IsSeeded());
    const ModUpOriginalSlices<word> *os_ptr = nullptr;
    const DvConstView<word> src_poly =
        a.HasRx() ? a.RxConstView() : a.AxConstView();
    if (use_original) {
      original_slices = mod_switcher.ModUpForHoist(mod_up_views, src_poly,
                                                   cudaStreamLegacy);
      os_ptr = &original_slices;
    } else {
      mod_switcher.ModUp(mod_up_views, src_poly);
    }
    std::vector<DvView<word>> accum_views;
    accum_views.reserve(2);
    accum_views.emplace_back(acc_ptr, static_cast<int>(poly_words),
                             num_aux * param_.degree_);
    accum_views.emplace_back(acc_ptr + poly_words, static_cast<int>(poly_words),
                             num_aux * param_.degree_);
    const word *orig_ax = a.HasRx() ? a.AxConstView().data() : nullptr;
    const word *id_ax = (!a.HasRx() && add_identity && permute_amount != 0)
                            ? a.AxConstView().data()
                            : nullptr;
    MultKeyNoModDownToViews(accum_views, mod_up_const_views, np, key, os_ptr,
                            p_prod.data(), a.BxConstView().data(), orig_ax,
                            permute_amount, false, id_ax);
    source_ptrs[0] = acc_ptr;
    source_ptrs[1] = acc_ptr + poly_words;
  } else {
    MultKeyNoModDown(accum, a, key, permute_amount, add_identity);
    source_ptrs[0] = accum.BxConstView().data();
    source_ptrs[1] = accum.AxConstView().data();
  }

  // Prepare result
  res.RemoveRx();
  res.ModifyNP(np);
  res.SetScale(a.GetScale());
  res.SetNumSlots(a.GetNumSlots());

  auto res_bx_view = res.BxView();
  auto res_ax_view = res.AxView();
  const DvView<word> result_views[2] = {res_bx_view, res_ax_view};
  word *result_ptrs[2] = {res_bx_view.data(), res_ax_view.data()};
  mod_switcher.ModDownBatch(result_views, result_ptrs, source_ptrs, 2,
                            use_arena ? np_accum : accum.GetNP());
}

template <typename word>
void Context<word>::MultKeyBatch(std::vector<Ct *> &res,
                                 const std::vector<const Ct *> &cts,
                                 const Evk &key, int permute_amount,
                                 bool add_identity) const {
  AssertTrue(res.size() == cts.size(),
             "MultKeyBatch: result/input size mismatch");
  if (cts.empty()) return;
  for (size_t i = 0; i < cts.size(); ++i) {
    AssertTrue(res[i] != nullptr && cts[i] != nullptr,
               "MultKeyBatch: null ciphertext");
  }
  if (cts.size() == 1) {
    MultKey(*res[0], *cts[0], key, permute_amount, add_identity);
    return;
  }
  for (size_t i = 1; i < cts.size(); ++i) {
    if (!BatchCompatible(*cts[0], *cts[i])) {
      for (size_t j = 0; j < cts.size(); ++j)
        MultKey(*res[j], *cts[j], key, permute_amount, add_identity);
      return;
    }
  }

  const NPInfo np = cts[0]->GetNP();
  {
    const int num_q = np.GetNumQ();
    int lvl = param_.NPToLevel(np);
    const int num_aux = key.GetNP().num_aux_;
    AdjustLevelForMultKey(lvl, num_q, num_aux);
    const int po = (lvl == -1) ? 0 : (param_.GetMaxNumTer() - np.num_ter_);
    const int padded = num_q + po;
    const int beta = DivCeil(padded, num_aux);
    int active = 0;
    for (int i = 0; i < beta; ++i)
      if (Min((i + 1) * num_aux, padded) > po) ++active;
    const size_t tile = ComputeKsL2TileBatch(cts.size(), num_q, num_aux, active,
                                             param_.degree_, sizeof(word));
    if (tile < cts.size()) {
      for (size_t off = 0; off < cts.size(); off += tile) {
        const size_t n = std::min(tile, cts.size() - off);
        std::vector<Ct *> sub_res(res.begin() + off, res.begin() + off + n);
        std::vector<const Ct *> sub_cts(cts.begin() + off, cts.begin() + off + n);
        MultKeyBatch(sub_res, sub_cts, key, permute_amount, add_identity);
      }
      return;
    }
  }

  std::vector<std::vector<DvView<word>>> accum_views;
  std::vector<Ct> fallback_accum;
  MultKeyNoModDownBatchToViews(accum_views, fallback_accum, cts, key,
                               permute_amount, add_identity);

  int level = param_.NPToLevel(np);
  const int num_aux = key.GetNP().num_aux_;
  AdjustLevelForMultKey(level, np.GetNumQ(), num_aux);
  const auto &switcher = level == -1 ? GetDtSModSwitchHandler()
                                     : mod_switch_handlers_.at(level);
  const NPInfo np_accum(np.num_main_, np.num_ter_, num_aux);
  std::vector<DvView<word>> views;
  std::vector<word *> dst;
  std::vector<const word *> src;
  views.reserve(2 * cts.size());
  dst.reserve(2 * cts.size());
  src.reserve(2 * cts.size());
  for (size_t i = 0; i < cts.size(); ++i) {
    res[i]->RemoveRx();
    res[i]->ModifyNP(np);
    res[i]->SetScale(cts[i]->GetScale());
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    auto bx = res[i]->BxView();
    auto ax = res[i]->AxView();
    views.push_back(bx);
    views.push_back(ax);
    dst.push_back(bx.data());
    dst.push_back(ax.data());
    src.push_back(accum_views[i][0].data());
    src.push_back(accum_views[i][1].data());
  }
  switcher.ModDownBatch(views.data(), dst.data(), src.data(),
                        static_cast<int>(dst.size()), np_accum,
                        cudaStreamLegacy, boot_hoist_l2_bytes_);
}

template <typename word>
void Context<word>::HoistRotateSum(Ct &res, const Ct &a, const EvkMap<word> &keys,
                                   const std::vector<int> &rotations, bool add_input) const {
  std::vector<Ct *> result_ptrs{&res};
  std::vector<const Ct *> input_ptrs{&a};
  std::vector<const Evk *> key_ptrs;
  key_ptrs.reserve(rotations.size());
  const int slots = a.GetNumSlots();
  for (int rotation : rotations) {
    int normalized = slots == 0 ? 0 : rotation % slots;
    if (normalized < 0) normalized += slots;
    key_ptrs.push_back(normalized == 0 ? nullptr
                                      : &keys.GetRotationKey(normalized));
  }
  HoistRotateSumBatch(result_ptrs, input_ptrs, key_ptrs, rotations, add_input);
}

template <typename word>
void Context<word>::HoistRotateSumBatch(
    std::vector<Ct *> &res, const std::vector<const Ct *> &cts,
    const std::vector<const Evk *> &rot_keys,
    const std::vector<int> &rot_dists, bool add_input) const {
  if (cts.empty()) return;
  AssertTrue(res.size() == cts.size(),
             "HoistRotateSumBatch: result/input size mismatch");
  AssertTrue(rot_keys.size() == rot_dists.size(),
             "HoistRotateSumBatch: key/rotation size mismatch");
  for (size_t b = 0; b < cts.size(); ++b)
    AssertTrue(res[b] != nullptr && cts[b] != nullptr,
               "HoistRotateSumBatch: null ciphertext");
  if (rot_dists.empty()) {
    bool alias = false;
    for (size_t b = 0; b < cts.size(); ++b)
      for (size_t j = 0; j < cts.size(); ++j)
        alias = alias || (res[b] == cts[j]);
    std::vector<Ct> preserved;
    if (alias) {
      preserved.resize(cts.size());
      for (size_t b = 0; b < cts.size(); ++b) Copy(preserved[b], *cts[b]);
    }
    for (size_t b = 0; b < cts.size(); ++b) {
      const Ct *source = preserved.empty() ? cts[b] : &preserved[b];
      if (add_input)
        Copy(*res[b], *source);
      else
        Sub(*res[b], *source, *source);
    }
    return;
  }

  const int slots = cts[0]->GetNumSlots();
  AssertTrue(slots > 0, "HoistRotateSumBatch: invalid slot count");
  std::vector<int> normalized(rot_dists.size());
  size_t zero_count = 0;
  for (size_t s = 0; s < rot_dists.size(); ++s) {
    normalized[s] = rot_dists[s] % slots;
    if (normalized[s] < 0) normalized[s] += slots;
    if (normalized[s] == 0) ++zero_count;
  }
  const size_t identity_count = (add_input ? 1 : 0) + zero_count;

  auto inputs_alias_outputs = [&] {
    for (size_t b = 0; b < cts.size(); ++b)
      for (size_t j = 0; j < cts.size(); ++j)
        if (res[b] == cts[j]) return true;
    return false;
  };

  auto add_identity_copies = [&](size_t b, size_t count, const Ct *source) {
    if (count == 0) return;
    Copy(*res[b], *source);
    for (size_t i = 1; i < count; ++i) Add(*res[b], *res[b], *source);
  };

  bool all_zero = (zero_count == normalized.size());
  if (all_zero) {
    std::vector<Ct> preserved;
    if (inputs_alias_outputs()) {
      preserved.resize(cts.size());
      for (size_t b = 0; b < cts.size(); ++b) Copy(preserved[b], *cts[b]);
    }
    for (size_t b = 0; b < cts.size(); ++b) {
      const Ct *source = preserved.empty() ? cts[b] : &preserved[b];
      if (identity_count == 0)
        Sub(*res[b], *source, *source);
      else
        add_identity_copies(b, identity_count, source);
    }
    return;
  }

  auto fallback = [&] {
    std::vector<Ct> preserved;
    if (inputs_alias_outputs()) {
      preserved.resize(cts.size());
      for (size_t b = 0; b < cts.size(); ++b) Copy(preserved[b], *cts[b]);
    }
    for (size_t b = 0; b < cts.size(); ++b) {
      const Ct *source = preserved.empty() ? cts[b] : &preserved[b];
      bool have_result = false;
      if (identity_count != 0) {
        add_identity_copies(b, identity_count, source);
        have_result = true;
      }
      for (size_t s = 0; s < normalized.size(); ++s) {
        if (normalized[s] == 0) continue;
        Ct rotated;
        HRot(rotated, *source, *rot_keys[s], normalized[s]);
        if (!have_result) {
          Copy(*res[b], rotated);
          have_result = true;
        } else {
          Add(*res[b], *res[b], rotated);
        }
      }
      if (!have_result) Sub(*res[b], *source, *source);
    }
  };

  if (inputs_alias_outputs()) {
    fallback();
    return;
  }

  for (size_t s = 0; s < normalized.size(); ++s) {
    if (normalized[s] == 0) continue;
    AssertTrue(rot_keys[s] != nullptr,
               "HoistRotateSumBatch: missing rotation key");
  }
  const NPInfo np = cts[0]->GetNP();
  if (np.num_aux_ != 0 || cts[0]->HasRx()) {
    fallback();
    return;
  }
  for (size_t b = 1; b < cts.size(); ++b) {
    if (!BatchCompatible(*cts[0], *cts[b])) {
      fallback();
      return;
    }
  }
  if (cts.size() >= 2 && !BatchKeySwitchEnabled()) {
    fallback();
    return;
  }

  const int num_aux = [&] {
    for (const Evk *key : rot_keys)
      if (key != nullptr) return key->GetNP().num_aux_;
    return 0;
  }();
  AssertTrue(num_aux > 0, "HoistRotateSumBatch: invalid rotation key");
  int level = param_.NPToLevel(np);
  AdjustLevelForMultKey(level, np.GetNumQ(), num_aux);
  if (level == -1) {
    fallback();
    return;
  }
  const int prime_offset = param_.GetMaxNumTer() - np.num_ter_;
  const int padded_num_q = np.GetNumQ() + prime_offset;
  const int beta = DivCeil(padded_num_q, num_aux);
  std::vector<int> active_digits;
  for (int d = 0; d < beta; ++d) {
    if (Min((d + 1) * num_aux, padded_num_q) > prime_offset)
      active_digits.push_back(d);
  }
  if (active_digits.empty() || active_digits.size() > 5) {
    fallback();
    return;
  }
  bool any_compact_seed = false;
  bool all_stored = true;
  for (size_t s = 0; s < normalized.size(); ++s) {
    if (normalized[s] == 0) continue;
    const Evk &key = *rot_keys[s];
    const NPInfo key_np = key.GetNP();
    AssertTrue(key_np.num_main_ >= np.num_main_ &&
                   key_np.num_ter_ >= np.num_ter_ &&
                   key_np.num_aux_ == num_aux && key.GetBeta() >= beta,
               "HoistRotateSumBatch: rotation key coverage");
    MaybePromoteHotEvk(key);
    const bool has_ax = key.HasResidentAx();
    const bool compact = key.IsSeeded() && !has_ax;
    AssertTrue(compact || has_ax,
               "HoistRotateSumBatch: evaluation key has no ax");
    any_compact_seed = any_compact_seed || compact;
    all_stored = all_stored && has_ax;
  }
  if (any_compact_seed && !std::is_same_v<word, uint32_t>) {
    fallback();
    return;
  }
  const bool use_original = CanUseHoistOriginalSlices<word>(
      level, beta, prime_offset, num_aux, param_.degree_, any_compact_seed);
  const auto &switcher = mod_switch_handlers_.at(level);
  NPInfo p_prod_np = np;
  const DvConstView<word> p_prod = GetPProd(p_prod_np);
  const NPInfo np_accum(np.num_main_, np.num_ter_, num_aux);
  const bool seed_identity = identity_count != 0;
  const bool fused_stored = use_original && all_stored;
  // Route both all-cold-seeded and mixed hot+cold batches through the fused
  // multi-step kernel (passing hot key_ax pointers where available to skip ChaCha).
  const bool fused_seeded =
      use_original && !all_stored && any_compact_seed &&
      std::is_same_v<word, uint32_t> && (param_.degree_ % 1024 == 0);
  size_t nonzero_steps = 0;
  for (int distance : normalized)
    if (distance != 0) ++nonzero_steps;
  // Fused sum (MultKeyFusedSumBatchSeededKernel) streams ModUp across all steps
  // and only writes accum at the end, so ModUp and accum do not compete in L2.
  // Capping b_tile at 4 unlocks kBatch=4 on 4090 (72 MiB L2: -24 ms/L) while
  // keeping PRO 6000 (128 MiB L2) at optimal kBatch=4 (avoids kBatch=8 thrash).
  static const bool fused_sum_joint = []() -> bool {
    const char *env = std::getenv("CHEDDAR_FUSED_SUM_JOINT");
    if (env == nullptr || env[0] == '\0') return false;
    return std::atoi(env) != 0;
  }();
  static const size_t fused_sum_max_b = []() -> size_t {
    const char *env = std::getenv("CHEDDAR_FUSED_SUM_MAX_B");
    if (env == nullptr || env[0] == '\0') return 4;
    const int v = std::atoi(env);
    return (v >= 2 && v <= 8) ? static_cast<size_t>(v) : 4;
  }();
  size_t b_tile = 0;
  if (!fused_sum_joint && (fused_stored || fused_seeded)) {
    const size_t budget = KsL2TileBudgetBytes();
    const size_t poly_bytes = static_cast<size_t>(np.GetNumQ() + num_aux) *
                              static_cast<size_t>(param_.degree_) * sizeof(word);
    const size_t factor =
        active_digits.size() > 2 ? active_digits.size() : size_t(2);
    const size_t per_ct = factor * poly_bytes;
    const size_t tile =
        (budget == 0 || per_ct == 0) ? cts.size() : FloorPow2Tile(budget / per_ct);
    b_tile = std::min<size_t>(fused_sum_max_b, std::min(tile, cts.size()));
  } else {
    b_tile = std::min<size_t>(
        fused_sum_max_b,
        ComputeKsL2TileBatch(cts.size(), np.GetNumQ(), num_aux,
                             static_cast<int>(active_digits.size()),
                             param_.degree_, sizeof(word), true));
  }

  for (size_t base = 0; base < cts.size(); base += b_tile) {
    const size_t chunk = std::min(b_tile, cts.size() - base);
    const size_t poly_words = static_cast<size_t>(np.GetNumQ() + num_aux) * param_.degree_;
    const bool use_modup_arena =
        !UseActiveStream() && (fused_stored || fused_seeded || use_original);
    std::vector<std::vector<Dv>> mod_up_results;
    std::vector<std::vector<DvView<word>>> mod_up_views(chunk);
    std::vector<DvConstView<word>> src_views;
    src_views.reserve(chunk);
    if (use_modup_arena) {
      const size_t need_words = chunk * active_digits.size() * poly_words;
      if (ks_modup_arena_.size() < need_words) {
        ks_modup_arena_.ResetSize(static_cast<int>(need_words));
      }
      word *arena_ptr = ks_modup_arena_.data();
      size_t slot = 0;
      for (size_t b = 0; b < chunk; ++b) {
        mod_up_views[b].reserve(beta);
        for (int d = 0; d < beta; ++d) {
          if (Min((d + 1) * num_aux, padded_num_q) <= prime_offset) {
            mod_up_views[b].emplace_back(nullptr, 0, 0);
          } else {
            mod_up_views[b].emplace_back(
                arena_ptr + slot * poly_words, static_cast<int>(poly_words),
                num_aux * param_.degree_);
            ++slot;
          }
        }
        src_views.push_back(cts[base + b]->AxConstView());
      }
    } else {
      mod_up_results.resize(chunk);
      for (size_t b = 0; b < chunk; ++b) {
        mod_up_results[b].reserve(beta);
        mod_up_views[b].reserve(beta);
        for (int d = 0; d < beta; ++d) {
          if (Min((d + 1) * num_aux, padded_num_q) <= prime_offset) {
            mod_up_results[b].emplace_back(0);
            mod_up_views[b].push_back(mod_up_results[b].back().View(0));
          } else {
            mod_up_results[b].emplace_back(static_cast<int>(poly_words));
            mod_up_views[b].push_back(
                mod_up_results[b].back().View(num_aux * param_.degree_));
          }
        }
        src_views.push_back(cts[base + b]->AxConstView());
      }
    }
    std::vector<ModUpOriginalSlices<word>> slices;
    if (use_original) {
      if (chunk == 1) {
        slices.resize(1);
        slices[0] = switcher.ModUpForHoist(mod_up_views[0], src_views[0],
                                            cudaStreamLegacy);
      } else {
        switcher.ModUpForHoistBatch(mod_up_views, src_views, slices,
                                    cudaStreamLegacy, boot_hoist_l2_bytes_);
      }
    } else {
      for (size_t b = 0; b < chunk; ++b)
        switcher.ModUp(mod_up_views[b], src_views[b]);
    }

    const bool use_accum_arena =
        !UseActiveStream() && (fused_stored || fused_seeded || use_original);
    std::vector<Ct> accum;
    std::vector<std::vector<DvView<word>>> accum_views(chunk);
    std::vector<std::vector<DvConstView<word>>> modup_const_views(chunk);
    std::vector<const word *> orig_bxs(chunk);
    std::vector<const word *> identity_axs;
    if (seed_identity) identity_axs.resize(chunk);
    if (use_accum_arena) {
      const size_t acc_words = chunk * 2u * poly_words;
      if (ks_accum_arena_.size() < acc_words) {
        ks_accum_arena_.ResetSize(static_cast<int>(acc_words));
      }
      word *acc_ptr = ks_accum_arena_.data();
      for (size_t b = 0; b < chunk; ++b) {
        accum_views[b].reserve(2);
        accum_views[b].emplace_back(
            acc_ptr + (2u * b) * poly_words, static_cast<int>(poly_words),
            num_aux * param_.degree_);
        accum_views[b].emplace_back(
            acc_ptr + (2u * b + 1u) * poly_words, static_cast<int>(poly_words),
            num_aux * param_.degree_);
        modup_const_views[b].reserve(active_digits.size());
        for (int d : active_digits)
          modup_const_views[b].push_back(DvConstView<word>(mod_up_views[b][d]));
        orig_bxs[b] = cts[base + b]->BxConstView().data();
        if (seed_identity)
          identity_axs[b] = cts[base + b]->AxConstView().data();
      }
    } else {
      accum.resize(chunk);
      for (size_t b = 0; b < chunk; ++b) {
        accum[b].RemoveRx();
        accum[b].ModifyNP(np_accum);
        accum[b].SetScale(cts[base + b]->GetScale());
        accum[b].SetNumSlots(cts[base + b]->GetNumSlots());
        accum_views[b] = accum[b].ViewVector();
        modup_const_views[b].reserve(active_digits.size());
        for (int d : active_digits)
          modup_const_views[b].push_back(DvConstView<word>(mod_up_views[b][d]));
        orig_bxs[b] = cts[base + b]->BxConstView().data();
        if (seed_identity)
          identity_axs[b] = cts[base + b]->AxConstView().data();
      }
    }

    if (fused_stored) {
      std::vector<std::vector<std::vector<DvConstView<word>>>> key_steps;
      std::vector<std::vector<int>> original_digits;
      key_steps.reserve(normalized.size());
      original_digits.reserve(normalized.size());
      for (size_t s = 0; s < normalized.size(); ++s) {
        if (normalized[s] == 0) continue;
        key_steps.push_back(BatchKeyViews(*rot_keys[s], active_digits,
                                          prime_offset, param_.degree_));
        original_digits.push_back(active_digits);
      }
      std::vector<int> nonzero_dists;
      nonzero_dists.reserve(key_steps.size());
      for (int distance : normalized)
        if (distance != 0) nonzero_dists.push_back(distance);
      elem_handler_.MultKeyFusedSumBatch(
          accum_views, np_accum, key_steps, modup_const_views,
          use_original ? &slices : nullptr, &original_digits, p_prod.data(),
          orig_bxs, identity_axs, nonzero_dists, seed_identity);
    } else if (fused_seeded) {
      std::vector<std::vector<DvConstView<word>>> key_bx_steps;
      std::vector<std::vector<const word *>> key_ax_steps;
      std::vector<std::array<uint32_t, 8>> step_seeds;
      std::vector<const uint32_t *> step_packed_metas;
      std::vector<int> nonzero_dists;
      key_bx_steps.reserve(normalized.size());
      key_ax_steps.reserve(normalized.size());
      step_seeds.reserve(normalized.size());
      step_packed_metas.reserve(normalized.size());
      nonzero_dists.reserve(normalized.size());
      bool any_hot_in_mixed = false;
      for (size_t s = 0; s < normalized.size(); ++s) {
        if (normalized[s] == 0) continue;
        const Evk &key = *rot_keys[s];
        const bool has_ax = key.HasResidentAx();
        any_hot_in_mixed = any_hot_in_mixed || has_ax;
        std::vector<DvConstView<word>> digit_bxs;
        std::vector<const word *> digit_axs;
        digit_bxs.reserve(active_digits.size());
        digit_axs.reserve(active_digits.size());
        for (int d : active_digits) {
          digit_bxs.push_back(
              EvkBxViewForConsumer(key, d, prime_offset, param_.degree_));
          digit_axs.push_back(
              has_ax ? (key.ResidentAx().at(d).data() +
                        static_cast<size_t>(prime_offset) * param_.degree_)
                     : nullptr);
        }
        key_bx_steps.push_back(std::move(digit_bxs));
        key_ax_steps.push_back(std::move(digit_axs));
        std::array<uint32_t, 8> sd{};
        if (key.IsSeeded() && key.Seed() != nullptr) {
          for (int w = 0; w < 8; ++w) sd[w] = key.Seed()[w];
        }
        step_seeds.push_back(sd);
        step_packed_metas.push_back(has_ax ? nullptr : key.BxPackedMetaPtr());
        nonzero_dists.push_back(normalized[s]);
      }
      elem_handler_.MultKeyFusedSumBatchSeeded(
          accum_views, np_accum, key_bx_steps, step_seeds, active_digits,
          modup_const_views, &slices, p_prod.data(), orig_bxs, identity_axs,
          nonzero_dists, prime_offset * param_.degree_, seed_identity,
          &step_packed_metas, any_hot_in_mixed ? &key_ax_steps : nullptr);
    } else if (use_original) {
      bool accumulated = false;
      for (size_t s = 0; s < normalized.size(); ++s) {
        if (normalized[s] == 0) continue;
        const Evk &key = *rot_keys[s];
        const auto key_views = BatchKeyViews(key, active_digits, prime_offset,
                                             param_.degree_);
        std::vector<const word *> identity_for_step;
        if (!accumulated && seed_identity) identity_for_step = identity_axs;
        const uint32_t *seed =
            (key.IsSeeded() && !key.HasResidentAx()) ? key.Seed() : nullptr;
        elem_handler_.MultKeyFusedBatch(
            accum_views, np_accum, key_views, modup_const_views, &slices,
            &active_digits, p_prod.data(), orig_bxs, {}, normalized[s], seed,
            prime_offset * param_.degree_, accumulated, identity_for_step,
            key.HasResidentAx() ? nullptr : key.BxPackedMetaPtr());
        accumulated = true;
      }
    } else {
      bool accumulated = false;
      for (size_t s = 0; s < normalized.size(); ++s) {
        if (normalized[s] == 0) continue;
        for (size_t b = 0; b < chunk; ++b) {
          const word *identity =
              !accumulated && seed_identity ? identity_axs[b] : nullptr;
          MultKeyNoModDown(
              accum[b], mod_up_results[b], *cts[base + b], *rot_keys[s],
              nullptr, p_prod.data(), cts[base + b]->BxConstView().data(),
              nullptr, normalized[s], accumulated, identity);
        }
        accumulated = true;
      }
    }

    // The key-switch kernels have consumed the ModUp buffers. Releasing them
    // before the batched ModDown keeps the high-water mark bounded for large B.
    mod_up_views.clear();
    mod_up_results.clear();
    slices.clear();

    std::vector<DvView<word>> md_views;
    std::vector<word *> md_dst;
    std::vector<const word *> md_src;
    md_views.reserve(2 * chunk);
    md_dst.reserve(2 * chunk);
    md_src.reserve(2 * chunk);
    for (size_t b = 0; b < chunk; ++b) {
      res[base + b]->RemoveRx();
      res[base + b]->ModifyNP(np);
      res[base + b]->SetScale(cts[base + b]->GetScale());
      res[base + b]->SetNumSlots(cts[base + b]->GetNumSlots());
      auto bx = res[base + b]->BxView();
      auto ax = res[base + b]->AxView();
      md_views.push_back(bx);
      md_views.push_back(ax);
      md_dst.push_back(bx.data());
      md_dst.push_back(ax.data());
      md_src.push_back(accum_views[b][0].data());
      md_src.push_back(accum_views[b][1].data());
    }
    switcher.ModDownBatch(md_views.data(), md_dst.data(), md_src.data(),
                          static_cast<int>(md_dst.size()), np_accum,
                          cudaStreamLegacy, boot_hoist_l2_bytes_);
    if (identity_count > (seed_identity ? 1u : 0u)) {
      const size_t remaining = identity_count - (seed_identity ? 1u : 0u);
      for (size_t b = 0; b < chunk; ++b)
        for (size_t i = 0; i < remaining; ++i)
          Add(*res[base + b], *res[base + b], *cts[base + b]);
    }
  }
}

template <typename word>
void Context<word>::HoistRotateSumBatch(
    std::vector<Ct *> &res, const std::vector<const Ct *> &cts,
    const EvkMap<word> &keys, const std::vector<int> &rot_dists,
    bool add_input) const {
  std::vector<const Evk *> rot_keys;
  rot_keys.reserve(rot_dists.size());
  const int slots = cts.empty() ? 0 : cts[0]->GetNumSlots();
  for (int distance : rot_dists) {
    int normalized = slots == 0 ? 0 : distance % slots;
    if (normalized < 0) normalized += slots;
    rot_keys.push_back(normalized == 0 ? nullptr
                                      : &keys.GetRotationKey(normalized));
  }
  HoistRotateSumBatch(res, cts, rot_keys, rot_dists, add_input);
}

template <typename word>
void Context<word>::MultKeyNoModDownToViews(
    std::vector<DvView<word>> &accum_views,
    const std::vector<DvConstView<word>> &a_modup_views,
    const NPInfo &a_orig_np, const Evk &key,
    const ModUpOriginalSlices<word> *original_slices, const word *p_prod,
    const word *orig_bx, const word *orig_ax, int permute_amount,
    bool accumulate, const word *identity_ax) const {
  int level = param_.NPToLevel(a_orig_np);
  int num_main = a_orig_np.num_main_;
  int num_ter = a_orig_np.num_ter_;
  int num_aux = key.GetNP().num_aux_;
  int num_q = num_main + num_ter;
  AdjustLevelForMultKey(level, num_q, num_aux);
  int prime_offset = ((level == -1) ? 0 : (param_.GetMaxNumTer() - num_ter));

  int padded_num_q = num_q + prime_offset;
  int beta = DivCeil(padded_num_q, num_aux);

  AssertTrue(key.GetBeta() >= beta &&
                 static_cast<int>(a_modup_views.size()) == beta,
             "Beta mismatch");

  NPInfo np(num_main, num_ter, num_aux);
  std::vector<std::vector<DvConstView<word>>> key_views;
  std::vector<DvConstView<word>> modup_view;

  MaybePromoteHotEvk(key);
  if (key.IsSeeded() && !key.HasResidentAx()) {
    std::vector<DvConstView<word>> seeded_bx;
    std::vector<DvConstView<word>> seeded_modup;
    std::vector<std::array<uint32_t, 8>> seeded_seeds;
    std::vector<int> seeded_digits;
    seeded_bx.reserve(beta);
    seeded_modup.reserve(beta);
    seeded_seeds.reserve(beta);
    seeded_digits.reserve(beta);
    for (int i = 0; i < beta; ++i) {
      int prime_index_end = Min((i + 1) * num_aux, padded_num_q);
      if (prime_index_end <= prime_offset) continue;
      seeded_bx.push_back(
          EvkBxViewForConsumer(key, i, prime_offset, param_.degree_));
      seeded_modup.push_back(a_modup_views.at(i));
      std::array<uint32_t, 8> seed{};
      for (int j = 0; j < 8; ++j) seed[j] = key.Seed()[j];
      seeded_seeds.push_back(seed);
      seeded_digits.push_back(i);
    }
    elem_handler_.PAccumSeeded(accum_views, np, seeded_bx, seeded_seeds,
                               seeded_digits, seeded_modup,
                               prime_offset * param_.degree_,
                               key.GetNP().GetNumTotal() * param_.degree_,
                               original_slices, p_prod, orig_bx, orig_ax,
                               permute_amount, accumulate, identity_ax,
                               key.BxPackedMetaPtr());
    return;
  }

  std::vector<Dv> seeded_ax;
  if (key.IsSeeded()) seeded_ax.reserve(beta);
  std::vector<int> active_digits;
  active_digits.reserve(beta);

  for (int i = 0; i < beta; i++) {
    int prime_index_end = Min((i + 1) * num_aux, padded_num_q);
    if (prime_index_end <= prime_offset) continue;
    if (key.IsSeeded()) {
      const bool has_ax = key.HasResidentAx();
      if (!has_ax) {
        seeded_ax.emplace_back(key.GetNP().GetNumTotal() * param_.degree_);
        elem_handler_.FillSeededAx(seeded_ax.back(), key.GetNP(), key.Seed(), i);
      }
      const int front_offset = prime_offset * param_.degree_;
      const auto ax_view =
          !has_ax
              ? seeded_ax.back().ConstView(
                    key.GetNP().num_aux_ * param_.degree_, front_offset)
              : key.ResidentAx().at(i).ConstView(
                    key.GetNP().num_aux_ * param_.degree_, front_offset);
      key_views.push_back({key.BxConstView(i, prime_offset), ax_view});
    } else {
      key_views.push_back(key.ConstViewVector(i, prime_offset));
    }
    modup_view.push_back(a_modup_views.at(i));
    active_digits.push_back(i);
  }
  if ((p_prod != nullptr || permute_amount != 0) &&
      !modup_view.empty() && modup_view.size() <= 5) {
    elem_handler_.MultKeyFusedStored(
        accum_views, np, key_views, modup_view, original_slices,
        original_slices != nullptr ? &active_digits : nullptr,
        p_prod, orig_bx, orig_ax, permute_amount, accumulate, identity_ax);
  } else {
    elem_handler_.PAccum(accum_views, np, key_views, modup_view, original_slices,
                         original_slices != nullptr ? &active_digits : nullptr);
  }
}

template <typename word>
void Context<word>::MultKeyNoModDown(Ct &accum, const std::vector<Dv> &a_modup,
                                     const Ct &a_orig, const Evk &key,
                                     const ModUpOriginalSlices<word> *original_slices,
                                     const word *p_prod,
                                     const word *orig_bx,
                                     const word *orig_ax,
                                     int permute_amount, bool accumulate,
                                     const word *identity_ax) const {
  NPInfo a_orig_np = a_orig.GetNP();
  int num_aux = key.GetNP().num_aux_;
  AssertTrue(&accum != &a_orig,
             "In-place operation is not supported for MultKeyNoModDown");
  NPInfo np(a_orig_np.num_main_, a_orig_np.num_ter_, num_aux);
  accum.RemoveRx();
  accum.ModifyNP(np);
  accum.SetScale(a_orig.GetScale());
  accum.SetNumSlots(a_orig.GetNumSlots());
  std::vector<DvView<word>> accum_views = accum.ViewVector();
  std::vector<DvConstView<word>> modup_views;
  modup_views.reserve(a_modup.size());
  for (const auto &v : a_modup) {
    modup_views.push_back(v.size() > 0 ? v.ConstView(num_aux * param_.degree_)
                                       : DvConstView<word>(nullptr, 0, 0));
  }
  MultKeyNoModDownToViews(accum_views, modup_views, a_orig_np, key,
                          original_slices, p_prod, orig_bx, orig_ax,
                          permute_amount, accumulate, identity_ax);
}

template <typename word>
void Context<word>::MultKeyNoModDown(Ct &accum, const Ct &a,
                                     const Evk &key,
                                     int permute_amount,
                                     bool add_identity) const {
  NPInfo a_np = a.GetNP();
  AssertTrue(a_np.num_aux_ == 0,
             "MultKeyNoModDown is not supported for ciphertexts with p primes");
  AssertTrue(&accum != &a,
             "In-place operation is not supported for MultKeyNoModDown");

  int num_q = a_np.GetNumQ();
  int level = param_.NPToLevel(a_np);
  int num_aux = key.GetNP().num_aux_;
  AdjustLevelForMultKey(level, num_q, num_aux);
  int prime_offset =
      ((level == -1) ? 0 : (param_.GetMaxNumTer() - a_np.num_ter_));
  int padded_num_q = num_q + prime_offset;
  int beta = DivCeil(padded_num_q, num_aux);
  const auto &mod_switcher =
      level == -1 ? GetDtSModSwitchHandler() : mod_switch_handlers_.at(level);

  int active_count = 0;
  for (int i = 0; i < beta; ++i) {
    if (Min((i + 1) * num_aux, padded_num_q) > prime_offset) ++active_count;
  }

  // Mod-up result preparation (reusing ks_modup_arena_ outside graph capture)
  const size_t poly_words =
      static_cast<size_t>(num_q + num_aux) * param_.degree_;
  const bool use_modup_arena = !UseActiveStream();
  std::vector<Dv> mod_up_result;
  std::vector<DvView<word>> mod_up_result_view;
  std::vector<DvConstView<word>> mod_up_const_views;
  mod_up_result_view.reserve(beta);
  mod_up_const_views.reserve(beta);
  if (use_modup_arena) {
    const size_t need_words = static_cast<size_t>(active_count) * poly_words;
    if (ks_modup_arena_.size() < need_words)
      ks_modup_arena_.ResetSize(static_cast<int>(need_words));
    word *arena_ptr = ks_modup_arena_.data();
    size_t slot = 0;
    for (int i = 0; i < beta; ++i) {
      if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
        mod_up_result_view.emplace_back(nullptr, 0, 0);
        mod_up_const_views.emplace_back(nullptr, 0, 0);
      } else {
        mod_up_result_view.emplace_back(arena_ptr + slot * poly_words,
                                        static_cast<int>(poly_words),
                                        num_aux * param_.degree_);
        mod_up_const_views.emplace_back(arena_ptr + slot * poly_words,
                                        static_cast<int>(poly_words),
                                        num_aux * param_.degree_);
        ++slot;
      }
    }
  } else {
    mod_up_result.reserve(beta);
    for (int i = 0; i < beta; i++) {
      int prime_index_end = Min((i + 1) * num_aux, padded_num_q);
      if (prime_index_end <= prime_offset) {
        mod_up_result.emplace_back(0);
        mod_up_result_view.push_back(mod_up_result[i].View(0));
        mod_up_const_views.emplace_back(nullptr, 0, 0);
      } else {
        mod_up_result.emplace_back(static_cast<int>(poly_words));
        mod_up_result_view.push_back(
            mod_up_result[i].View(num_aux * param_.degree_));
        mod_up_const_views.push_back(
            mod_up_result[i].ConstView(num_aux * param_.degree_));
      }
    }
  }

  DvConstView<word> p_prod =
      (level == -1) ? p_prod_dts_.ConstView(0) : GetPProd(a_np);

  ModUpOriginalSlices<word> original_slices;
  const bool use_original = CanUseHoistOriginalSlices<word>(
      level, beta, prime_offset, num_aux, param_.degree_, key.IsSeeded());

  const bool can_fuse = (active_count > 0 && active_count <= 5);
  NPInfo np(a_np.num_main_, a_np.num_ter_, num_aux);
  accum.RemoveRx();
  accum.ModifyNP(np);
  accum.SetScale(a.GetScale());
  accum.SetNumSlots(a.GetNumSlots());
  std::vector<DvView<word>> accum_views = accum.ViewVector();

  // relinearization or simple mult-key
  if (a.HasRx()) {
    const ModUpOriginalSlices<word> *os_ptr = nullptr;
    if (use_original) {
      original_slices = mod_switcher.ModUpForHoist(
          mod_up_result_view, a.RxConstView(), cudaStreamLegacy);
      os_ptr = &original_slices;
    } else {
      mod_switcher.ModUp(mod_up_result_view, a.RxConstView());
    }
    if (can_fuse) {
      MultKeyNoModDownToViews(accum_views, mod_up_const_views, a_np, key, os_ptr,
                              p_prod.data(), a.BxConstView().data(),
                              a.AxConstView().data(), permute_amount);
    } else {
      MultKeyNoModDownToViews(accum_views, mod_up_const_views, a_np, key, os_ptr);
      DvView<word> accum_bx_view(accum.bx_.data(), num_q * param_.degree_, 0);
      DvView<word> accum_ax_view(accum.ax_.data(), num_q * param_.degree_, 0);
      std::vector<DvView<word>> caccum_res{accum_bx_view, accum_ax_view};
      std::vector<std::vector<DvConstView<word>>> src_const_views;
      src_const_views.push_back(a.ConstViewVector(0, true));
      src_const_views.push_back(accum.ConstViewVector());
      elem_handler_.CAccum(caccum_res, a_np, src_const_views, {p_prod});
      AssertTrue(permute_amount == 0, "MultKeyNoModDown fallback does not permute");
    }
  } else {
    const ModUpOriginalSlices<word> *os_ptr = nullptr;
    if (use_original) {
      original_slices = mod_switcher.ModUpForHoist(
          mod_up_result_view, a.AxConstView(), cudaStreamLegacy);
      os_ptr = &original_slices;
    } else {
      mod_switcher.ModUp(mod_up_result_view, a.AxConstView());
    }
    if (can_fuse) {
      const word *id_ax =
          (add_identity && permute_amount != 0) ? a.AxConstView().data() : nullptr;
      MultKeyNoModDownToViews(accum_views, mod_up_const_views, a_np, key, os_ptr,
                              p_prod.data(), a.BxConstView().data(), nullptr,
                              permute_amount, false, id_ax);
    } else {
      MultKeyNoModDownToViews(accum_views, mod_up_const_views, a_np, key, os_ptr);
      DvView<word> accum_bx_view(accum.bx_.data(), num_q * param_.degree_, 0);
      std::vector<DvView<word>> caccum_res{accum_bx_view};
      std::vector<std::vector<DvConstView<word>>> src_const_views;
      src_const_views.push_back(std::vector<DvConstView<word>>{a.BxConstView()});
      src_const_views.push_back(
          std::vector<DvConstView<word>>{accum.BxConstView()});
      elem_handler_.CAccum(caccum_res, a_np, src_const_views, {p_prod});
      AssertTrue(permute_amount == 0, "MultKeyNoModDown fallback does not permute");
    }
  }
}

template <typename word>
void Context<word>::MultKeyNoModDownBatchToViews(
    std::vector<std::vector<DvView<word>>> &accum_views,
    std::vector<Ct> &fallback_accum, const std::vector<const Ct *> &cts,
    const Evk &key, int permute_amount, bool add_identity) const {
  const size_t B = cts.size();
  accum_views.clear();
  fallback_accum.clear();
  if (B == 0) return;

  NPInfo a_np = cts[0]->GetNP();
  const int num_q = a_np.GetNumQ();
  int level = param_.NPToLevel(a_np);
  const int num_aux = key.GetNP().num_aux_;
  AdjustLevelForMultKey(level, num_q, num_aux);
  const int prime_offset =
      ((level == -1) ? 0 : (param_.GetMaxNumTer() - a_np.num_ter_));
  const int padded_num_q = num_q + prime_offset;
  const int beta = DivCeil(padded_num_q, num_aux);
  std::vector<int> active_digits;
  for (int i = 0; i < beta; ++i) {
    if (Min((i + 1) * num_aux, padded_num_q) > prime_offset)
      active_digits.push_back(i);
  }
  const bool can_fuse = (!active_digits.empty() && active_digits.size() <= 5);
  const bool use_original =
      CanUseHoistOriginalSlices<word>(level, beta, prime_offset, num_aux,
                                      param_.degree_, key.IsSeeded());

  if (B < 2 || !BatchKeySwitchEnabled() || a_np.num_aux_ != 0 ||
      !can_fuse || !use_original ||
      (add_identity && (cts[0]->HasRx() || permute_amount == 0))) {
    MultKeyNoModDownBatch(fallback_accum, cts, key, permute_amount, add_identity);
    accum_views.resize(B);
    for (size_t b = 0; b < B; ++b) accum_views[b] = fallback_accum[b].ViewVector();
    return;
  }

  const auto &mod_switcher =
      level == -1 ? GetDtSModSwitchHandler() : mod_switch_handlers_.at(level);
  const DvConstView<word> p_prod =
      (level == -1) ? p_prod_dts_.ConstView(0) : GetPProd(a_np);
  const NPInfo np_accum(a_np.num_main_, a_np.num_ter_, num_aux);
  const bool has_rx = cts[0]->HasRx();

  const size_t poly_words =
      static_cast<size_t>(num_q + num_aux) * param_.degree_;
  const bool use_arenas = !UseActiveStream();
  std::vector<std::vector<Dv>> mod_up_results;
  std::vector<std::vector<DvView<word>>> mod_up_views(B);
  std::vector<DvConstView<word>> src_views;
  src_views.reserve(B);
  if (use_arenas) {
    const size_t need_words = B * active_digits.size() * poly_words;
    if (ks_modup_arena_.size() < need_words) {
      ks_modup_arena_.ResetSize(static_cast<int>(need_words));
    }
    word *arena_ptr = ks_modup_arena_.data();
    size_t slot = 0;
    for (size_t b = 0; b < B; ++b) {
      mod_up_views[b].reserve(beta);
      for (int i = 0; i < beta; ++i) {
        if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
          mod_up_views[b].emplace_back(nullptr, 0, 0);
        } else {
          mod_up_views[b].emplace_back(
              arena_ptr + slot * poly_words, static_cast<int>(poly_words),
              num_aux * param_.degree_);
          ++slot;
        }
      }
      src_views.push_back(has_rx ? cts[b]->RxConstView() : cts[b]->AxConstView());
    }
  } else {
    mod_up_results.resize(B);
    for (size_t b = 0; b < B; ++b) {
      mod_up_results[b].reserve(beta);
      mod_up_views[b].reserve(beta);
      for (int i = 0; i < beta; ++i) {
        if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
          mod_up_results[b].emplace_back(0);
          mod_up_views[b].push_back(mod_up_results[b][i].View(0));
        } else {
          mod_up_results[b].emplace_back(static_cast<int>(poly_words));
          mod_up_views[b].push_back(
              mod_up_results[b][i].View(num_aux * param_.degree_));
        }
      }
      src_views.push_back(has_rx ? cts[b]->RxConstView() : cts[b]->AxConstView());
    }
  }

  std::vector<ModUpOriginalSlices<word>> slices;
  mod_switcher.ModUpForHoistBatch(mod_up_views, src_views, slices,
                                  cudaStreamLegacy, boot_hoist_l2_bytes_);

  MaybePromoteHotEvk(key);
  const auto key_views =
      BatchKeyViews(key, active_digits, prime_offset, param_.degree_);

  std::vector<std::vector<DvConstView<word>>> modup_const_views(B);
  accum_views.resize(B);
  std::vector<const word *> orig_bxs(B);
  std::vector<const word *> orig_axs;
  std::vector<const word *> identity_axs;
  if (has_rx) orig_axs.resize(B);
  if (add_identity) identity_axs.resize(B);

  if (use_arenas) {
    const size_t acc_words = B * 2u * poly_words;
    if (ks_accum_arena_.size() < acc_words) {
      ks_accum_arena_.ResetSize(static_cast<int>(acc_words));
    }
    word *acc_ptr = ks_accum_arena_.data();
    for (size_t b = 0; b < B; ++b) {
      accum_views[b].reserve(2);
      accum_views[b].emplace_back(acc_ptr + (2u * b) * poly_words,
                                  static_cast<int>(poly_words),
                                  num_aux * param_.degree_);
      accum_views[b].emplace_back(acc_ptr + (2u * b + 1u) * poly_words,
                                  static_cast<int>(poly_words),
                                  num_aux * param_.degree_);
    }
  } else {
    fallback_accum.reserve(B);
    for (size_t b = 0; b < B; ++b) {
      fallback_accum.emplace_back();
      fallback_accum.back().RemoveRx();
      fallback_accum.back().ModifyNP(np_accum);
      fallback_accum.back().SetScale(cts[b]->GetScale());
      fallback_accum.back().SetNumSlots(cts[b]->GetNumSlots());
      accum_views[b] = fallback_accum.back().ViewVector();
    }
  }

  for (size_t b = 0; b < B; ++b) {
    modup_const_views[b].reserve(active_digits.size());
    for (int d : active_digits) {
      modup_const_views[b].push_back(DvConstView<word>(mod_up_views[b][d]));
    }
    orig_bxs[b] = cts[b]->BxConstView().data();
    if (has_rx) orig_axs[b] = cts[b]->AxConstView().data();
    if (add_identity) identity_axs[b] = cts[b]->AxConstView().data();
  }

  elem_handler_.MultKeyFusedBatch(
      accum_views, np_accum, key_views, modup_const_views, &slices,
      &active_digits, p_prod.data(), orig_bxs, orig_axs, permute_amount,
      key.HasResidentAx() ? nullptr : key.Seed(), prime_offset * param_.degree_,
      false, identity_axs, key.HasResidentAx() ? nullptr : key.BxPackedMetaPtr());
}

template <typename word>
void Context<word>::RelinearizeRescaleBatchViews(
    std::vector<Ct *> &res,
    const std::vector<std::vector<DvView<word>>> &tensor_views,
    const NPInfo &r_np, const std::vector<double> &scales,
    const std::vector<int> &num_slots, const Evk &key) const {
  const size_t B = res.size();
  const int num_q = r_np.GetNumQ();
  int level = param_.NPToLevel(r_np);
  const int num_aux = key.GetNP().num_aux_;
  AdjustLevelForMultKey(level, num_q, num_aux);
  const int prime_offset =
      ((level == -1) ? 0 : (param_.GetMaxNumTer() - r_np.num_ter_));
  const int padded_num_q = num_q + prime_offset;
  const int beta = DivCeil(padded_num_q, num_aux);
  std::vector<int> active_digits;
  for (int i = 0; i < beta; ++i) {
    if (Min((i + 1) * num_aux, padded_num_q) > prime_offset)
      active_digits.push_back(i);
  }
  const auto &mod_switcher =
      level == -1 ? GetDtSModSwitchHandler() : mod_switch_handlers_.at(level);
  NPInfo np_mut = r_np;
  const DvConstView<word> p_prod =
      (level == -1) ? p_prod_dts_.ConstView(0) : GetPProd(np_mut);
  const NPInfo np_accum(r_np.num_main_, r_np.num_ter_, num_aux);
  const size_t poly_words =
      static_cast<size_t>(num_q + num_aux) * param_.degree_;

  const size_t need_modup = B * active_digits.size() * poly_words;
  if (ks_modup_arena_.size() < need_modup)
    ks_modup_arena_.ResetSize(static_cast<int>(need_modup));
  word *modup_ptr = ks_modup_arena_.data();

  std::vector<std::vector<DvView<word>>> mod_up_views(B);
  std::vector<DvConstView<word>> src_views;
  src_views.reserve(B);
  size_t slot = 0;
  for (size_t b = 0; b < B; ++b) {
    mod_up_views[b].reserve(beta);
    for (int i = 0; i < beta; ++i) {
      if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
        mod_up_views[b].emplace_back(nullptr, 0, 0);
      } else {
        mod_up_views[b].emplace_back(modup_ptr + slot * poly_words,
                                     static_cast<int>(poly_words),
                                     num_aux * param_.degree_);
        ++slot;
      }
    }
    src_views.push_back(DvConstView<word>(tensor_views[b][2]));
  }

  std::vector<ModUpOriginalSlices<word>> slices;
  mod_switcher.ModUpForHoistBatch(mod_up_views, src_views, slices,
                                  cudaStreamLegacy, boot_hoist_l2_bytes_);

  MaybePromoteHotEvk(key);
  const auto key_views =
      BatchKeyViews(key, active_digits, prime_offset, param_.degree_);

  const size_t acc_words = B * 2u * poly_words;
  if (ks_accum_arena_.size() < acc_words)
    ks_accum_arena_.ResetSize(static_cast<int>(acc_words));
  word *acc_ptr = ks_accum_arena_.data();

  std::vector<std::vector<DvView<word>>> accum_views(B);
  std::vector<std::vector<DvConstView<word>>> modup_const_views(B);
  std::vector<const word *> orig_bxs(B), orig_axs(B);
  const std::vector<const word *> empty_id;
  for (size_t b = 0; b < B; ++b) {
    accum_views[b].reserve(2);
    accum_views[b].emplace_back(acc_ptr + (2u * b) * poly_words,
                                static_cast<int>(poly_words),
                                num_aux * param_.degree_);
    accum_views[b].emplace_back(acc_ptr + (2u * b + 1u) * poly_words,
                                static_cast<int>(poly_words),
                                num_aux * param_.degree_);
    modup_const_views[b].reserve(active_digits.size());
    for (int d : active_digits)
      modup_const_views[b].push_back(DvConstView<word>(mod_up_views[b][d]));
    orig_bxs[b] = tensor_views[b][0].data();
    orig_axs[b] = tensor_views[b][1].data();
  }

  elem_handler_.MultKeyFusedBatch(
      accum_views, np_accum, key_views, modup_const_views, &slices,
      &active_digits, p_prod.data(), orig_bxs, orig_axs, 0,
      key.HasResidentAx() ? nullptr : key.Seed(), prime_offset * param_.degree_,
      false, empty_id, key.HasResidentAx() ? nullptr : key.BxPackedMetaPtr());

  const int orig_level = param_.NPToLevel(r_np);
  const NPInfo dst_np = param_.LevelToNP(orig_level - 1);
  const auto &switcher = mod_switch_handlers_.at(orig_level);
  const double rescale_prod = param_.GetRescalePrimeProd(orig_level);
  std::vector<DvView<word>> views;
  std::vector<word *> dst;
  std::vector<const word *> src;
  views.reserve(2 * B);
  dst.reserve(2 * B);
  src.reserve(2 * B);
  for (size_t b = 0; b < B; ++b) {
    res[b]->RemoveRx();
    res[b]->ModifyNP(dst_np);
    res[b]->SetScale(scales[b] / rescale_prod);
    res[b]->SetNumSlots(num_slots[b]);
    auto bx = res[b]->BxView();
    auto ax = res[b]->AxView();
    views.push_back(bx);
    views.push_back(ax);
    dst.push_back(bx.data());
    dst.push_back(ax.data());
    src.push_back(accum_views[b][0].data());
    src.push_back(accum_views[b][1].data());
  }
  switcher.ModDownAndRescaleBatch(views.data(), dst.data(), src.data(),
                                  nullptr, nullptr,
                                  static_cast<int>(dst.size()), np_accum,
                                  cudaStreamLegacy, boot_hoist_l2_bytes_);
}

template <typename word>
void Context<word>::MultKeyNoModDownBatch(
    std::vector<Ct> &accum, const std::vector<const Ct *> &cts,
    const Evk &key, int permute_amount, bool add_identity) const {
  const size_t B = cts.size();
  accum.clear();
  accum.reserve(B);
  if (B == 0) return;

  NPInfo a_np = cts[0]->GetNP();
  const int num_q = a_np.GetNumQ();
  int level = param_.NPToLevel(a_np);
  const int num_aux = key.GetNP().num_aux_;
  AdjustLevelForMultKey(level, num_q, num_aux);
  const int prime_offset =
      ((level == -1) ? 0 : (param_.GetMaxNumTer() - a_np.num_ter_));
  const int padded_num_q = num_q + prime_offset;
  const int beta = DivCeil(padded_num_q, num_aux);
  std::vector<int> active_digits;
  for (int i = 0; i < beta; ++i) {
    if (Min((i + 1) * num_aux, padded_num_q) > prime_offset)
      active_digits.push_back(i);
  }
  const bool can_fuse = (!active_digits.empty() && active_digits.size() <= 5);
  const bool use_original =
      CanUseHoistOriginalSlices<word>(level, beta, prime_offset, num_aux,
                                      param_.degree_, key.IsSeeded());

  if (B < 2 || !BatchKeySwitchEnabled() || a_np.num_aux_ != 0 ||
      !can_fuse || !use_original || (add_identity && (cts[0]->HasRx() || permute_amount == 0))) {
    for (const Ct *ct : cts) {
      accum.emplace_back();
      MultKeyNoModDown(accum.back(), *ct, key, permute_amount, add_identity);
    }
    return;
  }

  const auto &mod_switcher =
      level == -1 ? GetDtSModSwitchHandler() : mod_switch_handlers_.at(level);
  const DvConstView<word> p_prod =
      (level == -1) ? p_prod_dts_.ConstView(0) : GetPProd(a_np);
  const NPInfo np_accum(a_np.num_main_, a_np.num_ter_, num_aux);
  const bool has_rx = cts[0]->HasRx();

  // Allocate ModUp outputs (reusing persistent ks_modup_arena_ outside capture)
  // and dispatch one batched ModUp across all B inputs.
  const size_t poly_words = static_cast<size_t>(num_q + num_aux) * param_.degree_;
  const bool use_modup_arena = !UseActiveStream();
  std::vector<std::vector<Dv>> mod_up_results;
  std::vector<std::vector<DvView<word>>> mod_up_views(B);
  std::vector<DvConstView<word>> src_views;
  src_views.reserve(B);
  if (use_modup_arena) {
    const size_t need_words = B * active_digits.size() * poly_words;
    if (ks_modup_arena_.size() < need_words) {
      ks_modup_arena_.ResetSize(static_cast<int>(need_words));
    }
    word *arena_ptr = ks_modup_arena_.data();
    size_t slot = 0;
    for (size_t b = 0; b < B; ++b) {
      mod_up_views[b].reserve(beta);
      for (int i = 0; i < beta; ++i) {
        if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
          mod_up_views[b].emplace_back(nullptr, 0, 0);
        } else {
          mod_up_views[b].emplace_back(
              arena_ptr + slot * poly_words, static_cast<int>(poly_words),
              num_aux * param_.degree_);
          ++slot;
        }
      }
      src_views.push_back(has_rx ? cts[b]->RxConstView() : cts[b]->AxConstView());
    }
  } else {
    mod_up_results.resize(B);
    for (size_t b = 0; b < B; ++b) {
      mod_up_results[b].reserve(beta);
      mod_up_views[b].reserve(beta);
      for (int i = 0; i < beta; ++i) {
        if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
          mod_up_results[b].emplace_back(0);
          mod_up_views[b].push_back(mod_up_results[b][i].View(0));
        } else {
          mod_up_results[b].emplace_back(static_cast<int>(poly_words));
          mod_up_views[b].push_back(
              mod_up_results[b][i].View(num_aux * param_.degree_));
        }
      }
      src_views.push_back(has_rx ? cts[b]->RxConstView() : cts[b]->AxConstView());
    }
  }

  std::vector<ModUpOriginalSlices<word>> slices;
  mod_switcher.ModUpForHoistBatch(mod_up_views, src_views, slices,
                                  cudaStreamLegacy, boot_hoist_l2_bytes_);

  MaybePromoteHotEvk(key);
  const auto key_views = BatchKeyViews(key, active_digits, prime_offset, param_.degree_);

  std::vector<std::vector<DvConstView<word>>> modup_const_views(B);
  std::vector<std::vector<DvView<word>>> accum_views(B);
  std::vector<const word *> orig_bxs(B);
  std::vector<const word *> orig_axs;
  std::vector<const word *> identity_axs;
  if (has_rx) orig_axs.resize(B);
  if (add_identity) identity_axs.resize(B);

  for (size_t b = 0; b < B; ++b) {
    accum.emplace_back();
    accum.back().RemoveRx();
    accum.back().ModifyNP(np_accum);
    accum.back().SetScale(cts[b]->GetScale());
    accum.back().SetNumSlots(cts[b]->GetNumSlots());
    accum_views[b] = accum.back().ViewVector();
    modup_const_views[b].reserve(active_digits.size());
    for (int d : active_digits) {
      modup_const_views[b].push_back(DvConstView<word>(mod_up_views[b][d]));
    }
    orig_bxs[b] = cts[b]->BxConstView().data();
    if (has_rx) orig_axs[b] = cts[b]->AxConstView().data();
    if (add_identity) identity_axs[b] = cts[b]->AxConstView().data();
  }

  elem_handler_.MultKeyFusedBatch(
      accum_views, np_accum, key_views, modup_const_views, &slices,
      &active_digits, p_prod.data(), orig_bxs, orig_axs, permute_amount,
      key.HasResidentAx() ? nullptr : key.Seed(), prime_offset * param_.degree_,
      false, identity_axs, key.HasResidentAx() ? nullptr : key.BxPackedMetaPtr());
}

template <typename word>
bool Context<word>::MaybePromoteHotEvk(const Evk &key, bool priority,
                                      int boot_digits,
                                      int boot_q_limbs) const {
  if (boot_only_cache_ && !boot_digits) return key.HasResidentAx();
  if (key.HasResidentAx()) return true;
  if constexpr (!std::is_same_v<word, uint32_t>) {
    (void)priority;
    (void)boot_q_limbs;
    return false;
  } else {
    if (!key.IsSeeded() || key.Seed() == nullptr || key.IsBxPacked()) {
      return false;
    }
    const bool use_boot_ax = (boot_digits > 0);
    const int beta =
        use_boot_ax ? std::min(boot_digits, key.GetBeta()) : key.GetBeta();
    const NPInfo knp = key.GetNP();
    const int total_limbs = knp.GetNumTotal();
    if (beta <= 0 || total_limbs <= 0) return false;
    // An N-digit hoist can access at most N * alpha Q limbs (or an exact
    // caller-supplied Q prefix boot_q_limbs), plus all P limbs with their
    // original counters.
    const int cached_q =
        use_boot_ax
            ? (boot_q_limbs > 0 ? std::min(knp.GetNumQ(), boot_q_limbs)
                                : std::min(knp.GetNumQ(), beta * knp.num_aux_))
            : knp.GetNumQ();
    const size_t poly_elems =
        static_cast<size_t>(cached_q + knp.num_aux_) * param_.degree_;
    if (!key.boot_ax_.empty()) {
      if (!use_boot_ax) return false;
      if (key.HasHoistAx(beta, poly_elems)) return true;
      // Upgrade an existing smaller boot_ax_ only when outside stream capture.
      if (UseActiveStream()) return false;
      const int up_beta =
          std::max(beta, static_cast<int>(key.boot_ax_.size()));
      const size_t up_elems =
          std::max(poly_elems, key.boot_ax_.front().size());
      const int up_q = static_cast<int>(up_elems / param_.degree_) - knp.num_aux_;
      const size_t new_bytes =
          static_cast<size_t>(up_beta) * up_elems * sizeof(word);
      const size_t old_bytes = key.hot_bytes_;
      const size_t delta_bytes =
          new_bytes > old_bytes ? (new_bytes - old_bytes) : 0u;
      const size_t budget = boot_cache_bytes_;
      if (budget == 0) return false;
      size_t free_bytes = 0, total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (free_bytes < new_bytes + HotEvkMinFreeHeadroomBytes()) return false;
      if (delta_bytes > 0 && !HotEvkTryReserveBytes(delta_bytes, budget))
        return false;
      try {
        std::vector<DeviceVector<word>> tmp;
        tmp.reserve(static_cast<size_t>(up_beta));
        for (int d = 0; d < up_beta; ++d) {
          tmp.emplace_back(static_cast<int>(up_elems));
          elem_handler_.FillSeededAx(tmp.back(), knp, key.Seed(), d, up_q);
        }
        key.boot_ax_ = std::move(tmp);
        key.hot_bytes_ = new_bytes;
        return true;
      } catch (...) {
        if (delta_bytes > 0) HotEvkReleaseBytes(delta_bytes);
        return false;
      }
    }
    if (UseActiveStream()) return false;
    const size_t budget =
        (boot_digits != 0) ? boot_cache_bytes_ : HotEvkBudgetBytes();
    if (budget == 0) return false;
    const uint32_t hits = ++key.hot_hits_;
    const uint32_t thresh = priority ? 1u : HotEvkPromoteHitThreshold();
    if (hits < thresh) return false;
    const size_t need_bytes =
        static_cast<size_t>(beta) * poly_elems * sizeof(word);
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    const size_t min_free = HotEvkMinFreeHeadroomBytes();
    if (free_bytes < need_bytes + min_free) return false;
    if (!HotEvkTryReserveBytes(need_bytes, budget)) return false;
    try {
      std::vector<DeviceVector<word>> tmp;
      tmp.reserve(static_cast<size_t>(beta));
      for (int d = 0; d < beta; ++d) {
        tmp.emplace_back(static_cast<int>(poly_elems));
        elem_handler_.FillSeededAx(tmp.back(), knp, key.Seed(), d, cached_q);
      }
      (use_boot_ax ? key.boot_ax_ : key.hot_ax_) = std::move(tmp);
      key.hot_bytes_ = need_bytes;
      return true;
    } catch (...) {
      HotEvkReleaseBytes(need_bytes);
      return false;
    }
  }
}

template <typename word>
void Context<word>::RelinearizeRescale(Ct &res, const Ct &a,
                                       const Evk &key) const {
  AssertTrue(a.HasRx(), "RelinearizeRescale requires aux");

  NPInfo np = a.GetNP();
  int level = param_.NPToLevel(np);
  int num_aux = key.GetNP().num_aux_;
  int num_q = np.GetNumQ();
  int ks_level = level;
  AdjustLevelForMultKey(ks_level, num_q, num_aux);
  const int prime_offset =
      ((ks_level == -1) ? 0 : (param_.GetMaxNumTer() - np.num_ter_));
  const int padded_num_q = num_q + prime_offset;
  const int beta = DivCeil(padded_num_q, num_aux);
  int active_count = 0;
  for (int i = 0; i < beta; ++i) {
    if (Min((i + 1) * num_aux, padded_num_q) > prime_offset) ++active_count;
  }
  const NPInfo np_accum(np.num_main_, np.num_ter_, num_aux);
  const bool use_arena =
      !UseActiveStream() && np.num_aux_ == 0 && active_count > 0 && active_count <= 5;

  Ct accum;
  const word *source_ptrs[2] = {nullptr, nullptr};
  if (use_arena) {
    const auto &mod_switcher =
        ks_level == -1 ? GetDtSModSwitchHandler()
                       : mod_switch_handlers_.at(ks_level);
    const size_t poly_words =
        static_cast<size_t>(num_q + num_aux) * param_.degree_;
    const size_t modup_words = static_cast<size_t>(active_count) * poly_words;
    if (ks_modup_arena_.size() < modup_words)
      ks_modup_arena_.ResetSize(static_cast<int>(modup_words));
    if (ks_accum_arena_.size() < 2u * poly_words)
      ks_accum_arena_.ResetSize(static_cast<int>(2u * poly_words));
    word *modup_ptr = ks_modup_arena_.data();
    word *acc_ptr = ks_accum_arena_.data();

    std::vector<DvView<word>> mod_up_views;
    std::vector<DvConstView<word>> mod_up_const_views;
    mod_up_views.reserve(beta);
    mod_up_const_views.reserve(beta);
    size_t slot = 0;
    for (int i = 0; i < beta; ++i) {
      if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
        mod_up_views.emplace_back(nullptr, 0, 0);
        mod_up_const_views.emplace_back(nullptr, 0, 0);
      } else {
        mod_up_views.emplace_back(modup_ptr + slot * poly_words,
                                  static_cast<int>(poly_words),
                                  num_aux * param_.degree_);
        mod_up_const_views.emplace_back(modup_ptr + slot * poly_words,
                                        static_cast<int>(poly_words),
                                        num_aux * param_.degree_);
        ++slot;
      }
    }
    DvConstView<word> p_prod =
        (ks_level == -1) ? p_prod_dts_.ConstView(0) : GetPProd(np);
    ModUpOriginalSlices<word> original_slices;
    const bool use_original = CanUseHoistOriginalSlices<word>(
        ks_level, beta, prime_offset, num_aux, param_.degree_, key.IsSeeded());
    const ModUpOriginalSlices<word> *os_ptr = nullptr;
    if (use_original) {
      original_slices = mod_switcher.ModUpForHoist(
          mod_up_views, a.RxConstView(), cudaStreamLegacy);
      os_ptr = &original_slices;
    } else {
      mod_switcher.ModUp(mod_up_views, a.RxConstView());
    }
    std::vector<DvView<word>> accum_views;
    accum_views.reserve(2);
    accum_views.emplace_back(acc_ptr, static_cast<int>(poly_words),
                             num_aux * param_.degree_);
    accum_views.emplace_back(acc_ptr + poly_words, static_cast<int>(poly_words),
                             num_aux * param_.degree_);
    MultKeyNoModDownToViews(accum_views, mod_up_const_views, np, key, os_ptr,
                            p_prod.data(), a.BxConstView().data(),
                            a.AxConstView().data(), 0);
    source_ptrs[0] = acc_ptr;
    source_ptrs[1] = acc_ptr + poly_words;
  } else {
    MultKeyNoModDown(accum, a, key);
    source_ptrs[0] = accum.BxConstView().data();
    source_ptrs[1] = accum.AxConstView().data();
  }

  // Prepare result
  res.RemoveRx();
  res.ModifyNP(param_.LevelToNP(level - 1));

  res.SetScale(a.GetScale() / param_.GetRescalePrimeProd(level));
  res.SetNumSlots(a.GetNumSlots());

  auto res_bx_view = res.BxView();
  auto res_ax_view = res.AxView();
  const DvView<word> result_views[2] = {res_bx_view, res_ax_view};
  word *result_ptrs[2] = {res_bx_view.data(), res_ax_view.data()};
  const auto &switcher = mod_switch_handlers_.at(level);
  switcher.ModDownAndRescaleBatch(result_views, result_ptrs, source_ptrs,
                                  nullptr, nullptr, 2,
                                  use_arena ? np_accum : accum.GetNP());
}

template <typename word>
void Context<word>::RelinearizeRescaleBatch(
    std::vector<Ct *> &res, const std::vector<const Ct *> &cts,
    const Evk &key) const {
  AssertTrue(res.size() == cts.size(),
             "RelinearizeRescaleBatch: result/input size mismatch");
  if (cts.empty()) return;
  for (size_t i = 0; i < cts.size(); ++i) {
    AssertTrue(res[i] != nullptr && cts[i] != nullptr,
               "RelinearizeRescaleBatch: null ciphertext");
  }
  if (cts.size() == 1) {
    RelinearizeRescale(*res[0], *cts[0], key);
    return;
  }
  for (size_t i = 1; i < cts.size(); ++i) {
    if (!BatchCompatible(*cts[0], *cts[i]) || !cts[i]->HasRx()) {
      for (size_t j = 0; j < cts.size(); ++j)
        RelinearizeRescale(*res[j], *cts[j], key);
      return;
    }
  }
  const NPInfo r_np = cts[0]->GetNP();
  {
    const int num_q = r_np.GetNumQ();
    int lvl = param_.NPToLevel(r_np);
    const int num_aux = key.GetNP().num_aux_;
    AdjustLevelForMultKey(lvl, num_q, num_aux);
    const int po = (lvl == -1) ? 0 : (param_.GetMaxNumTer() - r_np.num_ter_);
    const int padded = num_q + po;
    const int beta = DivCeil(padded, num_aux);
    int active = 0;
    for (int i = 0; i < beta; ++i)
      if (Min((i + 1) * num_aux, padded) > po) ++active;
    const size_t tile = ComputeKsL2TileBatch(cts.size(), num_q, num_aux, active,
                                             param_.degree_, sizeof(word), true);
    if (tile < cts.size()) {
      for (size_t off = 0; off < cts.size(); off += tile) {
        const size_t n = std::min(tile, cts.size() - off);
        std::vector<Ct *> sub_res(res.begin() + off, res.begin() + off + n);
        std::vector<const Ct *> sub_cts(cts.begin() + off, cts.begin() + off + n);
        RelinearizeRescaleBatch(sub_res, sub_cts, key);
      }
      return;
    }
  }
  std::vector<std::vector<DvView<word>>> accum_views;
  std::vector<Ct> fallback_accum;
  MultKeyNoModDownBatchToViews(accum_views, fallback_accum, cts, key);
  const int level = param_.NPToLevel(r_np);
  const NPInfo dst_np = param_.LevelToNP(level - 1);
  const NPInfo np_accum(r_np.num_main_, r_np.num_ter_, key.GetNP().num_aux_);
  const auto &switcher = mod_switch_handlers_.at(level);
  std::vector<DvView<word>> views;
  std::vector<word *> dst;
  std::vector<const word *> src;
  views.reserve(2 * cts.size());
  dst.reserve(2 * cts.size());
  src.reserve(2 * cts.size());
  for (size_t i = 0; i < cts.size(); ++i) {
    res[i]->RemoveRx();
    res[i]->ModifyNP(dst_np);
    res[i]->SetScale(cts[i]->GetScale() /
                     param_.GetRescalePrimeProd(level));
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    auto bx = res[i]->BxView();
    auto ax = res[i]->AxView();
    views.push_back(bx);
    views.push_back(ax);
    dst.push_back(bx.data());
    dst.push_back(ax.data());
    src.push_back(accum_views[i][0].data());
    src.push_back(accum_views[i][1].data());
  }
  switcher.ModDownAndRescaleBatch(
      views.data(), dst.data(), src.data(), nullptr, nullptr,
      static_cast<int>(dst.size()), np_accum, cudaStreamLegacy,
      boot_hoist_l2_bytes_);
}

template <typename word>
void Context<word>::Rescale(Ct &res, const Ct &a) const {
  if (&res == &a) {
    Warn("Rescale is not adequate for in-place operations");
    Ct temp;
    Rescale(temp, a);
    res = std::move(temp);
    return;
  }
  AssertTrue(a.GetNP().num_aux_ == 0,
             "Rescale is not supported for ciphertexts "
             "with p primes");

  int level = param_.NPToLevel(a.GetNP());
  AssertTrue(level > 0, "Not enough q primes to rescale");

  if (a.HasRx()) {
    res.ModifyNP(param_.LevelToNP(level - 1));
    res.PrepareRx();
  } else {
    res.RemoveRx();
    res.ModifyNP(param_.LevelToNP(level - 1));
  }
  res.SetNumSlots(a.GetNumSlots());
  res.SetScale(a.GetScale() / param_.GetRescalePrimeProd(level));

  auto res_bx_view = res.BxView();
  auto res_ax_view = res.AxView();

  const auto &switcher = mod_switch_handlers_.at(level);
  if (a.HasRx()) {
    auto res_rx_view = res.RxView();
    const DvView<word> result_views[3] = {res_bx_view, res_ax_view,
                                          res_rx_view};
    word *result_ptrs[3] = {res_bx_view.data(), res_ax_view.data(),
                            res_rx_view.data()};
    const word *source_ptrs[3] = {a.BxConstView().data(),
                                  a.AxConstView().data(),
                                  a.RxConstView().data()};
    switcher.RescaleBatch(result_views, result_ptrs, source_ptrs, 3,
                          a.GetNP());
  } else {
    const DvView<word> result_views[2] = {res_bx_view, res_ax_view};
    word *result_ptrs[2] = {res_bx_view.data(), res_ax_view.data()};
    const word *source_ptrs[2] = {a.BxConstView().data(),
                                  a.AxConstView().data()};
    switcher.RescaleBatch(result_views, result_ptrs, source_ptrs, 2,
                          a.GetNP());
  }
}

template <typename word>
void Context<word>::HRot(Ct &res, const Ct &a, const Evk &rot_key,
                         int rot_dist) const {
  int num_slots = a.GetNumSlots();
  rot_dist %= num_slots;
  if (rot_dist < 0) rot_dist += num_slots;
  if (rot_dist == 0) {
    Warn("HRot is not necessary");
    Copy(res, a);
    return;
  }

  // Fuse PAccum + p_prod*a.bx + Permute before ModDownPair (zero Ct tmp, zero CAccum, zero Permute).
  MultKey(res, a, rot_key, rot_dist);
}

template <typename word>
void Context<word>::HRotBatch(std::vector<Ct *> &res,
                              const std::vector<const Ct *> &cts,
                              const Evk &rot_key, int rot_dist) const {
  AssertTrue(res.size() == cts.size(),
             "HRotBatch: result/input size mismatch");
  if (cts.empty()) return;
  for (size_t i = 0; i < cts.size(); ++i) {
    AssertTrue(res[i] != nullptr && cts[i] != nullptr,
               "HRotBatch: null ciphertext");
  }
  if (cts.size() == 1) {
    HRot(*res[0], *cts[0], rot_key, rot_dist);
    return;
  }
  for (size_t i = 1; i < cts.size(); ++i) {
    if (!BatchCompatible(*cts[0], *cts[i])) {
      for (size_t j = 0; j < cts.size(); ++j)
        HRot(*res[j], *cts[j], rot_key, rot_dist);
      return;
    }
  }
  int normalized = rot_dist % cts[0]->GetNumSlots();
  if (normalized < 0) normalized += cts[0]->GetNumSlots();
  if (normalized == 0) {
    for (size_t i = 0; i < cts.size(); ++i) Copy(*res[i], *cts[i]);
    return;
  }
  MultKeyBatch(res, cts, rot_key, normalized);
}

template <typename word>
void Context<word>::HoistedRotBatch(
    std::vector<std::vector<Ct *>> &res, const std::vector<const Ct *> &cts,
    const std::vector<const Evk *> &rot_keys,
    const std::vector<int> &rot_dists) const {
  AssertTrue(res.size() == cts.size() && rot_keys.size() == rot_dists.size(),
             "HoistedRotBatch: size mismatch");
  if (cts.empty() || rot_dists.empty()) return;
  const size_t B = cts.size();
  const size_t S = rot_dists.size();
  for (size_t b = 0; b < B; ++b) {
    AssertTrue(cts[b] != nullptr && res[b].size() == S,
               "HoistedRotBatch: invalid batch slot");
    for (size_t s = 0; s < S; ++s)
      AssertTrue(res[b][s] != nullptr, "HoistedRotBatch: null dst");
  }
  NPInfo a_np = cts[0]->GetNP();
  bool fast_ok = BatchKeySwitchEnabled() && (B >= 2) && (a_np.num_aux_ == 0) && !cts[0]->HasRx();
  for (size_t b = 1; fast_ok && b < B; ++b) {
    if (!BatchCompatible(*cts[0], *cts[b])) fast_ok = false;
  }
  const int num_q = a_np.GetNumQ();
  int level = param_.NPToLevel(a_np);
  const int num_aux = rot_keys[0]->GetNP().num_aux_;
  if (fast_ok) {
    AdjustLevelForMultKey(level, num_q, num_aux);
    if (level == -1) fast_ok = false;
  }
  for (size_t s = 0; fast_ok && s < S; ++s) {
    if (rot_keys[s] == nullptr ||
        rot_keys[s]->GetNP().num_aux_ != num_aux) {
      fast_ok = false;
    }
  }
  const int prime_offset =
      ((level == -1) ? 0 : (param_.GetMaxNumTer() - a_np.num_ter_));
  const int padded_num_q = num_q + prime_offset;
  const int beta = DivCeil(padded_num_q, num_aux);
  std::vector<int> active_digits;
  for (int i = 0; i < beta; ++i) {
    if (Min((i + 1) * num_aux, padded_num_q) > prime_offset)
      active_digits.push_back(i);
  }
  const bool can_fuse = (!active_digits.empty() && active_digits.size() <= 5);
  const bool use_original =
      fast_ok && CanUseHoistOriginalSlices<word>(level, beta, prime_offset,
                                                 num_aux, param_.degree_, false);
  if (!fast_ok || !can_fuse || !use_original) {
    for (size_t s = 0; s < S; ++s) {
      std::vector<Ct *> step_res(B);
      for (size_t b = 0; b < B; ++b) step_res[b] = res[b][s];
      HRotBatch(step_res, cts, *rot_keys[s], rot_dists[s]);
    }
    return;
  }

  {
    const size_t b_tile = ComputeKsL2TileBatch(
        B, num_q, num_aux, static_cast<int>(active_digits.size()),
        param_.degree_, sizeof(word), S >= 2 && HoistL2JointMode());
    if (b_tile >= 2 && b_tile < B) {
      for (size_t off = 0; off < B; off += b_tile) {
        const size_t n = std::min(b_tile, B - off);
        std::vector<std::vector<Ct *>> sub_res(res.begin() + off,
                                               res.begin() + off + n);
        std::vector<const Ct *> sub_cts(cts.begin() + off,
                                        cts.begin() + off + n);
        HoistedRotBatch(sub_res, sub_cts, rot_keys, rot_dists);
      }
      return;
    }
  }

  const auto &mod_switcher = mod_switch_handlers_.at(level);
  const DvConstView<word> p_prod = GetPProd(a_np);
  const NPInfo np_accum(a_np.num_main_, a_np.num_ter_, num_aux);

  // One batched ModUp across all B ciphertexts, shared across all S steps!
  const size_t poly_words = static_cast<size_t>(num_q + num_aux) * param_.degree_;
  const bool use_modup_arena = !UseActiveStream();
  std::vector<std::vector<Dv>> mod_up_results;
  std::vector<std::vector<DvView<word>>> mod_up_views(B);
  std::vector<DvConstView<word>> src_views;
  src_views.reserve(B);
  if (use_modup_arena) {
    const size_t need_words = B * active_digits.size() * poly_words;
    if (ks_modup_arena_.size() < need_words) {
      ks_modup_arena_.ResetSize(static_cast<int>(need_words));
    }
    word *arena_ptr = ks_modup_arena_.data();
    size_t slot = 0;
    for (size_t b = 0; b < B; ++b) {
      mod_up_views[b].reserve(beta);
      for (int i = 0; i < beta; ++i) {
        if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
          mod_up_views[b].emplace_back(nullptr, 0, 0);
        } else {
          mod_up_views[b].emplace_back(
              arena_ptr + slot * poly_words, static_cast<int>(poly_words),
              num_aux * param_.degree_);
          ++slot;
        }
      }
      src_views.push_back(cts[b]->AxConstView());
    }
  } else {
    mod_up_results.resize(B);
    for (size_t b = 0; b < B; ++b) {
      mod_up_results[b].reserve(beta);
      mod_up_views[b].reserve(beta);
      for (int i = 0; i < beta; ++i) {
        if (Min((i + 1) * num_aux, padded_num_q) <= prime_offset) {
          mod_up_results[b].emplace_back(0);
          mod_up_views[b].push_back(mod_up_results[b][i].View(0));
        } else {
          mod_up_results[b].emplace_back(static_cast<int>(poly_words));
          mod_up_views[b].push_back(
              mod_up_results[b][i].View(num_aux * param_.degree_));
        }
      }
      src_views.push_back(cts[b]->AxConstView());
    }
  }
  std::vector<ModUpOriginalSlices<word>> slices;
  mod_switcher.ModUpForHoistBatch(mod_up_views, src_views, slices,
                                  cudaStreamLegacy, boot_hoist_l2_bytes_);

  std::vector<std::vector<DvConstView<word>>> modup_const_views(B);
  std::vector<const word *> orig_bxs(B);
  std::vector<const word *> empty_axs;
  for (size_t b = 0; b < B; ++b) {
    modup_const_views[b].reserve(active_digits.size());
    for (int d : active_digits) {
      modup_const_views[b].push_back(DvConstView<word>(mod_up_views[b][d]));
    }
    orig_bxs[b] = cts[b]->BxConstView().data();
  }

  static const bool multistep_enabled = []() -> bool {
    const char *v = std::getenv("CHEDDAR_HOIST_ROT_MULTISTEP");
    if (!v || v[0] == '\0') return false;
    return std::atoi(v) != 0;
  }();

  // Check if all non-zero steps are cold-seeded dense uint32_t keys eligible
  // for SMEM+Register double-reuse HoistedRotMultiStepSeededKernel.
  bool can_multistep_seeded =
      multistep_enabled && std::is_same_v<word, uint32_t> &&
      (param_.degree_ % 1024 == 0) && (S >= 2);
  std::vector<int> norm_dists(S, 0);
  size_t nonzero_steps = 0;
  for (size_t s = 0; s < S; ++s) {
    int normalized = rot_dists[s] % cts[0]->GetNumSlots();
    if (normalized < 0) normalized += cts[0]->GetNumSlots();
    norm_dists[s] = normalized;
    if (normalized == 0) continue;
    ++nonzero_steps;
    const auto &key = *rot_keys[s];
    MaybePromoteHotEvk(key);
    if (key.HasResidentAx() || !key.IsSeeded() || key.Seed() == nullptr ||
        key.BxPackedMetaPtr() != nullptr) {
      can_multistep_seeded = false;
    }
  }
  if (nonzero_steps < 2) can_multistep_seeded = false;

  if (can_multistep_seeded) {
    const size_t max_ms_chunk = (B <= 2) ? 4 : 2;
    const size_t chunk = std::min(nonzero_steps, max_ms_chunk);
    std::vector<Ct> accum(chunk * B);
    std::vector<std::vector<std::vector<DvView<word>>>> accum_views(chunk);
    for (size_t j = 0; j < chunk; ++j) {
      accum_views[j].reserve(B);
      for (size_t b = 0; b < B; ++b) {
        Ct &ct = accum[j * B + b];
        ct.ModifyNP(np_accum);
        accum_views[j].push_back(ct.ViewVector());
      }
    }
    std::vector<size_t> pending_s;
    std::vector<int> pending_dists;
    std::vector<std::vector<DvConstView<word>>> pending_k_bxs;
    std::vector<std::array<uint32_t, 8>> pending_seeds;
    auto flush_ms = [&]() {
      const size_t n = pending_s.size();
      if (n == 0) return;
      std::vector<std::vector<std::vector<DvView<word>>>> sub_dsts(
          accum_views.begin(), accum_views.begin() + n);
      elem_handler_.HoistedRotMultiStepSeeded(
          sub_dsts, np_accum, pending_k_bxs, pending_seeds, active_digits,
          modup_const_views, &slices, p_prod.data(), orig_bxs, pending_dists,
          prime_offset * param_.degree_);
      std::vector<DvView<word>> md_views;
      std::vector<word *> md_dst;
      std::vector<const word *> md_src;
      md_views.reserve(2 * n * B);
      md_dst.reserve(2 * n * B);
      md_src.reserve(2 * n * B);
      for (size_t j = 0; j < n; ++j) {
        const size_t s = pending_s[j];
        for (size_t b = 0; b < B; ++b) {
          res[b][s]->RemoveRx();
          res[b][s]->ModifyNP(a_np);
          res[b][s]->SetScale(cts[b]->GetScale());
          res[b][s]->SetNumSlots(cts[b]->GetNumSlots());
          auto bx = res[b][s]->BxView();
          auto ax = res[b][s]->AxView();
          md_views.push_back(bx);
          md_views.push_back(ax);
          md_dst.push_back(bx.data());
          md_dst.push_back(ax.data());
          md_src.push_back(accum_views[j][b][0].data());
          md_src.push_back(accum_views[j][b][1].data());
        }
      }
      mod_switcher.ModDownBatch(md_views.data(), md_dst.data(), md_src.data(),
                                static_cast<int>(md_dst.size()), np_accum,
                                cudaStreamLegacy, boot_hoist_l2_bytes_);
      pending_s.clear();
      pending_dists.clear();
      pending_k_bxs.clear();
      pending_seeds.clear();
    };
    for (size_t s = 0; s < S; ++s) {
      if (norm_dists[s] == 0) {
        for (size_t b = 0; b < B; ++b) Copy(*res[b][s], *cts[b]);
        continue;
      }
      const auto &key = *rot_keys[s];
      std::vector<DvConstView<word>> kbxs;
      kbxs.reserve(active_digits.size());
      for (int d : active_digits) {
        kbxs.push_back(EvkBxViewForConsumer(key, d, prime_offset, param_.degree_));
      }
      std::array<uint32_t, 8> sd{};
      for (int w = 0; w < 8; ++w) sd[w] = key.Seed()[w];
      pending_s.push_back(s);
      pending_dists.push_back(norm_dists[s]);
      pending_k_bxs.push_back(std::move(kbxs));
      pending_seeds.push_back(sd);
      if (pending_s.size() == chunk) flush_ms();
    }
    flush_ms();
    return;
  }

  const size_t poly_bytes = size_t(np_accum.GetNumTotal()) * param_.degree_ * sizeof(word);
  const size_t l2_budget = KsL2TileBudgetBytes();
  const size_t modup_bytes = B * active_digits.size() * poly_bytes;
  const size_t accum_cap_bytes = l2_budget > 0
      ? (l2_budget > modup_bytes ? (l2_budget - modup_bytes) : (2 * B * poly_bytes))
      : (250ULL << 20);
  const size_t poly_limit = std::min<size_t>(32, accum_cap_bytes / poly_bytes);
  // The 24g profile uses a 1536 or 2048 MiB async pool. Avoid growing
  // the per-level ModDown workspace across multiple steps unless L2 tiling
  // already caps the working set within l2_budget.
  const char *pool_mb = std::getenv("CHEDDAR_ASYNC_POOL_MB");
  const size_t max_steps =
      (l2_budget == 0 && pool_mb && std::atol(pool_mb) <= 2048) ? 1 : 4;
  const size_t chunk = std::max<size_t>(1, std::min({S, max_steps, poly_limit / (2 * B)}));
  std::vector<Ct> accum;
  std::vector<std::vector<std::vector<DvView<word>>>> accum_views(chunk);
  if (!UseActiveStream()) {
    const size_t acc_words = chunk * B * 2u * poly_words;
    if (ks_accum_arena_.size() < acc_words)
      ks_accum_arena_.ResetSize(static_cast<int>(acc_words));
    word *acc_ptr = ks_accum_arena_.data();
    size_t slot = 0;
    for (size_t j = 0; j < chunk; ++j) {
      accum_views[j].reserve(B);
      for (size_t b = 0; b < B; ++b) {
        std::vector<DvView<word>> v;
        v.reserve(2);
        v.emplace_back(acc_ptr + (2u * slot) * poly_words,
                       static_cast<int>(poly_words), num_aux * param_.degree_);
        v.emplace_back(acc_ptr + (2u * slot + 1u) * poly_words,
                       static_cast<int>(poly_words), num_aux * param_.degree_);
        accum_views[j].push_back(std::move(v));
        ++slot;
      }
    }
  } else {
    accum.resize(chunk * B);
    for (size_t j = 0; j < chunk; ++j) {
      for (size_t b = 0; b < B; ++b) {
        Ct &ct = accum[j * B + b];
        ct.ModifyNP(np_accum);
        accum_views[j].push_back(ct.ViewVector());
      }
    }
  }
  std::vector<DvView<word>> md_views;
  std::vector<word *> md_dst;
  std::vector<const word *> md_src;
  size_t pending = 0;
  auto flush = [&] {
    if (!pending) return;
    mod_switcher.ModDownBatch(md_views.data(), md_dst.data(), md_src.data(),
                              static_cast<int>(md_dst.size()), np_accum,
                              cudaStreamLegacy, boot_hoist_l2_bytes_);
    md_views.clear();
    md_dst.clear();
    md_src.clear();
    pending = 0;
  };
  for (size_t s = 0; s < S; ++s) {
    int normalized = rot_dists[s] % cts[0]->GetNumSlots();
    if (normalized < 0) normalized += cts[0]->GetNumSlots();
    if (normalized == 0) {
      for (size_t b = 0; b < B; ++b) Copy(*res[b][s], *cts[b]);
      continue;
    }
    const auto &key = *rot_keys[s];
    MaybePromoteHotEvk(key);
    const auto key_views = BatchKeyViews(key, active_digits, prime_offset, param_.degree_);

    elem_handler_.MultKeyFusedBatch(
        accum_views[pending], np_accum, key_views, modup_const_views, &slices,
        &active_digits, p_prod.data(), orig_bxs, empty_axs, normalized,
        key.HasResidentAx() ? nullptr : key.Seed(), prime_offset * param_.degree_,
        false, {}, key.HasResidentAx() ? nullptr : key.BxPackedMetaPtr());

    for (size_t b = 0; b < B; ++b) {
      res[b][s]->RemoveRx();
      res[b][s]->ModifyNP(a_np);
      res[b][s]->SetScale(cts[b]->GetScale());
      res[b][s]->SetNumSlots(cts[b]->GetNumSlots());
      auto bx = res[b][s]->BxView();
      auto ax = res[b][s]->AxView();
      md_views.push_back(bx);
      md_views.push_back(ax);
      md_dst.push_back(bx.data());
      md_dst.push_back(ax.data());
      md_src.push_back(accum_views[pending][b][0].data());
      md_src.push_back(accum_views[pending][b][1].data());
    }
    if (++pending == chunk) flush();
  }
  flush();
}

template <typename word>
void Context<word>::HConj(Ct &res, const Ct &a, const Evk &conj_key) const {
  MultKey(res, a, conj_key, -1);
}

template <typename word>
void Context<word>::HConjBatch(std::vector<Ct *> &res,
                               const std::vector<const Ct *> &cts,
                               const Evk &conj_key) const {
  MultKeyBatch(res, cts, conj_key, -1, false);
}

template <typename word>
void Context<word>::HRotAddBatch(std::vector<Ct *> &res,
                                 const std::vector<const Ct *> &cts,
                                 const Evk &rot_key, int rot_dist) const {
  if (cts.empty()) return;
  const int num_slots = cts[0]->GetNumSlots();
  int dist = rot_dist % num_slots;
  if (dist < 0) dist += num_slots;
  if (dist == 0) {
    AddBatch(res, cts, cts);
    return;
  }
  MultKeyBatch(res, cts, rot_key, dist, /*add_identity=*/true);
}

template <typename word>
void Context<word>::HConjAddBatch(std::vector<Ct *> &res,
                                  const std::vector<const Ct *> &cts,
                                  const Evk &conj_key) const {
  if (cts.empty()) return;
  MultKeyBatch(res, cts, conj_key, -1, /*add_identity=*/true);
}

template <typename word>
void Context<word>::HRotAdd(Ct &res, const Ct &a, const Ct &b,
                            const Evk &rot_key, int rot_dist) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  int num_slots = Max(a.GetNumSlots(), b.GetNumSlots());
  rot_dist %= num_slots;
  if (rot_dist < 0) rot_dist += num_slots;
  res.SetNumSlots(num_slots);
  res.SetScale(a.GetScale());
  if (rot_dist == 0) {
    Warn("HRotAdd is not necessary");
    Add(res, a, b);
    return;
  }

  NPInfo np = a.GetNP();
  if (&a == &b && !a.HasRx() && np.num_aux_ == 0) {
    const int num_aux = rot_key.GetNP().num_aux_;
    const int prime_offset = param_.GetMaxNumTer() - np.num_ter_;
    const int padded = np.GetNumQ() + prime_offset;
    const int beta = DivCeil(padded, num_aux);
    int active = 0;
    for (int i = 0; i < beta; ++i)
      if (Min((i + 1) * num_aux, padded) > prime_offset) ++active;
    if (active > 0 && active <= 5) {
      MultKey(res, a, rot_key, rot_dist, /*add_identity=*/true);
      res.SetNumSlots(num_slots);
      return;
    }
  }

  Ct tmp;
  MultKey(tmp, a, rot_key);

  if (b.HasRx()) {
    res.ModifyNP(np);
    res.PrepareRx();
    CopyDeviceToDevice(res.rx_, b.rx_);
  } else {
    res.RemoveRx();
    res.ModifyNP(np);
  }

  auto res_temp = res.ViewVector();
  elem_handler_.PermuteAccum(
      res_temp, np, {rot_dist},
      {tmp.ConstViewVector(), b.ConstViewVector(0, true)});
}

template <typename word>
void Context<word>::HConjAdd(Ct &res, const Ct &a, const Ct &b,
                             const Evk &conj_key) const {
  AssertSameNP(a, b);
  AssertSameScale(a, b);
  int num_slots = Max(a.GetNumSlots(), b.GetNumSlots());
  res.SetNumSlots(num_slots);
  res.SetScale(a.GetScale());

  NPInfo np = a.GetNP();
  if (&a == &b && !a.HasRx() && np.num_aux_ == 0) {
    const int num_aux = conj_key.GetNP().num_aux_;
    const int prime_offset = param_.GetMaxNumTer() - np.num_ter_;
    const int padded = np.GetNumQ() + prime_offset;
    const int beta = DivCeil(padded, num_aux);
    int active = 0;
    for (int i = 0; i < beta; ++i)
      if (Min((i + 1) * num_aux, padded) > prime_offset) ++active;
    if (active > 0 && active <= 5) {
      MultKey(res, a, conj_key, -1, /*add_identity=*/true);
      res.SetNumSlots(num_slots);
      return;
    }
  }

  Ct tmp;
  MultKey(tmp, a, conj_key);

  if (b.HasRx()) {
    res.ModifyNP(np);
    res.PrepareRx();
    CopyDeviceToDevice(res.rx_, b.rx_);
  } else {
    res.RemoveRx();
    res.ModifyNP(np);
  }

  auto res_temp = res.ViewVector();
  elem_handler_.PermuteAccum(
      res_temp, np, {-1}, {tmp.ConstViewVector(), b.ConstViewVector(0, true)});
}

template <typename word>
void Context<word>::HMult(Ct &res, const Ct &a, const Ct &b,
                          const Evk &mult_key, bool rescale) const {
  Mult(res, a, b);
  if (rescale) {
    RelinearizeRescale(res, res, mult_key);
  } else {
    Relinearize(res, res, mult_key);
  }
}

template <typename word>
void Context<word>::HMultRescaleBatch(
    std::vector<Ct *> &res, const std::vector<const Ct *> &lhs,
    const std::vector<const Ct *> &rhs, const Evk &mult_key) const {
  AssertTrue(res.size() == lhs.size() && res.size() == rhs.size(),
             "HMultRescaleBatch: input/output size mismatch");
  if (res.empty()) return;
  for (size_t i = 0; i < res.size(); ++i) {
    AssertTrue(res[i] != nullptr && lhs[i] != nullptr && rhs[i] != nullptr,
               "HMultRescaleBatch: null ciphertext");
  }
  if (res.size() == 1) {
    HMult(*res[0], *lhs[0], *rhs[0], mult_key, true);
    return;
  }
  const bool head_ok = (lhs[0]->GetNP() == rhs[0]->GetNP()) &&
                       !lhs[0]->HasRx() && !rhs[0]->HasRx();
  for (size_t i = 0; i < res.size(); ++i) {
    if (!head_ok || (i > 0 && (!BatchCompatible(*lhs[0], *lhs[i]) ||
                               !BatchCompatible(*rhs[0], *rhs[i]))) ||
        !(lhs[i]->GetNP() == rhs[i]->GetNP()) || lhs[i]->HasRx() ||
        rhs[i]->HasRx()) {
      for (size_t j = 0; j < res.size(); ++j)
        HMult(*res[j], *lhs[j], *rhs[j], mult_key, true);
      return;
    }
  }
  {
    const NPInfo h_np = lhs[0]->GetNP();
    const int num_q = h_np.GetNumQ();
    int lvl = param_.NPToLevel(h_np);
    const int num_aux = mult_key.GetNP().num_aux_;
    AdjustLevelForMultKey(lvl, num_q, num_aux);
    const int po = (lvl == -1) ? 0 : (param_.GetMaxNumTer() - h_np.num_ter_);
    const int padded = num_q + po;
    const int beta = DivCeil(padded, num_aux);
    int active = 0;
    for (int i = 0; i < beta; ++i)
      if (Min((i + 1) * num_aux, padded) > po) ++active;
    const size_t tile = ComputeKsL2TileBatch(res.size(), num_q, num_aux, active,
                                             param_.degree_, sizeof(word), true);
    if (tile >= 2 && tile < res.size()) {
      for (size_t off = 0; off < res.size(); off += tile) {
        const size_t n = std::min(tile, res.size() - off);
        std::vector<Ct *> sub_res(res.begin() + off, res.begin() + off + n);
        std::vector<const Ct *> sub_lhs(lhs.begin() + off, lhs.begin() + off + n);
        std::vector<const Ct *> sub_rhs(rhs.begin() + off, rhs.begin() + off + n);
        HMultRescaleBatch(sub_res, sub_lhs, sub_rhs, mult_key);
      }
      return;
    }
  }
  const NPInfo h_np = lhs[0]->GetNP();
  const int num_q = h_np.GetNumQ();
  int ks_lvl = param_.NPToLevel(h_np);
  const int num_aux = mult_key.GetNP().num_aux_;
  AdjustLevelForMultKey(ks_lvl, num_q, num_aux);
  const int po = (ks_lvl == -1) ? 0 : (param_.GetMaxNumTer() - h_np.num_ter_);
  const int padded = num_q + po;
  const int beta = DivCeil(padded, num_aux);
  int active = 0;
  for (int i = 0; i < beta; ++i)
    if (Min((i + 1) * num_aux, padded) > po) ++active;
  const bool use_tensor_arena =
      !UseActiveStream() && res.size() >= 2 && BatchKeySwitchEnabled() &&
      h_np.num_aux_ == 0 && active > 0 && active <= 5 &&
      CanUseHoistOriginalSlices<word>(ks_lvl, beta, po, num_aux, param_.degree_,
                                      mult_key.IsSeeded());
  if (use_tensor_arena) {
    const size_t B = res.size();
    const size_t q_words = static_cast<size_t>(num_q) * param_.degree_;
    const size_t need_words = B * 3u * q_words;
    if (ks_tensor_arena_.size() < need_words)
      ks_tensor_arena_.ResetSize(static_cast<int>(need_words));
    word *tptr = ks_tensor_arena_.data();
    std::vector<std::vector<DvView<word>>> dst_views(B);
    std::vector<std::vector<DvConstView<word>>> lhs_views(B), rhs_views(B);
    std::vector<double> scales(B);
    std::vector<int> num_slots(B);
    for (size_t i = 0; i < B; ++i) {
      dst_views[i].reserve(3);
      dst_views[i].emplace_back(tptr + (3u * i) * q_words,
                                static_cast<int>(q_words), 0);
      dst_views[i].emplace_back(tptr + (3u * i + 1u) * q_words,
                                static_cast<int>(q_words), 0);
      dst_views[i].emplace_back(tptr + (3u * i + 2u) * q_words,
                                static_cast<int>(q_words), 0);
      lhs_views[i] = lhs[i]->ConstViewVector(0, true);
      rhs_views[i] = rhs[i]->ConstViewVector(0, true);
      scales[i] = lhs[i]->GetScale() * rhs[i]->GetScale();
      num_slots[i] = Max(lhs[i]->GetNumSlots(), rhs[i]->GetNumSlots());
    }
    elem_handler_.TensorBatch(dst_views, h_np, lhs_views, rhs_views);
    RelinearizeRescaleBatchViews(res, dst_views, h_np, scales, num_slots,
                                 mult_key);
    return;
  }

  std::vector<Ct> products(res.size());
  std::vector<std::vector<DvView<word>>> dst_views(res.size());
  std::vector<std::vector<DvConstView<word>>> lhs_views(res.size()), rhs_views(res.size());
  for (size_t i = 0; i < res.size(); ++i) {
    Ct &p = products[i];
    p.ModifyNP(lhs[i]->GetNP());
    p.PrepareRx();
    p.SetScale(lhs[i]->GetScale() * rhs[i]->GetScale());
    p.SetNumSlots(Max(lhs[i]->GetNumSlots(), rhs[i]->GetNumSlots()));
    dst_views[i] = p.ViewVector();
    lhs_views[i] = lhs[i]->ConstViewVector(0, true);
    rhs_views[i] = rhs[i]->ConstViewVector(0, true);
  }
  elem_handler_.TensorBatch(dst_views, lhs[0]->GetNP(), lhs_views, rhs_views);
  std::vector<const Ct *> product_const_ptrs;
  product_const_ptrs.reserve(products.size());
  for (Ct &product : products) product_const_ptrs.push_back(&product);
  RelinearizeRescaleBatch(res, product_const_ptrs, mult_key);
}

template <typename word>
void Context<word>::RescaleBatch(std::vector<Ct *> &res,
                                 const std::vector<const Ct *> &cts) const {
  AssertTrue(res.size() == cts.size(),
             "RescaleBatch: result/input size mismatch");
  if (cts.empty()) return;
  for (size_t i = 0; i < cts.size(); ++i) {
    AssertTrue(res[i] != nullptr && cts[i] != nullptr,
               "RescaleBatch: null ciphertext");
  }
  if (cts.size() == 1) {
    Rescale(*res[0], *cts[0]);
    return;
  }
  for (size_t i = 0; i < cts.size(); ++i) {
    if (res[i] == cts[i]) {
      for (size_t j = 0; j < cts.size(); ++j)
        Rescale(*res[j], *cts[j]);
      return;
    }
  }
  for (size_t i = 1; i < cts.size(); ++i) {
    if (!BatchCompatible(*cts[0], *cts[i])) {
      for (size_t j = 0; j < cts.size(); ++j)
        Rescale(*res[j], *cts[j]);
      return;
    }
  }
  AssertTrue(cts[0]->GetNP().num_aux_ == 0,
             "Rescale is not supported for ciphertexts with p primes");
  const int level = param_.NPToLevel(cts[0]->GetNP());
  AssertTrue(level > 0, "Not enough q primes to rescale");
  const NPInfo dst_np = param_.LevelToNP(level - 1);
  const auto &switcher = mod_switch_handlers_.at(level);
  std::vector<DvView<word>> views;
  std::vector<word *> dst;
  std::vector<const word *> src;
  const int poly_count = cts[0]->HasRx() ? 3 : 2;
  views.reserve(poly_count * cts.size());
  dst.reserve(poly_count * cts.size());
  src.reserve(poly_count * cts.size());
  for (size_t i = 0; i < cts.size(); ++i) {
    if (cts[i]->HasRx()) {
      res[i]->ModifyNP(dst_np);
      res[i]->PrepareRx();
    } else {
      res[i]->RemoveRx();
      res[i]->ModifyNP(dst_np);
    }
    res[i]->SetNumSlots(cts[i]->GetNumSlots());
    res[i]->SetScale(cts[i]->GetScale() /
                     param_.GetRescalePrimeProd(level));
    auto bx = res[i]->BxView();
    auto ax = res[i]->AxView();
    views.push_back(bx);
    views.push_back(ax);
    dst.push_back(bx.data());
    dst.push_back(ax.data());
    src.push_back(cts[i]->BxConstView().data());
    src.push_back(cts[i]->AxConstView().data());
    if (cts[i]->HasRx()) {
      auto rx = res[i]->RxView();
      views.push_back(rx);
      dst.push_back(rx.data());
      src.push_back(cts[i]->RxConstView().data());
    }
  }
  switcher.RescaleBatch(views.data(), dst.data(), src.data(),
                        static_cast<int>(dst.size()), cts[0]->GetNP());
}
template <typename word>
void Context<word>::MadUnsafe(Ct &res, const Ct &a, const Const &b) const {
  const NPInfo &a_np = a.GetNP();
  const NPInfo &b_np = b.GetNP();

  NPInfo res_np = res.GetNP();
  AssertTrue(res_np.IsSubsetOf(a_np) && res_np.IsSubsetOf(b_np),
             "Incompatible levels for MultUnsafe Ct x Const");
  AssertTrue(res.GetNP().num_aux_ == 0 && a.GetNP().num_aux_ == 0,
             "MadUnsafe should be only used for q primes");
  AssertTrue(res.GetNumSlots() == a.GetNumSlots(),
             "MadUnsafe should be only used for the same number of slots");

  AssertSameScale(res, a.GetScale() * b.GetScale());

  if (a.HasRx()) {
    res.PrepareRx();
  }

  int a_front_ignore = a_np.num_ter_ - res_np.num_ter_;
  int b_front_ignore = b_np.num_ter_ - res_np.num_ter_;

  if (a.HasRx()) {
    auto res_view = res.ViewVector();
    auto res_const_view = res.ConstViewVector();
    auto a_view = a.ConstViewVector(a_front_ignore);
    auto b_view = b.ConstView(b_front_ignore);
    elem_handler_.CAccum(res_view, res.GetNP(), {a_view, res_const_view},
                         {b_view});

    // elem_handler_.MadConstThree(res.bx_, res.ax_, res.aux_, a.bx_, a.ax_,
    // a.aux_, b.cx_, num_q_primes);
  } else {
    auto res_view = res.ViewVector(0, true);
    auto res_const_view = res.ConstViewVector(0, true);
    auto a_view = a.ConstViewVector(a_front_ignore, true);
    auto b_view = b.ConstView(b_front_ignore);
    elem_handler_.CAccum(res_view, res.GetNP(), {a_view, res_const_view},
                         {b_view});
    // elem_handler_.MadConstTwo(res.bx_, res.ax_, a.bx_, a.ax_, b.cx_,
    //                           num_q_primes);
  }
}

template <typename word>
void Context<word>::LevelDown(Ct &res, const Ct &a, int target_level) const {
  Ct mult_temp, next;
  int level = param_.NPToLevel(a.GetNP());
  const Ct *prev_res = &a;
  AssertTrue(level >= target_level, "Invalid target level for LevelDown");
  for (int i = level; i > target_level; i--) {
    Mult(mult_temp, *prev_res, level_down_consts_[i]);
    Rescale(next, mult_temp);
    prev_res = &next;
  }
  Copy(res, *prev_res);
}

template <typename word>
void Context<word>::AddLowerLevelsUntil(MultiLevelCiphertext<word> &ml_ct,
                                        int min_level) const {
  if (ml_ct.Exists(min_level)) {
    return;
  }
  int max_level = ml_ct.GetMaxLevel();
  int old_min_level = ml_ct.GetMinLevel();

  AssertTrue(min_level <= max_level && min_level >= 0,
             "AddLowerLevelsUntil: Invalid level " + std::to_string(min_level));

  Ct tmp;
  for (int i = old_min_level - 1; i >= min_level; i--) {
    ml_ct.AllocateLevel(i);
    Mult(tmp, ml_ct.AtLevel(i + 1),
         MultiLevelCiphertext<word>::GetLevelDownConst(i + 1));
    Rescale(ml_ct.AtLevel(i), tmp);
  }
}

template class Context<uint32_t>;
template class Context<uint64_t>;

}  // namespace cheddar
