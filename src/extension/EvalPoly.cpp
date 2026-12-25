#include "extension/EvalPoly.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "common/Assert.h"
#include "common/CommonUtils.h"
#include "common/StreamContext.h"

namespace {

using namespace cheddar;

inline void PolyMixHash(uint64_t &h, uint64_t v) {
  v += 0x9e3779b97f4a7c15ULL;
  v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
  v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
  v ^= (v >> 31);
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}

template <typename word>
uint64_t PolyFingerprintEvk(const cheddar::EvaluationKey<word> &evk) {
  uint64_t h = 0x517cc1b727220a95ULL;
  const cheddar::NPInfo np = evk.GetNP();
  PolyMixHash(h, static_cast<uint64_t>(np.num_main_));
  PolyMixHash(h, static_cast<uint64_t>(np.num_ter_));
  PolyMixHash(h, static_cast<uint64_t>(np.num_aux_));
  PolyMixHash(h, static_cast<uint64_t>(evk.GetBeta()));
  PolyMixHash(h, static_cast<uint64_t>(evk.IsSeeded() ? 1 : 0));
  PolyMixHash(h, static_cast<uint64_t>(evk.IsBxPacked() ? 1 : 0));
  PolyMixHash(h, reinterpret_cast<uintptr_t>(evk.BxPackedMetaPtr()));
  for (const auto &v : evk.bx_) {
    PolyMixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    PolyMixHash(h, static_cast<uint64_t>(v.size()));
  }
  for (const auto &v : evk.bx_packed_) {
    PolyMixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    PolyMixHash(h, static_cast<uint64_t>(v.size()));
  }
  for (const auto &v : evk.ax_) {
    PolyMixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    PolyMixHash(h, static_cast<uint64_t>(v.size()));
  }
  PolyMixHash(h, static_cast<uint64_t>(evk.HasHotAx() ? 1 : 0));
  for (const auto &v : evk.hot_ax_) {
    PolyMixHash(h, reinterpret_cast<uintptr_t>(v.data()));
    PolyMixHash(h, static_cast<uint64_t>(v.size()));
  }
  if (evk.IsSeeded() && evk.Seed() != nullptr) {
    for (int i = 0; i < 8; ++i)
      PolyMixHash(h, static_cast<uint64_t>(evk.Seed()[i]));
  }
  return h;
}

inline uint64_t PolyDoubleToBits(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

int PolyGraphWarmupThreshold() {
  const char *v = std::getenv("PRISMMOE_R1_CUDA_GRAPH_POLY_WARMUP");
  if (v == nullptr || v[0] == '\0') return 1;
  const int n = std::atoi(v);
  return n > 0 ? n : 0;
}

size_t PolyGraphMaxEntries() {
  static const size_t cap = []() -> size_t {
    const char *v = std::getenv("CHEDDAR_POLY_GRAPH_MAX_ENTRIES");
    if (v != nullptr && v[0] != '\0') {
      const int n = std::atoi(v);
      return n > 0 ? static_cast<size_t>(n) : 0u;
    }
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
        prop.totalGlobalMem >= (64ULL << 30)) {
      return 64u;
    }
    return 16u;
  }();
  return cap;
}

int PolyGraphMaxDegree() {
  static const int cap = []() -> int {
    const char *v = std::getenv("CHEDDAR_POLY_GRAPH_MAX_DEG");
    if (v != nullptr && v[0] != '\0') {
      const int n = std::atoi(v);
      return n > 0 ? n : 0;
    }
    // Cap at deg<=63 by default: deg<=31 (p2/attn/SiLU) replays across all
    // layers (-38..58 ms/L), whereas deg>=127 (waist) has per-layer scales
    // and large graph pools (+43 ms/L & +550 MiB VRAM).
    return 63;
  }();
  return cap;
}

template <typename T>
void TrimTrailingZeros(std::vector<T> &coefficients) {
  while (!coefficients.empty() && coefficients.back() == 0) {
    coefficients.pop_back();
  }
}

template <typename T>
void AddPolynomial(std::vector<T> res, const std::vector<T> &a,
                   const std::vector<T> &b) {
  res.resize(std::max(a.size(), b.size()));
  std::fill(res.begin(), res.end(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    res[i] += a[i];
  }
  for (size_t i = 0; i < b.size(); ++i) {
    res[i] += b[i];
  }
}

template <typename T, typename C>
void AddPolynomial(std::vector<T> res, const std::vector<T> &a, const C &b) {
  res.resize(a.size());
  std::fill(res.begin(), res.end(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    res[i] += a[i];
  }
  res[0] += b;
}

template <typename T>
void SubPolynomial(std::vector<T> res, const std::vector<T> &a,
                   const std::vector<T> &b) {
  res.resize(std::max(a.size(), b.size()));
  std::fill(res.begin(), res.end(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    res[i] += a[i];
  }
  for (size_t i = 0; i < b.size(); ++i) {
    res[i] -= b[i];
  }
}

template <typename T, typename C>
void SubPolynomial(std::vector<T> res, const std::vector<T> &a, const C &b) {
  res.resize(a.size());
  std::fill(res.begin(), res.end(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    res[i] += a[i];
  }
  res[0] -= b;
}

template <typename T, typename C>
void SubPolynomial(std::vector<T> res, const C &b, const std::vector<T> &a) {
  res.resize(a.size());
  std::fill(res.begin(), res.end(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    res[i] -= a[i];
  }
  res[0] += b;
}

template <typename T>
void MultiplyPolynomial(std::vector<T> res, const std::vector<T> &a,
                        const std::vector<T> &b) {
  res.resize(a.size() + b.size() - 1);
  std::fill(res.begin(), res.end(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    for (size_t j = 0; j < b.size(); ++j) {
      res[i + j] += a[i] * b[j];
    }
  }
}

template <typename T, typename C>
void MultiplyPolynomial(std::vector<T> res, const std::vector<T> &a,
                        const C &b) {
  res.resize(a.size());
  std::fill(res.begin(), res.end(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    res[i] = a[i] * b;
  }
}

}  // namespace

namespace cheddar {

// ------------------------ AXYPBZ ------------------------

template <typename word>
void AXYPBZ<word>::AssertSameLevelAndScale(ConstContextPtr<word> context,
                                           const Ct &ct, int level,
                                           double scale) const {
  AssertTrue(ct.GetNP() == context->param_.LevelToNP(level), "Level mismatch");
  context->AssertSameScale(ct, scale);
}

template <typename word>
AXYPBZ<word>::AXYPBZ(ConstContextPtr<word> context, int a, double b,
                     int x_level, double x_scale, int y_level, double y_scale,
                     int z_level, double z_scale)
    : has_z_{true},
      x_level_{x_level},
      x_scale_{x_scale},
      y_level_{y_level},
      y_scale_{y_scale},
      z_level_{z_level},
      z_scale_{z_scale} {
  double working_scale = x_scale * y_scale;
  double b_scale = working_scale / z_scale;
  int working_level = Min(x_level, y_level, z_level);
  AssertTrue(working_level >= 1, "AXYPBZ: Invalid levels");
  AssertTrue(context->IsMultUnsafeCompatible(x_level, working_level) &&
                 context->IsMultUnsafeCompatible(y_level, working_level),
             "AXYPBZ: Invalid levels");
  if (b == 0.0) {
    has_b_ = false;
  } else {
    has_b_ = true;
    AssertTrue(context->IsMultUnsafeCompatible(z_level, working_level),
               "AXYPBZ: Invalid levels");
    context->encoder_.EncodeConstant(b_, working_level, b_scale, b);
  }

  AssertTrue(a != 0, "AXYPBZ: a should not be 0");
  if (a == 1) {
    has_a_ = false;
  } else {
    has_a_ = true;
    context->encoder_.EncodeConstant(a_, working_level, 1.0, a);
  }

  final_level_ = working_level - 1;
  final_scale_ =
      working_scale / context->param_.GetRescalePrimeProd(working_level);
}

// a * x * y + b
template <typename word>
AXYPBZ<word>::AXYPBZ(ConstContextPtr<word> context, int a, double b,
                     int x_level, double x_scale, int y_level, double y_scale)
    : AXYPBZ(context, a, b, x_level, x_scale, y_level, y_scale, true) {}

template <typename word>
AXYPBZ<word>::AXYPBZ(ConstContextPtr<word> context, int a, double b,
                     int x_level, double x_scale, int y_level, double y_scale,
                     bool fuse_relinearize_rescale)
    : has_z_{false},
      fuse_relinearize_rescale_{fuse_relinearize_rescale},
      x_level_{x_level},
      x_scale_{x_scale},
      y_level_{y_level},
      y_scale_{y_scale},
      z_level_{0},
      z_scale_{0} {
  double working_scale = x_scale * y_scale;
  int working_level = Min(x_level, y_level);
  AssertTrue(working_level >= 1, "AXYPBZ: Invalid levels");
  AssertTrue(context->IsMultUnsafeCompatible(x_level, working_level) &&
                 context->IsMultUnsafeCompatible(y_level, working_level),
             "AXYPBZ: Invalid levels");
  if (b == 0.0) {
    has_b_ = false;
  } else {
    has_b_ = true;
    context->encoder_.EncodeConstant(b_, working_level, working_scale, b);
  }

  AssertTrue(a != 0, "AXYPBZ: a should not be 0");
  if (a == 1) {
    has_a_ = false;
  } else {
    has_a_ = true;
    context->encoder_.EncodeConstant(a_, working_level, 1.0, a);
  }

  final_level_ = working_level - 1;
  final_scale_ =
      working_scale / context->param_.GetRescalePrimeProd(working_level);
}

template <typename word>
void AXYPBZ<word>::PrepareConstant(ConstContextPtr<word> context, Ct &tmp,
                                   const Ct &x, const Ct &y) const {
  const int level = final_level_ + 1;
  const NPInfo np = context->param_.LevelToNP(level, 0);
  if (np.num_aux_ == 0 && x.GetNP().num_aux_ == 0 && y.GetNP().num_aux_ == 0) {
    AssertTrue(np.IsSubsetOf(x.GetNP()) && np.IsSubsetOf(y.GetNP()),
               "AXYPBZ: incompatible fused preparation levels");
    tmp.ModifyNP(np);
    tmp.PrepareRx();
    tmp.SetNumSlots(Max(x.GetNumSlots(), y.GetNumSlots()));
    const double a_scale = has_a_ ? a_.GetScale() : 1.0;
    tmp.SetScale((x.GetScale() * a_scale) * y.GetScale());
    if (has_b_) {
      AssertSameNP(tmp, b_);
      context->AssertSameScale(tmp, b_);
    }
    const int x_front = x.GetNP().num_ter_ - np.num_ter_;
    const int y_front = y.GetNP().num_ter_ - np.num_ter_;
    AssertTrue(x_front >= 0 && y_front >= 0,
               "AXYPBZ: incompatible terminal-prime levels");
    auto dst = tmp.ViewVector();
    auto a_view = has_a_ ? a_.ConstView() : DvConstView<word>(nullptr, 0);
    auto b_view = has_b_ ? b_.ConstView() : DvConstView<word>(nullptr, 0);
    context->elem_handler_.TensorConstAddZ(
        dst, np, x.ConstViewVector(x_front, true),
        y.ConstViewVector(y_front, true), nullptr, has_a_ ? &a_view : nullptr,
        has_b_ ? &b_view : nullptr);
    return;
  }
  if (has_a_) {
    context->MultUnsafe(tmp, x, a_, level);
    context->MultUnsafe(tmp, tmp, y, level);
  } else {
    context->MultUnsafe(tmp, x, y, level);
  }
  if (has_b_) context->Add(tmp, tmp, b_);
}

template <typename word>
void AXYPBZ<word>::PrepareWithZ(ConstContextPtr<word> context, Ct &tmp1,
                                const Ct &x, const Ct &y, const Ct &z) const {
  AssertTrue(has_z_, "Z should be provided for AXYPBZ with Z");
  AssertTrue(!x.HasRx() && !y.HasRx() && !z.HasRx(),
             "AXYPBZ: Relinearization required");
  AssertSameLevelAndScale(context, x, x_level_, x_scale_);
  AssertSameLevelAndScale(context, y, y_level_, y_scale_);
  AssertSameLevelAndScale(context, z, z_level_, z_scale_);

  const int level = final_level_ + 1;
  const NPInfo np = context->param_.LevelToNP(level, 0);
  if (np.num_aux_ == 0 && x.GetNP().num_aux_ == 0 && y.GetNP().num_aux_ == 0 &&
      z.GetNP().num_aux_ == 0) {
    AssertTrue(np.IsSubsetOf(x.GetNP()) && np.IsSubsetOf(y.GetNP()) &&
                   (!has_b_ || np.IsSubsetOf(z.GetNP())),
               "AXYPBZ: incompatible fused Z preparation levels");
    tmp1.ModifyNP(np);
    tmp1.PrepareRx();
    int slots = Max(x.GetNumSlots(), y.GetNumSlots());
    if (has_b_) slots = Max(slots, z.GetNumSlots());
    tmp1.SetNumSlots(slots);
    const double a_scale = has_a_ ? a_.GetScale() : 1.0;
    tmp1.SetScale((x.GetScale() * a_scale) * y.GetScale());
    const int x_front = x.GetNP().num_ter_ - np.num_ter_;
    const int y_front = y.GetNP().num_ter_ - np.num_ter_;
    const int z_front = has_b_ ? (z.GetNP().num_ter_ - np.num_ter_) : 0;
    AssertTrue(x_front >= 0 && y_front >= 0 && z_front >= 0,
               "AXYPBZ: incompatible terminal-prime levels");
    auto dst = tmp1.ViewVector();
    auto z_views = has_b_ ? z.ConstViewVector(z_front, true)
                          : std::vector<DvConstView<word>>{};
    auto a_view = has_a_ ? a_.ConstView() : DvConstView<word>(nullptr, 0);
    auto b_view = has_b_ ? b_.ConstView() : DvConstView<word>(nullptr, 0);
    context->elem_handler_.TensorConstAddZ(
        dst, np, x.ConstViewVector(x_front, true),
        y.ConstViewVector(y_front, true), has_b_ ? &z_views : nullptr,
        has_a_ ? &a_view : nullptr, has_b_ ? &b_view : nullptr);
    return;
  }

  if (has_a_) {  // a != 1
    context->MultUnsafe(tmp1, x, a_, level);
    context->MultUnsafe(tmp1, tmp1, y, level);
  } else {  // a == 1
    context->MultUnsafe(tmp1, x, y, level);
  }

  if (has_b_) {
    std::vector<DvView<word>> dst{tmp1.BxView(), tmp1.AxView()};
    std::vector<DvConstView<word>> tmp1_view = {tmp1.BxConstView(),
                                                tmp1.AxConstView()};
    NPInfo z_np = z.GetNP();
    int ter_diff = z_np.num_ter_ - np.num_ter_;
    AssertTrue(ter_diff >= 0, "AXYPBZ: Invalid levels");
    std::vector<DvConstView<word>> z_view = z.ConstViewVector(ter_diff);
    context->elem_handler_.CAccum(dst, np, {z_view, tmp1_view},
                                  {b_.ConstView()});
    tmp1.SetNumSlots(Max(tmp1.GetNumSlots(), z.GetNumSlots()));
  }  // else, b == 0.0
}

template <typename word>
void AXYPBZ<word>::EvaluateBatch(ConstContextPtr<word> context, std::vector<Ct *> res,
                                 const std::vector<const Ct *> &x,
                                 const std::vector<const Ct *> &y,
                                 const std::vector<const Ct *> &z, const Evk &mult_key) const {
  const size_t n = res.size();
  std::vector<Ct> products(n);
  std::vector<const Ct *> src;
  src.reserve(n);
  const int level = final_level_ + 1;
  const NPInfo np = context->param_.LevelToNP(level, 0);
  if (n >= 2 && np.num_aux_ == 0) {
    std::vector<std::vector<DvView<word>>> dst_v(n);
    std::vector<std::vector<DvConstView<word>>> x_v(n), y_v(n), z_v;
    if (has_z_ && has_b_) z_v.resize(n);
    const double a_scale = has_a_ ? a_.GetScale() : 1.0;
    for (size_t i = 0; i < n; ++i) {
      AssertTrue(!x[i]->HasRx() && !y[i]->HasRx(), "AXYPBZ: Relinearization required");
      AssertSameLevelAndScale(context, *x[i], x_level_, x_scale_);
      AssertSameLevelAndScale(context, *y[i], y_level_, y_scale_);
      int slots = Max(x[i]->GetNumSlots(), y[i]->GetNumSlots());
      if (has_z_) {
        AssertTrue(!z.at(i)->HasRx(), "AXYPBZ: Relinearization required");
        AssertSameLevelAndScale(context, *z.at(i), z_level_, z_scale_);
        if (has_b_) slots = Max(slots, z.at(i)->GetNumSlots());
      }
      products[i].ModifyNP(np);
      products[i].PrepareRx();
      products[i].SetNumSlots(slots);
      products[i].SetScale((x[i]->GetScale() * a_scale) * y[i]->GetScale());
      dst_v[i] = products[i].ViewVector();
      x_v[i] = x[i]->ConstViewVector(x[i]->GetNP().num_ter_ - np.num_ter_, true);
      y_v[i] = y[i]->ConstViewVector(y[i]->GetNP().num_ter_ - np.num_ter_, true);
      if (has_z_ && has_b_) {
        z_v[i] = z.at(i)->ConstViewVector(z.at(i)->GetNP().num_ter_ - np.num_ter_, true);
      }
      src.push_back(&products[i]);
    }
    auto a_view = has_a_ ? a_.ConstView() : DvConstView<word>(nullptr, 0);
    auto b_view = has_b_ ? b_.ConstView() : DvConstView<word>(nullptr, 0);
    context->elem_handler_.TensorAffineBatch(
        dst_v, np, x_v, y_v, (has_z_ && has_b_) ? &z_v : nullptr,
        has_a_ ? &a_view : nullptr, has_b_ ? &b_view : nullptr);
  } else {
    for (size_t i = 0; i < n; ++i) {
      if (has_z_) {
        PrepareWithZ(context, products[i], *x[i], *y[i], *z.at(i));
      } else {
        PrepareConstant(context, products[i], *x[i], *y[i]);
      }
      src.push_back(&products[i]);
    }
  }
  if (fuse_relinearize_rescale_) {
    context->RelinearizeRescaleBatch(res, src, mult_key);
  } else {
    for (size_t i = 0; i < n; ++i) {
      context->Relinearize(products[i], products[i], mult_key);
      context->Rescale(*res[i], products[i]);
    }
  }
  for (auto *ct : res) ct->SetScale(final_scale_);
}

template <typename word>
void AXYPBZ<word>::Evaluate(ConstContextPtr<word> context, Ct &res, const Ct &x,
                            const Ct &y, const Ct &z,
                            const Evk &mult_key) const {
  Ct tmp1;
  PrepareWithZ(context, tmp1, x, y, z);
  context->RelinearizeRescale(res, tmp1, mult_key);

  res.SetScale(final_scale_);
}

template <typename word>
void AXYPBZ<word>::Evaluate(ConstContextPtr<word> context, Ct &res, const Ct &x,
                            const Ct &y, const Evk &mult_key) const {
  AssertTrue(!has_z_, "Z should not be provided for AXYPBZ without Z");
  AssertTrue(!x.HasRx() && !y.HasRx(), "AXYPBZ: Relinearization required");
  AssertSameLevelAndScale(context, x, x_level_, x_scale_);
  AssertSameLevelAndScale(context, y, y_level_, y_scale_);

  Ct tmp1;
  PrepareConstant(context, tmp1, x, y);
  if (fuse_relinearize_rescale_) {
    context->RelinearizeRescale(res, tmp1, mult_key);
  } else {
    context->Relinearize(tmp1, tmp1, mult_key);
    context->Rescale(res, tmp1);
  }

  res.SetScale(final_scale_);
}

// --------------------------------------------------------

// ------------------------ BasisMap ------------------------

template <typename word>
BasisMap<word>::BasisMap(int input_level, double input_scale, EvalPolyType type,
                         bool chebyshev)
    : input_level_(input_level),
      input_scale_(input_scale),
      type_(type),
      chebyshev_(chebyshev) {}

template <typename word>
int BasisMap<word>::SplitBaseDegree(int base_degree) const {
  AssertTrue(base_degree >= 2,
             "Invalid base degree " + std::to_string(base_degree));
  int split = 0;
  if (IsPowOfTwo(base_degree)) {
    split = base_degree / 2;
  } else if (type_ == EvalPolyType::kEven) {
    split = 1 << Log2Floor(base_degree);
  } else {
    split = (1 << (Log2Floor(base_degree))) - 1;
  }
  return Max(split, base_degree - split);
}

template <typename word>
std::pair<int, double> BasisMap<word>::GetBaseLevelAndScale(
    int base_degree) const {
  AssertTrue(Exists(base_degree), "BasisMap: base_degree does not exist.");
  int level;
  double scale;
  if (base_degree == 1) {
    level = input_level_;
    scale = input_scale_;
  } else {
    level = basis_eval_.at(base_degree).final_level_;
    scale = basis_eval_.at(base_degree).final_scale_;
  }

  return {level, scale};
}

template <typename word>
bool BasisMap<word>::Exists(int base_degree) const {
  return (base_degree == 1) ||
         basis_eval_.find(base_degree) != basis_eval_.end();
}

template <typename word>
void BasisMap<word>::AddBase(ConstContextPtr<word> context, int base_degree) {
  AssertTrue(base_degree >= 2,
             "AddBase: base_degree should be at least 2, given " +
                 std::to_string(base_degree));
  int left_degree = SplitBaseDegree(base_degree);
  int right_degree = base_degree - left_degree;
  // left_degree >= right_degree always holds

  if (!Exists(left_degree)) {
    AddBase(context, left_degree);
  }
  if (!Exists(right_degree)) {
    AddBase(context, right_degree);
  }

  auto [left_level, left_scale] = GetBaseLevelAndScale(left_degree);
  auto [right_level, right_scale] = GetBaseLevelAndScale(right_degree);
  int working_level = Min(left_level, right_level);
  // Find the highest level that is compatible with the working level
  while (!context->IsMultUnsafeCompatible(left_level, working_level)) {
    left_level -= 1;
  }
  // Find the highest level that is compatible with the working level
  while (!context->IsMultUnsafeCompatible(right_level, working_level)) {
    right_level -= 1;
  }

  if (chebyshev_) {  // Chebyshev basis
    int sub_degree = left_degree - right_degree;
    if (sub_degree == 0) {
      basis_eval_.try_emplace(base_degree, context, 2, -1, left_level,
                              left_scale, right_level, right_scale);
    } else {
      if (!Exists(sub_degree)) {
        AddBase(context, sub_degree);
      }
      auto [sub_level, sub_scale] = GetBaseLevelAndScale(sub_degree);
      while (!context->IsMultUnsafeCompatible(sub_level, working_level)) {
        sub_level -= 1;
      }
      basis_eval_.try_emplace(base_degree, context, 2, -1, left_level,
                              left_scale, right_level, right_scale, sub_level,
                              sub_scale);
    }
  } else {  // Normal basis
    basis_eval_.try_emplace(base_degree, context, 1, 0, left_level, left_scale,
                            right_level, right_scale);
  }
}

template <typename word>
void BasisMap<word>::Evaluate(ConstContextPtr<word> context,
                              std::map<int, MLCt> &res,
                              const Evk &mult_key) const {
  AssertTrue(!basis_eval_.empty(), "BasisMap: basis_eval_ is empty.");

  for (const auto &[base_degree, eval] : basis_eval_) {
    int left_degree = SplitBaseDegree(base_degree);
    int right_degree = base_degree - left_degree;
    // left_degree >= right_degree always holds
    int sub_degree = left_degree - right_degree;
    Ct new_base;

    int left_level = eval.x_level_;
    int right_level = eval.y_level_;
    context->AddLowerLevelsUntil(res.at(left_degree), left_level);
    context->AddLowerLevelsUntil(res.at(right_degree), right_level);

    const Ct &left = res.at(left_degree).AtLevel(left_level);
    const Ct &right = res.at(right_degree).AtLevel(right_level);
    if (chebyshev_ && sub_degree != 0) {
      int sub_level = eval.z_level_;
      context->AddLowerLevelsUntil(res.at(sub_degree), sub_level);
      const Ct &sub = res.at(sub_degree).AtLevel(sub_level);
      eval.Evaluate(context, new_base, left, right, sub, mult_key);
    } else {
      eval.Evaluate(context, new_base, left, right, mult_key);
    }
    res.try_emplace(base_degree, std::move(new_base));
  }
}

template <typename word>
std::vector<const Ciphertext<word> *> BatchBasis<word>::AtLevel(
    ConstContextPtr<word> context, int degree, int level) {
  for (int i = lanes.front().at(degree).GetMinLevel(); i > level; --i) {
    std::vector<Ct> products(lanes.size());
    std::vector<Ct *> prod_ptrs;
    std::vector<const Ct *> in_ptrs;
    std::vector<const Ct *> src;
    std::vector<Ct *> dst;
    prod_ptrs.reserve(lanes.size());
    in_ptrs.reserve(lanes.size());
    src.reserve(lanes.size());
    dst.reserve(lanes.size());
    for (size_t k = 0; k < lanes.size(); ++k) {
      auto &base = lanes[k].at(degree);
      base.AllocateLevel(i - 1);
      prod_ptrs.push_back(&products[k]);
      in_ptrs.push_back(&base.AtLevel(i));
      src.push_back(&products[k]);
      dst.push_back(&base.AtLevel(i - 1));
    }
    context->MultConstBatch(prod_ptrs, in_ptrs, MLCt::GetLevelDownConst(i));
    context->RescaleBatch(dst, src);
  }
  std::vector<const Ct *> out;
  for (auto &lane : lanes) out.push_back(&lane.at(degree).AtLevel(level));
  return out;
}

template <typename word>
void BatchBasis<word>::Release(int degree) {
  if (--uses.at(degree) == 0)
    for (auto &lane : lanes) lane.erase(degree);
}

template <typename word>
void BasisMap<word>::EvaluateBatch(ConstContextPtr<word> context, BatchBasis<word> &basis,
                                   const Evk &mult_key) const {
  for (const auto &[degree, eval] : basis_eval_) {
    int l = SplitBaseDegree(degree), r = degree - l;
    ++basis.uses[l];
    ++basis.uses[r];
    if (chebyshev_ && l != r) ++basis.uses[l - r];
  }
  for (const auto &[degree, eval] : basis_eval_) {
    int l = SplitBaseDegree(degree), r = degree - l;
    auto left = basis.AtLevel(context, l, eval.x_level_);
    auto right = basis.AtLevel(context, r, eval.y_level_);
    std::vector<const Ct *> sub;
    if (chebyshev_ && l != r) sub = basis.AtLevel(context, l - r, eval.z_level_);
    std::vector<Ct> products(left.size());
    std::vector<Ct *> dst;
    for (auto &ct : products) dst.push_back(&ct);
    eval.EvaluateBatch(context, dst, left, right, sub, mult_key);
    basis.Release(l);
    basis.Release(r);
    if (!sub.empty()) basis.Release(l - r);
    for (size_t k = 0; k < products.size(); ++k)
      basis.lanes[k].try_emplace(degree, std::move(products[k]));
  }
}

template <typename word>
void BasisMap<word>::PlainEvaluate(std::map<int, double> &res) const {
  AssertTrue(!basis_eval_.empty(), "BasisMap: basis_eval_ is empty.");
  for (const auto &[base_degree, eval] : basis_eval_) {
    int left_degree = SplitBaseDegree(base_degree);
    int right_degree = base_degree - left_degree;
    int sub_degree = Abs(left_degree - right_degree);
    res.try_emplace(base_degree, 0);
    double left = res.at(left_degree);
    double right = res.at(right_degree);
    res[base_degree] = left * right * (chebyshev_ ? 2 : 1);
    if (chebyshev_) {
      double sub = res.at(sub_degree);
      res[base_degree] -= sub;
    }
  }
}

// ----------------------------------------------------------

// ------------------------ EvalPolyNode ------------------------

template <typename word>
EvalPolyNode<word>::EvalPolyNode(const std::vector<double> &coefficients,
                                 int level_margin, int baby_threshold,
                                 bool chebyshev)
    : coefficients_{coefficients} {
  int degree = coefficients.size() - 1;

  int level_consumed_for_leaf_evaluation = Log2Ceil(degree) + 1;
  // Leaf creation
  if (degree < baby_threshold &&
      level_consumed_for_leaf_evaluation <= level_margin) {
    // Place holder for leaf constants;
    for (int i = 0; i <= degree; i++) {
      if (coefficients[i] != 0) {
        leaf_constants_.try_emplace(i);
      }
    }
    return;
  }

  // Recursive creation
  split_degree_ = 1 << Log2Floor(degree);

  std::vector<double> low_coefficients(coefficients.begin(),
                                       coefficients.begin() + split_degree_);
  std::vector<double> high_coefficients(coefficients.begin() + split_degree_,
                                        coefficients.end());
  if (chebyshev) {
    int high_size = high_coefficients.size();
    for (int i = 1; i < high_size; i++) {
      low_coefficients[split_degree_ - i] -= high_coefficients[i];
      high_coefficients[i] *= 2;
    }
  }
  TrimTrailingZeros(low_coefficients);
  TrimTrailingZeros(high_coefficients);
  AssertFalse(high_coefficients.empty(),
              "Something went wrong during EvalPolyNode creation");

  // It is possible that low_coefficients are just a constant or 0
  // It is possible that high_coefficients are just a constant (but not 0)
  is_low_zero_ = low_coefficients.empty();
  is_low_constant_ = (low_coefficients.size() <= 1);
  is_high_constant_ = (high_coefficients.size() == 1);

  if (!is_low_constant_) {
    low_ = std::make_shared<EvalPolyNode<word>>(low_coefficients, level_margin,
                                                baby_threshold, chebyshev);
  }
  if (!is_high_constant_) {
    high_ = std::make_shared<EvalPolyNode<word>>(
        high_coefficients, level_margin - 1, baby_threshold, chebyshev);
  }
}

template <typename word>
bool EvalPolyNode<word>::IsLeaf() const {
  return high_ == nullptr && (!is_high_constant_);
}

template <typename word>
void EvalPolyNode<word>::CheckRequiredBasis(
    std::set<int> &required_bases) const {
  for (auto it = leaf_constants_.begin(); it != leaf_constants_.end(); it++) {
    required_bases.insert(it->first);
  }
  if (low_ != nullptr) low_->CheckRequiredBasis(required_bases);
  if (high_ != nullptr) high_->CheckRequiredBasis(required_bases);
  required_bases.insert(split_degree_);
}

template <typename word>
void EvalPolyNode<word>::Compile(ConstContextPtr<word> context,
                                 const BasisMap<word> &basis_eval,
                                 int target_level, double target_scale,
                                 bool do_rescale /*= true*/) {
  target_level_ = target_level;
  do_rescale_ = do_rescale;
  // The order of compilation
  int working_level = target_level;
  double working_scale = target_scale;
  if (do_rescale) {
    working_level = target_level + 1;
    working_scale =
        target_scale * context->param_.GetRescalePrimeProd(working_level);
  }

  if (is_low_constant_ && (!is_low_zero_)) {
    context->encoder_.EncodeConstant(low_constant_, working_level,
                                     working_scale, coefficients_[0]);
  } else if (low_ != nullptr) {
    // Low parts target higher scale (lazy rescaling)
    low_->Compile(context, basis_eval, working_level, working_scale, false);
  }
  if (is_high_constant_ || high_ != nullptr) {
    auto [_, split_scale] = basis_eval.GetBaseLevelAndScale(split_degree_);
    double high_scale = working_scale / split_scale;
    if (is_high_constant_) {
      context->encoder_.EncodeConstant(high_constant_, working_level,
                                       high_scale,
                                       coefficients_[split_degree_]);
    } else {
      high_->Compile(context, basis_eval, working_level, high_scale, true);
    }
  }

  // prepare leaf constants
  for (auto &[base_degree, constant] : leaf_constants_) {
    double value = coefficients_[base_degree];
    double scale = working_scale;
    if (base_degree != 0) {
      auto [_, base_scale] = basis_eval.GetBaseLevelAndScale(base_degree);
      scale /= base_scale;
    }
    context->encoder_.EncodeConstant(constant, working_level, scale, value);
  }
}

template <typename word>
void EvalPolyNode<word>::Evaluate(ConstContextPtr<word> context, Ct &res,
                                  std::map<int, MLCt> &basis,
                                  const Evk &mult_key) const {
  if (IsLeaf()) {
    // Evaluate is not for in-place operations
    EvaluateLeaf(context, res, basis, mult_key, false);
  } else {
    EvaluateMiddleNode(context, res, basis, mult_key);
  }
}

template <typename word>
void EvalPolyNode<word>::EvaluateMiddleNode(ConstContextPtr<word> context,
                                            Ct &res, std::map<int, MLCt> &basis,
                                            const Evk &mult_key) const {
  Ct tmp;
  Ct *accum = &res;
  int working_level = target_level_;
  if (do_rescale_) {
    working_level += 1;
    accum = &tmp;
  }
  AssertTrue(high_ != nullptr || is_high_constant_,
             "This is not a middle node");
  MLCt &ml_split = basis.at(split_degree_);
  int ml_split_level = ml_split.GetMaxLevel();
  while (!context->IsMultUnsafeCompatible(ml_split_level, working_level)) {
    ml_split_level -= 1;
  }
  context->AddLowerLevelsUntil(ml_split, ml_split_level);
  const Ct &split = ml_split.AtLevel(ml_split_level);

  if (high_ != nullptr) {
    high_->Evaluate(context, *accum, basis, mult_key);
    context->MultUnsafe(*accum, *accum, split, working_level);
  } else if (is_high_constant_) {
    context->MultUnsafe(*accum, split, high_constant_, working_level);
  } else {
    Fail("Something went wrong during middle node evaluation");
  }

  if (low_ != nullptr) {
    if (low_->IsLeaf()) {
      // This will perform inplace mad addition to accum (optimized)
      low_->EvaluateLeaf(context, *accum, basis, mult_key, true);
    } else {
      Ct tmp2;
      low_->Evaluate(context, tmp2, basis, mult_key);
      context->Add(*accum, *accum, tmp2);
    }
  } else if (is_low_constant_ && (!is_low_zero_)) {
    context->Add(*accum, *accum, low_constant_);
  }
  if (do_rescale_) {
    if (accum->HasRx()) {
      context->RelinearizeRescale(res, *accum, mult_key);
    } else {
      context->Rescale(res, *accum);
    }
  }
}

template <typename word>
void EvalPolyNode<word>::EvaluateLeaf(ConstContextPtr<word> context, Ct &res,
                                      std::map<int, MLCt> &basis,
                                      const Evk &mult_key, bool inplace) const {
  AssertFalse(do_rescale_ && inplace,
              "Rescale and inplace EvaluateLeaf is not compatible");
  AssertTrue(IsLeaf() && !leaf_constants_.empty(),
             "This is not a leaf node or leaf constants are not available.");

  Ct tmp;
  Ct *accum = do_rescale_ ? &tmp : &res;
  AccumulateLeaf(context, *accum, basis, inplace);
  if (do_rescale_) {
    context->Rescale(res, *accum);
  }
}

template <typename word>
void EvalPolyNode<word>::AccumulateLeaf(ConstContextPtr<word> context, Ct &accum,
                                        std::map<int, MLCt> &basis, bool inplace) const {
  int working_level = target_level_ + do_rescale_;
  NPInfo np = context->param_.LevelToNP(working_level);
  std::vector<std::vector<DvConstView<word>>> ct_srcs;
  std::vector<DvConstView<word>> const_srcs;

  double scale = 0;
  int num_slots = 0;
  bool zero_const = false;
  for (const auto &[base_degree, constant] : leaf_constants_) {
    if (base_degree == 0) {
      zero_const = true;
      if (scale == 0) {
        scale = constant.GetScale();
      }
      // do nothing
    } else {
      MLCt &ml_ct = basis.at(base_degree);
      int ml_ct_level = ml_ct.GetMaxLevel();
      while (!context->IsMultUnsafeCompatible(ml_ct_level, working_level)) {
        ml_ct_level -= 1;
      }
      context->AddLowerLevelsUntil(ml_ct, ml_ct_level);
      const Ct &ct = ml_ct.AtLevel(ml_ct_level);
      int ter_diff = ct.GetNP().num_ter_ - np.num_ter_;
      AssertTrue(ter_diff >= 0, "Leaf evaluation level mismatch");
      ct_srcs.push_back(ct.ConstViewVector(ter_diff));
      const_srcs.push_back(constant.ConstView());
      num_slots = Max(num_slots, ct.GetNumSlots());
      if (scale == 0) {
        scale = ct.GetScale() * constant.GetScale();
      } else {
        context->AssertSameScale(scale, ct.GetScale() * constant.GetScale());
      }
    }
  }

  if (inplace) {
    AssertTrue(accum.GetNP() == np, "Leaf evaluation level mismatch");
    context->AssertSameScale(scale, accum.GetScale());
    accum.SetNumSlots(Max(num_slots, accum.GetNumSlots()));
    ct_srcs.push_back(accum.ConstViewVector(0, true));
  } else {
    accum.RemoveRx();
    accum.ModifyNP(np);
    accum.SetScale(scale);
    accum.SetNumSlots(num_slots);
  }
  std::vector<DvView<word>> dst = accum.ViewVector(0, true);
  if (!const_srcs.empty()) {
    DvConstView<word> c0_view =
        zero_const ? leaf_constants_.at(0).ConstView()
                   : DvConstView<word>(nullptr, 0);
    context->elem_handler_.CAccum(dst, np, ct_srcs, const_srcs,
                                  zero_const ? &c0_view : nullptr);
  } else if (zero_const) {
    context->Add(accum, accum, leaf_constants_.at(0));
  }

}

template <typename word>
void EvalPolyNode<word>::CountBasisUses(std::map<int, int> &uses) const {
  if (!IsLeaf()) ++uses[split_degree_];
  for (const auto &[degree, constant] : leaf_constants_)
    if (degree) ++uses[degree];
  if (high_) high_->CountBasisUses(uses);
  if (low_) low_->CountBasisUses(uses);
}

template <typename word>
void EvalPolyNode<word>::EvaluateBatch(ConstContextPtr<word> context, std::vector<Ct *> res,
                                       BatchBasis<word> &basis, const Evk &mult_key,
                                       bool inplace) const {
  const size_t count = res.size();
  const int working_level = target_level_ + do_rescale_;
  std::vector<Ct> tmp(do_rescale_ ? count : 0);
  auto accum = res;
  if (do_rescale_)
    for (size_t i = 0; i < count; ++i) accum[i] = &tmp[i];

  auto compatible_basis = [&](int degree) {
    int level = basis.lanes.front().at(degree).GetMaxLevel();
    while (!context->IsMultUnsafeCompatible(level, working_level)) --level;
    return basis.AtLevel(context, degree, level);
  };
  if (IsLeaf()) {
    const NPInfo np = context->param_.LevelToNP(working_level);
    std::vector<std::vector<const Ct *>> basis_by_term;
    std::vector<DvConstView<word>> const_srcs;
    bool zero_const = false;
    double scale = 0;
    for (const auto &[degree, constant] : leaf_constants_) {
      if (degree == 0) {
        zero_const = true;
        if (scale == 0) scale = constant.GetScale();
      } else {
        auto lane_cts = compatible_basis(degree);
        if (scale == 0) {
          scale = lane_cts.front()->GetScale() * constant.GetScale();
        } else {
          context->AssertSameScale(scale,
                                   lane_cts.front()->GetScale() * constant.GetScale());
        }
        basis_by_term.push_back(std::move(lane_cts));
        const_srcs.push_back(constant.ConstView());
      }
    }
    if (!const_srcs.empty() && count >= 2 && np.num_aux_ == 0 &&
        const_srcs.size() <= 8) {
      std::vector<std::vector<DvView<word>>> dst_views(count);
      std::vector<std::vector<std::vector<DvConstView<word>>>> ct_srcs(count);
      for (size_t i = 0; i < count; ++i) {
        int num_slots = 0;
        ct_srcs[i].reserve(basis_by_term.size());
        for (size_t t = 0; t < basis_by_term.size(); ++t) {
          const Ct &ct = *basis_by_term[t][i];
          const int ter_diff = ct.GetNP().num_ter_ - np.num_ter_;
          AssertTrue(ter_diff >= 0, "Leaf evaluation level mismatch");
          ct_srcs[i].push_back(ct.ConstViewVector(ter_diff));
          num_slots = Max(num_slots, ct.GetNumSlots());
        }
        if (inplace) {
          AssertTrue(accum[i]->GetNP() == np, "Leaf evaluation level mismatch");
          context->AssertSameScale(scale, accum[i]->GetScale());
          accum[i]->SetNumSlots(Max(num_slots, accum[i]->GetNumSlots()));
        } else {
          accum[i]->RemoveRx();
          accum[i]->ModifyNP(np);
          accum[i]->SetScale(scale);
          accum[i]->SetNumSlots(num_slots);
        }
        dst_views[i] = accum[i]->ViewVector(0, true);
      }
      DvConstView<word> c0_view =
          zero_const ? leaf_constants_.at(0).ConstView()
                     : DvConstView<word>(nullptr, 0);
      context->elem_handler_.CAccumBatch(
          dst_views, np, ct_srcs, const_srcs, inplace,
          zero_const ? &c0_view : nullptr);
    } else {
      for (size_t i = 0; i < count; ++i)
        AccumulateLeaf(context, *accum[i], basis.lanes[i], inplace);
    }
    for (const auto &[degree, constant] : leaf_constants_)
      if (degree) basis.Release(degree);
  } else {
    if (high_) high_->EvaluateBatch(context, accum, basis, mult_key);
    auto split = compatible_basis(split_degree_);
    const NPInfo np = context->param_.LevelToNP(working_level);
    if (high_) {
      std::vector<Ct> products(count);
      std::vector<std::vector<DvView<word>>> dst(count);
      std::vector<std::vector<DvConstView<word>>> lhs(count), rhs(count);
      for (size_t i = 0; i < count; ++i) {
        auto &p = products[i];
        p.ModifyNP(np);
        p.PrepareRx();
        p.SetNumSlots(Max(accum[i]->GetNumSlots(), split[i]->GetNumSlots()));
        p.SetScale(accum[i]->GetScale() * split[i]->GetScale());
        dst[i] = p.ViewVector();
        lhs[i] = accum[i]->ConstViewVector(accum[i]->GetNP().num_ter_ - np.num_ter_, true);
        rhs[i] = split[i]->ConstViewVector(split[i]->GetNP().num_ter_ - np.num_ter_, true);
      }
      context->elem_handler_.TensorBatch(dst, np, lhs, rhs);
      for (size_t i = 0; i < count; ++i) *accum[i] = std::move(products[i]);
    } else {
      std::vector<std::vector<DvView<word>>> dst(count);
      std::vector<std::vector<DvConstView<word>>> src_v(count);
      const int c_front = high_constant_.GetNP().num_ter_ - np.num_ter_;
      for (size_t i = 0; i < count; ++i) {
        accum[i]->RemoveRx();
        accum[i]->ModifyNP(np);
        accum[i]->SetNumSlots(split[i]->GetNumSlots());
        accum[i]->SetScale(split[i]->GetScale() * high_constant_.GetScale());
        dst[i] = accum[i]->ViewVector();
        src_v[i] = split[i]->ConstViewVector(
            split[i]->GetNP().num_ter_ - np.num_ter_, true);
      }
      context->elem_handler_.MultConstBatch(dst, np, src_v,
                                            high_constant_.ConstView(c_front));
    }
    basis.Release(split_degree_);
    if (low_ && low_->IsLeaf()) {
      low_->EvaluateBatch(context, accum, basis, mult_key, true);
    } else if (low_) {
      std::vector<Ct> low_values(count);
      std::vector<Ct *> dst;
      for (auto &ct : low_values) dst.push_back(&ct);
      low_->EvaluateBatch(context, dst, basis, mult_key);
      bool any_rx = false;
      for (size_t i = 0; i < count; ++i) {
        if (accum[i]->HasRx() || low_values[i].HasRx()) {
          any_rx = true;
          break;
        }
      }
      if (any_rx) {
        for (size_t i = 0; i < count; ++i) {
          context->Add(*accum[i], *accum[i], low_values[i]);
        }
      } else {
        std::vector<std::vector<DvView<word>>> dst_v(count);
        std::vector<std::vector<DvConstView<word>>> lhs_v(count), rhs_v(count);
        for (size_t i = 0; i < count; ++i) {
          AssertSameNP(*accum[i], low_values[i]);
          context->AssertSameScale(*accum[i], low_values[i]);
          accum[i]->SetNumSlots(
              Max(accum[i]->GetNumSlots(), low_values[i].GetNumSlots()));
          dst_v[i] = accum[i]->ViewVector(0, true);
          lhs_v[i] = accum[i]->ConstViewVector(0, true);
          rhs_v[i] = low_values[i].ConstViewVector(0, true);
        }
        context->elem_handler_.AddBatch(dst_v, np, lhs_v, rhs_v);
      }
    } else if (!is_low_zero_) {
      std::vector<std::vector<DvView<word>>> dst_v(count);
      std::vector<std::vector<DvConstView<word>>> src_v(count);
      for (size_t i = 0; i < count; ++i) {
        AssertSameNP(*accum[i], low_constant_);
        context->AssertSameScale(*accum[i], low_constant_);
        dst_v[i] = accum[i]->ViewVector(0, true);
        src_v[i] = accum[i]->ConstViewVector(0, true);
      }
      context->elem_handler_.AddConstBatch(dst_v, np, src_v,
                                           low_constant_.ConstView());
    }
  }
  if (do_rescale_) {
    std::vector<const Ct *> src(accum.begin(), accum.end());
    if (src.front()->HasRx()) context->RelinearizeRescaleBatch(res, src, mult_key);
    else context->RescaleBatch(res, src);
  }
}

template <typename word>
double EvalPolyNode<word>::PlainEvaluate(std::map<int, double> &basis) const {
  if (IsLeaf()) {
    double accum = 0;
    for (const auto &[base_degree, constant] : leaf_constants_) {
      accum += basis[base_degree] * coefficients_[base_degree];
    }
    return accum;
  } else {
    double split = basis[split_degree_];
    double high_value = (is_high_constant_) ? coefficients_[split_degree_]
                                            : high_->PlainEvaluate(basis);
    double low_value = 0;
    if (!is_low_zero_)
      low_value =
          (is_low_constant_) ? coefficients_[0] : low_->PlainEvaluate(basis);
    return low_value + high_value * split;
  }
}

// --------------------------------------------------------------

// ------------------------ EvalPoly ------------------------

template <typename word>
EvalPoly<word>::EvalPoly(const std::vector<double> &coefficients,
                         int input_level, double input_scale,
                         double target_scale, bool chebyshev)
    : coefficients_{coefficients},
      type_{DetermineType()},
      chebyshev_{chebyshev},
      input_level_{input_level},
      input_scale_{input_scale},
      target_scale_{target_scale},
      basis_map_{std::make_shared<BasisMap<word>>(input_level, input_scale,
                                                  type_, chebyshev)} {}

template <typename word>
EvalPolyType EvalPoly<word>::DetermineType() {
  TrimTrailingZeros(coefficients_);
  AssertTrue(GetPolyDegree() >= 2,
             "Use EvalPoly for at least >= 2 degree poly.");
  int degree = GetPolyDegree();
  bool odd_flag = true;
  bool even_flag = true;
  for (int i = 0; i <= degree; i += 2) {
    // if there is a non-zero even term, it is not odd
    if (coefficients_[i] != 0) {
      odd_flag = false;
    }
  }
  for (int i = 1; i <= degree; i += 2) {
    // if there is a non-zero odd term, it is not even
    if (coefficients_[i] != 0) {
      even_flag = false;
    }
  }
  AssertTrue(!(even_flag && odd_flag), "Invalid polynomial type.");
  EvalPolyType type;
  if (even_flag) {
    type = EvalPolyType::kEven;
  } else if (odd_flag) {
    type = EvalPolyType::kOdd;
  } else {
    type = EvalPolyType::kNormal;
  }
  return type;
}

template <typename word>
int EvalPoly<word>::GetPolyDegree() const {
  return coefficients_.size() - 1;
}

template <typename word>
void EvalPoly<word>::ConvertToChebyshevBasis() {
  if (chebyshev_) return;
  PreparePlainChebyshevBasis();

  std::vector<double> old_coefficients = std::move(coefficients_);
  std::vector<double> new_coefficients(GetPolyDegree() + 1, 0);
  for (int i = 0; i <= GetPolyDegree(); i++) {
    auto &cheby_base = plain_chebyshev_basis_[i];
    double quotient = old_coefficients[i] / cheby_base.back();
    new_coefficients[i] = quotient;

    std::vector<double> temp;
    MultiplyPolynomial(temp, cheby_base, quotient);
    SubPolynomial(old_coefficients, old_coefficients, temp);
  }
  coefficients_ = std::move(new_coefficients);
  TrimTrailingZeros(coefficients_);
  type_ = DetermineType();
  chebyshev_ = true;
}

template <typename word>
void EvalPoly<word>::ConvertToNormalBasis() {
  if (!chebyshev_) return;
  PreparePlainChebyshevBasis();
  std::vector<double> new_coefficients(GetPolyDegree() + 1, 0);
  for (int i = 0; i <= GetPolyDegree(); i++) {
    std::vector<double> temp;
    MultiplyPolynomial(temp, plain_chebyshev_basis_[i], coefficients_[i]);
    AddPolynomial(new_coefficients, new_coefficients, temp);
  }
  coefficients_ = std::move(new_coefficients);
  TrimTrailingZeros(coefficients_);
  type_ = DetermineType();
  chebyshev_ = false;
}

template <typename word>
void EvalPoly<word>::PreparePlainChebyshevBasis() {
  while (plain_chebyshev_basis_.size() < coefficients_.size()) {
    int new_degree = plain_chebyshev_basis_.size();
    plain_chebyshev_basis_.emplace_back(new_degree + 1);
    if (new_degree == 0) {
      plain_chebyshev_basis_[new_degree][0] = 1;
    } else if (new_degree == 1) {
      plain_chebyshev_basis_[new_degree][0] = 0;
      plain_chebyshev_basis_[new_degree][1] = 1;
    } else {
      // T_n(x) = 2xT_(n-1)(x) - T_(n-2)(x)
      MultiplyPolynomial(plain_chebyshev_basis_[new_degree],
                         plain_chebyshev_basis_[new_degree - 1],
                         plain_chebyshev_basis_[1]);
      MultiplyPolynomial(plain_chebyshev_basis_[new_degree],
                         plain_chebyshev_basis_[new_degree], 2);
      SubPolynomial(plain_chebyshev_basis_[new_degree],
                    plain_chebyshev_basis_[new_degree],
                    plain_chebyshev_basis_[new_degree - 2]);
    }
  }
}

template <typename word>
void EvalPoly<word>::Compile(ConstContextPtr<word> context) {
  // Construct main evaluation tree
  int level_consumption = Log2Ceil(GetPolyDegree() + 1);
  int baby_threshold = 1 << DivCeil(level_consumption, 2);

  tree_root_ = std::make_shared<EvalPolyNode<word>>(
      coefficients_, level_consumption, baby_threshold, chebyshev_);

  // Construct basis evaluation sequences
  std::set<int> required_base_degrees;
  tree_root_->CheckRequiredBasis(required_base_degrees);

  for (int deg : required_base_degrees) {
    if (deg == 0 || deg == 1) continue;
    basis_map_->AddBase(context, deg);
  }

  // Actual compilation of the tree
  int target_level = input_level_ - level_consumption;
  target_level_ = target_level;
  tree_root_->Compile(context, *basis_map_, target_level, target_scale_);
}

template <typename word>
struct EvalPoly<word>::PolyGraphCache {
  static constexpr size_t kMaxBatch = 8;

  struct Key {
    int batch_size = 0;
    int num_slots = 0;
    int input_level = 0;
    int target_level = 0;
    bool chebyshev = false;
    uint64_t input_scale_bits = 0;
    uint64_t target_scale_bits = 0;
    uint64_t evk_fingerprint = 0;
    std::vector<uint64_t> coeff_bits;

    bool operator==(const Key &o) const {
      return batch_size == o.batch_size && num_slots == o.num_slots &&
             input_level == o.input_level && target_level == o.target_level &&
             chebyshev == o.chebyshev &&
             input_scale_bits == o.input_scale_bits &&
             target_scale_bits == o.target_scale_bits &&
             evk_fingerprint == o.evk_fingerprint &&
             coeff_bits == o.coeff_bits;
    }
    bool operator<(const Key &o) const {
      if (batch_size != o.batch_size) return batch_size < o.batch_size;
      if (num_slots != o.num_slots) return num_slots < o.num_slots;
      if (input_level != o.input_level) return input_level < o.input_level;
      if (target_level != o.target_level) return target_level < o.target_level;
      if (chebyshev != o.chebyshev) return chebyshev < o.chebyshev;
      if (input_scale_bits != o.input_scale_bits)
        return input_scale_bits < o.input_scale_bits;
      if (target_scale_bits != o.target_scale_bits)
        return target_scale_bits < o.target_scale_bits;
      if (evk_fingerprint != o.evk_fingerprint)
        return evk_fingerprint < o.evk_fingerprint;
      return coeff_bits < o.coeff_bits;
    }
  };

  struct Entry {
    Key key;
    cudaGraphExec_t exec = nullptr;
    // Pin BasisMap and EvalPolyNode so baked constant device pointers remain
    // valid even after shim::clear_poly_cache() destroys the EvalPoly wrapper.
    std::shared_ptr<BasisMap<word>> pinned_basis;
    std::shared_ptr<EvalPolyNode<word>> pinned_root;
    NPInfo in_np{0, 0, 0};
    NPInfo out_np{0, 0, 0};
    size_t in_bytes = 0;
    size_t out_bytes = 0;
    ~Entry() {
      if (exec != nullptr) {
        (void)cudaGraphExecDestroy(exec);
        exec = nullptr;
      }
      pinned_root.reset();
      pinned_basis.reset();
    }
  };

  cudaStream_t stream = nullptr;
  cudaEvent_t ready_event = nullptr;
  cudaEvent_t in_copied_event = nullptr;
  cudaEvent_t res_ready_event = nullptr;
  cudaEvent_t done_event = nullptr;
  // Single shared fixed-address in-place staging buffer across all cached
  // EvalPoly graphs (capacity = max_level_ Q limbs; in_bytes > out_bytes).
  std::vector<Ciphertext<word>> stage_buf;
  std::array<word *, kMaxBatch> stage_bx_ptr{};
  std::array<word *, kMaxBatch> stage_ax_ptr{};
  int stage_cap_primes = 0;
  std::vector<std::unique_ptr<Entry>> entries;
  std::map<Key, int> seen_calls;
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

  bool EnsureStageBuffers(ConstContextPtr<word> context) {
    if (!stage_buf.empty()) return true;
    const NPInfo max_q_np = context->param_.LevelToNP(context->param_.max_level_);
    stage_cap_primes = max_q_np.GetNumTotal();
    stage_buf.resize(kMaxBatch);
    for (size_t i = 0; i < kMaxBatch; ++i) {
      stage_buf[i].RemoveRx();
      stage_buf[i].ModifyNP(max_q_np);
      stage_bx_ptr[i] = stage_buf[i].BxView().data();
      stage_ax_ptr[i] = stage_buf[i].AxView().data();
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
    stage_buf.clear();
    stage_bx_ptr.fill(nullptr);
    stage_ax_ptr.fill(nullptr);
    stage_cap_primes = 0;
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

  ~PolyGraphCache() { DestroyResources(); }
};

template <typename word>
EvalPoly<word>::EvalPoly(EvalPoly &&) noexcept = default;

template <typename word>
EvalPoly<word>::~EvalPoly() = default;

template <typename word>
void EvalPoly<word>::ClearGraphCache() const {
  if (graph_cache_) {
    graph_cache_->ClearEntries();
  }
}

template <typename word>
void EvalPoly<word>::EvaluateImpl(ConstContextPtr<word> context, Ct &res,
                                  const Ct &input, const Evk &mult_key) const {
  std::map<int, MLCt> basis;
  // To prevent problems in in-place operations and also to simplify the code
  Ct input_tmp;
  context->Copy(input_tmp, input);
  basis.try_emplace(1, std::move(input_tmp));

  basis_map_->Evaluate(context, basis, mult_key);
  tree_root_->Evaluate(context, res, basis, mult_key);
  // To avoid double calculation errors, manually set target scale
  context->AssertSameScale(res, target_scale_);
  res.SetScale(target_scale_);
}

template <typename word>
void EvalPoly<word>::EvaluateBatchImpl(ConstContextPtr<word> context,
                                       const std::vector<Ct *> &res,
                                       const std::vector<const Ct *> &inputs,
                                       const Evk &mult_key) const {
  BatchBasis<word> basis;
  basis.lanes.resize(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    Ct copy;
    context->Copy(copy, *inputs[i]);
    basis.lanes[i].try_emplace(1, std::move(copy));
  }
  tree_root_->CountBasisUses(basis.uses);
  basis_map_->EvaluateBatch(context, basis, mult_key);
  tree_root_->EvaluateBatch(context, res, basis, mult_key);
  for (auto *ct : res) {
    context->AssertSameScale(*ct, target_scale_);
    ct->SetScale(target_scale_);
  }
}

template <typename word>
bool EvalPoly<word>::TryEvaluateWithGraph(
    ConstContextPtr<word> context, const std::vector<Ct *> &res,
    const std::vector<const Ct *> &inputs, const Evk &mult_key) const {
  if constexpr (!std::is_same_v<word, uint32_t>) {
    return false;
  } else {
    const size_t max_entries = PolyGraphMaxEntries();
    const int max_deg = PolyGraphMaxDegree();
    if (max_entries == 0 || (max_deg > 0 && GetPolyDegree() > max_deg) ||
        UseActiveStream() || !R1CudaGraphPolyEnabled() ||
        inputs.empty() || inputs.size() > PolyGraphCache::kMaxBatch) {
      return false;
    }
    const int num_slots = inputs[0]->GetNumSlots();
    const NPInfo in_np = context->param_.LevelToNP(input_level_);
    const NPInfo out_np = context->param_.LevelToNP(target_level_);
    if (out_np.GetNumTotal() > in_np.GetNumTotal()) {
      return false;
    }
    for (const Ct *in : inputs) {
      if (in->GetNumSlots() != num_slots || !(in->GetNP() == in_np) ||
          in->HasRx()) {
        return false;
      }
    }

    if (!context->shared_poly_graph_cache_) {
      context->shared_poly_graph_cache_ = std::make_shared<PolyGraphCache>();
    }
    auto *cache_ptr =
        static_cast<PolyGraphCache *>(context->shared_poly_graph_cache_.get());
    auto &cache = *cache_ptr;
    if (!cache.EnsureInitialized()) return false;
    if (!cache.EnsureStageBuffers(context)) return false;
    if (in_np.GetNumTotal() > cache.stage_cap_primes) return false;

    context->MaybePromoteHotEvk(mult_key, /*priority=*/true);
    typename PolyGraphCache::Key key;
    key.batch_size = static_cast<int>(inputs.size());
    key.num_slots = num_slots;
    key.input_level = input_level_;
    key.target_level = target_level_;
    key.chebyshev = chebyshev_;
    key.input_scale_bits = PolyDoubleToBits(input_scale_);
    key.target_scale_bits = PolyDoubleToBits(target_scale_);
    key.evk_fingerprint = PolyFingerprintEvk(mult_key);
    key.coeff_bits.resize(coefficients_.size());
    for (size_t i = 0; i < coefficients_.size(); ++i) {
      key.coeff_bits[i] = PolyDoubleToBits(coefficients_[i]);
    }

    typename PolyGraphCache::Entry *hit = nullptr;
    for (auto it = cache.entries.begin(); it != cache.entries.end(); ++it) {
      if ((*it)->key == key) {
        hit = it->get();
        if (std::next(it) != cache.entries.end()) {
          std::rotate(it, std::next(it), cache.entries.end());
        }
        break;
      }
    }

    const int warmup = PolyGraphWarmupThreshold();
    if (hit == nullptr && cache.seen_calls[key]++ < warmup) {
      return false;
    }

    const size_t B = inputs.size();
    if (hit == nullptr) {
      while (cache.entries.size() >= max_entries) {
        (void)cudaStreamSynchronize(cache.stream);
        cache.entries.erase(cache.entries.begin());
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
          (void)cudaDeviceGraphMemTrim(device);
        }
      }
      auto entry = std::make_unique<typename PolyGraphCache::Entry>();
      entry->key = key;
      entry->pinned_basis = basis_map_;
      entry->pinned_root = tree_root_;
      entry->in_np = in_np;
      entry->out_np = out_np;
      entry->in_bytes = static_cast<size_t>(in_np.GetNumTotal()) *
                        context->param_.degree_ * sizeof(word);
      entry->out_bytes = static_cast<size_t>(out_np.GetNumTotal()) *
                         context->param_.degree_ * sizeof(word);

      // Ensure prior replay on cache.stream completes before re-configuring
      // shared stage_buf metadata for capture.
      (void)cudaStreamSynchronize(cache.stream);
      (void)cudaStreamSynchronize(cudaStreamLegacy);
      for (size_t i = 0; i < B; ++i) {
        cache.stage_buf[i].RemoveRx();
        cache.stage_buf[i].ModifyNP(in_np);
        cache.stage_buf[i].SetNumSlots(num_slots);
        cache.stage_buf[i].SetScale(input_scale_);
        AssertTrue(cache.stage_buf[i].BxView().data() == cache.stage_bx_ptr[i] &&
                       cache.stage_buf[i].AxView().data() == cache.stage_ax_ptr[i],
                   "PolyGraph: shared stage buffer pointer relocated");
      }

      cudaGraph_t graph = nullptr;
      bool ok = (cudaStreamBeginCapture(
                     cache.stream, cudaStreamCaptureModeThreadLocal) ==
                 cudaSuccess);
      if (ok) {
        {
          ScopedGraphCapture scope(cache.stream);
          try {
            std::vector<Ct> local_res(B);
            if (B == 1) {
              EvaluateImpl(context, local_res[0], cache.stage_buf[0], mult_key);
            } else {
              std::vector<Ct *> local_dst(B);
              std::vector<const Ct *> local_src(B);
              for (size_t i = 0; i < B; ++i) {
                local_dst[i] = &local_res[i];
                local_src[i] = &cache.stage_buf[i];
              }
              EvaluateBatchImpl(context, local_dst, local_src, mult_key);
            }
            for (size_t i = 0; i < B; ++i) {
              AssertTrue(local_res[i].GetNP() == out_np && !local_res[i].HasRx(),
                         "PolyGraph: unexpected output NP");
              if (cudaMemcpyAsync(cache.stage_bx_ptr[i],
                                  local_res[i].BxConstView().data(),
                                  entry->out_bytes, cudaMemcpyDeviceToDevice,
                                  cache.stream) != cudaSuccess ||
                  cudaMemcpyAsync(cache.stage_ax_ptr[i],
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
                         "[r1-graph] SharedPoly captured deg=%d B=%zu slots=%d "
                         "in_lvl=%d out_lvl=%d cache=%zu/%zu\n",
                         GetPolyDegree(), B, num_slots, input_level_,
                         target_level_, cache.entries.size(), max_entries);
          }
        } else {
          (void)cudaGetLastError();
          ok = false;
        }
      }
      if (!ok) {
        if (std::getenv("PRISMMOE_R1_GRAPH_TRACE") != nullptr) {
          std::fprintf(stderr,
                       "[r1-graph] SharedPoly capture failed; falling back to eager\n");
        }
        cache.disabled = true;
        return false;
      }
    }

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
        "PolyGraph: ready_event record failed");
    AssertTrue(
        cudaStreamWaitEvent(cache.stream, cache.ready_event, 0) == cudaSuccess,
        "PolyGraph: ready_event wait failed");
    for (size_t i = 0; i < B; ++i) {
      AssertTrue(cudaMemcpyAsync(cache.stage_bx_ptr[i],
                                 inputs[i]->BxConstView().data(), hit->in_bytes,
                                 cudaMemcpyDeviceToDevice,
                                 cache.stream) == cudaSuccess,
                 "PolyGraph: stage_in bx copy failed");
      AssertTrue(cudaMemcpyAsync(cache.stage_ax_ptr[i],
                                 inputs[i]->AxConstView().data(), hit->in_bytes,
                                 cudaMemcpyDeviceToDevice,
                                 cache.stream) == cudaSuccess,
                 "PolyGraph: stage_in ax copy failed");
    }
    if (any_alias) {
      AssertTrue(
          cudaEventRecord(cache.in_copied_event, cache.stream) == cudaSuccess,
          "PolyGraph: in_copied_event record failed");
      AssertTrue(cudaStreamWaitEvent(cudaStreamLegacy, cache.in_copied_event,
                                     0) == cudaSuccess,
                 "PolyGraph: in_copied_event wait failed");
    }
    AssertTrue(cudaGraphLaunch(hit->exec, cache.stream) == cudaSuccess,
               "PolyGraph: cudaGraphLaunch failed");

    for (size_t i = 0; i < B; ++i) {
      res[i]->RemoveRx();
      res[i]->ModifyNP(hit->out_np);
      res[i]->SetNumSlots(num_slots);
      res[i]->SetScale(target_scale_);
    }
    AssertTrue(
        cudaEventRecord(cache.res_ready_event, cudaStreamLegacy) == cudaSuccess,
        "PolyGraph: res_ready_event record failed");
    AssertTrue(cudaStreamWaitEvent(cache.stream, cache.res_ready_event, 0) ==
                   cudaSuccess,
               "PolyGraph: res_ready_event wait failed");
    for (size_t i = 0; i < B; ++i) {
      AssertTrue(cudaMemcpyAsync(res[i]->BxView().data(),
                                 cache.stage_bx_ptr[i],
                                 hit->out_bytes, cudaMemcpyDeviceToDevice,
                                 cache.stream) == cudaSuccess,
                 "PolyGraph: stage_out bx copy failed");
      AssertTrue(cudaMemcpyAsync(res[i]->AxView().data(),
                                 cache.stage_ax_ptr[i],
                                 hit->out_bytes, cudaMemcpyDeviceToDevice,
                                 cache.stream) == cudaSuccess,
                 "PolyGraph: stage_out ax copy failed");
    }
    AssertTrue(cudaEventRecord(cache.done_event, cache.stream) == cudaSuccess,
               "PolyGraph: done_event record failed");
    AssertTrue(
        cudaStreamWaitEvent(cudaStreamLegacy, cache.done_event, 0) == cudaSuccess,
        "PolyGraph: done_event wait failed");
    return true;
  }
}

template <typename word>
void EvalPoly<word>::Evaluate(ConstContextPtr<word> context, Ct &res,
                              const Ct &input, const Evk &mult_key) const {
  AssertTrue(tree_root_ != nullptr, "EvalPoly: not compiled.");
  NPInfo np = input.GetNP();
  AssertTrue(context->param_.NPToLevel(np) == input_level_,
             "EvalPoly: input level does not match the compiled level.");
  AssertTrue(np.num_aux_ == 0, "ModDown required before EvalPoly evaluation");
  AssertFalse(input.HasRx(),
              "Relinearization required before EvalPoly evaluation");
  context->AssertSameScale(input, input_scale_);

  std::vector<Ct *> res_vec{&res};
  std::vector<const Ct *> in_vec{&input};
  if (TryEvaluateWithGraph(context, res_vec, in_vec, mult_key)) {
    return;
  }
  EvaluateImpl(context, res, input, mult_key);
}

template <typename word>
void EvalPoly<word>::EvaluateBatch(ConstContextPtr<word> context,
                                   const std::vector<Ct *> &res,
                                   const std::vector<const Ct *> &inputs,
                                   const Evk &mult_key) const {
  AssertTrue(tree_root_ && inputs.size() == res.size() && !res.empty() && res.size() <= 8,
             "EvalPoly: invalid batch or uncompiled polynomial");
  if (inputs.size() == 1) {
    AssertTrue(inputs[0] && res[0], "EvalPoly: null batch entry");
    Evaluate(context, *res[0], *inputs[0], mult_key);
    return;
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    AssertTrue(inputs[i] && res[i], "EvalPoly: null batch entry");
    const auto &input = *inputs[i];
    AssertTrue(input.GetNP() == context->param_.LevelToNP(input_level_) && !input.HasRx(),
               "EvalPoly: incompatible batch input");
    context->AssertSameScale(input, input_scale_);
  }
  if (TryEvaluateWithGraph(context, res, inputs, mult_key)) {
    return;
  }
  EvaluateBatchImpl(context, res, inputs, mult_key);
}

template <typename word>
double EvalPoly<word>::PlainEvaluate(double input) const {
  AssertTrue(tree_root_ != nullptr, "EvalPoly: not compiled.");
  std::map<int, double> basis;
  basis.try_emplace(0, 1);
  basis.try_emplace(1, input);
  basis_map_->PlainEvaluate(basis);
  return tree_root_->PlainEvaluate(basis);
}

template class AXYPBZ<uint32_t>;
template class AXYPBZ<uint64_t>;

template class BasisMap<uint32_t>;
template class BasisMap<uint64_t>;

template class EvalPolyNode<uint32_t>;
template class EvalPolyNode<uint64_t>;

template class EvalPoly<uint32_t>;
template class EvalPoly<uint64_t>;

}  // namespace cheddar
