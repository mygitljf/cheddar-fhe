#pragma once

#define CHEDDAR_BOOT_EXECUTION_PLAN_V1 1
#define CHEDDAR_PAIRED_EVALMOD_V1 1

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cheddar {

struct BootFFTPhasePlan {
  int stages;
  int bs;
  int gs;
  // Includes the virtual alignment diagonal at the CtS/StC boundary.
  int effective_diagonals;
};

struct ResolvedBootExecutionPlan {
  std::vector<BootFFTPhasePlan> cts;
  std::vector<BootFFTPhasePlan> stc;
};

/** Immutable FFT scheduling input. Empty vectors preserve legacy choices.
 * CtS groups are in high-to-low stride order; StC groups are low-to-high.
 * Each group consumes one level. A zero BS entry selects the legacy heuristic;
 * every other entry must be in [1, effective_diagonals]. Non-power-of-two BS
 * and incomplete final giant steps are supported by LinearTransform.
 * This changes neither BootParameter nor the modulus chain.
 */
class BootExecutionPlan {
 public:
  BootExecutionPlan(std::vector<int> cts_groups = {},
                    std::vector<int> stc_groups = {},
                    std::vector<int> cts_bs = {},
                    std::vector<int> stc_bs = {},
                    bool pair_evalmod = false)
      : cts_groups_(std::move(cts_groups)),
        stc_groups_(std::move(stc_groups)),
        cts_bs_(std::move(cts_bs)), stc_bs_(std::move(stc_bs)),
        pair_evalmod_(pair_evalmod) {}

  bool HasFFTOverrides() const {
    return !cts_groups_.empty() || !stc_groups_.empty() ||
           !cts_bs_.empty() || !stc_bs_.empty();
  }

  bool PairEvalMod() const { return pair_evalmod_; }

  bool HasExplicitBS(bool cts, size_t phase_index) const {
    const auto &overrides = cts ? cts_bs_ : stc_bs_;
    return phase_index < overrides.size() && overrides[phase_index] > 0;
  }

  ResolvedBootExecutionPlan Resolve(int log_slots, int cts_levels,
                                    int stc_levels) const {
    // All shifts, matrix widths and rotation indices must fit signed int.
    if (log_slots < 1 || log_slots > 29)
      throw std::invalid_argument("BootExecutionPlan: invalid log slots");
    ResolvedBootExecutionPlan result;
    result.cts = ResolvePhases(log_slots, cts_levels, true, cts_groups_, cts_bs_);
    result.stc = ResolvePhases(log_slots, stc_levels, false, stc_groups_, stc_bs_);
    return result;
  }

 private:
  const std::vector<int> cts_groups_, stc_groups_, cts_bs_, stc_bs_;
  const bool pair_evalmod_;

  static int DefaultBS(int diagonals) {
    if (diagonals <= 4) return diagonals;
    if (diagonals <= 16) return 4;
    if (diagonals <= 64) return 8;
    int log_diagonals = 0;
    for (int value = diagonals - 1; value > 0; value >>= 1) ++log_diagonals;
    return 1 << ((log_diagonals + 1) / 2);
  }

  static std::vector<BootFFTPhasePlan> ResolvePhases(
      int log_slots, int levels, bool cts, const std::vector<int> &groups,
      const std::vector<int> &overrides) {
    const std::string prefix = cts ? "BootExecutionPlan CtS: " : "BootExecutionPlan StC: ";
    auto require = [&](bool valid, const char *message) {
      if (!valid) throw std::invalid_argument(prefix + message);
    };
    require(levels >= 2 && levels <= log_slots, "invalid phase count");
    require(groups.empty() || groups.size() == static_cast<size_t>(levels),
            "stage group count must match BootParameter");
    require(overrides.empty() || overrides.size() == static_cast<size_t>(levels),
            "BS override count must match BootParameter");
    std::vector<BootFFTPhasePlan> result;
    int left = log_slots;
    for (int i = 0; i < levels; ++i) {
      int stages = groups.empty()
                       ? ((cts && i == 0) ? (left + levels - 1) / levels
                                         : left / (levels - i))
                       : groups[i];
      require(stages > 0 && stages <= left, "groups must be positive and sum to log slots");
      left -= stages;
      // The end touching stride slots/2 has only 2^stages diagonals;
      // other groups have 2^(stages+1)-1, with one virtual boundary diagonal.
      bool high_end = cts ? i == 0 : i == levels - 1;
      bool boundary = cts ? i == levels - 1 : i == 0;
      int diagonals = high_end ? (1 << stages) : (1 << (stages + 1)) - 1;
      if (boundary) ++diagonals;
      int bs = overrides.empty() ? 0 : overrides[i];
      require(bs >= 0 && bs <= diagonals, "BS must be zero (automatic) or at most effective diagonals");
      if (bs == 0) bs = DefaultBS(diagonals);
      int gs = 1 + (diagonals - 1) / bs;
      result.push_back({stages, bs, gs, diagonals});
    }
    require(left == 0, "groups must sum to log slots");
    return result;
  }
};

}  // namespace cheddar
