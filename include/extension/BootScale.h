#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "extension/BootParameter.h"

namespace cheddar {

// Rescale products are in evaluation order, highest level first. EvalMod
// requests the polynomial's target scale using the same squaring recurrence
// as its double-angle rounds, even though the polynomial uses a PS tree.
inline double SelectBootEvalModStartScale(
    const std::vector<double> &rescale_products, double target_end_scale,
    bool preserve_legacy) {
  if (rescale_products.empty() || !(target_end_scale > 0) ||
      !std::isfinite(target_end_scale))
    throw std::invalid_argument("Invalid bootstrap scale schedule");
  for (double product : rescale_products)
    if (!(product > 0) || !std::isfinite(product))
      throw std::invalid_argument("Invalid bootstrap rescale product");

  if (preserve_legacy) {
    const int exponent = static_cast<int>(std::log2(rescale_products.front()) + 0.5);
    if (exponent < 0 || exponent > 62)
      throw std::invalid_argument("Invalid legacy EvalMod scale");
    return std::ldexp(1.0, exponent);
  }

  // log2(S_next) = 2*log2(S) - log2(rescale_product). Reverse this
  // recurrence to avoid exponential amplification of first-prime rounding.
  double log_scale = std::log2(target_end_scale);
  for (auto it = rescale_products.rbegin(); it != rescale_products.rend(); ++it)
    log_scale = (log_scale + std::log2(*it)) / 2;
  const double scale = std::exp2(log_scale);
  if (!(scale > 0) || !std::isfinite(scale))
    throw std::invalid_argument("Unrepresentable EvalMod start scale");
  return scale;
}

// Shared by BootContext's FFT normalization and EvalMod's encoded constants.
// Keeping these callers on one selector is essential for message scaling.
template <typename ParameterType>
double GetBootEvalModStartScale(const ParameterType &param,
                                const BootParameter &boot_param) {
  std::vector<double> products;
  for (int i = 0; i < boot_param.GetNumEvalModLevels(); ++i)
    products.push_back(param.GetRescalePrimeProd(boot_param.GetEvalModStartLevel() - i));
  double target_end_scale = param.GetScale(
      boot_param.stc_first_ ? boot_param.GetEndLevel()
                            : boot_param.GetStCStartLevel());
  // The frozen 3/4 schedule otherwise ends EvalMod near 2^49. Keep the
  // polynomial and its eight levels, but target at least 2^58 internally.
  // BootContext uses this same selector to compensate both FFT constants.
  if (boot_param.max_level_ == 28 && boot_param.num_cts_levels_ == 3 &&
      boot_param.num_stc_levels_ == 4 && target_end_scale > 0 &&
      target_end_scale < std::ldexp(1.0, 58))
    target_end_scale = std::ldexp(1.0, 58);
  return SelectBootEvalModStartScale(
      products, target_end_scale,
      // Both allocations have validated legacy trajectories. In 5/2, lowering
      // the end target also lowers the penultimate scale by about 18 bits.
      (boot_param.num_cts_levels_ == 4 && boot_param.num_stc_levels_ == 3) ||
          (boot_param.num_cts_levels_ == 5 && boot_param.num_stc_levels_ == 2));
}

}  // namespace cheddar
