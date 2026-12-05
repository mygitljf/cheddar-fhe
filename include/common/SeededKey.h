#pragma once

#include <cstdint>
#include <cstdlib>

namespace cheddar {

// Compact host-side representation of a reproducible seeded EVK.
struct SeededKey {
  uint32_t words[8]{};
  bool enabled = false;
};

// Exact lossless warp-bitpacked bx storage for seeded uint32_t EVKs.
// Enabled by default when CHEDDAR_SEEDED_EVK=1 unless CHEDDAR_SEEDED_PACKED_EVK=0.
inline bool SeededPackedEvkEnabled() {
  const char *env = std::getenv("CHEDDAR_SEEDED_PACKED_EVK");
  return env == nullptr || std::atoi(env) != 0;
}

}  // namespace cheddar
