#pragma once

#include <cstdint>

namespace cheddar {

// Compact host-side representation of a reproducible seeded EVK.
struct SeededKey {
  uint32_t words[8]{};
  bool enabled = false;
};

}  // namespace cheddar
