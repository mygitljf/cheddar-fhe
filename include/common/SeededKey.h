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
// Opt-in via CHEDDAR_SEEDED_PACKED_EVK=1 (saves ~6.7% bx VRAM / ~320 MiB on
// OLMoE 16L with differing_words=0; default OFF for 30-31b sec128 primes where
// dense __ldg is +8.5s faster end-to-end on RTX 4090).
inline bool SeededPackedEvkEnabled() {
  const char *env = std::getenv("CHEDDAR_SEEDED_PACKED_EVK");
  return env != nullptr && std::atoi(env) != 0;
}

// Hybrid Resident Hot-EVK Cache (INN-W2B-1A): materializes ax_ on GPU from the
// exact ChaCha12 seeded generator (differing_words=0) for hot EVKs up to a
// VRAM-safe budget (CHEDDAR_HOT_EVK_BUDGET_MB; 0 = pure seeded, unset = auto:
// 2800 MiB on 24GB GPUs, 8000 MiB on 48GB GPUs, 14000 MiB on >=60GB GPUs).
size_t HotEvkBudgetBytes();
size_t HotEvkMinFreeHeadroomBytes();
size_t HotEvkUsedBytes();
bool HotEvkTryReserveBytes(size_t bytes);
void HotEvkReleaseBytes(size_t bytes);

namespace seeded {

#if defined(__CUDACC__)
#define CHEDDAR_SEEDED_HD __host__ __device__ __forceinline__
#else
#define CHEDDAR_SEEDED_HD inline
#endif

// Perseus-style exact lossless bit-width for residues in [0, q - 1].
// Never truncates any prime (auto-selects exact bit-width in [1..32]).
CHEDDAR_SEEDED_HD uint32_t PrimeBitWidth(uint32_t q) {
  if (q <= 2u) return 1u;
  const uint32_t max_val = q - 1u;
#if defined(__CUDA_ARCH__)
  return 32u - static_cast<uint32_t>(__clz(static_cast<int>(max_val)));
#else
  return 32u - static_cast<uint32_t>(__builtin_clz(max_val));
#endif
}

// Single-word packed limb descriptor:
//   bits [0..5]  : exact bit-width bw in [1..32]
//   bits [6..31] : starting uint32_t word offset of limb in digit buffer
CHEDDAR_SEEDED_HD uint32_t EncodePackedMeta(uint32_t word_offset, uint32_t bw) {
  return (word_offset << 6) | (bw & 63u);
}

CHEDDAR_SEEDED_HD uint32_t DecodePackedOffset(uint32_t meta) {
  return meta >> 6;
}

CHEDDAR_SEEDED_HD uint32_t DecodePackedBw(uint32_t meta) {
  return meta & 63u;
}

// Host/device exact warp-slice packer (32 coefficients -> bw uint32_t words).
CHEDDAR_SEEDED_HD void PackWarpSlice32(uint32_t *dst_words,
                                       const uint32_t src_vals[32],
                                       uint32_t bw) {
  for (uint32_t w = 0; w < bw; ++w) {
    uint32_t out_w = 0u;
    const uint32_t bit_lo = w * 32u;
    const uint32_t bit_hi = bit_lo + 32u;
    uint32_t k = bit_lo / bw;
    while (k < 32u) {
      const uint32_t pos = k * bw;
      if (pos >= bit_hi) break;
      const uint32_t v = src_vals[k];
      if (pos < bit_lo) {
        out_w |= (v >> (bit_lo - pos));
      } else {
        out_w |= (v << (pos - bit_lo));
      }
      ++k;
    }
    dst_words[w] = out_w;
  }
}

// Host/CPU exact warp-slice unpacker matching UnpackBxWarpSlice bit-for-bit.
CHEDDAR_SEEDED_HD uint32_t UnpackWarpSlice32Scalar(const uint32_t *src_words,
                                                   uint32_t bw,
                                                   uint32_t lane) {
  const uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
  const uint32_t bit_pos = lane * bw;
  const uint32_t w_idx = bit_pos >> 5;
  const uint32_t b_off = bit_pos & 31u;
  const uint32_t lo = src_words[w_idx];
  const uint32_t hi = (w_idx + 1u < bw) ? src_words[w_idx + 1u] : 0u;
  const uint32_t shifted =
      (b_off == 0u) ? lo : ((lo >> b_off) | (hi << (32u - b_off)));
  return shifted & mask;
}

#undef CHEDDAR_SEEDED_HD

}  // namespace seeded

}  // namespace cheddar
