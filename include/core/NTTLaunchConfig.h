#pragma once

// Launch geometry for the radix-2 NTT kernels.  The degree-2^16 settings are
// deliberately compile-time knobs so benchmark builds can sweep them without
// changing the kernel implementation.
#if defined(CHEDDAR_NTT_ARCH_SM89) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890)
#define CHEDDAR_NTT_DEFAULT_FWD_P1_MERGE 4
#define CHEDDAR_NTT_DEFAULT_FWD_P2_MERGE 3
#define CHEDDAR_NTT_DEFAULT_INV_P1_MERGE 3
#define CHEDDAR_NTT_DEFAULT_INV_P2_MERGE 3
#define CHEDDAR_NTT_DEFAULT_FWD_P1_BATCH 4
#define CHEDDAR_NTT_DEFAULT_FWD_P2_BATCH 0
#define CHEDDAR_NTT_DEFAULT_INV_P1_BATCH 0
#define CHEDDAR_NTT_DEFAULT_INV_P2_BATCH 4
#else
// A100 sm_80 preset: stock (4,3,3,4,4,0,0,4) won the clean GPU-4 sweep
// (33.110 ms vs 33.433 ms for batch=3,3 and 33.795 ms for inv_p2_merge=3).
#define CHEDDAR_NTT_DEFAULT_FWD_P1_MERGE 4
#define CHEDDAR_NTT_DEFAULT_FWD_P2_MERGE 3
#define CHEDDAR_NTT_DEFAULT_INV_P1_MERGE 3
#define CHEDDAR_NTT_DEFAULT_INV_P2_MERGE 4
#define CHEDDAR_NTT_DEFAULT_FWD_P1_BATCH 4
#define CHEDDAR_NTT_DEFAULT_FWD_P2_BATCH 0
#define CHEDDAR_NTT_DEFAULT_INV_P1_BATCH 0
#define CHEDDAR_NTT_DEFAULT_INV_P2_BATCH 4
#endif
#ifndef CHEDDAR_NTT16_FWD_P1_MERGE
#define CHEDDAR_NTT16_FWD_P1_MERGE CHEDDAR_NTT_DEFAULT_FWD_P1_MERGE
#endif
#ifndef CHEDDAR_NTT16_FWD_P2_MERGE
#define CHEDDAR_NTT16_FWD_P2_MERGE CHEDDAR_NTT_DEFAULT_FWD_P2_MERGE
#endif
#ifndef CHEDDAR_NTT16_INV_P1_MERGE
#define CHEDDAR_NTT16_INV_P1_MERGE CHEDDAR_NTT_DEFAULT_INV_P1_MERGE
#endif
#ifndef CHEDDAR_NTT16_INV_P2_MERGE
#define CHEDDAR_NTT16_INV_P2_MERGE CHEDDAR_NTT_DEFAULT_INV_P2_MERGE
#endif
#ifndef CHEDDAR_NTT16_FWD_P1_BATCH
#define CHEDDAR_NTT16_FWD_P1_BATCH CHEDDAR_NTT_DEFAULT_FWD_P1_BATCH
#endif
#ifndef CHEDDAR_NTT16_FWD_P2_BATCH
#define CHEDDAR_NTT16_FWD_P2_BATCH CHEDDAR_NTT_DEFAULT_FWD_P2_BATCH
#endif
#ifndef CHEDDAR_NTT16_INV_P1_BATCH
#define CHEDDAR_NTT16_INV_P1_BATCH CHEDDAR_NTT_DEFAULT_INV_P1_BATCH
#endif
#ifndef CHEDDAR_NTT16_INV_P2_BATCH
#define CHEDDAR_NTT16_INV_P2_BATCH CHEDDAR_NTT_DEFAULT_INV_P2_BATCH
#endif
#ifndef CHEDDAR_NTT16_WARP_EXCHANGE
#define CHEDDAR_NTT16_WARP_EXCHANGE 0
#endif

#if defined(__CUDACC__)
#define CHEDDAR_NTT_HD __host__ __device__
#else
#define CHEDDAR_NTT_HD
#endif

namespace cheddar {

enum class NTTType { NTT, INTT };
enum class Phase { Phase1, Phase2 };

template <int log_degree, NTTType type, Phase phase>
struct NTTLaunchConfig {
  static constexpr int degree_ = 1 << log_degree;
  static constexpr bool strided_ =
      (type == NTTType::NTT && phase == Phase::Phase1) ||
      (type == NTTType::INTT && phase == Phase::Phase2);

  CHEDDAR_NTT_HD static constexpr int RadixStages() {
    return strided_ ? log_degree - 9 : 9;
  }

  CHEDDAR_NTT_HD static constexpr int StageMerging() {
    if constexpr (log_degree != 16) return 3;
    if constexpr (type == NTTType::NTT) {
      return phase == Phase::Phase1 ? CHEDDAR_NTT16_FWD_P1_MERGE
                                    : CHEDDAR_NTT16_FWD_P2_MERGE;
    }
    return phase == Phase::Phase1 ? CHEDDAR_NTT16_INV_P1_MERGE
                                  : CHEDDAR_NTT16_INV_P2_MERGE;
  }

  CHEDDAR_NTT_HD static constexpr int LogWarpBatching() {
    if constexpr (log_degree != 16) return 0;
    if constexpr (type == NTTType::NTT) {
      return phase == Phase::Phase1 ? CHEDDAR_NTT16_FWD_P1_BATCH
                                    : CHEDDAR_NTT16_FWD_P2_BATCH;
    }
    return phase == Phase::Phase1 ? CHEDDAR_NTT16_INV_P1_BATCH
                                  : CHEDDAR_NTT16_INV_P2_BATCH;
  }

  CHEDDAR_NTT_HD static constexpr int LsbSize() { return 32; }
  CHEDDAR_NTT_HD static constexpr bool OFTwiddle() { return true; }
  CHEDDAR_NTT_HD static constexpr int BlockDim() {
    return 1 << (RadixStages() - StageMerging() + LogWarpBatching());
  }
  CHEDDAR_NTT_HD static constexpr bool WarpExchange() {
    return log_degree == 16 && !strided_ && CHEDDAR_NTT16_WARP_EXCHANGE;
  }

  static_assert(RadixStages() > 0);
  static_assert(StageMerging() > 0 && StageMerging() <= RadixStages());
  static_assert(BlockDim() > 0 && BlockDim() <= 1024);
  static_assert(degree_ % (BlockDim() * (1 << StageMerging())) == 0);
  static_assert(BlockDim() * (1 << StageMerging()) * 8 *
                    (strided_ ? 1 : 2) <=
                49152);
};

}  // namespace cheddar

#undef CHEDDAR_NTT_HD
