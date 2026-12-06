#pragma once

#include "common/PtrList.h"
#include "core/NTTUtils.cuh"
#include <cstdlib>
#include <cstring>

namespace cheddar {

inline bool FusedModDownEnabled() {
  const char *value = std::getenv("CHEDDAR_FUSED_MODDOWN");
  return !value || std::strcmp(value, "0") != 0;
}

template <typename word>
inline bool UseFusedModDown(int log_degree, int src_len) {
  return std::is_same_v<word, uint32_t> && log_degree == 16 &&
         (src_len == 1 || src_len == 2 || src_len == 5 || src_len == 11 ||
          src_len == 12 || src_len == 13 || src_len == 14 || src_len == 15 ||
          src_len == 16 || src_len == 17 || src_len == 20) &&
         FusedModDownEnabled();
}

namespace kernel {
template <typename word, int log_degree, int kStageMerging,
          int kLogWarpBatching>
__device__ __forceinline__ void
NTTPhase1Stages(make_signed_t<word> *local, make_signed_t<word> *temp,
                make_signed_t<word> *dst_limb, const word *w, word prime,
                make_signed_t<word> inv_prime) {
  constexpr int kNumStages =
      NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase1>::RadixStages();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr bool kUseSwiz = log_degree == 16 && kNumStages == 7 &&
                            kStageMerging == 4 && kLogWarpBatching == 4;
  const int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  const int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  int final_tw_idx = (1 << (kNumStages - kStageMerging)) + stage_group_idx;
  int tw_idx = final_tw_idx >> (kNumStages - kStageMerging);
  int sm_log_stride = kNumStages - kStageMerging + kLogWarpBatching;

  // First stage
  MultiRadixNTTFirst<word, kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                         prime, inv_prime);
  for (int j = 0; j < kPerThreadElems; j++) {
    if constexpr (kUseSwiz)
      temp[SwizNTT7(threadIdx.x + (j << sm_log_stride))] = local[j];
    else
      temp[threadIdx.x + (j << sm_log_stride)] = local[j];
  }
  __syncthreads();
  sm_log_stride -= kTailStages;

  // Subsequent stages
  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = num_main_iters - 1; i >= 0; i--) {
    int sm_idx =
        ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
        (threadIdx.x & ((1 << sm_log_stride) - 1));
    for (int j = 0; j < kPerThreadElems; j++) {
      if constexpr (kUseSwiz)
        local[j] = temp[SwizNTT7(sm_idx + (j << sm_log_stride))];
      else
        local[j] = temp[sm_idx + (j << sm_log_stride)];
    }

    int tw_idx = final_tw_idx >> (kStageMerging * i);
    MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w, prime,
                                                        inv_prime);
    if (i == 0)
      break;
    for (int j = 0; j < kPerThreadElems; j++) {
      if constexpr (kUseSwiz)
        temp[SwizNTT7(sm_idx + (j << sm_log_stride))] = local[j];
      else
        temp[sm_idx + (j << sm_log_stride)] = local[j];
    }
    __syncthreads();
    sm_log_stride -= kStageMerging;
  }

  int dst_idx =
      batch_idx +
      (stage_group_idx << ((log_degree - kNumStages) + kStageMerging)) +
      (blockIdx.x << kLogWarpBatching);

  for (int i = 0; i < kPerThreadElems; i++) {
    dst_limb[dst_idx + (i << (log_degree - kNumStages))] = local[i];
  }
}

// Dedicated Rescale (sources == 1) fused bconv + NTT Phase 1 kernel:
// zero SMEM weight staging, zero int64 accumulator, single 8 KiB SMEM tile
// per block -> 12 blocks/SM (100% occupancy on SM89/SM120).
template <int merge = 4, int batching = 4>
__global__ __maxnreg__(48) void FusedRescaleNTTPhase1Pair(
    const __grid_constant__ BatchPtrList<int32_t> batch, const uint32_t *primes,
    const int32_t *inverses, const uint32_t *twiddle, const int32_t *bconv,
    int dst_len) {
  constexpr int log_degree = 16;
  constexpr int stages = 7;
  constexpr int elems = 1 << merge;
  constexpr int threads = 128;
  constexpr int columns = 1 << batching;
  constexpr int tile_words = threads * elems;
  constexpr int degree = 1 << log_degree;

  extern __shared__ __align__(16) int32_t workspace[];
  const int y = blockIdx.y;
  if (y >= dst_len) return;
  const int tx = threadIdx.x;
  const uint32_t q = basic::StreamingLoadConst(primes + y);
  const int32_t inv_q = basic::StreamingLoadConst(inverses + y);
  const int32_t w = basic::StreamingLoadConst(bconv + y);
  const int32_t *src = batch.src[blockIdx.z];

#pragma unroll
  for (int v = tx; v < tile_words / 4; v += threads) {
    const int offset = ((4 * v) / columns) * (degree >> stages) +
                       blockIdx.x * columns + ((4 * v) % columns);
    const int4 values4 = *reinterpret_cast<const int4 *>(src + offset);
    alignas(16) int32_t out4[4];
    out4[0] = basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.x, w), q, inv_q);
    out4[1] = basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.y, w), q, inv_q);
    out4[2] = basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.z, w), q, inv_q);
    out4[3] = basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.w, w), q, inv_q);
    basic::VectorizedMove<int32_t, 4>(workspace + 4 * v, out4);
  }
  __syncthreads();

  int32_t local[elems];
#pragma unroll
  for (int i = 0; i < elems; ++i) {
    local[i] = workspace[tx + i * threads];
  }
  __syncthreads();
  const int offset = y << log_degree;
  NTTPhase1Stages<uint32_t, log_degree, merge, batching>(
      local, workspace, batch.dst[blockIdx.z] + offset, twiddle + offset, q,
      inv_q);
}

// Tile adjacent output limbs with 100% coalesced int4 loads and wide s32
// products (matching FusedModUp.cuh). Uses dynamic SMEM for both the NTT
// phase-1 tile workspace and bconv weights so all source counts share a single
// zero-spill specialization per Tile. kFixedSources > 0 eliminates runtime
// loop bounds and branchy normalization checks (e.g. P=12 for short_d4).
template <int Tile, bool kNeedNorm, int kFixedSources = 0, int merge = 4,
          int batching = 4>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ __maxnreg__(Tile <= 2 ? 80 : 96) void FusedModSwitchNTTPhase1Pair(
#else
__global__ __maxnreg__(Tile <= 2 ? 64 : (Tile == 3 ? 80 : 96)) void FusedModSwitchNTTPhase1Pair(
#endif
    const __grid_constant__ BatchPtrList<int32_t> batch, const uint32_t *primes,
    const int32_t *inverses, const uint32_t *twiddle, const int32_t *bconv,
    int sources_arg, int dst_len) {
  constexpr int log_degree = 16;
  constexpr int stages = 7;
  constexpr int elems = 1 << merge;
  constexpr int threads = 128;
  constexpr int columns = 1 << batching;
  constexpr int tile_words = threads * elems;
  constexpr int degree = 1 << log_degree;
  const int sources = (kFixedSources > 0) ? kFixedSources : sources_arg;

  extern __shared__ __align__(16) int32_t workspace[];
  int32_t *weights = workspace + Tile * tile_words;
  const int y = blockIdx.y * Tile;
  const int tx = threadIdx.x;
  const int active = min(Tile, dst_len - y);
  if (active <= 0) return;

  for (int idx = tx; idx < Tile * sources; idx += threads) {
    const int t_idx = idx / sources;
    const int j_idx = idx - t_idx * sources;
    const int clamped_t = min(t_idx, active - 1);
    weights[idx] = bconv[(y + clamped_t) * sources + j_idx];
  }
  __syncthreads();

  uint32_t q[Tile];
  int32_t inv_q[Tile];
#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    const int limb = y + min(t, active - 1);
    q[t] = basic::StreamingLoadConst(primes + limb);
    inv_q[t] = basic::StreamingLoadConst(inverses + limb);
  }

  const int32_t *src = batch.src[blockIdx.z];
#pragma unroll 1
  for (int v = tx; v < tile_words / 4; v += threads) {
    const int offset = ((4 * v) / columns) * (degree >> stages) +
                       blockIdx.x * columns + ((4 * v) % columns);
    int64_t acc[Tile][4]{};
    int4 values4 = *reinterpret_cast<const int4 *>(src + offset);
    if constexpr (kFixedSources > 0) {
#pragma unroll
      for (int j = 0; j < kFixedSources; ++j) {
        int4 next_values4 = values4;
        if (j + 1 < kFixedSources) {
          next_values4 = *reinterpret_cast<const int4 *>(
              src + ((j + 1) << log_degree) + offset);
        }
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
          const int32_t w = weights[t * kFixedSources + j];
          acc[t][0] += basic::detail::__mult_wide<int32_t>(values4.x, w);
          acc[t][1] += basic::detail::__mult_wide<int32_t>(values4.y, w);
          acc[t][2] += basic::detail::__mult_wide<int32_t>(values4.z, w);
          acc[t][3] += basic::detail::__mult_wide<int32_t>(values4.w, w);
          if (kNeedNorm && j >= 7 && (j & 3) == 3) {
            const int64_t bound = static_cast<int64_t>(q[t]) << 32;
            const int64_t half_b = bound >> 1;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              if (acc[t][i] < 0) acc[t][i] += bound;
              if (acc[t][i] >= half_b) acc[t][i] -= bound;
            }
          }
        }
        values4 = next_values4;
      }
    } else {
#pragma unroll 1
      for (int j = 0; j < sources; ++j) {
        int4 next_values4 = values4;
        if (j + 1 < sources) {
          next_values4 = *reinterpret_cast<const int4 *>(
              src + ((j + 1) << log_degree) + offset);
        }
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
          const int32_t w = weights[t * sources + j];
          acc[t][0] += basic::detail::__mult_wide<int32_t>(values4.x, w);
          acc[t][1] += basic::detail::__mult_wide<int32_t>(values4.y, w);
          acc[t][2] += basic::detail::__mult_wide<int32_t>(values4.z, w);
          acc[t][3] += basic::detail::__mult_wide<int32_t>(values4.w, w);
          if constexpr (kNeedNorm) {
            if (j >= 7 && (j & 3) == 3) {
              const int64_t bound = static_cast<int64_t>(q[t]) << 32;
              const int64_t half_b = bound >> 1;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                if (acc[t][i] < 0) acc[t][i] += bound;
                if (acc[t][i] >= half_b) acc[t][i] -= bound;
              }
            }
          }
        }
        values4 = next_values4;
      }
    }
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
      alignas(16) int32_t out4[4];
      const int64_t bound = static_cast<int64_t>(q[t]) << 32;
      const int64_t half_b = bound >> 1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (kNeedNorm && (kFixedSources == 0 || (kFixedSources & 3) != 0)) {
          if ((sources & 3) != 0) {
            if (acc[t][i] < 0) acc[t][i] += bound;
            if (acc[t][i] >= half_b) acc[t][i] -= bound;
          }
        }
        out4[i] = basic::ReduceMontgomery<uint32_t>(acc[t][i], q[t], inv_q[t]);
      }
      basic::VectorizedMove<int32_t, 4>(workspace + t * tile_words + 4 * v, out4);
    }
  }
  __syncthreads();

#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    if (t >= active) break;
    int32_t local[elems];
#pragma unroll
    for (int i = 0; i < elems; ++i) {
      local[i] = workspace[t * tile_words + tx + i * threads];
    }
    __syncthreads();
    const int offset = (y + t) << log_degree;
    NTTPhase1Stages<uint32_t, log_degree, merge, batching>(
        local, workspace, batch.dst[blockIdx.z] + offset, twiddle + offset,
        q[t], inv_q[t]);
  }
}
} // namespace kernel

inline int FusedModDownTilePref() {
  static const int pref = []() -> int {
    const char *v = std::getenv("CHEDDAR_FUSED_MODDOWN_TILE");
    if (!v || v[0] == '\0') return 3;
    const int t = std::atoi(v);
    if (t == 2 || t == 3 || t == 4) return t;
    return 3;
  }();
  return pref;
}

inline void LaunchFusedModDown(const BatchPtrList<int32_t> &batch,
                               const uint32_t *primes, const int32_t *inverses,
                               const uint32_t *twiddle, const int32_t *bconv,
                               int sources, int limbs, int count,
                               cudaStream_t stream) {
  if (sources == 1) {
    kernel::FusedRescaleNTTPhase1Pair<>
        <<<dim3(32, limbs, count), 128, 8192, stream>>>(
            batch, primes, inverses, twiddle, bconv, limbs);
    return;
  }
  const int tile_pref = FusedModDownTilePref();
  auto launch = [&](auto tile_tag, auto norm_tag, auto fixed_src_tag) {
    constexpr int kTile = decltype(tile_tag)::value;
    constexpr bool kNorm = decltype(norm_tag)::value;
    constexpr int kFixed = decltype(fixed_src_tag)::value;
    const int smem_bytes =
        kTile * (8192 + sources * static_cast<int>(sizeof(int32_t)));
    kernel::FusedModSwitchNTTPhase1Pair<kTile, kNorm, kFixed>
        <<<dim3(32, (limbs + kTile - 1) / kTile, count), 128, smem_bytes,
           stream>>>(batch, primes, inverses, twiddle, bconv, sources, limbs);
  };
  if (sources == 12) {
    if (tile_pref == 4 && limbs >= 4) {
      launch(std::integral_constant<int, 4>{}, std::true_type{},
             std::integral_constant<int, 12>{});
    } else if (tile_pref >= 3 && limbs >= 3) {
      launch(std::integral_constant<int, 3>{}, std::true_type{},
             std::integral_constant<int, 12>{});
    } else if (limbs >= 2) {
      launch(std::integral_constant<int, 2>{}, std::true_type{},
             std::integral_constant<int, 12>{});
    } else {
      launch(std::integral_constant<int, 1>{}, std::true_type{},
             std::integral_constant<int, 12>{});
    }
    return;
  }
  if (sources > 4) {
    if (tile_pref == 4 && limbs >= 4 && sources >= 11) {
      launch(std::integral_constant<int, 4>{}, std::true_type{},
             std::integral_constant<int, 0>{});
    } else if (tile_pref >= 3 && limbs >= 3 && sources >= 11) {
      launch(std::integral_constant<int, 3>{}, std::true_type{},
             std::integral_constant<int, 0>{});
    } else if (limbs >= 2) {
      launch(std::integral_constant<int, 2>{}, std::true_type{},
             std::integral_constant<int, 0>{});
    } else {
      launch(std::integral_constant<int, 1>{}, std::true_type{},
             std::integral_constant<int, 0>{});
    }
  } else {
    if (limbs >= 2) {
      launch(std::integral_constant<int, 2>{}, std::false_type{},
             std::integral_constant<int, 0>{});
    } else {
      launch(std::integral_constant<int, 1>{}, std::false_type{},
             std::integral_constant<int, 0>{});
    }
  }
}
} // namespace cheddar
