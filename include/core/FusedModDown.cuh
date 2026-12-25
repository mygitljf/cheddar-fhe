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

template <int log_degree, int kStageMerging, int kLogWarpBatching>
__device__ __forceinline__ void
NTTPhase1StagesShoup(uint32_t *local, uint32_t *temp, uint32_t *dst_limb,
                     const uint2 *w, uint32_t prime) {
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

  MultiRadixNTTFirstShoup<kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                        prime);
#pragma unroll
  for (int j = 0; j < kPerThreadElems; j++) {
    if constexpr (kUseSwiz)
      temp[SwizNTT7(threadIdx.x + (j << sm_log_stride))] = local[j];
    else
      temp[threadIdx.x + (j << sm_log_stride)] = local[j];
  }
  __syncthreads();
  sm_log_stride -= kTailStages;

  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = num_main_iters - 1; i >= 0; i--) {
    int sm_idx =
        ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
        (threadIdx.x & ((1 << sm_log_stride) - 1));
#pragma unroll
    for (int j = 0; j < kPerThreadElems; j++) {
      if constexpr (kUseSwiz)
        local[j] = temp[SwizNTT7(sm_idx + (j << sm_log_stride))];
      else
        local[j] = temp[sm_idx + (j << sm_log_stride)];
    }

    int stage_tw_idx = final_tw_idx >> (kStageMerging * i);
    MultiRadixNTTShoup<kPerThreadElems, kStageMerging>(local, stage_tw_idx, w,
                                                       prime);
    if (i == 0)
      break;
#pragma unroll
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

#pragma unroll
  for (int i = 0; i < kPerThreadElems; i++) {
    dst_limb[dst_idx + (i << (log_degree - kNumStages))] = local[i];
  }
}

// Dedicated Rescale (sources == 1) fused bconv + NTT Phase 1 kernel:
// zero SMEM weight staging, zero int64 accumulator, single 8 KiB SMEM tile
// per block -> 12 blocks/SM (100% occupancy on SM89/SM120).
template <bool kShoup = false, int merge = 4, int batching = 4>
__global__ __maxnreg__(48) void FusedRescaleNTTPhase1Pair(
    const __grid_constant__ BatchPtrList<int32_t> batch, const uint32_t *primes,
    const int32_t *inverses, const uint32_t *twiddle,
    const uint2 *twiddle_shoup, const int32_t *bconv, int dst_len) {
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
    out4[0] = static_cast<int32_t>(basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.x, w), q, inv_q));
    out4[1] = static_cast<int32_t>(basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.y, w), q, inv_q));
    out4[2] = static_cast<int32_t>(basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.z, w), q, inv_q));
    out4[3] = static_cast<int32_t>(basic::ReduceMontgomery<uint32_t>(
        basic::detail::__mult_wide<int32_t>(values4.w, w), q, inv_q));
    basic::VectorizedMove<int32_t, 4>(workspace + 4 * v, out4);
  }
  __syncthreads();

  const int offset = y << log_degree;
  constexpr int kShoupStride = degree >> 3;
  if constexpr (kShoup) {
    uint32_t *uwork = reinterpret_cast<uint32_t *>(workspace);
    uint32_t local[elems];
#pragma unroll
    for (int i = 0; i < elems; ++i) {
      local[i] = uwork[tx + i * threads];
    }
    __syncthreads();
    NTTPhase1StagesShoup<log_degree, merge, batching>(
        local, uwork,
        reinterpret_cast<uint32_t *>(batch.dst[blockIdx.z]) + offset,
        twiddle_shoup + y * kShoupStride, q);
  } else {
    int32_t local[elems];
#pragma unroll
    for (int i = 0; i < elems; ++i) {
      local[i] = workspace[tx + i * threads];
    }
    __syncthreads();
    NTTPhase1Stages<uint32_t, log_degree, merge, batching>(
        local, workspace, batch.dst[blockIdx.z] + offset, twiddle + offset, q,
        inv_q);
  }
}

__device__ __forceinline__ void ModDownClampAccHi32(int64_t &acc, uint32_t q,
                                                    int32_t hq) {
  uint32_t lo_u;
  int32_t hi_s;
  asm("mov.b64 {%0, %1}, %2;" : "=r"(lo_u), "=r"(hi_s) : "l"(acc));
  if (hi_s < -hq) hi_s += static_cast<int32_t>(q);
  else if (hi_s > hq) hi_s -= static_cast<int32_t>(q);
  asm("mov.b64 %0, {%1, %2};" : "=l"(acc) : "r"(lo_u), "r"(hi_s));
}

// Tile adjacent output limbs with 100% coalesced int4 loads and wide s32
// products. Uses pure Tile * 8 KiB SMEM (bconv weights read via warp-uniform
// __ldg, eliminating SM_120 occupancy cliffs). Specializes kFixedSources for
// short_d4 hot counts (2, 12, 14, 17).
template <int Tile, bool kNeedNorm, int kFixedSources = 0, bool kShoup = false,
          bool kBound2Q = false, int merge = 4, int batching = 4>
__global__ __maxnreg__(Tile <= 2 ? 80 : (Tile == 3 ? 96 : 128)) void FusedModSwitchNTTPhase1Pair(
    const __grid_constant__ BatchPtrList<int32_t> batch, const uint32_t *primes,
    const int32_t *inverses, const uint32_t *twiddle,
    const uint2 *twiddle_shoup, const int32_t *bconv, int sources_arg,
    int dst_len) {
  constexpr int log_degree = 16;
  constexpr int stages = 7;
  constexpr int elems = 1 << merge;
  constexpr int threads = 128;
  constexpr int columns = 1 << batching;
  constexpr int tile_words = threads * elems;
  constexpr int degree = 1 << log_degree;
  constexpr int kShoupStride = degree >> 3;
  const int sources = (kFixedSources > 0) ? kFixedSources : sources_arg;

  extern __shared__ __align__(16) int32_t workspace[];
  const int y = blockIdx.y * Tile;
  const int tx = threadIdx.x;
  const int active = min(Tile, dst_len - y);
  if (active <= 0) return;

  const int32_t *bconv_base = bconv + y * sources;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
  int32_t *weights = workspace + Tile * tile_words;
  for (int idx = tx; idx < Tile * sources; idx += threads) {
    const int t_idx = idx / sources;
    const int j_idx = idx - t_idx * sources;
    const int clamped_t = min(t_idx, active - 1);
    weights[idx] = bconv_base[clamped_t * sources + j_idx];
  }
  __syncthreads();
#endif
  uint32_t q[Tile];
  int32_t inv_q[Tile];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const int32_t *bw[Tile];
#endif
#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    const int ct = min(t, active - 1);
    const int limb = y + ct;
    q[t] = basic::StreamingLoadConst(primes + limb);
    inv_q[t] = basic::StreamingLoadConst(inverses + limb);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    bw[t] = bconv_base + ct * sources;
#endif
  }

  const int32_t *src = batch.src[blockIdx.z];
#pragma unroll 1
  for (int v = tx; v < tile_words / 4; v += threads) {
    const int offset = ((4 * v) / columns) * (degree >> stages) +
                       blockIdx.x * columns + ((4 * v) % columns);
    int64_t acc[Tile][4]{};
    int4 values4 = *reinterpret_cast<const int4 *>(src + offset);
    if constexpr (kFixedSources > 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
#pragma unroll
#else
#pragma unroll 4
#endif
      for (int j = 0; j < kFixedSources; ++j) {
        int4 next_values4 = values4;
        if (j + 1 < kFixedSources) {
          next_values4 = *reinterpret_cast<const int4 *>(
              src + ((j + 1) << log_degree) + offset);
        }
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
          const int32_t w = weights[t * kFixedSources + j];
#else
          const int32_t w = basic::StreamingLoadConst(bw[t] + j);
#endif
          acc[t][0] += basic::detail::__mult_wide<int32_t>(values4.x, w);
          acc[t][1] += basic::detail::__mult_wide<int32_t>(values4.y, w);
          acc[t][2] += basic::detail::__mult_wide<int32_t>(values4.z, w);
          acc[t][3] += basic::detail::__mult_wide<int32_t>(values4.w, w);
          if constexpr (kNeedNorm) {
            if (j >= 7 && (j & 3) == 3 && j + 1 < kFixedSources) {
              const int32_t hq = static_cast<int32_t>(q[t] >> 1);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                ModDownClampAccHi32(acc[t][i], q[t], hq);
              }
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
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
          const int32_t w = weights[t * sources + j];
#else
          const int32_t w = basic::StreamingLoadConst(bw[t] + j);
#endif
          acc[t][0] += basic::detail::__mult_wide<int32_t>(values4.x, w);
          acc[t][1] += basic::detail::__mult_wide<int32_t>(values4.y, w);
          acc[t][2] += basic::detail::__mult_wide<int32_t>(values4.z, w);
          acc[t][3] += basic::detail::__mult_wide<int32_t>(values4.w, w);
          if constexpr (kNeedNorm) {
            if (j >= 7 && (j & 3) == 3 && j + 1 < sources) {
              const int32_t hq = static_cast<int32_t>(q[t] >> 1);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                ModDownClampAccHi32(acc[t][i], q[t], hq);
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
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (kBound2Q) {
          out4[i] = static_cast<int32_t>(
              basic::ReduceMontgomeryS64Bound2Q(acc[t][i], q[t], inv_q[t]));
        } else {
          out4[i] = static_cast<int32_t>(
              basic::ReduceMontgomeryS64Wide(acc[t][i], q[t], inv_q[t]));
        }
      }
      basic::VectorizedMove<int32_t, 4>(workspace + t * tile_words + 4 * v, out4);
    }
  }
  __syncthreads();

#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    if (t >= active) break;
    const int offset = (y + t) << log_degree;
    if constexpr (kShoup) {
      uint32_t *uwork = reinterpret_cast<uint32_t *>(workspace);
      uint32_t local[elems];
#pragma unroll
      for (int i = 0; i < elems; ++i) {
        local[i] = uwork[t * tile_words + tx + i * threads];
      }
      __syncthreads();
      NTTPhase1StagesShoup<log_degree, merge, batching>(
          local, uwork,
          reinterpret_cast<uint32_t *>(batch.dst[blockIdx.z]) + offset,
          twiddle_shoup + (y + t) * kShoupStride, q[t]);
    } else {
      int32_t local[elems];
#pragma unroll
      for (int i = 0; i < elems; ++i) {
        local[i] = workspace[t * tile_words + tx + i * threads];
      }
      __syncthreads();
      NTTPhase1Stages<uint32_t, log_degree, merge, batching>(
          local, workspace, batch.dst[blockIdx.z] + offset, twiddle + offset,
          q[t], inv_q[t]);
    }
  }
}
} // namespace kernel

inline int FusedModDownTilePref() {
  static const int pref = []() -> int {
    const char *v = std::getenv("CHEDDAR_FUSED_MODDOWN_TILE");
    if (!v || v[0] == '\0') return 4;
    const int t = std::atoi(v);
    if (t == 2 || t == 3 || t == 4) return t;
    return 4;
  }();
  return pref;
}

inline bool IsSm120OrNewer() {
  static const bool sm120 = []() -> bool {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return major >= 12;
  }();
  return sm120;
}

inline bool UseModSwitchMaxSmemCarveout() {
  static const bool enabled = []() -> bool {
    if (IsSm120OrNewer()) return true;
    const char *env = std::getenv("CHEDDAR_SM89_MODSWITCH_CARVEOUT");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
  }();
  return enabled;
}

inline void ConfigureFusedModDownCarveout() {
  if (!UseModSwitchMaxSmemCarveout()) return;
  auto set_max_smem = [](const void *fn) {
    (void)cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  };
  auto reg_shoup = [&](auto shoup_tag) {
    constexpr bool kS = decltype(shoup_tag)::value;
    auto reg_fixed = [&](auto fixed_tag) {
      constexpr int kF = decltype(fixed_tag)::value;
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1Pair<3, true, kF, kS, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1Pair<4, true, kF, kS, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1Pair<3, false, kF, kS, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1Pair<4, false, kF, kS, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1Pair<3, false, kF, kS, true>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1Pair<4, false, kF, kS, true>));
    };
    reg_fixed(std::integral_constant<int, 12>{});
    reg_fixed(std::integral_constant<int, 13>{});
    reg_fixed(std::integral_constant<int, 14>{});
    reg_fixed(std::integral_constant<int, 17>{});
    reg_fixed(std::integral_constant<int, 0>{});
    set_max_smem(reinterpret_cast<const void *>(
        &kernel::FusedModSwitchNTTPhase1Pair<3, false, 2, kS, false>));
    set_max_smem(reinterpret_cast<const void *>(
        &kernel::FusedModSwitchNTTPhase1Pair<4, false, 2, kS, false>));
    set_max_smem(reinterpret_cast<const void *>(
        &kernel::FusedModSwitchNTTPhase1Pair<3, false, 5, kS, false>));
    set_max_smem(reinterpret_cast<const void *>(
        &kernel::FusedModSwitchNTTPhase1Pair<4, false, 5, kS, false>));
  };
  reg_shoup(std::false_type{});
  reg_shoup(std::true_type{});
  (void)cudaGetLastError();
}

inline void LaunchFusedModDown(const BatchPtrList<int32_t> &batch,
                               const uint32_t *primes, const int32_t *inverses,
                               const uint32_t *twiddle,
                               const uint2 *twiddle_shoup, const int32_t *bconv,
                               int sources, int limbs, int count,
                               cudaStream_t stream, int skip_tier = 0) {
  const bool use_shoup = (twiddle_shoup != nullptr);
  if (sources == 1) {
    if (use_shoup) {
      kernel::FusedRescaleNTTPhase1Pair<true>
          <<<dim3(32, limbs, count), 128, 8192, stream>>>(
              batch, primes, inverses, twiddle, twiddle_shoup, bconv, limbs);
    } else {
      kernel::FusedRescaleNTTPhase1Pair<false>
          <<<dim3(32, limbs, count), 128, 8192, stream>>>(
              batch, primes, inverses, twiddle, twiddle_shoup, bconv, limbs);
    }
    return;
  }
  const int tile_pref = FusedModDownTilePref();
  const bool is_sm120 = IsSm120OrNewer();
  auto launch = [&](auto tile_tag, auto norm_tag, auto fixed_src_tag,
                    auto bound2q_tag) {
    constexpr int kTile = decltype(tile_tag)::value;
    constexpr bool kNorm = decltype(norm_tag)::value;
    constexpr int kFixed = decltype(fixed_src_tag)::value;
    constexpr bool kB2Q = decltype(bound2q_tag)::value;
    const int smem_bytes =
        is_sm120
            ? (kTile * 8192)
            : (kTile * (8192 + sources * static_cast<int>(sizeof(int32_t))));
    if (use_shoup) {
      kernel::FusedModSwitchNTTPhase1Pair<kTile, kNorm, kFixed, true, kB2Q>
          <<<dim3(32, (limbs + kTile - 1) / kTile, count), 128, smem_bytes,
             stream>>>(batch, primes, inverses, twiddle, twiddle_shoup, bconv,
                       sources, limbs);
    } else {
      kernel::FusedModSwitchNTTPhase1Pair<kTile, kNorm, kFixed, false, kB2Q>
          <<<dim3(32, (limbs + kTile - 1) / kTile, count), 128, smem_bytes,
             stream>>>(batch, primes, inverses, twiddle, twiddle_shoup, bconv,
                       sources, limbs);
    }
  };
  auto launch_with_tier = [&](auto tile_tag, auto fixed_tag) {
    if (skip_tier >= 2) {
      launch(tile_tag, std::false_type{}, fixed_tag, std::false_type{});
    } else if (skip_tier == 1) {
      launch(tile_tag, std::false_type{}, fixed_tag, std::true_type{});
    } else {
      launch(tile_tag, std::true_type{}, fixed_tag, std::false_type{});
    }
  };
  auto launch_fixed_norm = [&](auto fixed_tag) {
    if (tile_pref == 4 && limbs >= 4) {
      launch_with_tier(std::integral_constant<int, 4>{}, fixed_tag);
    } else if (tile_pref >= 3 && limbs >= 3) {
      launch_with_tier(std::integral_constant<int, 3>{}, fixed_tag);
    } else if (limbs >= 2) {
      launch_with_tier(std::integral_constant<int, 2>{}, fixed_tag);
    } else {
      launch_with_tier(std::integral_constant<int, 1>{}, fixed_tag);
    }
  };
  if (sources == 12) {
    launch_fixed_norm(std::integral_constant<int, 12>{});
    return;
  }
  if (sources == 13) {
    launch_fixed_norm(std::integral_constant<int, 13>{});
    return;
  }
  if (sources == 14) {
    launch_fixed_norm(std::integral_constant<int, 14>{});
    return;
  }
  if (sources == 17) {
    launch_fixed_norm(std::integral_constant<int, 17>{});
    return;
  }
  if (sources == 2) {
    if (limbs >= 4) {
      launch(std::integral_constant<int, 4>{}, std::false_type{},
             std::integral_constant<int, 2>{}, std::false_type{});
    } else if (limbs >= 3) {
      launch(std::integral_constant<int, 3>{}, std::false_type{},
             std::integral_constant<int, 2>{}, std::false_type{});
    } else if (limbs >= 2) {
      launch(std::integral_constant<int, 2>{}, std::false_type{},
             std::integral_constant<int, 2>{}, std::false_type{});
    } else {
      launch(std::integral_constant<int, 1>{}, std::false_type{},
             std::integral_constant<int, 2>{}, std::false_type{});
    }
    return;
  }
  if (sources == 5) {
    if (limbs >= 3) {
      launch(std::integral_constant<int, 3>{}, std::false_type{},
             std::integral_constant<int, 5>{}, std::false_type{});
    } else if (limbs >= 2) {
      launch(std::integral_constant<int, 2>{}, std::false_type{},
             std::integral_constant<int, 5>{}, std::false_type{});
    } else {
      launch(std::integral_constant<int, 1>{}, std::false_type{},
             std::integral_constant<int, 5>{}, std::false_type{});
    }
    return;
  }
  if (sources > 4) {
    if (tile_pref == 4 && limbs >= 4 && sources >= 11) {
      launch_with_tier(std::integral_constant<int, 4>{},
                       std::integral_constant<int, 0>{});
    } else if (tile_pref >= 3 && limbs >= 3 && sources >= 11) {
      launch_with_tier(std::integral_constant<int, 3>{},
                       std::integral_constant<int, 0>{});
    } else if (limbs >= 2) {
      launch_with_tier(std::integral_constant<int, 2>{},
                       std::integral_constant<int, 0>{});
    } else {
      launch_with_tier(std::integral_constant<int, 1>{},
                       std::integral_constant<int, 0>{});
    }
  } else {
    if (limbs >= 2) {
      launch(std::integral_constant<int, 2>{}, std::false_type{},
             std::integral_constant<int, 0>{}, std::false_type{});
    } else {
      launch(std::integral_constant<int, 1>{}, std::false_type{},
             std::integral_constant<int, 0>{}, std::false_type{});
    }
  }
}
} // namespace cheddar
