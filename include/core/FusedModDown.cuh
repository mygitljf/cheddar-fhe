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

// Tile adjacent output limbs. Convert one coefficient at a time to bound
// accumulator lifetimes. Each source word contributes to every active limb.
template <int Sources, int Tile, int merge = 4, int batching = 4>
__global__ __maxnreg__(64) void FusedModSwitchNTTPhase1Pair(
    const __grid_constant__ BatchPtrList<int32_t> batch, const uint32_t *primes,
    const int32_t *inverses, const uint32_t *twiddle, const int32_t *bconv,
    int dst_len) {
  constexpr int log_degree = 16;
  constexpr int stages = 7;
  constexpr int elems = 1 << merge;
  extern __shared__ int32_t workspace[];
  __shared__ int32_t weights[Tile][Sources];
  const int y = blockIdx.y * Tile;
  const int tx = threadIdx.x;
  if (tx < Tile * Sources)
    weights[tx / Sources][tx % Sources] =
        bconv[min(y + tx / Sources, dst_len - 1) * Sources + tx % Sources];
  __syncthreads();
  const int n = (blockIdx.x << batching) + (tx & ((1 << batching) - 1)) +
                ((tx >> batching) << (log_degree - stages));
  const int32_t *src = batch.src[blockIdx.z] + n;
  int32_t local0[elems];
  int32_t local1[elems];
  uint32_t q0 = 0, q1 = 0;
  int32_t inv0 = 0, inv1 = 0;
#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    const int limb = min(y + t, dst_len - 1);
    if (t == 0) {
      q0 = primes[limb];
      inv0 = inverses[limb];
    } else {
      q1 = primes[limb];
      inv1 = inverses[limb];
    }
  }
#pragma unroll
  for (int i = 0; i < elems; ++i) {
    int64_t acc0 = 0;
    int64_t acc1 = 0;
#pragma unroll 4
    for (int j = 0; j < Sources; ++j) {
      const int32_t v = src[(j << log_degree) + (i << (log_degree - merge))];
      acc0 += int64_t(v) * weights[0][j];
      if constexpr (Tile > 1)
        acc1 += int64_t(v) * weights[1][j];
      if ((j >= 7 && (j & 3) == 3) || (Sources > 4 && j == Sources - 1)) {
        const int64_t range0 = int64_t(q0) << 32;
        if (acc0 < 0)
          acc0 += range0;
        if (acc0 >= (range0 >> 1))
          acc0 -= range0;
        if constexpr (Tile > 1) {
          const int64_t range1 = int64_t(q1) << 32;
          if (acc1 < 0)
            acc1 += range1;
          if (acc1 >= (range1 >> 1))
            acc1 -= range1;
        }
      }
    }
    local0[i] = basic::ReduceMontgomery<uint32_t>(acc0, q0, inv0);
    if constexpr (Tile > 1)
      workspace[(elems + i) * blockDim.x + tx] =
          basic::ReduceMontgomery<uint32_t>(acc1, q1, inv1);
  }
  if (y < dst_len) {
    const int offset = y << log_degree;
    NTTPhase1Stages<uint32_t, log_degree, merge, batching>(
        local0, workspace, batch.dst[blockIdx.z] + offset, twiddle + offset,
        q0, inv0);
  }
  if constexpr (Tile > 1) {
    if (y + 1 < dst_len) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < elems; ++i)
        local1[i] = workspace[(elems + i) * blockDim.x + tx];
      const int offset = (y + 1) << log_degree;
      NTTPhase1Stages<uint32_t, log_degree, merge, batching>(
          local1, workspace, batch.dst[blockIdx.z] + offset,
          twiddle + offset, q1, inv1);
    }
  }
}
} // namespace kernel

inline void LaunchFusedModDown(const BatchPtrList<int32_t> &batch,
                               const uint32_t *primes, const int32_t *inverses,
                               const uint32_t *twiddle, const int32_t *bconv,
                               int sources, int limbs, int count,
                               cudaStream_t stream) {
  const auto launch = [&](auto src) {
    constexpr int tile = src >= 11 ? 2 : 1;
    kernel::FusedModSwitchNTTPhase1Pair<src, tile>
        <<<dim3(32, (limbs + tile - 1) / tile, count), 128, tile * 8192,
           stream>>>(batch, primes, inverses, twiddle, bconv, limbs);
  };
  switch (sources) {
  case 1:
    launch(std::integral_constant<int, 1>{});
    break;
  case 2:
    launch(std::integral_constant<int, 2>{});
    break;
  case 5:
    launch(std::integral_constant<int, 5>{});
    break;
  case 11:
    launch(std::integral_constant<int, 11>{});
    break;
  case 12:
    launch(std::integral_constant<int, 12>{});
    break;
  case 13:
    launch(std::integral_constant<int, 13>{});
    break;
  case 14:
    launch(std::integral_constant<int, 14>{});
    break;
  case 15:
    launch(std::integral_constant<int, 15>{});
    break;
  case 16:
    launch(std::integral_constant<int, 16>{});
    break;
  case 17:
    launch(std::integral_constant<int, 17>{});
    break;
  case 20:
    launch(std::integral_constant<int, 20>{});
    break;
  }
}
} // namespace cheddar
