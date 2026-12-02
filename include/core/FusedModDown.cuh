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
          src_len == 12 || src_len == 13 || src_len == 16) &&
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
  const int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  const int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  int final_tw_idx = (1 << (kNumStages - kStageMerging)) + stage_group_idx;
  int tw_idx = final_tw_idx >> (kNumStages - kStageMerging);
  int sm_log_stride = kNumStages - kStageMerging + kLogWarpBatching;

  // First stage
  MultiRadixNTTFirst<word, kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                         prime, inv_prime);
  for (int j = 0; j < kPerThreadElems; j++) {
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
      local[j] = temp[sm_idx + (j << sm_log_stride)];
    }

    int tw_idx = final_tw_idx >> (kStageMerging * i);
    MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w, prime,
                                                        inv_prime);
    if (i == 0)
      break;
    for (int j = 0; j < kPerThreadElems; j++) {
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
  __shared__ volatile int32_t weights[Tile][Sources];
  const int y = blockIdx.y * Tile;
  const int tx = threadIdx.x;
  if (tx < Tile * Sources)
    weights[tx / Sources][tx % Sources] =
        bconv[min(y + tx / Sources, dst_len - 1) * Sources + tx % Sources];
  __syncthreads();
  const int n = (blockIdx.x << batching) + (tx & ((1 << batching) - 1)) +
                ((tx >> batching) << (log_degree - stages));
  const int32_t *src = batch.src[blockIdx.z] + n;
  int32_t local[Tile][elems];
  uint32_t q[Tile];
  int32_t inv[Tile];
#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    const int limb = min(y + t, dst_len - 1);
    q[t] = primes[limb];
    inv[t] = inverses[limb];
  }
#pragma unroll
  for (int i = 0; i < elems; ++i) {
    int64_t acc[Tile]{};
#pragma unroll
    for (int j = 0; j < Sources; ++j) {
      const int32_t v = src[(j << log_degree) + (i << (log_degree - merge))];
#pragma unroll
      for (int t = 0; t < Tile; ++t) {
        acc[t] += int64_t(v) * weights[t][j];
        if ((j & 3) == 3) {
          const int64_t range = int64_t(q[t]) << 32;
          if (acc[t] < 0)
            acc[t] += range;
          if (acc[t] >= (range >> 1))
            acc[t] -= range;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
      int32_t value = basic::ReduceMontgomery<uint32_t>(acc[t], q[t], inv[t]);
      if (t == 1)
        workspace[(elems + i) * blockDim.x + tx] = value;
      else
        local[t][i] = value;
    }
  }
#pragma unroll
  for (int t = 0; t < Tile; ++t) {
    if (y + t >= dst_len)
      break;
    if (t) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < elems; ++i)
        local[t][i] = workspace[(elems + i) * blockDim.x + tx];
    }
    const int offset = (y + t) << log_degree;
    NTTPhase1Stages<uint32_t, log_degree, merge, batching>(
        local[t], workspace, batch.dst[blockIdx.z] + offset, twiddle + offset,
        q[t], inv[t]);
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
  case 16:
    launch(std::integral_constant<int, 16>{});
    break;
  }
}
} // namespace cheddar
