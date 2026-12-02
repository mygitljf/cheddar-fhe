#pragma once

#include "core/ModSwitch.h"
#include "core/NTTUtils.cuh"

namespace cheddar::kernel {

template <int log_degree, int limb_tile>
__global__ void FusedModSwitchNTTPhase1ModUpDigits(
    const uint32_t *primes, const int32_t *inv_primes, const uint32_t *twiddles,
    int tw_extra, int num_q,
    const __grid_constant__ ModUpDigitBatch<uint32_t> batch) {
  using word = uint32_t;
  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase1>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLogWarpBatching = Config::LogWarpBatching();
  constexpr int threads = Config::BlockDim();
  constexpr int degree = 1 << log_degree;
  const int d = blockIdx.z;
  const int first = blockIdx.y * limb_tile;
  if (d >= batch.count || first >= batch.dst_len[d])
    return;
  const int len = batch.src_len[d];
  const int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  const int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  const int32_t *src = batch.src[d];
  // One row per converted limb. Threads subsequently broadcast each entry.
  extern __shared__ __align__(16) int32_t temp[];
  int32_t *weights = temp + limb_tile * threads * kPerThreadElems;
  const int active = min(limb_tile, batch.dst_len[d] - first);
  for (int j = threadIdx.x; j < active * len; j += blockDim.x)
    weights[j] = batch.bconv[d][first * len + j];
  __syncthreads();

  int y_idx[limb_tile];
  word q[limb_tile];
  int32_t inv_q[limb_tile];

#pragma unroll
  for (int k = 0; k < limb_tile; ++k) {
    // On a partial tile duplicate the last row for arithmetic only.
    const int row = first + min(k, active - 1);
    y_idx[k] = row + (row >= batch.skip_start[d]
                          ? batch.skip_end[d] - batch.skip_start[d]
                          : 0);
    q[k] = primes[y_idx[k]];
    inv_q[k] = inv_primes[y_idx[k]];
  }
  constexpr int columns = 1 << kLogWarpBatching;
  constexpr int tile_words = threads * kPerThreadElems;
  // Each 16-byte load serves four adjacent columns of the strided NTT.
  // Scatter through the phase-1 shared tile to restore butterfly lane order.
#pragma unroll
  for (int v = threadIdx.x; v < tile_words / 4; v += threads) {
    int offset = ((4 * v) / columns) * (degree >> kNumStages) +
                 blockIdx.x * columns + ((4 * v) % columns);
    int64_t acc[limb_tile][4]{};
#pragma unroll
    for (int j = 0; j < ModUpDigitBatch<word>::kMaxFusedSrcLen; ++j) {
      if (j >= len)
        break;
      alignas(16) int32_t values[4];
      basic::VectorizedMove<int32_t, 4>(values, src + j * degree + offset);
#pragma unroll
      for (int k = 0; k < limb_tile; ++k) {
        const int32_t weight = weights[min(k, active - 1) * len + j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[k][i] += basic::detail::__mult_wide(values[i], weight);
          // Four centered products have magnitude strictly below q * 2^31.
          // The first potentially nontrivial normalization is after eight.
          if (j >= 7 && (j & 3) == 3) {
            const int64_t bound = static_cast<int64_t>(q[k]) << 32;
            if (acc[k][i] < 0)
              acc[k][i] += bound;
            if (acc[k][i] >= (bound >> 1))
              acc[k][i] -= bound;
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < limb_tile; ++k) {
      alignas(16) int32_t values[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        values[i] = basic::ReduceMontgomery(acc[k][i], q[k], inv_q[k]);
      basic::VectorizedMove<int32_t, 4>(temp + k * tile_words + 4 * v, values);
    }
  }
  __syncthreads();

#pragma unroll
  for (int k = 0; k < limb_tile; ++k) {
    if (k >= active)
      break;
    int32_t local[kPerThreadElems];
#pragma unroll
    for (int i = 0; i < kPerThreadElems; ++i)
      local[i] = temp[k * tile_words + threadIdx.x + i * threads];
    if (k > 0)
      __syncthreads();
    const word prime = q[k];
    const int32_t inv_prime = inv_q[k];
    const int y = y_idx[k];
    const word *w = twiddles + (y + (y >= num_q ? tw_extra : 0)) * degree;
    int32_t *dst_limb = reinterpret_cast<int32_t *>(batch.dst[d]) + y * degree;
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
      MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                          prime, inv_prime);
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
}
} // namespace cheddar::kernel
