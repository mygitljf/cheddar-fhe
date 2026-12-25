#pragma once

#include "core/ModSwitch.h"
#include "core/NTTUtils.cuh"

namespace cheddar::kernel {

__device__ __forceinline__ void ModUpClampAccHi32(int64_t &acc, uint32_t q,
                                                  int32_t hq) {
  uint32_t lo_u;
  int32_t hi_s;
  asm("mov.b64 {%0, %1}, %2;" : "=r"(lo_u), "=r"(hi_s) : "l"(acc));
  if (hi_s < -hq) hi_s += static_cast<int32_t>(q);
  else if (hi_s > hq) hi_s -= static_cast<int32_t>(q);
  asm("mov.b64 %0, {%1, %2};" : "=l"(acc) : "r"(lo_u), "r"(hi_s));
}

template <int log_degree, int limb_tile, bool kShoup = false,
          bool kSkipClamp = false>
__global__ __maxnreg__(limb_tile <= 2 ? 96 : 128)
void FusedModSwitchNTTPhase1ModUpDigits(
    const uint32_t *primes, const int32_t *inv_primes, const uint32_t *twiddles,
    const uint2 *twiddles_shoup, int tw_extra, int num_q,
    const __grid_constant__ ModUpDigitBatch<uint32_t> batch) {
  using word = uint32_t;
  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase1>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLogWarpBatching = Config::LogWarpBatching();
  constexpr bool kUseSwiz = log_degree == 16 && kNumStages == 7 &&
                            kStageMerging == 4 && kLogWarpBatching == 4;
  constexpr int threads = Config::BlockDim();
  constexpr int degree = 1 << log_degree;
  constexpr int kShoupStride = degree >> 3;
  const int d = blockIdx.z;
  const int first = blockIdx.y * limb_tile;
  if (d >= batch.count || first >= batch.dst_len[d]) return;
  const int len = batch.src_len[d];
  const int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  const int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  const int32_t *src = batch.src[d];
  const int32_t *bconv_base = batch.bconv[d] + first * len;
  // On SM_120 (+1 KiB static SMEM), avoid SMEM weight staging to prevent the
  // 34 KiB -> 2 blocks/SM occupancy cliff; on SM_89 (0 static SMEM), stage
  // weights in SMEM for fast 2-cycle LDS broadcast.
  extern __shared__ __align__(16) int32_t temp[];
  const int active = min(limb_tile, batch.dst_len[d] - first);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
  int32_t *weights = temp + limb_tile * threads * kPerThreadElems;
  for (int j = threadIdx.x; j < active * len; j += blockDim.x)
    weights[j] = bconv_base[j];
  __syncthreads();
#endif

  int y_idx[limb_tile];
  word q[limb_tile];
  int32_t inv_q[limb_tile];
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
  int row_off[limb_tile];
#else
  const int32_t *bw[limb_tile];
#endif

#pragma unroll
  for (int k = 0; k < limb_tile; ++k) {
    // On a partial tile duplicate the last row for arithmetic only.
    const int ck = min(k, active - 1);
    const int row = first + ck;
    y_idx[k] = row + (row >= batch.skip_start[d]
                          ? batch.skip_end[d] - batch.skip_start[d]
                          : 0);
    q[k] = basic::StreamingLoadConst(primes + y_idx[k]);
    inv_q[k] = basic::StreamingLoadConst(inv_primes + y_idx[k]);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
    row_off[k] = ck * len;
#else
    bw[k] = bconv_base + ck * len;
#endif
  }
  constexpr int columns = 1 << kLogWarpBatching;
  constexpr int tile_words = threads * kPerThreadElems;
  // Each 16-byte load serves four adjacent columns of the strided NTT.
  // Scatter through the phase-1 shared tile to restore butterfly lane order.
  if (len == 1) {
    int32_t w0[limb_tile];
#pragma unroll
    for (int k = 0; k < limb_tile; ++k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
      w0[k] = weights[row_off[k]];
#else
      w0[k] = basic::StreamingLoadConst(bw[k]);
#endif
    }
#pragma unroll 1
    for (int v = threadIdx.x; v < tile_words / 4; v += threads) {
      const int offset = ((4 * v) / columns) * (degree >> kNumStages) +
                         blockIdx.x * columns + ((4 * v) % columns);
      const int4 values4 = *reinterpret_cast<const int4 *>(src + offset);
#pragma unroll
      for (int k = 0; k < limb_tile; ++k) {
        alignas(16) int32_t values[4];
        values[0] = static_cast<int32_t>(basic::ReduceMontgomeryS64Wide(
            basic::detail::__mult_wide<int32_t>(values4.x, w0[k]), q[k],
            inv_q[k]));
        values[1] = static_cast<int32_t>(basic::ReduceMontgomeryS64Wide(
            basic::detail::__mult_wide<int32_t>(values4.y, w0[k]), q[k],
            inv_q[k]));
        values[2] = static_cast<int32_t>(basic::ReduceMontgomeryS64Wide(
            basic::detail::__mult_wide<int32_t>(values4.z, w0[k]), q[k],
            inv_q[k]));
        values[3] = static_cast<int32_t>(basic::ReduceMontgomeryS64Wide(
            basic::detail::__mult_wide<int32_t>(values4.w, w0[k]), q[k],
            inv_q[k]));
        basic::VectorizedMove<int32_t, 4>(temp + k * tile_words + 4 * v, values);
      }
    }
  } else {
#pragma unroll 1
  for (int v = threadIdx.x; v < tile_words / 4; v += threads) {
    const int offset = ((4 * v) / columns) * (degree >> kNumStages) +
                       blockIdx.x * columns + ((4 * v) % columns);
    int64_t acc[limb_tile][4]{};
    int4 values4 = *reinterpret_cast<const int4 *>(src + offset);
    if (len == 12) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
#pragma unroll
#else
#pragma unroll 4
#endif
      for (int j = 0; j < 12; ++j) {
        int4 next_values4 = values4;
        if (j + 1 < 12) {
          next_values4 = *reinterpret_cast<const int4 *>(
              src + ((j + 1) << log_degree) + offset);
        }
#pragma unroll
        for (int k = 0; k < limb_tile; ++k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
          const int32_t weight = weights[row_off[k] + j];
#else
          const int32_t weight = basic::StreamingLoadConst(bw[k] + j);
#endif
          acc[k][0] += basic::detail::__mult_wide<int32_t>(values4.x, weight);
          acc[k][1] += basic::detail::__mult_wide<int32_t>(values4.y, weight);
          acc[k][2] += basic::detail::__mult_wide<int32_t>(values4.z, weight);
          acc[k][3] += basic::detail::__mult_wide<int32_t>(values4.w, weight);
          if constexpr (!kSkipClamp) {
            if (j == 7) {
              const int32_t hq = static_cast<int32_t>(q[k] >> 1);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                ModUpClampAccHi32(acc[k][i], q[k], hq);
              }
            }
          }
        }
        values4 = next_values4;
      }
    } else if (len <= 8) {
#pragma unroll 1
      for (int j = 0; j < len; ++j) {
        int4 next_values4 = values4;
        if (j + 1 < len) {
          next_values4 = *reinterpret_cast<const int4 *>(
              src + ((j + 1) << log_degree) + offset);
        }
#pragma unroll
        for (int k = 0; k < limb_tile; ++k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
          const int32_t weight = weights[row_off[k] + j];
#else
          const int32_t weight = basic::StreamingLoadConst(bw[k] + j);
#endif
          acc[k][0] += basic::detail::__mult_wide<int32_t>(values4.x, weight);
          acc[k][1] += basic::detail::__mult_wide<int32_t>(values4.y, weight);
          acc[k][2] += basic::detail::__mult_wide<int32_t>(values4.z, weight);
          acc[k][3] += basic::detail::__mult_wide<int32_t>(values4.w, weight);
        }
        values4 = next_values4;
      }
    } else {
#pragma unroll 1
      for (int j = 0; j < len; ++j) {
        int4 next_values4 = values4;
        if (j + 1 < len) {
          next_values4 = *reinterpret_cast<const int4 *>(
              src + ((j + 1) << log_degree) + offset);
        }
#pragma unroll
        for (int k = 0; k < limb_tile; ++k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
          const int32_t weight = weights[row_off[k] + j];
#else
          const int32_t weight = basic::StreamingLoadConst(bw[k] + j);
#endif
          acc[k][0] += basic::detail::__mult_wide<int32_t>(values4.x, weight);
          acc[k][1] += basic::detail::__mult_wide<int32_t>(values4.y, weight);
          acc[k][2] += basic::detail::__mult_wide<int32_t>(values4.z, weight);
          acc[k][3] += basic::detail::__mult_wide<int32_t>(values4.w, weight);
          if constexpr (!kSkipClamp) {
            if (j >= 7 && (j & 3) == 3 && j + 1 < len) {
              const int32_t hq = static_cast<int32_t>(q[k] >> 1);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                ModUpClampAccHi32(acc[k][i], q[k], hq);
              }
            }
          }
        }
        values4 = next_values4;
      }
    }
#pragma unroll
    for (int k = 0; k < limb_tile; ++k) {
      alignas(16) int32_t values[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        values[i] = static_cast<int32_t>(
            basic::ReduceMontgomeryS64Wide(acc[k][i], q[k], inv_q[k]));
      }
      basic::VectorizedMove<int32_t, 4>(temp + k * tile_words + 4 * v, values);
    }
  }
  }
  __syncthreads();

#pragma unroll
  for (int k = 0; k < limb_tile; ++k) {
    if (k >= active)
      break;
    const word prime = q[k];
    const int32_t inv_prime = inv_q[k];
    const int y = y_idx[k];
    const int tw_y = y + (y >= num_q ? tw_extra : 0);
    int final_tw_idx = (1 << (kNumStages - kStageMerging)) + stage_group_idx;
    int tw_idx = final_tw_idx >> (kNumStages - kStageMerging);
    int sm_log_stride = kNumStages - kStageMerging + kLogWarpBatching;
    constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
    const int dst_idx =
        batch_idx +
        (stage_group_idx << ((log_degree - kNumStages) + kStageMerging)) +
        (blockIdx.x << kLogWarpBatching);

    if constexpr (kShoup) {
      uint32_t *utemp = reinterpret_cast<uint32_t *>(temp);
      uint32_t local[kPerThreadElems];
#pragma unroll
      for (int i = 0; i < kPerThreadElems; ++i)
        local[i] = utemp[k * tile_words + threadIdx.x + i * threads];
      __syncthreads();
      const uint2 *w = twiddles_shoup + tw_y * kShoupStride;
      uint32_t *dst_limb = batch.dst[d] + y * degree;

      MultiRadixNTTFirstShoup<kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                            prime);
#pragma unroll
      for (int j = 0; j < kPerThreadElems; j++) {
        const int sm_idx = threadIdx.x + (j << sm_log_stride);
        if constexpr (kUseSwiz)
          utemp[SwizNTT7(sm_idx)] = local[j];
        else
          utemp[sm_idx] = local[j];
      }
      __syncthreads();
      sm_log_stride -= kTailStages;

#pragma unroll
      for (int i = num_main_iters - 1; i >= 0; i--) {
        int sm_idx =
            ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
            (threadIdx.x & ((1 << sm_log_stride) - 1));
#pragma unroll
        for (int j = 0; j < kPerThreadElems; j++) {
          const int sm_offset = sm_idx + (j << sm_log_stride);
          if constexpr (kUseSwiz)
            local[j] = utemp[SwizNTT7(sm_offset)];
          else
            local[j] = utemp[sm_offset];
        }
        int stage_tw_idx = final_tw_idx >> (kStageMerging * i);
        MultiRadixNTTShoup<kPerThreadElems, kStageMerging>(local, stage_tw_idx,
                                                           w, prime);
        if (i == 0) break;
#pragma unroll
        for (int j = 0; j < kPerThreadElems; j++) {
          const int sm_offset = sm_idx + (j << sm_log_stride);
          if constexpr (kUseSwiz)
            utemp[SwizNTT7(sm_offset)] = local[j];
          else
            utemp[sm_offset] = local[j];
        }
        __syncthreads();
        sm_log_stride -= kStageMerging;
      }
#pragma unroll
      for (int i = 0; i < kPerThreadElems; i++) {
        dst_limb[dst_idx + (i << (log_degree - kNumStages))] = local[i];
      }
    } else {
      int32_t local[kPerThreadElems];
#pragma unroll
      for (int i = 0; i < kPerThreadElems; ++i)
        local[i] = temp[k * tile_words + threadIdx.x + i * threads];
      __syncthreads();
      const word *w = twiddles + tw_y * degree;
      int32_t *dst_limb = reinterpret_cast<int32_t *>(batch.dst[d]) + y * degree;

      MultiRadixNTTFirst<word, kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                             prime, inv_prime);
      for (int j = 0; j < kPerThreadElems; j++) {
        const int sm_idx = threadIdx.x + (j << sm_log_stride);
        if constexpr (kUseSwiz)
          temp[SwizNTT7(sm_idx)] = local[j];
        else
          temp[sm_idx] = local[j];
      }
      __syncthreads();
      sm_log_stride -= kTailStages;

#pragma unroll
      for (int i = num_main_iters - 1; i >= 0; i--) {
        int sm_idx =
            ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
            (threadIdx.x & ((1 << sm_log_stride) - 1));
        for (int j = 0; j < kPerThreadElems; j++) {
          const int sm_offset = sm_idx + (j << sm_log_stride);
          if constexpr (kUseSwiz)
            local[j] = temp[SwizNTT7(sm_offset)];
          else
            local[j] = temp[sm_offset];
        }
        int stage_tw_idx = final_tw_idx >> (kStageMerging * i);
        MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, stage_tw_idx,
                                                            w, prime, inv_prime);
        if (i == 0) break;
        for (int j = 0; j < kPerThreadElems; j++) {
          const int sm_offset = sm_idx + (j << sm_log_stride);
          if constexpr (kUseSwiz)
            temp[SwizNTT7(sm_offset)] = local[j];
          else
            temp[sm_offset] = local[j];
        }
        __syncthreads();
        sm_log_stride -= kStageMerging;
      }
      for (int i = 0; i < kPerThreadElems; i++) {
        dst_limb[dst_idx + (i << (log_degree - kNumStages))] = local[i];
      }
    }
  }
}
} // namespace cheddar::kernel
