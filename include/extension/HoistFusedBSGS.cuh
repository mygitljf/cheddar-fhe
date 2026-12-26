#pragma once

#include <cstdint>
#include <type_traits>

#include "common/Basic.cuh"
#include "common/ConstantMemory.cuh"
#include "common/ModUpSlices.h"
#include "common/SeededKey.cuh"
#include "extension/HoistFusedTileMap.h"

namespace cheddar {
namespace kernel {

constexpr int kFusedMaxGS = 8;
constexpr int kFusedMaxBS = 8;
constexpr int kBSGSMaxBS = 32;
constexpr int kBSGSMaxPlaintexts = 128;
constexpr int kFusedMaxKM = 4;
constexpr int kHoistBlockSize = 256;

// Adjacent lane groups represent the same coefficients and different GS tiles.
// For fused key switching, group zero produces each BS result once and shuffles
// distribute it. Per-thread state is bounded by the GS tile, independent of BS.
struct HoistWarpTile {
  int index;
  int group;
  int source_lane;

  __device__ __forceinline__ explicit HoistWarpTile(int log_lanes) {
    const int mask = (1 << log_lanes) - 1;
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    source_lane = threadIdx.x & mask;
    index = ((global_thread >> 5) << log_lanes) + source_lane;
    group = (threadIdx.x & 31) >> log_lanes;
  }

  template <typename word>
  __device__ __forceinline__ word Broadcast(word value) const {
    if constexpr (sizeof(word) == 8) {
      return static_cast<word>(__shfl_sync(
          0xffffffffu, static_cast<unsigned long long>(value), source_lane));
    } else {
      return __shfl_sync(0xffffffffu, value, source_lane);
    }
  }
};

template <typename word>
__device__ __forceinline__ word LoadHoistPlaintext(const word *src,
                                                   size_t index,
                                                   int log_stride) {
  // Packed values are reused by neighboring coefficients; keep them in L1/RO.
  if (log_stride != 0) return __ldg(src + (index >> log_stride));
  return basic::StreamingLoad(src + index);
}

// A change at index i is compatible with 2^s-sized constant runs exactly when
// i is divisible by 2^s. A run may span one entire RNS limb.
template <typename word>
__global__ void FindPlaintextCompressionLog(const word *src, int size,
                                            int log_degree,
                                            uint32_t *common_log) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  int valid_log = log_degree;
  if (i < size && (i & ((1 << log_degree) - 1)) != 0 && src[i] != src[i - 1]) {
    valid_log = __ffs(i) - 1;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int other = __shfl_down_sync(0xffffffffu, valid_log, offset);
    valid_log = valid_log < other ? valid_log : other;
  }
  if ((threadIdx.x & 31) == 0 && valid_log < log_degree) {
    atomicMin(common_log, static_cast<uint32_t>(valid_log));
  }
}

template <typename word>
__global__ void PackPlaintext(word *dst, const word *src, int size, int log) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) dst[i] = src[i << log];
}

// Compressed single-giant plaintext accumulator (used by EvaluateSingleAccum
// and MultPlaintext when WHET plaintext compression is active).
template <typename word>
struct SingleAccumPack {
  int log_stride = 0;
  const word *baby_b[kFusedMaxBS]{};
  const word *baby_a[kFusedMaxBS]{};
  const word *plaintext[kFusedMaxBS]{};
  word *dst_b = nullptr;
  word *dst_a = nullptr;
};

template <typename word>
__global__ void GSSingleAccumCompressedKernel(
    const __grid_constant__ SingleAccumPack<word> ptrs, int num_bs,
    bool accumulate, const word *primes,
    const make_signed_t<word> *inv_primes, int total_size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_size) return;
  const int prime_index = i >> cm_log_degree();
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const auto montgomery = basic::StreamingLoadConst(inv_primes + prime_index);
  word sum_b = 0;
  word sum_a = 0;
  for (int b = 0; b < num_bs; ++b) {
    const word *pt = ptrs.plaintext[b];
    if (pt == nullptr) continue;
    const word m = LoadHoistPlaintext<word>(pt, static_cast<size_t>(i),
                                            ptrs.log_stride);
    const word bb = ptrs.baby_b[b][i];
    const word ba = ptrs.baby_a[b][i];
    sum_b = basic::Add(sum_b, basic::MultMontgomery(bb, m, prime, montgomery),
                       prime);
    sum_a = basic::Add(sum_a, basic::MultMontgomery(ba, m, prime, montgomery),
                       prime);
  }
  if (accumulate) {
    sum_b = basic::Add(sum_b, ptrs.dst_b[i], prime);
    sum_a = basic::Add(sum_a, ptrs.dst_a[i], prime);
  }
  ptrs.dst_b[i] = sum_b;
  ptrs.dst_a[i] = sum_a;
}

// Warp-cooperative fused BSGS descriptor for stored / resident-ax EVKs.
template <typename word>
struct BSGSWarpStoredPack {
  int log_stride = 0;
  int digit_offset = 0;
  const word *modup[kFusedMaxKM]{};
  const word *key_b[kBSGSMaxBS * kFusedMaxKM]{};
  const word *key_a[kBSGSMaxBS * kFusedMaxKM]{};
  const word *plaintext[kBSGSMaxPlaintexts]{};
  word *dst_b[kFusedMaxGS]{};
  word *dst_a[kFusedMaxGS]{};
  int key_extra[kBSGSMaxBS]{};
  uint32_t galois[kBSGSMaxBS]{};
  ModUpOriginalSlices<word> original_slices{};
};
static_assert(sizeof(BSGSWarpStoredPack<uint64_t>) + 128 < 4096,
              "BSGSWarpStoredPack exceeds 4 KiB CUDA parameter budget");

template <typename word, int GSPerLane, bool kUseOrigSlices>
__global__ void BSGSWarpFusedStoredKernel(
    const __grid_constant__ BSGSWarpStoredPack<word> ptrs, int num_bs,
    int num_gs, int num_digits, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q, const word *pseudo_b,
    const word *zero_a, int log_lanes) {
  const HoistWarpTile tile(log_lanes);
  const int i = tile.index;
  word sums_b[GSPerLane]{};
  word sums_a[GSPerLane]{};
  const int log_degree = cm_log_degree();
  const int prime_index = i >> log_degree;
  const int limb_offset = prime_index << log_degree;
  const uint32_t reversed =
      basic::BitReverse(i - limb_offset, log_degree + 1) + 1;
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const auto montgomery = basic::StreamingLoadConst(inv_primes + prime_index);

  for (int b = 0; b < num_bs; ++b) {
    word result_b = 0;
    word result_a = 0;
    if (tile.group == 0) {
      if (ptrs.key_a[b * kFusedMaxKM] == nullptr) {
        if (prime_index < num_q) {
          result_b = pseudo_b[i];
          result_a = zero_a[i];
        }
      } else {
        const int src = limb_offset +
                        basic::BitReverse(reversed * ptrs.galois[b] - 1,
                                          log_degree + 1);
        const int key_index =
            src + (prime_index >= num_q ? ptrs.key_extra[b] : 0);
        if constexpr (std::is_same_v<word, uint32_t>) {
          uint64_t rb_acc = 0;
          uint64_t ra_acc = 0;
          for (int k = 0; k < num_digits; ++k) {
            const word *m_ptr = ptrs.modup[k];
            if constexpr (kUseOrigSlices) {
              m_ptr = ptrs.original_slices.Select(ptrs.digit_offset + k,
                                                  prime_index, m_ptr);
            }
            const word a = m_ptr[src];
            const int key = b * kFusedMaxKM + k;
            const word kb = basic::StreamingLoad(ptrs.key_b[key] + key_index);
            const word ka = basic::StreamingLoad(ptrs.key_a[key] + key_index);
            rb_acc += static_cast<uint64_t>(a) * kb;
            ra_acc += static_cast<uint64_t>(a) * ka;
          }
          result_b = basic::ReduceMontgomeryU64(rb_acc, prime, montgomery);
          result_a = basic::ReduceMontgomeryU64(ra_acc, prime, montgomery);
        } else {
          for (int k = 0; k < num_digits; ++k) {
            const word *m_ptr = ptrs.modup[k];
            if constexpr (kUseOrigSlices) {
              m_ptr = ptrs.original_slices.Select(ptrs.digit_offset + k,
                                                  prime_index, m_ptr);
            }
            const word a = m_ptr[src];
            const int key = b * kFusedMaxKM + k;
            const word kb = basic::StreamingLoad(ptrs.key_b[key] + key_index);
            const word ka = basic::StreamingLoad(ptrs.key_a[key] + key_index);
            result_b = basic::Add(
                result_b, basic::MultMontgomery(a, kb, prime, montgomery),
                prime);
            result_a = basic::Add(
                result_a, basic::MultMontgomery(a, ka, prime, montgomery),
                prime);
          }
        }
        if (prime_index < num_q) {
          result_b = basic::Add(result_b, pseudo_b[src], prime);
        }
      }
    }
    result_b = tile.Broadcast(result_b);
    result_a = tile.Broadcast(result_a);
#pragma unroll
    for (int g = 0; g < GSPerLane; ++g) {
      const int giant = tile.group * GSPerLane + g;
      if (giant >= num_gs) continue;
      const word *pt = ptrs.plaintext[b * num_gs + giant];
      if (pt == nullptr) continue;
      const word m =
          LoadHoistPlaintext<word>(pt, static_cast<size_t>(i), ptrs.log_stride);
      sums_b[g] = basic::Add(
          sums_b[g], basic::MultMontgomery(result_b, m, prime, montgomery),
          prime);
      sums_a[g] = basic::Add(
          sums_a[g], basic::MultMontgomery(result_a, m, prime, montgomery),
          prime);
    }
  }
#pragma unroll
  for (int g = 0; g < GSPerLane; ++g) {
    const int giant = tile.group * GSPerLane + g;
    if (giant >= num_gs) continue;
    ptrs.dst_b[giant][i] = sums_b[g];
    ptrs.dst_a[giant][i] = sums_a[g];
  }
}

// Coalesced 256-tile SMEM fused BSGS kernels for stored / resident-ax uint32
// EVKs: reads modup, key_b, and key_a contiguously in 128-byte coalesced cache
// lines, performs the bit-reversed automorphism permutation in shared memory,
// and accumulates directly into giant-step outputs with 40-64 registers.
template <int kNumGS, bool kUseOrigSlices>
__global__ void __launch_bounds__(128) BSGSFusedStoredSplitVKernel(
    const __grid_constant__ BSGSWarpStoredPack<uint32_t> ptrs, int num_bs,
    int num_gs, int num_digits, const uint32_t *primes,
    const int32_t *inv_primes, int num_q, int num_total,
    const uint32_t *pseudo_b, const uint32_t *zero_a) {
  static_assert(kNumGS == 1 || kNumGS == 2, "kNumGS must be 1 or 2");
  constexpr int kValsPerWarp = (kNumGS == 1) ? 2 : 4;
  __shared__ uint32_t tiles[4][2][256];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t first = static_cast<size_t>(blockIdx.x) * 256u;
  const int limb = static_cast<int>(first >> log_degree);
  if (limb >= num_total) return;

  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint32_t output_x =
      static_cast<uint32_t>(first) & ((1u << log_degree) - 1u);

  const int giant = (kNumGS == 1) ? 0 : (warp >> 1);
  const int v_base = (kNumGS == 1) ? (warp << 1) : ((warp & 1) << 2);

  uint32_t accum_b[kValsPerWarp]{};
  uint32_t accum_a[kValsPerWarp]{};

#pragma unroll 1
  for (int baby = 0; baby < num_bs; ++baby) {
    const bool is_zero = (ptrs.key_a[baby * kFusedMaxKM] == nullptr);
    if (is_zero) {
      if (limb >= num_q) continue;
      const int load_v0 = warp << 1;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int v = load_v0 + j;
        tiles[0][0][v * 32 + lane] = __ldg(pseudo_b + first + v * 32 + lane);
        tiles[0][1][v * 32 + lane] = __ldg(zero_a + first + v * 32 + lane);
      }
    } else if (warp < num_digits) {
      const uint32_t source_tile =
          hoist_fused::SourceTile(output_x, ptrs.galois[baby], log_degree);
      const size_t src_base = (static_cast<size_t>(limb) << log_degree) +
                              static_cast<size_t>(source_tile) + lane;
      const size_t key_i =
          src_base + (limb >= num_q ? ptrs.key_extra[baby] : 0);
      const uint32_t *m_ptr = ptrs.modup[warp];
      if constexpr (kUseOrigSlices) {
        m_ptr = ptrs.original_slices.Select(ptrs.digit_offset + warp, limb,
                                            m_ptr);
      }
      const int key_slot = baby * kFusedMaxKM + warp;
      const uint32_t *kb_ptr = ptrs.key_b[key_slot] + key_i;
      const uint32_t *ka_ptr = ptrs.key_a[key_slot] + key_i;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t mv = m_ptr[src_base + v * 32];
        const uint32_t kb = basic::StreamingLoad(kb_ptr + v * 32);
        const uint32_t ka = basic::StreamingLoad(ka_ptr + v * 32);
        uint32_t rb = basic::MultMontgomery(mv, kb, q, qi);
        const uint32_t ra = basic::MultMontgomery(mv, ka, q, qi);
        if (warp == 0 && limb < num_q) {
          rb = basic::Add(rb, pseudo_b[src_base + v * 32], q);
        }
        tiles[warp][0][v * 32 + lane] = rb;
        tiles[warp][1][v * 32 + lane] = ra;
      }
    }
    __syncthreads();

    const uint32_t *pt = ptrs.plaintext[baby * num_gs + giant];
    if (pt != nullptr) {
#pragma unroll
      for (int j = 0; j < kValsPerWarp; ++j) {
        const int v = v_base + j;
        const uint32_t source =
            is_zero ? static_cast<uint32_t>(v * 32 + lane)
                    : hoist_fused::SourceWithinTile(
                          output_x + static_cast<uint32_t>(v * 32 + lane),
                          ptrs.galois[baby], log_degree);
        uint32_t b = tiles[0][0][source];
        uint32_t a = tiles[0][1][source];
        if (!is_zero) {
#pragma unroll
          for (int s = 1; s < 4; ++s) {
            if (s < num_digits) {
              b = basic::Add(b, tiles[s][0][source], q);
              a = basic::Add(a, tiles[s][1][source], q);
            }
          }
        }
        const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
        const uint32_t m =
            LoadHoistPlaintext<uint32_t>(pt, output_i, ptrs.log_stride);
        accum_b[j] =
            basic::Add(accum_b[j], basic::MultMontgomery(b, m, q, qi), q);
        accum_a[j] =
            basic::Add(accum_a[j], basic::MultMontgomery(a, m, q, qi), q);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kValsPerWarp; ++j) {
    const int v = v_base + j;
    const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
    ptrs.dst_b[giant][output_i] = accum_b[j];
    ptrs.dst_a[giant][output_i] = accum_a[j];
  }
}

template <int kGSPerWarp, int kCoopWarps, bool kSingleDigit,
          bool kUseOrigSlices>
__global__ void __launch_bounds__(128) BSGSFusedStoredTileKernel(
    const __grid_constant__ BSGSWarpStoredPack<uint32_t> ptrs, int num_bs,
    int num_gs, int num_digits, const uint32_t *primes,
    const int32_t *inv_primes, int num_q, int num_total,
    const uint32_t *pseudo_b, const uint32_t *zero_a) {
  static_assert(kCoopWarps == 1 || kCoopWarps == 2 || kCoopWarps == 4,
                "kCoopWarps must divide 4");
  static_assert(kGSPerWarp == 1 || kGSPerWarp == 2,
                "kGSPerWarp must be 1 or 2");
  constexpr int kTilesPerBlock = 4 / kCoopWarps;
  __shared__ uint32_t tiles[kTilesPerBlock][kCoopWarps][2][256];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = warp / kCoopWarps;
  const int sub = warp % kCoopWarps;
  const int log_degree = cm_log_degree();
  const size_t first =
      (static_cast<size_t>(blockIdx.x) * kTilesPerBlock + group) * 256u;
  const int limb = static_cast<int>(first >> log_degree);
  if (limb >= num_total) return;

  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint32_t output_x =
      static_cast<uint32_t>(first) & ((1u << log_degree) - 1u);

  uint32_t accum_b[kGSPerWarp][8]{};
  uint32_t accum_a[kGSPerWarp][8]{};

#pragma unroll 1
  for (int baby = 0; baby < num_bs; ++baby) {
    const bool is_zero = (ptrs.key_a[baby * kFusedMaxKM] == nullptr);
    if (is_zero) {
      if (limb >= num_q) continue;
      if (sub == 0) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          tiles[group][0][0][v * 32 + lane] =
              __ldg(pseudo_b + first + v * 32 + lane);
          tiles[group][0][1][v * 32 + lane] =
              __ldg(zero_a + first + v * 32 + lane);
        }
      }
    } else {
      const uint32_t source_tile =
          hoist_fused::SourceTile(output_x, ptrs.galois[baby], log_degree);
      const size_t src_base = (static_cast<size_t>(limb) << log_degree) +
                              static_cast<size_t>(source_tile) + lane;
      const size_t key_i =
          src_base + (limb >= num_q ? ptrs.key_extra[baby] : 0);

      if constexpr (kSingleDigit) {
        if (sub < num_digits) {
          const uint32_t *m_ptr = ptrs.modup[sub];
          if constexpr (kUseOrigSlices) {
            m_ptr = ptrs.original_slices.Select(ptrs.digit_offset + sub, limb,
                                                m_ptr);
          }
          const int key_slot = baby * kFusedMaxKM + sub;
          const uint32_t *kb_ptr = ptrs.key_b[key_slot] + key_i;
          const uint32_t *ka_ptr = ptrs.key_a[key_slot] + key_i;
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const uint32_t mv = m_ptr[src_base + v * 32];
            const uint32_t kb = basic::StreamingLoad(kb_ptr + v * 32);
            const uint32_t ka = basic::StreamingLoad(ka_ptr + v * 32);
            uint32_t rb = basic::MultMontgomery(mv, kb, q, qi);
            const uint32_t ra = basic::MultMontgomery(mv, ka, q, qi);
            if (sub == 0 && limb < num_q) {
              rb = basic::Add(rb, pseudo_b[src_base + v * 32], q);
            }
            tiles[group][sub][0][v * 32 + lane] = rb;
            tiles[group][sub][1][v * 32 + lane] = ra;
          }
        }
      } else {
        uint64_t rb_acc[8]{};
        uint64_t ra_acc[8]{};
        bool did_any = false;
#pragma unroll 1
        for (int digit = sub; digit < kFusedMaxKM; digit += kCoopWarps) {
          if (digit >= num_digits) break;
          did_any = true;
          const uint32_t *m_ptr = ptrs.modup[digit];
          if constexpr (kUseOrigSlices) {
            m_ptr = ptrs.original_slices.Select(ptrs.digit_offset + digit, limb,
                                                m_ptr);
          }
          const int key_slot = baby * kFusedMaxKM + digit;
          const uint32_t *kb_ptr = ptrs.key_b[key_slot] + key_i;
          const uint32_t *ka_ptr = ptrs.key_a[key_slot] + key_i;
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const uint32_t mv = m_ptr[src_base + v * 32];
            const uint32_t kb = basic::StreamingLoad(kb_ptr + v * 32);
            const uint32_t ka = basic::StreamingLoad(ka_ptr + v * 32);
            rb_acc[v] += static_cast<uint64_t>(mv) * kb;
            ra_acc[v] += static_cast<uint64_t>(mv) * ka;
          }
        }
        if (did_any) {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            uint32_t rb = basic::ReduceMontgomeryU64(rb_acc[v], q, qi);
            const uint32_t ra = basic::ReduceMontgomeryU64(ra_acc[v], q, qi);
            if (sub == 0 && limb < num_q) {
              rb = basic::Add(rb, pseudo_b[src_base + v * 32], q);
            }
            tiles[group][sub][0][v * 32 + lane] = rb;
            tiles[group][sub][1][v * 32 + lane] = ra;
          }
        }
      }
    }

    if constexpr (kCoopWarps == 1) {
      __syncwarp();
    } else {
      __syncthreads();
    }

#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t source =
          is_zero ? static_cast<uint32_t>(v * 32 + lane)
                  : hoist_fused::SourceWithinTile(
                        output_x + static_cast<uint32_t>(v * 32 + lane),
                        ptrs.galois[baby], log_degree);
      uint32_t b = tiles[group][0][0][source];
      uint32_t a = tiles[group][0][1][source];
      if constexpr (kCoopWarps > 1) {
        if (!is_zero) {
#pragma unroll
          for (int s = 1; s < kCoopWarps; ++s) {
            if (s < num_digits) {
              b = basic::Add(b, tiles[group][s][0][source], q);
              a = basic::Add(a, tiles[group][s][1][source], q);
            }
          }
        }
      }
      const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
#pragma unroll
      for (int g = 0; g < kGSPerWarp; ++g) {
        const int giant = sub * kGSPerWarp + g;
        if (giant >= num_gs) continue;
        const uint32_t *pt = ptrs.plaintext[baby * num_gs + giant];
        if (pt == nullptr) continue;
        const uint32_t m =
            LoadHoistPlaintext<uint32_t>(pt, output_i, ptrs.log_stride);
        accum_b[g][v] =
            basic::Add(accum_b[g][v], basic::MultMontgomery(b, m, q, qi), q);
        accum_a[g][v] =
            basic::Add(accum_a[g][v], basic::MultMontgomery(a, m, q, qi), q);
      }
    }

    if constexpr (kCoopWarps == 1) {
      __syncwarp();
    } else {
      __syncthreads();
    }
  }

#pragma unroll
  for (int g = 0; g < kGSPerWarp; ++g) {
    const int giant = sub * kGSPerWarp + g;
    if (giant >= num_gs) continue;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
      ptrs.dst_b[giant][output_i] = accum_b[g][v];
      ptrs.dst_a[giant][output_i] = accum_a[g][v];
    }
  }
}

template <typename word>
void LaunchBSGSWarpFusedStored(const BSGSWarpStoredPack<word> &ptrs, int num_bs,
                               int num_gs, int num_digits, const word *primes,
                               const make_signed_t<word> *inv_primes, int num_q,
                               int num_total, int degree, const word *pseudo_b,
                               const word *zero_a, int total_size,
                               bool use_original_slices, cudaStream_t stream) {
  if constexpr (std::is_same_v<word, uint32_t>) {
    if (degree % 1024 == 0) {
      auto launch_tile = [&](auto gs_tag, auto coop_tag, auto single_tag) {
        constexpr int kGS = decltype(gs_tag)::value;
        constexpr int kCoop = decltype(coop_tag)::value;
        constexpr bool kSingle = decltype(single_tag)::value;
        constexpr int kTilesPerBlock = 4 / kCoop;
        const int grid = (total_size + kTilesPerBlock * 256 - 1) /
                         (kTilesPerBlock * 256);
        if (use_original_slices) {
          BSGSFusedStoredTileKernel<kGS, kCoop, kSingle, true>
              <<<grid, 128, 0, stream>>>(ptrs, num_bs, num_gs, num_digits,
                                         primes, inv_primes, num_q, num_total,
                                         pseudo_b, zero_a);
        } else {
          BSGSFusedStoredTileKernel<kGS, kCoop, kSingle, false>
              <<<grid, 128, 0, stream>>>(ptrs, num_bs, num_gs, num_digits,
                                         primes, inv_primes, num_q, num_total,
                                         pseudo_b, zero_a);
        }
      };
      auto launch_splitv = [&](auto num_gs_tag) {
        constexpr int kNumGS = decltype(num_gs_tag)::value;
        const int grid = (total_size + 255) / 256;
        if (use_original_slices) {
          BSGSFusedStoredSplitVKernel<kNumGS, true><<<grid, 128, 0, stream>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              num_total, pseudo_b, zero_a);
        } else {
          BSGSFusedStoredSplitVKernel<kNumGS, false><<<grid, 128, 0, stream>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              num_total, pseudo_b, zero_a);
        }
      };
      if (num_gs <= 1) {
        if (num_digits >= 3) {
          launch_splitv(std::integral_constant<int, 1>{});
        } else if (num_digits == 1) {
          launch_tile(std::integral_constant<int, 1>{},
                      std::integral_constant<int, 1>{}, std::true_type{});
        } else {
          launch_tile(std::integral_constant<int, 1>{},
                      std::integral_constant<int, 1>{}, std::false_type{});
        }
      } else if (num_gs == 2) {
        if (num_digits >= 3) {
          launch_splitv(std::integral_constant<int, 2>{});
        } else if (num_digits == 2) {
          launch_tile(std::integral_constant<int, 1>{},
                      std::integral_constant<int, 2>{}, std::true_type{});
        } else {
          launch_tile(std::integral_constant<int, 2>{},
                      std::integral_constant<int, 1>{}, std::true_type{});
        }
      } else if (num_gs <= 4) {
        if (num_digits >= 3) {
          launch_tile(std::integral_constant<int, 1>{},
                      std::integral_constant<int, 4>{}, std::true_type{});
        } else {
          launch_tile(std::integral_constant<int, 2>{},
                      std::integral_constant<int, 2>{}, std::true_type{});
        }
      } else {
        launch_tile(std::integral_constant<int, 2>{},
                    std::integral_constant<int, 4>{}, std::true_type{});
      }
      return;
    }
  }
  const int log_lanes = num_gs > 2 ? 4 : 5;
  const int grid = (total_size / kHoistBlockSize) << (5 - log_lanes);
  if (num_gs <= 4) {
    if (use_original_slices) {
      BSGSWarpFusedStoredKernel<word, 2, true>
          <<<grid, kHoistBlockSize, 0, stream>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              pseudo_b, zero_a, log_lanes);
    } else {
      BSGSWarpFusedStoredKernel<word, 2, false>
          <<<grid, kHoistBlockSize, 0, stream>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              pseudo_b, zero_a, log_lanes);
    }
  } else {
    if (use_original_slices) {
      BSGSWarpFusedStoredKernel<word, 4, true>
          <<<grid, kHoistBlockSize, 0, stream>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              pseudo_b, zero_a, log_lanes);
    } else {
      BSGSWarpFusedStoredKernel<word, 4, false>
          <<<grid, kHoistBlockSize, 0, stream>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              pseudo_b, zero_a, log_lanes);
    }
  }
}

// Warp-cooperative fused BSGS descriptor for cold dense seeded EVKs (uint32_t).
// Every odd automorphism maps a 256-aligned output tile bijectively onto one
// 256-aligned source tile, enabling 8x-amortized ChaCha8 Random8WithMuFast,
// lazy 64-bit digit reduction, and zero-spill warp-cooperative giant splitting.
struct BSGSSeededPack {
  const uint32_t *modup[kFusedMaxKM]{};
  const uint32_t *key_b[kBSGSMaxBS * kFusedMaxKM]{};
  uint32_t seeds[kBSGSMaxBS][8]{};
  const uint32_t *plaintext[kBSGSMaxPlaintexts]{};
  uint32_t *dst_b[kFusedMaxGS]{};
  uint32_t *dst_a[kFusedMaxGS]{};
  int key_extra[kBSGSMaxBS]{};
  uint32_t galois[kBSGSMaxBS]{};
  const uint32_t *baby0_b = nullptr;
  const uint32_t *baby0_a = nullptr;
  const uint32_t *pseudo_b = nullptr;
  const uint32_t *p_prod = nullptr;
  int log_stride = 0;
  int num_bs = 0;
  int num_gs = 0;
  int num_accum = 0;
  int num_q = 0;
  int num_total = 0;
  int prime_offset = 0;
  int digit_offset = 0;
  int zero_index = -1;
  ModUpOriginalSlices<uint32_t> original_slices{};
};
static_assert(sizeof(BSGSSeededPack) + 128 < 4096,
              "BSGSSeededPack exceeds 4 KiB CUDA parameter budget");

template <int kGSPerWarp, int kCoopWarps, bool kSingleDigit,
          bool kUseOrigSlices>
__global__ void __launch_bounds__(128) BSGSFusedSeededKernel(
    const __grid_constant__ BSGSSeededPack pack, const uint32_t *primes,
    const int32_t *inv_primes, const uint64_t *mu_primes) {
  static_assert(kCoopWarps == 1 || kCoopWarps == 2 || kCoopWarps == 4,
                "kCoopWarps must divide 4");
  static_assert(kGSPerWarp == 1 || kGSPerWarp == 2,
                "kGSPerWarp must be 1 or 2");
  constexpr int kTilesPerBlock = 4 / kCoopWarps;
  // Always 4 * 2 * 256 * 4 = 8 KiB shared memory per 128-thread block.
  __shared__ uint32_t tiles[kTilesPerBlock][kCoopWarps][2][256];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = warp / kCoopWarps;
  const int sub = warp % kCoopWarps;
  const int log_degree = cm_log_degree();
  const size_t first =
      (static_cast<size_t>(blockIdx.x) * kTilesPerBlock + group) * 256u;
  const int limb = static_cast<int>(first >> log_degree);
  if (limb >= pack.num_total) return;

  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const uint32_t pp =
      (limb < pack.num_q) ? basic::StreamingLoadConst(pack.p_prod + limb) : 0u;
  const uint32_t output_x =
      static_cast<uint32_t>(first) & ((1u << log_degree) - 1u);

  uint32_t accum_b[kGSPerWarp][8]{};
  uint32_t accum_a[kGSPerWarp][8]{};

#pragma unroll 1
  for (int baby = 0; baby < pack.num_bs; ++baby) {
    if (baby == pack.zero_index) {
      // baby0 is PseudoModUpZeroExtend(input), identically zero on P limbs.
      if (limb >= pack.num_q) continue;
      if (sub == 0) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          tiles[group][0][0][v * 32 + lane] = basic::MultMontgomery(
              __ldg(pack.baby0_b + first + v * 32 + lane), pp, q, qi);
          tiles[group][0][1][v * 32 + lane] = basic::MultMontgomery(
              __ldg(pack.baby0_a + first + v * 32 + lane), pp, q, qi);
        }
      }
    } else {
      const uint32_t source_tile =
          hoist_fused::SourceTile(output_x, pack.galois[baby], log_degree);
      const size_t src_base = (static_cast<size_t>(limb) << log_degree) +
                              static_cast<size_t>(source_tile) + lane;
      const size_t key_i =
          src_base + (limb >= pack.num_q ? pack.key_extra[baby] : 0);
      const size_t absolute =
          key_i + (static_cast<size_t>(pack.prime_offset) << log_degree);
      const uint32_t counter =
          static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u));

      if constexpr (kSingleDigit) {
        if (sub < pack.num_accum) {
          uint32_t random[8];
          seeded::Random8WithMuFast(
              random, pack.seeds[baby], counter,
              static_cast<uint32_t>(pack.digit_offset + sub), q, mu);
          const uint32_t *m_ptr = pack.modup[sub];
          if constexpr (kUseOrigSlices) {
            m_ptr = pack.original_slices.Select(pack.digit_offset + sub, limb,
                                                m_ptr);
          }
          const uint32_t *kb_ptr =
              pack.key_b[baby * kFusedMaxKM + sub] + key_i;
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const uint32_t mv = m_ptr[src_base + v * 32];
            const uint32_t kb = basic::StreamingLoad(kb_ptr + v * 32);
            tiles[group][sub][0][v * 32 + lane] =
                basic::MultMontgomery(mv, kb, q, qi);
            tiles[group][sub][1][v * 32 + lane] =
                basic::MultMontgomery(mv, random[v], q, qi);
          }
          if (sub == 0 && limb < pack.num_q) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              const uint32_t pb = basic::MultMontgomery(
                  __ldg(pack.pseudo_b + src_base + v * 32), pp, q, qi);
              tiles[group][0][0][v * 32 + lane] =
                  basic::Add(tiles[group][0][0][v * 32 + lane], pb, q);
            }
          }
        }
      } else {
        uint64_t rb_acc[8]{};
        uint64_t ra_acc[8]{};
        bool did_any = false;
#pragma unroll 1
        for (int digit = sub; digit < kFusedMaxKM; digit += kCoopWarps) {
          if (digit >= pack.num_accum) break;
          did_any = true;
          uint32_t random[8];
          seeded::Random8WithMuFast(
              random, pack.seeds[baby], counter,
              static_cast<uint32_t>(pack.digit_offset + digit), q, mu);
          const uint32_t *m_ptr = pack.modup[digit];
          if constexpr (kUseOrigSlices) {
            m_ptr = pack.original_slices.Select(pack.digit_offset + digit, limb,
                                                m_ptr);
          }
          const uint32_t *kb_ptr =
              pack.key_b[baby * kFusedMaxKM + digit] + key_i;
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const uint32_t mv = m_ptr[src_base + v * 32];
            const uint32_t kb = basic::StreamingLoad(kb_ptr + v * 32);
            rb_acc[v] += static_cast<uint64_t>(mv) * kb;
            ra_acc[v] += static_cast<uint64_t>(mv) * random[v];
          }
        }
        if (did_any) {
          if (sub == 0 && limb < pack.num_q) {
            if (pack.num_accum >= 4) {
#pragma unroll
              for (int v = 0; v < 8; ++v) basic::ClampU64Hi(rb_acc[v], q);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              rb_acc[v] +=
                  static_cast<uint64_t>(__ldg(pack.pseudo_b + src_base + v * 32)) * pp;
            }
          }
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            tiles[group][sub][0][v * 32 + lane] =
                basic::ReduceMontgomeryU64(rb_acc[v], q, qi);
            tiles[group][sub][1][v * 32 + lane] =
                basic::ReduceMontgomeryU64(ra_acc[v], q, qi);
          }
        }
      }
    }

    if constexpr (kCoopWarps == 1) {
      __syncwarp();
    } else {
      __syncthreads();
    }

#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t source =
          (baby == pack.zero_index)
              ? static_cast<uint32_t>(v * 32 + lane)
              : hoist_fused::SourceWithinTile(
                    output_x + static_cast<uint32_t>(v * 32 + lane),
                    pack.galois[baby], log_degree);
      uint32_t b = tiles[group][0][0][source];
      uint32_t a = tiles[group][0][1][source];
      if constexpr (kCoopWarps > 1) {
        if (baby != pack.zero_index) {
#pragma unroll
          for (int s = 1; s < kCoopWarps; ++s) {
            if (s < pack.num_accum) {
              b = basic::Add(b, tiles[group][s][0][source], q);
              a = basic::Add(a, tiles[group][s][1][source], q);
            }
          }
        }
      }
      const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
#pragma unroll
      for (int g = 0; g < kGSPerWarp; ++g) {
        const int giant = sub * kGSPerWarp + g;
        if (giant >= pack.num_gs) continue;
        const uint32_t *pt = pack.plaintext[baby * pack.num_gs + giant];
        if (pt == nullptr) continue;
        const uint32_t m =
            LoadHoistPlaintext<uint32_t>(pt, output_i, pack.log_stride);
        accum_b[g][v] =
            basic::Add(accum_b[g][v], basic::MultMontgomery(b, m, q, qi), q);
        accum_a[g][v] =
            basic::Add(accum_a[g][v], basic::MultMontgomery(a, m, q, qi), q);
      }
    }

    if constexpr (kCoopWarps == 1) {
      __syncwarp();
    } else {
      __syncthreads();
    }
  }

#pragma unroll
  for (int g = 0; g < kGSPerWarp; ++g) {
    const int giant = sub * kGSPerWarp + g;
    if (giant >= pack.num_gs) continue;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
      pack.dst_b[giant][output_i] = accum_b[g][v];
      pack.dst_a[giant][output_i] = accum_a[g][v];
    }
  }
}

// 4-warp split-V fused BSGS kernel for seeded EVKs when num_gs <= 2 and
// num_accum >= 3: all 4 warps run 1 digit of ChaCha8+KeyMult in parallel
// (zero uint64 accumulators), then split the 8 output values per lane across
// all 4 warps so every warp holds only 2 or 4 output accumulators (higher SM
// occupancy than kCoopWarps=2).
template <int kNumGS, bool kUseOrigSlices, int kDigits = 0>
__global__ void __launch_bounds__(128) BSGSFusedSeededSplitVKernel(
    const __grid_constant__ BSGSSeededPack pack, const uint32_t *primes,
    const int32_t *inv_primes, const uint64_t *mu_primes) {
  static_assert(kNumGS == 1 || kNumGS == 2, "kNumGS must be 1 or 2");
  constexpr int kValsPerWarp = (kNumGS == 1) ? 2 : 4;
  __shared__ uint32_t tiles[4][2][256];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t first = static_cast<size_t>(blockIdx.x) * 256u;
  const int limb = static_cast<int>(first >> log_degree);
  if (limb >= pack.num_total) return;

  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const uint32_t pp =
      (limb < pack.num_q) ? basic::StreamingLoadConst(pack.p_prod + limb) : 0u;
  const uint32_t output_x =
      static_cast<uint32_t>(first) & ((1u << log_degree) - 1u);

  const int giant = (kNumGS == 1) ? 0 : (warp >> 1);
  const int v_base = (kNumGS == 1) ? (warp << 1) : ((warp & 1) << 2);

  uint32_t accum_b[kValsPerWarp]{};
  uint32_t accum_a[kValsPerWarp]{};

#pragma unroll 1
  for (int baby = 0; baby < pack.num_bs; ++baby) {
    if (baby == pack.zero_index) {
      if (limb >= pack.num_q) continue;
      // Distribute the 8 slices across all 4 warps (2 slices per warp).
      const int load_v0 = warp << 1;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int v = load_v0 + j;
        tiles[0][0][v * 32 + lane] = basic::MultMontgomery(
            __ldg(pack.baby0_b + first + v * 32 + lane), pp, q, qi);
        tiles[0][1][v * 32 + lane] = basic::MultMontgomery(
            __ldg(pack.baby0_a + first + v * 32 + lane), pp, q, qi);
      }
    } else {
      const bool active_digit =
          (kDigits > 0) ? (warp < kDigits) : (warp < pack.num_accum);
      if (active_digit) {
        const uint32_t source_tile =
            hoist_fused::SourceTile(output_x, pack.galois[baby], log_degree);
        const size_t src_base = (static_cast<size_t>(limb) << log_degree) +
                                static_cast<size_t>(source_tile) + lane;
        const size_t key_i =
            src_base + (limb >= pack.num_q ? pack.key_extra[baby] : 0);
        const size_t absolute =
            key_i + (static_cast<size_t>(pack.prime_offset) << log_degree);
        const uint32_t counter =
            static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u));
        uint32_t random[8];
        seeded::Random8WithMuFast(
            random, pack.seeds[baby], counter,
            static_cast<uint32_t>(pack.digit_offset + warp), q, mu);
        const uint32_t *m_ptr = pack.modup[warp];
        if constexpr (kUseOrigSlices) {
          m_ptr = pack.original_slices.Select(pack.digit_offset + warp, limb,
                                              m_ptr);
        }
        const uint32_t *kb_ptr =
            pack.key_b[baby * kFusedMaxKM + warp] + key_i;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const uint32_t mv = m_ptr[src_base + v * 32];
          const uint32_t kb = basic::StreamingLoad(kb_ptr + v * 32);
          tiles[warp][0][v * 32 + lane] = basic::MultMontgomery(mv, kb, q, qi);
          tiles[warp][1][v * 32 + lane] =
              basic::MultMontgomery(mv, random[v], q, qi);
        }
        if (warp == 0 && limb < pack.num_q) {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const uint32_t pb = basic::MultMontgomery(
                __ldg(pack.pseudo_b + src_base + v * 32), pp, q, qi);
            tiles[0][0][v * 32 + lane] =
                basic::Add(tiles[0][0][v * 32 + lane], pb, q);
          }
        }
      }
    }
    __syncthreads();

    const uint32_t *pt = pack.plaintext[baby * pack.num_gs + giant];
    if (pt != nullptr) {
      if (baby == pack.zero_index) {
#pragma unroll
        for (int j = 0; j < kValsPerWarp; ++j) {
          const int v = v_base + j;
          const uint32_t source = static_cast<uint32_t>(v * 32 + lane);
          const uint32_t b = tiles[0][0][source];
          const uint32_t a = tiles[0][1][source];
          const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
          const uint32_t m =
              LoadHoistPlaintext<uint32_t>(pt, output_i, pack.log_stride);
          accum_b[j] =
              basic::Add(accum_b[j], basic::MultMontgomery(b, m, q, qi), q);
          accum_a[j] =
              basic::Add(accum_a[j], basic::MultMontgomery(a, m, q, qi), q);
        }
      } else {
#pragma unroll
        for (int j = 0; j < kValsPerWarp; ++j) {
          const int v = v_base + j;
          const uint32_t source = hoist_fused::SourceWithinTile(
              output_x + static_cast<uint32_t>(v * 32 + lane),
              pack.galois[baby], log_degree);
          uint32_t b = tiles[0][0][source];
          uint32_t a = tiles[0][1][source];
          if constexpr (kDigits > 0) {
#pragma unroll
            for (int s = 1; s < kDigits; ++s) {
              b = basic::Add(b, tiles[s][0][source], q);
              a = basic::Add(a, tiles[s][1][source], q);
            }
          } else {
#pragma unroll
            for (int s = 1; s < 4; ++s) {
              if (s < pack.num_accum) {
                b = basic::Add(b, tiles[s][0][source], q);
                a = basic::Add(a, tiles[s][1][source], q);
              }
            }
          }
          const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
          const uint32_t m =
              LoadHoistPlaintext<uint32_t>(pt, output_i, pack.log_stride);
          accum_b[j] =
              basic::Add(accum_b[j], basic::MultMontgomery(b, m, q, qi), q);
          accum_a[j] =
              basic::Add(accum_a[j], basic::MultMontgomery(a, m, q, qi), q);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kValsPerWarp; ++j) {
    const int v = v_base + j;
    const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
    pack.dst_b[giant][output_i] = accum_b[j];
    pack.dst_a[giant][output_i] = accum_a[j];
  }
}

// Keep the shared EVK and plaintext descriptors in the parameter block
// just once. Only the input slices and output pointers vary by ciphertext.
template <int kBatch>
struct BSGSBatchPack {
  static constexpr int kMaxBS = 16;
  static constexpr int kMaxGS = 4;
  struct IO {
    const uint32_t *modup[kFusedMaxKM]{};
    uint32_t *dst_b[kMaxGS]{};
    uint32_t *dst_a[kMaxGS]{};
    const uint32_t *baby0_b = nullptr;
    const uint32_t *baby0_a = nullptr;
    const uint32_t *pseudo_b = nullptr;
    const uint32_t *original = nullptr;
  } ct[kBatch];

  const uint32_t *key_b[kMaxBS * kFusedMaxKM]{};
  uint32_t seeds[kMaxBS][8]{};
  const uint32_t *key_a[kMaxBS * kFusedMaxKM]{};
  const uint32_t *plaintext[kMaxBS * kMaxGS]{};
  const uint32_t *p_prod = nullptr;
  int key_extra[kMaxBS]{}, ax_extra[kMaxBS]{};
  uint32_t galois[kMaxBS]{};
  int orig_start[8]{}, orig_end[8]{};
  int orig_beta = 0;
  int log_stride, num_bs, num_gs, num_accum, num_q, num_total;
  int prime_offset, digit_offset, zero_index;

  __device__ __forceinline__ bool UseOrigSlice(int digit, int limb) const {
    return digit >= 0 && digit < orig_beta && limb >= orig_start[digit] &&
           limb < orig_end[digit];
  }
};
static_assert(sizeof(BSGSBatchPack<8>) + 128 < 4096,
              "BSGSBatchPack<8> exceeds 4 KiB CUDA parameter budget");

// An aligned group of 32 output coefficients always draws one aligned
// group of 32 source coefficients. In bit-reversed order only the top
// five bits vary, and multiplication by the odd Galois factor permutes
// these bits bijectively. Resident keys thus need no shared-memory tile.
template <int kNumGS, int kBatch, int kDigits>
__global__ void __launch_bounds__(128) BSGSFusedStoredBatchKernel(
    const __grid_constant__ BSGSBatchPack<kBatch> pack,
    const uint32_t *primes, const int32_t *inv_primes) {
  const int log_degree = cm_log_degree();
  const int out = blockIdx.x * 128 + threadIdx.x;
  const int limb = out >> log_degree;
  const uint32_t q = primes[limb];
  const int32_t qi = inv_primes[limb];
  const bool aux = (limb >= pack.num_q);
  const uint32_t pp =
      !aux ? basic::StreamingLoadConst(pack.p_prod + limb) : 0u;
  const uint32_t x = out & ((1u << log_degree) - 1u);
  const uint32_t rev = hoist_fused::Reverse(x, log_degree + 1) + 1;
  constexpr bool kLazyGS = (kBatch * kNumGS <= 8);
  constexpr bool kLazyDigits = (kBatch * kNumGS < 32);
  uint64_t acc64_b[kLazyGS ? kBatch : 1][kLazyGS ? kNumGS : 1]{};
  uint64_t acc64_a[kLazyGS ? kBatch : 1][kLazyGS ? kNumGS : 1]{};
  uint32_t acc_b[kLazyGS ? 1 : kBatch][kLazyGS ? 1 : kNumGS]{};
  uint32_t acc_a[kLazyGS ? 1 : kBatch][kLazyGS ? 1 : kNumGS]{};
#pragma unroll 1
  for (int baby = 0; baby < pack.num_bs; ++baby) {
    if constexpr (kLazyGS) {
      if (baby >= 4 && (baby & 1) == 0) {
#pragma unroll
        for (int c = 0; c < kBatch; ++c) {
#pragma unroll
          for (int g = 0; g < kNumGS; ++g) {
            basic::ClampU64Hi(acc64_b[c][g], q);
            basic::ClampU64Hi(acc64_a[c][g], q);
          }
        }
      }
    }
    uint32_t b[kBatch]{}, a[kBatch]{};
    if (baby == pack.zero_index) {
      if (aux) continue;
#pragma unroll
      for (int c = 0; c < kBatch; ++c) {
        b[c] = basic::MultMontgomery(pack.ct[c].baby0_b[out], pp, q, qi);
        a[c] = basic::MultMontgomery(pack.ct[c].baby0_a[out], pp, q, qi);
      }
    } else {
      const int src = (limb << log_degree) +
          hoist_fused::Reverse(rev * pack.galois[baby] - 1, log_degree + 1);
      const int key_i = src + (aux ? pack.key_extra[baby] : 0);
      const int ax_i = src + (aux ? pack.ax_extra[baby] : 0);
      if constexpr (kLazyDigits) {
        uint64_t b_acc[kBatch]{}, a_acc[kBatch]{};
#pragma unroll
        for (int d = 0; d < kDigits; ++d) {
          const int k = baby * kFusedMaxKM + d;
          const uint32_t kb = basic::StreamingLoad(pack.key_b[k] + key_i);
          const uint32_t ka = basic::StreamingLoad(pack.key_a[k] + ax_i);
          const bool in_orig = pack.UseOrigSlice(pack.digit_offset + d, limb);
#pragma unroll
          for (int c = 0; c < kBatch; ++c) {
            const uint32_t *m_ptr =
                in_orig ? pack.ct[c].original : pack.ct[c].modup[d];
            const uint32_t m = m_ptr[src];
            b_acc[c] += static_cast<uint64_t>(m) * kb;
            a_acc[c] += static_cast<uint64_t>(m) * ka;
          }
        }
#pragma unroll
        for (int c = 0; c < kBatch; ++c) {
          if (!aux) {
            if constexpr (kDigits >= 4) basic::ClampU64Hi(b_acc[c], q);
            b_acc[c] += static_cast<uint64_t>(pack.ct[c].pseudo_b[src]) * pp;
          }
          b[c] = basic::ReduceMontgomeryU64(b_acc[c], q, qi);
          a[c] = basic::ReduceMontgomeryU64(a_acc[c], q, qi);
        }
      } else {
#pragma unroll
        for (int d = 0; d < kDigits; ++d) {
          const int k = baby * kFusedMaxKM + d;
          const uint32_t kb = basic::StreamingLoad(pack.key_b[k] + key_i);
          const uint32_t ka = basic::StreamingLoad(pack.key_a[k] + ax_i);
          const bool in_orig = pack.UseOrigSlice(pack.digit_offset + d, limb);
#pragma unroll
          for (int c = 0; c < kBatch; ++c) {
            const uint32_t *m_ptr =
                in_orig ? pack.ct[c].original : pack.ct[c].modup[d];
            const uint32_t m = m_ptr[src];
            const uint32_t pb = basic::MultMontgomery(m, kb, q, qi);
            const uint32_t pa = basic::MultMontgomery(m, ka, q, qi);
            b[c] = (d == 0) ? pb : basic::Add(b[c], pb, q);
            a[c] = (d == 0) ? pa : basic::Add(a[c], pa, q);
          }
        }
        if (!aux) {
#pragma unroll
          for (int c = 0; c < kBatch; ++c) {
            const uint32_t pb =
                basic::MultMontgomery(pack.ct[c].pseudo_b[src], pp, q, qi);
            b[c] = basic::Add(b[c], pb, q);
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < kNumGS; ++g) {
      const uint32_t *pt = pack.plaintext[baby * kNumGS + g];
      if (pt == nullptr) continue;
      const uint32_t m = LoadHoistPlaintext(pt, out, pack.log_stride);
#pragma unroll
      for (int c = 0; c < kBatch; ++c) {
        if constexpr (kLazyGS) {
          acc64_b[c][g] += static_cast<uint64_t>(b[c]) * m;
          acc64_a[c][g] += static_cast<uint64_t>(a[c]) * m;
        } else {
          acc_b[c][g] = basic::Add(acc_b[c][g], basic::MultMontgomery(b[c], m, q, qi), q);
          acc_a[c][g] = basic::Add(acc_a[c][g], basic::MultMontgomery(a[c], m, q, qi), q);
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < kBatch; ++c) {
#pragma unroll
    for (int g = 0; g < kNumGS; ++g) {
      if constexpr (kLazyGS) {
        pack.ct[c].dst_b[g][out] = basic::ReduceMontgomeryU64(acc64_b[c][g], q, qi);
        pack.ct[c].dst_a[g][out] = basic::ReduceMontgomeryU64(acc64_a[c][g], q, qi);
      } else {
        pack.ct[c].dst_b[g][out] = acc_b[c][g];
        pack.ct[c].dst_a[g][out] = acc_a[c][g];
      }
    }
  }
}

template <int kBatch>
inline void LaunchStoredBatch(const BSGSBatchPack<kBatch> &pack,
                              const uint32_t *primes, const int32_t *inv_primes,
                              int total_size, cudaStream_t stream) {
  auto launch = [&](auto gs_tag) {
    constexpr int kGS = decltype(gs_tag)::value;
    if constexpr (kBatch == 8 && kGS == 4) {
      BSGSFusedStoredBatchKernel<kGS, kBatch, 2>
          <<<total_size / 128, 128, 0, stream>>>(pack, primes, inv_primes);
    } else if (pack.num_accum == 2) {
      BSGSFusedStoredBatchKernel<kGS, kBatch, 2>
          <<<total_size / 128, 128, 0, stream>>>(pack, primes, inv_primes);
    } else {
      BSGSFusedStoredBatchKernel<kGS, kBatch, 4>
          <<<total_size / 128, 128, 0, stream>>>(pack, primes, inv_primes);
    }
  };
  if (pack.num_gs == 1) launch(std::integral_constant<int, 1>{});
  else if (pack.num_gs == 2) launch(std::integral_constant<int, 2>{});
  else launch(std::integral_constant<int, 4>{});
}

// One warp per digit generates the seeded EVK and reads bx once for all
// ciphertexts. After the barrier the four warps split the giant steps
// and the eight output values, sharing each plaintext across the batch.
// Four ciphertexts use 32 KiB per block. A three-block launch bound
// avoids spilling the two-GS variant on sm_120. Keep the original
// single-CT launch bound separate to preserve its register allocation.
template <int kNumGS, int kBatch, int kDigits = 0>
__global__ void __launch_bounds__(128, kBatch == 4 ? 3 : 1)
BSGSFusedSeededBatchKernel(
    const __grid_constant__ BSGSBatchPack<kBatch> pack,
    const uint32_t *primes, const int32_t *inv_primes,
    const uint64_t *mu_primes) {
  static_assert(kNumGS == 1 || kNumGS == 2 || kNumGS == 4);
  constexpr int kValsPerWarp = 2 * kNumGS;
  __shared__ uint32_t tiles[kBatch][4][2][256];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t first = static_cast<size_t>(blockIdx.x) * 256u;
  const int limb = static_cast<int>(first >> log_degree);
  if (limb >= pack.num_total) return;

  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const uint32_t pp =
      (limb < pack.num_q) ? basic::StreamingLoadConst(pack.p_prod + limb) : 0u;
  const bool in_orig = pack.UseOrigSlice(pack.digit_offset + warp, limb);
  const uint32_t output_x =
      static_cast<uint32_t>(first) & ((1u << log_degree) - 1u);

  const int giant = warp / (4 / kNumGS);
  const int v_base = (warp * kValsPerWarp) % 8;

  uint32_t accum_b[kBatch][kValsPerWarp]{};
  uint32_t accum_a[kBatch][kValsPerWarp]{};

#pragma unroll 1
  for (int baby = 0; baby < pack.num_bs; ++baby) {
    if (baby == pack.zero_index) {
      if (limb >= pack.num_q) continue;
      // Distribute the 8 slices across all 4 warps (2 slices per warp).
      const int load_v0 = warp << 1;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int v = load_v0 + j;
#pragma unroll
        for (int c = 0; c < kBatch; ++c) {
          const auto &io = pack.ct[c];
          tiles[c][0][0][v * 32 + lane] = basic::MultMontgomery(
              __ldg(io.baby0_b + first + v * 32 + lane), pp, q, qi);
          tiles[c][0][1][v * 32 + lane] = basic::MultMontgomery(
              __ldg(io.baby0_a + first + v * 32 + lane), pp, q, qi);
        }
      }
    } else {
      const bool active_digit =
          (kDigits > 0) ? (warp < kDigits) : (warp < pack.num_accum);
      if (active_digit) {
        const uint32_t source_tile =
            hoist_fused::SourceTile(output_x, pack.galois[baby], log_degree);
        const size_t src_base = (static_cast<size_t>(limb) << log_degree) +
                                static_cast<size_t>(source_tile) + lane;
        const size_t key_i =
            src_base + (limb >= pack.num_q ? pack.key_extra[baby] : 0);
        const size_t absolute =
            key_i + (static_cast<size_t>(pack.prime_offset) << log_degree);
        const uint32_t counter =
            static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u));
        uint32_t random[8];
        seeded::Random8WithMuFast(
            random, pack.seeds[baby], counter,
            static_cast<uint32_t>(pack.digit_offset + warp), q, mu);
        const uint32_t *kb_ptr = pack.key_b[baby * kFusedMaxKM + warp] + key_i;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const uint32_t kb = basic::StreamingLoad(kb_ptr + v * 32);
#pragma unroll
          for (int c = 0; c < kBatch; ++c) {
            const auto &io = pack.ct[c];
            const uint32_t *m_ptr = in_orig ? io.original : io.modup[warp];
            const uint32_t mv = m_ptr[src_base + v * 32];
            tiles[c][warp][0][v * 32 + lane] =
                basic::MultMontgomery(mv, kb, q, qi);
            tiles[c][warp][1][v * 32 + lane] =
                basic::MultMontgomery(mv, random[v], q, qi);
          }
        }
        if (warp == 0 && limb < pack.num_q) {
#pragma unroll
          for (int c = 0; c < kBatch; ++c) {
            const uint32_t *pb_ptr = pack.ct[c].pseudo_b + src_base;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              const uint32_t pb =
                  basic::MultMontgomery(__ldg(pb_ptr + v * 32), pp, q, qi);
              tiles[c][0][0][v * 32 + lane] =
                  basic::Add(tiles[c][0][0][v * 32 + lane], pb, q);
            }
          }
        }
      }
    }
    __syncthreads();

    const uint32_t *pt = pack.plaintext[baby * pack.num_gs + giant];
    if (pt != nullptr) {
      if (baby == pack.zero_index) {
#pragma unroll
        for (int j = 0; j < kValsPerWarp; ++j) {
          const int v = v_base + j;
          const uint32_t source = static_cast<uint32_t>(v * 32 + lane);
          const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
          const uint32_t m =
              LoadHoistPlaintext<uint32_t>(pt, output_i, pack.log_stride);
#pragma unroll
          for (int c = 0; c < kBatch; ++c) {
            const uint32_t b = tiles[c][0][0][source];
            const uint32_t a = tiles[c][0][1][source];
            accum_b[c][j] = basic::Add(accum_b[c][j],
                                       basic::MultMontgomery(b, m, q, qi), q);
            accum_a[c][j] = basic::Add(accum_a[c][j],
                                       basic::MultMontgomery(a, m, q, qi), q);
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < kValsPerWarp; ++j) {
          const int v = v_base + j;
          const uint32_t source = hoist_fused::SourceWithinTile(
              output_x + static_cast<uint32_t>(v * 32 + lane),
              pack.galois[baby], log_degree);
          const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
          const uint32_t m =
              LoadHoistPlaintext<uint32_t>(pt, output_i, pack.log_stride);
#pragma unroll
          for (int c = 0; c < kBatch; ++c) {
            uint32_t b = tiles[c][0][0][source];
            uint32_t a = tiles[c][0][1][source];
            if constexpr (kDigits > 0) {
#pragma unroll
              for (int s = 1; s < kDigits; ++s) {
                b = basic::Add(b, tiles[c][s][0][source], q);
                a = basic::Add(a, tiles[c][s][1][source], q);
              }
            } else {
#pragma unroll
              for (int s = 1; s < 4; ++s) {
                if (s < pack.num_accum) {
                  b = basic::Add(b, tiles[c][s][0][source], q);
                  a = basic::Add(a, tiles[c][s][1][source], q);
                }
              }
            }
            accum_b[c][j] = basic::Add(accum_b[c][j],
                                       basic::MultMontgomery(b, m, q, qi), q);
            accum_a[c][j] = basic::Add(accum_a[c][j],
                                       basic::MultMontgomery(a, m, q, qi), q);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kValsPerWarp; ++j) {
    const int v = v_base + j;
    const size_t output_i = first + static_cast<size_t>(v * 32 + lane);
#pragma unroll
    for (int c = 0; c < kBatch; ++c) {
      pack.ct[c].dst_b[giant][output_i] = accum_b[c][j];
      pack.ct[c].dst_a[giant][output_i] = accum_a[c][j];
    }
  }
}

inline void LaunchBSGSFusedSeeded(const BSGSSeededPack &pack,
                                  const uint32_t *primes,
                                  const int32_t *inv_primes,
                                  const uint64_t *mu_primes, int total_size,
                                  bool use_original_slices,
                                  cudaStream_t stream) {
  auto launch = [&](auto gs_per_warp_tag, auto coop_tag, auto single_tag) {
    constexpr int kGS = decltype(gs_per_warp_tag)::value;
    constexpr int kCoop = decltype(coop_tag)::value;
    constexpr bool kSingle = decltype(single_tag)::value;
    constexpr int kTilesPerBlock = 4 / kCoop;
    const int grid = (total_size + kTilesPerBlock * 256 - 1) /
                     (kTilesPerBlock * 256);
    if (use_original_slices) {
      BSGSFusedSeededKernel<kGS, kCoop, kSingle, true>
          <<<grid, 128, 0, stream>>>(pack, primes, inv_primes, mu_primes);
    } else {
      BSGSFusedSeededKernel<kGS, kCoop, kSingle, false>
          <<<grid, 128, 0, stream>>>(pack, primes, inv_primes, mu_primes);
    }
  };
  auto launch_splitv = [&](auto num_gs_tag) {
    constexpr int kNumGS = decltype(num_gs_tag)::value;
    const int grid = (total_size + 255) / 256;
    auto launch_d = [&](auto dig_tag) {
      constexpr int kD = decltype(dig_tag)::value;
      if (use_original_slices) {
        BSGSFusedSeededSplitVKernel<kNumGS, true, kD>
            <<<grid, 128, 0, stream>>>(pack, primes, inv_primes, mu_primes);
      } else {
        BSGSFusedSeededSplitVKernel<kNumGS, false, kD>
            <<<grid, 128, 0, stream>>>(pack, primes, inv_primes, mu_primes);
      }
    };
    if (pack.num_accum == 4) launch_d(std::integral_constant<int, 4>{});
    else launch_d(std::integral_constant<int, 0>{});
  };
  if (pack.num_gs <= 1) {
    if (pack.num_accum >= 3) {
      launch_splitv(std::integral_constant<int, 1>{});
    } else if (pack.num_accum == 1) {
      launch(std::integral_constant<int, 1>{},
             std::integral_constant<int, 1>{}, std::true_type{});
    } else {
      launch(std::integral_constant<int, 1>{},
             std::integral_constant<int, 1>{}, std::false_type{});
    }
  } else if (pack.num_gs == 2) {
    if (pack.num_accum >= 3) {
      launch_splitv(std::integral_constant<int, 2>{});
    } else if (pack.num_accum == 2) {
      launch(std::integral_constant<int, 1>{},
             std::integral_constant<int, 2>{}, std::true_type{});
    } else {
      launch(std::integral_constant<int, 2>{},
             std::integral_constant<int, 1>{}, std::true_type{});
    }
  } else if (pack.num_gs <= 4) {
    if (pack.num_accum >= 3) {
      launch(std::integral_constant<int, 1>{},
             std::integral_constant<int, 4>{}, std::true_type{});
    } else {
      launch(std::integral_constant<int, 2>{},
             std::integral_constant<int, 2>{}, std::true_type{});
    }
  } else {
    launch(std::integral_constant<int, 2>{},
           std::integral_constant<int, 4>{}, std::true_type{});
  }
}

}  // namespace kernel
}  // namespace cheddar
