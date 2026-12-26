#pragma once
#include "common/Basic.cuh"
#if __has_include("common/SeededKey.cuh")
#include "common/SeededKey.cuh"
#include "common/ModUpSlices.h"
#else
#ifndef CHEDDAR_HOIST_SEEDED_FALLBACK
#define CHEDDAR_HOIST_SEEDED_FALLBACK
struct SeededKey {};
template <typename word> struct ModUpOriginalSlices {
  const word *Select(int, int, const word *fallback) const { return fallback; }
};
namespace seeded { __device__ inline void random8(uint32_t out[8], SeededKey,
    uint32_t, int, uint32_t, uint64_t, uint64_t) {
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = 0;
} __device__ inline void Random8WithMu(uint32_t out[8], SeededKey,
    uint32_t, int, uint32_t, uint64_t, uint64_t) {
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = 0;
} }
#endif
#endif

// Include after Basic, SeededKey, ModUpSlices and constant-memory declarations.
namespace cheddar { namespace kernel {
__device__ __forceinline__ uint4 PermuteScatterLanes(uint4 v, uint32_t idx,
                                                     uint32_t factor) {
  const bool swap01 = idx & 1u;
  const bool swap23 = swap01 ^ (((idx ^ factor) >> 1) & 1u);
  const uint32_t lo0 = swap01 ? v.y : v.x;
  const uint32_t lo1 = swap01 ? v.x : v.y;
  const uint32_t hi0 = swap23 ? v.w : v.z;
  const uint32_t hi1 = swap23 ? v.z : v.w;
  const bool swap_pairs = idx & 2u;
  return swap_pairs ? make_uint4(hi0, hi1, lo0, lo1)
                    : make_uint4(lo0, lo1, hi0, hi1);
}

struct GiantTailPack {
  const uint32_t *modup[5]{};
  const uint32_t *key_b[5]{};
  const uint32_t *bx_packed_meta = nullptr;
  SeededKey seed;
  const uint32_t *ct_bx = nullptr;
  int prime_offset=0, polynomial_offset=0, key_extra=0, num_total=0, count=0,
      digit_offset=0;
  uint32_t galois=1;
  ModUpOriginalSlices<uint32_t> original_slices{};
};

struct GiantStoredTailPack {
  const uint32_t *modup[5]{};
  const uint32_t *key_b[5]{}, *key_a[5]{};
  const uint32_t *ct_bx = nullptr;
  int key_extra = 0, ax_extra = 0, prime_offset = 0, num_q = 0, num_total = 0,
      count = 0;
  uint32_t galois = 1;
  ModUpOriginalSlices<uint32_t> original_slices{};
  int digit_offset = 0;
  bool use_original_slices = false;
};
static_assert(sizeof(GiantStoredTailPack) + 4 * sizeof(void*) < 4096,
              "giant tail launch pack must fit CUDA inline arguments");

template <bool accumulate = true>
__global__ void GiantStoredPermuteAddKernel(
    uint32_t *dst_b, uint32_t *dst_a, const uint32_t *primes,
    const int32_t *inv_primes, GiantStoredTailPack pack) {
  const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int log_degree = cm_log_degree();
  const size_t i = (t / 32) * 256 + t % 32;
  const int limb = static_cast<int>(i >> log_degree);
  if (limb >= pack.num_total) return;
  const uint32_t q = primes[limb];
  const int32_t qi = inv_primes[limb];
  const size_t key_i = i + (limb >= pack.num_q ? pack.key_extra : 0);
  uint32_t rb[8] = {}, ra[8] = {};
#pragma unroll
  for (int digit = 0; digit < 5; ++digit) {
    if (digit >= pack.count) break;
    const uint32_t *digit_ptr = pack.modup[digit];
    if (pack.use_original_slices)
      digit_ptr = pack.original_slices.Select(pack.digit_offset + digit, limb,
                                              digit_ptr);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t m = __ldg(digit_ptr + i + v * 32);
      const uint32_t kb = basic::StreamingLoad(pack.key_b[digit] + key_i + v * 32);
      const uint32_t ka = basic::StreamingLoad(pack.key_a[digit] + key_i + v * 32);
      rb[v] = basic::Add(rb[v], basic::MultMontgomery(m, kb, q, qi), q);
      ra[v] = basic::Add(ra[v], basic::MultMontgomery(m, ka, q, qi), q);
    }
  }
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t x = (i + v * 32) & ((1u << log_degree) - 1);
    const uint32_t rotated = basic::BitReverse(
        (basic::BitReverse(x, log_degree + 1) + 1) * pack.galois - 1,
        log_degree + 1);
    const size_t dst = (size_t(limb) << log_degree) + rotated;
    if constexpr (accumulate) {
      dst_b[dst] = basic::Add(dst_b[dst], rb[v], q);
      dst_a[dst] = basic::Add(dst_a[dst], ra[v], q);
    } else {
      dst_b[dst] = rb[v];
      dst_a[dst] = ra[v];
    }
  }
}

// Coalesced 256-tile SMEM permute giant-step kernel for Hot-EVK / Stored EVKs
// (INN-W2B-1A). Matches GiantSeededPermuteAddKernel's 100% coalesced RMW stores
// while reading resident key_a via __ldg (zero ChaCha12 compute).
template <bool accumulate, bool use_original_slices>
__global__ void GiantHotPermuteAddKernel(
    uint32_t *dst_b, uint32_t *dst_a, const uint32_t *primes,
    const int32_t *inv_primes, int num_q, const int count,
    const __grid_constant__ GiantStoredTailPack pack) {
  __shared__ uint32_t s_perm[8][256];  // 8 warps/block (blockDim=256), 8 KiB.
  const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t i = (t >> 5) * 256 + static_cast<size_t>(lane);
  const int limb = static_cast<int>(i >> log_degree);
  if (limb >= pack.num_total) return;
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const size_t key_i = i + (limb >= num_q ? pack.key_extra : 0);
  const size_t ax_i = i + (limb >= num_q ? pack.ax_extra : 0);
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~size_t(255)) & mask;
  uint64_t rb_acc[8] = {}, ra_acc[8] = {};
  const uint64_t q_shift = static_cast<uint64_t>(q) << 32;
#pragma unroll 1
  for (int j = 0; j < 5; ++j) {
    if (j >= count) break;
    if (j == 4) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        if (rb_acc[v] >= q_shift) rb_acc[v] -= q_shift;
        if (ra_acc[v] >= q_shift) ra_acc[v] -= q_shift;
      }
    }
    const uint32_t *digit = pack.modup[j];
    if constexpr (use_original_slices)
      digit = pack.original_slices.Select(pack.digit_offset + j, limb, digit);
    const uint32_t *kb_ptr = pack.key_b[j] + key_i;
    const uint32_t *ka_ptr = pack.key_a[j] + ax_i;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t m = __ldg(digit + i + v * 32);
      const uint32_t b = __ldg(kb_ptr + v * 32);
      const uint32_t a = __ldg(ka_ptr + v * 32);
      rb_acc[v] += static_cast<uint64_t>(m) * b;
      ra_acc[v] += static_cast<uint64_t>(m) * a;
    }
  }
  uint32_t rb[8], ra[8];
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    rb[v] = basic::ReduceMontgomeryU64(rb_acc[v], q, qi);
    ra[v] = basic::ReduceMontgomeryU64(ra_acc[v], q, qi);
  }
  if (pack.ct_bx != nullptr) {
#pragma unroll
    for (int v = 0; v < 8; ++v)
      rb[v] = basic::Add(rb[v], __ldg(pack.ct_bx + i + v * 32), q);
  }
  const uint32_t dst_tile_x =
      basic::BitReverse(
          (basic::BitReverse(src_x0, log_degree + 1) + 1u) * pack.galois - 1u,
          log_degree + 1) &
      ~255u;
  const size_t out_base =
      (size_t(limb) << log_degree) + dst_tile_x + static_cast<size_t>(lane);
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t x = src_x0 + static_cast<uint32_t>(v * 32 + lane);
    const uint32_t dst_local =
        basic::BitReverse(
            (basic::BitReverse(x, log_degree + 1) + 1u) * pack.galois - 1u,
            log_degree + 1) &
        255u;
    s_perm[warp][dst_local] = rb[v];
  }
  __syncwarp();
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    uint32_t val = s_perm[warp][v * 32 + lane];
    const size_t dst = out_base + static_cast<size_t>(v * 32);
    if constexpr (accumulate) val = basic::Add(val, dst_b[dst], q);
    dst_b[dst] = val;
  }
  __syncwarp();
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t x = src_x0 + static_cast<uint32_t>(v * 32 + lane);
    const uint32_t dst_local =
        basic::BitReverse(
            (basic::BitReverse(x, log_degree + 1) + 1u) * pack.galois - 1u,
            log_degree + 1) &
        255u;
    s_perm[warp][dst_local] = ra[v];
  }
  __syncwarp();
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    uint32_t val = s_perm[warp][v * 32 + lane];
    const size_t dst = out_base + static_cast<size_t>(v * 32);
    if constexpr (accumulate) val = basic::Add(val, dst_a[dst], q);
    dst_a[dst] = val;
  }
}

// Each source coefficient maps bijectively to one destination. Every odd
// automorphism maps a 256-aligned source tile bijectively to one 256-aligned
// destination tile, so reordering through per-warp shared memory yields 100%
// coalesced global RMW and stores.
template <bool accumulate, bool use_original_slices, bool kPackedBx = false>
__global__ void GiantSeededPermuteAddKernel(
    uint32_t *dst_b, uint32_t *dst_a, const uint32_t *primes,
    const int32_t *inv_primes, const uint64_t *mu_primes, int num_q,
    const int count, const __grid_constant__ GiantTailPack pack) {
  __shared__ uint32_t s_perm[8][256];  // 8 warps/block (blockDim=256), 8 KiB.
  const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t i = (t >> 5) * 256 + static_cast<size_t>(lane);
  const int limb = static_cast<int>(i >> log_degree);
  if (limb >= pack.num_total) return;
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const size_t key_i = i + (limb >= num_q ? pack.key_extra : 0);
  const size_t absolute = key_i + (size_t(pack.prime_offset) << log_degree);
  const uint32_t counter =
      static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u));
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~size_t(255)) & mask;
  uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
  uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
  if constexpr (kPackedBx) {
    const int evk_limb = static_cast<int>(absolute >> log_degree);
    const uint32_t meta = basic::StreamingLoadConst(pack.bx_packed_meta + evk_limb);
    const uint32_t limb_off = seeded::DecodePackedOffset(meta);
    pk_bw = seeded::DecodePackedBw(meta);
    pk_mask = (pk_bw == 32u) ? 0xFFFFFFFFu : ((1u << pk_bw) - 1u);
    const uint32_t bit_pos = static_cast<uint32_t>(lane) * pk_bw;
    pk_w_idx = bit_pos >> 5;
    pk_w_next = (pk_w_idx + 1u) & 31u;
    pk_b_off = bit_pos & 31u;
    pk_tile_word_off = limb_off + (src_x0 >> 5) * pk_bw;
  }
  uint64_t rb_acc[8] = {}, ra_acc[8] = {};
  const uint64_t q_shift = static_cast<uint64_t>(q) << 32;
#pragma unroll 1
  for (int j = 0; j < 5; ++j) {
    if (j >= count) break;
    if (j == 4) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        if (rb_acc[v] >= q_shift) rb_acc[v] -= q_shift;
        if (ra_acc[v] >= q_shift) ra_acc[v] -= q_shift;
      }
    }
    uint32_t random[8];
    seeded::Random8WithMuFast(random, pack.seed.words, counter,
                              static_cast<uint32_t>(j + pack.polynomial_offset),
                              q, mu);
    const uint32_t *digit = pack.modup[j];
    if constexpr (use_original_slices)
      digit = pack.original_slices.Select(pack.digit_offset + j, limb, digit);
    const uint32_t *kb_base = pack.key_b[j];
    const uint32_t *pk_slice = kb_base + pk_tile_word_off;
    const uint32_t *kb_ptr = kb_base + key_i;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t m = __ldg(digit + i + v * 32);
      uint32_t b;
      if constexpr (kPackedBx) {
        b = seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                      pk_w_idx, pk_w_next, pk_b_off, lane);
      } else {
        b = __ldg(kb_ptr + v * 32);
      }
      rb_acc[v] += static_cast<uint64_t>(m) * b;
      ra_acc[v] += static_cast<uint64_t>(m) * random[v];
    }
  }
  uint32_t rb[8], ra[8];
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    rb[v] = basic::ReduceMontgomeryU64(rb_acc[v], q, qi);
    ra[v] = basic::ReduceMontgomeryU64(ra_acc[v], q, qi);
  }
  if (pack.ct_bx != nullptr) {
#pragma unroll
    for (int v = 0; v < 8; ++v)
      rb[v] = basic::Add(rb[v], __ldg(pack.ct_bx + i + v * 32), q);
  }
  const uint32_t dst_tile_x =
      basic::BitReverse(
          (basic::BitReverse(src_x0, log_degree + 1) + 1u) * pack.galois - 1u,
          log_degree + 1) &
      ~255u;
  const size_t out_base =
      (size_t(limb) << log_degree) + dst_tile_x + static_cast<size_t>(lane);
  uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t x = src_x0 + static_cast<uint32_t>(v * 32 + lane);
    const uint32_t dst_local =
        basic::BitReverse(
            (basic::BitReverse(x, log_degree + 1) + 1u) * pack.galois - 1u,
            log_degree + 1) &
        255u;
    if (v < 4) dl_pack0 |= (dst_local << (v * 8));
    else dl_pack1 |= (dst_local << ((v - 4) * 8));
    s_perm[warp][dst_local] = rb[v];
  }
  __syncwarp();
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    uint32_t val = s_perm[warp][v * 32 + lane];
    const size_t dst = out_base + static_cast<size_t>(v * 32);
    if constexpr (accumulate) val = basic::Add(val, dst_b[dst], q);
    dst_b[dst] = val;
  }
  __syncwarp();
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t dst_local =
        (v < 4) ? ((dl_pack0 >> (v * 8)) & 255u)
                : ((dl_pack1 >> ((v - 4) * 8)) & 255u);
    s_perm[warp][dst_local] = ra[v];
  }
  __syncwarp();
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    uint32_t val = s_perm[warp][v * 32 + lane];
    const size_t dst = out_base + static_cast<size_t>(v * 32);
    if constexpr (accumulate) val = basic::Add(val, dst_a[dst], q);
    dst_a[dst] = val;
  }
}

// Multi-CT batched giant-step permute-add pack & kernel (INN-W2B-1B):
// Loads giant EVK bx (and runs ChaCha12 or loads resident key_a) ONCE across
// kBatch ciphertexts using Zero-Sync Bijective SMEM Scatter-Accumulate.
template <int kBatch>
struct GiantSeededBatchPack {
  const uint32_t *modup[kBatch][5]{};
  const uint32_t *key_b[5]{};
  const uint32_t *key_a[5]{};
  const uint32_t *bx_packed_meta = nullptr;
  SeededKey seed{};
  const uint32_t *ct_bx[kBatch]{};
  uint32_t *dst_b[kBatch]{};
  uint32_t *dst_a[kBatch]{};
  const uint32_t *orig_ptr[kBatch]{};
  int orig_start[8]{}, orig_end[8]{};
  int orig_beta = 0;
  int prime_offset = 0, polynomial_offset = 0, key_extra = 0, ax_extra = 0,
      num_total = 0, count = 0, digit_offset = 0;
  uint32_t galois = 1;

  __device__ __forceinline__ const uint32_t *SelectModUp(
      int b, int digit, int limb, const uint32_t *materialized) const {
    const uint32_t *orig = orig_ptr[b];
    if (orig != nullptr && digit >= 0 && digit < orig_beta &&
        limb >= orig_start[digit] && limb < orig_end[digit]) {
      return orig;
    }
    return materialized;
  }
};
static_assert(sizeof(GiantSeededBatchPack<8>) + 5 * sizeof(void *) < 4096,
              "batched giant tail launch pack<8> exceeds 4 KiB");

template <int kBatch, bool accumulate, bool use_original_slices,
          int kWarps = (kBatch == 4 ? 2 : 4)>
__global__ void GiantSeededBatchPermuteAddKernel(
    const uint32_t *primes, const int32_t *inv_primes,
    const uint64_t *mu_primes, int num_q,
    const __grid_constant__ GiantSeededBatchPack<kBatch> pack) {
  extern __shared__ uint32_t smem[];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t t = static_cast<size_t>(blockIdx.x) * (kWarps * 32) + threadIdx.x;
  const size_t i = (t >> 5) * 256 + static_cast<size_t>(lane);
  const int limb = static_cast<int>(i >> log_degree);
  if (limb >= pack.num_total) return;
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const size_t key_i = i + (limb >= num_q ? pack.key_extra : 0);
  const size_t absolute = key_i + (size_t(pack.prime_offset) << log_degree);
  const uint32_t counter =
      static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u));
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~size_t(255)) & mask;
  const bool packed_bx = (pack.bx_packed_meta != nullptr);
  uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
  uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
  if (packed_bx) {
    const int evk_limb = static_cast<int>(absolute >> log_degree);
    const uint32_t meta = basic::StreamingLoadConst(pack.bx_packed_meta + evk_limb);
    const uint32_t limb_off = seeded::DecodePackedOffset(meta);
    pk_bw = seeded::DecodePackedBw(meta);
    pk_mask = (pk_bw == 32u) ? 0xFFFFFFFFu : ((1u << pk_bw) - 1u);
    const uint32_t bit_pos = static_cast<uint32_t>(lane) * pk_bw;
    pk_w_idx = bit_pos >> 5;
    pk_w_next = (pk_w_idx + 1u) & 31u;
    pk_b_off = bit_pos & 31u;
    pk_tile_word_off = limb_off + (src_x0 >> 5) * pk_bw;
  }

  // Precompute conflict-free bijective destination offsets within 256-tile.
  uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint32_t x0 = src_x0 + static_cast<uint32_t>(v * 32 + lane);
    const uint32_t x1 = src_x0 + static_cast<uint32_t>((v + 4) * 32 + lane);
    const uint32_t d0 =
        basic::BitReverse(
            (basic::BitReverse(x0, log_degree + 1) + 1u) * pack.galois - 1u,
            log_degree + 1) &
        255u;
    const uint32_t d1 =
        basic::BitReverse(
            (basic::BitReverse(x1, log_degree + 1) + 1u) * pack.galois - 1u,
            log_degree + 1) &
        255u;
    dl_pack0 |= (d0 << (v * 8));
    dl_pack1 |= (d1 << (v * 8));
  }

  uint32_t *w_sum = smem + warp * (kBatch * 512);
#pragma unroll 1
  for (int j = 0; j < 5; ++j) {
    if (j >= pack.count) break;
    uint32_t ka[8];
    const uint32_t *ka_base = pack.key_a[j];
    if (ka_base != nullptr) {
      const size_t ax_i = i + (limb >= num_q ? pack.ax_extra : 0);
      const uint32_t *ka_ptr = ka_base + ax_i;
#pragma unroll
      for (int v = 0; v < 8; ++v) ka[v] = __ldg(ka_ptr + v * 32);
    } else {
      seeded::Random8WithMuFast(ka, pack.seed.words, counter,
                                static_cast<uint32_t>(j + pack.polynomial_offset),
                                q, mu);
    }
    uint32_t kb[8];
    const uint32_t *kb_base = pack.key_b[j];
    const uint32_t *pk_slice = kb_base + pk_tile_word_off;
    const uint32_t *kb_ptr = kb_base + key_i;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      kb[v] = packed_bx
                  ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                              pk_w_idx, pk_w_next, pk_b_off, lane)
                  : __ldg(kb_ptr + v * 32);
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      uint32_t *sb_tile = w_sum + b * 512;
      uint32_t *sa_tile = sb_tile + 256;
      const uint32_t *digit = pack.modup[b][j];
      if constexpr (use_original_slices)
        digit = pack.SelectModUp(b, pack.digit_offset + j, limb, digit);
      const bool add_ct = (j == 0 && pack.ct_bx[b] != nullptr);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const uint32_t dl0 = (dl_pack0 >> (v * 8)) & 255u;
        const uint32_t m0 = __ldg(digit + i + v * 32);
        uint32_t tb0 = basic::MultMontgomery(m0, kb[v], q, qi);
        if (add_ct) tb0 = basic::Add(tb0, __ldg(pack.ct_bx[b] + i + v * 32), q);
        uint32_t ta0 = basic::MultMontgomery(m0, ka[v], q, qi);
        if (j == 0) {
          sb_tile[dl0] = tb0;
          sa_tile[dl0] = ta0;
        } else {
          sb_tile[dl0] = basic::Add(sb_tile[dl0], tb0, q);
          sa_tile[dl0] = basic::Add(sa_tile[dl0], ta0, q);
        }

        const uint32_t dl1 = (dl_pack1 >> (v * 8)) & 255u;
        const uint32_t m1 = __ldg(digit + i + (v + 4) * 32);
        uint32_t tb1 = basic::MultMontgomery(m1, kb[v + 4], q, qi);
        if (add_ct) tb1 = basic::Add(tb1, __ldg(pack.ct_bx[b] + i + (v + 4) * 32), q);
        uint32_t ta1 = basic::MultMontgomery(m1, ka[v + 4], q, qi);
        if (j == 0) {
          sb_tile[dl1] = tb1;
          sa_tile[dl1] = ta1;
        } else {
          sb_tile[dl1] = basic::Add(sb_tile[dl1], tb1, q);
          sa_tile[dl1] = basic::Add(sa_tile[dl1], ta1, q);
        }
      }
    }
  }
  __syncwarp();

  const uint32_t dst_tile_x =
      basic::BitReverse(
          (basic::BitReverse(src_x0, log_degree + 1) + 1u) * pack.galois - 1u,
          log_degree + 1) &
      ~255u;
  const size_t out_base =
      (size_t(limb) << log_degree) + dst_tile_x + static_cast<size_t>(lane);
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    const uint32_t *sb_tile = w_sum + b * 512;
    const uint32_t *sa_tile = sb_tile + 256;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const size_t dst = out_base + static_cast<size_t>(v * 32);
      uint32_t vb = sb_tile[v * 32 + lane];
      uint32_t va = sa_tile[v * 32 + lane];
      if constexpr (accumulate) {
        vb = basic::Add(vb, pack.dst_b[b][dst], q);
        va = basic::Add(va, pack.dst_a[b][dst], q);
      }
      pack.dst_b[b][dst] = vb;
      pack.dst_a[b][dst] = va;
    }
  }
}
}}
