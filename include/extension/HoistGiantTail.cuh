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
  int key_extra = 0, prime_offset = 0, num_q = 0, num_total = 0, count = 0;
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

// Each source coefficient maps bijectively to one destination. Every odd
// automorphism maps a 256-aligned source tile bijectively to one 256-aligned
// destination tile, so reordering through per-warp shared memory yields 100%
// coalesced global RMW and stores.
template <bool accumulate, bool use_original_slices>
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
  uint32_t rb[8] = {}, ra[8] = {};
#pragma unroll 1
  for (int j = 0; j < 5; ++j) {
    if (j >= count) break;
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
      const uint32_t b =
          packed_bx
              ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                          pk_w_idx, pk_w_next, pk_b_off, lane)
              : __ldg(kb_ptr + v * 32);
      rb[v] = basic::Add(rb[v], basic::MultMontgomery(m, b, q, qi), q);
      ra[v] = basic::Add(ra[v], basic::MultMontgomery(m, random[v], q, qi), q);
    }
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
}}
