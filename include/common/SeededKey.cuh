#pragma once

#include <cstdint>

#include "common/SeededKey.h"

namespace cheddar::seeded {

using SeededKey = ::cheddar::SeededKey;

#ifndef CHEDDAR_SEEDED_CHACHA_ROUNDS
#define CHEDDAR_SEEDED_CHACHA_ROUNDS 8
#endif
static_assert(CHEDDAR_SEEDED_CHACHA_ROUNDS == 8 ||
                  CHEDDAR_SEEDED_CHACHA_ROUNDS == 12 ||
                  CHEDDAR_SEEDED_CHACHA_ROUNDS == 20,
              "ChaCha rounds must be 8, 12, or 20");

__host__ __device__ __forceinline__ uint32_t Rotl(uint32_t x, int n) {
#if defined(__CUDA_ARCH__)
  if (n == 16) return __byte_perm(x, 0u, 0x1032u);
  if (n == 8) return __byte_perm(x, 0u, 0x2103u);
  return __funnelshift_l(x, x, n);
#else
  return (x << n) | (x >> (32 - n));
#endif
}

__host__ __device__ __forceinline__ void Quarter(uint32_t &a, uint32_t &b,
                                                  uint32_t &c, uint32_t &d) {
  a += b; d ^= a; d = Rotl(d, 16);
  c += d; b ^= c; b = Rotl(b, 12);
  a += b; d ^= a; d = Rotl(d, 8);
  c += d; b ^= c; b = Rotl(b, 7);
}

// Register-lean ChaCha block: avoids retaining a duplicate 16-word state copy
// across rounds by feeding constants/seed/counter/domain/retry directly on exit.
__host__ __device__ __forceinline__ void Block(uint32_t x[16],
                                                const uint32_t seed[8],
                                                uint32_t counter,
                                                uint32_t domain,
                                                uint32_t retry = 0) {
  x[0] = 0x61707865u;
  x[1] = 0x3320646eu;
  x[2] = 0x79622d32u;
  x[3] = 0x6b206574u;
  x[4] = seed[0];
  x[5] = seed[1];
  x[6] = seed[2];
  x[7] = seed[3];
  x[8] = seed[4];
  x[9] = seed[5];
  x[10] = seed[6];
  x[11] = seed[7];
  x[12] = counter;
  x[13] = domain;
  x[14] = retry;
  x[15] = 0u;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int r = 0; r < CHEDDAR_SEEDED_CHACHA_ROUNDS / 2; ++r) {
    Quarter(x[0], x[4], x[8], x[12]);
    Quarter(x[1], x[5], x[9], x[13]);
    Quarter(x[2], x[6], x[10], x[14]);
    Quarter(x[3], x[7], x[11], x[15]);
    Quarter(x[0], x[5], x[10], x[15]);
    Quarter(x[1], x[6], x[11], x[12]);
    Quarter(x[2], x[7], x[8], x[13]);
    Quarter(x[3], x[4], x[9], x[14]);
  }
  x[0] += 0x61707865u;
  x[1] += 0x3320646eu;
  x[2] += 0x79622d32u;
  x[3] += 0x6b206574u;
  x[4] += seed[0];
  x[5] += seed[1];
  x[6] += seed[2];
  x[7] += seed[3];
  x[8] += seed[4];
  x[9] += seed[5];
  x[10] += seed[6];
  x[11] += seed[7];
  x[12] += counter;
  x[13] += domain;
  x[14] += retry;
}

// Eight 64-bit samples are produced by one ChaCha block.  Rejection is
// performed against the largest multiple of q below 2^64, so every residue
// is unbiased.  The retry counter is part of the block input and therefore
// remains deterministic across all consumers.
__device__ __forceinline__ uint64_t SelectLane64(const uint32_t block[16],
                                                 int lane) {
  switch (lane) {
    case 0: return (uint64_t(block[1]) << 32) | block[0];
    case 1: return (uint64_t(block[3]) << 32) | block[2];
    case 2: return (uint64_t(block[5]) << 32) | block[4];
    case 3: return (uint64_t(block[7]) << 32) | block[6];
    case 4: return (uint64_t(block[9]) << 32) | block[8];
    case 5: return (uint64_t(block[11]) << 32) | block[10];
    case 6: return (uint64_t(block[13]) << 32) | block[12];
    default: return (uint64_t(block[15]) << 32) | block[14];
  }
}

// Exact Barrett reduction for raw < mu*q and q < 2^31:
// Since 0 <= raw - quot*q < 2*q < 2^32, only the low 32 bits of raw - quot*q
// are needed, eliminating 64-bit multiply-subtract and 64-bit comparison.
__device__ __forceinline__ uint32_t ReduceRaw64Fast(uint32_t lo, uint32_t hi,
                                                    uint32_t q, uint64_t mu) {
  const uint64_t raw = (uint64_t(hi) << 32) | lo;
  const uint64_t quot = __umul64hi(raw, mu);
  const uint32_t rem = lo - static_cast<uint32_t>(quot) * q;
  return min(rem, rem - q);
}

__device__ __forceinline__ uint32_t ReduceRaw64(uint64_t raw, uint32_t q,
                                                uint64_t mu) {
  return ReduceRaw64Fast(static_cast<uint32_t>(raw),
                         static_cast<uint32_t>(raw >> 32), q, mu);
}

// Hot-path ChaCha block with compile-time retry == 0: unrolls all 4 double-
// rounds for ChaCha8 to eliminate loop control and fold x[14]=x[15]=0 in r=0.
__host__ __device__ __forceinline__ void BlockZeroRetry(
    uint32_t x[16], const uint32_t seed[8], uint32_t counter, uint32_t domain) {
  x[0] = 0x61707865u;
  x[1] = 0x3320646eu;
  x[2] = 0x79622d32u;
  x[3] = 0x6b206574u;
  x[4] = seed[0];
  x[5] = seed[1];
  x[6] = seed[2];
  x[7] = seed[3];
  x[8] = seed[4];
  x[9] = seed[5];
  x[10] = seed[6];
  x[11] = seed[7];
  x[12] = counter;
  x[13] = domain;
  x[14] = 0u;
  x[15] = 0u;
#if defined(__CUDA_ARCH__)
#if CHEDDAR_SEEDED_CHACHA_ROUNDS == 8
#pragma unroll
#else
#pragma unroll 2
#endif
#endif
  for (int r = 0; r < CHEDDAR_SEEDED_CHACHA_ROUNDS / 2; ++r) {
    Quarter(x[0], x[4], x[8], x[12]);
    Quarter(x[1], x[5], x[9], x[13]);
    Quarter(x[2], x[6], x[10], x[14]);
    Quarter(x[3], x[7], x[11], x[15]);
    Quarter(x[0], x[5], x[10], x[15]);
    Quarter(x[1], x[6], x[11], x[12]);
    Quarter(x[2], x[7], x[8], x[13]);
    Quarter(x[3], x[4], x[9], x[14]);
  }
  x[0] += 0x61707865u;
  x[1] += 0x3320646eu;
  x[2] += 0x79622d32u;
  x[3] += 0x6b206574u;
  x[4] += seed[0];
  x[5] += seed[1];
  x[6] += seed[2];
  x[7] += seed[3];
  x[8] += seed[4];
  x[9] += seed[5];
  x[10] += seed[6];
  x[11] += seed[7];
  x[12] += counter;
  x[13] += domain;
}

// Fast 8-sample generator using precomputed mu = floor((2^64 - 1) / q).
// Because r = (2^64 - 1) % q < q < 2^32, limit = mu * q always has
// upper 32 bits equal to 0xFFFFFFFFu and lower 32 bits equal to
// static_cast<uint32_t>(mu) * q.
__device__ __forceinline__ void Random8WithMuFast(uint32_t values[8],
                                                  const uint32_t seed[8],
                                                  uint32_t counter,
                                                  uint32_t domain, uint32_t q,
                                                  uint64_t mu) {
  uint32_t block[16];
  BlockZeroRetry(block, seed, counter, domain);
  // limit = mu * q always has upper 32 bits == 0xFFFFFFFFu, so raw >= limit
  // implies hi == 0xFFFFFFFFu (prob <= 8 / 2^32 ~ 1.86e-9 across all 8 lanes).
  const bool any_hi_max =
      (block[1] == 0xFFFFFFFFu) | (block[3] == 0xFFFFFFFFu) |
      (block[5] == 0xFFFFFFFFu) | (block[7] == 0xFFFFFFFFu) |
      (block[9] == 0xFFFFFFFFu) | (block[11] == 0xFFFFFFFFu) |
      (block[13] == 0xFFFFFFFFu) | (block[15] == 0xFFFFFFFFu);
  if (__builtin_expect(any_hi_max, 0)) {
    const uint64_t limit = mu * q;
    uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int i = 0; i < 8; ++i) {
      uint64_t raw = SelectLane64(block, i);
      uint32_t retry = 0;
      while (raw >= limit) {
        Block(block, seed, counter, domain, ++retry);
        raw = SelectLane64(block, i);
      }
      const uint32_t r = ReduceRaw64(raw, q, mu);
      if (i == 0) v0 = r;
      else if (i == 1) v1 = r;
      else if (i == 2) v2 = r;
      else if (i == 3) v3 = r;
      else if (i == 4) v4 = r;
      else if (i == 5) v5 = r;
      else if (i == 6) v6 = r;
      else v7 = r;
    }
    values[0] = v0; values[1] = v1; values[2] = v2; values[3] = v3;
    values[4] = v4; values[5] = v5; values[6] = v6; values[7] = v7;
    return;
  }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int i = 0; i < 8; ++i) {
    values[i] = ReduceRaw64Fast(block[2 * i], block[2 * i + 1], q, mu);
  }
}

__device__ __forceinline__ void Random8WithMu(uint32_t values[8],
                                              const uint32_t seed[8],
                                              uint32_t counter,
                                              uint32_t domain, uint32_t q,
                                              uint64_t mu, uint64_t) {
  Random8WithMuFast(values, seed, counter, domain, q, mu);
}

__device__ __forceinline__ void Random8(uint32_t values[8],
                                         const uint32_t seed[8],
                                         uint32_t counter, uint32_t domain,
                                         uint32_t q) {
  const uint64_t mu = ~uint64_t{0} / q;
  Random8WithMuFast(values, seed, counter, domain, q, mu);
}

__device__ __forceinline__ uint32_t SampleAt(const uint32_t seed[8],
                                              uint32_t absolute,
                                              uint32_t domain, uint32_t q) {
  const uint32_t lane = absolute & 31u;
  const uint32_t value = (absolute >> 5) & 7u;
  uint32_t samples[8];
  Random8(samples, seed, (absolute >> 8) * 32u + lane, domain, q);
  return samples[value];
}

__device__ __forceinline__ void random8(uint32_t out[8], SeededKey key,
                                        uint32_t counter, int domain,
                                        uint32_t q, uint64_t mu, uint64_t) {
  Random8WithMuFast(out, key.words, counter, static_cast<uint32_t>(domain), q,
                    mu);
}

// 6-instruction warp-shuffle unpacker (bw coalesced uint32 loads -> 1 value/lane).
// Requires full active warp (0xffffffffu); lossless for every bw in [1..32].
#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t UnpackBxWarpSlice(
    const uint32_t *slice_ptr, uint32_t bw, uint32_t mask, uint32_t w_idx,
    uint32_t w_idx_next, uint32_t b_off, int lane) {
  const uint32_t my_word =
      (static_cast<uint32_t>(lane) < bw) ? __ldg(slice_ptr + lane) : 0u;
  const uint32_t lo = __shfl_sync(0xffffffffu, my_word, static_cast<int>(w_idx));
  const uint32_t hi =
      __shfl_sync(0xffffffffu, my_word, static_cast<int>(w_idx_next));
  return __funnelshift_r(lo, hi, b_off) & mask;
}
#endif

}  // namespace cheddar::seeded
