#pragma once

#include <cstdint>

#include "common/SeededKey.h"

namespace cheddar::seeded {

using SeededKey = ::cheddar::SeededKey;

#ifndef CHEDDAR_SEEDED_CHACHA_ROUNDS
#define CHEDDAR_SEEDED_CHACHA_ROUNDS 20
#endif
static_assert(CHEDDAR_SEEDED_CHACHA_ROUNDS == 12 ||
                  CHEDDAR_SEEDED_CHACHA_ROUNDS == 20,
              "ChaCha rounds must be 12 or 20");

__host__ __device__ __forceinline__ uint32_t Rotl(uint32_t x, int n) {
#if defined(__CUDA_ARCH__)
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

__host__ __device__ __forceinline__ void Block(uint32_t out[16],
                                                const uint32_t seed[8],
                                                uint32_t counter,
                                                uint32_t domain,
                                                uint32_t retry = 0) {
  uint32_t state[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                        seed[0], seed[1], seed[2], seed[3], seed[4], seed[5],
                        seed[6], seed[7], counter, domain, retry, 0u};
  uint32_t x[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) x[i] = state[i];
#pragma unroll 1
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
#pragma unroll
  for (int i = 0; i < 16; ++i) out[i] = x[i] + state[i];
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

__device__ __forceinline__ uint32_t ReduceRaw64(uint64_t raw, uint32_t q,
                                                uint64_t mu) {
  const uint64_t quot = __umul64hi(raw, mu);
  uint64_t rem = raw - quot * q;
  if (rem >= q) rem -= q;
  return static_cast<uint32_t>(rem);
}

__device__ __forceinline__ void Random8WithMu(uint32_t values[8],
                                              const uint32_t seed[8],
                                              uint32_t counter,
                                              uint32_t domain, uint32_t q,
                                              uint64_t mu, uint64_t limit) {
  uint32_t block[16];
  Block(block, seed, counter, domain);
  bool any_reject = false;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint64_t raw = (uint64_t(block[2 * i + 1]) << 32) | block[2 * i];
    any_reject |= (raw >= limit);
  }
  if (__builtin_expect(any_reject, 0)) {
    uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
#pragma unroll 1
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
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint64_t raw = (uint64_t(block[2 * i + 1]) << 32) | block[2 * i];
    values[i] = ReduceRaw64(raw, q, mu);
  }
}

__device__ __forceinline__ void Random8(uint32_t values[8],
                                         const uint32_t seed[8],
                                         uint32_t counter, uint32_t domain,
                                         uint32_t q) {
  const uint64_t mu = ~uint64_t{0} / q;
  const uint64_t limit = mu * q;
  Random8WithMu(values, seed, counter, domain, q, mu, limit);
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
  Random8WithMu(out, key.words, counter, static_cast<uint32_t>(domain), q, mu,
                mu * q);
}

}  // namespace cheddar::seeded
