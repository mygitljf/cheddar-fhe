#pragma once

// Runtime EVK regeneration support.  The implementation deliberately keeps
// the state format independent of the host RNG so a seeded key is portable
// between CUDA launches and can be checked on the CPU.
#include <cuda_runtime.h>

#include <cstdint>

namespace cheddar {
namespace chacha {

#ifndef CHEDDAR_KSK_REGEN
#define CHEDDAR_KSK_REGEN 1
#endif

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

__host__ __device__ __forceinline__ uint32_t Word(const uint32_t seed[8],
                                                  uint64_t counter,
                                                  int lane) {
  uint32_t s[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                    seed[0], seed[1], seed[2], seed[3], seed[4], seed[5],
                    seed[6], seed[7], static_cast<uint32_t>(counter),
                    static_cast<uint32_t>(counter >> 32),
                    static_cast<uint32_t>(lane), 0x9e3779b9u};
  uint32_t x[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) x[i] = s[i];
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    Quarter(x[0], x[4], x[8], x[12]);
    Quarter(x[1], x[5], x[9], x[13]);
    Quarter(x[2], x[6], x[10], x[14]);
    Quarter(x[3], x[7], x[11], x[15]);
    Quarter(x[0], x[5], x[10], x[15]);
    Quarter(x[1], x[6], x[11], x[12]);
    Quarter(x[2], x[7], x[8], x[13]);
    Quarter(x[3], x[4], x[9], x[14]);
  }
  return x[lane & 15] + s[lane & 15];
}

// Generate a complete ChaCha12 block. Seeded EVK coefficients are consumed
// sequentially, so producing all sixteen words together avoids launching the
// permutation once per coefficient.
__host__ __device__ __forceinline__ void Block(const uint32_t seed[8],
                                               uint64_t counter,
                                               uint32_t out[16]) {
  uint32_t s[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
                    seed[0], seed[1], seed[2], seed[3], seed[4], seed[5],
                    seed[6], seed[7], static_cast<uint32_t>(counter),
                    static_cast<uint32_t>(counter >> 32), 0u, 0x9e3779b9u};
  uint32_t x[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) x[i] = s[i];
#pragma unroll
  for (int r = 0; r < 6; ++r) {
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
  for (int i = 0; i < 16; ++i) out[i] = x[i] + s[i];
}

// Four lanes cooperate on one counter.  The shuffle keeps the counter and
// seed words in registers when callers assign one lane per output word.
__device__ __forceinline__ uint32_t WarpWord(const uint32_t seed[8],
                                             uint64_t counter, int lane) {
#if defined(__CUDA_ARCH__)
  uint32_t v = (lane < 8) ? seed[lane] : 0u;
  v = __shfl_sync(0xffffffffu, v, lane & 7);
  uint32_t local_seed[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) local_seed[i] = __shfl_sync(0xffffffffu, v, i & 31);
  return Word(local_seed, counter, lane);
#else
  return Word(seed, counter, lane);
#endif
}

__host__ __device__ __forceinline__ uint32_t Rejection(uint32_t value,
                                                        uint32_t prime,
                                                        uint64_t counter,
                                                        const uint32_t seed[8],
                                                        int lane) {
  const uint32_t limit = (0xffffffffu / prime) * prime;
  while (value >= limit) {
    value = Word(seed, ++counter, lane);
  }
  return value % prime;
}

__device__ __forceinline__ uint4 StreamingLoad4(const uint32_t *ptr) {
  uint4 value;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
      : "l"(ptr));
  return value;
}

}  // namespace chacha
}  // namespace cheddar
