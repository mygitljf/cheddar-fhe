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

// Each source coefficient maps bijectively to one destination. A single launch
// therefore owns each destination exactly once; ordered launches accumulate
// giants without atomics or a temporary ciphertext. Seed generation remains at
// the original contiguous source address, before the permutation scatter.
template <bool accumulate, bool use_original_slices>
__global__ void GiantSeededPermuteAddKernel(
    uint32_t *dst_b, uint32_t *dst_a, const uint32_t *primes,
    const int32_t *inv_primes, int num_q, const int count,
    const __grid_constant__ GiantTailPack pack) {
  const size_t t=blockIdx.x*blockDim.x+threadIdx.x;
  const int log_degree=cm_log_degree();
  const size_t i=(t/32)*256+t%32;
  const int limb=i>>log_degree;
  if (limb >= pack.num_total) return;
  const uint32_t q=primes[limb];
  const int32_t qi=inv_primes[limb];
  const uint64_t mu=UINT64_MAX/q;
  const uint64_t limit=mu*q;
  const size_t key_i=i+(limb>=num_q?pack.key_extra:0);
  const size_t absolute=key_i+(size_t(pack.prime_offset)<<log_degree);
  const uint32_t counter=(absolute/256)*32+absolute%32;
  uint32_t rb[8]={},ra[8]={};
#pragma unroll
  for(int j=0;j<5;++j)if(j<count){
    uint32_t random[8];
    seeded::Random8WithMu(random,pack.seed.words,counter,
                          j+pack.polynomial_offset,q,mu,limit);
    const uint32_t *digit=pack.modup[j];
    if constexpr(use_original_slices)
      digit=pack.original_slices.Select(pack.digit_offset+j,limb,digit);
#pragma unroll
    for(int v=0;v<8;++v){
      const uint32_t m=basic::StreamingLoad(digit+i+v*32);
      const uint32_t b=basic::StreamingLoad(pack.key_b[j]+key_i+v*32);
      rb[v]=basic::Add(rb[v],basic::MultMontgomery(m,b,q,qi),q);
      ra[v]=basic::Add(ra[v],basic::MultMontgomery(m,random[v],q,qi),q);
    }
  }
#pragma unroll
  for(int v=0;v<8;++v){
    if (pack.ct_bx != nullptr)
      rb[v]=basic::Add(rb[v],basic::StreamingLoad(pack.ct_bx+i+v*32),q);
    const uint32_t x=(i+v*32)&((1u<<log_degree)-1);
    const uint32_t rotated=basic::BitReverse(
        (basic::BitReverse(x,log_degree+1)+1)*pack.galois-1,log_degree+1);
    const size_t dst=(size_t(limb)<<log_degree)+rotated;
    if constexpr (accumulate) {
      rb[v]=basic::Add(rb[v],dst_b[dst],q);
      ra[v]=basic::Add(ra[v],dst_a[dst],q);
    }
    dst_b[dst]=rb[v];
    dst_a[dst]=ra[v];
  }
}
}}
