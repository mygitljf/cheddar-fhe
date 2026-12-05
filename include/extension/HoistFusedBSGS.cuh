#pragma once
#include "extension/HoistFusedTileMap.h"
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
} }
#endif
#endif

namespace cheddar { namespace kernel {
struct FusedBSGSPack {
  const uint32_t *modup[4]{};
  const uint32_t *key_b[16][4]{};
  SeededKey seeds[16];
  uint32_t galois[16]{};  // Forward gather factors (inverse of BS scatter).
  int key_extra[16]{};
  const uint32_t *plaintext[4][16]{};
  int plaintext_shift[4][16]{};
  uint32_t *dst_b[4]{};
  uint32_t *dst_a[4]{};
  const uint32_t *baby0_b=nullptr,*baby0_a=nullptr,*pseudo_b=nullptr;
  int num_bs=0,num_accum=0,num_q=0,prime_offset=0,polynomial_offset=0,zero_index=0;
  ModUpOriginalSlices<uint32_t> original_slices;
};
static_assert(sizeof(FusedBSGSPack)+2*sizeof(void*)<4096,"Fused BSGS kernel arguments exceed 4 KiB");

struct FusedBSGSStoredPack {
  const uint32_t *modup[5]{};
  const uint32_t *key_b[16][5]{};
  const uint32_t *key_a[16][5]{};
  uint32_t galois[16]{};
  int key_extra[16]{};
  const uint32_t *plaintext[4][16]{};
  int plaintext_shift[4][16]{};
  uint32_t *dst_b[4]{}, *dst_a[4]{};
  const uint32_t *baby0_b=nullptr, *baby0_a=nullptr, *pseudo_b=nullptr;
  int num_bs=0, num_accum=0, num_q=0, num_total=0, prime_offset=0, polynomial_offset=0, zero_index=0;
};
static_assert(sizeof(FusedBSGSStoredPack) + 2 * sizeof(void*) < 4096,
              "stored fused BSGS launch pack must fit CUDA inline arguments");

template <int num_giants>
__global__ void FusedBSGSStoredKernel(FusedBSGSStoredPack pack,
                                       const uint32_t *primes,
                                       const int32_t *inv_primes) {
  static_assert(num_giants == 2 || num_giants == 4,
                "fused BSGS supports GS2 and GS4");
  __shared__ uint32_t tiles[4][2][256];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int log_degree = cm_log_degree();
  const size_t first = (size_t(blockIdx.x) * 4 + warp) * 256;
  const int limb = static_cast<int>(first >> log_degree);
  if (limb >= pack.num_total) return;
  const uint32_t q = primes[limb];
  const int32_t qi = inv_primes[limb];
  const uint32_t output_x = first & ((1u << log_degree) - 1);
  uint32_t accum_b[num_giants][8] = {}, accum_a[num_giants][8] = {};
  for (int baby = 0; baby < pack.num_bs; ++baby) {
    if (baby == pack.zero_index) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        tiles[warp][0][v * 32 + lane] =
            basic::StreamingLoad(pack.baby0_b + first + v * 32 + lane);
        tiles[warp][1][v * 32 + lane] =
            basic::StreamingLoad(pack.baby0_a + first + v * 32 + lane);
      }
    } else {
      const uint32_t source_tile = hoist_fused::SourceTile(
          output_x, pack.galois[baby], log_degree);
      const size_t i = (size_t(limb) << log_degree) + source_tile + lane;
      const size_t key_i = i + (limb >= pack.num_q ? pack.key_extra[baby] : 0);
      uint32_t rb[8] = {}, ra[8] = {};
#pragma unroll
      for (int digit = 0; digit < 5; ++digit) {
        if (digit >= pack.num_accum) break;
        const uint32_t *m = pack.modup[digit];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const uint32_t mv = __ldg(m + i + v * 32);
          const uint32_t kb = basic::StreamingLoad(
              pack.key_b[baby][digit] + key_i + v * 32);
          const uint32_t ka = basic::StreamingLoad(
              pack.key_a[baby][digit] + key_i + v * 32);
          rb[v] = basic::Add(rb[v], basic::MultMontgomery(mv, kb, q, qi), q);
          ra[v] = basic::Add(ra[v], basic::MultMontgomery(mv, ka, q, qi), q);
        }
      }
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        if (limb < pack.num_q)
          rb[v] = basic::Add(rb[v], basic::StreamingLoad(
              pack.pseudo_b + i + v * 32), q);
        tiles[warp][0][v * 32 + lane] = rb[v];
        tiles[warp][1][v * 32 + lane] = ra[v];
      }
    }
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t source = baby == pack.zero_index
          ? static_cast<uint32_t>(v * 32 + lane)
          : hoist_fused::SourceWithinTile(output_x + v * 32 + lane,
                                          pack.galois[baby], log_degree);
      const uint32_t b = tiles[warp][0][source];
      const uint32_t a = tiles[warp][1][source];
      const size_t output_i = first + v * 32 + lane;
#pragma unroll
      for (int giant = 0; giant < num_giants; ++giant) {
        const uint32_t *pt = pack.plaintext[giant][baby];
        if (pt != nullptr) {
          const uint32_t m = basic::StreamingLoad(
              pt + (output_i >> pack.plaintext_shift[giant][baby]));
          accum_b[giant][v] = basic::Add(accum_b[giant][v],
              basic::MultMontgomery(b, m, q, qi), q);
          accum_a[giant][v] = basic::Add(accum_a[giant][v],
              basic::MultMontgomery(a, m, q, qi), q);
        }
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int giant = 0; giant < num_giants; ++giant) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const size_t output_i = first + v * 32 + lane;
      pack.dst_b[giant][output_i] = accum_b[giant][v];
      pack.dst_a[giant][output_i] = accum_a[giant][v];
    }
  }
}

// A warp owns 256 output coefficients. Every odd automorphism maps that whole
// output tile to one aligned source tile. Generate the original eight values
// per lane there, then reorder through shared memory. Exactly one random8 is
// evaluated per original lane/digit/rotation, as in the unfused producer.
template<bool use_original_slices,int num_giants=4>
__global__ void FusedBSGSFourKernel(FusedBSGSPack pack,const uint32_t *primes,
                                   const int32_t *inv_primes) {
  static_assert(num_giants==2||num_giants==4,"Fused BSGS supports two or four giants");
  __shared__ uint32_t tiles[4][2][256];  // Four independent warps, 8 KiB.
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  const int log_degree=cm_log_degree();
  const size_t first=(size_t(blockIdx.x)*4+warp)*256;
  const int limb=first>>log_degree;
  const uint32_t q=primes[limb];const int32_t qi=inv_primes[limb];
  const uint64_t mu = UINT64_MAX / q;
  const uint64_t limit = mu * q;
  const uint32_t output_x=first&((1u<<log_degree)-1);
  uint32_t accum_b[num_giants][8]={},accum_a[num_giants][8]={};
  for(int baby=0;baby<pack.num_bs;++baby){
    if(baby==pack.zero_index){
#pragma unroll
      for(int v=0;v<8;++v){
        tiles[warp][0][v*32+lane]=basic::StreamingLoad(pack.baby0_b+first+v*32+lane);
        tiles[warp][1][v*32+lane]=basic::StreamingLoad(pack.baby0_a+first+v*32+lane);
      }
    }else{
      const uint32_t source_tile=hoist_fused::SourceTile(output_x,pack.galois[baby],log_degree);
      const size_t i=(size_t(limb)<<log_degree)+source_tile+lane;
      const size_t key_i=i+(limb>=pack.num_q?pack.key_extra[baby]:0);
      const size_t absolute=key_i+(size_t(pack.prime_offset)<<log_degree);
      const uint32_t counter=(absolute/256)*32+absolute%32;
      uint32_t rb[8]={},ra[8]={};
#pragma unroll
      for(int digit=0;digit<4;++digit)if(digit<pack.num_accum){
        uint32_t random[8];
        seeded::Random8WithMu(
            random, pack.seeds[baby].words, counter,
            digit + pack.polynomial_offset, q, mu, limit);
        const uint32_t *m=pack.modup[digit];
        if constexpr(use_original_slices)m=pack.original_slices.Select(digit,limb,m);
#pragma unroll
        for(int v=0;v<8;++v){
          const uint32_t value=__ldg(m+i+v*32);
          const uint32_t key=basic::StreamingLoad(pack.key_b[baby][digit]+key_i+v*32);
          rb[v]=basic::Add(rb[v],basic::MultMontgomery(value,key,q,qi),q);
          ra[v]=basic::Add(ra[v],basic::MultMontgomery(value,random[v],q,qi),q);
        }
      }
#pragma unroll
      for(int v=0;v<8;++v){
        if(limb<pack.num_q)rb[v]=basic::Add(rb[v],basic::StreamingLoad(pack.pseudo_b+i+v*32),q);
        tiles[warp][0][v*32+lane]=rb[v];tiles[warp][1][v*32+lane]=ra[v];
      }
    }
    __syncwarp();
#pragma unroll
    for(int v=0;v<8;++v){
      const uint32_t source=baby==pack.zero_index?v*32+lane:
          hoist_fused::SourceWithinTile(output_x+v*32+lane,pack.galois[baby],log_degree);
      const uint32_t b=tiles[warp][0][source],a=tiles[warp][1][source];
      const size_t output_i=first+v*32+lane;
#pragma unroll
      for(int giant=0;giant<num_giants;++giant){
        const uint32_t *pt=pack.plaintext[giant][baby];
        if(pt){
          const uint32_t m=basic::StreamingLoad(pt+(output_i>>pack.plaintext_shift[giant][baby]));
          accum_b[giant][v]=basic::Add(accum_b[giant][v],basic::MultMontgomery(b,m,q,qi),q);
          accum_a[giant][v]=basic::Add(accum_a[giant][v],basic::MultMontgomery(a,m,q,qi),q);
        }
      }
    }
    __syncwarp();  // No warp may overwrite its tile before all readers finish.
  }
#pragma unroll
  for(int giant=0;giant<num_giants;++giant){
#pragma unroll
    for(int v=0;v<8;++v){
      const size_t output_i=first+v*32+lane;
      pack.dst_b[giant][output_i]=accum_b[giant][v];
      pack.dst_a[giant][output_i]=accum_a[giant][v];
    }
  }
}
}}
