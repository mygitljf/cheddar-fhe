#pragma once
#include <cstdint>
#ifndef __CUDACC__
#define CHEDDAR_FUSED_HD
#else
#define CHEDDAR_FUSED_HD __host__ __device__
#endif
namespace cheddar { namespace hoist_fused {
CHEDDAR_FUSED_HD inline uint32_t Reverse(uint32_t x,int bits){
#ifdef __CUDA_ARCH__
  return __brev(x)>>(32-bits);
#else
  uint32_t y=0;while(bits--){y=y*2+(x&1);x>>=1;}return y;
#endif
}
CHEDDAR_FUSED_HD inline uint32_t SourceTile(uint32_t output, uint32_t factor, int log_degree){
  return Reverse((Reverse(output,log_degree+1)+1)*factor-1,log_degree+1)&~255u;
}
CHEDDAR_FUSED_HD inline uint32_t SourceWithinTile(uint32_t output, uint32_t factor, int log_degree){
  return Reverse((Reverse(output,log_degree+1)+1)*factor-1,log_degree+1)&255u;
}
}}
#undef CHEDDAR_FUSED_HD
