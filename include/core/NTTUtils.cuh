#pragma once

#include "common/Basic.cuh"
#include "core/NTT.h"
#include "core/NTTLaunchConfig.h"

namespace cheddar {
namespace kernel {

__device__ __forceinline__ int SwizNTT9(const int idx) {
  return idx ^ ((idx >> 3) & 0x1c) ^ ((idx >> 6) & 3);
}

__device__ __forceinline__ int SwizNTT7(const int idx) {
  return idx ^ ((idx >> 4) & 0x10);
}

// Symmetric 8x8 in-warp register transpose within each 8-lane subwarp
// (lane & ~7). Eliminates the second SMEM roundtrip and __syncthreads() in
// 9-stage radix-8 NTTPhase2 and the first in INTTPhase1.
__device__ __forceinline__ void Transpose8x8Warp(uint32_t x[8], int lane) {
  const bool b0 = (lane & 1) != 0;
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const uint32_t send = b0 ? x[j] : x[j + 1];
    const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
    if (b0) x[j] = recv;
    else x[j + 1] = recv;
  }
  const bool b1 = (lane & 2) != 0;
#pragma unroll
  for (int base = 0; base < 8; base += 4) {
#pragma unroll
    for (int off = 0; off < 2; ++off) {
      const int j = base + off;
      const uint32_t send = b1 ? x[j] : x[j + 2];
      const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 2);
      if (b1) x[j] = recv;
      else x[j + 2] = recv;
    }
  }
  const bool b2 = (lane & 4) != 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t send = b2 ? x[j] : x[j + 4];
    const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 4);
    if (b2) x[j] = recv;
    else x[j + 4] = recv;
  }
}

/**
 * @brief Compute a = a + bw, b = a - bw
 *
 * @tparam word
 * @param a in range [-q, q)
 * @param b in range [-q, q)
 * @param w in range [0, q)
 * @param q (prime number)
 * @param q_inv (montgomery const)
 */
template <typename word>
__device__ __inline__ void ButterflyNTT(make_signed_t<word> &a,
                                        make_signed_t<word> &b, const word w,
                                        const word q,
                                        const make_signed_t<word> q_inv) {
  using signed_word = make_signed_t<word>;

  basic::AddIfNegative<word>(a, q);  // [0, q) range

  signed_word mult = basic::detail::__mult_montgomery_lazy<word>(
      b, static_cast<signed_word>(w), q, q_inv);  // (-q, q)
  basic::AddIfNegative<word>(mult, q);            // [0, q) range

  b = a - mult;        // (-q, q)
  a = (a - q) + mult;  // [-q, q)
}

/**
 * @brief Compute a = (a + b), b = (a - b)w
 *
 * @tparam word
 * @param a in range [-q, q)
 * @param b in range [-q, q)
 * @param w in range [0, q)
 * @param q (prime number)
 * @param q_inv (montgomery const)
 */
template <typename word>
__device__ __inline__ void ButterflyINTT(make_signed_t<word> &a,
                                         make_signed_t<word> &b, const word w,
                                         const word q,
                                         const make_signed_t<word> q_inv) {
  using signed_word = make_signed_t<word>;

  basic::AddIfNegative<word>(a, q);  // [0, q)
  basic::AddIfNegative<word>(b, q);  // [0, q)
  signed_word diff = a - b;  // (-q, q)
  a = (a - q) + b;           // [-q, q)
  b = basic::detail::__mult_montgomery_lazy<word>(
      diff, static_cast<signed_word>(w), q,
      q_inv);  // (-q, q)
}

// 32-bit Shoup (Harvey) butterflies for odd primes q < 2^31 (2q < 2^32).
// Precomputed w = {w_std, floor((uint64_t(w_std) << 32) / q)} avoids
// Montgomery reduction (3 IMADs vs 4 IMADs, zero predicates via unsigned min)
// and keeps outputs strictly in [0, q).
__device__ __forceinline__ void ButterflyNTTShoup(uint32_t &a, uint32_t &b,
                                                  const uint2 w,
                                                  const uint32_t q) {
  const uint32_t t = __umulhi(b, w.y);
  uint32_t m = b * w.x - t * q;  // in [0, 2q)
  m = min(m, m - q);             // in [0, q)
  const uint32_t a0 = a;
  const uint32_t s = a0 + m;     // in [0, 2q - 2] < 2^32
  a = min(s, s - q);             // in [0, q)
  const uint32_t d = a0 - m;     // [0, q) if a0 >= m, else [2^32 - q + 1, 2^32 - 1]
  b = min(d, d + q);             // in [0, q)
}

__device__ __forceinline__ void ButterflyINTTShoup(uint32_t &a, uint32_t &b,
                                                   const uint2 w,
                                                   const uint32_t q) {
  const uint32_t a0 = a;
  const uint32_t b0 = b;
  const uint32_t s = a0 + b0;        // in [0, 2q - 2] < 2^32
  a = min(s, s - q);                 // in [0, q)
  const uint32_t diff = a0 + q - b0; // in [1, 2q - 1] < 2^32
  const uint32_t t = __umulhi(diff, w.y);
  const uint32_t v = diff * w.x - t * q;  // in [0, 2q)
  b = min(v, v - q);                      // in [0, q)
}

template <int num_tw>
__device__ __forceinline__ void LoadShoupTwiddles(uint2 *dst,
                                                  const uint2 *src) {
  if constexpr (num_tw == 1) {
    dst[0] = __ldg(src);
  } else {
    static_assert(num_tw % 2 == 0);
    const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
#pragma unroll
    for (int i = 0; i < num_tw / 2; ++i) {
      const uint4 v = __ldg(src4 + i);
      dst[2 * i] = make_uint2(v.x, v.y);
      dst[2 * i + 1] = make_uint2(v.z, v.w);
    }
  }
}

template <int radix, int stage>
__device__ __forceinline__ void MultiRadixNTTFirstShoup(uint32_t *local,
                                                        int tw_idx,
                                                        const uint2 *w,
                                                        const uint32_t q) {
  if constexpr (stage > 1) {
    MultiRadixNTTFirstShoup<radix, stage - 1>(local, tw_idx, w, q);
  }
  constexpr int num_tw = 1 << (stage - 1);
  constexpr int stride = radix / (1 << stage);
  uint2 w_vec[num_tw];
  LoadShoupTwiddles<num_tw>(w_vec, w + (tw_idx << (stage - 1)));
#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyNTTShoup(local[i * 2 * stride + j],
                        local[i * 2 * stride + j + stride], w_vec[i], q);
    }
  }
}

template <int radix, int stage>
__device__ __forceinline__ void MultiRadixNTTShoup(uint32_t *local, int tw_idx,
                                                   const uint2 *w,
                                                   const uint32_t q) {
  constexpr int num_tw = radix / (1 << stage);
  constexpr int stride = (1 << (stage - 1));
  uint2 w_vec[num_tw];
  LoadShoupTwiddles<num_tw>(w_vec, w + tw_idx);
#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyNTTShoup(local[i * 2 * stride + j],
                        local[i * 2 * stride + j + stride], w_vec[i], q);
    }
  }
  if constexpr (stage > 1) {
    MultiRadixNTTShoup<radix, stage - 1>(local, 2 * tw_idx, w, q);
  }
}

template <int radix, int stage>
__device__ __forceinline__ void MultiRadixINTTShoup(uint32_t *local, int tw_idx,
                                                    const uint2 *w,
                                                    const uint32_t q) {
  if constexpr (stage > 1) {
    MultiRadixINTTShoup<radix, stage - 1>(local, 2 * tw_idx, w, q);
  }
  constexpr int num_tw = radix / (1 << stage);
  constexpr int stride = (1 << (stage - 1));
  uint2 w_vec[num_tw];
  LoadShoupTwiddles<num_tw>(w_vec, w + tw_idx);
#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyINTTShoup(local[i * 2 * stride + j],
                         local[i * 2 * stride + j + stride], w_vec[i], q);
    }
  }
}

template <int radix, int stage>
__device__ __forceinline__ void MultiRadixINTTLastShoup(uint32_t *local,
                                                        int tw_idx,
                                                        const uint2 *w,
                                                        const uint32_t q) {
  constexpr int num_tw = 1 << (stage - 1);
  constexpr int stride = radix / (1 << stage);
  uint2 w_vec[num_tw];
  LoadShoupTwiddles<num_tw>(w_vec, w + (tw_idx << (stage - 1)));
#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyINTTShoup(local[i * 2 * stride + j],
                         local[i * 2 * stride + j + stride], w_vec[i], q);
    }
  }
  if constexpr (stage > 1) {
    MultiRadixINTTLastShoup<radix, stage - 1>(local, tw_idx, w, q);
  }
}

template <typename word, int radix, int stage>
__device__ __inline__ void MultiRadixNTTFirst(make_signed_t<word> *local,
                                              int tw_idx, const word *w,
                                              const word q,
                                              const make_signed_t<word> q_inv) {
  // Recursive call
  if constexpr (stage > 1) {
    MultiRadixNTTFirst<word, radix, stage - 1>(local, tw_idx, w, q, q_inv);
  }

  constexpr int num_tw = 1 << (stage - 1);
  constexpr int stride = radix / (1 << stage);

  // Load twiddle factors
  word w_vec[num_tw];
  basic::VectorizedMove<word, num_tw>(w_vec, w + (tw_idx << (stage - 1)));

#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyNTT(local[i * 2 * stride + j],
                   local[i * 2 * stride + j + stride], w_vec[i], q, q_inv);
    }
  }
}
template <typename word, int radix, int stage>
__device__ __inline__ void MultiRadixINTTLast(make_signed_t<word> *local,
                                              int tw_idx, const word *w,
                                              const word q,
                                              const make_signed_t<word> q_inv) {
  constexpr int num_tw = 1 << (stage - 1);
  constexpr int stride = radix / (1 << stage);

  // Load twiddle factors
  word w_vec[num_tw];
  basic::VectorizedMove<word, num_tw>(w_vec, w + (tw_idx << (stage - 1)));

#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyINTT(local[i * 2 * stride + j],
                    local[i * 2 * stride + j + stride], w_vec[i], q, q_inv);
    }
  }

  // Recursive call
  if constexpr (stage > 1) {
    MultiRadixINTTLast<word, radix, stage - 1>(local, tw_idx, w, q, q_inv);
  }
}

template <typename word, int radix, int stage>
__device__ __inline__ void MultiRadixNTT(make_signed_t<word> *local, int tw_idx,
                                         const word *w, const word q,
                                         const make_signed_t<word> q_inv) {
  constexpr int num_tw = radix / (1 << stage);
  constexpr int stride = (1 << (stage - 1));

  // Load twiddle factors
  word w_vec[num_tw];
  basic::VectorizedMove<word, num_tw>(w_vec, w + tw_idx);

#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyNTT(local[i * 2 * stride + j],
                   local[i * 2 * stride + j + stride], w_vec[i], q, q_inv);
    }
  }

  // Recursive call
  if constexpr (stage > 1) {
    MultiRadixNTT<word, radix, stage - 1>(local, 2 * tw_idx, w, q, q_inv);
  }
}
template <typename word, int radix, int stage, int lsb_size,
          bool kNonNegInput = false>
__device__ __inline__ void MultiRadixNTT_OT(make_signed_t<word> *local,
                                            int tw_idx, const word *w,
                                            const word *w_msb, const word q,
                                            const make_signed_t<word> q_inv) {
  using signed_word = make_signed_t<word>;
  int last_tw_idx = (1 << (stage - 1)) * tw_idx;
  int msbIdx = last_tw_idx / lsb_size;
  int lsbIdx = last_tw_idx % lsb_size;

  constexpr int num_outer_blocks = radix / (1 << stage);  // 2
  constexpr int accumed_tw_num = (1 << (stage)) - 1;      // 3
  word twiddle_factor_set[accumed_tw_num * num_outer_blocks];

  constexpr int num_tw_factor = (1 << (stage - 1)) * num_outer_blocks;
  constexpr int offset = ((1 << (stage - 1)) - 1) * num_outer_blocks;
  // load last twiddle factor
  if constexpr (kExtendedOT) {
    if constexpr (std::is_same_v<word, uint32_t> && num_tw_factor == 4) {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4 *>(w + lsbIdx));
      const signed_word msb_v = static_cast<signed_word>(
          basic::StreamingLoadConst(w_msb + msbIdx));
      twiddle_factor_set[0 + offset] =
          basic::detail::__mult_montgomery_lazy<word>(w4.x, msb_v, q, q_inv);
      twiddle_factor_set[1 + offset] =
          basic::detail::__mult_montgomery_lazy<word>(w4.y, msb_v, q, q_inv);
      twiddle_factor_set[2 + offset] =
          basic::detail::__mult_montgomery_lazy<word>(w4.z, msb_v, q, q_inv);
      twiddle_factor_set[3 + offset] =
          basic::detail::__mult_montgomery_lazy<word>(w4.w, msb_v, q, q_inv);
    } else {
#pragma unroll
      for (int i = 0; i < num_tw_factor; i++) {
        twiddle_factor_set[i + offset] =
            basic::detail::__mult_montgomery_lazy<word>(
                w[lsbIdx + i], static_cast<signed_word>(w_msb[msbIdx]), q, q_inv);
      }
    }

    // compute all twiddle factors with the last stage twiddle factor
#pragma unroll
    for (int curr_stage = stage; curr_stage > 1; curr_stage--) {
      int src_offset = ((1 << (curr_stage - 1)) - 1) * num_outer_blocks;
      int dst_offset = ((1 << (curr_stage - 2)) - 1) * num_outer_blocks;
      int curr_stage_tw_num = ((1 << (curr_stage - 1))) * num_outer_blocks;
#pragma unroll
      for (int i = 0; i < curr_stage_tw_num / 2; i++) {
        word operand = twiddle_factor_set[src_offset + i * 2];
        twiddle_factor_set[dst_offset + i] =
            basic::detail::__mult_montgomery_lazy<word>(
                operand, static_cast<signed_word>(operand), q, q_inv);
      }
    }

    // compute with the twiddle factor set
#pragma unroll
    for (int curr_stage = 1; curr_stage <= stage; curr_stage++) {
      int block_size = (1 << (stage - curr_stage + 1));
      int num_blocks = (radix / block_size);
      int tw_offset = ((1 << (curr_stage - 1)) - 1) * num_outer_blocks;
#pragma unroll
      for (int curr_block = 0; curr_block < num_blocks; curr_block++) {
        int stride = block_size / 2;
#pragma unroll
        for (int i = 0; i < stride; i++) {
          if (kNonNegInput && curr_stage == 1) {
            signed_word &a = local[curr_block * block_size + i];
            signed_word &b = local[curr_block * block_size + i + stride];
            signed_word mult = basic::detail::__mult_montgomery_lazy<word>(
                b, static_cast<signed_word>(twiddle_factor_set[tw_offset + curr_block]),
                q, q_inv);
            basic::AddIfNegative<word>(mult, q);
            b = a - mult;
            a = (a - static_cast<signed_word>(q)) + mult;
          } else {
            ButterflyNTT(local[curr_block * block_size + i],
                         local[curr_block * block_size + i + stride],
                         twiddle_factor_set[tw_offset + curr_block], q, q_inv);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int curr_stage = 1; curr_stage <= stage; curr_stage++) {
      int block_size = (1 << (stage - curr_stage + 1));
      int num_blocks = (radix / block_size);
      if (curr_stage == stage) {
        word OT_factors[num_tw_factor];
#pragma unroll
        for (int i = 0; i < num_tw_factor; i++) {
          OT_factors[i] = basic::detail::__mult_montgomery_lazy<word>(
              w[lsbIdx + i], static_cast<signed_word>(w_msb[msbIdx]), q, q_inv);
        }

#pragma unroll
        for (int curr_block = 0; curr_block < num_blocks; curr_block++) {
          int stride = block_size / 2;
#pragma unroll
          for (int i = 0; i < stride; i++) {
            ButterflyNTT(local[curr_block * block_size + i],
                         local[curr_block * block_size + i + stride],
                         OT_factors[curr_block], q, q_inv);
          }
        }
        continue;
      }
#pragma unroll
      for (int curr_block = 0; curr_block < num_blocks; curr_block++) {
        int stride = block_size / 2;
#pragma unroll
        for (int i = 0; i < stride; i++) {
          ButterflyNTT(local[curr_block * block_size + i],
                       local[curr_block * block_size + i + stride],
                       w[(1 << (curr_stage - 1)) * tw_idx + curr_block], q,
                       q_inv);
        }
      }
    }
  }
}

template <typename word, int radix, int stage>
__device__ __inline__ void MultiRadixINTT(make_signed_t<word> *local,
                                          int tw_idx, const word *w,
                                          const word q,
                                          const make_signed_t<word> q_inv) {
  // Recursive call
  if constexpr (stage > 1) {
    MultiRadixINTT<word, radix, stage - 1>(local, 2 * tw_idx, w, q, q_inv);
  }

  constexpr int num_tw = radix / (1 << stage);
  constexpr int stride = (1 << (stage - 1));

  // Load twiddle factors
  word w_vec[num_tw];
  basic::VectorizedMove<word, num_tw>(w_vec, w + tw_idx);

#pragma unroll
  for (int i = 0; i < num_tw; i++) {
#pragma unroll
    for (int j = 0; j < stride; j++) {
      ButterflyINTT(local[i * 2 * stride + j],
                    local[i * 2 * stride + j + stride], w_vec[i], q, q_inv);
    }
  }
}
template <typename word, int radix, int stage, int lsb_size,
          bool kNonNegInput = false>
__device__ __inline__ void MultiRadixINTT_OT(make_signed_t<word> *local,
                                             int tw_idx, const word *w,
                                             const word *w_msb, const word q,
                                             const make_signed_t<word> q_inv) {
  using signed_word = make_signed_t<word>;
  int first_tw_idx = (1 << (stage - 1)) * tw_idx;
  int msbIdx = first_tw_idx / lsb_size;
  int lsbIdx = first_tw_idx % lsb_size;

  constexpr int num_outer_blocks = radix / (1 << stage);  // 4
  constexpr int accumed_tw_num = (1 << (stage)) - 1;      // 3
  word twiddle_factor_set[accumed_tw_num * num_outer_blocks];

  constexpr int num_tw_factor = (1 << (stage - 1)) * num_outer_blocks;
  if constexpr (kExtendedOT) {
    // load first twiddle factor
    if constexpr (std::is_same_v<word, uint32_t> && num_tw_factor == 4) {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4 *>(w + lsbIdx));
      const signed_word msb_v = static_cast<signed_word>(
          basic::StreamingLoadConst(w_msb + msbIdx));
      twiddle_factor_set[0] =
          basic::detail::__mult_montgomery_lazy<word>(w4.x, msb_v, q, q_inv);
      twiddle_factor_set[1] =
          basic::detail::__mult_montgomery_lazy<word>(w4.y, msb_v, q, q_inv);
      twiddle_factor_set[2] =
          basic::detail::__mult_montgomery_lazy<word>(w4.z, msb_v, q, q_inv);
      twiddle_factor_set[3] =
          basic::detail::__mult_montgomery_lazy<word>(w4.w, msb_v, q, q_inv);
    } else {
#pragma unroll
      for (int i = 0; i < num_tw_factor; i++) {
        twiddle_factor_set[i] = basic::detail::__mult_montgomery_lazy<word>(
            w[lsbIdx + i], static_cast<signed_word>(w_msb[msbIdx]), q, q_inv);
      }
    }

    // compute all twiddle factors with the first stage twiddle factor
    int accum = 0;
#pragma unroll
    for (int curr_stage = 1; curr_stage < stage; curr_stage++) {
      int curr_stage_tw_num = num_outer_blocks * (1 << (stage - curr_stage));
#pragma unroll
      for (int i = 0; i < curr_stage_tw_num / 2; i++) {
        word operand = twiddle_factor_set[accum + i * 2];
        twiddle_factor_set[curr_stage_tw_num + accum + i] =
            basic::detail::__mult_montgomery_lazy<word>(
                operand, static_cast<signed_word>(operand), q, q_inv);
      }
      accum += curr_stage_tw_num;
    }
    accum = 0;
#pragma unroll
    for (int curr_stage = 1; curr_stage <= stage; curr_stage++) {
      int block_size = (1 << curr_stage);
      int num_blocks = (radix / block_size);
      // int tw_offset = accum;
#pragma unroll
      for (int curr_block = 0; curr_block < num_blocks; curr_block++) {
        int stride = block_size / 2;
#pragma unroll
        for (int i = 0; i < stride; i++) {
          if (kNonNegInput && curr_stage == 1) {
            signed_word &a = local[curr_block * block_size + i];
            signed_word &b = local[curr_block * block_size + i + stride];
            const signed_word diff = a - b;
            a = (a - static_cast<signed_word>(q)) + b;
            b = basic::detail::__mult_montgomery_lazy<word>(
                diff, static_cast<signed_word>(twiddle_factor_set[accum + curr_block]),
                q, q_inv);
          } else {
            ButterflyINTT(local[curr_block * block_size + i],
                          local[curr_block * block_size + i + stride],
                          twiddle_factor_set[accum + curr_block], q, q_inv);
          }
        }
      }
      accum += num_blocks;
    }
  } else {
#pragma unroll
    for (int curr_stage = 1; curr_stage <= stage; curr_stage++) {
      int block_size = (1 << curr_stage);
      int num_blocks = (radix / block_size);
      if (curr_stage == 1) {
        word OT_factors[num_tw_factor];
#pragma unroll
        for (int i = 0; i < num_tw_factor; i++) {
          OT_factors[i] = basic::detail::__mult_montgomery_lazy<word>(
              w[lsbIdx + i], static_cast<signed_word>(w_msb[msbIdx]), q, q_inv);
        }
#pragma unroll
        for (int curr_block = 0; curr_block < num_blocks; curr_block++) {
          int stride = block_size / 2;
#pragma unroll
          for (int i = 0; i < stride; i++) {
            ButterflyINTT(local[curr_block * block_size + i],
                          local[curr_block * block_size + i + stride],
                          OT_factors[curr_block], q, q_inv);
          }
        }
        continue;
      }
#pragma unroll
      for (int curr_block = 0; curr_block < num_blocks; curr_block++) {
        int stride = block_size / 2;
#pragma unroll
        for (int i = 0; i < stride; i++) {
          ButterflyINTT(local[curr_block * block_size + i],
                        local[curr_block * block_size + i + stride],
                        w[(1 << (stage - curr_stage)) * tw_idx + curr_block], q,
                        q_inv);
        }
      }
    }
  }
}

template <typename word>
__device__ __inline__ void NopFunc(make_signed_t<word> &result,
                                   const make_signed_t<word> a, const word b,
                                   const word prime,
                                   const make_signed_t<word> montgomery) {}
template <typename word>
__device__ __inline__ void MultConstLazy(make_signed_t<word> &result,
                                         const make_signed_t<word> a,
                                         const word b, const word prime,
                                         const make_signed_t<word> montgomery) {
  result = basic::detail::__mult_montgomery_lazy<word>(
      a, static_cast<make_signed_t<word>>(b), prime, montgomery);
}

template <typename word>
__device__ __inline__ void MultConst(make_signed_t<word> &result,
                                     const make_signed_t<word> a, const word b,
                                     const word prime,
                                     const make_signed_t<word> montgomery) {
  auto temp = basic::detail::__mult_montgomery_lazy<word>(
      a, static_cast<make_signed_t<word>>(b), prime, montgomery);
  if constexpr (std::is_same_v<word, uint32_t>) {
    const uint32_t u = static_cast<uint32_t>(temp);
    result = static_cast<int32_t>(min(u, u + prime));
    return;
  }
  basic::AddIfNegative<word>(temp, prime);
  result = temp;
}

template <typename word>
__device__ __inline__ void MultConstNormalize(
    make_signed_t<word> &result, const make_signed_t<word> a, const word b,
    const word prime, const make_signed_t<word> montgomery) {
  auto temp = basic::detail::__mult_montgomery_lazy<word>(
      a, static_cast<make_signed_t<word>>(b), prime, montgomery);
  if constexpr (std::is_same_v<word, uint32_t>) {
    uint32_t u = static_cast<uint32_t>(temp);
    u = min(u, u + prime);
    result = (u > (prime >> 1)) ? static_cast<int32_t>(u - prime)
                                : static_cast<int32_t>(u);
    return;
  }
  basic::AddIfNegative<word>(temp, prime);
  if (temp > (prime >> 1)) temp -= prime;
  result = temp;
}

}  // namespace kernel

}  // namespace cheddar
