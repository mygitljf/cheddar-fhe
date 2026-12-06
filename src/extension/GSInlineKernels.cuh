#pragma once

// Experiment selectors. This candidate selects one-term lookahead with two outputs.
#ifndef CHEDDAR_GS_LOOKAHEAD
#define CHEDDAR_GS_LOOKAHEAD 1
#endif
#ifndef CHEDDAR_GS_OUTPUT_TILE
#define CHEDDAR_GS_OUTPUT_TILE 2
#endif
static_assert(CHEDDAR_GS_LOOKAHEAD >= 0 && CHEDDAR_GS_LOOKAHEAD <= 2);
static_assert(CHEDDAR_GS_OUTPUT_TILE == 1 || CHEDDAR_GS_OUTPUT_TILE == 2);

#include "common/Basic.cuh"
#include "common/ModUpSlices.h"

// Include after __cm_log_degree has been defined by ConstantMemory.cuh in
// production, or by the standalone comparator. Avoid another CUDA symbol
// declaration here: nvcc emits a duplicate host shadow for it in the same TU.

namespace cheddar {
namespace kernel {

template <typename word>
struct BSInlinePointers {
  const word *modup[5]{};
  const word *key_b[16][5]{};
  const word *key_a[16][5]{};
  word *dst_bx[16]{}, *dst_ax[16]{};
  word key_extra[16]{}, galois[16]{};
  ModUpOriginalSlices<word> original_slices{};
  int digit_offset = 0;
  bool use_original_slices = false;
};
static_assert(sizeof(BSInlinePointers<uint32_t>) < 4096,
              "baby-step inline launch arguments must fit in 4 KiB");

template <typename word, int num_accum_padded>
__global__ void BSFusedInlineKernel(
    const __grid_constant__ BSInlinePointers<word> ptrs, int num_accum,
    int num_rotations,
    const word *primes, const make_signed_t<word> *inv_primes,
    int num_q_primes, const word *pseudo_b) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int log_degree = cm_log_degree();
  const int limb = i >> log_degree;
  const word q = primes[limb];
  const auto qi = inv_primes[limb];
  word modup[num_accum_padded] = {};
#pragma unroll
  for (int digit = 0; digit < num_accum_padded; ++digit)
    if (digit < num_accum) {
      const word *digit_ptr = ptrs.modup[digit];
      if (ptrs.use_original_slices)
        digit_ptr = ptrs.original_slices.Select(ptrs.digit_offset + digit, limb,
                                                digit_ptr);
      modup[digit] = basic::StreamingLoad(digit_ptr + i);
    }
  for (int rotation = 0; rotation < num_rotations; ++rotation) {
    word rb = 0, ra = 0;
    const size_t key_i = i + (limb >= num_q_primes ? ptrs.key_extra[rotation] : 0);
#pragma unroll
    for (int digit = 0; digit < num_accum_padded; ++digit) {
      if (digit >= num_accum) continue;
      const word kb = basic::StreamingLoad(ptrs.key_b[rotation][digit] + key_i);
      const word ka = basic::StreamingLoad(ptrs.key_a[rotation][digit] + key_i);
      rb = basic::Add(rb, basic::MultMontgomery(modup[digit], kb, q, qi), q);
      ra = basic::Add(ra, basic::MultMontgomery(modup[digit], ka, q, qi), q);
    }
    if (limb < num_q_primes)
      rb = basic::Add(rb, basic::StreamingLoad(pseudo_b + i), q);
    const uint32_t x = static_cast<uint32_t>(i) & ((1u << log_degree) - 1);
    uint32_t dst = basic::BitReverse(x, log_degree + 1) + 1;
    dst = dst * ptrs.galois[rotation] - 1;
    dst = basic::BitReverse(dst, log_degree + 1);
    const size_t out = (size_t(limb) << log_degree) + dst;
    ptrs.dst_bx[rotation][out] = rb;
    ptrs.dst_ax[rotation][out] = ra;
  }
}

__device__ __forceinline__ uint4 BSPermuteScatterLanes(uint4 v, uint32_t idx,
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

template <int num_accum_padded>
__global__ void BSFusedInlineKernel4(
    const __grid_constant__ BSInlinePointers<uint32_t> ptrs, int num_accum,
    int num_rotations, const uint32_t *primes, const int32_t *inv_primes,
    int num_q_primes, const uint32_t *pseudo_b) {
  const size_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const int log_degree = cm_log_degree();
  const int limb = i >> log_degree;
  const uint32_t q = primes[limb];
  const int32_t qi = inv_primes[limb];
  uint4 modup[num_accum_padded] = {};
#pragma unroll
  for (int digit = 0; digit < num_accum_padded; ++digit) {
    if (digit < num_accum) {
      const uint32_t *digit_ptr = ptrs.modup[digit];
      if (ptrs.use_original_slices)
        digit_ptr = ptrs.original_slices.Select(ptrs.digit_offset + digit,
                                                limb, digit_ptr);
      modup[digit] = *reinterpret_cast<const uint4 *>(digit_ptr + i);
    }
  }
  uint4 pseudo = {};
  if (limb < num_q_primes)
    pseudo = *reinterpret_cast<const uint4 *>(pseudo_b + i);
  const uint32_t mask = (1u << log_degree) - 1;
  const uint32_t rev0 = basic::BitReverse(i & mask, log_degree + 1) + 1;
  for (int rotation = 0; rotation < num_rotations; ++rotation) {
    uint32_t rb[4] = {}, ra[4] = {};
    const size_t key_i =
        i + (limb >= num_q_primes ? ptrs.key_extra[rotation] : 0);
#pragma unroll
    for (int digit = 0; digit < num_accum_padded; ++digit) {
      if (digit >= num_accum) continue;
      const uint4 kb = *reinterpret_cast<const uint4 *>(
          ptrs.key_b[rotation][digit] + key_i);
      const uint4 ka = *reinterpret_cast<const uint4 *>(
          ptrs.key_a[rotation][digit] + key_i);
#pragma unroll
      for (int lane = 0; lane < 4; ++lane) {
        const uint32_t m = lane == 0 ? modup[digit].x
                           : lane == 1 ? modup[digit].y
                           : lane == 2 ? modup[digit].z
                                        : modup[digit].w;
        const uint32_t b = lane == 0 ? kb.x : lane == 1 ? kb.y : lane == 2 ? kb.z : kb.w;
        const uint32_t a = lane == 0 ? ka.x : lane == 1 ? ka.y : lane == 2 ? ka.z : ka.w;
        rb[lane] = basic::Add(rb[lane], basic::MultMontgomery(m, b, q, qi), q);
        ra[lane] = basic::Add(ra[lane], basic::MultMontgomery(m, a, q, qi), q);
      }
    }
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      if (limb < num_q_primes) {
        const uint32_t pseudo_value = lane == 0 ? pseudo.x
                                      : lane == 1 ? pseudo.y
                                      : lane == 2 ? pseudo.z
                                                   : pseudo.w;
        rb[lane] = basic::Add(rb[lane], pseudo_value, q);
      }
    }
    const uint32_t dst0 = basic::BitReverse(
        rev0 * ptrs.galois[rotation] - 1, log_degree + 1);
    const size_t write_idx = (size_t(limb) << log_degree) + (dst0 & ~3u);
    uint4 out_b = make_uint4(rb[0], rb[1], rb[2], rb[3]);
    uint4 out_a = make_uint4(ra[0], ra[1], ra[2], ra[3]);
    out_b = BSPermuteScatterLanes(out_b, dst0, ptrs.galois[rotation]);
    out_a = BSPermuteScatterLanes(out_a, dst0, ptrs.galois[rotation]);
    *reinterpret_cast<uint4 *>(ptrs.dst_bx[rotation] + write_idx) = out_b;
    *reinterpret_cast<uint4 *>(ptrs.dst_ax[rotation] + write_idx) = out_a;
  }
}

// Bounded 16-by-16 launch metadata keeps arbitrary FFT BSGS splits on the
// compact-plaintext path without allocating/copying five device pointer arrays.
// CUDA copies this POD value into launch parameters; the complete argument
// list remains below the 4 KiB limit, including the two counts and prime tables.
template <typename word>
struct GSInlinePointers {
  const word *bx[16];
  const word *ax[16];
  const word *mx[256];
  int mx_shifts[256];
  word *dst_bx[16];
  word *dst_ax[16];
};
static_assert(sizeof(GSInlinePointers<uint32_t>) ==
              320 * sizeof(void *) + 256 * sizeof(int));
static_assert(sizeof(GSInlinePointers<uint32_t>) + 2 * sizeof(int) +
                  2 * sizeof(void *) < 4096,
              "Giant-step inline launch arguments must fit in 4 KiB");

template <int width>
__device__ __forceinline__ void GSVectorLoad(uint32_t *out,
                                             const uint32_t *src) {
#pragma unroll
  for (int i = 0; i < width; ++i) out[i] = basic::StreamingLoad(src + i);
}

template <int width>
__device__ __forceinline__ void GSVectorStore(uint32_t *dst,
                                              const uint32_t *value) {
#pragma unroll
  for (int i = 0; i < width; ++i) dst[i] = value[i];
}

template <typename word, int num_bs_padded, int width>
__global__ void GSFusedVectorKernel(
    const GSInlinePointers<word> ptrs, int num_bs, int num_gs,
    const word *primes, const make_signed_t<word> *inv_primes,
    int coefficient_offset = 0) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int absolute_i = i + coefficient_offset;
  const int prime_index = absolute_i >> cm_log_degree();
  const word prime = primes[prime_index];
  const auto montgomery = inv_primes[prime_index];
  word bx_values[num_bs_padded][width] = {};
  word ax_values[num_bs_padded][width] = {};
#pragma unroll
  for (int j = 0; j < num_bs_padded; ++j) {
    if (j < num_bs) {
#pragma unroll
      for (int lane = 0; lane < width; ++lane) {
        bx_values[j][lane] = basic::StreamingLoad(ptrs.bx[j] + absolute_i + lane);
        ax_values[j][lane] = basic::StreamingLoad(ptrs.ax[j] + absolute_i + lane);
      }
    }
  }
  for (int k = 0; k < num_gs; ++k) {
    word res_bx[width] = {}, res_ax[width] = {};
#pragma unroll
    for (int j = 0; j < num_bs_padded; ++j) {
      if (j >= num_bs) continue;
      const word *plaintext = ptrs.mx[j + k * num_bs];
      if (plaintext == nullptr) continue;
#pragma unroll
      for (int lane = 0; lane < width; ++lane) {
        const int shift = ptrs.mx_shifts[j + k * num_bs];
        const word mx = basic::StreamingLoad(plaintext + ((absolute_i + lane) >> shift));
        res_bx[lane] = basic::Add(res_bx[lane], basic::MultMontgomery(
            bx_values[j][lane], mx, prime, montgomery), prime);
        res_ax[lane] = basic::Add(res_ax[lane], basic::MultMontgomery(
            ax_values[j][lane], mx, prime, montgomery), prime);
      }
    }
#pragma unroll
    for (int lane = 0; lane < width; ++lane) {
      ptrs.dst_bx[k][absolute_i + lane] = res_bx[lane];
      ptrs.dst_ax[k][absolute_i + lane] = res_ax[lane];
    }
  }
}

template <typename word, int num_bs_padded>
__global__ void GSFusedInlineKernel(
    const GSInlinePointers<word> ptrs, int num_bs, int num_gs,
    const word *primes,
    const make_signed_t<word> *inv_primes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int prime_index = i >> __cm_log_degree;
  const word prime = primes[prime_index];
  const auto montgomery = inv_primes[prime_index];
  word bx_values[num_bs_padded] = {};
  word ax_values[num_bs_padded] = {};
#pragma unroll
  for (int j = 0; j < num_bs_padded; ++j) {
    if (j < num_bs) {
      bx_values[j] = basic::StreamingLoad(ptrs.bx[j] + i);
      ax_values[j] = basic::StreamingLoad(ptrs.ax[j] + i);
    }
  }
  for (int k = 0; k < num_gs; ++k) {
    word res_bx = 0;
    word res_ax = 0;
#pragma unroll
    for (int j = 0; j < num_bs_padded; ++j) {
      if (j >= num_bs) continue;
      const word *plaintext = ptrs.mx[j + k * num_bs];
      if (plaintext == nullptr) continue;
      const word mx_value = basic::StreamingLoad(plaintext + (i >> ptrs.mx_shifts[j+k*num_bs]));
      const word b_product =
          basic::MultMontgomery(bx_values[j], mx_value, prime, montgomery);
      const word a_product =
          basic::MultMontgomery(ax_values[j], mx_value, prime, montgomery);
      res_bx = basic::Add(res_bx, b_product, prime);
      res_ax = basic::Add(res_ax, a_product, prime);
    }
    ptrs.dst_bx[k][i] = res_bx;
    ptrs.dst_ax[k][i] = res_ax;
  }
}

// This load returns the additive identity for absent diagonals and padded
// entries; compressed storage uses exactly the original coefficient shift.
template <typename word>
__device__ __forceinline__ word GSLoadPipelinePlaintext(
    const GSInlinePointers<word> &ptrs, int j, int k, int num_bs,
    int num_gs, int i) {
  if (j >= num_bs || k >= num_gs) return 0;
  const int entry = j + k * num_bs;
  const word *plaintext = ptrs.mx[entry];
  if (plaintext == nullptr) return 0;
  return __ldg(plaintext + (i >> ptrs.mx_shifts[entry]));
}

// lookahead is the number of baby terms issued before consuming the current
// term. Static ring indices allow scalar registers rather than local memory.
// output_tile=2 interleaves independent accumulators for consecutive giants.
// Uses __ldg for compact constant plaintexts (L1/L2 cached across all boots)
// while preserving 45/64-reg occupancy.
template <typename word, int num_bs_padded, int lookahead, int output_tile>
__global__ void GSFusedPipelineKernel(
    const __grid_constant__ GSInlinePointers<word> ptrs, int num_bs,
    int num_gs,
    const word *primes, const make_signed_t<word> *inv_primes,
    int coefficient_offset = 0) {
  static_assert(lookahead >= 0 && lookahead <= 2);
  static_assert(output_tile == 1 || output_tile == 2);
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int absolute_i = i + coefficient_offset;
  const int prime_index = absolute_i >> __cm_log_degree;
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const auto montgomery = basic::StreamingLoadConst(inv_primes + prime_index);
  word bx_values[num_bs_padded] = {};
  word ax_values[num_bs_padded] = {};
#pragma unroll
  for (int j = 0; j < num_bs_padded; ++j) {
    if (j < num_bs) {
      bx_values[j] = basic::StreamingLoad(ptrs.bx[j] + i);
      ax_values[j] = basic::StreamingLoad(ptrs.ax[j] + i);
    }
  }
  for (int k = 0; k < num_gs; k += output_tile) {
    word res_bx[output_tile] = {};
    word res_ax[output_tile] = {};
    word pending[output_tile][lookahead + 1] = {};
#pragma unroll
    for (int j = 0; j < lookahead; ++j) {
#pragma unroll
      for (int output = 0; output < output_tile; ++output) {
        pending[output][j] = GSLoadPipelinePlaintext(
            ptrs, j, k + output, num_bs, num_gs, absolute_i);
      }
    }
#pragma unroll
    for (int j = 0; j < num_bs_padded; ++j) {
      if (j >= num_bs) continue;
      // Issue future plaintext reads before the current multiply/add chain.
#pragma unroll
      for (int output = 0; output < output_tile; ++output) {
        pending[output][(j + lookahead) % (lookahead + 1)] =
            GSLoadPipelinePlaintext(ptrs, j + lookahead, k + output,
                                    num_bs, num_gs, absolute_i);
      }
#pragma unroll
      for (int output = 0; output < output_tile; ++output) {
        const word mx_value = pending[output][j % (lookahead + 1)];
        const word b_product = basic::MultMontgomery(
            bx_values[j], mx_value, prime, montgomery);
        const word a_product = basic::MultMontgomery(
            ax_values[j], mx_value, prime, montgomery);
        res_bx[output] = basic::Add(res_bx[output], b_product, prime);
        res_ax[output] = basic::Add(res_ax[output], a_product, prime);
      }
    }
#pragma unroll
    for (int output = 0; output < output_tile; ++output) {
      if (k + output < num_gs) {
        ptrs.dst_bx[k + output][absolute_i] = res_bx[output];
        ptrs.dst_ax[k + output][absolute_i] = res_ax[output];
      }
    }
  }
}

// Vectorized uint2 + Centered Lazy64 (ReduceMontgomeryS64Wide) giant-step
// plaintext accumulation kernel for uint32_t (num_bs <= 8).
// Cuts Montgomery reductions by 8x (1 per giant lane instead of 8), halves
// bx/ax/dst memory instructions via 64-bit uint2 loads/stores, and reuses the
// exact same compact plaintext value across both adjacent coefficients whenever
// mx_shifts >= 1 (true for all compact FFT plaintexts, shift >= 2).
template <int num_bs_padded>
__global__ void GSFusedPipelineVec2Kernel(
    const __grid_constant__ GSInlinePointers<uint32_t> ptrs, int num_bs,
    int num_gs, const uint32_t *primes, const int32_t *inv_primes,
    int coefficient_offset = 0) {
  static_assert(num_bs_padded <= 8, "GSFusedPipelineVec2Kernel requires num_bs_padded <= 8");
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  const int absolute_i = i + coefficient_offset;
  const int prime_index = absolute_i >> __cm_log_degree;
  const uint32_t prime = basic::StreamingLoadConst(primes + prime_index);
  const int32_t montgomery = basic::StreamingLoadConst(inv_primes + prime_index);
  const uint32_t half_q = prime >> 1;
  int32_t bx_c[num_bs_padded][2] = {};
  int32_t ax_c[num_bs_padded][2] = {};
#pragma unroll
  for (int j = 0; j < num_bs_padded; ++j) {
    if (j < num_bs) {
      const uint2 b2 = basic::StreamingLoad2(ptrs.bx[j] + i);
      const uint2 a2 = basic::StreamingLoad2(ptrs.ax[j] + i);
      bx_c[j][0] = basic::CenterModQ(b2.x, prime, half_q);
      bx_c[j][1] = basic::CenterModQ(b2.y, prime, half_q);
      ax_c[j][0] = basic::CenterModQ(a2.x, prime, half_q);
      ax_c[j][1] = basic::CenterModQ(a2.y, prime, half_q);
    }
  }
  for (int k = 0; k < num_gs; ++k) {
    int64_t acc_b0 = 0, acc_b1 = 0, acc_a0 = 0, acc_a1 = 0;
#pragma unroll
    for (int j = 0; j < num_bs_padded; ++j) {
      if (j >= num_bs) continue;
      const int entry = j + k * num_bs;
      const uint32_t *plaintext = ptrs.mx[entry];
      if (plaintext == nullptr) continue;
      const int shift = ptrs.mx_shifts[entry];
      int32_t mx0, mx1;
      if (shift > 0) {
        const uint32_t m = __ldg(plaintext + (absolute_i >> shift));
        mx0 = basic::CenterModQ(m, prime, half_q);
        mx1 = mx0;
      } else {
        const uint2 m2 = __ldg(reinterpret_cast<const uint2 *>(plaintext + absolute_i));
        mx0 = basic::CenterModQ(m2.x, prime, half_q);
        mx1 = basic::CenterModQ(m2.y, prime, half_q);
      }
      acc_b0 += basic::detail::__mult_wide<int32_t>(bx_c[j][0], mx0);
      acc_b1 += basic::detail::__mult_wide<int32_t>(bx_c[j][1], mx1);
      acc_a0 += basic::detail::__mult_wide<int32_t>(ax_c[j][0], mx0);
      acc_a1 += basic::detail::__mult_wide<int32_t>(ax_c[j][1], mx1);
    }
    const uint2 out_b = make_uint2(
        basic::ReduceMontgomeryS64Wide(acc_b0, prime, montgomery),
        basic::ReduceMontgomeryS64Wide(acc_b1, prime, montgomery));
    const uint2 out_a = make_uint2(
        basic::ReduceMontgomeryS64Wide(acc_a0, prime, montgomery),
        basic::ReduceMontgomeryS64Wide(acc_a1, prime, montgomery));
    *reinterpret_cast<uint2 *>(ptrs.dst_bx[k] + absolute_i) = out_b;
    *reinterpret_cast<uint2 *>(ptrs.dst_ax[k] + absolute_i) = out_a;
  }
}

// Batched GS plaintext-accumulate pack & kernel (grid.z = kBatch): shares
// compact plaintexts across kBatch ciphertexts in 1 kernel launch.
// Supports arbitrary num_gs by chunking in groups of kMaxGs = 8.
template <typename word, int kBatch, int kMaxBs, int kMaxGs = 8>
struct GSInlineBatchPointers {
  const word *bx[kBatch][kMaxBs]{};
  const word *ax[kBatch][kMaxBs]{};
  const word *mx[kMaxBs * kMaxGs]{};
  word *dst_bx[kBatch][kMaxGs]{};
  word *dst_ax[kBatch][kMaxGs]{};
  uint8_t mx_shifts[kMaxBs * kMaxGs]{};
};
static_assert(sizeof(GSInlineBatchPointers<uint32_t, 4, 8, 8>) + 5 * sizeof(void *) < 4096,
              "batched giant-step (bs<=8) inline arguments exceed 4 KiB");
static_assert(sizeof(GSInlineBatchPointers<uint32_t, 4, 16, 8>) + 5 * sizeof(void *) < 4096,
              "batched giant-step (bs<=16) inline arguments exceed 4 KiB");

template <typename word, int kBatch, int num_bs_padded, int lookahead,
          int output_tile, int kMaxGs = 8>
__global__ void GSFusedPipelineBatchKernel(
    const __grid_constant__ GSInlineBatchPointers<word, kBatch, num_bs_padded, kMaxGs> ptrs,
    int num_bs, int num_gs, const word *primes,
    const make_signed_t<word> *inv_primes) {
  const int b = blockIdx.z;
  if (b >= kBatch) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int prime_index = i >> __cm_log_degree;
  const word prime = primes[prime_index];
  const auto montgomery = inv_primes[prime_index];
  word bx_values[num_bs_padded] = {};
  word ax_values[num_bs_padded] = {};
#pragma unroll
  for (int j = 0; j < num_bs_padded; ++j) {
    if (j < num_bs) {
      bx_values[j] = basic::StreamingLoad(ptrs.bx[b][j] + i);
      ax_values[j] = basic::StreamingLoad(ptrs.ax[b][j] + i);
    }
  }
  auto load_pt = [&](int j, int k) -> word {
    if (j >= num_bs || k >= num_gs) return 0;
    const int entry = j + k * num_bs;
    const word *plaintext = ptrs.mx[entry];
    if (plaintext == nullptr) return 0;
    return basic::StreamingLoad(plaintext + (i >> ptrs.mx_shifts[entry]));
  };
  for (int k = 0; k < num_gs; k += output_tile) {
    word res_bx[output_tile] = {};
    word res_ax[output_tile] = {};
    word pending[output_tile][lookahead + 1] = {};
#pragma unroll
    for (int j = 0; j < lookahead; ++j) {
#pragma unroll
      for (int output = 0; output < output_tile; ++output)
        pending[output][j] = load_pt(j, k + output);
    }
#pragma unroll
    for (int j = 0; j < num_bs_padded; ++j) {
      if (j >= num_bs) continue;
#pragma unroll
      for (int output = 0; output < output_tile; ++output)
        pending[output][(j + lookahead) % (lookahead + 1)] =
            load_pt(j + lookahead, k + output);
#pragma unroll
      for (int output = 0; output < output_tile; ++output) {
        const word mx_value = pending[output][j % (lookahead + 1)];
        const word b_product =
            basic::MultMontgomery(bx_values[j], mx_value, prime, montgomery);
        const word a_product =
            basic::MultMontgomery(ax_values[j], mx_value, prime, montgomery);
        res_bx[output] = basic::Add(res_bx[output], b_product, prime);
        res_ax[output] = basic::Add(res_ax[output], a_product, prime);
      }
    }
#pragma unroll
    for (int output = 0; output < output_tile; ++output) {
      if (k + output < num_gs) {
        ptrs.dst_bx[b][k + output][i] = res_bx[output];
        ptrs.dst_ax[b][k + output][i] = res_ax[output];
      }
    }
  }
}

}  // namespace kernel
}  // namespace cheddar
