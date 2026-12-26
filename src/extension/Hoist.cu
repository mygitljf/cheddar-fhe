#include "common/Basic.cuh"
#include "common/CommonUtils.h"
#include "common/ConstantMemory.cuh"
#include "common/SeededKey.cuh"
#include "common/StreamContext.h"
#include "core/Execution.h"
#include "extension/Hoist.h"
#include "GSInlineKernels.cuh"
#include "extension/HoistFusedBSGS.cuh"
#include "HoistGiantTail.cuh"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {
// https://artificial-mind.net/blog/2020/10/31/constexpr-for
template <int Start, int End, int Inc = 1, class Func>
constexpr void constexpr_for(Func &&func) {
  if constexpr (Start < End) {
    func(std::integral_constant<decltype(Start), Start>());
    constexpr_for<Start + Inc, End, Inc>(std::forward<Func>(func));
  }
}

bool FusedBSGSEnabled() {
  const char *v = std::getenv("CHEDDAR_BSGS_FUSED");
  return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
}

bool CompressPlaintextsEnabled() {
  const char *v = std::getenv("CHEDDAR_COMPRESS_PTXT");
  return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
}

bool HoistModUpParallelEnabled() {
  const char *v = std::getenv("CHEDDAR_HOIST_MODUP_PARALLEL");
  return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
}

bool HoistGsParallelEnabled() {
  const char *v = std::getenv("CHEDDAR_HOIST_GS_PARALLEL");
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}
}  // namespace

namespace cheddar {
namespace kernel {

// In bit-reversed order the odd Galois multiplier permutes the
// high five bits within one warp. Both sides of the permutation are
// therefore coalesced. Keep one accumulator per CT in registers and
// reuse each key coefficient across the batch without a shared tile.
template <int kBatch, int kDigits, bool kAccum = true>
__global__ void GiantStoredBatchPermuteAddKernel(
    const uint32_t *primes, const int32_t *inv_primes, int num_q,
    const __grid_constant__ GiantSeededBatchPack<kBatch> pack) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int log_degree = cm_log_degree();
  const int limb = i >> log_degree;
  const uint32_t q = primes[limb];
  const int32_t qi = inv_primes[limb];
  const bool aux = (limb >= num_q);
  const int k = i + (aux ? pack.key_extra : 0);
  const int k_a = i + (aux ? pack.ax_extra : 0);
  const uint32_t x = i & ((1u << log_degree) - 1u);
  const uint32_t rev = basic::BitReverse(x, log_degree + 1) + 1;
  const int out = (limb << log_degree) +
      basic::BitReverse(rev * pack.galois - 1, log_degree + 1);
  uint64_t rb_acc[kBatch]{}, ra_acc[kBatch]{};
#pragma unroll
  for (int d = 0; d < kDigits; ++d) {
    const uint32_t kb = basic::StreamingLoad(pack.key_b[d] + k);
    const uint32_t ka = basic::StreamingLoad(pack.key_a[d] + k_a);
    const int d_abs = pack.digit_offset + d;
    const bool in_orig =
        (d_abs < pack.orig_beta && limb >= pack.orig_start[d_abs] &&
         limb < pack.orig_end[d_abs]);
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const uint32_t *m_ptr =
          (in_orig && pack.orig_ptr[b] != nullptr) ? pack.orig_ptr[b]
                                                    : pack.modup[b][d];
      const uint32_t m = m_ptr[i];
      rb_acc[b] += static_cast<uint64_t>(m) * kb;
      ra_acc[b] += static_cast<uint64_t>(m) * ka;
    }
  }
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    uint32_t rb = basic::ReduceMontgomeryU64(rb_acc[b], q, qi);
    uint32_t ra = basic::ReduceMontgomeryU64(ra_acc[b], q, qi);
    if (pack.ct_bx[b] != nullptr) {
      rb = basic::Add(rb, pack.ct_bx[b][i], q);
    }
    if constexpr (kAccum) {
      pack.dst_b[b][out] = basic::Add(rb, pack.dst_b[b][out], q);
      pack.dst_a[b][out] = basic::Add(ra, pack.dst_a[b][out], q);
    } else {
      pack.dst_b[b][out] = rb;
      pack.dst_a[b][out] = ra;
    }
  }
}

// Four adjacent coefficients share a limb and use the same digit slice.
template <bool accumulate>
__global__ void GiantStoredPermuteAdd4(
    uint32_t *dst_b, uint32_t *dst_a, const uint32_t *primes,
    const int32_t *inv_primes,
    const __grid_constant__ GiantStoredTailPack pack) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const int log_degree = cm_log_degree();
  const int limb = i >> log_degree;
  if (limb >= pack.num_total) return;
  const int key_i = i + (limb >= pack.num_q ? pack.key_extra : 0);
  const int ax_i = i + (limb >= pack.num_q ? pack.ax_extra : 0);
  const uint32_t q = primes[limb];
  const int32_t qi = inv_primes[limb];
  uint4 rb = {}, ra = {};
#pragma unroll
  for (int d = 0; d < 5; ++d) {
    if (d >= pack.count) break;
    const uint32_t *src = pack.modup[d];
    if (pack.use_original_slices)
      src = pack.original_slices.Select(pack.digit_offset + d, limb, src);
    const uint4 m = *reinterpret_cast<const uint4 *>(src + i);
    const uint4 kb = *reinterpret_cast<const uint4 *>(pack.key_b[d] + key_i);
    const uint4 ka = *reinterpret_cast<const uint4 *>(pack.key_a[d] + ax_i);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t mv = l == 0 ? m.x : l == 1 ? m.y : l == 2 ? m.z : m.w;
      const uint32_t kbv = l == 0 ? kb.x : l == 1 ? kb.y : l == 2 ? kb.z : kb.w;
      const uint32_t kav = l == 0 ? ka.x : l == 1 ? ka.y : l == 2 ? ka.z : ka.w;
      uint32_t *rbv = l == 0 ? &rb.x : l == 1 ? &rb.y : l == 2 ? &rb.z : &rb.w;
      uint32_t *rav = l == 0 ? &ra.x : l == 1 ? &ra.y : l == 2 ? &ra.z : &ra.w;
      *rbv = basic::Add(*rbv, basic::MultMontgomery(mv, kbv, q, qi), q);
      *rav = basic::Add(*rav, basic::MultMontgomery(mv, kav, q, qi), q);
    }
  }
  if (pack.ct_bx != nullptr) {
    const uint4 ct_bx = *reinterpret_cast<const uint4 *>(pack.ct_bx + i);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t value = l == 0 ? ct_bx.x : l == 1 ? ct_bx.y : l == 2 ? ct_bx.z : ct_bx.w;
      uint32_t *rbv = l == 0 ? &rb.x : l == 1 ? &rb.y : l == 2 ? &rb.z : &rb.w;
      *rbv = basic::Add(*rbv, value, q);
    }
  }
  const uint32_t mask = (1u << log_degree) - 1;
  const uint32_t rev0 = basic::BitReverse(i & mask, log_degree + 1) + 1;
  const uint32_t dst0 = basic::BitReverse(rev0 * pack.galois - 1,
                                          log_degree + 1);
  const size_t write_idx = (size_t(limb) << log_degree) + (dst0 & ~3u);
  uint4 out_b = PermuteScatterLanes(rb, dst0, pack.galois);
  uint4 out_a = PermuteScatterLanes(ra, dst0, pack.galois);
  if constexpr (accumulate) {
    const uint4 old_b = *reinterpret_cast<const uint4 *>(dst_b + write_idx);
    const uint4 old_a = *reinterpret_cast<const uint4 *>(dst_a + write_idx);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t old_bv = l == 0 ? old_b.x : l == 1 ? old_b.y : l == 2 ? old_b.z : old_b.w;
      const uint32_t old_av = l == 0 ? old_a.x : l == 1 ? old_a.y : l == 2 ? old_a.z : old_a.w;
      uint32_t *out_bv = l == 0 ? &out_b.x : l == 1 ? &out_b.y : l == 2 ? &out_b.z : &out_b.w;
      uint32_t *out_av = l == 0 ? &out_a.x : l == 1 ? &out_a.y : l == 2 ? &out_a.z : &out_a.w;
      *out_bv = basic::Add(*out_bv, old_bv, q);
      *out_av = basic::Add(*out_av, old_av, q);
    }
  }
  *reinterpret_cast<uint4 *>(dst_b + write_idx) = out_b;
  *reinterpret_cast<uint4 *>(dst_a + write_idx) = out_a;
}

// Fused kernel for KeyMult, MAC, and Aut in the baby step.
template <typename word, int num_accum_padded>
__global__ void BSFusedKernel(
    word **dst_bx, word **dst_ax, const word **mod_up, const word **key_bx,
    const word **key_ax, int num_accum, int num_rotations, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes, word *key_extra,
    const word *input_bx_pseudo_modup, word *galois_factors,
    ModUpOriginalSlices<word> original_slices = {}, int digit_offset = 0,
    bool use_original_slices = false) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int log_degree = cm_log_degree();
  int prime_index = (i >> log_degree);
  int x_idx = i & ((1 << log_degree) - 1);
  int mod_up_index = i;
  const word prime = primes[prime_index];
  const make_signed_t<word> montgomery = inv_primes[prime_index];
  // do not need to synchronize here
  word mod_up_a[num_accum_padded];
  for (int j = 0; j < num_accum; j++) {
    const word *digit_ptr = mod_up[j];
    if (use_original_slices)
      digit_ptr = original_slices.Select(digit_offset + j, prime_index,
                                         digit_ptr);
    mod_up_a[j] = basic::StreamingLoad(digit_ptr + mod_up_index);
  }

  word input_bx_pseudo_modup_value = 0;
  if (prime_index < num_q_primes) {
    input_bx_pseudo_modup_value =
        basic::StreamingLoad(input_bx_pseudo_modup + i);
  }
  for (int k = 0; k < num_rotations; k++) {
    word galois_factor = galois_factors[k];
    auto dst_index = basic::BitReverse(x_idx, log_degree + 1) + 1;
    dst_index = dst_index * galois_factor - 1;
    dst_index = basic::BitReverse(dst_index, log_degree + 1);

    word res_bx_value = 0;
    word res_ax_value = 0;
    for (int j = 0; j < num_accum; j++) {
      int key_index = i;
      if (prime_index >= num_q_primes) {
        key_index += key_extra[k];
      }
      word mod_up_value = mod_up_a[j];
      word key_ax_value =
          basic::StreamingLoad(key_ax[j + k * num_accum] + key_index);
      word key_bx_value =
          basic::StreamingLoad(key_bx[j + k * num_accum] + key_index);
      word mult =
          basic::MultMontgomery(mod_up_value, key_bx_value, prime, montgomery);
      res_bx_value = basic::Add(res_bx_value, mult, prime);

      mult =
          basic::MultMontgomery(mod_up_value, key_ax_value, prime, montgomery);
      res_ax_value = basic::Add(res_ax_value, mult, prime);
    }
    if (prime_index < num_q_primes) {
      res_bx_value =
          basic::Add(res_bx_value, input_bx_pseudo_modup_value, prime);
    }
    dst_bx[k][dst_index + (prime_index << log_degree)] = res_bx_value;
    dst_ax[k][dst_index + (prime_index << log_degree)] = res_ax_value;
  }
}

struct SeededBSPack {
  const uint32_t *modup[5]{};
  const uint32_t *key_b[8][5]{};
  const uint32_t *key_a[8][5]{};  // non-null for Hot-EVK / Stored rotations
  const uint32_t *bx_packed_meta[8]{};
  uint32_t *dst_bx[8]{};
  uint32_t *dst_ax[8]{};
  uint32_t seeds[8][8]{};
  int key_extra[8]{};
  uint32_t galois[8]{};
  int digit_offset = 0;
  int prime_offset = 0;
  ModUpOriginalSlices<uint32_t> original_slices{};
};
static_assert(sizeof(SeededBSPack) + 5 * sizeof(void *) < 4096,
              "seeded baby-step inline launch pack exceeds 4 KiB");

struct HotBSPack {
  const uint32_t *modup[5]{};
  const uint32_t *key_b[8][5]{};
  const uint32_t *key_a[8][5]{};
  uint32_t *dst_bx[8]{};
  uint32_t *dst_ax[8]{};
  int key_extra[8]{};
  uint32_t galois[8]{};
  int digit_offset = 0;
  ModUpOriginalSlices<uint32_t> original_slices{};
};
static_assert(sizeof(HotBSPack) + 4 * sizeof(void *) < 4096,
              "hot baby-step inline launch pack exceeds 4 KiB");

// Coalesced 256-tile baby-step kernel for Hot-EVK / Stored EVKs (INN-W2B-1A):
// stages mod_up once in SMEM across up to 8 rotations, reads resident key_b &
// key_a via __ldg (zero ChaCha12), and writes 100% coalesced 256-tiles.
template <int padded, bool use_original_slices = false>
__global__ void BSHotKernel(
    int num_accum, int num_rotations, const uint32_t *primes,
    const int32_t *inv_primes, int num_q_primes,
    const uint32_t *input_bx_pseudo_modup,
    const __grid_constant__ HotBSPack pack) {
  extern __shared__ uint32_t smem[];
  const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t i = (t >> 5) * 256 + static_cast<size_t>(lane);
  const int prime_index = static_cast<int>(i >> log_degree);
  const uint32_t q = basic::StreamingLoadConst(primes + prime_index);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + prime_index);
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~size_t(255)) & mask;

  uint32_t *s_modup = smem;
  uint32_t *s_perm = s_modup + num_accum * 4 * 256 + warp * 256;
#pragma unroll 1
  for (int j = 0; j < num_accum; ++j) {
    const uint32_t *digit = pack.modup[j];
    if constexpr (use_original_slices) {
      digit = pack.original_slices.Select(pack.digit_offset + j, prime_index,
                                          digit);
    }
    uint32_t *dst_m = s_modup + (j * 4 + warp) * 256;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      dst_m[v * 32 + lane] = __ldg(digit + i + v * 32);
    }
  }

  uint32_t pseudo[8] = {};
  if (prime_index < num_q_primes) {
#pragma unroll
    for (int v = 0; v < 8; ++v)
      pseudo[v] = __ldg(input_bx_pseudo_modup + i + v * 32);
  }

#pragma unroll 1
  for (int k = 0; k < num_rotations; ++k) {
    uint32_t rb[8] = {};
    uint32_t ra[8] = {};
    const size_t key_i = i + (prime_index >= num_q_primes ? pack.key_extra[k] : 0);
#pragma unroll 1
    for (int j = 0; j < padded; ++j) {
      if (j >= num_accum) break;
      const uint32_t *m_src = s_modup + (j * 4 + warp) * 256;
      const uint32_t *kb_ptr = pack.key_b[k][j] + key_i;
      const uint32_t *ka_ptr = pack.key_a[k][j] + key_i;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t m = m_src[v * 32 + lane];
        const uint32_t b = __ldg(kb_ptr + v * 32);
        const uint32_t a = __ldg(ka_ptr + v * 32);
        rb[v] = basic::Add(rb[v], basic::MultMontgomery(m, b, q, qi), q);
        ra[v] = basic::Add(ra[v], basic::MultMontgomery(m, a, q, qi), q);
      }
    }
    if (prime_index < num_q_primes) {
#pragma unroll
      for (int v = 0; v < 8; ++v)
        rb[v] = basic::Add(rb[v], pseudo[v], q);
    }
    const uint32_t gf = pack.galois[k];
    const uint32_t dst_tile_x =
        basic::BitReverse(
            (basic::BitReverse(src_x0, log_degree + 1) + 1u) * gf - 1u,
            log_degree + 1) &
        ~255u;
    const size_t out_base =
        (static_cast<size_t>(prime_index) << log_degree) + dst_tile_x + lane;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t x = src_x0 + static_cast<uint32_t>(v * 32 + lane);
      const uint32_t dst_local =
          basic::BitReverse((basic::BitReverse(x, log_degree + 1) + 1u) * gf - 1u,
                            log_degree + 1) &
          255u;
      s_perm[dst_local] = rb[v];
    }
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 8; ++v)
      pack.dst_bx[k][out_base + v * 32] = s_perm[v * 32 + lane];
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t x = src_x0 + static_cast<uint32_t>(v * 32 + lane);
      const uint32_t dst_local =
          basic::BitReverse((basic::BitReverse(x, log_degree + 1) + 1u) * gf - 1u,
                            log_degree + 1) &
          255u;
      s_perm[dst_local] = ra[v];
    }
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 8; ++v)
      pack.dst_ax[k][out_base + v * 32] = s_perm[v * 32 + lane];
    __syncwarp();
  }
}

template <int padded, bool use_original_slices = false, bool kPackedBx = false>
__global__ void BSSeededKernel(
    int num_accum, int num_rotations, const uint32_t *primes,
    const int32_t *inv_primes, const uint64_t *mu_primes, int num_q_primes,
    const uint32_t *input_bx_pseudo_modup,
    const __grid_constant__ SeededBSPack pack) {
  extern __shared__ uint32_t smem[];
  const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t i = (t >> 5) * 256 + static_cast<size_t>(lane);
  const int prime_index = static_cast<int>(i >> log_degree);
  const uint32_t q = basic::StreamingLoadConst(primes + prime_index);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + prime_index);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + prime_index);
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~size_t(255)) & mask;

  // Stage mod_up once across all rotations in this batch to avoid re-reading
  // mod_up up to 8x from global memory.
  uint32_t *s_modup = smem;
  uint32_t *s_perm = s_modup + num_accum * 4 * 256 + warp * 256;
#pragma unroll 1
  for (int j = 0; j < num_accum; ++j) {
    const uint32_t *digit = pack.modup[j];
    if constexpr (use_original_slices) {
      digit = pack.original_slices.Select(pack.digit_offset + j, prime_index,
                                          digit);
    }
    uint32_t *dst_m = s_modup + (j * 4 + warp) * 256;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      dst_m[v * 32 + lane] = __ldg(digit + i + v * 32);
    }
  }

  uint32_t pseudo[8] = {};
  if (prime_index < num_q_primes) {
#pragma unroll
    for (int v = 0; v < 8; ++v)
      pseudo[v] = __ldg(input_bx_pseudo_modup + i + v * 32);
  }

  const uint64_t q_shift = static_cast<uint64_t>(q) << 32;

#pragma unroll 1
  for (int k = 0; k < num_rotations; ++k) {
    uint64_t rb_acc[8] = {};
    uint64_t ra_acc[8] = {};
    const size_t key_i = i + (prime_index >= num_q_primes ? pack.key_extra[k] : 0);
    const size_t absolute = key_i + (size_t(pack.prime_offset) << log_degree);
    const uint32_t counter =
        static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u));
    const uint32_t *meta_ptr = kPackedBx ? pack.bx_packed_meta[k] : nullptr;
    const bool packed_bx = kPackedBx && (meta_ptr != nullptr);
    uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
    uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
    if constexpr (kPackedBx) {
      if (packed_bx) {
        const int evk_limb = static_cast<int>(absolute >> log_degree);
        const uint32_t meta = basic::StreamingLoadConst(meta_ptr + evk_limb);
        const uint32_t limb_off = seeded::DecodePackedOffset(meta);
        pk_bw = seeded::DecodePackedBw(meta);
        pk_mask = (pk_bw == 32u) ? 0xFFFFFFFFu : ((1u << pk_bw) - 1u);
        const uint32_t bit_pos = static_cast<uint32_t>(lane) * pk_bw;
        pk_w_idx = bit_pos >> 5;
        pk_w_next = (pk_w_idx + 1u) & 31u;
        pk_b_off = bit_pos & 31u;
        pk_tile_word_off = limb_off + (src_x0 >> 5) * pk_bw;
      }
    }
#pragma unroll 1
    for (int j = 0; j < padded; ++j) {
      if (j >= num_accum) break;
      if constexpr (padded > 4) {
        if (j == 4) {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            if (rb_acc[v] >= q_shift) rb_acc[v] -= q_shift;
            if (ra_acc[v] >= q_shift) ra_acc[v] -= q_shift;
          }
        }
      }
      uint32_t random[8];
      const uint32_t *ka_base = pack.key_a[k][j];
      if (ka_base != nullptr) {
        const uint32_t *ka_ptr = ka_base + key_i;
#pragma unroll
        for (int v = 0; v < 8; ++v) random[v] = __ldg(ka_ptr + v * 32);
      } else {
        seeded::Random8WithMuFast(random, pack.seeds[k], counter,
                                  static_cast<uint32_t>(pack.digit_offset + j), q,
                                  mu);
      }
      const uint32_t *m_src = s_modup + (j * 4 + warp) * 256;
      const uint32_t *kb_base = pack.key_b[k][j];
      const uint32_t *pk_slice = kb_base + pk_tile_word_off;
      const uint32_t *kb_ptr = kb_base + key_i;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t m = m_src[v * 32 + lane];
        uint32_t b;
        if constexpr (kPackedBx) {
          b = packed_bx
                  ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                              pk_w_idx, pk_w_next, pk_b_off, lane)
                  : __ldg(kb_ptr + v * 32);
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
    if (prime_index < num_q_primes) {
#pragma unroll
      for (int v = 0; v < 8; ++v)
        rb[v] = basic::Add(rb[v], pseudo[v], q);
    }
    const uint32_t gf = pack.galois[k];
    const uint32_t dst_tile_x =
        basic::BitReverse(
            (basic::BitReverse(src_x0, log_degree + 1) + 1u) * gf - 1u,
            log_degree + 1) &
        ~255u;
    const size_t out_base =
        (static_cast<size_t>(prime_index) << log_degree) + dst_tile_x + lane;
    uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t x = src_x0 + static_cast<uint32_t>(v * 32 + lane);
      const uint32_t dst_local =
          basic::BitReverse((basic::BitReverse(x, log_degree + 1) + 1u) * gf - 1u,
                            log_degree + 1) &
          255u;
      if (v < 4) dl_pack0 |= (dst_local << (v * 8));
      else dl_pack1 |= (dst_local << ((v - 4) * 8));
      s_perm[dst_local] = rb[v];
    }
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 8; ++v)
      pack.dst_bx[k][out_base + v * 32] = s_perm[v * 32 + lane];
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t dst_local =
          (v < 4) ? ((dl_pack0 >> (v * 8)) & 255u)
                  : ((dl_pack1 >> ((v - 4) * 8)) & 255u);
      s_perm[dst_local] = ra[v];
    }
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 8; ++v)
      pack.dst_ax[k][out_base + v * 32] = s_perm[v * 32 + lane];
    __syncwarp();
  }
}

// Multi-CT batched baby-step pack & kernel (INN-W2B-1B):
// Loads each baby EVK bx (and runs ChaCha12 or loads resident key_a) ONCE
// across kBatch ciphertexts using Zero-Sync Bijective SMEM Scatter-Accumulate.
template <int kBatch>
struct SeededBSBatchPack {
  const uint32_t *modup[kBatch][5]{};
  const uint32_t *key_b[8][5]{};
  const uint32_t *key_a[8][5]{};
  const uint32_t *bx_packed_meta[8]{};
  const uint32_t *pseudo_b[kBatch]{};
  uint32_t *dst_bx[kBatch][8]{};
  uint32_t *dst_ax[kBatch][8]{};
  uint32_t seeds[8][8]{};
  int key_extra[8]{};
  uint32_t galois[8]{};
  int digit_offset = 0;
  int prime_offset = 0;
  ModUpOriginalSlices<uint32_t> original_slices[kBatch]{};
};
static_assert(sizeof(SeededBSBatchPack<4>) + 5 * sizeof(void *) < 4096,
              "batched baby-step inline launch pack exceeds 4 KiB");

template <int kBatch, int padded, bool use_original_slices = false,
          int kWarps = (kBatch == 4 ? 2 : 4)>
__global__ void BSSeededBatchKernel(
    int num_accum, int num_rotations, const uint32_t *primes,
    const int32_t *inv_primes, const uint64_t *mu_primes, int num_q_primes,
    const __grid_constant__ SeededBSBatchPack<kBatch> pack) {
  extern __shared__ uint32_t smem[];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const size_t t = static_cast<size_t>(blockIdx.x) * (kWarps * 32) + threadIdx.x;
  const size_t i = (t >> 5) * 256 + static_cast<size_t>(lane);
  const int prime_index = static_cast<int>(i >> log_degree);
  const uint32_t q = basic::StreamingLoadConst(primes + prime_index);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + prime_index);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + prime_index);
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~size_t(255)) & mask;
  const bool in_q = (prime_index < num_q_primes);

  uint32_t *w_sum = smem + warp * (kBatch * 512);

#pragma unroll 1
  for (int k = 0; k < num_rotations; ++k) {
    const uint32_t gf = pack.galois[k];
    uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint32_t x0 = src_x0 + static_cast<uint32_t>(v * 32 + lane);
      const uint32_t x1 = src_x0 + static_cast<uint32_t>((v + 4) * 32 + lane);
      const uint32_t d0 =
          basic::BitReverse((basic::BitReverse(x0, log_degree + 1) + 1u) * gf - 1u,
                            log_degree + 1) &
          255u;
      const uint32_t d1 =
          basic::BitReverse((basic::BitReverse(x1, log_degree + 1) + 1u) * gf - 1u,
                            log_degree + 1) &
          255u;
      dl_pack0 |= (d0 << (v * 8));
      dl_pack1 |= (d1 << (v * 8));
    }

    const size_t key_i = i + (!in_q ? pack.key_extra[k] : 0);
    const size_t absolute = key_i + (size_t(pack.prime_offset) << log_degree);
    const uint32_t counter =
        static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u));
    const uint32_t *meta_ptr = pack.bx_packed_meta[k];
    const bool packed_bx = (meta_ptr != nullptr);
    uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
    uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
    if (packed_bx) {
      const int evk_limb = static_cast<int>(absolute >> log_degree);
      const uint32_t meta = basic::StreamingLoadConst(meta_ptr + evk_limb);
      const uint32_t limb_off = seeded::DecodePackedOffset(meta);
      pk_bw = seeded::DecodePackedBw(meta);
      pk_mask = (pk_bw == 32u) ? 0xFFFFFFFFu : ((1u << pk_bw) - 1u);
      const uint32_t bit_pos = static_cast<uint32_t>(lane) * pk_bw;
      pk_w_idx = bit_pos >> 5;
      pk_w_next = (pk_w_idx + 1u) & 31u;
      pk_b_off = bit_pos & 31u;
      pk_tile_word_off = limb_off + (src_x0 >> 5) * pk_bw;
    }

#pragma unroll 1
    for (int j = 0; j < padded; ++j) {
      if (j >= num_accum) break;
      uint32_t ka[8];
      const uint32_t *ka_base = pack.key_a[k][j];
      if (ka_base != nullptr) {
        const uint32_t *ka_ptr = ka_base + key_i;
#pragma unroll
        for (int v = 0; v < 8; ++v) ka[v] = __ldg(ka_ptr + v * 32);
      } else {
        seeded::Random8WithMuFast(ka, pack.seeds[k], counter,
                                  static_cast<uint32_t>(pack.digit_offset + j), q,
                                  mu);
      }
      uint32_t kb[8];
      const uint32_t *kb_base = pack.key_b[k][j];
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
        if constexpr (use_original_slices) {
          digit = pack.original_slices[b].Select(pack.digit_offset + j,
                                                 prime_index, digit);
        }
        const bool add_pseudo = (j == 0 && in_q);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint32_t dl0 = (dl_pack0 >> (v * 8)) & 255u;
          const uint32_t m0 = __ldg(digit + i + v * 32);
          uint32_t tb0 = basic::MultMontgomery(m0, kb[v], q, qi);
          if (add_pseudo) tb0 = basic::Add(tb0, __ldg(pack.pseudo_b[b] + i + v * 32), q);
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
          if (add_pseudo) tb1 = basic::Add(tb1, __ldg(pack.pseudo_b[b] + i + (v + 4) * 32), q);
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
            (basic::BitReverse(src_x0, log_degree + 1) + 1u) * gf - 1u,
            log_degree + 1) &
        ~255u;
    const size_t out_base =
        (static_cast<size_t>(prime_index) << log_degree) + dst_tile_x + lane;
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const uint32_t *sb_tile = w_sum + b * 512;
      const uint32_t *sa_tile = sb_tile + 256;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        pack.dst_bx[b][k][out_base + v * 32] = sb_tile[v * 32 + lane];
        pack.dst_ax[b][k][out_base + v * 32] = sa_tile[v * 32 + lane];
      }
    }
    __syncwarp();
  }
}

template <typename word, int padded>
__global__ void BSSeededLegacyKernel(
    word **dst_bx, word **dst_ax, const word **mod_up,
    const word **key_bx, const uint32_t *seeds, int seed_stride, int num_accum,
    int num_rotations, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes, int prime_offset,
    const word *key_extra, const word *input_bx, const word *galois) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int log_degree = cm_log_degree();
  int p = i >> log_degree;
  word q = primes[p];
  auto qi = inv_primes[p];
  for (int k = 0; k < num_rotations; ++k) {
    word rb = 0, ra = 0;
    int key_i = i + (p >= num_q_primes ? key_extra[k] : 0);
    for (int j = 0; j < num_accum; ++j) {
      word m = basic::StreamingLoad(mod_up[j] + i);
      word b = basic::StreamingLoad(key_bx[k * num_accum + j] + key_i);
      uint32_t ax = seeded::SampleAt(seeds + k * seed_stride,
          key_i + prime_offset * (1 << log_degree), j, q);
      rb = basic::Add(rb, basic::MultMontgomery(m, b, q, qi), q);
      ra = basic::Add(ra, basic::MultMontgomery(m, static_cast<word>(ax), q, qi), q);
    }
    if (p < num_q_primes) rb = basic::Add(rb, basic::StreamingLoad(input_bx + i), q);
    int x = i & ((1 << log_degree) - 1);
    int d = basic::BitReverse(x, log_degree + 1) + 1;
    d = d * galois[k] - 1;
    d = basic::BitReverse(d, log_degree + 1);
    dst_bx[k][d + (p << log_degree)] = rb;
    dst_ax[k][d + (p << log_degree)] = ra;
  }
}

// Fused kernel for plaintext multiplication and accumulation in the giant step.
template <typename word, int num_bs_padded>
__global__ void GSFusedKernel(word **dst_bx, word **dst_ax, const word **bx,
                              const word **ax, const word **mx, int num_bs,
                              int num_gs, const word *primes,
                              const make_signed_t<word> *inv_primes,
                              int log_stride = 0) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int log_degree = cm_log_degree();
  int prime_index = (i >> log_degree);
  int bxax_index = i;
  int cx_index = i;

  const word prime = primes[prime_index];
  const make_signed_t<word> montgomery = inv_primes[prime_index];

  word bx_[num_bs_padded];
  word ax_[num_bs_padded];
  for (int i = 0; i < num_bs; i++) {
    bx_[i] = basic::StreamingLoad(bx[i] + bxax_index);
    ax_[i] = basic::StreamingLoad(ax[i] + bxax_index);
  }

  for (int k = 0; k < num_gs; k++) {
    word res_bx = 0;
    word res_ax = 0;
    for (int j = 0; j < num_bs; j++) {
      if (mx[j + k * num_bs] == nullptr) continue;
      word mx_value = LoadHoistPlaintext<word>(
          mx[j + k * num_bs], static_cast<size_t>(cx_index), log_stride);
      word bx_value = bx_[j];
      word ax_value = ax_[j];
      word mult = basic::MultMontgomery(bx_value, mx_value, prime, montgomery);
      res_bx = basic::Add(res_bx, mult, prime);
      mult = basic::MultMontgomery(ax_value, mx_value, prime, montgomery);
      res_ax = basic::Add(res_ax, mult, prime);
    }
    dst_bx[k][i] = res_bx;
    dst_ax[k][i] = res_ax;
  }
}
}  // namespace kernel

template <typename word>
void HoistHandler<word>::ExtractBSIndices(const PlainHoistMap &hoist_map) {
  bs_indices_.clear();
  gs_indices_.clear();
  for (const auto &[gs_idx, bs_map] : hoist_map) {
    gs_indices_.push_back(gs_idx);
    for (const auto &[bs_idx, _] : bs_map) {
      bs_indices_.insert(bs_idx);
    }
  }
  std::sort(gs_indices_.begin(), gs_indices_.end());
}

template <typename word>
void HoistHandler<word>::CompilePlaintexts(ConstContextPtr<word> context,
                                           const PlainHoistMap &hoist_map) {
  hoist_pt_map_.clear();
  for (const auto &[gs_idx, bs_map] : hoist_map) {
    hoist_pt_map_.try_emplace(gs_idx, std::map<int, Pt>{});
    for (const auto &[bs_idx, message] : bs_map) {
      hoist_pt_map_.at(gs_idx).try_emplace(bs_idx, NPInfo(0, 0, 0));
      int num_p_primes = context->param_.alpha_;

      context->encoder_.Encode(hoist_pt_map_.at(gs_idx).at(bs_idx), pt_level_,
                               pt_scale_, message, num_p_primes);
    }
  }
  compact_degree_ = context->param_.degree_;
}

template <typename word>
void HoistHandler<word>::CompressPlaintexts(int log_degree) {
  const uint32_t initial_log = static_cast<uint32_t>(log_degree);
  DeviceVector<uint32_t> common(1);
  const cudaStream_t stream = ActiveStream();
  AssertTrue(cudaMemcpyAsync(common.data(), &initial_log, sizeof(initial_log),
                             cudaMemcpyHostToDevice, stream) == cudaSuccess,
             "Hoist: failed to initialize compression validation");
  for (const auto &[g, plaintexts] : hoist_pt_map_) {
    for (const auto &[b, pt] : plaintexts) {
      const int size = static_cast<int>(pt.mx_.size());
      if (size <= 0) continue;
      kernel::FindPlaintextCompressionLog<word>
          <<<DivCeil(size, 256), 256, 0, stream>>>(
              pt.mx_.data(), size, log_degree, common.data());
    }
  }
  uint32_t actual = 0;
  AssertTrue(cudaMemcpyAsync(&actual, common.data(), sizeof(actual),
                             cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                 cudaStreamSynchronize(stream) == cudaSuccess,
             "Hoist: plaintext compression validation failed");
  if (actual == 0) return;
  for (auto &[g, plaintexts] : hoist_pt_map_) {
    for (auto &[b, pt] : plaintexts) {
      const int size = static_cast<int>(pt.mx_.size() >> actual);
      Dv compact(size);
      kernel::PackPlaintext<word><<<DivCeil(size, 256), 256, 0, stream>>>(
          compact.data(), pt.mx_.data(), size, static_cast<int>(actual));
      pt.mx_ = std::move(compact);
    }
  }
  plaintext_log_stride_ = static_cast<int>(actual);
}

template <typename word>
bool HoistHandler<word>::CanFuseBSGS(const Parameter<word> &param,
                                     const NPInfo &input_np) const {
  if (!FusedBSGSEnabled() || !kFuseBSKeyMult || !kFuseGSPAccum ||
      !kOptimizeAutomorphism) {
    return false;
  }
  const int num_bs = static_cast<int>(bs_indices_.size());
  const int num_gs = static_cast<int>(gs_indices_.size());
  if (num_bs <= 1 || num_gs <= 0 || num_gs > kernel::kFusedMaxGS ||
      num_bs > kernel::kBSGSMaxBS ||
      num_bs * num_gs > kernel::kBSGSMaxPlaintexts) {
    return false;
  }
  const int prime_offset = param.GetMaxNumTer() - input_np.num_ter_;
  const int beta = DivCeil(input_np.GetNumQ() + prime_offset, param.alpha_);
  const int num_digits = beta - prime_offset / param.alpha_;
  return num_digits > 0 && num_digits <= kernel::kFusedMaxKM;
}

template <typename word>
void HoistHandler<word>::BuildCompactPlaintexts() {
  compact_plaintexts_.clear();
  if constexpr (!std::is_same_v<word, uint32_t>) {
    return;
  }
  const char *enabled = std::getenv("CHEDDAR_COMPACT_PTXT");
  if (enabled && std::atoi(enabled) == 0) return;
  if (compact_degree_ < 4) return;
  const char *drop = std::getenv("CHEDDAR_COMPACT_PTXT_DROP_DENSE");
  compact_drop_dense_ = !(drop && std::atoi(drop) == 0);
  // Only drop dense plaintexts for handlers guaranteed to execute through the
  // inline compact GSFusedPAccum path; non-fused single-step sparse FFT phases
  // (bs=={0} or gs=={0}) and >16-step handlers read pt.mx_ directly.
  const bool uses_inline_compact =
      kOptimizeAutomorphism && kFuseGSPAccum &&
      !(bs_indices_.size() == 1 && *bs_indices_.begin() == 0) &&
      !(gs_indices_.size() == 1 && gs_indices_.at(0) == 0) &&
      bs_indices_.size() <= 16 && gs_indices_.size() <= 16 &&
      bs_indices_.size() <= (1u << max_log_bs_);
  if (!uses_inline_compact) return;
  for (auto &[gs, by_bs] : hoist_pt_map_) {
    for (auto &[bs, pt] : by_bs) {
      HostVector<word> host;
      CopyDeviceToHost(host, pt.mx_);
      AssertTrue(cudaDeviceSynchronize() == cudaSuccess,
                 "compact plaintext read failed");
      const size_t degree = static_cast<size_t>(compact_degree_);
      if (host.size() < degree || host.size() % degree != 0) continue;
      int shift = Log2Ceil(static_cast<int>(degree));
      for (size_t base = 0; base < host.size(); base += degree) {
        for (size_t i = 1; i < degree; ++i) {
          if (host[base + i] != host[base + i - 1]) {
            shift = Min(shift, __builtin_ctzll(static_cast<unsigned long long>(i)));
          }
        }
      }
      if (shift < 2) continue;
      const size_t packed_degree = degree >> shift;
      HostVector<word> packed(host.size() >> shift);
      for (size_t base = 0; base < host.size(); base += degree) {
        const size_t packed_base = (base >> shift);
        for (size_t i = 0; i < packed_degree; ++i)
          packed[packed_base + i] = host[base + (i << shift)];
      }
      CompactPlaintext compact;
      compact.shift = shift;
      CopyHostToDevice(compact.values, packed);
      compact_plaintexts_.emplace(std::make_pair(gs, bs), std::move(compact));
      if (compact_drop_dense_) pt.mx_ = DeviceVector<word>();
    }
  }
}

template <typename word>
HoistHandler<word>::HoistHandler(ConstContextPtr<word> context,
                                 const PlainHoistMap &hoist_map, int pt_level,
                                 double pt_scale, bool suppress_bs_swap)
    : HoistHandler(context, hoist_map, pt_level, pt_scale, suppress_bs_swap,
                   false) {}

template <typename word>
HoistHandler<word>::HoistHandler(ConstContextPtr<word> context,
                                 const PlainHoistMap &hoist_map, int pt_level,
                                 double pt_scale, bool suppress_bs_swap,
                                 bool compress_plaintexts)
    : pt_level_(pt_level), pt_scale_(pt_scale) {
  AssertTrue(hoist_map.size() > 0, "Hoist: hoist_map should not be empty");
  ExtractBSIndices(hoist_map);
  const bool can_fuse =
      CanFuseBSGS(context->param_, context->param_.LevelToNP(pt_level_));
  if (kOptimizeAutomorphism && !suppress_bs_swap && gs_indices_.size() == 1 &&
      gs_indices_.front() == 0 && !can_fuse) {
    // when gs = 1 and unfused, swap bs and gs.
    PlainHoistMap optimized;

    for (const auto &[bs_idx, msg] : hoist_map.begin()->second) {
      int msg_size = msg.size();
      optimized.try_emplace(bs_idx, std::map<int, Message>{});

      optimized[bs_idx].try_emplace(0, msg_size);
      for (int i = 0; i < msg_size; i++) {
        optimized[bs_idx][0][(i + bs_idx) % msg_size] = msg.at(i);
      }
    }
    ExtractBSIndices(optimized);
    CompilePlaintexts(context, optimized);
  } else {
    CompilePlaintexts(context, hoist_map);
  }
  if (compress_plaintexts && CompressPlaintextsEnabled()) {
    CompressPlaintexts(context->param_.log_degree_);
  } else if (!can_fuse) {
    BuildCompactPlaintexts();
  }
  if (!cm_populated_) {
    PopulateConstantMemory(context->param_);
    cm_populated_ = true;
  }
}

template <typename word>
std::pair<int, int> HoistHandler<word>::CheckStrideMinKS() const {
  int non_zero_bs = 0;
  int bs_gcd = 0;
  int max_bs = 0;
  for (const auto &bs_idx : bs_indices_) {
    if (bs_idx == 0) continue;
    bs_gcd = GCD(bs_gcd, bs_idx);  // it's okay to put 0 in GCD
    non_zero_bs += 1;
    max_bs = Max(max_bs, bs_idx);
  }
  AssertTrue(non_zero_bs * bs_gcd == max_bs,
             "MinKS does not apply to the given hoist map baby-step sequence");

  int non_zero_gs = 0;
  int gs_gcd = 0;
  int max_gs = 0;
  for (const auto &gs_idx : gs_indices_) {
    if (gs_idx == 0) continue;
    gs_gcd = GCD(gs_gcd, gs_idx);  // it's okay to put 0 in GCD
    non_zero_gs += 1;
    max_gs = Max(max_gs, gs_idx);
  }
  AssertTrue(non_zero_gs * gs_gcd == max_gs,
             "MinKS does not apply to the given hoist map giant-step sequence");
  return {bs_gcd, gs_gcd};
}

template <typename word>
void HoistHandler<word>::BSFusedKeyMult(
    ConstContextPtr<word> context, std::map<int, Ct> &res,
    std::vector<Dv> &a_modup, const Ct &a_orig, const EvkMap<word> &keys,
    std::vector<int> &rotations, const Dv &input_bx_pseudo_modup,
    const ModUpOriginalSlices<word> *original_slices) const {
  NPInfo a_orig_np = a_orig.GetNP();
  int level = context->param_.NPToLevel(a_orig_np);
  int num_main = a_orig_np.num_main_;
  int num_ter = a_orig_np.num_ter_;
  int num_aux = keys.GetRotationKey(rotations[0]).GetNP().num_aux_;
  int num_q = num_main + num_ter;
  int prime_offset = context->param_.GetMaxNumTer() - num_ter;

  for (auto &[_, accum] : res) {
    AssertTrue(&accum != &a_orig,
               "In-place operation is not supported for MultKeyNoModDown");
  }

  int padded_num_q = num_q + prime_offset;
  int beta = DivCeil(padded_num_q, num_aux);

  NPInfo np(num_main, num_ter, num_aux);

  for (auto &[_, accum] : res) {
    accum.RemoveRx();
    accum.ModifyNP(np);
    accum.SetScale(a_orig.GetScale());
    accum.SetNumSlots(a_orig.GetNumSlots());
  }

  int num_accum = 0;
  for (int i = 0; i < beta; i++) {
    int prime_index_end = Min((i + 1) * num_aux, padded_num_q);
    if (prime_index_end <= prime_offset) continue;
    num_accum++;
  }
  int num_accum_offset = beta - num_accum;
  int num_q_primes = a_orig.GetNP().GetNumQ();
  int num_rotations = rotations.size();

  // We can further optimize this part. We can call copy only once if we pack
  // the pointers for all accumulators together.
  // We can also consider passing the pointers as kernel arguments.

  // ready ptrs to copy to device.
  HostVector<const word *> modup_ptrs(num_accum, nullptr);
  HostVector<const word *> key_a_ptrs(num_accum * num_rotations, nullptr);
  HostVector<const word *> key_b_ptrs(num_accum * num_rotations, nullptr);
  HostVector<word *> dst_b_ptrs(num_rotations, nullptr);
  HostVector<word *> dst_a_ptrs(num_rotations, nullptr);
  HostVector<word> key_extra(num_rotations, 0);
  HostVector<word> galois_factors_h(num_rotations, 0);
  HostVector<uint32_t> seeded_seeds(num_accum * num_rotations * 8, 0);
  HostVector<uint32_t> seeded_flags(num_accum * num_rotations, 0);
  HostVector<uint32_t> seeded_digits(num_accum * num_rotations, 0);
  bool all_seeded = std::is_same_v<word, uint32_t>;
  bool any_seeded = false;
  kernel::SeededBSPack seeded_pack{};
  seeded_pack.prime_offset = prime_offset;
  seeded_pack.digit_offset = num_accum_offset;
  if constexpr (std::is_same_v<word, uint32_t>) {
    if (original_slices != nullptr) seeded_pack.original_slices = *original_slices;
  }

  for (int i = 0; i < num_rotations; i++) {
    const Evk &rotation_key = keys.GetRotationKey(rotations[i]);
    context->MaybePromoteHotEvk(rotation_key, /*priority=*/true);
    const bool has_ax = rotation_key.HasResidentAx();
    // keys
    for (int j = 0; j < num_accum; j++) {
      if constexpr (std::is_same_v<word, uint32_t>) {
        key_b_ptrs[i * num_accum + j] =
            (!has_ax && rotation_key.IsBxPacked())
                ? rotation_key.bx_packed_[j + num_accum_offset].data()
                : (rotation_key.bx_[j + num_accum_offset].data() +
                   prime_offset * context->param_.degree_);
      } else {
        key_b_ptrs[i * num_accum + j] =
            rotation_key.bx_[j + num_accum_offset].data() +
            prime_offset * context->param_.degree_;
      }
      if (!has_ax && rotation_key.IsSeeded()) {
        any_seeded = true;
        const int slot = i * num_accum + j;
        seeded_flags[slot] = 1;
        seeded_digits[slot] = static_cast<uint32_t>(j + num_accum_offset);
        for (int w = 0; w < 8; ++w)
          seeded_seeds[slot * 8 + w] = rotation_key.Seed()[w];
        key_a_ptrs[slot] = nullptr;
      } else {
        all_seeded = false;
        key_a_ptrs[i * num_accum + j] =
            rotation_key.ResidentAx()[j + num_accum_offset].data() +
            prime_offset * context->param_.degree_;
      }
    }
    const Evk &key = rotation_key;
    if (key.IsSeeded()) {
      key_extra[i] =
          (key.GetNP().GetNumQ() - prime_offset - num_q_primes) *
          context->param_.degree_;
    } else {
      DvConstView<word> key_view = key.AxConstView(0, prime_offset);
      key_extra[i] = key_view.QSize() - num_q_primes * context->param_.degree_;
    }

    // dst
    dst_b_ptrs[i] = res.at(rotations[i]).bx_.data();
    dst_a_ptrs[i] = res.at(rotations[i]).ax_.data();

    // galois factor
    int permute_amount = rotations[i];
    if (permute_amount == -1) {
      AssertTrue(false, "Conjugate case should not be handled.");
    }
    AssertTrue(
        permute_amount >= 0 && permute_amount < context->param_.degree_ / 2,
        "Permute: Invalid permute amount");
    galois_factors_h[i] = context->param_.GetGaloisFactor(
        context->param_.degree_ / 2 - permute_amount);
  }
  for (int i = 0; i < num_accum; i++) {
    modup_ptrs[i] = a_modup[i + num_accum_offset].data();
  }
  int num_primes = np.GetNumTotal();

  // Coalesced 256-tile Hot/Stored baby-step fast path (INN-W2B-1A):
  // stages mod_up once in SMEM across up to 8 rotations, eliminates all H2D
  // pointer-table copies, writes 100% coalesced 256-tiles, zero ChaCha12.
  if constexpr (std::is_same_v<word, uint32_t>) {
    if (!any_seeded && num_accum <= 5 && context->param_.degree_ % 1024 == 0) {
      const uint32_t *primes = context->param_.GetPrimesPtr(np);
      const int32_t *inv_primes = context->param_.GetInvPrimesPtr(np);
      const cudaStream_t stream = ActiveStream();
      const int coalesced_blocks = num_primes * context->param_.degree_ / (128 * 8);
      const size_t smem_bytes =
          static_cast<size_t>(num_accum + 1) * 4u * 256u * sizeof(uint32_t);
      kernel::HotBSPack base_pack{};
      base_pack.digit_offset = num_accum_offset;
      if (original_slices != nullptr) base_pack.original_slices = *original_slices;
      for (int j = 0; j < num_accum; ++j) base_pack.modup[j] = modup_ptrs[j];
      for (int rotation_offset = 0; rotation_offset < num_rotations;
           rotation_offset += 8) {
        const int batch_rotations = std::min(8, num_rotations - rotation_offset);
        kernel::HotBSPack batch_pack = base_pack;
        for (int k = 0; k < batch_rotations; ++k) {
          batch_pack.key_extra[k] = key_extra[rotation_offset + k];
          batch_pack.galois[k] = galois_factors_h[rotation_offset + k];
          batch_pack.dst_bx[k] = dst_b_ptrs[rotation_offset + k];
          batch_pack.dst_ax[k] = dst_a_ptrs[rotation_offset + k];
          for (int j = 0; j < num_accum; ++j) {
            batch_pack.key_b[k][j] =
                key_b_ptrs[(rotation_offset + k) * num_accum + j];
            batch_pack.key_a[k][j] =
                key_a_ptrs[(rotation_offset + k) * num_accum + j];
          }
        }
        if (num_accum == 1 && original_slices != nullptr)
          kernel::BSHotKernel<1, true><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
        else if (num_accum == 1)
          kernel::BSHotKernel<1, false><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
        else if (num_accum <= 2 && original_slices != nullptr)
          kernel::BSHotKernel<2, true><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
        else if (num_accum <= 2)
          kernel::BSHotKernel<2, false><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
        else if (num_accum <= 4 && original_slices != nullptr)
          kernel::BSHotKernel<4, true><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
        else if (num_accum <= 4)
          kernel::BSHotKernel<4, false><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
        else if (original_slices != nullptr)
          kernel::BSHotKernel<5, true><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
        else
          kernel::BSHotKernel<5, false><<<coalesced_blocks, 128, smem_bytes, stream>>>(
              num_accum, batch_rotations, primes, inv_primes, num_q_primes,
              input_bx_pseudo_modup.data(), batch_pack);
      }
      return;
    }
  }

  if (!any_seeded && num_rotations <= 16 && num_accum <= 5) {
    kernel::BSInlinePointers<word> ptrs{};
    for (int i = 0; i < num_accum; ++i) ptrs.modup[i] = modup_ptrs[i];
    for (int i = 0; i < num_rotations; ++i) {
      ptrs.dst_bx[i] = dst_b_ptrs[i];
      ptrs.dst_ax[i] = dst_a_ptrs[i];
      ptrs.key_extra[i] = key_extra[i];
      ptrs.galois[i] = galois_factors_h[i];
      for (int j = 0; j < num_accum; ++j) {
        ptrs.key_b[i][j] = key_b_ptrs[i * num_accum + j];
        ptrs.key_a[i][j] = key_a_ptrs[i * num_accum + j];
      }
    }
    if (original_slices != nullptr) {
      ptrs.original_slices = *original_slices;
      ptrs.digit_offset = num_accum_offset;
      ptrs.use_original_slices = true;
    }
    const word *primes = context->param_.GetPrimesPtr(np);
    const make_signed_t<word> *inv_primes = context->param_.GetInvPrimesPtr(np);
    const dim3 block_dim(kernel_block_dim_);
    const int total = num_primes * context->param_.degree_;
    const cudaStream_t stream = ActiveStream();
    if constexpr (std::is_same_v<word, uint32_t>) {
      if (context->param_.degree_ % 4 == 0) {
        const dim3 vector_grid(total / (4 * block_dim.x));
        if (num_accum <= 1)
          kernel::BSFusedInlineKernel4<1><<<vector_grid, block_dim, 0, stream>>>(
              ptrs, num_accum, num_rotations, primes, inv_primes,
              num_q_primes, input_bx_pseudo_modup.data());
        else if (num_accum <= 2)
          kernel::BSFusedInlineKernel4<2><<<vector_grid, block_dim, 0, stream>>>(
              ptrs, num_accum, num_rotations, primes, inv_primes,
              num_q_primes, input_bx_pseudo_modup.data());
        else if (num_accum <= 4)
          kernel::BSFusedInlineKernel4<4><<<vector_grid, block_dim, 0, stream>>>(
              ptrs, num_accum, num_rotations, primes, inv_primes,
              num_q_primes, input_bx_pseudo_modup.data());
        else
          kernel::BSFusedInlineKernel4<5><<<vector_grid, block_dim, 0, stream>>>(
              ptrs, num_accum, num_rotations, primes, inv_primes,
              num_q_primes, input_bx_pseudo_modup.data());
        return;
      }
    }
    const dim3 grid_dim((num_primes * context->param_.degree_ + block_dim.x - 1) /
                        block_dim.x);
    if (num_accum <= 1)
      kernel::BSFusedInlineKernel<word, 1><<<grid_dim, block_dim, 0, stream>>>(
          ptrs, num_accum, num_rotations, primes, inv_primes, num_q_primes,
          input_bx_pseudo_modup.data());
    else if (num_accum <= 2)
      kernel::BSFusedInlineKernel<word, 2><<<grid_dim, block_dim, 0, stream>>>(
          ptrs, num_accum, num_rotations, primes, inv_primes, num_q_primes,
          input_bx_pseudo_modup.data());
    else if (num_accum <= 4)
      kernel::BSFusedInlineKernel<word, 4><<<grid_dim, block_dim, 0, stream>>>(
          ptrs, num_accum, num_rotations, primes, inv_primes, num_q_primes,
          input_bx_pseudo_modup.data());
    else
      kernel::BSFusedInlineKernel<word, 5><<<grid_dim, block_dim, 0, stream>>>(
          ptrs, num_accum, num_rotations, primes, inv_primes, num_q_primes,
          input_bx_pseudo_modup.data());
    return;
  }

  // Inline Seeded (and mixed hot+cold) fast path: eliminates all 10 pageable H2D
  // pointer-table copies per CtS/StC phase and enables CUDA Graph capture.
  if constexpr (std::is_same_v<word, uint32_t>) {
    if ((all_seeded || any_seeded) && num_accum <= 5 &&
        context->param_.degree_ % 1024 == 0) {
      const uint32_t *primes = context->param_.GetPrimesPtr(np);
      const int32_t *inv_primes = context->param_.GetInvPrimesPtr(np);
      const uint64_t *mu_primes = context->param_.GetMuPrimesPtr(np);
      const cudaStream_t stream = ActiveStream();
      const int coalesced_blocks = num_primes * context->param_.degree_ / (128 * 8);
      const size_t smem_bytes =
          static_cast<size_t>(num_accum + 1) * 4u * 256u * sizeof(uint32_t);
      for (int j = 0; j < num_accum; ++j) seeded_pack.modup[j] = modup_ptrs[j];
      for (int rotation_offset = 0; rotation_offset < num_rotations;
           rotation_offset += 8) {
        const int batch_rotations = std::min(8, num_rotations - rotation_offset);
        kernel::SeededBSPack batch_pack = seeded_pack;
        bool any_packed_bx = false;
        for (int k = 0; k < batch_rotations; ++k) {
          const Evk &rkey = keys.GetRotationKey(rotations[rotation_offset + k]);
          const bool rhas_ax = rkey.HasResidentAx();
          batch_pack.key_extra[k] = key_extra[rotation_offset + k];
          batch_pack.galois[k] = galois_factors_h[rotation_offset + k];
          batch_pack.dst_bx[k] = dst_b_ptrs[rotation_offset + k];
          batch_pack.dst_ax[k] = dst_a_ptrs[rotation_offset + k];
          batch_pack.bx_packed_meta[k] =
              rhas_ax ? nullptr : rkey.BxPackedMetaPtr();
          if (batch_pack.bx_packed_meta[k] != nullptr) any_packed_bx = true;
          for (int w = 0; w < 8; ++w)
            batch_pack.seeds[k][w] =
                seeded_seeds[(rotation_offset + k) * num_accum * 8 + w];
          for (int j = 0; j < num_accum; ++j) {
            batch_pack.key_b[k][j] =
                key_b_ptrs[(rotation_offset + k) * num_accum + j];
            batch_pack.key_a[k][j] =
                rhas_ax ? key_a_ptrs[(rotation_offset + k) * num_accum + j]
                        : nullptr;
          }
        }
        auto launch_bs_seeded = [&](auto pad_tag, auto orig_tag) {
          constexpr int kPad = decltype(pad_tag)::value;
          constexpr bool kOrig = decltype(orig_tag)::value;
          auto maybe_set_carveout = [](auto *fn) {
            if constexpr (kPad >= 2) {
              static bool configured = false;
              if (!configured && !IsGraphCapturing()) {
                static const bool enable_carveout = []() {
                  const char *env = std::getenv("CHEDDAR_BS_CARVEOUT");
                  if (env != nullptr && env[0] != '\0')
                    return std::atoi(env) != 0;
                  int dev = 0;
                  cudaDeviceProp prop{};
                  if (cudaGetDevice(&dev) == cudaSuccess &&
                      cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                    return prop.major >= 12;
                  }
                  return false;
                }();
                if (enable_carveout) {
                  cudaFuncSetAttribute(
                      fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                configured = true;
              }
            }
          };
          if (any_packed_bx) {
            maybe_set_carveout(kernel::BSSeededKernel<kPad, kOrig, true>);
            kernel::BSSeededKernel<kPad, kOrig, true>
                <<<coalesced_blocks, 128, smem_bytes, stream>>>(
                    num_accum, batch_rotations, primes, inv_primes, mu_primes,
                    num_q_primes, input_bx_pseudo_modup.data(), batch_pack);
          } else {
            maybe_set_carveout(kernel::BSSeededKernel<kPad, kOrig, false>);
            kernel::BSSeededKernel<kPad, kOrig, false>
                <<<coalesced_blocks, 128, smem_bytes, stream>>>(
                    num_accum, batch_rotations, primes, inv_primes, mu_primes,
                    num_q_primes, input_bx_pseudo_modup.data(), batch_pack);
          }
        };
        if (num_accum == 1 && original_slices != nullptr)
          launch_bs_seeded(std::integral_constant<int, 1>{}, std::true_type{});
        else if (num_accum == 1)
          launch_bs_seeded(std::integral_constant<int, 1>{}, std::false_type{});
        else if (num_accum <= 2 && original_slices != nullptr)
          launch_bs_seeded(std::integral_constant<int, 2>{}, std::true_type{});
        else if (num_accum <= 2)
          launch_bs_seeded(std::integral_constant<int, 2>{}, std::false_type{});
        else if (num_accum <= 4 && original_slices != nullptr)
          launch_bs_seeded(std::integral_constant<int, 4>{}, std::true_type{});
        else if (num_accum <= 4)
          launch_bs_seeded(std::integral_constant<int, 4>{}, std::false_type{});
        else if (original_slices != nullptr)
          launch_bs_seeded(std::integral_constant<int, 5>{}, std::true_type{});
        else
          launch_bs_seeded(std::integral_constant<int, 5>{}, std::false_type{});
      }
      return;
    }
  }

  if (bs_modup_ptrs_.size() != static_cast<size_t>(num_accum)) bs_modup_ptrs_.resize(num_accum);
  if (bs_key_a_ptrs_.size() != static_cast<size_t>(num_accum * num_rotations)) bs_key_a_ptrs_.resize(num_accum * num_rotations);
  if (bs_key_b_ptrs_.size() != static_cast<size_t>(num_accum * num_rotations)) bs_key_b_ptrs_.resize(num_accum * num_rotations);
  if (bs_dst_b_ptrs_.size() != static_cast<size_t>(num_rotations)) bs_dst_b_ptrs_.resize(num_rotations);
  if (bs_dst_a_ptrs_.size() != static_cast<size_t>(num_rotations)) bs_dst_a_ptrs_.resize(num_rotations);
  if (bs_key_extra_.size() != static_cast<size_t>(num_rotations)) bs_key_extra_.resize(num_rotations);
  if (bs_galois_factors_.size() != static_cast<size_t>(num_rotations)) bs_galois_factors_.resize(num_rotations);
  CopyHostToDevice(bs_modup_ptrs_, modup_ptrs);
  CopyHostToDevice(bs_key_a_ptrs_, key_a_ptrs);
  CopyHostToDevice(bs_key_b_ptrs_, key_b_ptrs);
  CopyHostToDevice(bs_dst_b_ptrs_, dst_b_ptrs);
  CopyHostToDevice(bs_dst_a_ptrs_, dst_a_ptrs);
  CopyHostToDevice(bs_key_extra_, key_extra);
  CopyHostToDevice(bs_galois_factors_, galois_factors_h);
  bs_seeded_seeds_.resize(seeded_seeds.size());
  bs_seeded_flags_.resize(seeded_flags.size());
  bs_seeded_digits_.resize(seeded_digits.size());
  CopyHostToDevice(bs_seeded_seeds_, seeded_seeds);
  CopyHostToDevice(bs_seeded_flags_, seeded_flags);
  CopyHostToDevice(bs_seeded_digits_, seeded_digits);

  const word *primes = context->param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = context->param_.GetInvPrimesPtr(np);
  dim3 block_dim(kernel_block_dim_);
  dim3 grid_dim(num_primes * context->param_.degree_ / kernel_block_dim_);
  const cudaStream_t stream = ActiveStream();

  AssertTrue(num_accum <= (1 << max_log_beta_),
             "num_accum should not be greater than " +
                 std::to_string(1 << max_log_beta_));
  const ModUpOriginalSlices<word> bs_slices =
      original_slices != nullptr ? *original_slices : ModUpOriginalSlices<word>{};
  const bool bs_use_slices = (original_slices != nullptr);
  constexpr_for<0, max_log_beta_ + 1>([&](auto i) {
    constexpr int num_accum_padded = 1 << i;
    if (num_accum > num_accum_padded) return;
    if constexpr (i > 0) {
      if (num_accum <= (1 << (i - 1))) return;
    }
    if constexpr (std::is_same_v<word, uint32_t>) {
    if (any_seeded) {
      // Seeded batches with num_accum <= 5 take the zero-copy inline path above.
      AssertTrue(false, "BSFusedKeyMult: unsupported seeded num_accum > 5 or mixed batch");
      return;
    } else {
      kernel::BSFusedKernel<word, num_accum_padded>
          <<<grid_dim, block_dim, 0, stream>>>(
              bs_dst_b_ptrs_.data(), bs_dst_a_ptrs_.data(), bs_modup_ptrs_.data(),
              bs_key_b_ptrs_.data(), bs_key_a_ptrs_.data(), num_accum,
              num_rotations, primes, inv_primes, num_q_primes,
              bs_key_extra_.data(), input_bx_pseudo_modup.data(),
              bs_galois_factors_.data(), bs_slices, num_accum_offset,
              bs_use_slices);
    }
    } else {
      kernel::BSFusedKernel<word, num_accum_padded>
          <<<grid_dim, block_dim, 0, stream>>>(
              bs_dst_b_ptrs_.data(), bs_dst_a_ptrs_.data(), bs_modup_ptrs_.data(),
              bs_key_b_ptrs_.data(), bs_key_a_ptrs_.data(), num_accum,
              num_rotations, primes, inv_primes, num_q_primes,
              bs_key_extra_.data(), input_bx_pseudo_modup.data(),
              bs_galois_factors_.data(), bs_slices, num_accum_offset,
              bs_use_slices);
    }
  });
}

template <typename word>
void HoistHandler<word>::GSFusedPAccum(ConstContextPtr<word> context,
                                       std::map<int, Ct> &results,
                                       const std::vector<int> &gs_indices,
                                       const std::map<int, Ct> &bs) const {
  constexpr int kernel_block_dim_ = 256;

  // Check if all bs and pt have the same scale and number of primes
  const Ct &first_ct = bs.begin()->second;
  const Pt &first_pt = hoist_pt_map_.at(gs_indices.front()).begin()->second;
  double scale = first_ct.GetScale() * first_pt.GetScale();
  int num_slots = Max(first_ct.GetNumSlots(), first_pt.GetNumSlots());
  int num_q_primes = first_ct.GetNP().GetNumQ();
  int num_p_primes = first_ct.GetNP().num_aux_;
  NPInfo np = first_ct.GetNP();
  // bool bs_first = true;
  for (auto giant_step : gs_indices) {
    const std::map<int, Pt> &pt_map = hoist_pt_map_.at(giant_step);
    for (const auto &[bs_idx, pt] : pt_map) {
      const auto &ct = bs.at(bs_idx);
      AssertTrue(num_q_primes == ct.GetNP().GetNumQ(),
                 "Hoist: number of q primes mismatch");
      AssertTrue(num_p_primes == ct.GetNP().num_aux_,
                 "Hoist: number of p primes mismatch");
      // we do not check for pt, but num primes must also match between pts
      // but not necessarily between ct <-> pt
      context->AssertSameScale(scale, ct.GetScale() * pt.GetScale());
      num_slots = Max(num_slots, pt.GetNumSlots(), ct.GetNumSlots());
    }
  }
  // Set up results
  for (auto &res : results) {
    res.second.RemoveRx();
    res.second.ModifyNP(np);
    res.second.SetScale(scale);
    res.second.SetNumSlots(num_slots);
  }

  // We can further optimize this part. We can call copy only once if we pack
  // the pointers for all accumulators together.
  // We can also consider passing the pointers as kernel arguments.

  // Ready ptrs to copy to device
  int num_bs = bs_indices_.size();
  int num_gs = gs_indices.size();
  HostVector<const word *> bx_ptrs(num_bs);
  HostVector<const word *> ax_ptrs(num_bs);
  HostVector<const word *> mx_ptrs(num_gs * num_bs);
  HostVector<word *> dst_b_ptrs(num_gs);
  HostVector<word *> dst_a_ptrs(num_gs);
  int num_primes = np.GetNumTotal();

  // ptrs for (b,a) of each bs
  int idx = 0;
  for (auto bs_idx : bs_indices_) {
    const auto &ct = bs.at(bs_idx);
    bx_ptrs[idx] = ct.bx_.data();
    ax_ptrs[idx] = ct.ax_.data();
    idx++;
  }

  // ptrs for plaintexts of each (gs, bs)
  idx = 0;
  for (auto gs_idx : gs_indices) {
    const auto &pt_map = hoist_pt_map_.at(gs_idx);
    for (auto bs_idx : bs_indices_) {
      if (pt_map.find(bs_idx) == pt_map.end()) {
        mx_ptrs[idx] = nullptr;
      } else {
        mx_ptrs[idx] = pt_map.at(bs_idx).mx_.data();
      }
      idx++;
    }
  }

  idx = 0;
  for (const auto gs_idx : gs_indices) {
    auto &res = results.at(gs_idx);
    dst_b_ptrs[idx] = res.bx_.data();
    dst_a_ptrs[idx] = res.ax_.data();
    idx++;
  }

  // Inline launch metadata is copied by CUDA as part of the kernel argument.
  // This removes the five pointer-table H2D transfers on the common bounded
  // FFT path. Keep the resident-table path for large user rotations.
  if (num_bs <= 16 && num_gs <= 16) {
    kernel::GSInlinePointers<word> ptrs{};
    for (int i = 0; i < num_bs; ++i) {
      ptrs.bx[i] = bx_ptrs[i];
      ptrs.ax[i] = ax_ptrs[i];
    }
    for (int k = 0; k < num_gs; ++k) {
      for (int j = 0; j < num_bs; ++j) {
        const int entry = k * num_bs + j;
        if (plaintext_log_stride_ > 0) {
          ptrs.mx[entry] = mx_ptrs[entry];
          ptrs.mx_shifts[entry] = plaintext_log_stride_;
        } else {
          const auto compact = compact_plaintexts_.find(
              {gs_indices[k], *std::next(bs_indices_.begin(), j)});
          if (compact != compact_plaintexts_.end()) {
            ptrs.mx[entry] = compact->second.values.data();
            ptrs.mx_shifts[entry] = compact->second.shift;
          } else {
            ptrs.mx[entry] = mx_ptrs[entry];
            ptrs.mx_shifts[entry] = 0;
          }
        }
      }
      ptrs.dst_bx[k] = dst_b_ptrs[k];
      ptrs.dst_ax[k] = dst_a_ptrs[k];
    }
    const word *primes = context->param_.GetPrimesPtr(np);
    const make_signed_t<word> *inv_primes = context->param_.GetInvPrimesPtr(np);
    const dim3 block_dim(128);
    const cudaStream_t stream = ActiveStream();
    if (num_bs <= 8) {
      if constexpr (std::is_same_v<word, uint32_t>) {
        static const bool use_gs_lazy64 = []() -> bool {
          const char *v = std::getenv("CHEDDAR_GS_LAZY64");
          return !v || v[0] == '\0' || std::atoi(v) != 0;
        }();
        if (use_gs_lazy64 && (context->param_.degree_ % (block_dim.x * 2) == 0)) {
          const dim3 grid_dim(num_primes * context->param_.degree_ / (block_dim.x * 2));
          kernel::GSFusedPipelineVec2Kernel<8>
              <<<grid_dim, block_dim, 0, stream>>>(ptrs, num_bs, num_gs, primes,
                                                   inv_primes);
        } else {
          const dim3 grid_dim(num_primes * context->param_.degree_ / block_dim.x);
          kernel::GSFusedPipelineKernel<word, 8, 1, 2>
              <<<grid_dim, block_dim, 0, stream>>>(ptrs, num_bs, num_gs, primes,
                                                   inv_primes);
        }
      } else {
        const dim3 grid_dim(num_primes * context->param_.degree_ / (block_dim.x * 2));
        kernel::GSFusedVectorKernel<word, 8, 2>
            <<<grid_dim, block_dim, 0, stream>>>(ptrs, num_bs, num_gs, primes,
                                                 inv_primes);
      }
    } else {
      const dim3 grid_dim((num_primes * context->param_.degree_ + block_dim.x - 1) /
                          block_dim.x);
      kernel::GSFusedPipelineKernel<word, 16, 1, 2>
          <<<grid_dim, block_dim, 0, stream>>>(ptrs, num_bs, num_gs, primes,
                                               inv_primes);
    }
    return;
  }

  // Copy to device for user workloads with more than sixteen babies or giants.
  if (gs_bx_ptrs_.size() != static_cast<size_t>(num_bs)) gs_bx_ptrs_.resize(num_bs);
  if (gs_ax_ptrs_.size() != static_cast<size_t>(num_bs)) gs_ax_ptrs_.resize(num_bs);
  if (gs_mx_ptrs_.size() != static_cast<size_t>(num_gs * num_bs)) gs_mx_ptrs_.resize(num_gs * num_bs);
  if (gs_dst_b_ptrs_.size() != static_cast<size_t>(num_gs)) gs_dst_b_ptrs_.resize(num_gs);
  if (gs_dst_a_ptrs_.size() != static_cast<size_t>(num_gs)) gs_dst_a_ptrs_.resize(num_gs);
  CopyHostToDevice(gs_bx_ptrs_, bx_ptrs);
  CopyHostToDevice(gs_ax_ptrs_, ax_ptrs);
  CopyHostToDevice(gs_mx_ptrs_, mx_ptrs);
  CopyHostToDevice(gs_dst_b_ptrs_, dst_b_ptrs);
  CopyHostToDevice(gs_dst_a_ptrs_, dst_a_ptrs);

  const word *primes = context->param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = context->param_.GetInvPrimesPtr(np);
  dim3 block_dim(kernel_block_dim_);
  dim3 grid_dim(num_primes * context->param_.degree_ / kernel_block_dim_);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_log_bs_ + 1>([&](auto i) {
    constexpr int num_bs_padded = 1 << i;
    if (num_bs > num_bs_padded) return;
    if (num_bs <= (1 << (i - 1))) return;
    kernel::GSFusedKernel<word, num_bs_padded>
        <<<grid_dim, block_dim, 0, stream>>>(
            gs_dst_b_ptrs_.data(), gs_dst_a_ptrs_.data(), gs_bx_ptrs_.data(),
            gs_ax_ptrs_.data(), gs_mx_ptrs_.data(), num_bs, num_gs, primes,
            inv_primes, plaintext_log_stride_);
  });
}

template <typename word>
void HoistHandler<word>::EvaluateSingleAccum(ConstContextPtr<word> context,
                                             Ct &res,
                                             const std::map<int, Ct> &bs,
                                             const std::map<int, Pt> &pt_map,
                                             bool inplace) const {
  std::vector<std::vector<DvConstView<word>>> bs_bx_ax_view;
  std::vector<DvConstView<word>> pt_mx_view;

  double scale = 0;
  int num_slots = 0;

  NPInfo np;
  bool first = true;
  for (const auto &[bs_idx, pt] : pt_map) {
    const auto &ct = bs.at(bs_idx);
    if (first) {
      scale = ct.GetScale() * pt.GetScale();
      np = ct.GetNP();
      first = false;
    } else {
      context->AssertSameScale(scale, ct.GetScale() * pt.GetScale());
      AssertTrue(np.GetNumQ() == ct.GetNP().GetNumQ(),
                 "Hoist: number of q primes mismatch");
      AssertTrue(np.num_aux_ == ct.GetNP().num_aux_,
                 "Hoist: number of p primes mismatch");
      // we do not check for pt, but num primes must also match between
      // pts but not necessarily between ct <-> pt
    }
    num_slots = Max(num_slots, pt.GetNumSlots(), ct.GetNumSlots());

    bs_bx_ax_view.push_back(ct.ConstViewVector());
    pt_mx_view.push_back(pt.ConstView());
  }

  res.RemoveRx();
  res.ModifyNP(np);
  res.SetScale(scale);
  res.SetNumSlots(num_slots);

  if (plaintext_log_stride_ > 0) {
    const word *primes = context->param_.GetPrimesPtr(np);
    const make_signed_t<word> *inv_primes = context->param_.GetInvPrimesPtr(np);
    const int total = np.GetNumTotal() * context->param_.degree_;
    const cudaStream_t stream = ActiveStream();
    auto it = pt_map.begin();
    bool accumulate = inplace;
    while (it != pt_map.end()) {
      kernel::SingleAccumPack<word> ptrs{};
      ptrs.log_stride = plaintext_log_stride_;
      ptrs.dst_b = res.bx_.data();
      ptrs.dst_a = res.ax_.data();
      int count = 0;
      for (; count < kernel::kFusedMaxBS && it != pt_map.end(); ++count, ++it) {
        const auto &ct = bs.at(it->first);
        ptrs.baby_b[count] = ct.bx_.data();
        ptrs.baby_a[count] = ct.ax_.data();
        ptrs.plaintext[count] = it->second.mx_.data();
      }
      kernel::GSSingleAccumCompressedKernel<word>
          <<<DivCeil(total, 256), 256, 0, stream>>>(
              ptrs, count, accumulate, primes, inv_primes, total);
      accumulate = true;
    }
    return;
  }

  std::vector<DvView<word>> res_bx_ax_view = res.ViewVector();
  // Add res to last if inplace
  if (inplace) {
    bs_bx_ax_view.push_back(res.ConstViewVector());
  }

  context->elem_handler_.PAccum(res_bx_ax_view, np, bs_bx_ax_view, pt_mx_view);
}

template <typename word>
void HoistHandler<word>::MultPlaintext(ConstContextPtr<word> context, Ct &res,
                                       const Ct &input, const Pt &pt) const {
  if (plaintext_log_stride_ == 0) {
    context->Mult(res, input, pt);
    return;
  }
  const NPInfo np = input.GetNP();
  AssertFalse(input.HasRx(), "Hoist: input should be relinearized");
  const double scale = input.GetScale() * pt.GetScale();
  const int slots = Max(input.GetNumSlots(), pt.GetNumSlots());
  if (&res != &input) {
    res.RemoveRx();
    res.ModifyNP(np);
  }
  res.SetScale(scale);
  res.SetNumSlots(slots);
  kernel::SingleAccumPack<word> ptrs{};
  ptrs.log_stride = plaintext_log_stride_;
  ptrs.baby_b[0] = input.bx_.data();
  ptrs.baby_a[0] = input.ax_.data();
  ptrs.plaintext[0] = pt.mx_.data();
  ptrs.dst_b = res.bx_.data();
  ptrs.dst_a = res.ax_.data();
  const int total = np.GetNumTotal() * context->param_.degree_;
  kernel::GSSingleAccumCompressedKernel<word>
      <<<DivCeil(total, 256), 256, 0, ActiveStream()>>>(
          ptrs, 1, false, context->param_.GetPrimesPtr(np),
          context->param_.GetInvPrimesPtr(np), total);
}

template <typename word>
void HoistHandler<word>::EvaluateFinalModDown(ConstContextPtr<word> context,
                                              Ct &res, Ct &final_accum,
                                              int input_num_slots,
                                              double input_scale) const {
  NPInfo next_np = context->param_.LevelToNP(pt_level_ - 1);
  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  NPInfo np(next_np.num_main_, next_np.num_ter_, 0);

  // this may not be handled properly by intermediate operations
  res.ModifyNP(np);

  int num_slots = input_num_slots;
  for (auto &[_, pt_map] : hoist_pt_map_) {
    for (auto &[_, pt] : pt_map) {
      num_slots = Max(num_slots, pt.GetNumSlots());
    }
  }
  res.SetNumSlots(num_slots);

  DvView<word> res_bx = res.BxView();
  DvView<word> res_ax = res.AxView();
  const DvView<word> result_views[2] = {res_bx, res_ax};
  word *result_ptrs[2] = {res_bx.data(), res_ax.data()};
  const word *source_ptrs[2] = {final_accum.BxConstView().data(),
                                final_accum.AxConstView().data()};
  mod_switcher.ModDownAndRescaleBatch(result_views, result_ptrs, source_ptrs,
                                      nullptr, nullptr, 2,
                                      final_accum.GetNP());

  res.SetScale(pt_scale_ * input_scale /
               context->param_.GetRescalePrimeProd(pt_level_));
}

template <typename word>
void HoistHandler<word>::EvaluateMinKSBabyStep(
    ConstContextPtr<word> context, std::map<int, Ct> &bs, const Ct &input,
    const EvkMap<word> &evk_map) const {
  auto [bs_stride, _] = CheckStrideMinKS();
  AssertTrue(bs.empty(), "Hoist: bs should be empty");
  Ct tmp;
  for (const auto &bs_idx : bs_indices_) {
    bs.try_emplace(bs_idx, NPInfo(0, 0, 0));
    if (bs_idx == 0) {
      context->Copy(bs[0], input);
    } else {
      int prev_bs_idx = bs_idx - bs_stride;
      AssertTrue(bs.find(prev_bs_idx) != bs.end(),
                 "Hoist: MinKS baby-step sequence is not complete");
      context->HRot(bs[bs_idx], bs[prev_bs_idx],
                    evk_map.GetRotationKey(bs_stride), bs_stride);
    }
  }
}

template <typename word>
void HoistHandler<word>::EvaluateMinKSGiantStep(
    ConstContextPtr<word> context, Ct &res, const std::map<int, Ct> &bs,
    const EvkMap<word> &evk_map) const {
  // Reversed traversal
  AssertFalse(bs.empty(), "Hoist: bs should not be empty");

  auto [_, gs_stride] = CheckStrideMinKS();
  Ct accum;
  int prev_gs_idx = 0;
  bool first = true;
  for (auto it = hoist_pt_map_.rbegin(); it != hoist_pt_map_.rend(); it++) {
    int gs_idx = it->first;
    const auto &pt_map = it->second;
    EvaluateSingleAccum(context, accum, bs, pt_map, !first);
    if (!first) {
      AssertTrue(prev_gs_idx == gs_idx + gs_stride,
                 "Hoist: MinKS giant-step sequence is not complete");
    }
    if (gs_idx != 0) {
      context->HRot(accum, accum, evk_map.GetRotationKey(gs_stride), gs_stride);
    } else {
      AssertTrue(first || prev_gs_idx == gs_stride,
                 "Hoist: MinKS giant-step sequence is not complete");
    }
    first = false;
    prev_gs_idx = gs_idx;
  }
  context->Rescale(res, accum);
}

namespace {
// Single and batched kernels use identical rotation, digit and limb offsets.
// In particular the seed counter is independent of the ciphertext lane.
template <class Pack, class Plaintexts>
void FillSeededBSGS(Pack &pack, const Parameter<uint32_t> &param,
                    const EvkMap<uint32_t> &evk_map,
                    const std::set<int> &bs_indices,
                    const std::vector<int> &gs_indices,
                    const Plaintexts &plaintexts) {
  const int degree = param.degree_;
  const size_t offset = static_cast<size_t>(pack.prime_offset) * degree;
  int baby = 0;
  for (int rotation : bs_indices) {
    if (rotation == 0) {
      pack.zero_index = baby;
    } else {
      AssertTrue(rotation > 0 && rotation < degree / 2,
                 "Fused BSGS: invalid baby rotation");
      const auto &key = evk_map.GetRotationKey(rotation);
      pack.galois[baby] = param.GetGaloisFactor(rotation);
      pack.key_extra[baby] =
          (key.GetNP().GetNumQ() - pack.prime_offset - pack.num_q) * degree;
      if (key.IsSeeded()) std::copy_n(key.Seed(), 8, pack.seeds[baby]);
      for (int k = 0; k < pack.num_accum; ++k)
        pack.key_b[baby * kernel::kFusedMaxKM + k] =
            key.bx_[pack.digit_offset + k].data() + offset;
    }
    for (int g = 0; g < pack.num_gs; ++g) {
      const auto &pts = plaintexts.at(gs_indices[g]);
      const auto it = pts.find(rotation);
      if (it != pts.end())
        pack.plaintext[baby * pack.num_gs + g] = it->second.mx_.data();
    }
    ++baby;
  }
}

template <int kBatch>
void FillStoredAx(kernel::BSGSBatchPack<kBatch> &pack,
                  const EvkMap<uint32_t> &keys, const std::set<int> &rotations,
                  int degree) {
  const size_t offset = static_cast<size_t>(pack.prime_offset) * degree;
  int baby = 0;
  for (int rot : rotations) {
    if (rot != 0) {
      const auto &ax = keys.GetRotationKey(rot).HoistAx();
      pack.ax_extra[baby] = static_cast<int>(ax.front().size()) -
                            (pack.prime_offset + pack.num_total) * degree;
      AssertTrue(pack.ax_extra[baby] >= 0, "Hoist ax basis too small");
      for (int k = 0; k < pack.num_accum; ++k)
        pack.key_a[baby * kernel::kFusedMaxKM + k] =
            ax[pack.digit_offset + k].data() + offset;
    }
    ++baby;
  }
}
}  // namespace

template <typename word>
void HoistHandler<word>::EvaluateFusedBSGS(ConstContextPtr<word> context,
                                           Ct &res, const Ct &input,
                                           const EvkMap<word> &evk_map) const {
  const auto &param = context->param_;
  const NPInfo input_np = input.GetNP();
  const int degree = param.degree_;
  const int num_q = input_np.GetNumQ();
  const int num_p = param.alpha_;
  const int prime_offset = param.GetMaxNumTer() - input_np.num_ter_;
  const int beta = DivCeil(num_q + prime_offset, num_p);
  const int first_digit = prime_offset / num_p;
  const int num_digits = beta - first_digit;
  const int num_bs = static_cast<int>(bs_indices_.size());
  const int num_gs = static_cast<int>(gs_indices_.size());
  AssertTrue(num_q == param.LevelToNP(pt_level_).GetNumQ(),
             "Hoist: input level mismatch");
  AssertTrue(input_np.num_aux_ == 0, "Hoist: input should be mod-down");
  AssertFalse(input.HasRx(), "Hoist: input should be relinearized");
  AssertTrue(num_digits >= 1 && num_digits <= kernel::kFusedMaxKM,
             "Fused BSGS: unsupported live digit count");

  const bool direct_layout = std::is_same_v<word, uint32_t> &&
      (num_digits == 2 || num_digits == 4) &&
      num_bs <= kernel::BSGSBatchPack<1>::kMaxBS &&
      (num_gs == 1 || num_gs == 2 || num_gs == 4) && degree % 128 == 0;
  const size_t min_ax_elems =
      static_cast<size_t>(prime_offset + num_q + num_p) * degree;
  bool all_stored = true;
  for (int rotation : bs_indices_) {
    if (rotation == 0) continue;
    const auto &key = evk_map.GetRotationKey(rotation);
    if (!key.HasHoistAx(beta, min_ax_elems) ||
        (!direct_layout && key.HoistAx().front().size() != key.bx_.front().size())) {
      all_stored = false;
      break;
    }
  }

  const NPInfo modup_np(input_np.num_main_, input_np.num_ter_, num_p);
  const auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);
  std::vector<Dv> modup;
  std::vector<DvView<word>> modup_views;
  modup.reserve(beta);
  modup_views.reserve(beta);
  for (int i = 0; i < beta; ++i) {
    modup.emplace_back((num_q + num_p) * degree);
    modup_views.push_back(modup.back().View(num_p * degree));
  }

  const bool direct =
      std::is_same_v<word, uint32_t> && all_stored && direct_layout;
  const bool fuse_pseudo =
      std::is_same_v<word, uint32_t> && (!all_stored || direct_layout);
  const bool has_bs_zero = (bs_indices_.count(0) != 0);
  Ct baby_zero;
  Dv pseudo_b_only;
  const word *pseudo_b_ptr = nullptr;
  const word *baby0_b_ptr = nullptr;
  const word *baby0_a_ptr = nullptr;
  if (fuse_pseudo) {
    pseudo_b_ptr = input.bx_.data();
    if (has_bs_zero) {
      baby0_b_ptr = input.bx_.data();
      baby0_a_ptr = input.ax_.data();
    }
  } else if (has_bs_zero) {
    baby_zero.ModifyNP(modup_np);
    baby_zero.SetScale(input.GetScale());
    baby_zero.SetNumSlots(input.GetNumSlots());
    pseudo_b_ptr = baby_zero.bx_.data();
    baby0_b_ptr = baby_zero.bx_.data();
    baby0_a_ptr = baby_zero.ax_.data();
  } else {
    pseudo_b_only.resize((num_q + num_p) * degree);
    pseudo_b_ptr = pseudo_b_only.data();
  }

  const DvConstView<word> p_prod_view(context->p_prod_.data() + prime_offset,
                                      num_q);
  ModUpOriginalSlices<word> original_slices{};
  const bool use_original_slices = CanUseHoistOriginalSlices<word>(
      pt_level_, beta, prime_offset, num_p, degree, !all_stored);

  auto run_modup = [&]() {
    if (use_original_slices) {
      original_slices = mod_switcher.ModUpForHoist(
          modup_views, input.AxConstView(), cudaStreamLegacy);
    } else {
      mod_switcher.ModUp(modup_views, input.AxConstView());
    }
  };
  if (fuse_pseudo) {
    run_modup();
  } else {
    auto run_pseudo = [&]() {
      if (has_bs_zero) {
        auto views = baby_zero.ViewVector();
        context->elem_handler_.PseudoModUpZeroExtend(
            views, modup_np, input.ConstViewVector(0, true), p_prod_view);
      } else {
        std::vector<DvView<word>> views{pseudo_b_only.View(num_p * degree)};
        context->elem_handler_.PseudoModUpZeroExtend(
            views, modup_np, {input.BxConstView()}, p_prod_view);
      }
    };
    if (HoistModUpParallelEnabled()) {
      gpu::parallel(run_modup, run_pseudo);
    } else {
      run_modup();
      run_pseudo();
    }
  }

  const Pt &first_pt = hoist_pt_map_.at(gs_indices_.front()).begin()->second;
  const double scale = input.GetScale() * first_pt.GetScale();
  int num_slots = input.GetNumSlots();
  std::map<int, Ct> accum;
  for (int gs_idx : gs_indices_) {
    Ct &out = accum.try_emplace(gs_idx, modup_np).first->second;
    out.SetScale(scale);
    for (const auto &[_, pt] : hoist_pt_map_.at(gs_idx)) {
      context->AssertSameScale(scale, input.GetScale() * pt.GetScale());
      num_slots = Max(num_slots, pt.GetNumSlots());
    }
  }
  for (auto &[_, out] : accum) out.SetNumSlots(num_slots);

  const word *primes = param.GetPrimesPtr(modup_np);
  const make_signed_t<word> *inv_primes = param.GetInvPrimesPtr(modup_np);
  const int total_size = modup_np.GetNumTotal() * degree;
  const cudaStream_t stream = ActiveStream();

  if constexpr (std::is_same_v<word, uint32_t>) {
    if (direct) {
      kernel::BSGSBatchPack<1> pack{};
      pack.log_stride = plaintext_log_stride_;
      pack.num_bs = num_bs;
      pack.num_gs = num_gs;
      pack.num_accum = num_digits;
      pack.num_q = num_q;
      pack.num_total = modup_np.GetNumTotal();
      pack.prime_offset = prime_offset;
      pack.digit_offset = first_digit;
      pack.zero_index = -1;
      pack.p_prod = p_prod_view.data();
      auto &io = pack.ct[0];
      io.baby0_b = baby0_b_ptr;
      io.baby0_a = baby0_a_ptr;
      io.pseudo_b = pseudo_b_ptr;
      io.original = original_slices.original;
      pack.orig_beta = (original_slices.original != nullptr) ? original_slices.beta : 0;
      for (int d = 0; d < 8; ++d) {
        pack.orig_start[d] = original_slices.start[d];
        pack.orig_end[d] = original_slices.end[d];
      }
      for (int k = 0; k < num_digits; ++k) io.modup[k] = modup[first_digit + k].data();
      for (int g = 0; g < num_gs; ++g) {
        io.dst_b[g] = accum.at(gs_indices_[g]).bx_.data();
        io.dst_a[g] = accum.at(gs_indices_[g]).ax_.data();
      }
      FillSeededBSGS(pack, param, evk_map, bs_indices_, gs_indices_, hoist_pt_map_);
      FillStoredAx(pack, evk_map, bs_indices_, degree);
      kernel::LaunchStoredBatch(pack, primes, inv_primes, total_size, stream);
    }
  }
  if (!direct && all_stored) {
    kernel::BSGSWarpStoredPack<word> ptrs{};
    ptrs.log_stride = plaintext_log_stride_;
    ptrs.digit_offset = first_digit;
    if (use_original_slices) ptrs.original_slices = original_slices;
    for (int k = 0; k < num_digits; ++k) {
      ptrs.modup[k] = modup[first_digit + k].data();
    }
    for (int g = 0; g < num_gs; ++g) {
      ptrs.dst_b[g] = accum.at(gs_indices_[g]).bx_.data();
      ptrs.dst_a[g] = accum.at(gs_indices_[g]).ax_.data();
    }
    int b = 0;
    for (int rotation : bs_indices_) {
      AssertTrue(rotation >= 0 && rotation < degree / 2,
                 "Fused BSGS: invalid baby rotation");
      if (rotation != 0) {
        const auto &key = evk_map.GetRotationKey(rotation);
        const size_t key_offset = static_cast<size_t>(prime_offset) * degree;
        ptrs.galois[b] = param.GetGaloisFactor(rotation);
        ptrs.key_extra[b] =
            (key.GetNP().GetNumQ() - prime_offset - num_q) * degree;
        for (int k = 0; k < num_digits; ++k) {
          ptrs.key_b[b * kernel::kFusedMaxKM + k] =
              key.bx_[first_digit + k].data() + key_offset;
          ptrs.key_a[b * kernel::kFusedMaxKM + k] =
              key.HoistAx()[first_digit + k].data() + key_offset;
        }
      }
      for (int g = 0; g < num_gs; ++g) {
        const auto &pts = hoist_pt_map_.at(gs_indices_[g]);
        const auto it = pts.find(rotation);
        if (it != pts.end()) ptrs.plaintext[b * num_gs + g] = it->second.mx_.data();
      }
      ++b;
    }
    kernel::LaunchBSGSWarpFusedStored<word>(
        ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
        modup_np.GetNumTotal(), degree, pseudo_b_ptr, baby0_a_ptr, total_size,
        use_original_slices, stream);
  } else if (!direct) {
    if constexpr (std::is_same_v<word, uint32_t>) {
      kernel::BSGSSeededPack pack{};
      pack.log_stride = plaintext_log_stride_;
      pack.num_bs = num_bs;
      pack.num_gs = num_gs;
      pack.num_accum = num_digits;
      pack.num_q = num_q;
      pack.num_total = modup_np.GetNumTotal();
      pack.prime_offset = prime_offset;
      pack.digit_offset = first_digit;
      pack.zero_index = -1;
      pack.baby0_b = baby0_b_ptr;
      pack.baby0_a = baby0_a_ptr;
      pack.pseudo_b = pseudo_b_ptr;
      pack.p_prod = p_prod_view.data();
      if (use_original_slices) pack.original_slices = original_slices;
      for (int k = 0; k < num_digits; ++k) {
        pack.modup[k] = modup[first_digit + k].data();
      }
      for (int g = 0; g < num_gs; ++g) {
        pack.dst_b[g] = accum.at(gs_indices_[g]).bx_.data();
        pack.dst_a[g] = accum.at(gs_indices_[g]).ax_.data();
      }
      FillSeededBSGS(pack, param, evk_map, bs_indices_, gs_indices_,
                     hoist_pt_map_);
      kernel::LaunchBSGSFusedSeeded(pack, primes, inv_primes,
                                    param.GetMuPrimesPtr(modup_np), total_size,
                                    use_original_slices, stream);
    } else {
      Fail("Fused BSGS: seeded evaluation keys require uint32_t");
    }
  }
  AssertTrue(cudaPeekAtLastError() == cudaSuccess, "Fused BSGS launch failed");

  // Release baby-step scratch before giant-step ModDown / ModUp.
  modup_views.clear();
  modup.clear();

  if (num_gs == 1 && gs_indices_.front() == 0) {
    EvaluateFinalModDown(context, res, accum.at(0), input.GetNumSlots(),
                         input.GetScale());
    return;
  }
  FinishGiantStep(context, res, accum, evk_map, input.GetNumSlots(),
                  input.GetScale(), hoist_pt_map_.count(0) != 0);
}

template <typename word>
void HoistHandler<word>::FinishGiantStep(
    ConstContextPtr<word> context, Ct &res, std::map<int, Ct> &accum,
    const EvkMap<word> &evk_map, int input_num_slots, double input_scale,
    bool gs_idx_0_exists) const {
  const Ct &ref = accum.begin()->second;
  const NPInfo np = ref.GetNP();
  const int degree = context->param_.degree_;
  const int num_q = np.GetNumQ();
  const int num_p = np.num_aux_;
  const int prime_offset = context->param_.GetMaxNumTer() - np.num_ter_;
  const int beta = DivCeil(num_q + prime_offset, num_p);
  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);
  Ct final_accum;
  if (gs_idx_0_exists) {
    final_accum = std::move(accum.at(0));
  } else {
    final_accum.ModifyNP(np);
    final_accum.SetScale(input_scale);
    final_accum.SetNumSlots(input_num_slots);
  }

  const char *setting = std::getenv("CHEDDAR_HOIST_GS_FUSED_ADD");
  const bool fused_enabled = setting ? std::atoi(setting) != 0
                                     : degree == 65536;
  const bool can_fuse = fused_enabled && std::is_same_v<word, uint32_t> &&
                        beta >= 1 && beta <= 5;
  Ct tmp;
  Dv tmp_moddown;
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;

  const cudaStream_t stream = ActiveStream();
  std::vector<int> nonzero_gs_indices;
  std::vector<const word *> moddown_sources;
  nonzero_gs_indices.reserve(accum.size());
  moddown_sources.reserve(accum.size());
  for (const auto &[gs_idx, ct] : accum) {
    if (gs_idx != 0) {
      nonzero_gs_indices.push_back(gs_idx);
      moddown_sources.push_back(ct.AxConstView().data());
    }
  }
  Dv batched_moddown;
  std::vector<word *> batched_moddown_destinations;
  if (nonzero_gs_indices.size() >= 2) {
    batched_moddown.resize(static_cast<int>(nonzero_gs_indices.size()) *
                           num_q * degree);
    batched_moddown_destinations.reserve(nonzero_gs_indices.size());
    for (size_t i = 0; i < nonzero_gs_indices.size(); ++i)
      batched_moddown_destinations.push_back(
          batched_moddown.data() + i * num_q * degree);
    mod_switcher.ModDownBatch(batched_moddown_destinations.data(),
                              moddown_sources.data(),
                              static_cast<int>(nonzero_gs_indices.size()),
                              stream, context->BootHoistL2Bytes());
  }

  const bool use_original_slices = CanUseHoistOriginalSlices<word>(
      pt_level_, beta, prime_offset, num_p, degree, true);
  // Optional 2-lane stream overlap across nonzero giant steps (pairs ModUp
  // NTTs on one lane against bandwidth/ChaCha-bound GiantPermuteAdd on the
  // other). Pre-allocate all lane buffers and promote hot EVKs before forking
  // so both eager mode and CUDA Graph capture stay race-free.
  const bool can_parallel_gs =
      std::is_same_v<word, uint32_t> && can_fuse && beta <= 5 &&
      nonzero_gs_indices.size() >= 2 && HoistGsParallelEnabled() &&
      !IsInParallelStreams();
  bool all_tail_eligible = can_parallel_gs;
  if (all_tail_eligible) {
    for (int gs_idx : nonzero_gs_indices) {
      if (gs_idx <= 0 || gs_idx >= degree / 2) {
        all_tail_eligible = false;
        break;
      }
      const auto &key = evk_map.GetRotationKey(gs_idx);
      context->MaybePromoteHotEvk(key, /*priority=*/true);
      // Single-CT giant steps are HBM-limited when reading extra ax_ bytes;
      // use seeded ChaCha20 unless full resident ax_ is already active.
      const bool has_ax = key.HasResidentAx();
      if (!((key.IsSeeded() && !has_ax) || has_ax)) {
        all_tail_eligible = false;
        break;
      }
    }
  }

  if constexpr (std::is_same_v<word, uint32_t>) {
    if (all_tail_eligible) {
      std::vector<Dv> lane_modup[2];
      std::vector<DvView<word>> lane_modup_view[2];
      for (int lane = 0; lane < 2; ++lane) {
        lane_modup[lane].reserve(beta);
        lane_modup_view[lane].reserve(beta);
        for (int i = 0; i < beta; ++i) {
          lane_modup[lane].emplace_back((num_q + num_p) * degree);
          lane_modup_view[lane].push_back(
              lane_modup[lane][i].View(num_p * degree));
        }
      }
      Ct lane1_accum(np);
      lane1_accum.SetScale(final_accum.GetScale());
      lane1_accum.SetNumSlots(final_accum.GetNumSlots());

      const int offset = prime_offset / num_p;
      const int total = np.GetNumTotal() * degree;
      const dim3 block(256);
      const dim3 grid4((total + 4 * block.x - 1) / (4 * block.x));
      const dim3 grid8((total + 8 * block.x - 1) / (8 * block.x));
      const word *primes_ptr = context->param_.GetPrimesPtr(np);
      const auto *inv_primes_ptr = context->param_.GetInvPrimesPtr(np);
      const auto *mu_primes_ptr = context->param_.GetMuPrimesPtr(np);

      auto run_lane = [&](int lane) {
        const cudaStream_t lane_stream = ActiveStream();
        Ct &dst_acc = (lane == 0) ? final_accum : lane1_accum;
        bool lane_first = (lane == 0) ? (!gs_idx_0_exists) : true;
        for (size_t idx = static_cast<size_t>(lane);
             idx < nonzero_gs_indices.size(); idx += 2) {
          const int gs_idx = nonzero_gs_indices[idx];
          const Ct &ct = accum.at(gs_idx);
          const DvConstView<word> moddown_view(
              batched_moddown_destinations[idx], num_q * degree, 0);
          const auto &key = evk_map.GetRotationKey(gs_idx);
          ModUpOriginalSlices<word> original_slices;
          if (use_original_slices) {
            original_slices = mod_switcher.ModUpForHoist(
                lane_modup_view[lane], moddown_view, lane_stream);
          } else {
            mod_switcher.ModUp(lane_modup_view[lane], moddown_view);
          }
          const bool lane_has_ax = key.HasResidentAx();
          if (key.IsSeeded() && !lane_has_ax) {
            kernel::GiantTailPack pack{};
            pack.count = beta - offset;
            pack.num_total = np.GetNumTotal();
            pack.prime_offset = prime_offset;
            pack.polynomial_offset = offset;
            pack.digit_offset = offset;
            pack.key_extra =
                (key.GetNP().GetNumQ() - prime_offset - num_q) * degree;
            pack.bx_packed_meta = key.BxPackedMetaPtr();
            pack.ct_bx = ct.BxConstView().data();
            pack.galois = context->param_.GetGaloisFactor(degree / 2 - gs_idx);
            for (int w = 0; w < 8; ++w) pack.seed.words[w] = key.Seed()[w];
            if (use_original_slices) pack.original_slices = original_slices;
            for (int digit = 0; digit < pack.count; ++digit) {
              pack.modup[digit] = lane_modup[lane][digit + offset].data();
              pack.key_b[digit] =
                  key.IsBxPacked()
                      ? key.bx_packed_[digit + offset].data()
                      : (key.bx_[digit + offset].data() +
                         size_t(prime_offset) * degree);
            }
            auto launch_gs = [&](auto acc_tag, auto orig_tag) {
              constexpr bool kAcc = decltype(acc_tag)::value;
              constexpr bool kOrig = decltype(orig_tag)::value;
              if (pack.bx_packed_meta != nullptr) {
                kernel::GiantSeededPermuteAddKernel<kAcc, kOrig, true>
                    <<<grid8, block, 0, lane_stream>>>(
                        dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                        inv_primes_ptr, mu_primes_ptr, num_q, pack.count, pack);
              } else {
                kernel::GiantSeededPermuteAddKernel<kAcc, kOrig, false>
                    <<<grid8, block, 0, lane_stream>>>(
                        dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                        inv_primes_ptr, mu_primes_ptr, num_q, pack.count, pack);
              }
            };
            if (use_original_slices) {
              if (lane_first) launch_gs(std::false_type{}, std::true_type{});
              else launch_gs(std::true_type{}, std::true_type{});
            } else if (lane_first) {
              launch_gs(std::false_type{}, std::false_type{});
            } else {
              launch_gs(std::true_type{}, std::false_type{});
            }
          } else {
            kernel::GiantStoredTailPack pack{};
            pack.count = beta - offset;
            pack.num_q = num_q;
            pack.num_total = np.GetNumTotal();
            pack.prime_offset = prime_offset;
            pack.key_extra =
                key.BxConstView(0, prime_offset).QSize() - num_q * degree;
            pack.ax_extra = pack.key_extra;
            pack.ct_bx = ct.BxConstView().data();
            pack.galois = context->param_.GetGaloisFactor(degree / 2 - gs_idx);
            if (use_original_slices) {
              pack.original_slices = original_slices;
              pack.digit_offset = offset;
              pack.use_original_slices = true;
            }
            for (int digit = 0; digit < pack.count; ++digit) {
              pack.modup[digit] = lane_modup[lane][digit + offset].data();
              pack.key_b[digit] = key.bx_[digit + offset].data() +
                                  size_t(prime_offset) * degree;
              pack.key_a[digit] = key.ResidentAx()[digit + offset].data() +
                                  size_t(prime_offset) * degree;
            }
            if (degree % 1024 == 0) {
              if (use_original_slices) {
                if (lane_first)
                  kernel::GiantHotPermuteAddKernel<false, true>
                      <<<grid8, block, 0, lane_stream>>>(
                          dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                          inv_primes_ptr, num_q, pack.count, pack);
                else
                  kernel::GiantHotPermuteAddKernel<true, true>
                      <<<grid8, block, 0, lane_stream>>>(
                          dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                          inv_primes_ptr, num_q, pack.count, pack);
              } else if (lane_first) {
                kernel::GiantHotPermuteAddKernel<false, false>
                    <<<grid8, block, 0, lane_stream>>>(
                        dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                        inv_primes_ptr, num_q, pack.count, pack);
              } else {
                kernel::GiantHotPermuteAddKernel<true, false>
                    <<<grid8, block, 0, lane_stream>>>(
                        dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                        inv_primes_ptr, num_q, pack.count, pack);
              }
            } else if (lane_first) {
              kernel::GiantStoredPermuteAdd4<false>
                  <<<grid4, block, 0, lane_stream>>>(
                      dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                      inv_primes_ptr, pack);
            } else {
              kernel::GiantStoredPermuteAdd4<true>
                  <<<grid4, block, 0, lane_stream>>>(
                      dst_acc.bx_.data(), dst_acc.ax_.data(), primes_ptr,
                      inv_primes_ptr, pack);
            }
          }
          AssertTrue(cudaPeekAtLastError() == cudaSuccess,
                     "Giant parallel fused tail launch failed");
          lane_first = false;
        }
      };

      gpu::parallel([&]() { run_lane(0); }, [&]() { run_lane(1); });
      context->Add(final_accum, final_accum, lane1_accum);
      EvaluateFinalModDown(context, res, final_accum, input_num_slots,
                           input_scale);
      return;
    }
  }

  // Keep giant-step ModUp per-ciphertext so tmp_modup (~72 MB at high levels)
  // stays hot in L2 cache directly into GiantStoredPermuteAdd4/GiantSeeded
  // without bloating peak VRAM or evicting earlier giant steps.
  const bool need_scalar_modup = !nonzero_gs_indices.empty();
  if (nonzero_gs_indices.size() == 1) {
    tmp_moddown.resize(num_q * degree);
  }
  if (need_scalar_modup) {
    tmp_modup.reserve(beta);
    tmp_modup_view.reserve(beta);
    for (int i = 0; i < beta; ++i) {
      tmp_modup.emplace_back((num_q + num_p) * degree);
      tmp_modup_view.push_back(tmp_modup[i].View(num_p * degree));
    }
  }

  bool first = !gs_idx_0_exists;
  std::vector<std::vector<DvConstView<word>>> ct_bx_view;
  std::vector<int> rot_indices;
  for (size_t nonzero_index = 0; nonzero_index < nonzero_gs_indices.size();
       ++nonzero_index) {
    const int gs_idx = nonzero_gs_indices[nonzero_index];
    const Ct &ct = accum.at(gs_idx);
    const word *moddown_ptr = nullptr;
    if (batched_moddown_destinations.empty()) {
      auto tmp_moddown_view = tmp_moddown.View(0);
      mod_switcher.ModDown(tmp_moddown_view, ct.AxConstView());
      moddown_ptr = tmp_moddown.data();
    } else {
      moddown_ptr = batched_moddown_destinations[nonzero_index];
    }
    const DvConstView<word> moddown_view(moddown_ptr, num_q * degree, 0);
    const auto &key = evk_map.GetRotationKey(gs_idx);
    context->MaybePromoteHotEvk(key, /*priority=*/true);
    ModUpOriginalSlices<word> original_slices;
    if (use_original_slices)
      original_slices = mod_switcher.ModUpForHoist(
          tmp_modup_view, moddown_view, stream);
    else
      mod_switcher.ModUp(tmp_modup_view, moddown_view);
    const bool seq_has_ax = key.HasResidentAx();
    bool use_tail = false;
    if constexpr (std::is_same_v<word, uint32_t>) {
      use_tail = can_fuse && beta <= 5 && gs_idx > 0 && gs_idx < degree / 2 &&
                 ((key.IsSeeded() && !seq_has_ax) || seq_has_ax);
    }
    if constexpr (std::is_same_v<word, uint32_t>) {
      if (use_tail) {
        const int offset = prime_offset / num_p;
        const int total = np.GetNumTotal() * degree;
        const dim3 block(256);
        const dim3 grid4((total + 4 * block.x - 1) / (4 * block.x));
        const dim3 grid8((total + 8 * block.x - 1) / (8 * block.x));
        if (key.IsSeeded() && !seq_has_ax) {
          kernel::GiantTailPack pack{};
          pack.count = beta - offset;
          pack.num_total = np.GetNumTotal();
          pack.prime_offset = prime_offset;
          pack.polynomial_offset = offset;
          pack.digit_offset = offset;
          pack.key_extra =
              (key.GetNP().GetNumQ() - prime_offset - num_q) * degree;
          pack.bx_packed_meta = key.BxPackedMetaPtr();
          pack.ct_bx = ct.BxConstView().data();
          pack.galois = context->param_.GetGaloisFactor(degree / 2 - gs_idx);
          for (int w = 0; w < 8; ++w) pack.seed.words[w] = key.Seed()[w];
          if (use_original_slices) {
            pack.original_slices = original_slices;
          }
          for (int digit = 0; digit < pack.count; ++digit) {
            pack.modup[digit] = tmp_modup[digit + offset].data();
            pack.key_b[digit] =
                key.IsBxPacked()
                    ? key.bx_packed_[digit + offset].data()
                    : (key.bx_[digit + offset].data() +
                       size_t(prime_offset) * degree);
          }
          auto launch_giant_seeded = [&](auto acc_tag, auto orig_tag) {
            constexpr bool kAcc = decltype(acc_tag)::value;
            constexpr bool kOrig = decltype(orig_tag)::value;
            if (pack.bx_packed_meta != nullptr) {
              kernel::GiantSeededPermuteAddKernel<kAcc, kOrig, true>
                  <<<grid8, block, 0, stream>>>(
                      final_accum.bx_.data(), final_accum.ax_.data(),
                      context->param_.GetPrimesPtr(np),
                      context->param_.GetInvPrimesPtr(np),
                      context->param_.GetMuPrimesPtr(np), num_q, pack.count,
                      pack);
            } else {
              kernel::GiantSeededPermuteAddKernel<kAcc, kOrig, false>
                  <<<grid8, block, 0, stream>>>(
                      final_accum.bx_.data(), final_accum.ax_.data(),
                      context->param_.GetPrimesPtr(np),
                      context->param_.GetInvPrimesPtr(np),
                      context->param_.GetMuPrimesPtr(np), num_q, pack.count,
                      pack);
            }
          };
          if (use_original_slices) {
            if (first) launch_giant_seeded(std::false_type{}, std::true_type{});
            else launch_giant_seeded(std::true_type{}, std::true_type{});
          } else if (first) {
            launch_giant_seeded(std::false_type{}, std::false_type{});
          } else {
            launch_giant_seeded(std::true_type{}, std::false_type{});
          }
        } else {
          kernel::GiantStoredTailPack pack{};
          pack.count = beta - offset;
          pack.num_q = num_q;
          pack.num_total = np.GetNumTotal();
          pack.prime_offset = prime_offset;
          pack.key_extra = key.BxConstView(0, prime_offset).QSize() -
                           num_q * degree;
          pack.ax_extra = pack.key_extra;
          pack.ct_bx = ct.BxConstView().data();
          pack.galois = context->param_.GetGaloisFactor(degree / 2 - gs_idx);
          if (use_original_slices) {
            pack.original_slices = original_slices;
            pack.digit_offset = offset;
            pack.use_original_slices = true;
          }
          for (int digit = 0; digit < pack.count; ++digit) {
            pack.modup[digit] = tmp_modup[digit + offset].data();
            pack.key_b[digit] = key.bx_[digit + offset].data() +
                                size_t(prime_offset) * degree;
            pack.key_a[digit] = key.ResidentAx()[digit + offset].data() +
                                size_t(prime_offset) * degree;
          }
          if (degree % 1024 == 0) {
            if (use_original_slices) {
              if (first)
                kernel::GiantHotPermuteAddKernel<false, true>
                    <<<grid8, block, 0, stream>>>(
                        final_accum.bx_.data(), final_accum.ax_.data(),
                        context->param_.GetPrimesPtr(np),
                        context->param_.GetInvPrimesPtr(np), num_q, pack.count,
                        pack);
              else
                kernel::GiantHotPermuteAddKernel<true, true>
                    <<<grid8, block, 0, stream>>>(
                        final_accum.bx_.data(), final_accum.ax_.data(),
                        context->param_.GetPrimesPtr(np),
                        context->param_.GetInvPrimesPtr(np), num_q, pack.count,
                        pack);
            } else if (first) {
              kernel::GiantHotPermuteAddKernel<false, false>
                  <<<grid8, block, 0, stream>>>(
                      final_accum.bx_.data(), final_accum.ax_.data(),
                      context->param_.GetPrimesPtr(np),
                      context->param_.GetInvPrimesPtr(np), num_q, pack.count,
                      pack);
            } else {
              kernel::GiantHotPermuteAddKernel<true, false>
                  <<<grid8, block, 0, stream>>>(
                      final_accum.bx_.data(), final_accum.ax_.data(),
                      context->param_.GetPrimesPtr(np),
                      context->param_.GetInvPrimesPtr(np), num_q, pack.count,
                      pack);
            }
          } else if (first) {
            kernel::GiantStoredPermuteAdd4<false><<<grid4, block, 0, stream>>>(
                final_accum.bx_.data(), final_accum.ax_.data(),
                context->param_.GetPrimesPtr(np),
                context->param_.GetInvPrimesPtr(np), pack);
          } else {
            kernel::GiantStoredPermuteAdd4<true><<<grid4, block, 0, stream>>>(
                final_accum.bx_.data(), final_accum.ax_.data(),
                context->param_.GetPrimesPtr(np),
                context->param_.GetInvPrimesPtr(np), pack);
          }
        }
        AssertTrue(cudaPeekAtLastError() == cudaSuccess,
                   "Giant fused tail launch failed");
      }
    }
    if (!use_tail) {
      if (first) {
        context->MultKeyNoModDown(
            final_accum, tmp_modup, ct, key,
            use_original_slices ? &original_slices : nullptr);
        context->Permute(final_accum, final_accum, gs_idx);
      } else {
        context->MultKeyNoModDown(
            tmp, tmp_modup, ct, key,
            use_original_slices ? &original_slices : nullptr);
        context->Permute(tmp, tmp, gs_idx);
        context->Add(final_accum, final_accum, tmp);
      }
    }
    if (!use_tail) {
      ct_bx_view.push_back({ct.BxConstView()});
      rot_indices.push_back(gs_idx);
    }
    first = false;
  }
  if (!rot_indices.empty()) {
    std::vector<DvView<word>> final_view = {final_accum.BxView()};
    ct_bx_view.push_back({final_accum.BxConstView()});
    context->elem_handler_.PermuteAccum(final_view, np, rot_indices, ct_bx_view);
  }
  EvaluateFinalModDown(context, res, final_accum, input_num_slots, input_scale);
}

template <typename word>
void HoistHandler<word>::Evaluate(ConstContextPtr<word> context, Ct &res,
                                  const Ct &input, const EvkMap<word> &evk_map,
                                  bool min_ks) const {
  if (!min_ks && !input.HasRx() && input.GetNP().num_aux_ == 0 &&
      compact_plaintexts_.empty() &&
      CanFuseBSGS(context->param_, input.GetNP())) {
    bool all_stored = true;
    bool all_seeded_dense = std::is_same_v<word, uint32_t> &&
                            (context->param_.degree_ % 1024 == 0);
    bool valid_rotations = true;
    for (int rotation : bs_indices_) {
      if (rotation == 0) continue;
      if (rotation < 0 || rotation >= context->param_.degree_ / 2) {
        valid_rotations = false;
        break;
      }
      const auto &key = evk_map.GetRotationKey(rotation);
      context->MaybePromoteHotEvk(key, /*priority=*/true);
      if (!key.HasResidentAx()) all_stored = false;
      // A partially promoted group can still regenerate every dense seed.
      if (!key.IsSeeded() || key.Seed() == nullptr || key.IsBxPacked())
        all_seeded_dense = false;
    }
    if (valid_rotations && (all_stored || all_seeded_dense)) {
      EvaluateFusedBSGS(context, res, input, evk_map);
      return;
    }
  }
  std::map<int, Ct> bs;
  EvaluateBabyStep(context, bs, input, evk_map, min_ks);
  EvaluateGiantStep(context, res, bs, evk_map, min_ks);
}

template <typename word>
void HoistHandler<word>::EvaluateBatch(ConstContextPtr<word> context,
                                       std::vector<Ct *> &res,
                                       const std::vector<const Ct *> &inputs,
                                       const EvkMap<word> &evk_map,
                                       bool min_ks) const {
  AssertTrue(res.size() == inputs.size(), "Hoist::EvaluateBatch size mismatch");
  const size_t B = inputs.size();
  if (B == 0) return;
  auto fallback = [&]() {
    for (size_t i = 0; i < B; ++i)
      Evaluate(context, *res[i], *inputs[i], evk_map, min_ks);
  };
  if constexpr (!std::is_same_v<word, uint32_t>) {
    fallback();
    return;
  } else {
    if (B < 2 || min_ks || !kOptimizeAutomorphism || !kFuseBSKeyMult ||
        !kFuseGSPAccum || context->param_.degree_ % 1024 != 0 ||
        (bs_indices_.size() == 1 && *bs_indices_.begin() == 0) ||
        !bs_indices_.count(0) || bs_indices_.size() > 16 ||
        gs_indices_.size() > 16 || bs_indices_.size() > (1u << max_log_bs_)) {
      fallback();
      return;
    }

    const NPInfo input_np = inputs[0]->GetNP();
    const double input_scale = inputs[0]->GetScale();
    const int input_num_slots = inputs[0]->GetNumSlots();
    const int num_q = input_np.GetNumQ();
    const int num_p = context->param_.alpha_;
    const int degree = context->param_.degree_;
    const int prime_offset = context->param_.GetMaxNumTer() - input_np.num_ter_;
    const int beta = DivCeil(num_q + prime_offset, num_p);
    const int num_accum_offset = prime_offset / num_p;
    const int num_accum = beta - num_accum_offset;
    if (input_np.num_aux_ != 0 || inputs[0]->HasRx() || num_accum < 1 ||
        num_accum > 5 || beta > 5) {
      fallback();
      return;
    }
    for (size_t i = 1; i < B; ++i) {
      if (!(inputs[i]->GetNP() == input_np) ||
          inputs[i]->GetScale() != input_scale ||
          inputs[i]->GetNumSlots() != input_num_slots || inputs[i]->HasRx()) {
        fallback();
        return;
      }
    }
    for (int rot : bs_indices_) {
      if (rot != 0 && (rot < 0 || rot >= degree / 2)) {
        fallback();
        return;
      }
    }
    for (int gs : gs_indices_) {
      if (gs != 0 && (gs < 0 || gs >= degree / 2)) {
        fallback();
        return;
      }
    }
    const bool use_original_slices = CanUseHoistOriginalSlices<word>(
        pt_level_, beta, prime_offset, num_p, degree, true);
    if (!use_original_slices) {
      fallback();
      return;
    }

    // An explicit width of one keeps the single-CT fused reference path.
    // Only enable automatic tiling for layouts supported by split-V.
    const bool fuse_batch = compact_plaintexts_.empty() &&
                            CanFuseBSGS(context->param_, input_np) &&
                            (gs_indices_.size() == 1 || gs_indices_.size() == 2 ||
                             gs_indices_.size() == 4);
    const size_t min_bs_ax_elems =
        static_cast<size_t>(prime_offset + num_q + num_p) * degree;
    const size_t l2_bytes = fuse_batch ? context->BootHoistL2Bytes() : 0;
    bool stored = num_accum == 2 || num_accum == 4;
    bool seeded = true;
    if (fuse_batch) {
      for (int rot : bs_indices_) {
        if (rot == 0) continue;
        const auto &key = evk_map.GetRotationKey(rot);
        context->MaybePromoteHotEvk(key, /*priority=*/true);
        stored &= key.HasHoistAx(beta, min_bs_ax_elems);
        seeded &= key.IsSeeded() && key.Seed() != nullptr && !key.IsBxPacked();
      }
      if (!stored && !seeded) {
        fallback();
        return;
      }
    } else if (gs_indices_.size() == 1 && gs_indices_.front() == 0) {
      fallback();
      return;
    }
    const char *tile = std::getenv(pt_level_ >= 20
                                      ? "CHEDDAR_BOOT_HOIST_BATCH_CTS"
                                      : "CHEDDAR_BOOT_HOIST_BATCH_STC");
    const int max_tile = tile && *tile
                             ? std::atoi(tile)
                             : (fuse_batch ? (stored ? 8 : 4) : 1);
    if (max_tile != 2 && max_tile != 4 && max_tile != 8) {
      fallback();
      return;
    }

    const cudaStream_t stream = ActiveStream();
    auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);
    const NPInfo q_p_np(input_np.num_main_, input_np.num_ter_, num_p);
    const NPInfo next_np_raw = context->param_.LevelToNP(pt_level_ - 1);
    const NPInfo next_np(next_np_raw.num_main_, next_np_raw.num_ter_, 0);
    const int num_primes = q_p_np.GetNumTotal();
    const uint32_t *primes = context->param_.GetPrimesPtr(q_p_np);
    const int32_t *inv_primes = context->param_.GetInvPrimesPtr(q_p_np);
    const uint64_t *mu_primes = context->param_.GetMuPrimesPtr(q_p_np);
    DvConstView<word> p_prod_view(context->p_prod_.data() + prime_offset, num_q);

    std::vector<int> bs_rotations;
    for (int rot : bs_indices_) {
      if (rot != 0) bs_rotations.push_back(rot);
    }
    const int num_bs = static_cast<int>(bs_indices_.size());
    const int num_gs = static_cast<int>(gs_indices_.size());
    std::vector<int> nonzero_gs;
    for (int gs : gs_indices_) {
      if (gs != 0) nonzero_gs.push_back(gs);
    }
    const bool gs_idx_0_exists = (hoist_pt_map_.count(0) != 0);
    int out_num_slots = input_num_slots;
    for (const auto &[_, pt_map] : hoist_pt_map_) {
      for (const auto &[__, pt] : pt_map) {
        out_num_slots = Max(out_num_slots, pt.GetNumSlots());
      }
    }
    const double out_scale =
        pt_scale_ * input_scale / context->param_.GetRescalePrimeProd(pt_level_);

    auto run_chunk = [&](size_t base, auto batch_tag) {
      constexpr int kBatch = decltype(batch_tag)::value;
      constexpr int kWarps = (kBatch == 4 ? 2 : 4);
      constexpr int kThreads = kWarps * 32;
      const int bs_blocks = num_primes * degree / (kThreads * 8);
      const size_t bs_smem =
          static_cast<size_t>(kWarps) * static_cast<size_t>(kBatch) * 512u *
          sizeof(uint32_t);

      // 1. Batched ModUp for baby steps.
      std::vector<std::vector<Dv>> tmp_modup(kBatch);
      std::vector<std::vector<DvView<word>>> tmp_modup_views(kBatch);
      std::vector<DvConstView<word>> src_ax_views;
      src_ax_views.reserve(kBatch);
      for (int b = 0; b < kBatch; ++b) {
        tmp_modup[b].reserve(beta);
        tmp_modup_views[b].reserve(beta);
        for (int d = 0; d < beta; ++d) {
          tmp_modup[b].emplace_back((num_q + num_p) * degree);
          tmp_modup_views[b].push_back(tmp_modup[b].back().View(num_p * degree));
        }
        src_ax_views.push_back(inputs[base + b]->AxConstView());
      }
      std::vector<ModUpOriginalSlices<word>> slices;
      mod_switcher.ModUpForHoistBatch(tmp_modup_views, src_ax_views, slices,
                                      stream, l2_bytes);

      // 2. Allocate baby-step maps + baby[0] PseudoModUpZeroExtend only for
      //    the unfused fallback path; fused BSGS multiplies p_prod on the fly.
      std::vector<std::map<int, Ct>> bs;
      if (!fuse_batch) {
        bs.resize(kBatch);
        for (int b = 0; b < kBatch; ++b) {
          const Ct &in_ct = *inputs[base + b];
          Ct &b0 = bs[b].try_emplace(0, q_p_np).first->second;
          b0.SetScale(input_scale);
          b0.SetNumSlots(input_num_slots);
          auto b0_views = b0.ViewVector();
          context->elem_handler_.PseudoModUpZeroExtend(
              b0_views, q_p_np, in_ct.ConstViewVector(0, true), p_prod_view);
          for (int rot : bs_rotations) {
            Ct &r_ct = bs[b].try_emplace(rot, q_p_np).first->second;
            r_ct.SetScale(input_scale);
            r_ct.SetNumSlots(input_num_slots);
          }
        }
      }

      std::vector<std::map<int, Ct>> accum(kBatch);
      const Pt &first_pt = hoist_pt_map_.at(gs_indices_.front()).begin()->second;
      const double gs_scale = input_scale * first_pt.GetScale();
      auto allocate_accum = [&] {
        for (auto &by_gs : accum) {
          for (int gs_idx : gs_indices_) {
            Ct &a = by_gs.try_emplace(gs_idx, q_p_np).first->second;
            a.SetScale(gs_scale);
            a.SetNumSlots(out_num_slots);
          }
        }
      };
      // The fused path produces the GS accumulators directly. No rotated
      // baby ciphertexts are materialized or read back from global memory.
      if (fuse_batch) {
        allocate_accum();
        kernel::BSGSBatchPack<kBatch> pack{};
        pack.log_stride = plaintext_log_stride_;
        pack.num_bs = num_bs;
        pack.num_gs = num_gs;
        pack.num_accum = num_accum;
        pack.num_q = num_q;
        pack.num_total = num_primes;
        pack.prime_offset = prime_offset;
        pack.digit_offset = num_accum_offset;
        pack.p_prod = p_prod_view.data();
        pack.orig_beta = (slices[0].original != nullptr) ? slices[0].beta : 0;
        for (int d = 0; d < 8; ++d) {
          pack.orig_start[d] = slices[0].start[d];
          pack.orig_end[d] = slices[0].end[d];
        }
        for (int c = 0; c < kBatch; ++c) {
          auto &io = pack.ct[c];
          const Ct &in_ct = *inputs[base + c];
          io.baby0_b = io.pseudo_b = in_ct.bx_.data();
          io.baby0_a = in_ct.ax_.data();
          io.original = slices[c].original;
          for (int k = 0; k < num_accum; ++k)
            io.modup[k] = tmp_modup[c][num_accum_offset + k].data();
          for (int g = 0; g < num_gs; ++g) {
            Ct &out = accum[c].at(gs_indices_[g]);
            io.dst_b[g] = out.bx_.data();
            io.dst_a[g] = out.ax_.data();
          }
        }
        FillSeededBSGS(pack, context->param_, evk_map, bs_indices_,
                       gs_indices_, hoist_pt_map_);
        if (stored) {
          FillStoredAx(pack, evk_map, bs_indices_, degree);
          kernel::LaunchStoredBatch(pack, primes, inv_primes, num_primes * degree, stream);
        } else if constexpr (kBatch <= 4) {
          auto launch = [&](auto gs_tag) {
            constexpr int kGS = decltype(gs_tag)::value;
            if (num_accum == 2)
              kernel::BSGSFusedSeededBatchKernel<kGS, kBatch, 2>
                  <<<num_primes * degree / 256, 128, 0, stream>>>(
                      pack, primes, inv_primes, mu_primes);
            else if (num_accum == 4)
              kernel::BSGSFusedSeededBatchKernel<kGS, kBatch, 4>
                  <<<num_primes * degree / 256, 128, 0, stream>>>(
                      pack, primes, inv_primes, mu_primes);
            else
              kernel::BSGSFusedSeededBatchKernel<kGS, kBatch, 0>
                  <<<num_primes * degree / 256, 128, 0, stream>>>(
                      pack, primes, inv_primes, mu_primes);
          };
          if (num_gs == 1) launch(std::integral_constant<int, 1>{});
          else if (num_gs == 2) launch(std::integral_constant<int, 2>{});
          else launch(std::integral_constant<int, 4>{});
        }
        AssertTrue(cudaPeekAtLastError() == cudaSuccess,
                   "Batched fused BSGS launch failed");
        tmp_modup_views.clear();
        tmp_modup.clear();
        slices.clear();
      } else if constexpr (kBatch <= 4) {
        // 3. Batched baby-step key-switch for unfused transforms.
        kernel::SeededBSBatchPack<kBatch> base_bs_pack{};
        base_bs_pack.digit_offset = num_accum_offset;
        base_bs_pack.prime_offset = prime_offset;
        for (int b = 0; b < kBatch; ++b) {
          base_bs_pack.pseudo_b[b] = bs[b].at(0).bx_.data();
          base_bs_pack.original_slices[b] = slices[b];
          for (int j = 0; j < num_accum; ++j)
            base_bs_pack.modup[b][j] = tmp_modup[b][j + num_accum_offset].data();
        }
        const int total_bs_rots = static_cast<int>(bs_rotations.size());
        for (int rot_off = 0; rot_off < total_bs_rots; rot_off += 8) {
          const int batch_rots = std::min(8, total_bs_rots - rot_off);
          kernel::SeededBSBatchPack<kBatch> pack = base_bs_pack;
          for (int k = 0; k < batch_rots; ++k) {
            const int rot = bs_rotations[rot_off + k];
            const Evk &rkey = evk_map.GetRotationKey(rot);
            context->MaybePromoteHotEvk(rkey, /*priority=*/true);
            const bool has_ax = rkey.HasResidentAx();
            pack.key_extra[k] =
                (rkey.GetNP().GetNumQ() - prime_offset - num_q) * degree;
            pack.galois[k] = context->param_.GetGaloisFactor(degree / 2 - rot);
            pack.bx_packed_meta[k] = has_ax ? nullptr : rkey.BxPackedMetaPtr();
            if (!has_ax && rkey.IsSeeded() && rkey.Seed() != nullptr) {
              for (int w = 0; w < 8; ++w) pack.seeds[k][w] = rkey.Seed()[w];
            }
            for (int j = 0; j < num_accum; ++j) {
              pack.key_b[k][j] =
                  (!has_ax && rkey.IsBxPacked())
                      ? rkey.bx_packed_[j + num_accum_offset].data()
                      : (rkey.bx_[j + num_accum_offset].data() +
                         static_cast<size_t>(prime_offset) * degree);
              pack.key_a[k][j] =
                  has_ax ? (rkey.ResidentAx()[j + num_accum_offset].data() +
                            static_cast<size_t>(prime_offset) * degree)
                         : nullptr;
            }
            for (int b = 0; b < kBatch; ++b) {
              pack.dst_bx[b][k] = bs[b].at(rot).bx_.data();
              pack.dst_ax[b][k] = bs[b].at(rot).ax_.data();
            }
          }
          auto launch_bs = [&](auto pad_tag) {
            constexpr int kPad = decltype(pad_tag)::value;
            kernel::BSSeededBatchKernel<kBatch, kPad, true, kWarps>
                <<<bs_blocks, kThreads, bs_smem, stream>>>(
                    num_accum, batch_rots, primes, inv_primes, mu_primes, num_q,
                    pack);
          };
          if (num_accum == 1) launch_bs(std::integral_constant<int, 1>{});
          else if (num_accum <= 2) launch_bs(std::integral_constant<int, 2>{});
          else if (num_accum <= 4) launch_bs(std::integral_constant<int, 4>{});
          else launch_bs(std::integral_constant<int, 5>{});
        }

        // Release ModUp scratch before the giant steps.
        tmp_modup_views.clear();
        tmp_modup.clear();
        slices.clear();

        // 4. Batched GS plaintext multiplication and accumulation.
        allocate_accum();
        auto launch_gs_chunk = [&](auto bs_pad_tag) {
          constexpr int kMaxBs = decltype(bs_pad_tag)::value;
          constexpr int kMaxGs = 8;
          const dim3 gs_block(128);
          const dim3 gs_grid((num_primes * degree + gs_block.x - 1) / gs_block.x,
                             1, kBatch);
          for (int gs_off = 0; gs_off < num_gs; gs_off += kMaxGs) {
            const int gs_chunk = std::min(kMaxGs, num_gs - gs_off);
            kernel::GSInlineBatchPointers<word, kBatch, kMaxBs, kMaxGs> ptrs{};
            int b_idx = 0;
            for (int bs_idx : bs_indices_) {
              for (int b = 0; b < kBatch; ++b) {
                ptrs.bx[b][b_idx] = bs[b].at(bs_idx).bx_.data();
                ptrs.ax[b][b_idx] = bs[b].at(bs_idx).ax_.data();
              }
              ++b_idx;
            }
            for (int k = 0; k < gs_chunk; ++k) {
              const int gs_idx = gs_indices_[gs_off + k];
              const auto &pt_map = hoist_pt_map_.at(gs_idx);
              int j = 0;
              for (int bs_idx : bs_indices_) {
                const int entry = k * num_bs + j;
                if (plaintext_log_stride_ > 0) {
                  auto it = pt_map.find(bs_idx);
                  ptrs.mx[entry] = (it == pt_map.end()) ? nullptr : it->second.mx_.data();
                  ptrs.mx_shifts[entry] = static_cast<uint8_t>(plaintext_log_stride_);
                } else {
                  const auto compact = compact_plaintexts_.find({gs_idx, bs_idx});
                  if (compact != compact_plaintexts_.end()) {
                    ptrs.mx[entry] = compact->second.values.data();
                    ptrs.mx_shifts[entry] = static_cast<uint8_t>(compact->second.shift);
                  } else {
                    auto it = pt_map.find(bs_idx);
                    ptrs.mx[entry] = (it == pt_map.end()) ? nullptr : it->second.mx_.data();
                    ptrs.mx_shifts[entry] = 0;
                  }
                }
                ++j;
              }
              for (int b = 0; b < kBatch; ++b) {
                ptrs.dst_bx[b][k] = accum[b].at(gs_idx).bx_.data();
                ptrs.dst_ax[b][k] = accum[b].at(gs_idx).ax_.data();
              }
            }
            kernel::GSFusedPipelineBatchKernel<word, kBatch, kMaxBs, 1, 2, kMaxGs>
                <<<gs_grid, gs_block, 0, stream>>>(ptrs, num_bs, gs_chunk, primes,
                                                   inv_primes);
          }
        };
        if (num_bs <= 8) {
          launch_gs_chunk(std::integral_constant<int, 8>{});
        } else {
          launch_gs_chunk(std::integral_constant<int, 16>{});
        }

      }

      // Free baby steps before giant-step ModDown/ModUp.
      bs.clear();

      // 5. Batched giant-step ModDown + ModUp + GiantSeededBatchPermuteAddKernel.
      std::vector<Ct> final_accum_storage;
      std::vector<Ct *> final_accum(kBatch, nullptr);
      if (gs_idx_0_exists) {
        for (int b = 0; b < kBatch; ++b) final_accum[b] = &accum[b].at(0);
      } else {
        final_accum_storage.resize(kBatch);
        for (int b = 0; b < kBatch; ++b) {
          final_accum_storage[b].ModifyNP(q_p_np);
          final_accum_storage[b].SetScale(gs_scale);
          final_accum_storage[b].SetNumSlots(out_num_slots);
          final_accum[b] = &final_accum_storage[b];
        }
      }

      if (!nonzero_gs.empty()) {
        const size_t n_nz = nonzero_gs.size();
        const size_t total_md = n_nz * static_cast<size_t>(kBatch);
        Dv batched_md(total_md * static_cast<size_t>(num_q) * degree);
        std::vector<word *> md_dst(total_md);
        std::vector<const word *> md_src(total_md);
        for (size_t gi = 0; gi < n_nz; ++gi) {
          const int gs_idx = nonzero_gs[gi];
          for (int b = 0; b < kBatch; ++b) {
            const size_t idx = gi * kBatch + b;
            md_dst[idx] = batched_md.data() + idx * static_cast<size_t>(num_q) * degree;
            md_src[idx] = accum[b].at(gs_idx).ax_.data();
          }
        }
        mod_switcher.ModDownBatch(md_dst.data(), md_src.data(),
                                  static_cast<int>(total_md), stream, l2_bytes);

        std::vector<std::vector<Dv>> gs_modup(kBatch);
        std::vector<std::vector<DvView<word>>> gs_modup_views(kBatch);
        for (int b = 0; b < kBatch; ++b) {
          gs_modup[b].reserve(beta);
          gs_modup_views[b].reserve(beta);
          for (int d = 0; d < beta; ++d) {
            gs_modup[b].emplace_back((num_q + num_p) * degree);
            gs_modup_views[b].push_back(gs_modup[b].back().View(num_p * degree));
          }
        }

        bool first_gs = !gs_idx_0_exists;
        for (size_t gi = 0; gi < n_nz; ++gi) {
          const int gs_idx = nonzero_gs[gi];
          std::vector<DvConstView<word>> md_views;
          md_views.reserve(kBatch);
          for (int b = 0; b < kBatch; ++b) {
            md_views.emplace_back(md_dst[gi * kBatch + b], num_q * degree, 0);
          }
          std::vector<ModUpOriginalSlices<word>> gs_slices;
          mod_switcher.ModUpForHoistBatch(gs_modup_views, md_views, gs_slices,
                                          stream, l2_bytes);

          const Evk &gkey = evk_map.GetRotationKey(gs_idx);
          context->MaybePromoteHotEvk(gkey, /*priority=*/true);
          // Support both full resident ax and compact Q-prefix/P-tail boot_ax_
          // via separate ax_extra offset.
          const size_t min_g_ax_elems =
              static_cast<size_t>(prime_offset + num_primes) * degree;
          const bool has_ax = gkey.HasHoistAx(beta, min_g_ax_elems);
          if (has_ax && (num_accum == 2 || num_accum == 4)) {
            kernel::GiantSeededBatchPack<kBatch> gpack{};
            gpack.count = num_accum;
            gpack.num_total = num_primes;
            gpack.prime_offset = prime_offset;
            gpack.polynomial_offset = num_accum_offset;
            gpack.digit_offset = num_accum_offset;
            gpack.key_extra =
                (gkey.GetNP().GetNumQ() - prime_offset - num_q) * degree;
            gpack.ax_extra =
                static_cast<int>(gkey.HoistAx().front().size()) -
                static_cast<int>(min_g_ax_elems);
            gpack.galois = context->param_.GetGaloisFactor(degree / 2 - gs_idx);
            gpack.orig_beta = gs_slices[0].beta;
            for (int d = 0; d < 8; ++d) {
              gpack.orig_start[d] = gs_slices[0].start[d];
              gpack.orig_end[d] = gs_slices[0].end[d];
            }
            for (int d = 0; d < num_accum; ++d) {
              gpack.key_b[d] = gkey.bx_[d + num_accum_offset].data() +
                               static_cast<size_t>(prime_offset) * degree;
              gpack.key_a[d] = gkey.HoistAx()[d + num_accum_offset].data() +
                               static_cast<size_t>(prime_offset) * degree;
            }
            for (int b = 0; b < kBatch; ++b) {
              gpack.ct_bx[b] = accum[b].at(gs_idx).bx_.data();
              gpack.dst_b[b] = final_accum[b]->bx_.data();
              gpack.dst_a[b] = final_accum[b]->ax_.data();
              gpack.orig_ptr[b] = gs_slices[b].original;
              for (int d = 0; d < num_accum; ++d)
                gpack.modup[b][d] = gs_modup[b][d + num_accum_offset].data();
            }
            const int blocks = num_primes * degree / 128;
            if (first_gs) {
              if (num_accum == 2)
                kernel::GiantStoredBatchPermuteAddKernel<kBatch, 2, false>
                    <<<blocks, 128, 0, stream>>>(primes, inv_primes, num_q, gpack);
              else
                kernel::GiantStoredBatchPermuteAddKernel<kBatch, 4, false>
                    <<<blocks, 128, 0, stream>>>(primes, inv_primes, num_q, gpack);
            } else {
              if (num_accum == 2)
                kernel::GiantStoredBatchPermuteAddKernel<kBatch, 2, true>
                    <<<blocks, 128, 0, stream>>>(primes, inv_primes, num_q, gpack);
              else
                kernel::GiantStoredBatchPermuteAddKernel<kBatch, 4, true>
                    <<<blocks, 128, 0, stream>>>(primes, inv_primes, num_q, gpack);
            }
          } else {
            // For kBatch == 8, split uncached seeded giant steps into two
            // 4-CT launches so SMEM stays at 32 KiB.
            constexpr int kSub = (kBatch == 8 ? 4 : kBatch);
            constexpr int kSubWarps = (kSub == 4 ? 2 : 4);
            constexpr int kSubThreads = kSubWarps * 32;
            const int sub_blocks = num_primes * degree / (kSubThreads * 8);
            const size_t sub_smem =
                static_cast<size_t>(kSubWarps) * static_cast<size_t>(kSub) *
                512u * sizeof(uint32_t);
            for (int off = 0; off < kBatch; off += kSub) {
              kernel::GiantSeededBatchPack<kSub> gpack{};
              gpack.count = num_accum;
              gpack.num_total = num_primes;
              gpack.prime_offset = prime_offset;
              gpack.polynomial_offset = num_accum_offset;
              gpack.digit_offset = num_accum_offset;
              gpack.key_extra =
                  (gkey.GetNP().GetNumQ() - prime_offset - num_q) * degree;
              gpack.ax_extra = 0;
              gpack.bx_packed_meta = has_ax ? nullptr : gkey.BxPackedMetaPtr();
              gpack.galois = context->param_.GetGaloisFactor(degree / 2 - gs_idx);
              if (!has_ax && gkey.IsSeeded() && gkey.Seed() != nullptr) {
                for (int w = 0; w < 8; ++w) gpack.seed.words[w] = gkey.Seed()[w];
              }
              gpack.orig_beta = gs_slices[off].beta;
              for (int d = 0; d < 8; ++d) {
                gpack.orig_start[d] = gs_slices[off].start[d];
                gpack.orig_end[d] = gs_slices[off].end[d];
              }
              for (int d = 0; d < num_accum; ++d) {
                gpack.key_b[d] =
                    (!has_ax && gkey.IsBxPacked())
                        ? gkey.bx_packed_[d + num_accum_offset].data()
                        : (gkey.bx_[d + num_accum_offset].data() +
                           static_cast<size_t>(prime_offset) * degree);
                gpack.key_a[d] =
                    has_ax ? (gkey.HoistAx()[d + num_accum_offset].data() +
                              static_cast<size_t>(prime_offset) * degree)
                           : nullptr;
              }
              for (int b = 0; b < kSub; ++b) {
                gpack.ct_bx[b] = accum[off + b].at(gs_idx).bx_.data();
                gpack.dst_b[b] = final_accum[off + b]->bx_.data();
                gpack.dst_a[b] = final_accum[off + b]->ax_.data();
                gpack.orig_ptr[b] = gs_slices[off + b].original;
                for (int d = 0; d < num_accum; ++d)
                  gpack.modup[b][d] =
                      gs_modup[off + b][d + num_accum_offset].data();
              }
              if (first_gs) {
                kernel::GiantSeededBatchPermuteAddKernel<kSub, false, true, kSubWarps>
                    <<<sub_blocks, kSubThreads, sub_smem, stream>>>(
                        primes, inv_primes, mu_primes, num_q, gpack);
              } else {
                kernel::GiantSeededBatchPermuteAddKernel<kSub, true, true, kSubWarps>
                    <<<sub_blocks, kSubThreads, sub_smem, stream>>>(
                        primes, inv_primes, mu_primes, num_q, gpack);
              }
            }
          }
          first_gs = false;
        }
      }

      // 6. Batched final ModDown + Rescale across all kBatch CTs.
      std::vector<DvView<word>> out_views;
      std::vector<word *> out_ptrs;
      std::vector<const word *> src_ptrs;
      out_views.reserve(2 * kBatch);
      out_ptrs.reserve(2 * kBatch);
      src_ptrs.reserve(2 * kBatch);
      for (int b = 0; b < kBatch; ++b) {
        Ct *dst_ct = res[base + b];
        dst_ct->RemoveRx();
        dst_ct->ModifyNP(next_np);
        dst_ct->SetNumSlots(out_num_slots);
        dst_ct->SetScale(out_scale);
        auto bx = dst_ct->BxView();
        auto ax = dst_ct->AxView();
        out_views.push_back(bx);
        out_views.push_back(ax);
        out_ptrs.push_back(bx.data());
        out_ptrs.push_back(ax.data());
        src_ptrs.push_back(final_accum[b]->BxConstView().data());
        src_ptrs.push_back(final_accum[b]->AxConstView().data());
      }
      mod_switcher.ModDownAndRescaleBatch(
          out_views.data(), out_ptrs.data(), src_ptrs.data(), nullptr, nullptr,
          2 * kBatch, q_p_np, stream, l2_bytes);
    };

    size_t base = 0;
    if (max_tile >= 8 && fuse_batch && stored &&
        !(num_gs == 4 && num_accum == 4)) {
      for (; base + 8 <= B; base += 8)
        run_chunk(base, std::integral_constant<int, 8>{});
    }
    if (max_tile >= 4) {
      for (; base + 4 <= B; base += 4)
        run_chunk(base, std::integral_constant<int, 4>{});
    }
    for (; base + 2 <= B; base += 2)
      run_chunk(base, std::integral_constant<int, 2>{});
    if (base < B) {
      Evaluate(context, *res[base], *inputs[base], evk_map, min_ks);
    }
  }
}

template <typename word>
void HoistHandler<word>::EvaluateBabyStep(ConstContextPtr<word> context,
                                          std::map<int, Ct> &bs,
                                          const Ct &input,
                                          const EvkMap<word> &evk_map,
                                          bool min_ks) const {
  NPInfo input_np = input.GetNP();
  int num_main_primes = input_np.num_main_;
  int num_ter_primes = input_np.num_ter_;
  int num_q_primes = input_np.GetNumQ();
  int num_p_primes = context->param_.alpha_;
  int prime_offset = context->param_.GetMaxNumTer() - input_np.num_ter_;
  int beta = DivCeil(num_q_primes + prime_offset, num_p_primes);
  int degree = context->param_.degree_;
  AssertTrue(num_q_primes == context->param_.LevelToNP(pt_level_).GetNumQ(),
             "Hoist: input level mismatch");
  AssertTrue(input.GetNP().num_aux_ == 0, "Hoist: input should be mod-down");
  AssertFalse(input.HasRx(), "Hoist: input should be relinearized");

  if (bs_indices_.size() == 1 && *bs_indices_.begin() == 0) {
    bs.try_emplace(0, NPInfo(num_main_primes, num_ter_primes, 0));
    context->Copy(bs[0], input);
    return;
  }

  if (min_ks) {
    EvaluateMinKSBabyStep(context, bs, input, evk_map);
    return;
  }

  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  // hoisted evaluation
  AssertTrue(bs.empty(), "Hoist: bs should be empty");

  // 1. ModUp
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;
  for (int i = 0; i < beta; i++) {
    tmp_modup.emplace_back((num_q_primes + num_p_primes) * degree);
    tmp_modup_view.push_back(tmp_modup[i].View(num_p_primes * degree));
  }
  ModUpOriginalSlices<word> original_slices;
  const bool use_original_slices = CanUseHoistOriginalSlices<word>(
      pt_level_, beta, prime_offset, num_p_primes, degree, true);
  if (use_original_slices)
    original_slices = mod_switcher.ModUpForHoist(
        tmp_modup_view, input.AxConstView(), cudaStreamLegacy);
  else
    mod_switcher.ModUp(tmp_modup_view, input.AxConstView());

  // 2. Baby-step rotations
  Dv *input_bx_pseudo_modup;

  DvConstView<word> p_prod_view(context->p_prod_.data() + prime_offset,
                                num_q_primes);
  Dv pseudo_modup_tmp;

  NPInfo modup_np(num_main_primes, num_ter_primes, num_p_primes);

  // Special handling for bs_idx = 0 case (fused PseudoModUp + ZeroExtend:
  // 6 GPU ops + 2 reallocs -> 1 vectorized launch).
  if (bs_indices_.find(0) == bs_indices_.end()) {
    pseudo_modup_tmp.resize((num_q_primes + num_p_primes) * degree);
    std::vector<DvView<word>> dst_v{
        pseudo_modup_tmp.View(num_p_primes * degree)};
    context->elem_handler_.PseudoModUpZeroExtend(
        dst_v, modup_np, {input.BxConstView()}, p_prod_view);
    input_bx_pseudo_modup = &pseudo_modup_tmp;
  } else {
    bs.try_emplace(0, modup_np);
    bs[0].SetScale(input.GetScale());
    bs[0].SetNumSlots(input.GetNumSlots());
    auto bs_0_views = bs[0].ViewVector();
    context->elem_handler_.PseudoModUpZeroExtend(
        bs_0_views, modup_np, input.ConstViewVector(0, true), p_prod_view);
    input_bx_pseudo_modup = &(bs[0].bx_);
  }

  // We can fuse KeyMult, MAC, and Automorphism together for better performance,
  // it reduces the number of global memory reads/writes for the intermediate
  // results and ModUp(a).
  bool can_fuse_bs = beta <= (1 << max_log_beta_);
  if (kFuseBSKeyMult && can_fuse_bs) {
    std::vector<int> rotations;
    for (const auto &bs_idx : bs_indices_) {
      if (bs_idx != 0) {
        bs.try_emplace(bs_idx, modup_np);
        rotations.push_back(bs_idx);
      }
    }
    BSFusedKeyMult(context, bs, tmp_modup, input, evk_map, rotations,
                   *input_bx_pseudo_modup,
                   use_original_slices ? &original_slices : nullptr);
  } else {
    Ct tmp(modup_np);

    for (const auto &bs_idx : bs_indices_) {
      if (bs_idx != 0) {
        const auto &key = evk_map.GetRotationKey(bs_idx);
        bs.try_emplace(bs_idx, modup_np);

        // KeyMult
        context->MultKeyNoModDown(
            tmp, tmp_modup, input, key,
            use_original_slices ? &original_slices : nullptr);
        DvView<word> tmp_bx_q_view(tmp.bx_.data(), num_q_primes * degree, 0);
        std::vector<DvView<word>> tmp_bx_view = {tmp_bx_q_view};
        std::vector<DvConstView<word>> tmp_bx_const_view = {tmp_bx_q_view};
        std::vector<DvConstView<word>> input_bx_pseudo_modup_view = {
            DvConstView<word>((*input_bx_pseudo_modup).data(),
                              num_q_primes * degree, 0)};
        // MAC
        context->elem_handler_.Add(tmp_bx_view, input_np, tmp_bx_const_view,
                                   {(*input_bx_pseudo_modup).ConstView()});
        // Automorphism
        context->Permute(bs[bs_idx], tmp, bs_idx);
      }
    }
  }
}

// 3. Giant-step accumulation and rotations

template <typename word>
void HoistHandler<word>::EvaluateGiantStep(ConstContextPtr<word> context,
                                           Ct &res, const std::map<int, Ct> &bs,
                                           const EvkMap<word> &evk_map,
                                           bool min_ks) const {
  AssertFalse(bs.empty(), "Hoist: bs should not be empty");
  const Ct &ref_ct = bs.begin()->second;
  NPInfo ref_np = ref_ct.GetNP();
  int num_aux_primes = context->param_.alpha_;
  NPInfo q_prime_np(ref_np.num_main_, ref_np.num_ter_, 0);
  NPInfo q_p_prime_np(ref_np.num_main_, ref_np.num_ter_, num_aux_primes);
  int prime_offset = context->param_.GetMaxNumTer() - ref_np.num_ter_;
  int num_q_primes = ref_np.GetNumQ();
  int padded_num_q_primes = num_q_primes + prime_offset;
  int beta = DivCeil(padded_num_q_primes, num_aux_primes);
  int input_num_slots = ref_ct.GetNumSlots();
  double input_scale = ref_ct.GetScale();
  int degree = context->param_.degree_;
  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  // when only gs indices exits
  if (bs_indices_.size() == 1 && *bs_indices_.begin() == 0) {
    AssertFalse(min_ks, "Hoist: min_ks should be false for bs == 1 case");
    const Ct &ct = bs.begin()->second;
    std::vector<Dv> ax_modup;
    std::vector<DvView<word>> ax_modup_view;
    for (int i = 0; i < beta; i++) {
      ax_modup.emplace_back((num_q_primes + num_aux_primes) * degree);
      ax_modup_view.push_back(ax_modup[i].View(num_aux_primes * degree));
    }
    ModUpOriginalSlices<word> ax_slices;
    const bool use_ax_slices = CanUseHoistOriginalSlices<word>(
        pt_level_, beta, prime_offset, num_aux_primes, degree, true);
    if (use_ax_slices)
      ax_slices = mod_switcher.ModUpForHoist(ax_modup_view, ct.AxConstView(),
                                             cudaStreamLegacy);
    else
      mod_switcher.ModUp(ax_modup_view, ct.AxConstView());
    std::map<int, Ct> pt_mult;

    Dv *bx_pseudo = nullptr;
    Dv bx_pseudo_tmp;
    DvConstView<word> p_prod_view(context->p_prod_.data() + prime_offset,
                                  num_q_primes);
    if (hoist_pt_map_.find(0) == hoist_pt_map_.end()) {
      bx_pseudo_tmp.resize(num_q_primes * degree);
      DvConstView<word> ct_bx_view(ct.bx_.data(), num_q_primes * degree, 0);
      DvView<word> bx_pseudo_tmp_view = bx_pseudo_tmp.View();
      mod_switcher.PseudoModUp(bx_pseudo_tmp_view, ct_bx_view, p_prod_view);
      bx_pseudo = &bx_pseudo_tmp;
    }

    std::vector<std::vector<DvConstView<word>>> ct_bx_ax_view;
    std::vector<int> rot_indices;

    Ct final_accum;
    bool inplace = false;
    for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
      const auto &pt = pt_map.begin()->second;

      if (gs_idx == 0) {
        AssertFalse(inplace, "Hoist: inplace should be false for gs_idx == 0");
        pt_mult.try_emplace(0, q_p_prime_np);
        auto pt0_views = pt_mult.at(0).ViewVector();
        DvConstView<word> ct_bx_view(ct.bx_.data(), num_q_primes * degree, 0);
        DvConstView<word> ct_ax_view(ct.ax_.data(), num_q_primes * degree, 0);
        context->elem_handler_.PseudoModUpZeroExtend(
            pt0_views, q_p_prime_np, {ct_bx_view, ct_ax_view}, p_prod_view);
        bx_pseudo = &pt_mult.at(0).bx_;
        MultPlaintext(context, final_accum, pt_mult.at(0), pt);

        inplace = true;
        continue;
      }

      const auto &key = evk_map.GetRotationKey(gs_idx);

      pt_mult.try_emplace(gs_idx, q_p_prime_np);

      context->MultKeyNoModDown(pt_mult.at(gs_idx), ax_modup, ct, key,
                                use_ax_slices ? &ax_slices : nullptr);
      DvView<word> pt_mult_bx_view(pt_mult.at(gs_idx).bx_.data(),
                                   num_q_primes * degree, 0);
      std::vector<DvView<word>> pt_mult_bx_view_vec = {pt_mult_bx_view};
      std::vector<DvConstView<word>> bx_pseudo_view = {
          DvView<word>((*bx_pseudo).data(), num_q_primes * degree, 0)};
      context->elem_handler_.Add(pt_mult_bx_view_vec, q_prime_np,
                                 {pt_mult_bx_view}, bx_pseudo_view);
      MultPlaintext(context, pt_mult.at(gs_idx), pt_mult.at(gs_idx), pt);

      ct_bx_ax_view.push_back(
          {pt_mult.at(gs_idx).BxConstView(), pt_mult.at(gs_idx).AxConstView()});
      rot_indices.push_back(gs_idx);
    }

    if (!inplace) {
      final_accum.ModifyNP(q_p_prime_np);
      final_accum.SetScale(input_scale);
      final_accum.SetNumSlots(input_num_slots);
    }
    if (rot_indices.size() != 0) {
      auto final_accum_view = final_accum.ViewVector();
      auto final_accum_const_view = final_accum.ConstViewVector();
      if (inplace) {
        ct_bx_ax_view.push_back(final_accum_const_view);
      }
      context->elem_handler_.PermuteAccum(final_accum_view, q_p_prime_np,
                                          rot_indices, ct_bx_ax_view);
    }
    EvaluateFinalModDown(context, res, final_accum, input_num_slots,
                         input_scale);
    return;
  }

  if (min_ks) {
    EvaluateMinKSGiantStep(context, res, bs, evk_map);
    return;
  }

  if (kOptimizeAutomorphism) {
    EvaluateGiantStepOptimized(context, res, bs, evk_map);
    return;
  }

  Ct tmp, accum;
  // 3-1. simplified sequence for non-BSGS accumulation.
  if (gs_indices_.size() == 1 && gs_indices_.at(0) == 0) {
    EvaluateSingleAccum(context, accum, bs, hoist_pt_map_.begin()->second);
    EvaluateFinalModDown(context, res, accum, input_num_slots, input_scale);
    return;
  }

  // 3-2. regular BSGS accumulation sequence
  Ct final_accum;
  bool final_accum_init = false;
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;
  for (int i = 0; i < beta; i++) {
    tmp_modup.emplace_back((num_q_primes + num_aux_primes) * degree);
    tmp_modup_view.push_back(tmp_modup[i].View(num_aux_primes * degree));
  }
  Dv tmp_moddown(num_q_primes * degree);
  for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
    if (gs_idx == 0 && final_accum_init == false) {
      EvaluateSingleAccum(context, final_accum, bs, pt_map);
      final_accum_init = true;
      continue;
    } else {
      EvaluateSingleAccum(context, accum, bs, pt_map);
    }

    // giant-step rotation
    if (gs_idx != 0) {
      // Perform mod_down and re mod_up --> mult key(gs_idx) --> permute
      DvView<word> tmp_moddown_view = tmp_moddown.View(0);
      mod_switcher.ModDown(tmp_moddown_view, accum.AxConstView());
      mod_switcher.ModUp(tmp_modup_view, tmp_moddown.ConstView());
      const auto &key = evk_map.GetRotationKey(gs_idx);
      context->MultKeyNoModDown(tmp, tmp_modup, accum, key);
      std::vector<DvView<word>> tmp_bx_view = {tmp.BxView()};

      context->elem_handler_.Add(tmp_bx_view, q_p_prime_np, {tmp.BxConstView()},
                                 {accum.BxConstView()});
      if (!final_accum_init) {
        context->Permute(final_accum, tmp, gs_idx);
        final_accum_init = true;
        continue;
      } else {
        context->Permute(accum, tmp, gs_idx);
      }
    }

    // we cannot use context->Add which checks for the use of the same
    // primes
    context->Add(final_accum, final_accum, accum);
  }
  EvaluateFinalModDown(context, res, final_accum, input_num_slots, input_scale);
}

template <typename word>
void HoistHandler<word>::EvaluateGiantStepOptimized(
    ConstContextPtr<word> context, Ct &res, const std::map<int, Ct> &bs,
    const EvkMap<word> &evk_map) const {
  AssertFalse(bs.empty(), "Hoist: bs should not be empty");
  // The optimized accumulation path shares the same giant-step tail as the
  // fused BSGS producer. This keeps the stored-key tail active for ordinary
  // materialized baby steps as well.
  {
    const Ct &ref = bs.begin()->second;
    NPInfo np = ref.GetNP();
    std::map<int, Ct> accum;
    for (const auto &[gs_idx, pt_map] : hoist_pt_map_)
      accum.try_emplace(gs_idx, np);
    if (kFuseGSPAccum && bs_indices_.size() <= (1 << max_log_bs_))
      GSFusedPAccum(context, accum, gs_indices_, bs);
    else
      for (const auto &[gs_idx, pt_map] : hoist_pt_map_)
        EvaluateSingleAccum(context, accum.at(gs_idx), bs, pt_map);
    FinishGiantStep(context, res, accum, evk_map, ref.GetNumSlots(),
                    ref.GetScale(), hoist_pt_map_.count(0) != 0);
    return;
  }
  const Ct &ref_ct = bs.begin()->second;

  NPInfo ref_ct_np = ref_ct.GetNP();
  int num_q_primes = ref_ct_np.GetNumQ();
  int num_p_primes = ref_ct_np.num_aux_;
  int prime_offset = context->param_.GetMaxNumTer() - ref_ct_np.num_ter_;
  int beta = DivCeil(num_q_primes + prime_offset, num_p_primes);
  int input_num_slots = ref_ct.GetNumSlots();
  double input_scale = ref_ct.GetScale();
  int degree = context->param_.degree_;
  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  Ct tmp;

  // 3-1. simplified sequence for non-BSGS accumulation.
  // But this should not occur in optimized cases
  if (gs_indices_.size() == 1 && gs_indices_.at(0) == 0) {
    EvaluateSingleAccum(context, tmp, bs, hoist_pt_map_.begin()->second);
    EvaluateFinalModDown(context, res, tmp, input_num_slots, input_scale);
    return;
  }

  // 3-2. regular BSGS accumulation sequence
  std::map<int, Ct> accum;
  bool gs_idx_0_exists = false;
  Ct *final_accum;
  accum.try_emplace(0, ref_ct_np);
  final_accum = &accum[0];

  if (hoist_pt_map_.begin() != hoist_pt_map_.end()) gs_idx_0_exists = true;
  for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
    accum.try_emplace(gs_idx, ref_ct_np);
  }

  // Plaintext multiplication for all baby-step results and accumulation.
  // We can fuse the plaintext multiplication and accumulation.
  bool can_fuse_gs = bs_indices_.size() <= (1 << max_log_bs_);
  if (kFuseGSPAccum && can_fuse_gs) {
    GSFusedPAccum(context, accum, gs_indices_, bs);
  } else {
    for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
      EvaluateSingleAccum(context, accum.at(gs_idx), bs, pt_map);
    }
  }

  // giant-step rotation and accumulation
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;
  for (int i = 0; i < beta; i++) {
    tmp_modup.emplace_back((num_q_primes + num_p_primes) * degree);
    tmp_modup_view.push_back(tmp_modup[i].View(num_p_primes * degree));
  }
  Dv tmp_moddown(num_q_primes * degree);

  bool first = true;
  for (const auto &[gs_idx, ct] : accum) {
    if (gs_idx == 0) continue;

    DvView<word> tmp_moddown_view = tmp_moddown.View(0);
    mod_switcher.ModDown(tmp_moddown_view, ct.AxConstView());
    std::vector<DvView<word>> tmp_modup_view_vector;
    for (int i = 0; i < beta; i++) {
      tmp_modup_view_vector.push_back(tmp_modup[i].View(num_p_primes * degree));
    }

    const auto &key = evk_map.GetRotationKey(gs_idx);
    ModUpOriginalSlices<word> original_slices;
    const bool use_original_slices = CanUseHoistOriginalSlices<word>(
        pt_level_, beta, prime_offset, num_p_primes, degree,
        key.IsSeeded());
    if (use_original_slices)
      original_slices = mod_switcher.ModUpForHoist(
          tmp_modup_view, tmp_moddown_view, cudaStreamLegacy);
    else
      mod_switcher.ModUp(tmp_modup_view, tmp_moddown_view);

    if (first & !gs_idx_0_exists) {
      context->MultKeyNoModDown(*final_accum, tmp_modup, ct, key,
                                use_original_slices ? &original_slices : nullptr);
      context->Permute(*final_accum, *final_accum, gs_idx);
    } else {
      context->MultKeyNoModDown(tmp, tmp_modup, ct, key,
                                use_original_slices ? &original_slices : nullptr);
      context->Permute(tmp, tmp, gs_idx);
      context->Add(*final_accum, *final_accum, tmp);
    }
    first = false;
  }

  std::vector<const Dv *> ct_bx;
  std::vector<std::vector<DvConstView<word>>> ct_bx_view;
  std::vector<int> rot_indices;
  for (const auto &[gs_idx, ct] : accum) {
    if (gs_idx == 0) continue;
    ct_bx.push_back(&ct.bx_);
    ct_bx_view.push_back({ct.BxConstView()});
    rot_indices.push_back(gs_idx);
  }
  Dv tmp_add(ref_ct_np.GetNumTotal() * degree);
  DvView<word> tmp_add_view = tmp_add.View(ref_ct_np.num_aux_ * degree);
  std::vector<DvView<word>> tmp_add_view_vector = {tmp_add_view};
  std::vector<DvView<word>> accum_view_vector = {(*final_accum).BxView()};

  // inplace
  ct_bx_view.push_back({(*final_accum).BxConstView()});
  context->elem_handler_.PermuteAccum(accum_view_vector, ref_ct_np, rot_indices,
                                      ct_bx_view);

  EvaluateFinalModDown(context, res, *final_accum, input_num_slots,
                       input_scale);
}

template <typename word>
void HoistHandler<word>::AddRequiredRotations(EvkRequest &req,
                                              bool min_ks) const {
  if (min_ks) {
    auto [bs_stride, gs_stride] = CheckStrideMinKS();
    if (bs_stride != 0) req.AddRequest(bs_stride, pt_level_);
    if (gs_stride != 0) req.AddRequest(gs_stride, pt_level_);
    return;
  }

  // else
  for (const auto &bs_idx : bs_indices_) {
    if (bs_idx == 0) continue;
    req.AddRequest(bs_idx, pt_level_);
  }

  if (bs_indices_.size() == 1 && *bs_indices_.begin() == 0) {
    for (const auto &gs_idx : gs_indices_) {
      if (gs_idx == 0) continue;
      req.AddRequest(gs_idx, pt_level_);
    }
    return;
  }

  for (const auto &gs_idx : gs_indices_) {
    if (gs_idx == 0) continue;
    req.AddRequest(gs_idx, pt_level_);
  }
}

template class HoistHandler<uint32_t>;
template class HoistHandler<uint64_t>;

}  // namespace cheddar
