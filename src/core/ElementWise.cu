#include "common/Assert.h"
#include "common/Basic.cuh"
#include "common/CommonUtils.h"
#include "common/ConstantMemory.cuh"
#include "common/DoubleWord.h"
#include "common/SeededKey.cuh"
#include "common/PrimeUtils.h"
#include "common/PtrList.h"
#include "core/ElementWise.h"
#include "extension/HoistFusedTileMap.h"

namespace {
// https://artificial-mind.net/blog/2020/10/31/constexpr-for
template <int Start, int End, int Inc = 1, class Func>
constexpr void constexpr_for(Func &&func) {
  if constexpr (Start < End) {
    func(std::integral_constant<decltype(Start), Start>());
    constexpr_for<Start + Inc, End, Inc>(std::forward<Func>(func));
  }
}
}  // namespace

namespace cheddar {
namespace kernel {

// Every RNS limb begins at a degree-aligned offset. Group adjacent
// coefficients so a warp issues full-width loads for each polynomial.
template <typename word, int width>
struct alignas(sizeof(word) * width) Coefficients {
  word lane[width];

  __device__ static Coefficients Load(const word *ptr) {
    return *reinterpret_cast<const Coefficients *>(ptr);
  }
  __device__ void Store(word *ptr) const {
    *reinterpret_cast<Coefficients *>(ptr) = *this;
  }
};

template <typename word>
constexpr int key_width = sizeof(word) == 4 ? 4 : 1;

template <typename word>
constexpr int elem_width = sizeof(word) == 4 ? 4 : 1;

template <typename word, int width>
__device__ __forceinline__ Coefficients<word, width> PermuteScatterLanes(
    const Coefficients<word, width> &v, int idx, uint32_t factor) {
  if constexpr (width == 4) {
    const bool swap01 = idx & 1;
    const bool swap23 = swap01 ^ (((idx ^ factor) >> 1) & 1);
    const word lo0 = swap01 ? v.lane[1] : v.lane[0];
    const word lo1 = swap01 ? v.lane[0] : v.lane[1];
    const word hi0 = swap23 ? v.lane[3] : v.lane[2];
    const word hi1 = swap23 ? v.lane[2] : v.lane[3];
    const bool swap_pairs = idx & 2;
    return Coefficients<word, 4>{{swap_pairs ? hi0 : lo0, swap_pairs ? hi1 : lo1,
                                  swap_pairs ? lo0 : hi0, swap_pairs ? lo1 : hi1}};
  } else {
    static_assert(width == 1);
    return v;
  }
}

template <bool permute, typename word, int width>
__device__ void StoreKeyResult(word *dst, const Coefficients<word, width> &v,
                               int i, int log_degree, uint32_t factor) {
  if constexpr (permute) {
    const int mask = (1 << log_degree) - 1;
    const uint32_t rev = basic::BitReverse(i & mask, log_degree + 1) + 1;
    const int idx = (i & ~mask) + basic::BitReverse(rev * factor - 1, log_degree + 1);
    if constexpr (width == 4) {
      PermuteScatterLanes(v, idx, factor).Store(dst + (idx & ~3));
    } else {
      static_assert(width == 1);
      dst[idx] = v.lane[0];
    }
  } else {
    v.Store(dst + i);
  }
}

template <typename word, int width>
__device__ void MultiplyAdd(Coefficients<word, width> &result,
                            Coefficients<word, width> a, Coefficients<word, width> b,
                            word prime, make_signed_t<word> inv_prime) {
#pragma unroll
  for (int l = 0; l < width; ++l)
    result.lane[l] = basic::Add(result.lane[l],
        basic::MultMontgomery(a.lane[l], b.lane[l], prime, inv_prime), prime);
}

template <typename word, int width>
__device__ void AddOriginal(Coefficients<word, width> &result, const word *ptr,
                            word pp, word prime, make_signed_t<word> inv_prime) {
  const auto v = Coefficients<word, width>::Load(ptr);
#pragma unroll
  for (int l = 0; l < width; ++l)
    result.lane[l] = basic::Add(result.lane[l],
        basic::MultMontgomery(v.lane[l], pp, prime, inv_prime), prime);
}

// PERSEUS-T2: seeded EVK regeneration.  Each output word has a unique
// counter, so no host-side polynomial staging or persistent ax limb is needed.
template <typename word>
struct SeededAccumInput {
  const word *bx;
  const word *modup;
  uint32_t seed[8];
  int digit;
  int bx_extra;
  int modup_extra;
  int orig_start;
  int orig_end;
};
template <typename word>
struct SeededAccumInputs {
  SeededAccumInput<word> v[5];
};

template <typename word>
struct MultKeyStoredDigit {
  const word *bx;
  const word *ax;
  const word *modup;
  const word *orig_ptr;
  int key_extra;
  int modup_extra;
  int orig_start;
  int orig_end;
};

// All addresses needed by a shared-EVK batch are passed in the CUDA argument
// block.  Keeping the descriptor trivially copyable is important here.  The
// launch path must not construct a temporary device-side pointer table.
template <typename word, int kBatch>
struct MultKeyStoredBatchParams {
  word *dst_b[kBatch]{};
  word *dst_a[kBatch]{};
  const word *add_bx[kBatch]{};
  const word *add_ax[kBatch]{};
  const word *p_prod = nullptr;
  const word *orig_ptr[kBatch][5]{};
  int orig_start[kBatch][5]{};
  int orig_end[kBatch][5]{};
  const word *modup[kBatch][5]{};
  int modup_extra[kBatch][5]{};
  MultKeyStoredDigit<word> digits[5]{};
  int num_digits = 0;
  uint32_t inv_galois_factor = 1;
};

// The gather-fused sum kernel keeps one descriptor for each of at most eight
// rotations. The shared ModUp and original-slice descriptors remain indexed by
// ciphertext and digit, so the complete launch descriptor stays below the
// CUDA parameter-buffer limit for the kBatch=8 case.
static constexpr int kMaxSumSteps = 8;

template <typename word, int kBatch>
struct MultKeyFusedSumBatchParams {
  word *dst_b[kBatch]{};
  word *dst_a[kBatch]{};
  const word *add_bx[kBatch]{};
  const word *add_ax[kBatch]{};
  const word *p_prod = nullptr;
  const word *orig_ptr[kBatch][5]{};
  int orig_start[kBatch][5]{};
  int orig_end[kBatch][5]{};
  const word *modup[kBatch][5]{};
  int modup_extra[kBatch][5]{};
  MultKeyStoredDigit<word> digits[kMaxSumSteps][5]{};
  int num_digits[kMaxSumSteps]{};
  uint32_t galois_factor[kMaxSumSteps]{};
  int num_steps = 0;
};

static_assert(sizeof(MultKeyFusedSumBatchParams<uint32_t, 8>) < 4096,
              "hoisted rotation sum launch descriptor is too large");
static_assert(sizeof(MultKeyFusedSumBatchParams<uint64_t, 8>) < 4096,
              "hoisted rotation sum launch descriptor is too large");

template <bool permute, typename word, int width>
__device__ __forceinline__ Coefficients<word, width> LoadGatheredCoefficients(
    const word *ptr, int src_i, int extra, bool a, bool b, bool c) {
  if constexpr (!permute || width == 1) {
    return Coefficients<word, width>::Load(ptr + src_i + extra);
  } else {
    static_assert(width == 4);
    const auto raw = Coefficients<word, width>::Load(ptr + src_i + extra);
    const word p0 = b ? raw.lane[2] : raw.lane[0];
    const word p1 = b ? raw.lane[3] : raw.lane[1];
    const word q0 = b ? raw.lane[0] : raw.lane[2];
    const word q1 = b ? raw.lane[1] : raw.lane[3];
    return Coefficients<word, width>{{a ? p1 : p0, a ? p0 : p1,
                                      c ? q1 : q0, c ? q0 : q1}};
  }
}

template <typename word, int kBatch, bool has_rx, bool do_permute,
          bool kAccum, bool kAddIdentity>
__global__ void MultKeyFusedSumBatchKernel(
    const __grid_constant__ MultKeyFusedSumBatchParams<word, kBatch> params,
    const word *primes, const make_signed_t<word> *inv_primes,
    int num_q_primes) {
  using signed_word = make_signed_t<word>;
  using Vec = Coefficients<word, key_width<word>>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * key_width<word>;
  const int prime_index = i >> log_degree;
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = prime_index >= num_q_primes;
  const int mask = (1 << log_degree) - 1;
  const int limb_base = i & ~mask;
  const uint32_t dst_rev =
      do_permute
          ? (basic::BitReverse(static_cast<uint32_t>(i & mask), log_degree + 1) + 1)
          : 0u;
  Vec sum_b[kBatch]{};
  Vec sum_a[kBatch]{};

#pragma unroll 1
  for (int s = 0; s < params.num_steps; ++s) {
    const uint32_t factor = params.galois_factor[s];
    int src_i = i;
    bool ga = false, gb = false, gc = false;
    if constexpr (do_permute) {
      const uint32_t src_0 =
          basic::BitReverse(dst_rev * factor - 1, log_degree + 1);
      if constexpr (key_width<word> == 4) {
        src_i = limb_base + static_cast<int>(src_0 & ~3u);
        ga = (src_0 & 1u) != 0;
        gb = (src_0 & 2u) != 0;
        gc = ga ^ gb ^ (((factor >> 1) & 1u) != 0);
      } else {
        src_i = limb_base + static_cast<int>(src_0);
      }
    }
    const int n_dig = params.num_digits[s];
#pragma unroll 1
    for (int d = 0; d < n_dig; ++d) {
      const auto digit = params.digits[s][d];
      const int key_extra = aux_part ? digit.key_extra : 0;
      const Vec kb = LoadGatheredCoefficients<do_permute, word, key_width<word>>(
          digit.bx, src_i, key_extra, ga, gb, gc);
      const Vec ka = LoadGatheredCoefficients<do_permute, word, key_width<word>>(
          digit.ax, src_i, key_extra, ga, gb, gc);
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        const word *m_ptr = params.modup[b][d];
        int m_extra = aux_part ? params.modup_extra[b][d] : 0;
        if (params.orig_ptr[b][d] != nullptr &&
            prime_index >= params.orig_start[b][d] &&
            prime_index < params.orig_end[b][d]) {
          m_ptr = params.orig_ptr[b][d];
          m_extra = 0;
        }
        const Vec m = LoadGatheredCoefficients<do_permute, word, key_width<word>>(
            m_ptr, src_i, m_extra, ga, gb, gc);
        MultiplyAdd(sum_b[b], m, kb, prime, inv_prime);
        MultiplyAdd(sum_a[b], m, ka, prime, inv_prime);
      }
    }
    if (!aux_part && params.p_prod != nullptr) {
      const word pp = basic::StreamingLoadConst(params.p_prod + prime_index);
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        if (params.add_bx[b] != nullptr) {
          const Vec ob = LoadGatheredCoefficients<do_permute, word, key_width<word>>(
              params.add_bx[b], src_i, 0, ga, gb, gc);
#pragma unroll
          for (int l = 0; l < key_width<word>; ++l)
            sum_b[b].lane[l] = basic::Add(
                sum_b[b].lane[l],
                basic::MultMontgomery(ob.lane[l], pp, prime, inv_prime),
                prime);
        }
        if constexpr (has_rx) {
          if (params.add_ax[b] != nullptr) {
            const Vec oa = LoadGatheredCoefficients<do_permute, word, key_width<word>>(
                params.add_ax[b], src_i, 0, ga, gb, gc);
#pragma unroll
            for (int l = 0; l < key_width<word>; ++l)
              sum_a[b].lane[l] = basic::Add(
                  sum_a[b].lane[l],
                  basic::MultMontgomery(oa.lane[l], pp, prime, inv_prime),
                  prime);
          }
        }
      }
    }
  }

#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    if constexpr (kAccum) {
      const Vec old_b = Vec::Load(params.dst_b[b] + i);
      const Vec old_a = Vec::Load(params.dst_a[b] + i);
#pragma unroll
      for (int l = 0; l < key_width<word>; ++l) {
        sum_b[b].lane[l] = basic::Add(sum_b[b].lane[l], old_b.lane[l], prime);
        sum_a[b].lane[l] = basic::Add(sum_a[b].lane[l], old_a.lane[l], prime);
      }
    }
    if constexpr (kAddIdentity) {
      if (!aux_part && params.p_prod != nullptr) {
        const word pp = basic::StreamingLoadConst(params.p_prod + prime_index);
        if (params.add_bx[b] != nullptr)
          AddOriginal(sum_b[b], params.add_bx[b] + i, pp, prime, inv_prime);
        if (params.add_ax[b] != nullptr)
          AddOriginal(sum_a[b], params.add_ax[b] + i, pp, prime, inv_prime);
      }
    }
    sum_b[b].Store(params.dst_b[b] + i);
    sum_a[b].Store(params.dst_a[b] + i);
  }
}

template <typename word, int kBatch, bool has_rx, bool do_permute,
          bool add_orig, bool kAccum = false, bool kIdentity = false>
__global__ void MultKeyFusedStoredBatchKernel(
    MultKeyStoredBatchParams<word, kBatch> params, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes) {
  using signed_word = make_signed_t<word>;
  const int log_degree = cm_log_degree();
  using Vec = Coefficients<word, key_width<word>>;
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * key_width<word>;
  const int prime_index = i >> log_degree;
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = prime_index >= num_q_primes;
  Vec result_b[kBatch]{};
  Vec result_a[kBatch]{};

#pragma unroll
  for (int d = 0; d < 5; ++d) {
    if (d >= params.num_digits) break;
    const auto digit = params.digits[d];
    const int key_idx = aux_part ? i + digit.key_extra : i;
    const Vec kb = Vec::Load(digit.bx + key_idx);
    const Vec ka = Vec::Load(digit.ax + key_idx);
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      int mod_idx = aux_part ? i + params.modup_extra[b][d] : i;
      const word *m_ptr = params.modup[b][d];
      if (params.orig_ptr[b][d] != nullptr &&
          prime_index >= params.orig_start[b][d] &&
          prime_index < params.orig_end[b][d]) {
        m_ptr = params.orig_ptr[b][d];
        mod_idx = i;
      }
      const Vec m = Vec::Load(m_ptr + mod_idx);
      MultiplyAdd(result_b[b], m, kb, prime, inv_prime);
      MultiplyAdd(result_a[b], m, ka, prime, inv_prime);
    }
  }

  if constexpr (add_orig) {
    if (!aux_part && params.p_prod != nullptr) {
      const word pp = basic::StreamingLoadConst(params.p_prod + prime_index);
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        if (params.add_bx[b] != nullptr) {
          AddOriginal(result_b[b], params.add_bx[b] + i, pp, prime, inv_prime);
        }
        if constexpr (has_rx) {
          if (params.add_ax[b] != nullptr) {
            AddOriginal(result_a[b], params.add_ax[b] + i, pp, prime, inv_prime);
          }
        }
      }
    }
  }

  int dst_idx = i;
  int write_idx = i;
  if constexpr (do_permute) {
    const int mask = (1 << log_degree) - 1;
    const uint32_t rev =
        basic::BitReverse(static_cast<uint32_t>(i & mask), log_degree + 1) + 1;
    const uint32_t dst_x =
        basic::BitReverse(rev * params.inv_galois_factor - 1, log_degree + 1);
    dst_idx = (prime_index << log_degree) + static_cast<int>(dst_x);
    write_idx = (key_width<word> == 4) ? (dst_idx & ~3) : dst_idx;
  }

#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    Vec out_b = do_permute
                    ? PermuteScatterLanes(result_b[b], dst_idx, params.inv_galois_factor)
                    : result_b[b];
    Vec out_a = do_permute
                    ? PermuteScatterLanes(result_a[b], dst_idx, params.inv_galois_factor)
                    : result_a[b];
    if constexpr (kAccum) {
      const Vec old_b = Vec::Load(params.dst_b[b] + write_idx);
      const Vec old_a = Vec::Load(params.dst_a[b] + write_idx);
#pragma unroll
      for (int l = 0; l < key_width<word>; ++l) {
        out_b.lane[l] = basic::Add(out_b.lane[l], old_b.lane[l], prime);
        out_a.lane[l] = basic::Add(out_a.lane[l], old_a.lane[l], prime);
      }
    }
    if constexpr (kIdentity) {
      if (!aux_part && params.p_prod != nullptr) {
        const word pp = basic::StreamingLoadConst(params.p_prod + prime_index);
        if (params.add_bx[b] != nullptr)
          AddOriginal(out_b, params.add_bx[b] + write_idx, pp, prime, inv_prime);
        if (params.add_ax[b] != nullptr)
          AddOriginal(out_a, params.add_ax[b] + write_idx, pp, prime, inv_prime);
      }
    }
    out_b.Store(params.dst_b[b] + write_idx);
    out_a.Store(params.dst_a[b] + write_idx);
  }
}

struct SeededBatchKey {
  uint32_t seed[8];
  int digits[5];
  int front_offset;
  const uint32_t *bx_packed_meta;
};

template <int kBatch>
struct MultKeyFusedSumSeededParams {
  uint32_t *dst_b[kBatch]{};
  uint32_t *dst_a[kBatch]{};
  const uint32_t *add_bx[kBatch]{};
  const uint32_t *add_ax[kBatch]{};
  const uint32_t *p_prod = nullptr;
  const uint32_t *orig_ptr[kBatch][5]{};
  int orig_start[kBatch][5]{};
  int orig_end[kBatch][5]{};
  const uint32_t *modup[kBatch][5]{};
  int modup_extra[kBatch][5]{};
  const uint32_t *key_bx[kMaxSumSteps][5]{};
  const uint32_t *bx_packed_meta[kMaxSumSteps]{};
  int key_extra[kMaxSumSteps]{};
  uint32_t seeds[kMaxSumSteps][8]{};
  uint32_t galois_factor[kMaxSumSteps]{};
  int digits[5]{};
  int num_digits = 0;
  int num_steps = 0;
  int front_offset = 0;
};
static_assert(sizeof(MultKeyFusedSumSeededParams<4>) < 4096,
              "seeded hoisted rotation sum launch descriptor is too large");

// GPU exact lossless warp-slice bit-packer (1 warp per 32-coeff slice).
// Packs each limb l using exact bit-width bw = DecodePackedBw(meta[l]).
__global__ void PackEvkBxKernel(uint32_t *dst_packed, const uint32_t *src_bx,
                                const uint32_t *packed_meta, int num_limbs,
                                int degree) {
  __shared__ uint32_t s_in[8][32];  // 8 warps/block (blockDim=256), 1 KiB.
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int slices_per_limb = degree >> 5;
  const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int limb = global_warp / slices_per_limb;
  if (limb >= num_limbs) return;
  const int slice_idx = global_warp - limb * slices_per_limb;
  const uint32_t meta = basic::StreamingLoadConst(packed_meta + limb);
  const uint32_t limb_word_off = seeded::DecodePackedOffset(meta);
  const uint32_t bw = seeded::DecodePackedBw(meta);
  s_in[warp_in_block][lane] =
      src_bx[static_cast<size_t>(limb) * degree + slice_idx * 32 + lane];
  __syncwarp();
  if (static_cast<uint32_t>(lane) < bw) {
    uint32_t out_w = 0u;
    const uint32_t bit_lo = static_cast<uint32_t>(lane) * 32u;
    const uint32_t bit_hi = bit_lo + 32u;
    uint32_t k = bit_lo / bw;
    while (k < 32u) {
      const uint32_t pos = k * bw;
      if (pos >= bit_hi) break;
      const uint32_t v = s_in[warp_in_block][k];
      if (pos < bit_lo) out_w |= (v >> (bit_lo - pos));
      else out_w |= (v << (pos - bit_lo));
      ++k;
    }
    dst_packed[limb_word_off + static_cast<uint32_t>(slice_idx) * bw + lane] =
        out_w;
  }
}

// Coalesced warp-tile permute scatter through shared memory (256 coeffs/warp).
// Every odd Galois automorphism maps a 256-aligned source tile bijectively to
// one 256-aligned destination tile, eliminating uncoalesced scalar scatters.
template <bool kAccum, bool kIdentity>
__device__ __forceinline__ void StorePermutedTileComp(
    uint32_t *dst, const uint32_t vals[8], uint32_t *s_perm,
    uint32_t src_x0, uint32_t dst_tile_x, int limb, int log_degree,
    uint32_t inv_gf, uint32_t q, int32_t qi, bool aux, const uint32_t *p_prod,
    const uint32_t *id_ptr, int lane) {
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t x = src_x0 + static_cast<uint32_t>(v * 32 + lane);
    const uint32_t rev = basic::BitReverse(x, log_degree + 1) + 1u;
    const uint32_t dst_local =
        basic::BitReverse(rev * inv_gf - 1u, log_degree + 1) & 255u;
    s_perm[dst_local] = vals[v];
  }
  __syncwarp();
  const size_t base = (static_cast<size_t>(limb) << log_degree) + dst_tile_x +
                      static_cast<size_t>(lane);
  const uint32_t pp =
      (kIdentity && !aux && p_prod != nullptr) ? basic::StreamingLoadConst(p_prod + limb) : 0u;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    uint32_t out_v = s_perm[v * 32 + lane];
    const size_t out_idx = base + static_cast<size_t>(v * 32);
    if constexpr (kAccum) {
      out_v = basic::Add(out_v, dst[out_idx], q);
    }
    if constexpr (kIdentity) {
      if (!aux && p_prod != nullptr && id_ptr != nullptr) {
        out_v = basic::Add(
            out_v, basic::MultMontgomery(__ldg(id_ptr + out_idx), pp, q, qi), q);
      }
    }
    dst[out_idx] = out_v;
  }
  __syncwarp();
}

// A lane regenerates eight coefficients separated by a warp. For kBatch <= 2,
// accumulators stay in registers; for kBatch == 4 or 8, keys are staged once
// in dynamic shared memory so ChaCha and bx loads amortize across all kBatch
// ciphertexts with zero register spills.
template <int kBatch, bool has_rx, bool do_permute, bool kAccum = false,
          bool kIdentity = false>
__global__ void PAccumSeededBatchKernel(
    const __grid_constant__ MultKeyStoredBatchParams<uint32_t, kBatch> params,
    const __grid_constant__ SeededBatchKey key, const uint32_t *primes,
    const int32_t *inv_primes, const uint64_t *mu_primes, int num_q_primes) {
  extern __shared__ uint32_t smem[];
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = (t >> 5) * 256 + lane;
  const int log_degree = cm_log_degree();
  const int limb = i >> log_degree;
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const bool aux = limb >= num_q_primes;
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~255) & mask;
  const uint32_t dst_tile_x =
      do_permute
          ? (basic::BitReverse(
                 (basic::BitReverse(src_x0, log_degree + 1) + 1u) *
                     params.inv_galois_factor -
                     1u,
                 log_degree + 1) &
             ~255u)
          : 0u;
  const uint32_t pp =
      (!aux && params.p_prod != nullptr) ? basic::StreamingLoadConst(params.p_prod + limb) : 0u;
  const bool packed_bx = (key.bx_packed_meta != nullptr);
  uint32_t pk_limb_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
  uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
  if (packed_bx) {
    const int key_i0 = i + (aux ? params.digits[0].key_extra : 0);
    const int evk_limb = (key_i0 + key.front_offset) >> log_degree;
    const uint32_t meta = basic::StreamingLoadConst(key.bx_packed_meta + evk_limb);
    pk_limb_off = seeded::DecodePackedOffset(meta);
    pk_bw = seeded::DecodePackedBw(meta);
    pk_mask = (pk_bw == 32u) ? 0xFFFFFFFFu : ((1u << pk_bw) - 1u);
    const uint32_t bit_pos = static_cast<uint32_t>(lane) * pk_bw;
    pk_w_idx = bit_pos >> 5;
    pk_w_next = (pk_w_idx + 1u) & 31u;
    pk_b_off = bit_pos & 31u;
  }
  const uint32_t pk_tile_word_off = pk_limb_off + (src_x0 >> 5) * pk_bw;

  if constexpr (kBatch <= 2) {
    uint32_t rb[kBatch][8]{}, ra[kBatch][8]{};
#pragma unroll 1
    for (int d = 0; d < params.num_digits; ++d) {
      const auto &digit = params.digits[d];
      const int key_i = i + (aux ? digit.key_extra : 0);
      const uint32_t absolute = static_cast<uint32_t>(key_i + key.front_offset);
      uint32_t random[8];
      seeded::Random8WithMuFast(random, key.seed,
                                (absolute >> 8) * 32u + (absolute & 31u),
                                static_cast<uint32_t>(key.digits[d]), q, mu);
      const uint32_t *pk_slice = digit.bx + pk_tile_word_off;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t kb =
            packed_bx
                ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                            pk_w_idx, pk_w_next, pk_b_off, lane)
                : __ldg(digit.bx + key_i + v * 32);
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          const bool orig = limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
          const auto *src = orig ? params.orig_ptr[b][d] : params.modup[b][d];
          const int extra = !orig && aux ? params.modup_extra[b][d] : 0;
          const uint32_t m = __ldg(src + i + v * 32 + extra);
          rb[b][v] = basic::Add(rb[b][v], basic::MultMontgomery(m, kb, q, qi), q);
          ra[b][v] = basic::Add(ra[b][v], basic::MultMontgomery(m, random[v], q, qi), q);
        }
      }
    }
    if (!aux && params.p_prod != nullptr) {
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        if (params.add_bx[b] != nullptr) {
#pragma unroll
          for (int v = 0; v < 8; ++v)
            rb[b][v] = basic::Add(
                rb[b][v], basic::MultMontgomery(__ldg(params.add_bx[b] + i + v * 32), pp, q, qi), q);
        }
        if constexpr (has_rx) {
          if (params.add_ax[b] != nullptr) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
              ra[b][v] = basic::Add(
                  ra[b][v], basic::MultMontgomery(__ldg(params.add_ax[b] + i + v * 32), pp, q, qi), q);
          }
        }
      }
    }
    if constexpr (do_permute) {
      uint32_t *s_perm = smem + warp * 256;
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        StorePermutedTileComp<kAccum, kIdentity>(
            params.dst_b[b], rb[b], s_perm, src_x0, dst_tile_x, limb, log_degree,
            params.inv_galois_factor, q, qi, aux, params.p_prod, params.add_bx[b], lane);
        StorePermutedTileComp<kAccum, kIdentity>(
            params.dst_a[b], ra[b], s_perm, src_x0, dst_tile_x, limb, log_degree,
            params.inv_galois_factor, q, qi, aux, params.p_prod, params.add_ax[b], lane);
      }
    } else {
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const int idx = i + v * 32;
          if constexpr (kAccum) {
            rb[b][v] = basic::Add(rb[b][v], params.dst_b[b][idx], q);
            ra[b][v] = basic::Add(ra[b][v], params.dst_a[b][idx], q);
          }
          if constexpr (kIdentity) {
            if (!aux && params.p_prod != nullptr) {
              if (params.add_bx[b] != nullptr)
                rb[b][v] = basic::Add(
                    rb[b][v], basic::MultMontgomery(__ldg(params.add_bx[b] + idx), pp, q, qi), q);
              if (params.add_ax[b] != nullptr)
                ra[b][v] = basic::Add(
                    ra[b][v], basic::MultMontgomery(__ldg(params.add_ax[b] + idx), pp, q, qi), q);
            }
          }
          params.dst_b[b][idx] = rb[b][v];
          params.dst_a[b][idx] = ra[b][v];
        }
      }
    }
  } else {
    // kBatch == 4 or 8: stage ax and bx once in dynamic SMEM (4 warps/block).
    const int n_dig = params.num_digits;
    uint32_t *s_ax = smem;
    uint32_t *s_bx = s_ax + n_dig * 1024;
    uint32_t *s_perm = s_bx + n_dig * 1024 + warp * 256;
#pragma unroll 1
    for (int d = 0; d < n_dig; ++d) {
      const auto &digit = params.digits[d];
      const int key_i = i + (aux ? digit.key_extra : 0);
      const uint32_t absolute = static_cast<uint32_t>(key_i + key.front_offset);
      uint32_t random[8];
      seeded::Random8WithMuFast(random, key.seed,
                                (absolute >> 8) * 32u + (absolute & 31u),
                                static_cast<uint32_t>(key.digits[d]), q, mu);
      uint32_t *ax_dst = s_ax + (d * 4 + warp) * 256;
      uint32_t *bx_dst = s_bx + (d * 4 + warp) * 256;
      const uint32_t *pk_slice = digit.bx + pk_tile_word_off;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        ax_dst[v * 32 + lane] = random[v];
        bx_dst[v * 32 + lane] =
            packed_bx
                ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                            pk_w_idx, pk_w_next, pk_b_off, lane)
                : __ldg(digit.bx + key_i + v * 32);
      }
    }
    __syncwarp();
#pragma unroll 1
    for (int b0 = 0; b0 < kBatch; b0 += 2) {
      uint32_t rb[2][8]{}, ra[2][8]{};
#pragma unroll 1
      for (int d = 0; d < n_dig; ++d) {
        const uint32_t *ax_src = s_ax + (d * 4 + warp) * 256;
        const uint32_t *bx_src = s_bx + (d * 4 + warp) * 256;
        const bool orig0 = limb >= params.orig_start[b0][d] && limb < params.orig_end[b0][d];
        const auto *src0 = orig0 ? params.orig_ptr[b0][d] : params.modup[b0][d];
        const int extra0 = !orig0 && aux ? params.modup_extra[b0][d] : 0;
        const bool orig1 = limb >= params.orig_start[b0 + 1][d] && limb < params.orig_end[b0 + 1][d];
        const auto *src1 = orig1 ? params.orig_ptr[b0 + 1][d] : params.modup[b0 + 1][d];
        const int extra1 = !orig1 && aux ? params.modup_extra[b0 + 1][d] : 0;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const uint32_t kb = bx_src[v * 32 + lane];
          const uint32_t ka = ax_src[v * 32 + lane];
          const uint32_t m0 = __ldg(src0 + i + v * 32 + extra0);
          const uint32_t m1 = __ldg(src1 + i + v * 32 + extra1);
          rb[0][v] = basic::Add(rb[0][v], basic::MultMontgomery(m0, kb, q, qi), q);
          ra[0][v] = basic::Add(ra[0][v], basic::MultMontgomery(m0, ka, q, qi), q);
          rb[1][v] = basic::Add(rb[1][v], basic::MultMontgomery(m1, kb, q, qi), q);
          ra[1][v] = basic::Add(ra[1][v], basic::MultMontgomery(m1, ka, q, qi), q);
        }
      }
      if (!aux && params.p_prod != nullptr) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int b = b0 + sub;
          if (params.add_bx[b] != nullptr) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
              rb[sub][v] = basic::Add(
                  rb[sub][v],
                  basic::MultMontgomery(__ldg(params.add_bx[b] + i + v * 32), pp, q, qi), q);
          }
          if constexpr (has_rx) {
            if (params.add_ax[b] != nullptr) {
#pragma unroll
              for (int v = 0; v < 8; ++v)
                ra[sub][v] = basic::Add(
                    ra[sub][v],
                    basic::MultMontgomery(__ldg(params.add_ax[b] + i + v * 32), pp, q, qi), q);
            }
          }
        }
      }
      if constexpr (do_permute) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int b = b0 + sub;
          StorePermutedTileComp<kAccum, kIdentity>(
              params.dst_b[b], rb[sub], s_perm, src_x0, dst_tile_x, limb, log_degree,
              params.inv_galois_factor, q, qi, aux, params.p_prod, params.add_bx[b], lane);
          StorePermutedTileComp<kAccum, kIdentity>(
              params.dst_a[b], ra[sub], s_perm, src_x0, dst_tile_x, limb, log_degree,
              params.inv_galois_factor, q, qi, aux, params.p_prod, params.add_ax[b], lane);
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int b = b0 + sub;
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int idx = i + v * 32;
            if constexpr (kAccum) {
              rb[sub][v] = basic::Add(rb[sub][v], params.dst_b[b][idx], q);
              ra[sub][v] = basic::Add(ra[sub][v], params.dst_a[b][idx], q);
            }
            if constexpr (kIdentity) {
              if (!aux && params.p_prod != nullptr) {
                if (params.add_bx[b] != nullptr)
                  rb[sub][v] = basic::Add(
                      rb[sub][v], basic::MultMontgomery(__ldg(params.add_bx[b] + idx), pp, q, qi), q);
                if (params.add_ax[b] != nullptr)
                  ra[sub][v] = basic::Add(
                      ra[sub][v], basic::MultMontgomery(__ldg(params.add_ax[b] + idx), pp, q, qi), q);
              }
            }
            params.dst_b[b][idx] = rb[sub][v];
            params.dst_a[b][idx] = ra[sub][v];
          }
        }
      }
    }
  }
}

// Destination-owned gather-sum kernel for seeded EVKs (blockDim = 64 = 2 warps).
// Each warp owns one 256-element output tile. For each rotation step s (up to 8),
// all 256 source coefficients lie in one 256-aligned source tile, so ChaCha and
// bx loads run once per step/digit and are reused across all kBatch ciphertexts.
template <int kBatch, bool kAccum, bool kAddIdentity>
__global__ void MultKeyFusedSumBatchSeededKernel(
    const __grid_constant__ MultKeyFusedSumSeededParams<kBatch> params,
    const uint32_t *primes, const int32_t *inv_primes,
    const uint64_t *mu_primes, int num_q_primes) {
  extern __shared__ uint32_t smem[];
  constexpr int kWarps = 2;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const int out_first = (blockIdx.x * kWarps + warp) * 256;
  const int limb = out_first >> log_degree;
  const uint32_t out_x = static_cast<uint32_t>(out_first) & ((1u << log_degree) - 1u);
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const bool aux = limb >= num_q_primes;
  const uint32_t pp =
      (!aux && params.p_prod != nullptr) ? basic::StreamingLoadConst(params.p_prod + limb) : 0u;

  const int n_dig = params.num_digits;
  uint32_t *s_sum_b = smem;
  uint32_t *s_sum_a = s_sum_b + kWarps * kBatch * 256;
  uint32_t *s_perm_b = s_sum_a + kWarps * kBatch * 256;
  uint32_t *s_perm_a = s_perm_b + kWarps * 256;
  uint32_t *s_ax = s_perm_a + kWarps * 256;
  uint32_t *s_bx = s_ax + kWarps * n_dig * 256;

#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    uint32_t *sb_ptr = s_sum_b + (warp * kBatch + b) * 256;
    uint32_t *sa_ptr = s_sum_a + (warp * kBatch + b) * 256;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int idx = out_first + v * 32 + lane;
      uint32_t sb = 0u, sa = 0u;
      if constexpr (kAccum) {
        sb = params.dst_b[b][idx];
        sa = params.dst_a[b][idx];
      }
      if constexpr (kAddIdentity) {
        if (!aux && params.p_prod != nullptr) {
          if (params.add_bx[b] != nullptr)
            sb = basic::Add(
                sb, basic::MultMontgomery(__ldg(params.add_bx[b] + idx), pp, q, qi), q);
          if (params.add_ax[b] != nullptr)
            sa = basic::Add(
                sa, basic::MultMontgomery(__ldg(params.add_ax[b] + idx), pp, q, qi), q);
        }
      }
      sb_ptr[v * 32 + lane] = sb;
      sa_ptr[v * 32 + lane] = sa;
    }
  }

#pragma unroll 1
  for (int s = 0; s < params.num_steps; ++s) {
    const uint32_t factor = params.galois_factor[s];
    const uint32_t source_tile = hoist_fused::SourceTile(out_x, factor, log_degree);
    const int src_i = (limb << log_degree) + static_cast<int>(source_tile) + lane;
    const int key_i = src_i + (aux ? params.key_extra[s] : 0);
    const uint32_t absolute = static_cast<uint32_t>(key_i + params.front_offset);
    const uint32_t counter = (absolute >> 8) * 32u + (absolute & 31u);
    const uint32_t *step_meta_ptr = params.bx_packed_meta[s];
    const bool packed_bx = (step_meta_ptr != nullptr);
    uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
    uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
    if (packed_bx) {
      const int evk_limb = static_cast<int>(absolute >> log_degree);
      const uint32_t meta = basic::StreamingLoadConst(step_meta_ptr + evk_limb);
      const uint32_t limb_off = seeded::DecodePackedOffset(meta);
      pk_bw = seeded::DecodePackedBw(meta);
      pk_mask = (pk_bw == 32u) ? 0xFFFFFFFFu : ((1u << pk_bw) - 1u);
      const uint32_t bit_pos = static_cast<uint32_t>(lane) * pk_bw;
      pk_w_idx = bit_pos >> 5;
      pk_w_next = (pk_w_idx + 1u) & 31u;
      pk_b_off = bit_pos & 31u;
      pk_tile_word_off = limb_off + (source_tile >> 5) * pk_bw;
    }

#pragma unroll 1
    for (int d = 0; d < n_dig; ++d) {
      uint32_t random[8];
      seeded::Random8WithMuFast(random, params.seeds[s], counter,
                                static_cast<uint32_t>(params.digits[d]), q, mu);
      uint32_t *ax_dst = s_ax + (d * kWarps + warp) * 256;
      uint32_t *bx_dst = s_bx + (d * kWarps + warp) * 256;
      const uint32_t *kb_base = params.key_bx[s][d];
      const uint32_t *pk_slice = kb_base + pk_tile_word_off;
      const uint32_t *kb_ptr = kb_base + key_i;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        ax_dst[v * 32 + lane] = random[v];
        bx_dst[v * 32 + lane] =
            packed_bx
                ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                            pk_w_idx, pk_w_next, pk_b_off, lane)
                : __ldg(kb_ptr + v * 32);
      }
    }
    __syncwarp();

#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      uint32_t rb[8]{}, ra[8]{};
#pragma unroll 1
      for (int d = 0; d < n_dig; ++d) {
        const uint32_t *ax_src = s_ax + (d * kWarps + warp) * 256;
        const uint32_t *bx_src = s_bx + (d * kWarps + warp) * 256;
        const bool orig = limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
        const uint32_t *m_ptr = orig ? params.orig_ptr[b][d] : params.modup[b][d];
        const int m_base = src_i + (!orig && aux ? params.modup_extra[b][d] : 0);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const uint32_t m = __ldg(m_ptr + m_base + v * 32);
          const uint32_t kb = bx_src[v * 32 + lane];
          const uint32_t ka = ax_src[v * 32 + lane];
          rb[v] = basic::Add(rb[v], basic::MultMontgomery(m, kb, q, qi), q);
          ra[v] = basic::Add(ra[v], basic::MultMontgomery(m, ka, q, qi), q);
        }
      }
      if (!aux && params.p_prod != nullptr && params.add_bx[b] != nullptr) {
#pragma unroll
        for (int v = 0; v < 8; ++v)
          rb[v] = basic::Add(
              rb[v], basic::MultMontgomery(__ldg(params.add_bx[b] + src_i + v * 32), pp, q, qi), q);
      }
      uint32_t *pb = s_perm_b + warp * 256;
      uint32_t *pa = s_perm_a + warp * 256;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        pb[v * 32 + lane] = rb[v];
        pa[v * 32 + lane] = ra[v];
      }
      __syncwarp();
      uint32_t *sb_ptr = s_sum_b + (warp * kBatch + b) * 256;
      uint32_t *sa_ptr = s_sum_a + (warp * kBatch + b) * 256;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t sl = hoist_fused::SourceWithinTile(
            out_x + static_cast<uint32_t>(v * 32 + lane), factor, log_degree);
        sb_ptr[v * 32 + lane] = basic::Add(sb_ptr[v * 32 + lane], pb[sl], q);
        sa_ptr[v * 32 + lane] = basic::Add(sa_ptr[v * 32 + lane], pa[sl], q);
      }
      __syncwarp();
    }
  }

#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    const uint32_t *sb_ptr = s_sum_b + (warp * kBatch + b) * 256;
    const uint32_t *sa_ptr = s_sum_a + (warp * kBatch + b) * 256;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int idx = out_first + v * 32 + lane;
      params.dst_b[b][idx] = sb_ptr[v * 32 + lane];
      params.dst_a[b][idx] = sa_ptr[v * 32 + lane];
    }
  }
}

// Each automorphism is a bijection within a limb. Successive rotations run
// on the same stream, so each thread exclusively owns its destination.
template <typename word>
__device__ __forceinline__ void AddRotationTerms(
    word &b, word &a, word *dst_b, word *dst_a, size_t dst_idx,
    word prime, make_signed_t<word> inv_prime, const word *p_prod,
    int prime_index, int num_q, const word *orig_b, const word *identity_ax,
    bool accumulate) {
  if (accumulate) {
    b = basic::Add(b, dst_b[dst_idx], prime);
    a = basic::Add(a, dst_a[dst_idx], prime);
  }
  if (identity_ax != nullptr && prime_index < num_q) {
    const word pp = p_prod[prime_index];
    b = basic::Add(b, basic::MultMontgomery(orig_b[dst_idx], pp, prime, inv_prime), prime);
    a = basic::Add(a, basic::MultMontgomery(identity_ax[dst_idx], pp, prime, inv_prime), prime);
  }
}

template <typename word, bool has_rx, bool do_permute, typename... Digits>
__global__ void MultKeyFusedStoredKernel(
    word *dst_b, word *dst_a, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes,
    const word *p_prod, const word *orig_b, const word *orig_a,
    uint32_t inv_galois_factor, bool accumulate, const word *identity_ax,
    const Digits... digits) {
  static_assert(sizeof...(Digits) > 0, "MultKeyFusedStoredKernel needs digits");
  using signed_word = make_signed_t<word>;
  const int log_degree = cm_log_degree();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);

  word res_b = 0;
  word res_a = 0;
  (
      [&] {
        const int key_idx = aux_part ? i + digits.key_extra : i;
        int mod_idx = aux_part ? i + digits.modup_extra : i;
        const word *m_ptr = digits.modup;
        if (digits.orig_ptr != nullptr && prime_index >= digits.orig_start &&
            prime_index < digits.orig_end) {
          m_ptr = digits.orig_ptr;
          mod_idx = i;
        }
        const word m = basic::StreamingLoad(m_ptr + mod_idx);
        const word kb = basic::StreamingLoad(digits.bx + key_idx);
        const word ka = basic::StreamingLoad(digits.ax + key_idx);
        res_b = basic::Add(res_b, basic::MultMontgomery(m, kb, prime, inv_prime),
                           prime);
        res_a = basic::Add(res_a, basic::MultMontgomery(m, ka, prime, inv_prime),
                           prime);
      }(),
      ...);

  if (!aux_part && p_prod != nullptr) {
    const word pp = basic::StreamingLoadConst(p_prod + prime_index);
    if (orig_b != nullptr) {
      const word ob = basic::StreamingLoad(orig_b + i);
      res_b = basic::Add(res_b, basic::MultMontgomery(ob, pp, prime, inv_prime),
                         prime);
    }
    if constexpr (has_rx) {
      if (orig_a != nullptr) {
        const word oa = basic::StreamingLoad(orig_a + i);
        res_a = basic::Add(
            res_a, basic::MultMontgomery(oa, pp, prime, inv_prime), prime);
      }
    }
  }

  int dst_idx = i;
  if constexpr (do_permute) {
    const int degree = 1 << log_degree;
    const uint32_t x_idx = static_cast<uint32_t>(i & (degree - 1));
    const uint32_t x_rev = basic::BitReverse(x_idx, log_degree + 1) + 1;
    const uint32_t dst_x =
        basic::BitReverse(x_rev * inv_galois_factor - 1, log_degree + 1);
    dst_idx = (prime_index << log_degree) + static_cast<int>(dst_x);
    AddRotationTerms(res_b, res_a, dst_b, dst_a, dst_idx, prime, inv_prime,
                     p_prod, prime_index, num_q_primes, orig_b, identity_ax, accumulate);
  }
  dst_b[dst_idx] = res_b;
  dst_a[dst_idx] = res_a;
}

template <typename word, bool use_original_slices, bool has_rx, bool do_permute>
__global__ void PAccumSeededKernel(word *dst_b, word *dst_a,
                                    const word *primes,
                                    const make_signed_t<word> *inv_primes,
                                    const uint64_t *mu_primes,
                                    int num_q_primes, int degree, int num_accum,
                                    int total_primes,
                                    int front_offset,
                                    SeededAccumInputs<word> inputs,
                                    const word *original_ptr,
                                    const word *p_prod,
                                    const word *orig_b,
                                    const word *orig_a,
                                    uint32_t inv_galois_factor, bool accumulate,
                                    const word *identity_ax,
                                    const uint32_t *bx_packed_meta) {
  extern __shared__ uint32_t s_perm_all[];
  const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const size_t i = (t >> 5) * 256 + static_cast<size_t>(lane);
  const size_t total = size_t(total_primes) * degree;
  if (i >= total) return;
  const int log_degree = cm_log_degree();
  const int prime_index = static_cast<int>(i >> log_degree);
  const word q = basic::StreamingLoadConst(primes + prime_index);
  const auto qi = basic::StreamingLoadConst(inv_primes + prime_index);
  const uint64_t mu = mu_primes
                          ? basic::StreamingLoadConst(mu_primes + prime_index)
                          : (~uint64_t{0} / static_cast<uint32_t>(q));
  const bool packed_bx =
      std::is_same_v<word, uint32_t> && (bx_packed_meta != nullptr);
  uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
  uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
  if (packed_bx) {
    const size_t key_i0 = i + (prime_index >= num_q_primes ? inputs.v[0].bx_extra : 0);
    const int evk_limb = static_cast<int>((key_i0 + static_cast<size_t>(front_offset)) >> log_degree);
    const uint32_t meta = basic::StreamingLoadConst(bx_packed_meta + evk_limb);
    const uint32_t limb_off = seeded::DecodePackedOffset(meta);
    pk_bw = seeded::DecodePackedBw(meta);
    pk_mask = (pk_bw == 32u) ? 0xFFFFFFFFu : ((1u << pk_bw) - 1u);
    const uint32_t bit_pos = static_cast<uint32_t>(lane) * pk_bw;
    pk_w_idx = bit_pos >> 5;
    pk_w_next = (pk_w_idx + 1u) & 31u;
    pk_b_off = bit_pos & 31u;
    const uint32_t tile_x = static_cast<uint32_t>(i & ~size_t(255)) & static_cast<uint32_t>(degree - 1);
    pk_tile_word_off = limb_off + (tile_x >> 5) * pk_bw;
  }
  word rb[8] = {};
  word ra[8] = {};
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    if (j >= num_accum) break;
    const auto &in = inputs.v[j];
    const size_t key_i = i + (prime_index >= num_q_primes ? in.bx_extra : 0);
    const size_t mod_i = i + (prime_index >= num_q_primes ? in.modup_extra : 0);
    const size_t absolute = key_i + static_cast<size_t>(front_offset);
    uint32_t random[8];
    seeded::Random8WithMuFast(
        random, in.seed,
        static_cast<uint32_t>((absolute >> 8) * 32u + (absolute & 31u)),
        static_cast<uint32_t>(in.digit), static_cast<uint32_t>(q), mu);
    const bool use_orig = use_original_slices && original_ptr != nullptr &&
                          prime_index >= in.orig_start &&
                          prime_index < in.orig_end;
    const word *digit_ptr = use_orig ? original_ptr : in.modup;
    const size_t digit_base = use_orig ? i : mod_i;
    const uint32_t *pk_slice =
        packed_bx ? (reinterpret_cast<const uint32_t *>(in.bx) + pk_tile_word_off) : nullptr;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const size_t offset = v * 32;
      const word m = basic::StreamingLoad(digit_ptr + digit_base + offset);
      word b;
      if constexpr (std::is_same_v<word, uint32_t>) {
        b = packed_bx
                ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                            pk_w_idx, pk_w_next, pk_b_off, lane)
                : basic::StreamingLoad(in.bx + key_i + offset);
      } else {
        b = basic::StreamingLoad(in.bx + key_i + offset);
      }
      rb[v] = basic::Add(rb[v], basic::MultMontgomery(m, b, q, qi), q);
      ra[v] = basic::Add(ra[v], basic::MultMontgomery(m, static_cast<word>(random[v]), q, qi), q);
    }
  }
  const bool add_orig = (prime_index < num_q_primes) && (p_prod != nullptr);
  const word pp = add_orig ? basic::StreamingLoadConst(p_prod + prime_index) : 0;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const size_t elem = i + v * 32;
    if (add_orig) {
      if (orig_b != nullptr) {
        const word ob = basic::StreamingLoad(orig_b + elem);
        rb[v] = basic::Add(rb[v], basic::MultMontgomery(ob, pp, q, qi), q);
      }
      if constexpr (has_rx) {
        if (orig_a != nullptr) {
          const word oa = basic::StreamingLoad(orig_a + elem);
          ra[v] = basic::Add(ra[v], basic::MultMontgomery(oa, pp, q, qi), q);
        }
      }
    }
  }
  if constexpr (do_permute) {
    if constexpr (std::is_same_v<word, uint32_t>) {
      uint32_t *s_perm = s_perm_all + warp * 256;
      const uint32_t src_x0 = static_cast<uint32_t>(i & ~size_t(255)) & static_cast<uint32_t>(degree - 1);
      const uint32_t dst_tile_x =
          basic::BitReverse((basic::BitReverse(src_x0, log_degree + 1) + 1u) *
                                inv_galois_factor -
                                1u,
                            log_degree + 1) &
          ~255u;
      const size_t out_base = (static_cast<size_t>(prime_index) << log_degree) +
                              dst_tile_x + static_cast<size_t>(lane);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t x_idx = src_x0 + static_cast<uint32_t>(v * 32 + lane);
        const uint32_t x_rev = basic::BitReverse(x_idx, log_degree + 1) + 1u;
        const uint32_t dst_local =
            basic::BitReverse(x_rev * inv_galois_factor - 1u, log_degree + 1) & 255u;
        s_perm[dst_local] = rb[v];
      }
      __syncwarp();
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        uint32_t val = s_perm[v * 32 + lane];
        const size_t dst_idx = out_base + static_cast<size_t>(v * 32);
        if (accumulate) val = basic::Add(val, dst_b[dst_idx], q);
        if (identity_ax != nullptr && prime_index < num_q_primes)
          val = basic::Add(val, basic::MultMontgomery(__ldg(orig_b + dst_idx), pp, q, qi), q);
        dst_b[dst_idx] = val;
      }
      __syncwarp();
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t x_idx = src_x0 + static_cast<uint32_t>(v * 32 + lane);
        const uint32_t x_rev = basic::BitReverse(x_idx, log_degree + 1) + 1u;
        const uint32_t dst_local =
            basic::BitReverse(x_rev * inv_galois_factor - 1u, log_degree + 1) & 255u;
        s_perm[dst_local] = ra[v];
      }
      __syncwarp();
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        uint32_t val = s_perm[v * 32 + lane];
        const size_t dst_idx = out_base + static_cast<size_t>(v * 32);
        if (accumulate) val = basic::Add(val, dst_a[dst_idx], q);
        if (identity_ax != nullptr && prime_index < num_q_primes)
          val = basic::Add(val, basic::MultMontgomery(__ldg(identity_ax + dst_idx), pp, q, qi), q);
        dst_a[dst_idx] = val;
      }
      __syncwarp();
    } else {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const size_t elem = i + v * 32;
        const uint32_t x_idx = static_cast<uint32_t>(elem & static_cast<size_t>(degree - 1));
        const uint32_t x_rev = basic::BitReverse(x_idx, log_degree + 1) + 1;
        const size_t dst_idx = (static_cast<size_t>(prime_index) << log_degree) +
                               basic::BitReverse(x_rev * inv_galois_factor - 1, log_degree + 1);
        AddRotationTerms(rb[v], ra[v], dst_b, dst_a, dst_idx, q, qi, p_prod,
                         prime_index, num_q_primes, orig_b, identity_ax, accumulate);
        dst_b[dst_idx] = rb[v];
        dst_a[dst_idx] = ra[v];
      }
    }
  } else {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const size_t elem = i + v * 32;
      dst_b[elem] = rb[v];
      dst_a[elem] = ra[v];
    }
  }
}

template <typename word>
__global__ void CPAccumSeededKernel(word *dst_b, word *dst_a,
                                    const word *primes,
                                    const make_signed_t<word> *inv_primes,
                                    int num_q_primes, int degree,
                                    int front_offset, int evk_total_count,
                                    int total_count, int num_accum,
                                    SeededAccumInputs<word> inputs) {
  using signed_word = make_signed_t<word>;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_count) return;
  int prime_index = i / degree;
  word prime = basic::StreamingLoadConst(primes + prime_index);
  signed_word inv_prime = basic::StreamingLoadConst(inv_primes + prime_index);
  bool aux = prime_index >= num_q_primes;
  const uint64_t mu = ~uint64_t{0} / static_cast<uint32_t>(prime);
  const uint64_t limit = mu * static_cast<uint32_t>(prime);
  word result_b = 0;
  word result_a = 0;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    if (k >= num_accum) break;
    const auto &in = inputs.v[k];
    int src_index = aux ? i + in.bx_extra : i;
    int common_index = aux ? i + in.modup_extra : i;
    word m = basic::StreamingLoad(in.modup + common_index);
    word bx = basic::StreamingLoad(in.bx + src_index);
    int evk_index = front_offset + (aux ? src_index : i);
    word ax;
    if constexpr (std::is_same_v<word, uint32_t>) {
      uint32_t random[8];
      const uint32_t absolute = static_cast<uint32_t>(evk_index);
      seeded::Random8WithMu(
          random, in.seed, (absolute >> 8) * 32u + (absolute & 31u),
          static_cast<uint32_t>(in.digit), static_cast<uint32_t>(prime), mu,
          limit);
      ax = random[(absolute >> 5) & 7u];
    } else {
      ax = 0;
    }
    result_b = basic::Add(result_b, basic::MultMontgomery(m, bx, prime, inv_prime), prime);
    result_a = basic::Add(result_a, basic::MultMontgomery(m, ax, prime, inv_prime), prime);
  }
  dst_b[i] = result_b;
  dst_a[i] = result_a;
}

template <typename word>
__global__ void FillSeededUniformKernel(word *dst, const word *primes,
                                        const uint64_t *mu_primes,
                                        int count, int degree,
                                        const uint32_t *seed, int digit) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = thread >> 5;
  const int lane = thread & 31;
  const int first = tile * 256 + lane;
  if (first >= count) return;
  uint32_t local_seed[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) local_seed[i] = seed[i];
  if constexpr (std::is_same_v<word, uint32_t>) {
    const int limb = first / degree;
    const uint32_t prime = basic::StreamingLoadConst(primes + limb);
    const uint64_t mu = mu_primes
                            ? basic::StreamingLoadConst(mu_primes + limb)
                            : (~uint64_t{0} / prime);
    if (first + 7 * 32 < count && ((first & (degree - 1)) + 7 * 32 < degree)) {
      uint32_t random[8];
      seeded::Random8WithMuFast(
          random, local_seed, static_cast<uint32_t>(tile * 32 + lane),
          static_cast<uint32_t>(digit), prime, mu);
#pragma unroll
      for (int v = 0; v < 8; ++v) dst[first + v * 32] = random[v];
    } else {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const int element = first + v * 32;
        if (element >= count) break;
        const int el_limb = element / degree;
        const uint32_t q = basic::StreamingLoadConst(primes + el_limb);
        const uint64_t el_mu = mu_primes
                                   ? basic::StreamingLoadConst(mu_primes + el_limb)
                                   : (~uint64_t{0} / q);
        uint32_t random[8];
        seeded::Random8WithMuFast(
            random, local_seed,
            static_cast<uint32_t>((element >> 8) * 32 + (element & 31)),
            static_cast<uint32_t>(digit), q, el_mu);
        dst[element] = random[(element >> 5) & 7];
      }
    }
  }
}

// ----- ElementWise functions ----- //

// The order of arguments is:
// Result PointerList
// Some metadata
// Input CPointerList

// dst = src_1 + src_2 + ... + src_last;
template <typename word, int num_poly, typename... PtrLists>
__global__ void Sum(OutputPtrList<word, num_poly> dst, const word *primes,
                    int num_q_primes, const PtrLists... srcs) {
  static_assert(sizeof...(PtrLists) > 0, "Sum must have at least one source");
  static_assert((std::is_same_v<PtrLists, InputPtrList<word, num_poly>> && ...),
                "Sum must have InputPtrList as the last source");

  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);

  word result[num_poly] = {0};
  bool aux_part = (prime_index >= num_q_primes);

  // We can use this lambda fold expression to expand the variadic template for
  // any function
  // int k = 0;
  (
      [&] {
        int src_index = i;
        if (aux_part) {
          src_index += srcs.extra_;
        }
#pragma unroll
        for (int j = 0; j < num_poly; j++) {
          const word src_value =
              basic::StreamingLoad(srcs.ptrs_[j] + src_index);
          result[j] = basic::Add(result[j], src_value, prime);
        }
        // ++k;
      }(),
      ...);

  // Store the result
#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    dst.ptrs_[j][i] = result[j];
  }
}

// dst = src_1 - src_2;
template <typename word, int num_poly>
__global__ void Sub(OutputPtrList<word, num_poly> dst, const word *primes,
                    int num_q_primes, const InputPtrList<word, num_poly> src1,
                    const InputPtrList<word, num_poly> src2) {
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  int src1_index = i;
  int src2_index = i;
  if (prime_index >= num_q_primes) {
    src1_index += src1.extra_;
    src2_index += src2.extra_;
  }

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const word src1_value = basic::StreamingLoad(src1.ptrs_[j] + src1_index);
    const word src2_value = basic::StreamingLoad(src2.ptrs_[j] + src2_index);
    dst.ptrs_[j][i] = basic::Sub(src1_value, src2_value, prime);
  }
}

// dst = -src;
template <typename word, int num_poly>
__global__ void Neg(OutputPtrList<word, num_poly> dst, const word *primes,
                    int num_q_primes, const InputPtrList<word, num_poly> src) {
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  int src_index = i;
  if (prime_index >= num_q_primes) {
    src_index += src.extra_;
  }

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const word src_value = basic::StreamingLoad(src.ptrs_[j] + src_index);
    dst.ptrs_[j][i] = basic::Negate(src_value, prime);
  }
}

// dst = src_1 * src_2;
template <typename word, int num_poly>
__global__ void Mult(OutputPtrList<word, num_poly> dst, const word *primes,
                     const make_signed_t<word> *inv_primes, int num_q_primes,
                     const InputPtrList<word, num_poly> src1,
                     const InputPtrList<word, num_poly> src2) {
  int log_degree = cm_log_degree();
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  int src1_index = i;
  int src2_index = i;
  if (prime_index >= num_q_primes) {
    src1_index += src1.extra_;
    src2_index += src2.extra_;
  }

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const Vec src1_value = Vec::Load(src1.ptrs_[j] + src1_index);
    const Vec src2_value = Vec::Load(src2.ptrs_[j] + src2_index);
    Vec result;
#pragma unroll
    for (int l = 0; l < width; ++l)
      result.lane[l] = basic::MultMontgomery(src1_value.lane[l], src2_value.lane[l], prime, inv_prime);
    result.Store(dst.ptrs_[j] + i);
  }
}

// dst = src - const_src;
template <typename word, int num_poly>
__global__ void AddConst(OutputPtrList<word, num_poly> dst, const word *primes,
                         int num_q_primes,
                         const InputPtrList<word, num_poly> src,
                         const InputPtrList<word, 1> const_src) {
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  int src_index = i;
  int const_src_index = prime_index;
  if (prime_index >= num_q_primes) {
    src_index += src.extra_;
    const_src_index += const_src.extra_;
  }
  const word const_src_value =
      basic::StreamingLoadConst(const_src.ptrs_[0] + const_src_index);

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const word src_value = basic::StreamingLoad(src.ptrs_[j] + src_index);
    dst.ptrs_[j][i] = basic::Add(src_value, const_src_value, prime);
  }
}

// dst = src - const_src;
template <typename word, int num_poly>
__global__ void SubConst(OutputPtrList<word, num_poly> dst, const word *primes,
                         int num_q_primes,
                         const InputPtrList<word, num_poly> src,
                         const InputPtrList<word, 1> const_src) {
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  int src_index = i;
  int const_src_index = prime_index;
  if (prime_index >= num_q_primes) {
    src_index += src.extra_;
    const_src_index += const_src.extra_;
  }
  const word const_src_value =
      basic::StreamingLoadConst(const_src.ptrs_[0] + const_src_index);

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const word src_value = basic::StreamingLoad(src.ptrs_[j] + src_index);
    dst.ptrs_[j][i] = basic::Sub(src_value, const_src_value, prime);
  }
}

// dst = const_src - src;
template <typename word, int num_poly>
__global__ void SubOppositeConst(OutputPtrList<word, num_poly> dst,
                                 const word *primes, int num_q_primes,
                                 const InputPtrList<word, num_poly> src,
                                 const InputPtrList<word, 1> const_src) {
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  int src_index = i;
  int const_src_index = prime_index;
  if (prime_index >= num_q_primes) {
    src_index += src.extra_;
    const_src_index += const_src.extra_;
  }
  const word const_src_value =
      basic::StreamingLoadConst(const_src.ptrs_[0] + const_src_index);

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const word src_value = basic::StreamingLoad(src.ptrs_[j] + src_index);
    dst.ptrs_[j][i] = basic::Sub(const_src_value, src_value, prime);
  }
}

// CAccum/PAccum version without src0
// PtrLists: CPAcuumInputPtrList
template <typename word, int num_poly, bool const_accum, typename... PtrLists>
__global__ void CPAccum(OutputPtrList<word, num_poly> dst, const word *primes,
                        const make_signed_t<word> *inv_primes, int num_q_primes,
                        const PtrLists... srcs) {
  static_assert(sizeof...(PtrLists) > 0,
                "CPAccum must have at least one source");
  static_assert(
      (std::is_same_v<PtrLists, CPAccumInputPtrList<word, num_poly>> && ...),
      "CPAccum must have CPAccumInputPtrList as the last source");

  using signed_word = make_signed_t<word>;
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);

  word result[num_poly] = {0};
  bool aux_part = (prime_index >= num_q_primes);

  // We can use this lambda fold expression to expand the variadic template
  // for any function
  (
      [&] {
        int src_index = i;
        int common_index;
        // CAccum vs. PAccum
        if constexpr (const_accum) {
          common_index = prime_index;
        } else {
          common_index = i;
        }
        if (aux_part) {
          src_index += srcs.extra_;
          common_index += srcs.common_extra_;
        }
        word common_temp = 0;
        // CAccum vs. PAccum
        if constexpr (const_accum) {
          common_temp =
              basic::StreamingLoadConst(srcs.common_ptr_ + common_index);
        } else {
          const word *common_ptr = srcs.common_ptr_;
          if (srcs.orig_ptr_ != nullptr &&
              prime_index >= srcs.orig_start_ && prime_index < srcs.orig_end_) {
            common_ptr = srcs.orig_ptr_;
            common_index = i;
          }
          common_temp = basic::StreamingLoad(common_ptr + common_index);
        }

#pragma unroll
        for (int j = 0; j < num_poly; j++) {
          const word src_value =
              basic::StreamingLoad(srcs.ptrs_[j] + src_index);
          word mult =
              basic::MultMontgomery(common_temp, src_value, prime, inv_prime);
          result[j] = basic::Add(result[j], mult, prime);
        }
      }(),
      ...);

// Store the result
#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    dst.ptrs_[j][i] = result[j];
  }
}

// CAccum/PAccum version with src0
// PtrLists: CPAccumInputPtrList
template <typename word, int num_poly, bool const_accum, typename... PtrLists>
__global__ void CPAccumAdd(OutputPtrList<word, num_poly> dst,
                           const word *primes,
                           const make_signed_t<word> *inv_primes,
                           int num_q_primes,
                           const InputPtrList<word, num_poly> src0,
                           const PtrLists... srcs) {
  static_assert(sizeof...(PtrLists) > 0,
                "CPAccumAdd must have at least one source");
  static_assert(
      (std::is_same_v<PtrLists, CPAccumInputPtrList<word, num_poly>> && ...),
      "CPAccumAdd must have CPAccumInputPtrList as the last source");

  using signed_word = make_signed_t<word>;
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);

  word result[num_poly] = {0};
  bool aux_part = (prime_index >= num_q_primes);

  // Only this part is different from the upper version
  int src0_index = i;
  if (aux_part) {
    src0_index += src0.extra_;
  }
#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    result[j] = basic::StreamingLoad(src0.ptrs_[j] + src0_index);
  }

  // We can use this lambda fold expression to expand the variadic template
  // for any function
  (
      [&] {
        int src_index = i;
        int common_index;
        // CAccum vs. PAccum
        if constexpr (const_accum) {
          common_index = prime_index;
        } else {
          common_index = i;
        }
        if (aux_part) {
          src_index += srcs.extra_;
          common_index += srcs.common_extra_;
        }
        word common_temp = 0;
        // CAccum vs. PAccum
        if constexpr (const_accum) {
          common_temp =
              basic::StreamingLoadConst(srcs.common_ptr_ + common_index);
        } else {
          const word *common_ptr = srcs.common_ptr_;
          if (srcs.orig_ptr_ != nullptr &&
              prime_index >= srcs.orig_start_ && prime_index < srcs.orig_end_) {
            common_ptr = srcs.orig_ptr_;
            common_index = i;
          }
          common_temp = basic::StreamingLoad(common_ptr + common_index);
        }

#pragma unroll
        for (int j = 0; j < num_poly; j++) {
          const word src_value =
              basic::StreamingLoad(srcs.ptrs_[j] + src_index);
          word mult =
              basic::MultMontgomery(common_temp, src_value, prime, inv_prime);
          result[j] = basic::Add(result[j], mult, prime);
        }
      }(),
      ...);

// Store the result
#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    dst.ptrs_[j][i] = result[j];
  }
}

// dst = permute(src1, r1) + permute(src2, r2) + ... + permute(src_last,
// r_last); {src1, r1} embedded in a single PtrList
template <typename word, int num_poly, typename... PtrLists>
__global__ void Permute(OutputPtrList<word, num_poly> dst, int num_q_primes,
                        const PermuteInputPtrList<word, num_poly> src1) {
  int log_degree = cm_log_degree();
  int degree = 1 << log_degree;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  uint32_t x_idx = i & (degree - 1);
  uint32_t x_idx_rev = basic::BitReverse(x_idx, log_degree + 1) + 1;

  uint32_t gf = src1.galois_factor_;
  int src1_idx = (prime_index << log_degree) +
                 basic::BitReverse(x_idx_rev * gf - 1, log_degree + 1);
  if (prime_index >= num_q_primes) {
    src1_idx += src1.extra_;
  }

  for (int j = 0; j < num_poly; j++) {
    const word src1_value = basic::StreamingLoad(src1.ptrs_[j] + src1_idx);
    dst.ptrs_[j][i] = src1_value;
  }
}

// dst = permute(src1, r1) + permute(src2, r2) + ... + permute(src_last,
// r_last); {src1, r1} embedded in a single PtrList
template <typename word, int num_poly, typename... PtrLists>
__global__ void PermuteAccum(OutputPtrList<word, num_poly> dst,
                             const word *primes, int num_q_primes,
                             const PtrLists... srcs) {
  static_assert(sizeof...(PtrLists) > 0,
                "PermuteAccum must have at least two srcs");
  static_assert(
      (std::is_same_v<PtrLists, PermuteInputPtrList<word, num_poly>> && ...),
      "PermuteAccum must have PermuteInputPtrList as the last src");

  int log_degree = cm_log_degree();
  int degree = 1 << log_degree;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  uint32_t x_idx = i & (degree - 1);
  uint32_t x_idx_rev = basic::BitReverse(x_idx, log_degree + 1) + 1;
  const word prime = basic::StreamingLoadConst(primes + prime_index);

  word result[num_poly] = {0};
  bool aux_part = (prime_index >= num_q_primes);
  int y_offset = prime_index << log_degree;

  // We can use this lambda fold expression to expand the variadic template
  // for any function
  (
      [&] {
        uint32_t gf = srcs.galois_factor_;
        int src_idx = basic::BitReverse(x_idx_rev * gf - 1, log_degree + 1);
        if (aux_part) {
          src_idx += srcs.extra_;
        }
#pragma unroll
        for (int j = 0; j < num_poly; j++) {
          // This is somehow coalesced
          const word src_value =
              basic::StreamingLoad(srcs.ptrs_[j] + src_idx + y_offset);
          result[j] = basic::Add(result[j], src_value, prime);
        }
      }(),
      ...);

// Store the result
#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    dst.ptrs_[j][i] = result[j];
  }
}

// dst = src0 + permute(src1, r1) + permute(src2, r2) + ... + permute(src_last,
// r_last); {src1, r1} embedded in a single PtrList
template <typename word, int num_poly, typename... PtrLists>
__global__ void PermuteAccumAdd(OutputPtrList<word, num_poly> dst,
                                const word *primes, int num_q_primes,
                                const InputPtrList<word, num_poly> src0,
                                const PtrLists... srcs) {
  static_assert(sizeof...(PtrLists) > 0,
                "PermuteAccum must have at least two srcs");
  static_assert(
      (std::is_same_v<PtrLists, PermuteInputPtrList<word, num_poly>> && ...),
      "PermuteAccum must have PermuteInputPtrList as the last src");

  int log_degree = cm_log_degree();
  int degree = 1 << log_degree;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  uint32_t x_idx = i & (degree - 1);
  uint32_t x_idx_rev = basic::BitReverse(x_idx, log_degree + 1) + 1;
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  bool aux_part = (prime_index >= num_q_primes);

  word result[num_poly];
  int src0_index = i;
  if (aux_part) {
    src0_index += src0.extra_;
  }
#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    result[j] = basic::StreamingLoad(src0.ptrs_[j] + src0_index);
  }

  int y_offset = prime_index << log_degree;

  // We can use this lambda fold expression to expand the variadic template
  // for any function
  (
      [&] {
        uint32_t gf = srcs.galois_factor_;
        int src_idx = basic::BitReverse(x_idx_rev * gf - 1, log_degree + 1);
        if (aux_part) {
          src_idx += srcs.extra_;
        }
#pragma unroll
        for (int j = 0; j < num_poly; j++) {
          // This is somehow coalesced
          const word src_value =
              basic::StreamingLoad(srcs.ptrs_[j] + src_idx + y_offset);
          result[j] = basic::Add(result[j], src_value, prime);
        }
      }(),
      ...);

// Store the result
#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    dst.ptrs_[j][i] = result[j];
  }
}

// (dst_bx, dst_ax, dst_rx) = (b1 * b2, b1 * a2 + a1 * b2, a1 * a2);
template <int width, typename word>
__device__ __forceinline__ void TensorProduct(OutputPtrList<word, 3> dst, const word *primes,
                       const make_signed_t<word> *inv_primes, int num_q_primes,
                       const InputPtrList<word, 2> src1,
                       const InputPtrList<word, 2> src2) {
  using signed_word = make_signed_t<word>;
  int log_degree = cm_log_degree();
  using Vec = Coefficients<word, width>;
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  int src1_index = i;
  int src2_index = i;
  if (prime_index >= num_q_primes) {
    src1_index += src1.extra_;
    src2_index += src2.extra_;
  }

  // Load everything first
  const Vec b1 = Vec::Load(src1.ptrs_[0] + src1_index);
  const Vec a1 = Vec::Load(src1.ptrs_[1] + src1_index);
  const Vec b2 = Vec::Load(src2.ptrs_[0] + src2_index);
  const Vec a2 = Vec::Load(src2.ptrs_[1] + src2_index);

  Vec rb, ra, rr;
#pragma unroll
  for (int l = 0; l < width; ++l) {
    // karatsuba multiplication
    signed_word b1_plus_a1 = (b1.lane[l] - prime) + a1.lane[l];  // [-q, q - 2] range
    signed_word b2_plus_a2 = (b2.lane[l] - prime) + a2.lane[l];  // [-q, q - 2] range
    // [-q(q-2), q^2] range for the multiplication
    auto a_mult = basic::detail::__mult_wide<signed_word>(b1_plus_a1, b2_plus_a2);
    word new_ax = basic::ReduceMontgomery(a_mult, prime, inv_prime);

    word b1_times_b2 = basic::MultMontgomery<word>(b1.lane[l], b2.lane[l], prime, inv_prime);
    word a1_times_a2 = basic::MultMontgomery<word>(a1.lane[l], a2.lane[l], prime, inv_prime);
    // [-q^2 + 2, q^2] range
    new_ax = basic::Sub(new_ax, b1_times_b2, prime);
    new_ax = basic::Sub(new_ax, a1_times_a2, prime);

    // bx, ax, rx
    rb.lane[l] = b1_times_b2;
    ra.lane[l] = new_ax;
    rr.lane[l] = a1_times_a2;
  }
  rb.Store(dst.ptrs_[0] + i);
  ra.Store(dst.ptrs_[1] + i);
  rr.Store(dst.ptrs_[2] + i);
}

template <typename word>
__global__ void Tensor(OutputPtrList<word, 3> dst, const word *primes,
                       const make_signed_t<word> *inv_primes, int num_q_primes,
                       const InputPtrList<word, 2> src1,
                       const InputPtrList<word, 2> src2) {
  TensorProduct<1>(dst, primes, inv_primes, num_q_primes, src1, src2);
}

template <typename word>
struct TensorBatchPointers {
  OutputPtrList<word, 3> dst[16];
  InputPtrList<word, 2> lhs[16], rhs[16];
};

template <typename word>
__global__ void TensorBatch(const __grid_constant__ TensorBatchPointers<word> ptrs,
                            const word *primes, const make_signed_t<word> *inv_primes,
                            int num_q) {
  const int b = blockIdx.z;
  TensorProduct<elem_width<word>>(ptrs.dst[b], primes, inv_primes, num_q, ptrs.lhs[b], ptrs.rhs[b]);
}

// (dst_bx, dst_ax, dst_rx) = a * (x * y) + b.  The operands are represented
// as (b, a) pairs and all values are loaded before writing, allowing dst to
// alias either input.  Q includes terminal primes in PrismMoE, so this kernel
// intentionally iterates over every Q limb and only excludes auxiliary limbs
// at the host entry point.
template <typename word>
__global__ void TensorConstAdd(OutputPtrList<word, 3> dst, const word *primes,
                               const make_signed_t<word> *inv_primes,
                               InputPtrList<word, 2> x,
                               InputPtrList<word, 2> y, const word *a,
                               const word *b) {
  using signed_word = make_signed_t<word>;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int limb = i >> cm_log_degree();
  const word prime = basic::StreamingLoadConst(primes + limb);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + limb);
  const word factor = basic::StreamingLoadConst(a + limb);
  const word addend = basic::StreamingLoadConst(b + limb);

  const word xb = basic::StreamingLoad(x.ptrs_[0] + i);
  const word xa = basic::StreamingLoad(x.ptrs_[1] + i);
  const signed_word yb = basic::StreamingLoad(y.ptrs_[0] + i);
  const signed_word ya = basic::StreamingLoad(y.ptrs_[1] + i);
  const signed_word b1 = basic::Add(
      word{0}, basic::MultMontgomery(factor, xb, prime, inv_prime), prime);
  const signed_word a1 = basic::Add(
      word{0}, basic::MultMontgomery(factor, xa, prime, inv_prime), prime);
  const signed_word b1_plus_a1 = (b1 - prime) + a1;
  const signed_word yb_plus_ya = (yb - prime) + ya;
  auto wide = basic::detail::__mult_wide<signed_word>(b1_plus_a1,
                                                       yb_plus_ya);
  word ax = basic::ReduceMontgomery(wide, prime, inv_prime);
  const word bx = basic::MultMontgomery<word>(b1, yb, prime, inv_prime);
  const word rx = basic::MultMontgomery<word>(a1, ya, prime, inv_prime);
  ax = basic::Sub(ax, bx, prime);
  ax = basic::Sub(ax, rx, prime);
  dst.ptrs_[0][i] = basic::Add(bx, addend, prime);
  dst.ptrs_[1][i] = ax;
  dst.ptrs_[2][i] = rx;
}

// dst = src_1 - src_2;
template <typename word /*, int num_poly = 2*/>
__global__ void TensorSquare(OutputPtrList<word, 3> dst, const word *primes,
                             const make_signed_t<word> *inv_primes,
                             int num_q_primes,
                             const InputPtrList<word, 2> src1) {
  using signed_word = make_signed_t<word>;
  int log_degree = cm_log_degree();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  int src1_index = i;
  if (prime_index >= num_q_primes) {
    src1_index += src1.extra_;
  }

  // Load everything first
  word b1 = basic::StreamingLoad(src1.ptrs_[0] + src1_index);
  word a1 = basic::StreamingLoad(src1.ptrs_[1] + src1_index);

  // bx, ax, rx
  dst.ptrs_[0][i] = basic::MultMontgomery<word>(b1, b1, prime, inv_prime);
  word b1_times_a1 = basic::MultMontgomery<word>(b1, a1, prime, inv_prime);
  dst.ptrs_[1][i] = basic::Add<word>(b1_times_a1, b1_times_a1, prime);
  dst.ptrs_[2][i] = basic::MultMontgomery<word>(a1, a1, prime, inv_prime);
}

// Special kernels for bootstrapping

template <typename word>
__global__ void ModUpToMax1(word *dst, const word *primes, const word q0,
                            const word *src) {
  int log_degree = cm_log_degree();
  int degree = 1 << log_degree;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  int degree_idx = i & (degree - 1);
  const word prime = basic::StreamingLoadConst(primes + prime_index);

  word res = basic::StreamingLoad(src + degree_idx);
  res = res % prime;
  dst[i] = res;
}

template <typename word>
__global__ void ModUpToMax2(word *dst, const word *primes, const word q0,
                            const word q1, const word *src) {
  using signed_word = make_signed_t<word>;
  using signed_d_word = make_signed_double_word_t<word>;

  int log_degree = cm_log_degree();
  int degree = 1 << log_degree;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  int degree_idx = i & (degree - 1);
  const word prime = basic::StreamingLoadConst(primes + prime_index);

  signed_d_word q_prod = basic::detail::__mult_wide(q0, q1);
  signed_d_word half_q_prod = (q_prod >> 1);

  word src0 = basic::StreamingLoad(src + degree_idx);
  word src1 = basic::StreamingLoad(src + degree_idx + degree);
  signed_d_word res = basic::detail::__mult_wide(src0, q1) +
                      basic::detail::__mult_wide(src1, q0);

  // res is in range [0, 2 * q0q1 - 1]
  // convert it into (-q0q1 / 2, q0q1 / 2)
  if (res >= q_prod) res -= q_prod;
  if (res > half_q_prod) res -= q_prod;
  auto reduced =
      static_cast<signed_word>(res % static_cast<signed_d_word>(prime));
  if (reduced < 0) reduced += prime;
  dst[i] = reduced;
}

template <typename word, int num_poly>
__global__ void MultImaginaryUnit(OutputPtrList<word, num_poly> dst,
                                  const word *primes,
                                  const make_signed_t<word> *inv_primes,
                                  int num_q_primes,
                                  const InputPtrList<word, num_poly> src,
                                  const InputPtrList<word, 1> i_unit) {
  int log_degree = cm_log_degree();
  int half_degree = 1 << (log_degree - 1);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const word inv_prime = basic::StreamingLoadConst(inv_primes + prime_index);

  int src_index = i;
  int i_unit_index = prime_index << log_degree;
  if (prime_index >= num_q_primes) {
    i_unit_index += i_unit.extra_;
    src_index += src.extra_;
  }

  word psi_n_over_2 =
      basic::StreamingLoadConst(i_unit.ptrs_[0] + (prime_index << log_degree));
  if (i & half_degree) {  // if (degree_idx >= half_degree)
    psi_n_over_2 = prime - psi_n_over_2;
  }

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    word src_value = basic::StreamingLoad(src.ptrs_[j] + src_index);
    dst.ptrs_[j][i] =
        basic::MultMontgomery(src_value, psi_n_over_2, prime, inv_prime);
  }
}

}  // namespace kernel

template <typename word>
ElementWiseHandler<word>::ElementWiseHandler(const Parameter<word> &param)
    : param_{param} {
  AssertTrue(param_.degree_ % kernel_block_dim_ == 0,
             "Invalid kernel block dim");
  if (!cm_populated_) {
    PopulateConstantMemory(param_);
    cm_populated_ = true;
  }
}

template <typename word>
void ElementWiseHandler<word>::AssertNPMatch(std::vector<DvView<word>> &dst,
                                             const NPInfo &np) const {
  int num_q_primes = np.num_main_ + np.num_ter_;
  int num_total_primes = np.GetNumTotal();
  for (const auto &dv_view : dst) {
    AssertTrue(dv_view.QSize() == num_q_primes * param_.degree_,
               "QSize mismatch");
    AssertTrue(dv_view.TotalSize() == num_total_primes * param_.degree_,
               "TotalSize mismatch");
  }
}

template <typename word>
void ElementWiseHandler<word>::Add(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const std::vector<DvConstView<word>> &src2) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()) &&
                 num_poly == static_cast<int>(src2.size()),
             "Add: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "Add: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, j> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;

    kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, num_q_primes, src1_ptr_list, src2_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::Sub(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const std::vector<DvConstView<word>> &src2) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()) &&
                 num_poly == static_cast<int>(src2.size()),
             "Sub: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "Sub: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, j> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;

    kernel::Sub<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, num_q_primes, src1_ptr_list, src2_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::Neg(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()),
             "Neg: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "Neg: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;

    kernel::Neg<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, num_q_primes, src1_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::Mult(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const std::vector<DvConstView<word>> &src2) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()) &&
                 num_poly == static_cast<int>(src2.size()),
             "Mult: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "Mult: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = param_.GetInvPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, j> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;

    kernel::Mult<word, j><<<grid_dim / kernel::elem_width<word>, kernel_block_dim_>>>(
        dst_ptr_list, primes, inv_primes, num_q_primes, src1_ptr_list,
        src2_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::PMult(std::vector<DvView<word>> &dst,
                                     const NPInfo &np,
                                     const std::vector<DvConstView<word>> &src1,
                                     const DvConstView<word> &src2) const {
  CPAccumWorker<false>(dst, np, {src1}, {src2});
}

template <typename word>
void ElementWiseHandler<word>::AddConst(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const DvConstView<word> &src_const) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()),
             "AddConst: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "AddConst: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> src_const_ptr_list(src_const);
    src_const_ptr_list.extra_ = src_const.QSize() - num_q_primes;

    kernel::AddConst<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, num_q_primes, src1_ptr_list, src_const_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::SubConst(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const DvConstView<word> &src_const) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()),
             "SubConst: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "SubConst: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> src_const_ptr_list(src_const);
    src_const_ptr_list.extra_ = src_const.QSize() - num_q_primes;

    kernel::SubConst<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, num_q_primes, src1_ptr_list, src_const_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::SubOppositeConst(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const DvConstView<word> &src_const) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()),
             "SubOppositeConst: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "SubOppositeConst: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> src_const_ptr_list(src_const);
    src_const_ptr_list.extra_ = src_const.QSize() - num_q_primes;

    kernel::SubOppositeConst<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, num_q_primes, src1_ptr_list, src_const_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::MultConst(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const DvConstView<word> &src_const) const {
  CPAccumWorker<true>(dst, np, {src1}, {src_const});
}

template <typename word>
void ElementWiseHandler<word>::TensorConstAdd(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &x,
    const std::vector<DvConstView<word>> &y,
    const DvConstView<word> &a, const DvConstView<word> &b,
    cudaStream_t stream) const {
  AssertTrue(np.num_aux_ == 0,
             "TensorConstAdd: auxiliary-prime limbs are unsupported");
  AssertTrue(dst.size() == 3 && x.size() == 2 && y.size() == 2,
             "TensorConstAdd: invalid component count");
  AssertNPMatch(dst, np);
  const int words = np.GetNumQ() * param_.degree_;
  for (const auto &input : x)
    AssertTrue(input.QSize() >= words, "TensorConstAdd: short x");
  for (const auto &input : y)
    AssertTrue(input.QSize() >= words, "TensorConstAdd: short y");
  AssertTrue(a.QSize() == np.GetNumQ() && b.QSize() == np.GetNumQ(),
             "TensorConstAdd: constant size mismatch");
  const int grid_dim = (words + kernel_block_dim_ - 1) / kernel_block_dim_;
  kernel::TensorConstAdd<word><<<grid_dim, kernel_block_dim_, 0, stream>>>(
      OutputPtrList<word, 3>(dst), param_.GetPrimesPtr(np),
      param_.GetInvPrimesPtr(np), InputPtrList<word, 2>(x),
      InputPtrList<word, 2>(y), a.data(), b.data());
}

template <typename word>
void ElementWiseHandler<word>::Tensor(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const std::vector<DvConstView<word>> &src2) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(dst.size() == 3 && src1.size() == 2 && src2.size() == 2,
             "Tensor: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = param_.GetInvPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  OutputPtrList<word, 3> dst_ptr_list(dst);
  InputPtrList<word, 2> src1_ptr_list(src1);
  src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;

  if (src1.at(0).data() == src2.at(0).data() &&
      src1.at(1).data() == src2.at(1).data()) {
    kernel::TensorSquare<word><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, inv_primes, num_q_primes, src1_ptr_list);
  } else {
    InputPtrList<word, 2> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;
    kernel::Tensor<word><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, inv_primes, num_q_primes, src1_ptr_list,
        src2_ptr_list);
  }
}

template <typename word>
void ElementWiseHandler<word>::TensorBatch(
    std::vector<std::vector<DvView<word>>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &lhs,
    const std::vector<std::vector<DvConstView<word>>> &rhs) const {
  AssertTrue(dst.size() == lhs.size() && dst.size() == rhs.size(),
             "TensorBatch: incompatible batch sizes");
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  for (size_t base = 0; base < dst.size(); base += 16) {
    const int count = std::min<size_t>(16, dst.size() - base);
    kernel::TensorBatchPointers<word> ptrs{};
    for (int b = 0; b < count; ++b) {
      const auto i = base + b;
      AssertNPMatch(dst[i], np);
      ptrs.dst[b] = OutputPtrList<word, 3>(dst[i]);
      ptrs.lhs[b] = InputPtrList<word, 2>(lhs[i]);
      ptrs.rhs[b] = InputPtrList<word, 2>(rhs[i]);
      ptrs.lhs[b].extra_ = lhs[i][0].QSize() - q_size;
      ptrs.rhs[b].extra_ = rhs[i][0].QSize() - q_size;
    }
    kernel::TensorBatch<<<dim3(blocks, 1, count), kernel_block_dim_>>>(
        ptrs, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np), num_q);
  }
}

template <typename word>
uint32_t ElementWiseHandler<word>::PermuteAmountToGaloisFactor(
    int permute_amount) const {
  if (permute_amount == -1) {
    return 2 * param_.degree_ - 1;
  }
  AssertTrue(permute_amount >= 0 && permute_amount <= param_.degree_ / 2,
             "Permute: Invalid permute amount");
  return param_.GetGaloisFactor(permute_amount);
}

template <typename word>
void ElementWiseHandler<word>::Permute(
    std::vector<DvView<word>> &dst, const NPInfo &np, int permute_amount,
    const std::vector<DvConstView<word>> &src1) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()),
             "Permute: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "Permute: Invalid number of polynomials");
  for (int i = 0; i < num_poly; i++) {
    AssertTrue(dst.at(i).data() != src1.at(i).data(),
               "Permute does not support inplace operation");
  }
  AssertNPMatch(dst, np);

  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;
  int half_degree = param_.degree_ / 2;

  // dim3 grid_dim(param_.degree_ / kernel_block_dim_, np.GetNumTotal());
  auto galois_factor = PermuteAmountToGaloisFactor(permute_amount);
  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    PermuteInputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    src1_ptr_list.galois_factor_ = galois_factor;

    kernel::Permute<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, num_q_primes, src1_ptr_list);
  });
}

template <typename word>
void ElementWiseHandler<word>::PermuteAccum(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<int> &permute_amounts,
    const std::vector<std::vector<DvConstView<word>>> &srcs) const {
  if (kOptimizeAutomorphism) {
    PermuteAccumWorker(dst, np, permute_amounts, srcs);
    return;
  }

  // Naive repetition of Permute and add
  int num_poly = dst.size();
  int num_accum = permute_amounts.size();

  bool has_extra_ct = (static_cast<int>(srcs.size()) == num_accum + 1);
  AssertTrue(num_accum == static_cast<int>(srcs.size()) || has_extra_ct,
             "PermuteAccum: Incompatible srcs/permute_amounts size");

  std::vector<DeviceVector<word>> tmp;
  std::vector<DvView<word>> tmp_view;
  std::vector<DvConstView<word>> tmp_const_view;
  std::vector<DvConstView<word>> dst_const_view;
  for (int i = 0; i < num_poly; i++) {
    tmp.emplace_back(dst.at(i).TotalSize());
    tmp_view.push_back(tmp.at(i).View(dst.at(i).AuxSize()));
    tmp_const_view.push_back(tmp.at(i).ConstView(dst.at(i).AuxSize()));
    dst_const_view.emplace_back(dst.at(i));
  }

  // first iteration
  int per = permute_amounts.at(0);
  const std::vector<DvConstView<word>> *prev_accum = &(srcs.at(0));
  if (per != 0) {
    if (has_extra_ct) {
      Permute(tmp_view, np, per, srcs.at(0));
      Add(dst, np, tmp_const_view, srcs.back());
    } else {
      Permute(tmp_view, np, per, srcs.at(0));
    }
    prev_accum = &dst_const_view;
  } else {
    if (has_extra_ct) {
      Add(dst, np, *prev_accum, srcs.back());
      prev_accum = &dst_const_view;
    }
  }
  for (int i = 1; i < num_accum; i++) {
    per = permute_amounts.at(i);
    if (per != 0) {
      Permute(tmp_view, np, per, srcs.at(i));
      Add(dst, np, tmp_const_view, *prev_accum);
    } else {
      Add(dst, np, srcs.at(i), *prev_accum);
    }
    prev_accum = &dst_const_view;
  }
}

template <typename word>
void ElementWiseHandler<word>::PermuteAccumWorker(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<int> &permute_amounts,
    const std::vector<std::vector<DvConstView<word>>> &srcs) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "PermuteAccum: Invalid number of polynomials");

  int num_accum = permute_amounts.size();

  if (num_accum > max_num_accum_) {
    // Prepare temporary result DV
    std::vector<DeviceVector<word>> temp;
    std::vector<DvView<word>> temp_view;
    std::vector<DvConstView<word>> temp_const_view;
    for (int i = 0; i < num_poly; i++) {
      temp.emplace_back(dst.at(i).TotalSize());
      temp_view.push_back(temp.at(i).View(dst.at(i).AuxSize()));
      temp_const_view.push_back(temp.at(i).ConstView(dst.at(i).AuxSize()));
    }

    // Split the srcs/permute_amounts into front and back
    std::vector<std::vector<DvConstView<word>>> srcs_front(
        srcs.begin(), srcs.begin() + max_num_accum_);
    srcs_front.push_back(temp_const_view);
    std::vector<std::vector<DvConstView<word>>> srcs_back(
        srcs.begin() + max_num_accum_, srcs.end());
    std::vector<int> permute_front(permute_amounts.begin(),
                                   permute_amounts.begin() + max_num_accum_);
    std::vector<int> permute_back(permute_amounts.begin() + max_num_accum_,
                                  permute_amounts.end());

    // Recursive call to accumulate the front and back
    PermuteAccum(temp_view, np, permute_back, srcs_back);
    PermuteAccum(dst, np, permute_front, srcs_front);
    return;
  }

  // Some sanity checks
  int num_ct = srcs.size();
  bool has_extra_ct = (num_ct == num_accum + 1);

  AssertTrue(num_accum > 0 && (num_accum == num_ct || has_extra_ct),
             "PermuteAccum: Invalid number of accumulations");
  for (int i = 0; i < num_accum; i++) {
    const auto &src = srcs.at(i);
    AssertTrue(num_poly == static_cast<int>(src.size()),
               "PermuteAccum: Incompatible dst/src size");
    for (int j = 0; j < num_poly; j++) {
      AssertTrue(dst.at(j).data() != src.at(j).data(),
                 "PermuteAccum does not support inplace operation");
    }
  }
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  int half_degree = param_.degree_ / 2;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;

    // Prepare PtrList objects
    OutputPtrList<word, j> dst_ptr_list(dst);
    std::vector<PermuteInputPtrList<word, j>> src_ptr_list;
    for (int i = 0; i < num_accum; i++) {
      const auto &src_i = srcs.at(i);
      src_ptr_list.emplace_back(src_i);
      src_ptr_list.back().extra_ = src_i.at(0).QSize() - q_size;
      src_ptr_list.back().galois_factor_ =
          PermuteAmountToGaloisFactor(permute_amounts.at(i));
    }

    if (has_extra_ct) {
      InputPtrList<word, j> extra_ct(srcs.back());
      extra_ct.extra_ = srcs.back().at(0).QSize() - q_size;

      // Hard-coded kernel launch
      switch (num_accum) {
        case 1:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0]);
          break;
        case 2:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1]);
          break;
        case 3:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2]);
          break;
        case 4:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3]);
          break;
        case 5:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4]);
          break;
        case 6:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5]);
          break;
        case 7:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5], src_ptr_list[6]);
          break;
        case 8:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5], src_ptr_list[6],
              src_ptr_list[7]);
          break;
        default:
          Fail("PermuteAccum: Invalid number of accumulations");
          break;
      }
    } else {
      // Hard-coded kernel launch
      switch (num_accum) {
        case 1:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0]);
          break;
        case 2:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1]);
          break;
        case 3:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2]);
          break;
        case 4:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3]);
          break;
        case 5:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4]);
          break;
        case 6:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5]);
          break;
        case 7:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5], src_ptr_list[6]);
          break;
        case 8:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5], src_ptr_list[6],
              src_ptr_list[7]);
          break;
        default:
          Fail("PermuteAccum: Invalid number of accumulations");
          break;
      }
    }
  });
}

template <typename word>
void ElementWiseHandler<word>::Accum(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &srcs) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "Accum: Invalid number of polynomials");

  int num_accum = srcs.size();

  if (num_accum > max_num_accum_) {
    // Prepare temporary result DV
    std::vector<DeviceVector<word>> temp;
    std::vector<DvView<word>> temp_view;
    std::vector<DvConstView<word>> temp_const_view;
    for (int i = 0; i < num_poly; i++) {
      temp.emplace_back(dst.at(i).TotalSize());
      temp_view.push_back(temp.at(i).View(dst.at(i).AuxSize()));
      temp_const_view.push_back(temp.at(i).ConstView(dst.at(i).AuxSize()));
    }

    // Split the srcs/permute_amounts into front and back
    std::vector<std::vector<DvConstView<word>>> srcs_front(
        srcs.begin(), srcs.begin() + max_num_accum_ - 1);
    srcs_front.push_back(temp_const_view);
    std::vector<std::vector<DvConstView<word>>> srcs_back(
        srcs.begin() + max_num_accum_ - 1, srcs.end());

    // Recursive call to accumulate the front and back
    Accum(temp_view, np, srcs_back);
    Accum(dst, np, srcs_front);
    return;
  }

  // Some sanity checks
  AssertTrue(num_accum > 1, "Accum: Invalid number of accumulations");
  for (int i = 0; i < num_accum; i++) {
    const auto &src = srcs.at(i);
    AssertTrue(num_poly == static_cast<int>(src.size()),
               "Accum: Incompatible dst/src size");
  }

  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;

    // Preparing PtrList objects
    OutputPtrList<word, j> dst_ptr_list(dst);
    std::vector<InputPtrList<word, j>> src_ptr_list;
    for (int i = 0; i < num_accum; i++) {
      const auto &src_i = srcs.at(i);
      src_ptr_list.emplace_back(src_i);
      src_ptr_list.back().extra_ = src_i.at(0).QSize() - q_size;
    }

    // Hard-coded kernel launch
    switch (num_accum) {
      case 2:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1]);
        break;
      case 3:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2]);
        break;
      case 4:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3]);
        break;
      case 5:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3], src_ptr_list[4]);
        break;
      case 6:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
            src_ptr_list[5]);
        break;
      case 7:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
            src_ptr_list[5], src_ptr_list[6]);
        break;
      case 8:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
            src_ptr_list[5], src_ptr_list[6], src_ptr_list[7]);
        break;
      default:
        Fail("Accum: Invalid number of accumulations");
        break;
    }
  });
}

template <typename word>
void ElementWiseHandler<word>::CAccum(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
    const std::vector<DvConstView<word>> &common_srcs) const {
  if (kMergeCMult) {
    CPAccumWorker<true>(dst, np, ct_srcs, common_srcs);
    return;
  }

  // Naive repetition of CMult and add
  int num_poly = dst.size();
  int num_accum = common_srcs.size();
  bool has_extra_ct = (ct_srcs.size() == (common_srcs.size() + 1));
  AssertTrue(num_accum == static_cast<int>(ct_srcs.size()) || has_extra_ct,
             "CPAccum: Incompatible ct_srcs/common_srcs size");

  std::vector<DeviceVector<word>> tmp;
  std::vector<DvView<word>> tmp_view;
  std::vector<DvConstView<word>> tmp_const_view;
  std::vector<DvConstView<word>> dst_const_view;
  for (int i = 0; i < num_poly; i++) {
    tmp.emplace_back(dst.at(i).TotalSize());
    tmp_view.push_back(tmp.at(i).View(dst.at(i).AuxSize()));
    tmp_const_view.push_back(tmp.at(i).ConstView(dst.at(i).AuxSize()));
    dst_const_view.emplace_back(dst.at(i));
  }

  // first iteration
  if (has_extra_ct) {
    MultConst(tmp_view, np, ct_srcs.at(0), common_srcs.at(0));
    Add(dst, np, tmp_const_view, ct_srcs.back());
  } else {
    MultConst(dst, np, ct_srcs.at(0), common_srcs.at(0));
  }
  for (int i = 1; i < num_accum; i++) {
    MultConst(tmp_view, np, ct_srcs.at(i), common_srcs.at(i));
    Add(dst, np, tmp_const_view, dst_const_view);
  }
}

template <typename word>
void ElementWiseHandler<word>::FillSeededAx(DeviceVector<word> &dst,
                                             const NPInfo &np,
                                             const uint32_t seed[8],
                                             int digit) const {
  const int degree = param_.degree_;
  const int count = np.GetNumTotal() * degree;
  AssertTrue(static_cast<int>(dst.size()) == count,
             "FillSeededAx: destination size mismatch");
  const int threads = (count + 255) / 256 * 32;
  const int blocks = (threads + kernel_block_dim_ - 1) / kernel_block_dim_;
  DeviceVector<uint32_t> seed_device(8);
  CopyHostToDevice(seed_device, HostVector<uint32_t>(seed, seed + 8));
  kernel::FillSeededUniformKernel<word><<<blocks, kernel_block_dim_>>>(
      dst.data(), param_.GetPrimesPtr(np), param_.GetMuPrimesPtr(np), count,
      degree, seed_device.data(), digit);
}

template <typename word>
void ElementWiseHandler<word>::PackEvkBx(DeviceVector<uint32_t> &dst_packed,
                                         const DvConstView<word> &src_bx,
                                         const NPInfo &np,
                                         const uint32_t *packed_meta_dv) const {
  if constexpr (!std::is_same_v<word, uint32_t>) {
    Fail("PackEvkBx requires uint32_t");
  } else {
    const int degree = param_.degree_;
    const int num_limbs = np.GetNumTotal();
    AssertTrue(degree % 32 == 0, "PackEvkBx requires degree multiple of 32");
    AssertTrue(src_bx.TotalSize() == num_limbs * degree,
               "PackEvkBx: source size mismatch");
    const int total_warps = num_limbs * (degree >> 5);
    const int block_threads = 256;  // 8 warps/block
    const int warps_per_block = block_threads >> 5;
    const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    kernel::PackEvkBxKernel<<<blocks, block_threads>>>(
        dst_packed.data(), src_bx.data(), packed_meta_dv, num_limbs, degree);
  }
}

template <typename word>
void ElementWiseHandler<word>::PAccum(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
    const std::vector<DvConstView<word>> &common_srcs,
    const ModUpOriginalSlices<word> *original_slices,
    const std::vector<int> *original_digits) const {
  if (kMergePMult) {
    CPAccumWorker<false>(dst, np, ct_srcs, common_srcs, original_slices,
                         original_digits);
    return;
  }

  // Naive repetition of PMult and add
  int num_poly = dst.size();
  int num_accum = common_srcs.size();
  bool has_extra_ct = (ct_srcs.size() == (common_srcs.size() + 1));
  AssertTrue(num_accum == static_cast<int>(ct_srcs.size()) || has_extra_ct,
             "CPAccum: Incompatible ct_srcs/common_srcs size");

  std::vector<DeviceVector<word>> tmp;
  std::vector<DvView<word>> tmp_view;
  std::vector<DvConstView<word>> tmp_const_view;
  std::vector<DvConstView<word>> dst_const_view;
  for (int i = 0; i < num_poly; i++) {
    tmp.emplace_back(dst.at(i).TotalSize());
    tmp_view.push_back(tmp.at(i).View(dst.at(i).AuxSize()));
    tmp_const_view.push_back(tmp.at(i).ConstView(dst.at(i).AuxSize()));
    dst_const_view.emplace_back(dst.at(i));
  }

  // first iteration
  if (has_extra_ct) {
    PMult(tmp_view, np, ct_srcs.at(0), common_srcs.at(0));
    Add(dst, np, tmp_const_view, ct_srcs.back());
  } else {
    PMult(dst, np, ct_srcs.at(0), common_srcs.at(0));
  }
  for (int i = 1; i < num_accum; i++) {
    PMult(tmp_view, np, ct_srcs.at(i), common_srcs.at(i));
    Add(dst, np, tmp_const_view, dst_const_view);
  }
}

static inline uint32_t InvertOddMod2Pow32(uint32_t gf) {
  uint32_t inv = 1;
  for (int it = 0; it < 5; ++it) inv *= (2u - gf * inv);
  return inv;
}

template <typename word>
void ElementWiseHandler<word>::PAccumSeeded(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &bx_srcs,
    const std::vector<std::array<uint32_t, 8>> &seeds,
    const std::vector<int> &digits,
    const std::vector<DvConstView<word>> &modup_srcs,
    int front_offset, int evk_total_count,
    const ModUpOriginalSlices<word> *original_slices,
    const word *p_prod, const word *orig_bx, const word *orig_ax,
    int permute_amount, bool accumulate, const word *identity_ax,
    const uint32_t *bx_packed_meta) const {
  AssertTrue(dst.size() == 2, "PAccumSeeded requires two destination polynomials");
  const int num_accum = static_cast<int>(bx_srcs.size());
  AssertTrue(num_accum > 0 && num_accum <= 5,
             "PAccumSeeded supports one through five accumulations");
  AssertTrue(seeds.size() == bx_srcs.size() && digits.size() == bx_srcs.size() &&
                 modup_srcs.size() == bx_srcs.size(),
             "PAccumSeeded input size mismatch");
  kernel::SeededAccumInputs<word> inputs{};
  const int q_size = np.GetNumQ() * param_.degree_;
  for (int i = 0; i < num_accum; ++i) {
    inputs.v[i].bx = bx_srcs[i].data();
    inputs.v[i].modup = modup_srcs[i].data();
    inputs.v[i].digit = digits[i];
    inputs.v[i].bx_extra = bx_srcs[i].QSize() - q_size;
    inputs.v[i].modup_extra = modup_srcs[i].QSize() - q_size;
    if (original_slices != nullptr && digits[i] >= 0 &&
        digits[i] < original_slices->beta) {
      inputs.v[i].orig_start = original_slices->start[digits[i]];
      inputs.v[i].orig_end = original_slices->end[digits[i]];
    }
    for (int j = 0; j < 8; ++j) inputs.v[i].seed[j] = seeds[i][j];
  }
  const int total_count = np.GetNumTotal() * param_.degree_;
  AssertTrue(std::is_same_v<word, uint32_t> && param_.degree_ % 1024 == 0,
             "PAccumSeeded requires coalesced uint32 input");
  const int blocks = (total_count + 128 * 8 - 1) / (128 * 8);
  const bool use_orig = (original_slices != nullptr && original_slices->original != nullptr);
  const word *orig_ptr = use_orig ? original_slices->original : nullptr;
  const bool has_rx = (orig_ax != nullptr);
  const bool do_perm = (permute_amount != 0);
  const uint32_t inv_gf =
      do_perm ? InvertOddMod2Pow32(PermuteAmountToGaloisFactor(permute_amount)) : 1u;
  auto launch = [&](auto uo_tag, auto rx_tag, auto perm_tag) {
    constexpr bool kPerm = decltype(perm_tag)::value;
    const size_t smem_bytes =
        (kPerm && std::is_same_v<word, uint32_t>) ? (4u * 256u * sizeof(uint32_t)) : 0u;
    kernel::PAccumSeededKernel<word, decltype(uo_tag)::value,
                               decltype(rx_tag)::value,
                               kPerm><<<blocks, 128, smem_bytes>>>(
        dst[0].data(), dst[1].data(), param_.GetPrimesPtr(np),
        param_.GetInvPrimesPtr(np), param_.GetMuPrimesPtr(np), np.GetNumQ(),
        param_.degree_, num_accum, np.GetNumTotal(), front_offset, inputs,
        orig_ptr, p_prod, orig_bx, orig_ax, inv_gf, accumulate, identity_ax,
        bx_packed_meta);
  };
  if (use_orig) {
    if (has_rx) {
      if (do_perm) launch(std::true_type{}, std::true_type{}, std::true_type{});
      else launch(std::true_type{}, std::true_type{}, std::false_type{});
    } else {
      if (do_perm) launch(std::true_type{}, std::false_type{}, std::true_type{});
      else launch(std::true_type{}, std::false_type{}, std::false_type{});
    }
  } else {
    if (has_rx) {
      if (do_perm) launch(std::false_type{}, std::true_type{}, std::true_type{});
      else launch(std::false_type{}, std::true_type{}, std::false_type{});
    } else {
      if (do_perm) launch(std::false_type{}, std::false_type{}, std::true_type{});
      else launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
  }
}

template <typename word>
void ElementWiseHandler<word>::MultKeyFusedStored(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
    const std::vector<DvConstView<word>> &pt_srcs,
    const ModUpOriginalSlices<word> *original_slices,
    const std::vector<int> *original_digits,
    const word *p_prod, const word *orig_bx, const word *orig_ax,
    int permute_amount, bool accumulate, const word *identity_ax) const {
  AssertTrue(dst.size() == 2, "MultKeyFusedStored requires two destination polynomials");
  const int num_accum = static_cast<int>(pt_srcs.size());
  AssertTrue(num_accum > 0 && num_accum <= 5 &&
                 static_cast<int>(ct_srcs.size()) == num_accum,
             "MultKeyFusedStored supports 1..5 digits");
  const int q_size = np.GetNumQ() * param_.degree_;
  const int total_count = np.GetNumTotal() * param_.degree_;
  const int grid_dim = total_count / kernel_block_dim_;
  kernel::MultKeyStoredDigit<word> d[5]{};
  for (int i = 0; i < num_accum; ++i) {
    d[i].bx = ct_srcs[i][0].data();
    d[i].ax = ct_srcs[i][1].data();
    d[i].modup = pt_srcs[i].data();
    d[i].key_extra = ct_srcs[i][0].QSize() - q_size;
    d[i].modup_extra = pt_srcs[i].QSize() - q_size;
    d[i].orig_ptr = nullptr;
    d[i].orig_start = 0;
    d[i].orig_end = 0;
    if (original_slices != nullptr && original_slices->original != nullptr &&
        original_digits != nullptr && i < static_cast<int>(original_digits->size())) {
      const int dig = (*original_digits)[i];
      if (dig >= 0 && dig < original_slices->beta &&
          original_slices->end[dig] > original_slices->start[dig]) {
        d[i].orig_ptr = original_slices->original;
        d[i].orig_start = original_slices->start[dig];
        d[i].orig_end = original_slices->end[dig];
      }
    }
  }
  const bool has_rx = (orig_ax != nullptr);
  const bool do_perm = (permute_amount != 0);
  const uint32_t inv_gf =
      do_perm ? InvertOddMod2Pow32(PermuteAmountToGaloisFactor(permute_amount)) : 1u;
  auto dispatch_digits = [&](auto rx_tag, auto perm_tag) {
    constexpr bool kRx = decltype(rx_tag)::value;
    constexpr bool kPerm = decltype(perm_tag)::value;
    const word *primes = param_.GetPrimesPtr(np);
    const auto *inv_primes = param_.GetInvPrimesPtr(np);
    const int nq = np.GetNumQ();
    switch (num_accum) {
      case 1:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0]);
        break;
      case 2:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0], d[1]);
        break;
      case 3:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0], d[1], d[2]);
        break;
      case 4:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0], d[1], d[2], d[3]);
        break;
      case 5:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0], d[1], d[2], d[3], d[4]);
        break;
      default:
        Fail("MultKeyFusedStored: unsupported num_accum");
    }
  };
  if (has_rx) {
    if (do_perm) dispatch_digits(std::true_type{}, std::true_type{});
    else dispatch_digits(std::true_type{}, std::false_type{});
  } else {
    if (do_perm) dispatch_digits(std::false_type{}, std::true_type{});
    else dispatch_digits(std::false_type{}, std::false_type{});
  }
}

template <typename word>
void ElementWiseHandler<word>::MultKeyFusedStoredBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &key_srcs,
    const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
    const std::vector<ModUpOriginalSlices<word>> *original_slices,
    const std::vector<int> *original_digits,
    const word *p_prod,
    const std::vector<const word *> &orig_bxs,
    const std::vector<const word *> &orig_axs,
    int permute_amount, bool accumulate,
    const std::vector<const word *> &identity_axs) const {
  MultKeyFusedBatch(dsts, np, key_srcs, modup_srcs, original_slices, original_digits,
                    p_prod, orig_bxs, orig_axs, permute_amount, nullptr, 0,
                    accumulate, identity_axs);
}

template <typename word>
void ElementWiseHandler<word>::MultKeyFusedBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &key_srcs,
    const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
    const std::vector<ModUpOriginalSlices<word>> *original_slices,
    const std::vector<int> *original_digits,
    const word *p_prod,
    const std::vector<const word *> &orig_bxs,
    const std::vector<const word *> &orig_axs,
    int permute_amount, const uint32_t *seed, int front_offset,
    bool accumulate, const std::vector<const word *> &identity_axs,
    const uint32_t *bx_packed_meta) const {
  const int batch_total = static_cast<int>(dsts.size());
  if (batch_total == 0) return;
  AssertTrue(static_cast<int>(modup_srcs.size()) == batch_total &&
                 static_cast<int>(orig_bxs.size()) == batch_total,
             "MultKeyFusedStoredBatch: batch size mismatch");
  AssertTrue(identity_axs.empty() ||
                 static_cast<int>(identity_axs.size()) == batch_total,
             "MultKeyFusedBatch: identity batch size mismatch");
  const int num_accum = static_cast<int>(key_srcs.size());
  AssertTrue(num_accum > 0 && num_accum <= 5,
             "MultKeyFusedStoredBatch: unsupported num_accum");

  const int q_size = np.GetNumQ() * param_.degree_;
  const int total_count = np.GetNumTotal() * param_.degree_;
  const int grid_dim = total_count / kernel_block_dim_ / kernel::key_width<word>;
  const bool has_rx = !orig_axs.empty() && orig_axs[0] != nullptr;
  const bool has_identity = !identity_axs.empty() && identity_axs[0] != nullptr;
  const bool do_perm = (permute_amount != 0);
  const uint32_t inv_gf =
      do_perm ? InvertOddMod2Pow32(PermuteAmountToGaloisFactor(permute_amount))
              : 1u;
  const word *primes = param_.GetPrimesPtr(np);
  const auto *inv_primes = param_.GetInvPrimesPtr(np);
  const int nq = np.GetNumQ();

  auto launch_chunk = [&](int base, auto batch_tag, auto rx_tag, auto perm_tag,
                          auto accum_tag, auto identity_tag) {
    constexpr int kBatch = decltype(batch_tag)::value;
    constexpr bool kRx = decltype(rx_tag)::value;
    constexpr bool kPerm = decltype(perm_tag)::value;
    constexpr bool kAccum = decltype(accum_tag)::value;
    constexpr bool kIdentity = decltype(identity_tag)::value;
    kernel::MultKeyStoredBatchParams<word, kBatch> params{};
    params.p_prod = p_prod;
    params.num_digits = num_accum;
    params.inv_galois_factor = inv_gf;
    for (int i = 0; i < num_accum; ++i) {
      params.digits[i].bx = key_srcs[i][0].data();
      params.digits[i].ax = seed ? nullptr : key_srcs[i][1].data();
      params.digits[i].key_extra = key_srcs[i][0].QSize() - q_size;
    }
    for (int b = 0; b < kBatch; ++b) {
      const int idx = base + b;
      params.dst_b[b] = dsts[idx][0].data();
      params.dst_a[b] = dsts[idx][1].data();
      params.add_bx[b] = orig_bxs[idx];
      params.add_ax[b] = kIdentity ? identity_axs[idx]
                                   : (kRx ? orig_axs[idx] : nullptr);
      const ModUpOriginalSlices<word> *sl =
          (original_slices != nullptr && !original_slices->empty())
              ? &(*original_slices)[idx]
              : nullptr;
      for (int i = 0; i < num_accum; ++i) {
        params.modup[b][i] = modup_srcs[idx][i].data();
        params.modup_extra[b][i] = modup_srcs[idx][i].QSize() - q_size;
        params.orig_ptr[b][i] = nullptr;
        params.orig_start[b][i] = 0;
        params.orig_end[b][i] = 0;
        if (sl != nullptr && original_digits != nullptr &&
            i < static_cast<int>(original_digits->size())) {
          const int dig = (*original_digits)[i];
          if (sl->original != nullptr && dig >= 0 && dig < sl->beta &&
              sl->end[dig] > sl->start[dig]) {
            params.orig_ptr[b][i] = sl->original;
            params.orig_start[b][i] = sl->start[dig];
            params.orig_end[b][i] = sl->end[dig];
          }
        }
      }
    }
    if constexpr (std::is_same_v<word, uint32_t>) {
      if (seed) {
        kernel::SeededBatchKey key{};
        std::copy_n(seed, 8, key.seed);
        std::copy_n(original_digits->begin(), num_accum, key.digits);
        key.front_offset = front_offset;
        key.bx_packed_meta = bx_packed_meta;
        const size_t smem_bytes =
            (kBatch <= 2)
                ? (kPerm ? (4u * 256u * sizeof(uint32_t)) : 0u)
                : ((2u * static_cast<size_t>(num_accum) + (kPerm ? 1u : 0u)) *
                   4u * 256u * sizeof(uint32_t));
        kernel::PAccumSeededBatchKernel<kBatch, kRx, kPerm, kAccum, kIdentity>
            <<<total_count / (128 * 8), 128, smem_bytes>>>(
                params, key, primes, inv_primes, param_.GetMuPrimesPtr(np), nq);
        return;
      }
    }
    kernel::MultKeyFusedStoredBatchKernel<word, kBatch, kRx, kPerm, true,
                                         kAccum, kIdentity>
        <<<grid_dim, kernel_block_dim_>>>(params, primes, inv_primes, nq);
  };

  auto dispatch_chunk = [&](int base, auto batch, auto accum_tag,
                            auto identity_tag) {
    if (has_rx) {
      if (do_perm)
        launch_chunk(base, batch, std::true_type{}, std::true_type{}, accum_tag,
                     identity_tag);
      else
        launch_chunk(base, batch, std::true_type{}, std::false_type{}, accum_tag,
                     identity_tag);
    } else {
      if (do_perm)
        launch_chunk(base, batch, std::false_type{}, std::true_type{}, accum_tag,
                     identity_tag);
      else
        launch_chunk(base, batch, std::false_type{}, std::false_type{}, accum_tag,
                     identity_tag);
    }
  };

  auto dispatch_batches = [&](auto accum_tag, auto identity_tag) {
    int base = 0;
    if constexpr (sizeof(word) == 4) {
      for (; base + 8 <= batch_total; base += 8)
        dispatch_chunk(base, std::integral_constant<int, 8>{}, accum_tag,
                       identity_tag);
      for (; base + 4 <= batch_total; base += 4)
        dispatch_chunk(base, std::integral_constant<int, 4>{}, accum_tag,
                       identity_tag);
    }
    for (; base + 2 <= batch_total; base += 2)
      dispatch_chunk(base, std::integral_constant<int, 2>{}, accum_tag,
                     identity_tag);
    if (base < batch_total)
      dispatch_chunk(base, std::integral_constant<int, 1>{}, accum_tag,
                     identity_tag);
  };
  if (accumulate) {
    if (has_identity)
      dispatch_batches(std::true_type{}, std::true_type{});
    else
      dispatch_batches(std::true_type{}, std::false_type{});
  } else {
    if (has_identity)
      dispatch_batches(std::false_type{}, std::true_type{});
    else
      dispatch_batches(std::false_type{}, std::false_type{});
  }
}

template <typename word>
void ElementWiseHandler<word>::MultKeyFusedSumBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<std::vector<DvConstView<word>>>> &key_srcs,
    const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
    const std::vector<ModUpOriginalSlices<word>> *original_slices,
    const std::vector<std::vector<int>> *original_digits,
    const word *p_prod, const std::vector<const word *> &orig_bxs,
    const std::vector<const word *> &identity_axs,
    const std::vector<int> &permute_amounts, bool add_input) const {
  const int batch_total = static_cast<int>(dsts.size());
  const int step_total = static_cast<int>(key_srcs.size());
  if (batch_total == 0 || step_total == 0) return;
  AssertTrue(static_cast<int>(modup_srcs.size()) == batch_total &&
                 static_cast<int>(orig_bxs.size()) == batch_total &&
                 static_cast<int>(permute_amounts.size()) == step_total,
             "MultKeyFusedSumBatch: size mismatch");
  AssertTrue(identity_axs.empty() ||
                 static_cast<int>(identity_axs.size()) == batch_total,
             "MultKeyFusedSumBatch: identity batch size mismatch");
  AssertTrue(original_slices == nullptr ||
                 static_cast<int>(original_slices->size()) == batch_total,
             "MultKeyFusedSumBatch: slice batch size mismatch");
  AssertTrue(original_digits == nullptr ||
                 static_cast<int>(original_digits->size()) == step_total,
             "MultKeyFusedSumBatch: digit step size mismatch");
  for (int s = 0; s < step_total; ++s) {
    AssertTrue(!key_srcs[s].empty() && key_srcs[s].size() <= 5,
               "MultKeyFusedSumBatch: unsupported digit count");
    AssertTrue(key_srcs[s].size() == modup_srcs[0].size(),
               "MultKeyFusedSumBatch: digit count mismatch");
    if (s > 0)
      AssertTrue(key_srcs[s].size() == key_srcs[0].size(),
                 "MultKeyFusedSumBatch: heterogeneous digit count");
    AssertTrue(permute_amounts[s] != 0,
               "MultKeyFusedSumBatch: zero rotation");
    for (size_t d = 0; d < key_srcs[s].size(); ++d)
      AssertTrue(key_srcs[s][d].size() >= 2,
                 "MultKeyFusedSumBatch: incomplete evaluation key");
  }

  const int q_size = np.GetNumQ() * param_.degree_;
  const int total_count = np.GetNumTotal() * param_.degree_;
  const int grid_dim = total_count / kernel_block_dim_ / kernel::key_width<word>;
  const word *primes = param_.GetPrimesPtr(np);
  const auto *inv_primes = param_.GetInvPrimesPtr(np);
  const int nq = np.GetNumQ();
  const bool add_identity = add_input && !identity_axs.empty();

  auto launch_batches = [&](int step_base, int step_count, int batch_base,
                            auto batch_tag, auto accum_tag, auto identity_tag) {
    constexpr int kBatch = decltype(batch_tag)::value;
    constexpr bool kAccum = decltype(accum_tag)::value;
    constexpr bool kIdentity = decltype(identity_tag)::value;
    kernel::MultKeyFusedSumBatchParams<word, kBatch> params{};
    params.p_prod = p_prod;
    params.num_steps = step_count;
    for (int s = 0; s < step_count; ++s) {
      const int step = step_base + s;
      params.num_digits[s] = static_cast<int>(key_srcs[step].size());
      params.galois_factor[s] =
          PermuteAmountToGaloisFactor(permute_amounts[step]);
      for (int d = 0; d < params.num_digits[s]; ++d) {
        params.digits[s][d].bx = key_srcs[step][d][0].data();
        params.digits[s][d].ax = key_srcs[step][d][1].data();
        params.digits[s][d].key_extra =
            key_srcs[step][d][0].QSize() - q_size;
      }
    }
    for (int b = 0; b < kBatch; ++b) {
      const int idx = batch_base + b;
      params.dst_b[b] = dsts[idx][0].data();
      params.dst_a[b] = dsts[idx][1].data();
      params.add_bx[b] = orig_bxs[idx];
      params.add_ax[b] = kIdentity ? identity_axs[idx] : nullptr;
      for (int d = 0; d < params.num_digits[0]; ++d) {
        params.modup[b][d] = modup_srcs[idx][d].data();
        params.modup_extra[b][d] = modup_srcs[idx][d].QSize() - q_size;
        params.orig_ptr[b][d] = nullptr;
        params.orig_start[b][d] = 0;
        params.orig_end[b][d] = 0;
        if (original_slices != nullptr && original_digits != nullptr) {
          const auto &sl = (*original_slices)[idx];
          const int digit = (*original_digits)[step_base][d];
          if (sl.original != nullptr && digit >= 0 && digit < sl.beta &&
              sl.end[digit] > sl.start[digit]) {
            params.orig_ptr[b][d] = sl.original;
            params.orig_start[b][d] = sl.start[digit];
            params.orig_end[b][d] = sl.end[digit];
          }
        }
      }
    }
    kernel::MultKeyFusedSumBatchKernel<word, kBatch, false, true, kAccum,
                                       kIdentity>
        <<<grid_dim, kernel_block_dim_>>>(params, primes, inv_primes, nq);
  };

  for (int step_base = 0; step_base < step_total;
       step_base += kernel::kMaxSumSteps) {
    const int step_count =
        std::min(kernel::kMaxSumSteps, step_total - step_base);
    auto launch_batch_sizes = [&](auto accum_tag, auto identity_tag) {
      int base = 0;
      if constexpr (sizeof(word) == 4) {
        for (; base + 4 <= batch_total; base += 4) {
          launch_batches(step_base, step_count,
                         base,
                         std::integral_constant<int, 4>{}, accum_tag,
                         identity_tag);
        }
      }
      for (; base + 2 <= batch_total; base += 2) {
        launch_batches(step_base, step_count,
                       base,
                       std::integral_constant<int, 2>{}, accum_tag,
                       identity_tag);
      }
      if (base < batch_total)
        launch_batches(step_base, step_count,
                       base,
                       std::integral_constant<int, 1>{}, accum_tag,
                       identity_tag);
    };
    if (step_base != 0) {
      launch_batch_sizes(std::true_type{}, std::false_type{});
    } else if (add_identity) {
      launch_batch_sizes(std::false_type{}, std::true_type{});
    } else {
      launch_batch_sizes(std::false_type{}, std::false_type{});
    }
  }
}

template <typename word>
void ElementWiseHandler<word>::MultKeyFusedSumBatchSeeded(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &key_bx_srcs,
    const std::vector<std::array<uint32_t, 8>> &seeds,
    const std::vector<int> &active_digits,
    const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
    const std::vector<ModUpOriginalSlices<word>> *original_slices,
    const word *p_prod, const std::vector<const word *> &orig_bxs,
    const std::vector<const word *> &identity_axs,
    const std::vector<int> &permute_amounts, int front_offset,
    bool add_input,
    const std::vector<const uint32_t *> *bx_packed_metas) const {
  if constexpr (!std::is_same_v<word, uint32_t>) {
    Fail("MultKeyFusedSumBatchSeeded requires uint32_t");
  } else {
    const int batch_total = static_cast<int>(dsts.size());
    const int step_total = static_cast<int>(key_bx_srcs.size());
    if (batch_total == 0 || step_total == 0) return;
    const int num_digits = static_cast<int>(active_digits.size());
    AssertTrue(num_digits > 0 && num_digits <= 5,
               "MultKeyFusedSumBatchSeeded: unsupported digit count");
    AssertTrue(static_cast<int>(seeds.size()) == step_total &&
                   static_cast<int>(permute_amounts.size()) == step_total &&
                   static_cast<int>(modup_srcs.size()) == batch_total &&
                   static_cast<int>(orig_bxs.size()) == batch_total,
               "MultKeyFusedSumBatchSeeded: size mismatch");
    AssertTrue(param_.degree_ % 512 == 0,
               "MultKeyFusedSumBatchSeeded requires degree multiple of 512");

    const int q_size = np.GetNumQ() * param_.degree_;
    const int total_count = np.GetNumTotal() * param_.degree_;
    const int grid_dim = total_count / (64 * 8);
    const uint32_t *primes = param_.GetPrimesPtr(np);
    const int32_t *inv_primes = param_.GetInvPrimesPtr(np);
    const uint64_t *mu_primes = param_.GetMuPrimesPtr(np);
    const int nq = np.GetNumQ();
    const bool add_identity = add_input && !identity_axs.empty();

    auto launch_batches = [&](int step_base, int step_count, int batch_base,
                              auto batch_tag, auto accum_tag, auto identity_tag) {
      constexpr int kBatch = decltype(batch_tag)::value;
      constexpr bool kAccum = decltype(accum_tag)::value;
      constexpr bool kIdentity = decltype(identity_tag)::value;
      kernel::MultKeyFusedSumSeededParams<kBatch> params{};
      params.p_prod = p_prod;
      params.num_digits = num_digits;
      params.num_steps = step_count;
      params.front_offset = front_offset;
      for (int d = 0; d < num_digits; ++d) params.digits[d] = active_digits[d];
      for (int s = 0; s < step_count; ++s) {
        const int step = step_base + s;
        params.galois_factor[s] =
            PermuteAmountToGaloisFactor(permute_amounts[step]);
        params.key_extra[s] = key_bx_srcs[step][0].QSize() - q_size;
        params.bx_packed_meta[s] =
            (bx_packed_metas != nullptr &&
             step < static_cast<int>(bx_packed_metas->size()))
                ? (*bx_packed_metas)[step]
                : nullptr;
        for (int w = 0; w < 8; ++w) params.seeds[s][w] = seeds[step][w];
        for (int d = 0; d < num_digits; ++d) {
          params.key_bx[s][d] = key_bx_srcs[step][d].data();
        }
      }
      for (int b = 0; b < kBatch; ++b) {
        const int idx = batch_base + b;
        params.dst_b[b] = dsts[idx][0].data();
        params.dst_a[b] = dsts[idx][1].data();
        params.add_bx[b] = orig_bxs[idx];
        params.add_ax[b] = kIdentity ? identity_axs[idx] : nullptr;
        for (int d = 0; d < num_digits; ++d) {
          params.modup[b][d] = modup_srcs[idx][d].data();
          params.modup_extra[b][d] = modup_srcs[idx][d].QSize() - q_size;
          params.orig_ptr[b][d] = nullptr;
          params.orig_start[b][d] = 0;
          params.orig_end[b][d] = 0;
          if (original_slices != nullptr && !original_slices->empty()) {
            const auto &sl = (*original_slices)[idx];
            const int digit = active_digits[d];
            if (sl.original != nullptr && digit >= 0 && digit < sl.beta &&
                sl.end[digit] > sl.start[digit]) {
              params.orig_ptr[b][d] = sl.original;
              params.orig_start[b][d] = sl.start[digit];
              params.orig_end[b][d] = sl.end[digit];
            }
          }
        }
      }
      const size_t smem_bytes =
          (2u * static_cast<size_t>(kBatch) + 2u +
           2u * static_cast<size_t>(num_digits)) *
          2u * 256u * sizeof(uint32_t);
      kernel::MultKeyFusedSumBatchSeededKernel<kBatch, kAccum, kIdentity>
          <<<grid_dim, 64, smem_bytes>>>(params, primes, inv_primes, mu_primes, nq);
    };

    for (int step_base = 0; step_base < step_total;
         step_base += kernel::kMaxSumSteps) {
      const int step_count =
          std::min(kernel::kMaxSumSteps, step_total - step_base);
      auto launch_batch_sizes = [&](auto accum_tag, auto identity_tag) {
        int base = 0;
        for (; base + 4 <= batch_total; base += 4)
          launch_batches(step_base, step_count, base,
                         std::integral_constant<int, 4>{}, accum_tag,
                         identity_tag);
        for (; base + 2 <= batch_total; base += 2)
          launch_batches(step_base, step_count, base,
                         std::integral_constant<int, 2>{}, accum_tag,
                         identity_tag);
        if (base < batch_total)
          launch_batches(step_base, step_count, base,
                         std::integral_constant<int, 1>{}, accum_tag,
                         identity_tag);
      };
      if (step_base != 0) {
        launch_batch_sizes(std::true_type{}, std::false_type{});
      } else if (add_identity) {
        launch_batch_sizes(std::false_type{}, std::true_type{});
      } else {
        launch_batch_sizes(std::false_type{}, std::false_type{});
      }
    }
  }
}

template <typename word>
template <bool const_accum>
void ElementWiseHandler<word>::CPAccumWorker(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &ct_srcs,
    const std::vector<DvConstView<word>> &common_srcs,
    const ModUpOriginalSlices<word> *original_slices,
    const std::vector<int> *original_digits) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "CPAccum: Invalid number of polynomials");

  int num_accum = common_srcs.size();
  bool has_extra_ct = (ct_srcs.size() == (common_srcs.size() + 1));
  AssertTrue(num_accum == static_cast<int>(ct_srcs.size()) || has_extra_ct,
             "CPAccum: Incompatible ct_srcs/common_srcs size");

  if (num_accum > max_num_accum_) {
    // Prepare temporary result DV
    std::vector<DeviceVector<word>> temp;
    std::vector<DvView<word>> temp_view;
    std::vector<DvConstView<word>> temp_const_view;
    for (int i = 0; i < num_poly; i++) {
      int aux_size = dst.at(i).AuxSize();
      temp.emplace_back(dst.at(i).TotalSize());
      temp_view.push_back(temp.at(i).View(aux_size));
      temp_const_view.push_back(temp.at(i).ConstView(aux_size));
    }

    // Split the ct_srcs/common_srcs into front and back
    std::vector<std::vector<DvConstView<word>>> ct_srcs_front(
        ct_srcs.begin(), ct_srcs.begin() + max_num_accum_);
    ct_srcs_front.push_back(temp_const_view);
    std::vector<std::vector<DvConstView<word>>> ct_srcs_back(
        ct_srcs.begin() + max_num_accum_, ct_srcs.end());
    std::vector<DvConstView<word>> common_srcs_front(
        common_srcs.begin(), common_srcs.begin() + max_num_accum_);
    std::vector<DvConstView<word>> common_srcs_back(
        common_srcs.begin() + max_num_accum_, common_srcs.end());

    std::vector<int> digits_front, digits_back;
    const std::vector<int> *digits_front_ptr = nullptr;
    const std::vector<int> *digits_back_ptr = nullptr;
    if (original_digits != nullptr) {
      digits_front.assign(original_digits->begin(),
                          original_digits->begin() + max_num_accum_);
      digits_back.assign(original_digits->begin() + max_num_accum_,
                         original_digits->end());
      digits_front_ptr = &digits_front;
      digits_back_ptr = &digits_back;
    }

    // Recursive call to accumulate the front and back
    CPAccumWorker<const_accum>(temp_view, np, ct_srcs_back, common_srcs_back,
                               original_slices, digits_back_ptr);
    CPAccumWorker<const_accum>(dst, np, ct_srcs_front, common_srcs_front,
                               original_slices, digits_front_ptr);
    return;
  }

  // Some sanity checks
  AssertTrue(num_accum > 0, "CPAccum: Invalid number of accumulations");
  for (const auto &ct_src : ct_srcs) {
    AssertTrue(num_poly == static_cast<int>(ct_src.size()),
               "CPAccum: Incompatible dst/ct_src size");
  }

  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = param_.GetInvPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;

    // Preparing PtrList objects
    OutputPtrList<word, j> dst_ptr_list(dst);
    std::vector<CPAccumInputPtrList<word, j>> src_ptr_list;
    for (int i = 0; i < num_accum; i++) {
      const auto &ct_src_i = ct_srcs.at(i);
      const auto &common_src_i = common_srcs.at(i);
      src_ptr_list.emplace_back(ct_src_i, common_src_i);
      src_ptr_list.back().extra_ = ct_src_i.at(0).QSize() - q_size;
      src_ptr_list.back().common_extra_ = common_src_i.QSize();
      if constexpr (const_accum) {  // CAccum
        src_ptr_list.back().common_extra_ -= num_q_primes;
      } else {  // PAccum
        src_ptr_list.back().common_extra_ -= q_size;
        if (original_slices != nullptr && original_digits != nullptr &&
            original_slices->original != nullptr) {
          const int digit = original_digits->at(i);
          if (digit >= 0 && digit < original_slices->beta &&
              original_slices->end[digit] > original_slices->start[digit]) {
            src_ptr_list.back().orig_ptr_ = original_slices->original;
            src_ptr_list.back().orig_start_ = original_slices->start[digit];
            src_ptr_list.back().orig_end_ = original_slices->end[digit];
          }
        }
      }
    }

    // Hard-coded kernel launch
    if (has_extra_ct) {
      InputPtrList<word, j> src0(ct_srcs.back());
      src0.extra_ = ct_srcs.back().at(0).QSize() - q_size;
      switch (num_accum) {
        case 1:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(dst_ptr_list, primes,
                                                inv_primes, num_q_primes, src0,
                                                src_ptr_list[0]);
          break;
        case 2:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, src0,
                  src_ptr_list[0], src_ptr_list[1]);
          break;
        case 3:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, src0,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2]);
          break;
        case 4:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, src0,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3]);
          break;
        case 5:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, src0,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4]);
          break;
        case 6:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, src0,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5]);
          break;
        case 7:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, src0,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5],
                  src_ptr_list[6]);
          break;
        case 8:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, src0,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5],
                  src_ptr_list[6], src_ptr_list[7]);
          break;
        default:
          Fail("CPAccum: Invalid number of accumulations");
          break;
      }
    } else {
      switch (num_accum) {
        case 1:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(dst_ptr_list, primes,
                                                inv_primes, num_q_primes,
                                                src_ptr_list[0]);
          break;
        case 2:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes,
                  src_ptr_list[0], src_ptr_list[1]);
          break;
        case 3:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2]);
          break;
        case 4:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3]);
          break;
        case 5:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4]);
          break;
        case 6:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5]);
          break;
        case 7:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5],
                  src_ptr_list[6]);
          break;
        case 8:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes,
                  src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5],
                  src_ptr_list[6], src_ptr_list[7]);
          break;
        default:
          Fail("CPAccum: Invalid number of accumulations");
          break;
      }
    }
  });
}

template <typename word>
void ElementWiseHandler<word>::ModUpToMax(DvView<word> &dst,
                                          const DvConstView<word> &src1) const {
  // Warn("ModUpToMax kernel is not very optimal.");
  int num_aux = dst.AuxSize() / param_.degree_;
  NPInfo max_np = param_.LevelToNP(param_.max_level_, num_aux);
  NPInfo min_np = param_.LevelToNP(-1);
  std::vector<word> base_primes = param_.GetPrimeVector(min_np);
  auto dst_temp = std::vector<DvView<word>>{dst};
  AssertNPMatch(dst_temp, max_np);

  const word *primes = param_.GetPrimesPtr(max_np);
  int num_q_primes = max_np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = max_np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  if (base_primes.size() == 2) {
    kernel::ModUpToMax2<word><<<grid_dim, kernel_block_dim_>>>(
        dst.data(), primes, base_primes.at(0), base_primes.at(1), src1.data());
  } else if (base_primes.size() == 1) {
    kernel::ModUpToMax1<word><<<grid_dim, kernel_block_dim_>>>(
        dst.data(), primes, base_primes.at(0), src1.data());
  } else {
    Fail("ModUpToMax: Invalid base primes size");
  }
}

template <typename word>
void ElementWiseHandler<word>::MultImaginaryUnit(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const DvConstView<word> &src_i_unit) const {
  // Check the size of the vectors
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()),
             "MultImaginaryUnit: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "MultImaginaryUnit: Invalid number of polynomials");
  AssertNPMatch({dst}, np);

  const word *primes = param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = param_.GetInvPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ / kernel_block_dim_;

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> i_unit(src_i_unit);
    i_unit.extra_ = src_i_unit.QSize() - q_size;

    kernel::MultImaginaryUnit<word, j><<<grid_dim, kernel_block_dim_>>>(
        dst_ptr_list, primes, inv_primes, num_q_primes, src1_ptr_list, i_unit);
  });
}

// explicit instantiation
template class ElementWiseHandler<uint32_t>;
template class ElementWiseHandler<uint64_t>;

}  // namespace cheddar
