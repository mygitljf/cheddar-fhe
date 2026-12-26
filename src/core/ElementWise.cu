#include "common/Assert.h"
#include "common/Basic.cuh"
#include "common/CommonUtils.h"
#include "common/ConstantMemory.cuh"
#include "common/DoubleWord.h"
#include "common/SeededKey.cuh"
#include "common/PrimeUtils.h"
#include "common/PtrList.h"
#include "common/StreamContext.h"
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
    if constexpr (width == 1) {
      return Coefficients{{basic::StreamingLoad(ptr)}};
    } else if constexpr (std::is_same_v<word, uint32_t> && width == 4) {
      const uint4 v = __ldg(reinterpret_cast<const uint4 *>(ptr));
      return Coefficients{{v.x, v.y, v.z, v.w}};
    } else {
      return *reinterpret_cast<const Coefficients *>(ptr);
    }
  }
  __device__ void Store(word *ptr) const {
    if constexpr (std::is_same_v<word, uint32_t> && width == 4) {
      *reinterpret_cast<uint4 *>(ptr) =
          make_uint4(lane[0], lane[1], lane[2], lane[3]);
    } else {
      *reinterpret_cast<Coefficients *>(ptr) = *this;
    }
  }
};

template <typename word>
constexpr int key_width = sizeof(word) == 4 ? 4 : 1;

// Keep elem_width = 1 on unbatched ops to preserve full SM occupancy
// (256 blocks/limb) on low-level ops; use batch_elem_width = 4 (uint4 __ldg)
// on grid-z batched kernels where grid.z saturates all SMs.
template <typename word>
constexpr int elem_width = 1;

template <typename word>
constexpr int batch_elem_width = sizeof(word) == 4 ? 4 : 1;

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
    const __grid_constant__ MultKeyStoredBatchParams<word, kBatch> params,
    const word *primes, const make_signed_t<word> *inv_primes,
    int num_q_primes) {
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

  if constexpr (std::is_same_v<word, uint32_t> && kBatch <= 2 && !do_permute) {
    uint64_t b_acc[kBatch][key_width<word>]{};
    uint64_t a_acc[kBatch][key_width<word>]{};
#pragma unroll 1
    for (int d = 0; d < params.num_digits; ++d) {
      if (d >= 4) {
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
#pragma unroll
          for (int l = 0; l < key_width<word>; ++l) {
            basic::ClampU64Hi(b_acc[b][l], prime);
            basic::ClampU64Hi(a_acc[b][l], prime);
          }
        }
      }
      const auto &digit = params.digits[d];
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
#pragma unroll
        for (int l = 0; l < key_width<word>; ++l) {
          b_acc[b][l] += static_cast<uint64_t>(m.lane[l]) * kb.lane[l];
          a_acc[b][l] += static_cast<uint64_t>(m.lane[l]) * ka.lane[l];
        }
      }
    }
    if constexpr (add_orig) {
      if (!aux_part && params.p_prod != nullptr) {
        const word pp = basic::StreamingLoadConst(params.p_prod + prime_index);
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          if (params.add_bx[b] != nullptr) {
            const Vec ob = Vec::Load(params.add_bx[b] + i);
            if (params.num_digits >= 4) {
#pragma unroll
              for (int l = 0; l < key_width<word>; ++l)
                basic::ClampU64Hi(b_acc[b][l], prime);
            }
#pragma unroll
            for (int l = 0; l < key_width<word>; ++l)
              b_acc[b][l] += static_cast<uint64_t>(ob.lane[l]) * pp;
          }
          if constexpr (has_rx) {
            if (params.add_ax[b] != nullptr) {
              const Vec oa = Vec::Load(params.add_ax[b] + i);
              if (params.num_digits >= 4) {
#pragma unroll
                for (int l = 0; l < key_width<word>; ++l)
                  basic::ClampU64Hi(a_acc[b][l], prime);
              }
#pragma unroll
              for (int l = 0; l < key_width<word>; ++l)
                a_acc[b][l] += static_cast<uint64_t>(oa.lane[l]) * pp;
            }
          }
        }
      }
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
#pragma unroll
      for (int l = 0; l < key_width<word>; ++l) {
        result_b[b].lane[l] = basic::ReduceMontgomeryU64(b_acc[b][l], prime, inv_prime);
        result_a[b].lane[l] = basic::ReduceMontgomeryU64(a_acc[b][l], prime, inv_prime);
      }
    }
  } else {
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
  const uint32_t *key_ax[kMaxSumSteps][5]{};
  const uint32_t *bx_packed_meta[kMaxSumSteps]{};
  int key_extra[kMaxSumSteps]{};
  uint32_t seeds[kMaxSumSteps][8]{};
  uint32_t galois_factor[kMaxSumSteps]{};
  uint32_t inv_galois_factor[kMaxSumSteps]{};
  int digits[5]{};
  int num_digits = 0;
  int num_steps = 0;
  int front_offset = 0;
};
static_assert(sizeof(MultKeyFusedSumSeededParams<8>) < 4096,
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

template <bool kAccum, bool kIdentity>
__device__ __forceinline__ void StorePermutedTileCompPacked(
    uint32_t *dst, const uint32_t vals[8], uint32_t *s_perm,
    uint32_t dl_pack0, uint32_t dl_pack1, uint32_t dst_tile_x, int limb,
    int log_degree, uint32_t q, int32_t qi, bool aux, const uint32_t *p_prod,
    const uint32_t *id_ptr, int lane) {
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    s_perm[(dl_pack0 >> (v * 8)) & 255u] = vals[v];
    s_perm[(dl_pack1 >> (v * 8)) & 255u] = vals[v + 4];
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

// Coalesced 256-tile Hot/Stored batch key-switch kernel (INN-W2B-1A):
// Replaces uncoalesced scatter stores in MultKeyFusedStoredBatchKernel and
// eliminates ChaCha12 + 44 KiB SMEM staging from PAccumSeededBatchKernel when
// ax_ is resident (Hot-EVK or Stored). Only 4 KiB SMEM (s_perm) -> max SM89
// occupancy and zero spills across kBatch = 1, 2, 4, 8.
template <int kBatch, bool has_rx, bool do_permute, bool kAccum = false,
          bool kIdentity = false>
__global__ void PAccumHotBatchKernel(
    const __grid_constant__ MultKeyStoredBatchParams<uint32_t, kBatch> params,
    const uint32_t *primes, const int32_t *inv_primes, int num_q_primes) {
  extern __shared__ uint32_t smem[];
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = (t >> 5) * 256 + lane;
  const int log_degree = cm_log_degree();
  const int limb = i >> log_degree;
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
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
      (!aux && params.p_prod != nullptr)
          ? basic::StreamingLoadConst(params.p_prod + limb)
          : 0u;
  uint32_t *s_perm = do_permute ? (smem + warp * 256) : nullptr;
  constexpr int kSub = (kBatch <= 2) ? kBatch : 2;

#pragma unroll 1
  for (int b0 = 0; b0 < kBatch; b0 += kSub) {
    uint32_t rb[kSub][8]{}, ra[kSub][8]{};
#pragma unroll 1
    for (int d = 0; d < params.num_digits; ++d) {
      const auto &digit = params.digits[d];
      const int key_i = i + (aux ? digit.key_extra : 0);
      const uint32_t *kb_ptr = digit.bx + key_i;
      const uint32_t *ka_ptr = digit.ax + key_i;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t kb = __ldg(kb_ptr + v * 32);
        const uint32_t ka = __ldg(ka_ptr + v * 32);
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) {
          const int b = b0 + sub;
          const bool orig =
              limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
          const uint32_t *src = orig ? params.orig_ptr[b][d] : params.modup[b][d];
          const int extra = !orig && aux ? params.modup_extra[b][d] : 0;
          const uint32_t m = __ldg(src + i + v * 32 + extra);
          rb[sub][v] = basic::Add(rb[sub][v], basic::MultMontgomery(m, kb, q, qi), q);
          ra[sub][v] = basic::Add(ra[sub][v], basic::MultMontgomery(m, ka, q, qi), q);
        }
      }
    }
    if (!aux && params.p_prod != nullptr) {
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) {
        const int b = b0 + sub;
        if (params.add_bx[b] != nullptr) {
#pragma unroll
          for (int v = 0; v < 8; ++v)
            rb[sub][v] = basic::Add(
                rb[sub][v],
                basic::MultMontgomery(__ldg(params.add_bx[b] + i + v * 32), pp, q, qi),
                q);
        }
        if constexpr (has_rx) {
          if (params.add_ax[b] != nullptr) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
              ra[sub][v] = basic::Add(
                  ra[sub][v],
                  basic::MultMontgomery(__ldg(params.add_ax[b] + i + v * 32), pp, q, qi),
                  q);
          }
        }
      }
    }
    if constexpr (do_permute) {
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) {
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
      for (int sub = 0; sub < kSub; ++sub) {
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
                    rb[sub][v],
                    basic::MultMontgomery(__ldg(params.add_bx[b] + idx), pp, q, qi), q);
              if (params.add_ax[b] != nullptr)
                ra[sub][v] = basic::Add(
                    ra[sub][v],
                    basic::MultMontgomery(__ldg(params.add_ax[b] + idx), pp, q, qi), q);
            }
          }
          params.dst_b[b][idx] = rb[sub][v];
          params.dst_a[b][idx] = ra[sub][v];
        }
      }
    }
  }
}

// Destination-owned coalesced 256-tile fused sum kernel for Hot/Stored EVKs
// (INN-W2B-1A). Loops over ciphertexts outside digits so each (step, ct) pair
// performs only ONE SMEM permute (n_dig x fewer __syncwarp & SMEM ops than the
// seeded path) with 100% coalesced reads/writes, zero ChaCha12, and 0 spills.
template <int kBatch, bool kAccum, bool kAddIdentity>
__global__ void MultKeyFusedSumBatchHotKernel(
    const __grid_constant__ MultKeyFusedSumBatchParams<uint32_t, kBatch> params,
    const uint32_t *primes, const int32_t *inv_primes, int num_q_primes) {
  extern __shared__ uint32_t smem[];
  constexpr int kWarps = 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const int out_first = (blockIdx.x * kWarps + warp) * 256;
  const int limb = out_first >> log_degree;
  const uint32_t out_x = static_cast<uint32_t>(out_first) & ((1u << log_degree) - 1u);
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const bool aux = limb >= num_q_primes;
  const uint32_t pp =
      (!aux && params.p_prod != nullptr)
          ? basic::StreamingLoadConst(params.p_prod + limb)
          : 0u;

  uint32_t *pb = smem + warp * 512;
  uint32_t *pa = pb + 256;

  uint32_t sum_b[kBatch][8];
  uint32_t sum_a[kBatch][8];
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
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
      sum_b[b][v] = sb;
      sum_a[b][v] = sa;
    }
  }

#pragma unroll 1
  for (int s = 0; s < params.num_steps; ++s) {
    const uint32_t factor = params.galois_factor[s];
    const uint32_t source_tile = hoist_fused::SourceTile(out_x, factor, log_degree);
    uint32_t sl_pack0 = 0u, sl_pack1 = 0u;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint32_t sl0 = hoist_fused::SourceWithinTile(
          out_x + static_cast<uint32_t>(v * 32 + lane), factor, log_degree);
      const uint32_t sl1 = hoist_fused::SourceWithinTile(
          out_x + static_cast<uint32_t>((v + 4) * 32 + lane), factor, log_degree);
      sl_pack0 |= (sl0 << (v * 8));
      sl_pack1 |= (sl1 << (v * 8));
    }
    const int src_i = (limb << log_degree) + static_cast<int>(source_tile) + lane;
    const int n_dig = params.num_digits[s];

#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      uint32_t acc_b[8]{}, acc_a[8]{};
#pragma unroll 1
      for (int d = 0; d < n_dig; ++d) {
        const auto &digit = params.digits[s][d];
        const int key_i = src_i + (aux ? digit.key_extra : 0);
        const bool orig =
            limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
        const uint32_t *m_ptr = orig ? params.orig_ptr[b][d] : params.modup[b][d];
        const int m_base = src_i + (!orig && aux ? params.modup_extra[b][d] : 0);
        const uint32_t *kb_ptr = digit.bx + key_i;
        const uint32_t *ka_ptr = digit.ax + key_i;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const uint32_t m = __ldg(m_ptr + m_base + v * 32);
          const uint32_t kb = __ldg(kb_ptr + v * 32);
          const uint32_t ka = __ldg(ka_ptr + v * 32);
          acc_b[v] = basic::Add(acc_b[v], basic::MultMontgomery(m, kb, q, qi), q);
          acc_a[v] = basic::Add(acc_a[v], basic::MultMontgomery(m, ka, q, qi), q);
        }
      }
      if (!aux && params.p_prod != nullptr && params.add_bx[b] != nullptr) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          acc_b[v] = basic::Add(
              acc_b[v],
              basic::MultMontgomery(__ldg(params.add_bx[b] + src_i + v * 32), pp, q, qi),
              q);
        }
      }
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        pb[v * 32 + lane] = acc_b[v];
        pa[v * 32 + lane] = acc_a[v];
      }
      __syncwarp();
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const uint32_t sl0 = (sl_pack0 >> (v * 8)) & 255u;
        const uint32_t sl1 = (sl_pack1 >> (v * 8)) & 255u;
        sum_b[b][v] = basic::Add(sum_b[b][v], pb[sl0], q);
        sum_a[b][v] = basic::Add(sum_a[b][v], pa[sl0], q);
        sum_b[b][v + 4] = basic::Add(sum_b[b][v + 4], pb[sl1], q);
        sum_a[b][v + 4] = basic::Add(sum_a[b][v + 4], pa[sl1], q);
      }
      __syncwarp();
    }
  }

#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int idx = out_first + v * 32 + lane;
      params.dst_b[b][idx] = sum_b[b][v];
      params.dst_a[b][idx] = sum_a[b][v];
    }
  }
}

// A lane regenerates eight coefficients separated by a warp. For kBatch <= 2,
// accumulators stay in registers; for kBatch == 4 or 8, keys are staged once
// in dynamic shared memory so ChaCha and bx loads amortize across all kBatch
// ciphertexts with zero register spills.
template <int kBatch, bool has_rx, bool do_permute, bool kAccum = false,
          bool kIdentity = false, bool kPackedBx = false>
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
  uint32_t pk_limb_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
  uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
  if constexpr (kPackedBx) {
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
  const uint32_t pk_tile_word_off =
      kPackedBx ? (pk_limb_off + (src_x0 >> 5) * pk_bw) : 0u;

  uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
  if constexpr (do_permute) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint32_t x0 = src_x0 + static_cast<uint32_t>(v * 32 + lane);
      const uint32_t r0 = basic::BitReverse(x0, log_degree + 1) + 1u;
      const uint32_t dl0 =
          basic::BitReverse(r0 * params.inv_galois_factor - 1u, log_degree + 1) & 255u;
      const uint32_t x1 = src_x0 + static_cast<uint32_t>((v + 4) * 32 + lane);
      const uint32_t r1 = basic::BitReverse(x1, log_degree + 1) + 1u;
      const uint32_t dl1 =
          basic::BitReverse(r1 * params.inv_galois_factor - 1u, log_degree + 1) & 255u;
      dl_pack0 |= (dl0 << (v * 8));
      dl_pack1 |= (dl1 << (v * 8));
    }
  }

  if constexpr (kBatch <= 2) {
    uint32_t rb[kBatch][8]{}, ra[kBatch][8]{};
    if constexpr (kBatch == 1) {
      uint64_t rb_acc[1][8]{}, ra_acc[1][8]{};
#pragma unroll 1
      for (int d = 0; d < params.num_digits; ++d) {
        if (d >= 4) {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            basic::ClampU64Hi(rb_acc[0][v], q);
            basic::ClampU64Hi(ra_acc[0][v], q);
          }
        }
        const auto &digit = params.digits[d];
        const int key_i = i + (aux ? digit.key_extra : 0);
        const uint32_t absolute = static_cast<uint32_t>(key_i + key.front_offset);
        uint32_t random[8];
        seeded::Random8WithMuFast(random, key.seed,
                                  (absolute >> 8) * 32u + (absolute & 31u),
                                  static_cast<uint32_t>(key.digits[d]), q, mu);
        const uint32_t *pk_slice = digit.bx + pk_tile_word_off;
        const bool orig = limb >= params.orig_start[0][d] && limb < params.orig_end[0][d];
        const auto *src = orig ? params.orig_ptr[0][d] : params.modup[0][d];
        const int extra = !orig && aux ? params.modup_extra[0][d] : 0;
        const uint32_t *m_base_ptr0 = src + i + extra;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          uint32_t kb;
          if constexpr (kPackedBx) {
            kb = seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                           pk_w_idx, pk_w_next, pk_b_off, lane);
          } else {
            kb = __ldg(digit.bx + key_i + v * 32);
          }
          const uint32_t m = __ldg(m_base_ptr0 + v * 32);
          rb_acc[0][v] += static_cast<uint64_t>(m) * kb;
          ra_acc[0][v] += static_cast<uint64_t>(m) * random[v];
        }
      }
      if (!aux && params.p_prod != nullptr) {
        if (params.add_bx[0] != nullptr) {
          if (params.num_digits >= 4) {
#pragma unroll
            for (int v = 0; v < 8; ++v) basic::ClampU64Hi(rb_acc[0][v], q);
          }
#pragma unroll
          for (int v = 0; v < 8; ++v)
            rb_acc[0][v] +=
                static_cast<uint64_t>(__ldg(params.add_bx[0] + i + v * 32)) * pp;
        }
        if constexpr (has_rx) {
          if (params.add_ax[0] != nullptr) {
            if (params.num_digits >= 4) {
#pragma unroll
              for (int v = 0; v < 8; ++v) basic::ClampU64Hi(ra_acc[0][v], q);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v)
              ra_acc[0][v] +=
                  static_cast<uint64_t>(__ldg(params.add_ax[0] + i + v * 32)) * pp;
          }
        }
      }
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        rb[0][v] = basic::ReduceMontgomeryU64(rb_acc[0][v], q, qi);
        ra[0][v] = basic::ReduceMontgomeryU64(ra_acc[0][v], q, qi);
      }
    } else {
      uint64_t rb_acc[kBatch][8]{}, ra_acc[kBatch][8]{};
#pragma unroll 1
      for (int d = 0; d < params.num_digits; ++d) {
        if (d >= 4) {
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              basic::ClampU64Hi(rb_acc[b][v], q);
              basic::ClampU64Hi(ra_acc[b][v], q);
            }
          }
        }
        const auto &digit = params.digits[d];
        const int key_i = i + (aux ? digit.key_extra : 0);
        const uint32_t absolute = static_cast<uint32_t>(key_i + key.front_offset);
        uint32_t random[8];
        seeded::Random8WithMuFast(random, key.seed,
                                  (absolute >> 8) * 32u + (absolute & 31u),
                                  static_cast<uint32_t>(key.digits[d]), q, mu);
        const uint32_t *pk_slice = digit.bx + pk_tile_word_off;
        const uint32_t *m_base_ptr[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          const bool orig = limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
          const auto *src = orig ? params.orig_ptr[b][d] : params.modup[b][d];
          const int extra = !orig && aux ? params.modup_extra[b][d] : 0;
          m_base_ptr[b] = src + i + extra;
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          uint32_t kb;
          if constexpr (kPackedBx) {
            kb = seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                           pk_w_idx, pk_w_next, pk_b_off, lane);
          } else {
            kb = __ldg(digit.bx + key_i + v * 32);
          }
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
            const uint32_t m = __ldg(m_base_ptr[b] + v * 32);
            rb_acc[b][v] += static_cast<uint64_t>(m) * kb;
            ra_acc[b][v] += static_cast<uint64_t>(m) * random[v];
          }
        }
      }
      if (!aux && params.p_prod != nullptr) {
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          if (params.add_bx[b] != nullptr) {
            if (params.num_digits >= 4) {
#pragma unroll
              for (int v = 0; v < 8; ++v) basic::ClampU64Hi(rb_acc[b][v], q);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v)
              rb_acc[b][v] +=
                  static_cast<uint64_t>(__ldg(params.add_bx[b] + i + v * 32)) * pp;
          }
          if constexpr (has_rx) {
            if (params.add_ax[b] != nullptr) {
              if (params.num_digits >= 4) {
#pragma unroll
                for (int v = 0; v < 8; ++v) basic::ClampU64Hi(ra_acc[b][v], q);
              }
#pragma unroll
              for (int v = 0; v < 8; ++v)
                ra_acc[b][v] +=
                    static_cast<uint64_t>(__ldg(params.add_ax[b] + i + v * 32)) * pp;
            }
          }
        }
      }
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          rb[b][v] = basic::ReduceMontgomeryU64(rb_acc[b][v], q, qi);
          ra[b][v] = basic::ReduceMontgomeryU64(ra_acc[b][v], q, qi);
        }
      }
    }
    if constexpr (do_permute) {
      uint32_t *s_perm = smem + warp * 256;
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        StorePermutedTileCompPacked<kAccum, kIdentity>(
            params.dst_b[b], rb[b], s_perm, dl_pack0, dl_pack1, dst_tile_x, limb,
            log_degree, q, qi, aux, params.p_prod, params.add_bx[b], lane);
        StorePermutedTileCompPacked<kAccum, kIdentity>(
            params.dst_a[b], ra[b], s_perm, dl_pack0, dl_pack1, dst_tile_x, limb,
            log_degree, q, qi, aux, params.p_prod, params.add_ax[b], lane);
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
        if constexpr (kPackedBx) {
          bx_dst[v * 32 + lane] = seeded::UnpackBxWarpSlice(
              pk_slice + v * pk_bw, pk_bw, pk_mask, pk_w_idx, pk_w_next,
              pk_b_off, lane);
        } else {
          bx_dst[v * 32 + lane] = __ldg(digit.bx + key_i + v * 32);
        }
      }
    }
    __syncwarp();
#pragma unroll 1
    for (int b0 = 0; b0 < kBatch; b0 += 2) {
      uint64_t rb_acc[2][8]{}, ra_acc[2][8]{};
#pragma unroll 1
      for (int d = 0; d < n_dig; ++d) {
        if (d >= 4) {
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              basic::ClampU64Hi(rb_acc[sub][v], q);
              basic::ClampU64Hi(ra_acc[sub][v], q);
            }
          }
        }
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
          rb_acc[0][v] += static_cast<uint64_t>(m0) * kb;
          ra_acc[0][v] += static_cast<uint64_t>(m0) * ka;
          rb_acc[1][v] += static_cast<uint64_t>(m1) * kb;
          ra_acc[1][v] += static_cast<uint64_t>(m1) * ka;
        }
      }
      if (!aux && params.p_prod != nullptr) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int b = b0 + sub;
          if (params.add_bx[b] != nullptr) {
            if (n_dig >= 4) {
#pragma unroll
              for (int v = 0; v < 8; ++v) basic::ClampU64Hi(rb_acc[sub][v], q);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v)
              rb_acc[sub][v] +=
                  static_cast<uint64_t>(__ldg(params.add_bx[b] + i + v * 32)) * pp;
          }
          if constexpr (has_rx) {
            if (params.add_ax[b] != nullptr) {
              if (n_dig >= 4) {
#pragma unroll
                for (int v = 0; v < 8; ++v) basic::ClampU64Hi(ra_acc[sub][v], q);
              }
#pragma unroll
              for (int v = 0; v < 8; ++v)
                ra_acc[sub][v] +=
                    static_cast<uint64_t>(__ldg(params.add_ax[b] + i + v * 32)) * pp;
            }
          }
        }
      }
      uint32_t rb[2][8], ra[2][8];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          rb[sub][v] = basic::ReduceMontgomeryU64(rb_acc[sub][v], q, qi);
          ra[sub][v] = basic::ReduceMontgomeryU64(ra_acc[sub][v], q, qi);
        }
      }
      if constexpr (do_permute) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int b = b0 + sub;
          StorePermutedTileCompPacked<kAccum, kIdentity>(
              params.dst_b[b], rb[sub], s_perm, dl_pack0, dl_pack1, dst_tile_x,
              limb, log_degree, q, qi, aux, params.p_prod, params.add_bx[b], lane);
          StorePermutedTileCompPacked<kAccum, kIdentity>(
              params.dst_a[b], ra[sub], s_perm, dl_pack0, dl_pack1, dst_tile_x,
              limb, log_degree, q, qi, aux, params.p_prod, params.add_ax[b], lane);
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

// Zero-Sync Bijective SMEM Scatter-Accumulate Fused Sum Kernel (INN-W2B-2A):
// Keeps per-warp output tiles sum_b[kBatch][256], sum_a[kBatch][256] in shared
// memory and scatters directly via the odd-automorphism bijection dst_local =
// perm(src_x) & 255. Because (rev5(lane) * inv_gf + carry) mod 32 is a
// bijection on {0..31}, every 32-lane SMEM RMW is 100% bank-conflict-free and
// race-free across all digits & ciphertexts within a step:
//   - Cuts __syncwarp() from 2*n_dig*kBatch/step -> 1/step (up to 48x fewer!)
//   - Drops registers from 168 -> ~56 (0 spills, 3x higher SM89 occupancy!)
//   - Unlocks kBatch=8 (halves EVK bx DRAM reads & ChaCha12 for B >= 8!).
template <int kBatch, bool kAccum, bool kAddIdentity,
          int kWarps = (kBatch == 8 ? 2 : 4), bool kPackedBx = false>
__global__ void MultKeyFusedSumBatchSeededKernel(
    const __grid_constant__ MultKeyFusedSumSeededParams<kBatch> params,
    const uint32_t *primes, const int32_t *inv_primes,
    const uint64_t *mu_primes, int num_q_primes) {
  extern __shared__ uint32_t smem[];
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
  const uint64_t q_shift = static_cast<uint64_t>(q) << 32;
  // Layout: per warp, kBatch pairs of 256-word tiles [b][2][256] = kBatch * 512 words.
  uint32_t *w_sum = smem + warp * (kBatch * 512);

  if constexpr (kAccum || kAddIdentity) {
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      uint32_t *sb_tile = w_sum + b * 512;
      uint32_t *sa_tile = sb_tile + 256;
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
        sb_tile[v * 32 + lane] = sb;
        sa_tile[v * 32 + lane] = sa;
      }
    }
    __syncwarp();
  }

#pragma unroll 1
  for (int s = 0; s < params.num_steps; ++s) {
    const uint32_t factor = params.galois_factor[s];
    const uint32_t inv_factor = params.inv_galois_factor[s];
    const uint32_t source_tile = hoist_fused::SourceTile(out_x, factor, log_degree);
    // Precompute the 8 conflict-free bijective destination offsets once per step.
    uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint32_t dl0 = hoist_fused::SourceWithinTile(
          source_tile + static_cast<uint32_t>(v * 32 + lane), inv_factor, log_degree);
      const uint32_t dl1 = hoist_fused::SourceWithinTile(
          source_tile + static_cast<uint32_t>((v + 4) * 32 + lane), inv_factor, log_degree);
      dl_pack0 |= (dl0 << (v * 8));
      dl_pack1 |= (dl1 << (v * 8));
    }

    const int src_i = (limb << log_degree) + static_cast<int>(source_tile) + lane;
    const int key_i = src_i + (aux ? params.key_extra[s] : 0);
    const uint32_t absolute = static_cast<uint32_t>(key_i + params.front_offset);
    const uint32_t counter = (absolute >> 8) * 32u + (absolute & 31u);
    const uint32_t *step_meta_ptr = kPackedBx ? params.bx_packed_meta[s] : nullptr;
    const bool packed_bx = kPackedBx && (step_meta_ptr != nullptr);
    uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
    uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
    if constexpr (kPackedBx) {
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
    }

    if constexpr (kBatch == 1) {
      uint64_t step_b[kBatch][8]{}, step_a[kBatch][8]{};
#pragma unroll 1
      for (int d = 0; d < n_dig; ++d) {
        if (d >= 4) {
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              if (step_b[b][v] >= q_shift) step_b[b][v] -= q_shift;
              if (step_a[b][v] >= q_shift) step_a[b][v] -= q_shift;
            }
          }
        }
        uint32_t ka[8];
        const uint32_t *ka_base = params.key_ax[s][d];
        if (ka_base != nullptr) {
          const uint32_t *ka_ptr = ka_base + key_i;
#pragma unroll
          for (int v = 0; v < 8; ++v) ka[v] = __ldg(ka_ptr + v * 32);
        } else {
          seeded::Random8WithMuFast(ka, params.seeds[s], counter,
                                    static_cast<uint32_t>(params.digits[d]), q, mu);
        }
        uint32_t kb[8];
        const uint32_t *kb_base = params.key_bx[s][d];
        const uint32_t *pk_slice = kb_base + pk_tile_word_off;
        const uint32_t *kb_ptr = kb_base + key_i;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          if constexpr (kPackedBx) {
            kb[v] = packed_bx
                        ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                                    pk_w_idx, pk_w_next, pk_b_off, lane)
                        : __ldg(kb_ptr + v * 32);
          } else {
            kb[v] = __ldg(kb_ptr + v * 32);
          }
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          const bool orig = limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
          const uint32_t *m_ptr = orig ? params.orig_ptr[b][d] : params.modup[b][d];
          const int m_base = src_i + (!orig && aux ? params.modup_extra[b][d] : 0);
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const uint32_t m = __ldg(m_ptr + m_base + v * 32);
            step_b[b][v] += static_cast<uint64_t>(m) * kb[v];
            step_a[b][v] += static_cast<uint64_t>(m) * ka[v];
          }
        }
      }
      const bool first_write = (!kAccum && !kAddIdentity && s == 0);
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        uint32_t *sb_tile = w_sum + b * 512;
        uint32_t *sa_tile = sb_tile + 256;
        const bool add_orig_bx =
            !aux && (params.p_prod != nullptr) && (params.add_bx[b] != nullptr);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint32_t dl0 = (dl_pack0 >> (v * 8)) & 255u;
          uint32_t tb0 = basic::ReduceMontgomeryU64(step_b[b][v], q, qi);
          uint32_t ta0 = basic::ReduceMontgomeryU64(step_a[b][v], q, qi);
          if (add_orig_bx) {
            tb0 = basic::Add(
                tb0, basic::MultMontgomery(__ldg(params.add_bx[b] + src_i + v * 32), pp, q, qi), q);
          }
          sb_tile[dl0] = first_write ? tb0 : basic::Add(sb_tile[dl0], tb0, q);
          sa_tile[dl0] = first_write ? ta0 : basic::Add(sa_tile[dl0], ta0, q);

          const uint32_t dl1 = (dl_pack1 >> (v * 8)) & 255u;
          uint32_t tb1 = basic::ReduceMontgomeryU64(step_b[b][v + 4], q, qi);
          uint32_t ta1 = basic::ReduceMontgomeryU64(step_a[b][v + 4], q, qi);
          if (add_orig_bx) {
            tb1 = basic::Add(
                tb1,
                basic::MultMontgomery(__ldg(params.add_bx[b] + src_i + (v + 4) * 32), pp, q, qi),
                q);
          }
          sb_tile[dl1] = first_write ? tb1 : basic::Add(sb_tile[dl1], tb1, q);
          sa_tile[dl1] = first_write ? ta1 : basic::Add(sa_tile[dl1], ta1, q);
        }
      }
    } else {
#pragma unroll 1
      for (int d = 0; d < n_dig; ++d) {
        const bool first_write = (!kAccum && !kAddIdentity && s == 0 && d == 0);
        uint32_t ka[8];
        const uint32_t *ka_base = params.key_ax[s][d];
        if (ka_base != nullptr) {
          const uint32_t *ka_ptr = ka_base + key_i;
#pragma unroll
          for (int v = 0; v < 8; ++v) ka[v] = __ldg(ka_ptr + v * 32);
        } else {
          seeded::Random8WithMuFast(ka, params.seeds[s], counter,
                                    static_cast<uint32_t>(params.digits[d]), q, mu);
        }
        uint32_t kb[8];
        const uint32_t *kb_base = params.key_bx[s][d];
        const uint32_t *pk_slice = kb_base + pk_tile_word_off;
        const uint32_t *kb_ptr = kb_base + key_i;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          if constexpr (kPackedBx) {
            kb[v] = packed_bx
                        ? seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                                    pk_w_idx, pk_w_next, pk_b_off, lane)
                        : __ldg(kb_ptr + v * 32);
          } else {
            kb[v] = __ldg(kb_ptr + v * 32);
          }
        }

#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          uint32_t *sb_tile = w_sum + b * 512;
          uint32_t *sa_tile = sb_tile + 256;
          const bool orig = limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
          const uint32_t *m_ptr = orig ? params.orig_ptr[b][d] : params.modup[b][d];
          const int m_base = src_i + (!orig && aux ? params.modup_extra[b][d] : 0);
          const bool add_orig_bx =
              (d == 0) && !aux && (params.p_prod != nullptr) && (params.add_bx[b] != nullptr);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const uint32_t dl0 = (dl_pack0 >> (v * 8)) & 255u;
            const uint32_t m0 = __ldg(m_ptr + m_base + v * 32);
            uint32_t tb0 = basic::MultMontgomery(m0, kb[v], q, qi);
            const uint32_t ta0 = basic::MultMontgomery(m0, ka[v], q, qi);
            if (add_orig_bx) {
              tb0 = basic::Add(
                  tb0, basic::MultMontgomery(__ldg(params.add_bx[b] + src_i + v * 32), pp, q, qi), q);
            }
            sb_tile[dl0] = first_write ? tb0 : basic::Add(sb_tile[dl0], tb0, q);
            sa_tile[dl0] = first_write ? ta0 : basic::Add(sa_tile[dl0], ta0, q);

            const uint32_t dl1 = (dl_pack1 >> (v * 8)) & 255u;
            const uint32_t m1 = __ldg(m_ptr + m_base + (v + 4) * 32);
            uint32_t tb1 = basic::MultMontgomery(m1, kb[v + 4], q, qi);
            const uint32_t ta1 = basic::MultMontgomery(m1, ka[v + 4], q, qi);
            if (add_orig_bx) {
              tb1 = basic::Add(
                  tb1,
                  basic::MultMontgomery(__ldg(params.add_bx[b] + src_i + (v + 4) * 32), pp, q, qi),
                  q);
            }
            sb_tile[dl1] = first_write ? tb1 : basic::Add(sb_tile[dl1], tb1, q);
            sa_tile[dl1] = first_write ? ta1 : basic::Add(sa_tile[dl1], ta1, q);
          }
        }
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    const uint32_t *sb_tile = w_sum + b * 512;
    const uint32_t *sa_tile = sb_tile + 256;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int idx = out_first + v * 32 + lane;
      params.dst_b[b][idx] = sb_tile[v * 32 + lane];
      params.dst_a[b][idx] = sa_tile[v * 32 + lane];
    }
  }
}

// SMEM+Register Double-Reuse Multi-Step Hoisted Rotation (INN-W2B-4B):
// Stages mod_up[b][d] ONCE in SMEM across up to 4 rotations AND shares
// ChaCha8 + EVK bx reads across all kBatch ciphertexts using Zero-Sync
// Bijective SMEM Scatter-Accumulate (1 __syncwarp per step, 0 spills).
template <int kBatch>
struct HoistedRotMultiStepParams {
  static constexpr int kMaxSteps = 4;
  static constexpr int kMaxDigits = 5;
  const uint32_t *modup[kBatch][kMaxDigits]{};
  const uint32_t *orig_ptr[kBatch][kMaxDigits]{};
  int modup_extra[kBatch][kMaxDigits]{};
  int orig_start[kBatch][kMaxDigits]{};
  int orig_end[kBatch][kMaxDigits]{};
  const uint32_t *add_bx[kBatch]{};
  const uint32_t *p_prod = nullptr;
  const uint32_t *key_bx[kMaxSteps][kMaxDigits]{};
  uint32_t seeds[kMaxSteps][8]{};
  int key_extra[kMaxSteps]{};
  uint32_t inv_galois[kMaxSteps]{};
  uint32_t *dst_b[kBatch][kMaxSteps]{};
  uint32_t *dst_a[kBatch][kMaxSteps]{};
  int digits[kMaxDigits]{};
  int num_digits = 0;
  int num_steps = 0;
  int front_offset = 0;
};
static_assert(sizeof(HoistedRotMultiStepParams<4>) + 6 * sizeof(void *) < 4096,
              "HoistedRotMultiStepParams<4> exceeds 4 KiB parameter space");

template <int kBatch, int kWarps>
__global__ void HoistedRotMultiStepSeededKernel(
    const __grid_constant__ HoistedRotMultiStepParams<kBatch> params,
    const uint32_t *primes, const int32_t *inv_primes,
    const uint64_t *mu_primes, int num_q_primes) {
  extern __shared__ uint32_t smem[];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int log_degree = cm_log_degree();
  const int tile_idx = blockIdx.x * kWarps + warp;
  const int i = tile_idx * 256 + lane;
  const int limb = i >> log_degree;
  const uint32_t mask = (1u << log_degree) - 1u;
  const uint32_t src_x0 = static_cast<uint32_t>(i & ~255) & mask;
  const uint32_t q = basic::StreamingLoadConst(primes + limb);
  const int32_t qi = basic::StreamingLoadConst(inv_primes + limb);
  const uint64_t mu = basic::StreamingLoadConst(mu_primes + limb);
  const bool aux = limb >= num_q_primes;
  const uint32_t pp =
      (!aux && params.p_prod != nullptr) ? basic::StreamingLoadConst(params.p_prod + limb) : 0u;
  const int n_dig = params.num_digits;

  uint32_t *w_modup = smem + warp * (kBatch * n_dig * 256);
  uint32_t *w_sum = smem + kWarps * (kBatch * n_dig * 256) + warp * (kBatch * 512);

  // Stage mod_up[b][d] ONCE across all steps.
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
#pragma unroll 1
    for (int d = 0; d < n_dig; ++d) {
      const bool orig = limb >= params.orig_start[b][d] && limb < params.orig_end[b][d];
      const uint32_t *src = orig ? params.orig_ptr[b][d] : params.modup[b][d];
      const int extra = !orig && aux ? params.modup_extra[b][d] : 0;
      uint32_t *dst_m = w_modup + (b * n_dig + d) * 256;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        dst_m[v * 32 + lane] = __ldg(src + i + v * 32 + extra);
      }
    }
  }

#pragma unroll 1
  for (int s = 0; s < params.num_steps; ++s) {
    const uint32_t inv_gf = params.inv_galois[s];
    const uint32_t dst_tile_x =
        basic::BitReverse(
            (basic::BitReverse(src_x0, log_degree + 1) + 1u) * inv_gf - 1u,
            log_degree + 1) &
        ~255u;
    uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint32_t x0 = src_x0 + static_cast<uint32_t>(v * 32 + lane);
      const uint32_t x1 = src_x0 + static_cast<uint32_t>((v + 4) * 32 + lane);
      const uint32_t dl0 =
          basic::BitReverse(
              (basic::BitReverse(x0, log_degree + 1) + 1u) * inv_gf - 1u,
              log_degree + 1) &
          255u;
      const uint32_t dl1 =
          basic::BitReverse(
              (basic::BitReverse(x1, log_degree + 1) + 1u) * inv_gf - 1u,
              log_degree + 1) &
          255u;
      dl_pack0 |= (dl0 << (v * 8));
      dl_pack1 |= (dl1 << (v * 8));
    }
    const int key_i = i + (aux ? params.key_extra[s] : 0);
    const uint32_t absolute = static_cast<uint32_t>(key_i + params.front_offset);
    const uint32_t counter = (absolute >> 8) * 32u + (absolute & 31u);

#pragma unroll 1
    for (int d = 0; d < n_dig; ++d) {
      uint32_t ka[8];
      seeded::Random8WithMuFast(ka, params.seeds[s], counter,
                                static_cast<uint32_t>(params.digits[d]), q, mu);
      uint32_t kb[8];
      const uint32_t *kb_ptr = params.key_bx[s][d] + key_i;
#pragma unroll
      for (int v = 0; v < 8; ++v) kb[v] = __ldg(kb_ptr + v * 32);

#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        const uint32_t *m_tile = w_modup + (b * n_dig + d) * 256;
        uint32_t *sb_tile = w_sum + b * 512;
        uint32_t *sa_tile = sb_tile + 256;
        const bool add_orig = (d == 0) && !aux && (params.p_prod != nullptr) &&
                              (params.add_bx[b] != nullptr);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint32_t dl0 = (dl_pack0 >> (v * 8)) & 255u;
          const uint32_t m0 = m_tile[v * 32 + lane];
          uint32_t tb0 = basic::MultMontgomery(m0, kb[v], q, qi);
          const uint32_t ta0 = basic::MultMontgomery(m0, ka[v], q, qi);
          if (d == 0) {
            if (add_orig)
              tb0 = basic::Add(
                  tb0, basic::MultMontgomery(__ldg(params.add_bx[b] + i + v * 32), pp, q, qi), q);
            sb_tile[dl0] = tb0;
            sa_tile[dl0] = ta0;
          } else {
            sb_tile[dl0] = basic::Add(sb_tile[dl0], tb0, q);
            sa_tile[dl0] = basic::Add(sa_tile[dl0], ta0, q);
          }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint32_t dl1 = (dl_pack1 >> (v * 8)) & 255u;
          const uint32_t m1 = m_tile[(v + 4) * 32 + lane];
          uint32_t tb1 = basic::MultMontgomery(m1, kb[v + 4], q, qi);
          const uint32_t ta1 = basic::MultMontgomery(m1, ka[v + 4], q, qi);
          if (d == 0) {
            if (add_orig)
              tb1 = basic::Add(
                  tb1, basic::MultMontgomery(__ldg(params.add_bx[b] + i + (v + 4) * 32), pp, q, qi), q);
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

    const int out_base = (limb << log_degree) + static_cast<int>(dst_tile_x) + lane;
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const uint32_t *sb_tile = w_sum + b * 512;
      const uint32_t *sa_tile = sb_tile + 256;
      uint32_t *dst_b = params.dst_b[b][s] + out_base;
      uint32_t *dst_a = params.dst_a[b][s] + out_base;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        dst_b[v * 32] = sb_tile[v * 32 + lane];
        dst_a[v * 32] = sa_tile[v * 32 + lane];
      }
    }
    if (s + 1 < params.num_steps) __syncwarp();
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

template <typename word, bool use_original_slices, bool has_rx, bool do_permute,
          bool kPackedBx = false>
__global__ void PAccumSeededKernel(word *dst_b, word *dst_a,
                                    const word *primes,
                                    const make_signed_t<word> *inv_primes,
                                    const uint64_t *mu_primes,
                                    int num_q_primes, int degree, int num_accum,
                                    int total_primes,
                                    int front_offset,
                                    const __grid_constant__ SeededAccumInputs<word> inputs,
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
  uint32_t pk_tile_word_off = 0u, pk_bw = 32u, pk_mask = 0xFFFFFFFFu;
  uint32_t pk_w_idx = 0u, pk_w_next = 0u, pk_b_off = 0u;
  if constexpr (kPackedBx && std::is_same_v<word, uint32_t>) {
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
  if constexpr (std::is_same_v<word, uint32_t>) {
    uint64_t rb_acc[8] = {};
    uint64_t ra_acc[8] = {};
    const uint64_t q_shift = static_cast<uint64_t>(q) << 32;
#pragma unroll 1
    for (int j = 0; j < num_accum; ++j) {
      if (j >= 4) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          if (rb_acc[v] >= q_shift) rb_acc[v] -= q_shift;
          if (ra_acc[v] >= q_shift) ra_acc[v] -= q_shift;
        }
      }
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
      const uint32_t *digit_ptr = use_orig ? original_ptr : in.modup;
      const size_t digit_base = use_orig ? i : mod_i;
      const uint32_t *pk_slice =
          kPackedBx ? (reinterpret_cast<const uint32_t *>(in.bx) + pk_tile_word_off) : nullptr;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const size_t offset = v * 32;
        const uint32_t m = __ldg(digit_ptr + digit_base + offset);
        uint32_t b;
        if constexpr (kPackedBx) {
          b = seeded::UnpackBxWarpSlice(pk_slice + v * pk_bw, pk_bw, pk_mask,
                                        pk_w_idx, pk_w_next, pk_b_off, lane);
        } else {
          b = __ldg(in.bx + key_i + offset);
        }
        rb_acc[v] += static_cast<uint64_t>(m) * b;
        ra_acc[v] += static_cast<uint64_t>(m) * random[v];
      }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      rb[v] = basic::ReduceMontgomeryU64(rb_acc[v], q, qi);
      ra[v] = basic::ReduceMontgomeryU64(ra_acc[v], q, qi);
    }
  } else {
#pragma unroll 1
    for (int j = 0; j < num_accum; ++j) {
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
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const size_t offset = v * 32;
        const word m = __ldg(digit_ptr + digit_base + offset);
        const word b = __ldg(in.bx + key_i + offset);
        rb[v] = basic::Add(rb[v], basic::MultMontgomery(m, b, q, qi), q);
        ra[v] = basic::Add(ra[v], basic::MultMontgomery(m, static_cast<word>(random[v]), q, qi), q);
      }
    }
  }
  const bool add_orig = (prime_index < num_q_primes) && (p_prod != nullptr);
  const word pp = add_orig ? basic::StreamingLoadConst(p_prod + prime_index) : 0;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const size_t elem = i + v * 32;
    if (add_orig) {
      if (orig_b != nullptr) {
        const word ob = __ldg(orig_b + elem);
        rb[v] = basic::Add(rb[v], basic::MultMontgomery(ob, pp, q, qi), q);
      }
      if constexpr (has_rx) {
        if (orig_a != nullptr) {
          const word oa = __ldg(orig_a + elem);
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
      uint32_t dl_pack0 = 0u, dl_pack1 = 0u;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t x_idx = src_x0 + static_cast<uint32_t>(v * 32 + lane);
        const uint32_t x_rev = basic::BitReverse(x_idx, log_degree + 1) + 1u;
        const uint32_t dst_local =
            basic::BitReverse(x_rev * inv_galois_factor - 1u, log_degree + 1) & 255u;
        if (v < 4) dl_pack0 |= (dst_local << (v * 8));
        else dl_pack1 |= (dst_local << ((v - 4) * 8));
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
        const uint32_t dst_local =
            (v < 4) ? ((dl_pack0 >> (v * 8)) & 255u)
                    : ((dl_pack1 >> ((v - 4) * 8)) & 255u);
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
                                        const __grid_constant__ SeededKey seed_val,
                                        int digit, int cached_q, int num_q) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = thread >> 5;
  const int lane = thread & 31;
  const int first = tile * 256 + lane;
  if (first >= count) return;
  if constexpr (std::is_same_v<word, uint32_t>) {
    const int limb = first / degree;
    // Use the full EVK limb and ChaCha counter even when writing a
    // compact prefix. Only the destination of the P limbs moves.
    if (limb >= cached_q && limb < num_q) return;
    const int gap = limb >= num_q ? (num_q - cached_q) * degree : 0;
    const uint32_t prime = basic::StreamingLoadConst(primes + limb);
    const uint64_t mu = mu_primes
                            ? basic::StreamingLoadConst(mu_primes + limb)
                            : (~uint64_t{0} / prime);
    if (first + 7 * 32 < count && ((first & (degree - 1)) + 7 * 32 < degree)) {
      uint32_t random[8];
      seeded::Random8WithMuFast(
          random, seed_val.words, static_cast<uint32_t>(tile * 32 + lane),
          static_cast<uint32_t>(digit), prime, mu);
#pragma unroll
      for (int v = 0; v < 8; ++v) dst[first - gap + v * 32] = random[v];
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
            random, seed_val.words,
            static_cast<uint32_t>((element >> 8) * 32 + (element & 31)),
            static_cast<uint32_t>(digit), q, el_mu);
        dst[element - gap] = random[(element >> 5) & 7];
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

  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);

  Vec result[num_poly]{};
  (
      [&] {
        const int src_index = aux_part ? (i + srcs.extra_) : i;
#pragma unroll
        for (int j = 0; j < num_poly; j++) {
          const Vec src_value = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
          for (int l = 0; l < width; ++l) {
            result[j].lane[l] = basic::Add(result[j].lane[l], src_value.lane[l], prime);
          }
        }
      }(),
      ...);

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    result[j].Store(dst.ptrs_[j] + i);
  }
}

// dst = src_1 - src_2;
template <typename word, int num_poly>
__global__ void Sub(OutputPtrList<word, num_poly> dst, const word *primes,
                    int num_q_primes, const InputPtrList<word, num_poly> src1,
                    const InputPtrList<word, num_poly> src2) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int src1_index = aux_part ? (i + src1.extra_) : i;
  const int src2_index = aux_part ? (i + src2.extra_) : i;

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const Vec v1 = Vec::Load(src1.ptrs_[j] + src1_index);
    const Vec v2 = Vec::Load(src2.ptrs_[j] + src2_index);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      out.lane[l] = basic::Sub(v1.lane[l], v2.lane[l], prime);
    }
    out.Store(dst.ptrs_[j] + i);
  }
}

// dst = -src;
template <typename word, int num_poly>
__global__ void Neg(OutputPtrList<word, num_poly> dst, const word *primes,
                    int num_q_primes, const InputPtrList<word, num_poly> src) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const int src_index = (prime_index >= num_q_primes) ? (i + src.extra_) : i;

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const Vec v = Vec::Load(src.ptrs_[j] + src_index);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      out.lane[l] = basic::Negate(v.lane[l], prime);
    }
    out.Store(dst.ptrs_[j] + i);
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

// dst = src + const_src;
template <typename word, int num_poly>
__global__ void AddConst(OutputPtrList<word, num_poly> dst, const word *primes,
                         int num_q_primes,
                         const InputPtrList<word, num_poly> src,
                         const InputPtrList<word, 1> const_src) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int src_index = aux_part ? (i + src.extra_) : i;
  const int const_src_index = aux_part ? (prime_index + const_src.extra_) : prime_index;
  const word const_src_value =
      basic::StreamingLoadConst(const_src.ptrs_[0] + const_src_index);

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const Vec v = Vec::Load(src.ptrs_[j] + src_index);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      out.lane[l] = basic::Add(v.lane[l], const_src_value, prime);
    }
    out.Store(dst.ptrs_[j] + i);
  }
}

// dst = src - const_src;
template <typename word, int num_poly>
__global__ void SubConst(OutputPtrList<word, num_poly> dst, const word *primes,
                         int num_q_primes,
                         const InputPtrList<word, num_poly> src,
                         const InputPtrList<word, 1> const_src) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int src_index = aux_part ? (i + src.extra_) : i;
  const int const_src_index = aux_part ? (prime_index + const_src.extra_) : prime_index;
  const word const_src_value =
      basic::StreamingLoadConst(const_src.ptrs_[0] + const_src_index);

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const Vec v = Vec::Load(src.ptrs_[j] + src_index);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      out.lane[l] = basic::Sub(v.lane[l], const_src_value, prime);
    }
    out.Store(dst.ptrs_[j] + i);
  }
}

// dst = const_src - src;
template <typename word, int num_poly>
__global__ void SubOppositeConst(OutputPtrList<word, num_poly> dst,
                                 const word *primes, int num_q_primes,
                                 const InputPtrList<word, num_poly> src,
                                 const InputPtrList<word, 1> const_src) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int src_index = aux_part ? (i + src.extra_) : i;
  const int const_src_index = aux_part ? (prime_index + const_src.extra_) : prime_index;
  const word const_src_value =
      basic::StreamingLoadConst(const_src.ptrs_[0] + const_src_index);

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const Vec v = Vec::Load(src.ptrs_[j] + src_index);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      out.lane[l] = basic::Sub(const_src_value, v.lane[l], prime);
    }
    out.Store(dst.ptrs_[j] + i);
  }
}

// CAccum/PAccum version without src0 (optional fused c0 scalar add into dst[0])
// PtrLists: CPAccumInputPtrList
template <typename word, int num_poly, bool const_accum, typename... PtrLists>
__global__ void CPAccum(OutputPtrList<word, num_poly> dst, const word *primes,
                        const make_signed_t<word> *inv_primes, int num_q_primes,
                        const word *c0_ptr, int c0_extra,
                        const PtrLists... srcs) {
  static_assert(sizeof...(PtrLists) > 0,
                "CPAccum must have at least one source");
  static_assert(
      (std::is_same_v<PtrLists, CPAccumInputPtrList<word, num_poly>> && ...),
      "CPAccum must have CPAccumInputPtrList as the last source");

  using signed_word = make_signed_t<word>;
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);

  Vec result[num_poly]{};
  if constexpr (std::is_same_v<word, uint32_t> && sizeof...(PtrLists) >= 2) {
    uint64_t acc[num_poly][width]{};
    const uint64_t q_shift = static_cast<uint64_t>(prime) << 32;
    int term_idx = 0;
    (
        [&] {
          if (term_idx > 0 && (term_idx & 1) == 0) {
#pragma unroll
            for (int j = 0; j < num_poly; ++j) {
#pragma unroll
              for (int l = 0; l < width; ++l) {
                if (acc[j][l] >= q_shift) acc[j][l] -= q_shift;
              }
            }
          }
          const int src_index = aux_part ? (i + srcs.extra_) : i;
          if constexpr (const_accum) {
            const int common_index =
                aux_part ? (prime_index + srcs.common_extra_) : prime_index;
            const uint32_t common_temp =
                basic::StreamingLoadConst(srcs.common_ptr_ + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                acc[j][l] += static_cast<uint64_t>(common_temp) * sv.lane[l];
              }
            }
          } else {
            int common_index = aux_part ? (i + srcs.common_extra_) : i;
            const word *common_ptr = srcs.common_ptr_;
            if (srcs.orig_ptr_ != nullptr &&
                prime_index >= srcs.orig_start_ && prime_index < srcs.orig_end_) {
              common_ptr = srcs.orig_ptr_;
              common_index = i;
            }
            const Vec cv = Vec::Load(common_ptr + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                acc[j][l] += static_cast<uint64_t>(cv.lane[l]) * sv.lane[l];
              }
            }
          }
          ++term_idx;
        }(),
        ...);
#pragma unroll
    for (int j = 0; j < num_poly; ++j) {
#pragma unroll
      for (int l = 0; l < width; ++l) {
        result[j].lane[l] = basic::ReduceMontgomeryU64(acc[j][l], prime, inv_prime);
      }
    }
    if (c0_ptr != nullptr) {
      const int c0_idx = aux_part ? (prime_index + c0_extra) : prime_index;
      const word c0 = basic::StreamingLoadConst(c0_ptr + c0_idx);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        result[0].lane[l] = basic::Add(result[0].lane[l], c0, prime);
      }
    }
  } else {
    if (c0_ptr != nullptr) {
      const int c0_idx = aux_part ? (prime_index + c0_extra) : prime_index;
      const word c0 = basic::StreamingLoadConst(c0_ptr + c0_idx);
#pragma unroll
      for (int l = 0; l < width; ++l) result[0].lane[l] = c0;
    }

    (
        [&] {
          const int src_index = aux_part ? (i + srcs.extra_) : i;
          if constexpr (const_accum) {
            const int common_index = aux_part ? (prime_index + srcs.common_extra_) : prime_index;
            const word common_temp =
                basic::StreamingLoadConst(srcs.common_ptr_ + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                const word mult =
                    basic::MultMontgomery(common_temp, sv.lane[l], prime, inv_prime);
                result[j].lane[l] = basic::Add(result[j].lane[l], mult, prime);
              }
            }
          } else {
            int common_index = aux_part ? (i + srcs.common_extra_) : i;
            const word *common_ptr = srcs.common_ptr_;
            if (srcs.orig_ptr_ != nullptr &&
                prime_index >= srcs.orig_start_ && prime_index < srcs.orig_end_) {
              common_ptr = srcs.orig_ptr_;
              common_index = i;
            }
            const Vec cv = Vec::Load(common_ptr + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                const word mult =
                    basic::MultMontgomery(cv.lane[l], sv.lane[l], prime, inv_prime);
                result[j].lane[l] = basic::Add(result[j].lane[l], mult, prime);
              }
            }
          }
        }(),
        ...);
  }

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    result[j].Store(dst.ptrs_[j] + i);
  }
}

// CAccum/PAccum version with src0 (optional fused c0 scalar add into dst[0])
// PtrLists: CPAccumInputPtrList
template <typename word, int num_poly, bool const_accum, typename... PtrLists>
__global__ void CPAccumAdd(OutputPtrList<word, num_poly> dst,
                           const word *primes,
                           const make_signed_t<word> *inv_primes,
                           int num_q_primes, const word *c0_ptr, int c0_extra,
                           const InputPtrList<word, num_poly> src0,
                           const PtrLists... srcs) {
  static_assert(sizeof...(PtrLists) > 0,
                "CPAccumAdd must have at least one source");
  static_assert(
      (std::is_same_v<PtrLists, CPAccumInputPtrList<word, num_poly>> && ...),
      "CPAccumAdd must have CPAccumInputPtrList as the last source");

  using signed_word = make_signed_t<word>;
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);

  Vec result[num_poly];
  const int src0_index = aux_part ? (i + src0.extra_) : i;
  if constexpr (std::is_same_v<word, uint32_t> && sizeof...(PtrLists) >= 2) {
    uint64_t acc[num_poly][width]{};
    const uint64_t q_shift = static_cast<uint64_t>(prime) << 32;
    int term_idx = 0;
    (
        [&] {
          if (term_idx > 0 && (term_idx & 1) == 0) {
#pragma unroll
            for (int j = 0; j < num_poly; ++j) {
#pragma unroll
              for (int l = 0; l < width; ++l) {
                if (acc[j][l] >= q_shift) acc[j][l] -= q_shift;
              }
            }
          }
          const int src_index = aux_part ? (i + srcs.extra_) : i;
          if constexpr (const_accum) {
            const int common_index =
                aux_part ? (prime_index + srcs.common_extra_) : prime_index;
            const uint32_t common_temp =
                basic::StreamingLoadConst(srcs.common_ptr_ + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                acc[j][l] += static_cast<uint64_t>(common_temp) * sv.lane[l];
              }
            }
          } else {
            int common_index = aux_part ? (i + srcs.common_extra_) : i;
            const word *common_ptr = srcs.common_ptr_;
            if (srcs.orig_ptr_ != nullptr &&
                prime_index >= srcs.orig_start_ && prime_index < srcs.orig_end_) {
              common_ptr = srcs.orig_ptr_;
              common_index = i;
            }
            const Vec cv = Vec::Load(common_ptr + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                acc[j][l] += static_cast<uint64_t>(cv.lane[l]) * sv.lane[l];
              }
            }
          }
          ++term_idx;
        }(),
        ...);
#pragma unroll
    for (int j = 0; j < num_poly; j++) {
      const Vec s0 = Vec::Load(src0.ptrs_[j] + src0_index);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        const word prod = basic::ReduceMontgomeryU64(acc[j][l], prime, inv_prime);
        result[j].lane[l] = basic::Add(s0.lane[l], prod, prime);
      }
    }
    if (c0_ptr != nullptr) {
      const int c0_idx = aux_part ? (prime_index + c0_extra) : prime_index;
      const word c0 = basic::StreamingLoadConst(c0_ptr + c0_idx);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        result[0].lane[l] = basic::Add(result[0].lane[l], c0, prime);
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < num_poly; j++) {
      result[j] = Vec::Load(src0.ptrs_[j] + src0_index);
    }
    if (c0_ptr != nullptr) {
      const int c0_idx = aux_part ? (prime_index + c0_extra) : prime_index;
      const word c0 = basic::StreamingLoadConst(c0_ptr + c0_idx);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        result[0].lane[l] = basic::Add(result[0].lane[l], c0, prime);
      }
    }

    (
        [&] {
          const int src_index = aux_part ? (i + srcs.extra_) : i;
          if constexpr (const_accum) {
            const int common_index = aux_part ? (prime_index + srcs.common_extra_) : prime_index;
            const word common_temp =
                basic::StreamingLoadConst(srcs.common_ptr_ + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                const word mult =
                    basic::MultMontgomery(common_temp, sv.lane[l], prime, inv_prime);
                result[j].lane[l] = basic::Add(result[j].lane[l], mult, prime);
              }
            }
          } else {
            int common_index = aux_part ? (i + srcs.common_extra_) : i;
            const word *common_ptr = srcs.common_ptr_;
            if (srcs.orig_ptr_ != nullptr &&
                prime_index >= srcs.orig_start_ && prime_index < srcs.orig_end_) {
              common_ptr = srcs.orig_ptr_;
              common_index = i;
            }
            const Vec cv = Vec::Load(common_ptr + common_index);
#pragma unroll
            for (int j = 0; j < num_poly; j++) {
              const Vec sv = Vec::Load(srcs.ptrs_[j] + src_index);
#pragma unroll
              for (int l = 0; l < width; ++l) {
                const word mult =
                    basic::MultMontgomery(cv.lane[l], sv.lane[l], prime, inv_prime);
                result[j].lane[l] = basic::Add(result[j].lane[l], mult, prime);
              }
            }
          }
        }(),
        ...);
  }

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    result[j].Store(dst.ptrs_[j] + i);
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

  // Load everything first (uniform fast path when squaring a single ciphertext).
  const Vec b1 = Vec::Load(src1.ptrs_[0] + src1_index);
  const Vec a1 = Vec::Load(src1.ptrs_[1] + src1_index);
  const bool is_square =
      (src1.ptrs_[0] == src2.ptrs_[0] && src1.ptrs_[1] == src2.ptrs_[1] &&
       src1_index == src2_index);
  Vec rb, ra, rr;
  if (is_square) {
#pragma unroll
    for (int l = 0; l < width; ++l) {
      const word bb = basic::MultMontgomery<word>(b1.lane[l], b1.lane[l], prime, inv_prime);
      const word aa = basic::MultMontgomery<word>(a1.lane[l], a1.lane[l], prime, inv_prime);
      const word ba = basic::MultMontgomery<word>(b1.lane[l], a1.lane[l], prime, inv_prime);
      rb.lane[l] = bb;
      ra.lane[l] = basic::Add(ba, ba, prime);
      rr.lane[l] = aa;
    }
  } else {
    const Vec b2 = Vec::Load(src2.ptrs_[0] + src2_index);
    const Vec a2 = Vec::Load(src2.ptrs_[1] + src2_index);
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
  TensorProduct<elem_width<word>>(dst, primes, inv_primes, num_q_primes, src1,
                                  src2);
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

// Unified vectorized device helper for (a * x * y + b) and (a * x * y + b * z)
// and (x * y + b * z) with optional a, b, z. All operands loaded before storing
// so dst may safely alias x, y, or z.
template <typename word, bool kHasA, bool kHasB, bool kHasZ>
__device__ __forceinline__ void TensorAffineImpl(
    OutputPtrList<word, 3> dst, const word *primes,
    const make_signed_t<word> *inv_primes, InputPtrList<word, 2> x,
    InputPtrList<word, 2> y, InputPtrList<word, 2> z, const word *a,
    const word *b) {
  using signed_word = make_signed_t<word>;
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int limb = i >> cm_log_degree();
  const word prime = basic::StreamingLoadConst(primes + limb);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + limb);
  const word factor = kHasA ? basic::StreamingLoadConst(a + limb) : word{0};
  const word addend = kHasB ? basic::StreamingLoadConst(b + limb) : word{0};

  const Vec xb = Vec::Load(x.ptrs_[0] + i);
  const Vec xa = Vec::Load(x.ptrs_[1] + i);
  const bool is_square = (x.ptrs_[0] == y.ptrs_[0] && x.ptrs_[1] == y.ptrs_[1]);
  Vec yb{}, ya{};
  if (!is_square) {
    yb = Vec::Load(y.ptrs_[0] + i);
    ya = Vec::Load(y.ptrs_[1] + i);
  }
  Vec zb{}, za{};
  if constexpr (kHasZ && kHasB) {
    zb = Vec::Load(z.ptrs_[0] + i);
    za = Vec::Load(z.ptrs_[1] + i);
  }

  Vec rb, ra, rr;
  if (is_square) {
#pragma unroll
    for (int l = 0; l < width; ++l) {
      const word b1_u = kHasA
                            ? basic::MultMontgomery(factor, xb.lane[l], prime, inv_prime)
                            : xb.lane[l];
      const word a1_u = kHasA
                            ? basic::MultMontgomery(factor, xa.lane[l], prime, inv_prime)
                            : xa.lane[l];
      word bx = basic::MultMontgomery<word>(b1_u, xb.lane[l], prime, inv_prime);
      const word rx = basic::MultMontgomery<word>(a1_u, xa.lane[l], prime, inv_prime);
      const word ba = basic::MultMontgomery<word>(b1_u, xa.lane[l], prime, inv_prime);
      word ax = basic::Add(ba, ba, prime);
      if constexpr (kHasB) {
        if constexpr (kHasZ) {
          bx = basic::Add(bx, basic::MultMontgomery(addend, zb.lane[l], prime, inv_prime), prime);
          ax = basic::Add(ax, basic::MultMontgomery(addend, za.lane[l], prime, inv_prime), prime);
        } else {
          bx = basic::Add(bx, addend, prime);
        }
      }
      rb.lane[l] = bx;
      ra.lane[l] = ax;
      rr.lane[l] = rx;
    }
  } else {
#pragma unroll
    for (int l = 0; l < width; ++l) {
      const word b1_u = kHasA
                            ? basic::MultMontgomery(factor, xb.lane[l], prime, inv_prime)
                            : xb.lane[l];
      const word a1_u = kHasA
                            ? basic::MultMontgomery(factor, xa.lane[l], prime, inv_prime)
                            : xa.lane[l];
      const signed_word b1 = static_cast<signed_word>(b1_u);
      const signed_word a1 = static_cast<signed_word>(a1_u);
      const signed_word ybl = static_cast<signed_word>(yb.lane[l]);
      const signed_word yal = static_cast<signed_word>(ya.lane[l]);
      const signed_word b1_plus_a1 = (b1 - static_cast<signed_word>(prime)) + a1;
      const signed_word yb_plus_ya = (ybl - static_cast<signed_word>(prime)) + yal;
      auto wide = basic::detail::__mult_wide<signed_word>(b1_plus_a1, yb_plus_ya);
      word ax = basic::ReduceMontgomery(wide, prime, inv_prime);
      word bx = basic::MultMontgomery<word>(b1_u, yb.lane[l], prime, inv_prime);
      const word rx = basic::MultMontgomery<word>(a1_u, ya.lane[l], prime, inv_prime);
      ax = basic::Sub(ax, bx, prime);
      ax = basic::Sub(ax, rx, prime);
      if constexpr (kHasB) {
        if constexpr (kHasZ) {
          bx = basic::Add(bx, basic::MultMontgomery(addend, zb.lane[l], prime, inv_prime), prime);
          ax = basic::Add(ax, basic::MultMontgomery(addend, za.lane[l], prime, inv_prime), prime);
        } else {
          bx = basic::Add(bx, addend, prime);
        }
      }
      rb.lane[l] = bx;
      ra.lane[l] = ax;
      rr.lane[l] = rx;
    }
  }
  rb.Store(dst.ptrs_[0] + i);
  ra.Store(dst.ptrs_[1] + i);
  rr.Store(dst.ptrs_[2] + i);
}

template <typename word, bool kHasA, bool kHasB, bool kHasZ>
__global__ void TensorAffineKernel(OutputPtrList<word, 3> dst,
                                   const word *primes,
                                   const make_signed_t<word> *inv_primes,
                                   InputPtrList<word, 2> x,
                                   InputPtrList<word, 2> y,
                                   InputPtrList<word, 2> z, const word *a,
                                   const word *b) {
  TensorAffineImpl<word, kHasA, kHasB, kHasZ>(dst, primes, inv_primes, x, y, z,
                                              a, b);
}

template <typename word>
struct TensorAffineBatchParams {
  OutputPtrList<word, 3> dst[16];
  InputPtrList<word, 2> x[16];
  InputPtrList<word, 2> y[16];
  InputPtrList<word, 2> z[16];
};
static_assert(sizeof(TensorAffineBatchParams<uint32_t>) < 3500,
              "TensorAffineBatchParams too large");
static_assert(sizeof(TensorAffineBatchParams<uint64_t>) < 3500,
              "TensorAffineBatchParams too large");

template <typename word, bool kHasA, bool kHasB, bool kHasZ>
__global__ void TensorAffineBatchKernel(
    const __grid_constant__ TensorAffineBatchParams<word> params,
    const word *primes, const make_signed_t<word> *inv_primes, const word *a,
    const word *b) {
  const int lane = blockIdx.z;
  TensorAffineImpl<word, kHasA, kHasB, kHasZ>(
      params.dst[lane], primes, inv_primes, params.x[lane], params.y[lane],
      params.z[lane], a, b);
}

template <typename word>
__global__ void TensorSquare(OutputPtrList<word, 3> dst, const word *primes,
                             const make_signed_t<word> *inv_primes,
                             int num_q_primes,
                             const InputPtrList<word, 2> src1) {
  using signed_word = make_signed_t<word>;
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const int src1_index = (prime_index >= num_q_primes) ? (i + src1.extra_) : i;

  const Vec b1 = Vec::Load(src1.ptrs_[0] + src1_index);
  const Vec a1 = Vec::Load(src1.ptrs_[1] + src1_index);
  Vec rb, ra, rr;
#pragma unroll
  for (int l = 0; l < width; ++l) {
    rb.lane[l] = basic::MultMontgomery<word>(b1.lane[l], b1.lane[l], prime, inv_prime);
    const word b1a1 = basic::MultMontgomery<word>(b1.lane[l], a1.lane[l], prime, inv_prime);
    ra.lane[l] = basic::Add<word>(b1a1, b1a1, prime);
    rr.lane[l] = basic::MultMontgomery<word>(a1.lane[l], a1.lane[l], prime, inv_prime);
  }
  rb.Store(dst.ptrs_[0] + i);
  ra.Store(dst.ptrs_[1] + i);
  rr.Store(dst.ptrs_[2] + i);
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

template <typename word>
__global__ void ModUpToMaxPair1(word *dst_bx, word *dst_ax, const word *primes,
                                int num_bx_primes, int num_ax_primes,
                                const word q0, const word *src_bx,
                                const word *src_ax) {
  const int log_degree = cm_log_degree();
  const int degree = 1 << log_degree;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int prime_index = (i >> log_degree);
  const bool is_ax = (blockIdx.z != 0);
  const int limit = is_ax ? num_ax_primes : num_bx_primes;
  if (prime_index >= limit) return;
  const int degree_idx = i & (degree - 1);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const word *src = is_ax ? src_ax : src_bx;
  word *dst = is_ax ? dst_ax : dst_bx;
  dst[i] = basic::StreamingLoad(src + degree_idx) % prime;
}

template <typename word>
__global__ void ModUpToMaxPair2(word *dst_bx, word *dst_ax, const word *primes,
                                int num_bx_primes, int num_ax_primes,
                                const word q0, const word q1,
                                const word *src_bx, const word *src_ax) {
  using signed_word = make_signed_t<word>;
  using signed_d_word = make_signed_double_word_t<word>;
  const int log_degree = cm_log_degree();
  const int degree = 1 << log_degree;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int prime_index = (i >> log_degree);
  const bool is_ax = (blockIdx.z != 0);
  const int limit = is_ax ? num_ax_primes : num_bx_primes;
  if (prime_index >= limit) return;
  const int degree_idx = i & (degree - 1);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const word *src = is_ax ? src_ax : src_bx;
  word *dst = is_ax ? dst_ax : dst_bx;

  const signed_d_word q_prod = basic::detail::__mult_wide(q0, q1);
  const signed_d_word half_q_prod = (q_prod >> 1);
  const word src0 = basic::StreamingLoad(src + degree_idx);
  const word src1 = basic::StreamingLoad(src + degree_idx + degree);
  signed_d_word res = basic::detail::__mult_wide(src0, q1) +
                      basic::detail::__mult_wide(src1, q0);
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
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int half_degree = 1 << (log_degree - 1);
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);

  const bool aux_part = (prime_index >= num_q_primes);
  const int src_index = aux_part ? (i + src.extra_) : i;
  const int i_unit_index =
      (prime_index << log_degree) + (aux_part ? i_unit.extra_ : 0);

  word psi_n_over_2 =
      basic::StreamingLoadConst(i_unit.ptrs_[0] + i_unit_index);
  if (i & half_degree) {
    psi_n_over_2 = prime - psi_n_over_2;
  }

#pragma unroll
  for (int j = 0; j < num_poly; j++) {
    const Vec sv = Vec::Load(src.ptrs_[j] + src_index);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      out.lane[l] = basic::MultMontgomery(sv.lane[l], psi_n_over_2, prime, inv_prime);
    }
    out.Store(dst.ptrs_[j] + i);
  }
}

template <typename word, int num_poly, bool subtract>
__device__ __forceinline__ void PairPackImpl(
    const OutputPtrList<word, num_poly> &dst, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes,
    const InputPtrList<word, num_poly> &a, const InputPtrList<word, num_poly> &b,
    const InputPtrList<word, 1> &i_unit) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int half_degree = 1 << (log_degree - 1);
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int a_idx = aux_part ? (i + a.extra_) : i;
  const int b_idx = aux_part ? (i + b.extra_) : i;
  const int iu_idx =
      (prime_index << log_degree) + (aux_part ? i_unit.extra_ : 0);

  word psi = basic::StreamingLoadConst(i_unit.ptrs_[0] + iu_idx);
  if (i & half_degree) psi = prime - psi;

#pragma unroll
  for (int j = 0; j < num_poly; ++j) {
    const Vec av = Vec::Load(a.ptrs_[j] + a_idx);
    const Vec bv = Vec::Load(b.ptrs_[j] + b_idx);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      const word ib = basic::MultMontgomery(bv.lane[l], psi, prime, inv_prime);
      out.lane[l] = subtract ? basic::Sub(av.lane[l], ib, prime)
                             : basic::Add(av.lane[l], ib, prime);
    }
    out.Store(dst.ptrs_[j] + i);
  }
}

template <typename word, int num_poly, bool subtract>
__global__ void PairPackKernel(
    OutputPtrList<word, num_poly> dst, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes,
    InputPtrList<word, num_poly> left, InputPtrList<word, num_poly> right,
    InputPtrList<word, 1> unit) {
  PairPackImpl<word, num_poly, subtract>(dst, primes, inv_primes, num_q_primes,
                                         left, right, unit);
}

template <typename word, int num_poly>
struct PairPackSubParams {
  static constexpr int capacity = 32;
  OutputPtrList<word, num_poly> dst[capacity];
  InputPtrList<word, num_poly> left[capacity], right[capacity];
};
static_assert(sizeof(PairPackSubParams<uint64_t, 3>) < 3500);

template <typename word, int num_poly>
__global__ void PairPackSubBatchKernel(
    const __grid_constant__ PairPackSubParams<word, num_poly> params,
    const word *primes, const make_signed_t<word> *inv_primes, int num_q,
    InputPtrList<word, 1> unit) {
  const int item = blockIdx.z;
  PairPackImpl<word, num_poly, true>(params.dst[item], primes, inv_primes,
      num_q, params.left[item], params.right[item], unit);
}

// Fused complex UnpackRI: re = z + cj, im = i * (cj - z) (aliasing-safe).
template <typename word, int num_poly, int width = elem_width<word>>
__device__ __forceinline__ void UnpackRIImpl(
    OutputPtrList<word, num_poly> dst_re, OutputPtrList<word, num_poly> dst_im,
    const word *primes, const make_signed_t<word> *inv_primes, int num_q_primes,
    const InputPtrList<word, num_poly> z,
    const InputPtrList<word, num_poly> cj,
    const InputPtrList<word, 1> i_unit) {
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int half_degree = 1 << (log_degree - 1);
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int z_idx = aux_part ? (i + z.extra_) : i;
  const int cj_idx = aux_part ? (i + cj.extra_) : i;
  const int iu_idx =
      (prime_index << log_degree) + (aux_part ? i_unit.extra_ : 0);

  word psi = basic::StreamingLoadConst(i_unit.ptrs_[0] + iu_idx);
  if (i & half_degree) psi = prime - psi;

#pragma unroll
  for (int j = 0; j < num_poly; ++j) {
    const Vec zv = Vec::Load(z.ptrs_[j] + z_idx);
    const Vec cv = Vec::Load(cj.ptrs_[j] + cj_idx);
    Vec re, im;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      re.lane[l] = basic::Add(zv.lane[l], cv.lane[l], prime);
      const word diff = basic::Sub(cv.lane[l], zv.lane[l], prime);
      im.lane[l] = basic::MultMontgomery(diff, psi, prime, inv_prime);
    }
    re.Store(dst_re.ptrs_[j] + i);
    im.Store(dst_im.ptrs_[j] + i);
  }
}

template <typename word, int num_poly>
__global__ void UnpackRIKernel(OutputPtrList<word, num_poly> dst_re,
                               OutputPtrList<word, num_poly> dst_im,
                               const word *primes,
                               const make_signed_t<word> *inv_primes,
                               int num_q_primes,
                               const InputPtrList<word, num_poly> z,
                               const InputPtrList<word, num_poly> cj,
                               const InputPtrList<word, 1> i_unit) {
  UnpackRIImpl<word, num_poly>(dst_re, dst_im, primes, inv_primes, num_q_primes,
                               z, cj, i_unit);
}

template <typename word>
struct UnpackRIBatchParams {
  OutputPtrList<word, 2> dst_re[16];
  OutputPtrList<word, 2> dst_im[16];
  InputPtrList<word, 2> z[16];
  InputPtrList<word, 2> cj[16];
};
static_assert(sizeof(UnpackRIBatchParams<uint32_t>) < 3500,
              "UnpackRIBatchParams too large");

template <typename word>
__global__ void UnpackRIBatchKernel(
    const __grid_constant__ UnpackRIBatchParams<word> params,
    const word *primes, const make_signed_t<word> *inv_primes, int num_q_primes,
    const InputPtrList<word, 1> i_unit) {
  const int b = blockIdx.z;
  UnpackRIImpl<word, 2, batch_elem_width<word>>(
      params.dst_re[b], params.dst_im[b], primes, inv_primes, num_q_primes,
      params.z[b], params.cj[b], i_unit);
}

// Batched leaf CAccum (+ optional inplace + optional c0 scalar add into bx).
template <typename word>
struct CAccumBatchParams {
  OutputPtrList<word, 2> dst[8];
  InputPtrList<word, 2> src[8][8];
  const word *const_ptr[8]{};
  const word *c0_ptr = nullptr;
  int num_terms = 0;
  bool inplace = false;
};
static_assert(sizeof(CAccumBatchParams<uint32_t>) < 3500,
              "CAccumBatchParams too large");
static_assert(sizeof(CAccumBatchParams<uint64_t>) < 3500,
              "CAccumBatchParams too large");

template <typename word>
__global__ void CAccumBatchKernel(
    const __grid_constant__ CAccumBatchParams<word> params, const word *primes,
    const make_signed_t<word> *inv_primes) {
  using signed_word = make_signed_t<word>;
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int b = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const signed_word inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);

  Vec res0{}, res1{};
  if constexpr (std::is_same_v<word, uint32_t>) {
    uint64_t acc0[width]{}, acc1[width]{};
    const uint64_t q_shift = static_cast<uint64_t>(prime) << 32;
#pragma unroll 1
    for (int t = 0; t < params.num_terms; ++t) {
      if (t > 0 && (t & 1) == 0) {
#pragma unroll
        for (int l = 0; l < width; ++l) {
          if (acc0[l] >= q_shift) acc0[l] -= q_shift;
          if (acc1[l] >= q_shift) acc1[l] -= q_shift;
        }
      }
      const uint32_t c = basic::StreamingLoadConst(params.const_ptr[t] + prime_index);
      const Vec s0 = Vec::Load(params.src[b][t].ptrs_[0] + i);
      const Vec s1 = Vec::Load(params.src[b][t].ptrs_[1] + i);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        acc0[l] += static_cast<uint64_t>(c) * s0.lane[l];
        acc1[l] += static_cast<uint64_t>(c) * s1.lane[l];
      }
    }
    if (params.inplace) {
      const Vec d0 = Vec::Load(params.dst[b].ptrs_[0] + i);
      const Vec d1 = Vec::Load(params.dst[b].ptrs_[1] + i);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        res0.lane[l] = basic::Add(
            d0.lane[l], basic::ReduceMontgomeryU64(acc0[l], prime, inv_prime), prime);
        res1.lane[l] = basic::Add(
            d1.lane[l], basic::ReduceMontgomeryU64(acc1[l], prime, inv_prime), prime);
      }
    } else {
#pragma unroll
      for (int l = 0; l < width; ++l) {
        res0.lane[l] = basic::ReduceMontgomeryU64(acc0[l], prime, inv_prime);
        res1.lane[l] = basic::ReduceMontgomeryU64(acc1[l], prime, inv_prime);
      }
    }
    if (params.c0_ptr != nullptr) {
      const word c0 = basic::StreamingLoadConst(params.c0_ptr + prime_index);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        res0.lane[l] = basic::Add(res0.lane[l], c0, prime);
      }
    }
  } else {
    if (params.inplace) {
      res0 = Vec::Load(params.dst[b].ptrs_[0] + i);
      res1 = Vec::Load(params.dst[b].ptrs_[1] + i);
    }
    if (params.c0_ptr != nullptr) {
      const word c0 = basic::StreamingLoadConst(params.c0_ptr + prime_index);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        res0.lane[l] = basic::Add(res0.lane[l], c0, prime);
      }
    }
#pragma unroll 1
    for (int t = 0; t < params.num_terms; ++t) {
      const word c = basic::StreamingLoadConst(params.const_ptr[t] + prime_index);
      const Vec s0 = Vec::Load(params.src[b][t].ptrs_[0] + i);
      const Vec s1 = Vec::Load(params.src[b][t].ptrs_[1] + i);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        res0.lane[l] = basic::Add(
            res0.lane[l], basic::MultMontgomery(c, s0.lane[l], prime, inv_prime),
            prime);
        res1.lane[l] = basic::Add(
            res1.lane[l], basic::MultMontgomery(c, s1.lane[l], prime, inv_prime),
            prime);
      }
    }
  }
  res0.Store(params.dst[b].ptrs_[0] + i);
  res1.Store(params.dst[b].ptrs_[1] + i);
}

// Grid-z batched unary/binary 2-poly elementwise ops (up to 16 lanes).
template <typename word>
struct UnaryBatch2Params {
  OutputPtrList<word, 2> dst[16];
  InputPtrList<word, 2> src[16];
};

template <typename word>
struct BinaryBatch2Params {
  OutputPtrList<word, 2> dst[16];
  InputPtrList<word, 2> lhs[16];
  InputPtrList<word, 2> rhs[16];
};

template <typename word>
struct MultiInlineConstBatchParams {
  OutputPtrList<word, 2> dst[16];
  InputPtrList<word, 2> src[16];
  InlineConst<word> cs[4];
  uint8_t c_idx[16]{};
};
static_assert(sizeof(MultiInlineConstBatchParams<uint32_t>) < 3500,
              "MultiInlineConstBatchParams<uint32_t> too large");
static_assert(sizeof(MultiInlineConstBatchParams<uint64_t>) < 3500,
              "MultiInlineConstBatchParams<uint64_t> too large");

template <typename word>
__global__ void MultConstBatchKernel(
    const __grid_constant__ UnaryBatch2Params<word> params, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes,
    const InputPtrList<word, 1> const_src) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int b = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int c_idx = aux_part ? (prime_index + const_src.extra_) : prime_index;
  const word c = basic::StreamingLoadConst(const_src.ptrs_[0] + c_idx);
  const int src_idx = aux_part ? (i + params.src[b].extra_) : i;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const Vec sv = Vec::Load(params.src[b].ptrs_[j] + src_idx);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l)
      out.lane[l] = basic::MultMontgomery(c, sv.lane[l], prime, inv_prime);
    out.Store(params.dst[b].ptrs_[j] + i);
  }
}

template <typename word>
__global__ void AddBatchKernel(
    const __grid_constant__ BinaryBatch2Params<word> params, const word *primes,
    int num_q_primes) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int b = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int l_idx = aux_part ? (i + params.lhs[b].extra_) : i;
  const int r_idx = aux_part ? (i + params.rhs[b].extra_) : i;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const Vec lv = Vec::Load(params.lhs[b].ptrs_[j] + l_idx);
    const Vec rv = Vec::Load(params.rhs[b].ptrs_[j] + r_idx);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l)
      out.lane[l] = basic::Add(lv.lane[l], rv.lane[l], prime);
    out.Store(params.dst[b].ptrs_[j] + i);
  }
}

template <typename word>
__global__ void AddConstBatchKernel(
    const __grid_constant__ UnaryBatch2Params<word> params, const word *primes,
    int num_q_primes, const InputPtrList<word, 1> const_src) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int b = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int c_idx = aux_part ? (prime_index + const_src.extra_) : prime_index;
  const word c = basic::StreamingLoadConst(const_src.ptrs_[0] + c_idx);
  const int src_idx = aux_part ? (i + params.src[b].extra_) : i;
  const Vec bx = Vec::Load(params.src[b].ptrs_[0] + src_idx);
  Vec out_bx;
#pragma unroll
  for (int l = 0; l < width; ++l) out_bx.lane[l] = basic::Add(bx.lane[l], c, prime);
  out_bx.Store(params.dst[b].ptrs_[0] + i);
  if (params.dst[b].ptrs_[1] != params.src[b].ptrs_[1]) {
    const Vec ax = Vec::Load(params.src[b].ptrs_[1] + src_idx);
    ax.Store(params.dst[b].ptrs_[1] + i);
  }
}

// Inline __grid_constant__ scalar constant kernels (ZERO alloc, ZERO H2D).
template <typename word, int num_poly>
__global__ void MultInlineConstKernel(OutputPtrList<word, num_poly> dst,
                                      const word *primes,
                                      const make_signed_t<word> *inv_primes,
                                      int num_q_primes,
                                      const InputPtrList<word, num_poly> src,
                                      const __grid_constant__ InlineConst<word> c) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const word cv = c.vals[prime_index];
  const int src_idx = (prime_index >= num_q_primes) ? (i + src.extra_) : i;
#pragma unroll
  for (int j = 0; j < num_poly; ++j) {
    const Vec sv = Vec::Load(src.ptrs_[j] + src_idx);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l)
      out.lane[l] = basic::MultMontgomery(cv, sv.lane[l], prime, inv_prime);
    out.Store(dst.ptrs_[j] + i);
  }
}

template <typename word>
__global__ void MultInlineConstBatchKernel(
    const __grid_constant__ MultiInlineConstBatchParams<word> params,
    const word *primes, const make_signed_t<word> *inv_primes,
    int num_q_primes) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int b = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const word cv = params.cs[params.c_idx[b]].vals[prime_index];
  const int src_idx =
      (prime_index >= num_q_primes) ? (i + params.src[b].extra_) : i;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const Vec sv = Vec::Load(params.src[b].ptrs_[j] + src_idx);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l)
      out.lane[l] = basic::MultMontgomery(cv, sv.lane[l], prime, inv_prime);
    out.Store(params.dst[b].ptrs_[j] + i);
  }
}

template <typename word, int num_poly, bool kCopyTail>
__global__ void AddInlineConstKernel(OutputPtrList<word, num_poly> dst,
                                     const word *primes, int num_q_primes,
                                     const InputPtrList<word, num_poly> src,
                                     const __grid_constant__ InlineConst<word> c) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const word cv = c.vals[prime_index];
  const int src_idx = (prime_index >= num_q_primes) ? (i + src.extra_) : i;

  const Vec bx = Vec::Load(src.ptrs_[0] + src_idx);
  Vec out_bx;
#pragma unroll
  for (int l = 0; l < width; ++l) out_bx.lane[l] = basic::Add(bx.lane[l], cv, prime);
  out_bx.Store(dst.ptrs_[0] + i);
  if constexpr (kCopyTail) {
#pragma unroll
    for (int j = 1; j < num_poly; ++j) {
      if (dst.ptrs_[j] != src.ptrs_[j]) {
        const Vec tv = Vec::Load(src.ptrs_[j] + src_idx);
        tv.Store(dst.ptrs_[j] + i);
      }
    }
  }
}

template <typename word>
__global__ void AddInlineConstBatchKernel(
    const __grid_constant__ MultiInlineConstBatchParams<word> params,
    const word *primes, int num_q_primes) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int b = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const word cv = params.cs[params.c_idx[b]].vals[prime_index];
  const int src_idx =
      (prime_index >= num_q_primes) ? (i + params.src[b].extra_) : i;

  const Vec bx = Vec::Load(params.src[b].ptrs_[0] + src_idx);
  Vec out_bx;
#pragma unroll
  for (int l = 0; l < width; ++l) out_bx.lane[l] = basic::Add(bx.lane[l], cv, prime);
  out_bx.Store(params.dst[b].ptrs_[0] + i);
  if (params.dst[b].ptrs_[1] != params.src[b].ptrs_[1]) {
    const Vec ax = Vec::Load(params.src[b].ptrs_[1] + src_idx);
    ax.Store(params.dst[b].ptrs_[1] + i);
  }
}

// Fused Affine: dst.bx = a * src.bx + b, dst.ax = a * src.ax (grid-z batched).
template <typename word>
__global__ void AffineInlineConstBatchKernel(
    const __grid_constant__ UnaryBatch2Params<word> params, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes,
    const __grid_constant__ InlineConst<word> a,
    const __grid_constant__ InlineConst<word> b_const) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int lane = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const word av = a.vals[prime_index];
  const word bv = b_const.vals[prime_index];
  const int src_idx =
      (prime_index >= num_q_primes) ? (i + params.src[lane].extra_) : i;

  const Vec sbx = Vec::Load(params.src[lane].ptrs_[0] + src_idx);
  const Vec sax = Vec::Load(params.src[lane].ptrs_[1] + src_idx);
  Vec obx, oax;
#pragma unroll
  for (int l = 0; l < width; ++l) {
    obx.lane[l] = basic::Add(
        basic::MultMontgomery(av, sbx.lane[l], prime, inv_prime), bv, prime);
    oax.lane[l] = basic::MultMontgomery(av, sax.lane[l], prime, inv_prime);
  }
  obx.Store(params.dst[lane].ptrs_[0] + i);
  oax.Store(params.dst[lane].ptrs_[1] + i);
}

// Fused DoubleSubOne: dst.bx = (src.bx + src.bx) + neg_one, dst.ax = src.ax + src.ax
template <typename word>
__global__ void DoubleSubOneInlineBatchKernel(
    const __grid_constant__ UnaryBatch2Params<word> params, const word *primes,
    int num_q_primes, const __grid_constant__ InlineConst<word> neg_one) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int lane = blockIdx.z;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const word c = neg_one.vals[prime_index];
  const int src_idx =
      (prime_index >= num_q_primes) ? (i + params.src[lane].extra_) : i;

  const Vec sbx = Vec::Load(params.src[lane].ptrs_[0] + src_idx);
  const Vec sax = Vec::Load(params.src[lane].ptrs_[1] + src_idx);
  Vec obx, oax;
#pragma unroll
  for (int l = 0; l < width; ++l) {
    const word dbl_b = basic::Add(sbx.lane[l], sbx.lane[l], prime);
    obx.lane[l] = basic::Add(dbl_b, c, prime);
    oax.lane[l] = basic::Add(sax.lane[l], sax.lane[l], prime);
  }
  obx.Store(params.dst[lane].ptrs_[0] + i);
  oax.Store(params.dst[lane].ptrs_[1] + i);
}

// Fused SubMultInlineConst: dst = (a - b) * c (2-iter Boot residual).
template <typename word, int num_poly>
__global__ void SubMultInlineConstKernel(
    OutputPtrList<word, num_poly> dst, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes,
    const InputPtrList<word, num_poly> a, const InputPtrList<word, num_poly> b,
    const __grid_constant__ InlineConst<word> c) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const word cv = c.vals[prime_index];
  const bool aux_part = (prime_index >= num_q_primes);
  const int a_idx = aux_part ? (i + a.extra_) : i;
  const int b_idx = aux_part ? (i + b.extra_) : i;
#pragma unroll
  for (int j = 0; j < num_poly; ++j) {
    const Vec av = Vec::Load(a.ptrs_[j] + a_idx);
    const Vec bv = Vec::Load(b.ptrs_[j] + b_idx);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l) {
      const word diff = basic::Sub(av.lane[l], bv.lane[l], prime);
      out.lane[l] = basic::MultMontgomery(cv, diff, prime, inv_prime);
    }
    out.Store(dst.ptrs_[j] + i);
  }
}

// Fused PseudoModUp + ZeroExtend: for limb < num_q write src*p_prod, else 0.
template <typename word, int num_poly>
__global__ void PseudoModUpZeroExtendKernel(
    OutputPtrList<word, num_poly> dst, const word *primes,
    const make_signed_t<word> *inv_primes, int num_q_primes,
    const InputPtrList<word, num_poly> src, const word *p_prod) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  if (prime_index >= num_q_primes) {
    Vec z{};
#pragma unroll
    for (int j = 0; j < num_poly; ++j) z.Store(dst.ptrs_[j] + i);
    return;
  }
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const word pp = basic::StreamingLoadConst(p_prod + prime_index);
#pragma unroll
  for (int j = 0; j < num_poly; ++j) {
    const Vec sv = Vec::Load(src.ptrs_[j] + i);
    Vec out;
#pragma unroll
    for (int l = 0; l < width; ++l)
      out.lane[l] = basic::MultMontgomery(pp, sv.lane[l], prime, inv_prime);
    out.Store(dst.ptrs_[j] + i);
  }
}

// Fused PMult + PProd*orig_bx add for SSE ModUpToMax StD key-switch.
template <typename word>
__global__ void PMultAddPProdKernel(OutputPtrList<word, 2> dst,
                                    const word *primes,
                                    const make_signed_t<word> *inv_primes,
                                    int num_q_primes,
                                    const InputPtrList<word, 2> key_src,
                                    const word *pt_src, int pt_extra,
                                    const word *orig_bx, const word *p_prod) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int k_idx = aux_part ? (i + key_src.extra_) : i;
  const int p_idx = aux_part ? (i + pt_extra) : i;

  const Vec pv = Vec::Load(pt_src + p_idx);
  const Vec kb = Vec::Load(key_src.ptrs_[0] + k_idx);
  const Vec ka = Vec::Load(key_src.ptrs_[1] + k_idx);
  Vec ob, oa;
  if (!aux_part) {
    const word pp = basic::StreamingLoadConst(p_prod + prime_index);
    const Vec orig = Vec::Load(orig_bx + i);
#pragma unroll
    for (int l = 0; l < width; ++l) {
      const word kb_p = basic::MultMontgomery(pv.lane[l], kb.lane[l], prime, inv_prime);
      const word ob_p = basic::MultMontgomery(pp, orig.lane[l], prime, inv_prime);
      ob.lane[l] = basic::Add(kb_p, ob_p, prime);
      oa.lane[l] = basic::MultMontgomery(pv.lane[l], ka.lane[l], prime, inv_prime);
    }
  } else {
#pragma unroll
    for (int l = 0; l < width; ++l) {
      ob.lane[l] = basic::MultMontgomery(pv.lane[l], kb.lane[l], prime, inv_prime);
      oa.lane[l] = basic::MultMontgomery(pv.lane[l], ka.lane[l], prime, inv_prime);
    }
  }
  ob.Store(dst.ptrs_[0] + i);
  oa.Store(dst.ptrs_[1] + i);
}

template <typename word, int kBatch>
struct PMultAddPProdBatchParams {
  word *dst_b[kBatch]{};
  word *dst_a[kBatch]{};
  const word *pt_src[kBatch]{};
  const word *orig_bx[kBatch]{};
  int pt_extra[kBatch]{};
};

// Batched SSE StD key-switch: reads std_key (kb, ka) ONCE across kBatch CTs.
template <typename word, int kBatch>
__global__ void PMultAddPProdBatchKernel(
    const __grid_constant__ PMultAddPProdBatchParams<word, kBatch> params,
    const word *primes, const make_signed_t<word> *inv_primes,
    int num_q_primes, const word *key_b, const word *key_a, int key_extra,
    const word *p_prod) {
  constexpr int width = elem_width<word>;
  using Vec = Coefficients<word, width>;
  const int log_degree = cm_log_degree();
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  const int prime_index = (i >> log_degree);
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const make_signed_t<word> inv_prime =
      basic::StreamingLoadConst(inv_primes + prime_index);
  const bool aux_part = (prime_index >= num_q_primes);
  const int k_idx = aux_part ? (i + key_extra) : i;
  const Vec kb = Vec::Load(key_b + k_idx);
  const Vec ka = Vec::Load(key_a + k_idx);
  const word pp =
      !aux_part ? basic::StreamingLoadConst(p_prod + prime_index) : word(0);
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    const int p_idx = aux_part ? (i + params.pt_extra[b]) : i;
    const Vec pv = Vec::Load(params.pt_src[b] + p_idx);
    Vec ob, oa;
    if (!aux_part) {
      const Vec orig = Vec::Load(params.orig_bx[b] + i);
#pragma unroll
      for (int l = 0; l < width; ++l) {
        const word kb_p = basic::MultMontgomery(pv.lane[l], kb.lane[l], prime, inv_prime);
        const word ob_p = basic::MultMontgomery(pp, orig.lane[l], prime, inv_prime);
        ob.lane[l] = basic::Add(kb_p, ob_p, prime);
        oa.lane[l] = basic::MultMontgomery(pv.lane[l], ka.lane[l], prime, inv_prime);
      }
    } else {
#pragma unroll
      for (int l = 0; l < width; ++l) {
        ob.lane[l] = basic::MultMontgomery(pv.lane[l], kb.lane[l], prime, inv_prime);
        oa.lane[l] = basic::MultMontgomery(pv.lane[l], ka.lane[l], prime, inv_prime);
      }
    }
    ob.Store(params.dst_b[b] + i);
    oa.Store(params.dst_a[b] + i);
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, j> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;

    kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, j> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;

    kernel::Sub<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;

    kernel::Neg<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, j> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;

    kernel::Mult<word, j>
        <<<grid_dim / kernel::elem_width<word>, kernel_block_dim_, 0, stream>>>(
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> src_const_ptr_list(src_const);
    src_const_ptr_list.extra_ = src_const.QSize() - num_q_primes;

    kernel::AddConst<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> src_const_ptr_list(src_const);
    src_const_ptr_list.extra_ = src_const.QSize() - num_q_primes;

    kernel::SubConst<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> src_const_ptr_list(src_const);
    src_const_ptr_list.extra_ = src_const.QSize() - num_q_primes;

    kernel::SubOppositeConst<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  TensorConstAddZ(dst, np, x, y, nullptr, &a, &b, stream);
}

template <typename word>
void ElementWiseHandler<word>::Tensor(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src1,
    const std::vector<DvConstView<word>> &src2) const {
  // Check the size of the vectors
  AssertTrue(dst.size() == 3 && src1.size() == 2 && src2.size() == 2,
             "Tensor: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = param_.GetInvPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  OutputPtrList<word, 3> dst_ptr_list(dst);
  InputPtrList<word, 2> src1_ptr_list(src1);
  src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;

  if (src1.at(0).data() == src2.at(0).data() &&
      src1.at(1).data() == src2.at(1).data()) {
    kernel::TensorSquare<word><<<grid_dim, kernel_block_dim_, 0, stream>>>(
        dst_ptr_list, primes, inv_primes, num_q_primes, src1_ptr_list);
  } else {
    InputPtrList<word, 2> src2_ptr_list(src2);
    src2_ptr_list.extra_ = src2.at(0).QSize() - q_size;
    kernel::Tensor<word><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  const cudaStream_t stream = ActiveStream();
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
    kernel::TensorBatch<<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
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

    kernel::Permute<word, j><<<grid_dim, kernel_block_dim_, 0, ActiveStream()>>>(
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

    const cudaStream_t stream = ActiveStream();
    if (has_extra_ct) {
      InputPtrList<word, j> extra_ct(srcs.back());
      extra_ct.extra_ = srcs.back().at(0).QSize() - q_size;

      // Hard-coded kernel launch
      switch (num_accum) {
        case 1:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0]);
          break;
        case 2:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1]);
          break;
        case 3:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2]);
          break;
        case 4:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3]);
          break;
        case 5:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4]);
          break;
        case 6:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5]);
          break;
        case 7:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, extra_ct, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5], src_ptr_list[6]);
          break;
        case 8:
          kernel::PermuteAccumAdd<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0]);
          break;
        case 2:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1]);
          break;
        case 3:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2]);
          break;
        case 4:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3]);
          break;
        case 5:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4]);
          break;
        case 6:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5]);
          break;
        case 7:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
              src_ptr_list[1], src_ptr_list[2], src_ptr_list[3],
              src_ptr_list[4], src_ptr_list[5], src_ptr_list[6]);
          break;
        case 8:
          kernel::PermuteAccum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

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
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1]);
        break;
      case 3:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2]);
        break;
      case 4:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3]);
        break;
      case 5:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3], src_ptr_list[4]);
        break;
      case 6:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
            src_ptr_list[5]);
        break;
      case 7:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_ptr_list, primes, num_q_primes, src_ptr_list[0],
            src_ptr_list[1], src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
            src_ptr_list[5], src_ptr_list[6]);
        break;
      case 8:
        kernel::Sum<word, j><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
    const std::vector<DvConstView<word>> &common_srcs,
    const DvConstView<word> *add_const) const {
  if (kMergeCMult) {
    CPAccumWorker<true>(dst, np, ct_srcs, common_srcs, nullptr, nullptr,
                        add_const);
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
  if (add_const != nullptr) {
    std::vector<DvView<word>> bx_dst{dst.at(0)};
    std::vector<DvConstView<word>> bx_src{dst_const_view.at(0)};
    AddConst(bx_dst, np, bx_src, *add_const);
  }
}

template <typename word>
void ElementWiseHandler<word>::FillSeededAx(DeviceVector<word> &dst,
                                             const NPInfo &np,
                                             const uint32_t seed[8],
                                             int digit, int cached_q) const {
  const int degree = param_.degree_;
  const int count = np.GetNumTotal() * degree;
  if (cached_q == -1) cached_q = np.GetNumQ();
  AssertTrue(cached_q >= 0 && cached_q <= np.GetNumQ() &&
                 (cached_q == np.GetNumQ() || degree % 256 == 0) &&
                 static_cast<int>(dst.size()) == (cached_q + np.num_aux_) * degree,
             "FillSeededAx: destination size mismatch");
  const int threads = (count + 255) / 256 * 32;
  const int blocks = (threads + kernel_block_dim_ - 1) / kernel_block_dim_;
  SeededKey seed_val{};
  for (int i = 0; i < 8; ++i) seed_val.words[i] = seed[i];
  seed_val.enabled = true;
  kernel::FillSeededUniformKernel<word>
      <<<blocks, kernel_block_dim_, 0, ActiveStream()>>>(
          dst.data(), param_.GetPrimesPtr(np), param_.GetMuPrimesPtr(np), count,
          degree, seed_val, digit, cached_q, np.GetNumQ());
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
    kernel::PackEvkBxKernel<<<blocks, block_threads, 0, ActiveStream()>>>(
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
    if (bx_packed_meta != nullptr) {
      kernel::PAccumSeededKernel<word, decltype(uo_tag)::value,
                                 decltype(rx_tag)::value,
                                 kPerm, true><<<blocks, 128, smem_bytes, ActiveStream()>>>(
          dst[0].data(), dst[1].data(), param_.GetPrimesPtr(np),
          param_.GetInvPrimesPtr(np), param_.GetMuPrimesPtr(np), np.GetNumQ(),
          param_.degree_, num_accum, np.GetNumTotal(), front_offset, inputs,
          orig_ptr, p_prod, orig_bx, orig_ax, inv_gf, accumulate, identity_ax,
          bx_packed_meta);
    } else {
      kernel::PAccumSeededKernel<word, decltype(uo_tag)::value,
                                 decltype(rx_tag)::value,
                                 kPerm, false><<<blocks, 128, smem_bytes, ActiveStream()>>>(
          dst[0].data(), dst[1].data(), param_.GetPrimesPtr(np),
          param_.GetInvPrimesPtr(np), param_.GetMuPrimesPtr(np), np.GetNumQ(),
          param_.degree_, num_accum, np.GetNumTotal(), front_offset, inputs,
          orig_ptr, p_prod, orig_bx, orig_ax, inv_gf, accumulate, identity_ax,
          bx_packed_meta);
    }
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
  if constexpr (std::is_same_v<word, uint32_t>) {
    if (param_.degree_ % 1024 == 0) {
      std::vector<std::vector<DvView<word>>> dsts{dst};
      std::vector<std::vector<DvConstView<word>>> modup_srcs{pt_srcs};
      std::vector<ModUpOriginalSlices<word>> slices_vec;
      if (original_slices != nullptr) slices_vec.push_back(*original_slices);
      std::vector<const word *> orig_bxs{orig_bx};
      std::vector<const word *> orig_axs;
      if (orig_ax != nullptr) orig_axs.push_back(orig_ax);
      std::vector<const word *> identity_axs;
      if (identity_ax != nullptr) identity_axs.push_back(identity_ax);
      MultKeyFusedBatch(dsts, np, ct_srcs, modup_srcs,
                        original_slices != nullptr ? &slices_vec : nullptr,
                        original_digits, p_prod, orig_bxs, orig_axs,
                        permute_amount, nullptr, 0, accumulate, identity_axs,
                        nullptr);
      return;
    }
  }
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
    const cudaStream_t stream = ActiveStream();
    switch (num_accum) {
      case 1:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0]);
        break;
      case 2:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0], d[1]);
        break;
      case 3:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0], d[1], d[2]);
        break;
      case 4:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                dst[0].data(), dst[1].data(), primes, inv_primes, nq, p_prod,
                orig_bx, orig_ax, inv_gf, accumulate, identity_ax, d[0], d[1], d[2], d[3]);
        break;
      case 5:
        kernel::MultKeyFusedStoredKernel<word, kRx, kPerm>
            <<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
    const cudaStream_t stream = ActiveStream();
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
        if (bx_packed_meta != nullptr) {
          if constexpr (kBatch >= 4) {
            static bool carveout_set_pk = false;
            if (!carveout_set_pk && !IsGraphCapturing()) {
              (void)cudaFuncSetAttribute(
                  kernel::PAccumSeededBatchKernel<kBatch, kRx, kPerm, kAccum,
                                                  kIdentity, true>,
                  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
              carveout_set_pk = true;
            }
          }
          kernel::PAccumSeededBatchKernel<kBatch, kRx, kPerm, kAccum, kIdentity, true>
              <<<total_count / (128 * 8), 128, smem_bytes, stream>>>(
                  params, key, primes, inv_primes, param_.GetMuPrimesPtr(np), nq);
        } else {
          if constexpr (kBatch >= 4) {
            static bool carveout_set = false;
            if (!carveout_set && !IsGraphCapturing()) {
              (void)cudaFuncSetAttribute(
                  kernel::PAccumSeededBatchKernel<kBatch, kRx, kPerm, kAccum,
                                                  kIdentity, false>,
                  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
              carveout_set = true;
            }
          }
          kernel::PAccumSeededBatchKernel<kBatch, kRx, kPerm, kAccum, kIdentity, false>
              <<<total_count / (128 * 8), 128, smem_bytes, stream>>>(
                  params, key, primes, inv_primes, param_.GetMuPrimesPtr(np), nq);
        }
        return;
      }
      if constexpr (kPerm) {
        if (param_.degree_ % 1024 == 0) {
          const size_t smem_bytes = 4u * 256u * sizeof(uint32_t);
          kernel::PAccumHotBatchKernel<kBatch, kRx, true, kAccum, kIdentity>
              <<<total_count / (128 * 8), 128, smem_bytes, stream>>>(
                  params, primes, inv_primes, nq);
          return;
        }
      }
    }
    kernel::MultKeyFusedStoredBatchKernel<word, kBatch, kRx, kPerm, true,
                                         kAccum, kIdentity>
        <<<grid_dim, kernel_block_dim_, 0, stream>>>(params, primes, inv_primes,
                                                     nq);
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
    if constexpr (std::is_same_v<word, uint32_t>) {
      if (param_.degree_ % 1024 == 0) {
        const size_t smem_bytes = 4u * 512u * sizeof(uint32_t);
        kernel::MultKeyFusedSumBatchHotKernel<kBatch, kAccum, kIdentity>
            <<<total_count / (128 * 8), 128, smem_bytes, ActiveStream()>>>(
                params, primes, inv_primes, nq);
        return;
      }
    }
    kernel::MultKeyFusedSumBatchKernel<word, kBatch, false, true, kAccum,
                                       kIdentity>
        <<<grid_dim, kernel_block_dim_, 0, ActiveStream()>>>(params, primes,
                                                             inv_primes, nq);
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
    const std::vector<const uint32_t *> *bx_packed_metas,
    const std::vector<std::vector<const word *>> *key_ax_ptrs) const {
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
    AssertTrue(param_.degree_ % 1024 == 0,
               "MultKeyFusedSumBatchSeeded requires degree multiple of 1024");

    const int q_size = np.GetNumQ() * param_.degree_;
    const int total_count = np.GetNumTotal() * param_.degree_;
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
        const uint32_t gf = PermuteAmountToGaloisFactor(permute_amounts[step]);
        params.galois_factor[s] = gf;
        params.inv_galois_factor[s] = InvertOddMod2Pow32(gf);
        params.key_extra[s] = key_bx_srcs[step][0].QSize() - q_size;
        params.bx_packed_meta[s] =
            (bx_packed_metas != nullptr &&
             step < static_cast<int>(bx_packed_metas->size()))
                ? (*bx_packed_metas)[step]
                : nullptr;
        for (int w = 0; w < 8; ++w) params.seeds[s][w] = seeds[step][w];
        for (int d = 0; d < num_digits; ++d) {
          params.key_bx[s][d] = key_bx_srcs[step][d].data();
          params.key_ax[s][d] =
              (key_ax_ptrs != nullptr &&
               step < static_cast<int>(key_ax_ptrs->size()) &&
               d < static_cast<int>((*key_ax_ptrs)[step].size()))
                  ? (*key_ax_ptrs)[step][d]
                  : nullptr;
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
      constexpr int kWarps = (kBatch == 8 ? 2 : 4);
      constexpr int kThreads = kWarps * 32;
      const int batch_grid = total_count / (kThreads * 8);
      const size_t smem_bytes =
          static_cast<size_t>(kWarps) * static_cast<size_t>(kBatch) * 512u *
          sizeof(uint32_t);
      bool any_packed_step = false;
      for (int s = 0; s < step_count; ++s) {
        if (params.bx_packed_meta[s] != nullptr) any_packed_step = true;
      }
      if (any_packed_step) {
        if constexpr (kBatch >= 2) {
          static bool carveout_set_pk = false;
          if (!carveout_set_pk && !IsGraphCapturing()) {
            (void)cudaFuncSetAttribute(
                kernel::MultKeyFusedSumBatchSeededKernel<kBatch, kAccum,
                                                         kIdentity, kWarps, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            carveout_set_pk = true;
          }
        }
        kernel::MultKeyFusedSumBatchSeededKernel<kBatch, kAccum, kIdentity, kWarps, true>
            <<<batch_grid, kThreads, smem_bytes, ActiveStream()>>>(
                params, primes, inv_primes, mu_primes, nq);
      } else {
        if constexpr (kBatch >= 2) {
          static bool carveout_set = false;
          if (!carveout_set && !IsGraphCapturing()) {
            (void)cudaFuncSetAttribute(
                kernel::MultKeyFusedSumBatchSeededKernel<kBatch, kAccum,
                                                         kIdentity, kWarps, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            carveout_set = true;
          }
        }
        kernel::MultKeyFusedSumBatchSeededKernel<kBatch, kAccum, kIdentity, kWarps, false>
            <<<batch_grid, kThreads, smem_bytes, ActiveStream()>>>(
                params, primes, inv_primes, mu_primes, nq);
      }
    };

    for (int step_base = 0; step_base < step_total;
         step_base += kernel::kMaxSumSteps) {
      const int step_count =
          std::min(kernel::kMaxSumSteps, step_total - step_base);
      auto launch_batch_sizes = [&](auto accum_tag, auto identity_tag) {
        int base = 0;
        for (; base + 8 <= batch_total; base += 8)
          launch_batches(step_base, step_count, base,
                         std::integral_constant<int, 8>{}, accum_tag,
                         identity_tag);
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
void ElementWiseHandler<word>::HoistedRotMultiStepSeeded(
    std::vector<std::vector<std::vector<DvView<word>>>> &dsts,
    const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &key_bx_srcs,
    const std::vector<std::array<uint32_t, 8>> &seeds,
    const std::vector<int> &active_digits,
    const std::vector<std::vector<DvConstView<word>>> &modup_srcs,
    const std::vector<ModUpOriginalSlices<word>> *original_slices,
    const word *p_prod, const std::vector<const word *> &orig_bxs,
    const std::vector<int> &permute_amounts, int front_offset) const {
  if constexpr (!std::is_same_v<word, uint32_t>) {
    Fail("HoistedRotMultiStepSeeded requires uint32_t");
  } else {
    const int step_total = static_cast<int>(dsts.size());
    if (step_total == 0) return;
    const int batch_total = static_cast<int>(dsts[0].size());
    const int num_digits = static_cast<int>(active_digits.size());
    if (batch_total == 0 || num_digits == 0) return;
    AssertTrue(num_digits <= 5 && param_.degree_ % 1024 == 0,
               "HoistedRotMultiStepSeeded: unsupported config");
    const int q_size = np.GetNumQ() * param_.degree_;
    const int total_count = np.GetNumTotal() * param_.degree_;
    const uint32_t *primes = param_.GetPrimesPtr(np);
    const int32_t *inv_primes = param_.GetInvPrimesPtr(np);
    const uint64_t *mu_primes = param_.GetMuPrimesPtr(np);
    const int nq = np.GetNumQ();

    auto launch = [&](int step_base, int step_count, int batch_base,
                      auto batch_tag, auto warps_tag) {
      constexpr int kBatch = decltype(batch_tag)::value;
      constexpr int kWarps = decltype(warps_tag)::value;
      constexpr int kThreads = kWarps * 32;
      kernel::HoistedRotMultiStepParams<kBatch> params{};
      params.p_prod = p_prod;
      params.num_digits = num_digits;
      params.num_steps = step_count;
      params.front_offset = front_offset;
      for (int d = 0; d < num_digits; ++d) params.digits[d] = active_digits[d];
      for (int s = 0; s < step_count; ++s) {
        const int step = step_base + s;
        params.inv_galois[s] =
            InvertOddMod2Pow32(PermuteAmountToGaloisFactor(permute_amounts[step]));
        params.key_extra[s] = key_bx_srcs[step][0].QSize() - q_size;
        for (int w = 0; w < 8; ++w) params.seeds[s][w] = seeds[step][w];
        for (int d = 0; d < num_digits; ++d) {
          params.key_bx[s][d] = key_bx_srcs[step][d].data();
        }
      }
      for (int b = 0; b < kBatch; ++b) {
        const int idx = batch_base + b;
        params.add_bx[b] = orig_bxs[idx];
        for (int s = 0; s < step_count; ++s) {
          params.dst_b[b][s] = dsts[step_base + s][idx][0].data();
          params.dst_a[b][s] = dsts[step_base + s][idx][1].data();
        }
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
          static_cast<size_t>(kWarps) * static_cast<size_t>(kBatch) *
          static_cast<size_t>(num_digits + 2) * 256u * sizeof(uint32_t);
      static bool carveout_set = false;
      if (!carveout_set && !IsGraphCapturing()) {
        (void)cudaFuncSetAttribute(
            kernel::HoistedRotMultiStepSeededKernel<kBatch, kWarps>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carveout_set = true;
      }
      const int blocks = total_count / (kThreads * 8);
      kernel::HoistedRotMultiStepSeededKernel<kBatch, kWarps>
          <<<blocks, kThreads, smem_bytes, ActiveStream()>>>(
              params, primes, inv_primes, mu_primes, nq);
    };

    for (int step_base = 0; step_base < step_total;
         step_base += kernel::HoistedRotMultiStepParams<4>::kMaxSteps) {
      const int step_count = std::min(
          kernel::HoistedRotMultiStepParams<4>::kMaxSteps,
          step_total - step_base);
      int base = 0;
      if (num_digits <= 4) {
        for (; base + 4 <= batch_total; base += 4)
          launch(step_base, step_count, base,
                 std::integral_constant<int, 4>{},
                 std::integral_constant<int, 2>{});
        for (; base + 2 <= batch_total; base += 2)
          launch(step_base, step_count, base,
                 std::integral_constant<int, 2>{},
                 std::integral_constant<int, 4>{});
      } else {
        for (; base + 2 <= batch_total; base += 2)
          launch(step_base, step_count, base,
                 std::integral_constant<int, 2>{},
                 std::integral_constant<int, 2>{});
      }
      if (base < batch_total)
        launch(step_base, step_count, base,
               std::integral_constant<int, 1>{},
               std::integral_constant<int, 4>{});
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
    const std::vector<int> *original_digits,
    const DvConstView<word> *add_const) const {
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

    // Recursive call to accumulate the front and back; apply add_const once.
    CPAccumWorker<const_accum>(temp_view, np, ct_srcs_back, common_srcs_back,
                               original_slices, digits_back_ptr, nullptr);
    CPAccumWorker<const_accum>(dst, np, ct_srcs_front, common_srcs_front,
                               original_slices, digits_front_ptr, add_const);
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
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  const word *c0_ptr = add_const ? add_const->data() : nullptr;
  const int c0_extra = add_const ? (add_const->QSize() - num_q_primes) : 0;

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
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0]);
          break;
        case 2:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0], src_ptr_list[1]);
          break;
        case 3:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0], src_ptr_list[1],
                  src_ptr_list[2]);
          break;
        case 4:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0], src_ptr_list[1],
                  src_ptr_list[2], src_ptr_list[3]);
          break;
        case 5:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0], src_ptr_list[1],
                  src_ptr_list[2], src_ptr_list[3], src_ptr_list[4]);
          break;
        case 6:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0], src_ptr_list[1],
                  src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
                  src_ptr_list[5]);
          break;
        case 7:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0], src_ptr_list[1],
                  src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
                  src_ptr_list[5], src_ptr_list[6]);
          break;
        case 8:
          kernel::CPAccumAdd<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src0, src_ptr_list[0], src_ptr_list[1],
                  src_ptr_list[2], src_ptr_list[3], src_ptr_list[4],
                  src_ptr_list[5], src_ptr_list[6], src_ptr_list[7]);
          break;
        default:
          Fail("CPAccum: Invalid number of accumulations");
          break;
      }
    } else {
      switch (num_accum) {
        case 1:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0]);
          break;
        case 2:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0], src_ptr_list[1]);
          break;
        case 3:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0], src_ptr_list[1], src_ptr_list[2]);
          break;
        case 4:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3]);
          break;
        case 5:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4]);
          break;
        case 6:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5]);
          break;
        case 7:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
                  src_ptr_list[3], src_ptr_list[4], src_ptr_list[5],
                  src_ptr_list[6]);
          break;
        case 8:
          kernel::CPAccum<word, j, const_accum>
              <<<grid_dim, kernel_block_dim_, 0, stream>>>(
                  dst_ptr_list, primes, inv_primes, num_q_primes, c0_ptr,
                  c0_extra, src_ptr_list[0], src_ptr_list[1], src_ptr_list[2],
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
  int num_aux = dst.AuxSize() / param_.degree_;
  NPInfo max_np = param_.LevelToNP(param_.max_level_, num_aux);
  NPInfo min_np = param_.LevelToNP(-1);
  std::vector<word> base_primes = param_.GetPrimeVector(min_np);
  auto dst_temp = std::vector<DvView<word>>{dst};
  AssertNPMatch(dst_temp, max_np);

  const word *primes = param_.GetPrimesPtr(max_np);
  int grid_dim = max_np.GetNumTotal() * param_.degree_ / kernel_block_dim_;
  const cudaStream_t stream = ActiveStream();

  if (base_primes.size() == 2) {
    kernel::ModUpToMax2<word><<<grid_dim, kernel_block_dim_, 0, stream>>>(
        dst.data(), primes, base_primes.at(0), base_primes.at(1), src1.data());
  } else if (base_primes.size() == 1) {
    kernel::ModUpToMax1<word><<<grid_dim, kernel_block_dim_, 0, stream>>>(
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
  int num_poly = dst.size();
  AssertTrue(num_poly == static_cast<int>(src1.size()),
             "MultImaginaryUnit: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "MultImaginaryUnit: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  const make_signed_t<word> *inv_primes = param_.GetInvPrimesPtr(np);
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int grid_dim = np.GetNumTotal() * param_.degree_ /
                 (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_ptr_list(dst);
    InputPtrList<word, j> src1_ptr_list(src1);
    src1_ptr_list.extra_ = src1.at(0).QSize() - q_size;
    InputPtrList<word, 1> i_unit(src_i_unit);
    i_unit.extra_ = src_i_unit.QSize() - q_size;

    kernel::MultImaginaryUnit<word, j>
        <<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_ptr_list, primes, inv_primes, num_q_primes, src1_ptr_list,
            i_unit);
  });
}

template <typename word>
void ElementWiseHandler<word>::PairPack(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &a,
    const std::vector<DvConstView<word>> &b,
    const DvConstView<word> &src_i_unit, bool subtract) const {
  const int num_poly = static_cast<int>(dst.size());
  AssertTrue(num_poly == static_cast<int>(a.size()) &&
                 num_poly == static_cast<int>(b.size()),
             "PairPack: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "PairPack: Invalid number of polynomials");
  AssertNPMatch(dst, np);

  const word *primes = param_.GetPrimesPtr(np);
  const auto *inv_primes = param_.GetInvPrimesPtr(np);
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int grid_dim = np.GetNumTotal() * param_.degree_ /
                       (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_list(dst);
    InputPtrList<word, j> a_list(a);
    InputPtrList<word, j> b_list(b);
    a_list.extra_ = a.at(0).QSize() - q_size;
    b_list.extra_ = b.at(0).QSize() - q_size;
    InputPtrList<word, 1> iu(src_i_unit);
    iu.extra_ = src_i_unit.QSize() - q_size;
    if (subtract)
      kernel::PairPackKernel<word, j, true><<<grid_dim, kernel_block_dim_, 0, stream>>>(
          dst_list, primes, inv_primes, num_q, a_list, b_list, iu);
    else
      kernel::PairPackKernel<word, j, false><<<grid_dim, kernel_block_dim_, 0, stream>>>(
          dst_list, primes, inv_primes, num_q, a_list, b_list, iu);
  });
}

template <typename word>
void ElementWiseHandler<word>::PairPackSubBatch(
    std::vector<std::vector<DvView<word>>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &left,
    const std::vector<std::vector<DvConstView<word>>> &right,
    const DvConstView<word> &src_i_unit) const {
  AssertTrue(dst.size() == left.size() && dst.size() == right.size(),
             "PairPackSubBatch: size mismatch");
  if (dst.empty()) return;
  const int polys = dst.front().size();
  AssertTrue(polys > 0 && polys <= max_num_poly_, "Invalid polynomial count");
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  InputPtrList<word, 1> unit(src_i_unit);
  unit.extra_ = src_i_unit.QSize() - q_size;
  constexpr_for<1, max_num_poly_ + 1>([&](auto count) {
    if (polys != count) return;
    kernel::PairPackSubParams<word, count> params;
    for (size_t base = 0; base < dst.size(); base += params.capacity) {
      const int chunk = std::min<size_t>(params.capacity, dst.size() - base);
      for (int item = 0; item < chunk; ++item) {
        const size_t index = base + item;
        AssertNPMatch(dst[index], np);
        params.dst[item] = OutputPtrList<word, count>(dst[index]);
        params.left[item] = InputPtrList<word, count>(left[index]);
        params.right[item] = InputPtrList<word, count>(right[index]);
        params.left[item].extra_ = left[index][0].QSize() - q_size;
        params.right[item].extra_ = right[index][0].QSize() - q_size;
      }
      kernel::PairPackSubBatchKernel<word, count>
          <<<dim3(blocks, 1, chunk), kernel_block_dim_, 0, ActiveStream()>>>(
              params, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np),
              num_q, unit);
    }
  });
}

template <typename word>
void ElementWiseHandler<word>::UnpackRI(
    std::vector<DvView<word>> &dst_re, std::vector<DvView<word>> &dst_im,
    const NPInfo &np, const std::vector<DvConstView<word>> &z,
    const std::vector<DvConstView<word>> &cj,
    const DvConstView<word> &src_i_unit) const {
  const int num_poly = static_cast<int>(dst_re.size());
  AssertTrue(num_poly == static_cast<int>(dst_im.size()) &&
                 num_poly == static_cast<int>(z.size()) &&
                 num_poly == static_cast<int>(cj.size()),
             "UnpackRI: Incompatible dst/src size");
  AssertTrue(num_poly > 0 && num_poly <= max_num_poly_,
             "UnpackRI: Invalid number of polynomials");
  AssertNPMatch(dst_re, np);
  AssertNPMatch(dst_im, np);

  const word *primes = param_.GetPrimesPtr(np);
  const auto *inv_primes = param_.GetInvPrimesPtr(np);
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int grid_dim = np.GetNumTotal() * param_.degree_ /
                       (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> re_list(dst_re);
    OutputPtrList<word, j> im_list(dst_im);
    InputPtrList<word, j> z_list(z);
    InputPtrList<word, j> cj_list(cj);
    z_list.extra_ = z.at(0).QSize() - q_size;
    cj_list.extra_ = cj.at(0).QSize() - q_size;
    InputPtrList<word, 1> iu(src_i_unit);
    iu.extra_ = src_i_unit.QSize() - q_size;
    kernel::UnpackRIKernel<word, j>
        <<<grid_dim, kernel_block_dim_, 0, stream>>>(
            re_list, im_list, primes, inv_primes, num_q, z_list, cj_list, iu);
  });
}

template <typename word>
void ElementWiseHandler<word>::UnpackRIBatch(
    std::vector<std::vector<DvView<word>>> &dst_re,
    std::vector<std::vector<DvView<word>>> &dst_im, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &zs,
    const std::vector<std::vector<DvConstView<word>>> &cjs,
    const DvConstView<word> &src_i_unit) const {
  const size_t total = dst_re.size();
  AssertTrue(total == dst_im.size() && total == zs.size() && total == cjs.size(),
             "UnpackRIBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::batch_elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  InputPtrList<word, 1> iu(src_i_unit);
  iu.extra_ = src_i_unit.QSize() - q_size;

  for (size_t base = 0; base < total; base += 16) {
    const int count = static_cast<int>(std::min<size_t>(16, total - base));
    kernel::UnpackRIBatchParams<word> params{};
    for (int b = 0; b < count; ++b) {
      const size_t idx = base + b;
      AssertNPMatch(dst_re[idx], np);
      AssertNPMatch(dst_im[idx], np);
      params.dst_re[b] = OutputPtrList<word, 2>(dst_re[idx]);
      params.dst_im[b] = OutputPtrList<word, 2>(dst_im[idx]);
      params.z[b] = InputPtrList<word, 2>(zs[idx]);
      params.cj[b] = InputPtrList<word, 2>(cjs[idx]);
      params.z[b].extra_ = zs[idx][0].QSize() - q_size;
      params.cj[b].extra_ = cjs[idx][0].QSize() - q_size;
    }
    kernel::UnpackRIBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np), num_q,
            iu);
  }
}

template <typename word>
void ElementWiseHandler<word>::TensorConstAddZ(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &x,
    const std::vector<DvConstView<word>> &y,
    const std::vector<DvConstView<word>> *z, const DvConstView<word> *a,
    const DvConstView<word> *b, cudaStream_t stream) const {
  AssertTrue(np.num_aux_ == 0,
             "TensorConstAddZ: auxiliary-prime limbs are unsupported");
  AssertTrue(dst.size() == 3 && x.size() == 2 && y.size() == 2,
             "TensorConstAddZ: invalid component count");
  AssertNPMatch(dst, np);
  const int words = np.GetNumQ() * param_.degree_;
  for (const auto &in : x) AssertTrue(in.QSize() >= words, "TensorConstAddZ: short x");
  for (const auto &in : y) AssertTrue(in.QSize() >= words, "TensorConstAddZ: short y");
  if (z != nullptr) {
    AssertTrue(z->size() == 2, "TensorConstAddZ: invalid z size");
    for (const auto &in : *z) AssertTrue(in.QSize() >= words, "TensorConstAddZ: short z");
  }
  if (a != nullptr) AssertTrue(a->QSize() == np.GetNumQ(), "TensorConstAddZ: a mismatch");
  if (b != nullptr) AssertTrue(b->QSize() == np.GetNumQ(), "TensorConstAddZ: b mismatch");

  const int grid_dim =
      words / (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t target_stream = ResolveStream(stream);
  OutputPtrList<word, 3> dst_list(dst);
  InputPtrList<word, 2> x_list(x);
  InputPtrList<word, 2> y_list(y);
  InputPtrList<word, 2> z_list =
      (z != nullptr) ? InputPtrList<word, 2>(*z) : InputPtrList<word, 2>(x);
  const word *a_ptr = a ? a->data() : nullptr;
  const word *b_ptr = b ? b->data() : nullptr;
  const word *primes = param_.GetPrimesPtr(np);
  const auto *inv_primes = param_.GetInvPrimesPtr(np);

  auto launch = [&](auto ha, auto hb, auto hz) {
    kernel::TensorAffineKernel<word, decltype(ha)::value, decltype(hb)::value,
                               decltype(hz)::value>
        <<<grid_dim, kernel_block_dim_, 0, target_stream>>>(
            dst_list, primes, inv_primes, x_list, y_list, z_list, a_ptr, b_ptr);
  };
  const bool has_a = (a != nullptr);
  const bool has_b = (b != nullptr);
  const bool has_z = (z != nullptr && has_b);
  if (has_a) {
    if (has_b) {
      if (has_z) launch(std::true_type{}, std::true_type{}, std::true_type{});
      else launch(std::true_type{}, std::true_type{}, std::false_type{});
    } else {
      launch(std::true_type{}, std::false_type{}, std::false_type{});
    }
  } else {
    if (has_b) {
      if (has_z) launch(std::false_type{}, std::true_type{}, std::true_type{});
      else launch(std::false_type{}, std::true_type{}, std::false_type{});
    } else {
      launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
  }
}

template <typename word>
void ElementWiseHandler<word>::TensorAffineBatch(
    std::vector<std::vector<DvView<word>>> &dst, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &x,
    const std::vector<std::vector<DvConstView<word>>> &y,
    const std::vector<std::vector<DvConstView<word>>> *z,
    const DvConstView<word> *a, const DvConstView<word> *b,
    cudaStream_t stream) const {
  const size_t total = dst.size();
  AssertTrue(total == x.size() && total == y.size(),
             "TensorAffineBatch: size mismatch");
  if (total == 0) return;
  AssertTrue(np.num_aux_ == 0, "TensorAffineBatch: aux unsupported");
  if (z != nullptr) AssertTrue(z->size() == total, "TensorAffineBatch: z size mismatch");
  const int words = np.GetNumQ() * param_.degree_;
  const int blocks = words / (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t target_stream = ResolveStream(stream);
  const word *a_ptr = a ? a->data() : nullptr;
  const word *b_ptr = b ? b->data() : nullptr;
  const word *primes = param_.GetPrimesPtr(np);
  const auto *inv_primes = param_.GetInvPrimesPtr(np);
  const bool has_a = (a != nullptr);
  const bool has_b = (b != nullptr);
  const bool has_z = (z != nullptr && has_b);

  for (size_t base = 0; base < total; base += 16) {
    const int count = static_cast<int>(std::min<size_t>(16, total - base));
    kernel::TensorAffineBatchParams<word> params{};
    for (int lane = 0; lane < count; ++lane) {
      const size_t idx = base + lane;
      AssertNPMatch(dst[idx], np);
      params.dst[lane] = OutputPtrList<word, 3>(dst[idx]);
      params.x[lane] = InputPtrList<word, 2>(x[idx]);
      params.y[lane] = InputPtrList<word, 2>(y[idx]);
      params.z[lane] = has_z ? InputPtrList<word, 2>((*z)[idx])
                             : InputPtrList<word, 2>(x[idx]);
    }
    auto launch = [&](auto ha, auto hb, auto hz) {
      kernel::TensorAffineBatchKernel<word, decltype(ha)::value,
                                      decltype(hb)::value, decltype(hz)::value>
          <<<dim3(blocks, 1, count), kernel_block_dim_, 0, target_stream>>>(
              params, primes, inv_primes, a_ptr, b_ptr);
    };
    if (has_a) {
      if (has_b) {
        if (has_z) launch(std::true_type{}, std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::true_type{}, std::false_type{});
      } else {
        launch(std::true_type{}, std::false_type{}, std::false_type{});
      }
    } else {
      if (has_b) {
        if (has_z) launch(std::false_type{}, std::true_type{}, std::true_type{});
        else launch(std::false_type{}, std::true_type{}, std::false_type{});
      } else {
        launch(std::false_type{}, std::false_type{}, std::false_type{});
      }
    }
  }
}

template <typename word>
void ElementWiseHandler<word>::CAccumBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<std::vector<DvConstView<word>>>> &ct_srcs,
    const std::vector<DvConstView<word>> &const_srcs, bool inplace,
    const DvConstView<word> *add_const) const {
  const size_t total = dsts.size();
  AssertTrue(total == ct_srcs.size(), "CAccumBatch: batch size mismatch");
  if (total == 0) return;
  const int num_terms = static_cast<int>(const_srcs.size());
  if (num_terms == 0 && add_const == nullptr) return;
  if (np.num_aux_ != 0 || num_terms > 8) {
    for (size_t i = 0; i < total; ++i) {
      auto srcs = ct_srcs[i];
      if (inplace) {
        std::vector<DvConstView<word>> dcv;
        for (const auto &v : dsts[i]) dcv.emplace_back(v);
        srcs.push_back(std::move(dcv));
      }
      CAccum(dsts[i], np, srcs, const_srcs, add_const);
    }
    return;
  }
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  for (size_t base = 0; base < total; base += 8) {
    const int count = static_cast<int>(std::min<size_t>(8, total - base));
    kernel::CAccumBatchParams<word> params{};
    params.num_terms = num_terms;
    params.inplace = inplace;
    params.c0_ptr = add_const ? add_const->data() : nullptr;
    for (int t = 0; t < num_terms; ++t) {
      params.const_ptr[t] = const_srcs[t].data();
    }
    for (int lane = 0; lane < count; ++lane) {
      const size_t idx = base + lane;
      AssertNPMatch(dsts[idx], np);
      AssertTrue(dsts[idx].size() == 2, "CAccumBatch: requires 2 polys");
      params.dst[lane] = OutputPtrList<word, 2>(dsts[idx]);
      for (int t = 0; t < num_terms; ++t) {
        params.src[lane][t] = InputPtrList<word, 2>(ct_srcs[idx][t]);
      }
    }
    kernel::CAccumBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np));
  }
}

template <typename word>
void ElementWiseHandler<word>::MultConstBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &srcs,
    const DvConstView<word> &const_src) const {
  const size_t total = dsts.size();
  AssertTrue(total == srcs.size(), "MultConstBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  InputPtrList<word, 1> c_list(const_src);
  c_list.extra_ = const_src.QSize() - num_q;

  for (size_t base = 0; base < total; base += 16) {
    const int count = static_cast<int>(std::min<size_t>(16, total - base));
    kernel::UnaryBatch2Params<word> params{};
    for (int b = 0; b < count; ++b) {
      const size_t idx = base + b;
      AssertNPMatch(dsts[idx], np);
      AssertTrue(dsts[idx].size() == 2 && srcs[idx].size() == 2,
                 "MultConstBatch: requires 2 polys");
      params.dst[b] = OutputPtrList<word, 2>(dsts[idx]);
      params.src[b] = InputPtrList<word, 2>(srcs[idx]);
      params.src[b].extra_ = srcs[idx][0].QSize() - q_size;
    }
    kernel::MultConstBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np), num_q,
            c_list);
  }
}

template <typename word>
void ElementWiseHandler<word>::AddBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &lhs,
    const std::vector<std::vector<DvConstView<word>>> &rhs) const {
  const size_t total = dsts.size();
  AssertTrue(total == lhs.size() && total == rhs.size(),
             "AddBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  for (size_t base = 0; base < total; base += 16) {
    const int count = static_cast<int>(std::min<size_t>(16, total - base));
    kernel::BinaryBatch2Params<word> params{};
    for (int b = 0; b < count; ++b) {
      const size_t idx = base + b;
      AssertNPMatch(dsts[idx], np);
      AssertTrue(dsts[idx].size() == 2 && lhs[idx].size() == 2 &&
                     rhs[idx].size() == 2,
                 "AddBatch: requires 2 polys");
      params.dst[b] = OutputPtrList<word, 2>(dsts[idx]);
      params.lhs[b] = InputPtrList<word, 2>(lhs[idx]);
      params.rhs[b] = InputPtrList<word, 2>(rhs[idx]);
      params.lhs[b].extra_ = lhs[idx][0].QSize() - q_size;
      params.rhs[b].extra_ = rhs[idx][0].QSize() - q_size;
    }
    kernel::AddBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), num_q);
  }
}

template <typename word>
void ElementWiseHandler<word>::AddConstBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &srcs,
    const DvConstView<word> &const_src) const {
  const size_t total = dsts.size();
  AssertTrue(total == srcs.size(), "AddConstBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  InputPtrList<word, 1> c_list(const_src);
  c_list.extra_ = const_src.QSize() - num_q;

  for (size_t base = 0; base < total; base += 16) {
    const int count = static_cast<int>(std::min<size_t>(16, total - base));
    kernel::UnaryBatch2Params<word> params{};
    for (int b = 0; b < count; ++b) {
      const size_t idx = base + b;
      AssertNPMatch(dsts[idx], np);
      AssertTrue(dsts[idx].size() == 2 && srcs[idx].size() == 2,
                 "AddConstBatch: requires 2 polys");
      params.dst[b] = OutputPtrList<word, 2>(dsts[idx]);
      params.src[b] = InputPtrList<word, 2>(srcs[idx]);
      params.src[b].extra_ = srcs[idx][0].QSize() - q_size;
    }
    kernel::AddConstBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), num_q, c_list);
  }
}

template <typename word>
void ElementWiseHandler<word>::MultInlineConst(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src,
    const InlineConst<word> &c) const {
  const int num_poly = static_cast<int>(dst.size());
  AssertTrue(num_poly == static_cast<int>(src.size()) && num_poly > 0 &&
                 num_poly <= max_num_poly_,
             "MultInlineConst: invalid num_poly");
  AssertTrue(c.num_total == np.GetNumTotal(), "MultInlineConst: limb mismatch");
  AssertNPMatch(dst, np);
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int grid_dim = np.GetNumTotal() * param_.degree_ /
                       (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_list(dst);
    InputPtrList<word, j> src_list(src);
    src_list.extra_ = src.at(0).QSize() - q_size;
    kernel::MultInlineConstKernel<word, j>
        <<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_list, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np),
            num_q, src_list, c);
  });
}

template <typename word>
void ElementWiseHandler<word>::MultInlineConstBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &srcs,
    const std::vector<InlineConst<word>> &cs,
    const std::vector<int> &const_indices) const {
  const size_t total = dsts.size();
  AssertTrue(total == srcs.size() && total == const_indices.size(),
             "MultInlineConstBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  // Pack up to 16 lanes with up to 4 distinct inline constants per launch.
  size_t pos = 0;
  while (pos < total) {
    kernel::MultiInlineConstBatchParams<word> params{};
    int unique_map[4] = {-1, -1, -1, -1};
    int num_unique = 0;
    int count = 0;
    while (pos < total && count < 16) {
      const int cid = const_indices[pos];
      AssertTrue(cid >= 0 && cid < static_cast<int>(cs.size()),
                 "MultInlineConstBatch: const index out of range");
      int slot = -1;
      for (int u = 0; u < num_unique; ++u) {
        if (unique_map[u] == cid) { slot = u; break; }
      }
      if (slot < 0) {
        if (num_unique == 4) break;
        slot = num_unique++;
        unique_map[slot] = cid;
        params.cs[slot] = cs[cid];
      }
      AssertNPMatch(dsts[pos], np);
      params.dst[count] = OutputPtrList<word, 2>(dsts[pos]);
      params.src[count] = InputPtrList<word, 2>(srcs[pos]);
      params.src[count].extra_ = srcs[pos][0].QSize() - q_size;
      params.c_idx[count] = static_cast<uint8_t>(slot);
      ++count;
      ++pos;
    }
    kernel::MultInlineConstBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np), num_q);
  }
}

template <typename word>
void ElementWiseHandler<word>::AddInlineConst(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &src, const InlineConst<word> &c,
    bool copy_tail) const {
  const int num_poly = static_cast<int>(dst.size());
  AssertTrue(num_poly == static_cast<int>(src.size()) && num_poly > 0 &&
                 num_poly <= max_num_poly_,
             "AddInlineConst: invalid num_poly");
  AssertTrue(c.num_total == np.GetNumTotal(), "AddInlineConst: limb mismatch");
  AssertNPMatch(dst, np);
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int grid_dim = np.GetNumTotal() * param_.degree_ /
                       (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_list(dst);
    InputPtrList<word, j> src_list(src);
    src_list.extra_ = src.at(0).QSize() - q_size;
    if (copy_tail) {
      kernel::AddInlineConstKernel<word, j, true>
          <<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_list, param_.GetPrimesPtr(np), num_q, src_list, c);
    } else {
      kernel::AddInlineConstKernel<word, j, false>
          <<<grid_dim, kernel_block_dim_, 0, stream>>>(
              dst_list, param_.GetPrimesPtr(np), num_q, src_list, c);
    }
  });
}

template <typename word>
void ElementWiseHandler<word>::AddInlineConstBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &srcs,
    const std::vector<InlineConst<word>> &cs,
    const std::vector<int> &const_indices) const {
  const size_t total = dsts.size();
  AssertTrue(total == srcs.size() && total == const_indices.size(),
             "AddInlineConstBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  size_t pos = 0;
  while (pos < total) {
    kernel::MultiInlineConstBatchParams<word> params{};
    int unique_map[4] = {-1, -1, -1, -1};
    int num_unique = 0;
    int count = 0;
    while (pos < total && count < 16) {
      const int cid = const_indices[pos];
      AssertTrue(cid >= 0 && cid < static_cast<int>(cs.size()),
                 "AddInlineConstBatch: const index out of range");
      int slot = -1;
      for (int u = 0; u < num_unique; ++u) {
        if (unique_map[u] == cid) { slot = u; break; }
      }
      if (slot < 0) {
        if (num_unique == 4) break;
        slot = num_unique++;
        unique_map[slot] = cid;
        params.cs[slot] = cs[cid];
      }
      AssertNPMatch(dsts[pos], np);
      params.dst[count] = OutputPtrList<word, 2>(dsts[pos]);
      params.src[count] = InputPtrList<word, 2>(srcs[pos]);
      params.src[count].extra_ = srcs[pos][0].QSize() - q_size;
      params.c_idx[count] = static_cast<uint8_t>(slot);
      ++count;
      ++pos;
    }
    kernel::AddInlineConstBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), num_q);
  }
}

template <typename word>
void ElementWiseHandler<word>::AffineInlineConstBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &srcs,
    const InlineConst<word> &a, const InlineConst<word> &b) const {
  const size_t total = dsts.size();
  AssertTrue(total == srcs.size(), "AffineInlineConstBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  for (size_t base = 0; base < total; base += 16) {
    const int count = static_cast<int>(std::min<size_t>(16, total - base));
    kernel::UnaryBatch2Params<word> params{};
    for (int lane = 0; lane < count; ++lane) {
      const size_t idx = base + lane;
      AssertNPMatch(dsts[idx], np);
      params.dst[lane] = OutputPtrList<word, 2>(dsts[idx]);
      params.src[lane] = InputPtrList<word, 2>(srcs[idx]);
      params.src[lane].extra_ = srcs[idx][0].QSize() - q_size;
    }
    kernel::AffineInlineConstBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np), num_q,
            a, b);
  }
}

template <typename word>
void ElementWiseHandler<word>::DoubleSubOneInlineBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<std::vector<DvConstView<word>>> &srcs,
    const InlineConst<word> &neg_one) const {
  const size_t total = dsts.size();
  AssertTrue(total == srcs.size(), "DoubleSubOneInlineBatch: size mismatch");
  if (total == 0) return;
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int blocks = np.GetNumTotal() * param_.degree_ /
                     (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();

  for (size_t base = 0; base < total; base += 16) {
    const int count = static_cast<int>(std::min<size_t>(16, total - base));
    kernel::UnaryBatch2Params<word> params{};
    for (int lane = 0; lane < count; ++lane) {
      const size_t idx = base + lane;
      AssertNPMatch(dsts[idx], np);
      params.dst[lane] = OutputPtrList<word, 2>(dsts[idx]);
      params.src[lane] = InputPtrList<word, 2>(srcs[idx]);
      params.src[lane].extra_ = srcs[idx][0].QSize() - q_size;
    }
    kernel::DoubleSubOneInlineBatchKernel<word>
        <<<dim3(blocks, 1, count), kernel_block_dim_, 0, stream>>>(
            params, param_.GetPrimesPtr(np), num_q, neg_one);
  }
}

template <typename word>
void ElementWiseHandler<word>::SubMultInlineConst(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &a,
    const std::vector<DvConstView<word>> &b,
    const InlineConst<word> &c) const {
  const int num_poly = static_cast<int>(dst.size());
  AssertTrue(num_poly == static_cast<int>(a.size()) &&
                 num_poly == static_cast<int>(b.size()) && num_poly > 0 &&
                 num_poly <= max_num_poly_,
             "SubMultInlineConst: invalid num_poly");
  AssertNPMatch(dst, np);
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int grid_dim = np.GetNumTotal() * param_.degree_ /
                       (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  constexpr_for<1, max_num_poly_ + 1>([&](auto j) {
    if (num_poly != j) return;
    OutputPtrList<word, j> dst_list(dst);
    InputPtrList<word, j> a_list(a);
    InputPtrList<word, j> b_list(b);
    a_list.extra_ = a.at(0).QSize() - q_size;
    b_list.extra_ = b.at(0).QSize() - q_size;
    kernel::SubMultInlineConstKernel<word, j>
        <<<grid_dim, kernel_block_dim_, 0, stream>>>(
            dst_list, param_.GetPrimesPtr(np), param_.GetInvPrimesPtr(np),
            num_q, a_list, b_list, c);
  });
}

template <typename word>
void ElementWiseHandler<word>::PseudoModUpZeroExtend(
    std::vector<DvView<word>> &dst, const NPInfo &modup_np,
    const std::vector<DvConstView<word>> &src,
    const DvConstView<word> &p_prod) const {
  const int num_poly = static_cast<int>(dst.size());
  AssertTrue(num_poly == static_cast<int>(src.size()) &&
                 (num_poly == 1 || num_poly == 2),
             "PseudoModUpZeroExtend: expects 1 or 2 polys");
  AssertNPMatch(dst, modup_np);
  const int num_q = modup_np.GetNumQ();
  AssertTrue(p_prod.TotalSize() == num_q, "PseudoModUpZeroExtend: p_prod mismatch");
  const int grid_dim = modup_np.GetNumTotal() * param_.degree_ /
                       (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  const word *primes = param_.GetPrimesPtr(modup_np);
  const auto *inv_primes = param_.GetInvPrimesPtr(modup_np);
  if (num_poly == 1) {
    kernel::PseudoModUpZeroExtendKernel<word, 1>
        <<<grid_dim, kernel_block_dim_, 0, stream>>>(
            OutputPtrList<word, 1>(dst), primes, inv_primes, num_q,
            InputPtrList<word, 1>(src), p_prod.data());
  } else {
    kernel::PseudoModUpZeroExtendKernel<word, 2>
        <<<grid_dim, kernel_block_dim_, 0, stream>>>(
            OutputPtrList<word, 2>(dst), primes, inv_primes, num_q,
            InputPtrList<word, 2>(src), p_prod.data());
  }
}

template <typename word>
void ElementWiseHandler<word>::ModUpToMaxPair(
    DvView<word> &dst_bx, DvView<word> &dst_ax,
    const DvConstView<word> &src_bx, const DvConstView<word> &src_ax) const {
  const int bx_aux = dst_bx.AuxSize() / param_.degree_;
  const int ax_aux = dst_ax.AuxSize() / param_.degree_;
  const NPInfo bx_np = param_.LevelToNP(param_.max_level_, bx_aux);
  const NPInfo ax_np = param_.LevelToNP(param_.max_level_, ax_aux);
  const NPInfo max_np = (ax_aux >= bx_aux) ? ax_np : bx_np;
  const NPInfo min_np = param_.LevelToNP(-1);
  const std::vector<word> base_primes = param_.GetPrimeVector(min_np);
  auto bx_v = std::vector<DvView<word>>{dst_bx};
  auto ax_v = std::vector<DvView<word>>{dst_ax};
  AssertNPMatch(bx_v, bx_np);
  AssertNPMatch(ax_v, ax_np);

  const word *primes = param_.GetPrimesPtr(max_np);
  const int grid_x = max_np.GetNumTotal() * param_.degree_ / kernel_block_dim_;
  const cudaStream_t stream = ActiveStream();
  if (base_primes.size() == 2) {
    kernel::ModUpToMaxPair2<word>
        <<<dim3(grid_x, 1, 2), kernel_block_dim_, 0, stream>>>(
            dst_bx.data(), dst_ax.data(), primes, bx_np.GetNumTotal(),
            ax_np.GetNumTotal(), base_primes.at(0), base_primes.at(1),
            src_bx.data(), src_ax.data());
  } else if (base_primes.size() == 1) {
    kernel::ModUpToMaxPair1<word>
        <<<dim3(grid_x, 1, 2), kernel_block_dim_, 0, stream>>>(
            dst_bx.data(), dst_ax.data(), primes, bx_np.GetNumTotal(),
            ax_np.GetNumTotal(), base_primes.at(0), src_bx.data(),
            src_ax.data());
  } else {
    Fail("ModUpToMaxPair: Invalid base primes size");
  }
}

template <typename word>
void ElementWiseHandler<word>::PMultAddPProd(
    std::vector<DvView<word>> &dst, const NPInfo &np,
    const std::vector<DvConstView<word>> &key_src,
    const DvConstView<word> &pt_src, const DvConstView<word> &orig_bx,
    const DvConstView<word> &p_prod) const {
  AssertTrue(dst.size() == 2 && key_src.size() == 2,
             "PMultAddPProd: requires 2 polys");
  AssertNPMatch(dst, np);
  const int num_q = np.GetNumQ();
  const int q_size = num_q * param_.degree_;
  const int grid_dim = np.GetNumTotal() * param_.degree_ /
                       (kernel_block_dim_ * kernel::elem_width<word>);
  const cudaStream_t stream = ActiveStream();
  InputPtrList<word, 2> key_list(key_src);
  key_list.extra_ = key_src.at(0).QSize() - q_size;
  const int pt_extra = pt_src.QSize() - q_size;
  kernel::PMultAddPProdKernel<word>
      <<<grid_dim, kernel_block_dim_, 0, stream>>>(
          OutputPtrList<word, 2>(dst), param_.GetPrimesPtr(np),
          param_.GetInvPrimesPtr(np), num_q, key_list, pt_src.data(), pt_extra,
          orig_bx.data(), p_prod.data());
}

template <typename word>
void ElementWiseHandler<word>::PMultAddPProdBatch(
    std::vector<std::vector<DvView<word>>> &dsts, const NPInfo &np,
    const std::vector<DvConstView<word>> &key_src,
    const std::vector<DvConstView<word>> &pt_srcs,
    const std::vector<DvConstView<word>> &orig_bxs,
    const DvConstView<word> &p_prod) const {
  const int B = static_cast<int>(dsts.size());
  if (B == 0) return;
  if (B == 1) {
    PMultAddPProd(dsts[0], np, key_src, pt_srcs[0], orig_bxs[0], p_prod);
    return;
  }
  AssertTrue(static_cast<int>(pt_srcs.size()) == B &&
                 static_cast<int>(orig_bxs.size()) == B && key_src.size() == 2,
             "PMultAddPProdBatch: size mismatch");
  const int num_q_primes = np.GetNumQ();
  const int q_size = num_q_primes * param_.degree_;
  const int key_extra = key_src[0].QSize() - q_size;
  const word *primes = param_.GetPrimesPtr(np);
  const auto *inv_primes = param_.GetInvPrimesPtr(np);
  const int grid_dim =
      np.GetNumTotal() * param_.degree_ /
      (kernel_block_dim_ * kernel::elem_width<word>);
  auto launch = [&](int base, auto batch_tag) {
    constexpr int kBatch = decltype(batch_tag)::value;
    kernel::PMultAddPProdBatchParams<word, kBatch> params{};
    for (int b = 0; b < kBatch; ++b) {
      params.dst_b[b] = dsts[base + b][0].data();
      params.dst_a[b] = dsts[base + b][1].data();
      params.pt_src[b] = pt_srcs[base + b].data();
      params.orig_bx[b] = orig_bxs[base + b].data();
      params.pt_extra[b] = pt_srcs[base + b].QSize() - q_size;
    }
    kernel::PMultAddPProdBatchKernel<word, kBatch>
        <<<grid_dim, kernel_block_dim_, 0, ActiveStream()>>>(
            params, primes, inv_primes, num_q_primes, key_src[0].data(),
            key_src[1].data(), key_extra, p_prod.data());
  };
  int base = 0;
  for (; base + 8 <= B; base += 8)
    launch(base, std::integral_constant<int, 8>{});
  for (; base + 4 <= B; base += 4)
    launch(base, std::integral_constant<int, 4>{});
  for (; base + 2 <= B; base += 2)
    launch(base, std::integral_constant<int, 2>{});
  if (base < B) launch(base, std::integral_constant<int, 1>{});
}

// explicit instantiation
template class ElementWiseHandler<uint32_t>;
template class ElementWiseHandler<uint64_t>;

}  // namespace cheddar
