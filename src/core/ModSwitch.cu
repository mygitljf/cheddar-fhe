#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "common/Assert.h"
#include "common/Basic.cuh"
#include "common/CommonUtils.h"
#include "common/ConstantMemory.cuh"
#include "common/DoubleWord.h"
#include "common/PrimeUtils.h"
#include "common/StreamContext.h"
#include "core/Execution.h"
#include "core/ModSwitch.h"

// kernel constants
#define kUnrollNumber 4
#define kLimbBatching 3
#define kNumThreadsPerBlock 256

#define kNumThreadsX 64
#define kNumThreadsY 4

#define kMaxNumAccum 4
namespace cheddar {
namespace {
bool ModDownBatchEnabled() {
  const char *value = std::getenv("CHEDDAR_MODDOWN_BATCH");
  return value == nullptr || std::strcmp(value, "0") != 0;
}
bool ModUpDigitBatchEnabled() {
  const char *value = std::getenv("CHEDDAR_MODUP_DIGIT_BATCH");
  return value == nullptr || std::strcmp(value, "0") != 0;
}
bool BConvSkipEnabled() {
  const char *value = std::getenv("CHEDDAR_BCONV_SKIP");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}
bool ParallelModDownPairEnabled() {
  const char *value = std::getenv("CHEDDAR_PARALLEL_MODDOWN_PAIR");
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

// Bound-verified BConv reduction tier for 32-bit RNS chains:
// Each centered source residue satisfies |x[j]| <= floor(src_primes[j] / 2) and
// each double-Montgomery weight satisfies |table[i][j]| <= floor(dst_primes[i] / 2).
// Tier 2: B[i] < 1.0 * q_i * 2^32 (and <= INT64_MAX) -> skip intermediate clamp
//         and use direct ReduceMontgomeryS64Wide.
// Tier 1: B[i] < 1.5 * q_i * 2^32 (and <= INT64_MAX) -> skip intermediate clamp
//         and use ReduceMontgomeryS64Bound2Q.
// Tier 0: Requires periodic intermediate clamping.
int CanSkipBConvReductionTier(const std::vector<uint32_t> &src_primes,
                              const std::vector<uint32_t> &dst_primes,
                              const int32_t *table) {
  bool tier2_ok = true;
  bool tier1_ok = true;
  for (size_t i = 0; i < dst_primes.size(); ++i) {
    const uint64_t period = static_cast<uint64_t>(dst_primes[i]) << 32;
    const uint64_t limit2 = std::min(
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
        period - 1);
    const uint64_t limit1 = std::min(
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
        period + (period >> 1) - 1);
    uint64_t bound = 0;
    for (size_t j = 0; j < src_primes.size(); ++j) {
      const int64_t coeff = table[i * src_primes.size() + j];
      const uint64_t mag = static_cast<uint64_t>(coeff < 0 ? -coeff : coeff);
      const uint64_t term = mag * static_cast<uint64_t>(src_primes[j] >> 1);
      if (term > limit1 - bound) {
        return 0;
      }
      bound += term;
    }
    if (bound > limit2) tier2_ok = false;
    if (bound > limit1) tier1_ok = false;
  }
  if (tier2_ok) return 2;
  if (tier1_ok) return 1;
  return 0;
}
}
namespace kernel {

template <typename word>
struct MatrixBatchPtrs {
  word *dst[64];
  const make_signed_t<word> *src[64];
  int size = 0;
};

template <typename word>
struct CopyModUpArgs {
  word *dst[8];
  const word *src;
  int beta;
  int num_aux;
  int num_q_primes;
  int prime_offset;
  int degree;
};

template <typename word>
__global__ void CopyModUpQ(CopyModUpArgs<word> args) {
  const int dst_index = blockIdx.y;
  if (dst_index >= args.beta) return;

  word *dst_ptr = nullptr;
  switch (dst_index) {
    case 0: dst_ptr = args.dst[0]; break;
    case 1: dst_ptr = args.dst[1]; break;
    case 2: dst_ptr = args.dst[2]; break;
    case 3: dst_ptr = args.dst[3]; break;
    case 4: dst_ptr = args.dst[4]; break;
    case 5: dst_ptr = args.dst[5]; break;
    case 6: dst_ptr = args.dst[6]; break;
    case 7: dst_ptr = args.dst[7]; break;
    default: return;
  }

  const int absolute_start = dst_index * args.num_aux;
  const int absolute_end = min(absolute_start + args.num_aux,
                               args.prime_offset + args.num_q_primes);
  const int segment_start = max(absolute_start - args.prime_offset, 0);
  const int segment_end = absolute_end - args.prime_offset;
  if (segment_end <= segment_start) return;

  const size_t offset = static_cast<size_t>(segment_start) * args.degree;
  const size_t elements =
      static_cast<size_t>(segment_end - segment_start) * args.degree;
  if constexpr (std::is_same_v<word, uint32_t>) {
    const size_t vec_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t vec_count = elements >> 2;
    if (vec_idx < vec_count) {
      reinterpret_cast<uint4 *>(dst_ptr + offset)[vec_idx] =
          reinterpret_cast<const uint4 *>(args.src + offset)[vec_idx];
    }
  } else {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elements) dst_ptr[offset + idx] = args.src[offset + idx];
  }
}

// Fixed-arity pointer arguments keep the compact copy launch register-only.
template <typename word>
__global__ void CopyModUpQCompact8(word *d0, word *d1, word *d2, word *d3,
                                   word *d4, word *d5, word *d6, word *d7,
                                   const word *src, int beta, int num_aux,
                                   int num_q_primes, int prime_offset,
                                   int degree) {
  const int digit = blockIdx.y;
  if (digit >= beta) return;
  const int absolute_start = digit * num_aux;
  const int absolute_end = min(absolute_start + num_aux,
                               prime_offset + num_q_primes);
  const int segment_start = max(absolute_start - prime_offset, 0);
  const int segment_end = absolute_end - prime_offset;
  if (segment_end <= segment_start) return;
  word *dst = digit == 0 ? d0 : digit == 1 ? d1 : digit == 2 ? d2 :
              digit == 3 ? d3 : digit == 4 ? d4 : digit == 5 ? d5 :
              digit == 6 ? d6 : digit == 7 ? d7 : nullptr;
  if (dst == nullptr) return;
  constexpr int kVec = 16 / sizeof(word);
  const size_t elements = static_cast<size_t>(segment_end - segment_start) * degree;
  const size_t v = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v < elements / kVec) {
    const size_t base = static_cast<size_t>(segment_start) * degree / kVec + v;
    reinterpret_cast<int4 *>(dst)[base] = reinterpret_cast<const int4 *>(src)[base];
  }
}

template <typename word, int kSkipTier = 0>
__device__ __forceinline__ void ModSwitchMatrixMultImpl(
    word *dst, const word *primes, const make_signed_t<word> *inv_primes,
    const int src_len, const int dst_len, const int skip_start,
    const int skip_end, const make_signed_t<word> *src,
    const make_signed_t<word> *bconv_table) {
  // Load bconv_table into shared memory
  using signed_word = make_signed_t<word>;
  using signed_d_word = make_signed_double_word_t<word>;

  extern __shared__ char __smem[];
  int log_degree = cm_log_degree();

  // For mod_prime q, we prepare bconv_table in range
  // [- (q - 1) / 2, (q - 1) / 2] -- normalized
  // The src values are in range [0, 2^31), but we can normalize
  // them to (-2^30, 2^30) range
  // Therefore the multiplication result is in range
  // (- (q - 1) * 2^29, (q - 1) * 2^29)
  // We can do lazy reduction here.
  // After accumulating 8 results,
  // which will be in range (- (q - 1) * 2^32, (q - 1) * 2^32) < (-2^63, 2^63)
  // We then reduce this range to (-q * 2^31, q * 2^31) by
  // adding or subtracting q * 2^32
  // Then, we can again accumulate 4 results, and repeat the process

  signed_word *bconv_vector = reinterpret_cast<signed_word *>(__smem);
  int bconv_vector_size = src_len * (kLimbBatching * kNumThreadsY);

  signed_word *poly_frag = bconv_vector + bconv_vector_size;

  // Loading bconv table into shared memory
  int thread_idx_flattened = threadIdx.x + threadIdx.y * kNumThreadsX;
  int block_offset = blockIdx.y * bconv_vector_size;
  int bconv_table_size = src_len * dst_len;
  for (int i = thread_idx_flattened; i < bconv_vector_size;
       i += (kNumThreadsX * kNumThreadsY)) {
    int bconv_table_index = i + block_offset;
    if (bconv_table_index < bconv_table_size) {
      bconv_vector[i] = bconv_table[bconv_table_index];
    }
  }
  // __syncthreads();

  // Precomputation of offset for src & bconv_vector
  int degree_index =
      blockIdx.x * (kNumThreadsX * kUnrollNumber) + threadIdx.x * kUnrollNumber;
  src += degree_index;
  bconv_vector += src_len * threadIdx.y * kLimbBatching;
  poly_frag += threadIdx.x * kUnrollNumber;

  // Actual accumulation
  // Each thread is in charge of computing kLimbBatching x kUnrollNumber
  // submatrix of dst
  signed_d_word accum[kLimbBatching][kUnrollNumber] = {0};
  signed_word reg_poly[kUnrollNumber];
  int dst_y_position =
      blockIdx.y * (kLimbBatching * kNumThreadsY) + threadIdx.y * kLimbBatching;

  word reg_primes[kLimbBatching];
  signed_word reg_inv_primes[kLimbBatching];
  for (int i = 0; i < kLimbBatching; i++) {
    int prime_index = dst_y_position + i;
    if (prime_index >= dst_len) break;

    if (prime_index >= skip_start) {
      prime_index += (skip_end - skip_start);
    }
    reg_primes[i] = basic::StreamingLoadConst(primes + prime_index);
    reg_inv_primes[i] = basic::StreamingLoadConst(inv_primes + prime_index);
  }

  int num_accumulated = 0;
  for (int i = 0; i < src_len; i += kMaxNumAccum) {
    // 1. Load (kNumThreadsX * kUnrollNumber) x kMaxNumAccum chunk from memory
    // and store it in shared memory (poly_frag)
    if (i > 0)
      __syncthreads();  // works like a lock_acquire (we don't need to lock
                        // until reading __smem)
#pragma unroll
    for (int j = 0; j < (kMaxNumAccum / kNumThreadsY); j++) {
      int y_pos = j * kNumThreadsY + threadIdx.y;
      if (i + y_pos >= src_len) break;
      basic::VectorizedMove<signed_word, kUnrollNumber>(
          poly_frag + y_pos * (kNumThreadsX * kUnrollNumber),
          src + (y_pos << log_degree));
    }
    __syncthreads();  // works like a lock_release

    // 2. Perform actual matrix multiplication
    for (int j = 0; j < kMaxNumAccum; j++) {
      if (i + j >= src_len) break;

      basic::VectorizedMove<signed_word, kUnrollNumber>(
          reg_poly, poly_frag + j * (kUnrollNumber * kNumThreadsX));
      for (int k = 0; k < kLimbBatching; k++) {
        if (dst_y_position + k >= dst_len) break;  // out of bounds
        signed_word bconv_const = bconv_vector[src_len * k];
#pragma unroll
        for (int l = 0; l < kUnrollNumber; l++) {
          accum[k][l] += basic::detail::__mult_wide(reg_poly[l], bconv_const);
        }
      }
      // BConv vector offset: i * kMaxNumAccum + j
      bconv_vector += 1;
      num_accumulated += 1;
    }

    // 3. Normalize temporary result if necessary
    if constexpr (std::is_same_v<word, uint32_t> && kSkipTier == 0) {
      if (num_accumulated >= kMaxNumAccum) {
        for (int k = 0; k < kLimbBatching; k++) {
          if (dst_y_position + k >= dst_len) break;  // out of bound
          signed_d_word prime_th = reg_primes[k];
          prime_th <<= (sizeof(word) * 8);
          signed_d_word prime_th_half = prime_th >> 1;
#pragma unroll
          for (int l = 0; l < kUnrollNumber; l++) {
            if (accum[k][l] < 0) accum[k][l] += prime_th;
            if (accum[k][l] >= prime_th_half) accum[k][l] -= prime_th;
          }
        }
        num_accumulated -= kMaxNumAccum;
      }
    }

    // src offset: i * kMaxNumAccum * degree
    src += (kMaxNumAccum << log_degree);
  }

  for (int k = 0; k < kLimbBatching; k++) {
    int prime_index = dst_y_position + k;
    if (dst_y_position + k >= dst_len) break;  // out of bound
    if (prime_index >= skip_start) {
      prime_index += (skip_end - skip_start);
    }
    word prime = reg_primes[k];
    signed_word inv_prime = reg_inv_primes[k];
    word res_tmp[kUnrollNumber];
#pragma unroll
    for (int l = 0; l < kUnrollNumber; l++) {
      if constexpr (std::is_same_v<word, uint32_t> && kSkipTier == 1) {
        res_tmp[l] =
            basic::ReduceMontgomeryS64Bound2Q(accum[k][l], prime, inv_prime);
      } else if constexpr (std::is_same_v<word, uint32_t> && kSkipTier >= 2) {
        res_tmp[l] =
            basic::ReduceMontgomeryS64Wide(accum[k][l], prime, inv_prime);
      } else {
        res_tmp[l] = basic::ReduceMontgomery(accum[k][l], prime, inv_prime);
      }
    }
    basic::VectorizedMove<word, kUnrollNumber>(
        dst + (prime_index << log_degree) + degree_index, res_tmp);
  }
}

template <typename word, int kSkipTier = 0>
__global__ void ModSwitchMatrixMult(word *dst, const word *primes,
                                    const make_signed_t<word> *inv_primes,
                                    const int src_len, const int dst_len,
                                    const int skip_start, const int skip_end,
                                    const make_signed_t<word> *src,
                                    const make_signed_t<word> *bconv_table,
                                    MatrixBatchPtrs<word> batch = {}) {
  if (batch.size > 0) {
    dst = batch.dst[blockIdx.z];
    src = batch.src[blockIdx.z];
  }
  ModSwitchMatrixMultImpl<word, kSkipTier>(dst, primes, inv_primes, src_len,
                                           dst_len, skip_start, skip_end, src,
                                           bconv_table);
}

template <typename word, int kSkipTier = 0>
__global__ void ModSwitchMatrixMultModUpDigits(
    const word *primes, const make_signed_t<word> *inv_primes,
    ModUpDigitBatch<word> batch) {
  const int d = blockIdx.z;
  if (d >= batch.count) return;
  const int dst_len = batch.dst_len[d];
  if (blockIdx.y * kLimbBatching * kNumThreadsY >= dst_len) return;
  ModSwitchMatrixMultImpl<word, kSkipTier>(
      batch.dst[d], primes, inv_primes, batch.src_len[d], dst_len,
      batch.skip_start[d], batch.skip_end[d], batch.src[d], batch.bconv[d]);
}

template <typename word, int kSkipTier = 0>
__global__ void ModSwitchMatrixMultPair(
    word *dst0, word *dst1, const word *primes,
    const make_signed_t<word> *inv_primes, int src_len, int dst_len,
    int skip_start, int skip_end, const make_signed_t<word> *src0,
    const make_signed_t<word> *src1, const make_signed_t<word> *bconv_table) {
  word *dst = (blockIdx.z == 0) ? dst0 : dst1;
  const make_signed_t<word> *src = (blockIdx.z == 0) ? src0 : src1;
  ModSwitchMatrixMultImpl<word, kSkipTier>(dst, primes, inv_primes, src_len,
                                           dst_len, skip_start, skip_end, src,
                                           bconv_table);
}


}  // namespace kernel

template <typename word>
ModSwitchHandler<word>::ModSwitchHandler(
    const Parameter<word> &param, int level,
    const ElementWiseHandler<word> &elem_handler,
    const NTTHandler<word> &ntt_handler)
    : level_{level},
      num_aux_{level == -1 ? param.GetSSENumAux() : param.alpha_},
      beta_{level == -1 ? 1
                        : DivCeil(param.LevelToNP(level).num_main_ +
                                      param.GetMaxNumTer(),
                                  num_aux_)},
      param_{param},
      elem_handler_{elem_handler},
      ntt_handler_{ntt_handler} {
  static_assert(kMaxNumAccum % kNumThreadsY == 0,
                "kMaxNumAccum must be divisible by kNumThreadsY");
  static_assert(
      kNumThreadsPerBlock == kNumThreadsX * kNumThreadsY,
      "kNumThreadsPerBlock must be equal to kNumThreadsX * kNumThreadsY");

  if (!cm_populated_) {
    PopulateConstantMemory(param_);
    cm_populated_ = true;
  }

  NPInfo np = param_.LevelToNP(level_, num_aux_);
  int num_q_primes = np.GetNumQ();
  std::vector<word> level_primes = param_.GetPrimeVector(np);

  int padded_num_q_primes = np.num_main_ + param_.GetMaxNumTer();
  // Add pad to the front of the primes
  if (level_ == -1) padded_num_q_primes = num_q_primes;
  int num_pad = padded_num_q_primes - num_q_primes;

  // mod up constants
  mod_up1_.resize(num_q_primes);
  mod_up2_.resize(beta_);
  mod_up_skip_tier_.assign(beta_, 0);
  for (int i = 0; i < beta_; i++) {
    // absolute index
    int src_start = i * num_aux_;
    int src_end = Min((i + 1) * num_aux_, padded_num_q_primes);
    if (src_end <= num_pad) continue;

    // relative index
    src_start = Max(0, src_start - num_pad);
    src_end = src_end - num_pad;

    std::vector<word> src_primes(level_primes.begin() + src_start,
                                 level_primes.begin() + src_end);
    std::vector<word> dst_primes(level_primes.begin(),
                                 level_primes.begin() + src_start);
    dst_primes.insert(dst_primes.end(), level_primes.begin() + src_end,
                      level_primes.end());

    DeviceVector<word> mod_up1_tmp;
    mod_up_skip_tier_[i] = PopulateModSwitchConstants(
        mod_up1_tmp, mod_up2_[i], src_primes, dst_primes, 0, 0);
    cudaMemcpyAsync(mod_up1_.data() + src_start, mod_up1_tmp.data(),
                    mod_up1_tmp.size() * sizeof(word), cudaMemcpyDeviceToDevice,
                    cudaStreamLegacy);
  }

  std::vector<word> q_primes(level_primes.begin(),
                             level_primes.begin() + num_q_primes);
  std::vector<word> p_primes(level_primes.begin() + num_q_primes,
                             level_primes.end());

  // ModDown constants
  mod_down_skip_tier_ = PopulateModSwitchConstants(
      mod_down1_, mod_down2_, p_primes, q_primes, 0, 0);
  DeviceVector<word> dummy;
  PopulateModDownEpilogueConstants(inv_prime_prod_, dummy, p_primes, q_primes,
                                   0, 0);

  // Rescale not performed at level -1 or 0
  if (level_ == -1 || level_ == 0) return;

  // Rescale constants
  NPInfo next_np = param_.LevelToNP(level_ - 1, num_aux_);
  std::vector<word> next_level_primes = param_.GetPrimeVector(next_np);
  int next_num_q_primes = next_np.GetNumQ();
  int main_diff = np.num_main_ - next_np.num_main_;
  int ter_diff = np.num_ter_ - next_np.num_ter_;

  std::vector<word> rescale_dst_primes(
      next_level_primes.begin(), next_level_primes.begin() + next_num_q_primes);

  std::vector<word> rescale_src_primes;
  std::vector<word> mod_down_rescale_src_primes;
  if (ter_diff > 0) {  // number of ter decreases
    // May restore main primes
    AssertTrue(main_diff <= 0, "Invalid rescale amount");
    rescale_src_primes.insert(rescale_src_primes.end(), level_primes.begin(),
                              level_primes.begin() + ter_diff);
    mod_down_rescale_src_primes = rescale_src_primes;
    mod_down_rescale_src_primes.insert(mod_down_rescale_src_primes.end(),
                                       p_primes.begin(), p_primes.end());
    rescale_pad_start_ = 0;
    rescale_pad_end_ = num_q_primes - ter_diff;
    rescale_restore_start_ = next_num_q_primes + main_diff;
    rescale_restore_end_ = next_num_q_primes;
  } else if (main_diff > 0) {  // number of main decreases
    // May restore terminal primes
    AssertTrue(ter_diff <= 0, "Invalid rescale amount");
    rescale_src_primes.insert(rescale_src_primes.end(),
                              level_primes.begin() + num_q_primes - main_diff,
                              level_primes.begin() + num_q_primes);
    mod_down_rescale_src_primes = rescale_src_primes;
    mod_down_rescale_src_primes.insert(mod_down_rescale_src_primes.end(),
                                       p_primes.begin(), p_primes.end());
    rescale_pad_start_ = -ter_diff;
    rescale_pad_end_ = num_q_primes - main_diff - ter_diff;
    rescale_restore_start_ = 0;
    rescale_restore_end_ = -ter_diff;
  } else {
    Fail("Invalid rescale amount");
  }
  rescale_skip_tier_ = PopulateModSwitchConstants(
      rescale1_, rescale2_, rescale_src_primes, rescale_dst_primes,
      rescale_restore_start_, rescale_restore_end_);
  PopulateModDownEpilogueConstants(
      rescale_inv_prime_prod_, rescale_padding_, rescale_src_primes,
      rescale_dst_primes, rescale_restore_start_, rescale_restore_end_);
  mod_down_rescale_skip_tier_ = PopulateModSwitchConstants(
      mod_down_rescale1_, mod_down_rescale2_, mod_down_rescale_src_primes,
      rescale_dst_primes, rescale_restore_start_, rescale_restore_end_);
  PopulateModDownEpilogueConstants(
      mod_down_rescale_inv_prime_prod_, mod_down_rescale_padding_,
      mod_down_rescale_src_primes, rescale_dst_primes, rescale_restore_start_,
      rescale_restore_end_);

  if (!kFuseModDownEpilogue) {
    HostVector<word> host_entire_padding(num_q_primes + num_aux_, 1);
    for (int i = 0; i < num_q_primes + num_aux_; i++) {
      word mod_prime = level_primes[i];
      for (int j = rescale_restore_start_; j < rescale_restore_end_; j++) {
        host_entire_padding[i] = primeutil::MultMod<word>(
            host_entire_padding[i], rescale_dst_primes[j], mod_prime);
      }
      host_entire_padding[i] =
          primeutil::ToMontgomery<word>(host_entire_padding[i], mod_prime);
    }
    CopyHostToDevice(entire_padding_, host_entire_padding);
  }
}

template <typename word>
int ModSwitchHandler<word>::PopulateModSwitchConstants(
    DeviceVector<word> &const1, DeviceVector<make_signed_t<word>> &const2,
    const std::vector<word> &src_primes, const std::vector<word> &dst_primes,
    int restore_start, int restore_end) {
  int src_len = src_primes.size();
  int dst_len = dst_primes.size();

  HostVector<word> mod_switch1(src_len, 1);
  HostVector<make_signed_t<word>> mod_switch2(src_len * dst_len, 1);

  for (int i = 0; i < src_len; i++) {
    word modulus = src_primes[i];

    for (int j = 0; j < src_len; j++) {
      if (j == i) continue;
      mod_switch1[i] =
          primeutil::MultMod<word>(mod_switch1[i], src_primes[j], modulus);
    }
    mod_switch1[i] = primeutil::MultMod<word>(
        mod_switch1[i], static_cast<word>(param_.degree_),
        modulus);  // for inverse N of INTT
    mod_switch1[i] = primeutil::InvMod<word>(mod_switch1[i], modulus);

    if (kFuseModDownEpilogue) {
      // BitPacker extension
      for (int j = restore_start; j < restore_end; j++) {
        mod_switch1[i] =
            primeutil::MultMod<word>(mod_switch1[i], dst_primes[j], modulus);
      }
    }
    // Deliberately not using the Montgomery form here
  }
  for (int m = 0; m < dst_len; m++) {
    word mod_prime = dst_primes[m];
    for (int i = 0; i < src_len; i++) {
      word accum = 1;
      for (int j = 0; j < src_len; j++) {
        if (i == j) continue;
        accum = primeutil::MultMod<word>(accum, src_primes[j], mod_prime);
      }
      // Double Montgomery form
      accum = primeutil::ToMontgomery<word>(accum, mod_prime);
      accum = primeutil::ToMontgomery<word>(accum, mod_prime);
      mod_switch2[m * src_len + i] = basic::Normalize(accum, mod_prime);
    }
  }

  CopyHostToDevice(const1, mod_switch1);
  CopyHostToDevice(const2, mod_switch2);
  if constexpr (std::is_same_v<word, uint32_t>) {
    return CanSkipBConvReductionTier(src_primes, dst_primes,
                                     mod_switch2.data());
  }
  return 2;
}

template <typename word>
void ModSwitchHandler<word>::PopulateModDownEpilogueConstants(
    DeviceVector<word> &inv_p_prod, DeviceVector<word> &padding,
    const std::vector<word> &src_primes, const std::vector<word> &dst_primes,
    int restore_start, int restore_end) {
  int src_len = src_primes.size();
  int dst_len = dst_primes.size();
  int restore_len = restore_end - restore_start;

  HostVector<word> host_inv_p_prod(dst_len, 1);
  for (int i = 0; i < dst_len; i++) {
    word mod_prime = dst_primes[i];
    for (int j = 0; j < src_len; j++) {
      host_inv_p_prod[i] = primeutil::MultMod<word>(host_inv_p_prod[i],
                                                    src_primes[j], mod_prime);
    }
    host_inv_p_prod[i] = primeutil::InvMod<word>(host_inv_p_prod[i], mod_prime);
    host_inv_p_prod[i] =
        primeutil::ToMontgomery<word>(host_inv_p_prod[i], mod_prime);
  }
  CopyHostToDevice(inv_p_prod, host_inv_p_prod);

  if (!kFuseModDownEpilogue) return;
  // We treat padding differently

  HostVector<word> host_padding(dst_len - restore_len, 1);
  for (int i = 0; i < dst_len - restore_len; i++) {
    int mod_prime_index = i;
    if (i >= restore_start) {
      mod_prime_index += restore_len;
    }
    word mod_prime = dst_primes[mod_prime_index];
    for (int j = restore_start; j < restore_end; j++) {
      host_padding[i] =
          primeutil::MultMod<word>(host_padding[i], dst_primes[j], mod_prime);
    }
    host_padding[i] = primeutil::ToMontgomery<word>(host_padding[i], mod_prime);
  }
  CopyHostToDevice(padding, host_padding);
}

template <typename word>
void ModSwitchHandler<word>::PseudoModUp(
    DvView<word> &dst, const DvConstView<word> &src,
    const DvConstView<word> &p_prod) const {
  NPInfo np = param_.LevelToNP(level_, 0);
  int num_q_primes = np.GetNumQ();
  AssertTrue(src.TotalSize() == num_q_primes * param_.degree_,
             "PseudoModUp src size mismatch");
  AssertTrue(dst.TotalSize() == num_q_primes * param_.degree_,
             "PseudoModUp dst size mismatch");
  AssertTrue(p_prod.TotalSize() == num_q_primes,
             "PseudoModUp p_prod size mismatch");
  std::vector<DvView<word>> dst_view{dst};
  std::vector<DvConstView<word>> src_view{src};
  elem_handler_.MultConst(dst_view, np, src_view, p_prod);
}
template <typename word>
void ModSwitchHandler<word>::ModUpWorker(
    std::vector<DvView<word>> &dst, const DvConstView<word> &src,
    cudaStream_t stream, ModUpOriginalSlices<word> *original_slices) const {
  stream = ResolveStream(stream);
  using signed_word = make_signed_t<word>;
  NPInfo np = param_.LevelToNP(level_, 0);
  int num_q_primes = np.GetNumQ();
  int prime_offset = (level_ == -1 ? 0 : param_.GetMaxNumTer() - np.num_ter_);
  int degree = param_.degree_;
  AssertTrue(src.QSize() == num_q_primes * degree, "ModUp src q size mismatch");
  AssertTrue(src.AuxSize() == 0, "ModUp src aux size mismatch");
  AssertTrue(!dst.empty() && static_cast<int>(dst.size()) <= beta_,
             "ModUp dst size mismatch");
  const int active_beta = static_cast<int>(dst.size());
  if (original_slices != nullptr) {
    AssertTrue(std::is_same_v<word, uint32_t> && beta_ <= 8,
               "ModUp original slices require uint32 digits");
    original_slices->original = src.data();
    original_slices->beta = beta_;
    original_slices->degree = degree;
    const int padded_q = num_q_primes + prime_offset;
    for (int d = 0; d < active_beta; ++d) {
      int seg_start = d * num_aux_;
      int seg_end = Min((d + 1) * num_aux_, padded_q);
      if (seg_end <= prime_offset) {
        original_slices->start[d] = 0;
        original_slices->end[d] = 0;
      } else {
        original_slices->start[d] = Max(seg_start - prime_offset, 0);
        original_slices->end[d] = seg_end - prime_offset;
      }
    }
  }
  const size_t intt_words = static_cast<size_t>(num_q_primes) * degree;
  const bool local_scratch = UseActiveStream();
  DeviceVector<word> capture_intt_scratch(local_scratch ? intt_words : 0, stream);
  word *src_intt_ptr = nullptr;
  if (local_scratch) {
    src_intt_ptr = capture_intt_scratch.data();
  } else {
    if (src_intt_scratch_.size() < intt_words)
      src_intt_scratch_.ResetSize(intt_words);
    src_intt_ptr = src_intt_scratch_.data();
  }
  DvView<word> src_intt_view(src_intt_ptr, num_q_primes * degree, 0);
  ntt_handler_.INTTAndMultConst(src_intt_view, np, src, mod_up1_.ConstView(0, 0), true);
  int padded_num_q_primes = num_q_primes + prime_offset;
  np.num_aux_ = num_aux_;
  const word *primes = param_.GetPrimesPtr(np);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np);

  ModUpDigitBatch<word> batch{};
  int max_src_len = 0;
  int max_dst_len = 0;
  int min_skip_tier = BConvSkipEnabled() ? 2 : 0;
  for (int i = 0; i < active_beta; ++i) {
    int prime_index_start = i * num_aux_;
    int prime_index_end = Min((i + 1) * num_aux_, padded_num_q_primes);
    if (prime_index_end <= prime_offset) continue;
    prime_index_start = Max(prime_index_start - prime_offset, 0);
    prime_index_end -= prime_offset;
    DvView<word> &dst_i = dst.at(i);
    AssertTrue(dst_i.AuxSize() == num_aux_ * degree, "ModUp dst aux size mismatch");
    AssertTrue(dst_i.QSize() == num_q_primes * degree, "ModUp dst q size mismatch");
    const int src_len = prime_index_end - prime_index_start;
    const int dst_len = num_q_primes - src_len + num_aux_;
    min_skip_tier = Min(min_skip_tier, mod_up_skip_tier_.at(i));
    if (batch.count < ModUpDigitBatch<word>::kMaxDigits) {
      const int d = batch.count++;
      batch.dst[d] = dst_i.data();
      batch.src[d] = reinterpret_cast<const signed_word *>(
          src_intt_ptr + prime_index_start * degree);
      batch.bconv[d] = mod_up2_.at(i).data();
      batch.skip_start[d] = prime_index_start;
      batch.skip_end[d] = prime_index_end;
      batch.src_len[d] = src_len;
      batch.dst_len[d] = dst_len;
      batch.num_total_primes[d] = np.GetNumTotal();
      max_src_len = Max(max_src_len, src_len);
      max_dst_len = Max(max_dst_len, dst_len);
    }
  }

  const bool batch_enabled = ModUpDigitBatchEnabled() && beta_ <= 8;
  const char *toggle = std::getenv("CHEDDAR_FUSED_MODUP");
  if (batch_enabled && batch.count > 0 && std::is_same_v<word, uint32_t> &&
      param_.log_degree_ == 16 && kFuseMontgomery &&
      CHEDDAR_NTT16_FWD_P1_BATCH == 4 && CHEDDAR_NTT16_FWD_P2_BATCH == 0 &&
      CHEDDAR_NTT16_FWD_P2_MERGE == 3 &&
      max_src_len <= ModUpDigitBatch<word>::kMaxFusedSrcLen &&
      (toggle == nullptr || std::strcmp(toggle, "0") != 0)) {
    ntt_handler_.NTTForModUpDigits(batch, np, stream, true,
                                   original_slices ? nullptr : src.data(),
                                   min_skip_tier >= 2);
    return;
  }

  if (original_slices == nullptr) {
    if (beta_ <= 8) {
      constexpr int kVec = 16 / sizeof(word);
      const int copy_units = (num_aux_ * degree) / kVec;
      dim3 copy_grid(DivCeil(copy_units, 256), active_beta);
      kernel::CopyModUpQCompact8<word><<<copy_grid, 256, 0, stream>>>(
          dst.at(0).data(), dst.at(1 < active_beta ? 1 : 0).data(),
          dst.at(2 < active_beta ? 2 : 0).data(),
          dst.at(3 < active_beta ? 3 : 0).data(),
          dst.at(4 < active_beta ? 4 : 0).data(),
          dst.at(5 < active_beta ? 5 : 0).data(),
          dst.at(6 < active_beta ? 6 : 0).data(),
          dst.at(7 < active_beta ? 7 : 0).data(), src.data(), active_beta, num_aux_,
          num_q_primes, prime_offset, degree);
    } else {
      for (int i = 0; i < active_beta; ++i) {
        int seg_start = i * num_aux_;
        int seg_end = Min((i + 1) * num_aux_, padded_num_q_primes);
        if (seg_end <= prime_offset) continue;
        seg_start = Max(seg_start - prime_offset, 0);
        seg_end -= prime_offset;
        cudaMemcpyAsync(dst.at(i).data() + seg_start * degree,
                        src.data() + seg_start * degree,
                        static_cast<size_t>(seg_end - seg_start) * degree * sizeof(word),
                        cudaMemcpyDeviceToDevice, stream);
      }
    }
  }

  if (batch_enabled && batch.count > 1) {
    dim3 grid_dim(degree / kUnrollNumber / kNumThreadsX,
                  DivCeil(max_dst_len, kLimbBatching * kNumThreadsY),
                  batch.count);
    dim3 block_dim(kNumThreadsX, kNumThreadsY);
    int smem_size = max_src_len * (kLimbBatching * kNumThreadsY) * sizeof(signed_word) +
                    kMaxNumAccum * (kUnrollNumber * kNumThreadsX) * sizeof(signed_word);
    if (min_skip_tier >= 2) {
      kernel::ModSwitchMatrixMultModUpDigits<word, 2>
          <<<grid_dim, block_dim, smem_size, stream>>>(primes, inv_primes, batch);
    } else if (min_skip_tier == 1) {
      kernel::ModSwitchMatrixMultModUpDigits<word, 1>
          <<<grid_dim, block_dim, smem_size, stream>>>(primes, inv_primes, batch);
    } else {
      kernel::ModSwitchMatrixMultModUpDigits<word, 0>
          <<<grid_dim, block_dim, smem_size, stream>>>(primes, inv_primes, batch);
    }
    ntt_handler_.NTTForModUpDigits(batch, np, stream);
    return;
  }

  gpu::parallel_for(static_cast<std::size_t>(active_beta), [&](std::size_t idx) {
    const int i = static_cast<int>(idx);
    int prime_index_start = i * num_aux_;
    int prime_index_end = Min((i + 1) * num_aux_, padded_num_q_primes);
    if (prime_index_end <= prime_offset) return;
    prime_index_start = Max(prime_index_start - prime_offset, 0);
    prime_index_end -= prime_offset;
    DvView<word> &dst_i = dst.at(i);
    int src_len = prime_index_end - prime_index_start;
    int dst_len = num_q_primes - src_len + num_aux_;
    dim3 grid_dim(degree / kUnrollNumber / kNumThreadsX,
                  DivCeil(dst_len, kLimbBatching * kNumThreadsY));
    dim3 block_dim(kNumThreadsX, kNumThreadsY);
    int smem_size = src_len * (kLimbBatching * kNumThreadsY) * sizeof(signed_word) +
                    kMaxNumAccum * (kUnrollNumber * kNumThreadsX) * sizeof(signed_word);
    const signed_word *src_ptr = reinterpret_cast<const signed_word *>(
        src_intt_ptr + prime_index_start * degree);
    const cudaStream_t digit_stream = ActiveStream();
    const int digit_tier = BConvSkipEnabled() ? mod_up_skip_tier_.at(i) : 0;
    if (digit_tier >= 2) {
      kernel::ModSwitchMatrixMult<word, 2>
          <<<grid_dim, block_dim, smem_size, digit_stream>>>(
              dst_i.data(), primes, inv_primes, src_len, dst_len,
              prime_index_start, prime_index_end, src_ptr, mod_up2_.at(i).data());
    } else if (digit_tier == 1) {
      kernel::ModSwitchMatrixMult<word, 1>
          <<<grid_dim, block_dim, smem_size, digit_stream>>>(
              dst_i.data(), primes, inv_primes, src_len, dst_len,
              prime_index_start, prime_index_end, src_ptr, mod_up2_.at(i).data());
    } else {
      kernel::ModSwitchMatrixMult<word, 0>
          <<<grid_dim, block_dim, smem_size, digit_stream>>>(
              dst_i.data(), primes, inv_primes, src_len, dst_len,
              prime_index_start, prime_index_end, src_ptr, mod_up2_.at(i).data());
    }
    ntt_handler_.NTTForModUp(dst_i, np, prime_index_start, prime_index_end, dst_i);
  });
}

template <typename word>
void ModSwitchHandler<word>::ModUp(std::vector<DvView<word>> &dst,
                                   const DvConstView<word> &src) const {
  ModUpWorker(dst, src, cudaStreamLegacy, nullptr);
}

template <typename word>
ModUpOriginalSlices<word> ModSwitchHandler<word>::ModUpWithOriginalSlices(
    std::vector<DvView<word>> &dst, const DvConstView<word> &src) const {
  ModUpOriginalSlices<word> slices;
  ModUpWorker(dst, src, cudaStreamLegacy, &slices);
  return slices;
}

template <typename word>
ModUpOriginalSlices<word> ModSwitchHandler<word>::ModUpForHoist(
    std::vector<DvView<word>> &dst, const DvConstView<word> &src,
    cudaStream_t stream) const {
  ModUpOriginalSlices<word> slices;
  ModUpWorker(dst, src, stream, &slices);
  return slices;
}

template <typename word>
void ModSwitchHandler<word>::ModUpForHoistBatch(
    std::vector<std::vector<DvView<word>>> &dsts,
    const std::vector<DvConstView<word>> &srcs,
    std::vector<ModUpOriginalSlices<word>> &slices_out,
    cudaStream_t stream) const {
  stream = ResolveStream(stream);
  AssertTrue(dsts.size() == srcs.size(), "ModUpForHoistBatch: size mismatch");
  const int total_cts = static_cast<int>(srcs.size());
  slices_out.resize(total_cts);
  if (total_cts == 0) return;
  if (total_cts == 1 || !ModUpDigitBatchEnabled() || beta_ > 8) {
    for (int i = 0; i < total_cts; ++i)
      slices_out[i] = ModUpForHoist(dsts[i], srcs[i], stream);
    return;
  }

  using signed_word = make_signed_t<word>;
  NPInfo np_q = param_.LevelToNP(level_, 0);
  const int num_q_primes = np_q.GetNumQ();
  const int prime_offset =
      (level_ == -1 ? 0 : param_.GetMaxNumTer() - np_q.num_ter_);
  const int padded_num_q_primes = num_q_primes + prime_offset;
  const int degree = param_.degree_;
  const int active_beta = static_cast<int>(dsts[0].size());
  AssertTrue(active_beta > 0 && active_beta <= beta_,
             "ModUpForHoistBatch: active_beta mismatch");
  AssertTrue(std::is_same_v<word, uint32_t>,
             "ModUpForHoistBatch requires uint32 digits");

  const int active_digits_per_ct = [&]() {
    int c = 0;
    for (int i = 0; i < active_beta; ++i) {
      if (Min((i + 1) * num_aux_, padded_num_q_primes) > prime_offset) ++c;
    }
    return c;
  }();
  if (active_digits_per_ct == 0) return;
  int max_cts_per_chunk =
      Max(1, ModUpDigitBatch<word>::kMaxDigits / active_digits_per_ct);
  static const size_t modup_l2_budget = []() -> size_t {
    const char *env = std::getenv("CHEDDAR_MODSWITCH_L2_MB");
    if (env && env[0] != '\0') {
      const long long mb = std::atoll(env);
      return mb > 0 ? (static_cast<size_t>(mb) << 20) : 0u;
    }
    // Default 0: L2 chunking inside ModUpForHoistBatch splits B=8 batches into
    // 1-2 CT chunks and multiplies tiny NTT/ModUp launches (+51..114 ms/L on 4090).
    // Opt-in via CHEDDAR_MODSWITCH_L2_MB=<MB> if VRAM-constrained.
    return 0u;
  }();
  if (modup_l2_budget > 0) {
    const size_t per_ct_bytes =
        static_cast<size_t>(num_q_primes +
                            active_digits_per_ct * (num_q_primes + num_aux_)) *
        static_cast<size_t>(degree) * sizeof(word);
    if (per_ct_bytes > 0) {
      const int l2_cts = Max(1, static_cast<int>(modup_l2_budget / per_ct_bytes));
      if (l2_cts < max_cts_per_chunk) max_cts_per_chunk = l2_cts;
    }
  }

  NPInfo np_full = np_q;
  np_full.num_aux_ = num_aux_;
  const word *primes = param_.GetPrimesPtr(np_full);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np_full);
  const size_t per_ct_q_elems = static_cast<size_t>(num_q_primes) * degree;

  for (int base = 0; base < total_cts; base += max_cts_per_chunk) {
    const int chunk = Min(max_cts_per_chunk, total_cts - base);
    const size_t chunk_words = static_cast<size_t>(chunk) * per_ct_q_elems;
    const bool local_scratch = UseActiveStream();
    DeviceVector<word> capture_batch_scratch(local_scratch ? chunk_words : 0, stream);
    word *batch_intt_ptr = nullptr;
    if (local_scratch) {
      batch_intt_ptr = capture_batch_scratch.data();
    } else {
      if (batch_src_intt_scratch_.size() < chunk_words)
        batch_src_intt_scratch_.ResetSize(chunk_words);
      batch_intt_ptr = batch_src_intt_scratch_.data();
    }

    std::vector<word *> intt_dst_ptrs(chunk);
    std::vector<const word *> intt_src_ptrs(chunk);
    for (int b = 0; b < chunk; ++b) {
      const DvConstView<word> &src = srcs[base + b];
      AssertTrue(src.QSize() == num_q_primes * degree && src.AuxSize() == 0,
                 "ModUpForHoistBatch: invalid src view");
      AssertTrue(static_cast<int>(dsts[base + b].size()) == active_beta,
                 "ModUpForHoistBatch: heterogeneous dst size");
      intt_dst_ptrs[b] =
          batch_intt_ptr + static_cast<size_t>(b) * per_ct_q_elems;
      intt_src_ptrs[b] = src.data();

      ModUpOriginalSlices<word> &sl = slices_out[base + b];
      sl.original = src.data();
      sl.beta = beta_;
      sl.degree = degree;
      for (int d = 0; d < active_beta; ++d) {
        int seg_start = d * num_aux_;
        int seg_end = Min((d + 1) * num_aux_, padded_num_q_primes);
        if (seg_end <= prime_offset) {
          sl.start[d] = 0;
          sl.end[d] = 0;
        } else {
          sl.start[d] = Max(seg_start - prime_offset, 0);
          sl.end[d] = seg_end - prime_offset;
        }
      }
    }

    ntt_handler_.INTTAndMultConstBatch(intt_dst_ptrs.data(),
                                       intt_src_ptrs.data(), chunk, np_q,
                                       mod_up1_.ConstView(0, 0), true, stream);

    ModUpDigitBatch<word> batch{};
    int max_src_len = 0;
    int max_dst_len = 0;
    int min_skip_tier = BConvSkipEnabled() ? 2 : 0;
    for (int b = 0; b < chunk; ++b) {
      for (int i = 0; i < active_beta; ++i) {
        int prime_index_start = i * num_aux_;
        int prime_index_end = Min((i + 1) * num_aux_, padded_num_q_primes);
        if (prime_index_end <= prime_offset) continue;
        prime_index_start = Max(prime_index_start - prime_offset, 0);
        prime_index_end -= prime_offset;
        DvView<word> &dst_i = dsts[base + b].at(i);
        AssertTrue(dst_i.AuxSize() == num_aux_ * degree &&
                       dst_i.QSize() == num_q_primes * degree,
                   "ModUpForHoistBatch: dst view size mismatch");
        const int src_len = prime_index_end - prime_index_start;
        const int dst_len = num_q_primes - src_len + num_aux_;
        min_skip_tier = Min(min_skip_tier, mod_up_skip_tier_.at(i));
        const int d = batch.count++;
        batch.dst[d] = dst_i.data();
        batch.src[d] = reinterpret_cast<const signed_word *>(
            intt_dst_ptrs[b] + prime_index_start * degree);
        batch.bconv[d] = mod_up2_.at(i).data();
        batch.skip_start[d] = prime_index_start;
        batch.skip_end[d] = prime_index_end;
        batch.src_len[d] = src_len;
        batch.dst_len[d] = dst_len;
        batch.num_total_primes[d] = np_full.GetNumTotal();
        max_src_len = Max(max_src_len, src_len);
        max_dst_len = Max(max_dst_len, dst_len);
      }
    }

    const char *toggle = std::getenv("CHEDDAR_FUSED_MODUP");
    if (batch.count > 0 && std::is_same_v<word, uint32_t> &&
        param_.log_degree_ == 16 && kFuseMontgomery &&
        CHEDDAR_NTT16_FWD_P1_BATCH == 4 && CHEDDAR_NTT16_FWD_P2_BATCH == 0 &&
        CHEDDAR_NTT16_FWD_P2_MERGE == 3 &&
        max_src_len <= ModUpDigitBatch<word>::kMaxFusedSrcLen &&
        (toggle == nullptr || std::strcmp(toggle, "0") != 0)) {
      ntt_handler_.NTTForModUpDigits(batch, np_full, stream, true, nullptr,
                                     min_skip_tier >= 2);
      continue;
    }

    dim3 grid_dim(degree / kUnrollNumber / kNumThreadsX,
                  DivCeil(max_dst_len, kLimbBatching * kNumThreadsY),
                  batch.count);
    dim3 block_dim(kNumThreadsX, kNumThreadsY);
    int smem_size = max_src_len * (kLimbBatching * kNumThreadsY) * sizeof(signed_word) +
                    kMaxNumAccum * (kUnrollNumber * kNumThreadsX) * sizeof(signed_word);
    if (min_skip_tier >= 2) {
      kernel::ModSwitchMatrixMultModUpDigits<word, 2>
          <<<grid_dim, block_dim, smem_size, stream>>>(primes, inv_primes, batch);
    } else if (min_skip_tier == 1) {
      kernel::ModSwitchMatrixMultModUpDigits<word, 1>
          <<<grid_dim, block_dim, smem_size, stream>>>(primes, inv_primes, batch);
    } else {
      kernel::ModSwitchMatrixMultModUpDigits<word, 0>
          <<<grid_dim, block_dim, smem_size, stream>>>(primes, inv_primes, batch);
    }
    ntt_handler_.NTTForModUpDigits(batch, np_full, stream);
  }
}

template <typename word>
void ModSwitchHandler<word>::ModDown(DvView<word> &dst,
                                     const DvConstView<word> &src) const {
  int degree = param_.degree_;
  NPInfo np = param_.LevelToNP(level_, num_aux_);
  int num_q_primes = np.GetNumQ();

  AssertTrue(src.AuxSize() == np.num_aux_ * degree,
             "ModDown: src aux size mismatch");
  AssertTrue(src.QSize() == num_q_primes * degree,
             "ModDown: src q size mismatch");
  AssertTrue(dst.AuxSize() == 0, "ModDown: dst aux size mismatch");
  AssertTrue(dst.QSize() == num_q_primes * degree,
             "ModDown: dst q size mismatch");

  ModDownWorker(dst, src, ModDownType::ModDown);
}

template <typename word>
void ModSwitchHandler<word>::Rescale(DvView<word> &dst,
                                     const DvConstView<word> &src) const {
  int degree = param_.degree_;
  NPInfo np = param_.LevelToNP(level_, num_aux_);
  NPInfo next_np = param_.LevelToNP(level_ - 1);
  int num_q_primes = np.GetNumQ();

  AssertTrue(src.AuxSize() == 0, "ModDown: src aux size mismatch");
  AssertTrue(src.QSize() == num_q_primes * degree,
             "ModDown: src q size mismatch");
  AssertTrue(dst.AuxSize() == 0, "ModDown: dst aux size mismatch");
  AssertTrue(dst.QSize() == next_np.GetNumQ() * degree,
             "ModDown: dst q size mismatch");

  ModDownWorker(dst, src, ModDownType::Rescale);
}

template <typename word>
void ModSwitchHandler<word>::ModDownAndRescale(
    DvView<word> &dst, const DvConstView<word> &src) const {
  int degree = param_.degree_;
  NPInfo np = param_.LevelToNP(level_, num_aux_);
  NPInfo next_np = param_.LevelToNP(level_ - 1);
  int num_q_primes = np.GetNumQ();

  AssertTrue(src.AuxSize() == np.num_aux_ * degree,
             "ModDown: src aux size mismatch");
  AssertTrue(src.QSize() == num_q_primes * degree,
             "ModDown: src q size mismatch");
  AssertTrue(dst.AuxSize() == 0, "ModDown: dst aux size mismatch");
  AssertTrue(dst.QSize() == next_np.GetNumQ() * degree,
             "ModDown: dst q size mismatch");

  ModDownWorker(dst, src, ModDownType::ModDownAndRescale);
}

template <typename word>
void ModSwitchHandler<word>::ModDownBatch(
    const DvView<word>* dst_views, word* const* dst_ptrs,
    const word* const* src_ptrs, int batch_size, const NPInfo& np_src,
    cudaStream_t stream) const {
  AssertTrue(dst_views != nullptr && dst_ptrs != nullptr &&
                 src_ptrs != nullptr && batch_size > 0,
             "ModDownBatch: invalid batch");
  const NPInfo expected = param_.LevelToNP(level_, num_aux_);
  AssertTrue(np_src == expected, "ModDownBatch: source basis mismatch");
  for (int i = 0; i < batch_size; ++i) {
    AssertTrue(dst_views[i].data() == dst_ptrs[i],
               "ModDownBatch: destination pointer mismatch");
  }
  if (ModDownBatchEnabled()) {
    ModDownBatchWorker(dst_views, dst_ptrs, src_ptrs, batch_size,
                       ModDownType::ModDown, stream);
  } else {
    const int degree = param_.degree_;
    const int src_size = np_src.GetNumTotal() * degree;
    const int src_aux_size = np_src.num_aux_ * degree;
    for (int i = 0; i < batch_size; ++i) {
      DvConstView<word> src(src_ptrs[i], src_size, src_aux_size);
      DvView<word> dst(dst_ptrs[i], dst_views[i].TotalSize(), dst_views[i].AuxSize());
      ModDown(dst, src);
    }
  }
}

template <typename word>
void ModSwitchHandler<word>::ModDownBatch(
    word* const* dst_ptrs, const word* const* src_ptrs, int batch_size,
    cudaStream_t stream) const {
  const NPInfo np = param_.LevelToNP(level_, num_aux_);
  const int degree = param_.degree_;
  std::vector<DvView<word>> views;
  views.reserve(batch_size);
  for (int i = 0; i < batch_size; ++i)
    views.emplace_back(dst_ptrs[i], np.GetNumQ() * degree, 0);
  ModDownBatch(views.data(), dst_ptrs, src_ptrs, batch_size, np, stream);
}

template <typename word>
void ModSwitchHandler<word>::RescaleBatch(
    const DvView<word>* dst_views, word* const* dst_ptrs,
    const word* const* src_ptrs, int batch_size, const NPInfo& np_src,
    cudaStream_t stream) const {
  AssertTrue(dst_views != nullptr && dst_ptrs != nullptr &&
                 src_ptrs != nullptr && batch_size > 0,
             "RescaleBatch: invalid batch");
  AssertTrue(np_src == param_.LevelToNP(level_, 0),
             "RescaleBatch: source basis mismatch");
  for (int i = 0; i < batch_size; ++i) {
    AssertTrue(dst_views[i].data() == dst_ptrs[i],
               "RescaleBatch: destination pointer mismatch");
  }
  if (ModDownBatchEnabled()) {
    ModDownBatchWorker(dst_views, dst_ptrs, src_ptrs, batch_size,
                       ModDownType::Rescale, stream);
    return;
  }
  const int degree = param_.degree_;
  const int src_size = np_src.GetNumTotal() * degree;
  for (int i = 0; i < batch_size; ++i) {
    DvConstView<word> src(src_ptrs[i], src_size, 0);
    DvView<word> dst(dst_ptrs[i], dst_views[i].TotalSize(), 0);
    Rescale(dst, src);
  }
}

template <typename word>
void ModSwitchHandler<word>::ModDownAndRescaleBatch(
    const DvView<word>* dst_views, word* const* dst_ptrs,
    const word* const* src_ptrs, const word* const* /*src2_ptrs*/,
    word* const* /*scratch_ptrs*/, int batch_size, const NPInfo& np_src,
    cudaStream_t stream) const {
  AssertTrue(dst_views != nullptr && dst_ptrs != nullptr &&
                 src_ptrs != nullptr && batch_size > 0,
             "ModDownAndRescaleBatch: invalid batch");
  const NPInfo expected = param_.LevelToNP(level_, num_aux_);
  AssertTrue(np_src == expected,
             "ModDownAndRescaleBatch: source basis mismatch");
  const NPInfo np_dst = param_.LevelToNP(level_ - 1);
  const int degree = param_.degree_;
  const int dst_size = np_dst.GetNumTotal() * degree;
  for (int i = 0; i < batch_size; ++i) {
    AssertTrue(dst_views[i].data() == dst_ptrs[i],
               "ModDownAndRescaleBatch: destination pointer mismatch");
    AssertTrue(dst_views[i].TotalSize() == dst_size &&
                   dst_views[i].AuxSize() == 0,
               "ModDownAndRescaleBatch: destination size mismatch");
  }
  if (ModDownBatchEnabled()) {
    ModDownBatchWorker(dst_views, dst_ptrs, src_ptrs, batch_size,
                       ModDownType::ModDownAndRescale, stream);
  } else {
    const int src_size = np_src.GetNumTotal() * degree;
    const int src_aux_size = np_src.num_aux_ * degree;
    for (int i = 0; i < batch_size; ++i) {
      DvConstView<word> src(src_ptrs[i], src_size, src_aux_size);
      DvView<word> dst(dst_ptrs[i], dst_size, 0);
      ModDownAndRescale(dst, src);
    }
  }
}

template <typename word>
void ModSwitchHandler<word>::ModDownBatchWorker(
    const DvView<word>* dst_views, word* const* dst_ptrs,
    const word* const* src_ptrs, int batch_size, ModDownType type,
    cudaStream_t stream) const {
  if (batch_size == 2 && ParallelModDownPairEnabled() && !IsInParallelStreams() &&
      (stream == cudaStreamLegacy || stream == ActiveStream())) {
    gpu::parallel(
        [&]() {
          ModDownBatchWorker(dst_views, dst_ptrs, src_ptrs, 1, type,
                             cudaStreamLegacy);
        },
        [&]() {
          ModDownBatchWorker(dst_views + 1, dst_ptrs + 1, src_ptrs + 1, 1, type,
                             cudaStreamLegacy);
        });
    return;
  }
  stream = ResolveStream(stream);
  using signed_word = make_signed_t<word>;
  const int degree = param_.degree_;
  const int num_src_aux = (type == ModDownType::Rescale ? 0 : num_aux_);
  const NPInfo np_src = param_.LevelToNP(level_, num_src_aux);
  const NPInfo np_dst = param_.LevelToNP(
      type == ModDownType::ModDown ? level_ : level_ - 1, 0);
  const NPInfo np_non_intt(Min(np_src.num_main_, np_dst.num_main_),
                           Min(np_src.num_ter_, np_dst.num_ter_), 0);
  const int src_len = np_src.GetNumTotal() - np_non_intt.GetNumTotal();
  const int dst_len = np_dst.GetNumTotal();

  // The fused path is the only path that can share all five launches.  The
  // legacy path retains its scalar worker for unusual configurations.
  if (!kFuseModDownEpilogue && type != ModDownType::ModDown) {
    for (int i = 0; i < batch_size; ++i) {
      DvView<word> dst(dst_ptrs[i], dst_views[i].TotalSize(), 0);
      DvConstView<word> src(src_ptrs[i], np_src.GetNumTotal() * degree,
                            np_src.num_aux_ * degree);
      ModDownWorker(dst, src, type);
    }
    return;
  }

  // L2-resident tiling for ModDown/Rescale batches (INN-W2B-2B): keeps INTT
  // scratch and FusedModDown -> NTTPhase2 dst tiles hot in L2 cache while
  // bounding batch_src_intt_scratch_ VRAM.
  static const size_t moddown_l2_budget = []() -> size_t {
    const char *env = std::getenv("CHEDDAR_MODSWITCH_L2_MB");
    if (env && env[0] != '\0') {
      const long long mb = std::atoll(env);
      return mb > 0 ? (static_cast<size_t>(mb) << 20) : 0u;
    }
    return 0u;
  }();
  int tile_polys = batch_size;
  if (moddown_l2_budget > 0 && batch_size > 2) {
    const size_t per_poly_bytes =
        static_cast<size_t>(src_len + dst_len) * static_cast<size_t>(degree) *
        sizeof(word);
    if (per_poly_bytes > 0) {
      int raw = static_cast<int>(moddown_l2_budget / per_poly_bytes);
      if (raw < 2) raw = 2;
      if ((batch_size & 1) == 0 && raw > 2 && (raw & 1) == 1) --raw;
      if (raw < tile_polys) tile_polys = raw;
    }
  }

  const size_t scratch_words = static_cast<size_t>(tile_polys) * src_len * degree;
  const bool local_scratch = UseActiveStream();
  DeviceVector<word> capture_batch_scratch(local_scratch ? scratch_words : 0, stream);
  word *batch_scratch_ptr = nullptr;
  if (local_scratch) {
    batch_scratch_ptr = capture_batch_scratch.data();
  } else {
    if (batch_src_intt_scratch_.size() < scratch_words)
      batch_src_intt_scratch_.ResetSize(scratch_words);
    batch_scratch_ptr = batch_src_intt_scratch_.data();
  }
  word* scratch_stack[64];
  const word* src2_stack[64];
  std::vector<word*> scratch_heap;
  std::vector<const word*> src2_heap;
  word** scratch_ptrs = scratch_stack;
  const word** src2_ptrs = src2_stack;
  if (tile_polys > 64) {
    scratch_heap.resize(tile_polys);
    src2_heap.resize(tile_polys);
    scratch_ptrs = scratch_heap.data();
    src2_ptrs = src2_heap.data();
  }
  for (int i = 0; i < tile_polys; ++i) {
    scratch_ptrs[i] =
        batch_scratch_ptr + static_cast<size_t>(i) * src_len * degree;
  }

  DvConstView<word> const1 =
      type == ModDownType::ModDown
          ? mod_down1_.ConstView(num_src_aux)
          : (type == ModDownType::Rescale
                 ? rescale1_.ConstView()
                 : mod_down_rescale1_.ConstView(num_src_aux));
  const word* primes = param_.GetPrimesPtr(np_dst);
  const signed_word* inv_primes = param_.GetInvPrimesPtr(np_dst);
  const signed_word* bconv_table =
      type == ModDownType::ModDown
          ? mod_down2_.data()
          : (type == ModDownType::Rescale ? rescale2_.data()
                                          : mod_down_rescale2_.data());
  const int blocks_x = degree / kUnrollNumber / kNumThreadsX;
  dim3 block(kNumThreadsX, kNumThreadsY);
  const int shared = src_len * (kLimbBatching * kNumThreadsY) * sizeof(signed_word) +
                     kMaxNumAccum * (kUnrollNumber * kNumThreadsX) * sizeof(signed_word);
  const bool fuse = ntt_handler_.UseFusedModDown(src_len);
  DvConstView<word> inv_prime_prod =
      type == ModDownType::ModDown
          ? inv_prime_prod_.ConstView()
          : (type == ModDownType::Rescale
                 ? rescale_inv_prime_prod_.ConstView()
                 : mod_down_rescale_inv_prime_prod_.ConstView());
  const bool has_restore = (rescale_restore_end_ > rescale_restore_start_);
  DvConstView<word> padding =
      (type == ModDownType::ModDown || !has_restore)
          ? DvConstView<word>(nullptr, 0)
          : (type == ModDownType::Rescale ? rescale_padding_.ConstView()
                                          : mod_down_rescale_padding_.ConstView());
  const int src2_offset = Max(0, np_src.num_ter_ - np_dst.num_ter_);

  const int skip_tier =
      BConvSkipEnabled()
          ? (type == ModDownType::ModDown
                 ? mod_down_skip_tier_
                 : (type == ModDownType::Rescale
                        ? rescale_skip_tier_
                        : mod_down_rescale_skip_tier_))
          : 0;

  for (int tile_base = 0; tile_base < batch_size; tile_base += tile_polys) {
    const int chunk = Min(tile_polys, batch_size - tile_base);
    const DvView<word>* chunk_views = dst_views + tile_base;
    word* const* chunk_dst = dst_ptrs + tile_base;
    const word* const* chunk_src = src_ptrs + tile_base;

    ntt_handler_.INTTForModDownBatch(
        nullptr, scratch_ptrs, chunk_src, chunk, np_src,
        np_non_intt, const1, stream);

    if (!fuse) {
      for (int base = 0; base < chunk; base += 64) {
        const int count = Min(64, chunk - base);
        dim3 grid(blocks_x, DivCeil(dst_len, kLimbBatching * kNumThreadsY), count);
        if (count == 2) {
          if (skip_tier >= 2) {
            kernel::ModSwitchMatrixMultPair<word, 2><<<grid, block, shared, stream>>>(
                chunk_dst[base], chunk_dst[base + 1], primes, inv_primes, src_len,
                dst_len, 0, 0,
                reinterpret_cast<const signed_word*>(scratch_ptrs[base]),
                reinterpret_cast<const signed_word*>(scratch_ptrs[base + 1]),
                bconv_table);
          } else if (skip_tier == 1) {
            kernel::ModSwitchMatrixMultPair<word, 1><<<grid, block, shared, stream>>>(
                chunk_dst[base], chunk_dst[base + 1], primes, inv_primes, src_len,
                dst_len, 0, 0,
                reinterpret_cast<const signed_word*>(scratch_ptrs[base]),
                reinterpret_cast<const signed_word*>(scratch_ptrs[base + 1]),
                bconv_table);
          } else {
            kernel::ModSwitchMatrixMultPair<word, 0><<<grid, block, shared, stream>>>(
                chunk_dst[base], chunk_dst[base + 1], primes, inv_primes, src_len,
                dst_len, 0, 0,
                reinterpret_cast<const signed_word*>(scratch_ptrs[base]),
                reinterpret_cast<const signed_word*>(scratch_ptrs[base + 1]),
                bconv_table);
          }
        } else {
          kernel::MatrixBatchPtrs<word> batch;
          batch.size = count;
          for (int i = 0; i < count; ++i) {
            batch.dst[i] = chunk_dst[base + i];
            batch.src[i] = reinterpret_cast<const signed_word*>(scratch_ptrs[base + i]);
          }
          if (skip_tier >= 2) {
            kernel::ModSwitchMatrixMult<word, 2><<<grid, block, shared, stream>>>(
                batch.dst[0], primes, inv_primes, src_len, dst_len, 0, 0,
                batch.src[0], bconv_table, batch);
          } else if (skip_tier == 1) {
            kernel::ModSwitchMatrixMult<word, 1><<<grid, block, shared, stream>>>(
                batch.dst[0], primes, inv_primes, src_len, dst_len, 0, 0,
                batch.src[0], bconv_table, batch);
          } else {
            kernel::ModSwitchMatrixMult<word, 0><<<grid, block, shared, stream>>>(
                batch.dst[0], primes, inv_primes, src_len, dst_len, 0, 0,
                batch.src[0], bconv_table, batch);
          }
        }
      }
    }

    for (int i = 0; i < chunk; ++i)
      src2_ptrs[i] = chunk_src[i] + src2_offset * degree;
    ntt_handler_.NTTForModDownBatchWithTier(
        chunk_views, chunk_dst, chunk, np_dst, np_non_intt,
        fuse ? scratch_ptrs : chunk_dst, src2_ptrs, inv_prime_prod, padding,
        stream, fuse ? bconv_table : nullptr, src_len, skip_tier);
  }
}


template <typename word>
void ModSwitchHandler<word>::ModDownWorker(DvView<word> &dst,
                                           const DvConstView<word> &src,
                                           ModDownType type) const {
  using signed_word = make_signed_t<word>;
  int degree = param_.degree_;
  int num_src_aux = (type == ModDownType::Rescale ? 0 : num_aux_);
  NPInfo np_src = param_.LevelToNP(level_, num_src_aux);
  NPInfo np_dst =
      param_.LevelToNP((type == ModDownType::ModDown ? level_ : level_ - 1), 0);
  NPInfo np_non_intt(Min(np_src.num_main_, np_dst.num_main_),
                     Min(np_src.num_ter_, np_dst.num_ter_), 0);

  int src_len = np_src.GetNumTotal() - np_non_intt.GetNumTotal();
  int dst_len = np_dst.GetNumTotal();

  if (kFuseModDownEpilogue && ntt_handler_.UseFusedModDown(src_len)) {
    word* dst_ptr = dst.data();
    const word* src_ptr = src.data();
    ModDownBatchWorker(&dst, &dst_ptr, &src_ptr, 1, type, ActiveStream());
    return;
  }

  const bool local_scratch = UseActiveStream();
  DeviceVector<word> capture_extend_scratch(
      (!kFuseModDownEpilogue && type != ModDownType::ModDown && local_scratch)
          ? static_cast<size_t>(src.TotalSize())
          : 0);
  word *extend_ptr = nullptr;
  if (!kFuseModDownEpilogue && type != ModDownType::ModDown) {
    if (local_scratch) {
      extend_ptr = capture_extend_scratch.data();
    } else {
      if (src_extend_scratch_.size() < static_cast<size_t>(src.TotalSize()))
        src_extend_scratch_.ResetSize(src.TotalSize());
      extend_ptr = src_extend_scratch_.data();
    }
    std::vector<DvView<word>> src_extend_temp_view{DvView<word>(
        extend_ptr, src.TotalSize(), src.AuxSize())};
    DvConstView<word> padding_view(entire_padding_.data(), np_src.GetNumTotal(),
                                   num_src_aux);
    elem_handler_.MultConst(src_extend_temp_view, np_src, {src}, padding_view);
  }
  DvConstView<word> src_view =
      (!kFuseModDownEpilogue && type != ModDownType::ModDown)
          ? DvConstView<word>(extend_ptr, src.TotalSize(),
                              src.AuxSize())
          : src;

  // Performing INTTForModDown
  const size_t intt_words = static_cast<size_t>(src_len) * degree;
  DeviceVector<word> capture_intt_scratch(local_scratch ? intt_words : 0);
  word *intt_ptr = nullptr;
  if (local_scratch) {
    intt_ptr = capture_intt_scratch.data();
  } else {
    if (src_intt_scratch_.size() < intt_words)
      src_intt_scratch_.ResetSize(intt_words);
    intt_ptr = src_intt_scratch_.data();
  }
  DvView<word> src_intt_view(intt_ptr, src_len * degree, 0);
  DvConstView<word> const1 =
      (type == ModDownType::ModDown
           ? mod_down1_.ConstView(num_src_aux)
           : (type == ModDownType::Rescale
                  ? rescale1_.ConstView()
                  : mod_down_rescale1_.ConstView(num_src_aux)));
  ntt_handler_.INTTForModDown(src_intt_view, np_src, np_non_intt, src_view,
                              const1);

  const word *primes = param_.GetPrimesPtr(np_dst);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np_dst);

  const signed_word *src_ptr =
      reinterpret_cast<const signed_word *>(intt_ptr);
  const signed_word *bconv_table =
      (type == ModDownType::ModDown
           ? mod_down2_.data()
           : (type == ModDownType::Rescale ? rescale2_.data()
                                           : mod_down_rescale2_.data()));

  // Do matrix multiplication
  dim3 grid_dim(degree / kUnrollNumber / kNumThreadsX,
                DivCeil(dst_len, kLimbBatching * kNumThreadsY));
  dim3 block_dim(kNumThreadsX, kNumThreadsY);
  // smem_size for bconv_table
  int smem_size =
      src_len * (kLimbBatching * kNumThreadsY) * sizeof(signed_word);
  // extra for src
  smem_size +=
      kMaxNumAccum * (kUnrollNumber * kNumThreadsX) * sizeof(signed_word);

  const int skip_tier =
      BConvSkipEnabled()
          ? (type == ModDownType::ModDown
                 ? mod_down_skip_tier_
                 : (type == ModDownType::Rescale
                        ? rescale_skip_tier_
                        : mod_down_rescale_skip_tier_))
          : 0;
  if (skip_tier >= 2) {
    kernel::ModSwitchMatrixMult<word, 2>
        <<<grid_dim, block_dim, smem_size, ActiveStream()>>>(
            dst.data(), primes, inv_primes, src_len, dst_len, 0, 0, src_ptr,
            bconv_table);
  } else if (skip_tier == 1) {
    kernel::ModSwitchMatrixMult<word, 1>
        <<<grid_dim, block_dim, smem_size, ActiveStream()>>>(
            dst.data(), primes, inv_primes, src_len, dst_len, 0, 0, src_ptr,
            bconv_table);
  } else {
    kernel::ModSwitchMatrixMult<word, 0>
        <<<grid_dim, block_dim, smem_size, ActiveStream()>>>(
            dst.data(), primes, inv_primes, src_len, dst_len, 0, 0, src_ptr,
            bconv_table);
  }

  // Prepare the constants for ModDownEpilogue
  int pad_start = 0;
  int pad_end = dst_len;
  // rescale case
  if (type != ModDownType::ModDown) {
    pad_start = rescale_pad_start_;
    pad_end = rescale_pad_end_;
  }
  int pad_len = pad_end - pad_start;

  DvConstView<word> inv_prime_prod =
      (type == ModDownType::ModDown
           ? inv_prime_prod_.ConstView()
           : (type == ModDownType::Rescale
                  ? rescale_inv_prime_prod_.ConstView()
                  : mod_down_rescale_inv_prime_prod_.ConstView()));
  const bool has_restore = (rescale_restore_end_ > rescale_restore_start_);
  DvConstView<word> src2_padding(
      (type == ModDownType::ModDown || !has_restore)
          ? DvConstView<word>(nullptr, 0, 0)
          : (type == ModDownType::Rescale
                 ? rescale_padding_.ConstView()
                 : mod_down_rescale_padding_.ConstView()));

  // Prepared offseted src2
  int src2_offset = Max(0, np_src.num_ter_ - np_dst.num_ter_);
  DvConstView<word> src2(src_view.data() + src2_offset * degree,
                         pad_len * degree, 0);

  if (kFuseModDownEpilogue) {
    ntt_handler_.NTTForModDown(dst, np_dst, np_non_intt, DvConstView<word>(dst),
                               src2, inv_prime_prod, src2_padding);

  } else {
    ntt_handler_.NTT(dst, np_dst, DvConstView<word>(dst), false);

    // (src - dst) * inv_prime_prod;
    std::vector<DvView<word>> dst_offset_view{
        DvView<word>(dst.data() + pad_start * degree, pad_len * degree)};
    std::vector<DvConstView<word>> dst_offset_const_view{
        DvConstView<word>(dst.data() + pad_start * degree, pad_len * degree)};
    std::vector<DvView<word>> dst_view{dst};

    elem_handler_.Neg(dst_view, np_dst, {DvConstView<word>(dst)});
    elem_handler_.Add(dst_offset_view, np_non_intt, {src2},
                      dst_offset_const_view);

    elem_handler_.MultConst(dst_view, np_dst, {DvConstView<word>(dst)},
                            inv_prime_prod);
  }
}

// explicit instantiation
template class ModSwitchHandler<uint32_t>;
template class ModSwitchHandler<uint64_t>;

}  // namespace cheddar
