#include "common/Assert.h"
#include "common/Basic.cuh"
#include "common/CommonUtils.h"
#include "common/ConstantMemory.cuh"
#include "common/PrimeUtils.h"
#include "common/PtrList.h"
#include "common/StreamContext.h"
#include "core/NTT.h"
#include "core/FusedModUp.cuh"
#include "core/ModSwitch.h"
#include "core/NTTUtils.cuh"
#include "core/FusedModDown.cuh"

namespace {
// https://artificial-mind.net/blog/2020/10/31/constexpr-for
template <int Start, int End, int Inc = 1, class Func>
constexpr void constexpr_for(Func &&func) {
  if constexpr (Start < End) {
    func(std::integral_constant<decltype(Start), Start>());
    constexpr_for<Start + Inc, End, Inc>(std::forward<Func>(func));
  }
}

// 0 = Montgomery baseline, 1 = Hybrid Shoup (compact 8192-entry table:
// 7-stage + 6/9-stage uint32_t log_degree=16 NTT/INTT; 7.6 MiB total).
int ShoupNttMode() {
  static const int mode = []() -> int {
    const char *v = std::getenv("CHEDDAR_SHOUP_NTT");
    if (!v || v[0] == '\0') return 1;
    const int m = std::atoi(v);
    return (m == 0 || m == 1) ? m : 1;
  }();
  return mode;
}

bool DeferModDownSrc2() {
  static const bool defer = []() -> bool {
    const char *v = std::getenv("CHEDDAR_MODDOWN_DEFER_SRC2");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
  }();
  return defer;
}

// 0 = stock kLogWarpBatching=4 (128 threads, 32 blocks/limb, 64B half-warp LDG/STG)
// 1 = adaptive kLogWarpBatching=5 (256 threads, 16 blocks/limb, 128B full-warp
//     coalesced LDG/STG + warp-uniform twiddles + 0 bank conflicts without swizzle)
//     when total_limbs * count >= 8 (saturates all SMs on SM_89 & SM_120)
// 2 = always kLogWarpBatching=5
int InttPhase2CoalesceMode() {
  static const int mode = []() -> int {
    const char *v = std::getenv("CHEDDAR_INTT_P2_COALESCE");
    if (!v || v[0] == '\0') return 1;
    const int m = std::atoi(v);
    return (m >= 0 && m <= 2) ? m : 1;
  }();
  return mode;
}

inline bool UseWideInttPhase2(int total_limb_planes) {
  const int mode = InttPhase2CoalesceMode();
  if (mode == 2) return true;
  if (mode == 1) {
    static const int min_planes = []() -> int {
      const char *v = std::getenv("CHEDDAR_INTT_P2_MIN_PLANES");
      if (v && v[0] != '\0') return std::atoi(v);
      int dev = 0, sms = 128;
      if (cudaGetDevice(&dev) == cudaSuccess)
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      // Wide INTT Phase 2 uses 16 blocks/limb; require >=12 planes on 188-SM
      // GPUs (192 CTAs >= 188 SMs) vs >=8 planes on <=128-SM GPUs (128 CTAs).
      return sms >= 160 ? 12 : 8;
    }();
    return total_limb_planes >= min_planes;
  }
  return false;
}
}  // namespace

namespace cheddar {
namespace kernel {

template <typename word, int log_degree>
__device__ __forceinline__ void INTTPhase1Impl(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    const word *twiddle_factors_msb, int tw_y_extra, int num_q_primes,
    const make_signed_t<word> *src_ptr, int src_extra) {
  // Shared memory initialization
  extern __shared__ char shared_mem[];
  using signed_word = make_signed_t<word>;
  signed_word *temp = reinterpret_cast<signed_word *>(shared_mem);

  // Parameters
  using Config = NTTLaunchConfig<log_degree, NTTType::INTT, Phase::Phase1>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLsbSize = Config::LsbSize();
  constexpr int kMsbSize = (1 << log_degree) / kLsbSize;
  constexpr int kOFTwiddle = Config::OFTwiddle();
  constexpr bool kUseSwiz = log_degree == 16 && kNumStages == 9 &&
                            kStageMerging == 3;
  int row_idx = threadIdx.x >> (kNumStages - kStageMerging);
  int batch_idx = threadIdx.x & ((1 << (kNumStages - kStageMerging)) - 1);
  temp += row_idx << kNumStages;

  // Indexing preparation
  int y_idx = blockIdx.y;
  word prime = basic::StreamingLoadConst(primes + y_idx);
  signed_word inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
  int tw_y_idx = y_idx;
  const signed_word *src_limb = src_ptr + (y_idx << log_degree);
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
  }
  signed_word *dst_limb = dst + (y_idx << log_degree);

  const word *w = twiddle_factors + (tw_y_idx << log_degree);
  const word *w_msb = twiddle_factors_msb + (tw_y_idx * kMsbSize);

  // Load first input
  signed_word local[kPerThreadElems];
  int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const signed_word *load_ptr = src_limb + (x_idx << kStageMerging);
  basic::VectorizedMove<signed_word, kPerThreadElems>(local, load_ptr);

  // INTT main
  int tw_idx = (1 << (log_degree - kStageMerging)) + x_idx;
  int sm_log_stride = 0;
  int sm_idx = batch_idx << kStageMerging;

  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = 0; i < num_main_iters; i++) {
    if (i == 0) {
      if constexpr (kOFTwiddle) {
        MultiRadixINTT_OT<word, kPerThreadElems, kStageMerging, kLsbSize>(
            local, tw_idx, w, w_msb, prime, inv_prime);
      } else {
        MultiRadixINTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                             prime, inv_prime);
      }
    } else {
      if constexpr (kOFTwiddle & !kExtendedOT) {
        MultiRadixINTT_OT<word, kPerThreadElems, kStageMerging, kLsbSize>(
            local, tw_idx, w, w_msb, prime, inv_prime);
      } else {
        MultiRadixINTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                             prime, inv_prime);
      }
    }

    // Store the results in shared memory and synchronize
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();

    // Adjust indices and strides for the next iteration
    if (i == num_main_iters - 1) {
      tw_idx >>= kTailStages;
      sm_log_stride += kTailStages;
    } else {
      tw_idx >>= kStageMerging;
      sm_log_stride += kStageMerging;
    }

    // Reload the data from shared memory
    sm_idx = (batch_idx & ((1 << sm_log_stride) - 1)) +
             ((batch_idx >> sm_log_stride) << (sm_log_stride + kStageMerging));
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      local[j] = temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset];
    }
  }
  MultiRadixINTTLast<word, kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                         prime, inv_prime);

  int dst_idx = batch_idx + (blockIdx.x * blockDim.x * kPerThreadElems) +
                (row_idx << kNumStages);
  for (int j = 0; j < kPerThreadElems; j++) {
    dst_limb[dst_idx + (j << (kNumStages - kStageMerging))] = local[j];
  }
}

template <typename word, int log_degree>
__global__ void INTTPhase1(make_signed_t<word> *dst, const word *primes,
                           const make_signed_t<word> *inv_primes,
                           const word *twiddle_factors,
                           const word *twiddle_factors_msb, int tw_y_extra,
                           int num_q_primes,
                           InputPtrList<make_signed_t<word>, 1> src,
                           const __grid_constant__ BatchPtrList<make_signed_t<word>> batch = {}) {
  if (batch.size > 0) {
    dst = batch.dst[blockIdx.z];
    src.ptrs_[0] = batch.src[blockIdx.z];
    src.extra_ = batch.extra;
  }
  INTTPhase1Impl<word, log_degree>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      tw_y_extra, num_q_primes, src.ptrs_[0], src.extra_);
}

template <typename word, int log_degree>
__global__ void INTTPhase1Pair(
    make_signed_t<word> *dst0, make_signed_t<word> *dst1, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    const word *twiddle_factors_msb, int tw_y_extra, int num_q_primes,
    const make_signed_t<word> *src0, const make_signed_t<word> *src1,
    int src_extra) {
  make_signed_t<word> *dst = blockIdx.z == 0 ? dst0 : dst1;
  const make_signed_t<word> *src = blockIdx.z == 0 ? src0 : src1;
  INTTPhase1Impl<word, log_degree>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      tw_y_extra, num_q_primes, src, src_extra);
}

template <typename word, int log_degree, elem_func_t<word> elem_func>
__device__ __forceinline__ void INTTPhase2Impl(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    int tw_y_extra, int num_q_primes,
    const make_signed_t<word> *src_ptr, int src_extra,
    const InputPtrList<word, 1> src_const = InputPtrList<word, 1>()) {
  // Shared memory initialization
  extern __shared__ char shared_mem[];
  using signed_word = make_signed_t<word>;
  signed_word *temp = reinterpret_cast<signed_word *>(shared_mem);

  // Parameters
  using Config = NTTLaunchConfig<log_degree, NTTType::INTT, Phase::Phase2>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLsbSize = Config::LsbSize();
  // constexpr int kMsbSize = (1 << log_degree) / kLsbSize;
  // We do not use OF-Twiddle in this phase
  // constexpr int kOFTwiddle = false;
  // We use batching
  constexpr int kLogWarpBatching = Config::LogWarpBatching();
  constexpr bool kUseSwiz = log_degree == 16 && kNumStages == 7 &&
                            kStageMerging == 4 && kLogWarpBatching == 4;

  // Indexing preparation
  // int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int y_idx = blockIdx.y;
  word prime = basic::StreamingLoadConst(primes + y_idx);
  signed_word inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
  int tw_y_idx = y_idx;
  int src_const_idx = y_idx;
  const signed_word *src_limb = src_ptr + (y_idx << log_degree);
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
    src_const_idx += src_const.extra_;
  }
  word src_const_value =
      basic::StreamingLoadConst(src_const.ptrs_[0] + src_const_idx);
  signed_word *dst_limb = dst + (y_idx << log_degree);
  const word *w = twiddle_factors + (tw_y_idx << log_degree);

  // Load first input
  signed_word local[kPerThreadElems];
  constexpr int initial_log_stride = (log_degree - kNumStages);
  int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  const signed_word *load_ptr =
      src_limb + (stage_group_idx << (initial_log_stride + kStageMerging)) +
      batch_idx + (blockIdx.x << kLogWarpBatching);
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = basic::StreamingLoad(load_ptr + (i << initial_log_stride));
  }

  int tw_idx = (1 << (kNumStages - kStageMerging)) + stage_group_idx;
  int sm_log_stride = kLogWarpBatching;
  int sm_idx =
      (threadIdx.x & ((1 << sm_log_stride) - 1)) +
      ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging));

  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = 0; i < num_main_iters; i++) {
    MultiRadixINTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                         prime, inv_prime);

    // Store the results in shared memory and synchronize
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT7(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();

    // Adjust indices and strides for the next iteration
    if (i == num_main_iters - 1) {
      tw_idx >>= kTailStages;
      sm_log_stride += kTailStages;
    } else {
      tw_idx >>= kStageMerging;
      sm_log_stride += kStageMerging;
    }

    // Reload the data from shared memory
    sm_idx =
        (threadIdx.x & ((1 << sm_log_stride) - 1)) +
        ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging));
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      local[j] = temp[kUseSwiz ? SwizNTT7(sm_offset) : sm_offset];
    }
  }
  MultiRadixINTTLast<word, kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                         prime, inv_prime);

  int dst_idx = batch_idx + (stage_group_idx << initial_log_stride) +
                (blockIdx.x << kLogWarpBatching);

  for (int j = 0; j < kPerThreadElems; j++) {
    elem_func(local[j], local[j], src_const_value, prime, inv_prime);
    dst_limb[dst_idx + (j << (log_degree - kStageMerging))] = local[j];
  }
}

template <typename word, int log_degree,
          elem_func_t<word> elem_func = NopFunc<word>>
__global__ void INTTPhase2(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    int tw_y_extra, int num_q_primes,
    InputPtrList<make_signed_t<word>, 1> src,
    const InputPtrList<word, 1> src_const = InputPtrList<word, 1>(),
    const __grid_constant__ BatchPtrList<make_signed_t<word>> batch = {}) {
  if (batch.size > 0) {
    dst = batch.dst[blockIdx.z];
    src.ptrs_[0] = batch.src[blockIdx.z];
    src.extra_ = batch.extra;
  }
  INTTPhase2Impl<word, log_degree, elem_func>(
      dst, primes, inv_primes, twiddle_factors, tw_y_extra, num_q_primes,
      src.ptrs_[0], src.extra_, src_const);
}

template <typename signed_word>
struct ModUpNTTBatch {
  static constexpr int kMaxDigits = 32;
  signed_word *dst[kMaxDigits];
  int skip_start[kMaxDigits];
  int skip_end[kMaxDigits];
  int dst_len[kMaxDigits];
  int count = 0;
};

template <typename word, int log_degree>
__device__ __forceinline__ void NTTPhase1Body(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    int tw_y_extra, int num_q_primes, int skip_start, int skip_end,
    const make_signed_t<word> *src_ptr, int src_extra,
    const InputPtrList<word, 1> src_const) {
  // Shared memory initialization
  extern __shared__ char shared_mem[];
  using signed_word = make_signed_t<word>;
  signed_word *temp = reinterpret_cast<signed_word *>(shared_mem);

  // Parameters
  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase1>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kLogWarpBatching = Config::LogWarpBatching();

  // Indexing preparation
  int y_idx = blockIdx.y;
  if (y_idx >= skip_start) {
    y_idx += (skip_end - skip_start);
  }
  word prime = basic::StreamingLoadConst(primes + y_idx);
  signed_word inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
  int tw_y_idx = y_idx;
  const signed_word *src_limb = src_ptr + (y_idx << log_degree);
  int src_const_idx = y_idx;
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
    src_const_idx += src_const.extra_;
  }
  signed_word *dst_limb = dst + (y_idx << log_degree);
  const word *w = twiddle_factors + (tw_y_idx << log_degree);

  // Load first input
  signed_word local[kPerThreadElems];
  int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  const signed_word *load_ptr = src_limb + batch_idx +
                                (blockIdx.x << kLogWarpBatching) +
                                (stage_group_idx << (log_degree - kNumStages));
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = basic::StreamingLoad<signed_word>(
        load_ptr + (i << (log_degree - kStageMerging)));
  }

  if (src_const.ptrs_[0] != nullptr) {
    const word src_const_value =
        basic::StreamingLoadConst(src_const.ptrs_[0] + src_const_idx);
    for (int i = 0; i < kPerThreadElems; i++) {
      MultConstLazy<word>(local[i], local[i], src_const_value, prime,
                          inv_prime);
    }
  }

  NTTPhase1Stages<word, log_degree, kStageMerging, kLogWarpBatching>(
      local, temp, dst_limb, w, prime, inv_prime);
}

template <typename word, int log_degree, elem_func_t<word> elem_func>
__global__ void INTTPhase2Pair(
    make_signed_t<word> *dst0, make_signed_t<word> *dst1, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    int tw_y_extra, int num_q_primes,
    const InputPtrList<word, 1> src_const) {
  make_signed_t<word> *dst = blockIdx.z == 0 ? dst0 : dst1;
  INTTPhase2Impl<word, log_degree, elem_func>(
      dst, primes, inv_primes, twiddle_factors, tw_y_extra, num_q_primes,
      dst, 0, src_const);
}

template <typename word, int log_degree>
__global__ void NTTPhase1(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    int tw_y_extra, int num_q_primes, int skip_start, int skip_end,
    InputPtrList<make_signed_t<word>, 1> src,
    const InputPtrList<word, 1> src_const = InputPtrList<word, 1>(),
    BatchPtrList<make_signed_t<word>> batch = {}) {
  if (batch.size > 0) {
    dst = batch.dst[blockIdx.z];
    src.ptrs_[0] = batch.src[blockIdx.z];
  }
  NTTPhase1Body<word, log_degree>(dst, primes, inv_primes, twiddle_factors,
                                  tw_y_extra, num_q_primes, skip_start,
                                  skip_end, src.ptrs_[0], src.extra_,
                                  src_const);
}

template <typename word, int log_degree>
__global__ void NTTPhase1ModUpDigits(
    const word *primes, const make_signed_t<word> *inv_primes,
    const word *twiddle_factors, int tw_y_extra, int num_q_primes,
    ModUpNTTBatch<make_signed_t<word>> batch,
    const InputPtrList<word, 1> src_const = InputPtrList<word, 1>()) {
  const int d = blockIdx.z;
  if (d >= batch.count || static_cast<int>(blockIdx.y) >= batch.dst_len[d])
    return;
  NTTPhase1Body<word, log_degree>(batch.dst[d], primes, inv_primes,
                                  twiddle_factors, tw_y_extra, num_q_primes,
                                  batch.skip_start[d], batch.skip_end[d],
                                  batch.dst[d], 0, src_const);
}

template <typename word, int log_degree>
__device__ __forceinline__ void NTTPhase2Body(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    const word *twiddle_factors_msb, int tw_y_extra, int num_q_primes,
    int skip_start, int skip_end, const make_signed_t<word> *src_ptr,
    int src_extra) {
  // Shared memory initialization
  extern __shared__ char shared_mem[];
  using signed_word = make_signed_t<word>;
  signed_word *temp = reinterpret_cast<signed_word *>(shared_mem);

  // Parameters
  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase2>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLsbSize = Config::LsbSize();
  constexpr int kMsbSize = (1 << log_degree) / kLsbSize;
  constexpr int kOFTwiddle = Config::OFTwiddle();
  constexpr int kLogWarpBatching = Config::LogWarpBatching();
  constexpr bool kUseSwiz = log_degree == 16 && kNumStages == 9 &&
                            kStageMerging == 3;
  int row_idx = threadIdx.x >> (kNumStages - kStageMerging);
  int batch_idx = threadIdx.x & ((1 << (kNumStages - kStageMerging)) - 1);
  temp += row_idx << kNumStages;

  // Indexing preparation
  int y_idx = blockIdx.y;
  if (y_idx >= skip_start) {
    y_idx += (skip_end - skip_start);
  }
  word prime = basic::StreamingLoadConst(primes + y_idx);
  signed_word inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
  int tw_y_idx = y_idx;
  const signed_word *src_limb = src_ptr + (y_idx << log_degree);
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
  }
  signed_word *dst_limb = dst + (y_idx << log_degree);
  const word *w = twiddle_factors + (tw_y_idx << log_degree);
  const word *w_msb = twiddle_factors_msb + (tw_y_idx * kMsbSize);

  // Load first input
  signed_word local[kPerThreadElems];
  int log_stride = kNumStages - kStageMerging;
  const signed_word *load_ptr =
      src_limb + batch_idx + (blockIdx.x << (kNumStages + kLogWarpBatching)) +
      (row_idx << kNumStages);
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = basic::StreamingLoad(load_ptr + (i << log_stride));
  }

  int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int final_tw_idx = (1 << (log_degree - kStageMerging)) + x_idx;
  int tw_idx = final_tw_idx >> (kNumStages - kStageMerging);
  int sm_log_stride = log_stride;

  // First stage
  MultiRadixNTTFirst<word, kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                         prime, inv_prime);
  for (int j = 0; j < kPerThreadElems; j++) {
    const int sm_idx = batch_idx + (j << sm_log_stride);
    temp[kUseSwiz ? SwizNTT9(sm_idx) : sm_idx] = local[j];
  }
  __syncthreads();
  sm_log_stride -= kTailStages;

  // Subsequent stages
  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = num_main_iters - 1; i >= 0; i--) {
    int sm_idx =
        ((batch_idx >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
        (batch_idx & ((1 << sm_log_stride) - 1));
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      local[j] = temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset];
    }

    int tw_idx = final_tw_idx >> (kStageMerging * i);
    if (i == 0) {
      // last phase
      if constexpr (kOFTwiddle) {
        MultiRadixNTT_OT<word, kPerThreadElems, kStageMerging, kLsbSize>(
            local, tw_idx, w, w_msb, prime, inv_prime);
      } else {
        MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                            prime, inv_prime);
      }
    } else {
      if constexpr (kOFTwiddle & !kExtendedOT) {
        MultiRadixNTT_OT<word, kPerThreadElems, kStageMerging, kLsbSize>(
            local, tw_idx, w, w_msb, prime, inv_prime);
      } else {
        MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                            prime, inv_prime);
      }
    }
    if (i == 0) break;
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();
    sm_log_stride -= kStageMerging;
  }

  // Lazy normalization
  for (int i = 0; i < kPerThreadElems; i++) {
    if (local[i] < 0) {
      local[i] += prime;
    }
  }

  signed_word *dst_ptr = dst_limb + (x_idx << kStageMerging);
  basic::VectorizedMove<signed_word, kPerThreadElems>(dst_ptr, local);
}

template <typename word, int log_degree>
__global__ void NTTPhase1Pair(
    make_signed_t<word> *dst0, make_signed_t<word> *dst1, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    int tw_y_extra, int num_q_primes, int skip_start, int skip_end,
    const make_signed_t<word> *src0, const make_signed_t<word> *src1,
    const InputPtrList<word, 1> src_const = InputPtrList<word, 1>()) {
  make_signed_t<word> *dst = blockIdx.z == 0 ? dst0 : dst1;
  const make_signed_t<word> *src = blockIdx.z == 0 ? src0 : src1;
  NTTPhase1Body<word, log_degree>(
      dst, primes, inv_primes, twiddle_factors, tw_y_extra, num_q_primes,
      skip_start, skip_end, src, 0, src_const);
}

template <typename word, int log_degree>
__global__ void NTTPhase2(make_signed_t<word> *dst, const word *primes,
                          const make_signed_t<word> *inv_primes,
                          const word *twiddle_factors,
                          const word *twiddle_factors_msb, int tw_y_extra,
                          int num_q_primes, int skip_start, int skip_end,
                          InputPtrList<make_signed_t<word>, 1> src,
                          BatchPtrList<make_signed_t<word>> batch = {}) {
  if (batch.size > 0) {
    dst = batch.dst[blockIdx.z];
    src.ptrs_[0] = batch.src[blockIdx.z];
  }
  NTTPhase2Body<word, log_degree>(dst, primes, inv_primes, twiddle_factors,
                                  twiddle_factors_msb, tw_y_extra, num_q_primes,
                                  skip_start, skip_end, src.ptrs_[0],
                                  src.extra_);
}

template <typename word, int log_degree, bool fused = false>
__global__ void NTTPhase2ModUpDigits(
    const word *primes, const make_signed_t<word> *inv_primes,
    const word *twiddle_factors, const word *twiddle_factors_msb,
    int tw_y_extra, int num_q_primes,
    ModUpNTTBatch<make_signed_t<word>> batch, const word *original = nullptr) {
  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase2>;
  const int d = blockIdx.z;
  if (d >= batch.count) return;
  const int extra_row = static_cast<int>(blockIdx.y) - batch.dst_len[d];
  if (extra_row >= 0) {
    if (fused && original != nullptr) {
      constexpr int elems = 1 << Config::StageMerging();
      const int y = batch.skip_start[d] + extra_row;
      const int offset = (y << log_degree) + (blockIdx.x * blockDim.x + threadIdx.x) * elems;
      basic::VectorizedMove<word, elems>(
          reinterpret_cast<word *>(batch.dst[d]) + offset, original + offset);
    }
    return;
  }
  // Additional complete radix groups occupy adjacent shared-memory rows.
  // Phase2Body already scales its output and twiddle indices by blockDim.x.
  const int input_offset = fused ? blockIdx.x * Config::BlockDim() *
                                     (1 << Config::StageMerging()) : 0;
  NTTPhase2Body<word, log_degree>(batch.dst[d], primes, inv_primes,
                                  twiddle_factors, twiddle_factors_msb,
                                  tw_y_extra, num_q_primes, batch.skip_start[d],
                                  batch.skip_end[d], batch.dst[d] + input_offset, 0);
}

// We can safely assume that skip_start = 0, skip_end = 0, and all extra = 0
template <typename word, int log_degree, bool vector_epilogue = false>
__device__ __forceinline__ void NTTPhase2ForModDownImpl(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    const word *twiddle_factors_msb, int src2_start, int src2_end,
    const make_signed_t<word> *src, const make_signed_t<word> *src2,
    const word *inv_p_prod, const word *src2_padding = nullptr) {
  // Shared memory initialization
  extern __shared__ char shared_mem[];
  using signed_word = make_signed_t<word>;
  signed_word *temp = reinterpret_cast<signed_word *>(shared_mem);
  signed_word *temp_orig = temp;

  // Parameters
  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase2>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLsbSize = Config::LsbSize();
  constexpr int kMsbSize = (1 << log_degree) / kLsbSize;
  constexpr int kOFTwiddle = Config::OFTwiddle();
  constexpr bool kUseSwiz = vector_epilogue && log_degree == 16 &&
                            kNumStages == 9 && kStageMerging == 3;
  int row_idx = threadIdx.x >> (kNumStages - kStageMerging);
  int batch_idx = threadIdx.x & ((1 << (kNumStages - kStageMerging)) - 1);
  temp += row_idx << kNumStages;

  // Indexing preparation
  int y_idx = blockIdx.y;
  word prime = basic::StreamingLoadConst(primes + y_idx);
  signed_word inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
  int tw_y_idx = y_idx;
  const signed_word *src_limb = src + (y_idx << log_degree);
  signed_word *dst_limb = dst + (y_idx << log_degree);
  const word *w = twiddle_factors + (tw_y_idx << log_degree);
  const word *w_msb = twiddle_factors_msb + (tw_y_idx * kMsbSize);

  alignas(16) signed_word original[kPerThreadElems]{};
  const int src2_y = y_idx - src2_start;
  const bool present = src2_y >= 0 && y_idx < src2_end;
  const int coeff = (blockIdx.x * blockDim.x + threadIdx.x) * kPerThreadElems;
  signed_word scale, padding;
  if constexpr (vector_epilogue) {
    if (present) {
      basic::VectorizedMove<signed_word, kPerThreadElems>(
          original, src2 + (src2_y << log_degree) + coeff);
    }
    scale = basic::StreamingLoadConst(inv_p_prod + y_idx);
    if (present && src2_padding)
      padding = basic::StreamingLoadConst(src2_padding + src2_y);
  }

  // Load first input
  signed_word local[kPerThreadElems];
  int log_stride = kNumStages - kStageMerging;
  const signed_word *load_ptr =
      src_limb + batch_idx + (blockIdx.x * blockDim.x * kPerThreadElems) +
      (row_idx << kNumStages);
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = basic::StreamingLoad(load_ptr + (i << log_stride));
  }

  int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int final_tw_idx = (1 << (log_degree - kStageMerging)) + x_idx;
  int tw_idx = final_tw_idx >> (kNumStages - kStageMerging);
  int sm_log_stride = log_stride;

  // First stage
  MultiRadixNTTFirst<word, kPerThreadElems, kTailStages>(local, tw_idx, w,
                                                         prime, inv_prime);
  for (int j = 0; j < kPerThreadElems; j++) {
    const int sm_idx = batch_idx + (j << sm_log_stride);
    temp[kUseSwiz ? SwizNTT9(sm_idx) : sm_idx] = local[j];
  }
  __syncthreads();
  sm_log_stride -= kTailStages;

  // Subsequent stages
  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = num_main_iters - 1; i >= 0; i--) {
    int sm_idx =
        ((batch_idx >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
        (batch_idx & ((1 << sm_log_stride) - 1));
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      local[j] = temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset];
    }

    int tw_idx = final_tw_idx >> (kStageMerging * i);
    if (i == 0) {
      if constexpr (kOFTwiddle) {
        MultiRadixNTT_OT<word, kPerThreadElems, kStageMerging, kLsbSize>(
            local, tw_idx, w, w_msb, prime, inv_prime);
      } else {
        MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                            prime, inv_prime);
      }
    } else {
      if constexpr (kOFTwiddle && !kExtendedOT) {
        MultiRadixNTT_OT<word, kPerThreadElems, kStageMerging, kLsbSize>(
            local, tw_idx, w, w_msb, prime, inv_prime);
      } else {
        MultiRadixNTT<word, kPerThreadElems, kStageMerging>(local, tw_idx, w,
                                                            prime, inv_prime);
      }
    }
    if (i == 0) break;
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();
    sm_log_stride -= kStageMerging;
  }

  // Lazy normalization
  for (int i = 0; i < kPerThreadElems; i++) {
    if (local[i] < 0) {
      local[i] += prime;
    }
  }

  // The last butterfly already owns the contiguous output vector for x_idx.
  // Fuse the epilogue before the old shared-memory redistribution.
  if constexpr (vector_epilogue) {
#pragma unroll
    for (int i = 0; i < kPerThreadElems; ++i) {
      signed_word v = original[i];
      if (present && src2_padding) {
        v = basic::detail::__mult_montgomery_lazy<word>(v, padding, prime, inv_prime);
        if (v < 0) v += prime;
      }
      v = basic::detail::__mult_montgomery_lazy<word>(v - local[i], scale, prime, inv_prime);
      local[i] = v < 0 ? v + prime : v;
    }
    basic::VectorizedMove<signed_word, kPerThreadElems>(dst_limb + coeff, local);
    return;
  }

  // SSA steps
  basic::VectorizedMove<signed_word, kPerThreadElems>(
      temp + batch_idx * kPerThreadElems, local);
  __syncthreads();

  int src2_y_index = y_idx - src2_start;
  int offset = (src2_y_index << log_degree) +
               (blockIdx.x * blockDim.x * kPerThreadElems);
  const signed_word *src2_pos = src2 + offset;
  signed_word inv_p_prod_val = basic::StreamingLoadConst(inv_p_prod + y_idx);
  signed_word *dst_pos =
      dst_limb + (blockIdx.x * blockDim.x * kPerThreadElems);

  signed_word src2_padding_val = 0;
  bool src2_exists = (src2_y_index >= 0 && y_idx < src2_end);
  if (src2_padding != nullptr && src2_exists) {
    src2_padding_val = basic::StreamingLoadConst(src2_padding + src2_y_index);
  }

  for (int i = threadIdx.x; i < blockDim.x * kPerThreadElems; i += blockDim.x) {
    signed_word res = 0;
    if (src2_exists) {
      res = src2_pos[i];
      if (src2_padding != nullptr) {
        res = basic::detail::__mult_montgomery_lazy<word>(res, src2_padding_val,
                                                          prime, inv_prime);
        if (res < 0) {
          res += prime;
        }
      }
    }
    res -= temp_orig[i];
    res = basic::detail::__mult_montgomery_lazy<word>(res, inv_p_prod_val,
                                                      prime, inv_prime);
    if (res < 0) {
      res += prime;
    }
    dst_pos[i] = res;
  }
}


template <typename word, int log_degree, bool vector_epilogue = false>
__global__ void NTTPhase2ForModDownPair(
    make_signed_t<word> *dst0, make_signed_t<word> *dst1, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    const word *twiddle_factors_msb, int src2_start, int src2_end,
    const make_signed_t<word> *src2_0, const make_signed_t<word> *src2_1,
    const word *inv_p_prod, const word *src2_padding = nullptr) {
  make_signed_t<word> *dst = blockIdx.z == 0 ? dst0 : dst1;
  const make_signed_t<word> *src2 = blockIdx.z == 0 ? src2_0 : src2_1;
  NTTPhase2ForModDownImpl<word, log_degree, vector_epilogue>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      src2_start, src2_end, dst, src2, inv_p_prod, src2_padding);
}

template <typename word, int log_degree, bool vector_epilogue = false>
__global__ void NTTPhase2ForModDown(
    make_signed_t<word> *dst, const word *primes,
    const make_signed_t<word> *inv_primes, const word *twiddle_factors,
    const word *twiddle_factors_msb, int src2_start, int src2_end,
    const make_signed_t<word> *src, const make_signed_t<word> *src2,
    const word *inv_p_prod, const word *src2_padding = nullptr,
    const __grid_constant__ BatchPtrList<make_signed_t<word>> batch = {}) {
  if (batch.size > 0) {
    dst = batch.dst[blockIdx.z];
    src = batch.src[blockIdx.z];
    src2 = batch.src2[blockIdx.z];
  }
  NTTPhase2ForModDownImpl<word, log_degree, vector_epilogue>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      src2_start, src2_end, src, src2, inv_p_prod, src2_padding);
}

// ----- 32-bit Shoup (Harvey) NTT/INTT kernels (log_degree == 16) -----

template <int log_degree, bool kHybrid>
__device__ __forceinline__ void INTTPhase1ShoupImpl(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint32_t *twiddle_factors, const uint32_t *twiddle_factors_msb,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    const uint32_t *src_ptr, int src_extra) {
  extern __shared__ char shared_mem[];
  uint32_t *temp = reinterpret_cast<uint32_t *>(shared_mem);

  using Config = NTTLaunchConfig<log_degree, NTTType::INTT, Phase::Phase1>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLsbSize = Config::LsbSize();
  constexpr int kMsbSize = (1 << log_degree) / kLsbSize;
  constexpr bool kUseSwiz =
      log_degree == 16 && kNumStages == 9 && kStageMerging == 3;
  const int row_idx = threadIdx.x >> (kNumStages - kStageMerging);
  const int batch_idx = threadIdx.x & ((1 << (kNumStages - kStageMerging)) - 1);
  temp += row_idx << kNumStages;

  const int y_idx = blockIdx.y;
  const uint32_t prime = basic::StreamingLoadConst(primes + y_idx);
  int tw_y_idx = y_idx;
  const uint32_t *src_limb = src_ptr + (y_idx << log_degree);
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
  }
  uint32_t *dst_limb = dst + (y_idx << log_degree);
  const uint2 *w_shoup = twiddle_shoup + (tw_y_idx << (log_degree - 3));

  uint32_t local[kPerThreadElems];
  const int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  basic::VectorizedMove<uint32_t, kPerThreadElems>(
      local, src_limb + (x_idx << kStageMerging));

  int tw_idx = (1 << (log_degree - kStageMerging)) + x_idx;
  int sm_log_stride = 0;
  int sm_idx = batch_idx << kStageMerging;

  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = 0; i < num_main_iters; i++) {
    if (i == 0 && kHybrid) {
      const int32_t inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
      const uint32_t *w = twiddle_factors + (tw_y_idx << log_degree);
      const uint32_t *w_msb = twiddle_factors_msb + (tw_y_idx * kMsbSize);
      int32_t slocal[kPerThreadElems];
#pragma unroll
      for (int j = 0; j < kPerThreadElems; ++j)
        slocal[j] = static_cast<int32_t>(local[j]);
      MultiRadixINTT_OT<uint32_t, kPerThreadElems, kStageMerging, kLsbSize,
                        true>(slocal, tw_idx, w, w_msb, prime, inv_prime);
#pragma unroll
      for (int j = 0; j < kPerThreadElems; ++j) {
        const uint32_t u = static_cast<uint32_t>(slocal[j]);
        local[j] = min(u, u + prime);
      }
    } else {
      MultiRadixINTTShoup<kPerThreadElems, kStageMerging>(local, tw_idx,
                                                          w_shoup, prime);
    }

    if (kUseSwiz && i == 0) {
      Transpose8x8Warp(local, threadIdx.x & 31);
      tw_idx >>= kStageMerging;
      sm_log_stride += kStageMerging;
      sm_idx = (batch_idx & ((1 << sm_log_stride) - 1)) +
               ((batch_idx >> sm_log_stride) << (sm_log_stride + kStageMerging));
      continue;
    }

#pragma unroll
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();

    if (i == num_main_iters - 1) {
      tw_idx >>= kTailStages;
      sm_log_stride += kTailStages;
    } else {
      tw_idx >>= kStageMerging;
      sm_log_stride += kStageMerging;
    }

    sm_idx = (batch_idx & ((1 << sm_log_stride) - 1)) +
             ((batch_idx >> sm_log_stride) << (sm_log_stride + kStageMerging));
#pragma unroll
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      local[j] = temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset];
    }
  }
  MultiRadixINTTLastShoup<kPerThreadElems, kTailStages>(local, tw_idx, w_shoup,
                                                        prime);

  const int dst_idx = batch_idx + (blockIdx.x * blockDim.x * kPerThreadElems) +
                      (row_idx << kNumStages);
#pragma unroll
  for (int j = 0; j < kPerThreadElems; j++) {
    dst_limb[dst_idx + (j << (kNumStages - kStageMerging))] = local[j];
  }
}

template <int log_degree, bool kHybrid>
__global__ void INTTPhase1Shoup(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint32_t *twiddle_factors, const uint32_t *twiddle_factors_msb,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    InputPtrList<int32_t, 1> src,
    const __grid_constant__ BatchPtrList<int32_t> batch = {}) {
  const uint32_t *src_ptr = reinterpret_cast<const uint32_t *>(src.ptrs_[0]);
  int src_extra = src.extra_;
  if (batch.size > 0) {
    dst = reinterpret_cast<uint32_t *>(batch.dst[blockIdx.z]);
    src_ptr = reinterpret_cast<const uint32_t *>(batch.src[blockIdx.z]);
    src_extra = batch.extra;
  }
  INTTPhase1ShoupImpl<log_degree, kHybrid>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      twiddle_shoup, tw_y_extra, num_q_primes, src_ptr, src_extra);
}

template <int log_degree, bool kHybrid>
__global__ void INTTPhase1PairShoup(
    uint32_t *dst0, uint32_t *dst1, const uint32_t *primes,
    const int32_t *inv_primes, const uint32_t *twiddle_factors,
    const uint32_t *twiddle_factors_msb, const uint2 *twiddle_shoup,
    int tw_y_extra, int num_q_primes, const uint32_t *src0,
    const uint32_t *src1, int src_extra) {
  uint32_t *dst = blockIdx.z == 0 ? dst0 : dst1;
  const uint32_t *src = blockIdx.z == 0 ? src0 : src1;
  INTTPhase1ShoupImpl<log_degree, kHybrid>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      twiddle_shoup, tw_y_extra, num_q_primes, src, src_extra);
}

template <int log_degree, elem_func_t<uint32_t> elem_func,
          int kLogWarpBatching =
              NTTLaunchConfig<log_degree, NTTType::INTT,
                              Phase::Phase2>::LogWarpBatching()>
__device__ __forceinline__ void INTTPhase2ShoupImpl(
    int32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    const uint32_t *src_ptr, int src_extra,
    const InputPtrList<uint32_t, 1> src_const = InputPtrList<uint32_t, 1>()) {
  extern __shared__ char shared_mem[];
  uint32_t *temp = reinterpret_cast<uint32_t *>(shared_mem);

  using Config = NTTLaunchConfig<log_degree, NTTType::INTT, Phase::Phase2>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr bool kUseSwiz = log_degree == 16 && kNumStages == 7 &&
                            kStageMerging == 4 && kLogWarpBatching == 4;

  const int y_idx = blockIdx.y;
  const uint32_t prime = basic::StreamingLoadConst(primes + y_idx);
  const int32_t inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
  int tw_y_idx = y_idx;
  int src_const_idx = y_idx;
  const uint32_t *src_limb = src_ptr + (y_idx << log_degree);
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
    src_const_idx += src_const.extra_;
  }
  const uint32_t src_const_value =
      basic::StreamingLoadConst(src_const.ptrs_[0] + src_const_idx);
  int32_t *dst_limb = dst + (y_idx << log_degree);
  const uint2 *w_shoup = twiddle_shoup + (tw_y_idx << (log_degree - 3));

  uint32_t local[kPerThreadElems];
  constexpr int initial_log_stride = (log_degree - kNumStages);
  const int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  const int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  const uint32_t *load_ptr =
      src_limb + (stage_group_idx << (initial_log_stride + kStageMerging)) +
      batch_idx + (blockIdx.x << kLogWarpBatching);
#pragma unroll
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = load_ptr[i << initial_log_stride];
  }

  int tw_idx = (1 << (kNumStages - kStageMerging)) + stage_group_idx;
  int sm_log_stride = kLogWarpBatching;
  int sm_idx =
      (threadIdx.x & ((1 << sm_log_stride) - 1)) +
      ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging));

  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = 0; i < num_main_iters; i++) {
    MultiRadixINTTShoup<kPerThreadElems, kStageMerging>(local, tw_idx, w_shoup,
                                                        prime);
#pragma unroll
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT7(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();

    if (i == num_main_iters - 1) {
      tw_idx >>= kTailStages;
      sm_log_stride += kTailStages;
    } else {
      tw_idx >>= kStageMerging;
      sm_log_stride += kStageMerging;
    }

    sm_idx =
        (threadIdx.x & ((1 << sm_log_stride) - 1)) +
        ((threadIdx.x >> sm_log_stride) << (sm_log_stride + kStageMerging));
#pragma unroll
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      local[j] = temp[kUseSwiz ? SwizNTT7(sm_offset) : sm_offset];
    }
  }
  MultiRadixINTTLastShoup<kPerThreadElems, kTailStages>(local, tw_idx, w_shoup,
                                                        prime);

  const int dst_idx = batch_idx + (stage_group_idx << initial_log_stride) +
                      (blockIdx.x << kLogWarpBatching);
#pragma unroll
  for (int j = 0; j < kPerThreadElems; j++) {
    int32_t out = static_cast<int32_t>(local[j]);
    elem_func(out, out, src_const_value, prime, inv_prime);
    dst_limb[dst_idx + (j << (log_degree - kStageMerging))] = out;
  }
}

template <int log_degree, elem_func_t<uint32_t> elem_func = NopFunc<uint32_t>,
          int kLogWarpBatching =
              NTTLaunchConfig<log_degree, NTTType::INTT,
                              Phase::Phase2>::LogWarpBatching()>
__global__ void INTTPhase2Shoup(
    int32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    InputPtrList<int32_t, 1> src,
    const InputPtrList<uint32_t, 1> src_const = InputPtrList<uint32_t, 1>(),
    const __grid_constant__ BatchPtrList<int32_t> batch = {}) {
  const uint32_t *src_ptr = reinterpret_cast<const uint32_t *>(src.ptrs_[0]);
  int src_extra = src.extra_;
  if (batch.size > 0) {
    dst = batch.dst[blockIdx.z];
    src_ptr = reinterpret_cast<const uint32_t *>(batch.src[blockIdx.z]);
    src_extra = batch.extra;
  }
  INTTPhase2ShoupImpl<log_degree, elem_func, kLogWarpBatching>(
      dst, primes, inv_primes, twiddle_shoup, tw_y_extra, num_q_primes,
      src_ptr, src_extra, src_const);
}

template <int log_degree, elem_func_t<uint32_t> elem_func,
          int kLogWarpBatching =
              NTTLaunchConfig<log_degree, NTTType::INTT,
                              Phase::Phase2>::LogWarpBatching()>
__global__ void INTTPhase2PairShoup(
    int32_t *dst0, int32_t *dst1, const uint32_t *primes,
    const int32_t *inv_primes, const uint2 *twiddle_shoup, int tw_y_extra,
    int num_q_primes, const InputPtrList<uint32_t, 1> src_const) {
  int32_t *dst = blockIdx.z == 0 ? dst0 : dst1;
  INTTPhase2ShoupImpl<log_degree, elem_func, kLogWarpBatching>(
      dst, primes, inv_primes, twiddle_shoup, tw_y_extra, num_q_primes,
      reinterpret_cast<const uint32_t *>(dst), 0, src_const);
}

template <int log_degree>
__device__ __forceinline__ void NTTPhase1ShoupBody(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    int skip_start, int skip_end, const uint32_t *src_ptr, int src_extra,
    const InputPtrList<uint32_t, 1> src_const) {
  extern __shared__ char shared_mem[];
  uint32_t *temp = reinterpret_cast<uint32_t *>(shared_mem);

  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase1>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kLogWarpBatching = Config::LogWarpBatching();

  int y_idx = blockIdx.y;
  if (y_idx >= skip_start) {
    y_idx += (skip_end - skip_start);
  }
  const uint32_t prime = basic::StreamingLoadConst(primes + y_idx);
  int tw_y_idx = y_idx;
  const uint32_t *src_limb = src_ptr + (y_idx << log_degree);
  int src_const_idx = y_idx;
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
    src_const_idx += src_const.extra_;
  }
  uint32_t *dst_limb = dst + (y_idx << log_degree);
  const uint2 *w_shoup = twiddle_shoup + (tw_y_idx << (log_degree - 3));

  uint32_t local[kPerThreadElems];
  const int stage_group_idx = threadIdx.x >> kLogWarpBatching;
  const int batch_idx = threadIdx.x & ((1 << kLogWarpBatching) - 1);
  const uint32_t *load_ptr = src_limb + batch_idx +
                             (blockIdx.x << kLogWarpBatching) +
                             (stage_group_idx << (log_degree - kNumStages));
#pragma unroll
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = basic::StreamingLoad<uint32_t>(
        load_ptr + (i << (log_degree - kStageMerging)));
  }

  if (src_const.ptrs_[0] != nullptr) {
    const int32_t inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
    const uint32_t src_const_value =
        basic::StreamingLoadConst(src_const.ptrs_[0] + src_const_idx);
#pragma unroll
    for (int i = 0; i < kPerThreadElems; i++) {
      local[i] =
          basic::MultMontgomery(local[i], src_const_value, prime, inv_prime);
    }
  }

  NTTPhase1StagesShoup<log_degree, kStageMerging, kLogWarpBatching>(
      local, temp, dst_limb, w_shoup, prime);
}

template <int log_degree>
__global__ void NTTPhase1Shoup(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    int skip_start, int skip_end, InputPtrList<int32_t, 1> src,
    const InputPtrList<uint32_t, 1> src_const = InputPtrList<uint32_t, 1>(),
    BatchPtrList<int32_t> batch = {}) {
  const uint32_t *src_ptr = reinterpret_cast<const uint32_t *>(src.ptrs_[0]);
  if (batch.size > 0) {
    dst = reinterpret_cast<uint32_t *>(batch.dst[blockIdx.z]);
    src_ptr = reinterpret_cast<const uint32_t *>(batch.src[blockIdx.z]);
  }
  NTTPhase1ShoupBody<log_degree>(dst, primes, inv_primes, twiddle_shoup,
                                 tw_y_extra, num_q_primes, skip_start, skip_end,
                                 src_ptr, src.extra_, src_const);
}

template <int log_degree>
__global__ void NTTPhase1PairShoup(
    uint32_t *dst0, uint32_t *dst1, const uint32_t *primes,
    const int32_t *inv_primes, const uint2 *twiddle_shoup, int tw_y_extra,
    int num_q_primes, int skip_start, int skip_end, const uint32_t *src0,
    const uint32_t *src1,
    const InputPtrList<uint32_t, 1> src_const = InputPtrList<uint32_t, 1>()) {
  uint32_t *dst = blockIdx.z == 0 ? dst0 : dst1;
  const uint32_t *src = blockIdx.z == 0 ? src0 : src1;
  NTTPhase1ShoupBody<log_degree>(dst, primes, inv_primes, twiddle_shoup,
                                 tw_y_extra, num_q_primes, skip_start, skip_end,
                                 src, 0, src_const);
}

template <int log_degree>
__global__ void NTTPhase1ModUpDigitsShoup(
    const uint32_t *primes, const int32_t *inv_primes,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    ModUpNTTBatch<int32_t> batch,
    const InputPtrList<uint32_t, 1> src_const = InputPtrList<uint32_t, 1>()) {
  const int d = blockIdx.z;
  if (d >= batch.count || static_cast<int>(blockIdx.y) >= batch.dst_len[d])
    return;
  uint32_t *ptr = reinterpret_cast<uint32_t *>(batch.dst[d]);
  NTTPhase1ShoupBody<log_degree>(ptr, primes, inv_primes, twiddle_shoup,
                                 tw_y_extra, num_q_primes, batch.skip_start[d],
                                 batch.skip_end[d], ptr, 0, src_const);
}

template <int log_degree, bool kHybrid>
__device__ __forceinline__ void NTTPhase2ShoupBody(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint32_t *twiddle_factors, const uint32_t *twiddle_factors_msb,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    int skip_start, int skip_end, const uint32_t *src_ptr, int src_extra) {
  extern __shared__ char shared_mem[];
  uint32_t *temp = reinterpret_cast<uint32_t *>(shared_mem);

  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase2>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLsbSize = Config::LsbSize();
  constexpr int kMsbSize = (1 << log_degree) / kLsbSize;
  constexpr int kLogWarpBatching = Config::LogWarpBatching();
  constexpr bool kUseSwiz =
      log_degree == 16 && kNumStages == 9 && kStageMerging == 3;
  const int row_idx = threadIdx.x >> (kNumStages - kStageMerging);
  const int batch_idx = threadIdx.x & ((1 << (kNumStages - kStageMerging)) - 1);
  temp += row_idx << kNumStages;

  int y_idx = blockIdx.y;
  if (y_idx >= skip_start) {
    y_idx += (skip_end - skip_start);
  }
  const uint32_t prime = basic::StreamingLoadConst(primes + y_idx);
  int tw_y_idx = y_idx;
  const uint32_t *src_limb = src_ptr + (y_idx << log_degree);
  if (y_idx >= num_q_primes) {
    tw_y_idx += tw_y_extra;
    src_limb += src_extra;
  }
  uint32_t *dst_limb = dst + (y_idx << log_degree);
  const uint2 *w_shoup = twiddle_shoup + (tw_y_idx << (log_degree - 3));

  uint32_t local[kPerThreadElems];
  constexpr int log_stride = kNumStages - kStageMerging;
  const uint32_t *load_ptr =
      src_limb + batch_idx + (blockIdx.x << (kNumStages + kLogWarpBatching)) +
      (row_idx << kNumStages);
#pragma unroll
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = load_ptr[i << log_stride];
  }

  const int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int final_tw_idx = (1 << (log_degree - kStageMerging)) + x_idx;
  int tw_idx = final_tw_idx >> (kNumStages - kStageMerging);
  int sm_log_stride = log_stride;

  MultiRadixNTTFirstShoup<kPerThreadElems, kTailStages>(local, tw_idx, w_shoup,
                                                        prime);
#pragma unroll
  for (int j = 0; j < kPerThreadElems; j++) {
    const int sm_idx = batch_idx + (j << sm_log_stride);
    temp[kUseSwiz ? SwizNTT9(sm_idx) : sm_idx] = local[j];
  }
  __syncthreads();
  sm_log_stride -= kTailStages;

  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = num_main_iters - 1; i >= 0; i--) {
    const int sm_idx =
        ((batch_idx >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
        (batch_idx & ((1 << sm_log_stride) - 1));
    if (!(kUseSwiz && i == 0)) {
#pragma unroll
      for (int j = 0; j < kPerThreadElems; j++) {
        const int sm_offset = sm_idx + (j << sm_log_stride);
        local[j] = temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset];
      }
    }

    const int stage_tw_idx = final_tw_idx >> (kStageMerging * i);
    if (i == 0 && kHybrid) {
      const int32_t inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
      const uint32_t *w = twiddle_factors + (tw_y_idx << log_degree);
      const uint32_t *w_msb = twiddle_factors_msb + (tw_y_idx * kMsbSize);
      int32_t slocal[kPerThreadElems];
#pragma unroll
      for (int j = 0; j < kPerThreadElems; ++j)
        slocal[j] = static_cast<int32_t>(local[j]);
      MultiRadixNTT_OT<uint32_t, kPerThreadElems, kStageMerging, kLsbSize,
                       true>(slocal, stage_tw_idx, w, w_msb, prime, inv_prime);
#pragma unroll
      for (int j = 0; j < kPerThreadElems; ++j) {
        const uint32_t u = static_cast<uint32_t>(slocal[j]);
        local[j] = min(u, u + prime);
      }
      break;
    } else {
      MultiRadixNTTShoup<kPerThreadElems, kStageMerging>(local, stage_tw_idx,
                                                         w_shoup, prime);
    }
    if (i == 0) break;
    if (kUseSwiz && i == 1) {
      Transpose8x8Warp(local, threadIdx.x & 31);
      sm_log_stride -= kStageMerging;
      continue;
    }
#pragma unroll
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();
    sm_log_stride -= kStageMerging;
  }

  uint32_t *dst_ptr = dst_limb + (x_idx << kStageMerging);
  basic::VectorizedMove<uint32_t, kPerThreadElems>(dst_ptr, local);
}

template <int log_degree, bool kHybrid>
__global__ void NTTPhase2Shoup(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint32_t *twiddle_factors, const uint32_t *twiddle_factors_msb,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    int skip_start, int skip_end, InputPtrList<int32_t, 1> src,
    BatchPtrList<int32_t> batch = {}) {
  const uint32_t *src_ptr = reinterpret_cast<const uint32_t *>(src.ptrs_[0]);
  if (batch.size > 0) {
    dst = reinterpret_cast<uint32_t *>(batch.dst[blockIdx.z]);
    src_ptr = reinterpret_cast<const uint32_t *>(batch.src[blockIdx.z]);
  }
  NTTPhase2ShoupBody<log_degree, kHybrid>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      twiddle_shoup, tw_y_extra, num_q_primes, skip_start, skip_end, src_ptr,
      src.extra_);
}

template <int log_degree, bool fused, bool kHybrid>
__global__ void NTTPhase2ModUpDigitsShoup(
    const uint32_t *primes, const int32_t *inv_primes,
    const uint32_t *twiddle_factors, const uint32_t *twiddle_factors_msb,
    const uint2 *twiddle_shoup, int tw_y_extra, int num_q_primes,
    const __grid_constant__ ModUpNTTBatch<int32_t> batch,
    const uint32_t *original = nullptr) {
  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase2>;
  const int d = blockIdx.z;
  if (d >= batch.count) return;
  const int extra_row = static_cast<int>(blockIdx.y) - batch.dst_len[d];
  if (extra_row >= 0) {
    if (fused && original != nullptr) {
      constexpr int elems = 1 << Config::StageMerging();
      const int y = batch.skip_start[d] + extra_row;
      const int offset =
          (y << log_degree) + (blockIdx.x * blockDim.x + threadIdx.x) * elems;
      basic::VectorizedMove<uint32_t, elems>(
          reinterpret_cast<uint32_t *>(batch.dst[d]) + offset,
          original + offset);
    }
    return;
  }
  const int input_offset =
      fused ? blockIdx.x * Config::BlockDim() * (1 << Config::StageMerging())
            : 0;
  uint32_t *dst_d = reinterpret_cast<uint32_t *>(batch.dst[d]);
  NTTPhase2ShoupBody<log_degree, kHybrid>(
      dst_d, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      twiddle_shoup, tw_y_extra, num_q_primes, batch.skip_start[d],
      batch.skip_end[d], dst_d + input_offset, 0);
}

template <int log_degree, bool kHybrid, bool kDeferSrc2>
__device__ __forceinline__ void NTTPhase2ForModDownShoupImpl(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint32_t *twiddle_factors, const uint32_t *twiddle_factors_msb,
    const uint2 *twiddle_shoup, int src2_start, int src2_end,
    const uint32_t *src, const uint32_t *src2, const uint32_t *inv_p_prod,
    const uint32_t *src2_padding = nullptr) {
  extern __shared__ char shared_mem[];
  uint32_t *temp = reinterpret_cast<uint32_t *>(shared_mem);

  using Config = NTTLaunchConfig<log_degree, NTTType::NTT, Phase::Phase2>;
  constexpr int kNumStages = Config::RadixStages();
  constexpr int kStageMerging = Config::StageMerging();
  constexpr int kPerThreadElems = 1 << kStageMerging;
  constexpr int kTailStages = (kNumStages - 1) % kStageMerging + 1;
  constexpr int kLsbSize = Config::LsbSize();
  constexpr int kMsbSize = (1 << log_degree) / kLsbSize;
  constexpr bool kUseSwiz =
      log_degree == 16 && kNumStages == 9 && kStageMerging == 3;
  const int row_idx = threadIdx.x >> (kNumStages - kStageMerging);
  const int batch_idx = threadIdx.x & ((1 << (kNumStages - kStageMerging)) - 1);
  temp += row_idx << kNumStages;

  const int y_idx = blockIdx.y;
  const uint32_t prime = basic::StreamingLoadConst(primes + y_idx);
  const int32_t inv_prime = basic::StreamingLoadConst(inv_primes + y_idx);
  const uint32_t *src_limb = src + (y_idx << log_degree);
  uint32_t *dst_limb = dst + (y_idx << log_degree);
  const uint2 *w_shoup = twiddle_shoup + (y_idx << (log_degree - 3));

  const int src2_y = y_idx - src2_start;
  const bool present = src2_y >= 0 && y_idx < src2_end;
  const int coeff = (blockIdx.x * blockDim.x + threadIdx.x) * kPerThreadElems;
  alignas(16) uint32_t original[kPerThreadElems]{};
  int32_t scale = 0, padding = 0;
  if constexpr (!kDeferSrc2) {
    if (present) {
      basic::VectorizedMove<uint32_t, kPerThreadElems>(
          original, src2 + (src2_y << log_degree) + coeff);
    }
    scale = static_cast<int32_t>(basic::StreamingLoadConst(inv_p_prod + y_idx));
    if (present && src2_padding) {
      padding = static_cast<int32_t>(
          basic::StreamingLoadConst(src2_padding + src2_y));
    }
  }

  uint32_t local[kPerThreadElems];
  constexpr int log_stride = kNumStages - kStageMerging;
  const uint32_t *load_ptr =
      src_limb + batch_idx + (blockIdx.x * blockDim.x * kPerThreadElems) +
      (row_idx << kNumStages);
#pragma unroll
  for (int i = 0; i < kPerThreadElems; i++) {
    local[i] = load_ptr[i << log_stride];
  }

  const int x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int final_tw_idx = (1 << (log_degree - kStageMerging)) + x_idx;
  int tw_idx = final_tw_idx >> (kNumStages - kStageMerging);
  int sm_log_stride = log_stride;

  MultiRadixNTTFirstShoup<kPerThreadElems, kTailStages>(local, tw_idx, w_shoup,
                                                        prime);
#pragma unroll
  for (int j = 0; j < kPerThreadElems; j++) {
    const int sm_idx = batch_idx + (j << sm_log_stride);
    temp[kUseSwiz ? SwizNTT9(sm_idx) : sm_idx] = local[j];
  }
  __syncthreads();
  sm_log_stride -= kTailStages;

  constexpr int num_main_iters = (kNumStages - kTailStages) / kStageMerging;
#pragma unroll
  for (int i = num_main_iters - 1; i >= 0; i--) {
    const int sm_idx =
        ((batch_idx >> sm_log_stride) << (sm_log_stride + kStageMerging)) +
        (batch_idx & ((1 << sm_log_stride) - 1));
    if (!(kUseSwiz && i == 0)) {
#pragma unroll
      for (int j = 0; j < kPerThreadElems; j++) {
        const int sm_offset = sm_idx + (j << sm_log_stride);
        local[j] = temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset];
      }
    }

    const int stage_tw_idx = final_tw_idx >> (kStageMerging * i);
    if (i == 0 && kHybrid) {
      const uint32_t *w = twiddle_factors + (y_idx << log_degree);
      const uint32_t *w_msb = twiddle_factors_msb + (y_idx * kMsbSize);
      int32_t slocal[kPerThreadElems];
#pragma unroll
      for (int j = 0; j < kPerThreadElems; ++j)
        slocal[j] = static_cast<int32_t>(local[j]);
      MultiRadixNTT_OT<uint32_t, kPerThreadElems, kStageMerging, kLsbSize,
                       true>(slocal, stage_tw_idx, w, w_msb, prime, inv_prime);
#pragma unroll
      for (int j = 0; j < kPerThreadElems; ++j) {
        const uint32_t u = static_cast<uint32_t>(slocal[j]);
        local[j] = min(u, u + prime);
      }
      break;
    } else {
      MultiRadixNTTShoup<kPerThreadElems, kStageMerging>(local, stage_tw_idx,
                                                         w_shoup, prime);
    }
    if (i == 0) break;
    if (kUseSwiz && i == 1) {
      Transpose8x8Warp(local, threadIdx.x & 31);
      sm_log_stride -= kStageMerging;
      continue;
    }
#pragma unroll
    for (int j = 0; j < kPerThreadElems; j++) {
      const int sm_offset = sm_idx + (j << sm_log_stride);
      temp[kUseSwiz ? SwizNTT9(sm_offset) : sm_offset] = local[j];
    }
    __syncthreads();
    sm_log_stride -= kStageMerging;
  }

  if constexpr (kDeferSrc2) {
    if (present) {
      basic::VectorizedMove<uint32_t, kPerThreadElems>(
          original, src2 + (src2_y << log_degree) + coeff);
    }
    scale = static_cast<int32_t>(basic::StreamingLoadConst(inv_p_prod + y_idx));
    if (present && src2_padding) {
      padding = static_cast<int32_t>(
          basic::StreamingLoadConst(src2_padding + src2_y));
    }
  }

  if (present && src2_padding) {
#pragma unroll
    for (int i = 0; i < kPerThreadElems; ++i) {
      int32_t v = basic::detail::__mult_montgomery_lazy<uint32_t>(
          static_cast<int32_t>(original[i]), padding, prime, inv_prime);
      uint32_t u = static_cast<uint32_t>(v);
      u = min(u, u + prime);
      v = basic::detail::__mult_montgomery_lazy<uint32_t>(
          static_cast<int32_t>(u) - static_cast<int32_t>(local[i]), scale,
          prime, inv_prime);
      const uint32_t r = static_cast<uint32_t>(v);
      local[i] = min(r, r + prime);
    }
  } else {
#pragma unroll
    for (int i = 0; i < kPerThreadElems; ++i) {
      const int32_t v = basic::detail::__mult_montgomery_lazy<uint32_t>(
          static_cast<int32_t>(original[i]) - static_cast<int32_t>(local[i]),
          scale, prime, inv_prime);
      const uint32_t r = static_cast<uint32_t>(v);
      local[i] = min(r, r + prime);
    }
  }
  basic::VectorizedMove<uint32_t, kPerThreadElems>(dst_limb + coeff, local);
}

template <int log_degree, bool kHybrid, bool kDeferSrc2>
__global__ void NTTPhase2ForModDownPairShoup(
    uint32_t *dst0, uint32_t *dst1, const uint32_t *primes,
    const int32_t *inv_primes, const uint32_t *twiddle_factors,
    const uint32_t *twiddle_factors_msb, const uint2 *twiddle_shoup,
    int src2_start, int src2_end, const uint32_t *src2_0,
    const uint32_t *src2_1, const uint32_t *inv_p_prod,
    const uint32_t *src2_padding = nullptr) {
  uint32_t *dst = blockIdx.z == 0 ? dst0 : dst1;
  const uint32_t *src2 = blockIdx.z == 0 ? src2_0 : src2_1;
  NTTPhase2ForModDownShoupImpl<log_degree, kHybrid, kDeferSrc2>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      twiddle_shoup, src2_start, src2_end, dst, src2, inv_p_prod, src2_padding);
}

template <int log_degree, bool kHybrid, bool kDeferSrc2>
__global__ void NTTPhase2ForModDownShoup(
    uint32_t *dst, const uint32_t *primes, const int32_t *inv_primes,
    const uint32_t *twiddle_factors, const uint32_t *twiddle_factors_msb,
    const uint2 *twiddle_shoup, int src2_start, int src2_end,
    const uint32_t *src, const uint32_t *src2, const uint32_t *inv_p_prod,
    const uint32_t *src2_padding = nullptr,
    const __grid_constant__ BatchPtrList<int32_t> batch = {}) {
  if (batch.size > 0) {
    dst = reinterpret_cast<uint32_t *>(batch.dst[blockIdx.z]);
    src = reinterpret_cast<const uint32_t *>(batch.src[blockIdx.z]);
    src2 = reinterpret_cast<const uint32_t *>(batch.src2[blockIdx.z]);
  }
  NTTPhase2ForModDownShoupImpl<log_degree, kHybrid, kDeferSrc2>(
      dst, primes, inv_primes, twiddle_factors, twiddle_factors_msb,
      twiddle_shoup, src2_start, src2_end, src, src2, inv_p_prod, src2_padding);
}

}  // namespace kernel

// ----- template for each functions ------
template <typename word>
void NTTHandler<word>::NTT(DvView<word> &dst, const NPInfo &np,
                           const DvConstView<word> &src,
                           bool montgomery_conversion /*= false*/) const {
  using signed_word = make_signed_t<word>;
  int log_degree = param_.log_degree_;
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int num_total_primes = np.GetNumTotal();
  AssertTrue(dst.TotalSize() == num_total_primes * param_.degree_,
             "NTT: Invalid dst size");

  const word *primes = param_.GetPrimesPtr(np);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np);
  int ter_left = param_.GetMaxNumTer() - np.num_ter_;
  int main_left = param_.GetMaxNumMain() - np.num_main_;

  // unsafe conversion
  auto dst_ptr = reinterpret_cast<signed_word *>(dst.data());
  auto src_ptr = reinterpret_cast<const signed_word *>(src.data());
  InputPtrList<signed_word, 1> src_ptr_list;
  src_ptr_list.ptrs_[0] = src_ptr;
  src_ptr_list.extra_ = src.QSize() - q_size;

  const word *tw_ptr = twiddle_factors_.data() + ter_left * param_.degree_;
  const word *tw_msb_ptr =
      twiddle_factors_msb_.data() + ter_left * GetMsbSize();
  const int shoup_mode =
      (std::is_same_v<word, uint32_t> && log_degree == 16) ? ShoupNttMode() : 0;
  const uint2 *tw_shoup_ptr =
      shoup_mode > 0
          ? reinterpret_cast<const uint2 *>(twiddle_factors_shoup_.data()) +
                ter_left * (param_.degree_ >> 3)
          : nullptr;

  // Phase 1
  const cudaStream_t stream = ActiveStream();
  int block_dim = GetBlockDim(NTTType::NTT, Phase::Phase1);
  int stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase1);
  dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                num_total_primes);
  int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
      if (shoup_mode > 0) {
        if (montgomery_conversion) {
          InputPtrList<word, 1> src_const_ptr_list;
          src_const_ptr_list.ptrs_[0] = montgomery_converter_.data() + ter_left;
          src_const_ptr_list.extra_ = main_left;
          kernel::NTTPhase1Shoup<j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
              reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
              tw_shoup_ptr, main_left, num_q_primes, 0, 0, src_ptr_list,
              src_const_ptr_list);
        } else {
          kernel::NTTPhase1Shoup<j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
              reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
              tw_shoup_ptr, main_left, num_q_primes, 0, 0, src_ptr_list);
        }
        return;
      }
    }
    if (montgomery_conversion) {
      InputPtrList<word, 1> src_const_ptr_list;
      src_const_ptr_list.ptrs_[0] = montgomery_converter_.data() + ter_left;
      src_const_ptr_list.extra_ = main_left;
      kernel::NTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes, 0, 0,
          src_ptr_list, src_const_ptr_list);
    } else {
      kernel::NTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes, 0, 0,
          src_ptr_list);
    }
  });

  src_ptr_list.ptrs_[0] = dst_ptr;
  src_ptr_list.extra_ = 0;

  // Phase 2
  block_dim = GetBlockDim(NTTType::NTT, Phase::Phase2);
  stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase2);
  grid_dim =
      dim3(param_.degree_ / (1 << stage_merging) / block_dim, num_total_primes);
  shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
      if (shoup_mode == 2) {
        kernel::NTTPhase2Shoup<j, false>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
                tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left, num_q_primes, 0, 0,
                src_ptr_list);
        return;
      } else if (shoup_mode == 1) {
        kernel::NTTPhase2Shoup<j, true>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
                tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left, num_q_primes, 0, 0,
                src_ptr_list);
        return;
      }
    }
    kernel::NTTPhase2<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
        dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, main_left,
        num_q_primes, 0, 0, src_ptr_list);
  });
}

template <typename word>
void NTTHandler<word>::INTT(DvView<word> &dst, const NPInfo &np,
                            const DvConstView<word> &src,
                            bool montgomery_conversion /*= true*/) const {
  using signed_word = make_signed_t<word>;
  int log_degree = param_.log_degree_;
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int num_total_primes = np.GetNumTotal();
  AssertTrue(dst.TotalSize() == num_total_primes * param_.degree_,
             "INTT: Invalid dst size");

  const word *primes = param_.GetPrimesPtr(np);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np);
  int ter_left = param_.GetMaxNumTer() - np.num_ter_;
  int main_left = param_.GetMaxNumMain() - np.num_main_;

  // unsafe conversion
  auto dst_ptr = reinterpret_cast<signed_word *>(dst.data());
  auto src_ptr = reinterpret_cast<const signed_word *>(src.data());
  InputPtrList<signed_word, 1> src_ptr_list;
  src_ptr_list.ptrs_[0] = src_ptr;
  src_ptr_list.extra_ = src.QSize() - q_size;

  const word *tw_ptr = inv_twiddle_factors_.data() + ter_left * param_.degree_;
  const word *tw_msb_ptr =
      inv_twiddle_factors_msb_.data() + ter_left * GetMsbSize();
  const int shoup_mode =
      (std::is_same_v<word, uint32_t> && log_degree == 16) ? ShoupNttMode() : 0;
  const uint2 *tw_shoup_ptr =
      shoup_mode > 0
          ? reinterpret_cast<const uint2 *>(inv_twiddle_factors_shoup_.data()) +
                ter_left * (param_.degree_ >> 3)
          : nullptr;

  // Phase 1
  const cudaStream_t stream = ActiveStream();
  int block_dim = GetBlockDim(NTTType::INTT, Phase::Phase1);
  if (log_degree == 16 && block_dim == 64 &&
      std::is_same_v<word, uint32_t> && FusedModDownEnabled()) {
    block_dim = 128;
  }
  int stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase1);
  dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                num_total_primes);
  int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
      if (shoup_mode == 2) {
        kernel::INTTPhase1Shoup<j, false>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
                tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left, num_q_primes,
                src_ptr_list);
        return;
      } else if (shoup_mode == 1) {
        kernel::INTTPhase1Shoup<j, true>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
                tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left, num_q_primes,
                src_ptr_list);
        return;
      }
    }
    kernel::INTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
        dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, main_left,
        num_q_primes, src_ptr_list);
  });

  src_ptr_list.ptrs_[0] = dst_ptr;
  src_ptr_list.extra_ = 0;

  // Preparing src_const
  InputPtrList<word, 1> src_const_ptr_list;
  if (montgomery_conversion) {
    src_const_ptr_list.ptrs_[0] = inv_degree_.data() + ter_left;
  } else {
    src_const_ptr_list.ptrs_[0] = inv_degree_mont_.data() + ter_left;
  }
  src_const_ptr_list.extra_ = main_left;

  // Phase 2
  block_dim = GetBlockDim(NTTType::INTT, Phase::Phase2);
  stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase2);
  grid_dim =
      dim3(param_.degree_ / (1 << stage_merging) / block_dim, num_total_primes);
  shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
      if (shoup_mode > 0) {
        using P2Cfg = NTTLaunchConfig<16, NTTType::INTT, Phase::Phase2>;
        if constexpr (P2Cfg::LogWarpBatching() == 4 &&
                      P2Cfg::StageMerging() == 4) {
          if (UseWideInttPhase2(num_total_primes)) {
            const int w_bd = block_dim << 1;
            const dim3 w_gd(param_.degree_ / (1 << stage_merging) / w_bd,
                            num_total_primes);
            const int w_sm = w_bd * (1 << stage_merging) * sizeof(word);
            kernel::INTTPhase2Shoup<j, kernel::MultConst<uint32_t>, 5>
                <<<w_gd, w_bd, w_sm, stream>>>(
                    dst_ptr, primes, inv_primes, tw_shoup_ptr, main_left,
                    num_q_primes, src_ptr_list, src_const_ptr_list);
            return;
          }
        }
        kernel::INTTPhase2Shoup<j, kernel::MultConst<uint32_t>>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                dst_ptr, primes, inv_primes, tw_shoup_ptr, main_left,
                num_q_primes, src_ptr_list, src_const_ptr_list);
        return;
      }
    }
    kernel::INTTPhase2<word, j, kernel::MultConst<word>>
        <<<grid_dim, block_dim, shared_mem_size, stream>>>(
            dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes,
            src_ptr_list, src_const_ptr_list);
  });
}

template <typename word>
void NTTHandler<word>::INTTAndMultConst(DvView<word> &dst, const NPInfo &np,
                                        const DvConstView<word> &src,
                                        const DvConstView<word> &src_const,
                                        bool normalize /*= false*/) const {
  INTTAndMultConst(dst, np, src, src_const, normalize, 0, np.GetNumTotal());
}

template <typename word>
void NTTHandler<word>::INTTAndMultConst(DvView<word> &dst, const NPInfo &np,
                                        const DvConstView<word> &src,
                                        const DvConstView<word> &src_const,
                                        bool normalize, int prime_start,
                                        int prime_end) const {
  using signed_word = make_signed_t<word>;
  int log_degree = param_.log_degree_;
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int num_total_primes = np.GetNumTotal();
  AssertTrue(dst.TotalSize() == num_total_primes * param_.degree_,
             "INTTForModUp: Invalid dst size");
  AssertTrue(prime_start >= 0 && prime_start <= prime_end &&
                 prime_end <= num_total_primes,
             "INTTAndMultConst: Invalid prime range");
  if (prime_start == prime_end) return;
  const bool full_range = (prime_start == 0 && prime_end == num_total_primes);
  AssertTrue(full_range || np.num_aux_ == 0,
             "INTTAndMultConst: partial prime range requires num_aux == 0");

  const int slice_primes = prime_end - prime_start;
  const word *primes = param_.GetPrimesPtr(np) + prime_start;
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np) + prime_start;
  int ter_left = param_.GetMaxNumTer() - np.num_ter_ + prime_start;
  int main_left = param_.GetMaxNumMain() - np.num_main_;
  int eff_num_q = full_range ? num_q_primes : slice_primes;
  // unsafe conversion
  auto dst_ptr = reinterpret_cast<signed_word *>(dst.data()) +
                 static_cast<size_t>(prime_start) * param_.degree_;
  auto src_ptr = reinterpret_cast<const signed_word *>(src.data()) +
                 static_cast<size_t>(prime_start) * param_.degree_;
  InputPtrList<signed_word, 1> src_ptr_list;
  src_ptr_list.ptrs_[0] = src_ptr;
  src_ptr_list.extra_ = full_range ? (src.QSize() - q_size) : 0;

  const word *tw_ptr = inv_twiddle_factors_.data() + ter_left * param_.degree_;
  const word *tw_msb_ptr =
      inv_twiddle_factors_msb_.data() + ter_left * GetMsbSize();
  const int shoup_mode =
      (std::is_same_v<word, uint32_t> && log_degree == 16) ? ShoupNttMode() : 0;
  const uint2 *tw_shoup_ptr =
      shoup_mode > 0
          ? reinterpret_cast<const uint2 *>(inv_twiddle_factors_shoup_.data()) +
                ter_left * (param_.degree_ >> 3)
          : nullptr;

  // Phase 1
  const cudaStream_t stream = ActiveStream();
  int block_dim = GetBlockDim(NTTType::INTT, Phase::Phase1);
  if (log_degree == 16 && block_dim == 64 &&
      std::is_same_v<word, uint32_t> && FusedModDownEnabled()) {
    block_dim = 128;
  }
  int stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase1);
  dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                slice_primes);
  int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
      if (shoup_mode == 2) {
        kernel::INTTPhase1Shoup<j, false>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
                tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left, eff_num_q,
                src_ptr_list);
        return;
      } else if (shoup_mode == 1) {
        kernel::INTTPhase1Shoup<j, true>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                reinterpret_cast<uint32_t *>(dst_ptr), primes, inv_primes,
                tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left, eff_num_q,
                src_ptr_list);
        return;
      }
    }
    kernel::INTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
        dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, main_left,
        eff_num_q, src_ptr_list);
  });

  src_ptr_list.ptrs_[0] = dst_ptr;
  src_ptr_list.extra_ = 0;

  // Preparing src_const
  InputPtrList<word, 1> src_const_ptr_list;
  src_const_ptr_list.ptrs_[0] = src_const.data() + prime_start;
  src_const_ptr_list.extra_ = full_range ? (src_const.QSize() - num_q_primes) : 0;

  // Phase 2
  block_dim = GetBlockDim(NTTType::INTT, Phase::Phase2);
  stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase2);
  grid_dim =
      dim3(param_.degree_ / (1 << stage_merging) / block_dim, slice_primes);
  shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
      if (shoup_mode > 0) {
        using P2Cfg = NTTLaunchConfig<16, NTTType::INTT, Phase::Phase2>;
        if constexpr (P2Cfg::LogWarpBatching() == 4 &&
                      P2Cfg::StageMerging() == 4) {
          if (UseWideInttPhase2(slice_primes)) {
            const int w_bd = block_dim << 1;
            const dim3 w_gd(param_.degree_ / (1 << stage_merging) / w_bd,
                            slice_primes);
            const int w_sm = w_bd * (1 << stage_merging) * sizeof(word);
            if (normalize) {
              kernel::INTTPhase2Shoup<j, kernel::MultConstNormalize<uint32_t>, 5>
                  <<<w_gd, w_bd, w_sm, stream>>>(
                      dst_ptr, primes, inv_primes, tw_shoup_ptr, main_left,
                      eff_num_q, src_ptr_list, src_const_ptr_list);
            } else {
              kernel::INTTPhase2Shoup<j, kernel::MultConst<uint32_t>, 5>
                  <<<w_gd, w_bd, w_sm, stream>>>(
                      dst_ptr, primes, inv_primes, tw_shoup_ptr, main_left,
                      eff_num_q, src_ptr_list, src_const_ptr_list);
            }
            return;
          }
        }
        if (normalize) {
          kernel::INTTPhase2Shoup<j, kernel::MultConstNormalize<uint32_t>>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  dst_ptr, primes, inv_primes, tw_shoup_ptr, main_left,
                  eff_num_q, src_ptr_list, src_const_ptr_list);
        } else {
          kernel::INTTPhase2Shoup<j, kernel::MultConst<uint32_t>>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  dst_ptr, primes, inv_primes, tw_shoup_ptr, main_left,
                  eff_num_q, src_ptr_list, src_const_ptr_list);
        }
        return;
      }
    }
    if (normalize) {
      kernel::INTTPhase2<word, j, kernel::MultConstNormalize<word>>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              dst_ptr, primes, inv_primes, tw_ptr, main_left, eff_num_q,
              src_ptr_list, src_const_ptr_list);
    } else {
      kernel::INTTPhase2<word, j, kernel::MultConst<word>>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              dst_ptr, primes, inv_primes, tw_ptr, main_left, eff_num_q,
              src_ptr_list, src_const_ptr_list);
    }
  });
}

template <typename word>
void NTTHandler<word>::INTTAndMultConstBatch(
    word *const *dst_ptrs, const word *const *src_ptrs, int batch_size,
    const NPInfo &np, const DvConstView<word> &src_const,
    bool normalize /*= false*/, cudaStream_t stream /*= cudaStreamLegacy*/) const {
  AssertTrue(dst_ptrs != nullptr && src_ptrs != nullptr && batch_size > 0,
             "INTTAndMultConstBatch: invalid batch");
  stream = ResolveStream(stream);
  using signed_word = make_signed_t<word>;
  const int log_degree = param_.log_degree_;
  const int num_q_primes = np.GetNumQ();
  const int num_total_primes = np.GetNumTotal();
  const word *primes = param_.GetPrimesPtr(np);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np);
  const int ter_left = param_.GetMaxNumTer() - np.num_ter_;
  const int main_left = param_.GetMaxNumMain() - np.num_main_;
  const word *tw_ptr = inv_twiddle_factors_.data() + ter_left * param_.degree_;
  const word *tw_msb_ptr =
      inv_twiddle_factors_msb_.data() + ter_left * GetMsbSize();
  const int shoup_mode =
      (std::is_same_v<word, uint32_t> && log_degree == 16) ? ShoupNttMode() : 0;
  const uint2 *tw_shoup_ptr =
      shoup_mode > 0
          ? reinterpret_cast<const uint2 *>(inv_twiddle_factors_shoup_.data()) +
                ter_left * (param_.degree_ >> 3)
          : nullptr;

  InputPtrList<word, 1> src_const_ptr_list(src_const);
  src_const_ptr_list.extra_ = src_const.QSize() - num_q_primes;

  for (int base = 0; base < batch_size; base += 64) {
    const int count = Min(64, batch_size - base);
    BatchPtrList<signed_word> batch;
    batch.size = count;
    batch.extra = 0;
    for (int i = 0; i < count; ++i) {
      batch.dst[i] = reinterpret_cast<signed_word *>(dst_ptrs[base + i]);
      batch.src[i] = reinterpret_cast<const signed_word *>(src_ptrs[base + i]);
    }
    int block_dim = GetBlockDim(NTTType::INTT, Phase::Phase1);
    if (count >= 1 && log_degree == 16 && block_dim == 64 &&
        std::is_same_v<word, uint32_t> && FusedModDownEnabled())
      block_dim = 128;
    int stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase1);
    dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                  num_total_primes, count);
    int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
        if (shoup_mode == 2) {
          kernel::INTTPhase1Shoup<j, false>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  reinterpret_cast<uint32_t *>(batch.dst[0]), primes,
                  inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left,
                  num_q_primes, InputPtrList<int32_t, 1>(), batch);
          return;
        } else if (shoup_mode == 1) {
          kernel::INTTPhase1Shoup<j, true>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  reinterpret_cast<uint32_t *>(batch.dst[0]), primes,
                  inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left,
                  num_q_primes, InputPtrList<int32_t, 1>(), batch);
          return;
        }
      }
      kernel::INTTPhase1<word, j>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              batch.dst[0], primes, inv_primes, tw_ptr, tw_msb_ptr, main_left,
              num_q_primes, InputPtrList<signed_word, 1>(), batch);
    });

    for (int i = 0; i < count; ++i) batch.src[i] = batch.dst[i];
    block_dim = GetBlockDim(NTTType::INTT, Phase::Phase2);
    stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase2);
    grid_dim = dim3(param_.degree_ / (1 << stage_merging) / block_dim,
                    num_total_primes, count);
    shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
        if (shoup_mode > 0) {
          using P2Cfg = NTTLaunchConfig<16, NTTType::INTT, Phase::Phase2>;
          if constexpr (P2Cfg::LogWarpBatching() == 4 &&
                        P2Cfg::StageMerging() == 4) {
            if (UseWideInttPhase2(num_total_primes * count)) {
              const int w_bd = block_dim << 1;
              const dim3 w_gd(param_.degree_ / (1 << stage_merging) / w_bd,
                              num_total_primes, count);
              const int w_sm = w_bd * (1 << stage_merging) * sizeof(word);
              if (normalize) {
                kernel::INTTPhase2Shoup<j, kernel::MultConstNormalize<uint32_t>,
                                        5><<<w_gd, w_bd, w_sm, stream>>>(
                    batch.dst[0], primes, inv_primes, tw_shoup_ptr, main_left,
                    num_q_primes, InputPtrList<int32_t, 1>(),
                    src_const_ptr_list, batch);
              } else {
                kernel::INTTPhase2Shoup<j, kernel::MultConst<uint32_t>, 5>
                    <<<w_gd, w_bd, w_sm, stream>>>(
                        batch.dst[0], primes, inv_primes, tw_shoup_ptr,
                        main_left, num_q_primes, InputPtrList<int32_t, 1>(),
                        src_const_ptr_list, batch);
              }
              return;
            }
          }
          if (normalize) {
            kernel::INTTPhase2Shoup<j, kernel::MultConstNormalize<uint32_t>>
                <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                    batch.dst[0], primes, inv_primes, tw_shoup_ptr, main_left,
                    num_q_primes, InputPtrList<int32_t, 1>(),
                    src_const_ptr_list, batch);
          } else {
            kernel::INTTPhase2Shoup<j, kernel::MultConst<uint32_t>>
                <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                    batch.dst[0], primes, inv_primes, tw_shoup_ptr, main_left,
                    num_q_primes, InputPtrList<int32_t, 1>(),
                    src_const_ptr_list, batch);
          }
          return;
        }
      }
      if (normalize) {
        kernel::INTTPhase2<word, j, kernel::MultConstNormalize<word>>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                batch.dst[0], primes, inv_primes, tw_ptr, main_left,
                num_q_primes, InputPtrList<signed_word, 1>(),
                src_const_ptr_list, batch);
      } else {
        kernel::INTTPhase2<word, j, kernel::MultConst<word>>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                batch.dst[0], primes, inv_primes, tw_ptr, main_left,
                num_q_primes, InputPtrList<signed_word, 1>(),
                src_const_ptr_list, batch);
      }
    });
  }
}

template <typename word>
void NTTHandler<word>::NTTForModUp(DvView<word> &dst, const NPInfo &np,
                                   int skip_start, int skip_end,
                                   const DvConstView<word> &src) const {
  using signed_word = make_signed_t<word>;
  int log_degree = param_.log_degree_;
  int num_q_primes = np.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int num_total_primes = np.GetNumTotal();
  AssertTrue(dst.TotalSize() == num_total_primes * param_.degree_,
             "NTTForModUp: Invalid dst size");

  // Extra handling for skip primes
  AssertTrue(skip_start >= 0 && skip_start < num_q_primes &&
                 skip_end >= skip_start && skip_end <= num_q_primes,
             "NTTForModUp: Invalid skip primes");
  num_total_primes -= (skip_end - skip_start);

  const word *primes = param_.GetPrimesPtr(np);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np);
  int ter_left = param_.GetMaxNumTer() - np.num_ter_;
  int main_left = param_.GetMaxNumMain() - np.num_main_;

  // unsafe conversion
  auto dst_ptr = reinterpret_cast<signed_word *>(dst.data());
  auto src_ptr = reinterpret_cast<const signed_word *>(src.data());
  InputPtrList<signed_word, 1> src_ptr_list;
  src_ptr_list.ptrs_[0] = src_ptr;
  src_ptr_list.extra_ = src.QSize() - q_size;

  const word *tw_ptr = twiddle_factors_.data() + ter_left * param_.degree_;
  const word *tw_msb_ptr =
      twiddle_factors_msb_.data() + ter_left * GetMsbSize();

  // Phase 1
  const cudaStream_t stream = ActiveStream();
  int block_dim = GetBlockDim(NTTType::NTT, Phase::Phase1);
  int stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase1);
  dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                num_total_primes);
  int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    // montgomery_conversion is always false
    if constexpr (kFuseMontgomery) {
      kernel::NTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes,
          skip_start, skip_end, src_ptr_list);
    } else {
      InputPtrList<word, 1> src_const_ptr_list;
      src_const_ptr_list.ptrs_[0] = montgomery_converter_.data() + ter_left;
      src_const_ptr_list.extra_ = main_left;
      kernel::NTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes,
          skip_start, skip_end, src_ptr_list, src_const_ptr_list);
    }
  });

  src_ptr_list.ptrs_[0] = dst_ptr;
  src_ptr_list.extra_ = 0;

  // Phase 2
  block_dim = GetBlockDim(NTTType::NTT, Phase::Phase2);
  stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase2);
  grid_dim =
      dim3(param_.degree_ / (1 << stage_merging) / block_dim, num_total_primes);
  shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    kernel::NTTPhase2<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
        dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, main_left,
        num_q_primes, skip_start, skip_end, src_ptr_list);
  });
}

template <typename word>
void NTTHandler<word>::NTTForModUpDigits(const ModUpDigitBatch<word> &batch,
                                         const NPInfo &np,
                                         cudaStream_t stream) const {
  NTTForModUpDigits(batch, np, stream, false, nullptr, false);
}

template <typename word>
void NTTHandler<word>::NTTForModUpDigits(const ModUpDigitBatch<word> &batch,
                                         const NPInfo &np, cudaStream_t stream,
                                         bool fuse_conversion, const word *original,
                                         bool skip_clamp) const {
  if (batch.count <= 0) return;
  stream = ResolveStream(stream);
  AssertTrue(batch.count <= ModUpDigitBatch<word>::kMaxDigits,
             "NTTForModUpDigits: batch count exceeds descriptor capacity");
  using signed_word = make_signed_t<word>;
  const int log_degree = param_.log_degree_;
  const int num_q_primes = np.GetNumQ();
  const int num_total_primes = np.GetNumTotal();
  const word *primes = param_.GetPrimesPtr(np);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np);
  const int ter_left = param_.GetMaxNumTer() - np.num_ter_;
  const int main_left = param_.GetMaxNumMain() - np.num_main_;
  const word *tw_ptr = twiddle_factors_.data() + ter_left * param_.degree_;
  const word *tw_msb_ptr =
      twiddle_factors_msb_.data() + ter_left * GetMsbSize();
  const int shoup_mode =
      (std::is_same_v<word, uint32_t> && log_degree == 16) ? ShoupNttMode() : 0;
  const uint2 *tw_shoup_ptr =
      shoup_mode > 0
          ? reinterpret_cast<const uint2 *>(twiddle_factors_shoup_.data()) +
                ter_left * (param_.degree_ >> 3)
          : nullptr;

  kernel::ModUpNTTBatch<signed_word> ntt_batch{};
  ntt_batch.count = batch.count;
  int max_dst_len = 0;
  int max_src_len = 0;
  for (int d = 0; d < batch.count; ++d) {
    AssertTrue(batch.skip_start[d] >= 0 && batch.skip_start[d] < num_q_primes &&
                   batch.skip_end[d] >= batch.skip_start[d] &&
                   batch.skip_end[d] <= num_q_primes,
               "NTTForModUpDigits: Invalid skip primes");
    ntt_batch.dst[d] = reinterpret_cast<signed_word *>(batch.dst[d]);
    ntt_batch.skip_start[d] = batch.skip_start[d];
    ntt_batch.skip_end[d] = batch.skip_end[d];
    ntt_batch.dst_len[d] =
        num_total_primes - (batch.skip_end[d] - batch.skip_start[d]);
    max_src_len = Max(max_src_len, batch.src_len[d]);
    max_dst_len = Max(max_dst_len, ntt_batch.dst_len[d]);
  }
  if (max_dst_len <= 0) return;

  // Phase 1 (grid.z = batch.count)
  int block_dim = GetBlockDim(NTTType::NTT, Phase::Phase1);
  int stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase1);
  dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim, max_dst_len,
                batch.count);
  int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16 && kFuseMontgomery) {
      if (fuse_conversion) {
        static const int tile_override = []() -> int {
          const char *v = std::getenv("CHEDDAR_FUSED_MODUP_TILE");
          if (v && v[0] != '\0') {
            const int t = std::atoi(v);
            if (t == 2 || t == 3 || t == 4) return t;
          }
          return 0;
        }();
        const bool is_sm120 = IsSm120OrNewer();
        // Four output limbs per tile amortize conversion reads on the
        // short d4 chain. Preserve explicit overrides and other chains.
        const bool short_d4 = param_.dnum_ == 4 && param_.max_level_ == 29;
        const int modup_tile = tile_override ? tile_override
                                             : (is_sm120 && !short_d4 ? 3 : 4);
        // Zero-parameter-overhead LPT order: place heavy digits (src_len >= 12)
        // first in batch so light digits (e.g. src_len == 1) fill the wave tail.
        ModUpDigitBatch<word> ordered_batch = batch;
        if (batch.count > 1) {
          int pos = 0;
          for (int pass = 0; pass < 2; ++pass) {
            for (int d = 0; d < batch.count; ++d) {
              const bool heavy = (batch.src_len[d] >= 12);
              if ((pass == 0) != heavy) continue;
              ordered_batch.dst[pos] = batch.dst[d];
              ordered_batch.src[pos] = batch.src[d];
              ordered_batch.bconv[pos] = batch.bconv[d];
              ordered_batch.skip_start[pos] = batch.skip_start[d];
              ordered_batch.skip_end[pos] = batch.skip_end[d];
              ordered_batch.src_len[pos] = batch.src_len[d];
              ordered_batch.dst_len[pos] = batch.dst_len[d];
              ordered_batch.num_total_primes[pos] = batch.num_total_primes[d];
              ++pos;
            }
          }
        }
        auto launch_modup = [&](auto limbs_tag) {
          constexpr int limbs = decltype(limbs_tag)::value;
          dim3 tiled_grid(grid_dim.x, DivCeil(max_dst_len, limbs), grid_dim.z);
          const int bytes =
              is_sm120
                  ? (limbs * shared_mem_size)
                  : (limbs * (shared_mem_size + max_src_len * static_cast<int>(sizeof(word))));
          if (shoup_mode > 0) {
            if (skip_clamp) {
              kernel::FusedModSwitchNTTPhase1ModUpDigits<j, limbs, true, true>
                  <<<tiled_grid, block_dim, bytes, stream>>>(
                      primes, inv_primes, tw_ptr, tw_shoup_ptr, main_left,
                      num_q_primes, ordered_batch);
            } else {
              kernel::FusedModSwitchNTTPhase1ModUpDigits<j, limbs, true, false>
                  <<<tiled_grid, block_dim, bytes, stream>>>(
                      primes, inv_primes, tw_ptr, tw_shoup_ptr, main_left,
                      num_q_primes, ordered_batch);
            }
          } else {
            if (skip_clamp) {
              kernel::FusedModSwitchNTTPhase1ModUpDigits<j, limbs, false, true>
                  <<<tiled_grid, block_dim, bytes, stream>>>(
                      primes, inv_primes, tw_ptr, tw_shoup_ptr, main_left,
                      num_q_primes, ordered_batch);
            } else {
              kernel::FusedModSwitchNTTPhase1ModUpDigits<j, limbs, false, false>
                  <<<tiled_grid, block_dim, bytes, stream>>>(
                      primes, inv_primes, tw_ptr, tw_shoup_ptr, main_left,
                      num_q_primes, ordered_batch);
            }
          }
        };
        if (modup_tile == 4 && max_dst_len >= 4) {
          launch_modup(std::integral_constant<int, 4>{});
        } else if (modup_tile >= 3 && max_dst_len >= 3) {
          launch_modup(std::integral_constant<int, 3>{});
        } else {
          launch_modup(std::integral_constant<int, 2>{});
        }
        return;
      }
    }
    if constexpr (kFuseMontgomery) {
      if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
        if (shoup_mode > 0) {
          kernel::NTTPhase1ModUpDigitsShoup<j>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  primes, inv_primes, tw_shoup_ptr, main_left, num_q_primes,
                  ntt_batch);
          return;
        }
      }
      kernel::NTTPhase1ModUpDigits<word, j>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              primes, inv_primes, tw_ptr, main_left, num_q_primes, ntt_batch);
    } else {
      InputPtrList<word, 1> src_const_ptr_list;
      src_const_ptr_list.ptrs_[0] = montgomery_converter_.data() + ter_left;
      src_const_ptr_list.extra_ = main_left;
      kernel::NTTPhase1ModUpDigits<word, j>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              primes, inv_primes, tw_ptr, main_left, num_q_primes, ntt_batch,
              src_const_ptr_list);
    }
  });

  // Phase 2 (grid.z = batch.count)
  block_dim = GetBlockDim(NTTType::NTT, Phase::Phase2);
  if (fuse_conversion) block_dim *= 2;
  stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase2);
  grid_dim = dim3(param_.degree_ / (1 << stage_merging) / block_dim,
                  original ? num_total_primes : max_dst_len, batch.count);
  shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (std::is_same_v<word, uint32_t> && j == 16 && kFuseMontgomery) {
      if (fuse_conversion) {
        if (shoup_mode == 2) {
          kernel::NTTPhase2ModUpDigitsShoup<j, true, false>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  primes, inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr,
                  main_left, num_q_primes, ntt_batch, original);
        } else if (shoup_mode == 1) {
          kernel::NTTPhase2ModUpDigitsShoup<j, true, true>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  primes, inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr,
                  main_left, num_q_primes, ntt_batch, original);
        } else {
          kernel::NTTPhase2ModUpDigits<word, j, true>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  primes, inv_primes, tw_ptr, tw_msb_ptr, main_left,
                  num_q_primes, ntt_batch, original);
        }
        return;
      }
      if (shoup_mode == 2) {
        kernel::NTTPhase2ModUpDigitsShoup<j, false, false>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                primes, inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left,
                num_q_primes, ntt_batch);
        return;
      } else if (shoup_mode == 1) {
        kernel::NTTPhase2ModUpDigitsShoup<j, false, true>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                primes, inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, main_left,
                num_q_primes, ntt_batch);
        return;
      }
    }
    kernel::NTTPhase2ModUpDigits<word, j>
        <<<grid_dim, block_dim, shared_mem_size, stream>>>(
            primes, inv_primes, tw_ptr, tw_msb_ptr, main_left, num_q_primes,
            ntt_batch);
  });
}

template <typename word>
void NTTHandler<word>::NTTForModDown(
    DvView<word> &dst, const NPInfo &np_src1, const NPInfo &np_src2,
    const DvConstView<word> &src1, const DvConstView<word> &src2,
    const DvConstView<word> &inv_p_prod,
    const DvConstView<word> &src2_padding /*= DvConstView<word>(nullptr,
                                                              0)*/) const {
  using signed_word = make_signed_t<word>;
  int log_degree = param_.log_degree_;
  int num_q_primes = np_src1.GetNumQ();
  int q_size = num_q_primes * param_.degree_;
  int num_total_primes = np_src1.GetNumTotal();
  AssertTrue(dst.TotalSize() == num_total_primes * param_.degree_,
             "NTTForModUp: Invalid dst size");

  // Special restrictions for NTTForModDown
  AssertTrue(np_src1.num_aux_ == 0, "NTTForModDown: num_aux should be 0");

  int num_src2_primes = np_src2.GetNumQ();
  AssertTrue(num_src2_primes <= num_total_primes,
             "NTTForModDown: Invalid src2 size");
  AssertTrue(dst.data() != src2.data(),
             "NTTForModDown: dst and src2 should be different");
  int src2_start = np_src1.num_ter_ - np_src2.num_ter_;
  int src2_end = src2_start + num_src2_primes;
  AssertTrue(src2_end <= num_total_primes, "NTTForModDown: Invalid src2 size");

  const word *primes = param_.GetPrimesPtr(np_src1);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np_src1);
  int ter_left = param_.GetMaxNumTer() - np_src1.num_ter_;
  int main_left = param_.GetMaxNumMain() - np_src1.num_main_;

  // unsafe conversion
  auto dst_ptr = reinterpret_cast<signed_word *>(dst.data());
  auto src1_ptr = reinterpret_cast<const signed_word *>(src1.data());
  auto src2_ptr = reinterpret_cast<const signed_word *>(src2.data());
  // We do in-place NTT of dst first
  InputPtrList<signed_word, 1> ntt_ptr_list;
  ntt_ptr_list.ptrs_[0] = src1_ptr;
  ntt_ptr_list.extra_ = 0;

  const word *tw_ptr = twiddle_factors_.data() + ter_left * param_.degree_;
  const word *tw_msb_ptr =
      twiddle_factors_msb_.data() + ter_left * GetMsbSize();

  // Phase 1
  const cudaStream_t stream = ActiveStream();
  int block_dim = GetBlockDim(NTTType::NTT, Phase::Phase1);
  int stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase1);
  dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                num_total_primes);
  int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    // montgomery_conversion is always false
    if constexpr (kFuseMontgomery) {
      kernel::NTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes, 0, 0,
          ntt_ptr_list);
    } else {
      InputPtrList<word, 1> src_const_ptr_list;
      src_const_ptr_list.ptrs_[0] = montgomery_converter_.data() + ter_left;
      src_const_ptr_list.extra_ = main_left;
      kernel::NTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes, 0, 0,
          ntt_ptr_list, src_const_ptr_list);
    }
  });

  // Phase 2
  block_dim = GetBlockDim(NTTType::NTT, Phase::Phase2);
  stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase2);
  grid_dim =
      dim3(param_.degree_ / (1 << stage_merging) / block_dim, num_total_primes);
  shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (log_degree != j) return;
    if constexpr (j == 16 && std::is_same_v<word, uint32_t>) {
      kernel::NTTPhase2ForModDown<word, j, true>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, src2_start,
              src2_end, dst_ptr, src2_ptr, inv_p_prod.data(),
              src2_padding.data());
    } else {
      kernel::NTTPhase2ForModDown<word, j>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, src2_start,
              src2_end, dst_ptr, src2_ptr, inv_p_prod.data(),
              src2_padding.data());
    }
  });
}

// dst = INTT(src) * const_src
template <typename word>
void NTTHandler<word>::INTTForModDown(
    DvView<word> &dst, const NPInfo &np_src, const NPInfo &np_non_intt,
    const DvConstView<word> &src, const DvConstView<word> &src_const) const {
  using signed_word = make_signed_t<word>;
  int log_degree = param_.log_degree_;
  int num_total_primes = np_src.GetNumTotal() - np_non_intt.GetNumTotal();
  AssertTrue(dst.TotalSize() == num_total_primes * param_.degree_,
             "INTTForModDown: Invalid dst size");

  // Specific check for INTTForModDown
  AssertTrue(np_src.GetNumQ() * param_.degree_ == src.QSize(),
             "INTTForModDown: Invalid src size");
  AssertTrue(np_src.GetNumTotal() * param_.degree_ == src.TotalSize(),
             "INTTForModDown: Invalid src size");
  AssertTrue(np_non_intt.num_aux_ == 0,
             "INTTForModDown: num_aux should be 0 after moddown");
  AssertTrue(np_non_intt.IsSubsetOf(np_src),
             "INTTForModDown: Invalid np combination");
  AssertTrue(src.data() != dst.data(),
             "INTTForModDown: src and dst should be different");
  AssertTrue(src_const.AuxSize() == np_src.num_aux_,
             "INTTForModDown: Invalid src_const size");
  AssertTrue(
      src_const.TotalSize() == np_src.GetNumTotal() - np_non_intt.GetNumTotal(),
      "INTTForModDown: Invalid src_const size");

  // We either perform INTT on main primes or terminal primes (+ aux primes --
  // optional) and not both.
  // Also, it's possible that we don't perform INTT on any q primes.
  bool intt_on_main = np_src.num_main_ > np_non_intt.num_main_;
  bool intt_on_ter = np_src.num_ter_ > np_non_intt.num_ter_;
  AssertTrue(!intt_on_main || !intt_on_ter,
             "INTTForModDown: Invalid np combination");

  // unsafe conversion
  auto dst_ptr = reinterpret_cast<signed_word *>(dst.data());
  auto src_ptr = reinterpret_cast<const signed_word *>(src.data());

  // Preparing src_const
  InputPtrList<word, 1> src_const_ptr_list;
  src_const_ptr_list.ptrs_[0] = src_const.data();
  src_const_ptr_list.extra_ = 0;

  // Case 1: We only perform INTT on the upper part of src
  const cudaStream_t stream = ActiveStream();
  if (!intt_on_ter) {
    int num_q_primes = np_src.num_main_ - np_non_intt.num_main_;

    const word *primes = param_.GetPrimesPtr(np_src);
    const signed_word *inv_primes = param_.GetInvPrimesPtr(np_src);

    // We ignore lower part
    int num_src_offset_primes = np_src.num_ter_ + np_non_intt.num_main_;
    int num_tw_offset_primes = param_.GetMaxNumTer() + np_non_intt.num_main_;
    primes += num_src_offset_primes;
    inv_primes += num_src_offset_primes;

    int main_left = param_.GetMaxNumMain() - np_src.num_main_;

    InputPtrList<signed_word, 1> src_ptr_list;
    src_ptr_list.ptrs_[0] = src_ptr + num_src_offset_primes * param_.degree_;
    src_ptr_list.extra_ = 0;

    const word *tw_ptr =
        inv_twiddle_factors_.data() + num_tw_offset_primes * param_.degree_;
    const word *tw_msb_ptr =
        inv_twiddle_factors_msb_.data() + num_tw_offset_primes * GetMsbSize();

    // Phase 1
    int block_dim = GetBlockDim(NTTType::INTT, Phase::Phase1);
    int stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase1);
    dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                  num_total_primes);
    int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      kernel::INTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, main_left,
          num_q_primes, src_ptr_list);
    });

    src_ptr_list.ptrs_[0] = dst_ptr;
    src_ptr_list.extra_ = 0;

    // Phase 2
    block_dim = GetBlockDim(NTTType::INTT, Phase::Phase2);
    stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase2);
    grid_dim = dim3(param_.degree_ / (1 << stage_merging) / block_dim,
                    num_total_primes);
    shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      kernel::INTTPhase2<word, j, kernel::MultConstNormalize<word>>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              dst_ptr, primes, inv_primes, tw_ptr, main_left, num_q_primes,
              src_ptr_list, src_const_ptr_list);
    });
  } else {  // Case 2. We perform INTT on some of the ter primes and all aux
            // primes
    int num_q_primes = np_src.num_ter_ - np_non_intt.num_ter_;
    int q_size = num_q_primes * param_.degree_;

    const word *primes =
        param_.__GetPrimesPtrModDownWithTerPrimes(np_src, np_non_intt);
    const signed_word *inv_primes =
        param_.__GetInvPrimesPtrModDownWithTerPrimes(np_src, np_non_intt);

    int ter_left = param_.GetMaxNumTer() - np_src.num_ter_;
    int main_left = param_.GetMaxNumMain() - np_src.num_main_;
    int tw_y_extra = param_.GetMaxNumMain() + np_non_intt.num_ter_;

    InputPtrList<signed_word, 1> src_ptr_list;
    src_ptr_list.ptrs_[0] = src_ptr;
    src_ptr_list.extra_ = src.QSize() - q_size;

    const word *tw_ptr =
        inv_twiddle_factors_.data() + ter_left * param_.degree_;
    const word *tw_msb_ptr =
        inv_twiddle_factors_msb_.data() + ter_left * GetMsbSize();

    // Phase 1
    int block_dim = GetBlockDim(NTTType::INTT, Phase::Phase1);
    int stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase1);
    dim3 grid_dim(param_.degree_ / (1 << stage_merging) / block_dim,
                  num_total_primes);
    int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      kernel::INTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
          dst_ptr, primes, inv_primes, tw_ptr, tw_msb_ptr, tw_y_extra,
          num_q_primes, src_ptr_list);
    });

    src_ptr_list.ptrs_[0] = dst_ptr;
    src_ptr_list.extra_ = 0;

    // Phase 2
    block_dim = GetBlockDim(NTTType::INTT, Phase::Phase2);
    stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase2);
    grid_dim = dim3(param_.degree_ / (1 << stage_merging) / block_dim,
                    num_total_primes);
    shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);

    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      kernel::INTTPhase2<word, j, kernel::MultConstNormalize<word>>
          <<<grid_dim, block_dim, shared_mem_size, stream>>>(
              dst_ptr, primes, inv_primes, tw_ptr, tw_y_extra, num_q_primes,
              src_ptr_list, src_const_ptr_list);
    });
  }
}

template <typename word>
void NTTHandler<word>::INTTForModDownBatch(
    const DvView<word>* dst_views, word* const* dst_ptrs,
    const word* const* src_ptrs, int batch_size, const NPInfo& np_src,
    const NPInfo& np_non_intt, const DvConstView<word>& src_const,
    cudaStream_t stream) const {
  AssertTrue(dst_ptrs && src_ptrs && batch_size > 0, "INTTForModDownBatch: invalid batch");
  stream = ResolveStream(stream);
  if (dst_views) {
    for (int i = 0; i < batch_size; ++i)
      AssertTrue(dst_views[i].data() == dst_ptrs[i],
                 "INTTForModDownBatch: destination pointer mismatch");
  }
  using signed_word = make_signed_t<word>;
  const int degree = param_.degree_;
  const int num_total_primes = np_src.GetNumTotal() - np_non_intt.GetNumTotal();
  const int log_degree = param_.log_degree_;
  const bool intt_on_main = np_src.num_main_ > np_non_intt.num_main_;
  const bool intt_on_ter = np_src.num_ter_ > np_non_intt.num_ter_;
  AssertTrue(!intt_on_main || !intt_on_ter,
             "INTTForModDownBatch: invalid basis combination");

  const word *primes;
  const signed_word *inv_primes;
  int tw_y_extra = 0;
  int main_left = param_.GetMaxNumMain() - np_src.num_main_;
  int num_intt_q = 0;
  int src_offset_primes = 0;
  if (!intt_on_ter) {
    num_intt_q = np_src.num_main_ - np_non_intt.num_main_;
    src_offset_primes = np_src.num_ter_ + np_non_intt.num_main_;
    primes = param_.GetPrimesPtr(np_src) + src_offset_primes;
    inv_primes = param_.GetInvPrimesPtr(np_src) + src_offset_primes;
  } else {
    num_intt_q = np_src.num_ter_ - np_non_intt.num_ter_;
    primes = param_.__GetPrimesPtrModDownWithTerPrimes(np_src, np_non_intt);
    inv_primes = param_.__GetInvPrimesPtrModDownWithTerPrimes(np_src, np_non_intt);
    tw_y_extra = param_.GetMaxNumMain() + np_non_intt.num_ter_;
  }
  const int ter_left = param_.GetMaxNumTer() - np_src.num_ter_;
  const int tw_base_prime =
      intt_on_ter ? ter_left : param_.GetMaxNumTer() + np_non_intt.num_main_;
  const word *tw_ptr = inv_twiddle_factors_.data() + tw_base_prime * degree;
  const word *tw_msb_ptr =
      inv_twiddle_factors_msb_.data() + tw_base_prime * GetMsbSize();
  const int shoup_mode =
      (std::is_same_v<word, uint32_t> && log_degree == 16) ? ShoupNttMode() : 0;
  const uint2 *tw_shoup_ptr =
      shoup_mode > 0
          ? reinterpret_cast<const uint2 *>(inv_twiddle_factors_shoup_.data()) +
                tw_base_prime * (degree >> 3)
          : nullptr;
  const int src_shift = intt_on_ter ? 0 : src_offset_primes * degree;
  InputPtrList<word, 1> const_list;
  const_list.ptrs_[0] = src_const.data();
  const_list.extra_ = 0;

  for (int base = 0; base < batch_size; base += 64) {
    const int count = Min(64, batch_size - base);
    BatchPtrList<signed_word> batch;
    batch.size = count;
    batch.extra = intt_on_ter ? (np_src.GetNumQ() - num_intt_q) * degree : 0;
    for (int i = 0; i < count; ++i) {
      batch.dst[i] = reinterpret_cast<signed_word *>(dst_ptrs[base + i]);
      batch.src[i] = reinterpret_cast<const signed_word *>(src_ptrs[base + i]) + src_shift;
    }
    int block_dim = GetBlockDim(NTTType::INTT, Phase::Phase1);
    if (count >= 1 && log_degree == 16 && block_dim == 64 &&
        std::is_same_v<word, uint32_t> && FusedModDownEnabled())
      block_dim = 128;
    int stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase1);
    dim3 grid_dim(degree / (1 << stage_merging) / block_dim, num_total_primes, count);
    int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
        if (shoup_mode > 0) {
          const int tw_extra = intt_on_ter ? tw_y_extra : main_left;
          if (count == 2) {
            if (shoup_mode == 2) {
              kernel::INTTPhase1PairShoup<j, false>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]),
                      reinterpret_cast<uint32_t *>(batch.dst[1]), primes,
                      inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, tw_extra,
                      num_intt_q,
                      reinterpret_cast<const uint32_t *>(batch.src[0]),
                      reinterpret_cast<const uint32_t *>(batch.src[1]),
                      batch.extra);
            } else {
              kernel::INTTPhase1PairShoup<j, true>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]),
                      reinterpret_cast<uint32_t *>(batch.dst[1]), primes,
                      inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, tw_extra,
                      num_intt_q,
                      reinterpret_cast<const uint32_t *>(batch.src[0]),
                      reinterpret_cast<const uint32_t *>(batch.src[1]),
                      batch.extra);
            }
          } else {
            if (shoup_mode == 2) {
              kernel::INTTPhase1Shoup<j, false>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]), primes,
                      inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, tw_extra,
                      num_intt_q, InputPtrList<int32_t, 1>(), batch);
            } else {
              kernel::INTTPhase1Shoup<j, true>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]), primes,
                      inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, tw_extra,
                      num_intt_q, InputPtrList<int32_t, 1>(), batch);
            }
          }
          return;
        }
      }
      if (count == 2) {
        kernel::INTTPhase1Pair<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
            batch.dst[0], batch.dst[1], primes, inv_primes, tw_ptr, tw_msb_ptr,
            intt_on_ter ? tw_y_extra : main_left, num_intt_q,
            batch.src[0], batch.src[1], batch.extra);
      } else {
        kernel::INTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
            batch.dst[0], primes, inv_primes, tw_ptr, tw_msb_ptr,
            intt_on_ter ? tw_y_extra : main_left, num_intt_q,
            InputPtrList<signed_word, 1>(), batch);
      }
    });
    batch.extra = 0;
    for (int i = 0; i < count; ++i) batch.src[i] = batch.dst[i];
    block_dim = GetBlockDim(NTTType::INTT, Phase::Phase2);
    stage_merging = GetStageMerging(NTTType::INTT, Phase::Phase2);
    grid_dim = dim3(degree / (1 << stage_merging) / block_dim, num_total_primes, count);
    shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
        if (shoup_mode > 0) {
          const int tw_extra = intt_on_ter ? tw_y_extra : main_left;
          using P2Cfg = NTTLaunchConfig<16, NTTType::INTT, Phase::Phase2>;
          if constexpr (P2Cfg::LogWarpBatching() == 4 &&
                        P2Cfg::StageMerging() == 4) {
            if (UseWideInttPhase2(num_total_primes * count)) {
              const int w_bd = block_dim << 1;
              const dim3 w_gd(degree / (1 << stage_merging) / w_bd,
                              num_total_primes, count);
              const int w_sm = w_bd * (1 << stage_merging) * sizeof(word);
              if (count == 2) {
                kernel::INTTPhase2PairShoup<
                    j, kernel::MultConstNormalize<uint32_t>, 5>
                    <<<w_gd, w_bd, w_sm, stream>>>(
                        batch.dst[0], batch.dst[1], primes, inv_primes,
                        tw_shoup_ptr, tw_extra, num_intt_q, const_list);
              } else {
                kernel::INTTPhase2Shoup<j, kernel::MultConstNormalize<uint32_t>,
                                        5><<<w_gd, w_bd, w_sm, stream>>>(
                    batch.dst[0], primes, inv_primes, tw_shoup_ptr, tw_extra,
                    num_intt_q, InputPtrList<int32_t, 1>(), const_list, batch);
              }
              return;
            }
          }
          if (count == 2) {
            kernel::INTTPhase2PairShoup<j, kernel::MultConstNormalize<uint32_t>>
                <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                    batch.dst[0], batch.dst[1], primes, inv_primes,
                    tw_shoup_ptr, tw_extra, num_intt_q, const_list);
          } else {
            kernel::INTTPhase2Shoup<j, kernel::MultConstNormalize<uint32_t>>
                <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                    batch.dst[0], primes, inv_primes, tw_shoup_ptr, tw_extra,
                    num_intt_q, InputPtrList<int32_t, 1>(), const_list, batch);
          }
          return;
        }
      }
      if (count == 2) {
        kernel::INTTPhase2Pair<word, j, kernel::MultConstNormalize<word>>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                batch.dst[0], batch.dst[1], primes, inv_primes, tw_ptr,
                intt_on_ter ? tw_y_extra : main_left, num_intt_q, const_list);
      } else {
        kernel::INTTPhase2<word, j, kernel::MultConstNormalize<word>>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                batch.dst[0], primes, inv_primes, tw_ptr,
                intt_on_ter ? tw_y_extra : main_left, num_intt_q,
                InputPtrList<signed_word, 1>(), const_list, batch);
      }
    });
  }
}

template <typename word>
bool NTTHandler<word>::UseFusedModDown(int src_len) const {
  return cheddar::UseFusedModDown<word>(param_.log_degree_, src_len);
}

template <typename word>
void NTTHandler<word>::NTTForModDownBatch(
    const DvView<word>* dst_views, word* const* dst_ptrs, int batch_size,
    const NPInfo& np_src1, const NPInfo& np_src2, word* const* src1_ptrs,
    const word* const* src2_ptrs, const DvConstView<word>& inv_p_prod,
    const DvConstView<word>& src2_padding, cudaStream_t stream,
    const make_signed_t<word>* bconv, int src_len) const {
  NTTForModDownBatchWithTier(dst_views, dst_ptrs, batch_size, np_src1, np_src2,
                             src1_ptrs, src2_ptrs, inv_p_prod, src2_padding,
                             stream, bconv, src_len, 0);
}

template <typename word>
void NTTHandler<word>::NTTForModDownBatchWithTier(
    const DvView<word>* dst_views, word* const* dst_ptrs, int batch_size,
    const NPInfo& np_src1, const NPInfo& np_src2, word* const* src1_ptrs,
    const word* const* src2_ptrs, const DvConstView<word>& inv_p_prod,
    const DvConstView<word>& src2_padding, cudaStream_t stream,
    const make_signed_t<word>* bconv, int src_len, int skip_tier) const {
  AssertTrue(dst_views != nullptr && dst_ptrs != nullptr &&
                 src1_ptrs != nullptr && src2_ptrs != nullptr &&
                 batch_size > 0,
             "NTTForModDownBatch: invalid batch");
  stream = ResolveStream(stream);
  const int degree = param_.degree_;
  for (int i = 0; i < batch_size; ++i)
    AssertTrue(dst_views[i].data() == dst_ptrs[i],
               "NTTForModDownBatch: destination pointer mismatch");
  using signed_word = make_signed_t<word>;
  const int log_degree = param_.log_degree_;
  const int num_total_primes = np_src1.GetNumTotal();
  const int num_q_primes = np_src1.GetNumQ();
  const int src2_start = np_src1.num_ter_ - np_src2.num_ter_;
  const int src2_end = src2_start + np_src2.GetNumQ();
  const int ter_left = param_.GetMaxNumTer() - np_src1.num_ter_;
  const int main_left = param_.GetMaxNumMain() - np_src1.num_main_;
  const word *primes = param_.GetPrimesPtr(np_src1);
  const signed_word *inv_primes = param_.GetInvPrimesPtr(np_src1);
  const word *tw_ptr = twiddle_factors_.data() + ter_left * degree;
  const word *tw_msb_ptr = twiddle_factors_msb_.data() + ter_left * GetMsbSize();
  const int shoup_mode =
      (std::is_same_v<word, uint32_t> && log_degree == 16) ? ShoupNttMode() : 0;
  const uint2 *tw_shoup_ptr =
      shoup_mode > 0
          ? reinterpret_cast<const uint2 *>(twiddle_factors_shoup_.data()) +
                ter_left * (degree >> 3)
          : nullptr;
  for (int base = 0; base < batch_size; base += 64) {
    const int count = Min(64, batch_size - base);
    BatchPtrList<signed_word> batch;
    batch.size = count;
    for (int i = 0; i < count; ++i) {
      batch.dst[i] = reinterpret_cast<signed_word *>(dst_ptrs[base + i]);
      batch.src[i] = reinterpret_cast<const signed_word *>(src1_ptrs[base + i]);
      batch.src2[i] = reinterpret_cast<const signed_word *>(src2_ptrs[base + i]);
    }
    int block_dim = GetBlockDim(NTTType::NTT, Phase::Phase1);
    int stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase1);
    dim3 grid_dim(degree / (1 << stage_merging) / block_dim, num_total_primes, count);
    int shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
    InputPtrList<signed_word, 1> empty_src;
    if constexpr (std::is_same_v<word, uint32_t>) {
      if (bconv) {
        LaunchFusedModDown(batch, primes, inv_primes, tw_ptr, tw_shoup_ptr,
                           bconv, src_len, num_total_primes, count, stream,
                           skip_tier);
      }
    }
    if (!bconv) {
      constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
        if (log_degree != j) return;
        if constexpr (std::is_same_v<word, uint32_t> && j == 16) {
          if (shoup_mode > 0) {
            if (count == 2) {
              kernel::NTTPhase1PairShoup<j>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]),
                      reinterpret_cast<uint32_t *>(batch.dst[1]), primes,
                      inv_primes, tw_shoup_ptr, main_left, num_q_primes, 0, 0,
                      reinterpret_cast<const uint32_t *>(batch.src[0]),
                      reinterpret_cast<const uint32_t *>(batch.src[1]));
            } else {
              kernel::NTTPhase1Shoup<j>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]), primes,
                      inv_primes, tw_shoup_ptr, main_left, num_q_primes, 0, 0,
                      empty_src, InputPtrList<uint32_t, 1>(), batch);
            }
            return;
          }
        }
        if (count == 2) {
          kernel::NTTPhase1Pair<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
              batch.dst[0], batch.dst[1], primes, inv_primes, tw_ptr, main_left,
              num_q_primes, 0, 0, batch.src[0], batch.src[1]);
        } else {
          kernel::NTTPhase1<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
              batch.dst[0], primes, inv_primes, tw_ptr, main_left, num_q_primes,
              0, 0, empty_src, InputPtrList<word, 1>(), batch);
        }
      });
    }
    for (int i = 0; i < count; ++i) batch.src[i] = batch.dst[i];
    block_dim = GetBlockDim(NTTType::NTT, Phase::Phase2);
    stage_merging = GetStageMerging(NTTType::NTT, Phase::Phase2);
    const bool vector_batch = std::is_same_v<word, uint32_t> &&
                              log_degree == 16 && FusedModDownEnabled();
    if (vector_batch && block_dim == 64) block_dim = 128;
    grid_dim = dim3(degree / (1 << stage_merging) / block_dim, num_total_primes, count);
    shared_mem_size = block_dim * (1 << stage_merging) * sizeof(word);
    const bool defer_src2 = DeferModDownSrc2();
    constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
      if (log_degree != j) return;
      if constexpr (j == 16 && std::is_same_v<word, uint32_t>) {
        if (vector_batch && shoup_mode > 0) {
          auto launch_shoup_md = [&](auto hyb_tag, auto defer_tag) {
            constexpr bool kHyb = decltype(hyb_tag)::value;
            constexpr bool kDef = decltype(defer_tag)::value;
            if (count == 2) {
              kernel::NTTPhase2ForModDownPairShoup<j, kHyb, kDef>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]),
                      reinterpret_cast<uint32_t *>(batch.dst[1]), primes,
                      inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, src2_start,
                      src2_end,
                      reinterpret_cast<const uint32_t *>(batch.src2[0]),
                      reinterpret_cast<const uint32_t *>(batch.src2[1]),
                      inv_p_prod.data(), src2_padding.data());
            } else {
              kernel::NTTPhase2ForModDownShoup<j, kHyb, kDef>
                  <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                      reinterpret_cast<uint32_t *>(batch.dst[0]), primes,
                      inv_primes, tw_ptr, tw_msb_ptr, tw_shoup_ptr, src2_start,
                      src2_end, reinterpret_cast<const uint32_t *>(batch.dst[0]),
                      reinterpret_cast<const uint32_t *>(batch.src2[0]),
                      inv_p_prod.data(), src2_padding.data(), batch);
            }
          };
          if (shoup_mode == 2) {
            if (defer_src2)
              launch_shoup_md(std::false_type{}, std::true_type{});
            else
              launch_shoup_md(std::false_type{}, std::false_type{});
          } else {
            if (defer_src2)
              launch_shoup_md(std::true_type{}, std::true_type{});
            else
              launch_shoup_md(std::true_type{}, std::false_type{});
          }
          return;
        }
      }
      if (count == 2) {
        if constexpr (j == 16 && std::is_same_v<word, uint32_t>) {
          if (vector_batch) {
            kernel::NTTPhase2ForModDownPair<word, j, true><<<grid_dim, block_dim, shared_mem_size, stream>>>(
                batch.dst[0], batch.dst[1], primes, inv_primes, tw_ptr, tw_msb_ptr,
                src2_start, src2_end, batch.src2[0], batch.src2[1], inv_p_prod.data(),
                src2_padding.data());
            return;
          }
        }
        kernel::NTTPhase2ForModDownPair<word, j><<<grid_dim, block_dim, shared_mem_size, stream>>>(
            batch.dst[0], batch.dst[1], primes, inv_primes, tw_ptr, tw_msb_ptr,
            src2_start, src2_end, batch.src2[0], batch.src2[1], inv_p_prod.data(),
            src2_padding.data());
      } else if constexpr (j == 16 && std::is_same_v<word, uint32_t>) {
        if (vector_batch) {
          kernel::NTTPhase2ForModDown<word, j, true>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  batch.dst[0], primes, inv_primes, tw_ptr, tw_msb_ptr,
                  src2_start, src2_end, batch.dst[0], batch.src2[0],
                  inv_p_prod.data(), src2_padding.data(), batch);
        } else {
          kernel::NTTPhase2ForModDown<word, j>
              <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                  batch.dst[0], primes, inv_primes, tw_ptr, tw_msb_ptr,
                  src2_start, src2_end, batch.dst[0], batch.src2[0],
                  inv_p_prod.data(), src2_padding.data(), batch);
        }
      } else {
        kernel::NTTPhase2ForModDown<word, j>
            <<<grid_dim, block_dim, shared_mem_size, stream>>>(
                batch.dst[0], primes, inv_primes, tw_ptr, tw_msb_ptr,
                src2_start, src2_end, batch.dst[0], batch.src2[0],
                inv_p_prod.data(), src2_padding.data(), batch);
      }
    });
  }
}

template <typename word>
int NTTHandler<word>::GetLsbSize() const {
  int log_degree = param_.log_degree_;
  int lsb_size = 0;
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (j == log_degree)
      lsb_size = NTTLaunchConfig<j, NTTType::NTT, Phase::Phase1>::LsbSize();
    return;
  });
  return lsb_size;
}

template <typename word>
int NTTHandler<word>::GetMsbSize() const {
  int log_degree = param_.log_degree_;
  int lsb_size = GetLsbSize();
  return (1 << log_degree) / lsb_size;
}

template <typename word>
int NTTHandler<word>::GetLogWarpBatching() const {
  int log_degree = param_.log_degree_;
  int log_warp_batching = 0;
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (j == log_degree)
      log_warp_batching =
          NTTLaunchConfig<j, NTTType::NTT, Phase::Phase1>::LogWarpBatching();
    return;
  });
  return log_warp_batching;
}

template <typename word>
int NTTHandler<word>::GetStageMerging(NTTType type, Phase phase) const {
  int log_degree = param_.log_degree_;
  AssertTrue(log_degree >= min_log_degree_ && log_degree <= max_log_degree_,
             "GetStageMerging: Invalid log_degree");
  int stage_merging = 0;
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (j == log_degree) {
      if (type == NTTType::NTT) {
        if (phase == Phase::Phase1) {
          stage_merging =
              NTTLaunchConfig<j, NTTType::NTT, Phase::Phase1>::StageMerging();
        } else {
          stage_merging =
              NTTLaunchConfig<j, NTTType::NTT, Phase::Phase2>::StageMerging();
        }
      } else {
        if (phase == Phase::Phase1) {
          stage_merging =
              NTTLaunchConfig<j, NTTType::INTT, Phase::Phase1>::StageMerging();
        } else {
          stage_merging =
              NTTLaunchConfig<j, NTTType::INTT, Phase::Phase2>::StageMerging();
        }
      }
    }
    return;
  });
  return stage_merging;
}

template <typename word>
int NTTHandler<word>::GetBlockDim(NTTType type, Phase phase) const {
  int log_degree = param_.log_degree_;
  AssertTrue(log_degree >= min_log_degree_ && log_degree <= max_log_degree_,
             "GetBlockDim: Invalid log_degree");
  int block_dim = 0;
  constexpr_for<min_log_degree_, max_log_degree_ + 1>([&](auto j) {
    if (j == log_degree) {
      if (type == NTTType::NTT) {
        if (phase == Phase::Phase1) {
          block_dim =
              NTTLaunchConfig<j, NTTType::NTT, Phase::Phase1>::BlockDim();
        } else {
          block_dim =
              NTTLaunchConfig<j, NTTType::NTT, Phase::Phase2>::BlockDim();
        }
      } else {
        if (phase == Phase::Phase1) {
          block_dim =
              NTTLaunchConfig<j, NTTType::INTT, Phase::Phase1>::BlockDim();
        } else {
          block_dim =
              NTTLaunchConfig<j, NTTType::INTT, Phase::Phase2>::BlockDim();
        }
      }
    }
    return;
  });
  return block_dim;
}

template <typename word>
NTTHandler<word>::NTTHandler(const Parameter<word> &param) : param_(param) {
  if (!cm_populated_) {
    PopulateConstantMemory(param_);
    cm_populated_ = true;
  }
  PopulateTwiddleFactors();
}

template <typename word>
void NTTHandler<word>::PopulateTwiddleFactors() {
  int log_degree = param_.log_degree_;
  AssertTrue(log_degree >= min_log_degree_ && log_degree <= max_log_degree_,
             "NTTHandler: Invalid log_degree");
  int degree = (1 << log_degree);
  NPInfo np = param_.LevelToNP(param_.max_level_, param_.alpha_);
  const auto &primes = param_.GetPrimeVector(np);
  int num_total_primes = np.GetNumTotal();
  int lsb_size = GetLsbSize();
  int msb_size = GetMsbSize();

  Hv h_psi_rev_mont(degree * num_total_primes, 0);
  Hv h_psi_inv_rev_mont(degree * num_total_primes, 0);
  Hv h_N_inv(num_total_primes, 0);
  Hv h_N_inv_mont(num_total_primes, 0);
  Hv h_mont_convert(num_total_primes, 0);

  Hv h_psi_rev_mont_msb(msb_size * num_total_primes, 0);
  Hv h_psi_inv_rev_mont_msb(msb_size * num_total_primes, 0);
  const int shoup_stride = degree >> 3;
  Hv h_psi_rev_shoup;
  Hv h_psi_inv_rev_shoup;
  if constexpr (std::is_same_v<word, uint32_t>) {
    h_psi_rev_shoup.assign(2 * shoup_stride * num_total_primes, 0);
    h_psi_inv_rev_shoup.assign(2 * shoup_stride * num_total_primes, 0);
  }

  for (int i = 0; i < num_total_primes; i++) {
    std::vector<word> psi_rev(degree);
    std::vector<word> psi_inv_rev(degree);

    word p = primes[i];
    word psi = primeutil::FindPrimitiveMthRoot(2 * degree, p);
    word psi_inv = primeutil::InvMod<word>(psi, p);

    h_N_inv[i] = primeutil::InvMod<word>(degree, p);
    h_N_inv_mont[i] = primeutil::ToMontgomery<word>(h_N_inv[i], p);
    h_mont_convert[i] =
        primeutil::ToMontgomery(primeutil::ToMontgomery<word>(1, p), p);

    psi_rev[0] = 1;
    psi_inv_rev[0] = 1;
    for (int j = 1; j < degree; j++) {
      psi_rev[j] = primeutil::MultMod(psi_rev[j - 1], psi, p);
      psi_inv_rev[j] = primeutil::MultMod(psi_inv_rev[j - 1], psi_inv, p);
    }
    BitReverseVector(psi_rev);
    BitReverseVector(psi_inv_rev);

    for (int j = 0; j < degree; j++) {
      h_psi_rev_mont[i * degree + j] =
          primeutil::ToMontgomery<word>(psi_rev[j], p);
      h_psi_inv_rev_mont[i * degree + j] =
          primeutil::ToMontgomery<word>(psi_inv_rev[j], p);
      if constexpr (std::is_same_v<word, uint32_t>) {
        if (j < shoup_stride) {
          const size_t idx = 2u * static_cast<size_t>(i * shoup_stride + j);
          h_psi_rev_shoup[idx] = psi_rev[j];
          h_psi_rev_shoup[idx + 1] = static_cast<uint32_t>(
              (static_cast<uint64_t>(psi_rev[j]) << 32) / p);
          h_psi_inv_rev_shoup[idx] = psi_inv_rev[j];
          h_psi_inv_rev_shoup[idx + 1] = static_cast<uint32_t>(
              (static_cast<uint64_t>(psi_inv_rev[j]) << 32) / p);
        }
      }
    }

    // OFTwiddle computation
    for (int j = 0; j < msb_size; j++) {
      h_psi_rev_mont_msb[i * msb_size + j] =
          h_psi_rev_mont[i * degree + j * lsb_size];
      h_psi_inv_rev_mont_msb[i * msb_size + j] =
          h_psi_inv_rev_mont[i * degree + j * lsb_size];
    }
  }
  // Copy from host to device
  CopyHostToDevice<word>(twiddle_factors_, h_psi_rev_mont);
  CopyHostToDevice<word>(inv_twiddle_factors_, h_psi_inv_rev_mont);
  CopyHostToDevice<word>(inv_degree_, h_N_inv);
  CopyHostToDevice<word>(inv_degree_mont_, h_N_inv_mont);
  CopyHostToDevice<word>(montgomery_converter_, h_mont_convert);
  CopyHostToDevice<word>(twiddle_factors_msb_, h_psi_rev_mont_msb);
  CopyHostToDevice<word>(inv_twiddle_factors_msb_, h_psi_inv_rev_mont_msb);
  if constexpr (std::is_same_v<word, uint32_t>) {
    CopyHostToDevice<word>(twiddle_factors_shoup_, h_psi_rev_shoup);
    CopyHostToDevice<word>(inv_twiddle_factors_shoup_, h_psi_inv_rev_shoup);
    // W4-B: Blackwell L2 persistence (80 MiB MaxPersistL2 on PRO 6000)
    // pinning hot Shoup NTT/INTT twiddles in persistent L2 (-115 ms/2L!).
    static const int l2_persist_mode = []() -> int {
      const char *v = std::getenv("CHEDDAR_L2_PERSIST");
      if (v && v[0] != '\0') return std::atoi(v);
      int dev = 0, sm = 0, mp = 0;
      if (cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&mp, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess &&
          sm >= 160 && mp >= (32 << 20)) {
        return 1;
      }
      return 0;
    }();
    if (l2_persist_mode > 0) {
      int dev = 0, max_persist = 0;
      if (cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess &&
          max_persist >= (16 << 20)) {
        uintptr_t p0 = reinterpret_cast<uintptr_t>(twiddle_factors_shoup_.data());
        uintptr_t p1 = reinterpret_cast<uintptr_t>(inv_twiddle_factors_shoup_.data());
        size_t s0 = twiddle_factors_shoup_.size() * sizeof(word);
        size_t s1 = inv_twiddle_factors_shoup_.size() * sizeof(word);
        if (l2_persist_mode >= 2) {
          p0 = reinterpret_cast<uintptr_t>(twiddle_factors_.data());
          p1 = reinterpret_cast<uintptr_t>(inv_twiddle_factors_.data());
          s0 = twiddle_factors_.size() * sizeof(word);
          s1 = inv_twiddle_factors_.size() * sizeof(word);
        }
        uintptr_t lo = p0 < p1 ? p0 : p1;
        uintptr_t hi = (p0 + s0) > (p1 + s1) ? (p0 + s0) : (p1 + s1);
        size_t span = static_cast<size_t>(hi - lo);
        void *win_ptr = reinterpret_cast<void *>(lo);
        size_t win_bytes = span;
        if (win_bytes > static_cast<size_t>(max_persist)) {
          win_ptr = twiddle_factors_shoup_.data();
          win_bytes = std::min<size_t>(s0, static_cast<size_t>(max_persist));
        }
        const size_t limit_bytes = std::min<size_t>(
            static_cast<size_t>(max_persist),
            std::max<size_t>(win_bytes, 16ULL << 20));
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit_bytes);
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = win_ptr;
        attr.accessPolicyWindow.num_bytes = win_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        (void)cudaStreamSetAttribute(cudaStreamLegacy,
                                     cudaStreamAttributeAccessPolicyWindow, &attr);
        (void)cudaGetLastError();
      }
    }
    ConfigureFusedModDownCarveout();
    if (UseModSwitchMaxSmemCarveout()) {
      auto set_max_smem = [](const void *fn) {
        (void)cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      };
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 2, false, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 3, false, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 4, false, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 2, true, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 3, true, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 4, true, false>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 2, false, true>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 3, false, true>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 4, false, true>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 2, true, true>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 3, true, true>));
      set_max_smem(reinterpret_cast<const void *>(
          &kernel::FusedModSwitchNTTPhase1ModUpDigits<16, 4, true, true>));
      (void)cudaGetLastError();
    }
  }
}

template <typename word>
DvConstView<word> NTTHandler<word>::ImaginaryUnitConstView(
    const NPInfo &np) const {
  int ter_offset = (param_.GetMaxNumTer() - np.num_ter_) * param_.degree_;
  int q_size = param_.L_ * param_.degree_ - ter_offset;
  int aux_size = param_.alpha_ * param_.degree_;

  return DvConstView<word>(twiddle_factors_.data() + ter_offset + 1,
                           q_size + aux_size, aux_size);
}

template class NTTHandler<uint32_t>;
template class NTTHandler<uint64_t>;

}  // namespace cheddar
