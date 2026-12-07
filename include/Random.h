#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include <sys/random.h>
#endif

#include "core/Type.h"

namespace cheddar {

/**
 * @brief OS-seeded ChaCha20 CSPRNG (RFC 8439, 20 rounds, 256-bit key + 64-bit
 * nonce seeded from Linux getrandom(2) with /dev/urandom fallback).
 * Satisfies C++ UniformRandomBitGenerator for thread-local cryptographic
 * sampling in CKKS key generation and encryption.
 */
class OsChaCha20Csprng {
 public:
  using result_type = uint64_t;

  static constexpr result_type min() { return 0; }
  static constexpr result_type max() {
    return std::numeric_limits<result_type>::max();
  }

  OsChaCha20Csprng() { ReseedFromOs(); }

  static void FillOsEntropy(void *dst, size_t n) {
    auto *out = static_cast<uint8_t *>(dst);
    size_t got = 0;
#if defined(__linux__)
    while (got < n) {
      ssize_t r = ::getrandom(out + got, n - got, 0);
      if (r > 0) {
        got += static_cast<size_t>(r);
        continue;
      }
      if (r < 0 && errno == EINTR) continue;
      if (r < 0 && errno == ENOSYS) break;
      throw std::runtime_error("OS CSPRNG getrandom(2) failed");
    }
#endif
    if (got < n) {
      std::ifstream urandom("/dev/urandom", std::ios::binary);
      if (!urandom) {
        throw std::runtime_error("OS CSPRNG failed to open /dev/urandom");
      }
      urandom.read(reinterpret_cast<char *>(out + got),
                   static_cast<std::streamsize>(n - got));
      if (static_cast<size_t>(urandom.gcount()) != (n - got)) {
        throw std::runtime_error("OS CSPRNG short read from /dev/urandom");
      }
    }
  }

  void ReseedFromOs() {
    uint8_t entropy[40];  // 32-byte key + 8-byte nonce
    FillOsEntropy(entropy, sizeof(entropy));
    std::memcpy(key_.data(), entropy, 32);
    std::memcpy(nonce_.data(), entropy + 32, 8);
    counter_ = 0;
    pos_ = 8;
  }

  result_type operator()() {
    if (pos_ >= 8) {
      Refill();
    }
    return buf_[pos_++];
  }

  void FillBytes(void *dst, size_t n) {
    auto *out = static_cast<uint8_t *>(dst);
    size_t off = 0;
    while (off < n) {
      uint64_t w = (*this)();
      size_t take = std::min(sizeof(uint64_t), n - off);
      std::memcpy(out + off, &w, take);
      off += take;
    }
  }

 private:
  static inline uint32_t Rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
  }

  static inline void QuarterRound(uint32_t &a, uint32_t &b, uint32_t &c,
                                  uint32_t &d) {
    a += b; d = Rotl32(d ^ a, 16);
    c += d; b = Rotl32(b ^ c, 12);
    a += b; d = Rotl32(d ^ a, 8);
    c += d; b = Rotl32(b ^ c, 7);
  }

  void Refill() {
    if (counter_ == std::numeric_limits<uint64_t>::max()) {
      ReseedFromOs();
    }
    uint32_t init[16];
    init[0] = 0x61707865u;  // "expa"
    init[1] = 0x3320646eu;  // "nd 3"
    init[2] = 0x79622d32u;  // "2-by"
    init[3] = 0x6b206574u;  // "te k"
    for (int i = 0; i < 8; ++i) init[4 + i] = key_[i];
    init[12] = static_cast<uint32_t>(counter_ & 0xffffffffULL);
    init[13] = static_cast<uint32_t>(counter_ >> 32);
    init[14] = nonce_[0];
    init[15] = nonce_[1];
    ++counter_;

    uint32_t x[16];
    std::memcpy(x, init, sizeof(x));
    for (int r = 0; r < 10; ++r) {
      QuarterRound(x[0], x[4], x[8], x[12]);
      QuarterRound(x[1], x[5], x[9], x[13]);
      QuarterRound(x[2], x[6], x[10], x[14]);
      QuarterRound(x[3], x[7], x[11], x[15]);
      QuarterRound(x[0], x[5], x[10], x[15]);
      QuarterRound(x[1], x[6], x[11], x[12]);
      QuarterRound(x[2], x[7], x[8], x[13]);
      QuarterRound(x[3], x[4], x[9], x[14]);
    }
    uint32_t out[16];
    for (int i = 0; i < 16; ++i) out[i] = x[i] + init[i];
    std::memcpy(buf_.data(), out, sizeof(out));
    pos_ = 0;
  }

  std::array<uint32_t, 8> key_{};
  std::array<uint32_t, 2> nonce_{};
  uint64_t counter_ = 0;
  std::array<uint64_t, 8> buf_{};
  int pos_ = 8;
};

/**
 * @brief Cryptographically secure random sampling backed by OS-seeded ChaCha20
 * CSPRNG (Linux getrandom(2) + 20-round ChaCha20 stream generator).
 */
class Random {
 public:
  Random() = default;
  Random(const Random &) = delete;
  Random &operator=(const Random &) = delete;

  static void SampleBytes(void *ptr, size_t nbytes) {
    Gen().FillBytes(ptr, nbytes);
  }

  template <typename word>
  static void SampleUniformWord(word *ptr, int length, word range_min,
                                word range_max) {
    auto &gen = Gen();
    std::uniform_int_distribution<word> dist(range_min, range_max);
    std::generate(ptr, ptr + length, [&]() { return dist(gen); });
  }

  template <typename T>
  static void SampleWithoutReplacement(T *ptr, int length, int range_min,
                                       int range_max) {
    if (range_max - range_min + 1 < length) {
      std::cerr << "Invalid length";
      exit(EXIT_FAILURE);
    }
    std::vector<int> values(range_max - range_min + 1);
    std::iota(values.begin(), values.end(), range_min);
    std::shuffle(values.begin(), values.end(), Gen());
    std::copy(values.begin(), values.begin() + length, ptr);
  }

  template <typename T>
  static void SampleUniformReal(T *ptr, int length, double range_min,
                                double range_max) {
    auto &gen = Gen();
    std::uniform_real_distribution<double> dist(range_min, range_max);
    std::generate(ptr, ptr + length,
                  [&]() { return static_cast<T>(dist(gen)); });
  }

  template <typename T>
  static void SampleUniformComplex(T *ptr, int length, double range_min,
                                   double range_max) {
    auto &gen = Gen();
    std::uniform_real_distribution<double> dist(range_min, range_max);
    std::generate(ptr, ptr + length, [&]() {
      return static_cast<T>(Complex(dist(gen), dist(gen)));
    });
  }

  template <typename T>
  static void SampleDiscreteNormal(T *ptr, int length, double mean,
                                   double stddev, double max_sigma = 6) {
    auto &gen = Gen();
    std::normal_distribution<double> dist(0, stddev);
    std::generate(ptr, ptr + length, [&]() {
      double val = dist(gen);
      if (val > max_sigma * stddev) {
        val = max_sigma * stddev;
      } else if (val < -max_sigma * stddev) {
        val = -max_sigma * stddev;
      }
      val += mean;
      return static_cast<T>(std::llround(val));
    });
  }

 private:
  static OsChaCha20Csprng &Gen() {
    thread_local OsChaCha20Csprng gen;
    return gen;
  }
};

}  // namespace cheddar
