#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string>
#include <vector>

#include "Random.h"
#include "UserInterface.h"
#include "common/StreamContext.h"
#include "extension/BootContext.h"

using namespace cheddar;
using json = nlohmann::json;

namespace {

struct ErrorStats {
  double max_abs = 0.0;
  double max_re = 0.0;
  double max_im = 0.0;
  double rms = 0.0;
  double snr_db = 0.0;
  double prec_bits = 0.0;
  double rms_bits = 0.0;
};

ErrorStats ComputeError(const std::vector<Complex> &expected,
                        const std::vector<Complex> &obtained) {
  if (expected.size() != obtained.size() || expected.empty()) {
    std::cerr << "ERROR: size mismatch expected=" << expected.size()
              << " obtained=" << obtained.size() << std::endl;
    std::exit(EXIT_FAILURE);
  }
  ErrorStats st;
  double err_sq_sum = 0.0;
  double sig_sq_sum = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const Complex d = expected[i] - obtained[i];
    const double re = std::abs(d.real());
    const double im = std::abs(d.imag());
    const double ab = std::abs(d);
    st.max_re = std::max(st.max_re, re);
    st.max_im = std::max(st.max_im, im);
    st.max_abs = std::max(st.max_abs, ab);
    err_sq_sum += d.real() * d.real() + d.imag() * d.imag();
    sig_sq_sum += expected[i].real() * expected[i].real() +
                  expected[i].imag() * expected[i].imag();
  }
  st.rms = std::sqrt(err_sq_sum / static_cast<double>(expected.size()));
  st.snr_db = (err_sq_sum > 0.0) ? (10.0 * std::log10(sig_sq_sum / err_sq_sum))
                                 : 999.0;
  st.prec_bits = (st.max_abs > 0.0) ? -std::log2(st.max_abs) : 99.0;
  st.rms_bits = (st.rms > 0.0) ? -std::log2(st.rms) : 99.0;
  return st;
}

struct TimingStats {
  double median_ms = 0.0;
  double mean_ms = 0.0;
  double min_ms = 0.0;
  double p90_ms = 0.0;
  double peak_used_mib = 0.0;
};

double CurrentUsedMiB() {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
  return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

template <typename SetupFn, typename RunFn>
TimingStats MeasureCudaOp(int warmup, int iters, SetupFn &&setup_fn,
                          RunFn &&run_fn) {
  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  cudaEventCreate(&ev_start);
  cudaEventCreate(&ev_stop);

  double peak_mib = CurrentUsedMiB();
  for (int w = 0; w < warmup; ++w) {
    setup_fn();
    cudaDeviceSynchronize();
    run_fn();
    cudaDeviceSynchronize();
    peak_mib = std::max(peak_mib, CurrentUsedMiB());
  }

  std::vector<double> times;
  times.reserve(iters);
  for (int it = 0; it < iters; ++it) {
    setup_fn();
    cudaDeviceSynchronize();
    cudaEventRecord(ev_start, cudaStreamLegacy);
    run_fn();
    cudaEventRecord(ev_stop, cudaStreamLegacy);
    cudaEventSynchronize(ev_stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    times.push_back(static_cast<double>(ms));
    peak_mib = std::max(peak_mib, CurrentUsedMiB());
  }

  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_stop);

  std::sort(times.begin(), times.end());
  TimingStats st;
  st.min_ms = times.front();
  st.median_ms = times[times.size() / 2];
  st.p90_ms = times[std::min(times.size() - 1, (times.size() * 9) / 10)];
  st.mean_ms =
      std::accumulate(times.begin(), times.end(), 0.0) / times.size();
  st.peak_used_mib = peak_mib;
  return st;
}

void PrintResult(const std::string &name, const TimingStats &t,
                 const ErrorStats &e, int out_level, int num_slots) {
  std::cout << std::fixed << std::setprecision(3)
            << "BENCH " << std::left << std::setw(26) << name
            << " slots=" << std::setw(5) << num_slots
            << " outL=" << std::setw(2) << out_level
            << " med=" << std::setw(7) << t.median_ms << "ms"
            << " min=" << std::setw(7) << t.min_ms << "ms"
            << " mean=" << std::setw(7) << t.mean_ms << "ms"
            << " p90=" << std::setw(7) << t.p90_ms << "ms"
            << " peakVRAM=" << std::setw(7) << std::setprecision(1)
            << t.peak_used_mib << "MiB"
            << " maxErr=" << std::scientific << std::setprecision(3) << e.max_abs
            << " prec=" << std::fixed << std::setprecision(2) << e.prec_bits
            << "b rms=" << e.rms_bits << "b"
            << " snr=" << std::setprecision(1) << e.snr_db << "dB"
            << std::endl;
}

void NormalizeScaleIfClose(const Context<uint32_t> &ctx,
                           Ciphertext<uint32_t> &ct, double target_scale) {
  if (target_scale <= 0.0) return;
  const double cur = ct.GetScale();
  if (std::abs(cur - target_scale) < 1e-6 * target_scale) {
    ct.SetScale(target_scale);
  }
  (void)ctx;
}

void RunBoot2Iter(const BootContext<uint32_t> &c, Ciphertext<uint32_t> &out,
                  const Ciphertext<uint32_t> &in,
                  const EvkMap<uint32_t> &evk_map, int in_level,
                  int precision = 12) {
  const int min_lvl = std::max(c.boot_param_.GetInputLevel(), 1);
  const int work_lvl = std::min(in_level, min_lvl);
  Ciphertext<uint32_t> work_in;
  if (in_level > work_lvl) {
    c.LevelDown(work_in, in, work_lvl);
    work_in.SetNumSlots(in.GetNumSlots());
  } else {
    c.Copy(work_in, in);
  }
  NormalizeScaleIfClose(c, work_in, c.param_.GetScale(work_lvl));

  Ciphertext<uint32_t> b1;
  c.Boot(b1, work_in, evk_map, false);
  Ciphertext<uint32_t> b1_down;
  c.LevelDown(b1_down, b1, work_lvl);
  b1_down.SetNumSlots(work_in.GetNumSlots());
  NormalizeScaleIfClose(c, b1_down, work_in.GetScale());

  Ciphertext<uint32_t> amp;
  c.SubMultInlineConst(amp, work_in, b1_down, std::ldexp(1.0, precision), 1.0);
  amp.SetNumSlots(work_in.GetNumSlots());

  Ciphertext<uint32_t> b2;
  c.Boot(b2, amp, evk_map, false);
  const int b2_lvl = c.param_.NPToLevel(b2.GetNP());

  Ciphertext<uint32_t> corr_d2, corr, b1_low;
  c.MultInlineConst(corr_d2, b2, std::ldexp(1.0, -precision),
                    c.param_.GetScale(b2_lvl));
  c.Rescale(corr, corr_d2);
  const int corr_lvl = c.param_.NPToLevel(corr.GetNP());
  NormalizeScaleIfClose(c, corr, c.param_.GetScale(corr_lvl));

  c.LevelDown(b1_low, b1, corr_lvl);
  NormalizeScaleIfClose(c, b1_low, corr.GetScale());

  c.Add(out, b1_low, corr);
  out.SetNumSlots(in.GetNumSlots());
  NormalizeScaleIfClose(c, out, c.param_.GetScale(corr_lvl));
}

}  // namespace

int main(int argc, char **argv) {
  std::string param_path =
      "/home/sharedisk01/home/ljf/research/compiler/configs/cheddar/"
      "bootparam_short_d4_sec128.json";
  std::string mode = "all";
  int warmup = 3;
  int iters = 12;
  bool complex_msg = true;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--param") == 0 && i + 1 < argc) {
      param_path = argv[++i];
    } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--complex") == 0 && i + 1 < argc) {
      complex_msg = std::atoi(argv[++i]) != 0;
    }
  }

  std::ifstream jf(param_path);
  if (!jf.is_open()) {
    std::cerr << "ERROR: cannot open " << param_path << std::endl;
    return 1;
  }
  json jd = json::parse(jf);
  jf.close();

  const int log_degree = jd.at("log_degree").get<int>();
  const double default_scale =
      static_cast<double>(UINT64_C(1) << jd.at("log_default_scale").get<int>());
  const int default_enc_level = jd.at("default_encryption_level").get<int>();
  std::vector<uint32_t> main_primes =
      jd.at("main_primes").get<std::vector<uint32_t>>();
  std::vector<uint32_t> aux_primes =
      jd.at("auxiliary_primes").get<std::vector<uint32_t>>();
  std::vector<uint32_t> ter_primes;
  if (jd.contains("terminal_primes")) {
    ter_primes = jd.at("terminal_primes").get<std::vector<uint32_t>>();
  }
  std::vector<std::pair<int, int>> level_config;
  for (const auto &p : jd.at("level_config")) {
    level_config.emplace_back(p.at(0).get<int>(), p.at(1).get<int>());
  }
  std::pair<int, int> additional_base{0, 0};
  if (jd.contains("additional_base")) {
    additional_base = {jd.at("additional_base").at(0).get<int>(),
                       jd.at("additional_base").at(1).get<int>()};
  }

  Parameter<uint32_t> param(log_degree, default_scale, default_enc_level,
                            level_config, main_primes, aux_primes, ter_primes,
                            additional_base);
  if (jd.contains("dense_hamming_weight")) {
    param.SetDenseHammingWeight(jd.at("dense_hamming_weight").get<int>());
  }
  if (jd.contains("sparse_hamming_weight")) {
    param.SetSparseHammingWeight(jd.at("sparse_hamming_weight").get<int>());
  }

  const int num_cts_levels = jd.at("num_cts_levels").get<int>();
  const int num_stc_levels = jd.at("num_stc_levels").get<int>();
  const int log_message_ratio = jd.value("log_message_ratio", 5);
  const int num_double_angle = jd.value("num_double_angle", 3);
  const int initial_K = jd.value("initial_K", 2);
  const bool stc_first = jd.value("stc_first", false);

  std::unique_ptr<BootParameter> boot_param_ptr;
  if (jd.contains("mod_coefficients")) {
    std::vector<double> coeffs =
        jd.at("mod_coefficients").get<std::vector<double>>();
    boot_param_ptr = std::make_unique<BootParameter>(
        param.max_level_, num_cts_levels, num_stc_levels, std::move(coeffs),
        log_message_ratio, num_double_angle, initial_K, stc_first);
  } else {
    boot_param_ptr = std::make_unique<BootParameter>(
        param.max_level_, num_cts_levels, num_stc_levels, log_message_ratio);
  }
  const BootParameter &boot_param = *boot_param_ptr;

  auto boot_ctx = BootContext<uint32_t>::Create(param, boot_param);
  auto ui = std::make_unique<UserInterface<uint32_t>>(boot_ctx);

  const char *seeded_env = std::getenv("CHEDDAR_SEEDED_EVK");
  const char *graph_env = std::getenv("PRISMMOE_R1_CUDA_GRAPH_BOOT");
  const char *split_env = std::getenv("CHEDDAR_BSGS_SPLIT_POLICY");
  int dev = 0;
  cudaDeviceProp prop{};
  cudaGetDevice(&dev);
  cudaGetDeviceProperties(&prop, dev);
  std::cout << "=== BootPerfBench ===" << std::endl;
  std::cout << "GPU: " << prop.name << " (sm_" << prop.major << prop.minor
            << ", SMs=" << prop.multiProcessorCount << ")" << std::endl;
  std::cout << "Param: " << param_path << " (N=" << param.degree_
            << ", Lmax=" << param.max_level_ << ", dnum=" << param.dnum_
            << ", Q=" << param.L_ << ", P=" << param.alpha_
            << ", CtS=" << num_cts_levels << ", StC=" << num_stc_levels
            << ", stc_first=" << (boot_param.stc_first_ ? 1 : 0)
            << ", inL=" << boot_param.GetInputLevel()
            << ", outL=" << boot_param.GetEndLevel()
            << ", usableDepth="
            << (boot_param.GetEndLevel() - boot_param.GetInputLevel()) << ")"
            << std::endl;
  std::cout << "Env: CHEDDAR_SEEDED_EVK="
            << (seeded_env ? seeded_env : "(default=1)")
            << " PRISMMOE_R1_CUDA_GRAPH_BOOT="
            << (graph_env ? graph_env : "(default=1)")
            << " CHEDDAR_BSGS_SPLIT_POLICY="
            << (split_env ? split_env : "(default)")
            << " complex=" << (complex_msg ? 1 : 0)
            << " warmup=" << warmup << " iters=" << iters << std::endl;

  boot_ctx->PrepareEvalMod();

  const bool run_full = (mode == "all" || mode == "boot1" || mode == "boot2");
  const bool run_sparse = (mode == "all" || mode == "sparse");
  const bool run_ops = (mode == "all" || mode == "ops");

  EvkRequest req;
  if (run_full) {
    boot_ctx->PrepareEvalSpecialFFT(32768, BootVariant::kNormal);
    boot_ctx->AddRequiredRotations(req, 32768, false);
  }
  if (run_sparse) {
    boot_ctx->PrepareEvalSpecialFFT(1024, BootVariant::kNormal);
    boot_ctx->AddRequiredRotations(req, 1024, false);
  }
  if (run_ops) {
    req.AddRequest(1, 10);
    req.AddRequest(64, 10);
    req.AddRequest(1, 4);
    req.AddRequest(64, 4);
  }
  ui->PrepareRotationKey(req);
  cudaDeviceSynchronize();
  std::cout << std::fixed << std::setprecision(1)
            << "VRAM after Context+EVK+FFT prep: " << CurrentUsedMiB()
            << " MiB" << std::endl;

  auto encode_encrypt = [&](Ciphertext<uint32_t> &ct,
                            const std::vector<Complex> &msg, int level) {
    Plaintext<uint32_t> pt;
    boot_ctx->encoder_.Encode(pt, level, param.GetScale(level), msg, 0);
    ui->Encrypt(ct, pt);
  };
  auto decrypt_decode = [&](std::vector<Complex> &out,
                            const Ciphertext<uint32_t> &ct) {
    Plaintext<uint32_t> pt;
    ui->Decrypt(pt, ct);
    boot_ctx->encoder_.Decode(out, pt);
  };
  auto make_msg = [&](int slots) {
    std::vector<Complex> m(slots);
    if (complex_msg) {
      Random::SampleUniformComplex(m.data(), slots, -0.5, 0.5);
    } else {
      Random::SampleUniformReal(m.data(), slots, -0.5, 0.5);
    }
    return m;
  };

  int exit_code = 0;

  const int boot_in_lvl = boot_param.GetInputLevel();

  if (mode == "all" || mode == "boot1") {
    const int slots = 32768;
    auto msg = make_msg(slots);
    Ciphertext<uint32_t> ct_in, ct_out;
    encode_encrypt(ct_in, msg, boot_in_lvl);
    auto t = MeasureCudaOp(
        warmup, iters, []() {},
        [&]() { boot_ctx->Boot(ct_out, ct_in, ui->GetEvkMap(), false); });
    std::vector<Complex> dec;
    decrypt_decode(dec, ct_out);
    auto e = ComputeError(msg, dec);
    PrintResult("Boot1_Full32K", t, e, param.NPToLevel(ct_out.GetNP()), slots);
    if (e.max_abs > 1e-2) {
      std::cerr << "FAIL: Boot1_Full32K max_abs=" << e.max_abs << std::endl;
      exit_code = 1;
    }
  }

  if (mode == "all" || mode == "boot2") {
    const int slots = 32768;
    const int boot2_lvl = std::max(boot_in_lvl, 1);
    auto msg = make_msg(slots);
    Ciphertext<uint32_t> ct_in, ct_out;
    encode_encrypt(ct_in, msg, boot2_lvl);
    auto t = MeasureCudaOp(
        warmup, iters, []() {},
        [&]() {
          RunBoot2Iter(*boot_ctx, ct_out, ct_in, ui->GetEvkMap(), boot2_lvl,
                       12);
        });
    std::vector<Complex> dec;
    decrypt_decode(dec, ct_out);
    auto e = ComputeError(msg, dec);
    PrintResult("Boot2Iter_Full32K", t, e, param.NPToLevel(ct_out.GetNP()),
                slots);
    if (e.max_abs > 1e-4) {
      std::cerr << "FAIL: Boot2Iter_Full32K max_abs=" << e.max_abs << std::endl;
      exit_code = 1;
    }
  }

  if (run_sparse) {
    const int slots = 1024;
    auto msg = make_msg(slots);
    Ciphertext<uint32_t> ct_in, ct_out;
    encode_encrypt(ct_in, msg, boot_in_lvl);
    auto t = MeasureCudaOp(
        warmup, iters, []() {},
        [&]() { boot_ctx->Boot(ct_out, ct_in, ui->GetEvkMap(), false); });
    std::vector<Complex> dec;
    decrypt_decode(dec, ct_out);
    auto e = ComputeError(msg, dec);
    PrintResult("Boot1_Sparse1K", t, e, param.NPToLevel(ct_out.GetNP()), slots);
    if (e.max_abs > 1e-2) {
      std::cerr << "FAIL: Boot1_Sparse1K max_abs=" << e.max_abs << std::endl;
      exit_code = 1;
    }
  }

  if (run_ops) {
    const int slots = 32768;
    for (int lvl : {10, 4}) {
      auto msg1 = make_msg(slots);
      auto msg2 = make_msg(slots);
      Ciphertext<uint32_t> ct1, ct2, ct_out;
      encode_encrypt(ct1, msg1, lvl);
      encode_encrypt(ct2, msg2, lvl);

      // Rotate by 64
      {
        const int rot = 64;
        auto t = MeasureCudaOp(
            warmup, iters, []() {},
            [&]() {
              boot_ctx->HRot(ct_out, ct1, ui->GetRotationKey(rot), rot);
            });
        std::vector<Complex> exp(slots), dec;
        for (int i = 0; i < slots; ++i) exp[i] = msg1[(i + rot) % slots];
        decrypt_decode(dec, ct_out);
        auto e = ComputeError(exp, dec);
        PrintResult("HRot64_L" + std::to_string(lvl), t, e,
                    param.NPToLevel(ct_out.GetNP()), slots);
        if (e.max_abs > 1e-3) {
          std::cerr << "FAIL: HRot64_L" << lvl << std::endl;
          exit_code = 1;
        }
      }

      // HMult (Mult + RelinearizeRescale)
      {
        auto t = MeasureCudaOp(
            warmup, iters, []() {},
            [&]() {
              boot_ctx->HMult(ct_out, ct1, ct2, ui->GetMultiplicationKey(),
                              true);
            });
        std::vector<Complex> exp(slots), dec;
        for (int i = 0; i < slots; ++i) exp[i] = msg1[i] * msg2[i];
        decrypt_decode(dec, ct_out);
        auto e = ComputeError(exp, dec);
        PrintResult("HMultKS_L" + std::to_string(lvl), t, e,
                    param.NPToLevel(ct_out.GetNP()), slots);
        if (e.max_abs > 1e-3) {
          std::cerr << "FAIL: HMultKS_L" << lvl << std::endl;
          exit_code = 1;
        }
      }
    }
  }

  return exit_code;
}
