// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) XMX verify LM head + argmax (q4m-dec-E) for the LGRF DLL: the 256-GRF kernel of
// dgpu_esimd_q8_0_dpas_rows.hpp (NR 64, KS 8). In the main DLL's -fsycl-link image the B70 JIT drops grf_size<256> and
// this kernel spills (e2e 59 GPU1: ~+3 ms per verify round); here the spir64 image is linked from the TU object, so the
// property holds (as esimd_qwen4moe_moe_pf_v1_lgrf.cpp). Reached by dlsym from laiath_qwen4moe_lm_head_rows_q8_0_dpas_dgpu
// (main DLL), on the main DLL's active queue.
#define Q8DP_HEAD 1
#include "dgpu_esimd_q8_0_dpas_rows.hpp"
#include <exception>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

#ifndef Q8DP_ULT
extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);
static sycl::queue& q8dph_get_queue() {
  void* ptr = laiath_get_active_queue_ptr();
  if (!ptr) {
    std::fprintf(stderr, "[LAIATH-LGRF-Q8DPH] FATAL: main DLL active queue is null (laiath_gpu_init not called)\n");
    std::abort();
  }
  return *reinterpret_cast<sycl::queue*>(ptr);
}
#else
extern sycl::queue& get_queue();
static sycl::queue& q8dph_get_queue() { return get_queue(); }
#endif

extern "C" LAIATH_LGRF_API int laiath_qwen4moe_lm_head_rows_q8_0_dpas_lgrf(const uint16_t* sc, const int8_t* va, const float* x,
                                                                      float* logits, int32_t* argmax, int nrows, int ncols,
                                                                      int m) {
  try {
    return q8dp::head_run(q8dph_get_queue(), sc, va, x, logits, argmax, nrows, ncols, m);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] q8_0 dpas head error: %s\n", e.what()); return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] q8_0 dpas head error: %s\n", e.what()); return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH-LGRF] q8_0 dpas head unknown foreign exception\n"); return -3;
  }
}
