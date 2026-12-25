// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// MiniCPM5-2B (llama, hidden 2048) whole-decode-step megakernel entry (LAIATH engine integration example, not built here).
// One resident launch per token: 42 layers + final norm + lm_head + argmax; the token is read back.
// Kernel: mega_simt.hpp (plain SYCL SIMT, 32 WG x 512, grf 256). LAIATH_LLAMA_MEGA=1 selects it.
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "mega_simt.hpp"

extern sycl::queue& get_queue();

namespace {
struct MegaState {
  mega::LayerDesc* ld = nullptr; int ld_n = 0;
  std::vector<uint64_t> ld_host;
  float *ha = nullptr, *qkv = nullptr, *att = nullptr, *act = nullptr, *amv = nullptr;
  int* ami = nullptr;
  uint32_t* st = nullptr;   // [0] token, [16..31] hand-off counter line (+8 = error word)
  uint32_t* hpin = nullptr; // pinned readback (a pageable D2H costs ~0.5 ms per call on this stack)
  float* hin = nullptr;      // pinned staging of the input embedding (async H2D, no separate wait)
  uint32_t call = 0;
};
MegaState g_mega;
}

// layer_desc_host: n_layers x 64 u64 (mega::LayerDesc layout). hidden: device [2048], the
// embedding of the input token (used as the residual scratch). Returns 0 and *out_token, or <0.
extern "C" int laiath_mega_decode_llama(const uint64_t* layer_desc_host, int n_layers, float* hidden, const float* hidden_host,
                                        const uint8_t* lm_ql, const uint8_t* lm_qh, const uint8_t* lm_sc,
                                        const uint8_t* lm_d, const float* out_norm, int vocab, int eos_id,
                                        int mask_eos, float eps, float theta, int page_size, int pos,
                                        int* out_token) {
  if (!layer_desc_host || n_layers <= 0 || n_layers > 128 || !hidden || !lm_ql || !lm_qh || !lm_sc || !lm_d ||
      !out_norm || !out_token || page_size <= 0 || pos <= 0 || vocab <= 0)
    return -4;
  try {
    auto& q = get_queue();
    MegaState& s = g_mega;
    if (!s.st) {
      s.ha = sycl::malloc_device<float>(2048, q);
      s.qkv = sycl::malloc_device<float>(mega::QKV, q);
      s.att = sycl::malloc_device<float>(32 * 1040, q);
      s.act = sycl::malloc_device<float>(mega::FF, q);
      s.amv = sycl::malloc_device<float>(64, q);
      s.ami = sycl::malloc_device<int>(64, q);
      s.st = sycl::malloc_device<uint32_t>(64, q);
      s.hpin = sycl::malloc_host<uint32_t>(32, q);
      s.hin = sycl::malloc_host<float>(2048, q);
      if (!s.ha || !s.qkv || !s.att || !s.act || !s.amv || !s.ami || !s.st || !s.hpin || !s.hin) return -5;
      q.memset(s.st, 0, 64 * sizeof(uint32_t)).wait();
      s.call = 0;
    }
    const size_t nw = (size_t)n_layers * 64;
    if (s.ld_n != n_layers) {
      if (s.ld) sycl::free(s.ld, q);
      s.ld = sycl::malloc_device<mega::LayerDesc>(n_layers, q);
      if (!s.ld) return -5;
      s.ld_n = n_layers; s.ld_host.clear();
    }
    if (s.ld_host.size() != nw || std::memcmp(s.ld_host.data(), layer_desc_host, nw * 8) != 0) {
      s.ld_host.assign(layer_desc_host, layer_desc_host + nw);
      q.memcpy(s.ld, s.ld_host.data(), nw * 8).wait();
    }
    mega::Params P{};
    P.layers = s.ld; P.n_layers = n_layers;
    P.hb = hidden; P.ha = s.ha; P.qkv = s.qkv; P.att_part = s.att; P.act = s.act;
    P.am_val = s.amv; P.am_idx = s.ami; P.out_token = (int*)s.st;
    P.cnt = s.st + 16; P.call = s.call;
    P.block_table = nullptr; P.page_size = page_size; P.pos = pos;
    P.rope_cs = nullptr; P.theta = theta;
    P.lm_ql = lm_ql; P.lm_qh = lm_qh; P.lm_sc = lm_sc; P.lm_d = lm_d;
    P.out_norm = out_norm; P.vocab = vocab; P.eos_id = eos_id; P.mask_eos = mask_eos; P.eps = eps;
    P.stop = 0; P.dbg = 0;
    s.call += mega::n_handoffs(P);
    static const bool tm = std::getenv("LAIATH_MEGA_TIMING") && std::getenv("LAIATH_MEGA_TIMING")[0] == '1';
    const auto t0 = std::chrono::steady_clock::now();
    if (hidden_host) {   // in-order queue: the copy lands before the kernel starts
      std::memcpy(s.hin, hidden_host, 2048 * sizeof(float));
      q.memcpy(hidden, s.hin, 2048 * sizeof(float));
    }
    sycl::event ev = mega::launch(q, P);
    uint32_t* h = s.hpin;
    q.memcpy(h, s.st, 32 * sizeof(uint32_t)).wait();
    if (tm) {
      static double acc_wall = 0, acc_dev = 0; static int nacc = 0;
      acc_wall += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      try {
        acc_dev += (ev.get_profiling_info<sycl::info::event_profiling::command_end>() -
                    ev.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
      } catch (...) { acc_dev = -1e9; }
      if (++nacc == 64) {
        std::fprintf(stderr, "[mega-timing] per token us: launch+wait=%.1f device=%.1f (pos %d)\n", acc_wall / 64, acc_dev / 64, pos);
        acc_wall = acc_dev = 0; nacc = 0;
      }
    }
    if (h[16 + 8] != 0) { q.memset(s.st + 24, 0, 4).wait(); return -6; }  // a hand-off wait timed out
    *out_token = (int)h[0];
    return 0;
  } catch (...) {
    return -1;
  }
}
