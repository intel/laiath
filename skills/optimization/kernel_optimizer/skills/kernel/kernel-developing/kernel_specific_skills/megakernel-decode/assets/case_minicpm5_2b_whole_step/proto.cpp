// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Standalone prototype for mega_simt.hpp (build with -DMEGA_SIMT; the ESIMD mega_kernel.hpp is not shipped): random SoA weights of the MiniCPM5-2B shapes,
// synthetic paged bf16 KV, CPU reference for the first NL_CHECK layers + lm_head argmax,
// then timing of the full 42-layer step.
// usage: proto [pos] [nl_check] [iters]
#ifdef MEGA_SIMT
#include "mega_simt.hpp"
#else
#include "mega_kernel.hpp"
#endif
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
using namespace mega;

static std::mt19937 rng(1234);
static float urand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }
static uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
static float h2f(uint16_t h) { return (float)sycl::bit_cast<sycl::half>(h); }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

struct HostT { int type; int rows, cols; std::vector<uint8_t> a, b, c, d; };  // type 0 = Q4_K, 1 = Q6_K
static HostT make_t(int type, int rows, int cols, float dscale) {
  HostT t; t.type = type; t.rows = rows; t.cols = cols;
  const size_t nb = (size_t)rows * (cols / 256);
  if (type == 0) {
    t.a.resize(nb * 2); t.b.resize(nb * 2); t.c.resize(nb * 12); t.d.resize(nb * 128);
    for (size_t i = 0; i < nb; ++i) {
      uint16_t d = f2h(dscale * (0.5f + 0.5f * fabsf(urand()))), m = f2h(dscale * 8.f * (0.5f + 0.5f * fabsf(urand())));
      memcpy(&t.a[i * 2], &d, 2); memcpy(&t.b[i * 2], &m, 2);
    }
    for (auto& x : t.c) x = rng() & 0xFF;
    for (auto& x : t.d) x = rng() & 0xFF;
  } else {
    t.a.resize(nb * 128); t.b.resize(nb * 64); t.c.resize(nb * 16); t.d.resize(nb * 2);
    for (auto& x : t.a) x = rng() & 0xFF;
    for (auto& x : t.b) x = rng() & 0xFF;
    for (auto& x : t.c) x = (uint8_t)(int8_t)((int)(rng() % 64) - 32);
    for (size_t i = 0; i < nb; ++i) { uint16_t d = f2h(dscale * 0.1f * (0.5f + 0.5f * fabsf(urand()))); memcpy(&t.d[i * 2], &d, 2); }
  }
  return t;
}
// CPU dot of row n with x
static double cpu_row(const HostT& t, int n, const float* x) {
  const int BPR = t.cols / 256; double acc = 0;
  for (int b = 0; b < BPR; ++b) {
    const size_t bi = (size_t)n * BPR + b;
    if (t.type == 0) {
      uint16_t dh, mh; memcpy(&dh, &t.a[bi * 2], 2); memcpy(&mh, &t.b[bi * 2], 2);
      float d = h2f(dh), dm = h2f(mh);
      const uint8_t* s = &t.c[bi * 12]; const uint8_t* q = &t.d[bi * 128];
      float sc[8], mn[8];
      for (int j = 0; j < 4; ++j) { sc[j] = s[j] & 63; mn[j] = s[j + 4] & 63; }
      for (int j = 0; j < 4; ++j) { sc[4 + j] = (s[8 + j] & 0xF) | ((s[j] >> 6) << 4); mn[4 + j] = (s[8 + j] >> 4) | ((s[4 + j] >> 6) << 4); }
      for (int c = 0; c < 4; ++c) for (int l = 0; l < 32; ++l) {
        uint8_t by = q[c * 32 + l];
        float wlo = d * sc[2 * c] * (by & 0xF) - dm * mn[2 * c];
        float whi = d * sc[2 * c + 1] * (by >> 4) - dm * mn[2 * c + 1];
        acc += (double)wlo * x[b * 256 + (2 * c) * 32 + l] + (double)whi * x[b * 256 + (2 * c + 1) * 32 + l];
      }
    } else {
      uint16_t dh; memcpy(&dh, &t.d[bi * 2], 2); float d = h2f(dh);
      const uint8_t* ql = &t.a[bi * 128]; const uint8_t* qh = &t.b[bi * 64]; const int8_t* sc = (const int8_t*)&t.c[bi * 16];
      for (int c = 0; c < 2; ++c) for (int l = 0; l < 32; ++l) {
        uint8_t lo = ql[c * 64 + l], hi = ql[c * 64 + 32 + l], qv = qh[c * 32 + l];
        int f1 = (lo & 0xF) | ((qv & 3) << 4), f2 = (hi & 0xF) | (((qv >> 2) & 3) << 4);
        int f3 = (lo >> 4) | (((qv >> 4) & 3) << 4), f4 = (hi >> 4) | ((qv >> 6) << 4);
        int s0 = c * 8 + l / 16; int y0 = c * 128 + l;
        acc += (double)((f1 - 32) * (d * sc[s0])) * x[b * 256 + y0];
        acc += (double)((f2 - 32) * (d * sc[s0 + 2])) * x[b * 256 + y0 + 32];
        acc += (double)((f3 - 32) * (d * sc[s0 + 4])) * x[b * 256 + y0 + 64];
        acc += (double)((f4 - 32) * (d * sc[s0 + 6])) * x[b * 256 + y0 + 96];
      }
    }
  }
  return acc;
}
struct DevT { uint8_t *a, *b, *c, *d; };
static DevT up(sycl::queue& q, const HostT& t) {
  DevT r; auto cp = [&](const std::vector<uint8_t>& v) { uint8_t* p = sycl::malloc_device<uint8_t>(v.size(), q); q.memcpy(p, v.data(), v.size()); return p; };
  r.a = cp(t.a); r.b = cp(t.b); r.c = cp(t.c); r.d = cp(t.d); return r;
}

int main(int argc, char** argv) {
  const int pos = argc > 1 ? atoi(argv[1]) : 3600;
  const int nl_check = argc > 2 ? atoi(argv[2]) : 2;
  const int iters = argc > 3 ? atoi(argv[3]) : 50;
  const int NL = 42, VOC = 130560, PS = 64, MAXTOK = 8192 + 64;
  sycl::queue q{sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
  setvbuf(stdout, nullptr, _IOLBF, 0); printf("device %s pos %d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), pos);

  // host weights: 2 distinct layer variants (even: v/down Q6_K, odd: Q4_K)
  std::vector<std::vector<HostT>> HL(2);
  for (int v = 0; v < 2; ++v) {
    HL[v].push_back(make_t(0, 2048, 2048, 0.0004f));          // q
    HL[v].push_back(make_t(0, 256, 2048, 0.0004f));           // k
    HL[v].push_back(make_t(v == 0 ? 1 : 0, 256, 2048, 0.0004f));  // v
    HL[v].push_back(make_t(0, 2048, 2048, 0.0004f));          // o
    HL[v].push_back(make_t(0, 6144, 2048, 0.0004f));          // gate
    HL[v].push_back(make_t(0, 6144, 2048, 0.0004f));          // up
    HL[v].push_back(make_t(v == 0 ? 1 : 0, 2048, 6144, 0.0004f));  // down
  }
  HostT LMH = make_t(1, VOC, 2048, 0.004f);
  std::vector<float> anorm(2048), fnorm(2048), onorm(2048);
  for (int i = 0; i < 2048; ++i) { anorm[i] = 1.f + 0.2f * urand(); fnorm[i] = 1.f + 0.2f * urand(); onorm[i] = 1.f + 0.2f * urand(); }
  float* d_an = sycl::malloc_device<float>(2048, q); q.memcpy(d_an, anorm.data(), 8192);
  float* d_fn = sycl::malloc_device<float>(2048, q); q.memcpy(d_fn, fnorm.data(), 8192);
  float* d_on = sycl::malloc_device<float>(2048, q); q.memcpy(d_on, onorm.data(), 8192);

  // KV: random history, shuffled block table
  const int npages = MAXTOK / PS;
  std::vector<int32_t> bt(npages); for (int i = 0; i < npages; ++i) bt[i] = i; std::shuffle(bt.begin(), bt.end(), rng);
  int32_t* d_bt = sycl::malloc_device<int32_t>(npages, q); q.memcpy(d_bt, bt.data(), npages * 4);
  const size_t pool_elems = (size_t)npages * PS * 256;
  std::vector<uint16_t> kv0(pool_elems), kv1(pool_elems);
  for (size_t i = 0; i < pool_elems; ++i) { kv0[i] = f2bf(urand()); kv1[i] = f2bf(urand()); }

  std::vector<LayerDesc> LD(NL);
  std::vector<uint16_t*> KP(NL), VP(NL);
  for (int l = 0; l < NL; ++l) {
    const auto& hl = HL[l % 2];
    memset(&LD[l], 0, sizeof(LayerDesc));
    for (int t = 0; t < 7; ++t) {
      DevT dt = up(q, hl[t]);
      LD[l].f[4 * t] = (uint64_t)dt.a; LD[l].f[4 * t + 1] = (uint64_t)dt.b; LD[l].f[4 * t + 2] = (uint64_t)dt.c; LD[l].f[4 * t + 3] = (uint64_t)dt.d;
    }
    LD[l].f[28] = (hl[2].type == 1 ? 1 : 0) | (hl[6].type == 1 ? 2 : 0);
    LD[l].f[29] = (uint64_t)d_an; LD[l].f[30] = (uint64_t)d_fn;
    KP[l] = sycl::malloc_device<uint16_t>(pool_elems, q); VP[l] = sycl::malloc_device<uint16_t>(pool_elems, q);
    q.memcpy(KP[l], (l % 2 ? kv1 : kv0).data(), pool_elems * 2); q.memcpy(VP[l], (l % 2 ? kv0 : kv1).data(), pool_elems * 2);
    LD[l].f[31] = (uint64_t)KP[l]; LD[l].f[32] = (uint64_t)VP[l]; LD[l].f[33] = (uint64_t)d_bt;
  }
  LayerDesc* d_ld = sycl::malloc_device<LayerDesc>(NL, q); q.memcpy(d_ld, LD.data(), NL * sizeof(LayerDesc));
  DevT lm = up(q, LMH);

  // rope table
  std::vector<float> cs(128);
  for (int i = 0; i < 64; ++i) { double a = pos * pow(5.0e6, -2.0 * i / 128.0); cs[i] = (float)cos(a); cs[64 + i] = (float)sin(a); }
  float* d_cs = sycl::malloc_device<float>(128, q); q.memcpy(d_cs, cs.data(), 512);

  std::vector<float> h0(2048); for (auto& x : h0) x = urand();
  float* hb = sycl::malloc_device<float>(2048, q); float* ha = sycl::malloc_device<float>(2048, q);
  float* qkv = sycl::malloc_device<float>(2560, q); float* ap = sycl::malloc_device<float>(32 * 1040, q);
  float* act = sycl::malloc_device<float>(6144, q); float* amv = sycl::malloc_device<float>(32, q); int* ami = sycl::malloc_device<int>(32, q);
  int* tok = sycl::malloc_device<int>(1, q); uint32_t* cnt = sycl::malloc_device<uint32_t>(64, q); q.memset(cnt, 0, 256);
  q.wait();

  Params P{};
  P.layers = d_ld; P.hb = hb; P.ha = ha; P.qkv = qkv; P.att_part = ap; P.act = act; P.am_val = amv; P.am_idx = ami;
  P.out_token = tok; P.cnt = cnt; P.block_table = d_bt; P.page_size = PS; P.pos = pos; P.rope_cs = d_cs;
  P.lm_ql = lm.a; P.lm_qh = lm.b; P.lm_sc = lm.c; P.lm_d = lm.d; P.out_norm = d_on; P.vocab = VOC; P.eos_id = 2; P.mask_eos = 0; P.eps = 1e-6f;
#ifdef MEGA_SIMT
  P.theta = 5.0e6f; if (getenv("MEGA_ROPE_INK")) P.rope_cs = nullptr;
#endif
#ifdef MEGA_TS
  P.ts = sycl::malloc_device<uint64_t>(32 * 64 * 16 + 64, q); q.memset(P.ts, 0, (32 * 64 * 16 + 64) * 8).wait();
#endif
  uint32_t call = 0;

  // ---------- correctness: nl_check layers ----------
  {
    q.memcpy(hb, h0.data(), 8192).wait();
    if (getenv("MEGA_DBG")) P.dbg = atoi(getenv("MEGA_DBG"));
    if (getenv("MEGA_STOP")) P.stop = atoi(getenv("MEGA_STOP"));
    P.n_layers = nl_check; P.call = call; call += n_handoffs(P);
    launch(q, P).wait();
    { uint32_t c[16]; q.memcpy(c, cnt, 64).wait(); printf("after check launch: cnt %u (expect %u) err %u\n", c[0], 32u * call, c[8]); fflush(stdout); }
    std::vector<float> g_h(2048); q.memcpy(g_h.data(), hb, 8192).wait();
    int g_tok; q.memcpy(&g_tok, tok, 4).wait();
    // CPU
    std::vector<float> h = h0, x(2048), qv(2560), o(2048), a(6144), hA(2048);
    auto rmsn = [&](const std::vector<float>& v, const std::vector<float>& w, std::vector<float>& out) {
      double ss = 0; for (float f : v) ss += (double)f * f; float rs = 1.0f / sqrtf((float)(ss / 2048) + 1e-6f);
      for (int i = 0; i < 2048; ++i) out[i] = v[i] * rs * w[i]; };
    const float scale = 1.0f / sqrtf(128.f);
    std::vector<uint16_t> kh(npages * PS * 256), vh(npages * PS * 256);
    for (int l = 0; l < nl_check; ++l) {
      const auto& hl = HL[l % 2];
      const auto& KH = (l % 2 ? kv1 : kv0); const auto& VH = (l % 2 ? kv0 : kv1);
      rmsn(h, anorm, x);
      for (int r = 0; r < 2048; ++r) qv[r] = cpu_row(hl[0], r, x.data());
      for (int r = 0; r < 256; ++r) qv[2048 + r] = cpu_row(hl[1], r, x.data());
      for (int r = 0; r < 256; ++r) qv[2304 + r] = cpu_row(hl[2], r, x.data());
      std::vector<float> att(2048);
      for (int hk = 0; hk < 2; ++hk) {
        float kn[128], vn[128];
        for (int i = 0; i < 64; ++i) {
          float x0 = qv[2048 + hk * 128 + i], x1 = qv[2048 + hk * 128 + 64 + i];
          kn[i] = bf2f(f2bf(x0 * cs[i] - x1 * cs[64 + i])); kn[64 + i] = bf2f(f2bf(x0 * cs[64 + i] + x1 * cs[i]));
        }
        for (int i = 0; i < 128; ++i) vn[i] = bf2f(f2bf(qv[2304 + hk * 128 + i]));
        for (int j = 0; j < 8; ++j) {
          int hq = hk * 8 + j; float qr[128];
          for (int i = 0; i < 64; ++i) {
            float x0 = qv[hq * 128 + i], x1 = qv[hq * 128 + 64 + i];
            qr[i] = (x0 * cs[i] - x1 * cs[64 + i]) * scale; qr[64 + i] = (x0 * cs[64 + i] + x1 * cs[i]) * scale;
          }
          std::vector<double> s(pos + 1);
          double mx = -1e300;
          for (int t = 0; t <= pos; ++t) {
            double dd = 0;
            if (t < pos) { size_t row = (size_t)bt[t / PS] * PS + t % PS; for (int i = 0; i < 128; ++i) dd += qr[i] * bf2f(KH[row * 256 + hk * 128 + i]); }
            else for (int i = 0; i < 128; ++i) dd += qr[i] * kn[i];
            s[t] = dd; mx = std::max(mx, dd);
          }
          double den = 0; std::vector<double> ov(128, 0);
          for (int t = 0; t <= pos; ++t) {
            double pp = exp(s[t] - mx); den += pp;
            if (t < pos) { size_t row = (size_t)bt[t / PS] * PS + t % PS; for (int i = 0; i < 128; ++i) ov[i] += pp * bf2f(VH[row * 256 + hk * 128 + i]); }
            else for (int i = 0; i < 128; ++i) ov[i] += pp * vn[i];
          }
          for (int i = 0; i < 128; ++i) att[hq * 128 + i] = (float)(ov[i] / den);
        }
      }
      for (int r = 0; r < 2048; ++r) hA[r] = h[r] + (float)cpu_row(hl[3], r, att.data());
      rmsn(hA, fnorm, x);
      for (int r = 0; r < 6144; ++r) { double gg = cpu_row(hl[4], r, x.data()), uu = cpu_row(hl[5], r, x.data()); a[r] = (float)(gg / (1 + exp(-gg)) * uu); }
      for (int r = 0; r < 2048; ++r) h[r] = hA[r] + (float)cpu_row(hl[6], r, a.data());
    }
    double md = 0, mref = 0;
    for (int i = 0; i < 2048; ++i) { md = std::max(md, (double)fabsf(g_h[i] - h[i])); mref = std::max(mref, (double)fabsf(h[i])); }
    rmsn(h, onorm, x);
    int ctok = 0; double cb = -1e300;
    for (int r = 0; r < VOC; ++r) { double y = cpu_row(LMH, r, x.data()); if (y > cb) { cb = y; ctok = r; } }
    printf("check %d layers: hidden max|diff| %.3e (max|ref| %.3e, rel %.2e); token gpu %d cpu %d %s\n", nl_check, md, mref, md / mref, g_tok, ctok,
           (md / mref < 2e-3 && g_tok == ctok) ? "PASS" : "FAIL");
  }

  if (getenv("MEGA_STOP")) return 0;
  // ---------- stage breakdown ----------
  auto timeit = [&](int nl, int stop, int n) {
    P.n_layers = nl; P.stop = stop; double tot = 0;
    for (int i = 0; i < n + 2; ++i) { q.memcpy(hb, h0.data(), 8192); P.call = call; call += n_handoffs(P); auto e = launch(q, P); e.wait();
      if (i >= 2) tot += (e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e3; }
    uint32_t c[16]; q.memcpy(c, cnt, 64).wait(); if (c[8]) { printf("ERR timeout flag %u\n", c[8]); q.memset(cnt + 8, 0, 4).wait(); }
    return tot / n; };
  if (getenv("MEGA_T10")) { int st = atoi(getenv("MEGA_T10")); int nl = getenv("MEGA_NL") ? atoi(getenv("MEGA_NL")) : 42; double t = timeit(nl, st, 10); printf("T10 nl=%d ", nl); printf("T10 stop=%d dbg=%d: %.1f us (%.2f us/layer)\n", st, P.dbg, t, t / 42); return 0; }
  { double t0 = timeit(0, 0, 10);
    printf("lm_head only (0 layers): %.1f us\n", t0);
    double prev = t0; const char* nm[] = {"", "A norm+QKV", "B attention", "C merge+o", "D norm+gate/up", "E down"};
    for (int st = 2; st <= 6; ++st) { double t = timeit(42, st == 6 ? 0 : st, 10); printf("42 layers through stage %-16s: %8.1f us (+%.1f us/layer)\n", nm[st - 1], t, (t - prev) / 42); prev = t; }
  }
  { double t = timeit(42, 10, 10); printf("42 layers, all stages but no work (norm + merge + syncs only): %.1f us (%.1f us/layer, %.2f us/hand-off)\n", t, t / 42, t / 211); }
  P.stop = 0;
  if (getenv("MEGA_PERLAYER")) {
    // one launch per layer (lm_head shrunk to 16 rows) + one lm_head launch; all enqueued, one wait
    double best = 1e30, devsum_best = 0;
    for (int rep = 0; rep < 23; ++rep) {
      q.memcpy(hb, h0.data(), 8192).wait();
      std::vector<sycl::event> ev;
      auto t0 = std::chrono::steady_clock::now();
      for (int l = 0; l < NL; ++l) {
        Params Q = P; Q.layers = d_ld + l; Q.n_layers = 1; Q.vocab = 16; Q.stop = 0; Q.call = call; call += n_handoffs(Q);
        ev.push_back(launch(q, Q));
      }
      { Params Q = P; Q.n_layers = 0; Q.stop = 0; Q.call = call; call += n_handoffs(Q); ev.push_back(launch(q, Q)); }
      q.wait();
      const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      const double span = (ev.back().get_profiling_info<sycl::info::event_profiling::command_end>() -
                           ev.front().get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e3;
      double ds = 0; for (auto& e : ev) ds += (e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e3;
      if (rep >= 3 && span < best) { best = span; devsum_best = ds; }
      if (rep == 22) printf("PERLAYER: 43 launches: device span %.1f us (best), sum of kernel times %.1f us, last host wall %.1f us\n", best, devsum_best, wall);
    }
    return 0;
  }
  // ---------- timing: 42 layers ----------
  P.n_layers = NL;
  if (getenv("MEGA_EMPTY")) { P.n_layers = 0; P.vocab = 16; }
  for (int i = 0; i < 3; ++i) { q.memcpy(hb, h0.data(), 8192); P.call = call; call += n_handoffs(P); launch(q, P); }
  q.wait();
  double tot = 0, mn = 1e9, wall = 0, last_us = 0;
  for (int i = 0; i < iters; ++i) {
    q.memcpy(hb, h0.data(), 8192).wait();
    auto tw = std::chrono::steady_clock::now();
    P.call = call; call += n_handoffs(P);
    auto e = launch(q, P);
    { static int* tkp = sycl::malloc_host<int>(1, q); if (getenv("MEGA_PAGEABLE")) { int tk; q.memcpy(&tk, tok, 4).wait(); } else q.memcpy(tkp, tok, 4).wait(); }
    wall += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw).count();
    double us = (e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e3;
    tot += us; mn = std::min(mn, us); last_us = us;
  }
#ifdef MEGA_TS
  {
    std::vector<uint64_t> H(32 * 64 * 16 + 64); q.memcpy(H.data(), P.ts, H.size() * 8).wait();
    uint64_t k0 = ~0ull, k1 = 0; for (int w = 0; w < 32; ++w) { k0 = std::min(k0, H[32 * 1024 + 2 * w]); k1 = std::max(k1, H[32 * 1024 + 2 * w + 1]); }
    // ticks per us from the last launch's event time
    const double tpu = (double)(k1 - k0) / last_us;
    printf("TS: kernel span %.1f us (event %.1f), %.1f ticks/us\n", (k1 - k0) / tpu, last_us, tpu);
    const char* nm[] = {"A", "B", "C", "D", "E"};
    double sw[5] = {}, smax[5] = {}, swait[5] = {}, sper[5] = {};
    const int NLr = P.n_layers;
    for (int l = 0; l < NLr; ++l) for (int st = 0; st < 5; ++st) {
      double mx = 0, mnstart = 1e30, mnnext = 1e30;
      for (int w = 0; w < 32; ++w) {
        const uint64_t* t = &H[((size_t)w * 64 + l) * 16];
        const double wk = (double)(t[2 * st + 1] - t[2 * st]) / tpu; sw[st] += wk / 32; mx = std::max(mx, wk);
        uint64_t nx = st < 4 ? t[2 * st + 2] : (l + 1 < NLr ? H[((size_t)w * 64 + l + 1) * 16] : 0);
        if (nx) swait[st] += (double)(nx - t[2 * st + 1]) / tpu / 32;
        mnstart = std::min(mnstart, (double)t[2 * st]); if (nx) mnnext = std::min(mnnext, (double)nx);
      }
      smax[st] += mx; if (mnnext < 1e30) sper[st] += (mnnext - mnstart) / tpu;
    }
    for (int st = 0; st < 5; ++st) printf("TS stage %s: work avg %.2f us, work max(WG) %.2f us, start->next-start %.2f us, end->next-start (sync) avg %.2f us  [per layer]\n",
                                          nm[st], sw[st] / NLr, smax[st] / NLr, sper[st] / (NLr - 1) , swait[st] / NLr);
    {
      // sub-phases: (from slot, to slot, name)
      const int sp[][2] = {{0, 10}, {10, 1}, {2, 11}, {11, 12}, {12, 3}, {4, 13}, {13, 5}, {6, 14}, {14, 7}, {8, 15}, {15, 9}};
      const char* sn[] = {"A norm", "A gemv+epi", "B setup(q,rope,kvnew)", "B loop", "B reduce+store", "C merge", "C gemv+epi", "D norm", "D gemv+epi", "E act copy", "E gemv+epi"};
      for (int k = 0; k < 11; ++k) { double a = 0, mx = 0;
        for (int l = 0; l < NLr; ++l) { double lm = 0; for (int w = 0; w < 32; ++w) { const uint64_t* t = &H[((size_t)w * 64 + l) * 16];
          const double d = ((double)t[sp[k][1]] - (double)t[sp[k][0]]) / tpu; a += d / 32; lm = std::max(lm, d); } mx += lm; }
        printf("TS   %-24s avg %6.2f us  max(WG) %6.2f us\n", sn[k], a / NLr, mx / NLr); }
    }
    double l0 = 1e30, l1 = 0; for (int w = 0; w < 32; ++w) { l0 = std::min(l0, (double)H[((size_t)w * 64 + NLr - 1) * 16 + 9]); }
    printf("TS: kernel start -> layer0 A start %.2f us; last E end -> kernel end %.1f us (lm_head)\n",
           ([&]{ double m = 1e30; for (int w = 0; w < 32; ++w) m = std::min(m, (double)H[(size_t)w * 1024]); return (m - k0) / tpu; })(), (k1 - l0) / tpu);
  }
#endif
  const double bytes = 42.0 * (2.36e6 + 0.295e6 + 0.36e6 + 2.36e6 + 2 * 7.08e6 + 8.7e6) + 219.4e6 + 42.0 * (double)pos * 1024;
  printf("host launch+wait wall avg %.1f us\n", wall / iters);
  printf("42 layers + lm_head: avg %.1f us, min %.1f us -> %.1f tok/s (device only); bytes %.1f MB -> %.0f GB/s (%.1f%% of 586.7)\n",
         tot / iters, mn, 1e6 / (tot / iters), bytes / 1e6, bytes / (tot / iters) / 1e3, bytes / (tot / iters) / 1e3 / 586.7 * 100);
  return 0;
}
