// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ib.cpp: standalone check / cold bench for the qwen4moe idx_attn m-row verify kernels (df2-idx-opt work).
//   ib check <pos> <m>            : AR m=1 chain vs mrow2 (bitwise) vs new (tol + selection + oracle)
//   ib inv <P>                    : m-invariance / R2R of the new kernel for the row at position P
//   ib bench <pos> <m> <iters> <reps> <variants...>   variants: base | new | ar
// Random data (fixed seeds), max_ctx 5120 (80 pages of 64, random page permutation), NSET cold sets rotated per call
// plus a 96 MB L3 flush kernel before every call. Timing = end(marker after) - end(flush) on an in-order profiling queue.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static sycl::queue* g_q = nullptr;
sycl::queue& get_queue() { return *g_q; }
extern "C" const char* laiath_diag_getenv(const char* n) { return std::getenv(n); }
#include "ffi.h"
std::atomic<uint64_t> g_laiath_kernel_submit_count{0};
#include "esimd_qwen4moe_idx_attn_decode.cpp"
#include "esimd_qwen4moe_idx_attn_mrow2.cpp"
#ifdef IDX_NEW
#include IDX_NEW
#endif

using std::vector;
#ifdef IDX_NEW
constexpr int IDXN_CTR_U32 = 128;
static size_t idxn_scratch_f32(int max_ctx) { return q4iv::VROW_SCRATCH_FIXED_F32 + 8 * (size_t)q4iv::vrow_ld_s(max_ctx); }
static std::vector<int> idxn_sel_rows(float* scr, int, int pos, int t, const int32_t* hbt, int) {
  int p = pos + t, nv = (p + 1) >> 2;
  std::vector<int> r;
  auto row = [&](int q) { return (hbt[q >> 6]) * 64 + (q & 63); };
  if (p < q4iv::VPOS_MAX) {
    std::vector<uint8_t> f(nv);
    if (nv) g_q->memcpy(f.data(), (char*)scr + q4iv::W_FL + (size_t)t * q4iv::FLROW, nv).wait();
    for (int g = 0; g < nv; ++g) if (f[g]) for (int i = 0; i < 4; ++i) r.push_back(row(4 * g + i));
    for (int q = 4 * nv; q <= p; ++q) r.push_back(row(q));
  } else {
    int ng = std::min(nv, 512), ns = 4 * ng + ((p + 1) & 3);
    std::vector<int32_t> s(ns);
    g_q->memcpy(s.data(), (int32_t*)((char*)scr + q4iv::W_SEL) + (size_t)t * 4096, ns * 4).wait();
    r.assign(s.begin(), s.end());
  }
  std::sort(r.begin(), r.end());
  return r;
}
#endif
#ifndef IB_MAXCTX
#define IB_MAXCTX 5120
#endif
constexpr int HIDDEN = 2048, NH = 16, NKV = 2, HD = 256, KVS = 512, PAGE = 64, TOPG = 512, MAXCTX = IB_MAXCTX;
constexpr int NB = MAXCTX / PAGE, ROWS = NB * PAGE, IDXROW = 256, QD = 512, KD = 128, OUTROW = NH * HD;
constexpr int MR = 8;   // max rows per bench call
static int NSET = 6;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t x) : s(x * 0x9E3779B97F4A7C15ull | 1) {}
  uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
  float normal() {
    double u1 = (next() >> 11) / 9007199254740992.0, u2 = (next() >> 11) / 9007199254740992.0;
    return (float)(std::sqrt(-2.0 * std::log(1.0 - u1)) * std::cos(6.283185307179586 * u2));
  }
};
static uint16_t bf16(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

template <class T> static T* dalloc(size_t n) { return sycl::malloc_device<T>(n, *g_q); }
template <class T> static T* up(const vector<T>& v) { T* p = dalloc<T>(v.size()); g_q->memcpy(p, v.data(), v.size() * sizeof(T)).wait(); return p; }
template <class T> static vector<T> down(const T* p, size_t n) { vector<T> v(n); g_q->memcpy(v.data(), p, n * sizeof(T)).wait(); return v; }

struct Set { uint16_t *iq, *ik, *pool, *kp, *vp; };
struct Ctx {
  vector<Set> sets; float *qn, *kn; int32_t* bt; float *x, *fq;   // x [MR][2048], fq [MR][16*256]
  vector<float> hx, hfq; vector<int32_t> hbt; vector<uint16_t> hkp0, hvp0;   // host copies of set 0 KV
  float *scr_b, *scr_ar, *out; uint32_t *ctr_b, *ctr_ar; int ld_s;
  float* scr_n; uint32_t* ctr_n; size_t scr_n_f;
  uint32_t* flush; size_t flush_n;
};

static void fill_x(Ctx& c, uint64_t seed) {
  Rng r(seed);
  for (auto& v : c.hx) v = r.normal();
  { const char* e = std::getenv("FQS"); const float fs = e ? (float)atof(e) : 1.f;
    for (auto& v : c.hfq) v = fs * r.normal(); }
  g_q->memcpy(c.x, c.hx.data(), c.hx.size() * 4).wait();
  g_q->memcpy(c.fq, c.hfq.data(), c.hfq.size() * 4).wait();
}

static Ctx setup() {
  Ctx c;
  Rng r(0x1DA74D52);
  c.hbt.resize(NB);
  for (int i = 0; i < NB; ++i) c.hbt[i] = i;
  for (int i = NB - 1; i > 0; --i) std::swap(c.hbt[i], c.hbt[r.next() % (i + 1)]);
  c.bt = up(c.hbt);
  vector<float> qn(KD), kn(KD);
  for (auto& v : qn) v = 0.8f + 0.4f * (float)((r.next() >> 40) / 16777216.0);
  for (auto& v : kn) v = 0.8f + 0.4f * (float)((r.next() >> 40) / 16777216.0);
  c.qn = up(qn); c.kn = up(kn);
  for (int s = 0; s < NSET; ++s) {
    Rng rs(0x5EED0000 + s);
    vector<uint16_t> w((size_t)QD * HIDDEN), wk((size_t)KD * HIDDEN), pool((size_t)ROWS * IDXROW), kv((size_t)ROWS * KVS);
    for (auto& v : w) v = bf16(0.03f * rs.normal());
    for (auto& v : wk) v = bf16(0.03f * rs.normal());
    for (auto& v : pool) v = bf16(rs.normal());
    Set st;
    st.iq = up(w); st.ik = up(wk); st.pool = up(pool);
    for (auto& v : kv) v = bf16(rs.normal());
    st.kp = up(kv); if (s == 0) c.hkp0 = kv;
    for (auto& v : kv) v = bf16(rs.normal());
    st.vp = up(kv); if (s == 0) c.hvp0 = kv;
    c.sets.push_back(st);
  }
  c.hx.resize((size_t)MR * HIDDEN); c.hfq.resize((size_t)MR * OUTROW);
  c.x = dalloc<float>(c.hx.size()); c.fq = dalloc<float>(c.hfq.size());
  fill_x(c, 77);
  c.ld_s = (MAXCTX / 4 + 63) / 64 * 64 + 64;
  size_t nb = 714752 + 5 * (size_t)c.ld_s, nar = 145408 + (MAXCTX / 4 + 63) / 64 * 64 + 64;
  c.scr_b = dalloc<float>(nb); c.scr_ar = dalloc<float>(nar * MR);
  c.ctr_b = dalloc<uint32_t>(128); c.ctr_ar = dalloc<uint32_t>(128);
  g_q->memset(c.ctr_b, 0, 512).wait(); g_q->memset(c.ctr_ar, 0, 512).wait();
  c.out = dalloc<float>((size_t)MR * OUTROW);
#ifdef IDX_NEW
  c.scr_n_f = idxn_scratch_f32(MAXCTX); c.scr_n = dalloc<float>(c.scr_n_f);
  c.ctr_n = dalloc<uint32_t>(IDXN_CTR_U32); g_q->memset(c.ctr_n, 0, IDXN_CTR_U32 * 4).wait();
#endif
  c.flush_n = (size_t)96 << 18;   // 96 MB of u32
  c.flush = dalloc<uint32_t>(c.flush_n); g_q->memset(c.flush, 1, c.flush_n * 4).wait();
  return c;
}

static sycl::event flush_l3(Ctx& c) {
  static const bool nofl = getenv("IB_NOFLUSH") != nullptr;
  uint32_t* f = c.flush; size_t n = nofl ? 16 : c.flush_n / 16;
  return g_q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
    const sycl::vec<uint32_t, 16>* p = (const sycl::vec<uint32_t, 16>*)f;
    sycl::vec<uint32_t, 16> v = p[i];
    uint32_t s = v[0] ^ v[5] ^ v[10] ^ v[15];
    if (s == 0x12345678u) f[0] = s;
  });
}

constexpr float FREQB = 1e7f, EPSI = 1e-6f, SCALE = 0.0625f;
// base = shipped mrow2 schedule (engine chunking for m > 5: balanced chunks of <= 5 rows in row order)
static int run_base(Ctx& c, const Set& s, int pos, int m) {
  int n_ch = (m + 4) / 5, r0 = 0;
  for (int ci = 0; ci < n_ch; ++ci) {
    int mc = m / n_ch + (ci < m % n_ch ? 1 : 0);
    int rc = laiath_qwen4moe_idx_attn_mrow2(mc, c.x + (size_t)r0 * HIDDEN, s.iq, s.ik, c.qn, c.kn, s.pool, c.bt, 0, NB, PAGE,
                                            c.fq + (size_t)r0 * OUTROW, s.kp, s.vp, KVS, ROWS, pos + r0, TOPG, NH, NKV,
                                            HIDDEN, 64, FREQB, EPSI, SCALE, c.out + (size_t)r0 * OUTROW, c.scr_b, c.ld_s,
                                            c.ctr_b, 4, 1);
    if (rc) return rc;
    r0 += mc;
  }
  return 0;
}
static int run_ar(Ctx& c, const Set& s, int pos, int m) {
  size_t nar = 145408 + (MAXCTX / 4 + 63) / 64 * 64 + 64;
  for (int t = 0; t < m; ++t) {
    int rc = laiath_qwen4moe_idx_attn_decode(c.x + (size_t)t * HIDDEN, s.iq, s.ik, c.qn, c.kn, s.pool, c.bt, 0, NB, PAGE,
                                             c.fq + (size_t)t * OUTROW, s.kp, s.vp, KVS, ROWS, pos + t, TOPG, NH, NKV,
                                             HIDDEN, 64, FREQB, EPSI, SCALE, c.out + (size_t)t * OUTROW, c.scr_ar + t * 0 * nar,
                                             c.ctr_ar);
    if (rc) return rc;
  }
  return 0;
}
static int run_new(Ctx& c, const Set& s, int pos, int m) {
#ifdef IDX_NEW
  return laiath_qwen4moe_idx_attn_vrow(m, c.x, s.iq, s.ik, c.qn, c.kn, s.pool, c.bt, 0, NB, PAGE, c.fq, s.kp, s.vp, KVS,
                                       ROWS, pos, TOPG, NH, NKV, HIDDEN, 64, FREQB, EPSI, SCALE, c.out, c.scr_n, MAXCTX,
                                       c.ctr_n);
#else
  (void)c; (void)s; (void)pos; (void)m; return -99;
#endif
}
static int run_v(const std::string& v, Ctx& c, const Set& s, int pos, int m) {
  if (v == "base") return run_base(c, s, pos, m);
  if (v == "ar") return run_ar(c, s, pos, m);
  if (v == "new") return run_new(c, s, pos, m);
  fprintf(stderr, "bad variant %s\n", v.c_str()); exit(2);
}

// selected physical rows of row t from the mrow2 scratch (rank order), as a sorted list
static vector<int> base_sel(Ctx& c, int pos, int t) {
  int p = pos + t, nv = (p + 1) >> 2, ng = std::min(nv, TOPG), ns = 4 * ng + ((p + 1) & 3);
  vector<int32_t> s = down((const int32_t*)((char*)c.scr_b + 32768) + (size_t)t * 4096, ns);
  vector<int> r(s.begin(), s.end()); std::sort(r.begin(), r.end()); return r;
}
// f64 host oracle of the sparse FA of one row given its selected physical rows
static vector<double> oracle(Ctx& c, int t, const vector<int>& sel) {
  vector<double> o(OUTROW, 0.0);
  const float* q = c.hfq.data() + (size_t)t * OUTROW;
  for (int h = 0; h < NH; ++h) {
    int kvh = h / 8; vector<double> sc(sel.size()); double mx = -1e300;
    for (size_t j = 0; j < sel.size(); ++j) {
      const uint16_t* k = c.hkp0.data() + (size_t)sel[j] * KVS + kvh * HD; double d = 0;
      for (int i = 0; i < HD; ++i) d += (double)q[h * HD + i] * bf2f(k[i]);
      sc[j] = d * SCALE; mx = std::max(mx, sc[j]);
    }
    double l = 0; for (auto& v : sc) { v = std::exp(v - mx); l += v; }
    for (size_t j = 0; j < sel.size(); ++j) {
      const uint16_t* vv = c.hvp0.data() + (size_t)sel[j] * KVS + kvh * HD;
      for (int i = 0; i < HD; ++i) o[h * HD + i] += sc[j] / l * bf2f(vv[i]);
    }
  }
  return o;
}
struct Err { double mabs = 0, mrel = 0; };
static Err err(const float* a, const double* b, int n) {
  Err e; for (int i = 0; i < n; ++i) { double d = std::fabs(a[i] - b[i]); e.mabs = std::max(e.mabs, d); e.mrel = std::max(e.mrel, d / (std::fabs(b[i]) + 1e-3)); } return e;
}

static int cmd_check(Ctx& c, int pos, int m) {
  const Set& s = c.sets[0];
  vector<uint16_t> pool0 = down(s.pool, (size_t)ROWS * IDXROW);
  auto reset_pool = [&]() { g_q->memcpy(s.pool, pool0.data(), pool0.size() * 2).wait(); };
  reset_pool();
  if (run_ar(c, s, pos, m)) { printf("ar rc!=0\n"); return 1; }
  g_q->wait();
  vector<float> oar = down(c.out, (size_t)m * OUTROW);
  vector<uint16_t> pool_ar = down(s.pool, pool0.size());
  reset_pool();
  if (run_base(c, s, pos, m)) { printf("base rc!=0\n"); return 1; }
  g_q->wait();
  vector<float> ob = down(c.out, (size_t)m * OUTROW);
  vector<uint16_t> pool_b = down(s.pool, pool0.size());
  bool beq = !memcmp(oar.data(), ob.data(), ob.size() * 4), peq = pool_ar == pool_b;
  printf("pos %d m %d: base vs AR bitwise out=%d pool=%d\n", pos, m, (int)beq, (int)peq);
  // selections of base (chunked like the engine for m > 5: run row-chunk-wise to read each row's sel)
  vector<vector<int>> sels(m);
  {
    int n_ch = (m + 4) / 5, r0 = 0;
    for (int ci = 0; ci < n_ch; ++ci) {
      int mc = m / n_ch + (ci < m % n_ch ? 1 : 0);
      reset_pool(); if (r0) run_base(c, s, pos, r0);   // pools as the engine has them
      laiath_qwen4moe_idx_attn_mrow2(mc, c.x + (size_t)r0 * HIDDEN, s.iq, s.ik, c.qn, c.kn, s.pool, c.bt, 0, NB, PAGE,
                                     c.fq + (size_t)r0 * OUTROW, s.kp, s.vp, KVS, ROWS, pos + r0, TOPG, NH, NKV, HIDDEN, 64,
                                     FREQB, EPSI, SCALE, c.out + (size_t)r0 * OUTROW, c.scr_b, c.ld_s, c.ctr_b, 4, 1);
      g_q->wait();
      for (int t = 0; t < mc; ++t) sels[r0 + t] = base_sel(c, pos + r0, t);
      r0 += mc;
    }
  }
  Err ear_all;
  vector<vector<double>> orc(m);
  for (int t = 0; t < m; ++t) {
    orc[t] = oracle(c, t, sels[t]);
    Err e = err(oar.data() + (size_t)t * OUTROW, orc[t].data(), OUTROW);
    ear_all.mabs = std::max(ear_all.mabs, e.mabs); ear_all.mrel = std::max(ear_all.mrel, e.mrel);
  }
  printf("  AR vs f64 oracle: max_abs %.3e max_rel %.3e\n", ear_all.mabs, ear_all.mrel);
#ifdef IDX_NEW
  reset_pool();
  if (run_new(c, s, pos, m)) { printf("new rc!=0\n"); return 1; }
  g_q->wait();
  vector<float> on = down(c.out, (size_t)m * OUTROW);
  vector<uint16_t> pool_n = down(s.pool, pool0.size());
  if (const char* fo = getenv("IB_OUT")) {   // raw new-output dump (bitwise A/B between binaries)
    char fn[512]; snprintf(fn, sizeof fn, "%s_%d_%d.bin", fo, pos, m);
    FILE* f = fopen(fn, "wb"); if (f) { fwrite(on.data(), 4, on.size(), f); fclose(f); }
  }
  Err en, enar; int nan = 0;
  for (int t = 0; t < m; ++t) {
    Err e = err(on.data() + (size_t)t * OUTROW, orc[t].data(), OUTROW);
    en.mabs = std::max(en.mabs, e.mabs); en.mrel = std::max(en.mrel, e.mrel);
    vector<double> ard(oar.begin() + (size_t)t * OUTROW, oar.begin() + (size_t)(t + 1) * OUTROW);
    Err e2 = err(on.data() + (size_t)t * OUTROW, ard.data(), OUTROW);
    enar.mabs = std::max(enar.mabs, e2.mabs); enar.mrel = std::max(enar.mrel, e2.mrel);
  }
  for (float v : on) if (!std::isfinite(v)) ++nan;
  if (getenv("IB_DBG")) {
    int hh = atoi(getenv("IB_DBG"));

    vector<float> pm = down((float*)((char*)c.scr_n + q4iv::W_PMV), q4iv::PMV_ROW);
    printf("   pm c0:"); for (int k = 0; k < 16; ++k) printf(" %.3f", pm[k * 128]); printf("\n");
    vector<int> sl = sels[0]; std::vector<char> isel(ROWS, 0); for (int r : sl) isel[r] = 1;
    const float* q = c.hfq.data();
    for (int ch = 0; ch <= pos / 64; ++ch) {
      double mx = -1e300, l = 0; vector<double> scv;
      for (int pp = ch * 64; pp < ch * 64 + 64 && pp <= pos; ++pp) {
        int r = c.hbt[pp >> 6] * 64 + (pp & 63); if (!isel[r]) continue;
        const uint16_t* k = c.hkp0.data() + (size_t)r * KVS + (hh / 8) * HD; double d = 0;
        for (int i = 0; i < HD; ++i) d += (double)q[hh * HD + i] * bf2f(k[i]);
        scv.push_back(d * SCALE); mx = std::max(mx, d * SCALE);
      }
      for (double v : scv) l += std::exp(v - mx);
      if (getenv("IB_DBGQ") && ch < 3) { double qs[4] = {0,0,0,0}; double qx[4]={0,0,0,0};
        for (int pp = ch * 64; pp < ch * 64 + 64 && pp <= pos; ++pp) { int r = c.hbt[pp >> 6] * 64 + (pp & 63); if (!isel[r]) continue;
          const uint16_t* k = c.hkp0.data() + (size_t)r * KVS + (hh / 8) * HD; double d = 0;
          for (int i = 0; i < HD; ++i) d += (double)q[hh * HD + i] * bf2f(k[i]);
          double e = std::exp(d * SCALE - mx); qs[(pp & 63) / 16] += e; int lane=(pp&15); if (lane<8) qx[(pp&63)/16] += 0; }
        printf("   ch %d quarter sums %.5f %.5f %.5f %.5f\n", ch, qs[0], qs[1], qs[2], qs[3]);
        // per position e
        printf("   e:"); for (int pp = ch * 64; pp < ch * 64 + 64 && pp <= pos; ++pp) { int r = c.hbt[pp >> 6] * 64 + (pp & 63); double e=0; if (isel[r]) {
          const uint16_t* k = c.hkp0.data() + (size_t)r * KVS + (hh / 8) * HD; double d = 0;
          for (int i = 0; i < HD; ++i) d += (double)q[hh * HD + i] * bf2f(k[i]); e = std::exp(d*SCALE-mx);} printf(" %.4f", e); } printf("\n"); }
      float gm = pm[(hh * 2) * 128 + ch], gl = pm[(hh * 2 + 1) * 128 + ch];
      if (std::fabs(gm - mx) > 1e-4 || std::fabs(gl - l) > 1e-3 * l) printf("   head %d chunk %d: m gpu %.5f host %.5f  l gpu %.5f host %.5f (n %zu)\n", hh, ch, gm, mx, gl, l, scv.size());
    }
  }
  if (getenv("IB_DBG")) for (int h = 0; h < NH; ++h) {
    Err e = err(on.data() + h * HD, orc[0].data() + h * HD, HD);
    printf("   row0 head %d err %.3e  new[0..3] %.5f %.5f %.5f  orc %.5f %.5f %.5f\n", h, e.mabs, on[h*HD], on[h*HD+1], on[h*HD+16], orc[0][h*HD], orc[0][h*HD+1], orc[0][h*HD+16]);
  }
  int seldiff = 0;
  for (int t = 0; t < m; ++t) {
    vector<int> sn = idxn_sel_rows(c.scr_n, MAXCTX, pos, t, c.hbt.data(), NB);
    if (sn != sels[t]) { ++seldiff; printf("  row %d: selection differs (new %zu vs base %zu rows)\n", t, sn.size(), sels[t].size()); }
  }
  printf("  new vs f64 oracle: max_abs %.3e max_rel %.3e | new vs AR: max_abs %.3e max_rel %.3e | nonfinite %d | "
         "pool==AR %d | selection rows differing %d/%d\n", en.mabs, en.mrel, enar.mabs, enar.mrel, nan,
         (int)(pool_n == pool_ar), seldiff, m);
  bool ok = nan == 0 && pool_n == pool_ar && seldiff == 0 && en.mabs < 4 * std::max(ear_all.mabs, 1e-6) + 1e-5;
  printf("  CHECK %s\n", ok ? "PASS" : "FAIL");
  reset_pool();
  return ok && beq && peq ? 0 : 1;
#else
  reset_pool();
  return beq && peq ? 0 : 1;
#endif
}

// m-invariance + R2R of the new kernel: the row at absolute position P, in every window (s, m) with s <= P < s + m,
// m = 1..8, other rows' x / q randomized per trial for positions > P (positions < P keep fixed per-position data).
static int cmd_inv(Ctx& c, int P) {
#ifdef IDX_NEW
  const Set& s = c.sets[0];
  vector<uint16_t> pool0 = down(s.pool, (size_t)ROWS * IDXROW);
  // per-position data for positions P-8 .. P+8
  Rng r(4242);
  vector<float> px(17 * HIDDEN), pq(17 * OUTROW);
  for (auto& v : px) v = r.normal();
  for (auto& v : pq) v = r.normal();
  // Consistent history: raw / pooled keys of positions P-8 .. P+7 written by m=1 calls with x = px in position order
  // (poolH). A window starting at st then sees poolH for positions < st and the "unwritten" pool0 rows for >= st
  // (the window writes those itself). Without this the m=1 reference reads pool0 raw keys that the earlier-starting
  // windows recompute from px -> a different pooled key of group (P-2)/4 -> a different (correct) selection.
  g_q->memcpy(s.pool, pool0.data(), pool0.size() * 2).wait();
  for (int p = P - 8; p < P + 8; ++p) {
    g_q->memcpy(c.x, px.data() + (size_t)(p - P + 8) * HIDDEN, HIDDEN * 4).wait();
    g_q->memcpy(c.fq, pq.data() + (size_t)(p - P + 8) * OUTROW, OUTROW * 4).wait();
    if (run_new(c, s, p, 1)) { printf("rc!=0 history p %d\n", p); return 1; }
    g_q->wait();
  }
  vector<uint16_t> poolH = down(s.pool, (size_t)ROWS * IDXROW);
  auto pool_at = [&](int st) {
    vector<uint16_t> pl = poolH;
    for (int p = st; p < P + 8; ++p) {
      size_t r = (size_t)c.hbt[p >> 6] * 64 + (p & 63);
      memcpy(pl.data() + r * IDXROW, pool0.data() + r * IDXROW, IDXROW * 2);
    }
    return pl;
  };
  vector<float> ref; int nt = 0, bad = 0;
  for (int m = 1; m <= MR; ++m) {
    for (int st = P - m + 1; st <= P; ++st) {
      const vector<uint16_t> plst = pool_at(st);
      for (int trial = 0; trial < 2; ++trial) {
        g_q->memcpy(s.pool, plst.data(), plst.size() * 2).wait();
        vector<float> hx((size_t)MR * HIDDEN), hq((size_t)MR * OUTROW);
        Rng rr(1000 + m * 31 + st * 7 + trial);
        for (int t = 0; t < m; ++t) {
          int p = st + t;
          for (int i = 0; i < HIDDEN; ++i) hx[t * HIDDEN + i] = p <= P ? px[(p - P + 8) * HIDDEN + i] : rr.normal();
          for (int i = 0; i < OUTROW; ++i) hq[t * OUTROW + i] = p <= P ? pq[(p - P + 8) * OUTROW + i] : rr.normal();
        }
        g_q->memcpy(c.x, hx.data(), hx.size() * 4).wait();
        g_q->memcpy(c.fq, hq.data(), hq.size() * 4).wait();
        int reps = (trial == 0 && st == P - m + 1) ? 2 : 1;   // R2R: first window of each m twice
        for (int k = 0; k < reps; ++k) {
          if (k) g_q->memcpy(s.pool, plst.data(), plst.size() * 2).wait();
          if (run_new(c, s, st, m)) { printf("rc!=0 m %d st %d\n", m, st); return 1; }
          g_q->wait();
          vector<float> o = down(c.out + (size_t)(P - st) * OUTROW, OUTROW);
          { static vector<uint8_t> fref; static vector<float> qref;
            vector<uint8_t> f = down((uint8_t*)((char*)c.scr_n + q4iv::W_FL) + (size_t)(P - st) * q4iv::FLROW, q4iv::FLROW);
            vector<float> qv = down((float*)((char*)c.scr_n + q4iv::W_QP) + (size_t)(P - st) * q4iv::QROW, q4iv::QROW);
            if (fref.empty()) { fref = f; qref = qv; }
            else { int nd = 0; for (int g = 0; g < (P + 1) / 4; ++g) nd += f[g] != fref[g];
                   int nq = memcmp(qv.data(), qref.data(), qv.size() * 4) != 0;
                   if (nd || nq) printf("  m %d st %d: flags differ %d, qp differ %d\n", m, st, nd, nq); } }
          if (ref.empty()) ref = o;
          else if (memcmp(ref.data(), o.data(), OUTROW * 4)) { ++bad; printf("  MISMATCH m %d start %d trial %d rep %d\n", m, st, trial, k); }
          ++nt;
        }
      }
    }
  }
  g_q->memcpy(s.pool, pool0.data(), pool0.size() * 2).wait();
  fill_x(c, 77);
  printf("inv P=%d: %d calls, %d mismatches -> %s\n", P, nt, bad, bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
#else
  (void)c; (void)P; return 1;
#endif
}

static int cmd_bench(Ctx& c, int pos, int m, int iters, int reps, const vector<std::string>& vs) {
  for (auto& v : vs) for (int i = 0; i < 3; ++i) { run_v(v, c, c.sets[i % NSET], pos, m); g_q->wait(); }   // JIT / warm
  vector<vector<double>> med(vs.size());
  for (int rp = -1; rp < reps; ++rp) {   // rp -1: discarded warm-up rep (clock ramp)
    for (size_t vi = 0; vi < vs.size(); ++vi) {
      vector<std::pair<sycl::event, sycl::event>> ev;
      for (int it = 0; it < iters; ++it) {
        const Set& s = c.sets[it % NSET];
        sycl::event e0 = flush_l3(c);
        if (run_v(vs[vi], c, s, pos, m)) { printf("rc!=0\n"); return 1; }
        sycl::event e1 = g_q->single_task([=]() {});
        ev.push_back({e0, e1});
      }
      g_q->wait();
      vector<double> t;
      for (auto& p : ev) t.push_back((p.second.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                      p.first.get_profiling_info<sycl::info::event_profiling::command_end>()) / 1e3);
      std::sort(t.begin(), t.end());
      double md = t[t.size() / 2];
      if (rp < 0) continue;
      med[vi].push_back(md);
      printf("rep %d %-5s pos %d m %d: med %.2f us p10 %.2f p90 %.2f (n %zu)\n", rp, vs[vi].c_str(), pos, m, md,
             t[t.size() / 10], t[t.size() * 9 / 10], t.size());
      fflush(stdout);
    }
  }
  for (size_t vi = 0; vi < vs.size(); ++vi) {
    auto v = med[vi]; std::sort(v.begin(), v.end());
    printf("SUMMARY %-5s pos %d m %d: median-of-reps %.2f us  min %.2f max %.2f spread %.2f\n", vs[vi].c_str(), pos, m,
           v[v.size() / 2], v.front(), v.back(), v.back() - v.front());
  }
  return 0;
}

#ifdef IDX_NEW
// ts <pos> <m> <nthreads>: k1c timestamps (VROW_TS builds) of one cold call: per-phase percentiles across threads
static int cmd_ts(Ctx& c, int pos, int m, int nth) {
  for (int i = 0; i < 4; ++i) { run_v("new", c, c.sets[i % NSET], pos, m); g_q->wait(); }
  flush_l3(c); g_q->wait();
  if (run_v("new", c, c.sets[5 % NSET], pos, m)) return 1;
  g_q->wait();
  vector<uint64_t> t = down((uint64_t*)((char*)c.scr_n + q4iv::W_PACC), (size_t)nth * 16);
  uint64_t t0 = ~0ull; for (int i = 0; i < nth; ++i) t0 = std::min(t0, t[i * 16]);
  auto pr = [&](const char* nm, int k) { vector<double> v; for (int i = 0; i < nth; ++i) v.push_back((double)(t[i * 16 + k] - t0));
    std::sort(v.begin(), v.end()); printf("%-8s min %7.0f p10 %7.0f p50 %7.0f p90 %7.0f max %7.0f\n", nm, v[0], v[nth / 10], v[nth / 2], v[nth * 9 / 10], v[nth - 1]); };
  pr("start", 0); pr("wready", 1);
  for (int r = 0; r < m; ++r) { char b[16]; snprintf(b, 16, "row%d", r); pr(b, 2 + r); }
  if (m > 2) { pr("r2xok", 14); pr("r2cmp", 15); }
  pr("prebar", 10); pr("postbar", 11); pr("end", 12);
  return 0;
}
#endif
#ifdef IDX_NEW
// ts4 <pos> <m>: k4v timestamps (VROW_K4TS builds): per-phase percentiles across threads (ticks from first start)
static int cmd_ts4(Ctx& c, int pos, int m) {
  for (int i = 0; i < 4; ++i) { run_v("new", c, c.sets[i % NSET], pos, m); g_q->wait(); }
  const int nth = 2 * ((pos + m + 63) / 64) * 16;
  g_q->memset((char*)c.scr_n + q4iv::W_PACC, 0, (size_t)nth * 128).wait();
  flush_l3(c); g_q->wait();
  if (run_v("new", c, c.sets[5 % NSET], pos, m)) return 1;
  g_q->wait();
  vector<uint64_t> t = down((uint64_t*)((char*)c.scr_n + q4iv::W_PACC), (size_t)nth * 16);
  uint64_t t0 = ~0ull; for (int i = 0; i < nth; ++i) if (t[i * 16]) t0 = std::min(t0, t[i * 16]);
  auto pr = [&](const char* nm, int k) { vector<double> v; for (int i = 0; i < nth; ++i) if (t[i * 16 + k]) v.push_back((double)(t[i * 16 + k] - t0));
    if (v.empty()) return; std::sort(v.begin(), v.end()); size_t n = v.size();
    printf("%-8s n %5zu min %7.0f p10 %7.0f p50 %7.0f p90 %7.0f max %7.0f\n", nm, n, v[0], v[n / 10], v[n / 2], v[n * 9 / 10], v[n - 1]); };
  pr("start", 0); pr("qkend", 2); pr("bar1", 3); pr("smend", 4); pr("bar2", 5);
  for (int r = 0; r < 8; ++r) { char b[16]; snprintf(b, 16, "pv%d", r); pr(b, 6 + r); }
  pr("end", 14);
  return 0;
}
#endif
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: see header\n"); return 2; }
  if (getenv("IB_NSET")) NSET = atoi(getenv("IB_NSET"));
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  g_q = &q;
  Ctx c = setup();
  std::string cmd = argv[1];
  if (cmd == "check") {
    int rc = 0;
    for (int i = 3; i < argc; ++i) rc |= cmd_check(c, atoi(argv[2]), atoi(argv[i]));
    return rc;
  }
  if (cmd == "inv") return cmd_inv(c, atoi(argv[2]));
#ifdef IDX_NEW
  if (cmd == "ts4") return cmd_ts4(c, atoi(argv[2]), atoi(argv[3]));
  if (cmd == "ts") return cmd_ts(c, atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
#endif
  if (cmd == "bench") {
    vector<std::string> vs;
    for (int i = 6; i < argc; ++i) vs.push_back(argv[i]);
    return cmd_bench(c, atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), vs);
  }
  return 2;
}
