// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Kernel templates of the dGPU XMX m-row Q8_0 verify kernels (q4m-dec-E), shared by dgpu_esimd_q8_0_dpas_rows.cpp
// (projections, main DLL, 128-GRF kernels) and dgpu_esimd_q8_0_dpas_head_lgrf.cpp (verify LM head, 256-GRF kernel, LGRF
// DLL: the B70 JIT image of the main DLL drops grf_size<256> and the head kernel spills there). Define Q8DP_HEAD for the
// LM head argmax part. Contract / layout / numerics: see dgpu_esimd_q8_0_dpas_rows.cpp.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>


namespace q8dp {
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
using CH = xesimd::cache_hint;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

enum OutMode : int { OUT_F32 = 0, OUT_BF16_F32 = 1, OUT_ARGMAX = 2 };
constexpr int MT = 8;   // DPAS repeat count = token rows per launch

template <int N>
ESIMD_INLINE simd<float, N> h2f(simd<uint16_t, N> d) {
  simd<sycl::half, N> h = d.template bit_cast_view<sycl::half>();
  return convert<float>(h);
}
template <int N>
ESIMD_INLINE simd<uint16_t, N> cvbf(simd<float, N> v) {   // hardware RNE f32 -> bf16
  simd<bf16, N> b = convert<bf16>(v);
  return b.template bit_cast_view<uint16_t>();
}
template <int N>
ESIMD_INLINE simd<float, N> bf2f(simd<uint16_t, N> b) {
  simd<uint32_t, N> u = convert<uint32_t>(b);
  u = u << 16;
  return u.template bit_cast_view<float>();
}
// k order x0 x2 x1 x3 inside every group of 4 (matches the raw-q VNNI pairs)
template <int N>
ESIMD_INLINE simd<uint16_t, N> perm4(simd<uint16_t, N> x) {
  simd<uint16_t, N> p;
  p.template select<N / 4, 4>(0) = x.template select<N / 4, 4>(0);
  p.template select<N / 4, 4>(1) = x.template select<N / 4, 4>(2);
  p.template select<N / 4, 4>(2) = x.template select<N / 4, 4>(1);
  p.template select<N / 4, 4>(3) = x.template select<N / 4, 4>(3);
  return p;
}
// raw-q B tile: 16 lanes (weight rows l0 .. l0 + 15) x 16 k (dwords kq0 .. kq0 + 3) of a [8 dw][32 rows] transposed load
ESIMD_INLINE simd<bf16, 256> btile_raw(simd<uint32_t, 256>& w, int kq0, int l0) {
  simd<uint16_t, 256> b;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    simd<uint32_t, 16> d = w.template select<16, 1>((kq0 + k) * 32 + l0);
    simd<int16_t, 32> h = d.template bit_cast_view<int16_t>();
    simd<int16_t, 32> sh = h << 8;
    simd<int16_t, 32> lo = sh >> 8;
    simd<int16_t, 32> hi = h >> 8;
    simd<float, 32> flo = convert<float>(lo);
    simd<float, 32> fhi = convert<float>(hi);
    b.template select<32, 1>((2 * k) * 32) = flo.template bit_cast_view<uint16_t>().template select<32, 2>(1);
    b.template select<32, 1>((2 * k + 1) * 32) = fhi.template bit_cast_view<uint16_t>().template select<32, 2>(1);
  }
  return b.template bit_cast_view<bf16>();
}

// NR weight rows per thread (multiple of 32), KS threads per work-group split k, XP input parts (1 bf16, 3 f32),
// SB blocks per scale gather (2, 4 or 8), OM output mode, NSET weight sets (2: fused K/V).
template <int NR, int KS, int XP, int SB, int OM, int NSET, int PF = 0, int PL = 1>
struct Q8DpasK {
  static constexpr int kNR = NR, kSB = SB;
  const uint16_t* sc[NSET];
  const int8_t* va[NSET];
  const void* x;
  void* out[NSET];
  float* out2;     // OUT_BF16_F32: f32 copy; OUT_ARGMAX: logits (nullable)
  float* pv;       // OUT_ARGMAX partials [m][ngroups]
  int* pi;
  int nrows, ncols, m, ngroups;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int NL = NR / 32, NT = NR / 16;
    constexpr int SLM = (KS > 1) ? (KS + (OM == OUT_ARGMAX ? 1 : 0)) * NT * 128 * 4 : 0;
    if constexpr (KS > 1) slm_init(SLM);
    const int lid = (int)it.get_local_id(0);
    int grp = (int)it.get_group(0);
    int set = 0;
    if constexpr (NSET > 1) { set = grp / ngroups; grp -= set * ngroups; }
    const uint16_t* scp = sc[0];
    const int8_t* vap = va[0];
    void* outp = out[0];
    if constexpr (NSET > 1) {
      if (set == 1) { scp = sc[1]; vap = va[1]; outp = out[1]; }
    }
    const int row0 = grp * NR;
    const int bpr = ncols / 32;
    const int nb = bpr / KS;
    const int b0 = lid * nb;

    simd<float, 128> acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    simd<uint32_t, 32> soff(0, 1);
    soff = (soff + (uint32_t)row0) * (uint32_t)(bpr * 2);
    simd<uint32_t, 32 * (SB / 2)> scl[NL];
    const uint32_t* wq = (const uint32_t*)vap;

    // v2: two-block software pipeline (weights of block b + 1 in flight while block b computes; x tiles of the pair
    // loaded with the pair) + optional L2 prefetch PF blocks ahead. nb is even (checked by the entry).
    auto ldw = [&](simd<uint32_t, 256>* w, int b) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int l = 0; l < NL; ++l)
        w[l] = xesimd::lsc_load_2d<uint32_t, 8, 32, 1, true, false, CH::uncached, CH::cached>(
            wq, (uint32_t)ncols - 1u, (uint32_t)nrows - 1u, (uint32_t)ncols - 1u, b * 8, row0 + 32 * l);
      if constexpr (PF > 0) {
        if (b + PF < b0 + nb) {
#pragma unroll
          for (int l = 0; l < NL; ++l)
            xesimd::lsc_prefetch_2d<uint32_t, 8, 32, 1, CH::uncached, CH::cached>(
                wq, (uint32_t)ncols - 1u, (uint32_t)nrows - 1u, (uint32_t)ncols - 1u, (b + PF) * 8, row0 + 32 * l);
        }
      }
    };
    using XT = std::conditional_t<XP == 1, uint16_t, float>;
    auto ldx = [&](simd<XT, 128>* xr, int b) SYCL_ESIMD_FUNCTION {
      const XT* xp = (const XT*)x;
#pragma unroll
      for (int u = 0; u < 2; ++u)
        xr[u] = xesimd::lsc_load_2d<XT, 16, 8, 1, false, false, CH::cached, CH::cached>(
            xp, (uint32_t)(ncols * sizeof(XT)) - 1u, (uint32_t)m - 1u, (uint32_t)(ncols * sizeof(XT)) - 1u,
            b * 32 + 16 * u, 0);
    };
    auto blk = [&](simd<uint32_t, 256>* w, simd<XT, 128>* xr, int b) SYCL_ESIMD_FUNCTION {
      const int bs = b - b0;
      simd<uint16_t, 128> a[XP][2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if constexpr (XP == 1) {
          a[0][u] = perm4<128>(xr[u]);
        } else {
          simd<float, 128> xf = xr[u];
          simd<uint16_t, 128> hi = cvbf<128>(xf);
          simd<float, 128> r1 = xf - bf2f<128>(hi);
          simd<uint16_t, 128> mid = cvbf<128>(r1);
          simd<float, 128> r2 = r1 - bf2f<128>(mid);
          simd<uint16_t, 128> lo = cvbf<128>(r2);
          a[0][u] = perm4<128>(hi);
          a[1][u] = perm4<128>(mid);
          a[2][u] = perm4<128>(lo);
        }
      }
      const int sj = bs % SB;   // block inside the scale gather: dword sj / 2, half sj % 2
#pragma unroll
      for (int l = 0; l < NL; ++l) {
        simd<uint16_t, 32> s16 = scl[l].template select<32, 1>((sj >> 1) * 32).template bit_cast_view<uint16_t>()
                                     .template select<32, 2>(sj & 1);
        simd<float, 32> dv = h2f<32>(s16);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          // one DPAS chain per input part (over the block's two k-steps), parts summed hi + mid, then + lo
          simd<float, 128> cp[XP];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            simd<bf16, 256> bt = btile_raw(w[l], 4 * u, 16 * h);
#pragma unroll
            for (int p = 0; p < XP; ++p) {
              simd<bf16, 128> av = a[p][u].template bit_cast_view<bf16>();
              if (u == 0)
                cp[p] = xmx::dpas<8, 8, float, bf16, bf16>(bt, av);
              else
                cp[p] = xmx::dpas<8, 8, float, float, bf16, bf16>(cp[p], bt, av);
            }
          }
          simd<float, 128> cb = cp[0];
          if constexpr (XP > 1) {   // XP == 1 (bf16 input) has a single part: no sum loop in that instantiation
#pragma unroll
            for (int p = 1; p < XP; ++p) cb = cb + cp[p];
          }
          simd<float, 16> d16 = dv.template select<16, 1>(16 * h);
          simd<float, 128> sc_c = cb * d16.template replicate<8>();
          acc[2 * l + h] = acc[2 * l + h] + sc_c;
        }
      }
    };
    auto ldscl = [&](int b) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int l = 0; l < NL; ++l)
        scl[l] = xesimd::lsc_gather<uint32_t, SB / 2, xesimd::lsc_data_size::u32, CH::uncached, CH::cached, 32,
                                    uint32_t>((const uint32_t*)scp, soff + (uint32_t)(l * 32 * bpr * 2 + b * 2));
    };

    if constexpr (PL == 0) {
      // v1: one block per iteration (loads issued at the top of the iteration)
      for (int b = b0; b < b0 + nb; ++b) {
        if ((b - b0) % SB == 0) ldscl(b);
        simd<uint32_t, 256> w[NL];
        simd<XT, 128> xr[2];
        ldw(w, b);
        ldx(xr, b);
        blk(w, xr, b);
      }
    } else {
    simd<uint32_t, 256> w0[NL], w1[NL];
    simd<XT, 128> x0[2], x1[2];
    ldscl(b0);
    ldw(w0, b0);
    for (int b = b0; b < b0 + nb; b += 2) {
      ldw(w1, b + 1);
      ldx(x0, b);
      ldx(x1, b + 1);
      if ((b - b0) % SB == 0 && b != b0) ldscl(b);
      blk(w0, x0, b);
      if (b + 2 < b0 + nb) ldw(w0, b + 2);
      blk(w1, x1, b + 1);
    }
    }

    if constexpr (OM == OUT_ARGMAX && KS == 1) {
      // KS == 1: this thread owns rows row0 .. row0 + NR - 1 (tile t = rows row0 + 16 t ..)
      for (int tok = 0; tok < m; ++tok) {
        // zero-init: each 16-lane select write is a read-modify-write of the whole vector
        simd<float, NR> v = 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t) v.template select<16, 1>(16 * t) = acc[t].template select<16, 1>(16 * tok);
        if (out2 != nullptr) block_store<float, NR>(out2 + (size_t)tok * nrows + row0, v);
        float bv = -std::numeric_limits<float>::infinity();
        int bi = 0;
        simd<float, NR> vm = v;
        simd_mask<NR> nan = v != v;
        vm.merge(-std::numeric_limits<float>::infinity(), nan);
        const float mx = hmax<float>(vm);
        if (mx > bv) {
          simd<uint32_t, NR> idx(0, 1);
          simd<uint32_t, NR> cand = NR;
          cand.merge(idx, vm == mx);
          bi = row0 + (int)hmin<uint32_t>(cand);
          bv = mx;
        }
        pv[(size_t)tok * ngroups + grp] = bv;
        pi[(size_t)tok * ngroups + grp] = bi;
      }
      return;
    }

    if constexpr (KS == 1) {
      for (int tok = 0; tok < m; ++tok) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          simd<float, 16> r = acc[t].template select<16, 1>(16 * tok);
          const size_t o = (size_t)tok * nrows + row0 + 16 * t;
          if constexpr (OM == OUT_F32) {
            block_store<float, 16>((float*)outp + o, r);
          } else {
            simd<uint16_t, 16> rb = cvbf<16>(r);
            block_store<uint16_t, 16>((uint16_t*)outp + o, rb);
            block_store<float, 16>(out2 + o, bf2f<16>(rb));
          }
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int c = 0; c < 128; c += 64)
          slm_block_store<float, 64>((uint32_t)(((lid * NT + t) * 128 + c) * 4), acc[t].template select<64, 1>(c));
      }
      barrier();
      constexpr int E = NT * 128, CH_ = E / KS;
      static_assert(CH_ % 16 == 0, "reduce chunk = whole 16-row runs");
      const int e0 = lid * CH_;
      simd<float, CH_> s = slm_block_load<float, CH_>((uint32_t)(e0 * 4));
#pragma unroll
      for (int k = 1; k < KS; ++k) s = s + slm_block_load<float, CH_>((uint32_t)((k * E + e0) * 4));
      if constexpr (OM == OUT_ARGMAX) {
        // stage the reduced [NT][8 tok][16] values, then thread tok < m scans its token's NR rows
        slm_block_store<float, CH_>((uint32_t)((KS * E + e0) * 4), s);
        barrier();
        if (lid < m) {
          const int tok = lid;
          simd<float, NR> v = 0.0f;   // select writes below read-modify-write the whole vector
#pragma unroll
          for (int t = 0; t < NT; ++t)
            v.template select<16, 1>(16 * t) = slm_block_load<float, 16>((uint32_t)((KS * E + t * 128 + tok * 16) * 4));
          if (out2 != nullptr) block_store<float, NR>(out2 + (size_t)tok * nrows + row0, v);
          float bv = -std::numeric_limits<float>::infinity();
          int bi = 0;
          simd<float, NR> vm = v;
          simd_mask<NR> nan = v != v;
          vm.merge(-std::numeric_limits<float>::infinity(), nan);
          const float mx = hmax<float>(vm);
          if (mx > bv) {
            simd<uint32_t, NR> idx(0, 1);
            simd<uint32_t, NR> cand = NR;
            cand.merge(idx, vm == mx);
            bi = row0 + (int)hmin<uint32_t>(cand);
            bv = mx;
          }
          pv[(size_t)tok * ngroups + grp] = bv;
          pi[(size_t)tok * ngroups + grp] = bi;
        }
        return;
      }
#pragma unroll
      for (int c = 0; c < CH_; c += 16) {
        const int e = e0 + c, t = e / 128, tok = (e % 128) / 16;
        if (tok < m) {
          const size_t o = (size_t)tok * nrows + row0 + 16 * t;
          simd<float, 16> r = s.template select<16, 1>(c);
          if constexpr (OM == OUT_F32) {
            block_store<float, 16>((float*)outp + o, r);
          } else {
            simd<uint16_t, 16> rb = cvbf<16>(r);
            block_store<uint16_t, 16>((uint16_t*)outp + o, rb);
            block_store<float, 16>(out2 + o, bf2f<16>(rb));
          }
        }
      }
    }
  }
};

// distinct kernel type per GRF mode (same body)
template <int G, class Base>
struct WithGrf : Base {
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { Base::operator()(it); }
};

template <int GRF, class KT>
static void launch(sycl::queue& q, const KT& k, int ks, int nset) {
  const size_t global = (size_t)k.ngroups * nset * ks;
  q.submit([&](sycl::handler& h) {
    if constexpr (GRF == 256) {
      sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
      WithGrf<256, KT> kg;
      static_cast<KT&>(kg) = k;
      h.parallel_for(sycl::nd_range<1>(global, ks), props, kg);
    } else {
      h.parallel_for(sycl::nd_range<1>(global, ks), k);
    }
  });
}

// schedule override hook (0 = the shipped table; the ULT sweep override is not part of the product build)
static int sched_env() {
  return 0;
}

static bool al64(const void* p) { return ((uintptr_t)p & 63u) == 0; }

#ifdef Q8DP_HEAD
// ---- LM head argmax finalize (same total order as dgpu_esimd_qwen4moe_lm_head_rows.cpp) ----
class q8dp_fin1;
class q8dp_fin2;
constexpr int FIN_WG = 256, FIN_NB = 64;
static float* g_pv = nullptr;
static int* g_pi = nullptr;
static size_t g_cap = 0;
static float* g_p2v = nullptr;
static int* g_p2i = nullptr;

static bool ensure_partials(sycl::queue& q, size_t need) {
  if (!g_p2v) {
    g_p2v = sycl::malloc_device<float>((size_t)MT * FIN_NB, q);
    g_p2i = sycl::malloc_device<int>((size_t)MT * FIN_NB, q);
    if (!g_p2v || !g_p2i) return false;
  }
  if (need > g_cap) {
    if (g_pv) { q.wait(); sycl::free(g_pv, q); sycl::free(g_pi, q); }
    g_pv = sycl::malloc_device<float>(need, q);
    g_pi = sycl::malloc_device<int>(need, q);
    if (!g_pv || !g_pi) { g_cap = 0; return false; }
    g_cap = need;
  }
  return true;
}

static void finalize(sycl::queue& q, const float* pv, const int* pi, int* argmax, int nthreads, int m) {
  float* p2v = g_p2v;
  int* p2i = g_p2i;
  const int chunk = (nthreads + FIN_NB - 1) / FIN_NB;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    sycl::local_accessor<int, 1> s_idx(FIN_WG, h);
    h.parallel_for<q8dp_fin1>(sycl::nd_range<1>((size_t)m * FIN_NB * FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
      const int g = (int)item.get_group(0);
      const int j = g / FIN_NB;
      const int b = g - j * FIN_NB;
      const int tid = (int)item.get_local_id(0);
      const int lo = b * chunk;
      const int hi = lo + chunk < nthreads ? lo + chunk : nthreads;
      float bv = -std::numeric_limits<float>::infinity();
      int bi = 0;
      for (int i = lo + tid; i < hi; i += FIN_WG) {
        const float ov = pv[(size_t)j * nthreads + i];
        const int oi = pi[(size_t)j * nthreads + i];
        if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      s_val[tid] = bv;
      s_idx[tid] = bi;
      sycl::group_barrier(item.get_group());
      for (int stride = FIN_WG / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
          const float ov = s_val[tid + stride];
          const int oi = s_idx[tid + stride];
          const float mv = s_val[tid];
          const int mi = s_idx[tid];
          if ((ov > mv) || (ov == mv && oi < mi)) { s_val[tid] = ov; s_idx[tid] = oi; }
        }
        sycl::group_barrier(item.get_group());
      }
      if (tid == 0) { p2v[g] = s_val[0]; p2i[g] = s_idx[0]; }
    });
  });
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_NB, h);
    sycl::local_accessor<int, 1> s_idx(FIN_NB, h);
    h.parallel_for<q8dp_fin2>(sycl::nd_range<1>((size_t)m * FIN_NB, FIN_NB), [=](sycl::nd_item<1> item) {
      const int j = (int)item.get_group(0);
      const int tid = (int)item.get_local_id(0);
      s_val[tid] = p2v[j * FIN_NB + tid];
      s_idx[tid] = p2i[j * FIN_NB + tid];
      sycl::group_barrier(item.get_group());
      for (int stride = FIN_NB / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
          const float ov = s_val[tid + stride];
          const int oi = s_idx[tid + stride];
          const float mv = s_val[tid];
          const int mi = s_idx[tid];
          if ((ov > mv) || (ov == mv && oi < mi)) { s_val[tid] = ov; s_idx[tid] = oi; }
        }
        sycl::group_barrier(item.get_group());
      }
      if (tid == 0) argmax[j] = s_idx[0];
    });
  });
}

// verify LM head + argmax on queue q (the LGRF entry); same schedule table as before the split.
static int head_run(sycl::queue& q, const uint16_t* sc, const int8_t* va, const float* x, float* logits, int32_t* argmax,
                    int nrows, int ncols, int m) {
  if (!sc || !va || !x || !argmax || m < 1 || m > MT || nrows <= 0 || ncols <= 0) return -4;
  constexpr int NR = 64, SB = 8;
  if (!al64(va) || !al64(x) || nrows % NR != 0 || ncols % (32 * SB) != 0) return -5;
  const int ng = nrows / 32;   // partial capacity for the smallest NR
  int ng_used = ng;
  if (!ensure_partials(q, (size_t)MT * ng)) return -2;
  auto fill = [&](auto& k) {
    k.sc[0] = sc; k.va[0] = va; k.out[0] = nullptr; k.x = x; k.out2 = logits; k.pv = g_pv; k.pi = g_pi;
    k.nrows = nrows; k.ncols = ncols; k.m = m; k.ngroups = nrows / std::remove_reference_t<decltype(k)>::kNR;
  };
  const int sv = sched_env();
  int ngu = ng;
  if (sv == 11) { Q8DpasK<64, 1, 3, SB, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 1, 1); }
  else if (sv == 12) { Q8DpasK<32, 1, 3, SB, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<128>(q, k, 1, 1); }
  else if (sv == 13) { Q8DpasK<32, 1, 3, SB, OUT_ARGMAX, 1, 4> k{}; fill(k); ngu = k.ngroups; launch<128>(q, k, 1, 1); }
  else if (sv == 14) { Q8DpasK<64, 1, 3, SB, OUT_ARGMAX, 1, 4> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 1, 1); }
  else if (sv == 15) { Q8DpasK<32, 1, 3, SB, OUT_ARGMAX, 1, 8> k{}; fill(k); ngu = k.ngroups; launch<128>(q, k, 1, 1); }
  else if (sv == 16) { Q8DpasK<32, 8, 3, SB, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<128>(q, k, 8, 1); }
  else if (sv == 17) { Q8DpasK<64, 8, 3, SB, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 8, 1); }
  else if (sv == 18) { Q8DpasK<32, 4, 3, SB, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<128>(q, k, 4, 1); }
  else if (sv == 19) { Q8DpasK<64, 4, 3, SB, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 4, 1); }
  else if (sv == 26) { Q8DpasK<64, 8, 3, SB, OUT_ARGMAX, 1, 0, 0> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 8, 1); }
  else if (sv == 27) { Q8DpasK<64, 16, 3, 4, OUT_ARGMAX, 1, 0, 1> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 16, 1); }
  else if (sv == 28) { Q8DpasK<128, 8, 3, SB, OUT_ARGMAX, 1, 0, 0> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 8, 1); }
  else if (sv == 20) { Q8DpasK<32, 8, 3, 4, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<128>(q, k, 8, 1); }
  else if (sv == 29) { Q8DpasK<32, 1, 3, SB, OUT_ARGMAX, 1, 0> k{}; fill(k); ngu = k.ngroups; launch<128>(q, k, 1, 1); }
  // shipped: 64 rows per work-group, k split over 8 threads (the work-group streams whole weight rows), grf 256
  else { Q8DpasK<64, 8, 3, SB, OUT_ARGMAX, 1, 0, 1> k{}; fill(k); ngu = k.ngroups; launch<256>(q, k, 8, 1); }
  ng_used = ngu;
  finalize(q, g_pv, g_pi, (int*)argmax, ng_used, m);
  return 0;
}
#endif  // Q8DP_HEAD

}  // namespace q8dp
