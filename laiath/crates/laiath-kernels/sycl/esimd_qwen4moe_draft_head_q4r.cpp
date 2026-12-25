// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP DRAFT LM head, m = 1: low-bit coarse pass + exact Q8_0 rescore of the near-max rows
// (task 12-05-qwen4-35b-a3b-s2-perf, round 6, dhq4 track). Qwen4Moe only; new symbols only.
//
// The draft step only needs argmax(W x) over the 248320 x 2048 Q8_0 output weight (540 MB, ~0.96 ms per
// draft step at ~92% of the B70 DRAM roofline, laiath_qwen4moe_lm_head_rows_q8_0 m = 1). This entry reads a
// 4-bit shadow of the same weight instead (286 MB) and recomputes the EXACT Q8_0 logit only for the rows whose
// coarse logit is within `tau` of the coarse maximum:
//   K1 coarse : cl[i] = sum_b d4[i,b] * sum_k (q4[i,b,k] - 8) * x[b*32+k]          (any f32 order; never output)
//               + per work-item max of cl -> pv
//   K2 max    : M = max(pv)                                                         (1 work-group)
//   K3 rescore: rows with cl[i] >= M - tau get e[i] = the Q8_0 logit computed with the M=1 expression of
//               esimd_qwen4moe_lm_head_rows.cpp VT=0 (textually the aosparity kernel's inner op, blocks in
//               increasing order, -ffp-contract=off): e[i] is bit-identical to the logit the current draft head
//               computes. Per work-item best (strict >, increasing row) -> pv2/pi2
//   K4 argmax : reduce (pv2, pi2) with (ov > mv) || (ov == mv && oi < mi)           (laiath_argmax_f32 rule)
// Result: the lowest index of the maximum exact logit among the rescored rows. It equals the current draft
// argmax whenever the true argmax row is rescored, i.e. whenever coarse error(max row) - coarse error(winner)
// <= tau. The draft token only changes what is proposed; the verify step (full Q8_0 head) decides every output
// token, so greedy output is unchanged in every case. LAIATH_Q4M_DRAFT_HEAD_Q4_CHECK=1 also runs the Q8_0 head and
// counts argmax mismatches + candidate counts on the host (blocking; experiments only).
//
// 4-bit shadow (built once per weight pointer, in-queue, deterministic): per (row, 32-block) from the Q8_0 block
// f_k = d8 * q8_k: d4 = (half)(max|f_k| / 7), q4_k = clamp(rint(f_k / (float)d4), -8, 7) + 8, packed byte j of the
// block = q4_j | q4_{j+16} << 4 (16 B per block), d4 fp16 [nrows * bpr].
//
// Layouts: sc fp16 [nrows * ncols/32], va int8 [nrows * ncols] (SOA of weights.rs q8_0_kq_view), x f32 [ncols],
// argmax int32 [1]. Returns 0, -4 bad args (ncols % 256 != 0, null pointer, sc/va/x not 16 B aligned),
// -2 device allocation failed, -1/-2/-3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include "ffi.h"
#include "exec_ctx.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();
extern "C" int laiath_qwen4moe_lm_head_rows_q8_0(const uint16_t* sc, const int8_t* va, const float* x, float* logits,
                                                 int32_t* argmax, int nrows, int ncols, int m);

namespace q4m_dh_q4r {

constexpr int QK = 32;
constexpr int R = 8;      // rows per work-item (K1, K3)
constexpr int CHB = 8;    // 32-blocks per load chunk
constexpr int FIN_WG = 256;

struct Cache {
  const int8_t* key = nullptr;
  int nrows = 0, ncols = 0, nthreads = 0;
  uint8_t* q4 = nullptr;      // [nrows * bpr * 16]
  sycl::half* d4 = nullptr;   // [nrows * bpr]
  float* cl = nullptr;        // [nthreads * R]
  float* pv = nullptr;        // [nthreads]
  float* pv2 = nullptr;       // [nthreads]
  int* pi2 = nullptr;         // [nthreads]
  float* mx = nullptr;        // [16]
  int* chk = nullptr;         // [4]
};
static Cache g;

class dh_q4r_convert;
class dh_q4r_max;
class dh_q4r_finalize;

static void release(sycl::queue& q) {
  q.wait();
  for (void* p : {(void*)g.q4, (void*)g.d4, (void*)g.cl, (void*)g.pv, (void*)g.pv2, (void*)g.pi2, (void*)g.mx,
                  (void*)g.chk})
    if (p) sycl::free(p, q);
  g = Cache{};
}

static int ensure(sycl::queue& q, const sycl::half* sc, const int8_t* va, int nrows, int ncols) {
  if (g.key == va && g.nrows == nrows && g.ncols == ncols) return 0;
  if (g.key) release(q);
  const int bpr = ncols / QK;
  const int nthreads = (nrows + R - 1) / R;
  const size_t nblk = (size_t)nrows * bpr;
  g.q4 = sycl::malloc_device<uint8_t>(nblk * 16, q);
  g.d4 = sycl::malloc_device<sycl::half>(nblk, q);
  g.cl = sycl::malloc_device<float>((size_t)nthreads * R, q);
  g.pv = sycl::malloc_device<float>(nthreads, q);
  g.pv2 = sycl::malloc_device<float>(nthreads, q);
  g.pi2 = sycl::malloc_device<int>(nthreads, q);
  g.mx = sycl::malloc_device<float>(16, q);
  g.chk = sycl::malloc_device<int>(4, q);
  if (!g.q4 || !g.d4 || !g.cl || !g.pv || !g.pv2 || !g.pi2 || !g.mx || !g.chk) {
    release(q);
    return -2;
  }
  uint8_t* q4 = g.q4;
  sycl::half* d4 = g.d4;
  q.submit([&](sycl::handler& h) {
    h.parallel_for<dh_q4r_convert>(sycl::range<1>(nblk), [=](sycl::id<1> id) {
      const size_t b = id[0];
      const float d8 = (float)sc[b];
      const int8_t* src = va + b * QK;
      float f[QK];
      float amax = 0.0f;
      for (int k = 0; k < QK; ++k) {
        f[k] = d8 * (float)src[k];
        amax = sycl::fmax(amax, sycl::fabs(f[k]));
      }
      const sycl::half hd = (sycl::half)(amax / 7.0f);
      const float df = (float)hd;
      const float inv = df > 0.0f ? 1.0f / df : 0.0f;
      int qv[QK];
      for (int k = 0; k < QK; ++k) {
        int v = (int)sycl::rint(f[k] * inv);
        v = v < -8 ? -8 : (v > 7 ? 7 : v);
        qv[k] = v + 8;
      }
      for (int j = 0; j < 16; ++j) q4[b * 16 + j] = (uint8_t)(qv[j] | (qv[j + 16] << 4));
      d4[b] = hd;
    });
  });
  g.key = va;
  g.nrows = nrows;
  g.ncols = ncols;
  g.nthreads = nthreads;
  return 0;
}

// K1: coarse logits of R rows per work-item + per work-item max.
struct CoarseK {
  const uint8_t* q4;
  const sycl::half* d4;
  const float* x;
  float* cl;
  float* pv;
  int nrows, ncols;

  void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL {
    const int t = (int)idx[0];
    const int row0 = t * R;
    const int bpr = ncols / QK;
    int rowc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rowc[r] = (row0 + r < nrows) ? row0 + r : nrows - 1;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c = 0; c < bpr; c += CHB) {
      simd<uint8_t, CHB * 16> w[R];
      simd<sycl::half, CHB> d[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        w[r] = block_load<uint8_t, CHB * 16>(q4 + ((size_t)rowc[r] * bpr + c) * 16, properties{alignment<16>});
        d[r] = block_load<sycl::half, CHB>(d4 + (size_t)rowc[r] * bpr + c, properties{alignment<16>});
      }
#pragma unroll
      for (int k = 0; k < CHB; ++k) {
        simd<float, QK> in_v = block_load<float, QK>(x + (size_t)(c + k) * QK);
        simd<float, 16> x_lo = in_v.template select<16, 1>(0);
        simd<float, 16> x_hi = in_v.template select<16, 1>(16);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          simd<uint8_t, 16> b8 = w[r].template select<16, 1>(k * 16);
          simd<int32_t, 16> bi = b8;
          simd<float, 16> lo = convert<float>((bi & 15) - 8);
          simd<float, 16> hi = convert<float>((bi >> 4) - 8);
          float s = detail::sum<float, float, 16>(lo * x_lo + hi * x_hi);
          acc[r] = acc[r] + (float)(sycl::half)d[r][k] * s;
        }
      }
    }
    float bv = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float v = (row0 + r < nrows) ? acc[r] : -std::numeric_limits<float>::infinity();
      cl[(size_t)row0 + r] = v;   // cl is padded to nthreads * R
      if (v > bv) bv = v;
    }
    pv[t] = bv;
  }
};

// K3: exact Q8_0 logit (M = 1 VT = 0 expression of esimd_qwen4moe_lm_head_rows.cpp) for rows near the max.
struct RescoreK {
  const sycl::half* sc;
  const int8_t* va;
  const float* x;
  const float* cl;
  const float* mx;
  float* pv2;
  int* pi2;
  int nrows, ncols;
  float tau;

  void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL {
    const int t = (int)idx[0];
    const int row0 = t * R;
    const int bpr = ncols / QK;
    const float thr = mx[0] - tau;
    float bv = -std::numeric_limits<float>::infinity();
    int bi = 0;
    for (int r = 0; r < R; ++r) {
      const int row = row0 + r;
      if (row >= nrows || !(cl[(size_t)row] >= thr)) continue;
      float sums = 0.0f;
      for (int c = 0; c < bpr; c += CHB) {
        simd<int8_t, CHB * QK> w = block_load<int8_t, CHB * QK>(va + (size_t)row * ncols + (size_t)c * QK,
                                                                properties{alignment<16>});
        simd<sycl::half, CHB> d = block_load<sycl::half, CHB>(sc + (size_t)row * bpr + c, properties{alignment<16>});
#pragma unroll
        for (int k = 0; k < CHB; ++k) {
          const int col = (c + k) * QK;
          simd<float, QK> in_v = block_load<float, QK>(x + col);
          float dd = (float)(sycl::half)d[k];
          simd<float, QK> w_f = convert<float>(w.template select<QK, 1>(k * QK).read());
          // TEXTUALLY IDENTICAL to the M=1 kernel's inner op (esimd_qwen4moe_lm_head_rows.cpp VT=0).
          sums += dd * detail::sum<float, float, QK>(w_f * in_v);
        }
      }
      if (sums > bv) {
        bv = sums;
        bi = row;
      }
    }
    pv2[t] = bv;
    pi2[t] = bi;
  }
};

static void max_finalize(sycl::queue& q, const float* pv, float* mx, int nthreads) {
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    h.parallel_for<dh_q4r_max>(sycl::nd_range<1>(FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
      const int tid = (int)item.get_local_id(0);
      float bv = -std::numeric_limits<float>::infinity();
      for (int i = tid; i < nthreads; i += FIN_WG) {
        const float ov = pv[i];
        if (ov > bv) bv = ov;
      }
      s_val[tid] = bv;
      sycl::group_barrier(item.get_group());
      for (int stride = FIN_WG / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) s_val[tid] = s_val[tid + stride];
        sycl::group_barrier(item.get_group());
      }
      if (tid == 0) mx[0] = s_val[0];
    });
  });
}

// Same reduction rule as esimd_qwen4moe_lm_head_rows.cpp finalize (m = 1).
static void argmax_finalize(sycl::queue& q, const float* pv, const int* pi, int* argmax, int nthreads) {
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> s_val(FIN_WG, h);
    sycl::local_accessor<int, 1> s_idx(FIN_WG, h);
    h.parallel_for<dh_q4r_finalize>(sycl::nd_range<1>(FIN_WG, FIN_WG), [=](sycl::nd_item<1> item) {
      const int tid = (int)item.get_local_id(0);
      float bv = -std::numeric_limits<float>::infinity();
      int bi = 0;
      for (int i = tid; i < nthreads; i += FIN_WG) {
        const float ov = pv[i];
        const int oi = pi[i];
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
      if (tid == 0) argmax[0] = s_idx[0];
    });
  });
}

static bool check_on() {
  static const bool on = [] { const char* v = std::getenv("LAIATH_Q4M_DRAFT_HEAD_Q4_CHECK"); return v && v[0] == '1'; }();
  return on;
}

struct CheckStats {
  long calls = 0, mism = 0, cand_sum = 0, cand_max = 0;
};
static CheckStats g_chk;

static int run_check(sycl::queue& q, const uint16_t* sc, const int8_t* va, const float* x, int32_t* argmax,
                     int nrows, int ncols, float tau) {
  int rc = laiath_qwen4moe_lm_head_rows_q8_0(sc, va, x, nullptr, g.chk, nrows, ncols, 1);
  if (rc != 0) return rc;
  q.wait();
  int got = 0, ref = 0;
  float mxv = 0.0f;
  q.memcpy(&got, argmax, sizeof(int));
  q.memcpy(&ref, g.chk, sizeof(int));
  q.memcpy(&mxv, g.mx, sizeof(float));
  std::vector<float> cl((size_t)nrows);
  q.memcpy(cl.data(), g.cl, (size_t)nrows * sizeof(float));
  q.wait();
  long cand = 0;
  for (int i = 0; i < nrows; ++i) cand += cl[i] >= mxv - tau;
  g_chk.calls++;
  g_chk.cand_sum += cand;
  if (cand > g_chk.cand_max) g_chk.cand_max = cand;
  if (got != ref) {
    g_chk.mism++;
    std::fprintf(stderr, "[q4m_dh_q4r] MISMATCH call=%ld got=%d ref=%d coarse(got)=%g coarse(ref)=%g max=%g cand=%ld\n",
                 g_chk.calls, got, ref, cl[got], cl[ref], mxv, cand);
  }
  if (g_chk.calls % 256 == 0)
    std::fprintf(stderr, "[q4m_dh_q4r] check calls=%ld mismatches=%ld cand_mean=%.1f cand_max=%ld tau=%g\n",
                 g_chk.calls, g_chk.mism, (double)g_chk.cand_sum / g_chk.calls, g_chk.cand_max, tau);
  return 0;
}

}  // namespace q4m_dh_q4r

extern "C" LAIATH_API int laiath_qwen4moe_draft_head_q4r_q8_0(
    const uint16_t* sc, const int8_t* va, const float* x, int32_t* argmax, int nrows, int ncols, float tau) {
  using namespace q4m_dh_q4r;
  LAIATH_EXEC_CTX_GUARD("laiath_qwen4moe_draft_head_q4r_q8_0");  // KD2b: MTP draft head keeps process-static device scratch, not per-card
  try {
    if (!sc || !va || !x || !argmax || nrows < 1 || ncols < QK * CHB || ncols % (QK * CHB) != 0) return -4;
    if (((uintptr_t)sc | (uintptr_t)va | (uintptr_t)x) & 15) return -4;
    auto& q = get_queue();
    const sycl::half* s = (const sycl::half*)sc;
    int rc = ensure(q, s, va, nrows, ncols);
    if (rc != 0) return rc;
    const int nthreads = g.nthreads;
    CoarseK k1{g.q4, g.d4, x, g.cl, g.pv, nrows, ncols};
    q.submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>(nthreads), k1); });
    max_finalize(q, g.pv, g.mx, nthreads);
    RescoreK k3{s, va, x, g.cl, g.mx, g.pv2, g.pi2, nrows, ncols, tau};
    q.submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>(nthreads), k3); });
    argmax_finalize(q, g.pv2, g.pi2, (int*)argmax, nthreads);
    if (check_on()) return run_check(q, sc, va, x, argmax, nrows, ncols, tau);
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_q4r_q8_0 error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_q4r_q8_0 error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH] qwen4moe_draft_head_q4r_q8_0 unknown foreign exception\n");
    return -3;
  }
}
