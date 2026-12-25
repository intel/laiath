// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify GDN core over m = 2..8 rows in TWO launches (S2 perf r3, GDN2 track). Qwen4Moe only; new
// symbol only; esimd_qwen4moe_gdn_core_decode.cpp (m = 1 AR) and esimd_qwen4moe_gdn_verify_rows.cpp (m + 1
// launches) are not touched.
//
// laiath_qwen4moe_gdn_core1_rows = laiath_qwen4moe_gdn_core_rows with the m per-row K1 launches folded into ONE
// launch: every work-group owns the same (v-head, 32 state rows) slice as the AR K1 and walks the m rows in order
// inside the kernel. Nothing a work-group needs for row t + 1 comes from another work-group: the recurrence rows
// are thread-private, the v-channel conv taps of the owned rows are thread-private, and the q / k channel conv of
// the v-head's qk head is recomputed by every work-group of that head (as in the AR K1). So the state rows and the
// conv taps stay in registers across rows (state read once from state_in[0]); per row the snapshot state_out[t]
// and conv_out[t] are still written exactly as the per-row launches write them. The per-row operation sequence is
// the AR K1 one (the carried values equal what the per-row launches reload from memory: f32 round-trips exactly),
// so every output is bit-identical to laiath_qwen4moe_gdn_core_rows / the AR steps. Then the m-row K2 (ssm_out
// Q8_0 matvec, the verify_rows K2 copied verbatim). Fixed-order reductions, no atomics: deterministic.
//
// The q / k SiLU outputs go through SLM, double-buffered by row parity: a thread writes buffer (t+1)&1 while a
// slower thread may still read buffer t&1; buffer t&1 is rewritten at row t + 2 only after the row t + 1 barrier,
// which every thread reaches after its row-t reads.
//
// K-M12 (default; bit-equal to the r3 form): K2 runs 1 output row per thread (2048 threads, 128-GRF) instead of 2
// (1024 threads, 256-GRF from m = 3); per-row arithmetic is unchanged. LAIATH_Q4M_GDN1_K2RW=2 restores the r3 form.
//
// K-M14 (laiath_qwen4moe_gdn_core1_rows_lazy): every per-row snapshot is a rollback target, so instead of storing
// m states per verify the kernel logs each row's update inputs (k, v_cur, g, b; bit-exact) and stores only the state
// after the last row; the next launch replays the kept rows from the log onto the base state in registers (its own
// loop before the row loop). K-M15: one loop over t = -n_rep .. m-1 (replay iterations t < 0) is the same per-row
// arithmetic but compiles to wrong results on PTL (r2r_qwen4moe_gdn_core1_rows_lazy fails from the first replayed
// round, max |diff| 66, deterministic; also with every per-row value zero-initialized and with no `continue`), so
// keep the replay in its own loop.
//
// KB4 (qwen4moe MTP batch): laiath_qwen4moe_gdn_core1_rows_lazy_sess, the lazy form over R <= 80 rows of up to 16
// sessions (one K1 launch over (session, v-head) work-groups through the shared row body k1_body + one R-row K2
// launch, the weight row streamed per SLM row tile); see the entry at the end of this file.
//
// K-M16 (DFlash2 solo verify width up to 8): MMAX 5 -> 8. K1 is a row loop (any m). K2 for m = 6..8 runs ONE launch
// of row groups of K2G_M = 4 rows (groups g = 0, 1 side by side in the grid; group 1 has m - 4 = 2..4 rows): each
// group is k2m_body<4, 1> on its rows (o / part / out offset by 4 rows), the inactive rows of a short group store
// nothing. The per-row arithmetic of k2m_body does not depend on M, RW or the group, so every row is still
// bit-identical to the m <= 5 K2 / the AR ssm_out. SLM 64 KiB per work-group (M = 4), 128 GRF (as m = 4 RW = 1).
//
// KD2 (task 12-13-qwen4-dflash2-ptl): this file is the PTL iGPU variant; B70 and
// every other device run PR #349's file (c91df580d) verbatim as dgpu_esimd_qwen4moe_gdn_core1_rows.cpp (B70 copy
// entries, picked by the Rust wrappers on `gpu::q4m_igpu_batch_kernels()`). Reason for the split: K-M16's m = 6..8 K2
// runs two row groups side by side and EACH group streams the whole ssm_out weight (2 weight fetches per launch, a
// per-group re-read the verify rule forbids). The iGPU K2 for m = 6..8 (k2c_body<M>) streams every weight row ONCE
// and applies each 512-column chunk to all M rows; the normalized o rows go through SLM one chunk at a time
// (double-buffered, 2 x M x 2 KiB = 32 KiB at M = 8, instead of the M x 16 KiB a whole-row prologue needs). Per-row
// arithmetic = k2m_body's (prologue sum -> rsq -> y * rsq; acc = fma(w * d, y, acc) over chunks / subs in order;
// one 128-lane sum), so every row stays bit-identical. Every iGPU-variant submit counts in LAIATH_COUNT_SUBMIT():
// 2 submits per call at every m in 2..8.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <utility>
#include <type_traits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_gc1 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;
using namespace sycl::ext::intel::esimd;

#ifndef Q4M_GC1_K2_GRF
#define Q4M_GC1_K2_GRF 3   // m-row K2 uses grf_size 256 from this m on (as Q4M_GVR_K2_GRF)
#endif

constexpr int MMAX = 8;
constexpr int K2M_MAX = 5;                       // largest k2m_body K2 template; m = 6..MMAX: iGPU k2c_body
constexpr int NV = 32, NQK = 16, SK = 128, QKV = 8192, HIDDEN = 2048, VD = NV * SK, KDIM = VD;
constexpr float QSCALE = 0.08838834764831845f;  // 1/sqrt(128)
constexpr int R = 2, T = 16;                     // K1 rows per thread, threads per WG
constexpr int ROWS_WG = R * T;
constexpr int S = SK / ROWS_WG;                  // 4 WGs per v-head
constexpr int NP = SK / R;                       // 64 sum(o^2) partials per head
constexpr int CPT = 256 / T;                     // q / k channels per thread
constexpr int K2_TW = 32, K2_RW = 2, K2_NPRE = 2;
static_assert(4 * MMAX <= K2_TW, "iGPU k2c_body: one prologue unit (row, v-head of a chunk) per thread");

struct RowPtrs { float* p[MMAX]; };

// K-M14 lazy commit (LAZY = true): the replay log row of verify row t holds what the state update of that row
// consumes, bit-exact: [0, 2048) the normalized k of the 16 qk heads, [2048, 6144) v_cur of the 4096 v channels,
// [6144, 6208) (g, b) pairs per v-head.
constexpr int LOG_K = 0, LOG_V = NQK * SK, LOG_GB = LOG_V + VD, LOG_ROW = LOG_GB + 2 * NV;
constexpr int LOG_ROWS = 8;
static_assert(LOG_ROW % 16 == 0, "log rows must stay 64-byte aligned");
struct Lazy {
  int nrep = 0;                  // log rows [0, nrep) of log_rd replayed onto the state before row 0
  const float* log_rd = nullptr;
  float* log_wr = nullptr;       // row t of this launch -> log_wr row log_off + t
  int log_off = 0;
  bool write_base = false;       // store the state after the replay back into state0 (in place, own rows)
  float* state_final = nullptr;  // the state after row m - 1 (the only state snapshot written)
};

// Conv-out row pointer of row t: from the by-value row table (single-session entries) or from a device-visible
// pointer table (the _sess entry: conv_out[sess_row0[s] + t]).
struct CoFixed {
  const RowPtrs* rp;
  SYCL_ESIMD_FUNCTION float* operator()(int t) const { return rp->p[t]; }
};
struct CoTab {
  float* const* tab;
  SYCL_ESIMD_FUNCTION float* operator()(int t) const { return tab[t]; }
};

// The K1 row body shared by every entry: one thread of the (v-head hh, slice s) work-group walks the m rows of ONE
// session (row t reads qkv / alpha / beta / gate row t, writes o / part row t and conv_out(t)). pf: issue the ssm_out
// L3 prefetch of row pf_g (the K2 row of this global thread). The caller has run slm_init<2 * 256 * 4>().
template <bool LAZY, class CO>
SYCL_ESIMD_FUNCTION static inline void k1_body(const int hh, const int s, const int tid, const size_t pf_g,
                                              const bool pf, const int m, const float* qkv, const float* alpha,
                                              const float* beta, const float* conv_state0, const float* conv_w,
                                              const float* ssm_a, const float* dt_bias, const float* state0,
                                              const RowPtrs& state_out, float* o, float* part, const float* gate,
                                              const float* ssm_norm, const CO& conv_out, const void* pf_scales,
                                              const void* pf_values, const Lazy& lz) {
          const int qk = hh & (NQK - 1);
          const int row0 = s * ROWS_WG + tid * R;

          // ---- state rows (read once; carried in registers across the m rows)
          simd<float, R * SK> st;
#pragma unroll
          for (int r = 0; r < R; r++)
            st.template select<SK, 1>(r * SK) =
                block_load<float, SK>(state0 + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK);

          // ---- v-channel conv taps / weights of the owned rows
          const int cv0 = 4096 + hh * SK + row0;
          simd<float, R> vcs0, vcs1, vcs2, vw0, vw1, vw2, vw3;
          if (!LAZY || m > 0) {
            simd<float, 3 * R> cs = block_load<float, 3 * R>(conv_state0 + (size_t)cv0 * 3, properties{alignment<8>});
            simd<float, 4 * R> cw = block_load<float, 4 * R>(conv_w + (size_t)cv0 * 4, properties{alignment<16>});
            vcs0 = cs.template select<R, 3>(0);
            vcs1 = cs.template select<R, 3>(1);
            vcs2 = cs.template select<R, 3>(2);
            vw0 = cw.template select<R, 4>(0);
            vw1 = cw.template select<R, 4>(1);
            vw2 = cw.template select<R, 4>(2);
            vw3 = cw.template select<R, 4>(3);
          }
          simd<float, R> nwv;
          float dtb_ = 0.0f, sa_ = 0.0f;
          if (!LAZY || m > 0) {
            nwv = block_load<float, R>(ssm_norm + row0, properties{alignment<8>});
            dtb_ = dt_bias[hh];
            sa_ = ssm_a[hh];
          }

          // ---- q / k channel conv taps / weights of this thread's 16 channels of the qk head
          const int cc = tid * CPT;
          const int part_ = cc / SK;
          const int c0 = part_ * 2048 + qk * SK + (cc % SK);
          simd<float, CPT> cs0, cs1, cs2, w0, w1, w2, w3;
          if (!LAZY || m > 0) {
            simd<float, CPT * 3> csb = block_load<float, CPT * 3>(conv_state0 + (size_t)c0 * 3, properties{alignment<16>});
            simd<float, CPT * 4> cwb = block_load<float, CPT * 4>(conv_w + (size_t)c0 * 4, properties{alignment<16>});
            cs0 = csb.template select<CPT, 3>(0);
            cs1 = csb.template select<CPT, 3>(1);
            cs2 = csb.template select<CPT, 3>(2);
            w0 = cwb.template select<CPT, 4>(0);
            w1 = cwb.template select<CPT, 4>(1);
            w2 = cwb.template select<CPT, 4>(2);
            w3 = cwb.template select<CPT, 4>(3);
          }

          if constexpr (LAZY) {
            // ---- replay of the deferred rows (log rows [0, nrep)): that row's state update on its logged inputs
#pragma nounroll
            for (int j = 0; j < lz.nrep; j++) {
              const float* lr = lz.log_rd + (size_t)j * LOG_ROW;
              simd<float, SK> kv_ = block_load<float, SK>(lr + LOG_K + qk * SK);
              simd<float, R> v_cur = block_load<float, R>(lr + LOG_V + hh * SK + row0, properties{alignment<8>});
              simd<float, 2> gb = block_load<float, 2>(lr + LOG_GB + 2 * hh, properties{alignment<8>});
              const float g_val = gb[0], b_val = gb[1];
              simd<float, R> kvm;
#pragma unroll
              for (int r = 0; r < R; r++) {
                st.template select<SK, 1>(r * SK) *= g_val;
                kvm[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kv_);
              }
              simd<float, R> delta = (v_cur - kvm) * b_val;
#pragma unroll
              for (int r = 0; r < R; r++) {
                const float dr = delta[r];
                st.template select<SK, 1>(r * SK) += kv_ * dr;
              }
            }
            if (lz.write_base) {
#pragma unroll
              for (int r = 0; r < R; r++)
                block_store<float, SK>(const_cast<float*>(state0) + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                                       st.template select<SK, 1>(r * SK).read());
            }
          }

#pragma nounroll
          for (int t = 0; t < m; t++) {
            simd<float, SK> qv, kv_;
            simd<float, R> v_cur, gtv;
            float g_val, b_val;
            {
            const float* qkv_t = qkv + (size_t)t * QKV;
            float* cvo = conv_out(t);
            const uint32_t sbuf = (uint32_t)(t & 1) * (256 * 4);
            simd<float, R> vx = block_load<float, R>(qkv_t + cv0, properties{alignment<8>});
            gtv = block_load<float, R>(gate + (size_t)t * VD + hh * SK + row0, properties{alignment<8>});
            const float al_ = alpha[(size_t)t * NV + hh], be_ = beta[(size_t)t * NV + hh];

            // ---- conv1d + SiLU of the q / k channels (AR K1 step 2)
            {
              simd<float, CPT> x = block_load<float, CPT>(qkv_t + c0);
              simd<float, CPT> a = w0 * cs0 + w1 * cs1;
              a += w2 * cs2;
              a += w3 * x;
              simd<float, CPT> act = a / (1.0f + esimd::exp(-a));
              slm_block_store<float, CPT>(sbuf + cc * 4, act);
              if (hh < NQK && s == 0) {
                simd<float, CPT * 3> nb;
                nb.template select<CPT, 3>(0) = cs1;
                nb.template select<CPT, 3>(1) = cs2;
                nb.template select<CPT, 3>(2) = x;
                block_store<float, CPT * 3>(cvo + (size_t)c0 * 3, nb, properties{alignment<16>});
              }
              cs0 = cs1;
              cs1 = cs2;
              cs2 = x;
            }
            {
              const float x_ = al_ + dtb_;
              const float sp = (x_ > 20.0f) ? x_ : sycl::log(1.0f + sycl::exp(x_));
              const float gl = sa_ * sp;
              g_val = sycl::exp2(gl * 1.4426950408889634f);
              b_val = 1.0f / (1.0f + sycl::exp(-be_));
            }
            barrier();
            qv = slm_block_load<float, SK>(sbuf);
            kv_ = slm_block_load<float, SK>(sbuf + SK * 4);
            float q_sq = detail::sum<float, float, SK>(qv * qv);
            float k_sq = detail::sum<float, float, SK>(kv_ * kv_);
            qv = qv * (1.0f / sycl::sqrt(q_sq + 1e-12f));
            kv_ = kv_ * (1.0f / sycl::sqrt(k_sq + 1e-12f));
            qv = qv * QSCALE;

            // ---- v channels of the owned rows (conv + SiLU), their conv state (AR K1 step 4)
            {
              simd<float, R> av = vw0 * vcs0 + vw1 * vcs1;
              av += vw2 * vcs2;
              av += vw3 * vx;
#pragma unroll
              for (int r = 0; r < R; r++) {
                const float acc = av[r];
                v_cur[r] = acc / (1.0f + sycl::exp(-acc));
              }
              simd<float, 3 * R> nv;
              nv.template select<R, 3>(0) = vcs1;
              nv.template select<R, 3>(1) = vcs2;
              nv.template select<R, 3>(2) = vx;
              block_store<float, 3 * R>(cvo + (size_t)cv0 * 3, nv, properties{alignment<8>});
              vcs0 = vcs1;
              vcs1 = vcs2;
              vcs2 = vx;
            }
            if constexpr (LAZY) {
              // ---- this row's replay log row (read only by a later launch; disjoint from the rows replayed here)
              float* lw = lz.log_wr + (size_t)(lz.log_off + t) * LOG_ROW;
              block_store<float, R>(lw + LOG_V + hh * SK + row0, v_cur, properties{alignment<8>});
              if (s == 0 && tid == 0) {
                if (hh < NQK) block_store<float, SK>(lw + LOG_K + qk * SK, kv_);
                simd<float, 2> gb;
                gb[0] = g_val;
                gb[1] = b_val;
                block_store<float, 2>(lw + LOG_GB + 2 * hh, gb, properties{alignment<8>});
              }
            }
            }

            // ---- gated delta rule (AR K1 step 5), snapshot of the state after this row
            simd<float, R> kvm, ov;
#pragma unroll
            for (int r = 0; r < R; r++) {
              st.template select<SK, 1>(r * SK) *= g_val;
              kvm[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kv_);
            }
            simd<float, R> delta = (v_cur - kvm) * b_val;
#pragma unroll
            for (int r = 0; r < R; r++) {
              { const float dr = delta[r]; st.template select<SK, 1>(r * SK) += kv_ * dr; }
              ov[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * qv);
            }
            if (!LAZY || t == m - 1) {
              float* sto = LAZY ? lz.state_final : state_out.p[t];
#pragma unroll
              for (int r = 0; r < R; r++)
                block_store<float, SK>(sto + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                                       st.template select<SK, 1>(r * SK).read());
            }
            {
              simd<float, R> gs = 1.0f / (1.0f + esimd::exp(-gtv));
              simd<float, R> yp = ov * nwv;
              yp = yp * gs;
              block_store<float, R>(o + (size_t)t * VD + hh * SK + row0, yp, properties{alignment<8>});
              part[(size_t)t * (NV * NP) + hh * (SK / R) + s * T + tid] = detail::sum<float, float, R>(ov * ov);
            }
          }
          if (pf && (!LAZY || m > 0)) {
            // ssm_out L3 prefetch of the rows K2 reads (row g == this global thread id), fire-and-forget
            const size_t g = pf_g;
            const uint8_t* rv = (const uint8_t*)pf_values + g * KDIM;
            xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size,
                               xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                reinterpret_cast<const uint64_t*>(rv));
            xmem::lsc_prefetch<uint64_t, 32, xmem::lsc_data_size::default_size,
                               xmem::cache_hint::uncached, xmem::cache_hint::cached>(
                reinterpret_cast<const uint64_t*>((const uint8_t*)pf_scales + g * (KDIM / 32) * 2));
          }
}

template <bool LAZY>
static void submit_k1m(sycl::queue& q, int m, const float* qkv, const float* alpha, const float* beta,
                       const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                       const float* state0, RowPtrs state_out, float* o, float* part, const float* gate,
                       const float* ssm_norm, RowPtrs conv_out, const void* pf_scales, const void* pf_values,
                       Lazy lz = Lazy{}) {
  LAIATH_COUNT_SUBMIT();  // iGPU variant: counted (2 submits per core1 call at every m)
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(NV * S * T), sycl::range<1>(T)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          slm_init<2 * 256 * 4>();
          const CoFixed co{&conv_out};
          k1_body<LAZY>(wg / S, wg % S, tid, (size_t)it.get_global_id(0), true, m, qkv, alpha, beta, conv_state0,
                        conv_w, ssm_a, dt_bias, state0, state_out, o, part, gate, ssm_norm, co, pf_scales, pf_values,
                        lz);
        });
  });
}

template <int... Js, class F>
SYCL_ESIMD_FUNCTION static inline void for_slots(std::integer_sequence<int, Js...>, F&& f) {
  (f(std::integral_constant<int, Js>{}), ...);
}

// K2 over M rows: verbatim copy of q4m_gvr_core::k2m_body (esimd_qwen4moe_gdn_verify_rows.cpp).
// GROUPED (K-M16): the grid holds 2 groups of HIDDEN / RW threads; group g mixes rows [g * M, g * M + mg) of m_tot.
template <int M, int RW, bool GROUPED = false>
SYCL_ESIMD_FUNCTION static inline void k2m_body(sycl::nd_item<1> it, const float* o, const float* part,
                                               const void* scales, const void* values, float* out, int m_tot = M) {
  constexpr int COLS = KDIM / K2_TW;                   // 128 columns per thread (prologue)
  constexpr int CW = COLS < 128 ? COLS : 128;
  constexpr int NC = COLS / CW;
  constexpr int NB = KDIM / 512;                       // 8 weight chunks of 512 per row
  constexpr int PRE = (K2_NPRE < NB) ? K2_NPRE : NB;
  slm_init<M * KDIM * 4>();
  const int tid = (int)it.get_local_id(0);
  int gid = (int)it.get_global_id(0);
  int mg = M;                                          // active rows of this group
  if constexpr (GROUPED) {
    constexpr int GT = HIDDEN / RW;                    // threads per group (a multiple of K2_TW: one group per WG)
    const int g = gid / GT;
    gid -= g * GT;
    o += (size_t)g * M * KDIM;
    part += (size_t)g * M * (NV * NP);
    out += (size_t)g * M * HIDDEN;
    mg = m_tot - g * M;
    if (mg > M) mg = M;
  }
  const int row0 = gid * RW;
  const int8_t* rv = (const int8_t*)values + (size_t)row0 * KDIM;
  const sycl::half* rs = (const sycl::half*)scales + (size_t)row0 * (KDIM / 32);

  simd<int8_t, 512> w[RW][PRE];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int j = 0; j < PRE; j++)
      w[r][j] = block_load<int8_t, 512>(rv + (size_t)r * KDIM + j * 512, properties{alignment<16>});
  simd<sycl::half, 16> sc[RW][PRE];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int j = 0; j < PRE; j++)
      sc[r][j] = block_load<sycl::half, 16>(rs + (size_t)r * (KDIM / 32) + j * 16, properties{alignment<16>});
#pragma unroll
  for (int t = 0; t < M; t++) {
#pragma unroll
    for (int c = 0; c < NC; c++) {
      const int col0 = tid * COLS + c * CW;
      const int hd = col0 / SK;
      simd<float, NP> pp = block_load<float, NP>(part + (size_t)t * (NV * NP) + hd * NP);
      const float sq = detail::sum<float, float, NP>(pp);
      const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
      simd<float, CW> yp = block_load<float, CW>(o + (size_t)t * KDIM + col0);
      yp = yp * rsq;
      slm_block_store<float, CW>((t * KDIM + col0) * 4, yp);
    }
    if (GROUPED && t + 1 >= mg) break;                 // a short group reads no row past its own
  }
  barrier();

  simd<float, 128> acc[RW][M];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int t = 0; t < M; t++) acc[r][t] = 0.0f;

  auto step = [&](const int i, auto Jc, auto REFc) SYCL_ESIMD_FUNCTION {
    constexpr int J = decltype(Jc)::value;
    constexpr bool REF = decltype(REFc)::value;
    simd<float, 16> d16[RW];
#pragma unroll
    for (int r = 0; r < RW; r++) d16[r] = convert<float>(sc[r][J].read());
#pragma unroll
    for (int sub = 0; sub < 4; sub++) {
      simd<float, 128> wd[RW];
#pragma unroll
      for (int r = 0; r < RW; r++) {
        wd[r] = convert<float>(w[r][J].template select<128, 1>(sub * 128).read());
        simd<float, 128> dexp;
#pragma unroll
        for (int b4 = 0; b4 < 4; b4++) {
          const float dv = d16[r][sub * 4 + b4];
          dexp.template select<32, 1>(b4 * 32) = dv;
        }
        wd[r] = wd[r] * dexp;
      }
#pragma unroll
      for (int t = 0; t < M; t++) {
        simd<float, 128> yv = slm_block_load<float, 128>((t * KDIM + i * 512 + sub * 128) * 4);
#pragma unroll
        for (int r = 0; r < RW; r++) acc[r][t] += wd[r] * yv;
      }
    }
    if constexpr (REF) {
#pragma unroll
      for (int r = 0; r < RW; r++) {
        w[r][J] = block_load<int8_t, 512>(rv + (size_t)r * KDIM + (i + PRE) * 512, properties{alignment<16>});
        sc[r][J] = block_load<sycl::half, 16>(rs + (size_t)r * (KDIM / 32) + (i + PRE) * 16, properties{alignment<16>});
      }
    }
  };
  constexpr int NG = NB / PRE, REM = NB % PRE;
#pragma nounroll
  for (int g = 0; g < NG - 1; g++) {
    const int i0 = g * PRE;
    for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
      step(i0 + decltype(Jc)::value, Jc, std::true_type{});
    });
  }
  for_slots(std::make_integer_sequence<int, PRE>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
    step((NG - 1) * PRE + decltype(Jc)::value, Jc, std::bool_constant<(decltype(Jc)::value < REM)>{});
  });
  if constexpr (REM > 0) {
    for_slots(std::make_integer_sequence<int, REM>{}, [&](auto Jc) SYCL_ESIMD_FUNCTION {
      step(NG * PRE + decltype(Jc)::value, Jc, std::false_type{});
    });
  }
#pragma unroll
  for (int t = 0; t < M; t++) {
    if (GROUPED && t >= mg) break;                     // inactive rows of a short group (SLM rows never written)
#pragma unroll
    for (int r = 0; r < RW; r++) out[(size_t)t * HIDDEN + row0 + r] = detail::sum<float, float, 128>(acc[r][t]);
  }
}

template <int M, int RW>
static void submit_k2m(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                       float* out) {
  static_assert(RW >= 1 && HIDDEN % RW == 0 && (HIDDEN / RW) % K2_TW == 0, "bad K2 shape");
  LAIATH_COUNT_SUBMIT();  // iGPU variant: counted
  q.submit([&](sycl::handler& cgh) {
    if constexpr (RW == K2_RW && M >= Q4M_GC1_K2_GRF) {
      sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / RW), sycl::range<1>(K2_TW)), props,
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2m_body<M, RW>(it, o, part, scales, values, out); });
    } else {
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / RW), sycl::range<1>(K2_TW)),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2m_body<M, RW>(it, o, part, scales, values, out); });
    }
  });
}

// K-M12 A/B knob (default = the K-M12 form; both forms are bit-equal):
//   LAIATH_Q4M_GDN1_K2RW=2  K2 with 2 output rows per thread (r3 form, 1024 threads) instead of 1 (2048 threads)
inline bool k2_rw1() {
  static const bool v = [] { const char* e = laiath_diag_getenv("LAIATH_Q4M_GDN1_K2RW"); return !(e && e[0] == '2'); }();
  return v;
}

// KD2 iGPU K2 for m = M rows (6..MMAX) in ONE group: thread row0 (= global id, RW = 1) streams its ssm_out row once
// through the 2-deep ring of 512-byte chunks and applies every chunk to all M rows. Chunk i's 512 normalized o
// columns of the M rows are built in SLM buffer i & 1 by the prologue units (row pt = tid >> 2, v-head 4 i + ph,
// ph = tid & 3; tid < 4 M), one barrier per chunk. Buffer i & 1 is rewritten at chunk i + 2 only after barrier i + 1,
// which every thread reaches after its chunk-i reads. Per row the operations are k2m_body's (see the file header).
template <int M>
SYCL_ESIMD_FUNCTION static inline void k2c_body(sycl::nd_item<1> it, const float* o, const float* part,
                                               const void* scales, const void* values, float* out) {
  static_assert(M > K2M_MAX && M <= MMAX && 4 * M <= K2_TW, "iGPU k2c_body: M in 6..MMAX");
  constexpr int NB = KDIM / 512;                       // 8 weight chunks of 512 per row
  constexpr int CH = 512 / SK;                         // v-heads per chunk (4)
  constexpr uint32_t BUF = M * 512 * 4;                // bytes of one SLM chunk buffer
  static_assert(NB % 2 == 0 && NB >= 4 && CH == 4, "the weight ring walks chunk pairs");
  slm_init<2 * BUF>();
  const int tid = (int)it.get_local_id(0);
  const int row0 = (int)it.get_global_id(0);
  const int8_t* rv = (const int8_t*)values + (size_t)row0 * KDIM;
  const sycl::half* rs = (const sycl::half*)scales + (size_t)row0 * (KDIM / 32);
  const bool pa = tid < CH * M;                        // prologue unit of this thread
  const int pt = tid / CH, ph = tid % CH;
  simd<float, NP> pp;
  simd<float, SK> yo;
  auto pload = [&](const int i) SYCL_ESIMD_FUNCTION {
    if (pa) {
      pp = block_load<float, NP>(part + (size_t)pt * (NV * NP) + (i * CH + ph) * NP);
      yo = block_load<float, SK>(o + (size_t)pt * KDIM + i * 512 + ph * SK);
    }
  };
  simd<int8_t, 512> w[2];
  simd<sycl::half, 16> sc[2];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    w[j] = block_load<int8_t, 512>(rv + j * 512, properties{alignment<16>});
    sc[j] = block_load<sycl::half, 16>(rs + j * 16, properties{alignment<16>});
  }
  pload(0);
  simd<float, 128> acc[M];
#pragma unroll
  for (int t = 0; t < M; t++) acc[t] = 0.0f;

  // Chunk i from ring slot / SLM buffer J = i & 1; with REF the ring slot is refilled with chunk i + 2 after its use.
  auto step = [&](const int i, auto Jc, auto REFc) SYCL_ESIMD_FUNCTION {
    constexpr int J = decltype(Jc)::value;
    constexpr bool REF = decltype(REFc)::value;
    if (pa) {
      const float sq = detail::sum<float, float, NP>(pp);
      const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
      simd<float, SK> yp = yo * rsq;
      slm_block_store<float, SK>(J * BUF + (uint32_t)(pt * 512 + ph * SK) * 4, yp);
    }
    if (i + 1 < NB) pload(i + 1);
    barrier();
    simd<float, 16> d16 = convert<float>(sc[J].read());
#pragma unroll 2
    for (int sub = 0; sub < 4; sub++) {
      simd<float, 128> wd = convert<float>(w[J].template select<128, 1>(sub * 128).read());
      simd<float, 128> dexp;
#pragma unroll
      for (int b4 = 0; b4 < 4; b4++) {
        const float dv = d16[sub * 4 + b4];
        dexp.template select<32, 1>(b4 * 32) = dv;
      }
      wd = wd * dexp;
#pragma unroll
      for (int t = 0; t < M; t++) {
        simd<float, 128> yv = slm_block_load<float, 128>(J * BUF + (uint32_t)(t * 512 + sub * 128) * 4);
        acc[t] = xmem::fma(wd, yv, acc[t].read());   // explicit fma = k2m_body's contracted mad (k2_sess_body)
      }
    }
    if constexpr (REF) {
      w[J] = block_load<int8_t, 512>(rv + (i + 2) * 512, properties{alignment<16>});
      sc[J] = block_load<sycl::half, 16>(rs + (i + 2) * 16, properties{alignment<16>});
    }
  };
#pragma nounroll
  for (int g = 0; g < NB / 2 - 1; g++) {
    step(2 * g, std::integral_constant<int, 0>{}, std::true_type{});
    step(2 * g + 1, std::integral_constant<int, 1>{}, std::true_type{});
  }
  step(NB - 2, std::integral_constant<int, 0>{}, std::false_type{});
  step(NB - 1, std::integral_constant<int, 1>{}, std::false_type{});
#pragma unroll
  for (int t = 0; t < M; t++) out[(size_t)t * HIDDEN + row0] = detail::sum<float, float, 128>(acc[t]);
}

#ifndef Q4M_GC1_K2C_GRF
#define Q4M_GC1_K2C_GRF 256  // iGPU k2c_body: acc M x 512 B + ring + prologue regs (~7.5 KiB at M = 8) -> doubleGRF
#endif
template <int M>
static void submit_k2c(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                       float* out) {
  LAIATH_COUNT_SUBMIT();  // iGPU variant: counted
  q.submit([&](sycl::handler& cgh) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<Q4M_GC1_K2C_GRF>};
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN), sycl::range<1>(K2_TW)), props,
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2c_body<M>(it, o, part, scales, values, out); });
  });
}
#ifdef Q4M_GC1_K2C_NEG  // negative control (iGPU k2c_body): M = 9 > MMAX must fail its static_assert
template void submit_k2c<9>(sycl::queue&, const float*, const float*, const void*, const void*, float*);
#endif

template <int M>
static void submit_k2m_sel(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                           float* out) {
  if (k2_rw1()) submit_k2m<M, 1>(q, o, part, scales, values, out);
  else submit_k2m<M, K2_RW>(q, o, part, scales, values, out);
}

// iGPU: the ssm_out K2 of m rows (2..MMAX) as ONE submit with one weight fetch per row.
static void submit_k2_rows(sycl::queue& q, int m, const float* o, const float* part, const void* scales,
                           const void* values, float* out) {
  switch (m) {
    case 2: submit_k2m_sel<2>(q, o, part, scales, values, out); break;
    case 3: submit_k2m_sel<3>(q, o, part, scales, values, out); break;
    case 4: submit_k2m_sel<4>(q, o, part, scales, values, out); break;
    case 5: submit_k2m_sel<5>(q, o, part, scales, values, out); break;
    case 6: submit_k2c<6>(q, o, part, scales, values, out); break;
    case 7: submit_k2c<7>(q, o, part, scales, values, out); break;
    default: submit_k2c<8>(q, o, part, scales, values, out); break;
  }
}

// ---- _sess (qwen4moe MTP batch, KB4): R rows of n_sess sessions in one K1 launch + one R-row K2 launch.
constexpr int SESS_MAX = 16;   // sessions per call
// rows per session: 12-11 S2 KR-K1c raised main's KB4 cap 5 -> 8 = MMAX, the K-M16 solo width (the DFlash2 verify
// width). K1 walks a session's rows in k1_body, the solo row body, which already takes m <= MMAX (row loop, conv_out
// through the table, log rows log_off + t < LOG_ROWS = 8); K2 is the R-row body over all rows (no per-session term).
// So a session of 6..8 rows runs the solo arithmetic unchanged and stays bit-equal to the single-session entry.
constexpr int SESS_MMAX = MMAX;
static_assert(SESS_MMAX == 8 && SESS_MMAX <= LOG_ROWS, "_sess rows per session: the solo width, within one log");
constexpr int SROWS_MAX = 80;  // rows per call (the engine's Q4M_BATCH_ROWS_MAX; unchanged)
constexpr int K2S_TR = 4;      // K2 rows per SLM tile (TR x 16 KiB of normalized o rows)

// Per-session tables (device-visible, read in-kernel; validated on the host by the entry).
struct SessTabs {
  const float* const* conv_in;   // [R]; only conv_in[sess_row0[s]] is read (the rows chain)
  float* const* conv_out;        // [R]
  float* const* state_base;      // [n_sess]
  float* const* state_final;     // [n_sess]
  const float* const* log_rd;    // [n_sess]
  float* const* log_wr;          // [n_sess]
  const int* n_rep;              // [n_sess]
  const int* log_off;            // [n_sess]
  const int* write_base;         // [n_sess]
  const int* sess_row0;          // [n_sess + 1]
};

// K1 over sessions: work-group (sess, v-head hh, slice s) is the single-session K1 work-group (hh, s) of session
// sess, on that session's rows sess_row0[sess] .. sess_row0[sess + 1] (k1_body, the shared row body), with that
// session's base state, lazy log arguments and final state. Work-groups of different sessions share nothing they
// write (the entry refuses any written range overlapping another session's ranges).
static void submit_k1_sess(sycl::queue& q, int n_sess, SessTabs tb, const float* qkv, const float* alpha,
                           const float* beta, const float* conv_w, const float* ssm_a, const float* dt_bias, float* o,
                           float* part, const float* gate, const float* ssm_norm, const void* pf_scales,
                           const void* pf_values) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)n_sess * NV * S * T), sycl::range<1>(T)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          const int sess = wg / (NV * S);
          const int w = wg % (NV * S);
          slm_init<2 * 256 * 4>();
          const int r0 = tb.sess_row0[sess];
          const int m = tb.sess_row0[sess + 1] - r0;
          Lazy lz;
          lz.nrep = tb.n_rep[sess];
          lz.log_rd = tb.log_rd[sess];
          lz.log_wr = tb.log_wr[sess];
          lz.log_off = tb.log_off[sess];
          lz.write_base = tb.write_base[sess] != 0;
          lz.state_final = tb.state_final[sess];
          const float* cs0 = m > 0 ? tb.conv_in[r0] : nullptr;
          const RowPtrs so{};
          const CoTab co{tb.conv_out + r0};
          const size_t rr = (size_t)r0;
          // The ssm_out prefetch once (session 0's work-groups cover the 2048 K2 rows), as the single-session K1.
          k1_body<true>(w / S, w % S, tid, (size_t)w * T + tid, sess == 0, m, qkv + rr * QKV, alpha + rr * NV,
                        beta + rr * NV, cs0, conv_w, ssm_a, dt_bias, tb.state_base[sess], so, o + rr * VD,
                        part + rr * (NV * NP), gate + rr * VD, ssm_norm, co, pf_scales, pf_values, lz);
        });
  });
}

// K2 over R rows (runtime): the RW = 1 k2m_body arithmetic per row, the rows walked in SLM tiles of K2S_TR
// normalized o rows. Per tile the thread's ssm_out weight row streams through a 2-deep register ring of 512-byte
// chunks (k2m_body's PRE = 2 form, chunk pairs in a non-unrolled loop): after the K1 L3 prefetch the re-reads of later
// tiles hit L3. (The earlier form held the whole 4 KiB weight row in registers across the tiles with the 8 x 4 x
// K2S_TR chunk body fully unrolled: 28 KiB scratch spill, 1.1-2.2 ms per call on PTL vs 0.05-0.15 ms for this form.)
// Per row t the operation sequence is k2m_body's for that row (prologue: part sum -> rsq -> o * rsq; acc over chunks
// i = 0..7, sub = 0..3: acc = fma(w * d, y, acc); one 128-lane sum), so every out row equals the single-session K2
// of that row bitwise.
SYCL_ESIMD_FUNCTION static inline void k2_sess_body(sycl::nd_item<1> it, const float* o, const float* part,
                                                   const void* scales, const void* values, float* out,
                                                   const int rows) {
  constexpr int NB = KDIM / 512;
  constexpr int COLS = KDIM / K2_TW;
  static_assert(COLS == SK, "the prologue's 128 columns of a thread must be one v-head");
  static_assert(NB % 2 == 0 && NB >= 4, "the weight ring walks chunk pairs");
  slm_init<K2S_TR * KDIM * 4>();
  const int tid = (int)it.get_local_id(0);
  const int row0 = (int)it.get_global_id(0);
  const int8_t* rv = (const int8_t*)values + (size_t)row0 * KDIM;
  const sycl::half* rs = (const sycl::half*)scales + (size_t)row0 * (KDIM / 32);
  const int col0 = tid * COLS;
  const int hd = col0 / SK;
#pragma nounroll
  for (int t0 = 0; t0 < rows; t0 += K2S_TR) {
    const int nt = (rows - t0) < K2S_TR ? (rows - t0) : K2S_TR;
    simd<int8_t, 512> w[2];
    simd<sycl::half, 16> sc[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      w[j] = block_load<int8_t, 512>(rv + j * 512, properties{alignment<16>});
      sc[j] = block_load<sycl::half, 16>(rs + j * 16, properties{alignment<16>});
    }
    if (t0 > 0) barrier();  // every thread is done reading the previous tile
#pragma unroll
    for (int u = 0; u < K2S_TR; u++) {
      if (u < nt) {
        const size_t t = (size_t)(t0 + u);
        simd<float, NP> pp = block_load<float, NP>(part + t * (NV * NP) + hd * NP);
        const float sq = detail::sum<float, float, NP>(pp);
        const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
        simd<float, COLS> yp = block_load<float, COLS>(o + t * KDIM + col0);
        yp = yp * rsq;
        slm_block_store<float, COLS>((u * KDIM + col0) * 4, yp);
      }
    }
    barrier();
    simd<float, 128> acc[K2S_TR];
#pragma unroll
    for (int u = 0; u < K2S_TR; u++) acc[u] = 0.0f;
    // Chunk i from ring slot J = i & 1; with REF the slot is refilled with chunk i + 2 after its use.
    auto step = [&](const int i, auto Jc, auto REFc) SYCL_ESIMD_FUNCTION {
      constexpr int J = decltype(Jc)::value;
      constexpr bool REF = decltype(REFc)::value;
      simd<float, 16> d16 = convert<float>(sc[J].read());
      // Unrolled by 2, not 4: the fully unrolled 4 x K2S_TR SLM loads spill 3.2 KB (K2 91 -> 48 us at R = 3 on PTL).
#pragma unroll 2
      for (int sub = 0; sub < 4; sub++) {
        simd<float, 128> wd = convert<float>(w[J].template select<128, 1>(sub * 128).read());
        simd<float, 128> dexp;
#pragma unroll
        for (int b4 = 0; b4 < 4; b4++) {
          const float dv = d16[sub * 4 + b4];
          dexp.template select<32, 1>(b4 * 32) = dv;
        }
        wd = wd * dexp;
#pragma unroll
        for (int u = 0; u < K2S_TR; u++) {
          simd<float, 128> yv = slm_block_load<float, 128>((u * KDIM + i * 512 + sub * 128) * 4);
          // k2m_body's `acc += wd * yv` is contracted to a mad by the backend (despite -ffp-contract=off); the
          // same source here is not, so the fused multiply-add is written explicitly (measured: bit-equal).
          acc[u] = xmem::fma(wd, yv, acc[u].read());
        }
      }
      if constexpr (REF) {
        w[J] = block_load<int8_t, 512>(rv + (i + 2) * 512, properties{alignment<16>});
        sc[J] = block_load<sycl::half, 16>(rs + (i + 2) * 16, properties{alignment<16>});
      }
    };
    // Chunk pairs in a non-unrolled loop (a fully unrolled chunk body spills, see above); the last pair no refill.
#pragma nounroll
    for (int g = 0; g < NB / 2 - 1; g++) {
      step(2 * g, std::integral_constant<int, 0>{}, std::true_type{});
      step(2 * g + 1, std::integral_constant<int, 1>{}, std::true_type{});
    }
    step(NB - 2, std::integral_constant<int, 0>{}, std::false_type{});
    step(NB - 1, std::integral_constant<int, 1>{}, std::false_type{});
#pragma unroll
    for (int u = 0; u < K2S_TR; u++)
      if (u < nt) out[(size_t)(t0 + u) * HIDDEN + row0] = detail::sum<float, float, 128>(acc[u]);
  }
}

static void submit_k2_sess(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                           float* out, int rows) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN), sycl::range<1>(K2_TW)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       k2_sess_body(it, o, part, scales, values, out, rows);
                     });
  });
}

inline bool overlap(const void* a, size_t na, const void* b, size_t nb) {
  const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
  return pa < pb + nb && pb < pa + na;
}
struct Range { const void* p; size_t n; };

}  // namespace q4m_gc1

extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core1_rows(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* const* conv_in, float* const* conv_out,
    const float* const* state_in, float* const* state_out,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* o_scratch, float* part_scratch,
    int m, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_gc1;
    if (!qkv || !alpha || !beta || !gate || !conv_in || !conv_out || !state_in || !state_out || !conv_w || !ssm_a
        || !dt_bias || !ssm_norm || !ssm_out_scales || !ssm_out_values || !out || !o_scratch || !part_scratch) return -4;
    if (m < 2 || m > MMAX || n_qk_heads != NQK || n_v_heads != NV || s_k != SK || hidden != HIDDEN) return -4;
    constexpr size_t F = sizeof(float);
    const size_t mm = (size_t)m;
    uintptr_t a16 = (uintptr_t)qkv | (uintptr_t)gate | (uintptr_t)conv_w | (uintptr_t)ssm_norm
        | (uintptr_t)o_scratch | (uintptr_t)part_scratch;
    const uintptr_t a64 = (uintptr_t)ssm_out_scales | (uintptr_t)ssm_out_values;
    const uintptr_t a4 = (uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)ssm_a | (uintptr_t)dt_bias | (uintptr_t)out;
    for (int t = 0; t < m; t++) {
        if (!conv_in[t] || !conv_out[t] || !state_in[t] || !state_out[t]) return -4;
        a16 |= (uintptr_t)conv_in[t] | (uintptr_t)conv_out[t] | (uintptr_t)state_in[t] | (uintptr_t)state_out[t];
    }
    if ((a16 & 15) || (a64 & 63) || (a4 & 3)) return -4;
    // The rows must chain (row t reads what row t - 1 wrote): only row 0's inputs are read, the rest is carried.
    for (int t = 1; t < m; t++)
        if (conv_in[t] != conv_out[t - 1] || state_in[t] != state_out[t - 1]) return -4;
    const size_t SB = (size_t)NV * SK * SK * F, CB = (size_t)QKV * 3 * F;
    const Range rd_shared[] = {
        {qkv, mm * QKV * F}, {alpha, mm * NV * F}, {beta, mm * NV * F}, {gate, mm * VD * F},
        {conv_w, (size_t)QKV * 4 * F}, {ssm_a, (size_t)NV * F}, {dt_bias, (size_t)NV * F}, {ssm_norm, (size_t)SK * F},
        {ssm_out_scales, (size_t)HIDDEN * (KDIM / 32) * 2}, {ssm_out_values, (size_t)HIDDEN * KDIM},
        {conv_in[0], CB}};
    const Range wr_shared[] = {
        {out, mm * HIDDEN * F}, {o_scratch, mm * VD * F}, {part_scratch, mm * NV * NP * F}};
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = i + 1; j < 3; j++)
            if (overlap(wr_shared[i].p, wr_shared[i].n, wr_shared[j].p, wr_shared[j].n)) return -4;
        for (const auto& r : rd_shared)
            if (overlap(wr_shared[i].p, wr_shared[i].n, r.p, r.n)) return -4;
        if (overlap(wr_shared[i].p, wr_shared[i].n, state_in[0], SB)) return -4;
    }
    // Per-row written ranges: disjoint from each other, from every shared range and from conv_in[0] (the q / k taps
    // are read by every work-group of a qk head). state_out[t] may be state_in[0] itself (the live state written by
    // the last row): each thread reads its own state rows before it writes them; any partial overlap is refused.
    for (int t = 0; t < m; t++) {
        if (overlap(state_out[t], SB, conv_out[t], CB)) return -4;
        if (state_out[t] != state_in[0] && overlap(state_out[t], SB, state_in[0], SB)) return -4;
        if (overlap(conv_out[t], CB, state_in[0], SB)) return -4;
        const Range wr[] = {{state_out[t], SB}, {conv_out[t], CB}};
        for (const auto& w : wr) {
            for (const auto& r : rd_shared) if (overlap(w.p, w.n, r.p, r.n)) return -4;
            for (const auto& r : wr_shared) if (overlap(w.p, w.n, r.p, r.n)) return -4;
        }
        for (int u = t + 1; u < m; u++) {
            if (overlap(state_out[t], SB, state_out[u], SB) || overlap(state_out[t], SB, conv_out[u], CB)
                || overlap(conv_out[t], CB, state_out[u], SB) || overlap(conv_out[t], CB, conv_out[u], CB)) return -4;
        }
    }
    RowPtrs so{}, co{};
    for (int t = 0; t < m; t++) { so.p[t] = state_out[t]; co.p[t] = conv_out[t]; }
    try {
        sycl::queue& q = get_queue();
        submit_k1m<false>(q, m, qkv, alpha, beta, conv_in[0], conv_w, ssm_a, dt_bias, state_in[0], so, o_scratch,
                   part_scratch, gate, ssm_norm, co, ssm_out_scales, ssm_out_values);
        submit_k2_rows(q, m, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out);  // iGPU K2, 1 submit
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows unknown error\n");
        return -3;
    }
}

// K-M14 lazy commit form of laiath_qwen4moe_gdn_core1_rows (2 launches, or 1 when m = 0). The state is read once
// from state_base; first the n_rep log rows [0, n_rep) of log_rd are replayed onto it (the deferred rows of earlier
// verifies: the same update code on the same bit-exact inputs), with write_base the result is stored back into
// state_base (each thread its own rows); then the m rows run as in laiath_qwen4moe_gdn_core1_rows, but only the
// state after row m - 1 is stored (into state_final) and every row t writes its log row log_off + t of log_wr.
// conv_in / conv_out chain as in laiath_qwen4moe_gdn_core1_rows. m = 0: replay + write_base only (materialize).
// The rows read [0, n_rep) and written [log_off, log_off + m) must not overlap when log_rd == log_wr.
extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core1_rows_lazy(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* const* conv_in, float* const* conv_out,
    float* state_base, float* state_final, const float* log_rd, float* log_wr, int n_rep, int log_off, int write_base,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* o_scratch, float* part_scratch,
    int m, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_gc1;
    if (m < 0 || m == 1 || m > MMAX || n_qk_heads != NQK || n_v_heads != NV || s_k != SK || hidden != HIDDEN) return -4;
    if (n_rep < 0 || n_rep > LOG_ROWS || !state_base) return -4;
    if (n_rep > 0 && !log_rd) return -4;
    if (m == 0 && (n_rep == 0 || !write_base)) return -4;
    if (write_base && n_rep == 0) return -4;
    constexpr size_t F = sizeof(float);
    const size_t SB = (size_t)NV * SK * SK * F, LB = (size_t)LOG_ROWS * LOG_ROW * F;
    if (((uintptr_t)state_base & 15) || ((uintptr_t)log_rd & 63) || ((uintptr_t)log_wr & 63)) return -4;
    if (log_rd && overlap(log_rd, (size_t)n_rep * LOG_ROW * F, state_base, SB)) return -4;
    if (m > 0) {
        if (!state_final || !log_wr || log_off < 0 || log_off + m > LOG_ROWS) return -4;
        if (log_wr == log_rd && log_off < n_rep) return -4;
        // state_final / log_wr against state_base and each other: the wr_all / rd_shared table loop below.
        // A separate read log (log_wr != log_rd) must not overlap the write log at all.
        const bool split_log = log_rd != nullptr && log_wr != log_rd;
        if (split_log && overlap(log_wr, LB, log_rd, LB)) return -4;
        // The m-row arguments as laiath_qwen4moe_gdn_core1_rows checks them (state_final the only state written).
        if (!qkv || !alpha || !beta || !gate || !conv_in || !conv_out || !conv_w || !ssm_a || !dt_bias || !ssm_norm
            || !ssm_out_scales || !ssm_out_values || !out || !o_scratch || !part_scratch) return -4;
        const size_t mm = (size_t)m, CB = (size_t)QKV * 3 * F;
        uintptr_t a16 = (uintptr_t)qkv | (uintptr_t)gate | (uintptr_t)conv_w | (uintptr_t)ssm_norm
            | (uintptr_t)o_scratch | (uintptr_t)part_scratch | (uintptr_t)state_final;
        const uintptr_t a64 = (uintptr_t)ssm_out_scales | (uintptr_t)ssm_out_values;
        const uintptr_t a4 = (uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)ssm_a | (uintptr_t)dt_bias | (uintptr_t)out;
        for (int t = 0; t < m; t++) {
            if (!conv_in[t] || !conv_out[t]) return -4;
            a16 |= (uintptr_t)conv_in[t] | (uintptr_t)conv_out[t];
        }
        if ((a16 & 15) || (a64 & 63) || (a4 & 3)) return -4;
        for (int t = 1; t < m; t++) if (conv_in[t] != conv_out[t - 1]) return -4;
        const Range rd_shared[] = {
            {qkv, mm * QKV * F}, {alpha, mm * NV * F}, {beta, mm * NV * F}, {gate, mm * VD * F},
            {conv_w, (size_t)QKV * 4 * F}, {ssm_a, (size_t)NV * F}, {dt_bias, (size_t)NV * F}, {ssm_norm, (size_t)SK * F},
            {ssm_out_scales, (size_t)HIDDEN * (KDIM / 32) * 2}, {ssm_out_values, (size_t)HIDDEN * KDIM},
            {conv_in[0], CB}, {state_base, SB}};
        const Range wr_all[] = {
            {out, mm * HIDDEN * F}, {o_scratch, mm * VD * F}, {part_scratch, mm * NV * NP * F},
            {state_final, SB}, {log_wr, LB}};
        constexpr size_t NW = sizeof(wr_all) / sizeof(wr_all[0]);
        for (size_t i = 0; i < NW; i++) {
            for (size_t j = i + 1; j < NW; j++)
                if (overlap(wr_all[i].p, wr_all[i].n, wr_all[j].p, wr_all[j].n)) return -4;
            for (const auto& r : rd_shared)
                if (overlap(wr_all[i].p, wr_all[i].n, r.p, r.n)) return -4;
            for (int t = 0; t < m; t++) if (overlap(wr_all[i].p, wr_all[i].n, conv_out[t], CB)) return -4;
        }
        for (int t = 0; t < m; t++) {
            for (const auto& r : rd_shared) if (overlap(conv_out[t], CB, r.p, r.n)) return -4;
            for (int u = t + 1; u < m; u++) if (overlap(conv_out[t], CB, conv_out[u], CB)) return -4;
        }
    }
    RowPtrs so{}, co{};
    for (int t = 0; t < m; t++) { so.p[t] = state_final; co.p[t] = conv_out[t]; }
    Lazy lz;
    lz.nrep = n_rep;
    lz.log_rd = log_rd;
    lz.log_wr = log_wr;
    lz.log_off = log_off;
    lz.write_base = write_base != 0;
    lz.state_final = state_final;
    try {
        sycl::queue& q = get_queue();
        submit_k1m<true>(q, m, qkv, alpha, beta, m > 0 ? conv_in[0] : nullptr, conv_w, ssm_a, dt_bias, state_base, so,
                         o_scratch, part_scratch, gate, ssm_norm, co, ssm_out_scales, ssm_out_values, lz);
        if (m > 0) submit_k2_rows(q, m, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out);  // iGPU K2
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows lazy SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows lazy error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows lazy unknown error\n");
        return -3;
    }
}

// ---- qwen4moe MTP batch (KB4): laiath_qwen4moe_gdn_core1_rows_lazy_sess
// laiath_qwen4moe_gdn_core1_rows_lazy over R rows of n_sess sessions in ONE K1 launch (work-groups (session, v-head,
// slice); each session replays its own n_rep pending log rows onto its own state_base, walks its own rows
// sess_row0[s] .. sess_row0[s + 1] in order, stores only the state after its last row into its state_final and writes
// its log rows log_off[s] + t of log_wr[s]) and ONE R-row ssm_out Q8_0 matvec launch (the weight rows read once
// per 4-row SLM tile, L3 hits after the first). Two submissions per call whatever n_sess / R (one when R = 0: pure replays), never a loop over
// sessions or rows around a submit. Every output row, log row and state written for session s is bitwise equal to
// laiath_qwen4moe_gdn_core1_rows_lazy called on that session's rows alone (same row body, k1_body; K2 per row as
// k2m_body). A session may have 1 row (the single-session entry needs m >= 2) or 0 rows (pure replay: needs
// n_rep > 0 and write_base, as the single-session m = 0 call).
// Reuse rule (plan.md section 4): laiath_qwen4moe_gdn_core1_rows_lazy was considered and rejected as the batched
// entry: its state / log / lazy-position arguments are scalars of ONE session (extending them to arrays would change
// every merged solo call site and put an indirection on the solo hot path); the row body is shared by template.
// Tables (conv_in / conv_out [R], state_base .. write_base [n_sess], sess_row0 [n_sess + 1]) are read by the host
// (validation) and by the kernel: USM host (pinned) or shared memory, unchanged until the launch has run.
// -4 without launching on a bad argument or an overlap (the single-session rule per session, extended across
// sessions: no written range overlaps any other written range or any read range, except a session's in-place
// state_base write over its own state_base read); -1/-2/-3 SYCL / std / foreign exception.
extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core1_rows_lazy_sess(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* const* conv_in, float* const* conv_out,
    float* const* state_base, float* const* state_final, const float* const* log_rd, float* const* log_wr,
    const int* n_rep, const int* log_off, const int* write_base, const int* sess_row0, int n_sess,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* o_scratch, float* part_scratch,
    int rows, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_gc1;
    if (n_sess < 1 || n_sess > SESS_MAX || rows < 0 || rows > SROWS_MAX || n_qk_heads != NQK || n_v_heads != NV
        || s_k != SK || hidden != HIDDEN) return -4;
    if (!state_base || !state_final || !log_rd || !log_wr || !n_rep || !log_off || !write_base || !sess_row0)
        return -4;
    if (rows > 0 && (!qkv || !alpha || !beta || !gate || !conv_in || !conv_out || !conv_w || !ssm_a || !dt_bias
                     || !ssm_norm || !ssm_out_scales || !ssm_out_values || !out || !o_scratch || !part_scratch))
        return -4;
    constexpr size_t F = sizeof(float);
    const size_t SB = (size_t)NV * SK * SK * F, CB = (size_t)QKV * 3 * F, LR = (size_t)LOG_ROW * F;
    if (sess_row0[0] != 0 || sess_row0[n_sess] != rows) return -4;
    if (rows > 0) {
        const uintptr_t a16 = (uintptr_t)qkv | (uintptr_t)gate | (uintptr_t)conv_w | (uintptr_t)ssm_norm
            | (uintptr_t)o_scratch | (uintptr_t)part_scratch;
        const uintptr_t a64 = (uintptr_t)ssm_out_scales | (uintptr_t)ssm_out_values;
        const uintptr_t a4 = (uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)ssm_a | (uintptr_t)dt_bias
            | (uintptr_t)out;
        if ((a16 & 15) || (a64 & 63) || (a4 & 3)) return -4;
    }
    // Ranges: kind 1 = a session's state_base (read; written in place with write_base), 0 = everything else.
    struct Rg { uintptr_t p; size_t n; int kind; int sess; };
    Rg wr[3 + SESS_MAX * 3 + SROWS_MAX] = {};
    Rg rd[16 + SESS_MAX * 3 + 8] = {};
    int nw = 0, nr = 0;
    auto W = [&](const void* p, size_t n, int kind, int s) { wr[nw++] = Rg{(uintptr_t)p, n, kind, s}; };
    auto Rd = [&](const void* p, size_t n, int kind, int s) { rd[nr++] = Rg{(uintptr_t)p, n, kind, s}; };
    const size_t mr = (size_t)rows, ns = (size_t)n_sess;
    if (rows > 0) {
        W(out, mr * HIDDEN * F, 0, -1);
        W(o_scratch, mr * VD * F, 0, -1);
        W(part_scratch, mr * NV * NP * F, 0, -1);
        Rd(qkv, mr * QKV * F, 0, -1);
        Rd(alpha, mr * NV * F, 0, -1);
        Rd(beta, mr * NV * F, 0, -1);
        Rd(gate, mr * VD * F, 0, -1);
        Rd(conv_w, (size_t)QKV * 4 * F, 0, -1);
        Rd(ssm_a, (size_t)NV * F, 0, -1);
        Rd(dt_bias, (size_t)NV * F, 0, -1);
        Rd(ssm_norm, (size_t)SK * F, 0, -1);
        Rd(ssm_out_scales, (size_t)HIDDEN * (KDIM / 32) * 2, 0, -1);
        Rd(ssm_out_values, (size_t)HIDDEN * KDIM, 0, -1);
        Rd(conv_in, mr * sizeof(void*), 0, -1);
        Rd(conv_out, mr * sizeof(void*), 0, -1);
    }
    Rd(state_base, ns * sizeof(void*), 0, -1);
    Rd(state_final, ns * sizeof(void*), 0, -1);
    Rd(log_rd, ns * sizeof(void*), 0, -1);
    Rd(log_wr, ns * sizeof(void*), 0, -1);
    Rd(n_rep, ns * sizeof(int), 0, -1);
    Rd(log_off, ns * sizeof(int), 0, -1);
    Rd(write_base, ns * sizeof(int), 0, -1);
    Rd(sess_row0, (ns + 1) * sizeof(int), 0, -1);
    for (int s = 0; s < n_sess; s++) {
        const int r0 = sess_row0[s], m = sess_row0[s + 1] - r0;
        if (m < 0 || m > SESS_MMAX) return -4;
        const int nrp = n_rep[s], off = log_off[s];
        const bool wb = write_base[s] != 0;
        // The single-session rules of laiath_qwen4moe_gdn_core1_rows_lazy (m = 1 allowed here).
        if (nrp < 0 || nrp > LOG_ROWS || !state_base[s] || ((uintptr_t)state_base[s] & 15)) return -4;
        if (nrp > 0 && (!log_rd[s] || ((uintptr_t)log_rd[s] & 63))) return -4;
        if (m == 0 && (nrp == 0 || !wb)) return -4;
        if (wb && nrp == 0) return -4;
        Rd(state_base[s], SB, 1, s);
        if (wb) W(state_base[s], SB, 1, s);
        if (nrp > 0) Rd(log_rd[s], (size_t)nrp * LR, 0, s);
        if (m == 0) continue;
        if (!state_final[s] || ((uintptr_t)state_final[s] & 15) || !log_wr[s] || ((uintptr_t)log_wr[s] & 63)
            || off < 0 || off + m > LOG_ROWS) return -4;
        if (log_wr[s] == log_rd[s] && off < nrp) return -4;
        W(state_final[s], SB, 0, s);
        W(log_wr[s] + (size_t)off * LOG_ROW, (size_t)m * LR, 0, s);
        for (int t = 0; t < m; t++) {
            const int r = r0 + t;
            if (!conv_in[r] || !conv_out[r] || (((uintptr_t)conv_in[r] | (uintptr_t)conv_out[r]) & 15)) return -4;
            // The rows chain (row t reads what row t - 1 wrote): only the session's row 0 input is read.
            if (t > 0 && conv_in[r] != conv_out[r - 1]) return -4;
            W(conv_out[r], CB, 0, s);
        }
        Rd(conv_in[r0], CB, 0, s);
    }
    // Written ranges pairwise disjoint (sorted, adjacent check); no read range overlaps a written one, except a
    // session's own in-place state_base (its threads read their state rows before writing them).
    std::sort(wr, wr + nw, [](const Rg& a, const Rg& b) { return a.p < b.p; });
    for (int i = 1; i < nw; i++)
        if (wr[i].p < wr[i - 1].p + wr[i - 1].n) return -4;
    for (int i = 0; i < nr; i++) {
        const Rg& r = rd[i];
        int lo = 0, hi = nw;  // first written range ending after r.p
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (wr[mid].p + wr[mid].n <= r.p) lo = mid + 1; else hi = mid;
        }
        for (int j = lo; j < nw && wr[j].p < r.p + r.n; j++) {
            const Rg& w = wr[j];
            if (!(r.kind == 1 && w.kind == 1 && r.sess == w.sess && r.p == w.p)) return -4;
        }
    }
    SessTabs tb;
    tb.conv_in = conv_in;
    tb.conv_out = conv_out;
    tb.state_base = state_base;
    tb.state_final = state_final;
    tb.log_rd = log_rd;
    tb.log_wr = log_wr;
    tb.n_rep = n_rep;
    tb.log_off = log_off;
    tb.write_base = write_base;
    tb.sess_row0 = sess_row0;
    try {
        sycl::queue& q = get_queue();
        submit_k1_sess(q, n_sess, tb, qkv, alpha, beta, conv_w, ssm_a, dt_bias, o_scratch, part_scratch, gate,
                       ssm_norm, ssm_out_scales, ssm_out_values);
        if (rows > 0) submit_k2_sess(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out, rows);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows lazy sess SYCL error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows lazy sess error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe gdn core1 rows lazy sess unknown error\n");
        return -3;
    }
}
