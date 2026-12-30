// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) variant of esimd_qwen4moe_gdn_core1_rows.cpp: b697e0ee9's file (main before PR #373) VERBATIM except for
// this header, the namespace rename (q4m_gc1 -> q4m_gc1_dgpu) and the `_dgpu` suffix on every exported entry. Decision
// esimd_qwen4moe_gdn_core1_rows.cpp
// got a PTL iGPU m = 6..8 K2 (one ssm_out weight fetch for all rows); every other device keeps main's exact kernels
// through these symbols (the Rust wrappers pick them when `gpu::q4m_igpu_batch_kernels()` is false). Do not edit the
// body: regenerate from b697e0ee9 if that kernel changes.
// PR #382 (DFlash2 / MTP verify perf, dGPU only): the B70 verify changes of that PR (K2 row width / K2R, the chunked
// (WY) K1 test hook laiath_qwen4moe_gdn_core1_chunk_dgpu, GDN1_V2) live in this copy; the PTL iGPU file is unchanged.
// qwen4moe MTP verify GDN core over m = 2..8 rows in TWO launches (S2 perf r3, GDN2 track). Qwen4Moe only; new
// symbol only; esimd_qwen4moe_gdn_core_decode.cpp (m = 1 AR) and esimd_qwen4moe_gdn_verify_rows.cpp (m + 1
// launches) are not touched.
//
// laiath_qwen4moe_gdn_core1_rows_dgpu = laiath_qwen4moe_gdn_core_rows with the m per-row K1 launches folded into ONE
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
// K-M14 (laiath_qwen4moe_gdn_core1_rows_lazy_dgpu): every per-row snapshot is a rollback target, so instead of storing
// m states per verify the kernel logs each row's update inputs (k, v_cur, g, b; bit-exact) and stores only the state
// after the last row; the next launch replays the kept rows from the log onto the base state in registers (its own
// loop before the row loop). K-M15: one loop over t = -n_rep .. m-1 (replay iterations t < 0) is the same per-row
// arithmetic but compiles to wrong results on PTL (r2r_qwen4moe_gdn_core1_rows_lazy fails from the first replayed
// round, max |diff| 66, deterministic; also with every per-row value zero-initialized and with no `continue`), so
// keep the replay in its own loop.
//
// KB4 (qwen4moe MTP batch): laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu, the lazy form over R <= 80 rows of up to 16
// sessions (one K1 launch over (session, v-head) work-groups through the shared row body k1_body + one R-row K2
// launch, the weight row streamed per SLM row tile); see the entry at the end of this file.
// With LAIATH_Q4M_GDN1_CHUNK=1 the _sess K1 runs k1c_body (impl-240 form) per session (submit_k1c_sess), so _sess still
// equals the single-session lazy entry bitwise in either K1 form.
//
// K-M16 (DFlash2 solo verify width up to 8): MMAX 5 -> 8. K1 is a row loop (any m). K2 for m = 6..8 runs ONE launch
// of row groups of K2G_M = 4 rows (groups g = 0, 1 side by side in the grid; group 1 has m - 4 = 2..4 rows): each
// group is k2m_body<4, 1> on its rows (o / part / out offset by 4 rows), the inactive rows of a short group store
// nothing. The per-row arithmetic of k2m_body does not depend on M, RW or the group, so every row is still
// bit-identical to the m <= 5 K2 / the AR ssm_out. SLM 64 KiB per work-group (M = 4), 128 GRF (as m = 4 RW = 1).
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <utility>
#include <type_traits>
#include <mutex>
#include <limits>
#include <stdexcept>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_gc1_dgpu {
namespace esimd = sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;
using namespace sycl::ext::intel::esimd;

#ifndef Q4M_GC1_K2_GRF
#define Q4M_GC1_K2_GRF 3   // m-row K2 uses grf_size 256 from this m on (as Q4M_GVR_K2_GRF)
#endif

constexpr int MMAX = 8;
constexpr int K2M_MAX = 5;                       // largest single-group K2 template
#ifndef Q4M_GC1_V2_GRF
#define Q4M_GC1_V2_GRF 6   // K2V2 uses grf_size 256 from this m on
#endif
#ifndef Q4M_GC1_K2G_M
#define Q4M_GC1_K2G_M 4  // negative-control hook only: 3 (< MMAX / 2) or 6 (> K2M_MAX) must fail the static_assert
#endif
constexpr int K2G_M = Q4M_GC1_K2G_M;             // rows per group of the m = 6..8 K2
constexpr int NV = 32, NQK = 16, SK = 128, QKV = 8192, HIDDEN = 2048, VD = NV * SK, KDIM = VD;
constexpr float QSCALE = 0.08838834764831845f;  // 1/sqrt(128)
constexpr int R = 2, T = 16;                     // K1 rows per thread, threads per WG
constexpr int ROWS_WG = R * T;
constexpr int S = SK / ROWS_WG;                  // 4 WGs per v-head
constexpr int NP = SK / R;                       // 64 sum(o^2) partials per head
constexpr int CPT = 256 / T;                     // q / k channels per thread
constexpr int K2_TW = 32, K2_RW = 2, K2_NPRE = 2;
static_assert(2 * K2G_M >= MMAX && K2G_M <= K2M_MAX, "two K2 groups must cover MMAX rows");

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
// By-value row table, row picked with a compare / select chain (no address-taken struct: CoFixed's pointer made the
// compiler spill the table to private memory and reload conv_out[t] from it in every row of the serial chain, a
// global-memory round trip that the fused launch's weight stream made several microseconds long).
struct CoVal {
  simd<uint64_t, MMAX> tab;
  SYCL_ESIMD_FUNCTION explicit CoVal(const RowPtrs& rp) {
#pragma unroll
    for (int i = 0; i < MMAX; i++) tab[i] = (uint64_t)(uintptr_t)rp.p[i];
  }
  SYCL_ESIMD_FUNCTION float* operator()(int t) const {
    simd<uint64_t, MMAX> v = tab;
    return (float*)(uintptr_t)(uint64_t)v[t];
  }
};
struct CoTab {
  float* const* tab;
  SYCL_ESIMD_FUNCTION float* operator()(int t) const { return tab[t]; }
};

// The K1 row body shared by every entry: one thread of the (v-head hh, slice s) work-group walks the m rows of ONE
// session (row t reads qkv / alpha / beta / gate row t, writes o / part row t and conv_out(t)). pf: issue the ssm_out
// L3 prefetch of row pf_g (the K2 row of this global thread). The caller has run slm_init<2 * 256 * 4>().
// V3 template knobs (df2-gdn-opt): PFE = every row's inputs preloaded into registers before the replay / row loop
// (no DRAM latency inside the serial row chain); RR = state rows per thread (2: 16 threads per WG; 4: 8 threads, the
// fused launch); FUSED = no ssm_out prefetch, and after the row loop every thread fences its o / part stores, the WG
// arrives on `arrive` (release), and only then the final state is stored (the release fence would wait for it).
// Per state row the arithmetic is the same for every RR, and the 64 sum(o^2) partials of a head keep their layout
// (one per row pair), so every output is bitwise identical across the knobs.
template <bool LAZY, class CO, bool PFE = false, int RR = R, bool FUSED = false, class ARR = int>
SYCL_ESIMD_FUNCTION static inline void k1_body(const int hh, const int s, const int tid, const size_t pf_g,
                                              const bool pf, const int m, const float* qkv, const float* alpha,
                                              const float* beta, const float* conv_state0, const float* conv_w,
                                              const float* ssm_a, const float* dt_bias, const float* state0,
                                              const RowPtrs state_out, float* o, float* part, const float* gate,
                                              const float* ssm_norm, const CO& conv_out, const void* pf_scales,
                                              const void* pf_values, const Lazy lz, const ARR arrive = ARR{}) {
          constexpr int TT = ROWS_WG / RR;      // threads per WG
          constexpr int CPTT = 256 / TT;        // q / k channels per thread
          static_assert(RR % 2 == 0 && ROWS_WG % RR == 0, "row pairs per thread");
          static_assert(!FUSED || LAZY, "the fused launch stores only the final state (lazy entry)");
          const int qk = hh & (NQK - 1);
          const int row0 = s * ROWS_WG + tid * RR;

          // ---- state rows (read once; carried in registers across the m rows)
          simd<float, RR * SK> st;
#pragma unroll
          for (int r = 0; r < RR; r++)
            st.template select<SK, 1>(r * SK) =
                block_load<float, SK>(state0 + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK);

          // ---- v-channel conv taps / weights of the owned rows
          const int cv0 = 4096 + hh * SK + row0;
          simd<float, RR> vcs0, vcs1, vcs2, vw0, vw1, vw2, vw3;
          if (!LAZY || m > 0) {
            simd<float, 3 * RR> cs = block_load<float, 3 * RR>(conv_state0 + (size_t)cv0 * 3, properties{alignment<8>});
            simd<float, 4 * RR> cw = block_load<float, 4 * RR>(conv_w + (size_t)cv0 * 4, properties{alignment<16>});
            vcs0 = cs.template select<RR, 3>(0);
            vcs1 = cs.template select<RR, 3>(1);
            vcs2 = cs.template select<RR, 3>(2);
            vw0 = cw.template select<RR, 4>(0);
            vw1 = cw.template select<RR, 4>(1);
            vw2 = cw.template select<RR, 4>(2);
            vw3 = cw.template select<RR, 4>(3);
          }
          simd<float, RR> nwv;
          float dtb_ = 0.0f, sa_ = 0.0f;
          if (!LAZY || m > 0) {
            nwv = block_load<float, RR>(ssm_norm + row0, properties{alignment<8>});
            dtb_ = dt_bias[hh];
            sa_ = ssm_a[hh];
          }

          // ---- q / k channel conv taps / weights of this thread's 16 channels of the qk head
          const int cc = tid * CPTT;
          const int part_ = cc / SK;
          const int c0 = part_ * 2048 + qk * SK + (cc % SK);
          simd<float, CPTT> cs0, cs1, cs2, w0, w1, w2, w3;
          if (!LAZY || m > 0) {
            simd<float, CPTT * 3> csb = block_load<float, CPTT * 3>(conv_state0 + (size_t)c0 * 3, properties{alignment<16>});
            simd<float, CPTT * 4> cwb = block_load<float, CPTT * 4>(conv_w + (size_t)c0 * 4, properties{alignment<16>});
            cs0 = csb.template select<CPTT, 3>(0);
            cs1 = csb.template select<CPTT, 3>(1);
            cs2 = csb.template select<CPTT, 3>(2);
            w0 = cwb.template select<CPTT, 4>(0);
            w1 = cwb.template select<CPTT, 4>(1);
            w2 = cwb.template select<CPTT, 4>(2);
            w3 = cwb.template select<CPTT, 4>(3);
          }

          // V3 (PFE): every row's inputs are loaded into registers BEFORE the ssm_out prefetch flood is issued (the V2
          // early prefetch queued ahead of the per-row loads and stalled the serial row chain); the row loop then reads
          // them from a register queue shifted by one row per iteration (no runtime indexing).
          constexpr int PQ = PFE ? MMAX : 1;
          simd<float, CPTT> px[PQ];
          simd<float, RR> pvx[PQ], pgt[PQ];
          simd<float, MMAX> pal, pbe;
          if constexpr (PFE) {
#pragma unroll
            for (int t = 0; t < MMAX; t++) {
              if (t < m) {
                const float* qkv_t = qkv + (size_t)t * QKV;
                px[t] = block_load<float, CPTT>(qkv_t + c0);
                pvx[t] = block_load<float, RR>(qkv_t + cv0, properties{alignment<8>});
                pgt[t] = block_load<float, RR>(gate + (size_t)t * VD + hh * SK + row0, properties{alignment<8>});
              }
            }
            simd<uint32_t, MMAX> toff(0u, (uint32_t)(NV * 4));
            toff += (uint32_t)(hh * 4);
            simd_mask<MMAX> tm = simd<int, MMAX>(0, 1) < m;
            pal = gather<float, MMAX>(alpha, toff, tm);
            pbe = gather<float, MMAX>(beta, toff, tm);
          }
          if constexpr (LAZY) {
            // ---- replay of the deferred rows (log rows [0, nrep)): that row's state update on its logged inputs
#pragma nounroll
            for (int j = 0; j < lz.nrep; j++) {
              const float* lr = lz.log_rd + (size_t)j * LOG_ROW;
              simd<float, SK> kv_ = block_load<float, SK>(lr + LOG_K + qk * SK);
              simd<float, RR> v_cur = block_load<float, RR>(lr + LOG_V + hh * SK + row0, properties{alignment<8>});
              simd<float, 2> gb = block_load<float, 2>(lr + LOG_GB + 2 * hh, properties{alignment<8>});
              const float g_val = gb[0], b_val = gb[1];
              simd<float, RR> kvm;
#pragma unroll
              for (int r = 0; r < RR; r++) {
                st.template select<SK, 1>(r * SK) *= g_val;
                kvm[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kv_);
              }
              simd<float, RR> delta = (v_cur - kvm) * b_val;
#pragma unroll
              for (int r = 0; r < RR; r++) {
                const float dr = delta[r];
                st.template select<SK, 1>(r * SK) += kv_ * dr;
              }
            }
            if (lz.write_base) {
#pragma unroll
              for (int r = 0; r < RR; r++)
                block_store<float, SK>(const_cast<float*>(state0) + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                                       st.template select<SK, 1>(r * SK).read());
            }
          }

          if constexpr (FUSED) arrive.pre();
#pragma nounroll
          for (int t = 0; t < m; t++) {
            simd<float, SK> qv, kv_;
            simd<float, RR> v_cur, gtv;
            float g_val, b_val;
            {
            const float* qkv_t = qkv + (size_t)t * QKV;
            float* cvo = conv_out(t);
            const uint32_t sbuf = (uint32_t)(t & 1) * (256 * 4);
            simd<float, RR> vx;
            simd<float, CPTT> x;
            float al_, be_;
            if constexpr (PFE) {
              vx = pvx[0];
              gtv = pgt[0];
              x = px[0];
              al_ = pal[0];
              be_ = pbe[0];
#pragma unroll
              for (int i = 0; i + 1 < MMAX; i++) {
                pvx[i] = pvx[i + 1];
                pgt[i] = pgt[i + 1];
                px[i] = px[i + 1];
              }
              pal.template select<MMAX - 1, 1>(0) = pal.template select<MMAX - 1, 1>(1).read();
              pbe.template select<MMAX - 1, 1>(0) = pbe.template select<MMAX - 1, 1>(1).read();
            } else {
              vx = block_load<float, RR>(qkv_t + cv0, properties{alignment<8>});
              gtv = block_load<float, RR>(gate + (size_t)t * VD + hh * SK + row0, properties{alignment<8>});
              al_ = alpha[(size_t)t * NV + hh];
              be_ = beta[(size_t)t * NV + hh];
              x = block_load<float, CPTT>(qkv_t + c0);
            }

            // ---- conv1d + SiLU of the q / k channels (AR K1 step 2)
            {
              simd<float, CPTT> a = w0 * cs0 + w1 * cs1;
              a += w2 * cs2;
              a += w3 * x;
              simd<float, CPTT> act = a / (1.0f + esimd::exp(-a));
              slm_block_store<float, CPTT>(sbuf + cc * 4, act);
              if (hh < NQK && s == 0) {
                simd<float, CPTT * 3> nb;
                nb.template select<CPTT, 3>(0) = cs1;
                nb.template select<CPTT, 3>(1) = cs2;
                nb.template select<CPTT, 3>(2) = x;
                block_store<float, CPTT * 3>(cvo + (size_t)c0 * 3, nb, properties{alignment<16>});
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
              simd<float, RR> av = vw0 * vcs0 + vw1 * vcs1;
              av += vw2 * vcs2;
              av += vw3 * vx;
#pragma unroll
              for (int r = 0; r < RR; r++) {
                const float acc = av[r];
                v_cur[r] = acc / (1.0f + sycl::exp(-acc));
              }
              simd<float, 3 * RR> nv;
              nv.template select<RR, 3>(0) = vcs1;
              nv.template select<RR, 3>(1) = vcs2;
              nv.template select<RR, 3>(2) = vx;
              block_store<float, 3 * RR>(cvo + (size_t)cv0 * 3, nv, properties{alignment<8>});
              vcs0 = vcs1;
              vcs1 = vcs2;
              vcs2 = vx;
            }
            if constexpr (LAZY) {
              // ---- this row's replay log row (read only by a later launch; disjoint from the rows replayed here)
              float* lw = lz.log_wr + (size_t)(lz.log_off + t) * LOG_ROW;
              block_store<float, RR>(lw + LOG_V + hh * SK + row0, v_cur, properties{alignment<8>});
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
            simd<float, RR> kvm, ov;
#pragma unroll
            for (int r = 0; r < RR; r++) {
              st.template select<SK, 1>(r * SK) *= g_val;
              kvm[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kv_);
            }
            simd<float, RR> delta = (v_cur - kvm) * b_val;
#pragma unroll
            for (int r = 0; r < RR; r++) {
              { const float dr = delta[r]; st.template select<SK, 1>(r * SK) += kv_ * dr; }
              ov[r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * qv);
            }
            if (!FUSED && (!LAZY || t == m - 1)) {
              float* sto = LAZY ? lz.state_final : state_out.p[t];
#pragma unroll
              for (int r = 0; r < RR; r++)
                block_store<float, SK>(sto + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                                       st.template select<SK, 1>(r * SK).read());
            }
            {
              simd<float, RR> gs = 1.0f / (1.0f + esimd::exp(-gtv));
              simd<float, RR> yp = ov * nwv;
              yp = yp * gs;
              block_store<float, RR>(o + (size_t)t * VD + hh * SK + row0, yp, properties{alignment<8>});
              // one sum(o^2) partial per row pair (the RR = 2 layout for every RR)
#pragma unroll
              for (int pp = 0; pp < RR / 2; pp++) {
                simd<float, 2> o2 = ov.template select<2, 1>(2 * pp);
                part[(size_t)t * (NV * NP) + hh * NP + s * (ROWS_WG / 2) + tid * (RR / 2) + pp] =
                    detail::sum<float, float, 2>(o2 * o2);
              }
            }
          }
          if constexpr (FUSED) {
            arrive();
            if (!LAZY || m > 0) {
              float* sto = LAZY ? lz.state_final : state_out.p[m - 1];
#pragma unroll
              for (int r = 0; r < RR; r++)
                block_store<float, SK>(sto + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                                       st.template select<SK, 1>(r * SK).read());
            }
          }
#ifndef Q4M_K1_NOPF
#define Q4M_K1_NOPF 0  // bench-only attribution hook: 1 = no ssm_out tail prefetch in k1_body
#endif
          if (!FUSED && !Q4M_K1_NOPF && pf && (!LAZY || m > 0)) {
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

template <bool LAZY, bool PFE = false, int RR = R>
static void submit_k1m(sycl::queue& q, int m, const float* qkv, const float* alpha, const float* beta,
                       const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                       const float* state0, RowPtrs state_out, float* o, float* part, const float* gate,
                       const float* ssm_norm, RowPtrs conv_out, const void* pf_scales, const void* pf_values,
                       Lazy lz = Lazy{}) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(NV * S * (ROWS_WG / RR)), sycl::range<1>(ROWS_WG / RR)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          slm_init<2 * 256 * 4>();
          const CoFixed co{&conv_out};
          k1_body<LAZY, CoFixed, PFE, RR>(wg / S, wg % S, tid, (size_t)it.get_global_id(0), true, m, qkv, alpha, beta, conv_state0,
                        conv_w, ssm_a, dt_bias, state0, state_out, o, part, gate, ssm_norm, co, pf_scales, pf_values,
                        lz);
        });
  });
}

// ---- K1C (df2-gdn-opt, LAIATH_Q4M_GDN1_CHUNK=1 = impl bit 16; lazy entry only, m = 0 and 2..8): the chunked (WY)
// form of the gated delta rule over the verify rows, and over the replayed log rows. Same grid / row ownership /
// outputs as k1_body (WG = (v-head hh, slice s), 16 threads x RR = 2 state rows; o / part / conv_out / log layouts
// unchanged), but no serial per-row chain on the state:
//   phase A (no state): every row's inputs preloaded (rows t < m of the fixed C = 8 slots), q / k conv + SiLU of all
//     rows -> SLM, v conv, g / b, conv_out and the log v / g / b rows (bit-identical to k1_body);
//   barrier; phase B: thread (t = tid >> 1, w = tid & 1) L2-normalizes q (w = 0, x 1/sqrt(128)) / k (w = 1) of row t
//     in SLM (k1_body's arithmetic: the log k row is bit-identical), + the replay Gram rows;
//   barrier; phase B2: Gram rows QK[t][j <= t] = q_t . k_j (w = 0) / KK[t][j < t] = k_t . k_j (w = 1); replay chunk;
//   barrier; phase C: per state row s: a_t = s . k_t, c_t = s . q_t (t < m, independent dot products), then
//     with D[t][j] = g_{j+1} .. g_t (D[t][t] = 1) and Gam_t = g_0 .. g_t:
//       delta_t = (v_t - (Gam_t a_t + sum_{j<t} D[t][j] KK[t][j] delta_j)) * b_t
//       o_t     = Gam_t c_t + sum_{j<=t} D[t][j] QK[t][j] delta_j
//       s      <- Gam_{m-1} s + sum_{j<m} (D[m-1][j] delta_j) k_j
//     which is the sequential s <- g s; delta = (v - s.k) b; s += k delta; o = s.q expanded over the chunk (the same
//     terms, a different rounding order: tolerance vs the AR chain, not bit-equal). The replay rows run the same
//     chunk (no outputs) on the base state first (log k / v / g / b inputs), stored back with write_base.
// Row m-invariance: row t reads only rows j <= t (conv chain, norms, Gram rows, delta / o recurrences), with a fixed
// per-row operation sequence (C = 8 slots, compile-time unrolled; rows >= m are skipped, never read), so row t's
// bits do not depend on m or on the rows after it. Fixed-order reductions, no atomics: deterministic run to run.
// State: f32 in registers for the whole call (no rounding at any row boundary); the stored state_final / base are
// f32 as in k1_body. 3 WG barriers per call instead of one per row.
#ifndef KC_DBG
#define KC_DBG 0  // bench ablation only: 1 no conv_out, 2 no log, 4 no o/part, 8 no state_final, 16 no prefetch
#endif
constexpr int KC_C = MMAX;                                    // chunk slots (verify rows padded to 8; replay <= 8)
constexpr uint32_t KC_ACT = 0;                                // [8][256] q | k SiLU, L2-normalized in place
constexpr uint32_t KC_GR = KC_ACT + KC_C * 256 * 4;           // [2][8][8] QK (w = 0) / KK (w = 1) Gram rows
constexpr uint32_t KC_RK = KC_GR + 2 * 64 * 4;                // [8][128] replay log k rows
constexpr uint32_t KC_RG = KC_RK + KC_C * SK * 4;             // [2][8][8] replay KK Gram rows (entries j & 1 == w)
constexpr uint32_t KC_OB = KC_RK;                             // CS: [8][32] y_pre (aliases KC_RK: written after
constexpr uint32_t KC_PB = KC_OB + KC_C * 32 * 4;             //   the 3rd barrier, RK last read before it); [8][16] partials
constexpr uint32_t KC_SLM_F = KC_RG + 2 * 64 * 4;             // the fused launch's K1 role (no log / conv staging)
constexpr uint32_t KC_LV = KC_SLM_F;                          // CS (two-launch only): [8][32] log v_cur
constexpr uint32_t KC_CV = KC_LV + KC_C * 32 * 4;             // CS (two-launch only): [3][8][32] v conv_out taps
constexpr uint32_t KC_SLM = KC_CV + 3 * KC_C * 32 * 4;
static_assert(KC_PB + KC_C * 16 * 4 <= KC_RG, "o / part staging fits the replay k rows");
static_assert(LOG_ROWS <= KC_C, "replay chunk covers every log row");

// CS = coalesced stores: the per-row o / part / log v / v conv_out pieces of the WG go through SLM and leave as one
// 128 / 64 / 128 / 384-byte block per (row, WG) instead of 8 / 4 / 8 / 24 bytes per thread (same values, same
// addresses). PFM = ssm_out L3 prefetch: 0 = 512 B + scales of the K2 row of this thread at the end (k1_body's),
// 1 = the whole K2 row (4 KiB + scales) right after the state has been consumed by the phase C dot products,
// 2 = the whole K2 row at the start of phase B.
// TT = threads per WG (16: RR = 2 state rows per thread; 8: RR = 4, the fused launch's K1 role). FUSED (lazy, m >= 2):
// the WG arrives on the fused launch's gate (arrive.pre(): K1 loads done, the K2 role may start its weight stream)
// right after the phase C dot products consumed the state, and on the K1 counter (arrive(): release fence on the o /
// part stores) right after the o / part stores; only then the final state is stored. Every per-row value is the same
// arithmetic for every TT / FUSED (the 64 sum(o^2) partials of a head keep the one-per-row-pair layout).
template <bool CS, int PFM, int TT, bool FUSED, class CO, class ARR = int>
SYCL_ESIMD_FUNCTION static inline void k1c_body(const int hh, const int s, const int tid, const size_t pf_g,
                                               const int m, const float* qkv, const float* alpha, const float* beta,
                                               const float* conv_state0, const float* conv_w, const float* ssm_a,
                                               const float* dt_bias, float* state0, float* o, float* part,
                                               const float* gate, const float* ssm_norm, const CO& conv_out,
                                               const void* pf_scales, const void* pf_values, const Lazy lz,
                                               const ARR arrive = ARR{}) {
  constexpr int RR = ROWS_WG / TT, CPTT = 256 / TT, C = KC_C, NRI = 2 * C / TT;
  static_assert((TT == 16 || TT == 8) && RR % 2 == 0, "phase B maps the 16 (row, q|k) roles onto 16 or 8 threads");
  static_assert(!FUSED || PFM == 3, "the fused launch streams ssm_out itself");
  constexpr bool CSA = CS && !FUSED;  // log v / v conv_out staging (KC_LV / KC_CV exist only in the two-launch SLM)
  const int qk = hh & (NQK - 1);
  const int row0 = s * ROWS_WG + tid * RR;
  const int nrep = lz.nrep;
#define KC_ROLES for (int ri_ = 0; ri_ < NRI; ri_++) { const int tb = (tid + ri_ * TT) >> 1, wb = (tid + ri_ * TT) & 1;
#define KC_ROLES_END }
  auto pf_full = [&]() SYCL_ESIMD_FUNCTION {
    const uint8_t* rvp = (const uint8_t*)pf_values + pf_g * KDIM;
#pragma unroll
    for (int c = 0; c < KDIM / 512; c++)
      xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                         xmem::cache_hint::cached>(reinterpret_cast<const uint64_t*>(rvp + c * 512));
    xmem::lsc_prefetch<uint64_t, 32, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                       xmem::cache_hint::cached>(
        reinterpret_cast<const uint64_t*>((const uint8_t*)pf_scales + pf_g * (KDIM / 32) * 2));
  };

  // ---- state rows (read once, f32 in registers for the whole call)
  simd<float, RR * SK> st;
#pragma unroll
  for (int r = 0; r < RR; r++)
    st.template select<SK, 1>(r * SK) = block_load<float, SK>(state0 + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK);

  // ---- replay log inputs: k rows -> SLM (thread = half of row tb), own v rows, (g, b) per row
  simd<float, RR> rv[C];
  simd<float, C> rgv = 1.0f, rbv = 0.0f;
  if (nrep > 0) {
    KC_ROLES
    if (tb < nrep) {
      simd<float, SK / 2> kh =
          block_load<float, SK / 2>(lz.log_rd + (size_t)tb * LOG_ROW + LOG_K + qk * SK + wb * (SK / 2));
      slm_block_store<float, SK / 2>(KC_RK + (tb * SK + wb * (SK / 2)) * 4, kh);
    }
    KC_ROLES_END
#pragma unroll
    for (int j = 0; j < C; j++)
      if (j < nrep)
        rv[j] = block_load<float, RR>(lz.log_rd + (size_t)j * LOG_ROW + LOG_V + hh * SK + row0, properties{alignment<8>});
    simd<uint32_t, C> goff(0u, (uint32_t)(LOG_ROW * 4));
    goff += (uint32_t)((LOG_GB + 2 * hh) * 4);
    simd_mask<C> jm = simd<int, C>(0, 1) < nrep;
    rgv.merge(gather<float, C>(lz.log_rd, goff, jm), jm);
    rbv.merge(gather<float, C>(lz.log_rd, goff + 4u, jm), jm);
  }

  // ---- phase A: inputs of rows t < m, conv / SiLU, g / b, conv_out and log v / g / b
  simd<float, RR> vc[C], gt[C];
  simd<float, C> gv = 1.0f, bv = 0.0f;
  simd<float, RR> nwv;
  if (m > 0) {
    const int cv0 = 4096 + hh * SK + row0;
    simd<float, 3 * RR> vcs = block_load<float, 3 * RR>(conv_state0 + (size_t)cv0 * 3, properties{alignment<8>});
    simd<float, 4 * RR> vcw = block_load<float, 4 * RR>(conv_w + (size_t)cv0 * 4, properties{alignment<16>});
    simd<float, RR> vcs0 = vcs.template select<RR, 3>(0), vcs1 = vcs.template select<RR, 3>(1),
                    vcs2 = vcs.template select<RR, 3>(2);
    const simd<float, RR> vw0 = vcw.template select<RR, 4>(0), vw1 = vcw.template select<RR, 4>(1),
                          vw2 = vcw.template select<RR, 4>(2), vw3 = vcw.template select<RR, 4>(3);
    nwv = block_load<float, RR>(ssm_norm + row0, properties{alignment<8>});
    const float dtb_ = dt_bias[hh], sa_ = ssm_a[hh];
    const int cc = tid * CPTT;
    const int c0 = (cc / SK) * 2048 + qk * SK + (cc % SK);
    simd<float, CPTT * 3> csb = block_load<float, CPTT * 3>(conv_state0 + (size_t)c0 * 3, properties{alignment<16>});
    simd<float, CPTT * 4> cwb = block_load<float, CPTT * 4>(conv_w + (size_t)c0 * 4, properties{alignment<16>});
    simd<float, CPTT> cs0 = csb.template select<CPTT, 3>(0), cs1 = csb.template select<CPTT, 3>(1),
                      cs2 = csb.template select<CPTT, 3>(2);
    const simd<float, CPTT> w0 = cwb.template select<CPTT, 4>(0), w1 = cwb.template select<CPTT, 4>(1),
                            w2 = cwb.template select<CPTT, 4>(2), w3 = cwb.template select<CPTT, 4>(3);
    simd<float, CPTT> px[C];
    simd<float, RR> pvx[C];
#pragma unroll
    for (int t = 0; t < C; t++) {
      if (t < m) {
        const float* qkv_t = qkv + (size_t)t * QKV;
        px[t] = block_load<float, CPTT>(qkv_t + c0);
        pvx[t] = block_load<float, RR>(qkv_t + cv0, properties{alignment<8>});
        gt[t] = block_load<float, RR>(gate + (size_t)t * VD + hh * SK + row0, properties{alignment<8>});
      }
    }
    simd<uint32_t, C> toff(0u, (uint32_t)(NV * 4));
    toff += (uint32_t)(hh * 4);
    simd_mask<C> tm = simd<int, C>(0, 1) < m;
    simd<float, C> pal = gather<float, C>(alpha, toff, tm);
    simd<float, C> pbe = gather<float, C>(beta, toff, tm);
#pragma unroll
    for (int t = 0; t < C; t++) {
      if (t < m) {
        float* cvo = conv_out(t);
        const simd<float, CPTT> x = px[t];
        simd<float, CPTT> a = w0 * cs0 + w1 * cs1;
        a += w2 * cs2;
        a += w3 * x;
        simd<float, CPTT> act = a / (1.0f + esimd::exp(-a));
        slm_block_store<float, CPTT>(KC_ACT + (t * 256 + cc) * 4, act);
        if (!(KC_DBG & 1) && hh < NQK && s == 0) {
          simd<float, CPTT * 3> nb;
          nb.template select<CPTT, 3>(0) = cs1;
          nb.template select<CPTT, 3>(1) = cs2;
          nb.template select<CPTT, 3>(2) = x;
          block_store<float, CPTT * 3>(cvo + (size_t)c0 * 3, nb, properties{alignment<16>});
        }
        cs0 = cs1;
        cs1 = cs2;
        cs2 = x;
        const float x_ = pal[t] + dtb_;
        const float sp = (x_ > 20.0f) ? x_ : sycl::log(1.0f + sycl::exp(x_));
        const float gl = sa_ * sp;
        const float g_val = sycl::exp2(gl * 1.4426950408889634f);
        const float be_ = pbe[t];
        const float b_val = 1.0f / (1.0f + sycl::exp(-be_));
        gv[t] = g_val;
        bv[t] = b_val;
        const simd<float, RR> vx = pvx[t];
        simd<float, RR> av = vw0 * vcs0 + vw1 * vcs1;
        av += vw2 * vcs2;
        av += vw3 * vx;
        simd<float, RR> v_cur;
#pragma unroll
        for (int r = 0; r < RR; r++) {
          const float acc = av[r];
          v_cur[r] = acc / (1.0f + sycl::exp(-acc));
        }
        vc[t] = v_cur;
        simd<float, 3 * RR> nv;
        nv.template select<RR, 3>(0) = vcs1;
        nv.template select<RR, 3>(1) = vcs2;
        nv.template select<RR, 3>(2) = vx;
        if constexpr (CSA) {
          slm_block_store<float, RR>(KC_CV + ((0 * C + t) * 32 + tid * RR) * 4, vcs1);
          slm_block_store<float, RR>(KC_CV + ((1 * C + t) * 32 + tid * RR) * 4, vcs2);
          slm_block_store<float, RR>(KC_CV + ((2 * C + t) * 32 + tid * RR) * 4, vx);
        } else if (!(KC_DBG & 1)) {
          block_store<float, 3 * RR>(cvo + (size_t)cv0 * 3, nv, properties{alignment<8>});
        }
        vcs0 = vcs1;
        vcs1 = vcs2;
        vcs2 = vx;
        float* lw = lz.log_wr + (size_t)(lz.log_off + t) * LOG_ROW;
        if constexpr (CSA) slm_block_store<float, RR>(KC_LV + (t * 32 + tid * RR) * 4, v_cur);
        else if (!(KC_DBG & 2)) block_store<float, RR>(lw + LOG_V + hh * SK + row0, v_cur, properties{alignment<8>});
        if (!(KC_DBG & 2) && s == 0 && tid == 0) {
          simd<float, 2> gb;
          gb[0] = g_val;
          gb[1] = b_val;
          block_store<float, 2>(lw + LOG_GB + 2 * hh, gb, properties{alignment<8>});
        }
      }
    }
  }
  barrier();

  if constexpr (PFM == 2) { if (m > 0) pf_full(); }
  if constexpr (CSA) {
    KC_ROLES
    if (tb < m) {
      if (wb == 0) {
        if (!(KC_DBG & 2))
          block_store<float, 32>(lz.log_wr + (size_t)(lz.log_off + tb) * LOG_ROW + LOG_V + hh * SK + s * ROWS_WG,
                                 slm_block_load<float, 32>(KC_LV + tb * 32 * 4));
      } else if (!(KC_DBG & 1)) {
        simd<float, 96> cv;
        cv.template select<32, 3>(0) = slm_block_load<float, 32>(KC_CV + ((0 * C + tb) * 32) * 4);
        cv.template select<32, 3>(1) = slm_block_load<float, 32>(KC_CV + ((1 * C + tb) * 32) * 4);
        cv.template select<32, 3>(2) = slm_block_load<float, 32>(KC_CV + ((2 * C + tb) * 32) * 4);
        float* cvo = conv_out(tb);
        cvo += (size_t)(4096 + hh * SK + s * ROWS_WG) * 3;
        block_store<float, 64>(cvo, cv.template select<64, 1>(0).read(), properties{alignment<16>});
        block_store<float, 32>(cvo + 64, cv.template select<32, 1>(64).read(), properties{alignment<16>});
      }
    }
    KC_ROLES_END
  }
  // ---- phase B: L2 norm of (row tb, q | k) in place (k1_body's arithmetic) + the log k row; replay Gram rows
  KC_ROLES
  if (tb < m) {
    const uint32_t ao = KC_ACT + (tb * 256 + wb * SK) * 4;
    simd<float, SK> v = slm_block_load<float, SK>(ao);
    const float sq = detail::sum<float, float, SK>(v * v);
    v = v * (1.0f / sycl::sqrt(sq + 1e-12f));
    if (wb == 0) v = v * QSCALE;
    slm_block_store<float, SK>(ao, v);
    if (wb == 1 && s == 0 && hh < NQK)
      block_store<float, SK>(lz.log_wr + (size_t)(lz.log_off + tb) * LOG_ROW + LOG_K + qk * SK, v);
  }
  if (nrep > 0 && tb < nrep) {
    simd<float, C> grow = 0.0f;
    const simd<float, SK> a = slm_block_load<float, SK>(KC_RK + tb * SK * 4);
#pragma unroll
    for (int j = 0; j + 1 < C; j++)
      if (j < tb && (j & 1) == wb)
        grow[j] = detail::sum<float, float, SK>(a * slm_block_load<float, SK>(KC_RK + j * SK * 4));
    slm_block_store<float, C>(KC_RG + (wb * 64 + tb * C) * 4, grow);
  }
  KC_ROLES_END
  barrier();

  // ---- phase B2: Gram rows of the verify rows (row tb: w = 0 QK[tb][j <= tb], w = 1 KK[tb][j < tb])
  KC_ROLES
  if (tb < m) {
    simd<float, C> grow = 0.0f;
    const simd<float, SK> a = slm_block_load<float, SK>(KC_ACT + (tb * 256 + wb * SK) * 4);
    const int jn = tb + 1 - wb;
#pragma unroll
    for (int j = 0; j < C; j++)
      if (j < jn) grow[j] = detail::sum<float, float, SK>(a * slm_block_load<float, SK>(KC_ACT + (j * 256 + SK) * 4));
    slm_block_store<float, C>(KC_GR + (wb * 64 + tb * C) * 4, grow);
  }
  KC_ROLES_END
  // ---- replay chunk (base state + log rows [0, nrep)), stored back with write_base
  if (nrep > 0) {
    const simd<float, 64> G0 = slm_block_load<float, 64>(KC_RG), G1 = slm_block_load<float, 64>(KC_RG + 64 * 4);
    simd<float, RR> a[C], dl[C];
#pragma unroll
    for (int j = 0; j < C; j++)
      if (j < nrep) {
        const simd<float, SK> kj = slm_block_load<float, SK>(KC_RK + j * SK * 4);
#pragma unroll
        for (int r = 0; r < RR; r++) a[j][r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kj);
      }
    float gam = 1.0f;
    simd<float, C> D = 1.0f;
#pragma unroll
    for (int t = 0; t < C; t++) {
      if (t < nrep) {
        const float g_t = rgv[t];
        gam *= g_t;
        D *= g_t;
        D[t] = 1.0f;
        simd<float, RR> acc = a[t] * gam;
#pragma unroll
        for (int j = 0; j < t; j++) {
          const float kk = (j & 1) ? G1[t * C + j] : G0[t * C + j];
          const float dj = D[j];
          acc += dl[j] * (dj * kk);
        }
        const float b_t = rbv[t];
        dl[t] = (rv[t] - acc) * b_t;
      }
    }
    st *= gam;
#pragma unroll
    for (int j = 0; j < C; j++)
      if (j < nrep) {
        const simd<float, SK> kj = slm_block_load<float, SK>(KC_RK + j * SK * 4);
#pragma unroll
        for (int r = 0; r < RR; r++) {
          const float dj = D[j], cf = dj * dl[j][r];
          st.template select<SK, 1>(r * SK) += kj * cf;
        }
      }
    if (lz.write_base) {
#pragma unroll
      for (int r = 0; r < RR; r++)
        block_store<float, SK>(state0 + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK, st.template select<SK, 1>(r * SK).read());
    }
  }
  barrier();
  if (m <= 0) return;

  // ---- phase C: the verify chunk on the (replayed) state
  const simd<float, 64> QK = slm_block_load<float, 64>(KC_GR), KK = slm_block_load<float, 64>(KC_GR + 64 * 4);
  simd<float, RR> a[C], c[C], dl[C];
#pragma unroll
  for (int t = 0; t < C; t++)
    if (t < m) {
      const simd<float, SK> kt = slm_block_load<float, SK>(KC_ACT + (t * 256 + SK) * 4);
      const simd<float, SK> qt = slm_block_load<float, SK>(KC_ACT + (t * 256) * 4);
#pragma unroll
      for (int r = 0; r < RR; r++) {
        a[t][r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * kt);
        c[t][r] = detail::sum<float, float, SK>(st.template select<SK, 1>(r * SK).read() * qt);
      }
    }
  if constexpr (PFM == 1) pf_full();
  if constexpr (FUSED) arrive.pre();
  float gam = 1.0f;
  simd<float, C> D = 1.0f;
#pragma unroll
  for (int t = 0; t < C; t++) {
    if (t < m) {
      const float g_t = gv[t];
      gam *= g_t;
      D *= g_t;
      D[t] = 1.0f;
      simd<float, RR> acc = a[t] * gam;
#pragma unroll
      for (int j = 0; j < t; j++) {
        const float dj = D[j], kk = KK[t * C + j];
        acc += dl[j] * (dj * kk);
      }
      const float b_t = bv[t];
      dl[t] = (vc[t] - acc) * b_t;
      simd<float, RR> ov = c[t] * gam;
#pragma unroll
      for (int j = 0; j <= t; j++) {
        const float dj = D[j], qq = QK[t * C + j];
        ov += dl[j] * (dj * qq);
      }
      simd<float, RR> gs = 1.0f / (1.0f + esimd::exp(-gt[t]));
      simd<float, RR> yp = ov * nwv;
      yp = yp * gs;
      if constexpr (CS) {
        slm_block_store<float, RR>(KC_OB + (t * 32 + tid * RR) * 4, yp);
#pragma unroll
        for (int pp = 0; pp < RR / 2; pp++) {
          simd<float, 2> o2 = ov.template select<2, 1>(2 * pp);
          slm_block_store<float, 1>(KC_PB + (t * 16 + tid * (RR / 2) + pp) * 4,
                                    simd<float, 1>(detail::sum<float, float, 2>(o2 * o2)));
        }
      } else if (!(KC_DBG & 4)) {
        block_store<float, RR>(o + (size_t)t * VD + hh * SK + row0, yp, properties{alignment<8>});
#pragma unroll
        for (int pp = 0; pp < RR / 2; pp++) {
          simd<float, 2> o2 = ov.template select<2, 1>(2 * pp);
          part[(size_t)t * (NV * NP) + hh * NP + s * (ROWS_WG / 2) + tid * (RR / 2) + pp] = detail::sum<float, float, 2>(o2 * o2);
        }
      }
    }
  }
  st *= gam;
#pragma unroll
  for (int j = 0; j < C; j++)
    if (j < m) {
      const simd<float, SK> kj = slm_block_load<float, SK>(KC_ACT + (j * 256 + SK) * 4);
#pragma unroll
      for (int r = 0; r < RR; r++) {
        const float dj = D[j], cf = dj * dl[j][r];
        st.template select<SK, 1>(r * SK) += kj * cf;
      }
    }
  if constexpr (CS) {
    barrier();
    KC_ROLES
    if (tb < m && !(KC_DBG & 4)) {
      if (wb == 0)
        block_store<float, 32>(o + (size_t)tb * VD + hh * SK + s * ROWS_WG, slm_block_load<float, 32>(KC_OB + tb * 32 * 4));
      else
        block_store<float, 16>(part + (size_t)tb * (NV * NP) + hh * NP + s * (ROWS_WG / 2),
                               slm_block_load<float, 16>(KC_PB + tb * 16 * 4));
    }
    KC_ROLES_END
  }
  if constexpr (FUSED) arrive();
#pragma unroll
  for (int r = 0; r < RR; r++)
    if (!(KC_DBG & 8)) block_store<float, SK>(lz.state_final + (size_t)hh * SK * SK + (size_t)(row0 + r) * SK,
                           st.template select<SK, 1>(r * SK).read());
#undef KC_ROLES
#undef KC_ROLES_END
  if (PFM == 0 && !(KC_DBG & 16)) {
    // ssm_out L3 prefetch of the K2 row of this global thread (as k1_body), fire-and-forget
    const uint8_t* rvp = (const uint8_t*)pf_values + pf_g * KDIM;
    xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                       xmem::cache_hint::cached>(reinterpret_cast<const uint64_t*>(rvp));
    xmem::lsc_prefetch<uint64_t, 32, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                       xmem::cache_hint::cached>(
        reinterpret_cast<const uint64_t*>((const uint8_t*)pf_scales + pf_g * (KDIM / 32) * 2));
  }
}

template <bool CS, int PFM, int TT = T>
static void submit_k1c(sycl::queue& q, int m, const float* qkv, const float* alpha, const float* beta,
                       const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                       float* state0, float* o, float* part, const float* gate, const float* ssm_norm, RowPtrs conv_out,
                       const void* pf_scales, const void* pf_values, Lazy lz) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(NV * S * TT), sycl::range<1>(TT)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       const int wg = (int)it.get_group(0);
                       const int tid = (int)it.get_local_id(0);
                       slm_init<KC_SLM>();
                       const CoVal co(conv_out);
                       k1c_body<CS, PFM, TT, false>(wg / S, wg % S, tid, (size_t)it.get_global_id(0), m, qkv, alpha, beta, conv_state0,
                                conv_w, ssm_a, dt_bias, state0, o, part, gate, ssm_norm, co, pf_scales, pf_values, lz);
                     });
  });
}

// impl bits of the K1C path: 32 = CS (coalesced stores), 64 = PFM 1, 128 = PFM 2, 64 | 128 = PFM 3 (no ssm_out
// prefetch), 256 = 8 threads per WG (RR = 4), 512 = the fused K1C + K2 launch (lazy, m >= 2; see submit_fused_c).
static void submit_k1c_sel(sycl::queue& q, int impl, int m, const float* qkv, const float* alpha, const float* beta,
                           const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                           float* state0, float* o, float* part, const float* gate, const float* ssm_norm,
                           RowPtrs conv_out, const void* pf_scales, const void* pf_values, Lazy lz) {
#define K1C_GO(cs, pfm, tt) submit_k1c<cs, pfm, tt>(q, m, qkv, alpha, beta, conv_state0, conv_w, ssm_a, dt_bias, state0, o, \
                                            part, gate, ssm_norm, conv_out, pf_scales, pf_values, lz)
  const bool cs = (impl & 32) != 0;
  const int pfm = ((impl & 192) == 192) ? 3 : (impl & 64) ? 1 : (impl & 128) ? 2 : 0;
  if (impl & 256) {
    if (cs) { if (pfm == 3) K1C_GO(true, 3, 8); else K1C_GO(true, 0, 8); }
    else { if (pfm == 3) K1C_GO(false, 3, 8); else K1C_GO(false, 0, 8); }
    return;
  }
  if (cs) { if (pfm == 1) K1C_GO(true, 1, 16); else if (pfm == 2) K1C_GO(true, 2, 16); else if (pfm == 3) K1C_GO(true, 3, 16); else K1C_GO(true, 0, 16); }
  else { if (pfm == 1) K1C_GO(false, 1, 16); else if (pfm == 2) K1C_GO(false, 2, 16); else if (pfm == 3) K1C_GO(false, 3, 16); else K1C_GO(false, 0, 16); }
#undef K1C_GO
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

// K2 form knob (default since df2-gdn-int r6 = 3, K2R; `0` / `1` = the K-M12 RW 1 form, `2` = r3 RW 2, bit-equal to 1):
//   LAIATH_Q4M_GDN1_K2RW=2  K2 with 2 output rows per thread (r3 form, 1024 threads) instead of 1 (2048 threads)
//   LAIATH_Q4M_GDN1_K2RW=3 / 4  K2R (df2-gdn-opt r5, experiment): k2r_body, RW = 2 / 4 output rows per thread with
//                           32-lane accumulators, 128 GRF (see k2r_body). Tolerance vs the AR ssm_out (not bitwise).
inline int k2_rw_mode() {
  // Default (unset / diagnostics off) = 3 (K2R, df2-gdn-int r6); `0` or `1` = the K-M12 RW 1 K2 (bit-equal to core_rows).
  static const int v = [] {
    const char* e = laiath_diag_getenv("LAIATH_Q4M_GDN1_K2RW");
    if (!e || !e[0]) return 3;
    return (e[0] >= '2' && e[0] <= '4') ? e[0] - '0' : 1;
  }();
  return v;
}
inline bool k2_rw1() { return k2_rw_mode() == 1; }

// ---- K2R (df2-gdn-opt r5, LAIATH_Q4M_GDN1_K2RW=3|4; numeric contract §3.2). The K-M12 K2 (k2m_body, RW 1) is
// SLM-bandwidth bound at m >= 3: every thread re-reads the whole normalized y (M x 16 KiB) from SLM for ONE output row
// (2048 x M x 16 KiB = 168 MB of SLM reads at m = 5, unitrace), ~1.35 us per row on top of the 8.9 MB weight stream.
// K2R gives each thread RW output rows so every SLM y load feeds RW rows (SLM reads / RW), and shrinks each (row, t)
// accumulator from 128 to 32 lanes (acc += w[32 q .. 32 q + 32) * y[...], q = 0..3 in order, then one 32-lane sum)
// so RW = 2 / 4 still fits 128 GRF (no 256-GRF halving of the resident threads). Per row the operation sequence
// depends on neither M nor the other rows (bitwise m-invariant), fixed order (run-to-run deterministic); the sum order
// differs from the AR ssm_out, so rows agree with it to rounding.
// GROUPED (m = 6..8, as k2m_body's K-M16 form): the grid holds 2 groups of HIDDEN / RW threads; group g runs rows
// [g * M, g * M + mg) of m_tot with the same per-row operations, so K2R rows stay bitwise m-invariant over m = 2..8.
template <int M, int RW, int PRE, bool GROUPED = false>
SYCL_ESIMD_FUNCTION static inline void k2r_body(sycl::nd_item<1> it, const float* o, const float* part,
                                               const void* scales, const void* values, float* out, int m_tot = M) {
  constexpr int COLS = KDIM / K2_TW;                   // 128 columns per thread (prologue)
  constexpr int NB = KDIM / 512;                       // 8 weight chunks of 512 per row
  static_assert(NB % PRE == 0, "PRE must divide 8");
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
  simd<sycl::half, 16> sc[RW][PRE];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int j = 0; j < PRE; j++) {
      w[r][j] = block_load<int8_t, 512>(rv + (size_t)r * KDIM + j * 512, properties{alignment<16>});
      sc[r][j] = block_load<sycl::half, 16>(rs + (size_t)r * (KDIM / 32) + j * 16, properties{alignment<16>});
    }
#pragma unroll
  for (int t = 0; t < M; t++) {                        // prologue: the k2m_body arithmetic (CW = 128, NC = 1)
    const int col0 = tid * COLS;
    const int hd = col0 / SK;
    simd<float, NP> pp = block_load<float, NP>(part + (size_t)t * (NV * NP) + hd * NP);
    const float sq = detail::sum<float, float, NP>(pp);
    const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
    simd<float, COLS> yp = block_load<float, COLS>(o + (size_t)t * KDIM + col0);
    yp = yp * rsq;
    slm_block_store<float, COLS>((t * KDIM + col0) * 4, yp);
    if (GROUPED && t + 1 >= mg) break;                 // a short group reads no row past its own
  }
  barrier();
  simd<float, 32> acc[RW][M];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int t = 0; t < M; t++) acc[r][t] = 0.0f;
#pragma unroll
  for (int i = 0; i < NB; i++) {
    const int J = i % PRE;
#pragma unroll
    for (int sub = 0; sub < 4; sub++) {
      simd<float, 128> wd[RW];
#pragma unroll
      for (int r = 0; r < RW; r++) {
        simd<float, 16> d16 = convert<float>(sc[r][J].read());
        wd[r] = convert<float>(w[r][J].template select<128, 1>(sub * 128).read());
        simd<float, 128> dexp;
#pragma unroll
        for (int b4 = 0; b4 < 4; b4++) { const float dv = d16[sub * 4 + b4]; dexp.template select<32, 1>(b4 * 32) = dv; }
        wd[r] = wd[r] * dexp;
      }
#pragma unroll
      for (int t = 0; t < M; t++) {
        simd<float, 128> yv = slm_block_load<float, 128>((t * KDIM + i * 512 + sub * 128) * 4);
#pragma unroll
        for (int r = 0; r < RW; r++)
#pragma unroll
          for (int qq = 0; qq < 4; qq++)
            acc[r][t] = xmem::fma(wd[r].template select<32, 1>(qq * 32).read(), yv.template select<32, 1>(qq * 32).read(), acc[r][t]);  // explicit fma: no backend freedom (r6)
      }
    }
    if (i + PRE < NB) {
#pragma unroll
      for (int r = 0; r < RW; r++) {
        w[r][J] = block_load<int8_t, 512>(rv + (size_t)r * KDIM + (i + PRE) * 512, properties{alignment<16>});
        sc[r][J] = block_load<sycl::half, 16>(rs + (size_t)r * (KDIM / 32) + (i + PRE) * 16, properties{alignment<16>});
      }
    }
  }
#pragma unroll
  for (int t = 0; t < M; t++) {
    if (GROUPED && t >= mg) break;                     // inactive rows of a short group (SLM rows never written)
#pragma unroll
    for (int r = 0; r < RW; r++) out[(size_t)t * HIDDEN + row0 + r] = detail::sum<float, float, 32>(acc[r][t]);
  }
}

template <int M, int RW, int PRE>
static void submit_k2r(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                       float* out) {
  static_assert(HIDDEN % RW == 0 && (HIDDEN / RW) % K2_TW == 0, "bad K2R shape");
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / RW), sycl::range<1>(K2_TW)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2r_body<M, RW, PRE>(it, o, part, scales, values, out); });
  });
}

template <int RW, int PRE>
static void submit_k2rg(sycl::queue& q, int m, const float* o, const float* part, const void* scales,
                        const void* values, float* out) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(2 * HIDDEN / RW), sycl::range<1>(K2_TW)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       k2r_body<K2G_M, RW, PRE, true>(it, o, part, scales, values, out, m);
                     });
  });
}

// K-M16: m = 6..8 rows as 2 groups of K2G_M rows in ONE launch (RW = 1, 128 GRF). K2RW=2 does not apply; K2RW=3 / 4
// (K2R) run the grouped K2R so the K2R rows stay bitwise m-invariant over m = 2..8.
// q4m-dec-H LAIATH_H_GDN_K2ONE=1 (default off): the m = 6..8 K2R (K2RW=3) as ONE group of 8 rows (k2r_body<8, 2, 2,
// GROUPED> over HIDDEN / 2 threads, 128 KiB SLM per work-group, one work-group per Xe core) instead of two groups of 4
// that each stream the whole 8.9 MB ssm_out weight. Rows >= m are inactive (no SLM row, no store) exactly as in a short
// group; every row's operation sequence is the K2R one (does not depend on M or the group) -> bit-identical rows.
inline bool h_k2one() {
  static const bool on = [] { const char* e = laiath_diag_getenv("LAIATH_H_GDN_K2ONE"); return e && e[0] == '1'; }();
  return on;
}
static void submit_k2rone(sycl::queue& q, int m, const float* o, const float* part, const void* scales,
                          const void* values, float* out) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN / 2), sycl::range<1>(K2_TW)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       k2r_body<8, 2, 2, true>(it, o, part, scales, values, out, m);
                     });
  });
}
static void submit_k2g(sycl::queue& q, int m, const float* o, const float* part, const void* scales,
                       const void* values, float* out) {
  if (k2_rw_mode() == 3 && h_k2one()) { submit_k2rone(q, m, o, part, scales, values, out); return; }
  if (k2_rw_mode() == 3) { submit_k2rg<2, 2>(q, m, o, part, scales, values, out); return; }
  if (k2_rw_mode() == 4) { submit_k2rg<4, 1>(q, m, o, part, scales, values, out); return; }
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(2 * HIDDEN), sycl::range<1>(K2_TW)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       k2m_body<K2G_M, 1, true>(it, o, part, scales, values, out, m);
                     });
  });
}

template <int M>
static void submit_k2m_sel(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                           float* out) {
  const int md = k2_rw_mode();
  if (md == 3) submit_k2r<M, 2, 2>(q, o, part, scales, values, out);
  else if (md == 4) submit_k2r<M, 4, 1>(q, o, part, scales, values, out);
  else if (md == 1) submit_k2m<M, 1>(q, o, part, scales, values, out);
  else submit_k2m<M, K2_RW>(q, o, part, scales, values, out);
}

// ---- V3 K2 (df2-gdn-opt, LAIATH_Q4M_GDN1_V2 bit 0; numeric contract §3.2: tolerance vs the AR kernel, bitwise
// m-invariant and run-to-run). The old K2 (k2m_body) gives every thread ONE output row and the whole normalized y
// (M x 16 KiB) in SLM, so every thread re-reads all of y: 2048 x M x 16 KiB = 168 MB of SLM reads at m = 5 (unitrace
// SLM_BYTE_READ) -> SLM-bandwidth bound, ~1.4 us per row. K2V3 puts the output rows on the SIMD lanes:
//   work-group = 32 threads x 32 output rows (64 WGs, 2048 threads = one wave at 128 GRF); thread j owns v-head j's
//   128 columns [128 j, 128 j + 128) and reads y[t][those columns] once (o * rsq, the k2m_body prologue arithmetic);
//   its weights are four TRANSPOSED 2D block loads (32 rows x 8 dwords = one Q8_0 group of 32 columns each, 4 KiB
//   per thread in flight), so dword c of row n sits in lane n and one convert + M fma per column run 32 output rows
//   at a time with y as a scalar operand: per group g: ag[t] = sum_k q[n][k] * y[t][k] (fma chain, k ascending),
//   acc[t] = fma(ag[t], scale[n][g], acc[t]) (g ascending); the 32 head partials of (t, n) meet in SLM and are summed
//   with one fixed tree (detail::sum over j = 0..31).
// Every operation on row t is the same whatever M is and reads nothing of another row, so row t's output is bitwise
// independent of m and of the other rows' contents; fixed order, no atomics: run-to-run deterministic. The sum order
// differs from the AR ssm_out (128-lane accumulators), so rows agree with the AR kernel to rounding, not bitwise.
#ifndef Q4M_K3_TR
#define Q4M_K3_TR true
#endif
constexpr bool K3_TR = Q4M_K3_TR;
constexpr int K3_RB = 32;             // output rows per WG (lanes)
constexpr int K3_NT = KDIM / SK;      // 32 threads per WG (thread j = v-head j)
constexpr int K3_NG = SK / 32;        // 4 Q8_0 groups per thread
static_assert(K3_NT == 32 && K3_NG == 4, "K2V3 shape");

template <int M>
SYCL_ESIMD_FUNCTION static inline void k2v3_body(sycl::nd_item<1> it, const float* o, const float* part,
                                                const void* scales, const void* values, float* out) {
  constexpr int PRE = M <= 5 ? 4 : 2;   // weight groups in flight (GRF: 16 per group)
  slm_init<M * K3_NT * K3_RB * 4>();
  const int j = (int)it.get_local_id(0);
  const int n0 = (int)it.get_group(0) * K3_RB;
  const int col0 = j * SK;
  const uint32_t* wv = (const uint32_t*)values;
  simd<uint32_t, 8 * K3_RB> w[PRE];
#pragma unroll
  for (int p = 0; p < PRE; p++)
    w[p] = load_2d<uint32_t, 8, K3_RB, 1, K3_TR, false>(wv, KDIM - 1, HIDDEN - 1, KDIM - 1, col0 / 4 + p * 8, n0);
  // scales: rows n0..n0+31, dwords 2j (groups 4j, 4j+1) and 2j+1 (groups 4j+2, 4j+3)
  constexpr uint32_t SW = (KDIM / 32) * 2 - 1;
  simd<uint32_t, K3_RB> sc[2];
  sc[0] = load_2d<uint32_t, 1, K3_RB, 1, false, false>((const uint32_t*)scales, SW, HIDDEN - 1, SW, 2 * j, n0);
  sc[1] = load_2d<uint32_t, 1, K3_RB, 1, false, false>((const uint32_t*)scales, SW, HIDDEN - 1, SW, 2 * j + 1, n0);
  float rsq[M];
#pragma unroll
  for (int t = 0; t < M; t++) {
    simd<float, NP> pp = block_load<float, NP>(part + (size_t)t * (NV * NP) + j * NP);
    const float sq = detail::sum<float, float, NP>(pp);
    rsq[t] = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
  }
  const float* oc = o + col0;
  simd<float, 32> yb[2][M];
#pragma unroll
  for (int t = 0; t < M; t++) yb[0][t] = block_load<float, 32>(oc + (size_t)t * KDIM);
  simd<float, K3_RB> acc[M];
#pragma unroll
  for (int g = 0; g < K3_NG; g++) {
    simd<float, 32>(&y)[M] = yb[g & 1];
    if (g + 1 < K3_NG) {
#pragma unroll
      for (int t = 0; t < M; t++) yb[(g + 1) & 1][t] = block_load<float, 32>(oc + (size_t)t * KDIM + (g + 1) * 32);
    }
#pragma unroll
    for (int t = 0; t < M; t++) y[t] = y[t] * rsq[t];
    simd<uint32_t, 8 * K3_RB>& wg = w[g % PRE];
    simd<float, K3_RB> ag[M];
#pragma unroll
    for (int c = 0; c < 8; c++) {
      simd<uint32_t, K3_RB> wc = wg.template select<K3_RB, 1>(c * K3_RB);
      auto wb = wc.template bit_cast_view<int8_t>();
#pragma unroll
      for (int b = 0; b < 4; b++) {
        simd<float, K3_RB> wf = convert<float>(wb.template select<K3_RB, 4>(b).read());
        const int k = c * 4 + b;
#pragma unroll
        for (int t = 0; t < M; t++) {
          if (k == 0) ag[t] = wf * (float)y[t][0];
          else ag[t] = xmem::fma(wf, simd<float, K3_RB>((float)y[t][k]), ag[t].read());
        }
      }
    }
    if (g + PRE < K3_NG)
      wg = load_2d<uint32_t, 8, K3_RB, 1, K3_TR, false>(wv, KDIM - 1, HIDDEN - 1, KDIM - 1, col0 / 4 + (g + PRE) * 8, n0);
    auto scv = sc[g >> 1].template bit_cast_view<sycl::half>();
    simd<float, K3_RB> sg = convert<float>(scv.template select<K3_RB, 2>(g & 1).read());
#pragma unroll
    for (int t = 0; t < M; t++) {
      if (g == 0) acc[t] = ag[t] * sg;
      else acc[t] = xmem::fma(ag[t].read(), sg, acc[t].read());
    }
  }
  // partials [t][j][n] -> SLM; thread j sums row n0 + j over the 32 heads (fixed tree), all rows t
#pragma unroll
  for (int t = 0; t < M; t++) slm_block_store<float, K3_RB>(((t * K3_NT + j) * K3_RB) * 4, acc[t]);
  barrier();
  simd<uint32_t, K3_NT> off(0u, (uint32_t)(K3_RB * 4));
  off += (uint32_t)(j * 4);
#pragma unroll
  for (int t = 0; t < M; t++) {
    simd<float, K3_NT> pv = slm_gather<float, K3_NT>(off + (uint32_t)(t * K3_NT * K3_RB * 4));
    out[(size_t)t * HIDDEN + n0 + j] = detail::sum<float, float, K3_NT>(pv);
  }
}

template <int M>
static void submit_k2v3(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                        float* out) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((HIDDEN / K3_RB) * K3_NT), sycl::range<1>(K3_NT)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k2v3_body<M>(it, o, part, scales, values, out); });
  });
}

static void submit_k2v3_m(sycl::queue& q, int m, const float* o, const float* part, const void* scales,
                          const void* values, float* out) {
  switch (m) {
    case 2: submit_k2v3<2>(q, o, part, scales, values, out); break;
    case 3: submit_k2v3<3>(q, o, part, scales, values, out); break;
    case 4: submit_k2v3<4>(q, o, part, scales, values, out); break;
    case 5: submit_k2v3<5>(q, o, part, scales, values, out); break;
    case 6: submit_k2v3<6>(q, o, part, scales, values, out); break;
    case 7: submit_k2v3<7>(q, o, part, scales, values, out); break;
    default: submit_k2v3<8>(q, o, part, scales, values, out); break;
  }
}

// ---- V3 fused launch (df2-gdn-opt, LAIATH_Q4M_GDN1_V2 bit 2; lazy entry, m = 2..8): K1 and the ssm_out matvec in ONE
// launch of two work-group roles (8 threads each), so the 8.9 MB weight stream overlaps the K1 state load and the
// serial row chain instead of starting after them (two launches: DRAM idles during the row chain and K2's stream
// starts only after K1 has drained).
//   WGs [0, 128): the K1 role = k1_body with 4 state rows per thread (RR = 4; bitwise the K1 outputs of the two-launch
//     form); after its row loop every thread fences its o / part stores (release, gpu scope), the WG arrives on the K1
//     counter, and only then stores the final state (a release fence waits for the thread's own stores in flight).
//     A K1 WG never waits for another WG.
//   WGs [128, 256): the K2 role, WG w2 = output rows 16 w2 .. 16 w2 + 15 (SIMD lanes), thread j = columns
//     [512 j, 512 j + 512) (v-heads 4 j .. 4 j + 3). At start it prefetches its whole weight slice (16 rows x 512 B)
//     into L3, takes a launch ticket (K2 counter), then thread 0 polls the K1 counter (atomic load, bounded:
//     fail-stop -> NaN outputs, never a hang) up to this launch's 128 arrivals; o / part are read L1-uncached.
//     Per head: rsq (the k2m_body prologue arithmetic), per Q8_0 group g (ascending): ag[t] = sum_k q[n][k] y[t][k]
//     (fma chain, k ascending), acc[t] = fma(ag[t], scale[n][g], acc[t]); the 8 thread partials of (t, n) are summed
//     in SLM with one fixed tree.
// Deadlock freedom: only K2 WGs wait, and they wait only for K1 WGs, which have the lower ids (dispatched first) and
// never wait; the 2048 threads (128 GRF) also fit the B70 at once. Counters are monotonic (never reset), compared as a
// signed difference (wrap-safe: 2^32 is a multiple of 128). Row t's arithmetic does not depend on M or on the other
// rows: bitwise m-invariant; fixed order, no float atomics: run-to-run deterministic.
#ifndef Q4M_F_PF
#define Q4M_F_PF 1
#endif
#ifndef Q4M_F_PFD
#define Q4M_F_PFD 2
#endif
#ifndef Q4M_F_PFT
#define Q4M_F_PFT 8   // K2-role threads that prefetch (experiments)
#endif
#ifndef Q4M_F_BACKOFF
#define Q4M_F_BACKOFF 400
#endif
#ifndef Q4M_F_GATE
#define Q4M_F_GATE 1
#endif
#ifndef Q4M_F_PFE
#define Q4M_F_PFE 1
#endif
constexpr int F_T = ROWS_WG / 4;          // 8 threads per WG (both roles)
constexpr int FK1_WG = NV * S;            // 128 K1 WGs
constexpr int FK2_RB = 16;                // output rows per K2 WG (lanes)
constexpr int FK2_WG = HIDDEN / FK2_RB;   // 128 K2 WGs
constexpr int FK2_KS = KDIM / F_T;        // 512 columns per K2 thread
constexpr int FK2_NH = FK2_KS / SK;       // 4 v-heads per K2 thread
constexpr uint32_t F_POLL_MAX = 1u << 20;
constexpr int FS_FLAG = 0, FS_PART = 64;  // K2-role SLM: ok flag, partials [t][j][16]
static_assert(F_T == 8 && FK2_NH == 4, "fused shape");
template <int M>
constexpr int fs_bytes() { return std::max(2 * 256 * 4, FS_PART + M * F_T * FK2_RB * 4); }

#ifndef Q4M_F_TS
#define Q4M_F_TS 0   // bench-only: per-WG rdtsc stamps into the counter buffer (fused_ts())
#endif
struct FCnt { uint32_t* k1; uint32_t* k2; uint32_t* k1pre; uint64_t* ts; };
#if Q4M_F_TS
#define FTS(wg, i) if (tid == 0) { simd<uint64_t, 1> v_(rdtsc()); block_store<uint64_t, 1>(cn.ts + (wg) * 4 + (i), v_); }
#else
#define FTS(wg, i)
#endif

struct ArriveF {
  FCnt cn;
  int tid, wg;
  // K1 inputs loaded (state, replay rows, preloaded row inputs): the K2 role starts its weight prefetch flood after
  // every K1 WG got here, so the K1 loads are not queued behind 8.9 MB of prefetches (orders DRAM traffic only).
  SYCL_ESIMD_FUNCTION void pre() const {
    FTS(wg, 3)
    if (Q4M_F_GATE) {
      barrier();
      if (tid == 0)
        atomic_update<atomic_op::add, uint32_t, 1>(cn.k1pre, simd<uint32_t, 1>(0), simd<uint32_t, 1>(1), simd_mask<1>(1));
    }
  }
  SYCL_ESIMD_FUNCTION void operator()() const {
    FTS(wg, 1)
    fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
    barrier();
    if (tid == 0)
      atomic_update<atomic_op::add, uint32_t, 1>(cn.k1, simd<uint32_t, 1>(0), simd<uint32_t, 1>(1), simd_mask<1>(1));
    FTS(wg, 2)
  }
};

template <int N>
SYCL_ESIMD_FUNCTION static inline simd<float, N> ld_uc(const float* p) {
  return xmem::lsc_block_load<float, N, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                              xmem::cache_hint::cached>(p);
}

template <int M>
SYCL_ESIMD_FUNCTION static inline void k2f_body(const int w2, const int j, const float* o, const float* part,
                                               const void* scales, const void* values, float* out, const FCnt cn) {
  [[maybe_unused]] const int tid = j;
  FTS(FK1_WG + w2, 0)
  const int n0 = w2 * FK2_RB;
  const int col0 = j * FK2_KS;
  const uint32_t* wv = (const uint32_t*)values;
  constexpr uint32_t SW = (KDIM / 32) * 2 - 1;
  uint32_t target = 0, okp = 1;
  auto poll = [&](const uint32_t* c, uint32_t tg) SYCL_ESIMD_FUNCTION {
    for (uint32_t i = 0; i < F_POLL_MAX; i++) {
      simd<uint32_t, 1> v = atomic_update<atomic_op::load, uint32_t, 1>(const_cast<uint32_t*>(c), simd<uint32_t, 1>(0),
                                                                         simd_mask<1>(1));
      if ((int32_t)(v[0] - tg) >= 0) return 1u;
      // back-off between polls (an atomic load is an RMW at L3: 128 tight pollers on one line slowed the K1 role's
      // stores / fences)
      const uint64_t t0 = rdtsc();
      while (rdtsc() - t0 < (uint64_t)Q4M_F_BACKOFF) {
      }
    }
    return 0u;
  };
  if (j == 0) {
    simd<uint32_t, 1> tk =
        atomic_update<atomic_op::add, uint32_t, 1>(cn.k2, simd<uint32_t, 1>(0), simd<uint32_t, 1>(1), simd_mask<1>(1));
    target = (tk[0] / (uint32_t)FK2_WG + 1u) * (uint32_t)FK1_WG;
    if (Q4M_F_GATE && Q4M_F_PF) okp = poll(cn.k1pre, target);
  }
  if (Q4M_F_GATE && Q4M_F_PF) barrier();
  if (Q4M_F_PF && j < Q4M_F_PFT) {
    // Throttled L3 prefetch: at most ~Q4M_F_PFD + 1 chunks of 512 B in flight per thread (an unthrottled flood of
    // 16 x 512 B per thread filled the per-core load queues and stalled the K1 role's SLM / store messages: its row
    // chain went from ~6 to ~30 us). Iteration r touches one dword of chunk r - D (its arrival = the throttle).
    const uint8_t* rb = (const uint8_t*)values + (size_t)n0 * KDIM + col0;
    xmem::lsc_prefetch_2d<uint32_t, 8, FK2_RB, 1, xmem::cache_hint::uncached, xmem::cache_hint::cached>(
        (const uint32_t*)scales, SW, HIDDEN - 1, SW, 8 * j, n0);
    uint32_t sink = 0;
#pragma nounroll
    for (int r = 0; r < FK2_RB + Q4M_F_PFD; r++) {
      if (r < FK2_RB)
        xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                           xmem::cache_hint::cached>(reinterpret_cast<const uint64_t*>(rb + (size_t)r * KDIM));
      if (r >= Q4M_F_PFD) {
        simd<uint32_t, 1> v = xmem::lsc_block_load<uint32_t, 1, xmem::lsc_data_size::default_size,
                                                    xmem::cache_hint::uncached, xmem::cache_hint::cached>(
            reinterpret_cast<const uint32_t*>(rb + (size_t)(r - Q4M_F_PFD) * KDIM));
        sink += v[0];
      }
    }
    if (sink == 0x9e3779b9u) slm_block_store<uint32_t, 4>(FS_FLAG + 16, simd<uint32_t, 4>(sink));  // keeps the touches
  }
  if (j == 0) {
    const uint32_t okk = okp & poll(cn.k1, target);
    slm_block_store<uint32_t, 4>(FS_FLAG, simd<uint32_t, 4>(okk));
  }
  barrier();
  const bool ok = slm_block_load<uint32_t, 4>(FS_FLAG)[0] != 0;
  FTS(FK1_WG + w2, 1)

  simd<float, FK2_RB> acc[M];
#pragma unroll
  for (int t = 0; t < M; t++) acc[t] = 0.0f;
#pragma nounroll
  for (int h = 0; h < FK2_NH; h++) {
    const int hd = j * FK2_NH + h;
    const int c0 = col0 + h * SK;
    float rsq[M];
#pragma unroll
    for (int t = 0; t < M; t++) {
      simd<float, NP> pp = ld_uc<NP>(part + (size_t)t * (NV * NP) + hd * NP);
      const float sq = detail::sum<float, float, NP>(pp);
      rsq[t] = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
    }
    simd<uint32_t, 8 * FK2_RB> wq[4];
#pragma unroll
    for (int g = 0; g < 4; g++)
      wq[g] = load_2d<uint32_t, 8, FK2_RB, 1, true, false>(wv, KDIM - 1, HIDDEN - 1, KDIM - 1, c0 / 4 + g * 8, n0);
    // scales of the head's 4 groups: dwords 2 (4 j + h), +1 -> [2 dw][16 rows]
    simd<uint32_t, 2 * FK2_RB> sch =
        load_2d<uint32_t, 2, FK2_RB, 1, true, false>((const uint32_t*)scales, SW, HIDDEN - 1, SW, 2 * hd, n0);
#pragma unroll
    for (int g = 0; g < 4; g++) {
      simd<float, 32> y[M];
#pragma unroll
      for (int t = 0; t < M; t++) y[t] = ld_uc<32>(o + (size_t)t * KDIM + c0 + g * 32) * rsq[t];
      simd<float, FK2_RB> ag[M];
#pragma unroll
      for (int c = 0; c < 8; c++) {
        simd<uint32_t, FK2_RB> wc = wq[g].template select<FK2_RB, 1>(c * FK2_RB);
        auto wb = wc.template bit_cast_view<int8_t>();
#pragma unroll
        for (int b = 0; b < 4; b++) {
          simd<float, FK2_RB> wf = convert<float>(wb.template select<FK2_RB, 4>(b).read());
          const int k = c * 4 + b;
#pragma unroll
          for (int t = 0; t < M; t++) {
            if (k == 0) ag[t] = wf * (float)y[t][0];
            else ag[t] = xmem::fma(wf, simd<float, FK2_RB>((float)y[t][k]), ag[t].read());
          }
        }
      }
      simd<uint32_t, FK2_RB> sd = sch.template select<FK2_RB, 1>((g >> 1) * FK2_RB);
      simd<float, FK2_RB> sg = convert<float>(sd.template bit_cast_view<sycl::half>().template select<FK2_RB, 2>(g & 1).read());
#pragma unroll
      for (int t = 0; t < M; t++) acc[t] = xmem::fma(ag[t].read(), sg, acc[t].read());
    }
  }
  FTS(FK1_WG + w2, 2)
#pragma unroll
  for (int t = 0; t < M; t++) slm_block_store<float, FK2_RB>(FS_PART + ((t * F_T + j) * FK2_RB) * 4, acc[t]);
  barrier();
  // thread j: output rows n0 + 2 j, n0 + 2 j + 1, summed over the 8 column slices (fixed tree)
  simd<uint32_t, F_T> off(0u, (uint32_t)(FK2_RB * 4));
  off += (uint32_t)(FS_PART + 2 * j * 4);
#pragma unroll
  for (int t = 0; t < M; t++) {
    simd<float, 2> r2;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      simd<float, F_T> pv = slm_gather<float, F_T>(off + (uint32_t)(t * F_T * FK2_RB * 4 + r * 4));
      r2[r] = detail::sum<float, float, F_T>(pv);
    }
    if (!ok) r2 = std::numeric_limits<float>::quiet_NaN();
    block_store<float, 2>(out + (size_t)t * HIDDEN + n0 + 2 * j, r2, properties{alignment<8>});
  }
  FTS(FK1_WG + w2, 3)
}

template <int M>
static void submit_fused(sycl::queue& q, const float* qkv, const float* alpha, const float* beta,
                         const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                         const float* state0, RowPtrs conv_out, float* o, float* part, const float* gate,
                         const float* ssm_norm, const void* scales, const void* values, float* out, Lazy lz, FCnt cn) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((FK1_WG + FK2_WG) * F_T), sycl::range<1>(F_T)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          slm_init<fs_bytes<M>()>();
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          if (wg < FK1_WG) {
            FTS(wg, 0)
            const CoVal co(conv_out);
            const RowPtrs so{};
            k1_body<true, CoVal, (bool)Q4M_F_PFE, 4, true, ArriveF>(wg / S, wg % S, tid, 0, false, M, qkv, alpha, beta,
                                                           conv_state0, conv_w, ssm_a, dt_bias, state0, so, o, part,
                                                           gate, ssm_norm, co, scales, values, lz, ArriveF{cn, tid, wg});
          } else {
            k2f_body<M>(wg - FK1_WG, tid, o, part, scales, values, out, cn);
          }
        });
  });
}

// Module-owned arrival counters of the fused launch (one per SYCL context; zeroed once, monotonic afterwards).
inline FCnt fused_cnt(sycl::queue& q) {
  static std::mutex mu;
  static sycl::context* ctx = nullptr;
  static uint32_t* base = nullptr;
  std::lock_guard<std::mutex> lk(mu);
  if (!ctx || *ctx != q.get_context()) {
    base = sycl::malloc_device<uint32_t>(48 + (Q4M_F_TS ? 2 * 4 * (FK1_WG + FK2_WG) : 0), q);
    if (!base) throw std::runtime_error("gdn core1 fused: counter alloc failed");
    q.memset(base, 0, 48 * sizeof(uint32_t)).wait();
    ctx = new sycl::context(q.get_context());
  }
  return FCnt{base, base + 16, base + 32, (uint64_t*)(base + 48)};
}

static void submit_fused_m(sycl::queue& q, int m, const float* qkv, const float* alpha, const float* beta,
                           const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                           const float* state0, RowPtrs conv_out, float* o, float* part, const float* gate,
                           const float* ssm_norm, const void* scales, const void* values, float* out, Lazy lz) {
  const FCnt cn = fused_cnt(q);
#define GC1_F(MM) submit_fused<MM>(q, qkv, alpha, beta, conv_state0, conv_w, ssm_a, dt_bias, state0, conv_out, o, part, \
                                   gate, ssm_norm, scales, values, out, lz, cn)
  switch (m) {
    case 2: GC1_F(2); break;
    case 3: GC1_F(3); break;
    case 4: GC1_F(4); break;
    case 5: GC1_F(5); break;
    case 6: GC1_F(6); break;
    case 7: GC1_F(7); break;
    default: GC1_F(8); break;
  }
#undef GC1_F
}

// ---- fused K1C + K2 (impl bits 16 | 512; lazy entry, m = 2..8): submit_fused with the K1 role running k1c_body
// (8 threads, RR = 4, coalesced stores, no ssm_out prefetch). Same counters / gate / poll / fail-stop as submit_fused;
// the K1C WG passes the gate (arrive.pre) once the phase C dot products consumed its state, and arrives after its o /
// part stores (release fence), then stores the final state. Its conv_out / log stores are issued in phases A / B,
// before the gate opens the weight stream.
template <int M>
static void submit_fused_c(sycl::queue& q, const float* qkv, const float* alpha, const float* beta,
                           const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                           float* state0, RowPtrs conv_out, float* o, float* part, const float* gate,
                           const float* ssm_norm, const void* scales, const void* values, float* out, Lazy lz, FCnt cn) {
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((FK1_WG + FK2_WG) * F_T), sycl::range<1>(F_T)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          slm_init<std::max<uint32_t>(KC_SLM_F, fs_bytes<M>())>();
          const int wg = (int)it.get_group(0);
          const int tid = (int)it.get_local_id(0);
          if (wg < FK1_WG) {
            FTS(wg, 0)
            const CoVal co(conv_out);
            k1c_body<true, 3, F_T, true>(wg / S, wg % S, tid, 0, M, qkv, alpha, beta, conv_state0, conv_w, ssm_a,
                                         dt_bias, state0, o, part, gate, ssm_norm, co, scales, values, lz,
                                         ArriveF{cn, tid, wg});
          } else {
            k2f_body<M>(wg - FK1_WG, tid, o, part, scales, values, out, cn);
          }
        });
  });
}

static void submit_fused_c_m(sycl::queue& q, int m, const float* qkv, const float* alpha, const float* beta,
                             const float* conv_state0, const float* conv_w, const float* ssm_a, const float* dt_bias,
                             float* state0, RowPtrs conv_out, float* o, float* part, const float* gate,
                             const float* ssm_norm, const void* scales, const void* values, float* out, Lazy lz) {
  const FCnt cn = fused_cnt(q);
#define GC1_FC(MM) submit_fused_c<MM>(q, qkv, alpha, beta, conv_state0, conv_w, ssm_a, dt_bias, state0, conv_out, o, \
                                      part, gate, ssm_norm, scales, values, out, lz, cn)
  switch (m) {
    case 2: GC1_FC(2); break;
    case 3: GC1_FC(3); break;
    case 4: GC1_FC(4); break;
    case 5: GC1_FC(5); break;
    case 6: GC1_FC(6); break;
    case 7: GC1_FC(7); break;
    default: GC1_FC(8); break;
  }
#undef GC1_FC
}

// LAIATH_Q4M_GDN1_V2 (read once): bit 0 = K2V2, bit 1 = full early ssm_out prefetch in K1. Default 0 (= the
// K-M12..K-M16 path, bit-identical to the AR chain; V2 measured slower so far). gc1_set_impl: test / bench hook (same process A/B).
inline std::atomic<int>& gc1_impl_ref() {
  static std::atomic<int> v{[] {
    const char* e = laiath_diag_getenv("LAIATH_Q4M_GDN1_V2");
    const char* c = laiath_diag_getenv("LAIATH_Q4M_GDN1_CHUNK");
    // LAIATH_Q4M_GDN1_CHUNK=1: the chunked K1 (k1c_body) with coalesced stores and no ssm_out prefetch (bits 240).
    return ((e && e[0]) ? std::atoi(e) & 15 : 0) | ((c && c[0] == '1') ? 240 : 0);
  }()};
  return v;
}
inline int gc1_impl() { return gc1_impl_ref().load(std::memory_order_relaxed); }
inline void gc1_set_impl(int v) { gc1_impl_ref().store(v & 1023, std::memory_order_relaxed); }
#define GC1_HAS_IMPL 1

// Test hook (tests only, never the engine): mode < 0 queries, 0 / 1 switches the lazy / _sess entries to the old K1 /
// the impl-240 chunked K1 (LAIATH_Q4M_GDN1_CHUNK form) for later calls of this process. Returns the previous state
// (1 = chunked). Callers must hold their GPU test lock: the switch is process-wide.
extern "C" LAIATH_API int laiath_qwen4moe_gdn_core1_chunk_dgpu(int mode) {
  const int prev = (gc1_impl() & 16) ? 1 : 0;
  if (mode >= 0) gc1_set_impl((gc1_impl() & ~1008) | (mode ? 240 : 0));
  return prev;
}

// ---- _sess (qwen4moe MTP batch, KB4): R rows of n_sess sessions in one K1 launch + one R-row K2 launch.
constexpr int SESS_MAX = 16;   // sessions per call
// rows per session: 12-11 S2 KR-K1c raised main's KB4 cap 5 -> 8 = MMAX, the K-M16 solo width (the DFlash2 verify
// width; the B70 route of laiath_qwen4moe_gdn_core1_rows_lazy_sess). K1 walks a session's rows in k1_body (K1C:
// k1c_body, KC_C = MMAX slots), the solo row body, which already takes m <= MMAX (row loop, conv_out through the
// table, log rows log_off + t < LOG_ROWS = 8); K2 / K2R are the R-row bodies over all rows (no per-session term, K2R
// rows m-invariant). So a session of 6..8 rows runs the solo arithmetic unchanged and stays bit-equal to the
// single-session entry.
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

// K1C over sessions (impl bit 16, i.e. LAIATH_Q4M_GDN1_CHUNK=1): work-group (sess, hh, s) runs the single-session
// K1C work-group (hh, s) of session sess on that session's rows with its lazy arguments, in the impl-240 form
// (k1c_body<CS = true, PFM = 3 (no ssm_out prefetch), TT = 16>), so every n_s >= 2 / n_s = 0 session equals the
// single-session lazy entry under impl 240 bitwise (same per-WG arithmetic, only the row / table offsets differ).
// n_s = 1 runs the same chunk body with one live row (row 0 is m-invariant: its bits equal row 0 of any m >= 2 call).
static void submit_k1c_sess(sycl::queue& q, int n_sess, SessTabs tb, const float* qkv, const float* alpha,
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
          slm_init<KC_SLM>();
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
          const CoTab co{tb.conv_out + r0};
          const size_t rr = (size_t)r0;
          k1c_body<true, 3, T, false>(w / S, w % S, tid, (size_t)w * T + tid, m, qkv + rr * QKV, alpha + rr * NV,
                                      beta + rr * NV, cs0, conv_w, ssm_a, dt_bias, tb.state_base[sess],
                                      o + rr * VD, part + rr * (NV * NP), gate + rr * VD, ssm_norm, co, pf_scales,
                                      pf_values, lz);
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
// of that row bitwise. K2R (K2R = true, LAIATH_Q4M_GDN1_K2RW=3|4): the k2r_body per-row sequence instead (32-lane
// accumulators, acc = fma(w * d [32 q .. 32 q + 32), y [...], acc) for q = 0..3 in order, one 32-lane sum), so every
// out row equals the single-session K2R of that row bitwise.
template <bool K2R = false>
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
    constexpr int AL = K2R ? 32 : 128;                 // accumulator lanes
    simd<float, AL> acc[K2S_TR];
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
          if constexpr (K2R) {
#pragma unroll
            for (int qq = 0; qq < 4; qq++)
              acc[u] = xmem::fma(wd.template select<32, 1>(qq * 32).read(), yv.template select<32, 1>(qq * 32).read(),
                                 acc[u].read());
          } else {
            acc[u] = xmem::fma(wd, yv, acc[u].read());
          }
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
      if (u < nt) out[(size_t)(t0 + u) * HIDDEN + row0] = detail::sum<float, float, AL>(acc[u]);
  }
}

static void submit_k2_sess(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                           float* out, int rows) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN), sycl::range<1>(K2_TW)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       k2_sess_body<false>(it, o, part, scales, values, out, rows);
                     });
  });
}

// K2R form of submit_k2_sess (LAIATH_Q4M_GDN1_K2RW=3|4): same grid / tiles, k2r_body per-row arithmetic.
static void submit_k2r_sess(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                            float* out, int rows) {
  LAIATH_COUNT_SUBMIT();
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(HIDDEN), sycl::range<1>(K2_TW)),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       k2_sess_body<true>(it, o, part, scales, values, out, rows);
                     });
  });
}

inline bool overlap(const void* a, size_t na, const void* b, size_t nb) {
  const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
  return pa < pb + nb && pb < pa + na;
}
struct Range { const void* p; size_t n; };

}  // namespace q4m_gc1_dgpu

extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core1_rows_dgpu(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* const* conv_in, float* const* conv_out,
    const float* const* state_in, float* const* state_out,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* o_scratch, float* part_scratch,
    int m, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_gc1_dgpu;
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
        const int impl = gc1_impl();
        if (impl & 2)
            submit_k1m<false, true>(q, m, qkv, alpha, beta, conv_in[0], conv_w, ssm_a, dt_bias, state_in[0], so,
                                    o_scratch, part_scratch, gate, ssm_norm, co, ssm_out_scales, ssm_out_values);
        else
            submit_k1m<false>(q, m, qkv, alpha, beta, conv_in[0], conv_w, ssm_a, dt_bias, state_in[0], so, o_scratch,
                       part_scratch, gate, ssm_norm, co, ssm_out_scales, ssm_out_values);
        if (impl & 1) {
            submit_k2v3_m(q, m, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out);
            return 0;
        }
        switch (m) {
            case 2: submit_k2m_sel<2>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 3: submit_k2m_sel<3>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 4: submit_k2m_sel<4>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 5: submit_k2m_sel<5>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            default: submit_k2g(q, m, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
        }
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

// K-M14 lazy commit form of laiath_qwen4moe_gdn_core1_rows_dgpu (2 launches, or 1 when m = 0). The state is read once
// from state_base; first the n_rep log rows [0, n_rep) of log_rd are replayed onto it (the deferred rows of earlier
// verifies: the same update code on the same bit-exact inputs), with write_base the result is stored back into
// state_base (each thread its own rows); then the m rows run as in laiath_qwen4moe_gdn_core1_rows_dgpu, but only the
// state after row m - 1 is stored (into state_final) and every row t writes its log row log_off + t of log_wr.
// conv_in / conv_out chain as in laiath_qwen4moe_gdn_core1_rows_dgpu. m = 0: replay + write_base only (materialize).
// The rows read [0, n_rep) and written [log_off, log_off + m) must not overlap when log_rd == log_wr.
extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core1_rows_lazy_dgpu(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* const* conv_in, float* const* conv_out,
    float* state_base, float* state_final, const float* log_rd, float* log_wr, int n_rep, int log_off, int write_base,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* o_scratch, float* part_scratch,
    int m, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_gc1_dgpu;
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
        // The m-row arguments as laiath_qwen4moe_gdn_core1_rows_dgpu checks them (state_final the only state written).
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
        const int impl = gc1_impl();
        if ((impl & 16) && (impl & 512) && m >= 2) {
            submit_fused_c_m(q, m, qkv, alpha, beta, conv_in[0], conv_w, ssm_a, dt_bias, state_base, co, o_scratch,
                             part_scratch, gate, ssm_norm, ssm_out_scales, ssm_out_values, out, lz);
            return 0;
        }
        if ((impl & 4) && !(impl & 16) && m >= 2) {
            submit_fused_m(q, m, qkv, alpha, beta, conv_in[0], conv_w, ssm_a, dt_bias, state_base, co, o_scratch,
                           part_scratch, gate, ssm_norm, ssm_out_scales, ssm_out_values, out, lz);
            return 0;
        }
        if (impl & 16)
            submit_k1c_sel(q, impl, m, qkv, alpha, beta, m > 0 ? conv_in[0] : nullptr, conv_w, ssm_a, dt_bias,
                           state_base, o_scratch, part_scratch, gate, ssm_norm, co, ssm_out_scales, ssm_out_values, lz);
        else if (impl & 8)
            submit_k1m<true, false, 4>(q, m, qkv, alpha, beta, m > 0 ? conv_in[0] : nullptr, conv_w, ssm_a, dt_bias,
                                       state_base, so, o_scratch, part_scratch, gate, ssm_norm, co, ssm_out_scales,
                                       ssm_out_values, lz);
        else if (impl & 2)
            submit_k1m<true, true>(q, m, qkv, alpha, beta, m > 0 ? conv_in[0] : nullptr, conv_w, ssm_a, dt_bias,
                                   state_base, so, o_scratch, part_scratch, gate, ssm_norm, co, ssm_out_scales,
                                   ssm_out_values, lz);
        else
            submit_k1m<true>(q, m, qkv, alpha, beta, m > 0 ? conv_in[0] : nullptr, conv_w, ssm_a, dt_bias, state_base,
                             so, o_scratch, part_scratch, gate, ssm_norm, co, ssm_out_scales, ssm_out_values, lz);
        if ((impl & 1) && m > 0) {
            submit_k2v3_m(q, m, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out);
            return 0;
        }
        switch (m) {
            case 0: break;
            case 2: submit_k2m_sel<2>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 3: submit_k2m_sel<3>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 4: submit_k2m_sel<4>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            case 5: submit_k2m_sel<5>(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
            default: submit_k2g(q, m, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out); break;
        }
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

// ---- qwen4moe MTP batch (KB4): laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu
// laiath_qwen4moe_gdn_core1_rows_lazy_dgpu over R rows of n_sess sessions in ONE K1 launch (work-groups (session, v-head,
// slice); each session replays its own n_rep pending log rows onto its own state_base, walks its own rows
// sess_row0[s] .. sess_row0[s + 1] in order, stores only the state after its last row into its state_final and writes
// its log rows log_off[s] + t of log_wr[s]) and ONE R-row ssm_out Q8_0 matvec launch (the weight rows read once
// per 4-row SLM tile, L3 hits after the first). Two submissions per call whatever n_sess / R (one when R = 0: pure replays), never a loop over
// sessions or rows around a submit. Every output row, log row and state written for session s is bitwise equal to
// laiath_qwen4moe_gdn_core1_rows_lazy_dgpu called on that session's rows alone (same row body, k1_body; K2 per row as
// k2m_body). A session may have 1 row (the single-session entry needs m >= 2) or 0 rows (pure replay: needs
// n_rep > 0 and write_base, as the single-session m = 0 call).
// Reuse rule (plan.md section 4): laiath_qwen4moe_gdn_core1_rows_lazy_dgpu was considered and rejected as the batched
// entry: its state / log / lazy-position arguments are scalars of ONE session (extending them to arrays would change
// every merged solo call site and put an indirection on the solo hot path); the row body is shared by template.
// Tables (conv_in / conv_out [R], state_base .. write_base [n_sess], sess_row0 [n_sess + 1]) are read by the host
// (validation) and by the kernel: USM host (pinned) or shared memory, unchanged until the launch has run.
// -4 without launching on a bad argument or an overlap (the single-session rule per session, extended across
// sessions: no written range overlaps any other written range or any read range, except a session's in-place
// state_base write over its own state_base read); -1/-2/-3 SYCL / std / foreign exception.
extern "C" LAIATH_API
int laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const float* const* conv_in, float* const* conv_out,
    float* const* state_base, float* const* state_final, const float* const* log_rd, float* const* log_wr,
    const int* n_rep, const int* log_off, const int* write_base, const int* sess_row0, int n_sess,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* o_scratch, float* part_scratch,
    int rows, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_gc1_dgpu;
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
        // The single-session rules of laiath_qwen4moe_gdn_core1_rows_lazy_dgpu (m = 1 allowed here).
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
        if (gc1_impl() & 16)
            submit_k1c_sess(q, n_sess, tb, qkv, alpha, beta, conv_w, ssm_a, dt_bias, o_scratch, part_scratch, gate,
                            ssm_norm, ssm_out_scales, ssm_out_values);
        else
            submit_k1_sess(q, n_sess, tb, qkv, alpha, beta, conv_w, ssm_a, dt_bias, o_scratch, part_scratch, gate,
                           ssm_norm, ssm_out_scales, ssm_out_values);
        if (rows > 0) {
            if (k2_rw_mode() >= 3) submit_k2r_sess(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out, rows);
            else submit_k2_sess(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out, rows);
        }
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
