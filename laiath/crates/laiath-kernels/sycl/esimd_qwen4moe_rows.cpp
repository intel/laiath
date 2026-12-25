// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe N-row (R = N x M) kernels for the batched qwen4moe host `forward_rows_qwen4moe`
// (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, work item KD-1, plan.md sec. 7.5 C-ROWS /
// C-CAP / C-TALLY, sec. 7.6). Qwen4Moe only; new symbols only.
//
// Row layout (C-ROWS): R = n_sess * m rows, session-major (rows s*m .. s*m+m-1 belong to session s), row
// t of session s sits at absolute position sess_pos[s] + t. Per-session pointers (GDN f32 state, GDN conv
// state, paged block table) and positions are HOST arrays of length n_sess (<= Q4M_ROWS_MAX_SESS), passed
// to the kernels BY VALUE (kernel arguments): no device table, no per-layer upload, and the C entry can
// validate every pointer and every page bound before launching. Equivalent to the row tables row_session[r]
// = r / m, row_pos[r] = sess_pos[r / m] + r % m of plan.md 7.5 under its session-major, equal-M rule.
// Row-range entries (FA write) take [r0, r0 + rows) of the R rows (C-CAP split: the
// host calls them once per range; row-local buffers start at row r0); rows <= Q4M_ROWS_FA_CAP.
//
// Entries:
//   laiath_q4m_gdn_core_rows      GDN conv1d+SiLU .. ssm_out of all R rows (2 launches). Rows of one
//                                  session run in order inside one work-group (state in registers), so
//                                  m > 1 equals m consecutive decode steps. KD-2: optional per-token
//                                  snapshot tables (slot t of session s = state / conv state after row
//                                  (s, t), t < m - 1); null tables run the KD-1 kernel unchanged.
//   laiath_q4m_kv_idx_write_rows  bf16 K / V rows and the raw index-key row of a row range (1 launch).
//                                  idx_pool == null && idx_k_raw == null: K / V only (KD-1b sentinel; the
//                                  raw key then comes from laiath_q4m_idx_attn_rows, as on decode).
// (PLE conv rows: laiath_q4m_ple_mix_rows_f32 in ple_mix.cpp, shares its gate/norm launch.)
//
// Existing entries considered (plan.md 7.6 reuse rule):
//   - laiath_qwen4moe_gdn_core_decode (esimd_qwen4moe_gdn_core_decode.cpp): one state / conv-state pair,
//     ping-pong conv state, m = 1. Not extended by a parameter: its tuned single-row grid and macro
//     variants serve the AR decode hot path; the row version keeps the same per-row math (bit-identical
//     at m = 1, the U1 oracle) with a session dimension, a row loop and an in-place conv-state update.
//   - laiath_kv_write_pos_bf16_paged_m_nsess (element_wise_int4.cpp): N-session K/V write, but per-session
//     DEVICE u64 tables and session granularity (no row range for the C-CAP split), and no index-key
//     write; the row entry writes K, V and the raw index key in one launch with the same bf16 rounding.
//
// Determinism: no float atomics; SLM histogram counts (integer atomics), fixed-order reductions and
// combines. Return codes: 0, -4 bad args (nothing launched), -1/-2/-3 SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <functional>
#include <utility>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_rows {
namespace esimd = sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd;

constexpr int MAX_SESS = 16;   // Q4M_ROWS_MAX_SESS
constexpr int MAX_M = 5;       // Q4M_ROWS_MAX_M (VERIFY_M_MAX)
constexpr int FA_CAP = 20;     // Q4M_ROWS_FA_CAP: rows per FA write / indexer / sparse-FA launch

// Per-session values captured by value into the kernels.
struct Tab { uint64_t p[MAX_SESS]; };
struct Pos { int32_t p[MAX_SESS]; };

// Branch-free select of entry s (no dynamic indexing of a kernel-argument array).
template <typename V>
inline V tab_at(const V (&a)[MAX_SESS], int s) {
    V v = a[0];
#pragma unroll
    for (int i = 1; i < MAX_SESS; ++i) v = (i == s) ? a[i] : v;
    return v;
}

inline bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    return pa < pb + nb && pb < pa + na;
}
struct Range { const void* p; size_t n; };

#define Q4M_ROWS_CATCH(tag)                                                         \
    catch (const sycl::exception& e) {                                              \
        std::fprintf(stderr, "[LAIATH] " tag " SYCL error: %s\n", e.what()); return -1; \
    } catch (const std::exception& e) {                                             \
        std::fprintf(stderr, "[LAIATH] " tag " error: %s\n", e.what()); return -2;  \
    } catch (...) {                                                                 \
        std::fprintf(stderr, "[LAIATH] " tag " unknown foreign exception\n"); return -3; \
    }

// =====================================================================================================
// GDN core rows (math of laiath_qwen4moe_gdn_core_decode at its default config: K1 R=2 T=16 COAL HOIST
// GHOIST Y_PRE; K2 TW=32 RW=2 PRE=2 SRING; per row the same operations in the same order; K2 here runs one output
// row per work-item over a group of up to RG rows sharing each weight chunk).
// =====================================================================================================
namespace gdn {
constexpr int NV = 32, NQK = 16, SK = 128, QKV = 8192, HIDDEN = 2048, VD = NV * SK, KDIM = VD;
constexpr int CS = QKV * 3;                    // conv state floats per session
constexpr float QSCALE = 0.08838834764831845f; // 1/sqrt(128)
constexpr int R = 2, T = 16, ROWS_WG = R * T, S = SK / ROWS_WG, CPT = 256 / T, NP = SK / R;
static_assert(S * ROWS_WG == SK && R == 2, "bad K1 shape");
constexpr int TW = 32;  // K2 output rows per work-group (one per work-item)

// KD-2 per-token snapshot slots, captured by value (SNAP instantiation only): slot t of session s at [s][t],
// t < m - 1 (slot t = the f32 state / conv state after row (s, t)).
constexpr int SNAP_SLOTS = MAX_M - 1;
struct SnapTab { uint64_t st[MAX_SESS][SNAP_SLOTS]; uint64_t cv[MAX_SESS][SNAP_SLOTS]; };

// Branch-free select of slot t of 4 values (t uniform).
inline uint64_t slot_at(const uint64_t (&a)[SNAP_SLOTS], int t) {
    uint64_t v = a[0];
#pragma unroll
    for (int i = 1; i < SNAP_SLOTS; ++i) v = (i == t) ? a[i] : v;
    return v;
}

// SNAP = false is the KD-1 kernel unchanged (no snapshot table captured, no extra store).
template <bool SNAP>
static void submit_k1(sycl::queue& q, const float* qkv, const float* alpha, const float* beta, const float* gate,
                      Tab conv_t, Tab state_t, const SnapTab& snap_t, const float* conv_w, const float* ssm_a,
                      const float* dt_bias, const float* ssm_norm, float* o, float* part, float* conv_scr, int n_sess,
                      int m) {
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)n_sess * NV * S * T), sycl::range<1>(T)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int wg = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                const int sess = wg / (NV * S);
                const int w = wg - sess * (NV * S);
                const int hh = w / S;
                const int s = w % S;
                const int qk = hh & (NQK - 1);
                const int row0 = s * ROWS_WG + tid * R;
                float* state = reinterpret_cast<float*>(tab_at(state_t.p, sess));
                const float* conv_state = reinterpret_cast<const float*>(tab_at(conv_t.p, sess));
                float* hstate = state + (size_t)hh * SK * SK;

                simd<float, R * SK> st;
#pragma unroll
                for (int r = 0; r < R; r++)
                    st.template select<SK, 1>(r * SK) = block_load<float, SK>(hstate + (size_t)(row0 + r) * SK);

                // v channels of the owned rows: conv window and weights.
                const int cv0 = 4096 + hh * SK + row0;
                simd<float, 3 * R> csv = block_load<float, 3 * R>(conv_state + (size_t)cv0 * 3, properties{alignment<8>});
                simd<float, 4 * R> cwv = block_load<float, 4 * R>(conv_w + (size_t)cv0 * 4, properties{alignment<16>});
                simd<float, R> vcs0 = csv.template select<R, 3>(0);
                simd<float, R> vcs1 = csv.template select<R, 3>(1);
                simd<float, R> vcs2 = csv.template select<R, 3>(2);
                simd<float, R> vw0 = cwv.template select<R, 4>(0);
                simd<float, R> vw1 = cwv.template select<R, 4>(1);
                simd<float, R> vw2 = cwv.template select<R, 4>(2);
                simd<float, R> vw3 = cwv.template select<R, 4>(3);
                simd<float, R> nwv = block_load<float, R>(ssm_norm + row0, properties{alignment<8>});
                const float dtb_ = dt_bias[hh], sa_ = ssm_a[hh];

                // q / k channels of this work-item (computed once per WG, shared through SLM).
                const int cc = tid * CPT;
                const int part_qk = cc / SK;
                const int c0 = part_qk * 2048 + qk * SK + (cc % SK);
                simd<float, CPT * 3> csb = block_load<float, CPT * 3>(conv_state + (size_t)c0 * 3, properties{alignment<16>});
                simd<float, CPT * 4> cwb = block_load<float, CPT * 4>(conv_w + (size_t)c0 * 4, properties{alignment<16>});
                simd<float, CPT> cs0 = csb.template select<CPT, 3>(0);
                simd<float, CPT> cs1 = csb.template select<CPT, 3>(1);
                simd<float, CPT> cs2 = csb.template select<CPT, 3>(2);
                simd<float, CPT> w0 = cwb.template select<CPT, 4>(0);
                simd<float, CPT> w1 = cwb.template select<CPT, 4>(1);
                simd<float, CPT> w2 = cwb.template select<CPT, 4>(2);
                simd<float, CPT> w3 = cwb.template select<CPT, 4>(3);
                slm_init<256 * 4>();
                // KD-2: this session's snapshot slot pointers (selected once per work-group).
                uint64_t sst[SNAP_SLOTS] = {}, scv[SNAP_SLOTS] = {};
                if constexpr (SNAP) {
#pragma unroll
                    for (int j = 0; j < SNAP_SLOTS; ++j) {
                        uint64_t a = snap_t.st[0][j], b = snap_t.cv[0][j];
#pragma unroll
                        for (int i = 1; i < MAX_SESS; ++i) {
                            a = (i == sess) ? snap_t.st[i][j] : a;
                            b = (i == sess) ? snap_t.cv[i][j] : b;
                        }
                        sst[j] = a;
                        scv[j] = b;
                    }
                }

#pragma unroll 1
                for (int t = 0; t < m; ++t) {
                    const size_t row = (size_t)sess * m + t;
                    const float* qkv_r = qkv + row * QKV;
                    simd<float, R> vx = block_load<float, R>(qkv_r + cv0, properties{alignment<8>});
                    simd<float, R> gtv = block_load<float, R>(gate + row * VD + hh * SK + row0, properties{alignment<8>});
                    const float al_ = alpha[row * NV + hh];
                    const float be_ = beta[row * NV + hh];

                    simd<float, CPT> x = block_load<float, CPT>(qkv_r + c0);
                    simd<float, CPT> a = w0 * cs0 + w1 * cs1;
                    a += w2 * cs2;
                    a += w3 * x;
                    simd<float, CPT> act = a / (1.0f + esimd::exp(-a));
                    slm_block_store<float, CPT>(cc * 4, act);
                    cs0 = cs1; cs1 = cs2; cs2 = x;

                    const float x_ = al_ + dtb_;
                    const float sp = (x_ > 20.0f) ? x_ : sycl::log(1.0f + sycl::exp(x_));
                    const float gl = sa_ * sp;
                    const float g_val = sycl::exp2(gl * 1.4426950408889634f);
                    const float b_val = 1.0f / (1.0f + sycl::exp(-be_));
                    barrier();
                    simd<float, SK> qv = slm_block_load<float, SK>(0);
                    simd<float, SK> kv_ = slm_block_load<float, SK>(SK * 4);
                    float q_sq = detail::sum<float, float, SK>(qv * qv);
                    float k_sq = detail::sum<float, float, SK>(kv_ * kv_);
                    qv = qv * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                    kv_ = kv_ * (1.0f / sycl::sqrt(k_sq + 1e-12f));
                    qv = qv * QSCALE;

                    simd<float, R> v_cur;
                    {
                        simd<float, R> av = vw0 * vcs0 + vw1 * vcs1;
                        av += vw2 * vcs2;
                        av += vw3 * vx;
#pragma unroll
                        for (int r = 0; r < R; r++) {
                            const float acc = av[r];
                            v_cur[r] = acc / (1.0f + sycl::exp(-acc));
                        }
                    }
                    vcs0 = vcs1; vcs1 = vcs2; vcs2 = vx;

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
                    simd<float, R> gs = 1.0f / (1.0f + esimd::exp(-gtv));
                    simd<float, R> yp = ov * nwv;
                    yp = yp * gs;
                    block_store<float, R>(o + row * VD + hh * SK + row0, yp, properties{alignment<8>});
                    part[row * (NV * NP) + hh * NP + s * T + tid] = detail::sum<float, float, R>(ov * ov);
                    if constexpr (SNAP) {
                        // Slot t = the state and conv state after row t (t < m - 1), the bytes the live buffers
                        // would hold after this row (same layout as state_out[t] / conv_out[t] of gdn_core1_rows).
                        if (t + 1 < m) {
                            float* ss = reinterpret_cast<float*>(slot_at(sst, t)) + (size_t)hh * SK * SK;
#pragma unroll
                            for (int r = 0; r < R; r++)
                                block_store<float, SK>(ss + (size_t)(row0 + r) * SK, st.template select<SK, 1>(r * SK).read());
                            float* sc = reinterpret_cast<float*>(slot_at(scv, t));
                            if (hh < NQK && s == 0) {
                                simd<float, CPT * 3> nb;
                                nb.template select<CPT, 3>(0) = cs0;
                                nb.template select<CPT, 3>(1) = cs1;
                                nb.template select<CPT, 3>(2) = cs2;
                                block_store<float, CPT * 3>(sc + (size_t)c0 * 3, nb, properties{alignment<16>});
                            }
                            simd<float, 3 * R> nv;
                            nv.template select<R, 3>(0) = vcs0;
                            nv.template select<R, 3>(1) = vcs1;
                            nv.template select<R, 3>(2) = vcs2;
                            block_store<float, 3 * R>(sc + (size_t)cv0 * 3, nv, properties{alignment<8>});
                        }
                    }
                    barrier();   // SLM q/k reuse by the next row
                }
#pragma unroll
                for (int r = 0; r < R; r++)
                    block_store<float, SK>(hstate + (size_t)(row0 + r) * SK, st.template select<SK, 1>(r * SK).read());
                // New conv windows -> session scratch (K2 copies it back in place: other WGs of this launch
                // still read the session's q/k conv state).
                float* cn = conv_scr + (size_t)sess * CS;
                if (hh < NQK && s == 0) {
                    simd<float, CPT * 3> nb;
                    nb.template select<CPT, 3>(0) = cs0;
                    nb.template select<CPT, 3>(1) = cs1;
                    nb.template select<CPT, 3>(2) = cs2;
                    block_store<float, CPT * 3>(cn + (size_t)c0 * 3, nb, properties{alignment<16>});
                }
                simd<float, 3 * R> nv;
                nv.template select<R, 3>(0) = vcs0;
                nv.template select<R, 3>(1) = vcs1;
                nv.template select<R, 3>(2) = vcs2;
                block_store<float, 3 * R>(cn + (size_t)cv0 * 3, nv, properties{alignment<8>});
            });
    });
}

SYCL_ESIMD_FUNCTION inline simd<int8_t, 512> ld_w(const int8_t* p) {
    return block_load<int8_t, 512>(p, properties{alignment<16>});
}
SYCL_ESIMD_FUNCTION inline simd<sycl::half, 16> ld_s(const sycl::half* p) {
    return block_load<sycl::half, 16>(p, properties{alignment<16>});
}

// K2 over a row group: WG = (weight chunk of TW output rows, group of up to RG rows). Each work-item owns ONE output
// row (the decode K2's RW = 2 rows per item split over two items: the per-output operations are the decode K2's) and
// accumulates it for every row of the group from one dequantized weight chunk: the weight is read once per group
// (not once per row) and dequantized once for the group's rows. Per output and row the sequence is the decode K2's:
// acc += (convert(w) * dexp) * yv over i = 0..NB-1, sub = 0..3 in order, then the 128-lane detail::sum.
// (Was: one WG per (chunk, row), the weight chunk re-read from the cache per row.)
constexpr int RG = 4;                               // rows per K2 work-group
constexpr int K2G_CHUNKS = HIDDEN / TW;             // 64 chunks of TW = 32 output rows
static_assert(KDIM * 4 * RG <= 64 * 1024, "K2 SLM");

SYCL_ESIMD_FUNCTION static inline void k2_group(int tid, int chunk, int r0, int nr, const float* o, const float* part,
                                               const void* scales, const void* values, float* out) {
    constexpr int COLS = KDIM / TW;
    constexpr int CW = COLS < 128 ? COLS : 128;
    constexpr int NC = COLS / CW;
    constexpr int NB = KDIM / 512;
    const int orow = chunk * TW + tid;               // this item's output row
    const int8_t* rv = (const int8_t*)values + (size_t)orow * KDIM;
    const sycl::half* rs = (const sycl::half*)scales + (size_t)orow * (KDIM / 32);
    // y of each row of the group -> SLM row slot j (the decode K2 prologue per row, same expressions)
#pragma unroll
    for (int j = 0; j < RG; ++j) {
        if (j < nr) {
            const float* oj = o + (size_t)(r0 + j) * VD;
            const float* pj = part + (size_t)(r0 + j) * (NV * NP);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const int col0 = tid * COLS + c * CW;
                const int hd = col0 / SK;
                simd<float, NP> pp = block_load<float, NP>(pj + hd * NP);
                const float sq = detail::sum<float, float, NP>(pp);
                const float rsq = 1.0f / sycl::sqrt(sq / 128.0f + 1e-6f);
                simd<float, CW> yp = block_load<float, CW>(oj + col0);
                yp = yp * rsq;
                slm_block_store<float, CW>((j * KDIM + col0) * 4, yp);
            }
        }
    }
    barrier();
    simd<float, 128> acc[RG];
#pragma unroll
    for (int j = 0; j < RG; j++) acc[j] = 0.0f;
#pragma nounroll
    for (int i = 0; i < NB; i++) {
        simd<int8_t, 512> w = ld_w(rv + (size_t)i * 512);
        simd<float, 16> d16 = convert<float>(ld_s(rs + (size_t)i * 16));
#pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            simd<float, 128> wd = convert<float>(w.template select<128, 1>(sub * 128).read());
            simd<float, 128> dexp;
#pragma unroll
            for (int b4 = 0; b4 < 4; b4++) {
                const float dv = d16[sub * 4 + b4];
                dexp.template select<32, 1>(b4 * 32) = dv;
            }
            wd = wd * dexp;
#pragma unroll
            for (int j = 0; j < RG; j++) {
                if (j < nr) {
                    simd<float, 128> yv = slm_block_load<float, 128>((j * KDIM + i * 512 + sub * 128) * 4);
                    acc[j] += wd * yv;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < RG; j++)
        if (j < nr) out[(size_t)(r0 + j) * HIDDEN + orow] = detail::sum<float, float, 128>(acc[j]);
}

// K2: WG = (row group g, chunk), chunk fastest. Work-items of group g also copy their 12-float slice (8 + 4) of the
// new conv window of every session s in [g * RG, g * RG + RG) back in place (K1 wrote it to the session scratch;
// other K1 WGs read the live conv state, so the copy waits for K2).
static void submit_k2(sycl::queue& q, const float* o, const float* part, const void* scales, const void* values,
                      float* out, const float* conv_scr, Tab conv_t, int n_rows, int n_sess) {
    constexpr int CPI = CS / HIDDEN;  // 12 floats per (session, item)
    static_assert(CPI * HIDDEN == CS && CPI == 12, "bad conv copy split");
    const int ng = (n_rows + RG - 1) / RG;
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)K2G_CHUNKS * ng * TW), sycl::range<1>(TW)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                slm_init<KDIM * 4 * RG>();
                const int wg = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                const int g = wg / K2G_CHUNKS;
                const int chunk = wg - g * K2G_CHUNKS;
                const int item = chunk * TW + tid;
#pragma unroll
                for (int j = 0; j < RG; ++j) {
                    const int s = g * RG + j;
                    if (s < n_sess) {
                        const float* src = conv_scr + (size_t)s * CS + (size_t)item * CPI;
                        float* dst = reinterpret_cast<float*>(tab_at(conv_t.p, s)) + (size_t)item * CPI;
                        block_store<float, 8>(dst, block_load<float, 8>(src, properties{alignment<16>}), properties{alignment<16>});
                        block_store<float, 4>(dst + 8, block_load<float, 4>(src + 8, properties{alignment<16>}), properties{alignment<16>});
                    }
                }
                const int r0 = g * RG;
                const int nr = n_rows - r0 < RG ? n_rows - r0 : RG;
                k2_group(tid, chunk, r0, nr, o, part, scales, values, out);
            });
    });
}
}  // namespace gdn

// =====================================================================================================
// FA rows: row map and helpers of laiath_q4m_kv_idx_write_rows.
// =====================================================================================================
namespace fa {
constexpr int IDX_D = 128, KPOOL = 4, IDX_ROW = 256;

// Row map: local row t of a range -> (session, absolute position, block table).
struct RowMap {
    uint64_t bt[MAX_SESS];
    int32_t pos[MAX_SESS];
    int m, r0;
    inline int sess(int t) const { return (r0 + t) / m; }
    inline int pos_of(int t) const { const int g = r0 + t; return tab_at(pos, g / m) + g % m; }
    inline const int32_t* bt_of(int t) const { return reinterpret_cast<const int32_t*>(tab_at(bt, (r0 + t) / m)); }
};

inline size_t pool_row(const int32_t* bt, int page_size, int pos) {
    const int page = pos / page_size;
    const int slot = pos - page * page_size;
    return (size_t)bt[page] * (size_t)page_size + (size_t)slot;
}
inline uint16_t bf16_rne(float v) {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    u = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Builds the row map of [r0, r0 + rows) and checks every row's page; returns false on bad args.
inline bool make_map(const uint64_t* sess_bt, const int32_t* sess_pos, int n_sess, int m, int r0, int rows,
                     int n_blocks, int page_size, RowMap& map, int& pos_max) {
    if (!sess_bt || !sess_pos || n_sess < 1 || n_sess > MAX_SESS || m < 1 || m > MAX_M) return false;
    if (r0 < 0 || rows < 1 || rows > FA_CAP || r0 + rows > n_sess * m) return false;
    if (n_blocks <= 0 || page_size <= 0 || (page_size % KPOOL) != 0) return false;
    for (int i = 0; i < MAX_SESS; ++i) { map.bt[i] = 0; map.pos[i] = 0; }
    for (int s = 0; s < n_sess; ++s) {
        if (!sess_bt[s] || (sess_bt[s] & 3) || sess_pos[s] < 0) return false;
        map.bt[s] = sess_bt[s];
        map.pos[s] = sess_pos[s];
    }
    map.m = m;
    map.r0 = r0;
    pos_max = -1;
    for (int t = 0; t < rows; ++t) {
        const int g = r0 + t;
        const long long p = (long long)sess_pos[g / m] + g % m;
        if (p > 0x7ffffff0LL || p / page_size >= n_blocks) return false;
        if (p > pos_max) pos_max = (int)p;
    }
    return true;
}
}  // namespace fa
}  // namespace q4m_rows

// =====================================================================================================
// Entry points
// =====================================================================================================
extern "C" LAIATH_API
int laiath_q4m_gdn_core_rows(
    const float* qkv, const float* alpha, const float* beta, const float* gate,
    const uint64_t* sess_conv, const uint64_t* sess_state,
    const uint64_t* snap_state, const uint64_t* snap_conv,
    const float* conv_w, const float* ssm_a, const float* dt_bias, const float* ssm_norm,
    const uint16_t* ssm_out_scales, const int8_t* ssm_out_values,
    float* out, float* conv_scratch, float* o_scratch, float* part_scratch,
    int n_sess, int m, int n_qk_heads, int n_v_heads, int s_k, int hidden)
{
    using namespace q4m_rows;
    using namespace q4m_rows::gdn;
    // KD-2: both snapshot tables null (no snapshot) or both set (m >= 2: n_sess * (m - 1) slot pointers each).
    if ((snap_state == nullptr) != (snap_conv == nullptr)) return -4;
    const bool snap = snap_state != nullptr;
    if (snap && (m < 2 || m > MAX_M)) return -4;
    if (!qkv || !alpha || !beta || !gate || !sess_conv || !sess_state || !conv_w || !ssm_a || !dt_bias || !ssm_norm
        || !ssm_out_scales || !ssm_out_values || !out || !conv_scratch || !o_scratch || !part_scratch) return -4;
    if (n_qk_heads != NQK || n_v_heads != NV || s_k != SK || hidden != HIDDEN) return -4;
    if (n_sess < 1 || n_sess > MAX_SESS || m < 1 || m > MAX_M) return -4;
    const int n_rows = n_sess * m;
    const uintptr_t a16 = (uintptr_t)qkv | (uintptr_t)gate | (uintptr_t)conv_w | (uintptr_t)ssm_norm
        | (uintptr_t)conv_scratch | (uintptr_t)o_scratch | (uintptr_t)part_scratch;
    const uintptr_t a64 = (uintptr_t)ssm_out_scales | (uintptr_t)ssm_out_values;
    const uintptr_t a4 = (uintptr_t)alpha | (uintptr_t)beta | (uintptr_t)ssm_a | (uintptr_t)dt_bias | (uintptr_t)out;
    if ((a16 & 15) || (a64 & 63) || (a4 & 3)) return -4;
    constexpr size_t F = sizeof(float);
    const size_t nr = (size_t)n_rows;
    Range rd[] = {
        {qkv, nr * QKV * F}, {alpha, nr * NV * F}, {beta, nr * NV * F}, {gate, nr * VD * F},
        {conv_w, (size_t)QKV * 4 * F}, {ssm_a, (size_t)NV * F}, {dt_bias, (size_t)NV * F}, {ssm_norm, (size_t)SK * F},
        {ssm_out_scales, (size_t)HIDDEN * (KDIM / 32) * 2}, {ssm_out_values, (size_t)HIDDEN * KDIM}};
    Range wr[4 + 2 * MAX_SESS + 2 * MAX_SESS * SNAP_SLOTS];
    int nw = 0;
    wr[nw++] = {out, nr * HIDDEN * F};
    wr[nw++] = {conv_scratch, (size_t)n_sess * CS * F};
    wr[nw++] = {o_scratch, nr * VD * F};
    wr[nw++] = {part_scratch, nr * NV * NP * F};
    Tab conv_t{}, state_t{};
    SnapTab snap_t{};
    for (int s = 0; s < n_sess; ++s) {
        if (!sess_conv[s] || !sess_state[s] || (sess_conv[s] & 15) || (sess_state[s] & 15)) return -4;
        conv_t.p[s] = sess_conv[s];
        state_t.p[s] = sess_state[s];
        wr[nw++] = {(const void*)(uintptr_t)sess_state[s], (size_t)NV * SK * SK * F};
        wr[nw++] = {(const void*)(uintptr_t)sess_conv[s], (size_t)CS * F};
        if (snap) {
            for (int t = 0; t + 1 < m; ++t) {
                const uint64_t a = snap_state[s * (m - 1) + t], b = snap_conv[s * (m - 1) + t];
                if (!a || !b || (a & 15) || (b & 15)) return -4;
                snap_t.st[s][t] = a;
                snap_t.cv[s][t] = b;
                wr[nw++] = {(const void*)(uintptr_t)a, (size_t)NV * SK * SK * F};
                wr[nw++] = {(const void*)(uintptr_t)b, (size_t)CS * F};
            }
        }
    }
    // Written ranges (every session's state and conv state, every snapshot slot) are pairwise disjoint and
    // disjoint from every read range: two sessions sharing a state, or a slot aliasing a live state, would race.
    // Sorted sweep (O(n log n): up to 164 written ranges per call with snapshots).
    std::sort(wr, wr + nw, [](const Range& a, const Range& b) { return (uintptr_t)a.p < (uintptr_t)b.p; });
    for (int i = 0; i < nw; i++) {
        if (i + 1 < nw && overlap(wr[i].p, wr[i].n, wr[i + 1].p, wr[i + 1].n)) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i].p, wr[i].n, r.p, r.n)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        if (snap)
            submit_k1<true>(q, qkv, alpha, beta, gate, conv_t, state_t, snap_t, conv_w, ssm_a, dt_bias, ssm_norm,
                            o_scratch, part_scratch, conv_scratch, n_sess, m);
        else
            submit_k1<false>(q, qkv, alpha, beta, gate, conv_t, state_t, snap_t, conv_w, ssm_a, dt_bias, ssm_norm,
                             o_scratch, part_scratch, conv_scratch, n_sess, m);
        submit_k2(q, o_scratch, part_scratch, ssm_out_scales, ssm_out_values, out, conv_scratch, conv_t, n_rows,
                  n_sess);
        return 0;
    } Q4M_ROWS_CATCH("q4m gdn_core_rows")
}

extern "C" LAIATH_API
int laiath_q4m_kv_idx_write_rows(
    uint16_t* k_pool, uint16_t* v_pool, uint16_t* idx_pool,
    const uint64_t* sess_bt, const int32_t* sess_pos, int n_sess, int m, int r0, int rows,
    int n_blocks, int page_size, int kv_stride, int kv_dim,
    const float* k_src, const float* v_src, const float* idx_k_raw)
{
    using namespace q4m_rows;
    using namespace q4m_rows::fa;
    if (!k_pool || !v_pool || !k_src || !v_src) return -4;
    // KD-1b sentinel: both index pointers null = K / V only; exactly one null stays -4.
    if ((idx_pool == nullptr) != (idx_k_raw == nullptr)) return -4;
    const bool wr_idx = idx_pool != nullptr;
    if (kv_dim < IDX_D || kv_stride < kv_dim) return -4;
    RowMap map;
    int pos_max;
    if (!make_map(sess_bt, sess_pos, n_sess, m, r0, rows, n_blocks, page_size, map, pos_max)) return -4;
    try {
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<2>((size_t)rows, (size_t)kv_dim), [=](sycl::id<2> id) {
                using sycl::ext::oneapi::bfloat16;
                const int t = (int)id[0];
                const int i = (int)id[1];
                const size_t r = pool_row(map.bt_of(t), page_size, map.pos_of(t));
                const size_t src = (size_t)t * kv_dim + i;
                k_pool[r * kv_stride + i] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(k_src[src]));
                v_pool[r * kv_stride + i] = sycl::bit_cast<uint16_t>(static_cast<bfloat16>(v_src[src]));
                if (wr_idx && i < IDX_D) idx_pool[r * IDX_ROW + i] = bf16_rne(idx_k_raw[(size_t)t * IDX_D + i]);
            });
        });
        return 0;
    } Q4M_ROWS_CATCH("q4m kv_idx_write_rows")
}
