// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// dspine_bridge.cpp -- DSpine code bridge, TG/TSV table build and serial-table
// refinement scoring (task 11-09-dspine-qwen38-27b-s2, kernel item KB).
//
// Design doc: .laiath/tasks/11-09-dspine-qwen38-27b-s2-quality/kernel/KB-design.md
// S3 batch path (kernel item KF, .laiath/tasks/11-09-dspine-qwen38-27b-s3-quality/
// kernel/KF-design.md): the bridge write and the refinement scorer take n
// co-batched sessions in one call (session-major rows, one shared stash
// layout); the S2 entries are their n = 1 sentinels. Codebook gather for the n
// per-session anchor codes.
// Oracle: laiath-engine-base/src/spec_decode/dspine_ref.rs (C-REF), which
// follows dspine_mlx bridge.py:89-219 / propose.py:102-216 rounding point by
// rounding point. Every "bf()" below is one of those rounding points.
//
// Reuse-before-new (plan.md Kernel routing): the two table-build GEMMs are the
// existing deterministic oneDNN BF16 matmuls (laiath_onednn_matmul_bf16_batched_bt_det,
// laiath_onednn_matmul_bf16_batched_det); the three bridge-write GEMMs moved to
// the row-invariant launch_rowinv_gemm_bt in S3 (KF: oneDNN results depend on
// M, so co-batched rows would not equal single-session rows); the f32->bf16 store is
// laiath_f32_to_bf16; only the fused elementwise / row-reduction kernels, the
// Q4_K-AOS / BF16 codebook row reader, the Q6_K-SOA scaled head-row reader and
// the 16x16 refinement scorer are new. All launches go to get_queue() (in
// order, shared with the oneDNN stream); no host sync anywhere.
//
// Device layouts (D23):
//   read_w [C,H] bf16, write_w [H,R] bf16, packed_w [3R,C] bf16 (gate |
//   pred_gate | prev rows), gate_b [R] f32, codebook Q4_K AOS (144 B blocks,
//   row-major by id) or BF16 [V,C]; target head = Q6_K SOA planes (ql 128 B,
//   qh 64 B, scales 16 i8, d fp16 per 256-value super-block, row-major).
// ============================================================================

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <cfloat>
#include <cmath>
#include "ffi.h"

extern sycl::queue& get_queue();

extern "C" int laiath_onednn_matmul_bf16_batched_det(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N);
extern "C" int laiath_onednn_matmul_bf16_batched_bt_det(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N);
extern "C" int laiath_f32_to_bf16(const float* src, unsigned short* dst, int n);

namespace dspine {

constexpr int QK_K = 256;
constexpr int Q4K_BLOCK = 144;
constexpr int WG = 256;          // lanes per row work-group
constexpr int MAX_T = 64;
constexpr int MAX_R = 512;
constexpr int REFINE_K = 16;

// RNE f32 -> bf16 (same bias trick as laiath_f32_to_bf16, element_wise.cpp).
inline uint16_t bf_bits(float x) {
    uint32_t b = sycl::bit_cast<uint32_t>(x);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}
inline float bf_val(uint16_t u) { return sycl::bit_cast<float>((uint32_t)u << 16); }
inline float bf(float x) { return bf_val(bf_bits(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// One Q6_K value (SOA planes) of row `row`, column `col`; `bpr` = H / 256.
// value = q * (d * sc): d*sc and q*(d*sc) are exact in f32 except the final
// product, which rounds once -- the same value as the f64 host dequant cast to
// f32 (laiath-model reference::dequant::dequantize_q6_k).
inline float q6k_val(const uint8_t* ql, const uint8_t* qh, const int8_t* sc,
                     const uint16_t* d, size_t row, int col, int bpr) {
    const size_t blk = row * (size_t)bpr + (size_t)(col / QK_K);
    const int w = col % QK_K;
    const int it = w / 128;
    const int w2 = w % 128;
    const int grp = w2 / 32;          // 0..3
    const int l = w2 % 32;
    const uint8_t qlb = ql[blk * 128 + it * 64 + l + (grp & 1) * 32];
    const uint8_t qhb = qh[blk * 64 + it * 32 + l];
    const int lo = (grp < 2) ? (qlb & 0x0F) : (qlb >> 4);
    const int q = (lo | (((qhb >> (grp * 2)) & 3) << 4)) - 32;
    const float s = (float)sc[blk * 16 + it * 8 + grp * 2 + l / 16];
    const float dd = (float)sycl::bit_cast<sycl::half>(d[blk]);
    return (float)q * (dd * s);
}

// One Q4_K value (AOS blocks) of row `row`, column `col`; `bpr` = C / 256.
// value = (d*sc)*q - dmin*mn: both products exact in f32, one rounding.
inline float q4k_val(const uint8_t* base, size_t row, int col, int bpr) {
    const uint8_t* blk = base + (row * (size_t)bpr + (size_t)(col / QK_K)) * Q4K_BLOCK;
    const int w = col % QK_K;
    const int c = w / 64;
    const int within = w % 64;
    const int l = within % 32;
    const int hi = within / 32;
    const int j = 2 * c + hi;         // sub-block 0..7
    const uint8_t* s = blk + 4;
    int scv, mnv;
    if (j < 4) {
        scv = s[j] & 0x3F;
        mnv = s[j + 4] & 0x3F;
    } else {
        scv = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
        mnv = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
    const uint8_t qb = blk[16 + c * 32 + l];
    const int q = hi ? (qb >> 4) : (qb & 0x0F);
    const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const uint16_t m_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
    const float d = (float)sycl::bit_cast<sycl::half>(d_bits);
    const float dmin = (float)sycl::bit_cast<sycl::half>(m_bits);
    return (d * (float)scv) * (float)q - dmin * (float)mnv;
}

inline size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

// ---------------------------------------------------------------------------
// Row-invariant bridge GEMM (S3 KF): c[m, j] = sum_k a[m, k] * w[j, k],
// a bf16 [M, K], w bf16 [N, K] row-major, c f32 [M, N]; K % 128 == 0.
//
// Why not oneDNN: the S2 bridge used laiath_onednn_matmul_bf16_batched_bt_det
// at M = T. Over n co-batched sessions the same GEMM at M = n*T was measured on
// ptl-win to give session rows that differ from the M = T result (packed / out
// / normed diffs at n = 2, 4), and a batch = n broadcast-weight matmul gave the
// identical diffs (oneDNN folds the broadcast batch back into M). C-KF needs
// batched rows equal to the single-session entry, so the reduction order must
// not depend on M.
//
// Order (depends on K only): one sub-group of 16 lanes owns a tile of GM rows
// x GN columns; lane l accumulates k = kb + 8l .. kb + 8l + 7 for kb = 0, 128,
// .. sequentially in f32, then a fixed xor butterfly (8, 4, 2, 1) sums the 16
// lanes. Rows are tiled by GM = 16 = T, so block row i of every session sits
// in tile slot i in a batched call and in a solo call alike. Rows >= M and
// columns >= N are guarded (never read, never written).
// ---------------------------------------------------------------------------
constexpr int GSG = 16;           // lanes per sub-group (= work-group)
constexpr int GKV = 8;            // bf16 per lane per k step (16 B load)
constexpr int GKSTEP = GSG * GKV; // 128
constexpr int GM = 16;            // rows per tile
constexpr int GN = 2;             // columns per tile

inline void launch_rowinv_gemm_bt(sycl::queue& q, const uint16_t* a, const uint16_t* w, float* c,
                                  int M, int K, int N) {
    const size_t n_ct = (size_t)((N + GN - 1) / GN);
    const size_t n_rt = (size_t)((M + GM - 1) / GM);
    q.parallel_for(sycl::nd_range<1>(n_ct * n_rt * GSG, GSG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(GSG)]] {
        const size_t g = it.get_group(0);
        const int ct = (int)(g % n_ct);
        const int rt = (int)(g / n_ct);
        const int lane = (int)it.get_local_id(0);
        auto sg = it.get_sub_group();
        const int m0 = rt * GM;
        const int j0 = ct * GN;
        float acc[GM][GN];
        #pragma unroll
        for (int mm = 0; mm < GM; ++mm)
            #pragma unroll
            for (int jj = 0; jj < GN; ++jj) acc[mm][jj] = 0.0f;
        for (int kb = 0; kb < K; kb += GKSTEP) {
            const int k0 = kb + lane * GKV;
            float wv[GN][GKV];
            #pragma unroll
            for (int jj = 0; jj < GN; ++jj) {
                const int j = j0 + jj;
                if (j < N) {
                    const sycl::vec<uint16_t, GKV> v =
                        *reinterpret_cast<const sycl::vec<uint16_t, GKV>*>(w + (size_t)j * K + k0);
                    #pragma unroll
                    for (int e = 0; e < GKV; ++e) wv[jj][e] = bf_val(v[e]);
                } else {
                    #pragma unroll
                    for (int e = 0; e < GKV; ++e) wv[jj][e] = 0.0f;
                }
            }
            #pragma unroll
            for (int mm = 0; mm < GM; ++mm) {
                const int m = m0 + mm;
                if (m >= M) continue;
                const sycl::vec<uint16_t, GKV> v =
                    *reinterpret_cast<const sycl::vec<uint16_t, GKV>*>(a + (size_t)m * K + k0);
                #pragma unroll
                for (int e = 0; e < GKV; ++e) {
                    const float av = bf_val(v[e]);
                    #pragma unroll
                    for (int jj = 0; jj < GN; ++jj) acc[mm][jj] += av * wv[jj][e];
                }
            }
        }
        #pragma unroll
        for (int mm = 0; mm < GM; ++mm) {
            #pragma unroll
            for (int jj = 0; jj < GN; ++jj) {
                float v = acc[mm][jj];
                v += sycl::permute_group_by_xor(sg, v, 8);
                v += sycl::permute_group_by_xor(sg, v, 4);
                v += sycl::permute_group_by_xor(sg, v, 2);
                v += sycl::permute_group_by_xor(sg, v, 1);
                const int m = m0 + mm;
                const int j = j0 + jj;
                if (lane == ((mm * GN + jj) % GSG) && m < M && j < N) c[(size_t)m * N + j] = v;
            }
        }
    });
}

struct BridgeScratch {
    uint16_t* nz; float* proj; uint16_t* codes; uint16_t* msg; float* delta;
};
inline size_t bridge_scratch(int T, int H, int C, int R, uint8_t* base, BridgeScratch* out) {
    size_t off = 0;
    size_t o_nz = off;    off += align256((size_t)T * H * 2);
    size_t o_proj = off;  off += align256((size_t)T * C * 4);
    size_t o_codes = off; off += align256((size_t)T * C * 2);
    size_t o_msg = off;   off += align256((size_t)T * R * 2);
    size_t o_delta = off; off += align256((size_t)T * H * 4);
    if (base && out) {
        out->nz = (uint16_t*)(base + o_nz);
        out->proj = (float*)(base + o_proj);
        out->codes = (uint16_t*)(base + o_codes);
        out->msg = (uint16_t*)(base + o_msg);
        out->delta = (float*)(base + o_delta);
    }
    return off;
}

struct TablesScratch { uint16_t* a; float* c; };
inline size_t tables_scratch(int chunk, int H, int C, int R, uint8_t* base, TablesScratch* out) {
    const int kmax = H > C ? H : C;
    size_t o_a = 0;
    size_t o_c = align256((size_t)chunk * kmax * 2);
    size_t total = o_c + align256((size_t)chunk * 2 * R * 4);
    if (base && out) {
        out->a = (uint16_t*)(base + o_a);
        out->c = (float*)(base + o_c);
    }
    return total;
}

// out[i, col] = bf16(scale * codebook[row(i), col]); row(i) = row_start + i, or
// ids[i] when `ids` (device, [n_rows]) is given (S3 KF gather: one anchor per
// co-batched session). A gathered id outside [0, V) writes bf16 NaN (0x7FC0)
// instead of reading out of bounds, so a bad id surfaces in the draft output.
void launch_codebook_rows(sycl::queue& q, const uint8_t* cb, int dtype, int row_start,
                          const int* ids, int V, int n_rows, int C, float scale, uint16_t* out) {
    const size_t n = (size_t)n_rows * C;
    const size_t grid = (n + WG - 1) / WG * WG;
    const int bpr = C / QK_K;
    if (dtype == 12) {
        q.parallel_for(sycl::nd_range<1>(grid, WG), [=](sycl::nd_item<1> it) {
            const size_t g = it.get_global_id(0);
            if (g >= n) return;
            const int col = (int)(g % C);
            size_t row = (size_t)row_start + g / C;
            if (ids) {
                const int id = ids[g / C];
                if (id < 0 || id >= V) { out[g] = 0x7FC0u; return; }
                row = (size_t)id;
            }
            out[g] = bf_bits(scale * q4k_val(cb, row, col, bpr));
        });
    } else {
        const uint16_t* cbb = (const uint16_t*)cb;
        q.parallel_for(sycl::nd_range<1>(grid, WG), [=](sycl::nd_item<1> it) {
            const size_t g = it.get_global_id(0);
            if (g >= n) return;
            size_t src = (size_t)row_start * C + g;
            if (ids) {
                const int id = ids[g / C];
                if (id < 0 || id >= V) { out[g] = 0x7FC0u; return; }
                src = (size_t)id * C + g % C;
            }
            out[g] = bf_bits(scale * bf_val(cbb[src]));
        });
    }
}

// out[i, h] = bf16(q6k(row_start + i, h) * norm_w[h]).
void launch_head_scaled(sycl::queue& q, const uint8_t* ql, const uint8_t* qh, const int8_t* sc,
                        const uint16_t* d, int row_start, int n_rows, int H,
                        const float* norm_w, uint16_t* out) {
    const size_t n = (size_t)n_rows * H;
    const size_t grid = (n + WG - 1) / WG * WG;
    const int bpr = H / QK_K;
    q.parallel_for(sycl::nd_range<1>(grid, WG), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_id(0);
        if (g >= n) return;
        const size_t row = (size_t)row_start + g / H;
        const int col = (int)(g % H);
        out[g] = bf_bits(q6k_val(ql, qh, sc, d, row, col, bpr) * norm_w[col]);
    });
}

}  // namespace dspine

using namespace dspine;

#define DSPINE_TRY_BEGIN try {
#define DSPINE_TRY_END(name)                                                       \
    } catch (const sycl::exception& e) {                                           \
        std::fprintf(stderr, "[LAIATH] " name " sycl error: %s\n", e.what());      \
        return -2;                                                                 \
    } catch (const std::exception& e) {                                            \
        std::fprintf(stderr, "[LAIATH] " name " error: %s\n", e.what());           \
        return -2;                                                                 \
    } catch (...) {                                                                \
        std::fprintf(stderr, "[LAIATH] " name " unknown foreign exception\n");     \
        return -3;                                                                 \
    }

extern "C" LAIATH_API
int laiath_dspine_codebook_rows_bf16(const void* codebook, int dtype, int row_start,
                                     int n_rows, int C, float scale, uint16_t* out) {
    if (!codebook || !out || n_rows <= 0 || row_start < 0 || C <= 0 || (C % QK_K) != 0) return -1;
    if (dtype != 12 && dtype != 30) return -1;
    DSPINE_TRY_BEGIN
        launch_codebook_rows(get_queue(), (const uint8_t*)codebook, dtype, row_start, nullptr, 0,
                             n_rows, C, scale, out);
        return 0;
    DSPINE_TRY_END("dspine_codebook_rows_bf16")
}

// S3 KF: out[i, :] = bf16(scale * codebook[ids[i], :]), ids device [n]. Reuse-
// before-new: the same row reader as laiath_dspine_codebook_rows_bf16 (one
// launch for the n co-batched anchors instead of n contiguous-row calls).
extern "C" LAIATH_API
int laiath_dspine_codebook_gather_bf16(const void* codebook, int dtype, const int* ids, int n,
                                       int V, int C, float scale, uint16_t* out) {
    if (!codebook || !ids || !out || n <= 0 || V <= 0 || C <= 0 || (C % QK_K) != 0) return -1;
    if (dtype != 12 && dtype != 30) return -1;
    if ((size_t)n * (size_t)C > (size_t)INT32_MAX) return -1;
    DSPINE_TRY_BEGIN
        launch_codebook_rows(get_queue(), (const uint8_t*)codebook, dtype, 0, ids, V, n, C, scale, out);
        return 0;
    DSPINE_TRY_END("dspine_codebook_gather_bf16")
}

// Scratch for a bridge write over `T` total rows; the S3 batched entry passes
// T = n * T_session (the layout depends on the total row count only).
extern "C" LAIATH_API
size_t laiath_dspine_bridge_scratch_bytes(int T, int H, int C, int R) {
    if (T <= 0 || H <= 0 || C <= 0 || R <= 0) return 0;
    return bridge_scratch(T, H, C, R, nullptr, nullptr);
}

// Bridge write over n co-batched sessions of T rows each (session-major rows:
// row s*T + t is session s, block row t). Every per-row stage (B1, B3, B7) and
// the per-session message stage (B5: one work-group per session, rows of
// session s read only rows of session s) is unchanged per row; the three GEMMs
// run once over n*T rows. Row t == 0 of each session takes that session's
// anchor code (anchor_codes [n, C]). n = 1 is the S2 entry, op for op.
static int bridge_write_impl(
    const float* x, const uint16_t* read_w, const uint16_t* anchor_codes,
    const uint16_t* packed_w, const float* gate_b, const uint16_t* write_w,
    const float* next_norm_w, float next_eps, float bridge_eps,
    int n, int T, int H, int C, int R,
    float* raw_out, float* rms_out, float* packed_out, float* out_resid,
    uint16_t* normed_bf16, void* scratch) {
    if (!x || !read_w || !anchor_codes || !packed_w || !gate_b || !write_w || !next_norm_w ||
        !raw_out || !rms_out || !packed_out || !out_resid || !normed_bf16 || !scratch) return -1;
    if (n < 1 || T < 1 || T > MAX_T || H <= 0 || (H % QK_K) != 0 || C <= 0 || (C % QK_K) != 0 ||
        R <= 0 || (R % GKSTEP) != 0 || R > MAX_R) return -1;   // GEMM K = H, C, R: % 128
    // Total rows feed int row counts and offsets below: reject
    // only an int overflow, never a session count (N is not capped).
    {
        const size_t wide = (size_t)(H > 3 * R ? H : 3 * R);
        if ((size_t)n * (size_t)T * wide > (size_t)INT32_MAX) return -1;
    }
    if ((const void*)raw_out == (const void*)x) return -1;
    const int NT = n * T;
    DSPINE_TRY_BEGIN
        auto& q = get_queue();
        BridgeScratch s;
        bridge_scratch(NT, H, C, R, (uint8_t*)scratch, &s);
        const float sqrt_c = sycl::sqrt((float)C);
        const float fH = (float)H;   // ref divides the row sum by H (not a reciprocal multiply)
        const float fmin = FLT_MIN;

        // B1: raw = bf(x); rms = sqrt(max(sum raw^2 / H, FLT_MIN)); nz = bf(raw / (rms + eps)).
        {
            uint16_t* nz = s.nz;
            q.parallel_for(sycl::nd_range<1>((size_t)NT * WG, WG), [=](sycl::nd_item<1> it) {
                const int t = (int)it.get_group(0);
                const int lane = (int)it.get_local_id(0);
                const size_t ro = (size_t)t * H;
                float acc = 0.0f;
                for (int h = lane; h < H; h += WG) {
                    const float v = bf(x[ro + h]);
                    raw_out[ro + h] = v;
                    acc += v * v;
                }
                const float ss = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                const float ms = ss / fH;
                const float rms = sycl::sqrt(ms > fmin ? ms : fmin);
                if (lane == 0) rms_out[t] = rms;
                const float den = rms + bridge_eps;
                for (int h = lane; h < H; h += WG) {
                    nz[ro + h] = bf_bits(raw_out[ro + h] / den);
                }
            });
        }
        // B2: proj[NT,C] = nz[NT,H] @ read_w[C,H]^T (row-invariant GEMM over NT rows).
        launch_rowinv_gemm_bt(q, s.nz, read_w, s.proj, NT, H, C);
        // B3: codes of block row 0 = the session's anchor code; rows >= 1 =
        // bf(sqrt_c * p / (|p| + eps)), p = bf(proj).
        {
            const float* proj = s.proj;
            uint16_t* codes = s.codes;
            q.parallel_for(sycl::nd_range<1>((size_t)NT * WG, WG), [=](sycl::nd_item<1> it) {
                const int t = (int)it.get_group(0);       // global row
                const int lane = (int)it.get_local_id(0);
                const size_t ro = (size_t)t * C;
                if (t % T == 0) {
                    const uint16_t* ac = anchor_codes + (size_t)(t / T) * C;
                    for (int c = lane; c < C; c += WG) codes[ro + c] = ac[c];
                    return;
                }
                float acc = 0.0f;
                for (int c = lane; c < C; c += WG) {
                    const float p = bf(proj[ro + c]);
                    acc += p * p;
                }
                const float ss = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                const float den = sycl::sqrt(ss) + bridge_eps;
                for (int c = lane; c < C; c += WG) {
                    const float p = bf(proj[ro + c]);
                    codes[ro + c] = bf_bits(sqrt_c * p / den);
                }
            });
        }
        // B4: packed_out[NT,3R] = codes[NT,C] @ packed_w[3R,C]^T (row-invariant GEMM).
        launch_rowinv_gemm_bt(q, s.codes, packed_w, packed_out, NT, C, 3 * R);
        // B5: one work-group per session: round the session's packed rows in
        // place, barrier, then the gated message (row t reads rows t and t-1 of
        // the same session only; no cross-work-group dependency).
        {
            uint16_t* msg = s.msg;
            const int n_pk = T * 3 * R;
            const int n_msg = T * R;
            constexpr int MWG = 512;
            q.parallel_for(sycl::nd_range<1>((size_t)n * MWG, MWG), [=](sycl::nd_item<1> it) {
                const size_t sess = it.get_group(0);
                const int lane = (int)it.get_local_id(0);
                float* pk = packed_out + sess * (size_t)n_pk;
                uint16_t* ms = msg + sess * (size_t)n_msg;
                for (int i = lane; i < n_pk; i += MWG) pk[i] = bf(pk[i]);
                sycl::group_barrier(it.get_group());
                for (int i = lane; i < n_msg; i += MWG) {
                    const int t = i / R;
                    const int r = i % R;
                    if (t == 0) { ms[i] = 0; continue; }
                    const float qv = pk[(size_t)t * 3 * R + r];
                    const float sv = pk[(size_t)(t - 1) * 3 * R + R + r];
                    const float vv = pk[(size_t)(t - 1) * 3 * R + 2 * R + r];
                    ms[i] = bf_bits(sigm(qv + sv + gate_b[r]) * vv);
                }
            });
        }
        // B6: delta[NT,H] = msg[NT,R] @ write_w[H,R]^T (row-invariant GEMM).
        launch_rowinv_gemm_bt(q, s.msg, write_w, s.delta, NT, R, H);
        // B7: out = bf(raw + (rms * bf(delta)) * (block row != 0)); normed = bf(bf(out * inv) * w).
        {
            const float* delta = s.delta;
            q.parallel_for(sycl::nd_range<1>((size_t)NT * WG, WG), [=](sycl::nd_item<1> it) {
                const int t = (int)it.get_group(0);       // global row
                const int lane = (int)it.get_local_id(0);
                const size_t ro = (size_t)t * H;
                const float rms = rms_out[t];
                const float na = (t % T != 0) ? 1.0f : 0.0f;
                float acc = 0.0f;
                for (int h = lane; h < H; h += WG) {
                    const float dv = bf(delta[ro + h]);
                    const float o = bf(raw_out[ro + h] + (rms * dv) * na);
                    out_resid[ro + h] = o;
                    acc += o * o;
                }
                const float ss = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                const float inv = 1.0f / sycl::sqrt(ss / fH + next_eps);
                for (int h = lane; h < H; h += WG) {
                    const float y = bf(out_resid[ro + h] * inv);
                    normed_bf16[ro + h] = bf_bits(y * next_norm_w[h]);
                }
            });
        }
        return 0;
    DSPINE_TRY_END("dspine_bridge_write")
}

// S2 entry: one session (the n = 1 sentinel of bridge_write_impl).
extern "C" LAIATH_API
int laiath_dspine_bridge_write(
    const float* x, const uint16_t* read_w, const uint16_t* anchor_code,
    const uint16_t* packed_w, const float* gate_b, const uint16_t* write_w,
    const float* next_norm_w, float next_eps, float bridge_eps,
    int T, int H, int C, int R,
    float* raw_out, float* rms_out, float* packed_out, float* out_resid,
    uint16_t* normed_bf16, void* scratch) {
    return bridge_write_impl(x, read_w, anchor_code, packed_w, gate_b, write_w, next_norm_w,
                             next_eps, bridge_eps, 1, T, H, C, R, raw_out, rms_out, packed_out,
                             out_resid, normed_bf16, scratch);
}

// S3 KF entry: n co-batched sessions of T rows each, anchor_codes [n, C],
// every [rows, .] buffer [n*T, .] session-major, scratch >=
// laiath_dspine_bridge_scratch_bytes(n*T, H, C, R). Reuse-before-new: the S2
// write extended with n (sentinel n = 1 = laiath_dspine_bridge_write).
extern "C" LAIATH_API
int laiath_dspine_bridge_write_n(
    const float* x, const uint16_t* read_w, const uint16_t* anchor_codes,
    const uint16_t* packed_w, const float* gate_b, const uint16_t* write_w,
    const float* next_norm_w, float next_eps, float bridge_eps,
    int n, int T, int H, int C, int R,
    float* raw_out, float* rms_out, float* packed_out, float* out_resid,
    uint16_t* normed_bf16, void* scratch) {
    return bridge_write_impl(x, read_w, anchor_codes, packed_w, gate_b, write_w, next_norm_w,
                             next_eps, bridge_eps, n, T, H, C, R, raw_out, rms_out, packed_out,
                             out_resid, normed_bf16, scratch);
}

extern "C" LAIATH_API
size_t laiath_dspine_tables_scratch_bytes(int chunk, int H, int C, int R) {
    if (chunk <= 0 || H <= 0 || C <= 0 || R <= 0) return 0;
    return tables_scratch(chunk, H, C, R, nullptr, nullptr);
}

extern "C" LAIATH_API
int laiath_dspine_build_tables(
    const uint8_t* head_ql, const uint8_t* head_qh, const int8_t* head_sc, const uint16_t* head_d,
    const float* norm_w, const uint16_t* write_last, const uint16_t* pv_w,
    const void* codebook, int codebook_dtype,
    int V, int H, int C, int R, int chunk,
    uint16_t* tg_out, uint16_t* tsv_out, void* scratch) {
    if (!head_ql || !head_qh || !head_sc || !head_d || !norm_w || !write_last || !pv_w ||
        !codebook || !tg_out || !tsv_out || !scratch) return -1;
    if (V <= 0 || chunk <= 0 || H <= 0 || (H % QK_K) != 0 || C <= 0 || (C % QK_K) != 0 ||
        R <= 0 || (R % 16) != 0) return -1;
    if (codebook_dtype != 12 && codebook_dtype != 30) return -1;
    DSPINE_TRY_BEGIN
        auto& q = get_queue();
        TablesScratch s;
        tables_scratch(chunk, H, C, R, (uint8_t*)scratch, &s);
        const float sqrt_c = sycl::sqrt((float)C);
        for (int start = 0; start < V; start += chunk) {
            const int m = (V - start) < chunk ? (V - start) : chunk;
            // TG rows: bf(head * norm_w) @ write_last[H,R].
            launch_head_scaled(q, head_ql, head_qh, head_sc, head_d, start, m, H, norm_w, s.a);
            if (laiath_onednn_matmul_bf16_batched_det(s.a, write_last, s.c, 1, m, H, R) != 0) return -4;
            if (laiath_f32_to_bf16(s.c, tg_out + (size_t)start * R, m * R) != 0) return -4;
            // TSV rows: bf(sqrt_c * codebook) @ pv_w[2R,C]^T.
            launch_codebook_rows(q, (const uint8_t*)codebook, codebook_dtype, start, nullptr, 0, m, C, sqrt_c, s.a);
            if (laiath_onednn_matmul_bf16_batched_bt_det(s.a, pv_w, s.c, 1, m, C, 2 * R) != 0) return -4;
            if (laiath_f32_to_bf16(s.c, tsv_out + (size_t)start * 2 * R, m * 2 * R) != 0) return -4;
        }
        return 0;
    DSPINE_TRY_END("dspine_build_tables")
}

// Refinement scorer over n sessions (S3 KF; S2 = n_sess 1). One work-group
// (K*K = 256 lanes) per proposal row g in [0, n_sess*(T-1)): session s = g /
// (T-1), block proposal row i = g % (T-1), stash row s*T + i + 1 (one shared
// session-major stash layout), cand / idx row g, score rows g*K..g*K+K.
// Sender of row i = 0: anchors[s] (device) or, when anchors is null, `anchor`.
// Every work-group reads only its own session's rows: no cross-group dependency.
// KF-OOB-1 guard: a candidate / sender id outside [0, V) (a -1 or stale slot of
// a non-finite top-k row) is never used as a row index; its base and score are
// -inf (never picked over a finite score) and its sender message is 0. Ids are
// work-group-uniform, so every lane still reaches reduce_over_group and both
// group_barriers; the in-range path is op-for-op unchanged.
template <int K>
static void launch_refine(sycl::queue& q,
                          const float* raw, const float* rms, const float* packed, int n_sess, int T,
                          const int* cand, const int* anchors, int anchor, int V,
                          const uint8_t* ql, const uint8_t* qh, const int8_t* sc, const uint16_t* d,
                          const float* norm_w, const uint16_t* tg, const uint16_t* tsv,
                          const float* gate_b, int H, int R, int* idx_out, float* score_out) {
    static_assert(K == REFINE_K, "dspine refine: K must be 16 (head_topk); lanes = K*K = 256");
    constexpr int LANES = K * K;
    const int bpr = H / QK_K;
    const int np = T - 1;                               // proposal rows per session
    const size_t n_rows = (size_t)n_sess * (size_t)np;
    q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> m_slm(sycl::range<1>((size_t)K * MAX_R), hd);
        sycl::local_accessor<float, 1> sc_slm(sycl::range<1>(LANES), hd);
        hd.parallel_for(sycl::nd_range<1>(n_rows * LANES, LANES), [=](sycl::nd_item<1> it) {
            const size_t g = it.get_group(0);           // global proposal row
            const size_t sess = g / (size_t)np;         // session
            const int i = (int)(g % (size_t)np);        // block proposal row; stash row i + 1
            const int lane = (int)it.get_local_id(0);
            const size_t sr = sess * (size_t)T + (size_t)(i + 1);
            const float* xrow = raw + sr * H;
            const int* crow = cand + g * K;             // cand row g = this row's candidates
            // base[kp] = sum_h (raw * norm_w) * head[cand[g,kp]] (f32).
            float base[K];
            #pragma unroll
            for (int kp = 0; kp < K; ++kp) {
                const int cid = crow[kp];
                const bool ok = (cid >= 0 && cid < V);   // work-group-uniform
                const size_t hrow = (size_t)cid;
                float acc = 0.0f;
                if (ok) {
                    for (int h = lane; h < H; h += LANES) {
                        acc += (xrow[h] * norm_w[h]) * q6k_val(ql, qh, sc, d, hrow, h, bpr);
                    }
                }
                const float red = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
                base[kp] = ok ? red : -INFINITY;
            }
            // m[kk, r] = sigmoid(q + tsv[sid, r] + b) * tsv[sid, R + r].
            const float* qrow = packed + sr * 3 * R;
            for (int e = lane; e < K * R; e += LANES) {
                const int kk = e / R;
                const int r = e % R;
                const int sid = (i == 0) ? (anchors ? anchors[sess] : anchor)
                                         : crow[(int)kk - K];   // cand row g-1 (same session)
                if (sid < 0 || sid >= V) {
                    m_slm[kk * MAX_R + r] = 0.0f;
                } else {
                    const uint16_t* tr = tsv + (size_t)sid * 2 * R;
                    m_slm[kk * MAX_R + r] = sigm(qrow[r] + bf_val(tr[r]) + gate_b[r]) * bf_val(tr[R + r]);
                }
            }
            sycl::group_barrier(it.get_group());
            const int kk = lane / K;
            const int kp = lane % K;
            const int ckp = crow[kp];
            const bool ckp_ok = (ckp >= 0 && ckp < V);
            float s = 0.0f;
            if (ckp_ok) {
                const uint16_t* tgr = tg + (size_t)ckp * R;
                for (int r = 0; r < R; ++r) s += m_slm[kk * MAX_R + r] * bf_val(tgr[r]);
            }
            float bkp = 0.0f;
            #pragma unroll
            for (int j = 0; j < K; ++j) if (j == kp) bkp = base[j];
            const float score = ckp_ok ? (bkp + rms[sr] * s) : -INFINITY;
            sc_slm[lane] = score;
            if (score_out) score_out[g * LANES + lane] = score;
            sycl::group_barrier(it.get_group());
            if (lane < K) {
                float best = -INFINITY;
                int best_k = 0;
                for (int j = 0; j < K; ++j) {
                    const float v = sc_slm[lane * K + j];
                    if (v > best) { best = v; best_k = j; }
                }
                idx_out[g * K + lane] = best_k;
            }
        });
    });
}

extern "C" LAIATH_API
int laiath_dspine_refine_idx(
    const float* raw, const float* rms, const float* packed, int T,
    const int* cand, int anchor,
    const uint8_t* head_ql, const uint8_t* head_qh, const int8_t* head_sc, const uint16_t* head_d,
    const float* norm_w, const uint16_t* tg, const uint16_t* tsv, const float* gate_b,
    int H, int R, int V, int* idx_out, float* score_out) {
    if (!raw || !rms || !packed || !cand || !head_ql || !head_qh || !head_sc || !head_d ||
        !norm_w || !tg || !tsv || !gate_b || !idx_out) return -1;
    if (T < 2 || T > MAX_T || anchor < 0 || H <= 0 || (H % QK_K) != 0 ||
        R <= 0 || (R % 16) != 0 || R > MAX_R || V <= 0) return -1;
    DSPINE_TRY_BEGIN
        launch_refine<REFINE_K>(get_queue(), raw, rms, packed, 1, T, cand, nullptr, anchor, V,
                                head_ql, head_qh, head_sc, head_d, norm_w, tg, tsv, gate_b,
                                H, R, idx_out, score_out);
#ifdef DSPINE_NEGATIVE_CONTROL
        // Negative control (KB-design.md section 4): a non-16 K must not compile.
        launch_refine<8>(get_queue(), raw, rms, packed, 1, T, cand, nullptr, anchor, V,
                         head_ql, head_qh, head_sc, head_d, norm_w, tg, tsv, gate_b,
                         H, R, idx_out, score_out);
#endif
        return 0;
    DSPINE_TRY_END("dspine_refine_idx")
}

// S3 KF entry: refinement over n co-batched sessions in one launch. Stash
// (raw [n*T,H], rms [n*T], packed [n*T,3R]) is the session-major layout
// laiath_dspine_bridge_write_n writes; cand / idx_out [n*(T-1), 16], score_out
// [n*(T-1), 16, 16] or null; anchors device [n] (sender of each session's
// first proposal row). Reuse-before-new: the S2 scorer extended with n
// (sentinel n = 1 with a scalar anchor = laiath_dspine_refine_idx).
extern "C" LAIATH_API
int laiath_dspine_refine_idx_n(
    const float* raw, const float* rms, const float* packed, int n, int T,
    const int* cand, const int* anchors,
    const uint8_t* head_ql, const uint8_t* head_qh, const int8_t* head_sc, const uint16_t* head_d,
    const float* norm_w, const uint16_t* tg, const uint16_t* tsv, const float* gate_b,
    int H, int R, int V, int* idx_out, float* score_out) {
    if (!raw || !rms || !packed || !cand || !anchors || !head_ql || !head_qh || !head_sc ||
        !head_d || !norm_w || !tg || !tsv || !gate_b || !idx_out) return -1;
    if (n < 1 || T < 2 || T > MAX_T || H <= 0 || (H % QK_K) != 0 ||
        R <= 0 || (R % 16) != 0 || R > MAX_R || V <= 0) return -1;
    // Reject only an index overflow (score rows n*(T-1)*256), never a session count.
    if ((size_t)n * (size_t)(T - 1) * (size_t)(REFINE_K * REFINE_K) > (size_t)INT32_MAX) return -1;
    DSPINE_TRY_BEGIN
        launch_refine<REFINE_K>(get_queue(), raw, rms, packed, n, T, cand, anchors, 0, V,
                                head_ql, head_qh, head_sc, head_d, norm_w, tg, tsv, gate_b,
                                H, R, idx_out, score_out);
        return 0;
    DSPINE_TRY_END("dspine_refine_idx_n")
}
