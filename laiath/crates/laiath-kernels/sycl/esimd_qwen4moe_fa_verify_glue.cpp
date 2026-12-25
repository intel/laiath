// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP verify FA glue over m = 1..20 rows in ONE launch (S2 perf r3, GDN2 track, small-kernel fusion).
// Qwen4Moe only; new symbol only (esimd_qwen4moe_fa_decode_glue.cpp, the m = 1 AR decode glue, is not touched).
// Replaces, in forward/qwen4moe_attn.rs fa_indexer_verify_mrow, five back-to-back launches over the m rows:
//   S1 laiath_interleaved_split                        qg [m*n_heads x (256 q | 256 gate)] -> q, gate
//   S2 laiath_rms_norm_rope_neox_per_head_mrope (Q)    per-head RMSNorm * q_norm, NEOX M-RoPE 64 dims
//   S3 laiath_rms_norm_rope_neox_per_head_mrope (K)    same on k (in place), k_norm
//   S4 laiath_kv_write_pos_bf16_paged_m (K)            bf16 RNE of roped k -> k_pool rows(pos_start + t)
//   S5 laiath_kv_write_pos_bf16_paged_m (V)            bf16 RNE of v -> v_pool rows(pos_start + t)
// It is the AR glue's no-idx mode with a row index: work-item (t, role) runs the AR glue role on row t with the
// position triple of token t of the [3 * m] positions layout (positions[a * m + t]) and row(pos_start + t).
// Independent single-thread work-items, the role chosen by one uniform branch on the global id; no SLM, no
// barrier, no atomic; every output element has exactly one writer (deterministic).
// Roles per row t (NH heads, NKV kv heads; production 16 / 2 -> 36 work-items per row):
//   [0, NH)              q head h : q half of qg row (t, h) -> RMSNorm * q_norm -> NEOX M-RoPE -> q[t, h]
//   [NH, 2NH)            gate row h: copy of the gate half of qg row (t, h) -> gate[t, h]
//   [2NH, 2NH+NKV)       k head j : RMSNorm * k_norm -> NEOX M-RoPE -> f32 back to k[t, j] (in place)
//                                   and bf16 (RNE) into k_pool row(pos_start + t) [j*256, j*256+256)
//   [2NH+NKV, 2NH+2NKV)  v head j : bf16 (RNE) of v[t, j] into v_pool row(pos_start + t) [j*256, +256)
// Bit identity: the norm/rope arithmetic is the op sequence of laiath_rms_norm_rope_neox_per_head_mrope
// (element_wise.cpp) for token t of n_tokens = m, the kv conversion the SYCL bfloat16 conversion (RNE) as in
// laiath_kv_write_pos_bf16_paged_m. build.rs compiles every sycl TU with -fno-associative-math
// -fno-reciprocal-math -ffp-contract=off; the pragmas state the same FP model for this TU.
// KB5 (qwen4moe MTP batch): + laiath_qwen4moe_fa_verify_glue_sess (R rows of M sessions, end of file), sharing
// the role body glue_role with this entry.
// Null pools (KD-FA, cb_ar / cb_spec batched FA layer): k_pool == nullptr && v_pool == nullptr -> no K / V pool
// write, the caller writes them (laiath_q4m_kv_idx_write_rows K/V-only form, per-row session / position).
// block_table, n_blocks, page_size, pos_start are then not read and the -3 / -4 checks are skipped; the v role
// is not launched (2 * NH + NKV work-items per row) and the k role stops after the f32 store. q_out, gate and
// the roped f32 k are the same bytes as with pools (the arithmetic is not touched). One null pool alone is -2.
// Rows m = 1..20 (MMAX = Q4M_ROWS_FA_CAP: N 4 x M 5); the positions of row t are read from positions[a * m + t]
// in both modes, so in null-pool mode the rows may belong to different sessions at unrelated positions.
// Only head_dim 256, n_rot 64; returns 0, -1 head_dim/n_rot, -2 bad shape / m / null, -3 pos < 0, -4 page out
// of range, -5 SYCL exception.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#pragma clang fp reciprocal(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {
namespace fa_vglue {

using namespace sycl::ext::intel::esimd;

constexpr int HD = 256;    // head_dim
constexpr int NR = 64;     // n_rot
constexpr int HR = NR / 2;
constexpr int MMAX = 20;  // = Q4M_ROWS_FA_CAP (qwen4moe.rs); FA_VERIFY_GLUE_M_MAX mirrors it

// The laiath_rms_norm_rope_neox_per_head_mrope per-head body for token t of n_tokens.
ESIMD_INLINE simd<float, HD> norm_rope_row(const float* x_row, const float* weight, const int* positions,
                                           int n_tokens, int t, const int* mrope_section, float theta_base,
                                           float eps) {
    const float inv_hd = 1.0f / (float)HD;
    simd<float, HD> v;
#pragma unroll
    for (int c = 0; c < HD / 64; c++) {
        v.template select<64, 1>(c * 64) = block_load<float, 64>(x_row + c * 64);
    }
    float ss = detail::sum<float, float, HD>(v * v);
    float scale = 1.0f / sycl::sqrt(ss * inv_hd + eps);

    simd<float, HD> w;
#pragma unroll
    for (int c = 0; c < HD / 64; c++) {
        w.template select<64, 1>(c * 64) = block_load<float, 64>(weight + c * 64);
    }
    v = v * scale * w;

    const int sec0 = mrope_section[0];
    const int sec1 = mrope_section[1];
    const int sec2 = mrope_section[2];

    int count[3] = {0, 0, 0};
    simd<int, HR> axis_vec;
#pragma unroll
    for (int i = 0; i < HR; i++) {
        int axis = i % 3;
        int sec[3] = {sec0, sec1, sec2};
        if (count[axis] == sec[axis]) {
            for (int k = 1; k < 3; k++) {
                int a2 = (axis + k) % 3;
                if (count[a2] < sec[a2]) { axis = a2; break; }
            }
        }
        count[axis]++;
        axis_vec[i] = axis;
    }

    float pT = (float)positions[0 * n_tokens + t];
    float pH = (float)positions[1 * n_tokens + t];
    float pW = (float)positions[2 * n_tokens + t];

    simd<float, HR> pos_vec(pT);
    pos_vec.merge(simd<float, HR>(pH), axis_vec == 1);
    pos_vec.merge(simd<float, HR>(pW), axis_vec == 2);

    float log_theta = sycl::log(theta_base);
    simd<float, HR> i_idx(0.0f, 1.0f);
    simd<float, HR> log_freq = (-2.0f / (float)NR) * i_idx * log_theta;
    simd<float, HR> freq = pos_vec * exp(log_freq);
    simd<float, HR> cos_v = cos(freq);
    simd<float, HR> sin_v = sin(freq);

    simd<float, HR> lo = v.template select<HR, 1>(0);
    simd<float, HR> hi = v.template select<HR, 1>(HR);
    v.template select<HR, 1>(0)  = lo * cos_v - hi * sin_v;
    v.template select<HR, 1>(HR) = lo * sin_v + hi * cos_v;
    return v;
}

ESIMD_INLINE void store_f32_row(float* dst, simd<float, HD> v) {
#pragma unroll
    for (int c = 0; c < HD / 64; c++) block_store<float, 64>(dst + c * 64, v.template select<64, 1>(c * 64));
}

// f32 -> bf16 with the SYCL bfloat16 conversion (RNE), stored as 2 x 128 u16.
ESIMD_INLINE void store_bf16_row(uint16_t* dst, simd<float, HD> v) {
    using bf16 = sycl::ext::oneapi::bfloat16;
#pragma unroll
    for (int c = 0; c < HD / 128; c++) {
        simd<bf16, 128> b = convert<bf16>(simd<float, 128>(v.template select<128, 1>(c * 128)));
        block_store<uint16_t, 128>(dst + c * 128, b.template bit_cast_view<uint16_t>().read());
    }
}

// The pool location of one row: block table, its page count, the absolute position (shared by both entries).
struct KvLoc { const int32_t* bt; int nb; int abs_pos; bool ok; };

// Work-item (t, g) of one launch: role g of row t (n_tokens rows, positions [3 * n_tokens]). Shared row body of
// laiath_qwen4moe_fa_verify_glue (one session) and laiath_qwen4moe_fa_verify_glue_sess (row t of its own session);
// `loc(t)` gives the row's pool location (evaluated by the K / V roles only). A row with loc.ok false writes no pool
// row (the _sess device-side guard; always true for the solo entry, whose host checks cover every row).
// nowrite (solo entry, null pools): per row 2 NH + NKV roles, the K role stores the roped f32 k only and `loc` is
// never evaluated.
template <class Loc>
ESIMD_INLINE void glue_role(int t, int g, int n_tokens, int NH, int NKV, const float* qg, float* q_out, float* gate,
                            float* k, const float* v, const float* q_norm, const float* k_norm, const int* positions,
                            const int* mrope_section, uint16_t* k_pool, uint16_t* v_pool, int fa_rank, int page_size,
                            float theta_base, float eps, Loc loc, bool nowrite = false) {
    const int kv_stride = NKV * HD;
    if (g < NH) {
        simd<float, HD> r = norm_rope_row(qg + ((size_t)t * NH + g) * 2 * HD, q_norm, positions,
                                          n_tokens, t, mrope_section, theta_base, eps);
        store_f32_row(q_out + ((size_t)t * NH + g) * HD, r);
    } else if (g < 2 * NH) {
        const int hh = g - NH;
        const float* src = qg + ((size_t)t * NH + hh) * 2 * HD + HD;
        float* dst = gate + ((size_t)t * NH + hh) * HD;
        simd<float, HD> c;
#pragma unroll
        for (int i = 0; i < HD / 64; i++)
            c.template select<64, 1>(i * 64) = block_load<float, 64>(src + i * 64);
        store_f32_row(dst, c);
    } else if (nowrite) {
        // Null pools: per_row = 2NH + NKV, so g is a k head; roped f32 k only.
        const int j = g - 2 * NH;
        float* krow = k + ((size_t)t * NKV + j) * HD;
        simd<float, HD> r = norm_rope_row(krow, k_norm, positions, n_tokens, t, mrope_section, theta_base, eps);
        store_f32_row(krow, r);
    } else {
        const KvLoc l = loc(t);
        const int page = l.abs_pos / page_size;
        const int slot = l.abs_pos - page * page_size;
        const size_t row = l.ok ? ((size_t)fa_rank * (size_t)l.nb + (size_t)l.bt[page]) * (size_t)page_size
                                      + (size_t)slot
                                : 0;
        if (g < 2 * NH + NKV) {
            const int j = g - 2 * NH;
            float* krow = k + ((size_t)t * NKV + j) * HD;
            simd<float, HD> r = norm_rope_row(krow, k_norm, positions, n_tokens, t, mrope_section,
                                              theta_base, eps);
            store_f32_row(krow, r);
            if (l.ok) store_bf16_row(k_pool + row * (size_t)kv_stride + (size_t)j * HD, r);
        } else {
            const int j = g - 2 * NH - NKV;
            const float* vrow = v + ((size_t)t * NKV + j) * HD;
            simd<float, HD> c;
#pragma unroll
            for (int i = 0; i < HD / 64; i++)
                c.template select<64, 1>(i * 64) = block_load<float, 64>(vrow + i * 64);
            if (l.ok) store_bf16_row(v_pool + row * (size_t)kv_stride + (size_t)j * HD, c);
        }
    }
}

constexpr int RMAX_SESS = 80;   // rows per _sess call (laiath_kernels::qwen4moe::BATCH_ROWS_MAX)

}  // namespace fa_vglue
}  // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_fa_verify_glue(
    int m,                       // rows (tokens) 1..20
    const float* qg,             // [m, n_heads, 2*head_dim]   (q | gate interleaved per head)
    float* q_out,                // [m, n_heads, head_dim]
    float* gate,                 // [m, n_heads, head_dim]
    float* k,                    // [m, n_kv, head_dim] in place (roped)
    const float* v,              // [m, n_kv, head_dim]
    const float* q_norm,         // [head_dim]
    const float* k_norm,         // [head_dim]
    const int* positions,        // [3 * m] device
    const int* mrope_section,    // [3] device
    uint16_t* k_pool,            // bf16 [rows, n_kv*head_dim]; null with v_pool: no K / V write
    uint16_t* v_pool,            // bf16 [rows, n_kv*head_dim]; null with k_pool: no K / V write
    const int32_t* block_table,  // [n_blocks] device; not read when both pools are null
    int fa_rank, int n_blocks, int page_size, int pos_start,
    int n_heads, int n_kv, int head_dim, int n_rot, float theta_base, float eps)
{
    using namespace fa_vglue;
    if (head_dim != HD || n_rot != NR) return -1;
    const bool nowrite = !k_pool && !v_pool;
    if (m < 1 || m > MMAX || n_heads <= 0 || n_kv <= 0) return -2;
    if (!qg || !q_out || !gate || !k || !v || !q_norm || !k_norm || !positions || !mrope_section) return -2;
    if (!nowrite) {
        if (page_size <= 0 || n_blocks <= 0 || !k_pool || !v_pool || !block_table) return -2;
        if (pos_start < 0) return -3;
        if ((pos_start + m - 1) / page_size >= n_blocks) return -4;
    }
    const int NH = n_heads, NKV = n_kv;
    const int per_row = 2 * NH + (nowrite ? NKV : 2 * NKV);
    const int total = m * per_row;
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for<class Qwen4moeFaVerifyGlueM>(
                sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(1)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int gid = (int)it.get_global_id(0);
                    const int t = gid / per_row;
                    const int g = gid - t * per_row;
                    glue_role(t, g, m, NH, NKV, qg, q_out, gate, k, v, q_norm, k_norm, positions, mrope_section,
                              k_pool, v_pool, fa_rank, page_size, theta_base, eps,
                              [=](int tt) { return KvLoc{block_table, n_blocks, pos_start + tt, true}; }, nowrite);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe fa_verify_glue error: %s\n", e.what());
        return -5;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe fa_verify_glue unknown exception\n");
        return -5;
    }
}

// laiath_qwen4moe_fa_verify_glue_sess (qwen4moe MTP batch KB5, plan.md C-FFI D7): the glue over R = rows rows of
// M sessions in ONE launch (one q.submit, no loop over sessions / rows around it, DA-13). Row r is normed / roped at
// its own position triple (positions[a * R + r], the [3 R] layout) and its roped K / V rows go to pool row
// row(positions[r]) of ITS session's block table block_tables[row_sess[r]] (n_blocks[row_sess[r]] pages): row r of
// q_out / gate / k and the pool rows it writes equal laiath_qwen4moe_fa_verify_glue on that session's rows alone,
// bit for bit (same role body, glue_role). Used by the verify (trunk pools) and the draft (per-session MTP pools).
// Existing entry considered: laiath_qwen4moe_fa_verify_glue takes block_table / n_blocks / pos_start as scalars of
// ONE session; rejected (plan.md section 4 reuse rule): arrays there change every merged solo call site, a
// one-entry sentinel adds an indirection to the solo hot path.
// block_tables [M] device pointers, n_blocks [M], row_sess [R], positions [3 R]: device-visible; rows of different
// sessions write disjoint physical pool rows. Host checks as the solo entry with rows 1..=80; on the device a row
// whose position is < 0 or whose page is >= its session's n_blocks writes no pool row (q_out / gate / k still
// written). Returns 0, -1 head_dim/n_rot, -2 bad shape / rows / null, -5 SYCL exception.
extern "C" LAIATH_API
int laiath_qwen4moe_fa_verify_glue_sess(
    int rows,                    // R rows of all sessions, 1..80
    const float* qg,             // [R, n_heads, 2*head_dim]
    float* q_out,                // [R, n_heads, head_dim]
    float* gate,                 // [R, n_heads, head_dim]
    float* k,                    // [R, n_kv, head_dim] in place (roped)
    const float* v,              // [R, n_kv, head_dim]
    const float* q_norm,         // [head_dim]
    const float* k_norm,         // [head_dim]
    const int* positions,        // [3 * R] device; KV write at positions[r]
    const int* mrope_section,    // [3] device
    uint16_t* k_pool,            // bf16 [rows, n_kv*head_dim]
    uint16_t* v_pool,            // bf16 [rows, n_kv*head_dim]
    const int32_t* const* block_tables,  // [M] device pointers
    const int32_t* n_blocks,     // [M]
    const int32_t* row_sess,     // [R]
    int fa_rank, int page_size,
    int n_heads, int n_kv, int head_dim, int n_rot, float theta_base, float eps)
{
    using namespace fa_vglue;
    if (head_dim != HD || n_rot != NR) return -1;
    if (rows < 1 || rows > RMAX_SESS || page_size <= 0 || n_heads <= 0 || n_kv <= 0 || fa_rank < 0) return -2;
    if (!qg || !q_out || !gate || !k || !v || !q_norm || !k_norm || !positions || !mrope_section || !k_pool
        || !v_pool || !block_tables || !n_blocks || !row_sess) return -2;
    const int NH = n_heads, NKV = n_kv;
    const int per_row = 2 * NH + 2 * NKV;
    const int total = rows * per_row;
    try {
        auto& q = get_queue();
        LAIATH_COUNT_SUBMIT();
        q.submit([&](sycl::handler& h) {
            h.parallel_for<class Qwen4moeFaVerifyGlueSess>(
                sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(1)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int gid = (int)it.get_global_id(0);
                    const int t = gid / per_row;
                    const int g = gid - t * per_row;
                    glue_role(t, g, rows, NH, NKV, qg, q_out, gate, k, v, q_norm, k_norm, positions, mrope_section,
                              k_pool, v_pool, fa_rank, page_size, theta_base, eps, [=](int tt) {
                                  const int s = row_sess[tt];
                                  const int nb = n_blocks[s];
                                  const int p = positions[tt];
                                  const bool ok = p >= 0 && nb > 0 && p / page_size < nb;
                                  return KvLoc{block_tables[s], nb, ok ? p : 0, ok};
                              });
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe fa_verify_glue_sess error: %s\n", e.what());
        return -5;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe fa_verify_glue_sess unknown exception\n");
        return -5;
    }
}
