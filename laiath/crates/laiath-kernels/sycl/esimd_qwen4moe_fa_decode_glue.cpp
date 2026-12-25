// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe FA decode glue in ONE launch (kernel_optimizer run q4m_s1perf_fa_glue_r1, node 1; std GRF).
// Qwen4Moe only; new symbol only. Replaces, at m = 1, six back-to-back launches of
// forward/qwen4moe_attn.rs fa_indexer_decode (the existing entries stay unchanged for every other caller):
//   S1 laiath_interleaved_split                        qg [n_heads x (256 q | 256 gate)] -> q, gate
//   S2 laiath_rms_norm_rope_neox_per_head_mrope (Q)    per-head RMSNorm * q_norm, NEOX M-RoPE 64 dims
//   S3 laiath_rms_norm_rope_neox_per_head_mrope (K)    same on k (in place), k_norm
//   S4 laiath_kv_write_pos_bf16_paged (K)              bf16 RNE of roped k -> k_pool row(pos)
//   S5 laiath_kv_write_pos_bf16_paged (V)              bf16 RNE of v -> v_pool row(pos)
//   S6 laiath_qwen4exp_idx_kwrite_pool_m, first launch bf16 RNE of idx_k_raw -> idx_pool row(pos) [0, 128)
// The group-pooling launch of S6 (pos % 4 == 3) is NOT part of this kernel: the caller issues
// laiath_qwen4exp_idx_pool_m after it.
// idx_k_raw == nullptr (or idx_pool == nullptr) drops S6: the launch has no idx-key work-item and idx_pool
// is not touched. The qwen4moe decode uses this mode because laiath_qwen4moe_idx_attn_decode owns the
// indexer matvecs, the idx key write and the pooling.
//
// One launch of independent single-thread work-items, the role chosen by one uniform branch on the global
// id; no SLM, no barrier, no atomic; every output element has exactly one writer (deterministic).
// Roles for n_heads NH, n_kv NKV (production 16 / 2 -> 37 work-items):
//   [0, NH)              q head h : q half of qg row h -> RMSNorm * q_norm -> NEOX M-RoPE -> q[h]
//   [NH, 2NH)            gate row h: copy of the gate half of qg row h -> gate[h]
//   [2NH, 2NH+NKV)       k head j : RMSNorm * k_norm -> NEOX M-RoPE -> f32 back to k[j] (in place)
//                                   and bf16 (RNE) into k_pool row(pos) [j*256, j*256+256)
//   [2NH+NKV, 2NH+2NKV)  v head j : bf16 (RNE) of v[j] into v_pool row(pos) [j*256, j*256+256)
//   2NH+2NKV             idx key  : manual bf16 RNE of idx_k_raw[0,128) into idx_pool row(pos) [0,128)
// row(pos) = (fa_rank * n_blocks + block_table[pos / page_size]) * page_size + pos % page_size; block_table,
// positions ([3], t = 0 of the [3 * n_tokens] layout) and mrope_section ([3]) are device (USM) loads.
// k_pool / v_pool row stride n_kv * head_dim bf16; idx_pool row stride 256 bf16.
//
// Bit identity: the norm/rope arithmetic is the op sequence of laiath_rms_norm_rope_neox_per_head_mrope
// (element_wise.cpp), the idx write the body of laiath_qwen4exp_idx_kwrite_pool_m's first launch, the kv
// conversion the SYCL bfloat16 conversion (RNE) as in laiath_kv_write_pos_bf16_paged. build.rs compiles
// every sycl TU with -fno-associative-math -fno-reciprocal-math -ffp-contract=off; the pragmas below state
// the same FP model for this TU (they were the verified ULT build's only FP flags).
// Only head_dim 256, n_rot 64; returns 0, -1 head_dim/n_rot, -2 bad shape, -3 pos < 0, -4 page out of range,
// -5 SYCL exception.
//
// M-row form (K-M8, MTP verify; no exported entry since its caller-less export was removed, the m = 1 entry
// passes m = 1): m <= 5 rows at positions pos .. pos + m - 1 in
// the same ONE launch, m x the role set above (work-item g: row g / roles, role g % roles). Row t reads qg / k / v /
// idx_k_raw row t (row-major [m, ..]), writes q_out / gate / k row t and the pool rows of pos + t; positions is the
// [3, m] axis-major layout (row t: positions[t], [m + t], [2m + t]). Every row runs the m = 1 body, so row t is
// bit-equal to the m = 1 launch at pos + t; the m = 1 entry is this form at m = 1. No row reads another row's
// output: one writer per element still holds.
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
namespace fa_glue_n1 {

using namespace sycl::ext::intel::esimd;

constexpr int HD = 256;    // head_dim
constexpr int NR = 64;     // n_rot
constexpr int HR = NR / 2;
constexpr int IDX_D = 128;     // indexer raw key width
constexpr int IDX_ROW = 256;   // bf16 elements per idx_pool row (raw | pooled)
constexpr int M_MAX = 5;       // rows of the M-row form (MTP verify)

// The laiath_rms_norm_rope_neox_per_head_mrope per-head body (t = 0, n_tokens = 1).
// positions: this row's T entry; the H / W entries follow at + pstride, + 2 * pstride (pstride = rows).
ESIMD_INLINE simd<float, HD> norm_rope_row(const float* x_row, const float* weight, const int* positions,
                                           int pstride, const int* mrope_section, float theta_base, float eps) {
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

    float pT = (float)positions[0];
    float pH = (float)positions[pstride];
    float pW = (float)positions[2 * pstride];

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

}  // namespace fa_glue_n1
}  // namespace

namespace {
int fa_glue_run(
    const float* qg, float* q_out, float* gate, float* k, const float* v, const float* q_norm, const float* k_norm,
    const int* positions, const int* mrope_section, uint16_t* k_pool, uint16_t* v_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int pos, const float* idx_k_raw, uint16_t* idx_pool,
    int n_heads, int n_kv, int head_dim, int n_rot, float theta_base, float eps, int m)
{
    using namespace fa_glue_n1;
    if (head_dim != HD || n_rot != NR) return -1;
    // page_size % 4: the idx_pool row layout of laiath_qwen4exp_idx_kwrite_pool_m (q4x_pool_ok), which the
    // six-launch chain rejects on every position; rejected here too so no raw key lands in a bad layout.
    if (page_size <= 0 || (page_size % 4) != 0 || n_blocks <= 0 || n_heads <= 0 || n_kv <= 0) return -2;
    if (m < 1 || m > M_MAX) return -2;
    if (pos < 0 || pos > INT32_MAX - M_MAX) return -3;
    if ((pos + m - 1) / page_size >= n_blocks) return -4;   // the last row's page (pages grow with the row)
    const int NH = n_heads, NKV = n_kv, M = m;
    const bool with_idx = idx_k_raw != nullptr && idx_pool != nullptr;
    const int roles = 2 * NH + 2 * NKV + (with_idx ? 1 : 0);
    const int total = roles * M;
    const int kv_stride = NKV * HD;
    constexpr int WG = 1;
    const int grid = (total + WG - 1) / WG * WG;
    try {
        auto& q = get_queue();
        q.submit([&](sycl::handler& h) {
            h.parallel_for<class Qwen4moeFaDecodeGlueN1>(
                sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int gid = (int)it.get_global_id(0);
                    if (gid >= total) return;  // padded tail (uniform per thread)
                    const int t = gid / roles;     // row
                    const int g = gid - t * roles; // role within the row (the m = 1 role id)
                    const int* pos_t = positions + t;
                    const float* qg_t = qg + (size_t)t * NH * 2 * HD;
                    if (g < NH) {
                        // q head: split folded in (read the q half of qg row g directly).
                        simd<float, HD> r = norm_rope_row(qg_t + (size_t)g * 2 * HD, q_norm, pos_t, M,
                                                          mrope_section, theta_base, eps);
                        store_f32_row(q_out + ((size_t)t * NH + g) * HD, r);
                    } else if (g < 2 * NH) {
                        const int hh = g - NH;
                        const float* src = qg_t + (size_t)hh * 2 * HD + HD;
                        float* dst = gate + ((size_t)t * NH + hh) * HD;
                        simd<float, HD> c;
#pragma unroll
                        for (int i = 0; i < HD / 64; i++)
                            c.template select<64, 1>(i * 64) = block_load<float, 64>(src + i * 64);
                        store_f32_row(dst, c);
                    } else {
                        const int p = pos + t;
                        const int page = p / page_size;
                        const int slot = p - page * page_size;
                        const size_t row = ((size_t)fa_rank * (size_t)n_blocks + (size_t)block_table[page])
                                               * (size_t)page_size + (size_t)slot;
                        if (g < 2 * NH + NKV) {
                            const int j = g - 2 * NH;
                            float* krow = k + ((size_t)t * NKV + j) * HD;
                            simd<float, HD> r = norm_rope_row(krow, k_norm, pos_t, M, mrope_section,
                                                              theta_base, eps);
                            store_f32_row(krow, r);
                            store_bf16_row(k_pool + row * (size_t)kv_stride + (size_t)j * HD, r);
                        } else if (g < 2 * NH + 2 * NKV) {
                            const int j = g - 2 * NH - NKV;
                            const float* vrow = v + ((size_t)t * NKV + j) * HD;
                            simd<float, HD> c;
#pragma unroll
                            for (int i = 0; i < HD / 64; i++)
                                c.template select<64, 1>(i * 64) = block_load<float, 64>(vrow + i * 64);
                            store_bf16_row(v_pool + row * (size_t)kv_stride + (size_t)j * HD, c);
                        } else {
                            // laiath_qwen4exp_idx_kwrite_pool_m raw write (t = 0), row t of idx_k_raw
                            simd<float, IDX_D> kv;
                            const float* kraw = idx_k_raw + (size_t)t * IDX_D;
#pragma unroll
                            for (int i = 0; i < IDX_D; i += 64)
                                kv.template select<64, 1>(i) = block_load<float, 64>(kraw + i);
                            simd<uint32_t, IDX_D> u = kv.template bit_cast_view<uint32_t>();
                            u = u + 0x7FFFu + ((u >> 16) & 1u);
                            simd<uint16_t, IDX_D> b = convert<uint16_t>(u >> 16);
                            block_store<uint16_t, IDX_D>(idx_pool + row * IDX_ROW, b);
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe fa_decode_glue error: %s\n", e.what());
        return -5;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe fa_decode_glue unknown exception\n");
        return -5;
    }
}
}  // namespace

extern "C" LAIATH_API
int laiath_qwen4moe_fa_decode_glue(
    const float* qg,             // [n_heads, 2*head_dim]   (q | gate interleaved per head)
    float* q_out,                // [n_heads, head_dim]
    float* gate,                 // [n_heads, head_dim]
    float* k,                    // [n_kv, head_dim] in place (roped)
    const float* v,              // [n_kv, head_dim]
    const float* q_norm,         // [head_dim]
    const float* k_norm,         // [head_dim]
    const int* positions,        // [3] device
    const int* mrope_section,    // [3] device
    uint16_t* k_pool,            // bf16 [rows, n_kv*head_dim]
    uint16_t* v_pool,            // bf16 [rows, n_kv*head_dim]
    const int32_t* block_table,  // [n_blocks] device
    int fa_rank, int n_blocks, int page_size, int pos,
    const float* idx_k_raw,      // [128]
    uint16_t* idx_pool,          // bf16 [rows, 256]
    int n_heads, int n_kv, int head_dim, int n_rot, float theta_base, float eps)
{
    return fa_glue_run(qg, q_out, gate, k, v, q_norm, k_norm, positions, mrope_section, k_pool, v_pool, block_table,
                       fa_rank, n_blocks, page_size, pos, idx_k_raw, idx_pool, n_heads, n_kv, head_dim, n_rot,
                       theta_base, eps, 1);
}
