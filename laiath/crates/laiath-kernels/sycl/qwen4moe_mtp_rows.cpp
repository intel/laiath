// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP block (block 40, qwen4moe_mtp.rs) row kernels: fewer launches and no blocking copies for the
// m-row draft forward (task 12-05-qwen4-35b-a3b-s2-perf, round 3, mtp track). Qwen4Moe only; new symbols only.
//
// 1. laiath_qwen4moe_q5k_mrow: m-row (1..=12 per launch) Q5_K SOA matvec over up to THREE weight matrices that
//    share one f32 input, one weight read per R weight rows for all m input rows. Replaces the per-row loop of
//    quant_matvec_batched_soa_kq_no_onednn (utils.rs Q5_K arm)
//      for each matrix i, for t in 0..m:
//        laiath_dequant_matvec_q5_k_soa_aosparity(d_i, dmin_i, sc_i, qh_i, qs_i, x + t*ncols, out_i + t*nrows_i, ...)
//    (eh_proj 4m rows, shared-expert gate + up, shared-expert down of the MTP block).
//    NUMERICS: bit-identical to that kernel (dequant_matvec.cpp kernel_dequant_matvec_q5_k_soa). Per (weight row,
//    input row) one accumulator per lane, lane `tid` of a 16-wide sub-group, blocks b in increasing order, chunks
//    0..3, l = tid, tid + 16, `sum += w0 * y[..]; sum += w1 * y[..]` with w0 / w1 formed by the same expressions,
//    from 0.0f; then the same xor butterfly (8, 4, 2, 1), lane 0 stores. Every SYCL TU is compiled with
//    -fno-associative-math -fno-reciprocal-math -ffp-contract=off (build.rs deterministic_fp_args), so each
//    accumulator keeps the source order. The only change is that one sub-group owns R weight rows x M input
//    rows: the weight bytes are read once per R x M outputs and each y element once per R rows (the per-row
//    kernel re-reads the input row for every output). Checked bit-for-bit by
//    tests/gpu_qwen4moe_mtp_rows_test.rs and r2r_qwen4moe_mtp_rows.
//
// 2. laiath_qwen4moe_mtp_cat_rows: enorm(e) + eh_proj input rows in one launch. For row r = t * hc + s:
//      cat[r, 0:H]  = rms_norm(e[t]) * enorm_w      (bit-identical to element_wise.cpp kernel_rms_norm: lane sums
//                                                   v*v over col = tid, tid+16, ..., xor butterfly, rsqrt(ss/H+eps),
//                                                   x * scale * w)
//      cat[r, H:2H] = xn[r]                         (copy)
//    Replaces laiath_rms_norm + 8m blocking laiath_gpu_memcpy_d2d.
//
// 3. laiath_qwen4moe_rows_bcast_f32: dst[r, :] = src[r / rep, :] (MoE per-(token, slot) input rows). Replaces
//    m*k blocking laiath_gpu_memcpy_d2d.
//
// 4. laiath_qwen4moe_router_gate_rows: router logits [m, n0] = x . w0^T and the shared-expert gate scalar
//    [m, n1] = x . w1^T in one launch, each output by the body of element_wise_int4.cpp
//    kernel_matvec_f32_batched_row (bit-identical to two laiath_matvec_f32_batched calls).
//
// ROW RANGE (qwen4moe MTP batch, KB1): q5k_mrow takes m = 1..80 (BATCH_ROWS_MAX). m <= 12 keeps the per-m
// instantiations (unchanged). m = 13..80 (rows per sub-group R = 1 only) runs q5k_tile_wide<MP>, MP the next padded
// width in {16, 24, 32, 40, 48, 64, 80}: the accumulators of all MP rows stay in registers (grf_size 256) while
// each weight element is decoded once into w0 / w1 and multiplied into every row (rows past m read row m - 1 and
// are not stored), so the weight is read once per launch. Per accumulator the operation sequence is the one of
// q5k_tile (sum += w0 * ya; sum += w1 * yb in the same block / chunk / l order, same butterfly): bit-identical.
// ROW RANGE (KB8, batched draft eh_proj: 4 hc streams x 80 rows): m = 81..320 (M_ROWS_MAX) is still ONE launch,
// q5k_wide_tiled<MP>: one work-group per weight row, T = ceil(m / 80) sub-groups (2..4), sub-group j owns the input
// rows [j * per, min(m, (j + 1) * per)), per = ceil(m / T) <= 80, MP the padded width of per in {48, 64, 80}. Each
// sub-group runs the unchanged q5k_tile_wide<MP> on its row slice (x and out offset by the slice start), so every
// accumulator has the q5k_tile_wide operation sequence: bit-identical to m <= 80 and to the m = 1 call. The T
// sub-groups of a work-group share one Xe-core (L1): the weight row is fetched from memory once per launch and the
// T - 1 other decodes hit L1. 320 accumulators do not fit the 256-GRF file, hence the row slices across sub-groups
// rather than a wider register tile; no SLM, no barrier. m <= 80 device code and dispatch are unchanged.
// cat_rows / rows_bcast / router_gate_rows take any m (one launch, rows in the grid). Every entry of this file
// makes exactly one q.submit per call (LAIATH_COUNT_SUBMIT).
//
// Return codes: 0, -4 bad arguments (nothing launched), -1 / -2 / -3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <cstdio>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_mtp_rows {

constexpr int WS = 16;  // sub-group width (the reference kernels' WARP_SIZE)
constexpr int QK = 256; // Q5_K block
constexpr int M_SMALL = 12; // per-m instantiations up to here
constexpr int M_MAX = 80;   // laiath_kernels::qwen4moe::BATCH_ROWS_MAX (one sub-group's register tile)
constexpr int M_ROWS_MAX = 4 * M_MAX; // laiath_kernels::qwen4moe_mtp_rows::Q5K_MROW_ROWS_MAX (one launch)

static inline float warp_reduce_sum(float val, sycl::sub_group sg) {
#pragma unroll
    for (int offset = WS / 2; offset > 0; offset >>= 1) {
        val += sycl::permute_group_by_xor(sg, val, offset);
    }
    return val;
}

// Same as dequant_matvec.cpp decode_q4k_scale_min.
static inline void decode_scale_min(const uint8_t* scales, int j, float& sc, float& mn) {
    if (j < 4) {
        sc = static_cast<float>(scales[j] & 63);
        mn = static_cast<float>(scales[j + 4] & 63);
    } else {
        int j4 = j - 4;
        sc = static_cast<float>((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4));
        mn = static_cast<float>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

struct Mat {
    const sycl::half* d;
    const sycl::half* dmin;
    const uint8_t* sc;
    const uint8_t* qh;
    const uint8_t* qs;
    float* out;
    int nrows;
};

struct Mats {
    Mat m[3];
    int g0, g1; // first group of matrix 1, of matrix 2 (groups of R rows)
};

// mt.m[i] field by field with constant indices: a runtime index into the by-value kernel argument copies the
// whole descriptor to private memory (zeinfo private_size 3072 / 3200 before this).
static inline Mat pick_mat(const Mats& mt, int i) {
#define Q4M_PICK(F) (i == 2 ? mt.m[2].F : (i == 1 ? mt.m[1].F : mt.m[0].F))
    return Mat{Q4M_PICK(d), Q4M_PICK(dmin), Q4M_PICK(sc), Q4M_PICK(qh), Q4M_PICK(qs), Q4M_PICK(out), Q4M_PICK(nrows)};
#undef Q4M_PICK
}

// One sub-group: rows [row0, row0 + R) of one matrix, all M input rows.
template <int M, int R>
static inline void q5k_tile(const Mat& w, const float* __restrict__ x, int ncols, int row0, const sycl::nd_item<1>& item) {
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];
    const int bpr = ncols / QK;

    float sum[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < M; ++t) sum[r][t] = 0.0f;

    for (int b = 0; b < bpr; ++b) {
        float d[R], dmin[R];
        const uint8_t* scales[R];
        const uint8_t* qh[R];
        const uint8_t* qs[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t blk = (size_t)(row0 + r) * bpr + b;
            d[r] = static_cast<float>(w.d[blk]);
            dmin[r] = static_cast<float>(w.dmin[blk]);
            scales[r] = w.sc + blk * 12;
            qh[r] = w.qh + blk * 32;
            qs[r] = w.qs + blk * 128;
        }
        const int col_base = b * QK;
        int is = 0;
        int ql_off = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int chunk = 0; chunk < 4; ++chunk) {
            float d1[R], m1[R], d2[R], m2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float sc0, mn0, sc1, mn1;
                decode_scale_min(scales[r], is, sc0, mn0);
                decode_scale_min(scales[r], is + 1, sc1, mn1);
                d1[r] = d[r] * sc0;
                m1[r] = dmin[r] * mn0;
                d2[r] = d[r] * sc1;
                m2[r] = dmin[r] * mn1;
            }
            for (int l = tid; l < 32; l += WS) {
                float ya[M], yb[M];
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    ya[t] = x[(size_t)t * ncols + col_base + is * 32 + l];
                    yb[t] = x[(size_t)t * ncols + col_base + (is + 1) * 32 + l];
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float lo_even = static_cast<float>(qs[r][ql_off + l] & 0x0F);
                    float hi_even = (qh[r][l] & u1) ? 16.0f : 0.0f;
                    float w0 = d1[r] * (lo_even + hi_even) - m1[r];

                    float lo_odd = static_cast<float>(qs[r][ql_off + l] >> 4);
                    float hi_odd = (qh[r][l] & u2) ? 16.0f : 0.0f;
                    float w1 = d2[r] * (lo_odd + hi_odd) - m2[r];
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        sum[r][t] += w0 * ya[t];
                        sum[r][t] += w1 * yb[t];
                    }
                }
            }
            ql_off += 32;
            u1 <<= 2;
            u2 <<= 2;
            is += 2;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float s = warp_reduce_sum(sum[r][t], sg);
            if (tid == 0) w.out[(size_t)t * w.nrows + row0 + r] = s;
        }
}

// One sub-group: row row0 of one matrix (R = 1), MP padded input rows (m real). See ROW RANGE above.
template <int MP>
static inline void q5k_tile_wide(const Mat& w, const float* __restrict__ x, int ncols, int row0, int m,
                                 const sycl::nd_item<1>& item) {
    const auto sg = item.get_sub_group();
    const int tid = sg.get_local_id()[0];
    const int bpr = ncols / QK;

    float sum[MP];
#pragma unroll
    for (int t = 0; t < MP; ++t) sum[t] = 0.0f;
    size_t xoff[MP];  // input row offsets, rows past m clamped to m - 1
#pragma unroll
    for (int t = 0; t < MP; ++t) xoff[t] = (size_t)(t < m ? t : m - 1) * ncols;

    for (int b = 0; b < bpr; ++b) {
        const size_t blk = (size_t)row0 * bpr + b;
        const float d = static_cast<float>(w.d[blk]);
        const float dmin = static_cast<float>(w.dmin[blk]);
        const uint8_t* scales = w.sc + blk * 12;
        const uint8_t* qh = w.qh + blk * 32;
        const uint8_t* qs = w.qs + blk * 128;
        const int col_base = b * QK;
        int is = 0;
        int ql_off = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int chunk = 0; chunk < 4; ++chunk) {
            float sc0, mn0, sc1, mn1;
            decode_scale_min(scales, is, sc0, mn0);
            decode_scale_min(scales, is + 1, sc1, mn1);
            const float d1 = d * sc0;
            const float m1 = dmin * mn0;
            const float d2 = d * sc1;
            const float m2 = dmin * mn1;
            for (int l = tid; l < 32; l += WS) {
                float lo_even = static_cast<float>(qs[ql_off + l] & 0x0F);
                float hi_even = (qh[l] & u1) ? 16.0f : 0.0f;
                float w0 = d1 * (lo_even + hi_even) - m1;

                float lo_odd = static_cast<float>(qs[ql_off + l] >> 4);
                float hi_odd = (qh[l] & u2) ? 16.0f : 0.0f;
                float w1 = d2 * (lo_odd + hi_odd) - m2;
                const int ca = col_base + is * 32 + l;
#pragma unroll
                for (int t = 0; t < MP; ++t) {
                    const float ya = x[xoff[t] + ca];
                    const float yb = x[xoff[t] + ca + 32];
                    sum[t] += w0 * ya;
                    sum[t] += w1 * yb;
                }
            }
            ql_off += 32;
            u1 <<= 2;
            u2 <<= 2;
            is += 2;
        }
    }
#pragma unroll
    for (int t = 0; t < MP; ++t) {
        const float s = warp_reduce_sum(sum[t], sg);
        if (tid == 0 && t < m) w.out[(size_t)t * w.nrows + row0] = s;
    }
}

template <int MP>
static int launch_q5k_wide(sycl::queue& q, const Mats& mt, const float* x, int ncols, int n_groups, int m) {
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_groups * WS, WS), props,
                       [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                           const int g = (int)item.get_group(0);
                           const int i = g >= mt.g1 ? 2 : (g >= mt.g0 ? 1 : 0);
                           const int base = i == 2 ? mt.g1 : (i == 1 ? mt.g0 : 0);
                           const Mat w = pick_mat(mt, i);
                           q5k_tile_wide<MP>(w, x, ncols, g - base, m, item);
                       });
    });
    return 0;
}

static int dispatch_q5k_wide(sycl::queue& q, const Mats& mt, const float* x, int ncols, int n_groups, int m) {
    if (m <= 16) return launch_q5k_wide<16>(q, mt, x, ncols, n_groups, m);
    if (m <= 24) return launch_q5k_wide<24>(q, mt, x, ncols, n_groups, m);
    if (m <= 32) return launch_q5k_wide<32>(q, mt, x, ncols, n_groups, m);
    if (m <= 40) return launch_q5k_wide<40>(q, mt, x, ncols, n_groups, m);
    if (m <= 48) return launch_q5k_wide<48>(q, mt, x, ncols, n_groups, m);
    if (m <= 64) return launch_q5k_wide<64>(q, mt, x, ncols, n_groups, m);
    return launch_q5k_wide<80>(q, mt, x, ncols, n_groups, m);
}

// m = 81..320 in one launch (ROW RANGE, KB8): work-group = weight row, sub-group j = input-row slice j.
template <int MP>
static int launch_q5k_wide_tiled(sycl::queue& q, const Mats& mt, const float* x, int ncols, int n_groups, int m,
                                 int T, int per) {
    static_assert(MP >= 16 && MP <= M_MAX && MP % 8 == 0, "q5k_wide_tiled: MP must be a padded width <= M_MAX");
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_groups * T * WS, (size_t)T * WS), props,
                       [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                           const int g = (int)item.get_group(0);
                           const int j = (int)item.get_sub_group().get_group_linear_id();
                           const int t0 = j * per;
                           const int mt_rows = sycl::min(per, m - t0);
                           if (mt_rows <= 0) return; // uniform per sub-group; no barrier in the tile
                           const int i = g >= mt.g1 ? 2 : (g >= mt.g0 ? 1 : 0);
                           const int base = i == 2 ? mt.g1 : (i == 1 ? mt.g0 : 0);
                           Mat w = pick_mat(mt, i);
                           w.out += (size_t)t0 * w.nrows;
                           q5k_tile_wide<MP>(w, x + (size_t)t0 * ncols, ncols, g - base, mt_rows, item);
                       });
    });
    return 0;
}

static int dispatch_q5k_wide_tiled(sycl::queue& q, const Mats& mt, const float* x, int ncols, int n_groups, int m) {
    const int T = (m + M_MAX - 1) / M_MAX;  // 2..4 for m = 81..320
    const int per = (m + T - 1) / T;        // 41..80
    if (per <= 48) return launch_q5k_wide_tiled<48>(q, mt, x, ncols, n_groups, m, T, per);
    if (per <= 64) return launch_q5k_wide_tiled<64>(q, mt, x, ncols, n_groups, m, T, per);
    return launch_q5k_wide_tiled<80>(q, mt, x, ncols, n_groups, m, T, per);
}

template <int M, int R>
static int launch_q5k(sycl::queue& q, const Mats& mt, const float* x, int ncols, int n_groups) {
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_groups * WS, WS),
                       [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
                           const int g = (int)item.get_group(0);
                           const int i = g >= mt.g1 ? 2 : (g >= mt.g0 ? 1 : 0);
                           const int base = i == 2 ? mt.g1 : (i == 1 ? mt.g0 : 0);
                           const Mat w = pick_mat(mt, i);
                           q5k_tile<M, R>(w, x, ncols, (g - base) * R, item);
                       });
    });
    return 0;
}

template <int R>
static int dispatch_q5k_m(sycl::queue& q, const Mats& mt, const float* x, int ncols, int n_groups, int m) {
    switch (m) {
#define Q4M_Q5MR_CASE(MM) \
    case MM: return launch_q5k<MM, R>(q, mt, x, ncols, n_groups);
        Q4M_Q5MR_CASE(1)
        Q4M_Q5MR_CASE(2)
        Q4M_Q5MR_CASE(3)
        Q4M_Q5MR_CASE(4)
        Q4M_Q5MR_CASE(5)
        Q4M_Q5MR_CASE(6)
        Q4M_Q5MR_CASE(7)
        Q4M_Q5MR_CASE(8)
        Q4M_Q5MR_CASE(9)
        Q4M_Q5MR_CASE(10)
        Q4M_Q5MR_CASE(11)
        Q4M_Q5MR_CASE(12)
#undef Q4M_Q5MR_CASE
    default: return -4;
    }
}

// Validate and fill `mt`; returns the number of R-row groups, or -4.
static int setup_q5k(Mats& mt, const void* const* d, const void* const* dmin, const void* const* sc, const void* const* qh,
                     const void* const* qs, float* const* out, const int* nr, const float* x, int ncols, int m, int R) {
    if (x == nullptr || m < 1 || m > M_ROWS_MAX || ncols <= 0 || ncols % QK != 0) return -4;
    int groups[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        if (nr[i] == 0) {
            mt.m[i] = Mat{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0};
            continue;
        }
        if (nr[i] < 0 || nr[i] % R != 0 || !d[i] || !dmin[i] || !sc[i] || !qh[i] || !qs[i] || !out[i]) return -4;
        mt.m[i] = Mat{(const sycl::half*)d[i], (const sycl::half*)dmin[i], (const uint8_t*)sc[i], (const uint8_t*)qh[i],
                      (const uint8_t*)qs[i], out[i], nr[i]};
        groups[i] = nr[i] / R;
    }
    if (groups[0] == 0) return -4;
    mt.g0 = groups[0];
    mt.g1 = groups[0] + groups[1];
    return groups[0] + groups[1] + groups[2];
}

static int q5k_entry(const void* const* d, const void* const* dmin, const void* const* sc, const void* const* qh,
                     const void* const* qs, float* const* out, const int* nr, const float* x, int ncols, int m, int R) {
    Mats mt;
    const int n = setup_q5k(mt, d, dmin, sc, qh, qs, out, nr, x, ncols, m, R);
    if (n < 0) return n;
    auto& q = get_queue();
    if (m > M_MAX) return R == 1 ? dispatch_q5k_wide_tiled(q, mt, x, ncols, n, m) : -4;
    if (m > M_SMALL) return R == 1 ? dispatch_q5k_wide(q, mt, x, ncols, n, m) : -4;
    switch (R) {
    case 1: return dispatch_q5k_m<1>(q, mt, x, ncols, n, m);
    case 2: return dispatch_q5k_m<2>(q, mt, x, ncols, n, m);
    case 4: return dispatch_q5k_m<4>(q, mt, x, ncols, n, m);
    default: return -4;
    }
}

// Shipped rows-per-sub-group: picked by the micro-benchmark in tests/gpu_qwen4moe_mtp_rows_test.rs.
// B70 (tests/gpu_qwen4moe_mtp_rows_test.rs, eh_proj / shexp shapes, m = 1..12): R = 1 is fastest or tied at every m.
static inline int default_r(int) { return 1; }

} // namespace q4m_mtp_rows

namespace q4m_mtp_rows {
template <class F>
static int guarded(const char* name, F&& f) {
    try {
        return f();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] %s unknown foreign exception\n", name);
        return -3;
    }
}
} // namespace q4m_mtp_rows

// Matrix i is unused when nrows_i == 0 (matrix 0 must be used); ncols % 256 == 0; 1 <= m <= 320 (shipped R = 1).
extern "C" LAIATH_API int laiath_qwen4moe_q5k_mrow(
    const void* d0, const void* dmin0, const void* sc0, const void* qh0, const void* qs0, float* out0, int nrows0,
    const void* d1, const void* dmin1, const void* sc1, const void* qh1, const void* qs1, float* out1, int nrows1,
    const void* d2, const void* dmin2, const void* sc2, const void* qh2, const void* qs2, float* out2, int nrows2,
    const float* x, int ncols, int m) {
    using namespace q4m_mtp_rows;
    return q4m_mtp_rows::guarded("qwen4moe_q5k_mrow", [&]() -> int {
        const void* d[3] = {d0, d1, d2};
        const void* dm[3] = {dmin0, dmin1, dmin2};
        const void* sc[3] = {sc0, sc1, sc2};
        const void* qh[3] = {qh0, qh1, qh2};
        const void* qs[3] = {qs0, qs1, qs2};
        float* out[3] = {out0, out1, out2};
        const int nr[3] = {nrows0, nrows1, nrows2};
        return q5k_entry(d, dm, sc, qh, qs, out, nr, x, ncols, m, default_r(m));
    });
}

// e [m, hidden], enorm_w [hidden], xn [m * hc, hidden] -> cat [m * hc, 2 * hidden]. hidden % 256 == 0.
extern "C" LAIATH_API int laiath_qwen4moe_mtp_cat_rows(
    const float* e, const float* enorm_w, const float* xn, float* cat, int m, int hc, int hidden, float eps) {
    using namespace q4m_mtp_rows;
    if (!e || !enorm_w || !xn || !cat || m < 1 || hc < 1 || hidden <= 0 || hidden % 256 != 0) return -4;
    return q4m_mtp_rows::guarded("qwen4moe_mtp_cat_rows", [&]() -> int {
        constexpr int CH = 256;                // output columns per sub-group
        const int nch = (2 * hidden) / CH;     // chunks [0, hidden/CH) enorm, the rest copy xn
        const int rows = m * hc;
        LAIATH_COUNT_SUBMIT();
        get_queue().submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t)rows, (size_t)nch * WS), sycl::range<2>(1, WS)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int r = (int)item.get_group(0);
                    const int c = (int)item.get_group(1);
                    const auto sg = item.get_sub_group();
                    const int tid = sg.get_local_id()[0];
                    float* dst = cat + (size_t)r * 2 * hidden;
                    const int c0 = c * CH;
                    if (c0 < hidden) {
                        const float* row_x = e + (size_t)(r / hc) * hidden;
                        // kernel_rms_norm phase 1 + butterfly + scale, then phase 2 on this chunk only.
                        float ss = 0.0f;
                        for (int col = tid; col < hidden; col += WS) {
                            float v = row_x[col];
                            ss += v * v;
                        }
#pragma unroll
                        for (int offset = WS / 2; offset > 0; offset >>= 1) {
                            ss += sycl::permute_group_by_xor(sg, ss, offset);
                        }
                        float scale = sycl::rsqrt(ss / static_cast<float>(hidden) + eps);
                        for (int col = c0 + tid; col < c0 + CH; col += WS) {
                            dst[col] = row_x[col] * scale * enorm_w[col];
                        }
                    } else {
                        const float* src = xn + (size_t)r * hidden - hidden;
                        for (int col = c0 + tid; col < c0 + CH; col += WS) {
                            dst[col] = src[col];
                        }
                    }
                });
        });
        return 0;
    });
}

// dst [rows, width] row r = src row r / rep. width % 4 == 0.
extern "C" LAIATH_API int laiath_qwen4moe_rows_bcast_f32(float* dst, const float* src, int rows, int rep, int width) {
    if (!dst || !src || rows < 1 || rep < 1 || width <= 0 || width % 4 != 0) return -4;
    return q4m_mtp_rows::guarded("qwen4moe_rows_bcast_f32", [&]() -> int {
        const int w4 = width / 4;
        const size_t n = (size_t)rows * w4;
        constexpr size_t WG = 256;
        const size_t grid = (n + WG - 1) / WG * WG;
        const sycl::float4* s4 = reinterpret_cast<const sycl::float4*>(src);
        sycl::float4* d4 = reinterpret_cast<sycl::float4*>(dst);
        LAIATH_COUNT_SUBMIT();
        get_queue().submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, WG), [=](sycl::nd_item<1> item) {
                const size_t i = item.get_global_id(0);
                if (i >= n) return;
                const size_t r = i / w4, c = i % w4;
                d4[i] = s4[(r / rep) * w4 + c];
            });
        });
        return 0;
    });
}

// out0 [m, n0] = x . w0^T, out1 [m, n1] = x . w1^T (w f32 row-major [n, ncols], x [m, ncols]); groups
// [0, n0) take w0, [n0, n0 + n1) take w1; body = kernel_matvec_f32_batched_row.
extern "C" LAIATH_API int laiath_qwen4moe_router_gate_rows(
    const float* w0, float* out0, int n0, const float* w1, float* out1, int n1, const float* x, int m, int ncols) {
    if (!w0 || !out0 || !w1 || !out1 || !x || n0 < 1 || n1 < 1 || m < 1 || ncols < 1) return -4;
    return q4m_mtp_rows::guarded("qwen4moe_router_gate_rows", [&]() -> int {
        using q4m_mtp_rows::WS;
        LAIATH_COUNT_SUBMIT();
        get_queue().submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t)m, (size_t)(n0 + n1) * WS), sycl::range<2>(1, WS)),
                [=](sycl::nd_item<2> item) [[intel::reqd_sub_group_size(16)]] {
                    const int t = (int)item.get_group(0);
                    const int g = (int)item.get_group(1);
                    const bool second = g >= n0;
                    const int row = second ? g - n0 : g;
                    const int nrows = second ? n1 : n0;
                    const float* weight = second ? w1 : w0;
                    float* output = second ? out1 : out0;
                    const int tid = (int)item.get_local_id(1);
                    auto sg = item.get_sub_group();
                    const float* row_ptr = weight + (size_t)row * ncols;
                    const float* in_ptr = x + (size_t)t * ncols;
                    float sum = 0.0f;
                    for (int j = tid; j < ncols; j += WS) {
                        sum += row_ptr[j] * in_ptr[j];
                    }
                    for (int offset = WS / 2; offset > 0; offset >>= 1) {
                        sum += sycl::permute_group_by_xor(sg, sum, offset);
                    }
                    if (tid == 0) {
                        output[(size_t)t * nrows + row] = sum;
                    }
                });
        });
        return 0;
    });
}
