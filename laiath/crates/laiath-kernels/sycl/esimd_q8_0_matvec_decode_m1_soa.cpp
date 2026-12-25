// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Inkling-2-mini decode m=1 Q8_0 SOA matvec, f32 in / f32 out, K-split + rows-per-thread
// (task 12-08-inkling-2-mini-enable-s1-perf, round 6, kernel_optimizer run
// s1p_decode4k_q8_matvec_r6 node 2 config 13). New symbol only:
//   laiath_q8_0_matvec_decode_m1_soa(scales, values, input, output, nrows, ncols) -> 0 ok
// Same SOA layout and contract as laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd
// (esimd_dequant_matvec.cpp): scales fp16 [nrows * nb], values int8 [nrows * ncols] row-major
// (block b of row r at values + r*ncols + b*32, scale at scales[r*nb + b]), nb = ncols / 32.
//
// Work split: each thread owns RPT consecutive rows over one K slice (KS slices per row). Per VL
// step the f32 input chunk is loaded once, the int8 weights + fp16 scales of the RPT rows are issued
// back to back, then FMA'd into RPT separate VL-wide f32 accumulators. A work-group is ROWS x KS
// threads covering ROWS*RPT rows; with KS > 1 each thread writes its RPT partials to one 16-byte SLM
// slot and k_tid 0 sums the KS partials of each row in k index order.
//
// NUMERICS: every row over the full K range (no row or block skipping), f32 accumulate. The K split
// and the per-lane accumulators reorder the reduction relative to the aosparity kernel (allowed
// reformulation, checked against it with max_rel_err 1.73e-4 on 1024x2304 and on 384x2304,
// 3072x2304, 2304x3072). The order is fixed (no atomics, no scheduling-dependent order), so reruns
// are byte-identical (ULT determinism check: two executions, 0 bytes differ).
//
// Shapes: ncols 2304 and 3072 take the tuned path (nrows <= 1536: RPT 4, KS 4, ROWS 1, VL 128;
// larger nrows: RPT 4, KS 1, ROWS 8, VL 128); any other ncols falls back to the aosparity kernel.
// Rows past nrows are clamped for loads and never stored.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace q8dm1 {

static constexpr int QK8_0 = 32;

// Tuned configuration (kernel_optimizer sweep, config 13).
static constexpr int RPT_SMALL = 4;
static constexpr int KS_SMALL = 4;
static constexpr int ROWS_SMALL = 1;
static constexpr int RPT_LARGE = 4;
static constexpr int KS_LARGE = 1;
static constexpr int ROWS_LARGE = 8;
static constexpr int VL = 128;
static constexpr int SMALL_ROWS_THRESHOLD = 1536;

// Load W consecutive f32 input elements (W = 32 or a multiple of 64).
template <int W>
ESIMD_INLINE simd<float, W> load_in(const float* in) {
    simd<float, W> in_f;
    if constexpr (W == 32) {
        in_f = block_load<float, 32>(in);
    } else {
#pragma unroll
        for (int c = 0; c < W / 64; c++)
            in_f.template select<64, 1>(c * 64) = block_load<float, 64>(in + c * 64);
    }
    return in_f;
}

// One W-wide step for RPT rows sharing one input chunk:
//   acc[r*AW + 0 .. W) += dequant(w_r) * x     (AW = accumulator width per row)
// All RPT weight/scale loads are issued before any convert/FMA.
// qp/sp point at row 0 of the RPT group at this step; row r is at
// qp + r*NCOLS, sp + r*NB. SA2: scale pointer only 2-byte aligned.
template <int W, int RPT, int AW, int NCOLS, bool SA2>
ESIMD_INLINE void rpt_step(simd<float, RPT * AW>& acc, const float* in,
                           const int8_t* qp, const sycl::half* sp) {
    constexpr int NB = NCOLS / QK8_0;
    const simd<float, W> in_f = load_in<W>(in);
    simd<int8_t, RPT * W> qv;
    simd<sycl::half, RPT * (W / 32)> sh;
#pragma unroll
    for (int r = 0; r < RPT; r++) {
        qv.template select<W, 1>(r * W) = block_load<int8_t, W>(qp + (size_t)r * NCOLS);
        if constexpr (W == 32) {
            sh[r] = sp[(size_t)r * NB];
        } else if constexpr (SA2) {
            sh.template select<W / 32, 1>(r * (W / 32)) =
                block_load<sycl::half, W / 32>(sp + (size_t)r * NB, properties{alignment<2>});
        } else {
            sh.template select<W / 32, 1>(r * (W / 32)) =
                block_load<sycl::half, W / 32>(sp + (size_t)r * NB);
        }
    }
    const simd<float, RPT * (W / 32)> sf = sh;
#pragma unroll
    for (int r = 0; r < RPT; r++) {
        simd<float, W> w = convert<float>(qv.template select<W, 1>(r * W).read());
#pragma unroll
        for (int b = 0; b < W / 32; b++) {
            const float s = sf[r * (W / 32) + b];
            w.template select<32, 1>(b * 32) = w.template select<32, 1>(b * 32) * s;
        }
        acc.template select<W, 1>(r * AW) += w * in_f;
    }
}

template <int KS> struct KsPad {
    static constexpr int v = KS <= 1 ? 1 : KS <= 2 ? 2 : KS <= 4 ? 4 : 8;
};

template <int NCOLS, int ROWS, int KS, int VLW, int RPT>
static void submit_ksplit_rpt(sycl::queue& queue, const sycl::half* scales,
                              const int8_t* values, const float* input,
                              float* output, int nrows)
{
    constexpr int NB = NCOLS / QK8_0;
    static_assert(NCOLS % QK8_0 == 0, "ncols must be whole blocks");
    static_assert(NB % KS == 0, "K split must divide blocks per row");
    static_assert(VLW % 64 == 0 || VLW == 32, "VL must be 32 or a multiple of 64");
    static_assert(RPT == 1 || RPT == 2 || RPT == 4, "RPT in {1,2,4}");
    static_assert(KS <= 8, "K split <= 8");
    constexpr int KPT = NCOLS / KS;              // K elements per thread
    constexpr int ITERS = KPT / VLW;
    constexpr int REM = KPT % VLW;               // multiple of 32
    constexpr int R128 = (VLW > 128) ? REM / 128 : 0;
    constexpr int REM2 = (VLW > 128) ? REM % 128 : REM;
    constexpr int R64 = REM2 / 64;
    constexpr int R32 = (REM2 % 64) / 32;
    constexpr int KS_PAD = KsPad<KS>::v;
    constexpr int SLOT = 4;                      // floats per thread slot (16 B)
    constexpr int LOCAL = ROWS * KS;
    constexpr int WG_ROWS = ROWS * RPT;
    constexpr bool SA2 = ((NB / KS) % 2) != 0;   // per-thread scale base odd -> 2-byte aligned
    static_assert(LOCAL <= 64, "WG must fit one Xe core's thread slots");

    const int num_groups = (nrows + WG_ROWS - 1) / WG_ROWS;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>((size_t)num_groups * LOCAL, LOCAL),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) {
                    slm_init(ROWS * KS_PAD * SLOT * (int)sizeof(float));
                }
                const int lid = (int)it.get_local_id(0);
                const int gid = (int)it.get_group(0);
                const int row_tid = lid / KS;
                const int k_tid = lid - row_tid * KS;
                const int n0 = (gid * ROWS + row_tid) * RPT;   // first row of this thread
                // Clamp the group base so every loaded row is in bounds; rows
                // past nrows reuse valid data and are never stored.
                const int nb0 = n0 + RPT <= nrows ? n0 : (nrows - RPT > 0 ? nrows - RPT : 0);
                const int k0 = k_tid * KPT;

                const int8_t* qp = values + (size_t)nb0 * NCOLS + k0;
                const sycl::half* sp = scales + (size_t)nb0 * NB + k0 / QK8_0;
                const float* ip = input + k0;

                simd<float, RPT * VLW> acc = 0.0f;
                if constexpr (ITERS * VLW * RPT <= 1024) {
#pragma unroll
                    for (int i = 0; i < ITERS; i++)
                        rpt_step<VLW, RPT, VLW, NCOLS, SA2>(acc, ip + i * VLW, qp + i * VLW,
                                                            sp + i * (VLW / QK8_0));
                } else {
#pragma unroll 2
                    for (int i = 0; i < ITERS; i++)
                        rpt_step<VLW, RPT, VLW, NCOLS, SA2>(acc, ip + i * VLW, qp + i * VLW,
                                                            sp + i * (VLW / QK8_0));
                }
                int off = ITERS * VLW;
                if constexpr (R128 > 0) {
#pragma unroll
                    for (int i = 0; i < R128; i++) {
                        rpt_step<128, RPT, VLW, NCOLS, SA2>(acc, ip + off, qp + off, sp + off / QK8_0);
                        off += 128;
                    }
                }
                if constexpr (R64 > 0) {
                    rpt_step<64, RPT, VLW, NCOLS, SA2>(acc, ip + off, qp + off, sp + off / QK8_0);
                    off += 64;
                }
                if constexpr (R32 > 0) {
                    rpt_step<32, RPT, VLW, NCOLS, SA2>(acc, ip + off, qp + off, sp + off / QK8_0);
                    off += 32;
                }
                simd<float, RPT> part;
#pragma unroll
                for (int r = 0; r < RPT; r++)
                    part[r] = reduce<float>(acc.template select<VLW, 1>(r * VLW).read(), std::plus<>());

                // Row r of this thread is global row nb0 + r; it is a real
                // (stored) row only when it is also >= n0 (the clamp shifted
                // the base back) and < nrows.
                if constexpr (KS == 1) {
#pragma unroll
                    for (int r = 0; r < RPT; r++) {
                        const int n = nb0 + r;
                        if (n >= n0 && n < nrows) output[n] = part[r];
                    }
                } else {
                    slm_block_store<float, RPT>(
                        (uint32_t)((row_tid * KS_PAD + k_tid) * SLOT * sizeof(float)), part);
                    barrier();
                    if (k_tid == 0) {
                        simd<float, KS_PAD * SLOT> pr = slm_block_load<float, KS_PAD * SLOT>(
                            (uint32_t)(row_tid * KS_PAD * SLOT * sizeof(float)));
#pragma unroll
                        for (int r = 0; r < RPT; r++) {
                            float s = pr[r];
#pragma unroll
                            for (int j = 1; j < KS; j++) s += pr[j * SLOT + r];  // fixed k order
                            const int n = nb0 + r;
                            if (n >= n0 && n < nrows) output[n] = s;
                        }
                    }
                }
            });
    });
}

template <int NCOLS, int ROWS, int KS, int RPT>
static void launch(sycl::queue& q, const void* scales, const void* values,
                   const float* input, float* output, int nrows) {
    static_assert((NCOLS / QK8_0) % KS == 0, "K split must divide blocks per row");
    if (nrows >= RPT)
        submit_ksplit_rpt<NCOLS, ROWS, KS, VL, RPT>(q, (const sycl::half*)scales,
                                                    (const int8_t*)values, input, output, nrows);
    else
        submit_ksplit_rpt<NCOLS, ROWS, KS, VL, 1>(q, (const sycl::half*)scales,
                                                  (const int8_t*)values, input, output, nrows);
}

template <int NCOLS>
static void dispatch_ncols(sycl::queue& q, const void* scales, const void* values,
                           const float* input, float* output, int nrows) {
    if (nrows <= SMALL_ROWS_THRESHOLD)
        launch<NCOLS, ROWS_SMALL, KS_SMALL, RPT_SMALL>(q, scales, values, input, output, nrows);
    else
        launch<NCOLS, ROWS_LARGE, KS_LARGE, RPT_LARGE>(q, scales, values, input, output, nrows);
}

// ---------------------------------------------------------------------------------------------------
// m-row case (S4 perf round 3, decode_8k): laiath_q8_0_matvec_decode_m_soa, input f32 [m][ncols],
// output f32 [m][nrows]. Contract: row j of the output is BIT-IDENTICAL to
// laiath_q8_0_matvec_decode_m1_soa(input + j*ncols, output + j*nrows). What fixes the bits of one output
// element in the m1 kernel is only: the K slice per k_tid (KS, chosen from nrows exactly as m1 does), the
// VL-wide accumulator lanes (VL 128), the step sequence (ITERS x VL, then 128/64/32 remainders), the
// per-lane `acc += w * x` with w = float(q) * scale per 32-block, reduce<float> over the VL lanes, and the
// k-ordered SLM sum. All of these are kept; what changes is only the thread work assignment (RPTM rows of
// weights per thread instead of RPT, which only groups independent rows) and MJ input rows per thread
// sharing one weight load + dequant. The device TUs build with -ffp-contract=off and no reassociation
// (build.rs deterministic_fp_args), so no fma or reordering is introduced; this does NOT by itself make two
// separately compiled instances bit-equal (m1's RPT=1 and RPT=4 instances differ by ~1 ulp, measured on PTL,
// see laiath_q8_0_matvec_decode_m_soa). The m-row contract is held by the per-row bitwise test against the
// RPT=4 m1 instance (pytorch_reference_test test_q8_0_matvec_decode_m_soa_rows_bitwise_vs_m1), not by source
// identity alone.
// Grid: (row groups) x (m chunks of MJ), the chunk index fastest so the chunks of one row group run
// together and share the weight lines in cache. A last partial chunk clamps its input row to m-1 for
// loads and never stores those rows.

// One W-wide step for RPTM weight rows x MJ input rows. Accumulator of (input jj, weight row r) is at
// acc[(jj*RPTM + r)*AW .. + W). w is computed exactly as in rpt_step.
template <int W, int RPTM, int MJ, int AW, int NCOLS, bool SA2>
ESIMD_INLINE void mrow_step(simd<float, MJ * RPTM * AW>& acc, const float* in, const int (&ioff)[MJ],
                            const int8_t* qp, const sycl::half* sp) {
    constexpr int NB = NCOLS / QK8_0;
    simd<int8_t, RPTM * W> qv;
    simd<sycl::half, RPTM * (W / 32)> sh;
#pragma unroll
    for (int r = 0; r < RPTM; r++) {
        qv.template select<W, 1>(r * W) = block_load<int8_t, W>(qp + (size_t)r * NCOLS);
        if constexpr (W == 32) {
            sh[r] = sp[(size_t)r * NB];
        } else if constexpr (SA2) {
            sh.template select<W / 32, 1>(r * (W / 32)) =
                block_load<sycl::half, W / 32>(sp + (size_t)r * NB, properties{alignment<2>});
        } else {
            sh.template select<W / 32, 1>(r * (W / 32)) =
                block_load<sycl::half, W / 32>(sp + (size_t)r * NB);
        }
    }
    const simd<float, RPTM * (W / 32)> sf = sh;
    simd<float, RPTM * W> wall;
#pragma unroll
    for (int r = 0; r < RPTM; r++) {
        simd<float, W> w = convert<float>(qv.template select<W, 1>(r * W).read());
#pragma unroll
        for (int b = 0; b < W / 32; b++) {
            const float s = sf[r * (W / 32) + b];
            w.template select<32, 1>(b * 32) = w.template select<32, 1>(b * 32) * s;
        }
        wall.template select<W, 1>(r * W) = w;
    }
#pragma unroll
    for (int jj = 0; jj < MJ; jj++) {
        const simd<float, W> in_f = load_in<W>(in + ioff[jj]);
#pragma unroll
        for (int r = 0; r < RPTM; r++) {
            const simd<float, W> w = wall.template select<W, 1>(r * W);
            acc.template select<W, 1>((jj * RPTM + r) * AW) += w * in_f;
        }
    }
}

template <int NCOLS, int ROWS, int KS, int VLW, int RPTM, int MJ>
static void submit_m(sycl::queue& queue, const sycl::half* scales, const int8_t* values,
                     const float* input, float* output, int nrows, int m)
{
    constexpr int NB = NCOLS / QK8_0;
    static_assert(NCOLS % QK8_0 == 0, "ncols must be whole blocks");
    static_assert(NB % KS == 0, "K split must divide blocks per row");
    static_assert(VLW % 64 == 0 || VLW == 32, "VL must be 32 or a multiple of 64");
    static_assert(RPTM == 1 || RPTM == 2 || RPTM == 4, "RPTM in {1,2,4}");
    static_assert(MJ == 2 || MJ == 4, "MJ in {2,4}");
    static_assert(KS <= 8, "K split <= 8");
    constexpr int KPT = NCOLS / KS;
    constexpr int ITERS = KPT / VLW;
    constexpr int REM = KPT % VLW;
    constexpr int R128 = (VLW > 128) ? REM / 128 : 0;
    constexpr int REM2 = (VLW > 128) ? REM % 128 : REM;
    constexpr int R64 = REM2 / 64;
    constexpr int R32 = (REM2 % 64) / 32;
    constexpr int KS_PAD = KsPad<KS>::v;
    constexpr int NP = MJ * RPTM;                    // partials per thread
    constexpr int SLOT = NP < 4 ? 4 : NP;            // floats per thread slot (16 or 32 B)
    static_assert(NP == 4 || NP == 8 || NP == 2, "partials per thread");
    constexpr int LOCAL = ROWS * KS;
    constexpr int WG_ROWS = ROWS * RPTM;
    constexpr bool SA2 = ((NB / KS) % 2) != 0;
    static_assert(LOCAL <= 64, "WG must fit one Xe core's thread slots");
    static_assert(MJ * RPTM * VLW <= 1024, "accumulators <= 64 GRF");

    const int nchunk = (m + MJ - 1) / MJ;
    const int num_groups = ((nrows + WG_ROWS - 1) / WG_ROWS) * nchunk;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>((size_t)num_groups * LOCAL, LOCAL),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (KS > 1) {
                    slm_init(ROWS * KS_PAD * SLOT * (int)sizeof(float));
                }
                const int lid = (int)it.get_local_id(0);
                const int g = (int)it.get_group(0);
                const int rg = g / nchunk;
                const int c = g - rg * nchunk;
                const int row_tid = lid / KS;
                const int k_tid = lid - row_tid * KS;
                const int n0 = (rg * ROWS + row_tid) * RPTM;
                const int nb0 = n0 + RPTM <= nrows ? n0 : (nrows - RPTM > 0 ? nrows - RPTM : 0);
                const int k0 = k_tid * KPT;
                const int j0 = c * MJ;

                int ioff[MJ];
#pragma unroll
                for (int jj = 0; jj < MJ; jj++) {
                    const int j = j0 + jj < m ? j0 + jj : m - 1;   // clamped load row, never stored
                    ioff[jj] = j * NCOLS;
                }

                const int8_t* qp = values + (size_t)nb0 * NCOLS + k0;
                const sycl::half* sp = scales + (size_t)nb0 * NB + k0 / QK8_0;
                const float* ip = input + k0;

                simd<float, NP * VLW> acc = 0.0f;
#pragma unroll 1
                for (int i = 0; i < ITERS; i++)
                    mrow_step<VLW, RPTM, MJ, VLW, NCOLS, SA2>(acc, ip + i * VLW, ioff, qp + i * VLW,
                                                              sp + i * (VLW / QK8_0));
                int off = ITERS * VLW;
                if constexpr (R128 > 0) {
#pragma unroll
                    for (int i = 0; i < R128; i++) {
                        mrow_step<128, RPTM, MJ, VLW, NCOLS, SA2>(acc, ip + off, ioff, qp + off, sp + off / QK8_0);
                        off += 128;
                    }
                }
                if constexpr (R64 > 0) {
                    mrow_step<64, RPTM, MJ, VLW, NCOLS, SA2>(acc, ip + off, ioff, qp + off, sp + off / QK8_0);
                    off += 64;
                }
                if constexpr (R32 > 0) {
                    mrow_step<32, RPTM, MJ, VLW, NCOLS, SA2>(acc, ip + off, ioff, qp + off, sp + off / QK8_0);
                    off += 32;
                }
                simd<float, SLOT> part = 0.0f;
#pragma unroll
                for (int p = 0; p < NP; p++)
                    part[p] = reduce<float>(acc.template select<VLW, 1>(p * VLW).read(), std::plus<>());

                if constexpr (KS == 1) {
#pragma unroll
                    for (int jj = 0; jj < MJ; jj++) {
                        const int j = j0 + jj;
#pragma unroll
                        for (int r = 0; r < RPTM; r++) {
                            const int n = nb0 + r;
                            if (j < m && n >= n0 && n < nrows) output[(size_t)j * nrows + n] = part[jj * RPTM + r];
                        }
                    }
                } else {
                    slm_block_store<float, SLOT>(
                        (uint32_t)((row_tid * KS_PAD + k_tid) * SLOT * sizeof(float)), part);
                    barrier();
                    if (k_tid == 0) {
                        simd<float, KS_PAD * SLOT> pr = slm_block_load<float, KS_PAD * SLOT>(
                            (uint32_t)(row_tid * KS_PAD * SLOT * sizeof(float)));
#pragma unroll
                        for (int jj = 0; jj < MJ; jj++) {
                            const int j = j0 + jj;
#pragma unroll
                            for (int r = 0; r < RPTM; r++) {
                                const int p = jj * RPTM + r;
                                float s = pr[p];
#pragma unroll
                                for (int kk = 1; kk < KS; kk++) s += pr[kk * SLOT + p];  // fixed k order
                                const int n = nb0 + r;
                                if (j < m && n >= n0 && n < nrows) output[(size_t)j * nrows + n] = s;
                            }
                        }
                    }
                }
            });
    });
}

template <int NCOLS, int KS, int ROWS, int RPTM, int MJ>
static void launch_m(sycl::queue& q, const void* scales, const void* values,
                     const float* input, float* output, int nrows, int m) {
    // nrows >= RPT_SMALL (4) >= RPTM here: q8dm_m_entry sends nrows < 4 to the per-row m1 path.
    submit_m<NCOLS, ROWS, KS, VL, RPTM, MJ>(q, (const sycl::half*)scales, (const int8_t*)values,
                                            input, output, nrows, m);
}

template <int NCOLS, int RPTM4, int RPTM2, int ROWS_S, int ROWS_L>
static void dispatch_m_cfg(sycl::queue& q, const void* scales, const void* values,
                           const float* input, float* output, int nrows, int m) {
    // KS is chosen from nrows exactly as the m1 kernel does (it fixes the K slice, hence the bits).
    const bool small = nrows <= SMALL_ROWS_THRESHOLD;
    if (m == 2) {
        if (small) launch_m<NCOLS, KS_SMALL, ROWS_S, RPTM2, 2>(q, scales, values, input, output, nrows, m);
        else       launch_m<NCOLS, KS_LARGE, ROWS_L, RPTM2, 2>(q, scales, values, input, output, nrows, m);
    } else {
        if (small) launch_m<NCOLS, KS_SMALL, ROWS_S, RPTM4, 4>(q, scales, values, input, output, nrows, m);
        else       launch_m<NCOLS, KS_LARGE, ROWS_L, RPTM4, 4>(q, scales, values, input, output, nrows, m);
    }
}

// Routed thread work (PTL microbench, q8_0_decode_m_soa_bench): MJ 4 -> RPTM 2, MJ 2 (m == 2) -> RPTM 4;
// ROWS 1 (KS 4) / 8 (KS 1) as in m1. Measured against RPTM 1/2 and ROWS 2/16, 4/32: equal or faster on all
// four shapes, m 2..16.
template <int NCOLS>
static void dispatch_m(sycl::queue& q, const void* scales, const void* values,
                       const float* input, float* output, int nrows, int m) {
    dispatch_m_cfg<NCOLS, 2, 4, 1, 8>(q, scales, values, input, output, nrows, m);
}

}  // namespace q8dm1

static int q8dm_m_entry(const void* scales_base, const void* values_base, const float* input,
                        float* output, int nrows, int ncols, int m)
{
    if (nrows <= 0 || ncols <= 0 || (ncols % q8dm1::QK8_0) != 0 || m < 1 || m > 16) return -4;
    // nrows < RPT: m1 runs its RPT=1 instance there, a separately compiled kernel whose bits differ from the
    // RPT=4 instance by ~1 ulp (measured on PTL); the m-row kernels reproduce the RPT=4 instance only.
    static_assert(q8dm1::RPT_SMALL == 4 && q8dm1::RPT_LARGE == 4, "m-row bit contract assumes m1 RPT 4");
    if (m == 1 || nrows < q8dm1::RPT_SMALL || (ncols != 2304 && ncols != 3072)) {
        // Per-row m1 calls: the bitwise contract holds trivially.
        for (int j = 0; j < m; j++) {
            const int rc = laiath_q8_0_matvec_decode_m1_soa(scales_base, values_base, input + (size_t)j * ncols,
                                                            output + (size_t)j * nrows, nrows, ncols);
            if (rc != 0) return rc;
        }
        return 0;
    }
    try {
        auto& queue = get_queue();
        if (ncols == 2304)
            q8dm1::dispatch_m<2304>(queue, scales_base, values_base, input, output, nrows, m);
        else
            q8dm1::dispatch_m<3072>(queue, scales_base, values_base, input, output, nrows, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_matvec_decode_m_soa error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_matvec_decode_m_soa error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_matvec_decode_m_soa unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_q8_0_matvec_decode_m_soa(
    const void* scales_base,  // fp16[nrows * blocks_per_row]
    const void* values_base,  // int8[nrows * blocks_per_row * 32]
    const float* input,       // f32 [m][ncols]
    float* output,            // f32 [m][nrows]
    int nrows, int ncols, int m)
{
    return q8dm_m_entry(scales_base, values_base, input, output, nrows, ncols, m);
}

extern "C" LAIATH_API
int laiath_q8_0_matvec_decode_m1_soa(
    const void* scales_base,  // fp16[nrows * blocks_per_row]
    const void* values_base,  // int8[nrows * blocks_per_row * 32]
    const float* input,
    float* output,
    int nrows, int ncols)
{
    if (nrows <= 0 || ncols <= 0 || (ncols % q8dm1::QK8_0) != 0) return -4;
    if (ncols != 2304 && ncols != 3072) {
        return laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
            scales_base, values_base, input, output, nrows, ncols);
    }
    try {
        auto& queue = get_queue();
        if (ncols == 2304)
            q8dm1::dispatch_ncols<2304>(queue, scales_base, values_base, input, output, nrows);
        else
            q8dm1::dispatch_ncols<3072>(queue, scales_base, values_base, input, output, nrows);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_matvec_decode_m1_soa error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_matvec_decode_m1_soa error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_matvec_decode_m1_soa unknown foreign exception\n");
        return -3;
    }
}
