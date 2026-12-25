// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BF16-weight (ggml type 30) dense matvec / GEMM with f32 activations.
//
// Task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md section 7 item K4
// (design doc: .trellis/tasks/11-10-qwen38-flash-next-iq2xs-s1-quality/kernels/K4-bf16.md).
//
// Targets (GGUF [ne0=K, ne1=N], weight row-major [N, K] bf16, raw file bytes):
//   hc down 320x10240, hc up 10240x320, hc inject 4x10240, indexer q 512x2560,
//   indexer k 128x2560, router ffn_gate_inp 512x2560, ple_key 10240x2560,
//   ple_value 2560x2560, ssm_alpha/beta 48x2560, ffn_gate_inp_shexp 1x2560,
//   output_hc down/up.  Every K is a multiple of 64.
//
// Numerics: activations are rounded f32 -> bf16 (RNE) before the dot product
// in BOTH entry points (ggml vec_dot_type for BF16 is BF16), so decode (#1)
// and prefill (#2) consume identical operands (V12 prefix consistency);
// fp32 accumulate, f32 output.
//
// Existing entry points considered (plan.md section 7 reuse rule):
//   - bf16_gdn_kernels.cpp: GDN-specific fused ops only, no general matvec.
//   - laiath_onednn_matmul_bf16_bt_f32in (onednn_ops.cpp): stages f32->bf16
//     by truncation (not RNE) and runs without set_deterministic, so its
//     split-K may reduce with atomics -> not run-to-run bit-exact.  Not used.
//   - laiath_onednn_matmul_bf16_batched_bt_det (onednn_ops.cpp:533): B is
//     [batch, N, K] = our weight layout with batch=1, deterministic.  Reused
//     for the m > 8 GEMM (#2) after an in-TU RNE staging kernel.
//   - The ESIMD decode GEMV here is new (S-211 pattern: K split across the
//     work-group, fp32 accumulate, fixed-order SLM reduction).
//
// Tiling of #1 (bf16w_mv<MT>): work-group = 16 work-items; G (runtime, power
// of two in [1,16]) work-items share one output row and split its K into G
// contiguous slices; a work-group covers 16/G rows.  Each work-item walks its
// slice in 64-element chunks: one 128-B weight block load (bf16 -> f32 by
// <<16), MT activation block loads (RNE-rounded to bf16 in registers), 4 x
// SIMD16 FMAs per token into MT x 16 fp32 accumulators.  Partials go to SLM;
// after one barrier the kg == 0 work-item sums the G partials in index
// order.  Deterministic: no atomics, fixed reduction order.
// Register budget (MT=8): X 32 GRF + acc 8 GRF + W 4 GRF + temps; 128-GRF mode.
//
// qwen4moe MTP batch, KB7 (task 12-10-qwen4-mtp-batch-ptl, kernel-debug-handoff.json): entry #1 is EXTENDED
// (plan.md s4 "Reuse before new entry": row-only kernel, the row count is already a parameter) from m <= 8 to
// 1 <= m <= BF16W_MV_ROWS_MAX (80) rows in ONE launch. m <= 8 keeps its MT = 1/2/4/8 instantiations and code,
// unchanged. m = 9..80 run the same template at MT = 16/32/48/64/80 (MT accumulators of 16 lanes in registers,
// MT = 80: 80 GRF): every work-item still loads each 64-element weight chunk ONCE and feeds it to all MT token
// rows, so the weights are read from memory once per launch for all m rows. Per token row the expressions are
// the MT <= 8 ones verbatim (same RNE activation round, same G = bf16w_pick_g(nrows, ncols) which does not
// depend on m, same chunk order, same 4-way select sum, same 16-lane reduce, same SLM reduction in g order;
// the SLM partials are only moved in 16-float pieces instead of one 8-float block), so output row r is
// bit-identical to the m = 1 / m <= 8 call on that row (tests/gpu_bf16w_matvec_rows_test.rs). A token lane
// past m loads row m - 1 and is never stored. One q.submit per call (LAIATH_COUNT_SUBMIT).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <atomic>
#include <functional>
#include <mutex>
#include <type_traits>
#include "ffi.h"
#include "exec_ctx.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

extern "C" int laiath_onednn_matmul_bf16_batched_bt_det(
    const void* a_bf16, const void* b_bf16, float* c,
    int batch, int M, int K, int N);

namespace {

constexpr int BF16W_CHUNK = 64;   // elements per inner step (128 B of weight)
constexpr int BF16W_WG = 16;      // work-items per work-group
constexpr int BF16W_MAX_MT = 8;   // max tokens of the pre-KB7 ESIMD path (and of #2's grain-0 ESIMD branch)
constexpr int BF16W_MV_ROWS_MAX = 80; // max tokens of entry #1 (KB7; = BATCH_ROWS_MAX, Rust BF16W_MATVEC_ROWS_MAX)
constexpr int BF16W_GEMM_MCHUNK = 512; // staged activation rows per oneDNN call

// Round-to-nearest-even f32 -> bf16 -> f32 (inputs are finite).
template <int N>
ESIMD_INLINE simd<float, N> bf16w_round(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}

template <int MT>
void bf16w_mv_launch(sycl::queue& q, const uint16_t* w, const float* x, float* y,
                     int m, int nrows, int ncols, int G)
{
    // Negative control target: MT must be a power of two <= BF16W_MAX_MT, or (KB7) a multiple of 16
    // <= BF16W_MV_ROWS_MAX.
    static_assert((MT > 0 && MT <= BF16W_MAX_MT && (MT & (MT - 1)) == 0) ||
                  (MT > BF16W_MAX_MT && MT <= BF16W_MV_ROWS_MAX && MT % 16 == 0),
                  "bf16w_mv: MT must be a power of two <= 8 or a multiple of 16 <= 80");
    // Per-work-item partial width (SLM slot) and the SLM move piece: MT <= 8 keeps the 8-float slot moved as one
    // block (pre-KB7 code); MT > 8 uses MT-float slots moved in 16-float pieces.
    constexpr int PW = MT < BF16W_MAX_MT ? BF16W_MAX_MT : MT;
    constexpr int PP = PW < 16 ? PW : 16;

    const int rows_per_wg = BF16W_WG / G;
    const int n_wg = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int kslice = ncols / G;
    const int nchunk = kslice / BF16W_CHUNK;

    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_wg * BF16W_WG, BF16W_WG),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<BF16W_WG * PW * sizeof(float)>();
            const int lid = (int)it.get_local_id(0);
            const int kg = lid % G;
            const int row = (int)it.get_group(0) * rows_per_wg + lid / G;
            const int rowc = row < nrows ? row : nrows - 1;   // clamp; never stored
            const size_t k0 = (size_t)kg * kslice;
            const uint16_t* wp = w + (size_t)rowc * ncols + k0;

            simd<float, MT * 16> acc = 0.0f;
#pragma unroll 1
            for (int c = 0; c < nchunk; ++c) {
                const size_t off = (size_t)c * BF16W_CHUNK;
                simd<uint16_t, BF16W_CHUNK> wr = block_load<uint16_t, BF16W_CHUNK>(wp + off);
                simd<uint32_t, BF16W_CHUNK> wu = convert<uint32_t>(wr) << 16;
                simd<float, BF16W_CHUNK> wf = wu.template bit_cast_view<float>();
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const int tt = t < m ? t : m - 1;   // clamp; never stored
                    simd<float, BF16W_CHUNK> xv = bf16w_round<BF16W_CHUNK>(
                        block_load<float, BF16W_CHUNK>(x + (size_t)tt * ncols + k0 + off));
                    simd<float, BF16W_CHUNK> p = wf * xv;
                    acc.template select<16, 1>(t * 16) +=
                        p.template select<16, 1>(0) + p.template select<16, 1>(16) +
                        p.template select<16, 1>(32) + p.template select<16, 1>(48);
                }
            }

            simd<float, PW> part = 0.0f;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                simd<float, 16> a = acc.template select<16, 1>(t * 16);
                part[t] = reduce<float>(a, std::plus<>());
            }

            if (G == 1) {
                if (row < nrows) {
#pragma unroll
                    for (int t = 0; t < MT; ++t)
                        if (t < m) y[(size_t)t * nrows + row] = part[t];
                }
                return;
            }
            // Every work-item reaches the barrier (clamped rows included).
#pragma unroll
            for (int p = 0; p < PW / PP; ++p)
                slm_block_store<float, PP>(
                    (uint32_t)((lid * PW + p * PP) * sizeof(float)),
                    part.template select<PP, 1>(p * PP));
            barrier();
            if (kg == 0 && row < nrows) {
                simd<float, PW> sum;
#pragma unroll
                for (int p = 0; p < PW / PP; ++p)
                    sum.template select<PP, 1>(p * PP) = slm_block_load<float, PP>(
                        (uint32_t)((lid * PW + p * PP) * sizeof(float)));
                for (int g = 1; g < G; ++g) {
#pragma unroll
                    for (int p = 0; p < PW / PP; ++p)
                        sum.template select<PP, 1>(p * PP) += slm_block_load<float, PP>(
                            (uint32_t)(((lid + g) * PW + p * PP) * sizeof(float)));
                }
#pragma unroll
                for (int t = 0; t < MT; ++t)
                    if (t < m) y[(size_t)t * nrows + row] = sum[t];
            }
        });
    });
}

// ---------------------------------------------------------------------------
// t207 perf round (task 12-11-qwen38-flash-iq2-mtp): bf16w_mvr<MT, RR>.
// Same per-row arithmetic as bf16w_mv<MT> (same G from bf16w_pick_g, same K
// slice per work-item, same 64-element chunk order, same per-chunk
// `acc += p0 + p1 + p2 + p3`, same reduce<float> of the 16 lanes, same
// in-order SLM sum of the G partials), so every output row is bit-identical
// to bf16w_mv<1> on that activation row (the AR decode body). What changes:
//   - one work-item owns RR output rows (row-group rg covers rows
//     wg*RPW + rg*RR + j, j < RR) and loads each activation chunk ONCE for
//     the RR rows (bf16w_mv re-loads x per row: x is MT x 256 B per 128 B of
//     weight, so at MT = 4 the L1 x traffic, not DRAM, bounded hc down/up at
//     376 GB/s);
//   - MT is the exact row count m (1..8, no clamped duplicate rows: m = 3
//     no longer pays a 4th activation row);
//   - the chunk loop is unrolled 2 (RR independent weight loads in flight).
// Register budget (MT=8, RR=4): x 32 GRF + acc 32 GRF + w 4 GRF; 128-GRF mode.
// SLM: 16 work-items x RR x 8 floats (2 KB at RR = 4).
// ---------------------------------------------------------------------------
template <int MT, int RR>
void bf16w_mvr_launch(sycl::queue& q, const uint16_t* w, const float* x, float* y,
                      int nrows, int ncols, int G)
{
    static_assert(MT >= 1 && MT <= BF16W_MAX_MT, "bf16w_mvr: MT must be in 1..8");
    static_assert(RR == 1 || RR == 2 || RR == 4, "bf16w_mvr: RR rows per work-item must be 1, 2 or 4");

    const int rgroups = BF16W_WG / G;          // row-groups per work-group
    const int rows_per_wg = rgroups * RR;
    const int n_wg = (nrows + rows_per_wg - 1) / rows_per_wg;
    const int kslice = ncols / G;
    const int nchunk = kslice / BF16W_CHUNK;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)n_wg * BF16W_WG, BF16W_WG),
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<BF16W_WG * RR * BF16W_MAX_MT * sizeof(float)>();
            const int lid = (int)it.get_local_id(0);
            const int kg = lid % G;
            const int row0 = (int)it.get_group(0) * rows_per_wg + (lid / G) * RR;
            const size_t k0 = (size_t)kg * kslice;
            const uint16_t* wp[RR];
#pragma unroll
            for (int j = 0; j < RR; ++j) {
                const int r = row0 + j;
                const int rc = r < nrows ? r : nrows - 1;   // clamp; never stored
                wp[j] = w + (size_t)rc * ncols + k0;
            }

            simd<float, RR * MT * 16> acc = 0.0f;
#pragma unroll 2
            for (int c = 0; c < nchunk; ++c) {
                const size_t off = (size_t)c * BF16W_CHUNK;
                simd<float, MT * BF16W_CHUNK> xv;
#pragma unroll
                for (int t = 0; t < MT; ++t)
                    xv.template select<BF16W_CHUNK, 1>(t * BF16W_CHUNK) = bf16w_round<BF16W_CHUNK>(
                        block_load<float, BF16W_CHUNK>(x + (size_t)t * ncols + k0 + off));
#pragma unroll
                for (int j = 0; j < RR; ++j) {
                    simd<uint16_t, BF16W_CHUNK> wr = block_load<uint16_t, BF16W_CHUNK>(wp[j] + off);
                    simd<uint32_t, BF16W_CHUNK> wu = convert<uint32_t>(wr) << 16;
                    simd<float, BF16W_CHUNK> wf = wu.template bit_cast_view<float>();
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        simd<float, BF16W_CHUNK> p = wf * xv.template select<BF16W_CHUNK, 1>(t * BF16W_CHUNK);
                        acc.template select<16, 1>((j * MT + t) * 16) +=
                            p.template select<16, 1>(0) + p.template select<16, 1>(16) +
                            p.template select<16, 1>(32) + p.template select<16, 1>(48);
                    }
                }
            }

            simd<float, RR * BF16W_MAX_MT> part = 0.0f;
#pragma unroll
            for (int j = 0; j < RR; ++j)
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    simd<float, 16> a = acc.template select<16, 1>((j * MT + t) * 16);
                    part[j * BF16W_MAX_MT + t] = reduce<float>(a, std::plus<>());
                }

            if (G == 1) {
#pragma unroll
                for (int j = 0; j < RR; ++j)
                    if (row0 + j < nrows) {
#pragma unroll
                        for (int t = 0; t < MT; ++t)
                            y[(size_t)t * nrows + row0 + j] = part[j * BF16W_MAX_MT + t];
                    }
                return;
            }
            // Every work-item reaches the barrier (clamped rows included).
            slm_block_store<float, RR * BF16W_MAX_MT>(
                (uint32_t)(lid * RR * BF16W_MAX_MT * sizeof(float)), part);
            barrier();
            if (kg == 0) {
                simd<float, RR * BF16W_MAX_MT> sum = slm_block_load<float, RR * BF16W_MAX_MT>(
                    (uint32_t)(lid * RR * BF16W_MAX_MT * sizeof(float)));
                for (int g = 1; g < G; ++g)
                    sum += slm_block_load<float, RR * BF16W_MAX_MT>(
                        (uint32_t)((lid + g) * RR * BF16W_MAX_MT * sizeof(float)));
#pragma unroll
                for (int j = 0; j < RR; ++j)
                    if (row0 + j < nrows) {
#pragma unroll
                        for (int t = 0; t < MT; ++t)
                            y[(size_t)t * nrows + row0 + j] = sum[j * BF16W_MAX_MT + t];
                    }
            }
        });
    });
}

#ifdef LAIATH_BF16W_NEGCTRL
// Negative-control build: compiling with -DLAIATH_BF16W_NEGCTRL must fail on
// the MT static_assert above (instantiates MT=3).
// It also fails on the bf16w_mvr static_asserts (MT = 9 and RR = 3).
template void bf16w_mv_launch<3>(sycl::queue&, const uint16_t*, const float*, float*,
                                 int, int, int, int);
template void bf16w_mvr_launch<9, 1>(sycl::queue&, const uint16_t*, const float*, float*, int, int, int);
template void bf16w_mvr_launch<3, 3>(sycl::queue&, const uint16_t*, const float*, float*, int, int, int);
#endif

// K-split factor: grow while the row count leaves the GPU under-filled and
// each slice stays >= 256 elements and a multiple of 64.
int bf16w_pick_g(int nrows, int ncols) {
    int G = 1;
    while (G < BF16W_WG && (long long)nrows * G < 8192 &&
           ncols % (2 * G * BF16W_CHUNK) == 0 && ncols / (2 * G) >= 256)
        G *= 2;
    return G;
}

int bf16w_mv_dispatch(const void* weight, const float* input, float* output,
                      int m, int nrows, int ncols)
{
    auto& q = get_queue();
    const int G = bf16w_pick_g(nrows, ncols);
    const uint16_t* w = (const uint16_t*)weight;
    // t207: LAIATH_BF16W_MV = auto (default, bf16w_mvr<m, 2>) | old (bf16w_mv<pow2(m)>), read per call so one
    // process can A/B both; every row is bit-identical either way (same G, same per-row arithmetic).
    const char* mode = std::getenv("LAIATH_BF16W_MV");
    const bool old = mode && std::strcmp(mode, "old") == 0;
    static std::atomic<bool> logged[2];
    if (!logged[old ? 0 : 1].exchange(true, std::memory_order_relaxed))
        std::fprintf(stderr, "[laiath] KERNEL-TIER op=bf16w_mv tier=%s\n", old ? "mv reason=env" : "mvr_rr2 reason=auto");
    if (!old && m <= BF16W_MAX_MT) {
        switch (m) {
            case 1: bf16w_mvr_launch<1, 2>(q, w, input, output, nrows, ncols, G); return 0;
            case 2: bf16w_mvr_launch<2, 2>(q, w, input, output, nrows, ncols, G); return 0;
            case 3: bf16w_mvr_launch<3, 2>(q, w, input, output, nrows, ncols, G); return 0;
            case 4: bf16w_mvr_launch<4, 2>(q, w, input, output, nrows, ncols, G); return 0;
            case 5: bf16w_mvr_launch<5, 2>(q, w, input, output, nrows, ncols, G); return 0;
            case 6: bf16w_mvr_launch<6, 2>(q, w, input, output, nrows, ncols, G); return 0;
            case 7: bf16w_mvr_launch<7, 2>(q, w, input, output, nrows, ncols, G); return 0;
            case 8: bf16w_mvr_launch<8, 2>(q, w, input, output, nrows, ncols, G); return 0;
            default: break;   // m = 9..80: the KB7 mv ladder below
        }
    }
    if (m == 1)       bf16w_mv_launch<1>(q, w, input, output, m, nrows, ncols, G);
    else if (m == 2)  bf16w_mv_launch<2>(q, w, input, output, m, nrows, ncols, G);
    else if (m <= 4)  bf16w_mv_launch<4>(q, w, input, output, m, nrows, ncols, G);
    else if (m <= 8)  bf16w_mv_launch<8>(q, w, input, output, m, nrows, ncols, G);
    // KB7: m = 9..80, one launch (row lanes in registers, weights read once).
    else if (m <= 16) bf16w_mv_launch<16>(q, w, input, output, m, nrows, ncols, G);
    else if (m <= 32) bf16w_mv_launch<32>(q, w, input, output, m, nrows, ncols, G);
    else if (m <= 48) bf16w_mv_launch<48>(q, w, input, output, m, nrows, ncols, G);
    else if (m <= 64) bf16w_mv_launch<64>(q, w, input, output, m, nrows, ncols, G);
    else              bf16w_mv_launch<80>(q, w, input, output, m, nrows, ncols, G);
    return 0;
}

// TU-private device scratch for the RNE-staged bf16 activations of #2.
// Multi-card (KD2b, S9; V09 fix): one instance for the single-card path (no context bound: exactly the old
// statics) and one copy per bound LaiathExecCtx (laiath_exec_ext, created on that card's thread at first use, freed
// with the context while its queue is alive and drained). The mutex only orders host submission; GPU execution of
// a staging kernel / GEMM runs after it is released, so a buffer shared by two cards' queues would be overwritten
// (or freed on grow) under the other card's in-flight GEMM. Per context, each card stages into memory of its own
// device, ordered by its own in-order queue.
struct Bf16wScratchState {
    std::mutex mu;
    uint16_t* p = nullptr;
    size_t elems = 0;
    void mc_release(LaiathExecCtx* c) {
        if (p) sycl::free(p, *c->ctx);
        p = nullptr;
        elems = 0;
    }
};
Bf16wScratchState g_bf16w_scratch_single;
inline Bf16wScratchState& bf16w_scr() {
    LaiathExecCtx* c = laiath_exec_tls_ctx;
    return c ? laiath_exec_ext<Bf16wScratchState>(c, &g_bf16w_scratch_single) : g_bf16w_scratch_single;
}

// Grow-only: a grow drains `q` (the caller's own queue, the only queue that uses `s`), frees the old block and
// allocates `need` elements on q's device. Caller holds s.mu. Null on allocation failure.
uint16_t* bf16w_scratch_locked(Bf16wScratchState& s, sycl::queue& q, size_t need) {
    if (need > s.elems) {
        if (s.p) {
            q.wait();
            sycl::free(s.p, q);
            s.p = nullptr;
            s.elems = 0;
        }
        s.p = sycl::malloc_device<uint16_t>(need, q);
        if (!s.p) return nullptr;
        s.elems = need;
    }
    return s.p;
}

// ---------------------------------------------------------------------------
// t549 (task 12-11-qwen38-flash-iq2-mtp): grain > 0 GEMM core = kernel_optimizer
// run ko-q4e-bf16w-r1 node 3 (serial-K fused f32-in DPAS GEMM, full-N WG tile).
// Core of laiath_bf16w_gemm_dpas_f32io (qwen4exp only); XT = uint16_t (input already
// RNE bf16) is kept in the template but has no caller.
//
//   y[i][n] = sum_k RNE_bf16(x[i][k]) * W[n][k]   (fp32 accumulate, f32 out)
//   W bf16 [N][K] row-major (read as u32 pairs), x [m][K] f32 or bf16, y [m][N] f32, all dense.
//
// Reduction order (KD-18 m-invariance + run-to-run determinism): output (r, n) is ONE
// serial chain of 16-wide DPAS steps over k = 0, 16, ..., K-16, acc starting at +0. Nothing
// in the chain depends on m, the call's start row, the row's position in its tile, the tile
// configuration (picked below from m / N / K only to fill the machine) or scheduling: no
// split-K, no atomics, no SLM, no barrier, no global scratch. Prefetches only move data.
// f32 input is rounded by the hardware f32 -> bf16 conversion (RNE; equals the software RNE
// formula of the staging kernels for finite inputs, checked by bf16w_kernel_test).
//
// Boundaries: every load / store is a 2D block op on a surface of exactly m x K (x), N x K
// (W) or m x N (y), so rows >= m, columns >= N and k >= K (the software-pipeline over-run
// load and the x prefetch PF_X steps ahead) are zero-filled / dropped by the hardware. For
// N % 16 != 0 the y tile is written with a masked scatter instead (the 2D store needs a
// pitch that is a multiple of 16 B). Contracts checked by bf16w_dpas_gemm (else -4):
// K % 64 == 0, K * 4 < 2^24, 1 <= m, N < 2^24, w / x 64 B aligned (2D surface bases),
// y 64 B aligned when N % 16 == 0, else 4 B.
//
// Register budget (TOK 16, OCT 32): acc 4 x 8 GRF + W 2 x 2 x 8 + x 2 x 2 x 8 = 96 GRF;
// default 128-GRF mode (the optimizer verified std GRF), so it lives in the main DLL.
// Compile-time constants from the optimizer sweep: PF_X 6, U 1, software pipelining on,
// PF_W off (every tested distance was slower), tiles <TOK, OCT, TTW, NTW> below.
// ---------------------------------------------------------------------------
namespace xesimd = sycl::ext::intel::experimental::esimd;
using bf16w_bf16 = sycl::ext::oneapi::bfloat16;
using bf16w_ch = xesimd::cache_hint;

constexpr int BF16W_DPAS_PF_X = 6;   // x L1 prefetch distance in 16-wide K steps

template <typename XT, int TOK, int OCT, int TTW, int NTW>
void bf16w_dpas_launch(sycl::queue& q, const uint32_t* w32, const XT* x, float* y,
                       int m, int N, int K)
{
    static_assert(std::is_same<XT, float>::value || std::is_same<XT, uint16_t>::value,
                  "bf16w_dpas: x is f32 or bf16 bits");
    static_assert(TOK % 8 == 0 && TOK >= 8 && TOK <= 32, "bf16w_dpas: TOK must be 8, 16, 24 or 32");
    static_assert(OCT % 16 == 0 && OCT >= 16, "bf16w_dpas: OCT must be a multiple of 16");
    static_assert(TTW >= 1 && NTW >= 1 && TTW * NTW <= 64, "bf16w_dpas: work-group of 1..64 threads");
    constexpr int NA = TOK / 8;    // 8-row A tiles per thread
    constexpr int NB = OCT / 16;   // 16-column B tiles per thread
    constexpr int S = 16;          // K elements per DPAS step
    const int ntt = (m + TOK - 1) / TOK;
    const int nnt = (N + OCT - 1) / OCT;
    const int gT = (ntt + TTW - 1) / TTW;
    const int gN = (nnt + NTW - 1) / NTW;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)gT * TTW, (size_t)gN * NTW), sycl::range<2>(TTW, NTW)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int tt = (int)it.get_global_id(0);
                const int nt = (int)it.get_global_id(1);
                if (tt >= ntt || nt >= nnt) return;   // no barrier in this kernel
                const int t0 = tt * TOK;
                const int n0 = nt * OCT;
                const uint32_t xw = (uint32_t)K * (uint32_t)sizeof(XT) - 1u;   // x row bytes - 1 (= pitch)
                const uint32_t xh = (uint32_t)m - 1u;
                const uint32_t ww = (uint32_t)K * 2u - 1u;                      // W row bytes - 1 (= pitch)
                const uint32_t wh = (uint32_t)N - 1u;

                xesimd::config_2d_mem_access<XT, 16, 8, 1> xp(x, xw, xh, xw, 0, t0);
                xesimd::config_2d_mem_access<uint32_t, 8, 16, 1> wp(w32, ww, wh, ww, 0, n0);

                simd<float, 128> acc[NA * NB];
#pragma unroll
                for (int i = 0; i < NA * NB; i++) acc[i] = 0.0f;

                // Software-pipelined K loop: stage i+1 loads are in flight while stage i is on XMX.
                // K % 32 == 0 (K % 64 == 0 checked), so the loop is whole; its last ldst reads at
                // k = K (outside the surface: zero-filled, never consumed).
                simd<uint32_t, 128> btA[NB], btB[NB];
                simd<XT, 128> xfA[NA], xfB[NA];
                auto ldst = [&](simd<uint32_t, 128> (&bt)[NB], simd<XT, 128> (&xf)[NA], int k)
                    SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
                    wp.set_x(k / 2);
#pragma unroll
                    for (int j = 0; j < NB; j++) {
                        wp.set_y(n0 + j * 16);
                        bt[j] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
                                                    bf16w_ch::cached, bf16w_ch::cached>(wp);
                    }
                    xp.set_x(k);
#pragma unroll
                    for (int a = 0; a < NA; a++) {
                        xp.set_y(t0 + a * 8);
                        xf[a] = xesimd::lsc_load_2d<XT, 16, 8, 1, false, false,
                                                    bf16w_ch::cached, bf16w_ch::cached>(xp);
                    }
                };
                auto cmp = [&](simd<uint32_t, 128> (&bt)[NB], simd<XT, 128> (&xf)[NA])
                    SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
#pragma unroll
                    for (int a = 0; a < NA; a++) {
                        simd<bf16w_bf16, 128> av;
                        if constexpr (std::is_same<XT, float>::value)
                            av = convert<bf16w_bf16>(xf[a]);              // hardware RNE
                        else
                            av = xf[a].template bit_cast_view<bf16w_bf16>();
#pragma unroll
                        for (int j = 0; j < NB; j++) {
                            simd<bf16w_bf16, 256> bv = bt[j].template bit_cast_view<bf16w_bf16>();
                            acc[a * NB + j] = xmx::dpas<8, 8, float, float, bf16w_bf16, bf16w_bf16>(
                                acc[a * NB + j], bv, av);
                        }
                    }
                };
                ldst(btA, xfA, 0);
#pragma unroll 1
                for (int k = 0; k < K; k += 2 * S) {
#pragma unroll
                    for (int u = 0; u < 2; u++)
                        xesimd::lsc_prefetch_2d<XT, 16, TOK, 1, bf16w_ch::cached, bf16w_ch::cached>(
                            x, xw, xh, xw, k + (BF16W_DPAS_PF_X + u) * S, t0);
                    ldst(btB, xfB, k + S);
                    cmp(btA, xfA);
                    ldst(btA, xfA, k + 2 * S);
                    cmp(btB, xfB);
                }

                if ((N & 15) == 0) {
                    const uint32_t yw = (uint32_t)N * 4u - 1u;
#pragma unroll
                    for (int a = 0; a < NA; a++)
#pragma unroll
                        for (int j = 0; j < NB; j++)
                            xesimd::lsc_store_2d<float, 16, 8, bf16w_ch::write_back, bf16w_ch::write_back>(
                                y, yw, xh, yw, n0 + j * 16, t0 + a * 8, acc[a * NB + j]);
                } else {
                    const simd<uint32_t, 16> lane(0u, 1u);
#pragma unroll
                    for (int a = 0; a < NA; a++)
#pragma unroll
                        for (int j = 0; j < NB; j++)
#pragma unroll
                            for (int r = 0; r < 8; r++) {
                                const int tok = t0 + a * 8 + r;
                                if (tok < m) {
                                    simd<uint32_t, 16> col = lane + (uint32_t)(n0 + j * 16);
                                    simd_mask<16> live = col < (uint32_t)N;
                                    simd<float, 16> v = acc[a * NB + j].template select<16, 1>(r * 16);
                                    scatter<float, 16>(y + (size_t)tok * (size_t)N, col * 4u, v, live);
                                }
                            }
                }
            });
    });
}

#ifdef LAIATH_BF16W_NEGCTRL
// Negative control: a non-multiple-of-8 TOK and a non-multiple-of-16 OCT must fail the
// bf16w_dpas static_asserts.
template void bf16w_dpas_launch<float, 12, 32, 4, 5>(sycl::queue&, const uint32_t*, const float*, float*, int, int, int);
template void bf16w_dpas_launch<uint16_t, 16, 24, 4, 5>(sycl::queue&, const uint32_t*, const uint16_t*, float*, int, int, int);
#endif

// Core of laiath_bf16w_gemm_dpas_f32io (x f32; qwen4exp only): internal linkage,
// not exported. laiath_bf16w_gemm_f32io and laiath_qwen4moe_bf16w_gemm_bf16in keep their base
// (oneDNN grain-tile) bodies and never reach this core.
// Tile configuration from the shape only (never changes a result bit, see above):
//   m <= 128 (verify, tails): <8, 16, 2, 4>; K >= 4096 (hc down): <16, 32, 2, 10>; N >= 8192 with
//   K < 1024 (hc up): <16, 32, 4, 10>; N >= 8192 (ple_key): <16, 32, 4, 4>; N >= 256 (ple_value,
//   indexer q): <16, 16, 4, 8>; else (ssm alpha/beta, indexer k): <16, 32, 4, 10>. The optimizer's
//   node-3 small-m and rest tiles (<8,32,4,5>, <16,32,4,10>) were re-swept at integration (t549):
//   tail m61 68.7 -> ~48 us, ple_value m8192 2.77 -> 2.03 ms, ple_key m2048 3.46 -> 3.05 ms.
// Returns 0, or -4 on a violated contract (nothing launched).
int bf16w_dpas_gemm(sycl::queue& q, const void* weight, const float* input, float* output,
                    int m, int nrows, int ncols)
{
    auto al = [](const void* p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; };
    if (weight == nullptr || input == nullptr || output == nullptr || m < 1 || m >= (1 << 24) ||
        nrows < 1 || nrows >= (1 << 24) || ncols < BF16W_CHUNK || (ncols % BF16W_CHUNK) != 0 ||
        (long long)ncols * 4 >= (1ll << 24) || !al(weight, 64) || !al(input, 64) ||
        !al(output, (nrows % 16) == 0 ? 64 : 4))
        return -4;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed))
        std::fprintf(stderr, "[laiath] KERNEL-TIER op=bf16w_gemm_grain tier=fast kernel=dpas_serialk_t549\n");
    const uint32_t* w32 = static_cast<const uint32_t*>(weight);
#define BF16W_DPAS(...) bf16w_dpas_launch<float, __VA_ARGS__>(q, w32, input, output, m, nrows, ncols)
    if (m <= 128)            BF16W_DPAS(8, 16, 2, 4);
    else if (ncols >= 4096)  BF16W_DPAS(16, 32, 2, 10);
    else if (nrows >= 8192 && ncols < 1024) BF16W_DPAS(16, 32, 4, 10);
    else if (nrows >= 8192)  BF16W_DPAS(16, 32, 4, 4);
    else if (nrows >= 256)   BF16W_DPAS(16, 16, 4, 8);
    else                     BF16W_DPAS(16, 32, 4, 10);
#undef BF16W_DPAS
    return 0;
}

// RNE f32 -> bf16 staging of n16 * 16 consecutive floats (same math as the
// grain-0 staging lambda in #2, which is left as it was).
void bf16w_stage_rne(sycl::queue& q, const float* xs, uint16_t* sc, size_t n16) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n16), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
            const size_t o = (size_t)i[0] * 16;
            simd<float, 16> v = block_load<float, 16>(xs + o);
            simd<uint32_t, 16> u = v.template bit_cast_view<uint32_t>();
            simd<uint32_t, 16> lsb = (u >> 16) & 1;
            u = (u + 0x7FFFu + lsb) >> 16;
            block_store<uint16_t, 16>(sc + o, convert<uint16_t>(u));
        });
    });
}

// KD-18 part B (C-GRAIN-ALL, plan.md s18.22/s18.23, DA-37): grain = G > 0.
// ONE oneDNN bt_det primitive keyed (1, G, K, N), whatever m is:
//   m >= G: tiles start at rows 0, G, 2G, ...; the last tile starts at m - G
//           and overlaps the previous one (same rows, same bits). Each tile
//           stages its own G input rows into scratch, then the GEMM writes
//           output rows [r0, r0 + G), all inside [0, m).
//   m <  G: one tile; rows [m, G) of the staged input are +0.0, the GEMM
//           writes a G-row f32 scratch tile and only m rows are copied out.
// Tile schedule = pgq_grain_execute (prefill_gemm_quant.cpp); staging is per
// tile so the scratch is G rows (not max(m, G) rows as in the pgq helper).
// No ESIMD m <= 8 branch: every m >= 1 takes the tiles.
// Scratch: [0, G*K) u16 staged input; [G*K, +2*G*N) u16 = G*N f32 tile (m < G
// only). G*K*2 bytes is a multiple of 128 because K % 64 == 0.
// In-order queue: the next tile's staging is ordered after this GEMM's reads.
// Caller holds s.mu (s = bf16w_scr() of the calling thread).
int bf16w_gemm_grain_locked(Bf16wScratchState& s, sycl::queue& q, const void* weight, const float* input,
                            float* output, int m, int nrows, int ncols, int G)
{
    // LAIATH_BF16W_GRAIN (A/B, prefill): replace the caller grain G by a larger tile (rows stay independent of m
    // for m >= the new G; one oneDNN primitive per (G, K, N)).
    static const int g_override = [] { const char* e = laiath_diag_getenv("LAIATH_BF16W_GRAIN"); return e ? std::atoi(e) : 0; }();
    if (g_override > 0) G = g_override;
    const bool pad = m < G;
    const size_t in_elems = (size_t)G * ncols;
    const size_t need = in_elems + (pad ? (size_t)G * nrows * 2 : 0);
    uint16_t* sc = bf16w_scratch_locked(s, q, need);
    if (!sc) return -1;
    if (pad) {
        float* tile = (float*)(sc + in_elems);
        bf16w_stage_rne(q, input, sc, (size_t)m * ncols / 16);
        q.memset(sc + (size_t)m * ncols, 0, (size_t)(G - m) * ncols * sizeof(uint16_t));
        const int rc = laiath_onednn_matmul_bf16_batched_bt_det(
            sc, weight, tile, 1, G, ncols, nrows);
        if (rc != 0) return rc;
        q.memcpy(output, tile, (size_t)m * nrows * sizeof(float));
        return 0;
    }
    const int tiles = (m + G - 1) / G;
    for (int t = 0; t < tiles; ++t) {
        const size_t r0 = (t == tiles - 1) ? (size_t)(m - G) : (size_t)t * G;
        bf16w_stage_rne(q, input + r0 * ncols, sc, in_elems / 16);
        const int rc = laiath_onednn_matmul_bf16_batched_bt_det(
            sc, weight, output + r0 * nrows, 1, G, ncols, nrows);
        if (rc != 0) return rc;
    }
    return 0;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Decode / small-batch matvec (QUANT_KERNELS row 30 `matvec`, m = 1).
//    output[m, nrows] (f32) = round_bf16(input[m, ncols]) x W^T (bf16 [nrows, ncols]).
//    Requires 1 <= m <= BF16W_MV_ROWS_MAX (80; KB7, was 8), nrows >= 1, ncols % 64 == 0; else -4.
//    One q.submit per call for every m; row r is bit-identical to the m = 1 call on that row.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_bf16w_matvec_f32io_m(const void* weight, const float* input, float* output,
                                int m, int nrows, int ncols)
{
    if (m < 1 || m > BF16W_MV_ROWS_MAX || nrows < 1 || ncols < BF16W_CHUNK ||
        (ncols % BF16W_CHUNK) != 0)
        return -4;
    try {
        return bf16w_mv_dispatch(weight, input, output, m, nrows, ncols);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16w matvec error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16w matvec error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] bf16w matvec unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// 2. Prefill / verify GEMM (quant_matvec_batched dtype-30 arm).
//    Same contract as #1 for any m >= 1 (m == 0 is a no-op).  m <= 8 runs #1;
//    otherwise activations are RNE-staged to bf16 in chunks of 512 rows and
//    multiplied by the deterministic oneDNN bf16 GEMM (B = W [N, K]).
//
//    KD-18 part B (C-GRAIN-ALL, DA-37): trailing `grain`, the same parameter
//    KD-16/KD-18 gave the oneDNN prefill entries (a parameter, not a new
//    entry, so the type keeps one staging path):
//      grain == 0: the body below, unchanged (m <= 8 ESIMD, else 512-row
//                  chunks whose primitive is keyed by the chunk rows).
//      grain == G > 0: bf16w_gemm_grain_locked, row output independent of m,
//                  of the call's start row and of the row's tile position.
//      grain < 0: -4.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_bf16w_gemm_f32io(const void* weight, const float* input, float* output,
                            int m, int nrows, int ncols, int grain)
{
    if (grain < 0) return -4;
    if (m < 0 || nrows < 1 || ncols < BF16W_CHUNK || (ncols % BF16W_CHUNK) != 0)
        return -4;
    if (m == 0) return 0;
    try {
        if (grain > 0) {
            auto& q = get_queue();
            Bf16wScratchState& s = bf16w_scr();
            std::lock_guard<std::mutex> lk(s.mu);
            return bf16w_gemm_grain_locked(s, q, weight, input, output, m, nrows, ncols, grain);
        }
        if (m <= BF16W_MAX_MT)
            return bf16w_mv_dispatch(weight, input, output, m, nrows, ncols);

        auto& q = get_queue();
        Bf16wScratchState& s = bf16w_scr();
        std::lock_guard<std::mutex> lk(s.mu);
        const int mc_max = m < BF16W_GEMM_MCHUNK ? m : BF16W_GEMM_MCHUNK;
        const size_t need = (size_t)mc_max * ncols;
        uint16_t* sc = bf16w_scratch_locked(s, q, need);
        if (!sc) return -1;
        for (int r0 = 0; r0 < m; r0 += BF16W_GEMM_MCHUNK) {
            const int mc = (m - r0) < BF16W_GEMM_MCHUNK ? (m - r0) : BF16W_GEMM_MCHUNK;
            const size_t n16 = (size_t)mc * ncols / 16;   // ncols % 64 == 0
            const float* xs = input + (size_t)r0 * ncols;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::range<1>(n16), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
                    const size_t o = (size_t)i[0] * 16;
                    simd<float, 16> v = block_load<float, 16>(xs + o);
                    simd<uint32_t, 16> u = v.template bit_cast_view<uint32_t>();
                    simd<uint32_t, 16> lsb = (u >> 16) & 1;
                    u = (u + 0x7FFFu + lsb) >> 16;
                    block_store<uint16_t, 16>(sc + o, convert<uint16_t>(u));
                });
            });
            // Same in-order queue: the GEMM sees the staged rows, and the next
            // chunk's staging is ordered after this GEMM's reads.
            const int rc = laiath_onednn_matmul_bf16_batched_bt_det(
                sc, weight, output + (size_t)r0 * nrows, 1, mc, ncols, nrows);
            if (rc != 0) return rc;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16w gemm error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16w gemm error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] bf16w gemm unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// 2b. laiath_bf16w_gemm_dpas_f32io (task 12-11-qwen38-flash-iq2-mtp):
//     qwen4exp-only bf16-weight GEMM on the t549 serial-K DPAS core (bf16w_dpas_gemm).
//     output[m, nrows] (f32) = RNE_bf16(input[m, ncols]) x W^T (bf16 [nrows, ncols]);
//     same math as PR1's grain > 0 path: row output independent of m, of the
//     call's start row and of the tile. -4 on m < 0, a null pointer, or the core's
//     contract (ncols % 64 == 0, ncols * 4 < 2^24, nrows < 2^24, weight / input
//     64 B aligned, output 64 B aligned when nrows % 16 == 0 else 4 B); m == 0 -> 0.
//     Reuse before new kernel/FFI: the existing entry laiath_bf16w_gemm_f32io
//     (grain > 0) was considered and rejected: the qwen4moe base
//     body for qwen4moe, and an extra flag would change the ABI of an existing
//     extern name.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_bf16w_gemm_dpas_f32io(const void* weight, const float* input, float* output,
                                 int m, int nrows, int ncols)
{
    if (m < 0 || weight == nullptr || input == nullptr || output == nullptr) return -4;
    if (m == 0) return 0;
    try {
        return bf16w_dpas_gemm(get_queue(), weight, input, output, m, nrows, ncols);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16w dpas gemm error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] bf16w dpas gemm error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] bf16w dpas gemm unknown foreign exception\n");
        return -3;
    }
}
