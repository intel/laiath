// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Inkling-2-mini NVFP4 chunked grouped GEMM, bf16 in / bf16 out, decode / verify shape class, for the
// LGRF (doubleGRF) DLL (task 12-08-inkling-2-mini-enable-s3-perf round 8, kernel_optimizer run
// s3p_r8_decode4k_moe_fp4_chunked_g6 node 9, config KSEG 2 / WHINT 2 / PERSIST 2048 / RPT 16 / MERGE 1 /
// FBT 8 / PREFILL_SOLO 1 / NT_FALLBACK 8, XPF 0; the off-by-default sweep switches are removed).
// New symbol:
//   laiath_moe_fp4_chunked_decode_bf16io_lgrf(chunks, num_chunks, weight_base, expert_stride, n_experts,
//                                             scale, input, output, nrows, ncols, dtype, in_rows)
// Same layout, contract and return codes as laiath_moe_fp4_chunked_prefill_bf16io
// (esimd_moe_fp4_chunked_prefill_bf16io.cpp, main DLL) and laiath_esimd_moe_fp4_chunked_bf16io
// (esimd_moe_batched.cpp, the exact-path reference), plus in_rows = grouped token rows of the call:
//   chunks i32 [num_chunks, 3] = (slot id, t0, nt); rows [t0, t0+nt)
//   weight: expert e row r at base + e*expert_stride + r*(ncols/64)*36 (NVFP4 dtype 40)
//   scale : nullable f32 [n_experts]; output row of expert e *= scale[e] after the K reduction
//   input bf16 [rows, ncols], output bf16 [rows, nrows]; slot id outside [0, n_experts) -> 0;
//   nt <= 0 writes nothing; returns -4 (nothing launched) on dtype != 40, ncols % 64 or nrows % 8.
// in_rows only picks the launch shape, never the result: in_rows <= 8*num_chunks (and nrows % 16 == 0)
// runs ONE launch where persistent walkers take the chunks with nt <= 8 as (chunk, 16 rows) items
// (K-segment weight bursts, weights = DPAS B operand) and the remaining ids run the node-0 body
// (8-row x 64-token tiles, verbatim copy of the prefill kernel) over the chunks with nt > 8;
// otherwise only the node-0 grid runs (grf_size<128>). The host sends decode / verify calls here
// (moe.rs, dequant::laiath_moe_fp4_chunked_bf16io_route) and prefill stays on the main-DLL symbol,
// which is faster there (measured: prefill_m512 1.06x slower in the doubleGRF build).
//
// Why the LGRF DLL: the fast walk needs 256 GRF (1.177x vs the prefill kernel at the decode focus,
// ~1.08x in a 128-GRF image). The B70 runs this DLL's spir64 JIT image, whose kernels keep their
// grf_size<256> property (the lnl/ptl AOT image is built with -doubleGRF).
//
// NUMERICS: every routed row x every output row over the full K range (no row, block or expert
// skipping), exact bf16 dequant (E2M1 x UE4M3), f32 accumulation in ascending (block, K16) order,
// scale after the K reduction, one bf16 round at the store; no split-K, no atomics, no SLM; each
// output element is written by exactly one work-item. Byte-identical to the reference entries
// (KO gate max_abs_err 0 on gate_up m=8, down m=8, rollback m=3, prefill_m512; R2R test
// r2r_inkling2_fp4_chunked_decode_lgrf).
#pragma clang fp reassociate(off) contract(off) reciprocal(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <exception>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

using namespace sycl::ext::intel::esimd;

namespace fp4cd {

static sycl::queue& get_queue_lgrf() {
    // No local device selection: the queue comes only from laiath_gpu_init; a null queue is fatal,
    // as in esimd_qwen4moe_moe_pf_v1_lgrf.cpp.
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LAIATH-LGRF-FP4CD] FATAL: main DLL active queue is null "
                             "(laiath_gpu_init not called)\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

using bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int FP4_QK = 64;              // elements per NVFP4 block
static constexpr int NVFP4_BLOCK_BYTES = 36;   // 4 UE4M3 scale bytes + 32 nibble bytes
static constexpr int FP4_TM = 16;              // tokens per DPAS m-tile (node-0 body)
static constexpr int ROWS = 8;                 // output rows per node-0 thread (one dpas A tile)
static constexpr int MT = 4;                   // m-tiles per token pass (ladder 4 -> 2 -> 1)
static constexpr int KSEG = 2;                 // fast path: K blocks per weight burst
static constexpr int RPI = 16;                 // fast path: output rows per item
static constexpr int NT_FAST = 8;              // fast path: largest chunk nt
static constexpr int PERSIST_THREADS = 2048;   // fast path: persistent walker count
static constexpr int FBT = 8;                  // merged launch: 8-row tiles per node-0 thread

// Per-16-element block scale UE4M3(sb) as fp16 (bit 7 ignored, 0x7F -> 0).
// Exact: every UE4M3 value is fp16-representable.
template<int N>
static inline simd<sycl::half, N> fp4_block_scale(simd<uint32_t, N> sb) {
    simd<uint32_t, N> e = (sb >> 3) & 0xF;
    simd<uint32_t, N> m = sb & 7;
    simd<uint32_t, N> nb = ((e + 120u) << 23) | (m << 20);
    simd<float, N> v = nb.template bit_cast_view<float>();
    simd<float, N> sub = convert<float>(m) * (1.0f / 512.0f);
    v.merge(sub, e == 0);
    v.merge(simd<float, N>(0.0f), sb == 0x7F);
    return convert<sycl::half>(v);
}

// ============================ node-0 body (verbatim prefill kernel) ==========
static inline simd<bf16, 128> fp4_dq_slice(simd<uint8_t, 64> q8, simd<sycl::half, 128> sv) {
    const simd<uint16_t, 64> s = convert<uint16_t>(q8);
    simd<uint16_t, 128> h;
    auto h2 = h.template bit_cast_view<uint16_t, 8, 16>();
    h2.template select<8, 1, 8, 1>(0, 0) =
        ((s & (uint16_t)0x07) << 9) | ((s & (uint16_t)0x08) << 12);
    h2.template select<8, 1, 8, 1>(0, 8) =
        ((s & (uint16_t)0x70) << 5) | ((s & (uint16_t)0x80) << 8);
    const simd<sycl::half, 128> hv = h.template bit_cast_view<sycl::half>();
    simd<sycl::half, 128> x = hv * simd<sycl::half, 128>(sycl::half(16384.0f));
    x = x * sv;
    return convert<bf16>(simd<float, 128>(x));
}

template<int MTP>
static inline void fp4_pass(const uint8_t* wt, uint32_t row_bytes, int bpr, bool bad, float s_out,
                            const uint16_t* input, uint16_t* output, uint32_t ncols, uint32_t nrows,
                            uint32_t n_base, uint32_t tok0, int rem) SYCL_ESIMD_FUNCTION
{
    namespace xesimd = sycl::ext::intel::experimental::esimd;
    constexpr int BB = NVFP4_BLOCK_BYTES;
    constexpr int MTOK = FP4_TM * MTP;

    simd<uint32_t, MTOK> lane(0u, 1u);
    lane.merge(simd<uint32_t, MTOK>((uint32_t)(rem - 1)), lane >= (uint32_t)rem);
    simd<uint32_t, MTOK> m_off = (lane + tok0) * (ncols * (uint32_t)sizeof(uint16_t));

    simd<float, MTP * 128> acc(0.0f);
    if (!bad) {
        const simd<uint32_t, ROWS> sc_off = simd<uint32_t, ROWS>(0u, 1u) * row_bytes;
        for (int b = 0; b < bpr; b++) {
            const uint8_t* bp = wt + (uint32_t)b * (uint32_t)BB;
            simd<uint32_t, ROWS * 8> qd;
            #pragma unroll
            for (int n = 0; n < ROWS; n++)
                qd.template select<8, 1>(8 * n) = block_load<uint32_t, 8>(
                    (const uint32_t*)(bp + (uint32_t)n * row_bytes + 4u),
                    properties{alignment<4>});
            simd<uint32_t, ROWS> sd = gather<uint32_t, ROWS>((const uint32_t*)bp, sc_off);
            const simd<uint32_t, ROWS * 4> sb = convert<uint32_t>(
                simd<uint8_t, ROWS * 4>(sd.template bit_cast_view<uint8_t>()));
            simd<sycl::half, ROWS * 4> s32 = fp4_block_scale<ROWS * 4>(sb);
            auto q2 = qd.template bit_cast_view<uint8_t, ROWS, 32>();
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const uint32_t k_off = (uint32_t)((b * FP4_QK + 16 * g) * sizeof(uint16_t));
                simd<uint32_t, MTP * FP4_TM * 8> b_raw;
                #pragma unroll
                for (int t = 0; t < MTP; t++) {
                    const simd<uint32_t, FP4_TM> offs = m_off.template select<FP4_TM, 1>(FP4_TM * t) + k_off;
                    b_raw.template select<FP4_TM * 8, 1>(t * FP4_TM * 8) =
                        xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                            xesimd::cache_hint::cached, xesimd::cache_hint::cached,
                            FP4_TM, uint32_t>(reinterpret_cast<const uint32_t*>(input), offs);
                }
                simd<bf16, MTP * FP4_TM * 16> b_all = b_raw.template bit_cast_view<bf16>();
                const simd<bf16, 128> a = fp4_dq_slice(
                    simd<uint8_t, 64>(q2.template select<8, 1, 8, 1>(0, 8 * g)),
                    simd<sycl::half, 128>(s32.template replicate_vs_w_hs<8, 4, 16, 0>(g)));
                #pragma unroll
                for (int t = 0; t < MTP; t++) {
                    acc.template select<128, 1>(t * 128) =
                        xmx::dpas<8, 8, float, float, bf16, bf16>(
                            simd<float, 128>(acc.template select<128, 1>(t * 128)),
                            simd<bf16, FP4_TM * 16>(b_all.template select<FP4_TM * 16, 1>(t * FP4_TM * 16)),
                            a);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MTP; t++) {
        simd<uint16_t, ROWS * FP4_TM> o;
        simd<bf16, 128> ob = convert<bf16>(acc.template select<128, 1>(t * 128) * s_out);
        o.template select<128, 1>(0) = ob.template bit_cast_view<uint16_t>();
        auto o2 = o.template bit_cast_view<uint16_t, ROWS, FP4_TM>();
        #pragma unroll
        for (int m = 0; m < FP4_TM; m++) {
            if (FP4_TM * t + m >= rem) break;
            const simd<uint16_t, ROWS> row = o2.template select<ROWS, 1, 1, 1>(0, m);
            block_store<uint16_t, ROWS>(
                output + (tok0 + (uint32_t)(FP4_TM * t + m)) * nrows + n_base, row);
        }
    }
}

// ============================ fast path (nt <= 8) ============================
// One work item = (chunk, 16 output rows). Weights are the DPAS B operand: lane n = output row,
// dword j = K pair (2j, 2j+1) of one K16 group; activations are the A operand, one token per row.
// A segment of KB blocks is 9*KB dwords per row: [scale_b0, qs_b0 x8, scale_b1, qs_b1 x8, ...].
// Weight hint: L1 streaming, L3 cached (KO WHINT 2).
template<int KB, int OFF, int CNT>
static inline void seg_gather(simd<uint32_t, KB * 144>& seg, const uint8_t* base,
                              const simd<uint32_t, 16>& roff) SYCL_ESIMD_FUNCTION
{
    namespace xesimd = sycl::ext::intel::experimental::esimd;
    if constexpr (CNT > 0) {
        constexpr int V = (CNT >= 8 ? 8 : (CNT >= 4 ? 4 : (CNT >= 3 ? 3 : (CNT >= 2 ? 2 : 1))));
        seg.template select<V * 16, 1>(OFF * 16) =
            xesimd::lsc_gather<uint32_t, V, xesimd::lsc_data_size::u32,
                xesimd::cache_hint::streaming, xesimd::cache_hint::cached,
                16, uint32_t>(reinterpret_cast<const uint32_t*>(base + OFF * 4), roff);
        seg_gather<KB, OFF + V, CNT - V>(seg, base, roff);
    }
}

// one K block for NB 16-row tiles sharing one A (activation) tile per K16.
// seg layout: tile nb, block bb at (nb*KB + bb)*144 dwords: [16 scale dwords, 8*16 qs dwords]
template<int RC, int NB, int KB>
static inline void compute_block(simd<float, NB * RC * 16>& acc, simd<uint32_t, NB * KB * 144>& seg,
                                 int bb, simd<uint32_t, RC * 32> act_raw) SYCL_ESIMD_FUNCTION
{
    simd<bf16, RC * 64> act = act_raw.template bit_cast_view<bf16>();
    simd<sycl::half, NB * 64> s64;
    #pragma unroll
    for (int nb = 0; nb < NB; nb++) {
        simd<uint32_t, 16> sloc = seg.template select<16, 1>((nb * KB + bb) * 144);
        simd<uint32_t, 64> sb = convert<uint32_t>(
            simd<uint8_t, 64>(sloc.template bit_cast_view<uint8_t>()));
        s64.template select<64, 1>(nb * 64) = fp4_block_scale<64>(sb);   // [n*4 + g]
    }
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        simd<bf16, RC * 16> A;
        #pragma unroll
        for (int r = 0; r < RC; r++)
            A.template select<16, 1>(r * 16) = act.template select<16, 1>(r * 64 + 16 * g);
        #pragma unroll
        for (int nb = 0; nb < NB; nb++) {
            // bytes of words 2g, 2g+1 -> VNNI B layout [j][n][p], k = 2j + p
            simd<uint32_t, 32> qw = seg.template select<32, 1>((nb * KB + bb) * 144 + 16 + 32 * g);
            simd<uint8_t, 128> qb = qw.template bit_cast_view<uint8_t>();
            simd<uint16_t, 128> s16;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int p = 0; p < 2; p++)
                {
                    simd<uint8_t, 16> tb = qb.template select<16, 4>((j >> 1) * 64 + 2 * (j & 1) + p);
                    s16.template select<16, 2>(j * 32 + p) = convert<uint16_t>(tb);
                }
            }
            simd<uint16_t, 256> h;
            h.template select<128, 1>(0) =
                ((s16 & (uint16_t)0x07) << 9) | ((s16 & (uint16_t)0x08) << 12);
            h.template select<128, 1>(128) =
                ((s16 & (uint16_t)0x70) << 5) | ((s16 & (uint16_t)0x80) << 8);
            simd<sycl::half, 16> sgh = s64.template select<16, 4>(nb * 64 + g);
            simd<uint16_t, 16> sg = sgh.template bit_cast_view<uint16_t>();
            simd<uint32_t, 16> sg32 = convert<uint32_t>(sg);
            simd<uint32_t, 16> pair = sg32 | (sg32 << 16);
            simd<uint32_t, 128> prep = pair.template replicate<8>();
            simd<sycl::half, 256> sv = prep.template bit_cast_view<sycl::half>();
            simd<sycl::half, 256> x = h.template bit_cast_view<sycl::half>() *
                                      simd<sycl::half, 256>(sycl::half(16384.0f));
            x = x * sv;
            simd<bf16, 256> Bw = convert<bf16>(simd<float, 256>(x));
            simd<float, RC * 16> a0 = acc.template select<RC * 16, 1>(nb * RC * 16);
            acc.template select<RC * 16, 1>(nb * RC * 16) =
                xmx::dpas<8, RC, float, float, bf16, bf16>(a0, Bw, A);
        }
    }
}

// per-block activation loads: one 128 B row segment per token (padded rows reload row nt-1)
template<int RC>
static inline simd<uint32_t, RC * 32> act_block(const uint8_t* const* ap, int b) SYCL_ESIMD_FUNCTION
{
    simd<uint32_t, RC * 32> act_raw;
    #pragma unroll
    for (int r = 0; r < RC; r++)
        act_raw.template select<32, 1>(r * 32) = block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(ap[r] + (uint32_t)b * 128u),
            properties{alignment<16>});
    return act_raw;
}

template<int RC, int NB, int KB>
static inline void compute_seg(simd<float, NB * RC * 16>& acc, simd<uint32_t, NB * KB * 144>& seg,
                               const uint8_t* const* ap, int b0) SYCL_ESIMD_FUNCTION
{
    #pragma unroll
    for (int bb = 0; bb < KB; bb++)
        compute_block<RC, NB, KB>(acc, seg, bb, act_block<RC>(ap, b0 + bb));
}

// one 16-row tile (rows n_base .. n_base + 16) of one chunk, RC >= nt token rows
template<int RC>
static inline void fast_item(const uint8_t* wt, uint32_t row_bytes, int bpr, bool bad, float s_out,
                             const uint16_t* input, uint16_t* output, uint32_t ncols, uint32_t nrows,
                             uint32_t n_base, uint32_t tok0, int nt) SYCL_ESIMD_FUNCTION
{
    constexpr int NB = 1;
    constexpr int BB = NVFP4_BLOCK_BYTES;
    simd<float, NB * RC * 16> acc(0.0f);
    if (!bad) {
        const uint8_t* ap[RC];
        #pragma unroll
        for (int r = 0; r < RC; r++) {
            const uint32_t tr = tok0 + (uint32_t)(r < nt ? r : nt - 1);
            ap[r] = reinterpret_cast<const uint8_t*>(input) + (size_t)tr * ncols * sizeof(uint16_t);
        }
        const simd<uint32_t, 16> roff = simd<uint32_t, 16>(0u, 1u) * row_bytes;
        const int nseg = bpr / KSEG;
        simd<uint32_t, NB * KSEG * 144> qa;
        for (int s = 0; s < nseg; s++) {
            simd<uint32_t, KSEG * 144> t;
            seg_gather<KSEG, 0, KSEG * 9>(t, wt + (uint32_t)(s * KSEG) * (uint32_t)BB, roff);
            qa.template select<KSEG * 144, 1>(0) = t;
            compute_seg<RC, NB, KSEG>(acc, qa, ap, s * KSEG);
        }
        // tail blocks (bpr % KSEG), one block per step
        for (int b = nseg * KSEG; b < bpr; b++) {
            simd<uint32_t, NB * 144> q1;
            simd<uint32_t, 144> t;
            seg_gather<1, 0, 9>(t, wt + (uint32_t)b * (uint32_t)BB, roff);
            q1.template select<144, 1>(0) = t;
            compute_seg<RC, NB, 1>(acc, q1, ap, b);
        }
    }
    #pragma unroll
    for (int t = 0; t < RC; t++) {
        if (t < nt) {
            simd<bf16, 16> ob = convert<bf16>(acc.template select<16, 1>(t * 16) * s_out);
            block_store<uint16_t, 16>(output + (tok0 + (uint32_t)t) * nrows + n_base,
                                      ob.template bit_cast_view<uint16_t>());
        }
    }
}

static inline void fast_dispatch(const uint8_t* wt, uint32_t row_bytes, int bpr, bool bad, float s_out,
                                 const uint16_t* input, uint16_t* output, uint32_t ncols, uint32_t nrows,
                                 uint32_t n_base, uint32_t tok0, int nt) SYCL_ESIMD_FUNCTION
{
    if (nt <= 1)
        fast_item<1>(wt, row_bytes, bpr, bad, s_out, input, output, ncols, nrows, n_base, tok0, nt);
    else if (nt <= 2)
        fast_item<2>(wt, row_bytes, bpr, bad, s_out, input, output, ncols, nrows, n_base, tok0, nt);
    else if (nt <= 4)
        fast_item<4>(wt, row_bytes, bpr, bad, s_out, input, output, ncols, nrows, n_base, tok0, nt);
    else
        fast_item<8>(wt, row_bytes, bpr, bad, s_out, input, output, ncols, nrows, n_base, tok0, nt);
}

struct Args {
    const int* chunks; int num_chunks; const uint8_t* w_base; long long expert_stride; int n_experts;
    const float* scale; const uint16_t* input; uint16_t* output; int nrows; int ncols;
    int bpr; uint32_t row_bytes; int ntiles; bool has_scale;
};

// persistent fast walk: walker idx in [0, P) takes items w = idx, idx + P, ... of total
// (chunk, 16-row tile) items; chunks with nt <= 0 or nt > NT_FAST are skipped here.
static inline void fast_walk(const Args& a, int idx, int P, int nitem, int total) SYCL_ESIMD_FUNCTION
{
    for (int w = idx; w < total; w += P) {
        const int chunk = w / nitem;
        const int item = w - chunk * nitem;
        const int e  = a.chunks[chunk * 3 + 0];
        const int t0 = a.chunks[chunk * 3 + 1];
        const int nt = a.chunks[chunk * 3 + 2];
        if (nt <= 0 || nt > NT_FAST) continue;
        const bool bad = (e < 0 || e >= a.n_experts);
        const float s_out = (!bad && a.has_scale) ? a.scale[e] : 1.0f;
        const uint32_t n_base = (uint32_t)item * RPI;
        const uint8_t* wt = a.w_base + (long long)(bad ? 0 : e) * a.expert_stride
                          + (long long)n_base * a.row_bytes;
        fast_dispatch(wt, a.row_bytes, a.bpr, bad, s_out, a.input, a.output,
                      (uint32_t)a.ncols, (uint32_t)a.nrows, n_base, (uint32_t)t0, nt);
    }
}

// node-0 body for one (chunk, 8 rows); ntf = largest nt handled by the fast walk (0 = none)
static inline void fb_item(const Args& a, int chunk, int tile, int ntf) SYCL_ESIMD_FUNCTION
{
    const uint32_t n_base = (uint32_t)tile * ROWS;
    const int e  = a.chunks[chunk * 3 + 0];
    const int t0 = a.chunks[chunk * 3 + 1];
    const int nt = a.chunks[chunk * 3 + 2];
    if (nt <= ntf) return;   // nt <= 0 writes nothing; nt <= ntf handled by the fast walk
    const bool bad = (e < 0 || e >= a.n_experts);
    const float s_out = (!bad && a.has_scale) ? a.scale[e] : 1.0f;
    const uint8_t* wt = a.w_base + (long long)(bad ? 0 : e) * a.expert_stride
                      + (long long)n_base * a.row_bytes;
    int m0 = 0;
    while (m0 < nt) {
        const int rem = nt - m0;
        const int tiles = (rem + FP4_TM - 1) / FP4_TM;
        const uint32_t tok0 = (uint32_t)(t0 + m0);
        if (tiles >= 3) {
            fp4_pass<MT>(wt, a.row_bytes, a.bpr, bad, s_out, a.input, a.output,
                         (uint32_t)a.ncols, (uint32_t)a.nrows, n_base, tok0, rem);
            m0 += MT * FP4_TM;
            continue;
        }
        if (tiles >= 2) {
            fp4_pass<2>(wt, a.row_bytes, a.bpr, bad, s_out, a.input, a.output,
                        (uint32_t)a.ncols, (uint32_t)a.nrows, n_base, tok0, rem);
            m0 += 2 * FP4_TM;
            continue;
        }
        fp4_pass<1>(wt, a.row_bytes, a.bpr, bad, s_out, a.input, a.output,
                    (uint32_t)a.ncols, (uint32_t)a.nrows, n_base, tok0, rem);
        m0 += FP4_TM;
    }
}

// merged launch: node-0 thread f covers FBT consecutive 8-row tiles of chunk f / tpc
static inline void fb_multi(const Args& a, int f, int tpc, int ntf) SYCL_ESIMD_FUNCTION
{
    const int c = f / tpc;
    const int t = (f - c * tpc) * FBT;
    #pragma unroll 1
    for (int i = 0; i < FBT; i++)
        if (t + i < a.ntiles) fb_item(a, c, t + i, ntf);
}

static void submit(sycl::queue& q, const int* chunks, int num_chunks, const uint8_t* w_base,
                   long long expert_stride, int n_experts, const float* scale,
                   const uint16_t* input, uint16_t* output, int nrows, int ncols, int in_rows)
{
    namespace sexp = sycl::ext::oneapi::experimental;
    namespace iexp = sycl::ext::intel::experimental;
    Args a;
    a.chunks = chunks; a.num_chunks = num_chunks; a.w_base = w_base; a.expert_stride = expert_stride;
    a.n_experts = n_experts; a.scale = scale; a.input = input; a.output = output;
    a.nrows = nrows; a.ncols = ncols;
    a.bpr = ncols / FP4_QK;
    a.row_bytes = (uint32_t)a.bpr * NVFP4_BLOCK_BYTES;
    a.ntiles = nrows / ROWS;
    a.has_scale = (scale != nullptr);
    const bool fast_ok = (nrows % RPI == 0);

    // Launch shape only (the result is the same on both routes): with few grouped rows per chunk
    // (decode / verify) one 256-GRF launch runs the fast walk plus the nt > 8 chunks; otherwise
    // (prefill shape, or nrows % 16 != 0) only the node-0 grid runs, over every chunk.
    if (fast_ok && (long long)in_rows <= 8LL * num_chunks) {
        const int ntf = NT_FAST;
        const int nitem = nrows / RPI;
        const int total = num_chunks * nitem;
        const int P = total < PERSIST_THREADS ? total : PERSIST_THREADS;
        const int tpc = (a.ntiles + FBT - 1) / FBT;   // node-0 threads per chunk
        const int fbn = num_chunks * tpc;
        const size_t range = (size_t)P + (size_t)fbn;
        q.submit([&](sycl::handler& h) {
            // nd_range with local size 1 (as the other LGRF kernels): a plain range launch makes the
            // runtime pick a RoundedRangeKernel wrapper image for large ranges, which fails the IR
            // link on BMG (PROGRAM_LINK_FAILURE). Work-item -> gid mapping is unchanged.
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(range), sycl::range<1>(1)),
                           sexp::properties{iexp::grf_size<256>},
                           [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int gid = (int)it.get_global_id(0);
                if (gid < P) { fast_walk(a, gid, P, nitem, total); }
                else { fb_multi(a, gid - P, tpc, ntf); }
            });
        });
        return;
    }
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)num_chunks, (size_t)a.ntiles),
                                         sycl::range<2>(1, 1)),
                       sexp::properties{iexp::grf_size<128>},
                       [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            fb_item(a, (int)it.get_global_id(0), (int)it.get_global_id(1), 0);
        });
    });
}

}  // namespace fp4cd

extern "C" LAIATH_LGRF_API
int laiath_moe_fp4_chunked_decode_bf16io_lgrf(
    const void* chunks_i32, int num_chunks,
    const void* weight_base, long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols, int dtype, int in_rows)
{
    if (num_chunks <= 0 || nrows <= 0) return 0;
    if (dtype != 40 || ncols <= 0 || (ncols % fp4cd::FP4_QK) != 0 || (nrows % fp4cd::ROWS) != 0) return -4;
    try {
        auto& q = fp4cd::get_queue_lgrf();
        fp4cd::submit(q, (const int*)chunks_i32, num_chunks, (const uint8_t*)weight_base,
                      expert_stride, n_experts, scale, input, output, nrows, ncols, in_rows);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] moe_fp4_chunked_decode_bf16io error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] moe_fp4_chunked_decode_bf16io error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] moe_fp4_chunked_decode_bf16io unknown foreign exception\n");
        return -3;
    }
}
