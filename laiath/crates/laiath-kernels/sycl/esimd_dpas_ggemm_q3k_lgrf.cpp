// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// WP-PF1K (MiniCPM5 S1 perf, prefill round P2): Q3_K in-register-dequant DPAS
// grouped GEMM for MoE prefill. Two entries, one shared kernel template:
//   (a) laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf : out = silu(x·Gᵀ) * (x·Uᵀ)
//   (b) laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf           : out = x·Wᵀ
//
// Existing entry considered, why rejected:
//   * laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws*_lgrf (esimd_dpas_ggemm_q4k_lgrf.cpp):
//     SOA weight layout (d/dmin/scales/qs planes), host (eid,t0,nt) chunk list
//     capped at 256/512 rows per chunk, bf16-only output, no fused SwiGLU and no
//     Q3_K decode. MiniCPM5 experts are Q3_K in the GGUF AOS block layout (no
//     repack wanted) with a device expert_offset[] row map. Adding a Q3_K AOS
//     variant there would need a second dequant, a second I/O contract and a
//     second epilogue in a 1.8k-line file; a separate satellite TU keeps the
//     Q4_K kernels untouched. The WS frame (cooperative SLM dequant → barrier →
//     DPAS Usage 2 → barrier) is lifted from that file.
//   * laiath_esimd_moe_gate_up_swiglu_kq_aos_m
//     (esimd_moe_batched.cpp): GEMV-shaped (one FMA per weight per token, no
//     DPAS), re-streams every weight row per 8..32-token group. The Q3_K block
//     dequant math (kq3_block_fma) is lifted from there bit-for-bit.
//
// I/O contract (consumed by WP-PF1, moe_forward_minicpm5 prefill):
//   w*_base     : Q3_K expert tensors, GGUF AOS: expert e at base + e*stride
//                 (bytes), row n at + n*(K/256)*110, block b at + b*110.
//   expert_offset[n_experts+1] (device i32): rows [off[e], off[e+1]) of the
//                 expert-sorted activation belong to expert e. Values are
//                 clamped to [0, n_rows]; an empty range does no work.
//   input_bf16  : bf16 [n_rows, K] row-major (expert-sorted).
//   output      : [n_rows, N] row-major, f32 (out_bf16 = 0) or bf16 (out_bf16 = 1,
//                 gate_up only, RTE). For gate_up N is the intermediate size
//                 (gate and up tensors each have N rows).
//   Host checks: K % 512 == 0, N % 16 == 0 (gate_up) / N % 32 == 0 (down),
//                bases and strides 4-byte aligned, n_rows*K*2 and n_rows*N*4 < 2^32.
//
// Determinism: each output element is ONE thread's DPAS accumulator, walked over
// K in a fixed order (K step 512, ksub 0..31 inside). No atomics, no split-K,
// no cross-thread reduction. SLM holds only the dequantized weight panel
// (write → barrier → read → barrier). Run-to-run bit-identical.
//
// Tiling (doubleGRF, 256 GRF / thread):
//   WG = 8 threads, one WG per (expert e, panel p), p fastest (an expert's
//   activation rows stay L3-hot across its panels). A panel is 32 weight rows:
//   gate_up = 16 gate rows + 16 up rows (16 output cols), down = 32 output cols.
//   Per K step (512 = 2 Q3_K blocks): thread t dequantizes rows 4t..4t+3 (both
//   blocks, 220 B dword-aligned loads) into SLM [ksub][row][16] (32 KB), so one
//   DPAS a_tile (8 rows × 16 K) is one 256 B slm_block_load.
//   M: a pass covers 8 threads × 32 tokens = 256 rows; thread owns two 16-token
//   b_tiles (lsc_gather VNNI) → 4 a_tiles × 2 b_tiles = 8 DPAS per ksub,
//   acc = 8 × 128 f32 (64 GRF). down (K = 512) dequantizes once per WG.
//
// This file is in the LGRF satellite DLL — built with -doubleGRF (256 GRF).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

namespace esimd  = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;
using esimd::simd;
using esimd::block_load;
using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);


static sycl::queue* get_lgrf_queue_q3k_gemm() {
    // Re-fetch every call: laiath_gpu_shutdown()/init() may replace the queue.
    // No active queue -> nullptr (callers return -1); no device-selector fallback.
    return static_cast<sycl::queue*>(laiath_get_active_queue_ptr());
}

#ifndef Q3GG_PANEL_N
#define Q3GG_PANEL_N 16   // tunable: gate_up output columns per WG (16 = baseline, 32)
#endif

namespace q3kgg {

constexpr int QK       = 256;   // Q3_K block elements
constexpr int BB       = 110;   // Q3_K block bytes
constexpr int KSTEP    = 512;   // K per SLM step (2 blocks)
constexpr int NKS      = KSTEP / 16;      // 32 ksubs per step
constexpr int T        = 8;     // threads per WG
constexpr int WR       = 32;    // weight rows per WG panel
constexpr int RPT      = WR / T;          // 4 rows dequantized per thread
constexpr int MT       = 32;    // tokens per thread per pass
constexpr int MP       = T * MT;          // 256 rows per pass
constexpr int NDW      = 2 * BB / 4;      // 55 dwords per row per step
constexpr int ROWDW    = 56;              // padded GRF stride per row

// Load N dwords (4-byte aligned source) into dst[dofs, dofs+N) as LSC block
// loads of <= 64 dwords (same as kq3_load_dw_at in esimd_moe_batched.cpp).
template<int N, int M, int OFF = 0>
static inline void load_dw_at(simd<uint32_t, M>& dst, int dofs, const uint32_t* p) {
    if constexpr (OFF < N) {
        constexpr int REM = N - OFF;
        constexpr int C = REM >= 64 ? 64 : REM >= 32 ? 32 : REM >= 16 ? 16
                        : REM >= 8 ? 8 : REM >= 4 ? 4 : REM >= 2 ? 2 : 1;
        dst.template select<C, 1>(dofs + OFF) =
            block_load<uint32_t, C>(p + OFF, esimd::properties{esimd::alignment<4>});
        load_dw_at<N, M, OFF + C>(dst, dofs, p);
    }
}

// Dequantize the Q3_K block at byte offset o of wd into wt (ksub-major layout
// wt[(bi*16 + ks)*RPT*16 + rr*16 + kk]). Math identical to kq3_block_fma.
template<int M, int WTN>
static inline void deq_block(simd<uint32_t, M>& wd, int o, simd<bf16, WTN>& wt,
                             int bi, int rr, simd<uint16_t, 16> shift4, simd<float, 16> jf) {
    using namespace esimd;
    auto wb = wd.template bit_cast_view<uint8_t>();
    auto wh = wd.template bit_cast_view<uint16_t>();
    simd<uint16_t, 32> hm = wb.template select<32, 1>(o);
    simd<uint16_t, 64> qs = wb.template select<64, 1>(o + 32);
    simd<uint16_t, 8> s8 = wb.template select<8, 1>(o + 96);
    simd<uint16_t, 4> s4 = wb.template select<4, 1>(o + 104);
    simd<uint16_t, 16> lo;
    lo.template select<8, 1>(0) = s8 & 15;
    lo.template select<8, 1>(8) = s8 >> 4;
    simd<uint16_t, 16> h4 = s4.template replicate<4>();
    simd<int16_t, 16> sc = simd<int16_t, 16>(lo | (((h4 >> shift4) & 3) << 4));
    const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)wh[(o + 108) / 2]);
    simd<float, 16> dsc = (convert<float>(sc) - 32.0f) * d;
    simd<float, 16> se = dsc * jf;
    simd<float, 16> of = dsc * -4.0f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        const int hh = c >> 2, j = c & 3;
        const int sh = j + 2 - 4 * hh;
        simd<uint16_t, 32> lq = qs.template select<32, 1>(32 * hh) & (uint16_t)(3u << (2 * j));
        simd<uint16_t, 32> hb = (sh >= 0 ? simd<uint16_t, 32>(hm << sh)
                                         : simd<uint16_t, 32>(hm >> (-sh)))
                                & (uint16_t)(1u << (2 * j + 2));
        simd<float, 32> tf = convert<float>(simd<uint16_t, 32>(lq | hb));
        simd<float, 16> w0 = tf.template select<16, 1>(0) * (float)se[2 * c] + (float)of[2 * c];
        simd<float, 16> w1 = tf.template select<16, 1>(16) * (float)se[2 * c + 1] + (float)of[2 * c + 1];
        const int ks0 = bi * 16 + 2 * c;
        wt.template select<16, 1>((ks0) * RPT * 16 + rr * 16) = simd<bf16, 16>(w0);
        wt.template select<16, 1>((ks0 + 1) * RPT * 16 + rr * 16) = simd<bf16, 16>(w1);
    }
}

// Dequantize K step s of this thread's 4 rows -> SLM [ks][row][16]; rowbase = first panel row.
template<int WR>
static inline void dequant_step(const uint8_t* wrow, long long row_bytes, int s, int rowbase,
                                simd<uint16_t, 16> shift4, simd<float, 16> jf) {
    using namespace esimd;
    simd<uint32_t, RPT * ROWDW> wd;
    #pragma unroll
    for (int rr = 0; rr < RPT; rr++)
        load_dw_at<NDW>(wd, rr * ROWDW,
            (const uint32_t*)(wrow + (long long)rr * row_bytes + (long long)s * 2 * BB));
    simd<bf16, NKS * RPT * 16> wt;
    #pragma unroll
    for (int rr = 0; rr < RPT; rr++) {
        deq_block(wd, rr * ROWDW * 4, wt, 0, rr, shift4, jf);
        deq_block(wd, rr * ROWDW * 4 + BB, wt, 1, rr, shift4, jf);
    }
    #pragma unroll
    for (int ks = 0; ks < NKS; ks++)
        slm_block_store<bf16, RPT * 16>(
            (uint32_t)(((ks * WR + rowbase) * 16) * sizeof(bf16)),
            wt.template select<RPT * 16, 1>(ks * RPT * 16));
}

// Gather the activation B tile (16 tokens x 16 K, VNNI) for byte offset kb.
static inline simd<uint32_t, 8 * 16> gather_b(const uint32_t* inp, simd<uint32_t, 16> rb, uint32_t kb) {
    return xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
            xesimd::cache_hint::cached, xesimd::cache_hint::cached,
            16, uint32_t>(inp, rb + kb);
}

// One ksub (16 K) of DPAS for NQ a-tiles x (TWO ? 2 : 1) token tiles; the next ksub's B tiles are
// gathered (software prefetch) before the DPAS chain. The accumulation chain per output element
// is unchanged (ks ascending, one DPAS 8x8 bf16 per 16 K).
template<int WR, bool TWO>
static inline void kstep(simd<float, WR / 8 * 2 * 128>& acc, const uint32_t* inp,
                         simd<uint32_t, 16> rb0, simd<uint32_t, 16> rb1, uint32_t kbn, int ks,
                         simd<uint32_t, 8 * 16>& b0u, simd<uint32_t, 8 * 16>& b1u) {
    using namespace esimd;
    constexpr int NQ = WR / 8;
    simd<uint32_t, 8 * 16> n0u = gather_b(inp, rb0, kbn);
    simd<uint32_t, 8 * 16> n1u;
    if constexpr (TWO) n1u = gather_b(inp, rb1, kbn);
    simd<bf16, 16 * 16> b0 = b0u.template bit_cast_view<bf16>();
    simd<bf16, 16 * 16> b1 = b1u.template bit_cast_view<bf16>();
    #pragma unroll
    for (int qq = 0; qq < NQ; qq++) {
        simd<bf16, 8 * 16> a = slm_block_load<bf16, 8 * 16>(
            (uint32_t)(((ks * WR + 8 * qq) * 16) * sizeof(bf16)));
        acc.template select<128, 1>((qq * 2 + 0) * 128) =
            xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                simd<float, 128>(acc.template select<128, 1>((qq * 2 + 0) * 128)), b0, a);
        if constexpr (TWO)
            acc.template select<128, 1>((qq * 2 + 1) * 128) =
                xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                    simd<float, 128>(acc.template select<128, 1>((qq * 2 + 1) * 128)), b1, a);
    }
    b0u = n0u;
    if constexpr (TWO) b1u = n1u;
}

// GATE_UP: panel = NCOL gate rows then NCOL up rows (n0 = p*NCOL); output cols n0..n0+NCOL-1.
// !GATE_UP: panel rows 0..NCOL-1 = weight rows n0..n0+NCOL-1.
template<bool GATE_UP, int NCOL>
static void submit(sycl::queue& q, const uint8_t* wa, const uint8_t* wb_, long long stride_a,
                   long long stride_b, const int* off, int n_experts, const uint16_t* input,
                   void* output, int out_bf16, int n_rows, int N, int K)
{
    constexpr int WR = GATE_UP ? 2 * NCOL : NCOL;   // weight rows per WG panel
    static_assert(WR % 32 == 0 && NCOL % 8 == 0, "panel must be a multiple of 32 weight rows");
    constexpr int NG = WR / 32;                     // dequant groups (32 rows = 8 thr x 4 rows)
    constexpr int NQ = WR / 8;                      // a-tiles per ksub
    constexpr int SLMB = NKS * WR * 16 * 2;
    const int n_pan = N / NCOL;
    const int bpr = K / QK;
    const long long row_bytes = (long long)bpr * BB;
    const int n_steps = K / KSTEP;
    const size_t n_wgs = (size_t)n_experts * n_pan;
    sycl::nd_range<1> ndr(sycl::range<1>(n_wgs * T), sycl::range<1>(T));
    q.submit([&](sycl::handler& h) {
        h.parallel_for(ndr, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace esimd;
            slm_init<SLMB>();
            const int wg = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            const int e = wg / n_pan;
            const int p = wg - e * n_pan;
            int r0 = off[e];
            int r1 = off[e + 1];
            r0 = r0 < 0 ? 0 : (r0 > n_rows ? n_rows : r0);
            r1 = r1 < r0 ? r0 : (r1 > n_rows ? n_rows : r1);
            if (r1 <= r0) return;               // uniform per WG, before any barrier

            const int n0 = p * NCOL;
            const uint8_t* wrows[NG];
            if constexpr (GATE_UP && NG == 2) {
                wrows[0] = wa + (long long)e * stride_a + (long long)(n0 + 4 * lid) * row_bytes;
                wrows[1] = wb_ + (long long)e * stride_b + (long long)(n0 + 4 * lid) * row_bytes;
            } else if constexpr (GATE_UP) {
                wrows[0] = (lid < 4)
                    ? wa + (long long)e * stride_a + (long long)(n0 + 4 * lid) * row_bytes
                    : wb_ + (long long)e * stride_b + (long long)(n0 + 4 * (lid - 4)) * row_bytes;
            } else {
                wrows[0] = wa + (long long)e * stride_a + (long long)(n0 + 4 * lid) * row_bytes;
            }

            simd<uint16_t, 16> shift4;
            shift4.template select<4, 1>(0) = 0;
            shift4.template select<4, 1>(4) = 2;
            shift4.template select<4, 1>(8) = 4;
            shift4.template select<4, 1>(12) = 6;
            simd<float, 16> jf;
            #pragma unroll
            for (int g = 0; g < 16; g++) {
                const int j = (g >> 1) & 3;
                jf[g] = j == 0 ? 1.0f : j == 1 ? 0.25f : j == 2 ? 0.0625f : 0.015625f;
            }

            const bool resident = (n_steps == 1);
            if (resident) {
                #pragma unroll
                for (int g = 0; g < NG; g++)
                    dequant_step<WR>(wrows[g], row_bytes, 0, g * 32 + 4 * lid, shift4, jf);
                barrier();
            }

            const int n_pass = (r1 - r0 + MP - 1) / MP;
            for (int pass = 0; pass < n_pass; pass++) {
                const int tb = r0 + pass * MP + lid * MT;      // first token of this thread
                int nv = r1 - tb;
                nv = nv < 0 ? 0 : (nv > MT ? MT : nv);
                simd<uint32_t, 16> rb0, rb1;
                #pragma unroll
                for (int m = 0; m < 16; m++) {
                    int t0 = tb + m;       t0 = t0 < r1 ? t0 : r1 - 1;
                    int t1 = tb + 16 + m;  t1 = t1 < r1 ? t1 : r1 - 1;
                    rb0[m] = (uint32_t)t0 * (uint32_t)K * 2u;
                    rb1[m] = (uint32_t)t1 * (uint32_t)K * 2u;
                }
                simd<float, NQ * 2 * 128> acc(0.0f);   // [(q*2+h)*128 + ni*16 + mj]
                const uint32_t* inp = reinterpret_cast<const uint32_t*>(input);

                simd<uint32_t, 8 * 16> b0u, b1u;
                if (nv > 0) b0u = gather_b(inp, rb0, 0u);
                if (nv > 16) b1u = gather_b(inp, rb1, 0u);
                for (int s = 0; s < n_steps; s++) {
                    if (!resident) {
                        #pragma unroll
                        for (int g = 0; g < NG; g++)
                            dequant_step<WR>(wrows[g], row_bytes, s, g * 32 + 4 * lid, shift4, jf);
                        barrier();
                    }
                    const uint32_t kmax = (uint32_t)(K * 2 - 32);   // last ksub byte offset
                    if (nv > 16) {
                        #pragma unroll 4
                        for (int ks = 0; ks < NKS; ks++) {
                            const uint32_t kbn0 = (uint32_t)((s * KSTEP + (ks + 1) * 16) * 2); const uint32_t kbn = kbn0 < kmax ? kbn0 : kmax;
                            kstep<WR, true>(acc, inp, rb0, rb1, kbn, ks, b0u, b1u);
                        }
                    } else if (nv > 0) {
                        #pragma unroll 4
                        for (int ks = 0; ks < NKS; ks++) {
                            const uint32_t kbn0 = (uint32_t)((s * KSTEP + (ks + 1) * 16) * 2); const uint32_t kbn = kbn0 < kmax ? kbn0 : kmax;
                            kstep<WR, false>(acc, inp, rb0, rb1, kbn, ks, b0u, b1u);
                        }
                    }
                    if (!resident) barrier();   // SLM reuse fence (every thread, every step)
                }

                // ===== Epilogue: acc[ni*16+mj] = C[token mj, col ni] -> scatter rows =====
                #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    if (nv <= hh * 16) continue;
                    simd_mask<16> pred;
                    simd<uint32_t, 16> rowi;
                    #pragma unroll
                    for (int m = 0; m < 16; m++) {
                        const int t = tb + hh * 16 + m;
                        pred[m] = t < r1 ? 1 : 0;
                        rowi[m] = (uint32_t)(t < r1 ? t : r1 - 1);
                    }
                    constexpr int NQO = GATE_UP ? NCOL / 8 : 4;   // 8-col groups per panel
                    #pragma unroll
                    for (int qo = 0; qo < NQO; qo++) {
                        simd<float, 128> o;
                        if constexpr (GATE_UP) {
                            simd<float, 128> g = acc.template select<128, 1>((qo * 2 + hh) * 128);
                            simd<float, 128> u = acc.template select<128, 1>(((qo + NQO) * 2 + hh) * 128);
                            o = g / (1.0f + esimd::exp(-g)) * u;
                        } else {
                            o = acc.template select<128, 1>((qo * 2 + hh) * 128);
                        }
                        const uint32_t col = (uint32_t)(n0 + 8 * qo);
                        if (GATE_UP && out_bf16) {
                            simd<bf16, 128> ob = o;
                            simd<uint16_t, 128> ou = ob.template bit_cast_view<uint16_t>();
                            simd<uint32_t, 64> pk;
                            #pragma unroll
                            for (int e2 = 0; e2 < 4; e2++) {
                                simd<uint32_t, 16> lo16 = ou.template select<16, 1>((2 * e2) * 16);
                                simd<uint32_t, 16> hi16 = ou.template select<16, 1>((2 * e2 + 1) * 16);
                                pk.template select<16, 1>(e2 * 16) = lo16 | (hi16 << 16);
                            }
                            simd<uint32_t, 16> offs = (rowi * (uint32_t)N + col) * 2u;
                            xesimd::lsc_scatter<uint32_t, 4, xesimd::lsc_data_size::u32,
                                xesimd::cache_hint::write_back, xesimd::cache_hint::write_back,
                                16, uint32_t>(reinterpret_cast<uint32_t*>(output), offs, pk, pred);
                        } else {
                            simd<uint32_t, 16> offs = (rowi * (uint32_t)N + col) * 4u;
                            xesimd::lsc_scatter<uint32_t, 8, xesimd::lsc_data_size::u32,
                                xesimd::cache_hint::write_back, xesimd::cache_hint::write_back,
                                16, uint32_t>(reinterpret_cast<uint32_t*>(output), offs,
                                              o.template bit_cast_view<uint32_t>(), pred);
                        }
                    }
                }
            }
        });
    });
}

// ===================== gate_up occupancy-aware pair-panel path (round 2, node 3) =====================
// WG = 8 threads owns a PAIR of 16-column panels (32 output cols) of one expert. Per chunk of the
// expert's remaining rows r (WG-uniform):
//   r >  Q3GU_TAIL_THRESH : "big" pass = the baseline schedule: 256 rows x 1 panel, K step 512
//                           (panel A then panel B on the same rows).
//   r <= Q3GU_TAIL_THRESH : "tail" pass = 128 rows x 2 panels at once: thread lid -> panel lid>>2,
//                           token group lid&3 (32 tokens), K step 256 (one Q3_K block), both panels
//                           dequantised into the same 32 KB SLM buffer [ks 16][64 rows][16].
// The per-output accumulation (DPAS 8x8 bf16, 16-K ksubs ascending, same bf16 weights, same
// epilogue) is identical to the baseline; only the schedule changes.
#ifndef Q3GU_TAIL_THRESH
#define Q3GU_TAIL_THRESH 128   // 0 = baseline schedule (never uses the 2-panel tail pass)
#endif

#ifndef Q3GU_SPLIT
#define Q3GU_SPLIT 1   // 1: one WG per (expert, panel), tail pairs in the even WG; 0: one WG per panel pair
#endif

constexpr int GU_NCOL = 16;             // output columns per panel
constexpr int GU_PAIR = 2 * GU_NCOL;    // output columns per WG
constexpr int TBLK    = 28;             // dword window per row for one Q3_K block (112 B)
constexpr int TKS     = QK / 16;        // 16 ksubs per K-step-256

using Acc = simd<float, 4 * 2 * 128>;   // [(q*2+h)*128 + ni*16 + mj]
using BTile = simd<uint32_t, 8 * 16>;

// Dequantize ONE Q3_K block (index b, parity BP = b & 1) of this thread's 4 rows into the SLM tile
// [ks 16][64 rows][16]; rowbase = first SLM row. A block is 110 B: an even block is dword aligned
// (the 112 B window reads 2 B past the block, still inside the row because the last block of a
// row is odd), an odd block is read from 2 B before it.
template<int BP>
static inline void dequant_blk(const uint8_t* wrow, long long row_bytes, int b, int rowbase,
                               simd<uint16_t, 16> shift4, simd<float, 16> jf) {
    using namespace esimd;
    simd<uint32_t, RPT * TBLK> wd;
    #pragma unroll
    for (int rr = 0; rr < RPT; rr++)
        load_dw_at<TBLK>(wd, rr * TBLK,
            (const uint32_t*)(wrow + (long long)rr * row_bytes + (long long)b * BB - BP * 2));
    simd<bf16, TKS * RPT * 16> wt;
    #pragma unroll
    for (int rr = 0; rr < RPT; rr++)
        deq_block(wd, rr * TBLK * 4 + BP * 2, wt, 0, rr, shift4, jf);
    #pragma unroll
    for (int ks = 0; ks < TKS; ks++)
        slm_block_store<bf16, RPT * 16>(
            (uint32_t)(((ks * 64 + rowbase) * 16) * sizeof(bf16)),
            wt.template select<RPT * 16, 1>(ks * RPT * 16));
}

// One ksub of DPAS (4 a-tiles x (TWO ? 2 : 1) token tiles) with next-ksub B prefetch; SLM tile row
// stride WS rows, panel row offset rowoff. Same accumulation chain as q3kgg::kstep<32, TWO>.
template<int WS, bool TWO>
static inline void gu_kstep(Acc& acc, const uint32_t* inp, simd<uint32_t, 16> rb0,
                            simd<uint32_t, 16> rb1, uint32_t kbn, int ks, int rowoff,
                            BTile& b0u, BTile& b1u) {
    using namespace esimd;
    BTile n0u = gather_b(inp, rb0, kbn);
    BTile n1u;
    if constexpr (TWO) n1u = gather_b(inp, rb1, kbn);
    simd<bf16, 16 * 16> b0 = b0u.template bit_cast_view<bf16>();
    simd<bf16, 16 * 16> b1 = b1u.template bit_cast_view<bf16>();
    #pragma unroll
    for (int qq = 0; qq < 4; qq++) {
        simd<bf16, 8 * 16> a = slm_block_load<bf16, 8 * 16>(
            (uint32_t)(((ks * WS + rowoff + 8 * qq) * 16) * sizeof(bf16)));
        acc.template select<128, 1>((qq * 2 + 0) * 128) =
            xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                simd<float, 128>(acc.template select<128, 1>((qq * 2 + 0) * 128)), b0, a);
        if constexpr (TWO)
            acc.template select<128, 1>((qq * 2 + 1) * 128) =
                xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                    simd<float, 128>(acc.template select<128, 1>((qq * 2 + 1) * 128)), b1, a);
    }
    b0u = n0u;
    if constexpr (TWO) b1u = n1u;
}

// NKSUB ksubs starting at K element k0 (compile-time trip count), prefetching one ksub ahead.
template<int WS, int NKSUB>
static inline void gu_ksubs(Acc& acc, const uint32_t* inp, simd<uint32_t, 16> rb0,
                            simd<uint32_t, 16> rb1, int k0, int nv, uint32_t kmax, int rowoff,
                            BTile& b0u, BTile& b1u) {
    if (nv > 16) {
        #pragma unroll 4
        for (int ks = 0; ks < NKSUB; ks++) {
            const uint32_t kbn0 = (uint32_t)((k0 + (ks + 1) * 16) * 2);
            const uint32_t kbn = kbn0 < kmax ? kbn0 : kmax;
            gu_kstep<WS, true>(acc, inp, rb0, rb1, kbn, ks, rowoff, b0u, b1u);
        }
    } else if (nv > 0) {
        #pragma unroll 4
        for (int ks = 0; ks < NKSUB; ks++) {
            const uint32_t kbn0 = (uint32_t)((k0 + (ks + 1) * 16) * 2);
            const uint32_t kbn = kbn0 < kmax ? kbn0 : kmax;
            gu_kstep<WS, false>(acc, inp, rb0, rb1, kbn, ks, rowoff, b0u, b1u);
        }
    }
}

// Epilogue for 32 tokens (two 16-token halves) x one 16-column panel: SwiGLU, store bf16 or f32.
static inline void gu_epilogue(Acc& acc, int nv, int tb, int r1, int n0, int N,
                               int out_bf16, void* output) {
    using namespace esimd;
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        if (nv <= hh * 16) continue;
        simd_mask<16> pred;
        simd<uint32_t, 16> rowi;
        #pragma unroll
        for (int m = 0; m < 16; m++) {
            const int t = tb + hh * 16 + m;
            pred[m] = t < r1 ? 1 : 0;
            rowi[m] = (uint32_t)(t < r1 ? t : r1 - 1);
        }
        #pragma unroll
        for (int qo = 0; qo < 2; qo++) {
            simd<float, 128> g = acc.template select<128, 1>((qo * 2 + hh) * 128);
            simd<float, 128> u = acc.template select<128, 1>(((qo + 2) * 2 + hh) * 128);
            simd<float, 128> o = g / (1.0f + esimd::exp(-g)) * u;
            const uint32_t col = (uint32_t)(n0 + 8 * qo);
            if (out_bf16) {
                simd<bf16, 128> ob = o;
                simd<uint16_t, 128> ou = ob.template bit_cast_view<uint16_t>();
                simd<uint32_t, 64> pk;
                #pragma unroll
                for (int e2 = 0; e2 < 4; e2++) {
                    simd<uint32_t, 16> lo16 = ou.template select<16, 1>((2 * e2) * 16);
                    simd<uint32_t, 16> hi16 = ou.template select<16, 1>((2 * e2 + 1) * 16);
                    pk.template select<16, 1>(e2 * 16) = lo16 | (hi16 << 16);
                }
                simd<uint32_t, 16> offs = (rowi * (uint32_t)N + col) * 2u;
                xesimd::lsc_scatter<uint32_t, 4, xesimd::lsc_data_size::u32,
                    xesimd::cache_hint::write_back, xesimd::cache_hint::write_back,
                    16, uint32_t>(reinterpret_cast<uint32_t*>(output), offs, pk, pred);
            } else {
                simd<uint32_t, 16> offs = (rowi * (uint32_t)N + col) * 4u;
                xesimd::lsc_scatter<uint32_t, 8, xesimd::lsc_data_size::u32,
                    xesimd::cache_hint::write_back, xesimd::cache_hint::write_back,
                    16, uint32_t>(reinterpret_cast<uint32_t*>(output), offs,
                                  o.template bit_cast_view<uint32_t>(), pred);
            }
        }
    }
}

static inline void gu_token_rows(int tb, int r1, int K, simd<uint32_t, 16>& rb0,
                                 simd<uint32_t, 16>& rb1) {
    #pragma unroll
    for (int m = 0; m < 16; m++) {
        int t0 = tb + m;       t0 = t0 < r1 ? t0 : r1 - 1;
        int t1 = tb + 16 + m;  t1 = t1 < r1 ? t1 : r1 - 1;
        rb0[m] = (uint32_t)t0 * (uint32_t)K * 2u;
        rb1[m] = (uint32_t)t1 * (uint32_t)K * 2u;
    }
}

// "big" pass: 256 rows x one panel, K step 512 (the baseline schedule). tb = first token of thread.
static inline void gu_big_pass(const uint32_t* inp, int tb, int r1, int K, int n_steps, int lid,
                               const uint8_t* wr, long long row_bytes, int n0, int N,
                               int out_bf16, void* output,
                               simd<uint16_t, 16> shift4, simd<float, 16> jf) {
    using namespace esimd;
    int nv = r1 - tb;
    nv = nv < 0 ? 0 : (nv > MT ? MT : nv);
    simd<uint32_t, 16> rb0, rb1;
    gu_token_rows(tb, r1, K, rb0, rb1);
    Acc acc(0.0f);
    BTile b0u, b1u;
    if (nv > 0) b0u = gather_b(inp, rb0, 0u);
    if (nv > 16) b1u = gather_b(inp, rb1, 0u);
    const uint32_t kmax = (uint32_t)(K * 2 - 32);
    for (int s = 0; s < n_steps; s++) {
        dequant_step<32>(wr, row_bytes, s, 4 * lid, shift4, jf);
        barrier();
        gu_ksubs<32, NKS>(acc, inp, rb0, rb1, s * KSTEP, nv, kmax, 0, b0u, b1u);
        barrier();   // SLM reuse fence
    }
    gu_epilogue(acc, nv, tb, r1, n0, N, out_bf16, output);
}


// ===================== round 2 node 5: Usage-1 orientation for the big pass =====================
// Activations are the DPAS a operand (src2, M = tokens, K = 16) loaded with the non-transposed
// lsc_load_2d (full rows of the row-major activation matrix); the dequantised weights are the b
// operand (src1, K x N VNNI = u32[kp 8][n 16]), staged in SLM already VNNI-packed. acc is direct
// C[token m, col n]. Per output element the DPAS chain (K ascending, 16 K per DPAS, same bf16
// operand values) is the same as in Usage 2, only the register roles of the two matrices differ.
#ifndef Q3GU_U1
#define Q3GU_U1 1
#endif
#ifndef Q3GU_NOA
#define Q3GU_NOA 0         // 1 = no activation loads (timing experiment only)
#endif
#ifndef Q3GU_NOQ
#define Q3GU_NOQ 0         // 1 = skip the dequant (timing experiment only, output garbage)
#endif

using AccU = simd<float, 8 * 128>;   // [(qm*2+g)*128 + m*16 + n]

template<bool TWO> struct U1Tp {
    static constexpr int H = TWO ? 32 : 16;
    using Pay  = xesimd::config_2d_mem_access<uint16_t, 16, H, 2>;     // 2 ksubs (64 B line) per message
    using Tile = simd<uint16_t, 2 * H * 16>;                           // [blk 2][token H][16 k]
};

// Dequantise K step s of this thread's 4 rows and store VNNI-packed into SLM
// [ks 32][g 2][kp 8][n 16] u32. sc_off[l] (l = rr*8+kp) is the per-lane SLM byte offset at ks = 0.
static inline void dequant_step_u1(const uint8_t* wrow, long long row_bytes, int s,
                                   simd<uint32_t, 32> sc_off,
                                   simd<uint16_t, 16> shift4, simd<float, 16> jf) {
    using namespace esimd;
    simd<uint32_t, RPT * ROWDW> wd;
    #pragma unroll
    for (int rr = 0; rr < RPT; rr++)
        load_dw_at<NDW>(wd, rr * ROWDW,
            (const uint32_t*)(wrow + (long long)rr * row_bytes + (long long)s * 2 * BB));
    simd<bf16, NKS * RPT * 16> wt;
    #pragma unroll
    for (int rr = 0; rr < RPT; rr++) {
        deq_block(wd, rr * ROWDW * 4, wt, 0, rr, shift4, jf);
        deq_block(wd, rr * ROWDW * 4 + BB, wt, 1, rr, shift4, jf);
    }
    simd<uint32_t, NKS * RPT * 8> wu = wt.template bit_cast_view<uint32_t>();
    // one VS=4 scatter per ks: lane kp writes its 4 rows (n = 4*(lid&3)..+3) as 16 contiguous bytes;
    // wu[ks*32 + rr*8 + kp] is already the [rr][kp] SoA order of that message.
    const simd<uint32_t, 8> o8 = sc_off.template select<8, 1>(0);
    #pragma unroll 4
    for (int ks = 0; ks < NKS; ks++)
        slm_scatter<uint32_t, 32, 4>(o8 + (uint32_t)(ks * 1024), wu.template select<32, 1>(ks * 32));
}

template<bool TWO>
static inline typename U1Tp<TWO>::Tile u1_load(typename U1Tp<TWO>::Pay& p, int k) {
    p.set_x(k);
    return xesimd::lsc_load_2d<uint16_t, 16, U1Tp<TWO>::H, 2, false, false,
        xesimd::cache_hint::cached, xesimd::cache_hint::cached>(p);
}

// one ksub: a = tile sub-block j of the current pair, b tiles from SLM slot ks.
template<bool TWO>
static inline void u1_dpas(AccU& acc, typename U1Tp<TWO>::Tile& a, int j, int ks) {
    using namespace esimd;
    constexpr int NQM = TWO ? 4 : 2;
    constexpr int H = U1Tp<TWO>::H;
    simd<uint32_t, 128> b0u = slm_block_load<uint32_t, 128>((uint32_t)((ks * 2 + 0) * 512));
    simd<uint32_t, 128> b1u = slm_block_load<uint32_t, 128>((uint32_t)((ks * 2 + 1) * 512));
    simd<bf16, 256> b0 = b0u.template bit_cast_view<bf16>();
    simd<bf16, 256> b1 = b1u.template bit_cast_view<bf16>();
    #pragma unroll
    for (int qm = 0; qm < NQM; qm++) {
        simd<bf16, 128> av = a.template select<128, 1>(j * H * 16 + qm * 128).template bit_cast_view<bf16>();
        acc.template select<128, 1>((qm * 2 + 0) * 128) =
            xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                simd<float, 128>(acc.template select<128, 1>((qm * 2 + 0) * 128)), b0, av);
        acc.template select<128, 1>((qm * 2 + 1) * 128) =
            xmx_ns::dpas<8, 8, float, float, bf16, bf16>(
                simd<float, 128>(acc.template select<128, 1>((qm * 2 + 1) * 128)), b1, av);
    }
}

// 32 ksubs (one K step) starting at element k0; the next ksub pair is loaded while the current is consumed.
template<bool TWO>
static inline void u1_ksubs(AccU& acc, typename U1Tp<TWO>::Pay& pay,
                            int k0, int K, typename U1Tp<TWO>::Tile& a) {
    const int kmax = K - 32;
    #pragma unroll 2
    for (int pr = 0; pr < NKS / 2; pr++) {
        int kn = k0 + (pr + 1) * 32;  kn = kn < kmax ? kn : kmax;
        typename U1Tp<TWO>::Tile an = u1_load<TWO>(pay, kn);
        u1_dpas<TWO>(acc, a, 0, 2 * pr);
        u1_dpas<TWO>(acc, a, 1, 2 * pr + 1);
        a = an;
    }
}

static inline void u1_epilogue(AccU& acc, int nv, int tb, int r1, int n0, int N,
                               int out_bf16, void* output) {
    using namespace esimd;
    #pragma unroll
    for (int qm = 0; qm < 4; qm++) {
        if (nv <= qm * 8) continue;
        simd<float, 128> g = acc.template select<128, 1>((qm * 2 + 0) * 128);
        simd<float, 128> u = acc.template select<128, 1>((qm * 2 + 1) * 128);
        simd<float, 128> o = g / (1.0f + esimd::exp(-g)) * u;
        if (out_bf16) {
            simd<bf16, 128> ob = o;
            simd<uint32_t, 64> ou = ob.template bit_cast_view<uint32_t>();
            #pragma unroll
            for (int m = 0; m < 8; m++) {
                const int t = tb + qm * 8 + m;
                if (t < r1)
                    block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(output) +
                        ((size_t)t * (size_t)N + (size_t)n0) / 2, ou.template select<8, 1>(m * 8),
                        esimd::properties{esimd::alignment<4>});
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 8; m++) {
                const int t = tb + qm * 8 + m;
                if (t < r1)
                    block_store<float, 16>(reinterpret_cast<float*>(output) +
                        (size_t)t * (size_t)N + (size_t)n0, o.template select<16, 1>(m * 16),
                        esimd::properties{esimd::alignment<4>});
            }
        }
    }
}

template<bool TWO>
static inline void u1_pass_body(const uint32_t* inp, int tb, int r1, int K, int n_steps, int lid,
                                const uint8_t* wr, long long row_bytes, int n0, int N,
                                int out_bf16, void* output, int nv,
                                simd<uint16_t, 16> shift4, simd<float, 16> jf,
                                simd<uint32_t, 32> sc_off) {
    using namespace esimd;
    const uint32_t pitch_b = (uint32_t)K * 2u - 1u;
    typename U1Tp<TWO>::Pay pay(const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(inp)),
                                pitch_b, (uint32_t)r1 - 1u, pitch_b, 0, tb);
    AccU acc(0.0f);
    typename U1Tp<TWO>::Tile a;
    if (nv > 0) a = u1_load<TWO>(pay, 0);
    for (int s = 0; s < n_steps; s++) {
        if (!Q3GU_NOQ) dequant_step_u1(wr, row_bytes, s, sc_off, shift4, jf);
        barrier();
        if (nv > 0) u1_ksubs<TWO>(acc, pay, s * KSTEP, K, a);
        barrier();   // SLM reuse fence
    }
    u1_epilogue(acc, nv, tb, r1, n0, N, out_bf16, output);
}

static inline void gu_big_pass_u1(const uint32_t* inp, int tb, int r1, int K, int n_steps, int lid,
                                  const uint8_t* wr, long long row_bytes, int n0, int N,
                                  int out_bf16, void* output,
                                  simd<uint16_t, 16> shift4, simd<float, 16> jf,
                                  simd<uint32_t, 32> sc_off) {
    int nv = r1 - tb;
    nv = nv < 0 ? 0 : (nv > MT ? MT : nv);
    if (nv > 16) u1_pass_body<true>(inp, tb, r1, K, n_steps, lid, wr, row_bytes, n0, N, out_bf16, output, nv, shift4, jf, sc_off);
    else         u1_pass_body<false>(inp, tb, r1, K, n_steps, lid, wr, row_bytes, n0, N, out_bf16, output, nv, shift4, jf, sc_off);
}

// One Q3_K block (K step 256) of the 2-panel tail pass.
template<int BP>
static inline void tail_blk(Acc& acc, const uint32_t* inp, simd<uint32_t, 16> rb0,
                            simd<uint32_t, 16> rb1, int nv, int lid, const uint8_t* wrA,
                            const uint8_t* wrB, long long row_bytes, int blk, uint32_t kmax,
                            simd<uint16_t, 16> shift4, simd<float, 16> jf,
                            BTile& b0u, BTile& b1u) {
    using namespace esimd;
    dequant_blk<BP>(wrA, row_bytes, blk, 4 * lid, shift4, jf);
    dequant_blk<BP>(wrB, row_bytes, blk, 32 + 4 * lid, shift4, jf);
    barrier();
    gu_ksubs<64, TKS>(acc, inp, rb0, rb1, blk * QK, nv, kmax, (lid >> 2) * 32, b0u, b1u);
    barrier();       // SLM reuse fence
}

// "tail" pass: 128 rows x both panels. Thread lid: panel lid>>2, 32 tokens at c0 + (lid&3)*32.
static inline void gu_tail_pass(const uint32_t* inp, int c0, int r1, int K, int n_steps, int lid,
                                const uint8_t* wrA, const uint8_t* wrB, long long row_bytes,
                                int n0A, int N, int out_bf16, void* output,
                                simd<uint16_t, 16> shift4, simd<float, 16> jf) {
    using namespace esimd;
    const int tb = c0 + (lid & 3) * MT;
    int nv = r1 - tb;
    nv = nv < 0 ? 0 : (nv > MT ? MT : nv);
    simd<uint32_t, 16> rb0, rb1;
    gu_token_rows(tb, r1, K, rb0, rb1);
    Acc acc(0.0f);
    BTile b0u, b1u;
    if (nv > 0) b0u = gather_b(inp, rb0, 0u);
    if (nv > 16) b1u = gather_b(inp, rb1, 0u);
    const uint32_t kmax = (uint32_t)(K * 2 - 32);
    for (int s = 0; s < n_steps; s++) {
        tail_blk<0>(acc, inp, rb0, rb1, nv, lid, wrA, wrB, row_bytes, 2 * s, kmax, shift4, jf, b0u, b1u);
        tail_blk<1>(acc, inp, rb0, rb1, nv, lid, wrA, wrB, row_bytes, 2 * s + 1, kmax, shift4, jf, b0u, b1u);
    }
    gu_epilogue(acc, nv, tb, r1, n0A + (lid >> 2) * GU_NCOL, N, out_bf16, output);
}

// gate_up only. N % 32 == 0 (checked by the caller); one WG per (expert, panel pair), pair fastest.
template<bool U1>
static void submit_gu(sycl::queue& q, const uint8_t* wa, const uint8_t* wb_, long long stride_a,
                      long long stride_b, const int* off, int n_experts, const uint16_t* input,
                      void* output, int out_bf16, int n_rows, int N, int K)
{
    constexpr int SLMB = 16 * 64 * 16 * 2;   // == NKS * 32 * 16 * 2 (32 KB)
    const int n_pp = Q3GU_SPLIT ? N / GU_NCOL : N / GU_PAIR;   // WGs per expert
    const int bpr = K / QK;
    const long long row_bytes = (long long)bpr * BB;
    const int n_steps = K / KSTEP;
    const size_t n_wgs = (size_t)n_experts * n_pp;
    sycl::nd_range<1> ndr(sycl::range<1>(n_wgs * T), sycl::range<1>(T));
    q.submit([&](sycl::handler& h) {
        h.parallel_for(ndr, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace esimd;
            slm_init<SLMB>();
            const int wg = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            const int e = wg / n_pp;
            const int pp = wg - e * n_pp;       // SPLIT: panel index; else panel-pair index
            int r0 = off[e];
            int r1 = off[e + 1];
            r0 = r0 < 0 ? 0 : (r0 > n_rows ? n_rows : r0);
            r1 = r1 < r0 ? r0 : (r1 > n_rows ? n_rows : r1);
            if (r1 <= r0) return;               // uniform per WG, before any barrier

            const int n0 = Q3GU_SPLIT ? pp * GU_NCOL : pp * GU_PAIR;
            const uint8_t* wrA = (lid < 4)
                ? wa + (long long)e * stride_a + (long long)(n0 + 4 * lid) * row_bytes
                : wb_ + (long long)e * stride_b + (long long)(n0 + 4 * (lid - 4)) * row_bytes;
            const uint8_t* wrB = wrA + 16 * row_bytes;

            simd<uint16_t, 16> shift4;
            shift4.template select<4, 1>(0) = 0;
            shift4.template select<4, 1>(4) = 2;
            shift4.template select<4, 1>(8) = 4;
            shift4.template select<4, 1>(12) = 6;
            simd<float, 16> jf;
            #pragma unroll
            for (int g = 0; g < 16; g++) {
                const int j = (g >> 1) & 3;
                jf[g] = j == 0 ? 1.0f : j == 1 ? 0.25f : j == 2 ? 0.0625f : 0.015625f;
            }
            const uint32_t* inp = reinterpret_cast<const uint32_t*>(input);

            int c0 = r0;
            if (Q3GU_SPLIT) {
                // one WG per (expert, 16-col panel): big chunks exactly as the baseline; the tail
                // chunks (<= Q3GU_TAIL_THRESH rows) of a panel pair run in the even WG as one
                // 128-row x 2-panel pass, the odd WG skips them (uniform, before any barrier there).
                simd<uint32_t, 32> sc_off;
                if constexpr (U1) {
                    #pragma unroll
                    for (int l = 0; l < 32; l++) {
                        const int rr = l >> 3, kp = l & 7;
                        sc_off[l] = (uint32_t)((((lid >> 2) * 8 + kp) * 16 + 4 * (lid & 3) + rr) * 4);
                    }
                }
                while (r1 - c0 > Q3GU_TAIL_THRESH) {
                    if constexpr (U1)
                        gu_big_pass_u1(inp, c0 + lid * MT, r1, K, n_steps, lid, wrA, row_bytes, n0, N,
                                       out_bf16, output, shift4, jf, sc_off);
                    else
                        gu_big_pass(inp, c0 + lid * MT, r1, K, n_steps, lid, wrA, row_bytes, n0, N,
                                    out_bf16, output, shift4, jf);
                    c0 += MP;
                }
                if ((pp & 1) == 0) {
                    while (c0 < r1) {
                        gu_tail_pass(inp, c0, r1, K, n_steps, lid, wrA, wrB, row_bytes, n0, N,
                                     out_bf16, output, shift4, jf);
                        c0 += 128;
                    }
                }
            } else {
                while (c0 < r1) {                    // WG-uniform
                    if (r1 - c0 > Q3GU_TAIL_THRESH) {
                        #pragma nounroll
                        for (int pn = 0; pn < 2; pn++)
                            gu_big_pass(inp, c0 + lid * MT, r1, K, n_steps, lid, wrA + pn * 16 * row_bytes,
                                        row_bytes, n0 + pn * GU_NCOL, N, out_bf16, output, shift4, jf);
                        c0 += MP;
                    } else {
                        gu_tail_pass(inp, c0, r1, K, n_steps, lid, wrA, wrB, row_bytes, n0, N,
                                     out_bf16, output, shift4, jf);
                        c0 += 128;
                    }
                }
            }
        });
    });
}

static int check_common(const char* name, const void* a, const void* b, long long sa, long long sb,
                        const int* off, const uint16_t* in, const void* out,
                        int n_experts, int n_rows, int N, int K, int ncol) {
    if (!a || !b || !off || !in || !out || n_experts <= 0 || n_rows < 0 || N <= 0 || K <= 0) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] bad args\n", name);
        return -4;
    }
    if ((K % KSTEP) != 0 || (N % ncol) != 0) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] unsupported shape N=%d K=%d (need K%%512==0, N%%%d==0)\n",
                     name, N, K, ncol);
        return -4;
    }
    if (((uintptr_t)a & 3) || ((uintptr_t)b & 3) || (sa & 3) || (sb & 3) ||
        ((uintptr_t)in & 3) || ((uintptr_t)out & 3)) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] weight/io pointers and strides must be 4-byte aligned\n", name);
        return -4;
    }
    if ((unsigned long long)n_rows * (unsigned long long)K * 2ull >= (1ull << 32) ||
        (unsigned long long)n_rows * (unsigned long long)N * 4ull >= (1ull << 32)) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] n_rows=%d too large for 32-bit offsets\n", name, n_rows);
        return -4;
    }
    return 0;
}

}  // namespace q3kgg

// (a) gate_up + SwiGLU. gate/up: Q3_K AOS [n_experts][N rows][K/256 blocks].
extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
    const void* gate_base, const void* up_base,
    long long gate_stride, long long up_stride,
    const int* expert_offset, int n_experts,
    const uint16_t* input_bf16, void* output, int out_bf16,
    int n_rows, int N, int K)
{
    const char* nm = "q3k_dpas_ggemm_gate_up";
    int rc = q3kgg::check_common(nm, gate_base, up_base, gate_stride, up_stride, expert_offset,
                                 input_bf16, output, n_experts, n_rows, N, K, Q3GG_PANEL_N);
    if (rc) return rc;
    if (n_rows == 0) return 0;
    try {
        sycl::queue* q = get_lgrf_queue_q3k_gemm();
        if (!q) return -1;
        if (Q3GG_PANEL_N == q3kgg::GU_NCOL && (N % q3kgg::GU_PAIR) == 0) {
            if (Q3GU_U1 && Q3GU_SPLIT && (((uintptr_t)input_bf16 & 63) == 0))
                q3kgg::submit_gu<true>(*q, (const uint8_t*)gate_base, (const uint8_t*)up_base,
                             gate_stride, up_stride, expert_offset, n_experts, input_bf16,
                             output, out_bf16 ? 1 : 0, n_rows, N, K);
            else
                q3kgg::submit_gu<false>(*q, (const uint8_t*)gate_base, (const uint8_t*)up_base,
                             gate_stride, up_stride, expert_offset, n_experts, input_bf16,
                             output, out_bf16 ? 1 : 0, n_rows, N, K);
        } else
            q3kgg::submit<true, Q3GG_PANEL_N>(*q, (const uint8_t*)gate_base, (const uint8_t*)up_base,
                            gate_stride, up_stride, expert_offset, n_experts, input_bf16,
                            output, out_bf16 ? 1 : 0, n_rows, N, K);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] error: %s\n", nm, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] error: %s\n", nm, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] unknown foreign exception\n", nm);
        return -3;
    }
}

// (b) down. w: Q3_K AOS [n_experts][N rows][K/256 blocks]; output f32 [n_rows, N].
extern "C" LAIATH_LGRF_API
int laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
    const void* w_base, long long stride,
    const int* expert_offset, int n_experts,
    const uint16_t* input_bf16, float* output,
    int n_rows, int N, int K)
{
    const char* nm = "q3k_dpas_ggemm_down";
    int rc = q3kgg::check_common(nm, w_base, w_base, stride, stride, expert_offset,
                                 input_bf16, output, n_experts, n_rows, N, K, 32);
    if (rc) return rc;
    if (n_rows == 0) return 0;
    try {
        sycl::queue* q = get_lgrf_queue_q3k_gemm();
        if (!q) return -1;
        q3kgg::submit<false, 32>(*q, (const uint8_t*)w_base, (const uint8_t*)w_base, stride, stride,
                             expert_offset, n_experts, input_bf16, output, 0, n_rows, N, K);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] error: %s\n", nm, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] error: %s\n", nm, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF %s] unknown foreign exception\n", nm);
        return -3;
    }
}
