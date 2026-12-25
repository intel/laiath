// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) variant of esimd_qwen4moe_hc_mix_mrow.cpp: origin/main 0711a3d3b's file VERBATIM except for this header, the namespace
// renames (q4m_hc_mrow -> q4m_hc_mrow_dgpu) and the `_dgpu` suffix on every exported entry. The MTP batch branch re-tuned esimd_qwen4moe_hc_mix_mrow.cpp for the PTL iGPU; every other device keeps
// main's exact kernels through these symbols (the Rust wrappers pick them when `gpu::q4m_igpu_batch_kernels()` is
// false). Do not edit the body: regenerate from origin/main (0711a3d3b) if main's kernel changes.
// laiath_qwen4moe_hc_mix_mrow_q8_dgpu: qwen4moe hyper-connection mix steps A-E over m = 2..20 independent rows in ONE
// (m = 2..5: `launch<M>` below in one launch; m = 6..20: `launch_g`, those kernels over row groups of 2..4 rows)
// persistent launch that reads the Q8_0 SOA hc weights once for all rows (S2 perf round 3, hc track; the MTP
// verify chunk). Row t is, bit for bit, `laiath_qwen4moe_hc_mix_decode_q8` (esimd_qwen4moe_hc_mix_decode.cpp,
// fused path) on row t's res / block_out / inj_prev / scratch / mixed / inj_out: every per-row value goes through
// the same expressions in the same order as that kernel (residual combine, the per-chunk RMS partials and their
// reduce, rinv, bf16_rne(xn), the K-split W_down GEMV with ks = thread and the sequential 32-slice reduce, silu /
// bf16_rne, the inject dot product with the unrounded xn and its sequential 32-thread reduce, gate_one, sigmoid
// and the hc_pre collapse); only the partition of W_down rows / W_up columns over work-groups differs, which does
// not change any per-element operation order. Qwen4Moe only; new file, new symbol (the m = 1 AR kernel is not
// touched).
//
// Structure (FNWG = 64 work-groups of T = 32 threads, all co-resident, one grid barrier):
//   1. W_down values of the WG's FR rows (all, in registers), their fp16 scales (one gather), inject rows (WGs
//      grp < 4 when w_inject is set).
//   2. pass A: per thread chunks c = t, t + 32 of every row: res_new, per-chunk sum of squares -> SLM (row r in
//      lane r of a 16 B / 32 B slot). barrier.
//   3. pass B: rinv of every row (same 16-value reduce as the m = 1 kernel), res_new recomputed (same bits),
//      bf16_rne(xn) kept in registers as bf16 (exact), inject partials (unrounded xn) -> SLM.
//   4. K-split W_down GEMV, each dequantized weight chunk used for all m rows; partials -> SLM; barrier; lanes
//      t < FR reduce row t (32 slots, sequential) for all m rows at once (rows in lanes), silu, bf16_rne, publish
//      lo_act[r][row] (atomic store); inject WGs reduce and write inj_out rows. fence, barrier, arrive.
//   5. after arrival: W_up values + scales of the thread's NCOL columns into registers, hc_pre inputs of those
//      columns for every row; one poller waits on the arrival counter (monotonic, generation = old / FNWG).
//   6. per row: res written (only this thread's columns, after every WG has read res), lo_act row loaded,
//      gates, sigmoid, collapse -> mixed row.
// Atomics only for the arrival counter / poll and the lo_act publish; every reduction is fixed order: deterministic
// run to run.
//
// Layouts (row stride in elements): res f32 [m, 4 * 2048], block_out f32 [m, 2048] (null for NORM_ONLY),
// inj_prev f32 [m, 4] (read in COMBINE), inj_out f32 [m, 4] (written when w_inject is set), gamma f32 [4 * 2048]
// (shared), Q8_0 SOA weights as for laiath_qwen4moe_hc_mix_decode_q8 (shared), scratch f32 [m, 256] (lo_act rows),
// mixed f32 [m, 2048]. Returns 0; -4 bad args (no launch); -5 neither the 64-WG grid nor the 16-WG small-device
// grid (launch_s below, K-M10) can be co-resident on this device (no launch: the caller runs m single-row mixes);
// -1/-2/-3 SYCL / std / foreign exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <utility>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace q4m_hc_mrow_dgpu {
using namespace sycl::ext::intel::esimd;
namespace xmem = sycl::ext::intel::experimental::esimd;

enum Mode : int { NORM_ONLY = 0, COMBINE = 1, INIT = 2 };

constexpr int HC = 4;
constexpr int HIDDEN = 2048;
constexpr int LOW_RANK = 256;
constexpr int WIDE = HC * HIDDEN;
constexpr int GS = 32;              // Q8_0 block
constexpr int DROW = WIDE / GS;     // fp16 scales per W_down / W_inject row
constexpr int UROW = LOW_RANK / GS; // fp16 scales per W_up row
constexpr int T = 32;               // threads per WG
constexpr int KS = 32;              // K slices (= T)
constexpr int VL = 128;             // elements per chunk
constexpr int NCHUNK = WIDE / VL;   // 64
constexpr int NC = NCHUNK / T;      // prologue chunks per thread (2)
constexpr int NKC = NCHUNK / KS;    // GEMV chunks per thread per row (2)
constexpr int M_MAX = 5;
static_assert(NC == 2 && NKC == 2 && HIDDEN / VL == 16, "shape");

template <int N>
ESIMD_INLINE simd<float, N> bf16_rne(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return u.template bit_cast_view<float>();
}
template <int N>
ESIMD_INLINE simd<float, N> h2f(simd<uint16_t, N> d) {
    simd<sycl::half, N> h = d.template bit_cast_view<sycl::half>();
    return convert<float>(h);
}
template <int N>
ESIMD_INLINE simd<float, N> deq(simd<int8_t, N> q, simd<float, N / GS> s) {
    simd<float, N> sc = s.template replicate_vs_w_hs<N / GS, 1, GS, 0>(0);
    return bf16_rne<N>(convert<float>(q) * sc);
}
// bf16 (upper half) bits of an already bf16-rounded f32 vector, and back (both exact)
template <int N>
ESIMD_INLINE simd<uint16_t, N> to_bf16_bits(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    return convert<uint16_t>(u >> 16);
}
template <int N>
ESIMD_INLINE simd<float, N> from_bf16_bits(simd<uint16_t, N> w) {
    simd<uint32_t, N> u = convert<uint32_t>(w) << 16;
    return u.template bit_cast_view<float>();
}

ESIMD_INLINE simd<float, HC> stream_weights(int mode, const float* inj_prev) {
    simd<float, HC> wv = 1.0f;
    if (mode == COMBINE) {
        simd<float, HC> ip = block_load<float, HC>(inj_prev);
        wv = 2.0f / (1.0f + exp(-ip * 0.25f));
    }
    return wv;
}

ESIMD_INLINE simd<float, VL> rnew_chunk(int mode, const float* resp, const simd<float, VL>& bo, float w) {
    if (mode == INIT) return bo;
    simd<float, VL> r = block_load<float, VL>(resp);
    if (mode == COMBINE) r += bo * w;
    return r;
}

ESIMD_INLINE simd<int8_t, VL> ldq128(const int8_t* p) {
    return block_load<int8_t, VL>(p, properties{alignment<16>});
}
ESIMD_INLINE simd<float, 4> lds4(const uint16_t* p) {
    return h2f<4>(block_load<uint16_t, 4>(p, properties{alignment<8>}));
}

// one W_up row dot lo: the m = 1 kernel's gate_one (F_FPG 0)
ESIMD_INLINE float gate_one(simd<int8_t, LOW_RANK> w, simd<uint16_t, UROW> wsc, simd<float, LOW_RANK> lo) {
    simd<float, 16> a = 0.0f;
#pragma unroll
    for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
        simd<uint16_t, 2> s2h = wsc.template select<2, 1>(c4 * 2);
        simd<int8_t, 64> q64 = w.template select<64, 1>(c4 * 64);
        simd<float, 64> p = deq<64>(q64, h2f<2>(s2h)) * lo.template select<64, 1>(c4 * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c) a += p.template select<16, 1>(c * 16);
    }
    return reduce<float>(a, std::plus<>());
}

template <int M, int FNWG> class MRowK;  // kernel name (residency query)

template <int M, int FNWG>
struct Cfg {
    static constexpr int SW = M <= 4 ? 4 : 8;              // floats per SLM slot (row r in lane r)
    static constexpr int FR = LOW_RANK / FNWG;             // W_down rows per WG
    static constexpr int NGL = FR * NKC;                   // scale gather lanes (row = lane >> 1, chunk = lane & 1)
    static constexpr int NV = FNWG * T;                    // threads in the grid
    static constexpr int NCOL = HIDDEN / NV;               // W_up columns per thread
    static constexpr int OFF_PART = 0;                     // 64 chunk slots
    static constexpr int OFF_RED = OFF_PART + NCHUNK * SW * 4;  // FR * KS slots
    static constexpr int OFF_INJ = OFF_RED + FR * KS * SW * 4;  // T slots
    static constexpr int SLM_BYTES = OFF_INJ + T * SW * 4;
    static_assert(M >= 2 && M <= M_MAX && LOW_RANK % FNWG == 0 && HIDDEN % NV == 0, "shape");
    static_assert(FR <= T && FNWG >= HC && NCOL >= 1 && (NGL == 8 || NGL == 16 || NGL == 32), "shape");
};

// sum of the KS partial slots starting at `off` (slot stride SW floats), sequential k = 0..31 as the m = 1
// kernel's red32 (F_REDV 0), all rows (lanes) at once
template <int SW>
ESIMD_INLINE simd<float, SW> red32(uint32_t off) {
    simd<float, SW> sum = slm_block_load<float, SW>(off);
#pragma unroll
    for (int k = 1; k < KS; ++k) sum += slm_block_load<float, SW>(off + (uint32_t)(k * SW * 4));
    return sum;
}

// Steps 1-6 of one launch over M rows (pointers at the rows' row 0), work-item t of work-group grp; SLM is
// initialised by the caller (at least Cfg<M, FNWG>::SLM_BYTES). One grid barrier on `cnt`.
template <int M, int FNWG>
ESIMD_INLINE void mrow_body(int t, int grp, int mode, float* res, const float* block_out, const float* inj_prev,
                            const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd,
                            const int8_t* wdq, const uint16_t* wud, const int8_t* wuq, float* lo_act, float* mixed,
                            float* inj_out, float eps, uint64_t* cnt, bool has_inj) {
    using C = Cfg<M, FNWG>;
    constexpr int SW = C::SW, FR = C::FR, NGL = C::NGL, NCOL = C::NCOL;
            const int ks = t;
            const bool inj_wg = has_inj && grp < HC;
            const int v = grp * T + t;

            // 1. W_down values of all FR rows (row lr of this WG = lr * FNWG + grp), their scales, inject rows
            simd<int8_t, VL> wb[FR][NKC];
#pragma unroll
            for (int lr = 0; lr < FR; ++lr) {
                const int8_t* wp = wdq + (size_t)(lr * FNWG + grp) * WIDE;
#pragma unroll
                for (int i = 0; i < NKC; ++i) wb[lr][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
            }
            simd<uint16_t, NGL * 4> dsc;
            {
                simd<uint32_t, NGL> lane(0, 1);
                simd<uint32_t, NGL> row = (lane >> 1) * (uint32_t)FNWG + (uint32_t)grp;
                simd<uint32_t, NGL> off = row * (uint32_t)(DROW * 2) + (lane & 1u) * (uint32_t)(KS * 8) + (uint32_t)(ks * 8);
                simd<uint64_t, NGL> g64 = gather<uint64_t, NGL>(reinterpret_cast<const uint64_t*>(wdd), off);
                dsc = g64.template bit_cast_view<uint16_t>();
            }
            simd<int8_t, VL> wk[NC];
            if (inj_wg) {
                const int8_t* wp = wiq + (size_t)grp * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = ldq128(wp + (size_t)(t + i * T) * VL);
            }
            simd<float, HC> wv[M];
#pragma unroll
            for (int r = 0; r < M; ++r) wv[r] = stream_weights(mode, inj_prev + r * HC);

            // 2. pass A: per-chunk sum of squares of res_new, rows in slot lanes
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, SW> part = 0.0f;
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)r * HIDDEN + (size_t)(c & 15) * VL);
                    simd<float, VL> rn = rnew_chunk(mode, res + (size_t)r * WIDE + (size_t)c * VL, bo, float(wv[r][s]));
                    simd<float, VL> sq = rn * rn;
                    simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                    for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                    part[r] = reduce<float>(a, std::plus<>());
                }
                slm_block_store<float, SW>((uint32_t)(C::OFF_PART + c * SW * 4), part);
            }
            simd<float, VL> gch[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) gch[i] = block_load<float, VL>(gamma + (size_t)(t + i * T) * VL);
            barrier();

            // 3. pass B: rinv per row, bf16_rne(xn) kept as bf16 bits, inject partials
            simd<float, HC> ri[M];
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 16 * SW> pv = slm_block_load<float, 16 * SW>((uint32_t)(C::OFF_PART + s * 16 * SW * 4));
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    simd<float, 16> sv = pv.template select<16, SW>(r);
                    ri[r][s] = reduce<float>(sv, std::plus<>());
                }
            }
#pragma unroll
            for (int r = 0; r < M; ++r) ri[r] = 1.0f / sqrt(ri[r] * (1.0f / (float)HIDDEN) + eps);

            simd<uint16_t, VL> xbh[M][NC];
            simd<float, 16> iacc[M];
#pragma unroll
            for (int r = 0; r < M; ++r) iacc[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                simd<float, VL> dk;
                if (inj_wg) dk = deq<VL>(wk[i], lds4(wid + (size_t)grp * DROW + (size_t)c * 4));
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)r * HIDDEN + (size_t)(c & 15) * VL);
                    simd<float, VL> rn = rnew_chunk(mode, res + (size_t)r * WIDE + (size_t)c * VL, bo, float(wv[r][c >> 4]));
                    simd<float, VL> xn = rn * float(ri[r][c >> 4]) * gch[i];
                    xbh[r][i] = to_bf16_bits<VL>(bf16_rne<VL>(xn));
                    if (inj_wg) {
                        simd<float, VL> p = xn * dk;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) iacc[r] += p.template select<16, 1>(cc * 16);
                    }
                }
            }
            if (inj_wg) {
                simd<float, SW> part = 0.0f;
#pragma unroll
                for (int r = 0; r < M; ++r) part[r] = reduce<float>(iacc[r], std::plus<>());
                slm_block_store<float, SW>((uint32_t)(C::OFF_INJ + t * SW * 4), part);
            }

            // 4. K-split W_down GEMV: one dequantized chunk, all rows
#pragma unroll
            for (int lr = 0; lr < FR; ++lr) {
                simd<float, 16> acc[M];
#pragma unroll
                for (int r = 0; r < M; ++r) acc[r] = 0.0f;
#pragma unroll
                for (int i = 0; i < NKC; ++i) {
                    simd<uint16_t, 4> s4h = dsc.template select<4, 1>(4 * (lr * NKC + i));
                    simd<float, VL> d = deq<VL>(wb[lr][i], h2f<4>(s4h));
#pragma unroll
                    for (int r = 0; r < M; ++r) {
                        simd<float, VL> x = from_bf16_bits<VL>(xbh[r][i]);
                        simd<float, VL> p = d * x;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                    }
                }
                simd<float, SW> part = 0.0f;
#pragma unroll
                for (int r = 0; r < M; ++r) part[r] = reduce<float>(acc[r], std::plus<>());
                slm_block_store<float, SW>((uint32_t)(C::OFF_RED + (lr * KS + ks) * SW * 4), part);
            }
            barrier();
            if (t < FR) {
                simd<float, SW> sum = red32<SW>((uint32_t)(C::OFF_RED + t * KS * SW * 4));
                simd<float, SW> x = sum * 0.25f;
                simd<float, SW> y = bf16_rne<SW>(x / (1.0f + exp(-x)));
                simd<uint32_t, SW> lane(0, 1);
                simd<uint32_t, SW> off = (lane * (uint32_t)LOW_RANK + (uint32_t)(t * FNWG + grp)) * 4u;
                simd_mask<SW> mk = lane < (uint32_t)M;
                off.merge(simd<uint32_t, SW>(0u), !mk);
                atomic_update<atomic_op::store, uint32_t, SW>((uint32_t*)lo_act, off,
                                                              y.template bit_cast_view<uint32_t>().read(), mk);
            }
            if (inj_wg && t == 0) {
                simd<float, SW> sum = red32<SW>((uint32_t)C::OFF_INJ);
#pragma unroll
                for (int r = 0; r < M; ++r) inj_out[r * HC + grp] = sum[r];
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            barrier();
            const simd<uint32_t, 1> zoff = 0;
            simd<uint64_t, 1> arrived = 0;
            if (t == 0)
                arrived = atomic_update<atomic_op::add, uint64_t, 1>(cnt, zoff, simd<uint64_t, 1>(1), simd_mask<1>(1));

            // 5. work that does not need lo: W_up columns of this thread, hc_pre inputs of every row
            simd<int8_t, LOW_RANK> w[NCOL][HC];
            simd<uint16_t, UROW> wsc[NCOL][HC];
#pragma unroll
            for (int c = 0; c < NCOL; ++c) {
                const int j = v * NCOL + c;
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    wsc[c][s] = block_load<uint16_t, UROW>(wud + (size_t)(s * HIDDEN + j) * UROW, properties{alignment<16>});
                    w[c][s] = block_load<int8_t, LOW_RANK>(wuq + (size_t)(s * HIDDEN + j) * LOW_RANK, properties{alignment<16>});
                }
            }
            const int j0 = v * NCOL;
            simd<float, NCOL> gcol[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) gcol[s] = block_load<float, NCOL>(gamma + s * HIDDEN + j0, properties{alignment<4 * NCOL>});
            simd<float, NCOL> rnew[M][HC];
            simd<float, NCOL> xe[M][HC];
#pragma unroll
            for (int r = 0; r < M; ++r) {
                simd<float, NCOL> b4 = 0.0f;
                if (mode != NORM_ONLY) b4 = block_load<float, NCOL>(block_out + (size_t)r * HIDDEN + j0, properties{alignment<4 * NCOL>});
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    simd<float, NCOL> rr;
                    if (mode == INIT) {
                        rr = b4;
                    } else {
                        rr = block_load<float, NCOL>(res + (size_t)r * WIDE + s * HIDDEN + j0, properties{alignment<4 * NCOL>});
                        if (mode == COMBINE) rr += b4 * float(wv[r][s]);
                    }
                    rnew[r][s] = rr;
                    xe[r][s] = rr * float(ri[r][s]) * gcol[s];
                }
            }

            // grid barrier: one poller per WG
            if (t == 0) {
                const uint64_t target = (arrived[0] / (uint64_t)FNWG + 1) * (uint64_t)FNWG;
                while (atomic_update<atomic_op::load, uint64_t, 1>(cnt, zoff, simd_mask<1>(1))[0] < target) {
                }
                fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
            }
            barrier();

            // 6. per row: res in place (own columns, every WG has read res), gates, collapse
#pragma unroll
            for (int r = 0; r < M; ++r) {
                if (mode != NORM_ONLY) {
#pragma unroll
                    for (int s = 0; s < HC; ++s) block_store<float, NCOL>(res + (size_t)r * WIDE + s * HIDDEN + j0, rnew[r][s], properties{alignment<4 * NCOL>});
                }
                simd<float, LOW_RANK> lo;
#pragma unroll
                for (int k = 0; k < LOW_RANK / 64; ++k)
                    lo.template select<64, 1>(k * 64) =
                        block_load<float, 64>(lo_act + r * LOW_RANK + k * 64, properties{alignment<16>});
                simd<float, NCOL> out;
#pragma unroll
                for (int c = 0; c < NCOL; ++c) {
                    simd<float, HC> gate;
#pragma unroll
                    for (int s = 0; s < HC; ++s) gate[s] = gate_one(w[c][s], wsc[c][s], lo);
                    simd<float, HC> sig = 1.0f / (1.0f + exp(-gate));
                    simd<float, HC> xv;
#pragma unroll
                    for (int s = 0; s < HC; ++s) xv[s] = xe[r][s][c];
                    simd<float, HC> tt = xv * sig;
                    float a2 = tt[0];
                    a2 += tt[1];
                    a2 += tt[2];
                    a2 += tt[3];
                    out[c] = a2 * 0.25f;
                }
                block_store<float, NCOL>(mixed + (size_t)r * HIDDEN + j0, out, properties{alignment<4 * NCOL>});
            }
}

template <int M, int FNWG>
void launch(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
            const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq, const uint16_t* wud,
            const int8_t* wuq, float* lo_act, float* mixed, float* inj_out, float eps, uint64_t* cnt) {
    using C = Cfg<M, FNWG>;
    const bool has_inj = wiq != nullptr;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<MRowK<M, FNWG>>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<C::SLM_BYTES>();
            mrow_body<M, FNWG>((int)it.get_local_id(0), (int)it.get_group(0), mode, res, block_out, inj_prev, gamma,
                               wid, wiq, wdd, wdq, wud, wuq, lo_act, mixed, inj_out, eps, cnt, has_inj);
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// m = 6..20 (MG_MAX; the batched MTP verify's N x M rows): one call = the M-row kernels above over row groups, in
// queue order: groups of 4 rows, the last 2 or 3 rows (a remainder of 1 makes the last two groups 3 + 2). Each group
// is, row for row, `launch<M>` on those rows (every row bit for bit `laiath_qwen4moe_hc_mix_decode_q8`); groups touch
// disjoint rows, scratch rows and outputs. A persistent one-launch form running the bodies in turn was measured
// slower (62.7 vs 2 x 15.2 us at m = 8 on B70: three inlined bodies spill 5 KB).
constexpr int MG_MAX = 20;
static_assert(M_MAX < MG_MAX, "shape");

// Group size of the group starting with `left` rows still to mix.
inline int group_rows(int left) { return left >= 6 ? 4 : (left == 5 ? 3 : left); }

template <int FNWG>
void launch_g(sycl::queue& q, int mode, int m, float* res, const float* block_out, const float* inj_prev,
              const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
              const uint16_t* wud, const int8_t* wuq, float* lo_act, float* mixed, float* inj_out, float eps,
              uint64_t* cnt) {
    for (int r0 = 0; r0 < m;) {
        const int gm = group_rows(m - r0);
        float* rs = res + (size_t)r0 * WIDE;
        const float* bo = block_out ? block_out + (size_t)r0 * HIDDEN : nullptr;
        const float* ip = inj_prev ? inj_prev + (size_t)r0 * HC : nullptr;
        float* lo = lo_act + (size_t)r0 * LOW_RANK;
        float* mx = mixed + (size_t)r0 * HIDDEN;
        float* io = inj_out ? inj_out + (size_t)r0 * HC : nullptr;
        if (gm == 4)
            launch<4, FNWG>(q, mode, rs, bo, ip, gamma, wid, wiq, wdd, wdq, wud, wuq, lo, mx, io, eps, cnt);
        else if (gm == 3)
            launch<3, FNWG>(q, mode, rs, bo, ip, gamma, wid, wiq, wdd, wdq, wud, wuq, lo, mx, io, eps, cnt);
        else
            launch<2, FNWG>(q, mode, rs, bo, ip, gamma, wid, wiq, wdd, wdq, wud, wuq, lo, mx, io, eps, cnt);
        r0 += gm;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Small-device variant (task item K-M10, PTL / Xe3 iGPU: 96 XVE = 12 Xe cores, so the 64 x 32 = 2048-thread grid
// above can never be co-resident and returns -5 there). FNWG_S = 16 work-groups of T = 32 threads (512 threads,
// the grid of the m = 1 fused Q8 kernel, which is co-resident on PTL). Same per-row arithmetic as `launch` (so row t
// is still bit-identical to laiath_qwen4moe_hc_mix_decode_q8 on row t); only the schedule differs:
//   - each WG owns FR = 16 W_down rows (row lr * FNWG + grp, the m = 1 fused F_DROWS 1 map), streamed in NB = 4
//     batches of RB = 4 rows, double-buffered in registers (batches 0, 1 before pass A, batch b + 2 refilled after
//     batch b is consumed), batches >= 2 prefetched into L3 at the start (the m = 1 fused F_PFD stream);
//   - each thread owns NCOL = 4 contiguous W_up columns (j = v * 4 + c, the m = 1 fused F_COLMAP 1 map); FPRE = 2
//     columns are preloaded before the grid barrier, the others refilled in a 2-slot ring as columns are consumed;
//   - the hc_up GEMV dequantizes each 64-element W_up chunk ONCE per group of up to G = 3 rows and multiplies it with
//     the lo chunk of every row of the group (per row: the same deq bits, the same 16-lane running sum over c4 then
//     c, the same reduce as gate_one); m = 4, 5 run two groups (the W_up ring is reloaded for the second group).
// Every SLM slot / global element keeps one writer; reductions are fixed order; one arrival counter of its own
// (the generation arithmetic needs one grid size per counter).
// ---------------------------------------------------------------------------------------------------------------
template <int M, int FNWG> class MRowKS;  // kernel name (residency query)

template <int... B, class F>
ESIMD_INLINE void static_for_impl(std::integer_sequence<int, B...>, F&& f) {
    (f(std::integral_constant<int, B>{}), ...);
}
template <int N, class F>
ESIMD_INLINE void static_for(F&& f) {
    static_for_impl(std::make_integer_sequence<int, N>{}, f);
}

ESIMD_INLINE void pf512(const void* p) {
    xmem::lsc_prefetch<uint64_t, 64, xmem::lsc_data_size::default_size, xmem::cache_hint::uncached,
                       xmem::cache_hint::cached>(reinterpret_cast<const uint64_t*>(p));
}

template <int M, int FNWG>
struct CfgS {
    static constexpr int SW = M <= 4 ? 4 : 8;
    static constexpr int FR = LOW_RANK / FNWG;  // W_down rows per WG (16)
    static constexpr int RB = 4;                // rows per register batch
    static constexpr int NB = FR / RB;          // batches (4)
    static constexpr int NGL = FR * NKC;        // scale gather lanes (32)
    static constexpr int NV = FNWG * T;
    static constexpr int NCOL = HIDDEN / NV;    // W_up columns per thread (4)
    static constexpr int FPRE = 2;              // W_up columns in the register ring
    static constexpr int G = M < 3 ? M : 3;     // rows per hc_up group
    static constexpr int NG = (M + G - 1) / G;  // hc_up groups
    static constexpr int PFD_MSGS = (FR - 2 * RB) * WIDE / 512;  // 512 B prefetch messages of batches >= 2
    static constexpr int PFD_MPT = PFD_MSGS / T;
    static constexpr int OFF_PART = 0;
    static constexpr int OFF_RED = OFF_PART + NCHUNK * SW * 4;
    static constexpr int OFF_INJ = OFF_RED + FR * KS * SW * 4;
    static constexpr int SLM_BYTES = OFF_INJ + T * SW * 4;
    static_assert(M >= 2 && M <= M_MAX && LOW_RANK % FNWG == 0 && HIDDEN % NV == 0, "shape");
    static_assert(FR <= T && FNWG >= HC && FR % RB == 0 && NB >= 2 && NGL == 32, "shape");
    static_assert(NCOL % FPRE == 0 && NCOL >= FPRE && PFD_MSGS % T == 0 && NG <= 2, "shape");
};

template <int M, int FNWG>
void launch_s(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
              const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq, const uint16_t* wud,
              const int8_t* wuq, float* lo_act, float* mixed, float* inj_out, float eps, uint64_t* cnt) {
    using C = CfgS<M, FNWG>;
    constexpr int SW = C::SW, FR = C::FR, RB = C::RB, NB = C::NB, NGL = C::NGL, NCOL = C::NCOL, FPRE = C::FPRE;
    constexpr int G = C::G, NG = C::NG;
    const bool has_inj = wiq != nullptr;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<MRowKS<M, FNWG>>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<C::SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int ks = t;
            const bool inj_wg = has_inj && grp < HC;
            const int v = grp * T + t;

            // 1. W_down batches 0 and 1, all W_down scales of the WG's rows (one gather), inject rows
            simd<int8_t, VL> wb[2][RB][NKC];
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const int8_t* wp = wdq + (size_t)((b * RB + r) * FNWG + grp) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) wb[b][r][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                }
            simd<uint16_t, NGL * 4> dsc;
            {
                simd<uint32_t, NGL> lane(0, 1);
                simd<uint32_t, NGL> row = (lane >> 1) * (uint32_t)FNWG + (uint32_t)grp;
                simd<uint32_t, NGL> off = row * (uint32_t)(DROW * 2) + (lane & 1u) * (uint32_t)(KS * 8) + (uint32_t)(ks * 8);
                simd<uint64_t, NGL> g64 = gather<uint64_t, NGL>(reinterpret_cast<const uint64_t*>(wdd), off);
                dsc = g64.template bit_cast_view<uint16_t>();
            }
            simd<int8_t, VL> wk[NC];
            if (inj_wg) {
                const int8_t* wp = wiq + (size_t)grp * WIDE;
#pragma unroll
                for (int i = 0; i < NC; ++i) wk[i] = ldq128(wp + (size_t)(t + i * T) * VL);
            }
            // W_down batches >= 2 into L3 (16 messages of 512 B per row)
#pragma unroll
            for (int k = 0; k < C::PFD_MPT; ++k) {
                const int idx = k * T + t;
                const int lr = 2 * RB + (idx >> 4);
                pf512(reinterpret_cast<const uint8_t*>(wdq) + (size_t)(lr * FNWG + grp) * WIDE + (size_t)(idx & 15) * 512);
            }
            simd<float, HC> wv[M];
#pragma unroll
            for (int r = 0; r < M; ++r) wv[r] = stream_weights(mode, inj_prev + r * HC);

            // 2. pass A (as launch)
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, SW> part = 0.0f;
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)r * HIDDEN + (size_t)(c & 15) * VL);
                    simd<float, VL> rn = rnew_chunk(mode, res + (size_t)r * WIDE + (size_t)c * VL, bo, float(wv[r][s]));
                    simd<float, VL> sq = rn * rn;
                    simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                    for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                    part[r] = reduce<float>(a, std::plus<>());
                }
                slm_block_store<float, SW>((uint32_t)(C::OFF_PART + c * SW * 4), part);
            }
            simd<float, VL> gch[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) gch[i] = block_load<float, VL>(gamma + (size_t)(t + i * T) * VL);
            barrier();

            // 3. pass B (as launch)
            simd<float, HC> ri[M];
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 16 * SW> pv = slm_block_load<float, 16 * SW>((uint32_t)(C::OFF_PART + s * 16 * SW * 4));
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    simd<float, 16> sv = pv.template select<16, SW>(r);
                    ri[r][s] = reduce<float>(sv, std::plus<>());
                }
            }
#pragma unroll
            for (int r = 0; r < M; ++r) ri[r] = 1.0f / sqrt(ri[r] * (1.0f / (float)HIDDEN) + eps);

            simd<uint16_t, VL> xbh[M][NC];
            simd<float, 16> iacc[M];
#pragma unroll
            for (int r = 0; r < M; ++r) iacc[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                simd<float, VL> dk;
                if (inj_wg) dk = deq<VL>(wk[i], lds4(wid + (size_t)grp * DROW + (size_t)c * 4));
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)r * HIDDEN + (size_t)(c & 15) * VL);
                    simd<float, VL> rn = rnew_chunk(mode, res + (size_t)r * WIDE + (size_t)c * VL, bo, float(wv[r][c >> 4]));
                    simd<float, VL> xn = rn * float(ri[r][c >> 4]) * gch[i];
                    xbh[r][i] = to_bf16_bits<VL>(bf16_rne<VL>(xn));
                    if (inj_wg) {
                        simd<float, VL> p = xn * dk;
#pragma unroll
                        for (int cc = 0; cc < VL / 16; ++cc) iacc[r] += p.template select<16, 1>(cc * 16);
                    }
                }
            }
            if (inj_wg) {
                simd<float, SW> part = 0.0f;
#pragma unroll
                for (int r = 0; r < M; ++r) part[r] = reduce<float>(iacc[r], std::plus<>());
                slm_block_store<float, SW>((uint32_t)(C::OFF_INJ + t * SW * 4), part);
            }

            // 4. K-split W_down GEMV over the NB double-buffered batches, each dequantized chunk used for all rows
            static_for<NB>([&](auto bc) {
                constexpr int b = decltype(bc)::value;
#pragma unroll
                for (int r0 = 0; r0 < RB; ++r0) {
                    const int lr = b * RB + r0;
                    simd<float, 16> acc[M];
#pragma unroll
                    for (int r = 0; r < M; ++r) acc[r] = 0.0f;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) {
                        simd<uint16_t, 4> s4h = dsc.template select<4, 1>(4 * (lr * NKC + i));
                        simd<float, VL> d = deq<VL>(wb[b & 1][r0][i], h2f<4>(s4h));
#pragma unroll
                        for (int r = 0; r < M; ++r) {
                            simd<float, VL> x = from_bf16_bits<VL>(xbh[r][i]);
                            simd<float, VL> p = d * x;
#pragma unroll
                            for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                        }
                    }
                    if constexpr (b + 2 < NB) {
                        const int8_t* wp = wdq + (size_t)((lr + 2 * RB) * FNWG + grp) * WIDE;
#pragma unroll
                        for (int i = 0; i < NKC; ++i) wb[b & 1][r0][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                    }
                    simd<float, SW> part = 0.0f;
#pragma unroll
                    for (int r = 0; r < M; ++r) part[r] = reduce<float>(acc[r], std::plus<>());
                    slm_block_store<float, SW>((uint32_t)(C::OFF_RED + (lr * KS + ks) * SW * 4), part);
                }
            });
            barrier();
            if (t < FR) {
                simd<float, SW> sum = red32<SW>((uint32_t)(C::OFF_RED + t * KS * SW * 4));
                simd<float, SW> x = sum * 0.25f;
                simd<float, SW> y = bf16_rne<SW>(x / (1.0f + exp(-x)));
                simd<uint32_t, SW> lane(0, 1);
                simd<uint32_t, SW> off = (lane * (uint32_t)LOW_RANK + (uint32_t)(t * FNWG + grp)) * 4u;
                simd_mask<SW> mk = lane < (uint32_t)M;
                off.merge(simd<uint32_t, SW>(0u), !mk);
                atomic_update<atomic_op::store, uint32_t, SW>((uint32_t*)lo_act, off,
                                                              y.template bit_cast_view<uint32_t>().read(), mk);
            }
            if (inj_wg && t == 0) {
                simd<float, SW> sum = red32<SW>((uint32_t)C::OFF_INJ);
#pragma unroll
                for (int r = 0; r < M; ++r) inj_out[r * HC + grp] = sum[r];
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            barrier();
            const simd<uint32_t, 1> zoff = 0;
            simd<uint64_t, 1> arrived = 0;
            if (t == 0)
                arrived = atomic_update<atomic_op::add, uint64_t, 1>(cnt, zoff, simd<uint64_t, 1>(1), simd_mask<1>(1));

            // 5. work that does not need lo: W_up ring (FPRE columns) + all W_up scales, hc_pre inputs of every row
            const int j0 = v * NCOL;
            simd<int8_t, LOW_RANK> w[FPRE][HC];
            simd<uint16_t, NCOL * HC * UROW> wsc;  // (c, s) at (c * HC + s) * UROW
#pragma unroll
            for (int c = 0; c < NCOL; ++c)
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    wsc.template select<UROW, 1>((c * HC + s) * UROW) =
                        block_load<uint16_t, UROW>(wud + (size_t)(s * HIDDEN + j0 + c) * UROW, properties{alignment<16>});
                    if (c < FPRE)
                        w[c][s] = block_load<int8_t, LOW_RANK>(wuq + (size_t)(s * HIDDEN + j0 + c) * LOW_RANK, properties{alignment<16>});
                }
            simd<float, NCOL> gcol[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) gcol[s] = block_load<float, NCOL>(gamma + s * HIDDEN + j0, properties{alignment<4 * NCOL>});
            simd<float, HC * NCOL> rnew[M];  // (s, c) at s * NCOL + c
            simd<float, HC * NCOL> xe[M];
#pragma unroll
            for (int r = 0; r < M; ++r) {
                simd<float, NCOL> b4 = 0.0f;
                if (mode != NORM_ONLY) b4 = block_load<float, NCOL>(block_out + (size_t)r * HIDDEN + j0, properties{alignment<4 * NCOL>});
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    simd<float, NCOL> rr;
                    if (mode == INIT) {
                        rr = b4;
                    } else {
                        rr = block_load<float, NCOL>(res + (size_t)r * WIDE + s * HIDDEN + j0, properties{alignment<4 * NCOL>});
                        if (mode == COMBINE) rr += b4 * float(wv[r][s]);
                    }
                    rnew[r].template select<NCOL, 1>(s * NCOL) = rr;
                    xe[r].template select<NCOL, 1>(s * NCOL) = rr * float(ri[r][s]) * gcol[s];
                }
            }

            // grid barrier: one poller per WG
            if (t == 0) {
                const uint64_t target = (arrived[0] / (uint64_t)FNWG + 1) * (uint64_t)FNWG;
                while (atomic_update<atomic_op::load, uint64_t, 1>(cnt, zoff, simd_mask<1>(1))[0] < target) {
                }
                fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
            }
            barrier();

            // 6. res in place (own columns, every WG has read res), then hc_up + hc_pre per group of G rows
            if (mode != NORM_ONLY) {
#pragma unroll
                for (int r = 0; r < M; ++r)
#pragma unroll
                    for (int s = 0; s < HC; ++s)
                        block_store<float, NCOL>(res + (size_t)r * WIDE + s * HIDDEN + j0,
                                                 rnew[r].template select<NCOL, 1>(s * NCOL).read(), properties{alignment<4 * NCOL>});
            }
            static_for<NG>([&](auto gc) {
                constexpr int g = decltype(gc)::value;
                constexpr int R0 = g * G;
                constexpr int GN = (M - R0) < G ? (M - R0) : G;
                if constexpr (g > 0) {
#pragma unroll
                    for (int c = 0; c < FPRE; ++c)
#pragma unroll
                        for (int s = 0; s < HC; ++s)
                            w[c][s] = block_load<int8_t, LOW_RANK>(wuq + (size_t)(s * HIDDEN + j0 + c) * LOW_RANK, properties{alignment<16>});
                }
                simd<float, LOW_RANK> lo[GN];
#pragma unroll
                for (int r = 0; r < GN; ++r)
#pragma unroll
                    for (int k = 0; k < LOW_RANK / 64; ++k)
                        lo[r].template select<64, 1>(k * 64) =
                            block_load<float, 64>(lo_act + (R0 + r) * LOW_RANK + k * 64, properties{alignment<16>});
                simd<float, NCOL> out[GN];
#pragma unroll
                for (int c = 0; c < NCOL; ++c) {
                    simd<float, HC> gate[GN];
#pragma unroll
                    for (int s = 0; s < HC; ++s) {
                        simd<float, 16> a[GN];
#pragma unroll
                        for (int r = 0; r < GN; ++r) a[r] = 0.0f;
                        simd<uint16_t, UROW> ws = wsc.template select<UROW, 1>((c * HC + s) * UROW);
#pragma unroll
                        for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
                            simd<uint16_t, 2> s2h = ws.template select<2, 1>(c4 * 2);
                            simd<int8_t, 64> q64 = w[c % FPRE][s].template select<64, 1>(c4 * 64);
                            simd<float, 64> dq = deq<64>(q64, h2f<2>(s2h));
#pragma unroll
                            for (int r = 0; r < GN; ++r) {
                                simd<float, 64> p = dq * lo[r].template select<64, 1>(c4 * 64);
#pragma unroll
                                for (int cc = 0; cc < 4; ++cc) a[r] += p.template select<16, 1>(cc * 16);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < GN; ++r) gate[r][s] = reduce<float>(a[r], std::plus<>());
                        if (c + FPRE < NCOL)
                            w[c % FPRE][s] = block_load<int8_t, LOW_RANK>(
                                wuq + (size_t)(s * HIDDEN + j0 + c + FPRE) * LOW_RANK, properties{alignment<16>});
                    }
#pragma unroll
                    for (int r = 0; r < GN; ++r) {
                        simd<float, HC> sig = 1.0f / (1.0f + exp(-gate[r]));
                        simd<float, HC> xv;
#pragma unroll
                        for (int s = 0; s < HC; ++s) xv[s] = xe[R0 + r][s * NCOL + c];
                        simd<float, HC> tt = xv * sig;
                        float a2 = tt[0];
                        a2 += tt[1];
                        a2 += tt[2];
                        a2 += tt[3];
                        out[r][c] = a2 * 0.25f;
                    }
                }
#pragma unroll
                for (int r = 0; r < GN; ++r)
                    block_store<float, NCOL>(mixed + (size_t)(R0 + r) * HIDDEN + j0, out[r], properties{alignment<4 * NCOL>});
            });
        });
    });
}

// Grid size: 64 work-groups (measured on card1 / Arc Pro B70 against 32: 12.95 vs 17.84 us at m = 3, faster at
// every m; the 32-WG grid also spills). One arrival counter for every m (all launches use the same grid size, which
// the counter's generation arithmetic needs). Per-m residency verdict. When the 64-WG grid does not fit, the
// 16-WG small-device variant (launch_s, own counter) is used if it fits.
constexpr int FNWG = 64;
constexpr int FNWG_S = 16;
struct Env {
    uint64_t* cnt = nullptr;    // [0]: FNWG grid counter, [4]: FNWG_S grid counter (32 B apart)
    int fits = 0;  // bit (M - 2): FNWG grid; bit (M - 2 + 4): FNWG_S grid
    sycl::context* ctx = nullptr;
    sycl::device* dev = nullptr;
};

template <class K, int FNWG>
bool resident(sycl::queue& q) {
    namespace syclex = sycl::ext::oneapi::experimental;
    try {
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            q.get_context(), {q.get_device()}, {sycl::get_kernel_id<K>()});
        const size_t max_wg = kb.template get_kernel<K>()
            .template ext_oneapi_get_info<syclex::info::kernel_queue_specific::max_num_work_groups>(
                q, sycl::range<1>(T), (size_t)0);
        return (size_t)FNWG <= max_wg;
    } catch (...) {
        return false;
    }
}

inline Env& env(sycl::queue& q) {
    static std::mutex mu;
    static Env e;
    std::lock_guard<std::mutex> lk(mu);
    if (e.ctx && (q.get_context() != *e.ctx || q.get_device() != *e.dev)) e = Env{};
    if (!e.ctx) {
        int fits = 0;
        if (q.get_device().is_gpu()) {
            fits |= resident<MRowK<2, FNWG>, FNWG>(q) << 0;
            fits |= resident<MRowK<3, FNWG>, FNWG>(q) << 1;
            fits |= resident<MRowK<4, FNWG>, FNWG>(q) << 2;
            fits |= resident<MRowK<5, FNWG>, FNWG>(q) << 3;
            fits |= resident<MRowKS<2, FNWG_S>, FNWG_S>(q) << 4;
            fits |= resident<MRowKS<3, FNWG_S>, FNWG_S>(q) << 5;
            fits |= resident<MRowKS<4, FNWG_S>, FNWG_S>(q) << 6;
            fits |= resident<MRowKS<5, FNWG_S>, FNWG_S>(q) << 7;
            if (laiath_diag_getenv("LAIATH_HC_MROW_DEBUG"))
                std::fprintf(stderr, "[LAIATH] hc_mix_mrow residency fits=0x%02x (bits 0-3: %d-WG grid m=2..5, bits 4-7: %d-WG grid)\n",
                             fits, FNWG, FNWG_S);
        }
        uint64_t* c = nullptr;
        if (fits) {
            c = sycl::malloc_device<uint64_t>(8, q);
            if (c) q.memset(c, 0, 8 * sizeof(uint64_t)).wait();
        }
        e.cnt = c;
        e.fits = c ? fits : 0;
        e.ctx = new sycl::context(q.get_context());
        e.dev = new sycl::device(q.get_device());
    }
    return e;
}

struct Range {
    const void* p;
    size_t n;
};
inline bool overlap(const Range& a, const Range& b) {
    if (!a.p || !b.p) return false;
    const uintptr_t a0 = (uintptr_t)a.p, b0 = (uintptr_t)b.p;
    return a0 < b0 + b.n && b0 < a0 + a.n;
}

} // namespace q4m_hc_mrow_dgpu

extern "C" LAIATH_API
int laiath_qwen4moe_hc_mix_mrow_q8_dgpu(
    int mode, int m, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, float* mixed, float* inj_out,
    int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_mrow_dgpu;
    if (hc != HC || hidden != HIDDEN || low_rank != LOW_RANK) return -4;
    if (m < 2 || m > MG_MAX) return -4;
    if (mode != NORM_ONLY && mode != COMBINE && mode != INIT) return -4;
    if (!res || !gamma || !w_down_d || !w_down_q || !w_up_d || !w_up_q || !scratch || !mixed) return -4;
    if ((w_inject_d == nullptr) != (w_inject_q == nullptr)) return -4;
    if (mode != NORM_ONLY && !block_out) return -4;
    if (mode == COMBINE && !inj_prev) return -4;
    const bool has_inj = w_inject_q != nullptr;
    if (has_inj && !inj_out) return -4;
    if (!has_inj) inj_out = nullptr;
    if (mode != COMBINE) inj_prev = nullptr;
    if (mode == NORM_ONLY) block_out = nullptr;
    if (!(eps > 0.0f)) return -4;
    const uintptr_t a16 = (uintptr_t)res | (uintptr_t)gamma | (uintptr_t)w_down_d | (uintptr_t)w_down_q
        | (uintptr_t)w_up_d | (uintptr_t)w_up_q | (uintptr_t)scratch | (uintptr_t)block_out | (uintptr_t)inj_prev
        | (uintptr_t)w_inject_d | (uintptr_t)w_inject_q | (uintptr_t)mixed;
    if ((a16 & 15) || ((uintptr_t)inj_out & 3)) return -4;
    constexpr size_t F = sizeof(float);
    const size_t mm = (size_t)m;
    const Range rd[] = {
        {block_out, mm * HIDDEN * F}, {inj_prev, mm * HC * F}, {gamma, (size_t)WIDE * F},
        {w_inject_d, (size_t)HC * DROW * 2}, {w_inject_q, (size_t)HC * WIDE},
        {w_down_d, (size_t)LOW_RANK * DROW * 2}, {w_down_q, (size_t)LOW_RANK * WIDE},
        {w_up_d, (size_t)WIDE * UROW * 2}, {w_up_q, (size_t)WIDE * LOW_RANK}};
    const Range wr[] = {
        {res, mm * WIDE * F}, {scratch, mm * LOW_RANK * F}, {mixed, mm * HIDDEN * F}, {inj_out, mm * HC * F}};
    for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++) {
        for (size_t j = i + 1; j < sizeof(wr) / sizeof(wr[0]); j++)
            if (overlap(wr[i], wr[j])) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i], r)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        const Env& e = env(q);
        // m > M_MAX (row groups) runs the M = 2..4 kernels of the 64-WG grid (bits 0..2); the 16-WG small-device grid
        // serves m = 2..5 only (m > M_MAX without the 64-WG grid returns -5: the caller runs m single-row mixes)
        const bool big = m > M_MAX ? (e.fits & 7) == 7 : ((e.fits >> (m - 2)) & 1);
        if (!big) {
            if (m > M_MAX) return -5;
            if (!((e.fits >> (m - 2 + 4)) & 1)) return -5;
            uint64_t* cs = e.cnt + 4;
            switch (m) {
                case 2: launch_s<2, FNWG_S>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                            scratch, mixed, inj_out, eps, cs); break;
                case 3: launch_s<3, FNWG_S>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                            scratch, mixed, inj_out, eps, cs); break;
                case 4: launch_s<4, FNWG_S>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                            scratch, mixed, inj_out, eps, cs); break;
                case 5: launch_s<5, FNWG_S>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                            scratch, mixed, inj_out, eps, cs); break;
                default: return -4;
            }
            return 0;
        }
        uint64_t* cnt = e.cnt;
        if (m > M_MAX) {
            launch_g<FNWG>(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d,
                           w_up_q, scratch, mixed, inj_out, eps, cnt);
            return 0;
        }
        switch (m) {
            case 2: launch<2, FNWG>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                       scratch, mixed, inj_out, eps, cnt); break;
            case 3: launch<3, FNWG>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                       scratch, mixed, inj_out, eps, cnt); break;
            case 4: launch<4, FNWG>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                       scratch, mixed, inj_out, eps, cnt); break;
            case 5: launch<5, FNWG>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                                       scratch, mixed, inj_out, eps, cnt); break;
            default: return -4;
        }
        return 0;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix mrow q8 SYCL error: %s\n", ex.what());
        return -1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix mrow q8 error: %s\n", ex.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix mrow q8 unknown error\n");
        return -3;
    }
}
