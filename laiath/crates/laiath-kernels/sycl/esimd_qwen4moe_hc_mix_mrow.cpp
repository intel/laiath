// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// laiath_qwen4moe_hc_mix_mrow_q8: qwen4moe hyper-connection mix steps A-E over m = 1..80 independent rows in ONE
// persistent launch that reads the Q8_0 SOA hc weights once for all rows (S2 perf round 3, hc track; the MTP
// verify chunk). Integrated GPU (task 12-13 KD4): m = 2..8 `launch_o` (one pass over the weights, rows across work-groups
// and register lanes). Other devices: m = 2..5: `launch` / `launch_s` below (all rows in registers); m = 1 and m = 6..80 (task 12-10
// item KB3, batched MTP of M sessions x N rows): `launch_r` (row tiles inside the kernel), which
// laiath_qwen4moe_hc_mix_decode_q8 also uses for m >= 2. Every path is one device submission per call. Row t is, bit for bit, `laiath_qwen4moe_hc_mix_decode_q8` (esimd_qwen4moe_hc_mix_decode.cpp,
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
// mixed f32 [m, 2048]. Returns 0; -4 bad args (no launch); -5 the grid of the path for this m (m = 2..5: neither the
// 64-WG grid nor the 16-WG small-device grid of launch_s, K-M10; else the 16-WG grid of launch_r) cannot be
// co-resident on this device (no launch);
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
#include "exec_ctx.h"

extern sycl::queue& get_queue();
// m = 1 hc mix of esimd_qwen4moe_hc_mix_decode.cpp (same DLL): the no-co-residency row loop's per-row call.
extern "C" int laiath_qwen4moe_hc_mix_decode_q8(
    int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, float* mixed, float* inj_out,
    int m, int hc, int hidden, int low_rank, float eps);

namespace q4m_hc_mrow {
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
constexpr int M_MAX = 8;            // iGPU one-pass band m = 2..M_MAX (launch_o, task 12-13 KD4)
constexpr int M_MAX_P = 5;          // per-M persistent band of launch / launch_s (non-integrated devices)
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
    static_assert(M >= 2 && M <= M_MAX_P && LOW_RANK % FNWG == 0 && HIDDEN % NV == 0, "shape");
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

template <int M, int FNWG>
void launch(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
            const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq, const uint16_t* wud,
            const int8_t* wuq, float* lo_act, float* mixed, float* inj_out, float eps, uint64_t* cnt) {
    using C = Cfg<M, FNWG>;
    constexpr int SW = C::SW, FR = C::FR, NGL = C::NGL, NCOL = C::NCOL;
    const bool has_inj = wiq != nullptr;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for<MRowK<M, FNWG>>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<C::SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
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
        });
    });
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
ESIMD_INLINE void pf256(const void* p) {
    xmem::lsc_prefetch<uint64_t, 32, xmem::lsc_data_size::default_size, xmem::cache_hint::cached,
                       xmem::cache_hint::cached>(reinterpret_cast<const uint64_t*>(p));
}
ESIMD_INLINE void pf128(const void* p) {
    xmem::lsc_prefetch<uint64_t, 16, xmem::lsc_data_size::default_size, xmem::cache_hint::cached,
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
    static_assert(M >= 2 && M <= M_MAX_P && LOW_RANK % FNWG == 0 && HIDDEN % NV == 0, "shape");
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
    LAIATH_COUNT_SUBMIT();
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

// ---------------------------------------------------------------------------------------------------------------
// Row-tiled variant (task 12-10 item KB3, batched MTP draft / verify of M sessions x N rows): any m in 1..R_MAX
// rows in ONE persistent launch of FNWG_S = 16 work-groups x T = 32 threads (the launch_s grid, co-resident on PTL),
// one grid barrier. Same per-row arithmetic as launch / launch_s (row r is bit-identical to
// laiath_qwen4moe_hc_mix_decode_q8 on row r); only the schedule differs:
//   phase D (before the grid barrier), a loop over row tiles of MT = 2 rows INSIDE the kernel: pass A (per-chunk
//     sum of squares, rows in SLM slot lanes), barrier, pass B (rinv -> SLM row slot OFF_RI, bf16_rne(xn) of the
//     tile in registers, inject partials), the K-split W_down GEMV over the WG's FR = 16 rows (NB = 8 double-
//     buffered register batches of RB = 2 rows; each dequantized chunk used for every row of the tile), barrier,
//     lanes t < FR reduce and publish lo_act rows of the tile, inject WGs write inj_out rows. The W_down block of
//     a WG (128 KB) stays cache resident from tile to tile: W_down is read from DRAM once per launch.
//   arrival, W_up scales + the FPRE = 2 column register ring of this thread's NCOL = 4 columns, grid barrier.
//   phase U: a loop over row groups of GU = 3 rows: res in place of this thread's columns (every WG has read res
//     before the grid barrier), hc_pre inputs, lo rows, gates with each dequantized W_up chunk used for the group's
//     rows, collapse -> mixed. The W_up block of a WG (128 KB) is likewise cache resident from group to group.
// Tail tiles / groups: rows >= the remaining count are computed on zero inputs and never stored. lo_act row r is at
// lo_act + r * lo_stride (256 for laiath_qwen4moe_hc_mix_mrow_q8, 260 = lo_act + rinv for the decode entry).
// SLM hazards (2 barriers per tile): OFF_PART is written in pass A of tile k + 1 only after the GEMV barrier of tile
// k, which follows every pass B read of tile k; OFF_RED / OFF_INJ of tile k + 1 are written only after the pass A
// barrier of tile k + 1, which every reader of tile k passes after its read; OFF_RI row slots have one writer
// (thread 0) and are read only after the grid barrier. Every global element has one writer; fixed-order
// reductions; atomics only for the arrival counter / poll and the lo_act publish: deterministic run to run.
// ---------------------------------------------------------------------------------------------------------------
constexpr int R_MAX = 80;  // largest row count (task 12-10 BATCH_ROWS_MAX)
constexpr int MT = 2;      // rows per phase-D tile (S1/perf: MT 4 -> 2 and RB 4 -> 2 removed the 5.5 KB spill;
                           // PTL bench m = 12: ~190 -> ~121-145 us, bit-identical; launch_r only)
constexpr int GU = 3;      // rows per phase-U group

template <int MT_, int FNWG> class MRowKR;  // kernel name (residency query)

template <int FNWG>
struct CfgR {
    static constexpr int SW = 4;                // floats per SLM slot (tile row r in lane r)
    static constexpr int FR = LOW_RANK / FNWG;  // W_down rows per WG (16)
    static constexpr int RB = 2;                // rows per W_down register batch (register budget, see MT)
    static constexpr int NB = FR / RB;
    static constexpr int NGL = FR * NKC;
    static constexpr int NV = FNWG * T;
    static constexpr int NCOL = HIDDEN / NV;    // W_up columns per thread (4)
    static constexpr int FPRE = 2;
    static constexpr int PFD_MSGS = (FR - 2 * RB) * WIDE / 512;
    static constexpr int PFD_MPT = PFD_MSGS / T;
    static constexpr int OFF_PART = 0;
    static constexpr int OFF_RED = OFF_PART + NCHUNK * SW * 4;
    static constexpr int OFF_INJ = OFF_RED + FR * KS * SW * 4;
    static constexpr int OFF_RI = OFF_INJ + T * SW * 4;      // R_MAX rows x HC rinv
    static constexpr int SLM_BYTES = OFF_RI + R_MAX * HC * 4;
    static_assert(MT <= SW && LOW_RANK % FNWG == 0 && HIDDEN % NV == 0, "shape");
    static_assert(FR <= T && FNWG >= HC && FR % RB == 0 && NB >= 2 && NGL == 32, "shape");
    static_assert(NCOL % FPRE == 0 && NCOL >= FPRE && PFD_MSGS % T == 0, "shape");
};

template <int FNWG>
void launch_r(sycl::queue& q, int mode, int m, float* res, const float* block_out, const float* inj_prev,
              const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
              const uint16_t* wud, const int8_t* wuq, float* lo_act, int lo_stride, float* mixed, float* inj_out,
              float eps, uint64_t* cnt) {
    using C = CfgR<FNWG>;
    constexpr int SW = C::SW, FR = C::FR, RB = C::RB, NB = C::NB, NGL = C::NGL, NCOL = C::NCOL, FPRE = C::FPRE;
    const bool has_inj = wiq != nullptr;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for<MRowKR<MT, FNWG>>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<C::SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int ks = t;
            const bool inj_wg = has_inj && grp < HC;
            const int v = grp * T + t;

            // W_down scales of the WG's rows (one gather), W_down batches >= 2 into L3 (as launch_s)
            simd<uint16_t, NGL * 4> dsc;
            {
                simd<uint32_t, NGL> lane(0, 1);
                simd<uint32_t, NGL> row = (lane >> 1) * (uint32_t)FNWG + (uint32_t)grp;
                simd<uint32_t, NGL> off = row * (uint32_t)(DROW * 2) + (lane & 1u) * (uint32_t)(KS * 8) + (uint32_t)(ks * 8);
                simd<uint64_t, NGL> g64 = gather<uint64_t, NGL>(reinterpret_cast<const uint64_t*>(wdd), off);
                dsc = g64.template bit_cast_view<uint16_t>();
            }
#pragma unroll
            for (int k = 0; k < C::PFD_MPT; ++k) {
                const int idx = k * T + t;
                const int lr = 2 * RB + (idx >> 4);
                pf512(reinterpret_cast<const uint8_t*>(wdq) + (size_t)(lr * FNWG + grp) * WIDE + (size_t)(idx & 15) * 512);
            }

            // phase D: row tiles (per tile, as launch_s: W_down batches 0 and 1, inject rows; gamma after pass A)
            for (int r0 = 0; r0 < m; r0 += MT) {
                const int nr = (m - r0) < MT ? (m - r0) : MT;
                // Register budget (KB3 spill fix): W_down batches 0 / 1, the inject rows and gamma are NOT held in
                // registers across passes A / B (that live set spilled 5.5 KB); they are prefetched here and loaded
                // where they are used. Same values, same per-row operations: bit-identical.
#pragma unroll
                for (int b = 0; b < 2; ++b)
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        const int8_t* wp = wdq + (size_t)((b * RB + r) * FNWG + grp) * WIDE;
#pragma unroll
                        for (int i = 0; i < NKC; ++i) pf128(wp + (size_t)(ks + i * KS) * VL);
                    }
                simd<float, HC> wv[MT];
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    wv[r] = 1.0f;
                    if (r < nr) wv[r] = stream_weights(mode, inj_prev + (size_t)(r0 + r) * HC);
                }

                // pass A
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    const int s = c >> 4;
                    simd<float, SW> part = 0.0f;
#pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (r < nr) {
                            simd<float, VL> bo = 0.0f;
                            if (mode != NORM_ONLY)
                                bo = block_load<float, VL>(block_out + (size_t)(r0 + r) * HIDDEN + (size_t)(c & 15) * VL);
                            simd<float, VL> rn = rnew_chunk(mode, res + (size_t)(r0 + r) * WIDE + (size_t)c * VL, bo, float(wv[r][s]));
                            simd<float, VL> sq = rn * rn;
                            simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                            for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                            part[r] = reduce<float>(a, std::plus<>());
                        }
                    }
                    slm_block_store<float, SW>((uint32_t)(C::OFF_PART + c * SW * 4), part);
                }
                barrier();

                // pass B
                simd<float, HC> ri[MT];
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    simd<float, 16 * SW> pv = slm_block_load<float, 16 * SW>((uint32_t)(C::OFF_PART + s * 16 * SW * 4));
#pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        simd<float, 16> sv = pv.template select<16, SW>(r);
                        ri[r][s] = reduce<float>(sv, std::plus<>());
                    }
                }
#pragma unroll
                for (int r = 0; r < MT; ++r) ri[r] = 1.0f / sqrt(ri[r] * (1.0f / (float)HIDDEN) + eps);
                if (t == 0) {
#pragma unroll
                    for (int r = 0; r < MT; ++r)
                        if (r < nr) slm_block_store<float, HC>((uint32_t)(C::OFF_RI + (r0 + r) * HC * 4), ri[r]);
                }

                simd<uint16_t, VL> xbh[MT][NC];
                simd<float, 16> iacc[MT];
#pragma unroll
                for (int r = 0; r < MT; ++r) iacc[r] = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int c = t + i * T;
                    simd<float, VL> dk;
                    if (inj_wg) dk = deq<VL>(ldq128(wiq + (size_t)grp * WIDE + (size_t)c * VL), lds4(wid + (size_t)grp * DROW + (size_t)c * 4));
                    const simd<float, VL> gch = block_load<float, VL>(gamma + (size_t)c * VL);
#pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        xbh[r][i] = 0;
                        if (r < nr) {
                            simd<float, VL> bo = 0.0f;
                            if (mode != NORM_ONLY)
                                bo = block_load<float, VL>(block_out + (size_t)(r0 + r) * HIDDEN + (size_t)(c & 15) * VL);
                            simd<float, VL> rn = rnew_chunk(mode, res + (size_t)(r0 + r) * WIDE + (size_t)c * VL, bo, float(wv[r][c >> 4]));
                            simd<float, VL> xn = rn * float(ri[r][c >> 4]) * gch;
                            xbh[r][i] = to_bf16_bits<VL>(bf16_rne<VL>(xn));
                            if (inj_wg) {
                                simd<float, VL> p = xn * dk;
#pragma unroll
                                for (int cc = 0; cc < VL / 16; ++cc) iacc[r] += p.template select<16, 1>(cc * 16);
                            }
                        }
                    }
                }
                if (inj_wg) {
                    simd<float, SW> part = 0.0f;
#pragma unroll
                    for (int r = 0; r < MT; ++r) part[r] = reduce<float>(iacc[r], std::plus<>());
                    slm_block_store<float, SW>((uint32_t)(C::OFF_INJ + t * SW * 4), part);
                }

                // K-split W_down GEMV (as launch_s), every dequantized chunk used for the tile's rows
                simd<int8_t, VL> wb[2][RB][NKC];
#pragma unroll
                for (int b = 0; b < 2; ++b)
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        const int8_t* wp = wdq + (size_t)((b * RB + r) * FNWG + grp) * WIDE;
#pragma unroll
                        for (int i = 0; i < NKC; ++i) wb[b][r][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                    }
                static_for<NB>([&](auto bc) {
                    constexpr int b = decltype(bc)::value;
#pragma unroll
                    for (int r0b = 0; r0b < RB; ++r0b) {
                        const int lr = b * RB + r0b;
                        simd<float, 16> acc[MT];
#pragma unroll
                        for (int r = 0; r < MT; ++r) acc[r] = 0.0f;
#pragma unroll
                        for (int i = 0; i < NKC; ++i) {
                            simd<uint16_t, 4> s4h = dsc.template select<4, 1>(4 * (lr * NKC + i));
                            simd<float, VL> d = deq<VL>(wb[b & 1][r0b][i], h2f<4>(s4h));
#pragma unroll
                            for (int r = 0; r < MT; ++r) {
                                simd<float, VL> x = from_bf16_bits<VL>(xbh[r][i]);
                                simd<float, VL> p = d * x;
#pragma unroll
                                for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                            }
                        }
                        if constexpr (b + 2 < NB) {
                            const int8_t* wp = wdq + (size_t)((lr + 2 * RB) * FNWG + grp) * WIDE;
#pragma unroll
                            for (int i = 0; i < NKC; ++i) wb[b & 1][r0b][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                        }
                        simd<float, SW> part = 0.0f;
#pragma unroll
                        for (int r = 0; r < MT; ++r) part[r] = reduce<float>(acc[r], std::plus<>());
                        slm_block_store<float, SW>((uint32_t)(C::OFF_RED + (lr * KS + ks) * SW * 4), part);
                    }
                });
                barrier();
                if (t < FR) {
                    simd<float, SW> sum = red32<SW>((uint32_t)(C::OFF_RED + t * KS * SW * 4));
                    simd<float, SW> x = sum * 0.25f;
                    simd<float, SW> y = bf16_rne<SW>(x / (1.0f + exp(-x)));
                    simd<uint32_t, SW> lane(0, 1);
                    simd<uint32_t, SW> off = ((lane + (uint32_t)r0) * (uint32_t)lo_stride + (uint32_t)(t * FNWG + grp)) * 4u;
                    simd_mask<SW> mk = lane < (uint32_t)nr;
                    off.merge(simd<uint32_t, SW>(0u), !mk);
                    atomic_update<atomic_op::store, uint32_t, SW>((uint32_t*)lo_act, off,
                                                                  y.template bit_cast_view<uint32_t>().read(), mk);
                }
                if (inj_wg && t == 0) {
                    simd<float, SW> sum = red32<SW>((uint32_t)C::OFF_INJ);
#pragma unroll
                    for (int r = 0; r < MT; ++r)
                        if (r < nr) inj_out[(size_t)(r0 + r) * HC + grp] = sum[r];
                }
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            barrier();
            const simd<uint32_t, 1> zoff = 0;
            simd<uint64_t, 1> arrived = 0;
            if (t == 0)
                arrived = atomic_update<atomic_op::add, uint64_t, 1>(cnt, zoff, simd<uint64_t, 1>(1), simd_mask<1>(1));

            // work that does not need lo: W_up scales of this thread's columns, the W_up ring, gamma columns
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

            // grid barrier: one poller per WG
            if (t == 0) {
                const uint64_t target = (arrived[0] / (uint64_t)FNWG + 1) * (uint64_t)FNWG;
                while (atomic_update<atomic_op::load, uint64_t, 1>(cnt, zoff, simd_mask<1>(1))[0] < target) {
                }
                fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
            }
            barrier();

            // phase U: row groups
            for (int g0 = 0; g0 < m; g0 += GU) {
                const int gn = (m - g0) < GU ? (m - g0) : GU;
                if (g0 > 0) {
#pragma unroll
                    for (int c = 0; c < FPRE; ++c)
#pragma unroll
                        for (int s = 0; s < HC; ++s)
                            w[c][s] = block_load<int8_t, LOW_RANK>(wuq + (size_t)(s * HIDDEN + j0 + c) * LOW_RANK, properties{alignment<16>});
                }
                simd<float, HC * NCOL> xe[GU];  // (s, c) at s * NCOL + c
                simd<float, LOW_RANK> lo[GU];
#pragma unroll
                for (int r = 0; r < GU; ++r) {
                    xe[r] = 0.0f;
                    lo[r] = 0.0f;
                    if (r < gn) {
                        const int row = g0 + r;
                        const simd<float, HC> wvr = stream_weights(mode, inj_prev + (size_t)row * HC);
                        const simd<float, HC> rir = slm_block_load<float, HC>((uint32_t)(C::OFF_RI + row * HC * 4));
                        simd<float, NCOL> b4 = 0.0f;
                        if (mode != NORM_ONLY) b4 = block_load<float, NCOL>(block_out + (size_t)row * HIDDEN + j0, properties{alignment<4 * NCOL>});
#pragma unroll
                        for (int s = 0; s < HC; ++s) {
                            simd<float, NCOL> rr;
                            if (mode == INIT) {
                                rr = b4;
                            } else {
                                rr = block_load<float, NCOL>(res + (size_t)row * WIDE + s * HIDDEN + j0, properties{alignment<4 * NCOL>});
                                if (mode == COMBINE) rr += b4 * float(wvr[s]);
                            }
                            if (mode != NORM_ONLY)
                                block_store<float, NCOL>(res + (size_t)row * WIDE + s * HIDDEN + j0, rr, properties{alignment<4 * NCOL>});
                            xe[r].template select<NCOL, 1>(s * NCOL) = rr * float(rir[s]) * gcol[s];
                        }
#pragma unroll
                        for (int k = 0; k < LOW_RANK / 64; ++k)
                            lo[r].template select<64, 1>(k * 64) =
                                block_load<float, 64>(lo_act + (size_t)row * lo_stride + k * 64, properties{alignment<16>});
                    }
                }
                simd<float, NCOL> out[GU];
#pragma unroll
                for (int c = 0; c < NCOL; ++c) {
                    simd<float, HC> gate[GU];
#pragma unroll
                    for (int s = 0; s < HC; ++s) {
                        simd<float, 16> a[GU];
#pragma unroll
                        for (int r = 0; r < GU; ++r) a[r] = 0.0f;
                        simd<uint16_t, UROW> ws = wsc.template select<UROW, 1>((c * HC + s) * UROW);
#pragma unroll
                        for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
                            simd<uint16_t, 2> s2h = ws.template select<2, 1>(c4 * 2);
                            simd<int8_t, 64> q64 = w[c % FPRE][s].template select<64, 1>(c4 * 64);
                            simd<float, 64> dq = deq<64>(q64, h2f<2>(s2h));
#pragma unroll
                            for (int r = 0; r < GU; ++r) {
                                simd<float, 64> p = dq * lo[r].template select<64, 1>(c4 * 64);
#pragma unroll
                                for (int cc = 0; cc < 4; ++cc) a[r] += p.template select<16, 1>(cc * 16);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < GU; ++r) gate[r][s] = reduce<float>(a[r], std::plus<>());
                        if (c + FPRE < NCOL)
                            w[c % FPRE][s] = block_load<int8_t, LOW_RANK>(
                                wuq + (size_t)(s * HIDDEN + j0 + c + FPRE) * LOW_RANK, properties{alignment<16>});
                    }
#pragma unroll
                    for (int r = 0; r < GU; ++r) {
                        simd<float, HC> sig = 1.0f / (1.0f + exp(-gate[r]));
                        simd<float, HC> xv;
#pragma unroll
                        for (int s = 0; s < HC; ++s) xv[s] = xe[r][s * NCOL + c];
                        simd<float, HC> tt = xv * sig;
                        float a2 = tt[0];
                        a2 += tt[1];
                        a2 += tt[2];
                        a2 += tt[3];
                        out[r][c] = a2 * 0.25f;
                    }
                }
#pragma unroll
                for (int r = 0; r < GU; ++r)
                    if (r < gn) block_store<float, NCOL>(mixed + (size_t)(g0 + r) * HIDDEN + j0, out[r], properties{alignment<4 * NCOL>});
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// One-pass variant (task 12-13 item KD4; PTL / Xe3 iGPU only: reached from laiath_qwen4moe_hc_mix_mrow_q8 when
// laiath_gpu_is_integrated() for m = 2..M_MAX). Every m in 2..8 is ONE launch of FNWG_O = 16 work-groups x T = 32
// threads (the launch_s / launch_r grid shape, co-resident on PTL), one grid barrier, and every weight element
// (W_inject, W_down, W_up and their fp16 scales) is loaded into registers once per launch by each thread that
// consumes it and used for ALL of that thread's rows before it is discarded: no loop over row tiles or row groups
// (CfgO::NG == CfgO::NT == 1, static_assert below). Rows are batched across work-groups and register lanes:
//   m <= 4: R = 1, every WG holds all m rows (MR = m); NRG = 16 W_down row groups of FR = 16 rows, NCOL = 4;
//   m 5..8: R = 2 row halves, WG grp = h * NRG + rg holds rows h * MR .. h * MR + MR - 1 (MR = ceil(m / 2) <= 4;
//           odd m: half 1 has MR - 1 rows, its tail lane reads row m - 1 and is never stored); NRG = 8 row groups
//           of FR = 32 W_down rows, NCOL = 8 W_up columns per thread.
// The live activation set of a thread is MR <= 4 rows (phase D: bf16 xn of its K slice, 2 KB; phase U: f32 lo rows,
// 4 KB), which keeps m = 8 inside the 128-GRF budget with spill 0 (PTL AOT, KD4 design doc step 0). Each W_down / W_up /
// W_inject element is consumed by R threads (one per half, the same lane position), read from DRAM once and shared
// via L3. Phase U walks this thread's NCOL W_up columns in a runtime loop (columns, not rows: a column's HC W_up rows
// are loaded once and each dequantized chunk is used for all MR rows).
// Considered and rejected under the user rule ("THE VERIFY MUST M x N REAL MULTI TOKEN TOGETHER. CANNOT
// SERIALIZELY LOOP ONE BY ONE"):
//   launch_r: phase D walks MT = 2 row tiles and phase U walks GU = 3 row groups, reloading the W_down register
//     batches / the W_up ring per tile / group (a serial row loop inside the launch);
//   launch_s groups: phase U runs G = 3 row groups at m = 4, 5 and reloads the W_up ring for the second group;
//   launch_s at m = 8 with all rows per thread: 8 rows of bf16 xn (4 KB) + 8 lo rows exceed the 128-GRF budget, and
//     a 256-GRF build halves the resident threads, so the 512-thread grid would not be co-resident on PTL.
// Per-row arithmetic is launch_s's (row r is bit-identical to laiath_qwen4moe_hc_mix_decode_q8 on row r): the same
// pass A / B expressions, the K-split slice partials with ks = thread and the sequential 32-slice reduce, gate_one's
// c4 / c order.
// SLM hazards: OFF_PART is written in pass A and read in pass B after barrier 1; OFF_RED / OFF_INJ are written after
// barrier 1 and read after barrier 2; each slot has one writer and no slot is reused in the launch. Global: res
// element (row, s, j) is read by every WG of its half in phase D and written only after the grid barrier by the
// one thread that owns column j in that half; lo_act / inj_out / mixed elements have one writer. Atomics only for
// the arrival counter (Env::cnt slot 2, FNWG_O grid only) / poll and the lo_act publish: deterministic run to run.
// ---------------------------------------------------------------------------------------------------------------
constexpr int FNWG_O = 16;  // one-pass grid (work-groups)

template <int M> class MRowKO;  // kernel name (residency query)

template <int M>
struct CfgO {
    static constexpr int NG = 1;                // row groups a thread walks per launch (one pass)
    static constexpr int NT = 1;                // row tiles a thread walks per launch (one pass)
    static constexpr int R = M <= 4 ? 1 : 2;    // row halves (work-group sets)
    static constexpr int MR = (M + R - 1) / R;  // rows per work-group (register rows)
    static constexpr int NRG = FNWG_O / R;      // W_down row groups (WGs per half)
    static constexpr int SW = 4;                // floats per SLM slot (row r in lane r)
    static constexpr int FR = LOW_RANK / NRG;   // W_down rows per WG (16 / 32)
    static constexpr int RB = 2;                // rows per W_down register batch
    static constexpr int NB = FR / RB;          // batches (8 / 16)
    static constexpr int NGL = FR * NKC;        // scale gather lanes (32 / 64)
    static constexpr int NVH = NRG * T;         // threads per half
    static constexpr int NCOL = HIDDEN / NVH;   // W_up columns per thread (4 / 8)
    static constexpr int FPRE = 2;              // W_up columns in the register ring
    static constexpr int PFD_MSGS = (FR - 2 * RB) * WIDE / 512;  // 512 B L3 prefetch messages of batches >= 2
    static constexpr int PFD_MPT = PFD_MSGS / T;
    static constexpr int OFF_PART = 0;
    static constexpr int OFF_RED = OFF_PART + NCHUNK * SW * 4;
    static constexpr int OFF_INJ = OFF_RED + FR * KS * SW * 4;
    static constexpr int SLM_BYTES = OFF_INJ + T * SW * 4;
    static_assert(NG == 1 && NT == 1, "q4m hc-mix igpu one pass");
    static_assert(M >= 2 && M <= M_MAX && MR <= SW && R * MR >= M && FNWG_O % R == 0, "shape");
    static_assert(FR <= T && NRG >= HC && FR % RB == 0 && NB >= 2 && NGL % 32 == 0, "shape");
    static_assert(LOW_RANK % NRG == 0 && HIDDEN % NVH == 0 && NCOL % FPRE == 0 && PFD_MSGS % T == 0, "shape");
};

template <int M>
void launch_o(sycl::queue& q, int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
              const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq, const uint16_t* wud,
              const int8_t* wuq, float* lo_act, float* mixed, float* inj_out, float eps, uint64_t* cnt) {
    using C = CfgO<M>;
    constexpr int NG = C::NG, NT = C::NT;
    static_assert(NG == 1 && NT == 1, "q4m hc-mix igpu one pass");
    constexpr int SW = C::SW, MR = C::MR, NRG = C::NRG, FR = C::FR, RB = C::RB, NB = C::NB, NGL = C::NGL;
    constexpr int NCOL = C::NCOL, FPRE = C::FPRE;
    const bool has_inj = wiq != nullptr;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for<MRowKO<M>>(sycl::nd_range<1>((size_t)FNWG_O * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<C::SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int hh = grp / NRG;                         // row half
            const int rg = grp - hh * NRG;                    // W_down row group / W_up column block
            const int ks = t;
            const int r0 = hh * MR;                           // first row of this WG
            const int nr = (M - r0) < MR ? (M - r0) : MR;     // rows of this WG that are stored (>= 1)
            const bool inj_wg = has_inj && rg < HC;           // inject row rg
            const int vh = rg * T + t;                        // thread index inside the half

            // W_down scales of the WG's FR rows (row lr * NRG + rg; gathers of 32 lanes), W_down batches 0 / 1 into
            // the cache (loaded after pass B), batches >= 2 into L3
            simd<uint16_t, NGL * 4> dsc;
#pragma unroll
            for (int k = 0; k < NGL / 32; ++k) {
                simd<uint32_t, 32> lane(k * 32, 1);
                simd<uint32_t, 32> row = (lane >> 1) * (uint32_t)NRG + (uint32_t)rg;
                simd<uint32_t, 32> off = row * (uint32_t)(DROW * 2) + (lane & 1u) * (uint32_t)(KS * 8) + (uint32_t)(ks * 8);
                simd<uint64_t, 32> g64 = gather<uint64_t, 32>(reinterpret_cast<const uint64_t*>(wdd), off);
                dsc.template select<128, 1>(k * 128) = g64.template bit_cast_view<uint16_t>();
            }
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const int8_t* wp = wdq + (size_t)((b * RB + r) * NRG + rg) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) pf128(wp + (size_t)(ks + i * KS) * VL);
                }
#pragma unroll
            for (int k = 0; k < C::PFD_MPT; ++k) {
                const int idx = k * T + t;
                const int lr = 2 * RB + (idx >> 4);
                pf512(reinterpret_cast<const uint8_t*>(wdq) + (size_t)(lr * NRG + rg) * WIDE + (size_t)(idx & 15) * 512);
            }
            // row of register lane r (the tail lane of an odd-m half 1 reads row m - 1; never stored)
            int gr[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) gr[r] = (r0 + r) < M ? (r0 + r) : (M - 1);
            simd<float, HC> wv[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) wv[r] = stream_weights(mode, inj_prev + (size_t)gr[r] * HC);

            // pass A: per-chunk sum of squares of res_new, rows in slot lanes
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                const int s = c >> 4;
                simd<float, SW> part = 0.0f;
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)gr[r] * HIDDEN + (size_t)(c & 15) * VL);
                    simd<float, VL> rn = rnew_chunk(mode, res + (size_t)gr[r] * WIDE + (size_t)c * VL, bo, float(wv[r][s]));
                    simd<float, VL> sq = rn * rn;
                    simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                    for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                    part[r] = reduce<float>(a, std::plus<>());
                }
                slm_block_store<float, SW>((uint32_t)(C::OFF_PART + c * SW * 4), part);
            }
            barrier();

            // pass B: rinv per row, bf16_rne(xn) kept as bf16 bits, inject partials (inject row and gamma loaded here)
            simd<float, HC> ri[MR];
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                simd<float, 16 * SW> pv = slm_block_load<float, 16 * SW>((uint32_t)(C::OFF_PART + s * 16 * SW * 4));
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    simd<float, 16> sv = pv.template select<16, SW>(r);
                    ri[r][s] = reduce<float>(sv, std::plus<>());
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) ri[r] = 1.0f / sqrt(ri[r] * (1.0f / (float)HIDDEN) + eps);

            simd<uint16_t, VL> xbh[MR][NC];
            simd<float, 16> iacc[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) iacc[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int c = t + i * T;
                simd<float, VL> dk;
                if (inj_wg) dk = deq<VL>(ldq128(wiq + (size_t)rg * WIDE + (size_t)c * VL), lds4(wid + (size_t)rg * DROW + (size_t)c * 4));
                const simd<float, VL> gch = block_load<float, VL>(gamma + (size_t)c * VL);
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)gr[r] * HIDDEN + (size_t)(c & 15) * VL);
                    simd<float, VL> rn = rnew_chunk(mode, res + (size_t)gr[r] * WIDE + (size_t)c * VL, bo, float(wv[r][c >> 4]));
                    simd<float, VL> xn = rn * float(ri[r][c >> 4]) * gch;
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
                for (int r = 0; r < MR; ++r) part[r] = reduce<float>(iacc[r], std::plus<>());
                slm_block_store<float, SW>((uint32_t)(C::OFF_INJ + t * SW * 4), part);
            }

            // K-split W_down GEMV over the NB double-buffered batches: each W_down chunk is loaded once, dequantized
            // once and used for all MR rows
            simd<int8_t, VL> wb[2][RB][NKC];
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const int8_t* wp = wdq + (size_t)((b * RB + r) * NRG + rg) * WIDE;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) wb[b][r][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                }
            static_for<NB>([&](auto bc) {
                constexpr int b = decltype(bc)::value;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    const int lr = b * RB + rb;
                    simd<float, 16> acc[MR];
#pragma unroll
                    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) {
                        simd<uint16_t, 4> s4h = dsc.template select<4, 1>(4 * (lr * NKC + i));
                        simd<float, VL> d = deq<VL>(wb[b & 1][rb][i], h2f<4>(s4h));
#pragma unroll
                        for (int r = 0; r < MR; ++r) {
                            simd<float, VL> x = from_bf16_bits<VL>(xbh[r][i]);
                            simd<float, VL> p = d * x;
#pragma unroll
                            for (int cc = 0; cc < VL / 16; ++cc) acc[r] += p.template select<16, 1>(cc * 16);
                        }
                    }
                    if constexpr (b + 2 < NB) {
                        const int8_t* wp = wdq + (size_t)((lr + 2 * RB) * NRG + rg) * WIDE;
#pragma unroll
                        for (int i = 0; i < NKC; ++i) wb[b & 1][rb][i] = ldq128(wp + (size_t)(ks + i * KS) * VL);
                    }
                    simd<float, SW> part = 0.0f;
#pragma unroll
                    for (int r = 0; r < MR; ++r) part[r] = reduce<float>(acc[r], std::plus<>());
                    slm_block_store<float, SW>((uint32_t)(C::OFF_RED + (lr * KS + ks) * SW * 4), part);
                }
            });
            barrier();
            if (t < FR) {
                simd<float, SW> sum = red32<SW>((uint32_t)(C::OFF_RED + t * KS * SW * 4));
                simd<float, SW> x = sum * 0.25f;
                simd<float, SW> y = bf16_rne<SW>(x / (1.0f + exp(-x)));
                simd<uint32_t, SW> lane(0, 1);
                simd<uint32_t, SW> off = ((lane + (uint32_t)r0) * (uint32_t)LOW_RANK + (uint32_t)(t * NRG + rg)) * 4u;
                simd_mask<SW> mk = lane < (uint32_t)nr;
                off.merge(simd<uint32_t, SW>(0u), !mk);
                atomic_update<atomic_op::store, uint32_t, SW>((uint32_t*)lo_act, off,
                                                              y.template bit_cast_view<uint32_t>().read(), mk);
            }
            if (inj_wg && t == 0) {
                simd<float, SW> sum = red32<SW>((uint32_t)C::OFF_INJ);
#pragma unroll
                for (int r = 0; r < MR; ++r)
                    if (r < nr) inj_out[(size_t)(r0 + r) * HC + rg] = sum[r];
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
            barrier();
            const simd<uint32_t, 1> zoff = 0;
            simd<uint64_t, 1> arrived = 0;
            if (t == 0)
                arrived = atomic_update<atomic_op::add, uint64_t, 1>(cnt, zoff, simd<uint64_t, 1>(1), simd_mask<1>(1));

            // work that does not need lo: W_up scales of this thread's NCOL columns, gamma; the W_up rows are only
            // prefetched into L1 / L3 here (no register) and loaded column by column after the grid barrier
            const int j0 = vh * NCOL;
            simd<uint16_t, NCOL * HC * UROW> wsc;  // (c, s) at (c * HC + s) * UROW
#pragma unroll
            for (int c = 0; c < NCOL; ++c)
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    wsc.template select<UROW, 1>((c * HC + s) * UROW) =
                        block_load<uint16_t, UROW>(wud + (size_t)(s * HIDDEN + j0 + c) * UROW, properties{alignment<16>});
                    pf256(wuq + (size_t)(s * HIDDEN + j0 + c) * LOW_RANK);
                }
            simd<float, NCOL> gcol[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) gcol[s] = block_load<float, NCOL>(gamma + s * HIDDEN + j0, properties{alignment<16>});

            // grid barrier: one poller per WG
            if (t == 0) {
                const uint64_t target = (arrived[0] / (uint64_t)FNWG_O + 1) * (uint64_t)FNWG_O;
                while (atomic_update<atomic_op::load, uint64_t, 1>(cnt, zoff, simd_mask<1>(1))[0] < target) {
                }
                fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
            }
            barrier();

            // phase U, all MR rows at once: res in place of this thread's columns (every WG of the half read res
            // before the grid barrier), hc_pre inputs (column-major: (c, s) at c * HC + s), lo rows
            simd<float, HC * NCOL> xe[MR];
            simd<float, LOW_RANK> lo[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                xe[r] = 0.0f;
                lo[r] = 0.0f;
                if (r < nr) {
                    const int row = r0 + r;
                    simd<float, NCOL> b4 = 0.0f;
                    if (mode != NORM_ONLY) b4 = block_load<float, NCOL>(block_out + (size_t)row * HIDDEN + j0, properties{alignment<16>});
#pragma unroll
                    for (int s = 0; s < HC; ++s) {
                        simd<float, NCOL> rr;
                        if (mode == INIT) {
                            rr = b4;
                        } else {
                            rr = block_load<float, NCOL>(res + (size_t)row * WIDE + s * HIDDEN + j0, properties{alignment<16>});
                            if (mode == COMBINE) rr += b4 * float(wv[r][s]);
                        }
                        if (mode != NORM_ONLY)
                            block_store<float, NCOL>(res + (size_t)row * WIDE + s * HIDDEN + j0, rr, properties{alignment<16>});
                        xe[r].template select<NCOL, HC>(s) = rr * float(ri[r][s]) * gcol[s];
                    }
#pragma unroll
                    for (int k = 0; k < LOW_RANK / 64; ++k)
                        lo[r].template select<64, 1>(k * 64) =
                            block_load<float, 64>(lo_act + (size_t)row * LOW_RANK + k * 64, properties{alignment<16>});
                }
            }
            // hc_up + hc_pre over this thread's NCOL W_up columns (a loop over COLUMNS, not rows: each column's HC W_up
            // rows are loaded into registers once, each 64-element chunk dequantized once and used for all MR rows).
            // Runtime loop (unroll 1): fully unrolled, IGC kept the dequantized chunks of every column live and
            // spilled 12-30 KB (KD4 step 0).
            simd<float, NCOL> out[MR];
#pragma unroll 1
            for (int c = 0; c < NCOL; ++c) {
                simd<int8_t, LOW_RANK> w[HC];
#pragma unroll
                for (int s = 0; s < HC; ++s)
                    w[s] = block_load<int8_t, LOW_RANK>(wuq + (size_t)(s * HIDDEN + j0 + c) * LOW_RANK, properties{alignment<16>});
                simd<uint16_t, HC * UROW> wsc_c = wsc.template select<HC * UROW, 1>(c * HC * UROW);
                simd<float, HC> gate[MR];
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    simd<float, 16> a[MR];
#pragma unroll
                    for (int r = 0; r < MR; ++r) a[r] = 0.0f;
#pragma unroll
                    for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
                        simd<uint16_t, 2> s2h = wsc_c.template select<2, 1>(s * UROW + c4 * 2);
                        simd<int8_t, 64> q64 = w[s].template select<64, 1>(c4 * 64);
                        simd<float, 64> dq = deq<64>(q64, h2f<2>(s2h));
#pragma unroll
                        for (int r = 0; r < MR; ++r) {
                            simd<float, 64> p = dq * lo[r].template select<64, 1>(c4 * 64);
#pragma unroll
                            for (int cc = 0; cc < 4; ++cc) a[r] += p.template select<16, 1>(cc * 16);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < MR; ++r) gate[r][s] = reduce<float>(a[r], std::plus<>());
                }
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    simd<float, HC> sig = 1.0f / (1.0f + exp(-gate[r]));
                    simd<float, HC> xv = xe[r].template select<HC, 1>(c * HC);
                    simd<float, HC> tt = xv * sig;
                    float a2 = tt[0];
                    a2 += tt[1];
                    a2 += tt[2];
                    a2 += tt[3];
                    out[r][c] = a2 * 0.25f;
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r)
                if (r < nr) block_store<float, NCOL>(mixed + (size_t)(r0 + r) * HIDDEN + j0, out[r], properties{alignment<16>});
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
    uint64_t* cnt = nullptr;    // [0]: FNWG grid counter, [4]: FNWG_S grid counter (32 B apart), [6]: launch_r counter,
                                // [2]: launch_o counter (FNWG_O grid, iGPU only)
    int fits = 0;  // bit (M - 2): FNWG grid; bit (M - 2 + 4): FNWG_S grid; bit 8: launch_r (FNWG_S grid)
    int fits_o = 0;  // integrated GPU only (else 0): bit (M - 2) = one-pass grid of M = 2..M_MAX co-resident (KD4)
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
    static Env e_single;
    // Multi-card (KD2b, S9): a thread with a bound LaiathExecCtx uses its card's own counters and residency
    // verdicts (owner thread only, no lock); with no context bound, the process instance under the lock as before.
    LaiathExecCtx* mc = laiath_exec_tls_ctx;
    Env& e = mc ? laiath_exec_ext<McEnvBox<Env>>(mc, &e_single).e : e_single;
    std::unique_lock<std::mutex> lk(mu, std::defer_lock);
    if (!mc) lk.lock();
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
            fits |= resident<MRowKR<MT, FNWG_S>, FNWG_S>(q) << 8;
            if (laiath_diag_getenv("LAIATH_HC_MROW_DEBUG"))
                std::fprintf(stderr, "[LAIATH] hc_mix_mrow residency fits=0x%03x (bits 0-3: %d-WG grid m=2..5, bits 4-7: %d-WG grid, bit 8: row-tiled)\n",
                             fits, FNWG, FNWG_S);
        }
        // KD4: the one-pass grids, queried only on an integrated GPU (a discrete device keeps fits_o = 0 and its
        // env() values unchanged)
        const bool igpu = q.get_device().is_gpu() && laiath_gpu_is_integrated() == 1;
        int fo = 0;
        if (igpu) {
            fo |= resident<MRowKO<2>, FNWG_O>(q) << 0;
            fo |= resident<MRowKO<3>, FNWG_O>(q) << 1;
            fo |= resident<MRowKO<4>, FNWG_O>(q) << 2;
            fo |= resident<MRowKO<5>, FNWG_O>(q) << 3;
            fo |= resident<MRowKO<6>, FNWG_O>(q) << 4;
            fo |= resident<MRowKO<7>, FNWG_O>(q) << 5;
            fo |= resident<MRowKO<8>, FNWG_O>(q) << 6;
        }
        uint64_t* c = nullptr;
        if (fits || fo) {
            c = sycl::malloc_device<uint64_t>(8, q);
            if (c) q.memset(c, 0, 8 * sizeof(uint64_t)).wait();
        }
        e.cnt = c;
        e.fits = c ? fits : 0;
        e.fits_o = c ? fo : 0;
        if (igpu && laiath_diag_getenv("LAIATH_HC_MROW_DEBUG"))
            std::fprintf(stderr, "[LAIATH] hc_mix_mrow residency effective=0x%04x onepass_m2_8=%d (bits 0-8: as fits after the "
                         "counter gate, bits 9-15: %d-WG one-pass grid m=2..%d)\n",
                         (unsigned)(e.fits | (e.fits_o << 9)), (c && e.fits_o == (1 << (M_MAX - 1)) - 1) ? 1 : 0, FNWG_O, M_MAX);
        e.ctx = new sycl::context(q.get_context());
        e.dev = new sycl::device(q.get_device());
    }
    return e;
}

struct Range {
    const void* p;
    size_t n;
};
// Bit k of a residency mask; k outside [0, 31) reads as not set (no shift by a negative or >= width amount).
inline bool mask_bit(int v, int k) {
    return k >= 0 && k < 31 && ((v >> k) & 1) != 0;
}
inline bool overlap(const Range& a, const Range& b) {
    if (!a.p || !b.p) return false;
    const uintptr_t a0 = (uintptr_t)a.p, b0 = (uintptr_t)b.p;
    return a0 < b0 + b.n && b0 < a0 + a.n;
}

// LAIATH_Q4M_HC_MROW_ROWLOOP=1 (debug-fault): every m-row call takes the no-co-residency row loop below, as a
// device whose persistent grids are not co-resident does (test hook for that branch on PTL / LNL 140V).
bool force_rowloop() {
    static const bool on = [] {
        const char* v = laiath_diag_getenv("LAIATH_Q4M_HC_MROW_ROWLOOP");
        return v && v[0] == '1' && v[1] == 0;
    }();
    return on;
}

// No-co-residency fallback (task 12-10, kernel-debug-handoff-5: the Arc 130V cannot hold the 16-WG persistent grids):
// row r runs laiath_qwen4moe_hc_mix_decode_q8 with m = 1 on row r's slices, which is the definition of every m-row
// output (rows bit-identical to the m = 1 call by construction; 2 submissions per row, or 1 when the m = 1 fused
// kernel is resident). lo_stride >= LOW_RANK + HC: the m = 1 scratch (lo_act + rinv) is row r's own slice. Smaller
// stride (the mrow entry, LOW_RANK): the m = 1 call uses a private [LOW_RANK + HC] device scratch and lo_act of
// row r is copied to its slice (one more submission per row). Returns 0 or the first nonzero m = 1 rc.
int rows_loop_q8(sycl::queue& q, int mode, int m, float* res, const float* block_out, const float* inj_prev,
                 const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
                 const uint16_t* wud, const int8_t* wuq, float* lo_act, int lo_stride, float* mixed, float* inj_out,
                 float eps) {
    constexpr int SCR = LOW_RANK + HC;
    static std::mutex mu;
    static float* tmp = nullptr;
    static sycl::context* tctx = nullptr;
    float* scr_tmp = nullptr;
    if (lo_stride < SCR) {
        std::lock_guard<std::mutex> lk(mu);
        if (!tmp || *tctx != q.get_context()) {
            tmp = sycl::malloc_device<float>(SCR, q);
            tctx = new sycl::context(q.get_context());
        }
        if (!tmp) return -2;
        scr_tmp = tmp;
    }
    for (int r = 0; r < m; ++r) {
        LAIATH_COUNT_SUBMIT();  // KD4: a device row loop shows in the submit-site count (launches-flat)
        const size_t rr = (size_t)r;
        float* scr = scr_tmp ? scr_tmp : lo_act + rr * (size_t)lo_stride;
        const int rc = laiath_qwen4moe_hc_mix_decode_q8(
            mode, res + rr * WIDE, block_out ? block_out + rr * HIDDEN : nullptr, inj_prev ? inj_prev + rr * HC : nullptr,
            gamma, wid, wiq, wdd, wdq, wud, wuq, scr, mixed + rr * HIDDEN, inj_out ? inj_out + rr * HC : nullptr,
            1, HC, HIDDEN, LOW_RANK, eps);
        if (rc != 0) return rc;
        if (scr_tmp) q.memcpy(lo_act + rr * (size_t)lo_stride, scr_tmp, (size_t)LOW_RANK * sizeof(float));
    }
    return 0;
}

// Row-tiled launch for 1 <= m <= R_MAX on validated arguments (callers: the mrow entry below for m = 1 and
// m > M_MAX, laiath_qwen4moe_hc_mix_decode_q8 for m >= 2 with lo_stride 260). Not exported. Returns 0 (one
// submission; the row loop above when the grid is not co-resident or LAIATH_Q4M_HC_MROW_ROWLOOP=1) or the row
// loop's nonzero rc; SYCL / std exceptions propagate to the caller's handler.
int launch_rows_q8(sycl::queue& q, int mode, int m, float* res, const float* block_out, const float* inj_prev,
                   const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
                   const uint16_t* wud, const int8_t* wuq, float* lo_act, int lo_stride, float* mixed, float* inj_out,
                   float eps) {
    const Env& e = env(q);
    if (mode != COMBINE) inj_prev = nullptr;
    if (mode == NORM_ONLY) block_out = nullptr;
    if (force_rowloop() || !((e.fits >> 8) & 1))
        return rows_loop_q8(q, mode, m, res, block_out, inj_prev, gamma, wid, wiq, wdd, wdq, wud, wuq, lo_act, lo_stride,
                            mixed, inj_out, eps);
    launch_r<FNWG_S>(q, mode, m, res, block_out, inj_prev, gamma, wid, wiq, wdd, wdq, wud, wuq, lo_act, lo_stride, mixed,
                     inj_out, eps, e.cnt + 6);
    return 0;
}

} // namespace q4m_hc_mrow

extern "C" LAIATH_API
int laiath_qwen4moe_hc_mix_mrow_q8(
    int mode, int m, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, float* mixed, float* inj_out,
    int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_mrow;
    if (hc != HC || hidden != HIDDEN || low_rank != LOW_RANK) return -4;
    if (m < 1 || m > R_MAX) return -4;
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
        // KD4: on the integrated GPU m = 2..M_MAX take the one-pass path; m = 1 and m > M_MAX stay on launch_r
        const bool igpu = laiath_gpu_is_integrated() == 1;
        if (m == 1 || m > (igpu ? M_MAX : M_MAX_P))
            return launch_rows_q8(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q,
                                  w_up_d, w_up_q, scratch, LOW_RANK, mixed, inj_out, eps);
        const Env& e = env(q);
        if (force_rowloop())
            return rows_loop_q8(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q,
                                w_up_d, w_up_q, scratch, LOW_RANK, mixed, inj_out, eps);
        if (igpu) {
            // one launch per call at every m = 2..8 (e.fits_o is 0 without a counter); a grid that is not co-resident
            // (LNL / Arc 130V) runs the per-row decode mix (same bits, never -5; visible in the submit count)
            if (!mask_bit(e.fits_o, m - 2))
                return rows_loop_q8(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d,
                                    w_down_q, w_up_d, w_up_q, scratch, LOW_RANK, mixed, inj_out, eps);
            uint64_t* co = e.cnt + 2;
            switch (m) {
                case 2: launch_o<2>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q, scratch, mixed, inj_out, eps, co); break;
                case 3: launch_o<3>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q, scratch, mixed, inj_out, eps, co); break;
                case 4: launch_o<4>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q, scratch, mixed, inj_out, eps, co); break;
                case 5: launch_o<5>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q, scratch, mixed, inj_out, eps, co); break;
                case 6: launch_o<6>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q, scratch, mixed, inj_out, eps, co); break;
                case 7: launch_o<7>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q, scratch, mixed, inj_out, eps, co); break;
                case 8: launch_o<8>(q, mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q, scratch, mixed, inj_out, eps, co); break;
                default: return -4;
            }
            return 0;
        }
        const bool big = mask_bit(e.fits, m - 2);
        if (!big) {
            if (!mask_bit(e.fits, m - 2 + 4))
                return rows_loop_q8(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d,
                                    w_down_q, w_up_d, w_up_q, scratch, LOW_RANK, mixed, inj_out, eps);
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
