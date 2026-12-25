// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// laiath_qwen4moe_hc_mix_rrow_q8 (task 12-11 S2 KR-K1c, B70 / dGPU ragged DFlash2 verify): qwen4moe hyper-connection
// mix steps A-E over R = 1..32 independent rows (the rows of up to 4 sessions x 8) in ONE persistent launch of the
// 64-WG grid that reads the Q8_0 SOA hc weights once for all rows. Row r is, bit for bit,
// `laiath_qwen4moe_hc_mix_decode_q8` (esimd_qwen4moe_hc_mix_decode.cpp, fused path) on row r's res / block_out /
// inj_prev / scratch / mixed / inj_out, and so also row r of `laiath_qwen4moe_hc_mix_mrow_q8_dgpu` (the solo verify's
// m-row mix): every per-row value goes through the same expressions in the same order as those kernels (residual
// combine, the per-chunk RMS partials and their 16-value reduce, rinv, bf16_rne(xn), the K-split W_down GEMV with
// ks = thread and the sequential 32-slice reduce, silu / bf16_rne, the inject dot product with the unrounded xn and
// its sequential 32-thread reduce, gate_one's 16-lane running sum over c4 then c, sigmoid and the hc_pre collapse);
// only which thread / work-group computes each value differs, which does not change any per-element operation order.
//
// Existing entries considered (plan rule: extend by a parameter or sentinel first):
//   - laiath_qwen4moe_hc_mix_mrow_q8_dgpu (main's B70 kernel, the S1 solo verify): m = 2..20 only, m > 5 runs one
//     launch PER row group of 2..4 rows (a host loop around submits, which C-S2-LAUNCH forbids), and its templates
//     spill on the B70 JIT (KR-K0: MRowK<4,64> 832 B, MRowK<5,64> 2368 B). Its file is a verbatim copy of origin/main
//     (header: "Do not edit the body"), so the row range cannot be widened there.
//   - the iGPU laiath_qwen4moe_hc_mix_mrow_q8 `launch_r` (KB3, one launch for 1..80 rows): one launch for all
//     rows like this file, but tuned for the 16-WG PTL grid (FR = 16 W_down rows and NCOL = 4 columns per thread, W_up ring) and
//     reached on B70 only through a wrapper that routes every non-PTL device to the dGPU kernel;
//     a 64-WG launch_r instance does not satisfy its static layout (NCOL = 1 < FPRE = 2).
//   So this is a new file with one new symbol; neither existing kernel changes.
//
// Structure (FNWG = 32 work-groups of T = 64 threads = one WG per Xe core, all co-resident, 2048 threads; the 64 x 32
// shape of KR-K1c is the same code with Q4M_HC_RROW_FNWG = 64; 3 grid barriers per call; KR-K1c redesign t459 after
// the first schedule re-read every row 64x and spilled 3072 B). With FNWG = 32 a WG owns a whole K slice: threads
// 0..31 run the W_down rows of output half 0, threads 32..63 those of half 1, and the slice's chunk-partial reduce,
// rinv and xn / bf16_rne(xn) are formed once per WG in SLM and shared by both halves (and the inject partials):
//   phase A (rows x chunks over the grid, thread = (row, chunk)): the per-chunk sum of squares of the residual
//     combine (rn) -> part_g [R, 64] in the internal scratch. Each row's res / block_out is read once by the grid.
//   grid barrier 1, split into arrival and poll; in the window between them every thread issues register-free cache
//     prefetches (PF_STAGES >= 1) of the read-only bytes phase B loads next: its W_down Q8_0 rows + f16 scales, the
//     inject WGs' W_inject rows + scales and the gamma slice (never res_new / part_g / slice partials: cross-WG data
//     stays L1-uncached). A release fence waits for loads in flight, so nothing is issued before the arrival.
//   phase B (K slice ks = grp % 32; output half = t / 32 at FNWG = 32, grp / 32 at FNWG = 64; the slice is exactly
//     the m = 1 kernel's thread ks: chunks ks and ks + 32): row tiles of MT = 32: item (row r = item / 2, chunk
//     i = item % 2), item = t + xq * T, reduces the row's 16 chunk partials per stream (rinv), forms xn of its chunk
//     and puts xn (f32, inject) and bf16_rne(xn) (GEMV) in SLM; barrier; inject WGs (every WG at FNWG = 32, half 0 at
//     FNWG = 64) write the slice's inject partials [R, 32, 4]; every thread runs the
//     slice GEMV of its 4 W_down rows (dequantized once per call, kept as bf16 bits) and writes the slice partials
//     [R, 32, 256]; barrier (SLM reuse).
//   grid barrier 2.
//   phase C (thread = (row, 16 outputs)): the sequential ks = 0..31 reduce, * 0.25, silu, bf16_rne -> lo_act rows;
//     inject rows: sequential reduce -> inj_out.
//   arrival 2 / poll 2: with PF_STAGES = 2 the window prefetches this thread's phase-U W_up column + scales.
//   arrival 3; this thread's W_up column + scales + gamma into registers; wait 3.
//   phase U: a loop over balanced row groups of at most GU rows (GU = GU_LO for R <= R_SWITCH, else GU_HI: two
//     instantiations of the same kernel chosen on the host from R; same grid, counters and generation arithmetic):
//     res in place of this thread's column (every res read of the call is before barrier 2), hc_pre inputs, gates over 64-float lo chunks streamed per c4 (each dequantized W_up chunk used
//     for every row of the group), collapse -> mixed.
// Every per-row value is the m = 1 kernel's expression in the same order: chunk partials (16-lane slice sums, then
// the 16-lane reduce), the 16-partial reduce per stream, the K-split GEMV and inject partials per slice (i then cc),
// their sequential 32-slice reduces, gate_one's order; only which thread computes a value changes.
// Hazards: cross-WG data (part_g, ri_g, slice partials, lo_act) is written with L1-uncached stores before a grid
// barrier (global fence + arrival) and read with L1-uncached loads after it; SLM of tile k + 1 is written only after
// the closing barrier of tile k. Every global element has one writer, every reduction a fixed order, atomics only for
// the arrival counter: deterministic run to run.
//
// Layouts (row stride in elements): res f32 [R, 4 * 2048], block_out f32 [R, 2048] (null for NORM_ONLY), inj_prev f32
// [R, 4] (read in COMBINE), inj_out f32 [R, 4] (written when w_inject is set), gamma f32 [4 * 2048] (shared), Q8_0 SOA
// weights as for laiath_qwen4moe_hc_mix_decode_q8 (shared), scratch f32 [R, 256] (lo_act rows), mixed f32 [R, 2048].
// Returns 0 (one device submission); -4 bad args (no launch); -5 the grid cannot be co-resident on this device
// (no launch); -1/-2/-3 SYCL / std / foreign exception.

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

namespace q4m_hc_rrow {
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
constexpr int KS = 32;              // K slices
constexpr int HT = 32;              // threads per output half (= KS)
constexpr int VL = 128;             // elements per chunk
constexpr int NCHUNK = WIDE / VL;   // 64
constexpr int NKC = NCHUNK / KS;    // GEMV chunks per thread per row (2)
constexpr int R_MAX = 32;           // rows per call (R_SERVE_MAX: 4 sessions x 8 rows)
static_assert(NKC == 2 && HIDDEN / VL == 16, "shape");

// Schedule: rows per phase-U group, picked per call from R (a shape ladder on a run-time key; both arms are the same
// algorithm, only the compile-time group width differs; every value gives the same bits: the per-row operations do
// not depend on the grouping). R <= R_SWITCH runs the GU_LO instantiation, larger R the GU_HI one; the rows are split
// into ceil(R / GU) balanced groups (sizes differ by at most 1, never above GU, so no lone 1-row tail). Build-time
// knobs for the tuning bench only; the shipped values are the defaults.
#ifndef Q4M_HC_RROW_GU_LO
#define Q4M_HC_RROW_GU_LO 4
#endif
#ifndef Q4M_HC_RROW_GU_HI
#define Q4M_HC_RROW_GU_HI 3
#endif
#ifndef Q4M_HC_RROW_R_SWITCH
#define Q4M_HC_RROW_R_SWITCH 12
#endif
constexpr int GU_LO = Q4M_HC_RROW_GU_LO;
constexpr int GU_HI = Q4M_HC_RROW_GU_HI;
constexpr int R_SWITCH = Q4M_HC_RROW_R_SWITCH;

// Launch shape (build-time knob for the tuning bench; every value gives the same bits): FNWG work-groups, all
// co-resident, 2048 threads in total. FNWG = 32: one WG per Xe core of 64 threads, both output halves of K slice
// ks = grp in one WG (threads 0..31 = half 0, 32..63 = half 1). FNWG = 64: 64 WGs of 32 threads, WG = (ks = grp % 32,
// half = grp / 32).
#ifndef Q4M_HC_RROW_FNWG
#define Q4M_HC_RROW_FNWG 32
#endif
constexpr int FNWG = Q4M_HC_RROW_FNWG;
constexpr int NV = 2048;                    // threads in the grid
constexpr int T = NV / FNWG;                // threads per WG
static_assert(FNWG == 32 || FNWG == 64, "launch shape");
// Phase-B row tile (rows of xn staged in SLM per tile; any value gives the same bits)
#ifndef Q4M_HC_RROW_MT
#define Q4M_HC_RROW_MT 32
#endif
constexpr int MT = Q4M_HC_RROW_MT;
constexpr int XI = (MT * NKC + T - 1) / T;  // (row, chunk) xn items per thread per tile
constexpr int IQ = (MT * HC + T - 1) / T;   // inject (row, stream) items per thread per tile
constexpr int OPT = LOW_RANK / 2 / HT;      // W_down rows per thread in phase B (an output half of 128 rows): 4
constexpr int CNT_OFF = FNWG == 64 ? 0 : 8; // arrival counter per grid size (64 B padded)
constexpr int OFF_XN = 0;                               // SLM xn f32 [MT][NKC][VL]
constexpr int OFF_XB = OFF_XN + MT * NKC * VL * 4;      // SLM bf16_rne(xn) bits [MT][NKC][VL]
constexpr int SLM_BYTES = OFF_XB + MT * NKC * VL * 2;   // 48 KB at MT = 32
// internal device scratch (floats), allocated once per context
constexpr size_t S_PART = 0;                                    // [R_MAX, NCHUNK] chunk partials
constexpr size_t S_RI = S_PART + (size_t)R_MAX * NCHUNK;        // [R_MAX, HC] rinv
constexpr size_t S_INJ = S_RI + (size_t)R_MAX * HC;             // [R_MAX, KS, HC] inject slice partials
constexpr size_t S_GP = S_INJ + (size_t)R_MAX * KS * HC;        // [R_MAX, KS, LOW_RANK] GEMV slice partials
constexpr size_t S_TOTAL = S_GP + (size_t)R_MAX * KS * LOW_RANK;
// Negative control: a group size outside 1..4 (the register budget) must not compile.
static_assert(GU_LO >= 1 && GU_LO <= 4 && GU_HI >= 1 && GU_HI <= 4, "schedule: GU must be in 1..4");
static_assert(HIDDEN == NV && FNWG * T == NV && OPT * HT * 2 == LOW_RANK && FNWG >= HC && T % HT == 0 && MT >= 1
              && NCHUNK * R_MAX == NV && R_MAX * (LOW_RANK / 16) <= NV / 2, "shape");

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
// Prefetch schedule (build-time knobs for the tuning bench; every value gives the same bits): PF_STAGES 0 = none,
// 1 = phase-B weights in the grid-barrier-1 hand-off window, 2 = also phase-U W_up column in barrier 2's window.
#ifndef PF_STAGES
#define PF_STAGES 1
#endif
#ifndef PF_L1
#define PF_L1 1
#endif
// Register-free cache prefetch of read-only weight / gamma bytes (never of cross-WG data). PF_L1 = 0: L1 uncached + L2
// (L3) cached; PF_L1 = 1: L1 cached + L2 cached. Only cache residency changes, no value and no load order of a phase.
template <int VS, int A>
ESIMD_INLINE void pf(const void* p) {
    if constexpr (PF_L1)
        prefetch<uint32_t, VS>((const uint32_t*)p, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<A>});
    else
        prefetch<uint32_t, VS>((const uint32_t*)p, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<A>});
}
ESIMD_INLINE simd<float, 4> lds4(const uint16_t* p) {
    return h2f<4>(block_load<uint16_t, 4>(p, properties{alignment<8>}));
}

// cross-work-group data: L1-uncached loads / stores (the value goes through L2, visible after the grid barrier)
template <int N, int A>
ESIMD_INLINE simd<float, N> ldx(const float* p) {
    return block_load<float, N>(p, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<A>});
}
template <int N, int A>
ESIMD_INLINE void stx(float* p, simd<float, N> v) {
    block_store<float, N>(p, v, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>, alignment<A>});
}

// grid barrier: arrival (global fence, WG barrier, one atomic add per WG; returns the target of this generation,
// generation = old / FNWG on the monotonic counter) and wait (one poller per WG, then the WG barrier)
ESIMD_INLINE uint64_t grid_arrive(uint64_t* cnt0, int t) {
    uint64_t* cnt = cnt0 + CNT_OFF;
    fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
    barrier();
    uint64_t target = 0;
    if (t == 0) {
        const simd<uint32_t, 1> zoff = 0;
        simd<uint64_t, 1> old = atomic_update<atomic_op::add, uint64_t, 1>(cnt, zoff, simd<uint64_t, 1>(1), simd_mask<1>(1));
        target = (old[0] / (uint64_t)FNWG + 1) * (uint64_t)FNWG;
    }
    return target;
}
ESIMD_INLINE void grid_wait(uint64_t* cnt0, int t, uint64_t target) {
    uint64_t* cnt = cnt0 + CNT_OFF;
    if (t == 0) {
        const simd<uint32_t, 1> zoff = 0;
        while (atomic_update<atomic_op::load, uint64_t, 1>(cnt, zoff, simd_mask<1>(1))[0] < target) {
        }
        fence<fence_mask::global_coherent_fence | fence_mask::l1_flush_ro_data>();
    }
    barrier();
}

template <int GU_> class HcRRowK;  // kernel name (residency query)

template <int GU>
void launch(sycl::queue& q, int mode, int m, float* res, const float* block_out, const float* inj_prev,
            const float* gamma, const uint16_t* wid, const int8_t* wiq, const uint16_t* wdd, const int8_t* wdq,
            const uint16_t* wud, const int8_t* wuq, float* lo_act, float* mixed, float* inj_out, float eps,
            uint64_t* cnt, float* scr) {
    const bool has_inj = wiq != nullptr;
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        h.parallel_for<HcRRowK<GU>>(sycl::nd_range<1>((size_t)FNWG * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<SLM_BYTES>();
            const int t = (int)it.get_local_id(0);
            const int grp = (int)it.get_group(0);
            const int gt = grp * T + t;
            float* part_g = scr + S_PART;
            float* ri_g = scr + S_RI;
            float* inj_p = scr + S_INJ;
            float* gp = scr + S_GP;
            // ---- phase A: thread = (row, chunk), chunk sum of squares
            {
                const int row = gt / NCHUNK, c = gt % NCHUNK;
                if (row < m) {
                    const simd<float, HC> wv = stream_weights(mode, inj_prev + (size_t)row * HC);
                    simd<float, VL> bo = 0.0f;
                    if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)row * HIDDEN + (size_t)(c & 15) * VL);
                    simd<float, VL> rn = rnew_chunk(mode, res + (size_t)row * WIDE + (size_t)c * VL, bo, float(wv[c >> 4]));
                    simd<float, VL> sq = rn * rn;
                    simd<float, 16> a = sq.template select<16, 1>(0);
#pragma unroll
                    for (int cc = 1; cc < VL / 16; ++cc) a += sq.template select<16, 1>(cc * 16);
                    stx<1, 4>(part_g + (size_t)row * NCHUNK + c, simd<float, 1>(reduce<float>(a, std::plus<>())));
                }
            }
            const uint64_t target1 = grid_arrive(cnt, t);

            const int ks = grp % KS;
            const int half = FNWG == 64 ? grp / KS : t / HT;  // output half of this thread's W_down rows
            const int hw = FNWG == 64 ? grp / KS : 0;         // WG-level role: half 0 owns ri_g and the inject partials
            const int o0 = half * (LOW_RANK / 2) + (t % HT) * OPT;
            const bool inj_wg = has_inj && hw == 0;
            // hand-off window of barrier 1 (after the arrival, before the poll): prefetch what phase B will load
            if constexpr (PF_STAGES >= 1) {
#pragma unroll
                for (int jj = 0; jj < OPT; ++jj) {
#pragma unroll
                    for (int i = 0; i < NKC; ++i) {
                        const int c = ks + i * KS;
                        pf<VL / 4, 16>(wdq + (size_t)(o0 + jj) * WIDE + (size_t)c * VL);
                        pf<2, 8>(wdd + (size_t)(o0 + jj) * DROW + (size_t)c * 4);
                    }
                }
                if (inj_wg && t < HC * NKC) {
                    const int s = t / NKC, c = ks + (t % NKC) * KS;
                    pf<VL / 4, 16>(wiq + (size_t)s * WIDE + (size_t)c * VL);
                    pf<2, 8>(wid + (size_t)s * DROW + (size_t)c * 4);
                }
                if (t >= 8 && t < 16) {
                    const int k = t - 8, c = ks + (k / 4) * KS;
                    pf<16, 16>(gamma + (size_t)c * VL + (k % 4) * 16);
                }
            }
            grid_wait(cnt, t, target1);

            // ---- phase B: WG = (K slice, output half)
            simd<uint16_t, VL> wdb[OPT][NKC];  // dequantized W_down (bf16-rounded, so its bf16 bits are exact)
#pragma unroll
            for (int jj = 0; jj < OPT; ++jj) {
#pragma unroll
                for (int i = 0; i < NKC; ++i) {
                    const int c = ks + i * KS;
                    wdb[jj][i] = to_bf16_bits<VL>(deq<VL>(ldq128(wdq + (size_t)(o0 + jj) * WIDE + (size_t)c * VL),
                                                          lds4(wdd + (size_t)(o0 + jj) * DROW + (size_t)c * 4)));
                }
            }
            for (int r0 = 0; r0 < m; r0 += MT) {
                const int nr = (m - r0) < MT ? (m - r0) : MT;
#pragma unroll
                for (int xq = 0; xq < XI; ++xq) {
                    const int item = t + xq * T;
                    if (MT * NKC % T != 0 && item >= MT * NKC) continue;
                    const int r = item / NKC, i = item % NKC, row = r0 + r, c = ks + i * KS;
                    simd<float, VL> xn = 0.0f;
                    if (r < nr) {
                        simd<float, NCHUNK> pp = ldx<NCHUNK, 16>(part_g + (size_t)row * NCHUNK);
                        simd<float, HC> ri;
#pragma unroll
                        for (int s = 0; s < HC; ++s) {
                            simd<float, 16> sv = pp.template select<16, 1>(s * 16);
                            ri[s] = reduce<float>(sv, std::plus<>());
                        }
                        ri = 1.0f / sqrt(ri * (1.0f / (float)HIDDEN) + eps);
                        if (ks == 0 && hw == 0 && i == 0) stx<HC, 16>(ri_g + (size_t)row * HC, ri);
                        const simd<float, HC> wv = stream_weights(mode, inj_prev + (size_t)row * HC);
                        simd<float, VL> bo = 0.0f;
                        if (mode != NORM_ONLY) bo = block_load<float, VL>(block_out + (size_t)row * HIDDEN + (size_t)(c & 15) * VL);
                        simd<float, VL> rn = rnew_chunk(mode, res + (size_t)row * WIDE + (size_t)c * VL, bo, float(wv[c >> 4]));
                        const simd<float, VL> gch = block_load<float, VL>(gamma + (size_t)c * VL);
                        xn = rn * float(ri[c >> 4]) * gch;
                    }
                    slm_block_store<float, VL>((uint32_t)(OFF_XN + (r * NKC + i) * VL * 4), xn);
                    slm_block_store<uint16_t, VL>((uint32_t)(OFF_XB + (r * NKC + i) * VL * 2), to_bf16_bits<VL>(bf16_rne<VL>(xn)));
                }
                barrier();
                if (inj_wg) {
#pragma unroll
                    for (int qq = 0; qq < IQ; ++qq) {
                        const int k = t + qq * T, r = k / HC, s = k % HC;
                        if (k < MT * HC && r < nr) {
                            simd<float, 16> iacc = 0.0f;
#pragma unroll
                            for (int i = 0; i < NKC; ++i) {
                                const int c = ks + i * KS;
                                simd<float, VL> dk = deq<VL>(ldq128(wiq + (size_t)s * WIDE + (size_t)c * VL),
                                                             lds4(wid + (size_t)s * DROW + (size_t)c * 4));
                                simd<float, VL> xn = slm_block_load<float, VL>((uint32_t)(OFF_XN + (r * NKC + i) * VL * 4));
                                simd<float, VL> p = xn * dk;
#pragma unroll
                                for (int cc = 0; cc < VL / 16; ++cc) iacc += p.template select<16, 1>(cc * 16);
                            }
                            stx<1, 4>(inj_p + ((size_t)(r0 + r) * KS + ks) * HC + s, simd<float, 1>(reduce<float>(iacc, std::plus<>())));
                        }
                    }
                }
                for (int r = 0; r < nr; ++r) {
                    simd<float, 16> acc[OPT];
#pragma unroll
                    for (int jj = 0; jj < OPT; ++jj) acc[jj] = 0.0f;
#pragma unroll
                    for (int i = 0; i < NKC; ++i) {
                        simd<float, VL> x = from_bf16_bits<VL>(slm_block_load<uint16_t, VL>((uint32_t)(OFF_XB + (r * NKC + i) * VL * 2)));
#pragma unroll
                        for (int jj = 0; jj < OPT; ++jj) {
                            simd<float, VL> d = from_bf16_bits<VL>(wdb[jj][i]);
                            simd<float, VL> p = d * x;
#pragma unroll
                            for (int cc = 0; cc < VL / 16; ++cc) acc[jj] += p.template select<16, 1>(cc * 16);
                        }
                    }
                    simd<float, OPT> part;
#pragma unroll
                    for (int jj = 0; jj < OPT; ++jj) part[jj] = reduce<float>(acc[jj], std::plus<>());
                    stx<OPT, 16>(gp + ((size_t)(r0 + r) * KS + ks) * LOW_RANK + o0, part);
                }
                barrier();  // the next tile rewrites the SLM rows
            }
            const uint64_t target2 = grid_arrive(cnt, t);
            if constexpr (PF_STAGES >= 2) {
                // hand-off window of barrier 2: this thread's phase-U W_up column (the register preload after arrival 3 hits cache)
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    pf<LOW_RANK / 4, 16>(wuq + (size_t)(s * HIDDEN + gt) * LOW_RANK);
                    pf<UROW / 2, 16>(wud + (size_t)(s * HIDDEN + gt) * UROW);
                }
            }
            grid_wait(cnt, t, target2);

            // ---- phase C: thread = (row, 16 outputs): sequential slice reduce, silu, bf16 -> lo_act; inject rows
            if (gt < m * (LOW_RANK / 16)) {
                const int row = gt / (LOW_RANK / 16), ob = gt % (LOW_RANK / 16);
                const float* base = gp + (size_t)row * KS * LOW_RANK + ob * 16;
                simd<float, 16> sum = ldx<16, 16>(base);
#pragma unroll
                for (int k = 1; k < KS; ++k) sum += ldx<16, 16>(base + (size_t)k * LOW_RANK);
                simd<float, 16> x = sum * 0.25f;
                simd<float, 16> y = bf16_rne<16>(x / (1.0f + exp(-x)));
                stx<16, 16>(lo_act + (size_t)row * LOW_RANK + ob * 16, y);
            }
            if (has_inj && gt >= NV / 2 && gt < NV / 2 + m) {
                const int row = gt - NV / 2;
                const float* base = inj_p + (size_t)row * KS * HC;
                simd<float, HC> sum = ldx<HC, 16>(base);
#pragma unroll
                for (int k = 1; k < KS; ++k) sum += ldx<HC, 16>(base + (size_t)k * HC);
#pragma unroll
                for (int s = 0; s < HC; ++s) inj_out[(size_t)row * HC + s] = sum[s];
            }
            const uint64_t target3 = grid_arrive(cnt, t);

            // work that does not need lo: this thread's W_up column (all HC rows) + scales, gamma of the column
            const int j = gt;  // W_up column (NCOL = 1)
            simd<int8_t, LOW_RANK> w[HC];
            simd<uint16_t, UROW> wsc[HC];
            simd<float, HC> gcol;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                wsc[s] = block_load<uint16_t, UROW>(wud + (size_t)(s * HIDDEN + j) * UROW, properties{alignment<16>});
                w[s] = block_load<int8_t, LOW_RANK>(wuq + (size_t)(s * HIDDEN + j) * LOW_RANK, properties{alignment<16>});
                gcol[s] = block_load<float, 1>(gamma + s * HIDDEN + j, properties{alignment<4>})[0];
            }
            grid_wait(cnt, t, target3);

            // ---- phase U: row groups
            // balanced row groups: ng = ceil(m / GU) groups, the first (m % ng) of size m / ng + 1, the rest m / ng
            const int ng = (m + GU - 1) / GU, gbase = m / ng, grem = m % ng;
            for (int g = 0; g < ng; ++g) {
                const int gn = gbase + (g < grem ? 1 : 0);
                const int g0 = g * gbase + (g < grem ? g : grem);
                simd<float, HC> xe[GU];
#pragma unroll
                for (int r = 0; r < GU; ++r) {
                    xe[r] = 0.0f;
                    if (r < gn) {
                        const int row = g0 + r;
                        const simd<float, HC> wvr = stream_weights(mode, inj_prev + (size_t)row * HC);
                        const simd<float, HC> rir = block_load<float, HC>(ri_g + (size_t)row * HC, properties{alignment<16>});
                        simd<float, 1> b4 = 0.0f;
                        if (mode != NORM_ONLY) b4 = block_load<float, 1>(block_out + (size_t)row * HIDDEN + j, properties{alignment<4>});
#pragma unroll
                        for (int s = 0; s < HC; ++s) {
                            simd<float, 1> rr;
                            if (mode == INIT) {
                                rr = b4;
                            } else {
                                rr = block_load<float, 1>(res + (size_t)row * WIDE + s * HIDDEN + j, properties{alignment<4>});
                                if (mode == COMBINE) rr += b4 * float(wvr[s]);
                            }
                            if (mode != NORM_ONLY)
                                block_store<float, 1>(res + (size_t)row * WIDE + s * HIDDEN + j, rr, properties{alignment<4>});
                            simd<float, 1> xv = rr * float(rir[s]) * float(gcol[s]);
                            xe[r][s] = xv[0];
                        }
                    }
                }
                // lo / ri rows: L1-cached loads (every thread of the WG reads the same rows; the poller's L1 flush
                // after barrier 3 drops stale lines). gates: c4 outer (one 64-float lo chunk per row live at a time), s inner; every (row, s) accumulator
                // still sums c4 = 0..3 then cc = 0..3 in order (the m = 1 gate_one order).
                simd<float, 16> a[HC][GU];
#pragma unroll
                for (int s = 0; s < HC; ++s)
#pragma unroll
                    for (int r = 0; r < GU; ++r) a[s][r] = 0.0f;
#pragma unroll
                for (int c4 = 0; c4 < LOW_RANK / 64; ++c4) {
                    simd<float, 64> lc[GU];
#pragma unroll
                    for (int r = 0; r < GU; ++r) {
                        lc[r] = 0.0f;
                        if (r < gn) lc[r] = block_load<float, 64>(lo_act + (size_t)(g0 + r) * LOW_RANK + c4 * 64, properties{alignment<16>});
                    }
#pragma unroll
                    for (int s = 0; s < HC; ++s) {
                        simd<uint16_t, 2> s2h = wsc[s].template select<2, 1>(c4 * 2);
                        simd<int8_t, 64> q64 = w[s].template select<64, 1>(c4 * 64);
                        simd<float, 64> dq = deq<64>(q64, h2f<2>(s2h));
#pragma unroll
                        for (int r = 0; r < GU; ++r) {
                            simd<float, 64> p = dq * lc[r];
#pragma unroll
                            for (int cc = 0; cc < 4; ++cc) a[s][r] += p.template select<16, 1>(cc * 16);
                        }
                    }
                }
                simd<float, HC> gate[GU];
#pragma unroll
                for (int r = 0; r < GU; ++r)
#pragma unroll
                    for (int s = 0; s < HC; ++s) gate[r][s] = reduce<float>(a[s][r], std::plus<>());
#pragma unroll
                for (int r = 0; r < GU; ++r) {
                    simd<float, HC> sig = 1.0f / (1.0f + exp(-gate[r]));
                    simd<float, HC> tt = xe[r] * sig;
                    float a2 = tt[0];
                    a2 += tt[1];
                    a2 += tt[2];
                    a2 += tt[3];
                    simd<float, 1> out = a2 * 0.25f;
                    if (r < gn) block_store<float, 1>(mixed + (size_t)(g0 + r) * HIDDEN + j, out, properties{alignment<4>});
                }
            }
        });
    });
}
struct Env {
    uint64_t* cnt = nullptr;  // arrival counters (one 64 B line per grid size)
    float* scr = nullptr;     // internal scratch (S_TOTAL floats)
    bool fits = false;
    sycl::context* ctx = nullptr;
    sycl::device* dev = nullptr;
};

template <int GU>
bool resident(sycl::queue& q) {
    namespace syclex = sycl::ext::oneapi::experimental;
    try {
        using K = HcRRowK<GU>;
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
        // both instantiations of the ladder must be co-resident (same grid size; each is queried as itself)
        bool fits = q.get_device().is_gpu() && resident<GU_LO>(q) && resident<GU_HI>(q);
        uint64_t* c = nullptr;
        float* sc = nullptr;
        if (fits) {
            c = sycl::malloc_device<uint64_t>(16, q);
            if (c) q.memset(c, 0, 16 * sizeof(uint64_t)).wait();
            sc = sycl::malloc_device<float>(S_TOTAL, q);
        }
        if (laiath_diag_getenv("LAIATH_HC_MROW_DEBUG"))
            std::fprintf(stderr, "[LAIATH] hc_mix_rrow residency fits=%d (%d-WG grid, MT=%d GU=%d/%d R_SWITCH=%d)\n", (int)fits, FNWG, MT, GU_LO, GU_HI, R_SWITCH);
        e.cnt = c;
        e.scr = sc;
        e.fits = fits && c != nullptr && sc != nullptr;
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

} // namespace q4m_hc_rrow

// The m = 1 decode mix (esimd_qwen4moe_hc_mix_decode.cpp; m = 1 there is its single-row fused launch).
extern "C" int laiath_qwen4moe_hc_mix_decode_q8(
    int mode, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, float* mixed, float* inj_out,
    int m, int hc, int hidden, int low_rank, float eps);

extern "C" LAIATH_API
int laiath_qwen4moe_hc_mix_rrow_q8(
    int mode, int m, float* res, const float* block_out, const float* inj_prev, const float* gamma,
    const uint16_t* w_inject_d, const int8_t* w_inject_q, const uint16_t* w_down_d, const int8_t* w_down_q,
    const uint16_t* w_up_d, const int8_t* w_up_q, float* scratch, float* mixed, float* inj_out,
    int hc, int hidden, int low_rank, float eps)
{
    using namespace q4m_hc_rrow;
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
        for (size_t k = i + 1; k < sizeof(wr) / sizeof(wr[0]); k++)
            if (overlap(wr[i], wr[k])) return -4;
        for (const auto& r : rd)
            if (overlap(wr[i], r)) return -4;
    }
    try {
        sycl::queue& q = get_queue();
        const Env& e = env(q);
        if (!e.fits) return -5;
        // R = 1 (an N = 1 {1} table): the m = 1 kernel itself (one launch, the reference row by definition), on the
        // internal scratch (it needs low_rank + hc floats; the caller's scratch row has low_rank).
        if (m == 1)
            return laiath_qwen4moe_hc_mix_decode_q8(mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q,
                                                    w_down_d, w_down_q, w_up_d, w_up_q, e.scr, mixed, inj_out, 1, hc,
                                                    hidden, low_rank, eps);
        if (m <= R_SWITCH)
            launch<GU_LO>(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d,
                          w_up_q, scratch, mixed, inj_out, eps, e.cnt, e.scr);
        else
            launch<GU_HI>(q, mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d,
                          w_up_q, scratch, mixed, inj_out, eps, e.cnt, e.scr);
        return 0;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix rrow q8 SYCL error: %s\n", ex.what());
        return -1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix rrow q8 error: %s\n", ex.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe hc mix rrow q8 unknown error\n");
        return -3;
    }
}
