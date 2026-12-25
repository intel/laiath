// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Multi-card (2xB70 TP+EP) fork of the qwen4moe grouped MoE prefill kernels and the Q5_K m-row decode, EP (expert
// range) + TP2 shared expert (KDLL-2d; plan.md 18.3 K2, 18.4 "Forked kernels", 18.11, 18.12 D-a, OS-R2 A; DA-31,
// DA-33, DA-34, DA-35, DA-40).
//
// Fork-by-copy sources (single-card laiath-kernels TUs, copied at c909df022; base sha 1f5946a53, KD3 sha ae70a62c9
// KD3b for all three; none carries a KD2b hunk):
//   laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_iq4_prefill.cpp -> laiath_mc_qwen4moe_moe_iq4_prefill_ep
//   laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_kq_prefill.cpp  -> laiath_mc_qwen4moe_moe_kq_prefill_ep
//   laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_q5k_rows.cpp    -> laiath_mc_qwen4moe_moe_q5k_decode_rows_ep
// Copied unchanged: every kernel body of the namespaces q4m_pf / q4m_kpf / q4m_moe_q5k_rows (each kept as its own
// inner namespace: q4m_pf and q4m_kpf repeat helper names such as Layout, TopkKernel, PlaceKernel), every constant,
// the 128-GRF thread shapes (no grf_size property in any source), the q5k_rows file-scope
// `#pragma clang fp contract(off) reassociate(off)` (placed before the q5k_rows section, the last one, so it covers
// that code only, as in its source TU) and the `_ep` argument / alignment / scratch-size checks (the fork at
// expert_base 0, n_local 256 (rows: shared_ffn 512) is the single-card instance and equals the single-card base
// entry bit for bit). Changed, and only this: (1) everything sits in namespace laiath_mc so the copied lambda /
// functor kernel names differ from the single-card image's (DA-34); (2) the queue is laiath_get_active_queue_ptr()
// (the card's bound execution context, else the single-card global queue) instead of the single-card TU-internal
// queue getter; (3) the entries are renamed laiath_mc_*_ep and exported with LAIATH_MC_API; the pre-KD3b forwarding
// symbols are not forked; (4) q5k_rows l3_split() returns the source default (true: one thread per (output element,
// row)) without reading LAIATH_Q4M_MOE_ROWS_L3SPLIT, because laiath_diag_getenv is internal to laiath_kernels (not
// exported, ffi.h); both launch-3 forms are bit-equal (source comment K-M12); (5) the host fprintf error texts name
// the fork ("[LAIATH] mc qwen4moe ... tp2" / "_ep" in place of the single-card text); message text only, return codes
// unchanged. None of the three takes named scratch
// (the prefill scratch and the rows tickets are caller pointers), so no exec-ctx scratch key exists here (DA-40).
//
// The three source headers follow verbatim (their single-card notes describe the base entries; the kernels compiled
// here are the same).

// ===================== source header: esimd_qwen4moe_moe_iq4_prefill.cpp (c909df022) =====================
// qwen4moe PREFILL routed MoE of an IQ4_XS layer (layers 0-7: gate/up IQ4_XS, down Q5_K SOA) for m <= 2048
// rows in SIX launches (task 12-05-qwen4-35b-a3b-s1-perf round P1; reworked to the default 128-GRF mode with the
// thread shapes of the round-P2 kernel esimd_qwen4moe_moe_kq_prefill.cpp). Qwen4Moe only; new symbol only. Replaces
// the 64-row-slice chain of forward/qwen4moe_moe.rs moe_iq4xs_routed (router matvec_f32_batched ->
// top_k_softmax_batched -> laiath_moe_iq4xs_gate_up_swiglu_rows_f32 -> q5_k SOA batched_perbatch down ->
// moe_weighted_sum_f32_m), which re-streams nearly every expert once per 64-row slice, by a grouped (per-expert) XMX
// route that reads each expert's weights once per 32-pair tile:
//   L1 router (ESIMD): thread = 8 tokens x 8 experts; logits[t, e] = Wr[e] . x[t], f32 FMA per 16-lane k slice +
//      fixed lane sum; the expert-group-0 threads also write xb = bf16(RNE) x in the sub-block pair order below.
//   L2 top-8 + softmax (SIMT sg16, one work-group per 64-token chunk): 8 argmax rounds, ties -> lowest expert
//      index, softmax over the 8 selected logits (max-subtracted, the laiath_top_k_softmax_batched formula); a round
//      with no logit > -inf (NaN row) selects expert 0 (the baseline's unfilled slot). Then per-chunk expert counts.
//   L3 placement (SIMT, one work-group per chunk): per-expert prefix sums of the counts -> the sorted pair list
//      list[p] = t * 8 + j, ascending (t, j) inside every expert (a serial scan per expert, no atomic order);
//      chunk 0 also writes the tile table (expert, first position, pairs <= 32) and the tile count.
//   L4 gate/up (ESIMD): one thread = one tile x 8 ffn rows of gate AND up (64 threads per tile); dpas bf16 x bf16 ->
//      f32 with the exact IQ4_XS code (kvalues_iq4nl, from a byte -> code-pair table in SLM) as the weight operand
//      and the per-sub-block scale d * (ls - 32) applied in f32 after each 32-element sub-block; SwiGLU; act =
//      bf16(RNE) at the sorted position (column pairs in the group order c0, c2, c1, c3: the L5 operand pairing),
//      plus the 8-column sums of the bf16 act (for the Q5_K min term).
//   L5 down (ESIMD): one thread = one tile x 16 output rows (128 threads per tile); dpas with the 5-bit Q5_K code
//      entered as the exact bf16 128 + q, d * sc per sub-block and - (dmin * m + 128 * d * sc) * sum(act sub-block)
//      in f32 (the round-P2 down over the same Q5_K SOA planes); f32 rows per pair id.
//   L6 combine (ESIMD): out[t] = sum_{j = 0..7} wgt[t, j] * down[t * 8 + j] in slot order (one writer per element).
// Numerics: x and act enter the MMA as bf16 (RNE), weights as exact integer codes, f32 accumulate and f32
// scales / min terms outside the MMA. Fixed reduction orders, no float atomics, no atomics at all: deterministic
// run to run, and every output row depends only on its own input row (independent of m and of the tile split).
// The sub-block pair order (L1 xb, L4): inside each 32-element IQ4_XS sub-block, bf16 element 2q holds x[q] and
// 2q + 1 holds x[q + 16] (q < 16), so one qs byte (low nibble = element q, high = element q + 16) is one VNNI pair.
// Register budget: every kernel fits the default 128-GRF mode without spills (no grf_size property: the engine's
// build compiles each TU for -fsycl-targets=spir64_gen,spir64, and the B70 JIT image of that build is compiled at
// 128 GRF whatever grf_size the kernel declares; the earlier grf_size<256> version of this file spilled 5.6 / 4.4 /
// 11.9 KB in L1 / L4 / L5 there and ran 23.9 ms per layer at m = 2048).
//
// Layouts: x f32 [m, 2048]; router_w f32 [256, 2048]; gate/up raw GGUF IQ4_XS AOS (expert stride 512 * 8 * 136 B);
// down Q5_K SOA planes (weights.rs convert_moe_q5k_to_soa, legacy qh; block (e * 2048 + r) * 2 + b): d / dmin
// fp16, scales 12 B, qh 32 B, qs 128 B; out f32 [m, 2048] (routed sum only, overwritten).
// Scratch: caller-owned device bytes >= layout(m).total below (the same formula as the Rust
// qwen4moe::moe_iq4_prefill_scratch_bytes; 165.9 MB at m = 2048); no zeroing needed.
// Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 2048; any other shape, a null or misaligned pointer
// (qh / qs need 64 B for the 2D loads), or too small a scratch returns -4 without launching. -1/-2/-3 SYCL / std /
// foreign exception.

// ===================== source header: esimd_qwen4moe_moe_kq_prefill.cpp (c909df022) =====================
// qwen4moe PREFILL routed MoE of a Q4_K layer (layers 8-31: gate/up Q4_K SOA, down Q5_K SOA) for m <= 2048 rows
// in SIX launches (task 12-05-qwen4-35b-a3b-s1-perf round P2; structure copied from the round-P1 IQ4_XS kernel
// esimd_qwen4moe_moe_iq4_prefill.cpp). Qwen4Moe only; new symbol only. Replaces the routed part of the shared
// K-quant prefill route of forward/qwen4moe_moe.rs moe_kquant (moe_forward_qwen -> kquant hybrid: bf16 router,
// top-k, host bucketing after a D2H copy, per-expert dequant-to-bf16 + oneDNN GEMMs, scatter-add) by a grouped
// (per-expert) XMX route that reads each expert's weights once per 32-pair tile, with no host round trip:
//   L1 router (ESIMD, XMX): logits[t, e] = Wr_bf16[e] . bf16(x[t]) (the K-quant route's bf16 router: bf16(RNE) x
//      times the engine's gate_inp_bf16 rows, f32 accumulate in dpas); the expert-block-0 threads also write xb =
//      bf16(RNE) x (pair order x0, x2, x1, x3 inside each 4-element group) and xs[t, s] = sum of the 32 bf16 x of
//      sub-block s (two fixed 16-element tree sums; the Q4_K min term).
//   L2 top-8 + softmax (SIMT sg16, one work-group per 64-token chunk): 8 argmax rounds, ties -> lowest expert
//      index (as laiath_qwen4moe_moe_q4k_decode), softmax over the 8 selected logits (max-subtracted); a round with
//      no logit > -inf (NaN row) selects expert 0. Then per-chunk expert counts.
//   L3 placement (SIMT, one work-group per chunk): per-expert prefix sums of the counts -> the sorted pair list
//      list[p] = t * 8 + j, ascending (t, j) inside every expert (a serial scan per expert, no atomic order);
//      chunk 0 also writes the tile table (expert, first position, pairs <= 32) and the tile count.
//   L4 gate/up (ESIMD): one thread = one tile x 8 ffn rows of gate AND up; dpas bf16 x bf16 -> f32, then per
//      32-element sub-block acc += d * sc * dot - (dmin * m + 128 * d * sc) * xs in f32; SwiGLU; act = bf16(RNE) at the
//      sorted position (column pairs in the group order c0, c2, c1, c3), plus the 8-column sums of the bf16 act.
//   L5 down (ESIMD): one thread = one tile x 16 output rows; dpas with the 5-bit Q5_K code, d * sc per sub-block and
//      - (dmin * m + 128 * d * sc) * sum(act sub-block) in f32; f32 rows per pair id.
//   L6 combine (ESIMD): out[t] = sum_{j = 0..7} wgt[t, j] * down[t * 8 + j] in slot order (one writer per element).
// Weight operand (L4, L5): each bf16 half is 0x4300 | q = 128 + q, exact for the 4-bit / 5-bit integer code q (no
// scale is multiplied into it); the constant 128 * (sum of the bf16 operand sub-block) it adds to the dot is removed
// in f32 through the min term above. A qs byte holds element l of two sub-blocks (low / high nibble), so the
// operand pairs the same nibble of bytes l and l + 2 (one mask of a 4-byte word gives two pairs: elements 4w, 4w + 2
// and 4w + 1, 4w + 3), and xb / act are stored in that pair order.
// Numerics: x and act enter the MMA as bf16 (RNE), weights as exact integer codes, f32 accumulate and f32
// scales / min terms outside the MMA. Fixed reduction orders, no float atomics, no atomics at all: deterministic
// run to run, and every output row depends only on its own input row (independent of m and of the tile split).
// Register budget: every kernel fits the default 128-GRF mode without spills (no grf_size property: the engine's
// build compiles each TU for -fsycl-targets=spir64_gen,spir64, and the B70 JIT image of that build does not honour
// grf_size<256>; measured: a 256-GRF design spilled there and ran 2.5x slower).
//
// Layouts: x f32 [m, 2048]; router_w bf16 bits [256, 2048] (gate_inp_bf16); gate/up Q4_K SOA planes
// (weights.rs convert_moe_q4k_to_soa; block (e * 512 + r) * 8 + b): d / dmin fp16, scales 12 B
// (get_scale_min_k4), qs 128 B (verbatim GGUF nibbles); down Q5_K SOA planes (weights.rs convert_moe_q5k_to_soa,
// legacy qh; block (e * 2048 + r) * 2 + b): d / dmin fp16, scales 12 B, qh 32 B, qs 128 B; out f32 [m, 2048]
// (routed sum only, overwritten).
// Scratch: caller-owned device bytes >= layout(m).total below (the same formula as the Rust
// qwen4moe::moe_kq_prefill_scratch_bytes; 166.4 MB at m = 2048); no zeroing needed.
// Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 2048; any other shape, a null or misaligned pointer
// (64 B for the 2D block surfaces: x, router_w_bf16, scratch, gate/up qs, down qh / qs; 16 B: out, gate/up d / dmin;
// the rest 4 B), or too small a scratch returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.

// ===================== source header: esimd_qwen4moe_moe_q5k_rows.cpp (c909df022) =====================
// qwen4moe MTP verify MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer (layers 32-39) for M = 2..5
// token rows in THREE launches (S2 perf r3, MoE m-row track). Qwen4Moe only; new file, the M = 1 AR kernel
// (esimd_qwen4moe_moe_q5k_decode.cpp) is not touched.
//
// Row contract: row r of this call equals laiath_qwen4moe_moe_q5k_decode (the AR m = 1 kernel) on row r BIT FOR BIT:
// every per-row value is produced by the m = 1 code verbatim (same expressions in the same order):
//   L1 (ESIMD, (256 + 512 + 1) * M items): item (task, row), the M rows of one task adjacent (router / shared-expert
//      rows read once from memory, the other rows hit the cache). Row r has its own arrival ticket ctr[r]: the last
//      of row r's 256 router items runs row r's top-8 + softmax and resets ctr[r] to 0, as the m = 1 kernel does.
//   L2 (ESIMD, M * 4096 threads, thread per (row r, slot j, ffn row i)): the thread runs only when expert e =
//      idx[r][j] is not held by an earlier (row, slot) pair; it decodes e's gate/up row i once (the m = 1 loads) and
//      then runs the m = 1 accumulation for every (row c >= r, slot) holding e with row c's xr / xs, writing
//      act[c][slot][i]: one weight read for all rows that picked e.
//   L3 (ESIMD, 2048 threads): thread i runs the m = 1 launch-3 body for row 0 .. M-1 in turn.
// Layouts: x f32 [M][2048], out f32 [M][2048]; scratch per row r: logits r*256, idx / wgt r*8, act r*4096, sha r*512,
// ssc r, xr r*2048, xs r*64, ctr r (u32, zero at allocation, reset by every call). Only hidden 2048, ffn 512,
// n_experts 256, k 8, 2 <= m <= 5; anything else (or a null / misaligned pointer) returns -4 without launching.
// KD3b (multi-card): the _ep entry also takes the EP expert range [expert_base, expert_base + n_local) and shared_ffn
// 512 or 256, with the same per-row contract against laiath_qwen4moe_moe_q5k_decode_ep (row r of the _ep call ==
// the m = 1 _ep call on row r, bit for bit); the old symbol forwards with the single-card values.
// -1/-2/-3 SYCL / std / foreign exception. Fixed-order reductions; the only atomics are the integer tickets.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include "mc_api.h"

// laiath_kernels (gpu_runtime_int4.cpp): the queue of the bound execution context of the calling thread, else the
// single-card global queue. Resolved through laiath_kernels' import library / .so.
extern "C" void* laiath_get_active_queue_ptr(void);

namespace laiath_mc {
static inline sycl::queue& mc_queue() { return *static_cast<sycl::queue*>(laiath_get_active_queue_ptr()); }
}  // namespace laiath_mc

// ============================== fork of esimd_qwen4moe_moe_iq4_prefill.cpp ==============================
// esimd_qwen4moe_moe_iq4_prefill.cpp:55-661 at c909df022, verbatim inside namespace laiath_mc.
namespace laiath_mc {

namespace q4m_pf {

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using xesimd::lsc_data_size;
using CH = xesimd::cache_hint;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8, MMAX = 2048;
constexpr int TN = 32;        // (token, slot) pairs per tile
constexpr int CT = 64;        // tokens per routing chunk
constexpr int IQ4_ROW = 8 * 136;                         // 1088 B per IQ4_XS row (2048 values)
constexpr long long IQ4_EXP = (long long)FFN * IQ4_ROW;  // 557056 B per expert
constexpr int KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static_assert(HIDDEN % 32 == 0 && FFN % 32 == 0 && FFN % 16 == 0, "shape");
static_assert(TN == 32, "gate/up and down threads hold 2 x 16-pair token tiles");
static_assert(NEXP % 8 == 0 && (FFN / 8) % 16 == 0 && (HIDDEN / 16) % 16 == 0,
              "router 8-expert groups; L4 / L5 run whole work-groups per tile (the tile-count return is work-group uniform)");

inline size_t up256(size_t v) { return (v + 255) & ~(size_t)255; }

struct Layout {
    size_t logits, idx, wgt, cnt, meta, tiles, list, xb, act, asum, down, total;
    int nch, maxt;
};

// Scratch layout for m rows; must equal qwen4moe.rs moe_iq4_prefill_scratch_bytes.
inline Layout layout(int m) {
    Layout L{};
    const size_t mm = (size_t)m, pairs = mm * TOPK;
    L.nch = (m + CT - 1) / CT;
    L.maxt = (int)((pairs + TN - 1) / TN) + (int)(pairs < (size_t)NEXP ? pairs : (size_t)NEXP);
    size_t o = 0;
    L.logits = o; o += up256(mm * NEXP * 4);
    L.idx = o;    o += up256(pairs * 4);
    L.wgt = o;    o += up256(pairs * 4);
    L.cnt = o;    o += up256((size_t)L.nch * NEXP * 4);
    L.meta = o;   o += 256;
    L.tiles = o;  o += up256((size_t)L.maxt * 16);
    L.list = o;   o += up256(pairs * 4);
    L.xb = o;     o += up256(mm * HIDDEN * 2);
    L.act = o;    o += up256(pairs * FFN * 2);
    L.asum = o;   o += up256(pairs * (FFN / 8) * 4);
    L.down = o;   o += up256(pairs * HIDDEN * 4);
    L.total = o;
    return L;
}

// f32 -> bf16 bits, round to nearest even; NaN stays a quiet NaN.
template <int N>
ESIMD_INLINE simd<uint16_t, N> f2bf(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    r.merge(simd<uint32_t, N>(0x7FC0u), (u & 0x7FFFFFFFu) > 0x7F800000u);
    return convert<uint16_t>(r);
}

template <int N>
ESIMD_INLINE simd<float, N> bf2f(simd<uint16_t, N> b) {
    simd<uint32_t, N> u = convert<uint32_t>(b) << 16;
    return u.template bit_cast_view<float>();
}

// ============================ L1 router (+ xb) ============================
// thread = 8 tokens x 8 experts (32 expert groups); acc[(t * 8 + e) * 16 + lane] holds the lane-k partial sums.
sycl::event launch_router(sycl::queue& q, const float* x, const float* w, float* logits, uint16_t* xb, int m) {
    const int ntq = (m + 7) / 8;
    const size_t items = (size_t)ntq * (NEXP / 8);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int tq = gid / (NEXP / 8), eg = gid % (NEXP / 8);
            const int t0 = tq * 8, e0 = eg * 8;
            simd<float, 8 * 8 * 16> acc = 0.0f;
#pragma unroll 1
            for (int k0 = 0; k0 < HIDDEN; k0 += 32) {
                simd<float, 8 * 32> xv;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int tt = (t0 + t < m) ? (t0 + t) : (m - 1);
                    xv.template select<32, 1>(t * 32) = block_load<float, 32>(x + (size_t)tt * HIDDEN + k0);
                }
                simd<float, 8 * 32> wv;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    wv.template select<32, 1>(e * 32) = block_load<float, 32>(w + (size_t)(e0 + e) * HIDDEN + k0);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        simd<float, 16> a = acc.template select<16, 1>((t * 8 + e) * 16);
                        a += xv.template select<16, 1>(t * 32) * wv.template select<16, 1>(e * 32);
                        a += xv.template select<16, 1>(t * 32 + 16) * wv.template select<16, 1>(e * 32 + 16);
                        acc.template select<16, 1>((t * 8 + e) * 16) = a;
                    }
                }
                if (eg == 0) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t0 + t < m) {
                            simd<float, 32> p;
                            p.template select<16, 2>(0) = xv.template select<16, 1>(t * 32);
                            p.template select<16, 2>(1) = xv.template select<16, 1>(t * 32 + 16);
                            block_store<uint16_t, 32>(xb + (size_t)(t0 + t) * HIDDEN + k0, f2bf<32>(p));
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t0 + t < m) {
                    simd<float, 8> r;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        simd<float, 16> a = acc.template select<16, 1>((t * 8 + e) * 16);
                        r[e] = detail::sum<float, float, 16>(a);
                    }
                    block_store<float, 8>(logits + (size_t)(t0 + t) * NEXP + e0, r);
                }
            }
        });
    });
}

// ============================ L2 top-8 + counts ============================
struct TopkKernel {
    const float* logits;
    int* idx;
    float* wgt;
    int* cnt;
    int m;
    sycl::local_accessor<int, 1> sidx;   // [CT * TOPK]

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int c = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        int* s = sidx.template get_multi_ptr<sycl::access::decorated::no>().get();
        for (int r = 0; r < CT / 16; ++r) {
            const int tl = sgid + 16 * r;
            const int t = c * CT + tl;
            if (t < m) {                                    // sub-group uniform
                float v[16];
#pragma unroll
                for (int k = 0; k < 16; ++k) v[k] = logits[(size_t)t * NEXP + k * 16 + lane];
                float sv[TOPK];
                int si[TOPK];
#pragma unroll
                for (int j = 0; j < TOPK; ++j) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int bi = 0x7fffffff;
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (v[k] > bv) { bv = v[k]; bi = k * 16 + lane; }
                    }
                    const float mx = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                    const int cand = (bv == mx) ? bi : 0x7fffffff;
                    const int mi_raw = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                    const int mi = (mi_raw < NEXP) ? mi_raw : 0;   // no logit > -inf: expert 0 (baseline t_i = 0)
                    sv[j] = mx; si[j] = mi;
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (k * 16 + lane == mi) v[k] = -std::numeric_limits<float>::infinity();
                    }
                }
                if (lane == 0) {
                    const float max_v = sv[0];
                    float sum = 0.0f;
                    float ex[TOPK];
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) { ex[j] = sycl::exp(sv[j] - max_v); sum += ex[j]; }
                    const float inv_sum = 1.0f / sum;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) {
                        idx[(size_t)t * TOPK + j] = si[j];
                        wgt[(size_t)t * TOPK + j] = ex[j] * inv_sum;
                        s[tl * TOPK + j] = si[j];
                    }
                }
            } else if (lane < TOPK) {
                s[tl * TOPK + lane] = -1;
            }
        }
        sycl::group_barrier(it.get_group());
        int n = 0;
        for (int i = 0; i < CT * TOPK; ++i) n += (s[i] == lid) ? 1 : 0;
        cnt[c * NEXP + lid] = n;
    }
};

// ============================ L3 placement + tiles ============================
struct PlaceKernel {
    const int* idx;
    const int* cnt;
    int* list;
    int* tiles;
    int* meta;
    int m, nch;
    sycl::local_accessor<int, 1> sidx;   // [CT * TOPK]
    int ebase, nlocal;                   // KD3b EP range [ebase, ebase + nlocal) (single card: 0, 256)

    void operator()(sycl::nd_item<1> it) const {
        const int c = (int)it.get_group(0);
        const int e = (int)it.get_local_id(0);
        auto g = it.get_group();
        int* s = sidx.template get_multi_ptr<sycl::access::decorated::no>().get();
        int tot = 0, pre = 0;
        for (int cc = 0; cc < nch; ++cc) {
            const int v = cnt[cc * NEXP + e];
            tot += v;
            if (cc < c) pre += v;
        }
        const int base = sycl::exclusive_scan_over_group(g, tot, sycl::plus<int>());
        for (int i = e; i < CT * TOPK; i += NEXP) {
            const int t = c * CT + i / TOPK;
            s[i] = (t < m) ? idx[(size_t)c * CT * TOPK + i] : -1;
        }
        sycl::group_barrier(g);
        int pos = base + pre;
        for (int i = 0; i < CT * TOPK; ++i) {
            if (s[i] == e) list[pos++] = c * CT * TOPK + i;
        }
        if (c == 0) {                                       // work-group uniform
            // KD3b EP: only this card's experts get tiles (another card's pairs keep their list slots but no tile, so
            // L4 / L5 never touch them and their down rows stay unwritten; L6 skips them). The tile's expert is the
            // card-local index e - ebase (the routed weight planes start at global expert ebase). Single card:
            // every expert local, e - 0 = e: the pre-KD3b tiles.
            const bool loc = e >= ebase && e < ebase + nlocal;
            const int ntl = loc ? (tot + TN - 1) / TN : 0;
            const int tb = sycl::exclusive_scan_over_group(g, ntl, sycl::plus<int>());
            const int tsum = sycl::reduce_over_group(g, ntl, sycl::plus<int>());
            for (int k = 0; k < ntl; ++k) {
                int* tp = tiles + (size_t)(tb + k) * 4;
                tp[0] = e - ebase;
                tp[1] = base + k * TN;
                tp[2] = (tot - k * TN) < TN ? (tot - k * TN) : TN;
                tp[3] = 0;
            }
            if (e == 0) meta[0] = tsum;
        }
    }
};

// Token-tile prologue shared by L4 / L5: sorted positions pc (clamped to the last live pair), pair ids, live mask.
struct TileTok {
    int e, nv;
    simd<uint32_t, TN> pc;
    simd<uint32_t, TN> pid;
};

ESIMD_INLINE TileTok load_tile(const int* tiles, const int* list, int ti) {
    TileTok T;
    simd<int, 4> tl = block_load<int, 4>(tiles + (size_t)ti * 4);
    T.e = tl[0];
    const int st = tl[1];
    T.nv = tl[2];
    simd<uint32_t, TN> lane(0, 1);
    simd<uint32_t, TN> last((uint32_t)(T.nv - 1));
    lane.merge(last, lane > last);
    T.pc = lane + (uint32_t)st;
    simd<int, TN> p = gather<int, TN>(list, T.pc * 4u);
    T.pid = simd<uint32_t, TN>(p);
    return T;
}

// 6-bit (scale, min) of sub-block j (0..7) from the three scale words of a block (get_scale_min_k4).
template <int N>
ESIMD_INLINE void q4k_scale_min(simd<uint32_t, N> w0, simd<uint32_t, N> w1, simd<uint32_t, N> w2, int j,
                                simd<uint32_t, N>& sc, simd<uint32_t, N>& mn) {
    const uint32_t sh = (uint32_t)(8 * (j & 3));
    simd<uint32_t, N> q0 = (w0 >> sh) & 0xFFu;       // byte j & 3
    simd<uint32_t, N> q4 = (w1 >> sh) & 0xFFu;       // byte (j & 3) + 4
    if (j < 4) {
        sc = q0 & 63u;
        mn = q4 & 63u;
    } else {
        simd<uint32_t, N> q8 = (w2 >> sh) & 0xFFu;   // byte j + 4
        sc = (q8 & 0xFu) | ((q0 >> 6) << 4);
        mn = (q8 >> 4) | ((q4 >> 6) << 4);
    }
}

// ============================ L4 gate/up + SwiGLU ============================
// thread = one tile (32 pairs) x 8 ffn rows of gate AND up (64 threads per tile, 4 work-groups of 16); fits the
// default 128-GRF mode without spills. acc index (mat * 2 + tt) * 128 + m * 16 + n: mat 0 gate / 1 up, tt = 16-pair
// token tile, m = ffn row of the thread, n = pair lane.
// IQ4_XS loads (16-lane gathers over the thread's 8 rows): the block header words (d | scales_h << 16, scales_l)
// with lanes 8..15 repeating rows 0..7; a 32-byte qs chunk as 4 words per lane, lanes 0..7 = bytes 0..15 of rows
// 0..7 and lanes 8..15 = bytes 16..31, so word w (0..7) of row r sits at element (w & 3), lane (w >> 2) * 8 + r.
sycl::event launch_gate_up(sycl::queue& q, const uint8_t* gate, const uint8_t* up, const uint16_t* xb,
                           const int* tiles, const int* list, const int* meta, uint16_t* act, float* asum, int maxt) {
    const size_t items = (size_t)maxt * (FFN / 8);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<1024>();
            const int lid = (int)it.get_local_id(0);
            const int gid = (int)it.get_global_id(0);
            {
                // byte -> {bf16(kv[lo nibble]), bf16(kv[hi nibble])}: entries [16 * lid, 16 * lid + 16) (hi = lid).
                simd<float, 16> kf;
#pragma unroll
                for (int i = 0; i < 16; ++i) kf[i] = (float)KV_IQ4NL[i];
                simd<uint32_t, 16> kb = convert<uint32_t>(f2bf<16>(kf));
                const uint32_t hi = (uint32_t)kb[lid] << 16;
                slm_block_store<uint32_t, 16>((uint32_t)lid * 64u, kb | hi);
            }
            barrier();
            const int ti = gid / (FFN / 8);
            if (ti >= meta[0]) return;                     // work-group uniform (64 threads per tile), after the barrier
            const int i0 = (gid % (FFN / 8)) * 8;          // first ffn row of the thread
            TileTok T = load_tile(tiles, list, ti);
            simd<uint32_t, TN> xoff = (T.pid >> 3) * (uint32_t)(HIDDEN * 2);
            simd<uint32_t, TN> lanes(0, 1);
            simd_mask<TN> live = lanes < (uint32_t)T.nv;
            const uint32_t* gb = (const uint32_t*)(gate + (size_t)T.e * IQ4_EXP + (size_t)i0 * IQ4_ROW);
            const uint32_t* ub = (const uint32_t*)(up + (size_t)T.e * IQ4_EXP + (size_t)i0 * IQ4_ROW);
            simd<uint32_t, 16> l16(0u, 1u);
            simd<uint32_t, 16> hoff = (l16 & 7u) * (uint32_t)IQ4_ROW;
            simd<uint32_t, 16> roff = hoff + (l16 >> 3) * 16u;
            simd<float, 512> acc = 0.0f;
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                simd<float, 64> dl[2];                     // [ib][row]
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    simd<uint32_t, 32> hd = xesimd::lsc_gather<uint32_t, 2, lsc_data_size::u32, CH::cached,
                        CH::cached, 16, uint32_t>(mat == 0 ? gb : ub, hoff + (uint32_t)(b * 136));
                    simd<uint32_t, 8> w0 = hd.template select<8, 1>(0);
                    simd<uint32_t, 8> w1 = hd.template select<8, 1>(16);
                    simd<uint16_t, 8> dbits = convert<uint16_t>(w0 & 0xFFFFu);
                    simd<float, 8> d = convert<float>(simd<sycl::half, 8>(dbits.template bit_cast_view<sycl::half>()));
                    simd<uint32_t, 8> sh = w0 >> 16;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        simd<uint32_t, 8> ls = ((w1 >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
                        dl[mat].template select<8, 1>(ib * 8) = d * convert<float>(simd<int, 8>(ls) - 32);
                    }
                }
#pragma unroll 1
                for (int sp = 0; sp < 4; ++sp) {
                    simd<uint32_t, 64> raw[2];
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw[mat] = xesimd::lsc_gather<uint32_t, 4, lsc_data_size::u32, CH::cached, CH::cached, 16,
                            uint32_t>(mat == 0 ? gb : ub, roff + (uint32_t)(b * 136 + 8 + sp * 32));
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int ib = sp * 2 + s;
                        const uint32_t kb = (uint32_t)(b * 256 + ib * 32) * 2u;
                        // A operands [8 rows][8 VNNI pairs] per (mat, hh): pair qq of half hh = qs byte hh * 8 + qq of
                        // the sub-block, looked up in the SLM code-pair table.
                        simd<uint32_t, 64> a[2][2];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                simd<uint32_t, 64> ix;
#pragma unroll
                                for (int qq = 0; qq < 8; ++qq) {
                                    const int ew = s * 4 + hh * 2 + (qq >> 2);       // word of the 32-byte chunk
                                    const int shb = 8 * (qq & 3);
                                    ix.template select<8, 8>(qq) =
                                        (raw[mat].template select<8, 1>((ew & 3) * 16 + (ew >> 2) * 8) >> shb) & 0xFFu;
                                }
                                ix = ix << 2;
#pragma unroll
                                for (int u = 0; u < 4; ++u)
                                    a[mat][hh].template select<16, 1>(u * 16) =
                                        slm_gather<uint32_t, 16>(ix.template select<16, 1>(u * 16));
                            }
                        }
#pragma unroll
                        for (int tt = 0; tt < 2; ++tt) {
                            simd<uint32_t, 128> bx[2];
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh)
                                bx[hh] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached,
                                    CH::cached, 16, uint32_t>((const uint32_t*)xb,
                                    xoff.template select<16, 1>(tt * 16) + (kb + (uint32_t)(hh * 32)));
                            simd<bf16, 256> b0 = bx[0].template bit_cast_view<bf16>();
                            simd<bf16, 256> b1 = bx[1].template bit_cast_view<bf16>();
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat) {
                                simd<bf16, 128> a0 = a[mat][0].template bit_cast_view<bf16>();
                                simd<bf16, 128> a1 = a[mat][1].template bit_cast_view<bf16>();
                                simd<float, 128> tmp = xmx::dpas<8, 8, float, bf16, bf16>(b0, a0);
                                tmp = xmx::dpas<8, 8, float, float, bf16, bf16>(tmp, b1, a1);
                                const int ab = (mat * 2 + tt) * 128;
#pragma unroll
                                for (int mr = 0; mr < 8; ++mr) {
                                    const float sc = dl[mat][ib * 8 + mr];
                                    acc.template select<16, 1>(ab + mr * 16) +=
                                        tmp.template select<16, 1>(mr * 16) * sc;
                                }
                            }
                        }
                    }
                }
            }
            // SwiGLU -> bf16 act (8 ffn columns per pair = 4 u32, column pairs in the group order c0, c2, c1, c3: the
            // L5 operand pairing), plus the 8-column sum of the bf16 act (for the Q5_K min term).
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                simd<float, 128> g = acc.template select<128, 1>((0 * 2 + tt) * 128);
                simd<float, 128> u = acc.template select<128, 1>((1 * 2 + tt) * 128);
                simd<float, 128> av = g / (1.0f + exp(-g)) * u;
                simd<uint16_t, 128> abits = f2bf<128>(av);
                simd<float, 128> af = bf2f<128>(abits);
                simd<float, 16> ssum = af.template select<16, 1>(0);
#pragma unroll
                for (int mr = 1; mr < 8; ++mr) ssum += af.template select<16, 1>(mr * 16);
                simd<uint32_t, 64> packed;
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                    const int lo = 4 * (e2 >> 1) + (e2 & 1);
                    packed.template select<16, 1>(e2 * 16) =
                        convert<uint32_t>(simd<uint16_t, 16>(abits.template select<16, 1>(lo * 16))) |
                        (convert<uint32_t>(simd<uint16_t, 16>(abits.template select<16, 1>((lo + 2) * 16))) << 16);
                }
                simd<uint32_t, 16> pcs = T.pc.template select<16, 1>(tt * 16);
                simd_mask<16> lv = live.template select<16, 1>(tt * 16);
                xesimd::lsc_scatter<uint32_t, 4, lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                    (uint32_t*)act, pcs * (uint32_t)(FFN * 2) + (uint32_t)(i0 * 2), packed, lv);
                xesimd::lsc_scatter<float, 1, lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                    asum, pcs * (uint32_t)((FFN / 8) * 4) + (uint32_t)((i0 / 8) * 4), ssum, lv);
            }
        });
    });
}

// ============================ L5 down (Q5_K SOA) ============================
// thread = one tile (32 pairs) x 16 output rows (128 threads per tile); fits the default 128-GRF mode without spills.
// acc index (rg * 2 + tt) * 128 + m * 16 + n: rg = 8-row group of the thread's 16 rows, tt token tile. The A operand
// pairs elements 4 wi, 4 wi + 2 / 4 wi + 1, 4 wi + 3 of a sub-block (the act group order written by L4); each half
// is the exact bf16 0x4300 | q = 128 + q of the 5-bit code q, the 128 offset folded into the f32 min term.
sycl::event launch_down(sycl::queue& q, const uint16_t* dd, const uint16_t* dmn, const uint8_t* scales,
                        const uint8_t* qh, const uint8_t* qs, const uint16_t* act, const float* asum,
                        const int* tiles, const int* list, const int* meta, float* down, int maxt) {
    const size_t items = (size_t)maxt * (HIDDEN / 16);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid / (HIDDEN / 16);
            const int r0 = (gid % (HIDDEN / 16)) * 16;
            if (ti >= meta[0]) return;                     // work-group uniform (128 threads per tile)
            TileTok T = load_tile(tiles, list, ti);
            simd<uint32_t, TN> lanes(0, 1);
            simd_mask<TN> live = lanes < (uint32_t)T.nv;
            simd<uint32_t, TN> boff = T.pc * (uint32_t)(FFN * 2);
            simd<uint32_t, TN> soff = T.pc * (uint32_t)((FFN / 8) * 4);
            const size_t rb = (size_t)T.e * HIDDEN + (size_t)r0;          // first row (both blocks per row)
            simd<uint32_t, 16> dw = block_load<uint32_t, 16>((const uint32_t*)dd + rb);
            simd<uint32_t, 16> mw = block_load<uint32_t, 16>((const uint32_t*)dmn + rb);
            const uint32_t* scp = (const uint32_t*)(scales + rb * 24);    // 16 rows x 6 words
            const uint8_t* qs_b = qs + rb * 256;     // 16 rows x 256 B, pitch 256
            const uint8_t* qh_b = qh + rb * 64;      // 16 rows x 64 B, pitch 64
            simd<uint32_t, 16> rw(0u, 6u);
            simd<float, 512> acc = 0.0f;
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                simd<uint16_t, 16> d16 = convert<uint16_t>((dw >> (16 * b)) & 0xFFFFu);
                simd<uint16_t, 16> m16 = convert<uint16_t>((mw >> (16 * b)) & 0xFFFFu);
                simd<float, 16> dbf = convert<float>(simd<sycl::half, 16>(d16.template bit_cast_view<sycl::half>()));
                simd<float, 16> mbf = convert<float>(simd<sycl::half, 16>(m16.template bit_cast_view<sycl::half>()));
                simd<uint32_t, 16> W0 = gather<uint32_t, 16>(scp, (rw + (uint32_t)(b * 3)) * 4u);
                simd<uint32_t, 16> W1 = gather<uint32_t, 16>(scp, (rw + (uint32_t)(b * 3 + 1)) * 4u);
                simd<uint32_t, 16> W2 = gather<uint32_t, 16>(scp, (rw + (uint32_t)(b * 3 + 2)) * 4u);
                simd<uint32_t, 128> qh2 = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, CH::cached,
                    CH::cached>((const uint32_t*)qh_b, 63u, 15u, 63u, b * 8, 0);
                auto qh32 = qh2.template bit_cast_view<uint32_t, 16, 8>();
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    simd<uint32_t, 128> qs2 = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, CH::cached,
                        CH::cached>((const uint32_t*)qs_b, 255u, 15u, 255u, b * 32 + g * 8, 0);
                    auto qs32 = qs2.template bit_cast_view<uint32_t, 16, 8>();
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const int s = 2 * g + hi;
                        const int sb = b * 8 + s;
                        simd<float, 16> ds_s, dm_s;
                        {
                            simd<uint32_t, 16> sc, mn;
                            q4k_scale_min<16>(W0, W1, W2, s, sc, mn);
                            ds_s = dbf * convert<float>(sc);
                            // the operand is 128 + q: - 128 * d * sc * sum(act) folds into the min term.
                            dm_s = mbf * convert<float>(mn) + 128.0f * ds_s;
                        }
                        // A operands [8 rows][4 words] per (rg, hh) (bytes 4 wi .. 4 wi + 3 of qs / qh).
                        simd<uint32_t, 64> a[2][2];
#pragma unroll
                        for (int rg = 0; rg < 2; ++rg) {
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                simd<uint32_t, 32> v = qs32.template select<8, 1, 4, 1>(rg * 8, hh * 4);
                                simd<uint32_t, 32> hb = qh32.template select<8, 1, 4, 1>(rg * 8, hh * 4);
                                if (hi) v = v >> 4;
                                hb = hb >> s;
                                a[rg][hh].template select<32, 2>(0) =
                                    (v & 0x000F000Fu) | ((hb & 0x00010001u) << 4) | 0x43004300u;
                                a[rg][hh].template select<32, 2>(1) =
                                    ((v >> 8) & 0x000F000Fu) | (((hb >> 8) & 0x00010001u) << 4) | 0x43004300u;
                            }
                        }
#pragma unroll
                        for (int tt = 0; tt < 2; ++tt) {
                            // Explicit pred + zero pass_thru: the pred-only overload feeds an undefined pass_thru.
                            simd<float, 64> s4 = xesimd::lsc_gather<float, 4, lsc_data_size::u32, CH::cached,
                                CH::cached, 16, uint32_t>(asum, soff.template select<16, 1>(tt * 16) + (uint32_t)(sb * 16),
                                                          simd_mask<16>(1), simd<float, 64>(0.0f));
                            simd<float, 16> S = (s4.template select<16, 1>(0) + s4.template select<16, 1>(16)) +
                                                (s4.template select<16, 1>(32) + s4.template select<16, 1>(48));
                            simd<uint32_t, 128> bx[2];
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh)
                                bx[hh] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached,
                                    CH::cached, 16, uint32_t>((const uint32_t*)act,
                                    boff.template select<16, 1>(tt * 16) + (uint32_t)(sb * 64 + hh * 32));
                            simd<bf16, 256> b0 = bx[0].template bit_cast_view<bf16>();
                            simd<bf16, 256> b1 = bx[1].template bit_cast_view<bf16>();
#pragma unroll
                            for (int rg = 0; rg < 2; ++rg) {
                                simd<bf16, 128> a0 = a[rg][0].template bit_cast_view<bf16>();
                                simd<bf16, 128> a1 = a[rg][1].template bit_cast_view<bf16>();
                                simd<float, 128> tmp = xmx::dpas<8, 8, float, bf16, bf16>(b0, a0);
                                tmp = xmx::dpas<8, 8, float, float, bf16, bf16>(tmp, b1, a1);
                                const int ab = (rg * 2 + tt) * 128;
#pragma unroll
                                for (int mr = 0; mr < 8; ++mr) {
                                    const float ds = ds_s[rg * 8 + mr];
                                    const float dm = dm_s[rg * 8 + mr];
                                    simd<float, 16> v = acc.template select<16, 1>(ab + mr * 16);
                                    v += tmp.template select<16, 1>(mr * 16) * ds;
                                    v -= S * dm;
                                    acc.template select<16, 1>(ab + mr * 16) = v;
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                simd<uint32_t, 16> po = T.pid.template select<16, 1>(tt * 16) * (uint32_t)(HIDDEN * 4);
                simd_mask<16> lv = live.template select<16, 1>(tt * 16);
#pragma unroll
                for (int rg = 0; rg < 2; ++rg) {
                    simd<float, 128> v = acc.template select<128, 1>((rg * 2 + tt) * 128);
                    xesimd::lsc_scatter<float, 8, lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                        down, po + (uint32_t)((r0 + rg * 8) * 4), v, lv);
                }
            }
        });
    });
}

// ============================ L6 combine ============================
// Single card: the pre-KD3b combine verbatim (one launch shape, one expression order; kept as its own instance so the
// device compiler sees exactly the pre-KD3b code: the TU has no fp-contract pragma, so a different body could be
// contracted differently and change the single-card bits).
sycl::event launch_combine(sycl::queue& q, const float* down, const float* wgt, float* out, int m) {
    const size_t items = (size_t)m * (HIDDEN / 256);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, HIDDEN / 256), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int t = gid / (HIDDEN / 256);
            const int c0 = (gid % (HIDDEN / 256)) * 256;
            simd<float, 8> w = block_load<float, 8>(wgt + (size_t)t * TOPK);
            simd<float, 256> acc = block_load<float, 256>(down + ((size_t)t * TOPK) * HIDDEN + c0) * (float)w[0];
#pragma unroll
            for (int j = 1; j < TOPK; ++j) {
                simd<float, 256> d = block_load<float, 256>(down + ((size_t)t * TOPK + j) * HIDDEN + c0);
                acc += d * (float)w[j];
            }
            block_store<float, 256>(out + (size_t)t * HIDDEN + c0, acc);
        });
    });
}

// KD3b EP combine (an EP range narrower than the router only): a slot whose expert is outside [ebase, ebase + nlocal)
// adds nothing and its (never written) down row is not read; a token with no local slot gets 0.
sycl::event launch_combine_ep(sycl::queue& q, const float* down, const float* wgt, const int* idx, float* out, int m,
                              int ebase, int nlocal) {
    const size_t items = (size_t)m * (HIDDEN / 256);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, HIDDEN / 256), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int t = gid / (HIDDEN / 256);
            const int c0 = (gid % (HIDDEN / 256)) * 256;
            simd<float, 8> w = block_load<float, 8>(wgt + (size_t)t * TOPK);
            simd<int, 8> le = block_load<int, 8>(idx + (size_t)t * TOPK) - ebase;
            simd<float, 256> acc = 0.0f;
#pragma unroll
            for (int j = 0; j < TOPK; ++j) {
                if ((int)le[j] < 0 || (int)le[j] >= nlocal) continue;   // another card's expert (thread-uniform)
                simd<float, 256> d = block_load<float, 256>(down + ((size_t)t * TOPK + j) * HIDDEN + c0);
                acc += d * (float)w[j];
            }
            block_store<float, 256>(out + (size_t)t * HIDDEN + c0, acc);
        });
    });
}

}  // namespace q4m_pf
}  // namespace laiath_mc

// Reuse rejected (DA-35): the single-card entry laiath_qwen4moe_moe_iq4_prefill_ep was considered; it cannot carry
// the EP instance because the decoupling requirement (plan 18.3 K2) forbids EP arms in single-card TUs.
// Copied from esimd_qwen4moe_moe_iq4_prefill.cpp:669-727 at c909df022; same contract as that entry (source comment
// :663-668): n_experts = router width (256; top-8 + softmax over all of it, global weights; idx / wgt in the
// scratch hold the global top-8); the routed weight planes hold n_local experts (card expert e = global id
// expert_base + e); out = the routed sum over this card's experts only. At (expert_base 0, n_local 256) it runs
// the single-card launches (launch_combine) and equals the single-card base entry bit for bit.
extern "C" LAIATH_MC_API
int laiath_mc_qwen4moe_moe_iq4_prefill_ep(
    const float* x, const float* router_w, const uint8_t* gate_exps, const uint8_t* up_exps,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    float* out, void* scratch, long long scratch_bytes,
    int m, int hidden, int ffn, int n_experts, int k, int expert_base, int n_local)
{
    using namespace laiath_mc::q4m_pf;
    if (!x || !router_w || !gate_exps || !up_exps || !down_d || !down_dmin || !down_scales || !down_qh || !down_qs
        || !out || !scratch) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK || m < 1 || m > MMAX) return -4;
    if (expert_base < 0 || n_local < 1 || expert_base > NEXP - n_local) return -4;
    const Layout L = layout(m);
    if (scratch_bytes < (long long)L.total) return -4;
    const uintptr_t a64 = (uintptr_t)down_qh | (uintptr_t)down_qs;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w | (uintptr_t)out | (uintptr_t)scratch;
    const uintptr_t a4 = (uintptr_t)gate_exps | (uintptr_t)up_exps | (uintptr_t)down_d | (uintptr_t)down_dmin
        | (uintptr_t)down_scales;
    if ((a64 & 63) || (a16 & 15) || (a4 & 3)) return -4;
    uint8_t* sb = static_cast<uint8_t*>(scratch);
    float* logits = (float*)(sb + L.logits);
    int* idx = (int*)(sb + L.idx);
    float* wgt = (float*)(sb + L.wgt);
    int* cnt = (int*)(sb + L.cnt);
    int* meta = (int*)(sb + L.meta);
    int* tiles = (int*)(sb + L.tiles);
    int* list = (int*)(sb + L.list);
    uint16_t* xb = (uint16_t*)(sb + L.xb);
    uint16_t* act = (uint16_t*)(sb + L.act);
    float* asum = (float*)(sb + L.asum);
    float* down = (float*)(sb + L.down);
    try {
        sycl::queue& q = laiath_mc::mc_queue();
        launch_router(q, x, router_w, logits, xb, m);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> s(sycl::range<1>(CT * TOPK), h);
            h.parallel_for(sycl::nd_range<1>((size_t)L.nch * NEXP, NEXP), TopkKernel{logits, idx, wgt, cnt, m, s});
        });
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> s(sycl::range<1>(CT * TOPK), h);
            h.parallel_for(sycl::nd_range<1>((size_t)L.nch * NEXP, NEXP),
                           PlaceKernel{idx, cnt, list, tiles, meta, m, L.nch, s, expert_base, n_local});
        });
        launch_gate_up(q, gate_exps, up_exps, xb, tiles, list, meta, act, asum, L.maxt);
        launch_down(q, down_d, down_dmin, down_scales, down_qh, down_qs, act, asum, tiles, list, meta, down, L.maxt);
        if (expert_base == 0 && n_local == NEXP)
            launch_combine(q, down, wgt, out, m);
        else
            launch_combine_ep(q, down, wgt, idx, out, m, expert_base, n_local);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe iq4 prefill_ep error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe iq4 prefill_ep error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe iq4 prefill_ep unknown foreign exception\n"); return -3;
    }
}

// ============================== fork of esimd_qwen4moe_moe_kq_prefill.cpp ==============================
// esimd_qwen4moe_moe_kq_prefill.cpp:57-672 at c909df022, verbatim inside namespace laiath_mc (inner namespace
// q4m_kpf; its helper names Layout / TopkKernel / PlaceKernel / ... repeat those of q4m_pf and stay apart).
namespace laiath_mc {

namespace q4m_kpf {

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using xesimd::lsc_data_size;
using CH = xesimd::cache_hint;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8, MMAX = 2048;
constexpr int TN = 32;        // (token, slot) pairs per tile
constexpr int CT = 64;        // tokens per routing chunk
constexpr int NSB = HIDDEN / 32;                          // 64 sub-blocks of 32 per x row
constexpr int QB = HIDDEN / 256;                          // 8 Q4_K blocks per gate/up row
constexpr int Q4_ROW_QS = QB * 128;                       // 1024 qs bytes per gate/up row

static_assert(HIDDEN % 256 == 0 && FFN % 32 == 0 && FFN % 16 == 0, "shape");
static_assert(TN == 32, "gate/up and down threads hold 2 x 16-pair token tiles");

inline size_t up256(size_t v) { return (v + 255) & ~(size_t)255; }

struct Layout {
    size_t logits, idx, wgt, cnt, meta, tiles, list, xb, xs, act, asum, down, total;
    int nch, maxt;
};

// Scratch layout for m rows; must equal qwen4moe.rs moe_kq_prefill_scratch_bytes.
inline Layout layout(int m) {
    Layout L{};
    const size_t mm = (size_t)m, pairs = mm * TOPK;
    L.nch = (m + CT - 1) / CT;
    L.maxt = (int)((pairs + TN - 1) / TN) + (int)(pairs < (size_t)NEXP ? pairs : (size_t)NEXP);
    size_t o = 0;
    L.logits = o; o += up256(mm * NEXP * 4);
    L.idx = o;    o += up256(pairs * 4);
    L.wgt = o;    o += up256(pairs * 4);
    L.cnt = o;    o += up256((size_t)L.nch * NEXP * 4);
    L.meta = o;   o += 256;
    L.tiles = o;  o += up256((size_t)L.maxt * 16);
    L.list = o;   o += up256(pairs * 4);
    L.xb = o;     o += up256(mm * HIDDEN * 2);
    L.xs = o;     o += up256(mm * NSB * 4);
    L.act = o;    o += up256(pairs * FFN * 2);
    L.asum = o;   o += up256(pairs * (FFN / 8) * 4);
    L.down = o;   o += up256(pairs * HIDDEN * 4);
    L.total = o;
    return L;
}

// f32 -> bf16 bits, round to nearest even; NaN stays a quiet NaN.
template <int N>
ESIMD_INLINE simd<uint16_t, N> f2bf(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    r.merge(simd<uint32_t, N>(0x7FC0u), (u & 0x7FFFFFFFu) > 0x7F800000u);
    return convert<uint16_t>(r);
}

template <int N>
ESIMD_INLINE simd<float, N> bf2f(simd<uint16_t, N> b) {
    simd<uint32_t, N> u = convert<uint32_t>(b) << 16;
    return u.template bit_cast_view<float>();
}

// ============================ L1 router (+ xb, xs) ============================
// XMX router: thread = 8 tokens x 64 experts (4 blocks of 16), 128 k-steps of 16: A = bf16(RNE) x rows [8][16] (2D load
// of x, rows >= m read as 0), B = 16 router rows [16 k][16 experts] (transposed 2D load of the bf16 rows, VNNI pairs),
// f32 accumulate in the systolic order (deterministic). The expert-block-0 threads also store xb (bf16 x, pair
// order x0, x2, x1, x3 inside each 4-element group, see L4) and xs[t, s] = (sum of the first 16 bf16 x of sub-block
// s) + (sum of the last 16), each a fixed tree sum.
sycl::event launch_router(sycl::queue& q, const float* x, const uint16_t* w, float* logits, uint16_t* xb,
                          float* xs, int m) {
    const int ntq = (m + 7) / 8;
    const size_t items = (size_t)ntq * 4;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 4), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int tq = gid >> 2, eq = gid & 3;
            const int t0 = tq * 8, e0 = eq * 64;
            const uint32_t xh = (uint32_t)(m - 1);
            simd<float, 512> acc = 0.0f;          // [eb][8 tokens][16 experts]
            simd<float, 8> xsh = 0.0f;
#pragma unroll 1
            for (int ks = 0; ks < HIDDEN / 16; ++ks) {
                simd<float, 128> xf = xesimd::lsc_load_2d<float, 16, 8, 1, false, false, CH::cached, CH::cached>(
                    x, (uint32_t)(HIDDEN * 4 - 1), xh, (uint32_t)(HIDDEN * 4 - 1), ks * 16, t0);
                simd<uint16_t, 128> xbits = f2bf<128>(xf);
                simd<bf16, 128> a = xbits.template bit_cast_view<bf16>();
#pragma unroll
                for (int eb = 0; eb < 4; ++eb) {
                    simd<uint32_t, 128> bw = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached,
                        CH::cached>((const uint32_t*)w, (uint32_t)(HIDDEN * 2 - 1), (uint32_t)(NEXP - 1),
                                    (uint32_t)(HIDDEN * 2 - 1), ks * 8, e0 + eb * 16);
                    simd<bf16, 256> bb = bw.template bit_cast_view<bf16>();
                    simd<float, 128> c = acc.template select<128, 1>(eb * 128);
                    acc.template select<128, 1>(eb * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bb, a);
                }
                if (eq == 0) {
                    simd<uint16_t, 128> pm;
                    pm.template select<32, 4>(0) = xbits.template select<32, 4>(0);
                    pm.template select<32, 4>(1) = xbits.template select<32, 4>(2);
                    pm.template select<32, 4>(2) = xbits.template select<32, 4>(1);
                    pm.template select<32, 4>(3) = xbits.template select<32, 4>(3);
                    xesimd::lsc_store_2d<uint16_t, 16, 8, CH::none, CH::none>(
                        xb, (uint32_t)(HIDDEN * 2 - 1), xh, (uint32_t)(HIDDEN * 2 - 1), ks * 16, t0, pm);
                    simd<float, 128> xr = bf2f<128>(xbits);
                    simd<float, 8> rs;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        rs[r] = detail::sum<float, float, 16>(simd<float, 16>(xr.template select<16, 1>(r * 16)));
                    if (ks & 1) {
                        simd<uint32_t, 8> lt(0u, 1u);
                        simd_mask<8> live = (lt + (uint32_t)t0) < (uint32_t)m;
                        simd<uint32_t, 8> so = ((lt + (uint32_t)t0) * (uint32_t)NSB + (uint32_t)(ks >> 1)) * 4u;
                        simd<float, 8> sv = xsh + rs;
                        scatter<float, 8>(xs, so, sv, live);
                    } else {
                        xsh = rs;
                    }
                }
            }
#pragma unroll
            for (int eb = 0; eb < 4; ++eb)
                xesimd::lsc_store_2d<float, 16, 8, CH::none, CH::none>(
                    logits, (uint32_t)(NEXP * 4 - 1), xh, (uint32_t)(NEXP * 4 - 1), e0 + eb * 16, t0,
                    simd<float, 128>(acc.template select<128, 1>(eb * 128)));
        });
    });
}

// ============================ L2 top-8 + counts ============================
struct TopkKernel {
    const float* logits;
    int* idx;
    float* wgt;
    int* cnt;
    int m;
    sycl::local_accessor<int, 1> sidx;   // [CT * TOPK]

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int c = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int sgid = (int)sg.get_group_linear_id();
        int* s = sidx.template get_multi_ptr<sycl::access::decorated::no>().get();
        for (int r = 0; r < CT / 16; ++r) {
            const int tl = sgid + 16 * r;
            const int t = c * CT + tl;
            if (t < m) {                                    // sub-group uniform
                float v[16];
#pragma unroll
                for (int k = 0; k < 16; ++k) v[k] = logits[(size_t)t * NEXP + k * 16 + lane];
                float sv[TOPK];
                int si[TOPK];
#pragma unroll
                for (int j = 0; j < TOPK; ++j) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int bi = 0x7fffffff;
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (v[k] > bv) { bv = v[k]; bi = k * 16 + lane; }
                    }
                    const float mx = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                    const int cand = (bv == mx) ? bi : 0x7fffffff;
                    const int mi_raw = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                    const int mi = (mi_raw < NEXP) ? mi_raw : 0;   // no logit > -inf: expert 0 (baseline t_i = 0)
                    sv[j] = mx; si[j] = mi;
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (k * 16 + lane == mi) v[k] = -std::numeric_limits<float>::infinity();
                    }
                }
                if (lane == 0) {
                    const float max_v = sv[0];
                    float sum = 0.0f;
                    float ex[TOPK];
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) { ex[j] = sycl::exp(sv[j] - max_v); sum += ex[j]; }
                    const float inv_sum = 1.0f / sum;
#pragma unroll
                    for (int j = 0; j < TOPK; ++j) {
                        idx[(size_t)t * TOPK + j] = si[j];
                        wgt[(size_t)t * TOPK + j] = ex[j] * inv_sum;
                        s[tl * TOPK + j] = si[j];
                    }
                }
            } else if (lane < TOPK) {
                s[tl * TOPK + lane] = -1;
            }
        }
        sycl::group_barrier(it.get_group());
        int n = 0;
        for (int i = 0; i < CT * TOPK; ++i) n += (s[i] == lid) ? 1 : 0;
        cnt[c * NEXP + lid] = n;
    }
};

// ============================ L3 placement + tiles ============================
struct PlaceKernel {
    const int* idx;
    const int* cnt;
    int* list;
    int* tiles;
    int* meta;
    int m, nch;
    sycl::local_accessor<int, 1> sidx;   // [CT * TOPK]
    int ebase, nlocal;                   // KD3b EP range [ebase, ebase + nlocal) (single card: 0, 256)

    void operator()(sycl::nd_item<1> it) const {
        const int c = (int)it.get_group(0);
        const int e = (int)it.get_local_id(0);
        auto g = it.get_group();
        int* s = sidx.template get_multi_ptr<sycl::access::decorated::no>().get();
        int tot = 0, pre = 0;
        for (int cc = 0; cc < nch; ++cc) {
            const int v = cnt[cc * NEXP + e];
            tot += v;
            if (cc < c) pre += v;
        }
        const int base = sycl::exclusive_scan_over_group(g, tot, sycl::plus<int>());
        for (int i = e; i < CT * TOPK; i += NEXP) {
            const int t = c * CT + i / TOPK;
            s[i] = (t < m) ? idx[(size_t)c * CT * TOPK + i] : -1;
        }
        sycl::group_barrier(g);
        int pos = base + pre;
        for (int i = 0; i < CT * TOPK; ++i) {
            if (s[i] == e) list[pos++] = c * CT * TOPK + i;
        }
        if (c == 0) {                                       // work-group uniform
            // KD3b EP: only this card's experts get tiles (another card's pairs keep their list slots but no tile, so
            // L4 / L5 never touch them and their down rows stay unwritten; L6 skips them). The tile's expert is the
            // card-local index e - ebase (the routed weight planes start at global expert ebase). Single card:
            // every expert local, e - 0 = e: the pre-KD3b tiles.
            const bool loc = e >= ebase && e < ebase + nlocal;
            const int ntl = loc ? (tot + TN - 1) / TN : 0;
            const int tb = sycl::exclusive_scan_over_group(g, ntl, sycl::plus<int>());
            const int tsum = sycl::reduce_over_group(g, ntl, sycl::plus<int>());
            for (int k = 0; k < ntl; ++k) {
                int* tp = tiles + (size_t)(tb + k) * 4;
                tp[0] = e - ebase;
                tp[1] = base + k * TN;
                tp[2] = (tot - k * TN) < TN ? (tot - k * TN) : TN;
                tp[3] = 0;
            }
            if (e == 0) meta[0] = tsum;
        }
    }
};

// Token-tile prologue shared by L4 / L5: sorted positions pc (clamped to the last live pair), pair ids, live mask.
struct TileTok {
    int e, nv;
    simd<uint32_t, TN> pc;
    simd<uint32_t, TN> pid;
};

ESIMD_INLINE TileTok load_tile(const int* tiles, const int* list, int ti) {
    TileTok T;
    simd<int, 4> tl = block_load<int, 4>(tiles + (size_t)ti * 4);
    T.e = tl[0];
    const int st = tl[1];
    T.nv = tl[2];
    simd<uint32_t, TN> lane(0, 1);
    simd<uint32_t, TN> last((uint32_t)(T.nv - 1));
    lane.merge(last, lane > last);
    T.pc = lane + (uint32_t)st;
    simd<int, TN> p = gather<int, TN>(list, T.pc * 4u);
    T.pid = simd<uint32_t, TN>(p);
    return T;
}

// ============================ L4 gate/up + SwiGLU ============================
// thread = one tile (32 pairs) x 8 ffn rows of gate AND up (64 threads per tile, 4 work-groups of 16); fits the
// default 128-GRF mode without spills. acc index (mat * 2 + tt) * 128 + m * 16 + n: mat 0 gate / 1 up, tt = 16-pair
// token tile, m = ffn row of the thread, n = pair lane.
// Q4_K SOA planes per matrix: d / dmin fp16 (block (e * 512 + r) * 8 + b), scales 12 B, qs 128 B. The thread's 8 rows
// x 8 blocks are 64 consecutive blocks; its qs are an 8-row x 1024-byte 2D surface (pitch 1024).
struct Q4Planes {
    const uint16_t* d;
    const uint16_t* dmin;
    const uint8_t* sc;
    const uint8_t* qs;
};

// 6-bit (scale, min) of sub-block j (0..7) from the three scale words of a block (get_scale_min_k4).
template <int N>
ESIMD_INLINE void q4k_scale_min(simd<uint32_t, N> w0, simd<uint32_t, N> w1, simd<uint32_t, N> w2, int j,
                                simd<uint32_t, N>& sc, simd<uint32_t, N>& mn) {
    const uint32_t sh = (uint32_t)(8 * (j & 3));
    simd<uint32_t, N> q0 = (w0 >> sh) & 0xFFu;       // byte j & 3
    simd<uint32_t, N> q4 = (w1 >> sh) & 0xFFu;       // byte (j & 3) + 4
    if (j < 4) {
        sc = q0 & 63u;
        mn = q4 & 63u;
    } else {
        simd<uint32_t, N> q8 = (w2 >> sh) & 0xFFu;   // byte j + 4
        sc = (q8 & 0xFu) | ((q0 >> 6) << 4);
        mn = (q8 >> 4) | ((q4 >> 6) << 4);
    }
}

sycl::event launch_gate_up(sycl::queue& q, Q4Planes G, Q4Planes U, const uint16_t* xb, const float* xs,
                           const int* tiles, const int* list, const int* meta, uint16_t* act, float* asum, int maxt) {
    const size_t items = (size_t)maxt * (FFN / 8);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid / (FFN / 8);
            if (ti >= meta[0]) return;                     // work-group uniform (64 threads per tile)
            const int i0 = (gid % (FFN / 8)) * 8;          // first ffn row of the thread
            TileTok T = load_tile(tiles, list, ti);
            simd<uint32_t, TN> tok = T.pid >> 3;
            simd<uint32_t, TN> xoff = tok * (uint32_t)(HIDDEN * 2);
            simd<uint32_t, TN> soff = tok * (uint32_t)(NSB * 4);
            simd<uint32_t, TN> lanes(0, 1);
            simd_mask<TN> live = lanes < (uint32_t)T.nv;
            const size_t blk0 = ((size_t)T.e * FFN + (size_t)i0) * QB;   // first block of the thread's rows
            const uint32_t* dpl[2] = {(const uint32_t*)(G.d + blk0), (const uint32_t*)(U.d + blk0)};
            const uint32_t* mpl[2] = {(const uint32_t*)(G.dmin + blk0), (const uint32_t*)(U.dmin + blk0)};
            const uint32_t* scb[2] = {(const uint32_t*)(G.sc + blk0 * 12), (const uint32_t*)(U.sc + blk0 * 12)};
            const uint32_t* qsb[2] = {(const uint32_t*)(G.qs + blk0 * 128), (const uint32_t*)(U.qs + blk0 * 128)};
            simd<uint32_t, 8> rows(0u, 1u);
            simd<float, 512> acc = 0.0f;
#pragma unroll 1
            for (int b = 0; b < QB; ++b) {
                // Per matrix and row: d, dmin of block b and its three scale words.
                simd<float, 8> df[2], mf[2];
                simd<uint32_t, 8> w0[2], w1[2], w2[2];
                const uint32_t hs = (uint32_t)(16 * (b & 1));
                simd<uint32_t, 8> doff = rows * 16u + (uint32_t)((b >> 1) * 4);   // u32 word of half row * 8 + b
                simd<uint32_t, 8> so = rows * (uint32_t)(QB * 12) + (uint32_t)(b * 12);
#pragma unroll
                for (int mat = 0; mat < 2; ++mat) {
                    simd<uint32_t, 8> dwb = gather<uint32_t, 8>(dpl[mat], doff);
                    simd<uint32_t, 8> mwb = gather<uint32_t, 8>(mpl[mat], doff);
                    simd<uint16_t, 8> d16 = convert<uint16_t>((dwb >> hs) & 0xFFFFu);
                    simd<uint16_t, 8> m16 = convert<uint16_t>((mwb >> hs) & 0xFFFFu);
                    df[mat] = convert<float>(simd<sycl::half, 8>(d16.template bit_cast_view<sycl::half>()));
                    mf[mat] = convert<float>(simd<sycl::half, 8>(m16.template bit_cast_view<sycl::half>()));
                    w0[mat] = gather<uint32_t, 8>(scb[mat], so);
                    w1[mat] = gather<uint32_t, 8>(scb[mat], so + 4u);
                    w2[mat] = gather<uint32_t, 8>(scb[mat], so + 8u);
                }
#pragma unroll 1
                for (int sp = 0; sp < 4; ++sp) {
                    // qs chunk sp (32 bytes) of the 8 rows, row-major [8 rows][8 words]: low nibbles = sub-block
                    // 2 sp, high nibbles = 2 sp + 1.
                    simd<uint32_t, 64> raw[2];
#pragma unroll
                    for (int mat = 0; mat < 2; ++mat)
                        raw[mat] = xesimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, CH::cached, CH::cached>(
                            qsb[mat], (uint32_t)(Q4_ROW_QS - 1), 7u, (uint32_t)(Q4_ROW_QS - 1), b * 32 + sp * 8, 0);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int j = sp * 2 + s;                 // sub-block in the block
                        const int sbg = b * 8 + j;                // sub-block in the x row
                        const uint32_t kb = (uint32_t)sbg * 64u;  // bf16 byte offset in the xb row
                        // A operands of both matrices: [8 rows][4 words] per half hh (word wi = bytes 4 wi .. 4 wi + 3);
                        // pair kp = 2 wi holds elements 4 wi, 4 wi + 2 and kp = 2 wi + 1 elements 4 wi + 1, 4 wi + 3
                        // (the xb group order x0, x2, x1, x3); each half is the bf16 0x4300 | q = 128 + q.
                        simd<uint32_t, 64> a[2][2];
                        simd<float, 8> dsm[2], dmm[2];
#pragma unroll
                        for (int mat = 0; mat < 2; ++mat) {
                            simd<uint32_t, 8> scu, mnu;
                            q4k_scale_min<8>(w0[mat], w1[mat], w2[mat], j, scu, mnu);
                            dsm[mat] = df[mat] * convert<float>(scu);
                            // the operand is 128 + q: - 128 * d * sc * xs folds into the min term.
                            dmm[mat] = mf[mat] * convert<float>(mnu) + 128.0f * dsm[mat];
                            auto rm = raw[mat].template bit_cast_view<uint32_t, 8, 8>();
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                simd<uint32_t, 32> w = rm.template select<8, 1, 4, 1>(0, hh * 4);
                                if (s == 1) w = w >> 4;
                                a[mat][hh].template select<32, 2>(0) = (w & 0x000F000Fu) | 0x43004300u;
                                a[mat][hh].template select<32, 2>(1) = ((w >> 8) & 0x000F000Fu) | 0x43004300u;
                            }
                        }
#pragma unroll
                        for (int tt = 0; tt < 2; ++tt) {
                            simd<uint32_t, 128> bx[2];
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh)
                                bx[hh] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached,
                                    CH::cached, 16, uint32_t>((const uint32_t*)xb,
                                    xoff.template select<16, 1>(tt * 16) + (kb + (uint32_t)(hh * 32)));
                            simd<float, 16> xsv = gather<float, 16>(xs, soff.template select<16, 1>(tt * 16) + (uint32_t)(sbg * 4));
                            simd<bf16, 256> b0 = bx[0].template bit_cast_view<bf16>();
                            simd<bf16, 256> b1 = bx[1].template bit_cast_view<bf16>();
#pragma unroll
                            for (int mat = 0; mat < 2; ++mat) {
                                simd<bf16, 128> a0 = a[mat][0].template bit_cast_view<bf16>();
                                simd<bf16, 128> a1 = a[mat][1].template bit_cast_view<bf16>();
                                simd<float, 128> tmp = xmx::dpas<8, 8, float, bf16, bf16>(b0, a0);
                                tmp = xmx::dpas<8, 8, float, float, bf16, bf16>(tmp, b1, a1);
                                const int ab = (mat * 2 + tt) * 128;
#pragma unroll
                                for (int mr = 0; mr < 8; ++mr) {
                                    const float sc = dsm[mat][mr];
                                    const float mn = dmm[mat][mr];
                                    simd<float, 16> v = acc.template select<16, 1>(ab + mr * 16);
                                    v += tmp.template select<16, 1>(mr * 16) * sc;
                                    v -= xsv * mn;
                                    acc.template select<16, 1>(ab + mr * 16) = v;
                                }
                            }
                        }
                    }
                }
            }
            // SwiGLU -> bf16 act (8 ffn columns per pair = 4 u32, column pairs in the group order c0, c2, c1, c3: the
            // L5 operand pairing), plus the 8-column sum of the bf16 act (for the Q5_K min term).
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                simd<float, 128> g = acc.template select<128, 1>((0 * 2 + tt) * 128);
                simd<float, 128> u = acc.template select<128, 1>((1 * 2 + tt) * 128);
                simd<float, 128> av = g / (1.0f + exp(-g)) * u;
                simd<uint16_t, 128> abits = f2bf<128>(av);
                simd<float, 128> af = bf2f<128>(abits);
                simd<float, 16> ssum = af.template select<16, 1>(0);
#pragma unroll
                for (int mr = 1; mr < 8; ++mr) ssum += af.template select<16, 1>(mr * 16);
                simd<uint32_t, 64> packed;
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                    const int lo = 4 * (e2 >> 1) + (e2 & 1);
                    packed.template select<16, 1>(e2 * 16) =
                        convert<uint32_t>(simd<uint16_t, 16>(abits.template select<16, 1>(lo * 16))) |
                        (convert<uint32_t>(simd<uint16_t, 16>(abits.template select<16, 1>((lo + 2) * 16))) << 16);
                }
                simd<uint32_t, 16> pcs = T.pc.template select<16, 1>(tt * 16);
                simd_mask<16> lv = live.template select<16, 1>(tt * 16);
                xesimd::lsc_scatter<uint32_t, 4, lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                    (uint32_t*)act, pcs * (uint32_t)(FFN * 2) + (uint32_t)(i0 * 2), packed, lv);
                xesimd::lsc_scatter<float, 1, lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                    asum, pcs * (uint32_t)((FFN / 8) * 4) + (uint32_t)((i0 / 8) * 4), ssum, lv);
            }
        });
    });
}

// ============================ L5 down (Q5_K SOA) ============================
// thread = one tile (32 pairs) x 16 output rows (128 threads per tile); fits the default 128-GRF mode without spills.
// acc index (rg * 2 + tt) * 128 + m * 16 + n: rg = 8-row group of the thread's 16 rows, tt token tile. The A operand
// pairs elements 4 wi, 4 wi + 2 / 4 wi + 1, 4 wi + 3 of a sub-block (the act group order written by L4); each half
// is the exact bf16 0x4300 | q = 128 + q of the 5-bit code q, the 128 offset folded into the f32 min term.
sycl::event launch_down(sycl::queue& q, const uint16_t* dd, const uint16_t* dmn, const uint8_t* scales,
                        const uint8_t* qh, const uint8_t* qs, const uint16_t* act, const float* asum,
                        const int* tiles, const int* list, const int* meta, float* down, int maxt) {
    const size_t items = (size_t)maxt * (HIDDEN / 16);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int ti = gid / (HIDDEN / 16);
            const int r0 = (gid % (HIDDEN / 16)) * 16;
            if (ti >= meta[0]) return;                     // work-group uniform (128 threads per tile)
            TileTok T = load_tile(tiles, list, ti);
            simd<uint32_t, TN> lanes(0, 1);
            simd_mask<TN> live = lanes < (uint32_t)T.nv;
            simd<uint32_t, TN> boff = T.pc * (uint32_t)(FFN * 2);
            simd<uint32_t, TN> soff = T.pc * (uint32_t)((FFN / 8) * 4);
            const size_t rb = (size_t)T.e * HIDDEN + (size_t)r0;          // first row (both blocks per row)
            simd<uint32_t, 16> dw = block_load<uint32_t, 16>((const uint32_t*)dd + rb);
            simd<uint32_t, 16> mw = block_load<uint32_t, 16>((const uint32_t*)dmn + rb);
            const uint32_t* scp = (const uint32_t*)(scales + rb * 24);    // 16 rows x 6 words
            const uint8_t* qs_b = qs + rb * 256;     // 16 rows x 256 B, pitch 256
            const uint8_t* qh_b = qh + rb * 64;      // 16 rows x 64 B, pitch 64
            simd<uint32_t, 16> rw(0u, 6u);
            simd<float, 512> acc = 0.0f;
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                simd<uint16_t, 16> d16 = convert<uint16_t>((dw >> (16 * b)) & 0xFFFFu);
                simd<uint16_t, 16> m16 = convert<uint16_t>((mw >> (16 * b)) & 0xFFFFu);
                simd<float, 16> dbf = convert<float>(simd<sycl::half, 16>(d16.template bit_cast_view<sycl::half>()));
                simd<float, 16> mbf = convert<float>(simd<sycl::half, 16>(m16.template bit_cast_view<sycl::half>()));
                simd<uint32_t, 16> W0 = gather<uint32_t, 16>(scp, (rw + (uint32_t)(b * 3)) * 4u);
                simd<uint32_t, 16> W1 = gather<uint32_t, 16>(scp, (rw + (uint32_t)(b * 3 + 1)) * 4u);
                simd<uint32_t, 16> W2 = gather<uint32_t, 16>(scp, (rw + (uint32_t)(b * 3 + 2)) * 4u);
                simd<uint32_t, 128> qh2 = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, CH::cached,
                    CH::cached>((const uint32_t*)qh_b, 63u, 15u, 63u, b * 8, 0);
                auto qh32 = qh2.template bit_cast_view<uint32_t, 16, 8>();
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    simd<uint32_t, 128> qs2 = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, CH::cached,
                        CH::cached>((const uint32_t*)qs_b, 255u, 15u, 255u, b * 32 + g * 8, 0);
                    auto qs32 = qs2.template bit_cast_view<uint32_t, 16, 8>();
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const int s = 2 * g + hi;
                        const int sb = b * 8 + s;
                        simd<float, 16> ds_s, dm_s;
                        {
                            simd<uint32_t, 16> sc, mn;
                            q4k_scale_min<16>(W0, W1, W2, s, sc, mn);
                            ds_s = dbf * convert<float>(sc);
                            // the operand is 128 + q: - 128 * d * sc * sum(act) folds into the min term.
                            dm_s = mbf * convert<float>(mn) + 128.0f * ds_s;
                        }
                        // A operands [8 rows][4 words] per (rg, hh) (bytes 4 wi .. 4 wi + 3 of qs / qh).
                        simd<uint32_t, 64> a[2][2];
#pragma unroll
                        for (int rg = 0; rg < 2; ++rg) {
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh) {
                                simd<uint32_t, 32> v = qs32.template select<8, 1, 4, 1>(rg * 8, hh * 4);
                                simd<uint32_t, 32> hb = qh32.template select<8, 1, 4, 1>(rg * 8, hh * 4);
                                if (hi) v = v >> 4;
                                hb = hb >> s;
                                a[rg][hh].template select<32, 2>(0) =
                                    (v & 0x000F000Fu) | ((hb & 0x00010001u) << 4) | 0x43004300u;
                                a[rg][hh].template select<32, 2>(1) =
                                    ((v >> 8) & 0x000F000Fu) | (((hb >> 8) & 0x00010001u) << 4) | 0x43004300u;
                            }
                        }
#pragma unroll
                        for (int tt = 0; tt < 2; ++tt) {
                            // Explicit pred + zero pass_thru: the pred-only overload feeds an undefined pass_thru.
                            simd<float, 64> s4 = xesimd::lsc_gather<float, 4, lsc_data_size::u32, CH::cached,
                                CH::cached, 16, uint32_t>(asum, soff.template select<16, 1>(tt * 16) + (uint32_t)(sb * 16),
                                                          simd_mask<16>(1), simd<float, 64>(0.0f));
                            simd<float, 16> S = (s4.template select<16, 1>(0) + s4.template select<16, 1>(16)) +
                                                (s4.template select<16, 1>(32) + s4.template select<16, 1>(48));
                            simd<uint32_t, 128> bx[2];
#pragma unroll
                            for (int hh = 0; hh < 2; ++hh)
                                bx[hh] = xesimd::lsc_gather<uint32_t, 8, lsc_data_size::u32, CH::cached,
                                    CH::cached, 16, uint32_t>((const uint32_t*)act,
                                    boff.template select<16, 1>(tt * 16) + (uint32_t)(sb * 64 + hh * 32));
                            simd<bf16, 256> b0 = bx[0].template bit_cast_view<bf16>();
                            simd<bf16, 256> b1 = bx[1].template bit_cast_view<bf16>();
#pragma unroll
                            for (int rg = 0; rg < 2; ++rg) {
                                simd<bf16, 128> a0 = a[rg][0].template bit_cast_view<bf16>();
                                simd<bf16, 128> a1 = a[rg][1].template bit_cast_view<bf16>();
                                simd<float, 128> tmp = xmx::dpas<8, 8, float, bf16, bf16>(b0, a0);
                                tmp = xmx::dpas<8, 8, float, float, bf16, bf16>(tmp, b1, a1);
                                const int ab = (rg * 2 + tt) * 128;
#pragma unroll
                                for (int mr = 0; mr < 8; ++mr) {
                                    const float ds = ds_s[rg * 8 + mr];
                                    const float dm = dm_s[rg * 8 + mr];
                                    simd<float, 16> v = acc.template select<16, 1>(ab + mr * 16);
                                    v += tmp.template select<16, 1>(mr * 16) * ds;
                                    v -= S * dm;
                                    acc.template select<16, 1>(ab + mr * 16) = v;
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                simd<uint32_t, 16> po = T.pid.template select<16, 1>(tt * 16) * (uint32_t)(HIDDEN * 4);
                simd_mask<16> lv = live.template select<16, 1>(tt * 16);
#pragma unroll
                for (int rg = 0; rg < 2; ++rg) {
                    simd<float, 128> v = acc.template select<128, 1>((rg * 2 + tt) * 128);
                    xesimd::lsc_scatter<float, 8, lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                        down, po + (uint32_t)((r0 + rg * 8) * 4), v, lv);
                }
            }
        });
    });
}

// ============================ L6 combine ============================
// Single card: the pre-KD3b combine verbatim (one launch shape, one expression order; kept as its own instance so the
// device compiler sees exactly the pre-KD3b code: the TU has no fp-contract pragma, so a different body could be
// contracted differently and change the single-card bits).
sycl::event launch_combine(sycl::queue& q, const float* down, const float* wgt, float* out, int m) {
    const size_t items = (size_t)m * (HIDDEN / 256);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, HIDDEN / 256), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int t = gid / (HIDDEN / 256);
            const int c0 = (gid % (HIDDEN / 256)) * 256;
            simd<float, 8> w = block_load<float, 8>(wgt + (size_t)t * TOPK);
            simd<float, 256> acc = block_load<float, 256>(down + ((size_t)t * TOPK) * HIDDEN + c0) * (float)w[0];
#pragma unroll
            for (int j = 1; j < TOPK; ++j) {
                simd<float, 256> d = block_load<float, 256>(down + ((size_t)t * TOPK + j) * HIDDEN + c0);
                acc += d * (float)w[j];
            }
            block_store<float, 256>(out + (size_t)t * HIDDEN + c0, acc);
        });
    });
}

// KD3b EP combine (an EP range narrower than the router only): a slot whose expert is outside [ebase, ebase + nlocal)
// adds nothing and its (never written) down row is not read; a token with no local slot gets 0.
sycl::event launch_combine_ep(sycl::queue& q, const float* down, const float* wgt, const int* idx, float* out, int m,
                              int ebase, int nlocal) {
    const size_t items = (size_t)m * (HIDDEN / 256);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(items, HIDDEN / 256), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int t = gid / (HIDDEN / 256);
            const int c0 = (gid % (HIDDEN / 256)) * 256;
            simd<float, 8> w = block_load<float, 8>(wgt + (size_t)t * TOPK);
            simd<int, 8> le = block_load<int, 8>(idx + (size_t)t * TOPK) - ebase;
            simd<float, 256> acc = 0.0f;
#pragma unroll
            for (int j = 0; j < TOPK; ++j) {
                if ((int)le[j] < 0 || (int)le[j] >= nlocal) continue;   // another card's expert (thread-uniform)
                simd<float, 256> d = block_load<float, 256>(down + ((size_t)t * TOPK + j) * HIDDEN + c0);
                acc += d * (float)w[j];
            }
            block_store<float, 256>(out + (size_t)t * HIDDEN + c0, acc);
        });
    });
}

}  // namespace q4m_kpf
}  // namespace laiath_mc

// Reuse rejected (DA-35): the single-card entry laiath_qwen4moe_moe_kq_prefill_ep was considered; it cannot carry
// the EP instance because the decoupling requirement (plan 18.3 K2) forbids EP arms in single-card TUs.
// Copied from esimd_qwen4moe_moe_kq_prefill.cpp:680-744 at c909df022; same contract as
// laiath_mc_qwen4moe_moe_iq4_prefill_ep (source comment :674-679).
extern "C" LAIATH_MC_API
int laiath_mc_qwen4moe_moe_kq_prefill_ep(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qs,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    float* out, void* scratch, long long scratch_bytes,
    int m, int hidden, int ffn, int n_experts, int k, int expert_base, int n_local)
{
    using namespace laiath_mc::q4m_kpf;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qs || !up_d || !up_dmin
        || !up_scales || !up_qs || !down_d || !down_dmin || !down_scales || !down_qh || !down_qs
        || !out || !scratch) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK || m < 1 || m > MMAX) return -4;
    if (expert_base < 0 || n_local < 1 || expert_base > NEXP - n_local) return -4;
    const Layout L = layout(m);
    if (scratch_bytes < (long long)L.total) return -4;
    const uintptr_t a64 = (uintptr_t)down_qh | (uintptr_t)down_qs | (uintptr_t)gate_qs | (uintptr_t)up_qs
        | (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)scratch;
    const uintptr_t a16 = (uintptr_t)out | (uintptr_t)gate_d | (uintptr_t)gate_dmin | (uintptr_t)up_d | (uintptr_t)up_dmin;
    const uintptr_t a4 = (uintptr_t)gate_scales | (uintptr_t)up_scales
        | (uintptr_t)down_d | (uintptr_t)down_dmin | (uintptr_t)down_scales;
    if ((a64 & 63) || (a16 & 15) || (a4 & 3)) return -4;
    uint8_t* sb = static_cast<uint8_t*>(scratch);
    float* logits = (float*)(sb + L.logits);
    int* idx = (int*)(sb + L.idx);
    float* wgt = (float*)(sb + L.wgt);
    int* cnt = (int*)(sb + L.cnt);
    int* meta = (int*)(sb + L.meta);
    int* tiles = (int*)(sb + L.tiles);
    int* list = (int*)(sb + L.list);
    uint16_t* xb = (uint16_t*)(sb + L.xb);
    float* xs = (float*)(sb + L.xs);
    uint16_t* act = (uint16_t*)(sb + L.act);
    float* asum = (float*)(sb + L.asum);
    float* down = (float*)(sb + L.down);
    try {
        sycl::queue& q = laiath_mc::mc_queue();
        launch_router(q, x, router_w_bf16, logits, xb, xs, m);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> s(sycl::range<1>(CT * TOPK), h);
            h.parallel_for(sycl::nd_range<1>((size_t)L.nch * NEXP, NEXP), TopkKernel{logits, idx, wgt, cnt, m, s});
        });
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> s(sycl::range<1>(CT * TOPK), h);
            h.parallel_for(sycl::nd_range<1>((size_t)L.nch * NEXP, NEXP),
                           PlaceKernel{idx, cnt, list, tiles, meta, m, L.nch, s, expert_base, n_local});
        });
        launch_gate_up(q, Q4Planes{gate_d, gate_dmin, gate_scales, gate_qs}, Q4Planes{up_d, up_dmin, up_scales, up_qs},
                       xb, xs, tiles, list, meta, act, asum, L.maxt);
        launch_down(q, down_d, down_dmin, down_scales, down_qh, down_qs, act, asum, tiles, list, meta, down, L.maxt);
        if (expert_base == 0 && n_local == NEXP)
            launch_combine(q, down, wgt, out, m);
        else
            launch_combine_ep(q, down, wgt, idx, out, m, expert_base, n_local);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe kq prefill_ep error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe kq prefill_ep error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe kq prefill_ep unknown foreign exception\n"); return -3;
    }
}

// ============================== fork of esimd_qwen4moe_moe_q5k_rows.cpp ==============================
// The source's file-scope pragma (esimd_qwen4moe_moe_q5k_rows.cpp:22), stated here so it covers this section only,
// as in the source TU (the two prefill sources carry none; the build's -ffp-contract=off -fno-associative-math
// already mean the same for every MC TU).
#pragma clang fp contract(off) reassociate(off)
// esimd_qwen4moe_moe_q5k_rows.cpp:34-514 at c909df022, verbatim inside namespace laiath_mc except l3_split()
// (see the file comment, change (4)).
namespace laiath_mc {

namespace q4m_moe_q5k_rows {

using namespace sycl::ext::intel::esimd;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8;
constexpr int M_MAX = 5;
constexpr int XS = HIDDEN / 32;  // 64 sub-block sums per row

// m = 1 kernel configuration (L1_W_HINT 2 / L2_W_HINT 2 / L3_W_HINT 0, RPT 1, BPR 1, WG 32, R3 1, WG3 16, EB 1).
constexpr int L1H = 2, L2H = 2, L3H = 0;
constexpr int WG_THREADS = 32, WG3 = 16;

// ---- verbatim m = 1 code (esimd_qwen4moe_moe_q5k_decode.cpp) ----
template <int H, typename T, int NB, int A = 16>
ESIMD_INLINE simd<T, NB / sizeof(T)> ldw(const void* p) {
    constexpr int N = NB / (int)sizeof(T);
    if constexpr (H == 0) {
        return block_load<T, N>((const T*)p, properties{alignment<A>});
    } else if constexpr (H == 1) {
        simd<uint32_t, NB / 4> r = block_load<uint32_t, NB / 4>((const uint32_t*)p,
            properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<(A < 4 ? 4 : A)>});
        return r.template bit_cast_view<T>();
    } else {
        simd<uint32_t, NB / 4> r = block_load<uint32_t, NB / 4>((const uint32_t*)p,
            properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::cached>, alignment<(A < 4 ? 4 : A)>});
        return r.template bit_cast_view<T>();
    }
}

ESIMD_INLINE float esimd_exp1(float v) {
    simd<float, 8> t(v);
    simd<float, 8> r = exp(t);
    return r[0];
}

template <int N>
ESIMD_INLINE simd<float, N> bf16r(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + (((u >> 16) & 1u) + 0x7fffu)) & 0xffff0000u;
    simd_mask<N> isnan = (u & 0x7fffffffu) > 0x7f800000u;
    r.merge(u, isnan);
    simd<float, N> o = r.template bit_cast_view<float>();
    return o;
}

// ============================ launch 1 ============================
// One launch-1 task of the m = 1 kernel, with row pointers (x, logits, sha, ssc, xr, ctr, idx_out, wgt_out, xs).
ESIMD_INLINE void l1_task(int t, const float* x, const uint16_t* router_w,
                          const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                          const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha,
                          float* ssc, float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs, int sffn) {
    if (t < NEXP) {
        const uint16_t* w = router_w + (size_t)t * HIDDEN;
        simd<float, 64> acc = 0.0f;
#pragma unroll 1
        for (int o = 0; o < HIDDEN; o += 256) {
            simd<uint16_t, 64> wu[4];
            simd<float, 64> xv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                wu[u] = ldw<L1H, uint16_t, 128>(w + o + u * 64);
                xv[u] = block_load<float, 64>(x + o + u * 64);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                simd<uint32_t, 64> wi = wu[u];
                wi <<= 16;
                simd<float, 64> wf = wi.template bit_cast_view<float>();
                acc += wf * bf16r<64>(xv[u]);
            }
        }
        logits[t] = detail::sum<float, float, 64>(acc);
        fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();
        simd<uint32_t, 1> tk = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd_mask<1>(1));
        if (tk[0] == (uint32_t)(NEXP - 1)) {
            fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();
            simd<float, 256> v;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                v.template select<64, 1>(u * 64) = block_load<float, 64>(
                    logits + u * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
            const float ninf = -std::numeric_limits<float>::infinity();
            v.merge(simd<float, 256>(ninf), !(v > ninf));
            simd<uint32_t, 256> iota;
#pragma unroll
            for (int u = 0; u < 256; u += 16) iota.template select<16, 1>(u) = simd<uint32_t, 16>(0, 1) + (uint32_t)u;
            simd<float, 8> sv;
            simd<int32_t, 8> si;
#pragma unroll
            for (int r = 0; r < TOPK; ++r) {
                const float m = hmax<float>(v);
                simd<uint32_t, 256> cand = 0x7fffffffu;
                cand.merge(iota, v == m);
                const uint32_t mi_raw = hmin<uint32_t>(cand);
                const uint32_t mi = (mi_raw < (uint32_t)NEXP) ? mi_raw : 0u;
                sv[r] = m; si[r] = (int32_t)mi;
                v.merge(simd<float, 256>(ninf), iota == mi);
            }
            const float smax = sv[0];
            simd<float, 8> ex = exp(sv - smax);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < TOPK; ++j) sum += ex[j];
            simd<float, 8> wv = ex * (1.0f / sum);
            block_store<int32_t, 8>(idx_out, si);
            block_store<float, 8>(wgt_out, wv);
            atomic_update<atomic_op::store, uint32_t, 1>(ctr, simd<uint32_t, 1>(0), simd<uint32_t, 1>(0), simd_mask<1>(1));
        }
    } else if (t < NEXP + sffn) {   // sffn: shared-expert rows (512; 256 on a TP2 rank, KD3b)
        const int i = t - NEXP;
        const int8_t* gv = (const int8_t*)sg_v + (size_t)i * HIDDEN;
        const int8_t* uv = (const int8_t*)su_v + (size_t)i * HIDDEN;
        simd<float, 64> gsc = convert<float>(ldw<L1H, sycl::half, 128>((const sycl::half*)sg_s + (size_t)i * 64));
        simd<float, 64> usc = convert<float>(ldw<L1H, sycl::half, 128>((const sycl::half*)su_s + (size_t)i * 64));
        simd<float, 32> ga = 0.0f, ua = 0.0f;
#pragma unroll 1
        for (int o = 0; o < HIDDEN; o += 256) {
            simd<int8_t, 256> gq = ldw<L1H, int8_t, 256>(gv + o);
            simd<int8_t, 256> uq = ldw<L1H, int8_t, 256>(uv + o);
            simd<float, 256> xv;
#pragma unroll
            for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(x + o + u * 64);
            xv = bf16r<256>(xv);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                simd<float, 32> xb = xv.template select<32, 1>(b * 32);
                simd<float, 32> gf = simd<float, 32>(gq.template select<32, 1>(b * 32));
                simd<float, 32> uf = simd<float, 32>(uq.template select<32, 1>(b * 32));
                ga += (gf * xb) * (float)gsc[o / 32 + b];
                ua += (uf * xb) * (float)usc[o / 32 + b];
            }
        }
        const float g = detail::sum<float, float, 32>(ga);
        const float u = detail::sum<float, float, 32>(ua);
        sha[i] = (g / (1.0f + esimd_exp1(-g))) * u;
        {
            // HIDDEN / sffn down rows per item (4i..4i+3 at 512): i * 4 * 512 == i * HIDDEN bytes whatever sffn
            const uint32_t* pv = (const uint32_t*)((const int8_t*)shd_v + (size_t)i * HIDDEN);
#pragma unroll
            for (int u2 = 0; u2 < 8; ++u2)
                prefetch<uint32_t, 64>(pv + u2 * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
            const uint32_t* ps = (const uint32_t*)((const sycl::half*)shd_s + (size_t)i * 4 * 16);
            prefetch<uint32_t, 32>(ps, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
        }
    } else {
        simd<float, 64> acc = 0.0f;
#pragma unroll 1
        for (int o = 0; o < HIDDEN; o += 256) {
            simd<float, 64> wv[4], xv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                wv[u] = block_load<float, 64>(gate_inp + o + u * 64);
                xv[u] = bf16r<64>(block_load<float, 64>(x + o + u * 64));
                block_store<float, 64>(xr + o + u * 64, xv[u]);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc += wv[u] * xv[u];
                xs[(o + u * 64) / 32] = detail::sum<float, float, 32>(xv[u].template select<32, 1>(0));
                xs[(o + u * 64) / 32 + 1] = detail::sum<float, float, 32>(xv[u].template select<32, 1>(32));
            }
        }
        const float v = detail::sum<float, float, 64>(acc);
        ssc[0] = 1.0f / (1.0f + esimd_exp1(-v));
    }
}

template <int M>
sycl::event launch1(sycl::queue& q, const float* x, const uint16_t* router_w,
                    const void* sg_s, const void* sg_v, const void* su_s, const void* su_v,
                    const float* gate_inp, const void* shd_s, const void* shd_v, float* logits, float* sha, float* ssc,
                    float* xr, uint32_t* ctr, int* idx_out, float* wgt_out, float* xs, int sffn) {
    const int n_task = NEXP + sffn + 1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t)n_task * M), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t = (int)id[0] / M;
            const int r = (int)id[0] % M;
            l1_task(t, x + (size_t)r * HIDDEN, router_w, sg_s, sg_v, su_s, su_v, gate_inp, shd_s, shd_v,
                    logits + (size_t)r * NEXP, sha + (size_t)r * FFN, ssc + r, xr + (size_t)r * HIDDEN, ctr + r,
                    idx_out + r * TOPK, wgt_out + r * TOPK, xs + (size_t)r * XS, sffn);
        });
    });
}

// ============================ launch 2 ============================
ESIMD_INLINE void decode_scales(const uint8_t* sp, const sycl::half* dp, const sycl::half* dmp, simd<float, 64>& S, simd<float, 64>& M) {
    simd<uint8_t, 96> sb;
    sb.template select<64, 1>(0) = ldw<L2H, uint8_t, 64, 32>(sp);
    sb.template select<32, 1>(64) = ldw<L2H, uint8_t, 32, 32>(sp + 64);
    simd<float, 8> df = convert<float>(ldw<L2H, sycl::half, 16, 16>(dp));
    simd<float, 8> dmf = convert<float>(ldw<L2H, sycl::half, 16, 16>(dmp));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        simd<int32_t, 8> qj = sb.template select<8, 12>(j);
        simd<int32_t, 8> qj4 = sb.template select<8, 12>(4 + j);
        simd<int32_t, 8> qj8 = sb.template select<8, 12>(8 + j);
        simd<int32_t, 8> sc_lo = qj & 63, mn_lo = qj4 & 63;
        simd<int32_t, 8> sc_hi = (qj8 & 15) | ((qj >> 6) << 4);
        simd<int32_t, 8> mn_hi = (qj8 >> 4) | ((qj4 >> 6) << 4);
        S.template select<8, 8>(j) = df * convert<float>(sc_lo);
        M.template select<8, 8>(j) = dmf * convert<float>(mn_lo);
        S.template select<8, 8>(4 + j) = df * convert<float>(sc_hi);
        M.template select<8, 8>(4 + j) = dmf * convert<float>(mn_hi);
    }
}

ESIMD_INLINE void down_pf(int e, int row, const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd) {
    const size_t pblk = ((size_t)e * HIDDEN + (size_t)row * 4) * 2;
    const uint32_t* pq = (const uint32_t*)(dql + pblk * 128);
#pragma unroll
    for (int u = 0; u < 4; ++u)
        prefetch<uint32_t, 64>(pq + u * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
    const uint32_t* ph = (const uint32_t*)(dqh + pblk * 64);
#pragma unroll
    for (int u = 0; u < 2; ++u)
        prefetch<uint32_t, 64>(ph + u * 64, properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
    prefetch<uint32_t, 32>((const uint32_t*)((const uint8_t*)dsc + pblk * 16),
                           properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<16>});
    prefetch<uint32_t, 4>((const uint32_t*)((const uint8_t*)dd + pblk * 2),
                          properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<4>});
}


template <int M>
sycl::event launch2(sycl::queue& q, const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                    const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                    const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                    const float* xr, const float* xs, const int* idx_in, float* act, int ebase, int nlocal) {
    constexpr size_t n_thr = (size_t)M * TOPK * FFN;
    static_assert(FFN % WG_THREADS == 0, "a WG must stay in one (row, slot) pair");
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_thr, (size_t)WG_THREADS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = (int)it.get_global_id(0);
            const int pair = gid / FFN;                 // (row, slot), uniform in the WG
            const int i = gid % FFN;
            const int r = pair / TOPK;
            simd<int32_t, M * TOPK> ids;
#pragma unroll
            for (int r2 = 0; r2 < M; ++r2) ids.template select<TOPK, 1>(r2 * TOPK) = block_load<int32_t, TOPK>(idx_in + r2 * TOPK);
            const int e = ids[pair];
            {
                simd<int32_t, M * TOPK> iota(0, 1);
                simd_mask<M * TOPK> earlier = (ids == e) & (iota < pair);
                if (earlier.any()) return;              // an earlier (row, slot) pair owns e; no barrier in this kernel
            }
            // Slots holding e in every row c >= r (bit mask; 0 = row not covered).
            uint32_t slots[M];
            int first[M];
#pragma unroll
            for (int c = 0; c < M; ++c) {
                simd_mask<TOPK> eq = ids.template select<TOPK, 1>(c * TOPK) == e;
                simd<uint32_t, TOPK> iota8(0, 1);
                simd<uint32_t, TOPK> cand = 0xffffu;
                cand.merge(iota8, eq);
                first[c] = (int)hmin<uint32_t>(cand);
                slots[c] = (c >= r) ? pack_mask(eq) : 0u;
            }
            // KD3b EP: another card's expert: its act rows (every covered (row, slot)) are 0 and nothing is loaded
            // (single card ebase 0 / nlocal 256: never taken; no barrier in this kernel).
            if (e < ebase || e >= ebase + nlocal) {
#pragma unroll
                for (int c = 0; c < M; ++c) {
                    if (slots[c] == 0u) continue;
                    float* actc = act + (size_t)c * TOPK * FFN + (size_t)i;
#pragma unroll 1
                    for (int j2 = first[c]; j2 < TOPK; ++j2)
                        if ((slots[c] >> j2) & 1u) actc[(size_t)j2 * FFN] = 0.0f;
                }
                return;
            }
            const int el = e - ebase;   // card-local expert (the routed planes start at global expert ebase)
            // The m = 1 thread body (RPT 1, BPR 1) with its per-row part repeated for every covered row c: each
            // block's weights are loaded and decoded once; row c's accumulation order (s, c4, w) is the m = 1 order.
            const size_t base = ((size_t)el * FFN + (size_t)i) * 8;
            const uint8_t* qsp[2] = {gqs, uqs};
            const uint8_t* qhp[2] = {gqh, uqh};
            simd<float, 64> S[2], Mn[2];
            simd<float, 32> acc[M][2];
            decode_scales(gsc + base * 12, gd + base, gdm + base, S[0], Mn[0]);
            decode_scales(usc + base * 12, ud + base, udm + base, S[1], Mn[1]);
#pragma unroll
            for (int c = 0; c < M; ++c) {
                acc[c][0] = 0.0f;
                acc[c][1] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                simd<uint8_t, 128> qs[2];
                simd<uint8_t, 32> qh[2];
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    qs[w] = ldw<L2H, uint8_t, 128>(qsp[w] + (base + s) * 128);
                    qh[w] = ldw<L2H, uint8_t, 32>(qhp[w] + (base + s) * 32);
                }
#pragma unroll
                for (int c = 0; c < M; ++c) {
                    if (slots[c] == 0u) continue;
                    const float* xrc = xr + (size_t)c * HIDDEN;
                    simd<float, 256> xv;
#pragma unroll
                    for (int u = 0; u < 4; ++u) xv.template select<64, 1>(u * 64) = block_load<float, 64>(xrc + s * 256 + u * 64);
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        simd<float, 32> xlo = xv.template select<32, 1>(c4 * 64);
                        simd<float, 32> xhi = xv.template select<32, 1>(c4 * 64 + 32);
#pragma unroll
                        for (int w = 0; w < 2; ++w) {
                            simd<int32_t, 32> qb = qs[w].template select<32, 1>(c4 * 32);
                            simd<int32_t, 32> hb = qh[w];
                            simd<int32_t, 32> lo = (qb & 15) | (((hb >> (2 * c4)) & 1) << 4);
                            simd<int32_t, 32> hi = (qb >> 4) | (((hb >> (2 * c4 + 1)) & 1) << 4);
                            acc[c][w] += (convert<float>(lo) * xlo) * (float)S[w][s * 8 + 2 * c4];
                            acc[c][w] += (convert<float>(hi) * xhi) * (float)S[w][s * 8 + 2 * c4 + 1];
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < M; ++c) {
                if (slots[c] == 0u) continue;
                const simd<float, 64> xsum = block_load<float, 64>(xs + (size_t)c * XS);
                const float gsum = detail::sum<float, float, 32>(acc[c][0]) - detail::sum<float, float, 64>(Mn[0] * xsum);
                const float usum = detail::sum<float, float, 32>(acc[c][1]) - detail::sum<float, float, 64>(Mn[1] * xsum);
                const float v = (gsum / (1.0f + esimd_exp1(-gsum))) * usum;
                float* actc = act + (size_t)c * TOPK * FFN + (size_t)i;
                actc[(size_t)first[c] * FFN] = v;
                if (slots[c] & (slots[c] - 1u)) {              // expert repeated in this row (top-8 fallback)
#pragma unroll 1
                    for (int j2 = first[c] + 1; j2 < TOPK; ++j2)
                        if ((slots[c] >> j2) & 1u) actc[(size_t)j2 * FFN] = v;
                }
            }
            down_pf(el, i, dql, dqh, dsc, dd);
        });
    });
}

// ============================ launch 3 ============================
// The m = 1 kernel's launch-3 body (R3 1, EB 1) for output row i0 of one row's (idx, wgt, act, sha, ssc, out).
// SF: shared-expert rows (512: the pre-KD3b body; 256: TP2 rank, = the m = 1 launch3<256> at R3 1). ebase / nlocal:
// EP range (0 / 256 single card: every slot local).
template <int SF>
ESIMD_INLINE void l3_body(int i0, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g, const sycl::half* d_g,
                          const void* shd_s, const void* shd_v,
                          const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                          float* out, int ebase, int nlocal) {
    static_assert(SF == 512 || SF == 256, "shared ffn 512 or 256");
    simd<int32_t, 8> eidx = block_load<int32_t, 8>(idx);
    simd<float, 8> wj = block_load<float, 8>(wgt);
    simd<float, 32> tot = 0.0f;
#pragma unroll 1
    for (int j0 = 0; j0 < TOPK; ++j0) {
        const int e = eidx[j0] - ebase;
        if (e < 0 || e >= nlocal) continue;   // another card's expert: no load, no term
        const size_t blk0 = ((size_t)e * HIDDEN + (size_t)i0) * 2;
        simd<uint8_t, 256> ql = ldw<L3H, uint8_t, 256>(ql_g + blk0 * 128);
        simd<uint8_t, 128> qh = ldw<L3H, uint8_t, 128>(qh_g + blk0 * 64);
        simd<int8_t, 32> sci = ldw<L3H, int8_t, 32>(sc_g + blk0 * 16);
        simd<sycl::half, 2> dh = ldw<L3H, sycl::half, 4, 4>(d_g + blk0);
        const float w = wj[j0];
        const float* actj = act + j0 * FFN;
        simd<float, 2> df = convert<float>(dh);
        simd<float, 32> acc = 0.0f;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            simd<float, 16> scf = convert<float>(simd<int32_t, 16>(sci.template select<16, 1>(b * 16))) * (float)df[b];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const float* ab = actj + b * 256 + hf * 128;
                simd<float, 32> a1 = block_load<float, 32>(ab + 0);
                simd<float, 32> a2 = block_load<float, 32>(ab + 32);
                simd<float, 32> a3 = block_load<float, 32>(ab + 64);
                simd<float, 32> a4 = block_load<float, 32>(ab + 96);
                const int k = b;
                simd<uint8_t, 32> qll = ql.template select<32, 1>(k * 128 + hf * 64);
                simd<uint8_t, 32> qlh = ql.template select<32, 1>(k * 128 + hf * 64 + 32);
                simd<uint8_t, 32> qhv = qh.template select<32, 1>(k * 64 + hf * 32);
                simd<float, 32> fq1 = convert<float>(simd<int32_t, 32>((qll & 0x0F) | ((qhv & 0x03) << 4)) - 32);
                simd<float, 32> fq2 = convert<float>(simd<int32_t, 32>((qlh & 0x0F) | (((qhv >> 2) & 0x03) << 4)) - 32);
                simd<float, 32> fq3 = convert<float>(simd<int32_t, 32>(((qll >> 4) & 0x0F) | (((qhv >> 4) & 0x03) << 4)) - 32);
                simd<float, 32> fq4 = convert<float>(simd<int32_t, 32>(((qlh >> 4) & 0x0F) | (((qhv >> 6) & 0x03) << 4)) - 32);
                fq1.template select<16, 1>(0) *= (float)scf[hf * 8 + 0]; fq1.template select<16, 1>(16) *= (float)scf[hf * 8 + 1];
                fq2.template select<16, 1>(0) *= (float)scf[hf * 8 + 2]; fq2.template select<16, 1>(16) *= (float)scf[hf * 8 + 3];
                fq3.template select<16, 1>(0) *= (float)scf[hf * 8 + 4]; fq3.template select<16, 1>(16) *= (float)scf[hf * 8 + 5];
                fq4.template select<16, 1>(0) *= (float)scf[hf * 8 + 6]; fq4.template select<16, 1>(16) *= (float)scf[hf * 8 + 7];
                acc += fq1 * a1;
                acc += fq2 * a2;
                acc += fq3 * a3;
                acc += fq4 * a4;
            }
        }
        tot += acc * w;
    }
    if constexpr (SF == 512) {
    simd<float, 512> sx;
#pragma unroll
    for (int u = 0; u < 8; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
    simd<float, 16> dsc = convert<float>(ldw<L3H, sycl::half, 32, 32>((const sycl::half*)shd_s + (size_t)i0 * 16));
    const float sscv = ssc[0];
    simd<float, 32> sacc = 0.0f;
    const int8_t* vp = (const int8_t*)shd_v + (size_t)i0 * FFN;
    simd<int8_t, 256> q0 = ldw<L3H, int8_t, 256>(vp);
    simd<int8_t, 256> q1 = ldw<L3H, int8_t, 256>(vp + 256);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
        sacc += (simd<float, 32>(q1.template select<32, 1>(b * 32)) * sx.template select<32, 1>(256 + b * 32)) * (float)dsc[8 + b];
    }
    const float comb = detail::sum<float, float, 32>(tot);
    out[i0] = comb + sscv * detail::sum<float, float, 32>(sacc);
    } else {
    simd<float, 256> sx;
#pragma unroll
    for (int u = 0; u < 4; ++u) sx.template select<64, 1>(u * 64) = block_load<float, 64>(sha + u * 64);
    simd<float, 8> dsc = convert<float>(ldw<L3H, sycl::half, 16, 16>((const sycl::half*)shd_s + (size_t)i0 * 8));
    const float sscv = ssc[0];
    simd<float, 32> sacc = 0.0f;
    const int8_t* vp = (const int8_t*)shd_v + (size_t)i0 * SF;
    simd<int8_t, 256> q0 = ldw<L3H, int8_t, 256>(vp);
#pragma unroll
    for (int b = 0; b < 8; ++b)
        sacc += (simd<float, 32>(q0.template select<32, 1>(b * 32)) * sx.template select<32, 1>(b * 32)) * (float)dsc[b];
    const float comb = detail::sum<float, float, 32>(tot);
    out[i0] = comb + sscv * detail::sum<float, float, 32>(sacc);
    }
}

// K-M12: launch 3 runs one thread per (output element, row) unless LAIATH_Q4M_MOE_ROWS_L3SPLIT=0 (the r3 form: one
// thread per output element walking the rows). Both forms run the same per-row body, so both are bit-equal.
inline bool l3_split() {
    // MC fork: the split form (the source default) always; laiath_diag_getenv is internal to laiath_kernels (not
    // exported), so the LAIATH_Q4M_MOE_ROWS_L3SPLIT=0 diagnostics override is not forked. Both forms are bit-equal.
    return true;
}

template <int M, int SF>
sycl::event launch3(sycl::queue& q, const uint8_t* ql_g, const uint8_t* qh_g, const int8_t* sc_g, const sycl::half* d_g,
                    const void* shd_s, const void* shd_v,
                    const int* idx, const float* wgt, const float* act, const float* sha, const float* ssc,
                    float* out, int ebase, int nlocal) {
    if (l3_split()) {
        // K-M12: one thread per (output element, row), rows of one element on adjacent threads; same body as the
        // loop below (bit-equal).
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)HIDDEN * M, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (int)it.get_global_id(0);
                const int i0 = g / M, r = g % M;
                l3_body<SF>(i0, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                            act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN,
                            ebase, nlocal);
            });
        });
    }
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)HIDDEN, (size_t)WG3), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int i0 = (int)it.get_global_id(0);
#pragma unroll 1
            for (int r = 0; r < M; ++r)
                l3_body<SF>(i0, ql_g, qh_g, sc_g, d_g, shd_s, shd_v, idx + r * TOPK, wgt + r * TOPK,
                            act + (size_t)r * TOPK * FFN, sha + (size_t)r * FFN, ssc + r, out + (size_t)r * HIDDEN,
                            ebase, nlocal);
        });
    });
}

template <int M>
void launch_all(sycl::queue& q, const float* x, const uint16_t* router_w,
                const sycl::half* gd, const sycl::half* gdm, const uint8_t* gsc, const uint8_t* gqh, const uint8_t* gqs,
                const sycl::half* ud, const sycl::half* udm, const uint8_t* usc, const uint8_t* uqh, const uint8_t* uqs,
                const uint8_t* dql, const uint8_t* dqh, const int8_t* dsc, const sycl::half* dd,
                const void* sgs, const void* sgv, const void* sus, const void* suv, const void* sds, const void* sdv,
                const float* gate_inp, float* out, float* logits, int* idx, float* wgt, float* act, float* sha,
                float* ssc, float* xr, float* xs, uint32_t* ctr, int ebase, int nlocal, int sffn) {
    launch1<M>(q, x, router_w, sgs, sgv, sus, suv, gate_inp, sds, sdv, logits, sha, ssc, xr, ctr, idx, wgt, xs, sffn);
    launch2<M>(q, gd, gdm, gsc, gqh, gqs, ud, udm, usc, uqh, uqs, dql, dqh, dsc, dd, xr, xs, idx, act, ebase, nlocal);
    if (sffn == 512)
        launch3<M, 512>(q, dql, dqh, dsc, dd, sds, sdv, idx, wgt, act, sha, ssc, out, ebase, nlocal);
    else
        launch3<M, 256>(q, dql, dqh, dsc, dd, sds, sdv, idx, wgt, act, sha, ssc, out, ebase, nlocal);
}

} // namespace q4m_moe_q5k_rows
}  // namespace laiath_mc

// Reuse rejected (DA-35): the single-card entry laiath_qwen4moe_moe_q5k_decode_rows_ep was considered; it cannot
// carry the EP / TP2 instance because the decoupling requirement (plan 18.3 K2) forbids EP / TP2 arms in
// single-card TUs. Copied from esimd_qwen4moe_moe_q5k_rows.cpp:520-580 at c909df022; same contract as that entry
// (source comment :516-519): row r of a call == laiath_mc_qwen4moe_moe_q5k_decode_ep (mc_qwen4moe_moe_decode.cpp)
// on row r with the same EP values, bit for bit; 2 <= m <= 5; sha row stride stays 512 floats.
extern "C" LAIATH_MC_API
int laiath_mc_qwen4moe_moe_q5k_decode_rows_ep(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qh,
    const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qh,
    const uint8_t* up_qs,
    const uint8_t* down_ql, const uint8_t* down_qh, const int8_t* down_scales, const uint16_t* down_d,
    const uint16_t* sh_gate_sc, const int8_t* sh_gate_va, const uint16_t* sh_up_sc, const int8_t* sh_up_va,
    const uint16_t* sh_down_sc, const int8_t* sh_down_va, const float* shexp_gate_inp,
    float* out, float* logits, int32_t* idx, float* wgt, float* act, float* sha, float* ssc, float* xr,
    float* xs, uint32_t* ctr, int hidden, int ffn, int n_experts, int k, int m, int expert_base, int n_local,
    int shared_ffn)
{
    using namespace laiath_mc::q4m_moe_q5k_rows;
    if (m < 2 || m > M_MAX) return -4;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qh || !gate_qs || !up_d
        || !up_dmin || !up_scales || !up_qh || !up_qs || !down_ql || !down_qh || !down_scales || !down_d
        || !sh_gate_sc || !sh_gate_va || !sh_up_sc || !sh_up_va || !sh_down_sc || !sh_down_va
        || !shexp_gate_inp || !out || !logits || !idx || !wgt || !act || !sha || !ssc || !xr || !xs || !ctr)
        return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK) return -4;
    if (expert_base < 0 || n_local < 1 || expert_base > NEXP - n_local) return -4;
    if (shared_ffn != 512 && shared_ffn != 256) return -4;
    // Same alignment rules as the m = 1 kernel; every per-row offset keeps them (row strides are multiples of 32 B).
    // Q8_0 down scale plane: 32 B at shared_ffn 512 (16-half rows), 16 B at 256 (8-half rows, KD3b).
    const uintptr_t a32 = (uintptr_t)gate_scales | (uintptr_t)up_scales | (uintptr_t)sh_gate_sc
        | (uintptr_t)sh_up_sc | (shared_ffn == 512 ? (uintptr_t)sh_down_sc : (uintptr_t)0);
    if (shared_ffn == 256 && ((uintptr_t)sh_down_sc & 15)) return -4;
    const uintptr_t a16 = (uintptr_t)x | (uintptr_t)router_w_bf16 | (uintptr_t)gate_d | (uintptr_t)gate_dmin
        | (uintptr_t)gate_qh | (uintptr_t)gate_qs | (uintptr_t)up_d | (uintptr_t)up_dmin | (uintptr_t)up_qh
        | (uintptr_t)up_qs | (uintptr_t)down_ql | (uintptr_t)down_qh | (uintptr_t)down_scales
        | (uintptr_t)sh_gate_va | (uintptr_t)sh_up_va | (uintptr_t)sh_down_va | (uintptr_t)shexp_gate_inp
        | (uintptr_t)logits | (uintptr_t)idx | (uintptr_t)wgt | (uintptr_t)act | (uintptr_t)sha
        | (uintptr_t)xr | (uintptr_t)xs;
    const uintptr_t a4 = (uintptr_t)down_d | (uintptr_t)out | (uintptr_t)ssc | (uintptr_t)ctr;
    if ((a32 & 31) || (a16 & 15) || (a4 & 3)) return -4;
    try {
        sycl::queue& q = laiath_mc::mc_queue();
        auto H = [](const uint16_t* p) { return reinterpret_cast<const sycl::half*>(p); };
#define Q4M_Q5K_ROWS_CASE(MM) case MM: launch_all<MM>(q, x, router_w_bf16, H(gate_d), H(gate_dmin), gate_scales, \
            gate_qh, gate_qs, H(up_d), H(up_dmin), up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, H(down_d), \
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp, out, logits, idx, wgt, \
            act, sha, ssc, xr, xs, ctr, expert_base, n_local, shared_ffn); break;
        switch (m) {
            Q4M_Q5K_ROWS_CASE(2)
            Q4M_Q5K_ROWS_CASE(3)
            Q4M_Q5K_ROWS_CASE(4)
            Q4M_Q5K_ROWS_CASE(5)
            default: return -4;
        }
#undef Q4M_Q5K_ROWS_CASE
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q5k decode rows_ep error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q5k decode rows_ep error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] mc qwen4moe moe q5k decode rows_ep unknown foreign exception\n"); return -3;
    }
}
