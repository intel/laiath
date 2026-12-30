// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe PREFILL routed MoE of a Q4_K layer (layers 8-31: gate/up Q4_K SOA, down Q5_K SOA) for m <= 4096 rows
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
// qwen4moe::moe_kq_prefill_scratch_bytes; 166.4 MB at m = 2048, 332.9 MB at m = 4096); no zeroing needed.
// Only hidden 2048, ffn 512, n_experts 256, k 8, 1 <= m <= 4096; any other shape, a null or misaligned pointer
// (64 B for the 2D block surfaces: x, router_w_bf16, scratch, gate/up qs, down qh / qs; 16 B: out, gate/up d / dmin;
// the rest 4 B), or too small a scratch returns -4 without launching. -1/-2/-3 SYCL / std / foreign exception.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include "ffi.h"
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

extern sycl::queue& get_queue();

namespace q4m_kpf {

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using xesimd::lsc_data_size;
using CH = xesimd::cache_hint;

constexpr int HIDDEN = 2048, FFN = 512, NEXP = 256, TOPK = 8, MMAX = 4096;
constexpr int TN = 32;        // (token, slot) pairs per tile
constexpr int CT = 64;        // tokens per routing chunk
constexpr int NSB = HIDDEN / 32;                          // 64 sub-blocks of 32 per x row
constexpr int QB = HIDDEN / 256;                          // 8 Q4_K blocks per gate/up row
constexpr int Q4_ROW_QS = QB * 128;                       // 1024 qs bytes per gate/up row

static_assert(HIDDEN % 256 == 0 && FFN % 32 == 0 && FFN % 16 == 0, "shape");
static_assert(TN == 32, "gate/up and down threads hold 2 x 16-pair token tiles");

inline size_t up256(size_t v) { return (v + 255) & ~(size_t)255; }

struct Layout {
    size_t logits, idx, wgt, cnt, meta, tiles, list, xb, xs, act, asum, down, xinv, pos, total;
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
    L.xinv = o;   o += up256(mm * 4);                 // v1: per-token 2^-e of the f16 x scale
    L.pos = o;    o += up256(pairs * 4);              // v1: sorted position of pair id t * 8 + j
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
template <bool XS = true>   // false (rt v2, v1 path): skip the xb / xs stores, v1's x prep rewrites xb, uses xs3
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
                if (XS && eq == 0) {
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
    int* lr = nullptr;                   // rt v2: rank of each pair among the earlier pairs of its expert in the chunk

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
        if (lr) {
            // one branch-free pass: n = count of expert lid, r0 / r1 = rank of entry lid / lid + NEXP among the
            // earlier entries of the same expert (CT * TOPK = 2 * NEXP entries per chunk)
            const int e0 = s[lid], e1 = s[lid + NEXP];
            int r0 = 0, r1 = 0;
            const sycl::int4* s4 = reinterpret_cast<const sycl::int4*>(s);
#pragma unroll 4
            for (int i4 = 0; i4 < CT * TOPK / 4; ++i4) {
                const sycl::int4 v = s4[i4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int sv = v[u], i = i4 * 4 + u;
                    n += (sv == lid) ? 1 : 0;
                    r0 += (sv == e0 && i < lid) ? 1 : 0;
                    r1 += (sv == e1 && i < lid + NEXP) ? 1 : 0;
                }
            }
            // lr = the pos region, m * TOPK entries (the LAST scratch region of the Q4_K / Q5_K layouts, sized exactly for m):
            // write only the entries of live tokens. The last chunk's slots of tokens >= m (s = -1, never read by
            // the placement) would land past the scratch end (up to 63 tokens x 8 slots) -> GPU page fault when the
            // allocation ends on a page boundary (m = 3919: 318636032 B = 4862 x 64 KiB).
            if (c * CT + lid / TOPK < m) lr[(size_t)c * CT * TOPK + lid] = r0;
            if (c * CT + (lid + NEXP) / TOPK < m) lr[(size_t)c * CT * TOPK + lid + NEXP] = r1;
        } else {
            for (int i = 0; i < CT * TOPK; ++i) n += (s[i] == lid) ? 1 : 0;
        }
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
    int* pos;                            // v1: inverse of list (nullptr: not written)
    int fast = 0;                        // rt v2: pos holds Topk's ranks; one pass per pair instead of a serial scan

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
        if (fast) {                                         // kernel uniform; same list / pos as the scan below
            s[e] = base + pre;
            sycl::group_barrier(g);
            for (int i = e; i < CT * TOPK; i += NEXP) {
                const int t = c * CT + i / TOPK;
                if (t < m) {
                    const int gi = c * CT * TOPK + i;
                    const int p = s[idx[gi]] + pos[gi];
                    pos[gi] = p;
                    list[p] = gi;
                }
            }
        } else {
            for (int i = e; i < CT * TOPK; i += NEXP) {
                const int t = c * CT + i / TOPK;
                s[i] = (t < m) ? idx[(size_t)c * CT * TOPK + i] : -1;
            }
            sycl::group_barrier(g);
            int p = base + pre;
            for (int i = 0; i < CT * TOPK; ++i) {
                if (s[i] == e) {
                    if (pos) pos[c * CT * TOPK + i] = p;
                    list[p++] = c * CT * TOPK + i;
                }
            }
        }
        if (c == 0) {                                       // work-group uniform
            const int ntl = (tot + TN - 1) / TN;
            const int tb = sycl::exclusive_scan_over_group(g, ntl, sycl::plus<int>());
            const int tsum = sycl::reduce_over_group(g, ntl, sycl::plus<int>());
            for (int k = 0; k < ntl; ++k) {
                int* tp = tiles + (size_t)(tb + k) * 4;
                tp[0] = e;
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

// ============================ v1 (12-08 MoE prefill round, env LAIATH_MOE_PF_V1, default on) ============================
// Why: the round-P2 gate/up and down threads are ALU-bound (a per-32 f32 epilogue of 2 FMAs per row and token) and
// L1-bound (each thread gathers its 32 x rows to feed only 8 weight rows). v1 changes:
//  * gate/up: thread = one tile x 16 ffn rows of gate AND up (2 x 2 row groups of 8), 256 GRF. The sub-block scale is
//    folded into the f16 weight operand, exact: the nibble q masked in place is the f16 denormal q * 2^-24 (low
//    nibble) or q * 2^-20 (high nibble), times the f16 sc * 2^10 (sc * 2^6) gives sc * q * 2^-14 exactly (sc * q <=
//    945 < 2^11). x enters as f16(RNE) of x * 2^e_t with one power of two per token (max |x * 2^e_t| < 2^15: no f16
//    overflow; small values stay far above the f16 subnormal range relative to the row maximum), so the MMA operand
//    of x has 11 significant bits instead of the 8 of bf16. d * 2^14 is applied once per 256-element block (f32 FMA of
//    a per-block f32 accumulator), the min term - dmin * m_j * xs_j per sub-block in f32 with xs_j the f32 sum of the
//    32 scaled f32 x. At the end acc * 2^-e_t (exact). f32 accumulate, fixed orders, no atomics.
//  * down: thread = one tile x 32 output rows, 256 GRF, MMA orientation swapped: A = act rows of the tile (contiguous
//    in sorted order, one 2D block load per sub-block, rows past the tile read as 0), B = the Q5_K weight rows (one
//    transposed 2D load per 16 rows) as the exact bf16 128 + q; per sub-block f32 d * sc and min term as round P2. The
//    f32 result rows go to down[sorted position] by 2D block stores clipped at the tile end; combine reads them
//    through the inverse map pos[pair] (written by the placement kernel). Same arithmetic per output as round P2.
inline bool v1_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("LAIATH_MOE_PF_V1");
        return !(v && (v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F'));
    }();
    return on;
}

}  // namespace q4m_kpf

// v1 kernels (256 GRF) live in the LGRF DLL (esimd_qwen4moe_moe_pf_v1_lgrf.cpp): its spir64 image is linked from
// the TU objects directly, so the B70 JIT honours their grf_size<256> property (the main DLL's -fsycl-link image
// does not). Resolved once with dlsym; absent -> the old kernels.
typedef int (*PfV1Fn)(int fmt, const float* x, const void* const* gp, const void* const* up, const void* const* dp,
                      float* out, uint16_t* xb, uint32_t* xs3, float* xinv, const int* tiles, const int* list,
                      const int* meta, uint16_t* act, float* asum, float* down, const int* pos, const float* wgt, int m,
                      int maxt);
extern "C" int laiath_h_moe_defer_record(const float* down, const int* pos, const float* wgt, int m);  // esimd_hc_mix.cpp (q4m-dec-H4)
inline PfV1Fn pf_v1_fn() {
#if defined(_WIN32)
    return nullptr;
#else
    static PfV1Fn f = (PfV1Fn)dlsym(RTLD_DEFAULT, "laiath_qwen4moe_moe_pf_v1_lgrf");
    return f;
#endif
}

extern "C" LAIATH_API
int laiath_qwen4moe_moe_kq_prefill(
    const float* x, const uint16_t* router_w_bf16,
    const uint16_t* gate_d, const uint16_t* gate_dmin, const uint8_t* gate_scales, const uint8_t* gate_qs,
    const uint16_t* up_d, const uint16_t* up_dmin, const uint8_t* up_scales, const uint8_t* up_qs,
    const uint16_t* down_d, const uint16_t* down_dmin, const uint8_t* down_scales,
    const uint8_t* down_qh, const uint8_t* down_qs,
    float* out, void* scratch, long long scratch_bytes,
    int m, int hidden, int ffn, int n_experts, int k)
{
    using namespace q4m_kpf;
    if (!x || !router_w_bf16 || !gate_d || !gate_dmin || !gate_scales || !gate_qs || !up_d || !up_dmin
        || !up_scales || !up_qs || !down_d || !down_dmin || !down_scales || !down_qh || !down_qs
        || !out || !scratch) return -4;
    if (hidden != HIDDEN || ffn != FFN || n_experts != NEXP || k != TOPK || m < 1 || m > MMAX) return -4;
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
    float* xinv = (float*)(sb + L.xinv);
    int* posm = (int*)(sb + L.pos);
    const bool v1 = v1_enabled() && pf_v1_fn() != nullptr;
    // LAIATH_MOE_RT_V2=0: the previous router / top-k / placement (rt v2 = 12-09 "moedn" round, identical routing)
    static const bool rt2_env = [] { const char* v = std::getenv("LAIATH_MOE_RT_V2"); return !(v && v[0] == '0'); }();
    const bool rt2 = v1 && rt2_env;
    try {
        sycl::queue& q = get_queue();
        if (rt2) launch_router<false>(q, x, router_w_bf16, logits, xb, xs, m);
        else launch_router<true>(q, x, router_w_bf16, logits, xb, xs, m);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> s(sycl::range<1>(CT * TOPK), h);
            h.parallel_for(sycl::nd_range<1>((size_t)L.nch * NEXP, NEXP), TopkKernel{logits, idx, wgt, cnt, m, s, rt2 ? posm : nullptr});
        });
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int, 1> s(sycl::range<1>(CT * TOPK), h);
            h.parallel_for(sycl::nd_range<1>((size_t)L.nch * NEXP, NEXP),
                           PlaceKernel{idx, cnt, list, tiles, meta, m, L.nch, s, v1 ? posm : nullptr, rt2 ? 1 : 0});
        });
        if (v1) {
            const void* gp[5] = {gate_d, gate_dmin, gate_scales, nullptr, gate_qs};
            const void* upp[5] = {up_d, up_dmin, up_scales, nullptr, up_qs};
            const void* dp[5] = {down_d, down_dmin, down_scales, down_qh, down_qs};
            const int rc = pf_v1_fn()(0, x, gp, upp, dp, laiath_h_moe_defer_record(down, posm, wgt, m) ? nullptr : out, xb, (uint32_t*)logits, xinv, tiles, list, meta, act, asum,
                                      down, posm, wgt, m, L.maxt);   // logits are consumed by L2 already
            if (rc) return rc;
        } else {
            launch_gate_up(q, Q4Planes{gate_d, gate_dmin, gate_scales, gate_qs}, Q4Planes{up_d, up_dmin, up_scales, up_qs},
                           xb, xs, tiles, list, meta, act, asum, L.maxt);
            launch_down(q, down_d, down_dmin, down_scales, down_qh, down_qs, act, asum, tiles, list, meta, down, L.maxt);
            launch_combine(q, down, wgt, out, m);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe kq prefill error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe kq prefill error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] qwen4moe moe kq prefill unknown foreign exception\n"); return -3;
    }
}
