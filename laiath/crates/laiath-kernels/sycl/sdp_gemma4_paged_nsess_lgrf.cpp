// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Gemma 4 N-session x M-row paged bf16 GQA attention (batched speculative verify and
// batched draft) -- DPAS, doubleGRF (LGRF satellite DLL).
//
// One phase-1 launch plus one merge launch serve every session and every query row of a
// verify round (Mx rows per session, ragged m_valid) or of a draft pass (Mx = 1), for both
// Gemma 4 attention layer kinds:
//   SWA: head_dim 256, 16 q heads, 8 kv heads, sliding window (window > 0)
//   FA : head_dim 512, 16 q heads, 2 kv heads, full causal (window = 0; any window works)
//
// Why a new entry (reuse before new): the N-session decode kernel
// (sdp_decode_multiq_v2_lgrf.cpp, `_nsess`) is seq_q 1 and HD256 (16,2)/(24,4) only with
// no window; the cascade tail N-session kernel (sdp_cascade_shared_lgrf.cpp,
// submit_tail_phase1_nsess_dpas) has the row-in-local-axis DPAS form but no window and no
// HD512. Extending either by a parameter changes kernels the Qwen verify ships, so a new
// entry is cheaper to keep correct; the cascade tail kernel is the design template (gather
// QK, 2D-VNNI PV with uncached L1, V pad-row zeroing).
//
// ND-range (no serial loop over sessions or rows; sessions and rows are launch dims):
//   phase 1: work-groups = N x C x row_groups x n_kv, local = TPW threads.
//     C          = KV chunk slots of the longest session (g4n_slots); a slot that does not
//                  intersect a thread's rows exits.
//     row_groups = ceil(Mx / G4N_ROW_GROUP), G4N_ROW_GROUP = 4 query rows per row group.
//     A work-group holds the rows of one row group for one KV head: ROW_GROUP x q_per_kv
//     axes, split into DPAS m-tiles of MT axes (one thread each, TPW = axes / MT):
//       SWA: q_per_kv 2, MT 8 -> one thread = 4 rows x 2 heads, TPW 1
//       FA : q_per_kv 8, MT 4 -> one thread = 1 row x 4 heads,  TPW 8
//     Loop axis: the 16-token KV tiles of one chunk (inside each tile, the head_dim/16
//     DPAS K-steps for QK and the head_dim/16 output slices for PV).
//   merge: one work-item (work-group of 1) per (session, row, q head);
//     loop axis: the row's chunk partials in ascending chunk order.
//
// Row invariance (C-ROWINV): row (s, j) reads only its own q row, session s's KV and the
// constant chunk size G4N_CHUNK; it never depends on N, Mx, T or other sessions:
//   * a row's m-tile neighbours are fixed by j (row group j/4), DPAS rows are independent;
//   * a 16-token tile that is fully masked for a row is an exact identity on that row's
//     online-softmax state (corr = exp(0) = 1, P explicitly 0), so walking extra tiles for a
//     neighbour row changes nothing;
//   * the merge reads exactly the chunks that intersect the row's own range, in ascending
//     order; the partial slot address depends on C, the value does not.
//   No atomics; every reduction order is fixed -> repeat runs are bit-identical.
//
// Bounds (pad rows and block-table capacity): a thread whose rows are all >= m_valid[s] exits before reading any KV
// or block-table entry, and the merge exits for such rows before reading anything (their
// output rows stay untouched). A valid thread reads block-table entries
// < ceil((kv_len0 + last_valid_row) / page_size) <= nblk[s]; the host guarantees
// kv_len0[s] + m_valid[s] <= nblk[s] * page_size, and the kernel refuses (exits) a range
// that would cross nblk. K/V rows outside the thread's attended range are masked (S) and
// zeroed (V, so 0 * NaN cannot reach the output).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <atomic>
#include <cstdint>
#include <cstdio>

#if defined(_WIN32)
  #define LAIATH_G4N_API __declspec(dllexport)
  extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);
#else
  #define LAIATH_G4N_API __attribute__((visibility("default")))
  extern "C" void* laiath_get_active_queue_ptr(void);
#endif

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xe = sycl::ext::intel::experimental::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using bf16 = sycl::ext::oneapi::bfloat16;

// Query rows per phase-1 row group (the validation checks copy this value). < 8 so the global size grows from
// Mx 1 to Mx 8 (row_groups 1 -> 2).
constexpr int G4N_ROW_GROUP = 4;
// KV positions per chunk (constant for every shape, N, Mx and length; multiple of 16).
constexpr int G4N_CHUNK = 256;

// Submitted global sizes of the last launches (0 = phase 1, 1 = merge), for the
// "items are measured" check of the host query.
std::atomic<int64_t> g_g4n_last_items[2] = {{0}, {0}};

sycl::queue& g4n_queue() {
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[G4-NSESS-SDP] FATAL: main DLL active queue is null\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

// max(0, x) usable in ESIMD context (sycl::max is not).
ESIMD_INLINE int g4n_max0(int x) { return x > 0 ? x : 0; }

// Chunk slots of the longest session. max_end = max over sessions of the exclusive end of
// the last valid row's range (kv_len0[s] + m_valid[s] - 1). Windowed: slot 0 is the chunk
// that holds row 0's window start, and the rows of one session span at most
// window + Mx - 2 positions below their end, i.e. (window + Mx - 2) / CS + 2 chunks.
inline int g4n_slots(int mx, int max_end, int window) {
    const int full = (max_end + G4N_CHUNK - 1) / G4N_CHUNK;
    if (window <= 0) return full;
    const int win = (window + mx - 2) / G4N_CHUNK + 2;
    return win < full ? win : full;
}

template <int HD, int NQ, int NKV>
struct G4nShape {
    static constexpr int QPK = NQ / NKV;
    static constexpr int MT  = (HD <= 256) ? 8 : 4;      // DPAS repeat count = axes per thread
    static constexpr int AXG = G4N_ROW_GROUP * QPK;     // axes per work-group
    static constexpr int TPW = AXG / MT;                 // threads per work-group
    static_assert(NQ % NKV == 0, "n_q must be a multiple of n_kv");
    static_assert(AXG % MT == 0, "m-tile must divide the row-group axes");
    static_assert(MT % QPK == 0 || QPK % MT == 0, "m-tile must hold whole rows or split one row");
    static_assert(HD % 64 == 0, "head_dim must be a multiple of 64");
};

// Negative control (build with -DLAIATH_G4N_NEGATIVE_CONTROL; must fail): a non-divisor
// head split proves every instantiation goes through the G4nShape static_asserts.
#ifdef LAIATH_G4N_NEGATIVE_CONTROL
template struct G4nShape<256, 16, 6>;
#endif

template <int HD, int NQ, int NKV>
sycl::nd_range<3> g4n_p1_range(int n, int mx, int max_end, int window) {
    using S = G4nShape<HD, NQ, NKV>;
    const size_t rg = (size_t)((mx + G4N_ROW_GROUP - 1) / G4N_ROW_GROUP);
    const size_t c  = (size_t)g4n_slots(mx, max_end, window);
    return sycl::nd_range<3>(sycl::range<3>((size_t)n * c, rg, (size_t)NKV * S::TPW),
                             sycl::range<3>(1, 1, (size_t)S::TPW));
}

inline sycl::nd_range<1> g4n_merge_range(int n, int mx, int nq) {
    return sycl::nd_range<1>(sycl::range<1>((size_t)n * mx * nq), sycl::range<1>(1));
}

template <int D>
int64_t g4n_items(const sycl::nd_range<D>& r) {
    int64_t g = 1;
    for (int i = 0; i < D; i++) g *= (int64_t)r.get_global_range()[i];
    return g;
}

// Zero the VNNI-packed V rows (kv tokens) outside [lo, hi) of a [16 kv x 16 hd] bf16 tile.
// u32 lane (kp*16 + n) packs V[2kp, n] (low half) and V[2kp+1, n] (high half).
ESIMD_INLINE void g4n_zero_vnni_rows(simd<bf16, 256>& vb, int lo, int hi) {
    if (lo <= 0 && hi >= 16) return;
#pragma unroll
    for (int kp = 0; kp < 8; kp++) {
        uint32_t keep = 0xFFFFFFFFu;
        const int r0 = 2 * kp, r1 = 2 * kp + 1;
        if (r0 < lo || r0 >= hi) keep &= 0xFFFF0000u;
        if (r1 < lo || r1 >= hi) keep &= 0x0000FFFFu;
        if (keep != 0xFFFFFFFFu) {
            simd<uint32_t, 16> lanes = vb.template bit_cast_view<uint32_t>().template select<16, 1>(kp * 16);
            vb.template bit_cast_view<uint32_t>().template select<16, 1>(kp * 16) = lanes & simd<uint32_t, 16>(keep);
        }
    }
}

// Phase 1: per (session, chunk slot, row group, kv head, m-tile) un-normalised online-softmax
// partials. Partial slot of (s, j, qh, slot) = ((s*Mx + j)*NQ + qh)*C + slot.
template <int HD, int NQ, int NKV>
void g4n_submit_p1(sycl::queue& queue, const sycl::nd_range<3>& ndr, int C,
                   const float* q, float* part_out, float* part_max, float* part_lse,
                   const uint64_t* kpa, const uint64_t* vpa, const uint64_t* bta,
                   const uint64_t* kvl, const uint64_t* mva, const uint64_t* nba,
                   int mx, int page_size, int window, float scale) {
    using S = G4nShape<HD, NQ, NKV>;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(ndr, [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd::xmx;
            constexpr int QPK = S::QPK, MT = S::MT, KS = HD / 16, RG = G4N_ROW_GROUP, CS = G4N_CHUNK;
            constexpr int ROW_STRIDE = NKV * HD;   // bf16 elements per pool row (token)
            constexpr int QT_BYTES = MT * 16 * 2;  // one bf16 DPAS A tile (MT axes x 16 dims)
            // Q of each thread lives in its own SLM region (KS A tiles); written and read by the
            // same thread only, so no barrier. Keeps the 256-GRF budget for O.
            esimd::slm_init<S::TPW * KS * QT_BYTES>();
            const int g0   = (int)ndi.get_group(0);
            const int s    = g0 / C;
            const int slot = g0 - s * C;
            const int rg   = (int)ndi.get_group(1);
            const int kvh  = (int)ndi.get_group(2);
            const int axis_base = (int)ndi.get_local_id(2) * MT;

            // Pad rows: exit before any KV or block-table read.
            const int m_valid = (int)mva[s];
            const int j_first = rg * RG + axis_base / QPK;
            if (j_first >= m_valid) return;
            int j_last = rg * RG + (axis_base + MT - 1) / QPK;
            if (j_last > m_valid - 1) j_last = m_valid - 1;

            const int kv0  = (int)kvl[s];
            const int lo_u = (window > 0) ? g4n_max0(kv0 + j_first - window) : 0;
            const int hi_u = kv0 + j_last;
            const int c_lo = (window > 0) ? g4n_max0(kv0 - window) / CS : 0;
            const int cs0  = (c_lo + slot) * CS;
            int t_begin = lo_u & ~15;
            if (t_begin < cs0) t_begin = cs0;
            int t_end = hi_u;
            if (t_end > cs0 + CS) t_end = cs0 + CS;
            if (t_begin >= t_end) return;            // chunk outside every row of this thread
            const int last_page = (t_end - 1) / page_size;
            if (last_page >= (int)nba[s]) return;    // capacity contract broken: read nothing

            const uint16_t* kpool = reinterpret_cast<const uint16_t*>(kpa[s]);
            const uint16_t* vpool = reinterpret_cast<const uint16_t*>(vpa[s]);
            const int32_t*  bt    = reinterpret_cast<const int32_t*>(bta[s]);

            // Per-axis attended range [lo, hi); axes of rows past j_last are fully masked.
            simd<int, MT> lo_m, hi_m;
            const float* qrow[MT];
#pragma unroll
            for (int m = 0; m < MT; m++) {
                const int a  = axis_base + m;
                const int j  = rg * RG + a / QPK;
                const int qh = kvh * QPK + a % QPK;
                if (j <= j_last) {
                    lo_m[m] = (window > 0) ? g4n_max0(kv0 + j - window) : 0;
                    hi_m[m] = kv0 + j;
                } else {
                    lo_m[m] = 0x3FFFFFFF;
                    hi_m[m] = -1;
                }
                // Q of a pad axis reads the last valid row (its output is never written).
                const int jq = (j <= j_last) ? j : j_last;
                qrow[m] = q + (((size_t)s * mx + jq) * NQ + qh) * HD;
            }
            const uint32_t q_slm = (uint32_t)ndi.get_local_id(2) * (uint32_t)(KS * QT_BYTES);
#pragma unroll
            for (int kt = 0; kt < KS; kt++) {
                simd<bf16, MT * 16> a;
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    simd<float, 16> raw = block_load<float, 16>(qrow[m] + kt * 16);
                    a.template select<16, 1>(m * 16) = raw;
                }
                esimd::slm_block_store<uint16_t, MT * 16>(q_slm + kt * QT_BYTES, a.template bit_cast_view<uint16_t>());
            }
            // Commit the SLM stores before this thread reads them back (no other thread reads
            // this region; the fence only orders this thread's own store -> load).
            esimd::fence<esimd::fence_mask::local_barrier>();

            simd<float, MT> rmax = -3.4e+38f, rsum = 0.0f;
            // O is tile-major: O[ot][m][16] = output columns ot*16..ot*16+15 of axis m, so one
            // PV DPAS accumulates straight into its slice.
            simd<float, MT * HD> O = 0.0f;

            int p   = t_begin / page_size;
            int tip = (t_begin - p * page_size) >> 4;
            const int tpp = page_size >> 4;
            int32_t cur_blk = bt[p];
            int32_t next_blk = bt[(p + 1 <= last_page) ? p + 1 : last_page];
            const int n_tiles = (t_end - t_begin + 15) >> 4;
            const simd<int, 16> lane(0, 1);
            const uint32_t full_w = (uint32_t)(ROW_STRIDE * (int)sizeof(uint16_t)) - 1u;

            for (int ti = 0; ti < n_tiles; ti++) {
                const int tile_abs = t_begin + (ti << 4);
                const size_t base_row = (size_t)cur_blk * (size_t)page_size + (size_t)tip * 16;
                const uint32_t* ku = reinterpret_cast<const uint32_t*>(kpool + (base_row * NKV + kvh) * HD);

                // ---- QK: S[MT, 16] = Q[MT, HD] . K[16, HD]^T (gather, VNNI by transposed u32) ----
                simd<float, MT * 16> S = 0.0f;
                {
                    simd<uint32_t, 16> boff = simd<uint32_t, 16>(lane) * (uint32_t)(ROW_STRIDE * 2);
#pragma unroll 4
                    for (int kt = 0; kt < KS; kt++) {
                        simd<bf16, 256> b;
                        b.template bit_cast_view<uint32_t>() =
                            xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32,
                                           xe::cache_hint::cached, xe::cache_hint::cached, 16, uint32_t>(ku, boff);
                        simd<bf16, MT * 16> a;
                        a.template bit_cast_view<uint16_t>() = esimd::slm_block_load<uint16_t, MT * 16>(q_slm + kt * QT_BYTES);
                        S = dpas<8, MT, float, float, bf16, bf16>(S, b, a);
                        boff += 32u;
                    }
                }

                // ---- per-row mask + online softmax over these 16 tokens (in place in S) ----
                const simd<int, 16> kidx = lane + tile_abs;
                simd<float, MT> tmax;
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    simd<float, 16> sr = S.template select<16, 1>(m * 16) * scale;
                    sr.merge(simd<float, 16>(-3.4e+38f), kidx < (int)lo_m[m]);
                    sr.merge(simd<float, 16>(-3.4e+38f), kidx >= (int)hi_m[m]);
                    S.template select<16, 1>(m * 16) = sr;
                    tmax[m] = esimd::hmax<float, float, 16>(sr);
                }
                const simd<float, MT> new_max = esimd::max<float, MT>(rmax, tmax);
                const simd<float, MT> corr = esimd::exp(rmax - new_max);
                simd<float, MT> psum;
                simd<bf16, MT * 16> Pb;
                simd<float, MT * 16> cb;   // corr replicated per axis row of an O slice
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    simd<float, 16> pr = esimd::exp(S.template select<16, 1>(m * 16) - new_max[m]);
                    // explicit zero: a fully masked tile is an exact identity on the row state
                    pr.merge(simd<float, 16>(0.0f), kidx < (int)lo_m[m]);
                    pr.merge(simd<float, 16>(0.0f), kidx >= (int)hi_m[m]);
                    psum[m] = esimd::reduce<float>(pr, std::plus<>());
                    Pb.template select<16, 1>(m * 16) = pr;
                    cb.template select<16, 1>(m * 16) = corr[m];
                }
                rsum = rsum * corr + psum;
                rmax = new_max;

                // ---- PV: O[MT, HD] = O * corr + P[MT, 16] . V[16, HD] (2D-VNNI, uncached L1) ----
                const int v_lo = lo_u - tile_abs;
                const int v_hi = hi_u - tile_abs;
                const uint16_t* v_blk = vpool + (size_t)cur_blk * (size_t)page_size * ROW_STRIDE;
                xe::config_2d_mem_access<uint16_t, 16, 16, 1> vpay(
                    const_cast<uint16_t*>(v_blk), full_w, (uint32_t)page_size - 1u, full_w, 0, tip * 16);
#pragma unroll 4
                for (int ot = 0; ot < HD / 16; ot++) {
                    vpay.set_x(kvh * HD + ot * 16);
                    auto vu16 = xe::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
                                                xe::cache_hint::uncached, xe::cache_hint::cached>(vpay);
                    simd<bf16, 256> vb;
                    vb.template bit_cast_view<uint16_t>() = vu16;
                    g4n_zero_vnni_rows(vb, v_lo, v_hi);
                    simd<float, MT * 16> o = O.template select<MT * 16, 1>(ot * MT * 16) * cb;
                    O.template select<MT * 16, 1>(ot * MT * 16) = dpas<8, MT, float, float, bf16, bf16>(o, vb, Pb);
                }

                tip++;
                if (tip >= tpp) {
                    tip = 0;
                    p++;
                    cur_blk = next_blk;
                    next_blk = bt[(p + 1 <= last_page) ? p + 1 : last_page];
                }
            }

            // ---- partials of the valid rows of this thread ----
#pragma unroll
            for (int m = 0; m < MT; m++) {
                const int a = axis_base + m;
                const int j = rg * RG + a / QPK;
                if (j > j_last) continue;
                const int qh = kvh * QPK + a % QPK;
                const size_t pi = (((size_t)s * mx + j) * NQ + qh) * (size_t)C + (size_t)slot;
                part_max[pi] = rmax[m];
                part_lse[pi] = rsum[m];
                float* po = part_out + pi * HD;
#pragma unroll
                for (int ot = 0; ot < HD / 16; ot++)
                    block_store<float, 16>(po + ot * 16, O.template select<16, 1>((ot * MT + m) * 16));
            }
        });
    });
}

// Merge: one work-item per (session, row, q head); the row's chunks in ascending order.
template <int HD>
void g4n_submit_merge(sycl::queue& queue, const sycl::nd_range<1>& ndr, int C,
                      const float* part_out, const float* part_max, const float* part_lse, float* out,
                      const uint64_t* kvl, const uint64_t* mva, int mx, int window, int nq) {
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(ndr, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            constexpr int CS = G4N_CHUNK;
            const int gid = (int)it.get_global_id(0);
            const int per_s = mx * nq;
            const int s  = gid / per_s;
            const int r  = gid - s * per_s;
            const int j  = r / nq;
            const int qh = r - j * nq;
            if (j >= (int)mva[s]) return;            // pad row: read nothing, write nothing
            const int kv0  = (int)kvl[s];
            const int lo   = (window > 0) ? g4n_max0(kv0 + j - window) : 0;
            const int hi   = kv0 + j;
            const int c_lo = (window > 0) ? g4n_max0(kv0 - window) / CS : 0;
            const size_t row = ((size_t)s * mx + j) * nq + qh;
            simd<float, HD> acc = 0.0f;
            if (hi > lo) {
                const int sl0 = lo / CS - c_lo;
                const int sl1 = (hi - 1) / CS - c_lo;
                const size_t pb = row * (size_t)C;
                float gmax = -3.4e+38f;
                for (int sl = sl0; sl <= sl1; sl++) {
                    const float m = part_max[pb + sl];
                    if (m > gmax) gmax = m;
                }
                float sum = 0.0f;
                for (int sl = sl0; sl <= sl1; sl++) {
                    const float w = sycl::exp(part_max[pb + sl] - gmax);
                    sum += part_lse[pb + sl] * w;
                    const float* po = part_out + (pb + sl) * HD;
                    simd<float, HD> pv;
#pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        pv.template select<64, 1>(c * 64) = block_load<float, 64>(po + c * 64);
                    acc = acc + pv * w;
                }
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                acc = acc * inv;
            }
            float* dp = out + row * HD;
#pragma unroll
            for (int c = 0; c < HD / 64; c++)
                block_store<float, 64>(dp + c * 64, acc.template select<64, 1>(c * 64));
        });
    });
}

// 0 = SWA (256, 16, 8), 1 = FA (512, 16, 2), -1 = not served.
inline int g4n_shape_id(int nq, int nkv, int hd) {
    if (nq == 16 && nkv == 8 && hd == 256) return 0;
    if (nq == 16 && nkv == 2 && hd == 512) return 1;
    return -1;
}

inline bool g4n_scalars_ok(int n, int mx, int max_end, int window) {
    return n >= 1 && mx >= 1 && max_end >= 1 && window >= 0;
}

int64_t g4n_p1_items_impl(int n, int mx, int max_end, int page_size, int window, int nq, int nkv, int hd) {
    if (!g4n_scalars_ok(n, mx, max_end, window) || page_size <= 0 || page_size % 16 != 0) return -1;
    switch (g4n_shape_id(nq, nkv, hd)) {
        case 0: return g4n_items(g4n_p1_range<256, 16, 8>(n, mx, max_end, window));
        case 1: return g4n_items(g4n_p1_range<512, 16, 2>(n, mx, max_end, window));
        default: return -1;
    }
}

} // namespace

extern "C" {

// Partial slots the caller allocates: part_out needs slots * head_dim floats, part_max and
// part_lse slots floats each. -1 on invalid arguments.
LAIATH_G4N_API int64_t laiath_esimd_gemma4_sdp_paged_nsess_part_slots(
    int n_sessions, int mx, int max_end, int window, int n_q_heads) {
    if (!g4n_scalars_ok(n_sessions, mx, max_end, window) || n_q_heads < 1) return -1;
    return (int64_t)n_sessions * mx * n_q_heads * g4n_slots(mx, max_end, window);
}

// Query rows per phase-1 row group (the validation checks read it through this accessor).
LAIATH_G4N_API int laiath_esimd_gemma4_sdp_paged_nsess_row_group(void) { return G4N_ROW_GROUP; }

// Global size actually submitted by the last launch: which 0 = phase 1, 1 = merge.
LAIATH_G4N_API int64_t laiath_esimd_gemma4_sdp_paged_nsess_last_items(int which) {
    if (which < 0 || which > 1) return -1;
    return g_g4n_last_items[which].load(std::memory_order_relaxed);
}

// Phase 1. q: [N*Mx, n_q*hd] f32, session-major rows with stride Mx. The six u64 arrays of
// N are device memory (C-SESS): k/v pool base of this attention layer (pre-offset), block
// table (int32 entries), kv_len0 (row-0 attend length), m_valid, nblk (block-table
// capacity in pages). Row j < m_valid[s] attends [max(0, kv_len0+j-window), kv_len0+j).
// max_end >= kv_len0[s] + m_valid[s] - 1 for every s. page_size multiple of 16.
// Returns 0 ok, 1 not served (shape or argument), <0 SYCL error.
LAIATH_G4N_API int laiath_esimd_gemma4_sdp_paged_nsess_mrows(
    const float* q, float* part_out, float* part_max, float* part_lse,
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr, const uint64_t* nblk_arr,
    int n_sessions, int mx, int max_end, int page_size, int window,
    int n_q_heads, int n_kv_heads, int head_dim, float scale) {
    const int shape = g4n_shape_id(n_q_heads, n_kv_heads, head_dim);
    if (shape < 0) return 1;
    if (!g4n_scalars_ok(n_sessions, mx, max_end, window)) return 1;
    if (page_size <= 0 || page_size % 16 != 0) return 1;
    if (!q || !part_out || !part_max || !part_lse || !k_pool_arr || !v_pool_arr || !bt_arr ||
        !kv_len0_arr || !m_valid_arr || !nblk_arr) return 1;
    const int C = g4n_slots(mx, max_end, window);
    try {
        auto& queue = g4n_queue();
        if (shape == 0) {
            auto r = g4n_p1_range<256, 16, 8>(n_sessions, mx, max_end, window);
            g_g4n_last_items[0].store(g4n_items(r), std::memory_order_relaxed);
            g4n_submit_p1<256, 16, 8>(queue, r, C, q, part_out, part_max, part_lse, k_pool_arr, v_pool_arr,
                                      bt_arr, kv_len0_arr, m_valid_arr, nblk_arr, mx, page_size, window, scale);
        } else {
            auto r = g4n_p1_range<512, 16, 2>(n_sessions, mx, max_end, window);
            g_g4n_last_items[0].store(g4n_items(r), std::memory_order_relaxed);
            g4n_submit_p1<512, 16, 2>(queue, r, C, q, part_out, part_max, part_lse, k_pool_arr, v_pool_arr,
                                      bt_arr, kv_len0_arr, m_valid_arr, nblk_arr, mx, page_size, window, scale);
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[G4-NSESS-SDP] phase1 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[G4-NSESS-SDP] phase1 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[G4-NSESS-SDP] phase1 unknown exception\n");
        return -3;
    }
}

// Total global work-items the phase-1 launch submits for these arguments (same helper as
// the launch; pointers are not read). -1 when the launch would return 1 on the scalars.
LAIATH_G4N_API int64_t laiath_esimd_gemma4_sdp_paged_nsess_mrows_items(
    const float* q, float* part_out, float* part_max, float* part_lse,
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr, const uint64_t* nblk_arr,
    int n_sessions, int mx, int max_end, int page_size, int window,
    int n_q_heads, int n_kv_heads, int head_dim, float scale) {
    (void)q; (void)part_out; (void)part_max; (void)part_lse; (void)k_pool_arr; (void)v_pool_arr;
    (void)bt_arr; (void)kv_len0_arr; (void)m_valid_arr; (void)nblk_arr; (void)scale;
    return g4n_p1_items_impl(n_sessions, mx, max_end, page_size, window, n_q_heads, n_kv_heads, head_dim);
}

// Merge. Partials as written by phase 1 for the same (N, Mx, max_end, window); out:
// [N*Mx, n_q*hd] f32; rows j >= m_valid[s] are left untouched.
// Returns 0 ok, 1 not served, <0 SYCL error.
LAIATH_G4N_API int laiath_esimd_gemma4_sdp_paged_nsess_merge(
    const float* part_out, const float* part_max, const float* part_lse, float* out,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr,
    int n_sessions, int mx, int max_end, int window, int n_q_heads, int head_dim) {
    if (n_q_heads != 16 || (head_dim != 256 && head_dim != 512)) return 1;
    if (!g4n_scalars_ok(n_sessions, mx, max_end, window)) return 1;
    if (!part_out || !part_max || !part_lse || !out || !kv_len0_arr || !m_valid_arr) return 1;
    const int C = g4n_slots(mx, max_end, window);
    try {
        auto& queue = g4n_queue();
        auto r = g4n_merge_range(n_sessions, mx, n_q_heads);
        g_g4n_last_items[1].store(g4n_items(r), std::memory_order_relaxed);
        if (head_dim == 256)
            g4n_submit_merge<256>(queue, r, C, part_out, part_max, part_lse, out, kv_len0_arr, m_valid_arr,
                                  mx, window, n_q_heads);
        else
            g4n_submit_merge<512>(queue, r, C, part_out, part_max, part_lse, out, kv_len0_arr, m_valid_arr,
                                  mx, window, n_q_heads);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[G4-NSESS-SDP] merge error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[G4-NSESS-SDP] merge error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[G4-NSESS-SDP] merge unknown exception\n");
        return -3;
    }
}

// Total global work-items the merge launch submits (same helper as the launch).
LAIATH_G4N_API int64_t laiath_esimd_gemma4_sdp_paged_nsess_merge_items(
    const float* part_out, const float* part_max, const float* part_lse, float* out,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr,
    int n_sessions, int mx, int max_end, int window, int n_q_heads, int head_dim) {
    (void)part_out; (void)part_max; (void)part_lse; (void)out; (void)kv_len0_arr; (void)m_valid_arr;
    if (n_q_heads != 16 || (head_dim != 256 && head_dim != 512)) return -1;
    if (!g4n_scalars_ok(n_sessions, mx, max_end, window)) return -1;
    return g4n_items(g4n_merge_range(n_sessions, mx, n_q_heads));
}

} // extern "C"
