// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// N-SESSION-BATCHED NON-CAUSAL GQA attention — DPAS, doubleGRF (LGRF).
//
// The batched-draft half of the DFlash2 MxN speculative-decoding effort. The
// DFlash2 draft (`drafts/dflash.rs::dflash_forward`) today calls the oneDNN-
// based `laiath_gqa_attention_noncausal` (sycl/attention_noncausal.cpp) ONCE
// PER SESSION, and that entry point is itself a 3-launch pipeline
// (QK^T oneDNN batched matmul -> fused scale+softmax+bf16 -> P.V oneDNN
// batched matmul) plus a persistent f32 scores scratch of
// n_q_heads*seq_q*kv_len floats. At N concurrent draft sessions that is 3N
// launches per layer per round, N*5 layers deep, on a path whose per-launch
// work is tiny (seq_q=8, kv_len<=2055): pure launch/dispatch latency.
//
// This kernel replaces all of it with ONE launch for all N sessions: a single
// fused online-softmax flash pass (QK^T + softmax + P.V + normalize) on the
// XMX DPAS matrix engine (bf16 in, fp32 accumulate) over 16-KV-token tiles,
// with NO intermediate scores buffer at all.
//
// MODELLED ON `submit_tail_phase1_nsess_dpas` (sdp_cascade_shared_lgrf.cpp:
// 939) — same device-pointer-array batching (per-session K/V base +
// per-session valid length in device arrays, runtime `n_sessions`, grid
// dim0 = session), same QK/PV VNNI B-operand construction, same online-
// softmax recurrence. TWO deliberate differences:
//
//   1. NON-CAUSAL: there is no diagonal cutoff, so the per-tile mask is the
//      BOUNDARY mask only (`n >= tile_valid` -> -FLT_MAX). The sibling's
//      causal block (`ki > history + qi`) is simply absent — DFlash2's draft
//      attention is `is_causal=false` with a symmetric +/-2048 band that the
//      HOST collapses into the union slice `[win_start, kv_len)` before the
//      call (ADR-009 4.3), so inside the window every query row attends every
//      key row. Correspondingly `attend_len`/`kv_start`/`chunk_base` collapse
//      to a single per-session `kv_len_win`.
//
//   2. NOT PAGED, and NO part_*/phase2 SPLIT. The draft K/V are the
//      contiguous GQA-EXPANDED `round.k_exp`/`round.v_exp` buffers
//      ([n_q_heads, kv_len_win, head_dim] bf16, dflash.rs:169), not a paged
//      pool, so the KV token stride is just `head_dim` and there is no
//      block_table indirection. And because `kv_len_win` is window-bounded
//      (<= sliding_window + width = 2055) one thread walks the whole KV
//      range, so the kernel emits the FINAL normalized output directly
//      instead of chunked online-softmax partials + an LSE merge. That is
//      arithmetically the chunk_num==1 case of phase1+phase2.
//
// DECOMPOSITION: one thread = one (session, q_head). MTILE = QLEN (the draft
// width, <= 8 = one DPAS RepeatCount), so a thread owns ALL QLEN query rows of
// one q-head and its DPAS B-operand is that head's K/V surface — no
// cross-q-head pooling, hence NO dependence on how `laiath_repeat_kv_bf16`
// orders the GQA replication (the kernel indexes K/V by the Q head index
// itself). grid = (n_sessions, 1, n_q_heads).
//   Live state: O = MTILE*HD f32 = 8*128*4 = 4 KB, qt[KS] = KS*MTILE*16 bf16
//   = 8*8*16*2 = 2 KB -> ~6 KB, comfortably inside the doubleGRF ~16 KB
//   budget (no spill).
//
// GQA: K/V are PRE-EXPANDED to n_q_heads rows by the caller (the same contract
// `laiath_gqa_attention_noncausal` documents), so the kernel is head-symmetric
// (MHA-shaped) internally; `n_kv_heads` is validated only.
//
// K/V LOAD PATH: the u32-gather QK B-operand and the paired-block_load PV
// B-operand, i.e. the two constructions the sibling file's bisect proved
// numerically clean (its `CASCADE_2D_TAIL_QK 0` / `#else` PV branch). The 2D
// lsc_load_2d variants are deliberately NOT used here: the transposed-VNNI QK
// 2D load is the confirmed accuracy corruptor recorded at
// sdp_cascade_shared_lgrf.cpp:123-139, and this kernel's KV range is short
// (<= ~2 K tokens x 5 draft layers), so it is launch-bound, not
// KV-bandwidth-bound — there is no win to trade correctness risk for.
//
// OUT-OF-RANGE ROWS: the last tile of a range whose `kv_len_win % 16 != 0`
// covers up to 15 tokens past the end. Unlike the paged sibling (whose pool is
// page-padded so those rows are always in-allocation), `k_exp`/`v_exp` are
// PACKED at exactly `kv_len_win` rows per head, so reading row `kv_len_win` of
// the LAST head would run past the allocation. Both B-operand builders
// therefore CLAMP the tile-local row index to `tile_valid - 1` (re-reading the
// last valid token) instead of reading out of bounds; the S boundary mask then
// sets those columns to -FLT_MAX so the duplicate contributes exactly 0. This
// is strictly an addressing clamp — it changes no in-range arithmetic.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>   // std::abort in get_queue_gqa_nc

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& get_queue_gqa_nc() {
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[GQA-NC] FATAL: main DLL active queue is null\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

namespace {

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
namespace xe = sycl::ext::intel::experimental::esimd;

// ---------------------------------------------------------------------------
// Zero the PADDING kv rows of a VNNI-packed [16 kv x 16 hd] bf16 P.V B-operand.
// Same as `zero_vnni_pad_rows` (sdp_cascade_shared_lgrf.cpp:248) — the
// two files are separate translation units in the same DLL, and the helper is
// file-static there, so it is duplicated rather than shared (per this repo's
// per-file duplication convention for small ESIMD helpers).
//
// Here it is defence-in-depth rather than the load-bearing guard: this kernel
// CLAMPS the V row index to the last valid token (see the file header), so the
// padding lanes already hold finite real V values whose softmax weight is
// exactly +0. Masking them keeps that independent of the clamp.
//
// VNNI layout: u32 lane (kp*16+n) packs {V[2kp,n] low half, V[2kp+1,n] high
// half}, so a kv row is cleared by masking one half-word of the 16 u32 lanes
// at select<16,1>(kp*16).
// ---------------------------------------------------------------------------
ESIMD_INLINE void zero_vnni_pad_rows_nc(simd<bf16, 16 * 16>& vb, int tile_valid) {
    if (tile_valid >= 16) return;
    #pragma unroll
    for (int kp = 0; kp < 8; kp++) {
        uint32_t keep = 0xFFFFFFFFu;
        if (2 * kp     >= tile_valid) keep &= 0xFFFF0000u;   // drop V row 2kp
        if (2 * kp + 1 >= tile_valid) keep &= 0x0000FFFFu;   // drop V row 2kp+1
        if (keep != 0xFFFFFFFFu) {
            simd<uint32_t, 16> lanes =
                vb.bit_cast_view<uint32_t>().select<16, 1>(kp * 16);
            vb.bit_cast_view<uint32_t>().select<16, 1>(kp * 16) =
                lanes & simd<uint32_t, 16>(keep);
        }
    }
}

// ===========================================================================
// N-session non-causal GQA attention, DPAS. One thread = (session, q_head).
//   HD_T    : head_dim (128 for the DFlash2 draft)
//   HEADQ_T : n_q_heads (32) — grid extent only; K/V are pre-expanded to it
//   QLEN_T  : draft width = MTILE = DPAS RepeatCount (<= 8)
// Layouts (all session-pooled by a FIXED per-session stride, since seq_q and
// head counts are batch-uniform; only kv_len_win diverges, which is why K/V
// come in as pointer ARRAYS while q/dst do not):
//   q   : bf16, session s at q   + s*HEADQ*QLEN*HD, then [HEADQ, QLEN, HD]
//   dst : f32 , session s at dst + s*HEADQ*QLEN*HD, then [HEADQ, QLEN, HD]
//   k_arr[s]/v_arr[s] : bf16 [HEADQ, kv_len_win_s, HD]
// ===========================================================================
template<int HD_T, int HEADQ_T, int QLEN_T>
int submit_gqa_noncausal_nsess_dpas(
    sycl::queue& queue,
    const uint16_t*         q,
    float*                  dst,
    const uint16_t* const*  k_arr,
    const uint16_t* const*  v_arr,
    const int*              kv_lens_dev,
    int                     n_sessions,
    int                     kv_len_single,   // N==1 scalar (avoids a USM load)
    float                   scale)
{
    constexpr int HD = HD_T, HEADQ = HEADQ_T, QLEN = QLEN_T;
    constexpr int MTILE = QLEN;              // M-tile = DPAS RepeatCount
    static_assert(MTILE >= 1 && MTILE <= 8, "QLEN must fit a single DPAS RepeatCount");
    static_assert(HD % 64 == 0, "head_dim must be a multiple of 64 (block_store<64>)");
    constexpr int KS  = HD / 16;             // QK k-slices (16 bf16 each)
    constexpr int OS  = HD / 16;             // P.V output slices
    constexpr int qss = HEADQ * QLEN * HD;   // per-session q/dst stride

    sycl::range<3> GlobalRange((size_t)n_sessions, 1, (size_t)HEADQ);
    sycl::range<3> LocalRange(1, 1, 1);

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                slm_init(16);
                int sess = (int)ndi.get_group(0);
                int qh   = (int)ndi.get_group(2);

                // N==1: take the host scalar rather than a USM load, mirroring
                // the register-aliasing workaround in the sibling DPAS tail
                // kernel (sdp_cascade_shared_lgrf.cpp:987-1002). N>=2 must read
                // the device array (per-session divergent kv_len_win).
                int kv_len;
                if (n_sessions == 1) {
                    kv_len = kv_len_single;
                } else {
                    simd<int, 1> ld = block_load<int, 1>(kv_lens_dev + sess);
                    kv_len = ld[0];
                }

                const uint16_t* q_s = q + (size_t)sess * qss;
                float*          d_s = dst + (size_t)sess * qss;
                // K/V rows of THIS q-head. Packed at kv_len rows per head, so
                // the head stride is kv_len*HD (derived, not passed).
                const uint16_t* k_head = k_arr[sess] + (size_t)qh * kv_len * HD;
                const uint16_t* v_head = v_arr[sess] + (size_t)qh * kv_len * HD;

                // Hoist this head's QLEN query rows as the DPAS A-operand.
                // Q is already bf16 (the draft's `round.q_bf16`), so unlike the
                // sibling kernel there is NO f32->bf16 rounding step here.
                // qt[kt] row m = Q[qh, qi=m, kt*16 .. kt*16+16).
                simd<bf16, MTILE * 16> qt[KS];
                #pragma unroll
                for (int kt = 0; kt < KS; kt++) {
                    simd<bf16, MTILE * 16> a;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        const uint16_t* qp = q_s + ((size_t)qh * QLEN + m) * HD + kt * 16;
                        simd<uint16_t, 16> raw = block_load<uint16_t, 16>(qp);
                        a.template bit_cast_view<uint16_t>().template select<16, 1>(m * 16) = raw;
                    }
                    qt[kt] = a;
                }

                int n_tiles = (kv_len + 15) / 16;
                simd<float, MTILE> rmax = -3.4e+38f, rsum = 0.0f;
                simd<float, MTILE * HD> O = 0.0f;

                for (int ti = 0; ti < n_tiles; ti++) {
                    const int tok0 = ti * 16;
                    int tile_valid = kv_len - tok0;
                    if (tile_valid > 16) tile_valid = 16;
                    // tile_valid >= 1 for every ti < n_tiles by construction.
                    const int last_row = tile_valid - 1;

                    const uint16_t* kbase = k_head + (size_t)tok0 * HD;
                    const uint16_t* vbase = v_head + (size_t)tok0 * HD;

                    // ---- QK: S[Mm,16n] = Q[Mm,HD] . K[16n,HD]^T ----
                    // B-operand = K[16 n-tokens, 16 k] VNNI, built by a u32
                    // gather over the 16 token lanes (KV token stride = HD
                    // elements here; the sibling's HEADKV*HD paged stride is
                    // the only difference). Row index clamped to `last_row` so
                    // the final partial tile never reads past `kv_len`.
                    simd<float, MTILE * 16> sacc = 0.0f;
                    {
                        const uint32_t* ku = reinterpret_cast<const uint32_t*>(kbase);
                        simd<uint32_t, 16> row_u32;   // per-lane u32 row offset
                        #pragma unroll
                        for (int n = 0; n < 16; n++) {
                            int nc = (n <= last_row) ? n : last_row;
                            row_u32[n] = (uint32_t)(((size_t)nc * HD) / 2) * 4u;
                        }
                        #pragma unroll
                        for (int kt = 0; kt < KS; kt++) {
                            simd<uint32_t, 16> boff = row_u32 + (uint32_t)((kt * 16 / 2) * 4);
                            simd<bf16, 16 * 16> b;
                            b.template bit_cast_view<uint32_t>() =
                                xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32,
                                    xe::cache_hint::cached, xe::cache_hint::cached, 16, uint32_t>(ku, boff);
                            sacc = dpas<8, MTILE, float, float, bf16, bf16>(sacc, b, qt[kt]);
                        }
                    }

                    simd<float, MTILE * 16> S = sacc * scale;
                    // ---- BOUNDARY mask only (NON-CAUSAL: no diagonal cutoff) ----
                    if (tile_valid < 16) {
                        #pragma unroll
                        for (int m = 0; m < MTILE; m++)
                            for (int n = tile_valid; n < 16; n++) S[m * 16 + n] = -3.4e+38f;
                    }

                    // ---- online softmax over these 16 cols ----
                    simd<float, MTILE> tmax;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<float, 16> r = S.template select<16, 1>(m * 16);
                        tmax[m] = hmax<float, float, 16>(r);
                    }
                    simd<float, MTILE> new_max = max(rmax, tmax);
                    simd<float, MTILE> corr = exp(rmax - new_max);
                    simd<float, MTILE * 16> P;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++)
                        P.template select<16, 1>(m * 16) =
                            exp(S.template select<16, 1>(m * 16) - new_max[m]);
                    simd<float, MTILE> psum;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<float, 16> prow = P.template select<16, 1>(m * 16);
                        psum[m] = reduce<float>(prow, std::plus<>());
                    }
                    rsum = rsum * corr + psum;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++)
                        O.template select<HD, 1>(m * HD) = O.template select<HD, 1>(m * HD) * corr[m];
                    rmax = new_max;

                    // ---- P.V: O[Mm,HD] += P[Mm,16kv] . V[16kv,HD] ----
                    simd<bf16, MTILE * 16> Pb;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<float, 16> pf = P.template select<16, 1>(m * 16);
                        Pb.template select<16, 1>(m * 16) = pf;
                    }
                    #pragma unroll
                    for (int ot = 0; ot < OS; ot++) {
                        // vb[kp*16+n] (u32) = { V[kv=2kp, hd=ot*16+n],
                        //                       V[kv=2kp+1, hd=ot*16+n] }.
                        // The packed pair is adjacent in kv (stride HD), not in
                        // memory, so assemble it from two block_loads. Row
                        // index clamped to `last_row` (see QK note).
                        simd<bf16, 16 * 16> vb;
                        #pragma unroll
                        for (int kp = 0; kp < 8; kp++) {
                            int i0 = 2 * kp;     if (i0 > last_row) i0 = last_row;
                            int i1 = 2 * kp + 1; if (i1 > last_row) i1 = last_row;
                            const uint16_t* r0 = vbase + (size_t)i0 * HD + ot * 16;
                            const uint16_t* r1 = vbase + (size_t)i1 * HD + ot * 16;
                            simd<uint16_t, 16> a0 = block_load<uint16_t, 16>(r0);
                            simd<uint16_t, 16> a1 = block_load<uint16_t, 16>(r1);
                            simd<uint32_t, 16> packed =
                                simd<uint32_t, 16>(a0) | (simd<uint32_t, 16>(a1) << 16);
                            vb.template bit_cast_view<uint32_t>().template select<16, 1>(kp * 16) = packed;
                        }
                        zero_vnni_pad_rows_nc(vb, tile_valid);
                        simd<float, MTILE * 16> oacc = 0.0f;
                        oacc = dpas<8, MTILE, float, float, bf16, bf16>(oacc, vb, Pb);
                        #pragma unroll
                        for (int m = 0; m < MTILE; m++)
                            O.template select<16, 1>(m * HD + ot * 16) =
                                O.template select<16, 1>(m * HD + ot * 16)
                                + oacc.template select<16, 1>(m * 16);
                    }
                }

                // ---- normalize + emit (this IS phase2 at chunk_num == 1) ----
                #pragma unroll
                for (int m = 0; m < MTILE; m++) {
                    // `rsum[m]` yields a simd_view proxy, and a ternary over it
                    // is ambiguous (simd<float,1> <-> float convert both ways),
                    // so materialize the scalar first.
                    const float den = rsum[m];
                    const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
                    simd<float, HD> row = O.template select<HD, 1>(m * HD) * inv;
                    float* dp = d_s + ((size_t)qh * QLEN + m) * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        block_store<float, 64>(dp + c * 64, row.template select<64, 1>(c * 64));
                }
            });
    });
    return 0;
}

// ===========================================================================
// DSpine N-session BLOCK-CAUSAL GQA draft attention (task
// 11-09-dspine-qwen38-27b-s3-quality, kernel item KE).
//
// Reuse-before-new: the S2 entry `laiath_gqa_attention_noncausal_ct`
// (attention_noncausal.cpp) is a oneDNN 3-launch pipeline over ONE uniform
// [seq_q, seq_k] shape plus 2 `laiath_repeat_kv_bf16` launches per session;
// oneDNN batching needs one seq_k for the whole batch, and the n co-batched
// sessions have ragged windows, so that entry cannot take an n parameter
// without padding every session to the longest window. This kernel is instead
// the DFlash2 N-session DPAS kernel above (`submit_gqa_noncausal_nsess_dpas`:
// same thread decomposition, QK u32-gather and PV paired-block_load B operands,
// online softmax, clamp + pad-row zeroing) with three changes:
//
//   1. GQA-NATIVE: K/V are read straight from each session's n_kv-head draft
//      ctx cache (`DFlashCtxCache::{k,v}_ctx_cache[layer]`, head kvh at
//      + kvh*kv_head_stride, row stride head_dim, window row r at cache row
//      (win_start - cache_base) + r). No repeat_kv, no k_exp/v_exp copy.
//   2. BLOCK ROWS FROM A POOLED BUFFER: the 16 block K/V rows of every session
//      come from one [n_kv, n*QLEN, head_dim] bf16 buffer (one transpose of the
//      batched k/v projection), not from the cache rows [ctx_len, ctx_len+16)
//      the S2 forward wrote them to. Those cache rows are scratch the next
//      round's ingest overwrites (drafts/dspine.rs:188-189), so not writing
//      them is invisible to every other reader.
//   3. BLOCK-CAUSAL: query row i of a session sees every window ctx row
//      [win_start, ctx_len) plus block rows 0..=i (the S2 mask:
//      cols <= (seq_k - seq_q) + i in window coordinates).
//
// DECOMPOSITION: one thread = (session, row-tile, q_head). QLEN = 16 query
// rows are split into two MTILE = 8 row tiles (DPAS RepeatCount <= 8), so the
// per-thread live state is the DFlash2 kernel's at QLEN=8 (O 4 KB + qt 2 KB,
// inside the doubleGRF budget). grid = (n_sessions, QLEN/8, n_q_heads).
//
// INDEPENDENCE (race/R2R surface): no SLM, no atomics, no barriers. Thread
// (s, rt, qh) reads only session s's ctx cache, block rows, params and q rows,
// and writes only the 8 dst rows (s, rt*8..rt*8+7, qh). So the batched output
// of session s is BIT-IDENTICAL to an n_sessions=1 call on session s alone.
//
// OOB surface: ctx tile rows are clamped to the last valid window row
// (ctx_rows - 1) and the block tile to QLEN - 1, exactly as the DFlash2
// kernel clamps to kv_len - 1; out-of-range / causally-masked columns get
// -3.4e38 before the softmax (weight exactly +0) and the VNNI pad rows past
// tile_valid are zeroed.
// ===========================================================================

// One 16-column K/V tile for MTILE query rows. Column n of row m is visible
// iff n < lim(m): lim = tile_valid for a ctx tile; for the block tile (CAUSAL)
// lim = min(tile_valid, q_row0 + m + 1). With WINLO (per-row sliding-window
// lower bound, DFlash2 C-ATTN) column n of row m is also hidden when
// n < lo_base + m (lo_base <= 0 hides nothing).
//
// NSPLIT / PART (DFlash2 draft-attention column split, S1/perf t267): the
// thread owns only output columns [PART*HD/NSPLIT, (PART+1)*HD/NSPLIT) and O
// holds just those columns ([MTILE][HD/NSPLIT]). QK + online softmax run in
// full in every part (same instructions, same operands), and each output
// column's P.V accumulation is the same dpas sequence as NSPLIT == 1, so the
// result is bit-identical to the unsplit kernel; only the P.V work per thread
// shrinks by NSPLIT. NSPLIT == 1 is the original kernel.
template<int HD, int MTILE, bool CAUSAL, bool WINLO = false, int NSPLIT = 1>
ESIMD_INLINE void dspine_bc_tile(
    const simd<bf16, MTILE * 16> (&qt)[HD / 16],
    simd<float, MTILE * (HD / NSPLIT)>& O,
    simd<float, MTILE>& rmax,
    simd<float, MTILE>& rsum,
    const uint16_t* kbase,
    const uint16_t* vbase,
    int tile_valid,
    int q_row0,
    float scale,
    int lo_base = 0,
    int part = 0)
{
    constexpr int KS = HD / 16;
    constexpr int HDP = HD / NSPLIT;         // output columns owned by this thread
    constexpr int OSP = HDP / 16;            // P.V output slices of this part
    static_assert(HD % NSPLIT == 0 && HDP % 16 == 0, "NSPLIT must split HD into 16-column slices");
    const int last_row = tile_valid - 1;

    // ---- QK: S[Mm,16n] = Q[Mm,HD] . K[16n,HD]^T (u32 gather, row clamp) ----
    simd<float, MTILE * 16> sacc = 0.0f;
    {
        const uint32_t* ku = reinterpret_cast<const uint32_t*>(kbase);
        simd<uint32_t, 16> row_u32;
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            int nc = (n <= last_row) ? n : last_row;
            row_u32[n] = (uint32_t)(nc * HD * 2);   // byte offset of row nc
        }
        #pragma unroll
        for (int kt = 0; kt < KS; kt++) {
            simd<uint32_t, 16> boff = row_u32 + (uint32_t)(kt * 16 * 2);
            simd<bf16, 16 * 16> b;
            b.template bit_cast_view<uint32_t>() =
                xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32,
                    xe::cache_hint::cached, xe::cache_hint::cached, 16, uint32_t>(ku, boff);
            sacc = dpas<8, MTILE, float, float, bf16, bf16>(sacc, b, qt[kt]);
        }
    }

    simd<float, MTILE * 16> S = sacc * scale;
    // ---- boundary (+ causal) mask ----
    simd<int, 16> iota;
    #pragma unroll
    for (int n = 0; n < 16; n++) iota[n] = n;
    #pragma unroll
    for (int m = 0; m < MTILE; m++) {
        int lim = tile_valid;
        if constexpr (CAUSAL) {
            const int c = q_row0 + m + 1;
            lim = (c < lim) ? c : lim;
        }
        if (lim < 16) {
            simd<float, 16> row = S.template select<16, 1>(m * 16);
            row.merge(simd<float, 16>(-3.4e+38f), iota >= lim);
            S.template select<16, 1>(m * 16) = row;
        }
        if constexpr (WINLO) {
            // A row whose whole tile is hidden gets P = 1 on -3.4e38 columns
            // here; the next tile with a visible column rescales it by
            // corr = exp(-3.4e38 - max) = 0, and the block tile always has
            // column 0 visible, so the final output is exact.
            const int lo = lo_base + m;
            if (lo > 0) {
                simd<float, 16> row = S.template select<16, 1>(m * 16);
                row.merge(simd<float, 16>(-3.4e+38f), iota < lo);
                S.template select<16, 1>(m * 16) = row;
            }
        }
    }

    // ---- online softmax over these 16 cols ----
    simd<float, MTILE> tmax;
    #pragma unroll
    for (int m = 0; m < MTILE; m++) {
        simd<float, 16> r = S.template select<16, 1>(m * 16);
        tmax[m] = hmax<float, float, 16>(r);
    }
    simd<float, MTILE> new_max = max(rmax, tmax);
    simd<float, MTILE> corr = exp(rmax - new_max);
    simd<float, MTILE * 16> P;
    #pragma unroll
    for (int m = 0; m < MTILE; m++)
        P.template select<16, 1>(m * 16) =
            exp(S.template select<16, 1>(m * 16) - new_max[m]);
    simd<float, MTILE> psum;
    #pragma unroll
    for (int m = 0; m < MTILE; m++) {
        simd<float, 16> prow = P.template select<16, 1>(m * 16);
        psum[m] = reduce<float>(prow, std::plus<>());
    }
    rsum = rsum * corr + psum;
    #pragma unroll
    for (int m = 0; m < MTILE; m++)
        O.template select<HDP, 1>(m * HDP) = O.template select<HDP, 1>(m * HDP) * corr[m];
    rmax = new_max;

    // ---- P.V: O[Mm,HDP] += P[Mm,16kv] . V[16kv, this part's HDP columns] ----
    simd<bf16, MTILE * 16> Pb;
    #pragma unroll
    for (int m = 0; m < MTILE; m++) {
        simd<float, 16> pf = P.template select<16, 1>(m * 16);
        Pb.template select<16, 1>(m * 16) = pf;
    }
    const uint16_t* vpart = vbase + part * HDP;
    #pragma unroll
    for (int ot = 0; ot < OSP; ot++) {
        simd<bf16, 16 * 16> vb;
        #pragma unroll
        for (int kp = 0; kp < 8; kp++) {
            int i0 = 2 * kp;     if (i0 > last_row) i0 = last_row;
            int i1 = 2 * kp + 1; if (i1 > last_row) i1 = last_row;
            simd<uint16_t, 16> a0 = block_load<uint16_t, 16>(vpart + (size_t)i0 * HD + ot * 16);
            simd<uint16_t, 16> a1 = block_load<uint16_t, 16>(vpart + (size_t)i1 * HD + ot * 16);
            simd<uint32_t, 16> packed =
                simd<uint32_t, 16>(a0) | (simd<uint32_t, 16>(a1) << 16);
            vb.template bit_cast_view<uint32_t>().template select<16, 1>(kp * 16) = packed;
        }
        zero_vnni_pad_rows_nc(vb, tile_valid);
        simd<float, MTILE * 16> oacc = 0.0f;
        oacc = dpas<8, MTILE, float, float, bf16, bf16>(oacc, vb, Pb);
        #pragma unroll
        for (int m = 0; m < MTILE; m++)
            O.template select<16, 1>(m * HDP + ot * 16) =
                O.template select<16, 1>(m * HDP + ot * 16)
                + oacc.template select<16, 1>(m * 16);
    }
}

//   HD_T     : head_dim (128)
//   HEADQ_T  : n_q_heads (32)
//   HEADKV_T : n_kv_heads (8)
//   QLEN_T   : DSpine block width (16) = 2 row tiles of 8
// Layouts (nT = n_sessions * QLEN, the batched draft's row count):
//   q     : bf16 [HEADQ, nT, HD]; session s row i at row s*QLEN + i
//   dst   : f32  [HEADQ, nT, HD]; same rows
//   k_blk / v_blk : bf16 [HEADKV, nT, HD]; same rows (the block K/V)
//   k_ctx_arr[s] / v_ctx_arr[s] : session s's layer ctx cache base
//   params_dev[4*s .. 4*s+4) : {ctx_len, win_start, cache_base, kv_head_stride}
//   WIN_T    : 0 = every window ctx row visible to every block row (DSpine);
//              > 0 = per-row sliding window (DFlash2 C-ATTN): block row j at
//              absolute position p = ctx_len + j sees ctx position k only when
//              p - WIN_T < k, i.e. k >= ctx_len + j - (WIN_T - 1).
//   NSPLIT   : output-column split (see dspine_bc_tile); grid dim1 = NRT*NSPLIT,
//              thread (s, rt*NSPLIT + part, qh) owns columns of `part`. 1 = unsplit.
template<int HD_T, int HEADQ_T, int HEADKV_T, int QLEN_T, int WIN_T = 0, int NSPLIT = 1>
int submit_dspine_bc_nsess_dpas(
    sycl::queue&            queue,
    const uint16_t*         q,
    float*                  dst,
    const uint16_t*         k_blk,
    const uint16_t*         v_blk,
    const uint16_t* const*  k_ctx_arr,
    const uint16_t* const*  v_ctx_arr,
    const int*              params_dev,
    int                     n_sessions,
    int                     ctx_len_1,      // n_sessions == 1 scalars (no USM load,
    int                     win_start_1,    // same workaround as the kernel above)
    int                     cache_base_1,
    int                     kv_head_stride_1,
    float                   scale)
{
    constexpr int HD = HD_T, HEADQ = HEADQ_T, HEADKV = HEADKV_T, QLEN = QLEN_T;
    constexpr int MTILE = 8;
    static_assert(QLEN % MTILE == 0 && QLEN >= MTILE && QLEN <= 16,
                  "DSpine block width must be a whole number of 8-row DPAS tiles (8 or 16)");
    static_assert(HD % 64 == 0, "head_dim must be a multiple of 64 (block_store<64>)");
    static_assert(HEADQ % HEADKV == 0, "GQA: n_q_heads must be a multiple of n_kv_heads");
    static_assert(WIN_T == 0 || WIN_T > QLEN,
                  "sliding window must exceed the block width (block rows always visible)");
    constexpr int NRT   = QLEN / MTILE;       // row tiles per q head
    constexpr int GROUP = HEADQ / HEADKV;     // q heads per kv head
    constexpr int KS    = HD / 16;
    constexpr int HDP   = HD / NSPLIT;        // output columns per thread
    static_assert(NSPLIT >= 1 && HD % NSPLIT == 0 && HDP % 16 == 0,
                  "NSPLIT must split head_dim into whole 16-column slices");
    const size_t nT = (size_t)n_sessions * QLEN;

    sycl::range<3> GlobalRange((size_t)n_sessions, (size_t)(NRT * NSPLIT), (size_t)HEADQ);
    sycl::range<3> LocalRange(1, 1, 1);

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                slm_init(16);
                const int sess = (int)ndi.get_group(0);
                const int rt   = (int)ndi.get_group(1) / NSPLIT;
                const int part = (int)ndi.get_group(1) % NSPLIT;
                const int qh   = (int)ndi.get_group(2);
                const int kvh  = qh / GROUP;
                const int q_row0 = rt * MTILE;

                int ctx_len, win_start, cache_base, kv_head_stride;
                if (n_sessions == 1) {
                    ctx_len = ctx_len_1; win_start = win_start_1;
                    cache_base = cache_base_1; kv_head_stride = kv_head_stride_1;
                } else {
                    simd<int, 4> p = block_load<int, 4>(params_dev + 4 * sess);
                    ctx_len = p[0]; win_start = p[1]; cache_base = p[2]; kv_head_stride = p[3];
                }
                const int ctx_rows = ctx_len - win_start;   // window ctx rows (>= 0)

                // Q A-operand: rows q_row0..q_row0+7 of (qh, sess). Always in
                // range (QLEN is a multiple of 8), so no row clamp is needed.
                simd<bf16, MTILE * 16> qt[KS];
                const uint16_t* q_rows = q + ((size_t)qh * nT + (size_t)sess * QLEN + q_row0) * HD;
                #pragma unroll
                for (int kt = 0; kt < KS; kt++) {
                    simd<bf16, MTILE * 16> a;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<uint16_t, 16> raw = block_load<uint16_t, 16>(q_rows + (size_t)m * HD + kt * 16);
                        a.template bit_cast_view<uint16_t>().template select<16, 1>(m * 16) = raw;
                    }
                    qt[kt] = a;
                }

                simd<float, MTILE> rmax = -3.4e+38f, rsum = 0.0f;
                simd<float, MTILE * HDP> O = 0.0f;

                // ---- window ctx rows ----
                // WIN_T == 0: fully visible to every block row (DSpine).
                // WIN_T > 0 : row m of this tile also hides local ctx rows
                //   below lo0 + m, lo0 = (ctx_len + q_row0 - (WIN_T-1)) - win_start.
                const size_t ctx_off = (size_t)kvh * (size_t)kv_head_stride
                                     + (size_t)(win_start - cache_base) * HD;
                const uint16_t* k_ctx = k_ctx_arr[sess] + ctx_off;
                const uint16_t* v_ctx = v_ctx_arr[sess] + ctx_off;
                const int n_ctx_tiles = (ctx_rows + 15) / 16;
                for (int ti = 0; ti < n_ctx_tiles; ti++) {
                    const int tok0 = ti * 16;
                    int tile_valid = ctx_rows - tok0;
                    if (tile_valid > 16) tile_valid = 16;
                    if constexpr (WIN_T > 0) {
                        const int lo_base = ctx_len + q_row0 - (WIN_T - 1) - win_start - tok0;
                        if (lo_base + MTILE - 1 > 0) {
                            dspine_bc_tile<HD, MTILE, false, true, NSPLIT>(
                                qt, O, rmax, rsum,
                                k_ctx + (size_t)tok0 * HD, v_ctx + (size_t)tok0 * HD,
                                tile_valid, q_row0, scale, lo_base, part);
                            continue;
                        }
                    }
                    dspine_bc_tile<HD, MTILE, false, false, NSPLIT>(
                        qt, O, rmax, rsum,
                        k_ctx + (size_t)tok0 * HD, v_ctx + (size_t)tok0 * HD,
                        tile_valid, q_row0, scale, 0, part);
                }

                // ---- block rows: block-causal (row i sees block rows 0..=i) ----
                const size_t blk_off = ((size_t)kvh * nT + (size_t)sess * QLEN) * HD;
                dspine_bc_tile<HD, MTILE, true, false, NSPLIT>(
                    qt, O, rmax, rsum, k_blk + blk_off, v_blk + blk_off,
                    QLEN, q_row0, scale, 0, part);

                // ---- normalize + emit ----
                #pragma unroll
                for (int m = 0; m < MTILE; m++) {
                    const float den = rsum[m];
                    const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
                    simd<float, HDP> row = O.template select<HDP, 1>(m * HDP) * inv;
                    float* dp = dst + ((size_t)qh * nT + (size_t)sess * QLEN + q_row0 + m) * HD
                              + (size_t)part * HDP;
                    if constexpr (HDP % 64 == 0) {
                        #pragma unroll
                        for (int c = 0; c < HDP / 64; c++)
                            block_store<float, 64>(dp + c * 64, row.template select<64, 1>(c * 64));
                    } else {
                        #pragma unroll
                        for (int c = 0; c < HDP / 16; c++)
                            block_store<float, 16>(dp + c * 16, row.template select<16, 1>(c * 16));
                    }
                }
            });
    });
    return 0;
}

#ifdef LAIATH_DSPINE_BC_NEGATIVE_CONTROL
// Negative-control build only: a block width that is not a whole number of
// 8-row tiles must fail the static_assert above (proves the template guard is
// instantiated, not bypassed). Never defined in a production build.
template int submit_dspine_bc_nsess_dpas<128, 32, 8, 12>(
    sycl::queue&, const uint16_t*, float*, const uint16_t*, const uint16_t*,
    const uint16_t* const*, const uint16_t* const*, const int*, int, int, int, int, int, float);
// DFlash2 instantiation family: a window not wider than the block must fail
// the WIN_T static_assert, and a 12-row block must fail the QLEN one.
template int submit_dspine_bc_nsess_dpas<128, 16, 2, 8, 8>(
    sycl::queue&, const uint16_t*, float*, const uint16_t*, const uint16_t*,
    const uint16_t* const*, const uint16_t* const*, const int*, int, int, int, int, int, float);
template int submit_dspine_bc_nsess_dpas<128, 16, 2, 12, 2048>(
    sycl::queue&, const uint16_t*, float*, const uint16_t*, const uint16_t*,
    const uint16_t* const*, const uint16_t* const*, const int*, int, int, int, int, int, float);
// Column split: a non-divisor NSPLIT (3) must fail the NSPLIT static_assert.
template int submit_dspine_bc_nsess_dpas<128, 16, 2, 8, 2048, 3>(
    sycl::queue&, const uint16_t*, float*, const uint16_t*, const uint16_t*,
    const uint16_t* const*, const uint16_t* const*, const int*, int, int, int, int, int, float);
#endif

} // namespace

// =============================================================================
// FFI entry (KE). ONE launch computes the DSpine block-causal GQA draft
// attention for ALL `n_sessions` co-batched sessions (one layer).
//
// Contract (nT = n_sessions * seq_q):
//   - q_bf16 : [n_q_heads, nT, head_dim] bf16. Session s's block row i is row
//              s*seq_q + i, i.e. `laiath_f32_to_bf16_transpose_thd_to_htd`
//              of the batched [nT, n_q_heads*head_dim] q with t = nT. At
//              n_sessions = 1 this is the S2 `df.q_bf16` layout unchanged.
//   - dst    : [n_q_heads, nT, head_dim] f32, same rows (feeds
//              `laiath_f32_to_bf16_transpose_htd_to_thd` with t = nT).
//   - k_blk / v_blk : [n_kv_heads, nT, head_dim] bf16 block K/V (post k_norm
//              + rope), same row order. Not written to the ctx cache.
//   - k_ctx_arr / v_ctx_arr : DEVICE arrays of n_sessions pointers; entry s is
//              session s's ctx cache of this layer
//              (`DFlashCtxCache::{k,v}_ctx_cache[layer]` base, n_kv heads at
//              stride kv_head_stride elements, row stride head_dim, cache row
//              c holds absolute position cache_base + c).
//   - params_dev : DEVICE array [n_sessions][4] of i32
//              {ctx_len, win_start, cache_base, kv_head_stride}. Read only when
//              n_sessions >= 2. Caller guarantees per session:
//              0 <= cache_base <= win_start <= ctx_len, ctx_len - win_start <=
//              8191 (window - 1; not required by the kernel), and cache rows
//              [win_start - cache_base, ctx_len - cache_base) inside the
//              allocation.
//   - ctx_len_1 / win_start_1 / cache_base_1 / kv_head_stride_1 : host
//              scalars used INSTEAD of params_dev when n_sessions == 1
//              (validated here).
//   - Visibility: block row i sees window rows [win_start, ctx_len) and block
//              rows 0..=i (the S2 `_ct(causal_tail = seq_q)` semantics).
//   - Sessions are independent (no SLM / atomics / barriers): batched output
//              of session s is bit-identical to an n_sessions=1 call on it.
//   - returns 0 ok, 1 shape not supported / invalid scalar input (nothing
//              submitted), -1/-2/-3 on exception.
// Supported shapes (extended in place; NO new FFI symbol was added for
// DFlash2, the Rust binding signature is unchanged):
//   - head_dim 128, (n_q, n_kv) = (32, 8), seq_q = 16: the DSpine b16 draft
//     (gguf-analysis.md "Layer pattern"); visibility as above.
//   - head_dim 128, (n_q, n_kv) = (16, 2), seq_q = 8: the Qwen4-35B-A3B
//     DFlash2 drafter (task 12-11 plan.md sec. 9 C-ATTN; sliding_window 2048,
//     block_size 8). Visibility is the exact per-row rule: block row j at
//     position p = ctx_len + j sees ctx positions k with p - 2048 < k < ctx_len
//     and block rows 0..=j. The caller passes win_start =
//     max(0, ctx_len - 2047) (`dspine_win_start(ctx_len, 2048)`); any
//     win_start <= that bound is also exact (extra rows are masked), a larger
//     one drops visible keys and is rejected for n_sessions == 1.
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_dspine_attn_nsess_lgrf(
    const uint16_t*         q_bf16,
    float*                  dst,
    const uint16_t*         k_blk,
    const uint16_t*         v_blk,
    int n_sessions, int seq_q, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    const uint16_t* const*  k_ctx_arr,
    const uint16_t* const*  v_ctx_arr,
    const int*              params_dev,
    int ctx_len_1, int win_start_1, int cache_base_1, int kv_head_stride_1)
{
    constexpr int DF2_WIN = 2048;
    const bool dspine_shape = (head_dim == 128 && n_q_heads == 32 && n_kv_heads == 8 && seq_q == 16);
    const bool df2_shape    = (head_dim == 128 && n_q_heads == 16 && n_kv_heads == 2 && seq_q == 8);
    if (!dspine_shape && !df2_shape) return 1;
    if (n_sessions < 1) return 1;
    if (q_bf16 == nullptr || dst == nullptr || k_blk == nullptr || v_blk == nullptr) return 1;
    if (k_ctx_arr == nullptr || v_ctx_arr == nullptr) return 1;
    if (n_sessions == 1) {
        if (cache_base_1 < 0 || win_start_1 < cache_base_1 || ctx_len_1 < win_start_1) return 1;
        if (kv_head_stride_1 <= 0) return 1;
        if (df2_shape) {
            const int tight = (ctx_len_1 > DF2_WIN - 1) ? (ctx_len_1 - (DF2_WIN - 1)) : 0;
            if (win_start_1 > tight) return 1;
        }
    } else if (params_dev == nullptr) {
        return 1;
    }

    try {
        auto& queue = get_queue_gqa_nc();
        if (df2_shape)
            return submit_dspine_bc_nsess_dpas<128, 16, 2, 8, DF2_WIN>(
                queue, q_bf16, dst, k_blk, v_blk, k_ctx_arr, v_ctx_arr, params_dev,
                n_sessions, ctx_len_1, win_start_1, cache_base_1, kv_head_stride_1, scale);
        return submit_dspine_bc_nsess_dpas<128, 32, 8, 16>(
            queue, q_bf16, dst, k_blk, v_blk, k_ctx_arr, v_ctx_arr, params_dev,
            n_sessions, ctx_len_1, win_start_1, cache_base_1, kv_head_stride_1, scale);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-DSPINE-ATTN] dspine_attn_nsess error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-DSPINE-ATTN] dspine_attn_nsess error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-DSPINE-ATTN] dspine_attn_nsess unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// FFI entry (S1/perf t267): the DFlash2 draft attention of
// `laiath_esimd_dspine_attn_nsess_lgrf` (df2 shape only: head_dim 128, 16/2
// heads, seq_q 8, window 2048) with the output columns split over `nsplit`
// threads per (session, row tile, q head). Same arguments, same contract and
// BIT-IDENTICAL output as the unsplit entry for every nsplit in {1, 2, 4, 8}
// (see dspine_bc_tile: QK/softmax are recomputed in full by every part, each
// column's P.V sequence is unchanged). The unsplit kernel runs only 16
// threads at n_sessions = 1, each walking the whole ~2K-row window; the split
// multiplies the thread count by nsplit and divides the per-thread P.V load
// work (the dominant per-tile cost) by nsplit.
// Returns 1 on an unsupported shape / nsplit (nothing submitted).
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_df2_draft_attn_split(
    const uint16_t*         q_bf16,
    float*                  dst,
    const uint16_t*         k_blk,
    const uint16_t*         v_blk,
    int n_sessions, int seq_q, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    const uint16_t* const*  k_ctx_arr,
    const uint16_t* const*  v_ctx_arr,
    const int*              params_dev,
    int ctx_len_1, int win_start_1, int cache_base_1, int kv_head_stride_1,
    int nsplit)
{
    constexpr int DF2_WIN = 2048;
    if (!(head_dim == 128 && n_q_heads == 16 && n_kv_heads == 2 && seq_q == 8)) return 1;
    if (!(nsplit == 1 || nsplit == 2 || nsplit == 4 || nsplit == 8)) return 1;
    if (n_sessions < 1) return 1;
    if (q_bf16 == nullptr || dst == nullptr || k_blk == nullptr || v_blk == nullptr) return 1;
    if (k_ctx_arr == nullptr || v_ctx_arr == nullptr) return 1;
    if (n_sessions == 1) {
        if (cache_base_1 < 0 || win_start_1 < cache_base_1 || ctx_len_1 < win_start_1) return 1;
        if (kv_head_stride_1 <= 0) return 1;
        const int tight = (ctx_len_1 > DF2_WIN - 1) ? (ctx_len_1 - (DF2_WIN - 1)) : 0;
        if (win_start_1 > tight) return 1;
    } else if (params_dev == nullptr) {
        return 1;
    }
    try {
        auto& queue = get_queue_gqa_nc();
        #define DF2_SPLIT_CASE(NS)                                                        \
            case NS: return submit_dspine_bc_nsess_dpas<128, 16, 2, 8, DF2_WIN, NS>(      \
                queue, q_bf16, dst, k_blk, v_blk, k_ctx_arr, v_ctx_arr, params_dev,       \
                n_sessions, ctx_len_1, win_start_1, cache_base_1, kv_head_stride_1, scale);
        switch (nsplit) {
            DF2_SPLIT_CASE(1) DF2_SPLIT_CASE(2) DF2_SPLIT_CASE(4) DF2_SPLIT_CASE(8)
            default: return 1;
        }
        #undef DF2_SPLIT_CASE
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-DF2-ATTN] df2_draft_attn_split error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-DF2-ATTN] df2_draft_attn_split error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-DF2-ATTN] df2_draft_attn_split unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// SPLIT-KV DFlash2 draft attention (S1/perf t276, flash-decoding style).
//
// Same visibility / layouts / contract as `laiath_esimd_df2_draft_attn_split`
// (df2 shape only: hd 128, 16/2 heads, seq_q 8, per-row window 2048), but the
// ~128 ctx tiles of the window are partitioned into chunks that run on
// separate threads, then merged:
//
//   phase 1  grid (n_sessions, grid_c * NSPLIT, 16 q heads), one thread per
//            (session, chunk, column part, q head). Chunk c of a session owns
//            ctx tiles [c*tpe, min((c+1)*tpe, n_ctx_tiles)); the LAST chunk
//            (c == nck-1) also owns the block-causal block tile. It runs the
//            same per-tile online softmax as the split kernel (dspine_bc_tile)
//            and writes the UNNORMALIZED O[8][128] (its NSPLIT column part)
//            plus, from part 0, rmax[8] / rsum[8] to the scratch slot
//            ((sess*16 + qh)*DF2S_GCAP + c).
//   phase 2  grid (n_sessions, 16*8 rows, 2 column halves): out = sum_c
//            exp(m_c - M) O_c / sum_c exp(m_c - M) l_c, chunks in fixed order.
//
// Partition (df2s_tpe / df2s_nck, identical in host and both kernels): tpe =
// max(tpc, ceil(n_ctx_tiles / DF2S_GCAP)) tiles per chunk, nck = max(1,
// ceil(n_ctx_tiles / tpe)) <= DF2S_GCAP chunks. A pure function of ctx_len -
// win_start and tpc, so the result is run-to-run deterministic (no atomics;
// fixed merge order) and session-independent (batched == solo bit-for-bit). It
// is NOT bit-identical to the unsplit kernel (different summation order);
// draft output is only a proposal that verify checks, so this moves accept
// length at most (measured, S1/perf t276).
//
// Hidden rows: a chunk in which every column of row m is window-hidden ends
// with rmax[m] = -3.4e38 (and a garbage but finite rsum/O); its merge weight
// exp(-3.4e38 - M) is exactly 0. M is always real because the last chunk
// holds the block tile, whose column 0 is visible to every row.
//
// Scratch: file-static device buffer, grown on demand (same single-host-
// thread, in-order active-queue contract as sdp_gqa_noncausal_native_lgrf.cpp
// ensure_scratch). Every call rewrites every slot it reads (chunks < nck, m/l
// from part 0, every column part of O), so no state carries over between
// calls. Phase 2 runs after phase 1 because the active queue is in-order.
// =============================================================================
namespace {

constexpr int DF2S_GCAP   = 32;                 // max chunks per (session, q head)
constexpr int DF2S_ROWS   = 8;                  // seq_q
constexpr int DF2S_HD     = 128;
constexpr int DF2S_HEADQ  = 16;
constexpr int DF2S_STRIDE = DF2S_ROWS * DF2S_HD + 16;   // floats per slot: O[8][128], m[8], l[8]
static_assert((DF2S_STRIDE * 4) % 64 == 0, "scratch slot must stay 64-byte aligned");

static inline int df2s_tpe(int n_ctx_tiles, int tpc) {
    const int t = (n_ctx_tiles + DF2S_GCAP - 1) / DF2S_GCAP;
    return t > tpc ? t : tpc;
}
static inline int df2s_nck(int n_ctx_tiles, int tpe) {
    const int n = (n_ctx_tiles + tpe - 1) / tpe;
    return n > 1 ? n : 1;
}

static float*         g_df2s_part = nullptr;
static size_t         g_df2s_cap  = 0;
static sycl::context* g_df2s_ctx  = nullptr;   // heap-held, never deleted (see native kernel)

static int df2s_ensure_scratch(sycl::queue& q, size_t need) {
    if (g_df2s_ctx && *g_df2s_ctx != q.get_context()) {   // other context: drop (old buffer leaked)
        g_df2s_part = nullptr; g_df2s_cap = 0;
        delete g_df2s_ctx; g_df2s_ctx = nullptr;
    }
    if (need > g_df2s_cap) {
        if (g_df2s_part) { q.wait(); sycl::free(g_df2s_part, q); }
        g_df2s_part = sycl::malloc_device<float>(need, q);
        g_df2s_cap = g_df2s_part ? need : 0;
    }
    if (!g_df2s_ctx) g_df2s_ctx = new sycl::context(q.get_context());
    return g_df2s_part ? 0 : -1;
}

template<int NSPLIT>
int submit_df2_draft_attn_skv(
    sycl::queue&            queue,
    const uint16_t*         q,
    float*                  dst,
    const uint16_t*         k_blk,
    const uint16_t*         v_blk,
    const uint16_t* const*  k_ctx_arr,
    const uint16_t* const*  v_ctx_arr,
    const int*              params_dev,
    int                     n_sessions,
    int                     ctx_len_1,
    int                     win_start_1,
    int                     cache_base_1,
    int                     kv_head_stride_1,
    float                   scale,
    float*                  part,
    int                     tpc,
    int                     grid_c,
    uint16_t*               dst_thd = nullptr)
{
    constexpr int HD = DF2S_HD, HEADQ = DF2S_HEADQ, HEADKV = 2, QLEN = DF2S_ROWS, WIN = 2048;
    constexpr int MTILE = 8;
    constexpr int GROUP = HEADQ / HEADKV;
    constexpr int KS    = HD / 16;
    constexpr int HDP   = HD / NSPLIT;
    constexpr int GCAP  = DF2S_GCAP;
    constexpr int STRIDE = DF2S_STRIDE;
    static_assert(QLEN == MTILE, "one 8-row tile per q head");
    static_assert(NSPLIT >= 1 && HD % NSPLIT == 0 && HDP % 16 == 0,
                  "NSPLIT must split head_dim into whole 16-column slices");
    const size_t nT = (size_t)n_sessions * QLEN;

    // ---------------- phase 1: per-chunk partials ----------------
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(
                sycl::range<3>((size_t)n_sessions, (size_t)grid_c * NSPLIT, (size_t)HEADQ),
                sycl::range<3>(1, 1, 1)),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                slm_init(16);
                const int sess = (int)ndi.get_group(0);
                const int c    = (int)ndi.get_group(1) / NSPLIT;
                const int pi   = (int)ndi.get_group(1) % NSPLIT;
                const int qh   = (int)ndi.get_group(2);
                const int kvh  = qh / GROUP;

                int ctx_len, win_start, cache_base, kv_head_stride;
                if (n_sessions == 1) {
                    ctx_len = ctx_len_1; win_start = win_start_1;
                    cache_base = cache_base_1; kv_head_stride = kv_head_stride_1;
                } else {
                    simd<int, 4> p = block_load<int, 4>(params_dev + 4 * sess);
                    ctx_len = p[0]; win_start = p[1]; cache_base = p[2]; kv_head_stride = p[3];
                }
                const int ctx_rows    = ctx_len - win_start;
                const int n_ctx_tiles = (ctx_rows + 15) / 16;
                const int tpe = df2s_tpe(n_ctx_tiles, tpc);
                const int nck = df2s_nck(n_ctx_tiles, tpe);
                if (c >= nck) return;   // idle slot (an n_sessions >= 2 grid is sized for GCAP)

                simd<bf16, MTILE * 16> qt[KS];
                const uint16_t* q_rows = q + ((size_t)qh * nT + (size_t)sess * QLEN) * HD;
                #pragma unroll
                for (int kt = 0; kt < KS; kt++) {
                    simd<bf16, MTILE * 16> a;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<uint16_t, 16> raw = block_load<uint16_t, 16>(q_rows + (size_t)m * HD + kt * 16);
                        a.template bit_cast_view<uint16_t>().template select<16, 1>(m * 16) = raw;
                    }
                    qt[kt] = a;
                }

                simd<float, MTILE> rmax = -3.4e+38f, rsum = 0.0f;
                simd<float, MTILE * HDP> O = 0.0f;

                const size_t ctx_off = (size_t)kvh * (size_t)kv_head_stride
                                     + (size_t)(win_start - cache_base) * HD;
                const uint16_t* k_ctx = k_ctx_arr[sess] + ctx_off;
                const uint16_t* v_ctx = v_ctx_arr[sess] + ctx_off;
                const int t_begin = c * tpe;
                const int t_end   = (t_begin + tpe < n_ctx_tiles) ? (t_begin + tpe) : n_ctx_tiles;
                for (int ti = t_begin; ti < t_end; ti++) {
                    const int tok0 = ti * 16;
                    int tile_valid = ctx_rows - tok0;
                    if (tile_valid > 16) tile_valid = 16;
                    const int lo_base = ctx_len - (WIN - 1) - win_start - tok0;   // q_row0 = 0
                    if (lo_base + MTILE - 1 > 0) {
                        dspine_bc_tile<HD, MTILE, false, true, NSPLIT>(
                            qt, O, rmax, rsum,
                            k_ctx + (size_t)tok0 * HD, v_ctx + (size_t)tok0 * HD,
                            tile_valid, 0, scale, lo_base, pi);
                    } else {
                        dspine_bc_tile<HD, MTILE, false, false, NSPLIT>(
                            qt, O, rmax, rsum,
                            k_ctx + (size_t)tok0 * HD, v_ctx + (size_t)tok0 * HD,
                            tile_valid, 0, scale, 0, pi);
                    }
                }
                if (c == nck - 1) {
                    const size_t blk_off = ((size_t)kvh * nT + (size_t)sess * QLEN) * HD;
                    dspine_bc_tile<HD, MTILE, true, false, NSPLIT>(
                        qt, O, rmax, rsum, k_blk + blk_off, v_blk + blk_off,
                        QLEN, 0, scale, 0, pi);
                }

                float* pp = part + (((size_t)sess * HEADQ + qh) * GCAP + c) * STRIDE;
                #pragma unroll
                for (int m = 0; m < MTILE; m++) {
                    float* op = pp + m * HD + pi * HDP;
                    if constexpr (HDP % 64 == 0) {
                        #pragma unroll
                        for (int cc = 0; cc < HDP / 64; cc++)
                            block_store<float, 64>(op + cc * 64, O.template select<64, 1>(m * HDP + cc * 64));
                    } else {
                        #pragma unroll
                        for (int cc = 0; cc < HDP / 16; cc++)
                            block_store<float, 16>(op + cc * 16, O.template select<16, 1>(m * HDP + cc * 16));
                    }
                }
                if (pi == 0) {
                    simd<float, 16> ml;
                    ml.template select<8, 1>(0) = rmax;
                    ml.template select<8, 1>(8) = rsum;
                    block_store<float, 16>(pp + MTILE * HD, ml);
                }
            });
    });

    // ---------------- phase 2: merge chunks (fixed order) ----------------
    constexpr int P2DS = 2;            // column halves per row
    constexpr int DS   = HD / P2DS;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(
                sycl::range<3>((size_t)n_sessions, (size_t)HEADQ * QLEN, (size_t)P2DS),
                sycl::range<3>(1, 1, 1)),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                const int sess = (int)ndi.get_group(0);
                const int qh   = (int)ndi.get_group(1) / QLEN;
                const int m    = (int)ndi.get_group(1) % QLEN;
                const int ds   = (int)ndi.get_group(2);
                int ctx_len, win_start;
                if (n_sessions == 1) {
                    ctx_len = ctx_len_1; win_start = win_start_1;
                } else {
                    simd<int, 4> p = block_load<int, 4>(params_dev + 4 * sess);
                    ctx_len = p[0]; win_start = p[1];
                }
                const int n_ctx_tiles = (ctx_len - win_start + 15) / 16;
                const int nck = df2s_nck(n_ctx_tiles, df2s_tpe(n_ctx_tiles, tpc));
                const float* base = part + ((size_t)sess * HEADQ + qh) * GCAP * STRIDE;

                simd<uint32_t, GCAP> cidx;
                #pragma unroll
                for (int i = 0; i < GCAP; i++) cidx[i] = (uint32_t)i;
                simd_mask<GCAP> dead = cidx >= (uint32_t)nck;
                simd<uint32_t, GCAP> cc = esimd::min<uint32_t, GCAP>(cidx, (uint32_t)(nck - 1));
                simd<uint32_t, GCAP> moff = (cc * (uint32_t)STRIDE + (uint32_t)(MTILE * HD + m)) * 4u;
                // Explicit all-on mask + zero pass_thru (the offsets-only overload feeds an
                // undefined pass_thru); dead lanes read the valid slot nck-1 and are masked below.
                simd<float, GCAP> mv = gather<float, GCAP>(base, moff, simd_mask<GCAP>(1),
                                                            simd<float, GCAP>(0.0f));
                simd<float, GCAP> lv = gather<float, GCAP>(base, moff + 32u, simd_mask<GCAP>(1),
                                                            simd<float, GCAP>(0.0f));
                mv.merge(simd<float, GCAP>(-3.4e+38f), dead);
                const float M = hmax<float, float, GCAP>(mv);
                simd<float, GCAP> w = exp(mv - M);
                w.merge(simd<float, GCAP>(0.0f), dead);
                simd<float, GCAP> wl = w * lv;
                const float den = reduce<float>(wl, std::plus<>());
                const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
                simd<float, DS> acc = 0.0f;
                for (int ci = 0; ci < nck; ci++) {
                    const float wc = w[ci];
                    simd<float, DS> pv = block_load<float, DS>(base + (size_t)ci * STRIDE + m * HD + ds * DS);
                    acc += pv * wc;
                }
                acc = acc * inv;
                if (dst_thd) {
                    // q4m_dec G3 (LAIATH_G3_ATTN_THD): the [H,T,D] f32 -> [T,H*D] bf16 transpose folded into the
                    // merge store; same RNE as laiath_f32_to_bf16_transpose_htd_to_thd (bitwise).
                    simd<uint32_t, DS> bits = acc.template bit_cast_view<uint32_t>();
                    simd<uint32_t, DS> rnd = (bits + (0x7FFFu + ((bits >> 16) & 1u))) >> 16;
                    simd<uint16_t, DS> hb = convert<uint16_t>(rnd);
                    block_store<uint16_t, DS>(dst_thd + ((size_t)sess * QLEN + m) * (HEADQ * HD) + qh * HD + ds * DS, hb);
                } else {
                    block_store<float, DS>(dst + ((size_t)qh * nT + (size_t)sess * QLEN + m) * HD + ds * DS, acc);
                }
            });
    });
    return 0;
}

#ifdef LAIATH_DSPINE_BC_NEGATIVE_CONTROL
// Split-KV column split: a non-divisor NSPLIT (3) must fail the NSPLIT static_assert.
template int submit_df2_draft_attn_skv<3>(
    sycl::queue&, const uint16_t*, float*, const uint16_t*, const uint16_t*,
    const uint16_t* const*, const uint16_t* const*, const int*, int, int, int, int, int, float,
    float*, int, int);
#endif

} // namespace

// =============================================================================
// FFI entry (S1/perf t276): split-KV DFlash2 draft attention. Arguments and
// contract as `laiath_esimd_df2_draft_attn_split` (same validation), plus:
//   - nsplit         : output-column split inside each chunk, 1, 2 or 4.
//   - kv_chunk_tiles : minimum 16-row ctx tiles per chunk, 1..128 (the chunk
//                      count is capped at 32 by growing the chunk).
// Output is deterministic and session-independent but NOT bit-identical to the
// unsplit kernels (summation order). Two launches on the active in-order queue.
// Returns 1 on an unsupported shape / argument or scratch allocation failure
// (nothing submitted).
// =============================================================================
// q4m_dec G3: one-shot bf16 [T, H*D] output for the NEXT laiath_esimd_df2_draft_attn_splitkv call (driver thread
// only; consumed and cleared by that call). Replaces the f32 [H,T,D] store + the separate transpose launch.
static uint16_t* g_df2s_thd_next = nullptr;
extern "C" LAIATH_LGRF_API void laiath_df2_attn_set_thd_out(uint16_t* p) { g_df2s_thd_next = p; }

extern "C" LAIATH_LGRF_API
int laiath_esimd_df2_draft_attn_splitkv(
    const uint16_t*         q_bf16,
    float*                  dst,
    const uint16_t*         k_blk,
    const uint16_t*         v_blk,
    int n_sessions, int seq_q, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    const uint16_t* const*  k_ctx_arr,
    const uint16_t* const*  v_ctx_arr,
    const int*              params_dev,
    int ctx_len_1, int win_start_1, int cache_base_1, int kv_head_stride_1,
    int nsplit, int kv_chunk_tiles)
{
    uint16_t* thd = g_df2s_thd_next; g_df2s_thd_next = nullptr;
    constexpr int DF2_WIN = 2048;
    if (!(head_dim == 128 && n_q_heads == 16 && n_kv_heads == 2 && seq_q == 8)) return 1;
    if (!(nsplit == 1 || nsplit == 2 || nsplit == 4)) return 1;
    if (kv_chunk_tiles < 1 || kv_chunk_tiles > 128) return 1;
    if (n_sessions < 1) return 1;
    if (q_bf16 == nullptr || dst == nullptr || k_blk == nullptr || v_blk == nullptr) return 1;
    if (k_ctx_arr == nullptr || v_ctx_arr == nullptr) return 1;
    int grid_c = DF2S_GCAP;
    if (n_sessions == 1) {
        if (cache_base_1 < 0 || win_start_1 < cache_base_1 || ctx_len_1 < win_start_1) return 1;
        if (kv_head_stride_1 <= 0) return 1;
        const int tight = (ctx_len_1 > DF2_WIN - 1) ? (ctx_len_1 - (DF2_WIN - 1)) : 0;
        if (win_start_1 > tight) return 1;
        const int tiles = (ctx_len_1 - win_start_1 + 15) / 16;
        grid_c = df2s_nck(tiles, df2s_tpe(tiles, kv_chunk_tiles));
    } else if (params_dev == nullptr) {
        return 1;
    }
    try {
        auto& queue = get_queue_gqa_nc();
        const size_t need = (size_t)n_sessions * DF2S_HEADQ * DF2S_GCAP * DF2S_STRIDE;
        if (df2s_ensure_scratch(queue, need) != 0) return 1;
        #define DF2_SKV_CASE(NS)                                                           \
            case NS: return submit_df2_draft_attn_skv<NS>(                                 \
                queue, q_bf16, dst, k_blk, v_blk, k_ctx_arr, v_ctx_arr, params_dev,        \
                n_sessions, ctx_len_1, win_start_1, cache_base_1, kv_head_stride_1, scale, \
                g_df2s_part, kv_chunk_tiles, grid_c, thd);
        switch (nsplit) {
            DF2_SKV_CASE(1) DF2_SKV_CASE(2) DF2_SKV_CASE(4)
            default: return 1;
        }
        #undef DF2_SKV_CASE
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-DF2-ATTN] df2_draft_attn_splitkv error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-DF2-ATTN] df2_draft_attn_splitkv error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-DF2-ATTN] df2_draft_attn_splitkv unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// FFI entry. ONE launch computes non-causal GQA attention for ALL `n_sessions`
// draft sessions. Drop-in-shaped replacement for the per-session
// `laiath_gqa_attention_noncausal` call at
// laiath-engine-base/src/model/drafts/dflash.rs:2104 — same GQA-pre-expanded
// K/V contract, same bf16-in/f32-out, same head-major [H, T, D] layouts, with
// a session axis added on q/dst (fixed stride) and on K/V (pointer arrays,
// because kv_len_win diverges per session).
//
// Contract:
//   - q_bf16 : [n_sessions, n_q_heads, seq_q, head_dim] bf16 (u16 bits).
//              Session stride = n_q_heads*seq_q*head_dim (batch-uniform).
//   - dst    : [n_sessions, n_q_heads, seq_q, head_dim] f32. Same stride.
//   - k_exp_arr / v_exp_arr : DEVICE arrays of `n_sessions` pointers; entry s
//              is that session's [n_q_heads, kv_len_win_s, head_dim] bf16
//              GQA-EXPANDED K/V (i.e. `round.k_exp` / `round.v_exp`, packed at
//              exactly kv_len_win_s rows per head).
//   - kv_len_win_arr : DEVICE array of `n_sessions` per-session valid lengths.
//              Read only when n_sessions >= 2.
//   - kv_len_win_single : host scalar used INSTEAD of the device array when
//              n_sessions == 1 (mirrors `attend_len_single` in
//              laiath_esimd_cascade_tail_phase1_nsess_lgrf).
//   - Sessions are INDEPENDENT: thread (s, qh) touches only session s's q/K/V
//              and writes only session s's dst rows. No SLM, no atomics, no
//              barriers -> the N-session batched result is BIT-IDENTICAL to N
//              sequential n_sessions=1 calls (the parity-test contract).
//   - returns 0 ok, 1 shape not in the dispatch table / invalid input,
//              -1/-2/-3 on exception. Caller falls back to the per-session
//              oneDNN path on any non-zero.
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_gqa_noncausal_nsess_lgrf(
    const uint16_t*         q_bf16,
    float*                  dst,
    int n_sessions, int seq_q, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    const uint16_t* const*  k_exp_arr,
    const uint16_t* const*  v_exp_arr,
    const int*              kv_len_win_arr,
    int                     kv_len_win_single)
{
    // DFlash2 draft shape only (dflash.block_count=5, head_count=32,
    // head_count_kv=8, key_length=128 — ADR-009 A5). Other shapes return 1 so
    // the caller keeps its existing per-session oneDNN path.
    if (head_dim != 128) return 1;
    if (n_q_heads != 32 || n_kv_heads != 8) return 1;
    if (seq_q < 1 || seq_q > 8) return 1;
    if (n_sessions < 1) return 1;
    if (q_bf16 == nullptr || dst == nullptr) return 1;
    if (k_exp_arr == nullptr || v_exp_arr == nullptr) return 1;
    if (n_sessions == 1) {
        // The device array is not read at N==1; the scalar must be valid.
        if (kv_len_win_single <= 0) return 1;
    } else {
        if (kv_len_win_arr == nullptr) return 1;
    }

    try {
        auto& queue = get_queue_gqa_nc();
        int rc = 1;
        // Only QLEN is a compile-time axis (n_sessions is runtime). QLEN 1..8
        // covers every DFlash2 draft width (block_size=8 => width 8; shorter
        // widths occur on the final partial draft block).
        #define DISPATCH_GQA_NC(QLEN)                                                 \
            if (rc == 1 && seq_q == (QLEN)) {                                         \
                rc = submit_gqa_noncausal_nsess_dpas<128, 32, (QLEN)>(                \
                    queue, q_bf16, dst, k_exp_arr, v_exp_arr, kv_len_win_arr,         \
                    n_sessions, kv_len_win_single, scale);                            \
            }
        DISPATCH_GQA_NC(1) DISPATCH_GQA_NC(2) DISPATCH_GQA_NC(3) DISPATCH_GQA_NC(4)
        DISPATCH_GQA_NC(5) DISPATCH_GQA_NC(6) DISPATCH_GQA_NC(7) DISPATCH_GQA_NC(8)
        #undef DISPATCH_GQA_NC
        return rc;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-GQA-NC] gqa_noncausal_nsess error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-GQA-NC] gqa_noncausal_nsess error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-GQA-NC] gqa_noncausal_nsess unknown foreign exception\n");
        return -3;
    }
}
