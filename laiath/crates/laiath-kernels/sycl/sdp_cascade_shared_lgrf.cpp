// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Cascade shared-prefix multi-session decode SDP — DPAS, doubleGRF (LGRF).
//
// THE 3-session MTP cascade win. N concurrent sessions share the SAME paged KV
// prefix [0..S) (radix-deduped → identical block_table for the shared range).
// The per-session decode SDP (sdp_decode_multiq_v2_lgrf.cpp) reads the full
// ~98K KV once PER SESSION → the shared prefix is read N× redundantly.
//
// This kernel reads each shared-prefix KV token ONCE and reuses it across ALL
// N × QLEN × (headQ/headKv) pooled query rows for a kv-head, computing QK^T and
// P·V on the XMX DPAS matrix engine (bf16 in, fp32 accumulate). It emits
// un-normalized online-softmax partials (out/max/lse) into per-session slots of
// the SAME part_out/part_max/part_lse layout that submit_multiq_phase2_lgrf
// consumes — so the existing phase2 LSE merge is reused verbatim. The divergent
// tail [S..pos_i) of each session is handled by the existing per-session decode
// kernel writing partials into later chunk slots; phase2 then merges
// {shared partials} ∪ {tail partials} per session.
//
// WHY DPAS (not the prior SIMD pooled kernel): device microbench showed the
// SIMD reduce-based QK is ALU/latency-bound (verify phase1 ~35 GB/s of 520), so
// reading the shared KV once gives 2.98× less traffic but ~1.0× wall-clock —
// the dedup does not convert. DPAS collapses the per-token serial reduce into a
// matrix-engine GEMM, making the kernel bandwidth-sensitive; only THEN does the
// read-once dedup convert to wall-clock. Measured on Arc B390 (bmg), S=98304,
// one FA layer: SIMD 3× = 17.5 ms → DPAS cascade once = 2.85 ms (6.1×) at
// verify (m=3, 72 pooled Q); 6.9 ms → 2.19 ms (3.2×) at draft (m=1, 24).
//
// CORRECTNESS: bf16 DPAS QK is bit-exact vs the per-session fp32 reduce on K
// (both accumulate bf16 products in fp32). Q is converted f32→bf16 at load
// (the per-session kernel keeps Q in f32), so QK scores differ only by the Q
// bf16 rounding (~1e-3 rel). Validated in _cascade_ult/cascade_dpas.cpp against
// an fp32 CPU reference (bf16-rounded Q): max_diff ≤ 2e-5 over verify/draft,
// N∈{2,3}, multiple CS, small-S edge. The E2E accept gate (argmax-identity)
// must confirm the Q bf16-rounding does not perturb spec-decode accept.
//
// PAGED V/K: DPAS tiles are 16 KV tokens wide. page_size MUST be 64 (a multiple
// of 16) so a 16-token tile never straddles a page → contiguous pool rows
// within a tile. block_table advances every page_size/16 = 4 tiles.
//
// Layout / dispatch: grid (chunk_idx, kv_head, m_tile). One thread owns 8
// pooled-M rows (one DPAS M-tile) over one chunk — live state ≈ Q 8×256 bf16
// (4 KB) + O 8×256 f32 (8 KB) + accumulators, fits doubleGRF (~16 KB).
// POOL_AXIS = N * QLEN * (HEADQ/HEADKV); m-tiles = POOL_AXIS/8.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

// Inkling2 hd128 GQA-3 split-KV decode math, reused bit for bit by
// laiath_sdp_cascade_relbias_sink_paged_hd128 at the end of this file.
#include "sdp_hd128_relbias_sink_decode.h"

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

namespace esimd = sycl::ext::intel::esimd;
namespace xmem  = sycl::ext::intel::experimental::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using bf16 = sycl::ext::oneapi::bfloat16;

// Upper seq_q of the runtime-QLEN (24,4) tail phase1 / nsess phase2 merge
// (S3 KD: DSpine verify width <= 16; 32 leaves headroom).
#ifndef LAIATH_CASCADE_QLEN_RT_MAX
#define LAIATH_CASCADE_QLEN_RT_MAX 32
#endif

// ===========================================================================
// lsc_load_2d HW-VNNI K/V load bisect switches (WL-11 e2e debug). 0 = baseline
// gather/block_load (the e2e-HEALTHY path). 1 = 2D-VNNI (the perf win, under
// e2e debug). Flip via these defaults (plain engine rebuild) OR override with
// -D at compile time.
//
//   CASCADE_2D_SHARED_QK / _SHARED_PV : the big win (submit_cascade_dpas_phase1,
//                                       ~5.4ms/round).
//   CASCADE_2D_TAIL_QK   / _TAIL_PV   : per-session tail (~0.12ms, negligible).
//   CASCADE_2D_CACHE                  : 2D-load L1 cache hint. Hypothesis B —
//       the FA KV pool is live-written by kv_write each decode step, then read
//       by this verify kernel; if the 2D cached load returns a STALE L1 line
//       (where the baseline gather/block_load was coherent), verify sees wrong
//       KV → early-EOS. 0=cached, 1=uncached, 2=streaming.
//
// CURRENT STATE = BISECT STEP 1: shared-prefix kernel ON (QK+PV), tail OFF.
//   e2e healthy  -> the corruptor is the TAIL kernel; ship the shared win alone
//                   (set _SHARED_*=1, _TAIL_*=0 permanently).
//   e2e broken   -> the corruptor is the shared kernel; go to STEP 2:
//                     2a) _SHARED_QK=1 _SHARED_PV=0  (QK only)
//                     2b) _SHARED_QK=0 _SHARED_PV=1  (PV only)
//                   whichever breaks localizes the hunk. Then try CASCADE_2D_CACHE=1
//                   on the broken hunk (coherence hypothesis) before redesigning.
// ===========================================================================
// SHIP STATE (post WL-11-120k8k correctness fix — PERF-PRESERVING 2D):
//   shared QK = 2D TRANSPOSED-u32 load (CASCADE_2D_SHARED_QK 1, NEW construction).
//     The OLD construction (Transformed=true VNNI on a token-row/hd-col surface)
//     was EMPIRICALLY CONFIRMED to corrupt WL-11-120k8k (### Meeting echo loop,
//     grounding=0; LAIATH_CASCADE_SDP=0 restored it). Root cause: VNNI packs the
//     surface ROWS as the K-pair axis and COLS as the N axis, so on a
//     token-major pool it produced b[kp*16+n]={K[tok 2kp,hd],K[tok 2kp+1,hd]}
//     (TWO KV TOKENS packed, head_dim on the inner-16 lane) — the TRANSPOSE of
//     the QK DPAS B-operand {K[n,k],K[n,k+1]} (same token, adjacent head_dim,
//     token on the inner-16 lane). The NEW construction instead uses a
//     Transposed=true u32 2D block load over a (token-row × hd-pair-col) surface:
//     the transpose swaps the (token, hd-pair) axes so the register lands as
//     b_u32[d2*16+n]={K[n,2*(kt*8+d2)],K[n,2*(kt*8+d2)+1]} = EXACTLY the VNNI
//     B-operand, no in-register repair. This is the canonical S-102 Pattern-2-
//     via-u32 (lines 116-134); u32 transpose max width=8 = 16 head_dim is within
//     the HW limit (the abandoned hd256 S_VNNI attempt failed on fp16-transpose
//     max-width=4 + a transposed OUTPUT store — neither applies here: u32
//     transpose + row-major O store). It is a TRUE 2D coalesced block load (one
//     HW message per kt, same byte traffic as the broken VNNI path) feeding a
//     CORRECT B-operand → keeps the QK 2D perf win AND the gather numerics.
//   shared PV = 2D-VNNI (CASCADE_2D_SHARED_PV 1) — numerically clean (the kv-token
//     IS the P·V contraction axis, so packing adjacent kv-tokens is the correct
//     B_T orientation); bit-matches the gather V reference. UNCHANGED, kept.
//   tail QK = gather, tail PV = 2D-VNNI (unchanged — the tail's broken-VNNI QK
//     stays on gather; porting the transposed-u32 fix there is a separate follow-
//     up, and the tail is ~0.12-0.5ms so it is not on the critical path).
// Override any of these with -D at build time for further bisect.
#ifndef CASCADE_2D_SHARED_QK
#define CASCADE_2D_SHARED_QK 1   // 2D transposed-u32 K load (correct B-operand + 2D perf)
#endif
#ifndef CASCADE_2D_SHARED_PV
#define CASCADE_2D_SHARED_PV 1
#endif
// TAIL BISECT RESULT (prod_validate.cpp, B390 PTL, doubleGRF, SELFCHECK on):
// The tail's two 2D-VNNI loads were bisected separately (QK vs PV) against the
// gather baseline + the on-device S(QK) selfcheck and the divergent-3-session
// CPU-scatter reference:
//   QK 2D=0 PV 2D=0 (full gather)  : SELFCHECK clean, max_diff 1e-5, tail 0.54ms
//   QK 2D=0 PV 2D=1 (PV only)      : SELFCHECK clean, max_diff BIT-IDENTICAL to
//                                    gather on every tail incl. short tail=40/64
//                                    (0.000035/0.000026), tail 0.26ms = 2.05× ↑
//   QK 2D=1 PV 2D=0 (QK only)      : SELFCHECK FIRED — S diverges 0.05-0.10 at the
//                                    first tile (real K-as-DPAS-B layout mismatch,
//                                    NOT 1e-5 rounding); this is the e2e corruptor
//   QK 2D=1 PV 2D=1 (full 2D)      : SELFCHECK FIRED (same QK divergence), 0.27ms
// CONCLUSION: the QK 2D-VNNI K layout is the corruptor (its drift averages out in
// the long shared prefix but NOT on short tails → accept 0.68); the PV 2D-VNNI is
// numerically clean. So SHIP PV-2D + keep QK on gather: full speed win on the V
// load (the bigger BW cost) with the exact gather numerics. Override with -D to
// re-bisect.
#ifndef CASCADE_2D_TAIL_QK
#define CASCADE_2D_TAIL_QK 0   // gather — QK 2D is the accuracy corruptor (do NOT enable)
#endif
#ifndef CASCADE_2D_TAIL_PV
#define CASCADE_2D_TAIL_PV 1   // 2D-VNNI — proven clean + 2.05× tail speedup
#endif
#ifndef CASCADE_2D_CACHE
#define CASCADE_2D_CACHE 0
#endif
// SELF-CHECK (residual-tail-bug hunt): when 1, the tail kernel computes BOTH the
// 2D-VNNI and the gather b_tile for QK and V, diffs them element-wise on-device,
// and on the FIRST global divergence > 1e-2 (atomic claim) records the coordinate
// into a debug buffer the engine reads after the round. Requires
// laiath_cascade_selfcheck_init(ptr,words) to register the buffer. Off in ship.
#ifndef CASCADE_2D_TAIL_SELFCHECK
#define CASCADE_2D_TAIL_SELFCHECK 0
#endif

// P·V padding-row mask (see zero_vnni_pad_rows). 1 = ship (mask ON). 0 = the
// NEGATIVE CONTROL for the poisoned-pool ULT: rebuild with
// -D CASCADE_PV_PAD_MASK=0 and that test MUST go red, proving it has teeth.
// Do NOT ship 0 — it restores the 0 * NaN over-read.
#ifndef CASCADE_PV_PAD_MASK
#define CASCADE_PV_PAD_MASK 1
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

// SELF-CHECK debug buffer (registered by the engine via the additive FFI below;
// existing FFI signatures are UNCHANGED). Layout (int32 words), all 0 initially:
//   [0]  = claim flag (atomic CAS 0->1; only the FIRST diverging tile records)
//   [1]  = stage (1=QK b_tile, 2=V b_tile)
//   [2]  = sess
//   [3]  = chunk_idx
//   [4]  = ti (tile within chunk)
//   [5]  = tile_in_page
//   [6]  = kvh
//   [7]  = mt (m-tile)
//   [8]  = slice (kt for QK, ot for V)
//   [9]  = elem index within the 256-elem b_tile (kpair*16+n)
//   [10] = gather value bits (bf16 in low 16)
//   [11] = 2d value bits
//   [12] = cur_blk
//   [13] = off (absolute kv logical offset of tile)
static int32_t* g_selfcheck_buf = nullptr;   // device USM int32, >=16 words
static int      g_selfcheck_words = 0;

static sycl::queue& get_queue_cascade() {
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[CASCADE] FATAL: main DLL active queue is null\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

namespace {

using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
namespace xe = sycl::ext::intel::experimental::esimd;

// Cache hint for the 2D-VNNI load. SHARED prefix is read-only this round
// (radix-hit committed range) → cached is correct + fastest. The TAIL reads the
// M freshly-written tokens ([pos,pos+M) ⊂ [S,attend)) — a cached 2D load can
// return a STALE L1 line for those just-written positions where the baseline
// gather/block_load was coherent → corrupt tail attention (the e2e early-EOS).
// So the tail defaults to UNCACHED L1 (coherent fresh read). CASCADE_2D_CACHE
// overrides the SHARED hint only (debug): 0=cached,1=uncached,2=streaming.
#if CASCADE_2D_CACHE == 1
static constexpr xe::cache_hint CASC_2D_L1 = xe::cache_hint::uncached;
#elif CASCADE_2D_CACHE == 2
static constexpr xe::cache_hint CASC_2D_L1 = xe::cache_hint::streaming;
#else
static constexpr xe::cache_hint CASC_2D_L1 = xe::cache_hint::cached;
#endif
// Tail 2D L1 hint — uncached by default for write-then-read coherence.
#ifndef CASCADE_2D_TAIL_CACHE
#define CASCADE_2D_TAIL_CACHE 1
#endif
#if CASCADE_2D_TAIL_CACHE == 0
static constexpr xe::cache_hint CASC_2D_TAIL_L1 = xe::cache_hint::cached;
#elif CASCADE_2D_TAIL_CACHE == 2
static constexpr xe::cache_hint CASC_2D_TAIL_L1 = xe::cache_hint::streaming;
#else
static constexpr xe::cache_hint CASC_2D_TAIL_L1 = xe::cache_hint::uncached;
#endif

// ---------------------------------------------------------------------------
// Zero the PADDING kv rows of a VNNI-packed [16 kv x 16 hd] bf16 P·V B-operand.
//
// The DPAS P·V tile always loads 16 kv rows, so the LAST tile of an attended
// range also covers rows past attend_len. Those columns' softmax weight is
// already exactly 0 (S is set to -3.4e38, exp underflows to +0) — but DPAS
// still LOADS and MULTIPLIES the V rows, and 0 * NaN = NaN, which contaminates
// EVERY head_dim of EVERY query row in the tile (unlike the QK side, where a
// non-finite K only lands in column n and is then overwritten by the S mask).
// Whether the pool rows under those padding tokens hold a non-finite bf16
// pattern is a property of the pool allocator, not of this kernel, so mask the
// V rows here — the same way S is explicitly masked — instead of relying on the
// pool being pre-zeroed. Numerically inert for finite V (0 * finite == 0 either
// way), and a strict no-op when the pool is zero-filled.
//
// VNNI layout: u32 lane (kp*16+n) packs {V[2kp,n] in the LOW half, V[2kp+1,n]
// in the HIGH half} — the same packing the gather path builds explicitly below
// (`packed = a0 | (a1 << 16)`). So a kv row is zeroed by clearing one half-word
// of the 16 u32 lanes at select<16,1>(kp*16).
// ---------------------------------------------------------------------------
ESIMD_INLINE void zero_vnni_pad_rows(simd<bf16, 16 * 16>& vb, int tile_valid) {
#if !CASCADE_PV_PAD_MASK
    (void)vb; (void)tile_valid; return;   // negative control only — see the switch
#else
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
#endif
}

// ===========================================================================
// DPAS cascade shared phase1. One thread = one (chunk, kv_head, m_tile of 8 M).
// NON-CAUSAL over [0..attend_len) (shared prefix fully visible to every row).
//   N_T          : pooled sessions
//   HD_T         : head_dim (256)
//   HEADQ_T/HEADKV_T : 16 / 2  (qpk = 8)
//   QLEN_T       : tokens per session (verify M=3, draft M=1)
//   CHUNK_SIZE_T : tokens per chunk (= part_* chunk-slot granularity), mult of 16
// part_* are per-session-partitioned: session s writes at s*sess_stride.
// ===========================================================================
template<int N_T, int HD_T, int HEADQ_T, int HEADKV_T, int QLEN_T, int CHUNK_SIZE_T>
int submit_cascade_dpas_phase1(
    sycl::queue& queue,
    const float*    q,            // pooled Q f32: session s at q + s*QLEN*HEADQ*HD
    const uint16_t* kv_pool_k,    // pool base for this layer slice (bf16)
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,  // SHARED logical page → pool block_id
    int             page_size,    // MUST be 64
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int attend_len,
    int chunk_num,
    float scale)
{
    constexpr int HD=HD_T, HEADQ=HEADQ_T, HEADKV=HEADKV_T, QLEN=QLEN_T;
    static_assert(HEADQ % HEADKV == 0, "headQ must be multiple of headKv");
    constexpr int qpk = HEADQ / HEADKV;
    static_assert(qpk >= 1 && qpk <= 8, "qpk must fit a single DPAS RepeatCount");
    constexpr int MTILE = qpk;             // M-tile size = DPAS RepeatCount (was hardcoded 8)
    constexpr int POOL_AXIS = N_T * QLEN * qpk;
    static_assert(POOL_AXIS % MTILE == 0, "MTILE must divide POOL_AXIS");
    static_assert(CHUNK_SIZE_T % 16 == 0, "chunk_size must be a multiple of 16 (DPAS tile)");
    constexpr int MT = POOL_AXIS / MTILE;
    constexpr int KS = HD / 16;            // QK k-slices (16 bf16 each)
    constexpr int qlen_qpk = QLEN * qpk;
    constexpr int qss = QLEN * HEADQ * HD;
    constexpr int TILES_PER_PAGE = 64 / 16; // page_size==64 → 4 tiles/page

    sycl::range<3> GlobalRange(1, (size_t)chunk_num, (size_t)(HEADKV * MT));
    sycl::range<3> LocalRange(1, 1, 1);

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                slm_init(16);
                int chunk_idx = (int)ndi.get_group(1);
                int g2        = (int)ndi.get_group(2);
                int kvh       = g2 / MT;
                int mt        = g2 % MT;     // which MTILE-row M-tile
                int m_base    = mt * MTILE;  // pooled axis of first row in tile
                uint32_t off  = (uint32_t)(chunk_idx * CHUNK_SIZE_T);

                // hoist Q for the MTILE rows of this m-tile: qt[kt] = a_tile[m*16+k]
                // (f32→bf16 convert on assign — matches the per-session kernel's
                // K/V numerical order; Q rounds to bf16 for DPAS, see header).
                simd<bf16, MTILE*16> qt[KS];
                #pragma unroll
                for (int kt = 0; kt < KS; kt++) {
                    simd<bf16, MTILE*16> a;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        int ax = m_base + m;
                        int s = ax / qlen_qpk; int rem = ax % qlen_qpk;
                        int qi = rem / qpk; int ql = rem % qpk;
                        int qh = kvh * qpk + ql;
                        const float* qp = q + (size_t)s * qss
                                          + ((size_t)qi * HEADQ + qh) * HD + kt * 16;
                        simd<float, 16> raw = block_load<float, 16>(qp);
                        a.template select<16, 1>(m * 16) = raw;
                    }
                    qt[kt] = a;
                }

                int valid_t = CHUNK_SIZE_T;
                { int te = attend_len - (int)off; if (te < valid_t) valid_t = te > 0 ? te : 0; }
                int n_tiles = (valid_t + 15) / 16;

                simd<float, MTILE> rmax = -3.4e+38f, rsum = 0.0f;
                simd<float, MTILE*HD> O = 0.0f;

                // paged tile-granular cursor.
                int p0 = (int)off / page_size;
                int tile_in_page = ((int)off % page_size) / 16;
                int32_t cur_blk = block_table[p0];
                int next_page = p0 + 1;
                int32_t next_blk = block_table[next_page];

                const int row_stride = HEADKV * HD; // bf16 elems between kv tokens

                for (int ti = 0; ti < n_tiles; ti++) {
                    size_t base_row = (size_t)cur_blk * page_size + (size_t)tile_in_page * 16;
                    const uint16_t* kbase = kv_pool_k + (base_row * HEADKV + kvh) * HD;
                    const uint16_t* vbase = kv_pool_v + (base_row * HEADKV + kvh) * HD;

                    // ---- QK: S[Mm,16n] = Q[Mm,HD]·K[16n,HD]^T ----
                    simd<float, MTILE*16> sacc = 0.0f;
#if CASCADE_2D_SHARED_QK
                    {
                        // 2D TRANSPOSED-u32 K load (correct QK B-operand, keeps 2D perf).
                        // View the page block as u32: surface row = KV token (pitch =
                        // one token's K data = HEADKV*HD bf16 = HEADKV*HD/2 u32), surface
                        // col = head-dim PAIR (d2 = hd/2). A Transposed=true u32 block
                        // load of an [H=16 token rows × W=8 hd-pair cols] tile swaps the
                        // (token, hd-pair) axes → register lands as
                        //   b_u32[d2*16 + n] = Ku32[token n][kt*8 + d2]
                        //                    = { K[n, kt*16 + 2*d2], K[n, kt*16 + 2*d2+1] }
                        // which IS the DPAS VNNI B-operand (token on the inner-16 lane,
                        // adjacent head_dim packed) — no in-register repair. (Contrast the
                        // OLD Transformed=true VNNI path, which packed two KV TOKENS and
                        // put head_dim on the inner lane = transposed = the WL-11 bug.)
                        const uint32_t* k_blk_u32 = reinterpret_cast<const uint32_t*>(
                            kv_pool_k + (size_t)cur_blk * page_size * HEADKV * HD);
                        const uint32_t pitch_b = (uint32_t)(HEADKV * HD * (int)sizeof(uint16_t)) - 1u; // bytes-1
                        const uint32_t surf_w_b = pitch_b;                       // surface width  (bytes-1)
                        const uint32_t surf_h_r = (uint32_t)page_size - 1u;      // surface height (token rows-1)
                        xe::config_2d_mem_access<uint32_t, 8, 16, 1> kpay(
                            const_cast<uint32_t*>(k_blk_u32), surf_w_b, surf_h_r, pitch_b,
                            (int)((kvh * HD) / 2), (int)(tile_in_page * 16));
                        #pragma unroll
                        for (int kt = 0; kt < KS; kt++) {
                            kpay.set_x((int)((kvh * HD + kt * 16) / 2));   // x in u32 elements
                            auto ku32 = xe::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
                                CASC_2D_L1, xe::cache_hint::cached>(kpay);
                            simd<bf16, 16*16> b; b.template bit_cast_view<uint32_t>() = ku32;
                            sacc = dpas<8, MTILE, float, float, bf16, bf16>(sacc, b, qt[kt]);
                        }
                    }
#else
                    #pragma unroll
                    for (int kt = 0; kt < KS; kt++) {
                        // b_tile = K[16 n-tokens, 16 k] VNNI via gather u32/8 (n-lanes).
                        const uint32_t* ku = reinterpret_cast<const uint32_t*>(kbase);
                        simd<uint32_t, 16> boff;
                        #pragma unroll
                        for (int n = 0; n < 16; n++)
                            boff[n] = (uint32_t)(((size_t)n * row_stride + kt * 16) / 2) * 4u;
                        simd<bf16, 16*16> b;
                        b.template bit_cast_view<uint32_t>() =
                            xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32,
                                xe::cache_hint::cached, xe::cache_hint::cached, 16, uint32_t>(ku, boff);
                        sacc = dpas<8, MTILE, float, float, bf16, bf16>(sacc, b, qt[kt]);
                    }
#endif
                    simd<float, MTILE*16> S = sacc * scale;
                    // mask the tail of the LAST partial tile
                    int tile_valid = valid_t - ti * 16; if (tile_valid > 16) tile_valid = 16;
                    if (tile_valid < 16) {
                        #pragma unroll
                        for (int m = 0; m < MTILE; m++)
                            for (int n = tile_valid; n < 16; n++) S[m * 16 + n] = -3.4e+38f;
                    }

                    // ---- online softmax over these 16 cols (non-causal) ----
                    simd<float, MTILE> tmax;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<float, 16> r = S.template select<16, 1>(m * 16);
                        tmax[m] = hmax<float, float, 16>(r);
                    }
                    simd<float, MTILE> new_max = max(rmax, tmax);
                    simd<float, MTILE> corr = exp(rmax - new_max);
                    simd<float, MTILE*16> P;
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

                    // ---- P·V: O[Mm,HD] += P[Mm,16kv]·V[16kv,HD] ----
                    simd<bf16, MTILE*16> Pb;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<float, 16> pf = P.template select<16, 1>(m * 16);
                        Pb.template select<16, 1>(m * 16) = pf;
                    }
#if CASCADE_2D_SHARED_PV
                    {
                        const uint32_t full_w = (uint32_t)(HEADKV * HD * (int)sizeof(uint16_t)) - 1u;
                        const uint16_t* v_blk = kv_pool_v + (size_t)cur_blk * page_size * HEADKV * HD;
                        xe::config_2d_mem_access<uint16_t, 16, 16, 1> vpay(
                            const_cast<uint16_t*>(v_blk), full_w, (uint32_t)page_size - 1u, full_w,
                            0, (int)(tile_in_page * 16));
                        #pragma unroll
                        for (int ot = 0; ot < HD / 16; ot++) {
                            vpay.set_x(kvh * HD + ot * 16);
                            auto vu16 = xe::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
                                CASC_2D_L1, xe::cache_hint::cached>(vpay);
                            simd<bf16, 16*16> vb; vb.template bit_cast_view<uint16_t>() = vu16;
                            zero_vnni_pad_rows(vb, tile_valid);
                            simd<float, MTILE*16> oacc = 0.0f;
                            oacc = dpas<8, MTILE, float, float, bf16, bf16>(oacc, vb, Pb);
                            #pragma unroll
                            for (int m = 0; m < MTILE; m++)
                                O.template select<16, 1>(m * HD + ot * 16) =
                                    O.template select<16, 1>(m * HD + ot * 16)
                                    + oacc.template select<16, 1>(m * 16);
                        }
                    }
#else
                    #pragma unroll
                    for (int ot = 0; ot < HD / 16; ot++) {
                        // b_tile = V[16 kv, 16 hd] VNNI: vb[kp*16+n] (u32) =
                        //   { V[kv=2kp, hd=ot*16+n], V[kv=2kp+1, hd=ot*16+n] }.
                        // The two packed are adjacent in kv (stride row_stride),
                        // not in memory → assemble per kv-pair from two block_loads.
                        simd<bf16, 16*16> vb;
                        #pragma unroll
                        for (int kp = 0; kp < 8; kp++) {
                            const uint16_t* r0 = vbase + (size_t)(2*kp) * row_stride + ot * 16;
                            const uint16_t* r1 = vbase + (size_t)(2*kp+1) * row_stride + ot * 16;
                            simd<uint16_t, 16> a0 = block_load<uint16_t, 16>(r0);
                            simd<uint16_t, 16> a1 = block_load<uint16_t, 16>(r1);
                            simd<uint32_t, 16> packed =
                                simd<uint32_t, 16>(a0) | (simd<uint32_t, 16>(a1) << 16);
                            vb.template bit_cast_view<uint32_t>().template select<16, 1>(kp * 16) = packed;
                        }
                        zero_vnni_pad_rows(vb, tile_valid);
                        simd<float, MTILE*16> oacc = 0.0f;
                        oacc = dpas<8, MTILE, float, float, bf16, bf16>(oacc, vb, Pb);
                        #pragma unroll
                        for (int m = 0; m < MTILE; m++)
                            O.template select<16, 1>(m * HD + ot * 16) =
                                O.template select<16, 1>(m * HD + ot * 16)
                                + oacc.template select<16, 1>(m * 16);
                    }
#endif

                    tile_in_page++;
                    if (tile_in_page >= TILES_PER_PAGE) {
                        tile_in_page = 0; cur_blk = next_blk; next_page++;
                        next_blk = block_table[next_page];
                    }
                }

                // ---- emit per-row partials into the per-session part region ----
                #pragma unroll
                for (int m = 0; m < MTILE; m++) {
                    int ax = m_base + m;
                    int s = ax / qlen_qpk; int rem = ax % qlen_qpk;
                    int qi = rem / qpk; int ql = rem % qpk;
                    int qh = kvh * qpk + ql;
                    const int pi = s * part_session_stride
                                 + (chunk_idx * QLEN + qi) * HEADQ + qh;
                    part_max[pi] = rmax[m];
                    part_lse[pi] = rsum[m];
                    float* po = part_out + (size_t)pi * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        block_store<float, 64>(po + c * 64, O.template select<64, 1>(m * HD + c * 64));
                }
            });
    });
    return 0;
}

// Per-session phase2 LSE merge over chunk_num chunks. IDENTICAL math to
// submit_multiq_phase2_lgrf in sdp_decode_multiq_v2_lgrf.cpp — re-expressed here
// so the cascade DLL is self-contained. Merges {shared partials} ∪ {tail
// partials} that the caller laid out contiguously in [0..chunk_num) per session.
template<int QLEN_T, int HD_T = 256>
void submit_cascade_phase2(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    float* dst, int n_q_heads, int chunk_num)
{
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>(n_q_heads * QLEN_T),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
                constexpr int QLEN = QLEN_T;
                const int tid = (int)idx[0];
                const int qi  = tid / n_q_heads;
                const int qh  = tid % n_q_heads;
                float gmax = -3.4e+38f;
                for (int c = 0; c < chunk_num; c++) {
                    float m = part_max[(c * QLEN + qi) * n_q_heads + qh];
                    if (m > gmax) gmax = m;
                }
                simd<float, HD> out_acc = 0.0f;
                float sum_acc = 0.0f;
                for (int c = 0; c < chunk_num; c++) {
                    const int pi = (c * QLEN + qi) * n_q_heads + qh;
                    float cm = part_max[pi];
                    float cl = part_lse[pi];
                    float w  = sycl::exp(cm - gmax);
                    sum_acc += cl * w;
                    const float* po = part_out + (size_t)pi * HD;
                    simd<float, HD> pv;
                    #pragma unroll
                    for (int cc = 0; cc < HD / 64; cc++)
                        pv.template select<64, 1>(cc * 64) = block_load<float, 64>(po + cc * 64);
                    out_acc = out_acc + pv * w;
                }
                float inv = (sum_acc > 0.0f) ? (1.0f / sum_acc) : 0.0f;
                out_acc = out_acc * inv;
                float* dp = dst + ((size_t)qi * n_q_heads + qh) * HD;
                #pragma unroll
                for (int c = 0; c < HD / 64; c++)
                    block_store<float, 64>(dp + c * 64, out_acc.template select<64, 1>(c * 64));
            });
    });
}

// N-session phase2 LSE merge in ONE launch (S3 KD). Per (session, qi, qh) the
// math is the loop of `submit_cascade_phase2` above, unchanged (same max pass,
// same exp weights, same accumulation order over c = 0..chunk_num); only the
// session axis moves from a host loop into the grid, and seq_q is a runtime
// value (it enters index math only). Session s reads its part_* region at
// s * part_session_stride (slots) and its chunk count chunk_base +
// chunk_nums_dev[s]; it writes dst + s*seq_q*n_q_heads*HD.
template<int HD_T = 256>
void submit_cascade_phase2_nsess(
    sycl::queue& queue,
    const float* part_out, const float* part_max, const float* part_lse,
    int part_session_stride,
    float* dst, int n_sessions, int seq_q, int n_q_heads,
    int chunk_base, const int* chunk_nums_dev)
{
    const int per_sess = n_q_heads * seq_q;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>((size_t)n_sessions * per_sess),
            [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
                const int gid  = (int)idx[0];
                const int sess = gid / per_sess;
                const int tid  = gid % per_sess;
                const int qi   = tid / n_q_heads;
                const int qh   = tid % n_q_heads;
                const int chunk_num = chunk_base + chunk_nums_dev[sess];
                const size_t pb = (size_t)sess * (size_t)part_session_stride;
                const float* pmax = part_max + pb;
                const float* plse = part_lse + pb;
                const float* pout = part_out + pb * HD;
                float gmax = -3.4e+38f;
                for (int c = 0; c < chunk_num; c++) {
                    float m = pmax[(c * seq_q + qi) * n_q_heads + qh];
                    if (m > gmax) gmax = m;
                }
                simd<float, HD> out_acc = 0.0f;
                float sum_acc = 0.0f;
                for (int c = 0; c < chunk_num; c++) {
                    const int pi = (c * seq_q + qi) * n_q_heads + qh;
                    float cm = pmax[pi];
                    float cl = plse[pi];
                    float w  = sycl::exp(cm - gmax);
                    sum_acc += cl * w;
                    const float* po = pout + (size_t)pi * HD;
                    simd<float, HD> pv;
                    #pragma unroll
                    for (int cc = 0; cc < HD / 64; cc++)
                        pv.template select<64, 1>(cc * 64) = block_load<float, 64>(po + cc * 64);
                    out_acc = out_acc + pv * w;
                }
                float inv = (sum_acc > 0.0f) ? (1.0f / sum_acc) : 0.0f;
                out_acc = out_acc * inv;
                float* dp = dst + (size_t)sess * per_sess * HD + ((size_t)qi * n_q_heads + qh) * HD;
                #pragma unroll
                for (int c = 0; c < HD / 64; c++)
                    block_store<float, 64>(dp + c * 64, out_acc.template select<64, 1>(c * 64));
            });
    });
}

// ===========================================================================
// N-SESSION-BATCHED tail phase1. ONE launch handles all N sessions' divergent
// causal tails [S..pos_s+m) for a layer (was N separate per-session tail
// launches → latency/launch-bound at ~4K tail tokens). Per-session causal
// multiq over [kv_start..attend_len) with partials at chunk_base; the session index s = group(0) selects that
// session's q / block_table / kv pool / attend_len / part_* slot. Per-session
// chunk_num varies (tail length differs) → grid uses max_chunk_num and a
// work-item with chunk_idx >= that session's chunk_num computes valid_t=0
// (writes a -inf/0 partial that phase2 ignores via the gmax/weight path; but
// to be safe we SKIP the part write for empty chunks so phase2's chunk_num[s]
// (= chunk_base + chunk_num_tail_s) bound never reads an out-of-range slot).
//   q:            pooled Q f32, session s at q + s*qss (qss = QLEN*HEADQ*HD)
//   kv_pool_k/v:  array[N] of per-session pool base (bf16) for this layer slice
//   block_tables: array[N] of per-session block_table (logical page→pool block)
//   attend_lens:  array[N] of pos_s + QLEN
//   chunk_nums:   array[N] of chunk_num_tail for session s
//   part_*:       session s writes at s*part_session_stride (+ chunk_base offset)
// ===========================================================================
template<int HD_T, int HEADQ_T, int HEADKV_T, int QLEN_T, int Q_HEAD_PER_T, int CHUNK_SIZE_T>
int submit_tail_phase1_nsess(
    sycl::queue& queue,
    const float*            q,
    const uint16_t* const*  kv_pool_k_arr,
    const uint16_t* const*  kv_pool_v_arr,
    const int32_t*  const*  block_table_arr,
    int             page_size,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int             n_sessions,
    int             kv_start,
    const int*      attend_lens_dev,
    const int*      chunk_nums_dev,
    int             chunk_base,
    int             max_chunk_num,
    float           scale)
{
    static_assert(HEADQ_T % HEADKV_T == 0, "headQ must be multiple of headKv");
    constexpr int qpk = HEADQ_T / HEADKV_T;
    constexpr int Q_AXIS = QLEN_T * qpk;
    static_assert(Q_AXIS % Q_HEAD_PER_T == 0, "Q_HEAD_PER_T must divide Q_AXIS");
    constexpr int agpg = Q_AXIS / Q_HEAD_PER_T;
    constexpr int qss = QLEN_T * HEADQ_T * HD_T;

    sycl::range<3> GlobalRange((size_t)(n_sessions * max_chunk_num), 1, (size_t)(HEADKV_T * agpg));
    sycl::range<3> LocalRange(1, 1, (size_t)agpg);
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                constexpr int HD = HD_T;
                constexpr int HEADQ = HEADQ_T;
                constexpr int HEADKV = HEADKV_T;
                constexpr int QLEN = QLEN_T;
                slm_init(16);
                int g0          = (int)ndi.get_group(0);
                int sess        = g0 / max_chunk_num;
                int chunk_idx   = g0 % max_chunk_num;
                int kv_head_idx = (int)ndi.get_group(2);
                int axis_group_idx = (int)ndi.get_local_id(2);
                int axis_base   = axis_group_idx * Q_HEAD_PER_T;

                int chunk_num_s = chunk_nums_dev[sess];
                if (chunk_idx >= chunk_num_s) return;     // empty tail chunk for this session
                // ESIMD compiler register-aliasing workaround (see sibling DPAS kernel comment)
                simd<int, 1> attend_ld_s = block_load<int, 1>(attend_lens_dev + sess);
                int attend_len = attend_ld_s[0];
                const float*    q_s  = q + (size_t)sess * qss;
                const uint16_t* kpool = kv_pool_k_arr[sess];
                const uint16_t* vpool = kv_pool_v_arr[sess];
                const int32_t*  block_table = block_table_arr[sess];
                const int history = attend_len - QLEN;
                uint32_t kvLogicalOffset = (uint32_t)(kv_start + chunk_idx * CHUNK_SIZE_T);

                simd<float, Q_HEAD_PER_T * HD> qIn;
                #pragma unroll
                for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                    int axis = axis_base + hh;
                    int qi = axis / qpk; int qh_local = axis % qpk;
                    int q_head_idx = kv_head_idx * qpk + qh_local;
                    const float* qp = q_s + ((size_t)qi * HEADQ + q_head_idx) * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        qIn.template select<64, 1>(hh * HD + c * 64) = block_load<float, 64>(qp + c * 64);
                }
                simd<float, Q_HEAD_PER_T> maxKq = -3.4e+38f, old_maxKq = -3.4e+38f, lse = 0;
                simd<float, Q_HEAD_PER_T * HD> output = 0;
                int valid_t = CHUNK_SIZE_T;
                { int te = attend_len - (int)kvLogicalOffset; if (te < valid_t) valid_t = te > 0 ? te : 0; }
                int32_t cur_blk = 0, next_blk = 0; int page_local_slot = 0, next_page_abs = 0;
                {
                    int ki0 = (int)kvLogicalOffset; int p0 = ki0 / page_size;
                    page_local_slot = ki0 - p0 * page_size; cur_blk = block_table[p0];
                    next_page_abs = p0 + 1;
                    if (page_local_slot + valid_t > page_size) next_blk = block_table[next_page_abs];
                }
                for (int t = 0; t < valid_t; t++) {
                    int ki = (int)kvLogicalOffset + t;
                    simd<float, HD> kIn, vIn;
                    size_t row = (size_t)cur_blk * (size_t)page_size + (size_t)page_local_slot;
                    const uint16_t* kp = kpool + (row * HEADKV + kv_head_idx) * HD;
                    const uint16_t* vp = vpool + (row * HEADKV + kv_head_idx) * HD;
                    if (t + 1 < valid_t) {
                        int next_slot = page_local_slot + 1;
                        int32_t blk_id1 = (next_slot >= page_size) ? next_blk : cur_blk;
                        if (next_slot >= page_size) next_slot = 0;
                        size_t row1 = (size_t)blk_id1 * (size_t)page_size + (size_t)next_slot;
                        const uint16_t* kp1 = kpool + (row1 * HEADKV + kv_head_idx) * HD;
                        const uint16_t* vp1 = vpool + (row1 * HEADKV + kv_head_idx) * HD;
                        #pragma unroll
                        for (int c = 0; c < HD / 64; c++) {
                            xmem::lsc_prefetch<uint16_t, 64, xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(kp1 + c * 64);
                            xmem::lsc_prefetch<uint16_t, 64, xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(vp1 + c * 64);
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++) {
                        simd<uint16_t, 64> rawk = block_load<uint16_t, 64>(kp + c * 64);
                        simd<uint32_t, 64> bk = rawk; bk = bk << 16;
                        kIn.template select<64, 1>(c * 64) = bk.template bit_cast_view<float>();
                        simd<uint16_t, 64> rawv = block_load<uint16_t, 64>(vp + c * 64);
                        simd<uint32_t, 64> bv = rawv; bv = bv << 16;
                        vIn.template select<64, 1>(c * 64) = bv.template bit_cast_view<float>();
                    }
                    simd<float, Q_HEAD_PER_T> kq_out;
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        float dot = reduce<float>(qIn.template select<HD, 1>(hh * HD) * kIn, std::plus<>());
                        kq_out[hh] = dot * scale;
                    }
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        int axis = axis_base + hh; int qi = axis / qpk;
                        if (ki > history + qi) kq_out[hh] = -3.4e+38f;
                    }
                    old_maxKq = maxKq;
                    maxKq = esimd::max<float, Q_HEAD_PER_T>(kq_out, old_maxKq);
                    simd<float, Q_HEAD_PER_T> corr = esimd::exp(old_maxKq - maxKq);
                    simd<float, Q_HEAD_PER_T> w = esimd::exp(kq_out - maxKq);
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        int axis = axis_base + hh; int qi = axis / qpk;
                        if (ki > history + qi) w[hh] = 0.0f;
                    }
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        float corr_s = corr[hh];
                        output.template select<HD, 1>(hh * HD) = output.template select<HD, 1>(hh * HD) * corr_s;
                    }
                    lse = lse * corr + w;
                    #pragma unroll
                    for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                        float w_s = w[hh];
                        output.template select<HD, 1>(hh * HD) = output.template select<HD, 1>(hh * HD) + vIn * w_s;
                    }
                    page_local_slot++;
                    if (page_local_slot >= page_size) {
                        page_local_slot = 0; cur_blk = next_blk; next_page_abs++;
                        next_blk = block_table[next_page_abs];
                    }
                }
                const int pbase = sess * part_session_stride;
                #pragma unroll
                for (int hh = 0; hh < Q_HEAD_PER_T; hh++) {
                    int axis = axis_base + hh; int qi = axis / qpk; int qh_local = axis % qpk;
                    int q_head_idx = kv_head_idx * qpk + qh_local;
                    const int pi = pbase + ((chunk_base + chunk_idx) * QLEN + qi) * HEADQ + q_head_idx;
                    part_max[pi] = maxKq[hh]; part_lse[pi] = lse[hh];
                    float* po = part_out + (size_t)pi * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        block_store<float, 64>(po + c * 64, output.template select<64, 1>(hh * HD + c * 64));
                }
            });
    });
    return 0;
}

// ===========================================================================
// N-SESSION-BATCHED tail phase1 — DPAS variant. Same per-session CAUSAL math as
// submit_tail_phase1_nsess (bit-identical merged result vs the SIMD reduce), but
// QK^T and P·V run on the XMX DPAS matrix engine (bf16 in, fp32 acc) over 16-
// token tiles, instead of a per-token serial SIMD reduce. The SIMD tail walks
// CHUNK_SIZE_T tokens serially with a SIMD8 dot per token (latency-bound, 13–28
// GB/s, register spill); the DPAS tail collapses each 16 tokens into one QK GEMM
// + one P·V GEMM, reaching 80% of the PTL 112 GB/s roofline at the WL-11 tail
// shape (3.1–3.6× faster, no spill). Reuses the exact QK/PV layout from
// submit_cascade_dpas_phase1; the only addition vs that shared kernel is the
// per-tile CAUSAL mask (token qi attends ki ≤ history+qi, history=attend_len-QLEN).
//
// Decomposition: one thread = one (session, chunk, kvh, m_tile of 8 pooled rows).
// POOL_AXIS = QLEN*qpk per session = 24 (verify) / 8 (draft); MT = POOL_AXIS/8.
// grid group0 = sess*max_chunk_num + chunk; group2 = kvh*MT + m_tile.
// Live state ≈ Q 8×256 bf16 (4KB) + O 8×256 f32 (8KB) — fits doubleGRF, no spill.
// Validated in _cascade_ult/tail_ult.cpp: merged DPAS tail == fp32 CPU causal
// reference, max_diff ≤ 1.2e-5 (bf16-Q rounding) over verify/draft, kv_start ∈
// {0, page-aligned, 101376}, CS ∈ {256,512}, varied per-session tail lengths.
// ===========================================================================
template<int HD_T, int HEADQ_T, int HEADKV_T, int QLEN_T, int CHUNK_SIZE_T>
int submit_tail_phase1_nsess_dpas(
    sycl::queue& queue,
    const float*            q,
    const uint16_t* const*  kv_pool_k_arr,
    const uint16_t* const*  kv_pool_v_arr,
    const int32_t*  const*  block_table_arr,
    int             page_size,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int             n_sessions,
    int             kv_start,
    const int*      attend_lens_dev,
    const int*      chunk_nums_dev,
    int             chunk_base,
    int             max_chunk_num,
    int             attend_len_single,   // N=1 scalar (avoids USM load); unused for N>=2
    float           scale,
    int             qlen_rt = 0)         // seq_q when QLEN_T == 0 (runtime-QLEN instantiation)
{
    // QLEN_T > 0: compile-time QLEN (the validated QLEN<=8 instantiations,
    // codegen unchanged). QLEN_T == 0 (S3 KD, DSpine verify width up to 32):
    // QLEN is the runtime `qlen_rt`. QLEN enters ONLY integer index math here
    // (MT = QLEN because MTILE == qpk, so one m-tile == one query row's qpk
    // heads; the history/causal mask; the Q stride; the part_* slot), never a
    // register shape, so a runtime QLEN keeps the per-row math of the
    // compile-time instantiations.
    constexpr int HD=HD_T, HEADQ=HEADQ_T, HEADKV=HEADKV_T;
    const int QLEN = (QLEN_T > 0) ? QLEN_T : qlen_rt;
    static_assert(HEADQ % HEADKV == 0, "headQ must be multiple of headKv");
    constexpr int qpk = HEADQ / HEADKV;
    static_assert(qpk >= 1 && qpk <= 8, "qpk must fit a single DPAS RepeatCount");
    constexpr int MTILE = qpk;             // M-tile size = DPAS RepeatCount (was hardcoded 8)
    static_assert(QLEN_T >= 0, "QLEN_T is a row count or 0 (runtime)");
    static_assert(CHUNK_SIZE_T % 16 == 0, "chunk_size must be a multiple of 16 (DPAS tile)");
    const int MT = QLEN;                   // POOL_AXIS / MTILE = (QLEN*qpk)/qpk
    constexpr int KS = HD / 16;
    const int qss = QLEN * HEADQ * HD;
    constexpr int TILES_PER_PAGE = 64 / 16;          // page_size==64 → 4 tiles/page

    sycl::range<3> GlobalRange((size_t)(n_sessions * max_chunk_num), 1, (size_t)(HEADKV * MT));
    sycl::range<3> LocalRange(1, 1, 1);
    int32_t* scbuf = g_selfcheck_buf;   // captured for SELFCHECK (nullptr when off)
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<3>(GlobalRange, LocalRange),
            [=](sycl::nd_item<3> ndi) SYCL_ESIMD_KERNEL {
                slm_init(16);
                int g0        = (int)ndi.get_group(0);
                int sess      = g0 / max_chunk_num;
                int chunk_idx = g0 % max_chunk_num;
                int g2        = (int)ndi.get_group(2);
                int kvh       = g2 / MT;
                int mt        = g2 % MT;
                int m_base    = mt * MTILE;
                // N=1: use scalar parameters passed by the host (attend_len_single
                // and max_chunk_num) — avoids USM loads that the JIT compiler may
                // value-number with identically-valued host scalars (max_chunk_num
                // == chunk_nums_dev[0] at N=1), triggering a register-aliasing bug.
                // N>=2: read per-session values from device arrays (no value-numbering
                // risk since different sessions may have different values).
                int chunk_num_s, attend_len, history;
                if (n_sessions == 1) {
                    chunk_num_s = max_chunk_num;
                    attend_len  = attend_len_single;
                } else {
                    simd<int, 1> chunk_ld = block_load<int, 1>(chunk_nums_dev + sess);
                    chunk_num_s = chunk_ld[0];
                    simd<int, 1> attend_ld = block_load<int, 1>(attend_lens_dev + sess);
                    attend_len = attend_ld[0];
                }
                history = attend_len - QLEN;
                if (chunk_idx >= chunk_num_s) return;     // empty tail chunk
                const float*    q_s   = q + (size_t)sess * qss;
                const uint16_t* kpool = kv_pool_k_arr[sess];
                const uint16_t* vpool = kv_pool_v_arr[sess];
                const int32_t*  block_table = block_table_arr[sess];
                uint32_t off = (uint32_t)(kv_start + chunk_idx * CHUNK_SIZE_T);

                // hoist Q for the MTILE rows of this m-tile (f32→bf16 on assign).
                simd<bf16, MTILE*16> qt[KS];
                #pragma unroll
                for (int kt = 0; kt < KS; kt++) {
                    simd<bf16, MTILE*16> a;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        int ax = m_base + m;
                        int qi = ax / qpk; int ql = ax % qpk;
                        int qh = kvh * qpk + ql;
                        const float* qp = q_s + ((size_t)qi * HEADQ + qh) * HD + kt * 16;
                        simd<float, 16> raw = block_load<float, 16>(qp);
                        a.template select<16, 1>(m * 16) = raw;
                    }
                    qt[kt] = a;
                }

                int valid_t = CHUNK_SIZE_T;
                { int te = attend_len - (int)off; if (te < valid_t) valid_t = te > 0 ? te : 0; }
                int n_tiles = (valid_t + 15) / 16;

                simd<float, MTILE> rmax = -3.4e+38f, rsum = 0.0f;
                simd<float, MTILE*HD> O = 0.0f;

                int p0 = (int)off / page_size;
                int tile_in_page = ((int)off % page_size) / 16;
                int32_t cur_blk = block_table[p0];
                int next_page = p0 + 1;
                // Per-session valid page count. The block_table is sized to this
                // session's committed pages; reading past it (the divergent-tail
                // case) returns a GARBAGE block id. For the gather path that was
                // harmless (per-lane addresses + causal mask discard it), but the
                // 2D-VNNI path bakes cur_blk into a SURFACE BASE before the mask,
                // so a garbage cur_blk corrupts the whole tile's b_tile. Guard the
                // next_blk prefetch: never index block_table past the last valid
                // page (clamp to the last valid page id — that block is never
                // actually consumed because n_tiles bounds the walk to valid_t).
                int last_valid_page = (attend_len + page_size - 1) / page_size - 1;
                int32_t next_blk = block_table[(next_page <= last_valid_page) ? next_page : last_valid_page];
                const int row_stride = HEADKV * HD;
                int tile_ki0 = (int)off;   // absolute ki of first token in tile

                for (int ti = 0; ti < n_tiles; ti++) {
                    size_t base_row = (size_t)cur_blk * page_size + (size_t)tile_in_page * 16;
                    const uint16_t* kbase = kpool + (base_row * HEADKV + kvh) * HD;
                    const uint16_t* vbase = vpool + (base_row * HEADKV + kvh) * HD;

                    // ---- QK: S[Mm,16n] = Q[Mm,HD]·K[16n,HD]^T ----
                    simd<float, MTILE*16> sacc = 0.0f;
#if CASCADE_2D_TAIL_QK
                    {
                        const uint32_t full_w = (uint32_t)(HEADKV * HD * (int)sizeof(uint16_t)) - 1u;
                        const uint16_t* k_blk = kpool + (size_t)cur_blk * page_size * HEADKV * HD;
                        xe::config_2d_mem_access<uint16_t, 16, 16, 1> kpay(
                            const_cast<uint16_t*>(k_blk), full_w, (uint32_t)page_size - 1u, full_w,
                            0, (int)(tile_in_page * 16));
                        #pragma unroll
                        for (int kt = 0; kt < KS; kt++) {
                            kpay.set_x(kvh * HD + kt * 16);
                            auto kv16 = xe::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
                                CASC_2D_TAIL_L1, xe::cache_hint::cached>(kpay);
                            simd<bf16, 16*16> b; b.template bit_cast_view<uint16_t>() = kv16;
                            sacc = dpas<8, MTILE, float, float, bf16, bf16>(sacc, b, qt[kt]);
                        }
                    }
#if CASCADE_2D_TAIL_SELFCHECK
                    // Compare the ORDER-INVARIANT QK result (S=sacc, [8m,16n]) of the
                    // 2D path vs the gather reference. b_tile element diffs are just
                    // VNNI reordering (harmless); S diffs are REAL. Capture first
                    // (m,n) where |S_2d - S_gather| > 1e-2.
                    if (scbuf) {
                        simd<float, MTILE*16> sg = 0.0f;
                        const uint32_t* ku_sc = reinterpret_cast<const uint32_t*>(kbase);
                        #pragma unroll
                        for (int kt = 0; kt < KS; kt++) {
                            simd<uint32_t, 16> boff_sc;
                            #pragma unroll
                            for (int n = 0; n < 16; n++)
                                boff_sc[n] = (uint32_t)(((size_t)n * row_stride + kt * 16) / 2) * 4u;
                            simd<bf16, 16*16> bg;
                            bg.template bit_cast_view<uint32_t>() =
                                xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32,
                                    xe::cache_hint::cached, xe::cache_hint::cached, 16, uint32_t>(ku_sc, boff_sc);
                            sg = dpas<8, MTILE, float, float, bf16, bf16>(sg, bg, qt[kt]);
                        }
                        bool found=false; int fm=-1,fn=-1; float gv=0,dv=0;
                        #pragma unroll
                        for (int m=0;m<MTILE;m++)
                            #pragma unroll
                            for (int n=0;n<16;n++) {
                                float d2=sacc[m*16+n], dg=sg[m*16+n], dd=d2-dg; if(dd<0)dd=-dd;
                                if(!found && dd>1e-2f){found=true;fm=m;fn=n;gv=dg;dv=d2;}
                            }
                        if (found) {
                            simd<int32_t,16> flag = block_load<int32_t,16>(scbuf);
                            if (flag[0]==0) {
                                simd<int32_t,16> rec(0);
                                rec[0]=1; rec[1]=1; rec[2]=sess; rec[3]=chunk_idx; rec[4]=ti;
                                rec[5]=tile_in_page; rec[6]=kvh; rec[7]=mt; rec[8]=fm; rec[9]=fn;
                                simd<float,2> fv; fv[0]=gv; fv[1]=dv;       // S values as float bits
                                auto fb = fv.template bit_cast_view<int32_t>();
                                rec[10]=fb[0]; rec[11]=fb[1];
                                rec[12]=cur_blk; rec[13]=(int)off;
                                block_store<int32_t,16>(scbuf, rec);
                            }
                        }
                    }
#endif
#else
                    #pragma unroll
                    for (int kt = 0; kt < KS; kt++) {
                        const uint32_t* ku = reinterpret_cast<const uint32_t*>(kbase);
                        simd<uint32_t, 16> boff;
                        #pragma unroll
                        for (int n = 0; n < 16; n++)
                            boff[n] = (uint32_t)(((size_t)n * row_stride + kt * 16) / 2) * 4u;
                        simd<bf16, 16*16> b;
                        b.template bit_cast_view<uint32_t>() =
                            xe::lsc_gather<uint32_t, 8, xe::lsc_data_size::u32,
                                xe::cache_hint::cached, xe::cache_hint::cached, 16, uint32_t>(ku, boff);
                        sacc = dpas<8, MTILE, float, float, bf16, bf16>(sacc, b, qt[kt]);
                    }
#endif
                    simd<float, MTILE*16> S = sacc * scale;
                    // ---- CAUSAL + boundary masking ----
                    int tile_valid = valid_t - ti * 16; if (tile_valid > 16) tile_valid = 16;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        int ax = m_base + m; int qi = ax / qpk; int last = history + qi;
                        #pragma unroll
                        for (int n = 0; n < 16; n++) {
                            int ki = tile_ki0 + n;
                            if (n >= tile_valid || ki > last) S[m * 16 + n] = -3.4e+38f;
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
                    simd<float, MTILE*16> P;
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

                    // ---- P·V: O[Mm,HD] += P[Mm,16kv]·V[16kv,HD] ----
                    simd<bf16, MTILE*16> Pb;
                    #pragma unroll
                    for (int m = 0; m < MTILE; m++) {
                        simd<float, 16> pf = P.template select<16, 1>(m * 16);
                        Pb.template select<16, 1>(m * 16) = pf;
                    }
#if CASCADE_2D_TAIL_PV
                    {
                        const uint32_t full_w = (uint32_t)(HEADKV * HD * (int)sizeof(uint16_t)) - 1u;
                        const uint16_t* v_blk = vpool + (size_t)cur_blk * page_size * HEADKV * HD;
                        xe::config_2d_mem_access<uint16_t, 16, 16, 1> vpay(
                            const_cast<uint16_t*>(v_blk), full_w, (uint32_t)page_size - 1u, full_w,
                            0, (int)(tile_in_page * 16));
                        #pragma unroll
                        for (int ot = 0; ot < HD / 16; ot++) {
                            vpay.set_x(kvh * HD + ot * 16);
                            auto vu16 = xe::lsc_load_2d<uint16_t, 16, 16, 1, false, true,
                                CASC_2D_TAIL_L1, xe::cache_hint::cached>(vpay);
                            simd<bf16, 16*16> vb; vb.template bit_cast_view<uint16_t>() = vu16;
                            zero_vnni_pad_rows(vb, tile_valid);
                            simd<float, MTILE*16> oacc = 0.0f;
                            oacc = dpas<8, MTILE, float, float, bf16, bf16>(oacc, vb, Pb);
                            #pragma unroll
                            for (int m = 0; m < MTILE; m++)
                                O.template select<16, 1>(m * HD + ot * 16) =
                                    O.template select<16, 1>(m * HD + ot * 16)
                                    + oacc.template select<16, 1>(m * 16);
                        }
                    }
#else
                    #pragma unroll
                    for (int ot = 0; ot < HD / 16; ot++) {
                        simd<bf16, 16*16> vb;
                        #pragma unroll
                        for (int kp = 0; kp < 8; kp++) {
                            const uint16_t* r0 = vbase + (size_t)(2*kp) * row_stride + ot * 16;
                            const uint16_t* r1 = vbase + (size_t)(2*kp+1) * row_stride + ot * 16;
                            simd<uint16_t, 16> a0 = block_load<uint16_t, 16>(r0);
                            simd<uint16_t, 16> a1 = block_load<uint16_t, 16>(r1);
                            simd<uint32_t, 16> packed =
                                simd<uint32_t, 16>(a0) | (simd<uint32_t, 16>(a1) << 16);
                            vb.template bit_cast_view<uint32_t>().template select<16, 1>(kp * 16) = packed;
                        }
                        zero_vnni_pad_rows(vb, tile_valid);
                        simd<float, MTILE*16> oacc = 0.0f;
                        oacc = dpas<8, MTILE, float, float, bf16, bf16>(oacc, vb, Pb);
                        #pragma unroll
                        for (int m = 0; m < MTILE; m++)
                            O.template select<16, 1>(m * HD + ot * 16) =
                                O.template select<16, 1>(m * HD + ot * 16)
                                + oacc.template select<16, 1>(m * 16);
                    }
#endif


                    tile_in_page++; tile_ki0 += 16;
                    if (tile_in_page >= TILES_PER_PAGE) {
                        tile_in_page = 0; cur_blk = next_blk; next_page++;
                        // guarded prefetch (see init): never read past the session's
                        // last valid page (garbage block id → corrupt 2D surface base).
                        next_blk = block_table[(next_page <= last_valid_page) ? next_page : last_valid_page];
                    }
                }

                // ---- emit per-row partials into the per-session part region ----
                const int pbase = sess * part_session_stride;
                #pragma unroll
                for (int m = 0; m < MTILE; m++) {
                    int ax = m_base + m;
                    int qi = ax / qpk; int ql = ax % qpk;
                    int qh = kvh * qpk + ql;
                    const int pi = pbase + ((chunk_base + chunk_idx) * QLEN + qi) * HEADQ + qh;
                    part_max[pi] = rmax[m]; part_lse[pi] = rsum[m];
                    float* po = part_out + (size_t)pi * HD;
                    #pragma unroll
                    for (int c = 0; c < HD / 64; c++)
                        block_store<float, 64>(po + c * 64, O.template select<64, 1>(m * HD + c * 64));
                }
            });
    });
    return 0;
}
} // namespace

// =============================================================================
// SELF-CHECK debug-buffer registration (ADDITIVE FFI — does not touch any
// existing signature). The engine allocates a small device int32 buffer (>=16
// words), zeroes it before the round, calls this once to register it, runs the
// tail with CASCADE_2D_TAIL_SELFCHECK=1, then reads the 16 words back: word[0]!=0
// means a 2D-vs-gather b_tile divergence was captured; words[1..13] hold the
// coordinate (stage/sess/chunk/ti/tile_in_page/kvh/mt/slice/elem + both bf16
// bit values + cur_blk + off). Pass nullptr to disable. No-op in ship builds.
// =============================================================================
extern "C" LAIATH_LGRF_API
void laiath_cascade_selfcheck_init(void* dev_int32_buf, int words) {
    g_selfcheck_buf = reinterpret_cast<int32_t*>(dev_int32_buf);
    g_selfcheck_words = words;
}

// =============================================================================
// Per-session phase2 merge FFI. dst is session i's out slice
// (out_dst = fa_out + i*seq_q*n_q_heads*head_dim). part_* point at session i's
// region base (already session-offset by the caller). chunk_num spans the
// shared-prefix chunks followed by the tail chunks (contiguous in [0..chunk_num)).
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_cascade_phase2_merge_lgrf(
    const float* part_out, const float* part_max, const float* part_lse,
    float* dst, int seq_q, int n_q_heads, int head_dim, int chunk_num)
{
    if (head_dim != 256) return 1;
    // seq_q ceiling raised 4 -> 8 (DFlash2 MxN batched verify/draft, block_size=8).
    // Phase2 is a pure per-(qi,qh) LSE reduction: QLEN only sets the grid extent
    // (n_q_heads*QLEN_T) and the part_* row-slot stride (c*QLEN + qi); no
    // register-resident state scales with QLEN, so QLEN 5..8 is a pure
    // instantiation add with zero arithmetic change.
    if (seq_q < 1 || seq_q > 8) return 1;
    if (chunk_num <= 0 || chunk_num > 256) return 1;
    try {
        auto& queue = get_queue_cascade();
        switch (seq_q) {
            case 1: submit_cascade_phase2<1>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            case 2: submit_cascade_phase2<2>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            case 3: submit_cascade_phase2<3>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            case 4: submit_cascade_phase2<4>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            case 5: submit_cascade_phase2<5>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            case 6: submit_cascade_phase2<6>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            case 7: submit_cascade_phase2<7>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            case 8: submit_cascade_phase2<8>(queue, part_out, part_max, part_lse, dst, n_q_heads, chunk_num); break;
            default: return 1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] phase2_merge error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] phase2_merge error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-CASCADE] phase2_merge unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// N-session phase2 merge FFI (S3 KD): ONE launch merges every session's
// {chunk_base shared + chunk_nums_dev[s] tail} partials (was one
// laiath_esimd_cascade_phase2_merge_lgrf launch per session). part_* are the
// session-partitioned buffers (session s at s*part_session_stride slots, the
// tail phase1 layout); dst is the pooled [n_sessions*seq_q, n_q_heads, HD]
// output. Per-row math == laiath_esimd_cascade_phase2_merge_lgrf.
// Returns 0 ok, 1 shape not dispatched, <0 SYCL exception.
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_cascade_phase2_merge_nsess_lgrf(
    const float* part_out, const float* part_max, const float* part_lse,
    int part_session_stride,
    float* dst, int n_sessions, int seq_q, int n_q_heads, int head_dim,
    int chunk_base, const int* chunk_nums_dev)
{
    if (head_dim != 256) return 1;
    if (n_sessions < 1 || seq_q < 1 || seq_q > LAIATH_CASCADE_QLEN_RT_MAX) return 1;
    if (n_q_heads < 1 || chunk_base < 0 || chunk_nums_dev == nullptr) return 1;
    if (part_session_stride <= 0) return 1;
    try {
        auto& queue = get_queue_cascade();
        submit_cascade_phase2_nsess<256>(queue, part_out, part_max, part_lse, part_session_stride,
                                         dst, n_sessions, seq_q, n_q_heads, chunk_base, chunk_nums_dev);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] phase2_merge_nsess error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] phase2_merge_nsess error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-CASCADE] phase2_merge_nsess unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// FFI entry. Reads the SHARED prefix [0..shared_len) ONCE for all `n_sessions`
// sessions on the DPAS engine and emits per-session online-softmax partials
// into the part_* buffers (same layout phase2 consumes). The caller then:
//   (a) runs the per-session decode SDP over each session's tail [S..pos_i)
//       writing partials into chunk slots >= chunk_num_shared, and
//   (b) runs laiath_esimd_cascade_phase2_merge_lgrf per session to merge.
//
// Contract:
//   - q: pooled Q f32, session s at q + s*seq_q*n_q_heads*head_dim.
//   - shared_len MUST be page-aligned (multiple of page_size==64) and ≤ every
//     session's committed prefix (so the shared range is non-causal for all).
//   - chunk_size MUST be a multiple of 16 (DPAS tile). Recommended 256.
//   - part_session_stride: row-slots reserved per session in part_out/max/lse
//     (= MAX_CHUNK_NUM_PER_SESSION * seq_q * n_q_heads). Caller sizes the
//     part_* buffers to n_sessions * part_session_stride (× head_dim for out).
//   - returns 0 on success, 1 if shape not in the dispatch table, -1 on SYCL
//     exception. Phase2 is NOT run here — the caller owns the merge.
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_cascade_shared_prefix_sdp_lgrf(
    const float*    q,
    float*          part_out,
    float*          part_max,
    float*          part_lse,
    int             part_session_stride,
    int n_sessions, int seq_q, int shared_len,
    int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    int chunk_size,
    const uint16_t* kv_pool_k,
    const uint16_t* kv_pool_v,
    const int32_t*  block_table,
    int             page_size,
    int             fa_layer_rank)
{
    // Accept the two validated FA shapes only. qpk = n_q_heads/n_kv_heads must be
    // <= 8 (one DPAS RepeatCount) and must divide n_q_heads.
    if (head_dim != 256) return 1;
    const bool shape_ok =
        (n_q_heads == 16 && n_kv_heads == 2) ||   // Qwen3.6  FA, qpk=8
        (n_q_heads == 24 && n_kv_heads == 4);     // Qwen3.8-27B FA, qpk=6
    if (!shape_ok) return 1;
    // seq_q ceiling raised 4 -> 8 (DFlash2 MxN). QLEN-invariance of the DPAS
    // decomposition: MTILE = qpk (independent of QLEN), POOL_AXIS = N*QLEN*qpk,
    // MT = POOL_AXIS/MTILE = N*QLEN, so the static_assert
    // `POOL_AXIS % MTILE == 0` holds for EVERY QLEN and the register-resident
    // state (`simd<float, MTILE*HD> O`, `qt[KS]` of MTILE*16 bf16 each) does
    // not grow with QLEN — only the grid z-extent HEADKV*MT does. Verified for
    // qpk in {6,8} x QLEN in 1..8: footprint constant at 9.0 KB (qpk=6) /
    // 12.0 KB (qpk=8), well inside the doubleGRF ~16 KB budget.
    // NOTE: only the (24,4) G6 shape is instantiated for QLEN 5..8 below; the
    // (16,2) G8 shape stays at QLEN<=4 (compile-time budget), so seq_q in 5..8
    // with n_q_heads==16 passes this guard and then returns rc=1 (shape not in
    // the dispatch table) — the documented caller-fallback contract.
    if (seq_q < 1 || seq_q > 8) return 1;
    if (n_sessions < 2) return 1;
    if (shared_len <= 0) return 1;
    if (chunk_size <= 0 || (chunk_size % 16) != 0) return 1;
    if (kv_pool_k == nullptr || kv_pool_v == nullptr) return 1;
    if (block_table == nullptr || page_size != 64) return 1; // DPAS tile alignment
    if (shared_len % page_size != 0) return 1;               // non-causal alignment
    (void)fa_layer_rank;  // caller pre-offsets pools (Option X reader)

    const int chunk_num = (shared_len + chunk_size - 1) / chunk_size;
    if (chunk_num <= 0 || chunk_num > 256) return 1;
    // True part_* OOB bound (§4.3/§5.6, same derivation as the n-session tail
    // FFI): pi's row-slot offset is (chunk_idx*seq_q + qi)*n_q_heads + qh, max
    // at chunk_idx=chunk_num-1, which must stay within part_session_stride.
    if ((long long)chunk_num * seq_q * n_q_heads
            > (long long)part_session_stride) return 1;

    try {
        auto& queue = get_queue_cascade();
        int rc = 1;

        // (HQ, HKV, N, QLEN, CS) dispatch. POOL_AXIS = N*QLEN*qpk is always a
        // multiple of qpk (DPAS M-tile) for any (N, QLEN). CS must be a
        // multiple of 16.
        #define DISPATCH_CASCADE(HQ, HKV, N, QLEN, CS)                                \
            if (rc == 1 && n_q_heads == (HQ) && n_kv_heads == (HKV)                   \
                && n_sessions == (N) && seq_q == (QLEN) && chunk_size == (CS)) {       \
                rc = submit_cascade_dpas_phase1<(N), 256, (HQ), (HKV), (QLEN), (CS)>( \
                    queue, q, kv_pool_k, kv_pool_v, block_table, page_size,            \
                    part_out, part_max, part_lse, part_session_stride,                 \
                    shared_len, chunk_num, scale);                                     \
            }
        // Qwen3.6 (16,2): CS ladder unchanged (all 6 values actually reachable
        // via verify.rs/mtp_qwen.rs's historical CASCADE_CS_SHARED sweeps).
        #define DISPATCH_CASCADE_CS_G8(N, QLEN)         \
            DISPATCH_CASCADE(16, 2, N, QLEN, 128)       \
            DISPATCH_CASCADE(16, 2, N, QLEN, 256)       \
            DISPATCH_CASCADE(16, 2, N, QLEN, 512)       \
            DISPATCH_CASCADE(16, 2, N, QLEN, 1024)      \
            DISPATCH_CASCADE(16, 2, N, QLEN, 1536)      \
            DISPATCH_CASCADE(16, 2, N, QLEN, 2048)
        // Qwen3.8-27B (24,4): only CS=1536 is reachable — verify.rs's
        // CASCADE_CS_SHARED and mtp_qwen.rs's DRAFT_CS_SHARED are both fixed at
        // 1536 for the shared-prefix cascade path (§5.2 mitigation 1: prune to
        // actually-used CS values instead of blanket-instantiating all 6).
        #define DISPATCH_CASCADE_CS_G6(N, QLEN)         \
            DISPATCH_CASCADE(24, 4, N, QLEN, 1536)

        // N in 2..8, QLEN in 1..4 (verify M∈{1,2,3,4}, draft M=1).
        DISPATCH_CASCADE_CS_G8(2, 1) DISPATCH_CASCADE_CS_G8(2, 2) DISPATCH_CASCADE_CS_G8(2, 3) DISPATCH_CASCADE_CS_G8(2, 4)
        DISPATCH_CASCADE_CS_G8(3, 1) DISPATCH_CASCADE_CS_G8(3, 2) DISPATCH_CASCADE_CS_G8(3, 3) DISPATCH_CASCADE_CS_G8(3, 4)
        DISPATCH_CASCADE_CS_G8(4, 1) DISPATCH_CASCADE_CS_G8(4, 2) DISPATCH_CASCADE_CS_G8(4, 3) DISPATCH_CASCADE_CS_G8(4, 4)
        DISPATCH_CASCADE_CS_G8(5, 1) DISPATCH_CASCADE_CS_G8(5, 2) DISPATCH_CASCADE_CS_G8(5, 3) DISPATCH_CASCADE_CS_G8(5, 4)
        DISPATCH_CASCADE_CS_G8(6, 1) DISPATCH_CASCADE_CS_G8(6, 2) DISPATCH_CASCADE_CS_G8(6, 3) DISPATCH_CASCADE_CS_G8(6, 4)
        DISPATCH_CASCADE_CS_G8(7, 1) DISPATCH_CASCADE_CS_G8(7, 2) DISPATCH_CASCADE_CS_G8(7, 3) DISPATCH_CASCADE_CS_G8(7, 4)
        DISPATCH_CASCADE_CS_G8(8, 1) DISPATCH_CASCADE_CS_G8(8, 2) DISPATCH_CASCADE_CS_G8(8, 3) DISPATCH_CASCADE_CS_G8(8, 4)
        DISPATCH_CASCADE_CS_G6(2, 1) DISPATCH_CASCADE_CS_G6(2, 2) DISPATCH_CASCADE_CS_G6(2, 3) DISPATCH_CASCADE_CS_G6(2, 4)
        DISPATCH_CASCADE_CS_G6(3, 1) DISPATCH_CASCADE_CS_G6(3, 2) DISPATCH_CASCADE_CS_G6(3, 3) DISPATCH_CASCADE_CS_G6(3, 4)
        DISPATCH_CASCADE_CS_G6(4, 1) DISPATCH_CASCADE_CS_G6(4, 2) DISPATCH_CASCADE_CS_G6(4, 3) DISPATCH_CASCADE_CS_G6(4, 4)
        DISPATCH_CASCADE_CS_G6(5, 1) DISPATCH_CASCADE_CS_G6(5, 2) DISPATCH_CASCADE_CS_G6(5, 3) DISPATCH_CASCADE_CS_G6(5, 4)
        DISPATCH_CASCADE_CS_G6(6, 1) DISPATCH_CASCADE_CS_G6(6, 2) DISPATCH_CASCADE_CS_G6(6, 3) DISPATCH_CASCADE_CS_G6(6, 4)
        DISPATCH_CASCADE_CS_G6(7, 1) DISPATCH_CASCADE_CS_G6(7, 2) DISPATCH_CASCADE_CS_G6(7, 3) DISPATCH_CASCADE_CS_G6(7, 4)
        DISPATCH_CASCADE_CS_G6(8, 1) DISPATCH_CASCADE_CS_G6(8, 2) DISPATCH_CASCADE_CS_G6(8, 3) DISPATCH_CASCADE_CS_G6(8, 4)
        // QLEN 5..8, G6 (24,4) ONLY — DFlash2 MxN batched verify (block_size=8).
        // G8 (16,2) deliberately NOT extended: Qwen3.6 verify never exceeds M=4
        // and each added (N,QLEN) cell is a full kernel instantiation, so
        // extending G8 would double this table's compile time for dead shapes.
        DISPATCH_CASCADE_CS_G6(2, 5) DISPATCH_CASCADE_CS_G6(2, 6) DISPATCH_CASCADE_CS_G6(2, 7) DISPATCH_CASCADE_CS_G6(2, 8)
        DISPATCH_CASCADE_CS_G6(3, 5) DISPATCH_CASCADE_CS_G6(3, 6) DISPATCH_CASCADE_CS_G6(3, 7) DISPATCH_CASCADE_CS_G6(3, 8)
        DISPATCH_CASCADE_CS_G6(4, 5) DISPATCH_CASCADE_CS_G6(4, 6) DISPATCH_CASCADE_CS_G6(4, 7) DISPATCH_CASCADE_CS_G6(4, 8)
        DISPATCH_CASCADE_CS_G6(5, 5) DISPATCH_CASCADE_CS_G6(5, 6) DISPATCH_CASCADE_CS_G6(5, 7) DISPATCH_CASCADE_CS_G6(5, 8)
        DISPATCH_CASCADE_CS_G6(6, 5) DISPATCH_CASCADE_CS_G6(6, 6) DISPATCH_CASCADE_CS_G6(6, 7) DISPATCH_CASCADE_CS_G6(6, 8)
        DISPATCH_CASCADE_CS_G6(7, 5) DISPATCH_CASCADE_CS_G6(7, 6) DISPATCH_CASCADE_CS_G6(7, 7) DISPATCH_CASCADE_CS_G6(7, 8)
        DISPATCH_CASCADE_CS_G6(8, 5) DISPATCH_CASCADE_CS_G6(8, 6) DISPATCH_CASCADE_CS_G6(8, 7) DISPATCH_CASCADE_CS_G6(8, 8)

        #undef DISPATCH_CASCADE_CS_G6
        #undef DISPATCH_CASCADE_CS_G8
        #undef DISPATCH_CASCADE
        return rc;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-CASCADE] shared_prefix_sdp error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH-CASCADE] shared_prefix_sdp error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-CASCADE] shared_prefix_sdp unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// N-SESSION-BATCHED tail phase1 FFI. ONE launch over all N sessions' divergent
// causal tails [S..pos_s+seq_q) (the per-session tail FFI was removed: no
// caller). Pooled Q (session s at q + s*seq_q*n_q_heads*head_dim). The per-session
// arrays are DEVICE pointers (caller uploads): kv pool base, block_table,
// attend_len, chunk_num_tail. part_* are session-partitioned by
// part_session_stride (session s tail at s*stride + chunk_base offset) — the
// SAME layout the shared-prefix FFI uses, so phase2 merges per session unchanged.
//   - max_chunk_num = max over sessions of chunk_num_tail_s (grid bound).
//   - chunk_base, chunk_size, kv_start (= S) shared across sessions.
//   - returns 0 ok, 1 shape not dispatched, -1 SYCL exception.
// =============================================================================
extern "C" LAIATH_LGRF_API
int laiath_esimd_cascade_tail_phase1_nsess_lgrf(
    const float*            q,
    float*                  part_out,
    float*                  part_max,
    float*                  part_lse,
    int                     part_session_stride,
    int n_sessions, int seq_q, int n_q_heads, int n_kv_heads, int head_dim,
    float scale,
    int kv_start, int chunk_base, int chunk_size, int max_chunk_num,
    int attend_len_single,
    const uint16_t* const*  kv_pool_k_arr,
    const uint16_t* const*  kv_pool_v_arr,
    const int32_t*  const*  block_table_arr,
    const int*              attend_lens_dev,
    const int*              chunk_nums_dev,
    int                     page_size)
{
    // Accept the two validated FA shapes only. qpk = n_q_heads/n_kv_heads must be
    // <= 8 (one DPAS RepeatCount) and must divide n_q_heads.
    if (head_dim != 256) return 1;
    const bool shape_ok =
        (n_q_heads == 16 && n_kv_heads == 2) ||   // Qwen3.6  FA, qpk=8
        (n_q_heads == 24 && n_kv_heads == 4);     // Qwen3.8-27B FA, qpk=6
    if (!shape_ok) return 1;
    // seq_q ceiling raised 4 -> 8 (DFlash2 MxN batched verify, block_size=8).
    // The DPAS tail decomposition is QLEN-generic and QLEN-invariant in
    // registers — see the identical note on the shared-prefix FFI above. The
    // three QLEN-dependent pieces were each re-checked for QLEN<=8:
    //   (a) `MTILE = qpk`, `POOL_AXIS = QLEN*qpk`, `MT = POOL_AXIS/MTILE = QLEN`
    //       -> `static_assert(POOL_AXIS % MTILE == 0)` holds for all QLEN.
    //   (b) causal mask `last = history + qi`, `history = attend_len - QLEN`,
    //       `qi = (mt*MTILE + m) / qpk` in [0,QLEN) — QLEN-generic, no
    //       hardcoded 4 anywhere in the mask or the pooled-axis decomposition.
    //   (c) part_* slot `pi = pbase + ((chunk_base+chunk_idx)*QLEN + qi)*HEADQ
    //       + qh`, bounded below by the seq_q-aware part_session_stride check
    //       (which already multiplies by seq_q, so it tightens automatically
    //       as seq_q grows — nothing to change there).
    // Only the (24,4) G6 shape is instantiated for QLEN 5..8; (16,2) G8 stays
    // at QLEN<=4, so seq_q in 5..8 at n_q_heads==16 returns rc=1 (not
    // dispatched) rather than being silently mis-computed.
    // S3 KD: seq_q 9..LAIATH_CASCADE_QLEN_RT_MAX dispatch the runtime-QLEN (24,4)
    // instantiation below; (16,2) stays at QLEN<=4 and returns rc=1 above 8.
    if (seq_q < 1 || seq_q > LAIATH_CASCADE_QLEN_RT_MAX) return 1;
    // Arbitrary N (SDP_ARBITRARY_BATCH_DPAS_PLAN.md step 2): the kernel is
    // already N-agnostic at the compute level (runtime n_sessions arg + device
    // pointer arrays, grid = n_sessions*max_chunk_num). The old n<=4 upper
    // bound was a pure dispatch-side cap inherited from the fixed-size Rust
    // scratch (MAX_CASCADE_N=4, since relaxed to runtime N) — no HW limit.
    // n>=1 (was >=2): N=1 now routes through this SAME kernel (unify with the
    // old single-session non-DPAS path) rather than a dedicated N=1 kernel.
    if (n_sessions < 1) return 1;
    if (kv_start < 0) return 1;
    if (chunk_base < 0) return 1;
    if (chunk_size <= 0) return 1;
    if (max_chunk_num <= 0 || chunk_base + max_chunk_num > 256) return 1;
    if (kv_pool_k_arr == nullptr || kv_pool_v_arr == nullptr) return 1;
    if (block_table_arr == nullptr || attend_lens_dev == nullptr || chunk_nums_dev == nullptr) return 1;
    if (page_size <= 0) return 1;
    // kv_start must be page-aligned: the DPAS tail addresses K/V by 16-token
    // tile (tile_in_page = (off % page_size) / 16, floored) while the causal
    // mask uses the UNFLOORED tile_ki0 = off, so a kv_start with off % 16 != 0
    // misaligns the mask against the loaded K/V rows by off % 16 positions.
    // Same requirement (at the same page_size granularity) the shared-prefix
    // FFI already enforces on shared_len. Real callers only ever pass 0 or the
    // radix shared_len, both whole multiples of page_size.
    if (kv_start % page_size != 0) return 1;                 // tile alignment
    // True part_* OOB bound (was 2x too loose at chunk_base+max_chunk_num<=256,
    // pre-existing for GQA-8 too — see design §4.3/§5.6): pi's row-slot offset
    // is (chunk_base+chunk_idx)*seq_q*n_q_heads + qh, max at
    // (chunk_base+max_chunk_num)*seq_q*n_q_heads - 1, which must stay within
    // this session's part_session_stride reservation.
    if ((long long)(chunk_base + max_chunk_num) * seq_q * n_q_heads
            > (long long)part_session_stride) return 1;

    try {
        auto& queue = get_queue_cascade();
        int rc = 1;
        // DPAS tail (was submit_tail_phase1_nsess SIMD reduce): QK/PV on the XMX
        // engine over 16-token tiles. 3.1–3.6× faster at the WL-11 tail shape
        // (80% of PTL BW vs 13–28% for the SIMD reduce), no register spill.
        // chunk_size is always a multiple of 16 here (128/256/512/1024/2048), so
        // the DPAS-tile static_assert holds. Bit-identical merged result vs SIMD
        // (validated _cascade_ult/tail_ult.cpp, max_diff ≤ 1.2e-5 bf16-Q rounding).
        // CS=2048 added (SDP_ARBITRARY_BATCH_DPAS_PLAN.md step 4): the
        // full-sequence-as-tail route (non-cascade default, kv_start=0) walks
        // chunk_base(=0)+max_chunk_num<=128 chunks; at CS=1024 that ceilings at
        // 131072 tokens. CS=2048 doubles headroom to 262144 tokens for 100K+
        // contexts with no shared prefix, at the cost of coarser chunk
        // granularity (fine — chunk_size only bounds part_* slot count, not
        // per-tile DPAS granularity, which stays 16 tokens/tile inside the loop).
        #define DISPATCH_TAILN(HQ, HKV, QLEN, CS)                                        \
            if (rc == 1 && n_q_heads == (HQ) && n_kv_heads == (HKV)                      \
                && seq_q == (QLEN) && chunk_size == (CS)) {                              \
                rc = submit_tail_phase1_nsess_dpas<256, (HQ), (HKV), (QLEN), (CS)>(       \
                    queue, q, kv_pool_k_arr, kv_pool_v_arr, block_table_arr, page_size,   \
                    part_out, part_max, part_lse, part_session_stride, n_sessions,        \
                    kv_start, attend_lens_dev, chunk_nums_dev, chunk_base,                \
                    max_chunk_num, attend_len_single, scale);                             \
            }
        // Qwen3.6 (16,2): CS ladder unchanged (full 6 values).
        #define DISPATCH_TAILN_CS_G8(QLEN) \
            DISPATCH_TAILN(16, 2, QLEN, 128) DISPATCH_TAILN(16, 2, QLEN, 256) DISPATCH_TAILN(16, 2, QLEN, 512) \
            DISPATCH_TAILN(16, 2, QLEN, 1024) DISPATCH_TAILN(16, 2, QLEN, 1536) DISPATCH_TAILN(16, 2, QLEN, 2048)
        // Qwen3.8-27B (24,4): CS values actually reachable from verify.rs's
        // cs_tail ladder ({128,256,1024,2048,1536}, non-cascade full-sequence
        // tail) and CASCADE_CS_TAIL/DRAFT_CS_TAIL (=1024, cascade tail) — 512 is
        // never passed for this shape, pruned per §5.2 mitigation 1.
        #define DISPATCH_TAILN_CS_G6(QLEN) \
            DISPATCH_TAILN(24, 4, QLEN, 128) DISPATCH_TAILN(24, 4, QLEN, 256) \
            DISPATCH_TAILN(24, 4, QLEN, 1024) DISPATCH_TAILN(24, 4, QLEN, 1536) DISPATCH_TAILN(24, 4, QLEN, 2048)
        DISPATCH_TAILN_CS_G8(1) DISPATCH_TAILN_CS_G8(2) DISPATCH_TAILN_CS_G8(3) DISPATCH_TAILN_CS_G8(4)
        DISPATCH_TAILN_CS_G6(1) DISPATCH_TAILN_CS_G6(2) DISPATCH_TAILN_CS_G6(3) DISPATCH_TAILN_CS_G6(4)
        // QLEN 5..8, G6 (24,4) ONLY — DFlash2 MxN batched verify (block_size=8,
        // width=8). G8 (16,2) intentionally left at QLEN<=4 to hold the LGRF
        // DLL compile time down; Qwen3.6 verify never exceeds M=4.
        DISPATCH_TAILN_CS_G6(5) DISPATCH_TAILN_CS_G6(6) DISPATCH_TAILN_CS_G6(7) DISPATCH_TAILN_CS_G6(8)
        // QLEN 9..LAIATH_CASCADE_QLEN_RT_MAX, G6 (24,4) ONLY — DSpine fused N x M
        // verify (width up to 16, S3 KD): ONE runtime-QLEN instantiation per CS
        // (QLEN_T = 0) instead of a template per QLEN.
        #define DISPATCH_TAILN_RT(HQ, HKV, CS)                                                  \
            if (rc == 1 && n_q_heads == (HQ) && n_kv_heads == (HKV)                             \
                && seq_q > 8 && seq_q <= LAIATH_CASCADE_QLEN_RT_MAX && chunk_size == (CS)) {    \
                rc = submit_tail_phase1_nsess_dpas<256, (HQ), (HKV), 0, (CS)>(                  \
                    queue, q, kv_pool_k_arr, kv_pool_v_arr, block_table_arr, page_size,         \
                    part_out, part_max, part_lse, part_session_stride, n_sessions,              \
                    kv_start, attend_lens_dev, chunk_nums_dev, chunk_base,                      \
                    max_chunk_num, attend_len_single, scale, seq_q);                            \
            }
        DISPATCH_TAILN_RT(24, 4, 128) DISPATCH_TAILN_RT(24, 4, 256) DISPATCH_TAILN_RT(24, 4, 1024)
        DISPATCH_TAILN_RT(24, 4, 1536) DISPATCH_TAILN_RT(24, 4, 2048)
        #undef DISPATCH_TAILN_RT
        #undef DISPATCH_TAILN_CS_G6
        #undef DISPATCH_TAILN_CS_G8
        #undef DISPATCH_TAILN
        return rc;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] tail_phase1_nsess error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] tail_phase1_nsess error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-CASCADE] tail_phase1_nsess unknown foreign exception\n");
        return -3;
    }
}

// ===========================================================================
// Inkling2 global-attention cascade (KR1, plan C-CASCADE / C-INVARIANT):
// hd128, 24 q / 8 kv heads (GQA 3), rel-pos bias, sink, norm_alpha, n co-batched
// decode rows (q_len 1 each) whose block tables share the leading
// `prefix_blocks` page ids.
//
// WHY A NEW ENTRY POINT (not a head_dim / GQA parameter of the DPAS cascade
// above): each inkling2 row must get the bits of its solo m=1 call
// (laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf, split-KV path of
// sdp_hd128_relbias_sink_decode.h), an fp32 SIMD-reduce, log2-domain online
// softmax over make_plan() splits with rel-pos bias, sink and norm_alpha. The
// DPAS templates above compute QK on the matrix engine in another accumulation
// order, use natural exp, chunk the KV by CS and carry no bias, sink or alpha,
// so no parameter of theirs can give bit equality. Performance first: the
// shared prefix K/V is read once per kv head through SLM; a DPAS rewrite is the
// perf child's call once exactness is settled. Maintainability second: this
// entry reuses the solo header's phase1_core / phase2_body / make_plan verbatim,
// so the solo and cascade paths cannot drift apart.
//
// Shape of the work (each row keeps its own split plan, partials and merge):
//   stage A (shared prefix, fast tier): one work-group of n threads per
//     (kv head, split) for the splits that lie wholly inside the shared prefix
//     when every row has the same split width; the group stages each 16-row K/V
//     sub-page into SLM once (double buffered, one barrier per sub-page) and
//     thread r runs row r's phase1_core over it.
//   stage B (per-row suffix): one thread per (row, kv head, split) for the
//     remaining splits: the solo phase1_body over the row's own block table.
//   stage C: phase2_body per (row, q head, quarter): fixed-order merge of the
//     row's splits, sink, norm_alpha, bf16 out.
// Row r's split s covers the same sub-pages and runs the same arithmetic in
// stage A or B as in its solo call (build.rs keeps the source fp order), and
// stage C is the solo merge, so every row equals its solo output bit for bit.
// ===========================================================================
namespace cascade_hd128 {

namespace rd = sdp_relbias_decode;
namespace es = sycl::ext::intel::esimd;

constexpr int N_ROWS_MAX = 16;
constexpr size_t ROW_FLOATS = rd::PART_OUT_FLOATS + 2 * rd::PART_MAX_FLOATS;

// SLM stage: two buffers x (16 K rows + 16 V rows) x HD bf16.
template <int HD_>
constexpr uint32_t slm_bytes() {
    static_assert(HD_ == rd::HD, "cascade SLM stage is laid out for the decode header's HD (128)");
    return 2u * 2u * 16u * (uint32_t)HD_ * 2u;
}
constexpr uint32_t SLM_BYTES = slm_bytes<rd::HD>();   // 16 KB
constexpr uint32_t SLM_BUF = SLM_BYTES / 2u;
constexpr uint32_t SLM_ROW = (uint32_t)rd::HD * 2u;

struct RowTab {
    const int32_t* bt[N_ROWS_MAX];
    int32_t kv_len[N_ROWS_MAX];
    int32_t sp_end[N_ROWS_MAX];
    int32_t spc[N_ROWS_MAX];
    int32_t n_splits[N_ROWS_MAX];
};

struct Common {
    const uint16_t* q; const uint16_t* kp; const uint16_t* vp;
    const float* rel_states; const float* rel_proj; const float* sink;
    const float* norm_alpha; uint16_t* o; float* part;
    int32_t n_q, n_kv, page_size, rel_extent;
};

ESIMD_INLINE rd::P1Args row_args(const Common& c, const RowTab& t, uint32_t r) {
    rd::P1Args a;
    a.q = c.q + (size_t)r * c.n_q * rd::HD;
    a.kp = c.kp; a.vp = c.vp; a.block_table = t.bt[r];
    a.rel_states = c.rel_states != nullptr ? c.rel_states + (size_t)r * c.n_q * rd::N_REL : nullptr;
    a.rel_proj = c.rel_proj;
    a.part_out = c.part + (size_t)r * ROW_FLOATS;
    a.part_max = a.part_out + rd::PART_OUT_FLOATS;
    a.part_sum = a.part_max + rd::PART_MAX_FLOATS;
    a.kv_len = t.kv_len[r]; a.lo = 0; a.n_kv = c.n_kv; a.page_size = c.page_size;
    a.rel_extent = c.rel_extent;
    a.sp_first = 0; a.sp_total_end = t.sp_end[r]; a.spc = t.spc[r];
    return a;
}

// Same bf16 -> f32 widening as rd::ld_bf16_row, from SLM.
ESIMD_INLINE es::simd<float, rd::HD> slm_bf16_row(uint32_t off) {
    es::simd<uint16_t, rd::HD> r = es::slm_block_load<uint16_t, rd::HD>(off);
    es::simd<uint32_t, rd::HD> w = r;
    w = w << 16;
    return w.template bit_cast_view<float>().read();
}

// phase1_core K/V source for stage A: the group's n threads copy the sub-page's
// 16 K and 16 V rows (from row 0's block table: the prefix page ids are equal in
// every row's table) into SLM buffer (sp & 1), then barrier. All threads of the
// group walk the same sub-pages (one split inside the prefix), so each reaches
// every barrier. Buffer b is rewritten two sub-pages later; a thread can only
// get there after the next barrier, which no thread passes before every thread
// finished reading b.
struct SharedKv {
    const rd::P1Args& a;
    const int32_t* bt0;
    uint32_t kvh, tid, nthr, base;
    ESIMD_INLINE SharedKv(const rd::P1Args& a_, const int32_t* bt0_, uint32_t kvh_, uint32_t tid_, uint32_t nthr_)
        : a(a_), bt0(bt0_), kvh(kvh_), tid(tid_), nthr(nthr_), base(0) {}
    ESIMD_INLINE void page(int32_t sp) {
        base = ((uint32_t)sp & 1u) * SLM_BUF;
        const int32_t page_start = sp * 16;
        const int32_t pi = page_start / a.page_size;
        const int32_t slot = page_start - pi * a.page_size;
        const int32_t blk = bt0[pi];
        const size_t row0 = (size_t)(uint32_t)blk * (uint32_t)a.page_size + (uint32_t)slot;
        const uint16_t* kb = a.kp + (row0 * a.n_kv + kvh) * rd::HD;
        const uint16_t* vb = a.vp + (row0 * a.n_kv + kvh) * rd::HD;
        for (uint32_t j = tid; j < 32u; j += nthr) {
            const uint32_t rr = j & 15u;
            const uint16_t* src = (j < 16u ? kb : vb) + (size_t)rr * a.n_kv * rd::HD;
            es::simd<uint16_t, rd::HD> raw = es::block_load<uint16_t, rd::HD>(src);
            es::slm_block_store<uint16_t, rd::HD>(base + j * SLM_ROW, raw);
        }
        es::barrier();
    }
    ESIMD_INLINE es::simd<float, rd::HD> k(int i) const { return slm_bf16_row(base + (uint32_t)(15 - i) * SLM_ROW); }
    ESIMD_INLINE es::simd<float, rd::HD> v(int i) const { return slm_bf16_row(base + (uint32_t)(31 - i) * SLM_ROW); }
    ESIMD_INLINE void page_end() {}
};

// Grow-only partial scratch: ROW_FLOATS per row (the solo per-call layout,
// S_CAP splits per head), separate from the solo path's scratch.
inline float* scratch(sycl::queue& queue, int n_rows) {
    static std::mutex mu;
    static float* buf = nullptr;
    static int rows = 0;
    static sycl::queue* owner = nullptr;
    static sycl::context* owner_ctx = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (buf != nullptr && owner == &queue && *owner_ctx == queue.get_context() && rows >= n_rows) return buf;
    if (buf != nullptr) {
        // A cascade still in flight on this in-order queue may read the old buffer.
        if (owner == &queue) queue.wait();
        sycl::free(buf, *owner_ctx);
        delete owner_ctx;
        buf = nullptr; owner = nullptr; owner_ctx = nullptr; rows = 0;
    }
    buf = sycl::malloc_device<float>(ROW_FLOATS * (size_t)n_rows, queue);
    if (buf != nullptr) {
        owner = &queue;
        owner_ctx = new sycl::context(queue.get_context());
        rows = n_rows;
    }
    return buf;
}

// Same switch as the solo entry (sdp_hd128_bf16_causal_lgrf.cpp): with
// LAIATH_SDP_RELBIAS_DECODE_SPLIT=0 the solo call runs the flash kernel, whose
// bits the cascade does not reproduce, so the cascade declines (rc 1).
inline bool cascade_split_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("LAIATH_SDP_RELBIAS_DECODE_SPLIT");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

#ifdef LAIATH_CASCADE_HD128_NEGCTL
// Negative-control build only (never set by build.rs): a head dim other than the
// decode header's must fail the static_assert in slm_bytes.
constexpr uint32_t NEGCTL_SLM = slm_bytes<120>();
#endif

} // namespace cascade_hd128

// q, o: [n_rows, n_q_heads, 128] bf16 (row r = co-batched decode row r, q_len 1).
// norm_alpha: [n_q_heads, 128] f32, shared by all rows.
// kv_lens: HOST array [n_rows]; row r attends positions [0, kv_lens[r]) with its
//   query at kv_lens[r] - 1 (the solo call's kv_len).
// kv_pool_k / kv_pool_v: the shared paged pool [blocks * page_size, n_kv, 128] bf16.
// block_tables: HOST array [n_rows] of DEVICE pointers, row r's page table
//   (ceil(kv_lens[r] / page_size) <= n_blocks_per_session entries used).
// prefix_blocks: leading pages whose ids are equal in every row's table (caller
//   contract; stage A reads row 0's ids); prefix_blocks * page_size must not
//   exceed any kv_lens[r]. 0 = no sharing (stage B only, still exact).
// rel_states: [n_rows, n_q_heads, 16] f32 or null; rel_proj [rel_extent][16] f32
//   or null (both or neither); sink: [n_rows, n_q_heads] f32 or null.
// window: must be 0 (global applications; SWA layers stay per row).
// shared_splits_out: HOST, nullable; receives the splits per kv head served by
//   stage A (0 = the shared fast tier did not engage).
// Returns 0 = submitted (async on the in-order queue); 1 = shape not served,
// nothing launched: the caller runs the per-row solo call
// (laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf, q_len 1,
// kv_len = kv_lens[r]) for every row; -1 = invalid argument or launch error.
extern "C" LAIATH_LGRF_API
int laiath_sdp_cascade_relbias_sink_paged_hd128(
    const uint16_t* q, uint16_t* o, const float* norm_alpha,
    int n_rows, const int32_t* kv_lens, int n_q_heads, int n_kv_heads,
    const uint16_t* kv_pool_k, const uint16_t* kv_pool_v,
    const int32_t* const* block_tables, int page_size, int n_blocks_per_session,
    int prefix_blocks,
    const float* rel_states, const float* rel_proj, int rel_extent,
    const float* sink, int window, int* shared_splits_out)
{
    namespace ch = cascade_hd128;
    namespace rd = sdp_relbias_decode;
    namespace es = sycl::ext::intel::esimd;
    const char* who = "sdp_cascade_relbias_sink_paged_hd128";
    if (shared_splits_out != nullptr) *shared_splits_out = 0;
    if (q == nullptr || o == nullptr || norm_alpha == nullptr || kv_lens == nullptr ||
        kv_pool_k == nullptr || kv_pool_v == nullptr || block_tables == nullptr) {
        std::fprintf(stderr, "[LAIATH-CASCADE] %s: null pointer\n", who);
        return -1;
    }
    if ((rel_states == nullptr) != (rel_proj == nullptr) ||
        (rel_states != nullptr && rel_extent <= 0) || rel_extent < 0 || window < 0) {
        std::fprintf(stderr, "[LAIATH-CASCADE] %s: bad bias args (rel_extent=%d window=%d)\n", who, rel_extent, window);
        return -1;
    }
    if (page_size < 16 || (page_size % 16) != 0 || n_blocks_per_session <= 0 || prefix_blocks < 0) {
        std::fprintf(stderr, "[LAIATH-CASCADE] %s: page_size=%d n_blocks_per_session=%d prefix_blocks=%d\n",
                     who, page_size, n_blocks_per_session, prefix_blocks);
        return -1;
    }
    // Not served (fallback = per-row solo calls): SWA, a head layout the decode
    // header does not serve, more rows than the kernel tables hold, split path off.
    if (window != 0 || n_rows < 1 || n_rows > ch::N_ROWS_MAX ||
        !rd::eligible(1, n_q_heads, n_kv_heads) || !ch::cascade_split_enabled()) {
        return 1;
    }
    ch::RowTab tab;
    int min_kv = 0x7fffffff, max_splits = 0;
    bool same_spc = true;
    for (int r = 0; r < n_rows; r++) {
        const int kv = kv_lens[r];
        if (kv < 1 || block_tables[r] == nullptr ||
            ((int64_t)kv + page_size - 1) / page_size > (int64_t)n_blocks_per_session) {
            std::fprintf(stderr, "[LAIATH-CASCADE] %s: row %d kv_len=%d table=%p (n_blocks_per_session=%d)\n",
                         who, r, kv, (const void*)block_tables[r], n_blocks_per_session);
            return -1;
        }
        const rd::Plan pl = rd::make_plan(kv, 0, n_kv_heads);
        tab.bt[r] = block_tables[r];
        tab.kv_len[r] = kv; tab.sp_end[r] = pl.sp_end; tab.spc[r] = pl.spc; tab.n_splits[r] = pl.n_splits;
        if (pl.spc != tab.spc[0]) same_spc = false;
        if (kv < min_kv) min_kv = kv;
        if (pl.n_splits > max_splits) max_splits = pl.n_splits;
    }
    for (int r = n_rows; r < ch::N_ROWS_MAX; r++) {
        tab.bt[r] = nullptr; tab.kv_len[r] = 0; tab.sp_end[r] = 0; tab.spc[r] = 0; tab.n_splits[r] = 0;
    }
    if ((int64_t)prefix_blocks * page_size > (int64_t)min_kv) {
        std::fprintf(stderr, "[LAIATH-CASCADE] %s: prefix_blocks=%d x page %d exceeds min kv_len %d\n",
                     who, prefix_blocks, page_size, min_kv);
        return -1;
    }
    // Stage A: whole splits inside the prefix, only when every row splits the KV
    // at the same boundaries (equal spc; sp_first is 0 for window 0).
    const int prefix_sub_pages = prefix_blocks * (page_size / 16);
    const int n_shared = (n_rows >= 2 && same_spc) ? prefix_sub_pages / tab.spc[0] : 0;
    const int max_tail = max_splits - n_shared;
    try {
        auto& queue = get_queue_cascade();
        float* part = ch::scratch(queue, n_rows);
        if (part == nullptr) {
            std::fprintf(stderr, "[LAIATH-CASCADE] %s: scratch alloc failed (%d rows), per-row fallback\n", who, n_rows);
            return 1;
        }
        ch::Common c;
        c.q = q; c.kp = kv_pool_k; c.vp = kv_pool_v; c.rel_states = rel_states; c.rel_proj = rel_proj;
        c.sink = sink; c.norm_alpha = norm_alpha; c.o = o; c.part = part;
        c.n_q = n_q_heads; c.n_kv = n_kv_heads; c.page_size = page_size; c.rel_extent = rel_extent;
        const uint32_t nkv = (uint32_t)n_kv_heads;
        if (n_shared > 0) {
            const uint32_t nthr = (uint32_t)n_rows;
            const size_t groups = (size_t)nkv * (size_t)n_shared;
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * nthr), sycl::range<1>(nthr)),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        es::slm_init<ch::SLM_BYTES>();
                        const uint32_t g = (uint32_t)it.get_group(0);
                        const uint32_t r = (uint32_t)it.get_local_id(0);
                        const uint32_t kvh = g % nkv;
                        const uint32_t split = g / nkv;
                        const rd::P1Args a = ch::row_args(c, tab, r);
                        ch::SharedKv src(a, tab.bt[0], kvh, r, nthr);
                        rd::phase1_core(a, kvh, split, src);
                    });
            });
        }
        if (max_tail > 0) {
            const uint32_t per_row = nkv * (uint32_t)max_tail;
            const int32_t first = n_shared;
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::range<1>((size_t)n_rows * per_row), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    const uint32_t id = (uint32_t)idx[0];
                    const uint32_t r = id / per_row;
                    const uint32_t rem = id % per_row;
                    const int32_t split = first + (int32_t)(rem / nkv);
                    if (split >= tab.n_splits[r]) return;
                    const rd::P1Args a = ch::row_args(c, tab, r);
                    rd::phase1_body(a, rem % nkv + nkv * (uint32_t)split);
                });
            });
        }
        const uint32_t per_row2 = (uint32_t)n_q_heads * 4u;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>((size_t)n_rows * per_row2), [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                const uint32_t id = (uint32_t)idx[0];
                const uint32_t r = id / per_row2;
                rd::P2Args a2;
                a2.part_out = c.part + (size_t)r * ch::ROW_FLOATS;
                a2.part_max = a2.part_out + rd::PART_OUT_FLOATS;
                a2.part_sum = a2.part_max + rd::PART_MAX_FLOATS;
                a2.sink = c.sink != nullptr ? c.sink + (size_t)r * c.n_q : nullptr;
                a2.norm_alpha = c.norm_alpha;
                a2.o = c.o + (size_t)r * c.n_q * rd::HD;
                a2.n_splits = tab.n_splits[r];
                rd::phase2_body(a2, id % per_row2);
            });
        });
        if (shared_splits_out != nullptr) *shared_splits_out = n_shared;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] %s error: %s\n", who, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-CASCADE] %s error: %s\n", who, e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-CASCADE] %s unknown foreign exception\n", who);
        return -1;
    }
}
