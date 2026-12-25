// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// KD-6 fused DPAS gate/up + SwiGLU for the q4e MoE prefill (IQ2_S / IQ2_XXS / IQ1_M experts, bf16 in / out),
// LGRF DLL half of laiath_esimd_moe_gate_up_swiglu_iq_dpas (esimd_dequant_iq2.cpp). The main-DLL FFI entry
// validates the arguments, uploads the codebook (iq_grids_device) and calls
// laiath_esimd_moe_gate_up_swiglu_iq_dpas_lgrf for shapes with 16 row groups per work-group (nrows % 128 == 0,
// e.g. the q4e expert N = 640); other shapes keep IqMoeGateUpDpasKernel in the main DLL.
//
// This TU is in the LGRF DLL because its spir64 (JIT) image is linked from the TU objects directly, so the B70 JIT
// honours the kernel's grf_size<256> property (the gate and up accumulators of up to 8 x 16-token groups need
// 256 GRF); in the main DLL's -fsycl-link image the property is dropped.
//
// Per-task body (kernel_optimizer ko-q4e-gateup-iqdpas-r1 node 10): a leader tile covers a same-expert tile pair
// (<= 128 tokens, compile-time live-group ladder NG = 1..8), each 8x16 weight half is decoded once per tile pair,
// gate and up share one k-loop, the x group tiles are staged once per 64-k chunk in SLM (double-buffered, split
// barrier) and feed both dpas, decode of one 16-element k-step goes straight to bf16 bits (hardware f32 -> bf16
// RNE; IQ2 grid sign applied to the rounded bf16 by XOR).
//
// Schedule and decode (kernel_optimizer ko-q4e-gateup-iqdpas-r2 node 3):
//   * persistent grid of min(n_tiles * wg_per_tile, resident) work-groups (resident = EUs / 4 = 2 WGs per Xe core
//     at 256 GRF). Each WG copies the codebook to SLM once and builds (deterministically, identical in every WG) a
//     heavy-first order of the leader units among the first GU_CAP tiles (key = (8 - NG) << 16 | tile, rank by
//     pairwise count), then loops: thread 0 draws one atomic ticket per task, broadcast through SLM + barrier;
//     tickets cover the tail tiles (>= GU_CAP, natural order) first and the sorted head units (heavy first) last;
//   * a task = (unit, 128-row block); every output is written by exactly one task, whatever WG draws it;
//   * the counter is one device word per (queue, context), owned by the launcher (iq_dpas_ticket). Each WG makes
//     exactly one over-the-end draw, so a launch draws total + n_wg values; the WG that draws the last one
//     (total + n_wg - 1) stores 0, leaving the word at 0 for the next launch on the same in-order queue;
//   * IQ2 decode on a word-major raw block ([word][8 rows] u16: every per-row field is a register region read),
//     d * 0.25 folded into the hoisted block scale (exact: power-of-two scale of an fp16 value), one 32-lane
//     d32 codebook gather per half; IQ1_M keeps the row-major load and the IqMoeGateUpDpasKernel decode.
// K order (consecutive 16-element k-steps, k ascending, one fp32 accumulator per output), decoded bf16 weight
// values, SwiGLU and bf16 RNE epilogue are those of IqMoeGateUpDpasKernel: output bit-identical to it and
// independent of the grid size and of which WG ran a task.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#pragma clang fp reciprocal(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

// Device helpers (IqTraits, IqGridN, iq_load_rows8, iq_block_d8, iq_decode_half8, iq_f32_to_bf16, iq_dpas_local)
// without the main-DLL FFI entries.
#define LAIATH_IQ2_DEVICE_HELPERS_ONLY 1
#include "esimd_dequant_iq2.cpp"
#undef LAIATH_IQ2_DEVICE_HELPERS_ONLY

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

namespace {

constexpr int GU_TT = 8;                        // 16-token groups per thread tile (a same-expert tile pair)
constexpr int GU_WG = 16;                       // threads per work-group (staging assumes 16)
constexpr int GU_CK = 64;                       // k per staged chunk (4 k-steps of 16)
constexpr int GU_GRPB = 2048;                   // per 16-token group per chunk: 4 ksteps x [8 kpair][16 token] u32
constexpr int GU_BUFB = 8 * GU_GRPB;            // one x buffer: 8 groups = 16 KB
constexpr int GU_CAP = 16;                      // head tiles whose leader units are sorted heavy-first (one 16-lane chunk)

template <int DT, int TT>
struct IqMoeGateUpDpasSlmKernel {
    static_assert(TT == 8, "pairing assumes 128 tokens per thread tile");
    static_assert(IqGridN<DT>::N % 32 == 0, "codebook size must be a multiple of 32");
    static constexpr int GN = IqGridN<DT>::N;
    static constexpr uint32_t XB = (uint32_t)GN * 8u;       // x staging base in SLM (after codebook)
    using RawT = simd<uint16_t, 8 * IQ_PW<DT>>;
    const uint8_t* const* gate_ptrs;
    const uint8_t* const* up_ptrs;
    const int* tiles;           // n_tiles x {slot, off, nt}
    const int* tok_idx;
    const uint64_t* grids;
    const uint16_t* x;          // bf16 [*, ncols]
    uint16_t* gu;               // bf16 [n_pairs, nrows]
    int nrows, ncols, wg_per_tile, n_tiles;
    uint32_t* ticket;           // persistent-grid work counter (device, once-allocated, self-resetting)
    int n_wg;                   // launched persistent work-groups

    // f32 -> bf16 bits, hardware round-to-nearest-even.
    static ESIMD_INLINE simd<uint16_t, 128> gu_cvt(simd<float, 128> v) {
        simd<iq_bf16, 128> b = v;
        return b.template bit_cast_view<uint16_t>();
    }

    // ---- node 3: SoA raw block (word-major [PW][8 rows]) + regioned field reads, hoisted scales ----
    // Raw block of 8 rows as [word][row] u16: word W of all 8 rows is one contiguous 16 B register row, so every
    // per-row field (grid index byte, sign byte, qh/scale byte, ...) is a plain register region read instead of
    // an 8-way indirect byte gather. Pad words re-read the block's last word (reads stay inside the block).
    static ESIMD_INLINE RawT sk_load8(const uint16_t* base, uint32_t row_bytes, uint32_t boff) {
        if constexpr (DT == DT_IQ1_M) return iq_load_rows8<DT>(base, row_bytes, boff);   // row-contiguous gathers (coalesced) win for IQ1_M
        constexpr int NW = IQ_NW<DT>;
        constexpr int PW = IQ_PW<DT>;
        RawT out;
        simd<uint32_t, 32> lane(0, 1);
        simd<uint32_t, 32> roff = (lane & 7u) * row_bytes + boff;
#pragma unroll
        for (int j = 0; j < PW / 4; ++j) {
            simd<uint32_t, 32> w = (lane >> 3) + (uint32_t)(4 * j);
            w.merge(simd<uint32_t, 32>(NW - 1), w > (uint32_t)(NW - 1));
            out.template select<32, 1>(32 * j) = gather<uint16_t, 32>(base, roff + w * 2u);
        }
        return out;
    }

    // Per-row scale base of the block: IQ2 formats return d * 0.25 (exact power-of-two, folded into the hoisted
    // scale so the per-half scale is d4 * (0.5 + x), bit-equal to (d * (0.5 + x)) * 0.25), IQ1_M returns d.
    static ESIMD_INLINE simd<float, 8> sk_block_d(const RawT& bw_in) {
        RawT bw = bw_in;
        if constexpr (DT == DT_IQ1_M) {
            return iq_block_d8<DT>(bw);
        } else {
            simd<float, 8> d = iq_half8_to_f32(simd<uint16_t, 8>(bw.template select<8, 1>(0)));
            return d * 0.25f;
        }
    }

    // Codebook gather: one 32-lane d32 gather (lane = (row, l2, half)) returns the 8 grid bytes of every (row, l2)
    // entry already in natural [lane][8 bytes] order (no 64-bit interleave moves).
    static ESIMD_INLINE simd<uint32_t, 32> gather_entries(simd<uint32_t, 16> idx) {
        simd<uint32_t, 32> l32(0, 1);
        simd<uint32_t, 32> ad = (simd<uint32_t, 32>(idx.template replicate_vs_w_hs<16, 1, 2, 0>(0)) << 3) + ((l32 & 1) << 2);
        return slm_gather<uint32_t, 32>(ad);
    }

    // Decode split in two stages so the SLM codebook gather of the next half can be issued ahead of the
    // convert/scale/round chain of the current one.
    struct DStage {
        simd<uint32_t, 32> g;      // 8 grid bytes per (row, l2) lane = 2 dwords, natural [lane][8] order
        simd<float, 8> sc8;        // per-row scale of this half
        simd<uint16_t, 16> sb;     // IQ2: sign byte per lane
        simd<float, 16> delta;     // IQ1_M: +-0.125 per lane
    };

    // Stage A: raw block fields -> codebook gather, scale, sign/delta.
    template <int KS>
    static ESIMD_INLINE DStage dec_a(RawT& bw, simd<float, 8> d, int IB) {
        constexpr int PW = IQ_PW<DT>;
        auto bb = bw.template bit_cast_view<uint8_t>();
        simd<uint32_t, 16> lane(0, 1);
        simd<uint32_t, 16> l2 = lane & 1;
        DStage st;
        if constexpr (DT == DT_IQ2_S) {
            simd<uint32_t, 16> q = bb.template select<16, 1>((1 + 2 * IB + KS) * 16);
            simd<uint32_t, 8> qhw = bw.template select<8, 1>((33 + (IB >> 1)) * 8);
            simd<uint32_t, 8> qh8 = qhw >> (uint32_t)(8 * (IB & 1));
            simd<uint32_t, 16> qh = qh8.template replicate_vs_w_hs<8, 1, 2, 0>(0);
            simd<uint32_t, 16> idx = q | ((qh << (8 - 4 * KS - 2 * l2)) & 0x300);
            st.g = gather_entries(idx);
            st.sb = bb.template select<16, 1>((17 + 2 * IB + KS) * 16);
            simd<uint32_t, 8> scw = bw.template select<8, 1>((37 + (IB >> 1)) * 8);
            simd<uint32_t, 8> sc = scw >> (uint32_t)(8 * (IB & 1) + 4 * KS);
            st.sc8 = d * (0.5f + simd<float, 8>(sc & 0xf));
            st.delta = simd<float, 16>(0.0f);   // IQ1_M-only field: defined so the returned DStage copy reads no uninitialized lanes
        } else if constexpr (DT == DT_IQ2_XXS) {
            simd<uint32_t, 16> idx = bb.template select<16, 1>((1 + 4 * IB + KS) * 16);
            simd<uint32_t, 8> lo = bw.template select<8, 1>((3 + 4 * IB) * 8);
            simd<uint32_t, 8> hi = bw.template select<8, 1>((4 + 4 * IB) * 8);
            simd<uint32_t, 8> aux = lo | (hi << 16);
            st.sc8 = d * (0.5f + simd<float, 8>(aux >> 28));
            simd<uint32_t, 16> ar = aux.template replicate_vs_w_hs<8, 1, 2, 0>(0);
            simd<uint32_t, 16> s7 = (ar >> (14 * KS + 7 * l2)) & 127;
            simd<uint32_t, 16> par = s7 ^ (s7 >> 4);
            par ^= par >> 2;
            par ^= par >> 1;
            st.sb = s7 | ((par & 1) << 7);   // == KSIGNS_IQ2XS[s7]
            st.g = gather_entries(idx);
            st.delta = simd<float, 16>(0.0f);   // IQ1_M-only field (see the IQ2_S branch)
        } else {
            static_assert(DT == DT_IQ1_M, "dec_a: unsupported dtype");
            simd<uint32_t, 16> q = bb.template select<16, 1>((2 * IB + KS) * 16);
            simd<uint32_t, 8> hw = bw.template select<8, 1>((16 + IB) * 8);
            simd<uint32_t, 8> h8 = hw >> (uint32_t)(8 * KS);
            simd<uint32_t, 16> h = h8.template replicate_vs_w_hs<8, 1, 2, 0>(0);
            simd<uint32_t, 16> idx = q | ((h << (8 - 4 * l2)) & 0x700);
            simd<uint32_t, 16> dmask = simd<uint32_t, 16>(0x08) << (4 * l2);
            st.delta = simd<float, 16>(0.125f);
            st.delta.merge(simd<float, 16>(-0.125f), (h & dmask) != 0);
            st.g = gather_entries(idx);
            simd<uint32_t, 8> s = bw.template select<8, 1>((24 + (IB >> 1)) * 8);
            const int SH = 6 * (IB & 1) + 3 * KS;
            st.sc8 = d * simd<float, 8>(2 * ((s >> SH) & 7) + 1);
            st.sb = simd<uint16_t, 16>(uint16_t(0));   // IQ2-only field: defined so the returned DStage copy reads no uninitialized lanes
        }
        return st;
    }

    // Stage B: gathered grid bytes -> bf16 bits [8][16] (u8 -> f32, scale, hardware RNE, IQ2 sign XOR).
    static ESIMD_INLINE simd<uint16_t, 128> dec_b(DStage st) {
        if constexpr (DT == DT_IQ1_M) {
            simd<int8_t, 128> gi = st.g.template bit_cast_view<int8_t>();
            simd<float, 128> gf = gi;
            gf += st.delta.template replicate_vs_w_hs<16, 1, 8, 0>(0);
#pragma unroll
            for (int r = 0; r < 8; ++r) gf.template select<16, 1>(r * 16) = simd<float, 16>(gf.template select<16, 1>(r * 16)) * (float)st.sc8[r];
            return gu_cvt(gf);
        } else {
            simd<uint8_t, 128> gb = st.g.template bit_cast_view<uint8_t>();
            simd<float, 128> gf = gb;
#pragma unroll
            for (int r = 0; r < 8; ++r) gf.template select<16, 1>(r * 16) = simd<float, 16>(gf.template select<16, 1>(r * 16)) * (float)st.sc8[r];
            simd<uint16_t, 128> r = gu_cvt(gf);
            simd<uint16_t, 128> sbx = st.sb.template replicate_vs_w_hs<16, 1, 8, 0>(0);
            simd<uint16_t, 128> el(0, 1);
            r ^= (sbx << (simd<uint16_t, 128>(15) - (el & 7))) & 0x8000;
            return r;
        }
    }

    // IQ1_M keeps the row-major raw layout and the baseline f32 decode (measured faster than the SoA form for it).
    template <int KS>
    static ESIMD_INLINE simd<uint16_t, 128> gu_dec_old(const RawT& bw_in, simd<float, 8> d, int IB) {
        return gu_cvt(iq_decode_half8<DT, KS>(bw_in, d, IB));
    }

    template <int NG>
    ESIMD_INLINE void body(int lid, int blk, const uint8_t* gw, const uint8_t* uw, int offA, int ntA, int offB, int tc) const {
        constexpr int BB = IqTraits<DT>::BLOCK_BYTES;
        constexpr int NQ = (NG + 1) / 2;
        const int n0 = (blk * GU_WG + lid) * 8;
        const int nb = ncols / IQ_QK;
        const uint32_t row_bytes = (uint32_t)nb * BB;
        const uint16_t* gbase = (const uint16_t*)(gw + (size_t)n0 * row_bytes);
        const uint16_t* ubase = (const uint16_t*)(uw + (size_t)n0 * row_bytes);
        const uint32_t* x32 = (const uint32_t*)x;

        // WG-cooperative x staging: thread lid = (ph, s): kslice s = lid & 7 (8 k = 16 B of each token row),
        // group parity ph = lid >> 3 (handles groups 2q+ph). The SOA gather result [j][token] is the
        // transposed (VNNI) B layout: one 256 B block store at group*2048 + s*256.
        const int ks_ = lid & 7;
        const int ph = (lid >> 3) & 1;
        simd<uint16_t, 16 * NQ> xoff;  // token row index of this thread's groups' virtual tokens (clamped)
        {
            simd<uint32_t, 16> m16(0, 1);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                simd<uint32_t, 16> mm = m16 + (uint32_t)((2 * q + ph) * 16);
                mm.merge(simd<uint32_t, 16>((uint32_t)(tc - 1)), mm > (uint32_t)(tc - 1));
                simd<uint32_t, 16> p = (uint32_t)offA + mm;
                simd<uint32_t, 16> pb = (uint32_t)offB + mm - (uint32_t)ntA;
                p.merge(pb, mm >= (uint32_t)ntA);
                simd<int, 16> row = gather<int, 16>(tok_idx, p * 4u);
                xoff.template select<16, 1>(q * 16) = simd<uint16_t, 16>(row);
            }
        }
        simd<uint32_t, 128> st;  // two q slots at a time
        auto load_q = [&](int c, auto Q_, int sl) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            constexpr int q = decltype(Q_)::value;
            if constexpr (q < NQ) {
                constexpr bool full = (2 * q + 1 < NG);
                if (full || ph == 0)
                    st.template select<64, 1>(sl * 64) = xesimd::lsc_gather<uint32_t, 4, xesimd::lsc_data_size::u32,
                        xesimd::cache_hint::cached, xesimd::cache_hint::cached, 16, uint32_t>(
                        x32, simd<uint32_t, 16>(xoff.template select<16, 1>(q * 16)) * ((uint32_t)ncols * 2u) + ((uint32_t)c * (uint32_t)(GU_CK * 2) + (uint32_t)ks_ * 16u));
            }
        };
        auto store_q = [&](uint32_t bufoff, auto Q_, int sl) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            constexpr int q = decltype(Q_)::value;
            if constexpr (q < NQ) {
                constexpr bool full = (2 * q + 1 < NG);
                if (full || ph == 0)
                    slm_block_store<uint32_t, 64>(XB + bufoff + (uint32_t)((2 * q + ph) * GU_GRPB + ks_ * 256),
                                                  st.template select<64, 1>(sl * 64));
            }
        };
        using Q0 = std::integral_constant<int, 0>;
        using Q1 = std::integral_constant<int, 1>;
        using Q2 = std::integral_constant<int, 2>;
        using Q3 = std::integral_constant<int, 3>;
        auto load_h0 = [&](int c) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { load_q(c, Q0{}, 0); load_q(c, Q1{}, 1); };
        auto load_h1 = [&](int c) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { load_q(c, Q2{}, 0); load_q(c, Q3{}, 1); };
        auto store_h0 = [&](uint32_t o) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { store_q(o, Q0{}, 0); store_q(o, Q1{}, 1); };
        auto store_h1 = [&](uint32_t o) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { store_q(o, Q2{}, 0); store_q(o, Q3{}, 1); };
        load_h0(0);
        store_h0(0u);
        load_h1(0);
        store_h1(0u);
        // The split barrier carries no memory fence: chunk 0's SLM stores must be complete before the signal
        // that the first wait (hc = 0) pairs with, as in the loop below.
        sycl::ext::intel::esimd::fence<sycl::ext::intel::esimd::memory_kind::local,
                                       sycl::ext::intel::esimd::fence_flush_op::none,
                                       sycl::ext::intel::esimd::fence_scope::group>();
        xesimd::split_barrier<xesimd::split_barrier_action::signal>();

        simd<float, 128 * NG> ag(0.0f), au(0.0f);
        const int nchunk_last = 4 * nb - 1;
        simd<uint16_t, 128> abg0, abu0, abg1, abu1;

        // one k-step: dpas of the decoded gate/up weight tiles against the staged x groups at SLM offset o
        auto dpas_step = [&](simd<uint16_t, 128>& cg, simd<uint16_t, 128>& cu, uint32_t o) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            simd<iq_bf16, 128> a_g = cg.template bit_cast_view<iq_bf16>();
            simd<iq_bf16, 128> a_u = cu.template bit_cast_view<iq_bf16>();
#pragma unroll
            for (int tt = 0; tt < NG; ++tt) {
                simd<uint32_t, 128> raw = slm_block_load<uint32_t, 128>(o + (uint32_t)(tt * GU_GRPB));
                simd<iq_bf16, 256> b_t = raw.template bit_cast_view<iq_bf16>();
                ag.template select<128, 1>(tt * 128) = xmx_ns::dpas<8, 8, float, float, iq_bf16, iq_bf16>(
                    simd<float, 128>(ag.template select<128, 1>(tt * 128)), b_t, a_g);
                au.template select<128, 1>(tt * 128) = xmx_ns::dpas<8, 8, float, float, iq_bf16, iq_bf16>(
                    simd<float, 128>(au.template select<128, 1>(tt * 128)), b_t, a_u);
            }
        };
        // cache prefetch of the 3 lines that can hold one 256-block of the 8 gate and 8 up rows
        auto gu_prefetch = [&](int bnx) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            simd<uint32_t, 8> ro(0, 1);
            ro = ro * row_bytes + (uint32_t)bnx * (uint32_t)BB;
            constexpr auto DSZ = xesimd::lsc_data_size::u32;
            constexpr auto CH1 = xesimd::cache_hint::cached;
            constexpr auto CH2 = xesimd::cache_hint::cached;
            xesimd::lsc_prefetch<uint32_t, 1, DSZ, CH1, CH2, 8>((const uint32_t*)gbase, ro & ~3u);
            xesimd::lsc_prefetch<uint32_t, 1, DSZ, CH1, CH2, 8>((const uint32_t*)gbase, (ro + 64u) & ~3u);
            xesimd::lsc_prefetch<uint32_t, 1, DSZ, CH1, CH2, 8>((const uint32_t*)gbase, (ro + (uint32_t)(BB - 1)) & ~3u);
            xesimd::lsc_prefetch<uint32_t, 1, DSZ, CH1, CH2, 8>((const uint32_t*)ubase, ro & ~3u);
            xesimd::lsc_prefetch<uint32_t, 1, DSZ, CH1, CH2, 8>((const uint32_t*)ubase, (ro + 64u) & ~3u);
            xesimd::lsc_prefetch<uint32_t, 1, DSZ, CH1, CH2, 8>((const uint32_t*)ubase, (ro + (uint32_t)(BB - 1)) & ~3u);
        };
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            gu_prefetch((b + 1 < nb) ? (b + 1) : (nb - 1));
            RawT wg_w = sk_load8(gbase, row_bytes, (uint32_t)b * BB);
            RawT wu_w = sk_load8(ubase, row_bytes, (uint32_t)b * BB);
            const simd<float, 8> dg = sk_block_d(wg_w);
            const simd<float, 8> du = sk_block_d(wu_w);
#pragma unroll 1
            for (int hc = 0; hc < 4; ++hc) {
                int cn = 4 * b + hc + 1;
                cn = cn < nchunk_last ? cn : nchunk_last;  // last chunk: harmless re-stage of itself
                load_h0(cn);
                xesimd::split_barrier<xesimd::split_barrier_action::wait>();
                const uint32_t cur = XB + (uint32_t)((hc & 1) * GU_BUFB);
                const uint32_t nxt = (uint32_t)((1 - (hc & 1)) * GU_BUFB);
#pragma unroll 1
                for (int ibl = 0; ibl < 2; ++ibl) {
                    const int ib = hc * 2 + ibl;
                    const uint32_t sb = cur + (uint32_t)(ibl * 1024);
                    if constexpr (DT == DT_IQ1_M) {
                        abg0 = gu_dec_old<0>(wg_w, dg, ib);
                        abu0 = gu_dec_old<0>(wu_w, du, ib);
                        dpas_step(abg0, abu0, sb);
                        if (nrows > 0) {  // always true (checked by the FFI); opaque to the compiler: basic-block break
                            abg1 = gu_dec_old<1>(wg_w, dg, ib);
                            abu1 = gu_dec_old<1>(wu_w, du, ib);
                            dpas_step(abg1, abu1, sb + 512u);
                        }
                    } else if constexpr (NG >= 8) {
                        abg0 = dec_b(dec_a<0>(wg_w, dg, ib));
                        abu0 = dec_b(dec_a<0>(wu_w, du, ib));
                        dpas_step(abg0, abu0, sb);
                        if (nrows > 0) {  // always true (checked by the FFI); opaque to the compiler: basic-block break
                            abg1 = dec_b(dec_a<1>(wg_w, dg, ib));
                            abu1 = dec_b(dec_a<1>(wu_w, du, ib));
                            dpas_step(abg1, abu1, sb + 512u);
                        }
                    } else {
                        DStage sg0 = dec_a<0>(wg_w, dg, ib);
                        DStage su0 = dec_a<0>(wu_w, du, ib);
                        DStage sg1 = dec_a<1>(wg_w, dg, ib);
                        DStage su1 = dec_a<1>(wu_w, du, ib);
                        abg0 = dec_b(sg0);
                        abu0 = dec_b(su0);
                        dpas_step(abg0, abu0, sb);
                        if (nrows > 0) {  // always true (checked by the FFI); opaque to the compiler: basic-block break
                            abg1 = dec_b(sg1);
                            abu1 = dec_b(su1);
                            dpas_step(abg1, abu1, sb + 512u);
                        }
                    }
                    if (ibl == 0) { store_h0(nxt); load_h1(cn); }
                    else store_h1(nxt);
                }
                sycl::ext::intel::esimd::fence<sycl::ext::intel::esimd::memory_kind::local,
                                               sycl::ext::intel::esimd::fence_flush_op::none,
                                               sycl::ext::intel::esimd::fence_scope::group>();
                xesimd::split_barrier<xesimd::split_barrier_action::signal>();
            }
        }
        xesimd::split_barrier<xesimd::split_barrier_action::wait>();  // pairs the last signal
#pragma unroll
        for (int tt = 0; tt < NG; ++tt) {
            simd<float, 128> g = ag.template select<128, 1>(tt * 128);
            simd<float, 128> u = au.template select<128, 1>(tt * 128);
            simd<float, 128> hv = g / (1.0f + sycl::ext::intel::esimd::exp(-g)) * u;
            simd<uint16_t, 128> hb = iq_f32_to_bf16<128>(hv);
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const int j = tt * 16 + m;
                if (j < tc) {
                    const int row = j < ntA ? offA + j : offB + (j - ntA);
                    block_store<uint16_t, 8>(gu + (size_t)row * nrows + n0,
                                             simd<uint16_t, 8>(hb.template select<8, 16>(m)));
                }
            }
        }
    }


    // ---- persistent-grid scheduling ----
    static constexpr int CAP = GU_CAP;
    static constexpr uint32_t KEYB = XB + 2u * GU_BUFB;         // [CAP] u32 sort keys
    static constexpr uint32_t ORDB = KEYB + 1024u; // [CAP] u32 heavy-first unit order
    static constexpr uint32_t TKB = ORDB + 1024u;  // 16 B ticket slot (+16 pad)
    static constexpr uint32_t LB = TKB + 32u;                   // unit count L
    static constexpr uint32_t ARGB = LB + 32u;                  // loop-only kernel args stashed in SLM (64 B)
    static constexpr uint32_t SLM_BYTES = ARGB + 64u;

    // One task: 128-row block blk of the unit led by tile ti (leader_known: a head unit, already a leader).
    ESIMD_INLINE void run_task(int lid, int ti, int blk, bool leader_known, const int* tiles, const uint8_t* const* gate_ptrs,
                               const uint8_t* const* up_ptrs, int n_tiles) const {
        const int slot = tiles[3 * ti + 0];
        if (!leader_known) {
            int pos = 0;
#pragma unroll 1
            for (int j = ti; j > 0 && tiles[3 * (j - 1) + 0] == slot; --j) ++pos;
            if (pos & 1) return;  // follower: covered by the leader
        }
        const bool paired = (ti + 1 < n_tiles) && (tiles[3 * (ti + 1) + 0] == slot);
        const int offA = tiles[3 * ti + 1];
        const int ntA = tiles[3 * ti + 2] > 0 ? tiles[3 * ti + 2] : 0;
        const int offB = paired ? tiles[3 * (ti + 1) + 1] : 0;
        const int ntB = paired ? (tiles[3 * (ti + 1) + 2] > 0 ? tiles[3 * (ti + 1) + 2] : 0) : 0;
        const int tc = ntA + ntB;
        if (tc <= 0) return;

        if (gate_ptrs[slot] == nullptr || up_ptrs[slot] == nullptr) {
            const int n0 = (blk * GU_WG + lid) * 8;
#pragma unroll 1
            for (int t = 0; t < tc; ++t) {
                const int row = t < ntA ? offA + t : offB + (t - ntA);
                block_store<uint16_t, 8>(gu + (size_t)row * nrows + n0, simd<uint16_t, 8>(0));
            }
            return;
        }
        switch ((tc + 15) >> 4) {
            case 1: body<1>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
            case 2: body<2>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
            case 3: body<3>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
            case 4: body<4>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
            case 5: body<5>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
            case 6: body<6>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
            case 7: body<7>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
            default: body<8>(lid, blk, gate_ptrs[slot], up_ptrs[slot], offA, ntA, offB, tc); break;
        }
    }

    // Heavy-first order of the leader units among tiles [0, min(n_tiles, CAP)): thread lid classifies tiles
    // [16 lid, 16 lid + 16), keys go to SLM, every thread ranks its 16 keys against all keys (pairwise count; the
    // result is identical in every WG), and scatters the tile ids to ORDB[rank]. Returns the number of units L.
    __attribute__((noinline)) SYCL_ESIMD_FUNCTION int build_order(int lid) const {
        const int nh = n_tiles < CAP ? n_tiles : CAP;
        simd<uint32_t, 16> lane(0, 1);
        simd<uint32_t, 16> key(0xFFFFFFFFu);
        const int ti0 = lid * 16;
        if (ti0 < nh) {
            simd<uint32_t, 16> tj = lane + (uint32_t)ti0;
            simd_mask<16> val = tj < (uint32_t)nh;
            simd<uint32_t, 16> o3 = tj * 12u;
            simd<int, 16> zi(0);
            simd<int, 16> slot_j = gather<int, 16>(tiles, o3, val, zi);
            simd<int, 16> nt_j = gather<int, 16>(tiles, o3 + 8u, val, zi);
            simd_mask<16> hasprev = val & (tj > 0u);
            simd<int, 16> slot_p = gather<int, 16>(tiles, (tj - 1u) * 12u, hasprev, zi);
            simd_mask<16> hasnext = val & ((tj + 1u) < (uint32_t)n_tiles);
            simd<int, 16> slot_n = gather<int, 16>(tiles, (tj + 1u) * 12u, hasnext, zi);
            simd<int, 16> nt_n = gather<int, 16>(tiles, (tj + 1u) * 12u + 8u, hasnext, zi);
            simd_mask<16> same_prev = hasprev & (slot_p == slot_j);
            simd<int, 16> st(0, 1);
            st.merge(simd<int, 16>(-1), same_prev);  // run start inside the chunk, else -1
            simd<int, 32> w(-1);
            w.select<16, 1>(16) = st; st = max(st, simd<int, 16>(w.select<16, 1>(15)));
            w.select<16, 1>(16) = st; st = max(st, simd<int, 16>(w.select<16, 1>(14)));
            w.select<16, 1>(16) = st; st = max(st, simd<int, 16>(w.select<16, 1>(12)));
            w.select<16, 1>(16) = st; st = max(st, simd<int, 16>(w.select<16, 1>(8)));
            int s0 = ti0;
            {
                const int sl0 = tiles[3 * ti0];
#pragma unroll 1
                while (s0 > 0 && tiles[3 * (s0 - 1)] == sl0) --s0;
            }
            simd<int, 16> start = st + ti0;
            start.merge(simd<int, 16>(s0), st < 0);
            simd<int, 16> pos = simd<int, 16>(tj) - start;
            simd_mask<16> leader = val & ((pos & 1) == 0);
            simd_mask<16> paired = leader & hasnext & (slot_n == slot_j);
            simd<int, 16> ntA = nt_j; ntA.merge(simd<int, 16>(0), nt_j < 0);
            simd<int, 16> ntB = nt_n; ntB.merge(simd<int, 16>(0), nt_n < 0);
            ntB.merge(simd<int, 16>(0), !paired);
            simd<int, 16> tc = ntA + ntB;
            simd<int, 16> ng = (tc + 15) >> 4;
            ng.merge(simd<int, 16>(8), ng > 8);
            simd<uint32_t, 16> k = ((simd<uint32_t, 16>(8) - simd<uint32_t, 16>(ng)) << 16) | tj;
            key.merge(k, leader & (tc > 0));
        }
        slm_block_store<uint32_t, 16>(KEYB + (uint32_t)lid * 64u, key);
        barrier();  // also orders the codebook stores
        simd<uint32_t, 16> rank(0u), cnt(0u);
        const int nch = (nh + 15) >> 4;
#pragma unroll 1
        for (int jc = 0; jc < nch; ++jc) {
            simd<uint32_t, 16> kj = slm_block_load<uint32_t, 16>(KEYB + (uint32_t)jc * 64u);
            cnt.merge(cnt + 1u, kj != 0xFFFFFFFFu);
            simd<uint32_t, 32> kk;
            kk.select<16, 1>(0) = kj;
            kk.select<16, 1>(16) = kj;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                simd<uint32_t, 16> rot = kk.select<16, 1>(r);
                rank.merge(rank + 1u, rot < key);
            }
        }
        simd<uint32_t, 16> tjv = lane + (uint32_t)ti0;
        slm_scatter<uint32_t, 16>(ORDB + rank * 4u, tjv, key != 0xFFFFFFFFu);
        uint32_t L = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) L += cnt[i];
        barrier();
        return (int)L;
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const int lid = (int)item.get_local_id(0);
        slm_init<SLM_BYTES>();
        const uint64_t* grid = grids + IqTraits<DT>::GRID_OFF;
        for (int c = lid; c < GN / 32; c += GU_WG)
            slm_block_store<uint64_t, 32>((uint32_t)c * 256u, block_load<uint64_t, 32>(grid + c * 32));
        // Loop-only kernel arguments live in SLM, not in registers across the body (256-GRF budget).
        if (lid == 0) {
            simd<uint64_t, 4> pm;
            pm[0] = (uint64_t)tiles; pm[1] = (uint64_t)gate_ptrs; pm[2] = (uint64_t)up_ptrs; pm[3] = (uint64_t)ticket;
            slm_block_store<uint64_t, 4>(ARGB, pm);
            simd<uint32_t, 4> im;
            im[0] = (uint32_t)n_tiles; im[1] = (uint32_t)wg_per_tile; im[2] = (uint32_t)n_wg; im[3] = 0u;
            slm_block_store<uint32_t, 4>(ARGB + 32u, im);
        }
        const int L = build_order(lid);
        if (lid == 0) slm_scalar_store<uint32_t>(LB, (uint32_t)L);
        barrier();
#pragma unroll 1
        for (;;) {
            simd<uint64_t, 4> pm = slm_block_load<uint64_t, 4>(ARGB);
            simd<uint32_t, 4> im = slm_block_load<uint32_t, 4>(ARGB + 32u);
            const int ntl = (int)im[0];
            const uint32_t wpt = im[1];
            const int ntail = ntl > CAP ? ntl - CAP : 0;
            const uint32_t total = wpt * (uint32_t)(ntail + (int)slm_scalar_load<uint32_t>(LB));
            if (lid == 0) {
                uint32_t* tk_ctr = (uint32_t*)(uint64_t)pm[3];
                simd<uint32_t, 1> old = atomic_update<atomic_op::add, uint32_t, 1>(
                    tk_ctr, simd<uint32_t, 1>(0u), simd<uint32_t, 1>(1u), simd_mask<1>(1));
                const uint32_t t = old[0];
                if (t == total + im[2] - 1u)
                    atomic_update<atomic_op::store, uint32_t, 1>(tk_ctr, simd<uint32_t, 1>(0u),
                                                                 simd<uint32_t, 1>(0u), simd_mask<1>(1));
                slm_scalar_store<uint32_t>(TKB, t);
            }
            barrier();
            const uint32_t t = slm_scalar_load<uint32_t>(TKB);
            barrier();  // every thread has read the slot before it is rewritten
            if (t >= total) break;
            // opaque per-iteration zero: makes the lid-derived task-independent vectors of the body loop-variant, so
            // they are not hoisted out of this loop and held in registers across the k-loop (256-GRF budget)
            const int lidv = lid + (int)(t >> 31);
            const int u = (int)(t / wpt);
            const int blk = (int)(t - (uint32_t)u * wpt);
            const int* tl = (const int*)(uint64_t)pm[0];
            const uint8_t* const* gp = (const uint8_t* const*)(uint64_t)pm[1];
            const uint8_t* const* upp = (const uint8_t* const*)(uint64_t)pm[2];
            if (u < ntail) run_task(lidv, CAP + u, blk, false, tl, gp, upp, ntl);
            else run_task(lidv, (int)slm_scalar_load<uint32_t>(ORDB + (uint32_t)(u - ntail) * 4u), blk, true, tl, gp, upp, ntl);
        }
        // Never taken (n_wg >= 1 at every launch; no memory is written). Code-generation anchor: the verified
        // kernel ended with a per-WG store here; without any store after the loop IGC (bmg, 256 GRF) builds the
        // IQ1_M kernel 33 % slower (ULT group_iq1m 0.320 -> 0.425 ms) and the IQ2_S spill grows 384 -> 512 B.
        if (lid == 0 && n_wg < 0) {
            simd<uint64_t, 4> v(7ull);
            block_store<uint64_t, 4>((uint64_t*)(ticket - 4096) + (size_t)item.get_group(0) * 4, v);
        }
    }
};

// Ticket counter of the persistent grid: one zeroed device word per (queue, context), allocated on the first launch
// on that queue. Launches on one in-order queue never overlap, so the word is 0 at every launch start (the last
// drawer of the previous launch reset it); two queues never share a word. Allocations are never freed (64 KB per
// queue; a context that is gone leaves its word unreachable). The list is heap-held so no destructor runs at exit.
struct IqDpasTicket {
    const void* queue;
    sycl::context ctx;
    uint32_t* word;
    int resident;
};

uint32_t* iq_dpas_ticket(sycl::queue& q, int* resident) {
    static std::mutex mu;
    static std::vector<IqDpasTicket>* list = new std::vector<IqDpasTicket>();
    std::lock_guard<std::mutex> lk(mu);
    const sycl::context ctx = q.get_context();
    for (const IqDpasTicket& t : *list) {
        if (t.queue == static_cast<const void*>(&q) && t.ctx == ctx) {
            *resident = t.resident;
            return t.word;
        }
    }
    // Own 64 KB allocation, counter in the middle: the atomics must not share a cache line (or a driver
    // sub-allocation) with the tile / token tables the kernel reads.
    uint32_t* base = sycl::malloc_device<uint32_t>(16384, q);
    if (base == nullptr) throw std::runtime_error("iq dpas ticket malloc_device failed");
    q.memset(base, 0, 16384 * sizeof(uint32_t)).wait();
    // 4 EUs per 16-thread 256-GRF WG (2 WGs per 8-EU Xe core)
    const int eus = (int)q.get_device().get_info<sycl::info::device::max_compute_units>();
    const int res = eus / 4 > 0 ? eus / 4 : 1;
    list->push_back(IqDpasTicket{static_cast<const void*>(&q), ctx, base + 8192, res});
    *resident = res;
    return base + 8192;
}

template <int DT>
void iq_dpas_fused_submit(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                          const void* const* up_ptrs, const int* tiles, int n_tiles, const int* tok_idx,
                          const void* x_bf16, void* gu_bf16, int nrows, int ncols) {
    const int wg_per_tile = (nrows / 8) / GU_WG;
    int resident = 1;
    uint32_t* const ticket = iq_dpas_ticket(q, &resident);
    const size_t want = (size_t)n_tiles * (size_t)wg_per_tile;
    const size_t groups = want < (size_t)resident ? want : (size_t)resident;
    sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * GU_WG, GU_WG), props,
                       IqMoeGateUpDpasSlmKernel<DT, GU_TT>{
                           (const uint8_t* const*)gate_ptrs, (const uint8_t* const*)up_ptrs, tiles, tok_idx,
                           grids, (const uint16_t*)x_bf16, (uint16_t*)gu_bf16, nrows, ncols, wg_per_tile, n_tiles,
                           ticket, (int)groups});
    });
}

}  // namespace

// Called only by laiath_esimd_moe_gate_up_swiglu_iq_dpas (main DLL) after its argument checks, with the
// active queue, the device codebook and iq_dpas_local(nrows / 8) == 16. Returns 0, -1/-2/-3, -4 bad dtype/shape.
// Tile contract (device data, not checked here): every tile nt <= 64 (a same-slot tile pair covers <= 128 pairs;
// pairs past 128 of a pair would be left unwritten; the q4e host split KD6_TILE = 64 meets it) and every
// tok_idx < 65536 (the staged row index is held as u16). The queue must be in-order (the ticket word is reused by
// the next launch on the same queue).
extern "C" LAIATH_LGRF_API int laiath_esimd_moe_gate_up_swiglu_iq_dpas_lgrf(
    void* queue, int dtype, const uint64_t* grids, const void* const* gate_ptrs, const void* const* up_ptrs,
    const int* tiles, int n_tiles, const int* tok_idx, const void* x_bf16, void* gu_bf16, int nrows, int ncols) {
    try {
        if (n_tiles <= 0) return 0;
        if (queue == nullptr || grids == nullptr || nrows <= 0 || (nrows % (8 * GU_WG)) != 0 || ncols <= 0 ||
            (ncols % IQ_QK) != 0) {
            std::fprintf(stderr, "[LAIATH-LGRF] iq dpas gate/up: bad args nrows=%d ncols=%d\n", nrows, ncols);
            return -4;
        }
        sycl::queue& q = *static_cast<sycl::queue*>(queue);
        switch (dtype) {
            case DT_IQ2_S:   iq_dpas_fused_submit<DT_IQ2_S>(q, grids, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx, x_bf16, gu_bf16, nrows, ncols); break;
            case DT_IQ2_XXS: iq_dpas_fused_submit<DT_IQ2_XXS>(q, grids, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx, x_bf16, gu_bf16, nrows, ncols); break;
            case DT_IQ1_M:   iq_dpas_fused_submit<DT_IQ1_M>(q, grids, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx, x_bf16, gu_bf16, nrows, ncols); break;
            default:
                std::fprintf(stderr, "[LAIATH-LGRF] iq dpas gate/up: unsupported dtype %d\n", dtype);
                return -4;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] iq dpas gate/up error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] iq dpas gate/up error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] iq dpas gate/up unknown foreign exception\n");
        return -3;
    }
}
