// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer IQ3_XXS m-row verify GEMVs (speculative-verify forward, m = 1..16 rows, f32 x in, f32 y out, IQ3_XXS
// weight [nrows, ncols / 256, 98] read in place exactly as GGUF stores it). New symbols only (main DLL):
//   laiath_muse_glimmer_verify_iq3xxs_qgate_pair  (two 4096 x 6656 weights: attn q, attn output gate)
//   laiath_muse_glimmer_verify_iq3xxs_attn_out    (6656 x 4096)
//   laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up (two 19968 x 6656 weights: ffn gate, ffn up)
//   laiath_muse_glimmer_verify_iq3xxs_ffn_down    (6656 x 19968)
// Layout: input f32 [m, ncols] row-major, output f32 [m, nrows] row-major (pair entries: one output per weight).
// rc 0 ok; -1 declined before any launch (shape other than the entry's, m outside 1..16, a null pointer or a pointer
// not 4-byte aligned; outputs untouched); -2..-4 on an exception (as the m = 1 decode entries).
//
// Existing entries considered and rejected (reuse before new):
//   - laiath_dequant_matvec_iq_m (shared, dequant_matvec_iq.cpp): m <= IQ_MROW_MAX (8) while the verify width reaches
//     16; at these IQ3_XXS shapes it runs the decode body once per row (m launches, the weight read m times, the
//     one-pass-per-token design the verify plan rejects); its rows equal the shared decode entry, not the muse m = 1
//     entries the AR decode runs for q + gate, attn output and ffn gate + up. Raising its m cap is a change to a
//     shared kernel family and would still not read the weight once.
//   - laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in (prefill GEMM, LGRF DLL): considered, excluded as a verify entry
//     (it serves M >= 2 only, rc 1 otherwise while a tail round runs m = 1, and it holds process-wide scratch behind a
//     mutex; its DPAS rows are not the AR decode rows).
//   - the muse m = 1 decode entries (esimd_dequant_matvec.cpp): one input row per launch; this file keeps their
//     per-thread arithmetic and adds the row loop.
//
// Work split: a work-group of KT = ncols / 512 threads owns RPW consecutive rows of one weight; thread t owns block
// pair t (196 B) of every row and its 512-column x slice. Per weight row the thread loads and decodes its block pair
// once (signed grid values and the eight sub-block scales, kept in registers), then for each input row r < m loads
// the x slice of row r, forms the per-thread partial with the decode entries' exact operation sequence and stores it
// to SLM slot (row, r, t). After one barrier the partials of every (row, r) are combined in a fixed order:
//   SEQ  (q + gate, attn output, ffn gate + up): p_0 + p_1 + ... + p_{KT-1} left to right, the order of
//        mg_iq3xxs_dec::Kernel / ChunkKernel (the muse m = 1 decode entries);
//   TREE (ffn down): reduce<float> over 64 lanes with lanes >= KT zeroed, the order of iq3xxs_rr_esimd (the body
//        laiath_dequant_matvec_iq3_xxs runs at 6656 x 19968, which the AR decode uses for ffn down).
//
// NUMERICS: row r's result depends only on input row r and the weight (no term crosses rows, the per-row operation
// sequence and summation order are compile-time functions of (nrows, ncols), never of m, the work-group or the
// weight slot), no atomics, so reruns are byte-identical and row r is bit-identical to the AR decode entry of the
// same op on input row r (q + gate: laiath_muse_glimmer_iq3xxs_decode_m1_pair; attn output: _decode_m1_attn_out;
// ffn gate + up: _decode_m1_ffn_gate_up; ffn down: laiath_dequant_matvec_iq3_xxs). Built with the deterministic fp
// flags of build.rs (no contraction, no reassociation), the same flags as those entries.
// Not tuned for speed: the x slice of row r is reloaded per weight row (L1-resident); the perf child owns tuning.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

namespace mg_vfy {
// IQ3_XXS grid, verbatim copy of mg_iq3xxs_dec::GRID in esimd_dequant_matvec.cpp (ggml iq3xxs_grid).
constexpr uint32_t GRID[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

constexpr uint32_t SLM_GRID = 0;      // f32 grid: 256 entries x 4 floats
constexpr uint32_t SLM_PART = 4096;   // partials (row, r, t) start after the grid
constexpr int MMAX = 16;              // largest m (row slots per weight row in SLM)

// Expands grid quarter C (entries 64 C .. 64 C + 63) into SLM as 4 floats per entry.
template <int C>
ESIMD_INLINE void fill_grid() {
    simd<uint32_t, 64> g;
#pragma unroll
    for (int j = 0; j < 64; ++j) g[j] = GRID[C * 64 + j];
    simd<float, 256> o;
#pragma unroll
    for (int k = 0; k < 4; ++k) o.template select<64, 4>(k) = convert<float>((g >> (8 * k)) & 0xffu);
#pragma unroll
    for (int q = 0; q < 4; ++q)
        slm_block_store<float, 64>(SLM_GRID + C * 1024 + q * 256, o.template select<64, 1>(64 * q));
}

struct Consts {
    simd<uint32_t, 64> hs;   // 28 - 4 * (lane & 1): moves nibble h of the sign byte to bits 28..31
    simd<uint32_t, 32> sh;   // 7 * (j & 3): shift of the j-th 7-bit sign index in its aux word
};

// Decodes one 98 B block (D = dword view of the loaded data, OB = u16 index of d inside D) into the signed grid values
// W (SoA: W[k][lane] = weight 4 * lane + k of the block, before the sub-block scale) and the per-lane scale db64.
// Same operations as mg_iq3xxs_dec::blk up to the product.
template <int OB>
ESIMD_INLINE void decode(simd<uint32_t, 32>& D, simd<float, 256>& W, simd<float, 64>& db64, const Consts& c) {
    simd<uint16_t, 64> S = D.template bit_cast_view<uint16_t>();
    simd<uint8_t, 64> qb = S.template select<32, 1>(OB + 1).template bit_cast_view<uint8_t>();
    simd<uint32_t, 64> goff = convert<uint32_t>(qb);

    simd<uint16_t, 8> aeh = S.template select<8, 2>(OB + 33);
    simd<uint16_t, 8> aoh = S.template select<8, 2>(OB + 34);
    simd<uint32_t, 8> aux = convert<uint32_t>(aeh) | (convert<uint32_t>(aoh) << 16);

    simd<sycl::half, 64> Sh = D.template bit_cast_view<sycl::half>();
    simd<sycl::half, 1> dh = Sh.template select<1, 1>(OB);
    simd<float, 8> dd = convert<float>(dh).template replicate_w<8, 1>(0);
    simd<float, 8> dbv = (convert<float>(aux >> 28) + 0.5f) * dd * 0.5f;
    db64 = dbv.template replicate_vs_w_hs<8, 1, 8, 0>(0);

    simd<uint32_t, 32> aux32 = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    simd<uint32_t, 32> s7 = (aux32 >> c.sh) & 127u;
    simd<uint32_t, 32> sg = s7 | ((cbit(s7) & 1u) << 7);
    simd<uint32_t, 64> u = sg.template replicate_vs_w_hs<32, 1, 2, 0>(0) << c.hs;

    goff <<= 4;
    simd<float, 256> G = slm_gather<float, 256, 4>(goff);  // SoA: G[k][lane] = grid byte k of weight group lane
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        simd<uint32_t, 64> m = (u << (3 - k)) & 0x80000000u;
        simd<uint32_t, 64> gk = G.template select<64, 1>(64 * k).template bit_cast_view<uint32_t>();
        simd<uint32_t, 64> wi = gk ^ m;
        W.template select<64, 1>(64 * k) = wi.template bit_cast_view<float>();
    }
}

// 256 x values of one block (xp, natural order), permuted into the SoA order of W: xs[k][lane] = xp[4 * lane + k].
ESIMD_INLINE void load_x(simd<float, 256>& xs, const float* xp) {
    simd<float, 256> xb;
#pragma unroll
    for (int q = 0; q < 4; ++q) xb.template select<64, 1>(64 * q) = block_load<float, 64>(xp + 64 * q);
#pragma unroll
    for (int k = 0; k < 4; ++k) xs.template select<64, 1>(64 * k) = xb.template select<64, 4>(k);
}

// acc += (sum over k of W[k] * xs[k], k ascending) * db64: the product sequence of mg_iq3xxs_dec::blk.
ESIMD_INLINE void dot(simd<float, 64>& acc, simd<float, 256>& W, simd<float, 64>& db64, simd<float, 256>& xs) {
    simd<float, 64> t;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        simd<float, 64> wk = W.template select<64, 1>(64 * k);
        simd<float, 64> xk = xs.template select<64, 1>(64 * k);
        if (k == 0) t = wk * xk;
        else t += wk * xk;
    }
    acc += t * db64;
}

struct Slot {
    simd<uint32_t, 32> a;
    simd<uint32_t, 32> b;
};

ESIMD_INLINE void issue(Slot& s, const uint8_t* p8) {
    const uint32_t* p = (const uint32_t*)p8;
    s.a = block_load<uint32_t, 32>(p);        // bytes [0, 128) of the block pair
    s.b = block_load<uint32_t, 32>(p + 17);   // bytes [68, 196): ends at the end of the pair
}

// One weight row j of the work-group (block pair in s) against input rows 0..m-1: decode once, one partial per row.
// Partial (j, r, t) goes to SLM float index (j * MMAX + r) * KTS + t.
ESIMD_INLINE void row(Slot& s, int j, int m, const float* xt, int ncols, int KTS, int t, const Consts& cs) {
    simd<float, 256> W0, W1;
    simd<float, 64> d0, d1;
    decode<0>(s.a, W0, d0, cs);     // block 2t: d at byte 0 of the first load
    decode<15>(s.b, W1, d1, cs);    // block 2t + 1: d at byte 98 = byte 30 of the second load
    for (int r = 0; r < m; ++r) {
        const float* xp = xt + (size_t)r * (size_t)ncols;
        simd<float, 64> acc = 0.f;
        simd<float, 256> xs;
        load_x(xs, xp);
        dot(acc, W0, d0, xs);
        load_x(xs, xp + 256);
        dot(acc, W1, d1, xs);
        const float p = reduce<float>(acc, std::plus<>());
        slm_scalar_store<float>(SLM_PART + (uint32_t)((j * MMAX + r) * KTS + t) * 4u, p);
    }
}

// KT block-pair threads per row, RPW rows per work-group, NR rows per weight; TREE selects the combine order (above).
template <int KT, int RPW, int NR, bool TREE>
struct Kernel {
    static constexpr int NC = KT * 512;
    static constexpr size_t ROWB = (size_t)KT * 196;   // bytes per weight row = ncols / 256 * 98
    static constexpr int NW = NR / RPW;                // work-groups per weight
    static constexpr int KTS = (KT + 3) & ~3;          // partial stride of one (row, r) in floats
    static constexpr uint32_t PARTB = (uint32_t)(RPW * MMAX * KTS) * 4u + (TREE ? 64u * 4u : 0u);  // + 64-lane read slack
    static constexpr uint32_t SLM_TOTAL = SLM_PART + PARTB;
    static_assert(KT >= 4, "threads 0..3 fill the four grid quarters");
    static_assert(RPW >= 2 && RPW % 2 == 0, "two-slot load ring walks rows in pairs");
    static_assert(NR % RPW == 0, "no row tail: RPW must divide the rows of a weight");
    static_assert(SLM_TOTAL <= 65536, "SLM budget of one work-group");
    static_assert(!TREE || KT <= 64, "TREE combines at most 64 partials");
    static_assert(TREE || KTS == 8 || KTS == 16, "SEQ reads the KT partials of a (row, r) as one 8- or 16-float block");

    const uint8_t* w0;
    const uint8_t* w1;
    const float* x;
    float* y0;
    float* y1;
    int m;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const int g = (int)it.get_group(0);
        const bool second = g >= NW;                       // uniform per work-group
        const uint8_t* w = second ? w1 : w0;
        float* y = second ? y1 : y0;
        const uint32_t wgrow0 = (uint32_t)(second ? g - NW : g) * RPW;
        const uint8_t* wp = w + (size_t)wgrow0 * ROWB + (size_t)t * 196;
        const float* xt = x + (size_t)t * 512;

        Slot sA, sB;
        issue(sA, wp);  // first DRAM loads do not wait for the table

        switch (t) {
            case 0: fill_grid<0>(); break;
            case 1: fill_grid<1>(); break;
            case 2: fill_grid<2>(); break;
            case 3: fill_grid<3>(); break;
            default: break;
        }

        Consts cs;
        {
            simd<uint32_t, 64> e(0, 1);
            cs.hs = 28 - 4 * (e & 1);
            simd<uint32_t, 32> j(0, 1);
            cs.sh = (j & 3) * 7;
        }

        barrier();  // grid table visible

        // Ring of two slots: the loads of row j + 1 are in flight while row j is computed.
        for (int j = 0; j < RPW; j += 2) {
            issue(sB, wp + (size_t)(j + 1) * ROWB);
            row(sA, j, m, xt, NC, KTS, t, cs);
            if (j + 2 < RPW) issue(sA, wp + (size_t)(j + 2) * ROWB);
            row(sB, j + 1, m, xt, NC, KTS, t, cs);
        }

        fence<memory_kind::local>();
        barrier();  // every partial (j, r, t) of the work-group stored; the SLM is not written again

        const int items = RPW * m;
        for (int i = t; i < items; i += KT) {
            const int j = i / m;
            const int r = i - j * m;
            const uint32_t off = SLM_PART + (uint32_t)((j * MMAX + r) * KTS) * 4u;
            float s;
            if constexpr (TREE) {
                // 64 floats from (j, r)'s first partial; lanes >= KT belong to the next slot (or slack): masked
                simd<float, 64> v = slm_block_load<float, 64>(off);
                simd<uint32_t, 64> lane(0, 1);
                simd<float, 64> v2 = merge(v, simd<float, 64>(0.f), lane < (uint32_t)KT);
                s = reduce<float>(v2, std::plus<>());
            } else {
                simd<float, KTS> v = slm_block_load<float, KTS>(off);
                s = v[0];
#pragma unroll
                for (int tt = 1; tt < KT; ++tt) s += v[tt];
            }
            block_store<float, 1>(y + (size_t)r * NR + wgrow0 + (uint32_t)j, simd<float, 1>(s));
        }
    }
};

// nweights 1: weight 0 only (no work-group reads w1 / y1); nweights 2: both.
template <int KT, int RPW, int NR, bool TREE>
inline void launch(sycl::queue& q, const void* w0, const void* w1, const float* x, float* y0, float* y1, int m,
                   int nweights) {
    using K = Kernel<KT, RPW, NR, TREE>;
    const size_t nwg = (size_t)K::NW * (size_t)nweights;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * KT, KT), K{(const uint8_t*)w0, (const uint8_t*)w1, x, y0, y1, m});
    });
}

inline bool aligned4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0; }
inline bool m_ok(int m) { return m >= 1 && m <= MMAX; }
}  // namespace mg_vfy

#define MG_VFY_TRY_END(NAME)                                                              \
    catch (const sycl::exception& e) {                                                    \
        std::fprintf(stderr, "[LAIATH] " NAME " error: %s\n", e.what());                  \
        return -2;                                                                        \
    } catch (const std::exception& e) {                                                   \
        std::fprintf(stderr, "[LAIATH] " NAME " error: %s\n", e.what());                  \
        return -3;                                                                        \
    } catch (...) {                                                                       \
        std::fprintf(stderr, "[LAIATH] " NAME " unknown foreign exception\n");            \
        return -4;                                                                        \
    }

// Verify attn q and attn output gate: two IQ3_XXS 4096 x 6656 weights, one shared x [m, 6656], one launch
// (KT 13, RPW 32: 256 work-groups). Row r of output0 / output1 is bit-identical to
// laiath_muse_glimmer_iq3xxs_decode_m1_pair on input row r.
extern "C" LAIATH_API
int laiath_muse_glimmer_verify_iq3xxs_qgate_pair(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (attn q)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (attn output gate)
    const float* input,    // f32 [m, ncols], read by both
    float*       output0,  // f32 [m, nrows] = input . weight0^T
    float*       output1,  // f32 [m, nrows] = input . weight1^T
    int m, int nrows, int ncols)
{
    using namespace mg_vfy;
    if (nrows != 4096 || ncols != 6656 || !m_ok(m)) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned4(output0) || !aligned4(output1))
        return -1;
    try {
        launch<13, 32, 4096, false>(get_queue(), weight0, weight1, input, output0, output1, m, 2);
        return 0;
    } MG_VFY_TRY_END("muse_glimmer_verify_iq3xxs_qgate_pair")
}

// Verify attn output: one IQ3_XXS 6656 x 4096 weight (KT 8, RPW 32: 208 work-groups). Row r is bit-identical to
// laiath_muse_glimmer_iq3xxs_decode_m1_attn_out on input row r.
extern "C" LAIATH_API
int laiath_muse_glimmer_verify_iq3xxs_attn_out(
    const void*  weight,   // IQ3_XXS [nrows, ncols / 256, 98]
    const float* input,    // f32 [m, ncols]
    float*       output,   // f32 [m, nrows]
    int m, int nrows, int ncols)
{
    using namespace mg_vfy;
    if (nrows != 6656 || ncols != 4096 || !m_ok(m)) return -1;
    if (!weight || !input || !output) return -1;
    if (!aligned4(weight) || !aligned4(input) || !aligned4(output)) return -1;
    try {
        launch<8, 32, 6656, false>(get_queue(), weight, weight, input, output, output, m, 1);
        return 0;
    } MG_VFY_TRY_END("muse_glimmer_verify_iq3xxs_attn_out")
}

// Verify ffn gate and ffn up: two IQ3_XXS 19968 x 6656 weights, one shared x [m, 6656], one launch (KT 13, RPW 32:
// 1248 work-groups). Row r of output0 / output1 is bit-identical to laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up
// on input row r.
extern "C" LAIATH_API
int laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn gate)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn up)
    const float* input,    // f32 [m, ncols], read by both
    float*       output0,  // f32 [m, nrows] = input . weight0^T
    float*       output1,  // f32 [m, nrows] = input . weight1^T
    int m, int nrows, int ncols)
{
    using namespace mg_vfy;
    if (nrows != 19968 || ncols != 6656 || !m_ok(m)) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned4(output0) || !aligned4(output1))
        return -1;
    try {
        launch<13, 32, 19968, false>(get_queue(), weight0, weight1, input, output0, output1, m, 2);
        return 0;
    } MG_VFY_TRY_END("muse_glimmer_verify_iq3xxs_ffn_gate_up")
}

// Verify ffn down: one IQ3_XXS 6656 x 19968 weight (KT 39, RPW 16: 416 work-groups, TREE combine). Row r is
// bit-identical to laiath_dequant_matvec_iq3_xxs (iq3xxs_rr_esimd body) on input row r.
extern "C" LAIATH_API
int laiath_muse_glimmer_verify_iq3xxs_ffn_down(
    const void*  weight,   // IQ3_XXS [nrows, ncols / 256, 98]
    const float* input,    // f32 [m, ncols]
    float*       output,   // f32 [m, nrows]
    int m, int nrows, int ncols)
{
    using namespace mg_vfy;
    if (nrows != 6656 || ncols != 19968 || !m_ok(m)) return -1;
    if (!weight || !input || !output) return -1;
    if (!aligned4(weight) || !aligned4(input) || !aligned4(output)) return -1;
    try {
        launch<39, 16, 6656, true>(get_queue(), weight, weight, input, output, output, m, 1);
        return 0;
    } MG_VFY_TRY_END("muse_glimmer_verify_iq3xxs_ffn_down")
}

#ifdef LAIATH_MG_VFY_NEGATIVE_CONTROL
// Negative control: RPW 24 does not divide 4096 rows, and KT 9 gives a 12-float partial stride that is not an 8- or
// 16-float block, so both instantiations must fail a static_assert.
template struct mg_vfy::Kernel<13, 24, 4096, false>;
template struct mg_vfy::Kernel<9, 32, 4096, false>;
#endif
