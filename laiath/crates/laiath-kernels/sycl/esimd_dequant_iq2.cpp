// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD IQ2_S (ggml 22), IQ2_XXS (16) and IQ1_M (29) dequant kernels for Intel Xe2 (BMG).
//
// Task K2 (.trellis/tasks/11-10-qwen38-flash-next-iq2xs-s1-quality/kernels/K2-design.md).
// Two entry families over RAW GGUF AOS super-blocks (256 elements per block):
//   1. laiath_esimd_dequant_matvec_{iq2_s,iq2_xxs,iq1_m}: y[nrows] = W[nrows, ncols] . x
//      (QUANT_KERNELS `matvec` rows; the per-expert fallback loop and any dense use).
//   2. laiath_esimd_moe_gate_up_swiglu_iq_grouped: routed gate/up experts, decode AND prefill.
//      act[out_row + t, n] = silu(Wg_e[n] . x[x_row + t]) * (Wu_e[n] . x[x_row + t])
//      for every chunk (slot e, x_row, out_row, nt); expert weights are addressed through
//      per-slot pointer arrays, so experts may live anywhere (VRAM hot tier, pinned host,
//      shard-mmap staging) as raw GGUF byte ranges.
//
// Existing entries considered (plan.md §7 "reuse before new kernel/FFI"):
//   - laiath_esimd_dequant_matvec_q6_k / _q8_0 (esimd_dequant_matvec.cpp) and the
//     QUANT_KERNELS per-dtype `matvec` hook: the hook IS per-dtype FFI (one symbol per format,
//     the decoder is inlined in each kernel); there is no dtype-switch matvec entry to extend.
//     The new matvec symbols are the new QUANT_KERNELS rows, same signature as q6_k.
//   - laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(_m) (esimd_moe_batched.cpp):
//     hard-wired to four Q4_K SOA plane pointer arrays; an IQ block is one AOS byte range with
//     a codebook gather, so it cannot be expressed through those planes.
//   - laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf (esimd_dpas_moe_ggemm_lgrf.cpp): Q4_0 SOA,
//     DPAS on int4, fixed M_TILE=16 (rows past 16 of a chunk are left unwritten). IQ codebook
//     values are not an int4 grid, so DPAS-int4 does not apply. The grouped entry here keeps the
//     (expert, t0, nt) chunk idea but loops token tiles inside, so any nt is fully written.
//
// Design: kernels/K2-design.md (fields 1-12). Skills: S-202 gemv-gguf-quant (VL/rows/
// accumulator pattern, standard GRF), sycl-esimd-build.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include "ffi.h"
#include "exec_ctx.h"
#include "esimd_iq2_grids.h"

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;
using iq_bf16 = sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();

namespace {

constexpr int IQ_QK = 256;
constexpr int DT_IQ2_XXS = 16;
constexpr int DT_IQ2_S = 22;
constexpr int DT_IQ1_M = 29;

template <int DT> struct IqTraits;
template <> struct IqTraits<DT_IQ2_XXS> { static constexpr int BLOCK_BYTES = 66; static constexpr int GRID_OFF = 0; };
template <> struct IqTraits<DT_IQ2_S>   { static constexpr int BLOCK_BYTES = 82; static constexpr int GRID_OFF = laiath_iq2::kIQ2XXS_GRID_N; };
template <> struct IqTraits<DT_IQ1_M>   { static constexpr int BLOCK_BYTES = 56; static constexpr int GRID_OFF = laiath_iq2::kIQ2XXS_GRID_N + laiath_iq2::kIQ2S_GRID_N; };

constexpr int GRID_TOTAL = laiath_iq2::kIQ2XXS_GRID_N + laiath_iq2::kIQ2S_GRID_N + laiath_iq2::kIQ1S_GRID_N;

// ---------------------------------------------------------------------------
// Device codebook: the three u64 grids concatenated in one device allocation,
// uploaded once per SYCL context (re-uploaded if the runtime queue's context changes).
// ---------------------------------------------------------------------------
const uint64_t* iq_grids_device(sycl::queue& q) {
    static std::mutex mu;
    static std::optional<sycl::context> ctx;
    LAIATH_EXEC_CTX_GUARD("esimd_dequant_iq2.cpp:base");  // KD2b: process-static device scratch, not per-card
    static uint64_t* base = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    sycl::context cur = q.get_context();
    if (base != nullptr && ctx.has_value() && *ctx == cur) return base;
    // A previous context's allocation (if any) is unreachable after a runtime reset; leaked (26 KB).
    uint64_t* p = sycl::malloc_device<uint64_t>(GRID_TOTAL, q);
    if (p == nullptr) throw std::runtime_error("iq grid malloc_device failed");
    q.memcpy(p, laiath_iq2::kIQ2XXS_GRID, sizeof(laiath_iq2::kIQ2XXS_GRID)).wait();
    q.memcpy(p + laiath_iq2::kIQ2XXS_GRID_N, laiath_iq2::kIQ2S_GRID, sizeof(laiath_iq2::kIQ2S_GRID)).wait();
    q.memcpy(p + laiath_iq2::kIQ2XXS_GRID_N + laiath_iq2::kIQ2S_GRID_N, laiath_iq2::kIQ1S_GRID,
             sizeof(laiath_iq2::kIQ1S_GRID)).wait();
    base = p;
    ctx = cur;
    return base;
}

ESIMD_INLINE float f16_bits_to_f32(uint32_t bits) {
    simd<uint16_t, 1> v = (uint16_t)bits;
    simd<sycl::half, 1> h = v.template bit_cast_view<sycl::half>();
    simd<float, 1> f = h;
    return f[0];
}

// Per-element sign multiplier for 32 elements (4 grid lanes x 8): sign byte of lane i applies
// bit j to element 8i+j (KMASK_IQ2XS). `sb` holds one sign byte per lane (32 lanes = 8 sub-blocks).
template <int IB>
ESIMD_INLINE void apply_signs32(simd<float, 32>& gf, const simd<uint32_t, 32>& sb) {
    simd<uint32_t, 32> el(0, 1);
    simd<uint32_t, 32> jm = simd<uint32_t, 32>(1) << (el & 7);
    simd<uint32_t, 32> s = sb.template replicate_vs_w_hs<4, 1, 8, 0>(IB * 4);
    simd_mask<32> neg = (s & jm) != 0;
    simd<float, 32> ng = -gf;
    gf.merge(ng, neg);
}

// GV2 form of apply_signs32 for an ALREADY SCALED gf: XOR the sign bit (bit j of the lane's sign
// byte -> element 8i+j). (-g) * s == -(g * s) exactly in IEEE fp32 (RNE is sign-symmetric), so
// scale-then-flip gives the bits merge-then-scale gives, with fewer instructions.
template <int IB>
ESIMD_INLINE void apply_signs32_xor(simd<float, 32>& gf, const simd<uint32_t, 32>& sb) {
    simd<uint32_t, 32> el(0, 1);
    simd<uint32_t, 32> sh = 31 - (el & 7);
    simd<uint32_t, 32> s = sb.template replicate_vs_w_hs<4, 1, 8, 0>(IB * 4);
    simd<uint32_t, 32> m = (s << sh) & 0x80000000u;
    simd<uint32_t, 32> u = gf.template bit_cast_view<uint32_t>();
    u ^= m;
    gf = u.template bit_cast_view<float>();
}

// ---------------------------------------------------------------------------
// Block decoders: one 256-element super-block (raw GGUF bytes) -> 256 fp32 weights,
// element order identical to laiath_model::dequant_ref::dequant_row. Every load stays inside
// [blk, blk + BLOCK_BYTES) (overlapping loads instead of a padded tail read).
// GV2 (task 12-11-qwen38-flash-iq2-mtp, perf round): the two raw loads (IqRaw / iq_load_raw) are
// split from the arithmetic (iq_decode_raw) so the GV2 kernel can issue block b+ks's loads before
// decoding block b; iq_decode_block = load + decode, the same operations in the same order (K2's
// arithmetic is unchanged).
// ---------------------------------------------------------------------------
template <int DT> struct IqRaw {
    static constexpr int N0 = (DT == DT_IQ1_M) ? 32 : 64;                                // [0, N0)
    static constexpr int OFF1 = (DT == DT_IQ2_S) ? 50 : ((DT == DT_IQ2_XXS) ? 34 : 24);  // [OFF1, OFF1+32)
    simd<uint8_t, N0> b0;
    simd<uint8_t, 32> b1;
};

template <int DT>
ESIMD_INLINE IqRaw<DT> iq_load_raw(const uint8_t* blk) {
    IqRaw<DT> r;
    r.b0 = block_load<uint8_t, IqRaw<DT>::N0>(blk, properties{alignment<1>});
    r.b1 = block_load<uint8_t, 32>(blk + IqRaw<DT>::OFF1, properties{alignment<1>});
    return r;
}

// XS = false: K2's operation order (merge the sign, then scale). XS = true (GV2 only): scale, then
// XOR the sign bit (apply_signs32_xor): the same fp32 bits, fewer instructions.
template <int DT, bool XS = false>
ESIMD_INLINE void iq_decode_raw(const IqRaw<DT>& raw, const uint64_t* grids, simd<float, IQ_QK>& w) {
    static_assert(DT == DT_IQ2_XXS || DT == DT_IQ2_S || DT == DT_IQ1_M,
                  "iq_decode_block: unsupported ggml dtype (K2 decodes IQ2_XXS=16, IQ2_S=22, IQ1_M=29)");
    const uint64_t* grid = grids + IqTraits<DT>::GRID_OFF;
    simd<uint32_t, 32> lane(0, 1);

    if constexpr (DT == DT_IQ2_S) {
        // d f16 [0,2) | qs[32] grid-low [2,34) | signs[32] [34,66) | qh[8] [66,74) | scales[8] [74,82)
        simd<uint8_t, 64> b0 = raw.b0;      // [0,64)
        simd<uint8_t, 32> b1 = raw.b1;      // [50,82)
        const float d = f16_bits_to_f32((uint32_t)b0[0] | ((uint32_t)b0[1] << 8));
        simd<uint32_t, 32> q = b0.template select<32, 1>(2);
        simd<uint32_t, 8> qh = b1.template select<8, 1>(16);
        simd<uint32_t, 8> sc = b1.template select<8, 1>(24);
        simd<uint32_t, 32> sb;
        sb.template select<16, 1>(0) = b0.template select<16, 1>(34);
        sb.template select<16, 1>(16) = b1.template select<16, 1>(0);
        simd<uint32_t, 32> h = qh.template replicate_vs_w_hs<8, 1, 4, 0>(0);
        simd<uint32_t, 32> sh = 8 - 2 * (lane & 3);
        simd<uint32_t, 32> idx = q | ((h << sh) & 0x300);
        simd<uint64_t, 32> g = gather<uint64_t, 32>(grid, idx * 8u);
        auto gb = g.template bit_cast_view<uint8_t>();
        simd<float, 8> dlo = d * (0.5f + simd<float, 8>(sc & 0xf)) * 0.25f;
        simd<float, 8> dhi = d * (0.5f + simd<float, 8>(sc >> 4)) * 0.25f;
#define LAIATH_IQ2S_SUB(IB)                                                     \
        {                                                                       \
            simd<float, 32> gf = simd<uint16_t, 32>(gb.template select<32, 1>(IB * 32)); \
            if constexpr (!XS) apply_signs32<IB>(gf, sb);                       \
            const float s_lo = dlo[IB];                                         \
            const float s_hi = dhi[IB];                                         \
            gf.template select<16, 1>(0) *= s_lo;                               \
            gf.template select<16, 1>(16) *= s_hi;                              \
            if constexpr (XS) apply_signs32_xor<IB>(gf, sb);                    \
            w.template select<32, 1>(IB * 32) = gf;                             \
        }
        LAIATH_IQ2S_SUB(0) LAIATH_IQ2S_SUB(1) LAIATH_IQ2S_SUB(2) LAIATH_IQ2S_SUB(3)
        LAIATH_IQ2S_SUB(4) LAIATH_IQ2S_SUB(5) LAIATH_IQ2S_SUB(6) LAIATH_IQ2S_SUB(7)
#undef LAIATH_IQ2S_SUB
    } else if constexpr (DT == DT_IQ2_XXS) {
        // d f16 [0,2) | 8 x { grid ids u8[4], aux1 u32 } [2,66)
        simd<uint8_t, 64> b0 = raw.b0;      // [0,64)
        simd<uint8_t, 32> b1 = raw.b1;      // [34,66)
        const float d = f16_bits_to_f32((uint32_t)b0[0] | ((uint32_t)b0[1] << 8));
        simd<uint32_t, 64> p;                       // payload bytes [2,66)
        p.template select<32, 1>(0) = b0.template select<32, 1>(2);
        p.template select<32, 1>(32) = b1.template select<32, 1>(0);
        simd<uint32_t, 32> idx = p.template replicate_vs_w_hs<8, 8, 4, 1>(0);
        simd<uint32_t, 8> aux = p.template select<8, 8>(4) | (p.template select<8, 8>(5) << 8) |
                                (p.template select<8, 8>(6) << 16) | (p.template select<8, 8>(7) << 24);
        simd<float, 8> db = d * (0.5f + simd<float, 8>(aux >> 28)) * 0.25f;
        simd<uint32_t, 32> ar = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
        simd<uint32_t, 32> s7 = (ar >> (7 * (lane & 3))) & 127;
        simd<uint32_t, 32> par = s7 ^ (s7 >> 4);
        par ^= par >> 2;
        par ^= par >> 1;
        simd<uint32_t, 32> sb = s7 | ((par & 1) << 7);   // == KSIGNS_IQ2XS[s7]
        simd<uint64_t, 32> g = gather<uint64_t, 32>(grid, idx * 8u);
        auto gb = g.template bit_cast_view<uint8_t>();
#define LAIATH_IQ2XXS_SUB(IB)                                                   \
        {                                                                       \
            simd<float, 32> gf = simd<uint16_t, 32>(gb.template select<32, 1>(IB * 32)); \
            if constexpr (!XS) apply_signs32<IB>(gf, sb);                       \
            const float s_db = db[IB];                                          \
            gf *= s_db;                                                         \
            if constexpr (XS) apply_signs32_xor<IB>(gf, sb);                    \
            w.template select<32, 1>(IB * 32) = gf;                             \
        }
        LAIATH_IQ2XXS_SUB(0) LAIATH_IQ2XXS_SUB(1) LAIATH_IQ2XXS_SUB(2) LAIATH_IQ2XXS_SUB(3)
        LAIATH_IQ2XXS_SUB(4) LAIATH_IQ2XXS_SUB(5) LAIATH_IQ2XXS_SUB(6) LAIATH_IQ2XXS_SUB(7)
#undef LAIATH_IQ2XXS_SUB
    } else {
        // IQ1_M: qs[32] [0,32) | qh[16] [32,48) | sc 4 x u16 [48,56) (top nibbles = f16 d)
        simd<uint8_t, 32> b0 = raw.b0;      // [0,32)
        simd<uint8_t, 32> b1 = raw.b1;      // [24,56)
        simd<uint32_t, 32> q = b0;
        simd<uint32_t, 16> qh = b1.template select<16, 1>(8);
        simd<uint32_t, 8> s8 = b1.template select<8, 1>(24);
        simd<uint32_t, 4> sc = s8.template select<4, 2>(0) | (s8.template select<4, 2>(1) << 8);
        const uint32_t sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3];
        const uint32_t dbits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        const float d = f16_bits_to_f32(dbits);
        simd<uint32_t, 32> h = qh.template replicate_vs_w_hs<16, 1, 2, 0>(0);   // lane i -> qh[i/2]
        simd<uint32_t, 32> odd = lane & 1;
        simd<uint32_t, 32> idx = q | ((h << (8 - 4 * odd)) & 0x700);
        simd<uint32_t, 32> dmask = simd<uint32_t, 32>(0x08) << (4 * odd);
        simd<float, 32> delta(0.125f);
        delta.merge(simd<float, 32>(-0.125f), (h & dmask) != 0);
        simd<uint64_t, 32> g = gather<uint64_t, 32>(grid, idx * 8u);
        auto gi = g.template bit_cast_view<int8_t>();
#define LAIATH_IQ1M_SUB(IB)                                                     \
        {                                                                       \
            const uint32_t s = sc[(IB) / 2];                                    \
            const uint32_t sh = 6 * ((IB) % 2);                                 \
            const float dl1 = d * (float)(2 * ((s >> sh) & 7) + 1);             \
            const float dl2 = d * (float)(2 * ((s >> (sh + 3)) & 7) + 1);       \
            simd<float, 32> gf = simd<int16_t, 32>(gi.template select<32, 1>(IB * 32)); \
            gf += delta.template replicate_vs_w_hs<4, 1, 8, 0>(IB * 4);         \
            gf.template select<16, 1>(0) *= dl1;                                \
            gf.template select<16, 1>(16) *= dl2;                               \
            w.template select<32, 1>(IB * 32) = gf;                             \
        }
        LAIATH_IQ1M_SUB(0) LAIATH_IQ1M_SUB(1) LAIATH_IQ1M_SUB(2) LAIATH_IQ1M_SUB(3)
        LAIATH_IQ1M_SUB(4) LAIATH_IQ1M_SUB(5) LAIATH_IQ1M_SUB(6) LAIATH_IQ1M_SUB(7)
#undef LAIATH_IQ1M_SUB
    }
}

template <int DT>
ESIMD_INLINE void iq_decode_block(const uint8_t* blk, const uint64_t* grids, simd<float, IQ_QK>& w) {
    iq_decode_raw<DT>(iq_load_raw<DT>(blk), grids, w);
}

ESIMD_INLINE simd<float, IQ_QK> load_x256(const float* x) {
    simd<float, IQ_QK> v;
    v.template select<64, 1>(0) = block_load<float, 64>(x);
    v.template select<64, 1>(64) = block_load<float, 64>(x + 64);
    v.template select<64, 1>(128) = block_load<float, 64>(x + 128);
    v.template select<64, 1>(192) = block_load<float, 64>(x + 192);
    return v;
}

// ---------------------------------------------------------------------------
// Matvec: WG = ROWS rows x K_SPLIT threads; thread (r, k) walks blocks k, k+K_SPLIT, ...
// 8 rotating partial sums (S-202), fixed-order SLM reduction (deterministic).
// ---------------------------------------------------------------------------
template <int DT, int ROWS, int K_SPLIT>
struct IqMatvecKernel {
    static_assert(ROWS > 0 && K_SPLIT > 0 && (64 % (ROWS * K_SPLIT)) == 0,
                  "IqMatvecKernel: ROWS*K_SPLIT must divide 64 (work-group size)");
    const uint8_t* weight;
    const uint64_t* grids;
    const float* input;
    float* output;
    int nrows, ncols;

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int BB = IqTraits<DT>::BLOCK_BYTES;
        slm_init(ROWS * K_SPLIT * (int)sizeof(float));
        const int lid = (int)item.get_local_id(0);
        const int n0 = (int)item.get_group(0) * ROWS;
        if (n0 >= nrows) return;                       // uniform across the work-group
        const int k_tid = lid % K_SPLIT;
        const int r = lid / K_SPLIT;
        const int row = n0 + r;
        const int bpr = ncols / IQ_QK;

        simd<float, 8> part(0.0f);
        int ai = 0;
        if (row < nrows) {
            const uint8_t* rp = weight + (size_t)row * bpr * BB;
            for (int b = k_tid; b < bpr; b += K_SPLIT) {
                simd<float, IQ_QK> wf;
                iq_decode_block<DT>(rp + (size_t)b * BB, grids, wf);
                simd<float, IQ_QK> xv = load_x256(input + (size_t)b * IQ_QK);
                part.template select<1, 1>(ai) += detail::sum<float, float, IQ_QK>(wf * xv);
                ai = (ai + 1) & 7;
            }
        }
        const float ps = detail::sum<float, float, 8>(part);
        slm_block_store<float, 1>((uint32_t)(r * K_SPLIT + k_tid) * 4u, simd<float, 1>(ps));
        barrier();
        if (k_tid == 0 && row < nrows) {
            simd<float, K_SPLIT> v = slm_block_load<float, K_SPLIT>((uint32_t)(r * K_SPLIT) * 4u);
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < K_SPLIT; ++k) s += (float)v[k];
            output[row] = s;
        }
    }
};

// ---------------------------------------------------------------------------
// Grouped routed gate/up + SwiGLU. One work-group = ROWS output rows of ONE chunk;
// thread (r, k) decodes the gate and up blocks k, k+K_SPLIT, ... of row n once per token
// tile and dots them against up to TM tokens. Tiles of TM tokens loop inside, so a chunk of
// any nt is fully written (no M_TILE cap). Per tile: SLM [ROWS][K_SPLIT][2][TM] partials,
// barrier, fixed-order reduce by k_tid 0, SwiGLU, store; barrier before SLM reuse.
// ---------------------------------------------------------------------------
template <int DT, int ROWS, int K_SPLIT, int TM>
struct IqMoeGateUpSwigluKernel {
    static_assert(TM > 0 && (16 % TM) == 0, "IqMoeGateUpSwigluKernel: TM must divide 16 (token tile)");
    static_assert(ROWS > 0 && K_SPLIT > 0 && (64 % (ROWS * K_SPLIT)) == 0,
                  "IqMoeGateUpSwigluKernel: ROWS*K_SPLIT must divide 64 (work-group size)");
    const uint8_t* const* gate_ptrs;
    const uint8_t* const* up_ptrs;
    const int* chunks;          // n_chunks x {slot, x_row, out_row, nt}
    const uint64_t* grids;
    const float* input;         // [*, ncols] f32
    float* output;              // [*, nrows] f32
    int nrows, ncols, row_groups, n_chunks;

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int BB = IqTraits<DT>::BLOCK_BYTES;
        constexpr int SLOT_FLOATS = 2 * TM;
        slm_init(ROWS * K_SPLIT * SLOT_FLOATS * (int)sizeof(float));
        const int lid = (int)item.get_local_id(0);
        const int wg = (int)item.get_group(0);
        // KD-12b (kd/KD-12b-design.md): row-group-major work-group order (chunk index fastest), so
        // the work-groups of a host-USM slot's chunk are spread over the whole dispatch and their
        // PCIe reads overlap the VRAM chunks instead of filling the machine as one latency-bound
        // wave. Only the WG -> (chunk, row group) map changes: every work-group computes exactly
        // what it did before, so outputs are bit-identical to the chunk-major order.
        const int rg = wg / n_chunks;
        const int ci = wg - rg * n_chunks;
        const int slot = chunks[4 * ci + 0];
        const int x_row = chunks[4 * ci + 1];
        const int out_row = chunks[4 * ci + 2];
        const int nt = chunks[4 * ci + 3];
        const int k_tid = lid % K_SPLIT;
        const int r = lid / K_SPLIT;
        const int n = rg * ROWS + r;
        const bool valid = n < nrows;
        const int bpr = ncols / IQ_QK;
        const uint8_t* gw = valid ? gate_ptrs[slot] + (size_t)n * bpr * BB : nullptr;
        const uint8_t* uw = valid ? up_ptrs[slot] + (size_t)n * bpr * BB : nullptr;
        const uint32_t slm_mine = (uint32_t)((r * K_SPLIT + k_tid) * SLOT_FLOATS) * 4u;
        const uint32_t slm_row = (uint32_t)(r * K_SPLIT * SLOT_FLOATS) * 4u;

        for (int t0 = 0; t0 < nt; t0 += TM) {          // nt is uniform per work-group
            const int tc = (nt - t0) < TM ? (nt - t0) : TM;
            simd<float, TM> ga(0.0f), ua(0.0f);
            if (valid) {
                for (int b = k_tid; b < bpr; b += K_SPLIT) {
                    simd<float, IQ_QK> wg_f, wu_f;
                    iq_decode_block<DT>(gw + (size_t)b * BB, grids, wg_f);
                    iq_decode_block<DT>(uw + (size_t)b * BB, grids, wu_f);
                    const float* xb = input + (size_t)(x_row + t0) * ncols + (size_t)b * IQ_QK;
                    for (int t = 0; t < tc; ++t) {
                        simd<float, IQ_QK> xv = load_x256(xb + (size_t)t * ncols);
                        ga.template select<1, 1>(t) += detail::sum<float, float, IQ_QK>(wg_f * xv);
                        ua.template select<1, 1>(t) += detail::sum<float, float, IQ_QK>(wu_f * xv);
                    }
                }
            }
            slm_block_store<float, TM>(slm_mine, ga);
            slm_block_store<float, TM>(slm_mine + TM * 4u, ua);
            barrier();
            if (k_tid == 0 && valid) {
                simd<float, TM> g(0.0f), u(0.0f);
#pragma unroll
                for (int k = 0; k < K_SPLIT; ++k) {
                    g += slm_block_load<float, TM>(slm_row + (uint32_t)(k * SLOT_FLOATS) * 4u);
                    u += slm_block_load<float, TM>(slm_row + (uint32_t)(k * SLOT_FLOATS + TM) * 4u);
                }
                for (int t = 0; t < tc; ++t) {
                    const float gv = g[t];
                    output[(size_t)(out_row + t0 + t) * nrows + n] = gv / (1.0f + sycl::exp(-gv)) * (float)u[t];
                }
            }
            barrier();
        }
    }
};

// ---------------------------------------------------------------------------
// GV2 (task 12-11-qwen38-flash-iq2-mtp, perf round, rank-1 hotspot IqMoeGateUpSwigluKernel):
// grouped gate/up + SwiGLU with outputs BIT-EQUAL to K2 (IqMoeGateUpSwigluKernel<DT, 4, 4, 16>),
// for the decode entry (chunks) and the m-row verify entry (cross-row expert dedup).
//
// K2's value of output (token t, row n) is fixed by: s_b = detail::sum<256>(W_b * x_t) per
// 256-element block b, p_k = ((0 + s_k) + s_{k+4}) + s_{k+8} ... for k = b mod 4 (K_SPLIT = 4,
// ascending b), g = (((0 + p_0) + p_1) + p_2) + p_3, then g / (1 + sycl::exp(-g)) * u (scalar).
// GV2: one thread = one weight row n of one item, ALL its blocks, so it replays exactly that
// chain in registers (P[k][t]; no SLM, no barrier):
//   - W_b has K2's fp32 bits (iq_decode_raw<DT, XS = true>: scale, then XOR the sign bit);
//   - CAUTION: s_b is the same source expression as K2's (detail::sum<256>(W_b * x)); IGC contracts
//     its first products into mad, and GV2 == K2 holds only while IGC makes the same fp-contract
//     choice for both kernels (it does on the B70 JIT build measured; gpu_q38_gv2_gateup_test.rs
//     and the KD12B hashes are the guard: re-run them after an IGC / compiler-flag change);
//   - blocks are read in pairs: 2 * BLOCK_BYTES = 164 / 132 / 112 bytes at a 4-byte aligned offset
//     (row = nb * BLOCK_BYTES with nb even) -> 2-3 LSC dword block loads instead of six byte
//     gathers; the next pair's loads are issued before the current pair is decoded. A row base not
//     4-byte aligned or an odd nb takes the byte-gather loads (same arithmetic);
//   - a decoded block is dotted against up to GV_TMAX tokens: chunk mode = tokens x_row + t /
//     out_row + t of chunk {slot, x_row, out_row, nt} (any nt, tiles of GV_TMAX); rows mode = verify
//     slots p = r * k + j (x row r, out row p): the work-groups of the lowest slot holding an
//     expert (gate AND up pointer equal) take every row that selected it, the others exit at once.
// A null gate or up slot pointer writes +0 rows (K2 would fault). Work-group = RGW rows of one item.
// ---------------------------------------------------------------------------
constexpr int GV_TMAX = 8;    // tokens per decoded block (verify rows m <= 8)
constexpr int GV_K2_KSPLIT = 4;

template <int DT> struct IqPair {
    static constexpr int BYTES = 2 * IqTraits<DT>::BLOCK_BYTES;          // 164 / 132 / 112
    static constexpr int DW = BYTES / 4;                                 // 41 / 33 / 28 dwords
    static_assert(BYTES % 4 == 0, "IqPair: two blocks must be a whole number of dwords");
    simd<uint32_t, DW> v;
};

// N dwords at a 4-byte aligned p as power-of-two LSC block loads (41 -> 32 + 8 + 1, ...).
template <int N>
ESIMD_INLINE void gv_load_dw(simd<uint32_t, N>& dst, const uint32_t* p) {
    constexpr int P = (N >= 64) ? 64 : (N >= 32) ? 32 : (N >= 16) ? 16 : (N >= 8) ? 8 : (N >= 4) ? 4 : (N >= 2) ? 2 : 1;
    dst.template select<P, 1>(0) = block_load<uint32_t, P>(p, properties{alignment<4>});
    if constexpr (N > P) {
        simd<uint32_t, N - P> rest;
        gv_load_dw<N - P>(rest, p + P);
        dst.template select<N - P, 1>(P) = rest;
    }
}

// Block E (0 or 1) of a pair as the two byte ranges iq_decode_raw reads.
template <int DT, int E>
ESIMD_INLINE IqRaw<DT> iq_raw_from_pair(const IqPair<DT>& pr) {
    constexpr int O = E * IqTraits<DT>::BLOCK_BYTES;
    simd<uint32_t, IqPair<DT>::DW> v = pr.v;
    auto bytes = v.template bit_cast_view<uint8_t>();
    IqRaw<DT> r;
    r.b0 = bytes.template select<IqRaw<DT>::N0, 1>(O);
    r.b1 = bytes.template select<32, 1>(O + IqRaw<DT>::OFF1);
    return r;
}

// GV3 pipeline helpers (t656, perf/T656-expert-kernel-design.md): iq_decode_raw<DT, true> split into
// the codebook gather (iq_gather_raw) and the arithmetic on the gathered lanes (iq_decode_gathered),
// so the GV2 kernel can issue block b+1's gather before block b is decoded (the gather latency was the
// measured limit: t587 FAKE floor). iq_decode_gathered repeats iq_decode_raw<DT, true>'s operations
// in the same order on the same values (bit-identical; the t656 bench and gpu_q38_gv2_gateup_test.rs
// prove GV2-pipelined == K2 on this build). K2 / KD-6 keep iq_decode_raw unchanged.
template <int DT>
ESIMD_INLINE simd<uint64_t, 32> iq_gather_raw(const IqRaw<DT>& raw, const uint64_t* grids) {
    const uint64_t* grid = grids + IqTraits<DT>::GRID_OFF;
    simd<uint32_t, 32> lane(0, 1);
    if constexpr (DT == DT_IQ2_S) {
        simd<uint8_t, 64> b0 = raw.b0;
        simd<uint8_t, 32> b1 = raw.b1;
        simd<uint32_t, 32> q = b0.template select<32, 1>(2);
        simd<uint32_t, 8> qh = b1.template select<8, 1>(16);
        simd<uint32_t, 32> h = qh.template replicate_vs_w_hs<8, 1, 4, 0>(0);
        simd<uint32_t, 32> sh = 8 - 2 * (lane & 3);
        simd<uint32_t, 32> idx = q | ((h << sh) & 0x300);
        return gather<uint64_t, 32>(grid, idx * 8u);
    } else if constexpr (DT == DT_IQ2_XXS) {
        simd<uint8_t, 64> b0 = raw.b0;
        simd<uint8_t, 32> b1 = raw.b1;
        simd<uint32_t, 64> p;
        p.template select<32, 1>(0) = b0.template select<32, 1>(2);
        p.template select<32, 1>(32) = b1.template select<32, 1>(0);
        simd<uint32_t, 32> idx = p.template replicate_vs_w_hs<8, 8, 4, 1>(0);
        return gather<uint64_t, 32>(grid, idx * 8u);
    } else {
        simd<uint8_t, 32> b0 = raw.b0;
        simd<uint8_t, 32> b1 = raw.b1;
        simd<uint32_t, 32> q = b0;
        simd<uint32_t, 16> qh = b1.template select<16, 1>(8);
        simd<uint32_t, 32> h = qh.template replicate_vs_w_hs<16, 1, 2, 0>(0);
        simd<uint32_t, 32> odd = lane & 1;
        simd<uint32_t, 32> idx = q | ((h << (8 - 4 * odd)) & 0x700);
        return gather<uint64_t, 32>(grid, idx * 8u);
    }
}

template <int DT>
ESIMD_INLINE void iq_decode_gathered(const IqRaw<DT>& raw, simd<uint64_t, 32> g, simd<float, IQ_QK>& w) {
    simd<uint32_t, 32> lane(0, 1);
    if constexpr (DT == DT_IQ2_S) {
        simd<uint8_t, 64> b0 = raw.b0;
        simd<uint8_t, 32> b1 = raw.b1;
        const float d = f16_bits_to_f32((uint32_t)b0[0] | ((uint32_t)b0[1] << 8));
        simd<uint32_t, 8> sc = b1.template select<8, 1>(24);
        simd<uint32_t, 32> sb;
        sb.template select<16, 1>(0) = b0.template select<16, 1>(34);
        sb.template select<16, 1>(16) = b1.template select<16, 1>(0);
        auto gb = g.template bit_cast_view<uint8_t>();
        simd<float, 8> dlo = d * (0.5f + simd<float, 8>(sc & 0xf)) * 0.25f;
        simd<float, 8> dhi = d * (0.5f + simd<float, 8>(sc >> 4)) * 0.25f;
#define LAIATH_IQ2S_GSUB(IB)                                                    \
        {                                                                       \
            simd<float, 32> gf = simd<uint16_t, 32>(gb.template select<32, 1>(IB * 32)); \
            const float s_lo = dlo[IB];                                         \
            const float s_hi = dhi[IB];                                         \
            gf.template select<16, 1>(0) *= s_lo;                               \
            gf.template select<16, 1>(16) *= s_hi;                              \
            apply_signs32_xor<IB>(gf, sb);                                      \
            w.template select<32, 1>(IB * 32) = gf;                             \
        }
        LAIATH_IQ2S_GSUB(0) LAIATH_IQ2S_GSUB(1) LAIATH_IQ2S_GSUB(2) LAIATH_IQ2S_GSUB(3)
        LAIATH_IQ2S_GSUB(4) LAIATH_IQ2S_GSUB(5) LAIATH_IQ2S_GSUB(6) LAIATH_IQ2S_GSUB(7)
#undef LAIATH_IQ2S_GSUB
    } else if constexpr (DT == DT_IQ2_XXS) {
        simd<uint8_t, 64> b0 = raw.b0;
        simd<uint8_t, 32> b1 = raw.b1;
        const float d = f16_bits_to_f32((uint32_t)b0[0] | ((uint32_t)b0[1] << 8));
        simd<uint32_t, 64> p;
        p.template select<32, 1>(0) = b0.template select<32, 1>(2);
        p.template select<32, 1>(32) = b1.template select<32, 1>(0);
        simd<uint32_t, 8> aux = p.template select<8, 8>(4) | (p.template select<8, 8>(5) << 8) |
                                (p.template select<8, 8>(6) << 16) | (p.template select<8, 8>(7) << 24);
        simd<float, 8> db = d * (0.5f + simd<float, 8>(aux >> 28)) * 0.25f;
        simd<uint32_t, 32> ar = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
        simd<uint32_t, 32> s7 = (ar >> (7 * (lane & 3))) & 127;
        simd<uint32_t, 32> par = s7 ^ (s7 >> 4);
        par ^= par >> 2;
        par ^= par >> 1;
        simd<uint32_t, 32> sb = s7 | ((par & 1) << 7);
        auto gb = g.template bit_cast_view<uint8_t>();
#define LAIATH_IQ2XXS_GSUB(IB)                                                  \
        {                                                                       \
            simd<float, 32> gf = simd<uint16_t, 32>(gb.template select<32, 1>(IB * 32)); \
            const float s_db = db[IB];                                          \
            gf *= s_db;                                                         \
            apply_signs32_xor<IB>(gf, sb);                                      \
            w.template select<32, 1>(IB * 32) = gf;                             \
        }
        LAIATH_IQ2XXS_GSUB(0) LAIATH_IQ2XXS_GSUB(1) LAIATH_IQ2XXS_GSUB(2) LAIATH_IQ2XXS_GSUB(3)
        LAIATH_IQ2XXS_GSUB(4) LAIATH_IQ2XXS_GSUB(5) LAIATH_IQ2XXS_GSUB(6) LAIATH_IQ2XXS_GSUB(7)
#undef LAIATH_IQ2XXS_GSUB
    } else {
        simd<uint8_t, 32> b1 = raw.b1;
        simd<uint32_t, 16> qh = b1.template select<16, 1>(8);
        simd<uint32_t, 8> s8 = b1.template select<8, 1>(24);
        simd<uint32_t, 4> sc = s8.template select<4, 2>(0) | (s8.template select<4, 2>(1) << 8);
        const uint32_t sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3];
        const uint32_t dbits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        const float d = f16_bits_to_f32(dbits);
        simd<uint32_t, 32> h = qh.template replicate_vs_w_hs<16, 1, 2, 0>(0);
        simd<uint32_t, 32> odd = lane & 1;
        simd<uint32_t, 32> dmask = simd<uint32_t, 32>(0x08) << (4 * odd);
        simd<float, 32> delta(0.125f);
        delta.merge(simd<float, 32>(-0.125f), (h & dmask) != 0);
        auto gi = g.template bit_cast_view<int8_t>();
#define LAIATH_IQ1M_GSUB(IB)                                                    \
        {                                                                       \
            const uint32_t s = sc[(IB) / 2];                                    \
            const uint32_t sh = 6 * ((IB) % 2);                                 \
            const float dl1 = d * (float)(2 * ((s >> sh) & 7) + 1);             \
            const float dl2 = d * (float)(2 * ((s >> (sh + 3)) & 7) + 1);       \
            simd<float, 32> gf = simd<int16_t, 32>(gi.template select<32, 1>(IB * 32)); \
            gf += delta.template replicate_vs_w_hs<4, 1, 8, 0>(IB * 4);         \
            gf.template select<16, 1>(0) *= dl1;                                \
            gf.template select<16, 1>(16) *= dl2;                               \
            w.template select<32, 1>(IB * 32) = gf;                             \
        }
        LAIATH_IQ1M_GSUB(0) LAIATH_IQ1M_GSUB(1) LAIATH_IQ1M_GSUB(2) LAIATH_IQ1M_GSUB(3)
        LAIATH_IQ1M_GSUB(4) LAIATH_IQ1M_GSUB(5) LAIATH_IQ1M_GSUB(6) LAIATH_IQ1M_GSUB(7)
#undef LAIATH_IQ1M_GSUB
    }
}

// PIPE = true (t656 GV3, opt-in LAIATH_GU2_PIPE=1): the paired-load path issues block b+1's codebook
// gathers (and pair p+2's raw loads) before block b is decoded, and token 0's activations of block b
// right before it; every arithmetic operation and the accumulation order are GV2's (ndiff 0 in the t656
// bench and gpu_q38_gv2_gateup_test), but the engine output differed (see iq_gv2_submit): NOT trusted.
template <int DT, int RGW, bool PIPE = false>
struct IqMoeGateUpGv2Kernel {
    static_assert(RGW == 8 || RGW == 16 || RGW == 32, "IqMoeGateUpGv2Kernel: RGW (rows = threads per work-group) must be 8, 16 or 32");
    const uint8_t* const* gate_ptrs;
    const uint8_t* const* up_ptrs;
    const int* chunks;          // chunk mode: n_items x {slot, x_row, out_row, nt}; nullptr = rows mode
    const uint64_t* grids;
    const float* input;         // [*, ncols] f32
    float* output;              // [*, nrows] f32
    int nrows, ncols, n_items, rows_k;

    // One block b for every token of the tile: s_b(t) added into P[b mod 4][t].
    ESIMD_INLINE void block_tokens(const IqRaw<DT>& gr, const IqRaw<DT>& ur, int b, int tc,
                                   const simd<int, GV_TMAX>& xr, simd<float, GV_K2_KSPLIT * GV_TMAX>& pg,
                                   simd<float, GV_K2_KSPLIT * GV_TMAX>& pu) const {
        simd<float, IQ_QK> wg_f, wu_f;
        iq_decode_raw<DT, true>(gr, grids, wg_f);
        iq_decode_raw<DT, true>(ur, grids, wu_f);
        simd<float, GV_TMAX> sg(0.0f), su(0.0f);
#pragma unroll 1
        for (int t = 0; t < tc; ++t) {
            simd<float, IQ_QK> xv = load_x256(input + (size_t)xr[t] * ncols + (size_t)b * IQ_QK);
            sg.template select<1, 1>(t) = detail::sum<float, float, IQ_QK>(wg_f * xv);
            su.template select<1, 1>(t) = detail::sum<float, float, IQ_QK>(wu_f * xv);
        }
        const int k = (b & 3) * GV_TMAX;
        simd<float, GV_TMAX> ag = pg.template select<GV_TMAX, 1>(k);
        simd<float, GV_TMAX> au = pu.template select<GV_TMAX, 1>(k);
        ag += sg;
        au += su;
        pg.template select<GV_TMAX, 1>(k) = ag;
        pu.template select<GV_TMAX, 1>(k) = au;
    }

    // block_tokens with the codebook lanes already gathered and token 0's activations already loaded.
    ESIMD_INLINE void block_tokens_g(const IqRaw<DT>& gr, const IqRaw<DT>& ur, simd<uint64_t, 32> gg,
                                     simd<uint64_t, 32> gu, const simd<float, IQ_QK>& x0, int b, int tc,
                                     const simd<int, GV_TMAX>& xr, simd<float, GV_K2_KSPLIT * GV_TMAX>& pg,
                                     simd<float, GV_K2_KSPLIT * GV_TMAX>& pu) const {
        simd<float, IQ_QK> wg_f, wu_f;
        iq_decode_gathered<DT>(gr, gg, wg_f);
        iq_decode_gathered<DT>(ur, gu, wu_f);
        simd<float, GV_TMAX> sg(0.0f), su(0.0f);
        sg.template select<1, 1>(0) = detail::sum<float, float, IQ_QK>(wg_f * x0);
        su.template select<1, 1>(0) = detail::sum<float, float, IQ_QK>(wu_f * x0);
#pragma unroll 1
        for (int t = 1; t < tc; ++t) {
            simd<float, IQ_QK> xv = load_x256(input + (size_t)xr[t] * ncols + (size_t)b * IQ_QK);
            sg.template select<1, 1>(t) = detail::sum<float, float, IQ_QK>(wg_f * xv);
            su.template select<1, 1>(t) = detail::sum<float, float, IQ_QK>(wu_f * xv);
        }
        const int k = (b & 3) * GV_TMAX;
        simd<float, GV_TMAX> ag = pg.template select<GV_TMAX, 1>(k);
        simd<float, GV_TMAX> au = pu.template select<GV_TMAX, 1>(k);
        ag += sg;
        au += su;
        pg.template select<GV_TMAX, 1>(k) = ag;
        pu.template select<GV_TMAX, 1>(k) = au;
    }

    // GV3 paired path: rows gw / uw (4-byte aligned, nb = 2 * npair), tokens xr[0, tc) (tc >= 1).
    ESIMD_INLINE void pipe_pairs(const uint8_t* gw, const uint8_t* uw, int npair, int tc,
                                 const simd<int, GV_TMAX>& xr, simd<float, GV_K2_KSPLIT * GV_TMAX>& pg,
                                 simd<float, GV_K2_KSPLIT * GV_TMAX>& pu) const {
        constexpr int PB = IqPair<DT>::BYTES;
        constexpr int DW = IqPair<DT>::DW;
        const float* xb0 = input + (size_t)xr[0] * ncols;
        IqPair<DT> gc, uc, gn, un;
        gv_load_dw<DW>(gc.v, (const uint32_t*)gw);
        gv_load_dw<DW>(uc.v, (const uint32_t*)uw);
        if (npair > 1) {
            gv_load_dw<DW>(gn.v, (const uint32_t*)(gw + PB));
            gv_load_dw<DW>(un.v, (const uint32_t*)(uw + PB));
        }
        IqRaw<DT> r0g = iq_raw_from_pair<DT, 0>(gc), r0u = iq_raw_from_pair<DT, 0>(uc);
        simd<uint64_t, 32> q0g = iq_gather_raw<DT>(r0g, grids), q0u = iq_gather_raw<DT>(r0u, grids);
#pragma unroll 1
        for (int pi = 0; pi < npair; ++pi) {
            const int bA = 2 * pi;
            IqRaw<DT> r1g = iq_raw_from_pair<DT, 1>(gc), r1u = iq_raw_from_pair<DT, 1>(uc);
            simd<uint64_t, 32> q1g = iq_gather_raw<DT>(r1g, grids), q1u = iq_gather_raw<DT>(r1u, grids);
            simd<float, IQ_QK> x0 = load_x256(xb0 + (size_t)bA * IQ_QK);
            block_tokens_g(r0g, r0u, q0g, q0u, x0, bA, tc, xr, pg, pu);
            if (pi + 1 < npair) {
                r0g = iq_raw_from_pair<DT, 0>(gn);
                r0u = iq_raw_from_pair<DT, 0>(un);
                q0g = iq_gather_raw<DT>(r0g, grids);
                q0u = iq_gather_raw<DT>(r0u, grids);
            }
            simd<float, IQ_QK> x1 = load_x256(xb0 + (size_t)(bA + 1) * IQ_QK);
            block_tokens_g(r1g, r1u, q1g, q1u, x1, bA + 1, tc, xr, pg, pu);
            if (pi + 1 < npair) {   // gn / un hold pair pi + 1 only when it exists (unloaded when npair == 1)
                gc = gn;
                uc = un;
                if (pi + 2 < npair) {
                    gv_load_dw<DW>(gn.v, (const uint32_t*)(gw + (size_t)(pi + 2) * PB));
                    gv_load_dw<DW>(un.v, (const uint32_t*)(uw + (size_t)(pi + 2) * PB));
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int BB = IqTraits<DT>::BLOCK_BYTES;
        const int lid = (int)item.get_local_id(0);
        const int wg = (int)item.get_group(0);
        // Item-fastest order (as K2/KD-12b): an item's work-groups are spread over the dispatch.
        const int rg = wg / n_items;
        const int it = wg - rg * n_items;
        const int n = rg * RGW + lid;
        const int nb = ncols / IQ_QK;

        // Token list of this item (uniform per work-group).
        int slot, nt, x0 = 0, o0 = 0;
        simd<int, GV_TMAX> tq(0);   // rows mode: slots sharing this expert, ascending
        if (chunks != nullptr) {
            slot = chunks[4 * it + 0];
            x0 = chunks[4 * it + 1];
            o0 = chunks[4 * it + 2];
            nt = chunks[4 * it + 3];
        } else {
            slot = it;
            const uint64_t gp = (uint64_t)gate_ptrs[it];
            const uint64_t up = (uint64_t)up_ptrs[it];
            const uint64_t* gpa = (const uint64_t*)gate_ptrs;
            const uint64_t* upa = (const uint64_t*)up_ptrs;
            simd<uint32_t, 16> lane16(0, 1);
            bool leader = true;
            nt = 0;
            // A null slot (unresolved: gate or up pointer 0) leads itself and writes +0 below: null
            // slots all compare equal, so grouping them could exceed GV_TMAX tokens and leave rows
            // unwritten. Only non-null slots are grouped (a non-null pointer never equals 0).
            const bool null_slot = gp == 0 || up == 0;
            if (null_slot) {
                tq.template select<1, 1>(0) = it;
                nt = 1;
            }
            for (int q0 = 0; !null_slot && q0 < n_items; q0 += 16) {   // n_items = m * k (host checks <= 64)
                simd<uint32_t, 16> qi = lane16 + (uint32_t)q0;
                simd_mask<16> in = qi < (uint32_t)n_items;
                qi.merge(simd<uint32_t, 16>((uint32_t)(n_items - 1)), !in);
                simd<uint64_t, 16> g16 = gather<uint64_t, 16>(gpa, qi * 8u);
                simd<uint64_t, 16> u16 = gather<uint64_t, 16>(upa, qi * 8u);
                simd_mask<16> eq = (g16 == gp) & (u16 == up) & in;
                uint32_t bits = pack_mask(eq);
                const int below = it - q0;   // lanes [0, below) are slots lower than this one
                const uint32_t low = below >= 16 ? 0xFFFFu : (below > 0 ? ((1u << below) - 1u) : 0u);
                if ((bits & low) != 0) leader = false;      // a lower slot owns this expert
                while (bits != 0u && nt < GV_TMAX) {
                    const int l = (int)fbl(bits);
                    tq.template select<1, 1>(nt) = q0 + l;
                    ++nt;
                    bits &= bits - 1u;
                }
            }
            if (!leader) return;    // no SLM, no barrier in this kernel: return is safe
            // nt <= GV_TMAX: the host guarantees m <= GV_TMAX and an expert appears once per row.
        }
        if (n >= nrows) return;
        const uint8_t* gbase = gate_ptrs[slot];
        const uint8_t* ubase = up_ptrs[slot];
        const bool live = gbase != nullptr && ubase != nullptr;
        const uint8_t* gw = live ? gbase + (size_t)n * nb * BB : nullptr;
        const uint8_t* uw = live ? ubase + (size_t)n * nb * BB : nullptr;
        const bool paired = live && (nb % 2) == 0 && ((((uintptr_t)gw) | ((uintptr_t)uw)) & 3u) == 0;
        const int npair = nb / 2;

        for (int t0 = 0; t0 < nt; t0 += GV_TMAX) {
            const int tc = (nt - t0) < GV_TMAX ? (nt - t0) : GV_TMAX;
            simd<int, GV_TMAX> xr, orow;
            if (chunks != nullptr) {
                simd<int, GV_TMAX> tt(0, 1);
                xr = tt + (x0 + t0);
                orow = tt + (o0 + t0);
            } else {
                xr = tq / rows_k;
                orow = tq;
            }
            simd<float, GV_K2_KSPLIT * GV_TMAX> pg(0.0f), pu(0.0f);   // P[k][t], k = b mod 4
            if (PIPE && paired) {
                pipe_pairs(gw, uw, npair, tc, xr, pg, pu);
            } else if (paired) {
                IqPair<DT> gn, un;
                gv_load_dw<IqPair<DT>::DW>(gn.v, (const uint32_t*)gw);
                gv_load_dw<IqPair<DT>::DW>(un.v, (const uint32_t*)uw);
#pragma unroll 1
                for (int pi = 0; pi < npair; ++pi) {
                    const IqPair<DT> gc = gn, uc = un;
                    if (pi + 1 < npair) {
                        gv_load_dw<IqPair<DT>::DW>(gn.v, (const uint32_t*)(gw + (size_t)(pi + 1) * IqPair<DT>::BYTES));
                        gv_load_dw<IqPair<DT>::DW>(un.v, (const uint32_t*)(uw + (size_t)(pi + 1) * IqPair<DT>::BYTES));
                    }
                    block_tokens(iq_raw_from_pair<DT, 0>(gc), iq_raw_from_pair<DT, 0>(uc), 2 * pi, tc, xr, pg, pu);
                    block_tokens(iq_raw_from_pair<DT, 1>(gc), iq_raw_from_pair<DT, 1>(uc), 2 * pi + 1, tc, xr, pg, pu);
                }
            } else if (live) {
#pragma unroll 1
                for (int b = 0; b < nb; ++b)
                    block_tokens(iq_load_raw<DT>(gw + (size_t)b * BB), iq_load_raw<DT>(uw + (size_t)b * BB), b, tc, xr, pg, pu);
            }
            // K2's combination, lane-wise over the tile's tokens (each lane = one token's scalar chain).
            simd<float, GV_TMAX> g(0.0f), u(0.0f);
#pragma unroll
            for (int k = 0; k < GV_K2_KSPLIT; ++k) {
                g += pg.template select<GV_TMAX, 1>(k * GV_TMAX);
                u += pu.template select<GV_TMAX, 1>(k * GV_TMAX);
            }
            for (int t = 0; t < tc; ++t) {
                const float gv = g[t];
                float h = gv / (1.0f + sycl::exp(-gv)) * (float)u[t];
                if (!live) h = 0.0f;
                output[(size_t)orow[t] * nrows + n] = h;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// GQ8 (t656, OPT-IN `LAIATH_GU_Q8=1`, default OFF; perf/T656-expert-kernel-design.md): IQ2_S verify
// rows gate/up + SwiGLU with q8 activations and dp4a integer dots (Strata row_reuse<22> / llama.cpp
// vec_dot_iq2_s_q8_1 numerics). NOT bit-identical to GV2/K2: x is rounded to int8 per 32 elements
// (d = amax / 127, q = rne(x / d)); the weight side is exact (signed int8 grid value, fp32 scale per
// 16). Measured on random data (t656 bench, U = 27): cos 0.999987, max |err| / max |y| 0.47 %. The
// default output is unchanged unless the variable is set; acceptance needs the stated end-to-end bar.
// Q8QuantKernel: one work-item per 32-element group of x (rows x ncols, ncols % 32 == 0).
// IqMoeGateUpQ8Kernel<RGW>: GV2 rows mode (same leader rule, same thread = weight row n of one
// leader slot over all blocks, same null-slot +0), the codebook gather pipelined as GV3.
// No SLM, no barrier, no atomics (early returns are barrier-free).
// ---------------------------------------------------------------------------
struct Q8QuantKernel {
    const float* x;
    int* xq;        // int8 x 4 per dword, [rows, ncols / 4]
    float* dx;      // [rows, ncols / 32]
    void operator()(sycl::id<1> idx) const SYCL_ESIMD_KERNEL {
        const int gi = (int)idx[0];
        simd<float, 32> v = block_load<float, 32>(x + (size_t)gi * 32);
        simd<float, 32> a = sycl::ext::intel::esimd::abs(v);
        const float amax = sycl::ext::intel::esimd::hmax<float>(a);
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        simd<float, 32> r = sycl::ext::intel::esimd::rnde<float>(simd<float, 32>(v * id));
        simd<int, 32> qi = r;
        simd<int8_t, 32> q8 = qi;
        simd<int, 8> packed = q8.template bit_cast_view<int>();
        block_store<int, 8>(xq + (size_t)gi * 8, packed);
        block_store<float, 1>(dx + gi, simd<float, 1>(d));
    }
};

// Signed int8 weights of one IQ2_S block (byte 8i+j = element 8i+j): the grid magnitude (8..43, never
// 0) negated per sign bit as (g ^ 0xFF) + 1 inside its byte (no carry across bytes).
ESIMD_INLINE simd<uint32_t, 64> iq2s_q8_signed(const IqRaw<DT_IQ2_S>& raw, simd<uint64_t, 32> g) {
    simd<uint8_t, 64> b0 = raw.b0;
    simd<uint8_t, 32> b1 = raw.b1;
    simd<uint32_t, 32> sb;
    sb.template select<16, 1>(0) = b0.template select<16, 1>(34);
    sb.template select<16, 1>(16) = b1.template select<16, 1>(0);
    simd<uint32_t, 32> tlo = ((sb & 0xFu) * 0x00204081u) & 0x01010101u;   // bit j -> byte j (j < 4)
    simd<uint32_t, 32> thi = ((sb >> 4) * 0x00204081u) & 0x01010101u;
    simd<uint32_t, 64> t;
    t.template select<32, 2>(0) = tlo;
    t.template select<32, 2>(1) = thi;
    simd<uint32_t, 64> g32 = g.template bit_cast_view<uint32_t>();
    simd<uint32_t, 64> m = t * 0xFFu;
    return (g32 ^ m) + t;
}

// Per-16-element weight scale of an IQ2_S block, lane k = elements 16k .. 16k+15 (GV2's dlo / dhi).
ESIMD_INLINE simd<float, 16> iq2s_q8_wscale(const IqRaw<DT_IQ2_S>& raw) {
    simd<uint8_t, 64> b0 = raw.b0;
    simd<uint8_t, 32> b1 = raw.b1;
    const float d = f16_bits_to_f32((uint32_t)b0[0] | ((uint32_t)b0[1] << 8));
    simd<uint32_t, 8> sc = b1.template select<8, 1>(24);
    simd<float, 16> s;
    s.template select<8, 2>(0) = d * (0.5f + simd<float, 8>(sc & 0xf)) * 0.25f;
    s.template select<8, 2>(1) = d * (0.5f + simd<float, 8>(sc >> 4)) * 0.25f;
    return s;
}

template <int RGW>
struct IqMoeGateUpQ8Kernel {
    static_assert(RGW == 8 || RGW == 16, "IqMoeGateUpQ8Kernel: RGW (rows = threads per work-group) must be 8 or 16");
    const uint8_t* const* gate_ptrs;
    const uint8_t* const* up_ptrs;
    const uint64_t* grids;
    const int* xq;              // [*, ncols / 4]
    const float* dx;            // [*, ncols / 32]
    float* output;              // [*, nrows] f32
    int nrows, ncols, n_items, rows_k;

    ESIMD_INLINE void blk(const IqRaw<DT_IQ2_S>& gr, const IqRaw<DT_IQ2_S>& ur, simd<uint64_t, 32> gg,
                          simd<uint64_t, 32> gu, int b, int tc, const simd<int, GV_TMAX>& xr,
                          simd<float, GV_TMAX>& ag, simd<float, GV_TMAX>& au) const {
        simd<uint32_t, 64> wg32 = iq2s_q8_signed(gr, gg);
        simd<uint32_t, 64> wu32 = iq2s_q8_signed(ur, gu);
        simd<int, 64> wg = wg32.template bit_cast_view<int>();
        simd<int, 64> wu = wu32.template bit_cast_view<int>();
        simd<float, 16> sg = iq2s_q8_wscale(gr);
        simd<float, 16> su = iq2s_q8_wscale(ur);
        const int xw = ncols / 4, xs = ncols / 32;
#pragma unroll 1
        for (int t = 0; t < tc; ++t) {
            simd<int, 64> xv = block_load<int, 64>(xq + (size_t)xr[t] * xw + (size_t)b * 64);
            simd<float, 8> d8 = block_load<float, 8>(dx + (size_t)xr[t] * xs + (size_t)b * 8);
            simd<float, 16> d16 = d8.template replicate_vs_w_hs<8, 1, 2, 0>(0);
            simd<int, 64> pgi = dp4a<int, int, int, int, 64>(simd<int, 64>(0), wg, xv);
            simd<int, 64> pui = dp4a<int, int, int, int, 64>(simd<int, 64>(0), wu, xv);
            simd<int, 32> a1 = pgi.template select<32, 2>(0) + pgi.template select<32, 2>(1);
            simd<int, 16> c1 = a1.template select<16, 2>(0) + a1.template select<16, 2>(1);
            simd<int, 32> a2 = pui.template select<32, 2>(0) + pui.template select<32, 2>(1);
            simd<int, 16> c2 = a2.template select<16, 2>(0) + a2.template select<16, 2>(1);
            simd<float, 16> fg = simd<float, 16>(c1) * sg * d16;
            simd<float, 16> fu = simd<float, 16>(c2) * su * d16;
            ag.template select<1, 1>(t) += detail::sum<float, float, 16>(fg);
            au.template select<1, 1>(t) += detail::sum<float, float, 16>(fu);
        }
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int DT = DT_IQ2_S;
        constexpr int BB = IqTraits<DT>::BLOCK_BYTES;
        constexpr int PB = IqPair<DT>::BYTES;
        constexpr int DW = IqPair<DT>::DW;
        const int lid = (int)item.get_local_id(0);
        const int wg = (int)item.get_group(0);
        const int rg = wg / n_items;
        const int it = wg - rg * n_items;
        const int n = rg * RGW + lid;
        const int nb = ncols / IQ_QK;
        // GV2 rows-mode leader scan (same rule: lowest slot with equal gate AND up pointer leads).
        simd<int, GV_TMAX> tq(0);
        int nt = 0;
        {
            const uint64_t gp = (uint64_t)gate_ptrs[it];
            const uint64_t up = (uint64_t)up_ptrs[it];
            const uint64_t* gpa = (const uint64_t*)gate_ptrs;
            const uint64_t* upa = (const uint64_t*)up_ptrs;
            simd<uint32_t, 16> lane16(0, 1);
            bool leader = true;
            const bool null_slot = gp == 0 || up == 0;
            if (null_slot) {
                tq.template select<1, 1>(0) = it;
                nt = 1;
            }
            for (int q0 = 0; !null_slot && q0 < n_items; q0 += 16) {
                simd<uint32_t, 16> qi = lane16 + (uint32_t)q0;
                simd_mask<16> in = qi < (uint32_t)n_items;
                qi.merge(simd<uint32_t, 16>((uint32_t)(n_items - 1)), !in);
                simd<uint64_t, 16> g16 = gather<uint64_t, 16>(gpa, qi * 8u);
                simd<uint64_t, 16> u16 = gather<uint64_t, 16>(upa, qi * 8u);
                simd_mask<16> eq = (g16 == gp) & (u16 == up) & in;
                uint32_t bits = pack_mask(eq);
                const int below = it - q0;
                const uint32_t low = below >= 16 ? 0xFFFFu : (below > 0 ? ((1u << below) - 1u) : 0u);
                if ((bits & low) != 0) leader = false;
                while (bits != 0u && nt < GV_TMAX) {
                    const int l = (int)fbl(bits);
                    tq.template select<1, 1>(nt) = q0 + l;
                    ++nt;
                    bits &= bits - 1u;
                }
            }
            if (!leader) return;    // no SLM, no barrier in this kernel: return is safe
        }
        if (n >= nrows) return;
        const uint8_t* gbase = gate_ptrs[it];
        const uint8_t* ubase = up_ptrs[it];
        const bool live = gbase != nullptr && ubase != nullptr;
        const simd<int, GV_TMAX> xr = tq / rows_k;
        simd<float, GV_TMAX> ag(0.0f), au(0.0f);
        if (live) {
            const uint8_t* gw = gbase + (size_t)n * nb * BB;
            const uint8_t* uw = ubase + (size_t)n * nb * BB;
            const bool paired = (nb % 2) == 0 && ((((uintptr_t)gw) | ((uintptr_t)uw)) & 3u) == 0;
            if (paired) {
                const int npair = nb / 2;
                IqPair<DT> gc, uc, gn, un;
                gv_load_dw<DW>(gc.v, (const uint32_t*)gw);
                gv_load_dw<DW>(uc.v, (const uint32_t*)uw);
                if (npair > 1) {
                    gv_load_dw<DW>(gn.v, (const uint32_t*)(gw + PB));
                    gv_load_dw<DW>(un.v, (const uint32_t*)(uw + PB));
                }
                IqRaw<DT> r0g = iq_raw_from_pair<DT, 0>(gc), r0u = iq_raw_from_pair<DT, 0>(uc);
                simd<uint64_t, 32> q0g = iq_gather_raw<DT>(r0g, grids), q0u = iq_gather_raw<DT>(r0u, grids);
#pragma unroll 1
                for (int pi = 0; pi < npair; ++pi) {
                    const int bA = 2 * pi;
                    IqRaw<DT> r1g = iq_raw_from_pair<DT, 1>(gc), r1u = iq_raw_from_pair<DT, 1>(uc);
                    simd<uint64_t, 32> q1g = iq_gather_raw<DT>(r1g, grids), q1u = iq_gather_raw<DT>(r1u, grids);
                    blk(r0g, r0u, q0g, q0u, bA, nt, xr, ag, au);
                    if (pi + 1 < npair) {
                        r0g = iq_raw_from_pair<DT, 0>(gn);
                        r0u = iq_raw_from_pair<DT, 0>(un);
                        q0g = iq_gather_raw<DT>(r0g, grids);
                        q0u = iq_gather_raw<DT>(r0u, grids);
                    }
                    blk(r1g, r1u, q1g, q1u, bA + 1, nt, xr, ag, au);
                    gc = gn;
                    uc = un;
                    if (pi + 2 < npair) {
                        gv_load_dw<DW>(gn.v, (const uint32_t*)(gw + (size_t)(pi + 2) * PB));
                        gv_load_dw<DW>(un.v, (const uint32_t*)(uw + (size_t)(pi + 2) * PB));
                    }
                }
            } else {
#pragma unroll 1
                for (int b = 0; b < nb; ++b) {
                    IqRaw<DT> rg_ = iq_load_raw<DT>(gw + (size_t)b * BB);
                    IqRaw<DT> ru_ = iq_load_raw<DT>(uw + (size_t)b * BB);
                    blk(rg_, ru_, iq_gather_raw<DT>(rg_, grids), iq_gather_raw<DT>(ru_, grids), b, nt, xr, ag, au);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            const float gv = ag[t];
            float h = gv / (1.0f + sycl::exp(-gv)) * (float)au[t];
            if (!live) h = 0.0f;
            output[(size_t)tq[t] * nrows + n] = h;
        }
    }
};

// ---------------------------------------------------------------------------
// KD-6 (task 11-10-qwen38-flash-next-iq2xs-s1-perf, kd/KD-6-design.md): DPAS grouped gate/up +
// SwiGLU for prefill. One thread = 8 consecutive weight rows x up to 16*TT tokens of ONE tile
// {slot, off, nt} of expert-sorted pairs; pair off+t reads activation row tok_idx[off+t] of the
// bf16 input and writes bf16 output row off+t. Per 256-element block the 8 rows' raw bytes are
// gathered once (u16 words, every read inside the block), each 16-element k-step is decoded for
// all 8 rows into fp32 (codebook in SLM), scaled, rounded to bf16 and fed as the DPAS weight tile
// (xmx Usage 2: activation = b operand, 16 token lanes gathered per lane row offset).
// fp32 accumulators, fixed k order -> deterministic. The only SLM is the read-only codebook
// (written once, one barrier). Standard 128-GRF mode.
// ---------------------------------------------------------------------------
template <int DT> struct IqGridN;
template <> struct IqGridN<DT_IQ2_XXS> { static constexpr int N = laiath_iq2::kIQ2XXS_GRID_N; };
template <> struct IqGridN<DT_IQ2_S>   { static constexpr int N = laiath_iq2::kIQ2S_GRID_N; };
template <> struct IqGridN<DT_IQ1_M>   { static constexpr int N = laiath_iq2::kIQ1S_GRID_N; };

template <int DT> constexpr int IQ_NW = IqTraits<DT>::BLOCK_BYTES / 2;       // u16 words per block
template <int DT> constexpr int IQ_PW = (IQ_NW<DT> + 3) / 4 * 4;             // padded words per row
template <int DT> constexpr int IQ_PB = 2 * IQ_PW<DT>;                       // padded bytes per row

// Raw bytes of block `boff` (byte offset in the row) for 8 consecutive rows starting at `base`
// (row pitch row_bytes) as [8][IQ_PW] u16 words. Pad words re-read the block's last word, so every
// read stays inside [blk, blk + BLOCK_BYTES) of its own row.
template <int DT>
ESIMD_INLINE simd<uint16_t, 8 * IQ_PW<DT>> iq_load_rows8(const uint16_t* base, uint32_t row_bytes,
                                                         uint32_t boff) {
    constexpr int NW = IQ_NW<DT>;
    constexpr int PW = IQ_PW<DT>;
    static_assert((8 * PW) % 32 == 0, "iq_load_rows8: 8 rows x padded words must be a multiple of 32");
    simd<uint16_t, 8 * PW> out;
#pragma unroll
    for (int j = 0; j < 8 * PW / 32; ++j) {
        simd<uint32_t, 32> i(32 * j, 1);
        simd<uint32_t, 32> r = i / PW;
        simd<uint32_t, 32> w = i - r * PW;
        w.merge(simd<uint32_t, 32>(NW - 1), w > (NW - 1));
        simd<uint32_t, 32> off = r * row_bytes + w * 2u + boff;
        out.template select<32, 1>(32 * j) = gather<uint16_t, 32>(base, off);
    }
    return out;
}

ESIMD_INLINE simd<float, 8> iq_half8_to_f32(simd<uint16_t, 8> bits) {
    simd<sycl::half, 8> h = bits.template bit_cast_view<sycl::half>();
    return simd<float, 8>(h);
}

// Per-row fp16 super-block scale d of the 8 rows in `bw`.
template <int DT>
ESIMD_INLINE simd<float, 8> iq_block_d8(simd<uint16_t, 8 * IQ_PW<DT>> bw) {
    constexpr int PW = IQ_PW<DT>;
    if constexpr (DT == DT_IQ1_M) {
        simd<uint32_t, 8> s0 = bw.template select<8, PW>(24);
        simd<uint32_t, 8> s1 = bw.template select<8, PW>(25);
        simd<uint32_t, 8> s2 = bw.template select<8, PW>(26);
        simd<uint32_t, 8> s3 = bw.template select<8, PW>(27);
        simd<uint32_t, 8> db = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
        return iq_half8_to_f32(simd<uint16_t, 8>(db));
    } else {
        return iq_half8_to_f32(bw.template select<8, PW>(0));
    }
}

// Half KS (elements 32*IB + 16*KS .. +15) of sub-block IB of the 8 rows -> fp32 [8][16] (the DPAS
// weight-tile layout), element order of laiath_model::dequant_ref::dequant_row. 16 lanes =
// row r x grid entry l2 (8 elements each; l = 2*KS + l2 within the sub-block). Codebook entries
// are read from SLM offset 0. Half-width (vs a whole 32-element sub-block) keeps the decode
// temporaries small enough for the 128-GRF budget (field 6 of kd/KD-6-design.md).
template <int DT, int KS>
ESIMD_INLINE simd<float, 128> iq_decode_half8(simd<uint16_t, 8 * IQ_PW<DT>> bw, simd<float, 8> d, int IB) {
    constexpr int PB = IQ_PB<DT>;
    constexpr int PW = IQ_PW<DT>;
    simd<uint8_t, 8 * PB> bb = bw.template bit_cast_view<uint8_t>();
    simd<uint32_t, 16> lane(0, 1);                 // lane = r * 2 + l2
    simd<uint32_t, 16> l2 = lane & 1;
    simd<float, 128> gf;
    simd<float, 8> sc8;
    if constexpr (DT == DT_IQ2_S) {
        simd<uint32_t, 16> q = bb.template replicate_vs_w_hs<8, PB, 2, 1>(2 + 4 * IB + 2 * KS);
        simd<uint32_t, 16> qh = bb.template replicate_vs_w_hs<8, PB, 2, 0>(66 + IB);
        simd<uint32_t, 16> idx = q | ((qh << (8 - 4 * KS - 2 * l2)) & 0x300);
        simd<uint64_t, 16> g = slm_gather<uint64_t, 16>(idx * 8u);
        simd<uint8_t, 128> gb = g.template bit_cast_view<uint8_t>();
        gf = gb;
        simd<uint16_t, 16> sb = bb.template replicate_vs_w_hs<8, PB, 2, 1>(34 + 4 * IB + 2 * KS);
        simd<uint16_t, 128> sbx = sb.template replicate_vs_w_hs<16, 1, 8, 0>(0);
        simd<uint16_t, 128> el(0, 1);
        simd<float, 128> ng = -gf;
        gf.merge(ng, (sbx & (simd<uint16_t, 128>(1) << (el & 7))) != 0);
        simd<uint32_t, 8> sc = bb.template select<8, PB>(74 + IB);
        if constexpr (KS == 0) sc8 = d * (0.5f + simd<float, 8>(sc & 0xf)) * 0.25f;
        else                   sc8 = d * (0.5f + simd<float, 8>(sc >> 4)) * 0.25f;
    } else if constexpr (DT == DT_IQ2_XXS) {
        simd<uint32_t, 16> idx = bb.template replicate_vs_w_hs<8, PB, 2, 1>(2 + 8 * IB + 2 * KS);
        simd<uint32_t, 8> a0 = bb.template select<8, PB>(6 + 8 * IB);
        simd<uint32_t, 8> a1 = bb.template select<8, PB>(7 + 8 * IB);
        simd<uint32_t, 8> a2 = bb.template select<8, PB>(8 + 8 * IB);
        simd<uint32_t, 8> a3 = bb.template select<8, PB>(9 + 8 * IB);
        simd<uint32_t, 8> aux = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
        sc8 = d * (0.5f + simd<float, 8>(aux >> 28)) * 0.25f;
        simd<uint32_t, 16> ar = aux.template replicate_vs_w_hs<8, 1, 2, 0>(0);
        simd<uint32_t, 16> s7 = (ar >> (14 * KS + 7 * l2)) & 127;
        simd<uint32_t, 16> par = s7 ^ (s7 >> 4);
        par ^= par >> 2;
        par ^= par >> 1;
        simd<uint16_t, 16> sb = s7 | ((par & 1) << 7);   // == KSIGNS_IQ2XS[s7]
        simd<uint64_t, 16> g = slm_gather<uint64_t, 16>(idx * 8u);
        simd<uint8_t, 128> gb = g.template bit_cast_view<uint8_t>();
        gf = gb;
        simd<uint16_t, 128> sbx = sb.template replicate_vs_w_hs<16, 1, 8, 0>(0);
        simd<uint16_t, 128> el(0, 1);
        simd<float, 128> ng = -gf;
        gf.merge(ng, (sbx & (simd<uint16_t, 128>(1) << (el & 7))) != 0);
    } else {
        static_assert(DT == DT_IQ1_M, "iq_decode_half8: unsupported dtype");
        simd<uint32_t, 16> q = bb.template replicate_vs_w_hs<8, PB, 2, 1>(4 * IB + 2 * KS);
        simd<uint32_t, 16> h = bb.template replicate_vs_w_hs<8, PB, 2, 0>(32 + 2 * IB + KS);
        simd<uint32_t, 16> idx = q | ((h << (8 - 4 * l2)) & 0x700);
        simd<uint32_t, 16> dmask = simd<uint32_t, 16>(0x08) << (4 * l2);
        simd<float, 16> delta(0.125f);
        delta.merge(simd<float, 16>(-0.125f), (h & dmask) != 0);
        simd<uint64_t, 16> g = slm_gather<uint64_t, 16>(idx * 8u);
        simd<int8_t, 128> gi = g.template bit_cast_view<int8_t>();
        gf = gi;
        gf += delta.template replicate_vs_w_hs<16, 1, 8, 0>(0);
        simd<uint32_t, 8> s = bw.template select<8, PW>(24 + IB / 2);
        const int SH = 6 * (IB & 1) + 3 * KS;
        sc8 = d * simd<float, 8>(2 * ((s >> SH) & 7) + 1);
    }
    gf *= sc8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
    return gf;
}

// Round-to-nearest-even f32 -> bf16 bits (finite inputs).
template <int N>
ESIMD_INLINE simd<uint16_t, N> iq_f32_to_bf16(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> lsb = (u >> 16) & 1;
    u = u + 0x7FFFu + lsb;
    return convert<uint16_t>(u >> 16);
}

template <int DT, int TT>
struct IqMoeGateUpDpasKernel {
    static_assert(TT >= 1 && (2 % TT) == 0, "IqMoeGateUpDpasKernel: TT (16-token tiles) must divide 2");
    static_assert(IqGridN<DT>::N % 32 == 0, "IqMoeGateUpDpasKernel: codebook size must be a multiple of 32");
    const uint8_t* const* gate_ptrs;
    const uint8_t* const* up_ptrs;
    const int* tiles;           // n_tiles x {slot, off, nt}
    const int* tok_idx;         // [n_pairs] activation row of sorted pair i
    const uint64_t* grids;
    const uint16_t* x;          // bf16 [*, ncols]
    uint16_t* gu;               // bf16 [n_pairs, nrows]
    int nrows, ncols, wg_per_tile;

    // One 16-element k-step (half KS of sub-block ib): decode the 8 rows' weights to a bf16 tile,
    // then for each live 16-token tile gather the activations (b operand) and accumulate.
    template <int KS>
    ESIMD_INLINE void half_step(simd<float, 128 * TT>& acc, simd<uint16_t, 8 * IQ_PW<DT>> wd,
                                simd<float, 8> dd, int ib, uint32_t kb0, int tc,
                                simd<uint32_t, 16 * TT> xoff) const {
        const uint32_t kb = kb0 + (uint32_t)(ib * 32 + KS * 16) * 2u;
        simd<uint16_t, 128> ab = iq_f32_to_bf16<128>(iq_decode_half8<DT, KS>(wd, dd, ib));
        simd<iq_bf16, 128> a_t = ab.template bit_cast_view<iq_bf16>();
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
            if (tt * 16 < tc) {
                simd<uint32_t, 128> raw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                    xesimd::cache_hint::cached, xesimd::cache_hint::cached, 16, uint32_t>(
                    (const uint32_t*)x, xoff.template select<16, 1>(tt * 16) + kb);
                simd<iq_bf16, 256> b_t = raw.template bit_cast_view<iq_bf16>();
                acc.template select<128, 1>(tt * 128) = xmx_ns::dpas<8, 8, float, float, iq_bf16, iq_bf16>(
                    simd<float, 128>(acc.template select<128, 1>(tt * 128)), b_t, a_t);
            }
        }
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int BB = IqTraits<DT>::BLOCK_BYTES;
        constexpr int GN = IqGridN<DT>::N;
        slm_init<GN * 8>();
        const int lid = (int)item.get_local_id(0);
        const int local = (int)item.get_local_range(0);
        const int wg = (int)item.get_group(0);
        // Codebook -> SLM: written once here, read-only after the barrier (every thread of the
        // work-group reaches it: no return precedes it).
        const uint64_t* grid = grids + IqTraits<DT>::GRID_OFF;
        for (int c = lid; c < GN / 32; c += local)
            slm_block_store<uint64_t, 32>((uint32_t)c * 256u, block_load<uint64_t, 32>(grid + c * 32));
        barrier();

        const int ti = wg / wg_per_tile;
        const int n0 = ((wg - ti * wg_per_tile) * local + lid) * 8;   // < nrows by launch shape
        const int slot = tiles[3 * ti + 0];
        const int off = tiles[3 * ti + 1];
        const int nt = tiles[3 * ti + 2];
        if (nt <= 0) return;
        const uint8_t* gw = gate_ptrs[slot];
        const uint8_t* uw = up_ptrs[slot];
        if (gw == nullptr || uw == nullptr) {
#pragma unroll 1
            for (int t = 0; t < nt; ++t)
                block_store<uint16_t, 8>(gu + (size_t)(off + t) * nrows + n0, simd<uint16_t, 8>(0));
            return;
        }
        const int nb = ncols / IQ_QK;
        const uint32_t row_bytes = (uint32_t)nb * BB;
        const uint16_t* gbase = (const uint16_t*)(gw + (size_t)n0 * row_bytes);
        const uint16_t* ubase = (const uint16_t*)(uw + (size_t)n0 * row_bytes);
        const uint32_t x_pitch = (uint32_t)ncols * 2u;
        simd<uint32_t, 16> m16(0, 1);

#pragma unroll 1
        for (int t0 = 0; t0 < nt; t0 += 16 * TT) {
            const int tc = (nt - t0) < 16 * TT ? (nt - t0) : 16 * TT;
            simd<uint32_t, 16 * TT> xoff;
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                // Lane index within the super-tile, clamped to the last live pair (tc - 1): the
                // tok_idx gather is unconditional, so a dead 16-token tile (tt * 16 >= tc) must
                // still read inside [off + t0, off + t0 + tc) (else OOB past n_pairs).
                simd<uint32_t, 16> mm = m16 + (uint32_t)(tt * 16);
                mm.merge(simd<uint32_t, 16>((uint32_t)(tc - 1)), mm > (uint32_t)(tc - 1));
                simd<uint32_t, 16> p = (uint32_t)(off + t0) + mm;
                simd<int, 16> row = gather<int, 16>(tok_idx, p * 4u);
                xoff.template select<16, 1>(tt * 16) = simd<uint32_t, 16>(row) * x_pitch;
            }
            simd<float, 128 * TT> ag(0.0f), au(0.0f);
#pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const uint32_t boff = (uint32_t)b * BB;
                const uint32_t kb0 = (uint32_t)(b * IQ_QK) * 2u;
                // Gate then up: only one matrix's block words are live at a time (128-GRF budget);
                // the activation tiles are re-gathered for the up pass (L1-resident).
                {
                    simd<uint16_t, 8 * IQ_PW<DT>> wd = iq_load_rows8<DT>(gbase, row_bytes, boff);
                    const simd<float, 8> dd = iq_block_d8<DT>(wd);
                    // Runtime sub-block loop: a fully unrolled block lets the scheduler hoist
                    // every decode and spill (measured 17 KB/thread on bmg).
#pragma unroll 1
                    for (int ib = 0; ib < 8; ++ib) {
                        half_step<0>(ag, wd, dd, ib, kb0, tc, xoff);
                        half_step<1>(ag, wd, dd, ib, kb0, tc, xoff);
                    }
                }
                {
                    simd<uint16_t, 8 * IQ_PW<DT>> wd = iq_load_rows8<DT>(ubase, row_bytes, boff);
                    const simd<float, 8> dd = iq_block_d8<DT>(wd);
#pragma unroll 1
                    for (int ib = 0; ib < 8; ++ib) {
                        half_step<0>(au, wd, dd, ib, kb0, tc, xoff);
                        half_step<1>(au, wd, dd, ib, kb0, tc, xoff);
                    }
                }
            }
            // acc[n * 16 + m] = C[token m, row n0 + n]; SwiGLU, bf16, one 16-byte store per token.
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                if (tt * 16 < tc) {
                    simd<float, 128> g = ag.template select<128, 1>(tt * 128);
                    simd<float, 128> u = au.template select<128, 1>(tt * 128);
                    simd<float, 128> hv = g / (1.0f + sycl::ext::intel::esimd::exp(-g)) * u;
                    simd<uint16_t, 128> hb = iq_f32_to_bf16<128>(hv);
#pragma unroll
                    for (int m = 0; m < 16; ++m) {
                        if (tt * 16 + m < tc)
                            block_store<uint16_t, 8>(gu + (size_t)(off + t0 + tt * 16 + m) * nrows + n0,
                                                     simd<uint16_t, 8>(hb.template select<8, 16>(m)));
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// KD-12 (task 11-10-qwen38-flash-next-iq2xs-s1-perf, kd/KD-12-design.md): row-tiled grouped
// gate/up + SwiGLU for the decode-shaped chunks (nt = 1 per chunk; any nt is still correct).
// Selected inside laiath_esimd_moe_gate_up_swiglu_iq_grouped when nrows % 8 == 0 (same contract,
// no new entry). One thread = 8 consecutive weight rows x the blocks b = k, k + ks, ... of ONE
// chunk; per 256-element block the 8 rows' raw bytes are gathered once as u16 words
// (iq_load_rows8, every read inside the block), each 16-element half sub-block is decoded for the
// 8 rows into fp32 with the codebook in SLM (iq_decode_half8, the KD-6 decoder, so the element
// order / scales are the ones its oracle test proved) and FMA'd against the token's fp32 x.
// Partials of the ks threads of a row group meet in SLM and are summed in fixed k order by k == 0
// (deterministic, no atomics). fp32 throughout (no bf16 rounding: the output contract is f32).
// SLM: [0, GN*8) codebook (read-only after the first barrier), then [GUD_MAX_LOCAL][16] f32
// partials. Every thread reaches every barrier (no return in the kernel body).
// ---------------------------------------------------------------------------
constexpr int GUD_MAX_LOCAL = 64;

template <int DT, int R>
struct IqMoeGateUpDecodeKernel {
    static_assert(R == 8, "IqMoeGateUpDecodeKernel: R (rows per thread) must be the 8-row iq_decode_half8 tile");
    static_assert(IqGridN<DT>::N % 32 == 0, "IqMoeGateUpDecodeKernel: codebook size must be a multiple of 32");
    const uint8_t* const* gate_ptrs;
    const uint8_t* const* up_ptrs;
    const int* chunks;          // n_chunks x {slot, x_row, out_row, nt}
    const uint64_t* grids;
    const float* input;         // [*, ncols] f32
    float* output;              // [*, nrows] f32
    int nrows, ncols, ks, rgw, wg_per_chunk;

    // One matrix (gate or up) of block b: 8 rows x 256 elements dotted with xv into acc[r*16 + e].
    ESIMD_INLINE void block_dot(simd<float, 128>& acc, const uint16_t* base, uint32_t row_bytes,
                                uint32_t boff, simd<float, IQ_QK>& xv) const {
        simd<uint16_t, 8 * IQ_PW<DT>> wd = iq_load_rows8<DT>(base, row_bytes, boff);
        const simd<float, 8> dd = iq_block_d8<DT>(wd);
        // Runtime sub-block loop (KD-6 field 6: an unrolled block lets the scheduler hoist every
        // decode and spill).
#pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            simd<float, 32> x32 = xv.template select<32, 1>(ib * 32);
            acc += iq_decode_half8<DT, 0>(wd, dd, ib) *
                   simd<float, 16>(x32.template select<16, 1>(0)).template replicate<8>();
            acc += iq_decode_half8<DT, 1>(wd, dd, ib) *
                   simd<float, 16>(x32.template select<16, 1>(16)).template replicate<8>();
        }
    }

    // acc[r*16 + e] -> per-row sums [8], fixed pairwise order.
    static ESIMD_INLINE simd<float, 8> row_sums(simd<float, 128> a) {
        simd<float, 64> s1 = a.template select<64, 2>(0) + a.template select<64, 2>(1);
        simd<float, 32> s2 = s1.template select<32, 2>(0) + s1.template select<32, 2>(1);
        simd<float, 16> s3 = s2.template select<16, 2>(0) + s2.template select<16, 2>(1);
        return s3.template select<8, 2>(0) + s3.template select<8, 2>(1);
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        constexpr int BB = IqTraits<DT>::BLOCK_BYTES;
        constexpr int GN = IqGridN<DT>::N;
        constexpr uint32_t RED = (uint32_t)GN * 8u;
        slm_init<GN * 8 + GUD_MAX_LOCAL * 16 * 4>();
        const int lid = (int)item.get_local_id(0);
        const int local = (int)item.get_local_range(0);
        const int wg = (int)item.get_group(0);
        // Codebook -> SLM: written once, read-only after this barrier.
        const uint64_t* grid = grids + IqTraits<DT>::GRID_OFF;
        for (int c = lid; c < GN / 32; c += local)
            slm_block_store<uint64_t, 32>((uint32_t)c * 256u, block_load<uint64_t, 32>(grid + c * 32));
        barrier();

        const int ci = wg / wg_per_chunk;
        const int rgl = lid / ks;
        const int k = lid - rgl * ks;
        const int n0 = ((wg - ci * wg_per_chunk) * rgw + rgl) * 8;
        const bool rowok = n0 < nrows;          // last work-group of a chunk may be partial
        const int slot = chunks[4 * ci + 0];
        const int x_row = chunks[4 * ci + 1];
        const int out_row = chunks[4 * ci + 2];
        const int nt = chunks[4 * ci + 3];      // uniform per work-group (one chunk)
        const uint8_t* gw = gate_ptrs[slot];
        const uint8_t* uw = up_ptrs[slot];
        const bool live = gw != nullptr && uw != nullptr;   // uniform per work-group
        const int nb = ncols / IQ_QK;
        const uint32_t row_bytes = (uint32_t)nb * BB;
        const uint16_t* gbase = live ? (const uint16_t*)(gw + (size_t)n0 * row_bytes) : nullptr;
        const uint16_t* ubase = live ? (const uint16_t*)(uw + (size_t)n0 * row_bytes) : nullptr;
        const uint32_t mine = RED + (uint32_t)lid * 64u;
        const uint32_t grp = RED + (uint32_t)(rgl * ks) * 64u;

#pragma unroll 1
        for (int t = 0; t < nt; ++t) {
            simd<float, 128> ag(0.0f), au(0.0f);
            if (live && rowok) {
                const float* xr = input + (size_t)(x_row + t) * ncols;
#pragma unroll 1
                for (int b = k; b < nb; b += ks) {
                    simd<float, IQ_QK> xv = load_x256(xr + (size_t)b * IQ_QK);
                    const uint32_t boff = (uint32_t)b * BB;
                    block_dot(ag, gbase, row_bytes, boff, xv);
                    block_dot(au, ubase, row_bytes, boff, xv);
                }
            }
            simd<float, 16> part;
            part.template select<8, 1>(0) = row_sums(ag);
            part.template select<8, 1>(8) = row_sums(au);
            slm_block_store<float, 16>(mine, part);
            barrier();
            if (k == 0 && rowok) {
                simd<float, 8> g(0.0f), u(0.0f);
#pragma unroll 1
                for (int kk = 0; kk < ks; ++kk) {
                    g += slm_block_load<float, 8>(grp + (uint32_t)kk * 64u);
                    u += slm_block_load<float, 8>(grp + (uint32_t)kk * 64u + 32u);
                }
                simd<float, 8> h = g / (1.0f + sycl::ext::intel::esimd::exp(-g)) * u;
                if (!live) h = 0.0f;
                block_store<float, 8>(output + (size_t)(out_row + t) * nrows + n0, h);
            }
            barrier();                          // SLM partials reused by the next token
        }
    }
};

#ifdef LAIATH_IQ2_NEGATIVE_CONTROL
// K2 negative control (design field 10): building this TU with -DLAIATH_IQ2_NEGATIVE_CONTROL must
// fail on the static_asserts above (TM=3 does not divide 16; dtype 17 = IQ2_XS is not decoded;
// KD-6: TT=3 does not divide 2; KD-12: R=4 is not the 8-row decode tile).
template struct IqMoeGateUpSwigluKernel<DT_IQ2_S, 4, 4, 3>;
template struct IqMoeGateUpDpasKernel<DT_IQ2_S, 3>;
template struct IqMoeGateUpDecodeKernel<DT_IQ2_S, 4>;
template struct IqMoeGateUpGv2Kernel<DT_IQ2_S, 3>;   // GV2: RGW = 3 is not a supported work-group
template struct IqMoeGateUpGv2Kernel<DT_IQ2_S, 3, true>;   // GV3: same RGW guard on the pipelined path
template struct IqMoeGateUpQ8Kernel<4>;   // GQ8: RGW = 4 is not a supported work-group
inline void laiath_iq2_negative_control_dtype(const uint8_t* b, const uint64_t* g, simd<float, IQ_QK>& w) {
    iq_decode_block<17>(b, g, w);
}
#endif

constexpr int MV_ROWS = 4;
constexpr int MV_KSPLIT = 4;
constexpr int GG_ROWS = 4;
constexpr int GG_KSPLIT = 4;
constexpr int GG_TM = 16;

template <int DT>
int iq_matvec_launch(const char* name, const void* weight, const float* input, float* output,
                     int nrows, int ncols) {
    try {
        if (nrows <= 0) return 0;
        if (ncols <= 0 || (ncols % IQ_QK) != 0) {
            std::fprintf(stderr, "[LAIATH] %s: ncols=%d not a positive multiple of 256\n", name, ncols);
            return -4;
        }
        auto& q = get_queue();
        const uint64_t* grids = iq_grids_device(q);
        constexpr int LOCAL = MV_ROWS * MV_KSPLIT;
        const int groups = (nrows + MV_ROWS - 1) / MV_ROWS;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)groups * LOCAL, LOCAL),
                           IqMatvecKernel<DT, MV_ROWS, MV_KSPLIT>{
                               (const uint8_t*)weight, grids, input, output, nrows, ncols});
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] %s error: %s\n", name, e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] %s unknown foreign exception\n", name);
        return -3;
    }
}

template <int DT>
void iq_grouped_submit(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                       const void* const* up_ptrs, const int* chunks, int n_chunks,
                       const float* input, float* output, int nrows, int ncols) {
    constexpr int LOCAL = GG_ROWS * GG_KSPLIT;
    const int row_groups = (nrows + GG_ROWS - 1) / GG_ROWS;
    const size_t groups = (size_t)n_chunks * (size_t)row_groups;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * LOCAL, LOCAL),
                       IqMoeGateUpSwigluKernel<DT, GG_ROWS, GG_KSPLIT, GG_TM>{
                           (const uint8_t* const*)gate_ptrs, (const uint8_t* const*)up_ptrs, chunks,
                           grids, input, output, nrows, ncols, row_groups, n_chunks});
    });
}

// KD-12 decode tile geometry: ks threads split the nb blocks of a row group (smallest divisor of
// nb that is >= nb / GUD_BPT, else 16); rgw row groups per work-group fill up to GUD_LOCAL threads
// (the last work-group of a chunk may hold rows past nrows: they compute nothing and store nothing).
constexpr int GUD_BPT = 1;
constexpr int GUD_LOCAL = 32;

inline int gud_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::atoi(v) : dflt;
}

template <int DT>
void iq_grouped_decode_submit(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                              const void* const* up_ptrs, const int* chunks, int n_chunks,
                              const float* input, float* output, int nrows, int ncols) {
    // ks <= 16 <= GUD_LOCAL <= GUD_MAX_LOCAL, so the work-group target is always GUD_LOCAL
    // threads (the former clamps to ks and to GUD_MAX_LOCAL could not fire).
    static_assert(GUD_LOCAL >= 16 && GUD_LOCAL <= GUD_MAX_LOCAL,
                  "GUD_LOCAL must cover the largest K split (16) and fit the SLM partials");
    const int nb = ncols / IQ_QK;
    const int want = (nb + GUD_BPT - 1) / GUD_BPT;
    // Smallest divisor of nb in [want, min(16, nb)], else 16. nb <= 16 always finds d = nb, so
    // ks <= nb for every nb >= 1 (callers pass ncols a positive multiple of IQ_QK).
    int ks = 16;
    for (int d = want; d <= 16 && d <= nb; ++d)
        if (nb % d == 0) { ks = d; break; }
    const int row_groups = nrows / 8;
    int rgw = GUD_LOCAL / ks;
    if (rgw > row_groups) rgw = row_groups;
    const int local = rgw * ks;
    const int wg_per_chunk = (row_groups + rgw - 1) / rgw;
    const size_t groups = (size_t)n_chunks * (size_t)wg_per_chunk;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * local, local),
                       IqMoeGateUpDecodeKernel<DT, 8>{
                           (const uint8_t* const*)gate_ptrs, (const uint8_t* const*)up_ptrs, chunks,
                           grids, input, output, nrows, ncols, ks, rgw, wg_per_chunk});
    });
}

// Main DLL only (t667): the GV2/GV3 and GQ8 launchers below instantiate their kernels, so in the LGRF TU
// (esimd_moe_gate_up_iq_dpas_lgrf.cpp) they would add same-named duplicate kernels to the LGRF image.
#ifndef LAIATH_IQ2_DEVICE_HELPERS_ONLY
// GV2 launch: one thread per weight row, RGW = LAIATH_GU2_RGW (8, 16 or 32; default 16) rows per
// work-group. Rows past nrows return before any weight access.
static_assert(GV_K2_KSPLIT == GG_KSPLIT, "GV2 replays K2's K_SPLIT combination order");

template <int DT, int RGW, bool PIPE>
void iq_gv2_submit_t(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                     const void* const* up_ptrs, const int* chunks, int n_items, int rows_k,
                     const float* input, float* output, int nrows, int ncols) {
    const int wg_per_item = (nrows + RGW - 1) / RGW;
    const size_t groups = (size_t)n_items * (size_t)wg_per_item;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * RGW, RGW),
                       IqMoeGateUpGv2Kernel<DT, RGW, PIPE>{
                           (const uint8_t* const*)gate_ptrs, (const uint8_t* const*)up_ptrs, chunks, grids,
                           input, output, nrows, ncols, n_items, rows_k});
    });
}

// t656: GV3 (PIPE) is OPT-IN (LAIATH_GU2_PIPE=1, read per call; default RGW 8 when on, the bench best:
// gv3_rgw8 1.07x vs GV2 RGW 16 at U = 27). It is bit-equal to K2 in the kernel tests and the t656 bench,
// BUT the engine run with it on generated different text than GV2 / K2 (T656 md5 5acbd6f vs b46bef6,
// engine K2 == GV2), cause not found (perf/T656-expert-kernel-design.md "GV3 engine divergence"), so the
// default stays GV2 (RGW 16). LAIATH_GU2_RGW = 8 / 16 / 32 overrides the work-group either way.
template <int DT, bool PIPE>
void iq_gv2_submit_p(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                     const void* const* up_ptrs, const int* chunks, int n_items, int rows_k,
                     const float* input, float* output, int nrows, int ncols) {
    const int rgw = gud_env_int("LAIATH_GU2_RGW", PIPE ? 8 : 16);
    if (rgw == 8)
        iq_gv2_submit_t<DT, 8, PIPE>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols);
    else if (rgw == 32)
        iq_gv2_submit_t<DT, 32, PIPE>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols);
    else
        iq_gv2_submit_t<DT, 16, PIPE>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols);
}

template <int DT>
void iq_gv2_submit(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                   const void* const* up_ptrs, const int* chunks, int n_items, int rows_k,
                   const float* input, float* output, int nrows, int ncols) {
    if (gud_env_int("LAIATH_GU2_PIPE", 0) != 0)
        iq_gv2_submit_p<DT, true>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols);
    else
        iq_gv2_submit_p<DT, false>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols);
}

// GQ8 scratch (q8 activations of up to GV_TMAX verify rows): one device allocation per SYCL context,
// grown on demand. A grow waits for the queue first (an in-flight GQ8 launch may still read the old
// buffer); in-order queue, so later launches see the new pointer.
struct Q8Scratch {
    int* xq;
    float* dx;
};
Q8Scratch iq_q8_scratch(sycl::queue& q, size_t n_elems) {
    static std::mutex mu;
    static std::optional<sycl::context> ctx;
    static int* xq = nullptr;
    static float* dx = nullptr;
    static size_t cap = 0;
    std::lock_guard<std::mutex> lk(mu);
    sycl::context cur = q.get_context();
    if (xq != nullptr && ctx.has_value() && *ctx == cur && n_elems <= cap) return {xq, dx};
    if (xq != nullptr && ctx.has_value() && *ctx == cur) {
        q.wait();
        sycl::free(xq, q);
        sycl::free(dx, q);
    }
    xq = sycl::malloc_device<int>(n_elems / 4, q);
    dx = sycl::malloc_device<float>(n_elems / 32, q);
    if (xq == nullptr || dx == nullptr) throw std::runtime_error("iq q8 scratch malloc_device failed");
    cap = n_elems;
    ctx = cur;
    return {xq, dx};
}

// GQ8 launch: quantize the m activation rows, then the q8 rows kernel (RGW = LAIATH_GU_Q8_RGW, 8 or 16;
// default 8, the measured best).
void iq_q8_rows_submit(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                       const void* const* up_ptrs, int m, int k, const float* input, float* output,
                       int nrows, int ncols) {
    const size_t n_elems = (size_t)m * (size_t)ncols;
    Q8Scratch s = iq_q8_scratch(q, (size_t)GV_TMAX * (size_t)ncols > n_elems ? (size_t)GV_TMAX * (size_t)ncols : n_elems);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_elems / 32), Q8QuantKernel{input, s.xq, s.dx});
    });
    const int n_items = m * k;
    const int rgw = gud_env_int("LAIATH_GU_Q8_RGW", 8) == 16 ? 16 : 8;
    auto launch = [&](auto rgw_c) {
        constexpr int RGW = decltype(rgw_c)::value;
        const int wg_per_item = (nrows + RGW - 1) / RGW;
        const size_t groups = (size_t)n_items * (size_t)wg_per_item;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(groups * RGW, RGW),
                           IqMoeGateUpQ8Kernel<RGW>{(const uint8_t* const*)gate_ptrs, (const uint8_t* const*)up_ptrs,
                                                    grids, s.xq, s.dx, output, nrows, ncols, n_items, k});
        });
    };
    if (rgw == 16) launch(std::integral_constant<int, 16>{});
    else launch(std::integral_constant<int, 8>{});
}

inline void iq_gv2_dispatch(int dtype, sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                            const void* const* up_ptrs, const int* chunks, int n_items, int rows_k,
                            const float* input, float* output, int nrows, int ncols) {
    switch (dtype) {
        case DT_IQ2_S:   iq_gv2_submit<DT_IQ2_S>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols); break;
        case DT_IQ2_XXS: iq_gv2_submit<DT_IQ2_XXS>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols); break;
        default:         iq_gv2_submit<DT_IQ1_M>(q, grids, gate_ptrs, up_ptrs, chunks, n_items, rows_k, input, output, nrows, ncols); break;
    }
}

// GV2 serves a call unless LAIATH_GU2=0 (read per call: the A/B and rollback knob).
inline bool gv2_on(int /*ncols*/) {
    return gud_env_int("LAIATH_GU2", 1) != 0;
}
#endif  // LAIATH_IQ2_DEVICE_HELPERS_ONLY

constexpr int GD_TT = 2;   // KD-6 DPAS gate/up: 2 x 16-token tiles per thread

// Work-group = `local` row groups (8 rows each) of one tile; local divides nrows / 8.
inline int iq_dpas_local(int row_groups) {
    for (int l = 16; l > 1; l >>= 1)
        if (row_groups % l == 0) return l;
    return 1;
}

template <int DT>
void iq_dpas_submit(sycl::queue& q, const uint64_t* grids, const void* const* gate_ptrs,
                    const void* const* up_ptrs, const int* tiles, int n_tiles, const int* tok_idx,
                    const void* x_bf16, void* gu_bf16, int nrows, int ncols) {
    const int row_groups = nrows / 8;
    const int local = iq_dpas_local(row_groups);
    const int wg_per_tile = row_groups / local;
    const size_t groups = (size_t)n_tiles * (size_t)wg_per_tile;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * local, local),
                       IqMoeGateUpDpasKernel<DT, GD_TT>{
                           (const uint8_t* const*)gate_ptrs, (const uint8_t* const*)up_ptrs, tiles, tok_idx,
                           grids, (const uint16_t*)x_bf16, (uint16_t*)gu_bf16, nrows, ncols, wg_per_tile});
    });
}

} // namespace

// esimd_moe_gate_up_iq_dpas_lgrf.cpp includes this TU for the device helpers above (decode, codebook
// traits) with LAIATH_IQ2_DEVICE_HELPERS_ONLY defined; the FFI entries below stay main-DLL only.
#ifndef LAIATH_IQ2_DEVICE_HELPERS_ONLY

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
// KD-6 fused gate/up kernel (256 GRF) in the LGRF DLL (esimd_moe_gate_up_iq_dpas_lgrf.cpp): its spir64
// image is linked from the TU objects directly, so the B70 JIT honours the kernel's grf_size<256> property
// (the main DLL's -fsycl-link image does not). Resolved once.
typedef int (*IqDpasFusedFn)(void* queue, int dtype, const uint64_t* grids, const void* const* gate_ptrs,
                             const void* const* up_ptrs, const int* tiles, int n_tiles, const int* tok_idx,
                             const void* x_bf16, void* gu_bf16, int nrows, int ncols);
IqDpasFusedFn iq_dpas_fused_fn() {
    static IqDpasFusedFn f = [] {
        const char* name = "laiath_esimd_moe_gate_up_swiglu_iq_dpas_lgrf";
#if defined(_WIN32)
        HMODULE h = GetModuleHandleA("laiath_kernels_lgrf.dll");
        if (h) return reinterpret_cast<IqDpasFusedFn>(GetProcAddress(h, name));
        h = LoadLibraryA("laiath_kernels_lgrf.dll");
        if (!h) return static_cast<IqDpasFusedFn>(nullptr);
        FARPROC sym = GetProcAddress(h, name);
        if (!sym) { FreeLibrary(h); return static_cast<IqDpasFusedFn>(nullptr); }
        static HMODULE keep = h;   // the symbol lives in h: keep it loaded for the process lifetime
        (void)keep;
        return reinterpret_cast<IqDpasFusedFn>(sym);
#else
        void* p = dlsym(RTLD_DEFAULT, name);
        if (!p) {
            void* h = dlopen("liblaiath_kernels_lgrf.so", RTLD_NOW | RTLD_GLOBAL);
            if (h) {
                p = dlsym(h, name);
                if (!p) {
                    dlclose(h);    // symbol missing: release the handle opened here
                } else {
                    static void* keep = h;   // the symbol lives in h: keep it loaded for the process lifetime
                    (void)keep;
                }
            }
        }
        return reinterpret_cast<IqDpasFusedFn>(p);
#endif
    }();
    return f;
}
}  // namespace

// Existing entry considered: laiath_esimd_dequant_matvec_q6_k (same signature, per-dtype symbol;
// see file header). New QUANT_KERNELS row 22 (IQ2_S).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_iq2_s(const void* weight, const float* input, float* output,
                                      int nrows, int ncols) {
    return iq_matvec_launch<DT_IQ2_S>("esimd iq2_s matvec", weight, input, output, nrows, ncols);
}

// Existing entry considered: laiath_esimd_dequant_matvec_q6_k (see file header). Row 16 (IQ2_XXS).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_iq2_xxs(const void* weight, const float* input, float* output,
                                        int nrows, int ncols) {
    return iq_matvec_launch<DT_IQ2_XXS>("esimd iq2_xxs matvec", weight, input, output, nrows, ncols);
}

// Existing entry considered: laiath_esimd_dequant_matvec_q6_k (see file header). Row 29 (IQ1_M).
extern "C" LAIATH_API
int laiath_esimd_dequant_matvec_iq1_m(const void* weight, const float* input, float* output,
                                      int nrows, int ncols) {
    return iq_matvec_launch<DT_IQ1_M>("esimd iq1_m matvec", weight, input, output, nrows, ncols);
}

// Existing entries considered: laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(_m) and
// laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf (see file header): neither takes an AOS codebook
// block. Routed gate/up for IQ2_S/IQ2_XXS/IQ1_M, decode (chunks {i, 0, i, 1}) and prefill
// (chunks {e, t0, t0, nt} over an expert-sorted gathered input). gate_ptrs/up_ptrs/chunks are
// device-readable (USM device or shared) arrays; gate_ptrs[slot]/up_ptrs[slot] point at the raw
// GGUF bytes of one expert matrix [nrows, ncols]. Returns 0, -1/-2/-3 on exceptions,
// -4 on bad arguments.
// KD-12 (kd/KD-12-design.md, DA-32 "extend before adding"): this entry is extended in place, not
// duplicated. The decode caller (qwen4exp_moe.rs expert_kernels, chunks {i,0,i,1}) and the
// per-pair prefill fallback already pass exactly this contract over the C-A2 slot pointers, so a
// faster kernel behind the same symbol needs no host or layout change. nrows % 8 == 0 selects
// the row-tiled IqMoeGateUpDecodeKernel (8 rows x ks-way block split per row group); other nrows
// keep the K2 kernel. A null gate/up slot pointer writes +0 rows on the KD-12 path.
// KD1 (task 12-11-qwen38-flash-iq2-mtp, scope/kd1-head-moe.md): dtype 42 (Q2_0) is served by
// the row-tiled Q2_0 kernel in esimd_q2_0.cpp (same chunk contract and f32 output; requires
// nrows % 8 == 0, ncols % 64 == 0). Extending this entry (DA-32 "extend before adding") keeps
// the qwen4exp decode caller unchanged for a Q2_0 gate/up dtype (the MTP head experts).
extern "C" int laiath_internal_moe_gate_up_swiglu_q2_0_grouped(
    const void* const* gate_ptrs, const void* const* up_ptrs, const int* chunks, int n_chunks,
    const float* input, float* output, int nrows, int ncols);

extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_iq_grouped(int dtype, const void* const* gate_ptrs,
                                               const void* const* up_ptrs, const int* chunks,
                                               int n_chunks, const float* input, float* output,
                                               int nrows, int ncols) {
    if (dtype == 42)
        return laiath_internal_moe_gate_up_swiglu_q2_0_grouped(gate_ptrs, up_ptrs, chunks, n_chunks,
                                                               input, output, nrows, ncols);
    try {
        if (n_chunks <= 0 || nrows <= 0) return 0;
        if (ncols <= 0 || (ncols % IQ_QK) != 0 || gate_ptrs == nullptr || up_ptrs == nullptr ||
            chunks == nullptr) {
            std::fprintf(stderr, "[LAIATH] iq grouped gate/up: bad args ncols=%d\n", ncols);
            return -4;
        }
        if (dtype != DT_IQ2_S && dtype != DT_IQ2_XXS && dtype != DT_IQ1_M) {
            std::fprintf(stderr, "[LAIATH] iq grouped gate/up: unsupported dtype %d\n", dtype);
            return -4;
        }
        auto& q = get_queue();
        const uint64_t* grids = iq_grids_device(q);
        // KD-12: the row-tiled kernel is OPT-IN (LAIATH_KD12_GU=1, read per call): on card0 it
        // measured slower than K2 for all three dtypes (kd/KD-12-design.md §13: 74-119 us vs
        // 60-66 us per 10-expert 640x2560 call), so K2 stays the default. When opted in it serves
        // every nrows % 8 == 0 call; LAIATH_KD12=0 forces K2 regardless. One-shot KERNEL-TIER
        // line per opted-in outcome = engagement proof; the default K2 path prints nothing (HEAD).
        const bool kd12_env = gud_env_int("LAIATH_KD12", 1) != 0 && gud_env_int("LAIATH_KD12_GU", 0) != 0;
        const bool fast = kd12_env && (nrows % 8) == 0;
        static std::once_flag tier_fast, tier_fb;
        if (fast) {
            std::call_once(tier_fast, [] { std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_gate_up_iq_grouped tier=fast kernel=kd12_rowtile\n"); });
            switch (dtype) {
                case DT_IQ2_S:   iq_grouped_decode_submit<DT_IQ2_S>(q, grids, gate_ptrs, up_ptrs, chunks, n_chunks, input, output, nrows, ncols); break;
                case DT_IQ2_XXS: iq_grouped_decode_submit<DT_IQ2_XXS>(q, grids, gate_ptrs, up_ptrs, chunks, n_chunks, input, output, nrows, ncols); break;
                default:         iq_grouped_decode_submit<DT_IQ1_M>(q, grids, gate_ptrs, up_ptrs, chunks, n_chunks, input, output, nrows, ncols); break;
            }
            return 0;
        }
        if (kd12_env)
            std::call_once(tier_fb, [&] {
                std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_gate_up_iq_grouped tier=fallback reason=nrows%%8 nrows=%d\n", nrows);
            });
        // GV2 (task 12-11-qwen38-flash-iq2-mtp perf round): bit-equal to K2, same chunk contract.
        if (gv2_on(ncols)) {
            static std::once_flag tier_gv2;
            std::call_once(tier_gv2, [] { std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_gate_up_iq_grouped tier=gv2\n"); });
            iq_gv2_dispatch(dtype, q, grids, gate_ptrs, up_ptrs, chunks, n_chunks, 0, input, output, nrows, ncols);
            return 0;
        }
        switch (dtype) {
            case DT_IQ2_S:   iq_grouped_submit<DT_IQ2_S>(q, grids, gate_ptrs, up_ptrs, chunks, n_chunks, input, output, nrows, ncols); break;
            case DT_IQ2_XXS: iq_grouped_submit<DT_IQ2_XXS>(q, grids, gate_ptrs, up_ptrs, chunks, n_chunks, input, output, nrows, ncols); break;
            default:         iq_grouped_submit<DT_IQ1_M>(q, grids, gate_ptrs, up_ptrs, chunks, n_chunks, input, output, nrows, ncols); break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] iq grouped gate/up error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] iq grouped gate/up error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] iq grouped gate/up unknown foreign exception\n");
        return -3;
    }
}

// GV2 m-row verify entry (task 12-11-qwen38-flash-iq2-mtp perf round, cross-row expert dedup).
// Existing entry considered: laiath_esimd_moe_gate_up_swiglu_iq_grouped (above). Its chunk
// contract cannot express "rows r1, r3 share expert e" (x rows of a chunk are contiguous) and the
// expert ids live on the device (table arm), so the sharing is found in the kernel: slots
// p = r * k + j (r < m, j < k), x row r, out row p, exactly the verify layout {p, p / k, p, 1} that
// `chunks` holds; output row p is bit-equal to the decode entry's row j for x row r. `chunks`
// (4 * m * k i32 of that layout) is used only by the K2 fallback (LAIATH_GU2=0, m > 8,
// m * k > 64, KD-12 opt-in) which runs the grouped entry unchanged. dtype 42 goes to the grouped
// entry (Q2_0 kernel, no dedup).
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_iq_rows(int dtype, const void* const* gate_ptrs,
                                            const void* const* up_ptrs, const int* chunks, int m,
                                            int k, const float* input, float* output, int nrows,
                                            int ncols) {
    const bool kd12_gu = gud_env_int("LAIATH_KD12", 1) != 0 && gud_env_int("LAIATH_KD12_GU", 0) != 0;
    if (dtype == 42 || kd12_gu || m <= 0 || k <= 0 || m > GV_TMAX || m * k > 64 || !gv2_on(ncols) ||
        ncols <= 0 || (ncols % IQ_QK) != 0)
        return laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype, gate_ptrs, up_ptrs, chunks, m * k, input,
                                                          output, nrows, ncols);
    try {
        if (nrows <= 0) return 0;
        if (gate_ptrs == nullptr || up_ptrs == nullptr) {
            std::fprintf(stderr, "[LAIATH] iq rows gate/up: null pointer table\n");
            return -4;
        }
        if (dtype != DT_IQ2_S && dtype != DT_IQ2_XXS && dtype != DT_IQ1_M) {
            std::fprintf(stderr, "[LAIATH] iq rows gate/up: unsupported dtype %d\n", dtype);
            return -4;
        }
        auto& q = get_queue();
        const uint64_t* grids = iq_grids_device(q);
        // GQ8 (t656): opt-in, IQ2_S only, changes numerics (see IqMoeGateUpQ8Kernel). Read per call.
        if (dtype == DT_IQ2_S && (ncols % 512) == 0 && gud_env_int("LAIATH_GU_Q8", 0) != 0) {
            static std::once_flag tier_q8;
            std::call_once(tier_q8, [] { std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_gate_up_iq_rows tier=gq8_dp4a (numerics: q8 activations)\n"); });
            iq_q8_rows_submit(q, grids, gate_ptrs, up_ptrs, m, k, input, output, nrows, ncols);
            return 0;
        }
        static std::once_flag tier_rows;
        std::call_once(tier_rows, [] {
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=moe_gate_up_iq_rows tier=gv2_dedup pipe=%d\n",
                         gud_env_int("LAIATH_GU2_PIPE", 0) != 0 ? 1 : 0);
        });
        iq_gv2_dispatch(dtype, q, grids, gate_ptrs, up_ptrs, nullptr, m * k, k, input, output, nrows, ncols);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] iq rows gate/up error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] iq rows gate/up error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] iq rows gate/up unknown foreign exception\n");
        return -3;
    }
}

// KD-6 (kd/KD-6-design.md): DPAS grouped gate/up + SwiGLU for MoE prefill, bf16 in / bf16 out.
// Existing entry considered: laiath_esimd_moe_gate_up_swiglu_iq_grouped (above). Extending it is
// rejected: its contract is f32 input rows x_row + t (contiguous per chunk) and f32 output, and the
// decode path calls it with one chunk per token; DPAS needs bf16 operands and the prefill caller
// needs a per-pair activation row index (tok_idx) so the [m*k, ncols] gathered input copy is never
// built. laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf: Q4_0 SOA only, LGRF DLL, M_TILE=16 cap.
//
// For each tile c = tiles[3c..3c+3] = {slot, off, nt} and t < nt:
//   gu[(off+t) * nrows + n] = bf16( silu(Wg[slot][n] . x[tok_idx[off+t]]) * (Wu[slot][n] . x[tok_idx[off+t]]) )
// with bf16 x / weights rounded to bf16 and fp32 accumulation. Any nt is fully written; a null
// gate/up pointer writes +0 rows. Requires nrows % 8 == 0, ncols % 256 == 0, every byte offset
// tok_idx * ncols * 2 < 2^32, expert matrices 2-byte aligned. Returns 0, -1/-2/-3, -4 bad args.
extern "C" LAIATH_API
int laiath_esimd_moe_gate_up_swiglu_iq_dpas(int dtype, const void* const* gate_ptrs,
                                            const void* const* up_ptrs, const int* tiles, int n_tiles,
                                            const int* tok_idx, const void* x_bf16, void* gu_bf16,
                                            int nrows, int ncols) {
    try {
        if (n_tiles <= 0) return 0;
        if (nrows <= 0 || (nrows % 8) != 0 || ncols <= 0 || (ncols % IQ_QK) != 0 ||
            gate_ptrs == nullptr || up_ptrs == nullptr || tiles == nullptr || tok_idx == nullptr ||
            x_bf16 == nullptr || gu_bf16 == nullptr) {
            std::fprintf(stderr, "[LAIATH] iq dpas gate/up: bad args nrows=%d ncols=%d\n", nrows, ncols);
            return -4;
        }
        if (dtype != DT_IQ2_S && dtype != DT_IQ2_XXS && dtype != DT_IQ1_M) {
            std::fprintf(stderr, "[LAIATH] iq dpas gate/up: unsupported dtype %d\n", dtype);
            return -4;
        }
        auto& q = get_queue();
        const uint64_t* grids = iq_grids_device(q);
        // Shapes with 16 row groups per work-group (nrows % 128 == 0, e.g. the q4e expert N = 640): the
        // fused kernel (decode once per same-expert tile pair, gate+up in one k-loop; bit-identical to
        // IqMoeGateUpDpasKernel). Other shapes keep IqMoeGateUpDpasKernel. The fused kernel narrows the
        // contract above: every tile nt <= 64 and every tok_idx < 65536 (see the LGRF entry).
        if (iq_dpas_local(nrows / 8) == 16) {
            IqDpasFusedFn f = iq_dpas_fused_fn();
            if (f == nullptr) {
                std::fprintf(stderr, "[LAIATH] iq dpas gate/up: laiath_esimd_moe_gate_up_swiglu_iq_dpas_lgrf "
                                     "not found (LGRF kernel library not loaded)\n");
                return -5;
            }
            return f(static_cast<void*>(&q), dtype, grids, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx,
                     x_bf16, gu_bf16, nrows, ncols);
        }
        switch (dtype) {
            case DT_IQ2_S:   iq_dpas_submit<DT_IQ2_S>(q, grids, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx, x_bf16, gu_bf16, nrows, ncols); break;
            case DT_IQ2_XXS: iq_dpas_submit<DT_IQ2_XXS>(q, grids, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx, x_bf16, gu_bf16, nrows, ncols); break;
            case DT_IQ1_M:   iq_dpas_submit<DT_IQ1_M>(q, grids, gate_ptrs, up_ptrs, tiles, n_tiles, tok_idx, x_bf16, gu_bf16, nrows, ncols); break;
            default: break;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] iq dpas gate/up error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] iq dpas gate/up error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] iq dpas gate/up unknown foreign exception\n");
        return -3;
    }
}

#endif  // LAIATH_IQ2_DEVICE_HELPERS_ONLY
