// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD PTQ1_0 (ggml type 143) embedding row gather (K3 dtype-143 branch, contract C-K143G,
// task 12-10-bonsai27b-mtp-enable WP-S1qK2).
//
//   laiath_esimd_embed_gather_ptq1_0(packed, ids, n_ids, ncols, out) -> i32
//
// Dequantises rows ids[0..n_ids) of a PTQ1_0 [vocab, ncols] table (on-disk 28-B / 128-element
// blocks, read in place) into out[n_ids, ncols] f32. The output is the dequantised row BEFORE
// any Hadamard rotation; the MTP draft path applies the existing device rotate
// (laiath_esimd_hadamard_rotate_oop with embed_inverse_signs()) afterwards.
//
// Numerics: bit-identical to the host oracle laiath-engine-base/src/model/ptq1_0.rs
// (dequant_block: value = (xi - 1) * d, d = f16 -> f32) as used by utils.rs embed_lookup_rot
// before rotate_cpu. To be independent of the device fp model (icpx defaults to a fast fp model,
// which may drop signed zeros or re-associate), every output is built in the integer domain from
// the bits D of d: xi == 2 -> D, xi == 0 -> D ^ sign, xi == 1 -> D & sign (IEEE (+-0) * d keeps the
// sign of d). f16 -> f32 is an exact integer conversion incl. subnormals. Exact for every finite d;
// an inf/NaN scale (never present in a valid table) is the only case that differs from the host.
//
// Block layout (see esimd_dequant_matvec_ptq1_0_lgrf.cpp, whose load pattern this reuses):
//   qs[0..15] -> y[n*16 + m] (n 0..4), qs[16..23] -> y[80 + n*8 + m], qh[0..1] -> y[120 + n*2 + h]
//   (n 0..3), d f16 at bytes 26..27; trit n of byte b: xi = (((b * 3^n) & 0xFF) * 3) >> 8.
//
// Work distribution: one ESIMD work-item = G consecutive blocks of one output row (G = 4 when
// ncols/128 is a multiple of 4, else 1). Loads are 4-B aligned LSC block loads of 7*G dwords
// (16+8+4 or 4+2+1), no gather; each block's 128 outputs are two 64-dword block stores.
// No SLM, no barrier, no cross-work-item dependency: every output element is written by exactly
// one work-item (row r, block c*G + b). Async on the in-order queue (no wait), like the
// existing laiath_dequant_gather_row_* entries.
//
// existing-entry-considered: the K3 device gather (moe_group_gemm_helpers.cpp
// laiath_dequant_gather_row_{q4_0,q8_0,q4_k}) is one entry per dtype taking a single device token
// and has no dtype arm to extend; its plain-SYCL scalar per-thread decode is also the slow
// pattern. laiath_dequant_iq_rows_f32 (dequant_matvec_iq.cpp) has a dtype arm, but it is built
// around IQ codebook tables in SLM and a sub-group decode keyed by IQ block shapes. C-K143G fixes
// a dedicated signature (ids array, n_ids), so this is a new entry.
//
// Caller contract: packed 4-B aligned, ids 4-B aligned device-accessible USM, out 16-B aligned
// device USM; ncols % 128 == 0; every ids[r] < vocab (the signature carries no vocab, so an
// out-of-range id is NOT guarded here; the engine's ids come from the draft argmax over vocab).
// Returns 0 ok (n_ids == 0 is a no-op), -1 bad shape, -2 null or misaligned pointer,
// -3 sycl exception, -4 std exception, -5 unknown exception.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <exception>
#include "ffi.h"

using namespace sycl::ext::intel::esimd;

extern sycl::queue& get_queue();

#define EG143_A4  sycl::ext::oneapi::experimental::properties{alignment<4>}
#define EG143_A16 sycl::ext::oneapi::experimental::properties{alignment<16>}

namespace eg143 {

constexpr int QK = 128;
constexpr int BLOCK_BYTES = 28;
constexpr int WG = 16;
constexpr uint32_t SIGN = 0x80000000u;

// G consecutive 28-B blocks (7*G dwords), 4-B aligned only. Same pattern as
// esimd_dequant_matvec_ptq1_0_lgrf.cpp ptq1_t::load_row_blocks.
template<int G>
static inline simd<uint32_t, G * 7> load_blocks(const uint32_t* wp)
{
    simd<uint32_t, G * 7> wd;
    if constexpr (G == 4) {
        wd.template select<16, 1>(0)  = block_load<uint32_t, 16>(wp,      EG143_A4);
        wd.template select<8, 1>(16)  = block_load<uint32_t, 8>(wp + 16,  EG143_A4);
        wd.template select<4, 1>(24)  = block_load<uint32_t, 4>(wp + 24,  EG143_A4);
    } else {
        static_assert(G == 1, "G must be 1 or 4");
        wd.template select<4, 1>(0)   = block_load<uint32_t, 4>(wp,       EG143_A4);
        wd.template select<2, 1>(4)   = block_load<uint32_t, 2>(wp + 4,   EG143_A4);
        wd.template select<1, 1>(6)   = block_load<uint32_t, 1>(wp + 6,   EG143_A4);
    }
    return wd;
}

// Exact f16 -> f32 bit conversion (normals, subnormals, zeros, inf/NaN), fp-model independent
// except the subnormal product float(m) * 2^-24, which is exact (power-of-two scale, normal result).
template<int N>
static inline simd<uint32_t, N> f16_bits_to_f32_bits(simd<uint32_t, N> h)
{
    simd<uint32_t, N> s = (h & 0x8000u) << 16;
    simd<uint32_t, N> e = (h >> 10) & 0x1Fu;
    simd<uint32_t, N> m = h & 0x3FFu;
    simd<uint32_t, N> normal = s | ((e + 112u) << 23) | (m << 13);
    simd<uint32_t, N> infnan = s | 0x7F800000u | (m << 13);
    simd<float, N> sub_f = simd<float, N>(m) * 5.9604644775390625e-8f;  // 2^-24
    simd<uint32_t, N> sub = s | sub_f.template bit_cast_view<uint32_t>().read();
    simd<uint32_t, N> r = normal;
    r.merge(infnan, e == 31u);
    r.merge(sub, e == 0u);   // m == 0 -> float(0) * 2^-24 = +0 -> signed zero via s
    return r;
}

// Output bits for trit n of the bytes in `b`, given scale bits D.
template<int W>
static inline simd<uint32_t, W> trit_bits(simd<uint32_t, W> b, uint32_t pow3, uint32_t D)
{
    simd<uint32_t, W> q  = (b * pow3) & 0xFFu;
    simd<uint32_t, W> xi = (q * 3u) >> 8;          // 0, 1 or 2
    simd<uint32_t, W> v(D & SIGN);                 // xi == 1: (+0) * d
    v.merge(simd<uint32_t, W>(D), xi == 2u);       // xi == 2: (+1) * d
    v.merge(simd<uint32_t, W>(D ^ SIGN), xi == 0u);// xi == 0: (-1) * d
    return v;
}

static constexpr uint32_t P3[5] = {1u, 3u, 9u, 27u, 81u};

// out holds f32 bits; cpr = chunks (of G blocks) per row; row_bytes = packed bytes per table row.
template<int G>
static inline void body(size_t gid, const uint8_t* packed, const uint32_t* ids, uint32_t* out,
                        int n_ids, int cpr, size_t row_bytes, int ncols)
{
        const size_t r = gid / (size_t)cpr;
        const int    c = (int)(gid % (size_t)cpr);
        if (r >= (size_t)n_ids) return;                       // launch-tail guard

        const uint32_t id = block_load<uint32_t, 1>(ids + r, EG143_A4)[0];
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(
            packed + (size_t)id * row_bytes + (size_t)c * (G * BLOCK_BYTES));
        simd<uint32_t, G * 7> wd = load_blocks<G>(wp);
        auto wb = wd.template bit_cast_view<uint8_t, G, BLOCK_BYTES>();
        auto wh = wd.template bit_cast_view<uint16_t>();
        simd<uint32_t, G> dh = wh.template select<G, BLOCK_BYTES / 2>(13);
        simd<uint32_t, G> dbits = f16_bits_to_f32_bits<G>(dh);

        uint32_t* orow = out + r * (size_t)ncols + (size_t)c * (G * QK);
        #pragma unroll
        for (int b = 0; b < G; b++) {
            const uint32_t D = dbits[b];
            simd<uint32_t, 16> A = wb.template select<1, 1, 16, 1>(b, 0).read();
            simd<uint32_t, 8>  B = wb.template select<1, 1, 8, 1>(b, 16).read();
            simd<uint32_t, 2>  H = wb.template select<1, 1, 2, 1>(b, 24).read();
            simd<uint32_t, QK> o;
            #pragma unroll
            for (int n = 0; n < 5; n++) {
                o.template select<16, 1>(n * 16)    = trit_bits<16>(A, P3[n], D);
                o.template select<8, 1>(80 + n * 8) = trit_bits<8>(B, P3[n], D);
            }
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                o.template select<2, 1>(120 + n * 2) = trit_bits<2>(H, P3[n], D);
            }
            block_store<uint32_t, 64>(orow + b * QK,      o.template select<64, 1>(0),  EG143_A16);
            block_store<uint32_t, 64>(orow + b * QK + 64, o.template select<64, 1>(64), EG143_A16);
        }
}

template<int G>
static void launch(sycl::queue& q, const uint8_t* packed, const uint32_t* ids, uint32_t* out,
                   int n_ids, int ncols)
{
    const int bpr = ncols / QK;
    const int cpr = bpr / G;
    const size_t total = (size_t)n_ids * (size_t)cpr;
    const size_t global = (total + WG - 1) / WG * WG;
    const size_t row_bytes = (size_t)bpr * BLOCK_BYTES;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(global, WG),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                body<G>(it.get_global_id(0), packed, ids, out, n_ids, cpr, row_bytes, ncols);
            });
    });
}

} // namespace eg143

extern "C" LAIATH_API
int laiath_esimd_embed_gather_ptq1_0(const uint8_t* packed, const uint32_t* ids, int n_ids,
                                     int ncols, float* out)
{
    if (n_ids < 0 || ncols <= 0 || ncols % eg143::QK != 0) return -1;
    if (n_ids == 0) return 0;
    if (!packed || !ids || !out) return -2;
    if ((reinterpret_cast<uintptr_t>(packed) & 3u) || (reinterpret_cast<uintptr_t>(ids) & 3u) ||
        (reinterpret_cast<uintptr_t>(out) & 15u)) return -2;
    try {
        auto& q = get_queue();
        uint32_t* o = reinterpret_cast<uint32_t*>(out);
        if ((ncols / eg143::QK) % 4 == 0) eg143::launch<4>(q, packed, ids, o, n_ids, ncols);
        else                              eg143::launch<1>(q, packed, ids, o, n_ids, ncols);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] embed_gather_ptq1_0 sycl error: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] embed_gather_ptq1_0 error: %s\n", e.what());
        return -4;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] embed_gather_ptq1_0 unknown foreign exception\n");
        return -5;
    }
}
