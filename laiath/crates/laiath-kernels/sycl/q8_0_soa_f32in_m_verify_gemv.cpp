// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// q8_0_soa_f32in_m_verify_gemv.cpp -- exports laiath_q8_0_soa_f32in_m_verify_gemv.
//
// m-row Q8_0 SOA GEMV, f32 input, f32 output, for the Gemma 4 dense Q8_0
// matvecs (attention Q/K/V/O, dense gate/up/down, tied LM head): the batched
// speculative verify / AR decode inside a G4BatchScope at every m >= 1 and the
// unbatched Gemma 4 decode and solo verify (G4DenseScope, crates/laiath-engine-base
// src/model/utils.rs), so a verify row and the AR decode row run the same
// arithmetic. Replaces laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m
// (esimd_dequant_matvec.cpp) on those routes; LAIATH_G4_Q8_VERIFY_GEMV=0 restores it.
//
// Provenance: kernel_optimizer run g4p_r1_q8m_verify_ptl_v1 (verify node 2,
// config TM=12 ROWS=2 KC=128 K_SPLIT auto, std GRF), 7.2x over the baseline at
// nrows=4096 ncols=2816 m=12 on Xe3 PTL (0.136 ms, about 96% of the measured
// DRAM roofline); max rel err 6.2e-5 against the baseline; bitwise row
// invariance checked across m = 1 / 3 / 12 / 64 / 192.
//
// Numerics: a different, fixed reduction order than the baseline (16-lane FMA
// accumulators per (weight row, m row), tree reduce, K_SPLIT partials summed in
// ascending order through SLM; no atomics). The K partition depends on ncols
// only, never on m, so row r's result is independent of m and of the other rows.
//
// q8_0_soa_f32in_m_verify_gemv: m-row Q8_0 SOA GEMV, f32 input, f32 output.
// scales fp16 [nrows, ncols/32], values int8 [nrows, ncols], input f32 [m, ncols],
// output f32 [m, nrows] (output[mi*nrows + n]).
//
// One launch: nd_range<3>{row groups, m tiles, K_SPLIT}, one work-group = one
// (ROWS weight rows, TM m rows) tile split over K_SPLIT threads by K. Each weight
// chunk is loaded and dequantized once and fanned over the TM rows. Rows mi >= m of
// the last tile load row m-1 and are not stored, so every row runs the same
// instructions for any m (bitwise row invariance); K_SPLIT partials are summed in
// ascending order through SLM (no atomics).
//
// All codes and scales of a chunk (both ROWS rows) are loaded before the chunk is
// dequantized. K is split over the K_SPLIT threads in whole chunks (the last
// thread also takes the 32-element blocks after the last full chunk). K_SPLIT is
// chosen so that the chunk count divides evenly on the served shapes. The K
// partition and the summation order depend on ncols and K_SPLIT only, never on m.
// KO_PIPE (double-buffered chunk loads), KO_BAL (block-balanced partition) and
// KO_PD (code prefetch) are alternatives kept for the tuning sweep.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include "ffi.h"

extern sycl::queue& get_queue();

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;

// ---- tunables --------------------------------------------------------------
#ifndef KO_TM
#define KO_TM 12      // m rows per register tile
#endif
#ifndef KO_ROWS
#define KO_ROWS 2     // weight rows per thread (divides 32)
#endif
#ifndef KO_KSPLIT
#define KO_KSPLIT 0   // threads per row group; 0 = chosen from ncols
#endif
#ifndef KO_KC
#define KO_KC 128     // int8 codes per row per chunk: 64, 128, 256
#endif
#ifndef KO_PIPE
#define KO_PIPE 0     // 1 = double-buffered weight stream (measured slower, off)
#endif
#ifndef KO_BAL
#define KO_BAL 0      // 1 = 32-block balanced K partition (measured slower), 0 = full chunks
#endif
#ifndef KO_PD
#define KO_PD 0       // weight-code prefetch distance in chunks beyond the next one; 0 = off
#endif

namespace q8f32m_verify {

static constexpr int QK = 32;
static constexpr int W = 16;  // accumulator lanes

static inline int auto_ksplit(int ncols) {
#if KO_KSPLIT > 0
    (void)ncols;
    return KO_KSPLIT;
#else
    return ncols >= 2560 ? 11 : 6;
#endif
}

// Register buffer of one chunk (B blocks of 32 codes) of ROWS weight rows.
template <int B, int ROWS>
struct Chunk {
    simd<int8_t, ROWS * B * QK> q;
    simd<sycl::half, ROWS * B> sh;
};

template <int B, int ROWS>
ESIMD_INLINE void load_chunk(
    const int8_t* values, const sycl::half* scales, size_t row0, size_t blk,
    int blocks_per_row, Chunk<B, ROWS>& c)
{
    constexpr int N = B * QK;
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const size_t rb = (row0 + r) * (size_t)blocks_per_row + blk;
        c.q.template select<N, 1>(r * N) = block_load<int8_t, N>(
            values + rb * QK, properties{alignment<16>});
        // gather: a row's scale offset is only 2-byte aligned for odd block counts.
        simd<uint32_t, B> so(0u, (uint32_t)sizeof(sycl::half));
        c.sh.template select<B, 1>(r * B) = gather<sycl::half, B>(scales + rb, so);
    }
}

// Dequantize a loaded chunk and fan it over the TM input rows.
template <int B, int ROWS, int TM>
ESIMD_INLINE void compute_chunk(
    Chunk<B, ROWS>& c, const float* input, size_t blk, size_t ncols,
    int m0, int m, simd<float, ROWS * TM * W>& acc)
{
    constexpr int N = B * QK;
    simd<float, ROWS * N> w;
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        simd<float, B> sf = c.sh.template select<B, 1>(r * B);
        #pragma unroll
        for (int b = 0; b < B; b++) {
            simd<int8_t, QK> qs = c.q.template select<QK, 1>(r * N + b * QK);
            simd<float, QK> qf = convert<float>(qs);
            w.template select<QK, 1>(r * N + b * QK) = qf * (float)sf[b];
        }
    }
    const size_t col = blk * QK;
    #pragma unroll
    for (int t = 0; t < TM; t++) {
        const int mi = m0 + t < m ? m0 + t : m - 1;
        simd<float, N> x = block_load<float, N>(
            input + (size_t)mi * ncols + col, properties{alignment<16>});
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            simd<float, W> a = acc.template select<W, 1>((r * TM + t) * W);
            #pragma unroll
            for (int v = 0; v < N / W; v++) {
                simd<float, W> wv = w.template select<W, 1>(r * N + v * W);
                simd<float, W> xv = x.template select<W, 1>(v * W);
                a = xesimd::fma(wv, xv, a);
            }
            acc.template select<W, 1>((r * TM + t) * W) = a;
        }
    }
}

#if KO_PD > 0
// L1/L3 prefetch of the codes of one full chunk of ROWS rows.
template <int B, int ROWS>
ESIMD_INLINE void prefetch_codes(
    const int8_t* values, size_t row0, size_t blk, int blocks_per_row)
{
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const size_t rb = (row0 + r) * (size_t)blocks_per_row + blk;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(values + rb * QK);
        #pragma unroll
        for (int i = 0; i < B / 4 + (B < 4); i++) {
            constexpr int V = B >= 4 ? 32 : B * 8;
            prefetch<uint32_t, V>(p + i * V, properties{
                cache_hint_L1<cache_hint::cached>,
                cache_hint_L2<cache_hint::cached>});
        }
    }
}
#endif

// Tail ladder: the blocks left after the full chunks, as chunks of B, B/2, ... 1
// blocks, chosen by the bits of rem (< 2*B). Loaded before the last full chunk is
// computed, computed in the same fixed order.
template <int B, int ROWS, int TM>
struct Tail {
    Chunk<B, ROWS> c;
    Tail<B / 2, ROWS, TM> next;
    ESIMD_INLINE void load(const int8_t* values, const sycl::half* scales,
                           size_t row0, size_t blk, int bpr, int rem) {
        if (rem & B) {
            load_chunk<B, ROWS>(values, scales, row0, blk, bpr, c);
            blk += B;
        }
        next.load(values, scales, row0, blk, bpr, rem);
    }
    ESIMD_INLINE void compute(const float* input, size_t blk, size_t ncols,
                              int m0, int m, int rem,
                              simd<float, ROWS * TM * W>& acc) {
        if (rem & B) {
            compute_chunk<B, ROWS, TM>(c, input, blk, ncols, m0, m, acc);
            blk += B;
        }
        next.compute(input, blk, ncols, m0, m, rem, acc);
    }
};
template <int ROWS, int TM>
struct Tail<0, ROWS, TM> {
    ESIMD_INLINE void load(const int8_t*, const sycl::half*, size_t, size_t, int, int) {}
    ESIMD_INLINE void compute(const float*, size_t, size_t, int, int, int,
                              simd<float, ROWS * TM * W>&) {}
};

template <int ROWS, int TM, int KC>
static sycl::event launch(
    sycl::queue& queue, const sycl::half* scales, const int8_t* values,
    const float* input, float* output, int nrows, int ncols, int m, int ks)
{
    const int blocks_per_row = ncols / QK;
    const size_t ngroups = (size_t)nrows / ROWS;
    const size_t ntiles = ((size_t)m + TM - 1) / TM;
    constexpr int NACC = ROWS * TM;

    return queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(ngroups, ntiles, ks),
                              sycl::range<3>(1, 1, ks)),
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                constexpr int SLM_BYTES = 16 * NACC * (int)sizeof(float);
                slm_init<SLM_BYTES>();
                const size_t row0 = it.get_group(0) * ROWS;
                const int m0 = (int)it.get_group(1) * TM;
                const int kt = (int)it.get_local_id(2);

                // K partition: a function of ncols and ks only.
                constexpr int CB = KC / QK;  // blocks per full chunk
#if KO_BAL
                const int b0 = kt * blocks_per_row / ks;
                const int b1 = (kt + 1) * blocks_per_row / ks;
#else
                const int nchunk = blocks_per_row / CB;
                const int b0 = kt * nchunk / ks * CB;
                const int b1 = kt == ks - 1 ? blocks_per_row : (kt + 1) * nchunk / ks * CB;
#endif
                const int nfull = (b1 - b0) / CB;
                const int rem = (b1 - b0) - nfull * CB;
                const size_t tail_blk = (size_t)b0 + (size_t)nfull * CB;

                simd<float, NACC * W> acc = 0.0f;
                Tail<CB / 2, ROWS, TM> tail;
#if !KO_PIPE
                for (int c = 0; c < nfull; c++) {
                    Chunk<CB, ROWS> cur;
                    const size_t blk = (size_t)b0 + (size_t)c * CB;
                    load_chunk<CB, ROWS>(values, scales, row0, blk, blocks_per_row, cur);
#if KO_PD > 0
                    if (c + KO_PD < nfull) {
                        prefetch_codes<CB, ROWS>(values, row0, blk + (size_t)KO_PD * CB,
                                                 blocks_per_row);
                    }
#endif
                    compute_chunk<CB, ROWS, TM>(cur, input, blk, (size_t)ncols, m0, m, acc);
                }
                tail.load(values, scales, row0, tail_blk, blocks_per_row, rem);
#else
                if (nfull > 0) {
                    Chunk<CB, ROWS> cur;
                    size_t blk = (size_t)b0;
                    load_chunk<CB, ROWS>(values, scales, row0, blk, blocks_per_row, cur);
                    for (int c = 1; c < nfull; c++) {
                        Chunk<CB, ROWS> nxt;
                        load_chunk<CB, ROWS>(values, scales, row0, blk + CB,
                                             blocks_per_row, nxt);
#if KO_PD > 0
                        if (c + KO_PD < nfull) {
                            prefetch_codes<CB, ROWS>(values, row0,
                                                     blk + (size_t)(1 + KO_PD) * CB,
                                                     blocks_per_row);
                        }
#endif
                        compute_chunk<CB, ROWS, TM>(cur, input, blk, (size_t)ncols,
                                                    m0, m, acc);
                        cur = nxt;
                        blk += CB;
                    }
                    tail.load(values, scales, row0, tail_blk, blocks_per_row, rem);
                    compute_chunk<CB, ROWS, TM>(cur, input, blk, (size_t)ncols,
                                                m0, m, acc);
                } else {
                    tail.load(values, scales, row0, tail_blk, blocks_per_row, rem);
                }
#endif
                tail.compute(input, tail_blk, (size_t)ncols, m0, m, rem, acc);

                simd<float, NACC> part;
                #pragma unroll
                for (int a = 0; a < NACC; a++) {
                    simd<float, W> v = acc.template select<W, 1>(a * W);
                    simd<float, 8> s8 = v.template select<8, 1>(0) + v.template select<8, 1>(8);
                    simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                    simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                    part[a] = (float)s2[0] + (float)s2[1];
                }
                #pragma unroll
                for (int a = 0; a < NACC; a += 16) {
                    constexpr int n = NACC >= 16 ? 16 : NACC;
                    if constexpr (NACC % 16 == 0) {
                        simd<float, n> p = part.template select<n, 1>(a);
                        slm_block_store<float, n>(
                            (uint32_t)(kt * NACC + a) * 4u, p);
                    } else {
                        simd<uint32_t, NACC> off((uint32_t)(kt * NACC) * 4u, 4u);
                        if (a == 0) slm_scatter<float, NACC>(off, part);
                    }
                }
                barrier();
                if (kt != 0) return;

                simd<uint32_t, NACC> off0(0u, 4u);
                simd<float, NACC> sum = slm_gather<float, NACC>(off0);
                for (int k = 1; k < ks; k++) {
                    simd<float, NACC> p = slm_gather<float, NACC>(
                        off0 + (uint32_t)(k * NACC * 4));
                    sum += p;
                }
                #pragma unroll
                for (int t = 0; t < TM; t++) {
                    const int mi = m0 + t;
                    if (mi < m) {
                        simd<float, ROWS> o;
                        #pragma unroll
                        for (int r = 0; r < ROWS; r++) o[r] = sum[r * TM + t];
                        block_store<float, ROWS>(
                            output + (size_t)mi * (size_t)nrows + row0, o,
                            properties{alignment<4>});
                    }
                }
            });
    });
}

} // namespace q8f32m_verify

// Returns 0, -4 for a refused shape, or a negative SYCL / C++ error code.
extern "C" LAIATH_API
int laiath_q8_0_soa_f32in_m_verify_gemv(
    const void* scales,   // fp16 [nrows, ncols / 32]
    const void* values,   // int8 [nrows, ncols]
    const float* input,   // f32  [m, ncols]
    float* output,        // f32  [m, nrows]
    int nrows, int ncols, int m)
{
    using namespace q8f32m_verify;
    if (m < 1 || nrows < KO_ROWS || nrows % KO_ROWS != 0 || ncols < QK || ncols % QK != 0)
        return -4;
    const int ks = auto_ksplit(ncols);
    if (ks < 1 || ks > 16) return -4;
    try {
        auto& queue = get_queue();
        launch<KO_ROWS, KO_TM, KO_KC>(
            queue, static_cast<const sycl::half*>(scales),
            static_cast<const int8_t*>(values), input, output, nrows, ncols, m, ks);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_f32in_m_verify_gemv error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_f32in_m_verify_gemv error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q8_0_soa_f32in_m_verify_gemv unknown foreign exception\n");
        return -3;
    }
}
