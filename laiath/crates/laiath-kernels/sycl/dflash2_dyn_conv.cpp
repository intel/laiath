// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// DFlash2 GroupedDynamicCausalConv -- dedicated translation unit.
//
// Moved verbatim out of element_wise.cpp, where #1274 originally appended it.
//
// Device code is split per source file, so one .cpp is one ocloc compilation
// module and every kernel in it shares module-level decisions (SIMD width,
// inlining/outlining budget, register allocation -- which in turn flips FMA
// contraction and scheduling). element_wise.cpp holds the Q4_K/Q5_K/Q6_K
// dequant-matvec decode kernels, so merely *compiling* these two DFlash2-only
// kernels beside them -- nothing called them -- changed the emitted ISA of
// those untouched kernels. Under greedy decode that shifted an argmax, and the
// divergence compounded over 59 turns until the prompt exceeded max_ctx:
// WL-OFFLOAD-NODEBB went PASS -> HTTP 400 in an earlier CI run.
//
// Keep DFlash2 kernels out of the decode-path TU.

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

extern sycl::queue& get_queue();

// ---------------------------------------------------------------------------
// DFlash2 GroupedDynamicCausalConv (ADR-009 A16, ADR-010 §2.2)
//
//   out[t,c] = sum_{o=0..K-1, o<=t} (base[phase,o,c] + dyn[t,phase,o,c/G]) * h[t-o,c]
//
// with `h[t<0] = 0` (causal zero-pad). Device replacement for the host
// `grouped_dynamic_convolve` in `model/drafts/dflash.rs:394`, whose 20
// calls/round cost 50 blocking queue drains and 6.14 MB of round-trip.
//
// Layouts (the kernel takes the FULL 2-phase buffers and slices with `phase`):
//   h    [q_len, hidden]                  bf16 (prepare) or f32 (finish)
//   dyn  [q_len, 2, kernel_size, groups]  f32, phase-major within each row
//   base [2, kernel_size, hidden]         f32  <- f32, NOT bf16 (ADR-010 §2.2)
//   out  [q_len, hidden]                  same dtype as h, MUST NOT alias h
//        (work-items read `h[t-1,c]`, so in-place is a cross-item race)
//
// `out` aliasing `h` is a race, not a correctness-by-luck case. Two thin
// extern "C" wrappers over one templated launcher: the dtype is statically
// known at every call site (prepare is always bf16, finish always f32).
//
// Bit-exactness vs the host oracle is the whole point of the kernel (ADR-010
// §2.2), and it has three load-bearing pieces:
//   1. `contract(off)` — the host accumulates `acc += (base+dyn) * h` with the
//      product rounded to f32 first. An FMA would keep the product at full
//      width and diverge by up to 1 ulp on the o>=1 term.
//   2. bf16 input widens by bare bit-shift (`(bits as u32) << 16`), matching
//      `dflash.rs:468-470`. BF16 is the top 16 bits of an f32, so lossless.
//   3. f32 output narrows with `laiath_f32_to_bf16`'s round-to-nearest-even
//      bias, which is what performs this writeback today (`dflash.rs:482`).
// ---------------------------------------------------------------------------

template <bool BF16_IO>
static int dflash2_grouped_dyn_conv_launch(
    const void* h_in, const float* dyn, const float* base, void* out,
    int q_len, int hidden, int group_size, int kernel_size, int phase)
{
    if (q_len <= 0 || hidden <= 0 || group_size <= 0 || kernel_size <= 0) return -2;
    if (hidden % group_size != 0) return -2;
    if (phase != 0 && phase != 1) return -2;

    const int groups = hidden / group_size;
    const int dyn_row_stride = 2 * kernel_size * groups;
    const int dyn_phase_off = phase * kernel_size * groups;
    const int base_phase_off = phase * kernel_size * hidden;
    const int total = q_len * hidden;

    const unsigned short* h_bf16 = static_cast<const unsigned short*>(h_in);
    const float* h_f32 = static_cast<const float*>(h_in);
    unsigned short* out_bf16 = static_cast<unsigned short*>(out);
    float* out_f32 = static_cast<float*>(out);

    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
#pragma clang fp contract(off)
                    const int i = static_cast<int>(item.get_global_id(0));
                    if (i >= total) return;
                    const int t = i / hidden;
                    const int c = i - t * hidden;
                    const int g = c / group_size;

                    float acc = 0.0f;
                    for (int o = 0; o < kernel_size; ++o) {
                        if (o > t) break;  // causal zero-pad: h[t-o < 0] = 0
                        const int src = (t - o) * hidden + c;
                        float hv;
                        if constexpr (BF16_IO) {
                            hv = sycl::bit_cast<float>(
                                static_cast<unsigned int>(h_bf16[src]) << 16);
                        } else {
                            hv = h_f32[src];
                        }
                        const float w = base[base_phase_off + o * hidden + c]
                                      + dyn[t * dyn_row_stride + dyn_phase_off
                                            + o * groups + g];
                        const float prod = w * hv;
                        acc = acc + prod;
                    }

                    if constexpr (BF16_IO) {
                        const unsigned int bits = sycl::bit_cast<unsigned int>(acc);
                        const unsigned int bias = 0x7FFF + ((bits >> 16) & 1);
                        out_bf16[i] = static_cast<unsigned short>((bits + bias) >> 16);
                    } else {
                        out_f32[i] = acc;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dflash2_grouped_dyn_conv error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dflash2_grouped_dyn_conv std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dflash2_grouped_dyn_conv unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_dflash2_grouped_dyn_conv_bf16(
    const void* h_bf16, const float* dyn, const float* base, void* out_bf16,
    int q_len, int hidden, int group_size, int kernel_size, int phase)
{
    return dflash2_grouped_dyn_conv_launch</* BF16_IO */ true>(
        h_bf16, dyn, base, out_bf16, q_len, hidden, group_size, kernel_size, phase);
}

extern "C" LAIATH_API
int laiath_dflash2_grouped_dyn_conv_f32(
    const float* h, const float* dyn, const float* base, float* out,
    int q_len, int hidden, int group_size, int kernel_size, int phase)
{
    return dflash2_grouped_dyn_conv_launch</* BF16_IO */ false>(
        h, dyn, base, out, q_len, hidden, group_size, kernel_size, phase);
}

// ---------------------------------------------------------------------------
// Inkling2 stateful short causal conv (KD3), static or dynamic per-head taps.
//
// Shares the causal tap walk of the DFlash2 kernel above; adds the cross-call
// conv state, the residual and the output scale, and a STATIC mode selected by
// `dyn == nullptr`. Semantics follow the reference GGUF runtime graph
// (`convolve`: ssm_conv over [state | x], plus per-head dynamic taps, then
// `(x + conv) * 1/sqrtf(m*K + 1)`, m = 2 dynamic, 1 static):
//
//   xx(t)   = x[t, c]                 for t >= 0
//           = state[(K-1+t) * state_row_stride + c]  for -(K-1) <= t < 0
//   conv    = sum_{j=0..K-1} w[c*K + j] * xx(t - (K-1) + j)    (j = K-1: current token)
//   dynamic:  conv += sum_{lag=0..K-1} dyn[t*(H*K) + h*K + lag] * xx(t - lag),
//             h = c / (C/H)
//   out[t,c] = (x[t,c] + conv) * (1/sqrtf(m*K + 1))
//   state'  = last K-1 rows of [state | x]   (row 0 = oldest)
//
// Layouts (all f32, row-major):
//   x     [n_tokens, C]           MUST NOT alias out (items read x[t-1..t-3, c])
//   w     [C, K]                  GGUF `attn_{k,v}_conv`, `{attn,ffn}_post_conv`
//                                 (ne0 = K inner; static_weight already flipped
//                                 by the converter, so one layout for both modes)
//   dyn   [n_tokens, H, K]        conv_proj output (lag-inner); nullptr = static
//   state [K-1 rows] x state_row_stride; caller passes the slot base plus the
//         C-SLOT channel offset (K 0, V 1024, attn-post 2048, ffn-post 4352),
//         row stride = total conv channels of a slot (6656). Zeroed by the
//         host at sequence start.
//
// Work split: one work-item per (channel, block of TB tokens), channel fastest
// so x/out accesses coalesce. Each item keeps a K-wide register window.
// State update:
//   n_tokens <= TB (decode, MTP verify): one block, so the item of channel c is
//     the only reader and writer of state column c -> fused, one launch.
//   n_tokens >  TB (prefill): block 0 reads the state while the last block
//     would write it -> a second launch (in-order queue) rewrites the state
//     from the last K-1 rows of x (n_tokens > TB >= K-1, so x alone suffices).
// No atomics, no cross-item reduction: output is a pure function of inputs,
// and each (t, c) uses one fixed f32 op order (contract off) independent of
// the block split -> decode, prefill and chunked prefill give equal bits.
// ---------------------------------------------------------------------------

namespace {
constexpr int kInk2ConvK = 4;    // `.shortconv.l_cache`
constexpr int kInk2ConvTB = 8;   // tokens per work-item
static_assert(kInk2ConvTB >= kInk2ConvK - 1,
              "fused state update needs the single block to cover K-1 tokens");
}  // namespace

// Optional history output (HIST, S3 perf round 3, exact skip-replay of the speculative rollback):
//   hist  [K-1 + n_tokens rows] x state_row_stride, same addressing as `state`
//         (caller passes its own slot base plus the C-SLOT channel offset).
//         Row r receives xx(r - (K-1)): rows 0..K-2 = the state before the call,
//         rows K-1.. = x. Pure copies of values the item already holds, so the
//         state after keeping the first k rows of the call is hist rows k..k+K-2.
//   Only on the fused one-block path (n_tokens <= TB): the item of channel c is
//   then the only writer of hist column c. n_tokens > TB with hist returns -2.
//   hist MUST NOT alias state, x or out. HIST = false is the unchanged kernel.
template <bool DYN, bool HIST>
static int inkling2_short_conv_launch(
    const float* x, const float* w, const float* dyn, float* state,
    int state_row_stride, float* out, int n_tokens, int channels, int n_heads,
    float* hist)
{
    constexpr int K = kInk2ConvK;
    constexpr int TB = kInk2ConvTB;
    if (!x || !w || !state || !out) return -2;
    if (n_tokens <= 0 || channels <= 0 || state_row_stride < channels) return -2;
    if (static_cast<const void*>(x) == static_cast<const void*>(out)) return -2;
    if constexpr (HIST) {
        if (!hist || n_tokens > TB) return -2;
        if (hist == state || static_cast<const void*>(hist) == static_cast<const void*>(x)
            || hist == out) return -2;
    }
    int ch_per_head = channels;
    if constexpr (DYN) {
        if (!dyn || n_heads <= 0 || channels % n_heads != 0) return -2;
        ch_per_head = channels / n_heads;
    }
    const float out_scale = 1.0f / sqrtf(static_cast<float>((DYN ? 2 : 1) * K + 1));
    const int n_blocks = (n_tokens + TB - 1) / TB;
    const bool fused_state = (n_blocks == 1);
    const long long total_ll = static_cast<long long>(n_blocks) * channels;
    if (total_ll > 0x7fffffffLL) return -2;
    const int total = static_cast<int>(total_ll);

    try {
        auto& q = get_queue();
        constexpr int block = 256;
        const int grid = (total + block - 1) / block * block;
        q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>(grid, block),
                [=](sycl::nd_item<1> item) {
#pragma clang fp contract(off)
                    const int i = static_cast<int>(item.get_global_id(0));
                    if (i >= total) return;
                    const int b = i / channels;
                    const int c = i - b * channels;
                    const int t0 = b * TB;
                    const int t1 = (t0 + TB < n_tokens) ? t0 + TB : n_tokens;

                    float wv[K];
#pragma unroll
                    for (int j = 0; j < K; ++j) wv[j] = w[c * K + j];

                    // win[j] = xx(t - (K-1) + j); preload positions t0-3..t0-1.
                    float win[K];
#pragma unroll
                    for (int j = 0; j < K - 1; ++j) {
                        const int p = t0 - (K - 1) + j;
                        win[j] = (p >= 0)
                            ? x[static_cast<size_t>(p) * channels + c]
                            : state[static_cast<size_t>(K - 1 + p) * state_row_stride + c];
                    }
                    if constexpr (HIST) {
                        // One block (t0 == 0): win[0..K-2] = xx(-(K-1)..-1) = old state rows.
#pragma unroll
                        for (int j = 0; j < K - 1; ++j)
                            hist[static_cast<size_t>(j) * state_row_stride + c] = win[j];
                    }

                    const int h = DYN ? c / ch_per_head : 0;
                    for (int t = t0; t < t1; ++t) {
                        const float xc = x[static_cast<size_t>(t) * channels + c];
                        win[K - 1] = xc;
                        if constexpr (HIST)
                            hist[static_cast<size_t>(K - 1 + t) * state_row_stride + c] = xc;
                        float acc = 0.0f;
#pragma unroll
                        for (int j = 0; j < K; ++j) {
                            const float prod = wv[j] * win[j];
                            acc = acc + prod;
                        }
                        if constexpr (DYN) {
                            const float* d = dyn + (static_cast<size_t>(t) * n_heads + h) * K;
#pragma unroll
                            for (int lag = 0; lag < K; ++lag) {
                                const float prod = d[lag] * win[K - 1 - lag];
                                acc = acc + prod;
                            }
                        }
                        const float sum = xc + acc;
                        out[static_cast<size_t>(t) * channels + c] = sum * out_scale;
#pragma unroll
                        for (int j = 0; j < K - 1; ++j) win[j] = win[j + 1];
                    }

                    if (fused_state) {
                        // After the loop win[0..K-2] = xx(n-3..n-1) (state rows
                        // already folded in when n < K-1). Sole owner of column c.
#pragma unroll
                        for (int j = 0; j < K - 1; ++j)
                            state[static_cast<size_t>(j) * state_row_stride + c] = win[j];
                    }
                });
        });
        if (!fused_state) {
            const int sgrid = (channels + block - 1) / block * block;
            q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(sgrid, block),
                    [=](sycl::nd_item<1> item) {
                        const int c = static_cast<int>(item.get_global_id(0));
                        if (c >= channels) return;
#pragma unroll
                        for (int j = 0; j < K - 1; ++j) {
                            const int p = n_tokens - (K - 1) + j;  // >= TB-K+2 > 0
                            state[static_cast<size_t>(j) * state_row_stride + c] =
                                x[static_cast<size_t>(p) * channels + c];
                        }
                    });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_short_conv error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] inkling2_short_conv std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] inkling2_short_conv unknown foreign exception\n");
        return -3;
    }
}

// Static taps when `dyn == nullptr` (SWA K/V convs, attn/ffn post convs;
// n_heads ignored), dynamic per-head taps otherwise (global K/V convs,
// n_heads = 8). `kernel_size` must equal 4 (the only `.shortconv.l_cache`
// the kernel is compiled for); anything else returns -2 without launching.
extern "C" LAIATH_API
int laiath_inkling2_short_conv_f32(
    const float* x, const float* w, const float* dyn, float* state,
    int state_row_stride, float* out, int n_tokens, int channels,
    int n_heads, int kernel_size)
{
    if (kernel_size != kInk2ConvK) return -2;
    if (dyn == nullptr) {
        return inkling2_short_conv_launch</* DYN */ false, /* HIST */ false>(
            x, w, nullptr, state, state_row_stride, out, n_tokens, channels, 0, nullptr);
    }
    return inkling2_short_conv_launch</* DYN */ true, /* HIST */ false>(
        x, w, dyn, state, state_row_stride, out, n_tokens, channels, n_heads, nullptr);
}

// Same conv plus the history output `hist` (see inkling2_short_conv_launch).
// `hist == nullptr` is exactly `laiath_inkling2_short_conv_f32` (same kernel
// instantiation). Non-null `hist` needs n_tokens <= 8 (one block), else -2.
extern "C" LAIATH_API
int laiath_inkling2_short_conv_hist_f32(
    const float* x, const float* w, const float* dyn, float* state,
    int state_row_stride, float* out, int n_tokens, int channels,
    int n_heads, int kernel_size, float* hist)
{
    if (hist == nullptr) {
        return laiath_inkling2_short_conv_f32(
            x, w, dyn, state, state_row_stride, out, n_tokens, channels, n_heads, kernel_size);
    }
    if (kernel_size != kInk2ConvK) return -2;
    if (dyn == nullptr) {
        return inkling2_short_conv_launch</* DYN */ false, /* HIST */ true>(
            x, w, nullptr, state, state_row_stride, out, n_tokens, channels, 0, hist);
    }
    return inkling2_short_conv_launch</* DYN */ true, /* HIST */ true>(
        x, w, dyn, state, state_row_stride, out, n_tokens, channels, n_heads, hist);
}
