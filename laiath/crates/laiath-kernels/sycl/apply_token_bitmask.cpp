// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Grammar token-bitmask kernel for LAIATH (slice-3 of llguidance integration).
//
// Applies a per-position bitmask to a logits tensor in-place. Bits are stored
// as llguidance's SimpleVob convention: bit set = token allowed. Disallowed
// tokens have their logit replaced with -INFINITY so the sampler's softmax
// emits 0.
//
// The ESIMD variant processes EPT=64 logits per work-item: block_load 64
// floats + block_load 2 u32 bitmask words (64 bits), expand bits into a
// simd_mask<64>, and merge -INFINITY into disallowed lanes.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cmath>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::simd_mask;
using esimd::block_load;
using esimd::block_store;

extern sycl::queue& get_queue();

static constexpr int EPT = 64;

// ============================================================================
// Scalar SYCL variant: one work-item per logit. Used as the correctness
// baseline; also handles arbitrary (non-EPT-aligned) vocab sizes.
// ============================================================================
extern "C" LAIATH_API
int laiath_apply_token_bitmask(
    float* logits, const unsigned int* mask_bits,
    int vocab_size, int n_positions)
{
    if (vocab_size <= 0 || n_positions <= 0) return 0;
    try {
        auto& queue = get_queue();
        const int n_words = (vocab_size + 31) / 32;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<2>(n_positions, vocab_size),
                [=](sycl::id<2> idx) {
                    int p = (int)idx[0];
                    int i = (int)idx[1];
                    const unsigned int* row_mask = mask_bits + p * n_words;
                    unsigned int word = row_mask[i >> 5];
                    if (((word >> (i & 31)) & 1u) == 0u) {
                        logits[p * vocab_size + i] = -INFINITY;
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] apply_token_bitmask error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] apply_token_bitmask error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] apply_token_bitmask unknown foreign exception\n");
        return -3;
    }
}

// ============================================================================
// ESIMD variant: block_load EPT floats + 2 u32 bitmask words; expand bits to
// a 64-wide mask; merge -INFINITY into disallowed lanes; block_store result.
//
// Tail (vocab_size % EPT != 0) falls back to scalar within the same work-item,
// matching the pattern in esimd_elementwise.cpp.
// ============================================================================
extern "C" LAIATH_API
int laiath_esimd_apply_token_bitmask(
    float* logits, const unsigned int* mask_bits,
    int vocab_size, int n_positions)
{
    if (vocab_size <= 0 || n_positions <= 0) return 0;
    try {
        auto& queue = get_queue();
        const int nthreads_per_row = (vocab_size + EPT - 1) / EPT;
        const int n_words = (vocab_size + 31) / 32;

        queue.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::range<2>(n_positions, nthreads_per_row),
                [=](sycl::id<2> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int p = (int)idx[0];
                    int tid = (int)idx[1];
                    int base = tid * EPT;

                    float* row_logits = logits + p * vocab_size;
                    const unsigned int* row_mask = mask_bits + p * n_words;

                    if (base + EPT <= vocab_size) {
                        // Aligned fast path.
                        simd<float, EPT> v = block_load<float, EPT>(row_logits + base);

                        // Load 2 u32 words = 64 bits of mask starting at bit `base`.
                        int word_idx = base >> 5;       // base is always a multiple of 64 (EPT=64)
                        simd<unsigned int, 2> mw =
                            block_load<unsigned int, 2>(row_mask + word_idx);

                        // Expand the 64-bit chunk into 64 element-wise 0/1 flags.
                        // Lane j (0..31) reads from mw[0], lane j (32..63) from mw[1].
                        simd<unsigned int, EPT> bits;
                        #pragma unroll
                        for (int j = 0; j < 32; j++) {
                            bits[j]      = (mw[0] >> j) & 1u;
                            bits[j + 32] = (mw[1] >> j) & 1u;
                        }

                        // disallowed = (bits == 0)
                        simd_mask<EPT> disallowed = (bits == 0u);

                        // Replace disallowed lanes with -INFINITY, keep the rest.
                        simd<float, EPT> neg_inf(-INFINITY);
                        v.merge(neg_inf, disallowed);
                        block_store<float, EPT>(row_logits + base, v);
                    } else {
                        // Scalar tail.
                        for (int i = base; i < vocab_size; i++) {
                            unsigned int word = row_mask[i >> 5];
                            if (((word >> (i & 31)) & 1u) == 0u) {
                                row_logits[i] = -INFINITY;
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_apply_token_bitmask error: %s\n", e.what());
        laiath_kernel_fallback_event(0u, 0u);  // K-084 (deleted, no replacement -- see issue #1177) §7: esimd_unsupported, ncols unknown in catch
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_apply_token_bitmask error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_apply_token_bitmask unknown foreign exception\n");
        return -3;
    }
}
