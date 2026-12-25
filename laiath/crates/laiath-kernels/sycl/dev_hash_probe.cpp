// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Device-side region hash — diagnostic only, never on an inference path.
//
// PURPOSE
// -------
// Lets a caller fingerprint a large device buffer region WITHOUT a D2H copy and
// WITHOUT any synchronization. Written for the DFlash2 R2R investigation, where
// the question is whether the full live window of the draft's K/V context cache
// (~26 MB per round) is bit-identical across runs. Copying that out per round
// would be ~840 MB per request; every prior attempt to observe it with a
// blocking D2H masked the very phenomenon being measured.
//
// WHY THIS IS SAFE TO USE AS A MEASURING INSTRUMENT
// -------------------------------------------------
// The accumulation is INTEGER, via `atomic_ref<uint64_t>::fetch_add`.
// Unsigned integer addition mod 2^64 is associative AND commutative, so the
// result is independent of work-item completion order — the hash is
// bit-reproducible regardless of GPU scheduling. That is the whole point: a
// float reduction here would inject exactly the class of nondeterminism we are
// trying to detect, and would make the instrument useless.
//
// The per-element term mixes BOTH the value and its position:
//     term(j, x) = (u64)(x + 1) * (2*(u64)j + 1) * GOLDEN64
// so it detects a changed value AND a permutation of values. `x + 1` keeps
// zero-valued elements contributing; the odd multipliers keep the product from
// collapsing to zero mod 2^64.
//
// Collision behaviour is that of a weighted checksum, not a cryptographic
// hash — fine for "are these two 26 MB regions identical", which is the only
// question asked of it.
//
// USAGE (all calls are async on the in-order queue — no waits anywhere)
//   laiath_dev_hash_zero(out, n_slots);                  // once per request
//   laiath_dev_hash_u16(src_a, elems_a, out, slot_a);    // per region
//   laiath_dev_hash_u16(src_b, elems_b, out, slot_b);
//   ... single D2H of `out` at end of request, outside the measured region.
//
// Accumulating two different regions into the SAME slot is well-defined (the
// sums add) but loses the ability to attribute a difference, so give each
// region its own slot.

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

extern sycl::queue& get_queue();

static constexpr uint64_t DEV_HASH_GOLDEN64 = 0x9E3779B97F4A7C15ull;

// Zero `n` accumulator slots. Enqueued on the in-order queue, so it is ordered
// before any subsequent laiath_dev_hash_u16 accumulation — no wait needed.
extern "C" LAIATH_API
int laiath_dev_hash_zero(uint64_t* out, int n) {
    if (!out || n <= 0) return -2;
    try {
        auto& q = get_queue();
        q.memset(out, 0, static_cast<size_t>(n) * sizeof(uint64_t));
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dev_hash_zero error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dev_hash_zero unknown foreign exception\n");
        return -3;
    }
}

// Accumulate a position-and-value mixed integer checksum of `src[0..elems)`
// into `out[slot]`. Async: enqueued on the in-order queue, so it is ordered
// after whatever kernel produced `src` and needs no synchronization.
//
// `src` is read as raw u16 elements; the caller decides what they mean (bf16,
// fp16, packed bytes — irrelevant to a bit-identity check).
extern "C" LAIATH_API
int laiath_dev_hash_u16(const uint16_t* src, long long elems, uint64_t* out, int slot) {
    if (!src || !out || elems <= 0 || slot < 0) return -2;
    try {
        auto& q = get_queue();
        const size_t n = static_cast<size_t>(elems);
        constexpr int BLOCK = 256;
        const size_t grid = ((n + BLOCK - 1) / BLOCK) * BLOCK;
        uint64_t* acc = out + slot;

        q.submit([&](sycl::handler& h) {
            // Work-group-local integer reduction first, then ONE global atomic
            // per group. Cuts global atomic traffic by 256x; still exactly
            // order-independent because every stage is integer addition.
            sycl::local_accessor<uint64_t, 1> part(BLOCK, h);
            h.parallel_for(sycl::nd_range<1>(grid, BLOCK), [=](sycl::nd_item<1> it) {
                const size_t gid = it.get_global_id(0);
                const int    lid = static_cast<int>(it.get_local_id(0));

                uint64_t term = 0;
                if (gid < n) {
                    const uint64_t x = static_cast<uint64_t>(src[gid]) + 1ull;
                    const uint64_t p = 2ull * static_cast<uint64_t>(gid) + 1ull;
                    term = x * p * DEV_HASH_GOLDEN64;
                }
                part[lid] = term;
                sycl::group_barrier(it.get_group());

                // Fixed-order binary tree; integer adds, so the order is
                // irrelevant to the result but the tree keeps it cheap.
                for (int s = BLOCK / 2; s > 0; s >>= 1) {
                    if (lid < s) part[lid] += part[lid + s];
                    sycl::group_barrier(it.get_group());
                }

                if (lid == 0) {
                    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        a(*acc);
                    a.fetch_add(part[0]);
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dev_hash_u16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dev_hash_u16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dev_hash_u16 unknown foreign exception\n");
        return -3;
    }
}
