// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MTP batch (KB2): the expert union of an R-row MoE call (R <= 80 rows = 16 sessions x 5 verify rows), shared
// by the R-row paths of esimd_qwen4moe_moe_kq_rows.cpp, esimd_qwen4moe_moe_iq4_rows.cpp,
// esimd_qwen4moe_moe_q5k_rows.cpp (ESIMD builder below) and qwen4moe_mtp_moe.cpp (its own SPMD builder, same layout).
//
// Launch 1 of those calls ends with the top-8 of every row; the work-item that finishes the LAST row builds the union
// into one process-wide device buffer (u32 words, layout below): per expert e the count of rows that selected it and
// the list of those rows in row order, each entry (row << 8) | (slot mask of e in that row: more than one bit only for
// the expert-0 fallback of the top-8), plus the compacted list of the n_union distinct experts in ascending id.
// Launch 2 then runs one work slice per union entry, so each distinct routed expert's gate/up weights are read from
// memory once per call for all rows (D10). The buffer is read by launch 2 only, so calls on the (in-order) queue never
// overlap on it; the tickets it holds are 0 between calls (each call resets the ones it used).
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <mutex>

namespace q4m_moe_union {

constexpr int ROWS_MAX = 80;  // laiath_kernels::qwen4moe::BATCH_ROWS_MAX
constexpr int NEXP = 256, TOPK = 8;
// Word offsets (every array 16-byte aligned).
constexpr int OFF_DONE = 0;                            // rows-done ticket (0 between calls)
constexpr int OFF_NU = 1;                              // n_union
constexpr int OFF_RT = 16;                             // per-row router tickets [ROWS_MAX] (iq4 path; 0 between calls)
constexpr int OFF_SV = OFF_RT + ROWS_MAX;              // f32 bits [ROWS_MAX][8]: top-8 logit values (iq4 path)
constexpr int OFF_UEXP = OFF_SV + ROWS_MAX * TOPK;     // [NEXP] union entry u -> expert id (u < n_union)
constexpr int OFF_CNT = OFF_UEXP + NEXP;               // [NEXP] by expert id: rows that selected it
constexpr int OFF_LIST = OFF_CNT + NEXP;               // [NEXP][ROWS_MAX] by expert id: (row << 8) | slot mask
constexpr int WORDS = OFF_LIST + NEXP * ROWS_MAX;
static_assert(OFF_SV % 4 == 0 && OFF_UEXP % 4 == 0 && OFF_CNT % 4 == 0 && OFF_LIST % 4 == 0 && ROWS_MAX % 4 == 0,
              "16-byte aligned arrays");

// Union entries of a call over R rows: min(8 R, 256) (launch-2 grid bound; slices >= n_union exit).
inline int union_bound(int rows) { return rows * TOPK < NEXP ? rows * TOPK : NEXP; }

// The process-wide buffer of the queue's (context, device): zeroed at allocation. nullptr on allocation failure.
inline uint32_t* buffer(sycl::queue& q) {
    static std::mutex mu;
    static uint32_t* g_buf = nullptr;
    static sycl::context* g_ctx = nullptr;
    static sycl::device* g_dev = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (g_ctx && (q.get_context() != *g_ctx || q.get_device() != *g_dev)) {
        delete g_ctx;
        delete g_dev;
        g_buf = nullptr;
        g_ctx = nullptr;
        g_dev = nullptr;
    }
    if (!g_buf) {
        uint32_t* b = sycl::malloc_device<uint32_t>(WORDS, q);
        if (!b) return nullptr;
        q.memset(b, 0, (size_t)WORDS * sizeof(uint32_t)).wait();
        g_buf = b;
        g_ctx = new sycl::context(q.get_context());
        g_dev = new sycl::device(q.get_device());
    }
    return g_buf;
}

// ESIMD builder, one thread: rows 0 .. R-1, `load_row(c)` returns row c's 8 expert ids (each in [0, 256): the top-8
// clamps its fallback to expert 0). Deterministic: lists in row order, union in ascending expert id.
template <class LoadRow>
ESIMD_INLINE void build_union(int R, LoadRow load_row, uint32_t* ub) {
    using namespace sycl::ext::intel::esimd;
    simd<uint32_t, NEXP> cnt = 0;
#pragma unroll 1
    for (int c = 0; c < R; ++c) {
        simd<int32_t, TOPK> ids = load_row(c);
#pragma unroll
        for (int j = 0; j < TOPK; ++j) {
            const int e = ids[j];
            const uint32_t m = pack_mask(ids == e);
            if ((m & ((1u << j) - 1u)) == 0u) {  // first slot of e in row c
                const uint32_t n = cnt[e];
                ub[OFF_LIST + e * ROWS_MAX + (int)n] = ((uint32_t)c << 8) | m;
                cnt.template select<1, 1>(e) = n + 1u;
            }
        }
    }
#pragma unroll
    for (int u = 0; u < NEXP; u += 64) block_store<uint32_t, 64>(ub + OFF_CNT + u, cnt.template select<64, 1>(u));
    uint32_t nu = 0;
#pragma unroll 1
    for (int k = 0; k < NEXP / 16; ++k) {
        simd<uint32_t, 16> ck = cnt.template select<16, 1>(k * 16);
        uint32_t bits = pack_mask(ck != 0u);
        while (bits) {
            const uint32_t x = fbl(bits);
            bits &= bits - 1u;
            ub[OFF_UEXP + (int)nu] = (uint32_t)(k * 16) + x;
            ++nu;
        }
    }
    ub[OFF_NU] = nu;
}

}  // namespace q4m_moe_union
