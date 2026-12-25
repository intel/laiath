// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Shared device helpers for the N-session paged bf16 K/V write
// (laiath_kv_write_pos_bf16_paged_m_nsess, element_wise_int4.cpp) and the
// MiniCPM5 decode rope + K/V write (laiath_rope_neox_mrope_qk_kvw,
// element_wise.cpp). One copy of the pool-slot address and of the
// f32 -> bf16 conversion, so the two entries write the same bytes.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstddef>
#include <cstdint>

// Pool row of session s, token t (pos_arr[s] + t) through the session's
// block table bt_arr[s]. Returns false (row skipped, no store) when
// pos_arr[s] < 0 or the page is past nblk_arr[s]. The per-session arrays are
// DEVICE arrays of u64 (block-table pointer, pos_start, n_blocks).
static inline bool kv_nsess_pool_row(
    const uint64_t* bt_arr, const uint64_t* pos_arr, const uint64_t* nblk_arr,
    int s, int t, int page_size, size_t& row)
{
    const long long pos0 = (long long)pos_arr[s];
    const long long nblk = (long long)nblk_arr[s];
    if (pos0 < 0) return false;
    const long long abs_pos = pos0 + t;
    const long long page = abs_pos / page_size;
    if (page >= nblk) return false;
    const int slot = (int)(abs_pos - page * page_size);
    const int32_t* bt = reinterpret_cast<const int32_t*>(bt_arr[s]);
    const int32_t blk_id = bt[page];
    row = (size_t)blk_id * (size_t)page_size + (size_t)slot;
    return true;
}

// bf16 (RTE, sycl bfloat16 conversion) bits of an f32 value.
static inline uint16_t kv_f32_to_bf16_bits(float v)
{
    return sycl::bit_cast<uint16_t>(static_cast<sycl::ext::oneapi::bfloat16>(v));
}
