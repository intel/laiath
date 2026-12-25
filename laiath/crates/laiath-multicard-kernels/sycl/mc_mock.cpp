// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Mock build of the laiath_mc_kernels library (feature `mock-kernels`; moved from laiath-kernels
// sycl/mock_kernels.cpp in KDLL-1b3). mc_peer.cpp is not compiled in mock builds; every peer-push entry fails
// (-1 / null), so a mock-kernels engine refuses multi-card instead of pretending to push.
#include "mc_api.h"

#include <cstddef>
#include <cstdint>

extern "C" {

LAIATH_MC_API void* laiath_mc_shared_ze_context(const int*, int) { return nullptr; }
LAIATH_MC_API void laiath_mc_shared_destroy(void*) {}
LAIATH_MC_API void* laiath_mc_ctx_create(int, void*, int* rc) { if (rc) *rc = -1; return nullptr; }
LAIATH_MC_API int laiath_mc_ctx_bind(void*) { return -1; }
LAIATH_MC_API void* laiath_mc_ctx_bound(void) { return nullptr; }
LAIATH_MC_API void laiath_mc_ctx_destroy(void*) {}
LAIATH_MC_API int laiath_mc_pending_copies(void*) { return -1; }
LAIATH_MC_API int laiath_mc_can_access_peer(int, int, int* out) { if (out) *out = 0; return -1; }
LAIATH_MC_API void* laiath_mc_rx_alloc(void*, size_t) { return nullptr; }
LAIATH_MC_API void laiath_mc_free(void*, void*) {}
LAIATH_MC_API int laiath_mc_events_init(void*, int) { return -1; }
LAIATH_MC_API int laiath_mc_events_pool_flags(void*, uint32_t*) { return -1; }
LAIATH_MC_API int laiath_mc_push(void*, void*, const void*, size_t, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_wait_coll(void*, int, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_drain(void*, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_events_release(int) { return -1; }
LAIATH_MC_API int laiath_mc_events_reset(int) { return -1; }
LAIATH_MC_API int laiath_mc_add_f32(void*, float*, const float*, const float*, size_t) { return -1; }
LAIATH_MC_API int laiath_mc_copy_d2d(void*, void*, const void*, size_t) { return -1; }
LAIATH_MC_API int laiath_mc_ptr_device(const void*, int* l0_idx) { if (l0_idx) *l0_idx = -1; return -1; }

// qwen4moe forks (mc_qwen4moe_*.cpp, KDLL-2a..2d): -1 = runtime failure, no launch.
LAIATH_MC_API int laiath_mc_qwen4moe_gdn_inproj_tp2(const float*, const uint16_t*, const int8_t*, const uint16_t*,
    const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, float*, float*, float*, float*,
    int, int, int, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_gdn_core_decode_tp2(const float*, const float*, const float*, const float*,
    const float*, float*, const float*, const float*, const float*, const float*, const uint16_t*, const int8_t*,
    float*, float*, float*, float*, int, int, int, int, int, float*) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_idx_attn_decode_tp2(const float*, const uint16_t*, const uint16_t*, const float*,
    const float*, uint16_t*, const int32_t*, int, int, int, const float*, const uint16_t*, const uint16_t*, int, int,
    int, int, int, int, int, int, float, float, float, float*, float*, uint32_t*) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_moe_iq4xs_decode_ep(const float*, const float*, const uint8_t*, const uint8_t*,
    const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*,
    const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*,
    float*, float*, float*, int, int, int, int, int, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_moe_q4k_decode_ep(const float*, const uint16_t*, const uint16_t*, const uint16_t*,
    const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*,
    const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const int8_t*, const uint16_t*,
    const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*, float*, float*,
    float*, float*, int, int, int, int, int, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_moe_q5k_decode_ep(const float*, const uint16_t*, const uint16_t*, const uint16_t*,
    const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*,
    const uint8_t*, const uint8_t*, const uint8_t*, const int8_t*, const uint16_t*, const uint16_t*, const int8_t*,
    const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*, int32_t*, float*,
    float*, float*, float*, float*, float*, uint32_t*, int, int, int, int, int, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_moe_iq4_prefill_ep(const float*, const float*, const uint8_t*, const uint8_t*,
    const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, float*, void*, long long, int,
    int, int, int, int, int, int) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_moe_kq_prefill_ep(const float*, const uint16_t*, const uint16_t*, const uint16_t*,
    const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*,
    const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, float*, void*, long long, int, int, int, int, int,
    int, int) { return -1; }
LAIATH_MC_API int laiath_mc_qwen4moe_moe_q5k_decode_rows_ep(const float*, const uint16_t*, const uint16_t*,
    const uint16_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*,
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int8_t*, const uint16_t*, const uint16_t*,
    const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*, const float*, float*, float*,
    int32_t*, float*, float*, float*, float*, float*, float*, uint32_t*, int, int, int, int, int, int, int, int)
    { return -1; }

}  // extern "C"
