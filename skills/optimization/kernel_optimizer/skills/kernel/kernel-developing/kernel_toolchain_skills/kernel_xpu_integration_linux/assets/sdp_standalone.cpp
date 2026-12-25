// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

/*
 * Standalone SDP kernel spill-check and smoke test.
 *
 * Compiles all 3 Flash Attention variants (FP16, BF16, BF16io)
 * with icpx AOT + doubleGRF. Use to verify zero register spill
 * before integrating into the PyTorch extension.
 *
 * Build:
 *   source ~/intel/oneapi/setvars.sh --force
 *   icpx sdp_standalone.cpp -o sdp_standalone \
 *     -fsycl -fsycl-targets=spir64_gen \
 *     -Xs "-device bmg -options -doubleGRF" \
 *     -I<path-to-kernel-headers> \
 *     2>&1 | grep -i spill
 *
 * Run:
 *   ./sdp_standalone
 */

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd::xmx;
using namespace sycl::ext::intel::experimental::esimd;
using namespace sycl::ext::intel;
using fp16 = sycl::half;
using fp32 = float;

#define FP32_MAX (1.7e+38)
#define FP32_MIN (-1.7e+38)
#define FP16_MAX (65504.0f)
#define FP16_MIN (-65504.0f)

#include "flash.attn.b.mha128.fp16.opt.h"
#include "flash.attn.b.mha128.bf16.h"
#include "flash.attn.b.mha128.bf16io.h"

static void sdp_fp16_kernel(sycl::queue& q,
    uint8_t* qState, uint8_t* kState, uint8_t* vState,
    uint8_t* normAlpha, uint8_t* out,
    uint32_t q_len, uint32_t kv_len, uint32_t headQ, uint32_t headKv)
{
    uint32_t q_blocks = (q_len + 255) / 256;
    sycl::nd_range<2> Range({headQ * 16, q_blocks}, {16, 1});
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(Range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            flashAttnBMha128Fp16OptPrecomputed(
                qState, kState, vState, normAlpha, out,
                q_len, kv_len, headQ, headKv, ndi);
        });
    });
}

static void sdp_bf16_kernel(sycl::queue& q,
    uint8_t* qState, uint8_t* kState, uint8_t* vState,
    uint8_t* normAlpha, uint8_t* out,
    uint32_t q_len, uint32_t kv_len, uint32_t headQ, uint32_t headKv)
{
    uint32_t q_blocks = (q_len + 255) / 256;
    sycl::nd_range<2> Range({headQ * 16, q_blocks}, {16, 1});
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(Range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            flashAttnBMha128Bf16Precomputed(
                qState, kState, vState, normAlpha, out,
                q_len, kv_len, headQ, headKv, ndi);
        });
    });
}

static void sdp_bf16io_kernel(sycl::queue& q,
    uint8_t* qState, uint8_t* kState, uint8_t* vState,
    uint8_t* normAlpha, uint8_t* out,
    uint32_t q_len, uint32_t kv_len, uint32_t headQ, uint32_t headKv)
{
    uint32_t q_blocks = (q_len + 255) / 256;
    sycl::nd_range<2> Range({headQ * 16, q_blocks}, {16, 1});
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(Range, [=](sycl::nd_item<2> ndi) SYCL_ESIMD_KERNEL {
            flashAttnBMha128Bf16IoPrecomputed(
                qState, kState, vState, normAlpha, out,
                q_len, kv_len, headQ, headKv, ndi);
        });
    });
}

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    const uint32_t H = 32, D = 128, q_len = 512, kv_len = 512;
    size_t fp16_bytes = q_len * H * D * sizeof(sycl::half);
    size_t norm_bytes = H * D * sizeof(float);

    auto* Q = (uint8_t*)sycl::malloc_device(fp16_bytes, q);
    auto* K = (uint8_t*)sycl::malloc_device(fp16_bytes, q);
    auto* V = (uint8_t*)sycl::malloc_device(fp16_bytes, q);
    auto* O = (uint8_t*)sycl::malloc_device(fp16_bytes, q);
    auto* norm = (uint8_t*)sycl::malloc_device(norm_bytes, q);
    std::vector<float> norm_host(H * D, 1.0f);
    q.memcpy(norm, norm_host.data(), norm_bytes).wait();
    q.memset(Q, 0, fp16_bytes); q.memset(K, 0, fp16_bytes);
    q.memset(V, 0, fp16_bytes).wait();

    sdp_fp16_kernel(q, Q, K, V, norm, O, q_len, kv_len, H, H); q.wait();
    printf("[OK] FP16 SDP\n");
    sdp_bf16_kernel(q, Q, K, V, norm, O, q_len, kv_len, H, H); q.wait();
    printf("[OK] BF16 SDP\n");
    sdp_bf16io_kernel(q, Q, K, V, norm, O, q_len, kv_len, H, H); q.wait();
    printf("[OK] BF16io SDP\n");

    sycl::free(Q, q); sycl::free(K, q); sycl::free(V, q);
    sycl::free(O, q); sycl::free(norm, q);
    printf("\nAll SDP kernels OK.\n");
    return 0;
}
