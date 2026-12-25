// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// w4a16_gemv_esimd.cpp
// W4A16 GEMV: y[N] = W[N,K] (int4) × x[K] (fp16)
//
// Compile:
//   icpx -fsycl -O3 w4a16_gemv_esimd.cpp -o w4a16

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <limits>

// ── Compile-time constants ────────────────────────────────────────────────────
constexpr int OUT_DIM    = 4096;  // N
constexpr int IN_DIM     = 4096;  // K
constexpr int GROUP_SIZE = 4;     // threads per output row
constexpr int SIMD_W     = 128;   // FP16 elements per load

static_assert(IN_DIM % (GROUP_SIZE * SIMD_W) == 0,
              "K must be divisible by GROUP_SIZE * SIMD_W");

// ── Kernel ────────────────────────────────────────────────────────────────────
sycl::event w4a16_gemv(
    sycl::queue&       q,
    const sycl::half*  x,         // [IN_DIM] fp16, device
    const uint8_t*     W_packed,  // [OUT_DIM, IN_DIM/2] packed uint4, device
    const sycl::half*  scales,    // [OUT_DIM] fp16, device
    const sycl::half*  zeros,     // [OUT_DIM] fp16 zero-points, device
    sycl::half*        y,         // [OUT_DIM] fp16 output, device
    int n, int k)
{
    constexpr int K_PER_THREAD = IN_DIM / GROUP_SIZE;
    constexpr int ITERS        = K_PER_THREAD / SIMD_W;
    constexpr int SLM_BYTES    = GROUP_SIZE * sizeof(float);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<class W4A16GEMV>(
            sycl::nd_range<1>(n * GROUP_SIZE, GROUP_SIZE),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;

                const int row      = (int)item.get_group(0);
                const int local_id = (int)item.get_local_id(0);

                slm_init<SLM_BYTES>();

                const sycl::half scale   = scales[row];
                const sycl::half zero_pt = zeros[row];
                const int k_start        = local_id * K_PER_THREAD;

                simd<float, SIMD_W> acc(0.0f);

                #pragma unroll
                for (int iter = 0; iter < ITERS; iter++) {
                    const int k = k_start + iter * SIMD_W;

                    simd<sycl::half, SIMD_W> act =
                        block_load<sycl::half, SIMD_W>(x + k);

                    simd<uint8_t, SIMD_W / 2> packed =
                        block_load<uint8_t, SIMD_W / 2>(
                            W_packed + (size_t)row * (IN_DIM / 2) + k / 2);

                    simd<uint8_t, SIMD_W> unpacked;
                    unpacked.select<SIMD_W / 2, 2>(0) = packed & 0x0F;
                    unpacked.select<SIMD_W / 2, 2>(1) = (packed >> 4) & 0x0F;

                    simd<sycl::half, SIMD_W> w_fp16    = convert<sycl::half>(unpacked);
                    simd<sycl::half, SIMD_W> w_dequant = (w_fp16 - zero_pt) * scale;

                    acc += convert<float>(act) * convert<float>(w_dequant);
                }

                float partial =
                    sycl::ext::intel::esimd::detail::sum<float, float, SIMD_W>(acc);

                slm_block_store<float, 1>(local_id * sizeof(float),
                                          simd<float, 1>(partial));
                barrier();

                if (local_id == 0) {
                    simd<float, GROUP_SIZE> parts =
                        slm_block_load<float, GROUP_SIZE>(0);
                    float result =
                        sycl::ext::intel::esimd::detail::sum<float, float, GROUP_SIZE>(parts);
                    y[row] = sycl::half(result);
                }
            });
    });
}
