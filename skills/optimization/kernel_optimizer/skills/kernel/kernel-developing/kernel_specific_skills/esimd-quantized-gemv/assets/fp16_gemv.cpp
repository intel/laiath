// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// fp16_gemv.cpp
// FP16 GEMV: y[N] = W[N,K] (fp16) × x[K] (fp16), output fp16
//
// Compile:
//   icpx -fsycl -O3 fp16_gemv.cpp -o fp16_gemv

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

// ── Compile-time constants ────────────────────────────────────────────────────
constexpr int OUT_DIM    = 4096;  // N
constexpr int IN_DIM     = 4096;  // K
constexpr int GROUP_SIZE = 4;     // threads per output row
constexpr int SIMD_W     = 128;   // FP16 elements per load (= 256 bytes)

static_assert(IN_DIM % (GROUP_SIZE * SIMD_W) == 0,
              "K must be divisible by GROUP_SIZE * SIMD_W");

// ── Kernel ────────────────────────────────────────────────────────────────────
sycl::event fp16_gemv(
    sycl::queue&       q,
    const sycl::half*  x,  // [IN_DIM] fp16, device
    const sycl::half*  W,  // [OUT_DIM, IN_DIM] fp16, device (row-major)
    sycl::half*        y,  // [OUT_DIM] fp16 output, device
    int n, int k)
{
    constexpr int K_PER_THREAD = IN_DIM / GROUP_SIZE;
    constexpr int ITERS        = K_PER_THREAD / SIMD_W;
    constexpr int SLM_BYTES    = GROUP_SIZE * sizeof(float);

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<class FP16GEMV>(
            sycl::nd_range<1>(n * GROUP_SIZE, GROUP_SIZE),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;

                const int row      = (int)item.get_group(0);
                const int local_id = (int)item.get_local_id(0);

                slm_init<SLM_BYTES>();

                const int k_start = local_id * K_PER_THREAD;

                simd<float, SIMD_W> acc(0.0f);

                #pragma unroll
                for (int iter = 0; iter < ITERS; iter++) {
                    const int k = k_start + iter * SIMD_W;

                    simd<sycl::half, SIMD_W> act =
                        block_load<sycl::half, SIMD_W>(x + k);

                    simd<sycl::half, SIMD_W> weight =
                        block_load<sycl::half, SIMD_W>(
                            W + (size_t)row * IN_DIM + k);

                    acc += convert<float>(act) * convert<float>(weight);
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
