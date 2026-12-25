// Layout-B weight loads for Xe2 decode kernels: 16 / 32 / 64 columns x 32 K rows of an fp8
// matrix stored as K rows of N bytes (the DPAS B order), loaded with the 2D block load + 8-bit
// VNNI transform into the registers a [N][K] row load would give (lane = column, K contiguous).
// Copied from the Qwen3.5 decode monokernels of sgl-project/sgl-kernel-xpu
// (include/sgl_kernel/stage/xe20/xmx.hpp, the fix for issue #669, 2026-12-22, Apache-2.0).
// Changes: only these helpers and their declarations; the vector typedefs are inlined.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

typedef unsigned int v8u __attribute__((ext_vector_type(8)));
typedef unsigned int v16u __attribute__((ext_vector_type(16)));
typedef unsigned int v32u __attribute__((ext_vector_type(32)));
typedef int v2i __attribute__((ext_vector_type(2)));

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL v8u __builtin_IB_subgroup_block_read_flat_transform_u8_k32(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
extern "C" SYCL_EXTERNAL v16u __builtin_IB_subgroup_block_read_flat_transform_u8_k32v2(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
extern "C" SYCL_EXTERNAL v32u __builtin_IB_subgroup_block_read_flat_transform_u8_k32v4(
    intptr_t base, int width_m1, int height_m1, int pitch_m1, v2i xy);
#endif

// Routed-expert weights in Layout-B (sgl_kernel.prepare_moe_weights, as the
// Xe2 MoE GEMMs read them): an expert's fp8 [N][K] matrix stored as K rows of
// N bytes. 16 columns n0 + lane x 32 K rows k0 .. +31 -> lo, hi: this lane's
// column, K k0 .. +15 and k0 + 16 .. +31 (byte i of a dword = K row 4 * dword
// + i), the same registers as two 16-B loads of a row of the [N][K] layout.
// base: the expert's matrix (64-B aligned), pitch: N bytes, rows: K.
inline void ld_kcols(sycl::uint4& lo, sycl::uint4& hi, const uint8_t* base, int pitch, int rows, int n0, int k0) {
#ifdef __SYCL_DEVICE_ONLY__
  const v8u r = __builtin_IB_subgroup_block_read_flat_transform_u8_k32(
      (intptr_t)base, pitch - 1, rows - 1, pitch - 1, v2i{n0, k0});
  lo = sycl::uint4(r[0], r[1], r[2], r[3]);
  hi = sycl::uint4(r[4], r[5], r[6], r[7]);
#else
  (void)base;
  (void)pitch;
  (void)rows;
  (void)n0;
  (void)k0;
  lo = hi = sycl::uint4(0u);
#endif
}
// as ld_kcols for two adjacent 16-column tiles (n0 .. +31) in one load (32 B
// a K row): a0, a1 = tile n0 (K k0 .. +15, +16 .. +31), b0, b1 = tile n0 + 16
inline void ld_kcols2(
    sycl::uint4& a0,
    sycl::uint4& a1,
    sycl::uint4& b0,
    sycl::uint4& b1,
    const uint8_t* base,
    int pitch,
    int rows,
    int n0,
    int k0) {
#ifdef __SYCL_DEVICE_ONLY__
  const v16u r = __builtin_IB_subgroup_block_read_flat_transform_u8_k32v2(
      (intptr_t)base, pitch - 1, rows - 1, pitch - 1, v2i{n0, k0});
  a0 = sycl::uint4(r[0], r[1], r[2], r[3]);
  a1 = sycl::uint4(r[4], r[5], r[6], r[7]);
  b0 = sycl::uint4(r[8], r[9], r[10], r[11]);
  b1 = sycl::uint4(r[12], r[13], r[14], r[15]);
#else
  (void)base;
  (void)pitch;
  (void)rows;
  (void)n0;
  (void)k0;
  a0 = a1 = b0 = b1 = sycl::uint4(0u);
#endif
}
// as ld_kcols for four adjacent 16-column tiles (n0 .. +63: a whole 64-B line
// of every K row) in one load: w[t][0], w[t][1] = tile n0 + 16 t
inline void ld_kcols4(sycl::uint4 (&w)[4][2], const uint8_t* base, int pitch, int rows, int n0, int k0) {
#ifdef __SYCL_DEVICE_ONLY__
  const v32u r = __builtin_IB_subgroup_block_read_flat_transform_u8_k32v4(
      (intptr_t)base, pitch - 1, rows - 1, pitch - 1, v2i{n0, k0});
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    w[t][0] = sycl::uint4(r[8 * t], r[8 * t + 1], r[8 * t + 2], r[8 * t + 3]);
    w[t][1] = sycl::uint4(r[8 * t + 4], r[8 * t + 5], r[8 * t + 6], r[8 * t + 7]);
  }
#else
  (void)base;
  (void)pitch;
  (void)rows;
  (void)n0;
  (void)k0;
  for (int t = 0; t < 4; ++t)
    w[t][0] = w[t][1] = sycl::uint4(0u);
#endif
}
