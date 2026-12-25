/***************************************************************************************************
 * Copyright (c) 2025 - 2025 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/***************************************************************************************************
 * Q8_0 GEMM: derived from q4k_gemm_cutlass_mainloop.cpp (same custom
 * MainloopIntelXeXMX16Q4K dispatch policy / xe_mma_q4k_mainloop.hpp header,
 * REUSED VERBATIM -- despite the "Q4K" name it is generic per-group
 * ConvertAndScale(WithZero) mixed-dtype dequant, not Q4_K-specific; no new
 * header was needed). Q8_0 (GGUF/ggml block_q8_0: 32 signed int8 weights +
 * one fp16 scale `d`, NO min/zero-point) is structurally simpler than Q4_K:
 * no nibble unpacking (int8 is already byte-addressable, sizeof_bits>=8
 * takes the mainloop's *generic* transform_quant overload, not the 4-bit
 * one), no separate `dmin`/6-bit-packed sub-scales.
 *
 * Weight layout choice differs from the Q4_K file on purpose: Q4_K used
 * ColumnMajor + a transposed U4 copy atom (XE_2D_U4x32x16_LD_T); no U8
 * transpose atom of matching shape exists in this sycl-tla checkout
 * (checked include/cute/arch/copy_xe_legacy_U8.hpp: only 32x4/32x8/16x32/
 * 16x16/16x8 _LD_T variants). Instead this file follows the stock
 * examples/02_bmg_gemm_mixed_dtype/02_bmg_gemm_bf16_s8_bf16.cpp convention:
 * RowMajor weight + non-transposed XE_2D_U8x32x32_LD_N. This is still a
 * flat SOA qs[N*K] buffer (K-fastest per row), just without the
 * transpose-on-load Q4_K's ColumnMajor path used.
 *
 * ConvertAndScale mode (3-element tuple <ElementInputA, ElementScale,
 * StrideScale>, no ElementZero/StrideZero at all) is used instead of
 * Q4_K's ConvertAndScaleWithZeroPoint 5-tuple -- Q8_0 genuinely has no
 * zero-point, and the stock bf16_s8_bf16.cpp example confirms this 3-tuple
 * form is a real, supported mode (not a hypothetical one).
 **************************************************************************************************/

#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/collective/xe_epilogue.hpp"
#include "cutlass/epilogue/fusion/xe_callbacks.hpp"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/collective/collective_mma.hpp"
#include "xe_mma_q4k_mainloop.hpp"
#include "cutlass/util/GPU_Clock.hpp"

#include <cute/tensor.hpp>
#include <random>
#include <cstring>

#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"
#include "sycl_common.hpp"
#include "helper.h"
#include "cutlass/util/mixed_dtype_utils.hpp"

using namespace cute;

///////////////////////////////////////////////////////////////////////////////////////////////////

using MmaType = cutlass::half_t;
using QuantType = cutlass::int8_t;

constexpr int Q8_0_BLOCK_K = 32;   // ggml block_q8_0: 32 weights per scale, no super-block nesting
constexpr int QS_BYTES = 32;

// ---- ggml-style block_q8_0 (SOA: this file stores `qs`/`d` as flat N*K / N*(K/32) arrays,
// not this packed struct -- the struct is only used host-side to generate synthetic data) ----
struct BlockQ8_0 {
  uint16_t d_bits;
  int8_t qs[QS_BYTES];
};
static_assert(sizeof(BlockQ8_0) == 2 + QS_BYTES, "block_q8_0 layout mismatch");

float fp16_bits_to_float(uint16_t bits) {
  sycl::half h = sycl::bit_cast<sycl::half>(bits);
  return (float)h;
}
uint16_t float_to_fp16_bits(float v) {
  sycl::half h = (sycl::half)v;
  return sycl::bit_cast<uint16_t>(h);
}

void generate_q8_0_matrix(std::vector<BlockQ8_0>& blocks, int N, int K, int seed) {
  std::mt19937 gen(seed);
  // Same "keep magnitudes small" reasoning as generate_q4k_matrix in
  // q4k_gemm_cutlass_mainloop.cpp: avoids fp16-rounding-noise false
  // failures in BlockCompareRelativelyEqual-style checks at large output
  // magnitudes.
  std::uniform_real_distribution<float> d_dist(0.0001f, 0.001f);
  std::uniform_int_distribution<int> q8(-127, 127);

  int blocks_per_row = K / Q8_0_BLOCK_K;
  blocks.resize((size_t)N * blocks_per_row);

  for (int n = 0; n < N; n++) {
    for (int b = 0; b < blocks_per_row; b++) {
      BlockQ8_0& blk = blocks[(size_t)n * blocks_per_row + b];
      blk.d_bits = float_to_fp16_bits(d_dist(gen));
      for (int i = 0; i < QS_BYTES; i++) blk.qs[i] = (int8_t)q8(gen);
    }
  }
}

///////////////////////////////////////////////////////////////////////////////////////////////////

struct Options {
  bool help;
  bool error;
  bool a_narrower;
  int mode;
  int m, n, k, l, iterations, verify;
  int g;
  float alpha, beta;

  Options():
    help(false), error(false),
    m(5120), n(4096), k(4096), l(1), iterations(20), verify(1),
    g(32), mode(1), a_narrower(false),  // g=32: Q8_0 block size; mode=1: ConvertAndScale (no zero)
    alpha(1.f), beta(0.f)
  { }

  void parse(int argc, char const **args) {
    cutlass::CommandLine cmd(argc, args);
    if (cmd.check_cmd_line_flag("help")) { help = true; return; }
    cmd.get_cmd_line_argument("m", m, 5120);
    cmd.get_cmd_line_argument("n", n, 4096);
    cmd.get_cmd_line_argument("k", k, 4096);
    cmd.get_cmd_line_argument("l", l, 1);
    cmd.get_cmd_line_argument("g", g, 32);
    cmd.get_cmd_line_argument("alpha", alpha, 1.f);
    cmd.get_cmd_line_argument("beta", beta, 0.f);
    cmd.get_cmd_line_argument("iterations", iterations, 100);
    cmd.get_cmd_line_argument("verify", verify, 1);
  }

  std::ostream & print_usage(std::ostream &out) const {
    out << "Q8_0 BMG GEMM (custom Q4K-family mainloop, generic ConvertAndScale mode)\n\n"
      << "  --m/--n/--k/--l=<int>       GEMM extents (k must be a multiple of 32)\n"
      << "  --g=<int>                   Group size for scale (Q8_0 block = 32)\n"
      << "  --iterations/--verify=<int>\n";
    return out;
  }
};

namespace helpers{
using namespace cutlass::gemm;
template <typename DispatchPolicy, typename TileShape, typename LayoutA,
          typename LayoutB, typename TiledMMA, typename GmemTiledCopyA,
          typename GmemTiledCopyB>
struct MixedCollectiveMmaBuilder {
  template <typename ElementA, typename ElementB>
  using CollectiveMma = collective::CollectiveMma<
      DispatchPolicy, TileShape, ElementA, LayoutA, ElementB, LayoutB, TiledMMA,
      GmemTiledCopyA, void, void, cute::identity, GmemTiledCopyB, void, void,
      cute::identity>;
};

template <typename ProblemShape, typename CollectiveEpilogue>
struct MixedGemmUniversalAdapterBuilder {
  template <typename CollectiveMainloop>
  using GemmUniversalAdapter =
      device::GemmUniversalAdapter<kernel::GemmUniversal<
          ProblemShape, CollectiveMainloop, CollectiveEpilogue>>;
};
}
///////////////////////////////////////////////////////////////////////////////////////////////////

template <class Gemm>
struct ExampleRunner {
  using CollectiveMainloop = typename Gemm::CollectiveMainloop;
  using CollectiveEpilogue = typename Gemm::CollectiveEpilogue;
  static constexpr bool AIsNarrower = CollectiveMainloop::IsATransformed;

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using LayoutA = typename Gemm::LayoutA;
  using LayoutB = typename Gemm::LayoutB;
  using LayoutC = typename Gemm::LayoutC;
  using LayoutD = typename Gemm::LayoutD;

  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementAcc = typename Gemm::ElementAccumulator;
  using ElementMMA = std::conditional_t<AIsNarrower, ElementB, ElementA>;
  using ElementQuant = std::conditional_t<AIsNarrower, ElementA, ElementB>;

  using ElementScale = typename CollectiveMainloop::NonVoidElementScale;
  using ElementZero = typename CollectiveMainloop::NonVoidElementZero;
  using StrideScale = typename CollectiveMainloop::NonVoidStrideScale;
  using StrideZero = typename CollectiveMainloop::NonVoidStrideZero;

  using ElementC = typename Gemm::ElementC;
  using ElementOutput = typename CollectiveEpilogue::ElementOutput;
  using ElementCompute = typename CollectiveEpilogue::ElementCompute;
  using ElementAccumulator = typename Gemm::ElementAccumulator;
  using ProblemShapeType = typename Gemm::GemmKernel::ProblemShape;

  StrideA stride_A;
  StrideB stride_B;
  StrideC stride_C;
  StrideD stride_D;
  StrideScale stride_S;
  StrideZero stride_Z;
  uint64_t seed = 0;

  cutlass::DeviceAllocation<ElementA> block_A;
  cutlass::DeviceAllocation<ElementB> block_B;
  cutlass::DeviceAllocation<ElementMMA> block_A_dq;
  cutlass::DeviceAllocation<ElementMMA> block_B_dq;
  cutlass::DeviceAllocation<ElementScale> block_scale;
  cutlass::DeviceAllocation<ElementZero> block_zero;
  cutlass::DeviceAllocation<ElementC> block_C;
  cutlass::DeviceAllocation<ElementOutput> block_D;
  cutlass::DeviceAllocation<ElementOutput> block_ref_D;

  // Generic (val-zero)*scale reference dequant, verbatim from
  // q4k_gemm_cutlass_mainloop.cpp's ExampleRunner::dequantize_B. With
  // ElementZero collapsed to a real type but always 0 (see
  // initialize_q8_0_weights), this reproduces plain val*scale.
  template <class QuantizedElement, class DequantizedElement, class OperandLayout,
            class ElementScale, class ElementZero, class ScaleLayout, class ZeroLayout>
  static void dequantize_B(DequantizedElement* dq_buffer, QuantizedElement const* q_buffer,
                       OperandLayout const operand_layout, ElementScale const* scale_buffer,
                       ElementZero const* zero_buffer, ScaleLayout const scale_layout,
                       ZeroLayout const zero_layout, int const group_size) {
    std::vector<uint8_t> dst(size(operand_layout) * sizeof_bits_v<DequantizedElement> / 8, 0);
    cutlass::device_memory::copy_to_host(dst.data(), (uint8_t*)dq_buffer, dst.size());
    std::vector<uint8_t> src(size(operand_layout) * sizeof_bits_v<QuantizedElement> / 8, 0);
    cutlass::device_memory::copy_to_host(src.data(), (uint8_t*)q_buffer, src.size());
    std::vector<uint8_t> scale(size(scale_layout) * sizeof_bits_v<ElementScale> / 8, 0);
    cutlass::device_memory::copy_to_host(scale.data(), (uint8_t*)scale_buffer, scale.size());
    std::vector<uint8_t> zero(size(zero_layout) * sizeof_bits_v<ElementZero> / 8, 0);
    cutlass::device_memory::copy_to_host(zero.data(), (uint8_t*)zero_buffer, zero.size());
    compat::wait();

    auto dst_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<DequantizedElement*>(dst.data())), operand_layout);
    auto src_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<QuantizedElement const *>(src.data())), operand_layout);
    auto scale_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<ElementScale const *>(scale.data())), scale_layout);
    auto zero_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<ElementZero const *>(zero.data())), zero_layout);

    auto N = size<0>(src_tensor);
    auto K = size<1>(src_tensor);
    auto L = size<2>(src_tensor);
    for (int l = 0; l < L; l++) {
      for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
          ElementZero a = (ElementZero)(src_tensor(n, k, l));
          ElementZero b = (ElementZero)(zero_tensor(n, k / group_size, l));
          dst_tensor(n, k, l) = ((ElementScale)(a - b)) * scale_tensor(n, k / group_size, l);
        }
      }
    }
    cutlass::device_memory::copy_to_device(dq_buffer, (DequantizedElement*)(raw_pointer_cast(dst_tensor.data())), dst_tensor.size());
    compat::wait();
  }

  bool verify(const ProblemShapeType& problem_size, ElementCompute alpha, ElementCompute beta) {
    auto [M, N, K, L] = problem_size;
    cutlass::TensorRef ref_A(block_A_dq.get(), LayoutA::packed({M, K}));
    cutlass::TensorRef ref_B(block_B_dq.get(), LayoutB::packed({K, N}));
    cutlass::TensorRef ref_C(block_C.get(), LayoutC::packed({M, N}));
    cutlass::TensorRef ref_D(block_ref_D.get(), LayoutD::packed({M, N}));
    cutlass::reference::device::GemmComplex(
          {M, N, K}, alpha, ref_A, cutlass::ComplexTransform::kNone, ref_B,
          cutlass::ComplexTransform::kNone, beta, ref_C, ref_D,
          ElementAccumulator(0), L, M * K, K * N, M * N, M * N);
    compat::wait();

    size_t n_elems = block_D.size();
    std::vector<ElementOutput> host_D(n_elems), host_ref(n_elems);
    cutlass::device_memory::copy_to_host(host_D.data(), block_D.get(), n_elems);
    cutlass::device_memory::copy_to_host(host_ref.data(), block_ref_D.get(), n_elems);
    double max_diff = 0.0, max_rel = 0.0;
    int errors = 0, shown = 0;
    for (size_t i = 0; i < n_elems; i++) {
      double a = (float)host_D[i], b = (float)host_ref[i];
      double diff = std::abs(a - b);
      double rel = std::abs(b) > 1e-6 ? diff / std::abs(b) : 0.0;
      if (diff > max_diff) max_diff = diff;
      if (rel > max_rel) max_rel = rel;
      if (diff > 1.0 && rel > 0.02) {
        if (shown < 8) { std::cout << "  [i=" << i << "]: got=" << a << " ref=" << b << "\n"; shown++; }
        errors++;
      }
    }
    std::cout << "max_abs_diff=" << max_diff << " max_rel_diff=" << max_rel
              << " errors=" << errors << " / " << n_elems << "\n";
    return errors == 0;
  }

  // qs is a flat SOA int8 array (RowMajor weight, K-fastest per N row) --
  // no bit-repacking needed (unlike Q4_K's nibble-interleave repack), since
  // Q8_0's weight is already 1 byte/element, standard sequential layout.
  void initialize_q8_0_weights(Options const& options, int dq_mn_size, int scale_k) {
    int N = options.n, K = options.k;
    int blocks_per_row = K / Q8_0_BLOCK_K;
    std::vector<BlockQ8_0> blocks;
    generate_q8_0_matrix(blocks, N, K, seed + 2023);

    std::vector<int8_t> qs_host((size_t)N * K);
    std::vector<sycl::half> scale_host((size_t)dq_mn_size * scale_k);
    std::vector<sycl::half> zero_host((size_t)dq_mn_size * scale_k, sycl::half(0.0f));

    for (int n = 0; n < N; n++) {
      for (int b = 0; b < blocks_per_row; b++) {
        const BlockQ8_0& blk = blocks[(size_t)n * blocks_per_row + b];
        std::memcpy(&qs_host[(size_t)n * K + (size_t)b * Q8_0_BLOCK_K], blk.qs, Q8_0_BLOCK_K);
        float d = fp16_bits_to_float(blk.d_bits);
        scale_host[(size_t)b * dq_mn_size + n] = sycl::half(d);
      }
    }

    cutlass::device_memory::copy_to_device(reinterpret_cast<int8_t*>(block_B.get()), qs_host.data(), qs_host.size());
    cutlass::device_memory::copy_to_device(reinterpret_cast<sycl::half*>(block_scale.get()), scale_host.data(), scale_host.size());
    cutlass::device_memory::copy_to_device(reinterpret_cast<sycl::half*>(block_zero.get()), zero_host.data(), zero_host.size());
    compat::wait();
  }

  void initialize(Options const& options) {
    auto [M, N, K, L] = ProblemShapeType{options.m, options.n, options.k, options.l};
    const int scale_k = cute::ceil_div(options.k, options.g);
    const int dq_mn_size = AIsNarrower ? options.m : options.n;
    auto shape_A = cute::make_shape(M, K, L);
    auto shape_B = cute::make_shape(N, K, L);
    auto shape_CD = cute::make_shape(M, N, L);
    auto shape_scale = cute::make_shape(dq_mn_size, scale_k, L);

    stride_A = cutlass::make_cute_packed_stride(StrideA{}, shape_A);
    stride_B = cutlass::make_cute_packed_stride(StrideB{}, shape_B);
    stride_C = cutlass::make_cute_packed_stride(StrideC{}, shape_CD);
    stride_D = cutlass::make_cute_packed_stride(StrideD{}, shape_CD);
    stride_S = cutlass::make_cute_packed_stride(StrideScale{}, shape_scale);
    stride_Z = stride_S;

    block_A.reset(static_cast<std::size_t>(M) * K * L);
    block_A_dq.reset(static_cast<std::size_t>(M) * K * L);
    block_B.reset(static_cast<std::size_t>(K) * N * L);
    block_B_dq.reset(static_cast<std::size_t>(K) * N * L);
    block_C.reset(static_cast<std::size_t>(M) * N * L);
    block_D.reset(static_cast<std::size_t>(M) * N * L);
    block_ref_D.reset(static_cast<std::size_t>(M) * N * L);
    block_scale.reset(static_cast<std::size_t>(scale_k) * L * dq_mn_size);
    block_zero.reset(static_cast<std::size_t>(scale_k) * L * dq_mn_size);

    initialize_mixed_dtype_block(block_A, block_A_dq, seed + 2022);
    initialize_block(block_C, seed + 2024);
    initialize_q8_0_weights(options, dq_mn_size, scale_k);

    auto layout_B = make_layout(shape_B, stride_B);
    auto layout_scale = make_layout(shape_scale, stride_S);
    dequantize_B(block_B_dq.get(), block_B.get(), layout_B,
                      block_scale.get(), block_zero.get(), layout_scale, layout_scale,
                      options.g);
  }

  cutlass::Status run(const Options& options, const cutlass::KernelHardwareInfo& hw_info) {
    ProblemShapeType problem_size = ProblemShapeType{options.m, options.n, options.k, options.l};
    initialize(options);
    typename Gemm::GemmKernel::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_size,
        {block_A.get(), stride_A, block_B.get(), stride_B, block_scale.get(),
         stride_S, block_zero.get(), stride_Z, options.g},
        {{options.alpha, options.beta},
         block_C.get(), stride_C, block_D.get(), stride_D},
        hw_info};

    Gemm gemm_op;
    size_t workspace_size = Gemm::get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);
    if (gemm_op.can_implement(arguments) != cutlass::Status::kSuccess){
      std::cout << "Invalid Problem Size: " << options.m << 'x' << options.n << 'x' << options.k << 'x' << options.l << std::endl;
      std::exit(1);
    }
    CUTLASS_CHECK(gemm_op.initialize(arguments, workspace.get()));
    CUTLASS_CHECK(gemm_op.run());
    compat::wait();

    if (options.verify != 0) {
      bool passed = verify(problem_size, options.alpha, options.beta);
      std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
      if (!passed) return cutlass::Status::kErrorInternal;
    } else {
      std::cout << "Disposition is skipped." << std::endl;
    }

    std::cout << "Problem Size(mnk): " << options.m << 'x' << options.n << 'x' << options.k << 'x' << options.l << std::endl;
    if (options.iterations > 0) {
      GPU_Clock timer;
      timer.start();
      for (int i = 0; i < options.iterations; ++i) gemm_op.run();
      compat::wait();
      float cute_time = timer.seconds() / options.iterations;
      double tflops = (2.0 * options.m * options.n * options.k * options.l) * 1e-12;
      printf("Cutlass GEMM Performance:     [%4.3f]TFlop/s  (%6.4f)ms\n", tflops / cute_time, cute_time*1000);
    }
    return cutlass::Status::kSuccess;
  }
};

int main(int argc, const char** argv) {
  Options options;
  options.parse(argc, argv);
  if (options.help) { options.print_usage(std::cout) << std::endl; return 0; }
  if (options.error) { std::cerr << "Aborting execution." << std::endl; return -1; }
  if (options.k % Q8_0_BLOCK_K != 0) {
    std::cerr << "k must be a multiple of " << Q8_0_BLOCK_K << " (Q8_0 block)" << std::endl;
    return -1;
  }

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

  using ElementAccumulator = float;
  using ElementComputeEpilogue = float;
  using ElementInputA = int8_t;   // Q8_0 weight (mainloop-B slot, see file header)
  using ElementInputB = half_t;   // activation (mainloop-A slot)
  using ElementOutput = half_t;

  using LayoutA = cutlass::layout::RowMajor;   // activation
  using LayoutB = cutlass::layout::RowMajor;   // weight -- RowMajor + non-transpose copy (see header)
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using ElementScale = half_t;
  using StrideScale = cute::Stride<_1, int64_t, int64_t>;

  using GmemTiledCopyA = XE_2D_U8x32x32_LD_N;   // weight (narrower, Q8_0)
  using GmemTiledCopyB = XE_2D_U16x16x32_LD_N;  // activation (wider, fp16) -- same atom q4k file uses

  // NOT Q4_K's B70-tuned TileShape/SGLayout -- that (64,512,32)/(1,32,1)
  // config was tuned around the U4x32x16_LD_T copy atom and produced a
  // copy-atom/MMA-fragment rank mismatch (`size<1>(B) == size<2>(C)`
  // static_assert) with XE_2D_U8x32x32_LD_N's 32-wide block. Using the
  // SAME TileShape/SGLayout as the stock, already-proven
  // 02_bmg_gemm_bf16_s8_bf16.cpp example instead (this is the config that
  // atom is validated against upstream) -- NOT independently re-swept for
  // performance.
  using TileShape = Shape<_256, _256, _32>;
  using TiledMma =
      typename TiledMMAHelper<MMA_Atom<XE_8x16x16_F32F16F16F32_TT>, Layout<TileShape>,
                                    Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>>::TiledMMA;
  constexpr int PipelineStages = 3;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopIntelXeXMX16Q4K<PipelineStages>;
  using EpilogueDispatchPolicy = cutlass::epilogue::IntelXeXMX16;

  using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<ElementAccumulator, ElementComputeEpilogue,
          ElementAccumulator, ElementAccumulator, cutlass::FloatRoundStyle::round_to_nearest>;
  using FusionCallBacks = cutlass::epilogue::fusion::FusionCallbacks<EpilogueDispatchPolicy, EpilogueOp, TileShape,
          decltype(tile_shape(TiledMma()))>;
  using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
          EpilogueDispatchPolicy, TileShape, ElementAccumulator,
          cutlass::gemm::TagToStrideC_t<LayoutC>, ElementOutput,
          cutlass::gemm::TagToStrideC_t<LayoutD>, FusionCallBacks,
          XE_2D_U32x8x16_LD_N, void, void, XE_2D_U16x8x16_ST_N, void, void>;

  using GemmAdapterBuilder = typename helpers::MixedGemmUniversalAdapterBuilder<Shape<int, int, int, int>, CollectiveEpilogue>;

  std::cout << "Setting B (weight) as narrower type -- Q8_0" << std::endl;
  using MixedBuilderQuant = helpers::MixedCollectiveMmaBuilder<GEMMDispatchPolicy, TileShape,
                                cutlass::gemm::TagToStrideA_t<LayoutA>,
                                cutlass::gemm::TagToStrideB_t<LayoutB>,
                                TiledMma, GmemTiledCopyB, GmemTiledCopyA>;
  std::cout << "Running in ConvertAndScale mode (Q8_0 has no zero-point)." << std::endl;
  using MainloopConvertAndScale = MixedBuilderQuant::template CollectiveMma<
        ElementInputB, cute::tuple<ElementInputA, ElementScale, StrideScale>>;
  using GemmConvertAndScale = GemmAdapterBuilder::template GemmUniversalAdapter<MainloopConvertAndScale>;
  CUTLASS_CHECK(ExampleRunner<GemmConvertAndScale>{}.run(options, hw_info));
}
