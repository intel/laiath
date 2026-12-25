// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// sycl-tla prefill SDP (FlashAttention-v2 forward) torch op, derived from llm-scaler
// omni_xpu_kernel/cute/cute_fmha_torch.cpp (MiniMax-H3 route). Adds: causal with its own
// tile config + heaviest-first-within-head tile order, head_dim 256 configs, Lq != Lkv,
// and a device-guarded queue lookup (the original binds to the *current* device's stream).
// O (PV) accumulates in fp32: an fp16 O accumulator fails near-uniform attention at long L.
// One config per build (-DX_* macros); op = torch.ops.<X_NS>.sdp(q, k, v, causal).
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cmath>
#include <limits>

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/device_kernel.h"
#include "cute/util/compat.hpp"

// ---- config (defaults = best measured D128 config on B70; D256: see SKILL.md) ----
#ifndef X_NS
#error "define X_NS"
#endif
#ifndef X_HEAD_DIM
#define X_HEAD_DIM 128
#endif
#ifndef X_Q_TILE
#define X_Q_TILE 256        // rows per work-group
#endif
#ifndef X_SG_Q
#define X_SG_Q 16           // subgroups per work-group; rows/SG = X_Q_TILE / X_SG_Q
#endif
#ifndef X_KV_TILE
#define X_KV_TILE 32
#endif
#ifndef X_V_TILE
#define X_V_TILE 32
#endif
#ifndef X_MMA_K
#define X_MMA_K 32          // non-causal instantiation
#endif
#ifndef X_STAGES
#define X_STAGES 2          // non-causal instantiation
#endif
#ifndef X_C_MMA_K
#define X_C_MMA_K 16        // causal instantiation
#endif
#ifndef X_C_STAGES
#define X_C_STAGES 1        // causal instantiation
#endif
#ifndef X_CAUSAL_ORDER
#define X_CAUSAL_ORDER 1    // 1 = heaviest-first within each head (recommended), 0 = omni default order
#endif
// Overlay switches (read by the patched headers):
#ifndef X_D_UNROLL
#define X_D_UNROLL 2        // 2 = compile-time head-dim steps in the causal instantiation only
#endif
#ifndef X_CAUSAL_WG_UNIFORM
#define X_CAUSAL_WG_UNIFORM 1  // causal KV bound uniform across the WG's subgroups
#endif
#ifndef X_SPLIT
#define X_SPLIT 0           // G >= 2: groups of G SGs share rows (QK split over KV, PV over head
#endif                      //   dim, P/max exchanged via SLM, Q in SLM) -- the D256 path
#ifndef X_PV_K
#define X_PV_K X_KV_TILE    // PV key chunk (X_SPLIT: P streamed from SLM per chunk)
#endif

#include "flash_attention_v2/collective/fmha_fusion.hpp"
#include "flash_attention_v2/collective/xe_fmha_fwd_mainloop.hpp"
#include "flash_attention_v2/collective/xe_fmha_fwd_epilogue.hpp"
#include "flash_attention_v2/kernel/xe_fmha_fwd_kernel.hpp"
#include "flash_attention_v2/kernel/xe_tile_scheduler.hpp"

using namespace cute;

namespace {

// Causal tiles have length ~ blk_q, so omni's default order (head-major, Q ascending) leaves
// every head's longest tiles for the last wave. Reversing Q within each head (heads still in
// order) keeps concurrent WGs on one head (K/V cache reuse) and puts short tiles in the tail.
struct XeFMHARevQTileScheduler {
  struct Params {
    dim3 grid;
    cutlass::FastDivmod divmod_num_heads;
  };
  bool valid_ = true;
  Params params;
  CUTLASS_DEVICE XeFMHARevQTileScheduler(Params const& p) : params(p) {}
  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(ProblemShape const& shape, cutlass::KernelHardwareInfo,
                                        TileShape const& tile_shape) {
    dim3 grid(size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),
              size(ceil_div(shape.seq_len_qo, get<0>(tile_shape))),
              size(shape.batch * shape.num_heads_q));
    return Params{grid, {shape.num_heads_q}};
  }
  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& p) { return p.grid; }
  CUTLASS_DEVICE bool is_valid() { return valid_; }
  CUTLASS_DEVICE auto get_block_coord() {
    int idx_b = BlockIdxZ();
    int head;
    params.divmod_num_heads(idx_b, head, idx_b);
    return make_coord(int(GridDimY()) - 1 - int(BlockIdxY()), int(BlockIdxX()), head, idx_b);
  }
  CUTLASS_DEVICE XeFMHARevQTileScheduler& operator++() { valid_ = false; return *this; }
};

template <typename Kernel, int GrfSize>
class CuteH3xKernelTag {};

// Submits on the queue passed in (a golden-ULT slot must pass the framework's q).
template <typename Kernel, int GrfSize>
static void launch(typename Kernel::Params params, sycl::queue& q) {
  compat::dim3 const block = Kernel::get_block_shape();
  compat::dim3 const grid = Kernel::get_grid_shape(params);
  int smem_size = Kernel::SharedStorageSize;
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  compat::experimental::launch_properties launch_props{syclex::work_group_scratch_size(smem_size)};
  compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<cute::intel::sg_size>, intelex::grf_size<GrfSize>};
  compat::experimental::launch_policy policy{compat::dim3(grid.x, grid.y, grid.z),
                                             compat::dim3(block.x, block.y, block.z),
                                             launch_props, kernel_props};
  syclex::launch_config config(policy.get_range(), policy.get_launch_properties());
  auto cgf = [&](::sycl::handler& cgh) {
    auto KernelFunctor =
        compat::experimental::detail::build_kernel_functor<cutlass::device_kernel<Kernel>>(cgh, policy, params);
    syclex::detail::LaunchConfigAccess<sycl::nd_range<3>, decltype(policy.get_launch_properties())>
        ConfigAccess(config);
    cgh.parallel_for<CuteH3xKernelTag<Kernel, GrfSize>>(
        ConfigAccess.getRange(), ConfigAccess.getProperties(), KernelFunctor);
  };
  q.submit(cgf);
}

template <typename Element, bool Causal, int MmaK, int Stages, typename Scheduler>
struct TileKernel {
  static constexpr int HeadDim = X_HEAD_DIM;
  using ShapeQK = Shape<Int<X_Q_TILE>, Int<X_KV_TILE>, Int<MmaK>>;
  using ShapePV = Shape<Int<X_Q_TILE>, Int<X_V_TILE>, Int<X_PV_K>>;
  using ShapeOutput = Shape<Int<X_Q_TILE>, Int<HeadDim>>;
#if X_SPLIT
  static_assert(X_CAUSAL_WG_UNIFORM, "X_SPLIT needs uniform KV trip counts across the WG");
  using SubgroupLayoutQK = Layout<Shape<Int<X_SG_Q / X_SPLIT>, Int<X_SPLIT>, _1>>;   // (Q, KV, D); X_SG_Q = SGs per WG
#else
  using SubgroupLayoutQK = Layout<Shape<Int<X_SG_Q>, _1, _1>>;
#endif

  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;

  static constexpr int SGTileQ = get<0>(shape_div(ShapeQK{}, shape(SubgroupLayoutQK{})))();
  using MMAOperation = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, Element>;   // fp32 accumulate
#if X_SPLIT
  using SubgroupLayoutPV = Layout<Shape<Int<X_SG_Q / X_SPLIT>, Int<X_SPLIT>, _1>>;   // (Q, V, KV)
#else
  using SubgroupLayoutPV = decltype(cutlass::fmha::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
#endif
  using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;
  static constexpr int VTiles = HeadDim / X_V_TILE;

  using TensorQ = decltype(make_tensor(make_gmem_ptr((Element*)nullptr), make_layout(repeat<rank_v<StrideQ>>(1), StrideQ{})));
  using TensorK = decltype(make_tensor(make_gmem_ptr((Element*)nullptr), make_layout(repeat<rank_v<StrideK>>(1), StrideK{})));
  using TensorV = decltype(make_tensor(make_gmem_ptr((Element*)nullptr), make_layout(repeat<rank_v<StrideV>>(1), StrideV{})));
  using TensorO = decltype(make_tensor(make_gmem_ptr((Element*)nullptr), make_layout(repeat<rank_v<StrideO>>(1), StrideO{})));

  using CollectiveMainloop = cutlass::fmha::collective::FMHAFwdMainloop<
      cutlass::fmha::XeDefault<Stages>, Causal, /*CachedKV=*/false, /*PagedKV=*/false,
      TiledMMAQK, TiledMMAPV, VTiles, TensorQ, TensorK, TensorV, TensorK, TensorV,
      void, void, void, void, void>;
  using CollectiveEpilogue = cutlass::fmha::collective::FMHAFwdEpilogue<CollectiveMainloop, ShapeOutput, TensorO, void>;
  using Kernel = cutlass::fmha::kernel::XeFMHAFwdKernel<
      cutlass::fmha::kernel::FMHAProblemShape<false>, CollectiveMainloop, CollectiveEpilogue, Scheduler>;
};

template <typename KT, typename Element>
void run(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o) {
  using K = typename KT::Kernel;
  const int H = q.size(2), L = q.size(1), D = q.size(3), Lkv = k.size(1);
  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = q.device().index();
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

  cutlass::fmha::kernel::FMHAProblemShape<false> shape;
  shape.batch = 1;
  shape.num_heads_q = H;
  shape.num_heads_kv = H;
  shape.seq_len_qo = L;
  shape.seq_len_kv = Lkv;   // Lq != Lkv: causal is bottom-right aligned (kernel's full_tile_offset)
  shape.seq_len_kv_cache = 0;
  shape.head_size_qk = D;
  shape.head_size_vo = D;

  // Contiguous BLHD. Logical modes: Q/K/O = (seq, dim, head, batch), V = (dim, seq, head, batch).
  const int HD = H * D, LHD = L * H * D, LkvHD = Lkv * H * D;
  typename KT::StrideQ sQ = make_stride(HD, _1{}, D, LHD);
  typename KT::StrideK sK = make_stride(HD, _1{}, D, LkvHD);
  typename KT::StrideV sV = make_stride(_1{}, HD, D, LkvHD);
  typename KT::StrideO sO = make_stride(HD, _1{}, D, LHD);
  using E = Element;
  typename K::Arguments args{
      {shape, (const E*)q.data_ptr(), sQ, (const E*)k.data_ptr(), sK, (const E*)v.data_ptr(), sV,
       (E*)o.data_ptr(), sO, nullptr, sK, nullptr, sV},
      {1.0f / std::sqrt((float)D), nullptr, 0, nullptr},
      {},
      hw_info};
  TORCH_CHECK(K::can_implement(args), "cute_h3x: can_implement failed");
  auto ws = at::empty({(long)K::get_workspace_size(args) + 1}, q.options().dtype(at::kByte));
  K::initialize_workspace(args, ws.data_ptr());
  auto params = K::to_underlying_arguments(args, ws.data_ptr());
  // Queue of the tensors' device, NOT the current device's (see SKILL.md §4).
  auto& queue = c10::xpu::getCurrentXPUStream(q.device().index()).queue();
  launch<K, 256>(params, queue);
}

using BF16 = cutlass::bfloat16_t;
using CausalSched = std::conditional_t<X_CAUSAL_ORDER == 1, XeFMHARevQTileScheduler,
                                       cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>;
using KNonCausal = TileKernel<BF16, false, X_MMA_K, X_STAGES, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>;
using KCausal = TileKernel<BF16, true, X_C_MMA_K, X_C_STAGES, CausalSched>;

at::Tensor sdp(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal) {
  TORCH_CHECK(q.dim() == 4 && q.size(0) == 1, "cute_h3x: expect [1,L,H,D] (B==1)");
  TORCH_CHECK(k.sizes() == v.sizes() && k.size(0) == q.size(0) && k.size(2) == q.size(2) && k.size(3) == q.size(3),
              "cute_h3x: K/V must match Q in B/H/D (H_q==H_kv); L_kv may differ from L_q");
  TORCH_CHECK(q.size(3) == X_HEAD_DIM, "cute_h3x: head_dim must be ", X_HEAD_DIM, " for this build");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
              v.scalar_type() == at::kBFloat16, "cute_h3x: BF16 only");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "cute_h3x: contiguous BLHD only");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device(), "cute_h3x: same device");
  TORCH_CHECK((int64_t)q.numel() <= std::numeric_limits<int>::max() && (int64_t)k.numel() <= std::numeric_limits<int>::max(),
              "cute_h3x: int32 index range");
  c10::DeviceGuard guard(q.device());
  at::Tensor o = at::empty_like(q);
  if (causal)
    run<KCausal, BF16>(q, k, v, o);
  else
    run<KNonCausal, BF16>(q, k, v, o);
  return o;
}

}  // namespace

#define X_LIB_(NS)                                                        \
  TORCH_LIBRARY(NS, m) { m.def("sdp(Tensor q, Tensor k, Tensor v, bool causal) -> Tensor"); } \
  TORCH_LIBRARY_IMPL(NS, XPU, m) { m.impl("sdp", &sdp); }
#define X_LIB(NS) X_LIB_(NS)
X_LIB(X_NS)
