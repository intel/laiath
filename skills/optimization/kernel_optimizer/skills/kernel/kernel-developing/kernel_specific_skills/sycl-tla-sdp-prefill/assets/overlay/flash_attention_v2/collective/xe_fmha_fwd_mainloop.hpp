/***************************************************************************************************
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

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "fmha_fusion.hpp"

namespace cutlass::fmha {

template <int Stages> class XeDefault {};   // Default FMHA mainloop, P in registers.

};


#if defined(X_SPLIT) && X_SPLIT
// X_SPLIT (head dim 256): SIMD1 transposed SLM block messages, as ESIMD slm_block_load/store.
// 64 contiguous dwords <-> 4 GRFs (dword 16*r + lane in register r); addr = uniform SLM byte
// offset. The address is copied into a GRF-aligned temporary inside the asm: IGC may pack
// several scalar "rw.u" addresses into sub-registers (r4.1, ...), but a SIMD1 send reads
// sub-register 0, so without the copy every message after the first uses a wrong address.
namespace cutlass::fmha::collective::x_slm {
// 8 rows x 16 lanes of bf16 bits: element j occupies words [16j, 16j+16) of the 4 GRFs, i.e.
// the planar row-pair layout DPAS expects for 16-bit operands (no unpacking movs).
using V8h = cute::intel::vector_t<uint16_t, 8>;
using V2 = cute::intel::vector_t<uint32_t, 2>;
CUTLASS_DEVICE void load64h(uint32_t addr, V8h& v) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n.decl XA v_type=G type=ud num_elts=1 align=GRF\nmov (M1_NM, 1) XA(0,0)<1> %1(0,0)<0;1,0>\n"
               "lsc_load.slm (M1_NM, 1) %0:d32x64t flat[XA]:a32\n}\n" : "=rw"(v) : "rw.u"(addr));
#endif
}
CUTLASS_DEVICE void store64h(uint32_t addr, V8h const& v) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n.decl XA v_type=G type=ud num_elts=1 align=GRF\nmov (M1_NM, 1) XA(0,0)<1> %0(0,0)<0;1,0>\n"
               "lsc_store.slm (M1_NM, 1) flat[XA]:a32 %1:d32x64t\n}\n" :: "rw.u"(addr), "rw"(v));
#endif
}
CUTLASS_DEVICE void load32(uint32_t addr, V2& v) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n.decl XA v_type=G type=ud num_elts=1 align=GRF\nmov (M1_NM, 1) XA(0,0)<1> %1(0,0)<0;1,0>\n"
               "lsc_load.slm (M1_NM, 1) %0:d32x32t flat[XA]:a32\n}\n" : "=rw"(v) : "rw.u"(addr));
#endif
}
CUTLASS_DEVICE void store32(uint32_t addr, V2 const& v) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n.decl XA v_type=G type=ud num_elts=1 align=GRF\nmov (M1_NM, 1) XA(0,0)<1> %0(0,0)<0;1,0>\n"
               "lsc_store.slm (M1_NM, 1) flat[XA]:a32 %1:d32x32t\n}\n" :: "rw.u"(addr), "rw"(v));
#endif
}
}  // namespace cutlass::fmha::collective::x_slm
#endif

namespace cutlass::fmha::collective {

using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class DispatchPolicy_,
          bool CausalMask_,
          bool CachedKV_,
          bool PagedKV_,
          class TiledMMAQK_,          // Tiling for Q*K GEMM
          class TiledMMAPV_,          // Tiling for P*V GEMM
          int VTiles_,                // # of tiles in V dimension
          class TensorQ_,             // Global Q/K/V tensors
          class TensorK_,
          class TensorV_,
          class TensorK_cache_,
          class TensorV_cache_,
          class TiledCopyQ_ = void,   // Optional TiledCopy for loading Q
          class TiledCopyK_ = void,   // Optional TiledCopy for loading K
          class TiledCopyV_ = void,   // Optional TiledCopy for loading V
          class TiledCopyK_cache_ = void,
          class TiledCopyV_cache_ = void>   // Optional TiledCopy for loading V_cache
struct FMHAFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_, bool CachedKV_, bool PagedKV_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          class TiledCopyK_cache_, class TiledCopyV_cache_>
struct FMHAFwdMainloop<XeDefault<Stages>, CausalMask_, CachedKV_, PagedKV_,
                       TiledMMAQK_, TiledMMAPV_, VTiles_,
                       TensorQ_, TensorK_, TensorV_,
                       TensorK_cache_, TensorV_cache_,
                       TiledCopyQ_, TiledCopyK_, TiledCopyV_,
                       TiledCopyK_cache_, TiledCopyV_cache_> {
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;

  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_,_),0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_,_),0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_,_),0)));

  using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  using TiledCopyK = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV = conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  using TensorK_cache = TensorK_cache_;
  using TensorV_cache = TensorV_cache_;
  using TensorK_cache2D = decltype(TensorK_cache_{}(append<rank_v<TensorK_cache_>>(make_coord(_,_),0)));
  using TensorV_cache2D = decltype(TensorV_cache_{}(append<rank_v<TensorV_cache_>>(make_coord(_,_),0)));
  using TiledCopyK_cache = conditional_t<is_void_v<TiledCopyK_cache_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK_cache2D{})), TiledCopyK_cache_>;
  using TiledCopyV_cache = conditional_t<is_void_v<TiledCopyV_cache_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV_cache2D{})), TiledCopyV_cache_>;

  // TODO: static_asserts on TiledMMAPV here...

  //
  // Accumulator types
  //
  // FragS:    accumulator for Q*K MMA
  // FragO:    accumulator for P*V MMAs.
  //           Note: v mode may be split into multiple pieces
  //             to reduce register pressure.
  // Frag*Row types are reductions of the corresponding Frag* types
  //   over rows.
  //
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
                           make_identity_tensor(select<0,1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>;                          // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;     // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool CachedKV = CachedKV_;
  static constexpr bool PagedKV = PagedKV_;

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int const* num_pages_per_seq = nullptr;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
#if defined(X_SPLIT) && X_SPLIT
  // X_SPLIT = G: groups of G subgroups share Q rows (oneDNN micro_sdpa / ESIMD rev256 layout
  // for head dim 256). QK is split over KV (SG j of a group: 16-key column blocks j, j+G, ..),
  // PV over the head dim, so the fp32 O accumulator is rows x HEAD_DIM/G per SG. Per KV block
  // the group merges row block-maxima and exchanges P (bf16) through SLM; row sums stay per-SG
  // partial (identical rescale history) and are merged at the end. Q is staged once in SLM.
  static constexpr int kQSG = int(size<0>(SubgroupLayoutQK{}));     // row groups per WG
  static constexpr int kGroup = int(size<1>(SubgroupLayoutQK{}));   // SGs per row group
  static_assert(kGroup == X_SPLIT && int(size<2>(SubgroupLayoutQK{})) == 1, "X_SPLIT: SG layout (Q, G, 1)");
  static constexpr int kSGs = int(SGPerWG{});
  static constexpr int kTileQ = int(get<0>(TileShapeQK{}));
  static constexpr int kTileK = int(get<1>(TileShapeQK{}));
  // FragS = (8 rows, kMb row blocks, kOwnN 16-col blocks); PV's A fragment has the same
  // (lane = key column, values = rows) layout as the full-row S C-fragment.
  static constexpr int kMb = int(size<1>(FragS{}.shape()));
  static constexpr int kOwnN = int(size<2>(FragS{}.shape()));
  static constexpr int kNFull = kOwnN * kGroup;
  static constexpr int kRowN = int(decltype(size(FragSRow{}))::value);   // row values per lane
  static constexpr int kPVK = int(get<2>(TileShapePV{}));          // PV key chunk (P streamed from SLM)
  static constexpr int kPVChunks = kTileK / kPVK;
  static_assert(int(size<0>(FragS{}.shape())) == 8 && kRowN == 2, "X_SPLIT: 8-row DPAS atoms, 32 rows per SG");
  static_assert(kPVChunks * kPVK == kTileK && kPVK % 16 == 0, "X_SPLIT: KV tile must be a multiple of the PV chunk");
  // Q staged once per tile in MMA-A fragment order: [qsg][D step][8-element chunk] x 256 B.
  using FragQ = decltype(TiledMMAQK{}.get_slice(0).partition_sg_fragment_A(
                           make_identity_tensor(select<0,2>(TileShapeQK{}))));
  static constexpr int kQChunks = int(sizeof(FragQ)) / 16;          // 8 bf16 per lane each
  static constexpr int kDSteps = VTiles * int(get<1>(TileShapePV{})) / int(get<2>(TileShapeQK{}));
  // Single buffers: the max barrier of block K+1 orders every P read of block K before the
  // next P write, and the P barrier of block K orders every max read before the next write.
  struct SharedStorage {
    uint32_t bmax[kSGs][kRowN][intel::sg_size];                     // 128 B per SG
    uint32_t pw[kQSG][kNFull][kMb][4][intel::sg_size];              // 256 B per (n, m)
    ElementS bsum[kSGs][kRowN][intel::sg_size];
    alignas(64) uint32_t q[kQSG][kDSteps][kQChunks][64];
  };
  SharedStorage* shared_ = nullptr;
#else
  struct SharedStorage {};
#endif

  Params params;

  //
  // Methods
  //

#if defined(X_SPLIT) && X_SPLIT
  FMHAFwdMainloop(Params const& params_, SharedStorage& s) : params(params_), shared_(&s) {}
#else
  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}
#endif

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{val, args.ptr_page_table, args.page_size, args.num_pages_per_seq};
  }

  CUTLASS_HOST_DEVICE static
  bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_DEVICE
  int get_physical_k_tile(int K, int l_coord, int seq_len_kv_cache) {
    int next_page_logical_idx = K * get<1>(TileShapeQK{}) / params.page_size;
    // get<1>(TileShapeQK{}) usually smaller than page_size.
    // assuming page_size is multiple of get<1>(TileShapeQK{})
    int tiles_per_page = params.page_size / get<1>(TileShapeQK{});
    int batch_offset = params.num_pages_per_seq ? params.num_pages_per_seq[l_coord] : l_coord * (seq_len_kv_cache / params.page_size);

    return params.ptr_page_table[
          batch_offset +                  
          next_page_logical_idx] * tiles_per_page +            
          K % tiles_per_page; 
  }

  template <typename QVCoord>
  CUTLASS_DEVICE
  void
  operator()(TensorQ2D const& Q_2D,     // (q,d)
             TensorK2D const& K_2D,     // (k,d)
             TensorV2D const& V_2D,     // (d,k)
             FragA          & tArA,     // Output accumulator (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragARow       & tA_sum,   // Softmax row-wise sum accumulator
             QVCoord          blk_qv,   // WG tile indices: (Q,V)
             int              blk_k0,   // K block range: [K0,K1)
             int              blk_k1,
             int              total_blk, // Total # of K blocks
             int              thr_id,
             int              seq_len,
             int              seq_len_kv_cache,
             int              l_coord,
             int              full_tile_offset,
             int              discard_seq_coord,
            TensorK_cache2D const& K_cache_2D = TensorK_cache2D{},
            TensorV_cache2D const& V_cache_2D = TensorV_cache2D{}) {
    using namespace sycl::ext::oneapi::this_work_item;

    // Short dimension names:
    //    q = sequence len dimension for Q
    //    k = sequence len dimension for K
    //    d = head size dimension for K/Q
    //    v = head size dimension for V
    //   VV = MMA tile indices for V
    // Capital letters (Q, K, ...) refer to WG block indices.
    // Primed letters (q', k', ...) refer to atom block indices.

    auto tile_shape_v = make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape());             // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape());             // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape());             // (v,k)
    Tensor cK_cache = make_identity_tensor(K_cache_2D.shape()); // (k,d)
    Tensor cV_cache = make_identity_tensor(V_cache_2D.shape()); // (v,k)
    Tensor cP = make_identity_tensor(take<0,2>(TileShapeQK{})); // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ       = local_tile(cQ, TileShapeQK{}, append(blk_qv,_),             Step<_1,X,_1>{});   // (q,d,D)
    Tensor gK       = local_tile(cK, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV       = local_tile(cV, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    Tensor gK_cache       = local_tile(cK_cache, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV_cache       = local_tile(cV_cache, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_cache_split = local_tile(gV_cache, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};
    TiledCopyK_cache copy_k_cache{K_cache_2D};
    TiledCopyV_cache copy_v_cache{V_cache_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    /* Slice TiledCopy/TiledMMA operations down to to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_copy_k_cache = copy_k_cache.get_slice(thr_id);
    auto thr_copy_v_cache = copy_v_cache.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);                // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);                // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);          // (atom_val,v',k',VV,K)
    auto tKgK_cache = thr_copy_k_cache.partition_S(gK_cache);
    auto tVgV_cache = thr_copy_v_cache.partition_S(gV_cache_split);

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0));
    decltype(tQrQ) tQrQ_cached0;
    auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_,_,0));

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_,_,0,0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0));

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
#if defined(X_SPLIT) && X_SPLIT
    auto tArP = thr_mma_pv.partition_sg_fragment_A(make_identity_tensor(select<0,2>(TileShapePV{})));  // one PV key chunk
#else
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);
#endif

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));

    /* Create TiledCopy objects for prefetches */
    auto prefetch_q = make_block_2d_prefetch(copy_q);
    auto prefetch_k = make_block_2d_prefetch(copy_k);
    auto prefetch_v = make_block_2d_prefetch(copy_v);
    auto prefetch_k_cache = make_block_2d_prefetch(copy_k_cache);
    auto prefetch_v_cache = make_block_2d_prefetch(copy_v_cache);

    /* Partition global tensors for prefetch */
    auto pQgQ = prefetch_q.get_slice(thr_id).partition_S(gQ);
    auto pKgK = prefetch_k.get_slice(thr_id).partition_S(gK);
    auto pVgV = prefetch_v.get_slice(thr_id).partition_S(gV_split);
    auto pKgK_cache = prefetch_k_cache.get_slice(thr_id).partition_S(gK_cache);
    auto pVgV_cache = prefetch_v_cache.get_slice(thr_id).partition_S(gV_cache_split);

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    /* TODO: limit D prefetch for large head size, and reorder K prefetches */
    int kblocks_cache = ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{}));
    for (int D = 0; D < size<3>(pQgQ); D++) {
      prefetch(prefetch_q, pQgQ(_,_,_,D));
    }
#if !(defined(X_SPLIT) && X_SPLIT)
    copy(copy_q, tQgQ(_,_,_,0), tQrQ_cached0);
#endif
    for (int D = 0; D < size<4>(pKgK); D++) {
      CUTLASS_PRAGMA_UNROLL
      for (int K = 0; K < Stages; K++) {
        if (K < kblocks_cache) {
          if constexpr (PagedKV) {
            int physical_K_tile = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
            prefetch(prefetch_k_cache, pKgK_cache(_,_,_,physical_K_tile,D));
          } else {
            prefetch(prefetch_k_cache, pKgK_cache(_,_,_,K,D));
          }
        } else {
          prefetch(prefetch_k, pKgK(_,_,_,K - kblocks_cache,D));
        }
      }
    }
    if (blk_k0 == 0) {
      clear(tArA);
      fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
      clear(tA_sum);
    }

    /* Check if */
    bool check_remainder_k = (seq_len % get<1>(TileShapeQK{}) != 0);

#if defined(X_SPLIT) && X_SPLIT
    static_assert(!CachedKV, "X_SPLIT: non-cached KV only (paged/cached: adjust K/V addressing)");
    // sub-group id from the SG builtin so IGC treats it (and the SLM addresses) as uniform
    const int x_sg = int(get_sub_group().get_group_linear_id());
    const int x_lane = int(get_sub_group().get_local_linear_id());
    const int x_qsg = x_sg % kQSG;                        // row group (shared by the G SGs)
    const int x_j = x_sg / kQSG;                          // KV slice (QK) / head-dim slice (PV)
    const uint32_t x_pw_base = cast_smem_ptr_to_uint(&shared_->pw[x_qsg][0][0][0][0]);
    const uint32_t x_bmax_base = cast_smem_ptr_to_uint(&shared_->bmax[0][0][0]);
    const uint32_t x_q_base = cast_smem_ptr_to_uint(&shared_->q[x_qsg][0][0][0]);
    static_assert(is_same_v<decltype(tSrQ), FragQ>, "X_SPLIT: Q fragment type");

    /* Stage the WG's Q tile in SLM, in MMA-A fragment order (SG j stages D steps j, j+G, ..) */
    for (int D = x_j; D < kDSteps; D += kGroup) {
      copy(copy_q, tQgQ(_,_,_,D), tQrQ);
      reorder(tQrQ, tSrQ);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kQChunks; j++)
        x_slm::store64h(x_q_base + (D * kQChunks + j) * 256, *reinterpret_cast<x_slm::V8h*>(&tSrQ(8 * j)));
    }
    sycl::group_barrier(get_work_group<3>());

    /* S += Q K^T over D steps [d0, d1): Q from SLM, K from global, K prefetched one step
       ahead (into the next block past the last step) */
    auto qk_steps = [&](FragS& S, int Kb, auto d0, auto d1) {
      CUTLASS_PRAGMA_UNROLL
      for (int D = decltype(d0)::value; D < decltype(d1)::value; D++) {
        if (D + 1 < kDSteps) prefetch(prefetch_k, pKgK(_,_,_,Kb,D + 1));
        else prefetch(prefetch_k, pKgK(_,_,_,Kb + 1,D + 1 - kDSteps));
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kQChunks; j++)
          x_slm::load64h(x_q_base + (D * kQChunks + j) * 256, *reinterpret_cast<x_slm::V8h*>(&tSrQ(8 * j)));
        copy(copy_k, tKgK(_,_,_,Kb,D), tKrK);
        reorder(tKrK, tSrK);
        cute::gemm(mma_qk, tSrQ, tSrK, S);
      }
    };
    // FragS element i = v + 8*(m + kMb*t): row = v + 8m of this SG's contiguous rows,
    // col = lane + 16*(j + G*t) of the KV tile. Plain index math (identity-tensor coordinates
    // get hoisted by IGC and cost ~30 GRFs).
    const int x_row0 = get<0>(blk_qv) * kTileQ + x_qsg * (8 * kMb);
    auto mask = [&](FragS& S, int Kb) {
      const bool diag = CausalMask && (Kb >= total_blk - kTileQ / kTileK);
      const bool rem = check_remainder_k && Kb == total_blk - 1;
      if (diag || rem) {
        CUTLASS_PRAGMA_UNROLL
        for (int t = 0; t < kOwnN; t++) {
          const int col = Kb * kTileK + x_lane + 16 * (x_j + kGroup * t);
          CUTLASS_PRAGMA_UNROLL
          for (int m = 0; m < kMb; m++)
            CUTLASS_PRAGMA_UNROLL
            for (int v = 0; v < 8; v++) {
              const int row = x_row0 + v + 8 * m;
              bool masked = col >= seq_len;
              if constexpr (CausalMask)
                masked = masked || (col - seq_len_kv_cache - full_tile_offset > row - discard_seq_coord);
              if (masked) S(v + 8 * (m + kMb * t)) = ElementS(-INFINITY);
            }
        }
      }
    };
    /* One KV block, software-pipelined across blocks: the Q*K MMAs of block K+1 are issued
       between the split-barrier arrive/wait pairs of block K's max and P exchanges, so XMX
       stays busy while the workgroup synchronizes. */
    constexpr int kDH = kDSteps / 2;
    auto body = [&](FragS& Sc, FragS& Sn, int Kb) {
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++)
        prefetch(prefetch_v, pVgV(_,_,_,VV,Kb * kPVChunks));
      const bool has_next = Kb + 1 < blk_k1;
      mask(Sc, Kb);
      /* (1) local row max -> SLM, arrive */
      auto tS_bmax = reduce<1>(Sc, sycl::maximum{});
      {
        x_slm::V2 bm;
        bm[0] = sycl::bit_cast<uint32_t>(tS_bmax(0)); bm[1] = sycl::bit_cast<uint32_t>(tS_bmax(1));
        x_slm::store32(x_bmax_base + x_sg * 128, bm);
      }
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      /* (2) first half of the next block's Q*K */
      if (has_next) { clear(Sn); qk_steps(Sn, Kb + 1, Int<0>{}, Int<kDH>{}); }
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      /* (3) group-merged max, exp, P (bf16) -> SLM, arrive */
      {
        x_slm::V2 bm;
        ElementS m0 = ElementS(-INFINITY), m1 = ElementS(-INFINITY);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kGroup; j++) {
          x_slm::load32(x_bmax_base + (x_qsg + j * kQSG) * 128, bm);
          m0 = sycl::max(m0, sycl::bit_cast<ElementS>(bm[0]));
          m1 = sycl::max(m1, sycl::bit_cast<ElementS>(bm[1]));
        }
        tS_bmax(0) = m0; tS_bmax(1) = m1;
      }
      bool needs_rescale;
      auto rescale = softmax_finish(Kb == blk_k0, Sc, tA_max, tA_sum, needs_rescale, tS_bmax);
      CUTLASS_PRAGMA_UNROLL
      for (int t = 0; t < kOwnN; t++)
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < kMb; m++) {
          x_slm::V8h pk;
          CUTLASS_PRAGMA_UNROLL
          for (int v = 0; v < 8; v++)
            pk[v] = sycl::bit_cast<uint16_t>(cutlass::bfloat16_t(Sc(v + 8 * (m + kMb * t))));
          x_slm::store64h(x_pw_base + ((x_j + kGroup * t) * kMb + m) * 256, pk);
        }
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      /* (4) second half of the next block's Q*K */
      if (has_next) qk_steps(Sn, Kb + 1, Int<kDH>{}, Int<kDSteps>{});
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      /* (5) O += P V over key chunks: P chunk from SLM straight into tArP, V from global
         (prefetched one chunk ahead); fp32 accumulate, rescale fused into the first chunk */
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < kPVChunks; c++) {
        if (c + 1 < kPVChunks) {
          CUTLASS_PRAGMA_UNROLL
          for (int VV = 0; VV < VTiles; VV++)
            prefetch(prefetch_v, pVgV(_,_,_,VV,Kb * kPVChunks + c + 1));
        }
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < kPVK / 16; n++)
          CUTLASS_PRAGMA_UNROLL
          for (int m = 0; m < kMb; m++)
            x_slm::load64h(x_pw_base + ((c * (kPVK / 16) + n) * kMb + m) * 256,
                           *reinterpret_cast<x_slm::V8h*>(&tArP(8 * (m + kMb * n))));
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          copy(copy_v, tVgV(_,_,_,VV,Kb * kPVChunks + c), tVrV);
          reorder(tVrV, tArV);
          if (c == 0 && needs_rescale) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tArA.size() / VTiles; i++)
              tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }
      }
    };
    FragS tS0, tS1;
    clear(tS0);
    qk_steps(tS0, blk_k0, Int<0>{}, Int<kDSteps>{});
    for (int K = blk_k0; K < blk_k1; K += 2) {        // unrolled by 2: S buffers stay in registers
      body(tS0, tS1, K);
      if (K + 1 < blk_k1) body(tS1, tS0, K + 1);
    }

    /* merge the per-SG partial row sums of the group */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kRowN; i++) shared_->bsum[x_sg][i][x_lane] = tA_sum(i);
    sycl::group_barrier(get_work_group<3>());
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kRowN; i++) {
      ElementS t = 0;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kGroup; j++) t += shared_->bsum[x_qsg + j * kQSG][i][x_lane];
      tA_sum(i) = t;
    }
#else
    /* Main loop body */
    auto mainloop_body = [&](auto cached_k, auto may_mask, int K,
                            auto& copy_k_cur, auto& copy_v_cur,
                            auto& prefetch_v_cur, auto& tKgK_cur,
                            auto& tVgV_cur, auto& pVgV_cur) {
      /* Split barrier to keep threads together */
      barrier_arrive(ScopeWorkgroup);
      constexpr bool is_cache = decltype(cached_k)::value;

      int k_idx;
      if constexpr (is_cache) {
        k_idx = K;
        if constexpr (PagedKV) {
          k_idx = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
        }
      } else {
        k_idx = K - kblocks_cache;
      }

      /* Start V fetch before Q*K so its latency overlaps GEMM 1. */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        prefetch(prefetch_v_cur, pVgV_cur(_,_,_,VV,k_idx));
      }

      /* GEMM 1: S = K * Q */
      clear(tSrS);
#if defined(X_D_UNROLL) && X_D_UNROLL
      // Compile-time head-dim step count (head_size_qk == VTiles * V_TILE, checked by the host
      // wrapper) so IGC fully unrolls GEMM1. X_D_UNROLL=2 restricts it to the causal instantiation.
      constexpr bool x_unroll_d = (X_D_UNROLL == 1) || CausalMask;
      constexpr int x_dsteps_ct = VTiles * int(get<1>(TileShapePV{})) / int(get<2>(TileShapeQK{}));
      const int x_dsteps = x_unroll_d ? x_dsteps_ct : int(size<4>(tKgK));
#else
      const int x_dsteps = size<4>(tKgK);
#endif
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < x_dsteps; D++) {
        if (D == 0) {
          reorder(tQrQ_cached0, tSrQ);
        } else {
          copy(copy_q, tQgQ(_,_,_,D), tQrQ);
          reorder(tQrQ, tSrQ);
        }
        copy(copy_k_cur, tKgK_cur(_,_,_,k_idx,D), tKrK);
        reorder(tKrK, tSrK);

        cute::gemm(mma_qk, tSrQ, tSrK, tSrS);
      }

      /* Causal masking - only in non-cache mode */
      if constexpr (!is_cache && CausalMask && decltype(may_mask)::value) {
#if defined(X_CAUSAL_WG_UNIFORM) && X_CAUSAL_WG_UNIFORM
        // diagonal may span the last Q_TILE/KV_TILE blocks for the WG's first subgroups
        if (K >= total_blk - get<0>(TileShapeQK{}) / get<1>(TileShapeQK{})) {
#else
        if (K == total_blk - 1) {
#endif
          // Need to get global col and row indices to mask the elements
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            int col_idx = get<1>(cS_thread(i));
            if (col_idx - seq_len_kv_cache - full_tile_offset > row_idx - discard_seq_coord) {
              tSrS(i) = ElementS(-INFINITY);
            }
          }
        }
      }
      /* k masking for remainder tiles */
      if constexpr (!is_cache && decltype(may_mask)::value) {
        if (check_remainder_k && K == total_blk - 1) {
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(
              cPgP, take<0,2>(TileShapeQK{}),
              make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            int col_idx = get<1>(cS_thread(i));
            if (col_idx >= seq_len) {
              tSrS(i) = ElementS(-INFINITY);
            }
          }
        }
      }

      /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
      bool h3_subgroup_needs_rescale;
      auto rescale = softmax(
          K == blk_k0, tSrS, tA_max, tA_sum,
          h3_subgroup_needs_rescale);
      reorder(tSrS, tArP);

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        copy(copy_v_cur, tVgV_cur(_,_,_,VV,k_idx), tVrV);
        reorder(tVrV, tArV);
        if (h3_subgroup_needs_rescale) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size() / VTiles; i++)
            tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
        }

        cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
      }

      /* K prefetch */
      int K_next = K + Stages;
      for (int D = 0; D < size<4>(pKgK); D++) {
        if constexpr (is_cache) {
          bool is_cache_next = K_next < kblocks_cache;
          int physical_K_next = K_next;
          if constexpr (PagedKV) {
            if (is_cache_next) {
              physical_K_next = get_physical_k_tile(K_next, l_coord, seq_len_kv_cache);
            }
          }
          if (is_cache_next) {
            prefetch(prefetch_k_cache, pKgK_cache(_,_,_,physical_K_next,D));
          } else {
            prefetch(prefetch_k, pKgK(_,_,_,K_next-kblocks_cache,D));
          }
        } else {
          prefetch(prefetch_k, pKgK(_,_,_,K_next-kblocks_cache,D));
        }
      }
      barrier_wait(ScopeWorkgroup);
    };

    /* Main loop, blocked in k. */
    if constexpr (CachedKV) {
      for (int K = blk_k0; K < kblocks_cache; K++) {
        mainloop_body(std::bool_constant<true>{}, std::bool_constant<true>{}, K,
                      copy_k_cache, copy_v_cache,
                      prefetch_v_cache, tKgK_cache,
                      tVgV_cache, pVgV_cache);
      }
    }

    for (int K = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache); K < blk_k1; K++) {
      mainloop_body(std::bool_constant<false>{}, std::bool_constant<true>{}, K,
                    copy_k, copy_v,
                    prefetch_v, tKgK,
                    tVgV, pVgV);
    }
#endif  // X_SPLIT
  }

#if defined(X_SPLIT) && X_SPLIT
  // Blocked softmax step given the (group-merged) row block maxima.
  CUTLASS_DEVICE
  FragSRow
  softmax_finish(bool first_block, FragS& tS, FragSRow& tS_max, FragSRow& tS_sum,
                 bool& subgroup_needs_rescale, FragSRow const& tS_bmax) {
    FragSRow rescale;
    bool local_max_unchanged = true;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      ElementS new_max = sycl::max(tS_max(i), params.scale * tS_bmax(i));
      rescale(i) = tS_max(i) - new_max;
      local_max_unchanged = local_max_unchanged && (rescale(i) == ElementS(0));
      tS_max(i) = new_max;
    }
    bool subgroup_max_unchanged = sycl::all_of_group(
        sycl::ext::oneapi::this_work_item::get_sub_group(), local_max_unchanged);
    subgroup_needs_rescale = !first_block && !subgroup_max_unchanged;
    if (subgroup_needs_rescale) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rescale.size(); i++) rescale(i) = sycl::native::exp2(rescale(i));
    } else {
      fill(rescale, ElementS(1));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = sycl::native::exp2(params.scale * tS(i) - broadcast<0>(tS_max, tS, i));
    if (subgroup_needs_rescale) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tS_sum.size(); i++) tS_sum(i) *= rescale(i);
    }
    auto tS_bsum = reduce<1>(tS, sycl::plus<void>{});
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_sum.size(); i++) tS_sum(i) += tS_bsum(i);
    return rescale;
  }
#endif

  // Single step of blocked softmax.
  CUTLASS_DEVICE
  FragSRow
  softmax(bool       first_block,             // First softmax block?
          FragS    & tS,                      // Softmax src/dst block
          FragSRow & tS_max,                  // Row-wise max accumulator
          FragSRow & tS_sum,                  // Row-wise sum accumulator
          bool     & subgroup_needs_rescale) {
    /* Compute row-wise maxima for this block */
    auto tS_bmax = reduce<1>(tS, sycl::maximum{});

    FragSRow rescale;
    bool local_max_unchanged = true;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      ElementS new_max = sycl::max(tS_max(i), params.scale * tS_bmax(i));
      rescale(i) = tS_max(i) - new_max;
      local_max_unchanged =
          local_max_unchanged && (rescale(i) == ElementS(0));
      tS_max(i) = new_max;
    }
    bool subgroup_max_unchanged = sycl::all_of_group(
        sycl::ext::oneapi::this_work_item::get_sub_group(),
        local_max_unchanged);
    subgroup_needs_rescale = !first_block && !subgroup_max_unchanged;
    if (subgroup_needs_rescale) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rescale.size(); i++)
        rescale(i) = sycl::native::exp2(rescale(i));
    } else {
      fill(rescale, ElementS(1));
    }

    /* Scale S and subtract maxima, then exponentiate */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = sycl::native::exp2(params.scale * tS(i) - broadcast<0>(tS_max, tS, i));

    /* Rescale existing S sums */
    if (subgroup_needs_rescale) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tS_sum.size(); i++) {
        tS_sum(i) *= rescale(i);
      }
    }

    /* Update sums */
    auto tS_bsum = reduce<1>(tS, sycl::plus<void>{});
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_sum.size(); i++)
      tS_sum(i) += tS_bsum(i);

    return rescale;
  }
};


template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE
constexpr auto
get_sg_layout_pv(SGLayoutQK const&)
{
  return make_layout(
    get<0>(SGLayoutQK{}),
    Layout<_1, _0>{},
    get<1>(SGLayoutQK{})
  );
}

// Get a P*V TiledMMA given K*Q tile size and SG configuration, for mainloops
//   not supporting S data interchange among subgroups (e.g. XeDefault).
template <typename MMAOp,
          typename WGTileQK,
          typename SGLayoutQK,
          typename TileV>
CUTLASS_HOST_DEVICE
constexpr auto
get_tiled_mma_pv(MMAOp const&, WGTileQK const& wg_tile_qk, SGLayoutQK const& sg_layout_qk, TileV const&) {
  using TileQ = decltype(get<0>(wg_tile_qk));
  using TileK = decltype(get<1>(wg_tile_qk));

  using WGTilePV = Shape<TileQ, TileV, TileK>;
  using SGLayoutPV = decltype(get_sg_layout_pv(sg_layout_qk));

  static_assert(size(SGLayoutPV{}) == size(SGLayoutQK{}),
                "Q*K cannot be parallelized in the head size dimension");

  return TiledMMAHelper<MMAOp, WGTilePV, SGLayoutPV>{};
}

} // namespace cutlass::fmha::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
