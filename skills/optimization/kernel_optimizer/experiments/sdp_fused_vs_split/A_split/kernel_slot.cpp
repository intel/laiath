// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// kernel_slot.cpp — sdp_decode_paged_2phase candidate (Design Loop node 1)
// ============================================================================
// Split-K two-phase paged decode (q=1, no DPAS), per DESIGN_RESULT.pattern:
//   phase0 : QK^T + per-page softmax — each item owns (kv_head, physical page)
//            and all 8 query heads of that KV head (GQA 16:2), so K is read
//            exactly once per KV head. One block_table lookup per page-item;
//            affine offsets inside the page. Writes per-page-softmax weights
//            (fp32, 4 MB — bf16 storage was measured to fail the 0.05 gate at
//            max_rel_err ~0.19 from weight rounding through the 64K-token PV
//            sum) plus per-page (m, l) partials.
//   phase1 : PV merge — each item owns (kv_head, 16-page group, 1 of 4 d-
//            slices) and all 8 query heads, so V is read exactly once per KV
//            head. Per-group online-softmax combine (m_g, l_g, scaled acc),
//            flash-decoding style, done inside the item before its group
//            partial is written (tiny 1 MB partial buffer).
//   phase2 : finalize — 64 items fold the 64 group partials per query head
//            into the global softmax (m, l), normalize, convert to bf16.
// The golden ULT is phase-transparent: intermediates live in the
// kernel_slot_alloc/free_intermediates hooks; the framework times
// kernel_slot_run as a whole.
//
// Register budget (std GRF = 8 KB/thread on this platform; the frozen golden
// build uses grf=std): phase 0 peak ~ q(4 KB bf16, 8 heads) + scores(2 KB)
// + k row (0.5 KB); phase 1 peak ~ acc(2 KB) + wf(2 KB) + v row(0.25 KB) +
// partials(1 KB). The 8x256 fp32 accumulator the doubleGRF-style design would
// need is replaced by the d-slice split (4 items per page, V byte read by
// exactly one item), keeping everything inside the 8 KB budget with no SLM.
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "ult_config.h"

using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;

using bf16 = sycl::ext::oneapi::bfloat16;

// ---- problem constants (from the Input Contract) ---------------------------
constexpr int32_t HQ = 16;          // query heads
constexpr int32_t HKV = 2;          // KV heads
constexpr int32_t HD = 256;         // head dim
constexpr int32_t GQA = HQ / HKV;   // 8 query heads per KV head
constexpr int32_t PAGE_TOK = 64;    // tokens per physical page (page_size)
constexpr int32_t N_PAGES = 1024;   // physical pages in the KV cache
constexpr int32_t CTX = N_PAGES * PAGE_TOK;        // 65536 max context tokens
constexpr int32_t D_SLICE = 64;     // phase-1 d-slice width (4 slices of HD)
constexpr int32_t N_DSLICE = HD / D_SLICE;
constexpr int32_t PAGES_PER_GROUP = 16;            // phase-1 pages per item
constexpr int32_t N_GROUPS = N_PAGES / PAGES_PER_GROUP;  // 64 groups per KV head

constexpr float ATT_SCALE = 0.0625f;   // 1/sqrt(256)
constexpr float FP32_MIN_DEC = -1.7e+38f;
constexpr int32_t WG_SIZE = 32;

// ---- intermediate buffers (harness-owned; allocated once before warmup) ----
// scores_w is fp32, not bf16: bf16 weight storage rounds each weight to ~0.2%
// and that rounding compounds through the 64K-token PV sum into max_rel_err
// ~0.19 on small-magnitude output elements (measured on this exact workload);
// fp32 weights bring the worst element to ~0.004, inside the 0.05 tolerance.
static void* g_scores_w = nullptr;     // [HQ][CTX] fp32 — per-page softmax weights
static void* g_partials_ml = nullptr;  // [HKV][N_PAGES][GQA][2] fp32 — (m_p, l_p)
static void* g_pv_partial = nullptr;   // [HKV][N_GROUPS][GQA][N_DSLICE][D_SLICE] fp32
static void* g_group_ml = nullptr;     // [HQ][N_GROUPS][2] fp32 — (m_g, l_g)

int kernel_slot_alloc_intermediates(sycl::queue& q) {
  g_scores_w = sycl::malloc_device((size_t)HQ * CTX * sizeof(float), q);
  g_partials_ml = sycl::malloc_device((size_t)HKV * N_PAGES * GQA * 2 * sizeof(float), q);
  g_pv_partial = sycl::malloc_device((size_t)HKV * N_GROUPS * GQA * N_DSLICE * D_SLICE * sizeof(float), q);
  g_group_ml = sycl::malloc_device((size_t)HQ * N_GROUPS * 2 * sizeof(float), q);
  if (!g_scores_w || !g_partials_ml || !g_pv_partial || !g_group_ml) return 0;
  return 4;
}

void kernel_slot_free_intermediates(sycl::queue& q) {
  if (g_scores_w) { sycl::free(g_scores_w, q); g_scores_w = nullptr; }
  if (g_partials_ml) { sycl::free(g_partials_ml, q); g_partials_ml = nullptr; }
  if (g_pv_partial) { sycl::free(g_pv_partial, q); g_pv_partial = nullptr; }
  if (g_group_ml) { sycl::free(g_group_ml, q); g_group_ml = nullptr; }
}

// ---- phase 0: QK^T scores + per-page softmax --------------------------------
// grid: HKV * N_PAGES = 2048 items; item id -> (hkv, page)
// reads  : q, k_cache, block_table, seq_lens        writes: scores_w, partials_ml
extern "C" void sdp_decode_paged_2phase__phase0(sycl::queue& q, void** dev_ptrs) {
  const bf16* q_ptr = static_cast<const bf16*>(dev_ptrs[0]);
  const bf16* k_ptr = static_cast<const bf16*>(dev_ptrs[1]);
  const int32_t* bt = static_cast<const int32_t*>(dev_ptrs[3]);
  const int32_t* sl = static_cast<const int32_t*>(dev_ptrs[4]);
  float* w_out = static_cast<float*>(g_scores_w);
  float* ml_out = static_cast<float*>(g_partials_ml);

  q.submit([&](sycl::handler& h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(HKV * N_PAGES), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          const int32_t id = (int32_t)it.get_global_id(0);
          if (id >= HKV * N_PAGES) return;
          const int32_t hkv = id >> 10;
          const int32_t page = id & (N_PAGES - 1);
          const int32_t t_base = page * PAGE_TOK;
          const int32_t L = block_load<int32_t, 1>(sl)[0];

          // one block_table lookup per page-item; affine offsets inside the page
          const int32_t phys = block_load<int32_t, 1>(bt + page)[0];

          // Q resident for all 8 query heads of this KV head across the page walk
          simd<bf16, GQA * HD> q_all;
#pragma unroll
          for (int32_t hq = 0; hq < GQA; ++hq)
            q_all.template select<HD, 1>(hq * HD) =
                block_load<bf16, HD>(q_ptr + (hkv * GQA + hq) * HD);

          // page-tail validity mask, built once per item (hoisted, branchless)
          simd_mask<PAGE_TOK> vmask;
#pragma unroll
          for (int32_t t = 0; t < PAGE_TOK; ++t) vmask[t] = (t_base + t) < L;

          // stream the K page once: 64 token rows x 256 bf16 at 1024 B stride
          const bf16* k_page = k_ptr + (size_t)phys * (PAGE_TOK * HKV * HD) + hkv * HD;
          simd<float, PAGE_TOK> sh[GQA];
#pragma unroll
          for (int32_t hq = 0; hq < GQA; ++hq) sh[hq] = 0.0f;

#pragma unroll 4
          for (int32_t t = 0; t < PAGE_TOK; ++t) {
            simd<bf16, HD> krow = block_load<bf16, HD>(k_page + t * (HKV * HD));
            simd<float, HD> kf = krow;  // bf16 -> fp32 for the dot (no bf16 ALU)
#pragma unroll
            for (int32_t hq = 0; hq < GQA; ++hq) {
              simd<float, HD> qf = q_all.template select<HD, 1>(hq * HD);
              const float s = detail::sum<float>(qf * kf);
              sh[hq].template select<1, 1>(t) = simd<float, 1>(s);
            }
          }

          // per-page softmax; invalid lanes pinned to -inf before the max
          simd<float, GQA> mp, lp;
#pragma unroll
          for (int32_t hq = 0; hq < GQA; ++hq) {
            simd<float, PAGE_TOK> sc =
                merge(sh[hq] * ATT_SCALE, simd<float, PAGE_TOK>(FP32_MIN_DEC), vmask);
            const float m = hmax<float>(sc);
            simd<float, PAGE_TOK> w = exp2((sc - m) * detail::log2e);
            const float l = detail::sum<float>(w);
            mp[hq] = m;
            lp[hq] = l;
            block_store<float, PAGE_TOK>(w_out + (size_t)(hkv * GQA + hq) * CTX + t_base, w);
          }

          // per-page (m, l) partials: [page][hq][2] fp32
          simd<float, GQA * 2> ml;
          ml.template select<GQA, 2>(0) = mp;
          ml.template select<GQA, 2>(1) = lp;
          block_store<float, GQA * 2>(ml_out + (size_t)(hkv * N_PAGES + page) * (GQA * 2), ml);
        });
  }).wait();
}

// ---- phase 1: PV merge — V streamed once per KV head -------------------------
// grid: HKV * N_GROUPS * N_DSLICE = 512 items; item id -> (hkv, group, d-slice)
// reads  : v_cache, block_table, scores_w, partials_ml
// writes : pv_partial (per-group scaled acc), group_ml (per-group m, l)
extern "C" void sdp_decode_paged_2phase__phase1(sycl::queue& q, void** dev_ptrs) {
  const bf16* v_ptr = static_cast<const bf16*>(dev_ptrs[2]);
  const int32_t* bt = static_cast<const int32_t*>(dev_ptrs[3]);
  const float* w_in = static_cast<const float*>(g_scores_w);
  const float* ml_in = static_cast<const float*>(g_partials_ml);
  float* pv_out = static_cast<float*>(g_pv_partial);
  float* gm_out = static_cast<float*>(g_group_ml);

  q.submit([&](sycl::handler& h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(HKV * N_GROUPS * N_DSLICE),
                          sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          const int32_t id = (int32_t)it.get_global_id(0);
          if (id >= HKV * N_GROUPS * N_DSLICE) return;
          const int32_t hkv = id >> 8;
          const int32_t g = (id >> 2) & (N_GROUPS - 1);
          const int32_t ds = id & (N_DSLICE - 1);
          const int32_t page0 = g * PAGES_PER_GROUP;

          // per-page (m, l) partials of this 16-page group, one 1 KB block
          simd<float, PAGES_PER_GROUP * GQA * 2> ml256 =
              block_load<float, PAGES_PER_GROUP * GQA * 2>(
                  ml_in + (size_t)(hkv * N_PAGES + page0) * (GQA * 2));
          simd<float, PAGES_PER_GROUP * GQA> mp =
              ml256.template select<PAGES_PER_GROUP * GQA, 2>(0);
          simd<float, PAGES_PER_GROUP * GQA> lp =
              ml256.template select<PAGES_PER_GROUP * GQA, 2>(1);

          // group max m_g[hq], then per-page scale factors and l_g
          simd<float, GQA> mg;
#pragma unroll
          for (int32_t hq = 0; hq < GQA; ++hq) {
            simd<float, PAGES_PER_GROUP> mvals =
                mp.template select<PAGES_PER_GROUP, GQA>(hq);
            mg[hq] = hmax<float>(mvals);
          }
          simd<float, PAGES_PER_GROUP * GQA> scl;
          simd<float, GQA> lg = 0.0f;
#pragma unroll
          for (int32_t p = 0; p < PAGES_PER_GROUP; ++p) {
            simd<float, GQA> s =
                exp2((mp.template select<GQA, 1>(p * GQA) - mg) * detail::log2e);
            scl.template select<GQA, 1>(p * GQA) = s;
            lg += lp.template select<GQA, 1>(p * GQA) * s;
          }

          // group (m_g, l_g) for the finalize phase (one writer per group)
          if (ds == 0) {
            simd<float, GQA * 2> gml;
            gml.template select<GQA, 2>(0) = mg;
            gml.template select<GQA, 2>(1) = lg;
#pragma unroll
            for (int32_t hq = 0; hq < GQA; ++hq)
              block_store<float, 2>(gm_out + (size_t)(hkv * GQA + hq) * (N_GROUPS * 2) + g * 2,
                                    gml.template select<2, 1>(hq * 2));
          }

          // block_table for the whole group: 16 contiguous page ids, one lookup
          simd<int32_t, PAGES_PER_GROUP> bts =
              block_load<int32_t, PAGES_PER_GROUP>(bt + page0);

          // PV accumulator: 8 query heads x this item's 64 d-slice lanes
          simd<float, GQA * D_SLICE> acc = 0.0f;

#pragma unroll 2
          for (int32_t p = 0; p < PAGES_PER_GROUP; ++p) {
            const int32_t page = page0 + p;
            const int32_t phys = bts[p];  // per-page id, hoisted out of the token loop

            // weights for this page, pre-scaled by exp(m_p - m_g)
            simd<float, GQA * PAGE_TOK> wf;
#pragma unroll
            for (int32_t hq = 0; hq < GQA; ++hq) {
              simd<float, PAGE_TOK> wh =
                  block_load<float, PAGE_TOK>(w_in + (size_t)(hkv * GQA + hq) * CTX + page * PAGE_TOK);
              const float sclv = scl[p * GQA + hq];  // compile-time after unroll
              wf.template select<PAGE_TOK, 1>(hq * PAGE_TOK) = wh * sclv;
            }

            // stream this page's V slice once: 64 rows x 64 bf16 at 1024 B stride
            const bf16* v_page =
                v_ptr + (size_t)phys * (PAGE_TOK * HKV * HD) + hkv * HD + ds * D_SLICE;
#pragma unroll 2
            for (int32_t t = 0; t < PAGE_TOK; ++t) {
              simd<bf16, D_SLICE> vrow = block_load<bf16, D_SLICE>(v_page + t * (HKV * HD));
              simd<float, D_SLICE> vf = vrow;
#pragma unroll
              for (int32_t hq = 0; hq < GQA; ++hq) {
                const float wv = wf[hq * PAGE_TOK + t];
                acc.template select<D_SLICE, 1>(hq * D_SLICE) += vf * wv;
              }
            }
          }

          // store this item's group partial: 8 x 64 fp32, one 256 B block each
#pragma unroll
          for (int32_t hq = 0; hq < GQA; ++hq)
            block_store<float, D_SLICE>(
                pv_out + ((size_t)(hkv * N_GROUPS + g) * GQA + hq) * HD + ds * D_SLICE,
                acc.template select<D_SLICE, 1>(hq * D_SLICE));
        });
  }).wait();
}

// ---- phase 2: finalize — global softmax combine + normalize ------------------
// grid: HQ * N_DSLICE = 64 items; item id -> (hq, d-slice)
// reads  : pv_partial, group_ml                     writes: output (bf16)
extern "C" void sdp_decode_paged_2phase__phase2(sycl::queue& q, void** dev_ptrs) {
  bf16* out_ptr = static_cast<bf16*>(dev_ptrs[ULT_N_IN]);
  const float* pv_in = static_cast<const float*>(g_pv_partial);
  const float* gm_in = static_cast<const float*>(g_group_ml);

  q.submit([&](sycl::handler& h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(HQ * N_DSLICE), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          const int32_t id = (int32_t)it.get_global_id(0);
          if (id >= HQ * N_DSLICE) return;
          const int32_t hq = id >> 2;
          const int32_t ds = id & (N_DSLICE - 1);
          const int32_t hkv = hq / GQA;
          const int32_t hq_l = hq % GQA;

          // global (m, l) for this query head from the 64 group partials
          simd<float, N_GROUPS * 2> ml128 =
              block_load<float, N_GROUPS * 2>(gm_in + hq * (N_GROUPS * 2));
          simd<float, N_GROUPS> mg = ml128.template select<N_GROUPS, 2>(0);
          simd<float, N_GROUPS> lg = ml128.template select<N_GROUPS, 2>(1);
          const float m = hmax<float>(mg);
          simd<float, N_GROUPS> scl = exp2((mg - m) * detail::log2e);
          const float l = detail::sum<float>(lg * scl);
          const float inv_l = 1.0f / l;

          simd<float, D_SLICE> acc = 0.0f;
#pragma unroll 4
          for (int32_t gg = 0; gg < N_GROUPS; ++gg) {
            simd<float, D_SLICE> pv = block_load<float, D_SLICE>(
                pv_in + ((size_t)(hkv * N_GROUPS + gg) * GQA + hq_l) * HD + ds * D_SLICE);
            const float sv = scl[gg];
            acc += pv * sv;
          }
          acc *= inv_l;

          simd<bf16, D_SLICE> ob = acc;
          block_store<bf16, D_SLICE>(out_ptr + hq * HD + ds * D_SLICE, ob);
        });
  }).wait();
}

// ---- one timed iteration: launch all three phase kernels in order ------------
void kernel_slot_run(sycl::queue& q, void** dev_ptrs, int n) {
  (void)n;
#ifdef ULT_PROFILE_PHASE
  static bool g_prep_done = false;
  if (!g_prep_done) {  // first call: run prep phases j < i once, untimed
    sdp_decode_paged_2phase__phase0(q, dev_ptrs);
    if (ULT_PROFILE_PHASE > 1) sdp_decode_paged_2phase__phase1(q, dev_ptrs);
    g_prep_done = true;
  }
  if (ULT_PROFILE_PHASE == 0) sdp_decode_paged_2phase__phase0(q, dev_ptrs);
  else if (ULT_PROFILE_PHASE == 1) sdp_decode_paged_2phase__phase1(q, dev_ptrs);
  else sdp_decode_paged_2phase__phase2(q, dev_ptrs);
#else
  sdp_decode_paged_2phase__phase0(q, dev_ptrs);
  sdp_decode_paged_2phase__phase1(q, dev_ptrs);
  sdp_decode_paged_2phase__phase2(q, dev_ptrs);
#endif
}
