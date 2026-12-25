// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD Gated DeltaNet (GDN) recurrent kernel for Intel Xe2 iGPU.
//
// Based on: skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/kernel_specific_skills/gla-gdn-linear-attention/assets/esimd_gated_delta_net_ref.cpp
// Skill: xe2-linear-attention
//
// Key optimizations vs standard SYCL sub-group version:
// - 32 threads per head, V_PER_THREAD=4 state rows per thread (no barriers)
// - block_load<float, 128> for full state/q/k rows
// - exp2(g * LOG2E) instead of exp(g) (~3 fewer instructions)
// - State in private registers (not shared memory)
// - fence<local_barrier>() every 8 steps instead of barrier() every step
//
// Layout (same as original):
//   Q, K: [n_tokens, n_heads, S_k=128]
//   V:    [n_tokens, n_heads, S_v=128]
//   g:    [n_tokens, n_heads] (scalar log-gate)
//   beta: [n_tokens, n_heads] (already sigmoid'd)
//   state: [n_heads, S_k=128, S_v=128] (in/out)
//   dst:  [n_tokens, n_heads, S_v=128]

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::block_load;
using esimd::block_store;
using esimd::fence;
using esimd::fence_mask;

extern sycl::queue& get_queue();

static constexpr int HEAD_DIM = 128;
static constexpr int THREADS_PER_HEAD = 32;
static constexpr int V_PER_THREAD = HEAD_DIM / THREADS_PER_HEAD; // 4
static constexpr float LOG2E = 1.4426950408889634f;

extern "C" LAIATH_API
int laiath_esimd_gated_delta_net(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta,
    float* state, float* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;

    if (s_k != 128 || s_v != 128) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn: only s_k=s_v=128 supported\n");
        return -1;
    }

    try {
        auto& queue = get_queue();

        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_heads, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int h = (int)item.get_global_id(0);
                    const int tid = (int)item.get_local_id(1);

                    // Each thread owns V_PER_THREAD=4 state rows: state[h][v_idx][0..127]
                    // Total private state: 4 × 128 × 4 bytes = 2 KB (fits in 8 KB GRF)
                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                    // Load initial state
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            block_load<float, HEAD_DIM>(
                                state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM);
                    }

                    // Sequential token loop
                    for (int t = 0; t < n_tokens; t++) {
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off = (t * n_heads + h) * HEAD_DIM;

                        // Load Q, K (shared across all threads via L3 cache)
                        simd<float, HEAD_DIM> q_cur = block_load<float, HEAD_DIM>(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = block_load<float, HEAD_DIM>(k + qk_off);

                        // Load g, beta (scalars)
                        float g_val = sycl::exp2(g[t * n_heads + h] * LOG2E);
                        float beta_val = beta[t * n_heads + h];

                        // L2 normalize Q and K
                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        // Load V for this thread's rows only
                        simd<float, V_PER_THREAD> v_cur;
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            int v_idx = tid * V_PER_THREAD + vi;
                            v_cur[vi] = v[v_off + v_idx];
                        }

                        // Scale Q
                        q_cur = q_cur * scale;

                        // For each of V_PER_THREAD state rows:
                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            // Decay state: state *= g
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;

                            // kv_mem = dot(state[vi], k_cur)
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        // delta = (v - kv_mem) * beta
                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];

                            // State update: state[vi] += k_cur * delta[vi]
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;

                            // Output: attn_out[vi] = dot(state[vi], q_cur)
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        // Store output for this thread's V rows
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            int v_idx = tid * V_PER_THREAD + vi;
                            dst[(t * n_heads + h) * HEAD_DIM + v_idx] = attn_out[vi];
                        }

                        // Fence every 8 steps for memory ordering (not full barrier)
                        if ((t & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write state back
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        block_store<float, HEAD_DIM>(
                            state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM,
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read());
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_esimd_gated_delta_net_verify_f32 (C-GDNV, WP-S1qK3)
//
// MTP verify variant of `laiath_esimd_gated_delta_net`: one launch for
// n_tokens draft tokens, recurrent state kept in registers, and after every
// token the f32 state is written to
//   state_per_tok: [n_tokens, n_heads, S_v=128, S_k=128]
// (each slice has the layout of `state`, i.e. a GdnPertokPool f32 row), so
// speculative rollback can copy the committed position's state back.
//
// Why a sibling entry with a copied body (not a new argument or a template):
// - an extra `state_per_tok` argument on `laiath_esimd_gated_delta_net` would
//   change its FFI for every caller (F32 decode precision.rs and prefill);
// - sharing the body through a template would edit the kernel that the
//   Bonsai AR decode runs (RT-35), so the existing entry and its body stay
//   byte-identical;
// - looping the existing kernel with n_tokens=1 plus a d2d state copy per
//   token costs M launches and M state round trips (slow).
// The body below is a copy of the existing body; the only additions are the
// per-token block_store of the register-held state and the pointer guard.
// Contract: dst[t] and state_per_tok[t] are bit-identical to n_tokens=1
// calls of `laiath_esimd_gated_delta_net` in sequence; the final `state`
// equals state_per_tok[n_tokens-1]. Drift between the two bodies is caught
// by gpu_r2r_determinism_test.rs `gdn_verify_f32_matches_step_loop`.
// ---------------------------------------------------------------------------
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_verify_f32(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta,
    float* state, float* state_per_tok, float* dst,
    int n_tokens, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;

    if (s_k != 128 || s_v != 128) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32: only s_k=s_v=128 supported\n");
        return -1;
    }
    if (state_per_tok == nullptr || n_tokens < 0 || n_heads <= 0) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32: bad args (state_per_tok=%p n_tokens=%d n_heads=%d)\n",
                     (void*)state_per_tok, n_tokens, n_heads);
        return -1;
    }

    try {
        auto& queue = get_queue();

        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_heads, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int h = (int)item.get_global_id(0);
                    const int tid = (int)item.get_local_id(1);

                    // Per-token snapshot stride (one full [n_heads,128,128] state).
                    const size_t snap_stride = (size_t)n_heads * HEAD_DIM * HEAD_DIM;
                    float* snap_head = state_per_tok + (size_t)h * HEAD_DIM * HEAD_DIM
                                       + (size_t)tid * V_PER_THREAD * HEAD_DIM;

                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                    // Load initial state
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            block_load<float, HEAD_DIM>(
                                state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM);
                    }

                    // Sequential token loop
                    for (int t = 0; t < n_tokens; t++) {
                        const int qk_off = (t * n_heads + h) * HEAD_DIM;
                        const int v_off = (t * n_heads + h) * HEAD_DIM;

                        simd<float, HEAD_DIM> q_cur = block_load<float, HEAD_DIM>(q + qk_off);
                        simd<float, HEAD_DIM> k_cur = block_load<float, HEAD_DIM>(k + qk_off);

                        float g_val = sycl::exp2(g[t * n_heads + h] * LOG2E);
                        float beta_val = beta[t * n_heads + h];

                        // L2 normalize Q and K
                        float q_sq = detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
                        float k_sq = detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
                        q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
                        k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

                        simd<float, V_PER_THREAD> v_cur;
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            int v_idx = tid * V_PER_THREAD + vi;
                            v_cur[vi] = v[v_off + v_idx];
                        }

                        q_cur = q_cur * scale;

                        simd<float, V_PER_THREAD> kv_mem;
                        simd<float, V_PER_THREAD> attn_out;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
                            kv_mem[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
                        }

                        simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            float d = delta[vi];
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
                            attn_out[vi] = detail::sum<float, float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
                        }

                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            int v_idx = tid * V_PER_THREAD + vi;
                            dst[(t * n_heads + h) * HEAD_DIM + v_idx] = attn_out[vi];
                        }

                        // Per-token f32 state snapshot: this thread's 4 contiguous
                        // rows (4 x 128 floats, 2 KB) straight from registers.
                        float* snap = snap_head + (size_t)t * snap_stride;
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            block_store<float, HEAD_DIM>(
                                snap + vi * HEAD_DIM,
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read());
                        }

                        if ((t & 7) == 7) {
                            fence<fence_mask::local_barrier>();
                        }
                    }

                    // Write state back
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        block_store<float, HEAD_DIM>(
                            state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM,
                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read());
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32 unknown foreign exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------
// laiath_esimd_gated_delta_net_verify_f32_batch_n  (KB1, task
// 12-12-bonsai27b-batch-decode, decision pr-bd-kb-f32-extend)
//
// N-session x M-row form of `laiath_esimd_gated_delta_net_verify_f32` for the
// batched rotated (Bonsai) decode/verify route: ONE launch over
// batch_n * n_heads work-groups (32 threads each, as the solo entries).
// Session b owns rows [cumsum[b], cumsum[b] + seq_q[b]) of q/k/v/g/beta/dst
// (session-major, f32), its own recurrent state `state_ptrs[b]`
// ([n_heads,128,128] f32, updated in place) and, when snapshots are on, its own
// per-token snapshot base `state_per_tok_ptrs[b]` laid out as a GdnPertokPool
// f32 row: snapshot t at + t * n_heads*128*128.
//   * state_per_tok_ptrs == nullptr, or a null entry for session b: no
//     per-token store (AR in-place step, the `laiath_esimd_gated_delta_net`
//     role at seq_q[b] = 1).
//
// Why a third sibling entry with a copied body (not a template, not the bf16
// `_bf16_batch_n_m_verify_f32state`):
// - the bf16 batch kernel rounds q/k/v/g/beta/dst to bf16; the solo rotated
//   route runs f32 I/O, so it cannot be row-equal (rejected for precision);
// - a template shared with the two existing bodies would edit the kernels the
//   Bonsai AR decode and solo verify run (RT-35), so they stay byte-identical.
// The per-(session, head) arithmetic below is the verify_f32 body token for
// token (same expressions, same order, same TU and flags), so each row's dst
// and snapshot are bit-identical to solo `verify_f32` / an n_tokens=1 loop of
// `laiath_esimd_gated_delta_net` on that session alone. Drift is caught by
// pytorch_reference_test.rs `gdnv_f32_batch_n_m_matches_reference`.
//
// SKIP_FINAL (t269, `_skipfinal` entry; kernel-design/gdn-final-skip.md option B):
// a session with a snapshot base does NOT write the post-m state back to
// state_ptrs[b] (its last snapshot row holds it). Lets the host alias
// state_ptrs[b] onto one of session b's own snapshot rows (zero-copy live row):
// each (h, tid) thread loads its slice into registers before the token loop and
// every store writes only that same slice, so a snapshot store over the aliased
// row cannot be read back. Sessions with a null snapshot entry keep the final
// store. SKIP_FINAL=false is the pre-t269 kernel unchanged (no runtime branch).
//
// REPLAY (t309, kernel-design/gdn-deferred-replay.md section 2, `_replay` entry):
// per session b, replay pend_n[b] committed rows (raw q|k|v|g|beta, packed by
// the previous call's capture) from pend_in_ptrs[b], store the committed state
// in place into state_ptrs[b] after the last replayed row, then run the seq_q[b]
// new rows (dst written) capturing their raw inputs into pend_out_ptrs[b]. No
// per-token snapshots, no final store. Every mode runs the recurrence through
// the one gdn_tok_step below, so a replayed row is bit-identical to the
// original step (its inputs are exact f32 copies of the raw inputs).
// ---------------------------------------------------------------------------
namespace {
constexpr int GDN_MODE_NORMAL = 0;
constexpr int GDN_MODE_SKIP_FINAL = 1;
constexpr int GDN_MODE_REPLAY = 2;

// Floats per packed replay row: [q | k | v] (n_heads*128 each, head-major) then
// g[n_heads], beta[n_heads], rounded up to 16 floats (64 B) so every section
// and every row start stays 16 B aligned for the block loads. n_heads = 48:
// 3*6144 + 96 = 18528 (already a multiple of 16; 74112 B).
inline size_t gdn_replay_row_floats(int n_heads) {
    const size_t raw = (size_t)3 * n_heads * HEAD_DIM + (size_t)2 * n_heads;
    return (raw + 15) & ~(size_t)15;
}

// One recurrence step for this thread's 4 V-rows of head h. Bitwise contract:
// the ONLY definition of the step op order for gdn_verify_f32_batch_n_impl;
// every mode calls it (body = the pre-t309 token-loop body verbatim).
//   q_row / k_row / v_row -> 128 raw (un-normalised) floats of this head;
//   g_raw = raw log-gate, beta_val = raw beta.
ESIMD_INLINE void gdn_tok_step(
    simd<float, V_PER_THREAD * HEAD_DIM>& cur_state,
    const float* q_row, const float* k_row, const float* v_row,
    float g_raw, float beta_val, float scale, int tid,
    simd<float, V_PER_THREAD>& attn_out)
{
    simd<float, HEAD_DIM> q_cur = block_load<float, HEAD_DIM>(q_row);
    simd<float, HEAD_DIM> k_cur = block_load<float, HEAD_DIM>(k_row);

    float g_val = sycl::exp2(g_raw * LOG2E);

    // L2 normalize Q and K
    float q_sq = esimd::detail::sum<float, float, HEAD_DIM>(q_cur * q_cur);
    float k_sq = esimd::detail::sum<float, float, HEAD_DIM>(k_cur * k_cur);
    q_cur = q_cur * (1.0f / sycl::sqrt(q_sq + 1e-12f));
    k_cur = k_cur * (1.0f / sycl::sqrt(k_sq + 1e-12f));

    simd<float, V_PER_THREAD> v_cur;
    #pragma unroll
    for (int vi = 0; vi < V_PER_THREAD; vi++) {
        int v_idx = tid * V_PER_THREAD + vi;
        v_cur[vi] = v_row[v_idx];
    }

    q_cur = q_cur * scale;

    simd<float, V_PER_THREAD> kv_mem;

    #pragma unroll
    for (int vi = 0; vi < V_PER_THREAD; vi++) {
        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) *= g_val;
        kv_mem[vi] = esimd::detail::sum<float, float, HEAD_DIM>(
            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * k_cur);
    }

    simd<float, V_PER_THREAD> delta = (v_cur - kv_mem) * beta_val;

    #pragma unroll
    for (int vi = 0; vi < V_PER_THREAD; vi++) {
        float d = delta[vi];
        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) += k_cur * d;
        attn_out[vi] = esimd::detail::sum<float, float, HEAD_DIM>(
            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read() * q_cur);
    }
}

template <int MODE>
int gdn_verify_f32_batch_n_impl(
    const float* q, const float* k, const float* v,   // [rows, n_heads, 128]
    const float* g, const float* beta,                // [rows, n_heads]
    float* const* state_ptrs,                         // [batch_n] -> [n_heads,128,128]
    float* const* state_per_tok_ptrs,                 // nullable; [batch_n] -> [seq_q[b], n_heads,128,128] (not REPLAY)
    const float* const* pend_in_ptrs,                 // REPLAY: [batch_n] -> [pend_n[b], ROW], entry null iff pend_n[b]==0
    const int* pend_n,                                // REPLAY: [batch_n] device, nullable (= all 0)
    float* const* pend_out_ptrs,                      // REPLAY: nullable; [batch_n] -> [seq_q[b], ROW], entry nullable
    float* dst,                                       // [rows, n_heads, 128]; REPLAY: null iff no new rows
    const int* seq_q,                                 // [batch_n]
    const int* cumsum,                                // [batch_n + 1], cumsum[0] = 0
    int batch_n, int n_heads, int _n_qk_heads_unused,
    int s_k, int s_v, float scale)
{
    (void)_n_qk_heads_unused;

    if (s_k != 128 || s_v != 128) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32_batch_n: only s_k=s_v=128 supported\n");
        return -1;
    }
    if (state_ptrs == nullptr || seq_q == nullptr || cumsum == nullptr
        || batch_n < 0 || n_heads <= 0) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32_batch_n: bad args (state_ptrs=%p seq_q=%p cumsum=%p batch_n=%d n_heads=%d)\n",
                     (const void*)state_ptrs, (const void*)seq_q, (const void*)cumsum, batch_n, n_heads);
        return -1;
    }
    if (batch_n == 0) return 0;

    try {
        auto& queue = get_queue();
        const int total_groups = batch_n * n_heads;
        const bool has_snap = (MODE != GDN_MODE_REPLAY) && (state_per_tok_ptrs != nullptr);
        const bool has_pend = (MODE == GDN_MODE_REPLAY) && (pend_n != nullptr);
        const bool has_pout = (MODE == GDN_MODE_REPLAY) && (pend_out_ptrs != nullptr);
        const size_t qk_sec = (size_t)n_heads * HEAD_DIM;          // QK (= V) section, floats
        const size_t row_f = gdn_replay_row_floats(n_heads);       // ROW, floats

        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(total_groups, THREADS_PER_HEAD),
                    sycl::range<2>(1, THREADS_PER_HEAD)),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;

                    const int gid = (int)item.get_global_id(0);
                    const int b = gid / n_heads;
                    const int h = gid - b * n_heads;
                    const int tid = (int)item.get_local_id(1);

                    const int m_b = seq_q[b];
                    const int t_off = cumsum[b];
                    float* state = state_ptrs[b];

                    simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                    // Load initial state
                    #pragma unroll
                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                        int v_idx = tid * V_PER_THREAD + vi;
                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM) =
                            block_load<float, HEAD_DIM>(
                                state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM);
                    }

                    if constexpr (MODE == GDN_MODE_REPLAY) {
                        const int P = has_pend ? pend_n[b] : 0;
                        const float* pin = (P > 0) ? pend_in_ptrs[b] : nullptr;
                        float* pout = has_pout ? pend_out_ptrs[b] : nullptr;
                        const int n_steps = P + m_b;
                        for (int u = 0; u < n_steps; u++) {
                            const bool replay_row = (u < P);
                            const int t = t_off + (u - P);   // new rows only
                            const float* q_row;
                            const float* k_row;
                            const float* v_row;
                            float g_raw;
                            float beta_val;
                            if (replay_row) {
                                const float* row = pin + (size_t)u * row_f;
                                q_row = row + (size_t)h * HEAD_DIM;
                                k_row = q_row + qk_sec;
                                v_row = q_row + 2 * qk_sec;
                                g_raw = row[3 * qk_sec + h];
                                beta_val = row[3 * qk_sec + n_heads + h];
                            } else {
                                const size_t off = (size_t)(t * n_heads + h) * HEAD_DIM;
                                q_row = q + off;
                                k_row = k + off;
                                v_row = v + off;
                                g_raw = g[t * n_heads + h];
                                beta_val = beta[t * n_heads + h];
                            }

                            simd<float, V_PER_THREAD> attn_out;
                            gdn_tok_step(cur_state, q_row, k_row, v_row, g_raw, beta_val,
                                         scale, tid, attn_out);

                            if (replay_row) {
                                // Committed state: in place after the last replayed row.
                                if (u == P - 1) {
                                    #pragma unroll
                                    for (int vi = 0; vi < V_PER_THREAD; vi++) {
                                        int v_idx = tid * V_PER_THREAD + vi;
                                        block_store<float, HEAD_DIM>(
                                            state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM,
                                            cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read());
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int vi = 0; vi < V_PER_THREAD; vi++) {
                                    int v_idx = tid * V_PER_THREAD + vi;
                                    dst[(t * n_heads + h) * HEAD_DIM + v_idx] = attn_out[vi];
                                }
                                // Capture the RAW inputs of new row (u-P) (each thread its
                                // 4-float slice of q/k/v of head h; tid 0 the g/beta scalars).
                                if (pout != nullptr) {
                                    float* crow = pout + (size_t)(u - P) * row_f + (size_t)h * HEAD_DIM
                                                  + tid * V_PER_THREAD;
                                    const int sl = tid * V_PER_THREAD;
                                    block_store<float, V_PER_THREAD>(crow,
                                        block_load<float, V_PER_THREAD>(q_row + sl));
                                    block_store<float, V_PER_THREAD>(crow + qk_sec,
                                        block_load<float, V_PER_THREAD>(k_row + sl));
                                    block_store<float, V_PER_THREAD>(crow + 2 * qk_sec,
                                        block_load<float, V_PER_THREAD>(v_row + sl));
                                    if (tid == 0) {
                                        float* grow = pout + (size_t)(u - P) * row_f + 3 * qk_sec;
                                        grow[h] = g_raw;
                                        grow[n_heads + h] = beta_val;
                                    }
                                }
                            }

                            if ((u & 7) == 7) {
                                fence<fence_mask::local_barrier>();
                            }
                        }
                        // No snapshots, no final store.
                    } else {
                        float* snap_base = has_snap ? state_per_tok_ptrs[b] : nullptr;
                        const bool snap_on = (snap_base != nullptr);

                        // Per-token snapshot stride (one full [n_heads,128,128] state).
                        const size_t snap_stride = (size_t)n_heads * HEAD_DIM * HEAD_DIM;
                        float* snap_head = snap_on
                            ? snap_base + (size_t)h * HEAD_DIM * HEAD_DIM
                                  + (size_t)tid * V_PER_THREAD * HEAD_DIM
                            : nullptr;

                        // Sequential token loop over this session's rows only.
                        for (int t_local = 0; t_local < m_b; t_local++) {
                            const int t = t_off + t_local;
                            const int qk_off = (t * n_heads + h) * HEAD_DIM;
                            const int v_off = (t * n_heads + h) * HEAD_DIM;

                            simd<float, V_PER_THREAD> attn_out;
                            gdn_tok_step(cur_state, q + qk_off, k + qk_off, v + v_off,
                                         g[t * n_heads + h], beta[t * n_heads + h],
                                         scale, tid, attn_out);

                            #pragma unroll
                            for (int vi = 0; vi < V_PER_THREAD; vi++) {
                                int v_idx = tid * V_PER_THREAD + vi;
                                dst[(t * n_heads + h) * HEAD_DIM + v_idx] = attn_out[vi];
                            }

                            // Per-token f32 state snapshot (GdnPertokPool row layout).
                            if (snap_on) {
                                float* snap = snap_head + (size_t)t_local * snap_stride;
                                #pragma unroll
                                for (int vi = 0; vi < V_PER_THREAD; vi++) {
                                    block_store<float, HEAD_DIM>(
                                        snap + vi * HEAD_DIM,
                                        cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read());
                                }
                            }

                            if ((t_local & 7) == 7) {
                                fence<fence_mask::local_barrier>();
                            }
                        }

                        // Write state back (skipped for snapshot sessions under SKIP_FINAL).
                        if (MODE == GDN_MODE_SKIP_FINAL && snap_on) return;
                        #pragma unroll
                        for (int vi = 0; vi < V_PER_THREAD; vi++) {
                            int v_idx = tid * V_PER_THREAD + vi;
                            block_store<float, HEAD_DIM>(
                                state + h * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM,
                                cur_state.template select<HEAD_DIM, 1>(vi * HEAD_DIM).read());
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32_batch_n error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32_batch_n error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32_batch_n unknown foreign exception\n");
        return -3;
    }
}
}  // namespace

extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_verify_f32_batch_n(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    float* const* state_ptrs, float* const* state_per_tok_ptrs, float* dst,
    const int* seq_q, const int* cumsum,
    int batch_n, int n_heads, int n_qk_heads, int s_k, int s_v, float scale)
{
    return gdn_verify_f32_batch_n_impl<GDN_MODE_NORMAL>(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs,
                                                        nullptr, nullptr, nullptr, dst,
                                                        seq_q, cumsum, batch_n, n_heads, n_qk_heads, s_k, s_v, scale);
}

// Same arguments; snapshot sessions skip the final state store (see SKIP_FINAL above).
// Requires state_per_tok_ptrs != nullptr (no snapshot -> no live row): -1 otherwise.
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    float* const* state_ptrs, float* const* state_per_tok_ptrs, float* dst,
    const int* seq_q, const int* cumsum,
    int batch_n, int n_heads, int n_qk_heads, int s_k, int s_v, float scale)
{
    if (state_per_tok_ptrs == nullptr) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32_batch_n_skipfinal: state_per_tok_ptrs is null\n");
        return -1;
    }
    return gdn_verify_f32_batch_n_impl<GDN_MODE_SKIP_FINAL>(q, k, v, g, beta, state_ptrs, state_per_tok_ptrs,
                                                            nullptr, nullptr, nullptr, dst,
                                                            seq_q, cumsum, batch_n, n_heads, n_qk_heads, s_k, s_v, scale);
}

// Deferred-replay verify / materialize (t309, kernel-design/gdn-deferred-replay.md 2.3).
// Per session b: replay pend_n[b] committed rows from pend_in_ptrs[b] (packed raw
// [q|k|v|g|beta] rows, ROW = laiath_gdn_replay_row_floats(n_heads) floats each), store the
// committed state in place into state_ptrs[b] after the last replayed row, then run the
// seq_q[b] new rows writing dst and capturing their raw inputs into pend_out_ptrs[b] row
// 0..seq_q[b]-1 (array and entries nullable = no capture). No per-token snapshots, no final
// store: state_ptrs[b] holds the committed state (after the P replayed rows) on return.
// Host contract (device arrays, not checked here): pend_n[b] == 0 or pend_in_ptrs[b] != null;
// pend_in_ptrs[b] != pend_out_ptrs[b] (different parity); pend_n[b], seq_q[b] <= the row
// capacity of the pend buffers. Materialize: seq_q[b] = 0 for every b, dst = null, pend_out
// = null. q/k/v/g/beta may be null when every seq_q[b] == 0.
// rc: as the plain entry, plus -1 when pend_n != null and pend_in_ptrs == null.
extern "C" LAIATH_API
int laiath_esimd_gated_delta_net_verify_f32_batch_n_replay(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    float* const* state_ptrs,
    const float* const* pend_in_ptrs,
    const int* pend_n,
    float* const* pend_out_ptrs,
    float* dst,
    const int* seq_q, const int* cumsum,
    int batch_n, int n_heads, int n_qk_heads, int s_k, int s_v, float scale)
{
    if (pend_n != nullptr && pend_in_ptrs == nullptr) {
        std::fprintf(stderr, "[LAIATH] esimd_gdn_verify_f32_batch_n_replay: pend_n set but pend_in_ptrs is null\n");
        return -1;
    }
    return gdn_verify_f32_batch_n_impl<GDN_MODE_REPLAY>(q, k, v, g, beta, state_ptrs, nullptr,
                                                        pend_in_ptrs, pend_n, pend_out_ptrs, dst,
                                                        seq_q, cumsum, batch_n, n_heads, n_qk_heads, s_k, s_v, scale);
}

// Floats per packed replay row for n_heads (host sizing helper; see gdn_replay_row_floats).
extern "C" LAIATH_API
int laiath_gdn_replay_row_floats(int n_heads)
{
    return n_heads > 0 ? (int)gdn_replay_row_floats(n_heads) : -1;
}
