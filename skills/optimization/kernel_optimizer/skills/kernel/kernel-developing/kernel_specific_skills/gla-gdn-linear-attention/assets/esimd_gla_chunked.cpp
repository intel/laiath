// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// esimd_gla_chunked.cpp — GLA v3 recurrent + chunked DPAS kernel
//
// Kernel 1: esimd_gla_v3_kernel<32,4,16>
//   Skills optimizations over v2:
//   1. exp2(g * log2e) instead of exp(g)         — saves ~3 GPU instructions
//   2. Running pointer increments (no t*stride)  — fewer ALU address ops
//   3. Loop split [0,T-DIST) + [T-DIST,T)        — removes bounds check from hot path
//   4. Per-thread v-prefetch (all threads)        — distributes prefetch
//
// Kernel 2: esimd_gla_chunk_kernel<CHUNK_C>
//   Chunked GLA using DPAS (XMX) for state update:
//     state[V,D] += V_weighted^T[V,C] @ K[C,D]  (DPAS M=8, N=128, K=C)
//   Cross-chunk output: XVE dot products
//   Intra-chunk output: XVE causal attention
//   THREADS=16, V_PER_THREAD=8 (50% occupancy, 4KB state/thread)
//
// Algorithm (GLA recurrent):
//   h_t = exp(g_t) * h_{t-1} + k_t ⊗ v_t
//   out_t = h_t @ q_t * scale
//
// Chunked decomposition for chunk [t0, t0+C):
//   Cross:  out_cross[j] = B[j+1] * h_{t0-1} @ q_j      (B[j]=prefix product)
//   Intra:  out_intra[j] = sum_{i<=j} (B[j+1]/B[i+1]) * (k_i·q_j) * v_i
//   Update: h_{t0+C-1} = B[C] * h_{t0-1} + sum_i (B[C]/B[i+1]) * k_i ⊗ v_i
//         = B[C]*h + V_w^T @ K  where V_w[i,v] = (B[C]/B[i+1]) * v[i,v]

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <iomanip>
#include <algorithm>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmem   = sycl::ext::intel::experimental::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx    = sycl::ext::intel::esimd::xmx;

static constexpr int HEAD_DIM = 128;
static constexpr float LOG2E  = 1.4426950408f;

// ============================================================
// Kernel 1: GLA v3 recurrent (skills optimizations)
// ============================================================
template<int THREADS_PER_HEAD, int V_PER_THREAD, int PREFETCH_DIST = 16>
void esimd_gla_v3_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(THREADS_PER_HEAD * V_PER_THREAD == HEAD_DIM,
                  "THREADS * V must equal HEAD_DIM");
    sycl::range<3> global_size(B, H, THREADS_PER_HEAD);
    sycl::range<3> local_size (1, 1, THREADS_PER_HEAD);
    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                // Load initial state (FP16 → FP32)
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                // Running pointers (opt 2)
                const sycl::half* t_q   = (sycl::half*)query  + base_qkv;
                const sycl::half* t_k   = (sycl::half*)key    + base_qkv;
                const sycl::half* t_v   = (sycl::half*)value  + base_qkv;
                const sycl::half* t_g   = (sycl::half*)g      + base_g;
                sycl::half*       t_out = (sycl::half*)output + base_qkv + tid * V_PER_THREAD;

                const int T_int = (int)T;
                const int T_pf  = T_int - PREFETCH_DIST;  // loop split point (opt 3)

                // --- Hot loop: always prefetch ---
                for (int t = 0; t < T_pf; t++) {
                    // All threads prefetch their V slice of v (strided by tid)
                    xmem::lsc_prefetch<sycl::half, V_PER_THREAD,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_v + (int64_t)PREFETCH_DIST * qkv_stride + tid * V_PER_THREAD);
                    // All threads prefetch q, k, g uniformly — no 'if (tid==0)'.
                    // Hardware coalesces duplicate cache-line requests. No divergence.
                    xmem::lsc_prefetch<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_q + (int64_t)PREFETCH_DIST * qkv_stride);
                    xmem::lsc_prefetch<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_k + (int64_t)PREFETCH_DIST * qkv_stride);
                    xmem::lsc_prefetch<sycl::half, 8,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::cached, xmem::cache_hint::cached>(
                        t_g + (int64_t)PREFETCH_DIST * g_stride);

                    // Opt 1: exp2
                    float g_val = block_load<sycl::half, 1>(t_g);
                    const float exp_g = std::exp2(g_val * LOG2E);

                    const simd<float, HEAD_DIM> q_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_q);
                    const simd<float, HEAD_DIM> k_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_k);
                    const simd<float, V_PER_THREAD> v_t =
                        xmem::lsc_block_load<sycl::half, V_PER_THREAD,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            t_v + tid * V_PER_THREAD);

                    const simd<float, HEAD_DIM> q_scaled = q_t * scale;
                    simd<float, V_PER_THREAD> out_t;
                    #pragma unroll
                    for (int v = 0; v < V_PER_THREAD; v++) {
                        simd<float, HEAD_DIM> s =
                            cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v);
                        s = s * exp_g + k_t * v_t[v];
                        cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) = s;
                        out_t[v] = reduce<float>(s * q_scaled, std::plus<>());
                    }
                    xmem::lsc_block_store<sycl::half, V_PER_THREAD,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        t_out, simd<sycl::half, V_PER_THREAD>(out_t));

                    t_q += qkv_stride; t_k += qkv_stride; t_v += qkv_stride;
                    t_g += g_stride;   t_out += qkv_stride;
                }

                // --- Tail loop: no prefetch ---
                for (int t = T_pf; t < T_int; t++) {
                    float g_val = block_load<sycl::half, 1>(t_g);
                    const float exp_g = std::exp2(g_val * LOG2E);

                    const simd<float, HEAD_DIM> q_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_q);
                    const simd<float, HEAD_DIM> k_t =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_k);
                    const simd<float, V_PER_THREAD> v_t =
                        xmem::lsc_block_load<sycl::half, V_PER_THREAD,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            t_v + tid * V_PER_THREAD);

                    const simd<float, HEAD_DIM> q_scaled = q_t * scale;
                    simd<float, V_PER_THREAD> out_t;
                    #pragma unroll
                    for (int v = 0; v < V_PER_THREAD; v++) {
                        simd<float, HEAD_DIM> s =
                            cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v);
                        s = s * exp_g + k_t * v_t[v];
                        cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) = s;
                        out_t[v] = reduce<float>(s * q_scaled, std::plus<>());
                    }
                    xmem::lsc_block_store<sycl::half, V_PER_THREAD,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        t_out, simd<sycl::half, V_PER_THREAD>(out_t));

                    t_q += qkv_stride; t_k += qkv_stride; t_v += qkv_stride;
                    t_g += g_stride;   t_out += qkv_stride;
                }

                // Store final state (FP32 → FP16)
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v))));
                }
            }
        );
    }).wait();
}

// ============================================================
// Kernel 1b: GLA v4 recurrent — software-pipelined loads
//
// Key insight: v3 issues loads and immediately uses the results, stalling
// on L1 latency (~20 cycles). v4 preloads t+1's data into GRF registers
// while computing timestep t, hiding load latency behind compute.
//
// Also separates state update (all V rows) from dot product (all V rows)
// to maximize instruction-level parallelism within a timestep.
//
// GRF budget: state(2KB) + q_cur/k_cur/v_cur(1KB) + q_nxt/k_nxt/v_nxt(1KB)
//           + temps ~0.5KB = ~4.5KB << 16KB → zero spill
// ============================================================
template<int THREADS_PER_HEAD, int V_PER_THREAD, int PREFETCH_DIST = 16>
void esimd_gla_v4_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(THREADS_PER_HEAD * V_PER_THREAD == HEAD_DIM,
                  "THREADS * V must equal HEAD_DIM");
    sycl::range<3> global_size(B, H, THREADS_PER_HEAD);
    sycl::range<3> local_size (1, 1, THREADS_PER_HEAD);
    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                simd<float, V_PER_THREAD * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                const sycl::half* t_q   = (sycl::half*)query  + base_qkv;
                const sycl::half* t_k   = (sycl::half*)key    + base_qkv;
                const sycl::half* t_v   = (sycl::half*)value  + base_qkv;
                const sycl::half* t_g   = (sycl::half*)g      + base_g;
                sycl::half*       t_out = (sycl::half*)output + base_qkv + tid * V_PER_THREAD;

                const int T_int = (int)T;

                if (T_int == 0) goto done;

                {
                    // Preload first timestep into "next" buffers
                    simd<float, HEAD_DIM> q_nxt =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_q);
                    simd<float, HEAD_DIM> k_nxt =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(t_k);
                    simd<float, V_PER_THREAD> v_nxt =
                        xmem::lsc_block_load<sycl::half, V_PER_THREAD,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            t_v + tid * V_PER_THREAD);

                    for (int t = 0; t < T_int; t++) {
                        // Move preloaded "next" → "current"
                        const simd<float, HEAD_DIM> q_cur = q_nxt;
                        const simd<float, HEAD_DIM> k_cur = k_nxt;
                        const simd<float, V_PER_THREAD> v_cur = v_nxt;

                        // Issue loads for t+1 (overlaps with compute below)
                        if (t + 1 < T_int) {
                            // Prefetch t+PREFETCH_DIST
                            if (t + PREFETCH_DIST < T_int) {
                                xmem::lsc_prefetch<sycl::half, HEAD_DIM,
                                    xmem::lsc_data_size::default_size,
                                    xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                    t_q + (int64_t)(1 + PREFETCH_DIST) * qkv_stride);
                                xmem::lsc_prefetch<sycl::half, HEAD_DIM,
                                    xmem::lsc_data_size::default_size,
                                    xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                    t_k + (int64_t)(1 + PREFETCH_DIST) * qkv_stride);
                            }
                            q_nxt = xmem::lsc_block_load<sycl::half, HEAD_DIM,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                t_q + qkv_stride);
                            k_nxt = xmem::lsc_block_load<sycl::half, HEAD_DIM,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                t_k + qkv_stride);
                            v_nxt = xmem::lsc_block_load<sycl::half, V_PER_THREAD,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                t_v + qkv_stride + tid * V_PER_THREAD);
                        }

                        float g_val = block_load<sycl::half, 1>(t_g);
                        const float exp_g = std::exp2(g_val * LOG2E);

                        // State update (all V rows first)
                        #pragma unroll
                        for (int v = 0; v < V_PER_THREAD; v++) {
                            simd<float, HEAD_DIM> st =
                                cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v);
                            st = st * exp_g + k_cur * v_cur[v];
                            cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) = st;
                        }

                        // Dot products (all V rows, after state is updated)
                        const simd<float, HEAD_DIM> q_scaled = q_cur * scale;
                        simd<float, V_PER_THREAD> out_t;
                        #pragma unroll
                        for (int v = 0; v < V_PER_THREAD; v++) {
                            out_t[v] = reduce<float>(
                                cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v) * q_scaled,
                                std::plus<>());
                        }
                        xmem::lsc_block_store<sycl::half, V_PER_THREAD,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                            t_out, simd<sycl::half, V_PER_THREAD>(out_t));

                        t_q += qkv_stride; t_k += qkv_stride; t_v += qkv_stride;
                        t_g += g_stride;   t_out += qkv_stride;
                    }
                }

                done:
                #pragma unroll
                for (int v = 0; v < V_PER_THREAD; v++) {
                    const int vi = tid * V_PER_THREAD + v;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * v))));
                }
            }
        );
    }).wait();
}

// ============================================================
// Kernel 2: Chunked GLA v1 (HBM-only, baseline)
//
// Dispatch: THREADS=32, V=4 → 32*4 = HEAD_DIM = 128
//   WGs = B*H, total threads = WGs × 32 → 100% occupancy
//
// Phase A intra loop loads k[i] and v[i] from HBM for every (j,i) pair.
// Phase B loads k and v from HBM for every c.
// Total k/v HBM traffic per chunk: O(C²) → O(C).  No 'if'. All SIMD.
// ============================================================
template<int CHUNK_C>
void esimd_gla_chunk_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    constexpr int V       = 4;
    constexpr int THREADS = HEAD_DIM / V; // 32
    static_assert(THREADS * V == HEAD_DIM);

    sycl::range<3> global_size(B, H, THREADS);
    sycl::range<3> local_size (1, 1, THREADS);

    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                simd<float, V * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                const int num_chunks = (int)(T / CHUNK_C);
                for (int chunk = 0; chunk < num_chunks; chunk++) {
                    const int t0 = chunk * CHUNK_C;

                    float log_pfx[CHUNK_C + 1];
                    log_pfx[0] = 0.0f;
                    for (int c = 0; c < CHUNK_C; c++) {
                        float gv = block_load<sycl::half, 1>(
                            (sycl::half*)g + base_g + (int64_t)(t0 + c) * g_stride);
                        log_pfx[c + 1] = log_pfx[c] + gv;
                    }
                    const float log_total = log_pfx[CHUNK_C];
                    const float b_total   = std::exp2(log_total * LOG2E);

                    const sycl::half* q_base =
                        (sycl::half*)query + base_qkv + (int64_t)t0 * qkv_stride;
                    const sycl::half* k_base =
                        (sycl::half*)key   + base_qkv + (int64_t)t0 * qkv_stride;
                    const sycl::half* v_base =
                        (sycl::half*)value + base_qkv + (int64_t)t0 * qkv_stride + tid * V;

                    for (int j = 0; j < CHUNK_C; j++) {
                        simd<float, HEAD_DIM> q_j =
                            xmem::lsc_block_load<sycl::half, HEAD_DIM,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                q_base + (size_t)j * (size_t)qkv_stride);
                        q_j *= scale;

                        const float log_pfx_j1 = log_pfx[j + 1];
                        const float bpfx        = std::exp2(log_pfx_j1 * LOG2E);

                        simd<float, V> out_j = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            out_j[r] = bpfx * reduce<float>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) * q_j,
                                std::plus<>());
                        }

                        for (int i = 0; i <= j; i++) {
                            simd<float, HEAD_DIM> k_i =
                                xmem::lsc_block_load<sycl::half, HEAD_DIM,
                                    xmem::lsc_data_size::default_size,
                                    xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                    k_base + (size_t)i * (size_t)qkv_stride);
                            simd<float, V> v_i =
                                xmem::lsc_block_load<sycl::half, V,
                                    xmem::lsc_data_size::default_size,
                                    xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                    v_base + (size_t)i * (size_t)qkv_stride);
                            float qk    = reduce<float>(q_j * k_i, std::plus<>());
                            float decay = std::exp2((log_pfx_j1 - log_pfx[i + 1]) * LOG2E);
                            out_j += (decay * qk) * v_i;
                        }

                        xmem::lsc_block_store<sycl::half, V,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                            (sycl::half*)output + base_qkv
                            + (int64_t)(t0 + j) * qkv_stride + tid * V,
                            simd<sycl::half, V>(out_j));
                    }

                    cur_state *= b_total;
                    for (int c = 0; c < CHUNK_C; c++) {
                        const float bsuf = std::exp2((log_total - log_pfx[c + 1]) * LOG2E);
                        simd<float, HEAD_DIM> ki_fp =
                            xmem::lsc_block_load<sycl::half, HEAD_DIM,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                k_base + (size_t)c * (size_t)qkv_stride);
                        simd<float, V> v_i =
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                v_base + (size_t)c * (size_t)qkv_stride);
                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) +=
                                (bsuf * (float)v_i[r]) * ki_fp;
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM))));
                }
            }
        );
    }).wait();
}

// ============================================================
// Kernel 3: Chunked GLA v2 — SLM-staged K/V/Q
//
// Dispatch: THREADS=32, V=4 (same as v1 — 100% occupancy)
//
// SLM layout per WG (3 × CHUNK_C × HD × 2 bytes):
//   OFF_K = 0                  : k_chunk[CHUNK_C, HD] in FP16
//   OFF_V = CHUNK_C*HD*2       : v_chunk[CHUNK_C, HD] in FP16  (all threads' V-rows)
//   OFF_Q = CHUNK_C*HD*4       : q_chunk[CHUNK_C, HD] in FP16
//
//   CHUNK_C=16: SLM = 3×16×128×2 = 12 KB  ✓ (< 64KB)
//   CHUNK_C=32: SLM = 24 KB  ✓
//   CHUNK_C=64: SLM = 48 KB  ✓
//
// Cooperative preload (all THREADS cooperate, 2 barriers per chunk):
//   Thread tid loads V=4 contiguous elements of each K/V/Q row at column tid*V.
//   barrier() after preload; barrier() after Phase B (before next preload).
//
// Phase A inner-i loop: reads k_i (HD=128 half) and v_i (V=4 half) from SLM.
//   SLM BW (~10 TB/s) vs HBM (~520 GB/s) → ~20× faster than v1 for intra accesses.
//   Memory traffic reduction:
//     k intra: C*(C+1)/2 HBM loads → C cooperative HBM loads + SLM-only hot loop
//     v intra: same reduction
//     Phase B k+v: C HBM loads → 0 (reuse preloaded SLM)
//
// Phase B: reuses SLM k_chunk and v_chunk — zero extra HBM loads.
//
// GRF budget (any CHUNK_C, since K/V/Q now in SLM not GRF):
//   cur_state: V*HD*4 = 2048 bytes
//   log_pfx[CHUNK_C+1]: ≤ 260 bytes
//   q_j, k_i: HD*4 = 512 bytes each (temp, reused per iter)
//   v_i, out_j: V*4 = 16 bytes each
//   Total: ~3.4 KB << 16 KB → zero spill for all CHUNK_C
// ============================================================
template<int CHUNK_C>
void esimd_gla_chunk_v2_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    constexpr int V       = 4;
    constexpr int THREADS = HEAD_DIM / V; // 32
    static_assert(THREADS * V == HEAD_DIM);

    // SLM offsets (byte)
    constexpr uint32_t OFF_K  = 0u;
    constexpr uint32_t OFF_V  = (uint32_t)(CHUNK_C * HEAD_DIM * 2);
    constexpr uint32_t OFF_Q  = (uint32_t)(CHUNK_C * HEAD_DIM * 4);
    constexpr uint32_t SLM_SZ = (uint32_t)(CHUNK_C * HEAD_DIM * 6); // 3 arrays × C×HD×2

    sycl::range<3> global_size(B, H, THREADS);
    sycl::range<3> local_size (1, 1, THREADS);

    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                slm_init(SLM_SZ);

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                // cur_state: row-major [V=4, HD=128], FP32, 2048 bytes GRF
                simd<float, V * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                // Load initial state (FP16 → FP32)
                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                const int num_chunks = (int)(T / CHUNK_C);

                for (int chunk = 0; chunk < num_chunks; chunk++) {
                    const int t0 = chunk * CHUNK_C;

                    // --- Log-prefix sums (scalar, once per chunk) ---
                    float log_pfx[CHUNK_C + 1];
                    log_pfx[0] = 0.0f;
                    for (int c = 0; c < CHUNK_C; c++) {
                        float gv = block_load<sycl::half, 1>(
                            (sycl::half*)g + base_g + (int64_t)(t0 + c) * g_stride);
                        log_pfx[c + 1] = log_pfx[c] + gv;
                    }
                    const float log_total = log_pfx[CHUNK_C];
                    const float b_total   = std::exp2(log_total * LOG2E);

                    // Chunk-local HBM base pointers (no tid offset — preload full rows)
                    const sycl::half* q_base =
                        (sycl::half*)query + base_qkv + (int64_t)t0 * qkv_stride;
                    const sycl::half* k_base =
                        (sycl::half*)key   + base_qkv + (int64_t)t0 * qkv_stride;
                    const sycl::half* v_base =
                        (sycl::half*)value + base_qkv + (int64_t)t0 * qkv_stride;

                    // --- Cooperative preload K, V, Q into SLM ---
                    // Thread tid covers columns [tid*V, (tid+1)*V) = V=4 half per row.
                    // All THREADS=32 threads × V=4 cols = 128 = HEAD_DIM → full row per c.
                    // Runtime loop over c (CHUNK_C iters), no 'if', no unroll needed.
                    for (int c = 0; c < CHUNK_C; c++) {
                        // SLM byte offset for this thread's columns in row c
                        const uint32_t col_off = (uint32_t)(tid * V) * 2u; // in bytes
                        const uint32_t row_off = (uint32_t)(c * HEAD_DIM) * 2u;

                        slm_block_store<sycl::half, V>(
                            OFF_K + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                k_base + (size_t)c * qkv_stride + tid * V));

                        slm_block_store<sycl::half, V>(
                            OFF_V + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                v_base + (size_t)c * qkv_stride + tid * V));

                        slm_block_store<sycl::half, V>(
                            OFF_Q + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                q_base + (size_t)c * qkv_stride + tid * V));
                    }
                    barrier(); // all threads have written K, V, Q to SLM

                    // --- Phase A: Output per token j ---
                    // q_j from SLM; k_i, v_i from SLM in inner i-loop.
                    // All SIMD: 128-wide mul+reduce for dot, V=4-wide fma for output.
                    // No 'if', no runtime branch.
                    for (int j = 0; j < CHUNK_C; j++) {
                        // Load q_j from SLM: full HD=128 half (256 bytes)
                        const uint32_t q_off = OFF_Q + (uint32_t)(j * HEAD_DIM) * 2u;
                        simd<float, HEAD_DIM> q_j =
                            slm_block_load<sycl::half, HEAD_DIM>(q_off);
                        q_j *= scale;

                        const float log_pfx_j1 = log_pfx[j + 1];
                        const float bpfx        = std::exp2(log_pfx_j1 * LOG2E);

                        // Cross contribution: bpfx × state[r,:] · q_j  for r=0..V-1
                        simd<float, V> out_j = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            out_j[r] = bpfx * reduce<float>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) * q_j,
                                std::plus<>());
                        }

                        // Intra contribution: sum_{i=0..j} decay(j,i) × (q_j · k_i) × v_i
                        // k_i and v_i are read from SLM (no HBM load in hot loop).
                        for (int i = 0; i <= j; i++) {
                            const uint32_t k_off = OFF_K + (uint32_t)(i * HEAD_DIM) * 2u;
                            const uint32_t v_off = OFF_V + (uint32_t)(i * HEAD_DIM + tid * V) * 2u;

                            // SIMD<float,128>: 128-wide multiply + reduce → scalar dot
                            simd<float, HEAD_DIM> k_i =
                                slm_block_load<sycl::half, HEAD_DIM>(k_off);
                            // SIMD<float,4>: this thread's V=4 elements of v[i]
                            simd<float, V> v_i =
                                slm_block_load<sycl::half, V>(v_off);

                            float qk    = reduce<float>(q_j * k_i, std::plus<>());
                            float decay = std::exp2((log_pfx_j1 - log_pfx[i + 1]) * LOG2E);
                            // SIMD<float,4> fma — broadcast (decay*qk) scalar × SIMD v_i
                            out_j += (decay * qk) * v_i;
                        }

                        xmem::lsc_block_store<sycl::half, V,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                            (sycl::half*)output + base_qkv
                                + (int64_t)(t0 + j) * qkv_stride + tid * V,
                            simd<sycl::half, V>(out_j));
                    }

                    // --- Phase B: State update (SIMD rank-1, k+v from SLM) ---
                    // h_new[r,k] = b_total*h_old[r,k] + sum_c bsuf[c]*v[c,r]*k[c,k]
                    // Reuses k_chunk and v_chunk already in SLM — zero HBM reads.
                    cur_state *= b_total;
                    for (int c = 0; c < CHUNK_C; c++) {
                        const float bsuf  = std::exp2((log_total - log_pfx[c + 1]) * LOG2E);
                        const uint32_t k_off = OFF_K + (uint32_t)(c * HEAD_DIM) * 2u;
                        const uint32_t v_off = OFF_V + (uint32_t)(c * HEAD_DIM + tid * V) * 2u;

                        simd<float, HEAD_DIM> ki =
                            slm_block_load<sycl::half, HEAD_DIM>(k_off);
                        simd<float, V> v_i =
                            slm_block_load<sycl::half, V>(v_off);

                        // SIMD<float,128> fma per V row — compile-time select offset (r unrolled)
                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) +=
                                (bsuf * (float)v_i[r]) * ki;
                        }
                    }

                    barrier(); // release SLM for next chunk's preload

                } // end chunk loop

                // Store final state (FP32 → FP16)
                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM))));
                }
            }
        );
    }).wait();
}

// ============================================================
// Kernel 4: Chunked GLA v3 — DPAS for QK^T (C=16 only)
//
// QK^T[16,16] = Q[16,128] @ K^T[128,16] via XMX DPAS
//   replaces the serial O(C²) XVE dot-product loop in v2's Phase A.
//
// DPAS tiling (FP16, SD=8 → 16 K-elements per call):
//   a_tile: simd<half,128> = Q sub-tile [8 rows × 16 K-cols], from SLM
//   b_tile: simd<half,256> = K^T sub-tile [16 K-rows × 16 N-cols], VNNI-packed
//           K is in SLM as [C=16, HD=128] row-major.
//           K^T[k, i] = K[i, k]. For b_tile VNNI: need K[i, k] gathered with
//           i as 16 lanes, k-pairs as VS=8 → slm_gather<uint32_t, 16, 8>.
//           SOA: result[k_pair*16+i] = uint32{K[i,2*kp], K[i,2*kp+1]} → VNNI ✓
//   acc: simd<float,128> = QK^T sub-tile [8 M-rows × 16 N-cols], FP32 accumulate
//
// Tiles needed: M-tiles=2 (16/8), N-tiles=1 (16/16), K-tiles=8 (128/16)
//   = 16 DPAS calls per chunk  (vs 136 XVE dot products in v2)
//
// After DPAS: apply causal decay mask to QK^T, then multiply by V:
//   out[j, tid*V+r] = sum_i QK_masked[j,i] * v[i, tid*V+r]
//   This is [16×V] = [16×16] @ [16×V], done with XVE since V=4.
//
// SLM layout: same as v2 (K, V, Q preloaded cooperatively)
// GRF: cur_state(2KB) + QK^T acc tiles (2×128 float=1KB) + temps ≈ 4KB
// ============================================================
template<int CHUNK_C, int MAX_PHASE = 3>
void esimd_gla_chunk_v3_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(CHUNK_C == 16, "v3 DPAS kernel requires CHUNK_C=16");
    constexpr int V       = 4;
    constexpr int THREADS = HEAD_DIM / V; // 32
    static_assert(THREADS * V == HEAD_DIM);

    // SLM offsets (byte)
    constexpr uint32_t OFF_K  = 0u;
    constexpr uint32_t OFF_V  = (uint32_t)(CHUNK_C * HEAD_DIM * 2);
    constexpr uint32_t OFF_Q  = (uint32_t)(CHUNK_C * HEAD_DIM * 4);
    constexpr uint32_t SLM_SZ = (uint32_t)(CHUNK_C * HEAD_DIM * 6);

    sycl::range<3> global_size(B, H, THREADS);
    sycl::range<3> local_size (1, 1, THREADS);

    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                slm_init(SLM_SZ);

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                simd<float, V * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                // Load initial state
                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                const int num_chunks = (int)(T / CHUNK_C);

                for (int chunk = 0; chunk < num_chunks; chunk++) {
                    const int t0 = chunk * CHUNK_C;

                    // Log-prefix sums
                    float log_pfx[CHUNK_C + 1];
                    log_pfx[0] = 0.0f;
                    for (int c = 0; c < CHUNK_C; c++) {
                        float gv = block_load<sycl::half, 1>(
                            (sycl::half*)g + base_g + (int64_t)(t0 + c) * g_stride);
                        log_pfx[c + 1] = log_pfx[c] + gv;
                    }
                    const float log_total = log_pfx[CHUNK_C];
                    const float b_total   = std::exp2(log_total * LOG2E);

                    const sycl::half* q_base =
                        (sycl::half*)query + base_qkv + (int64_t)t0 * qkv_stride;
                    const sycl::half* k_base =
                        (sycl::half*)key   + base_qkv + (int64_t)t0 * qkv_stride;
                    const sycl::half* v_base =
                        (sycl::half*)value + base_qkv + (int64_t)t0 * qkv_stride;

                    // Cooperative preload (same as v2)
                    for (int c = 0; c < CHUNK_C; c++) {
                        const uint32_t col_off = (uint32_t)(tid * V) * 2u;
                        const uint32_t row_off = (uint32_t)(c * HEAD_DIM) * 2u;

                        slm_block_store<sycl::half, V>(
                            OFF_K + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                k_base + (size_t)c * qkv_stride + tid * V));
                        slm_block_store<sycl::half, V>(
                            OFF_V + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                v_base + (size_t)c * qkv_stride + tid * V));
                        slm_block_store<sycl::half, V>(
                            OFF_Q + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                q_base + (size_t)c * qkv_stride + tid * V));
                    }
                    barrier();

                    // ─── Phase A: DPAS QK^T[16,16] = Q[16,128] @ K^T[128,16] ───
                    //
                    // QK^T[j,i] = sum_k Q[j,k]*K[i,k] = sum_k Q[j,k]*K^T[k,i]
                    //
                    // DPAS: dpas<8,8,float,float,half,half>(acc, b_vnni, a_rowmaj)
                    //   a_tile: [8M × 16K] = Q sub-tile from SLM (row-major)
                    //   b_tile: [16K × 16N] = K^T sub-tile, VNNI from SLM gather
                    //   acc:    [8M × 16N]  = QK^T sub-tile, FP32
                    //
                    // M-tiles: 2 (rows 0-7, 8-15), K-tiles: 8 (K=0..127 step 16)
                    // N-tiles: 1 (CHUNK_C=16 fits in one N-tile)

                    // QK^T accumulators: 2 M-tiles × 1 N-tile = 2 × (8×16) float
                    simd<float, 8 * 16> qk_acc0(0.0f); // rows j=0..7
                    simd<float, 8 * 16> qk_acc1(0.0f); // rows j=8..15

                    if constexpr (MAX_PHASE >= 1) {
                    // K SLM gather offsets: 16 i-lanes, each pointing to K[i, k_start]
                    // K in SLM at OFF_K: K[i, k] at byte offset = (i*HD + k)*2
                    // For slm_gather<uint32_t, 16, 8>:
                    //   offset[i] = (i * HD + k_start) * sizeof(half)
                    //              = (i * 128 + k_start) * 2
                    //   Gathers 8 uint32 per lane = 16 fp16 K-elements per lane
                    //   SOA: result[kp*16+i] = uint32{K[i, k_start+2*kp], K[i, k_start+2*kp+1]}
                    //        = VNNI format for K^T[k,i] ✓
                    simd<uint32_t, 16> k_gather_base;
                    #pragma unroll
                    for (int i = 0; i < 16; i++)
                        k_gather_base[i] = OFF_K + (uint32_t)(i * HEAD_DIM) * 2u;

                    #pragma unroll
                    for (int kt = 0; kt < 8; kt++) {
                        const uint32_t k_start = (uint32_t)(kt * 16);

                        // a_tile: Q[m_start..m_start+7, k_start..k_start+15] from SLM
                        // Q in SLM at OFF_Q: Q[j, k] at byte (j*HD + k)*2
                        simd<sycl::half, 8 * 16> a_tile0 = slm_block_load<sycl::half, 128>(
                            OFF_Q + (uint32_t)(0 * HEAD_DIM + k_start) * 2u);
                        // But wait: slm_block_load is contiguous. Q[0, k_start..k_start+15]
                        // is at Q row 0, offset k_start. But Q rows have HD=128 stride.
                        // For a_tile[m*16+k] = Q[m, k_start+k], we need 8 rows × 16 cols.
                        // Contiguous load won't work since rows are 128-apart, not 16-apart.
                        // Need to load row by row or use 2D load from SLM somehow.

                        // Actually SLM doesn't support 2D load. Load row by row:
                        simd<sycl::half, 128> a0;
                        #pragma unroll
                        for (int m = 0; m < 8; m++) {
                            // Load 16 half from Q[m, k_start..k_start+15]
                            simd<sycl::half, 16> row = slm_block_load<sycl::half, 16>(
                                OFF_Q + (uint32_t)(m * HEAD_DIM + k_start) * 2u);
                            a0.template select<16, 1>(m * 16) = row;
                        }
                        simd<sycl::half, 128> a1;
                        #pragma unroll
                        for (int m = 0; m < 8; m++) {
                            simd<sycl::half, 16> row = slm_block_load<sycl::half, 16>(
                                OFF_Q + (uint32_t)((8 + m) * HEAD_DIM + k_start) * 2u);
                            a1.template select<16, 1>(m * 16) = row;
                        }

                        // b_tile: K^T[k_start..k_start+15, 0..15] VNNI
                        // via slm_gather: 16 i-lanes, VS=8 uint32 per lane
                        simd<uint32_t, 16> k_offsets = k_gather_base + k_start * 2u;
                        simd<sycl::half, 256> b_tile;
                        // slm_gather<T, N, VS>: returns simd<T, N>, offsets = simd<uint32_t, N/VS>
                        // We want 128 uint32 (= 256 half), VS=8, so N=128, offsets = simd<uint32_t,16>
                        b_tile.template bit_cast_view<uint32_t>() =
                            slm_gather<uint32_t, 128, 8>(k_offsets);

                        // DPAS: acc += a_tile @ b_tile
                        qk_acc0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            qk_acc0, b_tile, a0);
                        qk_acc1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            qk_acc1, b_tile, a1);
                    }
                    // qk_acc0[j*16+i] = QK^T[j, i] for j=0..7, i=0..15 (FP32)
                    // qk_acc1[j*16+i] = QK^T[j+8, i] for j=0..7, i=0..15
                    } // end Phase 1 (QK^T DPAS)

                    // Apply scale, causal mask + decay, then multiply by V
                    // out[j, tid*V+r] = cross[j,r] + sum_i (causal_decay[j,i] * QK^T[j,i] * v[i,r])
                    if constexpr (MAX_PHASE >= 2) {
                    for (int j = 0; j < CHUNK_C; j++) {
                        const float log_pfx_j1 = log_pfx[j + 1];
                        const float bpfx       = std::exp2(log_pfx_j1 * LOG2E);

                        // Cross contribution
                        simd<float, HEAD_DIM> q_j =
                            slm_block_load<sycl::half, HEAD_DIM>(
                                OFF_Q + (uint32_t)(j * HEAD_DIM) * 2u);
                        q_j *= scale;

                        simd<float, V> out_j = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            out_j[r] = bpfx * reduce<float>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) * q_j,
                                std::plus<>());
                        }

                        // Intra contribution using DPAS-computed QK^T
                        // Extract QK^T[j, 0..15] from the concatenated acc tiles
                        // No 'if': index into the 256-element concatenation
                        // qk_full[0..127] = qk_acc0 (j=0..7), [128..255] = qk_acc1 (j=8..15)
                        // qk_row = qk_full[j*16 .. j*16+15]
                        // j*16 is a runtime offset into a 256-float vector.
                        // Use merge: both selects are always executed, pick the right one.
                        simd<float, 16> qk_row0 = qk_acc0.template select<16, 1>((j & 7) * 16);
                        simd<float, 16> qk_row1 = qk_acc1.template select<16, 1>((j & 7) * 16);
                        // Branchless select: j < 8 → use qk_row0, else qk_row1
                        simd_mask<16> use_hi(j >= 8);
                        simd<float, 16> qk_row = merge(qk_row1, qk_row0, use_hi);

                        // Apply scale and causal decay, accumulate with V
                        for (int i = 0; i <= j; i++) {
                            float qk_val = qk_row[i] * scale;
                            float decay  = std::exp2((log_pfx_j1 - log_pfx[i + 1]) * LOG2E);
                            simd<float, V> v_i = slm_block_load<sycl::half, V>(
                                OFF_V + (uint32_t)(i * HEAD_DIM + tid * V) * 2u);
                            out_j += (decay * qk_val) * v_i;
                        }

                        xmem::lsc_block_store<sycl::half, V,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                            (sycl::half*)output + base_qkv
                                + (int64_t)(t0 + j) * qkv_stride + tid * V,
                            simd<sycl::half, V>(out_j));
                    }
                    } // end Phase 2 (Cross+Intra)

                    // Phase B: State update (same as v2)
                    if constexpr (MAX_PHASE >= 3) {
                    cur_state *= b_total;
                    for (int c = 0; c < CHUNK_C; c++) {
                        const float bsuf  = std::exp2((log_total - log_pfx[c + 1]) * LOG2E);
                        const uint32_t k_off = OFF_K + (uint32_t)(c * HEAD_DIM) * 2u;
                        const uint32_t v_off = OFF_V + (uint32_t)(c * HEAD_DIM + tid * V) * 2u;

                        simd<float, HEAD_DIM> ki =
                            slm_block_load<sycl::half, HEAD_DIM>(k_off);
                        simd<float, V> v_i =
                            slm_block_load<sycl::half, V>(v_off);

                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) +=
                                (bsuf * (float)v_i[r]) * ki;
                        }
                    }
                    } // end Phase 3 (State update)

                    barrier();
                }

                // Store final state
                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM))));
                }
            }
        );
    }).wait();
}

// ============================================================
// Kernel 5: Chunked GLA v4 — Full DPAS: QK^T + Cross + Score×V
//
// C=64, THREADS=32, V=4 (100% occupancy)
//
// SLM layout (64 KB total):
//   OFF_K  = 0:     K[C=64, D=128] FP16 = 16 KB
//   OFF_V  = 16384: V[C=64, D=128] FP16 = 16 KB
//   OFF_Q  = 32768: Q[C=64, D=128] FP16 = 16 KB
//   OFF_QK = 49152: QK^T[C=64, C=64] FP32 = 16 KB
//
// Phase 1: Cooperative preload Q, K, V → SLM  [barrier]
// Phase 2: Cooperative QK^T DPAS: 32 tiles for 32 threads → SLM  [barrier]
// Phase 3: Cross-chunk DPAS: state_fp16[V,D] @ Q^T[D,C] → GRF
// Phase 4: Intra score×V: outer-product XVE loop reading QK^T from SLM
// Phase 5: State update: XVE rank-C (k from SLM)
// Phase 6: [barrier]
//
// QK^T DPAS: Q[C,D] @ K^T[D,C] = [64,128] @ [128,64]
//   8 M-tiles × 4 N-tiles × 8 K-tiles = 256 DPAS calls / 32 threads = 8/thread
//   K^T VNNI via slm_gather: K[i, k_start..k_start+15] → SOA = VNNI ✓
//
// Cross DPAS: state_fp16[4,D] @ Q^T[D,C] → [4,C]
//   M=4(pad8) × 8 K-tiles × 4 N-tiles = 32 DPAS calls/thread
//   Q^T VNNI via slm_gather (same trick as K^T)
//
// GRF: state(2KB) + cross_result(1KB) + log_pfx(260B) + temps ~2KB = ~5.3KB << 16KB
// ============================================================
template<int CHUNK_C, int MAX_PHASE = 4>
void esimd_gla_chunk_v4_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(CHUNK_C == 64, "v4 kernel requires CHUNK_C=64");
    constexpr int V       = 4;
    constexpr int THREADS = HEAD_DIM / V; // 32
    constexpr int C       = CHUNK_C;      // 64
    static_assert(THREADS * V == HEAD_DIM);

    // SLM offsets (bytes)
    constexpr uint32_t OFF_K  = 0u;
    constexpr uint32_t OFF_V  = (uint32_t)(C * HEAD_DIM * 2);              // 16384
    constexpr uint32_t OFF_Q  = (uint32_t)(C * HEAD_DIM * 4);              // 32768
    constexpr uint32_t OFF_QK = (uint32_t)(C * HEAD_DIM * 6);              // 49152
    constexpr uint32_t SLM_SZ = OFF_QK + (uint32_t)(C * C * 4);           // 65536 = 64KB

    sycl::range<3> global_size(B, H, THREADS);
    sycl::range<3> local_size (1, 1, THREADS);

    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                slm_init(SLM_SZ);

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                // State: [V=4, D=128] FP32, 2KB GRF
                simd<float, V * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                // Load initial state (FP16 → FP32)
                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                const int num_chunks = (int)(T / C);

                // Cooperative QK^T tile assignment: 8 M-tiles × 4 N-tiles = 32 = THREADS
                const int qk_m_tile = tid / 4;   // 0..7
                const int qk_n_tile = tid % 4;   // 0..3
                const int qk_m_start = qk_m_tile * 8;
                const int qk_n_start = qk_n_tile * 16;

                // K^T gather base offsets for QK^T DPAS (N-lanes = key positions i=0..15)
                simd<uint32_t, 16> k_gather_base;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    k_gather_base[i] = OFF_K + (uint32_t)((qk_n_start + i) * HEAD_DIM) * 2u;

                for (int chunk = 0; chunk < num_chunks; chunk++) {
                    const int t0 = chunk * C;

                    // ─── Phase 1: Cooperative preload K, V, Q → SLM ───
                    for (int c = 0; c < C; c++) {
                        const uint32_t col_off = (uint32_t)(tid * V) * 2u;
                        const uint32_t row_off = (uint32_t)(c * HEAD_DIM) * 2u;

                        slm_block_store<sycl::half, V>(
                            OFF_K + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                (sycl::half*)key + base_qkv + (int64_t)(t0+c) * qkv_stride + tid * V));
                        slm_block_store<sycl::half, V>(
                            OFF_V + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                (sycl::half*)value + base_qkv + (int64_t)(t0+c) * qkv_stride + tid * V));
                        slm_block_store<sycl::half, V>(
                            OFF_Q + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                (sycl::half*)query + base_qkv + (int64_t)(t0+c) * qkv_stride + tid * V));
                    }
                    barrier();

                    // ─── Log-prefix sums (scalar) ───
                    float log_pfx[C + 1];
                    log_pfx[0] = 0.0f;
                    for (int c = 0; c < C; c++) {
                        float gv = block_load<sycl::half, 1>(
                            (sycl::half*)g + base_g + (int64_t)(t0 + c) * g_stride);
                        log_pfx[c + 1] = log_pfx[c] + gv;
                    }
                    const float log_total = log_pfx[C];
                    const float b_total   = std::exp2(log_total * LOG2E);

                    // ─── Phase 2: Cooperative QK^T DPAS ───
                    if constexpr (MAX_PHASE >= 1) {
                    // Each thread computes one [8×16] tile of QK^T[C,C]
                    // QK^T[j,i] = sum_k Q[j,k]*K[i,k]
                    simd<float, 8 * 16> qk_acc(0.0f);

                    #pragma unroll
                    for (int kt = 0; kt < 8; kt++) {
                        const uint32_t k_start = (uint32_t)(kt * 16);

                        // A tile: Q[qk_m_start..+7, k_start..+15] from SLM, row by row
                        simd<sycl::half, 128> a_tile;
                        #pragma unroll
                        for (int m = 0; m < 8; m++) {
                            a_tile.template select<16, 1>(m * 16) =
                                slm_block_load<sycl::half, 16>(
                                    OFF_Q + (uint32_t)((qk_m_start + m) * HEAD_DIM + k_start) * 2u);
                        }

                        // B tile: K^T VNNI via slm_gather
                        simd<uint32_t, 16> k_offsets = k_gather_base + k_start * 2u;
                        simd<sycl::half, 256> b_tile;
                        b_tile.template bit_cast_view<uint32_t>() =
                            slm_gather<uint32_t, 128, 8>(k_offsets);

                        qk_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            qk_acc, b_tile, a_tile);
                    }

                    // Store QK^T tile to SLM: [8 rows × 16 cols] FP32
                    #pragma unroll
                    for (int m = 0; m < 8; m++) {
                        slm_block_store<float, 16>(
                            OFF_QK + (uint32_t)((qk_m_start + m) * C + qk_n_start) * 4u,
                            qk_acc.template select<16, 1>(m * 16));
                    }
                    } // end Phase 2
                    barrier(); // QK^T now fully in SLM

                    // ─── Phase 3: Cross-chunk DPAS ───
                    // cross_result[v, j] = sum_k state[v,k] * Q[j,k]  (v=0..3, j=0..63)
                    // = state_fp16[4,128] @ Q^T[128,64] → [4,64]
                    // DPAS: M=4(pad8), K=128(8 tiles), N=64(4 tiles) = 32 calls
                    simd<float, V * C> cross_result(0.0f); // [4, 64] = 256 float

                    if constexpr (MAX_PHASE >= 2) {
                    // Convert state to FP16 (for A operand)
                    // Process 4 N-tiles of Q^T
                    for (int nt = 0; nt < 4; nt++) {
                        const int n_start = nt * 16;
                        simd<float, 8 * 16> cross_acc(0.0f);

                        // Q^T gather base: Q[n_start+j, k_start] for j=0..15
                        simd<uint32_t, 16> q_gather_base;
                        #pragma unroll
                        for (int j = 0; j < 16; j++)
                            q_gather_base[j] = OFF_Q + (uint32_t)((n_start + j) * HEAD_DIM) * 2u;

                        #pragma unroll
                        for (int kt = 0; kt < 8; kt++) {
                            const uint32_t k_start = (uint32_t)(kt * 16);

                            // A tile: state_fp16[0..7, k_start..+15] (rows 4-7 = 0)
                            simd<sycl::half, 128> a_tile(0);
                            #pragma unroll
                            for (int m = 0; m < V; m++) {
                                a_tile.template select<16, 1>(m * 16) = simd<sycl::half, 16>(
                                    cur_state.template select<16, 1>(m * HEAD_DIM + k_start));
                            }
                            // rows V..7 already zero

                            // B tile: Q^T VNNI via slm_gather
                            simd<uint32_t, 16> q_offsets = q_gather_base + k_start * 2u;
                            simd<sycl::half, 256> b_tile;
                            b_tile.template bit_cast_view<uint32_t>() =
                                slm_gather<uint32_t, 128, 8>(q_offsets);

                            cross_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                cross_acc, b_tile, a_tile);
                        }

                        // Extract rows 0..V-1 from cross_acc[8,16]
                        #pragma unroll
                        for (int v = 0; v < V; v++) {
                            cross_result.template select<16, 1>(v * C + n_start) =
                                cross_acc.template select<16, 1>(v * 16);
                        }
                    }
                    } // end Phase 3

                    // ─── Phase 4: Output computation ───
                    if constexpr (MAX_PHASE >= 3) {
                    // For each token j: out = cross + intra
                    // Cross: bpfx * cross_result (from DPAS Phase 3)
                    // Intra: sum_{i<=j} decay(j,i) * QK^T[j,i] * scale * V[i]
                    // Decay ratio: exp2((log_pfx[j+1]-log_pfx[i+1]) * LOG2E)
                    //   stays in [0,1] for j>=i → no overflow
                    for (int j = 0; j < C; j++) {
                        const float log_pfx_j1 = log_pfx[j + 1];
                        const float bpfx       = std::exp2(log_pfx_j1 * LOG2E);

                        // Cross contribution (from DPAS result, needs scale)
                        simd<float, V> out_j;
                        #pragma unroll
                        for (int v = 0; v < V; v++)
                            out_j[v] = bpfx * scale * cross_result[v * C + j];

                        // Intra: load QK^T row, apply per-element decay
                        simd<float, 32> qk_lo = slm_block_load<float, 32>(
                            OFF_QK + (uint32_t)(j * C) * 4u);
                        simd<float, 32> qk_hi = slm_block_load<float, 32>(
                            OFF_QK + (uint32_t)(j * C + 32) * 4u);
                        qk_lo *= scale;
                        qk_hi *= scale;

                        // Score × V with per-element decay (safe: decay ∈ [0,1])
                        for (int i = 0; i <= j; i++) {
                            float decay = std::exp2((log_pfx_j1 - log_pfx[i + 1]) * LOG2E);
                            float qk_val = ((i < 32) ? qk_lo[i] : qk_hi[i - 32]) * decay;
                            simd<float, V> v_i = slm_block_load<sycl::half, V>(
                                OFF_V + (uint32_t)(i * HEAD_DIM + tid * V) * 2u);
                            out_j += qk_val * v_i;
                        }

                        xmem::lsc_block_store<sycl::half, V,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                            (sycl::half*)output + base_qkv
                                + (int64_t)(t0 + j) * qkv_stride + tid * V,
                            simd<sycl::half, V>(out_j));
                    }
                    } // end Phase 4

                    // ─── Phase 5: State update (XVE rank-C) ───
                    if constexpr (MAX_PHASE >= 4) {
                    cur_state *= b_total;
                    for (int c = 0; c < C; c++) {
                        const float bsuf = std::exp2((log_total - log_pfx[c + 1]) * LOG2E);
                        simd<float, HEAD_DIM> ki =
                            slm_block_load<sycl::half, HEAD_DIM>(
                                OFF_K + (uint32_t)(c * HEAD_DIM) * 2u);
                        simd<float, V> v_i =
                            slm_block_load<sycl::half, V>(
                                OFF_V + (uint32_t)(c * HEAD_DIM + tid * V) * 2u);

                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) +=
                                (bsuf * (float)v_i[r]) * ki;
                        }
                    }
                    } // end Phase 5

                    barrier(); // release SLM for next chunk
                }

                // Store final state (FP32 → FP16)
                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM))));
                }
            }
        );
    }).wait();
}

// ============================================================
// Kernel 6: Chunked GLA v5 — Score×V via DPAS (Phase 4 optimization)
//
// Same as v4 but replaces the O(C²) scalar Phase 4 with:
//   Phase 3b: Store cross_result to SLM at OFF_Q (replaces Q)
//   Phase 4a: Prepare masked+decayed score matrix as FP16
//   Phase 4b: DPAS GEMM: score[C,C] @ V[C,D] → out[C,D]
//
// SLM layout after Phase 3:
//   OFF_K  = 0:     K[64,128] FP16 = 16KB (for Phase 5 state update)
//   OFF_V  = 16384: V[64,128] FP16 = 16KB (for Phase 4b + Phase 5)
//   OFF_Q  = 32768: cross[64,128] FP16 = 16KB (replaces Q after Phase 3)
//   OFF_QK = 49152: score[64,64] FP16 = 8KB (replaces QK^T after Phase 4a)
//
// Score×V DPAS tile assignment:
//   8 M-tiles(j) × 8 N-tiles(d) = 64 output tiles
//   32 threads → 2 tiles/thread: sv_n_tile=tid%8, sv_m_pair=tid/8
//   Each thread: 2 M-tiles × 1 N-tile × 4 K-steps = 8 DPAS calls
// ============================================================
template<int CHUNK_C>
void esimd_gla_chunk_v5_kernel(
    uint8_t* query, uint8_t* key, uint8_t* value, uint8_t* g,
    uint8_t* initial_state, uint8_t* output,
    int64_t B, int64_t T, int64_t H, int64_t D, float scale,
    sycl::queue& q_sycl)
{
    static_assert(CHUNK_C == 64, "v5 kernel requires CHUNK_C=64");
    constexpr int V       = 4;
    constexpr int THREADS = HEAD_DIM / V; // 32
    constexpr int C       = CHUNK_C;      // 64

    constexpr uint32_t OFF_K  = 0u;
    constexpr uint32_t OFF_V  = (uint32_t)(C * HEAD_DIM * 2);              // 16384
    constexpr uint32_t OFF_Q  = (uint32_t)(C * HEAD_DIM * 4);              // 32768
    constexpr uint32_t OFF_QK = (uint32_t)(C * HEAD_DIM * 6);              // 49152
    constexpr uint32_t SLM_SZ = OFF_QK + (uint32_t)(C * C * 4);           // 65536

    sycl::range<3> global_size(B, H, THREADS);
    sycl::range<3> local_size (1, 1, THREADS);

    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                slm_init(SLM_SZ);

                const int b   = item.get_group(0);
                const int h   = item.get_group(1);
                const int tid = item.get_local_id(2);

                simd<float, V * HEAD_DIM> cur_state;

                const int64_t qkv_stride = H * D;
                const int64_t g_stride   = H;
                const int64_t base_qkv   = (int64_t)b * T * qkv_stride + (int64_t)h * D;
                const int64_t base_g     = (int64_t)b * T * g_stride + h;
                const int64_t base_s     = (int64_t)b * H * D * D + (int64_t)h * D * D;

                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) =
                        xmem::lsc_block_load<sycl::half, HEAD_DIM,
                            xmem::lsc_data_size::default_size,
                            xmem::cache_hint::cached, xmem::cache_hint::cached>(
                            (sycl::half*)initial_state + base_s + vi * D);
                }

                const int num_chunks = (int)(T / C);

                // QK^T tile assignment (same as v4)
                const int qk_m_tile = tid / 4;
                const int qk_n_tile = tid % 4;
                const int qk_m_start = qk_m_tile * 8;
                const int qk_n_start = qk_n_tile * 16;

                simd<uint32_t, 16> k_gather_base;
                #pragma unroll
                for (int i = 0; i < 16; i++)
                    k_gather_base[i] = OFF_K + (uint32_t)((qk_n_start + i) * HEAD_DIM) * 2u;

                // Score×V tile assignment
                const int sv_n_tile  = tid % 8;         // 0..7
                const int sv_m_pair  = tid / 8;         // 0..3
                const int sv_n_start = sv_n_tile * 16;  // N-dimension offset in D
                const int sv_m0      = sv_m_pair * 2;   // first M-tile index
                const int sv_m1      = sv_m_pair * 2 + 1;

                for (int chunk = 0; chunk < num_chunks; chunk++) {
                    const int t0 = chunk * C;

                    // ─── Phase 1: Cooperative preload K, V, Q → SLM ───
                    for (int c = 0; c < C; c++) {
                        const uint32_t col_off = (uint32_t)(tid * V) * 2u;
                        const uint32_t row_off = (uint32_t)(c * HEAD_DIM) * 2u;

                        slm_block_store<sycl::half, V>(
                            OFF_K + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                (sycl::half*)key + base_qkv + (int64_t)(t0+c) * qkv_stride + tid * V));
                        slm_block_store<sycl::half, V>(
                            OFF_V + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                (sycl::half*)value + base_qkv + (int64_t)(t0+c) * qkv_stride + tid * V));
                        slm_block_store<sycl::half, V>(
                            OFF_Q + row_off + col_off,
                            xmem::lsc_block_load<sycl::half, V,
                                xmem::lsc_data_size::default_size,
                                xmem::cache_hint::cached, xmem::cache_hint::cached>(
                                (sycl::half*)query + base_qkv + (int64_t)(t0+c) * qkv_stride + tid * V));
                    }
                    barrier();

                    // ─── Log-prefix sums ───
                    float log_pfx[C + 1];
                    log_pfx[0] = 0.0f;
                    for (int c = 0; c < C; c++) {
                        float gv = block_load<sycl::half, 1>(
                            (sycl::half*)g + base_g + (int64_t)(t0 + c) * g_stride);
                        log_pfx[c + 1] = log_pfx[c] + gv;
                    }
                    const float log_total = log_pfx[C];
                    const float b_total   = std::exp2(log_total * LOG2E);

                    // ─── Phase 2: Cooperative QK^T DPAS ───
                    simd<float, 8 * 16> qk_acc(0.0f);
                    #pragma unroll
                    for (int kt = 0; kt < 8; kt++) {
                        const uint32_t k_start = (uint32_t)(kt * 16);
                        simd<sycl::half, 128> a_tile;
                        #pragma unroll
                        for (int m = 0; m < 8; m++) {
                            a_tile.template select<16, 1>(m * 16) =
                                slm_block_load<sycl::half, 16>(
                                    OFF_Q + (uint32_t)((qk_m_start + m) * HEAD_DIM + k_start) * 2u);
                        }
                        simd<uint32_t, 16> k_offsets = k_gather_base + k_start * 2u;
                        simd<sycl::half, 256> b_tile;
                        b_tile.template bit_cast_view<uint32_t>() =
                            slm_gather<uint32_t, 128, 8>(k_offsets);
                        qk_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                            qk_acc, b_tile, a_tile);
                    }
                    #pragma unroll
                    for (int m = 0; m < 8; m++) {
                        slm_block_store<float, 16>(
                            OFF_QK + (uint32_t)((qk_m_start + m) * C + qk_n_start) * 4u,
                            qk_acc.template select<16, 1>(m * 16));
                    }
                    barrier(); // QK^T in SLM

                    // ─── Phase 3: Cross-chunk DPAS ───
                    simd<float, V * C> cross_result(0.0f);
                    for (int nt = 0; nt < 4; nt++) {
                        const int n_start = nt * 16;
                        simd<float, 8 * 16> cross_acc(0.0f);
                        simd<uint32_t, 16> q_gather_base;
                        #pragma unroll
                        for (int j = 0; j < 16; j++)
                            q_gather_base[j] = OFF_Q + (uint32_t)((n_start + j) * HEAD_DIM) * 2u;
                        #pragma unroll
                        for (int kt = 0; kt < 8; kt++) {
                            const uint32_t k_start = (uint32_t)(kt * 16);
                            simd<sycl::half, 128> a_tile(0);
                            #pragma unroll
                            for (int m = 0; m < V; m++) {
                                a_tile.template select<16, 1>(m * 16) = simd<sycl::half, 16>(
                                    cur_state.template select<16, 1>(m * HEAD_DIM + k_start));
                            }
                            simd<uint32_t, 16> q_offsets = q_gather_base + k_start * 2u;
                            simd<sycl::half, 256> b_tile;
                            b_tile.template bit_cast_view<uint32_t>() =
                                slm_gather<uint32_t, 128, 8>(q_offsets);
                            cross_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                cross_acc, b_tile, a_tile);
                        }
                        #pragma unroll
                        for (int v = 0; v < V; v++) {
                            cross_result.template select<16, 1>(v * C + n_start) =
                                cross_acc.template select<16, 1>(v * 16);
                        }
                    }

                    // ─── Phase 3b: Store cross_result to SLM at OFF_Q ───
                    // Layout: cross[j, d] at OFF_Q + j*D*2 + d*2
                    // Each thread stores V=4 D-columns for all C=64 tokens
                    for (int j = 0; j < C; j++) {
                        simd<sycl::half, V> cross_j;
                        #pragma unroll
                        for (int r = 0; r < V; r++)
                            cross_j[r] = (sycl::half)cross_result[r * C + j];
                        slm_block_store<sycl::half, V>(
                            OFF_Q + (uint32_t)(j * HEAD_DIM + tid * V) * 2u, cross_j);
                    }
                    barrier(); // cross ready in SLM, Q overwritten

                    // ─── Phase 4a: Prepare masked+decayed score FP16 ───
                    // Each thread handles 2 rows of [C,C] score matrix
                    // Read QK^T fp32 first, then overwrite with score fp16
                    {
                        const int j0 = tid * 2;
                        const int j1 = tid * 2 + 1;

                        // Read QK^T rows from SLM (before overwriting)
                        simd<float, 32> qk0_lo = slm_block_load<float, 32>(
                            OFF_QK + (uint32_t)(j0 * C) * 4u);
                        simd<float, 32> qk0_hi = slm_block_load<float, 32>(
                            OFF_QK + (uint32_t)(j0 * C + 32) * 4u);
                        simd<float, 32> qk1_lo = slm_block_load<float, 32>(
                            OFF_QK + (uint32_t)(j1 * C) * 4u);
                        simd<float, 32> qk1_hi = slm_block_load<float, 32>(
                            OFF_QK + (uint32_t)(j1 * C + 32) * 4u);

                        barrier(); // all QK^T reads done before overwriting

                        // Build log-prefix vectors (once, reused for both rows)
                        simd<float, 32> lpi_lo, lpi_hi;
                        for (int i = 0; i < 32; i++) lpi_lo[i] = log_pfx[i + 1];
                        for (int i = 0; i < 32; i++) lpi_hi[i] = log_pfx[i + 33];

                        simd<int, 32> idx_lo(0, 1);   // [0,1,...,31]
                        simd<int, 32> idx_hi(32, 1);   // [32,33,...,63]

                        // Compute score for row j0 (vectorized)
                        float lpj0 = log_pfx[j0 + 1];
                        simd<float, 32> sc0_lo_f = qk0_lo * scale *
                            sycl::ext::intel::esimd::exp(simd<float, 32>(lpj0) - lpi_lo);
                        sc0_lo_f.merge(simd<float, 32>(0.0f), idx_lo > j0);
                        simd<float, 32> sc0_hi_f = qk0_hi * scale *
                            sycl::ext::intel::esimd::exp(simd<float, 32>(lpj0) - lpi_hi);
                        sc0_hi_f.merge(simd<float, 32>(0.0f), idx_hi > j0);
                        simd<sycl::half, 32> sc0_lo = convert<sycl::half, float, 32>(sc0_lo_f);
                        simd<sycl::half, 32> sc0_hi = convert<sycl::half, float, 32>(sc0_hi_f);

                        // Compute score for row j1 (vectorized)
                        float lpj1 = log_pfx[j1 + 1];
                        simd<float, 32> sc1_lo_f = qk1_lo * scale *
                            sycl::ext::intel::esimd::exp(simd<float, 32>(lpj1) - lpi_lo);
                        sc1_lo_f.merge(simd<float, 32>(0.0f), idx_lo > j1);
                        simd<float, 32> sc1_hi_f = qk1_hi * scale *
                            sycl::ext::intel::esimd::exp(simd<float, 32>(lpj1) - lpi_hi);
                        sc1_hi_f.merge(simd<float, 32>(0.0f), idx_hi > j1);
                        simd<sycl::half, 32> sc1_lo = convert<sycl::half, float, 32>(sc1_lo_f);
                        simd<sycl::half, 32> sc1_hi = convert<sycl::half, float, 32>(sc1_hi_f);

                        // Write score fp16 to SLM (repurpose OFF_QK, first 8KB)
                        slm_block_store<sycl::half, 32>(
                            OFF_QK + (uint32_t)(j0 * C) * 2u, sc0_lo);
                        slm_block_store<sycl::half, 32>(
                            OFF_QK + (uint32_t)(j0 * C + 32) * 2u, sc0_hi);
                        slm_block_store<sycl::half, 32>(
                            OFF_QK + (uint32_t)(j1 * C) * 2u, sc1_lo);
                        slm_block_store<sycl::half, 32>(
                            OFF_QK + (uint32_t)(j1 * C + 32) * 2u, sc1_hi);
                    }
                    barrier(); // score fp16 ready in SLM

                    // ─── Phase 4b: DPAS Score×V ───
                    // out[j,d] = sum_i score[j,i] * V[i,d]
                    // DPAS: A=score[M=8,K=16], B=V[K=16,N=16] VNNI
                    {
                        simd<float, 8 * 16> sv_acc0(0.0f); // M-tile sv_m0
                        simd<float, 8 * 16> sv_acc1(0.0f); // M-tile sv_m1

                        #pragma unroll
                        for (int kt = 0; kt < 4; kt++) {
                            const int k_start = kt * 16;

                            // B-tile: V[k_start..+15, sv_n_start..+15] VNNI
                            simd<sycl::half, 256> sv_b_tile;
                            #pragma unroll
                            for (int kp = 0; kp < 8; kp++) {
                                simd<sycl::half, 16> row_even =
                                    slm_block_load<sycl::half, 16>(
                                        OFF_V + (uint32_t)((k_start + 2*kp) * HEAD_DIM + sv_n_start) * 2u);
                                simd<sycl::half, 16> row_odd =
                                    slm_block_load<sycl::half, 16>(
                                        OFF_V + (uint32_t)((k_start + 2*kp + 1) * HEAD_DIM + sv_n_start) * 2u);
                                sv_b_tile.template select<16, 2>(kp * 32) = row_even;
                                sv_b_tile.template select<16, 2>(kp * 32 + 1) = row_odd;
                            }

                            // A-tiles: score[m_start..+7, k_start..+15]
                            simd<sycl::half, 128> sv_a0, sv_a1;
                            #pragma unroll
                            for (int m = 0; m < 8; m++) {
                                sv_a0.template select<16, 1>(m * 16) =
                                    slm_block_load<sycl::half, 16>(
                                        OFF_QK + (uint32_t)((sv_m0 * 8 + m) * C + k_start) * 2u);
                                sv_a1.template select<16, 1>(m * 16) =
                                    slm_block_load<sycl::half, 16>(
                                        OFF_QK + (uint32_t)((sv_m1 * 8 + m) * C + k_start) * 2u);
                            }

                            // DPAS: acc += A @ B
                            sv_acc0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                sv_acc0, sv_b_tile, sv_a0);
                            sv_acc1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                                sv_acc1, sv_b_tile, sv_a1);
                        }

                        // Add cross contribution and store output
                        // For each row j in both M-tiles:
                        #pragma unroll
                        for (int mt = 0; mt < 2; mt++) {
                            const int m_idx = (mt == 0) ? sv_m0 : sv_m1;
                            simd<float, 8 * 16>& acc = (mt == 0) ? sv_acc0 : sv_acc1;

                            #pragma unroll
                            for (int row = 0; row < 8; row++) {
                                const int j = m_idx * 8 + row;
                                const float bpfx = std::exp2(log_pfx[j + 1] * LOG2E);

                                // Load cross[j, sv_n_start..+15] from SLM
                                simd<float, 16> cross_j =
                                    slm_block_load<sycl::half, 16>(
                                        OFF_Q + (uint32_t)(j * HEAD_DIM + sv_n_start) * 2u);

                                // out = intra (DPAS) + bpfx * scale * cross
                                simd<float, 16> out_row =
                                    acc.template select<16, 1>(row * 16)
                                    + bpfx * scale * cross_j;

                                // Store to HBM
                                xmem::lsc_block_store<sycl::half, 16,
                                    xmem::lsc_data_size::default_size,
                                    xmem::cache_hint::write_back,
                                    xmem::cache_hint::write_back>(
                                    (sycl::half*)output + base_qkv
                                        + (int64_t)(t0 + j) * qkv_stride + sv_n_start,
                                    simd<sycl::half, 16>(out_row));
                            }
                        }
                    }

                    // ─── Phase 5: State update (XVE rank-C) ───
                    cur_state *= b_total;
                    for (int c = 0; c < C; c++) {
                        const float bsuf = std::exp2((log_total - log_pfx[c + 1]) * LOG2E);
                        simd<float, HEAD_DIM> ki =
                            slm_block_load<sycl::half, HEAD_DIM>(
                                OFF_K + (uint32_t)(c * HEAD_DIM) * 2u);
                        simd<float, V> v_i =
                            slm_block_load<sycl::half, V>(
                                OFF_V + (uint32_t)(c * HEAD_DIM + tid * V) * 2u);
                        #pragma unroll
                        for (int r = 0; r < V; r++) {
                            cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM) +=
                                (bsuf * (float)v_i[r]) * ki;
                        }
                    }

                    barrier(); // release SLM for next chunk
                }

                // Store final state
                #pragma unroll
                for (int r = 0; r < V; r++) {
                    const int vi = tid * V + r;
                    xmem::lsc_block_store<sycl::half, HEAD_DIM,
                        xmem::lsc_data_size::default_size,
                        xmem::cache_hint::write_back, xmem::cache_hint::write_back>(
                        (sycl::half*)initial_state + base_s + vi * D,
                        simd<sycl::half, HEAD_DIM>(
                            simd<float, HEAD_DIM>(
                                cur_state.template select<HEAD_DIM, 1>(r * HEAD_DIM))));
                }
            }
        );
    }).wait();
}

// ============================================================
// CPU Reference (same as recurrent GLA)
// ============================================================
void cpu_gla(
    const std::vector<float>& q, const std::vector<float>& k,
    const std::vector<float>& v, const std::vector<float>& g,
    std::vector<float>& state, std::vector<float>& output,
    int B, int T, int H, int D, float scale)
{
    for (int b = 0; b < B; b++)
    for (int h = 0; h < H; h++) {
        float* s = &state[b*H*D*D + h*D*D];
        for (int t = 0; t < T; t++) {
            const float expg = std::exp(g[b*T*H + t*H + h]);
            const float* qt  = &q[b*T*H*D + t*H*D + h*D];
            const float* kt  = &k[b*T*H*D + t*H*D + h*D];
            const float* vt  = &v[b*T*H*D + t*H*D + h*D];
            float*       ot  = &output[b*T*H*D + t*H*D + h*D];
            // state[k,v] = expg * state[k,v] + k[k]*v[v]
            for (int ki = 0; ki < D; ki++)
                for (int vi = 0; vi < D; vi++)
                    s[ki*D+vi] = s[ki*D+vi] * expg + kt[ki] * vt[vi];
            // out[v] = sum_k state[k,v] * q[k] * scale
            for (int vi = 0; vi < D; vi++) {
                float sum = 0.0f;
                for (int ki = 0; ki < D; ki++) sum += s[ki*D+vi] * qt[ki];
                ot[vi] = sum * scale;
            }
        }
    }
}

bool verify(const std::vector<sycl::half>& gpu,
            const std::vector<float>& cpu, int n, const char* name)
{
    int   errors   = 0;
    float max_diff = 0.0f;
    for (int i = 0; i < n; i++) {
        float gv   = (float)gpu[i];
        float cv   = cpu[i];
        float diff = std::abs(gv - cv);
        max_diff   = std::max(max_diff, diff);
        if (diff > 0.1f && (std::abs(cv) < 1e-6f || diff / std::abs(cv) > 0.02f)) {
            if (errors < 5)
                std::cout << "  Err[" << i << "]: GPU=" << gv
                          << " CPU=" << cv << " diff=" << diff << "\n";
            errors++;
        }
    }
    std::cout << "  " << name << " — Max diff: " << max_diff
              << "  Errors: " << errors << "/" << n << "\n";
    return errors == 0;
}

// ============================================================
// Benchmark helper
// ============================================================
template<typename KernelFunc>
double benchmark(sycl::queue& q, int B, int T, int H, int D, float scale,
               const char* name, KernelFunc kernel_fn)
{
    std::cout << "\n=== " << name << " (T=" << T << ") ===\n";

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist (-1.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

    constexpr int NBUF = 8;
    const size_t qkv_n = (size_t)B * T * H * D;
    const size_t g_n   = (size_t)B * T * H;
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<sycl::half*> dq(NBUF), dk(NBUF), dv(NBUF),
                              dg(NBUF), ds(NBUF), dout(NBUF);
    for (int i = 0; i < NBUF; i++) {
        dq[i]   = malloc_device<sycl::half>(qkv_n, q);
        dk[i]   = malloc_device<sycl::half>(qkv_n, q);
        dv[i]   = malloc_device<sycl::half>(qkv_n, q);
        dg[i]   = malloc_device<sycl::half>(g_n,   q);
        ds[i]   = malloc_device<sycl::half>(s_n,   q);
        dout[i] = malloc_device<sycl::half>(qkv_n, q);

        std::vector<sycl::half> tmp(qkv_n);
        for (auto& x : tmp) x = sycl::half(dist(gen));
        q.memcpy(dq[i], tmp.data(), qkv_n*2).wait();
        q.memcpy(dk[i], tmp.data(), qkv_n*2).wait();
        q.memcpy(dv[i], tmp.data(), qkv_n*2).wait();

        std::vector<sycl::half> tg(g_n);
        for (auto& x : tg) x = sycl::half(gdist(gen));
        q.memcpy(dg[i], tg.data(), g_n*2).wait();

        std::vector<sycl::half> ts(s_n, sycl::half(0.0f));
        q.memcpy(ds[i], ts.data(), s_n*2).wait();
    }

    // Warmup
    for (int i = 0; i < 5; i++) {
        kernel_fn((uint8_t*)dq[i%NBUF], (uint8_t*)dk[i%NBUF],
                  (uint8_t*)dv[i%NBUF], (uint8_t*)dg[i%NBUF],
                  (uint8_t*)ds[i%NBUF], (uint8_t*)dout[i%NBUF],
                  B, T, H, D, scale, q);
    }

    constexpr int ITERS = 100;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; i++) {
        kernel_fn((uint8_t*)dq[i%NBUF], (uint8_t*)dk[i%NBUF],
                  (uint8_t*)dv[i%NBUF], (uint8_t*)dg[i%NBUF],
                  (uint8_t*)ds[i%NBUF], (uint8_t*)dout[i%NBUF],
                  B, T, H, D, scale, q);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    // Traffic: q+k+v+out (qkv_n each) + g (g_n)
    const size_t data_bytes = (4ULL * qkv_n + g_n) * sizeof(sycl::half);
    const double bw         = (data_bytes / 1e9) / (ms / 1e3);
    const size_t ops        = 3ULL * B * T * H * D * D;
    const double tflops     = (ops / 1e12) / (ms / 1e3);
    const double bw_ms      = (data_bytes / 550e9) * 1e3;
    const double cmp_ms     = (ops / 11.25e12) * 1e3;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Time    : " << ms << " ms\n";
    std::cout << "BW      : " << bw << " GB/s  (" << bw/550.0*100 << "% of 550)\n";
    std::cout << "Compute : " << tflops << " TF\n";
    std::cout << "Roofline: BW-limit=" << bw_ms << "ms  "
              << "Compute-limit=" << cmp_ms << "ms  Actual=" << ms << "ms\n";
    if (ms > bw_ms * 1.5)
        std::cout << "  => SERIAL-DEP OR HOST-DISPATCH BOUND (" << ms/bw_ms << "x slower than BW limit; verify via dispatch gaps)\n";
    else if (ms > bw_ms * 1.05)
        std::cout << "  => MEMORY BW BOUND\n";
    else
        std::cout << "  => AT/NEAR BW ROOFLINE\n";

    for (int i = 0; i < NBUF; i++) {
        free(dq[i],q); free(dk[i],q); free(dv[i],q);
        free(dg[i],q); free(ds[i],q); free(dout[i],q);
    }
    return ms;
}

// ============================================================
int main() {
    std::cout << "=== GLA Chunked DPAS + v3 Recurrent Benchmark ===\n";
    sycl::queue q(sycl::gpu_selector_v);
    std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n\n";

    const int   B     = 1;
    const int   H     = 32;
    const int   D     = HEAD_DIM;
    const float scale = 1.0f / std::sqrt((float)D);

    // ---- Correctness test (T=256) ----
    const int T_test = 256;
    std::cout << "=== Correctness (T=" << T_test << ") ===\n";

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist (-1.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(-5.0f, 0.0f);

    const size_t qkv_n = (size_t)B * T_test * H * D;
    const size_t g_n   = (size_t)B * T_test * H;
    const size_t s_n   = (size_t)B * H * D * D;

    std::vector<float> hq(qkv_n), hk(qkv_n), hv(qkv_n),
                       hg(g_n), hs(s_n, 0.0f), ho(qkv_n);
    for (auto& x : hq) x = dist(gen);
    for (auto& x : hk) x = dist(gen);
    for (auto& x : hv) x = dist(gen);
    for (auto& x : hg) x = gdist(gen);

    auto scpu = hs;
    cpu_gla(hq, hk, hv, hg, scpu, ho, B, T_test, H, D, scale);

    auto cvt = [](const std::vector<float>& f) {
        std::vector<sycl::half> h(f.size());
        for (size_t i = 0; i < f.size(); i++) h[i] = sycl::half(f[i]);
        return h;
    };
    auto hq16 = cvt(hq), hk16 = cvt(hk), hv16 = cvt(hv), hg16 = cvt(hg);
    std::vector<sycl::half> hs16(s_n, sycl::half(0.0f));

    auto dq   = malloc_device<sycl::half>(qkv_n, q);
    auto dk   = malloc_device<sycl::half>(qkv_n, q);
    auto dv   = malloc_device<sycl::half>(qkv_n, q);
    auto dg   = malloc_device<sycl::half>(g_n,   q);
    auto ds   = malloc_device<sycl::half>(s_n,   q);
    auto dout = malloc_device<sycl::half>(qkv_n, q);

    q.memcpy(dq, hq16.data(), qkv_n*2).wait();
    q.memcpy(dk, hk16.data(), qkv_n*2).wait();
    q.memcpy(dv, hv16.data(), qkv_n*2).wait();
    q.memcpy(dg, hg16.data(),  g_n*2).wait();
    q.memcpy(ds, hs16.data(),  s_n*2).wait();

    // ---- Full state verification (ALL elements) ----
    // Previous test only checked 32 out of 524K state elements.
    // Now check all of them to catch DPAS errors in k=4..127 / h>1 / vi>3.
    std::cout << "\n=== Full state verification (T=16 = 1 chunk, C=16, ALL elements) ===\n";
    {
        const int T_s = 16;
        const size_t qkv_ns = (size_t)B*T_s*H*D;
        const size_t g_ns   = (size_t)B*T_s*H;

        std::vector<float> hs_cpu16(s_n, 0.0f), ho_dummy16(qkv_ns);
        cpu_gla(hq, hk, hv, hg, hs_cpu16, ho_dummy16, B, T_s, H, D, scale);

        auto dq2 = malloc_device<sycl::half>(qkv_ns, q);
        auto dk2 = malloc_device<sycl::half>(qkv_ns, q);
        auto dv2 = malloc_device<sycl::half>(qkv_ns, q);
        auto dg2 = malloc_device<sycl::half>(g_ns,   q);
        auto ds2 = malloc_device<sycl::half>(s_n,    q);
        auto do2 = malloc_device<sycl::half>(qkv_ns, q);

        auto hq16s = std::vector<sycl::half>(hq16.begin(), hq16.begin() + qkv_ns);
        auto hk16s = std::vector<sycl::half>(hk16.begin(), hk16.begin() + qkv_ns);
        auto hv16s = std::vector<sycl::half>(hv16.begin(), hv16.begin() + qkv_ns);
        auto hg16s = std::vector<sycl::half>(hg16.begin(), hg16.begin() + g_ns);
        std::vector<sycl::half> hs16z(s_n, sycl::half(0.0f));

        q.memcpy(dq2, hq16s.data(), qkv_ns*2).wait();
        q.memcpy(dk2, hk16s.data(), qkv_ns*2).wait();
        q.memcpy(dv2, hv16s.data(), qkv_ns*2).wait();
        q.memcpy(dg2, hg16s.data(),  g_ns*2).wait();
        q.memcpy(ds2, hs16z.data(),  s_n*2).wait();

        esimd_gla_chunk_kernel<16>(
            (uint8_t*)dq2,(uint8_t*)dk2,(uint8_t*)dv2,(uint8_t*)dg2,
            (uint8_t*)ds2,(uint8_t*)do2, B, T_s, H, D, scale, q);

        std::vector<sycl::half> hstate_gpu(s_n);
        q.memcpy(hstate_gpu.data(), ds2, s_n*2).wait();

        // Check ALL state elements
        // GPU layout: state_buf[h*D*D + vi*D + k] = state(vi, k)
        // CPU layout: hs_cpu16[h*D*D + k*D + vi]  = state(k, vi)  [transposed]
        // Relation:   state(vi,k) == state_cpu(k,vi)  (same tensor, different layout)
        int state_errs = 0; float max_sdiff = 0.0f;
        for (int hh = 0; hh < H; hh++)
        for (int vi = 0; vi < D; vi++)
        for (int kk = 0; kk < D; kk++) {
            float gpu_s = float(hstate_gpu[hh*D*D + vi*D + kk]);
            float cpu_s = hs_cpu16[hh*D*D + kk*D + vi];
            float diff = std::abs(gpu_s - cpu_s);
            max_sdiff = std::max(max_sdiff, diff);
            if (diff > 0.1f) {
                if (state_errs < 6)
                    std::cout << "  StateErr[h=" << hh << ",vi=" << vi << ",k=" << kk
                              << "]: GPU=" << gpu_s << " CPU=" << cpu_s
                              << " diff=" << diff << "\n";
                state_errs++;
            }
        }
        std::cout << "  State max diff: " << max_sdiff
                  << "  Errors: " << state_errs << "/" << s_n << "\n";

        free(dq2,q); free(dk2,q); free(dv2,q); free(dg2,q);
        free(ds2,q); free(do2,q);
    }

    // Test v3 recurrent
    esimd_gla_v3_kernel<32, 4, 16>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_v3(qkv_n);
    q.memcpy(ho_v3.data(), dout, qkv_n*2).wait();
    bool ok_v3 = verify(ho_v3, ho, (int)qkv_n, "v3-recurrent");
    std::cout << (ok_v3 ? "  v3 PASSED" : "  v3 FAILED") << "\n";

    // Test chunked v1 C=16 (HBM baseline)
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_kernel<16>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_c16(qkv_n);
    q.memcpy(ho_c16.data(), dout, qkv_n*2).wait();
    bool ok_c16 = verify(ho_c16, ho, (int)qkv_n, "chunk-v1-C16");
    std::cout << (ok_c16 ? "  C16-v1 PASSED" : "  C16-v1 FAILED") << "\n";

    // Test chunked v1 C=32
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_kernel<32>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_c32(qkv_n);
    q.memcpy(ho_c32.data(), dout, qkv_n*2).wait();
    bool ok_c32 = verify(ho_c32, ho, (int)qkv_n, "chunk-v1-C32");
    std::cout << (ok_c32 ? "  C32-v1 PASSED" : "  C32-v1 FAILED") << "\n";

    // Test chunked v2 C=16 (SLM-staged)
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_v2_kernel<16>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_v2c16(qkv_n);
    q.memcpy(ho_v2c16.data(), dout, qkv_n*2).wait();
    bool ok_v2c16 = verify(ho_v2c16, ho, (int)qkv_n, "chunk-v2-C16");
    std::cout << (ok_v2c16 ? "  C16-v2 PASSED" : "  C16-v2 FAILED") << "\n";

    // Test chunked v2 C=32 (SLM-staged)
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_v2_kernel<32>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_v2c32(qkv_n);
    q.memcpy(ho_v2c32.data(), dout, qkv_n*2).wait();
    bool ok_v2c32 = verify(ho_v2c32, ho, (int)qkv_n, "chunk-v2-C32");
    std::cout << (ok_v2c32 ? "  C32-v2 PASSED" : "  C32-v2 FAILED") << "\n";

    // Test chunked v2 C=64 (SLM-staged)
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_v2_kernel<64>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_v2c64(qkv_n);
    q.memcpy(ho_v2c64.data(), dout, qkv_n*2).wait();
    bool ok_v2c64 = verify(ho_v2c64, ho, (int)qkv_n, "chunk-v2-C64");
    std::cout << (ok_v2c64 ? "  C64-v2 PASSED" : "  C64-v2 FAILED") << "\n";

    // Test chunked v3 C=16 (DPAS QK^T)
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_v3_kernel<16>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_v3c16(qkv_n);
    q.memcpy(ho_v3c16.data(), dout, qkv_n*2).wait();
    bool ok_v3c16 = verify(ho_v3c16, ho, (int)qkv_n, "chunk-v3-C16-DPAS");
    std::cout << (ok_v3c16 ? "  C16-v3-DPAS PASSED" : "  C16-v3-DPAS FAILED") << "\n";

    // Test chunked v4 C=64 (cooperative QK^T DPAS + cross DPAS)
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_v4_kernel<64>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_v4c64(qkv_n);
    q.memcpy(ho_v4c64.data(), dout, qkv_n*2).wait();
    bool ok_v4c64 = verify(ho_v4c64, ho, (int)qkv_n, "chunk-v4-C64-DPAS");
    std::cout << (ok_v4c64 ? "  C64-v4-DPAS PASSED" : "  C64-v4-DPAS FAILED") << "\n";

    // Test chunked v5 C=64 (Score×V DPAS)
    q.memcpy(ds, hs16.data(), s_n*2).wait();
    esimd_gla_chunk_v5_kernel<64>(
        (uint8_t*)dq,(uint8_t*)dk,(uint8_t*)dv,(uint8_t*)dg,
        (uint8_t*)ds,(uint8_t*)dout, B, T_test, H, D, scale, q);
    std::vector<sycl::half> ho_v5c64(qkv_n);
    q.memcpy(ho_v5c64.data(), dout, qkv_n*2).wait();
    bool ok_v5c64 = verify(ho_v5c64, ho, (int)qkv_n, "chunk-v5-C64-DPAS-SxV");
    std::cout << (ok_v5c64 ? "  C64-v5-DPAS-SxV PASSED" : "  C64-v5-DPAS-SxV FAILED") << "\n";

    free(dq,q); free(dk,q); free(dv,q); free(dg,q); free(ds,q); free(dout,q);

    if (!ok_v3 || !ok_c16 || !ok_c32 || !ok_v2c16 || !ok_v2c32 || !ok_v2c64
        || !ok_v3c16 || !ok_v4c64 || !ok_v5c64) {
        std::cout << "Aborting benchmarks due to correctness failure.\n";
        return 1;
    }

    // ---- Benchmarks ----
    std::cout << "\n--- v3 Recurrent (32t, V=4, exp2, ptr-inc, loop-split) ---\n";
    benchmark(q, B, 8192,  H, D, scale, "8K  [v3-recurrent]",
        [](auto...a){ esimd_gla_v3_kernel<32,4,16>(a...); });
    benchmark(q, B, 16384, H, D, scale, "16K [v3-recurrent]",
        [](auto...a){ esimd_gla_v3_kernel<32,4,16>(a...); });

    // V=8/16 variants tested: V=8@16t=81.7GB/s, V=16@8t=59.4GB/s — both slower.
    // 100% occupancy (32t, V=4) is optimal for scans bound by serial per-step dependency latency.

    std::cout << "\n--- Chunked v1 (HBM-only, O(C^2) intra traffic) ---\n";
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v1-C16]",
        [](auto...a){ esimd_gla_chunk_kernel<16>(a...); });
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v1-C32]",
        [](auto...a){ esimd_gla_chunk_kernel<32>(a...); });

    std::cout << "\n--- Chunked v2 (SLM-staged K/V/Q: intra+Phase-B from SLM) ---\n";
    // SLM: C=16→12KB, C=32→24KB, C=64→48KB (all fit in 64KB SLM)
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v2-C16]",
        [](auto...a){ esimd_gla_chunk_v2_kernel<16>(a...); });
    benchmark(q, B, 16384, H, D, scale, "16K [chunk-v2-C16]",
        [](auto...a){ esimd_gla_chunk_v2_kernel<16>(a...); });
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v2-C32]",
        [](auto...a){ esimd_gla_chunk_v2_kernel<32>(a...); });
    benchmark(q, B, 16384, H, D, scale, "16K [chunk-v2-C32]",
        [](auto...a){ esimd_gla_chunk_v2_kernel<32>(a...); });
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v2-C64]",
        [](auto...a){ esimd_gla_chunk_v2_kernel<64>(a...); });
    benchmark(q, B, 16384, H, D, scale, "16K [chunk-v2-C64]",
        [](auto...a){ esimd_gla_chunk_v2_kernel<64>(a...); });

    std::cout << "\n--- Chunked v3 (DPAS QK^T, SLM-staged, C=16) ---\n";
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v3-C16-DPAS]",
        [](auto...a){ esimd_gla_chunk_v3_kernel<16>(a...); });
    benchmark(q, B, 16384, H, D, scale, "16K [chunk-v3-C16-DPAS]",
        [](auto...a){ esimd_gla_chunk_v3_kernel<16>(a...); });

    std::cout << "\n--- Chunked v4 (cooperative QK^T + cross DPAS, C=64) ---\n";
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v4-C64-DPAS]",
        [](auto...a){ esimd_gla_chunk_v4_kernel<64>(a...); });
    benchmark(q, B, 16384, H, D, scale, "16K [chunk-v4-C64-DPAS]",
        [](auto...a){ esimd_gla_chunk_v4_kernel<64>(a...); });

    std::cout << "\n--- Chunked v5 (Score×V DPAS, C=64) ---\n";
    benchmark(q, B, 8192,  H, D, scale, "8K  [chunk-v5-C64-SxV-DPAS]",
        [](auto...a){ esimd_gla_chunk_v5_kernel<64>(a...); });
    benchmark(q, B, 16384, H, D, scale, "16K [chunk-v5-C64-SxV-DPAS]",
        [](auto...a){ esimd_gla_chunk_v5_kernel<64>(a...); });

    // ─── Phase Profiling: v4 C=64 ───
    std::cout << "\n--- Phase Profiling: v4 C=64 (T=8192) ---\n";
    double v4_p0 = benchmark(q, B, 8192, H, D, scale, "v4-P0 preload+barriers",
        [](auto...a){ esimd_gla_chunk_v4_kernel<64, 0>(a...); });
    double v4_p1 = benchmark(q, B, 8192, H, D, scale, "v4-P1 +QKT-DPAS",
        [](auto...a){ esimd_gla_chunk_v4_kernel<64, 1>(a...); });
    double v4_p2 = benchmark(q, B, 8192, H, D, scale, "v4-P2 +cross-DPAS",
        [](auto...a){ esimd_gla_chunk_v4_kernel<64, 2>(a...); });
    double v4_p3 = benchmark(q, B, 8192, H, D, scale, "v4-P3 +intra-scoreV",
        [](auto...a){ esimd_gla_chunk_v4_kernel<64, 3>(a...); });
    double v4_p4 = benchmark(q, B, 8192, H, D, scale, "v4-P4 +state(full)",
        [](auto...a){ esimd_gla_chunk_v4_kernel<64, 4>(a...); });

    std::cout << "\n=== v4 C=64 Phase Breakdown (T=8192) ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Phase 1 (preload+barriers): " << v4_p0 << " ms\n";
    std::cout << "Phase 2 (QK^T DPAS):        " << (v4_p1-v4_p0) << " ms\n";
    std::cout << "Phase 3 (cross DPAS):        " << (v4_p2-v4_p1) << " ms\n";
    std::cout << "Phase 4 (intra score*V):     " << (v4_p3-v4_p2) << " ms  ← HOTSPOT?\n";
    std::cout << "Phase 5 (state update):      " << (v4_p4-v4_p3) << " ms\n";
    std::cout << "Total:                       " << v4_p4 << " ms\n";

    // ─── Phase Profiling: v3 C=16 ───
    std::cout << "\n--- Phase Profiling: v3 C=16 (T=8192) ---\n";
    double v3_p0 = benchmark(q, B, 8192, H, D, scale, "v3-P0 preload+barriers",
        [](auto...a){ esimd_gla_chunk_v3_kernel<16, 0>(a...); });
    double v3_p1 = benchmark(q, B, 8192, H, D, scale, "v3-P1 +QKT-DPAS",
        [](auto...a){ esimd_gla_chunk_v3_kernel<16, 1>(a...); });
    double v3_p2 = benchmark(q, B, 8192, H, D, scale, "v3-P2 +cross+intra",
        [](auto...a){ esimd_gla_chunk_v3_kernel<16, 2>(a...); });
    double v3_p3 = benchmark(q, B, 8192, H, D, scale, "v3-P3 +state(full)",
        [](auto...a){ esimd_gla_chunk_v3_kernel<16, 3>(a...); });

    std::cout << "\n=== v3 C=16 Phase Breakdown (T=8192) ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Phase 1 (preload+barriers): " << v3_p0 << " ms\n";
    std::cout << "Phase 2 (QK^T DPAS):        " << (v3_p1-v3_p0) << " ms\n";
    std::cout << "Phase 3 (cross+intra loop):  " << (v3_p2-v3_p1) << " ms  ← HOTSPOT?\n";
    std::cout << "Phase 4 (state update):      " << (v3_p3-v3_p2) << " ms\n";
    std::cout << "Total:                       " << v3_p3 << " ms\n";

    std::cout << "\n=== Summary ===\n";
    std::cout << "(Results will be filled by benchmark output above)\n";
    return 0;
}
