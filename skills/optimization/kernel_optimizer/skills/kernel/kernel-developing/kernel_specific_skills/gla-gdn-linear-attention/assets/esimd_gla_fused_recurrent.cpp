// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <iomanip>

using namespace sycl;
using namespace sycl::ext::intel::esimd;

// Configuration
constexpr int HEAD_DIM = 128;  // K = V = 128
constexpr int NUM_HEADS = 32;
constexpr int THREADS = 32;    // Each thread handles HEAD_DIM/THREADS = 4 elements of V dimension
constexpr int V_PER_THREAD = HEAD_DIM / THREADS;  // 4

// GLA Forward Kernel
// Inputs:
//   q, k: [B, T, H, K] FP16
//   v: [B, T, H, V] FP16
//   g: [B, T, H] FP16 (gate, log-space)
//   initial_state: [B, H, K, V] FP32
// Output:
//   output: [B, T, H, V] FP16
//   final_state: [B, H, K, V] FP32 (updated in-place from initial_state)
template<int threads>
void esimd_gla_fused_recurrent_kernel(
    uint8_t* query,
    uint8_t* key,
    uint8_t* value,
    uint8_t* g,
    uint8_t* initial_state,
    uint8_t* output,
    int64_t batch_size,
    int64_t seq_len,
    int64_t n_heads,
    int64_t head_dim,
    float scale,
    sycl::queue& q_sycl
)
{
    if (head_dim != HEAD_DIM) {
        printf("Error: only support head_dim == 128\n");
        return;
    }

    constexpr int v_per_thread = HEAD_DIM / threads;  // 4

    sycl::range<3> global_size(batch_size, n_heads, threads);
    sycl::range<3> local_size(1, 1, threads);

    q_sycl.submit([&](handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

                int b_idx = item.get_group(0);
                int h_idx = item.get_group(1);
                int thread_idx = item.get_local_id(2);

                // Each thread stores part of the state: state[K, v_per_thread]
                // Total state per workgroup: [K, V] = [128, 128]
                simd<float, v_per_thread * HEAD_DIM> cur_state;

                // Load initial state
                // State layout: [B, H, K, V]
                // Each thread loads state[:, v_idx:v_idx+v_per_thread]
                #pragma unroll
                for (int k = 0; k < v_per_thread; k++) {
                    int v_idx = thread_idx * v_per_thread + k;

                    // Load state[b_idx, h_idx, :, v_idx] - a column of K elements
                    cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * k) =
                        block_load<sycl::half, HEAD_DIM>(
                            (sycl::half*)initial_state +
                            b_idx * n_heads * HEAD_DIM * HEAD_DIM +
                            h_idx * HEAD_DIM * HEAD_DIM +
                            v_idx * HEAD_DIM
                        );
                }

                // Loop over sequence
                for (int t = 0; t < seq_len; t++) {
                    // Load gate g[b, t, h] - scalar per head
                    float g_t = block_load<sycl::half, 1>(
                        (sycl::half*)g +
                        b_idx * seq_len * n_heads +
                        t * n_heads +
                        h_idx
                    );

                    // Load query q[b, t, h, :] - vector of K elements
                    simd<float, HEAD_DIM> q_t = block_load<sycl::half, HEAD_DIM>(
                        (sycl::half*)query +
                        b_idx * seq_len * n_heads * HEAD_DIM +
                        t * n_heads * HEAD_DIM +
                        h_idx * HEAD_DIM
                    );

                    // Load key k[b, t, h, :] - vector of K elements
                    simd<float, HEAD_DIM> k_t = block_load<sycl::half, HEAD_DIM>(
                        (sycl::half*)key +
                        b_idx * seq_len * n_heads * HEAD_DIM +
                        t * n_heads * HEAD_DIM +
                        h_idx * HEAD_DIM
                    );

                    // Load value v[b, t, h, v_idx:v_idx+v_per_thread]
                    simd<float, v_per_thread> v_t = block_load<sycl::half, v_per_thread>(
                        (sycl::half*)value +
                        b_idx * seq_len * n_heads * HEAD_DIM +
                        t * n_heads * HEAD_DIM +
                        h_idx * HEAD_DIM +
                        thread_idx * v_per_thread
                    );

                    // Apply scale to query
                    q_t = q_t * scale;

                    // Compute exp(g_t)
                    float exp_g = std::exp(g_t);

                    // Update state and compute output
                    // state = state * exp(g_t) + k_t ⊗ v_t
                    // output = state^T @ q_t

                    simd<float, v_per_thread> output_t;

                    #pragma unroll
                    for (int k = 0; k < v_per_thread; k++) {
                        int v_idx = thread_idx * v_per_thread + k;

                        // Get state column for this v_idx
                        simd<float, HEAD_DIM> state_col =
                            cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * k);

                        // state[:, v_idx] = state[:, v_idx] * exp(g_t)
                        state_col = state_col * exp_g;

                        // state[:, v_idx] += k_t * v_t[k]
                        // Extract scalar from v_t
                        float v_scalar = v_t[k];
                        state_col = state_col + k_t * v_scalar;

                        // Store back
                        cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * k) = state_col;

                        // Compute output: o[v_idx] = state[:, v_idx]^T @ q_t
                        output_t[k] = reduce<float>(state_col * q_t, std::plus<>());
                    }

                    // Barrier to ensure all threads have computed their output
                    barrier();

                    // Store output
                    block_store<sycl::half, v_per_thread>(
                        (sycl::half*)output +
                        b_idx * seq_len * n_heads * HEAD_DIM +
                        t * n_heads * HEAD_DIM +
                        h_idx * HEAD_DIM +
                        thread_idx * v_per_thread,
                        output_t
                    );

                } // end seq loop

                // Store final state
                #pragma unroll
                for (int k = 0; k < v_per_thread; k++) {
                    int v_idx = thread_idx * v_per_thread + k;

                    block_store<sycl::half, HEAD_DIM>(
                        (sycl::half*)initial_state +
                        b_idx * n_heads * HEAD_DIM * HEAD_DIM +
                        h_idx * HEAD_DIM * HEAD_DIM +
                        v_idx * HEAD_DIM,
                        cur_state.template select<HEAD_DIM, 1>(HEAD_DIM * k)
                    );
                }
            }
        );
    }).wait();
}

// CPU Reference Implementation
void cpu_gla_fused_recurrent(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& g,
    std::vector<float>& state,
    std::vector<float>& output,
    int batch_size,
    int seq_len,
    int n_heads,
    int head_dim,
    float scale
)
{
    // q, k, v: [B, T, H, K/V]
    // g: [B, T, H]
    // state: [B, H, K, V]
    // output: [B, T, H, V]

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < n_heads; h++) {
            // Get state for this (b, h): [K, V]
            float* h_state = &state[b * n_heads * head_dim * head_dim +
                                   h * head_dim * head_dim];

            for (int t = 0; t < seq_len; t++) {
                // Load gate
                float g_t = g[b * seq_len * n_heads + t * n_heads + h];
                float exp_g = std::exp(g_t);

                // Load q, k, v
                const float* q_t = &q[b * seq_len * n_heads * head_dim +
                                     t * n_heads * head_dim + h * head_dim];
                const float* k_t = &k[b * seq_len * n_heads * head_dim +
                                     t * n_heads * head_dim + h * head_dim];
                const float* v_t = &v[b * seq_len * n_heads * head_dim +
                                     t * n_heads * head_dim + h * head_dim];

                float* o_t = &output[b * seq_len * n_heads * head_dim +
                                    t * n_heads * head_dim + h * head_dim];

                // Update state: h = h * exp(g) + k ⊗ v
                for (int i = 0; i < head_dim; i++) {
                    for (int j = 0; j < head_dim; j++) {
                        h_state[i * head_dim + j] =
                            h_state[i * head_dim + j] * exp_g +
                            k_t[i] * v_t[j];
                    }
                }

                // Compute output: o = h^T @ q (with scale)
                for (int j = 0; j < head_dim; j++) {
                    float sum = 0.0f;
                    for (int i = 0; i < head_dim; i++) {
                        sum += h_state[i * head_dim + j] * q_t[i] * scale;
                    }
                    o_t[j] = sum;
                }
            }
        }
    }
}

// Verification function
bool verify_results(
    const std::vector<sycl::half>& gpu_output,
    const std::vector<float>& cpu_output,
    int size,
    float rtol = 1e-2,
    float atol = 1e-2
)
{
    int errors = 0;
    float max_diff = 0.0f;
    float max_rel_err = 0.0f;

    for (int i = 0; i < size; i++) {
        float gpu_val = static_cast<float>(gpu_output[i]);
        float cpu_val = cpu_output[i];
        float diff = std::abs(gpu_val - cpu_val);
        float rel_err = std::abs(cpu_val) > 1e-6 ?
                       diff / std::abs(cpu_val) : 0.0f;

        max_diff = std::max(max_diff, diff);
        max_rel_err = std::max(max_rel_err, rel_err);

        if (diff > atol && rel_err > rtol) {
            if (errors < 10) {
                std::cout << "Mismatch at " << i
                         << ": GPU=" << gpu_val
                         << " CPU=" << cpu_val
                         << " diff=" << diff
                         << " rel=" << rel_err << std::endl;
            }
            errors++;
        }
    }

    std::cout << "Max absolute diff: " << max_diff << std::endl;
    std::cout << "Max relative error: " << max_rel_err << std::endl;
    std::cout << "Total errors: " << errors << " / " << size << std::endl;

    return errors == 0;
}

int main(int argc, char* argv[]) {
    // Parse command line arguments
    int batch_size = 1;
    int seq_len = 1024;  // Default for correctness test
    int test_seq_len = 8192;  // For performance test

    if (argc > 1) {
        seq_len = std::atoi(argv[1]);
    }
    if (argc > 2) {
        test_seq_len = std::atoi(argv[2]);
    }

    int n_heads = NUM_HEADS;
    int head_dim = HEAD_DIM;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::cout << "=== GLA Fused Recurrent Forward Kernel ===" << std::endl;
    std::cout << "Batch: " << batch_size << std::endl;
    std::cout << "Seq len (correctness): " << seq_len << std::endl;
    std::cout << "Seq len (performance): " << test_seq_len << std::endl;
    std::cout << "Heads: " << n_heads << std::endl;
    std::cout << "Head dim: " << head_dim << std::endl;
    std::cout << "Scale: " << scale << std::endl;
    std::cout << std::endl;

    // Initialize SYCL queue
    sycl::queue q(sycl::gpu_selector_v);
    std::cout << "Running on: "
              << q.get_device().get_info<sycl::info::device::name>()
              << std::endl << std::endl;

    // ========== Correctness Test ==========
    std::cout << "=== Correctness Test (seq_len=" << seq_len << ") ===" << std::endl;

    // Initialize random data
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> gate_dist(-5.0f, 0.0f);  // Gates in log space

    // Allocate host memory
    std::vector<float> h_q(batch_size * seq_len * n_heads * head_dim);
    std::vector<float> h_k(batch_size * seq_len * n_heads * head_dim);
    std::vector<float> h_v(batch_size * seq_len * n_heads * head_dim);
    std::vector<float> h_g(batch_size * seq_len * n_heads);
    std::vector<float> h_state(batch_size * n_heads * head_dim * head_dim, 0.0f);
    std::vector<float> h_output_cpu(batch_size * seq_len * n_heads * head_dim);

    // Initialize inputs
    for (auto& x : h_q) x = dist(gen);
    for (auto& x : h_k) x = dist(gen);
    for (auto& x : h_v) x = dist(gen);
    for (auto& x : h_g) x = gate_dist(gen);

    // CPU reference
    auto cpu_state = h_state;  // Copy for CPU
    auto start_cpu = std::chrono::high_resolution_clock::now();
    cpu_gla_fused_recurrent(h_q, h_k, h_v, h_g, cpu_state, h_output_cpu,
                           batch_size, seq_len, n_heads, head_dim, scale);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double, std::milli>(end_cpu - start_cpu).count();
    std::cout << "CPU time: " << cpu_time << " ms" << std::endl;

    // Convert to FP16 for GPU
    std::vector<sycl::half> h_q_fp16(h_q.size());
    std::vector<sycl::half> h_k_fp16(h_k.size());
    std::vector<sycl::half> h_v_fp16(h_v.size());
    std::vector<sycl::half> h_g_fp16(h_g.size());
    std::vector<sycl::half> h_state_fp16(h_state.size());

    for (size_t i = 0; i < h_q.size(); i++) h_q_fp16[i] = sycl::half(h_q[i]);
    for (size_t i = 0; i < h_k.size(); i++) h_k_fp16[i] = sycl::half(h_k[i]);
    for (size_t i = 0; i < h_v.size(); i++) h_v_fp16[i] = sycl::half(h_v[i]);
    for (size_t i = 0; i < h_g.size(); i++) h_g_fp16[i] = sycl::half(h_g[i]);
    for (size_t i = 0; i < h_state.size(); i++) h_state_fp16[i] = sycl::half(h_state[i]);

    // Allocate device memory
    auto d_q = malloc_device<sycl::half>(h_q_fp16.size(), q);
    auto d_k = malloc_device<sycl::half>(h_k_fp16.size(), q);
    auto d_v = malloc_device<sycl::half>(h_v_fp16.size(), q);
    auto d_g = malloc_device<sycl::half>(h_g_fp16.size(), q);
    auto d_state = malloc_device<sycl::half>(h_state_fp16.size(), q);
    auto d_output = malloc_device<sycl::half>(h_output_cpu.size(), q);

    // Copy to device
    q.memcpy(d_q, h_q_fp16.data(), h_q_fp16.size() * sizeof(sycl::half)).wait();
    q.memcpy(d_k, h_k_fp16.data(), h_k_fp16.size() * sizeof(sycl::half)).wait();
    q.memcpy(d_v, h_v_fp16.data(), h_v_fp16.size() * sizeof(sycl::half)).wait();
    q.memcpy(d_g, h_g_fp16.data(), h_g_fp16.size() * sizeof(sycl::half)).wait();
    q.memcpy(d_state, h_state_fp16.data(), h_state_fp16.size() * sizeof(sycl::half)).wait();

    // Run GPU kernel
    auto start_gpu = std::chrono::high_resolution_clock::now();
    esimd_gla_fused_recurrent_kernel<THREADS>(
        (uint8_t*)d_q, (uint8_t*)d_k, (uint8_t*)d_v, (uint8_t*)d_g,
        (uint8_t*)d_state, (uint8_t*)d_output,
        batch_size, seq_len, n_heads, head_dim, scale, q
    );
    auto end_gpu = std::chrono::high_resolution_clock::now();
    double gpu_time = std::chrono::duration<double, std::milli>(end_gpu - start_gpu).count();
    std::cout << "GPU time: " << gpu_time << " ms" << std::endl;
    std::cout << "Speedup: " << cpu_time / gpu_time << "x" << std::endl;

    // Copy result back
    std::vector<sycl::half> h_output_gpu(h_output_cpu.size());
    q.memcpy(h_output_gpu.data(), d_output, h_output_gpu.size() * sizeof(sycl::half)).wait();

    // Verify
    std::cout << "\nVerifying output..." << std::endl;
    bool correct = verify_results(h_output_gpu, h_output_cpu, h_output_cpu.size());

    if (correct) {
        std::cout << "✓ Correctness test PASSED!" << std::endl;
    } else {
        std::cout << "✗ Correctness test FAILED!" << std::endl;
        return 1;
    }

    // ========== Performance Test ==========
    std::cout << "\n=== Performance Test (seq_len=" << test_seq_len << ") ===" << std::endl;

    // Create multiple buffers to avoid cache effects
    constexpr int NUM_BUFFERS = 8;
    std::vector<sycl::half*> d_q_buffers(NUM_BUFFERS);
    std::vector<sycl::half*> d_k_buffers(NUM_BUFFERS);
    std::vector<sycl::half*> d_v_buffers(NUM_BUFFERS);
    std::vector<sycl::half*> d_g_buffers(NUM_BUFFERS);
    std::vector<sycl::half*> d_state_buffers(NUM_BUFFERS);
    std::vector<sycl::half*> d_output_buffers(NUM_BUFFERS);

    size_t q_size = batch_size * test_seq_len * n_heads * head_dim;
    size_t g_size = batch_size * test_seq_len * n_heads;
    size_t state_size = batch_size * n_heads * head_dim * head_dim;

    for (int i = 0; i < NUM_BUFFERS; i++) {
        d_q_buffers[i] = malloc_device<sycl::half>(q_size, q);
        d_k_buffers[i] = malloc_device<sycl::half>(q_size, q);
        d_v_buffers[i] = malloc_device<sycl::half>(q_size, q);
        d_g_buffers[i] = malloc_device<sycl::half>(g_size, q);
        d_state_buffers[i] = malloc_device<sycl::half>(state_size, q);
        d_output_buffers[i] = malloc_device<sycl::half>(q_size, q);

        // Initialize with different random data
        std::vector<sycl::half> temp_data(q_size);
        for (auto& x : temp_data) x = sycl::half(dist(gen));
        q.memcpy(d_q_buffers[i], temp_data.data(), q_size * sizeof(sycl::half)).wait();
        q.memcpy(d_k_buffers[i], temp_data.data(), q_size * sizeof(sycl::half)).wait();
        q.memcpy(d_v_buffers[i], temp_data.data(), q_size * sizeof(sycl::half)).wait();

        std::vector<sycl::half> temp_g(g_size);
        for (auto& x : temp_g) x = sycl::half(gate_dist(gen));
        q.memcpy(d_g_buffers[i], temp_g.data(), g_size * sizeof(sycl::half)).wait();

        std::vector<sycl::half> temp_state(state_size, sycl::half(0.0f));
        q.memcpy(d_state_buffers[i], temp_state.data(), state_size * sizeof(sycl::half)).wait();
    }

    // Warmup
    std::cout << "Warming up..." << std::endl;
    for (int i = 0; i < 5; i++) {
        esimd_gla_fused_recurrent_kernel<THREADS>(
            (uint8_t*)d_q_buffers[i % NUM_BUFFERS],
            (uint8_t*)d_k_buffers[i % NUM_BUFFERS],
            (uint8_t*)d_v_buffers[i % NUM_BUFFERS],
            (uint8_t*)d_g_buffers[i % NUM_BUFFERS],
            (uint8_t*)d_state_buffers[i % NUM_BUFFERS],
            (uint8_t*)d_output_buffers[i % NUM_BUFFERS],
            batch_size, test_seq_len, n_heads, head_dim, scale, q
        );
    }

    // Benchmark
    constexpr int NUM_ITERS = 100;
    std::cout << "Running " << NUM_ITERS << " iterations..." << std::endl;

    auto start_perf = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERS; i++) {
        int buf_idx = i % NUM_BUFFERS;
        esimd_gla_fused_recurrent_kernel<THREADS>(
            (uint8_t*)d_q_buffers[buf_idx],
            (uint8_t*)d_k_buffers[buf_idx],
            (uint8_t*)d_v_buffers[buf_idx],
            (uint8_t*)d_g_buffers[buf_idx],
            (uint8_t*)d_state_buffers[buf_idx],
            (uint8_t*)d_output_buffers[buf_idx],
            batch_size, test_seq_len, n_heads, head_dim, scale, q
        );
    }
    auto end_perf = std::chrono::high_resolution_clock::now();

    double total_time = std::chrono::duration<double, std::milli>(end_perf - start_perf).count();
    double avg_time = total_time / NUM_ITERS;

    // Calculate bandwidth and compute
    // Memory traffic per iteration:
    // Reads: q, k, v, g (all seq_len times), initial_state (once)
    // Writes: output (seq_len times), final_state (once)
    size_t bytes_read = (3 * q_size + g_size) * sizeof(sycl::half) + state_size * sizeof(sycl::half);
    size_t bytes_write = q_size * sizeof(sycl::half) + state_size * sizeof(sycl::half);
    size_t total_bytes = bytes_read + bytes_write;
    double bandwidth_gbps = (total_bytes / 1e9) / (avg_time / 1000.0);

    // Compute: per timestep per head:
    // - State update: K*V multiplies (exp(g)) + K*V MACs (outer product)
    // - Output: K*V MACs (matvec)
    // Total per timestep: K*V + K*V + K*V = 3*K*V ops
    size_t ops_per_iter = 3ULL * batch_size * test_seq_len * n_heads * head_dim * head_dim;
    double tflops = (ops_per_iter / 1e12) / (avg_time / 1000.0);

    std::cout << "\n=== Performance Results ===" << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Average time: " << avg_time << " ms" << std::endl;
    std::cout << "Throughput: " << 1000.0 / avg_time << " iterations/s" << std::endl;
    std::cout << "Bandwidth: " << bandwidth_gbps << " GB/s" << std::endl;
    std::cout << "Compute: " << tflops << " TFlops" << std::endl;
    std::cout << "BW% (of 520 GB/s): " << (bandwidth_gbps / 520.0) * 100 << "%" << std::endl;
    std::cout << "Compute% (of 40 TFlops): " << (tflops / 40.0) * 100 << "%" << std::endl;

    // Cleanup
    free(d_q, q);
    free(d_k, q);
    free(d_v, q);
    free(d_g, q);
    free(d_state, q);
    free(d_output, q);

    for (int i = 0; i < NUM_BUFFERS; i++) {
        free(d_q_buffers[i], q);
        free(d_k_buffers[i], q);
        free(d_v_buffers[i], q);
        free(d_g_buffers[i], q);
        free(d_state_buffers[i], q);
        free(d_output_buffers[i], q);
    }

    std::cout << "\nAll tests completed successfully!" << std::endl;

    return 0;
}
