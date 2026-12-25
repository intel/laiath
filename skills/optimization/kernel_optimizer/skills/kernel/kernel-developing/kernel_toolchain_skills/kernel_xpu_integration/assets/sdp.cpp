// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include "utils.h"
#include "sdp_kernels.h"

// Kernel tensors use layout [L, H, D] contiguous in memory.
// Input convention is [B, L, H, D] (B=1).
// Squeeze dim-0 gives [L, H, D] directly — zero-copy when contiguous.

static torch::Tensor prepare_input(const torch::Tensor& t) {
    TORCH_CHECK(t.dim() == 4, "Expected 4D tensor [B, L, H, D], got ", t.dim(), "D");
    TORCH_CHECK(t.size(0) == 1, "Only batch_size=1 supported, got ", t.size(0));
    auto out = t.squeeze(0);  // [L, H, D] — same memory, no copy
    TORCH_CHECK(out.is_contiguous(), "Input tensor must be contiguous in [B, L, H, D] layout");
    return out;
}

// Cached normAlpha — avoids allocation on every call
static torch::Tensor& get_cached_norm_alpha(int64_t headQ, const torch::Device& device) {
    static torch::Tensor cached;
    static int64_t cached_headQ = -1;
    static torch::Device cached_device(torch::kCPU);
    if (cached_headQ != headQ || cached_device != device || !cached.defined()) {
        cached = torch::ones({headQ, 128}, torch::dtype(torch::kFloat32).device(device));
        cached_headQ = headQ;
        cached_device = device;
    }
    return cached;
}

torch::Tensor sdp_fp16_forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.scalar_type() == torch::kFloat16, "Q must be FP16");
    TORCH_CHECK(K.scalar_type() == torch::kFloat16, "K must be FP16");
    TORCH_CHECK(V.scalar_type() == torch::kFloat16, "V must be FP16");

    int64_t q_len = Q.size(1);
    int64_t kv_len = K.size(1);
    int64_t H_q = Q.size(2);
    int64_t H_kv = K.size(2);
    TORCH_CHECK(Q.size(3) == 128, "head_dim must be 128");

    auto q_flat = prepare_input(Q);
    auto k_flat = prepare_input(K);
    auto v_flat = prepare_input(V);
    auto out_flat = torch::empty_like(q_flat);
    auto& norm_alpha = get_cached_norm_alpha(H_q, Q.device());

    sycl::queue& queue = utils::get_queue(Q.device());
    sdp_fp16(queue,
        (uint8_t*)q_flat.data_ptr(),
        (uint8_t*)k_flat.data_ptr(),
        (uint8_t*)v_flat.data_ptr(),
        (uint8_t*)norm_alpha.data_ptr(),
        (uint8_t*)out_flat.data_ptr(),
        (uint32_t)q_len, (uint32_t)kv_len,
        (uint32_t)H_q, (uint32_t)H_kv);

    return out_flat.unsqueeze(0);  // [L, H, D] -> [1, L, H, D]
}

torch::Tensor sdp_bf16_forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.scalar_type() == torch::kBFloat16, "Q must be BF16");
    TORCH_CHECK(K.scalar_type() == torch::kBFloat16, "K must be BF16");
    TORCH_CHECK(V.scalar_type() == torch::kBFloat16, "V must be BF16");

    int64_t q_len = Q.size(1);
    int64_t kv_len = K.size(1);
    int64_t H_q = Q.size(2);
    int64_t H_kv = K.size(2);
    TORCH_CHECK(Q.size(3) == 128, "head_dim must be 128");

    auto q_flat = prepare_input(Q);
    auto k_flat = prepare_input(K);
    auto v_flat = prepare_input(V);
    auto out_flat = torch::empty_like(q_flat);
    auto& norm_alpha = get_cached_norm_alpha(H_q, Q.device());

    sycl::queue& queue = utils::get_queue(Q.device());
    sdp_bf16(queue,
        (uint8_t*)q_flat.data_ptr(),
        (uint8_t*)k_flat.data_ptr(),
        (uint8_t*)v_flat.data_ptr(),
        (uint8_t*)norm_alpha.data_ptr(),
        (uint8_t*)out_flat.data_ptr(),
        (uint32_t)q_len, (uint32_t)kv_len,
        (uint32_t)H_q, (uint32_t)H_kv);

    return out_flat.unsqueeze(0);
}

torch::Tensor sdp_bf16io_forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.scalar_type() == torch::kBFloat16, "Q must be BF16");
    TORCH_CHECK(K.scalar_type() == torch::kBFloat16, "K must be BF16");
    TORCH_CHECK(V.scalar_type() == torch::kBFloat16, "V must be BF16");

    int64_t q_len = Q.size(1);
    int64_t kv_len = K.size(1);
    int64_t H_q = Q.size(2);
    int64_t H_kv = K.size(2);
    TORCH_CHECK(Q.size(3) == 128, "head_dim must be 128");

    auto q_flat = prepare_input(Q);
    auto k_flat = prepare_input(K);
    auto v_flat = prepare_input(V);
    auto out_flat = torch::empty_like(q_flat);
    auto& norm_alpha = get_cached_norm_alpha(H_q, Q.device());

    sycl::queue& queue = utils::get_queue(Q.device());
    sdp_bf16io(queue,
        (uint8_t*)q_flat.data_ptr(),
        (uint8_t*)k_flat.data_ptr(),
        (uint8_t*)v_flat.data_ptr(),
        (uint8_t*)norm_alpha.data_ptr(),
        (uint8_t*)out_flat.data_ptr(),
        (uint32_t)q_len, (uint32_t)kv_len,
        (uint32_t)H_q, (uint32_t)H_kv);

    return out_flat.unsqueeze(0);
}
