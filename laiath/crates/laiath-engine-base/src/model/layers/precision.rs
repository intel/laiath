// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Compile-time precision dispatch for layer forward passes.
//
// Provides zero-cost abstraction over f32 vs bf16 activation pipelines.
// Each trait impl maps to concrete FFI kernel calls and buffer accessors,
// monomorphized at compile time — no runtime dispatch on the decode hot path.

#[cfg(feature = "sycl")]
use super::super::forward::ScratchBuffers;

// Marker types — zero-sized, no runtime cost.
pub(crate) struct F32;
pub(crate) struct Bf16;

/// Activation-precision trait for the GDN decode pipeline (steps 5–11).
///
/// Abstracts the 7 elementwise kernel calls and buffer access that differ
/// between f32 and bf16 activation paths. Weight pointers (ssm_a, dt_bias,
/// ssm_conv1d, ssm_norm) are always f32 and passed directly.
#[cfg(feature = "sycl")]
pub(crate) trait GdnPrecision {
    type Elem: Copy;

    // --- Buffer accessors (return raw pointers into ScratchBuffers) ---

    fn qkv_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    /// Sibling of `conv_out_mut_ptr`. Currently unused (callers always
    /// take the mut ptr); kept on the trait for interface symmetry +
    /// future read-only call-sites.
    #[allow(dead_code)]
    fn conv_out_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn conv_out_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn q_expanded_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn q_expanded_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn k_expanded_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn k_expanded_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn alpha_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn alpha_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn beta_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn beta_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn gate_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn gdn_out_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn gdn_out_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn norm_buf_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn norm_buf_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn gdn_state_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;

    fn conv_state_ptr(buf: &ScratchBuffers) -> *const Self::Elem;
    fn conv_state_new_mut_ptr(buf: &mut ScratchBuffers) -> *mut Self::Elem;
    fn swap_conv_state(buf: &mut ScratchBuffers);

    // --- Kernel dispatch (each wraps a single FFI call) ---

    unsafe fn conv1d_decode_silu(
        state: *const Self::Elem, input: *const Self::Elem, weight: *const f32,
        output: *mut Self::Elem, new_state: *mut Self::Elem, channels: i32,
    ) -> i32;

    unsafe fn qkv_split_expand(
        qkv: *const Self::Elem, q_exp: *mut Self::Elem, k_exp: *mut Self::Elem,
        v: *mut Self::Elem, n_qk: i32, n_v: i32, s_k: i32,
    ) -> i32;

    unsafe fn gdn_gate(
        alpha: *const Self::Elem, ssm_a: *const f32, dt_bias: *const f32,
        out: *mut Self::Elem, total: i32, n_heads: i32,
    ) -> i32;

    unsafe fn sigmoid(x: *const Self::Elem, dst: *mut Self::Elem, n: i32) -> i32;

    unsafe fn gated_delta_net(
        q: *const Self::Elem, k: *const Self::Elem, v: *const Self::Elem,
        g: *const Self::Elem, beta: *const Self::Elem,
        state: *mut Self::Elem, dst: *mut Self::Elem,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32;

    /// f32-state variant of the GDN recurrence. Returns -1 when not available
    /// (caller falls back to the standard kernel). BF16 overrides with the
    /// `_bf16_f32state` kernel that eliminates per-decode-step state truncation.
    unsafe fn gated_delta_net_f32state(
        _q: *const Self::Elem, _k: *const Self::Elem, _v: *const Self::Elem,
        _g: *const Self::Elem, _beta: *const Self::Elem,
        _state: *mut f32, _dst: *mut Self::Elem,
        _n_tokens: i32, _n_v: i32, _n_qk: i32, _s_k: i32, _s_v: i32, _scale: f32,
    ) -> i32 {
        -1
    }

    unsafe fn gated_delta_net_verify(
        q: *const Self::Elem, k: *const Self::Elem, v: *const Self::Elem,
        g: *const Self::Elem, beta: *const Self::Elem,
        state: *mut Self::Elem, state_per_tok: *mut Self::Elem, dst: *mut Self::Elem,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        let _ = (q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v, n_qk, s_k, s_v, scale);
        panic!("gated_delta_net_verify not available for this precision");
    }

    /// f32-state VERIFY variant. Returns -1 when not available (caller falls
    /// back to the bf16 `gated_delta_net_verify`). BF16 overrides with the
    /// `_bf16_verify_f32state` kernel: recurrent carrier + per-token snapshots
    /// are f32, matching the AR `_bf16_f32state` path (no per-token truncation).
    unsafe fn gated_delta_net_verify_f32state(
        _q: *const Self::Elem, _k: *const Self::Elem, _v: *const Self::Elem,
        _g: *const Self::Elem, _beta: *const Self::Elem,
        _state: *mut f32, _state_per_tok: *mut f32, _dst: *mut Self::Elem,
        _n_tokens: i32, _n_v: i32, _n_qk: i32, _s_k: i32, _s_v: i32, _scale: f32,
    ) -> i32 {
        -1
    }

    /// f32-state VERIFY with separate `state_in`/`state_out` and optional
    /// (null) per-token snapshots. Returns -1 when unavailable (no fallback).
    unsafe fn gated_delta_net_verify_f32state_io(
        _q: *const Self::Elem, _k: *const Self::Elem, _v: *const Self::Elem,
        _g: *const Self::Elem, _beta: *const Self::Elem,
        _state_in: *const f32, _state_out: *mut f32, _state_per_tok: *mut f32, _dst: *mut Self::Elem,
        _n_tokens: i32, _n_v: i32, _n_qk: i32, _s_k: i32, _s_v: i32, _scale: f32,
    ) -> i32 {
        -1
    }

    /// Optional fused conv1d_decode_silu + qkv_split_expand (Mega-fuse
    /// Stage 1). Default: call the two sequentially. BF16 precision overrides
    /// with a single-kernel variant that replaces 3 kernel launches
    /// (conv1d + qkv_split_expand's 2 internal lambdas) with 1.
    /// Returns non-zero on error; caller treats 0 as success.
    /// `conv_out` is an intermediate scratch used only by the fallback;
    /// the fused override writes directly into q_exp/k_exp/v and conv_state_new.
    unsafe fn conv1d_silu_split_expand(
        state: *const Self::Elem, input: *const Self::Elem, weight: *const f32,
        conv_out: *mut Self::Elem, conv_state_new: *mut Self::Elem,
        q_exp: *mut Self::Elem, k_exp: *mut Self::Elem, v: *mut Self::Elem,
        n_qk_heads: i32, n_v_heads: i32, s_k: i32, qkv_dim: i32,
    ) -> i32 {
        let rc = unsafe {
            Self::conv1d_decode_silu(state, input, weight, conv_out, conv_state_new, qkv_dim)
        };
        if rc != 0 { return rc; }
        unsafe {
            Self::qkv_split_expand(conv_out as *const Self::Elem,
                q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k)
        }
    }

    /// Optional fused gdn_gate + beta sigmoid (Fuse A partial). Default:
    /// call gdn_gate then sigmoid sequentially. BF16 precision overrides
    /// with a single-kernel variant.
    unsafe fn gdn_gate_sigmoid(
        alpha: *const Self::Elem, ssm_a: *const f32, dt_bias: *const f32,
        gate_out: *mut Self::Elem, gate_total: i32,
        beta_in: *const Self::Elem, beta_out: *mut Self::Elem, beta_n: i32,
        n_heads: i32,
    ) -> i32 {
        let rc = unsafe { Self::gdn_gate(alpha, ssm_a, dt_bias, gate_out, gate_total, n_heads) };
        if rc != 0 { return rc; }
        unsafe { Self::sigmoid(beta_in, beta_out, beta_n) }
    }

    /// Row-invariant sigmoid over `[rows x width]`: row r is bitwise equal to
    /// `sigmoid(x + r*width, dst + r*width, width)` (DecodeOrderM batched
    /// decode). Default: one `sigmoid` launch per row. F32 overrides with a
    /// single-launch kernel.
    unsafe fn sigmoid_rows(
        x: *const Self::Elem, dst: *mut Self::Elem, rows: i32, width: i32,
    ) -> i32 {
        for r in 0..rows as usize {
            let off = r * width as usize;
            let rc = unsafe { Self::sigmoid(x.add(off), dst.add(off), width) };
            if rc != 0 { return rc; }
        }
        0
    }

    unsafe fn rms_norm(
        x: *const Self::Elem, weight: *const f32, dst: *mut Self::Elem,
        nrows: i32, ncols: i32, eps: f32,
    ) -> i32;

    unsafe fn swiglu(
        gate: *const Self::Elem, up: *const Self::Elem, dst: *mut Self::Elem, n: i32,
    ) -> i32;

    /// Optional fused rms_norm + SwiGLU. Default: call rms_norm then swiglu
    /// (functionally equivalent to the original two-launch sequence).
    /// BF16 precision overrides this with a single-kernel fused version
    /// (Fuse B from Fuse_chance.txt). nrows × ncols must equal `n`.
    unsafe fn rms_norm_swiglu(
        x: *const Self::Elem, weight: *const f32,
        gate: *const Self::Elem, dst: *mut Self::Elem,
        nrows: i32, ncols: i32, eps: f32,
    ) -> i32 {
        let rc = unsafe { Self::rms_norm(x, weight, dst, nrows, ncols, eps) };
        if rc != 0 { return rc; }
        unsafe { Self::swiglu(gate, dst as *const Self::Elem, dst, nrows * ncols) }
    }

    /// qwen4exp GDN output gate (DA-18): `gate = sigmoid(gate)` in place, then `dst *= gate`.
    /// Only the F32 precision implements it; any other precision returns -4 so a qwen4exp layer
    /// that reaches a bf16 GDN path fails loudly.
    unsafe fn sigmoid_gate_mul(_gate: *mut Self::Elem, _dst: *mut Self::Elem, _n: usize) -> i32 {
        -4
    }
}

// --- F32 impl ---

#[cfg(feature = "sycl")]
impl GdnPrecision for F32 {
    type Elem = f32;

    fn qkv_ptr(buf: &ScratchBuffers) -> *const f32 { buf.qkv.as_ptr() }
    fn conv_out_ptr(buf: &ScratchBuffers) -> *const f32 { buf.qkv_conv.as_ptr() }
    fn conv_out_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.qkv_conv.as_mut_ptr() }
    fn q_expanded_ptr(buf: &ScratchBuffers) -> *const f32 { buf.q_expanded.as_ptr() }
    fn q_expanded_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.q_expanded.as_mut_ptr() }
    fn k_expanded_ptr(buf: &ScratchBuffers) -> *const f32 { buf.k_expanded.as_ptr() }
    fn k_expanded_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.k_expanded.as_mut_ptr() }
    fn alpha_ptr(buf: &ScratchBuffers) -> *const f32 { buf.alpha.as_ptr() }
    fn alpha_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.alpha.as_mut_ptr() }
    fn beta_ptr(buf: &ScratchBuffers) -> *const f32 { buf.beta.as_ptr() }
    fn beta_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.beta.as_mut_ptr() }
    fn gate_ptr(buf: &ScratchBuffers) -> *const f32 { buf.gate.as_ptr() }
    fn gdn_out_ptr(buf: &ScratchBuffers) -> *const f32 { buf.gdn_out.as_ptr() }
    fn gdn_out_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.gdn_out.as_mut_ptr() }
    fn norm_buf_ptr(buf: &ScratchBuffers) -> *const f32 { buf.norm_buf.as_ptr() }
    fn norm_buf_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.norm_buf.as_mut_ptr() }
    fn gdn_state_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.gdn_state.as_mut_ptr() }

    fn conv_state_ptr(buf: &ScratchBuffers) -> *const f32 { buf.conv_state_gpu.as_ptr() }
    fn conv_state_new_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.conv_state_new.as_mut_ptr() }
    fn swap_conv_state(buf: &mut ScratchBuffers) {
        std::mem::swap(&mut buf.conv_state_gpu, &mut buf.conv_state_new);
    }

    unsafe fn conv1d_decode_silu(
        state: *const f32, input: *const f32, weight: *const f32,
        output: *mut f32, new_state: *mut f32, channels: i32,
    ) -> i32 {
        laiath_kernels::elementwise::laiath_conv1d_decode_silu(
            state, input, weight, output, new_state, channels)
    }

    unsafe fn qkv_split_expand(
        qkv: *const f32, q_exp: *mut f32, k_exp: *mut f32,
        v: *mut f32, n_qk: i32, n_v: i32, s_k: i32,
    ) -> i32 {
        laiath_kernels::elementwise::laiath_qkv_split_expand(
            qkv, q_exp, k_exp, v, n_qk, n_v, s_k)
    }

    unsafe fn gdn_gate(
        alpha: *const f32, ssm_a: *const f32, dt_bias: *const f32,
        out: *mut f32, total: i32, n_heads: i32,
    ) -> i32 {
        laiath_kernels::elementwise::laiath_gdn_gate(alpha, ssm_a, dt_bias, out, total, n_heads)
    }

    unsafe fn sigmoid(x: *const f32, dst: *mut f32, n: i32) -> i32 {
        laiath_kernels::elementwise::laiath_esimd_sigmoid(x, dst, n)
    }

    unsafe fn sigmoid_rows(x: *const f32, dst: *mut f32, rows: i32, width: i32) -> i32 {
        laiath_kernels::elementwise::laiath_esimd_sigmoid_rows(x, dst, rows, width)
    }

    unsafe fn gated_delta_net(
        q: *const f32, k: *const f32, v: *const f32,
        g: *const f32, beta: *const f32,
        state: *mut f32, dst: *mut f32,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net(
            q, k, v, g, beta, state, dst, n_tokens, n_v, n_qk, s_k, s_v, scale)
    }

    /// C-GDNV: f32 verify kernel (state + per-token snapshots f32, f32
    /// operands), per token bit-identical to the f32 AR `gated_delta_net`.
    unsafe fn gated_delta_net_verify_f32state(
        q: *const f32, k: *const f32, v: *const f32,
        g: *const f32, beta: *const f32,
        state: *mut f32, state_per_tok: *mut f32, dst: *mut f32,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_verify_f32(
            q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v, n_qk, s_k, s_v, scale)
    }

    unsafe fn rms_norm(
        x: *const f32, weight: *const f32, dst: *mut f32,
        nrows: i32, ncols: i32, eps: f32,
    ) -> i32 {
        laiath_kernels::elementwise::laiath_esimd_rms_norm(x, weight, dst, nrows, ncols, eps)
    }

    unsafe fn swiglu(
        gate: *const f32, up: *const f32, dst: *mut f32, n: i32,
    ) -> i32 {
        laiath_kernels::elementwise::laiath_esimd_swiglu(gate, up, dst, n)
    }

    /// Round-31: override default rms_norm + swiglu sequence with the new
    /// fused F32 kernel (laiath_rms_norm_swiglu_f32_gdn). Bit-identical math
    /// to the unfused version; replaces 2 launches with 1 and eliminates the
    /// intermediate f32 dst-buffer round-trip between rms_norm and swiglu.
    /// Saves ~30 esimd_swiglu launches (~285 ms) + ~30 esimd_rms_norm
    /// launches per WL-04 8K iter on the F32 GDN prefill path.
    unsafe fn rms_norm_swiglu(
        x: *const f32, weight: *const f32,
        gate: *const f32, dst: *mut f32,
        nrows: i32, ncols: i32, eps: f32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_rms_norm_swiglu_f32_gdn(
            x, weight, gate, dst, nrows, ncols, eps)
    }

    unsafe fn sigmoid_gate_mul(gate: *mut f32, dst: *mut f32, n: usize) -> i32 {
        let n = n as i32;
        let rc = laiath_kernels::elementwise_q4_0::laiath_sigmoid(gate, gate, n);
        if rc != 0 { return rc; }
        laiath_kernels::elementwise_q4_0::laiath_esimd_mul(dst, gate, dst, n)
    }
}

// --- Bf16 impl ---

#[cfg(feature = "sycl")]
impl GdnPrecision for Bf16 {
    type Elem = u16;

    fn qkv_ptr(buf: &ScratchBuffers) -> *const u16 { buf.qkv_bf16.as_ref().unwrap().as_ptr() }
    // bf16 conv1d writes back to qkv_bf16 in-place
    fn conv_out_ptr(buf: &ScratchBuffers) -> *const u16 { buf.qkv_bf16.as_ref().unwrap().as_ptr() }
    fn conv_out_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.qkv_bf16.as_ref().unwrap().as_mut_ptr() }
    fn q_expanded_ptr(buf: &ScratchBuffers) -> *const u16 { buf.q_expanded_bf16.as_ref().unwrap().as_ptr() }
    fn q_expanded_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.q_expanded_bf16.as_ref().unwrap().as_mut_ptr() }
    fn k_expanded_ptr(buf: &ScratchBuffers) -> *const u16 { buf.k_expanded_bf16.as_ref().unwrap().as_ptr() }
    fn k_expanded_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.k_expanded_bf16.as_ref().unwrap().as_mut_ptr() }
    fn alpha_ptr(buf: &ScratchBuffers) -> *const u16 { buf.alpha_bf16.as_ref().unwrap().as_ptr() }
    fn alpha_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.alpha_bf16.as_ref().unwrap().as_mut_ptr() }
    fn beta_ptr(buf: &ScratchBuffers) -> *const u16 { buf.beta_bf16.as_ref().unwrap().as_ptr() }
    fn beta_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.beta_bf16.as_ref().unwrap().as_mut_ptr() }
    fn gate_ptr(buf: &ScratchBuffers) -> *const u16 { buf.gate_bf16.as_ref().unwrap().as_ptr() }
    fn gdn_out_ptr(buf: &ScratchBuffers) -> *const u16 { buf.gdn_out_bf16.as_ref().unwrap().as_ptr() }
    fn gdn_out_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.gdn_out_bf16.as_ref().unwrap().as_mut_ptr() }
    fn norm_buf_ptr(buf: &ScratchBuffers) -> *const u16 { buf.norm_buf_bf16.as_ref().unwrap().as_ptr() }
    fn norm_buf_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.norm_buf_bf16.as_ref().unwrap().as_mut_ptr() }
    fn gdn_state_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.gdn_state_bf16.as_ref().unwrap().as_mut_ptr() }

    fn conv_state_ptr(buf: &ScratchBuffers) -> *const u16 { buf.conv_state_gpu_bf16.as_ref().unwrap().as_ptr() }
    fn conv_state_new_mut_ptr(buf: &mut ScratchBuffers) -> *mut u16 { buf.conv_state_new_bf16.as_ref().unwrap().as_mut_ptr() }
    fn swap_conv_state(buf: &mut ScratchBuffers) {
        let a = buf.conv_state_gpu_bf16.as_mut().unwrap();
        let b = buf.conv_state_new_bf16.as_mut().unwrap();
        std::mem::swap(a, b);
    }

    unsafe fn conv1d_decode_silu(
        state: *const u16, input: *const u16, weight: *const f32,
        output: *mut u16, new_state: *mut u16, channels: i32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_conv1d_decode_silu_bf16(
            state, input, weight, output, new_state, channels)
    }

    unsafe fn qkv_split_expand(
        qkv: *const u16, q_exp: *mut u16, k_exp: *mut u16,
        v: *mut u16, n_qk: i32, n_v: i32, s_k: i32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_qkv_split_expand_bf16(
            qkv, q_exp, k_exp, v, n_qk, n_v, s_k)
    }

    unsafe fn gdn_gate(
        alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
        out: *mut u16, total: i32, n_heads: i32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_gdn_gate_bf16(alpha, ssm_a, dt_bias, out, total, n_heads)
    }

    unsafe fn sigmoid(x: *const u16, dst: *mut u16, n: i32) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_sigmoid_bf16(x, dst, n)
    }

    // Mega-fuse Stage 1 (bf16 override): conv1d_decode_silu + qkv_split_expand
    // in one kernel launch. ULT measured 1.86x speedup vs non-fused.
    unsafe fn conv1d_silu_split_expand(
        state: *const u16, input: *const u16, weight: *const f32,
        _conv_out: *mut u16, conv_state_new: *mut u16,
        q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
        n_qk_heads: i32, n_v_heads: i32, s_k: i32, _qkv_dim: i32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_conv1d_decode_silu_split_expand_bf16(
            state, input, weight, conv_state_new,
            q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k)
    }

    // Fuse A partial (bf16 override): alpha-gate + beta-sigmoid in one launch.
    unsafe fn gdn_gate_sigmoid(
        alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
        gate_out: *mut u16, gate_total: i32,
        beta_in: *const u16, beta_out: *mut u16, beta_n: i32,
        n_heads: i32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_gdn_gate_sigmoid_bf16(
            alpha, ssm_a, dt_bias, gate_out, gate_total,
            beta_in, beta_out, beta_n, n_heads)
    }

    unsafe fn gated_delta_net(
        q: *const u16, k: *const u16, v: *const u16,
        g: *const u16, beta: *const u16,
        state: *mut u16, dst: *mut u16,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16(
            q, k, v, g, beta, state, dst, n_tokens, n_v, n_qk, s_k, s_v, scale)
    }

    unsafe fn gated_delta_net_f32state(
        q: *const u16, k: *const u16, v: *const u16,
        g: *const u16, beta: *const u16,
        state: *mut f32, dst: *mut u16,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_f32state(
            q, k, v, g, beta, state, dst, n_tokens, n_v, n_qk, s_k, s_v, scale)
    }

    unsafe fn gated_delta_net_verify(
        q: *const u16, k: *const u16, v: *const u16,
        g: *const u16, beta: *const u16,
        state: *mut u16, state_per_tok: *mut u16, dst: *mut u16,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify(
            q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v, n_qk, s_k, s_v, scale)
    }

    unsafe fn gated_delta_net_verify_f32state(
        q: *const u16, k: *const u16, v: *const u16,
        g: *const u16, beta: *const u16,
        state: *mut f32, state_per_tok: *mut f32, dst: *mut u16,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state(
            q, k, v, g, beta, state, state_per_tok, dst, n_tokens, n_v, n_qk, s_k, s_v, scale)
    }

    unsafe fn gated_delta_net_verify_f32state_io(
        q: *const u16, k: *const u16, v: *const u16,
        g: *const u16, beta: *const u16,
        state_in: *const f32, state_out: *mut f32, state_per_tok: *mut f32, dst: *mut u16,
        n_tokens: i32, n_v: i32, n_qk: i32, s_k: i32, s_v: i32, scale: f32,
    ) -> i32 {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
            q, k, v, g, beta, state_in, state_out, state_per_tok, dst, n_tokens, n_v, n_qk, s_k, s_v, scale)
    }

    unsafe fn rms_norm(
        x: *const u16, weight: *const f32, dst: *mut u16,
        nrows: i32, ncols: i32, eps: f32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_rms_norm_bf16_gdn(x, weight, dst, nrows, ncols, eps)
    }

    unsafe fn swiglu(
        gate: *const u16, up: *const u16, dst: *mut u16, n: i32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_swiglu_bf16(gate, up, dst, n)
    }

    // Fuse B (bf16 override): rms_norm + SwiGLU in ONE kernel launch.
    // Replaces 2 kernel submits per GDN layer × 30 layers × 512 tok = 15360
    // fewer launches per 512-token decode.
    unsafe fn rms_norm_swiglu(
        x: *const u16, weight: *const f32,
        gate: *const u16, dst: *mut u16,
        nrows: i32, ncols: i32, eps: f32,
    ) -> i32 {
        laiath_kernels::elementwise_q4_0::laiath_rms_norm_swiglu_bf16_gdn(
            x, weight, gate, dst, nrows, ncols, eps)
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this module run one at a time.
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn gpu_required() -> GpuDevice {
        GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU")
    }

    const BIG: usize = 1 << 15;

    fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
        if !v.is_empty() {
            b.copy_from_host(v).expect("h2d");
        }
        b
    }

    fn zeros<T: Copy + Default>(gpu: &GpuDevice, n: usize) -> DeviceBuffer<T> {
        up(gpu, &vec![T::default(); n])
    }

    fn down<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        b.copy_to_host(&mut out).expect("d2h");
        out
    }

    fn bf(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn unbf(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    fn vals(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.37 + seed).sin() * 2.0).collect()
    }

    fn close(name: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{name}: len");
        for (i, (g, e)) in got.iter().zip(exp).enumerate() {
            assert!(g.is_finite() && (g - e).abs() <= tol * (1.0 + e.abs()), "{name}[{i}]: got {g} exp {e}");
        }
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn rms_ref(x: &[f32], w: &[f32], nrows: usize, ncols: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0f32; nrows * ncols];
        for r in 0..nrows {
            let row = &x[r * ncols..(r + 1) * ncols];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / ncols as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for c in 0..ncols {
                out[r * ncols + c] = row[c] * inv * w[c];
            }
        }
        out
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_precision_f32_defaults_unavailable() {
        let n = std::ptr::null::<f32>();
        let m = std::ptr::null_mut::<f32>();
        unsafe {
            assert_eq!(F32::gated_delta_net_f32state(n, n, n, n, n, m, m, 1, 1, 1, 128, 128, 1.0), -1);
            assert_eq!(F32::gated_delta_net_verify_f32state_io(n, n, n, n, n, n, m, m, m, 1, 1, 1, 128, 128, 1.0), -1);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[should_panic(expected = "gated_delta_net_verify not available")]
    fn gdn_precision_f32_verify_panics() {
        let n = std::ptr::null::<f32>();
        let m = std::ptr::null_mut::<f32>();
        unsafe {
            F32::gated_delta_net_verify(n, n, n, n, n, m, m, m, 1, 1, 1, 128, 128, 1.0);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_precision_f32_kernels_vs_host() {
        let _serial = gpu_serial();
        let gpu = gpu_required();
        let a = up(&gpu, &vals(BIG, 0.1));
        let b = up(&gpu, &vals(BIG, 0.2));
        let w = up(&gpu, &vals(BIG, 0.3));
        let o1 = zeros::<f32>(&gpu, BIG);
        let o2 = zeros::<f32>(&gpu, BIG);
        let o3 = zeros::<f32>(&gpu, BIG);
        let o4 = zeros::<f32>(&gpu, BIG);
        let (n_qk, n_v, s_k) = (2i32, 4i32, 16i32);
        unsafe {
            assert_eq!(F32::conv1d_decode_silu(a.as_ptr(), b.as_ptr(), w.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 64), 0);
            assert_eq!(F32::qkv_split_expand(a.as_ptr(), o3.as_mut_ptr(), o4.as_mut_ptr(), o1.as_mut_ptr(), n_qk, n_v, s_k), 0);
            // default fused path = conv1d_decode_silu then qkv_split_expand
            assert_eq!(
                F32::conv1d_silu_split_expand(
                    a.as_ptr(), b.as_ptr(), w.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(),
                    o3.as_mut_ptr(), o4.as_mut_ptr(), o1.as_mut_ptr(), n_qk, n_v, s_k, 128),
                0
            );
        }
        gpu.sync();
        for (nm, buf) in [("o1", &o1), ("o2", &o2), ("o3", &o3), ("o4", &o4)] {
            assert!(down(buf, 256).iter().all(|v| v.is_finite()), "{nm} finite");
        }
        let (nrows, ncols) = (4usize, 256usize);
        let n = nrows * ncols;
        let xh = vals(n, 0.4);
        let wh = vals(ncols, 0.5);
        let gh = vals(n, 0.6);
        let (dx, dw, dg) = (up(&gpu, &xh), up(&gpu, &wh), up(&gpu, &gh));
        let dout = zeros::<f32>(&gpu, n);
        unsafe {
            assert_eq!(F32::rms_norm(dx.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), nrows as i32, ncols as i32, 1e-6), 0);
        }
        gpu.sync();
        close("f32 rms_norm", &down(&dout, n), &rms_ref(&xh, &wh, nrows, ncols, 1e-6), 1e-3);
        unsafe {
            assert_eq!(F32::swiglu(dg.as_ptr(), dx.as_ptr(), dout.as_mut_ptr(), n as i32), 0);
        }
        gpu.sync();
        let exp: Vec<f32> = gh.iter().zip(&xh).map(|(g, u)| silu(*g) * u).collect();
        close("f32 swiglu", &down(&dout, n), &exp, 1e-3);
        drop((a, b, w, o1, o2, o3, o4, dx, dw, dg, dout));
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_precision_bf16_elementwise_kernels() {
        let _serial = gpu_serial();
        let gpu = gpu_required();
        let ub = up(&gpu, &vec![bf(0.5); BIG]);
        let w = up(&gpu, &vals(BIG, 0.3));
        let c = up(&gpu, &vals(BIG, 0.35));
        let u1 = zeros::<u16>(&gpu, BIG);
        let u2 = zeros::<u16>(&gpu, BIG);
        let u3 = zeros::<u16>(&gpu, BIG);
        let u4 = zeros::<u16>(&gpu, BIG);
        let u5 = zeros::<u16>(&gpu, BIG);
        let (n_qk, n_v, s_k) = (2i32, 4i32, 16i32);
        unsafe {
            assert_eq!(Bf16::conv1d_decode_silu(ub.as_ptr(), ub.as_ptr(), w.as_ptr(), u1.as_mut_ptr(), u2.as_mut_ptr(), 64), 0);
            assert_eq!(Bf16::qkv_split_expand(ub.as_ptr(), u3.as_mut_ptr(), u4.as_mut_ptr(), u5.as_mut_ptr(), n_qk, n_v, s_k), 0);
            assert_eq!(Bf16::gdn_gate(ub.as_ptr(), w.as_ptr(), c.as_ptr(), u1.as_mut_ptr(), 8, 8), 0);
            // fused override
            assert_eq!(
                Bf16::conv1d_silu_split_expand(
                    ub.as_ptr(), ub.as_ptr(), w.as_ptr(), u1.as_mut_ptr(), u2.as_mut_ptr(),
                    u3.as_mut_ptr(), u4.as_mut_ptr(), u5.as_mut_ptr(), n_qk, n_v, s_k, 128),
                0
            );
        }
        gpu.sync();
        for (nm, buf) in [("u1", &u1), ("u2", &u2), ("u3", &u3), ("u4", &u4), ("u5", &u5)] {
            assert!(down(buf, 256).iter().all(|v| unbf(*v).is_finite()), "{nm} finite");
        }

        // sigmoid / swiglu / rms_norm vs host within bf16 tolerance
        let n = 1024usize;
        let a_h: Vec<f32> = vals(n, 0.7).iter().map(|v| unbf(bf(*v))).collect();
        let b_h: Vec<f32> = vals(n, 0.9).iter().map(|v| unbf(bf(*v))).collect();
        let da = up(&gpu, &a_h.iter().map(|v| bf(*v)).collect::<Vec<_>>());
        let db = up(&gpu, &b_h.iter().map(|v| bf(*v)).collect::<Vec<_>>());
        let dout = zeros::<u16>(&gpu, n);
        unsafe {
            assert_eq!(Bf16::sigmoid(da.as_ptr(), dout.as_mut_ptr(), n as i32), 0);
        }
        gpu.sync();
        let got: Vec<f32> = down(&dout, n).iter().map(|u| unbf(*u)).collect();
        let exp: Vec<f32> = a_h.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
        close("bf16 sigmoid", &got, &exp, 2e-2);
        unsafe {
            assert_eq!(Bf16::swiglu(da.as_ptr(), db.as_ptr(), dout.as_mut_ptr(), n as i32), 0);
        }
        gpu.sync();
        let got: Vec<f32> = down(&dout, n).iter().map(|u| unbf(*u)).collect();
        let exp: Vec<f32> = a_h.iter().zip(&b_h).map(|(g, u)| silu(*g) * u).collect();
        close("bf16 swiglu", &got, &exp, 2e-2);
        let wn = up(&gpu, &vals(256, 0.5));
        unsafe {
            assert_eq!(Bf16::rms_norm(da.as_ptr(), wn.as_ptr(), dout.as_mut_ptr(), 4, 256, 1e-6), 0);
        }
        gpu.sync();
        assert!(down(&dout, n).iter().all(|u| unbf(*u).is_finite()), "bf16 rms_norm finite");
        drop((ub, w, c, u1, u2, u3, u4, u5, da, db, dout, wn));
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_precision_bf16_gdn_kernels() {
        let _serial = gpu_serial();
        let gpu = gpu_required();
        let (m, n_v, n_qk, s) = (3usize, 4usize, 2usize, 128usize);
        let scale = 1.0 / (s as f32).sqrt();
        let qk_n = m * n_v * s;
        let v_n = m * n_v * s;
        let state_n = n_v * s * s;
        let q: Vec<u16> = (0..qk_n).map(|i| bf(((i as f32) * 0.01).sin() * 0.1)).collect();
        let k: Vec<u16> = (0..qk_n).map(|i| bf(((i as f32) * 0.013).cos() * 0.1)).collect();
        let v: Vec<u16> = (0..v_n).map(|i| bf(((i as f32) * 0.007).sin())).collect();
        let g: Vec<u16> = (0..m * n_v).map(|i| bf(-0.1 - i as f32 * 0.001)).collect();
        let beta: Vec<u16> = vec![bf(0.5); m * n_v];
        let st0: Vec<f32> = (0..state_n).map(|i| ((i as f32) * 0.001).sin() * 0.01).collect();
        let (dq, dk, dv, dg, db) = (up(&gpu, &q), up(&gpu, &k), up(&gpu, &v), up(&gpu, &g), up(&gpu, &beta));
        let (mi, nv, nq, si) = (m as i32, n_v as i32, n_qk as i32, s as i32);
        let finite = |b: &DeviceBuffer<u16>, n: usize, nm: &str| {
            assert!(down(b, n).iter().all(|u| unbf(*u).is_finite()), "{nm} finite");
        };

        // bf16 state AR + verify
        let st16: Vec<u16> = st0.iter().map(|x| bf(*x)).collect();
        let d_st = up(&gpu, &st16);
        let d_dst = zeros::<u16>(&gpu, v_n);
        unsafe {
            assert_eq!(Bf16::gated_delta_net(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(), d_st.as_mut_ptr(), d_dst.as_mut_ptr(), 1, nv, nq, si, si, scale), 0);
        }
        gpu.sync();
        finite(&d_dst, n_v * s, "gated_delta_net dst");
        let d_st2 = up(&gpu, &st16);
        let d_ptok16 = zeros::<u16>(&gpu, m * state_n);
        let d_dst2 = zeros::<u16>(&gpu, v_n);
        unsafe {
            assert_eq!(Bf16::gated_delta_net_verify(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(), d_st2.as_mut_ptr(), d_ptok16.as_mut_ptr(), d_dst2.as_mut_ptr(), mi, nv, nq, si, si, scale), 0);
        }
        gpu.sync();
        finite(&d_dst2, v_n, "verify dst");

        // f32-state AR vs f32-state verify vs verify io
        let d_f1 = up(&gpu, &st0);
        let d_dst3 = zeros::<u16>(&gpu, v_n);
        unsafe {
            assert_eq!(Bf16::gated_delta_net_f32state(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(), d_f1.as_mut_ptr(), d_dst3.as_mut_ptr(), 1, nv, nq, si, si, scale), 0);
        }
        let d_f2 = up(&gpu, &st0);
        let d_pt2 = zeros::<f32>(&gpu, m * state_n);
        let d_dst4 = zeros::<u16>(&gpu, v_n);
        unsafe {
            assert_eq!(Bf16::gated_delta_net_verify_f32state(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(), d_f2.as_mut_ptr(), d_pt2.as_mut_ptr(), d_dst4.as_mut_ptr(), mi, nv, nq, si, si, scale), 0);
        }
        let d_in = up(&gpu, &st0);
        let d_out = zeros::<f32>(&gpu, state_n);
        let d_pt3 = zeros::<f32>(&gpu, m * state_n);
        let d_dst5 = zeros::<u16>(&gpu, v_n);
        unsafe {
            assert_eq!(Bf16::gated_delta_net_verify_f32state_io(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), d_pt3.as_mut_ptr(), d_dst5.as_mut_ptr(), mi, nv, nq, si, si, scale), 0);
        }
        gpu.sync();
        // the io variant must land on the same final state and outputs as the in-place variant
        assert_eq!(down(&d_f2, state_n), down(&d_out, state_n), "verify_f32state vs _io final state");
        assert_eq!(down(&d_dst4, v_n), down(&d_dst5, v_n), "verify_f32state vs _io dst");
        assert_eq!(down(&d_in, state_n), st0, "_io leaves state_in untouched");
        // first verify token equals the one-token AR step
        assert_eq!(down(&d_dst3, n_v * s), down(&d_dst4, v_n)[..n_v * s].to_vec(), "AR token 0 vs verify token 0");
        drop((dq, dk, dv, dg, db, d_st, d_dst, d_st2, d_ptok16, d_dst2, d_f1, d_dst3, d_f2, d_pt2, d_dst4, d_in, d_out, d_pt3, d_dst5));
        drop(gpu);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod sigmoid_gate_tests {
    use super::*;

    /// DA-18: device `dst * sigmoid(gate)` equals the host value within 1e-6 relative error.
    /// Panics when no GPU is available (no skip path).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn f32_sigmoid_gate_mul_matches_host() {
        let gpu = laiath_kernels::gpu::GpuDevice::init().expect("GpuDevice::init failed");
        let n = 4096usize;
        let mut seed = 0x1234_5678_u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) * 8.0 - 4.0
        };
        let gate_h: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let dst_h: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let gate = gpu.alloc::<f32>(n).unwrap();
        let dst = gpu.alloc::<f32>(n).unwrap();
        gate.copy_from_host(&gate_h).unwrap();
        dst.copy_from_host(&dst_h).unwrap();
        let rc = unsafe { <F32 as GdnPrecision>::sigmoid_gate_mul(gate.as_mut_ptr(), dst.as_mut_ptr(), n) };
        assert_eq!(rc, 0);
        let mut out = vec![0.0f32; n];
        dst.copy_to_host(&mut out).unwrap();
        for i in 0..n {
            let want = dst_h[i] * (1.0 / (1.0 + (-gate_h[i]).exp()));
            let err = (out[i] - want).abs() / want.abs().max(1e-12);
            assert!(err <= 1e-6 || (out[i] - want).abs() < 1e-7, "i={i} got {} want {want}", out[i]);
        }
    }
}
