// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-layer debug instrumentation for the Qwen forward path.
//!
//! Issue #643. Lifted out of forward_qwen's int4 mod into a sibling
//! file. Hosts the four `trace_*` helpers gated by the
//! `LAIATH_LAYER_TRACE` env var. Used by bench
//! `--radix-multi-turn-verify` to bisect cold-vs-radix-hit divergence
//! layer by layer.

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

/// `layer` host-trace span for the prefill loops, same fields as decode's (`il=` `kind=`) plus `phase=`, so xe_fault.py can
/// name the model layer of a prefill fault. `None` (no `format!`, no allocation) unless `LAIATH_TRACE_KERNELS` is on.
pub(crate) fn layer_span(
    weights: &crate::model::weights::ModelWeights,
    il: usize,
    phase: &str,
) -> Option<laiath_kernels::trace::Span> {
    if !laiath_kernels::trace::enabled() {
        return None;
    }
    let kind = match weights.layer_types.get(il) {
        Some(crate::model::weights::LayerType::Gdn) => "gdn",
        Some(crate::model::weights::LayerType::FullAttention | crate::model::weights::LayerType::SlidingWindow) => "fa",
        None => "?",
    };
    Some(laiath_kernels::trace_span!("layer", "il={} kind={} phase={}", il, kind, phase))
}

// Issue #841 PTL-vs-local follow-up (2026-07-07): generic raw-byte hash,
// element-type-agnostic (works for f32 OR bf16/u16 device buffers without
// needing per-dtype interpretation) so it can be dropped into the
// `GdnPrecision`-generic GDN sub-stage pipeline (gdn.rs) to bisect exactly
// which sub-stage first diverges cross-device, now that the whole-layer
// attn_out trace localized the divergence to the GDN kernel (vs the
// preceding FA layer, confirmed bit-identical). Gated behind
// LAIATH_LAYER_TRACE=1 like the other trace_* helpers.
#[allow(dead_code)]
pub(crate) fn trace_raw_hash<T: Copy>(
    gpu: &GpuDevice,
    ptr: *const T,
    n_elems: usize,
    layer_ix: usize,
    label: &str,
) {
    if laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() != Some("1") {
        return;
    }
    let runtime_tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| "?".to_string());
    gpu.sync();
    let n_bytes = n_elems * std::mem::size_of::<T>();
    let mut host = vec![0u8; n_bytes];
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            host.as_mut_ptr(),
            ptr as *const u8,
            n_bytes as i64,
        )
    };
    if rc != 0 {
        eprintln!("[trace/{runtime_tag}/L{layer_ix}/{label}] d2h rc={rc}");
        return;
    }
    let mut bits: u64 = 0xcbf29ce484222325;
    for &b in host.iter() {
        bits ^= b as u64;
        bits = bits.wrapping_mul(0x100000001b3);
    }
    eprintln!(
        "[trace/{runtime_tag}/L{layer_ix}/{label}] rawhash={bits:016x} n_elems={n_elems} elem_size={}",
        std::mem::size_of::<T>()
    );
}


// Debug: download last token's f32 buffer from GPU and print a compact
// checksum + first 4 values, tagged by (tag, layer). Env-gated behind
// LAIATH_LAYER_TRACE=1 so it's free in normal runs. Used by
// bench --radix-multi-turn-verify to diff cold-vs-radix-hit paths and
// find the first divergent layer. `seq_len` is how many tokens the
// kernel just processed (write is at the LAST); `n_per_token` is
// typically hidden_size for attn_out.
// Debug helper: hash+first4 of an arbitrary f32 device buffer, first
// `n_sample` elements. Used to probe GDN state / conv_state at L0
// entry to isolate whether fork-and-swap delivered the right state.
#[cfg(feature = "sycl")]
#[allow(dead_code)]
pub(crate) fn trace_state_f32(
    gpu: &GpuDevice,
    buf: &DeviceBuffer<f32>,
    n_sample: usize,
    layer_ix: usize,
    label: &str,
) {
    if laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() != Some("1") {
        return;
    }
    let runtime_tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| "?".to_string());
    gpu.sync();
    let n = n_sample.min(buf.len());
    let mut host = vec![0f32; n];
    if buf.copy_to_host(&mut host).is_err() {
        eprintln!("[trace/{runtime_tag}/L{layer_ix}/{label}] copy_to_host failed");
        return;
    }
    let mut sum_sq: f64 = 0.0;
    let mut max_abs: f32 = 0.0;
    let mut bits: u64 = 0xcbf29ce484222325;
    for &v in host.iter() {
        sum_sq += (v as f64) * (v as f64);
        max_abs = max_abs.max(v.abs());
        bits ^= v.to_bits() as u64;
        bits = bits.wrapping_mul(0x100000001b3);
    }
    let l2 = sum_sq.sqrt();
    eprintln!(
        "[trace/{runtime_tag}/L{layer_ix}/{label}] hash={:016x} L2={:.6} max|x|={:.6} n={} first4={:.4},{:.4},{:.4},{:.4}",
        bits, l2, max_abs, n, host[0], host.get(1).copied().unwrap_or(0.0),
        host.get(2).copied().unwrap_or(0.0), host.get(3).copied().unwrap_or(0.0)
    );
}

// Dump bf16 K at a given (block_id, slot_in_block) from the paged pool.
// Reads kv_stride u16 elements starting at block_id * page_size *
// kv_stride + slot_in_block * kv_stride. Used to compare cold vs hit
// reading of the same absolute token position.
#[cfg(feature = "sycl")]
#[allow(dead_code)]
pub(crate) fn trace_paged_k_bf16(
    gpu: &GpuDevice,
    k_base: *const u16,
    block_id: i32,
    slot_in_block: usize,
    page_size: usize,
    kv_stride: usize,
    layer_ix: usize,
    label: &str,
) {
    if laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() != Some("1") {
        return;
    }
    let runtime_tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| "?".to_string());
    gpu.sync();
    let offset = (block_id as usize * page_size + slot_in_block) * kv_stride;
    let src = unsafe { k_base.add(offset) };
    let mut host_u16 = vec![0u16; 8];
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            host_u16.as_mut_ptr() as *mut u8,
            src as *const u8,
            16,
        )
    };
    if rc != 0 {
        eprintln!("[trace/{runtime_tag}/L{layer_ix}/{label}] d2h rc={rc}");
        return;
    }
    // bf16 -> f32 (high 16 bits are the mantissa/exp, low 16 bits are 0).
    let to_f32 = |b: u16| f32::from_bits((b as u32) << 16);
    let f: Vec<f32> = host_u16.iter().map(|&b| to_f32(b)).collect();
    eprintln!(
        "[trace/{runtime_tag}/L{layer_ix}/{label}] block={} slot={} off={} first8={:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
        block_id, slot_in_block, offset,
        f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
    );
}

// Dump the first N entries of block_table for a session's FA layer.
#[cfg(feature = "sycl")]
#[allow(dead_code)]
pub(crate) fn trace_block_table(
    gpu: &GpuDevice,
    bt_dev: *const i32,
    n: usize,
    layer_ix: usize,
    label: &str,
) {
    if laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() != Some("1") {
        return;
    }
    let runtime_tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| "?".to_string());
    gpu.sync();
    let mut host = vec![0i32; n];
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            host.as_mut_ptr() as *mut u8,
            bt_dev as *const u8,
            (n * 4) as i64,
        )
    };
    if rc != 0 {
        eprintln!("[trace/{runtime_tag}/L{layer_ix}/{label}] bt d2h rc={rc}");
        return;
    }
    eprintln!("[trace/{runtime_tag}/L{layer_ix}/{label}] block_table[0..{n}]={:?}", host);
}

#[cfg(feature = "sycl")]
#[allow(dead_code)]
pub(crate) fn trace_layer_attn_out(
    gpu: &GpuDevice,
    buf: &DeviceBuffer<f32>,
    seq_len: usize,
    n_per_token: usize,
    layer_ix: usize,
    tag: &str,
) {
    if laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() != Some("1") {
        return;
    }
    // Bench injects a per-turn tag via LAIATH_LAYER_TRACE_TAG so cold
    // and radix-hit runs can be grep-diffed. Default to the caller-
    // supplied compile-time tag when the env var is absent.
    let runtime_tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| tag.to_string());
    gpu.sync();
    let total = seq_len * n_per_token;
    let mut host = vec![0f32; total];
    if buf.copy_to_host(&mut host).is_err() {
        eprintln!("[trace/{runtime_tag}/L{layer_ix}] copy_to_host failed");
        return;
    }
    let off = (seq_len - 1) * n_per_token;
    let last = &host[off..off + n_per_token];
    let mut sum_sq: f64 = 0.0;
    let mut max_abs: f32 = 0.0;
    let mut bits: u64 = 0xcbf29ce484222325;
    for &v in last {
        sum_sq += (v as f64) * (v as f64);
        max_abs = max_abs.max(v.abs());
        bits ^= v.to_bits() as u64;
        bits = bits.wrapping_mul(0x100000001b3);
    }
    let l2 = sum_sq.sqrt();
    eprintln!(
        "[trace/{runtime_tag}/L{layer_ix}] hash={:016x} L2={:.6} max|x|={:.6} first4={:.4},{:.4},{:.4},{:.4}",
        bits, l2, max_abs, last[0], last[1], last[2], last[3]
    );
}

