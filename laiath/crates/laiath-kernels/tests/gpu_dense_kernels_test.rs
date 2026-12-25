// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the Qwen3-8B dense-path kernels added in #81d.1:
//!
//!   - `laiath_f32_to_bf16`                          — elementwise F32→BF16 cast
//!   - `laiath_onednn_matmul_bf16_batched`           — batched BF16 matmul (F32 C)
//!   - `laiath_causal_scale_softmax_bf16_out`        — fused causal + scale + softmax → BF16
//!   - `laiath_scale_softmax_bf16_out`               — fused non-causal + scale + softmax → BF16
//!   - `laiath_esimd_{rms_norm,swiglu}_bf16_out`     — fused kernels (task #83)
//!
//! All tests are self-contained (no model fixtures needed). Comparisons
//! against CPU reference with round-trip-through-BF16 inputs so the
//! oneDNN matmul unit sees the same numerical values as the CPU reference.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release --test gpu_dense_kernels_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::onednn;

// ---------------------------------------------------------------------------
// BF16 helpers (host-side, match the SYCL kernel's RNE rounding)
// ---------------------------------------------------------------------------

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

// ===========================================================================
// Test 1: F32 → BF16 cast
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_f32_to_bf16_matches_host() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Cover a range: normal values, values needing round-up (LSB-of-upper-
    // half = 1, fractional bit set), zero, negatives, large, small.
    let samples: Vec<f32> = (0..4096)
        .map(|i| ((i as f32) * 0.003).sin() * 2.0 - 1.0)
        .collect();
    let n = samples.len();

    let d_src = gpu.alloc::<f32>(n).expect("alloc src");
    let d_dst = gpu.alloc::<u16>(n).expect("alloc dst");
    d_src.copy_from_host(&samples).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_f32_to_bf16(d_src.as_ptr(), d_dst.as_mut_ptr(), n as i32)
    };
    assert_eq!(rc, 0, "f32_to_bf16 failed");

    let mut gpu_out = vec![0u16; n];
    d_dst.copy_to_host(&mut gpu_out).expect("d2h");

    let host_ref: Vec<u16> = samples.iter().map(|&x| f32_to_bf16(x)).collect();

    // Bit-exact match expected: GPU kernel and host helper use identical
    // round-to-nearest-even bit manipulation.
    let mut mismatches = 0;
    for i in 0..n {
        if gpu_out[i] != host_ref[i] {
            if mismatches < 5 {
                println!(
                    "  mismatch @ {i}: src={:e}, gpu=0x{:04x}, host=0x{:04x}",
                    samples[i], gpu_out[i], host_ref[i]
                );
            }
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} / {n} bf16 conversions disagree");
    println!("*** f32_to_bf16: {n} samples bit-exact vs host RNE reference ***");
}

// ===========================================================================
// Test 2: BF16 batched matmul
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_onednn_matmul_bf16_batched_correctness() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Shapes taken from Qwen3-8B GQA attention per-head:
    //   batch = n_heads (or n_heads*q_len variants),
    //   M = q_len, K = head_dim = 128, N = kv_len.
    for (batch, m, k, n, label) in [
        (32,   1, 128,   16, "attn Q@K^T decode ctx=16"),
        (32,   4, 128,  128, "attn Q@K^T bs4 ctx=128"),
        (32,  32, 128,  128, "attn Q@K^T prefill ctx=32"),
        (32,   4, 128,  128, "attn scores@V bs4"),
    ] {
        let total_a = batch * m * k;
        let total_b = batch * k * n;
        let total_c = batch * m * n;

        let a_f32: Vec<f32> = (0..total_a).map(|i| ((i as f32) * 0.007).sin() * 0.3).collect();
        let b_f32: Vec<f32> = (0..total_b).map(|i| ((i as f32) * 0.003).cos() * 0.3).collect();
        let a_bf16: Vec<u16> = a_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let b_bf16: Vec<u16> = b_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let a_rt: Vec<f32> = a_bf16.iter().map(|&x| bf16_to_f32(x)).collect();
        let b_rt: Vec<f32> = b_bf16.iter().map(|&x| bf16_to_f32(x)).collect();

        let d_a = gpu.alloc::<u16>(total_a).expect("alloc a");
        let d_b = gpu.alloc::<u16>(total_b).expect("alloc b");
        let d_c = gpu.alloc::<f32>(total_c).expect("alloc c");
        d_a.copy_from_host(&a_bf16).expect("h2d a");
        d_b.copy_from_host(&b_bf16).expect("h2d b");

        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched(
                d_a.as_ptr(), d_b.as_ptr(), d_c.as_mut_ptr(),
                batch as i32, m as i32, k as i32, n as i32,
            )
        };
        assert_eq!(rc, 0, "{label}: matmul_bf16_batched failed");

        let mut gpu_out = vec![0.0f32; total_c];
        d_c.copy_to_host(&mut gpu_out).expect("d2h c");

        // CPU reference using BF16-round-tripped inputs for numerical parity.
        let mut cpu_out = vec![0.0f32; total_c];
        for b_idx in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f64;
                    for p in 0..k {
                        let a_ij = a_rt[b_idx * m * k + i * k + p] as f64;
                        let b_ij = b_rt[b_idx * k * n + p * n + j] as f64;
                        sum += a_ij * b_ij;
                    }
                    cpu_out[b_idx * m * n + i * n + j] = sum as f32;
                }
            }
        }

        let mae = max_abs_err(&gpu_out, &cpu_out);
        let peak = cpu_out.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rel = mae / peak.max(1e-6);
        println!(
            "  {label:30}: batch={batch} [{m}x{k}]x[{k}x{n}]  \
             max_abs={mae:.3e}  peak={peak:.3e}  rel={rel:.2e}"
        );
        assert!(
            rel < 5e-2,
            "{label} rel err {rel} > 5% (max_abs {mae}, peak {peak})"
        );
    }
    println!("*** BF16 batched matmul correctness PASS ***");
}

// ===========================================================================
// Test 3: Fused causal-mask + scale + softmax
// ===========================================================================

// ===========================================================================
// Test 4: F32 [T,H,D] → BF16 [H,T,D] transpose+cast (fresh scratch)
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_f32_to_bf16_transpose_thd_to_htd() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Shapes from Qwen3-8B attention: Q [q_len, n_heads, head_dim] → scratch
    // [n_heads, q_len, head_dim]; K [q_len, n_kv, head_dim] same idea.
    for (t, h, d, label) in [
        (1,  32, 128, "Q decode"),
        (4,  32, 128, "Q bs4"),
        (32, 32, 128, "Q prefill"),
        (4,   8, 128, "K bs4"),
    ] {
        let n = t * h * d;
        let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.011).sin() * 0.7).collect();

        let d_src = gpu.alloc::<f32>(n).expect("alloc src");
        let d_dst = gpu.alloc::<u16>(n).expect("alloc dst");
        d_src.copy_from_host(&src).expect("h2d");

        let dst_head_stride = (t * d) as i32;
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                d_src.as_ptr(), d_dst.as_mut_ptr(),
                t as i32, h as i32, d as i32, dst_head_stride,
            )
        };
        assert_eq!(rc, 0, "{label}: kernel failed");

        let mut gpu_out = vec![0u16; n];
        d_dst.copy_to_host(&mut gpu_out).expect("d2h");

        // CPU reference: for each (t_i, h_i, d_i):
        //   src[t_i * H*D + h_i*D + d_i] → dst[h_i * T*D + t_i*D + d_i]
        for t_i in 0..t {
            for h_i in 0..h {
                for d_i in 0..d {
                    let src_idx = t_i * h * d + h_i * d + d_i;
                    let dst_idx = h_i * t * d + t_i * d + d_i;
                    let expected = f32_to_bf16(src[src_idx]);
                    assert_eq!(
                        gpu_out[dst_idx], expected,
                        "{label}: mismatch @ (t={t_i}, h={h_i}, d={d_i})",
                    );
                }
            }
        }
        println!("  {label:15}: [T={t}, H={h}, D={d}] → [H, T, D] bit-exact");
    }
    println!("*** f32_to_bf16_transpose_thd_to_htd PASS ***");
}

// Also test the strided variant (writing into a KV-cache-like buffer at offset)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_f32_to_bf16_transpose_thd_to_htd_strided() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Simulate writing Q_len=4 K tokens into a KV cache [n_kv=8, max_ctx=64, D=128]
    // at position pos=10. cache view for head h starts at h*max_ctx*D; we write
    // to cache[h, pos..pos+T, :] for each h.
    let t = 4;
    let h = 8;
    let d = 128;
    let max_ctx = 64;
    let pos = 10;

    let src_n = t * h * d;
    let cache_n = h * max_ctx * d;
    let src: Vec<f32> = (0..src_n).map(|i| ((i as f32) * 0.013).sin()).collect();
    // Pre-fill cache with a sentinel so we can verify only the written slab changed.
    let cache_init: Vec<u16> = (0..cache_n).map(|i| i as u16).collect();

    let d_src = gpu.alloc::<f32>(src_n).expect("alloc src");
    let d_cache = gpu.alloc::<u16>(cache_n).expect("alloc cache");
    d_src.copy_from_host(&src).expect("h2d src");
    d_cache.copy_from_host(&cache_init).expect("h2d cache");

    // Write into cache[h, pos..pos+T, :]. dst = cache_base + pos*D;
    // dst_head_stride_elems = max_ctx * D (walks between head slabs).
    let dst_offset = (pos * d) as usize;
    let rc = unsafe {
        elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
            d_src.as_ptr(),
            d_cache.as_mut_ptr().add(dst_offset),
            t as i32, h as i32, d as i32, (max_ctx * d) as i32,
        )
    };
    assert_eq!(rc, 0, "strided write failed");

    let mut gpu_cache = vec![0u16; cache_n];
    d_cache.copy_to_host(&mut gpu_cache).expect("d2h");

    // Verify: cache[h, pos..pos+T, :] == f32_to_bf16(src[:, h, :]) per head,
    // and cache[h, j, :] for j outside [pos, pos+T) is unchanged from sentinel.
    for h_i in 0..h {
        for j in 0..max_ctx {
            for d_i in 0..d {
                let cache_idx = h_i * max_ctx * d + j * d + d_i;
                let cache_val = gpu_cache[cache_idx];
                if j >= pos && j < pos + t {
                    let t_i = j - pos;
                    let src_idx = t_i * h * d + h_i * d + d_i;
                    let expected = f32_to_bf16(src[src_idx]);
                    assert_eq!(cache_val, expected,
                        "mismatch in written slab @ (h={h_i}, j={j}, d_i={d_i})");
                } else {
                    let sentinel = cache_idx as u16;
                    assert_eq!(cache_val, sentinel,
                        "cache outside written range corrupted @ (h={h_i}, j={j}, d_i={d_i})");
                }
            }
        }
    }
    println!("*** strided KV-cache-style write: {t} tokens × {h} heads into slot {pos} verified ***");
}

// ===========================================================================
// Test 5: F32 [H,T,D] → BF16 [T,H*D] inverse transpose+cast
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_f32_to_bf16_transpose_htd_to_thd() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Attention output shape: [n_heads=32, q_len, head_dim=128] F32 →
    // [q_len, n_heads*head_dim=4096] BF16 for o_proj input.
    for (h, t, d) in [(32, 1, 128), (32, 4, 128), (8, 4, 128)] {
        let n = h * t * d;
        let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).cos() * 0.5).collect();

        let d_src = gpu.alloc::<f32>(n).expect("alloc src");
        let d_dst = gpu.alloc::<u16>(n).expect("alloc dst");
        d_src.copy_from_host(&src).expect("h2d");

        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(
                d_src.as_ptr(), d_dst.as_mut_ptr(),
                h as i32, t as i32, d as i32,
            )
        };
        assert_eq!(rc, 0);

        let mut gpu_out = vec![0u16; n];
        d_dst.copy_to_host(&mut gpu_out).expect("d2h");

        // src [H, T, D] → dst [T, H*D] (= [T, H, D])
        for h_i in 0..h {
            for t_i in 0..t {
                for d_i in 0..d {
                    let src_idx = h_i * t * d + t_i * d + d_i;
                    let dst_idx = t_i * h * d + h_i * d + d_i;
                    let expected = f32_to_bf16(src[src_idx]);
                    assert_eq!(gpu_out[dst_idx], expected);
                }
            }
        }
        println!("  htd_to_thd [H={h}, T={t}, D={d}] bit-exact");
    }
    println!("*** f32_to_bf16_transpose_htd_to_thd PASS ***");
}

// ===========================================================================
// Test 6: GQA repeat_kv on BF16
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_repeat_kv_bf16() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Qwen3-8B GQA: n_kv=8, n_heads=32, repeat=4. Use strided source to
    // simulate reading from a KV cache where T <= max_ctx.
    for (n_src, n_dst, t, d, max_ctx, label) in [
        (8, 32,   1, 128, 1,    "decode ctx=1"),
        (8, 32,  17, 128, 64,   "prefill ctx=17 of max=64"),
        (8, 32,   4, 128, 128,  "bs4 ctx=4"),
        (4, 16,   8, 64,  8,    "small shape"),
    ] {
        let src_n = n_src * max_ctx * d;
        let dst_n = n_dst * t * d;
        // Fill source with deterministic values so we can spot-check replication.
        let src: Vec<u16> = (0..src_n).map(|i| (i & 0xFFFF) as u16).collect();

        let d_src = gpu.alloc::<u16>(src_n).expect("alloc src");
        let d_dst = gpu.alloc::<u16>(dst_n).expect("alloc dst");
        d_src.copy_from_host(&src).expect("h2d");

        let rc = unsafe {
            elementwise::laiath_repeat_kv_bf16(
                d_src.as_ptr(), d_dst.as_mut_ptr(),
                n_src as i32, n_dst as i32,
                t as i32, d as i32, (max_ctx * d) as i32,
            )
        };
        assert_eq!(rc, 0);

        let mut gpu_out = vec![0u16; dst_n];
        d_dst.copy_to_host(&mut gpu_out).expect("d2h");

        let repeat = n_dst / n_src;
        for dh in 0..n_dst {
            let sh = dh / repeat;
            for t_i in 0..t {
                for d_i in 0..d {
                    let src_idx = sh * max_ctx * d + t_i * d + d_i;
                    let dst_idx = dh * t * d + t_i * d + d_i;
                    assert_eq!(gpu_out[dst_idx], src[src_idx],
                        "{label}: mismatch @ (dst_h={dh}, src_h={sh}, t={t_i}, d={d_i})");
                }
            }
        }
        println!("  {label:22}: {n_src}→{n_dst} heads, T={t}, D={d} OK");
    }
    println!("*** repeat_kv_bf16 PASS ***");
}

// ===========================================================================
// Test 7: BF16 batched matmul A @ B^T (stride trick)
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_onednn_matmul_bf16_batched_bt() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Q [n_heads, q_len, head_dim] @ K_exp^T [n_heads, head_dim, kv_len]
    //   → scores [n_heads, q_len, kv_len]
    // K_exp is stored as [n_heads, kv_len, head_dim], used as K^T via stride.
    for (batch, m, k, n, label) in [
        (32,  1, 128,  16, "Q@K^T decode ctx=16"),
        (32,  4, 128, 128, "Q@K^T bs4 ctx=128"),
        (32, 32, 128,  32, "Q@K^T prefill ctx=32"),
    ] {
        let total_a = batch * m * k;
        let total_b = batch * n * k;  // stored as [batch, N, K]
        let total_c = batch * m * n;

        let a_f32: Vec<f32> = (0..total_a).map(|i| ((i as f32) * 0.005).sin() * 0.3).collect();
        let b_f32: Vec<f32> = (0..total_b).map(|i| ((i as f32) * 0.003).cos() * 0.3).collect();
        let a_bf16: Vec<u16> = a_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let b_bf16: Vec<u16> = b_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let a_rt: Vec<f32> = a_bf16.iter().map(|&x| bf16_to_f32(x)).collect();
        let b_rt: Vec<f32> = b_bf16.iter().map(|&x| bf16_to_f32(x)).collect();

        let d_a = gpu.alloc::<u16>(total_a).expect("alloc a");
        let d_b = gpu.alloc::<u16>(total_b).expect("alloc b");
        let d_c = gpu.alloc::<f32>(total_c).expect("alloc c");
        d_a.copy_from_host(&a_bf16).expect("h2d a");
        d_b.copy_from_host(&b_bf16).expect("h2d b");

        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                d_a.as_ptr(), d_b.as_ptr(), d_c.as_mut_ptr(),
                batch as i32, m as i32, k as i32, n as i32,
            )
        };
        assert_eq!(rc, 0, "{label}: matmul_bf16_batched_bt failed");

        let mut gpu_out = vec![0.0f32; total_c];
        d_c.copy_to_host(&mut gpu_out).expect("d2h");

        // CPU ref: C[b, i, j] = sum_p A[b, i, p] * B[b, j, p]  (note: B[j, p] is K^T[p, j])
        let mut cpu_out = vec![0.0f32; total_c];
        for b_idx in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f64;
                    for p in 0..k {
                        let a_v = a_rt[b_idx * m * k + i * k + p] as f64;
                        let b_v = b_rt[b_idx * n * k + j * k + p] as f64;
                        sum += a_v * b_v;
                    }
                    cpu_out[b_idx * m * n + i * n + j] = sum as f32;
                }
            }
        }

        let mae = max_abs_err(&gpu_out, &cpu_out);
        let peak = cpu_out.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let rel = mae / peak.max(1e-6);
        println!(
            "  {label:22}: batch={batch} [{m}x{k}]×[{k}x{n}] (B stored {n}x{k})  \
             max_abs={mae:.3e}  rel={rel:.2e}"
        );
        assert!(rel < 5e-2, "{label}: rel err {rel} > 5%");
    }
    println!("*** BF16 matmul_bf16_batched_bt PASS ***");
}

fn cpu_causal_scale_softmax(
    scores: &[f32],
    n_heads: usize,
    q_len: usize,
    kv_len: usize,
    start_pos: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; scores.len()];
    for h in 0..n_heads {
        for qi in 0..q_len {
            let row_off = (h * q_len + qi) * kv_len;
            let abs_pos = start_pos + qi;

            // Phase 1: find max after scale + mask.
            let mut max_val = f32::NEG_INFINITY;
            for j in 0..kv_len {
                let v = if j > abs_pos {
                    f32::NEG_INFINITY
                } else {
                    scores[row_off + j] * scale
                };
                if v > max_val { max_val = v; }
            }

            // Phase 2: exp and sum.
            let mut sum = 0.0f64;
            for j in 0..kv_len {
                let v = if j > abs_pos {
                    f32::NEG_INFINITY
                } else {
                    scores[row_off + j] * scale
                };
                let e = (v - max_val).exp();
                out[row_off + j] = e;
                sum += e as f64;
            }

            // Phase 3: normalize.
            let inv_sum = 1.0 / sum as f32;
            for j in 0..kv_len {
                out[row_off + j] *= inv_sum;
            }
        }
    }
    out
}

// The pre-#83 regression test `test_causal_scale_softmax_matches_cpu`
// was removed when `laiath_causal_scale_softmax` (F32-output) was dropped.
// The BF16-output fused sibling is covered by
// `test_causal_scale_softmax_bf16_out_matches_cpu` below (same CPU
// reference, stricter mask check, added BF16 round-trip tolerance).

// ===========================================================================
// Task #83 — BF16-output fused kernel variants.
// Each new kernel must produce BF16 output bit-identical to:
//     F32-output kernel  ►  laiath_f32_to_bf16
// i.e. fusing the cast doesn't change a single output bit.
// ===========================================================================

fn bf16_slice_equal(got: &[u16], want: &[u16], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut mismatches = 0;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if g != w {
            if mismatches < 8 {
                eprintln!(
                    "  {label}: mismatch at {i}: got {g:#06x} ({}) want {w:#06x} ({})",
                    bf16_to_f32(g), bf16_to_f32(w),
                );
            }
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{label}: {mismatches} bit-inexact positions");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_esimd_rms_norm_bf16_out_matches_f32_then_cast() {
    let gpu = GpuDevice::init().expect("GPU init");

    // ncols is always even in production (hidden=4096, head_dim=128,
    // intermediate=12288), so the BF16 block_store at row-offset
    // `ncols*2` is always 4-byte aligned. Odd ncols would violate that
    // — we don't test it because no caller exercises it.
    for (nrows, ncols) in [(8, 4096), (5, 4096), (3, 11008), (7, 64), (4, 72)] {
        let x_host: Vec<f32> = (0..nrows * ncols)
            .map(|i| ((i * 13 + 7) % 997) as f32 * 0.01 - 5.0)
            .collect();
        let w_host: Vec<f32> = (0..ncols)
            .map(|i| 0.9 + (i % 32) as f32 * 0.003)
            .collect();
        let eps = 1e-6f32;

        let d_x = gpu.alloc::<f32>(x_host.len()).unwrap();
        let d_w = gpu.alloc::<f32>(w_host.len()).unwrap();
        d_x.copy_from_host(&x_host).unwrap();
        d_w.copy_from_host(&w_host).unwrap();

        let d_ref_f32 = gpu.alloc::<f32>(x_host.len()).unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                d_x.as_ptr(), d_w.as_ptr(), d_ref_f32.as_mut_ptr(),
                nrows as i32, ncols as i32, eps,
            )
        };
        assert_eq!(rc, 0);
        let d_ref_bf16 = gpu.alloc::<u16>(x_host.len()).unwrap();
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16(
                d_ref_f32.as_ptr(), d_ref_bf16.as_mut_ptr(), x_host.len() as i32,
            )
        };
        assert_eq!(rc, 0);
        let mut ref_host = vec![0u16; x_host.len()];
        d_ref_bf16.copy_to_host(&mut ref_host).unwrap();

        let d_got = gpu.alloc::<u16>(x_host.len()).unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_bf16_out(
                d_x.as_ptr(), d_w.as_ptr(), d_got.as_mut_ptr(),
                nrows as i32, ncols as i32, eps,
            )
        };
        assert_eq!(rc, 0);
        let mut got_host = vec![0u16; x_host.len()];
        d_got.copy_to_host(&mut got_host).unwrap();

        bf16_slice_equal(
            &got_host, &ref_host,
            &format!("esimd_rms_norm_bf16_out({nrows}x{ncols})"),
        );
    }
    println!("*** esimd_rms_norm_bf16_out: bit-exact vs rms_norm+cast ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_esimd_swiglu_bf16_out_matches_f32_then_cast() {
    let gpu = GpuDevice::init().expect("GPU init");

    for n in [64, 4096, 12288, 71] {
        let g_host: Vec<f32> = (0..n)
            .map(|i| ((i * 7 + 3) % 991) as f32 * 0.01 - 4.5)
            .collect();
        let u_host: Vec<f32> = (0..n)
            .map(|i| ((i * 11 + 5) % 983) as f32 * 0.01 - 4.5)
            .collect();

        let d_g = gpu.alloc::<f32>(n).unwrap();
        let d_u = gpu.alloc::<f32>(n).unwrap();
        d_g.copy_from_host(&g_host).unwrap();
        d_u.copy_from_host(&u_host).unwrap();

        let d_ref_f32 = gpu.alloc::<f32>(n).unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_swiglu(
                d_g.as_ptr(), d_u.as_ptr(), d_ref_f32.as_mut_ptr(), n as i32,
            )
        };
        assert_eq!(rc, 0);
        let d_ref_bf16 = gpu.alloc::<u16>(n).unwrap();
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16(
                d_ref_f32.as_ptr(), d_ref_bf16.as_mut_ptr(), n as i32,
            )
        };
        assert_eq!(rc, 0);
        let mut ref_host = vec![0u16; n];
        d_ref_bf16.copy_to_host(&mut ref_host).unwrap();

        let d_got = gpu.alloc::<u16>(n).unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_swiglu_bf16_out(
                d_g.as_ptr(), d_u.as_ptr(), d_got.as_mut_ptr(), n as i32,
            )
        };
        assert_eq!(rc, 0);
        let mut got_host = vec![0u16; n];
        d_got.copy_to_host(&mut got_host).unwrap();

        bf16_slice_equal(
            &got_host, &ref_host,
            &format!("esimd_swiglu_bf16_out(n={n})"),
        );
    }
    println!("*** esimd_swiglu_bf16_out: bit-exact vs swiglu+cast ***");
}

// ===========================================================================
// Test: `laiath_esimd_swiglu` is safe to run in-place (dst == gate).
//
// Guards the host-side `shared_act`-onto-`shared_gate_out` scratch aliasing
// in the Qwen3.8-27B dense FFN path: the kernel is a strict index-identity
// elementwise map (dst[i] depends only on gate[i]/up[i]), so an in-place run
// must be *bit-exact* against the out-of-place run. Any divergence means a
// cross-lane/cross-thread read-after-write hazard and the aliasing is unsafe.
//
// Sizes cover the EPT-aligned vector fast path (64), the production dense-FFN
// size (4096 * 17408), and a size with a scalar-tail remainder
// (17408 * 1000 + 37, i.e. n % 64 != 0).
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_esimd_swiglu_inplace_matches_out_of_place() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for n in [64usize, 4096 * 17408, 17408 * 1000 + 37] {
        let g_host: Vec<f32> = (0..n)
            .map(|i| ((i * 7 + 3) % 991) as f32 * 0.01 - 4.5)
            .collect();
        let u_host: Vec<f32> = (0..n)
            .map(|i| ((i * 11 + 5) % 983) as f32 * 0.01 - 4.5)
            .collect();

        let d_g = gpu.alloc::<f32>(n).unwrap();
        let d_u = gpu.alloc::<f32>(n).unwrap();
        d_g.copy_from_host(&g_host).unwrap();
        d_u.copy_from_host(&u_host).unwrap();

        // Out-of-place reference: dst is a distinct buffer.
        let d_ref = gpu.alloc::<f32>(n).unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_swiglu(
                d_g.as_ptr(), d_u.as_ptr(), d_ref.as_mut_ptr(), n as i32,
            )
        };
        assert_eq!(rc, 0, "out-of-place swiglu(n={n}) failed");
        let mut ref_host = vec![0.0f32; n];
        d_ref.copy_to_host(&mut ref_host).unwrap();

        // In-place: dst == gate.
        let d_g2 = gpu.alloc::<f32>(n).unwrap();
        d_g2.copy_from_host(&g_host).unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_swiglu(
                d_g2.as_ptr(), d_u.as_ptr(), d_g2.as_mut_ptr(), n as i32,
            )
        };
        assert_eq!(rc, 0, "in-place swiglu(n={n}) failed");
        let mut got_host = vec![0.0f32; n];
        d_g2.copy_to_host(&mut got_host).unwrap();

        // Tolerance: exact, 0 ULP. Compare raw bit patterns.
        let mut mismatches = 0usize;
        for i in 0..n {
            if got_host[i].to_bits() != ref_host[i].to_bits() {
                if mismatches < 8 {
                    eprintln!(
                        "  swiglu in-place(n={n}): mismatch at {i}: \
                         got {:#010x} ({}) want {:#010x} ({}) [gate={} up={}]",
                        got_host[i].to_bits(), got_host[i],
                        ref_host[i].to_bits(), ref_host[i],
                        g_host[i], u_host[i],
                    );
                }
                mismatches += 1;
            }
        }
        assert_eq!(
            mismatches, 0,
            "swiglu in-place(n={n}): {mismatches} of {n} positions diverge from out-of-place"
        );
        println!("  swiglu in-place(n={n}): bit-exact ({n} elements)");
    }
    println!("*** esimd_swiglu in-place (dst == gate): bit-exact vs out-of-place ***");
}

// CPU softmax reference (non-causal). Every column participates.
fn cpu_scale_softmax(
    scores: &[f32],
    n_heads: usize,
    q_len: usize,
    kv_len: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; scores.len()];
    for h in 0..n_heads {
        for qi in 0..q_len {
            let row_off = (h * q_len + qi) * kv_len;
            let mut max_val = f32::NEG_INFINITY;
            for j in 0..kv_len {
                let v = scores[row_off + j] * scale;
                if v > max_val { max_val = v; }
            }
            let mut sum = 0.0f64;
            for j in 0..kv_len {
                let e = (scores[row_off + j] * scale - max_val).exp();
                out[row_off + j] = e;
                sum += e as f64;
            }
            let inv_sum = 1.0 / sum as f32;
            for j in 0..kv_len {
                out[row_off + j] *= inv_sum;
            }
        }
    }
    out
}

// Compare two BF16 slices via their F32 round-trip values. GPU softmax
// uses device-level sycl::exp and warp-permute reductions, which diverge
// from the CPU's serial libm exp by a few ULP. BF16 has ~8-bit mantissa
// precision → ~4e-3 relative precision. We allow 1% relative error for
// non-trivial entries and assert masked positions are exactly zero.
fn bf16_slice_close(got: &[u16], want_f32: &[f32], label: &str, rtol: f32) {
    assert_eq!(got.len(), want_f32.len(), "{label}: length mismatch");
    let mut worst_rel = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want_f32.iter()).enumerate() {
        let got_f = bf16_to_f32(g);
        let want_b = bf16_to_f32(f32_to_bf16(w));
        let diff = (got_f - want_b).abs();
        let denom = want_b.abs().max(1e-4);
        let rel = diff / denom;
        if rel > worst_rel { worst_rel = rel; worst_i = i; }
    }
    assert!(
        worst_rel < rtol,
        "{label}: worst rel {worst_rel:.2e} at idx {worst_i} (got={}, want~{}) > tol {rtol:.2e}",
        bf16_to_f32(got[worst_i]), want_f32[worst_i],
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_causal_scale_softmax_bf16_out_matches_cpu() {
    let gpu = GpuDevice::init().expect("GPU init");

    for (n_heads, q_len, kv_len, start_pos) in [
        (32, 4, 96, 30),
        (8, 1, 256, 250),
        (4, 8, 64, 16),
        (32, 16, 64, 0),
    ] {
        let rows = n_heads * q_len;
        let total = rows * kv_len;
        let scores: Vec<f32> = (0..total)
            .map(|i| ((i * 17 + 11) % 953) as f32 * 0.001 - 0.4)
            .collect();
        let scale = 1.0f32 / (128.0f32).sqrt();

        let d_in = gpu.alloc::<f32>(total).unwrap();
        d_in.copy_from_host(&scores).unwrap();

        let d_got = gpu.alloc::<u16>(total).unwrap();
        let rc = unsafe {
            elementwise::laiath_causal_scale_softmax_bf16_out(
                d_in.as_ptr(), d_got.as_mut_ptr(),
                n_heads as i32, q_len as i32, kv_len as i32,
                start_pos as i32, scale,
            )
        };
        assert_eq!(rc, 0);
        let mut got_host = vec![0u16; total];
        d_got.copy_to_host(&mut got_host).unwrap();

        let cpu_ref = cpu_causal_scale_softmax(
            &scores, n_heads, q_len, kv_len, start_pos, scale,
        );

        // Masked positions (j > abs_pos) must be exactly zero — softmax
        // of [-inf] = 0, BF16-encoded as 0x0000.
        for h in 0..n_heads {
            for qi in 0..q_len {
                let abs_pos = start_pos + qi;
                for j in (abs_pos + 1)..kv_len {
                    let v = got_host[(h * q_len + qi) * kv_len + j];
                    assert_eq!(v, 0u16,
                        "h={n_heads},q={q_len},k={kv_len},s={start_pos}: \
                         mask slot (h={h},qi={qi},j={j}) = {v:#06x} not 0",
                    );
                }
            }
        }

        bf16_slice_close(
            &got_host, &cpu_ref,
            &format!("causal_scale_softmax_bf16_out(h={n_heads},q={q_len},k={kv_len},s={start_pos})"),
            1e-2,  // bf16 ~4e-3 ULP × exp/reduction drift headroom
        );
    }
    println!("*** causal_scale_softmax_bf16_out: within 1% of CPU ref ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_scale_softmax_bf16_out_matches_cpu() {
    let gpu = GpuDevice::init().expect("GPU init");

    for (n_heads, q_len, kv_len) in [
        (32, 4, 96),
        (32, 16, 33),
        (8, 2, 256),
        (4, 3, 64),
    ] {
        let rows = n_heads * q_len;
        let total = rows * kv_len;
        let scores: Vec<f32> = (0..total)
            .map(|i| ((i * 19 + 5) % 967) as f32 * 0.001 - 0.5)
            .collect();
        let scale = 1.0f32 / (128.0f32).sqrt();

        let d_in = gpu.alloc::<f32>(total).unwrap();
        d_in.copy_from_host(&scores).unwrap();

        let d_got = gpu.alloc::<u16>(total).unwrap();
        let rc = unsafe {
            elementwise::laiath_scale_softmax_bf16_out(
                d_in.as_ptr(), d_got.as_mut_ptr(),
                n_heads as i32, q_len as i32, kv_len as i32, scale,
            )
        };
        assert_eq!(rc, 0);
        let mut got_host = vec![0u16; total];
        d_got.copy_to_host(&mut got_host).unwrap();

        let cpu_ref = cpu_scale_softmax(&scores, n_heads, q_len, kv_len, scale);

        bf16_slice_close(
            &got_host, &cpu_ref,
            &format!("scale_softmax_bf16_out(h={n_heads},q={q_len},k={kv_len})"),
            1e-2,
        );
    }
    println!("*** scale_softmax_bf16_out: within 1% of CPU ref ***");
}


#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
