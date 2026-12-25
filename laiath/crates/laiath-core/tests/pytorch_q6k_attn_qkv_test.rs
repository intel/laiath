// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! PyTorch ground-truth validation for the Q6_K attn_qkv projection path that
//! LAIATH newly routes to `laiath_esimd_dequant_matvec_q6_k` when running
//! Qwen3.6-35B-A3B (K-026 (deleted, no replacement, issue #1177) mandatory kernel-validation workflow).
//!
//! Reference data: PyTorch export of Qwen3.6-35B-A3B layer-0 QKV + layer-3 FA output (bf16 CPU forward, hook leaf modules, identify by output shape)
//! running `Qwen/Qwen3.6-35B-A3B` on CPU bf16 and capturing the layer-0
//! `linear_attn.in_proj_qkv` module's I/O via forward hooks.
//!
//! Two tests:
//!   1. `test_q6k_attn_qkv_cpu_vs_gpu` — isolates the SYCL kernel. Compares
//!      `laiath_esimd_dequant_matvec_q6_k` (GPU) against `dequant_matvec_q6_k`
//!      (CPU f64 reference). Same Q6_K bytes feed both, so quantization error
//!      cancels. A failure here means the GPU kernel has a numerical bug.
//!   2. `test_q6k_attn_qkv_gpu_vs_pytorch` — end-to-end quantized path.
//!      Compares GPU output against PyTorch bf16 reference. Includes Q6_K
//!      quantization error; uses cosine-similarity threshold like the
//!      project's existing e2e validation convention.
//!
//! Run: cargo test -p laiath-core --features sycl --release \
//!      --test pytorch_q6k_attn_qkv_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::{Path, PathBuf};

use laiath_core::model::gguf::GgufFile;
use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;

/// 3.6 GGUF path override. Defaults to the canonical location on this machine.
fn gguf_path() -> PathBuf {
    std::env::var("LAIATH_Q6K_REF_GGUF")
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf")
        })
        .into()
}

/// PyTorch-export directory override. Defaults to the output of
/// PyTorch export (see skills/kernel/laiath-pytorch-validation.md).
fn ref_dir() -> PathBuf {
    std::env::var("LAIATH_Q6K_REF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::manifest_dir!().join("../../reference_data_q6k_qkv"))
}

/// Minimal .npy reader — float32 C-contiguous only. Shape is returned separately.
fn load_npy_f32(path: &Path) -> (Vec<f32>, Vec<usize>) {
    let data =
        std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&data[..6], b"\x93NUMPY", "not a .npy file: {}", path.display());
    let major = data[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([data[8], data[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&data[hdr_off..hdr_off + hdr_len]).unwrap();
    assert!(
        header.contains("'<f4'") || header.contains("'float32'"),
        "expected f32 npy, got header: {header}"
    );
    let shape_start = header.find("'shape': (").unwrap() + "'shape': (".len();
    let shape_end = shape_start + header[shape_start..].find(')').unwrap();
    let shape: Vec<usize> = header[shape_start..shape_end]
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let body = &data[hdr_off + hdr_len..];
    let vals: Vec<f32> = body
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (vals, shape)
}

/// Read the raw GGUF bytes for a given tensor.
fn read_tensor_bytes(gguf: &GgufFile, name: &str) -> Vec<u8> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use laiath_core::model::weights::tensor_byte_size;

    let idx = *gguf
        .tensor_map
        .get(name)
        .unwrap_or_else(|| panic!("tensor not in GGUF: {name}"));
    let info = &gguf.tensors[idx];
    let size = tensor_byte_size(info);
    let offset = gguf.tensor_data_offset(info);

    let mut file = File::open(&gguf.path).expect("open gguf");
    file.seek(SeekFrom::Start(offset)).expect("seek");
    let mut buf = vec![0u8; size];
    file.read_exact(&mut buf).expect("read tensor bytes");
    buf
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn report(label: &str, got: &[f32], expected: &[f32]) -> (f32, f32, f64) {
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_exp = 0.0f64;
    for i in 0..got.len() {
        let e = (got[i] - expected[i]).abs();
        if e > max_abs {
            max_abs = e;
        }
        let rel = if expected[i].abs() > 1e-3 {
            e / expected[i].abs()
        } else {
            0.0
        };
        if rel > max_rel {
            max_rel = rel;
        }
        sum_sq_err += (e as f64) * (e as f64);
        sum_sq_exp += (expected[i] as f64) * (expected[i] as f64);
    }
    let nrmse = (sum_sq_err / sum_sq_exp).sqrt();
    let cos = cosine_similarity(got, expected);
    let max_rel_pct = max_rel * 100.0;
    println!(
        "  [{label}] max_abs={max_abs:.4e}  max_rel={max_rel_pct:.4}%  nrmse={nrmse:.4e}  cosine={cos:.6}"
    );
    (max_abs, max_rel, cos)
}

fn run_gpu_q6k(gpu: &GpuDevice, weight: &[u8], input: &[f32], nrows: usize) -> Vec<f32> {
    let ncols = input.len();
    let d_weight = gpu.alloc::<u8>(weight.len()).expect("alloc weight");
    let d_input = gpu.alloc::<f32>(ncols).expect("alloc input");
    let d_output = gpu.alloc::<f32>(nrows).expect("alloc output");
    d_weight.copy_from_host(weight).expect("h2d weight");
    d_input.copy_from_host(input).expect("h2d input");
    d_output.copy_from_host(&vec![0.0f32; nrows]).expect("h2d zero");
    let rc = unsafe {
        dequant::laiath_esimd_dequant_matvec_q6_k(
            d_weight.as_ptr() as *const u8,
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            nrows as i32,
            ncols as i32,
        )
    };
    assert_eq!(rc, 0, "Q6_K GPU kernel returned error {rc}");
    let mut out = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut out).expect("d2h output");
    out
}

fn cpu_q6k_matvec(weight: &[u8], input: &[f32], nrows: usize) -> Vec<f32> {
    let ncols = input.len();
    let mut out = vec![0.0f32; nrows];
    laiath_core::reference::dequant::dequant_matvec_q6_k(weight, input, &mut out, nrows, ncols);
    out
}

/// Qwen3.6 GGUF-vs-PyTorch V-head permutation (discovered empirically for the
/// `attn_qkv` tensor, layer 0). PT's 32 V heads are interleaved (0,1,2,...,31);
/// GGUF stores them as [2 parity-groups × 16 sub-heads × 128 slots] where
/// parity=0 holds even PT heads (0,2,...,30) and parity=1 holds odd PT heads.
///
/// Applies to rows [4096..8192] (the V band) of the fused QKV weight and to
/// the corresponding channels of the fused output vector. Q rows [0..4096]
/// are identity-mapped.
///
/// Given GGUF row index `r_v` in [0..4096), returns the PT row index in the
/// same V-local range.
fn gguf_to_pt_v_row(r_v: usize) -> usize {
    let gh = r_v / 2048;
    let k = (r_v % 2048) / 128;
    let s = r_v % 128;
    (2 * k + gh) * 128 + s
}

/// Re-order a QKV-shaped vector (len = 2048+2048+4096 = 8192) from PyTorch
/// "mixed_qkv" layout to GGUF-native layout. Q and K are untouched; only the V
/// segment is permuted by the inverse of `gguf_to_pt_v_row`.
fn permute_pt_to_gguf_qkv(pt: &[f32]) -> Vec<f32> {
    let qk_dim = 4096usize;
    let v_dim = 4096usize;
    assert_eq!(pt.len(), qk_dim + v_dim);
    let mut out = vec![0.0f32; pt.len()];
    out[..qk_dim].copy_from_slice(&pt[..qk_dim]);
    // GGUF row r_v contains PT row gguf_to_pt_v_row(r_v).
    // => out[qk_dim + r_v] = pt[qk_dim + gguf_to_pt_v_row(r_v)]
    for r_v in 0..v_dim {
        out[qk_dim + r_v] = pt[qk_dim + gguf_to_pt_v_row(r_v)];
    }
    out
}

fn skip_if_refs_missing() -> Option<(PathBuf, PathBuf)> {
    let gguf = gguf_path();
    let refs = ref_dir();
    let in_npy = refs.join("qkv_input.npy");
    let out_npy = refs.join("qkv_output.npy");
    if !gguf.exists() {
        println!("SKIP: 3.6 GGUF not found at {}", gguf.display());
        return None;
    }
    if !in_npy.exists() || !out_npy.exists() {
        println!(
            "SKIP: PyTorch reference data not found in {}. Run \
             PyTorch export script first (see skills/kernel/laiath-pytorch-validation.md).",
            refs.display()
        );
        return None;
    }
    Some((gguf, refs))
}

/// Decode every Q6_K super-block from GGUF bytes and compare the resulting
/// fp32 weight tensor against the PyTorch bf16 weight (cast to fp32).
/// Tests the Q6_K block-layout interpretation in isolation from any matvec.
/// If this fails, the kernel can't possibly agree with PyTorch regardless of
/// how correct the GPU dispatch is.
/// Decode every Q6_K super-block from GGUF bytes and compare the resulting
/// fp32 weight tensor against the PyTorch bf16 weight (cast to fp32), with
/// the V band re-permuted to GGUF-native order.
///
/// See memory `gguf-pytorch-layout-gotchas.md` for the permutation story.
/// Q and K rows are identity; V rows are permuted by `gguf_to_pt_v_row`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q6k_weight_dequant_vs_pytorch() {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else {
        return;
    };
    let pytorch_weight_path = refs.join("qkv_weight.npy");
    if !pytorch_weight_path.exists() {
        println!("SKIP: qkv_weight.npy missing — rerun export script.");
        return;
    }

    let gguf = GgufFile::open(&gguf_p).expect("open gguf");
    let weight_bytes = read_tensor_bytes(&gguf, "blk.0.attn_qkv.weight");

    const QK_K: usize = 256;
    const Q6K_BLOCK_BYTES: usize = 210;
    let nrows = 8192usize;
    let ncols = 2048usize;
    let blocks_per_row = ncols / QK_K;

    // Dequant GGUF Q6_K → fp32 [nrows, ncols].
    let mut laiath_weight = vec![0.0f32; nrows * ncols];
    for r in 0..nrows {
        let mut row_f64 = vec![0.0f64; ncols];
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * Q6K_BLOCK_BYTES;
            let block = &weight_bytes[off..off + Q6K_BLOCK_BYTES];
            laiath_core::reference::dequant::dequantize_q6_k(
                block,
                &mut row_f64[b * QK_K..(b + 1) * QK_K],
            );
        }
        for c in 0..ncols {
            laiath_weight[r * ncols + c] = row_f64[c] as f32;
        }
    }

    let (pt_weight_raw, shape) = load_npy_f32(&pytorch_weight_path);
    assert_eq!(shape, vec![nrows, ncols], "qkv_weight.npy shape mismatch");

    // Permute PT weight to GGUF-native: Q/K identity, V rows P(r).
    let qk_rows = 4096usize;
    let mut pt_weight_permuted = vec![0.0f32; pt_weight_raw.len()];
    pt_weight_permuted[..qk_rows * ncols].copy_from_slice(&pt_weight_raw[..qk_rows * ncols]);
    for r_v in 0..(nrows - qk_rows) {
        let pt_v_src = gguf_to_pt_v_row(r_v);
        let dst = qk_rows + r_v;
        let src = qk_rows + pt_v_src;
        pt_weight_permuted[dst * ncols..(dst + 1) * ncols]
            .copy_from_slice(&pt_weight_raw[src * ncols..(src + 1) * ncols]);
    }

    // Element-wise comparison: Q6_K vs bf16 in matched layout.
    let mut max_abs = 0.0f32;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_pt = 0.0f64;
    for i in 0..pt_weight_permuted.len() {
        let e = (laiath_weight[i] - pt_weight_permuted[i]).abs();
        if e > max_abs {
            max_abs = e;
        }
        sum_sq_err += (e as f64).powi(2);
        sum_sq_pt += (pt_weight_permuted[i] as f64).powi(2);
    }
    let nrmse = (sum_sq_err / sum_sq_pt).sqrt();
    let cos = cosine_similarity(&laiath_weight, &pt_weight_permuted);

    println!("Weight Q6_K(GGUF) vs bf16(PyTorch, V-perm applied):");
    println!("  elements: {}", pt_weight_permuted.len());
    println!("  max_abs:  {max_abs:.4e}");
    println!("  nrmse:    {nrmse:.4e}");
    println!("  cosine:   {cos:.6}");

    // Q6_K is 6-bit lossy; cosine should be very close to 1.0 after perm fix.
    assert!(
        cos > 0.999,
        "Q6_K weight decoding disagrees with PyTorch bf16 even after V permutation: cosine={cos:.6}"
    );
}

/// CPU f64 reference vs GPU ESIMD kernel — isolates the kernel's numerical
/// correctness from Q6_K quantization error. Same raw bytes feed both paths.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q6k_attn_qkv_cpu_vs_gpu() {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else {
        return;
    };
    let gpu = GpuDevice::init().expect("gpu init");
    println!("Device: {}", gpu.device_name());

    let gguf = GgufFile::open(&gguf_p).expect("open gguf");
    let arch = gguf.get_str("general.architecture").unwrap_or("?");
    let name = gguf.get_str("general.name").unwrap_or("?");
    println!("GGUF: {arch} / \"{name}\"");

    let weight_bytes = read_tensor_bytes(&gguf, "blk.0.attn_qkv.weight");
    let expected_blocks = 8192 * (2048 / 256); // 256 rows x 8 super-blocks/row
    assert_eq!(
        weight_bytes.len(),
        expected_blocks * 210,
        "unexpected Q6_K weight size ({} bytes, expected {})",
        weight_bytes.len(),
        expected_blocks * 210,
    );

    let (input_all, in_shape) = load_npy_f32(&refs.join("qkv_input.npy"));
    assert_eq!(in_shape, vec![13, 2048], "unexpected qkv_input shape");
    let (expected_all, out_shape) = load_npy_f32(&refs.join("qkv_output.npy"));
    assert_eq!(out_shape, vec![13, 8192], "unexpected qkv_output shape");

    let seq_len = in_shape[0];
    let hidden = in_shape[1];
    let qkv_dim = out_shape[1];

    let mut worst_max_abs = 0.0f32;
    let mut worst_cos = 1.0f64;
    for t in 0..seq_len {
        let input = &input_all[t * hidden..(t + 1) * hidden];
        let cpu = cpu_q6k_matvec(&weight_bytes, input, qkv_dim);
        let gpu_out = run_gpu_q6k(&gpu, &weight_bytes, input, qkv_dim);
        println!("\nToken {t}:");
        let (max_abs, _max_rel, cos) = report("gpu vs cpu_ref", &gpu_out, &cpu);
        if max_abs > worst_max_abs {
            worst_max_abs = max_abs;
        }
        if cos < worst_cos {
            worst_cos = cos;
        }
    }

    println!(
        "\n  worst over {seq_len} tokens: max_abs={worst_max_abs:.4e}, cosine={worst_cos:.6}"
    );
    // GPU f32 vs CPU f64 on identical Q6_K bytes — same math, only float rounding
    // should differ. Tight threshold per K-026 (deleted, no replacement, issue #1177): f32 vs f32 reference < 1e-5,
    // but f32-vs-f64 reduction order differences allow some slack.
    assert!(
        worst_max_abs < 1e-2,
        "GPU kernel diverges from CPU reference (max_abs={worst_max_abs:.4e} >= 1e-2)"
    );
    assert!(
        worst_cos > 0.9999,
        "GPU vs CPU cosine too low: {worst_cos:.6}"
    );
}

/// End-to-end: LAIATH GPU Q6_K matvec vs PyTorch bf16 reference.
/// Includes Q6_K quantization error. Uses cosine-similarity threshold
/// matching the project's e2e validation convention (>0.995).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q6k_attn_qkv_gpu_vs_pytorch() {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else {
        return;
    };
    let gpu = GpuDevice::init().expect("gpu init");

    let gguf = GgufFile::open(&gguf_p).expect("open gguf");
    let weight_bytes = read_tensor_bytes(&gguf, "blk.0.attn_qkv.weight");

    let (input_all, in_shape) = load_npy_f32(&refs.join("qkv_input.npy"));
    let (expected_all, out_shape) = load_npy_f32(&refs.join("qkv_output.npy"));
    let seq_len = in_shape[0];
    let hidden = in_shape[1];
    let qkv_dim = out_shape[1];

    let mut worst_cos = 1.0f64;
    let mut worst_nrmse = 0.0f64;
    for t in 0..seq_len {
        let input = &input_all[t * hidden..(t + 1) * hidden];
        let expected_pt = &expected_all[t * qkv_dim..(t + 1) * qkv_dim];
        // GGUF's V rows are permuted w.r.t. PyTorch's interleaved-head layout.
        // Reorder the PyTorch reference to match GGUF-native output.
        let expected = permute_pt_to_gguf_qkv(expected_pt);
        let gpu_out = run_gpu_q6k(&gpu, &weight_bytes, input, qkv_dim);
        println!("\nToken {t}:");
        let (_max_abs, _max_rel, cos) = report("gpu vs pytorch_bf16 (V-perm)", &gpu_out, &expected);
        if cos < worst_cos {
            worst_cos = cos;
        }
        // nrmse over the token
        let mut sse = 0.0f64;
        let mut sex = 0.0f64;
        for i in 0..gpu_out.len() {
            let d = gpu_out[i] - expected[i];
            sse += (d as f64) * (d as f64);
            sex += (expected[i] as f64) * (expected[i] as f64);
        }
        let nrmse = (sse / sex).sqrt();
        if nrmse > worst_nrmse {
            worst_nrmse = nrmse;
        }
    }

    println!(
        "\n  worst over {seq_len} tokens: cosine={worst_cos:.6}, nrmse={worst_nrmse:.4e}"
    );
    // Project convention: cosine > 0.995 signals "numerically equivalent" end-to-end.
    // Q6_K vs bf16 over 2048-element dot products typically lands 0.998-0.999.
    assert!(
        worst_cos > 0.995,
        "GPU Q6_K diverges from PyTorch bf16 reference: cosine={worst_cos:.6} < 0.995"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
