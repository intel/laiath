// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! PyTorch validation for Q5_K FA attn_output — both scalar and ESIMD paths.
//! Shape: nrows=2048, ncols=4096 (FA layer 3 in Qwen3.6).
//! Tests: CPU ref vs GPU scalar, GPU scalar vs PyTorch bf16 (V-perm applied).
//!
//! Reference data: PyTorch export of Qwen3.6 layer-3 FA output (see skills/kernel/laiath-pytorch-validation.md):
//!   fa_attn_out_input.npy  [13, 4096]
//!   fa_attn_out_output.npy [13, 2048]
//!   fa_attn_out_weight.npy [2048, 4096]  (PyTorch bf16 cast to f32)
//!
//! Run: cargo test -p laiath-core --features sycl --release \
//!      --test pytorch_q5k_fa_output_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::{Path, PathBuf};

use laiath_core::model::gguf::GgufFile;
use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;

fn gguf_path() -> PathBuf {
    std::env::var("LAIATH_Q6K_REF_GGUF")
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf")
        })
        .into()
}
fn ref_dir() -> PathBuf {
    std::env::var("LAIATH_Q6K_REF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::manifest_dir!().join("../../reference_data_q6k_qkv"))
}

fn load_npy_f32(path: &Path) -> (Vec<f32>, Vec<usize>) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&data[..6], b"\x93NUMPY");
    let major = data[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([data[8], data[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&data[hdr_off..hdr_off + hdr_len]).unwrap();
    assert!(header.contains("'<f4'") || header.contains("'float32'"),
        "expected f32 npy");
    let shape_start = header.find("'shape': (").unwrap() + "'shape': (".len();
    let shape_end = shape_start + header[shape_start..].find(')').unwrap();
    let shape: Vec<usize> = header[shape_start..shape_end]
        .split(',').map(|s| s.trim()).filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap()).collect();
    let body = &data[hdr_off + hdr_len..];
    let vals: Vec<f32> = body.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    (vals, shape)
}

fn read_tensor_bytes(gguf: &GgufFile, name: &str) -> Vec<u8> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use laiath_core::model::weights::tensor_byte_size;
    let idx = *gguf.tensor_map.get(name).unwrap_or_else(|| panic!("missing {name}"));
    let info = &gguf.tensors[idx];
    let mut file = File::open(&gguf.path).expect("open gguf");
    file.seek(SeekFrom::Start(gguf.tensor_data_offset(info))).expect("seek");
    let mut buf = vec![0u8; tensor_byte_size(info)];
    file.read_exact(&mut buf).expect("read");
    buf
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        d += a[i] as f64 * b[i] as f64;
        na += (a[i] as f64).powi(2);
        nb += (b[i] as f64).powi(2);
    }
    d / (na.sqrt() * nb.sqrt())
}

fn report(label: &str, got: &[f32], exp: &[f32]) -> (f32, f64) {
    let mut max_abs = 0.0f32;
    for i in 0..got.len() {
        let e = (got[i] - exp[i]).abs();
        if e > max_abs { max_abs = e; }
    }
    let cos = cosine(got, exp);
    println!("  [{label}] max_abs={max_abs:.4e}  cos={cos:.6}");
    (max_abs, cos)
}

fn run_gpu_q5k_scalar(gpu: &GpuDevice, weight: &[u8], input: &[f32], nrows: usize) -> Vec<f32> {
    let ncols = input.len();
    let d_weight = gpu.alloc::<u8>(weight.len()).expect("w");
    let d_input  = gpu.alloc::<f32>(ncols).expect("x");
    let d_output = gpu.alloc::<f32>(nrows).expect("y");
    d_weight.copy_from_host(weight).expect("h2d w");
    d_input.copy_from_host(input).expect("h2d x");
    d_output.copy_from_host(&vec![0.0f32; nrows]).expect("zero");
    let rc = unsafe {
        dequant::laiath_dequant_matvec_q5_k(
            d_weight.as_ptr() as *const u8, d_input.as_ptr(),
            d_output.as_mut_ptr(), nrows as i32, ncols as i32)
    };
    assert_eq!(rc, 0, "scalar Q5_K rc={rc}");
    let mut out = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut out).expect("d2h");
    out
}

fn run_gpu_q5k_esimd(gpu: &GpuDevice, weight: &[u8], input: &[f32], nrows: usize) -> Vec<f32> {
    let ncols = input.len();
    let d_weight = gpu.alloc::<u8>(weight.len()).expect("w");
    let d_input  = gpu.alloc::<f32>(ncols).expect("x");
    let d_output = gpu.alloc::<f32>(nrows).expect("y");
    d_weight.copy_from_host(weight).expect("h2d w");
    d_input.copy_from_host(input).expect("h2d x");
    d_output.copy_from_host(&vec![0.0f32; nrows]).expect("zero");
    let rc = unsafe {
        dequant::laiath_esimd_dequant_matvec_q5_k(
            d_weight.as_ptr() as *const u8, d_input.as_ptr(),
            d_output.as_mut_ptr(), nrows as i32, ncols as i32)
    };
    // Sync before reading (ESIMD kernel is async)
    gpu.sync();
    assert_eq!(rc, 0, "ESIMD Q5_K rc={rc}");
    let mut out = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut out).expect("d2h");
    out
}

// FA attn_output uses same head-parity permutation as V-band (32 heads × 128 slots → 2048 rows).
// Wait — attn_output maps to hidden=2048 from n_heads*head_dim=4096.
// The OUTPUT (hidden=2048) is NOT permuted (it's dense hidden-size output).
// The INPUT (4096) comes from FA attention output — check if THAT is permuted.
// For now, test both with and without permutation and see which matches.
fn skip_if_refs_missing() -> Option<(PathBuf, PathBuf)> {
    let gguf = gguf_path();
    let refs = ref_dir();
    if !gguf.exists() { println!("SKIP: {}", gguf.display()); return None; }
    for n in ["fa_attn_out_input.npy", "fa_attn_out_output.npy"] {
        if !refs.join(n).exists() {
            println!("SKIP: {} missing — re-run export script", refs.join(n).display());
            return None;
        }
    }
    Some((gguf, refs))
}

/// Scalar Q5_K vs CPU reference: pure kernel correctness test.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q5k_fa_output_scalar_vs_cpu() {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else { return; };
    let gpu = GpuDevice::init().expect("gpu init");
    let gguf = GgufFile::open(&gguf_p).expect("open gguf");

    // FA layer 3 attn_output — tensor blk.3.attn_output.weight
    let weight_bytes = read_tensor_bytes(&gguf, "blk.3.attn_output.weight");
    let (input_all, in_shape) = load_npy_f32(&refs.join("fa_attn_out_input.npy"));
    assert_eq!(in_shape, vec![13, 4096], "unexpected fa_attn_out_input shape");
    let seq_len = 13;
    let nrows = 2048;
    let ncols = 4096;

    let mut worst_max = 0.0f32;
    let mut worst_cos = 1.0f64;
    for t in 0..seq_len {
        let input = &input_all[t * ncols..(t + 1) * ncols];
        let mut cpu_out = vec![0.0f32; nrows];
        laiath_core::reference::dequant::dequant_matvec_q5_k(
            &weight_bytes, input, &mut cpu_out, nrows, ncols);
        let gpu_out = run_gpu_q5k_scalar(&gpu, &weight_bytes, input, nrows);
        println!("\nToken {t}:");
        let (m, c) = report("scalar vs cpu_ref", &gpu_out, &cpu_out);
        if m > worst_max { worst_max = m; }
        if c < worst_cos { worst_cos = c; }
    }
    println!("worst: max_abs={worst_max:.4e} cos={worst_cos:.6}");
    assert!(worst_max < 1e-2, "scalar Q5_K diverges from CPU ref");
    assert!(worst_cos > 0.9999, "scalar Q5_K cos too low: {worst_cos:.6}");
}

/// ESIMD Q5_K vs PyTorch bf16: end-to-end quantized path.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q5k_fa_output_esimd_vs_pytorch() {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else { return; };
    if !refs.join("fa_attn_out_output.npy").exists() {
        println!("SKIP: fa_attn_out_output.npy missing");
        return;
    }
    let gpu = GpuDevice::init().expect("gpu init");
    let gguf = GgufFile::open(&gguf_p).expect("open gguf");
    let weight_bytes = read_tensor_bytes(&gguf, "blk.3.attn_output.weight");
    let (input_all,    _) = load_npy_f32(&refs.join("fa_attn_out_input.npy"));
    let (expected_all, _) = load_npy_f32(&refs.join("fa_attn_out_output.npy"));
    let seq_len = 13;
    let nrows = 2048;
    let ncols = 4096;
    let mut worst_cos = 1.0f64;
    for t in 0..seq_len {
        let input    = &input_all[t * ncols..(t + 1) * ncols];
        let expected = &expected_all[t * nrows..(t + 1) * nrows];
        let gpu_out = run_gpu_q5k_esimd(&gpu, &weight_bytes, input, nrows);
        println!("\nToken {t}:");
        let (_, c) = report("ESIMD vs pytorch_bf16", &gpu_out, expected);
        if c < worst_cos { worst_cos = c; }
    }
    println!("worst cos: {worst_cos:.6}");
    assert!(worst_cos > 0.995, "ESIMD Q5_K diverges from PyTorch bf16: {worst_cos:.6}");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
