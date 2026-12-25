// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! PyTorch ground-truth validation for the Q4_K attn_gate path introduced
//! in Phase 2 (Qwen3.6 uses Q4_K for `blk.*.attn_gate.weight`, where 3.5
//! used Q8_0). K-026 (deleted, no replacement, issue #1177) mandatory kernel-validation workflow.
//!
//! Reference data: PyTorch export of Qwen3.6 layer-0 attn gate (see skills/kernel/laiath-pytorch-validation.md)
//! (which despite its name now captures gate too). PyTorch module is
//! `layers.0.linear_attn.in_proj_z` — output dim 4096 (= 32 V-like heads × 128).
//!
//! Because the output is reshaped as `z.reshape(B, S, -1, head_v_dim)` in HF,
//! it follows the same GGUF vs PyTorch head-parity permutation that we
//! discovered for the V band of attn_qkv (see memory
//! `gguf-pytorch-layout-gotchas.md`). We apply `gguf_to_pt_v_row` to the
//! full 4096-row gate tensor before comparison.
//!
//! Run: cargo test -p laiath-core --features sycl --release \
//!      --test pytorch_q4k_attn_gate_test -- --nocapture --test-threads=1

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
        "expected f32 npy, got: {header}");
    let shape_start = header.find("'shape': (").unwrap() + "'shape': (".len();
    let shape_end = shape_start + header[shape_start..].find(')').unwrap();
    let shape: Vec<usize> = header[shape_start..shape_end]
        .split(',')
        .map(|s| s.trim()).filter(|s| !s.is_empty())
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
    let idx = *gguf.tensor_map.get(name)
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

/// Qwen3.6 GDN V-head permutation: see memory `gguf-pytorch-layout-gotchas.md`.
fn gguf_to_pt_v_row(r_v: usize) -> usize {
    let gh = r_v / 2048;
    let k = (r_v % 2048) / 128;
    let s = r_v % 128;
    (2 * k + gh) * 128 + s
}

/// Re-order a length-4096 gate vector from PyTorch (head-interleaved) to
/// GGUF-native (head-parity grouped).
fn permute_pt_gate_to_gguf(pt: &[f32]) -> Vec<f32> {
    let n = 4096usize;
    assert_eq!(pt.len(), n);
    let mut out = vec![0.0f32; n];
    for r in 0..n {
        out[r] = pt[gguf_to_pt_v_row(r)];
    }
    out
}

fn run_gpu_q4k(gpu: &GpuDevice, weight: &[u8], input: &[f32], nrows: usize) -> Vec<f32> {
    let ncols = input.len();
    let d_weight = gpu.alloc::<u8>(weight.len()).expect("alloc weight");
    let d_input = gpu.alloc::<f32>(ncols).expect("alloc input");
    let d_output = gpu.alloc::<f32>(nrows).expect("alloc output");
    d_weight.copy_from_host(weight).expect("h2d weight");
    d_input.copy_from_host(input).expect("h2d input");
    d_output.copy_from_host(&vec![0.0f32; nrows]).expect("h2d zero");
    let rc = unsafe {
        dequant::laiath_dequant_matvec_q4_k(
            d_weight.as_ptr() as *const u8,
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            nrows as i32,
            ncols as i32,
        )
    };
    assert_eq!(rc, 0, "Q4_K GPU kernel returned {rc}");
    let mut out = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut out).expect("d2h");
    out
}

fn cpu_q4k_matvec(weight: &[u8], input: &[f32], nrows: usize) -> Vec<f32> {
    let ncols = input.len();
    let mut out = vec![0.0f32; nrows];
    laiath_core::reference::dequant::dequant_matvec_q4_k(weight, input, &mut out, nrows, ncols);
    out
}

fn skip_if_refs_missing() -> Option<(PathBuf, PathBuf)> {
    let gguf = gguf_path();
    let refs = ref_dir();
    if !gguf.exists() {
        println!("SKIP: GGUF not at {}", gguf.display());
        return None;
    }
    for req in ["gate_input.npy", "gate_output.npy", "gate_weight.npy"] {
        if !refs.join(req).exists() {
            println!("SKIP: {} not in {}. Re-run export script.", req, refs.display());
            return None;
        }
    }
    Some((gguf, refs))
}

/// Q4_K GPU vs CPU reference — isolates GPU kernel correctness.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q4k_attn_gate_cpu_vs_gpu() {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else { return; };
    let gpu = GpuDevice::init().expect("gpu init");
    let gguf = GgufFile::open(&gguf_p).expect("open gguf");
    let weight_bytes = read_tensor_bytes(&gguf, "blk.0.attn_gate.weight");

    // Q4_K block: 144 bytes / 256 elements. Expected: 4096 rows × 8 super-blocks/row.
    let expected_blocks = 4096 * (2048 / 256);
    assert_eq!(weight_bytes.len(), expected_blocks * 144,
        "Q4_K weight size mismatch: got {}, expected {}",
        weight_bytes.len(), expected_blocks * 144);

    let (input_all, in_shape) = load_npy_f32(&refs.join("gate_input.npy"));
    assert_eq!(in_shape, vec![13, 2048]);
    let seq_len = in_shape[0];
    let hidden = in_shape[1];
    let gate_dim = 4096;

    let mut worst_max = 0.0f32;
    let mut worst_cos = 1.0f64;
    for t in 0..seq_len {
        let input = &input_all[t * hidden..(t + 1) * hidden];
        let cpu = cpu_q4k_matvec(&weight_bytes, input, gate_dim);
        let gpu_out = run_gpu_q4k(&gpu, &weight_bytes, input, gate_dim);
        let mut max_abs = 0.0f32;
        for i in 0..gate_dim {
            let e = (gpu_out[i] - cpu[i]).abs();
            if e > max_abs { max_abs = e; }
        }
        let cos = cosine_similarity(&gpu_out, &cpu);
        println!("  token {t:2}: max_abs={max_abs:.4e}  cos={cos:.6}");
        if max_abs > worst_max { worst_max = max_abs; }
        if cos < worst_cos { worst_cos = cos; }
    }
    println!("worst: max_abs={worst_max:.4e}  cos={worst_cos:.6}");
    assert!(worst_max < 1e-2,
        "GPU Q4_K diverges from CPU ref: max_abs={worst_max:.4e}");
    assert!(worst_cos > 0.9999,
        "GPU vs CPU Q4_K cosine too low: {worst_cos:.6}");
}

/// GPU Q4_K vs PyTorch bf16 with V-perm fix — end-to-end quantized path.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q4k_attn_gate_gpu_vs_pytorch() {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else { return; };
    let gpu = GpuDevice::init().expect("gpu init");
    let gguf = GgufFile::open(&gguf_p).expect("open gguf");
    let weight_bytes = read_tensor_bytes(&gguf, "blk.0.attn_gate.weight");

    let (input_all, in_shape)  = load_npy_f32(&refs.join("gate_input.npy"));
    let (expected_all, out_shape) = load_npy_f32(&refs.join("gate_output.npy"));
    assert_eq!(in_shape,  vec![13, 2048]);
    assert_eq!(out_shape, vec![13, 4096]);
    let seq_len = 13;

    let mut worst_cos = 1.0f64;
    let mut worst_nrmse = 0.0f64;
    for t in 0..seq_len {
        let input = &input_all[t * 2048..(t + 1) * 2048];
        let expected_pt = &expected_all[t * 4096..(t + 1) * 4096];
        let expected = permute_pt_gate_to_gguf(expected_pt);
        let gpu_out = run_gpu_q4k(&gpu, &weight_bytes, input, 4096);
        let cos = cosine_similarity(&gpu_out, &expected);
        let mut sse = 0.0f64;
        let mut sex = 0.0f64;
        for i in 0..4096 {
            let d = gpu_out[i] - expected[i];
            sse += (d as f64).powi(2);
            sex += (expected[i] as f64).powi(2);
        }
        let nrmse = (sse / sex).sqrt();
        println!("  token {t:2}: cos={cos:.6}  nrmse={nrmse:.4e}");
        if cos < worst_cos { worst_cos = cos; }
        if nrmse > worst_nrmse { worst_nrmse = nrmse; }
    }
    println!("worst over {seq_len} tokens: cos={worst_cos:.6}  nrmse={worst_nrmse:.4e}");
    assert!(worst_cos > 0.995,
        "GPU Q4_K vs PyTorch bf16 cosine {worst_cos:.6} < 0.995 — suspect permutation or kernel bug");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
