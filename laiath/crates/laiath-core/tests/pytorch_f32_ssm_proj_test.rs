// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! PyTorch ground-truth validation for the F32 `ssm_alpha`/`ssm_beta` path
//! introduced in Phase 3. Qwen3.6 stores these as F32 (unquantized) where
//! Qwen3.5 used Q8_0. LAIATH routes them to `laiath_matvec_f32` — the same
//! kernel used for the MoE router (already e2e-validated in production).
//!
//! PyTorch reference modules:
//!   `layers.0.linear_attn.in_proj_a` → ssm_alpha (output 32, num_v_heads)
//!   `layers.0.linear_attn.in_proj_b` → ssm_beta  (output 32, num_v_heads)
//!
//! Both tensors have shape [nrows=32, ncols=2048]. Output is 32 = num_v_heads
//! per-head scalars. This is the SAME head-parity permutation as V-band
//! but specialized to the scale-1 (no slot) case:
//!
//!    P(r) = 2*(r%16) + (r/16)   for r ∈ [0, 32)
//!
//! GGUF stores first 16 rows as even PT heads (0,2,...,30), last 16 as
//! odd PT heads (1,3,...,31). See memory `gguf-pytorch-layout-gotchas.md`.
//!
//! Run: cargo test -p laiath-core --features sycl --release \
//!      --test pytorch_f32_ssm_proj_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::{Path, PathBuf};

use laiath_core::model::gguf::GgufFile;
use laiath_kernels::elementwise::laiath_matvec_f32;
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
        "expected f32 npy: {header}");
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
    let idx = *gguf.tensor_map.get(name).unwrap_or_else(|| panic!("tensor not in gguf: {name}"));
    let info = &gguf.tensors[idx];
    let mut file = File::open(&gguf.path).expect("open gguf");
    file.seek(SeekFrom::Start(gguf.tensor_data_offset(info))).expect("seek");
    let mut buf = vec![0u8; tensor_byte_size(info)];
    file.read_exact(&mut buf).expect("read");
    buf
}

fn tensor_dtype(gguf: &GgufFile, name: &str) -> u32 {
    let idx = *gguf.tensor_map.get(name).unwrap_or_else(|| panic!("missing {name}"));
    gguf.tensors[idx].dtype
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    d / (na.sqrt() * nb.sqrt())
}

fn run_gpu_f32(gpu: &GpuDevice, weight_f32: &[f32], input: &[f32], nrows: usize) -> Vec<f32> {
    let ncols = input.len();
    let d_weight = gpu.alloc::<f32>(weight_f32.len()).expect("alloc w");
    let d_input  = gpu.alloc::<f32>(ncols).expect("alloc x");
    let d_output = gpu.alloc::<f32>(nrows).expect("alloc y");
    d_weight.copy_from_host(weight_f32).expect("h2d w");
    d_input.copy_from_host(input).expect("h2d x");
    d_output.copy_from_host(&vec![0.0f32; nrows]).expect("h2d zero");
    let rc = unsafe {
        laiath_matvec_f32(
            d_weight.as_ptr(),
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0, "laiath_matvec_f32 returned {rc}");
    let mut out = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut out).expect("d2h");
    out
}

fn skip_if_refs_missing() -> Option<(PathBuf, PathBuf)> {
    let gguf = gguf_path();
    let refs = ref_dir();
    if !gguf.exists() { println!("SKIP: {} not found", gguf.display()); return None; }
    for n in ["ssm_alpha_input.npy", "ssm_alpha_output.npy",
              "ssm_beta_input.npy",  "ssm_beta_output.npy"] {
        if !refs.join(n).exists() {
            println!("SKIP: {} missing — re-run export script", refs.join(n).display());
            return None;
        }
    }
    Some((gguf, refs))
}

/// Head-parity permutation for the 32-head-scalar case (ssm_alpha/beta).
/// Analog of the V-band permutation from attn_qkv/attn_gate.
fn gguf_to_pt_head_scalar(r: usize) -> usize {
    2 * (r % 16) + (r / 16)
}

fn permute_pt_head32_to_gguf(pt: &[f32]) -> Vec<f32> {
    assert_eq!(pt.len(), 32);
    let mut out = vec![0.0f32; 32];
    for r in 0..32 {
        out[r] = pt[gguf_to_pt_head_scalar(r)];
    }
    out
}

fn run_one(tensor_name: &str, in_npy: &str, out_npy: &str) {
    let Some((gguf_p, refs)) = skip_if_refs_missing() else { return; };
    let gpu = GpuDevice::init().expect("gpu init");
    let gguf = GgufFile::open(&gguf_p).expect("open gguf");

    let dtype = tensor_dtype(&gguf, tensor_name);
    assert_eq!(dtype, 0, "{tensor_name} expected F32 (dtype=0), got {dtype}");

    let weight_bytes = read_tensor_bytes(&gguf, tensor_name);
    // Interpret the raw bytes as f32 (GGUF aligns tensors to 32-byte boundaries,
    // so this is safe).
    assert_eq!(weight_bytes.len(), 32 * 2048 * 4,
        "unexpected F32 weight size for {tensor_name}");
    let weight_f32: Vec<f32> = weight_bytes.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(weight_f32.len(), 32 * 2048);

    let (input_all,  in_shape)  = load_npy_f32(&refs.join(in_npy));
    let (expected_all, out_shape) = load_npy_f32(&refs.join(out_npy));
    assert_eq!(in_shape,  vec![13, 2048]);
    assert_eq!(out_shape, vec![13, 32]);

    let mut worst_cos = 1.0f64;
    let mut worst_max = 0.0f32;
    for t in 0..13 {
        let input = &input_all[t * 2048..(t + 1) * 2048];
        let expected_pt = &expected_all[t * 32..(t + 1) * 32];
        let expected = permute_pt_head32_to_gguf(expected_pt);
        let gpu_out = run_gpu_f32(&gpu, &weight_f32, input, 32);
        let mut max_abs = 0.0f32;
        for i in 0..32 {
            let e = (gpu_out[i] - expected[i]).abs();
            if e > max_abs { max_abs = e; }
        }
        let cos = cosine(&gpu_out, &expected);
        println!("  {tensor_name} token {t:2}: max_abs={max_abs:.4e}  cos={cos:.6}");
        if cos < worst_cos { worst_cos = cos; }
        if max_abs > worst_max { worst_max = max_abs; }
    }
    println!("{tensor_name} worst: max_abs={worst_max:.4e}  cos={worst_cos:.6}");
    // F32 vs bf16: small quant error from bf16→f32 rounding only. Expect cos very close to 1.
    assert!(worst_cos > 0.999,
        "{tensor_name} GPU F32 matvec diverges from PyTorch bf16: cos={worst_cos:.6}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_f32_ssm_alpha_gpu_vs_pytorch() {
    run_one("blk.0.ssm_alpha.weight", "ssm_alpha_input.npy", "ssm_alpha_output.npy");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_f32_ssm_beta_gpu_vs_pytorch() {
    run_one("blk.0.ssm_beta.weight", "ssm_beta_input.npy", "ssm_beta_output.npy");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
