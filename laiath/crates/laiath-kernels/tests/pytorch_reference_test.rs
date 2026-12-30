// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Validate SYCL kernels against PyTorch reference tensors.
//!
//! Uses .npy files exported from Qwen3.5-35B-A3B (hook DecoderLayer outputs, see skills/kernel/laiath-pytorch-validation.md).
//! This is the ground-truth validation: PyTorch → .npy → SYCL kernel → compare.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release --test pytorch_reference_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;
use std::path::Path;

/// Workspace-root-relative reference-data directory, mirroring the
/// mrope/vit oracle convention (`env!("CARGO_MANIFEST_DIR")`-derived,
/// portable across machines) instead of the machine-specific absolute
/// path these fixtures were originally authored against. Each directory
/// is git-ignored (`laiath/reference_data*/`) and must be regenerated
/// locally; tests that can't find theirs skip rather than panic (see the
/// `ref_dir.exists()` guards below).
fn ref_data_dir(name: &str) -> std::path::PathBuf {
    // CARGO_MANIFEST_DIR = laiath/crates/laiath-kernels -> climb twice to laiath/.
    laiath_test_meta::manifest_dir!().join("../..").join(name)
}

/// Minimal .npy reader (NumPy format v1.0).
/// Supports float32 C-contiguous arrays only.
fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));

    // .npy header: magic (6) + version (2) + header_len (2) + header_str
    assert_eq!(&data[..6], b"\x93NUMPY", "Not a .npy file: {}", path.display());
    let major = data[6];
    let minor = data[7];

    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else if major == 2 {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    } else {
        panic!("Unsupported .npy version {major}.{minor}");
    };

    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len]).unwrap();

    // Verify dtype is float32
    assert!(
        header.contains("'<f4'") || header.contains("'float32'"),
        "Expected float32 dtype, got header: {header}"
    );
    assert!(
        header.contains("'fortran_order': False") || header.contains("'fortran_order': False"),
        "Expected C-contiguous, got: {header}"
    );

    let data_start = header_offset + header_len;
    let float_data = &data[data_start..];
    assert_eq!(float_data.len() % 4, 0);

    float_data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Load .npy as i32 array.
fn load_npy_i32(path: &Path) -> Vec<i32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    assert_eq!(&data[..6], b"\x93NUMPY");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let data_start = header_offset + header_len;
    let float_data = &data[data_start..];
    float_data.chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Parse .npy shape from header string.
fn parse_npy_shape(path: &Path) -> Vec<usize> {
    let data = std::fs::read(path).unwrap();
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len]).unwrap();

    // Parse 'shape': (1, 16, 5, 256)
    let shape_start = header.find("'shape': (").unwrap() + "'shape': (".len();
    let shape_end = header[shape_start..].find(')').unwrap() + shape_start;
    let shape_str = &header[shape_start..shape_end];
    shape_str.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().unwrap())
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_rmsnorm_vs_pytorch_layer0() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    // Load PyTorch reference data
    let input = load_npy_f32(&ref_dir.join("layer_0_attn_norm_input.npy"));
    let raw_weight = load_npy_f32(&ref_dir.join("layer_0_attn_norm_weight.npy"));
    let expected = load_npy_f32(&ref_dir.join("layer_0_attn_norm_output.npy"));

    // GGUF Qwen3_5MoeRMSNorm bakes +1 into the weight. The PyTorch reference
    // exported the raw weight, so we add +1 to match what the SYCL kernel expects.
    let weight: Vec<f32> = raw_weight.iter().map(|&w| w + 1.0).collect();

    println!("Input:    {} elements (shape [1, 5, 2048])", input.len());
    println!("Weight:   {} elements (raw +1 for GGUF)", weight.len());
    println!("Expected: {} elements", expected.len());

    let ncols = 2048;
    let nrows = input.len() / ncols; // 5 (batch=1, seq=5 → 5 rows)

    assert_eq!(weight.len(), ncols);
    assert_eq!(input.len(), nrows * ncols);
    assert_eq!(expected.len(), nrows * ncols);

    let eps = 1e-6_f32; // from config: rms_norm_eps

    // GPU: upload, run kernel, download
    let d_input = gpu.alloc::<f32>(input.len()).expect("alloc");
    let d_weight = gpu.alloc::<f32>(weight.len()).expect("alloc");
    let d_output = gpu.alloc::<f32>(expected.len()).expect("alloc");

    d_input.copy_from_host(&input).expect("h2d");
    d_weight.copy_from_host(&weight).expect("h2d");
    d_output.copy_from_host(&vec![0.0f32; expected.len()]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rms_norm(
            d_input.as_ptr(), d_weight.as_ptr(), d_output.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0, "RMSNorm kernel failed");

    let mut result = vec![0.0f32; expected.len()];
    d_output.copy_to_host(&mut result).expect("d2h");

    // Compare vs PyTorch
    let mut max_err: f32 = 0.0;
    let mut max_err_idx = 0;
    let mut sum_sq_err: f64 = 0.0;
    for i in 0..result.len() {
        let err = (result[i] - expected[i]).abs();
        sum_sq_err += (err as f64) * (err as f64);
        if err > max_err {
            max_err = err;
            max_err_idx = i;
        }
    }
    let rmse = (sum_sq_err / result.len() as f64).sqrt();

    println!("\n=== RMSNorm Layer 0: SYCL vs PyTorch ===");
    println!("  Max abs error:  {:.4e} (at index {})", max_err, max_err_idx);
    println!("  RMSE:           {:.4e}", rmse);
    println!("  Worst: SYCL={:.6}, PyTorch={:.6}", result[max_err_idx], expected[max_err_idx]);
    println!("  Sample[0]:  SYCL={:.6}, PyTorch={:.6}", result[0], expected[0]);
    println!("  Sample[100]: SYCL={:.6}, PyTorch={:.6}", result[100], expected[100]);

    // Threshold: bfloat16 → float32 conversion introduces ~1e-2 error
    // PyTorch ran in bfloat16, reference exported as float32
    assert!(max_err < 0.5, "Max error {max_err} exceeds threshold 0.5");
    println!("\n*** PASS *** RMSNorm matches PyTorch reference");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_rmsnorm_vs_pytorch_layer1() {
    let gpu = GpuDevice::init().expect("GPU init");

    let ref_dir = ref_data_dir("reference_data");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }
    let input = load_npy_f32(&ref_dir.join("layer_1_attn_norm_input.npy"));
    let raw_weight = load_npy_f32(&ref_dir.join("layer_1_attn_norm_weight.npy"));
    let expected = load_npy_f32(&ref_dir.join("layer_1_attn_norm_output.npy"));

    // GGUF bakes +1 into RMSNorm weight
    let weight: Vec<f32> = raw_weight.iter().map(|&w| w + 1.0).collect();

    let ncols = 2048;
    let nrows = input.len() / ncols;
    let eps = 1e-6_f32;

    let d_input = gpu.alloc::<f32>(input.len()).expect("alloc");
    let d_weight = gpu.alloc::<f32>(weight.len()).expect("alloc");
    let d_output = gpu.alloc::<f32>(expected.len()).expect("alloc");

    d_input.copy_from_host(&input).expect("h2d");
    d_weight.copy_from_host(&weight).expect("h2d");
    d_output.copy_from_host(&vec![0.0f32; expected.len()]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rms_norm(
            d_input.as_ptr(), d_weight.as_ptr(), d_output.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; expected.len()];
    d_output.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..result.len() {
        let err = (result[i] - expected[i]).abs();
        if err > max_err { max_err = err; }
    }

    println!("RMSNorm Layer 1 vs PyTorch: max_err={:.4e}", max_err);
    assert!(max_err < 0.5, "Layer 1 max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_rmsnorm_vs_pytorch_ffn_norm_layer0() {
    let gpu = GpuDevice::init().expect("GPU init");

    let ref_dir = ref_data_dir("reference_data");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }
    let input = load_npy_f32(&ref_dir.join("layer_0_ffn_norm_input.npy"));
    let raw_weight = load_npy_f32(&ref_dir.join("layer_0_ffn_norm_weight.npy"));
    let expected = load_npy_f32(&ref_dir.join("layer_0_ffn_norm_output.npy"));

    // GGUF bakes +1 into RMSNorm weight
    let weight: Vec<f32> = raw_weight.iter().map(|&w| w + 1.0).collect();

    let ncols = 2048;
    let nrows = input.len() / ncols;
    let eps = 1e-6_f32;

    let d_input = gpu.alloc::<f32>(input.len()).expect("alloc");
    let d_weight = gpu.alloc::<f32>(weight.len()).expect("alloc");
    let d_output = gpu.alloc::<f32>(expected.len()).expect("alloc");

    d_input.copy_from_host(&input).expect("h2d");
    d_weight.copy_from_host(&weight).expect("h2d");
    d_output.copy_from_host(&vec![0.0f32; expected.len()]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rms_norm(
            d_input.as_ptr(), d_weight.as_ptr(), d_output.as_mut_ptr(),
            nrows as i32, ncols as i32, eps,
        )
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; expected.len()];
    d_output.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..result.len() {
        let err = (result[i] - expected[i]).abs();
        if err > max_err { max_err = err; }
    }

    println!("RMSNorm FFN Layer 0 vs PyTorch: max_err={:.4e}", max_err);
    assert!(max_err < 0.5, "FFN norm layer 0 max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_rope_vs_pytorch_q() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_rope");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    // Load PyTorch reference
    let q_before = load_npy_f32(&ref_dir.join("rope_q_before.npy"));
    let q_after_ref = load_npy_f32(&ref_dir.join("rope_q_after.npy"));
    let positions = load_npy_i32(&ref_dir.join("rope_positions.npy"));
    let shape = parse_npy_shape(&ref_dir.join("rope_q_before.npy"));

    // shape: [batch=1, n_heads=16, seq_len=5, head_dim=256]
    println!("Q shape: {:?}", shape);
    let (n_heads, seq_len, head_dim) = (shape[1], shape[2], shape[3]);
    let n_rot = (head_dim as f64 * 0.25) as usize; // partial_rotary_factor=0.25 → 64
    let theta_base = 10_000_000.0_f64;

    println!("n_heads={n_heads}, seq_len={seq_len}, head_dim={head_dim}, n_rot={n_rot}");
    println!("positions: {:?}", &positions[..seq_len]);

    // Transpose PyTorch [1, heads, seq, dim] → our layout [seq * heads, dim]
    // PyTorch index: q[0][h][t][d] = q_before[h * seq_len * head_dim + t * head_dim + d]
    // Our index:     q[t][h][d]    = input[(t * n_heads + h) * head_dim + d]
    let n = seq_len * n_heads * head_dim;
    let mut input = vec![0.0f32; n];
    let mut expected = vec![0.0f32; n];

    for t in 0..seq_len {
        for h in 0..n_heads {
            for d in 0..head_dim {
                let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                let our_idx = (t * n_heads + h) * head_dim + d;
                input[our_idx] = q_before[pt_idx];
                expected[our_idx] = q_after_ref[pt_idx];
            }
        }
    }

    // Run GPU kernel
    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    let d_pos = gpu.alloc::<i32>(seq_len).expect("alloc");

    d_x.copy_from_host(&input).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");
    d_pos.copy_from_host(&positions[..seq_len]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rope_neox(
            d_x.as_ptr(), d_dst.as_mut_ptr(), d_pos.as_ptr() as *const i32,
            seq_len as i32, n_heads as i32, head_dim as i32, n_rot as i32,
            theta_base as f32,
        )
    };
    assert_eq!(rc, 0, "rope_neox kernel failed");

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    // Compare vs PyTorch
    let mut max_err: f32 = 0.0;
    let mut max_err_idx = 0;
    let mut sum_sq_err: f64 = 0.0;
    for i in 0..n {
        let err = (result[i] - expected[i]).abs();
        sum_sq_err += (err as f64) * (err as f64);
        if err > max_err {
            max_err = err;
            max_err_idx = i;
        }
    }
    let rmse = (sum_sq_err / n as f64).sqrt();

    // Decode max_err location
    let d = max_err_idx % head_dim;
    let h = (max_err_idx / head_dim) % n_heads;
    let t = max_err_idx / (n_heads * head_dim);

    println!("\n=== RoPE Q: SYCL vs PyTorch ===");
    println!("  Max abs error:  {:.4e} (token={t}, head={h}, dim={d})", max_err);
    println!("  RMSE:           {:.4e}", rmse);
    println!("  Worst: SYCL={:.6}, PyTorch={:.6}", result[max_err_idx], expected[max_err_idx]);

    // Pass-through should be exact
    let mut pass_max_err: f32 = 0.0;
    for t in 0..seq_len {
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for d in n_rot..head_dim {
                let err = (result[base + d] - expected[base + d]).abs();
                if err > pass_max_err { pass_max_err = err; }
            }
        }
    }
    println!("  Pass-through max err: {:.2e}", pass_max_err);

    // Threshold: bfloat16 model → float32 export introduces ~1e-2 quantization
    // Our kernel uses f32 sin/cos vs PyTorch's bfloat16, so expect ~1e-2 diff
    assert!(max_err < 0.1, "RoPE Q max error {max_err} exceeds threshold");
    println!("\n*** PASS *** RoPE Q matches PyTorch reference");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_rope_vs_pytorch_k() {
    let gpu = GpuDevice::init().expect("GPU init");

    let ref_dir = ref_data_dir("reference_data_rope");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }
    let k_before = load_npy_f32(&ref_dir.join("rope_k_before.npy"));
    let k_after_ref = load_npy_f32(&ref_dir.join("rope_k_after.npy"));
    let positions = load_npy_i32(&ref_dir.join("rope_positions.npy"));
    let shape = parse_npy_shape(&ref_dir.join("rope_k_before.npy"));

    // shape: [batch=1, n_kv_heads=2, seq_len=5, head_dim=256]
    println!("K shape: {:?}", shape);
    let (n_kv_heads, seq_len, head_dim) = (shape[1], shape[2], shape[3]);
    let n_rot = 64;
    let theta_base = 10_000_000.0_f64;

    let n = seq_len * n_kv_heads * head_dim;
    let mut input = vec![0.0f32; n];
    let mut expected = vec![0.0f32; n];

    for t in 0..seq_len {
        for h in 0..n_kv_heads {
            for d in 0..head_dim {
                let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                let our_idx = (t * n_kv_heads + h) * head_dim + d;
                input[our_idx] = k_before[pt_idx];
                expected[our_idx] = k_after_ref[pt_idx];
            }
        }
    }

    let d_x = gpu.alloc::<f32>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    let d_pos = gpu.alloc::<i32>(seq_len).expect("alloc");
    d_x.copy_from_host(&input).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");
    d_pos.copy_from_host(&positions[..seq_len]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rope_neox(
            d_x.as_ptr(), d_dst.as_mut_ptr(), d_pos.as_ptr() as *const i32,
            seq_len as i32, n_kv_heads as i32, head_dim as i32, n_rot as i32,
            theta_base as f32,
        )
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..n {
        let err = (result[i] - expected[i]).abs();
        if err > max_err { max_err = err; }
    }

    println!("RoPE K vs PyTorch: max_err={:.4e}", max_err);
    assert!(max_err < 0.1, "RoPE K max error {max_err}");
    println!("*** PASS ***");
}

// ---------------------------------------------------------------------------
// M-RoPE (Qwen3.5/3.6-VL) vs transformers 5.5.4 oracle — Q and K.
//
// Fixtures generated via scripts/export_mrope_rotation_reference.py, using a
// synthetic text-prefix + image_grid_thw=(1,8,12) run (24 merged tokens) +
// text-suffix sequence (seq_len=31) so the T/H/W axes genuinely diverge (a
// pure text-only sequence would hide axis-selection bugs). Random Q/K, fixed
// seed (not time-based); cos/sin and `apply_rotary_pos_emb` are the real
// transformers 5.5.4 functions, not a reimplementation — see the script's
// doc comment for the exact recipe.
//
// Mirrors `test_rope_vs_pytorch_q` / `test_rope_vs_pytorch_k` above but calls
// `elementwise::laiath_rope_neox_mrope` with the `[3,seq]` positions buffer
// and `mrope_section` `[3]` buffer, at the same 0.1 max-abs tolerance (bf16
// model quantization dominates, per the existing convention at line 394).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_mrope_vs_pytorch_q_and_k() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_rope");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let section_i32 = load_npy_i32(&ref_dir.join("mrope_section.npy"));
    assert_eq!(section_i32.len(), 3, "mrope_section must have 3 entries");
    println!("mrope_section: {:?}", section_i32);

    let positions = load_npy_i32(&ref_dir.join("mrope_positions.npy"));
    let pos_shape = parse_npy_shape(&ref_dir.join("mrope_positions.npy"));
    assert_eq!(pos_shape, vec![3, pos_shape[1]], "positions must be (3, seq)");
    let seq_len = pos_shape[1];

    let head_dim = 256usize;
    let n_rot = (head_dim as f64 * 0.25) as usize; // partial_rotary_factor=0.25 -> 64
    let theta_base = 10_000_000.0_f32;

    // --- Q: [1, 16, seq, 256] -> our layout [seq * n_heads, head_dim]. ---
    let q_before = load_npy_f32(&ref_dir.join("mrope_q_before.npy"));
    let q_after_ref = load_npy_f32(&ref_dir.join("mrope_q_after.npy"));
    let q_shape = parse_npy_shape(&ref_dir.join("mrope_q_before.npy"));
    println!("Q shape: {:?}", q_shape);
    let n_q_heads = q_shape[1];
    assert_eq!(q_shape[2], seq_len);
    assert_eq!(q_shape[3], head_dim);

    let n_q = seq_len * n_q_heads * head_dim;
    let mut q_input = vec![0.0f32; n_q];
    let mut q_expected = vec![0.0f32; n_q];
    for t in 0..seq_len {
        for h in 0..n_q_heads {
            for d in 0..head_dim {
                let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                let our_idx = (t * n_q_heads + h) * head_dim + d;
                q_input[our_idx] = q_before[pt_idx];
                q_expected[our_idx] = q_after_ref[pt_idx];
            }
        }
    }

    let d_q = gpu.alloc::<f32>(n_q).expect("alloc");
    let d_q_dst = gpu.alloc::<f32>(n_q).expect("alloc");
    let d_pos = gpu.alloc::<i32>(3 * seq_len).expect("alloc");
    let d_section = gpu.alloc::<i32>(3).expect("alloc");
    d_q.copy_from_host(&q_input).expect("h2d");
    d_q_dst.copy_from_host(&vec![0.0f32; n_q]).expect("h2d");
    d_pos.copy_from_host(&positions).expect("h2d");
    d_section.copy_from_host(&section_i32).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rope_neox_mrope(
            d_q.as_ptr(), d_q_dst.as_mut_ptr(), d_pos.as_ptr(), d_section.as_ptr(),
            seq_len as i32, n_q_heads as i32, head_dim as i32, n_rot as i32, theta_base,
        )
    };
    assert_eq!(rc, 0, "laiath_rope_neox_mrope (Q) kernel failed");

    let mut q_result = vec![0.0f32; n_q];
    d_q_dst.copy_to_host(&mut q_result).expect("d2h");

    let mut q_max_err: f32 = 0.0;
    let mut q_sum_sq: f64 = 0.0;
    for i in 0..n_q {
        let err = (q_result[i] - q_expected[i]).abs();
        q_sum_sq += (err as f64) * (err as f64);
        if err > q_max_err { q_max_err = err; }
    }
    let q_rmse = (q_sum_sq / n_q as f64).sqrt();
    println!("\n=== M-RoPE Q: SYCL vs PyTorch ===");
    println!("  Max abs error:  {:.4e}", q_max_err);
    println!("  RMSE:           {:.4e}", q_rmse);

    // --- K: [1, 2, seq, 256] -> our layout [seq * n_kv_heads, head_dim]. ---
    let k_before = load_npy_f32(&ref_dir.join("mrope_k_before.npy"));
    let k_after_ref = load_npy_f32(&ref_dir.join("mrope_k_after.npy"));
    let k_shape = parse_npy_shape(&ref_dir.join("mrope_k_before.npy"));
    println!("K shape: {:?}", k_shape);
    let n_kv_heads = k_shape[1];
    assert_eq!(k_shape[2], seq_len);
    assert_eq!(k_shape[3], head_dim);

    let n_k = seq_len * n_kv_heads * head_dim;
    let mut k_input = vec![0.0f32; n_k];
    let mut k_expected = vec![0.0f32; n_k];
    for t in 0..seq_len {
        for h in 0..n_kv_heads {
            for d in 0..head_dim {
                let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                let our_idx = (t * n_kv_heads + h) * head_dim + d;
                k_input[our_idx] = k_before[pt_idx];
                k_expected[our_idx] = k_after_ref[pt_idx];
            }
        }
    }

    let d_k = gpu.alloc::<f32>(n_k).expect("alloc");
    let d_k_dst = gpu.alloc::<f32>(n_k).expect("alloc");
    d_k.copy_from_host(&k_input).expect("h2d");
    d_k_dst.copy_from_host(&vec![0.0f32; n_k]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_rope_neox_mrope(
            d_k.as_ptr(), d_k_dst.as_mut_ptr(), d_pos.as_ptr(), d_section.as_ptr(),
            seq_len as i32, n_kv_heads as i32, head_dim as i32, n_rot as i32, theta_base,
        )
    };
    assert_eq!(rc, 0, "laiath_rope_neox_mrope (K) kernel failed");

    let mut k_result = vec![0.0f32; n_k];
    d_k_dst.copy_to_host(&mut k_result).expect("d2h");

    let mut k_max_err: f32 = 0.0;
    let mut k_sum_sq: f64 = 0.0;
    for i in 0..n_k {
        let err = (k_result[i] - k_expected[i]).abs();
        k_sum_sq += (err as f64) * (err as f64);
        if err > k_max_err { k_max_err = err; }
    }
    let k_rmse = (k_sum_sq / n_k as f64).sqrt();
    println!("\n=== M-RoPE K: SYCL vs PyTorch ===");
    println!("  Max abs error:  {:.4e}", k_max_err);
    println!("  RMSE:           {:.4e}", k_rmse);

    assert!(q_max_err < 0.1, "M-RoPE Q max error {q_max_err} exceeds threshold");
    assert!(k_max_err < 0.1, "M-RoPE K max error {k_max_err} exceeds threshold");
    println!("\n*** PASS *** M-RoPE Q/K matches PyTorch reference");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_gdn_vs_pytorch() {
    use laiath_kernels::gated_delta_net;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_gdn_v2");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    // Load PyTorch reference: chunk_gated_delta_rule exact inputs/outputs
    // arg0=Q [1,5,32,128], arg1=K, arg2=V, kw_g [1,5,32], kw_beta [1,5,32]
    // out0=output [1,5,32,128], out1=state [1,32,128,128]
    let q_pt = load_npy_f32(&ref_dir.join("call1_chunk_gated_delta_rule_arg0.npy"));
    let k_pt = load_npy_f32(&ref_dir.join("call1_chunk_gated_delta_rule_arg1.npy"));
    let v_pt = load_npy_f32(&ref_dir.join("call1_chunk_gated_delta_rule_arg2.npy"));
    let g_pt = load_npy_f32(&ref_dir.join("call1_chunk_gated_delta_rule_kw_g.npy"));
    let beta_pt = load_npy_f32(&ref_dir.join("call1_chunk_gated_delta_rule_kw_beta.npy"));
    let expected_out = load_npy_f32(&ref_dir.join("call1_chunk_gated_delta_rule_out0.npy"));
    let expected_state = load_npy_f32(&ref_dir.join("call1_chunk_gated_delta_rule_out1.npy"));

    let q_shape = parse_npy_shape(&ref_dir.join("call1_chunk_gated_delta_rule_arg0.npy"));
    println!("Q shape: {:?}", q_shape); // [1, 5, 32, 128]

    let seq_len = q_shape[1];
    let n_heads = q_shape[2];
    let s_k = q_shape[3];
    let s_v = s_k; // S_k == S_v == 128

    let v_shape = parse_npy_shape(&ref_dir.join("call1_chunk_gated_delta_rule_arg2.npy"));
    assert_eq!(v_shape[2], n_heads);
    assert_eq!(v_shape[3], s_v);

    println!("seq={seq_len}, n_heads={n_heads}, s_k={s_k}, s_v={s_v}");

    let scale = 1.0 / (s_k as f32).sqrt();

    // Transpose PyTorch [1, seq, heads, dim] → our [seq * heads, dim]
    // PyTorch: q[0][t][h][d] = q_pt[t * heads * dim + h * dim + d]
    // Our:     q[t][h][d]    = input[(t * heads + h) * dim + d]
    // Same layout (batch=1, contiguous) — just skip batch dim
    let n_qkv = seq_len * n_heads * s_k;
    let n_dst = seq_len * n_heads * s_v;
    let n_state = n_heads * s_k * s_v;
    let n_gb = seq_len * n_heads;

    // Skip batch dim (offset by 0 since batch=1, data is contiguous)
    let q_data = &q_pt[..n_qkv];
    let k_data = &k_pt[..n_qkv];
    let v_data = &v_pt[..n_dst];
    let g_data = &g_pt[..n_gb];
    let beta_data = &beta_pt[..n_gb];
    let out_ref = &expected_out[..n_dst];
    let state_ref = &expected_state[..n_state];

    // GPU
    let d_q = gpu.alloc::<f32>(n_qkv).expect("alloc");
    let d_k = gpu.alloc::<f32>(n_qkv).expect("alloc");
    let d_v = gpu.alloc::<f32>(n_dst).expect("alloc");
    let d_g = gpu.alloc::<f32>(n_gb).expect("alloc");
    let d_beta = gpu.alloc::<f32>(n_gb).expect("alloc");
    let d_state = gpu.alloc::<f32>(n_state).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n_dst).expect("alloc");

    d_q.copy_from_host(q_data).expect("h2d");
    d_k.copy_from_host(k_data).expect("h2d");
    d_v.copy_from_host(v_data).expect("h2d");
    d_g.copy_from_host(g_data).expect("h2d");
    d_beta.copy_from_host(beta_data).expect("h2d");
    d_state.copy_from_host(&vec![0.0f32; n_state]).expect("h2d"); // zero initial state
    d_dst.copy_from_host(&vec![0.0f32; n_dst]).expect("h2d");

    let rc = unsafe {
        gated_delta_net::laiath_gated_delta_net(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(),
            d_g.as_ptr(), d_beta.as_ptr(),
            d_state.as_mut_ptr(), d_dst.as_mut_ptr(),
            seq_len as i32, n_heads as i32, n_heads as i32,
            s_k as i32, s_v as i32, scale,
        )
    };
    assert_eq!(rc, 0, "gdn kernel failed");

    let mut result = vec![0.0f32; n_dst];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let mut state_gpu = vec![0.0f32; n_state];
    d_state.copy_to_host(&mut state_gpu).expect("d2h");

    // Compare output
    let mut max_err: f32 = 0.0;
    let mut max_err_idx = 0;
    let mut sum_sq: f64 = 0.0;
    for i in 0..n_dst {
        let err = (result[i] - out_ref[i]).abs();
        sum_sq += (err as f64) * (err as f64);
        if err > max_err {
            max_err = err;
            max_err_idx = i;
        }
    }
    let rmse = (sum_sq / n_dst as f64).sqrt();

    // Compare state
    let mut state_max_err: f32 = 0.0;
    for i in 0..n_state {
        let err = (state_gpu[i] - state_ref[i]).abs();
        if err > state_max_err { state_max_err = err; }
    }

    println!("\n=== GDN: SYCL vs PyTorch ===");
    println!("  Output max_err: {:.4e}, RMSE: {:.4e}", max_err, rmse);
    println!("  State  max_err: {:.4e}", state_max_err);
    println!("  Worst: SYCL={:.6}, PyTorch={:.6} at [{}]", result[max_err_idx], out_ref[max_err_idx], max_err_idx);
    println!("  Sample[0]: SYCL={:.6e}, PyTorch={:.6e}", result[0], out_ref[0]);

    // Threshold: bf16 model + chunked vs recurrent numerical diff
    assert!(max_err < 0.01, "GDN output max error {max_err} exceeds 0.01");
    assert!(state_max_err < 0.1, "GDN state max error {state_max_err} exceeds 0.1");
    println!("\n*** PASS *** GDN matches PyTorch reference");
}

// ============================================================
// Element-wise kernel validation (numpy f64 reference)
// ============================================================

/// Helper: run GPU kernel, compare output vs reference .npy, return max_err.
fn validate_elementwise_1in(
    gpu: &laiath_kernels::gpu::GpuDevice,
    input: &[f32],
    expected: &[f32],
    kernel_fn: unsafe fn(*const f32, *mut f32, i32) -> i32,
    name: &str,
) -> f32 {
    let n = input.len();
    assert_eq!(expected.len(), n);

    let d_in = gpu.alloc::<f32>(n).expect("alloc");
    let d_out = gpu.alloc::<f32>(n).expect("alloc");
    d_in.copy_from_host(input).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { kernel_fn(d_in.as_ptr(), d_out.as_mut_ptr(), n as i32) };
    assert_eq!(rc, 0, "{name} kernel failed");

    let mut result = vec![0.0f32; n];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("{name} vs reference: max_err={:.2e}", max_err);
    max_err
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_silu_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_elementwise");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let input = load_npy_f32(&ref_dir.join("silu_input.npy"));
    let expected = load_npy_f32(&ref_dir.join("silu_expected.npy"));

    let err = validate_elementwise_1in(&gpu, &input, &expected, elementwise::laiath_silu, "SiLU");
    assert!(err < 1e-5, "SiLU max error {err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_add_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_elementwise");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let a = load_npy_f32(&ref_dir.join("add_a.npy"));
    let b = load_npy_f32(&ref_dir.join("add_b.npy"));
    let expected = load_npy_f32(&ref_dir.join("add_expected.npy"));
    let n = a.len();

    let d_a = gpu.alloc::<f32>(n).expect("alloc");
    let d_b = gpu.alloc::<f32>(n).expect("alloc");
    let d_out = gpu.alloc::<f32>(n).expect("alloc");
    d_a.copy_from_host(&a).expect("h2d");
    d_b.copy_from_host(&b).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { elementwise::laiath_add(d_a.as_ptr(), d_b.as_ptr(), d_out.as_mut_ptr(), n as i32) };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Add vs reference: max_err={:.2e}", max_err);
    assert!(max_err < 1e-6, "Add max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_mul_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_elementwise");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let a = load_npy_f32(&ref_dir.join("mul_a.npy"));
    let b = load_npy_f32(&ref_dir.join("mul_b.npy"));
    let expected = load_npy_f32(&ref_dir.join("mul_expected.npy"));
    let n = a.len();

    let d_a = gpu.alloc::<f32>(n).expect("alloc");
    let d_b = gpu.alloc::<f32>(n).expect("alloc");
    let d_out = gpu.alloc::<f32>(n).expect("alloc");
    d_a.copy_from_host(&a).expect("h2d");
    d_b.copy_from_host(&b).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { elementwise::laiath_mul(d_a.as_ptr(), d_b.as_ptr(), d_out.as_mut_ptr(), n as i32) };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Mul vs reference: max_err={:.2e}", max_err);
    assert!(max_err < 1e-6, "Mul max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_swiglu_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_elementwise");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let gate = load_npy_f32(&ref_dir.join("swiglu_gate.npy"));
    let up = load_npy_f32(&ref_dir.join("swiglu_up.npy"));
    let expected = load_npy_f32(&ref_dir.join("swiglu_expected.npy"));
    let n = gate.len();

    let d_gate = gpu.alloc::<f32>(n).expect("alloc");
    let d_up = gpu.alloc::<f32>(n).expect("alloc");
    let d_out = gpu.alloc::<f32>(n).expect("alloc");
    d_gate.copy_from_host(&gate).expect("h2d");
    d_up.copy_from_host(&up).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { elementwise::laiath_swiglu(d_gate.as_ptr(), d_up.as_ptr(), d_out.as_mut_ptr(), n as i32) };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("SwiGLU vs reference: max_err={:.2e}", max_err);
    assert!(max_err < 1e-5, "SwiGLU max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_softmax_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_elementwise");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let input = load_npy_f32(&ref_dir.join("softmax_input.npy"));
    let expected = load_npy_f32(&ref_dir.join("softmax_expected.npy"));
    let shape = load_npy_i32(&ref_dir.join("softmax_shape.npy"));
    let nrows = shape[0] as usize;
    let ncols = shape[1] as usize;

    let n = nrows * ncols;
    let d_in = gpu.alloc::<f32>(n).expect("alloc");
    let d_out = gpu.alloc::<f32>(n).expect("alloc");
    d_in.copy_from_host(&input).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let rc = unsafe { elementwise::laiath_softmax(d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32) };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; n];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Softmax {nrows}x{ncols} vs reference: max_err={:.2e}", max_err);
    assert!(max_err < 1e-5, "Softmax max error {max_err}");
    println!("*** PASS ***");
}

// ============================================================
// Dequant kernel validation (GGUF spec f64 reference)
// ============================================================

/// Load .npy as u8 array.
fn load_npy_u8(path: &Path) -> Vec<u8> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("Read {}: {}", path.display(), e));
    assert_eq!(&data[..6], b"\x93NUMPY");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let data_start = header_offset + header_len;
    data[data_start..].to_vec()
}

/// Load .npy as u16 array (e.g. bf16 bit patterns stored as `<u2`).
fn load_npy_u16(path: &Path) -> Vec<u16> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("Read {}: {}", path.display(), e));
    assert_eq!(&data[..6], b"\x93NUMPY");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len]).unwrap();
    assert!(header.contains("'<u2'"), "Expected uint16 dtype, got header: {header}");
    let data_start = header_offset + header_len;
    let u16_data = &data[data_start..];
    assert_eq!(u16_data.len() % 2, 0);
    u16_data
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_dequant_matvec_q8_0_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_dequant");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let weight = load_npy_u8(&ref_dir.join("q8_0_weight.npy"));
    let input = load_npy_f32(&ref_dir.join("q8_0_input.npy"));
    let expected = load_npy_f32(&ref_dir.join("q8_0_expected.npy"));
    let shape = load_npy_i32(&ref_dir.join("q8_0_shape.npy"));
    let nrows = shape[0] as usize;
    let ncols = shape[1] as usize;

    let d_w = gpu.alloc::<u8>(weight.len()).expect("alloc");
    let d_x = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_y = gpu.alloc::<f32>(nrows).expect("alloc");
    d_w.copy_from_host(&weight).expect("h2d");
    d_x.copy_from_host(&input).expect("h2d");
    d_y.copy_from_host(&vec![0.0f32; nrows]).expect("h2d");

    let rc = unsafe {
        laiath_kernels::dequant::laiath_dequant_matvec_q8_0(
            d_w.as_ptr(),
            d_x.as_ptr(), d_y.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; nrows];
    d_y.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Q8_0 dequant-matvec {nrows}x{ncols}: max_err={:.2e}", max_err);
    println!("  GPU: {:?}", &result);
    println!("  Ref: {:?}", &expected[..nrows]);
    assert!(max_err < 1e-1, "Q8_0 max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_dequant_matvec_q4_0_vs_pytorch() {
    // Use CPU reference as golden (f64 precision, verified against GGUF spec)
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_dequant");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let weight = load_npy_u8(&ref_dir.join("q4_0_weight.npy"));
    let input = load_npy_f32(&ref_dir.join("q4_0_input.npy"));
    let shape = load_npy_i32(&ref_dir.join("q4_0_shape.npy"));
    let nrows = shape[0] as usize;
    let ncols = shape[1] as usize;

    // CPU reference as golden
    let mut expected = vec![0.0f32; nrows];
    laiath_core::reference::dequant::dequant_matvec_q4_0(&weight, &input, &mut expected, nrows, ncols);

    let d_w = gpu.alloc::<u8>(weight.len()).expect("alloc");
    let d_x = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_y = gpu.alloc::<f32>(nrows).expect("alloc");
    d_w.copy_from_host(&weight).expect("h2d");
    d_x.copy_from_host(&input).expect("h2d");
    d_y.copy_from_host(&vec![0.0f32; nrows]).expect("h2d");

    let rc = unsafe {
        laiath_kernels::dequant::laiath_dequant_matvec_q4_0(
            d_w.as_ptr(),
            d_x.as_ptr(), d_y.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; nrows];
    d_y.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Q4_0 dequant-matvec {nrows}x{ncols}: max_err={:.2e}", max_err);
    assert!(max_err < 1e-4, "Q4_0 max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_dequant_matvec_q4_k_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_dequant");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let weight = load_npy_u8(&ref_dir.join("q4_k_weight.npy"));
    let input = load_npy_f32(&ref_dir.join("q4_k_input.npy"));
    let expected = load_npy_f32(&ref_dir.join("q4_k_expected.npy"));
    let shape = load_npy_i32(&ref_dir.join("q4_k_shape.npy"));
    let nrows = shape[0] as usize;
    let ncols = shape[1] as usize;

    let d_w = gpu.alloc::<u8>(weight.len()).expect("alloc");
    let d_x = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_y = gpu.alloc::<f32>(nrows).expect("alloc");
    d_w.copy_from_host(&weight).expect("h2d");
    d_x.copy_from_host(&input).expect("h2d");
    d_y.copy_from_host(&vec![0.0f32; nrows]).expect("h2d");

    let rc = unsafe {
        laiath_kernels::dequant::laiath_dequant_matvec_q4_k(
            d_w.as_ptr(),
            d_x.as_ptr(), d_y.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0);

    let mut result = vec![0.0f32; nrows];
    d_y.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("Q4_K dequant-matvec {nrows}x{ncols}: max_err={:.2e}", max_err);
    assert!(max_err < 1e-1, "Q4_K max error {max_err}");
    println!("*** PASS ***");
}

// ============================================================
// GQA Attention validation (vs PyTorch FA layer 3)
// ============================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_gqa_attention_vs_pytorch() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_fa");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    // Load Q after RoPE [1,16,5,256], K after RoPE [1,2,5,256]
    let q_rope = load_npy_f32(&ref_dir.join("fa_rope_call1_q_after.npy"));
    let k_rope = load_npy_f32(&ref_dir.join("fa_rope_call1_k_after.npy"));
    let v_proj = load_npy_f32(&ref_dir.join("fa_v_proj_out.npy"));       // [1,5,512]
    let q_proj = load_npy_f32(&ref_dir.join("fa_q_proj_out.npy"));       // [1,5,8192]
    let o_proj_in = load_npy_f32(&ref_dir.join("fa_o_proj_in.npy"));     // [1,5,4096]

    let q_shape = parse_npy_shape(&ref_dir.join("fa_rope_call1_q_after.npy"));
    let k_shape = parse_npy_shape(&ref_dir.join("fa_rope_call1_k_after.npy"));
    println!("Q shape: {:?}, K shape: {:?}", q_shape, k_shape);

    let n_q_heads = q_shape[1];  // 16
    let seq_len = q_shape[2];    // 5
    let head_dim = q_shape[3];   // 256
    let n_kv_heads = k_shape[1]; // 2
    let scale = 1.0 / (head_dim as f32).sqrt();

    println!("n_q_heads={n_q_heads}, n_kv_heads={n_kv_heads}, seq={seq_len}, dim={head_dim}");

    // Transpose Q [1,16,5,256] → our layout [5*16, 256]
    // PyTorch: q[0][h][t][d], Our: q[(t*n_q_heads+h)*dim+d]
    let q_n = seq_len * n_q_heads * head_dim;
    let k_n = seq_len * n_kv_heads * head_dim;

    let mut q_data = vec![0.0f32; q_n];
    let mut k_data = vec![0.0f32; k_n];
    for t in 0..seq_len {
        for h in 0..n_q_heads {
            for d in 0..head_dim {
                let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                let our_idx = (t * n_q_heads + h) * head_dim + d;
                q_data[our_idx] = q_rope[pt_idx];
            }
        }
        for h in 0..n_kv_heads {
            for d in 0..head_dim {
                let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                let our_idx = (t * n_kv_heads + h) * head_dim + d;
                k_data[our_idx] = k_rope[pt_idx];
            }
        }
    }

    // V: [1,5,512] → reshape [5,2,256] → transpose → our layout [5*2, 256]
    let mut v_data = vec![0.0f32; k_n];
    for t in 0..seq_len {
        for h in 0..n_kv_heads {
            for d in 0..head_dim {
                let src_idx = t * n_kv_heads * head_dim + h * head_dim + d;
                let dst_idx = (t * n_kv_heads + h) * head_dim + d;
                v_data[dst_idx] = v_proj[src_idx];
            }
        }
    }

    // GPU: run GQA attention
    let d_q = gpu.alloc::<f32>(q_n).expect("alloc");
    let d_k = gpu.alloc::<f32>(k_n).expect("alloc");
    let d_v = gpu.alloc::<f32>(k_n).expect("alloc");
    let d_out = gpu.alloc::<f32>(q_n).expect("alloc");

    d_q.copy_from_host(&q_data).expect("h2d");
    d_k.copy_from_host(&k_data).expect("h2d");
    d_v.copy_from_host(&v_data).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; q_n]).expect("h2d");

    let rc = unsafe {
        attention::laiath_gqa_attention(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_out.as_mut_ptr(),
            seq_len as i32, seq_len as i32,
            n_q_heads as i32, n_kv_heads as i32, head_dim as i32, scale,
            0, // q_start_pos = 0 for prefill-style test
        )
    };
    assert_eq!(rc, 0, "gqa_attention kernel failed");

    let mut sdpa_result = vec![0.0f32; q_n];
    d_out.copy_to_host(&mut sdpa_result).expect("d2h");

    // Reshape kernel output: [seq, n_q_heads, dim] → [seq, n_q_heads*dim]
    // Then apply gate from q_proj (interleaved: [5, 16, 2, 256])
    // gate = q_proj.reshape(5, 16, 2, 256)[:,:,1,:].reshape(5, 4096)
    let mut gated = vec![0.0f32; seq_len * n_q_heads * head_dim];
    for t in 0..seq_len {
        for h in 0..n_q_heads {
            for d in 0..head_dim {
                let sdpa_idx = (t * n_q_heads + h) * head_dim + d;
                // Gate index in q_proj: q_proj[t, h*512 + 256 + d] (interleaved: q,gate per head)
                let gate_idx = t * 8192 + h * 512 + 256 + d;
                let g = q_proj[gate_idx];
                let sigmoid_g = 1.0 / (1.0 + (-g).exp());
                gated[sdpa_idx] = sdpa_result[sdpa_idx] * sigmoid_g;
            }
        }
    }

    // Compare gated output with o_proj_in [1,5,4096]
    // o_proj_in layout: [5, 4096] where 4096 = [16 heads * 256 dims] flattened
    let ref_data = &o_proj_in[..seq_len * n_q_heads * head_dim];

    let mut max_err: f32 = 0.0;
    let mut max_err_idx = 0;
    let mut sum_sq: f64 = 0.0;
    for i in 0..gated.len() {
        let err = (gated[i] - ref_data[i]).abs();
        sum_sq += (err as f64) * (err as f64);
        if err > max_err {
            max_err = err;
            max_err_idx = i;
        }
    }
    let rmse = (sum_sq / gated.len() as f64).sqrt();

    println!("\n=== GQA Attention: SYCL + gate vs PyTorch o_proj_in ===");
    println!("  Max abs error: {:.4e}", max_err);
    println!("  RMSE:          {:.4e}", rmse);
    println!("  Worst: ours={:.6}, ref={:.6} at [{}]", gated[max_err_idx], ref_data[max_err_idx], max_err_idx);

    assert!(max_err < 0.01, "GQA attention max error {max_err} exceeds 0.01");
    println!("\n*** PASS *** GQA Attention matches PyTorch reference");
}

// ==========================================================================
// E2E-validated kernels (no standalone test needed)
// ==========================================================================
//
// The following kernels were validated through the full end-to-end layer-by-layer
// PyTorch comparison (all 40 layers, cosine similarity > 0.995 vs PyTorch bf16),
// confirmed by 30/30 E2E inference tests (10 single-turn + 10 multi-turn +
// 10 thinking mode) and decode_divergence_test.
//
// Inference kernels (numeric output validated via E2E cos>0.995):
//   laiath_dequant_matvec_q5_k         — MoE expert down_proj (Q5_K), all 40 layers
//   laiath_dequant_matvec_q5_k_batched — batched Q5_K down (8 experts), all 40 layers
//   laiath_dequant_matvec_q6_k         — LM head (Q6_K), top-1="Paris" exact match
//   laiath_dequant_matvec_q4_k_batched — batched Q4_K gate+up (8 experts), all 40 layers
//   laiath_moe_fused                   — fused MoE dispatch (all 8 experts + shared), all 40 layers
//   laiath_matvec_f32                  — MoE router [256, 2048] F32, all 40 layers
//   laiath_top_k_softmax               — GPU top-8 expert selection + softmax, all 40 layers
//   laiath_scaled_add                  — batched weighted accumulate (expert outputs), all 40 layers
//   laiath_scaled_add_ptr              — GPU-resident scalar weight × add, MoE shared expert
//   laiath_zero                        — zero-fill accumulator buffer, all 40 layers
//   laiath_dot_sigmoid                 — shared expert gate sigmoid(dot(w, x)), all 40 layers
//   laiath_conv1d_decode_silu          — GDN conv1d+SiLU decode path, all 30 GDN layers
//   laiath_qkv_split_expand            — GDN Q/K/V split + head expand 16→32, all 30 GDN layers
//   laiath_gdn_gate                    — GDN ssm_a * softplus(alpha + dt_bias), all 30 GDN layers
//   laiath_interleaved_split           — FA Q+gate interleaved split, all 10 FA layers
//   laiath_kv_write_pos                — KV cache write at position, all 10 FA layers
//   laiath_sigmoid                     — FA attention gate sigmoid, all 10 FA layers
//   laiath_conv1d_depthwise            — GDN conv1d(k=4) prefill, all 30 GDN layers
//
// GPU infrastructure / profiling utilities (no numeric output to validate):
//   laiath_gpu_sync                    — synchronization barrier
//   laiath_gpu_sync_all                — drain all pending GPU work
//   laiath_gpu_prefetch                — async page migration hint (no output)
//
// Reference: PyTorch layer hidden state export (hook per-layer output on Qwen3.6)
// E2E result: cos>0.995 all 40 layers, top-1 = "Paris" (5/5 top-5 overlap).
// 30 E2E tests: 30/30 pass (2026-04-13).

// ==========================================================================
// Forward pass reference data validation
// ==========================================================================

/// Validate the Q5_K dequant kernel against the PyTorch reference weight.
///
/// Fixture (`reference_data_q5k_dequant/q5_k_*`, generated by
/// `laiath/scripts/export_q5k_dequant_reference.py`) is a **matched pair**
/// carved from one recorded slice — layer 0 / expert 0 / rows 0..4 of
/// `blk.0.ffn_down_exps.weight`:
///   * `q5_k_weight.npy` — the raw GGUF Q5_K super-block bytes (kernel input),
///   * `q5_k_bf16.npy`   — the bf16 checkpoint weights for the *same* elements,
///                         cast to f32 (the PyTorch reference).
/// `q5_k_meta.json` records the provenance (source paths, tensor names,
/// layer/expert/row range) so the correspondence is checkable, not assumed.
///
/// Three gates, cheapest-to-strictest reading order:
///   A. Kernel matvec vs the f64 CPU reference on the same bytes, with a dense
///      input vector — exercises the accumulation path (mirrors the Q4_K
///      sibling above). Tight: same quantized input on both sides.
///   B. Per-element dequant: `ncols` one-hot inputs recover column j of the
///      kernel's dequantized W (`y[r] = W[r][j]`, exact in f32), compared
///      element-wise against the f64 CPU reference. Tight — this is the gate
///      that would catch a dequant bug the dense matvec could average away.
///   C. The recovered W vs the PyTorch bf16 weight. Loose by nature: Q5_K is
///      lossy, so this is a quantization-error study, not a bit-exact check —
///      it is what makes this test "vs_pytorch" rather than a self-comparison.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q5k_dequant_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_q5k_dequant");
    let weight_path = ref_dir.join("q5_k_weight.npy");
    if !weight_path.exists() {
        eprintln!("[skip] {weight_path:?} not found — regenerate with \
                   laiath/scripts/export_q5k_dequant_reference.py");
        return;
    }

    let weight = load_npy_u8(&weight_path);
    let pytorch_weights = load_npy_f32(&ref_dir.join("q5_k_bf16.npy"));
    let shape = load_npy_i32(&ref_dir.join("q5_k_shape.npy"));
    let nrows = shape[0] as usize;
    let ncols = shape[1] as usize;

    // Fixture self-consistency: the two halves must describe the same slice,
    // otherwise we would be comparing the kernel against an unrelated tensor
    // (the exact defect this test previously had).
    const BLOCK_Q5_K_SIZE: usize = 176;
    assert_eq!(ncols % 256, 0, "ncols={ncols} must be a multiple of the Q5_K super-block");
    assert_eq!(weight.len(), nrows * (ncols / 256) * BLOCK_Q5_K_SIZE,
        "raw Q5_K byte count does not match [{nrows}, {ncols}]");
    assert_eq!(pytorch_weights.len(), nrows * ncols,
        "PyTorch reference element count does not match [{nrows}, {ncols}]");

    let d_w = gpu.alloc::<u8>(weight.len()).expect("alloc");
    let d_x = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_y = gpu.alloc::<f32>(nrows).expect("alloc");
    d_w.copy_from_host(&weight).expect("h2d");

    // --- Gate A: dense-input matvec vs f64 CPU reference -------------------
    // Deterministic LCG input (same generator idiom as the sibling Q5_K ULTs).
    let mut seed = 0x5eed_1184u64;
    let input: Vec<f32> = (0..ncols).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }).collect();

    let mut expected_dense = vec![0.0f32; nrows];
    laiath_model::reference::dequant::dequant_matvec_q5_k(
        &weight, &input, &mut expected_dense, nrows, ncols);

    d_x.copy_from_host(&input).expect("h2d");
    d_y.copy_from_host(&vec![0.0f32; nrows]).expect("h2d");
    let rc = unsafe {
        laiath_kernels::dequant::laiath_dequant_matvec_q5_k(
            d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), nrows as i32, ncols as i32)
    };
    assert_eq!(rc, 0, "Q5_K dequant-matvec kernel returned {rc}");
    let mut dense = vec![0.0f32; nrows];
    d_y.copy_to_host(&mut dense).expect("d2h");

    let dense_err = dense.iter().zip(expected_dense.iter())
        .map(|(g, c)| (g - c).abs()).fold(0.0f32, f32::max);
    println!("Q5_K dense matvec {nrows}x{ncols}: max_err={dense_err:.3e}");
    assert!(dense_err < 1e-4, "Q5_K dense matvec max error {dense_err} (vs f64 CPU reference)");

    // --- Gate B: per-element dequant via one-hot recovery ------------------
    // x = e_j is exact in f32, so y[r] = W[r][j] recovers the kernel's own
    // dequantized weight with no activation-side error.
    let mut gpu_w = vec![0.0f32; nrows * ncols];
    let mut cpu_w = vec![0.0f32; nrows * ncols];
    let mut onehot = vec![0.0f32; ncols];
    let mut col = vec![0.0f32; nrows];
    let mut cpu_col = vec![0.0f32; nrows];
    for j in 0..ncols {
        onehot[j] = 1.0;
        d_x.copy_from_host(&onehot).expect("h2d");
        d_y.copy_from_host(&vec![0.0f32; nrows]).expect("h2d");
        let rc = unsafe {
            laiath_kernels::dequant::laiath_dequant_matvec_q5_k(
                d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "Q5_K kernel returned {rc} at column {j}");
        d_y.copy_to_host(&mut col).expect("d2h");
        laiath_model::reference::dequant::dequant_matvec_q5_k(
            &weight, &onehot, &mut cpu_col, nrows, ncols);
        for r in 0..nrows {
            gpu_w[r * ncols + j] = col[r];
            cpu_w[r * ncols + j] = cpu_col[r];
        }
        onehot[j] = 0.0;
    }

    let deq_err = gpu_w.iter().zip(cpu_w.iter())
        .map(|(g, c)| (g - c).abs()).fold(0.0f32, f32::max);
    println!("Q5_K per-element dequant vs CPU f64 reference: max_abs_diff={deq_err:.3e}");
    assert!(deq_err < 1e-5, "Q5_K dequant max error {deq_err} vs f64 CPU reference");

    // --- Gate C: dequantized weight vs PyTorch bf16 ------------------------
    let diffs: Vec<f32> = gpu_w.iter().zip(pytorch_weights.iter())
        .map(|(g, p)| (g - p).abs()).collect();
    let max_abs_diff = diffs.iter().cloned().fold(0.0f32, f32::max);
    let mean_abs_diff = diffs.iter().sum::<f32>() / diffs.len() as f32;
    let max_abs = pytorch_weights.iter().map(|v| v.abs()).fold(0.0f32, f32::max);

    println!("Q5_K kernel dequant vs PyTorch bf16 [{nrows}, {ncols}]: \
              max_abs_diff={max_abs_diff:.3e} mean_abs_diff={mean_abs_diff:.3e} \
              (reference max_abs={max_abs:.6})");

    assert!(gpu_w.iter().all(|v| v.is_finite()), "Non-finite values from Q5_K kernel");
    assert!(max_abs < 1.0, "Q5_K weight max_abs={max_abs}, expected < 1.0 for expert down_proj");
    // Thresholds are calibrated against the measured Q5_K quantization error for
    // this slice (max 8.6e-4, mean 2.2e-4) and sit ~6x above it — while a
    // mismatched slice (shuffled control) measures 4.7e-2, ~9x *above* the
    // threshold. The gate therefore separates "correct dequant of the right
    // weight" from "wrong weight" with roughly an order of magnitude either way.
    assert!(max_abs_diff < 5e-3,
        "Q5_K dequant deviates from PyTorch bf16 by {max_abs_diff} (> 5e-3): \
         far beyond 5-bit quantization error — kernel bug or fixture mismatch");
    assert!(mean_abs_diff < 1e-3,
        "Q5_K mean deviation {mean_abs_diff} exceeds 1e-3");

    println!("\n*** PASS *** Q5_K kernel dequant matches PyTorch bf16 within quantization error");
}

/// Validate that forward pass input tokenization matches.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_forward_tokenization() {
    let ref_path = ref_data_dir("reference_data_forward").join("input_ids.npy");
    if !ref_path.exists() { eprintln!("[skip] {ref_path:?} not found — regenerate reference data"); return; }
    if !ref_path.exists() {
        println!("SKIP: {} not found", ref_path.display());
        return;
    }

    let input_ids = load_npy_i32(&ref_path);
    println!("Input IDs: {:?}", input_ids);

    // Known from forward_config.json: "The capital of France is" → [760, 6511, 314, 9338, 369]
    let expected = vec![760, 6511, 314, 9338, 369];
    assert_eq!(input_ids, expected, "Tokenization mismatch");
    println!("\n*** PASS *** Tokenization matches PyTorch reference");
}

/// Validate forward pass logits — check top-K token ordering.
///
/// Since we use GGUF quantized weights vs PyTorch bf16, the logit values
/// will differ. But the top-1 prediction should match (Paris).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_forward_logits_reference() {
    let ref_path = ref_data_dir("reference_data_forward").join("logits_last.npy");
    if !ref_path.exists() { eprintln!("[skip] {ref_path:?} not found — regenerate reference data"); return; }
    if !ref_path.exists() {
        println!("SKIP: {} not found", ref_path.display());
        return;
    }

    let logits = load_npy_f32(&ref_path);
    println!("Logits: {} values", logits.len());
    assert_eq!(logits.len(), 248320, "Unexpected vocab size");

    // Find top-5
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!("\nPyTorch top-5 predictions:");
    for i in 0..5 {
        println!("  {}. id={}, logit={:.4}", i + 1, indexed[i].0, indexed[i].1);
    }

    // Verify top-1 is Paris (id=11751)
    assert_eq!(indexed[0].0, 11751, "Top-1 should be Paris (id=11751), got id={}", indexed[0].0);
    println!("\n*** PASS *** PyTorch reference logits confirmed: top-1 = Paris");
}

// ---------------------------------------------------------------------------
// MTP-prefill batched data-movement kernels.
// These are pure index permutations (no floating-point math), so the oracle
// is an exact CPU reference computed in-test — bit-equality, no external .npy
// / PyTorch needed (PyTorch would only re-implement the same gather). This
// satisfies the kernel-validation gate for laiath_concat_halves_2h and
// laiath_interleaved_split_qg with a deterministic ground truth.
// ---------------------------------------------------------------------------

/// `laiath_concat_halves_2h`: dst[t, e_off+d] = e_src[t,d]; dst[t, h_off+d] = h_src[t,d].
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_concat_halves_2h_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    let seq = 37usize; // deliberately non-power-of-two to exercise the grid tail
    let h = 2048usize;
    let two_h = 2 * h;
    // Distinct, position-dependent values so a wrong offset/stride is caught.
    let e_src: Vec<f32> = (0..seq * h).map(|i| i as f32).collect();
    let h_src: Vec<f32> = (0..seq * h).map(|i| -(i as f32) - 1.0).collect();

    for &(e_off, h_off) in &[(0usize, h), (h, 0usize)] {
        // CPU oracle.
        let mut expected = vec![0.0f32; seq * two_h];
        for t in 0..seq {
            for d in 0..h {
                expected[t * two_h + e_off + d] = e_src[t * h + d];
                expected[t * two_h + h_off + d] = h_src[t * h + d];
            }
        }
        // GPU.
        let d_e = gpu.alloc::<f32>(seq * h).expect("alloc e");
        let d_h = gpu.alloc::<f32>(seq * h).expect("alloc h");
        let d_o = gpu.alloc::<f32>(seq * two_h).expect("alloc o");
        d_e.copy_from_host(&e_src).expect("h2d e");
        d_h.copy_from_host(&h_src).expect("h2d h");
        d_o.copy_from_host(&vec![0.0f32; seq * two_h]).expect("h2d o");
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_concat_halves_2h(
                d_e.as_ptr(), d_h.as_ptr(), d_o.as_mut_ptr(),
                seq as i32, h as i32, e_off as i32, h_off as i32,
            )
        };
        assert_eq!(rc, 0, "concat_halves_2h kernel rc");
        let mut got = vec![0.0f32; seq * two_h];
        d_o.copy_to_host(&mut got).expect("d2h");
        assert_eq!(got, expected, "concat_halves_2h mismatch at e_off={e_off} h_off={h_off}");
    }
    println!("*** PASS *** concat_halves_2h bit-exact vs CPU reference (both offset layouts)");
}

/// `laiath_interleaved_split_qg`: src is [seq, n_heads, 2, head_dim] interleaved
/// (Q slot 0, gate slot 1 per head); split to q_out [seq,n_heads,head_dim] and
/// gate_out [seq,n_heads,head_dim].
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_interleaved_split_qg_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    let seq = 37usize;
    let n_heads = 16usize;
    let head_dim = 256usize;
    let per = n_heads * head_dim;
    let qg_dim = n_heads * head_dim * 2;
    let src: Vec<f32> = (0..seq * qg_dim).map(|i| (i % 9973) as f32 * 0.5 - 7.0).collect();

    // CPU oracle: for each (t, head, d): q = src[t, head*2*hd + 0*hd + d],
    //                                    g = src[t, head*2*hd + 1*hd + d].
    let mut exp_q = vec![0.0f32; seq * per];
    let mut exp_g = vec![0.0f32; seq * per];
    for t in 0..seq {
        for head in 0..n_heads {
            for d in 0..head_dim {
                let base = t * qg_dim + head * 2 * head_dim;
                exp_q[t * per + head * head_dim + d] = src[base + d];
                exp_g[t * per + head * head_dim + d] = src[base + head_dim + d];
            }
        }
    }
    let d_src = gpu.alloc::<f32>(seq * qg_dim).expect("alloc src");
    let d_q = gpu.alloc::<f32>(seq * per).expect("alloc q");
    let d_g = gpu.alloc::<f32>(seq * per).expect("alloc g");
    d_src.copy_from_host(&src).expect("h2d");
    d_q.copy_from_host(&vec![0.0f32; seq * per]).expect("h2d q");
    d_g.copy_from_host(&vec![0.0f32; seq * per]).expect("h2d g");
    let rc = unsafe {
        laiath_kernels::elementwise_q4_0::laiath_interleaved_split_qg(
            d_src.as_ptr(), d_q.as_mut_ptr(), d_g.as_mut_ptr(),
            seq as i32, n_heads as i32, head_dim as i32,
        )
    };
    assert_eq!(rc, 0, "interleaved_split_qg kernel rc");
    let mut got_q = vec![0.0f32; seq * per];
    let mut got_g = vec![0.0f32; seq * per];
    d_q.copy_to_host(&mut got_q).expect("d2h q");
    d_g.copy_to_host(&mut got_g).expect("d2h g");
    assert_eq!(got_q, exp_q, "interleaved_split_qg Q mismatch");
    assert_eq!(got_g, exp_g, "interleaved_split_qg gate mismatch");
    println!("*** PASS *** interleaved_split_qg bit-exact vs CPU reference (Q + gate)");
}

// ==========================================================================
// ViT (Qwen3.5/3.6-VL) bf16-gate kernels vs transformers 5.5.4 oracle.
//
// Fixtures generated via scripts/export_vit_reference.py (real
// nn.LayerNorm / F.gelu / apply_rotary_pos_emb_vision / rot_pos_emb /
// fast_pos_embed_interpolate — see vit-bf16-gate-oracle-design.md (removed)
// for the full oracle+tolerance rationale per kernel).
// ==========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_layer_norm_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_vit");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let x = load_npy_f32(&ref_dir.join("ln_x.npy"));
    let weight = load_npy_f32(&ref_dir.join("ln_weight.npy"));
    let bias = load_npy_f32(&ref_dir.join("ln_bias.npy"));
    let expected = load_npy_f32(&ref_dir.join("ln_out.npy"));
    let shape = parse_npy_shape(&ref_dir.join("ln_x.npy"));
    let nrows = shape[0];
    let ncols = shape[1];
    assert_eq!(ncols, 1152);

    let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
    let d_w = gpu.alloc::<f32>(weight.len()).expect("alloc");
    let d_b = gpu.alloc::<f32>(bias.len()).expect("alloc");
    let d_out = gpu.alloc::<f32>(x.len()).expect("alloc");
    d_x.copy_from_host(&x).expect("h2d");
    d_w.copy_from_host(&weight).expect("h2d");
    d_b.copy_from_host(&bias).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; x.len()]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_vit_layer_norm(
            d_x.as_ptr(), d_w.as_ptr(), d_b.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32, 1e-6,
        )
    };
    assert_eq!(rc, 0, "laiath_vit_layer_norm kernel failed");

    let mut result = vec![0.0f32; x.len()];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("ViT LayerNorm {nrows}x{ncols} vs PyTorch: max_err={:.4e}", max_err);
    assert!(max_err < 1e-4, "ViT LayerNorm max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_gelu_erf_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_vit");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let input = load_npy_f32(&ref_dir.join("gelu_erf_in.npy"));
    let expected = load_npy_f32(&ref_dir.join("gelu_erf_out.npy"));

    let err = validate_elementwise_1in(&gpu, &input, &expected, elementwise::laiath_gelu_erf, "ViT gelu_erf");
    assert!(err < 1e-4, "ViT gelu_erf max error {err}");
    println!("*** PASS ***");
}

/// 2D vision RoPE of the production entry `laiath_vit_rope_2d_cast_htd` (vit_forward.rs Q and K paths) vs the
/// PyTorch reference, Q and K. The kernel writes bf16 in head-major [n_heads, p, head_dim] layout
/// (dst_head_stride_elems = p * head_dim); the readback is widened to f32 and transposed back to [p, n_heads,
/// head_dim]. Tolerance: the f32 reference bound (1e-4) plus one bf16 rounding of the result (2^-8 relative).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_rope_2d_cast_htd_vs_pytorch_q_and_k() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_vit");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let cos = load_npy_f32(&ref_dir.join("vit_rope_cos.npy"));
    let sin = load_npy_f32(&ref_dir.join("vit_rope_sin.npy"));
    let cos_shape = parse_npy_shape(&ref_dir.join("vit_rope_cos.npy"));
    let p = cos_shape[0];
    let head_dim = cos_shape[1];
    assert_eq!(head_dim, 72);

    let d_cos = gpu.alloc::<f32>(cos.len()).expect("alloc");
    let d_sin = gpu.alloc::<f32>(sin.len()).expect("alloc");
    d_cos.copy_from_host(&cos).expect("h2d");
    d_sin.copy_from_host(&sin).expect("h2d");

    let mut errs = vec![];
    for which in ["q", "k"] {
        let before = load_npy_f32(&ref_dir.join(format!("vit_rope_{which}_before.npy")));
        let expected = load_npy_f32(&ref_dir.join(format!("vit_rope_{which}_after.npy")));
        let shape = parse_npy_shape(&ref_dir.join(format!("vit_rope_{which}_before.npy")));
        let n_heads = shape[1];
        assert_eq!(shape[0], p);
        assert_eq!(shape[2], head_dim);
        let n = before.len();
        assert_eq!(n, p * n_heads * head_dim);

        let d_x = gpu.alloc::<f32>(n).expect("alloc");
        let d_dst = gpu.alloc::<u16>(n).expect("alloc");
        d_x.copy_from_host(&before).expect("h2d");
        d_dst.copy_from_host(&vec![0xFFFFu16; n]).expect("h2d");
        let rc = unsafe {
            elementwise::laiath_vit_rope_2d_cast_htd(
                d_x.as_ptr(), d_dst.as_mut_ptr(), d_cos.as_ptr(), d_sin.as_ptr(),
                p as i32, n_heads as i32, head_dim as i32, (p * head_dim) as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_vit_rope_2d_cast_htd ({which}) kernel failed");
        gpu.sync();
        let mut htd = vec![0u16; n];
        d_dst.copy_to_host(&mut htd).expect("d2h");

        let (mut max_err, mut worst_excess) = (0.0f32, f32::NEG_INFINITY);
        for pi in 0..p {
            for h in 0..n_heads {
                for i in 0..head_dim {
                    let got = f32::from_bits((htd[(h * p + pi) * head_dim + i] as u32) << 16);
                    let want = expected[(pi * n_heads + h) * head_dim + i];
                    let err = (got - want).abs();
                    max_err = max_err.max(err);
                    worst_excess = worst_excess.max(err - (1e-4 + want.abs() / 256.0));
                }
            }
        }
        println!("ViT RoPE-2D cast_htd {which} vs PyTorch: max_err={max_err:.4e} (p={p} n_heads={n_heads})");
        errs.push((which, worst_excess));
    }
    for (which, excess) in errs {
        assert!(excess <= 0.0, "ViT RoPE-2D cast_htd {which}: error exceeds 1e-4 + |ref|/256 by {excess:e}");
    }
    println!("*** PASS *** ViT RoPE-2D cast_htd Q/K matches PyTorch reference");
}

/// Data-free companion of `test_vit_rope_2d_cast_htd_vs_pytorch_q_and_k` (that one skips when
/// `reference_data_vit/` is absent): `laiath_vit_rope_2d_cast_htd` vs a CPU f32 transcription of PyTorch's
/// `apply_rotary_pos_emb_vision` (x * cos + rotate_half(x) * sin, rotate_half(x) = cat(-x2, x1), full head_dim)
/// on a synthetic fixture (head_dim 72, 16 heads, 96 patches, per-row angles), with a padded head stride so
/// the band-scatter addressing of the production call is exercised and the gap must stay untouched.
/// Tolerance: one bf16 rounding (2^-8 relative) plus 1e-6.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_vit_rope_2d_cast_htd_vs_cpu_rotate_half() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (p, n_heads, head_dim) = (96usize, 16usize, 72usize);
    let half = head_dim / 2;
    let stride = (p + 3) * head_dim; // padded head stride: 3 spare rows per head
    let mut s = 0x9E37_79B9u32;
    let mut rnd = || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) * 2.0 - 1.0 };
    let x: Vec<f32> = (0..p * n_heads * head_dim).map(|_| rnd() * 3.0).collect();
    // cos/sin as rot_pos_emb builds them: angle row = cat(theta, theta), theta[j] = pos * base^(-j/half).
    let (mut cos, mut sin) = (vec![0f32; p * head_dim], vec![0f32; p * head_dim]);
    for pi in 0..p {
        for j in 0..half {
            let th = (pi as f32 * 0.37 + 1.0) * 10000f32.powf(-(j as f32) / half as f32);
            for jj in [j, j + half] {
                cos[pi * head_dim + jj] = th.cos();
                sin[pi * head_dim + jj] = th.sin();
            }
        }
    }
    let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
    let d_cos = gpu.alloc::<f32>(cos.len()).expect("alloc");
    let d_sin = gpu.alloc::<f32>(sin.len()).expect("alloc");
    let d_dst = gpu.alloc::<u16>(n_heads * stride).expect("alloc");
    d_x.copy_from_host(&x).expect("h2d");
    d_cos.copy_from_host(&cos).expect("h2d");
    d_sin.copy_from_host(&sin).expect("h2d");
    d_dst.copy_from_host(&vec![0xFFFFu16; n_heads * stride]).expect("h2d");
    let rc = unsafe {
        elementwise::laiath_vit_rope_2d_cast_htd(
            d_x.as_ptr(), d_dst.as_mut_ptr(), d_cos.as_ptr(), d_sin.as_ptr(),
            p as i32, n_heads as i32, head_dim as i32, stride as i32,
        )
    };
    assert_eq!(rc, 0, "laiath_vit_rope_2d_cast_htd failed");
    gpu.sync();
    let mut dst = vec![0u16; n_heads * stride];
    d_dst.copy_to_host(&mut dst).expect("d2h");

    let (mut max_err, mut bad) = (0.0f32, 0usize);
    for pi in 0..p {
        for h in 0..n_heads {
            let xb = (pi * n_heads + h) * head_dim;
            for i in 0..head_dim {
                let rot = if i < half { -x[xb + i + half] } else { x[xb + i - half] };
                let want = x[xb + i] * cos[pi * head_dim + i] + rot * sin[pi * head_dim + i];
                let got = f32::from_bits((dst[h * stride + pi * head_dim + i] as u32) << 16);
                let err = (got - want).abs();
                max_err = max_err.max(err);
                if err > want.abs() / 256.0 + 1e-6 { bad += 1; }
            }
        }
    }
    // Rows p..p+3 of each head's band are not this call's: they must stay at the 0xFFFF fill.
    let gap_touched = (0..n_heads).any(|h| dst[h * stride + p * head_dim..(h + 1) * stride].iter().any(|&b| b != 0xFFFF));
    println!("ViT RoPE-2D cast_htd vs CPU rotate_half: max_err={max_err:.4e} bad={bad}");
    assert_eq!(bad, 0, "{bad} elements exceed one bf16 rounding (max_err {max_err:e})");
    assert!(!gap_touched, "kernel wrote into the head-stride padding");
    println!("*** PASS *** ViT RoPE-2D cast_htd matches the CPU rotate_half oracle");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_pos_embed_gather_add_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_vit");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let table = load_npy_f32(&ref_dir.join("pos_embed_table.npy"));
    let table_shape = parse_npy_shape(&ref_dir.join("pos_embed_table.npy"));
    let num_pos = table_shape[0];
    let width = table_shape[1];
    assert_eq!(width, 1152);

    let hidden0 = load_npy_f32(&ref_dir.join("pos_embed_hidden0.npy"));
    let hidden_shape = parse_npy_shape(&ref_dir.join("pos_embed_hidden0.npy"));
    let p = hidden_shape[0];

    let indices = load_npy_i32(&ref_dir.join("pos_embed_indices.npy"));
    let weights = load_npy_f32(&ref_dir.join("pos_embed_weights.npy"));
    let expected = load_npy_f32(&ref_dir.join("pos_embed_out.npy"));

    let d_hidden = gpu.alloc::<f32>(hidden0.len()).expect("alloc");
    let d_table = gpu.alloc::<f32>(table.len()).expect("alloc");
    let d_idx = gpu.alloc::<i32>(indices.len()).expect("alloc");
    let d_w = gpu.alloc::<f32>(weights.len()).expect("alloc");
    d_hidden.copy_from_host(&hidden0).expect("h2d");
    d_table.copy_from_host(&table).expect("h2d");
    d_idx.copy_from_host(&indices).expect("h2d");
    d_w.copy_from_host(&weights).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_vit_pos_embed_gather_add(
            d_hidden.as_mut_ptr(), d_table.as_ptr(), d_idx.as_ptr(), d_w.as_ptr(),
            p as i32, width as i32, num_pos as i32,
        )
    };
    assert_eq!(rc, 0, "laiath_vit_pos_embed_gather_add kernel failed");

    let mut result = vec![0.0f32; hidden0.len()];
    d_hidden.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("ViT pos_embed_gather_add {p}x{width} vs PyTorch: max_err={:.4e}", max_err);
    assert!(max_err < 1e-4, "ViT pos_embed_gather_add max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_add_row_bias_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_vit");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let x = load_npy_f32(&ref_dir.join("add_row_bias_x.npy"));
    let bias = load_npy_f32(&ref_dir.join("add_row_bias_bias.npy"));
    let expected = load_npy_f32(&ref_dir.join("add_row_bias_out.npy"));
    let shape = parse_npy_shape(&ref_dir.join("add_row_bias_x.npy"));
    let m = shape[0];
    let n = shape[1];

    let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
    let d_bias = gpu.alloc::<f32>(bias.len()).expect("alloc");
    let d_out = gpu.alloc::<f32>(x.len()).expect("alloc");
    d_x.copy_from_host(&x).expect("h2d");
    d_bias.copy_from_host(&bias).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; x.len()]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_add_row_bias(d_x.as_ptr(), d_bias.as_ptr(), d_out.as_mut_ptr(), m as i32, n as i32)
    };
    assert_eq!(rc, 0, "laiath_add_row_bias kernel failed");

    let mut result = vec![0.0f32; x.len()];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("ViT add_row_bias {m}x{n} vs PyTorch: max_err={:.4e}", max_err);
    assert!(max_err < 1e-6, "ViT add_row_bias max error {max_err}");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_add_row_bias_bf16in_vs_pytorch() {
    let gpu = GpuDevice::init().expect("GPU init");
    let ref_dir = ref_data_dir("reference_data_vit");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }

    let src = load_npy_u16(&ref_dir.join("add_row_bias_bf16_src.npy"));
    let bias = load_npy_f32(&ref_dir.join("add_row_bias_bf16_bias.npy"));
    let expected = load_npy_f32(&ref_dir.join("add_row_bias_bf16_out.npy"));
    let shape = parse_npy_shape(&ref_dir.join("add_row_bias_bf16_src.npy"));
    let m = shape[0];
    let n = shape[1];

    let d_src = gpu.alloc::<u16>(src.len()).expect("alloc");
    let d_bias = gpu.alloc::<f32>(bias.len()).expect("alloc");
    let d_out = gpu.alloc::<f32>(src.len()).expect("alloc");
    d_src.copy_from_host(&src).expect("h2d");
    d_bias.copy_from_host(&bias).expect("h2d");
    d_out.copy_from_host(&vec![0.0f32; src.len()]).expect("h2d");

    let rc = unsafe {
        elementwise::laiath_add_row_bias_bf16in(d_src.as_ptr(), d_bias.as_ptr(), d_out.as_mut_ptr(), m as i32, n as i32)
    };
    assert_eq!(rc, 0, "laiath_add_row_bias_bf16in kernel failed");

    let mut result = vec![0.0f32; src.len()];
    d_out.copy_to_host(&mut result).expect("d2h");

    let max_err: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    println!("ViT add_row_bias_bf16in {m}x{n} vs PyTorch: max_err={:.4e}", max_err);
    assert!(max_err < 1e-6, "ViT add_row_bias_bf16in max error {max_err}");
    println!("*** PASS ***");
}

// ============================================================
// ViT flash_attn_noncausal (bf16-gate, PART 2 of
// vit-bf16-gate-oracle-design.md (removed))
// ============================================================
//
// Oracle: real PyTorch F.scaled_dot_product_attention (MATH backend, f32
// upcast) on bf16-quantized Q/K/V, head-major [n_heads, P, head_dim] layout
// matching the kernel's own I/O contract (n_heads=16, head_dim=72,
// scale=1/sqrt(72)). Tolerance: max_abs < 1e-2 AND cossim >= 0.999 (bf16-I/O,
// fp16-accumulated S@V attention convention, cf. `test_gqa_attention_vs_pytorch`
// above and KERNEL_ULT_COVERAGE SDP rows).
//
// This covers test-cases #1 (small-P correctness, P=96) and #2 (non-multiple-
// of-128 tail/OOB, P=200) of the design doc. Test-case #3 (P=65,536 stress /
// no-OOB) is ALREADY COVERED by `flash_attn_noncausal_stress_p65536_no_oob`
// (crates/laiath-engine-base/src/model/vit_forward.rs:1735) — not re-authored
// here; cited so the gate's full 3-case coverage is discoverable from this file.

/// Cosine similarity between two equal-length f32 slices (f64 accumulation).
fn cossim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xx = *x as f64;
        let yy = *y as f64;
        dot += xx * yy;
        na += xx * xx;
        nb += yy * yy;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

/// Shared body for the vit_flash_attn_noncausal correctness/tail tests.
fn run_vit_flash_attn_noncausal_case(p: usize) {
    use laiath_kernels::attention;

    const N_HEADS: usize = 16;
    const HEAD_DIM: usize = 72;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let ref_dir = ref_data_dir("reference_data_vit");
    if !ref_dir.exists() { eprintln!("[skip] {ref_dir:?} not found — regenerate reference data"); return; }
    let q = load_npy_u16(&ref_dir.join(format!("flash_attn_p{p}_q.npy")));
    let k = load_npy_u16(&ref_dir.join(format!("flash_attn_p{p}_k.npy")));
    let v = load_npy_u16(&ref_dir.join(format!("flash_attn_p{p}_v.npy")));
    let expected = load_npy_f32(&ref_dir.join(format!("flash_attn_p{p}_out.npy")));

    let n = N_HEADS * p * HEAD_DIM;
    assert_eq!(q.len(), n);
    assert_eq!(k.len(), n);
    assert_eq!(v.len(), n);
    assert_eq!(expected.len(), n);

    let d_q = gpu.alloc::<u16>(n).expect("alloc");
    let d_k = gpu.alloc::<u16>(n).expect("alloc");
    let d_v = gpu.alloc::<u16>(n).expect("alloc");
    let d_dst = gpu.alloc::<f32>(n).expect("alloc");
    d_q.copy_from_host(&q).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_dst.copy_from_host(&vec![0.0f32; n]).expect("h2d");

    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let rc = unsafe {
        attention::laiath_vit_flash_attn_noncausal(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_dst.as_mut_ptr(),
            // K2: untiled full-P oracle call — q_row_count == p.
            p as i32, p as i32, N_HEADS as i32, HEAD_DIM as i32, scale,
        )
    };
    assert_eq!(rc, 0, "laiath_vit_flash_attn_noncausal kernel failed at P={p}");

    let mut result = vec![0.0f32; n];
    d_dst.copy_to_host(&mut result).expect("d2h");

    let n_nonfinite = result.iter().filter(|x| !x.is_finite()).count();
    let max_abs: f32 = result.iter().zip(expected.iter())
        .map(|(r, e)| (r - e).abs()).fold(0.0f32, f32::max);
    let cs = cossim_f32(&result, &expected);

    println!(
        "vit_flash_attn_noncausal P={p} n_heads={N_HEADS} head_dim={HEAD_DIM}: max_abs={max_abs:.4e} cossim={cs:.6} n_nonfinite={n_nonfinite}"
    );

    assert_eq!(n_nonfinite, 0, "P={p}: {n_nonfinite} non-finite values in GPU output");
    assert!(max_abs < 1e-2, "P={p}: max_abs {max_abs} exceeds 1e-2");
    assert!(cs >= 0.999, "P={p}: cossim {cs} below 0.999");
    println!("*** PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_flash_attn_noncausal_p96_vs_ref() {
    run_vit_flash_attn_noncausal_case(96);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_vit_flash_attn_noncausal_p200_tail() {
    run_vit_flash_attn_noncausal_case(200);
}

// ---------------------------------------------------------------------------
// KD3 (multi-card 2 x B70): the LM-head rows kernel at the 124160-row vocabulary (tests/support/kd3_tp2_shapes.rs).
// ---------------------------------------------------------------------------

mod kd3_tp2 {
    include!("support/kd3_tp2_shapes.rs");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_lm_head_rows_124160() {
    kd3_tp2::lm_head_rows_124160();
}

/// esimd_bf16w_matvec.cpp: `laiath_bf16w_matvec_f32io_m` (m <= 8) and `laiath_bf16w_gemm_f32io` (grain 0 512-row
/// chunks; grain 256 tiles with the padded m < G tile and the overlapping last tile) vs a CPU reference:
/// y[t, r] = sum_k W[r, k] * bf16_rne(x[t, k]) in f64. Gates per row: cosine >= 0.9999, rel-L2 <= 1e-3.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_bf16w_matvec_gemm_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    let rne = |v: f32| -> u16 {
        let u = v.to_bits();
        ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
    };
    let val = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let mut s = 0x2545_F491u64;
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let (nrows, ncols) = (320usize, 1024usize);
    let w: Vec<u16> = (0..nrows * ncols).map(|_| rne(unit())).collect();
    let dw = gpu.alloc::<u16>(w.len()).expect("alloc w");
    dw.copy_from_host(&w).expect("h2d w");
    // (label, m, grain); grain -1 = the matvec entry.
    for &(label, m, grain) in &[("matvec", 3usize, -1i32), ("gemm_g0", 520, 0), ("gemm_g256_pad", 100, 256),
                                ("gemm_g256_tiles", 300, 256)] {
        let x: Vec<f32> = (0..m * ncols).map(|_| unit()).collect();
        let dx = gpu.alloc::<f32>(x.len()).expect("alloc x");
        let dy = gpu.alloc::<f32>(m * nrows).expect("alloc y");
        dx.copy_from_host(&x).expect("h2d x");
        let rc = unsafe {
            if grain < 0 {
                laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m(
                    dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
            } else {
                laiath_kernels::bf16w::laiath_bf16w_gemm_f32io(
                    dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), m as i32, nrows as i32, ncols as i32, grain)
            }
        };
        assert_eq!(rc, 0, "{label} rc");
        let mut y = vec![0f32; m * nrows];
        dy.copy_to_host(&mut y).expect("d2h y");
        let mut worst = 1f64;
        for t in 0..m {
            let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
            for r in 0..nrows {
                let want: f64 = (0..ncols).map(|k| val(w[r * ncols + k]) * val(rne(x[t * ncols + k]))).sum();
                let got = y[t * nrows + r] as f64;
                assert!(got.is_finite(), "{label}: y[{t}][{r}] not finite");
                e2 += (got - want) * (got - want);
                r2 += want * want;
                g2 += got * got;
                gr += got * want;
            }
            let rel = (e2 / r2.max(1e-30)).sqrt();
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            assert!(rel <= 1e-3 && cos >= 0.9999, "{label}: row {t} rel-L2 {rel:.3e} cos {cos:.6}");
            worst = worst.min(cos);
        }
        println!("  bf16w {label} m={m}: worst cosine {worst:.8}");
    }
    println!("*** PASS *** bf16w matvec / gemm vs CPU reference");
}

/// esimd_bf16w_matvec.cpp: `laiath_bf16w_gemm_dpas_f32io` (qwen4exp-only serial-K DPAS core, task
/// 12-11-qwen38-flash-iq2-mtp, d-t1122-isolate) vs the same CPU reference as `test_bf16w_matvec_gemm_vs_cpu_ref`:
/// y[t, r] = sum_k W[r, k] * bf16_rne(x[t, k]) in f64. Shapes (N, K, m) = (320, 2560, 130) (large-m tile),
/// (40, 2560, 61) (N % 16 != 0, masked store), (2560, 320, 9). Gates on every row: cosine >= 0.9999, rel-L2 <= 1e-3;
/// a weight 4 B off its 64 B alignment returns -4.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_bf16w_gemm_dpas_f32io_vs_cpu_ref() {
    use laiath_kernels::bf16w::laiath_bf16w_gemm_dpas_f32io;
    let gpu = GpuDevice::init().expect("GPU init");
    let rne = |v: f32| -> u16 {
        let u = v.to_bits();
        ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
    };
    let val = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let mut s = 0x2545_F492u64;
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for &(nrows, ncols, m) in &[(320usize, 2560usize, 130usize), (40, 2560, 61), (2560, 320, 9)] {
        let w: Vec<u16> = (0..nrows * ncols).map(|_| rne(unit())).collect();
        let x: Vec<f32> = (0..m * ncols).map(|_| unit()).collect();
        let dw = gpu.alloc::<u16>(w.len()).expect("alloc w");
        let dx = gpu.alloc::<f32>(x.len()).expect("alloc x");
        let dy = gpu.alloc::<f32>(m * nrows).expect("alloc y");
        dw.copy_from_host(&w).expect("h2d w");
        dx.copy_from_host(&x).expect("h2d x");
        let rc = unsafe {
            laiath_bf16w_gemm_dpas_f32io(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "dpas {nrows}x{ncols} m={m} rc");
        let mut y = vec![0f32; m * nrows];
        dy.copy_to_host(&mut y).expect("d2h y");
        let (mut worst_cos, mut worst_rel) = (1f64, 0f64);
        for t in 0..m {
            let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
            for r in 0..nrows {
                let want: f64 = (0..ncols).map(|k| val(w[r * ncols + k]) * val(rne(x[t * ncols + k]))).sum();
                let got = y[t * nrows + r] as f64;
                assert!(got.is_finite(), "dpas {nrows}x{ncols} m={m}: y[{t}][{r}] not finite");
                e2 += (got - want) * (got - want);
                r2 += want * want;
                g2 += got * got;
                gr += got * want;
            }
            let rel = (e2 / r2.max(1e-30)).sqrt();
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            assert!(rel <= 1e-3 && cos >= 0.9999, "dpas {nrows}x{ncols} m={m}: row {t} rel-L2 {rel:.3e} cos {cos:.6}");
            worst_cos = worst_cos.min(cos);
            worst_rel = worst_rel.max(rel);
        }
        println!("  bf16w dpas N={nrows} K={ncols} m={m}: worst cosine {worst_cos:.8} worst rel-L2 {worst_rel:.3e}");
        if nrows == 320 {
            // Weight 4 B off its 64 B aligned base (2D surface base contract) -> -4, nothing launched.
            let rc = unsafe {
                laiath_bf16w_gemm_dpas_f32io(dw.as_ptr().add(2), dx.as_ptr(), dy.as_mut_ptr(), 16, 32, 64)
            };
            println!("  bf16w dpas misaligned weight rc={rc}");
            assert_eq!(rc, -4, "dpas misaligned weight rc");
        }
    }
    println!("*** PASS *** bf16w dpas f32io vs CPU reference");
}

/// dflash2_dyn_conv.cpp: `laiath_inkling2_short_conv_hist_f32` (S3 perf round 3, exact skip-replay). For
/// n_tokens 1..=8, DYN and static: the history rows equal `[state_before (3 rows) | x (n rows)]` bitwise (pure
/// copies, at the slot row stride), and `out` / `state` are bitwise equal to the plain entry
/// `laiath_inkling2_short_conv_f32` (the history write does not change the conv). n_tokens 9 with a history
/// buffer is refused (rc -2) and leaves state untouched; a null history delegates to the plain entry.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_short_conv_hist_vs_plain() {
    const K: usize = 4;
    const STRIDE: usize = 6656;
    const HROWS: usize = K - 1 + 8;
    let gpu = GpuDevice::init().expect("GPU init");
    let prand = |seed: u64, i: usize| -> f32 {
        let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / 8_388_608.0) - 1.0
    };
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() };
    // (label, channels, heads, dynamic, slot channel offset)
    for &(label, c, heads, dynamic, off) in &[("k_static_c1024", 1024usize, 0usize, false, 0usize),
                                              ("v_dyn_c1024_h8", 1024, 8, true, 1024),
                                              ("ffn_post_static_c2304", 2304, 0, false, 4352)] {
        for n in 1..=9usize {
            let seed = (n as u64) << 20 | c as u64 | (dynamic as u64) << 40;
            let x: Vec<f32> = (0..n * c).map(|i| prand(seed ^ 0x11, i)).collect();
            let w: Vec<f32> = (0..c * K).map(|i| prand(seed ^ 0x22, i) * 0.5).collect();
            let d: Option<Vec<f32>> = dynamic.then(|| (0..n * heads * K).map(|i| prand(seed ^ 0x33, i) * 0.5).collect());
            let slot0: Vec<f32> = (0..(K - 1) * STRIDE).map(|i| prand(seed ^ 0x44, i)).collect();
            let d_x = gpu.alloc::<f32>(x.len()).expect("alloc x");
            d_x.copy_from_host(&x).expect("h2d x");
            let d_w = gpu.alloc::<f32>(w.len()).expect("alloc w");
            d_w.copy_from_host(&w).expect("h2d w");
            let d_d = d.as_ref().map(|v| {
                let b = gpu.alloc::<f32>(v.len()).expect("alloc dyn");
                b.copy_from_host(v).expect("h2d dyn");
                b
            });
            let dptr = d_d.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            let sentinel = vec![f32::from_bits(0x7fc0_dead); HROWS * STRIDE];
            // with_hist: Some(history buffer) -> hist entry; None -> plain entry.
            let run = |with_hist: bool| -> (i32, Vec<f32>, Vec<f32>, Vec<f32>) {
                let d_s = gpu.alloc::<f32>(slot0.len()).expect("alloc state");
                d_s.copy_from_host(&slot0).expect("h2d state");
                let d_o = gpu.alloc::<f32>(n * c).expect("alloc out");
                d_o.copy_from_host(&vec![0f32; n * c]).expect("h2d out");
                let d_h = gpu.alloc::<f32>(HROWS * STRIDE).expect("alloc hist");
                d_h.copy_from_host(&sentinel).expect("h2d hist");
                let rc = unsafe {
                    if with_hist {
                        elementwise::laiath_inkling2_short_conv_hist_f32(
                            d_x.as_ptr(), d_w.as_ptr(), dptr, d_s.as_mut_ptr().add(off), STRIDE as i32,
                            d_o.as_mut_ptr(), n as i32, c as i32, heads as i32, K as i32, d_h.as_mut_ptr().add(off))
                    } else {
                        elementwise::laiath_inkling2_short_conv_f32(
                            d_x.as_ptr(), d_w.as_ptr(), dptr, d_s.as_mut_ptr().add(off), STRIDE as i32,
                            d_o.as_mut_ptr(), n as i32, c as i32, heads as i32, K as i32)
                    }
                };
                let (mut o, mut s, mut h) = (vec![0f32; n * c], vec![0f32; slot0.len()], vec![0f32; HROWS * STRIDE]);
                d_o.copy_to_host(&mut o).expect("d2h out");
                d_s.copy_to_host(&mut s).expect("d2h state");
                d_h.copy_to_host(&mut h).expect("d2h hist");
                (rc, o, s, h)
            };
            let tag = format!("{label} n={n}");
            let (rc_p, out_p, st_p, _) = run(false);
            let (rc_h, out_h, st_h, hist) = run(true);
            if n > 8 {
                assert_eq!(rc_p, 0, "{tag}: plain rc");
                assert_eq!(rc_h, -2, "{tag}: history with n_tokens > 8 must be refused");
                assert_eq!(bits(&st_h), bits(&slot0), "{tag}: refused call touched the state");
                assert_eq!(bits(&hist), bits(&sentinel), "{tag}: refused call touched the history");
                continue;
            }
            assert_eq!((rc_p, rc_h), (0, 0), "{tag}: rc");
            assert_eq!(bits(&out_h), bits(&out_p), "{tag}: out differs with history");
            assert_eq!(bits(&st_h), bits(&st_p), "{tag}: state differs with history");
            for r in 0..K - 1 + n {
                for col in 0..STRIDE {
                    let got = hist[r * STRIDE + col].to_bits();
                    let want = if col < off || col >= off + c {
                        sentinel[0].to_bits()
                    } else if r < K - 1 {
                        slot0[r * STRIDE + col].to_bits()
                    } else {
                        x[(r - (K - 1)) * c + (col - off)].to_bits()
                    };
                    assert_eq!(got, want, "{tag}: hist row {r} col {col}");
                }
            }
            // Rows past 3 + n untouched.
            assert!(hist[(K - 1 + n) * STRIDE..].iter().all(|v| v.to_bits() == sentinel[0].to_bits()), "{tag}: hist tail written");
            // The history holds the next state: state' = hist rows n..n+3 (window columns).
            for r in 0..K - 1 {
                for col in off..off + c {
                    assert_eq!(st_h[r * STRIDE + col].to_bits(), hist[(n + r) * STRIDE + col].to_bits(), "{tag}: state' row {r} vs hist");
                }
            }
        }
        println!("  short_conv_hist {label}: n 1..=8 hist == [state|x], out/state == plain; n=9 refused");
    }
    println!("*** PASS *** inkling2 short_conv history entry");
}

/// esimd_elementwise.cpp: `laiath_inkling2_message_gate_combine_f32` (S4 perf r2 K1, Inkling2 MessageGate
/// combine). Reference: `torch`-style `h - tanh(f) * h + tanh(g) * msg` in f64 on the host
/// (`max |err| <= 1e-5 * (|h| + |msg|) + 1e-6` per element, cosine >= 0.9999), and bitwise equality to the
/// six-launch chain it replaces (`logit_softcap` x2, `esimd_mul` x2, `scaled_add` +1 / -1). n = 512*2304 (full
/// chunks) and 4096+5 (scalar tail).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_message_gate_combine_vs_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    let prand = |seed: u64, i: usize| -> f32 {
        let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
    };
    for &n in &[512usize * 2304, 4101] {
        let v: Vec<Vec<f32>> = (0..4).map(|k| (0..n).map(|i| prand(77 + k, i)).collect()).collect();
        let d: Vec<_> = v.iter().map(|x| {
            let b = gpu.alloc::<f32>(n).unwrap();
            b.copy_from_host(x).unwrap();
            b
        }).collect();
        let out = gpu.alloc::<f32>(n).unwrap();
        let rc = unsafe {
            elementwise::laiath_inkling2_message_gate_combine_f32(
                d[0].as_ptr(), d[1].as_ptr(), d[2].as_ptr(), d[3].as_ptr(), out.as_mut_ptr(), n as i32)
        };
        assert_eq!(rc, 0);
        let mut got = vec![0f32; n];
        out.copy_to_host(&mut got).unwrap();
        // Reference.
        let (mut dot, mut ng, mut nw, mut worst) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..n {
            let (f, g, h, m) = (v[0][i] as f64, v[1][i] as f64, v[2][i] as f64, v[3][i] as f64);
            let want = h - f.tanh() * h + g.tanh() * m;
            let err = (got[i] as f64 - want).abs();
            let tol = 1e-5 * (h.abs() + m.abs()) + 1e-6;
            assert!(err <= tol, "n={n} i={i}: got {} want {want} err {err:e} tol {tol:e}", got[i]);
            worst = f64::max(worst, err);
            dot += got[i] as f64 * want;
            ng += (got[i] as f64).powi(2);
            nw += want * want;
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        assert!(cos >= 0.9999, "n={n}: cosine {cos}");
        // Bitwise vs the HEAD chain (gf / gg overwritten in place there).
        let gt = gpu.alloc::<f32>(n).unwrap();
        let cout = gpu.alloc::<f32>(n).unwrap();
        unsafe {
            assert_eq!(elementwise::laiath_esimd_logit_softcap(d[0].as_mut_ptr(), 1.0, n as i32), 0);
            assert_eq!(elementwise::laiath_esimd_logit_softcap(d[1].as_mut_ptr(), 1.0, n as i32), 0);
            assert_eq!(elementwise::laiath_esimd_mul(d[0].as_ptr(), d[2].as_ptr(), gt.as_mut_ptr(), n as i32), 0);
            assert_eq!(elementwise::laiath_esimd_mul(d[1].as_ptr(), d[3].as_ptr(), cout.as_mut_ptr(), n as i32), 0);
            assert_eq!(elementwise::laiath_scaled_add(cout.as_mut_ptr(), d[2].as_ptr(), 1.0, n as i32), 0);
            assert_eq!(elementwise::laiath_scaled_add(cout.as_mut_ptr(), gt.as_ptr(), -1.0, n as i32), 0);
        }
        let mut want = vec![0f32; n];
        cout.copy_to_host(&mut want).unwrap();
        let nd = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(nd, 0, "n={n}: fused differs from the chain in {nd} values");
        println!("  msggate n={n}: max|err| {worst:.3e} cos {cos:.8} chain diff 0");
    }
    println!("*** PASS *** inkling2 message-gate combine vs reference");
}

// ---------------------------------------------------------------------------
// PLE mix (sycl/ple_mix.cpp): laiath_ple_mix_f32, laiath_q4m_ple_mix_rows_f32,
// laiath_ple_mix_rows_snap_f32. Synthetic weights and inputs (q4m_snap_common), no model file.
// ---------------------------------------------------------------------------
#[path = "q4m_common/q4m_snap_common.rs"]
mod q4m_snap_common;
use q4m_snap_common as snc;

fn ple_f16_to_f32(b: u16) -> f64 {
    let sign = if b & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 10) & 0x1F) as i32;
    let m = (b & 0x3FF) as f64;
    if e == 0 { sign * m * 2f64.powi(-24) } else { sign * (1.0 + m / 1024.0) * 2f64.powi(e - 15) }
}

/// Host f64 reference of the ple_mix.cpp math (header comment): returns (hidden, state, gate).
#[allow(clippy::too_many_arguments)]
fn ple_host_ref(
    key: &[f32], val: &[f32], hid: &[f32], nk: &[f32], nq: &[f32], nc: &[f32], cw: &[u16], st0: &[f32],
    t_n: usize, s_n: usize, d: usize, k_n: usize, dil: usize, eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let c_n = s_n * d;
    let h_n = (k_n - 1) * dil;
    let mut x = vec![0f64; t_n * c_n];
    let mut gate = vec![0f64; t_n * s_n];
    for t in 0..t_n {
        for s in 0..s_n {
            let r = t * c_n + s * d;
            let (mut kk, mut qq, mut skq, mut vv) = (0f64, 0f64, 0f64, 0f64);
            for i in 0..d {
                let (k, q, v) = (key[r + i] as f64, hid[r + i] as f64, val[t * d + i] as f64);
                kk += k * k;
                qq += q * q;
                skq += (k * nk[s * d + i] as f64) * (q * nq[s * d + i] as f64);
                vv += v * v;
            }
            let rk = 1.0 / (kk / d as f64 + eps).sqrt();
            let rq = 1.0 / (qq / d as f64 + eps).sqrt();
            let sc = skq * rk * rq / (d as f64).sqrt();
            let ga = sc.signum() * sc.abs().sqrt() * if sc == 0.0 { 0.0 } else { 1.0 };
            let g = 1.0 / (1.0 + (-ga).exp());
            let rc = 1.0 / (g * g * vv / d as f64 + eps).sqrt();
            for i in 0..d {
                x[r + i] = g * val[t * d + i] as f64 * rc * nc[s * d + i] as f64;
            }
            gate[t * s_n + s] = g;
        }
    }
    let mut hidden = vec![0f64; t_n * c_n];
    for t in 0..t_n {
        for c in 0..c_n {
            let mut acc = 0f64;
            for k in 0..k_n {
                let tt = t as i64 - ((k_n - 1 - k) * dil) as i64;
                let xv = if tt >= 0 { x[tt as usize * c_n + c] } else { st0[c * h_n + (h_n as i64 + tt) as usize] as f64 };
                acc += ple_f16_to_f32(cw[c * k_n + k]) * xv;
            }
            let silu = acc / (1.0 + (-acc).exp());
            let s = c / d;
            let gv = gate[t * s_n + s] * val[t * d + c % d] as f64;
            hidden[t * c_n + c] = hid[t * c_n + c] as f64 + gv + silu;
        }
    }
    let mut state = vec![0f64; c_n * h_n];
    for c in 0..c_n {
        for j in 0..h_n {
            let src = t_n + j;
            state[c * h_n + j] = if src < h_n { st0[c * h_n + src] as f64 } else { x[(src - h_n) * c_n + c] };
        }
    }
    (hidden, state, gate)
}

fn ple_assert_close(what: &str, got: &[f32], want: &[f64], atol: f64, rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: len");
    let mut worst = 0f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (g as f64 - w).abs();
        assert!(g.is_finite() && err <= atol + rtol * w.abs(), "{what}[{i}]: got {g} want {w} |d|={err:e}");
        worst = worst.max(err);
    }
    println!("{what}: max |d| {worst:e} over {} elements (atol {atol:e} rtol {rtol:e})", got.len());
}

/// `laiath_ple_mix_f32` vs the host f64 reference, hidden / conv state / gate, T = 1 (decode) and T = 5 (prefill),
/// small synthetic S x D (not the model's), tolerance atol 2e-4 + rtol 2e-4 (f32 kernel vs f64 reference).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_ple_mix_f32_vs_reference() {
    use laiath_kernels::ple::laiath_ple_mix_f32;
    let gpu = GpuDevice::init().expect("GPU init");
    let (s_n, d, k_n, dil) = (3usize, 200usize, 4usize, 3usize);
    let (c_n, h_n) = (s_n * d, (k_n - 1) * dil);
    let eps = 1e-6f32;
    for (case, t_n) in [1usize, 5, 11].into_iter().enumerate() {
        let mut rng = snc::Rng::new(0x5E1F_0000 + case as u64);
        let key = rng.vec(t_n * c_n, 1.7);
        let val = rng.vec(t_n * d, 1.7);
        let hid = rng.vec(t_n * c_n, 1.7);
        let st0 = rng.vec(c_n * h_n, 1.7);
        let nk: Vec<f32> = (0..c_n).map(|_| 1.0 + rng.sym(0.5)).collect();
        let nq: Vec<f32> = (0..c_n).map(|_| 1.0 + rng.sym(0.5)).collect();
        let nc: Vec<f32> = (0..c_n).map(|_| 1.0 + rng.sym(0.5)).collect();
        let cw: Vec<u16> = (0..c_n * k_n)
            .map(|_| (13u16 << 10) | (rng.next() & 0x3FF) as u16 | if rng.unit() < 0.5 { 0x8000 } else { 0 })
            .collect();
        let (dk, dv, dh, dst) = (snc::up(&gpu, &key), snc::up(&gpu, &val), snc::up(&gpu, &hid), snc::up(&gpu, &st0));
        let (dnk, dnq, dnc, dcw) = (snc::up(&gpu, &nk), snc::up(&gpu, &nq), snc::up(&gpu, &nc), snc::up(&gpu, &cw));
        let dg = gpu.alloc::<f32>(t_n * s_n).expect("alloc gate");
        let rc = unsafe {
            laiath_ple_mix_f32(
                dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), dnk.as_ptr(), dnq.as_ptr(), dnc.as_ptr(), dcw.as_ptr(),
                dst.as_mut_ptr(), dg.as_mut_ptr(), t_n as i32, s_n as i32, d as i32, k_n as i32, dil as i32, eps)
        };
        assert_eq!(rc, 0, "laiath_ple_mix_f32 rc (T={t_n})");
        let (rh, rs, rg) = ple_host_ref(&key, &val, &hid, &nk, &nq, &nc, &cw, &st0, t_n, s_n, d, k_n, dil, eps as f64);
        ple_assert_close(&format!("T={t_n} hidden"), &snc::dn(&dh, t_n * c_n), &rh, 2e-4, 2e-4);
        ple_assert_close(&format!("T={t_n} state"), &snc::dn(&dst, c_n * h_n), &rs, 2e-4, 2e-4);
        ple_assert_close(&format!("T={t_n} gate"), &snc::dn(&dg, t_n * s_n), &rg, 2e-4, 2e-4);
        // Non-vacuous: the kernel changed the hidden stream and the state.
        assert!(snc::dn(&dh, t_n * c_n) != hid, "T={t_n}: hidden unchanged");
        assert!(snc::dn(&dst, c_n * h_n) != st0, "T={t_n}: state unchanged");
    }
}

/// `laiath_q4m_ple_mix_rows_f32` (session-major n x m rows, per-session conv state table) vs a per-row
/// `laiath_ple_mix_f32` (n_tokens = 1) loop per session. Bit-equal (the q4m_snap_common check). Includes m > 1 and
/// session counts 7 and 16 so the constant-index select chain of the state table runs past its first slots.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_ple_mix_rows_vs_per_row() {
    use laiath_kernels::ple::laiath_ple_mix_f32;
    let gpu = GpuDevice::init().expect("GPU init");
    let w = snc::ple_weights(&gpu);
    for (i, &(n, m)) in [(1usize, 1usize), (2, 3), (7, 5), (16, 2)].iter().enumerate() {
        let x = snc::ple_in(0x5E2_0000 + i as u64, n, m);
        // rows entry, null snapshot table
        let (dk, dv, dh) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
        let sts: Vec<_> = x.st0.iter().map(|v| snc::up(&gpu, v)).collect();
        let tab: Vec<u64> = sts.iter().map(snc::ptr).collect();
        let dg = gpu.alloc::<f32>(n * m * snc::PS).expect("alloc gate");
        let rc = unsafe {
            laiath_kernels::qwen4moe::laiath_q4m_ple_mix_rows_f32(
                dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
                &tab, dg.as_mut_ptr(), m as i32, snc::PS as i32, snc::PD as i32, snc::PK as i32, snc::PDIL as i32, snc::EPS)
        };
        assert_eq!(rc, 0, "laiath_q4m_ple_mix_rows_f32 rc n={n} m={m}");
        let got_h = snc::dn(&dh, n * m * snc::PC);
        // per-row oracle
        let dg1 = gpu.alloc::<f32>(m * snc::PS).expect("alloc gate1");
        for s in 0..n {
            let k = snc::up(&gpu, &x.key[s * m * snc::PC..(s + 1) * m * snc::PC]);
            let v = snc::up(&gpu, &x.val[s * m * snc::PD..(s + 1) * m * snc::PD]);
            let h = snc::up(&gpu, &x.hid[s * m * snc::PC..(s + 1) * m * snc::PC]);
            let st = snc::up(&gpu, &x.st0[s]);
            for t in 0..m {
                let rc = unsafe {
                    laiath_ple_mix_f32(
                        k.as_mut_ptr().add(t * snc::PC), v.as_ptr().add(t * snc::PD), h.as_mut_ptr().add(t * snc::PC),
                        w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(), st.as_mut_ptr(),
                        dg1.as_mut_ptr().add(t * snc::PS), 1, snc::PS as i32, snc::PD as i32, snc::PK as i32,
                        snc::PDIL as i32, snc::EPS)
                };
                assert_eq!(rc, 0, "laiath_ple_mix_f32 per-row rc");
            }
            snc::assert_bits(&format!("rows n={n} m={m} hidden s={s}"),
                &got_h[s * m * snc::PC..(s + 1) * m * snc::PC], &snc::dn(&h, m * snc::PC));
            snc::assert_bits(&format!("rows n={n} m={m} state s={s}"),
                &snc::dn(&sts[s], snc::PC * snc::PH), &snc::dn(&st, snc::PC * snc::PH));
            assert!(snc::dn(&sts[s], snc::PC * snc::PH) != x.st0[s], "rows n={n} m={m} s={s}: state unchanged");
        }
    }
}

/// `laiath_ple_mix_rows_snap_f32` (one session, T rows in three launches, conv state written to snap[t] after row
/// t) vs T per-row `laiath_ple_mix_f32` (n_tokens = 1) calls each followed by a copy of the conv state. Bit-equal for
/// hidden, final state and every snapshot slot; n_snap in 1..=PLE_MIX_SNAP_MAX.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_ple_mix_rows_snap_vs_per_row() {
    use laiath_kernels::ple::{laiath_ple_mix_f32, laiath_ple_mix_rows_snap_f32};
    let gpu = GpuDevice::init().expect("GPU init");
    let w = snc::ple_weights(&gpu);
    // (T rows, n_snap)
    for (i, &(t_n, n_snap)) in [(2usize, 1usize), (3, 2), (5, 4), (6, 4), (4, 1), (8, 7), (7, 6)].iter().enumerate() {
        let x = snc::ple_in(0x5E3_0000 + i as u64, 1, t_n);
        let (dk, dv, dh) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
        let st = snc::up(&gpu, &x.st0[0]);
        let slots: Vec<_> = (0..n_snap).map(|_| snc::up(&gpu, &snc::sent(snc::PC * snc::PH))).collect();
        let sp: Vec<*mut f32> = slots.iter().map(|b| b.as_mut_ptr()).collect();
        let dg = gpu.alloc::<f32>(t_n * snc::PS).expect("alloc gate");
        let rc = unsafe {
            laiath_ple_mix_rows_snap_f32(
                dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
                st.as_mut_ptr(), dg.as_mut_ptr(), t_n as i32, snc::PS as i32, snc::PD as i32, snc::PK as i32,
                snc::PDIL as i32, snc::EPS, &sp)
        };
        assert_eq!(rc, 0, "laiath_ple_mix_rows_snap_f32 rc T={t_n} snaps={n_snap}");
        // per-row oracle with a state copy after each row t < n_snap
        let (k, v, h) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
        let ost = snc::up(&gpu, &x.st0[0]);
        let dg1 = gpu.alloc::<f32>(t_n * snc::PS).expect("alloc gate1");
        let mut want_slots = vec![];
        for t in 0..t_n {
            let rc = unsafe {
                laiath_ple_mix_f32(
                    k.as_mut_ptr().add(t * snc::PC), v.as_ptr().add(t * snc::PD), h.as_mut_ptr().add(t * snc::PC),
                    w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(), ost.as_mut_ptr(),
                    dg1.as_mut_ptr().add(t * snc::PS), 1, snc::PS as i32, snc::PD as i32, snc::PK as i32,
                    snc::PDIL as i32, snc::EPS)
            };
            assert_eq!(rc, 0, "laiath_ple_mix_f32 per-row rc");
            if t < n_snap {
                want_slots.push(snc::dn(&ost, snc::PC * snc::PH));
            }
        }
        let tag = format!("snap T={t_n} snaps={n_snap}");
        snc::assert_bits(&format!("{tag} hidden"), &snc::dn(&dh, t_n * snc::PC), &snc::dn(&h, t_n * snc::PC));
        snc::assert_bits(&format!("{tag} final state"), &snc::dn(&st, snc::PC * snc::PH), &snc::dn(&ost, snc::PC * snc::PH));
        for (t, want) in want_slots.iter().enumerate() {
            snc::assert_bits(&format!("{tag} slot t={t}"), &snc::dn(&slots[t], snc::PC * snc::PH), want);
            assert!(want != &x.st0[0], "{tag} slot t={t}: equals the initial state");
        }
    }
}

/// KD3 (task 12-13-qwen4-dflash2-ptl, C-PLE8): the PTL iGPU `laiath_ple_mix_rows_snap_f32` (sycl/ple_mix.cpp, cap 7)
/// at every verify width n_tokens 1..=8 and every n_snap 0..=min(n_tokens - 1, 7) vs n_tokens per-row
/// `laiath_ple_mix_f32` (n_tokens = 1) calls, each followed by a copy of the conv state into slot t < n_snap.
/// Bit-equal: x over key, hidden, gate, final conv state, every slot. Each call is exactly 3 device submissions
/// (`submit_count`), a second call on fresh copies of the inputs is bit-equal to the first (run-to-run), and
/// n_snap 8 or n_snap > n_tokens - 1 returns -4. iGPU only: off the iGPU it prints `SKIP: not an integrated GPU`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn q4m_ple_snap_igpu_m8_vs_per_row() {
    use laiath_kernels::ple::{laiath_ple_mix_f32, laiath_ple_mix_rows_snap_f32, ple_mix_snap_max};
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU");
        return;
    }
    assert_eq!(ple_mix_snap_max(), 7, "iGPU snap cap");
    let w = snc::ple_weights(&gpu);
    let mut cases = 0usize;
    for t_n in 1usize..=8 {
        for n_snap in 0..=(t_n - 1).min(7) {
            let x = snc::ple_in(0x4B_D300 + (t_n * 16 + n_snap) as u64, 1, t_n);
            let tag = format!("igpu snap T={t_n} snaps={n_snap}");
            // One snap-entry call on fresh device copies: (x over key, hidden, gate, state, slots, submits).
            let run = || {
                let (dk, dv, dh) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
                let st = snc::up(&gpu, &x.st0[0]);
                let slots: Vec<_> = (0..n_snap).map(|_| snc::up(&gpu, &snc::sent(snc::PC * snc::PH))).collect();
                let sp: Vec<*mut f32> = slots.iter().map(|b| b.as_mut_ptr()).collect();
                let dg = snc::up(&gpu, &snc::sent(t_n * snc::PS));
                gpu.sync();
                let s0 = laiath_kernels::submit_count();
                let rc = unsafe {
                    laiath_ple_mix_rows_snap_f32(
                        dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(),
                        w.cw.as_ptr(), st.as_mut_ptr(), dg.as_mut_ptr(), t_n as i32, snc::PS as i32, snc::PD as i32,
                        snc::PK as i32, snc::PDIL as i32, snc::EPS, &sp)
                };
                let subs = laiath_kernels::submit_count() - s0;
                assert_eq!(rc, 0, "{tag}: rc");
                let sl: Vec<Vec<f32>> = slots.iter().map(|b| snc::dn(b, snc::PC * snc::PH)).collect();
                (snc::dn(&dk, t_n * snc::PC), snc::dn(&dh, t_n * snc::PC), snc::dn(&dg, t_n * snc::PS),
                 snc::dn(&st, snc::PC * snc::PH), sl, subs)
            };
            let (gk, gh, gg, gs, gsl, subs) = run();
            assert_eq!(subs, 3, "{tag}: device submissions per call");
            // Per-row oracle: T laiath_ple_mix_f32 calls (n_tokens = 1), a state copy after each row t < n_snap.
            let (k, v, h) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
            let ost = snc::up(&gpu, &x.st0[0]);
            let dg1 = snc::up(&gpu, &snc::sent(t_n * snc::PS));
            let mut want_slots = vec![];
            for t in 0..t_n {
                let rc = unsafe {
                    laiath_ple_mix_f32(
                        k.as_mut_ptr().add(t * snc::PC), v.as_ptr().add(t * snc::PD), h.as_mut_ptr().add(t * snc::PC),
                        w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(), ost.as_mut_ptr(),
                        dg1.as_mut_ptr().add(t * snc::PS), 1, snc::PS as i32, snc::PD as i32, snc::PK as i32,
                        snc::PDIL as i32, snc::EPS)
                };
                assert_eq!(rc, 0, "{tag}: per-row laiath_ple_mix_f32 rc");
                if t < n_snap {
                    want_slots.push(snc::dn(&ost, snc::PC * snc::PH));
                }
            }
            snc::assert_bits(&format!("{tag} x over key"), &gk, &snc::dn(&k, t_n * snc::PC));
            snc::assert_bits(&format!("{tag} hidden"), &gh, &snc::dn(&h, t_n * snc::PC));
            snc::assert_bits(&format!("{tag} gate"), &gg, &snc::dn(&dg1, t_n * snc::PS));
            snc::assert_bits(&format!("{tag} final state"), &gs, &snc::dn(&ost, snc::PC * snc::PH));
            assert_eq!(gsl.len(), n_snap, "{tag}: slot count");
            for (t, want) in want_slots.iter().enumerate() {
                snc::assert_bits(&format!("{tag} slot t={t}"), &gsl[t], want);
                assert!(want != &x.st0[0], "{tag} slot t={t}: equals the initial state (vacuous)");
            }
            assert!(gs != x.st0[0], "{tag}: final state unchanged (vacuous)");
            // Run-to-run: a second call on fresh copies of the same inputs is bit-equal to the first.
            let (rk, rh, rg, rs, rsl, rsubs) = run();
            assert_eq!(rsubs, 3, "{tag}: device submissions, second call");
            snc::assert_bits(&format!("{tag} r2r x"), &rk, &gk);
            snc::assert_bits(&format!("{tag} r2r hidden"), &rh, &gh);
            snc::assert_bits(&format!("{tag} r2r gate"), &rg, &gg);
            snc::assert_bits(&format!("{tag} r2r state"), &rs, &gs);
            for t in 0..n_snap {
                snc::assert_bits(&format!("{tag} r2r slot t={t}"), &rsl[t], &gsl[t]);
            }
            cases += 1;
        }
    }
    assert_eq!(cases, 36, "cases covered (sum of n_tokens over 1..=8)");
    // Bounds: 8 snapshots (over the cap) and n_snap > n_tokens - 1 are refused without launching.
    let x = snc::ple_in(0x4B_D3FF, 1, 8);
    let (dk, dv, dh) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
    let st = snc::up(&gpu, &x.st0[0]);
    let dg = gpu.alloc::<f32>(8 * snc::PS).expect("alloc gate");
    let slots: Vec<_> = (0..8).map(|_| snc::up(&gpu, &snc::sent(snc::PC * snc::PH))).collect();
    let sp: Vec<*mut f32> = slots.iter().map(|b| b.as_mut_ptr()).collect();
    for (t_n, n_snap) in [(8usize, 8usize), (3, 3), (1, 1)] {
        let s0 = laiath_kernels::submit_count();
        let rc = unsafe {
            laiath_ple_mix_rows_snap_f32(
                dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(),
                w.cw.as_ptr(), st.as_mut_ptr(), dg.as_mut_ptr(), t_n as i32, snc::PS as i32, snc::PD as i32,
                snc::PK as i32, snc::PDIL as i32, snc::EPS, &sp[..n_snap])
        };
        assert_eq!(rc, -4, "T={t_n} snaps={n_snap}: must be refused");
        assert_eq!(laiath_kernels::submit_count(), s0, "T={t_n} snaps={n_snap}: refused call submitted work");
    }
    println!("q4m_ple_snap_igpu_m8: {cases} cases bit-equal to the per-row path, 3 submits per call, r2r equal");
}

/// `laiath_q4m_ple_mix_rows_snap_f32` (the t64 constant-index select over the flat snapshot table, index s*4+t, 64
/// entries) at session counts that reach every select slot: (16, 5) hits flat index 15*4+3 = 63, (9, 4) puts the
/// rotated order across the midpoint. Forward and rotated order, hidden / every slot / final state bit-exact vs the
/// solo per-row oracle (q4m_snap_common::ple_snap_check).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q4m_ple_mix_rows_snap_n16_vs_per_row() {
    let gpu = GpuDevice::init().expect("GPU init");
    let w = snc::ple_weights(&gpu);
    for (i, &(n, m)) in [(16usize, 5usize), (16, 2), (9, 4)].iter().enumerate() {
        let x = snc::ple_in(0x5E4_0000 + i as u64, n, m);
        snc::ple_snap_check(&gpu, &w, &x, true);
        // Non-vacuous: every snapshot slot of every session was written (sentinel replaced) and differs from the
        // session's initial conv state; a never-written select slot would not.
        let fwd: Vec<usize> = (0..n).collect();
        let (rc, _hs, ss, _fs) = snc::ple_snap_call(&gpu, &w, &x, &fwd, true);
        assert_eq!(rc, 0, "laiath_q4m_ple_mix_rows_snap_f32 rc n={n} m={m}");
        for s in 0..n {
            assert_eq!(ss[s].len(), m - 1, "n={n} m={m} s={s}: slot count");
            for (t, slot) in ss[s].iter().enumerate() {
                assert!(slot != &x.st0[s], "n={n} m={m} s={s} t={t}: slot equals the initial state");
            }
        }
    }
}

// ===========================================================================
// Task 12-11 S2 KR-K1c (ragged DFlash2 verify on B70): the two R-row entries and the `_sess` entries at the raised
// per-session caps (n_s 6..8), each vs the solo entries per session, bitwise. Synthetic weights, no model file.
// The full fixtures (real GGUF weights, every R 1..=32, budgets) are tests/gpu_qwen4moe_df2b_test.rs.
// ===========================================================================

/// Xorshift stream in [-1, 1) for the KR-K1c reference tests.
struct Df2bRng(u64);
impl Df2bRng {
    fn sym(&mut self, s: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        s * (((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym(s)).collect()
    }
}
fn df2b_up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}
fn df2b_dn<T: Copy + Default>(b: &laiath_kernels::gpu::DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}
fn df2b_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()) {
        let n = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        panic!("{what}: {n} values differ bitwise, first [{i}] got {} want {}", got[i], want[i]);
    }
}

/// `laiath_ple_mix_rrow_f32` (KR-K1c R-row PLE, host tables) and `laiath_ple_mix_rows_snap_sess_f32` (pinned
/// tables) over sessions {8, 8, 2, 3} (R = 21) and 4 x 8 (R = 32): x, hidden, gate, every slot and every live state
/// bitwise equal to `laiath_ple_mix_rows_snap_f32` once per session with n_s - 1 (<= ple_mix_snap_max() = 7) snapshot
/// slots. Plus `laiath_ple_mix_f32_tb` == `laiath_ple_mix_f32` at T = 8 (hidden, state, gate) bitwise.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4m_df2b_ple_rrow_sess_vs_snap_per_session() {
    use laiath_kernels::gpu::HostBuffer;
    use laiath_kernels::ple::{
        laiath_ple_mix_f32, laiath_ple_mix_f32_tb, laiath_ple_mix_rows_snap_f32, laiath_ple_mix_rows_snap_sess_f32,
        laiath_ple_mix_rrow_f32, ple_mix_snap_max,
    };
    let gpu = GpuDevice::init().expect("GPU init");
    assert_eq!(ple_mix_snap_max(), 7);
    let w = snc::ple_weights(&gpu);
    let (c, h, s) = (snc::PC, snc::PC * snc::PH, snc::PS);
    let args = (snc::PS as i32, snc::PD as i32, snc::PK as i32, snc::PDIL as i32, snc::EPS);
    for (li, ns) in [vec![8usize, 8, 2, 3], vec![8; 4]].iter().enumerate() {
        let x = snc::ple_in(0x5E5_0000 + li as u64, ns.len(), 8);
        let r: usize = ns.iter().sum();
        let m = ns.len();
        let live0: Vec<f32> = x.st0.concat();
        // Reference: one solo snapshot call per session.
        let (k0, v0, h0) = (df2b_up(&gpu, &x.key[..r * c]), df2b_up(&gpu, &x.val[..r * snc::PD]), df2b_up(&gpu, &x.hid[..r * c]));
        let (g0, l0, sl0) = (df2b_up(&gpu, &vec![f32::NAN; r * s]), df2b_up(&gpu, &live0), df2b_up(&gpu, &vec![f32::NAN; r * h]));
        let mut r0 = 0;
        for (si, &n) in ns.iter().enumerate() {
            let snaps: Vec<*mut f32> = (0..n - 1).map(|t| unsafe { sl0.as_mut_ptr().add((r0 + t) * h) }).collect();
            let rc = unsafe {
                laiath_ple_mix_rows_snap_f32(
                    k0.as_mut_ptr().add(r0 * c), v0.as_ptr().add(r0 * snc::PD), h0.as_mut_ptr().add(r0 * c),
                    w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(), l0.as_mut_ptr().add(si * h),
                    g0.as_mut_ptr().add(r0 * s), n as i32, args.0, args.1, args.2, args.3, args.4, &snaps)
            };
            assert_eq!(rc, 0, "solo snap session {si} n={n}");
            r0 += n;
        }
        let want = [df2b_dn(&k0, r * c), df2b_dn(&h0, r * c), df2b_dn(&g0, r * s), df2b_dn(&l0, m * h), df2b_dn(&sl0, r * h)];
        for rrow in [true, false] {
            let (k1, h1) = (df2b_up(&gpu, &x.key[..r * c]), df2b_up(&gpu, &x.hid[..r * c]));
            let (g1, l1, sl1) = (df2b_up(&gpu, &vec![f32::NAN; r * s]), df2b_up(&gpu, &live0), df2b_up(&gpu, &vec![f32::NAN; r * h]));
            let (mut cin, mut cout) = (Vec::<*const f32>::new(), Vec::<*mut f32>::new());
            let mut r0 = 0;
            for (si, &n) in ns.iter().enumerate() {
                let live = unsafe { l1.as_mut_ptr().add(si * h) };
                for t in 0..n {
                    let slot = |rr: usize| unsafe { sl1.as_mut_ptr().add(rr * h) };
                    cin.push(if t == 0 { live as *const f32 } else { slot(r0 + t - 1) as *const f32 });
                    cout.push(if t + 1 < n { slot(r0 + t) } else { live });
                }
                r0 += n;
            }
            let ps = std::mem::size_of::<usize>();
            let tab = HostBuffer::new(2 * r * ps).expect("pinned table");
            unsafe {
                tab.write(0, std::slice::from_raw_parts(cin.as_ptr() as *const u8, r * ps));
                tab.write(r * ps, std::slice::from_raw_parts(cout.as_ptr() as *const u8, r * ps));
            }
            let rc = unsafe {
                if rrow {
                    laiath_ple_mix_rrow_f32(
                        k1.as_mut_ptr(), v0.as_ptr(), h1.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(),
                        w.cw.as_ptr(), cin.as_ptr(), cout.as_ptr(), g1.as_mut_ptr(), r as i32, args.0, args.1, args.2,
                        args.3, args.4)
                } else {
                    laiath_ple_mix_rows_snap_sess_f32(
                        k1.as_mut_ptr(), v0.as_ptr(), h1.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(),
                        w.cw.as_ptr(), tab.as_ptr() as *const *const f32, tab.as_ptr().add(r * ps) as *const *mut f32,
                        g1.as_mut_ptr(), r as i32, args.0, args.1, args.2, args.3, args.4)
                }
            };
            let tag = format!("{} ns={ns:?}", if rrow { "ple_mix_rrow" } else { "ple_mix_rows_snap_sess" });
            assert_eq!(rc, 0, "{tag}: rc");
            let got = [df2b_dn(&k1, r * c), df2b_dn(&h1, r * c), df2b_dn(&g1, r * s), df2b_dn(&l1, m * h), df2b_dn(&sl1, r * h)];
            for (i, what) in ["x", "hidden", "gate", "live states", "slots"].iter().enumerate() {
                df2b_bits(&format!("{tag} {what}"), &got[i], &want[i]);
            }
            assert!(got[1] != x.hid[..r * c], "{tag}: hidden unchanged");
            println!("DF2B-REF {tag}: bitwise == solo snap per session");
        }
    }
    // laiath_ple_mix_f32_tb == laiath_ple_mix_f32 (T = 8, one session).
    let x = snc::ple_in(0x5E5_0100, 1, 8);
    let mut outs = vec![];
    for tb in [false, true] {
        let (k, v, hh) = (df2b_up(&gpu, &x.key), df2b_up(&gpu, &x.val), df2b_up(&gpu, &x.hid));
        let (st, g) = (df2b_up(&gpu, &x.st0[0]), df2b_up(&gpu, &vec![0f32; 8 * s]));
        let rc = unsafe {
            let f = if tb { laiath_ple_mix_f32_tb } else { laiath_ple_mix_f32 };
            f(k.as_mut_ptr(), v.as_ptr(), hh.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
              st.as_mut_ptr(), g.as_mut_ptr(), 8, args.0, args.1, args.2, args.3, args.4)
        };
        assert_eq!(rc, 0, "ple_mix_f32 tb={tb} rc");
        outs.push([df2b_dn(&hh, 8 * c), df2b_dn(&st, h), df2b_dn(&g, 8 * s)]);
    }
    for (i, what) in ["hidden", "state", "gate"].iter().enumerate() {
        df2b_bits(&format!("ple_mix_f32_tb vs ple_mix_f32 T=8 {what}"), &outs[1][i], &outs[0][i]);
    }
    println!("*** PASS test_q4m_df2b_ple_rrow_sess_vs_snap_per_session ***");
}

/// `laiath_qwen4moe_hc_mix_rrow_q8` (KR-K1c R-row hc mix) on synthetic Q8_0 SOA weights (hc 4, hidden 2048, low_rank
/// 256), R in {1, 8, 21, 32}, modes INIT / COMBINE / NORM_ONLY with inject and COMBINE without: mixed, res and inj_out
/// of every row bitwise equal to `laiath_qwen4moe_hc_mix_decode_q8` (m = 1) on that row.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qwen4moe_hc_mix_rrow_q8_vs_decode_q8() {
    use laiath_kernels::hc_mix::{HC_MODE_COMBINE, HC_MODE_INIT, HC_MODE_NORM_ONLY};
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_hc_mix_decode_q8, laiath_qwen4moe_hc_mix_rrow_q8, HC_MIX_DECODE_SCRATCH, HC_MIX_RROW_ROWS_MAX,
    };
    const HC: usize = 4;
    const HIDDEN: usize = 2048;
    const LR: usize = 256;
    const WIDE: usize = HC * HIDDEN;
    const RM: usize = HC_MIX_RROW_ROWS_MAX;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2bRng(0xD2B_C0DE_0001);
    let q8 = |rows: usize, cols: usize, rng: &mut Df2bRng| {
        let d: Vec<u16> = (0..rows * cols / 32).map(|_| half::f16::from_f32(0.004 + 0.004 * rng.sym(1.0).abs()).to_bits()).collect();
        let q: Vec<i8> = (0..rows * cols).map(|_| rng.sym(127.0) as i8).collect();
        (df2b_up(&gpu, &d), df2b_up(&gpu, &q))
    };
    let (dd, dq) = q8(LR, WIDE, &mut rng);
    let (ud, uq) = q8(WIDE, LR, &mut rng);
    let (id, iq) = q8(HC, WIDE, &mut rng);
    let gamma = df2b_up(&gpu, &(0..WIDE).map(|_| 1.0 + rng.sym(0.3)).collect::<Vec<_>>());
    let res0: Vec<f32> = (0..RM * WIDE).map(|i| rng.sym(1.0) * (0.5 + (i / WIDE % 5) as f32 * 0.4)).collect();
    let bo = df2b_up(&gpu, &rng.vec(RM * HIDDEN, 0.5));
    let ip = df2b_up(&gpu, &rng.vec(RM * HC, 2.0));
    let (res, sc, mixed, inj) = (df2b_up(&gpu, &res0), df2b_up(&gpu, &vec![0f32; RM * HC_MIX_DECODE_SCRATCH]),
                                 df2b_up(&gpu, &vec![f32::NAN; RM * HIDDEN]), df2b_up(&gpu, &vec![f32::NAN; RM * HC]));
    let (r_res, r_sc, r_mx, r_inj) = (df2b_up(&gpu, &vec![0f32; WIDE]), df2b_up(&gpu, &vec![0f32; HC_MIX_DECODE_SCRATCH]),
                                      df2b_up(&gpu, &vec![0f32; HIDDEN]), df2b_up(&gpu, &vec![0f32; HC]));
    let eps = 1e-6f32;
    // Residency probe: the kernel returns -5 (no launch) when its persistent grid cannot be co-resident on this device
    // (sycl/dgpu_esimd_qwen4moe_hc_mix_rrow.cpp, return codes), e.g. an iGPU with few Xe cores. Any other rc fails.
    let rc = unsafe {
        laiath_qwen4moe_hc_mix_rrow_q8(
            HC_MODE_NORM_ONLY, 1, res.as_mut_ptr(), std::ptr::null(), ip.as_ptr(), gamma.as_ptr(), std::ptr::null(),
            std::ptr::null(), dd.as_ptr(), dq.as_ptr(), ud.as_ptr(), uq.as_ptr(), sc.as_mut_ptr(), mixed.as_mut_ptr(),
            std::ptr::null_mut(), HC as i32, HIDDEN as i32, LR as i32, eps)
    };
    if rc == -5 {
        println!("SKIP: hc_mix_rrow_q8 returned -5: its persistent grid cannot be co-resident on this device");
        return;
    }
    assert_eq!(rc, 0, "hc_mix_rrow residency probe rc");
    gpu.sync();
    for (mode, inject) in [(HC_MODE_INIT, true), (HC_MODE_COMBINE, true), (HC_MODE_NORM_ONLY, true), (HC_MODE_COMBINE, false)] {
        let (wid, wiq) = if inject { (id.as_ptr(), iq.as_ptr()) } else { (std::ptr::null(), std::ptr::null()) };
        let refs: Vec<[Vec<f32>; 3]> = (0..RM)
            .map(|t| {
                r_res.copy_from_host(&res0[t * WIDE..(t + 1) * WIDE]).unwrap();
                r_inj.copy_from_host(&[f32::NAN; HC]).unwrap();
                let rc = unsafe {
                    let b = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bo.as_ptr().add(t * HIDDEN) };
                    laiath_qwen4moe_hc_mix_decode_q8(
                        mode, r_res.as_mut_ptr(), b, ip.as_ptr().add(t * HC), gamma.as_ptr(), wid, wiq, dd.as_ptr(),
                        dq.as_ptr(), ud.as_ptr(), uq.as_ptr(), r_sc.as_mut_ptr(), r_mx.as_mut_ptr(),
                        if inject { r_inj.as_mut_ptr() } else { std::ptr::null_mut() }, HC as i32, HIDDEN as i32,
                        LR as i32, eps)
                };
                assert_eq!(rc, 0, "decode_q8 mode {mode} row {t}");
                gpu.sync();
                [df2b_dn(&r_mx, HIDDEN), df2b_dn(&r_res, WIDE), df2b_dn(&r_inj, HC)]
            })
            .collect();
        for r in [1usize, 8, 21, RM] {
            res.copy_from_host(&res0).unwrap();
            mixed.copy_from_host(&vec![f32::NAN; RM * HIDDEN]).unwrap();
            let rc = unsafe {
                laiath_qwen4moe_hc_mix_rrow_q8(
                    mode, r as i32, res.as_mut_ptr(), if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bo.as_ptr() },
                    ip.as_ptr(), gamma.as_ptr(), wid, wiq, dd.as_ptr(), dq.as_ptr(), ud.as_ptr(), uq.as_ptr(),
                    sc.as_mut_ptr(), mixed.as_mut_ptr(), if inject { inj.as_mut_ptr() } else { std::ptr::null_mut() },
                    HC as i32, HIDDEN as i32, LR as i32, eps)
            };
            assert_eq!(rc, 0, "hc_mix_rrow mode {mode} inject {inject} R={r}: rc");
            gpu.sync();
            let (mx, rs, io) = (df2b_dn(&mixed, RM * HIDDEN), df2b_dn(&res, RM * WIDE), df2b_dn(&inj, RM * HC));
            for t in 0..r {
                let tag = format!("hc_mix_rrow mode {mode} inject {inject} R={r} row {t}");
                df2b_bits(&format!("{tag} mixed"), &mx[t * HIDDEN..(t + 1) * HIDDEN], &refs[t][0]);
                df2b_bits(&format!("{tag} res"), &rs[t * WIDE..(t + 1) * WIDE], &refs[t][1]);
                if inject {
                    df2b_bits(&format!("{tag} inj_out"), &io[t * HC..(t + 1) * HC], &refs[t][2]);
                }
            }
            assert!(mx[r * HIDDEN..].iter().all(|v| v.is_nan()), "R={r}: mixed written past row R");
        }
        println!("DF2B-REF hc_mix_rrow mode {mode} inject {inject}: R 1/8/21/32 bitwise == decode_q8 per row");
    }
    println!("*** PASS test_qwen4moe_hc_mix_rrow_q8_vs_decode_q8 ***");
}

/// `laiath_qwen4moe_gdn_core1_rows_lazy_sess` at the raised cap (sessions {8, 6, 3}: rows per session up to 8, an
/// append and a flip) vs `laiath_qwen4moe_gdn_core1_rows_lazy` per session (out rows, conv_out of every row, final
/// state, both logs, base state) bitwise. Synthetic weights (the GH_ shape).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qwen4moe_gdn_core1_rows_lazy_sess_ns8_vs_solo() {
    use laiath_kernels::gpu::HostBuffer;
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_gdn_core1_rows_lazy, GDN_CORE_DECODE_SCRATCH, GDN_LAZY_LOG_ROW, GDN_LAZY_LOG_ROWS,
    };
    use laiath_kernels::qwen4moe_batch_gdn::{laiath_qwen4moe_gdn_core1_rows_lazy_sess, GDN_CORE_SESS_ROWS_PER_SESS_MAX};
    const MM: usize = GDN_CORE_SESS_ROWS_PER_SESS_MAX;
    assert_eq!(MM, 8);
    let (no, np) = GDN_CORE_DECODE_SCRATCH;
    let (sb, cb, lb, lr) = (GH_NV * GH_SK * GH_SK, GH_QKV * 3, GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS, GDN_LAZY_LOG_ROW);
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2bRng(0xD2B_6D1C_0008);
    let cw = df2b_up(&gpu, &rng.vec(GH_QKV * 4, 0.5));
    let sa = df2b_up(&gpu, &(0..GH_NV).map(|_| -0.1 - rng.sym(1.0).abs() * 2.0).collect::<Vec<_>>());
    let dt = df2b_up(&gpu, &rng.vec(GH_NV, 1.0));
    let sn = df2b_up(&gpu, &(0..GH_SK).map(|_| 1.0 + rng.sym(0.2)).collect::<Vec<_>>());
    let scv: Vec<u16> = (0..GH_HID * GH_VD / 32).map(|_| half::f16::from_f32(2.0e-3 + 2.0e-3 * rng.sym(1.0).abs()).to_bits()).collect();
    let sc = df2b_up(&gpu, &scv);
    let va = df2b_up(&gpu, &(0..GH_HID * GH_VD).map(|_| rng.sym(127.0) as i8).collect::<Vec<_>>());
    // (n rows, n_rep pending log rows): 8 + 0 appends, 6 + 3 flips, 3 + 2 appends.
    let sess = [(8usize, 0usize), (6, 3), (3, 2)];
    let rows: usize = sess.iter().map(|s| s.0).sum();
    let xin = [rng.vec(rows * GH_QKV, 1.0), rng.vec(rows * GH_NV, 2.0), rng.vec(rows * GH_NV, 2.0), rng.vec(rows * GH_VD, 2.0)];
    let inits: Vec<[Vec<f32>; 4]> = sess.iter().map(|_| {
        let mut log0 = vec![0f32; lb];
        for row in 0..GDN_LAZY_LOG_ROWS {
            let l = &mut log0[row * lr..(row + 1) * lr];
            for v in l[..GH_NQK * GH_SK].iter_mut() { *v = rng.sym(0.15); }
            for v in l[GH_NQK * GH_SK..GH_NQK * GH_SK + GH_VD].iter_mut() { *v = rng.sym(1.0); }
            for hh in 0..GH_NV {
                l[GH_NQK * GH_SK + GH_VD + 2 * hh] = 0.8 + 0.2 * rng.sym(1.0);
                l[GH_NQK * GH_SK + GH_VD + 2 * hh + 1] = 0.5 + 0.5 * rng.sym(1.0);
            }
        }
        [rng.vec(sb, 0.05), log0, rng.vec(lb, 7.0), rng.vec(cb, 1.0)]
    }).collect();
    let flip = |n: usize, nrep: usize| nrep + n > GDN_LAZY_LOG_ROWS;
    // Per path: per session (base, fin, log0, log1, conv, co[MM]) + shared outs.
    struct St { base: laiath_kernels::gpu::DeviceBuffer<f32>, fin: laiath_kernels::gpu::DeviceBuffer<f32>,
                log: [laiath_kernels::gpu::DeviceBuffer<f32>; 2], conv: laiath_kernels::gpu::DeviceBuffer<f32>,
                co: Vec<laiath_kernels::gpu::DeviceBuffer<f32>> }
    let mk = || -> Vec<St> {
        inits.iter().zip(&sess).map(|(i, &(n, _))| St {
            base: df2b_up(&gpu, &i[0]), fin: df2b_up(&gpu, &vec![f32::NAN; sb]),
            log: [df2b_up(&gpu, &i[1]), df2b_up(&gpu, &i[2])], conv: df2b_up(&gpu, &i[3]),
            co: (0..n).map(|_| df2b_up(&gpu, &vec![f32::NAN; cb])).collect(),
        }).collect()
    };
    let dx: Vec<_> = xin.iter().map(|v| df2b_up(&gpu, v)).collect();
    let mut res = vec![];
    for batched in [false, true] {
        let st = mk();
        let (out, o, part) = (df2b_up(&gpu, &vec![f32::NAN; rows * GH_HID]), df2b_up(&gpu, &vec![f32::NAN; rows * no]),
                              df2b_up(&gpu, &vec![f32::NAN; rows * np]));
        if batched {
            let (mut ci, mut co, mut tb, mut tf, mut tr, mut tw) = (vec![], vec![], vec![], vec![], vec![], vec![]);
            let (mut nr, mut off, mut wb, mut r0) = (vec![], vec![], vec![], vec![0i32]);
            for (s, &(n, nrep)) in st.iter().zip(&sess) {
                for t in 0..n {
                    ci.push(if t == 0 { s.conv.as_ptr() as u64 } else { s.co[t - 1].as_ptr() as u64 });
                    co.push(s.co[t].as_ptr() as u64);
                }
                let fl = flip(n, nrep);
                tb.push(s.base.as_ptr() as u64);
                tf.push(s.fin.as_ptr() as u64);
                tr.push(s.log[0].as_ptr() as u64);
                tw.push(s.log[fl as usize].as_ptr() as u64);
                nr.push(nrep as i32);
                off.push(if fl { 0 } else { nrep as i32 });
                wb.push(fl as i32);
                r0.push(r0.last().unwrap() + n as i32);
            }
            let pin = |b: &[u8]| { let hb = HostBuffer::new(b.len().max(8)).unwrap(); unsafe { hb.write(0, b) }; hb };
            let u64b = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let i32b = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let t = [pin(&u64b(&ci)), pin(&u64b(&co)), pin(&u64b(&tb)), pin(&u64b(&tf)), pin(&u64b(&tr)), pin(&u64b(&tw)),
                     pin(&i32b(&nr)), pin(&i32b(&off)), pin(&i32b(&wb)), pin(&i32b(&r0))];
            let rc = unsafe {
                laiath_qwen4moe_gdn_core1_rows_lazy_sess(
                    dx[0].as_ptr(), dx[1].as_ptr(), dx[2].as_ptr(), dx[3].as_ptr(), t[0].as_ptr() as _, t[1].as_ptr() as _,
                    t[2].as_ptr() as _, t[3].as_ptr() as _, t[4].as_ptr() as _, t[5].as_ptr() as _, t[6].as_ptr() as _,
                    t[7].as_ptr() as _, t[8].as_ptr() as _, t[9].as_ptr() as _, sess.len() as i32, cw.as_ptr(),
                    sa.as_ptr(), dt.as_ptr(), sn.as_ptr(), sc.as_ptr(), va.as_ptr(), out.as_mut_ptr(), o.as_mut_ptr(),
                    part.as_mut_ptr(), rows as i32, GH_NQK as i32, GH_NV as i32, GH_SK as i32, GH_HID as i32)
            };
            assert_eq!(rc, 0, "gdn_core1_rows_lazy_sess rc");
            gpu.sync();
        } else {
            let mut r0 = 0usize;
            for (s, &(n, nrep)) in st.iter().zip(&sess) {
                let (mut ci, mut co) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
                for t in 0..n {
                    ci[t] = if t == 0 { s.conv.as_ptr() } else { s.co[t - 1].as_ptr() };
                    co[t] = s.co[t].as_mut_ptr();
                }
                let fl = flip(n, nrep);
                let rc = unsafe {
                    laiath_qwen4moe_gdn_core1_rows_lazy(
                        dx[0].as_ptr().add(r0 * GH_QKV), dx[1].as_ptr().add(r0 * GH_NV), dx[2].as_ptr().add(r0 * GH_NV),
                        dx[3].as_ptr().add(r0 * GH_VD), ci.as_ptr(), co.as_ptr(), s.base.as_mut_ptr(), s.fin.as_mut_ptr(),
                        s.log[0].as_ptr(), s.log[fl as usize].as_mut_ptr(), nrep as i32, if fl { 0 } else { nrep as i32 },
                        fl as i32, cw.as_ptr(), sa.as_ptr(), dt.as_ptr(), sn.as_ptr(), sc.as_ptr(), va.as_ptr(),
                        out.as_mut_ptr().add(r0 * GH_HID), o.as_mut_ptr().add(r0 * no), part.as_mut_ptr().add(r0 * np),
                        n as i32, GH_NQK as i32, GH_NV as i32, GH_SK as i32, GH_HID as i32)
                };
                assert_eq!(rc, 0, "solo gdn_core1_rows_lazy n={n} n_rep={nrep}");
                r0 += n;
            }
            gpu.sync();
        }
        let mut all = vec![df2b_dn(&out, rows * GH_HID), df2b_dn(&o, rows * no), df2b_dn(&part, rows * np)];
        for s in &st {
            all.extend([df2b_dn(&s.base, sb), df2b_dn(&s.fin, sb), df2b_dn(&s.log[0], lb), df2b_dn(&s.log[1], lb)]);
            all.extend(s.co.iter().map(|b| df2b_dn(b, cb)));
        }
        res.push(all);
    }
    assert_eq!(res[0].len(), res[1].len());
    for (i, (a, b)) in res[1].iter().zip(&res[0]).enumerate() {
        df2b_bits(&format!("gdn_core1_rows_lazy_sess ns8 buffer {i}"), a, b);
    }
    assert!(res[1][0].iter().all(|v| v.is_finite()), "non-finite out rows");
    println!("*** PASS test_qwen4moe_gdn_core1_rows_lazy_sess_ns8_vs_solo ({} buffers bitwise) ***", res[0].len());
}

/// `laiath_qwen4moe_idx_attn_mrow2_sess` at the raised cap (sessions {8, 7, 1} at positions 70, 129, 300, each on
/// its own shuffled pages of one synthetic pool) vs the solo `laiath_qwen4moe_idx_attn_mrow2` per session in the
/// engine's <= 5-row chunks: out rows and the whole index pool bitwise. Synthetic bf16 indexer weights and pools.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qwen4moe_idx_attn_mrow2_sess_ns8_vs_solo_chunks() {
    use laiath_kernels::qwen4moe::{idx_attn_mrow_ld_s, idx_attn_mrow_scratch, IDX_ATTN_MROW_MAX};
    use laiath_kernels::qwen4moe_batch_attn::{
        idx_attn_mrow2_sess_ld_s, idx_attn_mrow2_sess_scratch, laiath_qwen4moe_idx_attn_mrow2_sess, BATCH_ATTN_SESS_ROWS_MAX,
    };
    use laiath_kernels::qwen4moe_idx_attn_mrow2::{laiath_qwen4moe_idx_attn_mrow2, IDX_MROW2_RPT, IDX_MROW2_SPLIT};
    const HIDDEN: usize = 2048;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const KVS: usize = NKV * HD;
    const PAGE: usize = 64;
    const QD: usize = 512;
    const KD: usize = 128;
    const IDX_ROW: usize = 256;
    const OUT_ROW: usize = NH * HD;
    const MAX_CTX: usize = 1024;
    assert_eq!(BATCH_ATTN_SESS_ROWS_MAX, 8);
    let bf = |v: f32| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2bRng(0xD2B_1D7A_0008);
    let iq = df2b_up(&gpu, &(0..QD * HIDDEN).map(|_| bf(rng.sym(0.05))).collect::<Vec<_>>());
    let ik = df2b_up(&gpu, &(0..KD * HIDDEN).map(|_| bf(rng.sym(0.05))).collect::<Vec<_>>());
    let qn = df2b_up(&gpu, &(0..KD).map(|_| 1.0 + rng.sym(0.2)).collect::<Vec<_>>());
    let kn = df2b_up(&gpu, &(0..KD).map(|_| 1.0 + rng.sym(0.2)).collect::<Vec<_>>());
    let sess = [(8usize, 70usize), (7, 129), (1, 300)];
    let nbs: Vec<usize> = sess.iter().map(|&(_, p)| (p + 8).div_ceil(PAGE)).collect();
    let np: usize = nbs.iter().sum();
    let mut pages: Vec<i32> = (0..np as i32).collect();
    pages.reverse();
    pages.rotate_left(2);
    let pool_rows = np * PAGE;
    let (mut bts, mut off) = (vec![], 0);
    for &nb in &nbs {
        bts.push(df2b_up(&gpu, &pages[off..off + nb]));
        off += nb;
    }
    let hist: Vec<u16> = (0..pool_rows * IDX_ROW).map(|_| bf(rng.sym(1.0))).collect();
    let kp = df2b_up(&gpu, &(0..pool_rows * KVS).map(|_| bf(rng.sym(1.0))).collect::<Vec<_>>());
    let vp = df2b_up(&gpu, &(0..pool_rows * KVS).map(|_| bf(rng.sym(1.0))).collect::<Vec<_>>());
    let rows: usize = sess.iter().map(|s| s.0).sum();
    let x = df2b_up(&gpu, &rng.vec(rows * HIDDEN, 1.0));
    let fq = df2b_up(&gpu, &rng.vec(rows * OUT_ROW, 3.0));
    let scale = 1.0 / (HD as f32).sqrt();
    // Solo: mrow2 per session in ceil(n / 5) chunks (qwen4moe_attn.rs verify).
    let (sf, su) = idx_attn_mrow_scratch(MAX_CTX);
    let (scr, ctr) = (gpu.alloc::<f32>(sf).unwrap(), df2b_up(&gpu, &vec![0u32; su]));
    let (pool_a, out_a) = (df2b_up(&gpu, &hist), df2b_up(&gpu, &vec![f32::NAN; rows * OUT_ROW]));
    let mut r0 = 0;
    for (si, &(n, pos0)) in sess.iter().enumerate() {
        let n_ch = n.div_ceil(IDX_ATTN_MROW_MAX);
        let mut t0 = 0;
        for ci in 0..n_ch {
            let mc = n / n_ch + usize::from(ci < n % n_ch);
            let rr = r0 + t0;
            let rc = unsafe {
                laiath_qwen4moe_idx_attn_mrow2(
                    mc as i32, x.as_ptr().add(rr * HIDDEN), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(),
                    pool_a.as_mut_ptr(), bts[si].as_ptr(), 0, nbs[si] as i32, PAGE as i32, fq.as_ptr().add(rr * OUT_ROW),
                    kp.as_ptr(), vp.as_ptr(), KVS as i32, pool_rows as i32, (pos0 + t0) as i32, 512, NH as i32,
                    NKV as i32, HIDDEN as i32, 64, 1.0e7, 1e-6, scale, out_a.as_mut_ptr().add(rr * OUT_ROW),
                    scr.as_mut_ptr(), idx_attn_mrow_ld_s(MAX_CTX) as i32, ctr.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT)
            };
            assert_eq!(rc, 0, "solo mrow2 session {si} chunk {ci} rows {mc}");
            t0 += mc;
        }
        r0 += n;
    }
    gpu.sync();
    // Batched: one _sess call.
    let (mut row_sess, mut row_pos, mut s_r0) = (vec![], vec![], vec![0i32]);
    for (k, &(n, pos0)) in sess.iter().enumerate() {
        for t in 0..n {
            row_sess.push(k as i32);
            row_pos.push((pos0 + t) as i32);
        }
        s_r0.push(row_pos.len() as i32);
    }
    let d_bts = df2b_up(&gpu, &bts.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>());
    let d_nbs = df2b_up(&gpu, &nbs.iter().map(|&v| v as i32).collect::<Vec<_>>());
    let (d_rs, d_rp, d_r0) = (df2b_up(&gpu, &row_sess), df2b_up(&gpu, &row_pos), df2b_up(&gpu, &s_r0));
    let (bf_n, bu) = idx_attn_mrow2_sess_scratch(MAX_CTX, rows);
    let (scr_b, ctr_b) = (gpu.alloc::<f32>(bf_n).unwrap(), df2b_up(&gpu, &vec![0u32; bu]));
    let (pool_b, out_b) = (df2b_up(&gpu, &hist), df2b_up(&gpu, &vec![f32::NAN; rows * OUT_ROW]));
    let rc = unsafe {
        laiath_qwen4moe_idx_attn_mrow2_sess(
            rows as i32, x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool_b.as_mut_ptr(),
            d_bts.as_ptr() as *const *const i32, d_nbs.as_ptr(), d_rs.as_ptr(), d_rp.as_ptr(), d_r0.as_ptr(),
            sess.len() as i32, 0, PAGE as i32, fq.as_ptr(), kp.as_ptr(), vp.as_ptr(), KVS as i32, pool_rows as i32, 512,
            NH as i32, NKV as i32, HIDDEN as i32, 64, 1.0e7, 1e-6, scale, out_b.as_mut_ptr(), scr_b.as_mut_ptr(),
            idx_attn_mrow2_sess_ld_s(MAX_CTX) as i32, ctr_b.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT)
    };
    assert_eq!(rc, 0, "idx_attn_mrow2_sess rc");
    gpu.sync();
    let (oa, ob) = (df2b_dn(&out_a, rows * OUT_ROW), df2b_dn(&out_b, rows * OUT_ROW));
    assert!(oa.iter().all(|v| v.is_finite()) && oa.iter().any(|v| *v != 0.0), "solo out degenerate");
    df2b_bits("idx_attn_mrow2_sess ns8 out", &ob, &oa);
    assert!(df2b_dn(&pool_b, pool_rows * IDX_ROW) == df2b_dn(&pool_a, pool_rows * IDX_ROW), "index pool differs");
    println!("*** PASS test_qwen4moe_idx_attn_mrow2_sess_ns8_vs_solo_chunks (sessions {sess:?}) ***");
}

// ===========================================================================
// Task 12-11 (Qwen4-35B-A3B DFlash2) kernel items K1 / K2 / K5 (plan.md sec. 9).
// ===========================================================================

/// Deterministic xorshift64* stream in [-1, 1).
struct Df2Rng(u64);
impl Df2Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn df2_f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
}

fn df2_bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

const DF2_NH: usize = 16;
const DF2_NKV: usize = 2;
const DF2_HD: usize = 128;
const DF2_T: usize = 8;
const DF2_WIN: usize = 2048;

/// One DFlash2 draft-attention session: `ctx_len` prefix positions, the
/// window start passed to the kernel and the cache base (cache row c holds
/// position cache_base + c).
struct Df2AttnSess {
    ctx_len: usize,
    win_start: usize,
    cache_base: usize,
    cap: usize,
    k_ctx: Vec<u16>, // [NKV, cap, HD]
    v_ctx: Vec<u16>,
    q: Vec<u16>,     // [NH, T, HD]
    k_blk: Vec<u16>, // [NKV, T, HD]
    v_blk: Vec<u16>,
}

/// Inputs with a shared direction `u` in every q row and a boosted copy of it
/// in the 8 oldest window keys, so a key wrongly kept or dropped at the
/// per-row 2048 window edge moves the output well past the bf16 tolerance.
fn df2_attn_sess(seed: u64, ctx_len: usize, win_start: usize, cache_base: usize) -> Df2AttnSess {
    let mut rng = Df2Rng(seed | 1);
    let cap = ctx_len - cache_base + 16;
    let u: Vec<f32> = (0..DF2_HD).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
    let mut k_ctx = vec![0u16; DF2_NKV * cap * DF2_HD];
    let mut v_ctx = vec![0u16; DF2_NKV * cap * DF2_HD];
    let edge_lo = ctx_len.saturating_sub(DF2_WIN - 1);
    for h in 0..DF2_NKV {
        for c in 0..cap {
            let pos = cache_base + c;
            let boost = if pos >= edge_lo && pos < edge_lo + DF2_T && pos < ctx_len { 1.0 } else { 0.0 };
            for d in 0..DF2_HD {
                let i = (h * cap + c) * DF2_HD + d;
                k_ctx[i] = df2_f32_to_bf16(rng.unit() + boost * u[d]);
                v_ctx[i] = df2_f32_to_bf16(rng.unit());
            }
        }
    }
    let q: Vec<u16> = (0..DF2_NH * DF2_T * DF2_HD)
        .map(|i| df2_f32_to_bf16(rng.unit() + 0.5 * u[i % DF2_HD]))
        .collect();
    let k_blk: Vec<u16> = (0..DF2_NKV * DF2_T * DF2_HD).map(|_| df2_f32_to_bf16(rng.unit())).collect();
    let v_blk: Vec<u16> = (0..DF2_NKV * DF2_T * DF2_HD).map(|_| df2_f32_to_bf16(rng.unit())).collect();
    Df2AttnSess { ctx_len, win_start, cache_base, cap, k_ctx, v_ctx, q, k_blk, v_blk }
}

/// Host f64 reference of the C-ATTN rule: block row j at p = ctx_len + j sees
/// ctx positions k with p - WIN < k < ctx_len (k >= 0) and block rows 0..=j.
/// `per_row = false` gives the (wrong) union-window variant used only to prove
/// the test is sensitive to the per-row edge. Output [NH, T, HD].
fn df2_attn_ref(s: &Df2AttnSess, scale: f32, per_row: bool) -> Vec<f32> {
    let mut out = vec![0f32; DF2_NH * DF2_T * DF2_HD];
    let group = DF2_NH / DF2_NKV;
    for h in 0..DF2_NH {
        let kvh = h / group;
        for j in 0..DF2_T {
            let qrow: Vec<f64> = (0..DF2_HD)
                .map(|d| df2_bf16_to_f32(s.q[(h * DF2_T + j) * DF2_HD + d]) as f64)
                .collect();
            let lo = if per_row {
                (s.ctx_len + j).saturating_sub(DF2_WIN - 1)
            } else {
                s.ctx_len.saturating_sub(DF2_WIN - 1)
            };
            let mut keys: Vec<(&[u16], &[u16])> = Vec::new();
            for pos in lo..s.ctx_len {
                let c = pos - s.cache_base;
                let o = (kvh * s.cap + c) * DF2_HD;
                keys.push((&s.k_ctx[o..o + DF2_HD], &s.v_ctx[o..o + DF2_HD]));
            }
            for i in 0..=j {
                let o = (kvh * DF2_T + i) * DF2_HD;
                keys.push((&s.k_blk[o..o + DF2_HD], &s.v_blk[o..o + DF2_HD]));
            }
            let logits: Vec<f64> = keys
                .iter()
                .map(|(k, _)| {
                    let mut dot = 0f64;
                    for d in 0..DF2_HD {
                        dot += qrow[d] * df2_bf16_to_f32(k[d]) as f64;
                    }
                    dot * scale as f64
                })
                .collect();
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
            let sum: f64 = w.iter().sum();
            for d in 0..DF2_HD {
                let mut acc = 0f64;
                for (wi, (_, v)) in w.iter().zip(keys.iter()) {
                    acc += wi * df2_bf16_to_f32(v[d]) as f64;
                }
                out[(h * DF2_T + j) * DF2_HD + d] = (acc / sum) as f32;
            }
        }
    }
    out
}

// ==========================================================================
// KB1 / KB2 (task 12-12-bonsai27b-batch-decode, plan.md section 7):
// N-session x M-row f32 GDN recurrence
// (`laiath_esimd_gated_delta_net_verify_f32_batch_n`, esimd_gated_delta_net.cpp)
// and f32 conv1d(k=4)+SiLU decode (`laiath_conv1d_decode_silu_batch_n`,
// element_wise.cpp) for the batched rotated (Bonsai) route.
//
// Contract (C-ROWEQ): every row of the one batched launch is BIT-identical to
// the solo rotated route on that session alone:
//   * GDN: solo `laiath_esimd_gated_delta_net_verify_f32` (dst, per-token
//     snapshots, final state); AR mode (null snapshots, seq_q = 1) vs the solo
//     AR `laiath_esimd_gated_delta_net` n_tokens=1 step;
//   * conv: the solo per-token `laiath_conv1d_decode_silu` loop of the rotated
//     route (src = live state for row 0, else the previous per-token row;
//     new_state = per-token row j; row m-1 then becomes the live state).
// Plus an f64 CPU oracle (tolerance) and an in-file run-to-run repeat.
// Bonsai 27B GDN shape: n_v_heads = 48 (q/k expanded), s_k = s_v = 128,
// conv channels = 2*16*128 + 48*128 = 10240.
// ==========================================================================

const KB_NV: usize = 48;
const KB_NQK: usize = 16;
const KB_D: usize = 128;
const KB_CONV_C: usize = 10240;

type KbBuf<T> = laiath_kernels::gpu::DeviceBuffer<T>;

struct KbRng(u64);
impl KbRng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn kb_bits(d: &KbBuf<f32>, off: usize, n: usize) -> Vec<u32> {
    let mut h = vec![0f32; d.len()];
    d.copy_to_host(&mut h).expect("d2h");
    h[off..off + n].iter().map(|x| x.to_bits()).collect()
}

fn kb_ptrs(gpu: &GpuDevice, ptrs: &[*mut f32]) -> KbBuf<u64> {
    let mut h: Vec<u64> = ptrs.iter().map(|p| *p as u64).collect();
    if h.is_empty() {
        h.push(0);
    }
    let d = gpu.alloc::<u64>(h.len()).expect("alloc ptr array");
    d.copy_from_host(&h).expect("h2d ptr array");
    d
}

fn kb_i32(gpu: &GpuDevice, v: &[i32]) -> KbBuf<i32> {
    let d = gpu.alloc::<i32>(v.len().max(1)).expect("alloc i32");
    if !v.is_empty() {
        d.copy_from_host(v).expect("h2d i32");
    }
    d
}

fn kb_cumsum(seq: &[usize]) -> Vec<i32> {
    let mut c = vec![0i32; seq.len() + 1];
    for (i, &m) in seq.iter().enumerate() {
        c[i + 1] = c[i] + m as i32;
    }
    c
}

fn kb_first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Snapshot mode of one batched GDN / conv case.
#[derive(Clone, Copy, Debug, PartialEq)]
enum KbSnap {
    All,
    Mixed,
    None,
}

struct KbGdnIn {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    st0: Vec<Vec<f32>>,
}

struct KbGdnOut {
    dst: Vec<u32>,
    snaps: Vec<Vec<u32>>,
    fin: Vec<Vec<u32>>,
}

fn kb_gdn_inputs(seq: &[usize], seed: u64) -> KbGdnIn {
    let rows: usize = seq.iter().sum();
    let tok = KB_NV * KB_D;
    let st = tok * KB_D;
    let mut r = KbRng(0x4B42_3100 ^ seed);
    KbGdnIn {
        q: (0..rows * tok).map(|_| 2.0 * r.unit() - 1.0).collect(),
        k: (0..rows * tok).map(|_| 2.0 * r.unit() - 1.0).collect(),
        v: (0..rows * tok).map(|_| 4.0 * r.unit() - 2.0).collect(),
        g: (0..rows * KB_NV).map(|_| -2.0 * r.unit()).collect(),
        beta: (0..rows * KB_NV).map(|_| 0.05 + 0.9 * r.unit()).collect(),
        st0: seq.iter().map(|_| (0..st).map(|_| 0.2 * r.unit() - 0.1).collect()).collect(),
    }
}

fn kb_upload(gpu: &GpuDevice, h: &[f32]) -> KbBuf<f32> {
    let d = gpu.alloc::<f32>(h.len()).expect("alloc");
    d.copy_from_host(h).expect("h2d");
    d
}

/// Solo reference: one `verify_f32` call per session (or, for `ar`, one
/// n_tokens=1 `laiath_esimd_gated_delta_net` step per session).
fn kb_gdn_solo(gpu: &GpuDevice, inp: &KbGdnIn, seq: &[usize], ar: bool) -> KbGdnOut {
    use laiath_kernels::gated_delta_net as gdn;
    let (nv, d) = (KB_NV, KB_D);
    let tok = nv * d;
    let st = tok * d;
    let rows: usize = seq.iter().sum();
    let scale = 1.0f32 / (d as f32).sqrt();
    let d_q = kb_upload(gpu, &inp.q);
    let d_k = kb_upload(gpu, &inp.k);
    let d_v = kb_upload(gpu, &inp.v);
    let d_g = kb_upload(gpu, &inp.g);
    let d_b = kb_upload(gpu, &inp.beta);
    let d_dst = kb_upload(gpu, &vec![f32::NAN; rows * tok]);
    let mut snaps = Vec::new();
    let mut fin = Vec::new();
    let mut off = 0usize;
    for (s, &m) in seq.iter().enumerate() {
        let d_st = kb_upload(gpu, &inp.st0[s]);
        let d_snap = kb_upload(gpu, &vec![f32::NAN; m * st]);
        let rc = unsafe {
            if ar {
                assert_eq!(m, 1, "AR reference needs seq_q = 1");
                gdn::laiath_esimd_gated_delta_net(
                    d_q.as_ptr().add(off * tok), d_k.as_ptr().add(off * tok), d_v.as_ptr().add(off * tok),
                    d_g.as_ptr().add(off * nv), d_b.as_ptr().add(off * nv),
                    d_st.as_mut_ptr(), d_dst.as_mut_ptr().add(off * tok),
                    1, nv as i32, KB_NQK as i32, d as i32, d as i32, scale)
            } else {
                gdn::laiath_esimd_gated_delta_net_verify_f32(
                    d_q.as_ptr().add(off * tok), d_k.as_ptr().add(off * tok), d_v.as_ptr().add(off * tok),
                    d_g.as_ptr().add(off * nv), d_b.as_ptr().add(off * nv),
                    d_st.as_mut_ptr(), d_snap.as_mut_ptr(), d_dst.as_mut_ptr().add(off * tok),
                    m as i32, nv as i32, KB_NQK as i32, d as i32, d as i32, scale)
            }
        };
        assert_eq!(rc, 0, "solo GDN rc={rc} (session {s} m={m})");
        gpu.sync();
        snaps.push(if ar { Vec::new() } else { kb_bits(&d_snap, 0, m * st) });
        fin.push(kb_bits(&d_st, 0, st));
        off += m;
    }
    KbGdnOut { dst: kb_bits(&d_dst, 0, rows * tok), snaps, fin }
}

/// Device side of one batched GDN case, relaunchable.
struct KbGdnRig {
    seq: Vec<usize>,
    m_cap: usize,
    perm: Vec<usize>,
    d_q: KbBuf<f32>,
    d_k: KbBuf<f32>,
    d_v: KbBuf<f32>,
    d_g: KbBuf<f32>,
    d_b: KbBuf<f32>,
    d_state: KbBuf<f32>,
    d_pool: KbBuf<f32>,
    d_dst: KbBuf<f32>,
    d_state_ptrs: KbBuf<u64>,
    d_snap_ptrs: Option<KbBuf<u64>>,
    d_seq: KbBuf<i32>,
    d_cum: KbBuf<i32>,
    snap_on: Vec<bool>,
}

fn kb_gdn_rig(gpu: &GpuDevice, inp: &KbGdnIn, seq: &[usize], mode: KbSnap) -> KbGdnRig {
    let st = KB_NV * KB_D * KB_D;
    let n = seq.len();
    let rows: usize = seq.iter().sum();
    let m_cap = *seq.iter().max().unwrap_or(&1);
    // Session s lives in state slot / pool slot perm[s] (reversed): the
    // pointer arrays, not the session order, must select the buffers.
    let perm: Vec<usize> = (0..n).rev().collect();
    let d_state = gpu.alloc::<f32>(n * st).expect("alloc");
    let d_pool = gpu.alloc::<f32>(n * m_cap * st).expect("alloc");
    let d_dst = gpu.alloc::<f32>(rows * KB_NV * KB_D).expect("alloc");
    let snap_on: Vec<bool> = (0..n)
        .map(|s| match mode {
            KbSnap::All => true,
            KbSnap::None => false,
            KbSnap::Mixed => s % 2 == 0,
        })
        .collect();
    let st_ptrs: Vec<*mut f32> = (0..n).map(|s| unsafe { d_state.as_mut_ptr().add(perm[s] * st) }).collect();
    let sn_ptrs: Vec<*mut f32> = (0..n)
        .map(|s| {
            if snap_on[s] {
                unsafe { d_pool.as_mut_ptr().add(perm[s] * m_cap * st) }
            } else {
                std::ptr::null_mut()
            }
        })
        .collect();
    let d_state_ptrs = kb_ptrs(gpu, &st_ptrs);
    let d_snap_ptrs = if mode == KbSnap::None { None } else { Some(kb_ptrs(gpu, &sn_ptrs)) };
    let seq_i: Vec<i32> = seq.iter().map(|&m| m as i32).collect();
    KbGdnRig {
        seq: seq.to_vec(),
        m_cap,
        perm,
        d_q: kb_upload(gpu, &inp.q),
        d_k: kb_upload(gpu, &inp.k),
        d_v: kb_upload(gpu, &inp.v),
        d_g: kb_upload(gpu, &inp.g),
        d_b: kb_upload(gpu, &inp.beta),
        d_state,
        d_pool,
        d_dst,
        d_state_ptrs,
        d_snap_ptrs,
        d_seq: kb_i32(gpu, &seq_i),
        d_cum: kb_i32(gpu, &kb_cumsum(seq)),
        snap_on,
    }
}

impl KbGdnRig {
    /// Reset the per-session states to `st0`, launch once, read everything back
    /// (dst / pool are NOT reset: stale residue must not leak into the result).
    fn launch(&self, gpu: &GpuDevice, st0: &[Vec<f32>]) -> KbGdnOut {
        use laiath_kernels::gated_delta_net as gdn;
        let (nv, d) = (KB_NV, KB_D);
        let tok = nv * d;
        let st = tok * d;
        let n = self.seq.len();
        let rows: usize = self.seq.iter().sum();
        let mut h = vec![0f32; n * st];
        for s in 0..n {
            h[self.perm[s] * st..(self.perm[s] + 1) * st].copy_from_slice(&st0[s]);
        }
        self.d_state.copy_from_host(&h).expect("h2d state");
        let snap_arr = self
            .d_snap_ptrs
            .as_ref()
            .map(|p| p.as_ptr() as *const *mut f32)
            .unwrap_or(std::ptr::null());
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n(
                self.d_q.as_ptr(), self.d_k.as_ptr(), self.d_v.as_ptr(), self.d_g.as_ptr(), self.d_b.as_ptr(),
                self.d_state_ptrs.as_ptr() as *const *mut f32, snap_arr, self.d_dst.as_mut_ptr(),
                self.d_seq.as_ptr(), self.d_cum.as_ptr(),
                n as i32, nv as i32, KB_NQK as i32, d as i32, d as i32, 1.0f32 / (d as f32).sqrt())
        };
        assert_eq!(rc, 0, "batch_n GDN rc={rc} seq={:?}", self.seq);
        gpu.sync();
        let mut hp = vec![0f32; n * self.m_cap * st];
        self.d_pool.copy_to_host(&mut hp).expect("d2h pool");
        let mut hs = vec![0f32; n * st];
        self.d_state.copy_to_host(&mut hs).expect("d2h state");
        let snaps = (0..n)
            .map(|s| {
                let base = self.perm[s] * self.m_cap * st;
                hp[base..base + self.m_cap * st].iter().map(|x| x.to_bits()).collect()
            })
            .collect();
        let fin = (0..n)
            .map(|s| hs[self.perm[s] * st..(self.perm[s] + 1) * st].iter().map(|x| x.to_bits()).collect())
            .collect();
        KbGdnOut { dst: kb_bits(&self.d_dst, 0, rows * tok), snaps, fin }
    }
}

/// One batched GDN case vs the solo route; returns the inputs and candidate dst.
fn kb_gdn_case(gpu: &GpuDevice, seq: &[usize], mode: KbSnap, ar: bool, seed: u64) -> (KbGdnIn, Vec<u32>) {
    let d = KB_D;
    let tok = KB_NV * d;
    let st = tok * d;
    let inp = kb_gdn_inputs(seq, seed);
    let solo = kb_gdn_solo(gpu, &inp, seq, ar);
    let rig = kb_gdn_rig(gpu, &inp, seq, mode);
    rig.d_dst.copy_from_host(&vec![f32::NAN; rig.d_dst.len()]).expect("poison dst");
    rig.d_pool.copy_from_host(&vec![f32::NAN; rig.d_pool.len()]).expect("poison pool");
    let cand = rig.launch(gpu, &inp.st0);
    if let Some(i) = kb_first_diff(&cand.dst, &solo.dst) {
        panic!(
            "GDN seq={seq:?} mode={mode:?} dst differs at row {} head {} v {}: {} vs solo {}",
            i / tok, (i % tok) / d, i % d, f32::from_bits(cand.dst[i]), f32::from_bits(solo.dst[i])
        );
    }
    for (s, &m) in seq.iter().enumerate() {
        assert!(cand.fin[s] == solo.fin[s], "GDN seq={seq:?} mode={mode:?} session {s} final state != solo");
        let snap = &cand.snaps[s];
        if rig.snap_on[s] {
            if let Some(i) = kb_first_diff(&snap[..m * st], &solo.snaps[s]) {
                panic!(
                    "GDN seq={seq:?} mode={mode:?} session {s} snapshot {} differs at head {} row {} col {}",
                    i / st, (i % st) / (d * d), (i / d) % d, i % d
                );
            }
            assert!(snap[(m - 1) * st..m * st] == cand.fin[s][..], "session {s}: final state != last snapshot");
            assert!(
                snap[m * st..].iter().all(|b| f32::from_bits(*b).is_nan()),
                "GDN seq={seq:?} session {s}: store past seq_q into the pool slot"
            );
        } else {
            assert!(
                snap.iter().all(|b| f32::from_bits(*b).is_nan()),
                "GDN seq={seq:?} mode={mode:?} session {s}: snapshot written through a null entry"
            );
        }
    }
    println!("KB1 GDN seq={seq:?} mode={mode:?} ar={ar}: bitwise=1 (dst, snapshots, final state)");
    let dst = cand.dst;
    (inp, dst)
}

/// t269: `_skipfinal` entry with `state_ptrs[b]` ALIASED onto snapshot row c_s of session s's own
/// pool slot (pre-filled with st0) for snapshot sessions; null-snapshot sessions keep their state
/// slot. dst, snapshot rows 0..m-1 and the null-snapshot sessions' final state must equal the plain
/// entry bit for bit; the last snapshot carries the post-m state; untouched rows stay NaN (or st0
/// for an aliased row c_s >= m). A non-aliased skip run must leave snapshot sessions' state as st0.
fn kb_gdn_skipfinal_case(gpu: &GpuDevice, seq: &[usize], mode: KbSnap, seed: u64) {
    use laiath_kernels::gated_delta_net as gdn;
    let (nv, d) = (KB_NV, KB_D);
    let tok = nv * d;
    let st = tok * d;
    let n = seq.len();
    let rows: usize = seq.iter().sum();
    let inp = kb_gdn_inputs(seq, seed);
    let rig = kb_gdn_rig(gpu, &inp, seq, mode);
    let nan_pool = vec![f32::NAN; rig.d_pool.len()];
    rig.d_dst.copy_from_host(&vec![f32::NAN; rig.d_dst.len()]).expect("poison dst");
    rig.d_pool.copy_from_host(&nan_pool).expect("poison pool");
    let reference = rig.launch(gpu, &inp.st0);
    let m_cap = rig.m_cap;
    let sp = rig.d_snap_ptrs.as_ref().expect("skipfinal case needs a snapshot array").as_ptr() as *const *mut f32;
    let launch = |state_ptrs: &KbBuf<u64>| {
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(
                rig.d_q.as_ptr(), rig.d_k.as_ptr(), rig.d_v.as_ptr(), rig.d_g.as_ptr(), rig.d_b.as_ptr(),
                state_ptrs.as_ptr() as *const *mut f32, sp, rig.d_dst.as_mut_ptr(),
                rig.d_seq.as_ptr(), rig.d_cum.as_ptr(),
                n as i32, nv as i32, KB_NQK as i32, d as i32, d as i32, 1.0f32 / (d as f32).sqrt())
        };
        assert_eq!(rc, 0, "skipfinal GDN rc={rc} seq={seq:?}");
        gpu.sync();
    };
    let read_pool = || {
        let mut hp = vec![0f32; n * m_cap * st];
        rig.d_pool.copy_to_host(&mut hp).expect("d2h pool");
        hp
    };
    let read_state = || {
        let mut hs = vec![0f32; n * st];
        rig.d_state.copy_to_host(&mut hs).expect("d2h state");
        hs
    };
    let row = |hp: &[f32], s: usize, r: usize| -> Vec<u32> {
        let base = (rig.perm[s] * m_cap + r) * st;
        hp[base..base + st].iter().map(|x| x.to_bits()).collect()
    };
    let st_bits = |s: usize| -> Vec<u32> { inp.st0[s].iter().map(|x| x.to_bits()).collect() };
    let mut h_state = vec![0f32; n * st];
    for s in 0..n {
        h_state[rig.perm[s] * st..(rig.perm[s] + 1) * st].copy_from_slice(&inp.st0[s]);
    }

    // (a) Non-aliased skip run: snapshot sessions' state slot is never written.
    rig.d_state.copy_from_host(&h_state).expect("h2d state");
    rig.d_dst.copy_from_host(&vec![f32::NAN; rig.d_dst.len()]).expect("poison dst");
    rig.d_pool.copy_from_host(&nan_pool).expect("poison pool");
    launch(&rig.d_state_ptrs);
    assert!(kb_bits(&rig.d_dst, 0, rows * tok) == reference.dst, "skipfinal seq={seq:?} dst != plain entry");
    let (hp, hs) = (read_pool(), read_state());
    for (s, &m) in seq.iter().enumerate() {
        let fin: Vec<u32> = hs[rig.perm[s] * st..(rig.perm[s] + 1) * st].iter().map(|x| x.to_bits()).collect();
        if rig.snap_on[s] {
            assert!(fin == st_bits(s), "skipfinal seq={seq:?} session {s}: final store not skipped");
            for r in 0..m_cap {
                assert!(row(&hp, s, r) == reference.snaps[s][r * st..(r + 1) * st], "session {s} snap row {r} != plain");
            }
        } else {
            assert!(fin == reference.fin[s], "skipfinal seq={seq:?} null-snapshot session {s}: final state != plain");
        }
    }

    // (b) Aliased: state_ptrs[s] = pool row c_s of session s (pre-filled with st0).
    let alias_row: Vec<usize> = (0..n).map(|s| (s * 3 + 1) % m_cap).collect();
    let mut h_pool = nan_pool.clone();
    let mut ptrs: Vec<*mut f32> = Vec::with_capacity(n);
    for s in 0..n {
        if rig.snap_on[s] {
            let base = (rig.perm[s] * m_cap + alias_row[s]) * st;
            h_pool[base..base + st].copy_from_slice(&inp.st0[s]);
            ptrs.push(unsafe { rig.d_pool.as_mut_ptr().add(base) });
        } else {
            ptrs.push(unsafe { rig.d_state.as_mut_ptr().add(rig.perm[s] * st) });
        }
    }
    let alias_ptrs = kb_ptrs(gpu, &ptrs);
    rig.d_state.copy_from_host(&h_state).expect("h2d state");
    rig.d_dst.copy_from_host(&vec![f32::NAN; rig.d_dst.len()]).expect("poison dst");
    rig.d_pool.copy_from_host(&h_pool).expect("h2d aliased pool");
    launch(&alias_ptrs);
    assert!(kb_bits(&rig.d_dst, 0, rows * tok) == reference.dst, "aliased skipfinal seq={seq:?} dst != plain entry");
    let (hp, hs) = (read_pool(), read_state());
    for (s, &m) in seq.iter().enumerate() {
        let fin: Vec<u32> = hs[rig.perm[s] * st..(rig.perm[s] + 1) * st].iter().map(|x| x.to_bits()).collect();
        if rig.snap_on[s] {
            assert!(fin == st_bits(s), "aliased seq={seq:?} session {s}: state slot written");
            for r in 0..m_cap {
                let got = row(&hp, s, r);
                if r < m {
                    assert!(got == reference.snaps[s][r * st..(r + 1) * st], "aliased session {s} snap row {r} != plain");
                } else if r == alias_row[s] {
                    assert!(got == st_bits(s), "aliased session {s}: live row {r} >= m modified");
                } else {
                    assert!(got.iter().all(|b| f32::from_bits(*b).is_nan()), "aliased session {s}: store past seq_q (row {r})");
                }
            }
            assert!(row(&hp, s, m - 1) == reference.fin[s], "aliased session {s}: last snapshot != plain final state");
        } else {
            assert!(fin == reference.fin[s], "aliased seq={seq:?} null-snapshot session {s}: final state != plain");
        }
    }
    println!("t269 GDN skipfinal seq={seq:?} mode={mode:?} alias_rows={alias_row:?}: bitwise=1 (dst, snapshots, fin)");
}

/// f64 CPU oracle of the GDN recurrence (same algebra as the kernel).
fn kb_gdn_cpu(inp: &KbGdnIn, seq: &[usize]) -> Vec<f64> {
    let (nv, d) = (KB_NV, KB_D);
    let tok = nv * d;
    let scale = 1.0f64 / (d as f64).sqrt();
    let rows: usize = seq.iter().sum();
    let mut out = vec![0f64; rows * tok];
    let mut off = 0usize;
    for (s, &m) in seq.iter().enumerate() {
        let mut state: Vec<f64> = inp.st0[s].iter().map(|&x| x as f64).collect();
        for t in off..off + m {
            for h in 0..nv {
                let base = (t * nv + h) * d;
                let q: Vec<f64> = inp.q[base..base + d].iter().map(|&x| x as f64).collect();
                let k: Vec<f64> = inp.k[base..base + d].iter().map(|&x| x as f64).collect();
                let qn = 1.0 / (q.iter().map(|x| x * x).sum::<f64>() + 1e-12).sqrt();
                let kn = 1.0 / (k.iter().map(|x| x * x).sum::<f64>() + 1e-12).sqrt();
                let q: Vec<f64> = q.iter().map(|x| x * qn * scale).collect();
                let k: Vec<f64> = k.iter().map(|x| x * kn).collect();
                let gv = (inp.g[t * nv + h] as f64).exp();
                let bv = inp.beta[t * nv + h] as f64;
                for vi in 0..d {
                    let row = &mut state[h * d * d + vi * d..h * d * d + (vi + 1) * d];
                    for x in row.iter_mut() {
                        *x *= gv;
                    }
                    let kv: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                    let delta = (inp.v[base + vi] as f64 - kv) * bv;
                    for (x, kk) in row.iter_mut().zip(&k) {
                        *x += kk * delta;
                    }
                    out[base + vi] = row.iter().zip(&q).map(|(a, b)| a * b).sum();
                }
            }
        }
        off += m;
    }
    out
}

/// Runs `laiath_esimd_dspine_attn_nsess_lgrf` at the DFlash2 shape over the
/// given sessions in ONE launch; returns per-session [NH, T, HD] f32 outputs.
fn df2_attn_gpu(gpu: &GpuDevice, sess: &[&Df2AttnSess], scale: f32) -> Vec<Vec<f32>> {
    df2_attn_gpu_mode(gpu, sess, scale, Df2Mode::Unsplit)
}

/// Which DFlash2 draft-attention entry [`df2_attn_gpu_mode`] runs.
#[derive(Clone, Copy, Debug)]
enum Df2Mode {
    /// `laiath_esimd_dspine_attn_nsess_lgrf`.
    Unsplit,
    /// `laiath_esimd_df2_draft_attn_split(.., nsplit)` (S1/perf t267).
    Split(i32),
    /// `laiath_esimd_df2_draft_attn_splitkv(.., nsplit, kv_chunk_tiles)` (S1/perf t276).
    SplitKv(i32, i32),
}

/// As [`df2_attn_gpu`]; `nsplit = Some(ns)` runs the column-split entry
/// `laiath_esimd_df2_draft_attn_split(.., ns)` instead (S1/perf t267).
fn df2_attn_gpu_split(gpu: &GpuDevice, sess: &[&Df2AttnSess], scale: f32, nsplit: Option<i32>) -> Vec<Vec<f32>> {
    df2_attn_gpu_mode(gpu, sess, scale, nsplit.map_or(Df2Mode::Unsplit, Df2Mode::Split))
}

/// Runs the DFlash2 draft attention entry `mode` at the df2 shape over the
/// given sessions in ONE call; returns per-session [NH, T, HD] f32 outputs.
fn df2_attn_gpu_mode(gpu: &GpuDevice, sess: &[&Df2AttnSess], scale: f32, mode: Df2Mode) -> Vec<Vec<f32>> {
    use laiath_kernels::attention;
    let n = sess.len();
    let nt = n * DF2_T;
    // Interleave per-session rows into the batched [heads, n*T, HD] layouts.
    let mut q = vec![0u16; DF2_NH * nt * DF2_HD];
    let mut kb = vec![0u16; DF2_NKV * nt * DF2_HD];
    let mut vb = vec![0u16; DF2_NKV * nt * DF2_HD];
    for (si, s) in sess.iter().enumerate() {
        for h in 0..DF2_NH {
            let dst = (h * nt + si * DF2_T) * DF2_HD;
            let src = h * DF2_T * DF2_HD;
            q[dst..dst + DF2_T * DF2_HD].copy_from_slice(&s.q[src..src + DF2_T * DF2_HD]);
        }
        for h in 0..DF2_NKV {
            let dst = (h * nt + si * DF2_T) * DF2_HD;
            let src = h * DF2_T * DF2_HD;
            kb[dst..dst + DF2_T * DF2_HD].copy_from_slice(&s.k_blk[src..src + DF2_T * DF2_HD]);
            vb[dst..dst + DF2_T * DF2_HD].copy_from_slice(&s.v_blk[src..src + DF2_T * DF2_HD]);
        }
    }
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_kb = gpu.alloc::<u16>(kb.len()).expect("alloc k_blk");
    let d_vb = gpu.alloc::<u16>(vb.len()).expect("alloc v_blk");
    d_q.copy_from_host(&q).expect("h2d q");
    d_kb.copy_from_host(&kb).expect("h2d k_blk");
    d_vb.copy_from_host(&vb).expect("h2d v_blk");
    let mut caches = Vec::with_capacity(n);
    let mut params: Vec<i32> = Vec::with_capacity(4 * n);
    for s in sess {
        let d_k = gpu.alloc::<u16>(s.k_ctx.len()).expect("alloc k cache");
        let d_v = gpu.alloc::<u16>(s.v_ctx.len()).expect("alloc v cache");
        d_k.copy_from_host(&s.k_ctx).expect("h2d k cache");
        d_v.copy_from_host(&s.v_ctx).expect("h2d v cache");
        params.extend([s.ctx_len as i32, s.win_start as i32, s.cache_base as i32, (s.cap * DF2_HD) as i32]);
        caches.push((d_k, d_v));
    }
    let kp: Vec<u64> = caches.iter().map(|c| c.0.as_ptr() as u64).collect();
    let vp: Vec<u64> = caches.iter().map(|c| c.1.as_ptr() as u64).collect();
    let d_kp = gpu.alloc::<u64>(n).expect("alloc k ptrs");
    let d_vp = gpu.alloc::<u64>(n).expect("alloc v ptrs");
    let d_par = gpu.alloc::<i32>(4 * n).expect("alloc params");
    d_kp.copy_from_host(&kp).expect("h2d k ptrs");
    d_vp.copy_from_host(&vp).expect("h2d v ptrs");
    d_par.copy_from_host(&params).expect("h2d params");
    let d_out = gpu.alloc::<f32>(DF2_NH * nt * DF2_HD).expect("alloc out");
    d_out.copy_from_host(&vec![f32::NAN; DF2_NH * nt * DF2_HD]).expect("h2d out poison");
    let (c1, w1, b1, st1) = if n == 1 {
        let s = sess[0];
        (s.ctx_len as i32, s.win_start as i32, s.cache_base as i32, (s.cap * DF2_HD) as i32)
    } else {
        (0, 0, 0, 0)
    };
    let rc = match mode {
        Df2Mode::Unsplit => unsafe {
            attention::laiath_esimd_dspine_attn_nsess_lgrf(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                n as i32, DF2_T as i32, DF2_NH as i32, DF2_NKV as i32, DF2_HD as i32, scale,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_par.as_ptr(), c1, w1, b1, st1,
            )
        },
        Df2Mode::Split(ns) => unsafe {
            attention::laiath_esimd_df2_draft_attn_split(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                n as i32, DF2_T as i32, DF2_NH as i32, DF2_NKV as i32, DF2_HD as i32, scale,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_par.as_ptr(), c1, w1, b1, st1, ns,
            )
        },
        Df2Mode::SplitKv(ns, tpc) => unsafe {
            attention::laiath_esimd_df2_draft_attn_splitkv(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                n as i32, DF2_T as i32, DF2_NH as i32, DF2_NKV as i32, DF2_HD as i32, scale,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_par.as_ptr(), c1, w1, b1, st1, ns, tpc,
            )
        },
    };
    assert_eq!(rc, 0, "df2 draft attention (16,2,8) mode={mode:?} rc={rc}");
    gpu.sync();
    let mut h = vec![0f32; DF2_NH * nt * DF2_HD];
    d_out.copy_to_host(&mut h).expect("d2h out");
    drop(caches);
    (0..n)
        .map(|si| {
            let mut o = vec![0f32; DF2_NH * DF2_T * DF2_HD];
            for hh in 0..DF2_NH {
                let src = (hh * nt + si * DF2_T) * DF2_HD;
                let dst = hh * DF2_T * DF2_HD;
                o[dst..dst + DF2_T * DF2_HD].copy_from_slice(&h[src..src + DF2_T * DF2_HD]);
            }
            o
        })
        .collect()
}

/// K1: DFlash2 block-causal draft attention (16 q / 2 kv heads, hd 128,
/// block 8, per-row 2048 window) vs a host f64 reference at n_ctx 0 / 37 /
/// 2100, n_sessions 1 and 3 (batched output bit-identical to the solo runs),
/// plus a loose win_start (0) at n_ctx 2100 that exercises the per-row mask
/// over many fully-hidden tiles. Shape-gate negatives: a win_start wider than
/// the exact bound is rejected (rc 1) for n_sessions == 1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn dspine_bc_nsess_hd128_h16_kv2_q8_parity() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (DF2_HD as f32).sqrt();
    let tight = |ctx: usize| ctx.saturating_sub(DF2_WIN - 1);
    // (ctx_len, win_start, cache_base)
    let cases: [(usize, usize, usize); 4] =
        [(0, 0, 0), (37, 0, 0), (2100, tight(2100), 50), (2100, 0, 0)];
    let sess: Vec<Df2AttnSess> = cases
        .iter()
        .enumerate()
        .map(|(i, &(c, w, b))| df2_attn_sess(0x9E37_79B9_7F4A_7C15 ^ (i as u64 * 7919), c, w, b))
        .collect();

    let mut solo = Vec::new();
    for (i, s) in sess.iter().enumerate() {
        let got = df2_attn_gpu(&gpu, &[s], scale).pop().unwrap();
        let want = df2_attn_ref(s, scale, true);
        let nonfinite = got.iter().filter(|x| !x.is_finite()).count();
        let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let cs = cossim_f32(&got, &want);
        let union = df2_attn_ref(s, scale, false);
        let edge_gap = union.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "DF2-K1 case {i} n_ctx={} win_start={} cache_base={}: cossim={cs:.7} max_abs={max_abs:.3e} \
             nonfinite={nonfinite} union_vs_perrow_gap={edge_gap:.3e}",
            s.ctx_len, s.win_start, s.cache_base
        );
        assert_eq!(nonfinite, 0, "case {i}: non-finite output");
        assert!(cs >= 0.9999, "case {i}: cossim {cs} < 0.9999");
        assert!(max_abs < 1.5e-2, "case {i}: max_abs {max_abs} >= 1.5e-2");
        if s.ctx_len > DF2_WIN {
            // Sensitivity: the per-row edge must matter far beyond the tolerance.
            assert!(edge_gap > 0.05, "case {i}: window edge not exercised (gap {edge_gap})");
        }
        solo.push(got);
    }

    // R2R: a second launch on the same inputs is bit-identical; the FNV-1a hash
    // lets separate test processes be compared too.
    for (i, s) in sess.iter().enumerate() {
        let again = df2_attn_gpu(&gpu, &[s], scale).pop().unwrap();
        let same = again.iter().zip(&solo[i]).all(|(x, y)| x.to_bits() == y.to_bits());
        let h = solo[i].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
            (h ^ x.to_bits() as u64).wrapping_mul(0x0100_0000_01b3)
        });
        println!("DF2-K1 R2R case {i}: repeat bit-identical = {same} hash={h:016x}");
        assert!(same, "case {i}: repeat launch differs (run-to-run nondeterminism)");
    }

    // n_sessions = 3 (ragged: 0 / 37 / 2100-tight) in one launch.
    let batch = df2_attn_gpu(&gpu, &[&sess[0], &sess[1], &sess[2]], scale);
    for (si, b) in batch.iter().enumerate() {
        let same = b.iter().zip(&solo[si]).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("DF2-K1 batch n=3 session {si}: bit-identical to solo = {same}");
        assert!(same, "batched session {si} differs from its n_sessions=1 run");
    }

    // Shape-gate negative: win_start past the exact bound drops visible keys.
    {
        use laiath_kernels::attention;
        let s = &sess[2];
        let d_dummy = gpu.alloc::<u16>(DF2_NH * DF2_T * DF2_HD).expect("alloc");
        let d_out = gpu.alloc::<f32>(DF2_NH * DF2_T * DF2_HD).expect("alloc");
        let d_ptr = gpu.alloc::<u64>(1).expect("alloc");
        let rc = unsafe {
            attention::laiath_esimd_dspine_attn_nsess_lgrf(
                d_dummy.as_ptr(), d_out.as_mut_ptr(), d_dummy.as_ptr(), d_dummy.as_ptr(),
                1, DF2_T as i32, DF2_NH as i32, DF2_NKV as i32, DF2_HD as i32, scale,
                d_ptr.as_ptr() as *const *const u16, d_ptr.as_ptr() as *const *const u16,
                std::ptr::null(), s.ctx_len as i32, (tight(s.ctx_len) + 1) as i32,
                s.cache_base as i32, (s.cap * DF2_HD) as i32,
            )
        };
        println!("DF2-K1 gate: win_start = bound + 1 -> rc={rc}");
        assert_eq!(rc, 1, "win_start beyond the exact window bound must be rejected");
    }
    println!("*** PASS dspine_bc_nsess_hd128_h16_kv2_q8_parity ***");
}

/// S1/perf t267: `laiath_esimd_df2_draft_attn_split` (output columns split over
/// nsplit threads) is BIT-IDENTICAL to the unsplit
/// `laiath_esimd_dspine_attn_nsess_lgrf` for nsplit 1/2/4/8, at n_ctx 0 / 37 /
/// 2100-tight / 2100-loose solo and at n_sessions = 3 (ragged), with a second
/// launch per nsplit (R2R). Also checks the host f64 reference tolerance once
/// more on the split output and the gate: nsplit 3 and a non-df2 shape -> rc 1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn df2_draft_attn_split_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (DF2_HD as f32).sqrt();
    let tight = |ctx: usize| ctx.saturating_sub(DF2_WIN - 1);
    let cases: [(usize, usize, usize); 5] =
        [(0, 0, 0), (37, 0, 0), (2100, tight(2100), 50), (2100, 0, 0), (2055, tight(2055), 3)];
    let sess: Vec<Df2AttnSess> = cases
        .iter()
        .enumerate()
        .map(|(i, &(c, w, b))| df2_attn_sess(0x51ED_270B_C0FF_EE00 ^ (i as u64 * 104_729), c, w, b))
        .collect();
    let bits_eq = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for (i, s) in sess.iter().enumerate() {
        let base = df2_attn_gpu(&gpu, &[s], scale).pop().unwrap();
        let want = df2_attn_ref(s, scale, true);
        for ns in [1, 2, 4, 8] {
            let a = df2_attn_gpu_split(&gpu, &[s], scale, Some(ns)).pop().unwrap();
            let b = df2_attn_gpu_split(&gpu, &[s], scale, Some(ns)).pop().unwrap();
            let cs = cossim_f32(&a, &want);
            println!("DF2-SPLIT case {i} n_ctx={} nsplit={ns}: bit-identical to unsplit = {} repeat = {} cossim={cs:.7}",
                     s.ctx_len, bits_eq(&a, &base), bits_eq(&a, &b));
            assert!(a.iter().all(|x| x.is_finite()), "case {i} nsplit {ns}: non-finite output");
            assert!(bits_eq(&a, &base), "case {i} nsplit {ns}: differs from the unsplit kernel");
            assert!(bits_eq(&a, &b), "case {i} nsplit {ns}: repeat launch differs");
            assert!(cs >= 0.9999, "case {i} nsplit {ns}: cossim {cs} < 0.9999");
        }
    }
    let base3 = df2_attn_gpu(&gpu, &[&sess[0], &sess[1], &sess[2]], scale);
    for ns in [2, 4, 8] {
        let got3 = df2_attn_gpu_split(&gpu, &[&sess[0], &sess[1], &sess[2]], scale, Some(ns));
        for si in 0..3 {
            println!("DF2-SPLIT n=3 nsplit={ns} session {si}: bit-identical = {}", bits_eq(&got3[si], &base3[si]));
            assert!(bits_eq(&got3[si], &base3[si]), "n=3 nsplit {ns} session {si} differs");
        }
    }
    {
        use laiath_kernels::attention;
        let s = &sess[1];
        let d_dummy = gpu.alloc::<u16>(DF2_NH * DF2_T * DF2_HD).expect("alloc");
        let d_out = gpu.alloc::<f32>(DF2_NH * DF2_T * DF2_HD).expect("alloc");
        let d_ptr = gpu.alloc::<u64>(1).expect("alloc");
        let call = |ns: i32, nh: i32| unsafe {
            attention::laiath_esimd_df2_draft_attn_split(
                d_dummy.as_ptr(), d_out.as_mut_ptr(), d_dummy.as_ptr(), d_dummy.as_ptr(),
                1, DF2_T as i32, nh, DF2_NKV as i32, DF2_HD as i32, scale,
                d_ptr.as_ptr() as *const *const u16, d_ptr.as_ptr() as *const *const u16,
                std::ptr::null(), s.ctx_len as i32, 0, 0, (s.cap * DF2_HD) as i32, ns,
            )
        };
        let (r3, rsh) = (call(3, DF2_NH as i32), call(4, 32));
        println!("DF2-SPLIT gate: nsplit=3 -> rc={r3}; n_q_heads=32 -> rc={rsh}");
        assert_eq!(r3, 1, "nsplit 3 must be rejected");
        assert_eq!(rsh, 1, "a non-df2 shape must be rejected");
    }
    println!("*** PASS df2_draft_attn_split_bit_identical ***");
}

/// S1/perf t276: `laiath_esimd_df2_draft_attn_splitkv` (ctx tiles chunked over
/// threads + merge launch). Not bit-identical to the unsplit kernel by design,
/// so per (nsplit, kv_chunk_tiles) it checks: host f64 reference tolerance
/// (cossim >= 0.9999, max_abs < 1.5e-2, finite), closeness to the unsplit
/// kernel (max_abs < 2e-3), a repeat launch bit-identical (R2R), n_sessions = 3
/// and 4 (ragged) bit-identical to the solo runs, at n_ctx 0 / 37 / 2100-tight /
/// 2100-loose (132 tiles: kv_chunk_tiles 1 and 2 exceed the 32-chunk cap, so
/// the chunk grows) / 2055-tight / 4000-tight (full 2047-row window). Gate:
/// nsplit 8, kv_chunk_tiles 0 / 129 and a non-df2 shape -> rc 1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn df2_draft_attn_splitkv_parity() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (DF2_HD as f32).sqrt();
    let tight = |ctx: usize| ctx.saturating_sub(DF2_WIN - 1);
    let cases: [(usize, usize, usize); 6] = [
        (0, 0, 0), (37, 0, 0), (2100, tight(2100), 50), (2100, 0, 0), (2055, tight(2055), 3),
        (4000, tight(4000), 1900),
    ];
    let sess: Vec<Df2AttnSess> = cases
        .iter()
        .enumerate()
        .map(|(i, &(c, w, b))| df2_attn_sess(0x7A11_5EED_D00D_F00D ^ (i as u64 * 15_485_863), c, w, b))
        .collect();
    let bits_eq = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let max_abs = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let cfgs: [(i32, i32); 7] = [(1, 1), (1, 2), (1, 4), (1, 8), (2, 4), (4, 4), (1, 128)];
    let mut solo: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfgs.len()];
    for (i, s) in sess.iter().enumerate() {
        let base = df2_attn_gpu(&gpu, &[s], scale).pop().unwrap();
        let want = df2_attn_ref(s, scale, true);
        for (ci, &(ns, tpc)) in cfgs.iter().enumerate() {
            let a = df2_attn_gpu_mode(&gpu, &[s], scale, Df2Mode::SplitKv(ns, tpc)).pop().unwrap();
            let b = df2_attn_gpu_mode(&gpu, &[s], scale, Df2Mode::SplitKv(ns, tpc)).pop().unwrap();
            let cs = cossim_f32(&a, &want);
            let (d_ref, d_base) = (max_abs(&a, &want), max_abs(&a, &base));
            println!("DF2-SKV case {i} n_ctx={} win_start={} nsplit={ns} tpc={tpc}: cossim={cs:.7} \
                      max_abs_ref={d_ref:.3e} max_abs_vs_unsplit={d_base:.3e} repeat={}",
                     s.ctx_len, s.win_start, bits_eq(&a, &b));
            assert!(a.iter().all(|x| x.is_finite()), "case {i} {ns}/{tpc}: non-finite output");
            assert!(bits_eq(&a, &b), "case {i} {ns}/{tpc}: repeat launch differs");
            assert!(cs >= 0.9999, "case {i} {ns}/{tpc}: cossim {cs} < 0.9999");
            assert!(d_ref < 1.5e-2, "case {i} {ns}/{tpc}: max_abs vs ref {d_ref} >= 1.5e-2");
            assert!(d_base < 2e-3, "case {i} {ns}/{tpc}: max_abs vs unsplit {d_base} >= 2e-3");
            solo[ci].push(a);
        }
    }
    for (ci, &(ns, tpc)) in cfgs.iter().enumerate() {
        let got3 = df2_attn_gpu_mode(&gpu, &[&sess[0], &sess[1], &sess[3]], scale, Df2Mode::SplitKv(ns, tpc));
        for (si, &want_i) in [0usize, 1, 3].iter().enumerate() {
            let same = bits_eq(&got3[si], &solo[ci][want_i]);
            println!("DF2-SKV n=3 nsplit={ns} tpc={tpc} session {si}: bit-identical to solo = {same}");
            assert!(same, "n=3 {ns}/{tpc} session {si} differs from its solo run");
        }
        // KR-D1 (task 12-11 S2): n = 4 with the 4000-tight (cache_base 1900) and
        // 2100-tight sessions, i.e. the batched qwen4moe drafter shape past the window.
        let got4 = df2_attn_gpu_mode(&gpu, &[&sess[5], &sess[2], &sess[0], &sess[4]], scale, Df2Mode::SplitKv(ns, tpc));
        for (si, &want_i) in [5usize, 2, 0, 4].iter().enumerate() {
            let same = bits_eq(&got4[si], &solo[ci][want_i]);
            println!("DF2-SKV n=4 nsplit={ns} tpc={tpc} session {si}: bit-identical to solo = {same}");
            assert!(same, "n=4 {ns}/{tpc} session {si} differs from its solo run");
        }
    }
    {
        use laiath_kernels::attention;
        let s = &sess[1];
        let d_dummy = gpu.alloc::<u16>(DF2_NH * DF2_T * DF2_HD).expect("alloc");
        let d_out = gpu.alloc::<f32>(DF2_NH * DF2_T * DF2_HD).expect("alloc");
        let d_ptr = gpu.alloc::<u64>(1).expect("alloc");
        let call = |ns: i32, nh: i32, tpc: i32| unsafe {
            attention::laiath_esimd_df2_draft_attn_splitkv(
                d_dummy.as_ptr(), d_out.as_mut_ptr(), d_dummy.as_ptr(), d_dummy.as_ptr(),
                1, DF2_T as i32, nh, DF2_NKV as i32, DF2_HD as i32, scale,
                d_ptr.as_ptr() as *const *const u16, d_ptr.as_ptr() as *const *const u16,
                std::ptr::null(), s.ctx_len as i32, 0, 0, (s.cap * DF2_HD) as i32, ns, tpc,
            )
        };
        let r = [call(8, DF2_NH as i32, 4), call(1, DF2_NH as i32, 0), call(1, DF2_NH as i32, 129), call(1, 32, 4)];
        println!("DF2-SKV gate: nsplit=8 / tpc=0 / tpc=129 / n_q_heads=32 -> rc={r:?}");
        assert_eq!(r, [1, 1, 1, 1], "invalid nsplit / kv_chunk_tiles / shape must be rejected");
    }
    println!("*** PASS df2_draft_attn_splitkv_parity ***");
}

/// S1/perf t276 bench (ignored; run with --ignored): per-call time of the
/// DFlash2 draft attention at the full 2047-row window, old column split
/// (nsplit 8) vs split-KV (nsplit x kv_chunk_tiles grid). Prints only.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn df2_draft_attn_splitkv_bench() {
    use laiath_kernels::attention;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (DF2_HD as f32).sqrt();
    let ctx = 2600usize;
    let s = df2_attn_sess(0xBE7C_4000_0000_0001, ctx, ctx - (DF2_WIN - 1), 0);
    let d_q = gpu.alloc::<u16>(s.q.len()).expect("alloc");
    let d_kb = gpu.alloc::<u16>(s.k_blk.len()).expect("alloc");
    let d_vb = gpu.alloc::<u16>(s.v_blk.len()).expect("alloc");
    let d_k = gpu.alloc::<u16>(s.k_ctx.len()).expect("alloc");
    let d_v = gpu.alloc::<u16>(s.v_ctx.len()).expect("alloc");
    d_q.copy_from_host(&s.q).expect("h2d");
    d_kb.copy_from_host(&s.k_blk).expect("h2d");
    d_vb.copy_from_host(&s.v_blk).expect("h2d");
    d_k.copy_from_host(&s.k_ctx).expect("h2d");
    d_v.copy_from_host(&s.v_ctx).expect("h2d");
    let d_kp = gpu.alloc::<u64>(1).expect("alloc");
    let d_vp = gpu.alloc::<u64>(1).expect("alloc");
    d_kp.copy_from_host(&[d_k.as_ptr() as u64]).expect("h2d");
    d_vp.copy_from_host(&[d_v.as_ptr() as u64]).expect("h2d");
    let d_out = gpu.alloc::<f32>(DF2_NH * DF2_T * DF2_HD).expect("alloc");
    let st = (s.cap * DF2_HD) as i32;
    let run = |mode: Df2Mode| -> i32 {
        unsafe {
            match mode {
                Df2Mode::Split(ns) => attention::laiath_esimd_df2_draft_attn_split(
                    d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                    1, DF2_T as i32, DF2_NH as i32, DF2_NKV as i32, DF2_HD as i32, scale,
                    d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                    std::ptr::null(), ctx as i32, s.win_start as i32, 0, st, ns),
                Df2Mode::SplitKv(ns, tpc) => attention::laiath_esimd_df2_draft_attn_splitkv(
                    d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                    1, DF2_T as i32, DF2_NH as i32, DF2_NKV as i32, DF2_HD as i32, scale,
                    d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                    std::ptr::null(), ctx as i32, s.win_start as i32, 0, st, ns, tpc),
                Df2Mode::Unsplit => 1,
            }
        }
    };
    let mut modes = vec![Df2Mode::Split(8)];
    for ns in [1, 2, 4] {
        for tpc in [1, 2, 4, 8, 16] {
            modes.push(Df2Mode::SplitKv(ns, tpc));
        }
    }
    const ITERS: usize = 200;
    for rep in 0..2 {
        for &m in &modes {
            for _ in 0..20 {
                assert_eq!(run(m), 0);
            }
            gpu.sync();
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                assert_eq!(run(m), 0);
            }
            gpu.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            // Synced single-call latency (launch + device, as LAIATH_TRACE_SYNC sees it).
            let mut lat = Vec::with_capacity(50);
            for _ in 0..50 {
                let t = std::time::Instant::now();
                assert_eq!(run(m), 0);
                gpu.sync();
                lat.push(t.elapsed().as_secs_f64() * 1e6);
            }
            lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("DF2-SKV-BENCH rep={rep} n_ctx_rows=2047 mode={m:?}: {us:.1} us/call (queued) \
                      median_synced={:.1} us", lat[25]);
        }
    }
}

/// Host model of `laiath_f32_to_bf16_strided`.
fn df2_strided_ref(src: &[f32], srs: usize, drs: usize, row_len: usize, rows: usize, n_avg: usize, dst: &mut [u16]) {
    let srs = if srs == 0 { n_avg * row_len } else { srs };
    let drs = if drs == 0 { row_len } else { drs };
    for r in 0..rows {
        for c in 0..row_len {
            let mut v = src[r * srs + c];
            for s in 1..n_avg {
                v += src[r * srs + s * row_len + c];
            }
            if n_avg > 1 {
                v *= 1.0f32 / n_avg as f32;
            }
            dst[r * drs + c] = df2_f32_to_bf16(v);
        }
    }
}

/// K2: strided f32 -> bf16 RNE cast with optional n_avg stream mean, bit-exact
/// vs the host model; stride 0 == contiguous; dst gap columns untouched; the
/// n_avg = 1 contiguous form bit-identical to `laiath_f32_to_bf16`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn f32_to_bf16_strided_parity() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const SENT: u16 = 0xBEEF;
    // (src_row_stride, dst_row_stride, row_len, rows, n_avg)
    let cases: [(usize, usize, usize, usize, usize); 5] = [
        (0, 0, 2048, 3, 1),             // contiguous
        (4 * 2048, 2048, 2048, 5, 1),   // capture s0: one of 4 streams per row
        (4 * 2048, 0, 2048, 5, 4),      // capture mean of 4 streams
        (4 * 2048 + 64, 2048 + 32, 2048, 7, 4), // padded strides both sides
        (0, 300, 257, 9, 3),            // odd row length, n_avg 3
    ];
    let mut rng = Df2Rng(0xD1F2_C0DE);
    for (ci, &(srs, drs, row_len, rows, n_avg)) in cases.iter().enumerate() {
        let s_eff = if srs == 0 { n_avg * row_len } else { srs };
        let d_eff = if drs == 0 { row_len } else { drs };
        let src: Vec<f32> = (0..s_eff * rows).map(|i| {
            // Mix magnitudes and exact RNE ties (low 16 bits 0x8000).
            let x = rng.unit() * 8.0;
            if i % 37 == 0 { f32::from_bits((x.to_bits() & 0xFFFF_0000) | 0x8000) } else { x }
        }).collect();
        let mut want = vec![SENT; d_eff * rows];
        df2_strided_ref(&src, srs, drs, row_len, rows, n_avg, &mut want);
        let d_src = gpu.alloc::<f32>(src.len()).expect("alloc src");
        let d_dst = gpu.alloc::<u16>(want.len()).expect("alloc dst");
        d_src.copy_from_host(&src).expect("h2d src");
        d_dst.copy_from_host(&vec![SENT; want.len()]).expect("h2d dst");
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_strided(
                d_src.as_ptr(), srs as i32, d_dst.as_mut_ptr(), drs as i32,
                row_len as i32, rows as i32, n_avg as i32,
            )
        };
        assert_eq!(rc, 0, "case {ci}: rc={rc}");
        gpu.sync();
        let mut got = vec![0u16; want.len()];
        d_dst.copy_to_host(&mut got).expect("d2h dst");
        let mism = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("DF2-K2 case {ci} srs={srs} drs={drs} row_len={row_len} rows={rows} n_avg={n_avg}: mismatches={mism}");
        assert_eq!(mism, 0, "case {ci}: {mism} bf16 mismatches (incl. untouched gap columns)");
    }

    // n_avg 1, stride 0 equals the existing contiguous cast bit for bit.
    let n = 3 * 2048;
    let src: Vec<f32> = (0..n).map(|_| rng.unit() * 3.0).collect();
    let d_src = gpu.alloc::<f32>(n).expect("alloc");
    let d_a = gpu.alloc::<u16>(n).expect("alloc");
    let d_b = gpu.alloc::<u16>(n).expect("alloc");
    d_src.copy_from_host(&src).expect("h2d");
    let rc_a = unsafe { elementwise::laiath_f32_to_bf16(d_src.as_ptr(), d_a.as_mut_ptr(), n as i32) };
    let rc_b = unsafe {
        elementwise::laiath_f32_to_bf16_strided(d_src.as_ptr(), 0, d_b.as_mut_ptr(), 0, 2048, 3, 1)
    };
    assert_eq!((rc_a, rc_b), (0, 0));
    gpu.sync();
    let (mut a, mut b) = (vec![0u16; n], vec![0u16; n]);
    d_a.copy_to_host(&mut a).expect("d2h");
    d_b.copy_to_host(&mut b).expect("d2h");
    assert_eq!(a, b, "strided(n_avg 1, stride 0) != laiath_f32_to_bf16");

    // Invalid arguments are rejected without a launch.
    let bad = unsafe {
        elementwise::laiath_f32_to_bf16_strided(d_src.as_ptr(), 100, d_b.as_mut_ptr(), 0, 2048, 2, 1)
    };
    assert_eq!(bad, 1, "src stride shorter than a row must be rejected");
    println!("*** PASS f32_to_bf16_strided_parity ***");
}

/// K5: `laiath_dequant_gather_row_q5_k` bit-exact vs the host oracle
/// `dequantize_q5_k` (f64, cast to f32 as `embed_lookup` does) on random
/// Q5_K rows (hidden 2048 = the Qwen4-35B-A3B width, plus 256 and 4096),
/// gathering first / middle / last rows through a device token index.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn dequant_gather_row_q5_k_parity() {
    use laiath_kernels::dequant_q4_0;
    use laiath_model::reference::dequant::{dequantize_q5_k, BLOCK_Q5_K_SIZE};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Df2Rng(0x05C0_FFEE);
    for &hidden in &[256usize, 2048, 4096] {
        let n_rows = 7usize;
        let bpr = hidden / 256;
        let mut table = vec![0u8; n_rows * bpr * BLOCK_Q5_K_SIZE];
        for (bi, blk) in table.chunks_mut(BLOCK_Q5_K_SIZE).enumerate() {
            // Realistic scales: d ~ 1e-3 .. 4e-3, dmin ~ 0 .. 2e-3 (f16 bits);
            // every 5th block uses a subnormal-range d to cover small values.
            let d = if bi % 5 == 4 { 3.0e-6f32 } else { 1.0e-3 + 3.0e-3 * (rng.unit() * 0.5 + 0.5) };
            let dmin = 2.0e-3 * (rng.unit() * 0.5 + 0.5);
            blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
            for b in blk[4..].iter_mut() {
                *b = (rng.next_u64() >> 56) as u8;
            }
        }
        let d_tab = gpu.alloc::<u8>(table.len()).expect("alloc table");
        d_tab.copy_from_host(&table).expect("h2d table");
        let d_idx = gpu.alloc::<i32>(1).expect("alloc idx");
        let d_out = gpu.alloc::<f32>(hidden).expect("alloc out");
        for &row in &[0usize, 3, n_rows - 1] {
            let mut want = vec![0f32; hidden];
            let mut tmp = vec![0f64; 256];
            for b in 0..bpr {
                let o = (row * bpr + b) * BLOCK_Q5_K_SIZE;
                dequantize_q5_k(&table[o..o + BLOCK_Q5_K_SIZE], &mut tmp);
                for (w, t) in want[b * 256..(b + 1) * 256].iter_mut().zip(&tmp) {
                    *w = *t as f32;
                }
            }
            d_idx.copy_from_host(&[row as i32]).expect("h2d idx");
            d_out.copy_from_host(&vec![f32::NAN; hidden]).expect("h2d out poison");
            let rc = unsafe {
                dequant_q4_0::laiath_dequant_gather_row_q5_k(
                    d_tab.as_ptr(), d_idx.as_ptr(), d_out.as_mut_ptr(), hidden as i32,
                )
            };
            assert_eq!(rc, 0, "hidden {hidden} row {row}: rc={rc}");
            gpu.sync();
            let mut got = vec![0f32; hidden];
            d_out.copy_to_host(&mut got).expect("d2h out");
            let mism: Vec<usize> = (0..hidden).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
            println!("DF2-K5 hidden={hidden} row={row}: bit mismatches={}", mism.len());
            if let Some(&i) = mism.first() {
                panic!("hidden {hidden} row {row} elem {i}: gpu {} vs host {}", got[i], want[i]);
            }
        }
        let bad = unsafe {
            dequant_q4_0::laiath_dequant_gather_row_q5_k(d_tab.as_ptr(), d_idx.as_ptr(), d_out.as_mut_ptr(), 300)
        };
        assert_eq!(bad, 1, "hidden not a multiple of 256 must be rejected");
    }
    println!("*** PASS dequant_gather_row_q5_k_parity ***");
}

// ---------------------------------------------------------------------------
// K-M16 (DFlash2 solo verify width up to 8): `laiath_qwen4moe_gdn_core1_rows` and
// `laiath_qwen4moe_gdn_core1_rows_lazy` vs an f64 host reference of the AR GDN core step, chained over the rows.
// Per row t (the kernel's K1 + K2): conv1d k=4 over [conv taps || qkv_t] + SiLU per channel (taps shift);
// q / k of qk head (v-head mod 16) L2-normalised (eps 1e-12), q scaled 1/sqrt(128); g = exp(ssm_a * softplus(alpha +
// dt_bias)) (ssm_a is the stored negative decay, as the kernel reads it), b = sigmoid(beta); per state row r of the
// v-head: S_r *= g, S_r += k * (v_r - S_r.k) * b, o_r = S_r.q; y = o * rsqrt(mean_head(o^2) + 1e-6) * ssm_norm *
// sigmoid(gate); out = dequant(ssm_out Q8_0 SOA) . y. Synthetic seeded inputs; m in {2, 5, 6, 7, 8} (6..8 = the
// two-group K2); every out row, state_out[t] and conv_out[t] at cosine >= 0.9999 and max|d| / max|ref| <= 1e-3.
// Lazy form: a 3-row lazy launch writes its log rows, then an m = 8 launch replays them (n_rep 3, write_base) and
// logs its own 8 rows; state_base after the replay, state_final, out rows, conv taps and both launches' log rows
// are compared the same way.
// ---------------------------------------------------------------------------

struct GdnHostRef {
    conv_w: Vec<f32>,
    ssm_a: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_norm: Vec<f32>,
    w_sc: Vec<f64>,
    w_va: Vec<i8>,
}

const GH_NQK: usize = 16;
const GH_NV: usize = 32;
const GH_SK: usize = 128;
const GH_QKV: usize = 8192;
const GH_VD: usize = GH_NV * GH_SK;
const GH_HID: usize = 2048;

impl GdnHostRef {
    /// One AR core step: updates `state` [NV, SK, SK] and `conv` [QKV, 3] in place, returns (out [HIDDEN], log row).
    fn row(&self, state: &mut [f64], conv: &mut [f64], qkv: &[f32], alpha: &[f32], beta: &[f32], gate: &[f32])
        -> (Vec<f64>, Vec<f64>) {
        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        let mut act = vec![0f64; GH_QKV];
        for c in 0..GH_QKV {
            let w = &self.conv_w[c * 4..c * 4 + 4];
            let (c0, c1, c2, x) = (conv[c * 3], conv[c * 3 + 1], conv[c * 3 + 2], qkv[c] as f64);
            let a = w[0] as f64 * c0 + w[1] as f64 * c1 + w[2] as f64 * c2 + w[3] as f64 * x;
            act[c] = a * sig(a);
            conv[c * 3] = c1;
            conv[c * 3 + 1] = c2;
            conv[c * 3 + 2] = x;
        }
        let mut qn = vec![0f64; GH_NQK * GH_SK];
        let mut kn = vec![0f64; GH_NQK * GH_SK];
        for h in 0..GH_NQK {
            let q = &act[h * GH_SK..(h + 1) * GH_SK];
            let k = &act[2048 + h * GH_SK..2048 + (h + 1) * GH_SK];
            let iq = 1.0 / (q.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
            let ik = 1.0 / (k.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
            for i in 0..GH_SK {
                qn[h * GH_SK + i] = q[i] * iq / (GH_SK as f64).sqrt();
                kn[h * GH_SK + i] = k[i] * ik;
            }
        }
        let log_v = GH_NQK * GH_SK;
        let log_gb = log_v + GH_VD;
        let mut log = vec![0f64; log_gb + 2 * GH_NV];
        log[..log_v].copy_from_slice(&kn);
        let mut y = vec![0f64; GH_VD];
        for hh in 0..GH_NV {
            let qk = hh % GH_NQK;
            let (q, k) = (&qn[qk * GH_SK..(qk + 1) * GH_SK], &kn[qk * GH_SK..(qk + 1) * GH_SK]);
            let x = alpha[hh] as f64 + self.dt_bias[hh] as f64;
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            let g = (self.ssm_a[hh] as f64 * sp).exp();
            let b = sig(beta[hh] as f64);
            log[log_gb + 2 * hh] = g;
            log[log_gb + 2 * hh + 1] = b;
            let mut o = vec![0f64; GH_SK];
            for r in 0..GH_SK {
                let v = act[4096 + hh * GH_SK + r];
                log[log_v + hh * GH_SK + r] = v;
                let base = hh * GH_SK * GH_SK + r * GH_SK;
                let s = &mut state[base..base + GH_SK];
                s.iter_mut().for_each(|e| *e *= g);
                let kvm: f64 = s.iter().zip(k).map(|(a, b)| a * b).sum();
                let d = (v - kvm) * b;
                s.iter_mut().zip(k).for_each(|(e, kk)| *e += kk * d);
                o[r] = s.iter().zip(q).map(|(a, b)| a * b).sum();
            }
            let rsq = 1.0 / (o.iter().map(|v| v * v).sum::<f64>() / GH_SK as f64 + 1e-6).sqrt();
            for r in 0..GH_SK {
                y[hh * GH_SK + r] = o[r] * rsq * self.ssm_norm[r] as f64 * sig(gate[hh * GH_SK + r] as f64);
            }
        }
        let mut out = vec![0f64; GH_HID];
        for (j, oj) in out.iter_mut().enumerate() {
            let mut acc = 0f64;
            for k in 0..GH_VD {
                acc += self.w_sc[j * (GH_VD / 32) + k / 32] * self.w_va[j * GH_VD + k] as f64 * y[k];
            }
            *oj = acc;
        }
        (out, log)
    }
}

/// (cosine, max|got - ref| / max|ref|).
fn gh_cmp(got: &[f32], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut dot, mut ng, mut nw, mut md, mut mw) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let g = *g as f64;
        dot += g * w;
        ng += g * g;
        nw += w * w;
        md = md.max((g - w).abs());
        mw = mw.max(w.abs());
    }
    let cos = if ng == 0.0 && nw == 0.0 { 1.0 } else { dot / (ng.sqrt() * nw.sqrt()).max(1e-300) };
    (cos, md / mw.max(1e-30))
}

fn gh_check(what: &str, got: &[f32], want: &[f64], worst: &mut (f64, f64)) {
    let (cos, rel) = gh_cmp(got, want);
    worst.0 = worst.0.min(cos);
    worst.1 = worst.1.max(rel);
    assert!(cos >= 0.9999 && rel <= 1e-3, "{what}: cosine {cos:.7} max_rel {rel:.3e} (need >= 0.9999, <= 1e-3)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qwen4moe_gdn_core1_rows_vs_host_ref() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_gdn_core1_rows, laiath_qwen4moe_gdn_core1_rows_lazy, GDN_CORE1_ROWS_M_MAX,
        GDN_CORE_DECODE_SCRATCH, GDN_CORE_DECODE_SHAPE, GDN_LAZY_LOG_ROW, GDN_LAZY_LOG_ROWS,
    };
    const MM: usize = GDN_CORE1_ROWS_M_MAX;
    assert_eq!(GDN_CORE_DECODE_SHAPE, (GH_NQK, GH_NV, GH_SK, GH_HID));
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Df2Rng(0x6D1C_0E16);
    let mut sym = |s: f32| rng.unit() * s;
    let conv_w: Vec<f32> = (0..GH_QKV * 4).map(|_| sym(0.5)).collect();
    let ssm_a: Vec<f32> = (0..GH_NV).map(|_| -0.1 - sym(1.0).abs() * 2.0).collect();
    let dt_bias: Vec<f32> = (0..GH_NV).map(|_| sym(1.0)).collect();
    let ssm_norm: Vec<f32> = (0..GH_SK).map(|_| 1.0 + sym(0.2)).collect();
    let nsc = GH_HID * GH_VD / 32;
    let w_sc_h: Vec<u16> = (0..nsc).map(|_| half::f16::from_f32(2.0e-3 + 2.0e-3 * sym(1.0).abs()).to_bits()).collect();
    let w_va: Vec<i8> = (0..GH_HID * GH_VD).map(|_| sym(127.0) as i8).collect();
    let state0: Vec<f32> = (0..GH_NV * GH_SK * GH_SK).map(|_| sym(0.05)).collect();
    let conv0: Vec<f32> = (0..GH_QKV * 3).map(|_| sym(1.0)).collect();
    let mut mk_in = |m: usize| -> [Vec<f32>; 4] {
        [(0..m * GH_QKV).map(|_| sym(1.0)).collect(), (0..m * GH_NV).map(|_| sym(2.0)).collect(),
         (0..m * GH_NV).map(|_| sym(2.0)).collect(), (0..m * GH_VD).map(|_| sym(2.0)).collect()]
    };
    let ins = mk_in(MM);
    let ins_a = mk_in(3);
    let host = GdnHostRef {
        conv_w: conv_w.clone(), ssm_a: ssm_a.clone(), dt_bias: dt_bias.clone(), ssm_norm: ssm_norm.clone(),
        w_sc: w_sc_h.iter().map(|b| half::f16::from_bits(*b).to_f64()).collect(), w_va: w_va.clone(),
    };
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let d_sc = gpu.alloc::<u16>(nsc).expect("alloc sc");
    d_sc.copy_from_host(&w_sc_h).expect("h2d sc");
    let d_va = gpu.alloc::<i8>(w_va.len()).expect("alloc va");
    d_va.copy_from_host(&w_va).expect("h2d va");
    let d_in: Vec<_> = ins.iter().map(|v| upf(v)).collect();
    let d_in_a: Vec<_> = ins_a.iter().map(|v| upf(v)).collect();
    let d_state = upf(&state0);
    let d_conv = upf(&conv0);
    let st_slot: Vec<_> = (0..MM).map(|_| gpu.alloc::<f32>(state0.len()).unwrap()).collect();
    let cv_slot: Vec<_> = (0..MM).map(|_| gpu.alloc::<f32>(conv0.len()).unwrap()).collect();
    let d_out = gpu.alloc::<f32>(MM * GH_HID).unwrap();
    let d_o = gpu.alloc::<f32>(MM * GDN_CORE_DECODE_SCRATCH.0).unwrap();
    let d_part = gpu.alloc::<f32>(MM * GDN_CORE_DECODE_SCRATCH.1).unwrap();
    let rd = |b: &DeviceBuffer<f32>| { let mut v = vec![0f32; b.len()]; b.copy_to_host(&mut v).expect("d2h"); v };
    let f64v = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<f64>>();
    let mut worst = (1f64, 0f64);

    // Host chain over rows [0, m) of `src` from (state, conv): per row (out, state after, conv after, log row).
    let chain = |src: &[Vec<f32>; 4], m: usize, st: &mut Vec<f64>, cv: &mut Vec<f64>| {
        (0..m).map(|t| {
            let (o, lg) = host.row(st, cv, &src[0][t * GH_QKV..(t + 1) * GH_QKV], &src[1][t * GH_NV..(t + 1) * GH_NV],
                                   &src[2][t * GH_NV..(t + 1) * GH_NV], &src[3][t * GH_VD..(t + 1) * GH_VD]);
            (o, st.clone(), cv.clone(), lg)
        }).collect::<Vec<_>>()
    };

    for m in [2usize, 5, 6, 7, 8] {
        let (mut ci, mut co) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
        let (mut si, mut so) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
        for t in 0..m {
            ci[t] = if t == 0 { d_conv.as_ptr() } else { cv_slot[t - 1].as_ptr() };
            co[t] = cv_slot[t].as_mut_ptr();
            si[t] = if t == 0 { d_state.as_ptr() } else { st_slot[t - 1].as_ptr() };
            so[t] = st_slot[t].as_mut_ptr();
        }
        let rc = unsafe {
            laiath_qwen4moe_gdn_core1_rows(
                d_in[0].as_ptr(), d_in[1].as_ptr(), d_in[2].as_ptr(), d_in[3].as_ptr(), ci.as_ptr(), co.as_ptr(),
                si.as_ptr(), so.as_ptr(), d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(),
                d_va.as_ptr(), d_out.as_mut_ptr(), d_o.as_mut_ptr(), d_part.as_mut_ptr(), m as i32, GH_NQK as i32,
                GH_NV as i32, GH_SK as i32, GH_HID as i32)
        };
        assert_eq!(rc, 0, "[m={m}] core1_rows rc={rc}");
        gpu.sync();
        let (mut st, mut cv) = (f64v(&state0), f64v(&conv0));
        let want = chain(&ins, m, &mut st, &mut cv);
        let out = rd(&d_out);
        for (t, (o, s, c, _)) in want.iter().enumerate() {
            gh_check(&format!("[m={m}] out row {t}"), &out[t * GH_HID..(t + 1) * GH_HID], o, &mut worst);
            gh_check(&format!("[m={m}] state_out[{t}]"), &rd(&st_slot[t]), s, &mut worst);
            gh_check(&format!("[m={m}] conv_out[{t}]"), &rd(&cv_slot[t]), c, &mut worst);
        }
        println!("GDN-CORE1-HOSTREF m={m}: out rows, state_out, conv_out OK (worst so far cos {:.7} rel {:.3e})",
                 worst.0, worst.1);
    }

    // The lazy entry under both K1 forms (test hook laiath_qwen4moe_gdn_core1_chunk, restored at the end): the default
    // row-loop K1 and the chunked (WY) K1 of LAIATH_Q4M_GDN1_CHUNK=1 (contract 3.2: tolerance vs the f64 chain, row
    // m-invariance bitwise; R2R in gpu_r2r_determinism_test r2r_qwen4moe_gdn_core1_rows_lazy).
    struct ChunkRestore(i32);
    impl Drop for ChunkRestore {
        fn drop(&mut self) { laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_chunk(self.0); }
    }
    let _restore = ChunkRestore(laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_chunk(-1));
    for chunk in [0, 1] {
        laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_chunk(chunk);
        println!("--- lazy entry, K1 form: {} ---", if chunk == 1 { "chunked" } else { "row loop" });
        // Lazy: launch 1 = 3 rows (no replay) logging into L0; launch 2 = m 8 replaying L0 rows [0, 3) with write_base.
        let lg = [gpu.alloc::<f32>(GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS).unwrap(),
                  gpu.alloc::<f32>(GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS).unwrap()];
        let d_base = upf(&state0);
        let d_fin1 = gpu.alloc::<f32>(state0.len()).unwrap();
        let d_fin2 = gpu.alloc::<f32>(state0.len()).unwrap();
        let d_conv_a = upf(&conv0);
        let cv2: Vec<_> = (0..MM).map(|_| gpu.alloc::<f32>(conv0.len()).unwrap()).collect();
        let (mut ci, mut co) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
        for t in 0..3 {
            ci[t] = if t == 0 { d_conv_a.as_ptr() } else { cv_slot[t - 1].as_ptr() };
            co[t] = cv_slot[t].as_mut_ptr();
        }
        let rc = unsafe {
            laiath_qwen4moe_gdn_core1_rows_lazy(
                d_in_a[0].as_ptr(), d_in_a[1].as_ptr(), d_in_a[2].as_ptr(), d_in_a[3].as_ptr(), ci.as_ptr(), co.as_ptr(),
                d_base.as_mut_ptr(), d_fin1.as_mut_ptr(), std::ptr::null(), lg[0].as_mut_ptr(), 0, 0, 0, d_cw.as_ptr(),
                d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(), d_out.as_mut_ptr(),
                d_o.as_mut_ptr(), d_part.as_mut_ptr(), 3, GH_NQK as i32, GH_NV as i32, GH_SK as i32, GH_HID as i32)
        };
        assert_eq!(rc, 0, "lazy launch 1 rc={rc}");
        for t in 0..MM {
            ci[t] = if t == 0 { cv_slot[2].as_ptr() } else { cv2[t - 1].as_ptr() };
            co[t] = cv2[t].as_mut_ptr();
        }
        let rc = unsafe {
            laiath_qwen4moe_gdn_core1_rows_lazy(
                d_in[0].as_ptr(), d_in[1].as_ptr(), d_in[2].as_ptr(), d_in[3].as_ptr(), ci.as_ptr(), co.as_ptr(),
                d_base.as_mut_ptr(), d_fin2.as_mut_ptr(), lg[0].as_ptr(), lg[1].as_mut_ptr(), 3, 0, 1, d_cw.as_ptr(),
                d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(), d_out.as_mut_ptr(),
                d_o.as_mut_ptr(), d_part.as_mut_ptr(), MM as i32, GH_NQK as i32, GH_NV as i32, GH_SK as i32,
                GH_HID as i32)
        };
        assert_eq!(rc, 0, "lazy launch 2 (n_rep 3, m {MM}) rc={rc}");
        gpu.sync();
        let (mut st, mut cv) = (f64v(&state0), f64v(&conv0));
        let wa = chain(&ins_a, 3, &mut st, &mut cv);
        let h3 = st.clone();
        let wb = chain(&ins, MM, &mut st, &mut cv);
        let (l0, l1, out) = (rd(&lg[0]), rd(&lg[1]), rd(&d_out));
        let lr = GDN_LAZY_LOG_ROW;
        for (t, (_, _, _, l)) in wa.iter().enumerate() {
            gh_check(&format!("[lazy] launch-1 log row {t}"), &l0[t * lr..(t + 1) * lr], l, &mut worst);
        }
        gh_check("[lazy] launch-1 state_final (after 3 rows)", &rd(&d_fin1), &h3, &mut worst);
        gh_check("[lazy] state_base after the 3-row replay (write_base)", &rd(&d_base), &h3, &mut worst);
        for (t, (o, _, c, l)) in wb.iter().enumerate() {
            gh_check(&format!("[lazy] m=8 out row {t}"), &out[t * GH_HID..(t + 1) * GH_HID], o, &mut worst);
            gh_check(&format!("[lazy] m=8 conv_out[{t}]"), &rd(&cv2[t]), c, &mut worst);
            gh_check(&format!("[lazy] m=8 log row {t}"), &l1[t * lr..(t + 1) * lr], l, &mut worst);
        }
        gh_check("[lazy] m=8 state_final (3 replayed + 8 rows)", &rd(&d_fin2), &st, &mut worst);

        // Row m-invariance (bitwise): the n_rep 3 replay + m' rows (m' = 2..8) from the initial base, rows >= m' of
        // the inputs perturbed, vs the m = 8 call: out rows t < m', conv_out[t] and log rows t equal bitwise.
        let lgw = gpu.alloc::<f32>(GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS).unwrap();
        let inv_call = |mp: usize, src: &[DeviceBuffer<f32>]| -> (Vec<f32>, Vec<Vec<f32>>, Vec<f32>) {
            let base = upf(&state0);
            let fin = gpu.alloc::<f32>(state0.len()).unwrap();
            let (mut ci, mut co) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
            for t in 0..mp {
                ci[t] = if t == 0 { cv_slot[2].as_ptr() } else { cv2[t - 1].as_ptr() };
                co[t] = cv2[t].as_mut_ptr();
            }
            let rc = unsafe {
                laiath_qwen4moe_gdn_core1_rows_lazy(
                    src[0].as_ptr(), src[1].as_ptr(), src[2].as_ptr(), src[3].as_ptr(), ci.as_ptr(), co.as_ptr(),
                    base.as_mut_ptr(), fin.as_mut_ptr(), lg[0].as_ptr(), lgw.as_mut_ptr(), 3, 0, 0, d_cw.as_ptr(),
                    d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(), d_out.as_mut_ptr(),
                    d_o.as_mut_ptr(), d_part.as_mut_ptr(), mp as i32, GH_NQK as i32, GH_NV as i32, GH_SK as i32,
                    GH_HID as i32)
            };
            assert_eq!(rc, 0, "[m-invariance] m'={mp} rc={rc}");
            gpu.sync();
            (rd(&d_out)[..mp * GH_HID].to_vec(), (0..mp).map(|t| rd(&cv2[t])).collect(),
             rd(&lgw)[..mp * GDN_LAZY_LOG_ROW].to_vec())
        };
        let (o8, c8, l8) = inv_call(MM, &d_in);
        let same = |a: &[f32], b: &[f32]| a.len() <= b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for mp in 2..MM {
            let pert: Vec<_> = ins.iter().enumerate().map(|(k, v)| {
                let w = v.len() / MM;
                let mut p = v.clone();
                for x in &mut p[mp * w..] {
                    *x = if k == 0 { -*x * 1.5 } else { *x * 0.5 + 0.25 };
                }
                upf(&p)
            }).collect();
            let (o, c, l) = inv_call(mp, &pert);
            assert!(same(&o, &o8), "[chunk={chunk}] m'={mp}: out rows differ from the m={MM} call");
            for t in 0..mp {
                assert!(same(&c[t], &c8[t]), "[chunk={chunk}] m'={mp}: conv_out[{t}] differs from the m={MM} call");
            }
            assert!(same(&l, &l8), "[chunk={chunk}] m'={mp}: log rows differ from the m={MM} call");
        }
        println!("GDN-CORE1-LAZY chunk={chunk}: row m-invariance (m' 2..{} vs {MM}, rows >= m' perturbed) bitwise OK",
                 MM - 1);
    }
    println!("*** PASS qwen4moe gdn_core1_rows / _lazy vs f64 host ref (m 2,5,6,7,8; lazy n_rep 3 + m 8): \
              worst cosine {:.7}, worst max_rel {:.3e} ***", worst.0, worst.1);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdnv_f32_batch_n_m_matches_reference() {
    use laiath_kernels::gated_delta_net as gdn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (KB_D as f32).sqrt();

    // Entry guards (no launch).
    {
        let b = gpu.alloc::<f32>(16).expect("alloc guard");
        let p = kb_ptrs(&gpu, &[b.as_mut_ptr()]);
        let iv = kb_i32(&gpu, &[1, 0]);
        let pp = p.as_ptr() as *const *mut f32;
        let nv = KB_NV as i32;
        let nqk = KB_NQK as i32;
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n(b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(),
                pp, std::ptr::null(), b.as_mut_ptr(), iv.as_ptr(), iv.as_ptr(), 1, nv, nqk, 64, 128, scale)
        };
        assert_eq!(rc, -1, "s_k=64 must be rejected");
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n(b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(),
                std::ptr::null(), std::ptr::null(), b.as_mut_ptr(), iv.as_ptr(), iv.as_ptr(), 1, nv, nqk, 128, 128, scale)
        };
        assert_eq!(rc, -1, "null state_ptrs must be rejected");
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n(b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(),
                pp, std::ptr::null(), b.as_mut_ptr(), iv.as_ptr(), iv.as_ptr(), 0, nv, nqk, 128, 128, scale)
        };
        assert_eq!(rc, 0, "batch_n=0 is a no-op");
    }

    // N = 1: the batched entry equals the solo verify_f32 entry bit for bit.
    for (i, m) in [1usize, 4, 8].into_iter().enumerate() {
        kb_gdn_case(&gpu, &[m], KbSnap::All, false, 0x10 + i as u64);
    }
    // Ragged N x M (M = 1 rows included), every snapshot mode.
    let ragged = [1usize, 3, 8, 2, 5, 4];
    let (inp, dst) = kb_gdn_case(&gpu, &ragged, KbSnap::All, false, 0x20);
    kb_gdn_case(&gpu, &ragged, KbSnap::Mixed, false, 0x21);
    kb_gdn_case(&gpu, &ragged, KbSnap::None, false, 0x22);
    // AR step: seq_q = 1, null snapshot array vs the solo AR entry.
    kb_gdn_case(&gpu, &[1usize; 6], KbSnap::None, true, 0x30);

    // t269 `_skipfinal`: null snapshot array rejected; aliased live row bit-equal to the plain entry.
    {
        let b = gpu.alloc::<f32>(16).expect("alloc guard");
        let p = kb_ptrs(&gpu, &[b.as_mut_ptr()]);
        let iv = kb_i32(&gpu, &[1, 0]);
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(),
                p.as_ptr() as *const *mut f32, std::ptr::null(), b.as_mut_ptr(), iv.as_ptr(), iv.as_ptr(),
                1, KB_NV as i32, KB_NQK as i32, 128, 128, scale)
        };
        assert_eq!(rc, -1, "skipfinal with a null snapshot array must be rejected");
    }
    kb_gdn_skipfinal_case(&gpu, &[2usize, 3, 4, 2], KbSnap::All, 0x40);
    kb_gdn_skipfinal_case(&gpu, &ragged, KbSnap::All, 0x41);
    kb_gdn_skipfinal_case(&gpu, &ragged, KbSnap::Mixed, 0x42);

    // f64 CPU oracle on the ragged case.
    let cpu = kb_gdn_cpu(&inp, &ragged);
    let gpu_f: Vec<f32> = dst.iter().map(|b| f32::from_bits(*b)).collect();
    assert!(gpu_f.iter().all(|x| x.is_finite()), "non-finite GDN output");
    let max_ref = cpu.iter().fold(0f64, |a, x| a.max(x.abs()));
    let max_abs = gpu_f.iter().zip(&cpu).fold(0f64, |a, (g, c)| a.max((*g as f64 - c).abs()));
    let cpu_f: Vec<f32> = cpu.iter().map(|x| *x as f32).collect();
    let cs = cossim_f32(&gpu_f, &cpu_f);
    println!("KB1 GDN vs f64 CPU oracle: max_abs={max_abs:.3e} max_ref={max_ref:.3e} cossim={cs:.8}");
    assert!(max_abs <= 1e-4 * max_ref.max(1.0), "GDN max_abs {max_abs} vs CPU oracle too large");
    assert!(cs >= 0.99999, "GDN cossim {cs} < 0.99999");
    println!("*** PASS (laiath_esimd_gated_delta_net_verify_f32_batch_n == solo route per row) ***");
}

// t309 (kernel-design/gdn-deferred-replay.md 5): deferred-replay entry
// `laiath_esimd_gated_delta_net_verify_f32_batch_n_replay` vs the plain batched entry with
// per-token snapshots (bitwise; shared fixture with gpu_gdn_replay_bits_test.rs).
#[allow(dead_code)]
mod gdn_replay_fx {
    include!("fixtures/gdn_replay_fixture.rs");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdnv_f32_batch_n_replay_matches_snapshot() {
    let gpu = GpuDevice::init().expect("GPU init");
    let seq0 = gdn_replay_fx::CASES[1];
    let seq1 = gdn_replay_fx::CASES[2];
    let rep = gdn_replay_fx::check_case(&gpu, &seq0, &seq1, 0x3091);
    println!("*** PASS (gdn replay == snapshot oracle, bitwise) {rep:?} ***");
}

struct KbConvIn {
    input: Vec<f32>,
    weight: Vec<f32>,
    st0: Vec<Vec<f32>>,
}

struct KbConvOut {
    out: Vec<u32>,
    pertok: Vec<Vec<u32>>,
    fin: Vec<Vec<u32>>,
}

fn kb_conv_inputs(seq: &[usize], seed: u64) -> KbConvIn {
    let c = KB_CONV_C;
    let rows: usize = seq.iter().sum();
    let mut r = KbRng(0x4B42_3200 ^ seed);
    KbConvIn {
        input: (0..rows * c).map(|_| 4.0 * r.unit() - 2.0).collect(),
        weight: (0..c * 4).map(|_| r.unit() - 0.5).collect(),
        st0: seq.iter().map(|_| (0..c * 3).map(|_| 4.0 * r.unit() - 2.0).collect()).collect(),
    }
}

/// Solo reference: the per-token `laiath_conv1d_decode_silu` loop.
fn kb_conv_solo(gpu: &GpuDevice, inp: &KbConvIn, seq: &[usize]) -> KbConvOut {
    use laiath_kernels::elementwise_q4_0 as ew;
    let c = KB_CONV_C;
    let cs = c * 3;
    let rows: usize = seq.iter().sum();
    let d_in = kb_upload(gpu, &inp.input);
    let d_w = kb_upload(gpu, &inp.weight);
    let d_out = kb_upload(gpu, &vec![f32::NAN; rows * c]);
    let mut pertok = Vec::new();
    let mut fin = Vec::new();
    let mut off = 0usize;
    for (s, &m) in seq.iter().enumerate() {
        let d_st = kb_upload(gpu, &inp.st0[s]);
        let d_pt = gpu.alloc::<f32>(m * cs).expect("alloc");
        for t in 0..m {
            let src = if t == 0 { d_st.as_ptr() } else { unsafe { d_pt.as_ptr().add((t - 1) * cs) } };
            let rc = unsafe {
                ew::laiath_conv1d_decode_silu(src, d_in.as_ptr().add((off + t) * c), d_w.as_ptr(),
                    d_out.as_mut_ptr().add((off + t) * c), d_pt.as_mut_ptr().add(t * cs), c as i32)
            };
            assert_eq!(rc, 0, "solo conv rc={rc}");
        }
        gpu.sync();
        let pt = kb_bits(&d_pt, 0, m * cs);
        fin.push(pt[(m - 1) * cs..].to_vec());
        pertok.push(pt);
        off += m;
    }
    KbConvOut { out: kb_bits(&d_out, 0, rows * c), pertok, fin }
}

struct KbConvRig {
    seq: Vec<usize>,
    m_cap: usize,
    perm: Vec<usize>,
    d_in: KbBuf<f32>,
    d_w: KbBuf<f32>,
    d_out: KbBuf<f32>,
    d_state: KbBuf<f32>,
    d_pool: KbBuf<f32>,
    d_state_ptrs: KbBuf<u64>,
    d_pt_ptrs: Option<KbBuf<u64>>,
    d_seq: KbBuf<i32>,
    d_cum: KbBuf<i32>,
    pt_on: Vec<bool>,
}

fn kb_conv_rig(gpu: &GpuDevice, inp: &KbConvIn, seq: &[usize], mode: KbSnap) -> KbConvRig {
    let c = KB_CONV_C;
    let cs = c * 3;
    let n = seq.len();
    let rows: usize = seq.iter().sum();
    let m_cap = *seq.iter().max().unwrap_or(&1);
    let perm: Vec<usize> = (0..n).rev().collect();
    let d_state = gpu.alloc::<f32>(n * cs).expect("alloc");
    let d_pool = gpu.alloc::<f32>(n * m_cap * cs).expect("alloc");
    let pt_on: Vec<bool> = (0..n)
        .map(|s| match mode {
            KbSnap::All => true,
            KbSnap::None => false,
            KbSnap::Mixed => s % 2 == 1,
        })
        .collect();
    let st_ptrs: Vec<*mut f32> = (0..n).map(|s| unsafe { d_state.as_mut_ptr().add(perm[s] * cs) }).collect();
    let pt_ptrs: Vec<*mut f32> = (0..n)
        .map(|s| {
            if pt_on[s] {
                unsafe { d_pool.as_mut_ptr().add(perm[s] * m_cap * cs) }
            } else {
                std::ptr::null_mut()
            }
        })
        .collect();
    let d_state_ptrs = kb_ptrs(gpu, &st_ptrs);
    let d_pt_ptrs = if mode == KbSnap::None { None } else { Some(kb_ptrs(gpu, &pt_ptrs)) };
    let seq_i: Vec<i32> = seq.iter().map(|&m| m as i32).collect();
    KbConvRig {
        seq: seq.to_vec(),
        m_cap,
        perm,
        d_in: kb_upload(gpu, &inp.input),
        d_w: kb_upload(gpu, &inp.weight),
        d_out: gpu.alloc::<f32>(rows * c).expect("alloc"),
        d_state,
        d_pool,
        d_state_ptrs,
        d_pt_ptrs,
        d_seq: kb_i32(gpu, &seq_i),
        d_cum: kb_i32(gpu, &kb_cumsum(seq)),
        pt_on,
    }
}

impl KbConvRig {
    fn launch(&self, gpu: &GpuDevice, st0: &[Vec<f32>]) -> KbConvOut {
        use laiath_kernels::elementwise_q4_0 as ew;
        let c = KB_CONV_C;
        let cs = c * 3;
        let n = self.seq.len();
        let rows: usize = self.seq.iter().sum();
        let mut h = vec![0f32; n * cs];
        for s in 0..n {
            h[self.perm[s] * cs..(self.perm[s] + 1) * cs].copy_from_slice(&st0[s]);
        }
        self.d_state.copy_from_host(&h).expect("h2d state");
        let pt_arr = self
            .d_pt_ptrs
            .as_ref()
            .map(|p| p.as_ptr() as *const *mut f32)
            .unwrap_or(std::ptr::null());
        let rc = unsafe {
            ew::laiath_conv1d_decode_silu_batch_n(
                self.d_state_ptrs.as_ptr() as *const *mut f32, pt_arr, self.d_in.as_ptr(), self.d_w.as_ptr(),
                self.d_out.as_mut_ptr(), self.d_seq.as_ptr(), self.d_cum.as_ptr(), n as i32, c as i32)
        };
        assert_eq!(rc, 0, "batch_n conv rc={rc} seq={:?}", self.seq);
        gpu.sync();
        let mut hp = vec![0f32; n * self.m_cap * cs];
        self.d_pool.copy_to_host(&mut hp).expect("d2h pool");
        let mut hs = vec![0f32; n * cs];
        self.d_state.copy_to_host(&mut hs).expect("d2h state");
        let pertok = (0..n)
            .map(|s| {
                let base = self.perm[s] * self.m_cap * cs;
                hp[base..base + self.m_cap * cs].iter().map(|x| x.to_bits()).collect()
            })
            .collect();
        let fin = (0..n)
            .map(|s| hs[self.perm[s] * cs..(self.perm[s] + 1) * cs].iter().map(|x| x.to_bits()).collect())
            .collect();
        KbConvOut { out: kb_bits(&self.d_out, 0, rows * c), pertok, fin }
    }
}

fn kb_conv_case(gpu: &GpuDevice, seq: &[usize], mode: KbSnap, seed: u64) -> (KbConvIn, Vec<u32>) {
    let c = KB_CONV_C;
    let cs = c * 3;
    let inp = kb_conv_inputs(seq, seed);
    let solo = kb_conv_solo(gpu, &inp, seq);
    let rig = kb_conv_rig(gpu, &inp, seq, mode);
    rig.d_out.copy_from_host(&vec![f32::NAN; rig.d_out.len()]).expect("poison out");
    rig.d_pool.copy_from_host(&vec![f32::NAN; rig.d_pool.len()]).expect("poison pool");
    let cand = rig.launch(gpu, &inp.st0);
    if let Some(i) = kb_first_diff(&cand.out, &solo.out) {
        panic!(
            "conv seq={seq:?} mode={mode:?} out differs at row {} ch {}: {} vs solo {}",
            i / c, i % c, f32::from_bits(cand.out[i]), f32::from_bits(solo.out[i])
        );
    }
    for (s, &m) in seq.iter().enumerate() {
        assert!(cand.fin[s] == solo.fin[s], "conv seq={seq:?} mode={mode:?} session {s} final window != solo row m-1");
        let pt = &cand.pertok[s];
        if rig.pt_on[s] {
            if let Some(i) = kb_first_diff(&pt[..m * cs], &solo.pertok[s]) {
                panic!(
                    "conv seq={seq:?} mode={mode:?} session {s} per-token row {} differs at ch {} tap {}",
                    i / cs, (i % cs) / 3, i % 3
                );
            }
            assert!(
                pt[m * cs..].iter().all(|b| f32::from_bits(*b).is_nan()),
                "conv seq={seq:?} session {s}: store past seq_q into the pool slot"
            );
        } else {
            assert!(
                pt.iter().all(|b| f32::from_bits(*b).is_nan()),
                "conv seq={seq:?} mode={mode:?} session {s}: per-token row written through a null entry"
            );
        }
    }
    println!("KB2 conv seq={seq:?} mode={mode:?}: bitwise=1 (out, per-token rows, final window)");
    let out = cand.out;
    (inp, out)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn conv_f32_batch_n_m_matches_reference() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let c = KB_CONV_C;

    // Entry guards (no launch).
    {
        let b = gpu.alloc::<f32>(16).expect("alloc guard");
        let iv = kb_i32(&gpu, &[1, 0]);
        let rc = unsafe {
            ew::laiath_conv1d_decode_silu_batch_n(std::ptr::null(), std::ptr::null(), b.as_ptr(), b.as_ptr(),
                b.as_mut_ptr(), iv.as_ptr(), iv.as_ptr(), 1, 4)
        };
        assert_eq!(rc, -1, "null conv_state_ptrs must be rejected");
        let p = kb_ptrs(&gpu, &[b.as_mut_ptr()]);
        let rc = unsafe {
            ew::laiath_conv1d_decode_silu_batch_n(p.as_ptr() as *const *mut f32, std::ptr::null(), b.as_ptr(), b.as_ptr(),
                b.as_mut_ptr(), iv.as_ptr(), iv.as_ptr(), 1, 0)
        };
        assert_eq!(rc, -1, "channels=0 must be rejected");
        let rc = unsafe {
            ew::laiath_conv1d_decode_silu_batch_n(p.as_ptr() as *const *mut f32, std::ptr::null(), b.as_ptr(), b.as_ptr(),
                b.as_mut_ptr(), iv.as_ptr(), iv.as_ptr(), 0, 4)
        };
        assert_eq!(rc, 0, "batch_n=0 is a no-op");
    }

    for (i, m) in [1usize, 5].into_iter().enumerate() {
        kb_conv_case(&gpu, &[m], KbSnap::All, 0x10 + i as u64);
    }
    let ragged = [1usize, 3, 8, 2, 5, 4];
    let (inp, out) = kb_conv_case(&gpu, &ragged, KbSnap::All, 0x20);
    kb_conv_case(&gpu, &ragged, KbSnap::Mixed, 0x21);
    kb_conv_case(&gpu, &ragged, KbSnap::None, 0x22);
    // AR step (seq_q = 1, no per-token rows): final window = solo in-place update.
    kb_conv_case(&gpu, &[1usize; 6], KbSnap::None, 0x30);

    // f64 CPU oracle on the ragged case.
    let mut max_abs = 0f64;
    let mut max_ref = 0f64;
    let mut off = 0usize;
    for (s, &m) in ragged.iter().enumerate() {
        for ch in 0..c {
            let st = &inp.st0[s];
            let mut win = [st[ch * 3] as f64, st[ch * 3 + 1] as f64, st[ch * 3 + 2] as f64];
            let w = &inp.weight[ch * 4..ch * 4 + 4];
            for j in 0..m {
                let x = inp.input[(off + j) * c + ch] as f64;
                let acc = w[0] as f64 * win[0] + w[1] as f64 * win[1] + w[2] as f64 * win[2] + w[3] as f64 * x;
                let y = acc / (1.0 + (-acc).exp());
                let g = f32::from_bits(out[(off + j) * c + ch]) as f64;
                max_abs = max_abs.max((g - y).abs());
                max_ref = max_ref.max(y.abs());
                win = [win[1], win[2], x];
            }
        }
        off += m;
    }
    println!("KB2 conv vs f64 CPU oracle: max_abs={max_abs:.3e} max_ref={max_ref:.3e}");
    assert!(max_abs <= 1e-5 * max_ref.max(1.0), "conv max_abs {max_abs} vs CPU oracle too large");
    println!("*** PASS (laiath_conv1d_decode_silu_batch_n == solo per-token loop per row) ***");
}

/// In-file run-to-run repeat of both batched kernels: 3 launches each from the
/// same inputs (states reset; output / pool buffers NOT reset between runs) must
/// give bit-identical dst / out, snapshots / per-token rows and final states.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rot_cb_kernels_r2r_repeat() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let seq = [2usize, 8, 1, 5];
    let gi = kb_gdn_inputs(&seq, 0x40);
    let gr = kb_gdn_rig(&gpu, &gi, &seq, KbSnap::All);
    let g0 = gr.launch(&gpu, &gi.st0);
    for run in 1..3 {
        let gx = gr.launch(&gpu, &gi.st0);
        assert!(gx.dst == g0.dst && gx.snaps == g0.snaps && gx.fin == g0.fin, "KB1 GDN run {run} differs from run 0");
    }
    let ci = kb_conv_inputs(&seq, 0x41);
    let cr = kb_conv_rig(&gpu, &ci, &seq, KbSnap::All);
    let c0 = cr.launch(&gpu, &ci.st0);
    for run in 1..3 {
        let cx = cr.launch(&gpu, &ci.st0);
        assert!(cx.out == c0.out && cx.pertok == c0.pertok && cx.fin == c0.fin, "KB2 conv run {run} differs from run 0");
    }
    println!("*** PASS (KB1 + KB2 bit-identical across 3 runs) ***");
}

/// KB4: `laiath_qkv_split_expand_m` (one launch over m rows) must equal the solo
/// `laiath_qkv_split_expand` on every row bit for bit, and a CPU copy reference.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qkv_split_expand_m_matches_solo() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (nqk, nv, sk) = (KB_NQK, KB_NV, KB_D);
    let qkv_dim = 2 * nqk * sk + nv * sk;
    let o = nv * sk;
    // Guards: bad args -> -4, m == 0 -> 0, nothing written.
    let d_in = kb_upload(&gpu, &vec![1.0f32; qkv_dim]);
    let d_q = kb_upload(&gpu, &vec![f32::NAN; o]);
    let (pi, pq) = (d_in.as_ptr(), d_q.as_mut_ptr());
    unsafe {
        assert_eq!(ew::laiath_qkv_split_expand_m(pi, pq, pq, pq, nqk as i32, nv as i32, sk as i32, -1), -4);
        assert_eq!(ew::laiath_qkv_split_expand_m(std::ptr::null(), pq, pq, pq, nqk as i32, nv as i32, sk as i32, 1), -4);
        assert_eq!(ew::laiath_qkv_split_expand_m(pi, pq, pq, pq, 5, nv as i32, sk as i32, 1), -4);
        assert_eq!(ew::laiath_qkv_split_expand_m(pi, pq, pq, pq, nqk as i32, nv as i32, 0, 1), -4);
        assert_eq!(ew::laiath_qkv_split_expand_m(pi, pq, pq, pq, nqk as i32, nv as i32, sk as i32, 0), 0);
    }
    gpu.sync();
    assert!(kb_bits(&d_q, 0, o).iter().all(|b| f32::from_bits(*b).is_nan()), "m=0 wrote output");

    for (ci, &m) in [1usize, 3, 8, 17].iter().enumerate() {
        let mut r = KbRng(0x4B44_0000 ^ ci as u64);
        let h: Vec<f32> = (0..m * qkv_dim).map(|_| 4.0 * r.unit() - 2.0).collect();
        let d_x = kb_upload(&gpu, &h);
        let nan = vec![f32::NAN; m * o];
        let (bq, bk, bv) = (kb_upload(&gpu, &nan), kb_upload(&gpu, &nan), kb_upload(&gpu, &nan));
        let rc = unsafe {
            ew::laiath_qkv_split_expand_m(d_x.as_ptr(), bq.as_mut_ptr(), bk.as_mut_ptr(), bv.as_mut_ptr(), nqk as i32, nv as i32, sk as i32, m as i32)
        };
        assert_eq!(rc, 0, "qkv_split_expand_m rc");
        gpu.sync();
        let (gq, gk, gv) = (kb_bits(&bq, 0, m * o), kb_bits(&bk, 0, m * o), kb_bits(&bv, 0, m * o));
        // Solo per row.
        let (sq, sk_, sv) = (kb_upload(&gpu, &vec![f32::NAN; o]), kb_upload(&gpu, &vec![f32::NAN; o]), kb_upload(&gpu, &vec![f32::NAN; o]));
        for t in 0..m {
            let rc = unsafe {
                ew::laiath_qkv_split_expand(d_x.as_ptr().add(t * qkv_dim), sq.as_mut_ptr(), sk_.as_mut_ptr(), sv.as_mut_ptr(), nqk as i32, nv as i32, sk as i32)
            };
            assert_eq!(rc, 0, "solo rc");
            gpu.sync();
            for (name, g, s) in [("q", &gq, &sq), ("k", &gk, &sk_), ("v", &gv, &sv)] {
                let sb = kb_bits(s, 0, o);
                if let Some(i) = kb_first_diff(&g[t * o..(t + 1) * o], &sb) {
                    panic!("KB4 m={m} row {t} {name}[{i}] batched {:#x} != solo {:#x}", g[t * o + i], sb[i]);
                }
            }
        }
        // CPU copy reference.
        for t in 0..m {
            let x = &h[t * qkv_dim..(t + 1) * qkv_dim];
            for i in 0..o {
                let (head, dim) = ((i / sk) % nqk, i % sk);
                assert_eq!(gq[t * o + i], x[head * sk + dim].to_bits(), "KB4 q cpu m={m} t={t} i={i}");
                assert_eq!(gk[t * o + i], x[nqk * sk + head * sk + dim].to_bits(), "KB4 k cpu m={m} t={t} i={i}");
                assert_eq!(gv[t * o + i], x[2 * nqk * sk + i].to_bits(), "KB4 v cpu m={m} t={t} i={i}");
            }
        }
        println!("KB4 m={m}: per-row bit-equal to solo and CPU copy");
    }
    println!("*** PASS (laiath_qkv_split_expand_m == solo per row) ***");
}

/// KB5: `laiath_matvec_f32_m` (one launch over m rows) must equal the solo
/// `laiath_matvec_f32` on every row bit for bit (K-split path ncols%64==0 and
/// scalar path otherwise), and an f64 CPU oracle within f32 tolerance.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn matvec_f32_m_matches_solo() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // Guards.
    let d1 = kb_upload(&gpu, &vec![1.0f32; 64]);
    let d_o = kb_upload(&gpu, &vec![f32::NAN; 64]);
    unsafe {
        assert_eq!(ew::laiath_matvec_f32_m(d1.as_ptr(), d1.as_ptr(), d_o.as_mut_ptr(), -1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m(std::ptr::null(), d1.as_ptr(), d_o.as_mut_ptr(), 1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m(d1.as_ptr(), d1.as_ptr(), d_o.as_mut_ptr(), 1, 0, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m(d1.as_ptr(), d1.as_ptr(), d_o.as_mut_ptr(), 1, 1, 0), -4);
        assert_eq!(ew::laiath_matvec_f32_m(d1.as_ptr(), d1.as_ptr(), d_o.as_mut_ptr(), 0, 1, 64), 0);
    }
    gpu.sync();
    assert!(kb_bits(&d_o, 0, 64).iter().all(|b| f32::from_bits(*b).is_nan()), "m=0 wrote output");

    // (nrows, ncols): Bonsai alpha/beta [48 x 5120] (K-split), plus scalar-path shapes, plus the
    // ncols == 64 t2d path (5 x 64: nrows % 4 != 0, so tokens >= 1 take the scalar store;
    // 2304 x 64: inkling2 MessageGate forget/gain, every token block-stored).
    let shapes = [(KB_NV, 5120usize), (KB_NV, 1000), (37, 255), (5, 64), (2304, 64)];
    let ms = [1usize, 2, 5, 16, 64];
    for (si, &(nrows, ncols)) in shapes.iter().enumerate() {
        let mut r = KbRng(0x4B45_0000 ^ si as u64);
        let w: Vec<f32> = (0..nrows * ncols).map(|_| r.unit() - 0.5).collect();
        let d_w = kb_upload(&gpu, &w);
        let mmax = *ms.iter().max().unwrap();
        let x: Vec<f32> = (0..mmax * ncols).map(|_| 4.0 * r.unit() - 2.0).collect();
        let d_x = kb_upload(&gpu, &x);
        // Solo reference per row (computed once for mmax rows).
        let d_s = kb_upload(&gpu, &vec![f32::NAN; nrows]);
        let mut solo: Vec<Vec<u32>> = Vec::with_capacity(mmax);
        for t in 0..mmax {
            let rc = unsafe { ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr().add(t * ncols), d_s.as_mut_ptr(), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0, "solo matvec rc");
            gpu.sync();
            solo.push(kb_bits(&d_s, 0, nrows));
        }
        let (mut max_abs, mut max_ref) = (0f64, 0f64);
        for &m in &ms {
            let d_y = kb_upload(&gpu, &vec![f32::NAN; m * nrows + 7]);
            let rc = unsafe { ew::laiath_matvec_f32_m(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) };
            assert_eq!(rc, 0, "matvec_f32_m rc");
            gpu.sync();
            let all = kb_bits(&d_y, 0, m * nrows + 7);
            assert!(all[m * nrows..].iter().all(|b| f32::from_bits(*b).is_nan()), "KB5 store past m*nrows ({nrows}x{ncols} m={m})");
            for t in 0..m {
                if let Some(i) = kb_first_diff(&all[t * nrows..(t + 1) * nrows], &solo[t]) {
                    panic!("KB5 {nrows}x{ncols} m={m} row {t} out[{i}] batched {:#x} != solo {:#x}", all[t * nrows + i], solo[t][i]);
                }
                for j in 0..nrows {
                    let refv: f64 = (0..ncols).map(|c| w[j * ncols + c] as f64 * x[t * ncols + c] as f64).sum();
                    let got = f32::from_bits(all[t * nrows + j]) as f64;
                    max_abs = max_abs.max((got - refv).abs());
                    max_ref = max_ref.max(refv.abs());
                }
            }
        }
        println!("KB5 {nrows}x{ncols}: per-row bit-equal to solo for m in {ms:?}; vs f64 oracle max_abs={max_abs:.3e} max_ref={max_ref:.3e}");
        assert!(max_abs <= 1e-5 * (ncols as f64).sqrt() * max_ref.max(1.0), "KB5 {nrows}x{ncols} oracle max_abs {max_abs} too large");
        if ncols == 64 {
            // Unaligned output (base + 4 B): solo falls back to K-split, and so must every token of _m.
            let d_su = kb_upload(&gpu, &vec![f32::NAN; nrows + 1]);
            let mut solo_u: Vec<Vec<u32>> = Vec::with_capacity(mmax);
            for t in 0..mmax {
                let rc = unsafe { ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr().add(t * ncols), d_su.as_mut_ptr().add(1), nrows as i32, ncols as i32) };
                assert_eq!(rc, 0, "solo matvec rc (unaligned out)");
                gpu.sync();
                solo_u.push(kb_bits(&d_su, 1, nrows));
            }
            for &m in &ms {
                let d_y = kb_upload(&gpu, &vec![f32::NAN; m * nrows + 8]);
                let rc = unsafe { ew::laiath_matvec_f32_m(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr().add(1), m as i32, nrows as i32, ncols as i32) };
                assert_eq!(rc, 0, "matvec_f32_m rc (unaligned out)");
                gpu.sync();
                let all = kb_bits(&d_y, 0, m * nrows + 8);
                assert!(f32::from_bits(all[0]).is_nan() && all[1 + m * nrows..].iter().all(|b| f32::from_bits(*b).is_nan()),
                        "KB5 unaligned store outside [1, 1 + m*nrows) ({nrows}x{ncols} m={m})");
                for t in 0..m {
                    let got = &all[1 + t * nrows..1 + (t + 1) * nrows];
                    if let Some(i) = kb_first_diff(got, &solo_u[t]) {
                        panic!("KB5 unaligned {nrows}x{ncols} m={m} row {t} out[{i}] batched {:#x} != solo {:#x}", got[i], solo_u[t][i]);
                    }
                }
            }
            println!("KB5 {nrows}x{ncols} unaligned output: per-row bit-equal to solo (unaligned) for m in {ms:?}");
        }
    }
    println!("*** PASS (laiath_matvec_f32_m == solo laiath_matvec_f32 per row) ***");
}

/// V25 (task 12-08-inkling-2-mini-enable-s2-quality): the `laiath_matvec_f32` ncols == 64
/// rows-in-lanes path (inkling2 MessageGate forget/gain, 2304 x 64) must equal the K-split
/// path bit for bit (the K-split result is what S1 shipped). Reference 1: `laiath_matvec_f32_m`
/// with m = 1 (K-split body). Reference 2: solo `laiath_matvec_f32` with a 4 B offset output
/// (fails the 16 B gate, so it runs the K-split). Shapes: the served 2304 rows, partial last
/// threads (259, 13, 5, 1) and full ones (8, 16). Row 0 has -0.0 weights (all products -0.0: the
/// K-split stores +0.0), the input has -0.0 entries. Also an f64 oracle bound, a NaN sentinel past
/// nrows, and (guideline 9 check, reported, bound only) the batched entries at ncols 64 vs solo:
/// `laiath_matvec_f32_batched` uses its own summation order by design (see KB5's doc).
/// Timing: `matvec_f32_ncols64_device_time` (ignored; run alone, it needs a profiling queue).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn matvec_f32_ncols64_matches_ksplit() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const NC: usize = 64;

    for &nrows in &[2304usize, 259, 13, 8, 5, 1, 16] {
        let mut r = KbRng(0x5625_0000 ^ nrows as u64);
        let mut w: Vec<f32> = (0..nrows * NC).map(|_| r.unit() - 0.5).collect();
        let mut x: Vec<f32> = (0..NC).map(|_| 4.0 * r.unit() - 2.0).collect();
        for c in 0..NC { w[c] = -0.0; }          // row 0: every product is a signed zero
        x[3] = -0.0;
        x[40] = -0.0;
        let (d_w, d_x) = (kb_upload(&gpu, &w), kb_upload(&gpu, &x));
        let d_o = kb_upload(&gpu, &vec![f32::NAN; nrows + 8]);
        let d_ks = kb_upload(&gpu, &vec![f32::NAN; nrows + 8]);
        let d_mis = kb_upload(&gpu, &vec![f32::NAN; nrows + 9]);
        // Positive proof the solo call takes the ncols64 path: its gate is 64 B weight + 16 B output.
        assert_eq!(d_w.as_ptr() as usize & 63, 0, "weight not 64 B aligned: the ncols64 path would not run");
        assert_eq!(d_o.as_ptr() as usize & 15, 0, "output not 16 B aligned: the ncols64 path would not run");
        unsafe {
            assert_eq!(ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr(), d_o.as_mut_ptr(), nrows as i32, NC as i32), 0);
            assert_eq!(ew::laiath_matvec_f32_m(d_w.as_ptr(), d_x.as_ptr(), d_ks.as_mut_ptr(), 1, nrows as i32, NC as i32), 0);
            assert_eq!(ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr(), d_mis.as_mut_ptr().add(1), nrows as i32, NC as i32), 0);
        }
        gpu.sync();
        let got = kb_bits(&d_o, 0, nrows + 8);
        let ks = kb_bits(&d_ks, 0, nrows);
        let mis = kb_bits(&d_mis, 1, nrows);
        assert!(got[nrows..].iter().all(|b| f32::from_bits(*b).is_nan()), "V25 nc64 {nrows}: store past nrows");
        if let Some(i) = kb_first_diff(&got[..nrows], &ks) {
            panic!("V25 nc64 {nrows}x64 out[{i}] ncols64 {:#x} != ksplit_m1 {:#x}", got[i], ks[i]);
        }
        if let Some(i) = kb_first_diff(&got[..nrows], &mis) {
            panic!("V25 nc64 {nrows}x64 out[{i}] ncols64 {:#x} != ksplit_solo {:#x}", got[i], mis[i]);
        }
        assert_eq!(got[0], 0, "V25 nc64 {nrows}: row 0 (all -0.0 products) must store +0.0 as the K-split does");
        let (mut max_abs, mut max_ref) = (0f64, 0f64);
        for j in 0..nrows {
            let refv: f64 = (0..NC).map(|c| w[j * NC + c] as f64 * x[c] as f64).sum();
            max_abs = max_abs.max((f32::from_bits(got[j]) as f64 - refv).abs());
            max_ref = max_ref.max(refv.abs());
        }
        assert!(max_abs <= 1e-5 * (NC as f64).sqrt() * max_ref.max(1.0), "V25 nc64 {nrows} oracle max_abs {max_abs}");
        println!("V25 nc64 {nrows}x64: bit-equal to K-split (m1 and solo); f64 oracle max_abs={max_abs:.3e} max_ref={max_ref:.3e}");
    }

    // Guideline 9 check (reported; bound only): batched entries at ncols 64 vs the solo entry.
    {
        let nrows = 2304usize;
        let mut r = KbRng(0x5625_B000);
        let w: Vec<f32> = (0..nrows * NC).map(|_| r.unit() - 0.5).collect();
        for &m in &[1usize, 4, 16, 64] {
            let x: Vec<f32> = (0..m * NC).map(|_| 4.0 * r.unit() - 2.0).collect();
            let (d_w, d_x) = (kb_upload(&gpu, &w), kb_upload(&gpu, &x));
            let d_b = kb_upload(&gpu, &vec![0f32; m * nrows]);
            let d_t = kb_upload(&gpu, &vec![0f32; m * nrows]);
            let d_s = kb_upload(&gpu, &vec![0f32; nrows]);
            unsafe {
                assert_eq!(ew::laiath_matvec_f32_batched(d_w.as_ptr(), d_x.as_ptr(), d_b.as_mut_ptr(), m as i32, nrows as i32, NC as i32), 0);
                assert_eq!(ew::laiath_matvec_f32_batched_tiled(d_w.as_ptr(), d_x.as_ptr(), d_t.as_mut_ptr(), m as i32, nrows as i32, NC as i32), 0);
            }
            gpu.sync();
            let b = kb_bits(&d_b, 0, m * nrows);
            let t = kb_bits(&d_t, 0, m * nrows);
            let (mut diff_b, mut diff_t, mut max_abs, mut max_ref) = (0usize, 0usize, 0f64, 0f64);
            for tok in 0..m {
                unsafe {
                    assert_eq!(ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr().add(tok * NC), d_s.as_mut_ptr(), nrows as i32, NC as i32), 0);
                }
                gpu.sync();
                let s = kb_bits(&d_s, 0, nrows);
                for j in 0..nrows {
                    let (sv, bv) = (s[j], b[tok * nrows + j]);
                    diff_b += (sv != bv) as usize;
                    diff_t += (sv != t[tok * nrows + j]) as usize;
                    max_abs = max_abs.max((f32::from_bits(sv) as f64 - f32::from_bits(bv) as f64).abs());
                    max_ref = max_ref.max((f32::from_bits(sv) as f64).abs());
                }
            }
            println!("V25 nc64 G9 2304x64 m={m}: solo vs batched bit_diff={diff_b}/{} solo vs batched_tiled bit_diff={diff_t} max_abs={max_abs:.3e} max_ref={max_ref:.3e}", m * nrows);
            assert!(max_abs <= 2e-5 * (NC as f64).sqrt() * max_ref.max(1.0), "V25 G9 m={m} solo vs batched max_abs {max_abs}");
        }
    }
    println!("*** PASS (laiath_matvec_f32 ncols64 == K-split bit for bit) ***");
}

/// K-T1 (S4 perf round 7, C2 guard): `laiath_matvec_f32_m` at ncols == 64 (the m-row t2d body
/// `submit_matvec_f32_ncols64_t2d_esimd_m`, which the lockstep MessageGate forget/gain use) must equal the solo
/// `laiath_matvec_f32` (ncols64 path) on every row of every token, bit for bit, for m = 1..8
/// with distinct per-token inputs. Shapes: the served MessageGate forget/gain 2304 x 64, partial
/// last threads (259, 13, 5, 1) and full ones (8, 16). Weight row 0 is all -0.0 and the inputs
/// carry -0.0 entries (the V25 signed-zero case: the fold stores +0.0). Output aligned (16 B:
/// t2d body) and +4 B (both take the K-split body); NaN sentinel past m*nrows; f64 oracle bound.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn matvec_f32_m_ncols64_matches_solo_rows() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const NC: usize = 64;
    const MMAX: usize = 8;
    for &nrows in &[2304usize, 259, 13, 8, 5, 1, 16] {
        let mut r = KbRng(0x4B54_0700 ^ nrows as u64);
        let mut w: Vec<f32> = (0..nrows * NC).map(|_| r.unit() - 0.5).collect();
        for c in 0..NC { w[c] = -0.0; }
        let mut x: Vec<f32> = (0..MMAX * NC).map(|_| 4.0 * r.unit() - 2.0).collect();
        for t in 0..MMAX {
            x[t * NC + (3 + t) % NC] = -0.0;
            x[t * NC + (40 + 5 * t) % NC] = -0.0;
        }
        let (d_w, d_x) = (kb_upload(&gpu, &w), kb_upload(&gpu, &x));
        assert_eq!(d_w.as_ptr() as usize & 63, 0, "weight not 64 B aligned: the ncols64 path would not run");
        // Solo references: aligned output (ncols64 path) and +4 B output (K-split path).
        let d_s = kb_upload(&gpu, &vec![f32::NAN; nrows + 8]);
        let d_su = kb_upload(&gpu, &vec![f32::NAN; nrows + 9]);
        assert_eq!(d_s.as_ptr() as usize & 15, 0, "solo output not 16 B aligned: the ncols64 path would not run");
        let (mut solo, mut solo_u) = (Vec::with_capacity(MMAX), Vec::with_capacity(MMAX));
        for t in 0..MMAX {
            unsafe {
                assert_eq!(ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr().add(t * NC), d_s.as_mut_ptr(), nrows as i32, NC as i32), 0);
                assert_eq!(ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr().add(t * NC), d_su.as_mut_ptr().add(1), nrows as i32, NC as i32), 0);
            }
            gpu.sync();
            solo.push(kb_bits(&d_s, 0, nrows));
            solo_u.push(kb_bits(&d_su, 1, nrows));
            assert_eq!(solo[t][0], 0, "K-T1 {nrows}: solo row 0 (all -0.0 products) must be +0.0");
        }
        let (mut max_abs, mut max_ref) = (0f64, 0f64);
        for m in 1..=MMAX {
            for &off in &[0usize, 1] {
                let d_y = kb_upload(&gpu, &vec![f32::NAN; m * nrows + 9]);
                let base = unsafe { d_y.as_mut_ptr().add(off) };
                assert_eq!((base as usize & 15) == 0, off == 0, "K-T1 output alignment not as intended");
                let rc = unsafe { ew::laiath_matvec_f32_m(d_w.as_ptr(), d_x.as_ptr(), base, m as i32, nrows as i32, NC as i32) };
                assert_eq!(rc, 0, "matvec_f32_m rc");
                gpu.sync();
                let all = kb_bits(&d_y, 0, m * nrows + 9);
                assert!(all[..off].iter().chain(all[off + m * nrows..].iter()).all(|b| f32::from_bits(*b).is_nan()),
                        "K-T1 {nrows}x64 m={m} off={off}: store outside the m*nrows window");
                let refs = if off == 0 { &solo } else { &solo_u };
                for t in 0..m {
                    let got = &all[off + t * nrows..off + (t + 1) * nrows];
                    if let Some(i) = kb_first_diff(got, &refs[t]) {
                        panic!("K-T1 {nrows}x64 m={m} off={off} row {t} out[{i}] _m {:#x} != solo {:#x}", got[i], refs[t][i]);
                    }
                    for j in 0..nrows {
                        let refv: f64 = (0..NC).map(|c| w[j * NC + c] as f64 * x[t * NC + c] as f64).sum();
                        max_abs = max_abs.max((f32::from_bits(got[j]) as f64 - refv).abs());
                        max_ref = max_ref.max(refv.abs());
                    }
                }
            }
        }
        assert!(max_abs <= 1e-5 * (NC as f64).sqrt() * max_ref.max(1.0), "K-T1 {nrows}x64 oracle max_abs {max_abs}");
        println!("K-T1 nc64 {nrows}x64: m=1..{MMAX} aligned and +4 B, every row bit-equal to solo; f64 oracle max_abs={max_abs:.3e} max_ref={max_ref:.3e}");
    }
    println!("*** PASS (laiath_matvec_f32_m ncols64 == solo laiath_matvec_f32 per row) ***");
}

/// V25 perf note (ignored, run alone with `--ignored --exact`: `GpuDevice::init_profiled` must be
/// the first GPU init of the process): device time of `laiath_matvec_f32` at 2304 x 64 on the
/// ncols64 path vs `laiath_matvec_f32_m` m = 1 (the K-split body), median of 200 launches each.
#[test]
#[ignore]
fn matvec_f32_ncols64_device_time() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (nrows, nc) = (2304usize, 64usize);
    let mut r = KbRng(0x5625_7100);
    let w: Vec<f32> = (0..nrows * nc).map(|_| r.unit() - 0.5).collect();
    let x: Vec<f32> = (0..nc).map(|_| 4.0 * r.unit() - 2.0).collect();
    let (d_w, d_x) = (kb_upload(&gpu, &w), kb_upload(&gpu, &x));
    let d_o = kb_upload(&gpu, &vec![0f32; nrows]);
    let med = |f: &dyn Fn() -> i32| -> f64 {
        for _ in 0..50 { assert_eq!(f(), 0); }
        gpu.sync();
        let mut ns: Vec<i64> = (0..200).map(|_| {
            assert_eq!(f(), 0);
            laiath_kernels::dequant::laiath_test_last_kernel_device_ns()
        }).collect();
        assert!(ns.iter().all(|&v| v > 0), "device time unavailable");
        ns.sort_unstable();
        ns[ns.len() / 2] as f64 / 1e3
    };
    let us_nc64 = med(&|| unsafe { ew::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr(), d_o.as_mut_ptr(), nrows as i32, nc as i32) });
    let us_ks = med(&|| unsafe { ew::laiath_matvec_f32_m(d_w.as_ptr(), d_x.as_ptr(), d_o.as_mut_ptr(), 1, nrows as i32, nc as i32) });
    println!("MATVEC-NC64-TIME 2304x64 device_median_us ncols64={us_nc64:.2} ksplit_m1={us_ks:.2} n=200");
}

/// KB5b (t265 glue Stage 3): `laiath_matvec_f32_m2` (alpha + beta in one
/// launch over the same input) must equal two `laiath_matvec_f32_m` calls bit
/// for bit, on the K-split path (Bonsai [48 x 5120]) and the scalar fallback
/// shapes, with no store past m*nrows on either output, plus the arg guards.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn matvec_f32_m2_matches_two_m() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let d1 = kb_upload(&gpu, &vec![1.0f32; 64]);
    let d_a = kb_upload(&gpu, &vec![f32::NAN; 64]);
    let d_b = kb_upload(&gpu, &vec![f32::NAN; 64]);
    unsafe {
        let (w, x, oa, ob) = (d1.as_ptr(), d1.as_ptr(), d_a.as_mut_ptr(), d_b.as_mut_ptr());
        assert_eq!(ew::laiath_matvec_f32_m2(w, w, x, oa, ob, -1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(std::ptr::null(), w, x, oa, ob, 1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(w, std::ptr::null(), x, oa, ob, 1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(w, w, std::ptr::null(), oa, ob, 1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(w, w, x, oa, std::ptr::null_mut(), 1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(w, w, x, oa, oa, 1, 1, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(w, w, x, oa, ob, 1, 0, 64), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(w, w, x, oa, ob, 1, 1, 0), -4);
        assert_eq!(ew::laiath_matvec_f32_m2(w, w, x, oa, ob, 0, 1, 64), 0);
    }
    gpu.sync();
    assert!(kb_bits(&d_a, 0, 64).iter().chain(kb_bits(&d_b, 0, 64).iter()).all(|b| f32::from_bits(*b).is_nan()), "guard wrote output");

    let shapes = [(KB_NV, 5120usize), (KB_NV, 1000), (37, 255), (5, 64), (2304, 64)];
    let ms = [1usize, 2, 5, 12, 16, 64];
    for (si, &(nrows, ncols)) in shapes.iter().enumerate() {
        let mut r = KbRng(0x4B45_B000 ^ si as u64);
        let wa: Vec<f32> = (0..nrows * ncols).map(|_| r.unit() - 0.5).collect();
        let wb: Vec<f32> = (0..nrows * ncols).map(|_| r.unit() - 0.5).collect();
        let (d_wa, d_wb) = (kb_upload(&gpu, &wa), kb_upload(&gpu, &wb));
        let mmax = *ms.iter().max().unwrap();
        let x: Vec<f32> = (0..mmax * ncols).map(|_| 4.0 * r.unit() - 2.0).collect();
        let d_x = kb_upload(&gpu, &x);
        for &m in &ms {
            let n = m * nrows;
            let (d_ra, d_rb) = (kb_upload(&gpu, &vec![f32::NAN; n]), kb_upload(&gpu, &vec![f32::NAN; n]));
            let (d_ya, d_yb) = (kb_upload(&gpu, &vec![f32::NAN; n + 7]), kb_upload(&gpu, &vec![f32::NAN; n + 7]));
            unsafe {
                assert_eq!(ew::laiath_matvec_f32_m(d_wa.as_ptr(), d_x.as_ptr(), d_ra.as_mut_ptr(), m as i32, nrows as i32, ncols as i32), 0);
                assert_eq!(ew::laiath_matvec_f32_m(d_wb.as_ptr(), d_x.as_ptr(), d_rb.as_mut_ptr(), m as i32, nrows as i32, ncols as i32), 0);
                assert_eq!(ew::laiath_matvec_f32_m2(d_wa.as_ptr(), d_wb.as_ptr(), d_x.as_ptr(), d_ya.as_mut_ptr(), d_yb.as_mut_ptr(), m as i32, nrows as i32, ncols as i32), 0);
            }
            gpu.sync();
            for (tag, d_y, d_r) in [("alpha", &d_ya, &d_ra), ("beta", &d_yb, &d_rb)] {
                let got = kb_bits(d_y, 0, n + 7);
                assert!(got[n..].iter().all(|b| f32::from_bits(*b).is_nan()), "KB5b {tag} store past m*nrows ({nrows}x{ncols} m={m})");
                let want = kb_bits(d_r, 0, n);
                if let Some(i) = kb_first_diff(&got[..n], &want) {
                    panic!("KB5b {tag} {nrows}x{ncols} m={m} out[{i}] m2 {:#x} != matvec_f32_m {:#x}", got[i], want[i]);
                }
                assert!(want.iter().all(|b| f32::from_bits(*b).is_finite()), "KB5b {tag} reference not finite");
            }
        }
        println!("KB5b {nrows}x{ncols}: alpha and beta bit-equal to two matvec_f32_m calls for m in {ms:?}");
    }
    println!("*** PASS (laiath_matvec_f32_m2 == 2x laiath_matvec_f32_m) ***");
}

unsafe extern "C" {
    fn laiath_esimd_hadamard_rotate_oop(
        src: *const f32, dst: *mut f32, signs: *const f32, n_rows: i32, width: i32, block: i32,
        inverse: i32, perm_hd: i32, perm_nk: i32, perm_rep: i32,
    ) -> i32;
}

fn frr_up16(gpu: &GpuDevice, h: &[u16]) -> KbBuf<u16> {
    let d = gpu.alloc::<u16>(h.len()).expect("alloc u16");
    d.copy_from_host(h).expect("h2d u16");
    d
}

fn frr_down16(d: &KbBuf<u16>) -> Vec<u16> {
    let mut h = vec![0u16; d.len()];
    d.copy_to_host(&mut h).expect("d2h u16");
    h
}

/// Outputs of one add+RMSNorm(+rotate) run: hidden (in place), normed bf16,
/// normed f32 mirror, rot, add_bf16 (F32ADD only).
struct FrrOut {
    h: Vec<u16>,
    out: Vec<u16>,
    f32: Vec<u32>,
    rot: Vec<u32>,
    ab: Vec<u16>,
}

/// One case of the t265 glue Stage 2 test: `fused` false runs the 2-kernel chain
/// (f32out / f32add_f32out then hadamard_rotate_oop), true the fused `_rot` entry.
#[allow(clippy::too_many_arguments)]
fn frr_run(gpu: &GpuDevice, f32add: bool, fused: bool, h0: &[u16], a16: &[u16], af: &[f32], w: &[f32], signs: &[f32], rows: usize, ncols: usize) -> FrrOut {
    use laiath_kernels::elementwise_q4_0 as ew;
    let n = rows * ncols;
    let dh = frr_up16(gpu, h0);
    let da16 = frr_up16(gpu, a16);
    let daf = kb_upload(gpu, af);
    let dw = kb_upload(gpu, w);
    let ds = kb_upload(gpu, signs);
    let dout = frr_up16(gpu, &vec![0x7FC1u16; n]);
    let dab = frr_up16(gpu, &vec![0x7FC1u16; n]);
    let df = kb_upload(gpu, &vec![f32::from_bits(0x7FC0_0001); n]);
    let drot = kb_upload(gpu, &vec![f32::from_bits(0x7FC0_0002); n + 64]);
    let (r, c) = (rows as i32, ncols as i32);
    unsafe {
        let rc = match (f32add, fused) {
            (false, false) => ew::laiath_fused_add_rms_norm_bf16_f32out(dh.as_mut_ptr(), da16.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), df.as_mut_ptr(), r, c, 1e-6),
            (true, false) => ew::laiath_fused_add_rms_norm_f32add_bf16_f32out(dh.as_mut_ptr(), daf.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), df.as_mut_ptr(), dab.as_mut_ptr(), r, c, 1e-6),
            (false, true) => ew::laiath_fused_add_rms_norm_bf16_f32out_rot(dh.as_mut_ptr(), da16.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), df.as_mut_ptr(), drot.as_mut_ptr(), ds.as_ptr(), r, c, 1e-6),
            (true, true) => ew::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(dh.as_mut_ptr(), daf.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), df.as_mut_ptr(), dab.as_mut_ptr(), drot.as_mut_ptr(), ds.as_ptr(), r, c, 1e-6),
        };
        assert_eq!(rc, 0, "add_rms (f32add={f32add} fused={fused}) {rows}x{ncols} rc");
        if !fused {
            let rc = laiath_esimd_hadamard_rotate_oop(df.as_ptr(), drot.as_mut_ptr(), ds.as_ptr(), r, c, 1024, 0, 0, 0, 0);
            assert_eq!(rc, 0, "rotate_oop {rows}x{ncols} rc");
        }
    }
    gpu.sync();
    let rot_all = kb_bits(&drot, 0, n + 64);
    assert!(rot_all[n..].iter().all(|b| *b == 0x7FC0_0002), "store past rows*ncols in rot (fused={fused} {rows}x{ncols})");
    FrrOut { h: frr_down16(&dh), out: frr_down16(&dout), f32: kb_bits(&df, 0, n), rot: rot_all[..n].to_vec(), ab: frr_down16(&dab) }
}

/// WP-S1p15: the f32add add+norm entries (plain and `_rot`) on the f32 addend `af` must equal
/// the old pair (GPU `laiath_esimd_f32_to_bf16_copy(af)` -> a12, then the bf16 entry on a12)
/// bit for bit on hidden, normed bf16, normed_f32 and rot, and the f32add run must write
/// `add_bf16 == a12`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn fused_add_rms_norm_f32add_matches_copy_bf16() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let ncols = 5120usize;
    for (ci, &rows) in [1usize, 4, 12, 64].iter().enumerate() {
        let n = rows * ncols;
        let mut r = KbRng(0x4B53_1500 ^ ci as u64);
        let bf = |v: f32| (v.to_bits() >> 16) as u16;
        let h0: Vec<u16> = (0..n).map(|_| bf(8.0 * r.unit() - 4.0)).collect();
        let af: Vec<f32> = (0..n).map(|_| 6.0 * r.unit() - 3.0).collect();
        let w: Vec<f32> = (0..ncols).map(|_| 0.5 + r.unit()).collect();
        let signs: Vec<f32> = (0..ncols).map(|_| if r.unit() < 0.5 { 1.0 } else { -1.0 }).collect();
        // a12 = the GPU f32->bf16 copy of `af` (what the removed per-layer launch wrote).
        let daf = kb_upload(&gpu, &af);
        let da12 = frr_up16(&gpu, &vec![0x7FC1u16; n]);
        let rc = unsafe { ew::laiath_esimd_f32_to_bf16_copy(daf.as_ptr(), da12.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0, "f32_to_bf16_copy rc");
        gpu.sync();
        let a12 = frr_down16(&da12);
        for fused in [false, true] {
            let tag = format!("S1p15 fused={fused} {rows}x{ncols}");
            let new = frr_run(&gpu, true, fused, &h0, &a12, &af, &w, &signs, rows, ncols);
            let old = frr_run(&gpu, false, fused, &h0, &a12, &af, &w, &signs, rows, ncols);
            assert_eq!(new.h, old.h, "{tag} hidden differs");
            assert_eq!(new.out, old.out, "{tag} normed bf16 differs");
            if let Some(i) = kb_first_diff(&new.f32, &old.f32) {
                panic!("{tag} normed_f32[{i}] {:#x} != {:#x}", new.f32[i], old.f32[i]);
            }
            if fused {
                if let Some(i) = kb_first_diff(&new.rot, &old.rot) {
                    panic!("{tag} rot[{i}] {:#x} != {:#x}", new.rot[i], old.rot[i]);
                }
            }
            assert_eq!(new.ab, a12, "{tag} add_bf16 != f32_to_bf16_copy(af)");
            println!("{tag}: bit-equal to copy + bf16 entry");
        }
    }
}

/// KS2 (t265 glue Stage 2): `laiath_fused_add_rms_norm_bf16_f32out_rot` and
/// `laiath_fused_add_rms_norm_f32add_bf16_f32out_rot` must equal the 2-kernel
/// chain (add_rms f32out entry, then `laiath_esimd_hadamard_rotate_oop` forward,
/// block 1024, no perm on normed_f32) bit for bit on hidden, normed, normed_f32,
/// add_bf16 and rot, for widths 1024..8192 and rows 1..64 (Bonsai 27B hidden
/// 5120 at the decode/verify row counts), plus a cosine check of rot vs an f64
/// CPU oracle, and the -5 / -4 / rows=0 guards.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn fused_add_rms_norm_rot_matches_chain() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let cases = [(1usize, 5120usize), (4, 5120), (12, 5120), (64, 5120), (3, 1024), (2, 8192), (5, 3072)];
    for (ci, &(rows, ncols)) in cases.iter().enumerate() {
        let n = rows * ncols;
        let mut r = KbRng(0x4B53_3200 ^ ci as u64);
        let bf = |v: f32| (v.to_bits() >> 16) as u16;
        let h0: Vec<u16> = (0..n).map(|_| bf(8.0 * r.unit() - 4.0)).collect();
        let a16: Vec<u16> = (0..n).map(|_| bf(2.0 * r.unit() - 1.0)).collect();
        let af: Vec<f32> = (0..n).map(|_| 2.0 * r.unit() - 1.0).collect();
        let w: Vec<f32> = (0..ncols).map(|_| 0.5 + r.unit()).collect();
        let signs: Vec<f32> = (0..ncols).map(|_| if r.unit() < 0.5 { 1.0 } else { -1.0 }).collect();
        for f32add in [false, true] {
            let old = frr_run(&gpu, f32add, false, &h0, &a16, &af, &w, &signs, rows, ncols);
            let new = frr_run(&gpu, f32add, true, &h0, &a16, &af, &w, &signs, rows, ncols);
            let tag = format!("KS2 f32add={f32add} {rows}x{ncols}");
            assert_eq!(new.h, old.h, "{tag} hidden differs");
            assert_eq!(new.out, old.out, "{tag} normed bf16 differs");
            if let Some(i) = kb_first_diff(&new.f32, &old.f32) {
                panic!("{tag} normed_f32[{i}] {:#x} != {:#x}", new.f32[i], old.f32[i]);
            }
            if let Some(i) = kb_first_diff(&new.rot, &old.rot) {
                panic!("{tag} rot[{i}] fused {:#x} != chain {:#x}", new.rot[i], old.rot[i]);
            }
            if f32add {
                assert_eq!(new.ab, old.ab, "{tag} add_bf16 differs");
            }
            // f64 oracle of rot from the kernel's own normed_f32 (rotation only).
            let (mut dot, mut nr, mut no) = (0f64, 0f64, 0f64);
            for row in 0..rows {
                for b in 0..ncols / 1024 {
                    let base = row * ncols + b * 1024;
                    let mut v: Vec<f64> = (0..1024).map(|k| f32::from_bits(old.f32[base + k]) as f64 * signs[b * 1024 + k] as f64).collect();
                    let mut len = 1;
                    while len < 1024 {
                        for s in (0..1024).step_by(2 * len) {
                            for k in s..s + len {
                                let (x, y) = (v[k], v[k + len]);
                                v[k] = x + y;
                                v[k + len] = x - y;
                            }
                        }
                        len *= 2;
                    }
                    for k in 0..1024 {
                        let o = v[k] / 32.0;
                        let g = f32::from_bits(new.rot[base + k]) as f64;
                        dot += o * g;
                        nr += o * o;
                        no += g * g;
                    }
                }
            }
            let cos = dot / (nr.sqrt() * no.sqrt());
            assert!(cos >= 0.9999, "{tag} rot vs f64 oracle cosine {cos}");
            println!("{tag}: bit-equal to chain (hidden/normed/normed_f32/rot{}), oracle cos={cos:.7}", if f32add { "/add_bf16" } else { "" });
        }
    }

    // Guards.
    let n = 2 * 5120;
    let dh = frr_up16(&gpu, &vec![0x3F80u16; n]);
    let df = kb_upload(&gpu, &vec![0.0f32; n + 16]);
    let drot = kb_upload(&gpu, &vec![f32::NAN; n + 16]);
    let dw = kb_upload(&gpu, &vec![1.0f32; 9216]);
    let dab = frr_up16(&gpu, &vec![0u16; n]);
    unsafe {
        let (h, f, rt, w) = (dh.as_mut_ptr(), df.as_mut_ptr(), drot.as_mut_ptr(), dw.as_ptr());
        let a = dh.as_ptr();
        // width off the fused path -> -5 (576 % 1024 != 0; 9216 > 8192)
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out_rot(h, a, w, h, f, rt, w, 1, 576, 1e-6), -5);
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out_rot(h, a, w, h, f, rt, w, 1, 9216, 1e-6), -5);
        assert_eq!(ew::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(h, f, w, h, f, dab.as_mut_ptr(), rt, w, 1, 576, 1e-6), -5);
        // null / misaligned / overlapping rot -> -4
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out_rot(h, std::ptr::null(), w, h, f, rt, w, 1, 5120, 1e-6), -4);
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out_rot(h, a, w, h, f, std::ptr::null_mut(), w, 1, 5120, 1e-6), -4);
        assert_eq!(ew::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(h, f, w, h, f, std::ptr::null_mut(), rt, w, 1, 5120, 1e-6), -4);
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out_rot(h, a, w, h, f, rt.add(1), w, 1, 5120, 1e-6), -4);
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out_rot(h, a, w, h, f, f.add(4), w, 1, 5120, 1e-6), -4);
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out_rot(h, a, w, h, f, rt, w, 0, 5120, 1e-6), 0);
    }
    gpu.sync();
    assert!(kb_bits(&drot, 0, n + 16).iter().all(|b| f32::from_bits(*b).is_nan()), "guard wrote rot");
    println!("*** PASS (add+RMSNorm+rotate fused == f32out + hadamard_rotate_oop chain) ***");
}

// ---------------------------------------------------------------------------
// K1m wide-m arm (`ptq1_pw`, esimd_dequant_matvec_ptq1_0_lgrf.cpp; design
// .laiath/tasks/12-12-bonsai27b-batch-decode/kernel-design/ptq1_0_m16.md).
// PTQ1_0 (ggml type 143) block: 26 trit bytes (5 trits per byte, base-3 by
// multiply-shift) + f16 scale; 128 weights per 28 B.
// ---------------------------------------------------------------------------

struct Ptq1Rng(u64);
impl Ptq1Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn ptq1_ref_packed(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Ptq1Rng(seed);
    let mut packed = vec![0u8; n * (k / 128) * 28];
    for blk in packed.chunks_exact_mut(28) {
        for b in &mut blk[..26] {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        let d = half::f16::from_f32(0.005 + 0.03 * rng.unit()).to_bits().to_le_bytes();
        blk[26] = d[0];
        blk[27] = d[1];
    }
    packed
}

/// Host dequant of one PTQ1_0 row (same trit order as embed_lookup_rot / K3).
fn ptq1_ref_host_row(row: &[u8], out: &mut [f32]) {
    const POW3: [u32; 6] = [1, 3, 9, 27, 81, 243];
    let trit = |byte: u8, n: usize| -> f32 {
        let q = (byte as u32 * POW3[n]) & 0xFF;
        ((q * 3) >> 8) as f32 - 1.0
    };
    for (block, y) in row.chunks_exact(28).zip(out.chunks_exact_mut(128)) {
        let d = half::f16::from_bits(u16::from_le_bytes([block[26], block[27]])).to_f32();
        for n in 0..5 {
            for m in 0..16 {
                y[n * 16 + m] = trit(block[m], n) * d;
            }
            for m in 0..8 {
                y[80 + n * 8 + m] = trit(block[16 + m], n) * d;
            }
        }
        for n in 0..4 {
            for h in 0..2 {
                y[120 + n * 2 + h] = trit(block[24 + h], n) * d;
            }
        }
    }
}

/// K1m (`laiath_esimd_dequant_matvec_ptq1_0_m`) for m in {1,3,4,6,8,12,16}: every row
/// bitwise equal to K1 (contract C-ROWEQ), cosine >= 0.9999 against an f64 host dequant
/// oracle, and output rows >= m (poisoned) untouched. Shapes: ffn_gate/up 17408x5120 and
/// ffn_down 5120x17408 / ssm_out 5120x6144 (multi-phase wide arm, phase stash) plus
/// 4100x1536 (single phase, row tail past a 128-row tile).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ptq1_0_m_wide_matches_k1_and_host() {
    use laiath_kernels::dequant;
    const POISON: u32 = 0x7FC0_DEAD;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let ms = [1usize, 3, 4, 6, 8, 12, 16];
    let mmax = 16usize;
    let shapes: &[(usize, usize)] = &[(17408, 5120), (5120, 17408), (5120, 6144), (4100, 1536)];
    for (si, &(nrows, ncols)) in shapes.iter().enumerate() {
        let packed = ptq1_ref_packed(nrows, ncols, 0x1434_0000 + si as u64);
        let mut rng = Ptq1Rng(0x1435_0000 + si as u64);
        let input: Vec<f32> = (0..mmax * ncols).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let d_w = gpu.alloc::<u8>(packed.len()).expect("alloc packed");
        d_w.copy_from_host(&packed).expect("h2d packed");
        let d_in = gpu.alloc::<f32>(input.len()).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_row = gpu.alloc::<f32>(nrows).expect("alloc k1 row");
        let d_out = gpu.alloc::<f32>(mmax * nrows).expect("alloc out");

        // K1 reference, one call per input row.
        let mut k1 = vec![0u32; mmax * nrows];
        let mut h_row = vec![0f32; nrows];
        for r in 0..mmax {
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0(
                    d_w.as_ptr(), d_in.as_ptr().add(r * ncols), d_row.as_mut_ptr(), nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "K1 rc={rc} {nrows}x{ncols} row={r}");
            d_row.copy_to_host(&mut h_row).expect("d2h k1 row");
            for (i, v) in h_row.iter().enumerate() {
                k1[r * nrows + i] = v.to_bits();
            }
        }

        // f64 host oracle on a row subsample (every 7th weight row plus the last).
        let row_bytes = ncols / 128 * 28;
        let mut sample: Vec<usize> = (0..nrows).step_by(7).collect();
        sample.push(nrows - 1);
        let mut oracle = vec![0f64; mmax * sample.len()];
        let mut w = vec![0f32; ncols];
        for (j, &n) in sample.iter().enumerate() {
            ptq1_ref_host_row(&packed[n * row_bytes..(n + 1) * row_bytes], &mut w);
            for r in 0..mmax {
                let x = &input[r * ncols..(r + 1) * ncols];
                oracle[r * sample.len() + j] = w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum();
            }
        }

        let poison = vec![f32::from_bits(POISON); mmax * nrows];
        let mut h = vec![0f32; mmax * nrows];
        for &m in &ms {
            d_out.copy_from_host(&poison).expect("poison out");
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0_m(
                    d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), m as i32, nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "K1m rc={rc} {nrows}x{ncols} m={m}");
            d_out.copy_to_host(&mut h).expect("d2h out");
            for r in 0..m {
                for i in 0..nrows {
                    let got = h[r * nrows + i].to_bits();
                    let want = k1[r * nrows + i];
                    assert_eq!(got, want, "K1m vs K1 {nrows}x{ncols} m={m} row={r} col={i}: {got:#010x} vs {want:#010x}");
                }
                let (mut dot, mut ng, mut no) = (0f64, 0f64, 0f64);
                for (j, &n) in sample.iter().enumerate() {
                    let g = h[r * nrows + n] as f64;
                    let o = oracle[r * sample.len() + j];
                    dot += g * o;
                    ng += g * g;
                    no += o * o;
                }
                let cos = dot / (ng.sqrt() * no.sqrt()).max(1e-30);
                assert!(cos >= 0.9999, "K1m vs host {nrows}x{ncols} m={m} row={r}: cosine {cos}");
            }
            if let Some(i) = h[m * nrows..].iter().position(|v| v.to_bits() != POISON) {
                panic!("K1m wrote past m rows {nrows}x{ncols} m={m} at row {} col {}", m + i / nrows, i % nrows);
            }
        }
        println!("PTQ1W {nrows}x{ncols} m={ms:?}: bitwise == K1, cosine >= 0.9999 vs host f64, rows >= m untouched");
    }
    println!("*** PASS (laiath_esimd_dequant_matvec_ptq1_0_m wide arm == K1 per row) ***");
}

// ---------------------------------------------------------------------------
// t253: grouped-rows nsess decode SDP (`..._v2_lgrf_paged_nsess_rows`) vs the
// per-pseudo-session nsess SDP (`..._v2_lgrf_paged_nsess`, qhpt 2).
// ---------------------------------------------------------------------------

struct NsessRng(u64);
impl NsessRng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f(&mut self) -> f32 {
        (((self.next() >> 40) as f32) / 16_777_216.0 - 0.5) * 0.5
    }
}

/// Copy of `v2_lgrf_decode_cs` (attention_qwen.rs) for HD 256 at the attends used here.
fn nsess_rows_v2_cs(attend: i32) -> i32 {
    if attend <= 4096 { 128 } else if attend <= 8192 { 256 } else if attend <= 24000 { 512 } else { 1024 }
}

/// Grouped-rows nsess SDP == per-session nsess SDP, bit for bit, for the fused
/// verify layout (session i, rows j < m: pseudo-session i*m + j, attend pos_i + j + 1,
/// shared pool / block table / cs = v2 cs of pos_i + m), m = R in 1..4, heads
/// (24, 4) and (16, 2). Positions straddle the 128 / 4096 / 8192 cs edges inside a
/// group (rows with one chunk fewer than the group's last chunk). Outputs are
/// NaN-prefilled with two payloads; m = 3 rows of two sessions are also checked
/// against an f64 host softmax-attention oracle (cosine >= 0.9999). R not dividing
/// n_sessions and R = 5 must return 1 without a launch.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_nsess_rows_matches_nsess_and_host() {
    use laiath_kernels::attention;
    const HD: usize = 256;
    const PAGE: usize = 64;
    const POOL_PAGES: usize = 256;
    const TABLE_PAGES: usize = 200;
    const SCALE: f32 = 0.0625;
    const OLD_NAN: u32 = 0x7fc0_0a11;
    const NEW_NAN: u32 = 0x7fc0_0b22;
    let pos: [i32; 7] = [0, 40, 126, 2100, 4094, 8190, 12000];
    let n_sess = pos.len();

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let pool_elems = POOL_PAGES * PAGE * 4 * HD;
    let mut rk = NsessRng(0x2530_0001);
    let mut rv = NsessRng(0x2530_0002);
    let hk: Vec<u16> = (0..pool_elems).map(|_| half::bf16::from_f32(rk.f()).to_bits()).collect();
    let hv: Vec<u16> = (0..pool_elems).map(|_| half::bf16::from_f32(rv.f()).to_bits()).collect();
    let d_k = gpu.alloc::<u16>(pool_elems).unwrap();
    d_k.copy_from_host(&hk).unwrap();
    let d_v = gpu.alloc::<u16>(pool_elems).unwrap();
    d_v.copy_from_host(&hv).unwrap();
    let tables: Vec<Vec<i32>> = (0..n_sess)
        .map(|s| {
            let mut r = NsessRng(0x2531_0000 + s as u64);
            let mut perm: Vec<i32> = (0..POOL_PAGES as i32).collect();
            for i in (1..POOL_PAGES).rev() {
                let j = (r.next() as usize) % (i + 1);
                perm.swap(i, j);
            }
            (0..TABLE_PAGES).map(|p| perm[p % POOL_PAGES]).collect()
        })
        .collect();
    let d_tables: Vec<_> = tables
        .iter()
        .map(|t| {
            let d = gpu.alloc::<i32>(TABLE_PAGES).unwrap();
            d.copy_from_host(t).unwrap();
            d
        })
        .collect();

    for &(nq, nkv) in &[(24usize, 4usize), (16, 2)] {
        let row = nq * HD;
        let stride = 64 * nq;
        for m in 1..=4usize {
            let n_p = n_sess * m;
            let mut attend = Vec::with_capacity(n_p);
            let mut cs = Vec::with_capacity(n_p);
            let mut btp = Vec::with_capacity(n_p);
            for (i, &p) in pos.iter().enumerate() {
                let c = nsess_rows_v2_cs(p + m as i32);
                for j in 0..m {
                    attend.push(p + j as i32 + 1);
                    cs.push(c);
                    btp.push(d_tables[i].as_ptr() as u64);
                }
            }
            let max_chunk = (0..n_p).map(|p| (attend[p] + cs[p] - 1) / cs[p]).max().unwrap();
            let mut rq = NsessRng(0x2532_0000 + (nq * 16 + m) as u64);
            let q: Vec<f32> = (0..n_p * row).map(|_| rq.f()).collect();
            let d_q = gpu.alloc::<f32>(q.len()).unwrap();
            d_q.copy_from_host(&q).unwrap();
            let d_kp = gpu.alloc::<u64>(n_p).unwrap();
            d_kp.copy_from_host(&vec![d_k.as_ptr() as u64; n_p]).unwrap();
            let d_vp = gpu.alloc::<u64>(n_p).unwrap();
            d_vp.copy_from_host(&vec![d_v.as_ptr() as u64; n_p]).unwrap();
            let d_btp = gpu.alloc::<u64>(n_p).unwrap();
            d_btp.copy_from_host(&btp).unwrap();
            let d_att = gpu.alloc::<i32>(n_p).unwrap();
            d_att.copy_from_host(&attend).unwrap();
            let d_cs = gpu.alloc::<i32>(n_p).unwrap();
            d_cs.copy_from_host(&cs).unwrap();
            let d_po = gpu.alloc::<f32>(n_p * stride * HD).unwrap();
            let d_pm = gpu.alloc::<f32>(n_p * stride).unwrap();
            let d_pl = gpu.alloc::<f32>(n_p * stride).unwrap();
            let run = |rows: Option<i32>, nan: u32, n: i32| -> (i32, Vec<f32>) {
                let d_o = gpu.alloc::<f32>(n_p * row).unwrap();
                d_o.copy_from_host(&vec![f32::from_bits(nan); n_p * row]).unwrap();
                let kp = d_kp.as_ptr() as *const *const u16;
                let vp = d_vp.as_ptr() as *const *const u16;
                let bt = d_btp.as_ptr() as *const *const i32;
                let rc = unsafe {
                    match rows {
                        None => attention::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
                            d_q.as_ptr(), d_o.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                            stride as i32, n, nq as i32, nkv as i32, HD as i32, SCALE, 2, max_chunk,
                            kp, vp, bt, d_att.as_ptr(), d_cs.as_ptr(), PAGE as i32),
                        Some(r) => attention::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
                            d_q.as_ptr(), d_o.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                            stride as i32, n, nq as i32, nkv as i32, HD as i32, SCALE, r, max_chunk,
                            kp, vp, bt, d_att.as_ptr(), d_cs.as_ptr(), PAGE as i32),
                    }
                };
                gpu.sync();
                let mut o = vec![0f32; n_p * row];
                d_o.copy_to_host(&mut o).unwrap();
                (rc, o)
            };
            let (rc_old, old) = run(None, OLD_NAN, n_p as i32);
            assert_eq!(rc_old, 0, "nsess rc ({nq},{nkv}) m={m}");
            let (rc_new, new) = run(Some(m as i32), NEW_NAN, n_p as i32);
            assert_eq!(rc_new, 0, "nsess_rows rc ({nq},{nkv}) R={m}");
            let sentinel = old.iter().filter(|x| x.to_bits() == OLD_NAN).count()
                + new.iter().filter(|x| x.to_bits() == NEW_NAN).count();
            assert_eq!(sentinel, 0, "({nq},{nkv}) R={m}: {sentinel} output elements never written");
            let mut differ = 0usize;
            for p in 0..n_p {
                let (a, b) = (&old[p * row..(p + 1) * row], &new[p * row..(p + 1) * row]);
                if a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
                    differ += 1;
                    let max_abs = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                    println!("NSESS_ROWS_DIFF ({nq},{nkv}) R={m} pseudo={p} attend={} cs={} max_abs={max_abs:e}", attend[p], cs[p]);
                }
            }
            assert_eq!(differ, 0, "({nq},{nkv}) R={m}: {differ}/{n_p} rows differ from the per-session kernel");

            if m >= 2 {
                // Negative controls: R must divide n_sessions; R in 1..4.
                let (rc_bad, _) = run(Some(m as i32), NEW_NAN, n_p as i32 - 1);
                assert_eq!(rc_bad, 1, "R={m} with n_sessions={} must be refused", n_p - 1);
            }
            let (rc5, _) = run(Some(5), NEW_NAN, n_p as i32);
            assert_eq!(rc5, 1, "R=5 must be refused");

            if m == 3 && nq == 24 {
                // f64 host oracle on sessions 4 (pos 4094, straddles 4096) and 6 (pos 12000).
                let g = nq / nkv;
                for &s in &[4usize, 6] {
                    for j in 0..m {
                        let p = s * m + j;
                        let att = attend[p] as usize;
                        let mut dot_gn = 0f64;
                        let (mut ng, mut nn) = (0f64, 0f64);
                        for h in 0..nq {
                            let kvh = h / g;
                            let qv = &q[p * row + h * HD..p * row + (h + 1) * HD];
                            let mut sc = vec![0f64; att];
                            for (t, sct) in sc.iter_mut().enumerate() {
                                let r = tables[s][t / PAGE] as usize * PAGE + t % PAGE;
                                let kb = &hk[(r * nkv + kvh) * HD..(r * nkv + kvh + 1) * HD];
                                let d: f64 = qv.iter().zip(kb)
                                    .map(|(a, b)| *a as f64 * half::bf16::from_bits(*b).to_f64()).sum();
                                *sct = d * SCALE as f64;
                            }
                            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                            let mut acc = vec![0f64; HD];
                            let mut den = 0f64;
                            for (t, &sct) in sc.iter().enumerate() {
                                let w = (sct - mx).exp();
                                den += w;
                                let r = tables[s][t / PAGE] as usize * PAGE + t % PAGE;
                                let vb = &hv[(r * nkv + kvh) * HD..(r * nkv + kvh + 1) * HD];
                                for (a, b) in acc.iter_mut().zip(vb) {
                                    *a += w * half::bf16::from_bits(*b).to_f64();
                                }
                            }
                            let got = &new[p * row + h * HD..p * row + (h + 1) * HD];
                            for (a, gv) in acc.iter().zip(got) {
                                let o = a / den;
                                dot_gn += o * *gv as f64;
                                ng += o * o;
                                nn += (*gv as f64) * (*gv as f64);
                            }
                        }
                        let cos = dot_gn / (ng.sqrt() * nn.sqrt()).max(1e-30);
                        println!("NSESS_ROWS_ORACLE session={s} row={j} attend={att} cosine={cos:.7}");
                        assert!(cos >= 0.9999, "nsess_rows vs host session={s} row={j}: cosine {cos}");
                    }
                }
            }
            println!("NSESS_ROWS ({nq},{nkv}) R={m} rows={n_p} max_chunk={max_chunk}: bitwise == nsess, sentinels clear");
        }
    }
    println!("*** PASS (laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows == nsess) ***");
}

// ---------------------------------------------------------------------------
// PTQ1_0 (ggml type 143) matvec, esimd_dequant_matvec_ptq1_0_lgrf.cpp: K1
// (laiath_esimd_dequant_matvec_ptq1_0), its XVE arm (laiath_esimd_dequant_matvec_ptq1_0_xve)
// and the m-row entry K1m (laiath_esimd_dequant_matvec_ptq1_0_m) against an f64 host
// oracle (block dequant as in laiath-engine-base/src/model/ptq1_0.rs dequant_block).
// Shapes are the tiny-nrows tier (nrows <= 2048: 1024x5120 attn_k of the 27B, a 1000-row
// tail, 2048x5120); m = 1..16 covers the decode-hoisted submit_x arm (m 9..16, task
// 12-12-bonsai27b-batch-decode t319) and the submit<> arm. Contract: cosine >= 0.9999 vs
// the oracle per (shape, m), K1m row r bit-identical to K1 on input row r, rows >= m of
// the K1m output untouched (poison sentinel).
// ---------------------------------------------------------------------------

fn ptq1_0_ref_dequant_row(row: &[u8], out: &mut [f64]) {
    const POW3: [u32; 6] = [1, 3, 9, 27, 81, 243];
    let trit = |byte: u8, n: usize| -> f64 { (((((byte as u32 * POW3[n]) & 0xFF) * 3) >> 8) as f64) - 1.0 };
    for (block, y) in row.chunks_exact(28).zip(out.chunks_exact_mut(128)) {
        let d = half::f16::from_bits(u16::from_le_bytes([block[26], block[27]])).to_f64();
        for n in 0..5 {
            for i in 0..16 { y[n * 16 + i] = trit(block[i], n) * d; }
            for i in 0..8 { y[80 + n * 8 + i] = trit(block[16 + i], n) * d; }
        }
        for n in 0..4 {
            for h in 0..2 { y[120 + n * 2 + h] = trit(block[24 + h], n) * d; }
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dequant_matvec_ptq1_0_m_tiny_vs_host_ref() {
    use laiath_kernels::dequant;
    const M_MAX: usize = 16;
    const POISON: u32 = 0x7FC0_DEAD;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
    for &(nrows, ncols) in &[(1024usize, 5120usize), (1000, 5120), (2048, 5120)] {
        let nblk = ncols / 128;
        let mut packed = vec![0u8; nrows * nblk * 28];
        for blk in packed.chunks_exact_mut(28) {
            for b in &mut blk[..26] { *b = next() as u8; }
            let d = half::f16::from_f32(0.005 + 0.03 * (next() as f32 / u32::MAX as f32 * 2.0)).to_bits().to_le_bytes();
            blk[26] = d[0];
            blk[27] = d[1];
        }
        let input: Vec<f32> = (0..M_MAX * ncols).map(|_| next() as f32 / (1u64 << 31) as f32 - 1.0).collect();
        // f64 oracle, all M_MAX rows.
        let mut oracle = vec![0f32; M_MAX * nrows];
        let mut w = vec![0f64; ncols];
        for i in 0..nrows {
            ptq1_0_ref_dequant_row(&packed[i * nblk * 28..(i + 1) * nblk * 28], &mut w);
            for r in 0..M_MAX {
                let x = &input[r * ncols..(r + 1) * ncols];
                oracle[r * nrows + i] = w.iter().zip(x).map(|(a, b)| a * *b as f64).sum::<f64>() as f32;
            }
        }
        let d_w = gpu.alloc::<u8>(packed.len()).expect("alloc");
        d_w.copy_from_host(&packed).expect("h2d");
        let d_in = gpu.alloc::<f32>(input.len()).expect("alloc");
        d_in.copy_from_host(&input).expect("h2d");
        let d_row = gpu.alloc::<f32>(nrows).expect("alloc");
        let d_out = gpu.alloc::<f32>(M_MAX * nrows).expect("alloc");
        // K1 and K1-XVE per row vs the oracle; keep K1 bits for the K1m bitwise check.
        let mut k1 = vec![0f32; M_MAX * nrows];
        for (name, xve) in [("laiath_esimd_dequant_matvec_ptq1_0", false), ("laiath_esimd_dequant_matvec_ptq1_0_xve", true)] {
            let mut h = vec![0f32; nrows];
            let mut min_cs = 1.0f64;
            for r in 0..M_MAX {
                let rc = unsafe {
                    let x = d_in.as_ptr().add(r * ncols);
                    if xve {
                        dequant::laiath_esimd_dequant_matvec_ptq1_0_xve(d_w.as_ptr(), x, d_row.as_mut_ptr(), nrows as i32, ncols as i32)
                    } else {
                        dequant::laiath_esimd_dequant_matvec_ptq1_0(d_w.as_ptr(), x, d_row.as_mut_ptr(), nrows as i32, ncols as i32)
                    }
                };
                assert_eq!(rc, 0, "{name} rc={rc} shape={nrows}x{ncols} row={r}");
                d_row.copy_to_host(&mut h).expect("d2h");
                min_cs = min_cs.min(cossim_f32(&h, &oracle[r * nrows..(r + 1) * nrows]));
                if !xve { k1[r * nrows..(r + 1) * nrows].copy_from_slice(&h); }
            }
            println!("{name} shape={nrows}x{ncols} rows=0..{M_MAX} min_cossim={min_cs:.7}");
            assert!(min_cs >= 0.9999, "{name} shape={nrows}x{ncols}: cossim {min_cs} below 0.9999");
        }
        // K1m, m = 1..=M_MAX.
        let mut h = vec![0f32; M_MAX * nrows];
        for m in 1..=M_MAX {
            d_out.copy_from_host(&vec![f32::from_bits(POISON); M_MAX * nrows]).expect("poison");
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0_m(d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "laiath_esimd_dequant_matvec_ptq1_0_m rc={rc} shape={nrows}x{ncols} m={m}");
            d_out.copy_to_host(&mut h).expect("d2h");
            let cs = cossim_f32(&h[..m * nrows], &oracle[..m * nrows]);
            assert!(cs >= 0.9999, "K1m shape={nrows}x{ncols} m={m}: cossim {cs} below 0.9999");
            for (idx, (g, want)) in h[..m * nrows].iter().zip(&k1[..m * nrows]).enumerate() {
                assert_eq!(g.to_bits(), want.to_bits(), "K1m vs K1 shape={nrows}x{ncols} m={m} row={} col={}", idx / nrows, idx % nrows);
            }
            assert!(h[m * nrows..].iter().all(|v| v.to_bits() == POISON), "K1m wrote rows >= m shape={nrows}x{ncols} m={m}");
            println!("laiath_esimd_dequant_matvec_ptq1_0_m shape={nrows}x{ncols} m={m} cossim={cs:.7} bitwise_vs_k1=1 oob=0");
        }
    }
    println!("*** PASS (ptq1_0 K1 / K1-XVE / K1m tiny tier vs f64 host oracle) ***");
}

/// `laiath_matvec_f32_batched_tiled` (element_wise_int4.cpp; out[t][r] = w[r] . x[t]) vs a host f64 reference
/// at one shape per body (S2 perf round 2: ncols64 full / partial tile, lanepartial RT=8 / RT=1 / KB tail and row
/// clamp, old <8,8> and <1,4>): cosine >= 0.9999 and max |err| <= 1e-4 * (1 + max |ref|) per shape, plus bitwise
/// equality with `laiath_matvec_f32_batched` (the tiled entry's bit-identity contract).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_matvec_f32_batched_tiled_vs_cpu_ref() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    // (body, nrows, ncols, m)
    let cases: &[(&str, usize, usize, usize)] = &[
        ("ncols64", 2304, 64, 259),
        ("ncols64_partial", 2292, 64, 64),
        ("lp_rt8", 160, 2048, 290),
        ("lp_rt1", 5, 2304, 13),
        ("lp_rt8_tail_clamp", 157, 2320, 8),
        ("old8x8", 160, 2048 + 13, 64),
        ("old1x4", 160, 2048, 3),
    ];
    let mut s = 0x7E57_A11Du64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for &(body, nrows, ncols, m) in cases {
        let w: Vec<f32> = (0..nrows * ncols).map(|_| rnd()).collect();
        let x: Vec<f32> = (0..m * ncols).map(|_| rnd()).collect();
        let (dw, dx) = (gpu.alloc::<f32>(w.len()).unwrap(), gpu.alloc::<f32>(x.len()).unwrap());
        dw.copy_from_host(&w).unwrap();
        dx.copy_from_host(&x).unwrap();
        let (d_t, d_u) = (gpu.alloc::<f32>(m * nrows).unwrap(), gpu.alloc::<f32>(m * nrows).unwrap());
        unsafe {
            assert_eq!(ew::laiath_matvec_f32_batched_tiled(dw.as_ptr(), dx.as_ptr(), d_t.as_mut_ptr(),
                m as i32, nrows as i32, ncols as i32), 0, "{body}: laiath_matvec_f32_batched_tiled rc");
            assert_eq!(ew::laiath_matvec_f32_batched(dw.as_ptr(), dx.as_ptr(), d_u.as_mut_ptr(),
                m as i32, nrows as i32, ncols as i32), 0, "{body}: laiath_matvec_f32_batched rc");
        }
        gpu.sync();
        let (mut got, mut unt) = (vec![0f32; m * nrows], vec![0f32; m * nrows]);
        d_t.copy_to_host(&mut got).unwrap();
        d_u.copy_to_host(&mut unt).unwrap();
        let (mut dot, mut ng, mut nr, mut max_err, mut max_ref) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for t in 0..m {
            for r in 0..nrows {
                let want: f64 = (0..ncols).map(|j| w[r * ncols + j] as f64 * x[t * ncols + j] as f64).sum();
                let g = got[t * nrows + r] as f64;
                dot += g * want;
                ng += g * g;
                nr += want * want;
                max_err = max_err.max((g - want).abs());
                max_ref = max_ref.max(want.abs());
            }
        }
        let cos = dot / (ng.sqrt() * nr.sqrt());
        let bit_diff = got.iter().zip(&unt).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("MATVEC-TILED-REF body={body} nrows={nrows} ncols={ncols} m={m} cos={cos:.8} max_err={max_err:.3e} max_ref={max_ref:.3} untiled_bit_diff={bit_diff}");
        assert!(cos >= 0.9999, "{body}: cosine {cos} < 0.9999");
        assert!(max_err <= 1e-4 * (1.0 + max_ref), "{body}: max |err| {max_err} > 1e-4 * (1 + {max_ref})");
        assert_eq!(bit_diff, 0, "{body}: tiled differs bitwise from laiath_matvec_f32_batched");
    }
}

/// Decode path (q_len 1, split-KV two-phase kernel in sdp_hd128_relbias_sink_decode.h) of
/// `laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf` (Inkling2 24/8 heads, HD 128, rel-pos
/// bias extent 1024, sink, page 16) vs a host f64 reference: score = q.k/sqrt(128) +
/// rel_states[h].rel_proj[dist] (dist < 1024), key allowed iff dist < window (0 = all),
/// softmax over [scores, sink] with a zero-value sink, out = softmax.V * norm_alpha.
/// Global calls (identity table) cover both split plans (kv < 2048: 32-token splits;
/// kv >= 2048: long-context plan, incl. the 2048 boundary, a one-row last page at 8193 and
/// the 8704 serving maximum); SWA calls (window 1024) use a 1536-row ring with block table
/// b % 96, as the engine does. Gate: cosine >= 0.9999 per head, all outputs finite.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_sdp_relbias_sink_paged_decode_vs_cpu_ref() {
    use laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf as sdp_paged;
    const HD: usize = 128;
    const NQ: usize = 24;
    const NKV: usize = 8;
    const REL: usize = 16;
    const EXT: usize = 1024;
    const PAGE: usize = 16;
    const NBS: usize = 544;
    let to_bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let from_bf16 = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x5D9A_DEC0u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    // (name, kv_len, window, pool rows); pool rows 1536 = SWA ring (table b % 96).
    let cases: &[(&str, usize, usize, usize)] = &[
        ("global_kv1000", 1000, 0, NBS * PAGE),
        ("global_kv2047", 2047, 0, NBS * PAGE),
        ("global_kv2048", 2048, 0, NBS * PAGE),
        ("global_kv4224", 4224, 0, NBS * PAGE),
        ("global_kv8193", 8193, 0, NBS * PAGE),
        ("global_kv8320", 8320, 0, NBS * PAGE),
        ("global_kv8704", 8704, 0, NBS * PAGE),
        ("swa_kv1025", 1025, 1024, 1536),
        ("swa_kv4224", 4224, 1024, 1536),
        ("swa_kv8320", 8320, 1024, 1536),
    ];
    let q: Vec<u16> = (0..NQ * HD).map(|_| to_bf16(rnd() * 1.2)).collect();
    let rs: Vec<f32> = (0..NQ * REL).map(|_| rnd() * 0.6).collect();
    let proj: Vec<f32> = (0..EXT * REL).map(|_| rnd() * 0.3 + 0.3).collect();
    let sink: Vec<f32> = (0..NQ).map(|_| rnd() * 1.5 + 7.5).collect();
    let alpha: Vec<f32> = (0..NQ * HD).map(|_| 0.75 + 0.5 * (rnd() * 0.5 + 0.5)).collect();
    let up_u16 = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_f32 = |h: &[f32]| { let d = gpu.alloc::<f32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_i32 = |h: &[i32]| { let d = gpu.alloc::<i32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let (d_q, d_rs, d_pj, d_sk, d_a) = (up_u16(&q), up_f32(&rs), up_f32(&proj), up_f32(&sink), up_f32(&alpha));
    let row = NKV * HD;
    for &(name, kv_len, window, pool_rows) in cases {
        // Pool contents: K random; V random plus a per-channel offset so long-context outputs
        // do not average to ~0 (the cosine would then measure bf16 rounding noise only).
        let kpool: Vec<u16> = (0..pool_rows * row).map(|_| to_bf16(rnd() * 1.2)).collect();
        let vpool: Vec<u16> = (0..pool_rows * row)
            .map(|i| to_bf16(rnd() * 0.5 + 0.25 * ((i % HD) % 7) as f32 - 0.75))
            .collect();
        let pool_blocks = pool_rows / PAGE;
        let bt: Vec<i32> = (0..NBS).map(|b| (b % pool_blocks) as i32).collect();
        let (d_k, d_v, d_bt) = (up_u16(&kpool), up_u16(&vpool), up_i32(&bt));
        let d_o = up_u16(&vec![0xFFFFu16; NQ * HD]);
        let rc = unsafe {
            sdp_paged(d_q.as_ptr(), d_o.as_mut_ptr(), d_a.as_ptr(), 1, kv_len as i32, NQ as i32, NKV as i32,
                      d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE as i32, NBS as i32, pool_blocks as i32,
                      d_rs.as_ptr(), d_pj.as_ptr(), EXT as i32, d_sk.as_ptr(), window as i32)
        };
        assert_eq!(rc, 0, "{name}: rc={rc}");
        gpu.sync();
        let mut ob = vec![0u16; NQ * HD];
        d_o.copy_to_host(&mut ob).unwrap();
        // Host f64 reference over the paged pool (position p -> row bt[p/16]*16 + p%16).
        let p_q = kv_len - 1;
        let lo = if window > 0 && kv_len > window { kv_len - window } else { 0 };
        let mut worst = 1.0f64;
        let mut worst_rel = 0.0f64;
        for h in 0..NQ {
            let kvh = h / (NQ / NKV);
            let mut sc = vec![0f64; kv_len - lo];
            let mut mx = sink[h] as f64;
            for (j, pos) in (lo..kv_len).enumerate() {
                let r = bt[pos / PAGE] as usize * PAGE + pos % PAGE;
                let ko = (r * NKV + kvh) * HD;
                let mut dot = 0f64;
                for d in 0..HD { dot += from_bf16(q[h * HD + d]) * from_bf16(kpool[ko + d]); }
                let mut v = dot / (HD as f64).sqrt();
                let dist = p_q - pos;
                if dist < EXT {
                    for t in 0..REL { v += rs[h * REL + t] as f64 * proj[dist * REL + t] as f64; }
                }
                sc[j] = v;
                mx = mx.max(v);
            }
            let mut den = (sink[h] as f64 - mx).exp();
            let mut out = vec![0f64; HD];
            for (j, pos) in (lo..kv_len).enumerate() {
                let w = (sc[j] - mx).exp();
                den += w;
                let r = bt[pos / PAGE] as usize * PAGE + pos % PAGE;
                let vo = (r * NKV + kvh) * HD;
                for d in 0..HD { out[d] += w * from_bf16(vpool[vo + d]); }
            }
            let (mut dot, mut ng, mut nr) = (0f64, 0f64, 0f64);
            let (mut max_err, mut max_ref) = (0f64, 0f64);
            for d in 0..HD {
                let want = out[d] / den * alpha[h * HD + d] as f64;
                let g = from_bf16(ob[h * HD + d]);
                assert!(g.is_finite(), "{name}: non-finite output head {h} ch {d}");
                dot += g * want;
                ng += g * g;
                nr += want * want;
                max_err = max_err.max((g - want).abs());
                max_ref = max_ref.max(want.abs());
            }
            let c = dot / (ng.sqrt() * nr.sqrt());
            if c.is_nan() || c < worst { worst = c; }
            // Per-channel error relative to the head's max abs value: a dropped split fails this.
            let rel = max_err / max_ref.max(1e-30);
            if rel > worst_rel { worst_rel = rel; }
        }
        println!("SDP-RELBIAS-DECODE-REF {name} kv={kv_len} win={window} pool_rows={pool_rows}: worst head cos {worst:.7} worst rel max err {worst_rel:.3e}");
        assert!(worst >= 0.9999, "{name}: worst per-head cosine {worst} < 0.9999");
        assert!(worst_rel <= 1e-2, "{name}: worst per-channel max err / head max abs {worst_rel} > 1e-2");
    }
}

/// KR1 (plan C-CASCADE / C-INVARIANT): `laiath_sdp_cascade_relbias_sink_paged_hd128`
/// (sdp_cascade_shared_lgrf.cpp, Inkling2 24/8 heads, HD 128, rel-pos bias extent 1024, sink,
/// page 64) over n co-batched decode rows whose block tables share the leading `prefix` page ids
/// (shuffled pool ids) and own distinct tail pages. Per case, every row must equal its solo
/// `laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf` call (q_len 1, kv_len = the row's)
/// bit for bit (diff=0), reach cosine >= 0.9999 per head against a host f64 reference, and
/// leave the poison row after the last row untouched. Cases cover the short plan (spc 2), the
/// long-context plan (spc 4 / 12, a split straddling the prefix end), a row whose kv equals the
/// prefix, 16 rows (the group-size limit), mixed split widths (shared tier off: `shared == 0`,
/// still exact) and one row. `shared` is the positive proof of the SLM fast tier engaging.
/// Also: window != 0 / 17 rows -> rc 1 (per-row fallback), prefix past a row's kv -> rc -1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_sdp_cascade_relbias_sink_hd128_vs_solo() {
    use laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf as sdp_paged;
    use laiath_kernels::attention::laiath_sdp_cascade_relbias_sink_paged_hd128 as sdp_cascade;
    const HD: usize = 128;
    const NQ: usize = 24;
    const NKV: usize = 8;
    const REL: usize = 16;
    const EXT: usize = 1024;
    const PAGE: usize = 64;
    const NBS: usize = 136;
    assert!(
        std::env::var("LAIATH_SDP_RELBIAS_DECODE_SPLIT").as_deref() != Ok("0"),
        "LAIATH_SDP_RELBIAS_DECODE_SPLIT=0 routes solo calls to the flash kernel and the cascade declines"
    );
    let to_bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let from_bf16 = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0xCA5C_ADE1u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let up_u16 = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_f32 = |h: &[f32]| { let d = gpu.alloc::<f32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_i32 = |h: &[i32]| { let d = gpu.alloc::<i32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let row = NKV * HD;
    let proj: Vec<f32> = (0..EXT * REL).map(|_| rnd() * 0.3 + 0.3).collect();
    let alpha: Vec<f32> = (0..NQ * HD).map(|_| 0.75 + 0.5 * (rnd() * 0.5 + 0.5)).collect();
    let (d_pj, d_a) = (up_f32(&proj), up_f32(&alpha));
    let k16: Vec<usize> = (0..16).map(|r| 1030 + 7 * r).collect();
    // (name, prefix pages, row kv_lens, expect shared tier)
    let cases: Vec<(&str, usize, Vec<usize>, bool)> = vec![
        ("n2_short_spc2", 16, vec![1100, 1300], true),
        ("n4_long_spc4", 32, vec![2100, 2150, 2200, 2111], true),
        ("n2_long_spc12_straddle", 100, vec![8000, 8100], true),
        ("n2_kv_eq_prefix", 16, vec![1024, 1088], true),
        ("n16_short", 16, k16, true),
        ("n3_mixed_spc", 16, vec![1500, 2100, 3000], false),
        ("n1", 16, vec![1200], false),
    ];
    for (name, prefix, kvs, want_shared) in &cases {
        let (prefix, n) = (*prefix, kvs.len());
        // Pool: prefix pages, then each row's own tail pages; ids shuffled.
        let tails: Vec<usize> = kvs.iter().map(|&kv| kv.div_ceil(PAGE) - prefix).collect();
        let pool_blocks = prefix + tails.iter().sum::<usize>();
        let mut ids: Vec<i32> = (0..pool_blocks as i32).collect();
        for i in (1..ids.len()).rev() {
            let j = ((rnd() * 0.5 + 0.5) * (i as f32 + 1.0)) as usize % (i + 1);
            ids.swap(i, j);
        }
        let mut next = prefix;
        let mut tables: Vec<Vec<i32>> = Vec::new();
        for t in &tails {
            let mut bt = vec![0i32; NBS];
            bt[..prefix].copy_from_slice(&ids[..prefix]);
            bt[prefix..prefix + t].copy_from_slice(&ids[next..next + t]);
            next += t;
            tables.push(bt);
        }
        let pool_rows = pool_blocks * PAGE;
        let kpool: Vec<u16> = (0..pool_rows * row).map(|_| to_bf16(rnd() * 1.2)).collect();
        let vpool: Vec<u16> = (0..pool_rows * row)
            .map(|i| to_bf16(rnd() * 0.5 + 0.25 * ((i % HD) % 7) as f32 - 0.75))
            .collect();
        let q: Vec<u16> = (0..n * NQ * HD).map(|_| to_bf16(rnd() * 1.2)).collect();
        let rs: Vec<f32> = (0..n * NQ * REL).map(|_| rnd() * 0.6).collect();
        let sink: Vec<f32> = (0..n * NQ).map(|_| rnd() * 1.5 + 7.5).collect();
        let (d_k, d_v, d_q, d_rs, d_sk) = (up_u16(&kpool), up_u16(&vpool), up_u16(&q), up_f32(&rs), up_f32(&sink));
        let d_bts: Vec<_> = tables.iter().map(|t| up_i32(t)).collect();
        let bt_ptrs: Vec<*const i32> = d_bts.iter().map(|d| d.as_ptr()).collect();
        let kv_i32: Vec<i32> = kvs.iter().map(|&k| k as i32).collect();
        // Cascade output with one poison row past the last row.
        let d_o = up_u16(&vec![0xFFFFu16; (n + 1) * NQ * HD]);
        let mut shared = -7i32;
        let rc = unsafe {
            sdp_cascade(d_q.as_ptr(), d_o.as_mut_ptr(), d_a.as_ptr(), n as i32, kv_i32.as_ptr(), NQ as i32, NKV as i32,
                        d_k.as_ptr(), d_v.as_ptr(), bt_ptrs.as_ptr(), PAGE as i32, NBS as i32, prefix as i32,
                        d_rs.as_ptr(), d_pj.as_ptr(), EXT as i32, d_sk.as_ptr(), 0, &mut shared)
        };
        assert_eq!(rc, 0, "{name}: cascade rc={rc}");
        gpu.sync();
        let mut oc = vec![0u16; (n + 1) * NQ * HD];
        d_o.copy_to_host(&mut oc).unwrap();
        assert!(oc[n * NQ * HD..].iter().all(|&v| v == 0xFFFF), "{name}: cascade wrote past row {n}");
        assert_eq!(shared > 0, *want_shared, "{name}: shared splits {shared}, expected shared tier {want_shared}");
        let mut worst = 1.0f64;
        let mut bit_diff = 0usize;
        for r in 0..n {
            let kv_len = kvs[r];
            let d_os = up_u16(&vec![0xFFFFu16; NQ * HD]);
            let rc = unsafe {
                sdp_paged(d_q.as_ptr().add(r * NQ * HD), d_os.as_mut_ptr(), d_a.as_ptr(), 1, kv_len as i32, NQ as i32, NKV as i32,
                          d_k.as_ptr(), d_v.as_ptr(), bt_ptrs[r], PAGE as i32, NBS as i32, pool_blocks as i32,
                          d_rs.as_ptr().add(r * NQ * REL), d_pj.as_ptr(), EXT as i32, d_sk.as_ptr().add(r * NQ), 0)
            };
            assert_eq!(rc, 0, "{name}: solo row {r} rc={rc}");
            gpu.sync();
            let mut os = vec![0u16; NQ * HD];
            d_os.copy_to_host(&mut os).unwrap();
            let got = &oc[r * NQ * HD..(r + 1) * NQ * HD];
            bit_diff += got.iter().zip(&os).filter(|(a, b)| a != b).count();
            // Host f64 reference for row r.
            let bt = &tables[r];
            let p_q = kv_len - 1;
            for h in 0..NQ {
                let kvh = h / (NQ / NKV);
                let qh = &q[(r * NQ + h) * HD..(r * NQ + h + 1) * HD];
                let mut sc = vec![0f64; kv_len];
                let mut mx = sink[r * NQ + h] as f64;
                for pos in 0..kv_len {
                    let pr = bt[pos / PAGE] as usize * PAGE + pos % PAGE;
                    let ko = (pr * NKV + kvh) * HD;
                    let mut dot = 0f64;
                    for d in 0..HD { dot += from_bf16(qh[d]) * from_bf16(kpool[ko + d]); }
                    let mut v = dot / (HD as f64).sqrt();
                    let dist = p_q - pos;
                    if dist < EXT {
                        for t in 0..REL { v += rs[(r * NQ + h) * REL + t] as f64 * proj[dist * REL + t] as f64; }
                    }
                    sc[pos] = v;
                    mx = mx.max(v);
                }
                let mut den = (sink[r * NQ + h] as f64 - mx).exp();
                let mut out = vec![0f64; HD];
                for pos in 0..kv_len {
                    let w = (sc[pos] - mx).exp();
                    den += w;
                    let pr = bt[pos / PAGE] as usize * PAGE + pos % PAGE;
                    let vo = (pr * NKV + kvh) * HD;
                    for d in 0..HD { out[d] += w * from_bf16(vpool[vo + d]); }
                }
                let (mut dot, mut ng, mut nr) = (0f64, 0f64, 0f64);
                for d in 0..HD {
                    let want = out[d] / den * alpha[h * HD + d] as f64;
                    let g = from_bf16(got[h * HD + d]);
                    assert!(g.is_finite(), "{name}: non-finite output row {r} head {h} ch {d}");
                    dot += g * want;
                    ng += g * g;
                    nr += want * want;
                }
                let c = dot / (ng.sqrt() * nr.sqrt());
                if c.is_nan() || c < worst { worst = c; }
            }
        }
        println!("SDP-CASCADE-HD128 {name} n={n} prefix_pages={prefix} kvs={kvs:?} shared_splits={shared} solo_bit_diff={bit_diff} worst_head_cos={worst:.7}");
        assert_eq!(bit_diff, 0, "{name}: cascade differs bitwise from the solo per-row calls");
        assert!(worst >= 0.9999, "{name}: worst per-head cosine {worst} < 0.9999");
    }
    // Fallback / argument contract (nothing launched on rc != 0).
    let kvs = [1100i32, 1200];
    let bt = up_i32(&(0..NBS as i32).collect::<Vec<_>>());
    let pool = up_u16(&vec![0u16; NBS * PAGE * row]);
    let qd = up_u16(&vec![0u16; 17 * NQ * HD]);
    let od = up_u16(&vec![0u16; 17 * NQ * HD]);
    let ptrs = vec![bt.as_ptr(); 17];
    let kv17 = vec![1100i32; 17];
    let call = |n: i32, kv: *const i32, prefix: i32, window: i32| unsafe {
        sdp_cascade(qd.as_ptr(), od.as_mut_ptr(), d_a.as_ptr(), n, kv, NQ as i32, NKV as i32, pool.as_ptr(), pool.as_ptr(),
                    ptrs.as_ptr(), PAGE as i32, NBS as i32, prefix, std::ptr::null(), std::ptr::null(), 0,
                    std::ptr::null(), window, std::ptr::null_mut())
    };
    assert_eq!(call(2, kvs.as_ptr(), 16, 1024), 1, "window != 0 must decline (rc 1)");
    assert_eq!(call(17, kv17.as_ptr(), 16, 0), 1, "17 rows must decline (rc 1)");
    assert_eq!(call(2, kvs.as_ptr(), 18, 0), -1, "prefix past min kv must be rejected (rc -1)");
    gpu.sync();
    println!("*** PASS (inkling2 hd128 cascade == solo per row, bitwise; f64 ref cos >= 0.9999) ***");
}

/// Split-power companion of `test_sdp_relbias_sink_paged_decode_vs_cpu_ref`: one spike page
/// (first / mid / last split) carries 0.4 of the softmax mass on every head with V = +-1, so a
/// dropped or double-counted split moves the output by far more than the 1e-2 bound. The same
/// GPU output is also compared to a reference with the spike page excluded and counted twice
/// (negative controls: both must exceed 1e-2).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_sdp_relbias_sink_paged_decode_split_power() {
    use laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf as sdp_paged;
    const HD: usize = 128;
    const NQ: usize = 24;
    const NKV: usize = 8;
    const G: usize = NQ / NKV;
    const REL: usize = 16;
    const EXT: usize = 1024;
    const PAGE: usize = 16;
    const NBS: usize = 544;
    // With "0" the call silently takes the flash kernel instead of the split decode path.
    assert!(
        std::env::var("LAIATH_SDP_RELBIAS_DECODE_SPLIT").as_deref() != Ok("0"),
        "LAIATH_SDP_RELBIAS_DECODE_SPLIT=0 routes to the flash kernel; the split path would not be tested"
    );
    let to_bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let from_bf16 = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x5D9A_DEC0u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    // (name, kv_len, window, pool rows, placements)
    let cases: &[(&str, usize, usize, usize, &[&str])] = &[
        ("global_kv4224", 4224, 0, NBS * PAGE, &["first", "mid", "last"]),
        ("global_kv8704", 8704, 0, NBS * PAGE, &["first", "mid", "last"]),
        ("swa_kv8320", 8320, 1024, 1536, &["first", "mid", "last"]),
        ("global_kv8193", 8193, 0, NBS * PAGE, &["last"]),
    ];
    let q: Vec<u16> = (0..NQ * HD).map(|_| to_bf16(rnd() * 1.2)).collect();
    let rs: Vec<f32> = (0..NQ * REL).map(|_| rnd() * 0.6).collect();
    let proj: Vec<f32> = (0..EXT * REL).map(|_| rnd() * 0.3 + 0.3).collect();
    let sink: Vec<f32> = (0..NQ).map(|_| rnd() * 1.5 + 7.5).collect();
    let alpha: Vec<f32> = (0..NQ * HD).map(|_| 0.75 + 0.5 * (rnd() * 0.5 + 0.5)).collect();
    let up_u16 = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_f32 = |h: &[f32]| { let d = gpu.alloc::<f32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_i32 = |h: &[i32]| { let d = gpu.alloc::<i32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let (d_q, d_rs, d_pj, d_sk, d_a) = (up_u16(&q), up_f32(&rs), up_f32(&proj), up_f32(&sink), up_f32(&alpha));
    let row = NKV * HD;
    // Relative-position bias term of head h at distance dist (0 beyond the extent).
    let relbias = |h: usize, dist: usize| -> f64 {
        let mut v = 0f64;
        if dist < EXT {
            for t in 0..REL { v += rs[h * REL + t] as f64 * proj[dist * REL + t] as f64; }
        }
        v
    };
    for &(name, kv_len, window, pool_rows, placements) in cases {
        let p_q = kv_len - 1;
        let lo = if window > 0 && kv_len > window { kv_len - window } else { 0 };
        let pool_blocks = pool_rows / PAGE;
        let bt: Vec<i32> = (0..NBS).map(|b| (b % pool_blocks) as i32).collect();
        let d_bt = up_i32(&bt);
        for &place in placements {
            let page = match place {
                "first" => lo / PAGE,
                "mid" => (lo + (kv_len - lo) / 2) / PAGE,
                _ => (kv_len - 1) / PAGE,
            };
            let mut kpool: Vec<u16> = (0..pool_rows * row).map(|_| to_bf16(rnd() * 1.2)).collect();
            let mut vpool: Vec<u16> = (0..pool_rows * row)
                .map(|i| to_bf16(rnd() * 0.5 + 0.25 * ((i % HD) % 7) as f32 - 0.75))
                .collect();
            let in_spike = |pos: usize| pos / PAGE == page;
            let n_valid = (lo..kv_len).filter(|&p| in_spike(p)).count();
            assert!(n_valid >= 1, "{name} {place}: spike page {page} holds no valid row");
            let score = |kp: &[u16], h: usize, pos: usize| -> f64 {
                let kvh = h / G;
                let r = bt[pos / PAGE] as usize * PAGE + pos % PAGE;
                let ko = (r * NKV + kvh) * HD;
                let mut dot = 0f64;
                for d in 0..HD { dot += from_bf16(q[h * HD + d]) * from_bf16(kp[ko + d]); }
                dot / (HD as f64).sqrt() + relbias(h, p_q - pos)
            };
            // t_h: spike rows score t_h so the spike page holds 0.4 of the mass on head h.
            let mut t = vec![0f64; NQ];
            for h in 0..NQ {
                let mut r_h = (sink[h] as f64).exp();
                for pos in lo..kv_len {
                    if !in_spike(pos) { r_h += score(&kpool, h, pos).exp(); }
                }
                t[h] = (r_h * (0.4 / 0.6) / n_valid as f64).ln();
            }
            // Spike page rows (all 16, also rows past kv_len), every kv head.
            for i in 0..PAGE {
                let pos = page * PAGE + i;
                let pc = pos.min(kv_len - 1);
                let r = bt[page] as usize * PAGE + i;
                for kvh in 0..NKV {
                    let qr: Vec<Vec<f64>> = (0..G)
                        .map(|j| (0..HD).map(|d| from_bf16(q[(kvh * G + j) * HD + d])).collect())
                        .collect();
                    let b: Vec<f64> = (0..G)
                        .map(|j| (t[kvh * G + j] - relbias(kvh * G + j, p_q - pc)) * (HD as f64).sqrt())
                        .collect();
                    // x = (Q Q^T)^-1 b by Gaussian elimination with partial pivoting.
                    let mut m = [[0f64; G + 1]; G];
                    for a in 0..G {
                        for c in 0..G { m[a][c] = (0..HD).map(|d| qr[a][d] * qr[c][d]).sum(); }
                        m[a][G] = b[a];
                    }
                    for col in 0..G {
                        let piv = (col..G).max_by(|&x, &y| m[x][col].abs().partial_cmp(&m[y][col].abs()).unwrap()).unwrap();
                        m.swap(col, piv);
                        for a in 0..G {
                            if a != col {
                                let f = m[a][col] / m[col][col];
                                for c in col..=G { m[a][c] -= f * m[col][c]; }
                            }
                        }
                    }
                    let x: Vec<f64> = (0..G).map(|a| m[a][G] / m[a][a]).collect();
                    let ko = (r * NKV + kvh) * HD;
                    for d in 0..HD {
                        let k: f64 = (0..G).map(|j| qr[j][d] * x[j]).sum();
                        kpool[ko + d] = to_bf16(k as f32);
                        vpool[ko + d] = to_bf16(if d % 2 == 0 { 1.0 } else { -1.0 });
                    }
                }
            }
            let (d_k, d_v) = (up_u16(&kpool), up_u16(&vpool));
            let d_o = up_u16(&vec![0xFFFFu16; NQ * HD]);
            let rc = unsafe {
                sdp_paged(d_q.as_ptr(), d_o.as_mut_ptr(), d_a.as_ptr(), 1, kv_len as i32, NQ as i32, NKV as i32,
                          d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE as i32, NBS as i32, pool_blocks as i32,
                          d_rs.as_ptr(), d_pj.as_ptr(), EXT as i32, d_sk.as_ptr(), window as i32)
            };
            assert_eq!(rc, 0, "{name} {place}: rc={rc}");
            gpu.sync();
            let mut ob = vec![0u16; NQ * HD];
            d_o.copy_to_host(&mut ob).unwrap();
            // Reference with a weight multiplier on the spike page (0 excluded, 1 normal, 2 twice),
            // applied to numerator and denominator. Returns per-head (cos, rel, spike share).
            let reference = |mult: f64| -> Vec<(f64, f64, f64)> {
                (0..NQ).map(|h| {
                    let kvh = h / G;
                    let sc: Vec<f64> = (lo..kv_len).map(|pos| score(&kpool, h, pos)).collect();
                    let mx = sc.iter().cloned().fold(sink[h] as f64, f64::max);
                    let mut den = (sink[h] as f64 - mx).exp();
                    let mut spike_w = 0f64;
                    let mut out = vec![0f64; HD];
                    for (j, pos) in (lo..kv_len).enumerate() {
                        let mut w = (sc[j] - mx).exp();
                        if in_spike(pos) { spike_w += w; w *= mult; }
                        den += w;
                        let r = bt[pos / PAGE] as usize * PAGE + pos % PAGE;
                        let vo = (r * NKV + kvh) * HD;
                        for d in 0..HD { out[d] += w * from_bf16(vpool[vo + d]); }
                    }
                    let (mut dot, mut ng, mut nr) = (0f64, 0f64, 0f64);
                    let (mut max_err, mut max_ref) = (0f64, 0f64);
                    for d in 0..HD {
                        let want = out[d] / den * alpha[h * HD + d] as f64;
                        let g = from_bf16(ob[h * HD + d]);
                        assert!(g.is_finite(), "{name} {place}: non-finite output head {h} ch {d}");
                        dot += g * want;
                        ng += g * g;
                        nr += want * want;
                        max_err = max_err.max((g - want).abs());
                        max_ref = max_ref.max(want.abs());
                    }
                    (dot / (ng.sqrt() * nr.sqrt()), max_err / max_ref.max(1e-30), spike_w / den)
                }).collect()
            };
            let normal = reference(1.0);
            let ctrl = reference(0.0);
            let dbl = reference(2.0);
            let share_min = normal.iter().map(|r| r.2).fold(f64::INFINITY, f64::min);
            let share_max = normal.iter().map(|r| r.2).fold(0.0, f64::max);
            let worst_cos = normal.iter().map(|r| r.0).fold(1.0, |a, c| if c.is_nan() || c < a { c } else { a });
            let worst_rel = normal.iter().map(|r| r.1).fold(0.0, f64::max);
            let ctrl_min = ctrl.iter().map(|r| r.1).fold(f64::INFINITY, f64::min);
            let dbl_min = dbl.iter().map(|r| r.1).fold(f64::INFINITY, f64::min);
            println!("SDP-RELBIAS-DECODE-REF {name} spike={place} page={page} share_min={share_min:.4} share_max={share_max:.4} rel={worst_rel:.3e} ctrl_rel_min={ctrl_min:.3e} dbl_rel_min={dbl_min:.3e} cos={worst_cos:.7}");
            assert!(share_min >= 0.2 && share_max <= 0.6,
                    "{name} {place}: spike share {share_min}..{share_max} outside 0.2..0.6 (test-data bug)");
            assert!(worst_cos >= 0.9999, "{name} {place}: worst per-head cosine {worst_cos} < 0.9999");
            assert!(worst_rel <= 1e-2, "{name} {place}: worst per-channel max err / head max abs {worst_rel} > 1e-2");
            assert!(ctrl_min > 1e-2, "{name} {place}: spike-excluded control rel {ctrl_min} <= 1e-2 (test has no power)");
            assert!(dbl_min > 1e-2, "{name} {place}: spike-doubled control rel {dbl_min} <= 1e-2 (test has no power)");
        }
    }
}

// ---------------------------------------------------------------------------
// KD2 (task 12-13-qwen4-dflash2-ptl, U1): the PTL iGPU variant of `laiath_qwen4moe_gdn_core1_rows` /
// `laiath_qwen4moe_gdn_core1_rows_lazy` (sycl/esimd_qwen4moe_gdn_core1_rows.cpp; m = 6..8 K2 = one weight fetch for
// all rows) vs `laiath_qwen4moe_gdn_core_decode` applied row by row (the AR core step chain, state in place, conv
// taps ping-pong), BITWISE, for every m in 2..=8: out rows, state_out[t], conv_out[t]; lazy: n_rep 0 (state_final)
// and a replay leg (3 logged rows replayed with write_base, then m rows: state_base, state_final, out, conv_out).
// On the iGPU every call is exactly 2 device submits (`submit_count`). The m = 8 rows are also checked against the
// f64 host oracle GdnHostRef (cosine >= 0.9999, max_rel <= 1e-3). On another device the wrappers run PR #349's
// `_dgpu` copy, which carries no submit counter: the bitwise legs still run, the submit check is not asserted.
// ---------------------------------------------------------------------------

/// First differing index of two f32 slices by bit pattern.
fn kd2_first_diff(got: &[f32], want: &[f32]) -> Option<(usize, f32, f32)> {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).enumerate().find(|(_, (g, w))| g.to_bits() != w.to_bits()).map(|(i, (g, w))| (i, *g, *w))
}

fn kd2_bitident(what: &str, got: &[f32], want: &[f32]) {
    if let Some((i, g, w)) = kd2_first_diff(got, want) {
        panic!("{what}: not bit-identical at {i}: got {g:e} ({:08x}) want {w:e} ({:08x})", g.to_bits(), w.to_bits());
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_gdn_core1_igpu_m8_bitident_vs_ar_core() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_gdn_core1_rows, laiath_qwen4moe_gdn_core1_rows_lazy, laiath_qwen4moe_gdn_core_decode,
        GDN_CORE1_ROWS_M_MAX, GDN_CORE_DECODE_SCRATCH, GDN_CORE_DECODE_SHAPE, GDN_LAZY_LOG_ROW, GDN_LAZY_LOG_ROWS,
    };
    const MM: usize = GDN_CORE1_ROWS_M_MAX;
    const NREP: usize = 3;
    const NR: usize = NREP + MM; // AR chain rows (replay leg: 3 logged rows + up to 8)
    assert_eq!(MM, 8);
    assert_eq!(GDN_CORE_DECODE_SHAPE, (GH_NQK, GH_NV, GH_SK, GH_HID));
    let gpu = GpuDevice::init().expect("GPU init");
    let igpu = laiath_kernels::gpu::q4m_igpu_batch_kernels();
    println!("Device: {} q4m_igpu_batch_kernels={igpu}", gpu.device_name());
    let (sh0, sh1, sh2, sh3) = (GH_NQK as i32, GH_NV as i32, GH_SK as i32, GH_HID as i32);
    let mut rng = Df2Rng(0x0D2C_0A1E_D2D2);
    let mut sym = |s: f32| rng.unit() * s;
    let conv_w: Vec<f32> = (0..GH_QKV * 4).map(|_| sym(0.5)).collect();
    let ssm_a: Vec<f32> = (0..GH_NV).map(|_| -0.1 - sym(1.0).abs() * 2.0).collect();
    let dt_bias: Vec<f32> = (0..GH_NV).map(|_| sym(1.0)).collect();
    let ssm_norm: Vec<f32> = (0..GH_SK).map(|_| 1.0 + sym(0.2)).collect();
    let nsc = GH_HID * GH_VD / 32;
    let w_sc_h: Vec<u16> = (0..nsc).map(|_| half::f16::from_f32(2.0e-3 + 2.0e-3 * sym(1.0).abs()).to_bits()).collect();
    let w_va: Vec<i8> = (0..GH_HID * GH_VD).map(|_| sym(127.0) as i8).collect();
    let state0: Vec<f32> = (0..GH_NV * GH_SK * GH_SK).map(|_| sym(0.05)).collect();
    let conv0: Vec<f32> = (0..GH_QKV * 3).map(|_| sym(1.0)).collect();
    let qkv: Vec<f32> = (0..NR * GH_QKV).map(|_| sym(1.0)).collect();
    let alpha: Vec<f32> = (0..NR * GH_NV).map(|_| sym(2.0)).collect();
    let beta: Vec<f32> = (0..NR * GH_NV).map(|_| sym(2.0)).collect();
    let gate: Vec<f32> = (0..NR * GH_VD).map(|_| sym(2.0)).collect();
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let rd = |b: &DeviceBuffer<f32>| { let mut v = vec![0f32; b.len()]; b.copy_to_host(&mut v).expect("d2h"); v };
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let d_sc = gpu.alloc::<u16>(nsc).expect("alloc sc");
    d_sc.copy_from_host(&w_sc_h).expect("h2d sc");
    let d_va = gpu.alloc::<i8>(w_va.len()).expect("alloc va");
    d_va.copy_from_host(&w_va).expect("h2d va");
    let (d_qkv, d_al, d_be, d_ga) = (upf(&qkv), upf(&alpha), upf(&beta), upf(&gate));
    let d_o = gpu.alloc::<f32>(MM * GDN_CORE_DECODE_SCRATCH.0).unwrap();
    let d_part = gpu.alloc::<f32>(MM * GDN_CORE_DECODE_SCRATCH.1).unwrap();
    // SAFETY (all row pointers below): offsets stay inside the NR-row input buffers.
    let row = |b: &DeviceBuffer<f32>, w: usize, t: usize| unsafe { b.as_ptr().add(t * w) };

    // ---- AR reference: laiath_qwen4moe_gdn_core_decode row by row over NR rows; per row (out, state, conv).
    let d_st = upf(&state0);
    let d_cv = [upf(&conv0), gpu.alloc::<f32>(conv0.len()).unwrap()];
    let d_out1 = gpu.alloc::<f32>(GH_HID).unwrap();
    let (mut ar_out, mut ar_st, mut ar_cv) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..NR {
        let (ci, co) = (&d_cv[t % 2], &d_cv[(t + 1) % 2]);
        let rc = unsafe {
            laiath_qwen4moe_gdn_core_decode(
                row(&d_qkv, GH_QKV, t), row(&d_al, GH_NV, t), row(&d_be, GH_NV, t), row(&d_ga, GH_VD, t),
                ci.as_ptr(), d_st.as_mut_ptr(), d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(),
                d_sc.as_ptr(), d_va.as_ptr(), d_out1.as_mut_ptr(), co.as_mut_ptr(), d_o.as_mut_ptr(),
                d_part.as_mut_ptr(), sh0, sh1, sh2, sh3)
        };
        assert_eq!(rc, 0, "AR core_decode row {t} rc={rc}");
        gpu.sync();
        ar_out.push(rd(&d_out1));
        ar_st.push(rd(&d_st));
        ar_cv.push(rd(co));
    }

    // f64 host oracle on rows 0..8 of the AR chain (RC28; the iGPU rows equal these bitwise below).
    {
        let host = GdnHostRef {
            conv_w: conv_w.clone(), ssm_a: ssm_a.clone(), dt_bias: dt_bias.clone(), ssm_norm: ssm_norm.clone(),
            w_sc: w_sc_h.iter().map(|b| half::f16::from_bits(*b).to_f64()).collect(), w_va: w_va.clone(),
        };
        let mut st: Vec<f64> = state0.iter().map(|x| *x as f64).collect();
        let mut cv: Vec<f64> = conv0.iter().map(|x| *x as f64).collect();
        let mut worst = (1f64, 0f64);
        for t in 0..MM {
            let (o, _) = host.row(&mut st, &mut cv, &qkv[t * GH_QKV..(t + 1) * GH_QKV],
                                  &alpha[t * GH_NV..(t + 1) * GH_NV], &beta[t * GH_NV..(t + 1) * GH_NV],
                                  &gate[t * GH_VD..(t + 1) * GH_VD]);
            gh_check(&format!("[host] out row {t}"), &ar_out[t], &o, &mut worst);
        }
        let stf: Vec<f64> = st.clone();
        gh_check("[host] state after 8 rows", &ar_st[MM - 1], &stf, &mut worst);
        println!("KD2-HOSTREF rows 0..8: worst cosine {:.7} max_rel {:.3e}", worst.0, worst.1);
    }

    let st_slot: Vec<_> = (0..MM).map(|_| gpu.alloc::<f32>(state0.len()).unwrap()).collect();
    let cv_slot: Vec<_> = (0..MM + NREP).map(|_| gpu.alloc::<f32>(conv0.len()).unwrap()).collect();
    let d_out = gpu.alloc::<f32>(MM * GH_HID).unwrap();
    let d_conv0 = upf(&conv0);
    let lg = [gpu.alloc::<f32>(GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS).unwrap(),
              gpu.alloc::<f32>(GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS).unwrap()];
    let d_fin = gpu.alloc::<f32>(state0.len()).unwrap();
    let mut submits = Vec::new();
    let mut count = |f: &mut dyn FnMut() -> i32, what: &str| {
        let s0 = laiath_kernels::submit_count();
        let rc = f();
        let ds = laiath_kernels::submit_count() - s0;
        assert_eq!(rc, 0, "{what} rc={rc}");
        if igpu {
            assert_eq!(ds, 2, "{what}: {ds} device submits, need 2 (one recurrence launch + one m-row ssm_out)");
        }
        submits.push(ds);
    };
    let check_rows = |what: &str, out: &[f32], r0: usize, m: usize, conv: &[&DeviceBuffer<f32>]| {
        for t in 0..m {
            kd2_bitident(&format!("{what} out row {t}"), &out[t * GH_HID..(t + 1) * GH_HID], &ar_out[r0 + t]);
            kd2_bitident(&format!("{what} conv_out[{t}]"), &rd(conv[t]), &ar_cv[r0 + t]);
        }
    };

    for m in 2..=MM {
        // ---- core1: rows 0..m from (state0, conv0), every snapshot.
        let (mut ci, mut co) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
        let (mut si, mut so) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
        let d_s0 = upf(&state0);
        for t in 0..m {
            ci[t] = if t == 0 { d_conv0.as_ptr() } else { cv_slot[t - 1].as_ptr() };
            co[t] = cv_slot[t].as_mut_ptr();
            si[t] = if t == 0 { d_s0.as_ptr() } else { st_slot[t - 1].as_ptr() };
            so[t] = st_slot[t].as_mut_ptr();
        }
        count(&mut || unsafe {
            laiath_qwen4moe_gdn_core1_rows(
                d_qkv.as_ptr(), d_al.as_ptr(), d_be.as_ptr(), d_ga.as_ptr(), ci.as_ptr(), co.as_ptr(), si.as_ptr(),
                so.as_ptr(), d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(),
                d_out.as_mut_ptr(), d_o.as_mut_ptr(), d_part.as_mut_ptr(), m as i32, sh0, sh1, sh2, sh3)
        }, &format!("[m={m}] core1_rows"));
        gpu.sync();
        let out = rd(&d_out);
        let cvs: Vec<&DeviceBuffer<f32>> = cv_slot.iter().collect();
        check_rows(&format!("[m={m}] core1"), &out, 0, m, &cvs);
        for t in 0..m {
            kd2_bitident(&format!("[m={m}] core1 state_out[{t}]"), &rd(&st_slot[t]), &ar_st[t]);
        }

        // ---- lazy, n_rep 0: rows 0..m, only state_final.
        let d_base = upf(&state0);
        count(&mut || unsafe {
            laiath_qwen4moe_gdn_core1_rows_lazy(
                d_qkv.as_ptr(), d_al.as_ptr(), d_be.as_ptr(), d_ga.as_ptr(), ci.as_ptr(), co.as_ptr(),
                d_base.as_mut_ptr(), d_fin.as_mut_ptr(), std::ptr::null(), lg[1].as_mut_ptr(), 0, 0, 0,
                d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(),
                d_out.as_mut_ptr(), d_o.as_mut_ptr(), d_part.as_mut_ptr(), m as i32, sh0, sh1, sh2, sh3)
        }, &format!("[m={m}] lazy n_rep 0"));
        gpu.sync();
        check_rows(&format!("[m={m}] lazy"), &rd(&d_out), 0, m, &cvs);
        kd2_bitident(&format!("[m={m}] lazy state_final"), &rd(&d_fin), &ar_st[m - 1]);
        kd2_bitident(&format!("[m={m}] lazy state_base untouched"), &rd(&d_base), &state0);

        // ---- lazy replay leg: launch A = rows 0..3 (logs into lg[0]); launch B = rows 3..3+m replaying lg[0]
        // rows [0, 3) with write_base, logging into lg[1].
        let d_base = upf(&state0);
        let d_fina = gpu.alloc::<f32>(state0.len()).unwrap();
        let (mut ca, mut oa) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
        for t in 0..NREP {
            ca[t] = if t == 0 { d_conv0.as_ptr() } else { cv_slot[MM + t - 1].as_ptr() };
            oa[t] = cv_slot[MM + t].as_mut_ptr();
        }
        count(&mut || unsafe {
            laiath_qwen4moe_gdn_core1_rows_lazy(
                d_qkv.as_ptr(), d_al.as_ptr(), d_be.as_ptr(), d_ga.as_ptr(), ca.as_ptr(), oa.as_ptr(),
                d_base.as_mut_ptr(), d_fina.as_mut_ptr(), std::ptr::null(), lg[0].as_mut_ptr(), 0, 0, 0,
                d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(),
                d_out.as_mut_ptr(), d_o.as_mut_ptr(), d_part.as_mut_ptr(), NREP as i32, sh0, sh1, sh2, sh3)
        }, &format!("[m={m}] lazy launch A (3 rows)"));
        let (mut cb, mut ob) = ([std::ptr::null::<f32>(); MM], [std::ptr::null_mut::<f32>(); MM]);
        for t in 0..m {
            cb[t] = if t == 0 { cv_slot[MM + NREP - 1].as_ptr() } else { cv_slot[t - 1].as_ptr() };
            ob[t] = cv_slot[t].as_mut_ptr();
        }
        count(&mut || unsafe {
            laiath_qwen4moe_gdn_core1_rows_lazy(
                row(&d_qkv, GH_QKV, NREP), row(&d_al, GH_NV, NREP), row(&d_be, GH_NV, NREP),
                row(&d_ga, GH_VD, NREP), cb.as_ptr(), ob.as_ptr(), d_base.as_mut_ptr(), d_fin.as_mut_ptr(),
                lg[0].as_ptr(), lg[1].as_mut_ptr(), NREP as i32, 0, 1, d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(),
                d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(), d_out.as_mut_ptr(), d_o.as_mut_ptr(),
                d_part.as_mut_ptr(), m as i32, sh0, sh1, sh2, sh3)
        }, &format!("[m={m}] lazy launch B (n_rep 3, write_base)"));
        gpu.sync();
        check_rows(&format!("[m={m}] lazy replay"), &rd(&d_out), NREP, m, &cvs);
        kd2_bitident(&format!("[m={m}] lazy replay state_base"), &rd(&d_base), &ar_st[NREP - 1]);
        kd2_bitident(&format!("[m={m}] lazy replay state_final"), &rd(&d_fin), &ar_st[NREP + m - 1]);
        let fh = rd(&d_fin);
        let h = fh.iter().chain(rd(&d_out)[..m * GH_HID].iter())
            .fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        println!("KD2-BITIDENT m={m}: core1 out/state_out/conv_out, lazy n_rep 0, lazy replay = AR core chain \
                  bitwise; hash {h:016x}");
    }
    println!("KD2-SUBMITS igpu={igpu} per call {:?}", submits);
    println!("*** PASS q4m_gdn_core1_igpu_m8 (m 2..=8 core1 + lazy bit-identical to the AR core step chain, \
              2 submits per call on the iGPU) ***");
}

// ---------------------------------------------------------------------------
// C-NULL (task 12-16-qwen4-cpu-expert-enable WP-S1q6): the qwen4moe Q4_K offload experts kernel
// (`laiath_qwen4moe_moe_q4k_experts`, esimd_qwen4moe_moe_kq_rows.cpp, and its dGPU twin
// `laiath_qwen4moe_moe_q4k_experts_dgpu`) with null record entries (CPU slots) against an f64 host oracle of the
// Q4_K gate/up + Q5_K down + Q8_0 shared-down layer; and `laiath_moe_cpu_combine_f32` against a host f32 add.
// ---------------------------------------------------------------------------
mod q4m_cnull {
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    pub const HIDDEN: usize = 2048;
    pub const FFN: usize = 512;
    pub const K: usize = 8;
    const NB: usize = 4096; // quant blocks per expert matrix
    const REC_UP: usize = NB * 144; // Q4_K SOA: d, dmin, scales (12), qs (128)
    const REC_DOWN: usize = 2 * REC_UP;
    pub const REC_BYTES: usize = REC_DOWN + NB * 176; // Q5_K SOA: d, dmin, scales, qh (32), qs
    const POISON: u32 = 0x7fa5_a5a5;

    unsafe extern "C" {
        // dGPU twin (sycl/dgpu_esimd_qwen4moe_moe_kq_rows.cpp); no Rust wrapper calls it, same signature.
        fn laiath_qwen4moe_moe_q4k_experts_dgpu(
            rec: *const *const u8, sh_down_sc: *const u16, sh_down_va: *const i8,
            out: *mut f32, idx: *const i32, wgt: *const f32, act: *mut f32, sha: *const f32, ssc: *const f32,
            xr: *const f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
    }

    pub struct Rng(u64);
    impl Rng {
        pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        pub fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
        pub fn normal(&mut self) -> f32 {
            let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
            let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
            ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        }
    }

    fn h16(b: &[u8], off: usize) -> f64 { half::f16::from_le_bytes([b[off], b[off + 1]]).to_f64() }

    /// K-quant 12-byte packed (scale, min) pairs of one 256-block (same decode as the kernel's q4k_blk_acc).
    fn kscales(s: &[u8]) -> ([f64; 8], [f64; 8]) {
        let (mut sc, mut mn) = ([0.0; 8], [0.0; 8]);
        for i in 0..4 {
            let (a, c, e) = (s[i] as u32, s[4 + i] as u32, s[8 + i] as u32);
            sc[i] = (a & 63) as f64;
            mn[i] = (c & 63) as f64;
            sc[4 + i] = ((e & 0xF) | ((a >> 6) << 4)) as f64;
            mn[4 + i] = ((e >> 4) | ((c >> 6) << 4)) as f64;
        }
        (sc, mn)
    }

    /// Row `row` (8 blocks over 2048) of the Q4_K SOA matrix at record offset `m`, dotted with x.
    fn q4k_row_dot(rec: &[u8], m: usize, row: usize, x: &[f32]) -> f64 {
        let mut acc = 0.0;
        for b in 0..8 {
            let blk = row * 8 + b;
            let (d, dm) = (h16(rec, m + blk * 2), h16(rec, m + NB * 2 + blk * 2));
            let (sc, mn) = kscales(&rec[m + NB * 4 + blk * 12..]);
            let qs = &rec[m + NB * 16 + blk * 128..m + NB * 16 + blk * 128 + 128];
            for ch in 0..4 {
                for i in 0..32 {
                    let p = qs[ch * 32 + i];
                    let lo = (p & 0xF) as f64 * sc[2 * ch] * d - mn[2 * ch] * dm;
                    let hi = (p >> 4) as f64 * sc[2 * ch + 1] * d - mn[2 * ch + 1] * dm;
                    acc += lo * x[b * 256 + ch * 64 + i] as f64 + hi * x[b * 256 + ch * 64 + 32 + i] as f64;
                }
            }
        }
        acc
    }

    /// Row `row` (2 blocks over 512) of the Q5_K SOA matrix at record offset `m`, dotted with a.
    fn q5k_row_dot(rec: &[u8], m: usize, row: usize, a: &[f64]) -> f64 {
        let mut acc = 0.0;
        for b in 0..2 {
            let blk = row * 2 + b;
            let (d, dm) = (h16(rec, m + blk * 2), h16(rec, m + NB * 2 + blk * 2));
            let (sc, mn) = kscales(&rec[m + NB * 4 + blk * 12..]);
            let qh = &rec[m + NB * 16 + blk * 32..m + NB * 16 + blk * 32 + 32];
            let qs = &rec[m + NB * 48 + blk * 128..m + NB * 48 + blk * 128 + 128];
            for c in 0..4 {
                for i in 0..32 {
                    let (p, h) = (qs[c * 32 + i] as u32, qh[i] as u32);
                    let lo_q = (p & 0xF) | (((h >> (2 * c)) & 1) << 4);
                    let hi_q = (p >> 4) | (((h >> (2 * c + 1)) & 1) << 4);
                    let lo = lo_q as f64 * sc[2 * c] * d - mn[2 * c] * dm;
                    let hi = hi_q as f64 * sc[2 * c + 1] * d - mn[2 * c + 1] * dm;
                    acc += lo * a[b * 256 + c * 64 + i] + hi * a[b * 256 + c * 64 + 32 + i];
                }
            }
        }
        acc
    }

    pub struct Fix {
        pub gpu: GpuDevice,
        pub recs: Vec<Vec<u8>>,
        dev: Vec<DeviceBuffer<u8>>,
        sd_sc: Vec<u16>,
        sd_va: Vec<i8>,
        dsc: DeviceBuffer<u16>,
        dva: DeviceBuffer<i8>,
    }

    fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    }
    fn down<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut h = vec![T::default(); n];
        b.copy_to_host(&mut h).unwrap();
        h
    }

    /// One row-major problem: idx / wgt [m*8], null [m*8] (true = CPU slot), xr [m*2048], sha [m*512], ssc [m].
    pub struct Prob { pub m: usize, pub idx: Vec<i32>, pub wgt: Vec<f32>, pub null: Vec<bool>, pub xr: Vec<f32>, pub sha: Vec<f32>, pub ssc: Vec<f32> }

    impl Prob {
        pub fn new(rng: &mut Rng, idx: Vec<i32>, null_at: &[usize]) -> Prob {
            let m = idx.len() / K;
            let mut wgt = Vec::with_capacity(m * K);
            for _ in 0..m {
                // Weights 0.5 .. 1.5 before normalisation: every slot carries >= ~4 % of the row (control power).
                let w: Vec<f32> = (0..K).map(|_| 0.5 + rng.unit()).collect();
                let s: f32 = w.iter().sum();
                wgt.extend(w.iter().map(|v| v / s));
            }
            let mut null = vec![false; m * K];
            for &p in null_at { null[p] = true; }
            Prob {
                m, idx, wgt, null,
                xr: (0..m * HIDDEN).map(|_| rng.normal()).collect(),
                sha: (0..m * FFN).map(|_| 0.1 * rng.normal()).collect(),
                ssc: (0..m).map(|_| 0.1 + 0.8 * rng.unit()).collect(),
            }
        }
    }

    impl Fix {
        pub fn new(seed: u64, n_rec: usize) -> Fix {
            let gpu = GpuDevice::init().expect("GPU init");
            let mut rng = Rng::new(seed);
            let mut recs = Vec::with_capacity(n_rec);
            for _ in 0..n_rec {
                let mut r = vec![0u8; REC_BYTES];
                for c in r.chunks_mut(8) { let v = rng.next().to_le_bytes(); c.copy_from_slice(&v[..c.len()]); }
                // d and dmin planes (first NB * 4 bytes of each matrix): small positive f16 scales.
                for base in [0, REC_UP, REC_DOWN] {
                    for c in r[base..base + NB * 4].chunks_exact_mut(2) {
                        c.copy_from_slice(&half::f16::from_f32(0.001 + 0.007 * rng.unit()).to_le_bytes());
                    }
                }
                recs.push(r);
            }
            let dev: Vec<DeviceBuffer<u8>> = recs.iter().map(|r| up(&gpu, r)).collect();
            for d in &dev { assert_eq!(d.as_ptr() as usize % 64, 0, "record allocation not 64 B aligned"); }
            let sd_sc: Vec<u16> = (0..HIDDEN * FFN / 32).map(|_| half::f16::from_f32(0.001 + 0.007 * rng.unit()).to_bits()).collect();
            let sd_va: Vec<i8> = (0..HIDDEN * FFN).map(|_| rng.next() as u8 as i8).collect();
            let (dsc, dva) = (up(&gpu, &sd_sc), up(&gpu, &sd_va));
            Fix { gpu, recs, dev, sd_sc, sd_va, dsc, dva }
        }

        /// One experts call: `nulls` true uses null table entries for p.null slots, else every entry is valid;
        /// `wgt` overrides p.wgt. Returns (out bits, act bits); out and act start poisoned.
        pub fn run(&self, p: &Prob, nulls: bool, wgt: &[f32], dgpu: bool) -> (Vec<u32>, Vec<u32>) {
            let m = p.m;
            let tab: Vec<u64> = (0..m * K)
                .map(|i| if nulls && p.null[i] { 0 } else { self.dev[p.idx[i] as usize].as_ptr() as u64 })
                .collect();
            let (dtab, didx, dwgt) = (up(&self.gpu, &tab), up(&self.gpu, &p.idx), up(&self.gpu, wgt));
            let (dxr, dsha, dssc) = (up(&self.gpu, &p.xr), up(&self.gpu, &p.sha), up(&self.gpu, &p.ssc));
            let dout = up(&self.gpu, &vec![f32::from_bits(POISON); m * HIDDEN]);
            let dact = up(&self.gpu, &vec![f32::from_bits(POISON); m * K * FFN]);
            let a = (dtab.as_ptr() as *const *const u8, self.dsc.as_ptr(), self.dva.as_ptr(), dout.as_mut_ptr(),
                     didx.as_ptr(), dwgt.as_ptr(), dact.as_mut_ptr(), dsha.as_ptr(), dssc.as_ptr(), dxr.as_ptr());
            let (hd, ff, ne, k, mi) = (HIDDEN as i32, FFN as i32, 256, K as i32, m as i32);
            let rc = unsafe {
                if dgpu {
                    laiath_qwen4moe_moe_q4k_experts_dgpu(a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, hd, ff, ne, k, mi)
                } else {
                    laiath_kernels::qwen4moe::laiath_qwen4moe_moe_q4k_experts(a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, hd, ff, ne, k, mi)
                }
            };
            assert_eq!(rc, 0, "laiath_qwen4moe_moe_q4k_experts rc (dgpu={dgpu})");
            self.gpu.sync();
            (down(&dout, m * HIDDEN).iter().map(|v| v.to_bits()).collect(),
             down(&dact, m * K * FFN).iter().map(|v| v.to_bits()).collect())
        }

        /// f64 oracle of row r: sum over the slots not in `skip` of wgt * Q5_K down(swiglu(Q4_K gate, up)) plus
        /// ssc * Q8_0 shared down(sha).
        pub fn oracle_row(&self, p: &Prob, r: usize, skip: &[bool]) -> Vec<f64> {
            let xr = &p.xr[r * HIDDEN..(r + 1) * HIDDEN];
            let mut out = vec![0.0f64; HIDDEN];
            for j in 0..K {
                if skip[r * K + j] { continue; }
                let rec = &self.recs[p.idx[r * K + j] as usize];
                let act: Vec<f64> = (0..FFN).map(|f| {
                    let g = q4k_row_dot(rec, 0, f, xr);
                    let u = q4k_row_dot(rec, REC_UP, f, xr);
                    g / (1.0 + (-g).exp()) * u
                }).collect();
                let w = p.wgt[r * K + j] as f64;
                for (i, o) in out.iter_mut().enumerate() { *o += w * q5k_row_dot(rec, REC_DOWN, i, &act); }
            }
            let sha = &p.sha[r * FFN..(r + 1) * FFN];
            for (i, o) in out.iter_mut().enumerate() {
                let mut s = 0.0;
                for k in 0..FFN {
                    s += self.sd_va[i * FFN + k] as f64 * sha[k] as f64
                        * half::f16::from_bits(self.sd_sc[i * 16 + k / 32]).to_f64();
                }
                *o += p.ssc[r] as f64 * s;
            }
            out
        }
    }

    /// (cosine, max |got - want| / max |want|) of one row.
    pub fn cmp(got: &[u32], want: &[f64]) -> (f64, f64) {
        let g: Vec<f64> = got.iter().map(|&b| f32::from_bits(b) as f64).collect();
        let (mut dot, mut ng, mut nw, mut err, mut mx) = (0.0, 0.0, 0.0, 0.0f64, 0.0f64);
        for (a, b) in g.iter().zip(want) {
            dot += a * b; ng += a * a; nw += b * b;
            err = err.max((a - b).abs());
            mx = mx.max(b.abs());
        }
        (dot / (ng.sqrt() * nw.sqrt()), err / mx)
    }
}

/// C-NULL: null record entries of the qwen4moe Q4_K offload experts kernel (both twins) are skipped. Per case: the
/// null run is (1) bit-equal to the full table with the null slots' weights set to 0, (2) within cos >= 0.9999 and
/// rel <= 1e-3 of an f64 host oracle without the null slots, while the oracle WITH them is > 1e-2 away (power),
/// (3) bit-equal on a repeat (R2R) and between the two twins, (4) leaves act of every null slot unwritten. A
/// no-null table: R2R bit-equal and within the oracle bound. Cases: m = 1, m = 3 with a repeated expert whose
/// earlier pair is null (the owner moves to the later non-null pair), m = 5 with one all-null row.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert,qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qwen4moe_q4k_experts_null_record_vs_oracle() {
    use q4m_cnull::*;
    let fx = Fix::new(0xC0_4E11, 14);
    let mut rng = Rng::new(77);
    let r8 = |v: [i32; 8]| v.to_vec();
    let cases: Vec<(&str, Vec<i32>, Vec<usize>)> = vec![
        ("m1", r8([0, 1, 2, 3, 4, 5, 6, 7]), vec![1, 6]),
        ("m3-repeat", [r8([0, 1, 2, 3, 4, 5, 6, 7]), r8([8, 3, 9, 10, 11, 12, 13, 0]), r8([3, 3, 1, 9, 2, 12, 4, 5])].concat(),
         // expert 3: pair (0,3) null (owner moves to (1,1)), (1,1) valid, (2,0) null, (2,1) valid (repeat in one row,
         // one entry null); expert 9: (1,2) null, (2,3) valid.
         vec![3, 16, 10]),
        ("m5-allnull-row", [r8([0, 1, 2, 3, 4, 5, 6, 7]), r8([7, 6, 5, 4, 3, 2, 1, 0]), r8([8, 9, 10, 11, 12, 13, 0, 1]),
                            r8([2, 4, 6, 8, 10, 12, 1, 3]), r8([13, 11, 9, 7, 5, 3, 1, 0])].concat(),
         (8..16).chain([0, 21, 34, 39]).collect()),
    ];
    for (name, idx, nulls) in cases {
        let p = Prob::new(&mut rng, idx, &nulls);
        let m = p.m;
        let wz: Vec<f32> = p.wgt.iter().zip(&p.null).map(|(&w, &n)| if n { 0.0 } else { w }).collect();
        let (out_n, act_n) = fx.run(&p, true, &p.wgt, false);
        let (out_z, _) = fx.run(&p, false, &wz, false);
        let (out_n2, act_n2) = fx.run(&p, true, &p.wgt, false);
        let (out_d, act_d) = fx.run(&p, true, &p.wgt, true);
        assert!(out_n == out_z, "{name}: null run != zero-weight reference ({} of {} differ)",
                out_n.iter().zip(&out_z).filter(|(a, b)| a != b).count(), out_n.len());
        assert!(out_n == out_n2 && act_n == act_n2, "{name}: null run not R2R bit-equal");
        assert!(out_n == out_d && act_n == act_d, "{name}: dGPU twin differs from the offload entry");
        for s in 0..m * K {
            let a = &act_n[s * FFN..(s + 1) * FFN];
            if p.null[s] {
                assert!(a.iter().all(|&v| v == 0x7fa5_a5a5), "{name}: act of null slot {s} written");
            } else {
                assert!(a.iter().all(|&v| v != 0x7fa5_a5a5), "{name}: act of valid slot {s} not written");
            }
        }
        let none = vec![false; m * K];
        let (out_f, _) = fx.run(&p, false, &p.wgt, false);
        let (out_f2, _) = fx.run(&p, false, &p.wgt, false);
        assert!(out_f == out_f2, "{name}: no-null run not R2R bit-equal");
        for r in 0..m {
            let row = |v: &Vec<u32>| v[r * HIDDEN..(r + 1) * HIDDEN].to_vec();
            let (cos, rel) = cmp(&row(&out_n), &fx.oracle_row(&p, r, &p.null));
            let full = fx.oracle_row(&p, r, &none);
            let (cos_f, rel_f) = cmp(&row(&out_f), &full);
            let (_, rel_ctrl) = cmp(&row(&out_n), &full);
            let row_nulls = p.null[r * K..(r + 1) * K].iter().filter(|&&n| n).count();
            println!("Q4M-CNULL {name} row={r} nulls={row_nulls} cos={cos:.8} rel={rel:.3e} nonull_cos={cos_f:.8} nonull_rel={rel_f:.3e} ctrl_rel={rel_ctrl:.3e}");
            assert!(cos >= 0.9999 && rel <= 1e-3, "{name} row {r}: null run vs oracle cos {cos} rel {rel}");
            assert!(cos_f >= 0.9999 && rel_f <= 1e-3, "{name} row {r}: no-null run vs oracle cos {cos_f} rel {rel_f}");
            if row_nulls > 0 {
                assert!(rel_ctrl > 1e-2, "{name} row {r}: oracle with the null slots is only {rel_ctrl} away (no power)");
            }
        }
    }
}

/// C-NULL f32 combine: `laiath_moe_cpu_combine_f32` (moe_tier_ops.cpp) gives out[i] == f32(out[i] + y[i]) bit for
/// bit for host-USM and device y, seq_len 1 / 3 / 5, leaves the tail past seq_len*hidden untouched, and returns -1
/// without a launch on null / non-USM pointers and zero dimensions.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_cpu_combine_f32_vs_host_add() {
    use laiath_kernels::gpu::{raw_moe_cpu_combine_f32, HostBuffer};
    use q4m_cnull::{Rng, HIDDEN};
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xC0B1);
    const TAIL: usize = 64;
    let mut cases = 0;
    for seq_len in [1usize, 3, 5] {
        let n = seq_len * HIDDEN;
        let y: Vec<f32> = (0..n).map(|_| 4.0 * rng.normal()).collect();
        let o0: Vec<f32> = (0..n + TAIL).map(|i| if i < n { 100.0 * rng.normal() } else { f32::from_bits(0x7fa5_a5a5) }).collect();
        let want: Vec<u32> = (0..n + TAIL).map(|i| if i < n { (o0[i] + y[i]).to_bits() } else { o0[i].to_bits() }).collect();
        let hy = HostBuffer::new(n * 4).expect("host USM");
        unsafe { hy.write(0, std::slice::from_raw_parts(y.as_ptr() as *const u8, n * 4)); }
        let dy = gpu.alloc::<f32>(n).unwrap();
        dy.copy_from_host(&y).unwrap();
        for (kind, yp) in [("host", hy.as_ptr() as *const f32), ("device", dy.as_ptr())] {
            let out = gpu.alloc::<f32>(n + TAIL).unwrap();
            out.copy_from_host(&o0).unwrap();
            assert_eq!(raw_moe_cpu_combine_f32(yp, out.as_mut_ptr(), HIDDEN, seq_len), 0, "combine_f32 rc ({kind})");
            gpu.sync();
            let mut got = vec![0.0f32; n + TAIL];
            out.copy_to_host(&mut got).unwrap();
            let bad = got.iter().zip(&want).filter(|(g, w)| g.to_bits() != **w).count();
            assert_eq!(bad, 0, "combine_f32 seq_len={seq_len} y={kind}: {bad} elements differ from the host add / tail");
            cases += 1;
        }
    }
    let out = gpu.alloc::<f32>(HIDDEN).unwrap();
    let yv = vec![1.0f32; HIDDEN];
    let dy = gpu.alloc::<f32>(HIDDEN).unwrap();
    assert_eq!(raw_moe_cpu_combine_f32(std::ptr::null(), out.as_mut_ptr(), HIDDEN, 1), -1, "null y");
    assert_eq!(raw_moe_cpu_combine_f32(dy.as_ptr(), std::ptr::null_mut(), HIDDEN, 1), -1, "null out");
    assert_eq!(raw_moe_cpu_combine_f32(yv.as_ptr(), out.as_mut_ptr(), HIDDEN, 1), -1, "non-USM y");
    assert_eq!(raw_moe_cpu_combine_f32(dy.as_ptr(), out.as_mut_ptr(), 0, 1), -1, "hidden 0");
    assert_eq!(raw_moe_cpu_combine_f32(dy.as_ptr(), out.as_mut_ptr(), HIDDEN, 0), -1, "seq_len 0");
    println!("Q4M-CNULL combine_f32 cases={cases} bit-exact vs host add, tail untouched, -1 contract ok");
}

// ---------------------------------------------------------------------------
// KD1 (task 12-11-qwen38-flash-iq2-mtp, scope/kd1-head-moe.md): Q2_0 routed gate/up + SwiGLU
// through `laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype = 42)` at the qwen4exp MTP head
// shape (512-expert fused gate_up [E, 1280, 2560] in Q2_0, gate rows [0, 640), up rows
// [640, 1280); top-10; rows m = 1..5). Oracle: `laiath_model::dequant_ref::dequant_row(42, ..)`
// + f64 dots + f64 SwiGLU. Gates per output row: rel-L2 <= 1e-3, cosine >= 0.9999; plus m- and
// chunk-layout invariance (bit-exact), null slot = +0 rows, shape guards rc -4, 4-run bit-exact.
// ---------------------------------------------------------------------------

struct Kd1Rng(u64);
impl Kd1Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}

/// Random Q2_0 bytes: per 18-byte block a signed normal fp16 d (|d| in 2^-7..2^-3) + 16 code bytes.
fn kd1_gen_q2_0(rng: &mut Kd1Rng, n_blocks: usize) -> Vec<u8> {
    let mut w = vec![0u8; n_blocks * 18];
    for blk in w.chunks_mut(18) {
        let e = 8 + (rng.next() % 5) as u16;
        let m = (rng.next() & 0x3FF) as u16;
        let s = ((rng.next() & 1) as u16) << 15;
        blk[..2].copy_from_slice(&(s | (e << 10) | m).to_le_bytes());
        for b in &mut blk[2..] {
            *b = rng.next() as u8;
        }
    }
    w
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_gate_up_swiglu_q2_0_grouped_vs_cpu_ref() {
    use laiath_kernels::dequant_iq2::laiath_esimd_moe_gate_up_swiglu_iq_grouped as grouped;
    use laiath_model::dequant_ref::dequant_row;
    const FF: usize = 640;
    const HID: usize = 2560;
    const K: usize = 10;
    const E_TAB: usize = 12;
    const M_MAX: usize = 5;
    const RB: usize = HID / 64 * 18; // 720 B per row
    const HALF: usize = FF * RB; // 460800 B: gate half = up offset
    const EXP: usize = 2 * HALF; // 921600 B per fused expert
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Kd1Rng(0x0D1_5EED);
    let tab = kd1_gen_q2_0(&mut rng, E_TAB * EXP / 18);
    let used: [usize; K] = [11, 0, 3, 7, 9, 5, 2, 10, 4, 1];
    let x: Vec<f32> = (0..M_MAX * HID).map(|_| rng.unit()).collect();

    // CPU oracle: ref[(t*K + i)*FF + n] = silu(g) * u in f64.
    let mut refv = vec![0f64; M_MAX * K * FF];
    let mut wf = vec![0f32; 2 * FF * HID];
    for (i, &e) in used.iter().enumerate() {
        let ex = &tab[e * EXP..(e + 1) * EXP];
        for r in 0..2 * FF {
            dequant_row(42, &ex[r * RB..(r + 1) * RB], &mut wf[r * HID..(r + 1) * HID]).expect("dequant_row");
        }
        for t in 0..M_MAX {
            let xt = &x[t * HID..(t + 1) * HID];
            for n in 0..FF {
                let dot = |row: usize| -> f64 {
                    wf[row * HID..(row + 1) * HID].iter().zip(xt).map(|(&a, &b)| a as f64 * b as f64).sum()
                };
                let (g, u) = (dot(n), dot(FF + n));
                refv[(t * K + i) * FF + n] = g / (1.0 + (-g).exp()) * u;
            }
        }
    }

    let d_tab = gpu.alloc::<u8>(tab.len()).expect("alloc tab");
    d_tab.copy_from_host(&tab).expect("h2d tab");
    let base = d_tab.as_ptr() as u64;
    let gate_h: Vec<u64> = used.iter().map(|&e| base + (e * EXP) as u64).collect();
    let up_h: Vec<u64> = gate_h.iter().map(|&p| p + HALF as u64).collect();
    let d_gate = gpu.alloc::<u64>(K).expect("alloc gate ptrs");
    let d_up = gpu.alloc::<u64>(K).expect("alloc up ptrs");
    d_gate.copy_from_host(&gate_h).expect("h2d gate ptrs");
    d_up.copy_from_host(&up_h).expect("h2d up ptrs");
    let d_x = gpu.alloc::<f32>(M_MAX * HID).expect("alloc x");
    d_x.copy_from_host(&x).expect("h2d x");
    // One guard row past M_MAX*K rows; never zeroed between runs (R2R residue invariant).
    let n_out = (M_MAX * K + 1) * FF;
    let d_out = gpu.alloc::<f32>(n_out).expect("alloc out");
    let sentinel = f32::from_bits(0x7F80_00A5);
    d_out.copy_from_host(&vec![sentinel; n_out]).expect("h2d out");
    let d_chunks = gpu.alloc::<i32>(4 * M_MAX * K).expect("alloc chunks");

    let run = |chunks: &[i32], gp: *const u64| -> Vec<f32> {
        d_chunks.copy_from_host(chunks).expect("h2d chunks");
        let rc = unsafe {
            grouped(42, gp as *const *const u8, d_up.as_ptr() as *const *const u8, d_chunks.as_ptr(),
                (chunks.len() / 4) as i32, d_x.as_ptr(), d_out.as_mut_ptr(), FF as i32, HID as i32)
        };
        assert_eq!(rc, 0, "q2_0 grouped rc");
        gpu.sync();
        let mut h = vec![0f32; n_out];
        d_out.copy_to_host(&mut h).expect("d2h out");
        h
    };
    // Verify-row layout: chunk (t, i) = {i, t, t*K + i, 1}.
    let verify_chunks = |m: usize| -> Vec<i32> {
        (0..m).flat_map(|t| (0..K).flat_map(move |i| [i as i32, t as i32, (t * K + i) as i32, 1])).collect()
    };

    let full = run(&verify_chunks(M_MAX), d_gate.as_ptr());
    assert!(full[M_MAX * K * FF..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "wrote past the last row");
    let got = &full[..M_MAX * K * FF];
    assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    for row in 0..M_MAX * K {
        let (g, r) = (&got[row * FF..(row + 1) * FF], &refv[row * FF..(row + 1) * FF]);
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for n in 0..FF {
            let gi = g[n] as f64;
            e2 += (gi - r[n]) * (gi - r[n]);
            r2 += r[n] * r[n];
            g2 += gi * gi;
            gr += gi * r[n];
        }
        let rel = (e2 / r2.max(1e-30)).sqrt();
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        worst_rel = worst_rel.max(rel);
        worst_cos = worst_cos.min(cos);
        assert!(rel <= 1e-3, "row {row}: rel-L2 {rel:.3e} > 1e-3");
        assert!(cos >= 0.9999, "row {row}: cosine {cos:.6} < 0.9999");
    }
    println!("  q2_0 grouped gate/up m={M_MAX} k={K}: worst rel-L2 {worst_rel:.3e} worst cosine {worst_cos:.8}");

    // m invariance: rows of m = 1..4 are bit-identical to the same rows of m = 5.
    for m in 1..M_MAX {
        let h = run(&verify_chunks(m), d_gate.as_ptr());
        assert!(h[..m * K * FF].iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()), "m={m} rows differ from m=5");
    }
    // Chunk-layout invariance: prefill-style chunks {i, 0, i*M, M} (nt = M per expert) give the
    // same rows (out row i*M + t holds (t, i)).
    let pre: Vec<i32> = (0..K).flat_map(|i| [i as i32, 0, (i * M_MAX) as i32, M_MAX as i32]).collect();
    let h = run(&pre, d_gate.as_ptr());
    for t in 0..M_MAX {
        for i in 0..K {
            let (a, b) = (&h[(i * M_MAX + t) * FF..][..FF], &got[(t * K + i) * FF..][..FF]);
            assert!(a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()), "nt={M_MAX} chunk rows differ (t={t} i={i})");
        }
    }
    // Run-to-run: 4 launches into the never-zeroed output are bit-identical.
    let vc = verify_chunks(M_MAX);
    for r in 1..4 {
        let h = run(&vc, d_gate.as_ptr());
        assert!(h.iter().zip(&full).all(|(a, b)| a.to_bits() == b.to_bits()), "R2R run {r} differs");
    }
    // Null slot: gate pointer of slot 3 = null -> its rows are exactly +0.0, other rows unchanged.
    let mut gate_null = gate_h.clone();
    gate_null[3] = 0;
    let d_gate_null = gpu.alloc::<u64>(K).expect("alloc null ptrs");
    d_gate_null.copy_from_host(&gate_null).expect("h2d null ptrs");
    let h = run(&vc, d_gate_null.as_ptr());
    for row in 0..M_MAX * K {
        let s = &h[row * FF..(row + 1) * FF];
        if row % K == 3 {
            assert!(s.iter().all(|v| v.to_bits() == 0), "null slot row {row} not +0");
        } else {
            assert!(s.iter().zip(&got[row * FF..]).all(|(a, b)| a.to_bits() == b.to_bits()), "row {row} changed by null slot");
        }
    }
    // Shape guards: nrows % 8 != 0, ncols % 64 != 0.
    let rc1 = unsafe { grouped(42, d_gate.as_ptr() as _, d_up.as_ptr() as _, d_chunks.as_ptr(), 1, d_x.as_ptr(), d_out.as_mut_ptr(), 644, HID as i32) };
    let rc2 = unsafe { grouped(42, d_gate.as_ptr() as _, d_up.as_ptr() as _, d_chunks.as_ptr(), 1, d_x.as_ptr(), d_out.as_mut_ptr(), FF as i32, 96) };
    assert_eq!((rc1, rc2), (-4, -4), "shape guard rc");

    // Timing (information): decode m = 1 (chunks {i, 0, i, 1}), mean of 200 launches.
    let dec: Vec<i32> = (0..K as i32).flat_map(|i| [i, 0, i, 1]).collect();
    d_chunks.copy_from_host(&dec).expect("h2d chunks");
    let launch = || unsafe {
        grouped(42, d_gate.as_ptr() as _, d_up.as_ptr() as _, d_chunks.as_ptr(), K as i32, d_x.as_ptr(), d_out.as_mut_ptr(), FF as i32, HID as i32)
    };
    for _ in 0..20 {
        assert_eq!(launch(), 0);
    }
    gpu.sync();
    let t0 = std::time::Instant::now();
    for _ in 0..200 {
        assert_eq!(launch(), 0);
    }
    gpu.sync();
    println!("KD1-TIMING q2_0 grouped gate/up decode k={K} {FF}x{HID}: {:.1} us/call", t0.elapsed().as_secs_f64() * 1e6 / 200.0);
    println!("*** PASS *** q2_0 grouped gate/up + SwiGLU vs CPU reference (m=1..5, layouts, null slot, R2R)");
}

// ---------------------------------------------------------------------------
// GV2 (task 12-11-qwen38-flash-iq2-mtp perf round, esimd_dequant_iq2.cpp): grouped IQ gate/up +
// SwiGLU (IQ2_S / IQ2_XXS / IQ1_M) through the m-row verify entry
// `laiath_esimd_moe_gate_up_swiglu_iq_rows` (cross-row expert dedup) and the decode entry
// `laiath_esimd_moe_gate_up_swiglu_iq_grouped`, at the qwen4exp expert shape (640 x 2560, top-10),
// m = 3 rows sharing 4 of row 0's experts. Oracle: `dequant_row` f32 weights + f64 dots + f64
// SwiGLU; per output row rel-L2 <= 1e-3 and cosine >= 0.9999; rows-entry row p == decode-entry
// row j over x row r bit-exact; 4-run bit-exact. (Bit-equality to the K2 kernel itself:
// gpu_q38_gv2_gateup_test.rs.)
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_gate_up_swiglu_iq_rows_gv2_vs_cpu_ref() {
    use laiath_kernels::dequant_iq2::{
        laiath_esimd_moe_gate_up_swiglu_iq_grouped as grouped, laiath_esimd_moe_gate_up_swiglu_iq_rows as rows,
    };
    use laiath_model::dequant_ref::dequant_row;
    const FF: usize = 640;
    const HID: usize = 2560;
    const K: usize = 10;
    const M: usize = 3;
    const E_TAB: usize = 14;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Kd1Rng(0x6202_5EED);
    let x: Vec<f32> = (0..M * HID).map(|_| rng.unit()).collect();
    // Row 0 = experts 0..10; rows 1, 2 keep 4 of row 0's experts at other positions + 6 others.
    let sel: [[usize; K]; M] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [10, 3, 11, 12, 0, 13, 7, 4, 1, 2],
        [9, 8, 13, 12, 11, 10, 5, 6, 3, 2],
    ];
    let d_x = gpu.alloc::<f32>(M * HID).expect("alloc x");
    d_x.copy_from_host(&x).expect("h2d x");
    let n_out = (M * K + 1) * FF;
    let sentinel = f32::from_bits(0x7F80_00A5);
    let d_out = gpu.alloc::<f32>(n_out).expect("alloc out");
    let d_ch = gpu.alloc::<i32>(4 * M * K).expect("alloc chunks");
    for (dtype, name, bb) in [(22u32, "IQ2_S", 82usize), (16, "IQ2_XXS", 66), (29, "IQ1_M", 56)] {
        let rb = HID / 256 * bb;
        let g_len = FF * rb;
        // Random blocks with a finite normal fp16 scale (IQ1_M: scale nibbles in the sc words).
        let mut tab = vec![0u8; E_TAB * 2 * g_len];
        for blk in tab.chunks_mut(bb) {
            for b in blk.iter_mut() { *b = rng.next() as u8; }
            let e = 8 + (rng.next() % 5) as u16;
            let d = (((rng.next() & 1) as u16) << 15) | (e << 10) | (rng.next() & 0x3FF) as u16;
            if dtype == 29 {
                for i in 0..4 {
                    let o = 48 + 2 * i;
                    let sc = u16::from_le_bytes([blk[o], blk[o + 1]]);
                    blk[o..o + 2].copy_from_slice(&((sc & 0x0FFF) | (((d >> (4 * i)) & 0xF) << 12)).to_le_bytes());
                }
            } else {
                blk[..2].copy_from_slice(&d.to_le_bytes());
            }
        }
        let d_tab = gpu.alloc::<u8>(tab.len()).expect("alloc tab");
        d_tab.copy_from_host(&tab).expect("h2d tab");
        let base = d_tab.as_ptr() as u64;
        let gp: Vec<u64> = sel.iter().flat_map(|r| r.iter().map(|&e| base + (2 * e * g_len) as u64)).collect();
        let up: Vec<u64> = gp.iter().map(|&p| p + g_len as u64).collect();
        let (d_gp, d_up) = (gpu.alloc::<u64>(M * K).unwrap(), gpu.alloc::<u64>(M * K).unwrap());
        d_gp.copy_from_host(&gp).unwrap();
        d_up.copy_from_host(&up).unwrap();
        let vch: Vec<i32> = (0..(M * K) as i32).flat_map(|p| [p, p / K as i32, p, 1]).collect();
        d_ch.copy_from_host(&vch).unwrap();
        let run_rows = || -> Vec<f32> {
            d_out.copy_from_host(&vec![sentinel; n_out]).unwrap();
            let rc = unsafe {
                rows(dtype as i32, d_gp.as_ptr() as *const *const u8, d_up.as_ptr() as *const *const u8,
                    d_ch.as_ptr(), M as i32, K as i32, d_x.as_ptr(), d_out.as_mut_ptr(), FF as i32, HID as i32)
            };
            assert_eq!(rc, 0, "{name} rows rc");
            gpu.sync();
            let mut h = vec![0f32; n_out];
            d_out.copy_to_host(&mut h).unwrap();
            h
        };
        let h = run_rows();
        assert!(h[M * K * FF..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{name}: wrote past row m*k");
        // Oracle per output row.
        let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
        let (mut wg, mut wu) = (vec![0f32; HID], vec![0f32; HID]);
        for p in 0..M * K {
            let (r, e) = (p / K, sel[p / K][p % K]);
            let xr = &x[r * HID..(r + 1) * HID];
            let off = 2 * e * g_len;
            let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
            for n in 0..FF {
                dequant_row(dtype, &tab[off + n * rb..off + (n + 1) * rb], &mut wg).expect("dequant gate");
                dequant_row(dtype, &tab[off + g_len + n * rb..off + g_len + (n + 1) * rb], &mut wu).expect("dequant up");
                let g: f64 = wg.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                let u: f64 = wu.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                let rv = g / (1.0 + (-g).exp()) * u;
                let gv = h[p * FF + n] as f64;
                assert!(gv.is_finite(), "{name} slot {p} row {n} non-finite");
                e2 += (gv - rv) * (gv - rv);
                r2 += rv * rv;
                g2 += gv * gv;
                gr += gv * rv;
            }
            let rel = (e2 / r2.max(1e-30)).sqrt();
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            assert!(rel <= 1e-3 && cos >= 0.9999, "{name} slot {p}: rel-L2 {rel:.3e} cosine {cos:.6}");
            worst_rel = worst_rel.max(rel);
            worst_cos = worst_cos.min(cos);
        }
        // Rows entry == decode entry per row (the AR path) bit-exact.
        let dec: Vec<i32> = (0..K as i32).flat_map(|i| [i, 0, i, 1]).collect();
        d_ch.copy_from_host(&dec).unwrap();
        for r in 0..M {
            d_out.copy_from_host(&vec![sentinel; n_out]).unwrap();
            let rc = unsafe {
                grouped(dtype as i32, (d_gp.as_ptr() as *const u64).add(r * K) as *const *const u8,
                    (d_up.as_ptr() as *const u64).add(r * K) as *const *const u8, d_ch.as_ptr(), K as i32,
                    d_x.as_ptr().add(r * HID), d_out.as_mut_ptr(), FF as i32, HID as i32)
            };
            assert_eq!(rc, 0, "{name} decode rc");
            gpu.sync();
            let mut hd = vec![0f32; K * FF];
            d_out.copy_to_host(&mut hd).unwrap();
            let a: Vec<u32> = hd.iter().map(|v| v.to_bits()).collect();
            let b: Vec<u32> = h[r * K * FF..(r + 1) * K * FF].iter().map(|v| v.to_bits()).collect();
            assert_eq!(a, b, "{name} row {r}: rows entry != decode entry");
        }
        d_ch.copy_from_host(&vch).unwrap();
        let h0: Vec<u32> = h.iter().map(|v| v.to_bits()).collect();
        for _ in 0..3 {
            let hr: Vec<u32> = run_rows().iter().map(|v| v.to_bits()).collect();
            assert_eq!(hr, h0, "{name}: rows entry not run-to-run bit-exact");
        }
        println!("  {name}: m={M} rows (4 shared experts/row) worst rel-L2 {worst_rel:.3e} cosine {worst_cos:.8}; == decode entry; R2R 4x");
    }
    println!("*** PASS *** GV2 IQ gate/up rows entry vs CPU reference (dedup, == decode entry, R2R)");
}

// ---------------------------------------------------------------------------
// QD2 + RT2 (task 12-11-qwen38-flash-iq2-mtp perf round). esimd_q2_0.cpp: Q2_0 MoE down
// `laiath_esimd_dequant_matvec_q2_0_scattered_m` (QD2 kernel at ncols 640: cross-slot dedup)
// over m = 3 verify rows x k = 10 with 4 shared experts, and the decode call per row.
// element_wise.cpp: RT2 router `laiath_matvec_f32_batched_rt2` (513 x 2560, M = 3) and the m-row
// top-k `laiath_top_k_softmax_rows` (n = 512, k = 10, stride 513). Oracles: `dequant_row(42)` f32
// weights + f64 dots (per slot rel-L2 <= 1e-4, cosine >= 0.9999); f64 router dots (rel-L2 <= 1e-5);
// host stable descending top-k (ties to the lower index) + f64 softmax (indices equal, weights
// |err| <= 1e-6). Rows == decode call per row bit-exact; 3-run bit-exact. (Bit-equality to the
// KD-12 kernel and the SYCL router: gpu_q38_qd2_down_router_test.rs.) QD2 is default OFF
// (KD-12 serves): the test sets `LAIATH_QD2=1` itself (Linux; BLOCKED on Windows).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_down_q2_0_qd2_rows_and_rt2_router_vs_cpu_ref() {
    use laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_scattered_m as scattered;
    use laiath_kernels::elementwise::{laiath_matvec_f32_batched_rt2, laiath_top_k_softmax_rows};
    use laiath_model::dequant_ref::dequant_row;
    const HID: usize = 2560;
    const FF: usize = 640;
    const ROW_B: usize = FF / 64 * 18;
    const EXP_B: usize = HID * ROW_B;
    const K: usize = 10;
    const M: usize = 3;
    const E_TAB: usize = 14;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // MED-2 (review 67c00b086): QD2 is default OFF, so this test opts it in for its own duration
    // (restored on drop; single-threaded run). Windows: set_var does not reach the kernel DLL getenv.
    struct Qd2On(Option<String>);
    impl Drop for Qd2On {
        #[allow(unused_unsafe)]
        fn drop(&mut self) {
            // SAFETY: --test-threads=1; the kernel entry reads LAIATH_QD2 per call.
            unsafe {
                match &self.0 {
                    Some(v) => std::env::set_var("LAIATH_QD2", v),
                    None => std::env::remove_var("LAIATH_QD2"),
                }
            }
        }
    }
    let _qd2 = Qd2On(std::env::var("LAIATH_QD2").ok());
    #[allow(unused_unsafe)]
    // SAFETY: as above.
    unsafe { std::env::set_var("LAIATH_QD2", "1") };
    if cfg!(windows) {
        println!("QD2 BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv (KD-12 ran)");
    }
    let mut rng = Kd1Rng(0x0D2_5EED);
    let mut tab = vec![0u8; E_TAB * EXP_B];
    for blk in tab.chunks_mut(18) {
        for b in blk.iter_mut() { *b = rng.next() as u8; }
        let e = 8 + (rng.next() % 5) as u16;
        let d = (((rng.next() & 1) as u16) << 15) | (e << 10) | (rng.next() & 0x3FF) as u16;
        blk[..2].copy_from_slice(&d.to_le_bytes());
    }
    let sel: [[usize; K]; M] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [10, 3, 11, 12, 0, 13, 7, 4, 1, 2],
        [9, 8, 13, 12, 11, 10, 5, 6, 3, 2],
    ];
    let x: Vec<f32> = (0..M * K * FF).map(|_| rng.unit()).collect();
    let d_tab = gpu.alloc::<u8>(tab.len()).unwrap();
    d_tab.copy_from_host(&tab).unwrap();
    let base = d_tab.as_ptr() as u64;
    let p: Vec<u64> = sel.iter().flatten().map(|&e| base + (e * EXP_B) as u64).collect();
    let d_p = gpu.alloc::<u64>(M * K).unwrap();
    d_p.copy_from_host(&p).unwrap();
    let d_x = gpu.alloc::<f32>(M * K * FF).unwrap();
    d_x.copy_from_host(&x).unwrap();
    let d_out = gpu.alloc::<f32>(M * K * HID).unwrap();
    let run_rows = || -> Vec<u32> {
        let rc = unsafe { scattered(d_p.as_ptr() as *const *const u8, d_x.as_ptr(), d_out.as_mut_ptr(), HID as i32, FF as i32, 1, (M * K) as i32) };
        assert_eq!(rc, 0, "down rows rc");
        gpu.sync();
        let mut h = vec![0f32; M * K * HID];
        d_out.copy_to_host(&mut h).unwrap();
        h.iter().map(|v| v.to_bits()).collect()
    };
    let h0 = run_rows();
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    let mut wrow = vec![0f32; FF];
    for slot in 0..M * K {
        let e = sel[slot / K][slot % K];
        let xs = &x[slot * FF..(slot + 1) * FF];
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for n in 0..HID {
            let o = e * EXP_B + n * ROW_B;
            dequant_row(42, &tab[o..o + ROW_B], &mut wrow).expect("dequant q2_0");
            let rv: f64 = wrow.iter().zip(xs).map(|(&a, &b)| a as f64 * b as f64).sum();
            let gv = f32::from_bits(h0[slot * HID + n]) as f64;
            assert!(gv.is_finite(), "slot {slot} row {n} non-finite");
            e2 += (gv - rv) * (gv - rv);
            r2 += rv * rv;
            g2 += gv * gv;
            gr += gv * rv;
        }
        let rel = (e2 / r2.max(1e-30)).sqrt();
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        assert!(rel <= 1e-4 && cos >= 0.9999, "down slot {slot}: rel-L2 {rel:.3e} cosine {cos:.6}");
        worst_rel = worst_rel.max(rel);
        worst_cos = worst_cos.min(cos);
    }
    let d_ref = gpu.alloc::<f32>(K * HID).unwrap();
    for r in 0..M {
        let rc = unsafe {
            scattered((d_p.as_ptr() as *const u64).add(r * K) as *const *const u8, d_x.as_ptr().add(r * K * FF), d_ref.as_mut_ptr(),
                HID as i32, FF as i32, K as i32, 1)
        };
        assert_eq!(rc, 0, "down decode rc");
        gpu.sync();
        let mut hd = vec![0f32; K * HID];
        d_ref.copy_to_host(&mut hd).unwrap();
        let a: Vec<u32> = hd.iter().map(|v| v.to_bits()).collect();
        assert_eq!(a[..], h0[r * K * HID..(r + 1) * K * HID], "down row {r}: rows call != decode call");
    }
    for _ in 0..3 { assert_eq!(run_rows(), h0, "down rows not run-to-run bit-exact"); }
    println!("  QD2 down m={M} rows (dedup): worst rel-L2 {worst_rel:.3e} cosine {worst_cos:.8}; == decode; R2R 3x");

    // RT2 router + top-k rows.
    const NR: usize = 513;
    const NE: usize = 512;
    let w: Vec<f32> = (0..NR * HID).map(|_| rng.unit() * 0.05).collect();
    let xr: Vec<f32> = (0..M * HID).map(|_| rng.unit()).collect();
    let (d_w, d_xr, d_lg) = (gpu.alloc::<f32>(NR * HID).unwrap(), gpu.alloc::<f32>(M * HID).unwrap(), gpu.alloc::<f32>(M * NR).unwrap());
    d_w.copy_from_host(&w).unwrap();
    d_xr.copy_from_host(&xr).unwrap();
    assert_eq!(unsafe { laiath_matvec_f32_batched_rt2(d_w.as_ptr(), d_xr.as_ptr(), d_lg.as_mut_ptr(), M as i32, NR as i32, HID as i32) }, 0);
    gpu.sync();
    let mut lg = vec![0f32; M * NR];
    d_lg.copy_to_host(&mut lg).unwrap();
    let mut worst_r = 0f64;
    for t in 0..M {
        let (mut e2, mut r2) = (0f64, 0f64);
        for r in 0..NR {
            let rv: f64 = (0..HID).map(|j| w[r * HID + j] as f64 * xr[t * HID + j] as f64).sum();
            let gv = lg[t * NR + r] as f64;
            e2 += (gv - rv) * (gv - rv);
            r2 += rv * rv;
        }
        worst_r = worst_r.max((e2 / r2.max(1e-30)).sqrt());
    }
    assert!(worst_r <= 1e-5, "router rel-L2 {worst_r:.3e}");
    let (d_i, d_wt) = (gpu.alloc::<i32>(M * K).unwrap(), gpu.alloc::<f32>(M * K).unwrap());
    assert_eq!(unsafe { laiath_top_k_softmax_rows(d_lg.as_ptr(), NR as i32, d_i.as_mut_ptr(), d_wt.as_mut_ptr(), NE as i32, K as i32, M as i32) }, 0);
    gpu.sync();
    let (mut gi, mut gw) = (vec![0i32; M * K], vec![0f32; M * K]);
    d_i.copy_to_host(&mut gi).unwrap();
    d_wt.copy_to_host(&mut gw).unwrap();
    let mut worst_w = 0f64;
    for t in 0..M {
        let row = &lg[t * NR..t * NR + NE];
        let mut idx: Vec<usize> = (0..NE).collect();
        idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
        let top = &idx[..K];
        let mx = row[top[0]] as f64;
        let den: f64 = top.iter().map(|&i| (row[i] as f64 - mx).exp()).sum();
        for (j, &i) in top.iter().enumerate() {
            assert_eq!(gi[t * K + j], i as i32, "top-k row {t} slot {j}: index");
            let wv = (row[i] as f64 - mx).exp() / den;
            worst_w = worst_w.max((gw[t * K + j] as f64 - wv).abs());
        }
    }
    assert!(worst_w <= 1e-6, "top-k weight error {worst_w:.3e}");
    println!("  RT2 router M={M} rel-L2 {worst_r:.3e}; top-k rows indices == host oracle, weight |err| {worst_w:.3e}");
    println!("*** PASS *** QD2 down rows + RT2 router / top-k rows vs CPU reference");
}

#[cfg(test)]
/// KD2 (task 12-11-qwen38-flash-iq2-mtp): `laiath_dequant_matvec_iq_m` (IQ4_XS / IQ3_S / IQ4_NL m-row decode
/// GEMV, sycl/dequant_matvec_iq.cpp) vs a host f64 reference built from the C-DEQ oracle
/// (`laiath_model::dequant_ref::dequant_row`, transcribed from ggml) for m = 1..5: cosine >= 0.9999 and
/// rel-max <= 1e-4 per row; row t must also be bit-identical to the dtype's decode entry on input row t.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dequant_matvec_iq_m_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    // (23, 100, 768): IQ4_XS m-row KD-5d kernel (`IqXsGemvMKernel`) with a row tail (100 % 8 != 0), m up to 8.
    // (23, 4100, 512): t207 IQ4_XS m-row R = 4 (auto rule nrows in [4096, 8192], ncols <= 2560) with a row tail (4100 % 32 != 0).
    for &(dtype, nrows, ncols) in &[(23u32, 96usize, 512usize), (21, 64, 768), (20, 80, 640), (23, 100, 768), (23, 4100, 512)] {
        let (be, bb) = laiath_model::dequant_ref::block_shape(dtype).expect("block shape");
        let nblk = nrows * ncols / be;
        let mut w: Vec<u8> = (0..nblk * bb).map(|_| (next() >> 33) as u8).collect();
        for b in 0..nblk {
            let d = half::f16::from_f32(1e-3 + ((next() >> 40) as f32 / (1u64 << 24) as f32) * 9e-3).to_bits().to_le_bytes();
            w[b * bb] = d[0];
            w[b * bb + 1] = d[1];
        }
        let m_max = if nrows == 100 { 8usize } else { 5 };
        let x: Vec<f32> = (0..m_max * ncols + 4).map(|_| ((next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32).collect();
        // Host reference rows.
        let rb = ncols / be * bb;
        let mut wf = vec![0f32; nrows * ncols];
        for r in 0..nrows {
            laiath_model::dequant_ref::dequant_row(dtype, &w[r * rb..(r + 1) * rb], &mut wf[r * ncols..(r + 1) * ncols]).expect("dequant_row");
        }
        let d_w = gpu.alloc::<u8>(w.len()).expect("alloc");
        let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
        let d_y = gpu.alloc::<f32>(m_max * nrows).expect("alloc");
        let d_y1 = gpu.alloc::<f32>(nrows).expect("alloc");
        d_w.copy_from_host(&w).expect("h2d");
        d_x.copy_from_host(&x).expect("h2d");
        if dtype == 23 {
            // x 4 bytes off 16-byte alignment: the m-row launcher keeps the base m-row body; rows still equal the
            // decode entry on the same (unaligned) rows, which itself takes its base tier.
            let m = 3usize;
            let xo = unsafe { d_x.as_ptr().add(1) };
            assert_eq!(unsafe {
                laiath_kernels::dequant_iq::laiath_dequant_matvec_iq_m(23, d_w.as_ptr(), xo, d_y.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
            }, 0);
            gpu.sync();
            let mut got = vec![0f32; m_max * nrows];
            d_y.copy_to_host(&mut got).expect("d2h");
            for t in 0..m {
                assert_eq!(unsafe {
                    laiath_kernels::dequant_iq::laiath_dequant_matvec_iq4_xs(d_w.as_ptr(), xo.add(t * ncols), d_y1.as_mut_ptr(), nrows as i32, ncols as i32)
                }, 0);
                gpu.sync();
                let mut one = vec![0f32; nrows];
                d_y1.copy_to_host(&mut one).expect("d2h");
                assert!(one.iter().zip(&got[t * nrows..(t + 1) * nrows]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "IQ4_XS unaligned x m={m} t={t}: not bit-identical to decode");
            }
            println!("IQ_M dtype=23 {nrows}x{ncols} unaligned-x m={m}: rows bit-identical to decode");
        }
        for m in 1..=m_max {
            let rc = unsafe {
                laiath_kernels::dequant_iq::laiath_dequant_matvec_iq_m(dtype as i32, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "dtype {dtype} m={m} rc");
            gpu.sync();
            let mut got = vec![0f32; m_max * nrows];
            d_y.copy_to_host(&mut got).expect("d2h");
            for t in 0..m {
                let xr = &x[t * ncols..(t + 1) * ncols];
                let refv: Vec<f64> = (0..nrows).map(|r| (0..ncols).map(|c| wf[r * ncols + c] as f64 * xr[c] as f64).sum()).collect();
                let g = &got[t * nrows..(t + 1) * nrows];
                let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for (a, b) in g.iter().zip(&refv) {
                    gr += *a as f64 * b; g2 += (*a as f64).powi(2); r2 += b * b;
                    mx = mx.max((*a as f64 - b).abs()); rmax = rmax.max(b.abs());
                }
                let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
                println!("IQ_M dtype={dtype} {nrows}x{ncols} m={m} t={t} cos={cos:.7} relmax={:.3e}", mx / rmax.max(1e-30));
                assert!(cos >= 0.9999 && mx / rmax.max(1e-30) <= 1e-4, "dtype {dtype} m={m} t={t}: cos {cos} relmax {}", mx / rmax);
                // Bit identity with the decode entry on row t.
                let rc = unsafe {
                    let xp = d_x.as_ptr().add(t * ncols);
                    match dtype {
                        23 => laiath_kernels::dequant_iq::laiath_dequant_matvec_iq4_xs(d_w.as_ptr(), xp, d_y1.as_mut_ptr(), nrows as i32, ncols as i32),
                        21 => laiath_kernels::dequant_iq::laiath_dequant_matvec_iq3_s(d_w.as_ptr(), xp, d_y1.as_mut_ptr(), nrows as i32, ncols as i32),
                        _ => laiath_kernels::dequant_iq::laiath_dequant_matvec_iq4_nl(d_w.as_ptr(), xp, d_y1.as_mut_ptr(), nrows as i32, ncols as i32),
                    }
                };
                assert_eq!(rc, 0);
                gpu.sync();
                let mut one = vec![0f32; nrows];
                d_y1.copy_to_host(&mut one).expect("d2h");
                assert!(one.iter().zip(g).all(|(a, b)| a.to_bits() == b.to_bits()), "dtype {dtype} m={m} t={t}: not bit-identical to decode");
            }
        }
    }
    println!("*** PASS ***");
}

/// t207: BF16-weight GEMV (`laiath_bf16w_matvec_f32io_m`, and `laiath_bf16w_gemm_f32io` grain 0 which routes m <= 8
/// to the same body) vs an f64 CPU reference over bf16(w) x rne_bf16(x), m = 1..5: cosine >= 0.9999 and rel-max <=
/// 1e-4 per row. Row t of the m-row output must be bit-identical to the m = 1 call on row t (the AR decode body), and
/// the default body (`bf16w_mvr` rr2) must be bit-identical to the pre-t207 body (`LAIATH_BF16W_MV=old`).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_bf16w_matvec_m_vs_cpu_ref() {
    use laiath_kernels::bf16w::{laiath_bf16w_gemm_f32io, laiath_bf16w_matvec_f32io_m};
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x0bf1_6bf1_6bf1_6bf1u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let rne = |v: f32| -> f32 { let u = v.to_bits(); f32::from_bits((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) & 0xFFFF_0000) };
    // hc down (G = 16), hc up (G = 1), ssm_alpha (G = 8), odd rows with G = 2 and a row-pair tail.
    for &(nrows, ncols) in &[(320usize, 10240usize), (10240, 320), (48, 2560), (333, 640)] {
        let w: Vec<u16> = (0..nrows * ncols).map(|_| {
            let v = ((next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 0.05;
            (v.to_bits() >> 16) as u16
        }).collect();
        let x: Vec<f32> = (0..5 * ncols).map(|_| ((next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32).collect();
        let d_w = gpu.alloc::<u16>(w.len()).expect("alloc");
        let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
        d_w.copy_from_host(&w).expect("h2d");
        d_x.copy_from_host(&x).expect("h2d");
        let run = |m: usize, xoff: usize, gemm: bool| -> Vec<f32> {
            let d_y = gpu.alloc::<f32>(m * nrows).expect("alloc");
            let rc = unsafe {
                let xp = d_x.as_ptr().add(xoff * ncols);
                if gemm { laiath_bf16w_gemm_f32io(d_w.as_ptr(), xp, d_y.as_mut_ptr(), m as i32, nrows as i32, ncols as i32, 0) }
                else { laiath_bf16w_matvec_f32io_m(d_w.as_ptr(), xp, d_y.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) }
            };
            assert_eq!(rc, 0, "bf16w {nrows}x{ncols} m={m} rc");
            gpu.sync();
            let mut h = vec![0f32; m * nrows];
            d_y.copy_to_host(&mut h).expect("d2h");
            h
        };
        // AR decode rows under the default body and the pre-t207 body.
        let mut dec = Vec::new();
        for t in 0..5 { dec.extend(run(1, t, false)); }
        if cfg!(windows) {
            // In-process set_var does not reach the kernel DLL getenv on Windows: the old-body A/B
            // would compare the default with itself, so it is skipped (proven on Linux only).
            println!("BF16W-MV-AB BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv");
        } else {
            // SAFETY: the env var only selects between two bit-identical bodies; read per call by the native launcher.
            unsafe { std::env::set_var("LAIATH_BF16W_MV", "old") };
            let mut dec_old = Vec::new();
            for t in 0..5 { dec_old.extend(run(1, t, false)); }
            let m3_old = run(3, 0, false);
            unsafe { std::env::remove_var("LAIATH_BF16W_MV") };
            assert!(dec.iter().zip(&dec_old).all(|(a, b)| a.to_bits() == b.to_bits()), "{nrows}x{ncols}: m=1 default body differs from LAIATH_BF16W_MV=old");
            assert!(m3_old.iter().zip(&dec).all(|(a, b)| a.to_bits() == b.to_bits()), "{nrows}x{ncols}: old m=3 rows differ from decode");
        }
        for m in 1..=5usize {
            let got = run(m, 0, false);
            let got_g = run(m, 0, true);
            assert!(got.iter().zip(&got_g).all(|(a, b)| a.to_bits() == b.to_bits()), "{nrows}x{ncols} m={m}: gemm grain 0 differs from matvec");
            assert!(got.iter().zip(&dec[..m * nrows]).all(|(a, b)| a.to_bits() == b.to_bits()), "{nrows}x{ncols} m={m}: rows not bit-identical to decode");
            for t in 0..m {
                let xr: Vec<f64> = x[t * ncols..(t + 1) * ncols].iter().map(|&v| rne(v) as f64).collect();
                let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for r in 0..nrows {
                    let refv: f64 = (0..ncols).map(|c| f32::from_bits((w[r * ncols + c] as u32) << 16) as f64 * xr[c]).sum();
                    let a = got[t * nrows + r] as f64;
                    gr += a * refv; g2 += a * a; r2 += refv * refv;
                    mx = mx.max((a - refv).abs()); rmax = rmax.max(refv.abs());
                }
                let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
                assert!(cos >= 0.9999 && mx / rmax.max(1e-30) <= 1e-4, "bf16w {nrows}x{ncols} m={m} t={t}: cos {cos} relmax {}", mx / rmax);
                if t == 0 { println!("BF16W_M {nrows}x{ncols} m={m} t=0 cos={cos:.7} relmax={:.3e} rows==decode==old", mx / rmax.max(1e-30)); }
            }
        }
    }
    println!("*** PASS ***");
}

/// t207 (RC28 coverage of dequant_matvec_iq.cpp): `laiath_dequant_iq_to_bf16` and `laiath_dequant_iq_rows_f32` vs the
/// ggml-transcribed CPU dequant (`dequant_ref::dequant_row`) for IQ4_XS / IQ3_S / IQ4_NL: f32 rows within 1e-6 relative,
/// bf16 rows within 1 bf16 ulp, an out-of-range id gives a zero row.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dequant_iq_to_bf16_rows_f32_vs_cpu_ref() {
    use laiath_kernels::dequant_iq::{laiath_dequant_iq_rows_f32, laiath_dequant_iq_to_bf16};
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x7207_7207_7207_7207u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    for &(dtype, nrows, ncols) in &[(23u32, 24usize, 512usize), (21, 16, 768), (20, 20, 640)] {
        let (be, bb) = laiath_model::dequant_ref::block_shape(dtype).expect("block shape");
        let nblk = nrows * ncols / be;
        let mut w: Vec<u8> = (0..nblk * bb).map(|_| (next() >> 33) as u8).collect();
        for b in 0..nblk {
            let d = half::f16::from_f32(1e-3 + ((next() >> 40) as f32 / (1u64 << 24) as f32) * 9e-3).to_bits().to_le_bytes();
            w[b * bb] = d[0];
            w[b * bb + 1] = d[1];
        }
        let rb = ncols / be * bb;
        let mut wf = vec![0f32; nrows * ncols];
        for r in 0..nrows {
            laiath_model::dequant_ref::dequant_row(dtype, &w[r * rb..(r + 1) * rb], &mut wf[r * ncols..(r + 1) * ncols]).expect("dequant_row");
        }
        let d_w = gpu.alloc::<u8>(w.len()).expect("alloc");
        d_w.copy_from_host(&w).expect("h2d");
        let d_b = gpu.alloc::<u16>(nrows * ncols).expect("alloc");
        assert_eq!(unsafe { laiath_dequant_iq_to_bf16(dtype as i32, d_w.as_ptr(), d_b.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
        gpu.sync();
        let mut hb = vec![0u16; nrows * ncols];
        d_b.copy_to_host(&mut hb).expect("d2h");
        for (i, &b) in hb.iter().enumerate() {
            let want = (wf[i].to_bits() >> 16) as i64;
            assert!(((b as i64) - want).abs() <= 1, "dtype {dtype} to_bf16 elem {i}: {b:#06x} vs {:#06x}", want);
        }
        let ids: Vec<i32> = vec![3, 0, nrows as i32 - 1, nrows as i32 + 7, 1];
        let d_ids = gpu.alloc::<i32>(ids.len()).expect("alloc");
        d_ids.copy_from_host(&ids).expect("h2d");
        let d_f = gpu.alloc::<f32>(ids.len() * ncols).expect("alloc");
        assert_eq!(unsafe {
            laiath_dequant_iq_rows_f32(dtype as i32, d_w.as_ptr(), d_ids.as_ptr(), d_f.as_mut_ptr(), ids.len() as i32, nrows as i32, ncols as i32)
        }, 0);
        gpu.sync();
        let mut hf = vec![0f32; ids.len() * ncols];
        d_f.copy_to_host(&mut hf).expect("d2h");
        for (k, &id) in ids.iter().enumerate() {
            for c in 0..ncols {
                let got = hf[k * ncols + c];
                let want = if id >= 0 && (id as usize) < nrows { wf[id as usize * ncols + c] } else { 0.0 };
                assert!((got - want).abs() <= 1e-6 * want.abs().max(1e-6), "dtype {dtype} rows_f32 id={id} col {c}: {got} vs {want}");
            }
        }
        println!("IQ_DEQ dtype={dtype} {nrows}x{ncols}: to_bf16 within 1 ulp, rows_f32 match (oob id -> zero row)");
    }
    println!("*** PASS ***");
}

// ---------------------------------------------------------------------------
// IQ3_XXS (ggml 18, 98 bytes per 256 weights) in sycl/dequant_matvec_iq.cpp vs the CPU type-18 reference
// `laiath_model::dequant_ref::dequant_row(18, ..)` (ggml `dequantize_row_iq3_xxs`).
// ---------------------------------------------------------------------------

const IQ3XXS_BB: usize = 98;

/// One row of `out.len() / 256` IQ3_XXS blocks via the shared CPU oracle.
fn iq3_xxs_dequant_row_ref(row: &[u8], out: &mut [f32]) {
    laiath_model::dequant_ref::dequant_row(18, row, out).expect("dequant_row(18)");
}

/// IQ3_XXS (ggml 18) at the muse-glimmer shapes (N x K = 4096 x 6656 q/gate, 6656 x 4096 o, 19968 x 6656 gate/up,
/// 6656 x 19968 down, plus the decode-body boundary shapes 1003 x 2048, 37 x 512, 21 x 256, 40 x 768):
/// `laiath_dequant_matvec_iq3_xxs` cos >= 0.9999 / rel-max <= 1e-4 vs the f64 CPU reference and
/// bit-identical over 3 repeated launches (R2R); `laiath_dequant_iq_to_bf16` within 1 bf16 ulp of every weight;
/// `laiath_dequant_iq_rows_f32` within 1e-6 relative (an out-of-range id gives a zero row). At 4096 x 6656 also
/// `laiath_dequant_matvec_iq_m(18)` m = 1..5 (rows bit-identical to the decode entry); at every shape the IQ prefill
/// GEMM (`laiath_onednn_prefill_dense_iq_f32in(18)`, grain 0, 16 and 256) vs bf16(w) x bf16(x).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dequant_iq3_xxs_vs_cpu_ref() {
    use laiath_kernels::dequant_iq::{
        laiath_dequant_iq_rows_f32, laiath_dequant_iq_to_bf16, laiath_dequant_matvec_iq3_xxs, laiath_dequant_matvec_iq_m,
        laiath_onednn_prefill_dense_iq_f32in,
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x1803_1803_1803_1803u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let stats = |g: &[f32], r: &[f64]| -> (f64, f64) {
        let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (a, b) in g.iter().zip(r) {
            let a = *a as f64;
            gr += a * b; g2 += a * a; r2 += b * b;
            mx = mx.max((a - b).abs()); rmax = rmax.max(b.abs());
        }
        (gr / (g2.sqrt() * r2.sqrt()).max(1e-30), mx / rmax.max(1e-30))
    };
    let bf = |v: f32| -> f32 { let u = v.to_bits(); f32::from_bits((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) & 0xFFFF_0000) };
    // Shape guard: ncols % 256 != 0 is -4 (checked before any device access).
    assert_eq!(unsafe { laiath_dequant_matvec_iq3_xxs(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 8, 300) }, -4);
    // Boundary shapes of the ESIMD row-range decode body (`iq3xxs_rr_esimd`): nrows not a multiple of its 16-row
    // chunk (1003, 37), one thread per row (ncols 512), and the shapes that keep IqGemvKernel (ncols 256, the
    // shortest, and 768: an odd block count).
    for &(nrows, ncols) in &[(4096usize, 6656usize), (6656, 4096), (19968, 6656), (6656, 19968),
                             (1003, 2048), (37, 512), (21, 256), (40, 768)] {
        let rb = ncols / 256 * IQ3XXS_BB;
        let nblk = nrows * ncols / 256;
        let mut w: Vec<u8> = (0..nblk * IQ3XXS_BB).map(|_| (next() >> 33) as u8).collect();
        for b in 0..nblk {
            let d = half::f16::from_f32(1e-3 + ((next() >> 40) as f32 / (1u64 << 24) as f32) * 9e-3).to_bits().to_le_bytes();
            w[b * IQ3XXS_BB] = d[0];
            w[b * IQ3XXS_BB + 1] = d[1];
        }
        let mut wf = vec![0f32; nrows * ncols];
        for r in 0..nrows {
            iq3_xxs_dequant_row_ref(&w[r * rb..(r + 1) * rb], &mut wf[r * ncols..(r + 1) * ncols]);
        }
        let m_max = if nrows == 4096 { 5usize } else { 1 };
        let x: Vec<f32> = (0..m_max * ncols).map(|_| ((next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32).collect();
        let refv = |t: usize| -> Vec<f64> {
            let xr = &x[t * ncols..(t + 1) * ncols];
            (0..nrows).map(|r| wf[r * ncols..(r + 1) * ncols].iter().zip(xr).map(|(a, b)| *a as f64 * *b as f64).sum()).collect()
        };
        let d_w = gpu.alloc::<u8>(w.len()).expect("alloc");
        let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
        let d_y = gpu.alloc::<f32>(m_max * nrows).expect("alloc");
        d_w.copy_from_host(&w).expect("h2d");
        d_x.copy_from_host(&x).expect("h2d");

        // Decode matvec: parity + R2R (3 launches bit-identical).
        let ref0 = refv(0);
        let mut first: Option<Vec<f32>> = None;
        for run in 0..3 {
            assert_eq!(unsafe { laiath_dequant_matvec_iq3_xxs(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
            gpu.sync();
            let mut got = vec![0f32; nrows];
            d_y.copy_to_host(&mut got).expect("d2h");
            match &first {
                None => {
                    let (cos, rel) = stats(&got, &ref0);
                    println!("IQ3_XXS matvec {nrows}x{ncols} cos={cos:.7} relmax={rel:.3e}");
                    assert!(cos >= 0.9999 && rel <= 1e-4, "IQ3_XXS matvec {nrows}x{ncols}: cos {cos} relmax {rel}");
                    first = Some(got);
                }
                Some(f) => assert!(f.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "IQ3_XXS matvec {nrows}x{ncols}: run {run} not bit-identical to run 0 (R2R)"),
            }
        }
        println!("IQ3_XXS matvec {nrows}x{ncols}: 3 runs bit-identical");

        // m-row decode (small-m prefill chunks / verify): rows vs reference and bit-identical to the decode entry.
        if m_max > 1 {
            let d_y1 = gpu.alloc::<f32>(nrows).expect("alloc");
            let mut dec_rows = vec![first.clone().unwrap()];
            for t in 1..m_max {
                assert_eq!(unsafe {
                    laiath_dequant_matvec_iq3_xxs(d_w.as_ptr(), d_x.as_ptr().add(t * ncols), d_y1.as_mut_ptr(), nrows as i32, ncols as i32)
                }, 0);
                gpu.sync();
                let mut one = vec![0f32; nrows];
                d_y1.copy_to_host(&mut one).expect("d2h");
                let (cos, rel) = stats(&one, &refv(t));
                assert!(cos >= 0.9999 && rel <= 1e-4, "IQ3_XXS decode row {t}: cos {cos} relmax {rel}");
                dec_rows.push(one);
            }
            for m in 1..=m_max {
                assert_eq!(unsafe {
                    laiath_dequant_matvec_iq_m(18, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
                }, 0, "iq_m(18) m={m}");
                gpu.sync();
                let mut got = vec![0f32; m * nrows];
                d_y.copy_to_host(&mut got).expect("d2h");
                for t in 0..m {
                    assert!(got[t * nrows..(t + 1) * nrows].iter().zip(&dec_rows[t]).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "IQ3_XXS iq_m m={m} t={t}: not bit-identical to the decode entry");
                }
            }
            println!("IQ3_XXS iq_m(18) {nrows}x{ncols} m=1..{m_max}: rows bit-identical to decode");
        }
        {
            // IQ prefill GEMM (bf16 staging through laiath_iq_dequant_launch + oneDNN) at every muse-glimmer shape,
            // grain 0, 16 and 256 (256 = IQ_GEMM_GRAIN, the grain the muse-glimmer prefill projections pass).
            let mg = 16usize;
            let xg: Vec<f32> = (0..mg * ncols).map(|_| ((next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32).collect();
            let d_xg = gpu.alloc::<f32>(xg.len()).expect("alloc");
            d_xg.copy_from_host(&xg).expect("h2d");
            let d_yg = gpu.alloc::<f32>(mg * nrows).expect("alloc");
            let wb: Vec<f32> = wf.iter().map(|&v| bf(v)).collect();
            let mut refg = Vec::with_capacity(mg * nrows);
            for t in 0..mg {
                let xr: Vec<f64> = xg[t * ncols..(t + 1) * ncols].iter().map(|&v| bf(v) as f64).collect();
                for r in 0..nrows {
                    refg.push(wb[r * ncols..(r + 1) * ncols].iter().zip(&xr).map(|(a, b)| *a as f64 * b).sum::<f64>());
                }
            }
            for &grain in &[0i32, 16, 256] {
                assert_eq!(unsafe {
                    laiath_onednn_prefill_dense_iq_f32in(18, d_w.as_ptr(), d_xg.as_ptr(), d_yg.as_mut_ptr(), mg as i32, nrows as i32, ncols as i32, grain)
                }, 0, "prefill gemm(18) grain {grain}");
                gpu.sync();
                let mut got = vec![0f32; mg * nrows];
                d_yg.copy_to_host(&mut got).expect("d2h");
                let (cos, rel) = stats(&got, &refg);
                println!("IQ3_XXS prefill gemm {nrows}x{ncols} m={mg} grain={grain} cos={cos:.7} relmax={rel:.3e}");
                assert!(cos >= 0.9999 && rel <= 1e-2, "IQ3_XXS prefill gemm grain {grain}: cos {cos} relmax {rel}");
            }
        }

        // Whole-tensor bf16 staging: every weight within 1 bf16 ulp of the f32 reference (truncated bits).
        let d_b = gpu.alloc::<u16>(nrows * ncols).expect("alloc");
        assert_eq!(unsafe { laiath_dequant_iq_to_bf16(18, d_w.as_ptr(), d_b.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
        gpu.sync();
        let mut hb = vec![0u16; nrows * ncols];
        d_b.copy_to_host(&mut hb).expect("d2h");
        for (i, &b) in hb.iter().enumerate() {
            let want = (wf[i].to_bits() >> 16) as i64;
            assert!(((b as i64) - want).abs() <= 1, "IQ3_XXS to_bf16 {nrows}x{ncols} elem {i}: {b:#06x} vs {want:#06x}");
        }
        drop(d_b);

        // Row gather to f32 with out-of-range ids (past the end and negative).
        let ids: Vec<i32> = vec![3, 0, nrows as i32 - 1, nrows as i32 + 7, 1, -1];
        let d_ids = gpu.alloc::<i32>(ids.len()).expect("alloc");
        d_ids.copy_from_host(&ids).expect("h2d");
        let d_f = gpu.alloc::<f32>(ids.len() * ncols).expect("alloc");
        assert_eq!(unsafe {
            laiath_dequant_iq_rows_f32(18, d_w.as_ptr(), d_ids.as_ptr(), d_f.as_mut_ptr(), ids.len() as i32, nrows as i32, ncols as i32)
        }, 0);
        gpu.sync();
        let mut hf = vec![0f32; ids.len() * ncols];
        d_f.copy_to_host(&mut hf).expect("d2h");
        for (k, &id) in ids.iter().enumerate() {
            for c in 0..ncols {
                let got = hf[k * ncols + c];
                let want = if id >= 0 && (id as usize) < nrows { wf[id as usize * ncols + c] } else { 0.0 };
                assert!((got - want).abs() <= 1e-6 * want.abs().max(1e-6), "IQ3_XXS rows_f32 {nrows}x{ncols} id={id} col {c}: {got} vs {want}");
            }
        }
        println!("IQ3_XXS {nrows}x{ncols}: to_bf16 within 1 ulp, rows_f32 match (oob id -> zero row)");
    }
    println!("*** PASS ***");
}

// ---------------------------------------------------------------------------
// qwen4exp hyper-connection mix (sycl/esimd_hc_mix.cpp, task 12-11 F4): every entry of the TU vs an f64 CPU
// oracle, and the fused steps B-E (`laiath_esimd_hc_bcde_fused`) bit-identical to the four-launch chain
// (`laiath_bf16w_matvec_f32io_m` down, `laiath_esimd_hc_lowrank_act`, `laiath_bf16w_matvec_f32io_m` up,
// `laiath_esimd_hc_pre`) for m = 1..8 at the qwen4exp shape (hc 4 x 2560, low rank 320).
// ---------------------------------------------------------------------------

fn hc_lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
}
fn hc_f32s(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n).map(|_| hc_lcg(&mut s) * scale).collect()
}
fn hc_bf16_rne(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn hc_bf16_f(b: u16) -> f64 {
    f32::from_bits((b as u32) << 16) as f64
}
fn hc_cos(a: &[f32], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let x = *x as f64;
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-300)
}
fn hc_d2h(gpu: &GpuDevice, b: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    gpu.sync();
    let mut v = vec![0f32; b.len()];
    b.copy_to_host(&mut v).expect("d2h");
    v.truncate(n);
    v
}
fn hc_up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_hc_mix_qwen4exp_vs_cpu_ref() {
    use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
    use laiath_kernels::hc_mix as k5;
    let Ok(gpu) = GpuDevice::init() else {
        eprintln!("SKIP: no GPU");
        return;
    };
    const HC: usize = 4;
    const H: usize = 2560;
    const W: usize = HC * H;
    const LR: usize = 320;
    const MM: usize = 8;
    let eps = 1e-6f32;

    // --- step A: combine (+ rms out) vs f64 oracle ---
    let m = 3usize;
    let res0 = hc_f32s(m * W, 1.0, 0xA1);
    let bo = hc_f32s(m * H, 0.5, 0xA2);
    let inj_prev = hc_f32s(m * HC, 2.0, 0xA3);
    let gamma: Vec<f32> = hc_f32s(W, 0.3, 0xA4).iter().map(|g| 1.0 + g).collect();
    let winj: Vec<u16> = hc_f32s(HC * W, 0.02, 0xA5).iter().map(|&v| hc_bf16_rne(v)).collect();
    let (d_res, d_bo, d_ip, d_g, d_wi) = (hc_up(&gpu, &res0), hc_up(&gpu, &bo), hc_up(&gpu, &inj_prev), hc_up(&gpu, &gamma), hc_up(&gpu, &winj));
    let (d_xn, d_inj, d_rms) = (hc_up(&gpu, &vec![0f32; m * W]), hc_up(&gpu, &vec![0f32; m * HC]), hc_up(&gpu, &vec![0f32; m * HC]));
    let rc = unsafe {
        k5::laiath_esimd_hc_combine_norm_rms(k5::HC_MODE_COMBINE, d_res.as_mut_ptr(), d_bo.as_ptr(), d_ip.as_ptr(), d_g.as_ptr(),
            d_wi.as_ptr(), d_xn.as_mut_ptr(), std::ptr::null_mut(), d_inj.as_mut_ptr(), d_rms.as_mut_ptr(), m as i32, HC as i32, H as i32, eps)
    };
    assert_eq!(rc, 0, "laiath_esimd_hc_combine_norm_rms");
    let (g_res, g_xn, g_inj, g_rms) = (hc_d2h(&gpu, &d_res, m * W), hc_d2h(&gpu, &d_xn, m * W), hc_d2h(&gpu, &d_inj, m * HC), hc_d2h(&gpu, &d_rms, m * HC));
    let (mut o_res, mut o_xn, mut o_inj) = (vec![0f64; m * W], vec![0f64; m * W], vec![0f64; m * HC]);
    for t in 0..m {
        for s in 0..HC {
            let wgt = 2.0 / (1.0 + (-(inj_prev[t * HC + s] as f64) / 4.0).exp());
            let mut ss = 0f64;
            for j in 0..H {
                let r = res0[t * W + s * H + j] as f64 + bo[t * H + j] as f64 * wgt;
                o_res[t * W + s * H + j] = r;
                ss += r * r;
            }
            let inv = 1.0 / (ss / H as f64 + eps as f64).sqrt();
            for j in 0..H {
                o_xn[t * W + s * H + j] = o_res[t * W + s * H + j] * inv * gamma[s * H + j] as f64;
                // rms_out contract: xn == (res * rms) * gamma, bit for bit, in f32.
                let want = (g_res[t * W + s * H + j] * g_rms[t * HC + s]) * gamma[s * H + j];
                assert_eq!(want.to_bits(), g_xn[t * W + s * H + j].to_bits(), "rms_out contract t={t} s={s} j={j}");
            }
        }
        for k in 0..HC {
            o_inj[t * HC + k] = (0..W).map(|i| hc_bf16_f(winj[k * W + i]) * o_xn[t * W + i]).sum();
        }
    }
    let (c_res, c_xn, c_inj) = (hc_cos(&g_res, &o_res), hc_cos(&g_xn, &o_xn), hc_cos(&g_inj, &o_inj));
    println!("HC-REF combine_norm_rms cos res={c_res:.7} xn={c_xn:.7} inj={c_inj:.7}");
    assert!(c_res >= 0.9999 && c_xn >= 0.9999 && c_inj >= 0.9999, "laiath_esimd_hc_combine_norm vs oracle");
    // Plain laiath_esimd_hc_combine_norm (NORM_ONLY on the combined residual): same xn bits.
    let d_xn2 = hc_up(&gpu, &vec![0f32; m * W]);
    let rc = unsafe {
        k5::laiath_esimd_hc_combine_norm(k5::HC_MODE_NORM_ONLY, d_res.as_mut_ptr(), std::ptr::null(), d_ip.as_ptr(), d_g.as_ptr(),
            std::ptr::null(), d_xn2.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), m as i32, HC as i32, H as i32, eps)
    };
    assert_eq!(rc, 0, "laiath_esimd_hc_combine_norm");
    let g_xn2 = hc_d2h(&gpu, &d_xn2, m * W);
    assert!(g_xn2.iter().zip(&g_xn).all(|(a, b)| a.to_bits() == b.to_bits()), "NORM_ONLY xn != COMBINE xn");

    // --- steps B-E: chain and fused vs oracle; fused bit-identical to the chain, m = 1..8 ---
    let xn = hc_f32s(MM * W, 1.0, 0xB1);
    let wd: Vec<u16> = hc_f32s(LR * W, 0.05, 0xB2).iter().map(|&v| hc_bf16_rne(v)).collect();
    let wu: Vec<u16> = hc_f32s(W * LR, 0.05, 0xB3).iter().map(|&v| hc_bf16_rne(v)).collect();
    let (d_x, d_wd, d_wu) = (hc_up(&gpu, &xn), hc_up(&gpu, &wd), hc_up(&gpu, &wu));
    let (d_lo, d_gate, d_mix) = (hc_up(&gpu, &vec![0f32; MM * LR]), hc_up(&gpu, &vec![0f32; MM * W]), hc_up(&gpu, &vec![0f32; MM * H]));
    let (d_lo_f, d_mix_f) = (hc_up(&gpu, &vec![0f32; MM * LR]), hc_up(&gpu, &vec![0f32; MM * H]));
    // oracle (bf16-rounded activations, as the kernels consume them)
    let mut o_lo = vec![0f64; MM * LR];
    let mut o_mix = vec![0f64; MM * H];
    for t in 0..MM {
        let xb: Vec<f64> = (0..W).map(|i| hc_bf16_f(hc_bf16_rne(xn[t * W + i]))).collect();
        for r in 0..LR {
            let d: f64 = (0..W).map(|i| hc_bf16_f(wd[r * W + i]) * xb[i]).sum::<f64>() / HC as f64;
            o_lo[t * LR + r] = d / (1.0 + (-d).exp());
        }
        let lb: Vec<f64> = (0..LR).map(|r| hc_bf16_f(hc_bf16_rne(o_lo[t * LR + r] as f32))).collect();
        for j in 0..H {
            let mut a = 0f64;
            for s in 0..HC {
                let g: f64 = (0..LR).map(|k| hc_bf16_f(wu[(s * H + j) * LR + k]) * lb[k]).sum();
                a += xn[t * W + s * H + j] as f64 / (1.0 + (-g).exp());
            }
            o_mix[t * H + j] = a / HC as f64;
        }
    }
    let mut worst = 1.0f64;
    for m in 1..=MM {
        let mi = m as i32;
        unsafe {
            assert_eq!(laiath_bf16w_matvec_f32io_m(d_wd.as_ptr() as *const _, d_x.as_ptr(), d_lo.as_mut_ptr(), mi, LR as i32, W as i32), 0);
            assert_eq!(k5::laiath_esimd_hc_lowrank_act(d_lo.as_mut_ptr(), std::ptr::null_mut(), mi * LR as i32, HC as i32), 0);
            assert_eq!(laiath_bf16w_matvec_f32io_m(d_wu.as_ptr() as *const _, d_lo.as_ptr(), d_gate.as_mut_ptr(), mi, W as i32, LR as i32), 0);
            assert_eq!(k5::laiath_esimd_hc_pre(d_x.as_ptr(), d_gate.as_ptr(), d_mix.as_mut_ptr(), std::ptr::null_mut(), mi, HC as i32, H as i32), 0);
            assert_eq!(k5::laiath_esimd_hc_bcde_fused(d_x.as_ptr(), d_wd.as_ptr(), d_wu.as_ptr(), d_lo_f.as_mut_ptr(), d_mix_f.as_mut_ptr(),
                mi, HC as i32, H as i32, LR as i32), 0);
        }
        let (c_lo, c_mix) = (hc_d2h(&gpu, &d_lo, m * LR), hc_d2h(&gpu, &d_mix, m * H));
        let (f_lo, f_mix) = (hc_d2h(&gpu, &d_lo_f, m * LR), hc_d2h(&gpu, &d_mix_f, m * H));
        let nd_lo = c_lo.iter().zip(&f_lo).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let nd_mix = c_mix.iter().zip(&f_mix).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let (cc, cf) = (hc_cos(&c_mix, &o_mix[..m * H]), hc_cos(&f_mix, &o_mix[..m * H]));
        let cl = hc_cos(&f_lo, &o_lo[..m * LR]);
        worst = worst.min(cc).min(cf).min(cl);
        println!("HC-REF bcde m={m} fused_vs_chain ndiff_lo={nd_lo} ndiff_mixed={nd_mix} cos_chain={cc:.7} cos_fused={cf:.7} cos_lo={cl:.7}");
        assert_eq!((nd_lo, nd_mix), (0, 0), "laiath_esimd_hc_bcde_fused m={m}: not bit-identical to the 4-launch chain");
    }
    assert!(worst >= 0.9999, "hc B-E vs oracle: worst cos {worst}");
    // shape / argument guards
    let rc = unsafe {
        k5::laiath_esimd_hc_bcde_fused(d_x.as_ptr(), d_wd.as_ptr(), d_wu.as_ptr(), d_lo_f.as_mut_ptr(), d_mix_f.as_mut_ptr(), 9, 4, 2560, 320)
    };
    assert_eq!(rc, -4, "ntok 9 must be refused");
    let rc = unsafe {
        k5::laiath_esimd_hc_bcde_fused(d_x.as_ptr(), d_wd.as_ptr(), d_wu.as_ptr(), d_lo_f.as_mut_ptr(), d_mix_f.as_mut_ptr(), 1, 4, 2048, 256)
    };
    assert_eq!(rc, -4, "qwen4moe shape must be refused");

    // --- prefill up + collapse (DPAS, low rank 256) vs oracle ---
    let (nt, h2, lr2) = (16usize, 2048usize, 256usize);
    let w2 = HC * h2;
    let res2 = hc_f32s(nt * w2, 1.0, 0xC1);
    let rinv: Vec<f32> = hc_f32s(nt * HC, 0.2, 0xC2).iter().map(|v| 1.0 + v).collect();
    let gam2: Vec<f32> = hc_f32s(w2, 0.3, 0xC3).iter().map(|g| 1.0 + g).collect();
    let lob: Vec<u16> = hc_f32s(nt * lr2, 0.6, 0xC4).iter().map(|&v| hc_bf16_rne(v)).collect();
    let wu2: Vec<u16> = hc_f32s(w2 * lr2, 0.05, 0xC5).iter().map(|&v| hc_bf16_rne(v)).collect();
    let (d_r2, d_ri, d_g2, d_lb, d_w2) = (hc_up(&gpu, &res2), hc_up(&gpu, &rinv), hc_up(&gpu, &gam2), hc_up(&gpu, &lob), hc_up(&gpu, &wu2));
    let d_m2 = hc_up(&gpu, &vec![0f32; nt * h2]);
    let rc = unsafe {
        k5::laiath_esimd_hc_up_collapse(d_r2.as_ptr(), d_ri.as_ptr(), d_g2.as_ptr(), d_lb.as_ptr(), d_w2.as_ptr(), d_m2.as_mut_ptr(),
            std::ptr::null_mut(), nt as i32, HC as i32, h2 as i32, lr2 as i32)
    };
    assert_eq!(rc, 0, "laiath_esimd_hc_up_collapse");
    let g_m2 = hc_d2h(&gpu, &d_m2, nt * h2);
    let mut o_m2 = vec![0f64; nt * h2];
    for t in 0..nt {
        for j in 0..h2 {
            let mut a = 0f64;
            for s in 0..HC {
                let g: f64 = (0..lr2).map(|k| hc_bf16_f(wu2[(s * h2 + j) * lr2 + k]) * hc_bf16_f(lob[t * lr2 + k])).sum();
                let x = res2[t * w2 + s * h2 + j] as f64 * rinv[t * HC + s] as f64 * gam2[s * h2 + j] as f64;
                a += x / (1.0 + (-g).exp());
            }
            o_m2[t * h2 + j] = a / HC as f64;
        }
    }
    let c2 = hc_cos(&g_m2, &o_m2);
    println!("HC-REF up_collapse cos={c2:.7}");
    assert!(c2 >= 0.9999, "laiath_esimd_hc_up_collapse vs oracle: cos {c2}");
    println!("*** PASS ***");
}

/// qwen4exp GDN decode core over m rows (`laiath_qwen4exp_gdn_core_rows`, sycl/esimd_qwen4exp_gdn_core_rows.cpp)
/// against an f64 CPU reference of the gated-delta-net layer core (alpha / beta = bf16(W) . bf16(x), conv1d(4) +
/// SiLU with the conv history, q / k L2 norm, q *= 1/sqrt(128), g = exp(ssm_a softplus(alpha + dt_bias)),
/// b = sigmoid(beta), S = g S; S += b (v - S k) k^T; o = S q; y = rmsnorm(o) * ssm_norm * sigmoid(gate)), m = 3 rows
/// in order on one state, plus the 2 checkpoint slots. Pass: cosine >= 0.9999 and rel-L2 <= 1e-4 for out, state,
/// slots; conv tails exact. Also `laiath_esimd_sigmoid` / `laiath_esimd_sigmoid_mode` against f64 sigmoid.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qwen4exp_gdn_core_rows_vs_cpu_ref() {
    use laiath_kernels::qwen4exp_gdn::{laiath_esimd_sigmoid_mode, laiath_qwen4exp_gdn_core_rows};
    const NQK: usize = 16;
    const NV: usize = 48;
    const SK: usize = 128;
    const HID: usize = 2560;
    const QKV: usize = 2 * NQK * SK + NV * SK;
    const VD: usize = NV * SK;
    const M: usize = 3;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x9E37_2026u64;
    let mut r = move || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    };
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    let unbf = |b: u16| -> f64 { f32::from_bits((b as u32) << 16) as f64 };
    let wa: Vec<u16> = (0..NV * HID).map(|_| bf(r() * 0.05)).collect();
    let wb: Vec<u16> = (0..NV * HID).map(|_| bf(r() * 0.05)).collect();
    let conv_w: Vec<f32> = (0..QKV * 4).map(|_| r() * 0.6).collect();
    let ssm_a: Vec<f32> = (0..NV).map(|_| -(0.05 + 2.0 * (r() + 1.0))).collect();
    let dt_bias: Vec<f32> = (0..NV).map(|_| r() * 3.0).collect();
    let ssm_norm: Vec<f32> = (0..SK).map(|_| 1.0 + 0.3 * r()).collect();
    let cs0: Vec<f32> = (0..QKV * 3).map(|_| r() * 1.5).collect();
    let st0: Vec<f32> = (0..NV * SK * SK).map(|_| r() * 0.05).collect();
    let x: Vec<f32> = (0..M * HID).map(|_| r() * 2.0).collect();
    let qkv: Vec<f32> = (0..M * QKV).map(|_| r() * 3.0).collect();
    let gate: Vec<f32> = (0..M * VD).map(|_| r() * 6.0).collect();
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let upu = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let (d_wa, d_wb) = (upu(&wa), upu(&wb));
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let (d_cs, d_csn, d_st) = (upf(&cs0), gpu.alloc::<f32>(QKV * 3).unwrap(), upf(&st0));
    let (d_x, d_qkv, d_gate, d_out) = (upf(&x), upf(&qkv), upf(&gate), gpu.alloc::<f32>(M * VD).unwrap());
    let slots_st: Vec<_> = (0..M - 1).map(|_| gpu.alloc::<f32>(NV * SK * SK).unwrap()).collect();
    let slots_cs: Vec<_> = (0..M - 1).map(|_| gpu.alloc::<f32>(QKV * 3).unwrap()).collect();
    let ps: Vec<*mut f32> = slots_st.iter().map(|b| b.as_mut_ptr()).collect();
    let pc: Vec<*mut f32> = slots_cs.iter().map(|b| b.as_mut_ptr()).collect();
    let rc = unsafe {
        laiath_qwen4exp_gdn_core_rows(
            d_x.as_ptr(), d_wa.as_ptr(), d_wb.as_ptr(), d_qkv.as_ptr(), d_gate.as_ptr(), d_cw.as_ptr(), d_sa.as_ptr(),
            d_dt.as_ptr(), d_sn.as_ptr(), d_cs.as_ptr(), d_csn.as_mut_ptr(), d_st.as_mut_ptr(), d_out.as_mut_ptr(),
            ps.as_ptr(), pc.as_ptr(), NQK as i32, NV as i32, SK as i32, HID as i32, M as i32, 1.0 / (SK as f32).sqrt(), 1e-6)
    };
    assert_eq!(rc, 0);
    gpu.sync();
    let dn = |b: &laiath_kernels::gpu::DeviceBuffer<f32>| { let mut v = vec![0f32; b.len()]; b.copy_to_host(&mut v).unwrap(); v };
    // ---- f64 CPU reference
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let mut st: Vec<f64> = st0.iter().map(|&v| v as f64).collect();
    let mut hist: Vec<[f64; 3]> = (0..QKV).map(|c| [cs0[c * 3] as f64, cs0[c * 3 + 1] as f64, cs0[c * 3 + 2] as f64]).collect();
    let mut out_ref = vec![0f64; M * VD];
    let mut slot_ref: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for t in 0..M {
        let xr: Vec<f64> = x[t * HID..(t + 1) * HID].iter().map(|&v| unbf(bf(v))).collect();
        let conv: Vec<f64> = (0..QKV).map(|c| {
            let h = hist[c];
            let a = conv_w[c * 4] as f64 * h[0] + conv_w[c * 4 + 1] as f64 * h[1] + conv_w[c * 4 + 2] as f64 * h[2]
                + conv_w[c * 4 + 3] as f64 * qkv[t * QKV + c] as f64;
            a * sig(a)
        }).collect();
        for c in 0..QKV { hist[c] = [hist[c][1], hist[c][2], qkv[t * QKV + c] as f64]; }
        for h in 0..NV {
            let dot = |w: &[u16]| (0..HID).map(|k| unbf(w[h * HID + k]) * xr[k]).sum::<f64>();
            let (al, be) = (dot(&wa), dot(&wb));
            let xg = al + dt_bias[h] as f64;
            let sp = if xg > 20.0 { xg } else { (1.0 + xg.exp()).ln() };
            let g = (ssm_a[h] as f64 * sp).exp();
            let b = sig(be);
            let hq = h % NQK;
            let mut q: Vec<f64> = conv[hq * SK..(hq + 1) * SK].to_vec();
            let mut k: Vec<f64> = conv[NQK * SK + hq * SK..NQK * SK + (hq + 1) * SK].to_vec();
            let v = &conv[2 * NQK * SK + h * SK..2 * NQK * SK + (h + 1) * SK];
            let qn = 1.0 / (q.iter().map(|a| a * a).sum::<f64>() + 1e-12).sqrt();
            let kn = 1.0 / (k.iter().map(|a| a * a).sum::<f64>() + 1e-12).sqrt();
            q.iter_mut().for_each(|a| *a *= qn / (SK as f64).sqrt());
            k.iter_mut().for_each(|a| *a *= kn);
            let mut o = vec![0f64; SK];
            for i in 0..SK {
                let row = &mut st[(h * SK + i) * SK..(h * SK + i + 1) * SK];
                row.iter_mut().for_each(|a| *a *= g);
                let kv: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                let d = (v[i] - kv) * b;
                row.iter_mut().zip(&k).for_each(|(a, kk)| *a += kk * d);
                o[i] = row.iter().zip(&q).map(|(a, b)| a * b).sum();
            }
            let rms = 1.0 / (o.iter().map(|a| a * a).sum::<f64>() / SK as f64 + 1e-6).sqrt();
            for i in 0..SK {
                out_ref[t * VD + h * SK + i] = o[i] * rms * ssm_norm[i] as f64 * sig(gate[t * VD + h * SK + i] as f64);
            }
        }
        if t + 1 < M {
            slot_ref.push((st.clone(), hist.iter().flat_map(|h| h.iter().copied()).collect()));
        }
    }
    let cmp = |name: &str, got: &[f32], want: &[f64]| {
        let (mut dot, mut ng, mut nw, mut e2) = (0f64, 0f64, 0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            let g = *g as f64;
            dot += g * w; ng += g * g; nw += w * w; e2 += (g - w) * (g - w);
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        let rel = (e2 / nw).sqrt();
        println!("Q4E-GDN-REF {name}: cos={cos:.8} relL2={rel:.3e}");
        assert!(cos >= 0.9999 && rel <= 1e-4, "{name}: cos {cos} rel {rel}");
    };
    cmp("out", &dn(&d_out), &out_ref);
    cmp("state", &dn(&d_st), &st);
    for (i, (s, c)) in slot_ref.iter().enumerate() {
        cmp(&format!("slot{i}.state"), &dn(&slots_st[i]), s);
        let cg = dn(&slots_cs[i]);
        assert!(cg.iter().zip(c).all(|(a, b)| *a as f64 == *b), "slot{i} conv tail not exact");
    }
    let tail: Vec<f64> = hist.iter().flat_map(|h| h.iter().copied()).collect();
    assert!(dn(&d_csn).iter().zip(&tail).all(|(a, b)| *a as f64 == *b), "conv tail not exact");
    // sigmoid launch shapes vs f64
    for &n in &[1usize, 48, 64, 100, 6161] {
        let v: Vec<f32> = (0..n).map(|i| r() * if i % 2 == 0 { 8.0 } else { 40.0 }).collect();
        let dx = upf(&v);
        for mode in 0..3 {
            let dy = gpu.alloc::<f32>(n).unwrap();
            let rc = unsafe {
                if mode == 2 { elementwise::laiath_esimd_sigmoid(dx.as_ptr(), dy.as_mut_ptr(), n as i32) }
                else { laiath_esimd_sigmoid_mode(dx.as_ptr(), dy.as_mut_ptr(), n as i32, mode) }
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let got = dn(&dy);
            let worst = got.iter().zip(&v).map(|(g, x)| ((*g as f64) - sig(*x as f64)).abs()).fold(0f64, f64::max);
            assert!(worst <= 1e-6, "sigmoid n={n} mode={mode}: max abs err {worst}");
        }
    }
    println!("*** PASS (qwen4exp gdn core rows + esimd_sigmoid vs CPU ref) ***");
}

#[cfg(test)]
/// KG1 (task 12-11-qwen38-flash-iq2-mtp, plan.md 34.4 C-GATHER): `laiath_dequant_gather_rows_iq4_xs`
/// (sycl/moe_group_gemm_helpers.cpp) vs `laiath_model::dequant_ref::dequant_row(23)` (the host `embed_lookup`
/// IQ4_XS arm, engine-base utils.rs:139-150): BITWISE equal on every float, synthetic table with subnormal,
/// signed-zero, max-normal and random f16 `d`, n = 1..1000 rows (repeats, 0, vocab-1), hidden 256 and 2560;
/// out-of-range ids give NaN rows; bad args give -4; n = 0 leaves dst untouched; 3 repeats bit-identical.
/// The real 248320-row token_embd sweep is `gpu_qwen4exp_embed_gather_test.rs`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dequant_gather_rows_iq4_xs_vs_dequant_row() {
    use laiath_kernels::dequant_q4_0::laiath_dequant_gather_rows_iq4_xs as gather;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x5EED_4B47_0001_u64;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s >> 16 };
    let (be, bb) = laiath_model::dequant_ref::block_shape(23).expect("IQ4_XS block shape");
    assert_eq!((be, bb), (256, 136));
    // f16 d values the oracle must match bit for bit: subnormal min/max, negative subnormal, +-0, max normal,
    // smallest normal, a negative normal.
    let special: [u16; 9] = [0x0001, 0x03FF, 0x8001, 0x0000, 0x8000, 0x7BFF, 0x0400, 0xFBFF, 0x8203];
    for &hidden in &[256usize, 2560] {
        let vocab = 300usize;
        let rb = hidden / be * bb;
        let mut w: Vec<u8> = (0..vocab * rb).map(|_| next() as u8).collect();
        for blk in 0..vocab * hidden / be {
            let d: u16 = if blk < special.len() {
                special[blk]
            } else if blk % 7 == 3 {
                (next() as u16) & 0x83FF // random subnormal (or zero), either sign
            } else {
                let v = next() as u16;
                if (v >> 10) & 0x1f == 31 { v & 0xBFFF } else { v } // any finite
            };
            w[blk * bb..blk * bb + 2].copy_from_slice(&d.to_le_bytes());
        }
        let mut table = vec![0f32; vocab * hidden];
        for r in 0..vocab {
            laiath_model::dequant_ref::dequant_row(23, &w[r * rb..(r + 1) * rb], &mut table[r * hidden..(r + 1) * hidden])
                .expect("dequant_row");
        }
        assert!(table.iter().all(|v| v.is_finite()), "oracle non-finite (bad synthetic d)");
        let d_w = gpu.alloc::<u8>(w.len()).expect("alloc");
        d_w.copy_from_host(&w).expect("h2d");
        let n_max = 1000usize;
        let d_ids = gpu.alloc::<i32>(n_max).expect("alloc");
        let d_dst = gpu.alloc::<f32>(n_max * hidden).expect("alloc");
        let run = |ids: &[i32]| -> Vec<f32> {
            d_ids.copy_from_host(ids).expect("h2d ids");
            let rc = unsafe { gather(d_w.as_ptr(), d_ids.as_ptr(), ids.len() as i32, d_dst.as_mut_ptr(), hidden as i32, vocab as i32) };
            assert_eq!(rc, 0, "gather rc");
            gpu.sync();
            let mut got = vec![0f32; n_max * hidden];
            d_dst.copy_to_host(&mut got).expect("d2h");
            got.truncate(ids.len() * hidden);
            got
        };
        let mut cases: Vec<Vec<i32>> = vec![vec![0], vec![(vocab - 1) as i32], vec![5, 0, 299, 5, 1, 2, 3]];
        cases.push((0..vocab as i32).collect());
        cases.push((0..n_max).map(|_| (next() % vocab as u64) as i32).collect());
        for ids in &cases {
            let got = run(ids);
            let mut ndiff = 0usize;
            for (t, &id) in ids.iter().enumerate() {
                let want = &table[id as usize * hidden..(id as usize + 1) * hidden];
                ndiff += got[t * hidden..(t + 1) * hidden].iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
            println!("KG1-SYN hidden={hidden} n={} ndiff={ndiff}", ids.len());
            assert_eq!(ndiff, 0, "hidden={hidden} n={}: {ndiff} floats differ from dequant_row(23)", ids.len());
        }
        // Run-to-run: three launches of the same ids are bit-identical.
        let ids_r: Vec<i32> = cases[4].clone();
        let g0 = run(&ids_r);
        for k in 0..2 {
            let g = run(&ids_r);
            assert!(g.iter().zip(&g0).all(|(a, b)| a.to_bits() == b.to_bits()), "repeat {k} differs");
        }
        // Out-of-range ids: NaN rows, neighbours exact.
        let got = run(&[-1, vocab as i32, 7]);
        assert!(got[..2 * hidden].iter().all(|v| v.is_nan()), "out-of-range id rows must be NaN");
        assert!(got[2 * hidden..].iter().zip(&table[7 * hidden..8 * hidden]).all(|(a, b)| a.to_bits() == b.to_bits()));
        // n = 0: rc 0, dst untouched.
        let sentinel = vec![1234.5f32; n_max * hidden];
        d_dst.copy_from_host(&sentinel).expect("h2d");
        assert_eq!(unsafe { gather(d_w.as_ptr(), d_ids.as_ptr(), 0, d_dst.as_mut_ptr(), hidden as i32, vocab as i32) }, 0);
        gpu.sync();
        let mut after = vec![0f32; n_max * hidden];
        d_dst.copy_to_host(&mut after).expect("d2h");
        assert!(after.iter().all(|v| *v == 1234.5), "n=0 wrote dst");
        // Bad args: -4, nothing queued.
        let p = (d_w.as_ptr(), d_ids.as_ptr(), d_dst.as_mut_ptr());
        assert_eq!(unsafe { gather(p.0, p.1, 1, p.2, 100, vocab as i32) }, -4, "hidden % 256 != 0");
        assert_eq!(unsafe { gather(p.0, p.1, -1, p.2, hidden as i32, vocab as i32) }, -4, "n < 0");
        assert_eq!(unsafe { gather(p.0, p.1, 1, p.2, hidden as i32, 0) }, -4, "vocab 0");
        assert_eq!(unsafe { gather(std::ptr::null(), p.1, 1, p.2, hidden as i32, vocab as i32) }, -4, "null weight");
    }
    println!("*** PASS (KG1 IQ4_XS row gather bitwise == dequant_row(23)) ***");
}

mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

/// Host oracle for `laiath_topk_rows_k16`: per row, the top-16 eligible
/// entries under (value desc, index asc), where NaN and -inf are not eligible
/// and -0.0 == +0.0 (IEEE compare). Fewer than 16 eligible: slot `len` gets
/// (-1, -inf) and later slots are left untouched (`None`).
fn topk16_host(row: &[f32]) -> Vec<Option<(i32, u32)>> {
    let mut c: Vec<(f32, usize)> = row
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan() && **v != f32::NEG_INFINITY)
        .map(|(i, v)| (*v, i))
        .collect();
    c.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    let mut out = vec![None; 16];
    for (j, slot) in out.iter_mut().enumerate() {
        if j < c.len() {
            *slot = Some((c[j].1 as i32, c[j].0.to_bits()));
        } else {
            *slot = Some((-1, f32::NEG_INFINITY.to_bits()));
            break;
        }
    }
    out
}

/// S1/perf t267/t269: `laiath_topk_rows_k16` (DFlash2 draft selector top-16)
/// vs the host sort oracle at production-like shapes (vocab 248320, m = 7 the
/// solo draft rows; m = 21 / 35 the batched m_total), with ties, +-0.0, NaN,
/// -inf, +inf and short rows. The m sequence 1 -> 21 -> 35 runs the kernel's
/// scratch grow path twice inside this process (results must stay exact after
/// each regrow). Value bits and ids are compared exactly.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn topk_rows_k16_host_oracle() {
    use laiath_kernels::elementwise_q4_0 as eq;
    const K: usize = 16;
    const POISON_ID: i32 = 0x7EAD_BEEF;
    const POISON_V: u32 = 0x7FC0_1234;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Df2Rng(0x70C1_6A11);
    let mut uni = move || ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64) as f32;
    let row = |n: usize, kind: usize, uni: &mut dyn FnMut() -> f32| -> Vec<f32> {
        let mut v: Vec<f32> = (0..n).map(|_| uni() * 24.0 - 12.0).collect();
        match kind % 6 {
            0 => {}
            1 => v.iter_mut().for_each(|x| *x = (*x * 0.5).round()),
            2 => v.iter_mut().enumerate().for_each(|(i, x)| *x = match i % 3 { 0 => 0.0, 1 => -0.0, _ => -1.0 - x.abs() }),
            3 => {
                for (i, x) in v.iter_mut().enumerate() {
                    if i % 5 == 0 { *x = f32::NAN; }
                    if i % 9 == 0 { *x = f32::NEG_INFINITY; }
                }
                v[n / 3] = f32::INFINITY;
                v[n - 2] = f32::INFINITY;
            }
            4 => { v.iter_mut().for_each(|x| *x = f32::NEG_INFINITY); for j in 0..11 { v[(j * 15_485) % n] = (j % 3) as f32; } }
            _ => { v.iter_mut().for_each(|x| *x -= 50.0); for j in 0..30 { v[n / 2 + j] = 9.0 + (j % 5) as f32; } }
        }
        v
    };
    for (n, m) in [(248_320usize, 1usize), (248_320, 7), (248_320, 21), (151_936, 35), (4_099, 7)] {
        let mut logits = Vec::with_capacity(n * m);
        for r in 0..m { logits.extend(row(n, r, &mut uni)); }
        let d_l = gpu.alloc::<f32>(logits.len()).expect("alloc logits");
        d_l.copy_from_host(&logits).expect("h2d");
        let d_ids = gpu.alloc::<i32>(m * K).expect("alloc ids");
        let d_val = gpu.alloc::<f32>(m * K).expect("alloc vals");
        d_ids.copy_from_host(&vec![POISON_ID; m * K]).expect("h2d");
        d_val.copy_from_host(&vec![f32::from_bits(POISON_V); m * K]).expect("h2d");
        let rc = unsafe { eq::laiath_topk_rows_k16(d_l.as_ptr(), n as i32, K as i32, d_ids.as_mut_ptr(), d_val.as_mut_ptr(), m as i32) };
        assert_eq!(rc, 0, "n={n} m={m}: rc={rc}");
        gpu.sync();
        let mut ids = vec![0i32; m * K];
        let mut val = vec![0f32; m * K];
        d_ids.copy_to_host(&mut ids).expect("d2h");
        d_val.copy_to_host(&mut val).expect("d2h");
        let mut bad = 0usize;
        for r in 0..m {
            let want = topk16_host(&logits[r * n..(r + 1) * n]);
            for j in 0..K {
                let got = (ids[r * K + j], val[r * K + j].to_bits());
                let exp = want[j].unwrap_or((POISON_ID, POISON_V));
                if got != exp {
                    if bad < 8 { println!("  MISMATCH n={n} m={m} row {r} (kind {}) slot {j}: got {got:?} want {exp:?}", r % 6); }
                    bad += 1;
                }
            }
        }
        println!("TOPK16-ORACLE n={n} m={m}: mismatches={bad}");
        assert_eq!(bad, 0, "n={n} m={m}: device top-16 differs from the host oracle");
    }
    println!("*** PASS topk_rows_k16_host_oracle ***");
}

// ---------------------------------------------------------------------------------------------------------------
// S1/perf t288 (RC28): qwen4moe Q4_K MoE rows kernel (esimd_qwen4moe_moe_kq_rows.cpp) vs a host f64 oracle.
// ---------------------------------------------------------------------------------------------------------------

const Q4MO_H: usize = 2048;
const Q4MO_F: usize = 512;
const Q4MO_E: usize = 256;
const Q4MO_K: usize = 8;

fn q4mo_bf16r(v: f32) -> f32 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 { return v; }
    f32::from_bits((u.wrapping_add(((u >> 16) & 1) + 0x7fff)) & 0xffff_0000)
}

/// Scale / min of sub-block j (0..8) of a K-quant 12-byte scale field (Q4_K / Q5_K packing).
fn q4mo_scmn(sc: &[u8], j: usize) -> (f64, f64) {
    if j < 4 {
        ((sc[j] & 63) as f64, (sc[j + 4] & 63) as f64)
    } else {
        (((sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4)) as f64, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f64)
    }
}

fn q4mo_h(b: &[u8], i: usize) -> f64 { half::f16::from_bits(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])).to_f64() }

/// Synthetic Q4_K gate/up, Q5_K down, Q8_0 shared-expert layer in the kernel's SOA planes.
struct Q4moLayer {
    router: Vec<u16>,
    gis: Vec<f32>,
    g: [Vec<u8>; 4],  // d, dmin, scales, qs
    u: [Vec<u8>; 4],
    dn: [Vec<u8>; 5], // d, dmin, scales, qh, qs
    sg: [Vec<u8>; 2], // f16 scales, i8 values
    su: [Vec<u8>; 2],
    sd: [Vec<u8>; 2],
}

fn q4mo_layer(seed: u64) -> Q4moLayer {
    let mut rng = Df2Rng(seed | 1);
    let mut bytes = |n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        for c in v.chunks_mut(8) {
            let r = rng.next_u64().to_le_bytes();
            c.copy_from_slice(&r[..c.len()]);
        }
        v
    };
    // f16 scales in 2^-14 .. 2^-12 (exact normals).
    let f16s = |b: Vec<u8>| -> Vec<u8> {
        b.chunks(2).flat_map(|c| (((1 + (c[0] as u16 % 3)) << 10) | (u16::from_le_bytes([c[0], c[1]]) & 0x3ff)).to_le_bytes()).collect()
    };
    let unit = |c: &[u8]| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / u32::MAX as f64 - 0.5;
    let nb_gu = Q4MO_E * Q4MO_F * 8;
    let nb_dn = Q4MO_E * Q4MO_H * 2;
    let g = [f16s(bytes(nb_gu * 2)), f16s(bytes(nb_gu * 2)), bytes(nb_gu * 12), bytes(nb_gu * 128)];
    let u = [f16s(bytes(nb_gu * 2)), f16s(bytes(nb_gu * 2)), bytes(nb_gu * 12), bytes(nb_gu * 128)];
    let dn = [f16s(bytes(nb_dn * 2)), f16s(bytes(nb_dn * 2)), bytes(nb_dn * 12), bytes(nb_dn * 32), bytes(nb_dn * 128)];
    let sg = [f16s(bytes(Q4MO_F * 64 * 2)), bytes(Q4MO_F * Q4MO_H)];
    let su = [f16s(bytes(Q4MO_F * 64 * 2)), bytes(Q4MO_F * Q4MO_H)];
    let sd = [f16s(bytes(Q4MO_H * 16 * 2)), bytes(Q4MO_H * Q4MO_F)];
    let router = bytes(Q4MO_E * Q4MO_H * 4).chunks(4).map(|c| ((unit(c) as f32 * 0.2).to_bits() >> 16) as u16).collect();
    let gis = bytes(Q4MO_H * 4).chunks(4).map(|c| unit(c) as f32 * 0.1).collect();
    Q4moLayer { router, gis, g, u, dn, sg, su, sd }
}

/// Host dot of Q4_K row `row` (= expert * FFN + ffn row; 8 blocks) with xr.
fn q4mo_q4k_dot(p: &[Vec<u8>; 4], row: usize, xr: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for b in 0..8 {
        let blk = row * 8 + b;
        let (d, dm) = (q4mo_h(&p[0], blk), q4mo_h(&p[1], blk));
        let sc = &p[2][blk * 12..blk * 12 + 12];
        let qs = &p[3][blk * 128..blk * 128 + 128];
        for ch in 0..4 {
            let (s0, m0) = q4mo_scmn(sc, 2 * ch);
            let (s1, m1) = q4mo_scmn(sc, 2 * ch + 1);
            let base = b * 256 + ch * 64;
            for l in 0..32 {
                let q = qs[ch * 32 + l];
                s += ((q & 15) as f64 * d * s0 - dm * m0) * xr[base + l] as f64;
                s += ((q >> 4) as f64 * d * s1 - dm * m1) * xr[base + 32 + l] as f64;
            }
        }
    }
    s
}

/// Host dot of Q5_K down row `row` (= expert * HIDDEN + output row; 2 blocks) with act (512).
fn q4mo_q5k_dot(p: &[Vec<u8>; 5], row: usize, a: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for b in 0..2 {
        let blk = row * 2 + b;
        let (d, dm) = (q4mo_h(&p[0], blk), q4mo_h(&p[1], blk));
        let sc = &p[2][blk * 12..blk * 12 + 12];
        let qh = &p[3][blk * 32..blk * 32 + 32];
        let qs = &p[4][blk * 128..blk * 128 + 128];
        for c in 0..4 {
            let (s0, m0) = q4mo_scmn(sc, 2 * c);
            let (s1, m1) = q4mo_scmn(sc, 2 * c + 1);
            let base = b * 256 + c * 64;
            for l in 0..32 {
                let lo = (qs[c * 32 + l] & 15) | (((qh[l] >> (2 * c)) & 1) << 4);
                let hi = (qs[c * 32 + l] >> 4) | (((qh[l] >> (2 * c + 1)) & 1) << 4);
                s += (lo as f64 * d * s0 - dm * m0) * a[base + l];
                s += (hi as f64 * d * s1 - dm * m1) * a[base + 32 + l];
            }
        }
    }
    s
}

/// Host dot of a Q8_0 SOA row (scales f16 [rows][n/32], values i8 [rows][n]) with v.
fn q4mo_q8_dot(p: &[Vec<u8>; 2], row: usize, n: usize, v: &[f64]) -> f64 {
    (0..n).map(|c| (p[1][row * n + c] as i8) as f64 * q4mo_h(&p[0], row * (n / 32) + c / 32) * v[c]).sum()
}

fn q4mo_silu_mul(g: f64, u: f64) -> f64 { g / (1.0 + (-g).exp()) * u }

/// One row of the MoE block in f64. Returns the host top-8, the gap between the host's 8th and 9th logit, and the
/// output computed with the routed experts `sel` (the host top-8 when None).
fn q4mo_row_ref(w: &Q4moLayer, x: &[f32], sel: Option<&[i32]>) -> (Vec<i32>, f64, Vec<f64>) {
    let xr: Vec<f32> = x.iter().map(|&v| q4mo_bf16r(v)).collect();
    let xd: Vec<f64> = xr.iter().map(|&v| v as f64).collect();
    let logits: Vec<f64> = (0..Q4MO_E)
        .map(|e| (0..Q4MO_H).map(|c| f32::from_bits((w.router[e * Q4MO_H + c] as u32) << 16) as f64 * xd[c]).sum())
        .collect();
    let mut order: Vec<usize> = (0..Q4MO_E).collect();
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    let host_top: Vec<i32> = order[..Q4MO_K].iter().map(|&e| e as i32).collect();
    let gap = logits[order[Q4MO_K - 1]] - logits[order[Q4MO_K]];
    let top: Vec<i32> = sel.map(|s| s.to_vec()).unwrap_or_else(|| host_top.clone());
    let mx = top.iter().map(|&e| logits[e as usize]).fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = top.iter().map(|&e| (logits[e as usize] - mx).exp()).collect();
    let sum: f64 = ex.iter().sum();
    let sha: Vec<f64> = (0..Q4MO_F)
        .map(|i| q4mo_silu_mul(q4mo_q8_dot(&w.sg, i, Q4MO_H, &xd), q4mo_q8_dot(&w.su, i, Q4MO_H, &xd)))
        .collect();
    let ssc = 1.0 / (1.0 + (-(0..Q4MO_H).map(|c| w.gis[c] as f64 * xd[c]).sum::<f64>()).exp());
    let acts: Vec<Vec<f64>> = top
        .iter()
        .map(|&e| {
            (0..Q4MO_F)
                .map(|i| {
                    let row = e as usize * Q4MO_F + i;
                    q4mo_silu_mul(q4mo_q4k_dot(&w.g, row, &xr), q4mo_q4k_dot(&w.u, row, &xr))
                })
                .collect()
        })
        .collect();
    let out = (0..Q4MO_H)
        .map(|i| {
            let mut o = 0.0;
            for (j, &e) in top.iter().enumerate() {
                o += ex[j] / sum * q4mo_q5k_dot(&w.dn, e as usize * Q4MO_H + i, &acts[j]);
            }
            o + ssc * q4mo_q8_dot(&w.sd, i, Q4MO_F, &sha)
        })
        .collect();
    (host_top, gap, out)
}

/// d-rebase-rule9-knobs: requests the exact qwen4moe verify kernels (`q4m_request_exact_verify`) for the test `name`.
/// Each knob is read once per process: when an earlier test of this binary already read one, the test runs alone in
/// exactly one child of this binary (guard env `Q4M_EXACT_VERIFY_CHILD=1`), where the request comes before any
/// kernel. Returns true when the caller runs its body inline, false when the child ran it and printed
/// `*** PASS <name> ***`.
fn q4m_exact_verify_or_child(name: &str) -> bool {
    let child = std::env::var("Q4M_EXACT_VERIFY_CHILD").ok().as_deref() == Some("1");
    let latched = laiath_kernels::qwen4moe::q4m_request_exact_verify();
    if latched == 0 {
        return true;
    }
    assert!(!child, "child: {latched} exact-verify knob read(s) before the request");
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", name, "--include-ignored", "--test-threads=1", "--nocapture"])
        .env("Q4M_EXACT_VERIFY_CHILD", "1")
        .output()
        .expect("spawn child");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    println!("{text}");
    assert!(out.status.success(), "exact-verify child of {name} failed: {:?}", out.status);
    assert!(text.contains(&format!("*** PASS {name} ***")), "child did not run {name}");
    false
}

/// t288 RC28 entry for esimd_qwen4moe_moe_kq_rows.cpp: `laiath_qwen4moe_moe_q4k_decode_rows` at m = 2, 3, 6, 7, 8
/// (m 6..8: the one-group L1 of t288 and one G2 L2 group) and m = 12 (row groups), plus the offload pair
/// `laiath_qwen4moe_moe_q4k_route` + `laiath_qwen4moe_moe_q4k_experts` at m = 3 over C-PTR records, against a host f64
/// oracle on a synthetic layer (random Q4_K / Q5_K / Q8_0 bytes, bf16 router; rows 1.. correlated with row 0 so
/// experts are shared). Gates: device top-8 == host top-8 (a row whose host 8th / 9th logit gap is a near tie is
/// checked on the device's set), per row cosine >= 0.9999 and rel L2 <= 1e-3, the offload pair bit-equal to the rows
/// kernel. The test-only `laiath_qwen4moe_moe_q4k_rows_launch_mask` (via `q4k_rows_test_launch_mask`) must read 7
/// (all launches run).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_q4k_rows_host_oracle() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe as q4;
    const MX: usize = 12;
    // The offload pair is bit-equal to m = 1; the rows kernel is too only on the exact verify kernels (fm_on off).
    if !q4m_exact_verify_or_child("qwen4moe_moe_q4k_rows_host_oracle") {
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    assert_eq!(q4::q4k_rows_test_launch_mask(0), 7, "launch mask must be 7 (all launches)");
    let w = q4mo_layer(0x0288_4B11);
    let up8 = |v: &Vec<u8>| -> DeviceBuffer<u8> {
        let b = gpu.alloc::<u8>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    };
    let g: Vec<_> = w.g.iter().map(up8).collect();
    let u: Vec<_> = w.u.iter().map(up8).collect();
    let dn: Vec<_> = w.dn.iter().map(up8).collect();
    let sg: Vec<_> = w.sg.iter().map(up8).collect();
    let su: Vec<_> = w.su.iter().map(up8).collect();
    let sd: Vec<_> = w.sd.iter().map(up8).collect();
    let router = gpu.alloc::<u16>(w.router.len()).expect("alloc");
    router.copy_from_host(&w.router).expect("h2d");
    let gis = gpu.alloc::<f32>(Q4MO_H).expect("alloc");
    gis.copy_from_host(&w.gis).expect("h2d");
    let al = |n: usize| gpu.alloc::<f32>(n).expect("alloc");
    let (out, logits, wgt, act) = (al(MX * Q4MO_H), al(MX * Q4MO_E), al(MX * Q4MO_K), al(MX * Q4MO_K * Q4MO_F));
    let (sha, ssc, xr) = (al(MX * Q4MO_F), al(MX), al(MX * Q4MO_H));
    let idx = gpu.alloc::<i32>(MX * Q4MO_K).expect("alloc");
    let h16 = |b: &DeviceBuffer<u8>| b.as_ptr() as *const u16;
    let i8p = |b: &DeviceBuffer<u8>| b.as_ptr() as *const i8;
    let mut rng = Df2Rng(0x5EED_0288);
    let mut nrm = move || {
        let a = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let b = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * a.max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    };
    let mut worst = (1.0f64, 0.0f64);
    let mut near_ties = 0usize;
    let mut out_m3 = Vec::new();
    let mut xh_m3 = Vec::new();
    for m in [2usize, 3, 6, 7, 8, 12] {
        let base: Vec<f32> = (0..Q4MO_H).map(|_| nrm()).collect();
        let xh: Vec<f32> = (0..m * Q4MO_H).map(|i| if i < Q4MO_H { base[i] } else { base[i % Q4MO_H] + 0.3 * nrm() }).collect();
        let x = gpu.alloc::<f32>(xh.len()).expect("alloc");
        x.copy_from_host(&xh).expect("h2d");
        let rc = unsafe {
            q4::laiath_qwen4moe_moe_q4k_decode_rows(
                x.as_ptr(), router.as_ptr(), h16(&g[0]), h16(&g[1]), g[2].as_ptr(), g[3].as_ptr(),
                h16(&u[0]), h16(&u[1]), u[2].as_ptr(), u[3].as_ptr(),
                h16(&dn[0]), h16(&dn[1]), dn[2].as_ptr(), dn[3].as_ptr(), dn[4].as_ptr(),
                h16(&sg[0]), i8p(&sg[1]), h16(&su[0]), i8p(&su[1]), h16(&sd[0]), i8p(&sd[1]), gis.as_ptr(),
                out.as_mut_ptr(), logits.as_mut_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), act.as_mut_ptr(),
                sha.as_mut_ptr(), ssc.as_mut_ptr(), xr.as_mut_ptr(),
                Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
        };
        assert_eq!(rc, 0, "m={m}: rc={rc}");
        gpu.sync();
        let mut o = vec![0f32; MX * Q4MO_H];
        out.copy_to_host(&mut o).expect("d2h");
        let mut id = vec![0i32; MX * Q4MO_K];
        idx.copy_to_host(&mut id).expect("d2h");
        for r in 0..m {
            let xrow = &xh[r * Q4MO_H..(r + 1) * Q4MO_H];
            let dsel = &id[r * Q4MO_K..(r + 1) * Q4MO_K];
            let (host_top, gap, mut want) = q4mo_row_ref(&w, xrow, None);
            if dsel != &host_top[..] {
                assert!(gap < 1e-4, "m={m} row {r}: device top-8 {dsel:?} != host {host_top:?} (gap {gap:.3e})");
                near_ties += 1;
                want = q4mo_row_ref(&w, xrow, Some(dsel)).2;
            }
            let got = &o[r * Q4MO_H..(r + 1) * Q4MO_H];
            assert!(got.iter().all(|v| v.is_finite()), "m={m} row {r}: non-finite output");
            let (mut dot, mut ng, mut nw, mut de) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (a, b) in got.iter().zip(&want) {
                let a = *a as f64;
                dot += a * b;
                ng += a * a;
                nw += b * b;
                de += (a - b) * (a - b);
            }
            let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-300);
            let rel = (de / nw.max(1e-300)).sqrt();
            assert!(cos >= 0.9999 && rel <= 1e-3, "m={m} row {r}: cos {cos:.7} rel {rel:.3e}");
            worst = (worst.0.min(cos), worst.1.max(rel));
        }
        println!("Q4K-ROWS-ORACLE m={m}: cos_min={:.7} rel_max={:.3e}", worst.0, worst.1);
        if m == 3 {
            out_m3 = o[..3 * Q4MO_H].to_vec();
            xh_m3 = xh.clone();
        }
    }
    // Offload pair at m = 3 over C-PTR records of the selected experts: bit-equal to the rows kernel.
    let m = 3usize;
    let x = gpu.alloc::<f32>(xh_m3.len()).expect("alloc");
    x.copy_from_host(&xh_m3).expect("h2d");
    let rc = unsafe {
        q4::laiath_qwen4moe_moe_q4k_route(
            x.as_ptr(), router.as_ptr(), h16(&sg[0]), i8p(&sg[1]), h16(&su[0]), i8p(&su[1]), gis.as_ptr(),
            logits.as_mut_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), sha.as_mut_ptr(), ssc.as_mut_ptr(), xr.as_mut_ptr(),
            Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
    };
    assert_eq!(rc, 0, "route rc={rc}");
    gpu.sync();
    let mut id = vec![0i32; MX * Q4MO_K];
    idx.copy_to_host(&mut id).expect("d2h");
    const NB: usize = 4096;
    let rec_bytes = NB * 144 * 2 + NB * 176;
    let mut recs = vec![0u8; m * Q4MO_K * rec_bytes];
    for (t, &e) in id[..m * Q4MO_K].iter().enumerate() {
        let r = &mut recs[t * rec_bytes..(t + 1) * rec_bytes];
        let e = e as usize;
        let mut off = 0usize;
        for p in [&w.g, &w.u] {
            for (k, sz) in [2usize, 2, 12, 128].into_iter().enumerate() {
                r[off..off + NB * sz].copy_from_slice(&p[k][e * NB * sz..(e + 1) * NB * sz]);
                off += NB * sz;
            }
        }
        for (k, sz) in [2usize, 2, 12, 32, 128].into_iter().enumerate() {
            r[off..off + NB * sz].copy_from_slice(&w.dn[k][e * NB * sz..(e + 1) * NB * sz]);
            off += NB * sz;
        }
        assert_eq!(off, rec_bytes);
    }
    let drec = up8(&recs);
    let ptrs: Vec<u64> = (0..m * Q4MO_K).map(|t| drec.as_ptr() as u64 + (t * rec_bytes) as u64).collect();
    let dptr = gpu.alloc::<u64>(ptrs.len()).expect("alloc");
    dptr.copy_from_host(&ptrs).expect("h2d");
    let rc = unsafe {
        q4::laiath_qwen4moe_moe_q4k_experts(
            dptr.as_ptr() as *const *const u8, h16(&sd[0]), i8p(&sd[1]), out.as_mut_ptr(), idx.as_ptr(), wgt.as_ptr(),
            act.as_mut_ptr(), sha.as_ptr(), ssc.as_ptr(), xr.as_ptr(),
            Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
    };
    assert_eq!(rc, 0, "experts rc={rc}");
    gpu.sync();
    let mut o = vec![0f32; MX * Q4MO_H];
    out.copy_to_host(&mut o).expect("d2h");
    let ndiff = o[..m * Q4MO_H].iter().zip(&out_m3).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(ndiff, 0, "offload route+experts differs from the rows kernel at m=3 on {ndiff} outputs");
    println!("Q4K-ROWS-ORACLE near_ties={near_ties} cos_min={:.7} rel_max={:.3e}; offload pair m=3 bit-equal", worst.0, worst.1);
    println!("*** PASS qwen4moe_moe_q4k_rows_host_oracle ***");
}

// ---------------------------------------------------------------------------------------------------------------
// S1/perf t289 (RC28): the other two qwen4moe MoE rows bands vs the same host f64 oracle form as t288:
// esimd_qwen4moe_moe_q5k_rows.cpp (Q5_K gate/up, Q6_K down) and esimd_qwen4moe_moe_iq4_rows.cpp (IQ4_XS gate/up,
// Q5_K down), both with the Q8_0 shared expert.
// ---------------------------------------------------------------------------------------------------------------

fn q4mo_rand(rng: &mut Df2Rng, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    for c in v.chunks_mut(8) {
        let r = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&r[..c.len()]);
    }
    v
}

/// f16 scales in 2^-14 .. 2^-12 (exact normals), as `q4mo_layer`.
fn q4mo_f16s(b: Vec<u8>) -> Vec<u8> {
    b.chunks(2).flat_map(|c| (((1 + (c[0] as u16 % 3)) << 10) | (u16::from_le_bytes([c[0], c[1]]) & 0x3ff)).to_le_bytes()).collect()
}

fn q4mo_unit(c: &[u8]) -> f64 { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / u32::MAX as f64 - 0.5 }

/// Shared expert (Q8_0 SOA gate / up / down) and its sigmoid gate input of a synthetic layer.
struct Q4moShared {
    gis: Vec<f32>,
    sg: [Vec<u8>; 2],
    su: [Vec<u8>; 2],
    sd: [Vec<u8>; 2],
}

fn q4mo_shared(rng: &mut Df2Rng) -> Q4moShared {
    let sg = [q4mo_f16s(q4mo_rand(rng, Q4MO_F * 64 * 2)), q4mo_rand(rng, Q4MO_F * Q4MO_H)];
    let su = [q4mo_f16s(q4mo_rand(rng, Q4MO_F * 64 * 2)), q4mo_rand(rng, Q4MO_F * Q4MO_H)];
    let sd = [q4mo_f16s(q4mo_rand(rng, Q4MO_H * 16 * 2)), q4mo_rand(rng, Q4MO_H * Q4MO_F)];
    let gis = q4mo_rand(rng, Q4MO_H * 4).chunks(4).map(|c| q4mo_unit(c) as f32 * 0.1).collect();
    Q4moShared { gis, sg, su, sd }
}

/// Host dot of a Q5_K row of `nblk` blocks (SOA d, dmin, scales, qh, qs; block index row * nblk + b) with v.
fn q4mo_q5k_dot_n(p: &[Vec<u8>; 5], row: usize, nblk: usize, v: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for b in 0..nblk {
        let blk = row * nblk + b;
        let (d, dm) = (q4mo_h(&p[0], blk), q4mo_h(&p[1], blk));
        let sc = &p[2][blk * 12..blk * 12 + 12];
        let qh = &p[3][blk * 32..blk * 32 + 32];
        let qs = &p[4][blk * 128..blk * 128 + 128];
        for c in 0..4 {
            let (s0, m0) = q4mo_scmn(sc, 2 * c);
            let (s1, m1) = q4mo_scmn(sc, 2 * c + 1);
            let base = b * 256 + c * 64;
            for l in 0..32 {
                let lo = (qs[c * 32 + l] & 15) | (((qh[l] >> (2 * c)) & 1) << 4);
                let hi = (qs[c * 32 + l] >> 4) | (((qh[l] >> (2 * c + 1)) & 1) << 4);
                s += (lo as f64 * d * s0 - dm * m0) * v[base + l];
                s += (hi as f64 * d * s1 - dm * m1) * v[base + 32 + l];
            }
        }
    }
    s
}

/// Host dot of Q6_K down row `row` (= expert * HIDDEN + output row; 2 blocks; SOA ql, qh, scales i8, d) with act.
fn q4mo_q6k_dot(p: &[Vec<u8>; 4], row: usize, a: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for b in 0..2 {
        let blk = row * 2 + b;
        let d = q4mo_h(&p[3], blk);
        let ql = &p[0][blk * 128..blk * 128 + 128];
        let qh = &p[1][blk * 64..blk * 64 + 64];
        let sc = &p[2][blk * 16..blk * 16 + 16];
        for hf in 0..2 {
            for l in 0..32 {
                let (a0, a1, h) = (ql[hf * 64 + l], ql[hf * 64 + 32 + l], qh[hf * 32 + l]);
                let q = [
                    (a0 & 15) | ((h & 3) << 4),
                    (a1 & 15) | (((h >> 2) & 3) << 4),
                    (a0 >> 4) | (((h >> 4) & 3) << 4),
                    (a1 >> 4) | (((h >> 6) & 3) << 4),
                ];
                for (k, &qk) in q.iter().enumerate() {
                    let scale = (sc[hf * 8 + 2 * k + l / 16] as i8) as f64;
                    s += d * scale * (qk as i32 - 32) as f64 * a[b * 256 + hf * 128 + k * 32 + l];
                }
            }
        }
    }
    s
}

const Q4MO_IQ4_KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Host dot of IQ4_XS row `row` (= expert * FFN + ffn row; 8 blocks of 136 B: d f16, scales_h u16, scales_l 4 B,
/// qs 128 B) with x.
fn q4mo_iq4_dot(p: &[u8], row: usize, x: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for st in 0..8 {
        let blk = &p[(row * 8 + st) * 136..(row * 8 + st + 1) * 136];
        let d = q4mo_h(blk, 0);
        let sh = u16::from_le_bytes([blk[2], blk[3]]) as u32;
        for ib in 0..8 {
            let ls = (((blk[4 + ib / 2] >> (4 * (ib & 1))) & 15) as u32) | (((sh >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16 {
                let q = blk[8 + ib * 16 + j];
                let c = st * 256 + ib * 32 + j;
                s += dl * Q4MO_IQ4_KV[(q & 15) as usize] as f64 * x[c];
                s += dl * Q4MO_IQ4_KV[(q >> 4) as usize] as f64 * x[c + 16];
            }
        }
    }
    s
}

type Q4moRowRef<'a> = dyn Fn(&[f32], Option<&[i32]>) -> (Vec<i32>, f64, Vec<f64>) + 'a;

/// One row of a MoE block in f64 for any routed band: `router(e, x)`, `gu(row, x) -> (gate, up)` with row =
/// e * FFN + i, `dn(row, act)` with row = e * HIDDEN + i. `bf16x`: x is rounded to bf16 first (Q4_K / Q5_K bands; the
/// IQ4_XS band reads f32 x). Returns the host top-8, the host 8th / 9th logit gap and the output with `sel` routed.
fn q4mo_band_row_ref(
    x: &[f32], bf16x: bool, sh: &Q4moShared, router: &dyn Fn(usize, &[f64]) -> f64,
    gu: &dyn Fn(usize, &[f64]) -> (f64, f64), dn: &dyn Fn(usize, &[f64]) -> f64, sel: Option<&[i32]>,
) -> (Vec<i32>, f64, Vec<f64>) {
    let xd: Vec<f64> = x.iter().map(|&v| if bf16x { q4mo_bf16r(v) as f64 } else { v as f64 }).collect();
    let logits: Vec<f64> = (0..Q4MO_E).map(|e| router(e, &xd)).collect();
    let mut order: Vec<usize> = (0..Q4MO_E).collect();
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    let host_top: Vec<i32> = order[..Q4MO_K].iter().map(|&e| e as i32).collect();
    let gap = logits[order[Q4MO_K - 1]] - logits[order[Q4MO_K]];
    let top: Vec<i32> = sel.map(|s| s.to_vec()).unwrap_or_else(|| host_top.clone());
    let mx = top.iter().map(|&e| logits[e as usize]).fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = top.iter().map(|&e| (logits[e as usize] - mx).exp()).collect();
    let sum: f64 = ex.iter().sum();
    let sha: Vec<f64> = (0..Q4MO_F)
        .map(|i| q4mo_silu_mul(q4mo_q8_dot(&sh.sg, i, Q4MO_H, &xd), q4mo_q8_dot(&sh.su, i, Q4MO_H, &xd)))
        .collect();
    let ssc = 1.0 / (1.0 + (-(0..Q4MO_H).map(|c| sh.gis[c] as f64 * xd[c]).sum::<f64>()).exp());
    let acts: Vec<Vec<f64>> = top
        .iter()
        .map(|&e| {
            (0..Q4MO_F)
                .map(|i| {
                    let (g, u) = gu(e as usize * Q4MO_F + i, &xd);
                    q4mo_silu_mul(g, u)
                })
                .collect()
        })
        .collect();
    let out = (0..Q4MO_H)
        .map(|i| {
            let mut o = 0.0;
            for (j, &e) in top.iter().enumerate() {
                o += ex[j] / sum * dn(e as usize * Q4MO_H + i, &acts[j]);
            }
            o + ssc * q4mo_q8_dot(&sh.sd, i, Q4MO_F, &sha)
        })
        .collect();
    (host_top, gap, out)
}

/// Gates rows 0..m of a device run (out `o`, idx `id`) against `rf`: device top-8 == host top-8 unless the host
/// 8th / 9th logit gap is below 1e-4 (then the oracle uses the device's set), per row cosine >= 0.9999 and rel L2
/// <= 1e-3. Folds (min cos, max rel) into `worst`; returns the near-tie count.
fn q4mo_check_rows(tag: &str, m: usize, xh: &[f32], o: &[f32], id: &[i32], rf: &Q4moRowRef, worst: &mut (f64, f64)) -> usize {
    let mut near_ties = 0usize;
    for r in 0..m {
        let xrow = &xh[r * Q4MO_H..(r + 1) * Q4MO_H];
        let dsel = &id[r * Q4MO_K..(r + 1) * Q4MO_K];
        let (host_top, gap, mut want) = rf(xrow, None);
        if dsel != &host_top[..] {
            assert!(gap < 1e-4, "{tag} m={m} row {r}: device top-8 {dsel:?} != host {host_top:?} (gap {gap:.3e})");
            near_ties += 1;
            want = rf(xrow, Some(dsel)).2;
        }
        let got = &o[r * Q4MO_H..(r + 1) * Q4MO_H];
        assert!(got.iter().all(|v| v.is_finite()), "{tag} m={m} row {r}: non-finite output");
        let (mut dot, mut ng, mut nw, mut de) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (a, b) in got.iter().zip(&want) {
            let a = *a as f64;
            dot += a * b;
            ng += a * a;
            nw += b * b;
            de += (a - b) * (a - b);
        }
        let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-300);
        let rel = (de / nw.max(1e-300)).sqrt();
        assert!(cos >= 0.9999 && rel <= 1e-3, "{tag} m={m} row {r}: cos {cos:.7} rel {rel:.3e}");
        *worst = (worst.0.min(cos), worst.1.max(rel));
    }
    near_ties
}

/// Row inputs of the band tests: row 0 = base, rows 1.. = base + 0.3 noise (correlated, so experts are shared).
fn q4mo_rows_x(rng: &mut Df2Rng, m: usize) -> Vec<f32> {
    let mut nrm = || {
        let a = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let b = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * a.max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    };
    let base: Vec<f32> = (0..Q4MO_H).map(|_| nrm()).collect();
    (0..m * Q4MO_H).map(|i| if i < Q4MO_H { base[i] } else { base[i % Q4MO_H] + 0.3 * nrm() }).collect()
}

/// t289 RC28 entry for esimd_qwen4moe_moe_q5k_rows.cpp: `laiath_qwen4moe_moe_q5k_decode_rows` at m = 2, 3, 6, 7, 8,
/// 12, plus the offload pair `laiath_qwen4moe_moe_q5k_route` + `laiath_qwen4moe_moe_q5k_experts` at m = 3 over C-PTR
/// records, against a host f64 oracle on a synthetic layer (random Q5_K gate/up, Q6_K down, Q8_0 shared expert,
/// bf16 router, x rounded to bf16). Gates as t288: top-8 match (near ties on the device's set), per row cosine
/// >= 0.9999 and rel L2 <= 1e-3, the offload pair bit-equal to the rows kernel.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_q5k_rows_host_oracle() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe as q4;
    const MX: usize = 12;
    // The offload pair is bit-equal to m = 1; the rows kernel is too only on the exact verify kernels (fm_on off).
    if !q4m_exact_verify_or_child("qwen4moe_moe_q5k_rows_host_oracle") {
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2Rng(0x0289_5C11);
    let nb_gu = Q4MO_E * Q4MO_F * 8;
    let nb_dn = Q4MO_E * Q4MO_H * 2;
    let q5 = |rng: &mut Df2Rng| -> [Vec<u8>; 5] {
        [q4mo_f16s(q4mo_rand(rng, nb_gu * 2)), q4mo_f16s(q4mo_rand(rng, nb_gu * 2)), q4mo_rand(rng, nb_gu * 12),
         q4mo_rand(rng, nb_gu * 32), q4mo_rand(rng, nb_gu * 128)]
    };
    let g = q5(&mut rng);
    let u = q5(&mut rng);
    let dn: [Vec<u8>; 4] = [q4mo_rand(&mut rng, nb_dn * 128), q4mo_rand(&mut rng, nb_dn * 64),
                            q4mo_rand(&mut rng, nb_dn * 16), q4mo_f16s(q4mo_rand(&mut rng, nb_dn * 2))];
    let sh = q4mo_shared(&mut rng);
    let router: Vec<u16> = q4mo_rand(&mut rng, Q4MO_E * Q4MO_H * 4)
        .chunks(4).map(|c| ((q4mo_unit(c) as f32 * 0.2).to_bits() >> 16) as u16).collect();
    let rf = |x: &[f32], sel: Option<&[i32]>| {
        q4mo_band_row_ref(
            x, true, &sh,
            &|e, xd| (0..Q4MO_H).map(|c| f32::from_bits((router[e * Q4MO_H + c] as u32) << 16) as f64 * xd[c]).sum(),
            &|row, xd| (q4mo_q5k_dot_n(&g, row, 8, xd), q4mo_q5k_dot_n(&u, row, 8, xd)),
            &|row, a| q4mo_q6k_dot(&dn, row, a),
            sel,
        )
    };
    let up8 = |v: &Vec<u8>| -> DeviceBuffer<u8> {
        let b = gpu.alloc::<u8>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    };
    let dg: Vec<_> = g.iter().map(up8).collect();
    let du: Vec<_> = u.iter().map(up8).collect();
    let ddn: Vec<_> = dn.iter().map(up8).collect();
    let sg: Vec<_> = sh.sg.iter().map(up8).collect();
    let su: Vec<_> = sh.su.iter().map(up8).collect();
    let sd: Vec<_> = sh.sd.iter().map(up8).collect();
    let drouter = gpu.alloc::<u16>(router.len()).expect("alloc");
    drouter.copy_from_host(&router).expect("h2d");
    let gis = gpu.alloc::<f32>(Q4MO_H).expect("alloc");
    gis.copy_from_host(&sh.gis).expect("h2d");
    let al = |n: usize| gpu.alloc::<f32>(n).expect("alloc");
    let (out, logits, wgt, act) = (al(MX * Q4MO_H), al(MX * Q4MO_E), al(MX * Q4MO_K), al(MX * Q4MO_K * Q4MO_F));
    let (sha, ssc, xr, xs) = (al(MX * Q4MO_F), al(MX), al(MX * Q4MO_H), al(MX * 64));
    let idx = gpu.alloc::<i32>(MX * Q4MO_K).expect("alloc");
    let ctr = gpu.alloc::<u32>(q4::Q4M_MOE_CTR_WORDS).expect("alloc");
    ctr.copy_from_host(&vec![0u32; q4::Q4M_MOE_CTR_WORDS]).expect("h2d");
    let h16 = |b: &DeviceBuffer<u8>| b.as_ptr() as *const u16;
    let i8p = |b: &DeviceBuffer<u8>| b.as_ptr() as *const i8;
    let mut xrng = Df2Rng(0x5EED_0289);
    let mut worst = (1.0f64, 0.0f64);
    let mut near_ties = 0usize;
    let (mut out_m3, mut xh_m3) = (Vec::new(), Vec::new());
    for m in [2usize, 3, 6, 7, 8, 12] {
        let xh = q4mo_rows_x(&mut xrng, m);
        let x = gpu.alloc::<f32>(xh.len()).expect("alloc");
        x.copy_from_host(&xh).expect("h2d");
        let rc = unsafe {
            q4::laiath_qwen4moe_moe_q5k_decode_rows(
                x.as_ptr(), drouter.as_ptr(),
                h16(&dg[0]), h16(&dg[1]), dg[2].as_ptr(), dg[3].as_ptr(), dg[4].as_ptr(),
                h16(&du[0]), h16(&du[1]), du[2].as_ptr(), du[3].as_ptr(), du[4].as_ptr(),
                ddn[0].as_ptr(), ddn[1].as_ptr(), i8p(&ddn[2]), h16(&ddn[3]),
                h16(&sg[0]), i8p(&sg[1]), h16(&su[0]), i8p(&su[1]), h16(&sd[0]), i8p(&sd[1]), gis.as_ptr(),
                out.as_mut_ptr(), logits.as_mut_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), act.as_mut_ptr(),
                sha.as_mut_ptr(), ssc.as_mut_ptr(), xr.as_mut_ptr(), xs.as_mut_ptr(), ctr.as_mut_ptr(),
                Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
        };
        assert_eq!(rc, 0, "m={m}: rc={rc}");
        gpu.sync();
        let mut o = vec![0f32; MX * Q4MO_H];
        out.copy_to_host(&mut o).expect("d2h");
        let mut id = vec![0i32; MX * Q4MO_K];
        idx.copy_to_host(&mut id).expect("d2h");
        near_ties += q4mo_check_rows("Q5K-ROWS", m, &xh, &o, &id, &rf, &mut worst);
        println!("Q5K-ROWS-ORACLE m={m}: cos_min={:.7} rel_max={:.3e}", worst.0, worst.1);
        if m == 3 {
            out_m3 = o[..3 * Q4MO_H].to_vec();
            xh_m3 = xh.clone();
        }
    }
    // Offload pair at m = 3 over C-PTR records ([gate Q5_K SOA][up Q5_K SOA][down Q6_K SOA]): bit-equal to the rows kernel.
    let m = 3usize;
    let x = gpu.alloc::<f32>(xh_m3.len()).expect("alloc");
    x.copy_from_host(&xh_m3).expect("h2d");
    let rc = unsafe {
        q4::laiath_qwen4moe_moe_q5k_route(
            x.as_ptr(), drouter.as_ptr(), h16(&sg[0]), i8p(&sg[1]), h16(&su[0]), i8p(&su[1]), h16(&sd[0]), i8p(&sd[1]),
            gis.as_ptr(), logits.as_mut_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), sha.as_mut_ptr(), ssc.as_mut_ptr(),
            xr.as_mut_ptr(), xs.as_mut_ptr(), ctr.as_mut_ptr(),
            Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
    };
    assert_eq!(rc, 0, "route rc={rc}");
    gpu.sync();
    let mut id = vec![0i32; MX * Q4MO_K];
    idx.copy_to_host(&mut id).expect("d2h");
    const NB: usize = 4096;
    let rec_bytes = NB * 176 * 2 + NB * 210;
    assert_eq!(rec_bytes, q4::MOE_OFFLOAD_REC_Q5K.0 + q4::MOE_OFFLOAD_REC_Q5K.1 + q4::MOE_OFFLOAD_REC_Q5K.2);
    let mut recs = vec![0u8; m * Q4MO_K * rec_bytes];
    for (t, &e) in id[..m * Q4MO_K].iter().enumerate() {
        let r = &mut recs[t * rec_bytes..(t + 1) * rec_bytes];
        let e = e as usize;
        let mut off = 0usize;
        for p in [&g, &u] {
            for (k, sz) in [2usize, 2, 12, 32, 128].into_iter().enumerate() {
                r[off..off + NB * sz].copy_from_slice(&p[k][e * NB * sz..(e + 1) * NB * sz]);
                off += NB * sz;
            }
        }
        for (k, sz) in [128usize, 64, 16, 2].into_iter().enumerate() {
            r[off..off + NB * sz].copy_from_slice(&dn[k][e * NB * sz..(e + 1) * NB * sz]);
            off += NB * sz;
        }
        assert_eq!(off, rec_bytes);
    }
    let drec = up8(&recs);
    let ptrs: Vec<u64> = (0..m * Q4MO_K).map(|t| drec.as_ptr() as u64 + (t * rec_bytes) as u64).collect();
    let dptr = gpu.alloc::<u64>(ptrs.len()).expect("alloc");
    dptr.copy_from_host(&ptrs).expect("h2d");
    let rc = unsafe {
        q4::laiath_qwen4moe_moe_q5k_experts(
            dptr.as_ptr() as *const *const u8, h16(&sd[0]), i8p(&sd[1]), out.as_mut_ptr(), idx.as_ptr(), wgt.as_ptr(),
            act.as_mut_ptr(), sha.as_ptr(), ssc.as_ptr(), xr.as_ptr(), xs.as_ptr(),
            Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
    };
    assert_eq!(rc, 0, "experts rc={rc}");
    gpu.sync();
    let mut o = vec![0f32; MX * Q4MO_H];
    out.copy_to_host(&mut o).expect("d2h");
    let ndiff = o[..m * Q4MO_H].iter().zip(&out_m3).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(ndiff, 0, "offload route+experts differs from the rows kernel at m=3 on {ndiff} outputs");
    println!("Q5K-ROWS-ORACLE near_ties={near_ties} cos_min={:.7} rel_max={:.3e}; offload pair m=3 bit-equal", worst.0, worst.1);
    println!("*** PASS qwen4moe_moe_q5k_rows_host_oracle ***");
}

/// t289 RC28 entry for esimd_qwen4moe_moe_iq4_rows.cpp: `laiath_qwen4moe_moe_iq4xs_decode_rows` at m = 2, 3, 6, 7,
/// 8, 12, plus the offload pair `laiath_qwen4moe_moe_iq4xs_route` + `laiath_qwen4moe_moe_iq4xs_experts` at m = 3 over
/// C-PTR records, against a host f64 oracle on a synthetic layer (random IQ4_XS gate/up, Q5_K down, Q8_0 shared
/// expert, f32 router, f32 x). Gates as t288: top-8 match (near ties on the device's set), per row cosine >= 0.9999
/// and rel L2 <= 1e-3, the offload pair bit-equal to the rows kernel.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_iq4xs_rows_host_oracle() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe as q4;
    const MX: usize = 12;
    const IQ4_STRIDE: usize = Q4MO_F * 8 * 136; // 557056 B per expert
    // The offload pair is bit-equal to m = 1; the rows kernel is too only on the exact verify kernels (fm_on off).
    if !q4m_exact_verify_or_child("qwen4moe_moe_iq4xs_rows_host_oracle") {
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2Rng(0x0289_14A5);
    let iq4 = |rng: &mut Df2Rng| -> Vec<u8> {
        let mut v = q4mo_rand(rng, Q4MO_E * IQ4_STRIDE);
        for blk in v.chunks_mut(136) {
            let h = q4mo_f16s(blk[..2].to_vec());
            blk[..2].copy_from_slice(&h);
        }
        v
    };
    let g = iq4(&mut rng);
    let u = iq4(&mut rng);
    let nb_dn = Q4MO_E * Q4MO_H * 2;
    let dn: [Vec<u8>; 5] = [q4mo_f16s(q4mo_rand(&mut rng, nb_dn * 2)), q4mo_f16s(q4mo_rand(&mut rng, nb_dn * 2)),
                            q4mo_rand(&mut rng, nb_dn * 12), q4mo_rand(&mut rng, nb_dn * 32), q4mo_rand(&mut rng, nb_dn * 128)];
    let sh = q4mo_shared(&mut rng);
    let router: Vec<f32> = q4mo_rand(&mut rng, Q4MO_E * Q4MO_H * 4).chunks(4).map(|c| q4mo_unit(c) as f32 * 0.2).collect();
    let rf = |x: &[f32], sel: Option<&[i32]>| {
        q4mo_band_row_ref(
            x, false, &sh,
            &|e, xd| (0..Q4MO_H).map(|c| router[e * Q4MO_H + c] as f64 * xd[c]).sum(),
            &|row, xd| (q4mo_iq4_dot(&g, row, xd), q4mo_iq4_dot(&u, row, xd)),
            &|row, a| q4mo_q5k_dot_n(&dn, row, 2, a),
            sel,
        )
    };
    let up8 = |v: &Vec<u8>| -> DeviceBuffer<u8> {
        let b = gpu.alloc::<u8>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    };
    let (dg, du) = (up8(&g), up8(&u));
    let ddn: Vec<_> = dn.iter().map(up8).collect();
    let sg: Vec<_> = sh.sg.iter().map(up8).collect();
    let su: Vec<_> = sh.su.iter().map(up8).collect();
    let sd: Vec<_> = sh.sd.iter().map(up8).collect();
    let drouter = gpu.alloc::<f32>(router.len()).expect("alloc");
    drouter.copy_from_host(&router).expect("h2d");
    let gis = gpu.alloc::<f32>(Q4MO_H).expect("alloc");
    gis.copy_from_host(&sh.gis).expect("h2d");
    let al = |n: usize| gpu.alloc::<f32>(n).expect("alloc");
    let (out, logits, wgt, act) = (al(MX * Q4MO_H), al(MX * Q4MO_E), al(MX * Q4MO_K), al(MX * Q4MO_K * Q4MO_F));
    let (sha, ssc) = (al(MX * Q4MO_F), al(MX));
    let idx = gpu.alloc::<i32>(MX * Q4MO_K).expect("alloc");
    let h16 = |b: &DeviceBuffer<u8>| b.as_ptr() as *const u16;
    let i8p = |b: &DeviceBuffer<u8>| b.as_ptr() as *const i8;
    let mut xrng = Df2Rng(0x5EED_1289);
    let mut worst = (1.0f64, 0.0f64);
    let mut near_ties = 0usize;
    let (mut out_m3, mut xh_m3) = (Vec::new(), Vec::new());
    for m in [2usize, 3, 6, 7, 8, 12] {
        let xh = q4mo_rows_x(&mut xrng, m);
        let x = gpu.alloc::<f32>(xh.len()).expect("alloc");
        x.copy_from_host(&xh).expect("h2d");
        let rc = unsafe {
            q4::laiath_qwen4moe_moe_iq4xs_decode_rows(
                x.as_ptr(), drouter.as_ptr(), dg.as_ptr(), du.as_ptr(),
                h16(&ddn[0]), h16(&ddn[1]), ddn[2].as_ptr(), ddn[3].as_ptr(), ddn[4].as_ptr(),
                h16(&sg[0]), i8p(&sg[1]), h16(&su[0]), i8p(&su[1]), h16(&sd[0]), i8p(&sd[1]), gis.as_ptr(),
                out.as_mut_ptr(), logits.as_mut_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), act.as_mut_ptr(),
                sha.as_mut_ptr(), ssc.as_mut_ptr(),
                Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
        };
        assert_eq!(rc, 0, "m={m}: rc={rc}");
        gpu.sync();
        let mut o = vec![0f32; MX * Q4MO_H];
        out.copy_to_host(&mut o).expect("d2h");
        let mut id = vec![0i32; MX * Q4MO_K];
        idx.copy_to_host(&mut id).expect("d2h");
        near_ties += q4mo_check_rows("IQ4-ROWS", m, &xh, &o, &id, &rf, &mut worst);
        println!("IQ4-ROWS-ORACLE m={m}: cos_min={:.7} rel_max={:.3e}", worst.0, worst.1);
        if m == 3 {
            out_m3 = o[..3 * Q4MO_H].to_vec();
            xh_m3 = xh.clone();
        }
    }
    // Offload pair at m = 3 over C-PTR records ([gate IQ4_XS][up IQ4_XS][down Q5_K SOA]): bit-equal to the rows kernel.
    let m = 3usize;
    let x = gpu.alloc::<f32>(xh_m3.len()).expect("alloc");
    x.copy_from_host(&xh_m3).expect("h2d");
    let rc = unsafe {
        q4::laiath_qwen4moe_moe_iq4xs_route(
            x.as_ptr(), drouter.as_ptr(), h16(&sg[0]), i8p(&sg[1]), h16(&su[0]), i8p(&su[1]), gis.as_ptr(),
            logits.as_mut_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), sha.as_mut_ptr(), ssc.as_mut_ptr(),
            Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
    };
    assert_eq!(rc, 0, "route rc={rc}");
    gpu.sync();
    let mut id = vec![0i32; MX * Q4MO_K];
    idx.copy_to_host(&mut id).expect("d2h");
    const NB: usize = 4096;
    let rec_bytes = IQ4_STRIDE * 2 + NB * 176;
    assert_eq!(rec_bytes, q4::MOE_OFFLOAD_REC_IQ4XS.0 + q4::MOE_OFFLOAD_REC_IQ4XS.1 + q4::MOE_OFFLOAD_REC_IQ4XS.2);
    let mut recs = vec![0u8; m * Q4MO_K * rec_bytes];
    for (t, &e) in id[..m * Q4MO_K].iter().enumerate() {
        let r = &mut recs[t * rec_bytes..(t + 1) * rec_bytes];
        let e = e as usize;
        r[..IQ4_STRIDE].copy_from_slice(&g[e * IQ4_STRIDE..(e + 1) * IQ4_STRIDE]);
        r[IQ4_STRIDE..2 * IQ4_STRIDE].copy_from_slice(&u[e * IQ4_STRIDE..(e + 1) * IQ4_STRIDE]);
        let mut off = 2 * IQ4_STRIDE;
        for (k, sz) in [2usize, 2, 12, 32, 128].into_iter().enumerate() {
            r[off..off + NB * sz].copy_from_slice(&dn[k][e * NB * sz..(e + 1) * NB * sz]);
            off += NB * sz;
        }
        assert_eq!(off, rec_bytes);
    }
    let drec = up8(&recs);
    let ptrs: Vec<u64> = (0..m * Q4MO_K).map(|t| drec.as_ptr() as u64 + (t * rec_bytes) as u64).collect();
    let dptr = gpu.alloc::<u64>(ptrs.len()).expect("alloc");
    dptr.copy_from_host(&ptrs).expect("h2d");
    let rc = unsafe {
        q4::laiath_qwen4moe_moe_iq4xs_experts(
            x.as_ptr(), dptr.as_ptr() as *const *const u8, h16(&sd[0]), i8p(&sd[1]), out.as_mut_ptr(), idx.as_ptr(),
            wgt.as_ptr(), act.as_mut_ptr(), sha.as_ptr(), ssc.as_ptr(),
            Q4MO_H as i32, Q4MO_F as i32, Q4MO_E as i32, Q4MO_K as i32, m as i32)
    };
    assert_eq!(rc, 0, "experts rc={rc}");
    gpu.sync();
    let mut o = vec![0f32; MX * Q4MO_H];
    out.copy_to_host(&mut o).expect("d2h");
    let ndiff = o[..m * Q4MO_H].iter().zip(&out_m3).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(ndiff, 0, "offload route+experts differs from the rows kernel at m=3 on {ndiff} outputs");
    println!("IQ4-ROWS-ORACLE near_ties={near_ties} cos_min={:.7} rel_max={:.3e}; offload pair m=3 bit-equal", worst.0, worst.1);
    println!("*** PASS qwen4moe_moe_iq4xs_rows_host_oracle ***");
}

// ---- KD1 (task 12-13-qwen4-dflash2-ptl, C-IDX8): the PTL iGPU mrow2 indexer group + sparse FA takes m = 1..=8 rows
// in ONE call (sycl/esimd_qwen4moe_idx_attn_mrow2.cpp). Oracle: the AR decode indexer (laiath_qwen4moe_idx_attn_decode)
// called at pos + t on row t, the calls in row order on the same pools. Synthetic data of q4m_ia_common (no model
// file), session 0 of its block tables.
#[path = "q4m_ia_common.rs"]
mod q4m_ia_common_kd1;

/// KD1 U1: every m in 1..=8 at positions covering tail-only rows, a page boundary, the identity -> rank switch at
/// top_g, the rank -> radix switch at n_vis 4096 inside one call, and all-radix rows. Per (pos, m): ONE mrow2 call
/// (shipped schedule; all six schedules at m = 8) against the m AR calls: out rows and the whole index pool bit for
/// bit, the counted submissions equal `idx_mrow2_igpu_submits(pos, top_g, split)` (the same at every m), a second
/// call on its own result gives the same bits and the tickets are reset; m = 0 and m = 9 return -4.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_mrow2_igpu_m8_one_call_matches_ar() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe::{
        idx_attn_decode_scratch, idx_attn_mrow_cap, idx_attn_mrow_ld_s, idx_attn_mrow_scratch,
        laiath_qwen4moe_idx_attn_decode,
    };
    use laiath_kernels::qwen4moe_idx_attn_mrow2::{
        idx_mrow2_igpu_submits, laiath_qwen4moe_idx_attn_mrow2, IDX_MROW2_RPT, IDX_MROW2_SPLIT,
    };
    use q4m_ia_common_kd1 as c;
    let gpu = GpuDevice::init().expect("GPU init");
    // RA-2 gate: the KD1 kernel is the integrated GPU's; any other device runs PR #349's `_dgpu` kernel (5 rows).
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU (KD1 mrow2 m <= 8 is the PTL iGPU kernel)");
        return;
    }
    assert_eq!(idx_attn_mrow_cap(), 8, "iGPU mrow2 row cap");
    const MM: usize = 8;
    let d = c::ia_data();
    let max_ctx = c::NB * c::PAGE;
    let up = |v: &[u16]| -> DeviceBuffer<u16> {
        let b = gpu.alloc::<u16>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let upf = |v: &[f32]| -> DeviceBuffer<f32> {
        let b = gpu.alloc::<f32>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let (iq, ik, kp, vp) = (up(&d.iq), up(&d.ik), up(&d.k), up(&d.v));
    let (qn, kn) = (upf(&d.qn), upf(&d.kn));
    let bt = gpu.alloc::<i32>(c::NB).unwrap();
    bt.copy_from_host(&d.bt[0]).unwrap();
    let (ar_f, ar_u) = idx_attn_decode_scratch(max_ctx);
    let ar_scr = gpu.alloc::<f32>(ar_f).unwrap();
    let ar_ctr = gpu.alloc::<u32>(ar_u).unwrap();
    ar_ctr.copy_from_host(&vec![0u32; ar_u]).unwrap();
    let (mr_f, mr_u) = idx_attn_mrow_scratch(max_ctx);
    let ld_s = idx_attn_mrow_ld_s(max_ctx);
    let mr_scr = gpu.alloc::<f32>(mr_f).unwrap();
    let mr_ctr = gpu.alloc::<u32>(mr_u).unwrap();
    mr_ctr.copy_from_host(&vec![0u32; mr_u]).unwrap();
    let row = c::NH * c::HD;
    let out_a = gpu.alloc::<f32>(MM * row).unwrap();
    let out_b = gpu.alloc::<f32>(MM * row).unwrap();
    let d2h_u16 = |b: &DeviceBuffer<u16>| -> Vec<u16> {
        let mut h = vec![0u16; b.len()];
        b.copy_to_host(&mut h).unwrap();
        h
    };
    let d2h_f32 = |b: &DeviceBuffer<f32>, n: usize| -> Vec<f32> {
        let mut h = vec![0f32; b.len()];
        b.copy_to_host(&mut h).unwrap();
        h.truncate(n);
        h
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mrow2 = |m: usize, x: &DeviceBuffer<f32>, fq: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>, pos: usize,
                 rpt: i32, split: i32| unsafe {
        laiath_qwen4moe_idx_attn_mrow2(
            m as i32, x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool.as_mut_ptr(), bt.as_ptr(),
            0, c::NB as i32, c::PAGE as i32, fq.as_ptr(), kp.as_ptr(), vp.as_ptr(), c::KVS as i32,
            c::POOL_ROWS as i32, pos as i32, c::TOP_G as i32, c::NH as i32, c::NKV as i32, c::HIDDEN as i32,
            c::NROT, c::FREQ, c::EPS, c::SCALE, out_b.as_mut_ptr(), mr_scr.as_mut_ptr(), ld_s as i32,
            mr_ctr.as_mut_ptr(), rpt, split)
    };
    const SCHEDULES: &[(i32, i32)] = &[(2, 1), (2, 0), (4, 1), (4, 0), (8, 1), (8, 0)];
    // 0: tail cells only (n_vis 0..2); 61: page boundary 63 | 64; 2045: n_vis 511..513 (identity -> rank at top_g);
    // 16380: n_vis 4095..4097 (rank -> radix at m = 8; the radix launch runs for every m by the window rule);
    // max_ctx - 8: all radix, the last 8 positions of the table.
    let positions: &[usize] = &[0, 61, 509, 2045, 4090, 16380, max_ctx - MM];
    let mut n = 0usize;
    for (pi, &pos) in positions.iter().enumerate() {
        let (xh, fh) = c::ia_rows(0x4D31 + pi, MM);
        let (x, fq) = (upf(&xh), upf(&fh));
        // AR oracle: 8 calls in row order on one pool; the pool after t + 1 calls is the reference of m = t + 1.
        let pool_a = up(&d.idx);
        let mut snaps: Vec<Vec<u16>> = Vec::with_capacity(MM);
        for t in 0..MM {
            let rc = unsafe {
                laiath_qwen4moe_idx_attn_decode(
                    x.as_ptr().add(t * c::HIDDEN), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(),
                    pool_a.as_mut_ptr(), bt.as_ptr(), 0, c::NB as i32, c::PAGE as i32, fq.as_ptr().add(t * row),
                    kp.as_ptr(), vp.as_ptr(), c::KVS as i32, c::POOL_ROWS as i32, (pos + t) as i32, c::TOP_G as i32,
                    c::NH as i32, c::NKV as i32, c::HIDDEN as i32, c::NROT, c::FREQ, c::EPS, c::SCALE,
                    out_a.as_mut_ptr().add(t * row), ar_scr.as_mut_ptr(), ar_ctr.as_mut_ptr())
            };
            assert_eq!(rc, 0, "AR call pos {}", pos + t);
            gpu.sync();
            snaps.push(d2h_u16(&pool_a));
        }
        let oa = d2h_f32(&out_a, MM * row);
        assert!(oa.iter().all(|v| v.is_finite()) && oa.iter().any(|v| *v != 0.0), "pos {pos}: AR out degenerate");
        assert!(snaps[MM - 1] != d.idx, "pos {pos}: AR wrote no index-pool row");
        for m in 1..=MM {
            let scheds: Vec<(i32, i32)> =
                if m == MM { SCHEDULES.to_vec() } else { vec![(IDX_MROW2_RPT, IDX_MROW2_SPLIT)] };
            for (rpt, split) in scheds {
                let pool_b = up(&d.idx);
                let s0 = laiath_kernels::submit_count();
                let rc = mrow2(m, &x, &fq, &pool_b, pos, rpt, split);
                let subs = laiath_kernels::submit_count() - s0;
                assert_eq!(rc, 0, "mrow2 pos {pos} m {m} rpt {rpt} split {split}");
                gpu.sync();
                let ob = d2h_f32(&out_b, m * row);
                let pb = d2h_u16(&pool_b);
                let out_diff = bits(&oa[..m * row]).iter().zip(bits(&ob)).filter(|(a, b)| **a != *b).count();
                let pool_diff = snaps[m - 1].iter().zip(&pb).filter(|(a, b)| a != b).count();
                let want = idx_mrow2_igpu_submits(pos, c::TOP_G, split);
                println!("Q4M-IDX-MROW2-IGPU pos={pos} m={m} rpt={rpt} split={split} calls=1 submits={subs} \
                          submits_want={want} out_bitdiff={out_diff} pool_bitdiff={pool_diff}");
                assert_eq!(out_diff, 0, "pos {pos} m {m} rpt {rpt} split {split}: out differs from AR");
                assert_eq!(pool_diff, 0, "pos {pos} m {m} rpt {rpt} split {split}: index pool differs from AR");
                assert_eq!(subs, want, "pos {pos} m {m} split {split}: submit count is not the fixed count");
                // Second call on its own result (run to run inside the process): same bits, tickets reset.
                assert_eq!(mrow2(m, &x, &fq, &pool_b, pos, rpt, split), 0);
                gpu.sync();
                assert_eq!(bits(&ob), bits(&d2h_f32(&out_b, m * row)), "pos {pos} m {m}: second call out differs");
                assert!(pb == d2h_u16(&pool_b), "pos {pos} m {m}: second call pool differs");
                let mut ctr = vec![1u32; mr_u];
                mr_ctr.copy_to_host(&mut ctr).unwrap();
                assert!(ctr.iter().all(|&v| v == 0), "pos {pos} m {m}: tickets not reset");
                n += 1;
            }
        }
    }
    // Cap: m = 0 and m = 9 launch nothing.
    let pool_c = up(&d.idx);
    let (xh, fh) = c::ia_rows(0x4D39, MM + 1);
    let (x9, f9) = (upf(&xh), upf(&fh));
    for m in [0usize, MM + 1] {
        let s0 = laiath_kernels::submit_count();
        assert_eq!(mrow2(m, &x9, &f9, &pool_c, 100, IDX_MROW2_RPT, IDX_MROW2_SPLIT), -4, "m {m} must be refused");
        assert_eq!(laiath_kernels::submit_count(), s0, "m {m}: refused call submitted work");
    }
    println!("*** PASS q4m_idx_mrow2_igpu_m8_one_call_matches_ar ({n} one-call runs, m 1..=8, bit-exact vs AR) ***");
}

// ===========================================================================
// Task 12-13 KD4 (R18, RC28 of sycl/esimd_qwen4moe_hc_mix_mrow.cpp): the iGPU one-pass hc mix, m = 1..8.
// ===========================================================================

/// fp16 bits of 2^-e * (1 + k / 1024) (exact, e in 1..=14, k < 1024).
fn q4m_hcm_f16(e: u32, k: u32) -> u16 {
    (((15 - e) << 10) | k) as u16
}

/// KD4 U1: on the integrated GPU, `laiath_qwen4moe_hc_mix_mrow_q8` at every m in 1..=8 (one pass over the weights for
/// m = 2..8, `launch_o`) against m single-row `laiath_qwen4moe_hc_mix_decode_q8` calls on synthetic Q8_0 SOA hc weights:
/// mixed, res and inj_out of every row BIT-IDENTICAL, modes NORM_ONLY / COMBINE / INIT, with and without inject, then
/// the interleaved order m 8, 1, 5, 8, 2, 8 (grid-barrier counter reuse across grid sizes). The submit-site count of
/// one m-row call is the same at every m in 2..8 and is 1 or 2 (no device row loop). Off the iGPU: SKIP.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_hc_mrow_igpu_m8_onepass_bitwise() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::hc_mix::{HC_MODE_COMBINE, HC_MODE_INIT, HC_MODE_NORM_ONLY};
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_hc_mix_decode_q8, laiath_qwen4moe_hc_mix_mrow_q8, HC_MIX_DECODE_SCRATCH};
    const HC: usize = 4;
    const HIDDEN: usize = 2048;
    const LR: usize = 256;
    const WIDE: usize = HC * HIDDEN;
    const MX: usize = 8;
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU (q4m_igpu_batch_kernels() == false; the m-row entry runs the dGPU copy)");
        return;
    }
    let mut rng = Df2Rng(0x4B44_3400_0001);
    let mut q8 = |rows: usize, cols: usize, e0: u32| -> (Vec<u16>, Vec<i8>) {
        let d = (0..rows * cols / 32)
            .map(|_| q4m_hcm_f16(e0 + (rng.next_u64() % 3) as u32, (rng.next_u64() % 1024) as u32))
            .collect();
        let q = (0..rows * cols).map(|_| ((rng.next_u64() % 255) as i32 - 127) as i8).collect();
        (d, q)
    };
    let (wdd, wdq) = q8(LR, WIDE, 10);
    let (wud, wuq) = q8(WIDE, LR, 8);
    let (wid, wiq) = q8(HC, WIDE, 10);
    let mut rng = Df2Rng(0x4B44_3400_0002);
    let mut vf = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| rng.unit() * s).collect() };
    let gamma_h: Vec<f32> = vf(WIDE, 0.5).iter().map(|x| 1.0 + x).collect();
    fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }
    let rd = |b: &DeviceBuffer<f32>, n: usize| {
        let mut v = vec![0f32; b.len()];
        b.copy_to_host(&mut v).expect("d2h");
        v.truncate(n);
        v
    };
    let (d_wdd, d_wdq, d_wud, d_wuq) = (up(&gpu, &wdd), up(&gpu, &wdq), up(&gpu, &wud), up(&gpu, &wuq));
    let (d_wid, d_wiq) = (up(&gpu, &wid), up(&gpu, &wiq));
    let gamma = up(&gpu, &gamma_h);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mut submits: Vec<(usize, u64)> = Vec::new();
    let mut n_case = 0usize;
    let mut order: Vec<usize> = (1..=MX).collect();
    order.extend([8usize, 1, 5, 8, 2, 8]);
    for mode in [HC_MODE_NORM_ONLY, HC_MODE_COMBINE, HC_MODE_INIT] {
        for inject in [false, true] {
            for (ci, &m) in order.iter().enumerate() {
                let res_h = vf(MX * WIDE, 2.0);
                let bo_h = vf(MX * HIDDEN, 1.0);
                let ip_h = vf(MX * HC, 2.0);
                let (ra, rb) = (up(&gpu, &res_h), up(&gpu, &res_h));
                let bo = up(&gpu, &bo_h);
                let ip = up(&gpu, &ip_h);
                let (ma, mb) = (up(&gpu, &vec![0f32; MX * HIDDEN]), up(&gpu, &vec![0f32; MX * HIDDEN]));
                let (ia, ib) = (up(&gpu, &vec![0f32; MX * HC]), up(&gpu, &vec![0f32; MX * HC]));
                let sca = up(&gpu, &vec![0f32; HC_MIX_DECODE_SCRATCH]);
                let scb = up(&gpu, &vec![0f32; MX * LR]);
                let bo_p = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { bo.as_ptr() };
                let ip_p = if mode == HC_MODE_COMBINE { ip.as_ptr() } else { std::ptr::null() };
                let (wid_p, wiq_p) =
                    if inject { (d_wid.as_ptr(), d_wiq.as_ptr()) } else { (std::ptr::null(), std::ptr::null()) };
                for t in 0..m {
                    let rc = unsafe {
                        laiath_qwen4moe_hc_mix_decode_q8(
                            mode, ra.as_mut_ptr().add(t * WIDE), if bo_p.is_null() { bo_p } else { bo_p.add(t * HIDDEN) },
                            if ip_p.is_null() { ip_p } else { ip_p.add(t * HC) }, gamma.as_ptr(), wid_p, wiq_p,
                            d_wdd.as_ptr(), d_wdq.as_ptr(), d_wud.as_ptr(), d_wuq.as_ptr(), sca.as_mut_ptr(),
                            ma.as_mut_ptr().add(t * HIDDEN),
                            if inject { ia.as_mut_ptr().add(t * HC) } else { std::ptr::null_mut() },
                            HC as i32, HIDDEN as i32, LR as i32, 1e-6)
                    };
                    assert_eq!(rc, 0, "decode_q8 row {t} rc={rc}");
                }
                gpu.sync();
                let s0 = laiath_kernels::submit_count();
                let rc = unsafe {
                    laiath_qwen4moe_hc_mix_mrow_q8(
                        mode, m as i32, rb.as_mut_ptr(), bo_p, ip_p, gamma.as_ptr(), wid_p, wiq_p, d_wdd.as_ptr(),
                        d_wdq.as_ptr(), d_wud.as_ptr(), d_wuq.as_ptr(), scb.as_mut_ptr(), mb.as_mut_ptr(),
                        if inject { ib.as_mut_ptr() } else { std::ptr::null_mut() },
                        HC as i32, HIDDEN as i32, LR as i32, 1e-6)
                };
                let ds = laiath_kernels::submit_count() - s0;
                assert_eq!(rc, 0, "mrow m={m} mode={mode} inject={inject} rc={rc}");
                gpu.sync();
                let tag = format!("m={m} mode={mode} inject={inject} case={ci}");
                let (xa, xb) = (rd(&ma, m * HIDDEN), rd(&mb, m * HIDDEN));
                assert!(xa.iter().all(|v| v.is_finite()), "{tag}: non-finite AR mixed");
                if m >= 2 {
                    assert!(xa[..HIDDEN] != xa[HIDDEN..2 * HIDDEN], "{tag}: rows 0 and 1 equal, row control vacuous");
                }
                let row_diff = |a: &[f32], b: &[f32], w: usize| -> Vec<usize> {
                    (0..m)
                        .map(|r| a[r * w..(r + 1) * w].iter().zip(&b[r * w..(r + 1) * w]).filter(|(p, q)| p.to_bits() != q.to_bits()).count())
                        .collect()
                };
                let (sa, sb) = (rd(&ra, m * WIDE), rd(&rb, m * WIDE));
                let eq_mixed = bits(&xa) == bits(&xb);
                let eq_res = bits(&sa) == bits(&sb);
                let mut eq_inj = true;
                if inject {
                    let (ja, jb) = (rd(&ia, m * HC), rd(&ib, m * HC));
                    eq_inj = bits(&ja) == bits(&jb);
                    if !eq_inj {
                        println!("{tag}: inj_out AR {ja:?} vs m-row {jb:?}");
                    }
                }
                if !(eq_mixed && eq_res && eq_inj) {
                    println!("{tag}: per-row bitdiff mixed {:?} res {:?}", row_diff(&xa, &xb, HIDDEN), row_diff(&sa, &sb, WIDE));
                }
                assert!(eq_mixed && eq_res && eq_inj, "{tag}: m-row output not bit-identical to the per-row AR mix");
                if (2..=MX).contains(&m) {
                    if ci < MX {
                        println!("[hc-mrow-igpu] m={m} equal=1 submits={ds} mode={mode} inject={inject}");
                    }
                    submits.push((m, ds));
                }
                n_case += 1;
            }
        }
    }
    let s2 = submits[0].1;
    for &(m, s) in &submits {
        assert_eq!(s, s2, "submit-site count per call differs at m={m}: {s} vs {s2} at m=2 (a device row loop)");
    }
    assert!(s2 == 1 || s2 == 2, "submit-site count per call {s2} not in {{1, 2}}");
    println!("[hc-mrow-igpu] cases={n_case} submits_m2_8={s2} (flat over m = 2..8)");
    println!("*** PASS q4m_hc_mrow_igpu_m8_onepass_bitwise ***");
}

// ===========================================================================
// FIX6 (task 12-13-qwen4-dflash2-ptl, RC28 R19): every exported entry of the changed SYCL files is exercised. Each
// `_dgpu` copy (the B70 kernels, PR #349's files verbatim: sycl/dgpu_esimd_qwen4moe_idx_attn_mrow2.cpp,
// sycl/dgpu_esimd_qwen4moe_gdn_core1_rows.cpp, sycl/dgpu_ple_mix.cpp) runs on the PTL iGPU next to its twin of the
// iGPU file on the same inputs (fresh copies of every in/out buffer per call) and must give the same output bits at
// every shape both accept; each `_sess` entry of the iGPU files runs against its `_sess_dgpu` twin on one 2-session
// call. Both sides are called through the raw C symbols (test-local extern block below; the crate's `raw_dgpu`
// modules are private). Each comparison is preceded by a positive control (one twin element flipped in its lowest bit
// must count as exactly one difference). iGPU only: off an integrated GPU each test prints `SKIP: not an integrated
// GPU`.
// ===========================================================================

mod q4m_dgpu_twin_ffi {
    pub type IdxMrow2Fn = unsafe extern "C" fn(
        i32, *const f32, *const u16, *const u16, *const f32, *const f32, *mut u16, *const i32, i32, i32, i32,
        *const f32, *const u16, *const u16, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32, *mut f32,
        *mut f32, i32, *mut u32, i32, i32) -> i32;
    pub type IdxSessFn = unsafe extern "C" fn(
        i32, *const f32, *const u16, *const u16, *const f32, *const f32, *mut u16, *const *const i32, *const i32,
        *const i32, *const i32, *const i32, i32, i32, i32, *const f32, *const u16, *const u16, i32, i32, i32, i32,
        i32, i32, i32, f32, f32, f32, *mut f32, *mut f32, i32, *mut u32, i32, i32) -> i32;
    pub type GdnRowsFn = unsafe extern "C" fn(
        *const f32, *const f32, *const f32, *const f32, *const *const f32, *const *mut f32, *const *const f32,
        *const *mut f32, *const f32, *const f32, *const f32, *const f32, *const u16, *const i8, *mut f32, *mut f32,
        *mut f32, i32, i32, i32, i32, i32) -> i32;
    pub type GdnLazyFn = unsafe extern "C" fn(
        *const f32, *const f32, *const f32, *const f32, *const *const f32, *const *mut f32, *mut f32, *mut f32,
        *const f32, *mut f32, i32, i32, i32, *const f32, *const f32, *const f32, *const f32, *const u16, *const i8,
        *mut f32, *mut f32, *mut f32, i32, i32, i32, i32, i32) -> i32;
    pub type GdnSessFn = unsafe extern "C" fn(
        *const f32, *const f32, *const f32, *const f32, *const *const f32, *const *mut f32, *const *mut f32,
        *const *mut f32, *const *const f32, *const *mut f32, *const i32, *const i32, *const i32, *const i32, i32,
        *const f32, *const f32, *const f32, *const f32, *const u16, *const i8, *mut f32, *mut f32, *mut f32, i32,
        i32, i32, i32, i32) -> i32;
    pub type PleMixFn = unsafe extern "C" fn(
        *mut f32, *const f32, *mut f32, *const f32, *const f32, *const f32, *const u16, *mut f32, *mut f32, i32, i32,
        i32, i32, i32, f32) -> i32;
    pub type PleRowsFn = unsafe extern "C" fn(
        *mut f32, *const f32, *mut f32, *const f32, *const f32, *const f32, *const u16, *const u64, *const u64,
        *mut f32, i32, i32, i32, i32, i32, i32, f32) -> i32;
    pub type PleSnapFn = unsafe extern "C" fn(
        *mut f32, *const f32, *mut f32, *const f32, *const f32, *const f32, *const u16, *mut f32, *mut f32, i32, i32,
        i32, i32, i32, f32, *const *mut f32, i32) -> i32;
    pub type PleSessFn = unsafe extern "C" fn(
        *mut f32, *const f32, *mut f32, *const f32, *const f32, *const f32, *const u16, *const *const f32,
        *const *mut f32, *mut f32, i32, i32, i32, i32, i32, f32) -> i32;

    unsafe extern "C" {
        // ---- sycl/esimd_qwen4moe_idx_attn_mrow2.cpp (iGPU) / sycl/dgpu_esimd_qwen4moe_idx_attn_mrow2.cpp (B70)
        pub fn laiath_qwen4moe_idx_attn_mrow2(
            m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32;
        #[link_name = "laiath_qwen4moe_idx_attn_mrow2_dgpu"]
        pub fn idx_attn_mrow2_dgpu(
            m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32;
        pub fn laiath_qwen4moe_idx_attn_mrow2_sess(
            rows: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_tables: *const *const i32, n_blocks: *const i32, row_sess: *const i32,
            row_pos: *const i32, sess_row0: *const i32, n_sess: i32, fa_rank: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32, scale: f32,
            out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32;
        #[link_name = "laiath_qwen4moe_idx_attn_mrow2_sess_dgpu"]
        pub fn idx_attn_mrow2_sess_dgpu(
            rows: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_tables: *const *const i32, n_blocks: *const i32, row_sess: *const i32,
            row_pos: *const i32, sess_row0: *const i32, n_sess: i32, fa_rank: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32, scale: f32,
            out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32;

        // ---- sycl/esimd_qwen4moe_gdn_core1_rows.cpp (iGPU) / sycl/dgpu_esimd_qwen4moe_gdn_core1_rows.cpp (B70)
        pub fn laiath_qwen4moe_gdn_core1_rows(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_in: *const *const f32, state_out: *const *mut f32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        #[link_name = "laiath_qwen4moe_gdn_core1_rows_dgpu"]
        pub fn gdn_core1_rows_dgpu(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_in: *const *const f32, state_out: *const *mut f32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        pub fn laiath_qwen4moe_gdn_core1_rows_lazy(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *mut f32, state_final: *mut f32, log_rd: *const f32, log_wr: *mut f32,
            n_rep: i32, log_off: i32, write_base: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        #[link_name = "laiath_qwen4moe_gdn_core1_rows_lazy_dgpu"]
        pub fn gdn_core1_rows_lazy_dgpu(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *mut f32, state_final: *mut f32, log_rd: *const f32, log_wr: *mut f32,
            n_rep: i32, log_off: i32, write_base: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        pub fn laiath_qwen4moe_gdn_core1_rows_lazy_sess(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *const *mut f32, state_final: *const *mut f32,
            log_rd: *const *const f32, log_wr: *const *mut f32,
            n_rep: *const i32, log_off: *const i32, write_base: *const i32, sess_row0: *const i32, n_sess: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            rows: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        #[link_name = "laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu"]
        pub fn gdn_core1_rows_lazy_sess_dgpu(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *const *mut f32, state_final: *const *mut f32,
            log_rd: *const *const f32, log_wr: *const *mut f32,
            n_rep: *const i32, log_off: *const i32, write_base: *const i32, sess_row0: *const i32, n_sess: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            rows: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;

        // ---- sycl/ple_mix.cpp (iGPU) / sycl/dgpu_ple_mix.cpp (B70)
        pub fn laiath_ple_mix_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        #[link_name = "laiath_ple_mix_f32_dgpu"]
        pub fn ple_mix_f32_dgpu(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        pub fn laiath_ple_mix_f32_tb(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        #[link_name = "laiath_ple_mix_f32_tb_dgpu"]
        pub fn ple_mix_f32_tb_dgpu(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        pub fn laiath_q4m_ple_mix_rows_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, sess_state: *const u64, snap_state: *const u64, gate_scratch: *mut f32,
            n_sess: i32, m: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        #[link_name = "laiath_q4m_ple_mix_rows_f32_dgpu"]
        pub fn q4m_ple_mix_rows_f32_dgpu(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, sess_state: *const u64, snap_state: *const u64, gate_scratch: *mut f32,
            n_sess: i32, m: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        pub fn laiath_ple_mix_rows_snap_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
            snap: *const *mut f32, n_snap: i32) -> i32;
        #[link_name = "laiath_ple_mix_rows_snap_f32_dgpu"]
        pub fn ple_mix_rows_snap_f32_dgpu(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_state: *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32,
            snap: *const *mut f32, n_snap: i32) -> i32;
        pub fn laiath_ple_mix_rows_snap_sess_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_in: *const *const f32, conv_out: *const *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        #[link_name = "laiath_ple_mix_rows_snap_sess_f32_dgpu"]
        pub fn ple_mix_rows_snap_sess_f32_dgpu(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, conv_in: *const *const f32, conv_out: *const *mut f32, gate_scratch: *mut f32,
            n_tokens: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
    }
}

/// FIX6: f32 elements whose bit patterns differ (`to_bits`, so NaN payloads and -0.0 count).
fn q4m_twin_ndiff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "twin output lengths");
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn q4m_twin_ndiff_u16(a: &[u16], b: &[u16]) -> usize {
    assert_eq!(a.len(), b.len(), "twin output lengths");
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// FIX6: the iGPU-file entry's output equals its `_dgpu` twin's, bit for bit.
fn q4m_twin_eq(what: &str, igpu: &[f32], dgpu: &[f32]) {
    let n = q4m_twin_ndiff(igpu, dgpu);
    if n != 0 {
        let i = igpu.iter().zip(dgpu).position(|(x, y)| x.to_bits() != y.to_bits()).unwrap();
        panic!("{what}: {n} of {} elements differ between the iGPU entry and its _dgpu twin, first at {i}: \
                igpu {:e} ({:08x}) dgpu {:e} ({:08x})",
               igpu.len(), igpu[i], igpu[i].to_bits(), dgpu[i], dgpu[i].to_bits());
    }
}

fn q4m_twin_eq_u16(what: &str, igpu: &[u16], dgpu: &[u16]) {
    let n = q4m_twin_ndiff_u16(igpu, dgpu);
    if n != 0 {
        let i = igpu.iter().zip(dgpu).position(|(x, y)| x != y).unwrap();
        panic!("{what}: {n} of {} u16 differ between the iGPU entry and its _dgpu twin, first at {i}: \
                igpu {:04x} dgpu {:04x}", igpu.len(), igpu[i], dgpu[i]);
    }
}

/// FIX6 positive control: the twin side with one element flipped in its lowest bit must count as exactly one more
/// difference (so the bitwise comparison of an equal pair is not vacuous).
fn q4m_twin_control(what: &str, igpu: &[f32], dgpu: &[f32]) {
    assert!(!dgpu.is_empty(), "{what}: positive control on an empty output");
    let base = q4m_twin_ndiff(igpu, dgpu);
    let mut p = dgpu.to_vec();
    let k = p.len() / 2;
    p[k] = f32::from_bits(p[k].to_bits() ^ 1);
    assert_eq!(q4m_twin_ndiff(igpu, &p), base + 1, "{what}: positive control: a perturbed twin element was not seen");
}

fn q4m_twin_control_u16(what: &str, igpu: &[u16], dgpu: &[u16]) {
    assert!(!dgpu.is_empty(), "{what}: positive control on an empty output");
    let base = q4m_twin_ndiff_u16(igpu, dgpu);
    let mut p = dgpu.to_vec();
    let k = p.len() / 2;
    p[k] ^= 1;
    assert_eq!(q4m_twin_ndiff_u16(igpu, &p), base + 1, "{what}: positive control: a perturbed twin element was not seen");
}

/// FIX6: every labelled output of one call pair bitwise equal, after the positive control on the first output.
fn q4m_twin_eq_all(tag: &str, igpu: &[(String, Vec<f32>)], dgpu: &[(String, Vec<f32>)]) {
    assert_eq!(igpu.len(), dgpu.len(), "{tag}: output count");
    q4m_twin_control(&format!("{tag} {}", igpu[0].0), &igpu[0].1, &dgpu[0].1);
    for ((n, a), (nd, b)) in igpu.iter().zip(dgpu) {
        assert_eq!(n, nd, "{tag}: output order");
        q4m_twin_eq(&format!("{tag} {n}"), a, b);
    }
}

/// Elements of `got` outside the K2R verify tolerance of `want`: |d| <= 5e-5 + 1e-5 |want|, the bound of
/// q4m_snap_common::assert_k2r_tol (the `_dgpu` GDN K2 defaults to K2R, which is tolerance-matched to the AR ssm_out,
/// not bitwise: sycl/dgpu_esimd_qwen4moe_gdn_core1_rows.cpp, the K2R comments). NaN / Inf count as outside.
fn q4m_twin_k2r_nout(want: &[f32], got: &[f32]) -> usize {
    assert_eq!(want.len(), got.len(), "twin output lengths");
    want.iter()
        .zip(got)
        .filter(|(w, g)| {
            let d = (**g - **w).abs();
            !d.is_finite() || d > 5e-5 + 1e-5 * w.abs()
        })
        .count()
}

/// GDN core twin pair: the ssm_out matvec outputs ("out", "launch A out") within the K2R tolerance, every other
/// output (states, conv_out, log rows) bitwise. Positive controls: an out element moved beyond the tolerance is
/// counted, and the bitwise control runs on the first bitwise output.
fn q4m_twin_eq_gdn(tag: &str, igpu: &[(String, Vec<f32>)], dgpu: &[(String, Vec<f32>)]) {
    assert_eq!(igpu.len(), dgpu.len(), "{tag}: output count");
    let mut bit_controlled = false;
    for ((n, a), (nd, b)) in igpu.iter().zip(dgpu) {
        assert_eq!(n, nd, "{tag}: output order");
        let what = format!("{tag} {n}");
        if n == "out" || n == "launch A out" {
            let bad = q4m_twin_k2r_nout(a, b);
            assert_eq!(bad, 0, "{what}: {bad} of {} elements outside the K2R tolerance between the iGPU entry and \
                                its _dgpu twin", a.len());
            let mut p = b.clone();
            let k = p.len() / 2;
            p[k] = a[k] + 2.0 * (5e-5 + 1e-5 * a[k].abs());
            assert_eq!(q4m_twin_k2r_nout(a, &p), 1, "{what}: positive control: a perturbation beyond the tolerance \
                                                    was not seen");
        } else {
            if !bit_controlled {
                q4m_twin_control(&what, a, b);
                bit_controlled = true;
            }
            q4m_twin_eq(&what, a, b);
        }
    }
    assert!(bit_controlled, "{tag}: no bitwise output compared");
}

/// FIX6 non-vacuity: every element written (no NaN sentinel left) and not all zero.
fn q4m_twin_live(what: &str, v: &[f32]) {
    assert!(!v.is_empty() && v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0),
            "{what}: output not written (sentinel / non-finite) or all zero");
}

fn q4m_twin_line(entry: &str, twin: &str, shapes: usize) {
    println!("[dgpu-twin] entry={entry} twin={twin} shapes={shapes} equal=1");
}

/// A pinned host table (the `_sess` entries read it on the host for their checks and in the kernel).
fn q4m_twin_tab<T: Copy>(v: &[T]) -> laiath_kernels::gpu::HostBuffer {
    let bytes = std::mem::size_of_val(v).max(8);
    let h = laiath_kernels::gpu::HostBuffer::new(bytes).expect("pinned alloc");
    // SAFETY: the buffer holds `bytes` >= size_of_val(v) bytes; T is plain data.
    unsafe { h.write(0, std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))) };
    h
}

/// FIX6 U13: `laiath_qwen4moe_idx_attn_mrow2` vs `laiath_qwen4moe_idx_attn_mrow2_dgpu` at m 1..=5 (the B70 copy's
/// cap) on six positions (tail cells only, a page boundary, identity -> rank at top_g, rank, rank -> radix, the last
/// positions of the table): out rows and the whole index pool bitwise equal; then
/// `laiath_qwen4moe_idx_attn_mrow2_sess` vs `laiath_qwen4moe_idx_attn_mrow2_sess_dgpu` on one call of 2 sessions
/// (2 rows at 4099 on session 0's pages, 3 rows at 20003 on session 1's, radix path): out and index pool bitwise
/// equal. Synthetic data of q4m_ia_common (no model file), shipped schedule (IDX_MROW2_RPT, IDX_MROW2_SPLIT).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_dgpu_twin_idx_attn_mrow2() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe::{idx_attn_mrow_ld_s, idx_attn_mrow_scratch};
    use laiath_kernels::qwen4moe_batch_attn::{idx_attn_mrow2_sess_ld_s, idx_attn_mrow2_sess_scratch};
    use laiath_kernels::qwen4moe_idx_attn_mrow2::{IDX_MROW2_RPT, IDX_MROW2_SPLIT};
    use q4m_dgpu_twin_ffi as f;
    use q4m_ia_common_kd1 as c;
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU");
        return;
    }
    let d = c::ia_data();
    let max_ctx = c::NB * c::PAGE;
    let row = c::NH * c::HD;
    let (iq, ik, kp, vp) = (snc::up(&gpu, &d.iq), snc::up(&gpu, &d.ik), snc::up(&gpu, &d.k), snc::up(&gpu, &d.v));
    let (qn, kn) = (snc::up(&gpu, &d.qn), snc::up(&gpu, &d.kn));
    let bt: Vec<DeviceBuffer<i32>> = (0..2).map(|s| snc::up(&gpu, &d.bt[s])).collect();

    // ---- solo m-row entry
    let names = ["laiath_qwen4moe_idx_attn_mrow2", "laiath_qwen4moe_idx_attn_mrow2_dgpu"];
    let fns: [f::IdxMrow2Fn; 2] = [f::laiath_qwen4moe_idx_attn_mrow2, f::idx_attn_mrow2_dgpu];
    let (sf, su) = idx_attn_mrow_scratch(max_ctx);
    let ld_s = idx_attn_mrow_ld_s(max_ctx) as i32;
    let solo = |fun: f::IdxMrow2Fn, m: usize, pos: usize, x: &DeviceBuffer<f32>, fq: &DeviceBuffer<f32>| {
        let pool = snc::up(&gpu, &d.idx);
        let out = snc::up(&gpu, &snc::sent(m * row));
        let scr = gpu.alloc::<f32>(sf).expect("alloc scratch");
        let ctr = snc::up(&gpu, &vec![0u32; su]);
        // SAFETY: every pointer is a live device buffer of the size the entry documents (q4m_ia_common layout).
        let rc = unsafe {
            fun(m as i32, x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool.as_mut_ptr(),
                bt[0].as_ptr(), 0, c::NB as i32, c::PAGE as i32, fq.as_ptr(), kp.as_ptr(), vp.as_ptr(),
                c::KVS as i32, c::POOL_ROWS as i32, pos as i32, c::TOP_G as i32, c::NH as i32, c::NKV as i32,
                c::HIDDEN as i32, c::NROT, c::FREQ, c::EPS, c::SCALE, out.as_mut_ptr(), scr.as_mut_ptr(), ld_s,
                ctr.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT)
        };
        gpu.sync();
        (rc, snc::dn(&out, m * row), snc::dn(&pool, d.idx.len()))
    };
    let positions = [0usize, 61, 2045, 4090, 16380, max_ctx - 5];
    let (mut shapes, mut pool_written) = (0usize, false);
    for (pi, &pos) in positions.iter().enumerate() {
        let (xh, fh) = c::ia_rows(0xF600 + pi, 5);
        let (x, fq) = (snc::up(&gpu, &xh), snc::up(&gpu, &fh));
        for m in 1..=5usize {
            let tag = format!("mrow2 pos={pos} m={m}");
            let (rci, oi, pli) = solo(fns[0], m, pos, &x, &fq);
            let (rcd, od, pld) = solo(fns[1], m, pos, &x, &fq);
            assert_eq!((rci, rcd), (0, 0), "{tag}: rc (igpu, dgpu)");
            q4m_twin_live(&format!("{tag} igpu out"), &oi);
            pool_written |= pli != d.idx;
            q4m_twin_control(&format!("{tag} out"), &oi, &od);
            q4m_twin_eq(&format!("{tag} out"), &oi, &od);
            if shapes == 0 {
                q4m_twin_control_u16(&format!("{tag} index pool"), &pli, &pld);
            }
            q4m_twin_eq_u16(&format!("{tag} index pool"), &pli, &pld);
            shapes += 1;
        }
    }
    assert!(pool_written, "mrow2: no call wrote an index-pool row (vacuous pool comparison)");
    assert_eq!(shapes, 30, "mrow2 shapes");
    q4m_twin_line(names[0], names[1], shapes);

    // ---- `_sess` entry: one call of 2 sessions
    let names = ["laiath_qwen4moe_idx_attn_mrow2_sess", "laiath_qwen4moe_idx_attn_mrow2_sess_dgpu"];
    let fns: [f::IdxSessFn; 2] = [f::laiath_qwen4moe_idx_attn_mrow2_sess, f::idx_attn_mrow2_sess_dgpu];
    let spans = [(0usize, 4099usize, 2usize), (1, 20003, 3)]; // (session, pos0, rows)
    let (mut row_sess, mut row_pos, mut sess_row0) = (Vec::new(), Vec::new(), vec![0i32]);
    for (k, &(_, pos0, n)) in spans.iter().enumerate() {
        for t in 0..n {
            row_sess.push(k as i32);
            row_pos.push((pos0 + t) as i32);
        }
        sess_row0.push(row_pos.len() as i32);
    }
    let rows = row_pos.len();
    assert!(spans.iter().all(|&(_, p, n)| p + n <= max_ctx), "session rows inside the block tables");
    let bts: Vec<u64> = spans.iter().map(|&(s, _, _)| bt[s].as_ptr() as u64).collect();
    let d_bts = snc::up(&gpu, &bts);
    let d_nbs = snc::up(&gpu, &[c::NB as i32; 2]);
    let (d_rs, d_rp, d_r0) = (snc::up(&gpu, &row_sess), snc::up(&gpu, &row_pos), snc::up(&gpu, &sess_row0));
    let (xh, fh) = c::ia_rows(0xF650, rows);
    let (x, fq) = (snc::up(&gpu, &xh), snc::up(&gpu, &fh));
    let (bf, bu) = idx_attn_mrow2_sess_scratch(max_ctx, rows);
    let sld = idx_attn_mrow2_sess_ld_s(max_ctx) as i32;
    let sess = |fun: f::IdxSessFn| {
        let pool = snc::up(&gpu, &d.idx);
        let out = snc::up(&gpu, &snc::sent(rows * row));
        let scr = gpu.alloc::<f32>(bf).expect("alloc sess scratch");
        let ctr = snc::up(&gpu, &vec![0u32; bu]);
        // SAFETY: device tables of 2 sessions / `rows` rows, every buffer sized as the entry documents.
        let rc = unsafe {
            fun(rows as i32, x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool.as_mut_ptr(),
                d_bts.as_ptr() as *const *const i32, d_nbs.as_ptr(), d_rs.as_ptr(), d_rp.as_ptr(), d_r0.as_ptr(),
                spans.len() as i32, 0, c::PAGE as i32, fq.as_ptr(), kp.as_ptr(), vp.as_ptr(), c::KVS as i32,
                c::POOL_ROWS as i32, c::TOP_G as i32, c::NH as i32, c::NKV as i32, c::HIDDEN as i32, c::NROT,
                c::FREQ, c::EPS, c::SCALE, out.as_mut_ptr(), scr.as_mut_ptr(), sld, ctr.as_mut_ptr(), IDX_MROW2_RPT,
                IDX_MROW2_SPLIT)
        };
        gpu.sync();
        (rc, snc::dn(&out, rows * row), snc::dn(&pool, d.idx.len()))
    };
    let (rci, oi, pli) = sess(fns[0]);
    let (rcd, od, pld) = sess(fns[1]);
    let tag = format!("mrow2_sess n_sess=2 rows={rows}");
    assert_eq!((rci, rcd), (0, 0), "{tag}: rc (igpu, dgpu)");
    q4m_twin_live(&format!("{tag} igpu out"), &oi);
    assert!(pli != d.idx, "{tag}: no index-pool row written (vacuous)");
    q4m_twin_control(&format!("{tag} out"), &oi, &od);
    q4m_twin_eq(&format!("{tag} out"), &oi, &od);
    q4m_twin_control_u16(&format!("{tag} index pool"), &pli, &pld);
    q4m_twin_eq_u16(&format!("{tag} index pool"), &pli, &pld);
    q4m_twin_line(names[0], names[1], 1);
}

/// FIX6 U13: `laiath_qwen4moe_gdn_core1_rows` vs `laiath_qwen4moe_gdn_core1_rows_dgpu` at m 2..=8 (out rows, every
/// state_out[t] and conv_out[t]); `laiath_qwen4moe_gdn_core1_rows_lazy` vs `laiath_qwen4moe_gdn_core1_rows_lazy_dgpu`
/// at m 2..=8, n_rep 0 (state_final, state_base, log rows, out, conv_out) and a replay leg (3 logged rows, then m rows
/// replaying them with write_base: both launches' outputs); `laiath_qwen4moe_gdn_core1_rows_lazy_sess` vs
/// `laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu` on one call of 2 sessions (2 rows, no pending log; 3 rows after 2
/// pending log rows, appended in place). States, conv_out and log rows bitwise equal; the ssm_out rows within the K2R
/// tolerance (q4m_twin_eq_gdn). Synthetic weights (q4m_snap_common::gdn_weights).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_dgpu_twin_gdn_core1_rows() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe::{
        GDN_CORE1_ROWS_M_MAX, GDN_CORE_DECODE_SCRATCH, GDN_CORE_DECODE_SHAPE, GDN_LAZY_LOG_ROW, GDN_LAZY_LOG_ROWS,
    };
    use q4m_dgpu_twin_ffi as f;
    const MM: usize = GDN_CORE1_ROWS_M_MAX;
    const NREP: usize = 3;
    const NR: usize = NREP + MM;
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU");
        return;
    }
    assert_eq!(MM, 8);
    assert_eq!(GDN_CORE_DECODE_SHAPE, (GH_NQK, GH_NV, GH_SK, GH_HID));
    let (sh0, sh1, sh2, sh3) = (GH_NQK as i32, GH_NV as i32, GH_SK as i32, GH_HID as i32);
    let (sb, cb, lr) = (GH_NV * GH_SK * GH_SK, GH_QKV * 3, GDN_LAZY_LOG_ROW);
    let lb = lr * GDN_LAZY_LOG_ROWS;
    let (no, np) = GDN_CORE_DECODE_SCRATCH;
    let w = snc::gdn_weights(&gpu);
    let mut rng = snc::Rng::new(0xF6_6D2C_0001);
    let state0 = rng.vec(sb, 0.08);
    let conv0 = rng.vec(cb, 1.7);
    let (qkv, alpha, beta, gate) =
        (rng.vec(NR * GH_QKV, 1.7), rng.vec(NR * GH_NV, 1.7), rng.vec(NR * GH_NV, 1.7), rng.vec(NR * GH_VD, 1.7));
    let (d_qkv, d_al, d_be, d_ga) =
        (snc::up(&gpu, &qkv), snc::up(&gpu, &alpha), snc::up(&gpu, &beta), snc::up(&gpu, &gate));
    // SAFETY (row pointers): t < NR, inside the NR-row input buffers.
    let rows_at = |t: usize| unsafe {
        [d_qkv.as_ptr().add(t * GH_QKV), d_al.as_ptr().add(t * GH_NV), d_be.as_ptr().add(t * GH_NV),
         d_ga.as_ptr().add(t * GH_VD)]
    };
    let sent = |n: usize| snc::up(&gpu, &snc::sent(n));
    let rd = |b: &DeviceBuffer<f32>, n: usize| snc::dn(b, n);
    let nul = std::ptr::null::<f32>();
    let nulm = std::ptr::null_mut::<f32>();

    // ---- core1: rows 0..m from (state0, conv0), every snapshot.
    let core1 = |fun: f::GdnRowsFn, m: usize| -> Vec<(String, Vec<f32>)> {
        let (s0, c0) = (snc::up(&gpu, &state0), snc::up(&gpu, &conv0));
        let st: Vec<_> = (0..m).map(|_| sent(sb)).collect();
        let cv: Vec<_> = (0..m).map(|_| sent(cb)).collect();
        let (out, os, ps) = (sent(m * GH_HID), sent(MM * no), sent(MM * np));
        let (mut ci, mut co, mut si, mut so) = ([nul; MM], [nulm; MM], [nul; MM], [nulm; MM]);
        for t in 0..m {
            ci[t] = if t == 0 { c0.as_ptr() } else { cv[t - 1].as_ptr() };
            co[t] = cv[t].as_mut_ptr();
            si[t] = if t == 0 { s0.as_ptr() } else { st[t - 1].as_ptr() };
            so[t] = st[t].as_mut_ptr();
        }
        let x = rows_at(0);
        // SAFETY: chained row tables of m live device buffers, weights / scratch sized for MM rows.
        let rc = unsafe {
            fun(x[0], x[1], x[2], x[3], ci.as_ptr(), co.as_ptr(), si.as_ptr(), so.as_ptr(), w.conv_w.as_ptr(),
                w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(),
                out.as_mut_ptr(), os.as_mut_ptr(), ps.as_mut_ptr(), m as i32, sh0, sh1, sh2, sh3)
        };
        assert_eq!(rc, 0, "core1_rows m={m} rc");
        gpu.sync();
        let mut v = vec![("out".to_string(), rd(&out, m * GH_HID))];
        v.extend(st.iter().enumerate().map(|(t, b)| (format!("state_out[{t}]"), rd(b, sb))));
        v.extend(cv.iter().enumerate().map(|(t, b)| (format!("conv_out[{t}]"), rd(b, cb))));
        v
    };

    // ---- lazy: n_rep 0 over rows 0..m, or the replay leg (launch A = rows 0..3 logging into lg[0]; launch B = rows
    // 3..3+m replaying lg[0] rows [0, 3) with write_base, logging into lg[1]).
    let lazy = |fun: f::GdnLazyFn, m: usize, replay: bool| -> Vec<(String, Vec<f32>)> {
        let (base, c0) = (snc::up(&gpu, &state0), snc::up(&gpu, &conv0));
        let (fin, fina) = (sent(sb), sent(sb));
        let lg = [sent(lb), sent(lb)];
        let cv: Vec<_> = (0..MM + NREP).map(|_| sent(cb)).collect();
        let (out, outa, os, ps) = (sent(m * GH_HID), sent(NREP * GH_HID), sent(MM * no), sent(MM * np));
        if replay {
            let (mut ca, mut oa) = ([nul; MM], [nulm; MM]);
            for t in 0..NREP {
                ca[t] = if t == 0 { c0.as_ptr() } else { cv[MM + t - 1].as_ptr() };
                oa[t] = cv[MM + t].as_mut_ptr();
            }
            let x = rows_at(0);
            // SAFETY: as core1; log buffers of GDN_LAZY_LOG_ROWS rows.
            let rc = unsafe {
                fun(x[0], x[1], x[2], x[3], ca.as_ptr(), oa.as_ptr(), base.as_mut_ptr(), fina.as_mut_ptr(), nul,
                    lg[0].as_mut_ptr(), 0, 0, 0, w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(),
                    w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(), outa.as_mut_ptr(), os.as_mut_ptr(),
                    ps.as_mut_ptr(), NREP as i32, sh0, sh1, sh2, sh3)
            };
            assert_eq!(rc, 0, "lazy launch A (3 rows) m={m} rc");
        }
        let (mut cbt, mut ob) = ([nul; MM], [nulm; MM]);
        for t in 0..m {
            cbt[t] = match (t, replay) {
                (0, true) => cv[MM + NREP - 1].as_ptr(),
                (0, false) => c0.as_ptr(),
                _ => cv[t - 1].as_ptr(),
            };
            ob[t] = cv[t].as_mut_ptr();
        }
        let x = rows_at(if replay { NREP } else { 0 });
        let (log_rd, n_rep) = if replay { (lg[0].as_ptr(), NREP as i32) } else { (nul, 0) };
        // SAFETY: as launch A.
        let rc = unsafe {
            fun(x[0], x[1], x[2], x[3], cbt.as_ptr(), ob.as_ptr(), base.as_mut_ptr(), fin.as_mut_ptr(), log_rd,
                lg[1].as_mut_ptr(), n_rep, 0, replay as i32, w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(),
                w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(), out.as_mut_ptr(), os.as_mut_ptr(),
                ps.as_mut_ptr(), m as i32, sh0, sh1, sh2, sh3)
        };
        assert_eq!(rc, 0, "lazy m={m} replay={replay} rc");
        gpu.sync();
        let mut v = vec![
            ("out".to_string(), rd(&out, m * GH_HID)),
            ("state_final".to_string(), rd(&fin, sb)),
            ("state_base".to_string(), rd(&base, sb)),
            ("log rows".to_string(), rd(&lg[1], m * lr)),
        ];
        v.extend((0..m).map(|t| (format!("conv_out[{t}]"), rd(&cv[t], cb))));
        if replay {
            v.push(("launch A out".to_string(), rd(&outa, NREP * GH_HID)));
            v.push(("launch A state_final".to_string(), rd(&fina, sb)));
            v.push(("launch A log rows".to_string(), rd(&lg[0], NREP * lr)));
            v.extend((0..NREP).map(|t| (format!("launch A conv_out[{t}]"), rd(&cv[MM + t], cb))));
        }
        v
    };

    let (mut n_core1, mut n_lazy) = (0usize, 0usize);
    for m in 2..=MM {
        let tag = format!("gdn core1_rows m={m}");
        let (gi, gd) = (core1(f::laiath_qwen4moe_gdn_core1_rows, m), core1(f::gdn_core1_rows_dgpu, m));
        q4m_twin_live(&format!("{tag} igpu out"), &gi[0].1);
        q4m_twin_live(&format!("{tag} igpu state_out[{}]", m - 1), &gi[m].1);
        q4m_twin_eq_gdn(&tag, &gi, &gd);
        n_core1 += 1;
        for replay in [false, true] {
            let tag = format!("gdn core1_rows_lazy m={m} replay={replay}");
            let (li, ld) = (lazy(f::laiath_qwen4moe_gdn_core1_rows_lazy, m, replay),
                            lazy(f::gdn_core1_rows_lazy_dgpu, m, replay));
            q4m_twin_live(&format!("{tag} igpu out"), &li[0].1);
            q4m_twin_live(&format!("{tag} igpu state_final"), &li[1].1);
            q4m_twin_live(&format!("{tag} igpu log rows"), &li[3].1);
            q4m_twin_eq_gdn(&tag, &li, &ld);
            n_lazy += 1;
        }
    }
    assert_eq!((n_core1, n_lazy), (7, 14), "gdn shapes");
    q4m_twin_line("laiath_qwen4moe_gdn_core1_rows", "laiath_qwen4moe_gdn_core1_rows_dgpu", n_core1);
    q4m_twin_line("laiath_qwen4moe_gdn_core1_rows_lazy", "laiath_qwen4moe_gdn_core1_rows_lazy_dgpu", n_lazy);

    // ---- `_sess`: session 0 = 2 rows, no pending log (log_off 0); session 1 = 3 rows after 2 pending log rows,
    // appended in place (log_off 2, no write_base): the KB4 test's append rule (gpu_qwen4moe_batch_gdn_test Case).
    let ns = [2usize, 3];
    let n_rep = [0i32, 2];
    let rows: usize = ns.iter().sum();
    let mut hr = snc::Rng::new(0xF6_6D5E_0002);
    let inits: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..ns.len())
        .map(|_| {
            let base = hr.vec(sb, 0.05);
            let mut log = vec![0f32; lb];
            for r in 0..GDN_LAZY_LOG_ROWS {
                let l = &mut log[r * lr..(r + 1) * lr];
                for v in l[..GH_NQK * GH_SK].iter_mut() {
                    *v = hr.sym(0.15);
                }
                for v in l[GH_NQK * GH_SK..GH_NQK * GH_SK + GH_VD].iter_mut() {
                    *v = hr.sym(1.0);
                }
                for h in 0..GH_NV {
                    l[GH_NQK * GH_SK + GH_VD + 2 * h] = 0.6 + 0.4 * hr.unit();
                    l[GH_NQK * GH_SK + GH_VD + 2 * h + 1] = hr.unit();
                }
            }
            (base, log, hr.vec(cb, 1.0))
        })
        .collect();
    let sess = |fun: f::GdnSessFn| -> Vec<(String, Vec<f32>)> {
        let base: Vec<_> = inits.iter().map(|i| snc::up(&gpu, &i.0)).collect();
        let log: Vec<_> = inits.iter().map(|i| snc::up(&gpu, &i.1)).collect();
        let conv: Vec<_> = inits.iter().map(|i| snc::up(&gpu, &i.2)).collect();
        let fin: Vec<_> = ns.iter().map(|_| sent(sb)).collect();
        let co: Vec<Vec<_>> = ns.iter().map(|&n| (0..n).map(|_| sent(cb)).collect()).collect();
        let (mut ci, mut cot) = (Vec::<u64>::new(), Vec::<u64>::new());
        for (s, &n) in ns.iter().enumerate() {
            for t in 0..n {
                ci.push(if t == 0 { conv[s].as_ptr() as u64 } else { co[s][t - 1].as_ptr() as u64 });
                cot.push(co[s][t].as_ptr() as u64);
            }
        }
        let ptrs = |v: &[DeviceBuffer<f32>]| v.iter().map(|b| b.as_ptr() as u64).collect::<Vec<u64>>();
        let sess_row0 = [0i32, ns[0] as i32, rows as i32];
        let tabs = [
            q4m_twin_tab(&ci), q4m_twin_tab(&cot), q4m_twin_tab(&ptrs(&base)), q4m_twin_tab(&ptrs(&fin)),
            q4m_twin_tab(&ptrs(&log)), q4m_twin_tab(&ptrs(&log)), q4m_twin_tab(&n_rep), q4m_twin_tab(&n_rep),
            q4m_twin_tab(&[0i32, 0]), q4m_twin_tab(&sess_row0),
        ];
        let tp = |i: usize| tabs[i].as_ptr();
        let (out, os, ps) = (sent(rows * GH_HID), sent(rows * no), sent(rows * np));
        let x = rows_at(0);
        // SAFETY: pinned tables of `rows` rows / 2 sessions naming live device buffers; row buffers of `rows` rows.
        let rc = unsafe {
            fun(x[0], x[1], x[2], x[3], tp(0) as *const *const f32, tp(1) as *const *mut f32,
                tp(2) as *const *mut f32, tp(3) as *const *mut f32, tp(4) as *const *const f32,
                tp(5) as *const *mut f32, tp(6) as *const i32, tp(7) as *const i32, tp(8) as *const i32,
                tp(9) as *const i32, ns.len() as i32, w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(),
                w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(), out.as_mut_ptr(), os.as_mut_ptr(),
                ps.as_mut_ptr(), rows as i32, sh0, sh1, sh2, sh3)
        };
        assert_eq!(rc, 0, "gdn lazy_sess rc");
        gpu.sync();
        let mut v = vec![("out".to_string(), rd(&out, rows * GH_HID))];
        for s in 0..ns.len() {
            v.push((format!("s{s} state_final"), rd(&fin[s], sb)));
            v.push((format!("s{s} state_base"), rd(&base[s], sb)));
            v.push((format!("s{s} log"), rd(&log[s], lb)));
            v.extend(co[s].iter().enumerate().map(|(t, b)| (format!("s{s} conv_out[{t}]"), rd(b, cb))));
        }
        v
    };
    let tag = format!("gdn core1_rows_lazy_sess n_sess=2 rows={rows}");
    let (si, sd) = (sess(f::laiath_qwen4moe_gdn_core1_rows_lazy_sess), sess(f::gdn_core1_rows_lazy_sess_dgpu));
    q4m_twin_live(&format!("{tag} igpu out"), &si[0].1);
    q4m_twin_live(&format!("{tag} igpu s0 state_final"), &si[1].1);
    q4m_twin_eq_gdn(&tag, &si, &sd);
    q4m_twin_line("laiath_qwen4moe_gdn_core1_rows_lazy_sess", "laiath_qwen4moe_gdn_core1_rows_lazy_sess_dgpu", 1);
}

/// FIX6 U13: the five PLE pairs of sycl/ple_mix.cpp (iGPU) / sycl/dgpu_ple_mix.cpp (B70), bitwise (x over key, hidden,
/// gate, conv states, snapshot slots): `laiath_ple_mix_f32` vs `laiath_ple_mix_f32_dgpu` (T = 5);
/// `laiath_ple_mix_f32_tb` vs `laiath_ple_mix_f32_tb_dgpu` (T = 5);
/// `laiath_q4m_ple_mix_rows_f32` vs `laiath_q4m_ple_mix_rows_f32_dgpu` (2 sessions x 3 rows, snapshot table);
/// `laiath_ple_mix_rows_snap_f32` vs `laiath_ple_mix_rows_snap_f32_dgpu` at n_tokens 1..=5 with every
/// n_snap <= min(n_tokens - 1, 4) (the B70 cap); `laiath_ple_mix_rows_snap_sess_f32` vs
/// `laiath_ple_mix_rows_snap_sess_f32_dgpu` on one call of 2 sessions (2 + 3 rows). Synthetic weights and inputs
/// (q4m_snap_common).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_dgpu_twin_ple_mix() {
    use q4m_dgpu_twin_ffi as f;
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU");
        return;
    }
    let w = snc::ple_weights(&gpu);
    let (pc, ps, ph) = (snc::PC, snc::PS, snc::PC * snc::PH);
    let (s_i, d_i, k_i, dil_i) = (snc::PS as i32, snc::PD as i32, snc::PK as i32, snc::PDIL as i32);
    let sent = |n: usize| snc::up(&gpu, &snc::sent(n));

    // ---- laiath_ple_mix_f32, T = 5
    let x = snc::ple_in(0xF6_9E00, 1, 5);
    let mix = |fun: f::PleMixFn| -> Vec<(String, Vec<f32>)> {
        let t_n = 5usize;
        let (k, v, h) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
        let (st, g) = (snc::up(&gpu, &x.st0[0]), sent(t_n * ps));
        // SAFETY: device buffers of T rows as the entry documents.
        let rc = unsafe {
            fun(k.as_mut_ptr(), v.as_ptr(), h.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
                st.as_mut_ptr(), g.as_mut_ptr(), t_n as i32, s_i, d_i, k_i, dil_i, snc::EPS)
        };
        assert_eq!(rc, 0, "ple_mix_f32 rc");
        gpu.sync();
        vec![("hidden".to_string(), snc::dn(&h, t_n * pc)), ("x over key".to_string(), snc::dn(&k, t_n * pc)),
             ("gate".to_string(), snc::dn(&g, t_n * ps)), ("state".to_string(), snc::dn(&st, ph))]
    };
    let (mi, md) = (mix(f::laiath_ple_mix_f32), mix(f::ple_mix_f32_dgpu));
    q4m_twin_live("ple_mix_f32 igpu gate", &mi[2].1);
    assert!(mi[0].1 != x.hid && mi[3].1 != x.st0[0], "ple_mix_f32: hidden / state unchanged (vacuous)");
    q4m_twin_eq_all("ple_mix_f32 T=5", &mi, &md);
    q4m_twin_line("laiath_ple_mix_f32", "laiath_ple_mix_f32_dgpu", 1);

    // ---- laiath_ple_mix_f32_tb (main #315, came with the b697e0ee9 re-sync of dgpu_ple_mix.cpp), T = 5
    let (ti, td) = (mix(f::laiath_ple_mix_f32_tb), mix(f::ple_mix_f32_tb_dgpu));
    q4m_twin_live("ple_mix_f32_tb igpu gate", &ti[2].1);
    assert!(ti[0].1 != x.hid && ti[3].1 != x.st0[0], "ple_mix_f32_tb: hidden / state unchanged (vacuous)");
    q4m_twin_eq_all("ple_mix_f32_tb T=5", &ti, &td);
    q4m_twin_line("laiath_ple_mix_f32_tb", "laiath_ple_mix_f32_tb_dgpu", 1);

    // ---- laiath_q4m_ple_mix_rows_f32, 2 sessions x 3 rows, snapshot table (entry s * (m - 1) + t)
    let (n, m) = (2usize, 3usize);
    let x = snc::ple_in(0xF6_9E10, n, m);
    let rows = |fun: f::PleRowsFn| -> Vec<(String, Vec<f32>)> {
        let (k, v, h) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
        let sts: Vec<_> = x.st0.iter().map(|s| snc::up(&gpu, s)).collect();
        let slots: Vec<_> = (0..n * (m - 1)).map(|_| sent(ph)).collect();
        let tab: Vec<u64> = sts.iter().map(snc::ptr).collect();
        let stab: Vec<u64> = slots.iter().map(snc::ptr).collect();
        let g = sent(n * m * ps);
        // SAFETY: host tables of n states / n * (m - 1) slots naming live, disjoint device buffers.
        let rc = unsafe {
            fun(k.as_mut_ptr(), v.as_ptr(), h.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
                tab.as_ptr(), stab.as_ptr(), g.as_mut_ptr(), n as i32, m as i32, s_i, d_i, k_i, dil_i, snc::EPS)
        };
        assert_eq!(rc, 0, "q4m_ple_mix_rows_f32 rc");
        gpu.sync();
        let mut o = vec![("hidden".to_string(), snc::dn(&h, n * m * pc)),
                         ("x over key".to_string(), snc::dn(&k, n * m * pc)),
                         ("gate".to_string(), snc::dn(&g, n * m * ps))];
        o.extend(sts.iter().enumerate().map(|(s, b)| (format!("s{s} state"), snc::dn(b, ph))));
        o.extend(slots.iter().enumerate().map(|(i, b)| (format!("slot {i}"), snc::dn(b, ph))));
        o
    };
    let (ri, rdg) = (rows(f::laiath_q4m_ple_mix_rows_f32), rows(f::q4m_ple_mix_rows_f32_dgpu));
    q4m_twin_live("q4m_ple_mix_rows_f32 igpu gate", &ri[2].1);
    q4m_twin_live("q4m_ple_mix_rows_f32 igpu slot 0", &ri[5].1);
    q4m_twin_eq_all(&format!("q4m_ple_mix_rows_f32 n={n} m={m}"), &ri, &rdg);
    q4m_twin_line("laiath_q4m_ple_mix_rows_f32", "laiath_q4m_ple_mix_rows_f32_dgpu", 1);

    // ---- laiath_ple_mix_rows_snap_f32, n_tokens 1..=5, n_snap 0..=min(n_tokens - 1, 4)
    let snap = |fun: f::PleSnapFn, x: &snc::PleIn, t_n: usize, n_snap: usize| -> Vec<(String, Vec<f32>)> {
        let (k, v, h) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
        let (st, g) = (snc::up(&gpu, &x.st0[0]), sent(t_n * ps));
        let slots: Vec<_> = (0..n_snap).map(|_| sent(ph)).collect();
        let sp: Vec<*mut f32> = slots.iter().map(|b| b.as_mut_ptr()).collect();
        // SAFETY: n_snap disjoint slot buffers shaped like the conv state.
        let rc = unsafe {
            fun(k.as_mut_ptr(), v.as_ptr(), h.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
                st.as_mut_ptr(), g.as_mut_ptr(), t_n as i32, s_i, d_i, k_i, dil_i, snc::EPS, sp.as_ptr(),
                n_snap as i32)
        };
        assert_eq!(rc, 0, "ple_mix_rows_snap_f32 T={t_n} snaps={n_snap} rc");
        gpu.sync();
        let mut o = vec![("hidden".to_string(), snc::dn(&h, t_n * pc)),
                         ("x over key".to_string(), snc::dn(&k, t_n * pc)),
                         ("gate".to_string(), snc::dn(&g, t_n * ps)), ("state".to_string(), snc::dn(&st, ph))];
        o.extend(slots.iter().enumerate().map(|(t, b)| (format!("slot {t}"), snc::dn(b, ph))));
        o
    };
    let mut shapes = 0usize;
    for t_n in 1..=5usize {
        let x = snc::ple_in(0xF6_9E20 + t_n as u64, 1, t_n);
        for n_snap in 0..=(t_n - 1).min(4) {
            let tag = format!("ple_mix_rows_snap_f32 T={t_n} snaps={n_snap}");
            let (pi, pd) = (snap(f::laiath_ple_mix_rows_snap_f32, &x, t_n, n_snap),
                            snap(f::ple_mix_rows_snap_f32_dgpu, &x, t_n, n_snap));
            q4m_twin_live(&format!("{tag} igpu gate"), &pi[2].1);
            for (name, v) in &pi[4..] {
                q4m_twin_live(&format!("{tag} igpu {name}"), v);
            }
            q4m_twin_eq_all(&tag, &pi, &pd);
            shapes += 1;
        }
    }
    assert_eq!(shapes, 15, "snap shapes");
    q4m_twin_line("laiath_ple_mix_rows_snap_f32", "laiath_ple_mix_rows_snap_f32_dgpu", shapes);

    // ---- laiath_ple_mix_rows_snap_sess_f32, 2 sessions (2 + 3 rows) in one call: conv_in / conv_out pinned tables
    let ns = [2usize, 3];
    let r: usize = ns.iter().sum();
    let x = snc::ple_in(0xF6_9E30, 1, r);
    let live0 = snc::Rng::new(0xF6_9E31).vec(ns.len() * ph, 1.7);
    let sess = |fun: f::PleSessFn| -> Vec<(String, Vec<f32>)> {
        let (k, v, h) = (snc::up(&gpu, &x.key), snc::up(&gpu, &x.val), snc::up(&gpu, &x.hid));
        let (g, live, slots) = (sent(r * ps), snc::up(&gpu, &live0), sent(r * ph));
        let (mut cin, mut cout) = (Vec::<u64>::with_capacity(r), Vec::<u64>::with_capacity(r));
        let mut r0 = 0;
        for (si, &n) in ns.iter().enumerate() {
            // SAFETY: offsets inside the [M, C*H] live and [R, C*H] slot buffers.
            let lp = unsafe { live.as_mut_ptr().add(si * ph) as u64 };
            let sl = |rr: usize| unsafe { slots.as_mut_ptr().add(rr * ph) as u64 };
            for t in 0..n {
                cin.push(if t == 0 { lp } else { sl(r0 + t - 1) });
                cout.push(if t + 1 < n { sl(r0 + t) } else { lp });
            }
            r0 += n;
        }
        let (tin, tout) = (q4m_twin_tab(&cin), q4m_twin_tab(&cout));
        // SAFETY: pinned tables of R entries naming live device buffers (the KB6 chain layout).
        let rc = unsafe {
            fun(k.as_mut_ptr(), v.as_ptr(), h.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
                tin.as_ptr() as *const *const f32, tout.as_ptr() as *const *mut f32, g.as_mut_ptr(), r as i32, s_i,
                d_i, k_i, dil_i, snc::EPS)
        };
        assert_eq!(rc, 0, "ple_mix_rows_snap_sess_f32 rc");
        gpu.sync();
        vec![("hidden".to_string(), snc::dn(&h, r * pc)), ("x over key".to_string(), snc::dn(&k, r * pc)),
             ("gate".to_string(), snc::dn(&g, r * ps)), ("live states".to_string(), snc::dn(&live, ns.len() * ph)),
             ("slots".to_string(), snc::dn(&slots, r * ph))]
    };
    let tag = format!("ple_mix_rows_snap_sess_f32 n_sess=2 R={r}");
    let (si, sd) = (sess(f::laiath_ple_mix_rows_snap_sess_f32), sess(f::ple_mix_rows_snap_sess_f32_dgpu));
    q4m_twin_live(&format!("{tag} igpu gate"), &si[2].1);
    assert!(si[3].1 != live0, "{tag}: live states unchanged (vacuous)");
    q4m_twin_eq_all(&tag, &si, &sd);
    q4m_twin_line("laiath_ple_mix_rows_snap_sess_f32", "laiath_ple_mix_rows_snap_sess_f32_dgpu", 1);
}

/// `laiath_moe_fp4_chunked_decode_bf16io_lgrf` (esimd_moe_fp4_chunked_decode_lgrf.cpp, LGRF DLL)
/// vs a host f64 NVFP4 reference: weight block (dtype 40, 36 B per 64 elements) = 4 UE4M3 group
/// scales (e = bits 6..3, m = bits 2..0, value 2^(e-7)(1+m/8), e = 0 -> m/512, 0x7F -> 0, bit 7
/// ignored) then 32 bytes, group g element j < 8 = low nibble of byte 8g+j, j >= 8 = high nibble
/// of byte 8g+j-8, E2M1 {0, .5, 1, 1.5, 2, 3, 4, 6} with sign bit 3; out[t][r] = (sum_k w x) *
/// scale[e], zero rows for a slot id outside [0, n_experts), nt = 0 writes nothing.
/// Cases: the merged 256-GRF launch (in_rows <= 8 * num_chunks; nt 1..8 fast walk, nt 9 / 17 on
/// node-0 threads) and the 128-GRF node-0 grid (in_rows large), scale and null scale, on the
/// down shape (2304 x 1152) and a gate_up-K shape (512 x 2304). Gate: cosine >= 0.9999 per case
/// over the routed rows, bad-slot rows zero, guard rows untouched, and bitwise equality with
/// the exact-path entry laiath_esimd_moe_fp4_chunked_bf16io.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_fp4_chunked_decode_lgrf_vs_cpu_ref() {
    use laiath_kernels::dequant;
    const NE: usize = 4;
    let to_bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let from_bf16 = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let ue4m3 = |sb: u8| -> f64 {
        if sb == 0x7F { return 0.0; }
        let e = ((sb >> 3) & 0xF) as i32;
        let m = (sb & 7) as f64;
        if e == 0 { m / 512.0 } else { 2f64.powi(e - 7) * (1.0 + m / 8.0) }
    };
    const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0xF4CD_1A6Fu64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    let dec: Vec<(i32, usize)> = vec![(0, 1), (1, 3), (2, 8), (4, 2), (-1, 1), (3, 0), (1, 9), (3, 17)];
    let rows: usize = dec.iter().map(|&(_, n)| n).sum();
    let mut chunks = Vec::new();
    let mut t = 0usize;
    for &(e, nt) in &dec { chunks.extend_from_slice(&[e, t as i32, nt as i32]); t += nt; }
    let up_u8 = |h: &[u8]| { let d = gpu.alloc::<u8>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_u16 = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_f32 = |h: &[f32]| { let d = gpu.alloc::<f32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_i32 = |h: &[i32]| { let d = gpu.alloc::<i32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let scales = [1.0f32, 0.5, 2.0, 0.25];
    let (d_ch, d_sc) = (up_i32(&chunks), up_f32(&scales));
    for &(nrows, ncols) in &[(2304usize, 1152usize), (512, 2304)] {
        let bpr = ncols / 64;
        let row_bytes = bpr * 36;
        let mut w = vec![0u8; NE * nrows * row_bytes];
        for (i, b) in w.iter_mut().enumerate() {
            let v = rnd() as u8;
            // group scales in [0x28, 0x40) plus a few UE4M3 specials; nibble bytes random
            *b = if i % 36 < 4 { if (i / 36) % 11 == 5 { [0x00u8, 0x03, 0x7F, 0xFF, 0x87][(i / 36) % 5] } else { 0x28 + v % 0x18 } } else { v };
        }
        let input: Vec<u16> = (0..rows * ncols).map(|_| to_bf16((rnd() as f32 / u32::MAX as f32) * 2.0 - 1.0)).collect();
        // host dequant [NE, nrows, ncols]
        let mut wf = vec![0f64; NE * nrows * ncols];
        for er in 0..NE * nrows {
            for b in 0..bpr {
                let blk = &w[er * row_bytes + b * 36..er * row_bytes + b * 36 + 36];
                for g in 0..4 {
                    let sc = ue4m3(blk[g]);
                    for j in 0..16 {
                        let byte = blk[4 + 8 * g + (j & 7)];
                        let nib = if j < 8 { byte & 0xF } else { byte >> 4 };
                        let v = E2M1[(nib & 7) as usize] * if nib & 8 != 0 { -1.0 } else { 1.0 };
                        wf[er * ncols + b * 64 + 16 * g + j] = v * sc;
                    }
                }
            }
        }
        let (d_w, d_in) = (up_u8(&w), up_u16(&input));
        let stride = (nrows * row_bytes) as i64;
        let n_out = (rows + 2) * nrows;
        for &(path, in_rows) in &[("merged", rows as i32), ("grid128", i32::MAX)] {
            for &with_scale in &[true, false] {
                let tag = format!("fp4_chunked_decode_lgrf {nrows}x{ncols} {path} scale={with_scale}");
                let sc = if with_scale { d_sc.as_ptr() } else { std::ptr::null() };
                let d_o = up_u16(&vec![0xFFFFu16; n_out]);
                let d_r = up_u16(&vec![0xFFFFu16; n_out]);
                let (rc, rr) = unsafe {
                    (dequant::laiath_moe_fp4_chunked_decode_bf16io_lgrf(d_ch.as_ptr(), dec.len() as i32, d_w.as_ptr(),
                        stride, NE as i32, sc, d_in.as_ptr(), d_o.as_mut_ptr(), nrows as i32, ncols as i32, 40, in_rows),
                     dequant::laiath_esimd_moe_fp4_chunked_bf16io(d_ch.as_ptr(), dec.len() as i32, d_w.as_ptr(),
                        stride, NE as i32, sc, d_in.as_ptr(), d_r.as_mut_ptr(), nrows as i32, ncols as i32, 40))
                };
                assert_eq!((rc, rr), (0, 0), "{tag}: rc");
                gpu.sync();
                let mut got = vec![0u16; n_out];
                let mut exact = vec![0u16; n_out];
                d_o.copy_to_host(&mut got).unwrap();
                d_r.copy_to_host(&mut exact).unwrap();
                assert!(got[rows * nrows..].iter().all(|&v| v == 0xFFFF), "{tag}: write past the routed rows");
                let (mut dot, mut ng, mut nr) = (0f64, 0f64, 0f64);
                for (ci, &(e, nt)) in dec.iter().enumerate() {
                    let t0 = chunks[ci * 3 + 1] as usize;
                    let bad = e < 0 || e >= NE as i32;
                    for tt in t0..t0 + nt {
                        for r in 0..nrows {
                            let g = from_bf16(got[tt * nrows + r]);
                            if bad { assert_eq!(got[tt * nrows + r], 0, "{tag}: bad slot row not zero"); continue; }
                            let wr = &wf[(e as usize * nrows + r) * ncols..(e as usize * nrows + r + 1) * ncols];
                            let xr = &input[tt * ncols..(tt + 1) * ncols];
                            let mut acc = 0f64;
                            for k in 0..ncols { acc += wr[k] * from_bf16(xr[k]); }
                            if with_scale { acc *= scales[e as usize] as f64; }
                            dot += g * acc; ng += g * g; nr += acc * acc;
                        }
                    }
                }
                let cos = dot / (ng.sqrt() * nr.sqrt());
                let bit_diff = got.iter().zip(&exact).filter(|(a, b)| a != b).count();
                println!("FP4-CHUNKED-DECODE-LGRF-REF {tag} rows={rows} cos={cos:.8} exact_bit_diff={bit_diff}");
                assert!(cos >= 0.9999, "{tag}: cosine {cos} < 0.9999");
                assert_eq!(bit_diff, 0, "{tag}: differs bitwise from laiath_esimd_moe_fp4_chunked_bf16io");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Issue 301 (RC28 row for prefill_gemm_quant.cpp): the oneDNN dense prefill Q8_0 GEMMs
// `laiath_onednn_prefill_dense_q8_0` (grain 0) and `laiath_onednn_prefill_dense_q8_0_pair` against a
// host Q8_0-dequant + matmul reference (f64), bit-equality across two launches, and the default of
// `laiath_get_prefill_onednn_deterministic` (1 with LAIATH_PREFILL_ONEDNN_DETERMINISTIC unset).
// The reference is the exact GGUF Q8_0 math (w = fp16 d * i8 q per 32-block); no PyTorch export is
// needed for a pure quantized matmul. The other prefill_gemm_quant.cpp exports stay uncovered here.
// ---------------------------------------------------------------------------

fn pgq_q8_rng(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Q8_0 SOA fixture: scales fp16 [N, K/32], values i8 [N, K].
fn pgq_q8_fixture(n: usize, k: usize, seed: u64) -> (Vec<u16>, Vec<i8>) {
    let mut s = seed;
    let sc = (0..n * k / 32)
        .map(|_| half::f16::from_f32(0.002 + 0.004 * ((pgq_q8_rng(&mut s) >> 40) as f32 / (1u64 << 24) as f32)).to_bits())
        .collect();
    let v = (0..n * k).map(|_| pgq_q8_rng(&mut s) as u8 as i8).collect();
    (sc, v)
}

/// bf16 activations in [-1, 1) as raw bits.
fn pgq_q8_act(m: usize, k: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    (0..m * k)
        .map(|_| half::bf16::from_f32(2.0 * ((pgq_q8_rng(&mut s) >> 40) as f32 / (1u64 << 24) as f32) - 1.0).to_bits())
        .collect()
}

/// Worst per-row cosine of `got` [M, N] vs the f64 Q8_0 reference.
fn pgq_q8_worst_cos(got: &[f32], x: &[u16], sc: &[u16], v: &[i8], m: usize, n: usize, k: usize) -> f64 {
    let xf: Vec<f64> = x.iter().map(|b| half::bf16::from_bits(*b).to_f64()).collect();
    let wf: Vec<f64> = (0..n * k)
        .map(|i| half::f16::from_bits(sc[(i / k) * (k / 32) + (i % k) / 32]).to_f64() * v[i] as f64)
        .collect();
    let mut worst = 1f64;
    for r in 0..m {
        let (mut dot, mut ng, mut nr) = (0f64, 0f64, 0f64);
        for c in 0..n {
            let refv: f64 = (0..k).map(|i| xf[r * k + i] * wf[c * k + i]).sum();
            let g = got[r * n + c] as f64;
            dot += g * refv;
            ng += g * g;
            nr += refv * refv;
        }
        worst = worst.min(dot / (ng.sqrt() * nr.sqrt()));
    }
    worst
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_onednn_prefill_dense_q8_0_and_pair_vs_reference_det() {
    use laiath_kernels::onednn::{
        laiath_get_prefill_onednn_deterministic, laiath_onednn_prefill_dense_q8_0,
        laiath_onednn_prefill_dense_q8_0_pair,
    };
    // M > 64 (the oneDNN dense arm), K % 256 == 0 (the bf16-dequant arm the pair also takes).
    const M: usize = 96;
    const N: usize = 256;
    const K: usize = 1024;
    let gpu = GpuDevice::init().expect("GPU init");
    let env = std::env::var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC").ok();
    // SAFETY: FFI getter, no pointers.
    let det = unsafe { laiath_get_prefill_onednn_deterministic() };
    println!("PGQ-Q8-REF env={env:?} pgq_det={det}");
    if env.is_none() {
        assert_eq!(det, 1, "issue 301: pgq dense prefill must be deterministic with the knob unset");
    }

    let (sc0, v0) = pgq_q8_fixture(N, K, 0x301_0);
    let (sc1, v1) = pgq_q8_fixture(N, K, 0x301_1);
    let xh = pgq_q8_act(M, K, 0x301_a);
    let d_sc0 = gpu.alloc::<u16>(sc0.len()).unwrap();
    let d_v0 = gpu.alloc::<i8>(v0.len()).unwrap();
    let d_sc1 = gpu.alloc::<u16>(sc1.len()).unwrap();
    let d_v1 = gpu.alloc::<i8>(v1.len()).unwrap();
    let d_x = gpu.alloc::<u16>(xh.len()).unwrap();
    d_sc0.copy_from_host(&sc0).unwrap();
    d_v0.copy_from_host(&v0).unwrap();
    d_sc1.copy_from_host(&sc1).unwrap();
    d_v1.copy_from_host(&v1).unwrap();
    d_x.copy_from_host(&xh).unwrap();
    // Allocated once, never reset between launches.
    let d_y = gpu.alloc::<f32>(M * N).unwrap();
    let d_pair = gpu.alloc::<f32>(2 * M * N).unwrap();

    let mut single = Vec::new();
    let mut pair = Vec::new();
    for _run in 0..2 {
        let rc = unsafe {
            laiath_onednn_prefill_dense_q8_0(
                d_sc0.as_ptr(), d_v0.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), M as i32, N as i32, K as i32, 0,
            )
        };
        assert_eq!(rc, 0, "laiath_onednn_prefill_dense_q8_0 rc={rc}");
        let rc = unsafe {
            laiath_onednn_prefill_dense_q8_0_pair(
                d_sc0.as_ptr(), d_v0.as_ptr(), d_sc1.as_ptr(), d_v1.as_ptr(), d_x.as_ptr(),
                d_pair.as_mut_ptr(), d_pair.as_mut_ptr().add(M * N), M as i32, N as i32, K as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_onednn_prefill_dense_q8_0_pair rc={rc}");
        gpu.sync();
        let mut y = vec![0f32; M * N];
        d_y.copy_to_host(&mut y).unwrap();
        let mut p = vec![0f32; 2 * M * N];
        d_pair.copy_to_host(&mut p).unwrap();
        single.push(y);
        pair.push(p);
    }

    let cos_single = pgq_q8_worst_cos(&single[0], &xh, &sc0, &v0, M, N, K);
    let cos_pair0 = pgq_q8_worst_cos(&pair[0][..M * N], &xh, &sc0, &v0, M, N, K);
    let cos_pair1 = pgq_q8_worst_cos(&pair[0][M * N..], &xh, &sc1, &v1, M, N, K);
    let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let r2r_single = bits(&single[0], &single[1]);
    let r2r_pair = bits(&pair[0], &pair[1]);
    let pair_vs_single = bits(&pair[0][..M * N], &single[0]);
    println!(
        "PGQ-Q8-REF M={M} N={N} K={K} cos single={cos_single:.8} pair0={cos_pair0:.8} pair1={cos_pair1:.8} \
         r2r_ndiff single={r2r_single} pair={r2r_pair} pair0_vs_single_ndiff={pair_vs_single}"
    );
    assert!(cos_single >= 0.9999, "q8_0 single cos {cos_single} < 0.9999");
    assert!(cos_pair0 >= 0.9999, "q8_0 pair out0 cos {cos_pair0} < 0.9999");
    assert!(cos_pair1 >= 0.9999, "q8_0 pair out1 cos {cos_pair1} < 0.9999");
    if det == 1 {
        assert_eq!(r2r_single, 0, "q8_0 single not bit-equal across two launches (det on)");
        assert_eq!(r2r_pair, 0, "q8_0 pair not bit-equal across two launches (det on)");
    }
    println!("test_onednn_prefill_dense_q8_0_and_pair_vs_reference_det GPU_RAN=1 PASS");
}

// ===========================================================================
// Task 12-11 S2 KR-K1b (ragged DFlash2 verify on B70): the dense R-row entries of
// sycl/dgpu_esimd_qwen4moe_df2b_dense_rrow.cpp vs the solo entries per session, bitwise, on synthetic Q8_0 SOA
// weights (no model file): FA Q+gate / K / V (`laiath_qwen4moe_df2b_fa_qkv_rrow` vs the decode-order m-row kernels),
// FA o (`laiath_qwen4moe_df2b_fa_o_rrow` vs `..._bf16io_f32_decode_order_m`), GDN in-proj
// (`laiath_qwen4moe_df2b_gdn_inproj_rrow` vs `laiath_qwen4moe_gdn_inproj_rows` / `_decode`) and the LM head
// (`laiath_qwen4moe_df2b_lm_head_rrow_q8_0` vs `laiath_qwen4moe_lm_head_rows_q8_0`, logits + argmax). The full
// fixtures (every R 1..=32, all ULT schedules, budgets) are tests/gpu_qwen4moe_df2b_dense_test.rs.
// ===========================================================================

fn k1b_lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn k1b_q8(gpu: &GpuDevice, n: usize, k: usize, seed: u64)
          -> (laiath_kernels::gpu::DeviceBuffer<u16>, laiath_kernels::gpu::DeviceBuffer<i8>) {
    let mut s = seed;
    let sc: Vec<u16> = (0..n * k / 32)
        .map(|_| half::f16::from_f32(0.002 + ((k1b_lcg(&mut s) >> 40) as f32 / 16777216.0) * 0.01).to_bits())
        .collect();
    let va: Vec<i8> = (0..n * k).map(|_| (k1b_lcg(&mut s) >> 56) as u8 as i8).collect();
    let a = gpu.alloc::<u16>(sc.len()).expect("alloc");
    a.copy_from_host(&sc).expect("h2d");
    let b = gpu.alloc::<i8>(va.len()).expect("alloc");
    b.copy_from_host(&va).expect("h2d");
    (a, b)
}
fn k1b_dn<T: Copy + Default>(b: &laiath_kernels::gpu::DeviceBuffer<T>) -> Vec<T> {
    let mut h = vec![T::default(); b.len()];
    b.copy_to_host(&mut h).expect("d2h");
    h
}
fn k1b_bits(what: &str, got: &[f32], want: &[f32]) {
    let n = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(n, 0, "{what}: {n} values differ bitwise");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4m_df2b_dense_rrow_vs_solo_per_session() {
    use laiath_kernels::dequant as dq;
    use laiath_kernels::qwen4moe as q4m;
    use laiath_kernels::qwen4moe_df2b_rrow as k1b;
    use laiath_kernels::qwen4moe_lm_head as lmh;
    const H: usize = 2048;
    const RM: usize = 32;
    let (nq, nkv, no, ko, voc) = (512usize, 64usize, 256usize, 4096usize, 4096usize);
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x6b31_6200u64;
    let xb: Vec<u16> = (0..RM * ko)
        .map(|_| half::bf16::from_f32(((k1b_lcg(&mut s) >> 40) as f32 / 16777216.0 - 0.5) * 4.0).to_bits())
        .collect();
    let xf: Vec<f32> = xb.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
    let up16 = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let up32 = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let x16 = up16(&xb[..RM * H]);
    let x32 = up32(&xf[..RM * H]);
    let g16 = up16(&xb);
    let f = |n: usize| gpu.alloc::<f32>(RM * n).unwrap();
    let (q, k, v, o) = (k1b_q8(&gpu, nq, H, 1), k1b_q8(&gpu, nkv, H, 2), k1b_q8(&gpu, nkv, H, 3), k1b_q8(&gpu, no, ko, 4));
    let inp = [k1b_q8(&gpu, 8192, H, 5), k1b_q8(&gpu, 32, H, 6), k1b_q8(&gpu, 32, H, 7), k1b_q8(&gpu, 4096, H, 8)];
    let inn = [8192usize, 32, 32, 4096];
    let lw = k1b_q8(&gpu, voc, H, 9);
    let (sq, sk, sv, so32, rq, rk, rv, ro32) = (f(nq), f(nkv), f(nkv), f(no), f(nq), f(nkv), f(nkv), f(no));
    let (so16, ro16) = (gpu.alloc::<u16>(RM * no).unwrap(), gpu.alloc::<u16>(RM * no).unwrap());
    let si: Vec<_> = inn.iter().map(|&n| f(n)).collect();
    let ri: Vec<_> = inn.iter().map(|&n| f(n)).collect();
    let (sl, rl) = (f(voc), f(voc));
    let (sa, ra) = (gpu.alloc::<i32>(RM).unwrap(), gpu.alloc::<i32>(RM).unwrap());
    for ns in [vec![1usize], vec![8, 8, 2, 3], vec![8; 4], vec![3, 5, 1, 7]] {
        let r: usize = ns.iter().sum();
        let mut r0 = 0usize;
        for &m in &ns {
            unsafe {
                let xp = x16.as_ptr().add(r0 * H);
                assert_eq!(dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(q.0.as_ptr() as *const u8,
                    q.1.as_ptr() as *const u8, xp, sq.as_mut_ptr().add(r0 * nq), nq as i32, H as i32, m as i32), 0);
                assert_eq!(dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(k.0.as_ptr() as *const u8,
                    k.1.as_ptr() as *const u8, v.0.as_ptr() as *const u8, v.1.as_ptr() as *const u8, xp,
                    sk.as_mut_ptr().add(r0 * nkv), sv.as_mut_ptr().add(r0 * nkv), nkv as i32, H as i32, m as i32), 0);
                assert_eq!(dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(o.0.as_ptr() as *const u8,
                    o.1.as_ptr() as *const u8, g16.as_ptr().add(r0 * ko), so16.as_mut_ptr().add(r0 * no),
                    so32.as_mut_ptr().add(r0 * no), no as i32, ko as i32, m as i32), 0);
                let xi = x32.as_ptr().add(r0 * H);
                let op = |i: usize| si[i].as_mut_ptr().add(r0 * inn[i]);
                let rc = if m == 1 {
                    q4m::laiath_qwen4moe_gdn_inproj_decode(xi, inp[0].0.as_ptr(), inp[0].1.as_ptr(), inp[1].0.as_ptr(),
                        inp[1].1.as_ptr(), inp[2].0.as_ptr(), inp[2].1.as_ptr(), inp[3].0.as_ptr(), inp[3].1.as_ptr(),
                        op(0), op(1), op(2), op(3), 8192, 32, 4096, H as i32)
                } else {
                    q4m::laiath_qwen4moe_gdn_inproj_rows(xi, inp[0].0.as_ptr(), inp[0].1.as_ptr(), inp[1].0.as_ptr(),
                        inp[1].1.as_ptr(), inp[2].0.as_ptr(), inp[2].1.as_ptr(), inp[3].0.as_ptr(), inp[3].1.as_ptr(),
                        op(0), op(1), op(2), op(3), m as i32, 8192, 32, 4096, H as i32)
                };
                assert_eq!(rc, 0);
                assert_eq!(lmh::laiath_qwen4moe_lm_head_rows_q8_0(lw.0.as_ptr(), lw.1.as_ptr(), xi,
                    sl.as_mut_ptr().add(r0 * voc), sa.as_mut_ptr().add(r0), voc as i32, H as i32, m as i32), 0);
            }
            r0 += m;
        }
        unsafe {
            assert_eq!(k1b::laiath_qwen4moe_df2b_fa_qkv_rrow(x32.as_ptr(), q.0.as_ptr(), q.1.as_ptr(), rq.as_mut_ptr(),
                nq as i32, k.0.as_ptr(), k.1.as_ptr(), rk.as_mut_ptr(), v.0.as_ptr(), v.1.as_ptr(), rv.as_mut_ptr(),
                nkv as i32, r as i32, 0), 0);
            assert_eq!(k1b::laiath_qwen4moe_df2b_fa_o_rrow(g16.as_ptr(), o.0.as_ptr(), o.1.as_ptr(), ro16.as_mut_ptr(),
                ro32.as_mut_ptr(), no as i32, r as i32, 0), 0);
            assert_eq!(k1b::laiath_qwen4moe_df2b_gdn_inproj_rrow(x32.as_ptr(), inp[0].0.as_ptr(), inp[0].1.as_ptr(),
                inp[1].0.as_ptr(), inp[1].1.as_ptr(), inp[2].0.as_ptr(), inp[2].1.as_ptr(), inp[3].0.as_ptr(),
                inp[3].1.as_ptr(), ri[0].as_mut_ptr(), ri[1].as_mut_ptr(), ri[2].as_mut_ptr(), ri[3].as_mut_ptr(),
                r as i32, 0), 0);
            assert_eq!(k1b::laiath_qwen4moe_df2b_lm_head_rrow_q8_0(lw.0.as_ptr(), lw.1.as_ptr(), x32.as_ptr(),
                rl.as_mut_ptr(), ra.as_mut_ptr(), voc as i32, H as i32, r as i32, 0), 0);
        }
        gpu.sync();
        let tag = format!("{ns:?}");
        k1b_bits(&format!("fa qgate {tag}"), &k1b_dn(&rq)[..r * nq], &k1b_dn(&sq)[..r * nq]);
        k1b_bits(&format!("fa k {tag}"), &k1b_dn(&rk)[..r * nkv], &k1b_dn(&sk)[..r * nkv]);
        k1b_bits(&format!("fa v {tag}"), &k1b_dn(&rv)[..r * nkv], &k1b_dn(&sv)[..r * nkv]);
        k1b_bits(&format!("fa o f32 {tag}"), &k1b_dn(&ro32)[..r * no], &k1b_dn(&so32)[..r * no]);
        assert_eq!(k1b_dn(&ro16)[..r * no], k1b_dn(&so16)[..r * no], "fa o bf16 {tag}");
        for i in 0..4 {
            k1b_bits(&format!("inproj {i} {tag}"), &k1b_dn(&ri[i])[..r * inn[i]], &k1b_dn(&si[i])[..r * inn[i]]);
        }
        k1b_bits(&format!("lm_head logits {tag}"), &k1b_dn(&rl)[..r * voc], &k1b_dn(&sl)[..r * voc]);
        assert_eq!(k1b_dn(&ra)[..r], k1b_dn(&sa)[..r], "lm_head argmax {tag}");
        println!("DF2B-REF KR-K1b dense rrow {tag}: fa_qkv / fa_o / gdn_inproj / lm_head bitwise == solo per session");
    }
    println!("*** PASS test_q4m_df2b_dense_rrow_vs_solo_per_session ***");
}

// ===========================================================================
// Task 12-11 S2/perf round 7b: `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` (sycl/esimd_dequant_matvec.cpp)
// now takes m in [16, 32] in one launch (M_MAX 16 / 32). Each row vs an f64 CPU reference (tolerance) and
// bitwise vs the <= 15-row leaf split the host ran before. Draft-head shape fixtures (248320 x 2048, every
// m 16..=32, NaN row, R2R) are tests/gpu_q8_0_soa_m32_vs_leaves_test.rs.
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q8_0_soa_bf16in_m_wide_m_vs_reference() {
    use laiath_kernels::dequant as dq;
    const N: usize = 4096;
    const K: usize = 2048;
    const RM: usize = 32;
    let gpu = GpuDevice::init().expect("GPU init");
    let (sc, va) = k1b_q8(&gpu, N, K, 0x7b);
    let (hsc, hva) = (k1b_dn(&sc), k1b_dn(&va));
    let mut s = 0x7b00_0001u64;
    let xb: Vec<u16> = (0..RM * K)
        .map(|_| half::bf16::from_f32(((k1b_lcg(&mut s) >> 40) as f32 / 16777216.0 - 0.5) * 4.0).to_bits())
        .collect();
    let x = gpu.alloc::<u16>(xb.len()).unwrap();
    x.copy_from_host(&xb).unwrap();
    let (a, b) = (gpu.alloc::<f32>(RM * N).unwrap(), gpu.alloc::<f32>(RM * N).unwrap());
    let call = |o: &laiath_kernels::gpu::DeviceBuffer<f32>, r0: usize, m: usize| unsafe {
        dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(sc.as_ptr() as *const u8, va.as_ptr() as *const u8,
            x.as_ptr().add(r0 * K), o.as_mut_ptr().add(r0 * N), N as i32, K as i32, m as i32)
    };
    fn split(m: usize, r0: usize, v: &mut Vec<(usize, usize)>) {
        if m <= 15 { v.push((r0, m)); return; }
        split(m / 2, r0, v);
        split(m - m / 2, r0 + m / 2, v);
    }
    for m in [16usize, 20, 32] {
        let mut lv = Vec::new();
        split(m, 0, &mut lv);
        for &(r0, mm) in &lv { assert_eq!(call(&a, r0, mm), 0); }
        assert_eq!(call(&b, 0, m), 0);
        gpu.sync();
        let (ha, hb) = (k1b_dn(&a), k1b_dn(&b));
        k1b_bits(&format!("q8_0 soa m={m} merged vs leaves {lv:?}"), &hb[..m * N], &ha[..m * N]);
        let mut max_rel = 0f64;
        for r in 0..m {
            for n in (0..N).step_by(7) {
                let mut acc = 0f64;
                for k in 0..K {
                    let d = half::f16::from_bits(hsc[(n * K + k) / 32]).to_f64();
                    let xv = f32::from_bits((xb[r * K + k] as u32) << 16) as f64;
                    acc += (hva[n * K + k] as f64) * d * xv;
                }
                let g = hb[r * N + n] as f64;
                max_rel = max_rel.max((g - acc).abs() / acc.abs().max(1.0));
            }
        }
        assert!(max_rel < 1e-4, "q8_0 soa m={m}: max rel err {max_rel} vs f64 reference");
        println!("Q8M32-REF m={m}: bitwise == leaves {lv:?}, max rel err vs f64 {max_rel:.2e}");
    }
    println!("*** PASS test_q8_0_soa_bf16in_m_wide_m_vs_reference ***");
}

// ===========================================================================
// Task 12-11 S2 KR-K1a (ragged DFlash2 verify on B70): the four MoE R-row entries of
// sycl/dgpu_esimd_qwen4moe_moe_kq_rrow.cpp (laiath_qwen4moe_moe_q4k_rrow_dgpu),
// sycl/dgpu_esimd_qwen4moe_moe_iq4_rrow.cpp (laiath_qwen4moe_moe_iq4xs_rrow_dgpu),
// sycl/dgpu_esimd_qwen4moe_moe_q5k_rrow.cpp (laiath_qwen4moe_moe_q5k_rrow_dgpu) and
// sycl/dgpu_qwen4moe_mtp_moe_rrow.cpp (laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu), each vs the m = 1 reference per row,
// bitwise. Synthetic weights, no model file; the real-weight fixtures (every R 1..=32, ragged tables, budgets) are
// tests/gpu_qwen4moe_df2b_test.rs.
// ===========================================================================

/// One kernel's per-row output and scratch fields, `rows` rows each, as raw 32-bit words.
struct K1aFields {
    names: Vec<&'static str>,
    width: Vec<usize>,
    bufs: Vec<laiath_kernels::gpu::DeviceBuffer<u32>>,
    rows: usize,
}
impl K1aFields {
    fn new(gpu: &GpuDevice, rows: usize, spec: &[(&'static str, usize)]) -> Self {
        K1aFields {
            names: spec.iter().map(|s| s.0).collect(),
            width: spec.iter().map(|s| s.1).collect(),
            bufs: spec.iter().map(|s| gpu.alloc::<u32>(rows * s.1).expect("alloc")).collect(),
            rows,
        }
    }
    fn f(&self, name: &str) -> *mut f32 {
        let i = self.names.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no field {name}"));
        self.bufs[i].as_mut_ptr() as *mut f32
    }
    fn poison(&self) {
        for (b, w) in self.bufs.iter().zip(&self.width) {
            b.copy_from_host(&vec![0x7fa5_a5a5u32; self.rows * w]).expect("h2d");
        }
    }
    fn host(&self) -> Vec<Vec<u32>> {
        self.bufs.iter().zip(&self.width).map(|(b, w)| df2b_dn(b, self.rows * w)).collect()
    }
}

/// Session widths of the rrow every-R inputs: DFlash2-like sessions of near-identical rows (holders per shared expert
/// above CH = 5, the second covered-row chunk of the q5k L2 loop and several pair passes of the q4k L2 loop), then
/// independent rows up to R_MAX.
const DF2B_SESS_WIDTHS: [usize; 4] = [8, 8, 6, 7];

/// `rows` x `h` inputs: one session per width (a base row plus a small per-row offset, so the rows of a session route to
/// the same experts), the remaining rows independent.
fn df2b_session_rows(rng: &mut Df2bRng, h: usize, rows: usize, widths: &[usize]) -> Vec<f32> {
    let mut xh = vec![0f32; rows * h];
    let mut r0 = 0;
    for &w in widths {
        let base = rng.vec(h, 1.7);
        for t in 0..w {
            for i in 0..h {
                xh[(r0 + t) * h + i] = base[i] + rng.sym(0.02);
            }
        }
        r0 += w;
    }
    for r in r0..rows {
        let v = rng.vec(h, 1.7);
        xh[r * h..(r + 1) * h].copy_from_slice(&v);
    }
    xh
}

/// Per R in {6, 22, 29, 32}: the largest number of distinct rows of 0 .. R-1 holding one expert and the number of
/// experts held by one row, from per-row top-8 ids. Asserts the L2 coverage the session inputs are built for: at
/// R = 22 and 32 some expert is held by more than 5 rows (a second CH = 5 chunk), at R = 32 some expert by one row.
fn df2b_expert_holders(idx: &[Vec<i32>]) -> String {
    let mut out = String::new();
    for r in [6usize, 22, 29, 32] {
        let mut cnt = std::collections::BTreeMap::<i32, usize>::new();
        for row in &idx[..r] {
            let mut seen: Vec<i32> = row.clone();
            seen.sort();
            seen.dedup();
            for e in seen {
                *cnt.entry(e).or_insert(0) += 1;
            }
        }
        let max = cnt.values().copied().max().unwrap_or(0);
        let gt5 = cnt.values().filter(|&&c| c > 5).count();
        let one = cnt.values().filter(|&&c| c == 1).count();
        if r == 22 || r == 32 {
            assert!(max > 5, "R={r}: no expert held by more than 5 rows (max {max}): second L2 chunk not reached");
        }
        if r == 32 {
            assert!(one > 0, "R=32: no expert held by exactly one row");
        }
        out += &format!("R={r} U={} max_holders={max} experts_gt5={gt5} experts_one_row={one}; ", cnt.len());
    }
    out
}

/// `laiath_qwen4moe_moe_q4k_rrow_dgpu`, `laiath_qwen4moe_moe_iq4xs_rrow_dgpu`, `laiath_qwen4moe_moe_q5k_rrow_dgpu`
/// and `laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu` (KR-K1a MoE R-row entries) on random weights of the qwen4moe shapes
/// (hidden 2048, ffn 512, 256 experts, top-8), 32 input rows in sessions of 4 close rows (shared experts inside a
/// session) and one all-NaN row (the expert-0 top-8 fallback): for R in {1, 4, 6, 11, 21, 32} (every route band of
/// every entry) one call over rows 0 .. R-1, every per-row field (out, logits, idx, wgt, act and the scratch rows)
/// bitwise equal to the m = 1 reference on that row (the AR kernels `laiath_qwen4moe_moe_{q4k,iq4xs,q5k}_decode`, the
/// MTP MoE's m = 1 call), rows >= R untouched; R = 0 / 33 refused (-4).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4m_df2b_moe_rrow_vs_m1_per_row() {
    use laiath_kernels::qwen4moe as q;
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    use laiath_kernels::qwen4moe_mtp_moe::{laiath_qwen4moe_mtp_moe_q5k, MtpMoeScratch, Q5View};
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const RM: usize = rr::MOE_RROW_R_MAX;
    const NAN_ROW: usize = 13;
    // The R = 2..5 band delegates to the solo rows kernels, bit-equal to m = 1 only with the exact verify kernels
    // (d-rebase-rule9-knobs, as the df2b tests request them). Each knob is read once per process: when an earlier test
    // of this binary already read one, run this test alone in exactly one child of this binary (guard env set), where
    // the request comes before any kernel.
    if !q4m_exact_verify_or_child("test_q4m_df2b_moe_rrow_vs_m1_per_row") {
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2bRng(0xD2B_C0DE_00A1);
    let bytes = |n: usize, rng: &mut Df2bRng| -> Vec<u8> { (0..n).map(|_| (rng.sym(1.0) * 127.0 + 128.0) as u8).collect() };
    let halfs = |n: usize, lo: f32, rng: &mut Df2bRng| -> Vec<u16> {
        (0..n).map(|_| half::f16::from_f32(10f32.powf(lo + 0.5 + 0.5 * rng.sym(1.0))).to_bits()).collect()
    };
    let bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| (x.to_bits() >> 16) as u16).collect() };
    // x: 8 sessions of 4 rows near one base; row NAN_ROW all NaN.
    let mut xh = vec![0f32; RM * H];
    for s in 0..RM / 4 {
        let base = rng.vec(H, 1.7);
        for t in 0..4 {
            for i in 0..H {
                xh[(s * 4 + t) * H + i] = base[i] + rng.sym(0.5);
            }
        }
    }
    xh[NAN_ROW * H..(NAN_ROW + 1) * H].iter_mut().for_each(|v| *v = f32::NAN);
    let x = df2b_up(&gpu, &xh);
    // Shared expert (Q8_0 SOA) and gate input, one set for the three decode-layer kinds.
    let sgs = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sus = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sds = df2b_up(&gpu, &halfs(H * F / 32, -3.0, &mut rng));
    let i8s = |n: usize, rng: &mut Df2bRng| -> Vec<i8> { (0..n).map(|_| rng.sym(127.0) as i8).collect() };
    let (sgv, suv, sdv) = (df2b_up(&gpu, &i8s(F * H, &mut rng)), df2b_up(&gpu, &i8s(F * H, &mut rng)),
                           df2b_up(&gpu, &i8s(H * F, &mut rng)));
    let gis = df2b_up(&gpu, &rng.vec(H, 0.03));
    let router_f32 = rng.vec(E * H, 0.035);
    let router_bf16 = df2b_up(&gpu, &bf16(&router_f32));
    let router = df2b_up(&gpu, &router_f32);
    let ctr = df2b_up(&gpu, &vec![0u32; 2 * RM]);
    let (nbg, nbd) = (E * F * (H / 256), E * H * (F / 256));
    let (hd, ff, ne, kk) = (H as i32, F as i32, E as i32, K as i32);
    let xp = |t: usize| unsafe { x.as_ptr().add(t * H) };
    let base = vec![("out", H), ("logits", E), ("idx", K), ("wgt", K), ("act", K * F)];

    // Runs the check for one kind: `call(x, fields, m, reference)`.
    let check = |name: &str, spec: Vec<(&'static str, usize)>, call: &dyn Fn(*const f32, &K1aFields, usize, bool) -> i32| {
        let f1 = K1aFields::new(&gpu, 1, &spec);
        let mut want: Vec<Vec<Vec<u32>>> = Vec::with_capacity(RM);
        for t in 0..RM {
            f1.poison();
            assert_eq!(call(xp(t), &f1, 1, true), 0, "{name} m=1 reference row {t}");
            gpu.sync();
            want.push(f1.host());
        }
        let fr = K1aFields::new(&gpu, RM, &spec);
        for r in [1usize, 4, 6, 11, 21, 32] {
            fr.poison();
            assert_eq!(call(x.as_ptr(), &fr, r, false), 0, "{name} R={r}");
            gpu.sync();
            let got = fr.host();
            for (fi, (field, w)) in spec.iter().enumerate() {
                for row in 0..r {
                    assert!(got[fi][row * w..(row + 1) * w] == want[row][fi][..],
                            "{name} R={r} row={row} field={field}: differs bitwise from the m = 1 reference");
                }
                assert!(got[fi][r * w..].iter().all(|&v| v == 0x7fa5_a5a5), "{name} R={r} field={field}: wrote past R");
            }
        }
        assert_eq!(call(x.as_ptr(), &fr, 0, false), -4, "{name} R=0");
        assert_eq!(call(x.as_ptr(), &fr, RM + 1, false), -4, "{name} R=33");
        println!("DF2B-REF KR-K1a {name}: R 1/4/6/11/21/32 bitwise == m=1 per row");
    };

    // Q4_K gate/up + Q5_K down.
    {
        let (gd, gdm, gsc, gqs) = (df2b_up(&gpu, &halfs(nbg, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbg, -3.5, &mut rng)),
                                   df2b_up(&gpu, &bytes(nbg * 12, &mut rng)), df2b_up(&gpu, &bytes(nbg * 128, &mut rng)));
        let (ud, udm, usc, uqs) = (df2b_up(&gpu, &halfs(nbg, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbg, -3.5, &mut rng)),
                                   df2b_up(&gpu, &bytes(nbg * 12, &mut rng)), df2b_up(&gpu, &bytes(nbg * 128, &mut rng)));
        let (dd, ddm, dsc) = (df2b_up(&gpu, &halfs(nbd, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbd, -3.5, &mut rng)),
                              df2b_up(&gpu, &bytes(nbd * 12, &mut rng)));
        let (dqh, dqs) = (df2b_up(&gpu, &bytes(nbd * 32, &mut rng)), df2b_up(&gpu, &bytes(nbd * 128, &mut rng)));
        let mut spec = base.clone();
        spec.extend([("sha", F), ("ssc", 1), ("xr", H)]);
        check("q4k", spec, &|xq, f, m, reference| unsafe {
            if reference {
                q::laiath_qwen4moe_moe_q4k_decode(xq, router_bf16.as_ptr(), gd.as_ptr(), gdm.as_ptr(), gsc.as_ptr(),
                    gqs.as_ptr(), ud.as_ptr(), udm.as_ptr(), usc.as_ptr(), uqs.as_ptr(), dd.as_ptr(), ddm.as_ptr(),
                    dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(), suv.as_ptr(),
                    sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"), f.f("idx") as *mut i32,
                    f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), hd, ff, ne, kk)
            } else {
                rr::laiath_qwen4moe_moe_q4k_rrow_dgpu(xq, router_bf16.as_ptr(), gd.as_ptr(), gdm.as_ptr(), gsc.as_ptr(),
                    gqs.as_ptr(), ud.as_ptr(), udm.as_ptr(), usc.as_ptr(), uqs.as_ptr(), dd.as_ptr(), ddm.as_ptr(),
                    dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(), suv.as_ptr(),
                    sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"), f.f("idx") as *mut i32,
                    f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), hd, ff, ne, kk, m as i32)
            }
        });
    }
    // IQ4_XS gate/up (136 B blocks, f16 d in bytes 0..2) + Q5_K down.
    {
        let iq4 = |rng: &mut Df2bRng| {
            let mut b = bytes(nbg * 136, rng);
            let d = halfs(nbg, -3.0, rng);
            for (k, dv) in d.iter().enumerate() {
                b[k * 136..k * 136 + 2].copy_from_slice(&dv.to_le_bytes());
            }
            df2b_up(&gpu, &b)
        };
        let (gx, ux) = (iq4(&mut rng), iq4(&mut rng));
        let (dd, ddm, dsc) = (df2b_up(&gpu, &halfs(nbd, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbd, -3.5, &mut rng)),
                              df2b_up(&gpu, &bytes(nbd * 12, &mut rng)));
        let (dqh, dqs) = (df2b_up(&gpu, &bytes(nbd * 32, &mut rng)), df2b_up(&gpu, &bytes(nbd * 128, &mut rng)));
        let mut spec = base.clone();
        spec.extend([("sha", F), ("ssc", 1)]);
        check("iq4xs", spec, &|xq, f, m, reference| unsafe {
            if reference {
                q::laiath_qwen4moe_moe_iq4xs_decode(xq, router.as_ptr(), gx.as_ptr(), ux.as_ptr(), dd.as_ptr(),
                    ddm.as_ptr(), dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), hd, ff, ne, kk)
            } else {
                rr::laiath_qwen4moe_moe_iq4xs_rrow_dgpu(xq, router.as_ptr(), gx.as_ptr(), ux.as_ptr(), dd.as_ptr(),
                    ddm.as_ptr(), dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), hd, ff, ne, kk, m as i32)
            }
        });
    }
    // Q5_K gate/up + Q6_K down (ql 128, qh 64, scales 16 i8, d f16 per block).
    {
        let w5 = |rng: &mut Df2bRng| {
            (df2b_up(&gpu, &halfs(nbg, -3.0, rng)), df2b_up(&gpu, &halfs(nbg, -3.5, rng)), df2b_up(&gpu, &bytes(nbg * 12, rng)),
             df2b_up(&gpu, &bytes(nbg * 32, rng)), df2b_up(&gpu, &bytes(nbg * 128, rng)))
        };
        let (g, u) = (w5(&mut rng), w5(&mut rng));
        let (dql, dqh) = (df2b_up(&gpu, &bytes(nbd * 128, &mut rng)), df2b_up(&gpu, &bytes(nbd * 64, &mut rng)));
        let dsc = df2b_up(&gpu, &i8s(nbd * 16, &mut rng));
        let dd = df2b_up(&gpu, &halfs(nbd, -3.0, &mut rng));
        let mut spec = base.clone();
        spec.extend([("sha", F), ("ssc", 1), ("xr", H), ("xs", H / 32)]);
        check("q5k", spec, &|xq, f, m, reference| unsafe {
            if reference {
                q::laiath_qwen4moe_moe_q5k_decode(xq, router_bf16.as_ptr(), g.0.as_ptr(), g.1.as_ptr(), g.2.as_ptr(),
                    g.3.as_ptr(), g.4.as_ptr(), u.0.as_ptr(), u.1.as_ptr(), u.2.as_ptr(), u.3.as_ptr(), u.4.as_ptr(),
                    dql.as_ptr(), dqh.as_ptr(), dsc.as_ptr(), dd.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), f.f("xs"),
                    ctr.as_mut_ptr(), hd, ff, ne, kk)
            } else {
                rr::laiath_qwen4moe_moe_q5k_rrow_dgpu(xq, router_bf16.as_ptr(), g.0.as_ptr(), g.1.as_ptr(), g.2.as_ptr(),
                    g.3.as_ptr(), g.4.as_ptr(), u.0.as_ptr(), u.1.as_ptr(), u.2.as_ptr(), u.3.as_ptr(), u.4.as_ptr(),
                    dql.as_ptr(), dqh.as_ptr(), dsc.as_ptr(), dd.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), f.f("xs"),
                    ctr.as_mut_ptr(), hd, ff, ne, kk, m as i32)
            }
        });
    }
    // MTP block all-Q5_K MoE (reference: the solo entry's m = 1 call).
    {
        let w5 = |nb: usize, rng: &mut Df2bRng| {
            [df2b_up(&gpu, &halfs(nb, -3.0, rng).iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>()),
             df2b_up(&gpu, &halfs(nb, -3.5, rng).iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>()),
             df2b_up(&gpu, &bytes(nb * 12, rng)), df2b_up(&gpu, &bytes(nb * 32, rng)), df2b_up(&gpu, &bytes(nb * 128, rng))]
        };
        let w = [w5(nbg, &mut rng), w5(nbg, &mut rng), w5(nbd, &mut rng), w5(F * H / 256, &mut rng),
                 w5(F * H / 256, &mut rng), w5(H * F / 256, &mut rng)];
        let v = |i: usize| Q5View {
            d: w[i][0].as_ptr(), dmin: w[i][1].as_ptr(), sc: w[i][2].as_ptr(), qh: w[i][3].as_ptr(), qs: w[i][4].as_ptr(),
        };
        let mut spec = base.clone();
        spec.extend([("sh_gate", F), ("sh_up", F), ("sh_act", F), ("sh_scalar", 1)]);
        check("mtp_q5k", spec, &|xq, f, m, reference| unsafe {
            let s = MtpMoeScratch {
                logits: f.f("logits"), idx: f.f("idx") as *mut i32, wgt: f.f("wgt"), sh_gate: f.f("sh_gate"),
                sh_up: f.f("sh_up"), sh_act: f.f("sh_act"), sh_scalar: f.f("sh_scalar"), act: f.f("act"),
                ctr: ctr.as_mut_ptr(),
            };
            if reference {
                laiath_qwen4moe_mtp_moe_q5k([v(0), v(1), v(2)], [v(3), v(4), v(5)], router.as_ptr(), gis.as_ptr(), xq,
                    f.f("out"), 1, s, hd, ff, ne, kk)
            } else {
                rr::laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu([v(0), v(1), v(2)], [v(3), v(4), v(5)], router.as_ptr(),
                    gis.as_ptr(), xq, f.f("out"), m as i32, s, hd, ff, ne, kk)
            }
        });
    }
    println!("*** PASS test_q4m_df2b_moe_rrow_vs_m1_per_row ***");
}

/// `laiath_qwen4moe_moe_q4k_rrow_dgpu` after the S2/perf round-4 port (KO node 7: one-pass L1 with one router ticket,
/// persistent L2 item loop, L3 T3 = 4 tile with one scale-byte load): EVERY R in 6..=32 (every L1 chunk count, every
/// L2 RC band, both L3 tiles, the R <= 8 / > 8 switch), one call over rows 0 .. R-1, every per-row field (out, logits,
/// idx, wgt, act, sha, ssc, xr) bitwise equal to the m = 1 kernel `laiath_qwen4moe_moe_q4k_decode` on that row alone,
/// rows >= R untouched. Distinct per-row inputs: DFlash2-like sessions of 8, 8, 6 and 7 near-identical rows (rows
/// 0..29: experts held by 6..8 rows, so the L2 covered-row loop runs several pair passes plus an odd single; checked on
/// the reference idx), rows 29..32 independent (one-row body), row 31 all NaN (the expert-0 top-8 fallback, a
/// repeated expert inside one row). The R values run in a shuffled order so the router ticket is reused across
/// different router WG counts.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4m_df2b_moe_q4k_rrow_every_r_vs_m1() {
    use laiath_kernels::qwen4moe as q;
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const RM: usize = rr::MOE_RROW_R_MAX;
    const NAN_ROW: usize = 31;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2bRng(0xD2B_C0DE_04A7);
    let bytes = |n: usize, rng: &mut Df2bRng| -> Vec<u8> { (0..n).map(|_| (rng.sym(1.0) * 127.0 + 128.0) as u8).collect() };
    let halfs = |n: usize, lo: f32, rng: &mut Df2bRng| -> Vec<u16> {
        (0..n).map(|_| half::f16::from_f32(10f32.powf(lo + 0.5 + 0.5 * rng.sym(1.0))).to_bits()).collect()
    };
    let i8s = |n: usize, rng: &mut Df2bRng| -> Vec<i8> { (0..n).map(|_| rng.sym(127.0) as i8).collect() };
    let mut xh = df2b_session_rows(&mut rng, H, RM, &DF2B_SESS_WIDTHS);
    xh[NAN_ROW * H..(NAN_ROW + 1) * H].iter_mut().for_each(|v| *v = f32::NAN);
    let x = df2b_up(&gpu, &xh);
    let sgs = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sus = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sds = df2b_up(&gpu, &halfs(H * F / 32, -3.0, &mut rng));
    let (sgv, suv, sdv) = (df2b_up(&gpu, &i8s(F * H, &mut rng)), df2b_up(&gpu, &i8s(F * H, &mut rng)),
                           df2b_up(&gpu, &i8s(H * F, &mut rng)));
    let gis = df2b_up(&gpu, &rng.vec(H, 0.03));
    let router_bf16 = df2b_up(&gpu, &rng.vec(E * H, 0.035).iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>());
    let (nbg, nbd) = (E * F * (H / 256), E * H * (F / 256));
    let (gd, gdm, gsc, gqs) = (df2b_up(&gpu, &halfs(nbg, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbg, -3.5, &mut rng)),
                               df2b_up(&gpu, &bytes(nbg * 12, &mut rng)), df2b_up(&gpu, &bytes(nbg * 128, &mut rng)));
    let (ud, udm, usc, uqs) = (df2b_up(&gpu, &halfs(nbg, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbg, -3.5, &mut rng)),
                               df2b_up(&gpu, &bytes(nbg * 12, &mut rng)), df2b_up(&gpu, &bytes(nbg * 128, &mut rng)));
    let (dd, ddm, dsc) = (df2b_up(&gpu, &halfs(nbd, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbd, -3.5, &mut rng)),
                          df2b_up(&gpu, &bytes(nbd * 12, &mut rng)));
    let (dqh, dqs) = (df2b_up(&gpu, &bytes(nbd * 32, &mut rng)), df2b_up(&gpu, &bytes(nbd * 128, &mut rng)));
    let (hd, ff, ne, kk) = (H as i32, F as i32, E as i32, K as i32);
    let spec = vec![("out", H), ("logits", E), ("idx", K), ("wgt", K), ("act", K * F), ("sha", F), ("ssc", 1), ("xr", H)];
    let call = |xq: *const f32, f: &K1aFields, m: usize, reference: bool| -> i32 {
        unsafe {
            if reference {
                q::laiath_qwen4moe_moe_q4k_decode(xq, router_bf16.as_ptr(), gd.as_ptr(), gdm.as_ptr(), gsc.as_ptr(),
                    gqs.as_ptr(), ud.as_ptr(), udm.as_ptr(), usc.as_ptr(), uqs.as_ptr(), dd.as_ptr(), ddm.as_ptr(),
                    dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(), suv.as_ptr(),
                    sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"), f.f("idx") as *mut i32,
                    f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), hd, ff, ne, kk)
            } else {
                rr::laiath_qwen4moe_moe_q4k_rrow_dgpu(xq, router_bf16.as_ptr(), gd.as_ptr(), gdm.as_ptr(), gsc.as_ptr(),
                    gqs.as_ptr(), ud.as_ptr(), udm.as_ptr(), usc.as_ptr(), uqs.as_ptr(), dd.as_ptr(), ddm.as_ptr(),
                    dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(), suv.as_ptr(),
                    sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"), f.f("idx") as *mut i32,
                    f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), hd, ff, ne, kk, m as i32)
            }
        }
    };
    let f1 = K1aFields::new(&gpu, 1, &spec);
    let mut want: Vec<Vec<Vec<u32>>> = Vec::with_capacity(RM);
    for t in 0..RM {
        f1.poison();
        assert_eq!(call(unsafe { x.as_ptr().add(t * H) }, &f1, 1, true), 0, "m=1 reference row {t}");
        gpu.sync();
        want.push(f1.host());
    }
    let idx_of = |row: usize| -> Vec<i32> { want[row][2].iter().map(|&v| v as i32).collect() };
    let cov = df2b_expert_holders(&(0..RM).map(idx_of).collect::<Vec<_>>());
    println!("DF2B-REF q4k rrow coverage: {cov}");
    let fr = K1aFields::new(&gpu, RM, &spec);
    // 6..=32 in a fixed shuffled order (the chunk count / router WG count changes between consecutive calls).
    let mut rs: Vec<usize> = (6..=RM).collect();
    for i in (1..rs.len()).rev() {
        let j = (((rng.sym(1.0) + 1.0) * 0.5 * (i + 1) as f32) as usize).min(i);
        rs.swap(i, j);
    }
    for &r in &rs {
        fr.poison();
        assert_eq!(call(x.as_ptr(), &fr, r, false), 0, "R={r}");
        gpu.sync();
        let got = fr.host();
        for (fi, (field, w)) in spec.iter().enumerate() {
            for row in 0..r {
                assert!(got[fi][row * w..(row + 1) * w] == want[row][fi][..],
                        "R={r} row={row} field={field}: differs bitwise from the m = 1 reference");
            }
            assert!(got[fi][r * w..].iter().all(|&v| v == 0x7fa5_a5a5), "R={r} field={field}: wrote past R");
        }
    }
    println!("DF2B-REF q4k rrow (KO node 7): R 6..=32 ({rs:?}) bitwise == m=1 per row, rows >= R untouched");
    println!("*** PASS test_q4m_df2b_moe_q4k_rrow_every_r_vs_m1 ***");
}

/// `laiath_qwen4moe_moe_q5k_rrow_dgpu` after the S2/perf round-5 port (KO node 7: one-pass L1 with one router ticket and
/// the device-built owner list, persistent L2 item loop with q5chain in the one-covered-row body, dword scale decode;
/// L3 unchanged): EVERY R in 2..=32 (the delegated R <= 10 band and every L1 chunk count of the R >= 11 path), one call
/// over rows 0 .. R-1, every per-row field (out, logits, idx, wgt, act, sha, ssc, xr, xs) bitwise equal to the m = 1
/// kernel `laiath_qwen4moe_moe_q5k_decode` on that row alone, rows >= R untouched, the ticket words zero after every
/// call. Distinct per-row inputs in DFlash2-like sessions of 8, 8, 6 and 7 near-identical rows (rows 0..29: experts held
/// by 6..8 rows, so the L2 covered-row loop runs a second CH = 5 chunk; checked on the reference idx, below), rows 29..32
/// independent (experts held by one row: the one-row body), row 31 all NaN (the expert-0 top-8 fallback, a repeated
/// expert inside one row). The R values run in a shuffled order so the router ticket and the owner list are reused
/// across different router WG counts. The delegated band is bit-equal to m = 1 only with the exact verify kernels,
/// requested through `q4m_exact_verify_or_child`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4m_df2b_moe_q5k_rrow_every_r_vs_m1() {
    use laiath_kernels::qwen4moe as q;
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const RM: usize = rr::MOE_RROW_R_MAX;
    const NAN_ROW: usize = 31;
    if !q4m_exact_verify_or_child("test_q4m_df2b_moe_q5k_rrow_every_r_vs_m1") {
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2bRng(0xD2B_C0DE_05A7);
    let bytes = |n: usize, rng: &mut Df2bRng| -> Vec<u8> { (0..n).map(|_| (rng.sym(1.0) * 127.0 + 128.0) as u8).collect() };
    let halfs = |n: usize, lo: f32, rng: &mut Df2bRng| -> Vec<u16> {
        (0..n).map(|_| half::f16::from_f32(10f32.powf(lo + 0.5 + 0.5 * rng.sym(1.0))).to_bits()).collect()
    };
    let i8s = |n: usize, rng: &mut Df2bRng| -> Vec<i8> { (0..n).map(|_| rng.sym(127.0) as i8).collect() };
    let mut xh = df2b_session_rows(&mut rng, H, RM, &DF2B_SESS_WIDTHS);
    xh[NAN_ROW * H..(NAN_ROW + 1) * H].iter_mut().for_each(|v| *v = f32::NAN);
    let x = df2b_up(&gpu, &xh);
    let sgs = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sus = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sds = df2b_up(&gpu, &halfs(H * F / 32, -3.0, &mut rng));
    let (sgv, suv, sdv) = (df2b_up(&gpu, &i8s(F * H, &mut rng)), df2b_up(&gpu, &i8s(F * H, &mut rng)),
                           df2b_up(&gpu, &i8s(H * F, &mut rng)));
    let gis = df2b_up(&gpu, &rng.vec(H, 0.03));
    let router_bf16 = df2b_up(&gpu, &rng.vec(E * H, 0.035).iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>());
    let (nbg, nbd) = (E * F * (H / 256), E * H * (F / 256));
    // Q5_K gate/up (d, dmin, scales 12 B, qh 32 B, qs 128 B per block) + Q6_K down (ql 128, qh 64, scales 16 i8, d f16).
    let w5 = |rng: &mut Df2bRng| {
        (df2b_up(&gpu, &halfs(nbg, -3.0, rng)), df2b_up(&gpu, &halfs(nbg, -3.5, rng)), df2b_up(&gpu, &bytes(nbg * 12, rng)),
         df2b_up(&gpu, &bytes(nbg * 32, rng)), df2b_up(&gpu, &bytes(nbg * 128, rng)))
    };
    let (g, u) = (w5(&mut rng), w5(&mut rng));
    let (dql, dqh) = (df2b_up(&gpu, &bytes(nbd * 128, &mut rng)), df2b_up(&gpu, &bytes(nbd * 64, &mut rng)));
    let dsc = df2b_up(&gpu, &i8s(nbd * 16, &mut rng));
    let dd = df2b_up(&gpu, &halfs(nbd, -3.0, &mut rng));
    let ctr = df2b_up(&gpu, &vec![0u32; 2 * RM]);
    let (hd, ff, ne, kk) = (H as i32, F as i32, E as i32, K as i32);
    let spec = vec![("out", H), ("logits", E), ("idx", K), ("wgt", K), ("act", K * F), ("sha", F), ("ssc", 1), ("xr", H),
                    ("xs", H / 32)];
    let call = |xq: *const f32, f: &K1aFields, m: usize, reference: bool| -> i32 {
        unsafe {
            if reference {
                q::laiath_qwen4moe_moe_q5k_decode(xq, router_bf16.as_ptr(), g.0.as_ptr(), g.1.as_ptr(), g.2.as_ptr(),
                    g.3.as_ptr(), g.4.as_ptr(), u.0.as_ptr(), u.1.as_ptr(), u.2.as_ptr(), u.3.as_ptr(), u.4.as_ptr(),
                    dql.as_ptr(), dqh.as_ptr(), dsc.as_ptr(), dd.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), f.f("xs"),
                    ctr.as_mut_ptr(), hd, ff, ne, kk)
            } else {
                rr::laiath_qwen4moe_moe_q5k_rrow_dgpu(xq, router_bf16.as_ptr(), g.0.as_ptr(), g.1.as_ptr(), g.2.as_ptr(),
                    g.3.as_ptr(), g.4.as_ptr(), u.0.as_ptr(), u.1.as_ptr(), u.2.as_ptr(), u.3.as_ptr(), u.4.as_ptr(),
                    dql.as_ptr(), dqh.as_ptr(), dsc.as_ptr(), dd.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), f.f("xr"), f.f("xs"),
                    ctr.as_mut_ptr(), hd, ff, ne, kk, m as i32)
            }
        }
    };
    let f1 = K1aFields::new(&gpu, 1, &spec);
    let mut want: Vec<Vec<Vec<u32>>> = Vec::with_capacity(RM);
    for t in 0..RM {
        f1.poison();
        assert_eq!(call(unsafe { x.as_ptr().add(t * H) }, &f1, 1, true), 0, "m=1 reference row {t}");
        gpu.sync();
        want.push(f1.host());
    }
    // Coverage of the L2 chunk loop: experts held by more than CH = 5 rows (a second covered-row chunk) and by one row.
    let idx_of = |row: usize| -> Vec<i32> { want[row][2].iter().map(|&v| v as i32).collect() };
    let cov = df2b_expert_holders(&(0..RM).map(idx_of).collect::<Vec<_>>());
    println!("DF2B-REF q5k rrow coverage: {cov}");
    let fr = K1aFields::new(&gpu, RM, &spec);
    // 2..=32 in a fixed shuffled order (the chunk count / router WG count / route band changes between calls).
    let mut rs: Vec<usize> = (2..=RM).collect();
    for i in (1..rs.len()).rev() {
        let j = (((rng.sym(1.0) + 1.0) * 0.5 * (i + 1) as f32) as usize).min(i);
        rs.swap(i, j);
    }
    for &r in &rs {
        fr.poison();
        assert_eq!(call(x.as_ptr(), &fr, r, false), 0, "R={r}");
        gpu.sync();
        let got = fr.host();
        for (fi, (field, w)) in spec.iter().enumerate() {
            for row in 0..r {
                assert!(got[fi][row * w..(row + 1) * w] == want[row][fi][..],
                        "R={r} row={row} field={field}: differs bitwise from the m = 1 reference");
            }
            assert!(got[fi][r * w..].iter().all(|&v| v == 0x7fa5_a5a5), "R={r} field={field}: wrote past R");
        }
        assert!(df2b_dn(&ctr, 2 * RM).iter().all(|&v| v == 0), "R={r}: ticket words not zero after the call");
    }
    println!("DF2B-REF q5k rrow (KO node 7): R 2..=32 ({rs:?}) bitwise == m=1 per row, rows >= R untouched, ctr zero");
    println!("*** PASS test_q4m_df2b_moe_q5k_rrow_every_r_vs_m1 ***");
}

/// `laiath_qwen4moe_moe_iq4xs_rrow_dgpu` after the S2/perf round-6 port (KO node 4: multi-row single-pass L1, top-8
/// launch building the device owner list, persistent L2 over (owner, 8-row ffn tile) items with NWG2 = 512, L3 Q5_K
/// decode diet): EVERY R in 2..=32 (the delegated R <= 3 band and every L1 chunk count of the R >= 4 path), one call
/// over rows 0 .. R-1, every per-row field (out, logits, idx, wgt, act, sha, ssc) bitwise equal to the m = 1 kernel
/// `laiath_qwen4moe_moe_iq4xs_decode` on that row alone, rows >= R untouched. Input set A: DFlash2-like sessions of 8, 8,
/// 6 and 7 near-identical rows (rows 0..29: experts held by 6..8 rows, so the L2 covered-row loop runs a second CH = 5
/// chunk; checked on the reference idx), rows 29..32 independent (experts held by one row: the one-row body), row 31 all
/// NaN (the expert-0 top-8 fallback, a repeated expert inside one row). The R values run in a shuffled order so the
/// owner list is reused across different L1 chunk counts and expert unions. Input set B: one session of 32
/// near-identical rows (experts held by more than 2 * CH rows: three or more chunk passes up to the full 32-row mask)
/// at R in {4, 11, 16, 23, 32}. The delegated band is bit-equal to m = 1 only with the exact verify kernels, requested
/// through `q4m_exact_verify_or_child`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4m_df2b_moe_iq4xs_rrow_every_r_vs_m1() {
    use laiath_kernels::qwen4moe as q;
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const RM: usize = rr::MOE_RROW_R_MAX;
    const NAN_ROW: usize = 31;
    if !q4m_exact_verify_or_child("test_q4m_df2b_moe_iq4xs_rrow_every_r_vs_m1") {
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Df2bRng(0xD2B_C0DE_06A4);
    let bytes = |n: usize, rng: &mut Df2bRng| -> Vec<u8> { (0..n).map(|_| (rng.sym(1.0) * 127.0 + 128.0) as u8).collect() };
    let halfs = |n: usize, lo: f32, rng: &mut Df2bRng| -> Vec<u16> {
        (0..n).map(|_| half::f16::from_f32(10f32.powf(lo + 0.5 + 0.5 * rng.sym(1.0))).to_bits()).collect()
    };
    let i8s = |n: usize, rng: &mut Df2bRng| -> Vec<i8> { (0..n).map(|_| rng.sym(127.0) as i8).collect() };
    let mut xa = df2b_session_rows(&mut rng, H, RM, &DF2B_SESS_WIDTHS);
    xa[NAN_ROW * H..(NAN_ROW + 1) * H].iter_mut().for_each(|v| *v = f32::NAN);
    let xb = df2b_session_rows(&mut rng, H, RM, &[RM]);
    let sgs = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sus = df2b_up(&gpu, &halfs(F * H / 32, -3.0, &mut rng));
    let sds = df2b_up(&gpu, &halfs(H * F / 32, -3.0, &mut rng));
    let (sgv, suv, sdv) = (df2b_up(&gpu, &i8s(F * H, &mut rng)), df2b_up(&gpu, &i8s(F * H, &mut rng)),
                           df2b_up(&gpu, &i8s(H * F, &mut rng)));
    let gis = df2b_up(&gpu, &rng.vec(H, 0.03));
    let router = df2b_up(&gpu, &rng.vec(E * H, 0.035));
    let (nbg, nbd) = (E * F * (H / 256), E * H * (F / 256));
    // IQ4_XS gate/up (136 B blocks, f16 d in bytes 0..2) + Q5_K down (d, dmin, scales 12 B, qh 32 B, qs 128 B).
    let iq4 = |rng: &mut Df2bRng| {
        let mut b = bytes(nbg * 136, rng);
        let d = halfs(nbg, -3.0, rng);
        for (k, dv) in d.iter().enumerate() {
            b[k * 136..k * 136 + 2].copy_from_slice(&dv.to_le_bytes());
        }
        df2b_up(&gpu, &b)
    };
    let (gx, ux) = (iq4(&mut rng), iq4(&mut rng));
    let (dd, ddm, dsc) = (df2b_up(&gpu, &halfs(nbd, -3.0, &mut rng)), df2b_up(&gpu, &halfs(nbd, -3.5, &mut rng)),
                          df2b_up(&gpu, &bytes(nbd * 12, &mut rng)));
    let (dqh, dqs) = (df2b_up(&gpu, &bytes(nbd * 32, &mut rng)), df2b_up(&gpu, &bytes(nbd * 128, &mut rng)));
    let (hd, ff, ne, kk) = (H as i32, F as i32, E as i32, K as i32);
    let spec = vec![("out", H), ("logits", E), ("idx", K), ("wgt", K), ("act", K * F), ("sha", F), ("ssc", 1)];
    let call = |xq: *const f32, f: &K1aFields, m: usize, reference: bool| -> i32 {
        unsafe {
            if reference {
                q::laiath_qwen4moe_moe_iq4xs_decode(xq, router.as_ptr(), gx.as_ptr(), ux.as_ptr(), dd.as_ptr(),
                    ddm.as_ptr(), dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), hd, ff, ne, kk)
            } else {
                rr::laiath_qwen4moe_moe_iq4xs_rrow_dgpu(xq, router.as_ptr(), gx.as_ptr(), ux.as_ptr(), dd.as_ptr(),
                    ddm.as_ptr(), dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr(), sus.as_ptr(),
                    suv.as_ptr(), sds.as_ptr(), sdv.as_ptr(), gis.as_ptr(), f.f("out"), f.f("logits"),
                    f.f("idx") as *mut i32, f.f("wgt"), f.f("act"), f.f("sha"), f.f("ssc"), hd, ff, ne, kk, m as i32)
            }
        }
    };
    let f1 = K1aFields::new(&gpu, 1, &spec);
    let fr = K1aFields::new(&gpu, RM, &spec);
    // m = 1 reference of every row of one input set, then each R of `rs` checked per row; returns the max holders.
    let run_set = |tag: &str, xh: &[f32], rs: &[usize]| -> usize {
        let x = df2b_up(&gpu, xh);
        let mut want: Vec<Vec<Vec<u32>>> = Vec::with_capacity(RM);
        for t in 0..RM {
            f1.poison();
            assert_eq!(call(unsafe { x.as_ptr().add(t * H) }, &f1, 1, true), 0, "{tag} m=1 reference row {t}");
            gpu.sync();
            want.push(f1.host());
        }
        let idx: Vec<Vec<i32>> = (0..RM).map(|row| want[row][2].iter().map(|&v| v as i32).collect()).collect();
        let mut cnt = std::collections::BTreeMap::<i32, usize>::new();
        for row in &idx {
            let mut v = row.clone();
            v.sort();
            v.dedup();
            for e in v {
                *cnt.entry(e).or_insert(0) += 1;
            }
        }
        let max_holders = cnt.values().copied().max().unwrap_or(0);
        if tag == "A" {
            println!("DF2B-REF iq4xs rrow coverage A: {}", df2b_expert_holders(&idx));
        }
        for &r in rs {
            fr.poison();
            assert_eq!(call(x.as_ptr(), &fr, r, false), 0, "{tag} R={r}");
            gpu.sync();
            let got = fr.host();
            for (fi, (field, w)) in spec.iter().enumerate() {
                for row in 0..r {
                    assert!(got[fi][row * w..(row + 1) * w] == want[row][fi][..],
                            "{tag} R={r} row={row} field={field}: differs bitwise from the m = 1 reference");
                }
                assert!(got[fi][r * w..].iter().all(|&v| v == 0x7fa5_a5a5), "{tag} R={r} field={field}: wrote past R");
            }
        }
        max_holders
    };
    // Set A: 2..=32 in a fixed shuffled order (the L1 chunk count / expert union / route band changes between calls).
    let mut rs: Vec<usize> = (2..=RM).collect();
    for i in (1..rs.len()).rev() {
        let j = (((rng.sym(1.0) + 1.0) * 0.5 * (i + 1) as f32) as usize).min(i);
        rs.swap(i, j);
    }
    let mha = run_set("A", &xa, &rs);
    assert!(mha > 5, "A: no expert held by more than 5 rows (max {mha}): second L2 chunk not reached");
    println!("DF2B-REF iq4xs rrow (KO node 4) A: R 2..=32 ({rs:?}) == m=1 per row, rows >= R untouched, max holders {mha}");
    // Set B: one 32-row session, experts held by more than 2 * CH = 10 rows (three or more L2 chunk passes).
    let rb = [16usize, 4, 32, 11, 23];
    let mh = run_set("B", &xb, &rb);
    assert!(mh > 10, "B: no expert held by more than 10 rows (max {mh}): third L2 chunk not reached");
    println!("DF2B-REF iq4xs rrow (KO node 4) B: R {rb:?} bitwise == m=1 per row (max rows per expert {mh})");
    println!("*** PASS test_q4m_df2b_moe_iq4xs_rrow_every_r_vs_m1 ***");
}

// WP-S1q27d (KH1-A, task 12-11-qwen38-flash-iq2-mtp): `laiath_esimd_hc_combine_norm{,_rms}` after the KH1-A change,
// at both shipped widths (n_embd 2048 = qwen4moe NCH 4, 2560 = qwen4exp NCH 5), every mode, m in {1, 3, 5, 64},
// vs an f64 CPU oracle: cosine >= 0.9999 on res / xn / inj; the rms_out contract (xn == (res * rms) * gamma bit for
// bit); xn_bf16 == RNE(xn_f32); NORM_ONLY leaves res untouched; INIT res == block_out bit for bit.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_hc_combine_norm_kh1a_vs_cpu_ref() {
    use laiath_kernels::hc_mix as k5;
    let Ok(gpu) = GpuDevice::init() else {
        eprintln!("SKIP: no GPU");
        return;
    };
    const HC: usize = 4;
    let eps = 1e-6f32;
    for &h in &[2048usize, 2560] {
        let w = HC * h;
        let gamma: Vec<f32> = hc_f32s(w, 0.3, 0xC4 + h as u64).iter().map(|g| 1.0 + g).collect();
        let winj: Vec<u16> = hc_f32s(HC * w, 0.02, 0xC5 + h as u64).iter().map(|&v| hc_bf16_rne(v)).collect();
        let (d_g, d_wi) = (hc_up(&gpu, &gamma), hc_up(&gpu, &winj));
        for &m in &[1usize, 3, 5, 64] {
            let res0 = hc_f32s(m * w, 1.0, 0xC1 + m as u64);
            let bo = hc_f32s(m * h, 0.5, 0xC2 + m as u64);
            let inj_prev = hc_f32s(m * HC, 2.0, 0xC3 + m as u64);
            let (d_bo, d_ip) = (hc_up(&gpu, &bo), hc_up(&gpu, &inj_prev));
            for &mode in &[k5::HC_MODE_NORM_ONLY, k5::HC_MODE_COMBINE, k5::HC_MODE_INIT] {
                let d_res = hc_up(&gpu, &res0);
                let (d_xn, d_inj, d_rms) = (hc_up(&gpu, &vec![0f32; m * w]), hc_up(&gpu, &vec![0f32; m * HC]), hc_up(&gpu, &vec![0f32; m * HC]));
                let d_xb = hc_up(&gpu, &vec![0u16; m * w]);
                let rc = unsafe {
                    k5::laiath_esimd_hc_combine_norm_rms(mode, d_res.as_mut_ptr(), d_bo.as_ptr(), d_ip.as_ptr(), d_g.as_ptr(),
                        d_wi.as_ptr(), d_xn.as_mut_ptr(), d_xb.as_mut_ptr(), d_inj.as_mut_ptr(), d_rms.as_mut_ptr(),
                        m as i32, HC as i32, h as i32, eps)
                };
                assert_eq!(rc, 0, "laiath_esimd_hc_combine_norm_rms h={h} m={m} mode={mode}");
                let (g_res, g_xn, g_inj, g_rms) = (hc_d2h(&gpu, &d_res, m * w), hc_d2h(&gpu, &d_xn, m * w), hc_d2h(&gpu, &d_inj, m * HC), hc_d2h(&gpu, &d_rms, m * HC));
                let mut g_xb = vec![0u16; m * w];
                d_xb.copy_to_host(&mut g_xb).expect("d2h");
                let (mut o_res, mut o_xn, mut o_inj) = (vec![0f64; m * w], vec![0f64; m * w], vec![0f64; m * HC]);
                for t in 0..m {
                    for s in 0..HC {
                        let wgt = 2.0 / (1.0 + (-(inj_prev[t * HC + s] as f64) / 4.0).exp());
                        let mut ss = 0f64;
                        for j in 0..h {
                            let i = t * w + s * h + j;
                            let r = match mode {
                                k5::HC_MODE_INIT => bo[t * h + j] as f64,
                                k5::HC_MODE_COMBINE => res0[i] as f64 + bo[t * h + j] as f64 * wgt,
                                _ => res0[i] as f64,
                            };
                            o_res[i] = r;
                            ss += r * r;
                        }
                        let inv = 1.0 / (ss / h as f64 + eps as f64).sqrt();
                        for j in 0..h {
                            let i = t * w + s * h + j;
                            o_xn[i] = o_res[i] * inv * gamma[s * h + j] as f64;
                            let want = (g_res[i] * g_rms[t * HC + s]) * gamma[s * h + j];
                            assert_eq!(want.to_bits(), g_xn[i].to_bits(), "rms_out contract h={h} m={m} mode={mode} t={t} s={s} j={j}");
                            assert_eq!(hc_bf16_rne(g_xn[i]), g_xb[i], "xn_bf16 != RNE(xn) h={h} m={m} mode={mode} i={i}");
                        }
                    }
                    for k in 0..HC {
                        o_inj[t * HC + k] = (0..w).map(|i| hc_bf16_f(winj[k * w + i]) * o_xn[t * w + i]).sum();
                    }
                }
                if mode == k5::HC_MODE_NORM_ONLY {
                    assert!(g_res.iter().zip(&res0).all(|(a, b)| a.to_bits() == b.to_bits()), "NORM_ONLY wrote res h={h} m={m}");
                }
                if mode == k5::HC_MODE_INIT {
                    for t in 0..m {
                        for s in 0..HC {
                            for j in 0..h {
                                assert_eq!(g_res[t * w + s * h + j].to_bits(), bo[t * h + j].to_bits(), "INIT res != block_out");
                            }
                        }
                    }
                }
                let (c_res, c_xn, c_inj) = (hc_cos(&g_res, &o_res), hc_cos(&g_xn, &o_xn), hc_cos(&g_inj, &o_inj));
                println!("HC-REF kh1a combine_norm h={h} m={m} mode={mode} cos res={c_res:.7} xn={c_xn:.7} inj={c_inj:.7}");
                assert!(c_res >= 0.9999 && c_xn >= 0.9999 && c_inj >= 0.9999, "hc_combine_norm vs oracle h={h} m={m} mode={mode}");
            }
        }
    }
    println!("*** PASS ***");
}

// ---------------------------------------------------------------------------------------------
// KS35b (task 12-11-qwen38-flash-iq2-mtp, plan.md 38.1, RC28): reference tests for the six FFI
// entries of sycl/moe_tier_ops.cpp. Pure data movement / pointer arithmetic, so each device
// result is compared BIT-EXACT with a host reference (logic copied from moe_tier_ops_test.rs and
// moe_cpu_expert_test.rs, whose helpers are not a shared module). Destination buffers carry
// sentinel guard words, so an out-of-bounds write fails the comparison. No skip path: without a
// GPU these tests panic at `GpuDevice::init`. Each prints `GPU_RAN=<device name>` once it holds a
// queue. Filter: `cargo test ... --test pytorch_reference_test moe_tier -- --test-threads=1`.
// ---------------------------------------------------------------------------------------------

const MT_SENTINEL: u8 = 0xA5;
const MT_GUARD_WORD: u64 = 0xA5A5_A5A5_A5A5_A5A5;

/// xorshift64* (same generator and seeding as moe_tier_ops_test.rs `Rng`).
struct MtRng(u64);
impl MtRng {
    fn new(seed: u64) -> Self { MtRng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn fill(&mut self, dst: &mut [u8]) {
        for c in dst.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    /// Normal-range f32 in about [-4, 4] (never zero / denormal).
    fn f32n(&mut self) -> f32 {
        let m = (self.next() >> 40) as u32 & 0x7F_FFFF;
        let e = 125 + (self.next() % 4) as u32;
        let s = (self.next() & 1) as u32;
        f32::from_bits((s << 31) | (e << 23) | m)
    }
}

fn mt_dev_alloc(n: usize) -> *mut u8 {
    let p = laiath_kernels::gpu::raw_malloc_device_only(n);
    assert!(!p.is_null(), "raw_malloc_device_only({n}) returned null");
    p
}
fn mt_h2d(dst: *mut u8, src: &[u8]) {
    assert_eq!(laiath_kernels::gpu::raw_memcpy_h2d(dst, src.as_ptr(), src.len()), 0, "raw_memcpy_h2d");
}
fn mt_d2h(src: *const u8, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    assert_eq!(laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr(), src, n), 0, "raw_memcpy_d2h");
    v
}
fn mt_free(p: *mut u8, n: usize) { laiath_kernels::gpu::raw_free_tracked(p, n); }
fn mt_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn mt_host(h: &laiath_kernels::gpu::HostBuffer) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr(), h.size()) }
}
fn mt_u64s(b: &[u8]) -> Vec<u64> { b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect() }
fn mt_u32s(b: &[u8]) -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }
fn mt_rd_u32(b: &[u8], off: usize) -> u32 { u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) }

/// Host reference of the plain resolve: plane-major `b + off[p]` (0 when b == 0 or idx < 0),
/// hits[idx] += 1 for every entry with b != 0.
fn mt_resolve_ref(table: &[u64], topk: &[i32], offs: &[u64]) -> (Vec<u64>, Vec<u32>) {
    let bases: Vec<u64> = topk.iter().map(|&i| if i >= 0 { table[i as usize] } else { 0 }).collect();
    let ptrs = offs.iter().flat_map(|&o| bases.iter().map(move |&b| if b == 0 { 0 } else { b + o })).collect();
    let mut hits = vec![0u32; table.len()];
    for (&i, &b) in topk.iter().zip(&bases) {
        if b != 0 {
            hits[i as usize] += 1;
        }
    }
    (ptrs, hits)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_tier_ref_prefill_gather_soa() {
    use laiath_kernels::gpu::{laiath_gpu_event_wait_release, laiath_moe_prefill_gather_soa, GatherPlane, HostBuffer};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("GPU_RAN={}", gpu.device_name());
    // 7 experts, alternating VRAM / pinned-host sources. Planes: aligned (uint4 path), unaligned
    // offset + length (byte path), a multi-chunk plane with a tail (> 16 KiB chunk), an empty plane.
    let (n, rec_len) = (7usize, 40 * 1024usize);
    let shape = [(0usize, 4096usize), (3, 1001), (4100, 20_003), (0, 0), (24_576, 8192)];
    let mut planes = Vec::new();
    let mut image = 0usize;
    for (so, l) in shape {
        planes.push(GatherPlane { src_off: so as u64, len: l as u64, dst_off: image as u64 });
        image += n * l + 16; // 16-byte gaps between planes stay sentinel
    }
    let mut recs = vec![0u8; n * rec_len];
    MtRng::new(0x6A7E).fill(&mut recs);
    let vram = mt_dev_alloc(n * rec_len);
    let host = HostBuffer::new(n * rec_len).expect("malloc_host");
    let tab_buf = HostBuffer::new(n * 8).expect("malloc_host");
    let mut tab = vec![0u64; n];
    for e in 0..n {
        let r = &recs[e * rec_len..(e + 1) * rec_len];
        if e % 2 == 0 {
            mt_h2d(unsafe { vram.add(e * rec_len) }, r);
            tab[e] = vram as u64 + (e * rec_len) as u64;
        } else {
            mt_host(&host)[e * rec_len..(e + 1) * rec_len].copy_from_slice(r);
            tab[e] = host.as_ptr() as u64 + (e * rec_len) as u64;
        }
    }
    mt_host(&tab_buf).copy_from_slice(mt_bytes(&tab));
    // Host reference: image[dst_off + e*len + j] = rec_e[src_off + j].
    let mut want = vec![MT_SENTINEL; image];
    for p in &planes {
        let (so, l, d) = (p.src_off as usize, p.len as usize, p.dst_off as usize);
        for e in 0..n {
            want[d + e * l..d + (e + 1) * l].copy_from_slice(&recs[e * rec_len + so..e * rec_len + so + l]);
        }
    }
    let guard = 4096usize;
    let total = guard + image + guard;
    let dst = mt_dev_alloc(total);
    for rep in 0..2 {
        mt_h2d(dst, &vec![MT_SENTINEL; total]);
        gpu.sync();
        let mut ev = 0u64;
        let rc = unsafe {
            laiath_moe_prefill_gather_soa(
                tab_buf.as_ptr() as *const *const u8, n as i32, planes.as_ptr(), planes.len() as i32,
                dst.add(guard), &mut ev,
            )
        };
        assert_eq!(rc, 0, "laiath_moe_prefill_gather_soa rc (rep {rep})");
        assert_ne!(ev, 0, "no completion event (rep {rep})");
        assert_eq!(unsafe { laiath_gpu_event_wait_release(ev) }, 0, "event wait (rep {rep})");
        gpu.sync();
        let got = mt_d2h(dst, total);
        assert!(got[..guard].iter().all(|&b| b == MT_SENTINEL), "rep {rep}: head guard overwritten");
        assert!(got[guard + image..].iter().all(|&b| b == MT_SENTINEL), "rep {rep}: tail guard overwritten");
        if got[guard..guard + image] != want[..] {
            let k = got[guard..].iter().zip(&want).position(|(a, b)| a != b).unwrap();
            panic!("rep {rep}: gather image mismatch at byte {k} of {image}");
        }
    }
    // Rejections: overlapping destination planes and n_planes = 0 submit nothing (event stays 0).
    let overlap = [planes[0], GatherPlane { src_off: 0, len: 64, dst_off: planes[0].dst_off + 8 }];
    for (what, pl) in [("overlap", &overlap[..]), ("n_planes=0", &[][..])] {
        let mut ev = 7u64;
        let rc = unsafe {
            laiath_moe_prefill_gather_soa(tab_buf.as_ptr() as _, n as i32, pl.as_ptr(), pl.len() as i32, dst.add(guard), &mut ev)
        };
        assert_eq!((rc, ev), (-1, 0), "{what}: expected rejection with no event");
    }
    mt_free(dst, total);
    mt_free(vram, n * rec_len);
    println!("MOE-TIER-REF gather_soa planes={} n_experts={n} image_bytes={image} bitexact=1", planes.len());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_tier_ref_resolve_expert_ptrs() {
    use laiath_kernels::gpu::laiath_moe_resolve_expert_ptrs;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("GPU_RAN={}", gpu.device_name());
    let n_exp = 64usize;
    let mut rng = MtRng::new(0xBEEF);
    let mut table: Vec<u64> = (0..n_exp).map(|_| 0x7000_0000_0000 + (rng.next() % (1 << 30)) * 4096).collect();
    table[n_exp - 1] = 0; // unfilled entry: pointers 0, no hit
    let dtab = mt_dev_alloc(n_exp * 8);
    mt_h2d(dtab, mt_bytes(&table));
    let offs: Vec<u64> = (0..13u64).map(|p| p * 0x1_0000 + p * 16).collect();
    for (n_total, n_planes) in [(8usize, 1usize), (24, 13), (40, 4)] {
        let offs_p = &offs[..n_planes];
        let topk: Vec<i32> = (0..n_total)
            .map(|i| if i % 7 == 3 { -1 } else if i % 11 == 5 { (n_exp - 1) as i32 } else { rng.below(n_exp) as i32 })
            .collect();
        let didx = mt_dev_alloc(n_total * 4);
        mt_h2d(didx, mt_bytes(&topk));
        let words = n_planes * n_total + 64;
        let dout = mt_dev_alloc(words * 8);
        mt_h2d(dout, &vec![MT_SENTINEL; words * 8]);
        let dhits = mt_dev_alloc(n_exp * 4);
        mt_h2d(dhits, &vec![0u8; n_exp * 4]);
        gpu.sync();
        let (t, i, o, h) = (dtab as *const u64, didx as *const i32, dout as *mut u64, dhits as *mut u32);
        // Capacity guard: n_total > cap_total -> -1, nothing written.
        let rc = unsafe { laiath_moe_resolve_expert_ptrs(t, i, n_total as i32, offs_p.as_ptr(), n_planes as i32, o, n_total as i32 - 1, h) };
        assert_eq!(rc, -1, "n_total {n_total} > cap_total");
        let rc = unsafe { laiath_moe_resolve_expert_ptrs(t, i, n_total as i32, offs_p.as_ptr(), n_planes as i32, o, n_total as i32, h) };
        assert_eq!(rc, 0, "laiath_moe_resolve_expert_ptrs rc");
        gpu.sync();
        let (want, want_hits) = mt_resolve_ref(&table, &topk, offs_p);
        let got = mt_u64s(&mt_d2h(dout, words * 8));
        assert_eq!(&got[..want.len()], &want[..], "n_total {n_total} planes {n_planes}: pointers");
        assert!(got[want.len()..].iter().all(|&w| w == MT_GUARD_WORD), "n_total {n_total}: write past n_planes * n_total");
        assert_eq!(mt_u32s(&mt_d2h(dhits, n_exp * 4)), want_hits, "n_total {n_total}: hits");
        println!("MOE-TIER-REF resolve n_total={n_total} planes={n_planes} hits={} bitexact=1", want_hits.iter().sum::<u32>());
        for (p, b) in [(didx, n_total * 4), (dout, words * 8), (dhits, n_exp * 4)] {
            mt_free(p, b);
        }
    }
    mt_free(dtab, n_exp * 8);
}

// --- SMOE resolve reference (copied from moe_tier_ops_test.rs `smoe_ref` and its generators) ---

const MT_SMOE_TOP_N: usize = 16;
const MT_SLAB_LO: u64 = 0x1_0000_0000;
const MT_HOST_BASE: u64 = 0x7F00_0000_0000;

fn mt_smoe_rank_cmp(row: &[f32], x: usize, y: usize) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (a, b) = (row[x], row[y]);
    let by_logit = match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.partial_cmp(&a).unwrap(),
    };
    by_logit.then(x.cmp(&y))
}

#[derive(Clone)]
struct MtSmoeCase {
    table: Vec<u64>,
    topk: Vec<i32>,
    logits: Vec<f32>,
    n_experts: usize,
    n_used: usize,
    stride: usize, // 0 = n_experts (the kernel's sentinel)
    lo: u64,
    hi: u64,
    alpha: f32,
}

#[derive(Debug, PartialEq)]
struct MtSmoeOut {
    ptrs: Vec<u64>, // plane-major, n_planes * n_total
    subs: u32,
    host_demand: u32,
    hits: Vec<u32>,
}

/// Substitution rule as a plain sort + linear scan: a host-resident request takes the first
/// VRAM-resident expert among its token's ranks n_used+1..16 within max_alpha (ffi.h rule).
fn mt_smoe_ref(c: &MtSmoeCase, offs: &[u64]) -> MtSmoeOut {
    let (t_miss, t_sub) = laiath_kernels::gpu::smoe_alpha_thresholds(c.alpha);
    let in_vram = |v: u64| v != 0 && v >= c.lo && v < c.hi;
    let e_n = c.n_experts;
    let st = if c.stride > 0 { c.stride } else { e_n };
    let (mut subs, mut host_demand, mut hits, mut bases) = (0u32, 0u32, vec![0u32; c.table.len()], vec![]);
    for (i, &idx) in c.topk.iter().enumerate() {
        let b = if idx >= 0 { c.table[idx as usize] } else { 0 };
        let mut sub = None;
        if b != 0 && !in_vram(b) {
            host_demand += 1;
            let t = i / c.n_used;
            let row = &c.logits[t * st..t * st + e_n];
            let top = &c.topk[t * c.n_used..(t + 1) * c.n_used];
            let miss = idx as usize;
            if miss < e_n && row[miss].is_finite() {
                let mut cands: Vec<usize> = (0..e_n).filter(|&e| !top.contains(&(e as i32))).collect();
                cands.sort_by(|&x, &y| mt_smoe_rank_cmp(row, x, y));
                cands.truncate(MT_SMOE_TOP_N.saturating_sub(c.n_used));
                if let Some(&first) = cands.first() {
                    let s = row[first];
                    if s.is_finite() && s != 0.0 && (row[miss] - s).max(0.0) <= t_miss {
                        sub = cands
                            .iter()
                            .find(|&&e| row[e].is_finite() && (s - row[e]).max(0.0) <= t_sub && in_vram(c.table[e]))
                            .copied();
                    }
                }
            }
        }
        if b != 0 {
            hits[sub.unwrap_or(idx as usize)] += 1; // hit credit: the expert actually read
        }
        subs += sub.is_some() as u32;
        bases.push(sub.map_or(b, |e| c.table[e]));
    }
    let ptrs = offs.iter().flat_map(|&o| bases.iter().map(move |&b| if b == 0 { 0 } else { b + o })).collect();
    MtSmoeOut { ptrs, subs, host_demand, hits }
}

/// Dense logit in [-0.6, 0.6) (moe_tier_ops_test.rs `next_logit` mode 0, same RNG draw).
fn mt_dense_logit(rng: &mut MtRng) -> f32 {
    let u = (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
    (u * 2.0 - 1.0) * 0.6
}

/// moe_tier_ops_test.rs `smoe_table`: ~p_vram/10 in the slab, a few 0, rest host; slab edges planted.
fn mt_smoe_table(rng: &mut MtRng, n_experts: usize, p_vram: usize) -> (Vec<u64>, u64, u64) {
    let (lo, hi) = (MT_SLAB_LO, MT_SLAB_LO + (n_experts as u64) * 0x1000);
    let mut t: Vec<u64> = (0..n_experts)
        .map(|e| match rng.below(20) {
            0 => 0,
            r if r < 1 + 2 * p_vram => lo + (rng.below(n_experts) as u64) * 0x1000,
            _ => MT_HOST_BASE + (e as u64) * 0x20_0000,
        })
        .collect();
    if n_experts >= 12 {
        t[n_experts - 1] = hi;
        t[n_experts - 2] = lo;
        t[n_experts - 3] = lo - 1;
    }
    (t, lo, hi)
}

/// True top-n_used per token by rank order (compact rows).
fn mt_smoe_topk(logits: &[f32], n_experts: usize, n_used: usize, n_tok: usize) -> Vec<i32> {
    let mut v = Vec::new();
    for t in 0..n_tok {
        let row = &logits[t * n_experts..(t + 1) * n_experts];
        let mut ids: Vec<usize> = (0..n_experts).collect();
        ids.sort_by(|&x, &y| mt_smoe_rank_cmp(row, x, y));
        v.extend(ids[..n_used].iter().map(|&e| e as i32));
    }
    v
}

/// One device run of `laiath_moe_resolve_expert_ptrs_smoe` (hits + both counters); checks the
/// guard words and returns the device result in the reference's shape.
fn mt_smoe_device(gpu: &GpuDevice, c: &MtSmoeCase, offs: &[u64], what: &str) -> MtSmoeOut {
    use laiath_kernels::gpu::laiath_moe_resolve_expert_ptrs_smoe;
    let n_total = c.topk.len();
    let dtab = mt_dev_alloc(c.table.len() * 8);
    mt_h2d(dtab, mt_bytes(&c.table));
    let didx = mt_dev_alloc(n_total * 4);
    mt_h2d(didx, mt_bytes(&c.topk));
    let dlog = mt_dev_alloc(c.logits.len() * 4);
    mt_h2d(dlog, mt_bytes(&c.logits));
    let words = offs.len() * n_total + 64;
    let dout = mt_dev_alloc(words * 8);
    mt_h2d(dout, &vec![MT_SENTINEL; words * 8]);
    let dcnt = mt_dev_alloc(8);
    mt_h2d(dcnt, &[0u8; 8]);
    let dhits = mt_dev_alloc(c.table.len() * 4);
    mt_h2d(dhits, &vec![0u8; c.table.len() * 4]);
    gpu.sync();
    let rc = unsafe {
        laiath_moe_resolve_expert_ptrs_smoe(
            dtab as *const u64, didx as *const i32, n_total as i32, offs.as_ptr(), offs.len() as i32,
            dout as *mut u64, n_total as i32, dhits as *mut u32, dlog as *const f32, c.n_experts as i32,
            c.n_used as i32, c.stride as i32, c.lo, c.hi, c.alpha, dcnt as *mut u32, (dcnt as *mut u32).add(1),
        )
    };
    assert_eq!(rc, 0, "{what}: laiath_moe_resolve_expert_ptrs_smoe rejected a valid call");
    gpu.sync();
    let out = mt_u64s(&mt_d2h(dout, words * 8));
    let cnt = mt_u32s(&mt_d2h(dcnt, 8));
    let hits = mt_u32s(&mt_d2h(dhits, c.table.len() * 4));
    for (p, b) in [(dtab, c.table.len() * 8), (didx, n_total * 4), (dlog, c.logits.len() * 4), (dout, words * 8), (dcnt, 8), (dhits, c.table.len() * 4)] {
        mt_free(p, b);
    }
    let np = offs.len() * n_total;
    assert!(out[np..].iter().all(|&w| w == MT_GUARD_WORD), "{what}: write past n_planes * n_total");
    MtSmoeOut { ptrs: out[..np].to_vec(), subs: cnt[0], host_demand: cnt[1], hits }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_tier_ref_resolve_expert_ptrs_smoe() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("GPU_RAN={}", gpu.device_name());
    let offs = [0u64, 0x40, 0x2000];
    // Row A: compact rows (stride 0), E = 40, k = 8, 4 tokens, mixed residency.
    let case_a = {
        let mut rng = MtRng::new(0x5E0E);
        let (e_n, k, n_tok) = (40usize, 8usize, 4usize);
        let logits: Vec<f32> = (0..n_tok * e_n).map(|_| mt_dense_logit(&mut rng)).collect();
        let (table, lo, hi) = mt_smoe_table(&mut rng, e_n, 6);
        let topk = mt_smoe_topk(&logits, e_n, k, n_tok);
        MtSmoeCase { table, topk, logits, n_experts: e_n, n_used: k, stride: 0, lo, hi, alpha: 0.35 }
    };
    // Row B (stride 513, DA-108 / KS35a): 3 tokens, k = 10, E = 512; token t's row at t * 513 with
    // a 5.0 decoy in slot 512. Read at stride 512 that slot lands on expert 0 (token 1) / 1
    // (token 2), both VRAM-resident, so a stride bug substitutes them (moe_tier_ops_test.rs
    // `resolve_smoe_strided`, same seed and draws).
    let (case_b, rows) = {
        let (n_tok, k, e_n) = (3usize, 10usize, 512usize);
        let stride = e_n + 1;
        let mut rng = MtRng::new(0x5713);
        let mut rows: Vec<f32> = (0..n_tok * e_n).map(|_| mt_dense_logit(&mut rng)).collect();
        rows[e_n] = -1.0;
        rows[2 * e_n + 1] = -1.0;
        let topk = mt_smoe_topk(&rows, e_n, k, n_tok);
        let mut logits = vec![0.0f32; n_tok * stride];
        for t in 0..n_tok {
            logits[t * stride..t * stride + e_n].copy_from_slice(&rows[t * e_n..(t + 1) * e_n]);
            logits[t * stride + e_n] = 5.0;
        }
        let (mut table, lo, hi) = mt_smoe_table(&mut rng, e_n, 6);
        table[0] = lo + 0x1000;
        table[1] = lo + 0x2000;
        (MtSmoeCase { table, topk, logits, n_experts: e_n, n_used: k, stride, lo, hi, alpha: 0.35 }, rows)
    };
    let case_b512 = MtSmoeCase { stride: 512, ..case_b.clone() };
    // Row D: row A at alpha 0 with continuous logits (no exact ties): every host request is kept.
    let case_d = MtSmoeCase { alpha: 0.0, ..case_a.clone() };
    let mut outs = Vec::new();
    for (what, c) in [
        ("stride0 E=40 k=8", &case_a), ("stride513 E=512 k=10", &case_b), ("stride512 decoy", &case_b512),
        ("stride0 alpha0 kept", &case_d),
    ] {
        let want = mt_smoe_ref(c, &offs);
        let got = mt_smoe_device(&gpu, c, &offs, what);
        if got.ptrs != want.ptrs {
            let k = got.ptrs.iter().zip(&want.ptrs).position(|(a, b)| a != b).unwrap();
            panic!("{what}: plane {} entry {}: got {:#x} want {:#x}", k / c.topk.len(), k % c.topk.len(), got.ptrs[k], want.ptrs[k]);
        }
        assert_eq!((got.subs, got.host_demand), (want.subs, want.host_demand), "{what}: (subs, host_demand)");
        assert_eq!(got.hits, want.hits, "{what}: hits (expert read)");
        println!("MOE-TIER-REF smoe {what} n_total={} subs={} host_demand={} bitexact=1", c.topk.len(), got.subs, got.host_demand);
        outs.push(got);
    }
    // The stride-513 row reads the real rows: equals the reference on the compact rows, fires,
    // and differs from the same buffer read at stride 512 (non-vacuous).
    let compact = mt_smoe_ref(&MtSmoeCase { logits: rows, stride: 0, ..case_b.clone() }, &offs);
    assert_eq!(outs[1], compact, "stride 513 device != compact-row reference");
    assert!(outs[1].subs > 0, "stride 513 row must substitute (subs={})", outs[1].subs);
    assert_ne!((&outs[1].ptrs, &outs[1].hits), (&outs[2].ptrs, &outs[2].hits), "stride 512 read must differ from stride 513");
    assert!(outs[3].subs == 0 && outs[3].host_demand > 0, "alpha 0 row must keep every host request (subs={}, host_demand={})", outs[3].subs, outs[3].host_demand);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_tier_ref_table_apply() {
    use laiath_kernels::gpu::{laiath_moe_resolve_expert_ptrs, laiath_moe_table_apply};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("GPU_RAN={}", gpu.device_name());
    let e = 64usize;
    let mut host_table: Vec<u64> = (0..e as u64).map(|i| 0xA000_0000 + i * 8).collect();
    let dtab = mt_dev_alloc(e * 8);
    mt_h2d(dtab, mt_bytes(&host_table));
    gpu.sync();
    // (a) 100 entries (two launches of <= 64) with duplicate indices: last write wins.
    let idx: Vec<i32> = (0..100).map(|k| ((k * 13) % 40) as i32).collect();
    let val: Vec<u64> = (0..100u64).map(|k| 0xC000_0000_0000 + k * 0x10).collect();
    assert_eq!(unsafe { laiath_moe_table_apply(dtab as *mut u64, idx.as_ptr(), val.as_ptr(), 100) }, 0, "apply n=100");
    for (i, v) in idx.iter().zip(&val) {
        host_table[*i as usize] = *v;
    }
    gpu.sync();
    assert_eq!(mt_u64s(&mt_d2h(dtab, e * 8)), host_table, "100-entry apply (last write wins)");
    // (b) 50 x (apply one entry, then resolve it) with no host sync: each resolve sees the apply
    // submitted just before it; the host arrays are clobbered after the call (copied at submit).
    let iters = 50usize;
    let idx_all: Vec<i32> = (0..iters).map(|k| ((k * 37) % e) as i32).collect();
    let didx = mt_dev_alloc(iters * 4);
    mt_h2d(didx, mt_bytes(&idx_all));
    let dout = mt_dev_alloc(iters * 8);
    gpu.sync();
    let mut want = Vec::with_capacity(iters);
    for k in 0..iters {
        let mut i1 = [idx_all[k]];
        let mut v1 = [0xB000_0000_0000u64 + (k as u64) * 0x1000];
        assert_eq!(unsafe { laiath_moe_table_apply(dtab as *mut u64, i1.as_ptr(), v1.as_ptr(), 1) }, 0);
        want.push(v1[0]);
        host_table[i1[0] as usize] = v1[0];
        i1[0] = 0;
        v1[0] = 0xDEAD;
        let _ = (i1, v1);
        let off = [0u64];
        let rc = unsafe {
            laiath_moe_resolve_expert_ptrs(dtab as *const u64, (didx as *const i32).add(k), 1, off.as_ptr(), 1, (dout as *mut u64).add(k), 1, std::ptr::null_mut())
        };
        assert_eq!(rc, 0);
    }
    gpu.sync();
    assert_eq!(mt_u64s(&mt_d2h(dout, iters * 8)), want, "resolve did not see the preceding apply");
    assert_eq!(mt_u64s(&mt_d2h(dtab, e * 8)), host_table, "table after the ordered applies");
    // (c) Guards: n = 0 no-op, n > 512 and idx < 0 rejected with the table untouched.
    let big = vec![0i32; 513];
    let bigv = vec![0u64; 513];
    assert_eq!(unsafe { laiath_moe_table_apply(dtab as *mut u64, idx.as_ptr(), val.as_ptr(), 0) }, 0, "n=0");
    assert_eq!(unsafe { laiath_moe_table_apply(dtab as *mut u64, big.as_ptr(), bigv.as_ptr(), 513) }, -1, "n=513");
    let neg = [1i32, -1];
    assert_eq!(unsafe { laiath_moe_table_apply(dtab as *mut u64, neg.as_ptr(), bigv.as_ptr(), 2) }, -1, "idx<0");
    gpu.sync();
    assert_eq!(mt_u64s(&mt_d2h(dtab, e * 8)), host_table, "rejected apply changed the table");
    for (p, b) in [(dtab, e * 8), (didx, iters * 4), (dout, iters * 8)] {
        mt_free(p, b);
    }
    println!("MOE-TIER-REF table_apply n=100+{iters} bitexact=1");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_tier_ref_cpu_export() {
    use laiath_kernels::gpu::{laiath_moe_cpu_export, HostBuffer};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("GPU_RAN={}", gpu.device_name());
    // §C1 window: 32 B header, cap_slots x 120 B slot records, then x rows (seq_len x hidden f32).
    const HDR: usize = 32;
    const SLOT: usize = 120;
    let (hidden, n_used, seq_len) = (256usize, 4usize, 3usize);
    let n_total = seq_len * n_used;
    let cap_slots = n_total;
    let x_off = HDR + cap_slots * SLOT;
    let desc_bytes = x_off + seq_len * hidden * 4 + 256; // 256 B tail guard
    // Synthetic pointer ranges (the export compares plane-0 values, it never dereferences them).
    let (vlo, vhi) = (0x1_0000_0000u64, 0x1_0010_0000u64);
    let (rlo, rhi) = (0x2_0000_0000u64, 0x2_0001_0000u64);
    // kind per slot: 0 host (CPU), 1 VRAM, 2 ring, 3 null, 4 == vram_hi (CPU), 5 == ring_hi (CPU).
    let kinds: Vec<usize> = (0..n_total).map(|s| [0, 1, 2, 3, 4, 5, 0, 1, 0, 2, 3, 0][s]).collect();
    let bases: Vec<u64> = kinds
        .iter()
        .enumerate()
        .map(|(s, &k)| match k {
            0 => 0x7F00_0000_0000 + s as u64 * 0x20_0000,
            1 => vlo + s as u64 * 0x1000,
            2 => rlo + s as u64 * 0x100,
            3 => 0,
            4 => vhi,
            _ => rhi,
        })
        .collect();
    let mut rng = MtRng::new(0xC0E1);
    let idx: Vec<i32> = (0..n_total).map(|s| if kinds[s] == 3 { -1 } else { (s * 5 + 1) as i32 }).collect();
    let wgt: Vec<f32> = (0..n_total).map(|_| rng.f32n()).collect();
    let x: Vec<f32> = (0..seq_len * hidden).map(|_| rng.f32n()).collect();
    let didx = mt_dev_alloc(n_total * 4);
    mt_h2d(didx, mt_bytes(&idx));
    let dwgt = mt_dev_alloc(n_total * 4);
    mt_h2d(dwgt, mt_bytes(&wgt));
    let dx = mt_dev_alloc(x.len() * 4);
    mt_h2d(dx, mt_bytes(&x));
    let ptr_words = 13 * n_total + 64;
    let dptrs = mt_dev_alloc(ptr_words * 8);
    let desc = HostBuffer::new(desc_bytes).expect("desc HostBuffer");
    let mut seq = 7u32;
    for n_planes in [13usize, 4] {
        let offs: Vec<u64> = (0..n_planes as u64).map(|p| p * 0x1000).collect();
        let resolved: Vec<u64> =
            offs.iter().flat_map(|&o| bases.iter().map(move |&b| if b == 0 { 0 } else { b + o })).collect();
        for select in [true, false] {
            let what = format!("n_planes={n_planes} select={}", select as u8);
            let mut img = vec![MT_GUARD_WORD; ptr_words];
            img[..resolved.len()].copy_from_slice(&resolved);
            mt_h2d(dptrs, mt_bytes(&img));
            let d = mt_host(&desc);
            d.fill(MT_SENTINEL);
            // Host-written header (§C1 `begin`): old seq, stale n_slots, seq_len, hidden, ff, dtype, 0, cap_slots.
            let hdr = [seq.wrapping_sub(2), 0xDEAD_BEEF, seq_len as u32, hidden as u32, 64, 14, 0, cap_slots as u32];
            for (i, v) in hdr.iter().enumerate() {
                d[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
            gpu.sync();
            let rc = unsafe {
                laiath_moe_cpu_export(
                    dptrs as *mut u64, n_planes as i32, n_total as i32, didx as *const i32, dwgt as *const f32,
                    dx as *const f32, seq_len as i32, hidden as i32, vlo, vhi, rlo, rhi, i32::from(select),
                    desc.as_mut_ptr(), seq,
                )
            };
            assert_eq!(rc, 0, "{what}: laiath_moe_cpu_export rc");
            gpu.sync();
            let d = mt_host(&desc).to_vec();
            let ptrs = mt_u64s(&mt_d2h(dptrs, ptr_words * 8));
            // Reference (§C3): CPU slots = select && plane-0 non-zero outside vram and ring, ascending s.
            let cpu: Vec<usize> = (0..n_total).filter(|&s| select && matches!(kinds[s], 0 | 4 | 5)).collect();
            assert_eq!(mt_rd_u32(&d, 0), seq, "{what}: seq not published");
            assert_eq!(mt_rd_u32(&d, 4) as usize, cpu.len(), "{what}: n_slots");
            for i in 2..8 {
                assert_eq!(mt_rd_u32(&d, 4 * i), hdr[i], "{what}: host header field {i} changed");
            }
            for (k, &s) in cpu.iter().enumerate() {
                let r = &d[HDR + k * SLOT..HDR + (k + 1) * SLOT];
                assert_eq!(mt_rd_u32(r, 0) as usize, s / n_used, "{what}: slot {k} tok");
                assert_eq!(mt_rd_u32(r, 4) as usize, s % n_used, "{what}: slot {k} j");
                assert_eq!(mt_rd_u32(r, 8), idx[s] as u32, "{what}: slot {k} expert");
                assert_eq!(mt_rd_u32(r, 12), wgt[s].to_bits(), "{what}: slot {k} weight");
                let planes = mt_u64s(&r[16..]);
                for p in 0..13 {
                    let want = if p < n_planes { resolved[p * n_total + s] } else { 0 };
                    assert_eq!(planes[p], want, "{what}: slot {k} (s={s}) plane {p}");
                }
            }
            assert!(d[HDR + cpu.len() * SLOT..x_off].iter().all(|&b| b == MT_SENTINEL), "{what}: write past n_slots records");
            let xb = mt_bytes(&x);
            assert_eq!(&d[x_off..x_off + xb.len()], xb, "{what}: x rows");
            assert!(d[x_off + xb.len()..].iter().all(|&b| b == MT_SENTINEL), "{what}: write past x rows");
            for p in 0..n_planes {
                for s in 0..n_total {
                    let want = if cpu.contains(&s) { 0 } else { resolved[p * n_total + s] };
                    assert_eq!(ptrs[p * n_total + s], want, "{what}: ptrs[{p}][{s}] kind {}", kinds[s]);
                }
            }
            assert!(ptrs[n_planes * n_total..].iter().all(|&w| w == MT_GUARD_WORD), "{what}: ptrs write past n_planes * n_total");
            println!("MOE-TIER-REF cpu_export {what} n_total={n_total} cpu={} bitexact=1", cpu.len());
            seq += 1;
        }
    }
    // Guard: seq == 0 rejected, nothing submitted (seq field untouched).
    let before = mt_rd_u32(mt_host(&desc), 0);
    let rc = unsafe {
        laiath_moe_cpu_export(
            dptrs as *mut u64, 13, n_total as i32, didx as *const i32, dwgt as *const f32, dx as *const f32,
            seq_len as i32, hidden as i32, vlo, vhi, rlo, rhi, 1, desc.as_mut_ptr(), 0,
        )
    };
    assert_eq!(rc, -1, "seq == 0 must be rejected");
    gpu.sync();
    assert_eq!(mt_rd_u32(mt_host(&desc), 0), before, "a rejected export wrote seq");
    for (p, b) in [(didx, n_total * 4), (dwgt, n_total * 4), (dx, x.len() * 4), (dptrs, ptr_words * 8)] {
        mt_free(p, b);
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_moe_tier_ref_cpu_combine() {
    use half::bf16;
    use laiath_kernels::gpu::{laiath_moe_cpu_combine, HostBuffer};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("GPU_RAN={}", gpu.device_name());
    let hidden = 256usize;
    let tail = 64usize; // accum elements past seq_len * hidden must stay untouched
    let mut rng = MtRng::new(0xC0B1);
    for seq_len in [1usize, 3] {
        let n = seq_len * hidden;
        let mut acc: Vec<u16> = (0..n + tail).map(|_| bf16::from_f32(rng.f32n()).to_bits()).collect();
        let mut y: Vec<f32> = (0..n).map(|_| rng.f32n()).collect();
        // Exact RNE ties (1.0 + 2^-8 -> 1.0; 0x3F81 + 2^-8 -> 0x3F82) and an exact cancellation.
        acc[0] = 0x3F80;
        y[0] = 2f32.powi(-8);
        acc[1] = 0x3F81;
        y[1] = 2f32.powi(-8);
        acc[2] = 0xBF80;
        y[2] = 1.0;
        let res = HostBuffer::new(8 + n * 4).expect("y HostBuffer");
        mt_host(&res)[8..].copy_from_slice(mt_bytes(&y));
        // Reference (§C5): bf16_rne(f32(accum) + y), one f32 add.
        let want: Vec<u16> = (0..n + tail)
            .map(|i| if i < n { bf16::from_f32(bf16::from_bits(acc[i]).to_f32() + y[i]).to_bits() } else { acc[i] })
            .collect();
        assert_eq!((want[0], want[1]), (0x3F80, 0x3F82), "reference RNE ties");
        let dacc = mt_dev_alloc((n + tail) * 2);
        mt_h2d(dacc, mt_bytes(&acc));
        gpu.sync();
        let yp = unsafe { res.as_ptr().add(8) } as *const f32;
        assert_eq!(unsafe { laiath_moe_cpu_combine(yp, dacc as *mut u16, hidden as i32, seq_len as i32) }, 0, "combine rc");
        gpu.sync();
        let got: Vec<u16> = mt_d2h(dacc, (n + tail) * 2).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        if let Some(i) = (0..n + tail).find(|&i| got[i] != want[i]) {
            panic!("seq_len={seq_len}: accum[{i}] = {:#06x}, want {:#06x}", got[i], want[i]);
        }
        mt_free(dacc, (n + tail) * 2);
        println!("MOE-TIER-REF cpu_combine seq_len={seq_len} n={n} tail={tail} bitexact=1");
    }
    // Guards: null / non-USM y and a zero dimension rejected.
    let dacc = mt_dev_alloc(hidden * 2);
    let yv = vec![0f32; hidden];
    assert_eq!(unsafe { laiath_moe_cpu_combine(std::ptr::null(), dacc as *mut u16, hidden as i32, 1) }, -1, "null y");
    assert_eq!(unsafe { laiath_moe_cpu_combine(yv.as_ptr(), dacc as *mut u16, hidden as i32, 1) }, -1, "non-USM y");
    assert_eq!(unsafe { laiath_moe_cpu_combine(yv.as_ptr(), dacc as *mut u16, 0, 1) }, -1, "hidden 0");
    gpu.sync();
    mt_free(dacc, hidden * 2);
}

// RC28 (task 12-11-qwen38-flash-iq2-mtp, WP-S1q144): the test-only `_ref8501` entries of sycl/esimd_hc_mix.cpp (the
// frozen 8501c8f34 hc_combine_norm body, the bit oracle of tests/hc_mix_kernel_test.rs) against the same f64 CPU
// oracle as `test_hc_combine_norm_kh1a_vs_cpu_ref`: cosine >= 0.9999 on res / xn / inj for both entries (with and
// without rms_out), every mode, n_embd 2048 and 2560, m in {1, 5}; NORM_ONLY leaves res untouched.
unsafe extern "C" {
    fn laiath_esimd_hc_combine_norm_rms_ref8501(
        mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
        w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16, inj_out: *mut f32, rms_out: *mut f32,
        ntok: i32, hc: i32, n_embd: i32, eps: f32,
    ) -> i32;
    fn laiath_esimd_hc_combine_norm_ref8501(
        mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
        w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16, inj_out: *mut f32, ntok: i32, hc: i32,
        n_embd: i32, eps: f32,
    ) -> i32;
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_hc_combine_norm_ref8501_vs_cpu_ref() {
    use laiath_kernels::hc_mix as k5;
    let gpu = GpuDevice::init().expect("GPU init");
    const HC: usize = 4;
    let eps = 1e-6f32;
    for &h in &[2048usize, 2560] {
        let w = HC * h;
        let gamma: Vec<f32> = hc_f32s(w, 0.3, 0xD4 + h as u64).iter().map(|g| 1.0 + g).collect();
        let winj: Vec<u16> = hc_f32s(HC * w, 0.02, 0xD5 + h as u64).iter().map(|&v| hc_bf16_rne(v)).collect();
        let (d_g, d_wi) = (hc_up(&gpu, &gamma), hc_up(&gpu, &winj));
        for &m in &[1usize, 5] {
            let res0 = hc_f32s(m * w, 1.0, 0xD1 + m as u64);
            let bo = hc_f32s(m * h, 0.5, 0xD2 + m as u64);
            let inj_prev = hc_f32s(m * HC, 2.0, 0xD3 + m as u64);
            let (d_bo, d_ip) = (hc_up(&gpu, &bo), hc_up(&gpu, &inj_prev));
            for &mode in &[k5::HC_MODE_NORM_ONLY, k5::HC_MODE_COMBINE, k5::HC_MODE_INIT] {
                // f64 oracle (the formulas of test_hc_combine_norm_kh1a_vs_cpu_ref)
                let (mut o_res, mut o_xn, mut o_inj) = (vec![0f64; m * w], vec![0f64; m * w], vec![0f64; m * HC]);
                for t in 0..m {
                    for s in 0..HC {
                        let wgt = 2.0 / (1.0 + (-(inj_prev[t * HC + s] as f64) / 4.0).exp());
                        let mut ss = 0f64;
                        for j in 0..h {
                            let i = t * w + s * h + j;
                            o_res[i] = match mode {
                                k5::HC_MODE_INIT => bo[t * h + j] as f64,
                                k5::HC_MODE_COMBINE => res0[i] as f64 + bo[t * h + j] as f64 * wgt,
                                _ => res0[i] as f64,
                            };
                            ss += o_res[i] * o_res[i];
                        }
                        let inv = 1.0 / (ss / h as f64 + eps as f64).sqrt();
                        for j in 0..h {
                            let i = t * w + s * h + j;
                            o_xn[i] = o_res[i] * inv * gamma[s * h + j] as f64;
                        }
                    }
                    for k in 0..HC {
                        o_inj[t * HC + k] = (0..w).map(|i| hc_bf16_f(winj[k * w + i]) * o_xn[t * w + i]).sum();
                    }
                }
                for with_rms in [true, false] {
                    let d_res = hc_up(&gpu, &res0);
                    let (d_xn, d_inj, d_rms) = (hc_up(&gpu, &vec![0f32; m * w]), hc_up(&gpu, &vec![0f32; m * HC]), hc_up(&gpu, &vec![0f32; m * HC]));
                    let d_xb = hc_up(&gpu, &vec![0u16; m * w]);
                    let rc = unsafe {
                        if with_rms {
                            laiath_esimd_hc_combine_norm_rms_ref8501(mode, d_res.as_mut_ptr(), d_bo.as_ptr(), d_ip.as_ptr(),
                                d_g.as_ptr(), d_wi.as_ptr(), d_xn.as_mut_ptr(), d_xb.as_mut_ptr(), d_inj.as_mut_ptr(),
                                d_rms.as_mut_ptr(), m as i32, HC as i32, h as i32, eps)
                        } else {
                            laiath_esimd_hc_combine_norm_ref8501(mode, d_res.as_mut_ptr(), d_bo.as_ptr(), d_ip.as_ptr(),
                                d_g.as_ptr(), d_wi.as_ptr(), d_xn.as_mut_ptr(), d_xb.as_mut_ptr(), d_inj.as_mut_ptr(),
                                m as i32, HC as i32, h as i32, eps)
                        }
                    };
                    assert_eq!(rc, 0, "ref8501 rms={with_rms} h={h} m={m} mode={mode}");
                    let (g_res, g_xn, g_inj) = (hc_d2h(&gpu, &d_res, m * w), hc_d2h(&gpu, &d_xn, m * w), hc_d2h(&gpu, &d_inj, m * HC));
                    if mode == k5::HC_MODE_NORM_ONLY {
                        assert!(g_res.iter().zip(&res0).all(|(a, b)| a.to_bits() == b.to_bits()), "ref8501 NORM_ONLY wrote res h={h} m={m}");
                    }
                    let (c_res, c_xn, c_inj) = (hc_cos(&g_res, &o_res), hc_cos(&g_xn, &o_xn), hc_cos(&g_inj, &o_inj));
                    println!("HC-REF ref8501 rms={with_rms} h={h} m={m} mode={mode} cos res={c_res:.7} xn={c_xn:.7} inj={c_inj:.7}");
                    assert!(c_res >= 0.9999 && c_xn >= 0.9999 && c_inj >= 0.9999, "ref8501 vs oracle rms={with_rms} h={h} m={m} mode={mode}");
                }
            }
        }
    }
    println!("*** PASS test_hc_combine_norm_ref8501_vs_cpu_ref ***");
}

// RC28 (task 12-11-qwen38-flash-iq2-mtp, WP-S1q144): `laiath_qwen4exp_gdn_core_rows_probe`
// (sycl/esimd_qwen4exp_gdn_core_rows.cpp). The probe is the same launch as `laiath_qwen4exp_gdn_core_rows` plus an
// intermediate dump: out / state / conv_state_new / checkpoint slot must be bit-equal to the plain entry on the same
// inputs (m = 2); the dumped conv + SiLU of row 0 (dbg[0][4*48 ..]) matches an f64 CPU reference (cosine >= 0.9999,
// rel-L2 <= 1e-4); a null or misaligned dbg returns -4.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_qwen4exp_gdn_core_rows_probe_vs_cpu_ref() {
    use laiath_kernels::qwen4exp_gdn::{laiath_qwen4exp_gdn_core_rows, laiath_qwen4exp_gdn_core_rows_probe};
    const NQK: usize = 16;
    const NV: usize = 48;
    const SK: usize = 128;
    const HID: usize = 2560;
    const QKV: usize = 2 * NQK * SK + NV * SK;
    const VD: usize = NV * SK;
    const M: usize = 2;
    const DBG_ROW: usize = 4 * NV + QKV;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x51CE_2026u64;
    let mut r = move || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    };
    let bf = |v: f32| -> u16 {
        let u = v.to_bits();
        ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
    };
    let wa: Vec<u16> = (0..NV * HID).map(|_| bf(r() * 0.05)).collect();
    let wb: Vec<u16> = (0..NV * HID).map(|_| bf(r() * 0.05)).collect();
    let conv_w: Vec<f32> = (0..QKV * 4).map(|_| r() * 0.6).collect();
    let ssm_a: Vec<f32> = (0..NV).map(|_| -(0.05 + 2.0 * (r() + 1.0))).collect();
    let dt_bias: Vec<f32> = (0..NV).map(|_| r() * 3.0).collect();
    let ssm_norm: Vec<f32> = (0..SK).map(|_| 1.0 + 0.3 * r()).collect();
    let cs0: Vec<f32> = (0..QKV * 3).map(|_| r() * 1.5).collect();
    let st0: Vec<f32> = (0..NV * SK * SK).map(|_| r() * 0.05).collect();
    let x: Vec<f32> = (0..M * HID).map(|_| r() * 2.0).collect();
    let qkv: Vec<f32> = (0..M * QKV).map(|_| r() * 3.0).collect();
    let gate: Vec<f32> = (0..M * VD).map(|_| r() * 6.0).collect();
    let upf = |v: &[f32]| {
        let d = gpu.alloc::<f32>(v.len()).unwrap();
        d.copy_from_host(v).unwrap();
        d
    };
    let upu = |v: &[u16]| {
        let d = gpu.alloc::<u16>(v.len()).unwrap();
        d.copy_from_host(v).unwrap();
        d
    };
    let dn = |b: &laiath_kernels::gpu::DeviceBuffer<f32>| {
        let mut v = vec![0f32; b.len()];
        b.copy_to_host(&mut v).unwrap();
        v
    };
    let (d_wa, d_wb) = (upu(&wa), upu(&wb));
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let (d_x, d_qkv, d_gate, d_cs) = (upf(&x), upf(&qkv), upf(&gate), upf(&cs0));
    let scale = 1.0 / (SK as f32).sqrt();
    let d_dbg = gpu.alloc::<f32>(M * DBG_ROW).unwrap();
    // launch 0 = plain entry, launch 1 = probe (valid dbg), launches 2/3 = probe with null / misaligned dbg (-4);
    // each launch on its own copy of the initial state.
    let mut outs = Vec::new();
    for launch in 0..4 {
        let (d_csn, d_st, d_out) = (gpu.alloc::<f32>(QKV * 3).unwrap(), upf(&st0), gpu.alloc::<f32>(M * VD).unwrap());
        let (s_st, s_cs) = (gpu.alloc::<f32>(NV * SK * SK).unwrap(), gpu.alloc::<f32>(QKV * 3).unwrap());
        let (ps, pc) = ([s_st.as_mut_ptr()], [s_cs.as_mut_ptr()]);
        let rc = unsafe {
            if launch == 0 {
                laiath_qwen4exp_gdn_core_rows(
                    d_x.as_ptr(), d_wa.as_ptr(), d_wb.as_ptr(), d_qkv.as_ptr(), d_gate.as_ptr(), d_cw.as_ptr(),
                    d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_cs.as_ptr(), d_csn.as_mut_ptr(), d_st.as_mut_ptr(),
                    d_out.as_mut_ptr(), ps.as_ptr(), pc.as_ptr(), NQK as i32, NV as i32, SK as i32, HID as i32,
                    M as i32, scale, 1e-6)
            } else {
                let dbg = match launch {
                    1 => d_dbg.as_mut_ptr(),
                    2 => std::ptr::null_mut(),
                    _ => d_dbg.as_mut_ptr().wrapping_add(1),
                };
                laiath_qwen4exp_gdn_core_rows_probe(
                    d_x.as_ptr(), d_wa.as_ptr(), d_wb.as_ptr(), d_qkv.as_ptr(), d_gate.as_ptr(), d_cw.as_ptr(),
                    d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_cs.as_ptr(), d_csn.as_mut_ptr(), d_st.as_mut_ptr(),
                    d_out.as_mut_ptr(), ps.as_ptr(), pc.as_ptr(), NQK as i32, NV as i32, SK as i32, HID as i32,
                    M as i32, scale, 1e-6, dbg)
            }
        };
        if launch >= 2 {
            assert_eq!(rc, -4, "probe launch {launch}: a null / misaligned dbg must be rejected");
            continue;
        }
        assert_eq!(rc, 0, "launch {launch}");
        gpu.sync();
        outs.push([dn(&d_out), dn(&d_st), dn(&d_csn), dn(&s_st), dn(&s_cs)]);
    }
    for (k, name) in ["out", "state", "conv_state_new", "slot_state", "slot_conv"].iter().enumerate() {
        let nd = outs[0][k].iter().zip(&outs[1][k]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        assert_eq!(nd, 0, "probe {name} differs from the plain entry in {nd} floats");
    }
    let dbg = dn(&d_dbg);
    let got = &dbg[4 * NV..4 * NV + QKV];
    let want: Vec<f64> = (0..QKV)
        .map(|c| {
            let a = conv_w[c * 4] as f64 * cs0[c * 3] as f64
                + conv_w[c * 4 + 1] as f64 * cs0[c * 3 + 1] as f64
                + conv_w[c * 4 + 2] as f64 * cs0[c * 3 + 2] as f64
                + conv_w[c * 4 + 3] as f64 * qkv[c] as f64;
            a / (1.0 + (-a).exp())
        })
        .collect();
    let dot: f64 = got.iter().zip(&want).map(|(&g, &w)| g as f64 * w).sum();
    let ng = got.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt();
    let nw = want.iter().map(|w| w * w).sum::<f64>().sqrt();
    let rel = got.iter().zip(&want).map(|(&g, &w)| (g as f64 - w) * (g as f64 - w)).sum::<f64>().sqrt() / nw;
    let cos = dot / (ng * nw);
    println!("GDN-PROBE conv+silu row0 cos={cos:.7} relL2={rel:.3e}");
    assert!(cos >= 0.9999 && rel <= 1e-4, "probe conv+SiLU vs f64: cos {cos} rel {rel}");
    println!("*** PASS test_qwen4exp_gdn_core_rows_probe_vs_cpu_ref ***");
}

/// esimd_q8_0_matvec_decode_m1_soa.cpp: `laiath_q8_0_matvec_decode_m_soa` (S4 perf r3, inkling2 lockstep q8 m-row
/// matvec). Contract: output row j is BIT-IDENTICAL to `laiath_q8_0_matvec_decode_m1_soa` on input row j, for every
/// m in 1..=16 and every row position (a pool of 16 distinct input vectors is placed at every position by 16
/// rotations per m). Also: row-prefix invariance (the first k rows of the 16-row call equal a k-row call), output
/// words past m*nrows untouched (sentinel), m out of range rejected (-4), a bit-flip positive control, and the m1
/// reference within cosine >= 0.9999 / |err| <= 1e-4 * sum|t| of a host f64 dot over the full K. Shapes: the four
/// routed inkling2 shapes plus row tails (nrows % RPT != 0, nrows < RPT, partial large work-group) and a fallback
/// ncols (4096 -> per-row m1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q8_0_matvec_decode_m_soa_rows_bitwise_vs_m1() {
    use laiath_kernels::dequant::{laiath_q8_0_matvec_decode_m1_soa, laiath_q8_0_matvec_decode_m_soa};
    let gpu = GpuDevice::init().expect("GPU init");
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_beef;
    const POOL: usize = 16;
    let shapes: &[(&str, usize, usize)] = &[
        ("attn_q_gate", 3072, 2304),
        ("attn_kv", 1024, 2304),
        ("attn_rel", 384, 2304),
        ("attn_output", 2304, 3072),
        ("tail_small_mod4", 1023, 2304),
        ("tail_rpt1", 1, 2304),
        ("tail_small_5", 5, 3072),
        ("tail_large_wg", 1537, 3072),
        ("tail_large_mod4", 2305, 2304),
        ("fallback_4096", 64, 4096),
    ];
    for &(name, nrows, ncols) in shapes {
        let nb = ncols / 32;
        let mut seed = 0x9e37_2026_1222u64 ^ ((nrows as u64) << 3) ^ ((ncols as u64) << 29);
        let mut unit = move || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let d: Vec<u16> = (0..nrows * nb).map(|_| half::f16::from_f32(0.02 / 127.0 * (0.25 + unit())).to_bits()).collect();
        let q: Vec<i8> = (0..nrows * ncols).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
        let pool: Vec<f32> = (0..POOL * ncols).map(|_| 4.0 * (2.0 * unit() - 1.0)).collect();
        let dd = gpu.alloc::<u16>(d.len()).expect("alloc scales");
        dd.copy_from_host(&d).expect("h2d scales");
        let dq = gpu.alloc::<i8>(q.len()).expect("alloc values");
        dq.copy_from_host(&q).expect("h2d values");
        let (sp, vp) = (dd.as_ptr() as *const u8, dq.as_ptr() as *const u8);
        let px = gpu.alloc::<f32>(POOL * ncols).expect("alloc pool");
        px.copy_from_host(&pool).expect("h2d pool");
        // m1 reference per pool vector.
        let r1 = gpu.alloc::<f32>(POOL * nrows).expect("alloc ref");
        for v in 0..POOL {
            let rc = unsafe { laiath_q8_0_matvec_decode_m1_soa(sp, vp, px.as_ptr().add(v * ncols), r1.as_mut_ptr().add(v * nrows), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0, "[{name}] m1 rc={rc}");
        }
        gpu.sync();
        let mut refh = vec![0f32; POOL * nrows];
        r1.copy_to_host(&mut refh).expect("d2h ref");
        // m1 reference vs host f64 (the m-row rows equal it bitwise, so this bounds them too).
        let (mut dot, mut ng, mut nw, mut worst) = (0f64, 0f64, 0f64, 0f64);
        for v in 0..POOL {
            for row in 0..nrows {
                let (mut exact, mut mag) = (0f64, 0f64);
                for k in 0..ncols {
                    let s = half::f16::from_bits(d[row * nb + k / 32]).to_f32() as f64;
                    let t = s * q[row * ncols + k] as f64 * pool[v * ncols + k] as f64;
                    exact += t;
                    mag += t.abs();
                }
                let y = refh[v * nrows + row] as f64;
                assert!(y.is_finite(), "[{name}] v={v} row {row} not finite");
                let e = (y - exact).abs() / mag;
                assert!(e <= 1e-4, "[{name}] v={v} row {row}: |y-exact|/sum|t| {e:e}");
                worst = worst.max(e);
                dot += y * exact;
                ng += y * y;
                nw += exact * exact;
            }
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        assert!(cos >= 0.9999, "[{name}] m1 ref cosine {cos}");

        let xin = gpu.alloc::<f32>(POOL * ncols).expect("alloc x");
        let out = gpu.alloc::<f32>(POOL * nrows + PAD).expect("alloc out");
        let mut first16: Vec<f32> = Vec::new();
        let mut rows_checked = 0usize;
        for m in 1..=POOL {
            for shift in 0..POOL {
                // Row j carries pool vector (j + shift) % POOL: every vector at every position.
                let mut xh = vec![0f32; m * ncols];
                for j in 0..m {
                    let v = (j + shift) % POOL;
                    xh[j * ncols..(j + 1) * ncols].copy_from_slice(&pool[v * ncols..(v + 1) * ncols]);
                }
                xin.copy_from_host(&xh).expect("h2d x");
                out.copy_from_host(&vec![f32::from_bits(SENT); POOL * nrows + PAD]).expect("h2d sentinel");
                let rc = unsafe { laiath_q8_0_matvec_decode_m_soa(sp, vp, xin.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32) };
                assert_eq!(rc, 0, "[{name}] m={m} rc={rc}");
                gpu.sync();
                let mut got = vec![0f32; POOL * nrows + PAD];
                out.copy_to_host(&mut got).expect("d2h out");
                let bad_sent = got[m * nrows..].iter().filter(|v| v.to_bits() != SENT).count();
                assert_eq!(bad_sent, 0, "[{name}] m={m} shift={shift}: {bad_sent} words past m*nrows written");
                for j in 0..m {
                    let v = (j + shift) % POOL;
                    let g = &got[j * nrows..(j + 1) * nrows];
                    let w = &refh[v * nrows..(v + 1) * nrows];
                    let nd = g.iter().zip(w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(nd, 0, "[{name}] m={m} shift={shift} row j={j} (vector {v}): {nd} of {nrows} outputs differ from m1");
                    rows_checked += 1;
                }
                if m == POOL && shift == 0 {
                    first16 = got[..m * nrows].to_vec();
                }
            }
        }
        // Row-prefix invariance: first k rows of the 16-row call == a k-row call on those rows.
        for k in 1..POOL {
            xin.copy_from_host(&pool[..k * ncols]).expect("h2d x");
            let rc = unsafe { laiath_q8_0_matvec_decode_m_soa(sp, vp, xin.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32, k as i32) };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut got = vec![0f32; k * nrows];
            out.copy_to_host(&mut got).expect("d2h out");
            let nd = got.iter().zip(&first16[..k * nrows]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(nd, 0, "[{name}] prefix k={k}: {nd} outputs differ from the 16-row call");
        }
        // Positive control: a one-bit flip is detected by the same comparison.
        let mut bad = first16.clone();
        bad[nrows / 2] = f32::from_bits(bad[nrows / 2].to_bits() ^ 1);
        assert!(bad.iter().zip(&refh).any(|(a, b)| a.to_bits() != b.to_bits()), "[{name}] control mutation not detected");
        // m out of range.
        for m_bad in [0i32, 17] {
            let rc = unsafe { laiath_q8_0_matvec_decode_m_soa(sp, vp, xin.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32, m_bad) };
            assert_eq!(rc, -4, "[{name}] m={m_bad} must be rejected");
        }
        println!(
            "Q8M-BITWISE {name} nrows={nrows} ncols={ncols}: m 1..=16 x 16 rotations, {rows_checked} rows == m1 bitwise, \
             prefix ok, sentinel ok; m1 vs f64 max err/sum|t| {worst:.3e} cos {cos:.8}"
        );
    }
    println!("*** PASS *** test_q8_0_matvec_decode_m_soa_rows_bitwise_vs_m1");
}

// ---------------------------------------------------------------------------------------------------------------
// S4 perf round 4 (inkling2 prefill glue fusion, task 12-08-inkling-2-mini-enable-s4-perf): shared helpers.
// ---------------------------------------------------------------------------------------------------------------

/// Deterministic xorshift64 stream in [0, 1).
fn r4_unit(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 40) as f32 / (1u64 << 24) as f32
}

/// FNV-1a 64 over 32-bit words (f32 bits, or u16 widened).
fn r4_fnv<I: IntoIterator<Item = u32>>(it: I) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in it {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Number of positions whose f32 bits differ.
fn r4_ndiff_f32(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn r4_d2h_f32(gpu: &GpuDevice, b: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    gpu.sync();
    let mut v = vec![0f32; n];
    b.copy_to_host(&mut v).expect("d2h f32");
    v
}

fn r4_d2h_u16(gpu: &GpuDevice, b: &laiath_kernels::gpu::DeviceBuffer<u16>, n: usize) -> Vec<u16> {
    gpu.sync();
    let mut v = vec![0u16; n];
    b.copy_to_host(&mut v).expect("d2h u16");
    v
}

/// S4 perf r4: fingerprints of the EXISTING symbols the round-4 fusions mirror (`laiath_softmax`,
/// `laiath_esimd_rms_norm_mt`, `laiath_esimd_sigmoid_mul`, `laiath_inkling2_l2clip_scale_f32` f32,
/// `laiath_f32_to_bf16`, `laiath_esimd_bf16_to_f32_copy`) on fixed seeded inputs. Round 4 edits the source of
/// `kernel_softmax` (loader template) and `submit_l2clip` (output-type template); the `INK2-R4-EXIST-HASH` lines
/// printed by a build before and after that edit must be equal (the existing instances keep their bits). The
/// test itself asserts rc and finiteness; the cross-build hash comparison is the evidence.
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_r4_existing_symbols_hash() {
    use laiath_kernels::elementwise_q4_0 as ew0;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1222_0004_0001u64;
    // softmax: rows 512, ncols 1..=5 and 37, large negatives and ties.
    for &nc in &[1usize, 2, 3, 4, 5, 37] {
        let rows = 512usize;
        let x: Vec<f32> = (0..rows * nc)
            .map(|i| match i % 11 {
                0 => -1.0e4,
                1 => 0.5,
                _ => 40.0 * (2.0 * r4_unit(&mut seed) - 1.0),
            })
            .collect();
        let dx = gpu.alloc::<f32>(x.len()).expect("alloc");
        dx.copy_from_host(&x).expect("h2d");
        let dy = gpu.alloc::<f32>(x.len()).expect("alloc");
        let rc = unsafe { elementwise::laiath_softmax(dx.as_ptr(), dy.as_mut_ptr(), rows as i32, nc as i32) };
        assert_eq!(rc, 0);
        let y = r4_d2h_f32(&gpu, &dy, x.len());
        assert!(y.iter().all(|v| v.is_finite()));
        println!("INK2-R4-EXIST-HASH softmax ncols={nc} {:016x}", r4_fnv(y.iter().map(|v| v.to_bits())));
    }
    // rms_norm_mt: m x 2304 and a non-EPT tail width.
    for &(m, nc) in &[(290usize, 2304usize), (512, 2304), (13, 2311)] {
        let x: Vec<f32> = (0..m * nc).map(|_| 6.0 * (2.0 * r4_unit(&mut seed) - 1.0)).collect();
        let w: Vec<f32> = (0..nc).map(|_| 0.5 + r4_unit(&mut seed)).collect();
        let (dx, dw, dy) = (gpu.alloc::<f32>(x.len()).unwrap(), gpu.alloc::<f32>(nc).unwrap(), gpu.alloc::<f32>(x.len()).unwrap());
        dx.copy_from_host(&x).unwrap();
        dw.copy_from_host(&w).unwrap();
        let rc = unsafe { elementwise::laiath_esimd_rms_norm_mt(dx.as_ptr(), dw.as_ptr(), dy.as_mut_ptr(), m as i32, nc as i32, 1e-6) };
        assert_eq!(rc, 0);
        let y = r4_d2h_f32(&gpu, &dy, x.len());
        println!("INK2-R4-EXIST-HASH rms_norm_mt m={m} ncols={nc} {:016x}", r4_fnv(y.iter().map(|v| v.to_bits())));
    }
    // sigmoid_mul, n with a non-EPT tail.
    {
        let n = 290 * 3072 + 37;
        let g: Vec<f32> = (0..n).map(|_| 12.0 * (2.0 * r4_unit(&mut seed) - 1.0)).collect();
        let x: Vec<f32> = (0..n).map(|_| 3.0 * (2.0 * r4_unit(&mut seed) - 1.0)).collect();
        let (dg, dx, dy) = (gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<f32>(n).unwrap());
        dg.copy_from_host(&g).unwrap();
        dx.copy_from_host(&x).unwrap();
        let rc = unsafe { ew0::laiath_esimd_sigmoid_mul(dg.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0);
        let y = r4_d2h_f32(&gpu, &dy, n);
        println!("INK2-R4-EXIST-HASH sigmoid_mul n={n} {:016x}", r4_fnv(y.iter().map(|v| v.to_bits())));
    }
    // l2clip f32: q shape (scale + tau), k shape (none), rel shape dim 16.
    for &(t, hh, dim, with) in &[(290usize, 24usize, 128usize, true), (290, 8, 128, false), (290, 24, 16, true)] {
        let x: Vec<f32> = (0..t * hh * dim).map(|_| 4.0 * (2.0 * r4_unit(&mut seed) - 1.0)).collect();
        let sc: Vec<f32> = (0..hh * dim).map(|_| 0.5 + r4_unit(&mut seed)).collect();
        let tau: Vec<f32> = (0..t).map(|_| 0.75 + 0.5 * r4_unit(&mut seed)).collect();
        let (dx, ds, dt, dy) = (gpu.alloc::<f32>(x.len()).unwrap(), gpu.alloc::<f32>(sc.len()).unwrap(), gpu.alloc::<f32>(t).unwrap(), gpu.alloc::<f32>(x.len()).unwrap());
        dx.copy_from_host(&x).unwrap();
        ds.copy_from_host(&sc).unwrap();
        dt.copy_from_host(&tau).unwrap();
        let (sp, tp) = if with { (ds.as_ptr(), dt.as_ptr()) } else { (std::ptr::null(), std::ptr::null()) };
        let rc = unsafe { elementwise::laiath_inkling2_l2clip_scale_f32(dx.as_ptr(), dy.as_mut_ptr(), sp, tp, 9.0, t as i32, hh as i32, dim as i32) };
        assert_eq!(rc, 0);
        let y = r4_d2h_f32(&gpu, &dy, x.len());
        println!("INK2-R4-EXIST-HASH l2clip t={t} h={hh} dim={dim} scale_tau={with} {:016x}", r4_fnv(y.iter().map(|v| v.to_bits())));
    }
    // f32_to_bf16 and bf16_to_f32_copy with specials.
    {
        let n = 290 * 3072 + 37;
        let specials = [
            f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e-40, -1.0e-40, 0.0, -0.0, f32::MAX,
            f32::from_bits(0x7f80_0001), f32::from_bits(0x3f80_8000), f32::from_bits(0x3f81_8000),
        ];
        let x: Vec<f32> = (0..n).map(|i| if i % 97 < specials.len() { specials[i % 97] } else { 8.0 * (2.0 * r4_unit(&mut seed) - 1.0) }).collect();
        let (dx, db, dz) = (gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<u16>(n).unwrap(), gpu.alloc::<f32>(n).unwrap());
        dx.copy_from_host(&x).unwrap();
        let rc = unsafe { elementwise::laiath_f32_to_bf16(dx.as_ptr(), db.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0);
        let b = r4_d2h_u16(&gpu, &db, n);
        println!("INK2-R4-EXIST-HASH f32_to_bf16 n={n} {:016x}", r4_fnv(b.iter().map(|v| *v as u32)));
        let rc = unsafe { ew0::laiath_esimd_bf16_to_f32_copy(db.as_ptr(), dz.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0);
        let z = r4_d2h_f32(&gpu, &dz, n);
        println!("INK2-R4-EXIST-HASH bf16_to_f32_copy n={n} {:016x}", r4_fnv(z.iter().map(|v| v.to_bits())));
    }
    println!("*** PASS *** test_inkling2_r4_existing_symbols_hash");
}

/// S4 perf r4 F1: `laiath_softmax_cols_scaled(src [ns][m] -> dst [m][ns])` is bitwise equal to the HEAD
/// mix chain `transpose_htd_to_thd_f32(ns, m, 1)` + `esimd_mul_scalar(scale)` + `softmax(m, ns)` for
/// ns 1..=5 and m in {1,7,13,290,512}, with large negatives and ties; nothing past `m*ns` is written and an
/// overlapping call is refused (-4).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_r4_softmax_cols_scaled_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1222_0004_00f1u64;
    let sentinel = f32::from_bits(0x7fc0_dead);
    let pad = 64usize;
    let mut cases = 0usize;
    for &scale in &[1.0f32 / (2304f32).sqrt(), 1.0f32] {
        for ns in 1..=5usize {
            for &m in &[1usize, 7, 13, 290, 512] {
                let n = ns * m;
                let x: Vec<f32> = (0..n)
                    .map(|i| match i % 13 {
                        0 => -1.0e4,
                        1 | 2 => 3.25,
                        3 => -88.0,
                        _ => 60.0 * (2.0 * r4_unit(&mut seed) - 1.0),
                    })
                    .collect();
                let dx = gpu.alloc::<f32>(n).unwrap();
                dx.copy_from_host(&x).unwrap();
                // HEAD chain.
                let (dt, dr) = (gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<f32>(n).unwrap());
                unsafe {
                    assert_eq!(elementwise::laiath_transpose_htd_to_thd_f32(dx.as_ptr(), dt.as_mut_ptr(), ns as i32, m as i32, 1), 0);
                    assert_eq!(elementwise::laiath_esimd_mul_scalar(dt.as_mut_ptr(), scale, n as i32), 0);
                    assert_eq!(elementwise::laiath_softmax(dt.as_ptr(), dr.as_mut_ptr(), m as i32, ns as i32), 0);
                }
                let want = r4_d2h_f32(&gpu, &dr, n);
                // Fused, into a sentinel-filled buffer.
                let dy = gpu.alloc::<f32>(n + pad).unwrap();
                dy.copy_from_host(&vec![sentinel; n + pad]).unwrap();
                let rc = unsafe { elementwise::laiath_softmax_cols_scaled(dx.as_ptr(), dy.as_mut_ptr(), m as i32, ns as i32, scale) };
                assert_eq!(rc, 0);
                let got = r4_d2h_f32(&gpu, &dy, n + pad);
                let nd = r4_ndiff_f32(&got[..n], &want);
                assert_eq!(nd, 0, "softmax_cols_scaled ns={ns} m={m} scale={scale}: {nd} of {n} differ");
                assert!(got[n..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "write past m*ns at ns={ns} m={m}");
                assert!(want.iter().all(|v| v.is_finite()));
                cases += 1;
            }
        }
    }
    // Negative control: src/dst overlap is refused.
    let d = gpu.alloc::<f32>(64).unwrap();
    let rc = unsafe { elementwise::laiath_softmax_cols_scaled(d.as_ptr(), d.as_mut_ptr(), 8, 4, 1.0) };
    assert_eq!(rc, -4, "overlap must be refused");
    println!("INK2-R4-F1 softmax_cols_scaled: {cases} shapes (ns 1..=5 x m {{1,7,13,290,512}} x 2 scales) bitwise == HEAD chain, sentinel ok, overlap rc=-4");
    println!("*** PASS *** test_inkling2_r4_softmax_cols_scaled_bitwise");
}

/// S4 perf r4 F2/F2b: `laiath_esimd_rms_norm_mt_pair_ld` writes `rms(x0)` to columns `0..ncols` and `rms(x1)` to
/// `ncols..2*ncols` of each `dst_ld` row, every row bitwise equal to `laiath_esimd_rms_norm_mt` (the HEAD
/// rms x2 + transpose gives the same layout), for m in {1,13,290,512}, ncols 2304 and 2311, dst_ld 2*ncols and
/// 2*ncols+5, both halves / x0 only / x1 only. Untouched memory (gap columns, unwritten half, past the end)
/// keeps its sentinel; invalid calls are refused (-4).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_r4_rms_pair_ld_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1222_0004_00f2u64;
    let sentinel = f32::from_bits(0x7fc0_beef);
    let mut cases = 0usize;
    for &nc in &[2304usize, 2311] {
        for &m in &[1usize, 13, 290, 512] {
            let x0: Vec<f32> = (0..m * nc).map(|_| 6.0 * (2.0 * r4_unit(&mut seed) - 1.0)).collect();
            let x1: Vec<f32> = (0..m * nc).map(|i| if i % 31 == 0 { 0.0 } else { 300.0 * (2.0 * r4_unit(&mut seed) - 1.0) }).collect();
            let w: Vec<f32> = if nc == 2304 { vec![1.0; nc] } else { (0..nc).map(|_| 0.5 + r4_unit(&mut seed)).collect() };
            let (dx0, dx1, dw) = (gpu.alloc::<f32>(m * nc).unwrap(), gpu.alloc::<f32>(m * nc).unwrap(), gpu.alloc::<f32>(nc).unwrap());
            dx0.copy_from_host(&x0).unwrap();
            dx1.copy_from_host(&x1).unwrap();
            dw.copy_from_host(&w).unwrap();
            let (dr0, dr1) = (gpu.alloc::<f32>(m * nc).unwrap(), gpu.alloc::<f32>(m * nc).unwrap());
            unsafe {
                assert_eq!(elementwise::laiath_esimd_rms_norm_mt(dx0.as_ptr(), dw.as_ptr(), dr0.as_mut_ptr(), m as i32, nc as i32, 1e-6), 0);
                assert_eq!(elementwise::laiath_esimd_rms_norm_mt(dx1.as_ptr(), dw.as_ptr(), dr1.as_mut_ptr(), m as i32, nc as i32, 1e-6), 0);
            }
            let (r0, r1) = (r4_d2h_f32(&gpu, &dr0, m * nc), r4_d2h_f32(&gpu, &dr1, m * nc));
            for &ld in &[2 * nc, 2 * nc + 5] {
                for variant in 0..3 {
                    let (p0, p1) = match variant {
                        0 => (dx0.as_ptr(), dx1.as_ptr()),
                        1 => (dx0.as_ptr(), std::ptr::null()),
                        _ => (std::ptr::null(), dx1.as_ptr()),
                    };
                    let total = m * ld + 32;
                    let dd = gpu.alloc::<f32>(total).unwrap();
                    dd.copy_from_host(&vec![sentinel; total]).unwrap();
                    let rc = unsafe { elementwise::laiath_esimd_rms_norm_mt_pair_ld(p0, p1, dw.as_ptr(), dd.as_mut_ptr(), m as i32, nc as i32, 1e-6, ld as i32) };
                    assert_eq!(rc, 0);
                    let got = r4_d2h_f32(&gpu, &dd, total);
                    let sbits = sentinel.to_bits();
                    for r in 0..m {
                        let row = &got[r * ld..r * ld + 2 * nc];
                        let h0 = &row[..nc];
                        let h1 = &row[nc..];
                        if variant != 2 {
                            let nd = r4_ndiff_f32(h0, &r0[r * nc..(r + 1) * nc]);
                            assert_eq!(nd, 0, "pair_ld x0 half m={m} nc={nc} ld={ld} v={variant} row {r}: {nd} differ");
                        } else {
                            assert!(h0.iter().all(|v| v.to_bits() == sbits), "x0 half written with x0 null, row {r}");
                        }
                        if variant != 1 {
                            let nd = r4_ndiff_f32(h1, &r1[r * nc..(r + 1) * nc]);
                            assert_eq!(nd, 0, "pair_ld x1 half m={m} nc={nc} ld={ld} v={variant} row {r}: {nd} differ");
                        } else {
                            assert!(h1.iter().all(|v| v.to_bits() == sbits), "x1 half written with x1 null, row {r}");
                        }
                        let gap_end = if r + 1 < m { (r + 1) * ld } else { total };
                        assert!(got[r * ld + 2 * nc..gap_end].iter().all(|v| v.to_bits() == sbits), "gap/tail written m={m} ld={ld} row {r}");
                    }
                    cases += 1;
                }
            }
        }
    }
    // Negative controls.
    let a = gpu.alloc::<f32>(4 * 64).unwrap();
    let w = gpu.alloc::<f32>(64).unwrap();
    let o = gpu.alloc::<f32>(4 * 128).unwrap();
    unsafe {
        assert_eq!(elementwise::laiath_esimd_rms_norm_mt_pair_ld(std::ptr::null(), std::ptr::null(), w.as_ptr(), o.as_mut_ptr(), 4, 64, 1e-6, 128), -4);
        assert_eq!(elementwise::laiath_esimd_rms_norm_mt_pair_ld(a.as_ptr(), a.as_ptr(), w.as_ptr(), o.as_mut_ptr(), 4, 64, 1e-6, 127), -4);
        assert_eq!(elementwise::laiath_esimd_rms_norm_mt_pair_ld(o.as_ptr(), std::ptr::null(), w.as_ptr(), o.as_mut_ptr(), 2, 64, 1e-6, 128), -4);
    }
    println!("INK2-R4-F2 rms_norm_mt_pair_ld: {cases} cases (m {{1,13,290,512}} x ncols {{2304,2311}} x ld {{2n,2n+5}} x {{both,x0,x1}}) bitwise == rms_norm_mt, sentinel ok, invalid rc=-4");
    println!("*** PASS *** test_inkling2_r4_rms_pair_ld_bitwise");
}

/// S4 perf r4 F3: `laiath_esimd_sigmoid_mul_bf16in(gate, x_bf16)` is bitwise equal to
/// `laiath_esimd_bf16_to_f32_copy` + `laiath_esimd_sigmoid_mul` (n with and without an EPT tail, tail-only n,
/// bf16 specials: NaN, inf, denormal, signed zero; gates up to +-100). NaN results compare as NaN (payload not
/// asserted; the call site sees no NaN); every other position compares bits.
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_r4_sigmoid_mul_bf16in_bitwise() {
    use laiath_kernels::elementwise_q4_0 as ew0;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1222_0004_00f3u64;
    let specials: [u16; 10] = [0x7fc0, 0xffc0, 0x7f80, 0xff80, 0x0001, 0x8001, 0x0000, 0x8000, 0x7f7f, 0x3f80];
    let pad = 32usize;
    let sentinel = f32::from_bits(0x7fc0_cafe);
    for &n in &[5usize, 64, 290 * 3072, 290 * 3072 + 37, 512 * 3072] {
        let g: Vec<f32> = (0..n).map(|i| if i % 53 == 0 { 100.0 * (2.0 * r4_unit(&mut seed) - 1.0) } else { 12.0 * (2.0 * r4_unit(&mut seed) - 1.0) }).collect();
        let xb: Vec<u16> = (0..n)
            .map(|i| if i % 89 < specials.len() { specials[i % 89] } else { ((3.0 * (2.0 * r4_unit(&mut seed) - 1.0)).to_bits() >> 16) as u16 })
            .collect();
        let (dg, dxb, dxf, dr) = (gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<u16>(n).unwrap(), gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<f32>(n).unwrap());
        dg.copy_from_host(&g).unwrap();
        dxb.copy_from_host(&xb).unwrap();
        unsafe {
            assert_eq!(ew0::laiath_esimd_bf16_to_f32_copy(dxb.as_ptr(), dxf.as_mut_ptr(), n as i32), 0);
            assert_eq!(ew0::laiath_esimd_sigmoid_mul(dg.as_ptr(), dxf.as_ptr(), dr.as_mut_ptr(), n as i32), 0);
        }
        let want = r4_d2h_f32(&gpu, &dr, n);
        let dy = gpu.alloc::<f32>(n + pad).unwrap();
        dy.copy_from_host(&vec![sentinel; n + pad]).unwrap();
        let rc = unsafe { ew0::laiath_esimd_sigmoid_mul_bf16in(dg.as_ptr(), dxb.as_ptr(), dy.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0);
        let got = r4_d2h_f32(&gpu, &dy, n + pad);
        let nan = want.iter().filter(|v| v.is_nan()).count();
        let bad = got[..n].iter().zip(&want).filter(|(a, b)| !(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))).count();
        assert_eq!(bad, 0, "sigmoid_mul_bf16in n={n}: {bad} differ");
        assert!(got[n..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "write past n at n={n}");
        println!("INK2-R4-F3 sigmoid_mul_bf16in n={n}: bitwise == copy+sigmoid_mul ({nan} NaN positions), sentinel ok");
    }
    let d = gpu.alloc::<f32>(64).unwrap();
    let rc = unsafe { ew0::laiath_esimd_sigmoid_mul_bf16in(d.as_ptr(), d.as_ptr() as *const u16, d.as_mut_ptr(), 16) };
    assert_eq!(rc, -4, "dst overlapping x must be refused");
    println!("*** PASS *** test_inkling2_r4_sigmoid_mul_bf16in_bitwise");
}

/// S4 perf r4 F4: `laiath_inkling2_l2clip_scale_f32_bf16out` is bitwise equal (u16) to
/// `laiath_inkling2_l2clip_scale_f32` + `laiath_f32_to_bf16` for dim 128 (q: scale + tau; k: none) and dim 16,
/// tokens {1,13,290,512}, inputs with NaN, inf, denormals, zero heads and RNE ties; nothing past the end is
/// written and an overlapping call is refused (-1).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_r4_l2clip_bf16out_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1222_0004_00f4u64;
    let specials = [
        f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e-40, -1.0e-40, 0.0, -0.0,
        f32::from_bits(0x3f80_8000), f32::from_bits(0x3f81_8000), 1.0e30,
    ];
    let pad = 64usize;
    let mut cases = 0usize;
    for &(hh, dim, with) in &[(24usize, 128usize, true), (8, 128, false), (24, 16, true)] {
        for &t in &[1usize, 13, 290, 512] {
            let n = t * hh * dim;
            let x: Vec<f32> = (0..n)
                .map(|i| {
                    let head = i / dim;
                    if head % 37 == 5 {
                        0.0 // whole zero head
                    } else if head % 41 == 7 && i % dim < specials.len() {
                        specials[i % dim]
                    } else if head % 3 == 0 {
                        0.01 * (2.0 * r4_unit(&mut seed) - 1.0) // below the clip threshold
                    } else {
                        4.0 * (2.0 * r4_unit(&mut seed) - 1.0)
                    }
                })
                .collect();
            let sc: Vec<f32> = (0..hh * dim).map(|_| 0.5 + r4_unit(&mut seed)).collect();
            let tau: Vec<f32> = (0..t).map(|_| 0.75 + 0.5 * r4_unit(&mut seed)).collect();
            let (dx, ds, dt, dtmp, dref) = (
                gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<f32>(sc.len()).unwrap(), gpu.alloc::<f32>(t).unwrap(),
                gpu.alloc::<f32>(n).unwrap(), gpu.alloc::<u16>(n).unwrap(),
            );
            dx.copy_from_host(&x).unwrap();
            ds.copy_from_host(&sc).unwrap();
            dt.copy_from_host(&tau).unwrap();
            let (sp, tp) = if with { (ds.as_ptr(), dt.as_ptr()) } else { (std::ptr::null(), std::ptr::null()) };
            unsafe {
                assert_eq!(elementwise::laiath_inkling2_l2clip_scale_f32(dx.as_ptr(), dtmp.as_mut_ptr(), sp, tp, 9.0, t as i32, hh as i32, dim as i32), 0);
                assert_eq!(elementwise::laiath_f32_to_bf16(dtmp.as_ptr(), dref.as_mut_ptr(), n as i32), 0);
            }
            let want = r4_d2h_u16(&gpu, &dref, n);
            let dy = gpu.alloc::<u16>(n + pad).unwrap();
            dy.copy_from_host(&vec![0xbeefu16; n + pad]).unwrap();
            let rc = unsafe { elementwise::laiath_inkling2_l2clip_scale_f32_bf16out(dx.as_ptr(), dy.as_mut_ptr(), sp, tp, 9.0, t as i32, hh as i32, dim as i32) };
            assert_eq!(rc, 0);
            let got = r4_d2h_u16(&gpu, &dy, n + pad);
            let nd = got[..n].iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(nd, 0, "l2clip bf16out t={t} h={hh} dim={dim} scale_tau={with}: {nd} of {n} differ");
            assert!(got[n..].iter().all(|v| *v == 0xbeef), "write past n at t={t} h={hh} dim={dim}");
            cases += 1;
        }
    }
    let d = gpu.alloc::<f32>(2 * 128).unwrap();
    let rc = unsafe { elementwise::laiath_inkling2_l2clip_scale_f32_bf16out(d.as_ptr(), d.as_mut_ptr() as *mut u16, std::ptr::null(), std::ptr::null(), 9.0, 1, 2, 128) };
    assert_eq!(rc, -1, "out overlapping x must be refused");
    println!("INK2-R4-F4 l2clip_bf16out: {cases} shapes (dim 128 q/k + dim 16 x t {{1,13,290,512}}) u16 bitwise == clip+f32_to_bf16 (NaN/inf/denormal/zero heads), sentinel ok, overlap rc=-1");
    println!("*** PASS *** test_inkling2_r4_l2clip_bf16out_bitwise");
}

// ---------------------------------------------------------------------------------------------------------------
// S4 perf round 8 (inkling2 prefill glue, task 12-08-inkling-2-mini-enable-s4-perf).
// ---------------------------------------------------------------------------------------------------------------

/// S4 perf r8 M1: `laiath_mix_wsum_f32_mq_rows` (nq queries over the same states in one launch) is bitwise equal
/// to nq calls of the HEAD `laiath_moe_weighted_sum_f32_m_rows` (one per query) for ns 2..=5, nq 2..=4,
/// m 1..=8, 512 and 4096 (distinct per-row inputs, n 2304); every row also equals a host oracle that rounds the
/// product before the add (no FMA contraction). Row invariance: for m 2..=8 every row r equals the m=1 call on
/// row r alone. Nothing past `m*n` is written; invalid calls return -4.
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_r8_mix_wsum_mq_bitwise() {
    use laiath_kernels::elementwise_q4_0 as ew0;
    const H: usize = 2304;
    const CAP: usize = 4096;
    const MAXQ: usize = 4;
    const MAXS: usize = 5;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1223_0008_0001u64;
    let sentinel = f32::from_bits(0x7fc0_dead);
    // States [MAXS][CAP][H], distinct per row; a few large magnitudes and signed zeros.
    let src: Vec<f32> = (0..MAXS * CAP * H)
        .map(|i| match i % 101 {
            0 => 3.0e4,
            1 => -0.0,
            2 => 0.0,
            _ => 8.0 * (2.0 * r4_unit(&mut seed) - 1.0),
        })
        .collect();
    let dsrc = gpu.alloc::<f32>(src.len()).unwrap();
    dsrc.copy_from_host(&src).unwrap();
    let mut shapes: Vec<(usize, usize, usize)> = Vec::new();
    for ns in 2..=MAXS {
        for nq in 2..=MAXQ {
            for &m in &[1usize, 2, 3, 4, 5, 6, 7, 8, 512] {
                shapes.push((ns, nq, m));
            }
        }
        shapes.push((ns, 3, CAP));
    }
    let mut cases = 0usize;
    for &(ns, nq, m) in &shapes {
        // idx[t*ns+j] = j*CAP + t (the mix layout: slot j, row t); weights [nq][m][ns] with stride m*ns + 3.
        let idx: Vec<i32> = (0..m * ns).map(|e| ((e % ns) * CAP + e / ns) as i32).collect();
        let qs = m * ns + 3;
        let w: Vec<f32> = (0..nq * qs).map(|e| if e % 37 == 5 { 0.0 } else { r4_unit(&mut seed) }).collect();
        let (didx, dw) = (gpu.alloc::<i32>(idx.len()).unwrap(), gpu.alloc::<f32>(w.len()).unwrap());
        didx.copy_from_host(&idx).unwrap();
        dw.copy_from_host(&w).unwrap();
        let n = m * H;
        // HEAD: one `_m_rows` per query.
        let mut want: Vec<Vec<f32>> = Vec::new();
        for q in 0..nq {
            let d = gpu.alloc::<f32>(n).unwrap();
            let rc = unsafe {
                ew0::laiath_moe_weighted_sum_f32_m_rows(dsrc.as_ptr(), didx.as_ptr(), dw.as_ptr().add(q * qs), std::ptr::null(),
                    d.as_mut_ptr(), std::ptr::null_mut(), m as i32, ns as i32, H as i32)
            };
            assert_eq!(rc, 0);
            want.push(r4_d2h_f32(&gpu, &d, n));
        }
        // Fused, sentinel-filled outputs with a tail.
        let outs: Vec<_> = (0..MAXQ).map(|_| {
            let d = gpu.alloc::<f32>(n + 64).unwrap();
            d.copy_from_host(&vec![sentinel; n + 64]).unwrap();
            d
        }).collect();
        let op = |q: usize| if q < nq { outs[q].as_mut_ptr() } else { std::ptr::null_mut() };
        let rc = unsafe {
            ew0::laiath_mix_wsum_f32_mq_rows(dsrc.as_ptr(), didx.as_ptr(), dw.as_ptr(), qs as i32, op(0), op(1), op(2), op(3),
                nq as i32, m as i32, ns as i32, H as i32)
        };
        assert_eq!(rc, 0);
        for q in 0..nq {
            let got = r4_d2h_f32(&gpu, &outs[q], n + 64);
            let nd = r4_ndiff_f32(&got[..n], &want[q]);
            let first = (0..n).find(|&e| got[e].to_bits() != want[q][e].to_bits())
                .map(|e| format!("first e={e} got={:#010x} want={:#010x}", got[e].to_bits(), want[q][e].to_bits())).unwrap_or_default();
            assert_eq!(nd, 0, "mix wsum mq ns={ns} nq={nq} m={m} q={q}: {nd} of {n} differ from _m_rows ({first})");
            assert!(got[n..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "write past m*n at ns={ns} nq={nq} m={m} q={q}");
            // Host oracle: product rounded, then the add (no contraction), slot order 0..ns.
            for t in 0..m {
                for i in 0..H {
                    let mut acc = 0.0f32;
                    for j in 0..ns {
                        let p = w[q * qs + t * ns + j] * src[(j * CAP + t) * H + i];
                        acc = std::hint::black_box(acc) + std::hint::black_box(p);
                    }
                    assert_eq!(got[t * H + i].to_bits(), acc.to_bits(), "host oracle ns={ns} nq={nq} m={m} q={q} t={t} i={i}");
                }
            }
        }
        // Row invariance: row r alone (m=1, its own idx/w rows) equals row r of the batch.
        if (2..=8).contains(&m) {
            let one = gpu.alloc::<f32>(MAXQ * H).unwrap();
            for r in 0..m {
                let rc = unsafe {
                    ew0::laiath_mix_wsum_f32_mq_rows(dsrc.as_ptr(), didx.as_ptr().add(r * ns), dw.as_ptr().add(r * ns), qs as i32,
                        one.as_mut_ptr(), one.as_mut_ptr().add(H), one.as_mut_ptr().add(2 * H), one.as_mut_ptr().add(3 * H),
                        nq as i32, 1, ns as i32, H as i32)
                };
                assert_eq!(rc, 0);
                let g1 = r4_d2h_f32(&gpu, &one, MAXQ * H);
                for q in 0..nq {
                    let nd = r4_ndiff_f32(&g1[q * H..(q + 1) * H], &want[q][r * H..(r + 1) * H]);
                    assert_eq!(nd, 0, "row invariance ns={ns} nq={nq} m={m} r={r} q={q}: {nd} differ");
                }
            }
        }
        cases += 1;
    }
    // Negative controls.
    let d = gpu.alloc::<f32>(H).unwrap();
    let w = gpu.alloc::<f32>(64).unwrap();
    let ix = gpu.alloc::<i32>(64).unwrap();
    unsafe {
        let p = d.as_mut_ptr();
        assert_eq!(ew0::laiath_mix_wsum_f32_mq_rows(dsrc.as_ptr(), ix.as_ptr(), w.as_ptr(), 8, p, p, p, p, 5, 2, 4, H as i32), -4, "nq 5");
        assert_eq!(ew0::laiath_mix_wsum_f32_mq_rows(dsrc.as_ptr(), ix.as_ptr(), w.as_ptr(), 7, p, p, p, p, 2, 2, 4, H as i32), -4, "w_qstride < m*k");
        assert_eq!(ew0::laiath_mix_wsum_f32_mq_rows(dsrc.as_ptr(), ix.as_ptr(), w.as_ptr(), 8, p, std::ptr::null_mut(), p, p, 2, 2, 4, H as i32), -4, "null d1");
        assert_eq!(ew0::laiath_mix_wsum_f32_mq_rows(dsrc.as_ptr(), ix.as_ptr(), w.as_ptr(), 72, p, p, p, p, 2, 2, 9, H as i32), -4, "k 9");
    }
    println!("INK2-R8-M1 mix_wsum_mq: {cases} shapes (ns 2..=5 x nq 2..=4 x m 1..=8,512; ns 2..=5 x nq 3 x m 4096) bitwise == per-query _m_rows and host no-FMA oracle, row invariance m 2..=8, sentinel ok, invalid rc=-4");
    println!("*** PASS *** test_inkling2_r8_mix_wsum_mq_bitwise");
}

/// S4 perf r8 R1: `laiath_esimd_gated_act_bf16io_pk` (bf16 pairs moved as u32 words, 128 elements per
/// work-item) is bitwise equal to the HEAD `laiath_esimd_gated_act_bf16io` for SITU (up_cap 0 and 25) and SWIGLU,
/// rows 1..=8, 290, 512 and 4096, inter 1152 (no tail) and 1160 (scalar tail), fused gate_up stride 2*inter, plus
/// the exact in-place form, with NaN / inf / denormal / signed-zero / large inputs. Row invariance: for rows 2..=8
/// every row equals the rows=1 call on that row. Nothing past rows*inter is written; invalid calls return -4.
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_r8_gated_act_pk_bitwise() {
    use laiath_kernels::elementwise_q4_0 as ew0;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1223_0008_00a1u64;
    let specials: [u16; 12] = [0x7fc0, 0xffc1, 0x7f80, 0xff80, 0x0001, 0x8001, 0x0000, 0x8000, 0x7f7f, 0xff7f, 0x4100, 0xc2c8];
    let bf = |x: f32| (x.to_bits() >> 16) as u16;
    let mut cases = 0usize;
    for &(mode, gcap, ucap) in &[(ew0::GATED_ACT_SITU, 4.0f32, 0.0f32), (ew0::GATED_ACT_SITU, 4.0, 25.0), (ew0::GATED_ACT_SWIGLU, 0.0, 0.0)] {
        for &inter in &[1152usize, 1160] {
            let st = 2 * inter;
            for &rows in &[1usize, 2, 3, 4, 5, 6, 7, 8, 290, 512, 4096] {
                let gu: Vec<u16> = (0..rows * st)
                    .map(|i| if i % 89 < specials.len() { specials[i % 89] } else { bf(30.0 * (2.0 * r4_unit(&mut seed) - 1.0)) })
                    .collect();
                let dgu = gpu.alloc::<u16>(gu.len()).unwrap();
                dgu.copy_from_host(&gu).unwrap();
                let n = rows * inter;
                let (dref, dpk) = (gpu.alloc::<u16>(n).unwrap(), gpu.alloc::<u16>(n + 128).unwrap());
                dpk.copy_from_host(&vec![0xbeefu16; n + 128]).unwrap();
                unsafe {
                    assert_eq!(ew0::laiath_esimd_gated_act_bf16io(dgu.as_ptr(), dgu.as_ptr().add(inter), dref.as_mut_ptr(),
                        rows as i32, inter as i32, st as i32, mode, gcap, ucap), 0);
                    assert_eq!(ew0::laiath_esimd_gated_act_bf16io_pk(dgu.as_ptr(), dgu.as_ptr().add(inter), dpk.as_mut_ptr(),
                        rows as i32, inter as i32, st as i32, mode, gcap, ucap), 0);
                }
                let want = r4_d2h_u16(&gpu, &dref, n);
                let got = r4_d2h_u16(&gpu, &dpk, n + 128);
                let nd = got[..n].iter().zip(&want).filter(|(a, b)| a != b).count();
                assert_eq!(nd, 0, "gated_act pk mode={mode} ucap={ucap} inter={inter} rows={rows}: {nd} of {n} differ");
                assert!(got[n..].iter().all(|v| *v == 0xbeef), "write past rows*inter mode={mode} inter={inter} rows={rows}");
                if (2..=8).contains(&rows) {
                    let one = gpu.alloc::<u16>(inter).unwrap();
                    for r in 0..rows {
                        unsafe {
                            assert_eq!(ew0::laiath_esimd_gated_act_bf16io_pk(dgu.as_ptr().add(r * st), dgu.as_ptr().add(r * st + inter),
                                one.as_mut_ptr(), 1, inter as i32, st as i32, mode, gcap, ucap), 0);
                        }
                        let g1 = r4_d2h_u16(&gpu, &one, inter);
                        assert!(g1 == want[r * inter..(r + 1) * inter], "row invariance mode={mode} inter={inter} rows={rows} r={r}");
                    }
                }
                cases += 1;
            }
            // Exact in-place form (gate == dst, in_stride == inter), rows 7.
            let rows = 7usize;
            let g: Vec<u16> = (0..rows * inter).map(|_| bf(10.0 * (2.0 * r4_unit(&mut seed) - 1.0))).collect();
            let u: Vec<u16> = (0..rows * inter).map(|_| bf(10.0 * (2.0 * r4_unit(&mut seed) - 1.0))).collect();
            let (dg1, dg2, du) = (gpu.alloc::<u16>(g.len()).unwrap(), gpu.alloc::<u16>(g.len()).unwrap(), gpu.alloc::<u16>(u.len()).unwrap());
            dg1.copy_from_host(&g).unwrap();
            dg2.copy_from_host(&g).unwrap();
            du.copy_from_host(&u).unwrap();
            unsafe {
                assert_eq!(ew0::laiath_esimd_gated_act_bf16io(dg1.as_ptr(), du.as_ptr(), dg1.as_mut_ptr(), rows as i32, inter as i32, inter as i32, mode, gcap, ucap), 0);
                assert_eq!(ew0::laiath_esimd_gated_act_bf16io_pk(dg2.as_ptr(), du.as_ptr(), dg2.as_mut_ptr(), rows as i32, inter as i32, inter as i32, mode, gcap, ucap), 0);
            }
            assert!(r4_d2h_u16(&gpu, &dg1, g.len()) == r4_d2h_u16(&gpu, &dg2, g.len()), "in-place mode={mode} inter={inter}");
            cases += 1;
        }
    }
    // Negative controls: the same -4 contract as the u16 entry.
    let d = gpu.alloc::<u16>(4 * 2304).unwrap();
    unsafe {
        let p = d.as_mut_ptr();
        assert_eq!(ew0::laiath_esimd_gated_act_bf16io_pk(p, p.add(1152), p, 2, 1152, 2304, ew0::GATED_ACT_SITU, 4.0, 0.0), -4, "overlap");
        assert_eq!(ew0::laiath_esimd_gated_act_bf16io_pk(p, p.add(1152), p.add(4608), 1, 1150, 2304, ew0::GATED_ACT_SITU, 4.0, 0.0), -4, "inter % 8");
        assert_eq!(ew0::laiath_esimd_gated_act_bf16io_pk(p, p.add(1152), p.add(4608), 1, 1152, 2304, ew0::GATED_ACT_SITU, 0.0, 0.0), -4, "gate_cap 0");
        assert_eq!(ew0::laiath_esimd_gated_act_bf16io_pk(p, p.add(1152), p.add(4608), 1, 1152, 2304, 7, 4.0, 0.0), -4, "mode 7");
    }
    println!("INK2-R8-R1 gated_act_bf16io_pk: {cases} shapes (SITU ucap 0/25 + SWIGLU x inter 1152/1160 x rows 1..=8,290,512,4096 + in-place) u16 bitwise == HEAD bf16io, row invariance rows 2..=8, sentinel ok, invalid rc=-4");
    println!("*** PASS *** test_inkling2_r8_gated_act_pk_bitwise");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer decode attention (`laiath_muse_glimmer_decode_attn_gated_lgrf`, LGRF lib): 32 q / 2 kv heads,
// head_dim 128, page 64, sigmoid output gate, window 2048 (sliding layers) or 0 (global layers).
// ---------------------------------------------------------------------------

/// Inputs of the muse-glimmer decode attention test: q / gate f32 [32, 128], bf16 K / V pools of `MGDA_POOL_BLOCKS`
/// pages ([rows, 2, 128]), a scrambled 128-entry block table, and hot keys (aligned with the shared q direction of
/// each kv group, large V) at logical positions inside and outside the windows and past attend_len in the last page
/// of the tested contexts, so reading a masked key or a key at or past attend_len moves the output.
const MGDA_POOL_BLOCKS: usize = 160;
const MGDA_HOT: [usize; 16] = [5, 100, 1500, 2047, 2060, 3000, 4040, 4090, 4100, 5000, 6200, 7000, 8000, 8110, 8125, 8191];

fn mgda_inputs() -> (Vec<f32>, Vec<f32>, Vec<u16>, Vec<u16>, Vec<i32>) {
    let (hq, hkv, hd, page) = (32usize, 2usize, 128usize, 64usize);
    let mut s = 0x6d67_6461_2026_1226u64;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let mut gauss = || {
        let a = ((next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let b = (next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    };
    let bf = |v: f64| -> u16 { let u = (v as f32).to_bits(); ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16 };
    let u: Vec<f64> = (0..hkv * hd).map(|_| gauss()).collect();
    let mut q = vec![0f32; hq * hd];
    for h in 0..hq {
        for d in 0..hd { q[h * hd + d] = (1.5 * u[(h / 16) * hd + d] + gauss()) as f32; }
    }
    let gate: Vec<f32> = (0..hq * hd).map(|_| (1.5 * gauss()) as f32).collect();
    let rows = MGDA_POOL_BLOCKS * page;
    let mut k: Vec<u16> = (0..rows * hkv * hd).map(|_| bf(gauss())).collect();
    let mut v: Vec<u16> = (0..rows * hkv * hd).map(|_| bf(gauss())).collect();
    // scrambled physical blocks: a permutation of the pool, first 128 used (8192 / 64)
    let mut perm: Vec<i32> = (0..MGDA_POOL_BLOCKS as i32).collect();
    for i in (1..perm.len()).rev() {
        let j = ((gauss().abs() * 1e6) as usize) % (i + 1);
        perm.swap(i, j);
    }
    let bt: Vec<i32> = perm[..128].to_vec();
    for (i, &pos) in MGDA_HOT.iter().enumerate() {
        let row = bt[pos / page] as usize * page + pos % page;
        for g in 0..hkv {
            let a = 0.45 + 0.025 * (((i * 7 + g * 3) % 11) as f64);
            for d in 0..hd {
                k[(row * hkv + g) * hd + d] = bf(a * u[g * hd + d] + 0.1 * gauss());
                v[(row * hkv + g) * hd + d] = bf(3.0 * gauss());
            }
        }
    }
    (q, gate, k, v, bt)
}

/// f64 reference: dst = sigmoid(gate) * softmax(scale q.K[j]) V[j] over j in [lo, attend), lo = attend - window when
/// window > 0 and attend > window; bf16 K / V widened exactly.
fn mgda_reference(q: &[f32], gate: &[f32], k: &[u16], v: &[u16], bt: &[i32], attend: usize, window: usize) -> Vec<f64> {
    let (hd, page) = (128usize, 64usize);
    let w = |b: u16| f32::from_bits((b as u32) << 16) as f64;
    let lo = if window > 0 && attend > window { attend - window } else { 0 };
    let scale = 1.0 / (hd as f64).sqrt();
    let rows: Vec<usize> = (lo..attend).map(|j| bt[j / page] as usize * page + j % page).collect();
    let mut out = vec![0f64; 32 * hd];
    for h in 0..32 {
        let g = h / 16;
        let sc: Vec<f64> = rows.iter().map(|&r| {
            (0..hd).map(|d| q[h * hd + d] as f64 * w(k[(r * 2 + g) * hd + d])).sum::<f64>() * scale
        }).collect();
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
        let l: f64 = p.iter().sum();
        let mut o = vec![0f64; hd];
        for (&r, &pj) in rows.iter().zip(&p) {
            for d in 0..hd { o[d] += pj * w(v[(r * 2 + g) * hd + d]); }
        }
        for d in 0..hd {
            out[h * hd + d] = o[d] / l / (1.0 + (-(gate[h * hd + d] as f64)).exp());
        }
    }
    out
}

/// Muse-Glimmer decode attention vs the f64 CPU reference (banded causal softmax, sigmoid gate, bf16 K / V, scrambled
/// block table, hot keys past attend_len): contexts 1, 64, 65, 2047, 2049, 4036, 4096, 4097, 8101, 8192 with window
/// 2048 and 0 through the `_span` entry (min_span 1), cos >= 0.9999 and relmax <= 1e-3, two runs bit-identical with
/// the part buffers poisoned with NaN before each run (a read of a stale slot would surface). The production entry
/// either matches the `_span` output bit for bit (rc 0) or declines a short span with rc 2 and leaves dst untouched;
/// spans >= 64 must be served and span 1 declined (crossover 8 keys). Guard cases (wrong shape, window, page, seq_q, null gate,
/// context outside 1..8192, seq_k < attend_len) return 1 with dst untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_decode_attention_vs_cpu_ref() {
    use laiath_kernels::attention::{laiath_muse_glimmer_decode_attn_gated_lgrf, laiath_muse_glimmer_decode_attn_gated_lgrf_span};
    let gpu = GpuDevice::init().expect("GPU init");
    let (q, gate, k, v, bt) = mgda_inputs();
    let (hq, hd, page) = (32usize, 128usize, 64usize);
    let scale = 1.0f32 / (hd as f32).sqrt();
    const SLOTS: usize = 32768;
    let d_q = gpu.alloc::<f32>(q.len()).expect("alloc");
    let d_g = gpu.alloc::<f32>(gate.len()).expect("alloc");
    let d_k = gpu.alloc::<u16>(k.len()).expect("alloc");
    let d_v = gpu.alloc::<u16>(v.len()).expect("alloc");
    let d_bt = gpu.alloc::<i32>(bt.len()).expect("alloc");
    let d_po = gpu.alloc::<f32>(SLOTS * hd).expect("alloc");
    let d_pm = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_pl = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_dst = gpu.alloc::<f32>(hq * hd).expect("alloc");
    d_q.copy_from_host(&q).expect("h2d");
    d_g.copy_from_host(&gate).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_bt.copy_from_host(&bt).expect("h2d");
    let nan_po = vec![f32::NAN; SLOTS * hd];
    let nan_s = vec![f32::NAN; SLOTS];
    let sentinel = vec![7.25f32; hq * hd];
    let poison = || {
        d_po.copy_from_host(&nan_po).expect("h2d");
        d_pm.copy_from_host(&nan_s).expect("h2d");
        d_pl.copy_from_host(&nan_s).expect("h2d");
        d_dst.copy_from_host(&sentinel).expect("h2d");
    };
    let read = || -> Vec<f32> { gpu.sync(); let mut h = vec![0f32; hq * hd]; d_dst.copy_to_host(&mut h).expect("d2h"); h };
    // (seq_q, seq_k, n_q, n_kv, head_dim, pos_start, page, window, gate) -> rc of the span entry (min_span 1)
    let call_span = |seq_q: i32, seq_k: i32, nq: i32, nkv: i32, hdim: i32, pos: i32, pg: i32, win: i32, g: *const f32| -> i32 {
        unsafe {
            laiath_muse_glimmer_decode_attn_gated_lgrf_span(d_q.as_ptr(), d_dst.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(),
                d_pl.as_mut_ptr(), seq_q, seq_k, nq, nkv, hdim, scale, pos, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), pg, win, g, 1)
        }
    };
    let call_prod = |seq_q: i32, seq_k: i32, nq: i32, nkv: i32, hdim: i32, pos: i32, pg: i32, win: i32, g: *const f32| -> i32 {
        unsafe {
            laiath_muse_glimmer_decode_attn_gated_lgrf(d_q.as_ptr(), d_dst.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(),
                d_pl.as_mut_ptr(), seq_q, seq_k, nq, nkv, hdim, scale, pos, 2, 128, 128, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(),
                pg, 0, win, g)
        }
    };
    let stats = |g: &[f32], r: &[f64]| -> (f64, f64) {
        let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (a, b) in g.iter().zip(r) {
            let a = *a as f64;
            gr += a * b; g2 += a * a; r2 += b * b;
            mx = mx.max((a - b).abs()); rmax = rmax.max(b.abs());
        }
        (gr / (g2.sqrt() * r2.sqrt()).max(1e-30), mx / rmax.max(1e-30))
    };
    let untouched = |h: &[f32]| h.iter().all(|x| x.to_bits() == 7.25f32.to_bits());
    let gp = d_g.as_ptr();
    let mut worst = (1.0f64, 0.0f64);
    for &ctx in &[1usize, 64, 65, 2047, 2049, 4036, 4096, 4097, 8101, 8192] {
        for &win in &[2048usize, 0] {
            let lo = if win > 0 && ctx > win { ctx - win } else { 0 };
            let span = ctx - lo;
            let refv = mgda_reference(&q, &gate, &k, &v, &bt, ctx, win);
            let mut first: Option<Vec<f32>> = None;
            for run in 0..2 {
                poison();
                let rc = call_span(1, ctx as i32, 32, 2, 128, ctx as i32 - 1, page as i32, win as i32, gp);
                assert_eq!(rc, 0, "mgda span entry ctx={ctx} win={win}: rc {rc}");
                let got = read();
                assert!(got.iter().all(|x| x.is_finite()), "mgda ctx={ctx} win={win}: non-finite output");
                match &first {
                    None => {
                        let (cos, rel) = stats(&got, &refv);
                        println!("MGDA ctx={ctx} win={win} span={span} cos={cos:.8} relmax={rel:.3e}");
                        worst = (worst.0.min(cos), worst.1.max(rel));
                        assert!(cos >= 0.9999 && rel <= 1e-3, "mgda ctx={ctx} win={win}: cos {cos} relmax {rel}");
                        first = Some(got);
                    }
                    Some(f) => assert!(f.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "mgda ctx={ctx} win={win}: run {run} not bit-identical to run 0"),
                }
            }
            // production entry: serves (bit-identical to the span entry) or declines a short span (rc 2, dst untouched)
            poison();
            let rc = call_prod(1, ctx as i32, 32, 2, 128, ctx as i32 - 1, page as i32, win as i32, gp);
            let got = read();
            match rc {
                0 => {
                    assert!(span > 1, "mgda prod ctx={ctx} win={win}: span {span} served, expected declined");
                    assert!(first.as_ref().unwrap().iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "mgda prod ctx={ctx} win={win}: not bit-identical to the span entry");
                }
                2 => {
                    assert!(span < 64, "mgda prod ctx={ctx} win={win}: span {span} declined, expected served");
                    assert!(untouched(&got), "mgda prod ctx={ctx} win={win}: rc 2 wrote dst");
                }
                _ => panic!("mgda prod ctx={ctx} win={win}: rc {rc}"),
            }
            println!("MGDA ctx={ctx} win={win}: 2 runs bit-identical, production rc={rc}");
        }
    }
    // guard cases: rc 1 from both entries, nothing written
    let guards: [(&str, i32, i32, i32, i32, i32, i32, i32, i32, bool); 11] = [
        ("n_q_heads 16", 1, 4096, 16, 2, 128, 4095, 64, 2048, true),
        ("n_kv_heads 4", 1, 4096, 32, 4, 128, 4095, 64, 2048, true),
        ("head_dim 256", 1, 4096, 32, 2, 256, 4095, 64, 2048, true),
        ("seq_q 2", 2, 4097, 32, 2, 128, 4095, 64, 2048, true),
        ("gate null", 1, 4096, 32, 2, 128, 4095, 64, 2048, false),
        ("page 32", 1, 4096, 32, 2, 128, 4095, 32, 2048, true),
        ("window 1024", 1, 4096, 32, 2, 128, 4095, 64, 1024, true),
        ("context 8193 global", 1, 8193, 32, 2, 128, 8192, 64, 0, true),
        ("context 8193 sliding", 1, 8193, 32, 2, 128, 8192, 64, 2048, true),
        ("pos_start -1", 1, 4096, 32, 2, 128, -1, 64, 0, true),
        ("seq_k < attend_len", 1, 4000, 32, 2, 128, 4095, 64, 0, true),
    ];
    for &(name, sq, sk, nq, nkv, hdim, pos, pg, win, with_gate) in &guards {
        let g = if with_gate { gp } else { std::ptr::null() };
        poison();
        let rc = call_span(sq, sk, nq, nkv, hdim, pos, pg, win, g);
        assert_eq!(rc, 1, "mgda guard {name} (span entry): rc {rc}");
        assert!(untouched(&read()), "mgda guard {name} (span entry): dst written");
        poison();
        let rc = call_prod(sq, sk, nq, nkv, hdim, pos, pg, win, g);
        assert_eq!(rc, 1, "mgda guard {name} (production entry): rc {rc}");
        assert!(untouched(&read()), "mgda guard {name} (production entry): dst written");
    }
    println!("MGDA worst cos={:.8} relmax={:.3e}; {} guard cases rc 1, dst untouched", worst.0, worst.1, guards.len());
    println!("*** PASS *** test_muse_glimmer_decode_attention_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer prefill dense IQ3_XXS GEMM (`laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in`, LGRF lib,
// sycl/esimd_muse_glimmer_prefill_iq3xxs_gemm_lgrf.cpp): out[m][n] = sum_k x[m][k] * W[n][k], fp32 in / out,
// IQ3_XXS weight read in place; served shapes (N, K) = (19968, 6656), (6656, 19968), (4096, 6656), (6656, 4096).
// ---------------------------------------------------------------------------

/// Synthetic IQ3_XXS weight [n, k / 256] blocks: random qs / aux bytes (aux top nibbles = scales 0..15), fp16 d in
/// 2^-13 .. 2^-10 (weights of rms about 0.04, outputs of order 1 to 10).
fn mgpg_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let nblk = n * k / 256;
    let mut w = vec![0u8; nblk * IQ3XXS_BB];
    for c in w.chunks_mut(8) {
        let v = next().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    for b in 0..nblk {
        let r = next();
        let e = -13 + (r % 3) as i32;
        let frac = 1.0 + ((r >> 20) & 0xFFFF) as f32 / 65536.0;
        let d = half::f16::from_f32(frac * (2f32).powi(e)).to_bits().to_le_bytes();
        w[b * IQ3XXS_BB] = d[0];
        w[b * IQ3XXS_BB + 1] = d[1];
    }
    w
}

/// Input x [m, k]: N(0, 1) x per-row scale exp(U(-0.7, 0.7)), 8 outlier channels x 8.
fn mgpg_input(m: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let mut unit = move || ((next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
    let outl: Vec<usize> = (0..8).map(|i| (i * 977 + 131) % k).collect();
    let mut x = vec![0f32; m * k];
    for r in 0..m {
        let sc = (unit() * 1.4 - 0.7).exp();
        let row = &mut x[r * k..(r + 1) * k];
        let mut j = 0;
        while j < k {
            let (a, b) = (unit(), unit());
            let rad = (-2.0 * a.ln()).sqrt();
            row[j] = (rad * (std::f64::consts::TAU * b).cos() * sc) as f32;
            if j + 1 < k { row[j + 1] = (rad * (std::f64::consts::TAU * b).sin() * sc) as f32; }
            j += 2;
        }
        for &c in &outl { row[c] *= 8.0; }
    }
    x
}

/// f64 reference for the selected output columns: ref[r * cols.len() + i] = sum_k wf[i][k] * x[r][k], with wf the
/// IQ3_XXS rows dequantised by the shared CPU oracle (`dequant_row(18)`: d * (0.5 + s) * 0.5 * grid * sign, exact
/// in f32 since d has 11 significant bits, (0.5 + s) 5 and grid 6). Rows split over threads.
fn mgpg_reference(w: &[u8], x: &[f32], rows: usize, k: usize, cols: &[usize]) -> Vec<f64> {
    let rb = k / 256 * IQ3XXS_BB;
    let mut wf = vec![0f32; cols.len() * k];
    for (i, &n) in cols.iter().enumerate() {
        iq3_xxs_dequant_row_ref(&w[n * rb..(n + 1) * rb], &mut wf[i * k..(i + 1) * k]);
    }
    let nc = cols.len();
    let mut out = vec![0f64; rows * nc];
    let nt = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(1, 64);
    let per = rows.div_ceil(nt).max(1);
    std::thread::scope(|sc| {
        for (ti, chunk) in out.chunks_mut(per * nc).enumerate() {
            let wf = &wf;
            sc.spawn(move || {
                let r0 = ti * per;
                for (lr, orow) in chunk.chunks_mut(nc).enumerate() {
                    let xr = &x[(r0 + lr) * k..(r0 + lr + 1) * k];
                    for (i, o) in orow.iter_mut().enumerate() {
                        let wr = &wf[i * k..(i + 1) * k];
                        let mut acc = 0f64;
                        for j in 0..k { acc += wr[j] as f64 * xr[j] as f64; }
                        *o = acc;
                    }
                }
            });
        }
    });
    out
}

/// Muse-Glimmer prefill IQ3_XXS GEMM vs the f64 CPU reference on 256 output columns x all rows, at the four served
/// shapes with M = 512, 361, 64, 5, 2, 8192 (plus 255, 256, 257, 513, 1024 on the 19968 x 6656 focus shape), the
/// inputs of every M being the first M rows of one 8192-row input: cos >= 0.9999, relmax <= 1e-2, default-gate
/// failures (abs 0.05 and rel 0.05 both exceeded) <= 3 pct per case; the 64 rows past M keep their sentinel (the
/// 2D store clips the tail tile). Row invariance: every M output is bitwise equal to the first M rows of the
/// M = 8192 output (and M < 512 to the first rows of the M = 512 output); one row placed at every position of
/// M = 2..8 with random neighbour rows, and at positions 0 / 31 / 32 / 255 / 256 / 511 of M = 512, 511 / 512 / 599
/// of M = 600 and 1029 of M = 1030, gives bitwise the row of the M = 8192 output. Declined arguments (dtype,
/// grain, M < 2, unserved (N, K), null or misaligned pointers) return non-zero with the output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_prefill_iq3xxs_gemm_vs_cpu_ref() {
    use laiath_kernels::dequant_iq::laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in as mg_gemm;
    let gpu = GpuDevice::init().expect("GPU init");
    const MMAX: usize = 8192;
    const GUARD_ROWS: usize = 64;
    const SENT: f32 = 7.25;
    let shapes: [(usize, usize, &[usize]); 4] = [
        (19968, 6656, &[8192, 512, 361, 64, 5, 2, 255, 256, 257, 513, 1024]),
        (6656, 19968, &[8192, 512, 361, 64, 5, 2]),
        (4096, 6656, &[8192, 512, 361, 64, 5, 2]),
        (6656, 4096, &[8192, 512, 361, 64, 5, 2]),
    ];
    let bits_eq = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let mut worst = (1.0f64, 0.0f64, 0.0f64);
    for (si, &(n, k, ms)) in shapes.iter().enumerate() {
        let w = mgpg_weights(n, k, 0x4d47_5047_0000_0001 + si as u64);
        let x = mgpg_input(MMAX, k, 0x4d47_5047_1000_0001 + si as u64);
        // 256 output columns spread over every 128-column WG tile position, the last column included
        let step = n / 256;
        let mut cols: Vec<usize> = (0..256).map(|i| i * step + (i * 53) % step).collect();
        cols[255] = n - 1;
        let refv = mgpg_reference(&w, &x, MMAX, k, &cols);
        let d_w = gpu.alloc::<u8>(w.len()).expect("alloc");
        let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
        let d_y = gpu.alloc::<f32>((MMAX + GUARD_ROWS) * n).expect("alloc");
        d_w.copy_from_host(&w).expect("h2d");
        d_x.copy_from_host(&x).expect("h2d");
        let sentinel = vec![SENT; (MMAX + GUARD_ROWS) * n];
        let mut out_full: Vec<f32> = Vec::new();
        let mut out_512: Vec<f32> = Vec::new();
        for &m in ms {
            let vis = m + GUARD_ROWS;
            d_y.copy_from_host(&sentinel[..vis * n]).expect("h2d");
            let rc = unsafe { mg_gemm(18, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), m as i32, n as i32, k as i32, 256) };
            assert_eq!(rc, 0, "mgpg {n}x{k} m={m}: rc {rc}");
            gpu.sync();
            let mut h = vec![0f32; vis * n];
            d_y.copy_to_host(&mut h).expect("d2h");
            assert!(h[m * n..].iter().all(|v| v.to_bits() == SENT.to_bits()), "mgpg {n}x{k} m={m}: wrote past row M");
            h.truncate(m * n);
            assert!(h.iter().all(|v| v.is_finite()), "mgpg {n}x{k} m={m}: non-finite output");
            let (mut gr, mut g2, mut r2, mut mx, mut rmax, mut fails) = (0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
            for r in 0..m {
                for (i, &c) in cols.iter().enumerate() {
                    let a = h[r * n + c] as f64;
                    let b = refv[r * cols.len() + i];
                    gr += a * b; g2 += a * a; r2 += b * b;
                    let e = (a - b).abs();
                    mx = mx.max(e); rmax = rmax.max(b.abs());
                    if e > 0.05 && e > 0.05 * b.abs() { fails += 1; }
                }
            }
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            let rel = mx / rmax.max(1e-30);
            let fpct = 100.0 * fails as f64 / (m * cols.len()) as f64;
            println!("MGPG {n}x{k} m={m} cos={cos:.8} relmax={rel:.3e} gate_fail={fpct:.3}% (max |ref| {rmax:.3})");
            worst = (worst.0.min(cos), worst.1.max(rel), worst.2.max(fpct));
            assert!(cos >= 0.9999 && rel <= 1e-2 && fpct <= 3.0, "mgpg {n}x{k} m={m}: cos {cos} relmax {rel} gate_fail {fpct}%");
            if m == MMAX {
                out_full = h;
            } else {
                assert!(bits_eq(&h, &out_full[..m * n]), "mgpg {n}x{k} m={m}: rows not bitwise equal to the M=8192 rows");
                if m < 512 {
                    assert!(bits_eq(&h, &out_512[..m * n]), "mgpg {n}x{k} m={m}: rows not bitwise equal to the M=512 rows");
                }
                if m == 512 { out_512 = h; }
            }
        }
        println!("MGPG {n}x{k}: every M bitwise equal to the M=8192 prefix");
        // one row (input row 0) at many positions with random neighbours: bitwise row 0 of the M=8192 output
        let row0 = &out_full[..n];
        let mut placements: Vec<(usize, usize)> = Vec::new();
        for m in 2..=8usize { for p in 0..m { placements.push((m, p)); } }
        for &p in &[0usize, 31, 32, 255, 256, 511] { placements.push((512, p)); }
        for &p in &[511usize, 512, 599] { placements.push((600, p)); }
        placements.push((1030, 1029));
        let d_xp = gpu.alloc::<f32>(1030 * k).expect("alloc");
        let d_yp = gpu.alloc::<f32>(1030 * n).expect("alloc");
        for (pi, &(m, p)) in placements.iter().enumerate() {
            let mut xp = mgpg_input(m, k, 0x4d47_5047_2000_0001 + (si * 1000 + pi) as u64);
            xp[p * k..(p + 1) * k].copy_from_slice(&x[..k]);
            d_xp.copy_from_host(&xp).expect("h2d");
            let rc = unsafe { mg_gemm(18, d_w.as_ptr(), d_xp.as_ptr(), d_yp.as_mut_ptr(), m as i32, n as i32, k as i32, 256) };
            assert_eq!(rc, 0, "mgpg {n}x{k} placement m={m} p={p}: rc {rc}");
            gpu.sync();
            let mut h = vec![0f32; m * n];
            d_yp.copy_to_host(&mut h).expect("d2h");
            assert!(bits_eq(&h[p * n..(p + 1) * n], row0), "mgpg {n}x{k}: row at position {p} of M={m} differs from row 0 of M=8192");
        }
        println!("MGPG {n}x{k}: {} placements bitwise equal", placements.len());
        // declined arguments: non-zero, output untouched (checked on the first 2 rows + guard)
        if si == 0 {
            let small = |v: &[f32]| v.iter().all(|x| x.to_bits() == SENT.to_bits());
            let wp = d_w.as_ptr();
            let xp = d_x.as_ptr();
            let yp = d_y.as_mut_ptr();
            let declines: [(&str, i32, *const u8, *const f32, *mut f32, i32, i32, i32, i32); 15] = [
                ("dtype 23", 23, wp, xp, yp, 2, 19968, 6656, 256),
                ("grain 0", 18, wp, xp, yp, 2, 19968, 6656, 0),
                ("grain 16", 18, wp, xp, yp, 2, 19968, 6656, 16),
                ("m 1", 18, wp, xp, yp, 1, 19968, 6656, 256),
                ("m 0", 18, wp, xp, yp, 0, 19968, 6656, 256),
                ("n 4096 k 4096", 18, wp, xp, yp, 2, 4096, 4096, 256),
                ("n 19968 k 4096", 18, wp, xp, yp, 2, 19968, 4096, 256),
                ("n 6656 k 6656", 18, wp, xp, yp, 2, 6656, 6656, 256),
                ("n 19840 k 6656", 18, wp, xp, yp, 2, 19840, 6656, 256),
                ("null packed", 18, std::ptr::null(), xp, yp, 2, 19968, 6656, 256),
                ("null input", 18, wp, std::ptr::null(), yp, 2, 19968, 6656, 256),
                ("null output", 18, wp, xp, std::ptr::null_mut(), 2, 19968, 6656, 256),
                ("packed + 2 B", 18, unsafe { wp.add(2) }, xp, yp, 2, 19968, 6656, 256),
                ("input + 16 B", 18, wp, unsafe { xp.add(4) }, yp, 2, 19968, 6656, 256),
                ("output + 16 B", 18, wp, xp, unsafe { yp.add(4) }, 2, 19968, 6656, 256),
            ];
            for &(name, dt, pw, px, py, m, nn, kk, g) in &declines {
                d_y.copy_from_host(&sentinel[..4 * n]).expect("h2d");
                let rc = unsafe { mg_gemm(dt, pw, px, py, m, nn, kk, g) };
                assert_ne!(rc, 0, "mgpg decline {name}: rc 0");
                gpu.sync();
                let mut h = vec![0f32; 4 * n];
                d_y.copy_to_host(&mut h).expect("d2h");
                assert!(small(&h), "mgpg decline {name}: rc {rc} but the output was written");
                println!("MGPG decline {name}: rc {rc}, output untouched");
            }
        }
    }
    println!("MGPG worst cos={:.8} relmax={:.3e} gate_fail={:.3}%", worst.0, worst.1, worst.2);
    println!("*** PASS *** test_muse_glimmer_prefill_iq3xxs_gemm_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer decode K/V Q8_0 matvec (`laiath_muse_glimmer_q8_0_kv_decode_m1_soa`,
// esimd_q8_0_matvec_decode_m1_soa.cpp): m = 1, ncols 6656, K split 8, one row per work-group.
// ---------------------------------------------------------------------------

/// Contract: every served nrows (1, 2, 7, 128, 255, 256, 257, 4096; one row per work-group, so every nrows >= 1 is
/// served and no row is clamped) gives each row within |y - exact| / sum|t| <= 1e-4 of a host f64 dot over the full K
/// and cosine >= 0.9999 over the rows; the 256-row production shape runs four seeds. Scales are real-like (about
/// 8e-4, the blk.20 attn_k / attn_v range), inputs are rms-normed-like. The 64 output words past nrows keep their
/// sentinel. Declined arguments (ncols 6400 / 6688, nrows 0 / -1, null pointers, values / input not 16-byte or
/// scales / output not 4-byte aligned) return non-zero with the output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_q8_0_kv_decode_m1_soa_vs_cpu_ref() {
    use laiath_kernels::dequant::laiath_muse_glimmer_q8_0_kv_decode_m1_soa as mg_kv;
    let gpu = GpuDevice::init().expect("GPU init");
    const NCOLS: usize = 6656;
    const NB: usize = NCOLS / 32;
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_beef;
    let cases: &[(usize, u64)] = &[
        (256, 1), (256, 2), (256, 3), (256, 4),
        (1, 5), (2, 6), (7, 7), (128, 8), (255, 9), (257, 10), (4096, 11),
    ];
    let mut worst = (1.0f64, 0.0f64, 0.0f64); // (cos, rel, max_abs)
    for &(nrows, sd) in cases {
        let mut seed = 0x4d47_4b56_5138_0000u64 ^ sd.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut unit = move || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let d: Vec<u16> = (0..nrows * NB).map(|_| half::f16::from_f32(8e-4 * (0.5 + unit())).to_bits()).collect();
        let q: Vec<i8> = (0..nrows * NCOLS).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
        let x: Vec<f32> = (0..NCOLS).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
        let dd = gpu.alloc::<u16>(d.len()).expect("alloc scales");
        dd.copy_from_host(&d).expect("h2d scales");
        let dq = gpu.alloc::<i8>(q.len()).expect("alloc values");
        dq.copy_from_host(&q).expect("h2d values");
        let dx = gpu.alloc::<f32>(NCOLS + 16).expect("alloc x");
        dx.copy_from_host(&x).expect("h2d x");
        let dy = gpu.alloc::<f32>(nrows + PAD).expect("alloc y");
        let sentinel = vec![f32::from_bits(SENT); nrows + PAD];
        dy.copy_from_host(&sentinel).expect("h2d sentinel");
        let (sp, vp) = (dd.as_ptr() as *const u8, dq.as_ptr() as *const u8);
        let rc = unsafe { mg_kv(sp, vp, dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, NCOLS as i32) };
        assert_eq!(rc, 0, "mgkv nrows={nrows} seed={sd}: rc {rc}");
        gpu.sync();
        let mut got = vec![0f32; nrows + PAD];
        dy.copy_to_host(&mut got).expect("d2h y");
        let bad_sent = got[nrows..].iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(bad_sent, 0, "mgkv nrows={nrows}: {bad_sent} words past nrows written");
        let (mut dot, mut ng, mut nw, mut rel, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for row in 0..nrows {
            let (mut exact, mut mag) = (0f64, 0f64);
            for k in 0..NCOLS {
                let s = half::f16::from_bits(d[row * NB + k / 32]).to_f32() as f64;
                let t = s * q[row * NCOLS + k] as f64 * x[k] as f64;
                exact += t;
                mag += t.abs();
            }
            let y = got[row] as f64;
            assert!(y.is_finite(), "mgkv nrows={nrows} row {row} not finite");
            let e = (y - exact).abs() / mag;
            assert!(e <= 1e-4, "mgkv nrows={nrows} seed={sd} row {row}: |y-exact|/sum|t| {e:e}");
            rel = rel.max(e);
            max_abs = max_abs.max((y - exact).abs());
            dot += y * exact;
            ng += y * y;
            nw += exact * exact;
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        assert!(cos >= 0.9999, "mgkv nrows={nrows} seed={sd}: cosine {cos}");
        println!("MGKV nrows={nrows} seed={sd} cos={cos:.9} rel={rel:.3e} max_abs={max_abs:.3e}");
        worst = (worst.0.min(cos), worst.1.max(rel), worst.2.max(max_abs));

        if nrows == 256 && sd == 1 {
            // Declined arguments: non-zero return, output untouched.
            let y = dy.as_mut_ptr();
            let declines: [(&str, *const u8, *const u8, *const f32, *mut f32, i32, i32); 10] = [
                ("ncols_6400", sp, vp, dx.as_ptr(), y, 256, 6400),
                ("ncols_6688", sp, vp, dx.as_ptr(), y, 256, 6688),
                ("nrows_0", sp, vp, dx.as_ptr(), y, 0, NCOLS as i32),
                ("nrows_neg", sp, vp, dx.as_ptr(), y, -1, NCOLS as i32),
                ("null_scales", std::ptr::null(), vp, dx.as_ptr(), y, 256, NCOLS as i32),
                ("null_output", sp, vp, dx.as_ptr(), std::ptr::null_mut(), 256, NCOLS as i32),
                ("values_plus1", sp, unsafe { vp.add(1) }, dx.as_ptr(), y, 255, NCOLS as i32),
                ("input_plus4b", sp, vp, unsafe { dx.as_ptr().add(1) }, y, 256, NCOLS as i32),
                ("scales_plus2b", unsafe { sp.add(2) }, vp, dx.as_ptr(), y, 255, NCOLS as i32),
                ("output_plus2b", sp, vp, dx.as_ptr(), unsafe { (y as *mut u8).add(2) as *mut f32 }, 255, NCOLS as i32),
            ];
            for &(name, ps, pv, px, py, n, k) in &declines {
                dy.copy_from_host(&sentinel).expect("h2d sentinel");
                let rc = unsafe { mg_kv(ps, pv, px, py, n, k) };
                assert_ne!(rc, 0, "mgkv decline {name}: rc 0");
                gpu.sync();
                let mut h = vec![0f32; nrows + PAD];
                dy.copy_to_host(&mut h).expect("d2h");
                let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
                assert_eq!(touched, 0, "mgkv decline {name}: rc {rc} but {touched} output words written");
                println!("MGKV decline {name}: rc {rc}, output untouched");
            }
        }
    }
    println!("MGKV worst cos={:.9} rel={:.3e} max_abs={:.3e}", worst.0, worst.1, worst.2);
    println!("*** PASS *** test_muse_glimmer_q8_0_kv_decode_m1_soa_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer Q4_K lm_head (`laiath_muse_glimmer_q4k_lm_head_m1_soa`, esimd_dequant_matvec.cpp): m = 1 Q4_K SoA
// matvec, 202048 x 6656 only, q4kk K split 2 (4-thread work-group = 4 rows), fixed reduction order.
// ---------------------------------------------------------------------------

/// Contract: on seeded random SoA planes at the served shape (d about 5e-4..2.5e-3, dmin about 2.5e-4..1.25e-3, random
/// scale bytes and nibbles, input in [-2, 2)), every row is within |y - exact| / sum|t| <= 1e-5 of a host f64 dot of the
/// f32-dequantized row over the full K, and cosine >= 0.9999 over the rows; the 16 output words past nrows keep their
/// sentinel. Declined arguments (nrows 202047, ncols 6400, qs not 16-byte aligned) return -1 with the output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_q4k_lm_head_m1_soa_vs_cpu_ref() {
    use laiath_kernels::dequant::laiath_muse_glimmer_q4k_lm_head_m1_soa as mg_lm;
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 202048;
    const NC: usize = 6656;
    const BPR: usize = NC / 256;
    const NBLK: usize = NR * BPR;
    const PAD: usize = 16;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = 0x4d47_4c4d_5052_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let d: Vec<u16> = (0..NBLK).map(|_| half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let dm: Vec<u16> = (0..NBLK).map(|_| half::f16::from_f32(1e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let mut sc = vec![0u8; NBLK * 12];
    let mut qs = vec![0u8; NBLK * 128];
    for c in sc.chunks_exact_mut(8).chain(qs.chunks_exact_mut(8)) { c.copy_from_slice(&next().to_le_bytes()); }
    let x: Vec<f32> = (0..NC).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    let dd = gpu.alloc::<u16>(NBLK).expect("alloc d");
    dd.copy_from_host(&d).expect("h2d d");
    let dmn = gpu.alloc::<u16>(NBLK).expect("alloc dmin");
    dmn.copy_from_host(&dm).expect("h2d dmin");
    let dsc = gpu.alloc::<u8>(sc.len()).expect("alloc sc");
    dsc.copy_from_host(&sc).expect("h2d sc");
    let dqs = gpu.alloc::<u8>(qs.len() + 64).expect("alloc qs");
    dqs.copy_from_host(&qs).expect("h2d qs");
    let dx = gpu.alloc::<f32>(NC).expect("alloc x");
    dx.copy_from_host(&x).expect("h2d x");
    let dy = gpu.alloc::<f32>(NR + PAD).expect("alloc y");
    let sentinel = vec![f32::from_bits(SENT); NR + PAD];
    dy.copy_from_host(&sentinel).expect("h2d sentinel");
    let (pd, pm, ps, pq) = (dd.as_ptr() as *const u8, dmn.as_ptr() as *const u8, dsc.as_ptr(), dqs.as_ptr());
    let rc = unsafe { mg_lm(pd, pm, ps, pq, dx.as_ptr(), dy.as_mut_ptr(), NR as i32, NC as i32) };
    assert_eq!(rc, 0, "mglm rc {rc}");
    gpu.sync();
    let mut got = vec![0f32; NR + PAD];
    dy.copy_to_host(&mut got).expect("d2h y");
    let bad_sent = got[NR..].iter().filter(|v| v.to_bits() != SENT).count();
    assert_eq!(bad_sent, 0, "mglm: {bad_sent} words past nrows written");
    // Host reference, row-parallel: (exact, sum|t|) per row.
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk = NR.div_ceil(nt);
    let mut refs = vec![(0f64, 0f64); NR];
    std::thread::scope(|s| {
        for (ci, o) in refs.chunks_mut(chunk).enumerate() {
            let (d, dm, sc, qs, x) = (&d, &dm, &sc, &qs, &x);
            s.spawn(move || {
                for (ri, slot) in o.iter_mut().enumerate() {
                    let row = ci * chunk + ri;
                    let (mut exact, mut mag) = (0f64, 0f64);
                    for b in 0..BPR {
                        let bi = row * BPR + b;
                        let (dv, mv) = (half::f16::from_bits(d[bi]).to_f32(), half::f16::from_bits(dm[bi]).to_f32());
                        let q = &sc[bi * 12..bi * 12 + 12];
                        for j in 0..8usize {
                            let (s6, m6) = if j < 4 {
                                (q[j] & 63, q[j + 4] & 63)
                            } else {
                                ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
                            };
                            for l in 0..32usize {
                                let by = qs[bi * 128 + (j / 2) * 32 + l];
                                let nib = if j % 2 == 0 { by & 0xF } else { by >> 4 };
                                let w = dv * s6 as f32 * nib as f32 - mv * m6 as f32;
                                let t = w as f64 * x[b * 256 + j * 32 + l] as f64;
                                exact += t;
                                mag += t.abs();
                            }
                        }
                    }
                    *slot = (exact, mag);
                }
            });
        }
    });
    let (mut dot, mut ng, mut nw, mut rel, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for row in 0..NR {
        let (exact, mag) = refs[row];
        let y = got[row] as f64;
        assert!(y.is_finite(), "mglm row {row} not finite");
        let e = (y - exact).abs() / mag.max(1e-30);
        assert!(e <= 1e-5, "mglm row {row}: |y-exact|/sum|t| {e:e} (y {y}, exact {exact})");
        rel = rel.max(e);
        max_abs = max_abs.max((y - exact).abs());
        dot += y * exact;
        ng += y * y;
        nw += exact * exact;
    }
    let cos = dot / (ng.sqrt() * nw.sqrt());
    assert!(cos >= 0.9999, "mglm cosine {cos}");
    println!("MGLM {NR}x{NC} cos={cos:.9} rel={rel:.3e} max_abs={max_abs:.3e}");
    let y = dy.as_mut_ptr();
    let declines: [(&str, *const u8, i32, i32); 3] = [
        ("nrows_202047", pq, NR as i32 - 1, NC as i32),
        ("ncols_6400", pq, NR as i32, 6400),
        ("qs_plus8", unsafe { pq.add(8) }, NR as i32, NC as i32),
    ];
    for &(name, q, n, k) in &declines {
        dy.copy_from_host(&sentinel).expect("h2d sentinel");
        let rc = unsafe { mg_lm(pd, pm, ps, q, dx.as_ptr(), y, n, k) };
        assert_eq!(rc, -1, "mglm decline {name}: rc {rc}");
        gpu.sync();
        let mut h = vec![0f32; NR + PAD];
        dy.copy_to_host(&mut h).expect("d2h");
        let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mglm decline {name}: {touched} output words written");
        println!("MGLM decline {name}: rc {rc}, output untouched");
    }
    println!("*** PASS *** test_muse_glimmer_q4k_lm_head_m1_soa_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer DFlash2 drafter Q4_K m-row GEMV (`laiath_muse_glimmer_draft_q4k_m16_lgrf` + its input pack
// `laiath_muse_glimmer_draft_q4k_m16_pack_lgrf`, esimd_muse_glimmer_draft_q4k_m16_lgrf.cpp, LGRF lib): the five drafter
// shapes at m = 16, K split over S threads per 8-row tile with a fixed-order SLM add. Fuller checks (shared entry,
// rotation, m, R2R, unaligned output) live in tests/gpu_muse_glimmer_draft_q4k_test.rs.
// ---------------------------------------------------------------------------

/// Contract: on seeded random SOA planes (d 5e-4..2.5e-3, dmin 2.5e-4..1.25e-3, random scale bytes and nibbles) and
/// 16 bf16 input rows in [-2, 2), for each shape (19968 x 6656, 6656 x 19968, 1024 x 6656, 4096 x 6656, 6656 x 4096)
/// the packed launch (pack, then the entry) and the gather launch (packed null) are bit-equal, and every element is
/// within |y - exact| / sum|t| <= 2e-3 of an f64 dot of the exact dequantized row and the exact bf16 input (two fp16
/// roundings per term), cosine >= 0.9999 per input row; the output words past 16 * nrows keep their sentinel.
/// Declined arguments (nrows 2048, m 0 / 17, null input, input 2 bytes off, packed 8 bytes off; pack: ncols 5120,
/// m 17, packed 8 bytes off) return -1 with the output / packed buffer untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_draft_q4k_m16_vs_cpu_ref() {
    use laiath_kernels::dequant::{
        laiath_muse_glimmer_draft_q4k_m16_lgrf as mg_q4, laiath_muse_glimmer_draft_q4k_m16_pack_lgrf as mg_pack,
    };
    const M: usize = 16;
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_beef;
    let gpu = GpuDevice::init().expect("GPU init");
    for (si, &(nr, nc)) in [(19968usize, 6656usize), (6656, 19968), (1024, 6656), (4096, 6656), (6656, 4096)].iter().enumerate() {
        let bpr = nc / 256;
        let nblk = nr * bpr;
        let mut st = 0x4d47_4451_5246_0001u64 + si as u64;
        let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
        let d: Vec<u16> = (0..nblk).map(|_| half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
        let dm: Vec<u16> = (0..nblk).map(|_| half::f16::from_f32(1e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
        let mut sc = vec![0u8; nblk * 12];
        let mut qs = vec![0u8; nblk * 128];
        for c in sc.chunks_exact_mut(4).chain(qs.chunks_exact_mut(4)) { c.copy_from_slice(&(next() as u32).to_le_bytes()); }
        let x: Vec<u16> = (0..M * nc)
            .map(|_| half::bf16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).to_bits())
            .collect();
        let dd = gpu.alloc::<u16>(nblk).expect("alloc d"); dd.copy_from_host(&d).expect("h2d d");
        let ddm = gpu.alloc::<u16>(nblk).expect("alloc dmin"); ddm.copy_from_host(&dm).expect("h2d dmin");
        let dsc = gpu.alloc::<u8>(sc.len()).expect("alloc sc"); dsc.copy_from_host(&sc).expect("h2d sc");
        let dqs = gpu.alloc::<u8>(qs.len()).expect("alloc qs"); dqs.copy_from_host(&qs).expect("h2d qs");
        let dx = gpu.alloc::<u16>(x.len() + 8).expect("alloc x"); dx.copy_from_host(&x).expect("h2d x");
        let dpk = gpu.alloc::<u16>(M * nc + 8).expect("alloc packed");
        let dy = gpu.alloc::<f32>(M * nr + PAD).expect("alloc y");
        let (pd, pm, ps, pq) = (dd.as_ptr() as *const u8, ddm.as_ptr() as *const u8, dsc.as_ptr(), dqs.as_ptr());
        let sentinel = vec![f32::from_bits(SENT); M * nr + PAD];
        let launch = |packed: bool| -> Vec<f32> {
            dy.copy_from_host(&sentinel).expect("h2d sentinel");
            let pk = if packed {
                let rc = unsafe { mg_pack(dx.as_ptr(), dpk.as_mut_ptr(), nc as i32, M as i32) };
                assert_eq!(rc, 0, "mgdq4 {nr}x{nc} pack rc {rc}");
                dpk.as_ptr()
            } else {
                std::ptr::null()
            };
            let rc = unsafe { mg_q4(pd, pm, ps, pq, dx.as_ptr(), pk, dy.as_mut_ptr(), nr as i32, nc as i32, M as i32) };
            assert_eq!(rc, 0, "mgdq4 {nr}x{nc} packed={packed} rc {rc}");
            gpu.sync();
            let mut h = vec![0f32; M * nr + PAD];
            dy.copy_to_host(&mut h).expect("d2h y");
            let bad = h[M * nr..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(bad, 0, "mgdq4 {nr}x{nc}: {bad} words past 16 * nrows written");
            h.truncate(M * nr);
            h
        };
        let got = launch(true);
        let gat = launch(false);
        let nd = got.iter().zip(&gat).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(nd, 0, "mgdq4 {nr}x{nc}: packed and gather launches differ in {nd} words");
        // Host reference, row-parallel: (exact, sum|t|) per (output row n, input row r).
        let xf: Vec<f64> = x.iter().map(|b| half::bf16::from_bits(*b).to_f32() as f64).collect();
        let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let chunk = nr.div_ceil(nt);
        let mut refs = vec![[(0f64, 0f64); M]; nr];
        std::thread::scope(|s| {
            for (ci, o) in refs.chunks_mut(chunk).enumerate() {
                let (d, dm, sc, qs, xf) = (&d, &dm, &sc, &qs, &xf);
                s.spawn(move || {
                    let mut w = vec![0f64; nc];
                    for (ri, slot) in o.iter_mut().enumerate() {
                        let row = ci * chunk + ri;
                        for b in 0..bpr {
                            let bi = row * bpr + b;
                            let (dv, mv) = (half::f16::from_bits(d[bi]).to_f32() as f64, half::f16::from_bits(dm[bi]).to_f32() as f64);
                            let q = &sc[bi * 12..bi * 12 + 12];
                            for j in 0..8usize {
                                let (s6, m6) = if j < 4 {
                                    (q[j] & 63, q[j + 4] & 63)
                                } else {
                                    ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
                                };
                                for l in 0..32usize {
                                    let by = qs[bi * 128 + (j / 2) * 32 + l];
                                    let nib = if j % 2 == 0 { by & 0xF } else { by >> 4 };
                                    w[b * 256 + j * 32 + l] = dv * s6 as f64 * nib as f64 - mv * m6 as f64;
                                }
                            }
                        }
                        for (r, e) in slot.iter_mut().enumerate() {
                            let (mut exact, mut mag) = (0f64, 0f64);
                            for k in 0..nc { let t = w[k] * xf[r * nc + k]; exact += t; mag += t.abs(); }
                            *e = (exact, mag);
                        }
                    }
                });
            }
        });
        let (mut emax, mut cmin) = (0f64, 1f64);
        for r in 0..M {
            let (mut dot, mut ny, mut ne) = (0f64, 0f64, 0f64);
            for n in 0..nr {
                let (exact, mag) = refs[n][r];
                let y = got[r * nr + n] as f64;
                assert!(y.is_finite(), "mgdq4 {nr}x{nc} row {r} col {n} not finite");
                let e = (y - exact).abs() / mag.max(1e-30);
                assert!(e <= 2e-3, "mgdq4 {nr}x{nc} row {r} col {n}: |y-exact|/sum|t| {e:e} (y {y}, exact {exact})");
                emax = emax.max(e);
                dot += y * exact; ny += y * y; ne += exact * exact;
            }
            let cos = dot / (ny.sqrt() * ne.sqrt()).max(1e-300);
            assert!(cos >= 0.9999, "mgdq4 {nr}x{nc} row {r}: cosine {cos}");
            cmin = cmin.min(cos);
        }
        println!("MGDQ4 {nr}x{nc} m=16: packed == gather, max |y-exact|/sum|t| {emax:.3e}, min cos {cmin:.9}");
        if si == 0 {
            let x2 = unsafe { (dx.as_ptr() as *const u8).add(2) as *const u16 };
            let pk8 = unsafe { (dpk.as_ptr() as *const u8).add(8) as *const u16 };
            let declines: [(&str, i32, i32, *const u16, *const u16); 5] = [
                ("nrows_2048", 2048, 0, dx.as_ptr(), std::ptr::null()),
                ("m_0", nr as i32, -16, dx.as_ptr(), std::ptr::null()),
                ("m_17", nr as i32, 1, dx.as_ptr(), std::ptr::null()),
                ("null_input", nr as i32, 0, std::ptr::null(), std::ptr::null()),
                ("input_plus2b", nr as i32, 0, x2, std::ptr::null()),
            ];
            let mut cases: Vec<(&str, i32, i32, *const u16, *const u16)> = declines.to_vec();
            cases.push(("packed_plus8b", nr as i32, 0, dx.as_ptr(), pk8));
            for &(name, n, dm_, px, ppk) in &cases {
                dy.copy_from_host(&sentinel).expect("h2d sentinel");
                let rc = unsafe { mg_q4(pd, pm, ps, pq, px, ppk, dy.as_mut_ptr(), n, nc as i32, M as i32 + dm_) };
                assert_eq!(rc, -1, "mgdq4 decline {name}: rc {rc}");
                gpu.sync();
                let mut h = vec![0f32; M * nr + PAD];
                dy.copy_to_host(&mut h).expect("d2h");
                let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
                assert_eq!(touched, 0, "mgdq4 decline {name}: {touched} output words written");
                println!("MGDQ4 decline {name}: rc -1, output untouched");
            }
            let pk_sent = vec![0xbeefu16; M * nc + 8];
            for &(name, k, m, ppk) in &[
                ("pack_ncols_5120", 5120i32, M as i32, dpk.as_mut_ptr()),
                ("pack_m_17", nc as i32, 17, dpk.as_mut_ptr()),
                ("pack_plus8b", nc as i32, M as i32, unsafe { (dpk.as_mut_ptr() as *mut u8).add(8) as *mut u16 }),
            ] {
                dpk.copy_from_host(&pk_sent).expect("h2d packed sentinel");
                let rc = unsafe { mg_pack(dx.as_ptr(), ppk, k, m) };
                assert_eq!(rc, -1, "mgdq4 decline {name}: rc {rc}");
                gpu.sync();
                let mut h = vec![0u16; M * nc + 8];
                dpk.copy_to_host(&mut h).expect("d2h packed");
                let touched = h.iter().filter(|v| **v != 0xbeef).count();
                assert_eq!(touched, 0, "mgdq4 decline {name}: {touched} packed words written");
                println!("MGDQ4 decline {name}: rc -1, packed untouched");
            }
        }
    }
    println!("*** PASS *** test_muse_glimmer_draft_q4k_m16_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer decode RMSNorm (`laiath_muse_glimmer_rms_norm_f32_6656`, esimd_elementwise.cpp): one row of width 6656,
// one 16-thread work-group, x read once, fixed reduction order (differs from laiath_esimd_rms_norm_mt).
// ---------------------------------------------------------------------------

/// Contract: for seeded inputs (uniform x in [-3, 3), and the same with 13 outliers of magnitude 300) and weights in
/// [0.5, 1.5), at eps 1e-5 and 1e-8, every element is within |y - ref| <= 1e-6 * |ref| of a host f64 RMSNorm
/// (x * 1/sqrt(mean(x^2) + eps) * w), cosine >= 0.9999, the 16 words past the row keep their sentinel, and the in-place
/// call (dst == x) gives the same bits as the out-of-place one. The max relative difference to laiath_esimd_rms_norm_mt
/// is printed (a reorder, not bit-equal). Declined arguments (nrows 2, ncols 6400, x, weight or dst off 16-byte
/// alignment) return -1 with the output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_rms_norm_f32_6656_vs_cpu_ref() {
    use laiath_kernels::elementwise_q4_0::{laiath_esimd_rms_norm_mt as rms_mt, laiath_muse_glimmer_rms_norm_f32_6656 as mg_rn};
    let gpu = GpuDevice::init().expect("GPU init");
    const NC: usize = 6656;
    const PAD: usize = 16;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = 0x4d47_524e_5245_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut unif = move |lo: f32, hi: f32| lo + (hi - lo) * ((next() >> 40) as f32 / (1u64 << 24) as f32);
    let x_plain: Vec<f32> = (0..NC).map(|_| unif(-3.0, 3.0)).collect();
    let mut x_out = x_plain.clone();
    for k in 0..13 { x_out[k * 509 + 7] = if k % 2 == 0 { 300.0 } else { -300.0 }; }
    let w: Vec<f32> = (0..NC).map(|_| unif(0.5, 1.5)).collect();
    let dx = gpu.alloc::<f32>(NC + PAD).expect("alloc x");
    let dw = gpu.alloc::<f32>(NC + PAD).expect("alloc w");
    let dy = gpu.alloc::<f32>(NC + PAD).expect("alloc y");
    let dz = gpu.alloc::<f32>(NC + PAD).expect("alloc z");
    dw.copy_from_host(&w).expect("h2d w");
    let sentinel = vec![f32::from_bits(SENT); NC + PAD];
    for (xname, x) in [("plain", &x_plain), ("outliers", &x_out)] {
        for eps in [1e-5f32, 1e-8f32] {
            let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
            let r = 1.0 / (ss / NC as f64 + eps as f64).sqrt();
            let refv: Vec<f64> = (0..NC).map(|i| x[i] as f64 * r * w[i] as f64).collect();
            dx.copy_from_host(x).expect("h2d x");
            dy.copy_from_host(&sentinel).expect("h2d sentinel");
            let rc = unsafe { mg_rn(dx.as_ptr(), dw.as_ptr(), dy.as_mut_ptr(), 1, NC as i32, eps) };
            assert_eq!(rc, 0, "mgrn {xname} eps {eps}: rc {rc}");
            let rc = unsafe { rms_mt(dx.as_ptr(), dw.as_ptr(), dz.as_mut_ptr(), 1, NC as i32, eps) };
            assert_eq!(rc, 0, "rms_mt rc {rc}");
            gpu.sync();
            let mut got = vec![0f32; NC + PAD];
            dy.copy_to_host(&mut got).expect("d2h y");
            let mut mt = vec![0f32; NC + PAD];
            dz.copy_to_host(&mut mt).expect("d2h z");
            let bad_sent = got[NC..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(bad_sent, 0, "mgrn {xname}: {bad_sent} words past the row written");
            let (mut rel, mut rel_mt, mut dot, mut ng, mut nr) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for i in 0..NC {
                let y = got[i] as f64;
                assert!(y.is_finite(), "mgrn {xname} [{i}] not finite");
                let e = (y - refv[i]).abs();
                assert!(e <= 1e-6 * refv[i].abs(), "mgrn {xname} eps {eps} [{i}]: y {y} ref {} err {e:e}", refv[i]);
                rel = rel.max(e / refv[i].abs().max(1e-30));
                rel_mt = rel_mt.max((y - mt[i] as f64).abs() / (mt[i] as f64).abs().max(1e-30));
                dot += y * refv[i];
                ng += y * y;
                nr += refv[i] * refv[i];
            }
            let cos = dot / (ng.sqrt() * nr.sqrt());
            assert!(cos >= 0.9999, "mgrn {xname} cosine {cos}");
            // In place: dst == x gives the same bits.
            let rc = unsafe { mg_rn(dx.as_ptr(), dw.as_ptr(), dx.as_mut_ptr(), 1, NC as i32, eps) };
            assert_eq!(rc, 0, "mgrn in-place rc {rc}");
            gpu.sync();
            let mut inpl = vec![0f32; NC + PAD];
            dx.copy_to_host(&mut inpl).expect("d2h x");
            let diff = (0..NC).filter(|&i| inpl[i].to_bits() != got[i].to_bits()).count();
            assert_eq!(diff, 0, "mgrn {xname}: in-place differs in {diff} words");
            println!("MGRN {xname} eps={eps:e} max_rel_vs_f64={rel:.3e} cos={cos:.9} max_rel_vs_rms_norm_mt={rel_mt:.3e} in_place_bit_equal");
        }
    }
    let (px, pw, py) = (dx.as_ptr(), dw.as_ptr(), dy.as_mut_ptr());
    let declines: [(&str, *const f32, *const f32, *mut f32, i32, i32); 5] = [
        ("nrows_2", px, pw, py, 2, NC as i32),
        ("ncols_6400", px, pw, py, 1, 6400),
        ("x_plus1", unsafe { px.add(1) }, pw, py, 1, NC as i32),
        ("w_plus1", px, unsafe { pw.add(1) }, py, 1, NC as i32),
        ("dst_plus1", px, pw, unsafe { py.add(1) }, 1, NC as i32),
    ];
    for &(name, x, wp, y, n, k) in &declines {
        dy.copy_from_host(&sentinel).expect("h2d sentinel");
        let rc = unsafe { mg_rn(x, wp, y, n, k, 1e-5) };
        assert_eq!(rc, -1, "mgrn decline {name}: rc {rc}");
        gpu.sync();
        let mut h = vec![0f32; NC + PAD];
        dy.copy_to_host(&mut h).expect("d2h");
        let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mgrn decline {name}: {touched} output words written");
        println!("MGRN decline {name}: rc {rc}, output untouched");
    }
    println!("*** PASS *** test_muse_glimmer_rms_norm_f32_6656_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer verify RMSNorm (`laiath_muse_glimmer_verify_rms_norm_f32_6656`, esimd_elementwise.cpp): m rows of width
// 6656, one 16-thread work-group per row running the one-row decode norm's arithmetic.
// ---------------------------------------------------------------------------

/// Contract: for m in {1, 2, 3, 5, 16}, seeded inputs (uniform x in [-3, 3), every third row with 13 outliers of
/// magnitude 300) and weights in [0.5, 1.5), at eps 1e-5 and 1e-8, every element is within |y - ref| <= 1e-6 * |ref| of
/// a host f64 RMSNorm per row, cosine >= 0.9999, the 16 words past m * 6656 keep their sentinel, and each row is
/// bit-equal to `laiath_muse_glimmer_rms_norm_f32_6656` on that row alone. Declined arguments (nrows 0 / -1, ncols
/// 6400, null pointers, x, weight or dst off 16-byte alignment) return -1 with the output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_rms_norm_f32_6656_vs_cpu_ref() {
    use laiath_kernels::elementwise_q4_0::{
        laiath_muse_glimmer_rms_norm_f32_6656 as mg_rn, laiath_muse_glimmer_verify_rms_norm_f32_6656 as mg_vrn,
    };
    let gpu = GpuDevice::init().expect("GPU init");
    const NC: usize = 6656;
    const MMAX: usize = 16;
    const PAD: usize = 16;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = 0x4d47_5652_4e52_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut unif = move |lo: f32, hi: f32| lo + (hi - lo) * ((next() >> 40) as f32 / (1u64 << 24) as f32);
    let mut x: Vec<f32> = (0..MMAX * NC).map(|_| unif(-3.0, 3.0)).collect();
    for r in (0..MMAX).step_by(3) {
        for k in 0..13 { x[r * NC + k * 509 + 7 + r] = if k % 2 == 0 { 300.0 } else { -300.0 }; }
    }
    let w: Vec<f32> = (0..NC).map(|_| unif(0.5, 1.5)).collect();
    let dx = gpu.alloc::<f32>(MMAX * NC + PAD).expect("alloc x");
    let dw = gpu.alloc::<f32>(NC + PAD).expect("alloc w");
    let dy = gpu.alloc::<f32>(MMAX * NC + PAD).expect("alloc y");
    let da = gpu.alloc::<f32>(NC + PAD).expect("alloc a");
    dx.copy_from_host(&x).expect("h2d x");
    dw.copy_from_host(&w).expect("h2d w");
    let sentinel = vec![f32::from_bits(SENT); MMAX * NC + PAD];
    for eps in [1e-5f32, 1e-8f32] {
        // AR one-row entry per row, for the bit comparison.
        let mut ar = vec![0f32; MMAX * NC];
        for r in 0..MMAX {
            let rc = unsafe { mg_rn(dx.as_ptr().add(r * NC), dw.as_ptr(), da.as_mut_ptr(), 1, NC as i32, eps) };
            assert_eq!(rc, 0, "mgvrn AR row {r}: rc {rc}");
            gpu.sync();
            da.copy_to_host(&mut ar[r * NC..(r + 1) * NC]).expect("d2h a");
        }
        for m in [1usize, 2, 3, 5, 16] {
            dy.copy_from_host(&sentinel).expect("h2d sentinel");
            let rc = unsafe { mg_vrn(dx.as_ptr(), dw.as_ptr(), dy.as_mut_ptr(), m as i32, NC as i32, eps) };
            assert_eq!(rc, 0, "mgvrn m={m} eps {eps}: rc {rc}");
            gpu.sync();
            let mut got = vec![0f32; MMAX * NC + PAD];
            dy.copy_to_host(&mut got).expect("d2h y");
            let bad_sent = got[m * NC..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(bad_sent, 0, "mgvrn m={m}: {bad_sent} words past m * 6656 written");
            let (mut rel, mut dot, mut ng, mut nr, mut ndiff) = (0f64, 0f64, 0f64, 0f64, 0usize);
            for r in 0..m {
                let xr = &x[r * NC..(r + 1) * NC];
                let ss: f64 = xr.iter().map(|&v| v as f64 * v as f64).sum();
                let rinv = 1.0 / (ss / NC as f64 + eps as f64).sqrt();
                for i in 0..NC {
                    let refv = xr[i] as f64 * rinv * w[i] as f64;
                    let y = got[r * NC + i] as f64;
                    assert!(y.is_finite(), "mgvrn m={m} row {r} [{i}] not finite");
                    let e = (y - refv).abs();
                    assert!(e <= 1e-6 * refv.abs(), "mgvrn m={m} eps {eps} row {r} [{i}]: y {y} ref {refv} err {e:e}");
                    rel = rel.max(e / refv.abs().max(1e-30));
                    dot += y * refv;
                    ng += y * y;
                    nr += refv * refv;
                    if got[r * NC + i].to_bits() != ar[r * NC + i].to_bits() { ndiff += 1; }
                }
            }
            let cos = dot / (ng.sqrt() * nr.sqrt());
            assert!(cos >= 0.9999, "mgvrn m={m} cosine {cos}");
            assert_eq!(ndiff, 0, "mgvrn m={m} eps {eps}: {ndiff} words differ from the one-row decode entry");
            println!("MGVRN m={m} eps={eps:e} max_rel_vs_f64={rel:.3e} cos={cos:.9} bit_equal_to_one_row_entry");
        }
    }
    let (px, pw, py) = (dx.as_ptr(), dw.as_ptr(), dy.as_mut_ptr());
    let declines: [(&str, *const f32, *const f32, *mut f32, i32, i32); 9] = [
        ("nrows_0", px, pw, py, 0, NC as i32),
        ("nrows_neg", px, pw, py, -1, NC as i32),
        ("ncols_6400", px, pw, py, 3, 6400),
        ("null_x", std::ptr::null(), pw, py, 3, NC as i32),
        ("null_weight", px, std::ptr::null(), py, 3, NC as i32),
        ("null_dst", px, pw, std::ptr::null_mut(), 3, NC as i32),
        ("x_plus1", unsafe { px.add(1) }, pw, py, 3, NC as i32),
        ("w_plus1", px, unsafe { pw.add(1) }, py, 3, NC as i32),
        ("dst_plus1", px, pw, unsafe { py.add(1) }, 3, NC as i32),
    ];
    for &(name, xp, wp, yp, n, k) in &declines {
        dy.copy_from_host(&sentinel).expect("h2d sentinel");
        let rc = unsafe { mg_vrn(xp, wp, yp, n, k, 1e-5) };
        assert_eq!(rc, -1, "mgvrn decline {name}: rc {rc}");
        gpu.sync();
        let mut h = vec![0f32; MMAX * NC + PAD];
        dy.copy_to_host(&mut h).expect("d2h");
        let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mgvrn decline {name}: {touched} output words written");
        println!("MGVRN decline {name}: rc {rc}, output untouched");
    }
    println!("*** PASS *** test_muse_glimmer_verify_rms_norm_f32_6656_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer verify K/V Q8_0 m-row GEMV (`laiath_muse_glimmer_verify_q8_0_kv_soa`,
// esimd_q8_0_matvec_decode_m1_soa.cpp): input [m, 6656], output [m, nrows], m 1..=16, the decode K/V entry's K split.
// ---------------------------------------------------------------------------

/// Contract: for m in {1, 2, 3, 4, 5, 7, 8, 16} and nrows in {256 (four seeds), 1, 7, 257}, every output element is
/// within |y - exact| / sum|t| <= 1e-4 of a host f64 dot over the full K, cosine >= 0.9999 over the rows, the 64 words
/// past m * nrows keep their sentinel, and each output row is bit-equal to `laiath_muse_glimmer_q8_0_kv_decode_m1_soa`
/// on that input row. Scales are real-like (about 8e-4), inputs rms-normed-like. Declined arguments (ncols 6400, nrows
/// 0, m 0 / 17, null pointers, values / input not 16-byte or scales / output not 4-byte aligned) return non-zero with
/// the output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_q8_0_kv_soa_vs_cpu_ref() {
    use laiath_kernels::dequant::{
        laiath_muse_glimmer_q8_0_kv_decode_m1_soa as mg_kv, laiath_muse_glimmer_verify_q8_0_kv_soa as mg_vkv,
    };
    let gpu = GpuDevice::init().expect("GPU init");
    const NCOLS: usize = 6656;
    const NB: usize = NCOLS / 32;
    const MMAX: usize = 16;
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_beef;
    let cases: &[(usize, u64)] = &[(256, 1), (256, 2), (256, 3), (256, 4), (1, 5), (7, 6), (257, 7)];
    let mut worst = (1.0f64, 0.0f64);
    for &(nrows, sd) in cases {
        let mut seed = 0x4d47_564b_5638_0000u64 ^ sd.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut unit = move || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let d: Vec<u16> = (0..nrows * NB).map(|_| half::f16::from_f32(8e-4 * (0.5 + unit())).to_bits()).collect();
        let q: Vec<i8> = (0..nrows * NCOLS).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
        let x: Vec<f32> = (0..MMAX * NCOLS).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
        let dd = gpu.alloc::<u16>(d.len()).expect("alloc scales");
        dd.copy_from_host(&d).expect("h2d scales");
        let dq = gpu.alloc::<i8>(q.len()).expect("alloc values");
        dq.copy_from_host(&q).expect("h2d values");
        let dx = gpu.alloc::<f32>(MMAX * NCOLS + 16).expect("alloc x");
        dx.copy_from_host(&x).expect("h2d x");
        let dy = gpu.alloc::<f32>(MMAX * nrows + PAD).expect("alloc y");
        let da = gpu.alloc::<f32>(nrows).expect("alloc a");
        let sentinel = vec![f32::from_bits(SENT); MMAX * nrows + PAD];
        let (sp, vp) = (dd.as_ptr() as *const u8, dq.as_ptr() as *const u8);
        // The decode K/V entry per input row, for the bit comparison.
        let mut ar = vec![0f32; MMAX * nrows];
        for j in 0..MMAX {
            let rc = unsafe { mg_kv(sp, vp, dx.as_ptr().add(j * NCOLS), da.as_mut_ptr(), nrows as i32, NCOLS as i32) };
            assert_eq!(rc, 0, "mgvkv AR row {j}: rc {rc}");
            gpu.sync();
            da.copy_to_host(&mut ar[j * nrows..(j + 1) * nrows]).expect("d2h a");
        }
        // Host f64 reference per (input row, weight row).
        let mut exact = vec![0f64; MMAX * nrows];
        let mut mag = vec![0f64; MMAX * nrows];
        for j in 0..MMAX {
            for row in 0..nrows {
                let (mut e, mut a) = (0f64, 0f64);
                for k in 0..NCOLS {
                    let s = half::f16::from_bits(d[row * NB + k / 32]).to_f32() as f64;
                    let t = s * q[row * NCOLS + k] as f64 * x[j * NCOLS + k] as f64;
                    e += t;
                    a += t.abs();
                }
                exact[j * nrows + row] = e;
                mag[j * nrows + row] = a;
            }
        }
        for m in [1usize, 2, 3, 4, 5, 7, 8, 16] {
            dy.copy_from_host(&sentinel).expect("h2d sentinel");
            let rc = unsafe { mg_vkv(sp, vp, dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, NCOLS as i32, m as i32) };
            assert_eq!(rc, 0, "mgvkv nrows={nrows} m={m}: rc {rc}");
            gpu.sync();
            let mut got = vec![0f32; MMAX * nrows + PAD];
            dy.copy_to_host(&mut got).expect("d2h y");
            let bad_sent = got[m * nrows..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(bad_sent, 0, "mgvkv nrows={nrows} m={m}: {bad_sent} words past m * nrows written");
            let (mut dot, mut ng, mut nw, mut rel, mut ndiff) = (0f64, 0f64, 0f64, 0f64, 0usize);
            for i in 0..m * nrows {
                let y = got[i] as f64;
                assert!(y.is_finite(), "mgvkv nrows={nrows} m={m} [{i}] not finite");
                let e = (y - exact[i]).abs() / mag[i];
                assert!(e <= 1e-4, "mgvkv nrows={nrows} m={m} [{i}]: |y-exact|/sum|t| {e:e}");
                rel = rel.max(e);
                dot += y * exact[i];
                ng += y * y;
                nw += exact[i] * exact[i];
                if got[i].to_bits() != ar[i].to_bits() { ndiff += 1; }
            }
            let cos = dot / (ng.sqrt() * nw.sqrt());
            assert!(cos >= 0.9999, "mgvkv nrows={nrows} m={m}: cosine {cos}");
            assert_eq!(ndiff, 0, "mgvkv nrows={nrows} m={m}: {ndiff} words differ from the decode K/V entry");
            println!("MGVKV nrows={nrows} seed={sd} m={m} cos={cos:.9} rel={rel:.3e} bit_equal_to_decode_entry");
            worst = (worst.0.min(cos), worst.1.max(rel));
        }
        if nrows == 256 && sd == 1 {
            let y = dy.as_mut_ptr();
            let declines: [(&str, *const u8, *const u8, *const f32, *mut f32, i32, i32, i32); 12] = [
                ("ncols_6400", sp, vp, dx.as_ptr(), y, 256, 6400, 3),
                ("nrows_0", sp, vp, dx.as_ptr(), y, 0, NCOLS as i32, 3),
                ("m_0", sp, vp, dx.as_ptr(), y, 256, NCOLS as i32, 0),
                ("m_17", sp, vp, dx.as_ptr(), y, 256, NCOLS as i32, 17),
                ("null_scales", std::ptr::null(), vp, dx.as_ptr(), y, 256, NCOLS as i32, 3),
                ("null_values", sp, std::ptr::null(), dx.as_ptr(), y, 256, NCOLS as i32, 3),
                ("null_input", sp, vp, std::ptr::null(), y, 256, NCOLS as i32, 3),
                ("null_output", sp, vp, dx.as_ptr(), std::ptr::null_mut(), 256, NCOLS as i32, 3),
                ("values_plus1", sp, unsafe { vp.add(1) }, dx.as_ptr(), y, 255, NCOLS as i32, 3),
                ("input_plus4b", sp, vp, unsafe { dx.as_ptr().add(1) }, y, 256, NCOLS as i32, 3),
                ("scales_plus2b", unsafe { sp.add(2) }, vp, dx.as_ptr(), y, 255, NCOLS as i32, 3),
                ("output_plus2b", sp, vp, dx.as_ptr(), unsafe { (y as *mut u8).add(2) as *mut f32 }, 255, NCOLS as i32, 3),
            ];
            for &(name, ps, pv, px, py, n, k, m) in &declines {
                dy.copy_from_host(&sentinel).expect("h2d sentinel");
                let rc = unsafe { mg_vkv(ps, pv, px, py, n, k, m) };
                assert_ne!(rc, 0, "mgvkv decline {name}: rc 0");
                gpu.sync();
                let mut h = vec![0f32; MMAX * nrows + PAD];
                dy.copy_to_host(&mut h).expect("d2h");
                let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
                assert_eq!(touched, 0, "mgvkv decline {name}: rc {rc} but {touched} output words written");
                println!("MGVKV decline {name}: rc {rc}, output untouched");
            }
        }
    }
    println!("MGVKV worst cos={:.9} rel={:.3e}", worst.0, worst.1);
    println!("*** PASS *** test_muse_glimmer_verify_q8_0_kv_soa_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer IQ3_XXS decode attn q + attn output gate pair GEMV (`laiath_muse_glimmer_iq3xxs_decode_m1_pair`,
// esimd_dequant_matvec.cpp): m = 1, two 4096 x 6656 weights sharing one input, one launch, fixed-order partials.
// ---------------------------------------------------------------------------

/// Seeded synthetic IQ3_XXS weight `[nr, nc / 256, 98]`: fp16 d = 2^e * (1 + f) with e in -13..-6, the aux scale
/// nibble of the 8 sub-blocks walking 0..15 over the blocks, random grid ids and sign ids.
fn mg_iq3_synth_weight(nr: usize, nc: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
    let nblk = nr * (nc / 256);
    let mut w: Vec<u8> = vec![0u8; nblk * IQ3XXS_BB];
    for c in w.chunks_exact_mut(2) { c.copy_from_slice(&(next() as u16).to_le_bytes()); }
    for b in 0..nblk {
        let blk = &mut w[b * IQ3XXS_BB..(b + 1) * IQ3XXS_BB];
        let e = -13 + (next() % 8) as i32;
        let f = (next() >> 40) as f32 / (1u64 << 24) as f32;
        let d = half::f16::from_f32((1.0 + f) * 2f32.powi(e)).to_bits().to_le_bytes();
        blk[0] = d[0];
        blk[1] = d[1];
        for s in 0..8usize {
            let o = 66 + 4 * s + 3;
            blk[o] = (blk[o] & 0x0f) | ((((b * 8 + s) % 16) as u8) << 4);
        }
    }
    w
}

/// Contract: on two different seeded synthetic IQ3_XXS 4096 x 6656 weights and two inputs (N(0, 1), and N(0, 1) with
/// 8 outlier channels of magnitude 40..75), every row of BOTH outputs against an f64 dot of the exact dequantized
/// weights gives cosine >= 0.9999 and max |y - exact| / max |exact| <= 1e-4; the 16 words past nrows of each output
/// keep their sentinel. The CPU dequant (`dequant_ref::dequant_row(18, ..)`) is exact in f32 here: d (11-bit
/// mantissa) x (0.5 + s) x 0.5 (5 bits) x grid byte (6 bits) fits the 24-bit mantissa, so the f64 dot sees the exact
/// weights. Slot invariance: with weight0 == weight1 the two outputs are bit-identical. Declined arguments (shapes
/// (6656, 4096), (4096, 4096), (19968, 6656), (8192, 6656), nrows or ncols <= 0, each of the five pointers null, each
/// of the five pointers not 4-byte aligned) return -1 and leave both sentinel-filled outputs untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_iq3xxs_decode_m1_pair_vs_cpu_ref() {
    use laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_pair as mg_pair;
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 4096;
    const NC: usize = 6656;
    const PAD: usize = 16;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = 0x4d47_5051_5853_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let rb = (NC / 256) * IQ3XXS_BB;
    let w0 = mg_iq3_synth_weight(NR, NC, &mut next);
    let w1 = mg_iq3_synth_weight(NR, NC, &mut next);
    assert_ne!(w0, w1, "the two synthetic weights must differ");
    let deq = |w: &[u8]| {
        let mut wf = vec![0f32; NR * NC];
        for r in 0..NR { iq3_xxs_dequant_row_ref(&w[r * rb..(r + 1) * rb], &mut wf[r * NC..(r + 1) * NC]); }
        wf
    };
    let (wf0, wf1) = (deq(&w0), deq(&w1));
    let mut gauss = || {
        let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    let x_n: Vec<f32> = (0..NC).map(|_| gauss()).collect();
    let mut x_o = x_n.clone();
    for k in 0..8usize {
        let ch = (k * 797 + 131) % NC;
        x_o[ch] = if k % 2 == 0 { 40.0 + 5.0 * k as f32 } else { -(40.0 + 5.0 * k as f32) };
    }
    let sentinel = vec![f32::from_bits(SENT); NR + PAD];
    let d_w0 = gpu.alloc::<u8>(w0.len()).expect("alloc w0");
    let d_w1 = gpu.alloc::<u8>(w1.len()).expect("alloc w1");
    d_w0.copy_from_host(&w0).expect("h2d w0");
    d_w1.copy_from_host(&w1).expect("h2d w1");
    let d_x = gpu.alloc::<f32>(NC).expect("alloc x");
    let dy0 = gpu.alloc::<f32>(NR + PAD).expect("alloc y0");
    let dy1 = gpu.alloc::<f32>(NR + PAD).expect("alloc y1");
    let read = |d: &laiath_kernels::gpu::DeviceBuffer<f32>| {
        let mut h = vec![0f32; NR + PAD];
        d.copy_to_host(&mut h).expect("d2h y");
        h
    };
    for (name, x) in [("normal", &x_n), ("outlier8", &x_o)] {
        d_x.copy_from_host(x).expect("h2d x");
        dy0.copy_from_host(&sentinel).expect("h2d sentinel 0");
        dy1.copy_from_host(&sentinel).expect("h2d sentinel 1");
        let rc = unsafe { mg_pair(d_w0.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), dy0.as_mut_ptr(), dy1.as_mut_ptr(), NR as i32, NC as i32) };
        assert_eq!(rc, 0, "mgpair {name}: rc {rc}");
        gpu.sync();
        for (slot, got, wf) in [(0, read(&dy0), &wf0), (1, read(&dy1), &wf1)] {
            let touched = got[NR..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(touched, 0, "mgpair {name} out{slot}: {touched} words past nrows written");
            let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for r in 0..NR {
                let exact: f64 = wf[r * NC..(r + 1) * NC].iter().zip(x.iter()).map(|(a, b)| *a as f64 * *b as f64).sum();
                let a = got[r] as f64;
                assert!(a.is_finite(), "mgpair {name} out{slot}: row {r} not finite");
                gr += a * exact; g2 += a * a; r2 += exact * exact;
                mx = mx.max((a - exact).abs()); rmax = rmax.max(exact.abs());
            }
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            let rel = mx / rmax.max(1e-30);
            println!("MGPAIR {name} out{slot}: cos={cos:.9} relmax={rel:.3e} (all {NR} rows)");
            assert!(cos >= 0.9999 && rel <= 1e-4, "mgpair {name} out{slot}: cos {cos} relmax {rel}");
        }
    }
    // Slot invariance: the same weight in both slots gives bit-identical outputs.
    let rc = unsafe { mg_pair(d_w1.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), dy0.as_mut_ptr(), dy1.as_mut_ptr(), NR as i32, NC as i32) };
    assert_eq!(rc, 0, "mgpair same-weight: rc {rc}");
    gpu.sync();
    let (a, b) = (read(&dy0), read(&dy1));
    let diff = a[..NR].iter().zip(b[..NR].iter()).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
    assert_eq!(diff, 0, "mgpair same-weight: {diff} rows differ between slot 0 and slot 1");
    println!("MGPAIR slot invariance: weight in slot 0 == slot 1 bit-exact over {NR} rows");
    // Declines: -1 before any launch, both outputs untouched.
    let (wp0, wp1, xp, yp0, yp1) = (d_w0.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), dy0.as_mut_ptr(), dy1.as_mut_ptr());
    type Case = (&'static str, *const u8, *const u8, *const f32, *mut f32, *mut f32, i32, i32);
    let cases: Vec<Case> = unsafe { vec![
        ("6656x4096", wp0, wp1, xp, yp0, yp1, 6656, 4096),
        ("4096x4096", wp0, wp1, xp, yp0, yp1, 4096, 4096),
        ("19968x6656", wp0, wp1, xp, yp0, yp1, 19968, 6656),
        ("8192x6656", wp0, wp1, xp, yp0, yp1, 8192, 6656),
        ("nrows0", wp0, wp1, xp, yp0, yp1, 0, 6656),
        ("nrows-1", wp0, wp1, xp, yp0, yp1, -1, 6656),
        ("ncols0", wp0, wp1, xp, yp0, yp1, 4096, 0),
        ("null_weight0", std::ptr::null(), wp1, xp, yp0, yp1, 4096, 6656),
        ("null_weight1", wp0, std::ptr::null(), xp, yp0, yp1, 4096, 6656),
        ("null_input", wp0, wp1, std::ptr::null(), yp0, yp1, 4096, 6656),
        ("null_output0", wp0, wp1, xp, std::ptr::null_mut(), yp1, 4096, 6656),
        ("null_output1", wp0, wp1, xp, yp0, std::ptr::null_mut(), 4096, 6656),
        ("weight0_unaligned", wp0.add(1), wp1, xp, yp0, yp1, 4096, 6656),
        ("weight1_unaligned", wp0, wp1.add(2), xp, yp0, yp1, 4096, 6656),
        ("input_unaligned", wp0, wp1, (xp as *const u8).add(2) as *const f32, yp0, yp1, 4096, 6656),
        ("output0_unaligned", wp0, wp1, xp, (yp0 as *mut u8).add(1) as *mut f32, yp1, 4096, 6656),
        ("output1_unaligned", wp0, wp1, xp, yp0, (yp1 as *mut u8).add(3) as *mut f32, 4096, 6656),
    ] };
    for (name, w0p, w1p, x, y0, y1, nr, nc) in cases {
        dy0.copy_from_host(&sentinel).expect("h2d sentinel 0");
        dy1.copy_from_host(&sentinel).expect("h2d sentinel 1");
        let rc = unsafe { mg_pair(w0p, w1p, x, y0, y1, nr, nc) };
        gpu.sync();
        assert_eq!(rc, -1, "mgpair decline {name}: rc {rc}");
        let touched = read(&dy0).iter().chain(read(&dy1).iter()).filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mgpair decline {name}: {touched} output words written");
        println!("MGPAIR decline {name}: rc {rc}, outputs untouched");
    }
    println!("*** PASS *** test_muse_glimmer_iq3xxs_decode_m1_pair_vs_cpu_ref");
}

/// Muse-Glimmer IQ3_XXS decode attn output GEMV (`laiath_muse_glimmer_iq3xxs_decode_m1_attn_out`,
/// esimd_dequant_matvec.cpp), m = 1, 6656 x 4096 only. Contract: on a seeded synthetic IQ3_XXS weight
/// (`mg_iq3_synth_weight`) and two inputs (N(0, 1), and N(0, 1) with 8 outlier channels of magnitude 40..75), every row
/// against an f64 dot of the exact dequantized weights gives cosine >= 0.9999 and max |y - exact| / max |exact| <= 1e-4;
/// the 16 output words past nrows keep their sentinel. Declined arguments ((4096, 6656), (4096, 4096), (6656, 6656),
/// nrows or ncols <= 0, each pointer null, each pointer not 4-byte aligned) return -1 and leave a sentinel-filled
/// output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_iq3xxs_decode_m1_attn_out_vs_cpu_ref() {
    use laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_attn_out as mg_ao;
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 6656;
    const NC: usize = 4096;
    const PAD: usize = 16;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = 0x4d47_414f_5853_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let rb = (NC / 256) * IQ3XXS_BB;
    let w = mg_iq3_synth_weight(NR, NC, &mut next);
    let mut wf = vec![0f32; NR * NC];
    for r in 0..NR { iq3_xxs_dequant_row_ref(&w[r * rb..(r + 1) * rb], &mut wf[r * NC..(r + 1) * NC]); }
    let mut gauss = || {
        let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    let x_n: Vec<f32> = (0..NC).map(|_| gauss()).collect();
    let mut x_o = x_n.clone();
    for k in 0..8usize {
        let ch = (k * 797 + 131) % NC;
        x_o[ch] = if k % 2 == 0 { 40.0 + 5.0 * k as f32 } else { -(40.0 + 5.0 * k as f32) };
    }
    let sentinel = vec![f32::from_bits(SENT); NR + PAD];
    let d_w = gpu.alloc::<u8>(w.len()).expect("alloc w");
    d_w.copy_from_host(&w).expect("h2d w");
    let d_x = gpu.alloc::<f32>(NC).expect("alloc x");
    let dy = gpu.alloc::<f32>(NR + PAD).expect("alloc y");
    let read = || {
        let mut h = vec![0f32; NR + PAD];
        dy.copy_to_host(&mut h).expect("d2h y");
        h
    };
    for (name, x) in [("normal", &x_n), ("outlier8", &x_o)] {
        d_x.copy_from_host(x).expect("h2d x");
        dy.copy_from_host(&sentinel).expect("h2d sentinel");
        let rc = unsafe { mg_ao(d_w.as_ptr(), d_x.as_ptr(), dy.as_mut_ptr(), NR as i32, NC as i32) };
        assert_eq!(rc, 0, "mgao {name}: rc {rc}");
        gpu.sync();
        let got = read();
        let touched = got[NR..].iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mgao {name}: {touched} words past nrows written");
        let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for r in 0..NR {
            let exact: f64 = wf[r * NC..(r + 1) * NC].iter().zip(x.iter()).map(|(a, b)| *a as f64 * *b as f64).sum();
            let a = got[r] as f64;
            assert!(a.is_finite(), "mgao {name}: row {r} not finite");
            gr += a * exact; g2 += a * a; r2 += exact * exact;
            mx = mx.max((a - exact).abs()); rmax = rmax.max(exact.abs());
        }
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        let rel = mx / rmax.max(1e-30);
        println!("MGAO {name}: cos={cos:.9} relmax={rel:.3e} (all {NR} rows)");
        assert!(cos >= 0.9999 && rel <= 1e-4, "mgao {name}: cos {cos} relmax {rel}");
    }
    let (wp, xp, yp) = (d_w.as_ptr(), d_x.as_ptr(), dy.as_mut_ptr());
    type Case = (&'static str, *const u8, *const f32, *mut f32, i32, i32);
    let cases: Vec<Case> = unsafe { vec![
        ("4096x6656", wp, xp, yp, 4096, 6656),
        ("4096x4096", wp, xp, yp, 4096, 4096),
        ("6656x6656", wp, xp, yp, 6656, 6656),
        ("nrows0", wp, xp, yp, 0, 4096),
        ("nrows-1", wp, xp, yp, -1, 4096),
        ("ncols0", wp, xp, yp, 6656, 0),
        ("null_weight", std::ptr::null(), xp, yp, 6656, 4096),
        ("null_input", wp, std::ptr::null(), yp, 6656, 4096),
        ("null_output", wp, xp, std::ptr::null_mut(), 6656, 4096),
        ("weight_unaligned", wp.add(1), xp, yp, 6656, 4096),
        ("input_unaligned", wp, (xp as *const u8).add(2) as *const f32, yp, 6656, 4096),
        ("output_unaligned", wp, xp, (yp as *mut u8).add(3) as *mut f32, 6656, 4096),
    ] };
    for (name, w, x, y, nr, nc) in cases {
        dy.copy_from_host(&sentinel).expect("h2d sentinel");
        let rc = unsafe { mg_ao(w, x, y, nr, nc) };
        gpu.sync();
        assert_eq!(rc, -1, "mgao decline {name}: rc {rc}");
        let touched = read().iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mgao decline {name}: {touched} output words written");
        println!("MGAO decline {name}: rc {rc}, output untouched");
    }
    println!("*** PASS *** test_muse_glimmer_iq3xxs_decode_m1_attn_out_vs_cpu_ref");
}

/// Muse-Glimmer IQ3_XXS decode FFN gate + FFN up pair GEMV (`laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up`,
/// esimd_dequant_matvec.cpp), m = 1, two 19968 x 6656 weights sharing one input, one launch (persistent chunked
/// work-groups). Contract: on two different seeded synthetic IQ3_XXS weights (`mg_iq3_synth_weight`) and two inputs
/// (N(0, 1), and N(0, 1) with 8 outlier channels of magnitude 40..75), every row of BOTH outputs against an f64 dot of
/// the exact dequantized weights (`iq3_xxs_dequant_row_ref`, exact in f32 as in the attn q + gate pair test) gives
/// cosine >= 0.9999 and max |y - exact| / max |exact| <= 1e-4; the 16 words past nrows of each output keep their
/// sentinel. Slot invariance: with weight0 == weight1 the two outputs are bit-identical. Declined arguments (shapes
/// (4096, 6656), (6656, 19968), (19968, 4096), (39936, 6656), (6656, 4096), nrows or ncols <= 0, each of the five
/// pointers null, each of the five pointers not 4-byte aligned) return -1 and leave both sentinel-filled outputs
/// untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up_vs_cpu_ref() {
    use laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up as mg_ffn;
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 19968;
    const NC: usize = 6656;
    const PAD: usize = 16;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = 0x4d47_4646_4e47_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let rb = (NC / 256) * IQ3XXS_BB;
    let w0 = mg_iq3_synth_weight(NR, NC, &mut next);
    let w1 = mg_iq3_synth_weight(NR, NC, &mut next);
    assert_ne!(w0, w1, "the two synthetic weights must differ");
    let mut gauss = || {
        let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    let x_n: Vec<f32> = (0..NC).map(|_| gauss()).collect();
    let mut x_o = x_n.clone();
    for k in 0..8usize {
        let ch = (k * 797 + 131) % NC;
        x_o[ch] = if k % 2 == 0 { 40.0 + 5.0 * k as f32 } else { -(40.0 + 5.0 * k as f32) };
    }
    let sentinel = vec![f32::from_bits(SENT); NR + PAD];
    let d_w0 = gpu.alloc::<u8>(w0.len()).expect("alloc w0");
    let d_w1 = gpu.alloc::<u8>(w1.len()).expect("alloc w1");
    d_w0.copy_from_host(&w0).expect("h2d w0");
    d_w1.copy_from_host(&w1).expect("h2d w1");
    let d_x = gpu.alloc::<f32>(NC).expect("alloc x");
    let dy0 = gpu.alloc::<f32>(NR + PAD).expect("alloc y0");
    let dy1 = gpu.alloc::<f32>(NR + PAD).expect("alloc y1");
    let read = |d: &laiath_kernels::gpu::DeviceBuffer<f32>| {
        let mut h = vec![0f32; NR + PAD];
        d.copy_to_host(&mut h).expect("d2h y");
        h
    };
    // GPU outputs [input][slot] first, then one pass of the f64 oracle over the rows (one dequantized row at a time).
    let inputs = [("normal", &x_n), ("outlier8", &x_o)];
    let mut got: Vec<[Vec<f32>; 2]> = Vec::new();
    for (name, x) in inputs {
        d_x.copy_from_host(x).expect("h2d x");
        dy0.copy_from_host(&sentinel).expect("h2d sentinel 0");
        dy1.copy_from_host(&sentinel).expect("h2d sentinel 1");
        let rc = unsafe { mg_ffn(d_w0.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), dy0.as_mut_ptr(), dy1.as_mut_ptr(), NR as i32, NC as i32) };
        assert_eq!(rc, 0, "mgffn {name}: rc {rc}");
        gpu.sync();
        let (a, b) = (read(&dy0), read(&dy1));
        for (slot, h) in [(0, &a), (1, &b)] {
            let touched = h[NR..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(touched, 0, "mgffn {name} out{slot}: {touched} words past nrows written");
        }
        got.push([a, b]);
    }
    let mut row = vec![0f32; NC];
    for (slot, w) in [(0usize, &w0), (1usize, &w1)] {
        // per input: (sum a * exact, sum a^2, sum exact^2, max |a - exact|, max |exact|)
        let mut acc = [[0f64; 5]; 2];
        for r in 0..NR {
            iq3_xxs_dequant_row_ref(&w[r * rb..(r + 1) * rb], &mut row);
            for (i, (iname, x)) in inputs.iter().enumerate() {
                let exact: f64 = row.iter().zip(x.iter()).map(|(a, b)| *a as f64 * *b as f64).sum();
                let a = got[i][slot][r] as f64;
                assert!(a.is_finite(), "mgffn {iname} out{slot}: row {r} not finite");
                let s = &mut acc[i];
                s[0] += a * exact;
                s[1] += a * a;
                s[2] += exact * exact;
                s[3] = s[3].max((a - exact).abs());
                s[4] = s[4].max(exact.abs());
            }
        }
        for (i, (name, _)) in inputs.iter().enumerate() {
            let s = acc[i];
            let cos = s[0] / (s[1].sqrt() * s[2].sqrt()).max(1e-30);
            let rel = s[3] / s[4].max(1e-30);
            println!("MGFFN {name} out{slot}: cos={cos:.9} relmax={rel:.3e} (all {NR} rows)");
            assert!(cos >= 0.9999 && rel <= 1e-4, "mgffn {name} out{slot}: cos {cos} relmax {rel}");
        }
    }
    // Slot invariance: the same weight in both slots gives bit-identical outputs.
    let rc = unsafe { mg_ffn(d_w1.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), dy0.as_mut_ptr(), dy1.as_mut_ptr(), NR as i32, NC as i32) };
    assert_eq!(rc, 0, "mgffn same-weight: rc {rc}");
    gpu.sync();
    let (a, b) = (read(&dy0), read(&dy1));
    let diff = a[..NR].iter().zip(b[..NR].iter()).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
    assert_eq!(diff, 0, "mgffn same-weight: {diff} rows differ between slot 0 and slot 1");
    println!("MGFFN slot invariance: weight in slot 0 == slot 1 bit-exact over {NR} rows");
    // Declines: -1 before any launch, both outputs untouched.
    let (wp0, wp1, xp, yp0, yp1) = (d_w0.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), dy0.as_mut_ptr(), dy1.as_mut_ptr());
    type Case = (&'static str, *const u8, *const u8, *const f32, *mut f32, *mut f32, i32, i32);
    let cases: Vec<Case> = unsafe { vec![
        ("4096x6656", wp0, wp1, xp, yp0, yp1, 4096, 6656),
        ("6656x19968", wp0, wp1, xp, yp0, yp1, 6656, 19968),
        ("19968x4096", wp0, wp1, xp, yp0, yp1, 19968, 4096),
        ("39936x6656", wp0, wp1, xp, yp0, yp1, 39936, 6656),
        ("6656x4096", wp0, wp1, xp, yp0, yp1, 6656, 4096),
        ("nrows0", wp0, wp1, xp, yp0, yp1, 0, 6656),
        ("nrows-1", wp0, wp1, xp, yp0, yp1, -1, 6656),
        ("ncols0", wp0, wp1, xp, yp0, yp1, 19968, 0),
        ("null_weight0", std::ptr::null(), wp1, xp, yp0, yp1, 19968, 6656),
        ("null_weight1", wp0, std::ptr::null(), xp, yp0, yp1, 19968, 6656),
        ("null_input", wp0, wp1, std::ptr::null(), yp0, yp1, 19968, 6656),
        ("null_output0", wp0, wp1, xp, std::ptr::null_mut(), yp1, 19968, 6656),
        ("null_output1", wp0, wp1, xp, yp0, std::ptr::null_mut(), 19968, 6656),
        ("weight0_unaligned", wp0.add(1), wp1, xp, yp0, yp1, 19968, 6656),
        ("weight1_unaligned", wp0, wp1.add(2), xp, yp0, yp1, 19968, 6656),
        ("input_unaligned", wp0, wp1, (xp as *const u8).add(2) as *const f32, yp0, yp1, 19968, 6656),
        ("output0_unaligned", wp0, wp1, xp, (yp0 as *mut u8).add(1) as *mut f32, yp1, 19968, 6656),
        ("output1_unaligned", wp0, wp1, xp, yp0, (yp1 as *mut u8).add(3) as *mut f32, 19968, 6656),
    ] };
    for (name, w0p, w1p, x, y0, y1, nr, nc) in cases {
        dy0.copy_from_host(&sentinel).expect("h2d sentinel 0");
        dy1.copy_from_host(&sentinel).expect("h2d sentinel 1");
        let rc = unsafe { mg_ffn(w0p, w1p, x, y0, y1, nr, nc) };
        gpu.sync();
        assert_eq!(rc, -1, "mgffn decline {name}: rc {rc}");
        let touched = read(&dy0).iter().chain(read(&dy1).iter()).filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mgffn decline {name}: {touched} output words written");
        println!("MGFFN decline {name}: rc {rc}, outputs untouched");
    }
    println!("*** PASS *** test_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up_vs_cpu_ref");
}

// ===========================================================================
// Gemma 4 N-session x M-row paged bf16 GQA SDP (sycl/sdp_gemma4_paged_nsess_lgrf.cpp):
// laiath_esimd_gemma4_sdp_paged_nsess_mrows (phase 1) + laiath_esimd_gemma4_sdp_paged_nsess_merge.
// Synthetic paged pools (page 64, permuted block tables), no model file. Positions the kernel
// must not read hold NaN: blocks behind nblk, the last block past the last valid row's range,
// and (windowed) positions below row 0's window; pad-row q rows are NaN too.
// ===========================================================================

const G4N_PAGE: usize = 64;
const G4N_SENTINEL: f32 = 777.0;

#[derive(Clone, Copy)]
struct G4nCfg {
    name: &'static str,
    hd: usize,
    nq: usize,
    nkv: usize,
    window: usize,
}
const G4N_SWA: G4nCfg = G4nCfg { name: "swa_hd256", hd: 256, nq: 16, nkv: 8, window: 1024 };
const G4N_FA: G4nCfg = G4nCfg { name: "fa_hd512", hd: 512, nq: 16, nkv: 2, window: 0 };

fn g4n_bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7FC0;
    }
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}
fn g4n_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// One session: its own pool (nblk + 2 blocks, the 2 extra NaN-filled and listed behind
/// nblk in the block table), kv_len0, m_valid and its q rows (filled per call).
struct G4nSess {
    kv_len0: usize,
    m_valid: usize,
    nblk: usize,
    k: Vec<u16>,
    v: Vec<u16>,
    bt: Vec<i32>,
}

fn g4n_sess(cfg: G4nCfg, kv_len0: usize, m_valid: usize, seed: u64) -> G4nSess {
    let mut rng = Df2bRng(seed | 1);
    let nblk = (kv_len0 + m_valid).div_ceil(G4N_PAGE);
    let total = nblk + 2;
    let row = cfg.nkv * cfg.hd;
    let mut phys: Vec<usize> = (0..total).collect();
    for i in (1..total).rev() {
        let r = ((rng.sym(1.0) + 1.0) * 0.5 * (i + 1) as f32) as usize;
        phys.swap(i, r.min(i));
    }
    let lo0 = if cfg.window > 0 { kv_len0.saturating_sub(cfg.window) } else { 0 };
    let end = kv_len0 + m_valid - 1; // exclusive end of the last valid row's range
    let nan = g4n_bf16(f32::NAN);
    let mut k = vec![nan; total * G4N_PAGE * row];
    let mut v = vec![nan; total * G4N_PAGE * row];
    for lp in 0..nblk {
        let pb = phys[lp];
        for t in 0..G4N_PAGE {
            let pos = lp * G4N_PAGE + t;
            if pos < lo0 || pos >= end {
                continue;
            }
            let o = (pb * G4N_PAGE + t) * row;
            for e in 0..row {
                k[o + e] = g4n_bf16(rng.sym(1.0));
                v[o + e] = g4n_bf16(rng.sym(1.0));
            }
        }
    }
    let bt = phys.iter().map(|&p| p as i32).collect();
    G4nSess { kv_len0, m_valid, nblk, k, v, bt }
}

/// q rows `[n*mx, nq*hd]`: valid rows random (scores of unit spread), pad rows NaN.
fn g4n_q(cfg: G4nCfg, sess: &[&G4nSess], mx: usize, seed: u64) -> Vec<f32> {
    let mut rng = Df2bRng(seed | 1);
    let w = cfg.nq * cfg.hd;
    let s = 3.0 / (cfg.hd as f32).sqrt();
    let mut q = vec![f32::NAN; sess.len() * mx * w];
    for (i, se) in sess.iter().enumerate() {
        for j in 0..se.m_valid {
            for e in 0..w {
                q[(i * mx + j) * w + e] = rng.sym(s);
            }
        }
    }
    q
}

struct G4nRun {
    out: Vec<f32>,
    p1_items: i64,
    p1_submitted: i64,
    merge_items: i64,
    merge_submitted: i64,
}

fn g4n_run(gpu: &GpuDevice, cfg: G4nCfg, sess: &[&G4nSess], mx: usize, q: &[f32]) -> G4nRun {
    use laiath_kernels::attention as at;
    let n = sess.len();
    let w = cfg.nq * cfg.hd;
    let max_end = sess.iter().map(|s| s.kv_len0 + s.m_valid - 1).max().unwrap();
    for s in sess {
        assert!(s.m_valid <= mx && s.kv_len0 + s.m_valid <= s.nblk * G4N_PAGE, "host capacity check");
    }
    let slots = at::laiath_esimd_gemma4_sdp_paged_nsess_part_slots(
        n as i32, mx as i32, max_end as i32, cfg.window as i32, cfg.nq as i32,
    );
    assert!(slots > 0, "part_slots {slots}");
    let slots = slots as usize;
    let dk: Vec<_> = sess.iter().map(|s| df2b_up(gpu, &s.k)).collect();
    let dv: Vec<_> = sess.iter().map(|s| df2b_up(gpu, &s.v)).collect();
    let dbt: Vec<_> = sess.iter().map(|s| df2b_up(gpu, &s.bt)).collect();
    let kp: Vec<u64> = dk.iter().map(|b| b.as_ptr() as u64).collect();
    let vp: Vec<u64> = dv.iter().map(|b| b.as_ptr() as u64).collect();
    let btp: Vec<u64> = dbt.iter().map(|b| b.as_ptr() as u64).collect();
    let kvl: Vec<u64> = sess.iter().map(|s| s.kv_len0 as u64).collect();
    let mv: Vec<u64> = sess.iter().map(|s| s.m_valid as u64).collect();
    let nb: Vec<u64> = sess.iter().map(|s| s.nblk as u64).collect();
    let (d_kp, d_vp, d_bt) = (df2b_up(gpu, &kp), df2b_up(gpu, &vp), df2b_up(gpu, &btp));
    let (d_kvl, d_mv, d_nb) = (df2b_up(gpu, &kvl), df2b_up(gpu, &mv), df2b_up(gpu, &nb));
    let d_q = df2b_up(gpu, q);
    let d_po = df2b_up(gpu, &vec![f32::NAN; slots * cfg.hd]);
    let d_pm = df2b_up(gpu, &vec![f32::NAN; slots]);
    let d_pl = df2b_up(gpu, &vec![f32::NAN; slots]);
    let d_out = df2b_up(gpu, &vec![G4N_SENTINEL; n * mx * w]);
    let (ni, mi, me, ps, wi) = (n as i32, mx as i32, max_end as i32, G4N_PAGE as i32, cfg.window as i32);
    let (nq, nkv, hd) = (cfg.nq as i32, cfg.nkv as i32, cfg.hd as i32);
    let (p1_items, rc1, merge_items, rc2) = unsafe {
        let p1_items = at::laiath_esimd_gemma4_sdp_paged_nsess_mrows_items(
            d_q.as_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), d_kvl.as_ptr(), d_mv.as_ptr(), d_nb.as_ptr(),
            ni, mi, me, ps, wi, nq, nkv, hd, 1.0,
        );
        let rc1 = at::laiath_esimd_gemma4_sdp_paged_nsess_mrows(
            d_q.as_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), d_kvl.as_ptr(), d_mv.as_ptr(), d_nb.as_ptr(),
            ni, mi, me, ps, wi, nq, nkv, hd, 1.0,
        );
        let merge_items = at::laiath_esimd_gemma4_sdp_paged_nsess_merge_items(
            d_po.as_ptr(), d_pm.as_ptr(), d_pl.as_ptr(), d_out.as_mut_ptr(), d_kvl.as_ptr(), d_mv.as_ptr(),
            ni, mi, me, wi, nq, hd,
        );
        let rc2 = at::laiath_esimd_gemma4_sdp_paged_nsess_merge(
            d_po.as_ptr(), d_pm.as_ptr(), d_pl.as_ptr(), d_out.as_mut_ptr(), d_kvl.as_ptr(), d_mv.as_ptr(),
            ni, mi, me, wi, nq, hd,
        );
        (p1_items, rc1, merge_items, rc2)
    };
    assert_eq!(rc1, 0, "{} phase1 rc", cfg.name);
    assert_eq!(rc2, 0, "{} merge rc", cfg.name);
    let p1_submitted = at::laiath_esimd_gemma4_sdp_paged_nsess_last_items(0);
    let merge_submitted = at::laiath_esimd_gemma4_sdp_paged_nsess_last_items(1);
    gpu.sync();
    let out = df2b_dn(&d_out, n * mx * w);
    G4nRun { out, p1_items, p1_submitted, merge_items, merge_submitted }
}

/// f64 reference over the paged KV with bf16-rounded q (the kernel's DPAS A operand);
/// returns `[n*mx, nq*hd]` with pad rows = sentinel.
fn g4n_ref(cfg: G4nCfg, sess: &[&G4nSess], mx: usize, q: &[f32]) -> Vec<f32> {
    let w = cfg.nq * cfg.hd;
    let qpk = cfg.nq / cfg.nkv;
    let row = cfg.nkv * cfg.hd;
    let mut out = vec![G4N_SENTINEL; sess.len() * mx * w];
    for (i, se) in sess.iter().enumerate() {
        for j in 0..se.m_valid {
            let hi = se.kv_len0 + j;
            let lo = if cfg.window > 0 { (se.kv_len0 + j).saturating_sub(cfg.window) } else { 0 };
            for qh in 0..cfg.nq {
                let kvh = qh / qpk;
                let qo = (i * mx + j) * w + qh * cfg.hd;
                let qv: Vec<f64> = (0..cfg.hd).map(|d| g4n_f32(g4n_bf16(q[qo + d])) as f64).collect();
                let off = |pos: usize| {
                    let pb = se.bt[pos / G4N_PAGE] as usize;
                    (pb * G4N_PAGE + pos % G4N_PAGE) * row + kvh * cfg.hd
                };
                let sc: Vec<f64> = (lo..hi)
                    .map(|pos| {
                        let o = off(pos);
                        (0..cfg.hd).map(|d| qv[d] * g4n_f32(se.k[o + d]) as f64).sum::<f64>()
                    })
                    .collect();
                let mx_s = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = sc.iter().map(|s| (s - mx_s).exp()).collect();
                let den: f64 = p.iter().sum();
                for d in 0..cfg.hd {
                    let mut acc = 0f64;
                    for (t, pos) in (lo..hi).enumerate() {
                        acc += p[t] * g4n_f32(se.v[off(pos) + d]) as f64;
                    }
                    out[qo + d] = if den > 0.0 { (acc / den) as f32 } else { 0.0 };
                }
            }
        }
    }
    out
}

/// Session lengths per shape: s0 lands exactly on the block capacity (pad rows of s0 then
/// sit past nblk * page), s0 / s2 exceed the 1024 window on SWA.
fn g4n_lens(cfg: G4nCfg) -> [usize; 4] {
    if cfg.window > 0 { [1500, 37, 1100, 300] } else { [700, 1029, 70, 1600] }
}

fn g4n_build(cfg: G4nCfg, n: usize, mx: usize, seed: u64) -> Vec<G4nSess> {
    let lens = g4n_lens(cfg);
    (0..n)
        .map(|s| {
            let mv = (mx - s % mx).max(1);
            let kv = if s == 0 { (lens[0] + mv).div_ceil(G4N_PAGE) * G4N_PAGE - mv } else { lens[s] };
            g4n_sess(cfg, kv, mv, seed + 101 * s as u64)
        })
        .collect()
}

/// U1: every (session, row, q head) of N {1,2,4} x Mx {1,2,3,8} (ragged m_valid) against the
/// f64 reference for both Gemma 4 shapes: max abs diff <= 4e-3 (bf16 q and bf16 P on DPAS),
/// cosine >= 0.9999, valid rows finite, pad rows untouched (sentinel bits).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gemma4_sdp_paged_nsess_vs_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut worst = 0f32;
    let mut cases = 0;
    for cfg in [G4N_SWA, G4N_FA] {
        for n in [1usize, 2, 4] {
            for mx in [1usize, 2, 3, 8] {
                let ss = g4n_build(cfg, n, mx, 0x6A4 + (n * 16 + mx) as u64);
                let sr: Vec<&G4nSess> = ss.iter().collect();
                let q = g4n_q(cfg, &sr, mx, 0x51 + (n * 16 + mx) as u64);
                let got = g4n_run(&gpu, cfg, &sr, mx, &q).out;
                let want = g4n_ref(cfg, &sr, mx, &q);
                let w = cfg.nq * cfg.hd;
                let mut md = 0f32;
                let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                for (i, se) in sr.iter().enumerate() {
                    for j in 0..mx {
                        let r = (i * mx + j) * w;
                        if j >= se.m_valid {
                            assert!(
                                got[r..r + w].iter().all(|x| x.to_bits() == G4N_SENTINEL.to_bits()),
                                "{} n={n} mx={mx} s{i} pad row {j} was written", cfg.name
                            );
                            continue;
                        }
                        for e in 0..w {
                            let (g, x) = (got[r + e], want[r + e]);
                            assert!(g.is_finite(), "{} n={n} mx={mx} s{i} row {j} [{e}] = {g}", cfg.name);
                            md = md.max((g - x).abs());
                            dot += g as f64 * x as f64;
                            na += (g as f64).powi(2);
                            nb += (x as f64).powi(2);
                        }
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                println!("G4N_REF {} n={n} mx={mx} m_valid={:?} max_abs={md:.3e} cos={cos:.7}",
                    cfg.name, sr.iter().map(|s| s.m_valid).collect::<Vec<_>>());
                assert!(md <= 4e-3, "{} n={n} mx={mx} max abs diff {md}", cfg.name);
                assert!(cos >= 0.9999, "{} n={n} mx={mx} cos {cos}", cfg.name);
                worst = worst.max(md);
                cases += 1;
            }
        }
    }
    println!("*** PASS *** gemma4_sdp_paged_nsess_vs_reference: {cases} configs, worst max_abs {worst:.3e}");
}

/// U2: `_items` equals the submitted nd_range global size (phase 1 and merge);
/// gi(N=2) = 2 gi(N=1), gi(N=4) = 4 gi(N=1) at equal Mx and lengths; gi(Mx=8) > gi(Mx=1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gemma4_sdp_nsess_items() {
    use laiath_kernels::attention as at;
    let gpu = GpuDevice::init().expect("GPU init");
    let rg = at::laiath_esimd_gemma4_sdp_paged_nsess_row_group();
    assert!((1..8).contains(&rg), "row group {rg}");
    for cfg in [G4N_SWA, G4N_FA] {
        let mut gi = std::collections::BTreeMap::new();
        for mx in [1usize, 8] {
            for n in [1usize, 2, 4] {
                let ss: Vec<G4nSess> = (0..n).map(|s| g4n_sess(cfg, 1000, mx, 0x17 + s as u64)).collect();
                let sr: Vec<&G4nSess> = ss.iter().collect();
                let q = g4n_q(cfg, &sr, mx, 0x29);
                let r = g4n_run(&gpu, cfg, &sr, mx, &q);
                assert_eq!(r.p1_items, r.p1_submitted, "{} n={n} mx={mx} phase1 items", cfg.name);
                assert_eq!(r.merge_items, r.merge_submitted, "{} n={n} mx={mx} merge items", cfg.name);
                println!("G4N_ITEMS {} n={n} mx={mx} phase1 gi={} merge gi={}", cfg.name, r.p1_items, r.merge_items);
                gi.insert((mx, n), (r.p1_items, r.merge_items));
            }
        }
        for mx in [1usize, 8] {
            let (a1, m1) = gi[&(mx, 1)];
            assert_eq!(gi[&(mx, 2)], (2 * a1, 2 * m1), "{} mx={mx} gi(N=2)", cfg.name);
            assert_eq!(gi[&(mx, 4)], (4 * a1, 4 * m1), "{} mx={mx} gi(N=4)", cfg.name);
        }
        for n in [1usize, 2, 4] {
            assert!(gi[&(8, n)].0 > gi[&(1, n)].0, "{} n={n} phase1 gi(Mx=8) > gi(Mx=1)", cfg.name);
            assert!(gi[&(8, n)].1 > gi[&(1, n)].1, "{} n={n} merge gi(Mx=8) > gi(Mx=1)", cfg.name);
        }
    }
    println!("*** PASS *** gemma4_sdp_nsess_items: row_group={rg}");
}

/// U3: one session's rows are byte-equal between an N=1 Mx=3 call, an N=4 Mx=3 call and an
/// N=4 Mx=8 call (the session at index 1 among others of different lengths), and the N=4 call
/// repeats 3 times byte for byte; both shapes.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gemma4_sdp_nsess_rowinv() {
    let gpu = GpuDevice::init().expect("GPU init");
    for cfg in [G4N_SWA, G4N_FA] {
        let lens = g4n_lens(cfg);
        let a = g4n_sess(cfg, lens[2] + 5, 3, 0xA11);
        let b = g4n_sess(cfg, lens[0], 2, 0xB22);
        let c = g4n_sess(cfg, lens[3], 1, 0xC33);
        let d = g4n_sess(cfg, lens[1] + 900, 3, 0xD44);
        let w = cfg.nq * cfg.hd;
        let qa = g4n_q(cfg, &[&a], 3, 0x77);
        let solo = g4n_run(&gpu, cfg, &[&a], 3, &qa).out;
        for mx in [3usize, 8] {
            let sr = [&b, &a, &c, &d];
            let mut q = g4n_q(cfg, &sr, mx, 0x99 + mx as u64);
            q[mx * w..(mx + 3) * w].copy_from_slice(&qa[..3 * w]);
            let first = g4n_run(&gpu, cfg, &sr, mx, &q).out;
            df2b_bits(&format!("{} N=4 mx={mx} session rows vs N=1", cfg.name), &first[mx * w..(mx + 3) * w], &solo[..3 * w]);
            for rep in 1..3 {
                let again = g4n_run(&gpu, cfg, &sr, mx, &q).out;
                df2b_bits(&format!("{} N=4 mx={mx} repeat {rep}", cfg.name), &again, &first);
            }
            println!("G4N_ROWINV {} mx={mx} rows=3 n1_vs_n4=bitwise repeats=3 same=1", cfg.name);
        }
    }
    println!("*** PASS *** gemma4_sdp_nsess_rowinv");
}

// ---------------------------------------------------------------------------
// Gemma 4 batched speculative path kernels (element_wise_int4.cpp): ragged
// N-session paged K/V write, Q8_0 scaled row gathers (AOS and SOA), strided
// f32 row gather, and their `_items` work-item queries.
// ---------------------------------------------------------------------------

fn k2_lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

fn k2_unit(s: &mut u64) -> f32 {
    (k2_lcg(s) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn k2_up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).unwrap();
    d.copy_from_host(v).unwrap();
    d
}

fn k2_down<T: Copy + Default>(gpu: &GpuDevice, d: &laiath_kernels::gpu::DeviceBuffer<T>, n: usize) -> Vec<T> {
    gpu.sync();
    let mut v = vec![T::default(); n];
    d.copy_to_host(&mut v).unwrap();
    v
}

/// Deterministic permutation block table of `n` blocks.
fn k2_block_table(n: usize, seed: u64) -> Vec<i32> {
    let mut v: Vec<i32> = (0..n as i32).collect();
    let mut s = seed | 1;
    for i in (1..n).rev() {
        let j = k2_lcg(&mut s) as usize % (i + 1);
        v.swap(i, j);
    }
    v
}

/// Runs the ragged write (or the pre-ragged entry when `old` is set) on fresh sentinel pools and returns
/// the K and V pool bytes per session.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn k2_run_kvw(
    gpu: &GpuDevice, sess: &[(usize, usize)], bts: &[Vec<i32>], m_valid: Option<&[u64]>, skip: Option<&[u64]>,
    page: usize, kvs: usize, mx: usize, ks: &[f32], vs: &[f32], old: bool,
) -> (Vec<Vec<u16>>, Vec<Vec<u16>>) {
    use laiath_kernels::elementwise_q4_0 as ew;
    let fill = 0x7E57u16;
    let kps: Vec<_> = sess.iter().map(|&(_, nb)| k2_up(gpu, &vec![fill; nb * page * kvs])).collect();
    let vps: Vec<_> = sess.iter().map(|&(_, nb)| k2_up(gpu, &vec![fill; nb * page * kvs])).collect();
    let btd: Vec<_> = bts.iter().map(|b| k2_up(gpu, b)).collect();
    let ka = k2_up(gpu, &kps.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let va = k2_up(gpu, &vps.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let ba = k2_up(gpu, &btd.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let pa = k2_up(gpu, &sess.iter().map(|s| s.0 as u64).collect::<Vec<_>>());
    let na = k2_up(gpu, &sess.iter().map(|s| s.1 as u64).collect::<Vec<_>>());
    let mv = m_valid.map(|v| k2_up(gpu, v));
    let sk = skip.map(|v| k2_up(gpu, v));
    let dks = k2_up(gpu, ks);
    let dvs = k2_up(gpu, vs);
    let n = sess.len() as i32;
    let rc = unsafe {
        if old {
            ew::laiath_kv_write_pos_bf16_paged_m_nsess(ka.as_ptr(), va.as_ptr(), ba.as_ptr(), pa.as_ptr(), na.as_ptr(),
                n, page as i32, kvs as i32, mx as i32, dks.as_ptr(), dvs.as_ptr())
        } else {
            ew::laiath_kv_write_pos_bf16_paged_m_nsess_ragged(ka.as_ptr(), va.as_ptr(), ba.as_ptr(), pa.as_ptr(), na.as_ptr(),
                mv.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()), sk.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()),
                n, page as i32, kvs as i32, mx as i32, dks.as_ptr(), dvs.as_ptr())
        }
    };
    assert_eq!(rc, 0, "kv write rc");
    let k = sess.iter().enumerate().map(|(i, &(_, nb))| k2_down(gpu, &kps[i], nb * page * kvs)).collect();
    let v = sess.iter().enumerate().map(|(i, &(_, nb))| k2_down(gpu, &vps[i], nb * page * kvs)).collect();
    (k, v)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_g4_kv_write_nsess_ragged_vs_host() {
    let gpu = GpuDevice::init().expect("GPU init");
    let page = 16usize;
    let mut seed = 0x2026_1228_0b02_0001u64;
    let mut cases = 0usize;
    // kv_stride: Gemma 4 SWA (8 x 256), full (2 x 512) and a lane tail (not a multiple of 256).
    for &kvs in &[2048usize, 1024, 520] {
        for &n in &[1usize, 2, 4] {
            for &mx in &[1usize, 3] {
                // Positions near page edges so rows of one session cross a page; block counts leave room.
                let sess: Vec<(usize, usize)> = (0..n).map(|i| (page * (2 + i) - 1 - (i % 2), 6 + i)).collect();
                let bts: Vec<Vec<i32>> = sess.iter().enumerate().map(|(i, &(_, nb))| k2_block_table(nb, 77 + i as u64 + n as u64)).collect();
                let m_valid: Vec<u64> = (0..n).map(|i| 1 + ((i + mx) % mx) as u64).collect();
                let skip: Vec<u64> = (0..n).map(|i| (i % 2) as u64).collect();
                let ks: Vec<f32> = (0..n * mx * kvs).map(|_| k2_unit(&mut seed) * 4.0).collect();
                let vs: Vec<f32> = (0..n * mx * kvs).map(|_| k2_unit(&mut seed) * 4.0).collect();
                let (gk, gv) = k2_run_kvw(&gpu, &sess, &bts, Some(&m_valid), Some(&skip), page, kvs, mx, &ks, &vs, false);
                // Host reference: sentinel pools, then each valid, non-skipped row as bf16 RNE.
                for (s, &(pos, nb)) in sess.iter().enumerate() {
                    let mut rk = vec![0x7E57u16; nb * page * kvs];
                    let mut rv = rk.clone();
                    for j in 0..mx {
                        if j as u64 >= m_valid[s] || (j == 0 && skip[s] != 0) { continue; }
                        let p = pos + j;
                        let row = bts[s][p / page] as usize * page + p % page;
                        for c in 0..kvs {
                            rk[row * kvs + c] = half::bf16::from_f32(ks[(s * mx + j) * kvs + c]).to_bits();
                            rv[row * kvs + c] = half::bf16::from_f32(vs[(s * mx + j) * kvs + c]).to_bits();
                        }
                    }
                    let dk = gk[s].iter().zip(&rk).filter(|(a, b)| a != b).count();
                    let dv = gv[s].iter().zip(&rv).filter(|(a, b)| a != b).count();
                    assert_eq!(dk + dv, 0, "ragged write != host reference kvs={kvs} n={n} mx={mx} s={s} (K {dk}, V {dv} u16 differ)");
                }
                // Repeat run: identical bytes (R2R within the process).
                let (gk2, gv2) = k2_run_kvw(&gpu, &sess, &bts, Some(&m_valid), Some(&skip), page, kvs, mx, &ks, &vs, false);
                assert!(gk2 == gk && gv2 == gv, "ragged write repeat differs kvs={kvs} n={n} mx={mx}");
                // Null arrays == pre-ragged entry == explicit all-valid / no-skip arrays.
                let (ok, ov) = k2_run_kvw(&gpu, &sess, &bts, None, None, page, kvs, mx, &ks, &vs, true);
                let (nk, nv) = k2_run_kvw(&gpu, &sess, &bts, None, None, page, kvs, mx, &ks, &vs, false);
                let full = vec![mx as u64; n];
                let zero = vec![0u64; n];
                let (fk, fv) = k2_run_kvw(&gpu, &sess, &bts, Some(&full), Some(&zero), page, kvs, mx, &ks, &vs, false);
                assert!(nk == ok && nv == ov, "null-array ragged call != pre-ragged entry kvs={kvs} n={n} mx={mx}");
                assert!(fk == ok && fv == ov, "all-valid ragged call != pre-ragged entry kvs={kvs} n={n} mx={mx}");
                cases += 1;
            }
        }
    }
    // OOB guard kept: a row past the session's block count is skipped, the pool keeps its sentinel.
    let kvs = 520usize;
    let sess = [(page * 2 - 2, 2usize)];
    let bts = vec![k2_block_table(2, 5)];
    let ks: Vec<f32> = (0..3 * kvs).map(|_| k2_unit(&mut seed)).collect();
    let (gk, _) = k2_run_kvw(&gpu, &sess, &bts, Some(&[3u64][..]), None, page, kvs, 3, &ks, &ks, false);
    let mut rk = vec![0x7E57u16; 2 * page * kvs];
    for j in 0..2 {
        let p = sess[0].0 + j;
        let row = bts[0][p / page] as usize * page + p % page;
        for c in 0..kvs { rk[row * kvs + c] = half::bf16::from_f32(ks[j * kvs + c]).to_bits(); }
    }
    assert!(gk[0] == rk, "OOB row past n_blocks was written");
    println!("G4-K2 kv_write_nsess_ragged: {cases} shapes (kv_stride 2048/1024/520 x N 1,2,4 x Mx 1,3, mixed m_valid/skip_row0, page crossing) == host bf16 reference, repeat identical, null arrays == pre-ragged entry, OOB row skipped");
    println!("*** PASS *** test_g4_kv_write_nsess_ragged_vs_host");
}

/// Random Q8_0 table `[vocab, cols]` as packed AOS blocks; d values cover normal, subnormal and negative f16.
fn k2_q8_table(vocab: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let nb = cols / 32;
    let mut t = vec![0u8; vocab * nb * 34];
    for b in 0..vocab * nb {
        let d = match k2_lcg(seed) % 8 {
            0 => half::f16::from_bits((k2_lcg(seed) % 0x3ff) as u16 + 1), // subnormal
            1 => half::f16::from_f32(-(k2_unit(seed).abs() * 0.05 + 1e-4)),
            _ => half::f16::from_f32(k2_unit(seed) * 0.03),
        };
        t[b * 34..b * 34 + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        for i in 0..32 {
            t[b * 34 + 2 + i] = match i { 0 => 0x80, 1 => 0x7f, 2 => 0, _ => k2_lcg(seed) as u8 };
        }
    }
    t
}

/// Host reference of the Q8_0 row: `utils.rs` `embed_lookup` / `dequant_q8_0_row_host` (f64 q*d, cast to
/// f32), then `*= scale` in f32.
fn k2_q8_row_host(table: &[u8], id: usize, cols: usize, scale: f32) -> Vec<f32> {
    let nb = cols / 32;
    let mut out = vec![0f32; cols];
    for b in 0..nb {
        let blk = &table[(id * nb + b) * 34..(id * nb + b + 1) * 34];
        let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f64();
        for i in 0..32 {
            let q = blk[2 + i] as i8;
            out[b * 32 + i] = (q as f64 * d) as f32;
        }
    }
    for x in out.iter_mut() { *x *= scale; }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_g4_gather_rows_q8_0_scaled_and_gather_rows_f32_strided_vs_host() {
    use laiath_kernels::dequant_q4_0 as dq;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x2026_1228_0b02_0002u64;
    let vocab = 1200usize;
    let mut cases = 0usize;
    // cols: draft MtpTied width 1024 (scale 32) and the target hidden 2816 (scale sqrt(2816), inexact).
    for &cols in &[1024usize, 2816] {
        let table = k2_q8_table(vocab, cols, &mut seed);
        // SOA split (weights.rs split_q8_to_soa): f16 scales then i8 values, block order.
        let nb_all = vocab * cols / 32;
        let mut sc = Vec::with_capacity(nb_all * 2);
        let mut qs = Vec::with_capacity(nb_all * 32);
        for b in 0..nb_all {
            sc.extend_from_slice(&table[b * 34..b * 34 + 2]);
            qs.extend_from_slice(&table[b * 34 + 2..b * 34 + 34]);
        }
        let dt = k2_up(&gpu, &table);
        let dsc = k2_up(&gpu, &sc);
        let dqs = k2_up(&gpu, &qs);
        let scale = (cols as f32).sqrt();
        let n_rows = 64usize;
        let mut ids: Vec<i32> = (0..n_rows).map(|_| (k2_lcg(&mut seed) % vocab as u64) as i32).collect();
        ids[0] = 0;
        ids[1] = vocab as i32 - 1;
        ids[2] = ids[3];
        let dids = k2_up(&gpu, &ids);
        // Placement into a concat row [pad 8 | gathered cols | rest]: dst_ld = 2*cols + 16, dst_col0 = 8.
        for &(dst_ld, col0) in &[(cols, 0usize), (2 * cols + 16, 8)] {
            for soa in [false, true] {
                let sentinel = f32::from_bits(0x7f7f_1234);
                let dd = k2_up(&gpu, &vec![sentinel; n_rows * dst_ld]);
                let rc = unsafe {
                    if soa {
                        dq::laiath_gather_rows_q8_0_soa_scaled_f32(dsc.as_ptr(), dqs.as_ptr(), dids.as_ptr(), n_rows as i32,
                            cols as i32, vocab as i32, scale, dd.as_mut_ptr(), dst_ld as i32, col0 as i32)
                    } else {
                        dq::laiath_gather_rows_q8_0_scaled_f32(dt.as_ptr(), dids.as_ptr(), n_rows as i32, cols as i32,
                            vocab as i32, scale, dd.as_mut_ptr(), dst_ld as i32, col0 as i32)
                    }
                };
                assert_eq!(rc, 0);
                let got = k2_down(&gpu, &dd, n_rows * dst_ld);
                let mut bad = 0usize;
                for r in 0..n_rows {
                    let want = k2_q8_row_host(&table, ids[r] as usize, cols, scale);
                    let row = &got[r * dst_ld..(r + 1) * dst_ld];
                    bad += row[col0..col0 + cols].iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let outside = row[..col0].iter().chain(&row[col0 + cols..]).filter(|x| x.to_bits() != sentinel.to_bits()).count();
                    assert_eq!(outside, 0, "write outside [col0, col0+cols) cols={cols} soa={soa} r={r}");
                }
                assert_eq!(bad, 0, "q8_0 gather != host dequant*scale cols={cols} soa={soa} dst_ld={dst_ld}: {bad} differ");
                cases += 1;
            }
        }
        // Out-of-table id -> NaN row (no read past the table).
        let oob = k2_up(&gpu, &[vocab as i32, -1]);
        let dd = k2_up(&gpu, &vec![0f32; 2 * cols]);
        assert_eq!(unsafe { dq::laiath_gather_rows_q8_0_scaled_f32(dt.as_ptr(), oob.as_ptr(), 2, cols as i32, vocab as i32,
            scale, dd.as_mut_ptr(), cols as i32, 0) }, 0);
        assert!(k2_down(&gpu, &dd, 2 * cols).iter().all(|x| x.is_nan()), "out-of-table id must write NaN");
    }
    // Bad args: cols % 32, dst_ld too small.
    let d = gpu.alloc::<f32>(64).unwrap();
    let ids = k2_up(&gpu, &[0i32]);
    let t = k2_up(&gpu, &vec![0u8; 68]);
    unsafe {
        assert_eq!(dq::laiath_gather_rows_q8_0_scaled_f32(t.as_ptr(), ids.as_ptr(), 1, 48, 1, 1.0, d.as_mut_ptr(), 48, 0), -4);
        assert_eq!(dq::laiath_gather_rows_q8_0_scaled_f32(t.as_ptr(), ids.as_ptr(), 1, 64, 1, 1.0, d.as_mut_ptr(), 63, 0), -4);
    }
    println!("G4-K2 gather_rows_q8_0_scaled: {cases} cases (cols 1024/2816 x AOS/SOA x dense/strided placement, 64 ids) byte-equal to host dequant*scale; OOB id -> NaN; bad args -4");
    // The f32 gather runs in the same test: two GPU tests in parallel threads share one global queue and the
    // first GpuDevice drop tears it down under the other (this file's header asks for --test-threads=1).
    k2_check_gather_rows_f32_strided(&gpu);
    println!("*** PASS *** test_g4_gather_rows_q8_0_scaled_and_gather_rows_f32_strided_vs_host");
}

fn k2_check_gather_rows_f32_strided(gpu: &GpuDevice) {
    use laiath_kernels::dequant_q4_0 as dq;
    let mut seed = 0x2026_1228_0b02_0003u64;
    let mut cases = 0usize;
    for &(cols, src_ld, n_src) in &[(2816usize, 2816usize, 5usize), (300, 520, 9)] {
        let src: Vec<f32> = (0..n_src * src_ld).map(|_| k2_unit(&mut seed) * 7.0).collect();
        let dsrc = k2_up(gpu, &src);
        for indexed in [false, true] {
            let n_rows = if indexed { 7 } else { n_src };
            let idx: Vec<i32> = (0..n_rows).map(|r| ((r * 3 + 1) % n_src) as i32).collect();
            let didx = k2_up(gpu, &idx);
            for &(dst_ld, col0) in &[(cols, 0usize), (2 * cols + 4, cols + 4)] {
                let sentinel = f32::from_bits(0x7f7f_4321);
                let dd = k2_up(gpu, &vec![sentinel; n_rows * dst_ld]);
                let rc = unsafe {
                    dq::laiath_gather_rows_f32_strided(dsrc.as_ptr(), src_ld as i32,
                        if indexed { didx.as_ptr() } else { std::ptr::null() }, n_rows as i32, cols as i32,
                        dd.as_mut_ptr(), dst_ld as i32, col0 as i32)
                };
                assert_eq!(rc, 0);
                let got = k2_down(gpu, &dd, n_rows * dst_ld);
                for r in 0..n_rows {
                    let sr = if indexed { idx[r] as usize } else { r };
                    let row = &got[r * dst_ld..(r + 1) * dst_ld];
                    assert!(row[col0..col0 + cols].iter().zip(&src[sr * src_ld..sr * src_ld + cols]).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "f32 gather row {r} != src row {sr} (cols={cols} indexed={indexed})");
                    assert!(row[..col0].iter().chain(&row[col0 + cols..]).all(|x| x.to_bits() == sentinel.to_bits()),
                        "f32 gather wrote outside its columns (cols={cols} indexed={indexed} r={r})");
                }
                cases += 1;
            }
        }
    }
    println!("G4-K2 gather_rows_f32_strided: {cases} cases (identity/indexed x dense/strided placement, src_ld > cols) bitwise copy, columns outside untouched");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn k2_items_scaling() {
    use laiath_kernels::dequant_q4_0 as dq;
    use laiath_kernels::elementwise_q4_0 as ew;
    // Host queries only; non-null dummy pointers (never dereferenced by `_items`).
    let p64 = 8usize as *const u64;
    let pf = 8usize as *const f32;
    let pi = 8usize as *const i32;
    let pu = 8usize as *const u8;
    let pd = 8usize as *mut f32;
    let kvw = |n: i32, mx: i32, kvs: i32| unsafe {
        ew::laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(p64, p64, p64, p64, p64, std::ptr::null(), std::ptr::null(),
            n, 16, kvs, mx, pf, pf)
    };
    for &kvs in &[2048i32, 1024, 520] {
        let lanes = ((kvs as i64 + 255) / 256) * 256;
        for &mx in &[1i32, 2, 3] {
            let g1 = kvw(1, mx, kvs);
            assert_eq!(g1, mx as i64 * 2 * lanes, "kv write gi(N=1) kvs={kvs} mx={mx}");
            for &n in &[2i32, 4, 8] {
                assert_eq!(kvw(n, mx, kvs), n as i64 * g1, "kv write gi(N) != N*gi(1) kvs={kvs} mx={mx} n={n}");
            }
        }
        assert!(kvw(4, 3, kvs) > kvw(4, 2, kvs) && kvw(4, 2, kvs) > kvw(4, 1, kvs), "kv write gi must grow with Mx");
    }
    assert_eq!(kvw(0, 3, 1024), 0, "no launch at N=0");
    assert_eq!(unsafe { ew::laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(p64, p64, p64, p64, p64, std::ptr::null(),
        std::ptr::null(), 2, 0, 1024, 3, pf, pf) }, -2, "bad page_size");
    for &cols in &[1024i32, 2816] {
        let q8 = |n: i32| unsafe { dq::laiath_gather_rows_q8_0_scaled_f32_items(pu, pi, n, cols, 10, 1.0, pd, cols, 0) };
        let q8s = |n: i32| unsafe { dq::laiath_gather_rows_q8_0_soa_scaled_f32_items(pu, pu, pi, n, cols, 10, 1.0, pd, cols, 0) };
        let f32g = |n: i32| unsafe { dq::laiath_gather_rows_f32_strided_items(pf, cols, std::ptr::null(), n, cols, pd, cols, 0) };
        assert_eq!(q8(1), cols as i64, "q8 gather gi(1) = cols (cols/32 groups of 32)");
        assert_eq!(q8s(1), cols as i64);
        assert_eq!(f32g(1), ((cols as i64 + 255) / 256) * 256);
        for &n in &[2i32, 8, 64] {
            assert_eq!(q8(n), n as i64 * q8(1), "q8 gather gi(n) != n*gi(1)");
            assert_eq!(q8s(n), n as i64 * q8s(1), "q8 soa gather gi(n) != n*gi(1)");
            assert_eq!(f32g(n), n as i64 * f32g(1), "f32 gather gi(n) != n*gi(1)");
        }
        assert_eq!(q8(0), 0);
        assert_eq!(unsafe { dq::laiath_gather_rows_q8_0_scaled_f32_items(pu, pi, 2, cols + 1, 10, 1.0, pd, cols + 1, 0) }, -4);
    }
    println!("G4-K2 items: kv write gi = N*Mx*2*roundup(kv_stride,256) (N-linear, grows with Mx); gathers gi linear in n_rows; no-op 0, bad args negative");
    println!("*** PASS *** k2_items_scaling");
}

// ==========================================================================
// m-grid Q8_0 SOA AOS-parity matvec for the Gemma 4 batched verify / draft dense
// route (`laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m`) and the bf16in_m entry
// above m = 32 (more work-groups, tile 32). Shapes read from the box GGUFs
// (gemma-4-26B-A4B-it UD-Q4_K_M and the published gemma4-assistant draft):
// every dense and LM-head tensor is Q8_0; (nrows, ncols) below.
// ==========================================================================
mod k3_q8_0_mgrid {
    use laiath_kernels::dequant as dq;
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    /// Target: attn q (swa / full), k (swa / full), v, o (swa / full), dense gate/up, down, tied head.
    pub const TARGET: [(usize, usize); 9] = [
        (4096, 2816), (8192, 2816), (2048, 2816), (1024, 2816), (2816, 4096), (2816, 8192),
        (2112, 2816), (2816, 2112), (262144, 2816),
    ];
    /// Published draft: attn q (swa / full), o (swa / full), gate/up, down, post- and pre-projection, draft head.
    pub const DRAFT: [(usize, usize); 9] = [
        (4096, 1024), (8192, 1024), (1024, 4096), (1024, 8192), (8192, 1024), (1024, 8192),
        (2816, 1024), (1024, 5632), (262144, 1024),
    ];
    pub const MMAX: usize = 64;
    pub const SENT: f32 = -12345.5;

    pub fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    }

    pub struct W {
        pub sc: DeviceBuffer<u16>,
        pub va: DeviceBuffer<i8>,
        pub sc_h: Vec<u16>,
        pub va_h: Vec<i8>,
    }

    /// Q8_0 SOA weights big enough for every shape (prefix views): fp16 scales, int8 values.
    pub fn weights(gpu: &GpuDevice, elems: usize, seed: u64) -> W {
        let mut s = seed;
        let sc: Vec<u16> = (0..elems / 32)
            .map(|_| half::f16::from_f32(0.002 + ((lcg(&mut s) >> 40) as f32 / 16777216.0) * 0.01).to_bits())
            .collect();
        let va: Vec<i8> = (0..elems).map(|_| (lcg(&mut s) >> 56) as u8 as i8).collect();
        let w = W { sc: gpu.alloc::<u16>(sc.len()).unwrap(), va: gpu.alloc::<i8>(va.len()).unwrap(), sc_h: sc, va_h: va };
        w.sc.copy_from_host(&w.sc_h).unwrap();
        w.va.copy_from_host(&w.va_h).unwrap();
        w
    }

    pub fn dn(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
        let mut h = vec![0f32; b.len()];
        b.copy_to_host(&mut h).unwrap();
        h.truncate(n);
        h
    }

    pub fn ndiff(a: &[f32], b: &[f32]) -> usize {
        a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
    }

    pub fn gemma4_dev() -> GpuDevice {
        let gpu = GpuDevice::init().expect("GPU init");
        println!("Device: {}", gpu.device_name());
        gpu
    }

    pub fn mgrid(w: &W, x: *const f32, o: *mut f32, nr: usize, nc: usize, m: usize) -> i32 {
        unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(w.sc.as_ptr() as *const u8,
                w.va.as_ptr() as *const u8, x, o, nr as i32, nc as i32, m as i32)
        }
    }

    pub fn m1(w: &W, x: *const f32, o: *mut f32, nr: usize, nc: usize) -> i32 {
        unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(w.sc.as_ptr() as *const u8,
                w.va.as_ptr() as *const u8, x, o, nr as i32, nc as i32)
        }
    }

    pub fn bf16m(w: &W, x: *const u16, o: *mut f32, nr: usize, nc: usize, m: usize) -> i32 {
        unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(w.sc.as_ptr() as *const u8,
                w.va.as_ptr() as *const u8, x, o, nr as i32, nc as i32, m as i32)
        }
    }
}

/// U1 (WP-K3): `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m` at m {1, 2, 3, 12, 32, 64} is bit-equal per row
/// to m calls of the m=1 entry `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd`, at every Gemma 4 target and
/// published-draft dense / LM-head shape, for both Q8_0 SOA owners (a second copy of the same bytes at another
/// allocation and offset stands for the `(scales, values)` tuple view); one NaN row stays isolated; rows >= m untouched;
/// a repeat launch is bit-equal (R2R inside the test).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="gemma4", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn aosparity_m_gemma4_rows_bitident() {
    use k3_q8_0_mgrid::*;
    use laiath_kernels::dequant as dq;
    let gpu = gemma4_dev();
    let max_w = TARGET.iter().chain(DRAFT.iter()).map(|(r, c)| r * c).max().unwrap();
    let max_nr = 262_144usize;
    let max_nc = 8192usize;
    let wa = weights(&gpu, max_w, 0x6e3a_0003_0000_0001);
    let mut s = 0x6e3a_0003_00ff_0002u64;
    let nan_row = 5usize;
    let xs: Vec<f32> = (0..MMAX * max_nc).map(|_| ((lcg(&mut s) >> 40) as f32 / 16777216.0 - 0.5) * 4.0).collect();
    let rf = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let out = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let out2 = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let mut cases = 0usize;
    for (set, shapes) in [("target", &TARGET), ("draft", &DRAFT)] {
        for &(nr, nc) in shapes.iter() {
            // Input rows packed at the shape's ncols stride; one NaN in row nan_row.
            let mut x: Vec<f32> = xs[..MMAX * nc].to_vec();
            x[nan_row * nc + 7] = f32::NAN;
            let dx = gpu.alloc::<f32>(x.len()).unwrap();
            dx.copy_from_host(&x).unwrap();
            // Second owner of the same bytes (tuple view): a copy 64 values / 2 scales further into its buffers.
            let wb = if nr * nc <= 64 * 1024 * 1024 {
                let bsc = gpu.alloc::<u16>(nr * nc / 32 + 2).unwrap();
                let bva = gpu.alloc::<i8>(nr * nc + 64).unwrap();
                let mut sc2 = vec![0u16; 2];
                sc2.extend_from_slice(&wa.sc_h[..nr * nc / 32]);
                let mut va2 = vec![0i8; 64];
                va2.extend_from_slice(&wa.va_h[..nr * nc]);
                bsc.copy_from_host(&sc2).unwrap();
                bva.copy_from_host(&va2).unwrap();
                Some((bsc, bva))
            } else {
                None
            };
            // Reference: MMAX calls of the m=1 entry, one per row.
            for j in 0..MMAX {
                let rc = m1(&wa, unsafe { dx.as_ptr().add(j * nc) }, unsafe { rf.as_mut_ptr().add(j * nr) }, nr, nc);
                assert_eq!(rc, 0, "{set} {nr}x{nc}: m=1 entry rc row {j}");
            }
            gpu.sync();
            let href = dn(&rf, MMAX * nr);
            for m in [1usize, 2, 3, 12, 32, 64] {
                out.copy_from_host(&vec![SENT; MMAX * max_nr]).unwrap();
                assert_eq!(mgrid(&wa, dx.as_ptr(), out.as_mut_ptr(), nr, nc, m), 0, "{set} {nr}x{nc} m={m}: m-grid refused");
                gpu.sync();
                let h = dn(&out, MMAX * nr);
                let nd = ndiff(&h[..m * nr], &href[..m * nr]);
                assert_eq!(nd, 0, "{set} {nr}x{nc} m={m}: {nd} values differ bitwise from the m=1 entry");
                assert!(h[m * nr..].iter().all(|v| v.to_bits() == SENT.to_bits()), "{set} {nr}x{nc} m={m}: rows >= m written");
                for r in 0..m {
                    let nn = h[r * nr..(r + 1) * nr].iter().filter(|v| v.is_nan()).count();
                    if r == nan_row { assert_eq!(nn, nr, "{set} {nr}x{nc} m={m}: NaN row not NaN"); }
                    else { assert_eq!(nn, 0, "{set} {nr}x{nc} m={m} row {r}: NaN leaked"); }
                }
                if let Some((bsc, bva)) = &wb {
                    out2.copy_from_host(&vec![SENT; MMAX * max_nr]).unwrap();
                    let rc = unsafe {
                        dq::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m((bsc.as_ptr() as *const u8).add(4),
                            (bva.as_ptr() as *const u8).add(64), dx.as_ptr(), out2.as_mut_ptr(), nr as i32, nc as i32, m as i32)
                    };
                    assert_eq!(rc, 0, "{set} {nr}x{nc} m={m}: tuple view refused");
                    gpu.sync();
                    let h2 = dn(&out2, MMAX * nr);
                    let nd2 = ndiff(&h2[..m * nr], &href[..m * nr]);
                    assert_eq!(nd2, 0, "{set} {nr}x{nc} m={m}: tuple view {nd2} values differ bitwise");
                }
                if m == MMAX {
                    assert_eq!(mgrid(&wa, dx.as_ptr(), out2.as_mut_ptr(), nr, nc, m), 0);
                    gpu.sync();
                    let nd3 = ndiff(&dn(&out2, m * nr), &h[..m * nr]);
                    assert_eq!(nd3, 0, "{set} {nr}x{nc}: repeat launch differs in {nd3} values (R2R)");
                }
                cases += 1;
            }
            println!("K3-U1 {set} nrows={nr} ncols={nc} tile={}: m-grid rows bitwise == m=1 entry at m 1,2,3,12,32,64{}",
                dq::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(nr as i32),
                if wb.is_some() { " (both owners)" } else { " (one owner: head size)" });
        }
    }
    // Refusals (no launch): m 0, ncols not a multiple of 32.
    assert_eq!(mgrid(&wa, std::ptr::null(), std::ptr::null_mut(), 64, 2816, 0), -4, "m=0");
    assert_eq!(mgrid(&wa, std::ptr::null(), std::ptr::null_mut(), 64, 100, 2), -4, "ncols=100");
    println!("K3-U1 {cases} (shape, m) cases bitwise == m=1 entry; refusals -4");
    println!("*** PASS *** aosparity_m_gemma4_rows_bitident");
}

/// `laiath_q8_0_soa_f32in_m_verify_gemv` (the Gemma 4 dense Q8_0 m-row verify GEMV, also run at m = 1 by the
/// unbatched decode): at every Gemma 4 target dense / LM-head shape and m {1, 2, 3, 12, 13, 64}, each row is bit-equal
/// to the same kernel at m = 1 on that row alone (row invariance), within 1e-4 of the row's max magnitude of the
/// aosparity m=1 entry (`laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd`), one NaN row stays isolated, rows >= m
/// are untouched and a repeat launch is bit-equal (R2R); refused shapes return -4.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="gemma4", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q8_0_f32in_m_verify_gemv_rows() {
    use k3_q8_0_mgrid::*;
    use laiath_kernels::dequant as dq;
    let gpu = gemma4_dev();
    let max_w = TARGET.iter().map(|(r, c)| r * c).max().unwrap();
    let max_nr = TARGET.iter().map(|s| s.0).max().unwrap();
    let max_nc = TARGET.iter().map(|s| s.1).max().unwrap();
    let w = weights(&gpu, max_w, 0x6e3a_0004_0000_0001);
    let mut s = 0x6e3a_0004_00ff_0002u64;
    let nan_row = 5usize;
    let xs: Vec<f32> = (0..MMAX * max_nc).map(|_| ((lcg(&mut s) >> 40) as f32 / 16777216.0 - 0.5) * 4.0).collect();
    let gemv = |x: *const f32, o: *mut f32, nr: usize, nc: usize, m: usize| unsafe {
        dq::laiath_q8_0_soa_f32in_m_verify_gemv(w.sc.as_ptr() as *const u8, w.va.as_ptr() as *const u8,
            x, o, nr as i32, nc as i32, m as i32)
    };
    let self1 = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let aos1 = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let out = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let out2 = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let mut cases = 0usize;
    for &(nr, nc) in TARGET.iter() {
        let mut x: Vec<f32> = xs[..MMAX * nc].to_vec();
        x[nan_row * nc + 7] = f32::NAN;
        let dx = gpu.alloc::<f32>(x.len()).unwrap();
        dx.copy_from_host(&x).unwrap();
        // References: the kernel itself at m = 1 per row, and the aosparity m = 1 entry per row.
        for j in 0..MMAX {
            let xp = unsafe { dx.as_ptr().add(j * nc) };
            assert_eq!(gemv(xp, unsafe { self1.as_mut_ptr().add(j * nr) }, nr, nc, 1), 0, "{nr}x{nc}: m=1 row {j}");
            assert_eq!(m1(&w, xp, unsafe { aos1.as_mut_ptr().add(j * nr) }, nr, nc), 0, "{nr}x{nc}: aos m=1 row {j}");
        }
        gpu.sync();
        let hself = dn(&self1, MMAX * nr);
        let haos = dn(&aos1, MMAX * nr);
        let mut worst = 0f32;
        for r in (0..MMAX).filter(|&r| r != nan_row) {
            let row_s = &hself[r * nr..(r + 1) * nr];
            let row_a = &haos[r * nr..(r + 1) * nr];
            let amax = row_a.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
            let d = row_s.iter().zip(row_a).fold(0f32, |a, (p, q)| a.max((p - q).abs())) / amax;
            assert!(d.is_finite() && d <= 1e-4, "{nr}x{nc} row {r}: rel diff {d:e} vs the aosparity m=1 entry");
            worst = worst.max(d);
        }
        for m in [1usize, 2, 3, 12, 13, 64] {
            out.copy_from_host(&vec![SENT; MMAX * max_nr]).unwrap();
            assert_eq!(gemv(dx.as_ptr(), out.as_mut_ptr(), nr, nc, m), 0, "{nr}x{nc} m={m}: refused");
            gpu.sync();
            let h = dn(&out, MMAX * nr);
            let nd = ndiff(&h[..m * nr], &hself[..m * nr]);
            assert_eq!(nd, 0, "{nr}x{nc} m={m}: {nd} values differ bitwise from the same kernel at m=1");
            assert!(h[m * nr..].iter().all(|v| v.to_bits() == SENT.to_bits()), "{nr}x{nc} m={m}: rows >= m written");
            for r in 0..m {
                let nn = h[r * nr..(r + 1) * nr].iter().filter(|v| v.is_nan()).count();
                if r == nan_row { assert_eq!(nn, nr, "{nr}x{nc} m={m}: NaN row not NaN"); }
                else { assert_eq!(nn, 0, "{nr}x{nc} m={m} row {r}: NaN leaked"); }
            }
            if m == 12 || m == MMAX {
                assert_eq!(gemv(dx.as_ptr(), out2.as_mut_ptr(), nr, nc, m), 0);
                gpu.sync();
                let nd3 = ndiff(&dn(&out2, m * nr), &h[..m * nr]);
                assert_eq!(nd3, 0, "{nr}x{nc} m={m}: repeat launch differs in {nd3} values (R2R)");
            }
            cases += 1;
        }
        println!("KO-Q8M {nr}x{nc}: rows bitwise == m=1 at m 1,2,3,12,13,64; max rel diff vs aosparity m=1 {worst:.3e}");
    }
    assert_eq!(gemv(std::ptr::null(), std::ptr::null_mut(), 64, 2816, 0), -4, "m=0");
    assert_eq!(gemv(std::ptr::null(), std::ptr::null_mut(), 64, 100, 2), -4, "ncols=100");
    assert_eq!(gemv(std::ptr::null(), std::ptr::null_mut(), 63, 2816, 2), -4, "odd nrows");
    println!("KO-Q8M {cases} (shape, m) cases; refusals -4");
    println!("*** PASS *** q8_0_f32in_m_verify_gemv_rows");
}

/// U2 (WP-K3): `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` at m {16, 32, 33, 48, 64}: every row is bit-equal to
/// the same row of <= 15-row leaf launches (two different leaf splits), at the published-draft shapes the draft
/// route sends through it; rows >= m untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="gemma4", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q8_0_bf16in_m_above32() {
    use k3_q8_0_mgrid::*;
    let gpu = gemma4_dev();
    let shapes = [(1024usize, 5632usize), (4096, 1024), (8192, 1024), (1024, 8192), (2816, 1024), (262144, 1024),
                  (2048, 2816), (2816, 4096)];
    let max_w = shapes.iter().map(|(r, c)| r * c).max().unwrap();
    let max_nr = shapes.iter().map(|s| s.0).max().unwrap();
    let w = weights(&gpu, max_w, 0x6e3a_0003_0b16_0001);
    let mut s = 0x6e3a_0003_0b16_0002u64;
    let a = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let a2 = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    let b = gpu.alloc::<f32>(MMAX * max_nr).unwrap();
    for &(nr, nc) in &shapes {
        let x: Vec<u16> = (0..MMAX * nc)
            .map(|_| half::bf16::from_f32(((lcg(&mut s) >> 40) as f32 / 16777216.0 - 0.5) * 4.0).to_bits())
            .collect();
        let dx = gpu.alloc::<u16>(x.len()).unwrap();
        dx.copy_from_host(&x).unwrap();
        // Leaf split 1: 8 x 8 rows (M_MAX 8). Leaf split 2: 15,15,15,15,4 (M_MAX 15 and 4).
        for (dst, split) in [(&a, vec![8usize; 8]), (&a2, vec![15, 15, 15, 15, 4])] {
            let mut r0 = 0usize;
            for mm in split {
                let rc = bf16m(&w, unsafe { dx.as_ptr().add(r0 * nc) }, unsafe { dst.as_mut_ptr().add(r0 * nr) }, nr, nc, mm);
                assert_eq!(rc, 0, "{nr}x{nc}: leaf ({r0},{mm})");
                r0 += mm;
            }
        }
        gpu.sync();
        let (ha, ha2) = (dn(&a, MMAX * nr), dn(&a2, MMAX * nr));
        assert_eq!(ndiff(&ha, &ha2), 0, "{nr}x{nc}: the two leaf splits disagree");
        for m in [16usize, 32, 33, 48, 64] {
            b.copy_from_host(&vec![SENT; MMAX * max_nr]).unwrap();
            assert_eq!(bf16m(&w, dx.as_ptr(), b.as_mut_ptr(), nr, nc, m), 0, "{nr}x{nc} m={m}: refused");
            gpu.sync();
            let hb = dn(&b, MMAX * nr);
            let nd = ndiff(&hb[..m * nr], &ha[..m * nr]);
            assert_eq!(nd, 0, "{nr}x{nc} m={m}: {nd} values differ bitwise from the <= 15-row leaves");
            assert!(hb[m * nr..].iter().all(|v| v.to_bits() == SENT.to_bits()), "{nr}x{nc} m={m}: rows >= m written");
            assert!(hb[..m * nr].iter().filter(|v| **v != 0.0).count() > m * nr / 2, "{nr}x{nc} m={m}: output looks dead");
        }
        println!("K3-U2 nrows={nr} ncols={nc}: bf16in_m rows bitwise == <= 15-row leaves at m 16,32,33,48,64");
    }
    println!("*** PASS *** q8_0_bf16in_m_above32");
}

/// U3 (WP-K3, C-ITEMS): the `_items` queries return the global work-items the entries submit:
/// m-grid gi(T) = ceil(T / tile) x gi(1) with gi(1) = nrows at every Gemma 4 shape and T 1..=64; bf16in_m
/// gi(T) = ceil(T / 32) x gi(32) for T {33, 64}, gi(T) = gi(2) for T in 2..=32 (one tile); refusals -1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="gemma4", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn k3_items_scaling() {
    use k3_q8_0_mgrid::*;
    use laiath_kernels::dequant as dq;
    let (n, nf) = (std::ptr::null::<u8>(), std::ptr::null_mut::<f32>());
    let items = |nr: usize, nc: usize, m: usize| unsafe {
        dq::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_items(n, n, std::ptr::null(), nf, nr as i32, nc as i32, m as i32)
    };
    for &(nr, nc) in TARGET.iter().chain(DRAFT.iter()) {
        let tile = dq::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(nr as i32);
        assert!(tile == 4 || tile == 16, "tile {tile}");
        let g1 = items(nr, nc, 1);
        assert_eq!(g1, nr as i64, "{nr}x{nc}: gi(1)");
        for t in 1..=64usize {
            let want = ((t as i64 + tile - 1) / tile) * g1;
            assert_eq!(items(nr, nc, t), want, "{nr}x{nc} T={t}: gi != ceil(T/{tile}) x gi(1)");
        }
        println!("K3-U3 mgrid nrows={nr} ncols={nc} tile={tile}: gi(1)={g1} gi(64)={} = {} x gi(1)", items(nr, nc, 64), 64 / tile);
    }
    assert_eq!(items(64, 2816, 0), -1);
    assert_eq!(items(64, 100, 1), -1);
    let bitems = |nr: usize, nc: usize, m: usize| unsafe {
        dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(n, n, std::ptr::null(), nf, nr as i32, nc as i32, m as i32)
    };
    for &(nr, nc) in DRAFT.iter() {
        let g2 = bitems(nr, nc, 2);
        assert!(g2 > 0, "{nr}x{nc}: bf16in_m gi(2)");
        for t in 2..=32usize {
            assert_eq!(bitems(nr, nc, t), g2, "{nr}x{nc} T={t}: one tile");
        }
        let g32 = bitems(nr, nc, 32);
        for t in [33usize, 48, 64] {
            assert_eq!(bitems(nr, nc, t), ((t as i64 + 31) / 32) * g32, "{nr}x{nc} T={t}: gi != ceil(T/32) x gi(32)");
        }
        assert!(bitems(nr, nc, 1) > 0, "{nr}x{nc}: bf16in_m gi(1)");
        println!("K3-U3 bf16in_m nrows={nr} ncols={nc} tile=32: gi(1)={} gi(32)={g32} gi(33)={} gi(64)={}",
            bitems(nr, nc, 1), bitems(nr, nc, 33), bitems(nr, nc, 64));
    }
    assert_eq!(bitems(64, 1024, 0), -1);
    assert_eq!(bitems(64, 100, 2), -1);
    println!("*** PASS *** k3_items_scaling");
}

// ---------------------------------------------------------------------------------------------------------------
// Gemma 4 grouped MoE at T rows (laiath_moe_bucket_topk_active + the grouped gate+up+GeGLU and down kernels,
// esimd_moe_batched.cpp / element_wise_int4.cpp). Shapes are the Gemma 4 26B-A4B ones: 128 experts, top_k 8,
// hidden 2816, intermediate 704 (Q4_K gate_up 11 blocks per row, Q5_1 / Q8_0 down 22 blocks per row).
// ---------------------------------------------------------------------------------------------------------------

const K4_NE: usize = 128;
const K4_TOPK: usize = 8;
const K4_HID: usize = 2816;
const K4_INTER: usize = 704;
const K4_SENT: u32 = 0x7fc0_d00d;

struct K4Rng(u64);

impl K4Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(n);
        v
    }
    fn halfs(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u8> {
        let mut v = Vec::with_capacity(2 * n);
        for _ in 0..n {
            v.extend_from_slice(&half::f16::from_f32(lo + (hi - lo) * self.unit()).to_bits().to_le_bytes());
        }
        v
    }
}

fn k4_up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).expect("k4 alloc");
    d.copy_from_host(v).expect("k4 h2d");
    d
}

fn k4_d2h<T: Copy + Default>(gpu: &GpuDevice, b: &laiath_kernels::gpu::DeviceBuffer<T>, n: usize) -> Vec<T> {
    gpu.sync();
    let mut v = vec![T::default(); n];
    b.copy_to_host(&mut v).expect("k4 d2h");
    v
}

/// The Gemma 4 expert weights (random bytes in the SOA layouts of the pair kernels).
struct K4Weights {
    gu: [laiath_kernels::gpu::DeviceBuffer<u8>; 4],  // Q4_K fused gate_up: d, dmin, scales, qs
    q51: [laiath_kernels::gpu::DeviceBuffer<u8>; 4], // Q5_1 down: d, m, qh, qs
    q80: [laiath_kernels::gpu::DeviceBuffer<u8>; 2], // Q8_0 down: scales, values
}

fn k4_weights(gpu: &GpuDevice, seed: u64) -> K4Weights {
    let mut rng = K4Rng(seed);
    let gu_blocks = K4_NE * 2 * K4_INTER * (K4_HID / 256);
    let dn_blocks = K4_NE * K4_HID * (K4_INTER / 32);
    let gu = [
        k4_up(gpu, &rng.halfs(gu_blocks, 0.0005, 0.003)),
        k4_up(gpu, &rng.halfs(gu_blocks, 0.0002, 0.002)),
        k4_up(gpu, &rng.bytes(gu_blocks * 12)),
        k4_up(gpu, &rng.bytes(gu_blocks * 128)),
    ];
    let q51 = [
        k4_up(gpu, &rng.halfs(dn_blocks, 0.001, 0.006)),
        k4_up(gpu, &rng.halfs(dn_blocks, -0.05, 0.0)),
        k4_up(gpu, &rng.bytes(dn_blocks * 4)),
        k4_up(gpu, &rng.bytes(dn_blocks * 16)),
    ];
    let q80 = [k4_up(gpu, &rng.halfs(dn_blocks, 0.0005, 0.003)), k4_up(gpu, &rng.bytes(dn_blocks * 32))];
    K4Weights { gu, q51, q80 }
}

/// Top-k expert ids `[t, 8]` (distinct within a token) for the three routings of the WP-K4 ULT:
/// "one" = every token on the same 8 experts (each gets t rows), "distinct" = (37 * (t*8 + j)) mod 128 (spread),
/// "mixed" = half of the picks from 10 hot experts, half uniform (uneven counts, some above one tile).
fn k4_routing(kind: &str, t: usize, seed: u64) -> Vec<i32> {
    let mut rng = K4Rng(seed);
    let mut ids = Vec::with_capacity(t * K4_TOPK);
    for tok in 0..t {
        let mut row: Vec<i32> = Vec::with_capacity(K4_TOPK);
        while row.len() < K4_TOPK {
            let j = row.len();
            let e = match kind {
                "one" => [5i32, 17, 33, 64, 90, 101, 120, 127][j],
                "distinct" => ((37 * (tok * K4_TOPK + j)) % K4_NE) as i32,
                _ => {
                    if rng.unit() < 0.5 { 3 + (rng.next() % 10) as i32 } else { (rng.next() % K4_NE as u64) as i32 }
                }
            };
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

/// Outputs of one bucket call (`laiath_moe_bucket_topk_active`, or the old entry when `active` is false).
struct K4Bucket {
    flat_tokidx: laiath_kernels::gpu::DeviceBuffer<i32>,
    flat_wgt: laiath_kernels::gpu::DeviceBuffer<f32>,
    inv_perm: laiath_kernels::gpu::DeviceBuffer<i32>,
    inv_wgt: laiath_kernels::gpu::DeviceBuffer<f32>,
    offset: laiath_kernels::gpu::DeviceBuffer<i32>,
    counts: laiath_kernels::gpu::DeviceBuffer<i32>,
    eidx: laiath_kernels::gpu::DeviceBuffer<i32>,
    active: laiath_kernels::gpu::DeviceBuffer<i32>,
    active_count: laiath_kernels::gpu::DeviceBuffer<i32>,
}

fn k4_bucket(
    gpu: &GpuDevice,
    d_ids: &laiath_kernels::gpu::DeviceBuffer<i32>,
    d_w: &laiath_kernels::gpu::DeviceBuffer<f32>,
    t: usize,
    active: bool,
) -> K4Bucket {
    use laiath_kernels::elementwise_q4_0 as ew0;
    let pairs = t * K4_TOPK;
    let sent_i = vec![-7i32; K4_NE + 1];
    let b = K4Bucket {
        flat_tokidx: gpu.alloc::<i32>(pairs).unwrap(),
        flat_wgt: gpu.alloc::<f32>(pairs).unwrap(),
        inv_perm: gpu.alloc::<i32>(pairs).unwrap(),
        inv_wgt: gpu.alloc::<f32>(pairs).unwrap(),
        offset: gpu.alloc::<i32>(K4_NE + 1).unwrap(),
        counts: gpu.alloc::<i32>(K4_NE).unwrap(),
        eidx: gpu.alloc::<i32>(pairs).unwrap(),
        active: k4_up(gpu, &sent_i[..K4_NE]),
        active_count: k4_up(gpu, &sent_i[..1]),
    };
    let rc = unsafe {
        if active {
            ew0::laiath_moe_bucket_topk_active(
                d_ids.as_ptr(), d_w.as_ptr(), b.flat_tokidx.as_mut_ptr(), b.flat_wgt.as_mut_ptr(),
                b.inv_perm.as_mut_ptr(), b.inv_wgt.as_mut_ptr(), b.offset.as_mut_ptr(), b.counts.as_mut_ptr(),
                b.eidx.as_mut_ptr(), b.active.as_mut_ptr(), b.active_count.as_mut_ptr(),
                t as i32, K4_TOPK as i32, K4_NE as i32,
            )
        } else {
            ew0::laiath_moe_bucket_topk(
                d_ids.as_ptr(), d_w.as_ptr(), b.flat_tokidx.as_mut_ptr(), b.flat_wgt.as_mut_ptr(),
                b.inv_perm.as_mut_ptr(), b.inv_wgt.as_mut_ptr(), b.offset.as_mut_ptr(), b.counts.as_mut_ptr(),
                b.eidx.as_mut_ptr(), t as i32, K4_TOPK as i32, K4_NE as i32,
            )
        }
    };
    assert_eq!(rc, 0, "bucket rc (active={active})");
    b
}

fn k4_bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

/// U1 (WP-K4, R21): the grouped gate+up+GeGLU and the grouped Q5_1 / Q8_0 down produce, for every (token, expert)
/// pair, rows byte-equal to the pair kernels (`laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4`,
/// `laiath_esimd_dequant_matvec_{q5_1,q8_0}_soa_batched_perbatch`) at T {1, 3, 12, 32, 64} and the routings
/// one / distinct / mixed. The grouped rows sit at the bucket position `inv_perm[t*8 + j]`; positions past
/// T*8 stay untouched (sentinel). Each case runs the grouped chain twice (fresh bucket) and the per-pair hashes
/// must agree (R2R within the process; the printed K4-U1-HASH lines compare across processes).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn moe_grouped_rowequal() {
    use laiath_kernels::dequant as dq;
    use laiath_kernels::dequant_q4_0 as dq0;
    let gpu = GpuDevice::init().expect("GPU init");
    let w = k4_weights(&gpu, 0x2026_1228_0004_0001);
    const PAD_ROWS: usize = 2;
    let mut cases = 0usize;
    for &t in &[1usize, 3, 12, 32, 64] {
        for (ri, kind) in ["one", "distinct", "mixed"].iter().enumerate() {
            let pairs = t * K4_TOPK;
            let mut rng = K4Rng(0x4b34_0000_0000_0001 ^ ((t as u64) << 8) ^ ri as u64);
            let ids = k4_routing(kind, t, 0x5eed_0000 + (t * 7 + ri) as u64);
            let wgt: Vec<f32> = (0..pairs).map(|_| 0.05 + rng.unit()).collect();
            let x: Vec<u16> = (0..t * K4_HID)
                .map(|_| half::bf16::from_f32(2.0 * rng.unit() - 1.0).to_bits())
                .collect();
            let d_ids = k4_up(&gpu, &ids);
            let d_w = k4_up(&gpu, &wgt);
            let d_x = k4_up(&gpu, &x);

            // Pair reference: one row per (token, expert) pair, input row = the token's row.
            let x_pair: Vec<u16> = (0..pairs).flat_map(|i| x[(i / K4_TOPK) * K4_HID..(i / K4_TOPK + 1) * K4_HID].to_vec()).collect();
            let d_xp = k4_up(&gpu, &x_pair);
            let d_act_p = gpu.alloc::<f32>(pairs * K4_INTER).unwrap();
            let d_d51_p = gpu.alloc::<f32>(pairs * K4_HID).unwrap();
            let d_d80_p = gpu.alloc::<f32>(pairs * K4_HID).unwrap();
            unsafe {
                assert_eq!(0, dq0::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
                    w.gu[0].as_ptr(), w.gu[1].as_ptr(), w.gu[2].as_ptr(), w.gu[3].as_ptr(), d_ids.as_ptr(),
                    d_xp.as_ptr(), d_act_p.as_mut_ptr(), K4_INTER as i32, K4_HID as i32, pairs as i32));
                assert_eq!(0, dq::laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
                    w.q51[0].as_ptr(), w.q51[1].as_ptr(), w.q51[2].as_ptr(), w.q51[3].as_ptr(), d_ids.as_ptr(),
                    d_act_p.as_ptr(), d_d51_p.as_mut_ptr(), K4_HID as i32, K4_INTER as i32, pairs as i32));
                assert_eq!(0, dq::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
                    w.q80[0].as_ptr(), w.q80[1].as_ptr(), d_ids.as_ptr(),
                    d_act_p.as_ptr(), d_d80_p.as_mut_ptr(), K4_HID as i32, K4_INTER as i32, pairs as i32));
            }
            let act_p = k4_d2h(&gpu, &d_act_p, pairs * K4_INTER);
            let d51_p = k4_d2h(&gpu, &d_d51_p, pairs * K4_HID);
            let d80_p = k4_d2h(&gpu, &d_d80_p, pairs * K4_HID);
            assert!(act_p.iter().chain(&d51_p).chain(&d80_p).all(|v| v.is_finite()), "pair outputs finite");
            assert!(act_p.iter().any(|v| *v != act_p[0]) && d51_p.iter().any(|v| *v != d51_p[0]), "pair outputs vary");

            let mut hashes: Vec<(u64, u64, u64)> = Vec::new();
            for run in 0..2 {
                let b = k4_bucket(&gpu, &d_ids, &d_w, t, true);
                let sent_act = vec![f32::from_bits(K4_SENT); (pairs + PAD_ROWS) * K4_INTER];
                let sent_dn = vec![f32::from_bits(K4_SENT); (pairs + PAD_ROWS) * K4_HID];
                let d_act = k4_up(&gpu, &sent_act);
                let d_d51 = k4_up(&gpu, &sent_dn);
                let d_d80 = k4_up(&gpu, &sent_dn);
                let (ti, k, ne) = (t as i32, K4_TOPK as i32, K4_NE as i32);
                unsafe {
                    assert_eq!(0, dq0::laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in(
                        w.gu[0].as_ptr(), w.gu[1].as_ptr(), w.gu[2].as_ptr(), w.gu[3].as_ptr(), d_x.as_ptr(),
                        b.flat_tokidx.as_ptr(), b.offset.as_ptr(), b.counts.as_ptr(), b.active.as_ptr(),
                        b.active_count.as_ptr(), d_act.as_mut_ptr(), ti, k, ne, K4_HID as i32, K4_INTER as i32));
                    assert_eq!(0, dq0::laiath_esimd_moe_grouped_down_q5_1_soa(
                        w.q51[0].as_ptr(), w.q51[1].as_ptr(), w.q51[2].as_ptr(), w.q51[3].as_ptr(), d_act.as_ptr(),
                        b.offset.as_ptr(), b.counts.as_ptr(), b.active.as_ptr(), b.active_count.as_ptr(),
                        d_d51.as_mut_ptr(), ti, k, ne, K4_HID as i32, K4_INTER as i32));
                    assert_eq!(0, dq0::laiath_esimd_moe_grouped_down_q8_0_soa(
                        w.q80[0].as_ptr(), w.q80[1].as_ptr(), d_act.as_ptr(),
                        b.offset.as_ptr(), b.counts.as_ptr(), b.active.as_ptr(), b.active_count.as_ptr(),
                        d_d80.as_mut_ptr(), ti, k, ne, K4_HID as i32, K4_INTER as i32));
                }
                let inv = k4_d2h(&gpu, &b.inv_perm, pairs);
                let act = k4_d2h(&gpu, &d_act, (pairs + PAD_ROWS) * K4_INTER);
                let d51 = k4_d2h(&gpu, &d_d51, (pairs + PAD_ROWS) * K4_HID);
                let d80 = k4_d2h(&gpu, &d_d80, (pairs + PAD_ROWS) * K4_HID);
                // Positions past T*8 are never written.
                assert!(act[pairs * K4_INTER..].iter().all(|v| v.to_bits() == K4_SENT), "T={t} {kind}: act pad written");
                assert!(d51[pairs * K4_HID..].iter().all(|v| v.to_bits() == K4_SENT), "T={t} {kind}: q5_1 pad written");
                assert!(d80[pairs * K4_HID..].iter().all(|v| v.to_bits() == K4_SENT), "T={t} {kind}: q8_0 pad written");
                let (mut bad_act, mut bad_51, mut bad_80) = (0usize, 0usize, 0usize);
                let (mut g_act, mut g_51, mut g_80) = (Vec::new(), Vec::new(), Vec::new());
                for i in 0..pairs {
                    let p = inv[i] as usize;
                    assert!(p < pairs, "inv_perm in range");
                    let ga = &act[p * K4_INTER..(p + 1) * K4_INTER];
                    let g5 = &d51[p * K4_HID..(p + 1) * K4_HID];
                    let g8 = &d80[p * K4_HID..(p + 1) * K4_HID];
                    bad_act += r4_ndiff_f32(ga, &act_p[i * K4_INTER..(i + 1) * K4_INTER]);
                    bad_51 += r4_ndiff_f32(g5, &d51_p[i * K4_HID..(i + 1) * K4_HID]);
                    bad_80 += r4_ndiff_f32(g8, &d80_p[i * K4_HID..(i + 1) * K4_HID]);
                    g_act.extend_from_slice(ga);
                    g_51.extend_from_slice(g5);
                    g_80.extend_from_slice(g8);
                }
                if bad_act + bad_51 + bad_80 != 0 {
                    println!("GROUPED-NOT-ROW-EQUAL T={t} routing={kind} run={run} gate_up_diff={bad_act} q5_1_diff={bad_51} q8_0_diff={bad_80}");
                }
                assert_eq!((bad_act, bad_51, bad_80), (0, 0, 0), "T={t} {kind}: grouped rows differ from the pair rows");
                hashes.push((r4_fnv(k4_bits(&g_act)), r4_fnv(k4_bits(&g_51)), r4_fnv(k4_bits(&g_80))));
            }
            assert_eq!(hashes[0], hashes[1], "T={t} {kind}: grouped chain not repeatable");
            println!(
                "K4-U1-HASH T={t} routing={kind} act={:016x} q5_1={:016x} q8_0={:016x}",
                hashes[0].0, hashes[0].1, hashes[0].2
            );
            cases += 1;
        }
    }
    println!("*** PASS *** moe_grouped_rowequal cases={cases} (byte-equal to pair rows, R2R x2)");
}

/// U2 (WP-K4, R21): `laiath_moe_weighted_sum_f32_m_rows` with row_idx = the bucket inverse permutation and the
/// router weights is, per token row, byte-equal to zeroing the accumulator and running 8 sequential
/// `laiath_scaled_add_ptr` over the pair rows in j order (the pair path's combine), at T {1, 12}; zero weights and
/// -0.0 / negative sources included.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn moe_weighted_sum_seq_order() {
    use laiath_kernels::elementwise_q4_0 as ew0;
    let gpu = GpuDevice::init().expect("GPU init");
    for &t in &[1usize, 12] {
        let pairs = t * K4_TOPK;
        let mut rng = K4Rng(0x4b34_5532_0000_0001 ^ t as u64);
        let src: Vec<f32> = (0..pairs * K4_HID)
            .map(|i| if i % 53 == 0 { -0.0 } else { 40.0 * (2.0 * rng.unit() - 1.0) })
            .collect();
        let wgt: Vec<f32> = (0..pairs).map(|i| if i % 11 == 3 { 0.0 } else { rng.unit() }).collect();
        // A bijection pair -> bucket position (as the bucket scatter writes it).
        let mut perm: Vec<i32> = (0..pairs as i32).collect();
        for i in (1..pairs).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let mut src_g = vec![0f32; pairs * K4_HID];
        for i in 0..pairs {
            let p = perm[i] as usize;
            src_g[p * K4_HID..(p + 1) * K4_HID].copy_from_slice(&src[i * K4_HID..(i + 1) * K4_HID]);
        }
        let (d_src, d_src_g, d_perm, d_w) = (k4_up(&gpu, &src), k4_up(&gpu, &src_g), k4_up(&gpu, &perm), k4_up(&gpu, &wgt));
        let d_dst = gpu.alloc::<f32>(t * K4_HID).unwrap();
        let rc = unsafe {
            ew0::laiath_moe_weighted_sum_f32_m_rows(d_src_g.as_ptr(), d_perm.as_ptr(), d_w.as_ptr(), std::ptr::null(),
                d_dst.as_mut_ptr(), std::ptr::null_mut(), t as i32, K4_TOPK as i32, K4_HID as i32)
        };
        assert_eq!(rc, 0);
        let got = k4_d2h(&gpu, &d_dst, t * K4_HID);
        let d_acc = k4_up(&gpu, &vec![0f32; t * K4_HID]);
        for tok in 0..t {
            for j in 0..K4_TOPK {
                let i = tok * K4_TOPK + j;
                let rc = unsafe {
                    elementwise::laiath_scaled_add_ptr(d_acc.as_mut_ptr().add(tok * K4_HID), d_src.as_ptr().add(i * K4_HID),
                        d_w.as_ptr().add(i), K4_HID as i32)
                };
                assert_eq!(rc, 0);
            }
        }
        let want = k4_d2h(&gpu, &d_acc, t * K4_HID);
        let nd = r4_ndiff_f32(&got, &want);
        println!("K4-U2 T={t} ndiff={nd} hash={:016x}", r4_fnv(k4_bits(&got)));
        assert_eq!(nd, 0, "T={t}: weighted_sum_f32_m_rows differs from 8 sequential scaled_add_ptr");
    }
    println!("*** PASS *** moe_weighted_sum_seq_order");
}

/// U3 (WP-K4, R24): each grouped `_items` query equals min(128, T*8) x ceil(T/4) x row_blocks x 16
/// (row_blocks = rows_half/32 for gate+up, hidden/64 for down) at T {1, 4, 33, 64}, grows strictly with T,
/// and refuses bad shapes (-4); the bucket items equal 2*round256(128) + 2*round256(T*8) + 256. The launches
/// size their nd_range from the same C++ helper (`g4_grouped::grid_of`), so the query is the submitted global size.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn k4_items_scaling() {
    use laiath_kernels::dequant_q4_0 as dq0;
    use laiath_kernels::elementwise_q4_0 as ew0;
    use std::ptr::{null, null_mut};
    let (tile, lanes) = (dq0::GROUPED_MOE_TILE as i64, dq0::GROUPED_MOE_LANES as i64);
    assert_eq!((tile, lanes), (4, 16));
    let (k, ne, hid, inter) = (K4_TOPK as i32, K4_NE as i32, K4_HID as i32, K4_INTER as i32);
    let mut prev = [0i64; 3];
    for &t in &[1i32, 4, 33, 64] {
        let slots = (t as i64 * k as i64).min(ne as i64);
        let tiles = (t as i64 + tile - 1) / tile;
        let want_gu = slots * tiles * (inter as i64 / 32) * lanes;
        let want_dn = slots * tiles * (hid as i64 / 64) * lanes;
        let got = unsafe {
            [
                dq0::laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
                    null(), null(), null(), null(), null(), null(), null(), null(), null(), null(), null_mut(), t, k, ne, hid, inter),
                dq0::laiath_esimd_moe_grouped_down_q5_1_soa_items(
                    null(), null(), null(), null(), null(), null(), null(), null(), null(), null_mut(), t, k, ne, hid, inter),
                dq0::laiath_esimd_moe_grouped_down_q8_0_soa_items(
                    null(), null(), null(), null(), null(), null(), null(), null_mut(), t, k, ne, hid, inter),
            ]
        };
        println!("K4-U3 T={t} gate_up={} q5_1={} q8_0={} tile={tile} lanes={lanes}", got[0], got[1], got[2]);
        assert_eq!(got, [want_gu, want_dn, want_dn], "T={t}: items formula");
        for i in 0..3 {
            assert!(got[i] > prev[i], "T={t}: items must grow with T");
        }
        prev = got;
        let bi = ew0::laiath_moe_bucket_topk_active_items(t, k, ne);
        assert_eq!(bi, 2 * 256 + 2 * (((t * k + 255) / 256) * 256) as i64 + 256, "T={t}: bucket items");
    }
    let bad = unsafe {
        [
            dq0::laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
                null(), null(), null(), null(), null(), null(), null(), null(), null(), null(), null_mut(), 4, k, ne, 2800, inter),
            dq0::laiath_esimd_moe_grouped_down_q5_1_soa_items(
                null(), null(), null(), null(), null(), null(), null(), null(), null(), null_mut(), 4, k, ne, hid, 700),
            dq0::laiath_esimd_moe_grouped_down_q8_0_soa_items(
                null(), null(), null(), null(), null(), null(), null(), null_mut(), 0, k, ne, hid, inter),
        ]
    };
    assert_eq!(bad, [-4, -4, -4]);
    assert_eq!(ew0::laiath_moe_bucket_topk_active_items(4, k, 257), -1);
    println!("*** PASS *** k4_items_scaling");
}

/// U4 (WP-K4, R21): `laiath_moe_bucket_topk_active` writes the hit experts in ascending id and their number,
/// equal to the host set, leaves slots past the count untouched, and its other outputs equal the old
/// `laiath_moe_bucket_topk`: expert_offset, expert_counts and inv_wgt byte-equal; flat_tokidx / flat_wgt /
/// expert_indices_per_row / inv_perm consistent (the within-expert order is the atomic scatter's, so it is
/// compared as the per-expert token set). Both null active outputs give the old outputs too. Routings one /
/// distinct / mixed at T {1, 3, 12, 64}.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn moe_bucket_active() {
    use laiath_kernels::elementwise_q4_0 as ew0;
    let gpu = GpuDevice::init().expect("GPU init");
    for &t in &[1usize, 3, 12, 64] {
        for (ri, kind) in ["one", "distinct", "mixed"].iter().enumerate() {
            let pairs = t * K4_TOPK;
            let ids = k4_routing(kind, t, 0xb0c4_0000 + (t * 5 + ri) as u64);
            let mut rng = K4Rng(0x4b34_b0c4_0000_0001 ^ ((t as u64) << 4) ^ ri as u64);
            let wgt: Vec<f32> = (0..pairs).map(|_| rng.unit()).collect();
            let (d_ids, d_w) = (k4_up(&gpu, &ids), k4_up(&gpu, &wgt));
            let old = k4_bucket(&gpu, &d_ids, &d_w, t, false);
            let new = k4_bucket(&gpu, &d_ids, &d_w, t, true);
            // Null active outputs: the old outputs, nothing else written.
            let nul = k4_bucket(&gpu, &d_ids, &d_w, t, false);
            let rc = unsafe {
                ew0::laiath_moe_bucket_topk_active(
                    d_ids.as_ptr(), d_w.as_ptr(), nul.flat_tokidx.as_mut_ptr(), nul.flat_wgt.as_mut_ptr(),
                    nul.inv_perm.as_mut_ptr(), nul.inv_wgt.as_mut_ptr(), nul.offset.as_mut_ptr(), nul.counts.as_mut_ptr(),
                    nul.eidx.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(),
                    t as i32, K4_TOPK as i32, K4_NE as i32,
                )
            };
            assert_eq!(rc, 0);

            // Host reference.
            let mut cnt = vec![0i32; K4_NE];
            for &e in &ids {
                cnt[e as usize] += 1;
            }
            let hit: Vec<i32> = (0..K4_NE as i32).filter(|&e| cnt[e as usize] > 0).collect();
            let mut off = vec![0i32; K4_NE + 1];
            for e in 0..K4_NE {
                off[e + 1] = off[e] + cnt[e];
            }

            let act = k4_d2h(&gpu, &new.active, K4_NE);
            let ac = k4_d2h(&gpu, &new.active_count, 1)[0];
            assert_eq!(ac as usize, hit.len(), "T={t} {kind}: active_count");
            assert_eq!(&act[..hit.len()], &hit[..], "T={t} {kind}: active list (ascending hit experts)");
            assert!(act[hit.len()..].iter().all(|&v| v == -7), "T={t} {kind}: slots past the count written");

            for (name, b) in [("old", &old), ("new", &new), ("null", &nul)] {
                let o = k4_d2h(&gpu, &b.offset, K4_NE + 1);
                let c = k4_d2h(&gpu, &b.counts, K4_NE);
                let iw = k4_d2h(&gpu, &b.inv_wgt, pairs);
                let ft = k4_d2h(&gpu, &b.flat_tokidx, pairs);
                let fw = k4_d2h(&gpu, &b.flat_wgt, pairs);
                let ip = k4_d2h(&gpu, &b.inv_perm, pairs);
                let ei = k4_d2h(&gpu, &b.eidx, pairs);
                assert_eq!(o, off, "T={t} {kind} {name}: expert_offset");
                assert_eq!(c, cnt, "T={t} {kind} {name}: expert_counts");
                assert_eq!(r4_ndiff_f32(&iw, &wgt), 0, "T={t} {kind} {name}: inv_wgt");
                let mut seen = vec![false; pairs];
                for i in 0..pairs {
                    let p = ip[i] as usize;
                    let e = ids[i] as usize;
                    assert!(p >= off[e] as usize && p < off[e + 1] as usize, "T={t} {kind} {name}: inv_perm in its expert range");
                    assert!(!seen[p], "T={t} {kind} {name}: inv_perm not a bijection");
                    seen[p] = true;
                    assert_eq!(ft[p] as usize, i / K4_TOPK, "T={t} {kind} {name}: flat_tokidx");
                    assert_eq!(fw[p].to_bits(), wgt[i].to_bits(), "T={t} {kind} {name}: flat_wgt");
                    assert_eq!(ei[p] as usize, e, "T={t} {kind} {name}: expert_indices_per_row");
                }
            }
            println!("K4-U4 T={t} routing={kind} active_count={ac} ok");
        }
    }
    println!("*** PASS *** moe_bucket_active");
}

// ---------------------------------------------------------------------------
// laiath_sample_rows (sycl/sample_rows.cpp): full-vocabulary sampled draw vs
// the host sampler `laiath_sampling::sample_top_p_with_rand`.
// ---------------------------------------------------------------------------

/// Deterministic test data: xorshift64 uniforms and an approximate normal (sum of 4 uniforms).
struct SampleRng(u64);
impl SampleRng {
    fn u(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self) -> f32 {
        (self.u() + self.u() + self.u() + self.u() - 2.0) * 1.732
    }
}

/// Logits rows of four shapes: 0 peaked, 1 flat, 2 many exact ties, 3 a third masked to -inf.
fn sample_test_row(kind: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut g = SampleRng(seed | 1);
    let mut row: Vec<f32> = (0..n).map(|_| g.normal()).collect();
    match kind {
        0 => {
            for v in row.iter_mut() {
                *v *= 2.5;
            }
            row[7 % n] = 14.0;
            row[(n / 3) % n] = 12.5;
            row[(n / 2) % n] = 12.5;
        }
        1 => {}
        2 => {
            for v in row.iter_mut() {
                *v = (*v * 2.0).round() / 2.0;
            }
        }
        _ => {
            for (i, v) in row.iter_mut().enumerate() {
                if g.u() < 0.33 && i != 5 {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
    }
    row
}

/// The edits of test row `i`: none, penalties on 64 ids, or a stop mask (including the row's argmax).
fn sample_test_edits(i: usize, row: &[f32]) -> Vec<(u32, f32)> {
    let n = row.len() as u32;
    match i % 3 {
        0 => Vec::new(),
        1 => (0..64u32).map(|c| ((c * 7919 + 11) % n, 0.5 + 0.1 * c as f32)).collect::<std::collections::BTreeMap<_, _>>().into_iter().collect(),
        _ => {
            let top = laiath_sampling::argmax(row);
            let mut ids = vec![0u32, 1, 2, top];
            ids.sort_unstable();
            ids.dedup();
            ids.into_iter().map(|id| (id, f32::INFINITY)).collect()
        }
    }
}

/// Host semantics of an edit list (stop mask then penalties, as the speculative accept applies them).
fn sample_apply_edits(row: &mut [f32], edits: &[(u32, f32)]) {
    for &(id, sub) in edits {
        let x = &mut row[id as usize];
        *x = if sub == f32::INFINITY { f32::NEG_INFINITY } else { *x - sub };
    }
}

/// f64 reference: where `tok` sits in the draw. Returns `(lo, hi, target)` in units of the candidate mass, where
/// the draw takes the token whose interval [lo, hi) holds `target = r * nucleus mass`; `None` if `tok` is not in
/// the nucleus.
fn sample_ref_interval(row: &[f32], t: f32, top_p: f32, top_k: usize, r: f32, tok: u32) -> Option<(f64, f64, f64)> {
    let inv_t = 1.0 / t;
    let s: Vec<f32> = row.iter().map(|&v| v * inv_t).collect();
    let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut order: Vec<(f64, u32)> = s.iter().enumerate().map(|(i, &v)| (((v - mx) as f64).exp(), i as u32)).collect();
    for e in order.iter_mut() {
        if !(e.0 > 0.0) {
            e.0 = 0.0;
        }
    }
    order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    if top_k > 0 && top_k < order.len() {
        order.truncate(top_k);
    }
    let sum: f64 = order.iter().map(|e| e.0).sum();
    let mut cut = order.len();
    if top_p < 1.0 {
        let mut cum = 0.0;
        for (i, e) in order.iter().enumerate() {
            cum += e.0 / sum;
            if cum >= top_p as f64 {
                cut = i + 1;
                break;
            }
        }
    }
    let nucleus: f64 = order[..cut].iter().map(|e| e.0 / sum).sum();
    let mut lo = 0.0;
    for e in &order[..cut] {
        let hi = lo + e.0 / sum;
        if e.1 == tok {
            return Some((lo, hi, r as f64 * nucleus));
        }
        lo = hi;
    }
    None
}

/// `laiath_sample_rows` draws, for every row, a token whose f64 reference interval holds the draw target within
/// 2e-5 (of the candidate mass), over four row shapes, edits (penalties, stop masks), temperature / top-k / top-p
/// settings and 16 uniforms per row; where its token differs from the host sampler's, the host token is not closer
/// to the f64 reference (the host's f32 running total over the sorted row drifts by more than one token's width on
/// flat rows); it writes the edited rows bit-exactly, reports the drawn token's edited logit bit-exactly, and repeats
/// its output bit-exactly.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_sample_rows_vs_host_sampler() {
    const EPS: f64 = 2e-5;
    const M: usize = 16;
    let gpu = GpuDevice::init().expect("GPU init");
    // (temperature, top_p, top_k)
    let cfgs: [(f32, f32, usize); 6] = [(0.7, 1.0, 0), (1.0, 0.95, 0), (0.6, 0.95, 20), (1.0, 1.0, 50), (1.3, 0.8, 0), (0.7, 0.9, 1)];
    let mut draws = 0usize;
    let mut differ = 0usize;
    let mut worst = 0.0f64;
    let mut host_worst = 0.0f64;
    let mut host_closer = 0usize;
    for &n in &[248_320usize, 4099] {
        let d_rows = gpu.alloc::<f32>(M * n).expect("alloc rows");
        let d_work = gpu.alloc::<f32>(M * n).expect("alloc work");
        let d_out = gpu.alloc::<u32>(2 * M).expect("alloc out");
        let d_scr = gpu
            .alloc::<u8>(laiath_kernels::elementwise_q4_0::laiath_sample_rows_scratch_bytes(n as i32, M as i32))
            .expect("alloc scratch");
        for kind in 0..4 {
            let base = sample_test_row(kind, n, 0x5EED + kind as u64 * 977 + n as u64);
            let rows: Vec<f32> = (0..M).flat_map(|_| base.iter().copied()).collect();
            d_rows.copy_from_host(&rows).expect("h2d rows");
            let edits: Vec<Vec<(u32, f32)>> = (0..M).map(|i| sample_test_edits(i, &base)).collect();
            let edited: Vec<Vec<f32>> = edits
                .iter()
                .map(|e| {
                    let mut r = base.clone();
                    sample_apply_edits(&mut r, e);
                    r
                })
                .collect();
            for (ci, &(t, top_p, top_k)) in cfgs.iter().enumerate() {
                let rand: Vec<f32> = (0..M)
                    .map(|i| match i {
                        0 => 0.0,
                        1 => 0.999_999_94,
                        _ => ((i as f32 + 0.37 * ci as f32) / M as f32).fract(),
                    })
                    .collect();
                let words = laiath_kernels::elementwise_q4_0::sample_rows_params(&rand, &edits);
                let d_params = gpu.alloc::<u32>(words.len()).expect("alloc params");
                d_params.copy_from_host(&words).expect("h2d params");
                let mut outs = [vec![0u32; 2 * M], vec![0u32; 2 * M]];
                for out in outs.iter_mut() {
                    let rc = unsafe {
                        laiath_kernels::elementwise_q4_0::laiath_sample_rows(
                            d_rows.as_ptr(), d_work.as_mut_ptr(), n as i32, M as i32, d_params.as_ptr(),
                            1.0 / t, top_p, top_k as i32, d_out.as_mut_ptr(), d_scr.as_mut_ptr(),
                        )
                    };
                    assert_eq!(rc, 0, "laiath_sample_rows rc");
                    d_out.copy_to_host(out).expect("d2h out");
                }
                assert_eq!(outs[0], outs[1], "n={n} kind={kind} cfg={ci}: two launches differ");
                if ci == 0 {
                    let mut work = vec![0f32; M * n];
                    d_work.copy_to_host(&mut work).expect("d2h work");
                    for (i, e) in edited.iter().enumerate() {
                        let got = &work[i * n..(i + 1) * n];
                        assert!(
                            got.iter().zip(e).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "n={n} kind={kind} row {i}: edited row differs from the host edits"
                        );
                    }
                }
                for i in 0..M {
                    let tok = outs[0][2 * i];
                    let logit = f32::from_bits(outs[0][2 * i + 1]);
                    let host = laiath_sampling::sample_top_p_with_rand(&edited[i], t, top_p, top_k, rand[i]);
                    assert!((tok as usize) < n, "n={n} kind={kind} cfg={ci} row {i}: token {tok} out of range");
                    assert_eq!(logit.to_bits(), edited[i][tok as usize].to_bits(), "n={n} kind={kind} cfg={ci} row {i}: logit");
                    let Some((lo, hi, target)) = sample_ref_interval(&edited[i], t, top_p, top_k, rand[i], tok) else {
                        panic!("n={n} kind={kind} cfg={ci} row {i} r={}: token {tok} (host {host}) is outside the f64 nucleus", rand[i]);
                    };
                    let dev = (lo - target).max(target - hi).max(0.0);
                    worst = worst.max(dev);
                    assert!(
                        dev <= EPS,
                        "n={n} kind={kind} cfg={ci} row {i} r={}: token {tok} interval [{lo}, {hi}) misses {target} by {dev} (host {host})",
                        rand[i]
                    );
                    draws += 1;
                    if tok != host {
                        differ += 1;
                        // The host's own distance from the f64 reference (its f32 running total drifts on flat rows).
                        let hdev = sample_ref_interval(&edited[i], t, top_p, top_k, rand[i], host)
                            .map_or(f64::INFINITY, |(lo, hi, tg)| (lo - tg).max(tg - hi).max(0.0));
                        host_worst = host_worst.max(hdev);
                        if hdev < dev {
                            host_closer += 1;
                        }
                    }
                }
            }
        }
    }
    println!(
        "sample_rows: {draws} draws, worst device deviation {worst:e}; {differ} differ from the host token, host worst \
         deviation there {host_worst:e}, host closer to the f64 reference in {host_closer}"
    );
    // Where the two differ, the device token is never the farther one from the f64 reference.
    assert_eq!(host_closer, 0, "the host sampler is closer to the f64 reference than the device on {host_closer} draws");

    // Cost at the Qwen3.6 vocabulary (wall time per launch incl. the 2m-word D2H that ends it), rows read in place
    // (no edits: `work` = the rows), after a check that the in-place launch draws what the copying one draws.
    let n = 248_320usize;
    let base = sample_test_row(1, n, 42);
    for &m in &[1usize, 4, 16] {
        let rows: Vec<f32> = (0..m).flat_map(|_| base.iter().copied()).collect();
        let d_rows = gpu.alloc::<f32>(m * n).expect("alloc rows");
        let d_work = gpu.alloc::<f32>(m * n).expect("alloc work");
        let d_out = gpu.alloc::<u32>(2 * m).expect("alloc out");
        d_rows.copy_from_host(&rows).expect("h2d rows");
        let rand: Vec<f32> = (0..m).map(|i| (i as f32 + 0.5) / m as f32).collect();
        let words = laiath_kernels::elementwise_q4_0::sample_rows_params(&rand, &vec![Vec::new(); m]);
        let d_params = gpu.alloc::<u32>(words.len()).expect("alloc params");
        d_params.copy_from_host(&words).expect("h2d params");
        let d_scr = gpu
            .alloc::<u8>(laiath_kernels::elementwise_q4_0::laiath_sample_rows_scratch_bytes(n as i32, m as i32))
            .expect("alloc scratch");
        for &(top_p, top_k) in &[(1.0f32, 0usize), (0.95, 20)] {
            let mut out = vec![0u32; 2 * m];
            let mut copied = vec![0u32; 2 * m];
            let rc = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_sample_rows(
                    d_rows.as_ptr(), d_work.as_mut_ptr(), n as i32, m as i32, d_params.as_ptr(),
                    1.0 / 0.7, top_p, top_k as i32, d_out.as_mut_ptr(), d_scr.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            d_out.copy_to_host(&mut copied).expect("d2h out");
            let iters = 20;
            let mut t0 = std::time::Instant::now();
            for it in 0..=iters {
                if it == 1 {
                    t0 = std::time::Instant::now();
                }
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_sample_rows(
                        d_rows.as_ptr(), d_rows.as_ptr() as *mut f32, n as i32, m as i32, d_params.as_ptr(),
                        1.0 / 0.7, top_p, top_k as i32, d_out.as_mut_ptr(), d_scr.as_mut_ptr(),
                    )
                };
                assert_eq!(rc, 0);
                d_out.copy_to_host(&mut out).expect("d2h out");
            }
            assert_eq!(out, copied, "m={m} top_p={top_p} top_k={top_k}: in-place and copying launches differ");
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("sample_rows cost: n={n} m={m} top_p={top_p} top_k={top_k}: {us:.1} us per launch");
        }
    }
    println!("*** PASS *** test_sample_rows_vs_host_sampler");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer IQ3_XXS m-row verify GEMVs (sycl/esimd_muse_glimmer_verify_iq3xxs.cpp): input f32 [m, ncols], output
// f32 [m, nrows], m = 1..16, rows bit-equal to the AR decode entry of the op (row invariance and R2R are checked in
// tests/gpu_muse_glimmer_verify_rows_test.rs).
// ---------------------------------------------------------------------------

/// One verify entry under test: `call(w0, w1, x, y0, y1, m, nrows, ncols)`; single-weight entries ignore w1 / y1.
type MgVfyCall = unsafe fn(*const u8, *const u8, *const f32, *mut f32, *mut f32, i32, i32, i32) -> i32;

/// Shared contract of the four verify reference tests. On `nw` seeded synthetic IQ3_XXS weights (`mg_iq3_synth_weight`)
/// of shape `nr` x `nc` and m = 5 input rows (N(0, 1); row 2 with 8 outlier channels of magnitude 40..75), every output
/// row of every weight against an f64 dot of the exact dequantized weights gives cosine >= 0.9999 and
/// max |y - exact| / max |exact| <= 1e-4; the 64 words past m * nrows of each output keep their sentinel. The same
/// launch with every output offset by 4 bytes (4-byte but not 16-byte aligned: the LGRF entries run their main-DLL
/// fallback there) returns 0 with the same bits and leaves the words outside the offset view untouched. Declined
/// arguments (each shape in `bad_shapes`, m in {0, -1, 17}, nrows or ncols <= 0, each pointer null, each pointer not
/// 4-byte aligned) return -1 and leave the sentinel-filled outputs untouched.
/// Serializes the four verify reference tests: each owns a `GpuDevice` whose drop shuts the process-wide runtime down,
/// so two of them running on parallel test threads would tear the queue down under each other.
static MG_VFY_GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn mg_vfy_ref_check(tag: &str, call: MgVfyCall, nw: usize, nr: usize, nc: usize, seed: u64, bad_shapes: &[(i32, i32)]) {
    let _serial = MG_VFY_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());  // dropped after `gpu`
    let gpu = GpuDevice::init().expect("GPU init");
    const M: usize = 5;
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = seed;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let rb = (nc / 256) * IQ3XXS_BB;
    let wh: Vec<Vec<u8>> = (0..nw).map(|_| mg_iq3_synth_weight(nr, nc, &mut next)).collect();
    let mut gauss = || {
        let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    let mut xh: Vec<f32> = (0..M * nc).map(|_| gauss()).collect();
    for k in 0..8usize {
        let ch = (k * 797 + 131) % nc;
        xh[2 * nc + ch] = if k % 2 == 0 { 40.0 + 5.0 * k as f32 } else { -(40.0 + 5.0 * k as f32) };
    }
    let d_w: Vec<_> = wh.iter().map(|h| {
        let d = gpu.alloc::<u8>(h.len()).expect("alloc w");
        d.copy_from_host(h).expect("h2d w");
        d
    }).collect();
    let d_x = gpu.alloc::<f32>(M * nc).expect("alloc x");
    d_x.copy_from_host(&xh).expect("h2d x");
    let d_y: Vec<_> = (0..nw).map(|_| gpu.alloc::<f32>(M * nr + PAD).expect("alloc y")).collect();
    let sentinel = vec![f32::from_bits(SENT); M * nr + PAD];
    let read = |d: &laiath_kernels::gpu::DeviceBuffer<f32>| {
        let mut h = vec![0f32; M * nr + PAD];
        d.copy_to_host(&mut h).expect("d2h y");
        h
    };
    let (wp0, wp1) = (d_w[0].as_ptr(), d_w[nw - 1].as_ptr());
    let (yp0, yp1) = (d_y[0].as_mut_ptr(), d_y[nw - 1].as_mut_ptr());
    let xp = d_x.as_ptr();
    for d in &d_y { d.copy_from_host(&sentinel).expect("h2d sentinel"); }
    let rc = unsafe { call(wp0, wp1, xp, yp0, yp1, M as i32, nr as i32, nc as i32) };
    assert_eq!(rc, 0, "{tag}: rc {rc}");
    gpu.sync();
    let mut wrow = vec![0f32; nc];
    for s in 0..nw {
        let got = read(&d_y[s]);
        let touched = got[M * nr..].iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "{tag} out{s}: {touched} words past m * nrows written");
        let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for n in 0..nr {
            iq3_xxs_dequant_row_ref(&wh[s][n * rb..(n + 1) * rb], &mut wrow);
            for r in 0..M {
                let exact: f64 = wrow.iter().zip(xh[r * nc..(r + 1) * nc].iter()).map(|(a, b)| *a as f64 * *b as f64).sum();
                let a = got[r * nr + n] as f64;
                assert!(a.is_finite(), "{tag} out{s}: row {r} col {n} not finite");
                gr += a * exact; g2 += a * a; r2 += exact * exact;
                mx = mx.max((a - exact).abs()); rmax = rmax.max(exact.abs());
            }
        }
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        let rel = mx / rmax.max(1e-30);
        println!("{tag} out{s}: m={M} cos={cos:.9} relmax={rel:.3e} (all {M} x {nr} outputs)");
        assert!(cos >= 0.9999 && rel <= 1e-4, "{tag} out{s}: cos {cos} relmax {rel}");
    }
    {
        let base: Vec<Vec<f32>> = d_y.iter().map(|d| read(d)).collect();
        for d in &d_y { d.copy_from_host(&sentinel).expect("h2d sentinel"); }
        let rc = unsafe { call(wp0, wp1, xp, yp0.add(1), yp1.add(1), M as i32, nr as i32, nc as i32) };
        assert_eq!(rc, 0, "{tag} OFF4: rc {rc}");
        gpu.sync();
        for s in 0..nw {
            let got = read(&d_y[s]);
            let d = got[1..1 + M * nr].iter().zip(&base[s][..M * nr]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            let outside = got.iter().enumerate().filter(|(i, v)| (*i < 1 || *i > M * nr) && v.to_bits() != SENT).count();
            assert_eq!(d, 0, "{tag} OFF4 out{s}: {d} words differ from the aligned launch");
            assert_eq!(outside, 0, "{tag} OFF4 out{s}: {outside} words outside the offset view written");
        }
        println!("{tag} OFF4: outputs offset by 4 bytes give rc 0 and the aligned bits, words outside the view untouched");
    }
    let (nri, nci) = (nr as i32, nc as i32);
    type Case = (String, *const u8, *const u8, *const f32, *mut f32, *mut f32, i32, i32, i32);
    let mut cases: Vec<Case> = Vec::new();
    for &(a, b) in bad_shapes { cases.push((format!("{a}x{b}"), wp0, wp1, xp, yp0, yp1, 3, a, b)); }
    for m in [0, -1, 17] { cases.push((format!("m{m}"), wp0, wp1, xp, yp0, yp1, m, nri, nci)); }
    cases.push(("nrows0".into(), wp0, wp1, xp, yp0, yp1, 3, 0, nci));
    cases.push(("ncols0".into(), wp0, wp1, xp, yp0, yp1, 3, nri, 0));
    cases.push(("null_weight0".into(), std::ptr::null(), wp1, xp, yp0, yp1, 3, nri, nci));
    cases.push(("null_input".into(), wp0, wp1, std::ptr::null(), yp0, yp1, 3, nri, nci));
    cases.push(("null_output0".into(), wp0, wp1, xp, std::ptr::null_mut(), yp1, 3, nri, nci));
    unsafe {
        cases.push(("weight0_unaligned".into(), wp0.add(1), wp1, xp, yp0, yp1, 3, nri, nci));
        cases.push(("input_unaligned".into(), wp0, wp1, (xp as *const u8).add(2) as *const f32, yp0, yp1, 3, nri, nci));
        cases.push(("output0_unaligned".into(), wp0, wp1, xp, (yp0 as *mut u8).add(1) as *mut f32, yp1, 3, nri, nci));
        if nw == 2 {
            cases.push(("null_weight1".into(), wp0, std::ptr::null(), xp, yp0, yp1, 3, nri, nci));
            cases.push(("null_output1".into(), wp0, wp1, xp, yp0, std::ptr::null_mut(), 3, nri, nci));
            cases.push(("weight1_unaligned".into(), wp0, wp1.add(2), xp, yp0, yp1, 3, nri, nci));
            cases.push(("output1_unaligned".into(), wp0, wp1, xp, yp0, (yp1 as *mut u8).add(3) as *mut f32, 3, nri, nci));
        }
    }
    for (name, w0p, w1p, x, y0, y1, m, a, b) in cases {
        for d in &d_y { d.copy_from_host(&sentinel).expect("h2d sentinel"); }
        let rc = unsafe { call(w0p, w1p, x, y0, y1, m, a, b) };
        gpu.sync();
        assert_eq!(rc, -1, "{tag} decline {name}: rc {rc}");
        let touched: usize = d_y.iter().map(|d| read(d).iter().filter(|v| v.to_bits() != SENT).count()).sum();
        assert_eq!(touched, 0, "{tag} decline {name}: {touched} output words written");
        println!("{tag} decline {name}: rc {rc}, outputs untouched");
    }
}

unsafe fn mg_vfy_qgate(w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair(w0, w1, x, y0, y1, m, nr, nc) }
}
unsafe fn mg_vfy_attn_out(w0: *const u8, _w1: *const u8, x: *const f32, y0: *mut f32, _y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out(w0, x, y0, m, nr, nc) }
}
unsafe fn mg_vfy_gate_up(w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(w0, w1, x, y0, y1, m, nr, nc) }
}
unsafe fn mg_vfy_down(w0: *const u8, _w1: *const u8, x: *const f32, y0: *mut f32, _y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down(w0, x, y0, m, nr, nc) }
}

/// `laiath_muse_glimmer_verify_iq3xxs_qgate_pair`: two 4096 x 6656 weights, m rows; contract `mg_vfy_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_qgate_pair_vs_cpu_ref() {
    mg_vfy_ref_check("MGVQG", mg_vfy_qgate, 2, 4096, 6656, 0x4d47_5651_4752_0001,
        &[(6656, 4096), (19968, 6656), (8192, 6656), (4096, 4096)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_qgate_pair_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_attn_out`: one 6656 x 4096 weight, m rows; contract `mg_vfy_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_attn_out_vs_cpu_ref() {
    mg_vfy_ref_check("MGVAO", mg_vfy_attn_out, 1, 6656, 4096, 0x4d47_5641_4f52_0001,
        &[(4096, 6656), (6656, 19968), (6656, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_attn_out_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up`: two 19968 x 6656 weights, m rows; contract `mg_vfy_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_ffn_gate_up_vs_cpu_ref() {
    mg_vfy_ref_check("MGVGU", mg_vfy_gate_up, 2, 19968, 6656, 0x4d47_5647_5552_0001,
        &[(4096, 6656), (6656, 19968), (39936, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_ffn_gate_up_vs_cpu_ref");
}

unsafe fn mg_vfy_qgate_lgrf(w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(w0, w1, x, y0, y1, m, nr, nc) }
}
unsafe fn mg_vfy_gate_up_lgrf(w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(w0, w1, x, y0, y1, m, nr, nc) }
}

/// `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf` (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp, the entry the
/// muse verify forward calls): two 4096 x 6656 weights, m rows; contract `mg_vfy_ref_check` (the declines include the
/// outputs not 4-byte aligned, which the LGRF entry declines before its fallback).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf_vs_cpu_ref() {
    mg_vfy_ref_check("MGVQGL", mg_vfy_qgate_lgrf, 2, 4096, 6656, 0x4d47_5651_4752_0001,
        &[(6656, 4096), (19968, 6656), (8192, 6656), (4096, 4096)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf` (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp, the entry the
/// muse verify forward calls): two 19968 x 6656 weights, m rows; contract `mg_vfy_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf_vs_cpu_ref() {
    mg_vfy_ref_check("MGVGUL", mg_vfy_gate_up_lgrf, 2, 19968, 6656, 0x4d47_5647_5552_0001,
        &[(4096, 6656), (6656, 19968), (39936, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf_vs_cpu_ref");
}

unsafe fn mg_vfy_attn_out_lgrf(w0: *const u8, _w1: *const u8, x: *const f32, y0: *mut f32, _y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(w0, x, y0, m, nr, nc) }
}
unsafe fn mg_vfy_down_lgrf(w0: *const u8, _w1: *const u8, x: *const f32, y0: *mut f32, _y1: *mut f32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(w0, x, y0, m, nr, nc) }
}

/// `laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf` (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp, the entry the
/// muse verify forward calls): one 6656 x 4096 weight, m rows; contract `mg_vfy_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_attn_out_lgrf_vs_cpu_ref() {
    mg_vfy_ref_check("MGVAOL", mg_vfy_attn_out_lgrf, 1, 6656, 4096, 0x4d47_5641_4f52_0001,
        &[(4096, 6656), (6656, 19968), (6656, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_attn_out_lgrf_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf` (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp, the entry the
/// muse verify forward calls): one 6656 x 19968 weight, m rows; contract `mg_vfy_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_ffn_down_lgrf_vs_cpu_ref() {
    mg_vfy_ref_check("MGVDNL", mg_vfy_down_lgrf, 1, 6656, 19968, 0x4d47_5644_4e52_0001,
        &[(19968, 6656), (6656, 4096), (6656, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_ffn_down_lgrf_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_ffn_down`: one 6656 x 19968 weight, m rows; contract `mg_vfy_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_ffn_down_vs_cpu_ref() {
    mg_vfy_ref_check("MGVDN", mg_vfy_down, 1, 6656, 19968, 0x4d47_5644_4e52_0001,
        &[(19968, 6656), (6656, 4096), (6656, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_ffn_down_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer IQ3_XXS m-row verify GEMVs on DPAS (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp, LGRF lib): the
// same four shapes, m = 1..16, their own numerics class (x split into exact-scaled fp16 high / low parts, fixed-order
// block and slice combines), so the gate is an element-wise error bound against an f64 reference, not bit equality to
// the AR decode entries. Row invariance over every m and R2R: tests/gpu_muse_glimmer_verify_rows_test.rs and
// tests/gpu_r2r_determinism_test.rs.
// ---------------------------------------------------------------------------

/// One DPAS verify entry under test: `call(w0, w1, x, y0, y1, scratch, scratch_floats, m, nrows, ncols)`; single-weight
/// entries ignore w1 / y1, every entry but ffn down ignores the scratch pair.
type MgVfyDpCall = unsafe fn(*const u8, *const u8, *const f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32;

/// The ffn down DPAS scratch the engine must pass: three K-slice planes of 16 x 6656 floats.
const MG_VFY_DP_SCRATCH: usize = 3 * 16 * 6656;

/// Shared contract of the four DPAS verify reference tests. On `nw` seeded synthetic IQ3_XXS weights
/// (`mg_iq3_synth_weight`) of shape `nr` x `nc` and 16 input rows (row r uniform in [-2, 2) x 10^(r % 6 - 3), so the
/// rows span 1e-3 .. 1e2, and every column k with k % 97 == r scaled by 40: outlier columns), the tolerance is stated
/// before the run: every output element at m in {1, 5, 8, 16} satisfies |y - exact| <= 2^-19 x sum_k |w_k x_k| against
/// an f64 dot of the exact dequantized weights (`iq3_xxs_dequant_row_ref`, exact in f32 for these weights), is finite,
/// and is bit-identical to the same row of the m = 16 launch; the words past m * nrows of each output keep their
/// sentinel (the ffn down scratch is the entry's workspace and is not checked after a launch). Declined
/// arguments (each shape in `bad_shapes`, m in {0, -1, 17}, nrows or ncols <= 0, each pointer null, a weight or input
/// pointer not 4-byte aligned, an output 4-byte but not 16-byte aligned; ffn down also a null scratch, a scratch not
/// 4-byte aligned and a scratch one float short) return -1 and leave the sentinel-filled outputs and scratch untouched.
fn mg_vfy_dpas_ref_check(tag: &str, call: MgVfyDpCall, nw: usize, nr: usize, nc: usize, seed: u64, bad_shapes: &[(i32, i32)]) {
    let _serial = MG_VFY_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());  // dropped after `gpu`
    let gpu = GpuDevice::init().expect("GPU init");
    const MM: usize = 16;
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_beef;
    let tol = 2f64.powi(-19);
    let mut st = seed;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let rb = (nc / 256) * IQ3XXS_BB;
    let wh: Vec<Vec<u8>> = (0..nw).map(|_| mg_iq3_synth_weight(nr, nc, &mut next)).collect();
    if nw == 2 { assert_ne!(wh[0], wh[1], "{tag}: the two synthetic weights must differ"); }
    let mut xh = vec![0f32; MM * nc];
    for r in 0..MM {
        let mag = 10f32.powi(r as i32 % 6 - 3);
        for k in 0..nc {
            let mut v = ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0 * mag;
            if k % 97 == r { v *= 40.0; }
            xh[r * nc + k] = v;
        }
    }
    // f64 reference and sum |w x| per (row, column), threads over the weight rows.
    let refs: Vec<(Vec<f64>, Vec<f64>)> = wh.iter().map(|w| {
        let mut exact = vec![0f64; MM * nr];
        let mut absum = vec![0f64; MM * nr];
        let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(32);
        let chunk = nr.div_ceil(nt);
        let parts: Vec<(usize, Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..nt).map(|i| {
                let (w, xh) = (&w, &xh);
                s.spawn(move || {
                    let (lo, hi) = (i * chunk, ((i + 1) * chunk).min(nr));
                    let mut e = vec![0f64; MM * (hi.saturating_sub(lo))];
                    let mut a = vec![0f64; MM * (hi.saturating_sub(lo))];
                    let mut wrow = vec![0f32; nc];
                    for n in lo..hi {
                        iq3_xxs_dequant_row_ref(&w[n * rb..(n + 1) * rb], &mut wrow);
                        for r in 0..MM {
                            let (mut sv, mut av) = (0f64, 0f64);
                            for (p, q) in wrow.iter().zip(xh[r * nc..(r + 1) * nc].iter()) {
                                let t = *p as f64 * *q as f64;
                                sv += t;
                                av += t.abs();
                            }
                            e[(n - lo) * MM + r] = sv;
                            a[(n - lo) * MM + r] = av;
                        }
                    }
                    (lo, e, a)
                })
            }).collect();
            hs.into_iter().map(|h| h.join().expect("ref thread")).collect()
        });
        for (lo, e, a) in parts {
            for j in 0..e.len() / MM {
                for r in 0..MM {
                    exact[r * nr + lo + j] = e[j * MM + r];
                    absum[r * nr + lo + j] = a[j * MM + r];
                }
            }
        }
        (exact, absum)
    }).collect();

    let d_w: Vec<_> = wh.iter().map(|h| {
        let d = gpu.alloc::<u8>(h.len()).expect("alloc w");
        d.copy_from_host(h).expect("h2d w");
        d
    }).collect();
    let d_x = gpu.alloc::<f32>(MM * nc).expect("alloc x");
    d_x.copy_from_host(&xh).expect("h2d x");
    let d_y: Vec<_> = (0..nw).map(|_| gpu.alloc::<f32>(MM * nr + PAD).expect("alloc y")).collect();
    let d_s = gpu.alloc::<f32>(MG_VFY_DP_SCRATCH).expect("alloc scratch");
    let sentinel = vec![f32::from_bits(SENT); MM * nr + PAD];
    let s_sentinel = vec![f32::from_bits(SENT); MG_VFY_DP_SCRATCH];
    let read = |d: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize| {
        let mut h = vec![0f32; n];
        d.copy_to_host(&mut h).expect("d2h");
        h
    };
    let (wp0, wp1) = (d_w[0].as_ptr(), d_w[nw - 1].as_ptr());
    let (yp0, yp1) = (d_y[0].as_mut_ptr(), d_y[nw - 1].as_mut_ptr());
    let (xp, sp, sn) = (d_x.as_ptr(), d_s.as_mut_ptr(), MG_VFY_DP_SCRATCH as i32);
    let (nri, nci) = (nr as i32, nc as i32);

    let mut base: Vec<Vec<f32>> = Vec::new();
    for &m in &[16usize, 1, 5, 8] {
        for d in &d_y { d.copy_from_host(&sentinel).expect("h2d sentinel"); }
        let rc = unsafe { call(wp0, wp1, xp, yp0, yp1, sp, sn, m as i32, nri, nci) };
        assert_eq!(rc, 0, "{tag} m={m}: rc {rc}");
        gpu.sync();
        for s in 0..nw {
            let got = read(&d_y[s], MM * nr + PAD);
            let touched = got[m * nr..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(touched, 0, "{tag} m={m} out{s}: {touched} words past m * nrows written");
            let (exact, absum) = (&refs[s].0, &refs[s].1);
            let (mut worst, mut over, mut relrow) = (0f64, 0usize, 0f64);
            for r in 0..m {
                let (mut en, mut mx) = (0f64, 0f64);
                for n in 0..nr {
                    let i = r * nr + n;
                    let a = got[i] as f64;
                    assert!(a.is_finite(), "{tag} m={m} out{s}: row {r} col {n} not finite");
                    let dn = (a - exact[i]).abs();
                    if !(dn <= tol * absum[i]) { over += 1; }
                    if absum[i] > 0.0 { worst = worst.max(dn / absum[i]); }
                    en = en.max(dn);
                    mx = mx.max(exact[i].abs());
                }
                relrow = relrow.max(en / mx.max(1e-300));
            }
            println!("{tag} m={m} out{s}: max err/sum|wx|={worst:.3e} (tol {tol:.3e}) worst-row maxerr/max|exact|={relrow:.3e} over_tol={over}");
            assert_eq!(over, 0, "{tag} m={m} out{s}: {over} elements over 2^-19 x sum|wx| (worst ratio {worst:e})");
            if m == 16 {
                base.push(got);
            } else {
                let d = got[..m * nr].iter().zip(&base[s][..m * nr]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                assert_eq!(d, 0, "{tag} m={m} out{s}: {d} words differ from the same rows of the m=16 launch");
            }
        }
    }
    println!("{tag}: m in {{1, 5, 8}} rows bit-identical to the m=16 rows, sentinel past m*nrows intact");

    type Case = (String, *const u8, *const u8, *const f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32);
    let mut cases: Vec<Case> = Vec::new();
    for &(a, b) in bad_shapes { cases.push((format!("{a}x{b}"), wp0, wp1, xp, yp0, yp1, sp, sn, 3, a, b)); }
    for m in [0, -1, 17] { cases.push((format!("m{m}"), wp0, wp1, xp, yp0, yp1, sp, sn, m, nri, nci)); }
    cases.push(("nrows0".into(), wp0, wp1, xp, yp0, yp1, sp, sn, 3, 0, nci));
    cases.push(("ncols0".into(), wp0, wp1, xp, yp0, yp1, sp, sn, 3, nri, 0));
    cases.push(("null_weight0".into(), std::ptr::null(), wp1, xp, yp0, yp1, sp, sn, 3, nri, nci));
    cases.push(("null_input".into(), wp0, wp1, std::ptr::null(), yp0, yp1, sp, sn, 3, nri, nci));
    cases.push(("null_output0".into(), wp0, wp1, xp, std::ptr::null_mut(), yp1, sp, sn, 3, nri, nci));
    unsafe {
        cases.push(("weight0_unaligned".into(), wp0.add(1), wp1, xp, yp0, yp1, sp, sn, 3, nri, nci));
        cases.push(("input_unaligned".into(), wp0, wp1, (xp as *const u8).add(2) as *const f32, yp0, yp1, sp, sn, 3, nri, nci));
        cases.push(("output0_not16".into(), wp0, wp1, xp, yp0.add(1), yp1, sp, sn, 3, nri, nci));
        if nw == 2 {
            cases.push(("null_weight1".into(), wp0, std::ptr::null(), xp, yp0, yp1, sp, sn, 3, nri, nci));
            cases.push(("null_output1".into(), wp0, wp1, xp, yp0, std::ptr::null_mut(), sp, sn, 3, nri, nci));
            cases.push(("weight1_unaligned".into(), wp0, wp1.add(2), xp, yp0, yp1, sp, sn, 3, nri, nci));
            cases.push(("output1_not16".into(), wp0, wp1, xp, yp0, yp1.add(2), sp, sn, 3, nri, nci));
        } else if nc == 19968 {
            cases.push(("null_scratch".into(), wp0, wp1, xp, yp0, yp1, std::ptr::null_mut(), sn, 3, nri, nci));
            cases.push(("scratch_unaligned".into(), wp0, wp1, xp, yp0, yp1, (sp as *mut u8).add(2) as *mut f32, sn, 3, nri, nci));
            cases.push(("scratch_short".into(), wp0, wp1, xp, yp0, yp1, sp, sn - 1, 3, nri, nci));
            cases.push(("scratch_negative".into(), wp0, wp1, xp, yp0, yp1, sp, -1, 3, nri, nci));
        }
    }
    for (name, w0p, w1p, x, y0, y1, s, slen, m, a, b) in cases {
        for d in &d_y { d.copy_from_host(&sentinel).expect("h2d sentinel"); }
        d_s.copy_from_host(&s_sentinel).expect("h2d scratch sentinel");
        let rc = unsafe { call(w0p, w1p, x, y0, y1, s, slen, m, a, b) };
        gpu.sync();
        assert_eq!(rc, -1, "{tag} decline {name}: rc {rc}");
        let touched: usize = d_y.iter().map(|d| read(d, MM * nr + PAD).iter().filter(|v| v.to_bits() != SENT).count()).sum();
        let s_touched = read(&d_s, MG_VFY_DP_SCRATCH).iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched + s_touched, 0, "{tag} decline {name}: {touched} output and {s_touched} scratch words written");
        println!("{tag} decline {name}: rc {rc}, outputs and scratch untouched");
    }
}

unsafe fn mg_vfy_qgate_dpas(w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32, _s: *mut f32, _sn: i32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(w0, w1, x, y0, y1, m, nr, nc) }
}
unsafe fn mg_vfy_gate_up_dpas(w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32, _s: *mut f32, _sn: i32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(w0, w1, x, y0, y1, m, nr, nc) }
}
unsafe fn mg_vfy_attn_out_dpas(w0: *const u8, _w1: *const u8, x: *const f32, y0: *mut f32, _y1: *mut f32, _s: *mut f32, _sn: i32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(w0, x, y0, m, nr, nc) }
}
unsafe fn mg_vfy_down_dpas(w0: *const u8, _w1: *const u8, x: *const f32, y0: *mut f32, _y1: *mut f32, s: *mut f32, sn: i32, m: i32, nr: i32, nc: i32) -> i32 {
    unsafe { laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(w0, x, y0, s, sn, m, nr, nc) }
}

/// `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf`: two 4096 x 6656 weights; contract `mg_vfy_dpas_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf_vs_cpu_ref() {
    mg_vfy_dpas_ref_check("MGVQGD", mg_vfy_qgate_dpas, 2, 4096, 6656, 0x4d47_5651_4744_0001,
        &[(6656, 4096), (19968, 6656), (8192, 6656), (4096, 4096)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf`: two 19968 x 6656 weights; contract `mg_vfy_dpas_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf_vs_cpu_ref() {
    mg_vfy_dpas_ref_check("MGVGUD", mg_vfy_gate_up_dpas, 2, 19968, 6656, 0x4d47_5647_5544_0001,
        &[(4096, 6656), (6656, 19968), (39936, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf`: one 6656 x 4096 weight; contract `mg_vfy_dpas_ref_check`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf_vs_cpu_ref() {
    mg_vfy_dpas_ref_check("MGVAOD", mg_vfy_attn_out_dpas, 1, 6656, 4096, 0x4d47_5641_4f44_0001,
        &[(4096, 6656), (6656, 19968), (6656, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf_vs_cpu_ref");
}

/// `laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf`: one 6656 x 19968 weight, scratch of 3 x 16 x 6656 floats;
/// contract `mg_vfy_dpas_ref_check` (declines include a null, unaligned or short scratch).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf_vs_cpu_ref() {
    mg_vfy_dpas_ref_check("MGVDND", mg_vfy_down_dpas, 1, 6656, 19968, 0x4d47_5644_4e44_0001,
        &[(19968, 6656), (6656, 4096), (6656, 6656)]);
    println!("*** PASS *** test_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer Q4_K lm_head m-row verify (`laiath_muse_glimmer_verify_q4k_lm_head`,
// esimd_muse_glimmer_verify_kv_head.cpp): 202048 x 6656 SoA planes, m = 1..16 rows, rows invariant in m, within 1e-5 of the m = 1
// lm_head entry. The K/V projections reuse `laiath_q8_0_matvec_decode_m_soa` (its own reference test above).
// ---------------------------------------------------------------------------

/// Contract: on seeded random SoA planes at the served shape (as `test_muse_glimmer_q4k_lm_head_m1_soa_vs_cpu_ref`) and
/// m = 5 input rows in [-2, 2) (m = 5 runs one 8-row chunk with 3 clamped load rows), every output element is within
/// |y - exact| / sum|t| <= 1e-5 of a host f64 dot of the f32-dequantized row, cosine >= 0.9999 per input row; the
/// output words past 5 * nrows keep their sentinel. Declined arguments (m 0 / 17, nrows 202047, ncols 6400, null qs,
/// qs not 16-byte or input not 16-byte aligned) return -1 with the output untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_kv_head_vs_cpu_ref() {
    use laiath_kernels::dequant::laiath_muse_glimmer_verify_q4k_lm_head as mg_vlm;
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 202048;
    const NC: usize = 6656;
    const BPR: usize = NC / 256;
    const NBLK: usize = NR * BPR;
    const M: usize = 5;
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_beef;
    let mut st = 0x4d47_564c_4d52_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let d: Vec<u16> = (0..NBLK).map(|_| half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let dm: Vec<u16> = (0..NBLK).map(|_| half::f16::from_f32(1e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let mut sc = vec![0u8; NBLK * 12];
    let mut qs = vec![0u8; NBLK * 128];
    for c in sc.chunks_exact_mut(8).chain(qs.chunks_exact_mut(8)) { c.copy_from_slice(&next().to_le_bytes()); }
    let x: Vec<f32> = (0..M * NC).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    let dd = gpu.alloc::<u16>(NBLK).expect("alloc d");
    dd.copy_from_host(&d).expect("h2d d");
    let dmn = gpu.alloc::<u16>(NBLK).expect("alloc dmin");
    dmn.copy_from_host(&dm).expect("h2d dmin");
    let dsc = gpu.alloc::<u8>(sc.len()).expect("alloc sc");
    dsc.copy_from_host(&sc).expect("h2d sc");
    let dqs = gpu.alloc::<u8>(qs.len() + 64).expect("alloc qs");
    dqs.copy_from_host(&qs).expect("h2d qs");
    let dx = gpu.alloc::<f32>(M * NC + 16).expect("alloc x");
    dx.copy_from_host(&x).expect("h2d x");
    let dy = gpu.alloc::<f32>(M * NR + PAD).expect("alloc y");
    let sentinel = vec![f32::from_bits(SENT); M * NR + PAD];
    dy.copy_from_host(&sentinel).expect("h2d sentinel");
    let (pd, pm, ps, pq) = (dd.as_ptr() as *const u8, dmn.as_ptr() as *const u8, dsc.as_ptr(), dqs.as_ptr());
    let rc = unsafe { mg_vlm(pd, pm, ps, pq, dx.as_ptr(), dy.as_mut_ptr(), M as i32, NR as i32, NC as i32) };
    assert_eq!(rc, 0, "mgvlm rc {rc}");
    gpu.sync();
    let mut got = vec![0f32; M * NR + PAD];
    dy.copy_to_host(&mut got).expect("d2h y");
    let bad_sent = got[M * NR..].iter().filter(|v| v.to_bits() != SENT).count();
    assert_eq!(bad_sent, 0, "mgvlm: {bad_sent} words past m * nrows written");
    // Host reference, row-parallel: per weight row, (exact, sum|t|) for each of the M input rows.
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let chunk = NR.div_ceil(nt);
    let mut refs = vec![[(0f64, 0f64); M]; NR];
    std::thread::scope(|s| {
        for (ci, o) in refs.chunks_mut(chunk).enumerate() {
            let (d, dm, sc, qs, x) = (&d, &dm, &sc, &qs, &x);
            s.spawn(move || {
                let mut w = vec![0f32; NC];
                for (ri, slot) in o.iter_mut().enumerate() {
                    let row = ci * chunk + ri;
                    for b in 0..BPR {
                        let bi = row * BPR + b;
                        let (dv, mv) = (half::f16::from_bits(d[bi]).to_f32(), half::f16::from_bits(dm[bi]).to_f32());
                        let q = &sc[bi * 12..bi * 12 + 12];
                        for j in 0..8usize {
                            let (s6, m6) = if j < 4 {
                                (q[j] & 63, q[j + 4] & 63)
                            } else {
                                ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
                            };
                            for l in 0..32usize {
                                let by = qs[bi * 128 + (j / 2) * 32 + l];
                                let nib = if j % 2 == 0 { by & 0xF } else { by >> 4 };
                                w[b * 256 + j * 32 + l] = dv * s6 as f32 * nib as f32 - mv * m6 as f32;
                            }
                        }
                    }
                    for (t, sl) in slot.iter_mut().enumerate() {
                        let xr = &x[t * NC..(t + 1) * NC];
                        let (mut exact, mut mag) = (0f64, 0f64);
                        for k in 0..NC {
                            let p = w[k] as f64 * xr[k] as f64;
                            exact += p;
                            mag += p.abs();
                        }
                        *sl = (exact, mag);
                    }
                }
            });
        }
    });
    for t in 0..M {
        let (mut dot, mut ng, mut nw, mut rel, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for row in 0..NR {
            let (exact, mag) = refs[row][t];
            let y = got[t * NR + row] as f64;
            assert!(y.is_finite(), "mgvlm input row {t} row {row} not finite");
            let e = (y - exact).abs() / mag.max(1e-30);
            assert!(e <= 1e-5, "mgvlm input row {t} row {row}: |y-exact|/sum|t| {e:e} (y {y}, exact {exact})");
            rel = rel.max(e);
            max_abs = max_abs.max((y - exact).abs());
            dot += y * exact;
            ng += y * y;
            nw += exact * exact;
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        assert!(cos >= 0.9999, "mgvlm input row {t}: cosine {cos}");
        println!("MGVLM m={M} input row {t} {NR}x{NC} cos={cos:.9} rel={rel:.3e} max_abs={max_abs:.3e}");
    }
    let y = dy.as_mut_ptr();
    let xin = dx.as_ptr();
    let declines: [(&str, *const u8, *const f32, i32, i32, i32); 7] = [
        ("m_0", pq, xin, 0, NR as i32, NC as i32),
        ("m_17", pq, xin, 17, NR as i32, NC as i32),
        ("nrows_202047", pq, xin, M as i32, NR as i32 - 1, NC as i32),
        ("ncols_6400", pq, xin, M as i32, NR as i32, 6400),
        ("null_qs", std::ptr::null(), xin, M as i32, NR as i32, NC as i32),
        ("qs_plus8", unsafe { pq.add(8) }, xin, M as i32, NR as i32, NC as i32),
        ("input_plus4b", pq, unsafe { xin.add(1) }, M as i32, NR as i32, NC as i32),
    ];
    for &(name, q, xi, m, n, k) in &declines {
        dy.copy_from_host(&sentinel).expect("h2d sentinel");
        let rc = unsafe { mg_vlm(pd, pm, ps, q, xi, y, m, n, k) };
        assert_eq!(rc, -1, "mgvlm decline {name}: rc {rc}");
        gpu.sync();
        let mut h = vec![0f32; M * NR + PAD];
        dy.copy_to_host(&mut h).expect("d2h");
        let touched = h.iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "mgvlm decline {name}: {touched} output words written");
        println!("MGVLM decline {name}: rc {rc}, output untouched");
    }
    println!("*** PASS *** test_muse_glimmer_verify_kv_head_vs_cpu_ref");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer m-row verify attention (`laiath_muse_glimmer_verify_attn_gated_lgrf`, LGRF lib,
// sycl/esimd_muse_glimmer_verify_attn_gated_lgrf.cpp): rows r in 0..m at positions pos_start + r, 32/2/128, page 64,
// window 0 or 2048, sigmoid gate.
// ---------------------------------------------------------------------------

/// Muse-Glimmer verify attention vs the f64 CPU reference (`mgda_reference` per row): m = 5 at pos_start 4000 and
/// 8190 (rows across 8192, the multi-page chunk switch of global rows) with window 2048 and 0, every row cos >=
/// 0.9999 and relmax <= 2e-3 (bf16 P), two runs bit-identical with NaN-poisoned part buffers, dst words past m rows untouched.
/// Declined arguments (m 0 / 17, head counts, head_dim, page, window, null gate, pos_start -1, pos_start + m past
/// 131072, part_slots one short, misaligned q) return -1 with dst untouched; part_slots exactly m * 32 * nchg serves.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_attn_vs_cpu_ref() {
    use laiath_kernels::attention::laiath_muse_glimmer_verify_attn_gated_lgrf as mg_va;
    const M: usize = 5;
    const ROW: usize = 32 * 128;
    const BLOCKS: usize = 200;
    const NPG: usize = 160; // 10240 positions
    const SLOTS: usize = M * 4096;
    const SENT: u32 = 0x7fc0_beef;
    let gpu = GpuDevice::init().expect("GPU init");
    let (hd, page) = (128usize, 64usize);
    let mut s = 0x6d67_7661_7265_6631u64;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let mut gauss = move || {
        let a = ((next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let b = (next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    };
    let bf = |v: f64| -> u16 { let u = (v as f32).to_bits(); ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16 };
    let u: Vec<f64> = (0..2 * hd).map(|_| gauss()).collect();
    let mut q = vec![0f32; M * ROW];
    for r in 0..M {
        for h in 0..32 {
            for d in 0..hd { q[r * ROW + h * hd + d] = (1.5 * u[(h / 16) * hd + d] + gauss()) as f32; }
        }
    }
    let gate: Vec<f32> = (0..M * ROW).map(|_| (1.5 * gauss()) as f32).collect();
    let mut k: Vec<u16> = (0..BLOCKS * page * 2 * hd).map(|_| bf(gauss())).collect();
    let v: Vec<u16> = (0..BLOCKS * page * 2 * hd).map(|_| bf(gauss())).collect();
    let bt: Vec<i32> = (0..NPG as i32).map(|i| (i * 37 + 11) % BLOCKS as i32).collect();
    // hot keys on the tested blocks and on the window edges of their rows
    for pos in (1950..1960).chain(4000..4006).chain(6140..6150).chain(8190..8196) {
        let row = bt[pos / page] as usize * page + pos % page;
        for g in 0..2 {
            for d in 0..hd { k[(row * 2 + g) * hd + d] = bf(0.25 * u[g * hd + d] + 0.1 * gauss()); }
        }
    }
    let d_q = gpu.alloc::<f32>(q.len() + 4).expect("alloc");
    let d_g = gpu.alloc::<f32>(gate.len()).expect("alloc");
    let d_k = gpu.alloc::<u16>(k.len()).expect("alloc");
    let d_v = gpu.alloc::<u16>(v.len()).expect("alloc");
    let d_bt = gpu.alloc::<i32>(bt.len()).expect("alloc");
    let d_po = gpu.alloc::<f32>(SLOTS * hd).expect("alloc");
    let d_pm = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_pl = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_dst = gpu.alloc::<f32>((M + 1) * ROW).expect("alloc");
    let mut qpad = q.clone();
    qpad.extend_from_slice(&[0f32; 4]);
    d_q.copy_from_host(&qpad).expect("h2d");
    d_g.copy_from_host(&gate).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_bt.copy_from_host(&bt).expect("h2d");
    let (nan_po, nan_s) = (vec![f32::NAN; SLOTS * hd], vec![f32::NAN; SLOTS]);
    let sentinel = vec![f32::from_bits(SENT); (M + 1) * ROW];
    let scale = 1.0f32 / (hd as f32).sqrt();
    let call = |qp: *const f32, slots: i32, m: i32, nq: i32, nkv: i32, hdim: i32, pos: i32, pg: i32, win: i32, g: *const f32|
        -> (i32, Vec<f32>) {
        d_po.copy_from_host(&nan_po).expect("h2d");
        d_pm.copy_from_host(&nan_s).expect("h2d");
        d_pl.copy_from_host(&nan_s).expect("h2d");
        d_dst.copy_from_host(&sentinel).expect("h2d");
        let rc = unsafe {
            mg_va(qp, d_dst.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), slots, m, nq, nkv, hdim,
                scale, pos, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), pg, win, g)
        };
        gpu.sync();
        let mut h = vec![0f32; (M + 1) * ROW];
        d_dst.copy_to_host(&mut h).expect("d2h");
        (rc, h)
    };
    let (qp, gp) = (d_q.as_ptr(), d_g.as_ptr());
    for &pos in &[4000usize, 8190] {
        for &win in &[2048usize, 0] {
            let (rc, first) = call(qp, SLOTS as i32, M as i32, 32, 2, 128, pos as i32, 64, win as i32, gp);
            assert_eq!(rc, 0, "mgva pos={pos} win={win}: rc {rc}");
            assert!(first[M * ROW..].iter().all(|x| x.to_bits() == SENT), "mgva pos={pos} win={win}: wrote past m rows");
            let (rc2, second) = call(qp, SLOTS as i32, M as i32, 32, 2, 128, pos as i32, 64, win as i32, gp);
            assert_eq!(rc2, 0);
            assert!(first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()), "mgva pos={pos} win={win}: R2R");
            for r in 0..M {
                let refv = mgda_reference(&q[r * ROW..(r + 1) * ROW], &gate[r * ROW..(r + 1) * ROW], &k, &v, &bt, pos + r + 1, win);
                let got = &first[r * ROW..(r + 1) * ROW];
                let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for (a, b) in got.iter().zip(&refv) {
                    let a = *a as f64;
                    gr += a * b; g2 += a * a; r2 += b * b;
                    mx = mx.max((a - b).abs()); rmax = rmax.max(b.abs());
                }
                let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
                let rel = mx / rmax.max(1e-30);
                println!("MGVA pos={pos} win={win} row={r} cos={cos:.8} relmax={rel:.3e}");
                assert!(cos >= 0.9999 && rel <= 2e-3, "mgva pos={pos} win={win} row={r}: cos {cos} relmax {rel}");
            }
        }
    }
    // pos 8190, m 5, global: the rows reach attend 8195 (129 pages -> 65 chunks of 2), so nchg = 128 (row 1, attend
    // 8192) and the call needs exactly 5 * 32 * 128 slots.
    let need_8190 = (M * 32 * 128) as i32;
    type Decl = (&'static str, *const f32, i32, i32, i32, i32, i32, i32, i32, i32, *const f32);
    let declines: [Decl; 13] = [
        ("m 0", qp, SLOTS as i32, 0, 32, 2, 128, 4000, 64, 2048, gp),
        ("m 17", qp, SLOTS as i32, 17, 32, 2, 128, 4000, 64, 2048, gp),
        ("n_q_heads 16", qp, SLOTS as i32, M as i32, 16, 2, 128, 4000, 64, 2048, gp),
        ("n_kv_heads 4", qp, SLOTS as i32, M as i32, 32, 4, 128, 4000, 64, 2048, gp),
        ("head_dim 256", qp, SLOTS as i32, M as i32, 32, 2, 256, 4000, 64, 2048, gp),
        ("page 32", qp, SLOTS as i32, M as i32, 32, 2, 128, 4000, 32, 2048, gp),
        ("window 1024", qp, SLOTS as i32, M as i32, 32, 2, 128, 4000, 64, 1024, gp),
        ("gate null", qp, SLOTS as i32, M as i32, 32, 2, 128, 4000, 64, 2048, std::ptr::null()),
        ("pos_start -1", qp, SLOTS as i32, M as i32, 32, 2, 128, -1, 64, 0, gp),
        ("pos_start + m 131073", qp, SLOTS as i32, M as i32, 32, 2, 128, 131073 - M as i32, 64, 0, gp),
        ("part_slots one short", qp, need_8190 - 1, M as i32, 32, 2, 128, 8190, 64, 0, gp),
        ("part_slots exact serves", qp, need_8190, M as i32, 32, 2, 128, 8190, 64, 0, gp),
        ("q misaligned", unsafe { qp.add(1) }, SLOTS as i32, M as i32, 32, 2, 128, 4000, 64, 2048, gp),
    ];
    for &(name, qq, slots, m, nq, nkv, hdim, pos, pg, win, g) in &declines {
        let (rc, h) = call(qq, slots, m, nq, nkv, hdim, pos, pg, win, g);
        if name.ends_with("serves") {
            assert_eq!(rc, 0, "mgva {name}: rc {rc}");
            println!("MGVA {name}: rc 0");
            continue;
        }
        assert_eq!(rc, -1, "mgva decline {name}: rc {rc}");
        assert!(h.iter().all(|x| x.to_bits() == SENT), "mgva decline {name}: dst written");
        println!("MGVA decline {name}: rc -1, dst untouched");
    }
    println!("*** PASS *** test_muse_glimmer_verify_attn_vs_cpu_ref");
}

/// Muse-Glimmer verify attention with the chunk K / V shared by the rows
/// (`laiath_muse_glimmer_verify_attn_rows_gated_lgrf`, sycl/esimd_muse_glimmer_verify_attn_rows_gated_lgrf.cpp) vs the
/// f64 CPU reference (`mgda_reference` per row): m = 8 (several rows per work-group) and m = 5 (one row per
/// work-group) at pos_start 4000 and 8188 (rows across 8192, the multi-page chunk switch of global rows, so one launch
/// holds rows of two chunk sizes), window 2048 and 0: every row cos >= 0.9999 and relmax <= 2e-3 and bit-equal to the
/// first entry (`laiath_muse_glimmer_verify_attn_gated_lgrf`) at the same m, two runs bit-identical with NaN-poisoned
/// part buffers, dst words past m rows untouched. The first entry's declined arguments return -1 here too with dst
/// untouched; part_slots exactly m * 32 * nchg serves.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_attn_rows_vs_cpu_ref() {
    use laiath_kernels::attention::laiath_muse_glimmer_verify_attn_gated_lgrf as mg_va;
    use laiath_kernels::attention::laiath_muse_glimmer_verify_attn_rows_gated_lgrf as mg_vr;
    const M: usize = 8;
    const ROW: usize = 32 * 128;
    const BLOCKS: usize = 200;
    const NPG: usize = 160; // 10240 positions
    const SLOTS: usize = M * 4096;
    const SENT: u32 = 0x7fc0_beef;
    let gpu = GpuDevice::init().expect("GPU init");
    let (hd, page) = (128usize, 64usize);
    let mut s = 0x6d67_7672_7265_6632u64;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let mut gauss = move || {
        let a = ((next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let b = (next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    };
    let bf = |v: f64| -> u16 { let u = (v as f32).to_bits(); ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16 };
    let u: Vec<f64> = (0..2 * hd).map(|_| gauss()).collect();
    let mut q = vec![0f32; M * ROW];
    for r in 0..M {
        for h in 0..32 {
            for d in 0..hd { q[r * ROW + h * hd + d] = (1.5 * u[(h / 16) * hd + d] + gauss()) as f32; }
        }
    }
    let gate: Vec<f32> = (0..M * ROW).map(|_| (1.5 * gauss()) as f32).collect();
    let mut k: Vec<u16> = (0..BLOCKS * page * 2 * hd).map(|_| bf(gauss())).collect();
    let v: Vec<u16> = (0..BLOCKS * page * 2 * hd).map(|_| bf(gauss())).collect();
    let bt: Vec<i32> = (0..NPG as i32).map(|i| (i * 37 + 11) % BLOCKS as i32).collect();
    // hot keys on the tested blocks and on the window edges of their rows
    for pos in (1950..1962).chain(4000..4008).chain(6140..6150).chain(8188..8196) {
        let row = bt[pos / page] as usize * page + pos % page;
        for g in 0..2 {
            for d in 0..hd { k[(row * 2 + g) * hd + d] = bf(0.25 * u[g * hd + d] + 0.1 * gauss()); }
        }
    }
    let d_q = gpu.alloc::<f32>(q.len() + 4).expect("alloc");
    let d_g = gpu.alloc::<f32>(gate.len()).expect("alloc");
    let d_k = gpu.alloc::<u16>(k.len()).expect("alloc");
    let d_v = gpu.alloc::<u16>(v.len()).expect("alloc");
    let d_bt = gpu.alloc::<i32>(bt.len()).expect("alloc");
    let d_po = gpu.alloc::<f32>(SLOTS * hd).expect("alloc");
    let d_pm = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_pl = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_dst = gpu.alloc::<f32>((M + 1) * ROW).expect("alloc");
    let mut qpad = q.clone();
    qpad.extend_from_slice(&[0f32; 4]);
    d_q.copy_from_host(&qpad).expect("h2d");
    d_g.copy_from_host(&gate).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_bt.copy_from_host(&bt).expect("h2d");
    let (nan_po, nan_s) = (vec![f32::NAN; SLOTS * hd], vec![f32::NAN; SLOTS]);
    let sentinel = vec![f32::from_bits(SENT); (M + 1) * ROW];
    let scale = 1.0f32 / (hd as f32).sqrt();
    type Entry = unsafe fn(*const f32, *mut f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, f32, i32,
        *const u16, *const u16, *const i32, i32, i32, *const f32) -> i32;
    let call = |f: Entry, qp: *const f32, slots: i32, m: i32, nq: i32, nkv: i32, hdim: i32, pos: i32, pg: i32, win: i32,
                g: *const f32| -> (i32, Vec<f32>) {
        d_po.copy_from_host(&nan_po).expect("h2d");
        d_pm.copy_from_host(&nan_s).expect("h2d");
        d_pl.copy_from_host(&nan_s).expect("h2d");
        d_dst.copy_from_host(&sentinel).expect("h2d");
        let rc = unsafe {
            f(qp, d_dst.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), slots, m, nq, nkv, hdim,
                scale, pos, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), pg, win, g)
        };
        gpu.sync();
        let mut h = vec![0f32; (M + 1) * ROW];
        d_dst.copy_to_host(&mut h).expect("d2h");
        (rc, h)
    };
    let (qp, gp) = (d_q.as_ptr(), d_g.as_ptr());
    for &m in &[M, 5] {
        for &pos in &[4000usize, 8188] {
            for &win in &[2048usize, 0] {
                let tag = format!("mgvr m={m} pos={pos} win={win}");
                let (rc, first) = call(mg_vr, qp, SLOTS as i32, m as i32, 32, 2, 128, pos as i32, 64, win as i32, gp);
                assert_eq!(rc, 0, "{tag}: rc {rc}");
                assert!(first[m * ROW..].iter().all(|x| x.to_bits() == SENT), "{tag}: wrote past m rows");
                let (rc2, second) = call(mg_vr, qp, SLOTS as i32, m as i32, 32, 2, 128, pos as i32, 64, win as i32, gp);
                assert_eq!(rc2, 0);
                assert!(first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()), "{tag}: R2R");
                let (rca, base) = call(mg_va, qp, SLOTS as i32, m as i32, 32, 2, 128, pos as i32, 64, win as i32, gp);
                assert_eq!(rca, 0, "{tag}: first entry rc {rca}");
                for r in 0..m {
                    let got = &first[r * ROW..(r + 1) * ROW];
                    assert!(got.iter().zip(&base[r * ROW..(r + 1) * ROW]).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{tag} row={r}: not bit-equal to the first entry");
                    let refv = mgda_reference(&q[r * ROW..(r + 1) * ROW], &gate[r * ROW..(r + 1) * ROW], &k, &v, &bt,
                        pos + r + 1, win);
                    let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
                    for (a, b) in got.iter().zip(&refv) {
                        let a = *a as f64;
                        gr += a * b; g2 += a * a; r2 += b * b;
                        mx = mx.max((a - b).abs()); rmax = rmax.max(b.abs());
                    }
                    let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
                    let rel = mx / rmax.max(1e-30);
                    println!("MGVR m={m} pos={pos} win={win} row={r} cos={cos:.8} relmax={rel:.3e}");
                    assert!(cos >= 0.9999 && rel <= 2e-3, "{tag} row={r}: cos {cos} relmax {rel}");
                }
            }
        }
    }
    // pos 8188, m 8, global: the rows reach attend 8196 (129 pages -> 65 chunks of 2), so nchg = 128 (rows 0..=3,
    // attend 8189..8192) and the call needs exactly 8 * 32 * 128 slots.
    let need = (M * 32 * 128) as i32;
    type Decl = (&'static str, *const f32, i32, i32, i32, i32, i32, i32, i32, i32, *const f32);
    let declines: [Decl; 13] = [
        ("m 0", qp, SLOTS as i32, 0, 32, 2, 128, 4000, 64, 2048, gp),
        ("m 17", qp, SLOTS as i32, 17, 32, 2, 128, 4000, 64, 2048, gp),
        ("n_q_heads 16", qp, SLOTS as i32, M as i32, 16, 2, 128, 4000, 64, 2048, gp),
        ("n_kv_heads 4", qp, SLOTS as i32, M as i32, 32, 4, 128, 4000, 64, 2048, gp),
        ("head_dim 256", qp, SLOTS as i32, M as i32, 32, 2, 256, 4000, 64, 2048, gp),
        ("page 32", qp, SLOTS as i32, M as i32, 32, 2, 128, 4000, 32, 2048, gp),
        ("window 1024", qp, SLOTS as i32, M as i32, 32, 2, 128, 4000, 64, 1024, gp),
        ("gate null", qp, SLOTS as i32, M as i32, 32, 2, 128, 4000, 64, 2048, std::ptr::null()),
        ("pos_start -1", qp, SLOTS as i32, M as i32, 32, 2, 128, -1, 64, 0, gp),
        ("pos_start + m 131073", qp, SLOTS as i32, M as i32, 32, 2, 128, 131073 - M as i32, 64, 0, gp),
        ("part_slots one short", qp, need - 1, M as i32, 32, 2, 128, 8188, 64, 0, gp),
        ("part_slots exact serves", qp, need, M as i32, 32, 2, 128, 8188, 64, 0, gp),
        ("q misaligned", unsafe { qp.add(1) }, SLOTS as i32, M as i32, 32, 2, 128, 4000, 64, 2048, gp),
    ];
    for &(name, qq, slots, m, nq, nkv, hdim, pos, pg, win, g) in &declines {
        let (rc, h) = call(mg_vr, qq, slots, m, nq, nkv, hdim, pos, pg, win, g);
        if name.ends_with("serves") {
            assert_eq!(rc, 0, "mgvr {name}: rc {rc}");
            println!("MGVR {name}: rc 0");
            continue;
        }
        assert_eq!(rc, -1, "mgvr decline {name}: rc {rc}");
        assert!(h.iter().all(|x| x.to_bits() == SENT), "mgvr decline {name}: dst written");
        println!("MGVR decline {name}: rc -1, dst untouched");
    }
    println!("*** PASS *** test_muse_glimmer_verify_attn_rows_vs_cpu_ref");
}

/// Muse-Glimmer verify attention at m = 1 on long contexts (the single-token decode route past 8192 keys in
/// muse_glimmer/layer.rs decode_attention): attend 16384 and 65536, window 0 and 2048, scrambled 1024-page block table
/// over 1100 blocks, hot keys at the tip and on the window edge, against the f64 CPU reference (`mgda_reference`):
/// cos >= 0.9999 and relmax <= 2e-3, two runs bit-identical with NaN-poisoned part buffers, 4096 part slots.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_muse_glimmer_verify_attn_m1_long_vs_cpu_ref() {
    use laiath_kernels::attention::laiath_muse_glimmer_verify_attn_gated_lgrf as mg_va;
    const ROW: usize = 32 * 128;
    const BLOCKS: usize = 1100;
    const NPG: usize = 1024; // 65536 positions
    const SLOTS: usize = 4096;
    let gpu = GpuDevice::init().expect("GPU init");
    let (hd, page) = (128usize, 64usize);
    let mut s = 0x6d67_7661_6d31_6c6eu64;
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s };
    let mut gauss = move || {
        let a = ((next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let b = (next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    };
    let bf = |v: f64| -> u16 { let u = (v as f32).to_bits(); ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16 };
    let u: Vec<f64> = (0..2 * hd).map(|_| gauss()).collect();
    let mut q = vec![0f32; ROW];
    for h in 0..32 {
        for d in 0..hd { q[h * hd + d] = (1.5 * u[(h / 16) * hd + d] + gauss()) as f32; }
    }
    let gate: Vec<f32> = (0..ROW).map(|_| (1.5 * gauss()) as f32).collect();
    let mut k: Vec<u16> = (0..BLOCKS * page * 2 * hd).map(|_| bf(gauss())).collect();
    let v: Vec<u16> = (0..BLOCKS * page * 2 * hd).map(|_| bf(gauss())).collect();
    let bt: Vec<i32> = (0..NPG as i32).map(|i| (i * 37 + 11) % BLOCKS as i32).collect();
    // hot keys at the tip and on the window lower edge of attend 16384 and 65536, and far inside the global span
    for pos in (5000..5010).chain(14330..14342).chain(16376..16384).chain(40000..40010).chain(63482..63494)
        .chain(65528..65536) {
        let row = bt[pos / page] as usize * page + pos % page;
        for g in 0..2 {
            for d in 0..hd { k[(row * 2 + g) * hd + d] = bf(0.25 * u[g * hd + d] + 0.1 * gauss()); }
        }
    }
    let d_q = gpu.alloc::<f32>(q.len()).expect("alloc");
    let d_g = gpu.alloc::<f32>(gate.len()).expect("alloc");
    let d_k = gpu.alloc::<u16>(k.len()).expect("alloc");
    let d_v = gpu.alloc::<u16>(v.len()).expect("alloc");
    let d_bt = gpu.alloc::<i32>(bt.len()).expect("alloc");
    let d_po = gpu.alloc::<f32>(SLOTS * hd).expect("alloc");
    let d_pm = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_pl = gpu.alloc::<f32>(SLOTS).expect("alloc");
    let d_dst = gpu.alloc::<f32>(ROW).expect("alloc");
    d_q.copy_from_host(&q).expect("h2d");
    d_g.copy_from_host(&gate).expect("h2d");
    d_k.copy_from_host(&k).expect("h2d");
    d_v.copy_from_host(&v).expect("h2d");
    d_bt.copy_from_host(&bt).expect("h2d");
    let (nan_po, nan_s) = (vec![f32::NAN; SLOTS * hd], vec![f32::NAN; SLOTS]);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let call = |attend: usize, win: usize| -> (i32, Vec<f32>) {
        d_po.copy_from_host(&nan_po).expect("h2d");
        d_pm.copy_from_host(&nan_s).expect("h2d");
        d_pl.copy_from_host(&nan_s).expect("h2d");
        let rc = unsafe {
            mg_va(d_q.as_ptr(), d_dst.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), SLOTS as i32,
                1, 32, 2, 128, scale, attend as i32 - 1, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), page as i32,
                win as i32, d_g.as_ptr())
        };
        gpu.sync();
        let mut h = vec![0f32; ROW];
        d_dst.copy_to_host(&mut h).expect("d2h");
        (rc, h)
    };
    for &attend in &[16384usize, 65536] {
        for &win in &[0usize, 2048] {
            let (rc, first) = call(attend, win);
            assert_eq!(rc, 0, "mgva m1 attend={attend} win={win}: rc {rc}");
            let (rc2, second) = call(attend, win);
            assert_eq!(rc2, 0, "mgva m1 attend={attend} win={win} run 2: rc {rc2}");
            assert!(first.iter().zip(&second).all(|(a, b)| a.to_bits() == b.to_bits()),
                "mgva m1 attend={attend} win={win}: R2R");
            let refv = mgda_reference(&q, &gate, &k, &v, &bt, attend, win);
            let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for (a, b) in first.iter().zip(&refv) {
                let a = *a as f64;
                gr += a * b; g2 += a * a; r2 += b * b;
                mx = mx.max((a - b).abs()); rmax = rmax.max(b.abs());
            }
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            let rel = mx / rmax.max(1e-30);
            println!("MGVA m1 attend={attend} win={win} cos={cos:.8} relmax={rel:.3e}");
            assert!(cos >= 0.9999 && rel <= 2e-3, "mgva m1 attend={attend} win={win}: cos {cos} relmax {rel}");
        }
    }
    println!("*** PASS *** test_muse_glimmer_verify_attn_m1_long_vs_cpu_ref");
}
