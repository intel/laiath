// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! End-to-end validation of Qwen3-8B BF16 prefill against the Phase 0
//! PyTorch fixtures. This is the correctness gate that justifies calling
//! #81 "done": if greedy first-token argmax and mid-depth hidden states
//! match the PyTorch reference within bf16 tolerance, then the entire
//! dense forward path (safetensors loader + BF16 matmul + RoPE + GQA +
//! causal softmax + MLP) is implemented correctly.
//!
//! Run:
//!   cargo test -p laiath-core --features sycl --release \
//!     --test qwen3_8b_prefill_test -- --nocapture --test-threads=1
//!
//! Memory: the Qwen3-8B BF16 checkpoint uploads ~16 GB to UMA. One test
//! run per prompt, so per-prompt runtime is a few seconds of upload +
//! a few seconds of 36-layer prefill. Skipped automatically if the
//! model files aren't on disk.

#![cfg(feature = "sycl")]

use std::path::{Path, PathBuf};

use laiath_core::model::dense::{dense_prefill, DenseSession, Qwen3DenseWeights};
use laiath_kernels::gpu::GpuDevice;

// ---------------------------------------------------------------------------
// Minimal .npy readers (int64, int32, float32)
// ---------------------------------------------------------------------------

fn read_npy_header(data: &[u8]) -> (usize, String) {
    assert_eq!(&data[..6], b"\x93NUMPY", "not a .npy file");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len])
        .unwrap()
        .to_string();
    (header_offset + header_len, header)
}

fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let (data_start, header) = read_npy_header(&data);
    assert!(
        header.contains("'<f4'") || header.contains("'float32'"),
        "{path:?} expected float32, got: {header}"
    );
    data[data_start..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn load_npy_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let (data_start, header) = read_npy_header(&data);
    assert!(
        header.contains("'<i8'") || header.contains("'int64'"),
        "{path:?} expected int64, got: {header}"
    );
    data[data_start..]
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect()
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

fn base_path() -> PathBuf {
    std::env::var("QWEN3_8B_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::model_path("Qwen3-8B"))
}

fn fixture_dir() -> PathBuf {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    // CARGO_MANIFEST_DIR = laiath/crates/laiath-core → climb twice to laiath/.
    here.parent().unwrap().parent().unwrap().join("reference_data_dflash")
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch {} vs {}", a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv { (i, x) } else { (bi, bv) }
        }).0
}

fn topk(v: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut indexed: Vec<(usize, f32)> = v.iter().enumerate().map(|(i, &x)| (i, x)).collect();
    indexed.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
    indexed.truncate(k);
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    indexed
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

struct PromptCase {
    id: &'static str,
    /// Relative tolerance on hidden states: max_abs_err / peak_ref.
    /// Qwen3 hidden magnitudes grow across layers (no residual norm), reaching
    /// ~20000 at deep layers, so an ABSOLUTE tolerance is meaningless. Use
    /// relative. K-026 (deleted, no replacement, issue #1177) sets bf16 ref-vs-impl bound at ~1e-2 rel; we use
    /// 1.5e-2 since we accumulate over 36 layers and the reference is CPU
    /// bf16 eager (tiny numerical drift vs GPU bf16 XMX).
    hidden_rel_tol: f32,
}

const PROMPTS: &[PromptCase] = &[
    PromptCase { id: "capital",  hidden_rel_tol: 1.5e-2 },
    PromptCase { id: "divisors", hidden_rel_tol: 1.5e-2 },
    PromptCase { id: "fib",      hidden_rel_tol: 1.5e-2 },
];

const HIDDEN_LAYERS: &[usize] = &[1, 17, 33];  // subset of Phase 0's [1,9,17,25,33]

#[laiath_test_macros::laiath_test(
    wl="WL-01", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3-8b", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen3_8b_prefill_matches_pytorch_fixtures() {
    let base = base_path();
    if !base.join("config.json").exists() {
        eprintln!("[skip] Qwen3-8B checkpoint not found at {base:?}");
        return;
    }
    let fixtures = fixture_dir();
    if !fixtures.join("tokenize_capital.npy").exists() {
        eprintln!("[skip] Phase 0 fixtures not found at {fixtures:?}; re-run \
                   skills/pipeline/scripts/export_dflash_reference.py first");
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[test] device={}", gpu.device_name());

    // Loading 16 GB safetensors over 5 shards takes a few seconds; do it once.
    let load_start = std::time::Instant::now();
    let weights = Qwen3DenseWeights::load_from_safetensors(&base, &gpu)
        .expect("load Qwen3-8B");
    eprintln!("[test] weights loaded in {:.1}s",
        load_start.elapsed().as_secs_f64());

    for case in PROMPTS {
        eprintln!("\n==================== prompt: {} ====================", case.id);

        // ---- Tokens straight from the Phase 0 .npy so tokenization matches ----
        let tok_path = fixtures.join(format!("tokenize_{}.npy", case.id));
        let tok_i64 = load_npy_i64(&tok_path);
        let input_ids: Vec<u32> = tok_i64.iter().map(|&t| t as u32).collect();
        eprintln!("[test] seq_len = {}", input_ids.len());

        // ---- Run prefill with mid-depth hidden taps ----
        let mut session = DenseSession::new(
            &weights.config,
            input_ids.len() + 16, // small max_context — we only need prefill
            &gpu,
        ).expect("session alloc");
        let t0 = std::time::Instant::now();
        let result = dense_prefill(
            &weights, &input_ids, &mut session, &gpu,
            Some(HIDDEN_LAYERS), false,
        ).expect("prefill");
        let prefill_elapsed = t0.elapsed();
        eprintln!(
            "[test] prefill: {:.2}s for {} tokens ({:.1} tok/s)",
            prefill_elapsed.as_secs_f64(),
            input_ids.len(),
            input_ids.len() as f64 / prefill_elapsed.as_secs_f64(),
        );

        // ---- Compare logits to fixture ----
        let ref_logits = load_npy_f32(&fixtures.join(format!("prefill_logits_{}.npy", case.id)));
        assert_eq!(ref_logits.len(), result.logits.len(),
            "vocab size mismatch: laiath={} pytorch={}",
            result.logits.len(), ref_logits.len());

        let ref_argmax = argmax(&ref_logits);
        let laiath_argmax = argmax(&result.logits);
        eprintln!(
            "[test] argmax: laiath={laiath_argmax}, pytorch={ref_argmax}  \
             match={}", laiath_argmax == ref_argmax
        );

        let ref_top5 = topk(&ref_logits, 5);
        let lai_top5 = topk(&result.logits, 5);
        eprintln!("[test] top-5 pytorch = {:?}", ref_top5.iter().map(|(i, v)| (*i, *v)).collect::<Vec<_>>());
        eprintln!("[test] top-5 laiath  = {:?}", lai_top5.iter().map(|(i, v)| (*i, *v)).collect::<Vec<_>>());

        assert_eq!(
            laiath_argmax, ref_argmax,
            "prompt '{}': greedy first-token mismatch (laiath {} vs pytorch {})",
            case.id, laiath_argmax, ref_argmax,
        );

        // ---- Compare mid-depth hidden states ----
        let captured = result.intermediate_hidden.as_ref()
            .expect("prefill must return intermediate_hidden when requested");
        assert_eq!(captured.len(), HIDDEN_LAYERS.len());

        for (layer_idx, hidden) in captured {
            let ref_h = load_npy_f32(&fixtures.join(format!(
                "prefill_hidden_{}_L{}.npy", case.id, layer_idx
            )));
            // Reference is [seq_len, hidden]; laiath is flat row-major same shape.
            let mae = max_abs_err(hidden, &ref_h);
            let peak_ref = ref_h.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let rel = mae / peak_ref.max(1e-6);
            eprintln!(
                "[test] hidden L{}: max_abs_err={:.3e} peak_ref={:.1} rel={:.2e}",
                layer_idx, mae, peak_ref, rel,
            );
            assert!(
                rel < case.hidden_rel_tol,
                "prompt '{}' L{}: rel_err {} > tol {} (abs_err={}, peak_ref={})",
                case.id, layer_idx, rel, case.hidden_rel_tol, mae, peak_ref,
            );
        }
    }
    eprintln!("\n*** Qwen3-8B prefill PASS (3 prompts, 3 hidden taps each) ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
