// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Layer-by-layer kernel numerical alignment harness — dump driver.
//!
//! Drives `prefill_with_cache_qwen` (the production single-prefill entry
//! point — same one used by `qwen_verify_parity.rs` and `generate.rs`) once,
//! with `LAIATH_DUMP_HIDDEN` / `LAIATH_DUMP_INTERMEDIATES` set, to produce
//! the per-layer `.npy` dumps consumed by `laiath/tools/bringup/score_stages.py`.
//! Run once against the 256-expert reference GGUF and once against the
//! 192-expert pruned GGUF (different `LAIATH_DUMP_HIDDEN` dirs), then diff
//! the two dump dirs with the Python script.
//!
//! Previously this drove `forward_qwen` — a one-shot non-chunked prefill
//! entry point that turned out to have exactly one caller (this test) and a
//! standalone bug (never syncs `buf.scratch` into `buf.scratch_bf16`, so the
//! GDN bf16-prefill path read all-zero input). Switched to the production
//! path so bring-up results are meaningful for what actually ships.
//!
//! No numerical assertions here — this test only drives the dump and
//! checks the forward pass completes without erroring. Comparison happens
//! out-of-process in the Python script.
//!
//! Heavyweight GPU test: one model load + GPU. `#[ignore]` + env vars:
//!   set LAIATH_TEST_QWEN_GGUF=$LAIATH_MODEL_DIR/.../model.gguf
//!   set LAIATH_DUMP_HIDDEN=<dump dir>\reference
//!   cargo test -p laiath-engine-base --test qwen_layer_dump --release \
//!     --features sycl -- --nocapture --ignored qwen_layer_dump

#![cfg(feature = "sycl")]

use laiath_engine_base::model::forward::int4::{prefill_with_cache_qwen, GpuSessionCache};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;
use laiath_cache::cache::Session;
use std::path::Path;

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_QWEN_GGUF").ok()
}

/// Load .npy as i64 array (NumPy format v1.0/v2.0, C-contiguous, dtype '<i8').
fn load_npy_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    assert_eq!(&data[..6], b"\x93NUMPY", "Not a .npy file: {}", path.display());
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len]).unwrap();
    assert!(
        header.contains("'<i8'") || header.contains("'int64'"),
        "Expected int64 dtype, got header: {header}"
    );

    let data_start = header_offset + header_len;
    let int_data = &data[data_start..];
    assert_eq!(int_data.len() % 8, 0);

    int_data
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect()
}

/// Workspace-root-relative reference-data directory
/// (`env!("CARGO_MANIFEST_DIR")`-derived, portable across machines).
/// Dir name is env-overridable via `LAIATH_QWEN38_REFDIR_NAME` (defaults to the
/// bf16/informational capture dir; `score_stages.py`'s gating reference is the
/// separate "realdequant" capture — see that script's module docstring) so
/// this test can still locate `prompt_token_ids.npy` when only the realdequant
/// capture has been run.
fn reference_data_dir() -> std::path::PathBuf {
    // CARGO_MANIFEST_DIR = laiath/crates/laiath-engine-base -> climb twice to laiath/.
    let dir_name = std::env::var("LAIATH_QWEN38_REFDIR_NAME")
        .unwrap_or_else(|_| "reference_data_qwen38".to_string());
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join("tools/bringup").join(dir_name)
}

#[test]
#[ignore] // run explicitly via --ignored; needs GGUF env var + GPU + LAIATH_DUMP_HIDDEN
fn qwen_layer_dump() {
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_QWEN_GGUF not set — skipping");
        return;
    };
    if std::env::var("LAIATH_DUMP_HIDDEN").is_err() {
        panic!("LAIATH_DUMP_HIDDEN must be set to an output directory for this test to be useful");
    }
    // Ensure per-layer attn_out / moe_accum tensors are also dumped, not
    // just hidden_after_layer_*, so the alignment script can gate on
    // pre-MoE tensors specifically.
    unsafe { std::env::set_var("LAIATH_DUMP_INTERMEDIATES", "1"); }

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    // Pinned prompt tokens captured by capture_hf_reference.py — loaded
    // verbatim so the HF reference and LAIATH consume byte-identical token
    // ids for layer-by-layer comparison.
    let prompt_path = reference_data_dir().join("prompt_token_ids.npy");
    let input_ids: Vec<u32> = load_npy_i64(&prompt_path)
        .into_iter()
        .map(|id| id as u32)
        .collect();

    let layer_types = weights.layer_types.clone();
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let prompt_len = input_ids.len();
    let max_context = prompt_len + 16;
    let mut session = Session::new_paged(&layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
    let mut cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
        .expect("from_session_standalone");
    if let Some(coord) = cache.coord.clone() {
        cache.allocate_paged_blocks(&coord, prompt_len).expect("alloc");
    }
    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();

    let result = prefill_with_cache_qwen(
        &weights, &input_ids, &mut session, &gpu, Some(&mut cache), Vec::new(),
        &mut computed_embeddings,
    );
    assert!(result.is_ok(), "prefill_with_cache_qwen failed: {:?}", result.err());
    eprintln!("[qwen-layer-dump] prefill_with_cache_qwen completed OK, dumps written under LAIATH_DUMP_HIDDEN");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
