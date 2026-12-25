// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR-007 Phase 2 Verify step: does Qwen3.8-27B-Dense load to completion?
//!
//! No forward pass, no numerical assertions — this only exercises the
//! loader (arena sizing + tensor resolution + SOA conversion), plus a
//! regression guard for the K-quant SOA silent-fallback risk (MUST-FIX 4,
//! P2 audit 2026-08-17): if `gate/up/down_kq_soa` are silently left `None`,
//! the dense path silently falls back to slow AOS with no error. Heavyweight
//! GPU test: skipped (not `#[ignore]`d) unless the env var is set, matching
//! `qwen38_config_test.rs` / `gemma4_config_test.rs` convention:
//!   set LAIATH_TEST_QWEN38_GGUF=C:\...\Qwen3.8-27B-Q4_K_M.gguf
//!   cargo test -p laiath-engine-base --test qwen38_load_smoke_test \
//!     --features sycl -- --nocapture

#![cfg(feature = "sycl")]

use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_QWEN38_GGUF").ok()
}

#[test]
fn qwen38_dense_model_loads_to_completion() {
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_QWEN38_GGUF not set — skipping");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("ModelWeights::load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    eprintln!("[qwen38-load-smoke] loaded {} layers OK", weights.layers.len());

    assert_eq!(weights.layers.len(), 64);
    for (il, layer) in weights.layers.iter().enumerate() {
        let dense_mlp = layer
            .dense_mlp
            .as_ref()
            .unwrap_or_else(|| panic!("layer {il}: dense_mlp is None"));
        assert!(
            dense_mlp.gate_kq_soa.is_some(),
            "layer {il}: gate_kq_soa is None (K-quant SOA not populated — dense path silently on slow AOS)"
        );
        assert!(
            dense_mlp.up_kq_soa.is_some(),
            "layer {il}: up_kq_soa is None (K-quant SOA not populated — dense path silently on slow AOS)"
        );
        assert!(
            dense_mlp.down_kq_soa.is_some(),
            "layer {il}: down_kq_soa is None (K-quant SOA not populated — dense path silently on slow AOS)"
        );
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
