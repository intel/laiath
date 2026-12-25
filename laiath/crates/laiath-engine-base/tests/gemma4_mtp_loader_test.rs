// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Phase 2 smoke test: Gemma 4 MTP GGUF loader.
//
// Loads the real converted MTP head and checks (a) arch detection,
// (b) parsed config matches the HF text_config, and (c) all 48 tensors
// land on device with their declared shapes.
//
// Skipped when the GGUF file is absent (CI build without the model).

#![cfg(feature = "sycl")]

use std::path::Path;

fn mtp_gguf() -> String {
    laiath_test_meta::model_path_str("gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-MTP.gguf")
}

fn maybe_skip() -> Option<String> {
    if !Path::new(&mtp_gguf()).exists() {
        Some(format!("MTP GGUF not present at {}; skipping", mtp_gguf()))
    } else {
        None
    }
}

#[test]
fn gemma4_mtp_arch_probe() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;

    let g = GgufFile::open(&mtp_gguf()).expect("open MTP gguf");
    assert!(MtpHeadWeightsGemma4Soa::is_gemma4_mtp_gguf(&g),
        "is_gemma4_mtp_gguf returned false on the gemma4_mtp converter output");
    assert_eq!(g.tensors.len(), 48, "expected 48 tensors");
    assert_eq!(g.get_str("general.architecture").unwrap(), "gemma4_mtp");
}

#[test]
fn gemma4_mtp_config_matches_hf() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::mtp_gemma4::{Gemma4MtpConfig, Gemma4MtpLayerKind};

    let g = GgufFile::open(&mtp_gguf()).expect("open MTP gguf");
    let c = Gemma4MtpConfig::from_gguf(&g).expect("parse config");

    // Numbers from the HF Gemma4Assistant text_config (mtp_config.json).
    assert_eq!(c.n_layers, 4);
    assert_eq!(c.hidden, 1024);
    assert_eq!(c.backbone_hidden, 2816);
    assert_eq!(c.intermediate, 8192);
    assert_eq!(c.vocab, 262144);
    assert_eq!(c.n_heads, 16);
    assert_eq!(c.n_kv_swa, 8);
    assert_eq!(c.n_kv_fa, 2);
    assert_eq!(c.head_dim_swa, 256);
    assert_eq!(c.head_dim_fa, 512);
    assert_eq!(c.sliding_window, 1024);
    assert!((c.rms_eps - 1e-6).abs() < 1e-9);
    assert_eq!(c.theta_swa, 1e4);
    assert_eq!(c.theta_fa, 1e6);
    assert!((c.partial_fa - 0.25).abs() < 1e-6);
    assert_eq!(c.layer_types, vec![
        Gemma4MtpLayerKind::SlidingWindow,
        Gemma4MtpLayerKind::SlidingWindow,
        Gemma4MtpLayerKind::SlidingWindow,
        Gemma4MtpLayerKind::FullAttention,
    ]);
    assert!(c.tie_word_embeddings);
    assert!(c.k_eq_v);
    assert_eq!(c.num_kv_shared_layers, 4);

    // Per-layer accessor.
    assert_eq!(c.layer_dims(0), (8, 256));
    assert_eq!(c.layer_dims(3), (2, 512));
}

#[test]
fn gemma4_mtp_loader_uploads_all_tensors() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }
    use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;
    use laiath_kernels::gpu::GpuDevice;

    let gpu = GpuDevice::init().expect("init SYCL device");
    let head = MtpHeadWeightsGemma4Soa::load(&mtp_gguf(), &gpu).expect("load gemma4_mtp head");
    let c = &head.config;

    assert_eq!(head.layers.len(), 4);

    // Globals.
    assert_eq!(head.token_embd.len(),
        // Q8_0: 34 bytes / 32 elems
        c.vocab * c.hidden / 32 * 34);
    assert_eq!(head.output_norm.len(), c.hidden);
    assert_eq!(head.pre_projection.len(),
        c.hidden * (2 * c.backbone_hidden) / 32 * 34);
    assert_eq!(head.post_projection.len(),
        c.backbone_hidden * c.hidden / 32 * 34);

    // Per-layer shape sanity.
    for (i, layer) in head.layers.iter().enumerate() {
        let (n_kv, hd) = c.layer_dims(i);
        assert_eq!(layer.kind, c.layer_types[i]);
        assert_eq!(layer.attn_norm.len(), c.hidden);
        assert_eq!(layer.post_attention_norm.len(), c.hidden);
        assert_eq!(layer.ffn_norm.len(), c.hidden);
        assert_eq!(layer.post_ffw_norm.len(), c.hidden);
        assert_eq!(layer.attn_q_norm.len(), hd);

        // Q is per-layer-type sized: SWA -> 16*256, FA -> 16*512.
        let q_elems = c.n_heads * hd * c.hidden;
        assert_eq!(layer.attn_q.len(), q_elems / 32 * 34,
            "layer {i} ({:?}) q_elems={q_elems}", layer.kind);
        // Output proj is the transpose, same element count.
        assert_eq!(layer.attn_output.len(), q_elems / 32 * 34);

        // Dense MLP.
        assert_eq!(layer.ffn_gate.len(), c.intermediate * c.hidden / 32 * 34);
        assert_eq!(layer.ffn_up.len(),   c.intermediate * c.hidden / 32 * 34);
        assert_eq!(layer.ffn_down.len(), c.hidden * c.intermediate / 32 * 34);

        // Per-layer scalar must be finite (typical Gemma 4 main values are
        // small positive floats around 0.5–1.5).
        assert!(layer.layer_scalar.is_finite(),
            "layer {i} layer_scalar non-finite: {}", layer.layer_scalar);

        // n_kv tracked but not stored on the struct (K/V are shared from main).
        let _ = n_kv;
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
