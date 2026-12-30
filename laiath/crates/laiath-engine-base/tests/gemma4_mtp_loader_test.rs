// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Phase 2 smoke test: Gemma 4 MTP GGUF loader.
//
// Loads the published `gemma4-assistant` MTP draft and checks (a) arch
// detection, (b) parsed config matches the HF text_config, (c) the tensors
// land on device with their declared shapes, and (d) bad metadata is rejected.
//
// The config and upload tests are skipped when the GGUF file is absent (CI
// build without the model); the `gemma4_assistant_*` tests fail instead.

#![cfg(feature = "sycl")]

use std::path::Path;
use std::sync::Mutex;

/// Dropping an owning `GpuDevice` shuts the process-wide runtime down, so tests that
/// create one run one at a time. Take the guard before the device.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn mtp_gguf() -> String {
    laiath_test_meta::model_path_str("gemma-4-26B-A4B-it-GGUF/mtp-gemma-4-26B-A4B-it.gguf")
}

fn maybe_skip() -> Option<String> {
    if !Path::new(&mtp_gguf()).exists() {
        Some(format!("MTP GGUF not present at {}; skipping", mtp_gguf()))
    } else {
        None
    }
}

#[test]
fn gemma4_mtp_config_matches_hf() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::mtp_gemma4::Gemma4MtpConfig;

    let g = GgufFile::open(&mtp_gguf()).expect("open MTP gguf");
    let c = Gemma4MtpConfig::from_gguf(&g).expect("parse config");
    assert_hf_config(&c);
}

fn assert_hf_config(c: &laiath_engine_base::model::mtp_gemma4::Gemma4MtpConfig) {
    use laiath_engine_base::model::mtp_gemma4::Gemma4MtpLayerKind;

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

    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("init SYCL device");
    let head = MtpHeadWeightsGemma4Soa::load(&mtp_gguf(), &gpu).expect("load gemma4_mtp head");
    assert_head_shapes(&head);
}

fn assert_head_shapes(head: &laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa) {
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

// The `gemma4_assistant_*` tests do not skip: a missing model file fails them.

#[test]
fn gemma4_assistant_arch_probe() {
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::mtp_gemma4::{Gemma4MtpFormat, MtpHeadWeightsGemma4Soa};

    let g = GgufFile::open(&mtp_gguf()).expect("open MTP gguf");
    assert_eq!(Gemma4MtpFormat::detect(&g), Some(Gemma4MtpFormat::Assistant));
    assert!(MtpHeadWeightsGemma4Soa::is_gemma4_mtp_gguf(&g));
    assert_eq!(g.tensors.len(), 49);
}

#[test]
fn gemma4_assistant_config_matches_hf() {
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::mtp_gemma4::Gemma4MtpConfig;

    let g = GgufFile::open(&mtp_gguf()).expect("open MTP gguf");
    let c = Gemma4MtpConfig::from_gguf(&g).expect("parse config");
    assert_hf_config(&c);
    assert_eq!(c.partial_fa, 0.25);
}

#[test]
fn gemma4_assistant_loader_uploads_all_tensors() {
    use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;
    use laiath_kernels::gpu::GpuDevice;

    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("init SYCL device");
    let head = MtpHeadWeightsGemma4Soa::load(&mtp_gguf(), &gpu).expect("load published head");
    assert_head_shapes(&head);
}

#[test]
fn gemma4_assistant_config_rejects_bad_metadata() {
    use laiath_engine_base::model::gguf::{GgufFile, GgufValue};
    use laiath_engine_base::model::mtp_gemma4::Gemma4MtpConfig;

    let path = mtp_gguf();
    let open = || GgufFile::open(&path).expect("open published gguf");
    Gemma4MtpConfig::from_gguf(&open()).expect("unmodified metadata parses");

    let head_count_kv = [8u32, 8, 4, 2].map(GgufValue::U32).to_vec();
    for (key, value) in [
        ("attention.sliding_window_pattern", None),
        ("embedding_length_per_layer_input", Some(GgufValue::U32(256))),
        ("attention.head_count_kv", Some(GgufValue::Array(head_count_kv))),
        ("rope.dimension_count", Some(GgufValue::U32(256))),
    ] {
        let key = format!("gemma4-assistant.{key}");
        let mut g = open();
        match value {
            Some(v) => {
                g.metadata.insert(key.clone(), v);
            }
            None => assert!(g.metadata.remove(&key).is_some(), "{key} not in the file"),
        }
        let err = Gemma4MtpConfig::from_gguf(&g).expect_err(&key);
        let msg = format!("{err:#}");
        assert!(msg.contains(&key), "error does not name {key}: {msg}");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
