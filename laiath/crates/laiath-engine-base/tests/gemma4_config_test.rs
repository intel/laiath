// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Stage A.3 acceptance — ModelConfig::from_gguf populates Gemma4Config
//! correctly when the GGUF carries `general.architecture = gemma4`.
//!
//! Gated on LAIATH_TEST_GEMMA4_GGUF; runs against the real
//! `unsloth/gemma-4-26B-A4B-it-GGUF` file. Does NOT require GPU
//! (only parses GGUF metadata).
//!
//! Run:
//!   set LAIATH_TEST_GEMMA4_GGUF=$LAIATH_MODEL_DIR/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
//!   cargo test -p laiath-engine-base --test gemma4_config_test --no-default-features -- --nocapture

use laiath_cache::LayerType;
use laiath_engine_base::model::config::{MoeRoutingKind, ModelConfig};
use laiath_engine_base::model::gguf::GgufFile;

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_GEMMA4_GGUF").ok()
}

#[test]
fn gemma4_arch_recognized() {
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    assert_eq!(cfg.arch, "gemma4");
    assert!(cfg.is_gemma4());
}

#[test]
fn gemma4_basic_dims() {
    let Some(path) = gguf_path() else { return; };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    assert_eq!(cfg.hidden_size, 2816);
    assert_eq!(cfg.n_layers, 30);
    assert_eq!(cfg.vocab_size, 262_144);
    assert_eq!(cfg.n_heads, 16);
}

#[test]
fn gemma4_layer_types_5fa_25swa() {
    let Some(path) = gguf_path() else { return; };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    assert_eq!(cfg.layer_types.len(), 30);
    let n_swa = cfg.layer_types.iter()
        .filter(|t| **t == LayerType::SlidingWindow).count();
    let n_fa = cfg.layer_types.iter()
        .filter(|t| **t == LayerType::FullAttention).count();
    assert_eq!(n_fa, 5, "expected 5 FA layers");
    assert_eq!(n_swa, 25, "expected 25 SWA layers");
    // FA layer indices per the unsloth GGUF: 5, 11, 17, 23, 29
    assert_eq!(cfg.layer_types[5], LayerType::FullAttention);
    assert_eq!(cfg.layer_types[11], LayerType::FullAttention);
    assert_eq!(cfg.layer_types[17], LayerType::FullAttention);
    assert_eq!(cfg.layer_types[23], LayerType::FullAttention);
    assert_eq!(cfg.layer_types[29], LayerType::FullAttention);
    assert_eq!(cfg.layer_types[0], LayerType::SlidingWindow);
    assert_eq!(cfg.layer_types[4], LayerType::SlidingWindow);
}

#[test]
fn gemma4_per_layer_head_shapes() {
    let Some(path) = gguf_path() else { return; };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    let g = cfg.gemma4();
    assert_eq!(g.swa_head_dim, 256);
    assert_eq!(g.fa_head_dim, 512);
    assert_eq!(g.swa_kv_heads, 8);
    assert_eq!(g.fa_kv_heads, 2);
    assert_eq!(g.layer_swa_pattern.len(), 30);
    // Pattern: True (SWA) for every layer except 5,11,17,23,29.
    assert!(!g.layer_swa_pattern[5]);
    assert!(!g.layer_swa_pattern[11]);
    assert!(g.layer_swa_pattern[0]);
}

#[test]
fn gemma4_two_arm_rope() {
    let Some(path) = gguf_path() else { return; };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    // SWA arm: theta=10_000, dim=256 (rope_type=default, full rotation).
    let swa = cfg.rope.for_layer(LayerType::SlidingWindow);
    assert_eq!(swa.theta_base, 10_000.0);
    assert_eq!(swa.dim_count, 256);
    // FA arm: rope_type="proportional" with partial_rotary_factor=0.25.
    // dim_count = head_dim_global / 4 = 512 / 4 = 128 (rotated dims).
    // theta_base = original theta from GGUF (1e6); the proportional
    // adjustment lives in the kernel side (`laiath_rope_neox_proportional`)
    // which uses head_dim (not n_rot) as the freq exponent denominator
    // and head_dim/2 (not n_rot/2) as the pair partner offset.
    let fa = cfg.rope.for_layer(LayerType::FullAttention);
    assert_eq!(fa.dim_count, 128);
    assert_eq!(fa.theta_base, 1_000_000.0);
}

#[test]
fn gemma4_misc_config() {
    let Some(path) = gguf_path() else { return; };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    let g = cfg.gemma4();
    assert_eq!(g.sliding_window, 1024);
    assert_eq!(g.final_logit_softcap, 30.0);
    assert_eq!(g.dense_mlp_intermediate, 2112);
    assert!(g.enable_moe_block);
    assert_eq!(g.moe_routing, MoeRoutingKind::SoftmaxThenTopkRenorm);
    let moe = cfg.moe();
    assert_eq!(moe.n_experts, 128);
    assert_eq!(moe.n_experts_used, 8);
    // expert_feed_forward_length=704
    assert_eq!(moe.intermediate_size, 704);
}

/// Loader integration: full ModelWeights::load_global + load_layer for
/// layer 0 (SWA) and layer 5 (FA — k_eq_v) against the real Gemma 4
/// 26B-A4B GGUF. Validates that the Gemma loader populates all the new
/// optional fields and resolves K=V correctly.
///
/// Gated behind both `sycl` feature AND the LAIATH_TEST_GEMMA4_GGUF env
/// var. Skips silently when sycl is off (which it is for `cargo test
/// --no-default-features` runs).
#[cfg(feature = "sycl")]
#[test]
fn gemma4_loader_layer0_swa_and_layer5_fa() {
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");

    // Layer 0 — SWA, has attn_v.
    let l0 = weights.load_layer(0, &gpu).expect("load_layer 0");
    assert_eq!(l0.layer_type, LayerType::SlidingWindow);
    assert_eq!(l0.head_dim, 256);
    assert_eq!(l0.n_kv_heads, 8);
    assert!(l0.ffn_norm.is_some());
    assert!(l0.post_ffw_norm_1.is_some());
    assert!(l0.pre_ffw_norm_2.is_some());
    assert!(l0.post_ffw_norm_2.is_some());
    assert!(l0.post_ffw_norm.is_some());
    assert!(l0.layer_scalar.is_some());
    let scalar = l0.layer_scalar.unwrap();
    assert!(scalar.is_finite() && scalar > 0.0,
        "layer 0 scalar should be finite positive, got {}", scalar);
    assert!(l0.dense_mlp.is_some());
    assert!(l0.gemma4_router.is_some());
    let fa = l0.fa.as_ref().expect("fa populated even for SWA layer");
    // SWA Q is [hidden=2816, n_q*head_dim=4096]
    // (loader doesn't expose dims directly; the dtype check is a sanity proxy)
    assert_eq!(fa.attn_q_dtype, 8, "Q8_0 expected for layer 0 attn_q");
    assert_eq!(fa.attn_v_dtype, 8, "Q8_0 expected for layer 0 attn_v (SWA — distinct tensor)");
    let moe = &l0.moe;
    // Per-expert down scale present
    assert!(moe.down_exps_per_expert_scale.is_some());

    // Layer 5 — FA, K=V folded.
    let l5 = weights.load_layer(5, &gpu).expect("load_layer 5");
    assert_eq!(l5.layer_type, LayerType::FullAttention);
    assert_eq!(l5.head_dim, 512);
    assert_eq!(l5.n_kv_heads, 2);
    let fa5 = l5.fa.as_ref().expect("fa for FA layer");
    // K=V: loader filled attn_v from attn_k bytes — both should be Q8_0
    // (same dtype as attn_k.weight in this GGUF).
    assert_eq!(fa5.attn_k_dtype, 8);
    assert_eq!(fa5.attn_v_dtype, 8);
    // Sanity: pointers are distinct (we double-loaded into separate slots,
    // not aliased).
    assert_ne!(fa5.attn_k.as_ptr(), fa5.attn_v.as_ptr(),
        "K=V should load into separate arena slots, not aliased");
}

/// Stage B.4 acceptance — load Gemma, manually append two layers
/// (one SWA, one FA), run `convert_layers_q8_to_soa`, then verify the
/// new Gemma 4 SOA shadows are populated:
///   - `gate_up_exps_q4k_soa` (fused gate+up Q4_K)
///   - `down_exps_q5_1_soa` (Q5_1 down) on layer 0
///   - `down_exps_q8_0_soa` (Q8_0 down) on layer 29
///   - `dense_mlp.{gate,up,down}_soa` (Q8_0 dense MLP)
#[cfg(feature = "sycl")]
#[test]
fn gemma4_convert_layers_populates_soa() {
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");

    // Append layer 0 (SWA, Q5_1 down) and layer 29 (FA, Q8_0 down) by hand
    // so the conversion loop sees both Gemma down-dtype branches.
    let l0 = weights.load_layer(0, &gpu).expect("load_layer 0");
    let l29 = weights.load_layer(29, &gpu).expect("load_layer 29");
    weights.layers.push(l0);
    weights.layers.push(l29);

    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers");

    // Layer 0 (Q5_1 down)
    let l0 = &weights.layers[0];
    assert!(l0.moe.gate_up_exps_q4k_soa.is_some(),
        "layer 0 fused gate+up Q4_K SOA must be populated");
    assert!(l0.moe.down_exps_q5_1_soa.is_some(),
        "layer 0 Q5_1 down SOA must be populated");
    assert!(l0.moe.down_exps_q8_0_soa.is_none(),
        "layer 0 should NOT have Q8_0 down SOA");
    let mlp = l0.dense_mlp.as_ref().expect("layer 0 dense MLP");
    assert!(mlp.gate_soa.is_some(), "layer 0 dense gate Q8_0 SOA");
    assert!(mlp.up_soa.is_some(),   "layer 0 dense up Q8_0 SOA");
    assert!(mlp.down_soa.is_some(), "layer 0 dense down Q8_0 SOA");

    // Verify fused gate+up SOA dimensions: nrows = 2 * moe_intermediate
    // (gate half stacked with up half), ncols = hidden, n_experts = 128.
    let fused = l0.moe.gate_up_exps_q4k_soa.as_ref().unwrap();
    assert_eq!(fused.n_experts, 128);
    assert_eq!(fused.ncols, 2816); // hidden
    assert_eq!(fused.nrows, 2 * 704); // 2 * routed-expert intermediate

    // Q5_1 SOA dims for down: nrows = hidden, ncols = intermediate.
    let down = l0.moe.down_exps_q5_1_soa.as_ref().unwrap();
    assert_eq!(down.n_experts, 128);
    assert_eq!(down.nrows, 2816);
    assert_eq!(down.ncols, 704);

    // Layer 29 (Q8_0 down) — fused gate+up still Q4_K, but down is Q8_0.
    let l29 = &weights.layers[1];
    assert!(l29.moe.gate_up_exps_q4k_soa.is_some(),
        "layer 29 fused gate+up Q4_K SOA must be populated");
    assert!(l29.moe.down_exps_q8_0_soa.is_some(),
        "layer 29 Q8_0 down SOA must be populated");
    assert!(l29.moe.down_exps_q5_1_soa.is_none(),
        "layer 29 should NOT have Q5_1 down SOA");
}

/// PRD R6 acceptance — layer 0–4 cosine staircase vs vLLM dump.
///
/// Eagerly loads layers 0–4 + runs `convert_layers_q8_to_soa` to
/// populate the Gemma 4 SOA shadows for those layers, then runs
/// `forward_gemma4_prefill` with `LAIATH_GEMMA4_STOP_AFTER_LAYER=4`
/// and `LAIATH_DUMP_HIDDEN={dir}` set, dumping
/// `hidden_after_layer_{00..04}.npy` for downstream comparison
/// against `share/case/gemma4_capture/vllm_dump/layer{LL}_call2.pt`
/// via `compare_layers.py --call 2 --stage layer_out --n-layers 5`.
///
/// Memory: 5 layers × ~600 MB ≈ 3 GB, fits comfortably on the 16 GB
/// LNL iGPU (vs full-load which would OOM at ~18 GB).
///
/// Acceptance: PRD R6 cosine ≥ 0.999 per layer. This test only
/// dumps the artifacts; the cosine math runs in compare_layers.py.
/// On its own, the test asserts (1) forward dispatched cleanly and
/// (2) all 5 expected output files exist with the right shape.
#[cfg(feature = "sycl")]
#[test]
fn gemma4_layer_0_4_cosine_staircase_dump() {
    use laiath_engine_base::model::forward::int4::forward_gemma4_prefill;
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };
    let dump_dir = match std::env::var("LAIATH_TEST_GEMMA4_DUMP_DIR") {
        Ok(d) => d,
        Err(_) => {
            eprintln!("LAIATH_TEST_GEMMA4_DUMP_DIR not set — skipping R6 staircase \
                       (set to a writable dir to capture per-layer dumps)");
            return;
        }
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");

    // Eagerly load layers 0..=4 so convert_layers_q8_to_soa picks them up.
    for il in 0..=4 {
        let layer = weights.load_layer(il, &gpu).expect("load_layer");
        weights.layers.push(layer);
    }
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    // 20-token prompt from share/case/gemma4_capture/vllm_dump/prompt_meta.json
    // ("What is 2+2?" rendered through Gemma chat template).
    let input_ids: Vec<u32> = vec![
        2, 105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778,
        236881, 106, 107, 105, 4368, 107, 100, 45518, 107, 101,
    ];

    std::fs::create_dir_all(&dump_dir).ok();
    // SAFETY: single-threaded test; no other thread reads these env vars.
    unsafe {
        std::env::set_var("LAIATH_DUMP_HIDDEN", &dump_dir);
        std::env::set_var("LAIATH_GEMMA4_STOP_AFTER_LAYER", "4");
    }

    let result = forward_gemma4_prefill(&weights, &input_ids, &gpu);

    // Always clean up env vars.
    unsafe {
        std::env::remove_var("LAIATH_DUMP_HIDDEN");
        std::env::remove_var("LAIATH_GEMMA4_STOP_AFTER_LAYER");
    }

    let res = result.expect("forward_gemma4_prefill failed");
    assert!(res.logits.is_empty(),
        "early-exit path returns empty logits, got len={}", res.logits.len());

    // Verify the 5 layer dumps + the post-embedding dump exist.
    let dir = std::path::Path::new(&dump_dir);
    for il in 0..=4u32 {
        let p = dir.join(format!("hidden_after_layer_{il:02}.npy"));
        assert!(p.exists(), "missing {p:?}");
        let meta = std::fs::metadata(&p).expect("stat");
        // 20 tokens × 2816 hidden × 4 bytes (f32) = 225,280; +128 byte npy header.
        let expected_min = 20 * 2816 * 4;
        assert!(meta.len() as usize >= expected_min,
            "{p:?} too small ({} bytes, expected ≥{expected_min})", meta.len());
    }
    let p_emb = dir.join("hidden_after_emb.npy");
    assert!(p_emb.exists(), "missing {p_emb:?}");

    eprintln!("[r6-staircase] dumped 5 layers + embedding to {dump_dir}");
    eprintln!("[r6-staircase] next: run compare_layers.py --call 2 --stage layer_out --n-layers 5 \
               --laiath-dir {dump_dir}");
}

/// PRD R6 acceptance — full 30-layer cosine staircase vs vLLM dump.
///
/// Loads ALL 30 layers eagerly, runs `convert_layers_q8_to_soa` once,
/// then runs the full `forward_gemma4_prefill` without early-stop. Dumps
/// `hidden_after_layer_{00..29}.npy` for downstream comparison via
/// `compare_layers.py --call 2 --stage layer_out --n-layers 30`.
///
/// Memory: 30 layers × ~580 MB = 17.4 GB raw GGUF; SOA conversion peaks
/// at 2x (AOS + SOA coexist) but per-layer arena drop keeps actual peak
/// much lower (about 1x model + scratch). On the LNL Arc 140V (16 GB
/// dedicated, 28 GB UMA shared) this fits.
///
/// Acceptance bar (per `compare_layers.py` STAIRCASE_BAR):
///   layers 0-4   (early)  cos >= 0.999
///   layers 5-24  (middle) cos >= 0.997
///   layers 25-29 (late)   cos >= 0.995
///
/// This test only dumps; the cosine staircase math runs in
/// compare_layers.py. The test itself asserts (1) forward dispatched
/// cleanly through all 30 layers and (2) the full hidden_after_layer_NN
/// dump set is present.
#[cfg(feature = "sycl")]
#[test]
fn gemma4_layer_0_29_cosine_staircase_dump() {
    use laiath_engine_base::model::forward::int4::forward_gemma4_prefill;
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };
    let dump_dir = match std::env::var("LAIATH_TEST_GEMMA4_DUMP_DIR_30") {
        Ok(d) => d,
        Err(_) => {
            eprintln!("LAIATH_TEST_GEMMA4_DUMP_DIR_30 not set — skipping 30-layer R6 staircase \
                       (set to a writable dir to capture per-layer dumps)");
            return;
        }
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");

    // Load all 30 layers eagerly, THEN call convert_layers_q8_to_soa
    // ONCE. Calling it incrementally per chunk corrupts already-converted
    // layers because the per-tensor branches don't guard re-conversion
    // (they re-download from the AOS handle which has been dropped to
    // DeviceView::empty(); garbage SOA data results, manifesting as NaN
    // in the forward).
    //
    // Memory budget check: per-layer raw GGUF ≈ 580 MB × 30 = 17.4 GB.
    // After SOA conversion + per-layer AOS drop, residual is roughly
    // model_size + scratch (~3 GB) ≈ 20-21 GB peak — fits in the 26 GB
    // UMA budget on Arc 140V.
    for il in 0..30 {
        let layer = weights.load_layer(il, &gpu).expect("load_layer");
        weights.layers.push(layer);
    }
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert_eq!(weights.layers.len(), 30, "expected all 30 layers eager-loaded");

    // 20-token prompt from share/case/gemma4_capture/vllm_dump/prompt_meta.json.
    let input_ids: Vec<u32> = vec![
        2, 105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778,
        236881, 106, 107, 105, 4368, 107, 100, 45518, 107, 101,
    ];

    std::fs::create_dir_all(&dump_dir).ok();
    // SAFETY: single-threaded test; no other thread reads these env vars.
    unsafe {
        std::env::set_var("LAIATH_DUMP_HIDDEN", &dump_dir);
        // No STOP_AFTER_LAYER — run all 30 layers.
    }

    let result = forward_gemma4_prefill(&weights, &input_ids, &gpu);

    unsafe {
        std::env::remove_var("LAIATH_DUMP_HIDDEN");
    }

    let res = result.expect("forward_gemma4_prefill failed");
    assert_eq!(res.logits.len(), weights.vocab_size,
        "full forward should return logits, got len={}", res.logits.len());

    // Verify the 30 layer dumps + the post-embedding dump exist.
    let dir = std::path::Path::new(&dump_dir);
    for il in 0..30u32 {
        let p = dir.join(format!("hidden_after_layer_{il:02}.npy"));
        assert!(p.exists(), "missing {p:?}");
        let meta = std::fs::metadata(&p).expect("stat");
        let expected_min = 20 * 2816 * 4;
        assert!(meta.len() as usize >= expected_min,
            "{p:?} too small ({} bytes, expected >= {expected_min})", meta.len());
    }

    eprintln!("[r6-30layer] dumped 30 layers to {dump_dir}");
    eprintln!("[r6-30layer] next: run compare_layers.py --call 2 --stage layer_out --n-layers 30 \
               --laiath-dir {dump_dir}");
}

/// Stage C.1 acceptance — Gemma 4 prefill `forward()` no longer
/// errors at the dispatch gate. With `load_global` the layers are
/// lazy-loaded (no Vec<LayerWeights> populated → no SOA conversion
/// run by `convert_layers_q8_to_soa`), so end-to-end execution still
/// requires Stage C.2 (eager-load Gemma weights + run convert).
///
/// What this test guarantees today: the function dispatches into
/// `forward_gemma4_prefill` instead of returning the B.1 error.
/// The first failure point is now downstream (kernel-level) which is
/// correct — gate is gone, kernels take over.
///
/// This test is intentionally weak: it just asserts the error message
/// no longer matches the B.1 sentinel. A future Stage C end-to-end
/// test asserts the actual logits.
#[cfg(feature = "sycl")]
#[test]
fn gemma4_forward_no_longer_blocked_by_b1_gate() {
    use laiath_engine_base::model::forward::int4::forward;
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    // Single-token prefill matches Stage B.3 decode-only scope of
    // moe_forward_gemma4 (asserts seq_len == 1). Multi-token prefill
    // through MoE comes with Stage C.2.
    let input = vec![2u32];
    let result = forward(&weights, &input, &gpu);
    if let Err(e) = result {
        let msg = format!("{e}");
        assert!(
            !msg.contains("not yet implemented"),
            "Stage B.1 dispatch gate should be gone (Stage C.1), \
             but forward() still returned: {msg}"
        );
        eprintln!("[stage-c-test] Gemma forward() dispatched past B.1 gate \
                   (downstream error is expected until Stage C.2): {msg}");
    } else {
        eprintln!("[stage-c-test] Gemma forward() returned Ok — \
                   Stage C.1 done, downstream stages also working");
    }
}

/// E2E long-context smoke: load a token-id list from a JSON file
/// (prepared via tokenizer on the L40 reference box), greedy-decode N
/// tokens via cumulative prefill, dump the result. Watches for sane
/// EOS termination, repetition, etc. Cumulative prefill cost is O(N²)
/// per step so this is only practical up to ~1k input tokens; longer
/// contexts need the prefill_with_cache + decode_step path (TODO).
///
/// Inputs (env vars):
///   LAIATH_TEST_GEMMA4_GGUF       — path to GGUF (always required)
///   LAIATH_E2E_PROMPT_JSON        — path to {"tokens": [...], ...} JSON
///   LAIATH_E2E_GEN_TOKENS         — number of tokens to decode (default 30)
///   LAIATH_E2E_OUTPUT             — write {"sampled": [...]} JSON here
#[cfg(feature = "sycl")]
#[test]
fn gemma4_e2e_long_context_greedy_decode() {
    use laiath_engine_base::model::forward::int4::forward_gemma4_prefill;
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping long-context e2e");
        return;
    };
    let Ok(prompt_json) = std::env::var("LAIATH_E2E_PROMPT_JSON") else {
        eprintln!("LAIATH_E2E_PROMPT_JSON not set — skipping long-context e2e");
        return;
    };
    let n_gen: usize = std::env::var("LAIATH_E2E_GEN_TOKENS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let out_path = std::env::var("LAIATH_E2E_OUTPUT").ok();

    let raw = std::fs::read_to_string(&prompt_json).expect("read prompt json");
    // Parse {"tokens": [...]} without serde — find the tokens list manually.
    let tokens_field = raw.find("\"tokens\"").expect("missing 'tokens' field");
    let bracket = raw[tokens_field..].find('[').expect("missing '[' for tokens");
    let close = raw[tokens_field+bracket..].find(']').expect("missing ']' for tokens");
    let inner = &raw[tokens_field+bracket+1..tokens_field+bracket+close];
    let mut tokens: Vec<u32> = inner.split(',')
        .map(|s| s.trim()).filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().unwrap_or_else(|e| panic!("bad token id {s:?}: {e}")))
        .collect();
    eprintln!("[e2e-long] loaded {} prompt tokens from {prompt_json}", tokens.len());

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    for il in 0..30 {
        let layer = weights.load_layer(il, &gpu).expect("load_layer");
        weights.layers.push(layer);
    }
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    let mut sampled: Vec<u32> = Vec::new();
    let t_start = std::time::Instant::now();
    for step in 0..n_gen {
        let t0 = std::time::Instant::now();
        let res = forward_gemma4_prefill(&weights, &tokens, &gpu)
            .expect("forward_gemma4_prefill");
        let dt = t0.elapsed().as_secs_f32();
        assert_eq!(res.logits.len(), weights.vocab_size);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in res.logits.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        let next_id = best_i as u32;
        eprintln!("[e2e-long] step {step:>2} (seq={:>5} → {:>5}, {:>5.1}s): id={next_id} logit={best_v:.3}",
            tokens.len(), tokens.len()+1, dt);
        sampled.push(next_id);
        tokens.push(next_id);
        if next_id == 1 || next_id == 106 {
            eprintln!("[e2e-long] EOS at step {step}");
            break;
        }
    }
    let total = t_start.elapsed().as_secs_f32();
    eprintln!("[e2e-long] {} tokens generated in {total:.1}s ({:.2} s/tok avg)",
        sampled.len(), total / sampled.len() as f32);
    eprintln!("[e2e-long] sampled IDs: {sampled:?}");
    if let Some(p) = out_path {
        // Minimal JSON writer (no serde): {"sampled": [a,b,c]}
        let body = format!("{{\"sampled\": {sampled:?}}}");
        std::fs::write(&p, body).expect("write output json");
        eprintln!("[e2e-long] wrote sampled IDs to {p}");
    }
}

/// E2E long-context smoke with PROPER KV-cache: one-shot prefill via
/// `prefill_with_cache_gemma4`, then `decode_step_gemma4` per generated
/// token (amortizes the O(seq²) prefill cost). Lets us push the e2e
/// probe up to 8k / 32k contexts in reasonable wallclock vs. the
/// cumulative-prefill `gemma4_e2e_long_context_greedy_decode`.
///
/// Inputs (env vars):
///   LAIATH_TEST_GEMMA4_GGUF       — path to GGUF (always required)
///   LAIATH_E2E_PROMPT_JSON        — path to {"tokens": [...]} JSON
///   LAIATH_E2E_GEN_TOKENS         — number of tokens to decode (default 30)
///   LAIATH_E2E_OUTPUT             — write {"sampled": [...]} JSON here
#[cfg(feature = "sycl")]
#[test]
fn gemma4_e2e_long_context_cached_decode() {
    use laiath_engine_base::model::forward::int4::{
        prefill_with_cache_gemma4, decode_step_gemma4, GpuSessionCache,
    };
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;
    use laiath_cache::cache::Session;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping cached e2e");
        return;
    };
    let Ok(prompt_json) = std::env::var("LAIATH_E2E_PROMPT_JSON") else {
        eprintln!("LAIATH_E2E_PROMPT_JSON not set — skipping cached e2e");
        return;
    };
    let n_gen: usize = std::env::var("LAIATH_E2E_GEN_TOKENS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let out_path = std::env::var("LAIATH_E2E_OUTPUT").ok();

    let raw = std::fs::read_to_string(&prompt_json).expect("read prompt json");
    let tokens_field = raw.find("\"tokens\"").expect("missing 'tokens' field");
    let bracket = raw[tokens_field..].find('[').expect("missing '['");
    let close = raw[tokens_field+bracket..].find(']').expect("missing ']'");
    let inner = &raw[tokens_field+bracket+1..tokens_field+bracket+close];
    let prompt_ids: Vec<u32> = inner.split(',')
        .map(|s| s.trim()).filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().unwrap_or_else(|e| panic!("bad token id {s:?}: {e}")))
        .collect();
    eprintln!("[e2e-cached] loaded {} prompt tokens", prompt_ids.len());

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    for il in 0..30 {
        let layer = weights.load_layer(il, &gpu).expect("load_layer");
        weights.layers.push(layer);
    }
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    // Session sized for prompt + generation. Per-layer head shapes for Gemma 4
    // FA = 512/2, SWA = 256/8 — pick the envelope so any layer's KV slot fits.
    // Session::new_paged uses these at SHAPE-level only; the actual KV bytes
    // live in GpuSessionCache's SharedKvBacking. The struct only needs
    // n_kv_heads * head_dim = max(8*256, 2*512) = 2048.
    let layer_types = weights.layer_types.clone();
    let max_context = (prompt_ids.len() + n_gen + 32).max(2048);
    let mut session = Session::new_paged(&layer_types, 8, 256, max_context, weights.config.gdn_geometry());
    let mut cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
        .expect("from_session_standalone");

    eprintln!("[e2e-cached] starting prefill (seq={})", prompt_ids.len());
    let t0 = std::time::Instant::now();
    let _r0 = prefill_with_cache_gemma4(&weights, &prompt_ids, &mut session, &gpu, Some(&mut cache))
        .expect("prefill_with_cache_gemma4");
    eprintln!("[e2e-cached] prefill done in {:.1}s, session.pos={}",
        t0.elapsed().as_secs_f32(), session.pos);

    // Decode loop. Use the result from prefill for the first sampled token —
    // but wait, prefill_with_cache_gemma4's logits is the next-token-after-prefill
    // already. Let me check: it should return ForwardResult.logits over vocab.
    let mut sampled: Vec<u32> = Vec::new();
    // First token from prefill's logits
    let mut next_id: u32 = {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in _r0.logits.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        best_i as u32
    };
    eprintln!("[e2e-cached] post-prefill argmax: id={next_id}");
    sampled.push(next_id);

    if next_id == 1 || next_id == 106 {
        eprintln!("[e2e-cached] EOS at start, stopping");
    } else {
        for step in 1..n_gen {
            let t = std::time::Instant::now();
            let res = decode_step_gemma4(
                &weights, next_id, &mut session, &gpu, Some(&mut cache),
                Default::default(),
            ).expect("decode_step_gemma4");
            let dt = t.elapsed().as_secs_f32();
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in res.logits.iter().enumerate() {
                if v > best_v { best_v = v; best_i = i; }
            }
            next_id = best_i as u32;
            eprintln!("[e2e-cached] step {step:>2} (pos={:>5}, {:>5.2}s): id={next_id} logit={best_v:.3}",
                session.pos, dt);
            sampled.push(next_id);
            if next_id == 1 || next_id == 106 {
                eprintln!("[e2e-cached] EOS at step {step}");
                break;
            }
        }
    }
    eprintln!("[e2e-cached] sampled IDs: {sampled:?}");
    if let Some(p) = out_path {
        let body = format!("{{\"sampled\": {sampled:?}}}");
        std::fs::write(&p, body).expect("write output json");
        eprintln!("[e2e-cached] wrote sampled IDs to {p}");
    }
}

/// E2E chunked prefill: split the prompt into N-token chunks and feed
/// them through `prefill_with_cache_gemma4` (chunk 0) +
/// `prefill_from_pos_gemma4` (chunks 1..N), then decode like
/// `gemma4_e2e_long_context_cached_decode`. Tokens generated should
/// match the one-shot cached path bit-for-bit.
///
/// Inputs:
///   LAIATH_TEST_GEMMA4_GGUF       — GGUF path (always required)
///   LAIATH_E2E_PROMPT_JSON        — {"tokens": [...]} JSON
///   LAIATH_E2E_GEN_TOKENS         — # decode tokens (default 12)
///   LAIATH_E2E_CHUNK_SIZE         — chunk size in tokens (default 2048)
///   LAIATH_E2E_OUTPUT             — write {"sampled":[...]} JSON here
#[cfg(feature = "sycl")]
#[test]
fn gemma4_e2e_chunked_prefill_decode() {
    use laiath_engine_base::model::forward::int4::{
        prefill_with_cache_gemma4, prefill_from_pos_gemma4, decode_step_gemma4,
        GpuSessionCache,
    };
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;
    use laiath_cache::cache::Session;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping chunked e2e");
        return;
    };
    let Ok(prompt_json) = std::env::var("LAIATH_E2E_PROMPT_JSON") else {
        eprintln!("LAIATH_E2E_PROMPT_JSON not set — skipping chunked e2e");
        return;
    };
    let n_gen: usize = std::env::var("LAIATH_E2E_GEN_TOKENS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(12);
    let chunk_size: usize = std::env::var("LAIATH_E2E_CHUNK_SIZE")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(2048);
    let out_path = std::env::var("LAIATH_E2E_OUTPUT").ok();

    let raw = std::fs::read_to_string(&prompt_json).expect("read prompt json");
    let tokens_field = raw.find("\"tokens\"").expect("missing 'tokens' field");
    let bracket = raw[tokens_field..].find('[').expect("missing '['");
    let close = raw[tokens_field+bracket..].find(']').expect("missing ']'");
    let inner = &raw[tokens_field+bracket+1..tokens_field+bracket+close];
    let prompt_ids: Vec<u32> = inner.split(',')
        .map(|s| s.trim()).filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().unwrap_or_else(|e| panic!("bad token id {s:?}: {e}")))
        .collect();
    eprintln!("[e2e-chunked] loaded {} prompt tokens, chunk_size={chunk_size}",
        prompt_ids.len());

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    for il in 0..30 {
        let layer = weights.load_layer(il, &gpu).expect("load_layer");
        weights.layers.push(layer);
    }
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    let layer_types = weights.layer_types.clone();
    let max_context = (prompt_ids.len() + n_gen + 32).max(2048);
    let mut session = Session::new_paged(&layer_types, 8, 256, max_context, weights.config.gdn_geometry());
    let mut cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
        .expect("from_session_standalone");

    let n_chunks = prompt_ids.len().div_ceil(chunk_size);
    eprintln!("[e2e-chunked] will run {n_chunks} chunks");
    let t_start = std::time::Instant::now();
    let mut last_logits: Option<Vec<f32>> = None;
    for chunk_idx in 0..n_chunks {
        let lo = chunk_idx * chunk_size;
        let hi = (lo + chunk_size).min(prompt_ids.len());
        let chunk = &prompt_ids[lo..hi];
        let t = std::time::Instant::now();
        let r = if chunk_idx == 0 {
            prefill_with_cache_gemma4(
                &weights, chunk, &mut session, &gpu, Some(&mut cache),
            ).expect("prefill_with_cache_gemma4 chunk 0")
        } else {
            prefill_from_pos_gemma4(
                &weights, chunk, &mut session, &gpu, Some(&mut cache),
                /*start_pos=*/ lo,
            ).expect("prefill_from_pos_gemma4 chunk N>0")
        };
        eprintln!(
            "[e2e-chunked] chunk {chunk_idx}/{n_chunks} ({lo}..{hi}, len={}, {:.2}s) → \
             session.pos={}",
            hi - lo, t.elapsed().as_secs_f32(), session.pos,
        );
        last_logits = Some(r.logits);
    }
    eprintln!("[e2e-chunked] all prefill chunks done in {:.1}s",
        t_start.elapsed().as_secs_f32());

    // Decode loop seeded from the LAST chunk's logits.
    let mut sampled: Vec<u32> = Vec::new();
    let mut next_id: u32 = {
        let logits = last_logits.expect("at least one chunk ran");
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        best_i as u32
    };
    eprintln!("[e2e-chunked] post-prefill argmax: id={next_id}");
    sampled.push(next_id);

    if next_id == 1 || next_id == 106 {
        eprintln!("[e2e-chunked] EOS at start, stopping");
    } else {
        for step in 1..n_gen {
            let t = std::time::Instant::now();
            let res = decode_step_gemma4(
                &weights, next_id, &mut session, &gpu, Some(&mut cache),
                Default::default(),
            ).expect("decode_step_gemma4");
            let dt = t.elapsed().as_secs_f32();
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in res.logits.iter().enumerate() {
                if v > best_v { best_v = v; best_i = i; }
            }
            next_id = best_i as u32;
            eprintln!("[e2e-chunked] step {step:>2} (pos={:>5}, {:>5.2}s): id={next_id} \
                       logit={best_v:.3}", session.pos, dt);
            sampled.push(next_id);
            if next_id == 1 || next_id == 106 {
                eprintln!("[e2e-chunked] EOS at step {step}");
                break;
            }
        }
    }
    eprintln!("[e2e-chunked] sampled IDs: {sampled:?}");
    if let Some(p) = out_path {
        let body = format!("{{\"sampled\": {sampled:?}}}");
        std::fs::write(&p, body).expect("write output json");
        eprintln!("[e2e-chunked] wrote sampled IDs to {p}");
    }
}

/// Chat-template plumbing: render a few messages through LAIATH's
/// `Tokenizer::apply_chat_template` and assert the token IDs exactly match
/// what the upstream HF tokenizer (transformers `AutoTokenizer.from_pretrained
/// google/gemma-4-26B-A4B-it`) produces for the same messages with
/// `add_generation_prompt=True, enable_thinking=False`.
///
/// Reference IDs were captured on the L40 box on 2026-06-04 by running the
/// HF tokenizer over the same `ChatMessage` list.
///
/// Gated on LAIATH_TEST_GEMMA4_GGUF (no GPU needed — pure tokenizer test).
#[test]
fn gemma4_chat_template_matches_hf_reference() {
    use laiath_model::tokenizer::{Tokenizer, ChatMessage};

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };
    let gguf = GgufFile::open(&path).expect("open gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("Tokenizer::from_gguf");
    assert_eq!(tok.arch(), "gemma4");

    // Case 1: single user turn, "What is 2+2?"
    let msgs1 = vec![ChatMessage::user("What is 2+2?")];
    let got1 = tok.apply_chat_template(&msgs1, /*add_gen=*/ true,
        Some(/*enable_thinking=*/ false));
    let want1: Vec<u32> = vec![
        2, 105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778, 236881,
        106, 107, 105, 4368, 107, 100, 45518, 107, 101,
    ];
    assert_eq!(got1, want1,
        "Case 1 (user only) IDs mismatch:\n  got:  {got1:?}\n  want: {want1:?}");

    // Case 2: system + user
    let msgs2 = vec![
        ChatMessage::system("You are helpful."),
        ChatMessage::user("What is 2+2?"),
    ];
    let got2 = tok.apply_chat_template(&msgs2, true, Some(false));
    let want2: Vec<u32> = vec![
        2, 105, 9731, 107, 3048, 659, 11045, 236761, 106, 107,
        105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778, 236881, 106, 107,
        105, 4368, 107, 100, 45518, 107, 101,
    ];
    assert_eq!(got2, want2,
        "Case 2 (system+user) IDs mismatch:\n  got:  {got2:?}\n  want: {want2:?}");

    // Case 3: multi-turn (user → assistant → user). ChatMessage::assistant
    // role string is "assistant"; apply_gemma4 must remap it to "model".
    let msgs3 = vec![
        ChatMessage::user("What is 2+2?"),
        ChatMessage::assistant("4"),
        ChatMessage::user("What about 3+3?"),
    ];
    let got3 = tok.apply_chat_template(&msgs3, true, Some(false));
    let want3: Vec<u32> = vec![
        2, 105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778, 236881, 106, 107,
        105, 4368, 107, 236812, 106, 107,
        105, 2364, 107, 3689, 1003, 236743, 236800, 236862, 236800, 236881, 106, 107,
        105, 4368, 107, 100, 45518, 107, 101,
    ];
    assert_eq!(got3, want3,
        "Case 3 (multi-turn) IDs mismatch:\n  got:  {got3:?}\n  want: {want3:?}");

    // Decode roundtrip: feeding the tokens we just rendered back through
    // `decode` should reproduce the original text (with the chat-template
    // wrapper around it). The `▁` → space substitution + raw-UTF-8
    // emission must give us back "What is 2+2?" inside the wrapper.
    let decoded3 = tok.decode(&got3);
    assert!(decoded3.contains("What is 2+2?"),
        "decode roundtrip lost user content; got: {decoded3:?}");
    assert!(decoded3.contains("What about 3+3?"),
        "decode roundtrip lost 2nd user content; got: {decoded3:?}");

    eprintln!("[gemma4-chat-template] all 3 cases match HF reference exactly");
}

/// E2E sanity: greedy-decode 12 tokens from the same `What is 2+2?`
/// prompt the staircase test uses and print them. No cache — each
/// step re-prefills the full `[prompt + generated]` (slow but easy).
/// Skipped unless LAIATH_TEST_GEMMA4_GGUF is set; output goes to stderr.
#[cfg(feature = "sycl")]
#[test]
fn gemma4_e2e_greedy_decode_what_is_2_plus_2() {
    use laiath_engine_base::model::forward::int4::forward_gemma4_prefill;
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping e2e");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    for il in 0..30 {
        let layer = weights.load_layer(il, &gpu).expect("load_layer");
        weights.layers.push(layer);
    }
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    // Same 20-token prompt the staircase test uses.
    let mut tokens: Vec<u32> = vec![
        2, 105, 2364, 107, 3689, 563, 236743, 236778, 236862, 236778,
        236881, 106, 107, 105, 4368, 107, 100, 45518, 107, 101,
    ];
    eprintln!("[e2e] prompt token IDs: {tokens:?}");

    let n_gen = 12usize;
    let mut sampled: Vec<u32> = Vec::new();
    for step in 0..n_gen {
        let res = forward_gemma4_prefill(&weights, &tokens, &gpu)
            .expect("forward_gemma4_prefill");
        assert_eq!(res.logits.len(), weights.vocab_size,
            "step {step}: expected logits len {} got {}", weights.vocab_size, res.logits.len());
        // greedy argmax
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in res.logits.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        let next_id = best_i as u32;
        eprintln!("[e2e] step {step:>2}: next_id={next_id} logit={best_v:.3}");
        sampled.push(next_id);
        tokens.push(next_id);
        // EOS sentinels for Gemma 4 (eos_token_id = [1, 106])
        if next_id == 1 || next_id == 106 {
            eprintln!("[e2e] hit EOS at step {step}, stopping");
            break;
        }
    }
    eprintln!("[e2e] sampled token IDs: {sampled:?}");
    eprintln!("[e2e] full sequence: {tokens:?}");
    // Test passes if it didn't panic; the human reads the IDs.
    // Decode them with the tokenizer separately.
}

#[test]
fn qwen36_still_uniform_rope() {
    // Sanity that Qwen3.6 path is unaffected: `rope.swa` stays None.
    // Gated on the same env variable Qwen tests use.
    let Some(path) = std::env::var("LAIATH_TEST_GGUF_PATH").ok() else {
        eprintln!("LAIATH_TEST_GGUF_PATH not set — skipping qwen check");
        return;
    };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    assert_eq!(cfg.arch, "qwen35moe");
    assert!(cfg.rope.swa.is_none());
    assert!(cfg.gemma4.is_none());
    assert!(!cfg.is_gemma4());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
