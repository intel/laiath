// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bonsai rotated batched verify parity (plan C-ROTV, WP-S1q2b/U2).
//!
//! On a Hadamard-rotated trunk (Ternary Bonsai 27B, type-143) the batched
//! `fast_batched_verify_qwen` rows must equal `decode_step_fast` bitwise, the
//! snapshot rollback must equal the AR-only state, and the bf16 conv shadow must
//! stay coherent with the f32 conv after an all-accept verify and after a rollback.
//! Needs `LAIATH_TEST_GPU=1` and `LAIATH_TEST_BONSAI_GGUF`; prints `SKIP: <reason>` otherwise.
//!
//! Run (U2):
//!   cd laiath && LAIATH_TEST_GPU=1 LAIATH_TEST_BONSAI_GGUF=<gguf> ONEAPI_DEVICE_SELECTOR=level_zero:0 \
//!     cargo test -p laiath-core --release --features sycl --test bonsai_rot_verify_parity_test \
//!     -- bonsai_rot_verify_matches_decode --exact --nocapture

#![cfg(feature = "sycl")]

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    decode_step, decode_step_fast, fast_batched_verify_qwen, prefill_with_cache_qwen,
    GpuSessionCache,
};
use laiath_core::model::gdn_pertok_pool::GdnPertokPool;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

fn gpu_enabled() -> bool {
    std::env::var("LAIATH_TEST_GPU").ok().as_deref() == Some("1")
}

const WIDTHS: [usize; 3] = [2, 3, 4];
/// Widest verify (4) needs 4 fed tokens + its bonus.
const CHAIN: usize = 4 + 1;
const PROMPT: &str =
    "Write a short Python function that returns the n-th Fibonacci number, then explain how it works.";

fn top2(logits: &[f32]) -> ((u32, f32), (u32, f32)) {
    let (mut a, mut b) = ((0u32, f32::NEG_INFINITY), (0u32, f32::NEG_INFINITY));
    for (i, &x) in logits.iter().enumerate() {
        if x > a.1 {
            b = a;
            a = (i as u32, x);
        } else if x > b.1 {
            b = (i as u32, x);
        }
    }
    (a, b)
}

/// RT-37: every GDN layer's `gdn_conv_states_bf16` equals, byte for byte, a
/// test-side `laiath_esimd_f32_to_bf16_copy` of its `gdn_conv_states`.
fn conv_bf16_coherent(gpu: &GpuDevice, cache: &GpuSessionCache) -> bool {
    gpu.sync();
    let mut ok = true;
    for i in 0..cache.gdn_conv_states_bf16.len() {
        let n = cache.gdn_conv_states[i].len();
        let scratch = gpu.alloc::<u16>(n).expect("alloc scratch");
        unsafe {
            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                cache.gdn_conv_states[i].as_ptr(),
                scratch.as_mut_ptr(),
                n as i32,
            );
        }
        gpu.sync();
        let mut want = vec![0u16; n];
        scratch.copy_to_host(&mut want).expect("scratch d2h");
        let mut got = vec![0u16; n];
        cache.gdn_conv_states_bf16[i].copy_to_host(&mut got).expect("bf16 conv d2h");
        if want != got {
            eprintln!("[rotv] bf16 conv mismatch at gdn layer {i}");
            ok = false;
        }
    }
    ok
}

/// f32 recurrent state + f32 conv of every GDN layer, as host vectors.
fn read_gdn_f32(gpu: &GpuDevice, cache: &GpuSessionCache) -> Vec<(Vec<f32>, Vec<f32>)> {
    gpu.sync();
    (0..cache.gdn_states.len())
        .map(|i| {
            let mut s = vec![0.0f32; cache.gdn_states[i].len()];
            cache.gdn_states[i].copy_to_host(&mut s).expect("state d2h");
            let mut c = vec![0.0f32; cache.gdn_conv_states[i].len()];
            cache.gdn_conv_states[i].copy_to_host(&mut c).expect("conv d2h");
            (s, c)
        })
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bonsai_rot_verify_matches_decode() {
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let Ok(path) = std::env::var("LAIATH_TEST_BONSAI_GGUF") else {
        eprintln!("SKIP: LAIATH_TEST_BONSAI_GGUF not set");
        return;
    };
    assert_ne!(
        std::env::var("LAIATH_ROT_VERIFY_SEQ").ok().as_deref(),
        Some("1"),
        "the parity test exercises the batched route; unset LAIATH_ROT_VERIFY_SEQ"
    );

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open bonsai gguf");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load bonsai");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert!(weights.hadamard.is_some(), "Bonsai trunk must be Hadamard-rotated");
    let vocab = weights.vocab_size;
    let eos = tokenizer.eos_token_id;

    let prompt = tokenizer.apply_chat_template(&[ChatMessage::user(PROMPT)], true, Some(false));
    let prompt_len = prompt.len();
    let max_context = prompt_len + CHAIN + 16;
    eprintln!(
        "[rotv] gguf={path} device={} prompt_len={prompt_len} vocab={vocab} output_dtype={}",
        gpu.device_name(), weights.output_dtype,
    );

    let layer_types = weights.layer_types.clone();
    let prefill_fresh = || -> (Session, GpuSessionCache, u32) {
        let mut sess = Session::new_paged(
            &layer_types, weights.n_kv_heads, weights.head_dim, max_context,
            weights.config.gdn_geometry(),
        );
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &weights, &gpu)
            .expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, max_context).expect("allocate_paged_blocks");
        }
        let mut emb: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
        let pre = prefill_with_cache_qwen(
            &weights, &prompt, &mut sess, &gpu, Some(&mut cache), Vec::new(), &mut emb,
        ).expect("prefill");
        let first = argmax(&pre.logits);
        (sess, cache, first)
    };

    // Chain A: AR fast path.
    let (mut sess, mut cache, first) = prefill_fresh();
    let mut chain = vec![first];
    for _ in 1..CHAIN {
        let r = decode_step_fast(
            &weights, *chain.last().unwrap(), &mut sess, &gpu, Some(&mut cache),
            eos, false, false,
        ).expect("decode_step_fast");
        chain.push(r.next_token);
    }
    drop((sess, cache));
    eprintln!("[rotv] chain={chain:?}");

    // Chain B: reference logits (row i = logits after feeding chain[i]).
    let (mut sess, mut cache, first_b) = prefill_fresh();
    assert_eq!(first_b, first, "prefill argmax differs between two fresh prefills");
    let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(CHAIN - 1);
    for i in 0..CHAIN - 1 {
        let r = decode_step(&weights, chain[i], &mut sess, &gpu, Some(&mut cache), None)
            .expect("decode_step");
        let tok = r.next_token.unwrap_or_else(|| argmax(&r.logits));
        assert_eq!(tok, chain[i + 1], "decode_step and decode_step_fast disagree at {}", i + 1);
        ref_logits.push(r.logits);
    }
    drop((sess, cache));
    let ar_margins: Vec<f32> = ref_logits.iter().map(|l| { let (a, b) = top2(l); a.1 - b.1 }).collect();

    // ---- accept leg: batched verify rows == decode rows, m in {2,3,4}.
    let mut failed: Vec<usize> = Vec::new();
    for &m in &WIDTHS {
        let (mut sess, mut cache, first_m) = prefill_fresh();
        assert_eq!(first_m, first, "prefill argmax differs between two fresh prefills");
        let mut pool = GdnPertokPool::new(1);
        let res = fast_batched_verify_qwen(
            &weights, &chain[..m], &mut sess, &gpu, &mut cache, &mut pool, 0,
            eos, false, false,
        ).expect("fast_batched_verify_qwen");
        assert!(!cache.seq_verify_pending(), "the batched route must not set the seq marker");
        let mut vlog = vec![0.0f32; m * vocab];
        cache.verify_logits_batch.as_ref().expect("verify_logits_batch")
            .copy_to_host(&mut vlog).expect("verify logits d2h");

        let mut max_delta = 0.0f32;
        let mut nonfinite = 0usize;
        let mut argmax_equal = true;
        for i in 0..m {
            let row = &vlog[i * vocab..(i + 1) * vocab];
            for (x, y) in row.iter().zip(ref_logits[i].iter()) {
                if !x.is_finite() { nonfinite += 1; continue; }
                max_delta = max_delta.max((x - y).abs());
            }
            if res.next_tokens[i] != chain[i + 1] { argmax_equal = false; }
        }
        let min_margin = ar_margins[..m].iter().cloned().fold(f32::INFINITY, f32::min);
        println!(
            "ROTV m={m} route=batched argmax_equal={} max_logit_delta={max_delta:.4} min_top2_margin={min_margin:.4}",
            argmax_equal as u8,
        );
        if !argmax_equal || nonfinite != 0 || max_delta != 0.0 { failed.push(m); }
        if m == 4 {
            // all-accept verify: the bf16 conv shadow tracks the f32 conv (RT-37).
            let ok = conv_bf16_coherent(&gpu, &cache);
            println!("ROTV bf16_conv_coherent={} leg=accept", ok as u8);
            assert!(ok, "bf16 conv shadow incoherent after all-accept rotated verify");
        }
    }
    assert!(failed.is_empty(), "rotated verify != decode rows at m={failed:?}");

    // ---- rollback leg (RT-26): reject at index 1, roll back, one AR step == AR-only run.
    let wrong = if chain[2] == 0 { 1 } else { chain[2] - 1 };
    let draft = [chain[0], chain[1], wrong, chain[3]];
    let (mut sess, mut cache, _) = prefill_fresh();
    let verify_start = sess.pos;
    let mut pool = GdnPertokPool::new(1);
    let res = fast_batched_verify_qwen(
        &weights, &draft, &mut sess, &gpu, &mut cache, &mut pool, 0, eos, false, false,
    ).expect("fast_batched_verify_qwen (reject)");
    assert_eq!(res.next_tokens[0], chain[1]);
    assert_eq!(res.next_tokens[1], chain[2], "row 1 must predict the AR token");
    let commit_idx = 1usize;
    let rb_bytes = cache.rollback_gdn_to_committed(&pool, 0, &mut sess, verify_start, commit_idx);
    assert_eq!(sess.pos, verify_start + commit_idx + 1);
    let coherent_rb = conv_bf16_coherent(&gpu, &cache);
    println!("ROTV bf16_conv_coherent={} leg=rollback", coherent_rb as u8);
    assert!(coherent_rb, "bf16 conv shadow incoherent after rotated rollback");
    let ar_next = decode_step_fast(
        &weights, chain[2], &mut sess, &gpu, Some(&mut cache), eos, false, false,
    ).expect("AR step after rollback").next_token;
    let got = read_gdn_f32(&gpu, &cache);

    let (mut sess_b, mut cache_b, _) = prefill_fresh();
    let mut ref_next = 0u32;
    for &t in &chain[..3] {
        ref_next = decode_step_fast(
            &weights, t, &mut sess_b, &gpu, Some(&mut cache_b), eos, false, false,
        ).expect("AR-only step").next_token;
    }
    let want = read_gdn_f32(&gpu, &cache_b);
    assert_eq!(ar_next, ref_next, "AR step after rollback != AR-only run");
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.0 == w.0, "f32 GDN state differs from AR-only run at gdn layer {i}");
        assert!(g.1 == w.1, "f32 conv differs from AR-only run at gdn layer {i}");
    }
    // Test-computed byte count: f32 state + (f32 conv + bf16 conv) per GDN layer (WP-S1q2a count).
    let n_bytes: usize = (0..cache.gdn_conv_states_bf16.len())
        .map(|i| cache.gdn_states[i].len() * 4 + cache.gdn_conv_states[i].len() * 4
            + cache.gdn_conv_states[i].len() * 2)
        .sum();
    assert!(n_bytes > 0);
    assert_eq!(rb_bytes, n_bytes, "rollback byte count != test-computed sum");
    println!("ROTV rollback ok=1 bytes={n_bytes}");
}
