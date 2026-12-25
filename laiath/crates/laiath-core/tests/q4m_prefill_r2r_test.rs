// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Issue 301: a qwen4moe prefill of more than 64 tokens must be run-to-run bit-repeatable in the environment the
//! process runs with (the default env unless the caller exports a knob). For each prompt length, `REPEATS`
//! identical prefills, each in a fresh one-session paged rig in the same process, must give bit-identical
//! last-row logits and bit-identical device state (GDN recurrent state, GDN conv, PLE conv, FA K / V, indexer).
//!
//! It also prints the prefill wall time of every repeat (`Q4M-PF-MS`; repeat 0 builds the oneDNN primitives, so
//! the mean over repeats 1.. is the steady-state number) for the before / after throughput comparison.
//!
//! Run:
//!   LAIATH_TEST_GGUF=<qwen4moe gguf> cargo test -p laiath-core --features sycl --release \
//!     --test q4m_prefill_r2r_test -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::GpuSessionCache;
use laiath_core::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

/// Target prompt lengths in tokens (the generator rounds up to a whole log entry; 600 gives the issue's 618).
const PROMPT_LENS: [usize; 3] = [600, 2000, 4096];
/// Identical prefills per prompt (repeat 0 is the reference and the primitive-build warm-up).
const REPEATS: usize = 4;

struct Model {
    gpu: GpuDevice,
    weights: ModelWeights,
    tokenizer: Tokenizer,
}

fn load_model() -> Model {
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    eprintln!("[q4m-r2r] gguf = {path}");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    // The engine chases `load` with this pass (batched projections read the SOA copies).
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    Model { gpu, weights, tokenizer }
}

/// Chat-templated prompt of about `target` tokens (same generator as `q4m_cb_batch_n_equiv_test.rs`).
fn make_prompt(tok: &Tokenizer, k: usize, target: usize) -> Vec<u32> {
    const THINGS: [&str; 8] = ["barge", "truck", "mule", "train", "drone", "ferry", "cart", "sled"];
    const PLACES: [&str; 6] = ["Aldburg", "Brissa", "Corvane", "Dunmore", "Estrel", "Fallowick"];
    let build = |count: usize| -> Vec<u32> {
        let mut t = String::from("Read the log below and answer with one short sentence about its first entry.\n");
        for i in 0..count {
            t.push_str(&format!(
                "Entry {i}: the {} number {} travelled from {} to {} carrying {} crates.\n",
                THINGS[(i * 7 + k * 3) % 8], i * 13 + k * 101 + 7, PLACES[(i + k) % 6], PLACES[(i * 5 + k * 2 + 1) % 6], i * 3 + k + 2,
            ));
        }
        tok.apply_chat_template(&[ChatMessage::user(&t)], true, Some(false))
    };
    let base = build(1).len();
    let per = ((build(21).len() - base) / 20).max(1);
    let mut count = (target.saturating_sub(base) / per).max(1);
    while build(count).len() < target {
        count += 1;
    }
    build(count)
}

struct PagedRig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
}

/// The engine pool shape: one KV backing + one coordinator (one session here).
fn build_rig(weights: &ModelWeights, gpu: &GpuDevice, max_ctx: usize) -> PagedRig {
    let n_fa_layers =
        weights.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let page_size = 64usize;
    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let blocks = max_ctx.div_ceil(page_size) + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa_layers, blocks, page_size, kv_stride));
    let backend = KvCacheBackend::new(shared_fa, None, Arc::new(RadixTree::new()));
    let pool = BlockPool::with_blocks(blocks.max(64), max_ctx, 16);
    let coord = KVCacheCoordinator::new(pool, weights.layer_types.clone()).with_backend(backend);
    let coord_arc = Arc::new(Mutex::new(coord));
    let fa_backing = {
        let g = coord_arc.lock().expect("coord poisoned");
        let b = g.backend().expect("backend");
        let d = &b.shared_fa_pool;
        let a = SharedKvBacking::alloc(gpu, d.num_layers(), d.total_blocks_per_layer(), d.page_size(), d.kv_stride())
            .expect("alloc fa_backing");
        Arc::new(a.with_qwen4moe_idx(gpu).expect("with_qwen4moe_idx"))
    };
    PagedRig { coord: coord_arc, fa_backing }
}

fn fnv_bits<T: Copy>(v: &[T], bits: impl Fn(T) -> u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        h ^= bits(*x);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_f32(b: &DeviceBuffer<f32>) -> u64 {
    let mut h = vec![0f32; b.len()];
    b.copy_to_host(&mut h).expect("d2h f32");
    fnv_bits(&h, |x| x.to_bits() as u64)
}

fn hash_u16(b: &DeviceBuffer<u16>) -> u64 {
    let mut h = vec![0u16; b.len()];
    b.copy_to_host(&mut h).expect("d2h u16");
    fnv_bits(&h, |x| x as u64)
}

type StateHashes = Vec<(&'static str, Vec<u64>)>;

fn state_hashes(rig: &PagedRig, gc: &GpuSessionCache) -> StateHashes {
    let mut out: StateHashes = vec![
        ("gdn_state", gc.gdn_states.iter().map(hash_f32).collect()),
        ("gdn_conv", gc.gdn_conv_states.iter().map(hash_f32).collect()),
        ("ple_conv", gc.ple_conv_state.iter().map(hash_f32).collect()),
        ("kv_k", rig.fa_backing.k.iter().map(hash_u16).collect()),
        ("kv_v", rig.fa_backing.v.iter().map(hash_u16).collect()),
        ("idx", rig.fa_backing.idx.iter().map(hash_u16).collect()),
    ];
    out.retain(|(_, v)| !v.is_empty());
    out
}

/// One prefill of `prompt` in a fresh rig: (last-row logits, state hashes, prefill wall ms).
fn one_run(m: &Model, max_ctx: usize, prompt: &[u32]) -> (Vec<f32>, StateHashes, f64) {
    let w = &m.weights;
    let rig = build_rig(w, &m.gpu, max_ctx);
    let mut s = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, max_ctx, w.config.gdn_geometry());
    let mut gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &s, w, &m.gpu, backend, None, Some(rig.fa_backing.clone()), None, None, None, rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    gc.allocate_paged_blocks(&rig.coord, prompt.len()).expect("allocate prompt blocks");
    m.gpu.sync();
    let t = std::time::Instant::now();
    let r = prefill_qwen4moe(w, prompt, &mut s, &m.gpu, Some(&mut gc), 0).expect("prefill_qwen4moe");
    m.gpu.sync();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    (r.logits, state_hashes(&rig, &gc), ms)
}

fn logit_diff(a: &[f32], b: &[f32]) -> (usize, f32) {
    let (mut n, mut d) = (0usize, 0f32);
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            n += 1;
            d = d.max((x - y).abs());
        }
    }
    (n, d)
}

/// " name:eq" or " name:DIFF[layers]" per state component; second value: true when every component is equal.
fn state_diff(a: &StateHashes, b: &StateHashes) -> (String, bool) {
    let (mut s, mut all_eq) = (String::new(), true);
    for ((n, ha), (_, hb)) in a.iter().zip(b) {
        let bad: Vec<usize> = ha.iter().zip(hb).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect();
        all_eq &= bad.is_empty();
        s.push_str(&format!(" {n}:{}", if bad.is_empty() { "eq".to_string() } else { format!("DIFF{bad:?}") }));
    }
    (s, all_eq)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-prefill", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn q4m_prefill_bit_repeatable() {
    let env = std::env::var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC").unwrap_or_else(|_| "unset".into());
    let m = load_model();
    // SAFETY: FFI getter, no pointers.
    let cpp_det = unsafe { laiath_kernels::onednn::laiath_get_prefill_onednn_deterministic() };
    println!("Q4M-R2R-ENV LAIATH_PREFILL_ONEDNN_DETERMINISTIC={env} pgq_det={cpp_det}");
    // Issue 301 default guard: with the knob unset the dense prefill primitives must be deterministic.
    if env == "unset" {
        assert_eq!(cpp_det, 1, "issue 301: pgq dense prefill must be deterministic with the knob unset");
    }
    let mut failures = Vec::new();
    for (k, &target) in PROMPT_LENS.iter().enumerate() {
        let prompt = make_prompt(&m.tokenizer, k, target);
        let n = prompt.len();
        let max_ctx = n + 128;
        let runs: Vec<_> = (0..REPEATS).map(|_| one_run(&m, max_ctx, &prompt)).collect();
        let (base_logits, base_state, _) = &runs[0];
        for (i, (logits, state, ms)) in runs.iter().enumerate() {
            println!("Q4M-PF-MS n={n} rep={i} ms={ms:.2}");
            if i == 0 {
                println!("Q4M-R2R n={n} rep=0 argmax={}", argmax(logits));
                continue;
            }
            let (nd, md) = logit_diff(base_logits, logits);
            let (sd, seq) = state_diff(base_state, state);
            println!("Q4M-R2R n={n} rep={i} argmax={} logits_ndiff={nd} max_abs={md:.6} | state{sd}", argmax(logits));
            if nd != 0 || !seq {
                failures.push(format!("n={n} rep={i} logits_ndiff={nd} state{sd}"));
            }
        }
        let steady: Vec<f64> = runs.iter().skip(1).map(|r| r.2).collect();
        let mean = steady.iter().sum::<f64>() / steady.len() as f64;
        println!("Q4M-PF-MEAN n={n} reps={} mean_ms={mean:.2} tok_per_s={:.1}", steady.len(), n as f64 / mean * 1e3);
    }
    println!("Q4M-R2R-VERDICT {}", if failures.is_empty() { "PASS" } else { "FAIL" });
    assert!(failures.is_empty(), "qwen4moe prefill not bit-repeatable: {failures:?}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
