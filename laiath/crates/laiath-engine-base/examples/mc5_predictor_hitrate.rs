// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MiniCPM5 router-predictor bench (task 11-30-minicpm5-s5-predictor): predictor GGUF load,
//! device forward, and top-16 hit rate against the real router on greedy AR decode.
//!
//! Modes: `probe` (load + one predict per block on zero vectors), `parity` (greedy tokens with
//! router capture off vs on), `hitrate` (per-block and mean hit rate, baselines, CPUREF,
//! SELFCHECK, verdict). Prints the C-REPORT lines; exit 0 only on PASS.
//! S1 quality modes (task 12-01-minicpm5-s5-prefetch-s1-quality, plan.md §C-BENCH): `gen`
//! (greedy ids + text per prompt to `--out`, `OFFLOAD-STATE`, `PROMPT-LEN`, `TEXT-CHECK`),
//! `compare --a --b` (self-tested greedy-id compare, first divergence), `offload` (decode with the
//! pool counters, one `MC5-OFFLOAD` line), `lookahead --dump` (later-token / later-block coverage
//! over a router-capture dump, `LOOKAHEAD-VERDICT`). `gen` and `offload` run under MiniCPM5 expert
//! offload when `LAIATH_MOE_SSD_ENABLE=1` and `LAIATH_MOE_SSD_STORE_DIR` are set.
//! The bin never starts or stops another process; GPU-busy guarding is the caller's.
//!
//! Run:
//!   cargo build --release -p laiath-engine-base --example mc5_predictor_hitrate --features sycl
//!   mc5_predictor_hitrate --mode hitrate --gguf <target.gguf> --predictor <pred.gguf>

#![cfg(feature = "sycl")]

use anyhow::{bail, Context, Result};

use laiath_cache::cache::Session;
use laiath_engine_base::model::config::{ModelArch, ModelConfig};
use laiath_engine_base::model::expert_prefetch::mc5_prefetch_on;
use laiath_engine_base::model::expert_slot_pool::Mc5PoolStats;
use laiath_engine_base::model::expert_ssd_store::{
    convert_if_needed, install_mc5_offload, mc5_offload_enabled, resolve_mc5_offload,
};
use laiath_engine_base::model::forward::int4::{
    decode_step, decode_step_fast_ar, prefill_with_cache_qwen, GpuSessionCache,
};
use laiath_engine_base::model::forward::qwen::router_capture::{self, read_dump, CaptureHost, DUMP_LAYERS};
use laiath_engine_base::model::generate::argmax;
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::router_predictor::{
    compare, cpu_topk, Cmp, HitRate, Lookahead, PredictorDevice, PredictorHost, RowState, TargetDims,
    TargetRouterHost, N_EMBD, N_EXPERT, TOP_K,
};
use laiath_engine_base::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_engine_base::model::weights::{ModelWeights, WeightCache};
use laiath_kernels::gpu::GpuDevice;

struct Args {
    mode: String,
    gguf: String,
    predictor: String,
    corpus: String,
    prompts: Option<usize>,
    tokens_per_prompt: usize,
    min_scored: usize,
    tie_eps: f32,
    max_near_tie_pct: f64,
    max_ctx: usize,
    /// `--ids a,b,..`: corpus entry ids for gen/offload (empty = every non-tool entry).
    ids: Vec<String>,
    /// `--long-ctx-tokens n`: gen appends one synthetic prompt of >= n tokens (0 = none).
    long_ctx_tokens: usize,
    out: String,
    a_path: String,
    b_path: String,
    dump: String,
}

fn parse_args() -> Result<Args> {
    let argv: Vec<String> = std::env::args().collect();
    let mut a = Args {
        mode: String::new(),
        gguf: std::env::var("LAIATH_TEST_GGUF").unwrap_or_default(),
        predictor: String::new(),
        corpus: "workloads/modelenable/prompts/me_prompts.json".into(),
        prompts: None,
        tokens_per_prompt: 256,
        min_scored: 2048,
        tie_eps: 2e-4,
        max_near_tie_pct: 1.0,
        max_ctx: 2048,
        ids: Vec::new(),
        long_ctx_tokens: 1200,
        out: String::new(),
        a_path: String::new(),
        b_path: String::new(),
        dump: String::new(),
    };
    let mut i = 1;
    while i < argv.len() {
        let val = |i: usize| -> Result<String> {
            argv.get(i + 1).cloned().with_context(|| format!("{} needs a value", argv[i]))
        };
        match argv[i].as_str() {
            "--mode" => { a.mode = val(i)?; i += 2; }
            "--gguf" => { a.gguf = val(i)?; i += 2; }
            "--predictor" => { a.predictor = val(i)?; i += 2; }
            "--corpus" => { a.corpus = val(i)?; i += 2; }
            "--prompts" => { a.prompts = Some(val(i)?.parse()?); i += 2; }
            "--tokens-per-prompt" | "--tokens" => { a.tokens_per_prompt = val(i)?.parse()?; i += 2; }
            "--ids" => {
                a.ids = val(i)?.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect();
                i += 2;
            }
            "--long-ctx-tokens" => { a.long_ctx_tokens = val(i)?.parse()?; i += 2; }
            "--out" => { a.out = val(i)?; i += 2; }
            "--a" => { a.a_path = val(i)?; i += 2; }
            "--b" => { a.b_path = val(i)?; i += 2; }
            "--dump" => { a.dump = val(i)?; i += 2; }
            "--min-scored" => { a.min_scored = val(i)?.parse()?; i += 2; }
            "--tie-eps" => { a.tie_eps = val(i)?.parse()?; i += 2; }
            "--max-near-tie-pct" => { a.max_near_tie_pct = val(i)?.parse()?; i += 2; }
            "--max-ctx" => { a.max_ctx = val(i)?.parse()?; i += 2; }
            other => bail!("unknown argument: {other}"),
        }
    }
    Ok(a)
}

#[derive(Default, Clone, Copy)]
struct Stats {
    compared: u64,
    agree: u64,
    near_tie: u64,
    hard: u64,
}

impl Stats {
    fn add(&mut self, c: Cmp) {
        self.compared += 1;
        match c {
            Cmp::Agree => self.agree += 1,
            Cmp::NearTie => self.near_tie += 1,
            Cmp::Hard => self.hard += 1,
        }
    }

    fn line(&self, name: &str) {
        println!(
            "{name} compared={} agree={} near_tie={} hard={}",
            self.compared, self.agree, self.near_tie, self.hard
        );
    }

    fn near_tie_ok(&self, max_pct: f64) -> bool {
        (self.near_tie as f64) * 100.0 <= max_pct * self.compared as f64
    }
}

fn to_u16(v: &[i32]) -> Vec<u16> {
    v.iter().map(|&x| x as u16).collect()
}

/// CPU router (W_r_b on `cur_norm(b)`) against the captured router set, blocks first..=last.
fn selfcheck_row(rows: &RowState, router: &TargetRouterHost, tie_eps: f32, st: &mut Stats) {
    for b in router.first..=router.last {
        let (w, bias) = router.block(b);
        let r = cpu_topk(w, None, bias, rows.cur_norm(b), None, TOP_K);
        st.add(compare(&r.ids, &to_u16(rows.real(b)), r.gap, tie_eps));
    }
}

struct Ctx<'a> {
    weights: &'a ModelWeights,
    gpu: &'a GpuDevice,
    eos: u32,
    max_ctx: usize,
    tokens: usize,
}

/// Greedy decode one prompt: paged prefill of `ids[..n-1]`, then `decode_step(ids[n-1])` onward.
/// With `capture`, `on_row(step, &CaptureHost)` runs after every decode step.
/// Returns (generated tokens, decode steps).
fn run_prompt(
    c: &Ctx,
    ids: &[u32],
    capture: bool,
    mut on_row: impl FnMut(&CaptureHost) -> Result<()>,
) -> Result<(Vec<u32>, usize)> {
    let n = ids.len();
    let mut session = Session::new_paged(
        &c.weights.layer_types, c.weights.n_kv_heads, c.weights.head_dim, c.max_ctx,
        c.weights.config.gdn_geometry(),
    );
    // The standalone cache is paged with empty block tables: allocate the prompt's pages and
    // prefill into the paged pool (engine order, state.rs dspark cold prefill), then grow the
    // table before every decode step (qwen decode_step does not grow it itself).
    let mut cache = GpuSessionCache::from_session_standalone(&session, c.weights, c.gpu)
        .context("from_session_standalone")?;
    let coord = cache.coord.clone().context("standalone cache has no coordinator")?;
    cache.allocate_paged_blocks(&coord, n - 1).context("allocate_paged_blocks")?;
    let mut embeddings = Vec::new();
    prefill_with_cache_qwen(
        c.weights, &ids[..n - 1], &mut session, c.gpu, Some(&mut cache), Vec::new(), &mut embeddings,
    )
    .context("prefill")?;
    let mut generated = Vec::new();
    let mut tok = ids[n - 1];
    let mut steps = 0usize;
    for step in 0..c.tokens {
        cache.ensure_paged_block_capacity_self(session.pos).context("paged block capacity")?;
        let r = decode_step(c.weights, tok, &mut session, c.gpu, Some(&mut cache), None)
            .with_context(|| format!("decode step {step}"))?;
        steps += 1;
        if capture {
            let cap = router_capture::read(c.gpu).context("router_capture::read")?;
            on_row(&cap)?;
        }
        tok = argmax(&r.logits);
        generated.push(tok);
        if tok == c.eos { break; }
    }
    Ok((generated, steps))
}

fn load_corpus(path: &str, tokenizer: &Tokenizer) -> Result<Vec<Vec<u32>>> {
    Ok(load_corpus_named(path, tokenizer)?.into_iter().map(|(_, ids)| ids).collect())
}

/// Corpus entries as `(id, rendered prompt ids)`; an entry without a string `"id"` is named by its
/// array index.
fn load_corpus_named(path: &str, tokenizer: &Tokenizer) -> Result<Vec<(String, Vec<u32>)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("corpus {path}"))?;
    let v: serde_json::Value = serde_json::from_str(&text).context("corpus json")?;
    let mut out = Vec::new();
    for (ei, e) in v.as_array().context("corpus is not an array")?.iter().enumerate() {
        if e.get("tools").is_some() { continue; }
        let id = e.get("id").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| ei.to_string());
        let mut msgs = Vec::new();
        for m in e["messages"].as_array().context("entry without messages")? {
            let content = m["content"].as_str().unwrap_or("");
            msgs.push(match m["role"].as_str().unwrap_or("user") {
                "assistant" => ChatMessage::assistant(content),
                "system" => ChatMessage::system(content),
                _ => ChatMessage::user(content),
            });
        }
        out.push((id, tokenizer.apply_chat_template(&msgs, true, Some(true))));
    }
    Ok(out)
}

fn fail(reason: &str) -> ! {
    println!("HITRATE-VERDICT FAIL reason={reason}");
    std::process::exit(1);
}

// ---------------------------------------------------------------------------------------------
// S1 quality modes: gen / compare / offload / lookahead
// ---------------------------------------------------------------------------------------------

/// First position where `a` and `b` differ (a length difference diverges at the shorter length);
/// `None` = equal.
fn first_div(a: &[u32], b: &[u32]) -> Option<usize> {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return Some(i);
        }
    }
    (a.len() != b.len()).then_some(n)
}

/// Positive control for the comparator: `(equal_same, diverge_mutated)`. `cmp` is injected so a
/// test can pass a degenerate comparator that never reports a divergence and see this fail.
fn compare_selftest_with(cmp: fn(&[u32], &[u32]) -> Option<usize>) -> (bool, bool) {
    let a: Vec<u32> = vec![11, 12, 13, 14, 15, 16, 17, 18];
    let same = a.clone();
    let mut mutated = a.clone();
    mutated[5] ^= 1;
    (cmp(&a, &same).is_none(), cmp(&a, &mutated) == Some(5))
}

/// `(special_leak, rep)`: `special_leak` counts the generated `ids` that are GGUF control tokens
/// (each decodes to its marker in the text); `rep` is true when a 4-gram of `ids` repeats 4 times
/// back to back. Counted by id, not by substring: the MiniCPM5 control string `/think` is a
/// substring of the ordinary reasoning closer `</think>` (id 130063, not a control token).
fn text_check(ids: &[u32], control_ids: &[u32]) -> (usize, bool) {
    let leak = ids.iter().filter(|id| control_ids.contains(id)).count();
    let rep = ids.len() >= 16
        && (0..=ids.len() - 16).any(|i| (1..4).all(|j| ids[i..i + 4] == ids[i + 4 * j..i + 4 * j + 4]));
    (leak, rep)
}

/// Ids of the GGUF control tokens (`tokenizer.ggml.token_type == 3`).
fn control_tokens(gguf: &GgufFile) -> Vec<u32> {
    let types = gguf.metadata.get("tokenizer.ggml.token_type").and_then(|v| v.as_u32_array()).unwrap_or_default();
    types.iter().enumerate().filter(|&(_, &t)| t == 3).map(|(i, _)| i as u32).collect()
}

fn pool_stats(w: &ModelWeights) -> Mc5PoolStats {
    w.mc5_offload.lock().unwrap().as_ref().map(|s| s.pool.stats()).unwrap_or_default()
}

fn pool_set_scored(w: &ModelWeights, on: bool) {
    if let Some(s) = w.mc5_offload.lock().unwrap().as_mut() {
        s.pool.set_scored(on);
    }
}

fn stats_delta(end: Mc5PoolStats, base: Mc5PoolStats) -> Mc5PoolStats {
    Mc5PoolStats {
        issued: end.issued.saturating_sub(base.issued),
        useful: end.useful.saturating_sub(base.useful),
        wasted: end.wasted.saturating_sub(base.wasted),
        wasted_bytes: end.wasted_bytes.saturating_sub(base.wasted_bytes),
        hit_num: end.hit_num.saturating_sub(base.hit_num),
        hit_den: end.hit_den.saturating_sub(base.hit_den),
        cov_num: end.cov_num.saturating_sub(base.cov_num),
        cov_den: end.cov_den.saturating_sub(base.cov_den),
        stall_ms: (end.stall_ms - base.stall_ms).max(0.0),
        ..Default::default()
    }
}

fn stats_add(a: Mc5PoolStats, b: Mc5PoolStats) -> Mc5PoolStats {
    Mc5PoolStats {
        issued: a.issued + b.issued,
        useful: a.useful + b.useful,
        wasted: a.wasted + b.wasted,
        wasted_bytes: a.wasted_bytes + b.wasted_bytes,
        hit_num: a.hit_num + b.hit_num,
        hit_den: a.hit_den + b.hit_den,
        cov_num: a.cov_num + b.cov_num,
        cov_den: a.cov_den + b.cov_den,
        stall_ms: a.stall_ms + b.stall_ms,
        ..Default::default()
    }
}

struct ArCtx<'a> {
    weights: &'a ModelWeights,
    gpu: &'a GpuDevice,
    tok: &'a Tokenizer,
    max_ctx: usize,
    tokens: usize,
}

struct ArRun {
    generated: Vec<u32>,
    decode_secs: f64,
    /// Pool counter delta over the decode loop only (prefill excluded).
    pool: Mc5PoolStats,
}

/// Greedy AR decode of one prompt through `decode_step_fast_ar` (the serving m=1 path, the only
/// one that runs the prefetch hook). The prompt prefill is unscored; with prefetch off the bench
/// leaves the first decode row unscored as the prefetch runtime does (`begin_step`).
fn run_prompt_ar(c: &ArCtx, ids: &[u32]) -> Result<ArRun> {
    let n = ids.len();
    let mut session = Session::new_paged(
        &c.weights.layer_types, c.weights.n_kv_heads, c.weights.head_dim, c.max_ctx,
        c.weights.config.gdn_geometry(),
    );
    let mut cache = GpuSessionCache::from_session_standalone(&session, c.weights, c.gpu)
        .context("from_session_standalone")?;
    let coord = cache.coord.clone().context("standalone cache has no coordinator")?;
    cache.allocate_paged_blocks(&coord, n - 1).context("allocate_paged_blocks")?;
    pool_set_scored(c.weights, false);
    let mut embeddings = Vec::new();
    prefill_with_cache_qwen(
        c.weights, &ids[..n - 1], &mut session, c.gpu, Some(&mut cache), Vec::new(), &mut embeddings,
    )
    .context("prefill")?;
    let base = pool_stats(c.weights);
    let pf_on = mc5_prefetch_on();
    let mut generated = Vec::new();
    let mut tok = ids[n - 1];
    let t0 = std::time::Instant::now();
    for step in 0..c.tokens {
        cache.ensure_paged_block_capacity_self(session.pos).context("paged block capacity")?;
        if !pf_on {
            pool_set_scored(c.weights, step > 0);
        }
        let r = decode_step_fast_ar(c.weights, tok, &mut session, c.gpu, Some(&mut cache), c.tok.eos_token_id, false, false)
            .with_context(|| format!("decode step {step}"))?;
        tok = r.next_token;
        generated.push(tok);
        if c.tok.is_eos_like(tok) { break; }
    }
    let decode_secs = t0.elapsed().as_secs_f64();
    Ok(ArRun { generated, decode_secs, pool: stats_delta(pool_stats(c.weights), base) })
}

/// All-resident load, or the MiniCPM5 offload arm when `LAIATH_MOE_SSD_ENABLE=1` (mirrors
/// `lib.rs`: resolve, install, convert the AoS store, then `ModelWeights::load`).
fn load_weights(gguf: &GgufFile, gpu: &GpuDevice) -> Result<ModelWeights> {
    let cfg = ModelConfig::from_gguf(gguf).context("model config")?;
    let is_mc5 = matches!(cfg.arch_tag(), ModelArch::MiniCpm5);
    let dir = resolve_mc5_offload(
        is_mc5,
        std::env::var("LAIATH_MOE_SSD_ENABLE").ok().as_deref(),
        std::env::var("LAIATH_MOE_SSD_STORE_DIR").ok().as_deref(),
    )?;
    if let Some(dir) = &dir {
        install_mc5_offload(true).context("install_mc5_offload")?;
        std::fs::create_dir_all(dir).with_context(|| format!("store dir {}", dir.display()))?;
        let n_experts = cfg.moe.as_ref().map(|m| m.n_experts).unwrap_or(0);
        if n_experts > 0 {
            let wc = WeightCache::load(gguf).context("weight cache")?;
            convert_if_needed(dir, gguf, &wc, cfg.n_layers, n_experts).context("convert_if_needed")?;
        }
    }
    let mut weights = ModelWeights::load(gguf, gpu).context("load")?;
    weights.convert_layers_q8_to_soa(gpu).context("convert_layers_q8_to_soa")?;
    Ok(weights)
}

/// Synthetic long-context chat prompt of at least `min_tokens` rendered tokens.
fn long_context_prompt(tokenizer: &Tokenizer, min_tokens: usize) -> Vec<u32> {
    let mut sentences = (min_tokens / 12).max(1);
    loop {
        let mut body = String::new();
        for i in 0..sentences {
            body.push_str(&format!("Sentence {i}: the river bends past the old mill and the quiet town. "));
        }
        body.push_str("Summarize the text above in one sentence.");
        let ids = tokenizer.apply_chat_template(&[ChatMessage::user(&body)], true, Some(true));
        if ids.len() >= min_tokens {
            return ids;
        }
        sentences += 8;
    }
}

/// Prompts for gen/offload: `--ids` filter (in the given order), `--prompts` cap, and for `gen`
/// one synthetic long-context prompt last when `--long-ctx-tokens > 0`.
fn select_prompts(a: &Args, tokenizer: &Tokenizer) -> Result<Vec<(String, Vec<u32>)>> {
    let corpus = load_corpus_named(&a.corpus, tokenizer)?;
    let mut out: Vec<(String, Vec<u32>)> = Vec::new();
    if a.ids.is_empty() {
        out.extend(corpus);
    } else {
        for want in &a.ids {
            let e = corpus.iter().find(|(id, _)| id == want).with_context(|| format!("--ids: no corpus entry {want}"))?;
            out.push(e.clone());
        }
    }
    if let Some(n) = a.prompts {
        out.truncate(n);
    }
    if a.mode == "gen" && a.long_ctx_tokens > 0 {
        out.push(("long-context".into(), long_context_prompt(tokenizer, a.long_ctx_tokens)));
    }
    for (id, ids) in &out {
        if ids.len() < 2 || ids.len() + a.tokens_per_prompt + 8 > a.max_ctx {
            bail!("prompt {id} has {} tokens; {} + {} + 8 exceeds --max-ctx {}", ids.len(), ids.len(), a.tokens_per_prompt, a.max_ctx);
        }
    }
    Ok(out)
}

/// `gen` and `offload` (plan.md §C-BENCH). `gen` writes greedy ids and text to `--out`; `offload`
/// reports the pool counters over the decode loops. Both honor `LAIATH_MOE_SSD_ENABLE`,
/// `LAIATH_MOE_SSD_STORE_DIR` and `LAIATH_MC5_PREFETCH` / `LAIATH_MC5_PREDICTOR_GGUF`.
fn run_decode_modes(a: &Args) -> Result<()> {
    let gguf = GgufFile::open(&a.gguf).context("GGUF open")?;
    let tokenizer = Tokenizer::from_gguf(&gguf).context("tokenizer")?;
    let gpu = GpuDevice::init().context("GPU init")?;
    eprintln!("[mc5-pred] device: {}", gpu.device_name());
    let weights = load_weights(&gguf, &gpu)?;
    let n_layers = weights.config.n_layers;
    let is_gen = a.mode == "gen";
    let specials = control_tokens(&gguf);
    if is_gen && specials.is_empty() {
        eprintln!("[mc5-pred] warning: no control tokens in GGUF, special_leak is always 0");
    }
    let prompts = select_prompts(a, &tokenizer)?;
    if is_gen {
        // `streaming_taken()` is only meaningful with capture on; `offload` leaves it off so the
        // tok/s and stall numbers are not distorted by capture reads.
        router_capture::enable(&gpu, n_layers, N_EMBD, TOP_K).context("router_capture::enable")?;
    }
    let c = ArCtx { weights: &weights, gpu: &gpu, tok: &tokenizer, max_ctx: a.max_ctx, tokens: a.tokens_per_prompt };

    let mut json_prompts = Vec::new();
    let mut pool = Mc5PoolStats::default();
    let (mut tokens, mut secs, mut bad) = (0usize, 0f64, false);
    for (i, (id, ids)) in prompts.iter().enumerate() {
        if is_gen {
            println!("PROMPT-LEN prompt={i} prompt_tokens={}", ids.len());
        }
        let r = run_prompt_ar(&c, ids)?;
        tokens += r.generated.len();
        secs += r.decode_secs;
        pool = stats_add(pool, r.pool);
        if is_gen {
            let mut body = r.generated.clone();
            while body.last().map_or(false, |&t| tokenizer.is_eos_like(t)) {
                body.pop();
            }
            let text = tokenizer.decode(&body);
            let (leak, rep) = text_check(&body, &specials);
            println!("TEXT-CHECK prompt={i} special_leak={leak} rep={}", rep as u8);
            bad |= leak > 0 || rep;
            json_prompts.push(serde_json::json!({
                "index": i, "id": id, "prompt_tokens": ids.len(), "ids": r.generated, "text": text,
            }));
        }
        eprintln!("[mc5-pred] prompt={i} id={id} tokens={}", r.generated.len());
    }
    let moe_ssd = mc5_offload_enabled();
    let slots = if moe_ssd {
        weights.mc5_offload.lock().unwrap().as_ref()
            .and_then(|s| s.pool.n_slots(weights.config.leading_dense_blocks).ok())
            .unwrap_or(0)
    } else {
        0
    };
    let pf = mc5_prefetch_on();
    if is_gen {
        let streaming = router_capture::streaming_taken() as u8;
        router_capture::disable();
        println!("OFFLOAD-STATE moe_ssd={} slots={slots} prefetch={} streaming={streaming}", moe_ssd as u8, pf as u8);
        if !a.out.is_empty() {
            let doc = serde_json::json!({ "prompts": json_prompts });
            std::fs::write(&a.out, serde_json::to_string(&doc)?).with_context(|| format!("write {}", a.out))?;
        }
        std::process::exit(if bad || tokens == 0 { 1 } else { 0 });
    }
    let tok_s = if secs > 0.0 { tokens as f64 / secs } else { 0.0 };
    if let Some(s) = weights.mc5_offload.lock().unwrap().as_mut() {
        s.pool.fold_into_table_counts(pf);
    }
    println!(
        "MC5-OFFLOAD prefetch={} tier=host-dram slots={slots} tokens={tokens} issued={} useful={} wasted={} wasted_bytes={} hit={:.4} coverage={:.4} stall_ms={:.1} tok_s={tok_s:.2}",
        if pf { "on" } else { "off" },
        pool.issued, pool.useful, pool.wasted, pool.wasted_bytes, pool.hit(), pool.coverage(), pool.stall_ms
    );
    std::process::exit(if tokens == 0 { 1 } else { 0 });
}

fn read_ids(path: &str) -> Result<Vec<Vec<u32>>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("json {path}"))?;
    v["prompts"]
        .as_array()
        .with_context(|| format!("{path}: no prompts array"))?
        .iter()
        .map(|p| {
            p["ids"].as_array().context("prompt without ids")?
                .iter()
                .map(|x| x.as_u64().map(|u| u as u32).context("non-integer id"))
                .collect()
        })
        .collect()
}

/// `compare --a --b`: greedy-id equality per prompt after a comparator self-test. Prints nothing
/// before `COMPARE-SELFTEST`. No GPU, no GGUF.
fn run_compare(a: &Args) -> Result<()> {
    let (eq_same, div_mut) = compare_selftest_with(first_div);
    println!("COMPARE-SELFTEST equal_same={} diverge_mutated={}", eq_same as u8, div_mut as u8);
    if !(eq_same && div_mut) {
        std::process::exit(1);
    }
    if a.a_path.is_empty() || a.b_path.is_empty() {
        bail!("compare needs --a <gen.json> and --b <gen.json>");
    }
    let (pa, pb) = (read_ids(&a.a_path)?, read_ids(&a.b_path)?);
    let n = pa.len().max(pb.len());
    let mut equal = 0usize;
    for i in 0..n {
        let div = match (pa.get(i), pb.get(i)) {
            (Some(x), Some(y)) => first_div(x, y),
            _ => Some(0),
        };
        if div.is_none() { equal += 1; }
        println!("COMPARE prompt={i} equal={} first_div={}", div.is_none() as u8, div.map_or(-1, |d| d as i64));
    }
    println!("COMPARE-SUMMARY prompts={n} equal={equal}");
    std::process::exit(if n > 0 && equal == n { 0 } else { 1 });
}

/// `lookahead --gguf --predictor --dump`: later-token / later-block coverage over a router-capture
/// dump. No GPU: the predictor runs on the CPU reference.
fn run_lookahead(a: &Args) -> Result<()> {
    if a.gguf.is_empty() || a.predictor.is_empty() || a.dump.is_empty() {
        bail!("lookahead needs --gguf <target> --predictor <predictor> --dump <capture dump>");
    }
    let gguf = GgufFile::open(&a.gguf).context("GGUF open")?;
    let cfg = ModelConfig::from_gguf(&gguf).context("model config")?;
    if cfg.n_layers != DUMP_LAYERS {
        bail!("capture dump is {DUMP_LAYERS}-layer; target has {} layers", cfg.n_layers);
    }
    let moe = cfg.moe.as_ref().context("target has no MoE config")?;
    let dims = TargetDims {
        n_embd: cfg.hidden_size,
        n_expert: moe.n_experts,
        top_k: moe.n_experts_used,
        first_moe_block: cfg.leading_dense_blocks,
        n_blocks: cfg.n_layers,
    };
    let host = PredictorHost::load(&a.predictor, &dims).context("predictor load")?;
    let f = std::fs::File::open(&a.dump).with_context(|| format!("dump {}", a.dump))?;
    let dump = read_dump(std::io::BufReader::new(f)).context("read_dump")?;
    let mut la = Lookahead::new(host.first, host.last);
    for seq in &dump.seqs {
        la.add_sequence(&host, cfg.n_layers, seq.records.iter().map(|r| (r.pos, &r.norm[..], &r.topk[..])));
    }
    for k in 1..=7 {
        if let Some(c) = la.token_coverage(k) { println!("LOOKAHEAD tok k={k} coverage={c:.4}"); }
    }
    for k in 1..=4 {
        if let Some(c) = la.block_coverage(k) { println!("LOOKAHEAD blk k={k} coverage={c:.4}"); }
    }
    let lines = la.verdict_lines();
    for l in &lines {
        println!("{l}");
    }
    println!("{}", dump.summary_line());
    std::process::exit(if lines.is_empty() { 1 } else { 0 });
}

fn main() -> Result<()> {
    let a = parse_args()?;
    match a.mode.as_str() {
        "compare" => return run_compare(&a),
        "probe" | "parity" | "hitrate" | "gen" | "offload" | "lookahead" => {}
        _ => bail!("--mode probe|parity|hitrate|gen|compare|offload|lookahead required"),
    }
    println!("CONFIG max_ctx={} tokens_per_prompt={}", a.max_ctx, a.tokens_per_prompt);
    if a.mode == "lookahead" {
        return run_lookahead(&a);
    }
    if a.gguf.is_empty() {
        bail!("--gguf <target> required");
    }
    if matches!(a.mode.as_str(), "gen" | "offload") {
        return run_decode_modes(&a);
    }
    if a.predictor.is_empty() {
        bail!("--predictor <predictor> required");
    }

    let gguf = GgufFile::open(&a.gguf).context("GGUF open")?;
    let tokenizer = Tokenizer::from_gguf(&gguf).context("tokenizer")?;
    let gpu = GpuDevice::init().context("GPU init")?;
    let device = gpu.device_name();
    eprintln!("[mc5-pred] device: {device}");

    // All-resident load, the laiath-api default (`lib.rs` without LAIATH_STREAM_WEIGHTS=1):
    // `cache_all_layers` caps the cached count by the expert-offload peak model (25 of 28 here)
    // and would route the rest through the streaming path.
    let mut weights = ModelWeights::load(&gguf, &gpu).context("load")?;
    weights.convert_layers_q8_to_soa(&gpu).context("convert_layers_q8_to_soa")?;
    let resident = weights.layers.len();
    let moe_ssd = laiath_engine_base::model::expert_ssd_store::moe_ssd_enabled();
    println!(
        "PROBE-STREAMING resident_layers={resident} n_layers={} moe_ssd={}",
        weights.n_layers, moe_ssd as u8
    );
    if resident < weights.n_layers || moe_ssd {
        fail("streaming-path");
    }
    let n_layers = weights.config.n_layers;
    let moe = weights.config.moe.as_ref().context("target has no MoE config")?;
    let dims = TargetDims {
        n_embd: weights.config.hidden_size,
        n_expert: moe.n_experts,
        top_k: moe.n_experts_used,
        first_moe_block: weights.config.leading_dense_blocks,
        n_blocks: n_layers,
    };
    let host = PredictorHost::load(&a.predictor, &dims).context("predictor load")?;
    let pred = PredictorDevice::upload(&host, &gpu).context("predictor upload")?;
    let router = TargetRouterHost::load(&gguf, host.first, host.last).context("target router load")?;
    let eos = tokenizer.eos_token_id;

    if a.mode == "probe" {
        let zeros = vec![0f32; N_EMBD];
        let zw = vec![0f32; N_EXPERT * N_EMBD];
        let mut ok = 0usize;
        for b in host.first..=host.last {
            let p = pred.predict_block(&gpu, b, &zeros, &zeros)?;
            let (_, _, bias) = host.block(b);
            let r = cpu_topk(&zw, None, bias, &zeros, None, TOP_K);
            let mut d: Vec<i32> = p.to_vec();
            d.dedup();
            let distinct = d.len() == TOP_K && p.iter().all(|&i| (0..N_EXPERT as i32).contains(&i));
            let cmp = compare(&to_u16(&p), &r.ids, r.gap, a.tie_eps);
            if distinct && cmp != Cmp::Hard { ok += 1; }
            else { println!("PROBE-BLOCK b={b} distinct={distinct} cmp_hard={}", cmp == Cmp::Hard); }
        }
        if ok != host.n_blocks() {
            println!("PROBE FAIL bias_check={ok} expected={}", host.n_blocks());
            std::process::exit(1);
        }
        println!(
            "PROBE ok device={device} target_blocks={n_layers} pred_blocks={} streaming=0 bias_check={ok}",
            host.n_blocks()
        );
        return Ok(());
    }

    let corpus = load_corpus(&a.corpus, &tokenizer)?;
    let want = a.prompts.unwrap_or(if a.mode == "parity" { 4 } else { usize::MAX });
    let c = Ctx { weights: &weights, gpu: &gpu, eos, max_ctx: a.max_ctx, tokens: a.tokens_per_prompt };
    let mut usable: Vec<(usize, &Vec<u32>)> = Vec::new();
    for (i, ids) in corpus.iter().enumerate() {
        if usable.len() >= want { break; }
        if ids.len() < 2 || ids.len() + a.tokens_per_prompt + 8 > a.max_ctx {
            println!("SKIP prompt={i} len={}", ids.len());
            continue;
        }
        usable.push((i, ids));
    }

    let mut rows = RowState::new(n_layers, N_EMBD, TOP_K);

    if a.mode == "parity" {
        // Arm 1: capture never enabled.
        let mut off: Vec<Vec<u32>> = Vec::new();
        for (_, ids) in &usable {
            off.push(run_prompt(&c, ids, false, |_| Ok(()))?.0);
        }
        let (f0, r0) = router_capture::counts();
        let off_rows = f0 + r0;
        // Arm 2: capture on, SELFCHECK on every scored row.
        router_capture::enable(&gpu, n_layers, N_EMBD, TOP_K).context("router_capture::enable")?;
        let mut selfc = Stats::default();
        let mut total_steps = 0usize;
        let mut equal = 0usize;
        for (k, (pi, ids)) in usable.iter().enumerate() {
            rows.reset();
            let (on, steps) = run_prompt(&c, ids, true, |cap| {
                rows.push(&cap.norm, &cap.topk);
                if rows.scored() { selfcheck_row(&rows, &router, a.tie_eps, &mut selfc); }
                Ok(())
            })?;
            total_steps += steps;
            let eq = on == off[k];
            if eq { equal += 1; }
            println!("PARITY prompt={pi} tokens_off={} tokens_on={} equal={}", off[k].len(), on.len(), eq as u8);
        }
        let (on_rows, router_rows) = router_capture::counts();
        let streaming = router_capture::streaming_taken();
        router_capture::disable();
        println!("PARITY-SUMMARY prompts={} equal={equal}", usable.len());
        println!(
            "PARITY-CAPTURE on_rows={on_rows} expected={} router_rows={router_rows} router_expected={} off_rows={off_rows}",
            total_steps * n_layers,
            total_steps * (n_layers - 1)
        );
        selfc.line("PARITY-SELFCHECK");
        if streaming { fail("streaming-path"); }
        let ok = equal == usable.len()
            && on_rows as usize == total_steps * n_layers && on_rows > 0
            && router_rows as usize == total_steps * (n_layers - 1) && router_rows > 0
            && off_rows == 0
            && selfc.hard == 0;
        std::process::exit(if ok { 0 } else { 1 });
    }

    // hitrate
    router_capture::enable(&gpu, n_layers, N_EMBD, TOP_K).context("router_capture::enable")?;
    let mut hit = HitRate::new(host.first, host.last);
    let mut cpuref = Stats::default();
    let mut selfc = Stats::default();
    let mut scored = 0usize;
    for (pi, ids) in &usable {
        rows.reset();
        let (_, steps) = run_prompt(&c, ids, true, |cap| {
            rows.push(&cap.norm, &cap.topk);
            if !rows.scored() { return Ok(()); }
            scored += 1;
            for b in host.first..=host.last {
                let p = pred.predict_block(&gpu, b, rows.x(b), rows.y(b))?;
                let real = rows.real(b);
                let prev = rows.prev_real(b);
                let (wr, wbias) = router.block(b);
                let wrx = cpu_topk(wr, None, wbias, rows.x(b), None, TOP_K);
                let wrx_i: Vec<i32> = wrx.ids.iter().map(|&i| i as i32).collect();
                hit.add(b, &p, real, prev, &wrx_i);
                let (wp, wv, pb) = host.block(b);
                let r = cpu_topk(wp, Some(wv), pb, rows.x(b), Some(rows.y(b)), TOP_K);
                cpuref.add(compare(&to_u16(&p), &r.ids, r.gap, a.tie_eps));
                let s = cpu_topk(wr, None, wbias, rows.cur_norm(b), None, TOP_K);
                selfc.add(compare(&s.ids, &to_u16(real), s.gap, a.tie_eps));
            }
            Ok(())
        })?;
        eprintln!("[mc5-pred] prompt={pi} steps={steps} scored_total={scored}");
    }
    let streaming = router_capture::streaming_taken();
    router_capture::disable();

    for b in host.first..=host.last {
        println!(
            "HIT b={b} n={} pred={:.4} prev={:.4} wrx={:.4}",
            hit.count(b), hit.rate(b), hit.prev_rate(b), hit.wrx_rate(b)
        );
    }
    println!(
        "HIT-MEAN scored_tokens={scored} pred={:.4} prev={:.4} wrx={:.4} chance={:.4}",
        hit.mean(), hit.prev_mean(), hit.wrx_mean(), hit.chance()
    );
    cpuref.line("CPUREF");
    selfc.line("SELFCHECK");

    let reason = if streaming { Some("streaming-path") }
        else if scored < a.min_scored { Some("scored<min") }
        else if cpuref.hard > 0 { Some("cpuref-hard") }
        else if selfc.hard > 0 { Some("selfcheck-hard") }
        else if !cpuref.near_tie_ok(a.max_near_tie_pct) || !selfc.near_tie_ok(a.max_near_tie_pct) { Some("near-tie-share") }
        else if hit.mean() <= hit.chance() { Some("below-chance") }
        else if hit.mean() <= hit.prev_mean() { Some("below-prev") }
        else if hit.mean() <= hit.wrx_mean() { Some("below-wrx") }
        else { None };
    match reason {
        None => {
            println!("HITRATE-VERDICT PASS");
            Ok(())
        }
        Some(r) => fail(r),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_engine_base::model::forward::qwen::router_capture::{DumpRow, DumpWriter};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn compare_selftest_detects_mutation() {
        assert_eq!(compare_selftest_with(first_div), (true, true));
        // Positive control: a comparator that never diverges must fail the mutated half.
        assert_eq!(compare_selftest_with(|_, _| None), (true, false));
        assert_eq!(first_div(&[1, 2, 3], &[1, 2, 3, 4]), Some(3));
        assert_eq!(first_div(&[1, 2, 3], &[1, 9, 3]), Some(1));
        assert_eq!(first_div(&[], &[]), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn text_check_counts_leak_and_rep() {
        // MiniCPM5 ids: <|im_start|> 130072, <|im_end|> 130073, /think 130080 (control);
        // </think> 130063 is an ordinary token whose text contains "/think".
        let specials = vec![130072, 130073, 130080];
        let (leak, _) = text_check(&[42, 130072, 43, 130073, 44, 130073], &specials);
        assert_eq!(leak, 3);
        // V10 copy-word tail: "...pineapple.\n</think>\n\npineapple" carries no control id.
        let (clean, _) = text_check(&[316, 350, 9, 130063, 31292, 39797], &specials);
        assert_eq!(clean, 0);
        // Same ids with no control ids configured: the count is 0 (the check reads the list).
        assert_eq!(text_check(&[130072], &[]).0, 0);
        // A 4-gram repeated 4 times back to back is a loop; 3 times, or a broken period, is not.
        let looped: Vec<u32> = [7, 8, 9, 10].iter().cycle().take(16).copied().chain([1, 2]).collect();
        assert!(text_check(&looped, &specials).1);
        let three: Vec<u32> = [7, 8, 9, 10].iter().cycle().take(12).copied().chain([1, 2, 3, 4]).collect();
        assert!(!text_check(&three, &specials).1);
        let varied: Vec<u32> = (0..64).collect();
        assert!(!text_check(&varied, &specials).1);
        assert!(!text_check(&[5, 5, 5], &specials).1);
    }

    fn row(seed: f32) -> DumpRow {
        DumpRow {
            norm: vec![seed; DUMP_LAYERS * 2048],
            topk: (0..(DUMP_LAYERS * 16) as i32).collect(),
        }
    }

    fn dump_of(seqs: &[(u32, &[u32])]) -> Vec<u8> {
        let mut w = DumpWriter::new(Vec::new());
        for (idx, poss) in seqs {
            w.begin_sequence(*idx).unwrap();
            for &p in *poss {
                w.write_record(p, &row(p as f32)).unwrap();
            }
        }
        w.into_inner()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dump_reader_splits_sequences() {
        let bytes = dump_of(&[(0, &[5, 6, 7]), (1, &[3, 4, 9])]);
        let d = read_dump(&bytes[..]).unwrap();
        assert_eq!(d.seqs.len(), 2);
        assert_eq!(d.seqs[0].index, 0);
        assert_eq!(d.seqs[1].index, 1);
        assert_eq!(d.seqs[0].records.len(), 3);
        assert_eq!(d.seqs[1].records.iter().map(|r| r.pos).collect::<Vec<_>>(), vec![3, 4, 9]);
        assert_eq!(d.n_records(), 6);
        assert!(d.monotonic());
        // Positive control: sequence 1 has a position gap, so the contiguity check must fail.
        assert!(!d.contiguous());
        assert_eq!(d.summary_line(), "CAPTURE-DUMP records=6 sequences=2 monotonic=1 contiguous=0");
        let clean = read_dump(&dump_of(&[(0, &[5, 6, 7]), (1, &[3, 4])])[..]).unwrap();
        assert!(clean.contiguous() && clean.monotonic());
        // Repeated position: not monotonic.
        assert!(!read_dump(&dump_of(&[(0, &[5, 5])])[..]).unwrap().monotonic());
    }
}
