// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpine S3 fused N x M verify: equivalence + launch count (testset case V03,
//! kernel item KD of `.laiath/tasks/11-09-dspine-qwen38-27b-s3-quality/plan.md`).
//!
//! One shared GPU pass (model loaded once, results cached in a static) feeds four
//! tests:
//!   * `cb_verify_equiv_matrix` — for N in {1,2,4} x M in {2,3,16}, ONE
//!     `batched_verify_n_sessions_m_qwen` call over N ragged sessions (prompt
//!     lengths from {40, 300, 2100, 9000}) must give, for every (session,
//!     position), the next token of that session's own `fast_batched_verify_qwen`
//!     (per-session verify), both under `RowInvariantMultiM`. Prints `CB_EQUIV`.
//!   * `cb_verify_launch_count_constant` — C-LAUNCH: the kernel trace events
//!     recorded under the call's `mtp_verify|b=<n>|m=<m>` tag
//!     (`LAIATH_TRACE_KERNELS=1`) are the same count for n in {1,2,4} at each m,
//!     and the same for every m of one kernel arm. Prints the per-(n,m) counts,
//!     `CB_LAUNCH_CONST`, `CB_LAUNCH_COVER` (every FFI of `VERIFY_PATH_FFIS`
//!     seen among the event names) and `CB_FALLBACK` (no FFI whose count grows
//!     with n or with m, no per-session SDP kernel). This is the case that
//!     catches a sessions-only (per-session loop) or sequence-only (per-token
//!     loop) verify.
//!   * `cb_verify_above_fa_cap` — N=4 x M=16 = 64 rows (above the old 32-row
//!     FA/GEMV fast-path cap, one session at ctx 9000) runs as ONE batched call
//!     with no nested per-session verify forward, rows equal. `CB_ABOVE_CAP`.
//!   * `cb_verify_rollback_mixed_accept` — 4 sessions at M=16 verified in one
//!     call, then each rolled back to its own commit index (accepts 0,15,7,3)
//!     through its GDN pool slot (`rollback_gdn_to_committed`); the next
//!     `decode_step_fast` token of every session equals the same rollback done
//!     on the session's solo verify. `CB_ROLLBACK`.
//!
//! Gate: `LAIATH_TEST_GPU=1` and `LAIATH_TEST_QWEN_GGUF` (Qwen3.8-27B-Q4_K_M);
//! otherwise every test prints `SKIP: <reason>`.
//!
//! Run (V03):
//!   cd laiath && LAIATH_TEST_GPU=1 LAIATH_TEST_QWEN_GGUF=<target gguf> \
//!     LAIATH_TRACE_KERNELS=1 LAIATH_TRACE_FILE=target/dspine-s3-verify-trace.jsonl \
//!     cargo test --release --features sycl -p laiath-core --test dspine_s3_cb_verify_equiv_test \
//!     -- cb_verify_equiv_matrix cb_verify_launch_count_constant cb_verify_above_fa_cap \
//!     cb_verify_rollback_mixed_accept --exact --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Mutex, OnceLock};

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    batched_decode_n_sessions_qwen, batched_verify_n_sessions_m_qwen, decode_step_fast, fast_batched_verify_qwen,
    prefill_with_cache_qwen, GpuSessionCache,
};
use laiath_core::model::gdn_pertok_pool::GdnPertokPool;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::utils::RowInvariantMultiM;
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const NS: [usize; 3] = [1, 2, 4];
const MS: [usize; 3] = [2, 3, 16];
/// Ragged prompt lengths (tokens) of the testset prompt source.
const LENS: [usize; 4] = [40, 300, 2100, 9000];
/// Chain length: the widest verify (16) + the rollback bonus token.
const CHAIN: usize = 17;
/// Commit indices of the rollback test (accept lengths 0, 15, 7, 3 of a 16-row block).
const ROLLBACK_ACCEPTS: [usize; 4] = [0, 15, 7, 3];

/// Every FFI the fused verify path calls for the Qwen3.8-27B-Q4_K_M target under
/// `RowInvariantMultiM` with bf16-paged standalone sessions (non-cascade):
/// per layer the norms, the GDN chain (Q4_K/Q6_K QKV + Q4_K gate + f32
/// alpha/beta + conv1d + f32-carrier recurrence + bf16 shadow copy + norm-swiglu
/// + Q5_K ssm_out), the FA chain (Q4_K Q / Q4_K K / Q6_K V, split, fused
/// rms+rope, N-session KV write, N-session decode-order SDP (t0), gate, Q4_K
/// bf16io o_proj), the dense FFN (Q4_K gate/up, swiglu, Q4_K/Q6_K down), then
/// the Q6_K LM head and the per-session-masked argmax. Source:
/// forward/qwen/verify.rs `batched_verify_n_sessions_m_qwen`,
/// layers/attention_qwen.rs, layers/dense_mlp.rs, model/utils.rs.
const VERIFY_PATH_FFIS: &[&str] = &[
    "laiath_esimd_rms_norm_bf16",
    "laiath_fused_add_rms_norm_bf16",
    "laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m",
    "laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m",
    "laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m",
    "laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m",
    "laiath_matvec_f32w_bf16io_m_ab_fused1",
    "laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify",
    "laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state",
    "laiath_esimd_f32_to_bf16_copy_nptr",
    "laiath_rms_norm_swiglu_bf16_gdn",
    "laiath_interleaved_split",
    "laiath_rms_norm_rope_neox_per_head_mrope",
    "laiath_kv_write_pos_bf16_paged_m_nsess",
    "laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess",
    "laiath_esimd_sigmoid",
    "laiath_esimd_mul",
    "laiath_esimd_f32_to_bf16_copy",
    "laiath_esimd_bf16_to_f32_copy",
    "laiath_esimd_add",
    "laiath_esimd_add_bf16",
    "laiath_esimd_rms_norm",
    "laiath_esimd_swiglu",
    "laiath_argmax_f32_m_sessmask",
];

/// Kernel arm of a verify width for the C-LAUNCH "constant in m within one arm"
/// rule: m <= 4 is the cascade-eligible / compile-time-QLEN tail range, m > 8 the
/// runtime-QLEN tail instantiation (verify.rs:1054-1056, sdp_cascade_shared_lgrf.cpp).
fn arm_of(m: usize) -> &'static str {
    if m <= 4 { "m<=4" } else if m <= 8 { "m5..8" } else { "m>8" }
}

fn gpu_enabled() -> bool {
    std::env::var("LAIATH_TEST_GPU").ok().as_deref() == Some("1")
}

// --- prompts: S2 scenarios/prompts_spec.json short set, tokenized in-test ---

const PROMPT_ANIMALS: &str = "List 30 different animals, one per line, each with a one-sentence fact.";

fn prompt_list() -> String {
    let mut s = String::from("Here is a list of animals with facts:\n");
    for i in 1..=30 {
        let a = (b'A' + (i % 26) as u8) as char;
        s.push_str(&format!("{i}. Animal{a}{i} - fact number {i} about animal {i}.\n"));
    }
    s.push_str("\nSummarize this list in two sentences.");
    s
}

const PROMPT_CODE: &str = r#"You are reviewing the following Python codebase. ```python
def binary_search(arr: list[int], target: int) -> int:
    """Find target in sorted array, return index or -1."""
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

def merge_sort(arr: list[int]) -> list[int]:
    """Sort array using merge sort algorithm."""
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return _merge(left, right)

def _merge(left: list[int], right: list[int]) -> list[int]:
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result

from collections import deque

def bfs_shortest_path(graph: dict[str, list[str]], start: str, end: str) -> list[str]:
    """Find shortest path in unweighted graph using BFS."""
    if start == end:
        return [start]
    visited = {start}
    queue = deque([(start, [start])])
    while queue:
        node, path = queue.popleft()
        for neighbor in graph.get(node, []):
            if neighbor == end:
                return path + [neighbor]
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return []
```

Rewrite all the above functions and classes in Rust. Use idiomatic Rust with proper error handling, struct definitions, and impl blocks. Translate each Python function into a corresponding Rust function."#;

/// Tokens kept from the end of the templated prompt when it is cut to length,
/// so the cut falls inside the user text and the generation prompt
/// (`<|im_end|>`, `<|im_start|>assistant`, empty think block) stays intact.
const TEMPLATE_TAIL: usize = 12;

/// Prompt of exactly `len` tokens: the chat-templated base prompt, its user text
/// repeated until the template reaches `len` tokens, then cut to `len` inside the
/// user text (the last TEMPLATE_TAIL template tokens are kept).
fn prompt_tokens(tok: &Tokenizer, len: usize) -> Vec<u32> {
    prompt_tokens_sfx(tok, len, "")
}

/// `prompt_tokens` with a per-session `suffix` appended to the user text before the
/// template tail (FIX14 RT-216: 17 distinct prompts). An empty suffix is exactly
/// `prompt_tokens`; a non-empty one keeps every token from the first one that differs
/// from the suffix-free template (the suffix, any boundary merge, the template tail),
/// so the whole suffix survives the cut.
fn prompt_tokens_sfx(tok: &Tokenizer, len: usize, suffix: &str) -> Vec<u32> {
    let base = match len {
        0..=100 => PROMPT_ANIMALS.to_string(),
        101..=1000 => prompt_list(),
        _ => format!("{}\n\n{}", PROMPT_CODE, prompt_list()),
    };
    let mut text = base.clone();
    loop {
        let ids = tok.apply_chat_template(&[ChatMessage::user(&format!("{text}{suffix}"))], true, Some(false));
        if ids.len() >= len {
            let tail = if suffix.is_empty() {
                TEMPLATE_TAIL.min(len / 2)
            } else {
                let plain = tok.apply_chat_template(&[ChatMessage::user(&text)], true, Some(false));
                let common = ids.iter().zip(plain.iter()).take_while(|(a, b)| a == b).count();
                let tail = ids.len() - common;
                // At least the chat-template head (`<|im_start|>user\n`) stays before the cut.
                assert!(tail + 4 <= len, "suffix {suffix:?} needs {tail} tail tokens, prompt length {len}");
                tail
            };
            let mut out = ids[..len - tail].to_vec();
            out.extend_from_slice(&ids[ids.len() - tail..]);
            return out;
        }
        text.push_str("\n\n");
        text.push_str(&base);
    }
}

// --- trace reading (C-LAUNCH) ---

fn trace_path() -> Option<String> {
    if !laiath_kernels::trace::enabled() {
        return None;
    }
    Some(std::env::var("LAIATH_TRACE_FILE").unwrap_or_else(|_| "kernel-trace.jsonl".to_string()))
}

fn trace_offset(path: &Option<String>) -> u64 {
    laiath_kernels::trace::flush();
    path.as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0)
}

fn json_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let i = line.find(&pat)? + pat.len();
    let j = line[i..].find('"')? + i;
    Some(&line[i..j])
}

/// Per-name counts of kernel events written since `from`, split by fwd tag.
fn trace_events_since(path: &Option<String>, from: u64) -> BTreeMap<String, BTreeMap<String, usize>> {
    laiath_kernels::trace::flush();
    let mut out: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let Some(p) = path else { return out };
    let Ok(mut f) = std::fs::File::open(p) else { return out };
    if f.seek(SeekFrom::Start(from)).is_err() {
        return out;
    }
    let mut buf = String::new();
    let _ = f.read_to_string(&mut buf);
    for line in buf.lines() {
        if !line.contains("\"ph\":\"X\"") {
            continue;
        }
        let (Some(name), Some(fwd)) = (json_field(line, "name"), json_field(line, "fwd")) else { continue };
        // Runtime events (device malloc, memcpy, global-mem query) are not
        // kernel launches: C-LAUNCH counts kernels only.
        if name.starts_with("laiath_gpu_") {
            continue;
        }
        *out.entry(fwd.to_string()).or_default().entry(name.to_string()).or_default() += 1;
    }
    out
}

// --- shared GPU pass ---

#[derive(Clone, Debug, Default)]
struct Combo {
    n: usize,
    m: usize,
    rows: usize,
    mismatched: usize,
    /// Kernel events under this call's own `mtp_verify|b=n|m=m` tag, by name.
    events: BTreeMap<String, usize>,
    /// Events under any other tag recorded during the batched call (a nested
    /// forward, e.g. a per-session verify fallback, would appear here).
    foreign_tags: BTreeSet<String>,
    batched_ok: bool,
}

#[derive(Clone, Debug, Default)]
struct Shared {
    skip: Option<String>,
    /// Panic message of the shared GPU pass (every test then fails with it
    /// instead of re-running the 20-minute pass).
    fatal: Option<String>,
    trace_on: bool,
    n_layers: usize,
    combos: Vec<Combo>,
    /// R-S3-1 report (CB_EQUIV_BITS): post-output_norm hidden rows of the batched
    /// call vs the per-session verify. The verify result exposes no logits, so
    /// `max_logit_delta` is the max |hidden delta| and the top-2 margin is NA.
    bits_rows: usize,
    bits_equal: usize,
    bits_max_delta: f32,
    bits_min_margin: &'static str,
    rollback_equal: Vec<bool>,
    rollback_detail: Vec<String>,
}

static SHARED: OnceLock<Mutex<Option<Shared>>> = OnceLock::new();

fn shared() -> Shared {
    let cell = SHARED.get_or_init(|| Mutex::new(None));
    let mut g = cell.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_shared));
        *g = Some(match r {
            Ok(s) => s,
            Err(e) => {
                let msg = e.downcast_ref::<String>().cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "non-string panic".into());
                Shared { fatal: Some(msg), ..Default::default() }
            }
        });
    }
    g.clone().unwrap()
}

struct Model {
    gpu: GpuDevice,
    weights: ModelWeights,
    eos: u32,
}

fn prefill_fresh(md: &Model, prompt: &[u32], max_context: usize) -> (Session, GpuSessionCache, u32) {
    let w = &md.weights;
    let mut sess = Session::new_paged(
        &w.layer_types, w.n_kv_heads, w.head_dim, max_context, w.config.gdn_geometry(),
    );
    let mut cache = GpuSessionCache::from_session_standalone(&sess, w, &md.gpu)
        .expect("from_session_standalone");
    // Blocks for the whole context up front: identity device block table.
    if let Some(coord) = cache.coord.clone() {
        cache.allocate_paged_blocks(&coord, max_context).expect("allocate_paged_blocks");
    }
    let mut emb: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    let pre = prefill_with_cache_qwen(w, prompt, &mut sess, &md.gpu, Some(&mut cache), Vec::new(), &mut emb)
        .expect("prefill");
    let first = argmax(&pre.logits);
    (sess, cache, first)
}

fn max_ctx(len: usize) -> usize {
    len + CHAIN + 64
}

fn run_shared() -> Shared {
    if !gpu_enabled() {
        return Shared { skip: Some("LAIATH_TEST_GPU != 1".into()), ..Default::default() };
    }
    let Ok(path) = std::env::var("LAIATH_TEST_QWEN_GGUF") else {
        return Shared { skip: Some("LAIATH_TEST_QWEN_GGUF not set".into()), ..Default::default() };
    };
    // cargo runs this binary with the crate dir as CWD, so a relative
    // LAIATH_TRACE_FILE (the V03 command passes `target/...`) resolves under
    // crates/laiath-core/; create its parent before the first kernel event,
    // because the trace writer panics when it cannot open the file.
    if let Ok(tf) = std::env::var("LAIATH_TRACE_FILE") {
        if let Some(parent) = std::path::Path::new(&tf).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        eprintln!("[cb-v03] trace_file={tf} cwd={:?}", std::env::current_dir().ok());
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let eos = tokenizer.eos_token_id;
    eprintln!(
        "[cb-v03] gguf={path} device={} n_layers={} n_heads={} n_kv={} head_dim={} vocab={}",
        gpu.device_name(), weights.n_layers, weights.n_heads, weights.n_kv_heads, weights.head_dim,
        weights.vocab_size,
    );
    let md = Model { gpu, weights, eos };
    let tpath = trace_path();
    let mut out = Shared { trace_on: tpath.is_some(), n_layers: md.weights.n_layers, ..Default::default() };

    // Prompts and their greedy AR chains (decode_step_fast), one per length.
    let prompts: Vec<Vec<u32>> = LENS.iter().map(|&l| prompt_tokens(&tokenizer, l)).collect();
    let chains: Vec<Vec<u32>> = prompts.iter().map(|p| {
        let (mut sess, mut cache, first) = prefill_fresh(&md, p, max_ctx(p.len()));
        let mut chain = vec![first];
        for _ in 1..CHAIN {
            let r = decode_step_fast(&md.weights, *chain.last().unwrap(), &mut sess, &md.gpu, Some(&mut cache),
                md.eos, false, false).expect("decode_step_fast");
            chain.push(r.next_token);
        }
        chain
    }).collect();
    for (l, c) in LENS.iter().zip(&chains) {
        eprintln!("[cb-v03] len={l} chain={c:?}");
    }

    // Per-session reference: fast_batched_verify_qwen, per (prompt, m).
    let mut solo: BTreeMap<(usize, usize), Vec<u32>> = BTreeMap::new();
    let mut solo_hidden: BTreeMap<(usize, usize), Vec<Vec<f32>>> = BTreeMap::new();
    out.bits_min_margin = "NA";
    for (pi, p) in prompts.iter().enumerate() {
        for &m in &MS {
            let (mut sess, mut cache, first) = prefill_fresh(&md, p, max_ctx(p.len()));
            assert_eq!(first, chains[pi][0], "prefill argmax differs between two fresh prefills");
            let mut pool = GdnPertokPool::new(1);
            let ri = RowInvariantMultiM::enter();
            let r = fast_batched_verify_qwen(&md.weights, &chains[pi][..m], &mut sess, &md.gpu, &mut cache,
                &mut pool, 0, md.eos, false, true).expect("fast_batched_verify_qwen");
            drop(ri);
            solo_hidden.insert((pi, m), r.hidden_states.unwrap_or_default());
            solo.insert((pi, m), r.next_tokens);
        }
    }

    // Session sets per N (ragged): N=1 -> 2100; N=2 -> 300, 9000; N=4 -> all.
    let set_of = |n: usize| -> Vec<usize> {
        match n { 1 => vec![2], 2 => vec![1, 3], _ => vec![0, 1, 2, 3] }
    };
    for &n in &NS {
        for &m in &MS {
            let set = set_of(n);
            let mut owned: Vec<(Session, GpuSessionCache)> = set.iter().map(|&pi| {
                let (s, c, _) = prefill_fresh(&md, &prompts[pi], max_ctx(prompts[pi].len()));
                (s, c)
            }).collect();
            let toks: Vec<Vec<u32>> = set.iter().map(|&pi| chains[pi][..m].to_vec()).collect();
            let mut pool = GdnPertokPool::new(n);
            let slots: Vec<usize> = (0..n).collect();
            let masks = vec![false; n];
            let off = trace_offset(&tpath);
            let res = {
                let mut srefs: Vec<&mut Session> = Vec::with_capacity(n);
                let mut crefs: Vec<&mut GpuSessionCache> = Vec::with_capacity(n);
                for (s, c) in owned.iter_mut() {
                    srefs.push(s);
                    crefs.push(c);
                }
                let ri = RowInvariantMultiM::enter();
                let r = batched_verify_n_sessions_m_qwen(&md.weights, &toks, &mut srefs, &mut crefs, &md.gpu,
                    &mut pool, &slots, md.eos, &masks, true);
                drop(ri);
                r
            };
            md.gpu.sync();
            let ev = trace_events_since(&tpath, off);
            let tag = format!("mtp_verify|b={n}|m={m}");
            let mut combo = Combo { n, m, rows: n * m, ..Default::default() };
            combo.events = ev.get(&tag).cloned().unwrap_or_default();
            combo.foreign_tags = ev.keys().filter(|k| **k != tag && !k.is_empty()).cloned().collect();
            match res {
                Ok(r) => {
                    combo.batched_ok = true;
                    for (i, &pi) in set.iter().enumerate() {
                        let want = &solo[&(pi, m)];
                        if let (Some(bh), Some(sh)) = (r[i].hidden_states.as_ref(), solo_hidden.get(&(pi, m))) {
                            for (brow, srow) in bh.iter().zip(sh.iter()) {
                                out.bits_rows += 1;
                                if brow.iter().zip(srow).all(|(a, b)| a.to_bits() == b.to_bits()) {
                                    out.bits_equal += 1;
                                }
                                for (a, b) in brow.iter().zip(srow) {
                                    out.bits_max_delta = out.bits_max_delta.max((a - b).abs());
                                }
                            }
                        }
                        for j in 0..m {
                            if r[i].next_tokens.get(j) != want.get(j) {
                                combo.mismatched += 1;
                                println!(
                                    "CB_EQUIV_DIVERGE n={n} m={m} session={i} len={} pos={j} batched={:?} per_session={:?}",
                                    LENS[pi], r[i].next_tokens.get(j), want.get(j),
                                );
                            }
                        }
                    }
                }
                Err(e) => {
                    combo.mismatched = n * m;
                    println!("CB_EQUIV_ERROR n={n} m={m} err={e:#}");
                }
            }
            let total: usize = combo.events.values().sum();
            eprintln!("[cb-v03] n={n} m={m} ok={} mismatched={} events={total} foreign={:?}",
                combo.batched_ok, combo.mismatched, combo.foreign_tags);
            out.combos.push(combo);
            drop(owned);
        }
    }

    // Rollback after mixed accept: 4 sessions, M=16, commit indices ROLLBACK_ACCEPTS.
    let m = 16usize;
    let rb_set = [0usize, 1, 2, 3];
    // Draft blocks that a real draft would cut at the accept length: the chain with
    // position a+1 replaced (a < 15).
    let rb_tokens: Vec<Vec<u32>> = rb_set.iter().zip(ROLLBACK_ACCEPTS).map(|(&pi, a)| {
        let mut t = chains[pi][..m].to_vec();
        if a + 1 < m {
            t[a + 1] = (t[a + 1] + 1) % md.weights.vocab_size as u32;
        }
        t
    }).collect();
    let next_after_rollback = |s: &mut Session, c: &mut GpuSessionCache, pool: &GdnPertokPool, slot: usize,
                               start: usize, a: usize, posterior: &[u32]| -> u32 {
        c.rollback_gdn_to_committed(pool, slot, s, start, a);
        let r = decode_step_fast(&md.weights, posterior[a], s, &md.gpu, Some(c), md.eos, false, false)
            .expect("decode after rollback");
        r.next_token
    };
    // Solo leg.
    let mut solo_next = Vec::new();
    for (k, &pi) in rb_set.iter().enumerate() {
        let (mut s, mut c, _) = prefill_fresh(&md, &prompts[pi], max_ctx(prompts[pi].len()));
        let start = s.pos;
        let mut pool = GdnPertokPool::new(1);
        let ri = RowInvariantMultiM::enter();
        let r = fast_batched_verify_qwen(&md.weights, &rb_tokens[k], &mut s, &md.gpu, &mut c, &mut pool, 0,
            md.eos, false, false).expect("solo verify (rollback)");
        drop(ri);
        solo_next.push((r.next_tokens.clone(), next_after_rollback(&mut s, &mut c, &pool, 0, start, ROLLBACK_ACCEPTS[k], &r.next_tokens)));
    }
    // Batched leg.
    let mut owned: Vec<(Session, GpuSessionCache)> = rb_set.iter().map(|&pi| {
        let (s, c, _) = prefill_fresh(&md, &prompts[pi], max_ctx(prompts[pi].len()));
        (s, c)
    }).collect();
    let starts: Vec<usize> = owned.iter().map(|(s, _)| s.pos).collect();
    let mut pool = GdnPertokPool::new(rb_set.len());
    let slots: Vec<usize> = (0..rb_set.len()).collect();
    let res = {
        let mut srefs: Vec<&mut Session> = Vec::new();
        let mut crefs: Vec<&mut GpuSessionCache> = Vec::new();
        for (s, c) in owned.iter_mut() {
            srefs.push(s);
            crefs.push(c);
        }
        let ri = RowInvariantMultiM::enter();
        let r = batched_verify_n_sessions_m_qwen(&md.weights, &rb_tokens, &mut srefs, &mut crefs, &md.gpu,
            &mut pool, &slots, md.eos, &vec![false; rb_set.len()], false).expect("batched verify (rollback)");
        drop(ri);
        r
    };
    for (k, (s, c)) in owned.iter_mut().enumerate() {
        let a = ROLLBACK_ACCEPTS[k];
        let nx = next_after_rollback(s, c, &pool, k, starts[k], a, &res[k].next_tokens);
        let eq = nx == solo_next[k].1 && res[k].next_tokens == solo_next[k].0;
        out.rollback_equal.push(eq);
        out.rollback_detail.push(format!(
            "session={k} len={} accept={a} batched_next={nx} solo_next={} posterior_equal={}",
            LENS[rb_set[k]], solo_next[k].1, res[k].next_tokens == solo_next[k].0,
        ));
    }
    drop(owned);
    out
}

fn skip_or(sh: &Shared) -> bool {
    if let Some(f) = &sh.fatal {
        panic!("shared GPU pass failed: {f}");
    }
    if let Some(r) = &sh.skip {
        eprintln!("SKIP: {r}");
        return true;
    }
    false
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_equiv_matrix() {
    let sh = shared();
    if skip_or(&sh) {
        return;
    }
    let rows: usize = sh.combos.iter().map(|c| c.rows).sum();
    let mism: usize = sh.combos.iter().map(|c| c.mismatched).sum();
    let ok = sh.combos.iter().all(|c| c.batched_ok);
    // R-S3-1 report-only line (never asserted on).
    println!(
        "CB_EQUIV_BITS combos={} rows={} bit_equal={} max_logit_delta={} min_top2_margin={}",
        sh.combos.len(), sh.bits_rows, sh.bits_equal, sh.bits_max_delta, sh.bits_min_margin,
    );
    println!("CB_EQUIV combos={} rows={rows} mismatched={mism}", sh.combos.len());
    assert!(ok, "a batched verify call failed (see CB_EQUIV_ERROR)");
    assert_eq!(sh.combos.len(), NS.len() * MS.len());
    assert_eq!(mism, 0, "batched N x M verify != per-session verify (see CB_EQUIV_DIVERGE)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_launch_count_constant() {
    let sh = shared();
    if skip_or(&sh) {
        return;
    }
    assert!(sh.trace_on, "LAIATH_TRACE_KERNELS=1 is required for the C-LAUNCH count");
    let total = |c: &Combo| c.events.values().sum::<usize>();
    for c in &sh.combos {
        println!(
            "CB_LAUNCH n={} m={} arm={} events={} per_layer={:.3} batched_ok={}",
            c.n, c.m, arm_of(c.m), total(c), total(c) as f64 / sh.n_layers as f64, c.batched_ok as u8,
        );
    }
    // distinct counts over n at each m, and over m within each arm (per n).
    let mut distinct_in_n = 0usize;
    for &m in &MS {
        let set: BTreeSet<usize> = sh.combos.iter().filter(|c| c.m == m).map(total).collect();
        distinct_in_n = distinct_in_n.max(set.len());
    }
    let mut distinct_in_m = 0usize;
    for &n in &NS {
        let mut arms: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
        for c in sh.combos.iter().filter(|c| c.n == n) {
            arms.entry(arm_of(c.m)).or_default().insert(total(c));
        }
        for (arm, set) in &arms {
            println!("CB_LAUNCH_ARM n={n} arm={arm} counts={set:?}");
            distinct_in_m = distinct_in_m.max(set.len());
        }
    }
    println!("CB_LAUNCH_CONST combos={} distinct_in_n={distinct_in_n} distinct_in_m_per_arm={distinct_in_m}", sh.combos.len());

    // Coverage: every verify-path FFI appears among the event names.
    let seen: BTreeSet<&str> = sh.combos.iter().flat_map(|c| c.events.keys().map(|k| k.as_str())).collect();
    let missing: Vec<&&str> = VERIFY_PATH_FFIS.iter().filter(|f| !seen.contains(**f)).collect();
    let unlisted: Vec<&&str> = seen.iter().filter(|s| !VERIFY_PATH_FFIS.contains(s)).collect();
    println!("CB_LAUNCH_SEEN names={seen:?}");
    if !unlisted.is_empty() {
        println!("CB_LAUNCH_UNLISTED names={unlisted:?}");
    }
    println!("CB_LAUNCH_COVER ffis={} uninstrumented={}", VERIFY_PATH_FFIS.len(), missing.len());
    if !missing.is_empty() {
        println!("CB_LAUNCH_MISSING names={missing:?}");
    }

    // Per-session / per-token growth detectors.
    let get = |n: usize, m: usize| sh.combos.iter().find(|c| c.n == n && c.m == m).unwrap();
    let mut per_session: BTreeSet<String> = BTreeSet::new();
    for &m in &MS {
        let (a, b) = (get(1, m), get(4, m));
        for (name, &cnt) in &b.events {
            if cnt > *a.events.get(name).unwrap_or(&0) {
                per_session.insert(format!("{name}@m{m}"));
            }
        }
    }
    for c in &sh.combos {
        for name in c.events.keys() {
            if is_per_session_sdp(name) {
                per_session.insert(format!("{name}(per-session SDP)@n{}m{}", c.n, c.m));
            }
        }
        if !c.foreign_tags.is_empty() {
            per_session.insert(format!("nested-forward{:?}@n{}m{}", c.foreign_tags, c.n, c.m));
        }
    }
    let mut per_token: BTreeSet<String> = BTreeSet::new();
    for &n in &NS {
        let (a, b) = (get(n, 2), get(n, 3));
        for (name, &cnt) in &b.events {
            if cnt > *a.events.get(name).unwrap_or(&0) {
                per_token.insert(format!("{name}@n{n}"));
            }
        }
    }
    if !per_session.is_empty() || !per_token.is_empty() {
        println!("CB_FALLBACK_DETAIL per_session={per_session:?} per_token={per_token:?}");
    }
    println!("CB_FALLBACK per_session={} per_token={}", per_session.len(), per_token.len());

    assert_eq!(distinct_in_n, 1, "launch count grows with the session count (per-session loop)");
    assert_eq!(distinct_in_m, 1, "launch count varies with m inside one kernel arm (per-token loop)");
    assert!(missing.is_empty(), "verify-path FFIs without a trace event: {missing:?}");
    assert!(per_session.is_empty() && per_token.is_empty(), "per-session / per-token fallback detected");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_above_fa_cap() {
    let sh = shared();
    if skip_or(&sh) {
        return;
    }
    let c = sh.combos.iter().find(|c| c.n == 4 && c.m == 16).expect("n=4 m=16 combo");
    let batched = c.batched_ok && c.foreign_tags.is_empty() && (!sh.trace_on || !c.events.is_empty());
    let equal = c.mismatched == 0;
    println!("CB_ABOVE_CAP n=4 m=16 rows={} batched={} equal={}", c.rows, batched as u8, equal as u8);
    assert!(batched, "N=4 x 16 did not run as one batched verify call (foreign tags {:?})", c.foreign_tags);
    assert!(equal, "N=4 x 16 batched rows != per-session verify");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_rollback_mixed_accept() {
    let sh = shared();
    if skip_or(&sh) {
        return;
    }
    for d in &sh.rollback_detail {
        println!("CB_ROLLBACK_SESSION {d}");
    }
    let all = sh.rollback_equal.len() == ROLLBACK_ACCEPTS.len() && sh.rollback_equal.iter().all(|&e| e);
    let accepts: Vec<String> = ROLLBACK_ACCEPTS.iter().map(|a| a.to_string()).collect();
    println!("CB_ROLLBACK sessions={} accepts={} next_equal={}", ROLLBACK_ACCEPTS.len(), accepts.join(","), all as u8);
    assert!(all, "per-session rollback after a batched verify != the solo rollback");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}

/// RT-51 / RT-54 / DA-14: five ragged sessions at M=16 = 80 rows in ONE batched
/// verify call under `RowInvariantMultiM` must (a) reach the wide dense-FFN fast
/// path (m > 64: `dense_ffn_fast_fired_wide` grows) and (b) give every
/// (session, position) the next token of that session's per-session verify.
/// Loads its own model (the shared pass covers N <= 4). Memory: N=5 x 16 GDN
/// per-token snapshots, ptl-win only.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_wide_rows() {
    const WIDE_LENS: [usize; 5] = [40, 300, 2100, 9000, 5000];
    const M: usize = 16;
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let Ok(path) = std::env::var("LAIATH_TEST_QWEN_GGUF") else {
        eprintln!("SKIP: LAIATH_TEST_QWEN_GGUF not set");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let eos = tokenizer.eos_token_id;
    let md = Model { gpu, weights, eos };
    let n = WIDE_LENS.len();

    let prompts: Vec<Vec<u32>> = WIDE_LENS.iter().map(|&l| prompt_tokens(&tokenizer, l)).collect();
    let chains: Vec<Vec<u32>> = prompts.iter().map(|p| {
        let (mut sess, mut cache, first) = prefill_fresh(&md, p, max_ctx(p.len()));
        let mut chain = vec![first];
        for _ in 1..CHAIN {
            let r = decode_step_fast(&md.weights, *chain.last().unwrap(), &mut sess, &md.gpu, Some(&mut cache),
                md.eos, false, false).expect("decode_step_fast");
            chain.push(r.next_token);
        }
        chain
    }).collect();

    // Per-session reference.
    let mut solo: Vec<Vec<u32>> = Vec::with_capacity(n);
    for (pi, p) in prompts.iter().enumerate() {
        let (mut sess, mut cache, _) = prefill_fresh(&md, p, max_ctx(p.len()));
        let mut pool = GdnPertokPool::new(1);
        let ri = RowInvariantMultiM::enter();
        let r = fast_batched_verify_qwen(&md.weights, &chains[pi][..M], &mut sess, &md.gpu, &mut cache,
            &mut pool, 0, md.eos, false, false).expect("fast_batched_verify_qwen");
        drop(ri);
        solo.push(r.next_tokens);
    }

    // One batched call, 5 x 16 = 80 rows.
    let mut owned: Vec<(Session, GpuSessionCache)> = prompts.iter().map(|p| {
        let (s, c, _) = prefill_fresh(&md, p, max_ctx(p.len()));
        (s, c)
    }).collect();
    let toks: Vec<Vec<u32>> = chains.iter().map(|c| c[..M].to_vec()).collect();
    let mut pool = GdnPertokPool::new(n);
    let slots: Vec<usize> = (0..n).collect();
    let masks = vec![false; n];
    let wide_before = laiath_core::model::layers::dense_ffn_fast_fired_wide();
    let res = {
        let mut srefs: Vec<&mut Session> = Vec::with_capacity(n);
        let mut crefs: Vec<&mut GpuSessionCache> = Vec::with_capacity(n);
        for (s, c) in owned.iter_mut() {
            srefs.push(s);
            crefs.push(c);
        }
        let ri = RowInvariantMultiM::enter();
        let r = batched_verify_n_sessions_m_qwen(&md.weights, &toks, &mut srefs, &mut crefs, &md.gpu,
            &mut pool, &slots, md.eos, &masks, false).expect("batched verify (wide)");
        drop(ri);
        r
    };
    md.gpu.sync();
    let dense_fast_m80 = laiath_core::model::layers::dense_ffn_fast_fired_wide() - wide_before;
    let mut equal = true;
    for (i, r) in res.iter().enumerate() {
        for j in 0..M {
            if r.next_tokens.get(j) != solo[i].get(j) {
                equal = false;
                println!(
                    "CB_WIDE_DIVERGE session={i} len={} pos={j} batched={:?} per_session={:?}",
                    WIDE_LENS[i], r.next_tokens.get(j), solo[i].get(j),
                );
            }
        }
    }
    println!("CB_WIDE n={n} m={M} rows={} dense_fast_m80={dense_fast_m80} equal={}", n * M, equal as u8);
    assert!(dense_fast_m80 >= 1, "the wide dense-FFN fast path did not fire for 80 rows");
    assert!(equal, "N=5 x 16 batched rows != per-session verify (see CB_WIDE_DIVERGE)");
}

// ---------------------------------------------------------------------------
// FIX14 (t194/t200/t207): N is never capped. N = 17 / N = 9 x M = 16 verify legs
// and the N = 17 batched AR step (testset cases V20, V06). Both tests load their
// own model and require the kernel trace (a missing trace is a failure, RT-212a).
// ---------------------------------------------------------------------------

/// Prompt lengths of the 17 distinct sessions (RT-216): the three length classes cycle.
const N17_LENS: [usize; 3] = [40, 300, 2100];
const N17: usize = 17;
/// Verify `pos_start` (= prompt length) of sessions 0 and 1 (RT-251).
const N17_POS0: usize = 4090;
const N17_POS1: usize = 123;

/// Bytes of one cascade region (part out + max + lse, f32): MAX_CHUNK_TOTAL (256) x
/// CASCADE_VERIFY_M (4) x n_heads x (head_dim + 2) x 4 (scratch.rs `cascade_region_bytes`).
fn region_bytes(w: &ModelWeights) -> usize {
    256 * 4 * w.n_heads * (w.head_dim + 2) * 4
}

/// FFIs `fa_decode_sdp_with_paging` dispatches (attention_qwen.rs:1840-2207): the per-session SDP.
/// Every one is a `laiath_esimd_gqa_attention_*` / `laiath_gqa_attention*` kernel. A bare `kv_decode`
/// match also caught the FA K/V projection `laiath_esimd_dequant_matvec_*_kv_decode_order_m`
/// (one launch per FA layer, traced since FIX16-K), which is not an SDP. The `_nsess` decode-order
/// kernels are the batched AR path (attention_qwen.rs `decode_order_sdp_nsess`), not per-session.
fn is_per_session_sdp(name: &str) -> bool {
    name.contains("gqa_attention") && !name.ends_with("_nsess")
}

fn fa_layer_count(w: &ModelWeights) -> usize {
    w.layer_types.iter().filter(|t| **t == laiath_core::model::weights::LayerType::FullAttention).count()
}

fn load_own_model() -> Option<(Model, Tokenizer)> {
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return None;
    }
    let Ok(path) = std::env::var("LAIATH_TEST_QWEN_GGUF") else {
        eprintln!("SKIP: LAIATH_TEST_QWEN_GGUF not set");
        return None;
    };
    if let Ok(tf) = std::env::var("LAIATH_TRACE_FILE") {
        if let Some(parent) = std::path::Path::new(&tf).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let eos = tokenizer.eos_token_id;
    Some((Model { gpu, weights, eos }, tokenizer))
}

/// First reply word of each of the 17 sessions: a suffix that only tags the prompt
/// (`"\n#<i>"`) left the greedy reply unchanged (6 distinct chains of 17 on ptl-win,
/// kernel/fix16k-runs/head-trace.box.log:657), so each session asks for its own first word.
const N17_WORDS: [&str; N17] = [
    "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India",
    "Juliet", "Kilo", "Lima", "Mike", "November", "Oscar", "Papa", "Quebec",
];

/// Prefill session `i` of the 17 (its own length class and suffix).
fn n17_prefill(md: &Model, tok: &Tokenizer, i: usize) -> (Session, GpuSessionCache, u32, Vec<u32>) {
    // RT-251: session 0 / 1 verify pos_start = 4090 / 123 (4096 cs edge and a 128 straddle inside a batch).
    let len = match i {
        0 => N17_POS0,
        1 => N17_POS1,
        _ => N17_LENS[i % N17_LENS.len()],
    };
    let p =prompt_tokens_sfx(tok, len, &format!("\n\nStart your reply with the word \"{}\".", N17_WORDS[i]));
    let (s, c, first) = prefill_fresh(md, &p, max_ctx(p.len()));
    (s, c, first, p)
}

fn fit_line(md: &Model, n: usize, m: usize, phase: &str) -> String {
    let line = format!(
        "CB_N17_FIT global={} used={} pertok_bytes={} gdn_state_bytes={} need_regions={} n={n} m={m} phase={phase}",
        md.gpu.global_mem_size(),
        laiath_kernels::vram_tracker::snapshot().0,
        n * m * 153944064usize,
        n * 48 * 786432 * 4,
        n * region_bytes(&md.weights),
    );
    println!("{line}");
    line
}

struct NCall {
    next: Vec<Vec<u32>>,
    hidden: Vec<Vec<Vec<f32>>>,
    events: usize,
    tail_events: usize,
    t0_events: usize,
    t3_events: usize,
    dpas_events: usize,
    per_session_sdp: usize,
    foreign: BTreeSet<String>,
    regions: usize,
    us: u128,
}

/// ONE `batched_verify_n_sessions_m_qwen` call over `owned` inside `RowInvariantMultiM`,
/// timed and trace-counted under its own `mtp_verify|b=n|m=m` tag.
fn n_call(md: &Model, tpath: &Option<String>, owned: &mut [(Session, GpuSessionCache)], toks: &[Vec<u32>],
          pool: &mut GdnPertokPool, fit: &str) -> NCall {
    let n = owned.len();
    let m = toks[0].len();
    let slots: Vec<usize> = (0..n).collect();
    let masks = vec![false; n];
    md.gpu.sync();
    let off = trace_offset(tpath);
    let t0 = std::time::Instant::now();
    let res = {
        let mut srefs: Vec<&mut Session> = Vec::with_capacity(n);
        let mut crefs: Vec<&mut GpuSessionCache> = Vec::with_capacity(n);
        for (s, c) in owned.iter_mut() {
            srefs.push(s);
            crefs.push(c);
        }
        let ri = RowInvariantMultiM::enter();
        let r = batched_verify_n_sessions_m_qwen(&md.weights, toks, &mut srefs, &mut crefs, &md.gpu,
            pool, &slots, md.eos, &masks, true);
        drop(ri);
        r
    };
    md.gpu.sync();
    let us = t0.elapsed().as_micros();
    let res = match res {
        Ok(r) => r,
        Err(e) => panic!("{fit}\nbatched verify n={n} m={m} failed: {e:#}"),
    };
    let ev = trace_events_since(tpath, off);
    let tag = format!("mtp_verify|b={n}|m={m}");
    let own = ev.get(&tag).cloned().unwrap_or_default();
    let foreign: BTreeSet<String> = ev.keys().filter(|k| **k != tag && !k.is_empty()).cloned().collect();
    // Region count of the primary's scratch: the largest r with `cascade_part_ptrs(r)` Some (bounded).
    let regions = {
        let sc = owned[0].1.multi_scratch.as_mut().expect("multi_scratch after a batched verify");
        let mut r = 0usize;
        while r < 1024 && sc.cascade_part_ptrs(r + 1).is_some() {
            r += 1;
        }
        r
    };
    let count = |f: &dyn Fn(&str) -> bool| -> usize { own.iter().filter(|(k, _)| f(k)).map(|(_, v)| *v).sum() };
    let t0_events = count(&|k| k == "laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess");
    let t3_events = count(&|k| k == "laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess");
    let dpas_events = count(&|k| k.contains("cascade_tail_phase1_nsess"));
    NCall {
        next: res.iter().map(|r| r.next_tokens.clone()).collect(),
        hidden: res.iter().map(|r| r.hidden_states.clone().unwrap_or_default()).collect(),
        events: own.values().sum(),
        tail_events: t0_events + t3_events,
        t0_events,
        t3_events,
        dpas_events,
        per_session_sdp: own.iter().filter(|(k, _)| is_per_session_sdp(k)).map(|(_, v)| *v).sum(),
        foreign,
        regions,
        us,
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_n17() {
    let Some((md, tokenizer)) = load_own_model() else { return };
    let tpath = trace_path();
    assert!(tpath.is_some(), "LAIATH_TRACE_KERNELS=1 and LAIATH_TRACE_FILE are required (RT-212a)");
    let fa_layers = fa_layer_count(&md.weights);
    assert!(fa_layers >= 1, "no full-attention layer in the target");

    // 17 distinct prompts; greedy chains (decode_step_fast), one session at a time.
    let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(N17);
    let mut chains: Vec<Vec<u32>> = Vec::with_capacity(N17);
    for i in 0..N17 {
        let (mut sess, mut cache, first, p) = n17_prefill(&md, &tokenizer, i);
        let mut chain = vec![first];
        for _ in 1..CHAIN {
            let r = decode_step_fast(&md.weights, *chain.last().unwrap(), &mut sess, &md.gpu, Some(&mut cache),
                md.eos, false, false).expect("decode_step_fast");
            chain.push(r.next_token);
        }
        prompts.push(p);
        chains.push(chain);
    }
    assert_eq!(prompts[0].len(), 4090, "session 0 verify pos_start");
    assert_eq!(prompts[1].len(), 123, "session 1 verify pos_start");
    let distinct: BTreeSet<&Vec<u32>> = chains.iter().collect();
    assert_eq!(distinct.len(), N17, "the 17 first draft chains are not pairwise distinct");
    println!("CB_N17_DISTINCT sessions={}", distinct.len());

    // Legs: (N=17, M=2), (N=17, M=8), (N=9, M=16). N=17 x M=16 does not fit (d-s3q-t200-v20-legs).
    for &(n, m) in &[(17usize, 2usize), (17, 8), (9, 16)] {
        let toks: Vec<Vec<u32>> = (0..n).map(|i| chains[i][..m].to_vec()).collect();
        let fit = fit_line(&md, n, m, "ncall");
        let mut owned: Vec<(Session, GpuSessionCache)> = (0..n).map(|i| {
            let (s, c, _) = prefill_fresh(&md, &prompts[i], max_ctx(prompts[i].len()));
            (s, c)
        }).collect();
        let mut pool = GdnPertokPool::new(n);
        let big = n_call(&md, &tpath, &mut owned, &toks, &mut pool, &fit);
        // `big` owns its results; free the N-session pool (n x m GDN snapshots, 20.9 GB at
        // n=17 m=8) and the n sessions before the references allocate their own.
        drop(pool);
        drop(owned);

        // Per-session references, one at a time, each with its own pool dropped after it.
        let mut want: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut want_hidden: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n);
        for i in 0..n {
            let (mut s, mut c, _) = prefill_fresh(&md, &prompts[i], max_ctx(prompts[i].len()));
            let mut p1 = GdnPertokPool::new(1);
            let ri = RowInvariantMultiM::enter();
            let r = fast_batched_verify_qwen(&md.weights, &toks[i], &mut s, &md.gpu, &mut c, &mut p1, 0, md.eos,
                false, true).expect("fast_batched_verify_qwen");
            drop(ri);
            want_hidden.push(r.hidden_states.unwrap_or_default());
            want.push(r.next_tokens);
        }

        // RT-253: an empty / short hidden_states must fail, never count as 0 rows compared.
        let hid = md.weights.hidden_size;
        assert_eq!(big.hidden.len(), n, "n={n} m={m}: batched hidden session count");
        assert_eq!(want_hidden.len(), n, "n={n} m={m}: per-session hidden session count");
        for i in 0..n {
            assert_eq!(big.hidden[i].len(), m, "n={n} m={m} session={i}: batched hidden row count");
            assert_eq!(want_hidden[i].len(), m, "n={n} m={m} session={i}: per-session hidden row count");
            for j in 0..m {
                assert_eq!(big.hidden[i][j].len(), hid, "n={n} m={m} session={i} row={j}: batched hidden row length");
                assert_eq!(want_hidden[i][j].len(), hid, "n={n} m={m} session={i} row={j}: per-session hidden row length");
            }
        }

        let mut mismatched = 0usize;
        let mut bit_equal = 0usize;
        for i in 0..n {
            for j in 0..m {
                if big.next[i].get(j) != want[i].get(j) {
                    mismatched += 1;
                    println!("CB_N17_DIVERGE n={n} m={m} session={i} pos={j} batched={:?} per_session={:?}",
                        big.next[i].get(j), want[i].get(j));
                }
            }
            for (brow, srow) in big.hidden[i].iter().zip(want_hidden[i].iter()) {
                if brow.iter().zip(srow).all(|(a, b)| a.to_bits() == b.to_bits()) {
                    bit_equal += 1;
                }
            }
        }

        // The test's OWN N=4 call at the same M on four fresh sessions (no shared() pass).
        let fit4 = fit_line(&md, 4, m, "ref4");
        let mut owned4: Vec<(Session, GpuSessionCache)> = (0..4).map(|i| {
            let (s, c, _) = prefill_fresh(&md, &prompts[i], max_ctx(prompts[i].len()));
            (s, c)
        }).collect();
        let mut pool4 = GdnPertokPool::new(4);
        let r4 = n_call(&md, &tpath, &mut owned4, &toks[..4], &mut pool4, &fit4);
        drop(pool4);
        drop(owned4);

        let tail_per_layer = big.tail_events as f64 / fa_layers as f64;
        if n == 17 {
            println!(
                "CB_N17 n=17 m={m} rows={} mismatched={mismatched} regions={} tail_launch_per_layer={tail_per_layer} \
                 events={} ref4_events={} per_session_sdp={}",
                17 * m, big.regions, big.events, r4.events, big.per_session_sdp,
            );
        } else {
            println!(
                "CB_N9 n=9 m=16 rows=144 mismatched={mismatched} tail_launch_per_layer={tail_per_layer} \
                 events={} ref4_events={} per_session_sdp={}",
                big.events, r4.events, big.per_session_sdp,
            );
        }
        println!("CB_VERIFY_US n={n} m={m} us={} ref4_us={}", big.us, r4.us);
        println!("CB_N17_BITS n={n} m={m} rows={} bit_equal={bit_equal}", n * m);

        assert!(big.foreign.is_empty(), "nested forward under foreign tags {:?}", big.foreign);
        assert!(r4.foreign.is_empty(), "N=4 call: nested forward under foreign tags {:?}", r4.foreign);
        assert_eq!(mismatched, 0, "n={n} m={m}: batched rows != per-session verify (see CB_N17_DIVERGE)");
        assert!(big.events >= 1 && big.events == r4.events,
            "launch count grows with N: events={} ref4_events={}", big.events, r4.events);
        assert!(big.t0_events == 0 || big.t0_events == fa_layers,
            "n={n} m={m}: t0 nsess decode-order SDP launches {} not in {{0, {fa_layers}}}", big.t0_events);
        assert!(big.t3_events == 0 || big.t3_events == fa_layers,
            "n={n} m={m}: t3 nsess decode-order SDP launches {} not in {{0, {fa_layers}}}", big.t3_events);
        assert!(big.t0_events + big.t3_events >= fa_layers,
            "n={n} m={m}: t0 {} + t3 {} nsess SDP launches < one per FA layer ({fa_layers})",
            big.t0_events, big.t3_events);
        assert_eq!(big.dpas_events, 0, "n={n} m={m}: cascade tail dpas launches on the batch path");
        assert_eq!(big.per_session_sdp, 0, "n={n} m={m}: per-session SDP launches on the batch path");
        assert_eq!(bit_equal, n * m, "n={n} m={m}: batched hidden rows != per-session verify bits");
        if n == 17 {
            assert_eq!(big.regions, 17, "scratch regions != 17");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_ar_n17() {
    const STEPS: usize = 4;
    let Some((md, tokenizer)) = load_own_model() else { return };
    let tpath = trace_path();
    assert!(tpath.is_some(), "LAIATH_TRACE_KERNELS=1 and LAIATH_TRACE_FILE are required (RT-212a)");
    let fa_layers = fa_layer_count(&md.weights);
    assert!(fa_layers >= 1, "no full-attention layer in the target");
    let gdn_layers = md.weights.layer_types.iter().filter(|t| **t == laiath_core::model::weights::LayerType::Gdn).count();
    assert!(gdn_layers >= 1, "no GDN layer in the target");

    // Per-session reference: STEPS decode_step_fast tokens from the same state, one session at a time.
    let mut firsts: Vec<u32> = Vec::with_capacity(N17);
    let mut want: Vec<Vec<u32>> = Vec::with_capacity(N17);
    for i in 0..N17 {
        let (mut s, mut c, first, _) = n17_prefill(&md, &tokenizer, i);
        let mut tok = first;
        let mut seq = Vec::with_capacity(STEPS);
        for _ in 0..STEPS {
            let r = decode_step_fast(&md.weights, tok, &mut s, &md.gpu, Some(&mut c), md.eos, false, false)
                .expect("decode_step_fast");
            tok = r.next_token;
            seq.push(tok);
        }
        firsts.push(first);
        want.push(seq);
    }

    let mut owned: Vec<(Session, GpuSessionCache)> = (0..N17).map(|i| {
        let (s, c, _, _) = n17_prefill(&md, &tokenizer, i);
        (s, c)
    }).collect();
    let mut toks = firsts.clone();
    let mut mismatched = 0usize;
    // Per step (t0, t3, dpas, gf, gb) launch counts.
    let mut steps_cnt: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    let mut per_session_sdp = 0usize;
    for step in 0..STEPS {
        md.gpu.sync();
        let off = trace_offset(&tpath);
        let next = {
            let mut srefs: Vec<&mut Session> = Vec::with_capacity(N17);
            let mut crefs: Vec<&mut GpuSessionCache> = Vec::with_capacity(N17);
            for (s, c) in owned.iter_mut() {
                srefs.push(s);
                crefs.push(c);
            }
            batched_decode_n_sessions_qwen(&md.weights, &toks, &mut srefs, &mut crefs, &md.gpu, md.eos, &vec![false; N17])
                .unwrap_or_else(|e| panic!("batched AR step {step} n=17 failed: {e:#}"))
        };
        md.gpu.sync();
        let ev = trace_events_since(&tpath, off);
        let (mut t0, mut t3, mut dpas, mut gf, mut gb) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for names in ev.values() {
            for (k, v) in names {
                if k == "laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess" {
                    t0 += v;
                }
                if k == "laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess" {
                    t3 += v;
                }
                if k.contains("cascade_tail_phase1_nsess") {
                    dpas += v;
                }
                if k == "laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state" {
                    gf += v;
                }
                if k.contains("gated_delta_net") && !k.contains("f32state") {
                    gb += v;
                }
                if is_per_session_sdp(k) {
                    per_session_sdp += v;
                }
            }
        }
        steps_cnt.push((t0, t3, dpas, gf, gb));
        for i in 0..N17 {
            if next[i] != want[i][step] {
                mismatched += 1;
                println!("CB_AR_N17_DIVERGE step={step} session={i} batched={} solo={}", next[i], want[i][step]);
            }
        }
        toks = next;
    }
    let f = fa_layers;
    let g = gdn_layers;
    let sdp_nsess_per_layer = steps_cnt.iter().map(|s| (s.0 + s.1) as f64 / f as f64).fold(f64::NAN, f64::max);
    let dpas_tail: usize = steps_cnt.iter().map(|s| s.2).sum();
    let gdn_f32_per_layer = steps_cnt.iter().map(|s| s.3 as f64 / g as f64).fold(f64::NAN, f64::min);
    let gdn_bf16: usize = steps_cnt.iter().map(|s| s.4).sum();
    println!(
        "CB_AR_N17 n=17 steps={STEPS} mismatched={mismatched} sdp_nsess_per_layer={sdp_nsess_per_layer} dpas_tail={dpas_tail} gdn_f32_per_layer={gdn_f32_per_layer} gdn_bf16={gdn_bf16} per_session_sdp={per_session_sdp}"
    );
    for (step, &(t0, t3, dpas, gf, gb)) in steps_cnt.iter().enumerate() {
        assert!(t0 == 0 || t0 == f, "step {step}: decode-order Tier-0 nsess launches {t0} not in {{0, {f}}} (t0={t0} t3={t3})");
        assert!(t3 == 0 || t3 == f, "step {step}: decode-order Tier-3 nsess launches {t3} not in {{0, {f}}} (t0={t0} t3={t3})");
        assert!(t0 + t3 >= f, "step {step}: decode-order SDP nsess launches t0={t0} t3={t3} < one per FA layer ({f})");
        assert_eq!(dpas, 0, "step {step}: DPAS nsess tail launched on the batched AR path");
        assert_eq!(gf, g, "step {step}: f32-state GDN launches {gf} != {g} GDN layers");
        assert_eq!(gb, 0, "step {step}: bf16-state GDN launches on the batched AR path");
    }
    assert_eq!(mismatched, 0, "N=17 batched AR != per-session decode_step_fast (see CB_AR_N17_DIVERGE)");
    assert_eq!(per_session_sdp, 0, "per-session SDP launches on the N=17 batched AR path");
}
