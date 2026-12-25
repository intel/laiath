// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GPU unit test (no server), task 10-30-batched-path-trim, validation case V03 (WP-T):
//! the merged Instant forward (`prefill_multi_qwen`) against digests recorded ONCE at the
//! pre-change engine tree (dd7366f34), verified at every later tree.
//!
//! Skips itself (and passes) when `LAIATH_TEST_GGUF_DECISION_4B` is unset.
//! Run (see V03 `run.cmd`):
//!   LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1 TRIM_GOLDEN_FILE=<path>/golden-digests.json \
//!   LAIATH_TEST_GGUF_DECISION_4B=.../<4B Instant decision model>-Q8_0.gguf \
//!   cargo test -p laiath-engine-base --features sycl --test prefill_multi_trim_gpu \
//!     -- --nocapture --test-threads=1
//!
//! The digest is fixed SHA-256 from `laiath_model::crypto::sha256_hex` (never `fingerprint*`:
//! the golden digests were recorded once at dd7366f34) and is self-checked against NIST
//! known answers before any GPU work.

#![cfg(feature = "sycl")]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use laiath_cache::cache::Session;
use laiath_cache::LayerType;
use laiath_engine_base::model::forward::int4::{
    prefill_from_pos_qwen, prefill_multi_qwen, prefill_with_cache_qwen, GpuSessionCache, MultiSeq,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;
use laiath_model::tokenizer::Tokenizer;

// ---- stage constants (flipped later by WP5 / WP6 / WP2) -------------------------------------
const EXACT_LOGITS: bool = true;
const EXACT_STATE: bool = true;
const EXACT_HIDDEN: bool = true;
const ALL_HIDDEN_NONE: bool = true;

const BASE_SHA: &str = "dd7366f34";
const DP_MEAN_MAX: f32 = 0.011;

// ---- SHA-256 (fixed; goldens were recorded once at dd7366f34, never use `fingerprint*`) -------
fn sha_hex(data: &[u8]) -> String {
    laiath_model::crypto::sha256_hex(data)
}

fn sha_f32(v: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    laiath_model::crypto::sha256_hex(&bytes)
}

/// NIST known answers: "", "abc", the 448-bit two-block message.
fn sha256_self_check() {
    assert_eq!(sha_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(sha_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    let m = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    assert_eq!(m.len(), 56);
    assert_eq!(sha_hex(m), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

// ---- harness copied from tests/prefill_multi_gpu.rs (Ctx, load_texts) -------------------------
struct Ctx {
    gpu: GpuDevice,
    weights: ModelWeights,
    texts: Vec<String>,
    tok: Tokenizer,
    letters: [u32; 4],
}

fn load_texts() -> Vec<String> {
    let path = std::env::var("LAIATH_TEST_HARD_JSON")
        .unwrap_or_else(|_| "data/hard.json".to_string());
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let v: serde_json::Value = serde_json::from_str(&raw).expect("hard.json parses");
    v.as_array()
        .expect("hard.json is an array")
        .iter()
        .map(|r| {
            let row = &r["row"];
            format!(
                "State: {}\nQuestion: {}\nOptions: {}\nAnswer with the letter of the best option.\n\n",
                row["state"].as_str().map(str::to_string).unwrap_or_else(|| row["state"].to_string()),
                row["instructions"].as_str().unwrap_or(""),
                row["options"],
            )
        })
        .collect()
}

fn new_session(c: &Ctx, len: usize) -> Session {
    Session::new_paged(
        &c.weights.layer_types,
        c.weights.n_kv_heads,
        c.weights.head_dim,
        len + 64,
        c.weights.config.gdn_geometry(),
    )
}

/// Digests of one member after a forward.
#[derive(Clone, PartialEq, Debug)]
struct Digest {
    logits: String,
    letters: [u32; 4],
    hidden: String,
    state: String,
    conv: String,
    all_hidden_some: bool,
}

struct Raw {
    logits: Vec<f32>,
    dig: Digest,
}

impl Ctx {
    /// A prompt of exactly `len` tokens built from records starting at `start`.
    fn prompt(&self, start: usize, len: usize) -> Vec<u32> {
        let mut text = String::new();
        let mut k = start;
        loop {
            text.push_str(&self.texts[k % self.texts.len()]);
            k += 1;
            if k - start >= 2 {
                let ids = self.tok.encode(&text);
                if ids.len() >= len {
                    return ids[..len].to_vec();
                }
            }
        }
    }

    /// The ONE constructor site of every merged-group cache (WP1b flips only this constructor to
    /// `from_session_standalone_gdn_overwritten`).
    fn group_cache(&self, sess: &Session) -> GpuSessionCache {
        GpuSessionCache::from_session_standalone_gdn_overwritten(sess, &self.weights, &self.gpu)
            .expect("from_session_standalone_gdn_overwritten")
    }

    fn ctor_name(&self) -> &'static str {
        "overwritten"
    }

    fn group_state(&self, len: usize) -> (Session, GpuSessionCache) {
        let sess = new_session(self, len);
        let mut cache = self.group_cache(&sess);
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, len).expect("allocate_paged_blocks");
        }
        (sess, cache)
    }

    /// The serial path always uses the standard (uploading) constructor.
    fn serial_state(&self, len: usize) -> (Session, GpuSessionCache) {
        let sess = new_session(self, len);
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &self.weights, &self.gpu)
            .expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, len).expect("allocate_paged_blocks");
        }
        (sess, cache)
    }

    fn letters_of(&self, logits: &[f32]) -> [u32; 4] {
        self.letters.map(|t| logits[t as usize].to_bits())
    }

    /// SHA-256 over all device GDN state buffers, and over all device conv state buffers.
    fn device_digest(&self, gc: &GpuSessionCache) -> (String, String) {
        let rd = |bufs: &[laiath_kernels::gpu::DeviceBuffer<f32>]| {
            // SHA-256 of the concatenation equals the former streaming digest.
            let mut all = Vec::new();
            for b in bufs {
                let mut h = vec![0.0f32; b.len()];
                b.copy_to_host(&mut h).expect("copy_to_host");
                all.extend_from_slice(&h);
            }
            sha_f32(&all)
        };
        (rd(&gc.gdn_states), rd(&gc.gdn_conv_states))
    }

    /// Host Session GDN state and conv digests.
    fn host_digest(&self, sess: &Session) -> (String, String) {
        let mut st = Vec::new();
        let mut cv = Vec::new();
        for (il, t) in self.weights.layer_types.iter().enumerate() {
            if matches!(t, LayerType::Gdn) {
                st.extend_from_slice(sess.gdn_state(il));
                cv.extend_from_slice(sess.gdn_conv_state(il));
            }
        }
        (sha_f32(&st), sha_f32(&cv))
    }

    /// Host Session GDN state after a merged forward vs the device copy: equal_cache|zero|other.
    fn host_state_relation(&self, sess: &Session, gc: &GpuSessionCache) -> &'static str {
        let mut all_eq = true;
        let mut all_zero = true;
        let mut gi = 0;
        for (il, t) in self.weights.layer_types.iter().enumerate() {
            if !matches!(t, LayerType::Gdn) {
                continue;
            }
            let host = sess.gdn_state(il);
            let dev = &gc.gdn_states[gi];
            gi += 1;
            let mut d = vec![0.0f32; dev.len()];
            dev.copy_to_host(&mut d).expect("copy_to_host");
            all_eq &= host.len() == d.len() && host.iter().zip(&d).all(|(a, b)| a.to_bits() == b.to_bits());
            all_zero &= host.iter().all(|x| x.to_bits() == 0);
        }
        if all_eq {
            "equal_cache"
        } else if all_zero {
            "zero"
        } else {
            "other"
        }
    }

    /// Overwrite every GDN state / conv / bf16 shadow buffer with NaN bit patterns.
    fn poison(&self, gc: &GpuSessionCache) {
        let nan = f32::from_bits(0x7fc0_0000);
        for b in gc.gdn_states.iter().chain(gc.gdn_conv_states.iter()) {
            b.copy_from_host(&vec![nan; b.len()]).expect("poison f32");
        }
        for b in gc.gdn_states_bf16.iter().chain(gc.gdn_conv_states_bf16.iter()) {
            b.copy_from_host(&vec![0x7fc0u16; b.len()]).expect("poison bf16");
        }
    }

    /// One merged forward over `prompts`; returns per-member digests and (member 0) the host-state
    /// relation. `poison` overwrites the caches after construction.
    fn merged(&self, prompts: &[Vec<u32>], poison: bool) -> (Vec<Raw>, &'static str) {
        let mut states: Vec<(Session, GpuSessionCache)> =
            prompts.iter().map(|p| self.group_state(p.len())).collect();
        if poison {
            for (_, c) in &states {
                self.poison(c);
            }
        }
        let out = {
            let mut seqs: Vec<MultiSeq<'_>> = states
                .iter_mut()
                .zip(prompts)
                .map(|((s, c), p)| MultiSeq { input_ids: p, session: s, gpu_cache: c })
                .collect();
            prefill_multi_qwen(&self.weights, &mut seqs, &self.gpu).expect("prefill_multi")
        };
        assert_eq!(out.len(), prompts.len());
        let rel = self.host_state_relation(&states[0].0, &states[0].1);
        let raws = out
            .into_iter()
            .zip(&states)
            .map(|(r, (_, gc))| {
                let (state, conv) = self.device_digest(gc);
                let dig = Digest {
                    logits: sha_f32(&r.logits),
                    letters: self.letters_of(&r.logits),
                    hidden: sha_f32(r.hidden_state.as_deref().expect("hidden_state")),
                    state,
                    conv,
                    all_hidden_some: r.all_hidden_states.is_some(),
                };
                Raw { logits: r.logits, dig }
            })
            .collect();
        (raws, rel)
    }

    /// Serial digests of `ids` (whole prompt, `prefill_with_cache_qwen` or `prefill_from_pos_qwen` at 0).
    fn serial(&self, ids: &[u32], from_pos: bool) -> BTreeMap<&'static str, String> {
        let (mut sess, mut cache) = self.serial_state(ids.len());
        let mut emb = Vec::new();
        let r = if from_pos {
            prefill_from_pos_qwen(
                &self.weights, ids, &mut sess, &self.gpu, Some(&mut cache), 0, Vec::new(), &mut emb,
            )
        } else {
            prefill_with_cache_qwen(&self.weights, ids, &mut sess, &self.gpu, Some(&mut cache), Vec::new(), &mut emb)
        }
        .expect("serial prefill");
        let (hs, hc) = self.host_digest(&sess);
        let (ds, dc) = self.device_digest(&cache);
        BTreeMap::from([
            ("logits", sha_f32(&r.logits)),
            ("host_state", hs),
            ("host_conv", hc),
            ("cache_state", ds),
            ("cache_conv", dc),
        ])
    }
}

fn softmax4(l: [u32; 4]) -> [f32; 4] {
    let v = l.map(f32::from_bits);
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e = v.map(|x| (x - m).exp());
    let s: f32 = e.iter().sum();
    e.map(|x| x / s)
}

fn argmax4(l: [u32; 4]) -> usize {
    let v = l.map(f32::from_bits);
    (0..4).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
}

fn verdict(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

fn flag(exact: bool, eq: bool) -> &'static str {
    if !exact { "n/a" } else if eq { "true" } else { "false" }
}

// ---- golden store ----------------------------------------------------------------------------
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

const ENGINE_PATHSPEC: [&str; 10] = [
    "laiath/crates/laiath-api",
    "laiath/crates/laiath-engine",
    "laiath/crates/laiath-engine-base",
    "laiath/crates/laiath-engine-abi",
    "laiath/crates/laiath-runtime",
    "laiath/crates/laiath-kernels",
    "laiath/Cargo.lock",
    ":(exclude,glob)**/*.md",
    ":(exclude)laiath/crates/laiath-engine-base/tests/prefill_multi_trim_gpu.rs",
    ":(exclude)laiath/crates/laiath-engine-base/tests/prefill_multi_trim_live_gpu.rs",
];

/// (tree_is_base, git_sha): ENGINE_PATHS clean in `git diff dd7366f34` AND `git status --porcelain`.
fn engine_tree_at_base() -> (bool, String) {
    let root = repo_root();
    let diff_clean = Command::new("git")
        .current_dir(&root)
        .args(["diff", "--quiet", BASE_SHA, "--"])
        .args(ENGINE_PATHSPEC)
        .status()
        .expect("git diff")
        .success();
    let porcelain = Command::new("git")
        .current_dir(&root)
        .args(["status", "--porcelain", "--"])
        .args(ENGINE_PATHSPEC)
        .output()
        .expect("git status");
    let status_clean = porcelain.status.success() && porcelain.stdout.is_empty();
    let sha = Command::new("git")
        .current_dir(&root)
        .args(["rev-parse", "HEAD"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    (diff_clean && status_clean, sha)
}

fn put(m: &mut BTreeMap<String, String>, k: String, v: String) {
    m.insert(k, v);
}

fn put_member(m: &mut BTreeMap<String, String>, g: &str, i: usize, d: &Digest) {
    put(m, format!("{g}/{i}/logits"), d.logits.clone());
    put(m, format!("{g}/{i}/letters"), d.letters.map(|b| format!("{b:08x}")).join(","));
    put(m, format!("{g}/{i}/hidden"), d.hidden.clone());
    put(m, format!("{g}/{i}/state"), d.state.clone());
    put(m, format!("{g}/{i}/conv"), d.conv.clone());
}

fn parse_letters(s: &str) -> [u32; 4] {
    let v: Vec<u32> = s.split(',').map(|x| u32::from_str_radix(x, 16).expect("letters hex")).collect();
    [v[0], v[1], v[2], v[3]]
}

fn same_group(a: &[Raw], b: &[Raw]) -> bool {
    a.iter().zip(b).all(|(x, y)| {
        x.logits.len() == y.logits.len()
            && x.logits.iter().zip(&y.logits).all(|(p, q)| p.to_bits() == q.to_bits())
            && x.dig.hidden == y.dig.hidden
            && x.dig.state == y.dig.state
            && x.dig.conv == y.dig.conv
    })
}

#[test]
fn prefill_multi_trim_gpu() {
    sha256_self_check();
    println!("SHA256_SELFCHECK vectors=3 verdict=PASS");
    let Some(path) = std::env::var("LAIATH_TEST_GGUF_DECISION_4B").ok() else {
        eprintln!("LAIATH_TEST_GGUF_DECISION_4B not set - skipping");
        return;
    };
    let golden_path = PathBuf::from(
        std::env::var("TRIM_GOLDEN_FILE").expect("TRIM_GOLDEN_FILE must name the golden digest file"),
    );

    // Record / verify decision, before any GPU work.
    let (at_base, head_sha) = engine_tree_at_base();
    let golden_exists = golden_path.exists();
    let record = if golden_exists {
        false
    } else if at_base {
        true
    } else {
        println!("GOLDEN_RECORD verdict=FAIL reason=record-not-at-base");
        println!("GOLDEN_MODE verdict=FAIL reason=base-missing");
        panic!("golden file absent at a changed engine tree: reason=record-not-at-base / base-missing");
    };
    let golden: BTreeMap<String, String> = if record {
        BTreeMap::new()
    } else {
        let raw = std::fs::read_to_string(&golden_path).expect("read golden");
        serde_json::from_str(&raw).expect("golden parses")
    };
    let mode = if record { "record" } else { "verify" };
    let base_sha = if record { head_sha.clone() } else { golden.get("git_sha").cloned().unwrap_or_default() };
    println!("GOLDEN_MODE mode={mode} base_sha={base_sha} golden={}", golden_path.display());

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert!(weights.config.prompt_bidirectional, "model must be a bidirectional (Instant) GGUF");
    let letters = ["A", "B", "C", "D"].map(|l| tok.encode(l)[0]);
    let c = Ctx { gpu, weights, texts: load_texts(), tok, letters };

    // D6 probe (INFO).
    {
        let (mut n, mut qkv, mut gate) = (0, 0, 0);
        for l in &c.weights.layers {
            if matches!(l.layer_type, LayerType::Gdn) {
                n += 1;
                if let Some(g) = l.gdn.as_ref() {
                    qkv += g.attn_qkv_kq_soa.is_some() as usize;
                    gate += g.attn_gate_kq_soa.is_some() as usize;
                }
            }
        }
        println!(
            "D6_PROBE gdn_layers={n} qkv_kq_soa_layers={qkv} gate_kq_soa_layers={gate} bf16_prefill_possible={} verdict=INFO",
            n > 0 && qkv == n && gate == n
        );
    }

    let mut fails: Vec<String> = Vec::new();
    let mut cur: BTreeMap<String, String> = BTreeMap::new();

    // Prompts.
    let a89 = c.prompt(0, 89);
    let b517 = c.prompt(7, 517);
    let p333 = c.prompt(14, 333);
    let c1334 = c.prompt(21, 1334);
    let tiny = c.prompt(5, 2);
    let groups: Vec<(&str, Vec<Vec<u32>>)> = vec![
        ("G1", vec![a89.clone(); 4]),
        ("G2", vec![b517.clone(); 4]),
        ("G3", vec![a89.clone(), b517.clone(), p333.clone(), c1334.clone()]),
        ("G4", vec![tiny.clone(), b517.clone()]),
    ];

    // Each group twice first (noise), then measurement = first run.
    let mut runs: Vec<(Vec<Raw>, &'static str)> = Vec::new();
    let mut noise_ok = true;
    for (name, prompts) in &groups {
        let (r1, rel) = c.merged(prompts, false);
        let (r2, _) = c.merged(prompts, false);
        let eq = same_group(&r1, &r2);
        if !eq {
            println!("GOLDEN_NOISE_DETAIL group={name} repeat_bitwise=false");
        }
        noise_ok &= eq;
        runs.push((r1, rel));
    }
    println!("GOLDEN_NOISE groups=4 repeat_bitwise={noise_ok} verdict={}", verdict(noise_ok));
    if !noise_ok {
        fails.push("GOLDEN_NOISE".into());
    }

    for ((name, _), (r, _)) in groups.iter().zip(&runs) {
        for (i, m) in r.iter().enumerate() {
            put_member(&mut cur, name, i, &m.dig);
        }
    }

    // Serial set (extended).
    let mut serial_cases: Vec<(&str, Vec<u32>, bool)> = vec![
        ("A89", a89.clone(), false),
        ("B517", b517.clone(), false),
        ("P40", c.prompt(0, 40), false),
        ("P64", c.prompt(0, 64), false),
        ("P65", c.prompt(0, 65), false),
        ("C1334", c1334.clone(), false),
    ];
    // The Instant model is bidirectional: prefill_from_pos_qwen bails for start_pos != 0
    // (prefill.rs:1761), so FROMPOS is the from_pos entry at start_pos 0 over B517.
    serial_cases.push(("FROMPOS", b517.clone(), true));
    for (name, ids, fp) in &serial_cases {
        for (k, v) in c.serial(ids, *fp) {
            put(&mut cur, format!("serial/{name}/{k}"), v);
        }
    }

    // ---- record: write once, never rewritten ----
    if record {
        let mut out = cur.clone();
        out.insert("git_sha".into(), head_sha.clone());
        if let Some(dir) = golden_path.parent() {
            std::fs::create_dir_all(dir).ok();
        }
        std::fs::write(&golden_path, serde_json::to_string_pretty(&out).unwrap()).expect("write golden");
        println!("GOLDEN_RECORD wrote={} git_sha={head_sha} verdict=PASS", golden_path.display());
    }
    let gold = |k: &str| -> String {
        if record { cur.get(k).cloned().unwrap_or_default() } else { golden.get(k).cloned().unwrap_or_else(|| format!("<missing {k}>")) }
    };

    // ---- GOLDEN_MULTI / HIDDEN_LAST_ROW / GOLDEN_LETTERS over G1-G3 ----
    let (mut lg, mut st, mut cv, mut hd) = (true, true, true, true);
    let (mut maxd, mut dp_sum, mut dp_n, mut argmax_ok) = (0.0f32, 0.0f32, 0usize, true);
    let mut all_hidden_ok = true;
    let mut all_hidden_seen = "none";
    for gi in 0..3 {
        let (name, _) = &groups[gi];
        for (i, m) in runs[gi].0.iter().enumerate() {
            lg &= m.dig.logits == gold(&format!("{name}/{i}/logits"));
            st &= m.dig.state == gold(&format!("{name}/{i}/state"));
            cv &= m.dig.conv == gold(&format!("{name}/{i}/conv"));
            hd &= m.dig.hidden == gold(&format!("{name}/{i}/hidden"));
            let gl = parse_letters(&gold(&format!("{name}/{i}/letters")));
            let (p, q) = (softmax4(m.dig.letters), softmax4(gl));
            dp_sum += (0..4).map(|k| (p[k] - q[k]).abs()).sum::<f32>() / 4.0;
            dp_n += 1;
            for k in 0..4 {
                maxd = maxd.max((f32::from_bits(m.dig.letters[k]) - f32::from_bits(gl[k])).abs());
            }
            argmax_ok &= argmax4(m.dig.letters) == argmax4(gl);
            if m.dig.all_hidden_some {
                all_hidden_seen = "some";
            }
            all_hidden_ok &= m.dig.all_hidden_some == !ALL_HIDDEN_NONE;
        }
    }
    let multi_ok = (!EXACT_LOGITS || lg) && (!EXACT_STATE || (st && cv));
    println!(
        "GOLDEN_MULTI groups=G1,G2,G3 mode={mode} base_sha={base_sha} logits_equal={} gc_state_equal={} gc_conv_equal={} verdict={}",
        flag(EXACT_LOGITS, lg), flag(EXACT_STATE, st), flag(EXACT_STATE, cv), verdict(multi_ok)
    );
    if !multi_ok {
        fails.push("GOLDEN_MULTI".into());
    }
    let dp_mean = dp_sum / dp_n as f32;
    let letters_ok = dp_mean <= DP_MEAN_MAX && argmax_ok;
    println!(
        "GOLDEN_LETTERS groups=G1,G2,G3 max_abs_dlogit={maxd:.5} mean_abs_dp={dp_mean:.5} bound=0.011 argmax_equal={argmax_ok} verdict={}",
        verdict(letters_ok)
    );
    if !letters_ok {
        fails.push("GOLDEN_LETTERS".into());
    }
    let hidden_ok = (!EXACT_HIDDEN || hd) && all_hidden_ok;
    println!(
        "HIDDEN_LAST_ROW groups=G1,G2,G3 hidden_equal={} all_hidden={all_hidden_seen} verdict={}",
        flag(EXACT_HIDDEN, hd), verdict(hidden_ok)
    );
    if !hidden_ok {
        fails.push("HIDDEN_LAST_ROW".into());
    }

    // ---- TINY_MEMBER (G4) ----
    {
        let (mut tl, mut ts, mut tc) = (true, true, true);
        let mut tiny_letters_ok = true;
        for (i, m) in runs[3].0.iter().enumerate() {
            tl &= m.dig.logits == gold(&format!("G4/{i}/logits"));
            ts &= m.dig.state == gold(&format!("G4/{i}/state"));
            tc &= m.dig.conv == gold(&format!("G4/{i}/conv"));
            let gl = parse_letters(&gold(&format!("G4/{i}/letters")));
            let (p, q) = (softmax4(m.dig.letters), softmax4(gl));
            let dp = (0..4).map(|k| (p[k] - q[k]).abs()).sum::<f32>() / 4.0;
            tiny_letters_ok &= dp <= DP_MEAN_MAX && argmax4(m.dig.letters) == argmax4(gl);
        }
        let ok = (!EXACT_LOGITS || tl) && (!EXACT_STATE || (ts && tc)) && tiny_letters_ok;
        println!(
            "TINY_MEMBER lens=2,517 mode={mode} logits_equal={} gc_state_equal={} verdict={}",
            flag(EXACT_LOGITS, tl), flag(EXACT_STATE, ts && tc), verdict(ok)
        );
        if !ok {
            fails.push("TINY_MEMBER".into());
        }
    }

    // ---- HOST_STATE (INFO) ----
    println!("HOST_STATE after_multi={} verdict=INFO", runs[0].1);

    // ---- GOLDEN_SERIAL ----
    {
        let mut ok = true;
        let (mut le, mut he, mut ce) = (true, true, true);
        for (name, _, _) in &serial_cases {
            let g = |k: &str| gold(&format!("serial/{name}/{k}"));
            let m = |k: &str| cur[&format!("serial/{name}/{k}")].clone();
            le &= m("logits") == g("logits");
            he &= m("host_state") == g("host_state") && m("host_conv") == g("host_conv");
            ce &= m("cache_state") == g("cache_state") && m("cache_conv") == g("cache_conv");
        }
        ok &= le && he && ce;
        println!(
            "GOLDEN_SERIAL prompts=A89,B517,P40,P64,P65,C1334,FROMPOS mode={mode} logits_equal={le} host_state_equal={he} cache_state_equal={ce} verdict={}",
            verdict(ok)
        );
        if !ok {
            fails.push("GOLDEN_SERIAL".into());
        }
    }

    // ---- GOLDEN_SERIAL_LEAK: serial A89 after a merged forward, and after a forced Err ----
    {
        let serial_equal = |c: &Ctx| -> bool {
            let d = c.serial(&a89, false);
            d.iter().all(|(k, v)| *v == gold(&format!("serial/A89/{k}")))
        };
        let mut leak = |after: &str, merged: &[Vec<u32>]| {
            let _ = c.merged(merged, false);
            let eq = serial_equal(&c);
            // forced Err before any GPU work: session.pos != start_pos (prefill_multi.rs:233)
            let bad = vec![a89.clone(), a89.clone()];
            let err = {
                let mut states: Vec<(Session, GpuSessionCache)> = bad.iter().map(|p| c.group_state(p.len())).collect();
                states[1].0.pos = 1;
                let mut seqs: Vec<MultiSeq<'_>> = states
                    .iter_mut()
                    .zip(&bad)
                    .map(|((s, g), p)| MultiSeq { input_ids: p, session: s, gpu_cache: g })
                    .collect();
                prefill_multi_qwen(&c.weights, &mut seqs, &c.gpu).is_err()
            };
            let eq_err = serial_equal(&c);
            let flag_clear = laiath_engine_base::model::batched_trim_policy::gdn_proj_predone() == false;
            let ok = eq && err && eq_err && flag_clear;
            println!(
                "GOLDEN_SERIAL_LEAK after_merged={after} thread_flag_clear={} serial_equal={eq} after_forced_err={} verdict={}",
                flag_clear, err && eq_err, verdict(ok)
            );
            if !ok {
                fails.push(format!("GOLDEN_SERIAL_LEAK {after} err_returned={err}"));
            }
        };
        leak("G1", &groups[0].1);
        leak("G3", &groups[2].1);
    }

    // ---- GOLDEN_POISON: poisoned arm vs same-tree clean arm, pool=dirty, dirty_scratch=true ----
    {
        let mut all_eq = true;
        for (name, prompts) in &groups {
            let other: Vec<Vec<u32>> = prompts.iter().map(|p| c.prompt(100 + p.len() % 50, p.len())).collect();
            let _ = c.merged(&other, false); // dirty arenas + scratch (dropped -> spare pool)
            let (clean, _) = c.merged(prompts, false);
            let _ = c.merged(&other, false);
            let (pois, _) = c.merged(prompts, true);
            let eq = same_group(&clean, &pois);
            if !eq {
                println!("GOLDEN_POISON_DETAIL group={name} poison_vs_clean_equal=false");
            }
            all_eq &= eq;
        }
        println!(
            "GOLDEN_POISON groups=G1,G2,G3,G4 ctor={} poison=nan pool=dirty dirty_scratch=true poison_vs_clean_equal={all_eq} verdict={}",
            c.ctor_name(), verdict(all_eq)
        );
        if !all_eq {
            fails.push("GOLDEN_POISON".into());
        }
    }

    assert!(fails.is_empty(), "V03 failures: {fails:?}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
