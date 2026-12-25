// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure parts of the `mc_qwen4moe_run` harness (WP6a): argument parsing, the prompt / forced-token files, the
//! dump-environment check, the `MC-COLL` schedule check (RT-34), the per-layer summaries of the replicated
//! checks and the `res` byte compare of the two ranks. Nothing here touches a sycl type, so the tests run
//! without `--features sycl`.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};

/// Which cards the run uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cards {
    /// `--cards <i>`: the unmodified single-card path (golden mode).
    Single(i32),
    /// `--cards a,b` (a != b): two ranks over Level Zero peer push.
    Pair(i32, i32),
    /// `--cards a,a --loopback`: two ranks on one card (Transport::Loopback).
    Loopback(i32),
}

impl Cards {
    pub fn devices(&self) -> Vec<i32> {
        match *self {
            Cards::Single(a) => vec![a],
            Cards::Pair(a, b) => vec![a, b],
            Cards::Loopback(a) => vec![a, a],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Args {
    pub model_dir: PathBuf,
    pub cards: Cards,
    pub prompts: PathBuf,
    pub decode: usize,
    pub force_tokens: Option<PathBuf>,
    pub dump: Option<PathBuf>,
    pub check_replicated: bool,
    pub max_ctx: usize,
    pub cache_dir: PathBuf,
}

pub const DEFAULT_MAX_CTX: usize = 8192;

fn parse_cards(s: &str, loopback: bool) -> Result<Cards> {
    let parts: Vec<&str> = s.split(',').collect();
    let num = |p: &str| p.trim().parse::<i32>().ok().filter(|v| *v >= 0).ok_or_else(|| anyhow!("--cards: {p:?} is not a card index"));
    match parts.as_slice() {
        [a] => {
            ensure!(!loopback, "--loopback needs --cards a,a (two ranks on one card), got a single card");
            Ok(Cards::Single(num(a)?))
        }
        [a, b] => {
            let (a, b) = (num(a)?, num(b)?);
            if loopback {
                ensure!(a == b, "--loopback needs --cards a,a, got {a},{b}");
                Ok(Cards::Loopback(a))
            } else {
                ensure!(a != b, "--cards {a},{b} names one card twice: add --loopback for two ranks on one card");
                Ok(Cards::Pair(a, b))
            }
        }
        _ => bail!("--cards takes one card or two comma separated cards, got {s:?}"),
    }
}

/// Parses the arguments after the program name.
pub fn parse(argv: &[String]) -> Result<Args> {
    let (mut model_dir, mut cards, mut prompts, mut decode) = (None, None, None, None);
    let (mut force, mut dump, mut cache_dir) = (None, None, None);
    let (mut check, mut loopback, mut max_ctx) = (false, false, DEFAULT_MAX_CTX);
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = |name: &str| it.next().cloned().ok_or_else(|| anyhow!("{name} needs a value"));
        match a.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(val("--model-dir")?)),
            "--cards" => cards = Some(val("--cards")?),
            "--prompts" => prompts = Some(PathBuf::from(val("--prompts")?)),
            "--decode" => decode = Some(val("--decode")?.parse::<usize>().context("--decode: not a number")?),
            "--force-tokens" => force = Some(PathBuf::from(val("--force-tokens")?)),
            "--dump" => dump = Some(PathBuf::from(val("--dump")?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(val("--cache-dir")?)),
            "--max-ctx" => max_ctx = val("--max-ctx")?.parse::<usize>().context("--max-ctx: not a number")?,
            "--check-replicated" => check = true,
            "--loopback" => loopback = true,
            other => bail!("unknown argument {other:?}"),
        }
    }
    let model_dir = model_dir.ok_or_else(|| anyhow!("--model-dir is required"))?;
    let cards = parse_cards(&cards.ok_or_else(|| anyhow!("--cards is required"))?, loopback)?;
    let prompts = prompts.ok_or_else(|| anyhow!("--prompts is required"))?;
    let decode = decode.ok_or_else(|| anyhow!("--decode is required"))?;
    ensure!(max_ctx > 0, "--max-ctx must be positive");
    if matches!(cards, Cards::Single(_)) {
        ensure!(!check, "--check-replicated compares two ranks: it needs --cards a,b");
    }
    let cache_dir = cache_dir.unwrap_or_else(|| model_dir.join("mc-rank-cache"));
    Ok(Args { model_dir, cards, prompts, decode, force_tokens: force, dump, check_replicated: check, max_ctx, cache_dir })
}

/// Shard 1 (`*-00001-of-00002.gguf`) of the model directory.
pub fn resolve_first_shard(dir: &Path) -> Result<PathBuf> {
    let mut hits: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("--model-dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with("-00001-of-00002.gguf")))
        .collect();
    hits.sort();
    match hits.len() {
        1 => Ok(hits.remove(0)),
        0 => bail!("no *-00001-of-00002.gguf under {}", dir.display()),
        n => bail!("{n} files match *-00001-of-00002.gguf under {}", dir.display()),
    }
}

fn jsonl(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines().enumerate().map(|(i, l)| (i + 1, l.trim())).filter(|(_, l)| !l.is_empty())
}

fn id_list(v: &serde_json::Value, key: &str, line: usize) -> Result<Vec<u32>> {
    v.get(key)
        .and_then(|a| a.as_array())
        .ok_or_else(|| anyhow!("line {line}: missing array {key:?}"))?
        .iter()
        .map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| anyhow!("line {line}: {key} holds a non-u32 value")))
        .collect()
}

fn keyed(text: &str, key: &str) -> Result<Vec<(String, Vec<u32>)>> {
    let mut out = Vec::new();
    for (n, l) in jsonl(text) {
        let v: serde_json::Value = serde_json::from_str(l).with_context(|| format!("line {n}"))?;
        let id = v.get("id").and_then(|s| s.as_str()).ok_or_else(|| anyhow!("line {n}: missing string \"id\""))?.to_string();
        out.push((id, id_list(&v, key, n)?));
    }
    Ok(out)
}

/// `--prompts`: `{"id": s, "ids": [u32]}` per line.
pub fn parse_prompts(text: &str) -> Result<Vec<(String, Vec<u32>)>> {
    let v = keyed(text, "ids")?;
    ensure!(!v.is_empty(), "the prompt file holds no prompt");
    ensure!(v.iter().all(|(_, ids)| !ids.is_empty()), "a prompt has no ids");
    Ok(v)
}

/// `--force-tokens`: `{"id": s, "tokens": [u32]}` per line.
pub fn parse_forced(text: &str) -> Result<BTreeMap<String, Vec<u32>>> {
    Ok(keyed(text, "tokens")?.into_iter().collect())
}

/// One `tokens.jsonl` row.
pub fn token_row(id: &str, tokens: &[u32]) -> String {
    serde_json::json!({ "id": id, "tokens": tokens }).to_string()
}

fn norm(p: &Path) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                v.pop();
            }
            o => v.push(o.as_os_str().to_string_lossy().into_owned()),
        }
    }
    v
}

/// With `--dump D` the caller must export `LAIATH_DUMP_HIDDEN=D/hidden` (no in-process `set_var`).
pub fn check_dump_env(dump: &Path, env: Option<&str>) -> Result<()> {
    let want = dump.join("hidden");
    match env.filter(|e| !e.is_empty()) {
        None => bail!("--dump needs LAIATH_DUMP_HIDDEN={} in the environment (it is unset)", want.display()),
        Some(e) if norm(Path::new(e)) != norm(&want) => bail!("LAIATH_DUMP_HIDDEN={e} but --dump expects {}", want.display()),
        Some(_) => Ok(()),
    }
}

/// Collective ids of one call (RT-34): a prefill call of `m` rows runs `80 * ceil(m / 2048) + 1`, a decode step 81.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallKind {
    Prefill(usize),
    Decode,
}

pub fn expected_ids(k: CallKind) -> u32 {
    match k {
        CallKind::Prefill(m) => (80 * m.div_ceil(2048) + 1) as u32,
        CallKind::Decode => 81,
    }
}

/// `MC-COLL call=<c> ids=<n> ...` -> `(c, n)`.
pub fn parse_coll(line: &str) -> Option<(u64, u32)> {
    let rest = line.trim_start().strip_prefix("MC-COLL ")?;
    let field = |k: &str| rest.split_whitespace().find_map(|w| w.strip_prefix(k)).and_then(|v| v.parse().ok());
    Some((field("call=")?, field("ids=")? as u32))
}

/// `(calls, mismatched)` over the `(call, ids)` pairs both ranks printed. A call mismatches unless both ranks
/// printed it once each with the expected id count; an extra call number counts as one mismatch.
pub fn coll_schedule(expected: &[CallKind], seen: &[(u64, u32)]) -> (usize, usize) {
    let mut by: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for &(c, n) in seen {
        by.entry(c).or_default().push(n);
    }
    let mut bad = 0;
    for (c, k) in expected.iter().enumerate() {
        let want = expected_ids(*k);
        match by.get(&(c as u64)) {
            Some(v) if v.len() == 2 && v[0] == want && v[1] == want => {}
            _ => bad += 1,
        }
    }
    bad += by.keys().filter(|c| **c >= expected.len() as u64).count();
    (expected.len(), bad)
}

/// Per-layer join of the two ranks' records `(layer, hash, sparse)`: a layer is `equal` when every row of both
/// ranks matches (same count, same layer, same hash); `sparse` counts the layers whose last row on rank 0 is
/// sparse. Returns `(equal_layers, sparse_layers)`.
pub fn layer_summary(r0: &[(u32, u64, bool)], r1: &[(u32, u64)]) -> (usize, usize) {
    let mut layers: BTreeMap<u32, (bool, bool)> = BTreeMap::new();
    for (i, &(l, h, sp)) in r0.iter().enumerate() {
        let same = r1.get(i).is_some_and(|&(l1, h1)| l1 == l && h1 == h);
        let e = layers.entry(l).or_insert((true, false));
        e.0 &= same;
        e.1 = sp;
    }
    if r1.len() != r0.len() {
        for e in layers.values_mut() {
            e.0 = false;
        }
    }
    (layers.values().filter(|e| e.0).count(), layers.values().filter(|e| e.1).count())
}

/// Distinct layers of rank 0 rows in `index.jsonl` (`"rank": 0`).
pub fn count_layers(index_text: &str) -> usize {
    let mut seen = std::collections::BTreeSet::new();
    for (_, l) in jsonl(index_text) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(l) {
            if v.get("rank").and_then(|r| r.as_u64()) == Some(0) {
                if let Some(layer) = v.get("layer").and_then(|x| x.as_u64()) {
                    seen.insert(layer);
                }
            }
        }
    }
    seen.len()
}

fn same_bytes(a: &Path, b: &Path) -> Result<bool> {
    let (mut fa, mut fb) = (std::fs::File::open(a)?, std::fs::File::open(b)?);
    if fa.metadata()?.len() != fb.metadata()?.len() {
        return Ok(false);
    }
    let (mut x, mut y) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        let n = fa.read(&mut x)?;
        if n == 0 {
            return Ok(true);
        }
        fb.read_exact(&mut y[..n])?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
    }
}

/// Rank 0 vs rank 1 `res` files under the hidden dump dir: `Ok(true)` when every `l??.res.f32` of rank 0 exists on
/// rank 1 with the same bytes (and at least one exists).
pub fn replicated_identical(hidden: &Path) -> Result<bool> {
    let d0 = hidden.join("rank0");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&d0)
        .with_context(|| format!("read {}", d0.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".res.f32")))
        .collect();
    files.sort();
    if files.is_empty() {
        return Ok(false);
    }
    for f in files {
        let other = hidden.join("rank1").join(f.file_name().unwrap_or_default());
        if !other.exists() || !same_bytes(&f, &other)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    const BASE: &str = "--model-dir M --prompts p.jsonl --decode 4";

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn each_mode_parses() {
        let s = parse(&a(&format!("{BASE} --cards 0"))).unwrap();
        assert_eq!(s.cards, Cards::Single(0));
        assert_eq!(s.max_ctx, 8192);
        assert_eq!(s.cache_dir, PathBuf::from("M").join("mc-rank-cache"));
        assert_eq!(s.decode, 4);
        let p = parse(&a(&format!("{BASE} --cards 0,1 --check-replicated --dump D --force-tokens f.jsonl --max-ctx 6400 --cache-dir C"))).unwrap();
        assert_eq!(p.cards, Cards::Pair(0, 1));
        assert!(p.check_replicated);
        assert_eq!((p.dump, p.force_tokens, p.max_ctx, p.cache_dir), (Some("D".into()), Some("f.jsonl".into()), 6400, "C".into()));
        let l = parse(&a(&format!("{BASE} --cards 0,0 --loopback"))).unwrap();
        assert_eq!(l.cards, Cards::Loopback(0));
        assert_eq!(l.cards.devices(), vec![0, 0]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bad_combinations_error() {
        for bad in [
            format!("{BASE} --cards 0,0"),
            format!("{BASE} --cards 0,1 --loopback"),
            format!("{BASE} --cards 0 --loopback"),
            format!("{BASE} --cards 0 --check-replicated"),
            format!("{BASE} --cards 0,1,2"),
            format!("{BASE} --cards x"),
            format!("{BASE}"),
            "--cards 0 --prompts p --decode 1".to_string(),
            format!("{BASE} --cards 0 --bogus"),
            format!("{BASE} --cards 0 --max-ctx 0"),
            "--model-dir M --cards 0 --prompts p --decode".to_string(),
        ] {
            assert!(parse(&a(&bad)).is_err(), "must reject: {bad}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prompt_and_forced_files() {
        let p = parse_prompts("{\"id\":\"a\",\"ids\":[1,2,3]}\n\n{\"id\":\"b\",\"ids\":[7]}\n").unwrap();
        assert_eq!(p, vec![("a".to_string(), vec![1, 2, 3]), ("b".to_string(), vec![7])]);
        assert!(parse_prompts("").is_err());
        assert!(parse_prompts("{\"id\":\"a\",\"ids\":[-1]}").is_err());
        assert!(parse_prompts("{\"id\":\"a\",\"ids\":[]}").is_err());
        let f = parse_forced("{\"id\":\"a\",\"tokens\":[5,6]}").unwrap();
        assert_eq!(f["a"], vec![5, 6]);
        assert_eq!(token_row("a", &[5, 6]), "{\"id\":\"a\",\"tokens\":[5,6]}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dump_env_must_match() {
        let d = Path::new("out/run1");
        assert!(check_dump_env(d, Some("out/run1/hidden")).is_ok());
        assert!(check_dump_env(d, Some("./out/run1/./hidden/")).is_ok());
        assert!(check_dump_env(d, None).is_err());
        assert!(check_dump_env(d, Some("")).is_err());
        assert!(check_dump_env(d, Some("out/run2/hidden")).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn coll_schedule_counts() {
        assert_eq!(expected_ids(CallKind::Prefill(6144)), 241);
        assert_eq!(expected_ids(CallKind::Prefill(1)), 81);
        assert_eq!(expected_ids(CallKind::Prefill(2049)), 161);
        assert_eq!(expected_ids(CallKind::Decode), 81);
        assert_eq!(parse_coll("MC-COLL call=3 ids=81 max_ids=241 overflow=0"), Some((3, 81)));
        assert_eq!(parse_coll("MC-ENV det=forced"), None);
        let exp = [CallKind::Prefill(6144), CallKind::Decode];
        let ok = [(0, 241), (0, 241), (1, 81), (1, 81)];
        assert_eq!(coll_schedule(&exp, &ok), (2, 0));
        // positive controls: a wrong count, a rank disagreement, a missing rank and an extra call each mismatch
        assert_eq!(coll_schedule(&exp, &[(0, 241), (0, 241), (1, 80), (1, 80)]), (2, 1));
        assert_eq!(coll_schedule(&exp, &[(0, 241), (0, 240), (1, 81), (1, 81)]), (2, 1));
        assert_eq!(coll_schedule(&exp, &[(0, 241), (0, 241), (1, 81)]), (2, 1));
        assert_eq!(coll_schedule(&exp, &[(0, 241), (0, 241), (1, 81), (1, 81), (2, 81), (2, 81)]), (2, 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn layer_summary_and_layer_count() {
        let r0 = [(3, 1, true), (7, 2, false), (3, 5, true), (7, 6, true)];
        let r1 = [(3, 1), (7, 2), (3, 5), (7, 6)];
        assert_eq!(layer_summary(&r0, &r1), (2, 2));
        let r1_bad = [(3, 1), (7, 2), (3, 9), (7, 6)];
        assert_eq!(layer_summary(&r0, &r1_bad), (1, 2));
        assert_eq!(layer_summary(&r0, &r1[..3]), (0, 2));
        let idx = "{\"rank\":0,\"layer\":0}\n{\"rank\":1,\"layer\":5}\n{\"rank\":0,\"layer\":0}\n{\"rank\":0,\"layer\":39}\n";
        assert_eq!(count_layers(idx), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn replicated_compare_and_shard_resolution() {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.laiath/tmp/run").join(format!("mc-harness-cli-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for r in ["rank0", "rank1"] {
            std::fs::create_dir_all(d.join(r)).unwrap();
        }
        std::fs::write(d.join("rank0/l00.res.f32"), [1u8, 2, 3, 4]).unwrap();
        std::fs::write(d.join("rank1/l00.res.f32"), [1u8, 2, 3, 4]).unwrap();
        std::fs::write(d.join("rank0/l00.mixer.f32"), [9u8]).unwrap();
        assert!(replicated_identical(&d).unwrap());
        std::fs::write(d.join("rank1/l00.res.f32"), [1u8, 2, 3, 5]).unwrap();
        assert!(!replicated_identical(&d).unwrap());
        std::fs::remove_file(d.join("rank1/l00.res.f32")).unwrap();
        assert!(!replicated_identical(&d).unwrap());

        let m = d.join("model");
        std::fs::create_dir_all(&m).unwrap();
        assert!(resolve_first_shard(&m).is_err());
        std::fs::write(m.join("x-00002-of-00002.gguf"), b"").unwrap();
        std::fs::write(m.join("x-00001-of-00002.gguf"), b"").unwrap();
        assert_eq!(resolve_first_shard(&m).unwrap(), m.join("x-00001-of-00002.gguf"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
