// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Startup gate for `POST /v1/decisions` (plan C-2, DA-5).
//!
//! One shared check list (`evaluate`: the 7 `CHECK_NAMES` in order, each under
//! `catch_unwind`) serves the startup gate and the preflight. One log line per gate run.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use laiath_model::gguf::{GgufFile, GgufValue};
use laiath_model::tokenizer::{ChatMessage, Tokenizer};

pub const FORMAT: &str = "lodestar-letter-readout-v1";
pub const ENV_DECISION_CONFIG: &str = "LAIATH_DECISION_CONFIG";
const CONFIG_FILE: &str = "decision_config.json";
const THINK_OFF_SUFFIX: &str = "<think>\n\n</think>\n\n";
pub const THINK_OPEN: &str = "<think>\n";
const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Temperatures {
    pub noul: f64,
    pub choice: f64,
    pub score: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigSource {
    Explicit,
    Sibling,
}

/// How a model reads a decision: `Instant` models (bidirectional prompt attention) read the option
/// letters in one pass; `AutoThink` models (causal GGUF) read once, think when unsure, read again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DecisionMode {
    Instant,
    AutoThink,
}

impl DecisionMode {
    /// The name MS1 uses for the mode (`x_coalesce_check.mode`, same as the serde form).
    pub fn name(self) -> &'static str {
        match self {
            DecisionMode::Instant => "instant",
            DecisionMode::AutoThink => "autothink",
        }
    }
}

/// Switch for the batched Instant path (mirror of `LAIATH_DECISIONS_CACHE`): `on` (default) or `off`.
pub const ENV_BATCHED: &str = "LAIATH_DECISIONS_BATCHED";

/// Parse of the switch value, the `on`/`off` rule of `cache::Limits::from_env_with` (cache.rs:74-80).
fn parse_batched(v: Option<&str>) -> Result<bool, String> {
    match v.map(|v| v.trim().to_ascii_lowercase()) {
        None => Ok(true),
        Some(v) if v == "on" => Ok(true),
        Some(v) if v == "off" => Ok(false),
        Some(v) => Err(format!("{ENV_BATCHED}={v:?} must be \"on\" or \"off\"")),
    }
}

/// Whether the batched Instant path is enabled: the environment, read once. An invalid value is logged and the
/// default (on) is used, as `cache::limits()` does.
pub fn batching_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_batched(std::env::var(ENV_BATCHED).ok().as_deref()).unwrap_or_else(|e| {
            tracing::error!("{e}; batched decisions stay on");
            true
        })
    })
}

/// Whether the engine's radix prefix reuse is on for decision jobs: the predicate the engine applies per request
/// (laiath-engine state.rs:7011; decisions jobs set no `engine.disable_radix`), read once.
pub fn radix_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_FORCE_DISABLE_RADIX").is_err())
}

/// Whether the KV cache is the plain bf16 paged cache the grouped prefill needs (`prefill_multi_qwen` refuses a
/// TurboQuant or OSCAR cache, and a missing bf16 shared FA backing, which only exists for `LAIATH_KV_FORMAT` bf16).
/// Read once, from the same variable the engine reads. Other configurations without the backing (a DFlash2/DSpark
/// draft) are not visible to the API.
pub fn kv_plain_bf16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LAIATH_KV_FORMAT")
            .map(|v| laiath_cache::KvFormat::from_env_str(&v) == laiath_cache::KvFormat::Bf16)
            .unwrap_or(true)
    })
}

/// What the running model really shares across the questions of one request (MS1 `shares_state`).
/// `kv_plain`: see [`kv_plain_bf16`]; only the batched forward depends on it.
pub fn shares_state(ready: bool, mode: DecisionMode, batching_on: bool, radix_on: bool, kv_plain: bool) -> &'static str {
    match (ready, mode) {
        (false, _) => "none",
        (true, DecisionMode::Instant) if batching_on && kv_plain => "batched_forward",
        (true, DecisionMode::AutoThink) if radix_on => "prefix_cache",
        _ => "none",
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

/// Settings of the AutoThink path: the release settings, except the gate (the
/// published numbers used 0.9; the default 0.6 answers more requests in one pass). A decision config may
/// override any of them in an `auto_think` block with the same names.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoThink {
    /// `auto`: think when the first read-out is unsure; `never`; `always`.
    pub think_mode: ThinkMode,
    /// Think when the first read-out's top probability is below this.
    pub gate: f64,
    /// final = (1 - mix) * first read-out + mix * read-out after the thought.
    pub mix: f64,
    /// Most thought tokens per question.
    pub budget: usize,
    /// Forced start of every thought.
    pub prefix: String,
    /// The read-out after the thought sees its last N characters (0 = all).
    pub tail_chars: usize,
    /// The thought is generated N tokens at a time with a loop check in between (0 = one call).
    pub chunk_tokens: usize,
    pub think_temperature: Temperatures,
    pub sampling: Sampling,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkMode {
    Auto,
    Never,
    Always,
}

pub const RELEASE_PREFIX: &str = "Let me work through this carefully, step by step.\n";

impl AutoThink {
    pub fn release() -> Self {
        AutoThink {
            think_mode: ThinkMode::Auto,
            gate: 0.6,
            mix: 0.75,
            budget: 4096,
            prefix: RELEASE_PREFIX.to_string(),
            tail_chars: 4000,
            chunk_tokens: 1024,
            think_temperature: Temperatures { noul: 1.0, choice: 1.0, score: 1.0 },
            sampling: Sampling { temperature: 0.6, top_p: 0.95, top_k: 20 },
        }
    }
}

fn number(block: &serde_json::Map<String, serde_json::Value>, key: &str, lo: f64, hi: f64) -> Result<f64, String> {
    match block[key].as_f64() {
        Some(v) if (lo..=hi).contains(&v) => Ok(v),
        _ => Err(format!("auto_think.{key} must be a number in [{lo}, {hi}], not {}", block[key])),
    }
}

fn integer(block: &serde_json::Map<String, serde_json::Value>, key: &str, lo: u64) -> Result<usize, String> {
    match block[key].as_u64() {
        Some(v) if v >= lo => Ok(v as usize),
        _ => Err(format!("auto_think.{key} must be an integer >= {lo}, not {}", block[key])),
    }
}

/// The `auto_think` block of a decision config (`None` gives the release settings). An unknown name is an error, never ignored.
pub fn parse_auto_think(block: Option<&serde_json::Value>) -> Result<AutoThink, String> {
    let mut a = AutoThink::release();
    let Some(block) = block.filter(|b| !b.is_null()) else { return Ok(a) };
    let obj = block.as_object().ok_or("auto_think must be an object")?;
    const KNOWN: [&str; 9] = [
        "think_mode", "gate", "mix", "budget", "prefix", "tail_chars", "chunk_tokens", "think_temperature", "sampling",
    ];
    let mut unknown: Vec<&str> = obj.keys().map(String::as_str).filter(|k| !KNOWN.contains(k)).collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(format!("unknown auto_think settings {unknown:?}; known: {KNOWN:?}"));
    }
    if obj.contains_key("think_mode") {
        a.think_mode = match obj["think_mode"].as_str() {
            Some("auto") => ThinkMode::Auto,
            Some("never") => ThinkMode::Never,
            Some("always") => ThinkMode::Always,
            _ => return Err("auto_think.think_mode must be one of auto, never, always".into()),
        };
    }
    if obj.contains_key("gate") {
        a.gate = number(obj, "gate", 0.0, 1.0)?;
    }
    if obj.contains_key("mix") {
        a.mix = number(obj, "mix", 0.0, 1.0)?;
    }
    if obj.contains_key("budget") {
        a.budget = integer(obj, "budget", 1)?;
    }
    if obj.contains_key("tail_chars") {
        a.tail_chars = integer(obj, "tail_chars", 0)?;
    }
    if obj.contains_key("chunk_tokens") {
        a.chunk_tokens = integer(obj, "chunk_tokens", 0)?;
    }
    if let Some(p) = obj.get("prefix") {
        a.prefix = p.as_str().ok_or("auto_think.prefix must be a string")?.to_string();
    }
    if let Some(tt) = obj.get("think_temperature") {
        let m = tt.as_object().filter(|m| {
            m.keys().all(|k| ["noul", "choice", "score"].contains(&k.as_str()))
                && m.values().all(|v| v.as_f64().is_some_and(|x| x > 0.0))
        });
        let m = m.ok_or("auto_think.think_temperature must map question types noul, choice, score to positive numbers")?;
        let get = |k: &str, d: f64| m.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
        a.think_temperature = Temperatures {
            noul: get("noul", 1.0),
            choice: get("choice", 1.0),
            score: get("score", 1.0),
        };
    }
    if let Some(sv) = obj.get("sampling") {
        let m = sv
            .as_object()
            .filter(|m| m.keys().all(|k| ["temperature", "top_p", "top_k"].contains(&k.as_str())))
            .ok_or("auto_think.sampling must be an object with temperature, top_p and top_k")?;
        let bad = || "auto_think.sampling needs temperature > 0, 0 < top_p <= 1 and an integer top_k >= 0".to_string();
        let t = m.get("temperature").map_or(Ok(f64::from(a.sampling.temperature)), |v| v.as_f64().ok_or_else(bad))?;
        let p = m.get("top_p").map_or(Ok(f64::from(a.sampling.top_p)), |v| v.as_f64().ok_or_else(bad))?;
        let k = m.get("top_k").map_or(Ok(a.sampling.top_k as u64), |v| v.as_u64().ok_or_else(bad))?;
        if !(t > 0.0 && p > 0.0 && p <= 1.0) {
            return Err(bad());
        }
        a.sampling = Sampling { temperature: t as f32, top_p: p as f32, top_k: k as usize };
    }
    Ok(a)
}

pub struct DecisionModel {
    /// The GGUF this process serves; its content is part of every exact-cache key.
    pub gguf_path: PathBuf,
    /// The exact result cache of this model (see `cache.rs`).
    pub cache: super::cache::DecisionCache,
    identity: std::sync::OnceLock<String>,
    pub mode: DecisionMode,
    pub auto: AutoThink,
    pub letter_token_ids: [u32; 26],
    pub temperatures: Temperatures,
    pub tokenizer: Arc<Tokenizer>,
    pub config_path: PathBuf,
    pub source: ConfigSource,
}

impl DecisionModel {
    /// Digest of the served weights and decision config: the part of an exact-cache key that says *which model*.
    /// Computed on first use (it reads the whole GGUF) and kept; a failure is returned, never cached.
    pub fn identity(&self) -> Result<&str, String> {
        if let Some(i) = self.identity.get() {
            return Ok(i);
        }
        let weights = super::cache::file_digest(&self.gguf_path)?;
        let config = super::cache::file_digest(&self.config_path)?;
        let id = super::cache::digest(&[weights.as_bytes(), config.as_bytes()]);
        Ok(self.identity.get_or_init(|| id))
    }

    /// The identity when it is already computed; never reads the GGUF (the model card must not block).
    pub fn identity_if_ready(&self) -> Option<&str> {
        self.identity.get().map(String::as_str)
    }

    /// The settings that shape an answer besides the weights and the request (part of an exact-cache key).
    pub fn settings_fingerprint(&self) -> String {
        format!("{:?}|{:?}|{:?}|{:?}", self.mode, self.auto, self.temperatures, self.letter_token_ids)
    }
}

pub enum DecisionsGate {
    Ready(Arc<DecisionModel>),
    Unavailable(String),
}

/// Explicit path wins (even when missing); otherwise `decision_config.json`
/// beside the GGUF path as given (no canonicalize).
pub fn locate_config(
    explicit: Option<&Path>,
    gguf_path: &Path,
) -> Option<(PathBuf, ConfigSource)> {
    if let Some(p) = explicit {
        return Some((p.to_path_buf(), ConfigSource::Explicit));
    }
    let sibling = gguf_path.parent()?.join(CONFIG_FILE);
    sibling.is_file().then_some((sibling, ConfigSource::Sibling))
}

pub fn parse_config(json: &str) -> Result<([u32; 26], Temperatures), String> {
    let v: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("decision config is not valid JSON: {e}"))?;
    let fmt = v.get("format");
    if fmt.and_then(|f| f.as_str()) != Some(FORMAT) {
        let shown = fmt.map(|f| f.to_string()).unwrap_or_else(|| "null".into());
        return Err(format!("decision config format is {shown}, expected \"{FORMAT}\""));
    }
    let bad_ids = || "decision config needs 26 integer letter_token_ids".to_string();
    let arr = v
        .get("letter_token_ids")
        .and_then(|a| a.as_array())
        .filter(|a| a.len() == 26)
        .ok_or_else(bad_ids)?;
    let mut ids = [0u32; 26];
    for (slot, x) in ids.iter_mut().zip(arr) {
        *slot = x
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(bad_ids)?;
    }
    let mut seen = ids.to_vec();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != 26 {
        return Err("the letter token ids are not distinct".into());
    }
    let temps = v.get("temperature_by_type");
    let t = |k: &str| {
        temps
            .and_then(|t| t.get(k))
            .and_then(|x| x.as_f64())
            .filter(|x| *x > 0.0)
            .ok_or_else(|| "decision config needs a positive temperature for noul, choice and score".to_string())
    };
    Ok((
        ids,
        Temperatures { noul: t("noul")?, choice: t("choice")?, score: t("score")? },
    ))
}

pub fn check_letters(encode: &dyn Fn(&str) -> Vec<u32>, ids: &[u32; 26]) -> Result<(), String> {
    for (i, letter) in LETTERS.chars().enumerate() {
        let enc = encode(&letter.to_string());
        if enc != [ids[i]] {
            return Err(format!(
                "letter {letter} encodes to {enc:?}, but decision config says [{}]",
                ids[i]
            ));
        }
    }
    Ok(())
}

pub const CHECK_NAMES: [&str; 7] = [
    "file_readable",
    "gguf_parse",
    "architecture_supported",
    "attention_mode",
    "decision_config_valid",
    "template_think_off",
    "letter_tokens",
];

/// `decision_config_valid` fails above this size, before reading the file.
pub const MAX_CONFIG_BYTES: u64 = 1 << 20;

pub const ENV_FORCE_CAUSAL: &str = "LAIATH_FORCE_CAUSAL_PROMPT";

#[derive(Debug, Clone, serde::Serialize)]
pub struct GateCheck {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

/// `Missing(detail)` makes `decision_config_valid` report `ok:false` with `detail`.
pub enum ConfigInput {
    Located(PathBuf, ConfigSource),
    Missing(String),
}

pub struct GateInputs<'a> {
    pub gguf_path: &'a Path,
    pub config: ConfigInput,
    pub force_causal: bool,
}

pub struct GateReport {
    pub checks: Vec<GateCheck>,
    pub model: Option<DecisionModel>,
}

impl GateReport {
    pub fn supported(&self) -> bool {
        self.checks.iter().all(|c| c.ok)
    }

    /// `"ok"` or the detail of the first failing check in `CHECK_NAMES` order.
    pub fn reason(&self) -> String {
        self.checks
            .iter()
            .find(|c| !c.ok)
            .map_or_else(|| "ok".to_string(), |c| c.detail.clone())
    }
}

/// Shared model id: UTF-8 file stem of the path as given, else `local-model`.
pub fn model_id_for_gguf(p: &Path) -> String {
    p.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model")
        .to_string()
}

pub fn force_causal_from_env() -> bool {
    laiath_diag::diag_env!("LAIATH_FORCE_CAUSAL_PROMPT").ok().as_deref() == Some("1")
}

fn missing_config_detail() -> String {
    format!("no {CONFIG_FILE} beside the GGUF and no --decision-config / {ENV_DECISION_CONFIG}")
}

fn config_input(loc: Option<&(PathBuf, ConfigSource)>) -> ConfigInput {
    match loc {
        Some((p, s)) => ConfigInput::Located(p.clone(), *s),
        None => ConfigInput::Missing(missing_config_detail()),
    }
}

pub fn load_gate(gguf_path: &Path, explicit: Option<&Path>) -> DecisionsGate {
    let loc = locate_config(explicit, gguf_path);
    let inp = GateInputs {
        gguf_path,
        config: config_input(loc.as_ref()),
        force_causal: force_causal_from_env(),
    };
    gate_from_report(loc.as_ref(), evaluate(&inp, &mut |_| {}))
}

fn gate_from_report(loc: Option<&(PathBuf, ConfigSource)>, report: GateReport) -> DecisionsGate {
    let reason = report.reason();
    log_gate(loc, &reason, report.model.as_ref().map(|m| m.mode));
    match report.model {
        Some(model) if report.checks.iter().all(|c| c.ok) => DecisionsGate::Ready(Arc::new(model)),
        _ => DecisionsGate::Unavailable(reason),
    }
}

fn log_gate(loc: Option<&(PathBuf, ConfigSource)>, reason: &str, mode: Option<DecisionMode>) {
    let ready = reason == "ok";
    let (source, config) = match loc {
        Some((p, ConfigSource::Explicit)) => ("explicit", p.display().to_string()),
        Some((p, ConfigSource::Sibling)) => ("sibling", p.display().to_string()),
        None => ("none", "-".to_string()),
    };
    if ready {
        let mode = mode.map_or("-", |m| match m {
            DecisionMode::Instant => "instant",
            DecisionMode::AutoThink => "autothink",
        });
        tracing::info!("decisions_gate enabled=true source={source} config={config} reason=ok mode={mode}");
    } else {
        tracing::warn!("decisions_gate enabled=false source={source} config={config} reason={reason}");
    }
}

/// Thin wrapper over the shared check list for an already-parsed GGUF
/// (`file_readable` / `gguf_parse` report ok "parsed in memory"); no check logic here.
fn gate_inner(
    gguf: &GgufFile,
    gguf_path: &Path,
    explicit: Option<&Path>,
    force_causal: bool,
) -> DecisionsGate {
    let loc = locate_config(explicit, gguf_path);
    let inp = GateInputs { gguf_path, config: config_input(loc.as_ref()), force_causal };
    let report = evaluate_core(&inp, Some(gguf), &mut |_| {}, &|_| {});
    gate_from_report(loc.as_ref(), report)
}

/// Runs the 7 checks in `CHECK_NAMES` order, each under `catch_unwind`; a failure
/// never stops a later check (a check whose input is missing reports it blocked).
pub fn evaluate(inp: &GateInputs, on_check: &mut dyn FnMut(&GateCheck)) -> GateReport {
    evaluate_core(inp, None, on_check, &|_| {})
}

/// `hook` is called with the check name (or `tokenizer_load`) inside its `catch_unwind`;
/// tests make it panic.
#[cfg(test)]
fn evaluate_with(
    inp: &GateInputs,
    on_check: &mut dyn FnMut(&GateCheck),
    hook: &dyn Fn(&str),
) -> GateReport {
    evaluate_core(inp, None, on_check, hook)
}

fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic".to_string());
            Err(format!("internal error: {msg}"))
        }
    }
}

fn blocked<T>(by: &str) -> Result<T, String> {
    Err(format!("not evaluated: {by} failed"))
}

fn file_readable(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    Ok(format!("{} bytes", meta.len()))
}

type ReadConfig = ([u32; 26], Temperatures, String, Option<serde_json::Value>);

fn read_config(config: &ConfigInput) -> Result<ReadConfig, String> {
    let (path, source) = match config {
        ConfigInput::Missing(detail) => return Err(detail.clone()),
        ConfigInput::Located(p, s) => (p, *s),
    };
    let meta = std::fs::metadata(path).ok().filter(|m| m.is_file());
    let Some(meta) = meta else {
        return Err(format!("explicit decision config not found: {}", path.display()));
    };
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(format!(
            "decision config {} is {} bytes, over the {MAX_CONFIG_BYTES} byte limit",
            path.display(),
            meta.len()
        ));
    }
    let read_err = |e: std::io::Error| format!("cannot read decision config {}: {e}", path.display());
    let mut json = String::new();
    std::io::Read::read_to_string(
        &mut std::io::Read::take(std::fs::File::open(path).map_err(read_err)?, MAX_CONFIG_BYTES + 1),
        &mut json,
    )
    .map_err(read_err)?;
    if json.len() as u64 > MAX_CONFIG_BYTES {
        return Err(format!(
            "decision config {} is {} bytes, over the {MAX_CONFIG_BYTES} byte limit",
            path.display(),
            json.len()
        ));
    }
    let (ids, temps) = parse_config(&json)?;
    // parse_config accepted the JSON, so this cannot fail.
    let block = serde_json::from_str::<serde_json::Value>(&json)
        .ok()
        .and_then(|v| v.get("auto_think").cloned());
    let src = match source {
        ConfigSource::Explicit => "explicit",
        ConfigSource::Sibling => "sibling",
    };
    Ok((ids, temps, format!("{src} {}", path.display()), block))
}

fn evaluate_core(
    inp: &GateInputs,
    parsed: Option<&GgufFile>,
    on_check: &mut dyn FnMut(&GateCheck),
    hook: &dyn Fn(&str),
) -> GateReport {
    let mut checks: Vec<GateCheck> = Vec::with_capacity(CHECK_NAMES.len());
    let mut emit = |name: &'static str, res: Result<String, String>| -> bool {
        let (ok, detail) = match res {
            Ok(d) => (true, d),
            Err(d) => (false, d),
        };
        let c = GateCheck { name, ok, detail };
        on_check(&c);
        checks.push(c);
        ok
    };

    // 1 file_readable
    let file_res = if parsed.is_some() {
        Ok("parsed in memory".to_string())
    } else {
        guarded(|| {
            hook("file_readable");
            file_readable(inp.gguf_path)
        })
    };
    let file_ok = emit("file_readable", file_res);

    // 2 gguf_parse [file_readable]
    let mut owned: Option<GgufFile> = None;
    let parse_res = if !file_ok {
        blocked("file_readable")
    } else if parsed.is_some() {
        Ok("parsed in memory".to_string())
    } else {
        guarded(|| {
            hook("gguf_parse");
            GgufFile::open(inp.gguf_path).map_err(|e| e.to_string())
        })
        .map(|g| {
            let d = format!("GGUF v{}, {} keys, {} tensors", g.version, g.metadata.len(), g.tensors.len());
            owned = Some(g);
            d
        })
    };
    let parse_ok = emit("gguf_parse", parse_res);
    let gguf: Option<&GgufFile> = if parse_ok { parsed.or(owned.as_ref()) } else { None };

    // 3 architecture_supported [gguf_parse]
    let arch_res = match gguf {
        None => blocked("gguf_parse"),
        Some(g) => guarded(|| {
            hook("architecture_supported");
            let arch = g.get_str("general.architecture").unwrap_or("unknown");
            if laiath_model::arches::is_supported_arch(arch) {
                Ok(format!("{arch} is a supported architecture"))
            } else {
                Err(format!(
                    "architecture {arch} is not supported (supported: {})",
                    laiath_model::arches::SUPPORTED_ARCHES.join(", ")
                ))
            }
        }),
    };
    emit("architecture_supported", arch_res);

    // 4 attention_mode [gguf_parse]: `attention.causal=false` -> Instant (bidirectional prompt, one pass);
    // absent or true -> AutoThink (causal GGUF: read, think when unsure, read again).
    let mode: Option<DecisionMode> = gguf.map(|g| {
        let arch = g.get_str("general.architecture").unwrap_or("unknown");
        if matches!(g.metadata.get(&format!("{arch}.attention.causal")), Some(GgufValue::Bool(false))) {
            DecisionMode::Instant
        } else {
            DecisionMode::AutoThink
        }
    });
    let causal_res = match (gguf, mode) {
        (Some(g), Some(m)) => guarded(|| {
            hook("attention_mode");
            let arch = g.get_str("general.architecture").unwrap_or("unknown");
            let key = format!("{arch}.attention.causal");
            match m {
                DecisionMode::Instant if inp.force_causal => Err(format!(
                    "{ENV_FORCE_CAUSAL}=1 forces causal prompt attention (attention.causal ignored); an Instant model needs bidirectional prompt attention"
                )),
                DecisionMode::Instant => Ok(format!("{key} is false: Instant mode (one pass)")),
                DecisionMode::AutoThink => {
                    Ok(format!("{key} is not false (causal GGUF): AutoThink mode (read, think when unsure, read again)"))
                }
            }
        }),
        _ => blocked("gguf_parse"),
    };
    emit("attention_mode", causal_res);

    // 5 decision_config_valid [independent of the GGUF]
    let cfg = guarded(|| {
        hook("decision_config_valid");
        read_config(&inp.config)
    });
    // The auto_think block must parse, and it only makes sense for an AutoThink model.
    let auto: Result<AutoThink, String> = match &cfg {
        Err(e) => Err(e.clone()),
        Ok((_, _, _, block)) => match (mode, block) {
            (Some(DecisionMode::Instant), Some(b)) if !b.is_null() => Err(
                "decision config has an auto_think block, but this GGUF is an Instant model (attention.causal=false)"
                    .to_string(),
            ),
            _ => parse_auto_think(block.as_ref()),
        },
    };
    emit(
        "decision_config_valid",
        match (&cfg, &auto) {
            (Ok(c), Ok(_)) => Ok(c.2.clone()),
            (_, Err(e)) => Err(e.clone()),
            (Err(e), _) => Err(e.clone()),
        },
    );

    // shared tokenizer load [gguf_parse], under its own catch_unwind
    let tok: Result<Tokenizer, String> = match gguf {
        None => blocked("gguf_parse"),
        Some(g) => guarded(|| {
            hook("tokenizer_load");
            Tokenizer::from_gguf(g).map_err(|e| format!("tokenizer load failed: {e}"))
        }),
    };

    // 6 template_think_off [gguf_parse]
    let tmpl_res = match &tok {
        Err(e) => Err(e.clone()),
        Ok(t) => guarded(|| {
            hook("template_think_off");
            let probe = t
                .render_chat_template_text(
                    &[ChatMessage::system("s"), ChatMessage::user("u")],
                    true,
                    Some(false),
                )
                .map_err(|e| format!("chat template probe failed: {e}"))?;
            if !probe.ends_with(THINK_OFF_SUFFIX) {
                return Err("chat template lacks the thinking-off assistant prefix; not a decision-model tokenizer".into());
            }
            if mode == Some(DecisionMode::AutoThink) {
                let on = t
                    .render_chat_template_text(
                        &[ChatMessage::system("s"), ChatMessage::user("u")],
                        true,
                        Some(true),
                    )
                    .map_err(|e| format!("chat template probe failed: {e}"))?;
                if !on.ends_with(THINK_OPEN) {
                    return Err("chat template lacks the thinking-on assistant prefix (<think>); AutoThink needs it".into());
                }
                return Ok("chat template has the thinking-off and thinking-on assistant prefixes".to_string());
            }
            Ok("chat template has the thinking-off assistant prefix".to_string())
        }),
    };
    emit("template_think_off", tmpl_res);

    // 7 letter_tokens [gguf_parse + decision_config_valid]
    let letters_res = match (&tok, &cfg) {
        (Err(e), _) => Err(e.clone()),
        (_, Err(_)) => blocked("decision_config_valid"),
        (Ok(t), Ok(c)) => guarded(|| {
            hook("letter_tokens");
            check_letters(&|s| t.encode(s), &c.0).map(|()| "26 letters encode to the configured ids".to_string())
        }),
    };
    emit("letter_tokens", letters_res);

    let all_ok = checks.iter().all(|c| c.ok);
    let model = match (all_ok, tok, cfg, auto, mode, &inp.config) {
        (
            true,
            Ok(tokenizer),
            Ok((letter_token_ids, temperatures, _, _)),
            Ok(auto),
            Some(mode),
            ConfigInput::Located(p, s),
        ) => {
            Some(DecisionModel {
                gguf_path: inp.gguf_path.to_path_buf(),
                cache: super::cache::DecisionCache::default(),
                identity: std::sync::OnceLock::new(),
                mode,
                auto,
                letter_token_ids,
                temperatures,
                tokenizer: Arc::new(tokenizer),
                config_path: p.clone(),
                source: *s,
            })
        }
        _ => None,
    };
    GateReport { checks, model }
}

/// In-memory Ready fixture shared by later WPs' tests.
#[doc(hidden)]
pub mod test_support {
    use super::*;
    use std::collections::HashMap;

    /// Serializes tests that set or read the process env the gate reads (`ENV_*`).
    pub static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const FIRST_LETTER_ID: u32 = 32;
    pub const LETTER_IDS: [u32; 26] = {
        let mut a = [0u32; 26];
        let mut i = 0;
        while i < 26 {
            a[i] = FIRST_LETTER_ID + i as u32;
            i += 1;
        }
        a
    };

    pub const TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}";

    pub fn gguf_with_causal(arch: &str, causal: Option<bool>) -> GgufFile {
        let mut tokens: Vec<GgufValue> =
            (0..FIRST_LETTER_ID).map(|i| GgufValue::String(format!("<f{i}>"))).collect();
        tokens.extend(LETTERS.chars().map(|c| GgufValue::String(c.to_string())));
        let mut metadata = HashMap::new();
        metadata.insert("general.architecture".into(), GgufValue::String(arch.into()));
        if let Some(c) = causal {
            metadata.insert(format!("{arch}.attention.causal"), GgufValue::Bool(c));
        }
        metadata.insert("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens));
        metadata.insert("tokenizer.ggml.merges".into(), GgufValue::Array(vec![]));
        metadata.insert("tokenizer.chat_template".into(), GgufValue::String(TEMPLATE.into()));
        GgufFile {
            path: PathBuf::from("in-memory.gguf"),
            version: 3,
            metadata,
            tensors: vec![],
            tensor_map: HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    /// The `gguf_with_causal` KV written as real GGUF v3 bytes (0 tensors).
    pub fn gguf_fixture_bytes(arch: &str, causal: Option<bool>) -> Vec<u8> {
        use laiath_model::gguf::test_support::gguf_bytes;
        let mut tokens: Vec<GgufValue> =
            (0..FIRST_LETTER_ID).map(|i| GgufValue::String(format!("<f{i}>"))).collect();
        tokens.extend(LETTERS.chars().map(|c| GgufValue::String(c.to_string())));
        let causal_key = format!("{arch}.attention.causal");
        let mut kv: Vec<(&str, GgufValue)> =
            vec![("general.architecture", GgufValue::String(arch.into()))];
        if let Some(c) = causal {
            kv.push((&causal_key, GgufValue::Bool(c)));
        }
        kv.push(("tokenizer.ggml.tokens", GgufValue::Array(tokens)));
        kv.push(("tokenizer.ggml.merges", GgufValue::Array(vec![])));
        kv.push(("tokenizer.chat_template", GgufValue::String(TEMPLATE.into())));
        gguf_bytes(&kv)
    }

    pub fn config_json() -> String {
        serde_json::json!({
            "format": FORMAT,
            "letter_token_ids": LETTER_IDS,
            "temperature_by_type": {"noul": 1.2662, "choice": 1.1103, "score": 1.1344},
        })
        .to_string()
    }

    /// Ready gate on the in-memory GGUF. Writes its config to a leaked temp dir.
    pub fn ready_gate() -> DecisionsGate {
        ready_gate_with(Some(false), None)
    }

    /// Ready AutoThink gate (causal GGUF); `auto_think` is the config's optional `auto_think` block.
    pub fn ready_autothink_gate(auto_think: Option<serde_json::Value>) -> DecisionsGate {
        ready_gate_with(Some(true), auto_think)
    }

    fn ready_gate_with(causal: Option<bool>, auto_think: Option<serde_json::Value>) -> DecisionsGate {
        let dir = tempfile_dir();
        let cfg = dir.join(CONFIG_FILE);
        let mut v: serde_json::Value = serde_json::from_str(&config_json()).expect("fixture config");
        if let Some(block) = auto_think {
            v["auto_think"] = block;
        }
        std::fs::write(&cfg, v.to_string()).expect("write fixture decision config");
        let gguf = gguf_with_causal("qwen35", causal);
        let path = dir.join("in-memory.gguf");
        std::fs::write(&path, gguf_fixture_bytes("qwen35", causal)).expect("write fixture gguf");
        gate_inner(&gguf, &path, Some(&cfg), false)
    }

    fn tempfile_dir() -> PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "laiath-decisions-fixture-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).expect("create fixture dir");
        d
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn shares_state_table() {
        use DecisionMode::{AutoThink, Instant};
        // (ready, mode, batching_on, radix_on, kv_plain, expected)
        let rows = [
            (true, Instant, true, true, true, "batched_forward"),
            (true, Instant, true, false, true, "batched_forward"),
            (true, Instant, false, true, true, "none"),
            (true, Instant, true, true, false, "none"),
            (true, AutoThink, true, true, true, "prefix_cache"),
            (true, AutoThink, false, true, true, "prefix_cache"),
            (true, AutoThink, true, false, true, "none"),
            (true, AutoThink, true, true, false, "prefix_cache"),
            (false, Instant, true, true, true, "none"),
            (false, AutoThink, true, true, true, "none"),
        ];
        for (ready, mode, b, r, kv, want) in rows {
            assert_eq!(shares_state(ready, mode, b, r, kv), want, "{ready} {mode:?} {b} {r} {kv}");
        }
        assert_eq!(parse_batched(None), Ok(true));
        assert_eq!(parse_batched(Some(" OFF ")), Ok(false));
        assert!(parse_batched(Some("maybe")).is_err());
        println!("SHARES_STATE_TABLE rows={}", rows.len());
    }

    fn reason(g: &DecisionsGate) -> &str {
        match g {
            DecisionsGate::Ready(_) => "READY",
            DecisionsGate::Unavailable(r) => r,
        }
    }

    const SHIPPED_4B: &str = r#"{"format":"lodestar-letter-readout-v1","letter_token_ids":[32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57],"temperature_by_type":{"noul":1.2662,"choice":1.1103,"score":1.1344},"max_options_per_pass":26,"wide_choice":{"group":25,"keep":3,"residual":0.001},"prompt_attention":"bidirectional"}"#;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_locate_explicit_sibling_none() {
        let d = tempfile::tempdir().unwrap();
        let gguf = d.path().join("m.gguf");
        assert!(locate_config(None, &gguf).is_none());
        std::fs::write(d.path().join(CONFIG_FILE), "{}").unwrap();
        let (p, s) = locate_config(None, &gguf).unwrap();
        assert_eq!((p, s), (d.path().join(CONFIG_FILE), ConfigSource::Sibling));
        let ex = d.path().join("other.json");
        let (p, s) = locate_config(Some(&ex), &gguf).unwrap();
        assert_eq!((p, s), (ex, ConfigSource::Explicit));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_locate_explicit_missing_does_not_fall_back() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join(CONFIG_FILE), "{}").unwrap();
        let ex = d.path().join("missing.json");
        let g = gate_inner(
            &gguf_with_causal("qwen35", Some(false)),
            &d.path().join("m.gguf"),
            Some(&ex),
            false,
        );
        assert!(reason(&g).contains("explicit decision config not found"), "{}", reason(&g));
    }

    #[cfg(unix)]
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_locate_symlinked_gguf_uses_link_dir() {
        let real = tempfile::tempdir().unwrap();
        let link_dir = tempfile::tempdir().unwrap();
        let target = real.path().join("m.gguf");
        std::fs::write(&target, "x").unwrap();
        let link = link_dir.path().join("m.gguf");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(locate_config(None, &link).is_none());
        std::fs::write(link_dir.path().join(CONFIG_FILE), "{}").unwrap();
        assert_eq!(
            locate_config(None, &link).unwrap().0,
            link_dir.path().join(CONFIG_FILE)
        );
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_parse_valid_shipped_4b() {
        let (ids, t) = parse_config(SHIPPED_4B).unwrap();
        assert_eq!(ids, LETTER_IDS);
        assert_eq!(t, Temperatures { noul: 1.2662, choice: 1.1103, score: 1.1344 });
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_parse_invalid_arms() {
        let with = |f: &dyn Fn(&mut serde_json::Value)| {
            let mut v: serde_json::Value = serde_json::from_str(SHIPPED_4B).unwrap();
            f(&mut v);
            parse_config(&v.to_string()).unwrap_err()
        };
        assert!(parse_config("not json").unwrap_err().contains("not valid JSON"));
        assert!(with(&|v| v["format"] = "x".into()).contains("format"));
        assert!(with(&|v| { v.as_object_mut().unwrap().remove("format"); }).contains("format"));
        assert!(with(&|v| v["letter_token_ids"] = serde_json::json!([1, 2])).contains("26 integer"));
        assert!(with(&|v| v["letter_token_ids"][3] = "a".into()).contains("26 integer"));
        assert!(with(&|v| v["letter_token_ids"][3] = (-1).into()).contains("26 integer"));
        assert!(with(&|v| v["letter_token_ids"][3] = 32.into()).contains("distinct"));
        assert!(with(&|v| v["temperature_by_type"]["noul"] = 0.0.into()).contains("positive temperature"));
        assert!(with(&|v| v["temperature_by_type"]["score"] = "x".into()).contains("positive temperature"));
        assert!(with(&|v| { v.as_object_mut().unwrap().remove("temperature_by_type"); }).contains("positive temperature"));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_letters_ok_multi_token_wrong_id() {
        let ids = LETTER_IDS;
        let ok = |s: &str| vec![ids[(s.as_bytes()[0] - b'A') as usize]];
        assert!(check_letters(&ok, &ids).is_ok());
        let multi = |s: &str| if s == "C" { vec![1, 2] } else { ok(s) };
        assert!(check_letters(&multi, &ids).unwrap_err().contains("letter C"));
        let wrong = |s: &str| if s == "Z" { vec![999] } else { ok(s) };
        assert!(check_letters(&wrong, &ids).unwrap_err().contains("letter Z"));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_gate_causal_true_missing_and_forced() {
        let d = tempfile::tempdir().unwrap();
        let cfg = d.path().join(CONFIG_FILE);
        std::fs::write(&cfg, config_json()).unwrap();
        let p = d.path().join("m.gguf");
        let run = |causal, force| {
            gate_inner(&gguf_with_causal("qwen35", causal), &p, Some(&cfg), force)
        };
        // A causal GGUF (key true or absent) is an AutoThink model; only an Instant one is refused by force-causal.
        assert_eq!(reason(&run(Some(true), false)), "READY");
        assert_eq!(reason(&run(None, false)), "READY");
        assert!(reason(&run(Some(false), true)).contains(ENV_FORCE_CAUSAL));
        assert_eq!(reason(&run(Some(false), false)), "READY");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn config_gate_mode_follows_attention_causal() {
        let d = tempfile::tempdir().unwrap();
        let cfg = d.path().join(CONFIG_FILE);
        std::fs::write(&cfg, config_json()).unwrap();
        let p = d.path().join("m.gguf");
        let mode = |causal| match gate_inner(&gguf_with_causal("qwen35", causal), &p, Some(&cfg), false) {
            DecisionsGate::Ready(m) => m.mode,
            DecisionsGate::Unavailable(r) => panic!("{r}"),
        };
        assert_eq!(mode(Some(false)), DecisionMode::Instant);
        assert_eq!(mode(Some(true)), DecisionMode::AutoThink);
        assert_eq!(mode(None), DecisionMode::AutoThink);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn config_auto_think_block() {
        use serde_json::json;
        assert_eq!(parse_auto_think(None).unwrap(), AutoThink::release());
        assert_eq!(parse_auto_think(Some(&json!({}))).unwrap(), AutoThink::release());
        let a = parse_auto_think(Some(&json!({
            "think_mode": "never", "gate": 0.9, "mix": 0.5, "budget": 2048, "prefix": "", "tail_chars": 0,
            "chunk_tokens": 512, "think_temperature": {"choice": 1.2}, "sampling": {"top_k": 40}
        })))
        .unwrap();
        assert_eq!((a.think_mode, a.gate, a.mix, a.budget, a.tail_chars, a.chunk_tokens), (ThinkMode::Never, 0.9, 0.5, 2048, 0, 512));
        assert_eq!(a.think_temperature, Temperatures { noul: 1.0, choice: 1.2, score: 1.0 });
        assert_eq!(a.sampling, Sampling { temperature: 0.6, top_p: 0.95, top_k: 40 });
        for bad in [
            json!({"gate": 1.5}), json!({"budget": 0}), json!({"budget": 1.5}), json!({"gates": 0.5}),
            json!({"think_mode": "sometimes"}), json!({"think_temperature": {"rank": 1.0}}),
            json!({"sampling": {"temperature": 0}}), json!({"sampling": {"seed": 1}}), json!("x"),
        ] {
            assert!(parse_auto_think(Some(&bad)).is_err(), "{bad}");
        }
        assert!(parse_auto_think(Some(&json!({"gates": 1}))).unwrap_err().contains("unknown auto_think settings"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn config_gate_auto_think_block_only_for_causal() {
        let d = tempfile::tempdir().unwrap();
        let cfg = d.path().join(CONFIG_FILE);
        let mut v: serde_json::Value = serde_json::from_str(&config_json()).unwrap();
        v["auto_think"] = serde_json::json!({"gate": 0.9});
        std::fs::write(&cfg, v.to_string()).unwrap();
        let p = d.path().join("m.gguf");
        let gate = |causal| gate_inner(&gguf_with_causal("qwen35", causal), &p, Some(&cfg), false);
        assert!(reason(&gate(Some(false))).contains("auto_think block"));
        match gate(Some(true)) {
            DecisionsGate::Ready(m) => assert_eq!(m.auto.gate, 0.9),
            DecisionsGate::Unavailable(r) => panic!("{r}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_gate_no_config_is_unavailable() {
        let d = tempfile::tempdir().unwrap();
        let g = gate_inner(&gguf_with_causal("qwen35", Some(false)), &d.path().join("m.gguf"), None, false);
        assert!(reason(&g).contains("no decision_config.json"));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_gate_ready_fixture() {
        match ready_gate() {
            DecisionsGate::Ready(m) => {
                assert_eq!(m.letter_token_ids, LETTER_IDS);
                assert_eq!(m.temperatures.choice, 1.1103);
            }
            DecisionsGate::Unavailable(r) => panic!("fixture not ready: {r}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn config_gate_real() {
        let Ok(gguf) = std::env::var("LAIATH_TEST_GGUF_DECISION_4B") else { return };
        let Ok(cfg) = std::env::var("LAIATH_TEST_DECISION_CONFIG_4B") else { return };
        match load_gate(Path::new(&gguf), Some(Path::new(&cfg))) {
            DecisionsGate::Ready(_) => {
                println!("GATE_REAL model=4b enabled=true letters=26 source=explicit")
            }
            DecisionsGate::Unavailable(r) => panic!("real gate unavailable: {r}"),
        }
    }

    // ---- shared check list (WP2) ----

    fn write_gguf(dir: &Path, arch: &str, causal: Option<bool>) -> PathBuf {
        let p = dir.join("m.gguf");
        std::fs::write(&p, gguf_fixture_bytes(arch, causal)).unwrap();
        p
    }

    fn write_cfg(dir: &Path, body: &str) -> ConfigInput {
        let p = dir.join(CONFIG_FILE);
        std::fs::write(&p, body).unwrap();
        ConfigInput::Located(p, ConfigSource::Explicit)
    }

    fn good_cfg(dir: &Path) -> ConfigInput {
        write_cfg(dir, &config_json())
    }

    fn run(gguf: &Path, config: ConfigInput, force: bool) -> GateReport {
        evaluate(&GateInputs { gguf_path: gguf, config, force_causal: force }, &mut |_| {})
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gate_checks_independence_table() {
        const T: bool = true;
        const F: bool = false;
        let d = tempfile::tempdir().unwrap();
        let dir = d.path();
        let mut swapped: serde_json::Value = serde_json::from_str(&config_json()).unwrap();
        swapped["letter_token_ids"].as_array_mut().unwrap().swap(0, 1);
        let oversize = "x".repeat(MAX_CONFIG_BYTES as usize + 1);
        let not_gguf = dir.join("not.gguf");
        std::fs::write(&not_gguf, b"definitely not a gguf file").unwrap();
        // general.alignment = 0 is a real parser trigger (would divide by zero in align_up)
        let align0 = dir.join("align0.gguf");
        std::fs::write(
            &align0,
            laiath_model::gguf::test_support::gguf_bytes(&[
                ("general.architecture", laiath_model::gguf::GgufValue::String("qwen35".into())),
                ("general.alignment", laiath_model::gguf::GgufValue::U32(0)),
            ]),
        )
        .unwrap();
        let sub = |n: &str| {
            let p = dir.join(n);
            std::fs::create_dir_all(&p).unwrap();
            p
        };
        let ok_gguf = write_gguf(&sub("ok"), "qwen35", Some(false));
        let causal_gguf = write_gguf(&sub("causal"), "qwen35", Some(true));
        let clip_gguf = write_gguf(&sub("clip"), "clip", Some(false));
        let missing = dir.join("missing.gguf");
        let c = |n: &str, body: &str| write_cfg(&sub(n), body);

        // (label, report, expected ok per CHECK_NAMES, indexes whose detail must be "not evaluated:")
        let rows: Vec<(&str, GateReport, [bool; 7], &[usize])> = vec![
            ("file missing", run(&missing, good_cfg(&sub("c1")), false), [F, F, F, F, T, F, F], &[1, 2, 3, 5, 6]),
            ("non-gguf", run(&not_gguf, good_cfg(&sub("c2")), false), [T, F, F, F, T, F, F], &[2, 3, 5, 6]),
            ("alignment 0", run(&align0, good_cfg(&sub("c3")), false), [T, F, F, F, T, F, F], &[2, 3, 5, 6]),
            ("causal gguf (AutoThink)", run(&causal_gguf, good_cfg(&sub("c4")), false), [T; 7], &[]),
            ("unknown arch", run(&clip_gguf, good_cfg(&sub("c5")), false), [T, T, F, T, T, T, T], &[]),
            ("no config", run(&ok_gguf, ConfigInput::Missing("none here".into()), false), [T, T, T, T, F, T, F], &[6]),
            ("corrupt config", run(&ok_gguf, c("c6", "{not json"), false), [T, T, T, T, F, T, F], &[6]),
            ("config too big", run(&ok_gguf, c("c7", &oversize), false), [T, T, T, T, F, T, F], &[6]),
            ("letter mismatch", run(&ok_gguf, c("c8", &swapped.to_string()), false), [T, T, T, T, T, T, F], &[]),
            ("force causal", run(&ok_gguf, good_cfg(&sub("c9")), true), [T, T, T, F, T, T, T], &[]),
            ("all good", run(&ok_gguf, good_cfg(&sub("c10")), false), [T; 7], &[]),
        ];
        for (label, rep, expect, blocked_idx) in &rows {
            let names: Vec<&str> = rep.checks.iter().map(|c| c.name).collect();
            assert_eq!(names, CHECK_NAMES, "{label}");
            let oks: Vec<bool> = rep.checks.iter().map(|c| c.ok).collect();
            assert_eq!(oks, expect, "{label}: {:?}", rep.checks);
            for (i, c) in rep.checks.iter().enumerate() {
                if blocked_idx.contains(&i) {
                    assert!(c.detail.starts_with("not evaluated:"), "{label} {}: {}", c.name, c.detail);
                } else if !c.ok {
                    assert!(!c.detail.starts_with("not evaluated:"), "{label} {}: {}", c.name, c.detail);
                }
            }
            assert_eq!(rep.model.is_some(), rep.supported(), "{label}");
            assert_eq!(rep.supported(), expect.iter().all(|b| *b), "{label}");
        }
        assert_eq!(rows[10].1.reason(), "ok");
        assert!(rows[1].1.checks[1].detail.contains("magic"), "{}", rows[1].1.checks[1].detail);
        assert!(rows[7].1.checks[4].detail.contains("byte limit"));
        assert!(rows[4].1.checks[2].detail.contains("clip"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gate_checks_panic_is_ok_false() {
        let d = tempfile::tempdir().unwrap();
        let gguf = write_gguf(d.path(), "qwen35", Some(false));
        let inp = GateInputs { gguf_path: &gguf, config: good_cfg(d.path()), force_causal: false };
        let mut seen = Vec::new();
        let rep = evaluate_with(
            &inp,
            &mut |c| seen.push(c.name),
            &|n| {
                if n == "architecture_supported" {
                    panic!("boom");
                }
            },
        );
        assert_eq!(rep.checks.len(), 7);
        assert_eq!(seen, CHECK_NAMES);
        let arch = &rep.checks[2];
        assert!(!arch.ok && arch.detail.starts_with("internal error"), "{}", arch.detail);
        assert!(arch.detail.contains("boom"));
        assert!(rep.checks[3].ok && rep.checks[6].ok);
        assert!(rep.model.is_none());
    }

    /// The decision tokenizer is `Tokenizer::from_gguf` (vocab, merges and chat template are GGUF metadata; no external
    /// tokenizer file is read), so the GGUF digest in `identity()` already covers it: change a vocab entry and the identity
    /// changes, leave the files alone and it does not.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn identity_follows_the_tokenizer_in_the_gguf() {
        let identity = |patch: bool| {
            let d = tempfile::tempdir().unwrap();
            let gguf = write_gguf(d.path(), "qwen35", Some(false));
            if patch {
                let mut bytes = std::fs::read(&gguf).unwrap();
                let at = bytes.windows(4).position(|w| w == b"<f5>").expect("vocab entry in the fixture");
                bytes[at + 1] = b'g';
                std::fs::write(&gguf, bytes).unwrap();
            }
            let rep = run(&gguf, good_cfg(d.path()), false);
            rep.model.expect("gate ready").identity().unwrap().to_string()
        };
        assert_eq!(identity(false), identity(false), "unchanged tokenizer, unchanged identity");
        assert_ne!(identity(false), identity(true), "a changed vocab entry changes the identity");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gate_checks_tokenizer_panic_fails_both() {
        let d = tempfile::tempdir().unwrap();
        let gguf = write_gguf(d.path(), "qwen35", Some(false));
        let inp = GateInputs { gguf_path: &gguf, config: good_cfg(d.path()), force_causal: false };
        let rep = evaluate_with(&inp, &mut |_| {}, &|n| {
            if n == "tokenizer_load" {
                panic!("tok boom");
            }
        });
        assert_eq!(rep.checks.len(), 7);
        for i in [5, 6] {
            let c = &rep.checks[i];
            assert!(!c.ok && c.detail.starts_with("internal error"), "{}: {}", c.name, c.detail);
        }
        assert!(rep.checks[..5].iter().all(|c| c.ok));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_gate_ready_and_reason() {
        let _g = test_support::ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let d = tempfile::tempdir().unwrap();
        let gguf = write_gguf(d.path(), "qwen35", Some(false));
        let cfg = d.path().join(CONFIG_FILE);
        std::fs::write(&cfg, config_json()).unwrap();
        assert!(matches!(load_gate(&gguf, Some(&cfg)), DecisionsGate::Ready(_)));
        // sibling config
        assert!(matches!(load_gate(&gguf, None), DecisionsGate::Ready(_)));
        // missing config: startup detail text unchanged
        let d2 = tempfile::tempdir().unwrap();
        let g2 = write_gguf(d2.path(), "qwen35", Some(false));
        let g = load_gate(&g2, None);
        assert!(reason(&g).contains("no decision_config.json beside the GGUF and no --decision-config / LAIATH_DECISION_CONFIG"), "{}", reason(&g));
        // missing GGUF file
        let g = load_gate(&d.path().join("nope.gguf"), Some(&cfg));
        assert!(reason(&g).contains("cannot stat"), "{}", reason(&g));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_gate_unknown_arch_unavailable() {
        let d = tempfile::tempdir().unwrap();
        let gguf = write_gguf(d.path(), "clip", Some(false));
        let cfg = d.path().join(CONFIG_FILE);
        std::fs::write(&cfg, config_json()).unwrap();
        let g = load_gate(&gguf, Some(&cfg));
        let rep = run(
            &gguf,
            ConfigInput::Located(cfg.clone(), ConfigSource::Explicit),
            force_causal_from_env(),
        );
        assert_eq!(reason(&g), rep.reason());
        assert!(reason(&g).contains("clip"), "{}", reason(&g));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn model_id_for_gguf_stem_and_fallback() {
        assert_eq!(model_id_for_gguf(Path::new("/a/b/Foo-Q4.gguf")), "Foo-Q4");
        assert_eq!(model_id_for_gguf(Path::new("rel/x.y.gguf")), "x.y");
        assert_eq!(model_id_for_gguf(Path::new("/")), "local-model");
        assert_eq!(model_id_for_gguf(Path::new("")), "local-model");
        #[cfg(unix)]
        {
            let d = tempfile::tempdir().unwrap();
            let target = d.path().join("real-name.gguf");
            std::fs::write(&target, "x").unwrap();
            let link = d.path().join("alias.gguf");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert_eq!(model_id_for_gguf(&link), "alias");
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::test_support::*;
    use super::*;

    macro_rules! t1 {
        ($($item:item)*) => {$(
            #[laiath_test_macros::laiath_test(
                wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
                model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
                judgment = "deterministic-assert"
            )]
            #[test]
            $item
        )*};
    }

    t1! {
        fn cov_decision_mode_name_and_model_accessors() {
            assert_eq!(DecisionMode::Instant.name(), "instant");
            assert_eq!(DecisionMode::AutoThink.name(), "autothink");
            let DecisionsGate::Ready(m) = ready_gate() else { panic!("fixture gate must be Ready") };
            assert_eq!(m.identity_if_ready(), None, "not computed yet");
            let id = m.identity().expect("identity").to_string();
            assert_eq!(m.identity_if_ready(), Some(id.as_str()));
            let fp = m.settings_fingerprint();
            assert!(fp.starts_with("Instant|"), "{fp}");
            assert!(fp.contains("32, 33"), "{fp}");
        }
    }

    t1! {
        fn cov_guarded_panic_payload_kinds() {
            let lit = guarded::<()>(|| panic!("lit"));
            assert_eq!(lit.unwrap_err(), "internal error: lit");
            let fmt = guarded::<()>(|| panic!("{}", 7));
            assert_eq!(fmt.unwrap_err(), "internal error: 7");
            let other = guarded::<()>(|| std::panic::panic_any(5u8));
            assert_eq!(other.unwrap_err(), "internal error: panic");
            assert_eq!(guarded(|| Ok(1)).unwrap(), 1);
        }
    }

    t1! {
        fn cov_read_config_unreadable_utf8() {
            let d = tempfile::tempdir().unwrap();
            let p = d.path().join(CONFIG_FILE);
            std::fs::write(&p, [0xffu8, 0xfe, 0xfd]).unwrap();
            let e = read_config(&ConfigInput::Located(p, ConfigSource::Explicit)).unwrap_err();
            assert!(e.contains("cannot read decision config"), "{e}");
        }
    }
}
