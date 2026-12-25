// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/decisions` request validation and error envelope (plan C-3, DA-7).
//!
//! Operates on `serde_json::Value` so type errors produce their messages and `param`s.

use std::collections::HashSet;

use super::cache::{self, CacheSpec};

use serde_json::{json, Value};

/// Python `str.isspace()`: Rust `is_whitespace()` plus U+001C..U+001F.
pub(crate) fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub const MAX_CHOICES: usize = 26;
pub const MAX_LEVELS: usize = 10;
pub const OPENAI_MAX_QUESTIONS: usize = 400;
/// Default `decisions_max_questions`.
pub const MAX_QUESTIONS: usize = 32;

const INVALID: &str = "invalid_request_error";

#[derive(Debug, Clone, PartialEq)]
pub struct DecisionError {
    pub status: u16,
    pub message: String,
    pub kind: &'static str,
    pub param: Option<String>,
    pub code: String,
}

impl DecisionError {
    /// The same error naming the request field that caused it (`questions[i]` for a per-question failure).
    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn to_json(&self) -> Value {
        json!({"error": {
            "message": self.message, "type": self.kind, "param": self.param, "code": self.code,
        }})
    }
}

impl std::fmt::Display for DecisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for DecisionError {}

#[cfg(feature = "http")]
impl axum::response::IntoResponse for DecisionError {
    fn into_response(self) -> axum::response::Response {
        let status = axum::http::StatusCode::from_u16(self.status)
            .unwrap_or(axum::http::StatusCode::INTERNAL_SERVER_ERROR);
        (status, axum::Json(self.to_json())).into_response()
    }
}

/// `code` defaults to the type.
pub fn invalid_request(msg: impl Into<String>, param: &str, code: Option<&str>) -> DecisionError {
    DecisionError {
        status: 400,
        message: msg.into(),
        kind: INVALID,
        param: Some(param.to_string()),
        code: code.unwrap_or(INVALID).to_string(),
    }
}

/// A request field the server understands but whose value is not acceptable (`x_coalesce_check`): 422.
pub fn unprocessable(msg: impl Into<String>, param: &str) -> DecisionError {
    DecisionError { status: 422, ..invalid_request(msg, param, None) }
}

pub fn capability_unsupported(msg: impl Into<String>, param: &str) -> DecisionError {
    DecisionError {
        status: 409,
        message: msg.into(),
        kind: "capability_unsupported",
        param: Some(param.to_string()),
        code: "capability_unsupported".into(),
    }
}

pub fn model_not_found(model: &str) -> DecisionError {
    DecisionError {
        status: 404,
        message: format!("The model `{model}` does not exist."),
        kind: "not_found",
        param: Some("model".into()),
        code: "model_not_found".into(),
    }
}

pub fn backend_error(msg: impl Into<String>, status: u16) -> DecisionError {
    DecisionError {
        status,
        message: msg.into(),
        kind: "backend_error",
        param: None,
        code: "backend_error".into(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QType {
    Predicate,
    Choice,
    Score,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ChoiceValue {
    Str(String),
    Bool(bool),
}

impl ChoiceValue {
    pub fn to_json(&self) -> Value {
        match self {
            ChoiceValue::Str(s) => Value::String(s.clone()),
            ChoiceValue::Bool(b) => Value::Bool(*b),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub value: ChoiceValue,
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    pub label: String,
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub qtype: QType,
    pub name: Option<String>,
    pub instructions: String,
    pub choices: Vec<Choice>,
    pub levels: Vec<Level>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRequest {
    pub model: String,
    pub state: String,
    pub questions: Vec<Question>,
    /// `think`: `false` when the request asked for `"never"` (one-pass read-out only). Only an AutoThink
    /// model has anything to turn off; an Instant model never thinks.
    pub allow_think: bool,
    /// The `cache` object, when the request had one.
    pub cache: Option<CacheRequest>,
    /// The `x_coalesce_check` object (MS1 sends it only for merged requests).
    pub coalesce_check: Option<CoalesceCheck>,
}

/// What a coalescing client believes it is talking to; compared with the served model before any work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalesceCheck {
    pub model_revision: String,
    /// `"instant"` or `"autothink"`.
    pub mode: String,
    pub questions: u64,
    /// Optional: the `X-Laiath-Tenant` header value the client sent on the same request (`""` for none).
    pub tenant: Option<String>,
    /// Optional: lowercase hex sha256 of the UTF-8 bytes of the request `input` string, exactly as received.
    pub state_digest: Option<String>,
}

/// What the request asked of the exact result cache. Only `scope: "tenant"` is served; `none` is no caching, and
/// `request` and `session` are understood but not offered, so they are answered as `none` and the receipt says why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheRequest {
    pub scope: String,
    /// The TTL asked for (the default when the request named none).
    pub ttl_s: u64,
    /// The cache spec, only for `scope: "tenant"` with every required version tag (`None` there = `versions_missing`).
    pub spec: Option<CacheSpec>,
}

fn bad(msg: &str, param: &str) -> DecisionError {
    invalid_request(msg, param, None)
}

fn opt_str(v: Option<&Value>, param: &str) -> Result<Option<String>, DecisionError> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(bad(&format!("'{param}' must be a string."), param)),
    }
}

fn input_text(raw: &Value) -> Result<String, DecisionError> {
    if let Value::String(s) = raw {
        return Ok(s.clone());
    }
    let msgs = match raw {
        Value::Array(a) if !a.is_empty() => a,
        _ => return Err(bad("'input' must be a string or a non-empty array of messages.", "input")),
    };
    let mut parts: Vec<String> = Vec::new();
    for (i, msg) in msgs.iter().enumerate() {
        let p = format!("input[{i}]");
        let obj = match msg.as_object() {
            Some(o) if o.get("role").unwrap_or(&json!("user")) == "user" => o,
            _ => return Err(bad("Only user messages are supported in 'input'.", &p)),
        };
        match obj.get("content") {
            Some(Value::String(s)) => parts.push(s.clone()),
            Some(Value::Array(content)) => {
                for (j, part) in content.iter().enumerate() {
                    let pp = format!("{p}.content[{j}]");
                    let kind = part.get("type").and_then(Value::as_str);
                    match kind {
                        Some("input_text") => match part.get("text") {
                            Some(Value::String(t)) => parts.push(t.clone()),
                            _ => return Err(bad("'text' must be a string.", &format!("{pp}.text"))),
                        },
                        Some("input_image") => {
                            return Err(capability_unsupported(
                                "Image inputs are not supported by this deployment's /v1/decisions yet.",
                                &pp,
                            ))
                        }
                        _ => {
                            return Err(bad("Content part type must be 'input_text'.", &format!("{pp}.type")))
                        }
                    }
                }
            }
            _ => {
                return Err(bad(
                    "'content' must be a string or an array of content parts.",
                    &format!("{p}.content"),
                ))
            }
        }
    }
    Ok(parts.join("\n\n"))
}

fn choice_options(q: &serde_json::Map<String, Value>, p: &str) -> Result<Vec<Choice>, DecisionError> {
    let raw = match q.get("choices") {
        Some(Value::Array(a)) if a.len() >= 2 => a,
        _ => return Err(bad("'choices' must be an array of at least 2 choices.", &format!("{p}.choices"))),
    };
    if raw.len() > MAX_CHOICES {
        return Err(invalid_request(
            format!(
                "This deployment reads at most {MAX_CHOICES} choices per question (got {}); OpenAI allows up to 255.",
                raw.len()
            ),
            &format!("{p}.choices"),
            Some("too_many_choices"),
        ));
    }
    let mut out: Vec<Choice> = Vec::new();
    let mut seen: HashSet<ChoiceValue> = HashSet::new();
    for (k, c) in raw.iter().enumerate() {
        let cp = format!("{p}.choices[{k}]");
        let obj = match c.as_object() {
            Some(o) if o.contains_key("value") => o,
            _ => return Err(bad("Each choice must be an object with a 'value'.", &cp)),
        };
        let vp = format!("{cp}.value");
        let v = match &obj["value"] {
            Value::String(s) => ChoiceValue::Str(s.clone()),
            Value::Bool(b) => ChoiceValue::Bool(*b),
            _ => return Err(bad("'value' must be a string or a boolean.", &vp)),
        };
        if !seen.insert(v.clone()) {
            return Err(bad("Choice values must be unique.", &vp));
        }
        if let ChoiceValue::Str(s) = &v {
            if s.chars().all(py_space) {
                return Err(bad("A string choice value must not be empty.", &vp));
            }
            if s.contains('\n') || s.contains('\r') || s.chars().count() > 200 {
                return Err(bad("A choice value must be a single line of at most 200 characters.", &vp));
            }
        }
        out.push(Choice { value: v, description: opt_str(obj.get("description"), &format!("{cp}.description"))? });
    }
    let rendered: HashSet<String> = out
        .iter()
        .map(|c| match &c.value {
            ChoiceValue::Bool(b) => (if *b { "true" } else { "false" }).to_string(),
            ChoiceValue::Str(s) => s.trim_matches(py_space).to_lowercase(),
        })
        .collect();
    if rendered.len() != out.len() {
        return Err(bad(
            "Choice values must stay distinct when written as text (a boolean and the string 'true'/'false' collide).",
            &format!("{p}.choices"),
        ));
    }
    Ok(out)
}

fn score_levels(q: &serde_json::Map<String, Value>, p: &str) -> Result<Vec<Level>, DecisionError> {
    let raw = match q.get("levels") {
        Some(Value::Array(a)) if a.len() >= 2 => a,
        _ => return Err(bad("'levels' must be an array of at least 2 levels.", &format!("{p}.levels"))),
    };
    if raw.len() > MAX_LEVELS {
        return Err(invalid_request(
            format!(
                "This deployment reads at most {MAX_LEVELS} score levels per question (got {}).",
                raw.len()
            ),
            &format!("{p}.levels"),
            Some("too_many_levels"),
        ));
    }
    let mut out = Vec::new();
    for (k, lv) in raw.iter().enumerate() {
        let lp = format!("{p}.levels[{k}]");
        let label = match lv.get("label") {
            Some(Value::String(s)) if !s.chars().all(py_space) => s.clone(),
            _ => return Err(bad("Each level needs a non-empty string 'label'.", &format!("{lp}.label"))),
        };
        out.push(Level { label, description: opt_str(lv.get("description"), &format!("{lp}.description"))? });
    }
    Ok(out)
}

pub fn parse(body: &serde_json::Map<String, Value>, max_questions: usize) -> Result<DecisionRequest, DecisionError> {
    let model = match body.get("model") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err(bad("Missing required field 'model'.", "model")),
    };
    let input = body.get("input").ok_or_else(|| bad("Missing required field 'input'.", "input"))?;
    let state = input_text(input)?;
    let raw_qs = match body.get("questions") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => return Err(bad("'questions' must be a non-empty array.", "questions")),
    };
    if raw_qs.len() > max_questions.min(OPENAI_MAX_QUESTIONS) {
        return Err(invalid_request(
            format!(
                "This deployment accepts at most {max_questions} questions per request (got {}); OpenAI allows up to {OPENAI_MAX_QUESTIONS}.",
                raw_qs.len()
            ),
            "questions",
            Some("too_many_questions"),
        ));
    }
    let mut questions = Vec::new();
    for (i, q) in raw_qs.iter().enumerate() {
        let p = format!("questions[{i}]");
        let q = q.as_object().ok_or_else(|| bad("Each question must be an object.", &p))?;
        let qtype = match q.get("type").and_then(Value::as_str) {
            Some("predicate") => QType::Predicate,
            Some("choice") => QType::Choice,
            Some("score") => QType::Score,
            _ => return Err(bad("'type' must be one of predicate, choice, score.", &format!("{p}.type"))),
        };
        let ins = match q.get("instructions") {
            Some(Value::String(s)) => s.clone(),
            _ => {
                return Err(bad(
                    "'instructions' is required and must be a string.",
                    &format!("{p}.instructions"),
                ))
            }
        };
        let name = opt_str(q.get("name"), &format!("{p}.name"))?;
        let (mut choices, mut levels) = (Vec::new(), Vec::new());
        match qtype {
            QType::Predicate => {}
            QType::Choice => {
                if ins.chars().all(py_space) {
                    return Err(bad(
                        "'instructions' must not be empty for a choice question.",
                        &format!("{p}.instructions"),
                    ));
                }
                choices = choice_options(q, &p)?;
            }
            QType::Score => {
                if ins.chars().all(py_space) {
                    return Err(bad(
                        "'instructions' must not be empty for a score question.",
                        &format!("{p}.instructions"),
                    ));
                }
                levels = score_levels(q, &p)?;
            }
        }
        questions.push(Question { qtype, name, instructions: ins, choices, levels });
    }
    let allow_think = match body.get("think") {
        None | Some(Value::Null) => true,
        Some(Value::String(t)) if t == "auto" => true,
        Some(Value::String(t)) if t == "never" => false,
        Some(_) => return Err(bad("'think' must be \"auto\" or \"never\".", "think")),
    };
    let cache = parse_cache(body.get("cache"))?;
    let coalesce_check = parse_coalesce_check(body.get("x_coalesce_check"))?;
    Ok(DecisionRequest { model, state, questions, allow_think, cache, coalesce_check })
}

/// `x_coalesce_check`: `{model_revision: string, mode: "instant"|"autothink", questions: integer >= 1, tenant?: string,
/// state_digest?: string}`; anything else
/// (unknown or missing key, wrong type, unknown mode) is a 422 naming `x_coalesce_check.<field>`.
fn parse_coalesce_check(raw: Option<&Value>) -> Result<Option<CoalesceCheck>, DecisionError> {
    let obj = match raw {
        None => return Ok(None),
        Some(Value::Object(o)) => o,
        Some(_) => return Err(unprocessable("'x_coalesce_check' must be an object.", "x_coalesce_check")),
    };
    const KEYS: [&str; 5] = ["model_revision", "mode", "questions", "tenant", "state_digest"];
    if let Some(k) = obj.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(unprocessable(
            format!("Unknown field '{k}' in 'x_coalesce_check' (known: model_revision, mode, questions, tenant, state_digest)."),
            &format!("x_coalesce_check.{k}"),
        ));
    }
    let p = |f: &str| format!("x_coalesce_check.{f}");
    let model_revision = match obj.get("model_revision") {
        Some(Value::String(s)) => s.clone(),
        _ => return Err(unprocessable("'x_coalesce_check.model_revision' is required and must be a string.", &p("model_revision"))),
    };
    let mode = match obj.get("mode") {
        Some(Value::String(s)) if s == "instant" || s == "autothink" => s.clone(),
        _ => return Err(unprocessable("'x_coalesce_check.mode' must be \"instant\" or \"autothink\".", &p("mode"))),
    };
    let questions = match obj.get("questions").and_then(Value::as_u64) {
        Some(n) if n >= 1 => n,
        _ => return Err(unprocessable("'x_coalesce_check.questions' is required and must be an integer >= 1.", &p("questions"))),
    };
    let opt_string = |f: &str| match obj.get(f) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(unprocessable(format!("'x_coalesce_check.{f}' must be a string."), &p(f))),
    };
    let tenant = opt_string("tenant")?;
    let state_digest = opt_string("state_digest")?;
    Ok(Some(CoalesceCheck { model_revision, mode, questions, tenant, state_digest }))
}

/// The `cache` object: `{scope: "none" | "request" | "session" | "tenant", ttl_s?, versions}`. Only `tenant` is cached; the
/// others are accepted and answered as `none` (see [`CacheRequest`]). A `tenant` request that lacks any of the required
/// version tags ([`cache::REQUIRED_VERSION_TAGS`]) is accepted and answered uncached (`versions_missing`): nothing is
/// cached without a way to invalidate it. A malformed object is still a 400.
fn parse_cache(raw: Option<&Value>) -> Result<Option<CacheRequest>, DecisionError> {
    let obj = match raw {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(o)) => o,
        Some(_) => return Err(bad("'cache' must be an object.", "cache")),
    };
    if let Some(k) = obj.keys().find(|k| !["scope", "ttl_s", "versions"].contains(&k.as_str())) {
        return Err(bad(&format!("Unknown field '{k}' in 'cache' (known: scope, ttl_s, versions)."), "cache"));
    }
    let scope = match obj.get("scope").and_then(Value::as_str) {
        Some(s @ ("none" | "request" | "session" | "tenant")) => s.to_string(),
        _ => return Err(bad("'cache.scope' must be \"none\", \"request\", \"session\" or \"tenant\".", "cache.scope")),
    };
    let ttl_s = match obj.get("ttl_s") {
        None | Some(Value::Null) => cache::limits().default_ttl_s,
        Some(v) => match v.as_u64() {
            Some(t) if (1..=cache::limits().max_ttl_s).contains(&t) => t,
            _ => {
                return Err(bad(
                    &format!("'cache.ttl_s' must be a whole number of seconds from 1 to {}.", cache::limits().max_ttl_s),
                    "cache.ttl_s",
                ))
            }
        },
    };
    if scope != "tenant" {
        return Ok(Some(CacheRequest { scope, ttl_s, spec: None }));
    }
    let empty = serde_json::Map::new();
    let versions = match obj.get("versions") {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(m)) => m,
        Some(_) => return Err(bad("'cache.versions' must be an object of version tags.", "cache.versions")),
    };
    let mut tags: Vec<(String, String)> = Vec::new();
    for (k, v) in versions {
        let text = match v {
            Value::String(s) if !s.is_empty() && s.chars().count() <= 128 => s.clone(),
            Value::Number(n) if n.is_i64() || n.is_u64() => n.to_string(),
            _ => {
                return Err(bad(
                    "A version tag must be a non-empty string of at most 128 characters or an integer.",
                    &format!("cache.versions.{k}"),
                ))
            }
        };
        tags.push((k.clone(), text));
    }
    tags.sort();
    // A missing version is not a caller bug: the request is served, uncached (`spec: None`, see [`CacheRequest`]).
    if cache::REQUIRED_VERSION_TAGS.iter().any(|t| !tags.iter().any(|(k, _)| k == t)) {
        return Ok(Some(CacheRequest { scope, ttl_s, spec: None }));
    }
    Ok(Some(CacheRequest { scope, ttl_s, spec: Some(CacheSpec { ttl_s, versions: tags }) }))
}

/// Raw body bytes -> validated request.
pub fn parse_body(bytes: &[u8]) -> Result<DecisionRequest, DecisionError> {
    let v: Value = serde_json::from_slice(bytes).map_err(|_| bad("Request body is not valid JSON.", ""))
        .map_err(|mut e| {
            e.param = None;
            e
        })?;
    let obj = v.as_object().ok_or_else(|| DecisionError { param: None, ..bad("Request body must be a JSON object.", "") })?;
    parse(obj, MAX_QUESTIONS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(body: Value) -> DecisionError {
        parse_body(body.to_string().as_bytes()).expect_err("should reject")
    }

    fn ok(body: Value) -> DecisionRequest {
        parse_body(body.to_string().as_bytes()).expect("should parse")
    }

    fn base(q: Value) -> Value {
        json!({"model": "m", "input": "x", "questions": [q]})
    }

    fn choice(vals: Value) -> Value {
        let cs: Vec<Value> = vals.as_array().unwrap().iter().map(|v| json!({"value": v})).collect();
        base(json!({"type": "choice", "instructions": "q", "choices": cs}))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn coalesce_check_parse() {
        let with = |c: Value| {
            let mut b = base(json!({"type": "predicate", "instructions": "q"}));
            b["x_coalesce_check"] = c;
            b
        };
        assert_eq!(ok(base(json!({"type": "predicate", "instructions": "q"}))).coalesce_check, None);
        let good = ok(with(json!({"model_revision": "abc", "mode": "instant", "questions": 4})));
        assert_eq!(
            good.coalesce_check,
            Some(CoalesceCheck { model_revision: "abc".into(), mode: "instant".into(), questions: 4, tenant: None, state_digest: None })
        );
        let both = ok(with(json!({"model_revision": "abc", "mode": "instant", "questions": 4, "tenant": "", "state_digest": "ab"})));
        let c = both.coalesce_check.unwrap();
        assert_eq!((c.tenant.as_deref(), c.state_digest.as_deref()), (Some(""), Some("ab")));
        let rows: Vec<(Value, &str)> = vec![
            (json!("x"), "x_coalesce_check"),
            (json!(null), "x_coalesce_check"),
            (json!({"model_revision": "a", "mode": "instant", "questions": 1, "extra": 1}), "x_coalesce_check.extra"),
            (json!({"mode": "instant", "questions": 1}), "x_coalesce_check.model_revision"),
            (json!({"model_revision": 5, "mode": "instant", "questions": 1}), "x_coalesce_check.model_revision"),
            (json!({"model_revision": "a", "mode": "fast", "questions": 1}), "x_coalesce_check.mode"),
            (json!({"model_revision": "a", "questions": 1}), "x_coalesce_check.mode"),
            (json!({"model_revision": "a", "mode": "instant", "questions": 0}), "x_coalesce_check.questions"),
            (json!({"model_revision": "a", "mode": "instant", "questions": "4"}), "x_coalesce_check.questions"),
            (json!({"model_revision": "a", "mode": "instant"}), "x_coalesce_check.questions"),
            (json!({"model_revision": "a", "mode": "instant", "questions": 1, "tenant": 5}), "x_coalesce_check.tenant"),
            (json!({"model_revision": "a", "mode": "instant", "questions": 1, "tenant": null}), "x_coalesce_check.tenant"),
            (json!({"model_revision": "a", "mode": "instant", "questions": 1, "state_digest": 7}), "x_coalesce_check.state_digest"),
        ];
        for (c, param) in rows {
            let e = err(with(c.clone()));
            assert_eq!((e.status, e.kind, e.param.as_deref()), (422, INVALID, Some(param)), "{c}");
        }
        println!("COALESCE_CHECK_PARSE rows=13 invalid=422");
    }

    // One rule per row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_rejects_table() {
        let long = "a".repeat(201);
        let many_q: Vec<Value> = (0..33).map(|_| json!({"type": "predicate", "instructions": "q"})).collect();
        let many_c: Vec<Value> = (0..27).map(|i| json!({"value": format!("v{i}")})).collect();
        let many_l: Vec<Value> = (0..11).map(|i| json!({"label": format!("l{i}")})).collect();
        // (body, status, type, param, code, message prefix)
        type Row<'a> = (Value, u16, &'a str, Option<&'a str>, &'a str, &'a str);
        let rows: Vec<Row> = vec![
            (json!({"input": "x", "questions": []}), 400, INVALID, Some("model"), INVALID, "Missing required field 'model'."),
            (json!({"model": "", "input": "x"}), 400, INVALID, Some("model"), INVALID, "Missing required field 'model'."),
            (json!({"model": "m", "questions": []}), 400, INVALID, Some("input"), INVALID, "Missing required field 'input'."),
            (json!({"model": "m", "input": 3, "questions": []}), 400, INVALID, Some("input"), INVALID, "'input' must be a string or a non-empty array"),
            (json!({"model": "m", "input": [], "questions": []}), 400, INVALID, Some("input"), INVALID, "'input' must be a string or a non-empty array"),
            (json!({"model": "m", "input": [{"role": "assistant", "content": "a"}], "questions": []}), 400, INVALID, Some("input[0]"), INVALID, "Only user messages"),
            (json!({"model": "m", "input": [{"content": 5}], "questions": []}), 400, INVALID, Some("input[0].content"), INVALID, "'content' must be a string or an array"),
            (json!({"model": "m", "input": [{"content": [{"type": "input_text", "text": 1}]}], "questions": []}), 400, INVALID, Some("input[0].content[0].text"), INVALID, "'text' must be a string."),
            (json!({"model": "m", "input": [{"content": [{"type": "output_text"}]}], "questions": []}), 400, INVALID, Some("input[0].content[0].type"), INVALID, "Content part type must be 'input_text'."),
            (json!({"model": "m", "input": [{"content": [{"type": "input_text", "text": "a"}, {"type": "input_image"}]}], "questions": []}), 409, "capability_unsupported", Some("input[0].content[1]"), "capability_unsupported", "Image inputs are not supported"),
            (json!({"model": "m", "input": "x"}), 400, INVALID, Some("questions"), INVALID, "'questions' must be a non-empty array."),
            (json!({"model": "m", "input": "x", "questions": []}), 400, INVALID, Some("questions"), INVALID, "'questions' must be a non-empty array."),
            (json!({"model": "m", "input": "x", "questions": many_q}), 400, INVALID, Some("questions"), "too_many_questions", "This deployment accepts at most 32 questions per request (got 33); OpenAI allows up to 400."),
            (json!({"model": "m", "input": "x", "questions": [1]}), 400, INVALID, Some("questions[0]"), INVALID, "Each question must be an object."),
            (base(json!({"type": "rank", "instructions": "q"})), 400, INVALID, Some("questions[0].type"), INVALID, "'type' must be one of predicate, choice, score."),
            (base(json!({"type": "predicate"})), 400, INVALID, Some("questions[0].instructions"), INVALID, "'instructions' is required"),
            (base(json!({"type": "predicate", "instructions": "q", "name": 3})), 400, INVALID, Some("questions[0].name"), INVALID, "'questions[0].name' must be a string."),
            (base(json!({"type": "choice", "instructions": " ", "choices": []})), 400, INVALID, Some("questions[0].instructions"), INVALID, "'instructions' must not be empty for a choice"),
            (base(json!({"type": "score", "instructions": " ", "levels": []})), 400, INVALID, Some("questions[0].instructions"), INVALID, "'instructions' must not be empty for a score"),
            (base(json!({"type": "choice", "instructions": "q", "choices": [{"value": "a"}]})), 400, INVALID, Some("questions[0].choices"), INVALID, "'choices' must be an array of at least 2"),
            (base(json!({"type": "choice", "instructions": "q", "choices": many_c})), 400, INVALID, Some("questions[0].choices"), "too_many_choices", "This deployment reads at most 26 choices per question (got 27); OpenAI allows up to 255."),
            (base(json!({"type": "choice", "instructions": "q", "choices": ["a", "b"]})), 400, INVALID, Some("questions[0].choices[0]"), INVALID, "Each choice must be an object with a 'value'."),
            (choice(json!(["a", 5])), 400, INVALID, Some("questions[0].choices[1].value"), INVALID, "'value' must be a string or a boolean."),
            (choice(json!(["a", "a"])), 400, INVALID, Some("questions[0].choices[1].value"), INVALID, "Choice values must be unique."),
            (choice(json!(["a", "  "])), 400, INVALID, Some("questions[0].choices[1].value"), INVALID, "A string choice value must not be empty."),
            (choice(json!(["a", "\u{1c}"])), 400, INVALID, Some("questions[0].choices[1].value"), INVALID, "A string choice value must not be empty."),
            (choice(json!(["a", "b\nc"])), 400, INVALID, Some("questions[0].choices[1].value"), INVALID, "A choice value must be a single line of at most 200 characters."),
            (choice(json!(["a", long])), 400, INVALID, Some("questions[0].choices[1].value"), INVALID, "A choice value must be a single line of at most 200 characters."),
            (choice(json!([true, "True"])), 400, INVALID, Some("questions[0].choices"), INVALID, "Choice values must stay distinct when written as text"),
            (base(json!({"type": "choice", "instructions": "q", "choices": [{"value": "a", "description": 1}, {"value": "b"}]})), 400, INVALID, Some("questions[0].choices[0].description"), INVALID, "'questions[0].choices[0].description' must be a string."),
            (base(json!({"type": "score", "instructions": "q", "levels": [{"label": "a"}]})), 400, INVALID, Some("questions[0].levels"), INVALID, "'levels' must be an array of at least 2"),
            (base(json!({"type": "score", "instructions": "q", "levels": many_l})), 400, INVALID, Some("questions[0].levels"), "too_many_levels", "This deployment reads at most 10 score levels per question (got 11)."),
            (base(json!({"type": "score", "instructions": "q", "levels": [{"label": "a"}, {"label": " "}]})), 400, INVALID, Some("questions[0].levels[1].label"), INVALID, "Each level needs a non-empty string 'label'."),
            (base(json!({"type": "score", "instructions": "q", "levels": [{"label": "a"}, {"label": "\u{1f}"}]})), 400, INVALID, Some("questions[0].levels[1].label"), INVALID, "Each level needs a non-empty string 'label'."),
            (base(json!({"type": "score", "instructions": "q", "levels": [{"label": "a", "description": 2}, {"label": "b"}]})), 400, INVALID, Some("questions[0].levels[0].description"), INVALID, "'questions[0].levels[0].description' must be a string."),
        ];
        for (body, status, kind, param, code, msg) in rows {
            let e = err(body.clone());
            assert_eq!(e.status, status, "{body}");
            assert_eq!(e.kind, kind, "{body}");
            assert_eq!(e.param.as_deref(), param, "{body}");
            assert_eq!(e.code, code, "{body}");
            assert!(e.message.starts_with(msg), "{body}: got {:?}", e.message);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_rejects_body_shape() {
        let e = parse_body(b"{nope").unwrap_err();
        assert_eq!((e.status, e.message.as_str(), e.param.clone()), (400, "Request body is not valid JSON.", None));
        let e = parse_body(b"[1]").unwrap_err();
        assert_eq!((e.status, e.message.as_str(), e.param.clone()), (400, "Request body must be a JSON object.", None));
        // 200 code points is fine even when it is more than 200 bytes.
        let two_byte = "é".repeat(200);
        ok(choice(json!([two_byte, "b"])));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_parses_valid_bodies() {
        let r = ok(json!({"model": "m", "input": "hello", "engine": "laiath", "prompt_cache_key": "k",
            "questions": [{"type": "predicate", "instructions": "q"}]}));
        assert_eq!((r.model.as_str(), r.state.as_str(), r.questions.len()), ("m", "hello", 1));
        assert_eq!(r.questions[0].qtype, QType::Predicate);

        let r = ok(json!({"model": "m", "questions": [{"type": "predicate", "instructions": ""}],
            "input": [{"content": "a"}, {"role": "user", "content": [
                {"type": "input_text", "text": "b"}, {"type": "input_text", "text": "c"}]}]}));
        assert_eq!(r.state, "a\n\nb\n\nc");

        let r = ok(choice(json!(["a", true, false, "true2"])));
        let vals: Vec<Value> = r.questions[0].choices.iter().map(|c| c.value.to_json()).collect();
        assert_eq!(vals, vec![json!("a"), json!(true), json!(false), json!("true2")]);

        let r = ok(base(json!({"type": "score", "name": "s", "instructions": "q",
            "levels": [{"label": "lo", "description": "low"}, {"label": "hi", "description": null}]})));
        let q = &r.questions[0];
        assert_eq!((q.qtype, q.name.as_deref()), (QType::Score, Some("s")));
        assert_eq!(q.levels[0].description.as_deref(), Some("low"));
        assert_eq!(q.levels[1].description, None);
    }

    // Body of the SDK smoke script (not part of the repo).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_parses_sdk_smoke_body() {
        let r = ok(json!({
            "model": "gpt-6-luna", "engine": "laiath",
            "input": "The package arrived crushed and two items were missing.",
            "questions": [
                {"type": "predicate", "name": "damaged", "instructions": "Is the shipment damaged?"},
                {"type": "choice", "name": "dept", "instructions": "Which team should handle this?",
                 "choices": [{"value": "billing", "description": "payments"},
                             {"value": "shipping", "description": "delivery"}, {"value": true}]},
                {"type": "score", "name": "severity", "instructions": "How severe?",
                 "levels": [{"label": "Cosmetic"}, {"label": "Workaround available"}, {"label": "Fully blocked"}]},
            ]}));
        assert_eq!(r.questions.len(), 3);
        assert_eq!(r.questions[1].choices[2].value, ChoiceValue::Bool(true));
        assert_eq!(r.questions[2].levels.len(), 3);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_error_envelope_shape() {
        let e = invalid_request("m", "questions", Some("too_many_questions"));
        assert_eq!(e.to_json(), json!({"error": {"message": "m", "type": "invalid_request_error",
            "param": "questions", "code": "too_many_questions"}}));
        let e = model_not_found("x");
        assert_eq!(e.status, 404);
        assert_eq!(e.to_json()["error"]["type"], "not_found");
        assert_eq!(e.to_json()["error"]["code"], "model_not_found");
        let e = backend_error("boom", 502);
        assert_eq!(e.status, 502);
        assert_eq!(e.to_json()["error"]["param"], Value::Null);
        assert_eq!(e.to_json()["error"]["code"], "backend_error");
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    fn wp28m2_err(body: Value) -> DecisionError {
        parse_body(body.to_string().as_bytes()).expect_err("should reject")
    }

    fn wp28m2_ok(body: Value) -> DecisionRequest {
        parse_body(body.to_string().as_bytes()).expect("should parse")
    }

    fn wp28m2_base(q: Value) -> Value {
        json!({"model": "m", "input": "x", "questions": [q]})
    }

    fn wp28m2_choice_q(choices: Value) -> Value {
        wp28m2_base(json!({"type": "choice", "instructions": "q", "choices": choices}))
    }

    fn wp28m2_cache(c: Value) -> Value {
        let mut b = wp28m2_base(json!({"type": "predicate", "instructions": "q"}));
        b["cache"] = c;
        b
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_choice_options_rejects_each_malformed_choice() {
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}])));
        assert_eq!(e.param.as_deref(), Some("questions[0].choices"));
        let e = wp28m2_err(wp28m2_choice_q(json!("nope")));
        assert_eq!(e.param.as_deref(), Some("questions[0].choices"));

        let many: Vec<Value> = (0..=MAX_CHOICES).map(|i| json!({"value": format!("v{i}")})).collect();
        let e = wp28m2_err(wp28m2_choice_q(json!(many)));
        assert_eq!(e.code, "too_many_choices");
        assert_eq!(e.param.as_deref(), Some("questions[0].choices"));

        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, "b"])));
        assert_eq!(e.param.as_deref(), Some("questions[0].choices[1]"));
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"description": "d"}])));
        assert_eq!(e.param.as_deref(), Some("questions[0].choices[1]"));
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"value": 3}])));
        assert_eq!(e.param.as_deref(), Some("questions[0].choices[1].value"));
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"value": "a"}])));
        assert_eq!(e.message, "Choice values must be unique.");
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"value": " \t"}])));
        assert_eq!(e.message, "A string choice value must not be empty.");
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"value": "x\ny"}])));
        assert!(e.message.contains("single line"));
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"value": "x\ry"}])));
        assert!(e.message.contains("single line"));
        let long = "z".repeat(201);
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"value": long}])));
        assert!(e.message.contains("200 characters"));
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "a"}, {"value": "b", "description": 5}])));
        assert_eq!(e.param.as_deref(), Some("questions[0].choices[1].description"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_choice_options_text_collisions_and_boundary() {
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": true}, {"value": "True"}])));
        assert!(e.message.contains("distinct when written as text"));
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": false}, {"value": "false"}])));
        assert!(e.message.contains("distinct when written as text"));
        let e = wp28m2_err(wp28m2_choice_q(json!([{"value": "Abc"}, {"value": " abc "}])));
        assert!(e.message.contains("distinct when written as text"));
        // exactly MAX_CHOICES and a 200-char value are accepted
        let mut many: Vec<Value> = (0..MAX_CHOICES - 1).map(|i| json!({"value": format!("v{i}")})).collect();
        many.push(json!({"value": "y".repeat(200), "description": "d"}));
        let r = wp28m2_ok(wp28m2_choice_q(json!(many)));
        assert_eq!(r.questions[0].choices.len(), MAX_CHOICES);
        assert_eq!(r.questions[0].choices[MAX_CHOICES - 1].description.as_deref(), Some("d"));
        let r = wp28m2_ok(wp28m2_choice_q(json!([{"value": true}, {"value": false}])));
        assert_eq!(r.questions[0].choices[0].value.to_json(), json!(true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_parse_top_level_and_question_errors() {
        let e = wp28m2_err(json!({"input": "x", "questions": []}));
        assert_eq!(e.param.as_deref(), Some("model"));
        let e = wp28m2_err(json!({"model": "", "input": "x", "questions": []}));
        assert_eq!(e.param.as_deref(), Some("model"));
        let e = wp28m2_err(json!({"model": "m", "questions": []}));
        assert_eq!(e.param.as_deref(), Some("input"));
        let e = wp28m2_err(json!({"model": "m", "input": "x"}));
        assert_eq!(e.param.as_deref(), Some("questions"));
        let e = wp28m2_err(json!({"model": "m", "input": "x", "questions": []}));
        assert_eq!(e.param.as_deref(), Some("questions"));

        let q = json!({"type": "predicate", "instructions": "q"});
        let body = json!({"model": "m", "input": "x", "questions": [q.clone(), q.clone()]});
        let obj = body.as_object().unwrap();
        let e = parse(obj, 1).expect_err("over the per-request cap");
        assert_eq!(e.code, "too_many_questions");
        assert!(e.message.contains("at most 1 questions"));
        assert_eq!(parse(obj, 2).unwrap().questions.len(), 2);

        let e = wp28m2_err(json!({"model": "m", "input": "x", "questions": [7]}));
        assert_eq!(e.param.as_deref(), Some("questions[0]"));
        let e = wp28m2_err(wp28m2_base(json!({"type": "essay", "instructions": "q"})));
        assert_eq!(e.param.as_deref(), Some("questions[0].type"));
        let e = wp28m2_err(wp28m2_base(json!({"type": "predicate", "instructions": 4})));
        assert_eq!(e.param.as_deref(), Some("questions[0].instructions"));
        let e = wp28m2_err(wp28m2_base(json!({"type": "predicate", "instructions": "q", "name": 4})));
        assert_eq!(e.param.as_deref(), Some("questions[0].name"));
        let e = wp28m2_err(wp28m2_base(json!({"type": "choice", "instructions": "  ", "choices": []})));
        assert!(e.message.contains("must not be empty for a choice"));
        let e = wp28m2_err(wp28m2_base(json!({"type": "score", "instructions": " ", "levels": []})));
        assert!(e.message.contains("must not be empty for a score"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_score_levels_and_think_values() {
        let score = |levels: Value| wp28m2_base(json!({"type": "score", "instructions": "q", "levels": levels}));
        let e = wp28m2_err(score(json!([{"label": "a"}])));
        assert_eq!(e.param.as_deref(), Some("questions[0].levels"));
        let many: Vec<Value> = (0..=MAX_LEVELS).map(|i| json!({"label": format!("l{i}")})).collect();
        let e = wp28m2_err(score(json!(many)));
        assert_eq!(e.code, "too_many_levels");
        let e = wp28m2_err(score(json!([{"label": "a"}, {"label": " "}])));
        assert_eq!(e.param.as_deref(), Some("questions[0].levels[1].label"));
        let e = wp28m2_err(score(json!([{"label": "a"}, {"label": "b", "description": 1}])));
        assert_eq!(e.param.as_deref(), Some("questions[0].levels[1].description"));
        let r = wp28m2_ok(score(json!([{"label": "a"}, {"label": "b", "description": "bd"}])));
        assert_eq!(r.questions[0].levels[1].description.as_deref(), Some("bd"));

        let with_think = |t: Value| {
            let mut b = wp28m2_base(json!({"type": "predicate", "instructions": "q"}));
            b["think"] = t;
            b
        };
        assert!(wp28m2_ok(with_think(json!("auto"))).allow_think);
        assert!(wp28m2_ok(with_think(Value::Null)).allow_think);
        assert!(!wp28m2_ok(with_think(json!("never"))).allow_think);
        let e = wp28m2_err(with_think(json!("always")));
        assert_eq!(e.param.as_deref(), Some("think"));
        let e = wp28m2_err(with_think(json!(true)));
        assert_eq!(e.param.as_deref(), Some("think"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_parse_cache_malformed_and_scope_arms() {
        assert_eq!(wp28m2_ok(wp28m2_cache(Value::Null)).cache, None);
        let e = wp28m2_err(wp28m2_cache(json!("x")));
        assert_eq!(e.param.as_deref(), Some("cache"));
        let e = wp28m2_err(wp28m2_cache(json!({"scope": "none", "bogus": 1})));
        assert!(e.message.contains("Unknown field 'bogus'"));
        let e = wp28m2_err(wp28m2_cache(json!({"scope": "global"})));
        assert_eq!(e.param.as_deref(), Some("cache.scope"));
        let e = wp28m2_err(wp28m2_cache(json!({})));
        assert_eq!(e.param.as_deref(), Some("cache.scope"));
        for s in ["none", "request", "session"] {
            let c = wp28m2_ok(wp28m2_cache(json!({"scope": s}))).cache.unwrap();
            assert_eq!(c.scope, s);
            assert!(c.spec.is_none());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_parse_cache_ttl_arms() {
        let e = wp28m2_err(wp28m2_cache(json!({"scope": "none", "ttl_s": 0})));
        assert_eq!(e.param.as_deref(), Some("cache.ttl_s"));
        let e = wp28m2_err(wp28m2_cache(json!({"scope": "none", "ttl_s": "5"})));
        assert_eq!(e.param.as_deref(), Some("cache.ttl_s"));
        let e = wp28m2_err(wp28m2_cache(json!({"scope": "none", "ttl_s": cache::limits().max_ttl_s + 1})));
        assert!(e.message.contains("from 1 to"));
        let c = wp28m2_ok(wp28m2_cache(json!({"scope": "none", "ttl_s": 1}))).cache.unwrap();
        assert_eq!(c.ttl_s, 1);
        let c = wp28m2_ok(wp28m2_cache(json!({"scope": "none", "ttl_s": null}))).cache.unwrap();
        assert_eq!(c.ttl_s, cache::limits().default_ttl_s);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_parse_cache_tenant_versions_arms() {
        let tenant = |v: Value| wp28m2_cache(json!({"scope": "tenant", "ttl_s": 7, "versions": v}));
        let e = wp28m2_err(wp28m2_cache(json!({"scope": "tenant", "versions": 3})));
        assert_eq!(e.param.as_deref(), Some("cache.versions"));
        let e = wp28m2_err(tenant(json!({"schema": ""})));
        assert_eq!(e.param.as_deref(), Some("cache.versions.schema"));
        let e = wp28m2_err(tenant(json!({"schema": "x".repeat(129)})));
        assert_eq!(e.param.as_deref(), Some("cache.versions.schema"));
        let e = wp28m2_err(tenant(json!({"schema": 1.5})));
        assert_eq!(e.param.as_deref(), Some("cache.versions.schema"));
        let e = wp28m2_err(tenant(json!({"schema": true})));
        assert_eq!(e.param.as_deref(), Some("cache.versions.schema"));
        // no versions / null versions / a missing required tag: accepted, uncached
        for body in [
            wp28m2_cache(json!({"scope": "tenant", "ttl_s": 7})),
            wp28m2_cache(json!({"scope": "tenant", "ttl_s": 7, "versions": null})),
            tenant(json!({"schema": "1", "policy": "2"})),
        ] {
            let c = wp28m2_ok(body).cache.unwrap();
            assert_eq!((c.scope.as_str(), c.ttl_s), ("tenant", 7));
            assert!(c.spec.is_none());
        }
        // all required tags, mixed string and integer values: spec carries them sorted
        let c = wp28m2_ok(tenant(json!({"policy": 2, "schema": "s1", "external_state": "e", "extra": 9}))).cache.unwrap();
        let spec = c.spec.expect("complete versions give a spec");
        assert_eq!(spec.ttl_s, 7);
        let keys: Vec<&str> = spec.versions.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["external_state", "extra", "policy", "schema"]);
        assert_eq!(spec.versions[2].1, "2");
        assert_eq!(spec.versions[1].1, "9");
    }
}
