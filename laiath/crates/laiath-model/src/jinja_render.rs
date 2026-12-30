// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Chat-template rendering via the `minijinja` crate.
//!
//! This module executes the ACTUAL GGUF-embedded `tokenizer.chat_template`
//! Jinja source.
//!
//! #1402 D3: this is now the SOLE chat-template renderer.
//! `Tokenizer::apply_chat_template_with_tools_checked` calls `render()` (via
//! `Tokenizer::jinja_env`, compiled in `from_gguf`) and returns a per-request
//! `Err` if no environment is cached or if rendering fails -- there is no
//! hand-rolled fallback any more (the old `chat_template.rs` `ChatTemplate`
//! enum this module used to be compared against, and fall back to, was
//! deleted; only its pure-Rust survivor helpers remain, see that module's
//! doc comment). `continuation_tokens` (which used to use `chat_template.rs`
//! exclusively) was deleted alongside `InferenceSession` (#1402 D2) -- it had
//! zero production callers.

use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};

use crate::tokenizer::{ChatContentPart, ChatMessage};

/// A legitimate template execution failure: the reference Jinja's
/// `raise_exception(...)` custom function was actually invoked (e.g. a
/// vision/error branch was hit). Surfaced as an `Err`, not silently
/// swallowed.
fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// HF `apply_chat_template` registers a `strftime_now(format_str)` global
/// (`datetime.now().strftime(format_str)`: naive local time) that some chat
/// templates call to stamp the prompt with the current date (the Muse-Glimmer
/// template's `Current date:` system line). Same here, through `chrono`
/// (already in the workspace lock via `laiath-api`). A format `chrono` cannot
/// render (an unknown specifier, or `%Z`/`%z` on a naive time) is a loud `Err`,
/// never a silently different string.
fn strftime_now(format_str: String) -> Result<Value, Error> {
    format_naive(&chrono::Local::now().naive_local(), &format_str)
}

fn format_naive(t: &chrono::NaiveDateTime, fmt: &str) -> Result<Value, Error> {
    use chrono::format::{Item, StrftimeItems};
    use std::fmt::Write as _;
    let items: Vec<Item<'_>> = StrftimeItems::new(fmt).collect();
    let bad = || Error::new(ErrorKind::InvalidOperation, format!("strftime_now: unsupported format {fmt:?}"));
    if items.iter().any(|i| matches!(i, Item::Error)) {
        return Err(bad());
    }
    let mut out = String::new();
    write!(out, "{}", t.format_with_items(items.iter())).map_err(|_| bad())?;
    Ok(Value::from(out))
}

/// Replace `strftime_now` with a fixed instant (midnight of `year-month-day`), for
/// byte-comparing renders against reference goldens produced with the same fixed
/// instant (`tools/tok-conformance/gen_render_goldens.py` `_FIXED_NOW`). Tests only;
/// serving uses the real clock registered by `build_environment`.
pub fn pin_strftime_now(env: &mut Environment<'static>, year: i32, month: u32, day: u32) {
    let t = chrono::NaiveDate::from_ymd_opt(year, month, day).and_then(|d| d.and_hms_opt(0, 0, 0));
    env.add_function("strftime_now", move |fmt: String| -> Result<Value, Error> {
        match t {
            Some(t) => format_naive(&t, &fmt),
            None => Err(Error::new(ErrorKind::InvalidOperation, "pin_strftime_now: invalid date")),
        }
    });
}

/// `serde_json::ser::Formatter` that reproduces Python `json.dumps(...)`'s
/// DEFAULT separators (no `separators=` argument passed): `", "` between
/// array/object items and `": "` between object keys and values. minijinja's
/// built-in `tojson` filter uses `serde_json::to_string`, which is fully
/// compact (`","`/`":"`, no spaces); the reference Qwen Jinja template's
/// tool-schema block (`{{- tool | tojson }}`) was authored against Python's
/// spaced default, and the model's BPE tokenizer was fit against that spaced
/// text, so the compact form is a token-level mismatch. This formatter only
/// changes the two structural separators; string contents/escaping are
/// untouched since `serde_json`'s `Formatter` trait calls these hooks at
/// struct/array boundaries, never while inside a string value.
#[derive(Default)]
struct PySpacedFormatter;

impl serde_json::ser::Formatter for PySpacedFormatter {
    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(py_float_repr(value).as_bytes())
    }

    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(b": ")
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }
}

/// Serialise a minijinja `Value` (or anything `serde::Serialize`) to a JSON
/// string using Python `json.dumps`-default spacing (see
/// `PySpacedFormatter`), preserving insertion order (relies on the
/// `preserve_order` feature already enabled on both `serde_json` and
/// `minijinja`).
fn to_json_py_spaced(value: &Value) -> Result<String, Error> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PySpacedFormatter);
    serde::Serialize::serialize(value, &mut ser)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    String::from_utf8(buf).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))
}

/// Python `json.dumps(..., separators=(item, key))`: the same float repr as
/// `PySpacedFormatter`, with the template's own item and key separators.
struct PySepFormatter<'a> {
    item: &'a [u8],
    key: &'a [u8],
}

impl serde_json::ser::Formatter for PySepFormatter<'_> {
    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(py_float_repr(value).as_bytes())
    }

    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(self.item)
        }
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(self.key)
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(self.item)
        }
    }
}

/// Python `sort_keys=True`: every object key sorted (code-point order, which
/// is UTF-8 byte order), recursively; arrays keep their order.
fn sort_json_keys(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(String, serde_json::Value)> = std::mem::take(map).into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            for (k, mut val) in entries {
                sort_json_keys(&mut val);
                map.insert(k, val);
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(sort_json_keys),
        _ => {}
    }
}

/// `tojson` with the keyword form HF's `tojson` honours and the Inkling-2
/// template uses (`tojson(sort_keys=true, separators=(",", ":"))`,
/// `inkling2_mini_chat_template.jinja:36,114,117`).
fn to_json_py_kw(value: &Value, sort_keys: bool, seps: Option<(&str, &str)>) -> Result<String, Error> {
    let (item, key) = seps.unwrap_or((", ", ": "));
    let fmt = PySepFormatter { item: item.as_bytes(), key: key.as_bytes() };
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
    let res = if sort_keys {
        let mut j = serde_json::to_value(value).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
        sort_json_keys(&mut j);
        serde::Serialize::serialize(&j, &mut ser)
    } else {
        serde::Serialize::serialize(value, &mut ser)
    };
    res.map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    String::from_utf8(buf).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))
}

/// Serialise a plain `serde_json::Value` (not a minijinja `Value`) using the
/// same Python `json.dumps`-default spacing as `to_json_py_spaced`. Used by
/// `chat_template.rs`'s `format_tool_call_argument` so historical tool-call
/// arguments flattened to plain text (`render_tool_call_arguments_text`,
/// bypassing minijinja's structured `tool_calls|items` path) still match the
/// spacing the model was tokenized against.
pub(crate) fn to_json_py_spaced_value(value: &serde_json::Value) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PySpacedFormatter);
    serde::Serialize::serialize(value, &mut ser)
        .expect("serde_json::Value serialization cannot fail");
    String::from_utf8(buf).expect("serde_json output is always valid UTF-8")
}

/// Custom `tojson` filter registered on the `Environment`, overriding
/// minijinja's built-in one (which emits compact separators). Only the
/// single-argument form is needed here (the reference template never calls
/// `tojson` with an `indent` argument), matching how `{{- tool | tojson }}`
/// and the tool-call-arguments filter (`args_value | tojson`) invoke it.
/// HF's sandbox `tojson(x, ensure_ascii=False, ...)` also takes keyword
/// arguments; the MiniCPM5 template calls `tool | tojson(ensure_ascii=False)`.
/// `ensure_ascii=False` is the HF default and what this filter already emits
/// (raw UTF-8, see `tojson_preserves_non_ascii_utf8_not_escaped`), so it is
/// accepted. `sort_keys=` and `separators=(item, key)` are honoured as HF's
/// `json.dumps` honours them (the Inkling-2 template, lines 36/114/117).
/// `ensure_ascii=True`, `indent=` and any other keyword are a loud error, never
/// a silently different render.
fn tojson_py_spaced(value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let separators: Option<Value> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    if ensure_ascii == Some(true) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson(ensure_ascii=True) is not supported (HF default is False)",
        ));
    }
    let seps: Option<(String, String)> = match separators {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => {
            let parts: Vec<Value> = v.try_iter()?.collect();
            match parts.as_slice() {
                [a, b] if a.as_str().is_some() && b.as_str().is_some() => {
                    Some((a.as_str().unwrap_or_default().to_string(), b.as_str().unwrap_or_default().to_string()))
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson(separators=...) must be a pair of strings",
                    ))
                }
            }
        }
    };
    let s = if sort_keys == Some(true) || seps.is_some() {
        to_json_py_kw(&value, sort_keys == Some(true), seps.as_ref().map(|(a, b)| (a.as_str(), b.as_str())))?
    } else {
        to_json_py_spaced(&value)?
    };
    Ok(Value::from_safe_string(s))
}

/// Custom `string` filter registered on the `Environment` returned by
/// `build_environment`, overriding minijinja's built-in one ONLY for the
/// `Bool` and `None` cases -- it applies to every `| string` call-site in every chat
/// template built through that function, not just the one that surfaced the
/// gap. Python's `str()` (what Jinja2's `string` filter calls) renders
/// `True`/`False` (`str.capitalize`-style), but minijinja's native `Value`
/// Display for a bool delegates to Rust's `bool::fmt` (`true`/`false`,
/// lowercase) -- gap discovered via S-586's MiniCPM-V-4.7 golden conformance
/// test (`render_matches_hf_golden_minicpm_v47`), whose template applies
/// `args_value | string` directly to tool-call-argument scalars (unlike the
/// Qwen3.8 template, which routes non-string scalars through `tojson`
/// instead -- see that template's tool-call block). Every other value kind
/// falls through to the identical built-in behaviour (string passthrough
/// preserving the `safe` marker, Display for everything else) so this is a
/// pure parity fix, not a behaviour change for any already-blessed template.
fn string_py(value: Value) -> Result<Value, Error> {
    use minijinja::value::ValueKind;
    Ok(match value.kind() {
        ValueKind::String => value,
        _ => Value::from(py_str(&value)),
    })
}

/// Python `repr(float)`: shortest round-trip digits; scientific form (`1e+16`, `1e-05`)
/// when the decimal exponent is < -4 or >= 16, else fixed with a trailing `.0` if integral.
fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f < 0.0 { "-inf".into() } else { "inf".into() };
    }
    let sci = format!("{f:e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if !(-4..16).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{mant}e{sign}{:02}", exp.abs());
    }
    let s = format!("{f}");
    if s.contains('.') { s } else { format!("{s}.0") }
}

/// Python `repr(str)` (quote choice and the common escapes).
fn py_str_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

fn py_repr(value: &Value) -> String {
    use minijinja::value::ValueKind;
    match value.kind() {
        ValueKind::String => py_str_repr(value.as_str().unwrap_or_default()),
        _ => py_str(value),
    }
}

/// Python `str(value)` for the kinds whose minijinja Display differs from Python.
fn py_str(value: &Value) -> String {
    use minijinja::value::ValueKind;
    match value.kind() {
        ValueKind::None | ValueKind::Undefined => "None".into(),
        ValueKind::Bool => (if value.is_true() { "True" } else { "False" }).into(),
        ValueKind::Number if !value.is_integer() => match f64::try_from(value.clone()) {
            Ok(f) => py_float_repr(f),
            Err(_) => value.to_string(),
        },
        ValueKind::Seq => {
            let items: Vec<String> = value.try_iter().map(|it| it.map(|v| py_repr(&v)).collect()).unwrap_or_default();
            format!("[{}]", items.join(", "))
        }
        ValueKind::Map => {
            let items: Vec<String> = value
                .try_iter()
                .map(|it| {
                    it.map(|k| format!("{}: {}", py_repr(&k), value.get_item(&k).map(|v| py_repr(&v)).unwrap_or_default()))
                        .collect()
                })
                .unwrap_or_default();
            format!("{{{}}}", items.join(", "))
        }
        _ => value.to_string(),
    }
}

/// Jinja2 `upper`: `str(value).upper()`; differs from minijinja only for non-string values.
fn upper_py(value: Value) -> Result<Value, Error> {
    Ok(Value::from(py_str(&value).to_uppercase()))
}

/// `args_value | string` for a JSON scalar, through the same `string_py`
/// filter the template uses, so historical tool-call arguments flattened to
/// text (`chat_template::render_tool_call_arguments_text`) cannot drift from
/// the structured render.
pub(crate) fn string_py_value(value: &serde_json::Value) -> String {
    string_py(Value::from_serialize(value))
        .map(|v| v.to_string())
        .unwrap_or_default()
}

/// True when the chat template renders non-mapping/non-sequence tool-call
/// argument values with `| string` (Python `str()`: `True`/`False`/`None`), as
/// the Qwen3.5 / decision model / MiniCPM-V-4.7 templates do, instead of `| tojson`
/// (`true`/`false`/`null`), as the Qwen3.8 template does.
pub fn template_tool_args_use_string(template_src: &str) -> bool {
    let compact: String = template_src.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("elseargs_value|string")
}

/// Compile the raw Jinja template string (as read from GGUF
/// `tokenizer.chat_template`) into a `minijinja::Environment` with the
/// `raise_exception` custom function registered.
///
/// The reference Qwen template is a Jinja2 (Python-str-method) template, not
/// pure Jinja: it calls `.startswith()`/`.endswith()`/`.split()`/`.rstrip()`/
/// `.lstrip()` on plain strings (e.g. `content.startswith('<tool_response>')`
/// at the per-message reasoning-split logic). minijinja's native string
/// `Value` doesn't implement Python `str` methods via dot-call syntax, so we
/// register `minijinja-contrib`'s `pycompat::unknown_method_callback`, which
/// implements exactly this compat layer as the officially-documented
/// extension point (`Environment::set_unknown_method_callback`) -- it
/// dispatches on the value's native kind (works for any string/list `Value`,
/// no wrapper type needed).
pub fn build_environment(template_src: &str) -> Result<Environment<'static>, Error> {
    let mut env = Environment::new();
    // HF uses `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)`;
    // matching it for parity on templates that use bare `{% %}` tags (dash-marker
    // templates like Qwen3.8 are unaffected).
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.add_function("raise_exception", raise_exception);
    // See `strftime_now`'s doc comment: HF's `datetime.now().strftime(fmt)`.
    env.add_function("strftime_now", strftime_now);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    // Override the built-in `tojson` (compact separators) with a
    // Python-`json.dumps`-default-spaced formatter -- see `tojson_py_spaced`.
    env.add_filter("tojson", tojson_py_spaced);
    // See `string_py`'s doc comment: Python-`str()`-compat bool stringification.
    env.add_filter("string", string_py);
    env.add_filter("upper", upper_py);
    // Python Jinja2 prints a bare `{{ none }}` as `None`; minijinja prints `none`. Gemma4's
    // tool-call `format_argument` falls through to `{{ argument }}` for a nested JSON null.
    // Likewise a bare `{{ true }}` prints `True` in Jinja2 (MiniCPM5 emits `{{- param_value }}`
    // for tool-call argument scalars); minijinja prints `true`.
    env.set_formatter(|out, state, value| {
        use minijinja::value::ValueKind;
        let py_kind = value.is_none()
            || value.kind() == ValueKind::Bool
            || matches!(value.kind(), ValueKind::Seq | ValueKind::Map)
            || (value.kind() == ValueKind::Number && !value.is_integer());
        if py_kind {
            out.write_str(&py_str(value)).map_err(|_| Error::from(minijinja::ErrorKind::WriteFailure))
        } else {
            minijinja::escape_formatter(out, state, value)
        }
    });
    // `add_template_owned` so the compiled template doesn't borrow from a
    // caller-owned string with a shorter lifetime than the `Environment`.
    let src = normalize_generation_tags(template_src);
    env.add_template_owned("chat_template", parenthesize_kwarg_conditionals(&src).into_owned())?;
    Ok(env)
}

/// Wrap a keyword-argument value that is a bare conditional expression in parentheses:
/// `namespace(name=a if b else c)` -> `namespace(name=(a if b else c))`. Jinja2 parses a
/// keyword-argument value with `parse_expression()` (conditional allowed), minijinja 2.x
/// with `parse_expr_noif`, so it rejects the template ("unexpected identifier, expected `,`");
/// the parenthesized form is the same expression in both. Only `{{ }}` / `{% %}` tag bodies
/// are scanned (string literals skipped); a source with no such value is returned borrowed.
fn parenthesize_kwarg_conditionals(src: &str) -> std::borrow::Cow<'_, str> {
    let b = src.as_bytes();
    let n = b.len();
    let is_ident = |c: u8| c == b'_' || c.is_ascii_alphanumeric();
    let string_end = |mut j: usize| -> usize {
        let q = b[j];
        j += 1;
        while j < n {
            if b[j] == b'\\' {
                j += 2;
                continue;
            }
            if b[j] == q {
                return j + 1;
            }
            j += 1;
        }
        n
    };
    // end of a kwarg value: the next `,` or closing bracket at its own nesting level
    let value_end = |mut j: usize, stop: usize| -> usize {
        let mut depth = 0usize;
        while j < stop {
            match b[j] {
                b'\'' | b'"' => {
                    j = string_end(j);
                    continue;
                }
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' if depth == 0 => return j,
                b')' | b']' | b'}' => depth -= 1,
                b',' if depth == 0 => return j,
                _ => {}
            }
            j += 1;
        }
        stop
    };
    // `if` keyword at the value's own nesting level
    let has_top_level_if = |mut j: usize, stop: usize| -> bool {
        let mut depth = 0usize;
        while j < stop {
            match b[j] {
                b'\'' | b'"' => {
                    j = string_end(j);
                    continue;
                }
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b'i' if depth == 0
                    && j + 2 <= stop
                    && b[j + 1] == b'f'
                    && (j == 0 || !is_ident(b[j - 1]))
                    && (j + 2 == stop || !is_ident(b[j + 2])) =>
                {
                    return true
                }
                _ => {}
            }
            j += 1;
        }
        false
    };
    let mut inserts: Vec<(usize, char)> = Vec::new();
    let mut i = 0usize;
    while i + 1 < n {
        let close = match (b[i], b[i + 1]) {
            (b'{', b'{') => b'}',
            (b'{', b'%') => b'%',
            _ => {
                i += 1;
                continue;
            }
        };
        // scan one tag body
        let mut j = i + 2;
        let mut stack: Vec<u8> = Vec::new();
        let mut prev = b'{';
        while j < n {
            let c = b[j];
            if stack.is_empty() && c == close && j + 1 < n && b[j + 1] == b'}' {
                break;
            }
            match c {
                b'\'' | b'"' => {
                    j = string_end(j);
                    prev = c;
                    continue;
                }
                b'(' | b'[' | b'{' => stack.push(c),
                b')' | b']' | b'}' => {
                    stack.pop();
                }
                _ => {}
            }
            if stack.last() == Some(&b'(') && (prev == b'(' || prev == b',') && (c == b'_' || c.is_ascii_alphabetic()) {
                let mut k = j;
                while k < n && is_ident(b[k]) {
                    k += 1;
                }
                while k < n && b[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k + 1 < n && b[k] == b'=' && b[k + 1] != b'=' {
                    let vs = k + 1;
                    let ve = value_end(vs, n);
                    if has_top_level_if(vs, ve) {
                        inserts.push((vs, '('));
                        inserts.push((ve, ')'));
                    }
                }
            }
            if !c.is_ascii_whitespace() {
                prev = c;
            }
            j += 1;
        }
        i = j + 2;
    }
    if inserts.is_empty() {
        return std::borrow::Cow::Borrowed(src);
    }
    inserts.sort_by_key(|(p, _)| *p);
    let mut out = String::with_capacity(n + inserts.len());
    let mut last = 0usize;
    for (p, ch) in inserts {
        out.push_str(&src[last..p]);
        out.push(ch);
        last = p;
    }
    out.push_str(&src[last..]);
    std::borrow::Cow::Owned(out)
}

/// Rewrite `{% generation %}` / `{% endgeneration %}` (any `-` whitespace-control placement) to
/// `{% if true %}` / `{% endif %}`. transformers renders the block body unchanged (its
/// AssistantTracker extension only records the span); minijinja has no such statement, so the
/// template would not compile. A source without the statement is returned borrowed, unchanged.
fn normalize_generation_tags(src: &str) -> std::borrow::Cow<'_, str> {
    if !src.contains("generation") {
        return std::borrow::Cow::Borrowed(src);
    }
    let mut out = String::with_capacity(src.len());
    let mut changed = false;
    let mut rest = src;
    while let Some(pos) = rest.find("{%") {
        out.push_str(&rest[..pos]);
        let tail = &rest[pos + 2..];
        let Some(end) = tail.find("%}") else {
            out.push_str(&rest[pos..]);
            rest = "";
            break;
        };
        let inner = &tail[..end];
        let (l, body) = match inner.strip_prefix('-') {
            Some(b) => ("-", b),
            None => ("", inner),
        };
        let (r, body) = match body.strip_suffix('-') {
            Some(b) => ("-", b),
            None => ("", body),
        };
        let replacement = match body.trim() {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match replacement {
            Some(kw) => {
                out.push_str(&format!("{{%{l} {kw} {r}%}}"));
                changed = true;
            }
            None => out.push_str(&rest[pos..pos + 2 + end + 2]),
        }
        rest = &tail[end + 2..];
    }
    if !changed {
        return std::borrow::Cow::Borrowed(src);
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

/// HF `apply_chat_template` passes the tokenizer's special tokens (`bos_token`, `eos_token`)
/// into the template context; minijinja renders an undefined variable as "", so a template that
/// starts `{{- bos_token }}` (MiniCPM5, Gemma4) would drop its BOS. Set once per model at load.
pub fn add_special_token_globals(
    env: &mut Environment<'static>,
    bos_token: Option<String>,
    eos_token: Option<String>,
) {
    if let Some(b) = bos_token {
        env.add_global("bos_token", b);
    }
    if let Some(e) = eos_token {
        env.add_global("eos_token", e);
    }
}

/// Convert a `ChatMessage` into the minijinja `Value` shape the reference
/// Jinja expects: `role`, `content` (plain string, or the part list
/// `[{"type": "text", "text": ..}, {"type": "image"}]` in part order when
/// `content_parts` is `Some`),
/// `tool_calls` (list of `{"function": {"name", "arguments"}}`), and
/// `tool_call_id` for tool-role messages (present on the value even though
/// the Qwen template doesn't read it, for forward-compatibility/parity with
/// what a real caller would pass).
pub(crate) fn message_to_value(msg: &ChatMessage) -> Value {
    let mut map = std::collections::BTreeMap::new();
    map.insert("role".to_string(), Value::from(msg.role.as_str()));
    if msg.content_null {
        // JSON `null` content reaches the template as none (Python `None`).
        map.insert("content".to_string(), Value::from(()));
    } else if let Some(parts) = &msg.content_parts {
        let list: Vec<Value> = parts
            .iter()
            .map(|p| {
                let mut m = std::collections::BTreeMap::new();
                match p {
                    ChatContentPart::Text(t) => {
                        m.insert("type".to_string(), Value::from("text"));
                        m.insert("text".to_string(), Value::from(t.as_str()));
                    }
                    ChatContentPart::Image => {
                        m.insert("type".to_string(), Value::from("image"));
                    }
                }
                Value::from_object(m)
            })
            .collect();
        map.insert("content".to_string(), Value::from(list));
    } else {
        map.insert("content".to_string(), Value::from(msg.content.as_str()));
    }
    if let Some(calls) = &msg.tool_calls {
        let call_values: Vec<Value> = calls
            .iter()
            .map(|c| {
                // HF keeps an unparseable `arguments` string as the raw string.
                let args: serde_json::Value = serde_json::from_str(&c.function_arguments)
                    .unwrap_or_else(|_| serde_json::Value::String(c.function_arguments.clone()));
                let mut func = std::collections::BTreeMap::new();
                func.insert("name".to_string(), Value::from(c.function_name.as_str()));
                func.insert(
                    "arguments".to_string(),
                    Value::from_serialize(&args),
                );
                let mut call = std::collections::BTreeMap::new();
                call.insert("id".to_string(), Value::from(c.id.as_str()));
                call.insert("type".to_string(), Value::from(c.kind.as_str()));
                call.insert("function".to_string(), Value::from_object(func));
                Value::from_object(call)
            })
            .collect();
        map.insert("tool_calls".to_string(), Value::from(call_values));
    }
    if let Some(id) = &msg.tool_call_id {
        map.insert("tool_call_id".to_string(), Value::from(id.as_str()));
    }
    if let Some(r) = &msg.reasoning_content {
        map.insert("reasoning_content".to_string(), Value::from(r.as_str()));
    }
    Value::from_object(map)
}

/// Render the reference Jinja template for a conversation, returning the
/// fully rendered prompt STRING (deliberately not tokenized -- tokenization
/// is a separate step the caller performs, exactly like the hand-rolled path
/// does via `Tokenizer::encode`).
///
/// `tools_json` mirrors `Tokenizer::apply_chat_template_with_tools`'s
/// `tools_json: &[&str]` parameter: each entry is a serialised
/// `{"type": "function", "function": {...}}` JSON object string (the same
/// shape `laiath-engine/src/state.rs` builds before calling the hand-rolled
/// path), parsed here into a JSON `Value` list the template can iterate and
/// `tojson`-serialise directly.
///
/// `enable_thinking` is tri-state to match how HF's `apply_chat_template`
/// leaves the `enable_thinking` kwarg genuinely UNSET when the caller doesn't
/// pass it (rather than defaulting it to `true`/`false` in Python before the
/// template ever sees it): `Some(v)` inserts `enable_thinking => v` into the
/// minijinja context exactly as before; `None` OMITS the key entirely, so a
/// template's `{% if enable_thinking is undefined %}`/`is defined` branch
/// fires the same way it would against a real HF unset kwarg, instead of the
/// key being silently coerced to some Rust-side default.
pub fn render(
    env: &Environment<'static>,
    messages: &[ChatMessage],
    tools_json: &[&str],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
) -> Result<String, Error> {
    render_with_bos(env, messages, tools_json, add_generation_prompt, enable_thinking, None)
}

/// `render` plus the template's `bos_token` variable: `Some(t)` inserts `bos_token => t`,
/// `None` omits the key (the output of `render`).
pub fn render_with_bos(
    env: &Environment<'static>,
    messages: &[ChatMessage],
    tools_json: &[&str],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    bos_token: Option<&str>,
) -> Result<String, Error> {
    let message_values: Vec<Value> = messages.iter().map(message_to_value).collect();
    render_values_with_bos(env, message_values, tools_json, add_generation_prompt, enable_thinking, bos_token)
}

/// `message_to_value` plus the template-visible fields of the source JSON message that
/// `ChatMessage` does not model: `reasoning_content`, the `developer` role, and a JSON `null`
/// content (passed as none, like Python `None`, not ""). Used by the HF-golden render guards so
/// a corpus row's fields reach the template.
pub fn message_value_with_json_extras(msg: &ChatMessage, j: &serde_json::Value) -> Value {
    let v = message_to_value(msg);
    let reasoning = j.get("reasoning_content").and_then(|r| r.as_str());
    let developer = j["role"].as_str() == Some("developer");
    let null_content = j["content"].is_null();
    if reasoning.is_none() && !developer && !null_content {
        return v;
    }
    let mut map = std::collections::BTreeMap::new();
    if let Ok(keys) = v.try_iter() {
        for k in keys {
            if let Some(name) = k.as_str() {
                map.insert(name.to_string(), v.get_attr(name).unwrap_or(Value::UNDEFINED));
            }
        }
    }
    if null_content {
        map.insert("content".to_string(), Value::from(()));
    }
    if developer {
        map.insert("role".to_string(), Value::from("developer"));
    }
    if let Some(r) = reasoning {
        map.insert("reasoning_content".to_string(), Value::from(r));
    }
    Value::from_object(map)
}

/// Qwen4-35B-A3B template only (plan.md §39): `message_to_value`, except a folded assistant
/// message (`<think>\nR\n</think>\n\nC`, the api fold form) is split back into
/// `reasoning_content` = R and `content` = C (text after the LAST marker). No trimming: the
/// template trims.
pub(crate) fn qwen4moe_message_to_value(msg: &ChatMessage) -> Value {
    let v = message_to_value(msg);
    if let Some((reasoning, content)) = qwen4moe_split_fold(msg) {
        let mut map = std::collections::BTreeMap::new();
        if let Ok(keys) = v.try_iter() {
            for k in keys {
                if let Some(name) = k.as_str() {
                    map.insert(name.to_string(), v.get_attr(name).unwrap_or(Value::UNDEFINED));
                }
            }
        }
        map.insert("content".to_string(), Value::from(content));
        map.insert("reasoning_content".to_string(), Value::from(reasoning));
        return Value::from_object(map);
    }
    v
}

/// Qwen4-35B-A3B template only (plan.md §40): the fold split of `qwen4moe_message_to_value`,
/// returned as `(reasoning, content)`; `None` when the message is not a folded assistant turn.
pub(crate) fn qwen4moe_split_fold(msg: &ChatMessage) -> Option<(&str, &str)> {
    const CLOSE: &str = "\n</think>\n\n";
    if msg.role == "assistant" && !msg.content_null && msg.content.starts_with("<think>\n") {
        if let Some(end) = msg.content.rfind(CLOSE) {
            let start = "<think>\n".len();
            if end >= start {
                return Some((&msg.content[start..end], &msg.content[end + CLOSE.len()..]));
            }
        }
    }
    None
}

/// `render` over already-built message values (lets a caller carry template-visible fields,
/// e.g. `reasoning_content`, that `ChatMessage` does not model).
pub fn render_values(
    env: &Environment<'static>,
    message_values: Vec<Value>,
    tools_json: &[&str],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
) -> Result<String, Error> {
    render_values_with_bos(env, message_values, tools_json, add_generation_prompt, enable_thinking, None)
}

/// `render_values` plus the template's `bos_token` variable (`None` omits the key).
pub fn render_values_with_bos(
    env: &Environment<'static>,
    message_values: Vec<Value>,
    tools_json: &[&str],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    bos_token: Option<&str>,
) -> Result<String, Error> {
    render_values_with_bos_extra(env, message_values, tools_json, add_generation_prompt, enable_thinking, bos_token, &[])
}

/// `render_values_with_bos` plus extra template variables (e.g. `reasoning_effort`), merged into
/// the context after the existing keys. `extra = &[]` gives the output of `render_values_with_bos`.
pub fn render_values_with_bos_extra(
    env: &Environment<'static>,
    message_values: Vec<Value>,
    tools_json: &[&str],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    bos_token: Option<&str>,
    extra: &[(&str, Value)],
) -> Result<String, Error> {
    let tmpl = env.get_template("chat_template")?;

    let tools_values: Vec<serde_json::Value> = tools_json
        .iter()
        .filter_map(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .collect();

    let ctx = minijinja::context! {
        messages => message_values,
        tools => if tools_values.is_empty() { Value::UNDEFINED } else { Value::from_serialize(&tools_values) },
        add_generation_prompt => add_generation_prompt,
        add_vision_id => false,
        ..minijinja::value::merge_maps([
            match enable_thinking {
                Some(v) => minijinja::context! { enable_thinking => v },
                None => minijinja::context! {},
            },
            match bos_token {
                Some(b) => minijinja::context! { bos_token => b },
                None => minijinja::context! {},
            },
            Value::from_object(
                extra.iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<std::collections::BTreeMap<String, Value>>(),
            ),
        ]),
    };

    tmpl.render(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{ToolCallPayload, Tokenizer};

    fn render_src(src: &str) -> String {
        let env = build_environment(src).expect("template compiles");
        render_values(&env, vec![], &[], false, None).expect("renders")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn generation_tag_renders_like_if_true() {
        for (g, eg) in [("{%- generation -%}", "{%- endgeneration -%}"), ("{% generation %}", "{% endgeneration %}"),
                        ("{%- generation %}", "{% endgeneration -%}")] {
            let with_tag = format!("a{g} b {eg}c");
            let l = if g.starts_with("{%-") { "-" } else { "" };
            let r = if g.ends_with("-%}") { "-" } else { "" };
            let l2 = if eg.starts_with("{%-") { "-" } else { "" };
            let r2 = if eg.ends_with("-%}") { "-" } else { "" };
            let with_if = format!("a{{%{l} if true {r}%}} b {{%{l2} endif {r2}%}}c");
            assert_eq!(render_src(&with_tag), render_src(&with_if), "{with_tag}");
        }
        assert_eq!(render_src("a{%- generation -%} b {%- endgeneration -%}c"), "abc");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn generation_tag_passthrough_is_borrowed() {
        let src = "{% if x %}generation text{% endif %}{{ 'generation' }}";
        assert!(matches!(normalize_generation_tags(src), std::borrow::Cow::Borrowed(s) if s == src));
        let src2 = "a{% generation %}b{% endgeneration %}";
        assert!(matches!(normalize_generation_tags(src2), std::borrow::Cow::Owned(_)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn generation_tag_qwen4_template_compiles() {
        let tpl = include_str!("testdata/qwen4_35b_a3b_chat_template.jinja");
        build_environment(tpl).expect("qwen4 template compiles");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kwarg_conditional_value_renders_like_jinja2() {
        // Jinja2 accepts a conditional as a keyword-argument value; minijinja needs parentheses.
        let src = "{%- set t = '' -%}{%- set ns = namespace(name=t if t else 'x', k=1) -%}{{ ns.name }}{{ ns.k }}";
        assert_eq!(render_src(src), "x1");
        let src2 = "{%- set t = 'a' -%}{%- set ns = namespace(name=t if t else 'x') -%}{{ ns.name }}";
        assert_eq!(render_src(src2), "a");
        // untouched: positional conditional, comparison, strings, plain kwargs
        for s in ["{{ (1 if x else 2) }}", "{{ f(a == b) }}", "{{ 'n=x if y' }}", "{{ namespace(a=1, b='if') }}",
                  "{% set x = 1 if y else 2 %}"] {
            assert!(matches!(parenthesize_kwarg_conditionals(s), std::borrow::Cow::Borrowed(_)), "{s}");
        }
        assert_eq!(parenthesize_kwarg_conditionals("{{ f(a=g(b=1 if c else 2)) }}"), "{{ f(a=g(b=(1 if c else 2))) }}");
        build_environment(include_str!("testdata/muse_glimmer_30b_chat_template.jinja"))
            .expect("muse-glimmer template compiles");
    }

    const DEFAULT_TEST_MODEL: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

    fn test_model() -> Option<String> {
        let path = std::env::var("LAIATH_TEST_GGUF")
            .unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_TEST_MODEL));
        if std::path::Path::new(&path).exists() {
            Some(path)
        } else {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF to override)");
            None
        }
    }

    // ---- A1 template-variable grid helpers (plan invariants R1/TH1) ----
    //
    // The corpus is a GRID generated from the template AST by
    // `tools/tok-conformance/corpus/make_corpus.py`; goldens come from Python
    // Jinja2 (`gen_render_goldens.py`), the independent reference. Cell markers
    // on a corpus line: `thinking_omitted: true` (engine renders
    // `enable_thinking == None`), `omitted`, `add_generation_prompt: false`,
    // `pairwise`.

    const GRID_CORPUS_SRC: &str = include_str!("../../../../tools/tok-conformance/corpus.jsonl");

    /// Registry rows with both `template_jinja` and `render_goldens`, read at
    /// test time from `tools/tok-conformance/models.json` (single source), so a
    /// row added later gets the AST grid and the mutants without a test edit.
    /// Returns (model, template source, goldens source, bos, corpus source); the corpus is the
    /// row's optional `render_corpus` file (repo-relative, read at test time), default
    /// `tools/tok-conformance/corpus.jsonl` (`GRID_CORPUS_SRC`).
    type RegistryRow = (String, String, String, Option<String>, String);

    fn registry_rows() -> Result<Vec<RegistryRow>, String> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let models_src = std::fs::read_to_string(root.join("tools/tok-conformance/models.json"))
            .map_err(|e| format!("models.json unreadable: {e}"))?;
        let reg: serde_json::Value = serde_json::from_str(&models_src)
            .map_err(|e| format!("models.json is not valid JSON: {e}"))?;
        let mut rows = Vec::new();
        let models = reg["models"].as_object().ok_or("models.json has no `models` object")?;
        for (model, row) in models {
            let (Some(t), Some(g)) = (row["template_jinja"].as_str(), row["render_goldens"].as_str())
            else {
                continue;
            };
            let read = |rel: &str| {
                std::fs::read_to_string(root.join(rel)).map_err(|e| format!("{model}: {rel}: {e}"))
            };
            let corpus = match row["render_corpus"].as_str() {
                Some(c) => read(c)?,
                None => GRID_CORPUS_SRC.to_string(),
            };
            rows.push((model.clone(), read(t)?, read(g)?, row["render_bos_token"].as_str().map(str::to_string), corpus));
        }
        if rows.is_empty() {
            return Err("models.json yields no row with template_jinja + render_goldens".to_string());
        }
        Ok(rows)
    }

    /// Same `thinking` string/bool coercion as
    /// `tools/tok-conformance/compare.py::is_thinking_on` and
    /// `gen_render_goldens.py::is_thinking_on` (the corpus is not purely bool,
    /// e.g. `"high"`).
    fn is_thinking_on(v: &serde_json::Value) -> bool {
        let s = match v {
            serde_json::Value::String(s) => s.to_lowercase(),
            serde_json::Value::Bool(b) => b.to_string(),
            _ => return false,
        };
        matches!(s.as_str(), "high" | "medium" | "low" | "true" | "on")
    }

    fn json_str_or_empty(v: &serde_json::Value) -> String {
        match v {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Null | serde_json::Value::Object(_) => String::new(),
            other => other.to_string(),
        }
    }

    fn build_messages(msgs_json: &[serde_json::Value]) -> Vec<ChatMessage> {
        msgs_json
            .iter()
            .map(|m| {
                let role = m["role"].as_str().unwrap_or("user");
                let content = json_str_or_empty(&m["content"]);
                match role {
                    "system" => ChatMessage::system(content),
                    "assistant" => {
                        if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                            let payloads = calls
                                .iter()
                                .map(|c| ToolCallPayload {
                                    id: c["id"].as_str().unwrap_or_default().to_string(),
                                    kind: c["type"].as_str().unwrap_or("function").to_string(),
                                    function_name: c["function"]["name"]
                                        .as_str()
                                        .unwrap_or_default()
                                        .to_string(),
                                    // Same mapping as tests/gguf_guard.rs: a string passes through as
                                    // given, a dict/list is serialized, absent -> "{}".
                                    function_arguments: match &c["function"]["arguments"] {
                                        serde_json::Value::String(s) => s.clone(),
                                        serde_json::Value::Null => "{}".to_string(),
                                        other => other.to_string(),
                                    },
                                })
                                .collect();
                            ChatMessage::assistant_with_tool_calls(content, payloads)
                        } else {
                            ChatMessage::assistant(content)
                        }
                    }
                    "tool" => {
                        ChatMessage::tool(m["tool_call_id"].as_str().unwrap_or_default(), content)
                    }
                    _ => ChatMessage::user(content),
                }
            })
            .collect()
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Mutation {
        /// Faithful engine render.
        Identity,
        /// Rebind enable_thinking (explicit flips; omitted -> Some(!false)).
        Thinking,
        /// Drop the tools variable.
        Tools,
        /// Invert add_generation_prompt.
        GenPrompt,
        /// Drop the last message.
        DropMessage,
        /// Flip one output byte.
        OutputByte,
    }

    /// Engine-side render of one corpus line; `Err` is a render failure text.
    fn engine_render(
        env: &Environment<'static>,
        req: &serde_json::Value,
        m: Mutation,
        bos: Option<&str>,
    ) -> Result<String, String> {
        let messages_json: Vec<serde_json::Value> =
            req["messages"].as_array().cloned().unwrap_or_default();
        let mut messages = build_messages(&messages_json);
        if m == Mutation::DropMessage {
            messages.pop();
        }
        let tools_strings: Vec<String> = if m == Mutation::Tools {
            Vec::new()
        } else {
            req["tools"]
                .as_array()
                .map(|arr| arr.iter().map(|t| t.to_string()).collect())
                .unwrap_or_default()
        };
        let tools_refs: Vec<&str> = tools_strings.iter().map(String::as_str).collect();
        let omitted = req.get("thinking_omitted").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut thinking = if omitted { None } else { Some(is_thinking_on(&req["thinking"])) };
        if m == Mutation::Thinking {
            thinking = Some(!thinking.unwrap_or(false));
        }
        let mut gen_prompt =
            req.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
        if m == Mutation::GenPrompt {
            gen_prompt = !gen_prompt;
        }
        let message_values: Vec<Value> = messages
            .iter()
            .zip(messages_json.iter())
            .map(|(cm, j)| message_value_with_json_extras(cm, j))
            .collect();
        // Optional corpus-line key `reasoning_effort` (string) reaches the template as a variable;
        // absent key = variable omitted.
        let effort: Vec<(&str, Value)> = match req.get("reasoning_effort").and_then(|v| v.as_str()) {
            Some(e) => vec![("reasoning_effort", Value::from(e))],
            None => Vec::new(),
        };
        let s = render_values_with_bos_extra(env, message_values, &tools_refs, gen_prompt, thinking, bos, &effort)
            .map_err(|e| format!("RENDER ERROR: {e:#}"))?;
        if m == Mutation::OutputByte {
            let mut b = s.into_bytes();
            if let Some(x) = b.last_mut() {
                *x ^= 1;
            }
            return Ok(String::from_utf8_lossy(&b).into_owned());
        }
        Ok(s)
    }

    /// `(corpus index, corpus line, golden)` for every golden of a model.
    fn load_cells(goldens_src: &str, corpus_src: &str) -> Vec<(usize, serde_json::Value, String)> {
        #[derive(serde::Deserialize)]
        struct Golden {
            index: usize,
            rendered: String,
        }
        let corpus: Vec<serde_json::Value> = corpus_src
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("corpus line should be valid JSON"))
            .collect();
        let goldens: Vec<Golden> =
            serde_json::from_str(goldens_src).expect("goldens file should be valid JSON");
        goldens
            .into_iter()
            .map(|g| (g.index, corpus[g.index].clone(), g.rendered))
            .collect()
    }

    /// Byte-compare the engine render of every golden cell; prints the report
    /// and returns (mismatches `(index, expected, actual)`, cell count).
    fn compare_cells(
        label: &str,
        template_src: &str,
        goldens_src: &str,
    ) -> (Vec<(usize, String, String)>, usize) {
        let mut env = build_environment(template_src).expect("template should compile");
        pin_strftime_now(&mut env, 2026, 1, 1); // the goldens' fixed instant (gen_render_goldens.py)
        let cells = load_cells(goldens_src, GRID_CORPUS_SRC);
        let mut match_count = 0usize;
        let mut mismatches: Vec<(usize, String, String)> = Vec::new();
        for (index, req, golden) in &cells {
            match engine_render(&env, req, Mutation::Identity, None) {
                Ok(s) if &s == golden => match_count += 1,
                Ok(s) => mismatches.push((*index, golden.clone(), s)),
                Err(e) => mismatches.push((*index, golden.clone(), e)),
            }
        }
        eprintln!("\n=== {label}: {}/{} match ===", match_count, cells.len());
        for (index, expected, actual) in &mismatches {
            eprintln!("--- index {index} MISMATCH ---");
            let min_len = expected.len().min(actual.len());
            let first_diff = expected
                .bytes()
                .zip(actual.bytes())
                .position(|(a, b)| a != b);
            match first_diff {
                Some(i) => {
                    let lo = i.saturating_sub(30);
                    eprintln!(
                        "  first byte diff @ {i}\n  expected(HF)  ...{:?}\n  actual(mini)  ...{:?}",
                        String::from_utf8_lossy(
                            &expected.as_bytes()[lo..(i + 30).min(expected.len())]
                        ),
                        String::from_utf8_lossy(
                            &actual.as_bytes()[lo..(i + 30).min(actual.len())]
                        ),
                    );
                }
                None => eprintln!(
                    "  common prefix identical for {min_len} bytes; length differs (HF={} mini={})",
                    expected.len(),
                    actual.len()
                ),
            }
        }
        eprintln!("=============================================\n");
        (mismatches, cells.len())
    }

    /// R1/TH1 (A1): for every registry row, every cell of the template-variable
    /// grid (omitted / falsy / truthy x message shapes, plus AST-derived
    /// pairwise cells) renders byte-equal to the Python Jinja2 reference, and
    /// every engine-side mutation of an enumerated variable is caught by that
    /// byte compare. Omitted-thinking cells (`thinking_omitted`) render with
    /// `enable_thinking == None`, so the "omit, template default decides"
    /// design decision is covered without a GPU. Variables the engine `render`
    /// cannot rebind (it takes only messages/tools/add_generation_prompt/
    /// enable_thinking) are reported as `engine_unreachable`, not mutated.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_grid_matches_reference() {
        const NON_FREE: [&str; 5] =
            ["messages", "raise_exception", "strftime_now", "namespace", "tojson"];
        let mut enumerated = 0usize;
        let mut caught = 0usize;
        let mut pw_cells = 0usize;
        let mut pw_compared = 0usize;
        let mut failures: Vec<String> = Vec::new();

        let rows = registry_rows();
        assert!(rows.is_ok(), "registry_rows: {:?}", rows.as_ref().err());
        for (model, template_src, goldens_src, bos, corpus_src) in rows.unwrap_or_default() {
            let mut env = build_environment(&template_src).expect("template should compile");
            pin_strftime_now(&mut env, 2026, 1, 1); // the goldens' fixed instant (gen_render_goldens.py)
            let vars: std::collections::BTreeSet<String> = env
                .get_template("chat_template")
                .expect("template registered")
                .undeclared_variables(false)
                .into_iter()
                .filter(|v| !NON_FREE.contains(&v.as_str()))
                .collect();
            let cells = load_cells(&goldens_src, &corpus_src);

            let mut omitted_cells = 0usize;
            for (index, req, golden) in &cells {
                let is_pw = req.get("pairwise").is_some();
                if req.get("omitted").is_some() {
                    omitted_cells += 1;
                }
                if is_pw {
                    pw_cells += 1;
                }
                match engine_render(&env, req, Mutation::Identity, bos.as_deref()) {
                    Ok(s) if &s == golden => {
                        if is_pw {
                            pw_compared += 1;
                        }
                    }
                    Ok(_) => failures.push(format!("{model} cell {index}: render differs from reference")),
                    Err(e) => failures.push(format!("{model} cell {index}: {e}")),
                }
            }

            let reachable = ["enable_thinking", "tools", "add_generation_prompt", "reasoning_effort"];
            let unreachable: Vec<&str> = vars
                .iter()
                .map(String::as_str)
                .filter(|v| !reachable.contains(v))
                .collect();
            eprintln!(
                "RENDER_AXES model={model} vars={} cells={} omitted_cells={omitted_cells} engine_unreachable={}",
                vars.len(),
                cells.len(),
                unreachable.join(",")
            );

            // One engine-side mutant per rebindable enumerated variable, plus
            // the generic message-drop and output-byte mutants.
            let mut mutants: Vec<(&str, Mutation)> = Vec::new();
            for v in &vars {
                match v.as_str() {
                    "enable_thinking" => mutants.push(("enable_thinking", Mutation::Thinking)),
                    "tools" => mutants.push(("tools", Mutation::Tools)),
                    "add_generation_prompt" => {
                        mutants.push(("add_generation_prompt", Mutation::GenPrompt))
                    }
                    _ => {}
                }
            }
            mutants.push(("messages", Mutation::DropMessage));
            mutants.push(("output_byte", Mutation::OutputByte));
            for (name, mutation) in mutants {
                enumerated += 1;
                let diff = cells.iter().any(|(_, req, golden)| {
                    engine_render(&env, req, mutation, bos.as_deref()).map_or(true, |s| &s != golden)
                });
                if diff {
                    caught += 1;
                    eprintln!("MUTANT-CAUGHT mutate_a1_{name} model={model}");
                } else {
                    eprintln!("MUTANT-MISSED mutate_a1_{name} model={model}");
                }
            }
        }

        eprintln!("PAIRWISE cells={pw_cells} compared={pw_compared}");
        eprintln!("MUTANTS enumerated={enumerated} caught={caught}");
        assert!(failures.is_empty(), "grid cells differ from the reference:\n{}", failures.join("\n"));
        assert!(pw_cells > 0, "no pairwise cells in the corpus");
        assert_eq!(enumerated, caught, "an engine-side mutant escaped the byte compare");
    }

    /// Test-local reader of the Qwen XML tool-call text this template renders:
    /// `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function>\n</tool_call>`.
    /// Returns `(name, [(param, raw text)])` per block; the template's own format-example block
    /// (`<function={function-name}>`) is skipped. (`laiath-model` cannot depend on the parser in
    /// `laiath-api` -- that crate depends on this one -- so the production parser is covered by
    /// `laiath-api/tests/tool_registry_test.rs` over the same fixtures.)
    fn parse_qwen_xml_calls(out: &str) -> Vec<(String, Vec<(String, String)>)> {
        let mut calls = Vec::new();
        let mut rest = out;
        while let Some(a) = rest.find("<tool_call>\n<function=") {
            let body_start = a + "<tool_call>\n<function=".len();
            let Some(end) = rest[body_start..].find("</function>\n</tool_call>") else { break };
            let body = &rest[body_start..body_start + end];
            rest = &rest[body_start + end + "</function>\n</tool_call>".len()..];
            let Some(name_end) = body.find(">\n") else { continue };
            let name = &body[..name_end];
            if name == "{function-name}" {
                continue;
            }
            let mut params = Vec::new();
            let mut p = &body[name_end + 2..];
            while let Some(k0) = p.find("<parameter=") {
                let k_start = k0 + "<parameter=".len();
                let k_end = p[k_start..].find(">\n").expect("parameter key end") + k_start;
                let v_start = k_end + 2;
                let v_end = p[v_start..].find("\n</parameter>\n").expect("parameter close") + v_start;
                params.push((p[k_start..k_end].to_string(), p[v_start..v_end].to_string()));
                p = &p[v_end + "\n</parameter>\n".len()..];
            }
            calls.push((name.to_string(), params));
        }
        calls
    }

    /// `Ok(calls checked)` when every assistant tool call of `req` is recovered from `rendered`
    /// with the same name, parameter order and values (string values byte-equal, every other
    /// JSON type parsed back equal).
    fn tool_calls_round_trip(req: &serde_json::Value, rendered: &str) -> Result<usize, String> {
        let expected: Vec<(String, serde_json::Value)> = req["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|m| m.get("tool_calls").and_then(|v| v.as_array()).into_iter().flatten())
            .map(|c| {
                let args = match &c["function"]["arguments"] {
                    serde_json::Value::String(s) => serde_json::from_str(s).expect("arguments JSON"),
                    other => other.clone(),
                };
                (c["function"]["name"].as_str().unwrap_or_default().to_string(), args)
            })
            .collect();
        let got = parse_qwen_xml_calls(rendered);
        if got.len() != expected.len() {
            return Err(format!("expected {} calls, parsed {}", expected.len(), got.len()));
        }
        for ((en, ea), (gn, gp)) in expected.iter().zip(got.iter()) {
            if en != gn {
                return Err(format!("name {en} != {gn}"));
            }
            let eobj = ea.as_object().ok_or("arguments not an object")?;
            if eobj.len() != gp.len() {
                return Err(format!("{en}: {} params expected, {} parsed", eobj.len(), gp.len()));
            }
            for ((ek, ev), (gk, gv)) in eobj.iter().zip(gp.iter()) {
                if ek != gk {
                    return Err(format!("{en}: key {ek} != {gk}"));
                }
                let ok = match ev {
                    serde_json::Value::String(s) => s == gv,
                    _ => serde_json::from_str::<serde_json::Value>(gv).is_ok_and(|p| &p == ev),
                };
                if !ok {
                    return Err(format!("{en}.{ek}: expected {ev}, parsed text {gv:?}"));
                }
            }
        }
        Ok(expected.len())
    }

    /// R12 / l1-tool-call (WP6b): every assistant `tool_calls` entry of the Qwen4-35B-A3B grid
    /// corpus (string and nested object/array/number/bool/null parameter types) renders through
    /// the model's own template and is recovered unchanged by a Qwen XML reader. Positive
    /// control: a corrupted rendering must fail the same check.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_35b_a3b_tool_round_trip() {
        let rows = registry_rows();
        assert!(rows.is_ok(), "registry_rows: {:?}", rows.as_ref().err());
        let row = rows
            .unwrap_or_default()
            .into_iter()
            .find(|r| r.0 == "qwen4_35b_a3b")
            .expect("models.json row qwen4_35b_a3b with template_jinja + render_goldens");
        let (_, template_src, _, bos, corpus_src) = row;
        let env = build_environment(&template_src).expect("template should compile");
        let mut checked = 0usize;
        let mut control_done = false;
        for (i, line) in corpus_src.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let req: serde_json::Value = serde_json::from_str(line).expect("corpus line JSON");
            let has_calls = req["messages"]
                .as_array()
                .is_some_and(|ms| ms.iter().any(|m| m.get("tool_calls").is_some()));
            if !has_calls {
                continue;
            }
            let out = engine_render(&env, &req, Mutation::Identity, bos.as_deref())
                .unwrap_or_else(|e| panic!("cell {i}: {e}"));
            checked += tool_calls_round_trip(&req, &out)
                .unwrap_or_else(|e| panic!("cell {i}: round trip failed: {e}"));
            if !control_done {
                // Corrupt the first parameter value of the first real call (not the template's
                // `{function-name}` format example) with a non-whitespace byte: inserted
                // whitespace would still parse back equal for a JSON (non-string) value.
                let first = parse_qwen_xml_calls(&out)
                    .into_iter()
                    .next()
                    .expect("a real tool call in the rendering");
                let at = out.find(&format!("<tool_call>\n<function={}>\n", first.0)).expect("first real call");
                let close = at + out[at..].find("\n</parameter>").expect("a parameter in the first call");
                let bad = format!("{}#{}", &out[..close], &out[close..]);
                assert!(
                    tool_calls_round_trip(&req, &bad).is_err(),
                    "positive control: corrupted rendering must fail the round trip"
                );
                control_done = true;
            }
        }
        eprintln!("TOOL_ROUND_TRIP model=qwen4_35b_a3b calls_checked={checked}");
        assert!(checked > 0, "no tool_calls cell in the grid corpus");
    }

    /// P0 guard (design doc `chat-template-minijinja-sole.md` B1): the
    /// reference Qwen Jinja idiom `ns.last_query_index`-style branches (and
    /// any future template) rely on `loop.previtem`/`loop.nextitem`, which
    /// minijinja only implements via its `adjacent_loop_items` **default**
    /// feature (not enabled explicitly in `laiath-model/Cargo.toml`'s
    /// `minijinja` dependency spec, which uses default features + `json` +
    /// `preserve_order`). This test renders a tiny standalone template
    /// exercising both attributes so a future
    /// `default-features = false` on the `minijinja` dep fails LOUDLY here
    /// (compile/runtime error on this test) instead of silently breaking the
    /// production chat templates.
    /// A0 (chat-template-minijinja-sole): the HF-render-golden
    /// oracle. Unlike the (now-deleted, #1402 D3) `minijinja_parity_report`
    /// test that used to compare minijinja against the hand-rolled
    /// `chat_template.rs` path DELETED by this migration -- self-referential,
    /// red-team P1 -- this compares minijinja's render against a REAL Python jinja2 render
    /// (`tools/tok-conformance/gen_render_goldens.py`, replicating the exact
    /// sandboxed-environment contract `transformers.apply_chat_template`
    /// builds internally: `ImmutableSandboxedEnvironment(trim_blocks=True,
    /// lstrip_blocks=True)` + `raise_exception`/`strftime_now`/spaced
    /// `tojson`). The template fixture
    /// (`testdata/qwen38_chat_template.jinja`) is the literal
    /// `tokenizer.chat_template` string extracted from the real
    /// Qwen3.8-27B-Q4_K_M.gguf (via
    /// `laiath_model::gguf::GgufFile::get_str("tokenizer.chat_template")`,
    /// dumped on the PTL node and checked in verbatim -- 9993 bytes,
    /// including the model's vision `render_content`/`image_count` macros,
    /// which is itself proof it is the real published template and not
    /// derivable from the hand-rolled ChatML `chat_template.rs` path). So
    /// this test is a genuine minijinja-vs-HF byte-parity check on the real
    /// shipped template, not a reconstruction.
    ///
    /// Corpus/golden alignment is by `index` (0-based line number in
    /// `corpus.jsonl`), matching `gen_render_goldens.py`'s output shape.
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn template_tool_args_use_string_detects_per_template() {
        // decision model / Qwen3.5 / MiniCPM: scalars via `| string`.
        assert!(template_tool_args_use_string(include_str!(
            "testdata/decision_model_4b_chat_template.jinja"
        )));
        assert!(template_tool_args_use_string(include_str!(
            "testdata/minicpm_v47_chat_template.jinja"
        )));
        // Qwen3.8: `args_value | string if args_value is string else ... | tojson`.
        assert!(!template_tool_args_use_string(include_str!(
            "testdata/qwen38_chat_template.jinja"
        )));
    }

    /// V12 `history_calls_rendered_once`: the MiniCPM5 template (`<function name="`) renders
    /// structured history tool calls itself (engine path: `renders_native_tool_history`). A structured assistant tool call renders exactly once in the
    /// template's own markup, with no Qwen `<tool_call>` text.
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn minicpm5_structured_history_tool_call_renders_once() {
        const MINICPM5: &str = include_str!("testdata/minicpm5_2b_chat_template.jinja");
        let env = build_environment(MINICPM5).expect("template should compile");
        let call = crate::tokenizer::ToolCallPayload {
            id: "call_0".into(),
            kind: "function".into(),
            function_name: "record_event".into(),
            function_arguments: r#"{"title": "Quarterly Review", "attendees": 12}"#.into(),
        };
        let msgs = vec![
            ChatMessage::user("Record it."),
            ChatMessage::assistant_with_tool_calls("", vec![call]),
            ChatMessage::tool("call_0", r#"{"status": "ok"}"#),
        ];
        let got = render(&env, &msgs, &[], true, Some(false)).expect("render should succeed");
        let tail = got.split_once("<|im_start|>assistant").map(|(_, t)| t).unwrap_or("");
        assert_eq!(tail.matches("<function name=\"record_event\">").count(), 1, "{got}");
        assert!(tail.contains("<param name=\"attendees\">12</param>"), "{got}");
        assert!(!got.contains("<tool_call>"), "{got}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_matches_hf_golden_qwen38() {
        const TEMPLATE_SRC: &str = include_str!("testdata/qwen38_chat_template.jinja");
        const GOLDENS_SRC: &str =
            include_str!("../../../../tools/tok-conformance/render_goldens_qwen38.json");
        let (mismatches, total) =
            compare_cells("A0 HF-golden render report", TEMPLATE_SRC, GOLDENS_SRC);
        // The fixture is the real GGUF-embedded template, so any non-zero
        // mismatch is a genuine minijinja rendering bug, not a fixture artifact.
        assert!(
            mismatches.is_empty(),
            "{}/{} corpus cases mismatched the HF golden -- see eprintln output above",
            mismatches.len(),
            total
        );
    }

    /// Same A0 HF-render-golden oracle as `render_matches_hf_golden_qwen38`,
    /// for qwen4exp (Qwen3.8-Flash-Next, shares the qwen38 template and goldens).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4exp_render_matches_golden() {
        const TEMPLATE_SRC: &str = include_str!("testdata/qwen38_chat_template.jinja");
        const GOLDENS_SRC: &str =
            include_str!("../../../../tools/tok-conformance/render_goldens_qwen38.json");
        let (mismatches, total) =
            compare_cells("A0 HF-golden render report (qwen4exp)", TEMPLATE_SRC, GOLDENS_SRC);
        assert!(
            mismatches.is_empty(),
            "{}/{} corpus cases mismatched the HF golden -- see eprintln output above",
            mismatches.len(),
            total
        );
    }

    /// Same A0 HF-render-golden oracle as `render_matches_hf_golden_qwen38`, for
    /// Ternary-Bonsai-2.5-27B (arch `qwen35`, S-586). The goldens omit the corpus
    /// cells on which the Bonsai template itself raises (late system message,
    /// unexpected role), as `gen_render_goldens.py` skips errored cells.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_matches_hf_golden_bonsai27b() {
        const TEMPLATE_SRC: &str = include_str!("testdata/bonsai27b_chat_template.jinja");
        const GOLDENS_SRC: &str =
            include_str!("../../../../tools/tok-conformance/render_goldens_bonsai27b.json");
        let (mismatches, total) =
            compare_cells("A0 HF-golden render report (bonsai27b)", TEMPLATE_SRC, GOLDENS_SRC);
        assert!(
            mismatches.is_empty(),
            "{}/{} corpus cases mismatched the HF golden -- see eprintln output above",
            mismatches.len(),
            total
        );
    }

    /// Same A0 HF-render-golden oracle as `render_matches_hf_golden_qwen38`
    /// (see that fn's doc comment for the full rationale), for MiniCPM-V-4.7-35B-A3B
    /// (arch `qwen35moe`, S-586). The template fixture
    /// (`testdata/minicpm_v47_chat_template.jinja`) is the literal
    /// `tokenizer.chat_template` string extracted from the staged
    /// MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf (via
    /// `laiath_model::gguf::GgufFile::get_str("tokenizer.chat_template")`),
    /// checked in verbatim -- 7250 bytes, including `<tool_call>` and
    /// `enable_thinking` handling.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_matches_hf_golden_minicpm_v47() {
        const TEMPLATE_SRC: &str = include_str!("testdata/minicpm_v47_chat_template.jinja");
        const GOLDENS_SRC: &str =
            include_str!("../../../../tools/tok-conformance/render_goldens_minicpm_v47.json");
        let (mismatches, total) = compare_cells(
            "A0 HF-golden render report (minicpm_v47)",
            TEMPLATE_SRC,
            GOLDENS_SRC,
        );
        assert!(
            mismatches.is_empty(),
            "{}/{} corpus cases mismatched the HF golden -- see eprintln output above",
            mismatches.len(),
            total
        );
    }

    /// MiniCPM5-2B GGUF template (WP5a U3):
    /// the GGUF text carries a `<tool_sep>` split block AND a second tool_calls
    /// block guarded by `not has_tool_sep`; a tool call must still render
    /// exactly once per call through minijinja, byte-equal to the Jinja2 golden.
    /// Fails when any tool call is rendered 2+ times.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_tool_history_one_call_per_tool_call() {
        const TEMPLATE_SRC: &str = include_str!("testdata/minicpm5_2b_chat_template.jinja");
        const GOLDENS_SRC: &str =
            include_str!("../../../../tools/tok-conformance/render_goldens_minicpm5_2b.json");
        // Calls in the assistant history turns: text after the first assistant marker
        // (the system turn quotes `<function name="function-name">` as a usage example).
        fn calls_in_history(rendered: &str) -> usize {
            let tail = rendered
                .split_once("<|im_start|>assistant")
                .map(|(_, t)| t)
                .unwrap_or("");
            tail.matches("<function name=").count()
        }
        let env = build_environment(TEMPLATE_SRC).expect("template should compile");
        let cells = load_cells(GOLDENS_SRC, GRID_CORPUS_SRC);
        let mut checked = 0usize;
        for (idx, req, golden) in &cells {
            let want: usize = req["messages"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|m| m["tool_calls"].as_array().map(|t| t.len()).unwrap_or(0))
                        .sum()
                })
                .unwrap_or(0);
            if want == 0 {
                continue;
            }
            let got = engine_render(&env, req, Mutation::Identity, None).expect("render should succeed");
            assert_eq!(&got, golden, "cell {idx}: minijinja render differs from the Jinja2 golden");
            assert_eq!(
                calls_in_history(&got),
                want,
                "cell {idx}: `<function name=` count must equal the tool_calls count"
            );
            assert_eq!(calls_in_history(golden), want, "cell {idx}: golden call count");
            checked += 1;
        }
        assert!(checked >= 1, "no tool_calls cell in the goldens");

        // Two tool_calls plus assistant content, rendered through the engine path.
        let req = serde_json::json!({
            "messages": [
                {"role": "user", "content": "Weather in Madrid and Lisbon?"},
                {"role": "assistant", "content": "Checking both.", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Madrid\"}"}},
                    {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Lisbon\"}"}}
                ]}
            ],
            "thinking": false,
            "add_generation_prompt": false
        });
        let got = engine_render(&env, &req, Mutation::Identity, None).expect("render should succeed");
        assert_eq!(
            calls_in_history(&got),
            2,
            "assistant with 2 tool_calls + content must render exactly 2 calls: {got}"
        );
    }

    /// Same A0 HF-render-golden oracle as `render_matches_hf_golden_qwen38`
    /// (see that fn's doc comment for the full rationale), for
    /// The v1.1 4B AutoThink decision model (arch `qwen35`, S-586). The template
    /// fixture (`testdata/decision_model_4b_chat_template.jinja`) is the
    /// literal `tokenizer.chat_template` string from the Q8_0 GGUF, checked in
    /// verbatim -- 7756 bytes, byte-identical to the BF16 repo's
    /// `chat_template.jinja`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_matches_hf_golden_decision_4b() {
        const TEMPLATE_SRC: &str = include_str!("testdata/decision_model_4b_chat_template.jinja");
        const CORPUS_SRC: &str = include_str!("../../../../tools/tok-conformance/corpus.jsonl");
        const GOLDENS_SRC: &str =
            include_str!("../../../../tools/tok-conformance/render_goldens_decision_model_4b.json");

        let env = build_environment(TEMPLATE_SRC).expect("template should compile");

        let corpus: Vec<serde_json::Value> = CORPUS_SRC
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("corpus line should be valid JSON"))
            .collect();

        #[derive(serde::Deserialize)]
        struct Golden {
            index: usize,
            rendered: String,
        }
        let goldens: Vec<Golden> =
            serde_json::from_str(GOLDENS_SRC).expect("goldens file should be valid JSON");

        // Same `thinking` string/bool coercion as
        // `tools/tok-conformance/compare.py::is_thinking_on` and
        // `gen_render_goldens.py::is_thinking_on`.
        fn is_thinking_on(v: &serde_json::Value) -> bool {
            let s = match v {
                serde_json::Value::String(s) => s.to_lowercase(),
                serde_json::Value::Bool(b) => b.to_string(),
                _ => return false,
            };
            matches!(s.as_str(), "high" | "medium" | "low" | "true" | "on")
        }

        fn json_str_or_empty(v: &serde_json::Value) -> String {
            match v {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Null | serde_json::Value::Object(_) => String::new(),
                other => other.to_string(),
            }
        }

        fn build_messages(msgs_json: &[serde_json::Value]) -> Vec<ChatMessage> {
            msgs_json
                .iter()
                .map(|m| {
                    let role = m["role"].as_str().unwrap_or("user");
                    let content = json_str_or_empty(&m["content"]);
                    match role {
                        "system" => ChatMessage::system(content),
                        "assistant" => {
                            if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                                let payloads = calls
                                    .iter()
                                    .map(|c| ToolCallPayload {
                                        id: c["id"].as_str().unwrap_or_default().to_string(),
                                        kind: c["type"].as_str().unwrap_or("function").to_string(),
                                        function_name: c["function"]["name"]
                                            .as_str()
                                            .unwrap_or_default()
                                            .to_string(),
                                        function_arguments: c["function"]["arguments"]
                                            .as_str()
                                            .unwrap_or("{}")
                                            .to_string(),
                                    })
                                    .collect();
                                ChatMessage::assistant_with_tool_calls(content, payloads)
                            } else {
                                ChatMessage::assistant(content)
                            }
                        }
                        "tool" => ChatMessage::tool(
                            m["tool_call_id"].as_str().unwrap_or_default(),
                            content,
                        ),
                        _ => ChatMessage::user(content),
                    }
                })
                .collect()
        }

        let mut match_count = 0usize;
        let mut mismatches: Vec<(usize, String, String)> = Vec::new();

        for golden in &goldens {
            let req = &corpus[golden.index];
            let messages_json: Vec<serde_json::Value> =
                req["messages"].as_array().cloned().unwrap_or_default();
            let messages = build_messages(&messages_json);
            let tools_strings: Vec<String> = req["tools"]
                .as_array()
                .map(|arr| arr.iter().map(|t| t.to_string()).collect())
                .unwrap_or_default();
            let tools_refs: Vec<&str> = tools_strings.iter().map(String::as_str).collect();
            let enable_thinking = is_thinking_on(&req["thinking"]);

            let rendered = render(&env, &messages, &tools_refs, true, Some(enable_thinking));
            match rendered {
                Ok(s) if s == golden.rendered => {
                    match_count += 1;
                }
                Ok(s) => mismatches.push((golden.index, golden.rendered.clone(), s)),
                Err(e) => mismatches.push((golden.index, golden.rendered.clone(), format!("RENDER ERROR: {e:#}"))),
            }
        }

        eprintln!(
            "\n=== A0 HF-golden render report (decision_4b): {}/{} match ===",
            match_count,
            goldens.len()
        );
        for (index, expected, actual) in &mismatches {
            eprintln!("--- index {index} MISMATCH ---");
            let min_len = expected.len().min(actual.len());
            let mut first_diff = None;
            for (i, (a, b)) in expected.bytes().zip(actual.bytes()).enumerate() {
                if a != b {
                    first_diff = Some(i);
                    break;
                }
            }
            match first_diff {
                Some(i) => {
                    let lo = i.saturating_sub(30);
                    eprintln!(
                        "  first byte diff @ {i}\n  expected(HF)  ...{:?}\n  actual(mini)  ...{:?}",
                        &expected[lo..(i + 30).min(expected.len())],
                        &actual[lo..(i + 30).min(actual.len())],
                    );
                }
                None => eprintln!(
                    "  common prefix identical for {min_len} bytes; length differs (HF={} mini={})",
                    expected.len(),
                    actual.len()
                ),
            }
        }
        eprintln!("=============================================\n");

        assert!(
            mismatches.is_empty(),
            "{}/{} corpus cases mismatched the HF golden -- see eprintln output above",
            mismatches.len(),
            goldens.len()
        );
    }

    /// Same A0 HF-render-golden oracle as `render_matches_hf_golden_qwen38`
    /// (see that fn's doc comment for the full rationale), for
    /// The v1.1 0.8B Instant decision model (arch `qwen35`, S-586). The template
    /// fixture (`testdata/decision_model_08b_chat_template.jinja`) is the
    /// literal `tokenizer.chat_template` string from the Q8_0 GGUF, checked in
    /// verbatim -- 7755 bytes, byte-identical to the BF16 repo's
    /// `tokenizer_config.json` `chat_template`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_matches_hf_golden_decision_08b() {
        const TEMPLATE_SRC: &str = include_str!("testdata/decision_model_08b_chat_template.jinja");
        const CORPUS_SRC: &str = include_str!("../../../../tools/tok-conformance/corpus.jsonl");
        const GOLDENS_SRC: &str =
            include_str!("../../../../tools/tok-conformance/render_goldens_decision_model_08b.json");

        let env = build_environment(TEMPLATE_SRC).expect("template should compile");

        let corpus: Vec<serde_json::Value> = CORPUS_SRC
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("corpus line should be valid JSON"))
            .collect();

        #[derive(serde::Deserialize)]
        struct Golden {
            index: usize,
            rendered: String,
        }
        let goldens: Vec<Golden> =
            serde_json::from_str(GOLDENS_SRC).expect("goldens file should be valid JSON");

        // Same `thinking` string/bool coercion as
        // `tools/tok-conformance/compare.py::is_thinking_on` and
        // `gen_render_goldens.py::is_thinking_on`.
        fn is_thinking_on(v: &serde_json::Value) -> bool {
            let s = match v {
                serde_json::Value::String(s) => s.to_lowercase(),
                serde_json::Value::Bool(b) => b.to_string(),
                _ => return false,
            };
            matches!(s.as_str(), "high" | "medium" | "low" | "true" | "on")
        }

        fn json_str_or_empty(v: &serde_json::Value) -> String {
            match v {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Null | serde_json::Value::Object(_) => String::new(),
                other => other.to_string(),
            }
        }

        fn build_messages(msgs_json: &[serde_json::Value]) -> Vec<ChatMessage> {
            msgs_json
                .iter()
                .map(|m| {
                    let role = m["role"].as_str().unwrap_or("user");
                    let content = json_str_or_empty(&m["content"]);
                    match role {
                        "system" => ChatMessage::system(content),
                        "assistant" => {
                            if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                                let payloads = calls
                                    .iter()
                                    .map(|c| ToolCallPayload {
                                        id: c["id"].as_str().unwrap_or_default().to_string(),
                                        kind: c["type"].as_str().unwrap_or("function").to_string(),
                                        function_name: c["function"]["name"]
                                            .as_str()
                                            .unwrap_or_default()
                                            .to_string(),
                                        function_arguments: c["function"]["arguments"]
                                            .as_str()
                                            .unwrap_or("{}")
                                            .to_string(),
                                    })
                                    .collect();
                                ChatMessage::assistant_with_tool_calls(content, payloads)
                            } else {
                                ChatMessage::assistant(content)
                            }
                        }
                        "tool" => ChatMessage::tool(
                            m["tool_call_id"].as_str().unwrap_or_default(),
                            content,
                        ),
                        _ => ChatMessage::user(content),
                    }
                })
                .collect()
        }

        let mut match_count = 0usize;
        let mut mismatches: Vec<(usize, String, String)> = Vec::new();

        for golden in &goldens {
            let req = &corpus[golden.index];
            let messages_json: Vec<serde_json::Value> =
                req["messages"].as_array().cloned().unwrap_or_default();
            let messages = build_messages(&messages_json);
            let tools_strings: Vec<String> = req["tools"]
                .as_array()
                .map(|arr| arr.iter().map(|t| t.to_string()).collect())
                .unwrap_or_default();
            let tools_refs: Vec<&str> = tools_strings.iter().map(String::as_str).collect();
            let enable_thinking = is_thinking_on(&req["thinking"]);

            let rendered = render(&env, &messages, &tools_refs, true, Some(enable_thinking));
            match rendered {
                Ok(s) if s == golden.rendered => {
                    match_count += 1;
                }
                Ok(s) => mismatches.push((golden.index, golden.rendered.clone(), s)),
                Err(e) => mismatches.push((golden.index, golden.rendered.clone(), format!("RENDER ERROR: {e:#}"))),
            }
        }

        eprintln!(
            "\n=== A0 HF-golden render report (decision_08b): {}/{} match ===",
            match_count,
            goldens.len()
        );
        for (index, expected, actual) in &mismatches {
            eprintln!("--- index {index} MISMATCH ---");
            let min_len = expected.len().min(actual.len());
            let mut first_diff = None;
            for (i, (a, b)) in expected.bytes().zip(actual.bytes()).enumerate() {
                if a != b {
                    first_diff = Some(i);
                    break;
                }
            }
            match first_diff {
                Some(i) => {
                    let lo = i.saturating_sub(30);
                    eprintln!(
                        "  first byte diff @ {i}\n  expected(HF)  ...{:?}\n  actual(mini)  ...{:?}",
                        &expected[lo..(i + 30).min(expected.len())],
                        &actual[lo..(i + 30).min(actual.len())],
                    );
                }
                None => eprintln!(
                    "  common prefix identical for {min_len} bytes; length differs (HF={} mini={})",
                    expected.len(),
                    actual.len()
                ),
            }
        }
        eprintln!("=============================================\n");

        assert!(
            mismatches.is_empty(),
            "{}/{} corpus cases mismatched the HF golden -- see eprintln output above",
            mismatches.len(),
            goldens.len()
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn adjacent_loop_items_previtem_nextitem_work() {
        let mut env = Environment::new();
        env.add_template(
            "loop_adjacent",
            "{% for x in items %}[{{ loop.previtem|default('-') }}|{{ x }}|{{ loop.nextitem|default('-') }}]{% endfor %}",
        )
        .expect("template should compile");
        let tmpl = env.get_template("loop_adjacent").expect("template should be registered");
        let rendered = tmpl
            .render(minijinja::context! { items => vec!["a", "b", "c"] })
            .expect("render should succeed");
        assert_eq!(rendered, "[-|a|b][a|b|c][b|c|-]");
    }

    /// P4 (red-team proof, `chat-template-minijinja-sole` §4.1
    /// C1): proves `render(..., None)` genuinely OMITS the `enable_thinking`
    /// key from the minijinja context -- deferring to the template's own
    /// `{% if enable_thinking is defined %}`-style default -- rather than
    /// silently coercing the missing value to `true` or `false` on the Rust
    /// side. Two tiny synthetic templates are used, one with a default-OFF
    /// idiom and one with a default-ON idiom, so both directions of "the
    /// template's own default wins when the kwarg is unset" are locked, not
    /// just one.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_omit_key_defers_to_template_default() {
        // Default-OFF template: absent/undefined enable_thinking -> OFF branch.
        let default_off_src =
            "{%- if enable_thinking is defined and enable_thinking -%}<think>{%- else -%}<think></think>{%- endif -%}";
        let env = build_environment(default_off_src).expect("template should compile");

        let messages = vec![ChatMessage::user("hi")];

        let omitted = render(&env, &messages, &[], false, None).expect("render should succeed");
        assert_eq!(
            omitted, "<think></think>",
            "None should OMIT the key and defer to the template's default-OFF branch, not coerce to true"
        );

        let explicit_true =
            render(&env, &messages, &[], false, Some(true)).expect("render should succeed");
        assert_eq!(
            explicit_true, "<think>",
            "Some(true) should still take the ON branch (explicit-Some path unchanged)"
        );

        let explicit_false =
            render(&env, &messages, &[], false, Some(false)).expect("render should succeed");
        assert_eq!(
            explicit_false, "<think></think>",
            "Some(false) should still take the OFF branch (explicit-Some path unchanged)"
        );

        // Default-ON template: absent/undefined enable_thinking -> ON branch.
        let default_on_src =
            "{%- if enable_thinking is defined and not enable_thinking -%}<think></think>{%- else -%}<think>{%- endif -%}";
        let env_on = build_environment(default_on_src).expect("template should compile");

        let omitted_on =
            render(&env_on, &messages, &[], false, None).expect("render should succeed");
        assert_eq!(
            omitted_on, "<think>",
            "None should OMIT the key and defer to the template's default-ON branch, not coerce to false"
        );
    }

    /// Design doc B2: locks the non-ASCII axis of the custom `tojson` filter.
    /// HF's `apply_chat_template` calls `json.dumps(..., ensure_ascii=False)`
    /// (Part 2 gap table), i.e. raw UTF-8 (CJK/emoji) is emitted verbatim, NOT
    /// `\uXXXX`-escaped. `to_json_py_spaced`/`tojson_py_spaced` only change
    /// the two structural separators (see that fn's doc comment); the
    /// underlying `serde_json` string escaping already defaults to raw UTF-8
    /// (it only escapes control chars/quote/backslash), so this test is a
    /// regression lock on that already-correct behaviour, not a code change.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tojson_preserves_non_ascii_utf8_not_escaped() {
        let mut env = Environment::new();
        env.add_filter("tojson", tojson_py_spaced);
        env.add_template("tojson_non_ascii", "{{ value | tojson }}")
            .expect("template should compile");
        let tmpl = env.get_template("tojson_non_ascii").expect("template should be registered");
        let value = serde_json::json!({
            "description": "获取当前天气 🌤️",
            "city": "东京",
        });
        let rendered = tmpl
            .render(minijinja::context! { value => Value::from_serialize(&value) })
            .expect("render should succeed");
        assert!(
            rendered.contains("获取当前天气 🌤️"),
            "expected raw UTF-8 (ensure_ascii=False) in output, got: {rendered:?}"
        );
        assert!(
            rendered.contains("东京"),
            "expected raw UTF-8 (ensure_ascii=False) in output, got: {rendered:?}"
        );
        assert!(
            !rendered.contains("\\u"),
            "output should not contain \\uXXXX escapes (ensure_ascii=False), got: {rendered:?}"
        );
    }

    /// MiniCPM5 template calls `tool | tojson(ensure_ascii=False)`: the keyword
    /// form renders byte-identical to the bare form; `ensure_ascii=True` and an
    /// unknown keyword are loud errors.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tojson_accepts_ensure_ascii_false_kwarg() {
        let mut env = Environment::new();
        env.add_filter("tojson", tojson_py_spaced);
        env.add_template("bare", "{{ value | tojson }}").expect("template should compile");
        env.add_template("kw", "{{ value | tojson(ensure_ascii=False) }}").expect("template should compile");
        env.add_template("kw_true", "{{ value | tojson(ensure_ascii=True) }}").expect("template should compile");
        env.add_template("kw_other", "{{ value | tojson(indent=2) }}").expect("template should compile");
        let value = serde_json::json!({"name": "东京", "n": [1, 2]});
        let ctx = minijinja::context! { value => Value::from_serialize(&value) };
        let render = |name: &str| env.get_template(name).expect("registered").render(&ctx);
        let bare = render("bare").expect("bare render");
        assert_eq!(render("kw").expect("kw render"), bare);
        assert!(render("kw_true").is_err());
        assert!(render("kw_other").is_err());
    }

    /// Inkling-2 template (`inkling2_mini_chat_template.jinja:36,114,117`) calls
    /// `tojson(sort_keys=true, separators=(",", ":"))` and `tojson(separators=(",", ":"))`.
    /// Expected strings are Python `json.dumps(v, ..., ensure_ascii=False)` output;
    /// a malformed `separators` is a loud error.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tojson_honours_sort_keys_and_separators_kwargs() {
        let mut env = Environment::new();
        env.add_filter("tojson", tojson_py_spaced);
        let tpls = [
            ("sort_compact", r#"{{ value | tojson(sort_keys=true, separators=(",", ":")) }}"#),
            ("compact", r#"{{ value | tojson(separators=(",", ":")) }}"#),
            ("sort", "{{ value | tojson(sort_keys=true) }}"),
            ("bad_sep", r#"{{ value | tojson(separators=[",", ":", ";"]) }}"#),
        ];
        for (n, t) in tpls {
            env.add_template(n, t).expect("template should compile");
        }
        let value = serde_json::json!({"b": 1, "a": [1, 2.5, {"z": null, "y": "東"}]});
        let ctx = minijinja::context! { value => Value::from_serialize(&value) };
        let render = |name: &str| env.get_template(name).expect("registered").render(&ctx);
        assert_eq!(render("sort_compact").expect("render"), r#"{"a":[1,2.5,{"y":"東","z":null}],"b":1}"#);
        assert_eq!(render("compact").expect("render"), r#"{"b":1,"a":[1,2.5,{"z":null,"y":"東"}]}"#);
        assert_eq!(render("sort").expect("render"), r#"{"a": [1, 2.5, {"y": "東", "z": null}], "b": 1}"#);
        assert!(render("bad_sep").is_err());
    }

    /// V0 for the conv_token_cache canonical-render fix (WL-15 turn-8
    /// degeneration): the `conv_token_cache` splice at handle_open
    /// (state.rs:~4502) assumes the template is "concatenative" -- that
    /// rendering `messages[..N-1]` (no generation prompt) then rendering
    /// `messages[N-1..]` (with generation prompt) and concatenating the
    /// token ids equals rendering the full `messages` in one call (with
    /// generation prompt). If this assumption doesn't hold, the splice
    /// silently produces a prompt the model was never trained on.
    fn check_splice_concatenative(enable_thinking: bool) {
        let Some(path) = test_model() else { return };
        let gguf = crate::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        let messages = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("What is the capital of France?"),
            ChatMessage::assistant("The capital of France is Paris."),
            ChatMessage::user("And what about Germany?"),
        ];

        let whole = tok.apply_chat_template(&messages, true, Some(enable_thinking));
        let prefix = tok.apply_chat_template(&messages[..3], false, Some(enable_thinking));
        let tail = tok.apply_chat_template(&messages[3..], true, Some(enable_thinking));
        let mut spliced = prefix.clone();
        spliced.extend_from_slice(&tail);

        assert_eq!(
            spliced, whole,
            "splice-decomposition mismatch (thinking={enable_thinking}): \
             apply_chat_template(msgs[..3], false, t) ++ apply_chat_template(msgs[3..], true, t) \
             != apply_chat_template(msgs, true, t).\n\
             prefix ({} tokens) = {:?}\n\
             tail ({} tokens) = {:?}\n\
             spliced ({} tokens) = {:?}\n\
             whole ({} tokens) = {:?}",
            prefix.len(), prefix,
            tail.len(), tail,
            spliced.len(), spliced,
            whole.len(), whole,
        );
    }

    /// See [`check_splice_concatenative`]. Split into two independent test
    /// fns (rather than looping both `enable_thinking` values in one fn) so
    /// a failure on one value does NOT short-circuit (via `assert_eq!`
    /// panic) evaluation of the other — each branch needs its own verdict.
    ///
    /// THIS CURRENTLY FAILS on Qwen3.6 for BOTH `enable_thinking` values --
    /// `status="xfail"` (this repo's taxonomy for "known/expected failure",
    /// workloads/test_markers.yaml:37-43; NOT `xfail-strict`, which means
    /// "must fail, passing = bug" -- this is a plain accepted failure).
    /// `status="xfail"` here is registry/catalog metadata ONLY -- unlike the
    /// pytest precedent (which pairs a status marker with a real runtime
    /// `@pytest.mark.xfail`), it does not gate cargo's test runner. `#[ignore]`
    /// is cargo's own mechanism for "don't run/count this by default" and is
    /// what actually keeps `cargo test` green. `#[should_panic]` was tried
    /// and reverted: `check_splice_concatenative` returns early (no panic)
    /// when `test_model()` finds no local GGUF, so on a machine without the
    /// model `#[should_panic]` would itself fail ("test did not panic") --
    /// inverting the intended silent-skip-when-model-absent contract.
    ///
    /// Mechanism: the GGUF chat template's `ns.last_query_index` positional
    /// branch (exercised here via `apply_chat_template`'s minijinja-primary
    /// path, i.e. `render()` in this file -- the actual production renderer
    /// for any real GGUF) wraps an assistant message in an empty
    /// `<think>\n\n</think>\n\n` iff that message's index is AFTER the most
    /// recent real user message in the array being rendered. That's true
    /// when the array is truncated to `messages[..N-1]` (the assistant IS
    /// the last message) and false in the full array (a user message
    /// follows it) -- so truncating breaks the splice's concatenation
    /// assumption by construction, independent of `enable_thinking`. This is
    /// jinja-path-only: the hand-rolled fallback's no-tools variant
    /// (`chat_template.rs::apply_chatml`) is purely concatenative with no
    /// such branch; only its tools-present sibling
    /// (`apply_chatml_tool_call` / `compute_last_query_index` /
    /// `wrap_think = i > last_query_index`) mirrors this logic, and that
    /// variant is never reached by the splice (gated on
    /// `tools_refs.is_empty()`).
    ///
    /// This divergence is EXPOSED by this fix (which for the first time
    /// renders `messages[..N-1]` on its own via `apply_chat_template` at the
    /// cache-write site), not literally pre-existing in the old broken
    /// cache value (which stored truncated `insert_tokens`, not a
    /// standalone render, so it never independently hit this branch the
    /// same way). Scoped OUT of this fix by explicit user decision: the
    /// resulting divergence is +4 tokens per prompt (the empty think-block
    /// wrapper) vs. the ~2000-token turn-8 omission bug this fix closes --
    /// about three orders of magnitude smaller. See the cache-write site in
    /// `state.rs` (`finalize`) for the accepted-trade-off note.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T1", status="xfail", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "known-failing: caught a real pre-existing bug in the handle_open conv_token_cache splice (the template is NOT concatenative -- ns.last_query_index positional branch); out of scope for the WL-15 canonical-render fix, +4 tokens/prompt vs. the ~2000-token defect fixed -- un-ignore once the splice mechanism itself is fixed"]
    fn conv_token_cache_splice_is_concatenative_thinking_true() {
        check_splice_concatenative(true);
    }

    /// See [`check_splice_concatenative`] and the `_thinking_true` sibling's
    /// doc comment for the full explanation of why this is `status="xfail"`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T1", status="xfail", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "known-failing: caught a real pre-existing bug in the handle_open conv_token_cache splice (the template is NOT concatenative -- ns.last_query_index positional branch); out of scope for the WL-15 canonical-render fix, +4 tokens/prompt vs. the ~2000-token defect fixed -- un-ignore once the splice mechanism itself is fixed"]
    fn conv_token_cache_splice_is_concatenative_thinking_false() {
        check_splice_concatenative(false);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    // Oracle: values fixed by construction (error message text, Python-repr format),
    // same Python-parity expectations the `render_*` tests of `mod tests` use.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp26_strftime_now_formats_like_python() {
        // real clock: HF `datetime.now().strftime('%Y-%m-%d')`
        let env = build_environment("{{ strftime_now('%Y-%m-%d') }}").expect("compile");
        let out = env.get_template("chat_template").expect("template").render(()).expect("renders");
        assert_eq!(out, chrono::Local::now().format("%Y-%m-%d").to_string());
        // pinned instant, as the golden oracle's `_FIXED_NOW = datetime(2026, 1, 1)`
        let mut env = build_environment("{{ strftime_now('%Y-%m-%d %H:%M %a %b') }}").expect("compile");
        pin_strftime_now(&mut env, 2026, 1, 1);
        let out = env.get_template("chat_template").expect("template").render(()).expect("renders");
        assert_eq!(out, "2026-01-01 00:00 Thu Jan");
        // an unrenderable format is a loud error, not a different string
        let direct = strftime_now("%Q".to_string()).expect_err("unknown specifier errs");
        assert_eq!(direct.kind(), ErrorKind::InvalidOperation);
        let tz = strftime_now("%Z".to_string()).expect_err("%Z on a naive time errs");
        assert_eq!(tz.kind(), ErrorKind::InvalidOperation);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp26_py_str_map_uses_python_repr_items() {
        let v = Value::from_serialize(serde_json::json!({"a": 1, "b": "x'y"}));
        assert_eq!(py_str(&v), "{'a': 1, 'b': \"x'y\"}");
        let empty = Value::from_serialize(serde_json::json!({}));
        assert_eq!(py_str(&empty), "{}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp26_map_renders_via_formatter_as_python_dict() {
        let env = build_environment("{{ m }}").expect("compile");
        let out = env
            .get_template("chat_template")
            .expect("template")
            .render(minijinja::context! { m => Value::from_serialize(serde_json::json!({"k": [1, 2.5]})) })
            .expect("render");
        assert_eq!(out, "{'k': [1, 2.5]}");
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    // Oracle: Python repr() text fixed by construction (same parity rules as `mod tests`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28q_py_float_repr_special_and_exponent_forms() {
        assert_eq!(py_float_repr(f64::NAN), "nan");
        assert_eq!(py_float_repr(f64::INFINITY), "inf");
        assert_eq!(py_float_repr(f64::NEG_INFINITY), "-inf");
        assert_eq!(py_float_repr(1e16), "1e+16");
        assert_eq!(py_float_repr(1.5e20), "1.5e+20");
        assert_eq!(py_float_repr(1e-5), "1e-05");
        assert_eq!(py_float_repr(3.0), "3.0");
        assert_eq!(py_float_repr(2.5), "2.5");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28q_py_str_repr_quotes_and_escapes() {
        assert_eq!(py_str_repr("plain"), "'plain'");
        assert_eq!(py_str_repr("it's"), "\"it's\"");
        assert_eq!(py_str_repr("a'b\"c"), r#"'a\'b"c'"#);
        assert_eq!(py_str_repr("a\"b"), "'a\"b'");
        assert_eq!(py_str_repr("x\\y\nz\rw\tv"), r"'x\\y\nz\rw\tv'");
        assert_eq!(py_str_repr("\u{1}\u{7f}"), r"'\x01\x7f'");
        assert_eq!(py_str_repr("h\u{e9}"), "'h\u{e9}'");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_to_value_content_null_renders_as_none() {
        let env = build_environment(
            "{% for m in messages %}{{ m.content is none }}|{{ m.content | tojson }};{% endfor %}",
        )
        .expect("template should compile");
        let mut null_msg = ChatMessage::tool("c1", "");
        null_msg.content_null = true;
        let msgs = vec![null_msg, ChatMessage::user("x")];
        let out = render(&env, &msgs, &[], false, None).expect("render");
        // Python-compatible bool rendering (as HF Jinja): `True` / `False`.
        assert_eq!(out, r#"True|null;False|"x";"#);
    }

    const GEMMA4_26B_TEMPLATE: &str = include_str!("testdata/gemma4_26b_chat_template.jinja");

    /// RT-81: the serving render of a `reasoning_content` field is verbatim and equals the
    /// json-extras render (gemma4 template :233-236 does not trim the field).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_content_gemma4_verbatim() {
        let env = build_environment(GEMMA4_26B_TEMPLATE).expect("template should compile");
        for field in ["\nwhy \n", "   "] {
            let mut asst = ChatMessage::assistant("ans");
            asst.reasoning_content = Some(field.to_string());
            let msgs = vec![ChatMessage::user("q"), asst];
            let serving = render_with_bos(&env, &msgs, &[], false, Some(true), Some("<bos>"))
                .expect("serving render");
            let j = serde_json::json!([
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "ans", "reasoning_content": field},
            ]);
            let values: Vec<Value> = msgs
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let mut plain = m.clone();
                    plain.reasoning_content = None;
                    message_value_with_json_extras(&plain, &j[i])
                })
                .collect();
            let extras = render_values_with_bos(&env, values, &[], false, Some(true), Some("<bos>"))
                .expect("extras render");
            assert_eq!(serving, extras, "field {field:?}");
            let expect = format!("<|channel>thought\n{field}\n<channel|>");
            assert!(serving.contains(&expect), "field {field:?}: {serving:?}");
        }
    }

    /// DA-29 [invariant]: no field -> the key is absent (template sees undefined).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_content_absent_key_undefined() {
        let v = message_to_value(&ChatMessage::assistant("x"));
        assert!(v.get_attr("reasoning_content").unwrap().is_undefined());
        let mut m = ChatMessage::assistant("x");
        m.reasoning_content = Some(String::new());
        let v = message_to_value(&m);
        assert_eq!(v.get_attr("reasoning_content").unwrap().as_str(), Some(""));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28q_message_value_json_extras_all_fields_and_passthrough() {
        let msg = ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
            tool_calls: None,
            tool_call_id: None, content_null: false, content_parts: None, reasoning_content: None,
        };
        let plain = message_value_with_json_extras(&msg, &serde_json::json!({"role": "user", "content": "hi"}));
        assert_eq!(plain.get_attr("role").unwrap().as_str(), Some("user"));
        assert!(plain.get_attr("reasoning_content").unwrap().is_undefined());

        let extra = message_value_with_json_extras(
            &msg,
            &serde_json::json!({"role": "developer", "content": null, "reasoning_content": "think"}),
        );
        assert_eq!(extra.get_attr("role").unwrap().as_str(), Some("developer"));
        assert!(extra.get_attr("content").unwrap().is_none());
        assert_eq!(extra.get_attr("reasoning_content").unwrap().as_str(), Some("think"));
    }
}
