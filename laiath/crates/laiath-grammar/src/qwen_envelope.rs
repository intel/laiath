// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature="M6-grammar").
// (Stage 2 audit: 2026-04-29)

//! OpenAI tool-schema -> llguidance Lark grammar for the Qwen3.5/3.6
//! XML-in-XML envelope.
//!
//! Produces byte-for-byte identical output to the reference Python for the probe's
//! 5 fixture samples.

use serde_json::Value;

use crate::GrammarError;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const FUNC_OPEN: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

/// Emit a Lark string literal. Escapes `\`, `"`, and control chars
/// `\n` / `\t` / `\r`. Order matches the Python reference: backslash
/// first, then quote, then control characters.
fn lark_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Lark alternation of quoted enum values.
fn enum_alternatives(enum_vals: &[Value]) -> String {
    let parts: Vec<String> = enum_vals
        .iter()
        .map(|v| match v {
            Value::String(s) => lark_string(s),
            other => lark_string(&other.to_string()),
        })
        .collect();
    parts.join(" | ")
}

fn strip_wrapper(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

/// Extract the function name out of a tool JSON spec.
pub fn function_name(tool: &Value) -> Option<&str> {
    strip_wrapper(tool).get("name").and_then(|v| v.as_str())
}

fn function_rule(tool: &Value, idx: usize, out_lines: &mut Vec<String>) -> Result<String, GrammarError> {
    let fn_obj = strip_wrapper(tool);
    let name = fn_obj
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| GrammarError::Schema("tool missing `name`".into()))?;
    let params = fn_obj.get("parameters").cloned().unwrap_or(Value::Null);
    let empty_map = serde_json::Map::new();
    let props: &serde_json::Map<String, Value> = params
        .get("properties")
        .and_then(|v| v.as_object())
        .unwrap_or(&empty_map);
    let required: Vec<String> = params
        .get("required")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();

    let rule_name = format!("f_{idx}");

    // Local buffer so we can insert the `f_N: ...` header at the top after
    // we know the body — matches the Python helper's final `lines.insert(0, ...)`.
    let mut local: Vec<String> = Vec::new();
    let mut param_rule_names: Vec<(String, bool)> = Vec::new();

    for (i, (key, schema)) in props.iter().enumerate() {
        let pname = format!("{rule_name}_p{i}_{key}");
        let enum_vals = schema.get("enum").and_then(|v| v.as_array());

        let head = lark_string(&format!("{PARAM_OPEN}{key}>\n"));
        let tail = lark_string(&format!("\n{PARAM_CLOSE}\n"));

        let schema_type = schema.get("type").and_then(|v| v.as_str());

        if let Some(enum_vals) = enum_vals {
            let value_rule = format!("({})", enum_alternatives(enum_vals));
            local.push(format!("{pname}: {head} {value_rule} {tail}"));
        } else if schema_type == Some("boolean") {
            let value_rule = format!("({})", enum_alternatives(&[Value::Bool(true), Value::Bool(false)]));
            local.push(format!("{pname}: {head} {value_rule} {tail}"));
        } else if schema_type == Some("integer") {
            let val_term = format!("v_{rule_name}_{i}");
            local.push(format!("{val_term}: /-?[0-9]+/"));
            local.push(format!("{pname}: {head} {val_term} {tail}"));
        } else {
            let val_term = format!("v_{rule_name}_{i}");
            let suffix_str = format!("\n{PARAM_CLOSE}");
            // Lazy terminal: `suffix="\n</parameter>"` makes the regex stop
            // just before the delimiter. Outer rule then consumes the
            // trailing "\n".
            local.push(format!(
                "{val_term}[suffix={}]: /(.|\\n)+/",
                lark_string(&suffix_str)
            ));
            local.push(format!(
                "{pname}: {head} {val_term} {}",
                lark_string("\n")
            ));
        }
        param_rule_names.push((pname, required.iter().any(|r| r == key)));
    }

    let body_parts: Vec<String> = param_rule_names
        .iter()
        .map(|(pname, is_req)| {
            if *is_req {
                pname.clone()
            } else {
                format!("{pname}?")
            }
        })
        .collect();
    let func_body = body_parts.join(" ");

    let head = lark_string(&format!("{FUNC_OPEN}{name}>\n"));
    let tail = lark_string(FUNC_CLOSE);
    // Python reference: `f"{rule_name}: {head} {func_body} {tail}".strip()`.
    // When `func_body` is empty (no parameters), we must still emit a
    // well-formed rule — the Python `.strip()` just trims outer whitespace
    // but leaves the double-space between head and tail. We reproduce that.
    let header = if func_body.is_empty() {
        format!("{rule_name}: {head}  {tail}")
    } else {
        format!("{rule_name}: {head} {func_body} {tail}")
    }
    .trim()
    .to_string();
    local.insert(0, header);

    out_lines.extend(local);
    Ok(rule_name)
}

/// Emit a full Lark grammar for a Qwen XML-in-XML tool-call envelope.
///
/// `tools` is an OpenAI-style array; each element is either
/// `{"type":"function","function":{...}}` or the inner function object
/// directly. The grammar produced matches the exact byte format Qwen's
/// Jinja template emits.
pub fn tools_to_lark(tools: &[Value]) -> Result<String, GrammarError> {
    tools_to_lark_ext(tools, /* single = */ false)
}

/// Like [`tools_to_lark`] but when `single == true`, the `start` rule is
/// `tool_call` (exactly one call) rather than `tool_call+` (one or more).
/// Used for `parallel_tool_calls=false` OpenAI semantics.
pub fn tools_to_lark_ext(tools: &[Value], single: bool) -> Result<String, GrammarError> {
    if tools.is_empty() {
        return Err(GrammarError::Schema("tools must be non-empty".into()));
    }

    let mut rules: Vec<String> = Vec::new();
    let mut func_alts: Vec<String> = Vec::new();
    for (i, tool) in tools.iter().enumerate() {
        let top = function_rule(tool, i, &mut rules)?;
        func_alts.push(top);
    }

    let tool_call_head = lark_string(&format!("{OPEN}\n"));
    let tool_call_tail = lark_string(&format!("\n{CLOSE}"));

    let mut grammar = Vec::<String>::new();
    grammar.push("// Auto-generated from OpenAI tools schema — do not edit by hand.".into());
    grammar.push("// Format: Qwen3.5/3.6-35B-A3B XML-in-XML tool-call envelope.".into());
    grammar.push(String::new());
    grammar.push(if single {
        "start: tool_call".into()
    } else {
        "start: tool_call+".into()
    });
    grammar.push(format!(
        "tool_call: {tool_call_head} func_any {tool_call_tail} NL?"
    ));
    grammar.push(format!("func_any: {}", func_alts.join(" | ")));
    grammar.push(String::new());
    grammar.extend(rules);
    grammar.push(String::new());
    grammar.push("NL: /\\n/".into());

    let mut out = grammar.join("\n");
    out.push('\n');
    Ok(out)
}

/// Emit a grammar narrowed to a single named function out of the `tools`
/// array. Returns `GrammarError::Schema` if the name is not found.
pub fn tools_to_lark_named(tools: &[Value], name: &str) -> Result<String, GrammarError> {
    tools_to_lark_named_ext(tools, name, /* single = */ false)
}

/// Like [`tools_to_lark_named`] with `parallel_tool_calls=false` semantics.
pub fn tools_to_lark_named_ext(
    tools: &[Value],
    name: &str,
    single: bool,
) -> Result<String, GrammarError> {
    let matching: Vec<&Value> = tools
        .iter()
        .filter(|t| function_name(t) == Some(name))
        .collect();
    if matching.is_empty() {
        return Err(GrammarError::Schema(format!(
            "tool_choice named function `{name}` not found in tools[]"
        )));
    }
    let owned: Vec<Value> = matching.into_iter().cloned().collect();
    tools_to_lark_ext(&owned, single)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        })]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn scenario_03_grammar_matches_python() {
        let expected = include_str!("../tests/fixtures/scenario_03_snapshot/grammar.lark");
        let got = tools_to_lark(&weather_tools()).unwrap();
        assert_eq!(got, expected);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn weather_with_enum_unit_grammar_matches_python() {
        let expected = include_str!("../tests/fixtures/weather_with_enum_unit/grammar.lark");
        let got = tools_to_lark(&weather_tools()).unwrap();
        assert_eq!(got, expected);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parallel_two_cities_grammar_matches_python() {
        // parallel fixture uses same WEATHER_TOOLS schema — the body has two
        // tool_call blocks but the grammar is identical to scenario_03.
        let expected = include_str!("../tests/fixtures/parallel_two_cities/grammar.lark");
        let got = tools_to_lark(&weather_tools()).unwrap();
        assert_eq!(got, expected);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vllm_dallas_tx_fahrenheit_grammar_matches_python() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "state": {"type": "string"},
                        "unit": {"type": "string"}
                    },
                    "required": ["city", "state", "unit"]
                }
            }
        })];
        let expected = include_str!("../tests/fixtures/vllm_dallas_tx_fahrenheit/grammar.lark");
        let got = tools_to_lark(&tools).unwrap();
        assert_eq!(got, expected);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multiline_json_parameter_grammar_matches_python() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "calculate_area",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "shape": {"type": "string"},
                        "dimensions": {"type": "string"},
                        "precision": {"type": "string"}
                    },
                    "required": ["shape", "dimensions", "precision"]
                }
            }
        })];
        let expected = include_str!("../tests/fixtures/multiline_json_parameter/grammar.lark");
        let got = tools_to_lark(&tools).unwrap();
        assert_eq!(got, expected);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn named_selects_single_function() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "foo",
                    "parameters": {"type":"object","properties":{"x":{"type":"string"}},"required":["x"]}
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "bar",
                    "parameters": {"type":"object","properties":{"y":{"type":"string"}},"required":["y"]}
                }
            }),
        ];
        let g = tools_to_lark_named(&tools, "bar").unwrap();
        assert!(g.contains("<function=bar>"));
        assert!(!g.contains("<function=foo>"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn named_unknown_function_errors() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "foo",
                "parameters": {"type":"object","properties":{}}
            }
        })];
        let err = tools_to_lark_named(&tools, "nope").unwrap_err();
        assert!(format!("{err}").contains("tool_choice named function"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn empty_tools_errors() {
        let err = tools_to_lark(&[]).unwrap_err();
        assert!(format!("{err}").contains("must be non-empty"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn single_variant_emits_singular_start_rule() {
        // parallel_tool_calls=false contract: grammar must accept exactly
        // one tool_call block, not one-or-more. Lark syntax for this is
        // `start: tool_call` (no `+` suffix).
        let g = tools_to_lark_ext(&weather_tools(), /* single */ true).unwrap();
        assert!(
            g.contains("start: tool_call\n"),
            "single=true must produce 'start: tool_call' (no +), got:\n{g}"
        );
        assert!(
            !g.contains("start: tool_call+"),
            "single=true must NOT produce 'tool_call+', got:\n{g}"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parallel_variant_emits_plus_start_rule() {
        // parallel_tool_calls=true (default) admits one or more.
        let g = tools_to_lark_ext(&weather_tools(), /* single */ false).unwrap();
        assert!(
            g.contains("start: tool_call+"),
            "single=false must produce 'start: tool_call+', got:\n{g}"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn named_single_variant_emits_singular_start_rule() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "foo",
                "parameters": {"type":"object","properties":{"x":{"type":"string"}},"required":["x"]}
            }
        })];
        let g = tools_to_lark_named_ext(&tools, "foo", /* single */ true).unwrap();
        assert!(g.contains("start: tool_call\n"));
        assert!(!g.contains("start: tool_call+"));
    }
}

#[cfg(test)]
mod cov_tests {
    // wave 2 (WP27b2): coverage tests, test-only.
    use super::*;
    use serde_json::json;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b2_tool_missing_name_errors() {
        // Runs the `ok_or_else` closure of `function_rule` (R-CLOSURE).
        let tools = vec![json!({"type": "function", "function": {"parameters": {"type": "object"}}})];
        let err = tools_to_lark(&tools).unwrap_err();
        assert!(matches!(err, GrammarError::Schema(_)));
        assert_eq!(format!("{err}"), "invalid schema: tool missing `name`");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b2_lark_string_escapes_and_enum_alternatives() {
        assert_eq!(lark_string("a\\b\"c\nd\te\r"), "\"a\\\\b\\\"c\\nd\\te\\r\"");
        let alts = enum_alternatives(&[json!("x"), json!(1), json!(true)]);
        assert_eq!(alts, "\"x\" | \"1\" | \"true\"");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b2_param_kinds_and_bare_function() {
        let tools = vec![
            json!({"name": "bare"}),
            json!({"name": "typed", "parameters": {"type": "object", "properties": {
                "n": {"type": "integer"},
                "flag": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["a", 2]}
            }, "required": ["n"]}}),
        ];
        let g = tools_to_lark(&tools).unwrap();
        assert!(g.contains("f_0: \"<function=bare>\\n\"  \"</function>\"\n"), "{g}");
        assert!(g.contains("v_f_1_0: /-?[0-9]+/"), "{g}");
        assert!(g.contains("(\"true\" | \"false\")"), "{g}");
        assert!(g.contains("(\"a\" | \"2\")"), "{g}");
        // required param bare, optional ones suffixed with `?`
        assert!(g.contains("f_1_p0_n f_1_p1_flag? f_1_p2_mode?"), "{g}");
        assert_eq!(function_name(&tools[0]), Some("bare"));
    }
}
