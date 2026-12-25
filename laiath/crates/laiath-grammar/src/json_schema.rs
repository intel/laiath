// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Build an llguidance grammar from an OpenAI `response_format` payload.
//!
//! Supports two shapes:
//! - `{"type":"json_schema", "json_schema": {"name":..., "schema": {...}, "strict": bool}}`
//!   — full JSON schema validation
//! - `{"type":"json_object"}` — shorthand for `{"type":"object"}`
//!
//! The `strict` flag governs whether `additionalProperties: false` is
//! injected into every object schema that doesn't already set it. This
//! mirrors OpenAI's structured-outputs semantics.

use llguidance::api::TopLevelGrammar;
use serde_json::{Map, Value};

use crate::GrammarError;

/// Compile a raw JSON schema into an llguidance `TopLevelGrammar`.
///
/// When `strict` is true, the schema is walked and every object node that
/// lacks `additionalProperties` gets `additionalProperties: false` added.
pub fn response_format_to_grammar(
    schema: &Value,
    strict: bool,
) -> Result<TopLevelGrammar, GrammarError> {
    let prepared = if strict {
        let mut cloned = schema.clone();
        enforce_additional_properties(&mut cloned);
        cloned
    } else {
        schema.clone()
    };
    Ok(TopLevelGrammar::from_json_schema(prepared))
}

/// Shorthand for `{"type":"json_object"}`.
pub fn json_object_grammar() -> TopLevelGrammar {
    TopLevelGrammar::from_json_schema(serde_json::json!({ "type": "object" }))
}

fn enforce_additional_properties(value: &mut Value) {
    match value {
        Value::Object(map) => {
            // Only inject on object schemas: `type: object` OR declares `properties`.
            let is_object_schema = map.get("type").and_then(|v| v.as_str()) == Some("object")
                || map.contains_key("properties");
            if is_object_schema && !map.contains_key("additionalProperties") {
                map.insert("additionalProperties".to_string(), Value::Bool(false));
            }
            for (_, child) in map.iter_mut() {
                enforce_additional_properties(child);
            }
            let _ = map; // silence unused
            descend_keywords(value);
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                enforce_additional_properties(item);
            }
        }
        _ => {}
    }
}

/// Helper — nothing else to do once `enforce_additional_properties` has
/// recursed through the object's children. Kept as a seam for future schema
/// rewriting (e.g. $ref pinning).
fn descend_keywords(_v: &mut Value) {}

/// Normalise a raw `response_format` payload into either a JSON schema
/// `TopLevelGrammar` or a plain "reject-nothing" marker. Returns
/// `Ok(None)` for `{"type":"text"}`, the no-op case.
pub fn response_format_payload_to_grammar(
    payload: &Value,
) -> Result<Option<TopLevelGrammar>, GrammarError> {
    let ty = payload
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| GrammarError::Schema("response_format missing `type`".into()))?;
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(json_object_grammar())),
        "json_schema" => {
            let js = payload
                .get("json_schema")
                .ok_or_else(|| GrammarError::Schema("response_format.json_schema missing".into()))?;
            let schema = js.get("schema").ok_or_else(|| {
                GrammarError::Schema("response_format.json_schema.schema missing".into())
            })?;
            let strict = js.get("strict").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(Some(response_format_to_grammar(schema, strict)?))
        }
        other => Err(GrammarError::Schema(format!(
            "unsupported response_format.type `{other}`"
        ))),
    }
}

/// Extract the base JSON schema out of a `response_format` payload (if any).
/// Used by the cache to derive a canonical schema hash.
pub fn response_format_base_schema(payload: &Value) -> Option<Value> {
    let ty = payload.get("type").and_then(|v| v.as_str())?;
    match ty {
        "json_object" => Some(Value::Object({
            let mut m = Map::new();
            m.insert("type".into(), Value::String("object".into()));
            m
        })),
        "json_schema" => payload
            .get("json_schema")
            .and_then(|js| js.get("schema"))
            .cloned(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::*;
    use serde_json::json;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strict_adds_additional_properties_false() {
        let mut v = json!({
            "type": "object",
            "properties": { "name": {"type": "string"} },
            "required": ["name"]
        });
        enforce_additional_properties(&mut v);
        assert_eq!(v["additionalProperties"], json!(false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn non_strict_leaves_schema_untouched() {
        let schema = json!({
            "type": "object",
            "properties": {"name": {"type": "string"}}
        });
        let _ = response_format_to_grammar(&schema, false).unwrap();
        // Grammar compiled — nothing else to assert structurally here since
        // TopLevelGrammar is opaque; the acceptance test lives in
        // session::tests::response_format_json_schema_round_trip.
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn json_object_shortcut() {
        let payload = json!({"type":"json_object"});
        assert!(response_format_payload_to_grammar(&payload).unwrap().is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn text_is_no_op() {
        let payload = json!({"type":"text"});
        assert!(response_format_payload_to_grammar(&payload).unwrap().is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn missing_type_errors() {
        let payload = json!({});
        let e = response_format_payload_to_grammar(&payload).unwrap_err();
        assert!(format!("{e}").contains("missing `type`"));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use serde_json::json;

    fn schema_err(payload: Value) -> String {
        match response_format_payload_to_grammar(&payload) {
            Ok(_) => panic!("expected a Schema error"),
            Err(e) => format!("{e}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_json_schema_missing_json_schema_key_errors() {
        let msg = schema_err(json!({"type": "json_schema"}));
        assert!(msg.contains("response_format.json_schema missing"), "{msg}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_json_schema_missing_schema_key_errors() {
        let msg = schema_err(json!({"type": "json_schema", "json_schema": {"name": "x"}}));
        assert!(msg.contains("response_format.json_schema.schema missing"), "{msg}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_unsupported_type_errors_with_name() {
        let msg = schema_err(json!({"type": "bogus"}));
        assert!(msg.contains("unsupported response_format.type `bogus`"), "{msg}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_base_schema_per_type() {
        assert_eq!(
            response_format_base_schema(&json!({"type": "json_object"})),
            Some(json!({"type": "object"}))
        );
        assert_eq!(response_format_base_schema(&json!({"type": "text"})), None);
        assert_eq!(response_format_base_schema(&json!({"nope": 1})), None);
        assert_eq!(
            response_format_base_schema(
                &json!({"type": "json_schema", "json_schema": {"schema": {"type": "string"}}})
            ),
            Some(json!({"type": "string"}))
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_strict_recurses_arrays_and_nested_objects() {
        let mut v = json!({
            "type": "object",
            "properties": {"a": {"properties": {"b": {"type": "string"}}}},
            "anyOf": [{"type": "object"}],
            "x": {"type": "object", "additionalProperties": true}
        });
        enforce_additional_properties(&mut v);
        assert_eq!(v["additionalProperties"], json!(false));
        assert_eq!(v["properties"]["a"]["additionalProperties"], json!(false));
        assert_eq!(v["anyOf"][0]["additionalProperties"], json!(false));
        assert_eq!(v["x"]["additionalProperties"], json!(true));
    }
}
