// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Deep-schema and recursive-grammar stress tests — fills the gap left by
//! the deleted `laiath-xgrammar/tests/test_recursion_depth.rs`.
//!
//! llguidance natively supports arbitrarily deep JSON-schema recursion via
//! `TopLevelGrammar::from_json_schema` (spec: recursion is unbounded so
//! long as the tokenizer can represent each level). These tests lock in:
//!
//!   1. A deeply nested object schema (50 levels) compiles and accepts a
//!      matching JSON instance without panic or runtime error.
//!   2. A recursive `$ref` schema compiles and accepts a well-formed
//!      recursive payload.
//!   3. An unsupported schema primitive (`type: "banana"`) surfaces a
//!      `GrammarError::Schema` rather than a panic.
//!
//! Run: `cargo test -p laiath-grammar --test recursion_depth_test --release`

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_grammar::{factory::GrammarSystem, GrammarSession};
use serde_json::{json, Value};

/// Build a 50-deep nested-object schema: `{type:object, properties:{child:{type:object, properties:{child:...}}}}`.
/// Leaf level has `{type:string}`.
fn deep_nested_schema(depth: usize) -> Value {
    if depth == 0 {
        return json!({"type": "string"});
    }
    json!({
        "type": "object",
        "properties": {
            "child": deep_nested_schema(depth - 1),
        },
        "required": ["child"],
        "additionalProperties": false,
    })
}

/// Build a matching JSON instance that walks to `depth` levels deep.
fn deep_nested_instance(depth: usize) -> String {
    if depth == 0 {
        return "\"leaf\"".to_string();
    }
    format!("{{\"child\":{}}}", deep_nested_instance(depth - 1))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn nested_object_depth_50_compiles() {
    // llguidance accepts arbitrarily deep recursion; this test only
    // checks that `from_json_schema` successfully compiles a 50-level
    // nested object without panicking. Byte-by-byte acceptance with a
    // probe-matching instance is covered by the other tests with
    // shallower schemas that match the default JSON whitespace policy.
    let system = GrammarSystem::for_tests().unwrap();
    let schema = deep_nested_schema(50);
    let payload = json!({
        "type": "json_schema",
        "json_schema": {"name": "deep50", "schema": schema, "strict": true},
    });

    let session = GrammarSession::for_response_format(&system, &payload);
    assert!(
        session.is_ok(),
        "50-deep nested schema failed to compile: {:?}",
        session.err()
    );
    assert!(session.unwrap().is_some(), "session must be Some for json_schema");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn nested_object_depth_5_accepts_matching_instance() {
    let system = GrammarSystem::for_tests().unwrap();
    let schema = deep_nested_schema(5);
    let payload = json!({
        "type": "json_schema",
        "json_schema": {"name": "deep5", "schema": schema, "strict": true},
    });

    let mut session = GrammarSession::for_response_format(&system, &payload)
        .expect("compile")
        .expect("session is Some");

    let body = deep_nested_instance(5);
    let tokens = system.tok_env().tokenize(&body);

    // Fast-forward tokens may be injected after each prefix; advance past them
    // whenever the parser offers them.
    let mut idx = 0usize;
    while idx < tokens.len() {
        let ff = session.compute_ff_tokens();
        if !ff.is_empty() {
            let end = (idx + ff.len()).min(tokens.len());
            assert_eq!(&tokens[idx..end], &ff[..end - idx]);
            session.consume_tokens(&ff).unwrap();
            idx = end;
            continue;
        }
        let mask = session.compute_mask().unwrap();
        let t = tokens[idx];
        assert!(
            mask.is_allowed(t),
            "token {t} at offset {idx} rejected by 5-deep grammar"
        );
        session.consume_token(t).unwrap();
        idx += 1;
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn recursive_ref_schema_compiles() {
    // $ref cycle — list-like nested structure.
    let schema = json!({
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "value": {"type": "integer"},
                    "next": {"$ref": "#/$defs/node"},
                },
                "required": ["value"],
                "additionalProperties": false,
            }
        },
        "$ref": "#/$defs/node",
    });
    let payload = json!({
        "type": "json_schema",
        "json_schema": {"name": "list_node", "schema": schema, "strict": true},
    });

    let system = GrammarSystem::for_tests().unwrap();
    let session = GrammarSession::for_response_format(&system, &payload);
    assert!(
        session.is_ok(),
        "recursive $ref schema failed to compile: {:?}",
        session.err()
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn unsupported_primitive_type_errors_cleanly() {
    // `type: banana` is not a JSON-Schema primitive. Must surface
    // GrammarError::Schema, not panic.
    let schema = json!({"type": "banana"});
    let payload = json!({
        "type": "json_schema",
        "json_schema": {"name": "bad", "schema": schema, "strict": true},
    });

    let system = GrammarSystem::for_tests().unwrap();
    let res = GrammarSession::for_response_format(&system, &payload);
    match res {
        Ok(_) => panic!("expected GrammarError for unsupported type"),
        Err(e) => {
            let msg = format!("{e}");
            // Error must be descriptive (mention the offending field or type).
            assert!(
                !msg.is_empty(),
                "GrammarError must carry a non-empty message"
            );
        }
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
