// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-E2 (RT-06): `moe_offload` metrics are engine-resolved and cross the ABI.
#![cfg(all(feature = "sycl", feature = "http"))]

use laiath_api::handlers::metrics::emit_moe_offload;


#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn moe_offload_fields_rendered_from_engine_decision() {
    let mo = serde_json::json!({
        "enabled": true, "source": "explicit", "reason": "explicit",
        "substitution": false, "prefill_arena": true, "smoe_subs": 7, "host_demand": 3,
    });
    let mut out = String::new();
    emit_moe_offload(&mut out, &mo);
    assert!(out.contains("laiath_moe_offload_enabled 1\n"), "{out}");
    assert!(out.contains("laiath_moe_offload_substitution 0\n"), "{out}");
    assert!(out.contains("laiath_moe_offload_prefill_arena 1\n"), "{out}");
    assert!(out.contains("laiath_moe_offload_info{source=\"explicit\",reason=\"explicit\"} 1\n"), "{out}");
    assert!(out.contains("laiath_moe_offload_smoe_subs 7\n"), "{out}");
    assert!(out.contains("laiath_moe_offload_host_demand 3\n"), "{out}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn moe_offload_off_decision_rendered() {
    let mo = serde_json::json!({
        "enabled": false, "source": "explicit", "reason": "explicit",
        "substitution": false, "prefill_arena": false,
    });
    let mut out = String::new();
    emit_moe_offload(&mut out, &mo);
    assert!(out.contains("laiath_moe_offload_enabled 0\n"), "{out}");
    assert!(!out.contains("smoe_subs"), "{out}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn moe_offload_prefetch_gauges_rendered() {
    let mut mo = serde_json::json!({
        "enabled": true, "source": "explicit", "reason": "explicit",
        "substitution": false, "prefill_arena": false,
        "prefetch": {"enabled": true, "issued": 11, "useful": 7, "late": 2, "wasted": 3, "bytes": 4096},
    });
    let mut out = String::new();
    emit_moe_offload(&mut out, &mo);
    for l in [
        "laiath_moe_offload_prefetch_enabled 1\n",
        "laiath_moe_offload_prefetch_issued 11\n",
        "laiath_moe_offload_prefetch_useful 7\n",
        "laiath_moe_offload_prefetch_late 2\n",
        "laiath_moe_offload_prefetch_wasted 3\n",
        "laiath_moe_offload_prefetch_bytes 4096\n",
    ] {
        assert!(out.contains(l), "{l}: {out}");
    }
    mo["prefetch"]["enabled"] = serde_json::json!(false);
    let mut out = String::new();
    emit_moe_offload(&mut out, &mo);
    assert!(out.contains("laiath_moe_offload_prefetch_enabled 0\n"), "{out}");
}

/// laiath-api statically links its own engine-base copy whose OnceLocks never
/// see the engine's install: it must not call the flag getters at all.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="moe-ssd-offload,dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn laiath_api_never_calls_offload_flag_getters() {
    fn walk(dir: &std::path::Path, hits: &mut Vec<String>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, hits);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let s = std::fs::read_to_string(&p).unwrap();
                for g in ["moe_ssd_enabled", "smoe_enabled"] {
                    if s.contains(&format!("{g}(")) {
                        hits.push(format!("{}: {g}()", p.display()));
                    }
                }
            }
        }
    }
    let mut hits = Vec::new();
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    walk(&src, &mut hits);
    assert!(hits.is_empty(), "{hits:?}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
