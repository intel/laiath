// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

use laiath_engine_base::model::logits_dump::{LogitsDump, Phase};
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("logits_dump_test_{}_{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn logits_dump_rows_and_index() {
    let dir = tmp("rows");
    let d = LogitsDump::open(&dir, false).unwrap();
    let rows: Vec<Vec<f32>> = (0..3)
        .map(|r| (0..7).map(|i| r as f32 * 10.0 + i as f32 + 0.5).collect())
        .collect();
    d.write_row(Phase::Prefill, 9, 4, &rows[0], 3);
    d.write_row(Phase::Decode, 9, 5, &rows[1], 4);
    d.write_row(Phase::Decode, 9, 6, &rows[2], 5);
    let bin = std::fs::read(dir.join("logits.bin")).unwrap();
    assert_eq!(bin.len(), 3 * 7 * 4);
    for (k, row) in rows.iter().enumerate() {
        for (i, v) in row.iter().enumerate() {
            let o = (k * 7 + i) * 4;
            assert_eq!(f32::from_le_bytes(bin[o..o + 4].try_into().unwrap()), *v);
        }
    }
    let idx = std::fs::read_to_string(dir.join("logits.jsonl")).unwrap();
    let lines: Vec<serde_json::Value> = idx.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 3);
    let mut keys: Vec<&str> = lines[0].as_object().unwrap().keys().map(|s| s.as_str()).collect();
    keys.sort();
    assert_eq!(keys, ["chosen", "chunk", "n_vocab", "phase", "pos", "row", "seq"]);
    for (k, l) in lines.iter().enumerate() {
        assert_eq!(l["row"], k as u64);
        assert_eq!(l["seq"], 9);
        assert_eq!(l["pos"], 4 + k as u64);
        assert_eq!(l["chosen"], 3 + k as u64);
        assert_eq!(l["n_vocab"], 7);
        assert!(l["chunk"].is_null());
    }
    assert_eq!(lines[0]["phase"], "prefill");
    assert_eq!(lines[2]["phase"], "decode");
    let _ = std::fs::remove_dir_all(&dir);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn logits_dump_ids_mode() {
    let dir = tmp("ids");
    let d = LogitsDump::open(&dir, true).unwrap();
    d.write_row(Phase::Decode, 1, 8, &[1.0, 2.0], 42);
    d.write_row(Phase::Decode, 1, 9, &[], 43);
    assert_eq!(std::fs::read(dir.join("logits.bin")).unwrap().len(), 0);
    let idx = std::fs::read_to_string(dir.join("logits.jsonl")).unwrap();
    let lines: Vec<serde_json::Value> = idx.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 2);
    for (k, l) in lines.iter().enumerate() {
        assert!(l["row"].is_null());
        assert_eq!(l["n_vocab"], 0);
        assert_eq!(l["chosen"], 42 + k as u64);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn logits_dump_off_writes_nothing() {
    let dir = tmp("off");
    std::fs::create_dir_all(&dir).unwrap();
    assert!(std::env::var("LAIATH_DUMP_LOGITS").is_err());
    assert!(LogitsDump::from_env().is_none());
    assert!(!LogitsDump::full_mode_on());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
