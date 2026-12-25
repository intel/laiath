// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Draft-checkpoint kind classifier for `general.architecture = "dflash"` GGUFs (C-KIND).
//!
//! DSpine = arch `dflash`, `dflash.attention.causal = true`, no `dflash.selector_rank`.
//! DFlash2 = arch `dflash`, `dflash.selector_top_k` present, and either
//! `dflash.selector_rank` present (causal true or false) or causal=false.

use crate::gguf::{GgufFile, GgufValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DflashDraftKind {
    DFlash2,
    DSpine,
    /// Inkling-2 BF16 DSpark draft: arch `dflash`, tensor `dspark_fuse`, `dflash.attention.causal = false`.
    DSparkInkling,
    Other,
}

pub fn classify_dflash_draft(gguf: &GgufFile) -> DflashDraftKind {
    if gguf.get_str("general.architecture").ok() != Some("dflash") {
        return DflashDraftKind::Other;
    }
    let causal = match gguf.metadata.get("dflash.attention.causal") {
        Some(GgufValue::Bool(b)) => Some(*b),
        Some(GgufValue::U8(v)) => Some(*v != 0),
        Some(GgufValue::I8(v)) => Some(*v != 0),
        _ => None,
    };
    // Inkling DSpark BF16 draft. The Q8_0 variant (`markov_ctx_mix` / `ctx_mix`) is refused as `Other`.
    let has_t = |n: &str| gguf.tensor_map.contains_key(n) || gguf.tensor_map.contains_key(&format!("{n}.weight"));
    if has_t("dspark_fuse") && causal == Some(false) {
        let q8_variant = has_t("markov_ctx_mix")
            || gguf.tensor_map.keys().any(|n| n.ends_with(".ctx_mix.weight") || n.ends_with(".ctx_mix"));
        return if q8_variant { DflashDraftKind::Other } else { DflashDraftKind::DSparkInkling };
    }
    let has_rank = gguf.metadata.contains_key("dflash.selector_rank");
    let has_top_k = gguf.metadata.contains_key("dflash.selector_top_k");
    if causal == Some(true) && !has_rank {
        DflashDraftKind::DSpine
    } else if has_top_k && (has_rank || causal == Some(false)) {
        DflashDraftKind::DFlash2
    } else {
        DflashDraftKind::Other
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn gguf(kv: &[(&str, GgufValue)]) -> GgufFile {
        gguf_t(kv, &[])
    }

    fn gguf_t(kv: &[(&str, GgufValue)], tensor_names: &[&str]) -> GgufFile {
        let tensor_map: HashMap<String, usize> =
            tensor_names.iter().enumerate().map(|(i, n)| (n.to_string(), i)).collect();
        let metadata: HashMap<String, GgufValue> =
            kv.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        GgufFile {
            path: PathBuf::new(),
            version: 3,
            metadata,
            tensors: Vec::new(),
            tensor_map,
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    fn arch(a: &str) -> (&'static str, GgufValue) {
        ("general.architecture", GgufValue::String(a.to_string()))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn classify_table() {
        let rows: Vec<(GgufFile, DflashDraftKind)> = vec![
            (
                gguf(&[
                    arch("dflash"),
                    ("dflash.attention.causal", GgufValue::Bool(true)),
                    ("dflash.selector_top_k", GgufValue::U32(16)),
                ]),
                DflashDraftKind::DSpine,
            ),
            (
                gguf(&[
                    arch("dflash"),
                    ("dflash.attention.causal", GgufValue::Bool(false)),
                    ("dflash.selector_rank", GgufValue::U32(256)),
                    ("dflash.selector_top_k", GgufValue::U32(16)),
                ]),
                DflashDraftKind::DFlash2,
            ),
            (
                gguf(&[
                    arch("dflash"),
                    ("dflash.attention.causal", GgufValue::U8(1)),
                    ("dflash.selector_top_k", GgufValue::U32(16)),
                ]),
                DflashDraftKind::DSpine,
            ),
            (
                gguf(&[
                    arch("dspark"),
                    ("dflash.attention.causal", GgufValue::Bool(true)),
                ]),
                DflashDraftKind::Other,
            ),
            (gguf(&[arch("dflash")]), DflashDraftKind::Other),
            (
                gguf(&[
                    arch("dflash"),
                    ("dflash.attention.causal", GgufValue::Bool(true)),
                    ("dflash.selector_rank", GgufValue::U32(256)),
                    ("dflash.selector_top_k", GgufValue::U32(16)),
                ]),
                DflashDraftKind::DFlash2,
            ),
            (
                gguf(&[arch("dflash"), ("dflash.selector_top_k", GgufValue::U32(16))]),
                DflashDraftKind::Other,
            ),
            (
                gguf(&[
                    arch("dflash"),
                    ("dflash.attention.causal", GgufValue::Bool(false)),
                    ("dflash.selector_top_k", GgufValue::U32(16)),
                ]),
                DflashDraftKind::DFlash2,
            ),
        ];
        let unexpected = rows
            .iter()
            .enumerate()
            .filter(|(i, (g, want))| {
                let got = classify_dflash_draft(g);
                if got != *want {
                    eprintln!("row {i}: got {got:?} want {want:?}");
                }
                got != *want
            })
            .count();
        println!("DRAFT_KIND rows={} unexpected={unexpected}", rows.len());
        assert_eq!(unexpected, 0);
    }

    fn inkling_kv() -> [(&'static str, GgufValue); 2] {
        [arch("dflash"), ("dflash.attention.causal", GgufValue::Bool(false))]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn classifies_dspark_inkling_bf16() {
        let g = gguf_t(&inkling_kv(), &["dspark_fuse.weight", "markov_w1.weight", "joint_proj.weight"]);
        assert_eq!(classify_dflash_draft(&g), DflashDraftKind::DSparkInkling);
        // control: without `dspark_fuse` the same metadata is not an Inkling draft
        let g = gguf_t(&inkling_kv(), &["markov_w1.weight"]);
        assert_eq!(classify_dflash_draft(&g), DflashDraftKind::Other);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn refuses_dspark_inkling_q8_0() {
        let g = gguf_t(&inkling_kv(), &["dspark_fuse", "markov_w1", "markov_ctx_mix"]);
        assert_eq!(classify_dflash_draft(&g), DflashDraftKind::Other);
        let g = gguf_t(&inkling_kv(), &["dspark_fuse", "blk.0.ctx_mix"]);
        assert_eq!(classify_dflash_draft(&g), DflashDraftKind::Other);
    }
}
