// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Single policy fn for the decode-time EOS mask threshold (stop invariant S3).
//!
//! Existing helper considered: none (a grep of `eos_mask_min_tokens` over
//! `laiath/` was empty before this module).
//!
//! `eos_mask_min_tokens(arch)` = env `LAIATH_EOS_MASK_MIN_TOKENS` (parseable
//! usize) else the `EOS_MASK_ARCH_DEFAULT` row for the arch else
//! `EOS_MASK_LEGACY_DEFAULT`. It is the only non-test reader of the env var
//! (scanner: `laiath-engine/src/eos_stop_scan.rs`).
//!
//! FLIP PENDING user approval (prd 2026-10-28): the prd decision wants default
//! 0 (masking off) with explicit per-arch opt-in. Qwen35Moe/Qwen35Dense stay at 4
//! (the former `unwrap_or(4)`); gemma4 is 0; an unlisted
//! arch still resolves to the legacy 4.

use super::config::ModelArch;

/// Today's `unwrap_or(4)`. FLIP PENDING user approval (prd 2026-10-28): the
/// decision wants 0 with explicit opt-in rows below.
pub const EOS_MASK_LEGACY_DEFAULT: usize = 4;

/// Explicit per-arch opt-in rows `(arch, min_tokens, reason)`.
pub const EOS_MASK_ARCH_DEFAULT: &[(ModelArch, usize, &str)] = &[
    (
        ModelArch::Qwen35Moe,
        4,
        "Q4_K_M early-EOS after <think>\\n (numeric-noise workaround), state.rs:15335-15341 comment",
    ),
    (
        ModelArch::Qwen35Dense,
        4,
        "Q4_K_M early-EOS after <think>\\n (numeric-noise workaround), state.rs:15335-15341 comment",
    ),
    (
        ModelArch::Gemma4,
        0,
        "no early-EOS workaround is needed: masking <turn|> for the first 4 tokens forces a reply of 1-3 tokens (\"OK\", \"Hello there!\") to continue with junk and end at max_tokens (V09 openai_finish_stop)",
    ),
    (
        ModelArch::Qwen4Exp,
        4,
        "same ChatML <think> template as qwen35 (legacy-equivalent value; explicit row for registry_arch_table)",
    ),
    (
        ModelArch::Qwen4Moe,
        0,
        "BF16 reference stops at reply token 3 (\"OK.\" then <|im_end|> rank 1); masking the first 4 tokens forces junk to max_tokens (V01, debug-graph-9 exp-1)",
    ),
    (
        ModelArch::Inkling2Loop,
        0,
        "no early-EOS workaround is known: the 2a grid has match:exact short answers (me_2a_smoke.py:85-87); masking the stop token 200006 for the first 4 tokens forces junk to max_tokens (decision d-s1q-eos-mask-zero)",
    ),
    (
        ModelArch::MuseGlimmer,
        0,
        "no early-EOS workaround is known: masking <|eot|> (200008) for the first 4 tokens forces junk to max_tokens on the 2a short exact answers",
    ),
];

/// Every other registry arch: resolves via `EOS_MASK_LEGACY_DEFAULT`
/// (flip pending). A registry arch in neither list fails `registry_arch_table`,
/// so a new model forces an explicit decision.
pub const EOS_MASK_LEGACY_DEFAULT_ARCHS: &[ModelArch] = &[ModelArch::MiniCpm5, ModelArch::Llama];

/// Minimum generated tokens before EOS may be emitted (masking threshold).
pub fn eos_mask_min_tokens(arch: &ModelArch) -> usize {
    if let Some(v) = std::env::var("LAIATH_EOS_MASK_MIN_TOKENS").ok().and_then(|s| s.parse::<usize>().ok()) {
        return v;
    }
    EOS_MASK_ARCH_DEFAULT
        .iter()
        .find(|(a, _, _)| a == arch)
        .map(|(_, n, _)| *n)
        .unwrap_or(EOS_MASK_LEGACY_DEFAULT)
}

/// Per-model rows `(lowercase GGUF general.name prefix, min_tokens, reason)`;
/// win over the arch rows (the arch `qwen35` is shared with Qwen3.8-27B).
pub const EOS_MASK_MODEL_NAME_DEFAULT: &[(&str, usize, &str)] = &[
    (
        "ternary-bonsai",
        0,
        "Ternary-Bonsai-2.5-27B (qwen35 dense) stops normally; no arch-level min-token mask (d-bonsai-eos-mask-zero)",
    ),
];

/// Per-model rows keyed on a name prefix that is not spelled out in this tree:
/// `(prefix length in bytes, SHA-256 of the lowercase prefix bytes, min_tokens, reason)`.
/// Same matcher as `EOS_MASK_MODEL_NAME_DEFAULT` (lowercase `general.name` starts with the prefix).
pub const EOS_MASK_MODEL_NAME_HASH_DEFAULT: &[(usize, [u8; 32], usize, &str)] = &[(
    17,
    [
        0xbe, 0x00, 0x07, 0x08, 0x31, 0x11, 0x88, 0x83,
        0x2a, 0x18, 0x27, 0x8e, 0xf6, 0xd8, 0xaa, 0x8d,
        0x59, 0xb6, 0x64, 0xe2, 0xf4, 0x4e, 0x2b, 0x9c,
        0x1a, 0xe6, 0x35, 0x90, 0xa8, 0x16, 0xdb, 0xda,
    ],
    0,
    "decision models (qwen35 dense): answers are 1-3 tokens (an option letter, \"180\"); masking forces \"180\\n</think>\\n\\n180\", HF stops with p=0.99",
)];

/// `eos_mask_min_tokens` with the per-model rows applied. Env override first,
/// then a matching model-name row, then the arch policy.
pub fn eos_mask_min_tokens_for_model(arch: &ModelArch, model_name: &str) -> usize {
    if let Some(v) = std::env::var("LAIATH_EOS_MASK_MIN_TOKENS").ok().and_then(|s| s.parse::<usize>().ok()) {
        return v;
    }
    let name = model_name.to_ascii_lowercase();
    if let Some((_, n, _)) = EOS_MASK_MODEL_NAME_DEFAULT.iter().find(|(p, _, _)| name.starts_with(p)) {
        return *n;
    }
    let b = name.as_bytes();
    if let Some((_, _, n, _)) = EOS_MASK_MODEL_NAME_HASH_DEFAULT
        .iter()
        .find(|(len, h, _, _)| b.len() >= *len && laiath_model::crypto::sha256(&b[..*len]) == *h)
    {
        return *n;
    }
    eos_mask_min_tokens(arch)
}

/// Whether the first generated token (generated history empty) masks EOS:
/// the same S3 policy as every decode site (`0 < min`).
pub fn first_token_masks_eos(arch: &ModelArch, model_name: &str) -> bool {
    0 < eos_mask_min_tokens_for_model(arch, model_name)
}

/// The stop ids masked at decode position `generated` (S3 routed helper for the AR solo paths).
/// `eos` is masked while `generated < min`; only when `min > 64` (a forced knob such as
/// `LAIATH_EOS_MASK_MIN_TOKENS=128`) every id of `extra` is masked too, mirroring the
/// `eos_stop_suppressed` rule of the MTP paths in `laiath-engine` `state.rs`. Defaults are unchanged because no default row exceeds 64.
/// Ids are deduplicated and `eos` is not repeated.
pub fn masked_stop_ids(arch: &ModelArch, model_name: &str, generated: usize, eos: u32, extra: &[u32]) -> Vec<u32> {
    let min = eos_mask_min_tokens_for_model(arch, model_name);
    let mut out = Vec::new();
    if generated < min {
        out.push(eos);
        if min > 64 {
            for &id in extra {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
    }
    out
}

/// True iff every id of `masked` equals `eos`, i.e. the device argmax mask (one `mask_eos` bool)
/// can express it. Rejected alternative: a multi-id device mask (kernel change),
/// so a slot with other ids leaves the fast path and is masked on the host.
pub fn device_mask_covers(masked: &[u32], eos: u32) -> bool {
    masked.iter().all(|&id| id == eos)
}

/// Sets `f32::NEG_INFINITY` at each in-range id of `ids`.
pub fn apply_stop_mask(logits: &mut [f32], ids: &[u32]) {
    for &id in ids {
        if let Some(l) = logits.get_mut(id as usize) {
            *l = f32::NEG_INFINITY;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const ENV_NAME: &str = "LAIATH_EOS_MASK_MIN_TOKENS";
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_env<T>(val: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var(ENV_NAME).ok();
        match val {
            Some(v) => unsafe { std::env::set_var(ENV_NAME, v) },
            None => unsafe { std::env::remove_var(ENV_NAME) },
        }
        let out = f();
        match prev {
            Some(v) => unsafe { std::env::set_var(ENV_NAME, v) },
            None => unsafe { std::env::remove_var(ENV_NAME) },
        }
        out
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn env_override_wins() {
        with_env(Some("100"), || {
            assert_eq!(eos_mask_min_tokens(&ModelArch::Qwen35Moe), 100);
            assert_eq!(eos_mask_min_tokens(&ModelArch::Gemma4), 100);
            assert!(eos_mask_min_tokens(&ModelArch::Qwen35Dense) > 64);
        });
        with_env(Some("0"), || assert_eq!(eos_mask_min_tokens(&ModelArch::Qwen35Moe), 0));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn unparseable_env_falls_back() {
        for bad in ["abc", "", "-3", "1.5"] {
            with_env(Some(bad), || {
                assert_eq!(eos_mask_min_tokens(&ModelArch::Qwen35Moe), 4, "env={bad:?}");
                assert_eq!(eos_mask_min_tokens(&ModelArch::Gemma4), 0, "env={bad:?}");
            });
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn threshold_boundary_for_perf_suppress() {
        with_env(Some("64"), || assert!((eos_mask_min_tokens(&ModelArch::Other) <= 64)));
        with_env(Some("65"), || assert!(eos_mask_min_tokens(&ModelArch::Other) > 64));
        with_env(None, || assert!((eos_mask_min_tokens(&ModelArch::Qwen35Moe) <= 64)));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn bonsai_model_row_is_zero_qwen38_stays_four() {
        with_env(None, || {
            assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B"), 0);
            assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Qwen35Dense, "Qwen3.8-27B"), 4);
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn first_token_eos_mask_follows_policy() {
        with_env(None, || {
            assert!(!first_token_masks_eos(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B"));
            assert!(first_token_masks_eos(&ModelArch::Qwen35Dense, "Qwen3.8-27B"));
            assert!(first_token_masks_eos(&ModelArch::Qwen35Moe, ""));
            assert!(!first_token_masks_eos(&ModelArch::Gemma4, "gemma-4-26B-A4B-it-UD-Q4_K_M"));
        });
        with_env(Some("0"), || assert!(!first_token_masks_eos(&ModelArch::Qwen35Dense, "Qwen3.8-27B")));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn masked_stop_ids_env_unset_bonsai_empty() {
        with_env(None, || {
            for g in [0usize, 1, 3, 100] {
                assert!(masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", g, 7, &[8, 9]).is_empty());
            }
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn masked_stop_ids_env_128_masks_extra() {
        with_env(Some("128"), || {
            for g in [0usize, 1, 127] {
                let m = masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", g, 7, &[8, 9, 7]);
                assert_eq!(m, vec![7, 8, 9], "generated={g}");
            }
            assert!(masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", 128, 7, &[8, 9]).is_empty());
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn masked_stop_ids_env_4_eos_only() {
        with_env(Some("4"), || {
            assert_eq!(masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", 0, 7, &[8, 9]), vec![7]);
            assert_eq!(masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", 3, 7, &[8, 9]), vec![7]);
            assert!(masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", 4, 7, &[8, 9]).is_empty());
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn masked_stop_ids_default_rows_le_64() {
        with_env(None, || {
            let archs = EOS_MASK_ARCH_DEFAULT.iter().map(|(a, _, _)| *a).chain(EOS_MASK_LEGACY_DEFAULT_ARCHS.iter().cloned());
            for a in archs {
                assert!(eos_mask_min_tokens(&a) <= 64, "{a:?}");
                let m = masked_stop_ids(&a, "", 0, 7, &[8, 9]);
                assert!(m.iter().all(|&id| id == 7), "{a:?}: {m:?}");
            }
            for (_, n, _) in EOS_MASK_MODEL_NAME_DEFAULT {
                assert!(*n <= 64);
            }
            for (_, _, n, _) in EOS_MASK_MODEL_NAME_HASH_DEFAULT {
                assert!(*n <= 64);
            }
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn forced_slot_leaves_fast_path() {
        let (eos, e1, e2) = (7u32, 3u32, 5u32);
        let base: Vec<f32> = (0..10).map(|i| i as f32).collect();
        with_env(Some("128"), || {
            for g in [0usize, 1, 127] {
                let m = masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", g, eos, &[e1, e2]);
                assert!(!device_mask_covers(&m, eos), "generated={g}");
                let mut l = base.clone();
                apply_stop_mask(&mut l, &m);
                for (i, v) in l.iter().enumerate() {
                    if [eos, e1, e2].contains(&(i as u32)) {
                        assert_eq!(*v, f32::NEG_INFINITY);
                    } else {
                        assert_eq!(*v, base[i]);
                    }
                }
            }
            let m = masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", 128, eos, &[e1, e2]);
            assert!(device_mask_covers(&m, eos));
        });
        with_env(None, || {
            let m = masked_stop_ids(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B", 0, eos, &[e1, e2]);
            assert!(device_mask_covers(&m, eos));
            let mut l = base.clone();
            apply_stop_mask(&mut l, &m);
            assert_eq!(l, base);
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn qwen35_resolve_via_opt_in_row() {
        for a in [ModelArch::Qwen35Moe, ModelArch::Qwen35Dense] {
            assert!(EOS_MASK_ARCH_DEFAULT.iter().any(|(r, n, why)| *r == a && *n == 4 && !why.is_empty()));
            with_env(None, || assert_eq!(eos_mask_min_tokens(&a), 4));
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn gemma4_does_not_mask_eos() {
        // A gemma4 reply of 1-3 tokens ends with <turn|>; a mask over the first 4 tokens turns it into junk.
        with_env(None, || {
            assert!(EOS_MASK_ARCH_DEFAULT.iter().any(|(a, n, why)| *a == ModelArch::Gemma4 && *n == 0 && !why.is_empty()));
            assert_eq!(eos_mask_min_tokens(&ModelArch::Gemma4), 0);
            assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Gemma4, "gemma-4-26B-A4B-it-UD-Q4_K_M"), 0);
        });
        with_env(Some("4"), || assert_eq!(eos_mask_min_tokens(&ModelArch::Gemma4), 4));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn qwen4moe_does_not_mask_eos() {
        // The BF16 reference ends a 3-token reply ("OK." + <|im_end|>); a 4-token mask turns it into junk.
        // Qwen4Exp (Flash Next) keeps its own row.
        with_env(None, || {
            assert!(EOS_MASK_ARCH_DEFAULT.iter().any(|(a, n, why)| *a == ModelArch::Qwen4Moe && *n == 0 && !why.is_empty()));
            assert_eq!(eos_mask_min_tokens(&ModelArch::Qwen4Moe), 0);
            assert_eq!(eos_mask_min_tokens(&ModelArch::Qwen4Exp), 4);
        });
        with_env(Some("4"), || assert_eq!(eos_mask_min_tokens(&ModelArch::Qwen4Moe), 4));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn model_name_hash_row_matches_prefix_only() {
        with_env(None, || {
            assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Qwen35Dense, "Qwen3.8-27B"), 4);
            assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Qwen35Dense, ""), 4);
            assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Qwen35Dense, "Ternary-Bonsai-2.5-27B"), 0);
            for (len, _, n, reason) in EOS_MASK_MODEL_NAME_HASH_DEFAULT {
                assert!(*len > 0);
                assert!(*n <= 64);
                assert!(!reason.is_empty());
            }
        });
        with_env(Some("7"), || {
            assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Qwen35Dense, "Qwen3.8-27B"), 7);
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn model_name_hash_row_env_names() {
        let names = std::env::var("LAIATH_TEST_EOS_ZERO_MODEL_NAMES").unwrap_or_default();
        if names.trim().is_empty() {
            println!("SKIP: LAIATH_TEST_EOS_ZERO_MODEL_NAMES unset");
            return;
        }
        with_env(None, || {
            for (idx, name) in names.split(',').map(str::trim).filter(|s| !s.is_empty()).enumerate() {
                assert_eq!(eos_mask_min_tokens_for_model(&ModelArch::Qwen35Dense, name), 0, "name index {idx}");
                assert!(!first_token_masks_eos(&ModelArch::Qwen35Dense, name), "name index {idx}");
                println!("EOS_HASH_ROW name={idx} min=0");
            }
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn unlisted_arch_is_legacy_default() {
        with_env(None, || {
            assert_eq!(eos_mask_min_tokens(&ModelArch::Other), EOS_MASK_LEGACY_DEFAULT);
            assert_eq!(eos_mask_min_tokens(&ModelArch::Gemma4), 0);
        });
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn registry_arch_table() {
        // Embedded at compile time: a prebuilt exe run on another box (nightly Kernel ULT) must not
        // read a different checkout at the baked CARGO_MANIFEST_DIR path.
        let text = include_str!("../../../../../tools/tok-conformance/models.json");
        let v: serde_json::Value = serde_json::from_str(text).expect("models.json parses");
        let models = v["models"].as_object().expect("models object");
        // Registry archs this engine never serves, so the EOS mask table does not apply (explicit, with reason).
        // qwen4exp left this list when the GPU engine began serving it (ModelArch::Qwen4Exp, opt-in row above).
        const NOT_SERVED_HERE: &[(&str, &str)] = &[];
        let mut rows = 0;
        let mut bad = Vec::new();
        with_env(None, || {
            for (key, m) in models {
                let arch_str = m["arch"].as_str().unwrap_or_else(|| panic!("model {key} has no arch"));
                if let Some((_, why)) = NOT_SERVED_HERE.iter().find(|(a, _)| *a == arch_str) {
                    assert_eq!(ModelArch::from_arch_str(arch_str), ModelArch::Other, "{key}: arch {arch_str} is served here, give it an EOS row");
                    println!("EOS_DEFAULT arch={arch_str} not-served-here reason={why}");
                    continue;
                }
                let arch = ModelArch::from_arch_str(arch_str);
                let opt_in = EOS_MASK_ARCH_DEFAULT.iter().any(|(a, _, _)| *a == arch);
                let legacy = EOS_MASK_LEGACY_DEFAULT_ARCHS.contains(&arch);
                if !opt_in && !legacy {
                    bad.push(format!("{key} (arch {arch_str})"));
                    continue;
                }
                let min = eos_mask_min_tokens(&arch);
                println!("EOS_DEFAULT arch={arch_str} min={min} flip_pending={}", if opt_in { "no" } else { "yes" });
                rows += 1;
                if matches!(key.as_str(), "qwen38" | "minicpm_v47" | "qwen36_a3b") {
                    assert!(opt_in, "{key} must resolve through the opt-in row");
                }
            }
        });
        assert!(bad.is_empty(), "registry arch in neither EOS_MASK_ARCH_DEFAULT nor EOS_MASK_LEGACY_DEFAULT_ARCHS: {bad:?}");
        assert!(rows >= 1, "no registry rows: the table test is vacuous");
    }
}
