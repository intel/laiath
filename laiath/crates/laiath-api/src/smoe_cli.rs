// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure CLI -> env mapping for the SSD MoE expert-offload flags.
//!
//! Kept featureless (no clap) so `cargo test -p laiath-api --lib` exercises it.
//! `bin/laiath-api.rs` calls [`smoe_env_writes`] and applies the result with
//! `set_var` before the engine cdylib loads.
//!
//! Two flags (docs/features/moe-expert-ssd-offload.md §2.9):
//! - no flag            -> nothing written; the engine resolves offload off.
//! - `--ssd-moe-enable` -> `LAIATH_MOE_SSD_ENABLE=1` + substitution + arena
//!   (substitution suppressed by `--no-smoe-substitution`).
//! - `--no-smoe-substitution` -> `LAIATH_SMOE_ENABLE=0`.
//! - `--moe-prefetch` -> `LAIATH_MOE_TABLE_PREFETCH=1` (independent of the others).
//! - `--moe-cpu-experts` -> `LAIATH_MOE_CPU_EXPERTS=1` (independent of the others).
//! - `--moe-cpu-experts-f32` -> `LAIATH_MOE_CPU_EXPERTS_NUMERICS=f32` (does not
//!   enable the path by itself).
//!
//! An explicitly set env var always wins over every flag.

/// Compute the env writes for the SMOE flags. `env` reads the current process
/// environment (a var counts as set when it returns `Some`).
pub fn smoe_env_writes(
    ssd_moe_enable: bool,
    no_smoe_substitution: bool,
    moe_prefetch: bool,
    moe_cpu_experts: bool,
    moe_cpu_experts_f32: bool,
    env: &dyn Fn(&str) -> Option<String>,
) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    if ssd_moe_enable && env("LAIATH_MOE_SSD_ENABLE").is_none() {
        out.push(("LAIATH_MOE_SSD_ENABLE", "1"));
    }
    // Evaluated before the --ssd-moe-enable bundle so the opt-out wins over it.
    if env("LAIATH_SMOE_ENABLE").is_none() {
        if no_smoe_substitution {
            out.push(("LAIATH_SMOE_ENABLE", "0"));
        } else if ssd_moe_enable {
            out.push(("LAIATH_SMOE_ENABLE", "1"));
        }
    }
    if moe_prefetch && env("LAIATH_MOE_TABLE_PREFETCH").is_none() {
        out.push(("LAIATH_MOE_TABLE_PREFETCH", "1"));
    }
    if moe_cpu_experts && env("LAIATH_MOE_CPU_EXPERTS").is_none() {
        out.push(("LAIATH_MOE_CPU_EXPERTS", "1"));
    }
    if moe_cpu_experts_f32 && env("LAIATH_MOE_CPU_EXPERTS_NUMERICS").is_none() {
        out.push(("LAIATH_MOE_CPU_EXPERTS_NUMERICS", "f32"));
    }
    if ssd_moe_enable && env("LAIATH_SMOE_PREFILL_ARENA").is_none() {
        out.push(("LAIATH_SMOE_PREFILL_ARENA", "1"));
    }
    out
}

#[cfg(test)]
mod tests {
    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,smoe-substitution", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_no_flags_sets_nothing() {
        assert!(smoe_env_writes(false, false, false, false, false, &no_env).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,smoe-substitution", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_enable_bundles_all_three() {
        let w = smoe_env_writes(true, false, false, false, false, &no_env);
        assert_eq!(
            w,
            vec![
                ("LAIATH_MOE_SSD_ENABLE", "1"),
                ("LAIATH_SMOE_ENABLE", "1"),
                ("LAIATH_SMOE_PREFILL_ARENA", "1"),
            ]
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,smoe-substitution", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_nosub_alone_sets_smoe_zero() {
        let w = smoe_env_writes(false, true, false, false, false, &no_env);
        assert_eq!(w, vec![("LAIATH_SMOE_ENABLE", "0")]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,smoe-substitution", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_nosub_with_enable_keeps_off() {
        let w = smoe_env_writes(true, true, false, false, false, &no_env);
        assert!(w.contains(&("LAIATH_SMOE_ENABLE", "0")));
        assert!(!w.contains(&("LAIATH_SMOE_ENABLE", "1")));
        assert!(w.contains(&("LAIATH_MOE_SSD_ENABLE", "1")));
        assert!(w.contains(&("LAIATH_SMOE_PREFILL_ARENA", "1")));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,smoe-substitution", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_env_wins() {
        let env = |k: &str| Some(format!("preset-{k}"));
        assert!(smoe_env_writes(true, true, false, false, false, &env).is_empty());
        // Only the SSD var preset: bundle still applies the other two.
        let only_ssd = |k: &str| (k == "LAIATH_MOE_SSD_ENABLE").then(|| "1".to_string());
        let w = smoe_env_writes(true, false, false, false, false, &only_ssd);
        assert_eq!(
            w,
            vec![("LAIATH_SMOE_ENABLE", "1"), ("LAIATH_SMOE_PREFILL_ARENA", "1")]
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_moe_prefetch_writes_env1() {
        assert_eq!(
            smoe_env_writes(false, false, true, false, false, &no_env),
            vec![("LAIATH_MOE_TABLE_PREFETCH", "1")]
        );
        let w = smoe_env_writes(true, false, true, false, false, &no_env);
        assert!(w.contains(&("LAIATH_MOE_TABLE_PREFETCH", "1")));
        assert!(w.contains(&("LAIATH_SMOE_ENABLE", "1")));
        assert!(smoe_env_writes(true, false, false, false, false, &no_env)
            .iter()
            .all(|(k, _)| *k != "LAIATH_MOE_TABLE_PREFETCH"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_moe_prefetch_env_wins() {
        let env = |k: &str| (k == "LAIATH_MOE_TABLE_PREFETCH").then(|| "0".to_string());
        assert!(smoe_env_writes(false, false, true, false, false, &env).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_cpu_experts_writes_env1() {
        assert_eq!(
            smoe_env_writes(false, false, false, true, false, &no_env),
            vec![("LAIATH_MOE_CPU_EXPERTS", "1")]
        );
        let w = smoe_env_writes(true, false, false, true, false, &no_env);
        assert!(w.contains(&("LAIATH_MOE_CPU_EXPERTS", "1")));
        assert!(w.contains(&("LAIATH_SMOE_ENABLE", "1")));
        assert!(smoe_env_writes(true, false, false, false, false, &no_env)
            .iter()
            .all(|(k, _)| *k != "LAIATH_MOE_CPU_EXPERTS"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_cpu_experts_f32_writes_numerics() {
        // f32 alone does not enable the path.
        assert_eq!(
            smoe_env_writes(false, false, false, false, true, &no_env),
            vec![("LAIATH_MOE_CPU_EXPERTS_NUMERICS", "f32")]
        );
        let w = smoe_env_writes(false, false, false, true, true, &no_env);
        assert!(w.contains(&("LAIATH_MOE_CPU_EXPERTS", "1")));
        assert!(w.contains(&("LAIATH_MOE_CPU_EXPERTS_NUMERICS", "f32")));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cli_smoe_cpu_experts_env_wins() {
        let env = |k: &str| match k {
            "LAIATH_MOE_CPU_EXPERTS" => Some("0".to_string()),
            "LAIATH_MOE_CPU_EXPERTS_NUMERICS" => Some("int8".to_string()),
            _ => None,
        };
        assert!(smoe_env_writes(false, false, false, true, true, &env).is_empty());
    }
}
