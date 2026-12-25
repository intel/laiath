// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure CLI -> env mapping for the `--tokenize-reuse` startup flag.
//!
//! Mirrors `smoe_cli` (the existing CLI -> env pattern). Not folded into
//! `smoe_cli` because that module is SMOE-specific. Featureless so
//! `cargo test -p laiath-api --lib` exercises it; `bin/laiath-api.rs` passes the
//! process env value and applies the result with `set_var` before the engine
//! cdylib loads.
//!
//! The tokenize-reuse table is default OFF at the API level: the engine's own
//! default (`ReuseCfg::from_env`, `None` -> on) is overridden by writing `0`.

/// Env value to write for `LAIATH_TOKENIZE_REUSE`, or `None` for no write.
/// `env` is the value seen at startup (`None` = unset). A non-empty value wins;
/// an empty value counts as unset.
pub fn tokenize_reuse_env(flag: bool, env: Option<&str>) -> Option<&'static str> {
    match env {
        Some(s) if !s.is_empty() => None,
        _ => Some(if flag { "1" } else { "0" }),
    }
}

/// Whether the engine resolves the table on for this effective env value.
/// Mirror of `ReuseCfg::from_env` (`None` -> on, `Some(s)` -> `s.trim() != "0"`).
pub fn table_on(effective: Option<&str>) -> bool {
    match effective {
        None => true,
        Some(s) => s.trim() != "0",
    }
}

#[cfg(test)]
mod tests {
    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tokenize_reuse_env_table() {
        // (flag, env, expected write, expected table_on of the effective value)
        let rows: [(bool, Option<&str>, Option<&str>, bool); 8] = [
            (false, None, Some("0"), false),
            (true, None, Some("1"), true),
            (false, Some(""), Some("0"), false),
            (true, Some(""), Some("1"), true),
            (false, Some("0"), None, false),
            (true, Some("0"), None, false),
            (false, Some("1"), None, true),
            (true, Some("1"), None, true),
        ];
        for (flag, env, write, on) in rows {
            let w = tokenize_reuse_env(flag, env);
            assert_eq!(w, write, "write flag={flag} env={env:?}");
            let effective = w.or(env);
            assert_eq!(table_on(effective), on, "table_on flag={flag} env={env:?}");
        }
    }
}
