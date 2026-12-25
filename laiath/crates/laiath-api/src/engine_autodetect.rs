// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GGUF quantization probe for engine autodetect (D-3 layer 2).
//!
//! Round-2 audit (δ #4): the selection cascade in `engine_select.rs`
//! shipped with NO production caller and NO probe to feed
//! `gguf_quant: Option<&str>`. A user with a Q4_0 GGUF model who did
//! not pass `--engine` would silently fall through to the manifest
//! default ("default" engine, Q4_K-mixed forward path) and either
//! fail on weight format mismatch or — worse — interpret Q4_0 as
//! Q4_K and produce garbage output.
//!
//! This module closes that gap: `probe_gguf_quant(path)` opens the
//! GGUF file, reads `general.file_type` (a u32 per the GGUF spec),
//! and maps the integer to the canonical string used in
//! `engines.toml`'s `supported_quants` field.
//!
//! ## Ground-truth mapping
//!
//! Pulled from llama.cpp's `LLAMA_FTYPE_*` enum (which is the de-facto
//! GGUF specification for `general.file_type`). Values listed here
//! cover every quant LAIATH currently understands; unknown values
//! return `None` so the caller falls through to manifest default
//! (the safer behavior than guessing).
//!
//! ## Why this lives in laiath-api
//!
//! The probe runs at api startup, before any engine is selected or
//! loaded. It needs to read the GGUF header — which laiath-core
//! already does via `laiath_core::model::gguf::GgufFile::open`. Doing
//! the probe in laiath-api keeps the engine selection logic in one
//! place and avoids the api having to dispatch to an engine just to
//! ask "what quant am I?".

use std::path::Path;

// TODO(post-δ-3): GgufFile should live in a shared utility crate (laiath-gguf-meta or similar)
// so api doesn't reach engine internals via reverse-shim. `docs/architecture/authoritative-architecture.md` §3.10 / ADR-6=C.
use laiath_core::model::gguf::GgufFile;

/// Probe a GGUF file and return its canonical quant string.
///
/// Returns `None` when:
/// - The file cannot be opened.
/// - `general.file_type` metadata is absent.
/// - `general.file_type` value is not in the known mapping.
///
/// In every "None" case the caller (`engine_select::select`) falls
/// through to the manifest default — that is safer than guessing.
pub fn probe_gguf_quant(path: &Path) -> Option<String> {
    let gguf = GgufFile::open(path).ok()?;
    let ftype = gguf.get_u32("general.file_type").ok()?;
    file_type_to_string(ftype).map(|s| s.to_owned())
}

/// Map `general.file_type` u32 to LAIATH's canonical quant strings.
///
/// Source: llama.cpp `enum llama_ftype` (cpp/src/llama.h). Stable
/// over years; new values get appended, never renumbered.
fn file_type_to_string(ftype: u32) -> Option<&'static str> {
    Some(match ftype {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        // Newer quants (IQ family). Kept here so a future model with
        // these formats has a string the manifest can match against.
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_ftypes_round_trip() {
        assert_eq!(file_type_to_string(2), Some("Q4_0"));
        assert_eq!(file_type_to_string(15), Some("Q4_K_M"));
        assert_eq!(file_type_to_string(18), Some("Q6_K"));
        assert_eq!(file_type_to_string(8), Some("Q8_0"));
    }

    #[test]
    fn unknown_ftype_returns_none() {
        assert_eq!(file_type_to_string(9999), None);
    }

    #[test]
    fn probe_nonexistent_file_returns_none() {
        let p = std::path::PathBuf::from("Z:/__nope/__not_a_file.gguf");
        assert_eq!(probe_gguf_quant(&p), None);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_file_type_to_string_covers_every_mapped_value() {
        let expect: [(u32, &str); 31] = [
            (0, "F32"), (1, "F16"), (2, "Q4_0"), (3, "Q4_1"), (6, "Q5_0"), (7, "Q5_1"),
            (8, "Q8_0"), (9, "Q8_1"), (10, "Q2_K"), (11, "Q3_K_S"), (12, "Q3_K_M"),
            (13, "Q3_K_L"), (14, "Q4_K_S"), (15, "Q4_K_M"), (16, "Q5_K_S"), (17, "Q5_K_M"),
            (18, "Q6_K"), (19, "IQ2_XXS"), (20, "IQ2_XS"), (21, "Q2_K_S"), (22, "IQ3_XS"),
            (23, "IQ3_XXS"), (24, "IQ1_S"), (25, "IQ4_NL"), (26, "IQ3_S"), (27, "IQ3_M"),
            (28, "IQ2_S"), (29, "IQ2_M"), (30, "IQ4_XS"), (31, "IQ1_M"), (32, "BF16"),
        ];
        for (v, s) in expect {
            assert_eq!(file_type_to_string(v), Some(s), "ftype {v}");
        }
        // 4 and 5 are retired llama.cpp values, 33 is past the last known one
        for v in [4u32, 5, 33, u32::MAX] {
            assert_eq!(file_type_to_string(v), None, "ftype {v}");
        }
    }
}
