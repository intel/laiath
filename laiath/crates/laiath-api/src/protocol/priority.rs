// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-request `priority` (0 high, 1 normal, 2 low): body-level parse and validation.
//!
//! `de_priority` accepts a JSON integer 0, 1 or 2, or null / absent (`None`); every other
//! value is a data error whose text starts with [`PRIORITY_ERROR_PREFIX`]. The route answers
//! such an error with HTTP 400 `invalid_request_error` (see `is_priority_error`).

use serde::de::{Deserializer, Error as _};

/// Level used when the request carries no `priority` (normal).
pub const DEFAULT_PRIORITY: u8 = 1;

const PRIORITY_ERROR_PREFIX: &str = "priority must be an integer 0, 1 or 2";

/// `deserialize_with` for `Option<u8>` priority fields (pair with `#[serde(default)]`).
pub fn de_priority<'de, D>(d: D) -> Result<Option<u8>, D::Error>
where
    D: Deserializer<'de>,
{
    let v: Option<serde_json::Value> = serde::Deserialize::deserialize(d)?;
    match v {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => match n.as_u64() {
            Some(l @ 0..=2) => Ok(Some(l as u8)),
            _ => Err(D::Error::custom(PRIORITY_ERROR_PREFIX)),
        },
        Some(_) => Err(D::Error::custom(PRIORITY_ERROR_PREFIX)),
    }
}

/// True when a request-body parse error came from `de_priority` (its message starts with
/// the prefix, after the serde path's `": "`).
pub(crate) fn is_priority_error(msg: &str) -> bool {
    msg.split(": ").any(|s| s.starts_with(PRIORITY_ERROR_PREFIX))
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

    use super::*;

    #[derive(serde::Deserialize)]
    struct Probe {
        #[serde(default, deserialize_with = "de_priority")]
        priority: Option<u8>,
    }

    fn parse(json: &str) -> Result<Probe, serde_json::Error> {
        serde_json::from_str(json)
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn accepts_levels_and_defaults_absent_and_null() {
        for l in 0u8..=2 {
            let p = parse(&format!("{{\"priority\": {l}}}")).unwrap();
            assert_eq!(p.priority, Some(l));
        }
        assert_eq!(parse("{}").unwrap().priority, None);
        assert_eq!(parse("{\"priority\": null}").unwrap().priority, None);
        assert_eq!(parse("{}").unwrap().priority.unwrap_or(DEFAULT_PRIORITY), 1);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn rejects_non_integer_and_out_of_range() {
        for bad in ["1.0", "\"1\"", "true", "-1", "3", "[1]", "{}"] {
            let e = parse(&format!("{{\"priority\": {bad}}}")).err().unwrap_or_else(|| panic!("{bad} accepted"));
            let msg = e.to_string();
            assert!(msg.contains(PRIORITY_ERROR_PREFIX), "{bad}: {msg}");
            assert!(is_priority_error(&msg), "{bad}: {msg}");
        }
        assert!(!is_priority_error("video_frames.fps must be positive"));
    }
}
