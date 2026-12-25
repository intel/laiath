// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KV tier-count selection (`--kv-tiers` / `LAIATH_KV_TIERS`).
//!
//! 1 = GPU only, 2 = GPU->SSD when a disk spill hook exists (else GPU->CPU),
//! 3 = GPU->CPU->SSD. Default 2.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvTierPlan {
    pub host: bool,
    pub disk: bool,
}

/// Parse the raw tier count; `None` or an invalid value gives 2.
pub fn parse_kv_tiers(raw: Option<&str>) -> u8 {
    match raw {
        None => 2,
        Some(s) => match s.trim() {
            "1" => 1,
            "2" => 2,
            "3" => 3,
            _ => {
                tracing::warn!(event = "kv_tiers_invalid", raw = s);
                2
            }
        },
    }
}

pub fn requested_kv_tiers_from_env() -> u8 {
    parse_kv_tiers(std::env::var("LAIATH_KV_TIERS").ok().as_deref())
}

/// Tier 1 (GPU only) ignores the offload dir.
pub fn offload_dir_effective(dir_set: bool, requested: u8) -> bool {
    dir_set && requested != 1
}

/// Resolve the demote topology. Any `requested` outside 1..=3 is treated as 2.
pub fn resolve_kv_tiers(requested: u8, disk_available: bool, host_available: bool) -> KvTierPlan {
    match requested {
        1 => KvTierPlan { host: false, disk: false },
        3 => KvTierPlan { host: host_available, disk: disk_available },
        _ => KvTierPlan {
            host: !disk_available && host_available,
            disk: disk_available,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_tiers_resolve_table() {
        for requested in [0u8, 1, 2, 3, 9] {
            for disk in [false, true] {
                for host in [false, true] {
                    let want = match requested {
                        1 => KvTierPlan { host: false, disk: false },
                        3 => KvTierPlan { host, disk },
                        _ => KvTierPlan { host: !disk && host, disk },
                    };
                    assert_eq!(
                        resolve_kv_tiers(requested, disk, host),
                        want,
                        "requested={requested} disk={disk} host={host}"
                    );
                }
            }
        }
        // Explicit spot checks (independent of the formula above).
        assert_eq!(resolve_kv_tiers(2, true, true), KvTierPlan { host: false, disk: true });
        assert_eq!(resolve_kv_tiers(2, false, true), KvTierPlan { host: true, disk: false });
        assert_eq!(resolve_kv_tiers(3, true, true), KvTierPlan { host: true, disk: true });
        assert_eq!(resolve_kv_tiers(1, true, true), KvTierPlan { host: false, disk: false });
        assert_eq!(resolve_kv_tiers(9, true, true), KvTierPlan { host: false, disk: true });
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_tiers_offload_dir_effective() {
        for requested in [1u8, 2, 3] {
            assert!(!offload_dir_effective(false, requested), "requested={requested}");
        }
        assert!(!offload_dir_effective(true, 1));
        assert!(offload_dir_effective(true, 2));
        assert!(offload_dir_effective(true, 3));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_tiers_parse_table() {
        let cases: [(Option<&str>, u8); 7] = [
            (None, 2),
            (Some("1"), 1),
            (Some(" 3 "), 3),
            (Some("2"), 2),
            (Some("0"), 2),
            (Some("4"), 2),
            (Some("x"), 2),
        ];
        for (raw, want) in cases {
            assert_eq!(parse_kv_tiers(raw), want, "raw={raw:?}");
        }
    }
}
