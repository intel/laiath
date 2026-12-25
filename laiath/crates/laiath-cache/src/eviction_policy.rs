// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Eviction strategy abstraction (pool-redesign §5.0 / §5.1 / §C8).
//!
//! Two orthogonal, **injectable** strategy dimensions — both deliberately
//! left as extension points so they can be tuned later WITHOUT touching the
//! eviction flow (`evict_one_lru` / `pick_lru_path`):
//!
//! 1. **Scoring** — `EvictionPolicy` trait. Given the pool-agnostic
//!    `EvictCandidate` feature record, decide `Protected` or `Evict(score)`
//!    (higher score = evicted first). The KV pool and the GDN pool each hold
//!    their OWN `Box<dyn EvictionPolicy>` (may be the same impl or different).
//!    Swapping algorithms swaps the impl only; the flow is untouched.
//!
//! 2. **Coupling** — `EvictCoupling` enum. Whether KV-pressure and
//!    GDN-pressure evict **independently** (`Independent`, default) or whether
//!    evicting one node drags the other dimension with it (`BundledLeaf`).
//!    This is a measured A/B knob (pool-redesign §5.0), parameterised — not
//!    hard-coded.
//!
//! Per CLAUDE.md §2 (simplicity) and pool-redesign §C8: two scoring impls are
//! implemented here — `RawLruPolicy` (the KV pool's default, pure-LRU, never
//! protects) and `DefaultSlruPolicy` (the GDN pool's default, SLRU + anti-
//! thrash) — plus the DEFAULT coupling (`Independent`). The trait + enum are
//! the stable extension points; further implementations are deferred to the
//! measurement phase.

/// Pool-agnostic eviction-candidate features. Both KV (leaf) and GDN
/// (leaf or stripped internal node) candidates fill this same record, so a
/// single `EvictionPolicy` can score either pool (pool-redesign §5.1).
#[derive(Debug, Clone, Copy)]
pub struct EvictCandidate {
    /// Current logical clock (monotonic tick).
    pub now: u64,
    /// Tick of the candidate's last access (LRU age = `now - last_access`).
    pub last_access: u64,
    /// Reuse count — how many times this prefix was hit.
    pub hit_count: u64,
    /// Normalised prefix depth in `[0, 1]`. KV: `token_len / max_ctx`;
    /// GDN: `snap_pos / max_ctx`. Deeper prefixes are cheaper to keep
    /// (more recompute saved) so the default policy weights them up.
    pub depth: f32,
    /// Tick at which this candidate was restored from NVMe (0 if never).
    /// Drives the anti-thrash min-residency window. Forward-looking field
    /// for the offload phases; `Resident`-only callers pass 0.
    pub restored_at: u64,
    /// Hard-pinned (P2.4 SLRU / explicit `set_pinned`). Never evicted.
    /// D1: denotes either `PrefixMeta::PIN_GPU_RESIDENT` (soft, T1-exempt)
    /// or `PIN_DEVICE_ONLY` (hard, docs/architecture/adr-pin-device-only.md)
    /// — i.e. `PrefixMeta::is_pinned_at_all()`. `PIN_NO_DELETE` does not set
    /// this (it permits GPU residency to be given up).
    pub pinned: bool,
    /// Which tier this candidate currently occupies (KV: `PrefixMeta.tier`;
    /// GDN: synthesized from which of slot/host/disk holds `snap_pos`). Lets
    /// a policy score a device->host demote differently from a host->SSD
    /// demote (ADR `docs/architecture/adr-host-kv-tier.md` §7.3).
    /// Pre-host-tier callers pass `Resident` => byte-identical scoring.
    pub tier: crate::radix::Tier,
}

/// Outcome of scoring one candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EvictDecision {
    /// Never evict (pinned / inside anti-thrash window).
    Protected,
    /// Eligible — higher score is evicted first.
    Evict(f64),
}

/// Pluggable scoring strategy (pool-redesign §5.1, aligned with SGLang's
/// 7-policy `eviction_strategy.get_priority`). The eviction flow calls
/// `decide` and never embeds an algorithm itself.
pub trait EvictionPolicy: Send + Sync {
    fn decide(&self, c: &EvictCandidate) -> EvictDecision;
}

/// KV/GDN eviction coupling mode (pool-redesign §5.0). A measured A/B knob.
///
/// `Independent` (default): KV-pressure evicts only KV; GDN-pressure evicts
/// only GDN. The two LRU chains never read each other's state.
///
/// `BundledLeaf` (reserved): evicting a leaf takes KV+GDN together (node-level
/// atomic). Only the enum slot exists in Task 1 — the flow branches on it but
/// the bundled arm is not yet implemented (pool-redesign §C8: deferred to the
/// measurement phase).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum EvictCoupling {
    #[default]
    Independent,
    BundledLeaf,
}

impl EvictCoupling {
    /// Parse the `LAIATH_EVICT_COUPLING` env value. Unknown → default.
    ///
    /// `bundled_leaf` is a RESERVED A/B knob (§5.0/§C8) that is not implemented;
    /// rather than arm a driver-thread panic (`unimplemented!()` fires on the
    /// first eviction), we log and fall back to `Independent`. A value only
    /// takes effect once `BundledLeaf` is actually implemented.
    pub fn from_env_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "bundled_leaf" | "bundled" => {
                tracing::warn!(
                    event = "evict_coupling_bundled_leaf_not_implemented",
                    "LAIATH_EVICT_COUPLING=bundled_leaf is reserved/unimplemented \
                     (§5.0/§C8) — falling back to Independent"
                );
                EvictCoupling::Independent
            }
            _ => EvictCoupling::Independent,
        }
    }
}

/// Tunable thresholds for `DefaultSlruPolicy`. All env-overridable (§8).
#[derive(Debug, Clone, Copy)]
pub struct SlruConfig {
    /// `hit_count >= protect_threshold` → the entry enters the protected
    /// segment (its effective age is capped). SGLang `protected_threshold=2`.
    pub protect_threshold: u64,
    /// Age cap (ticks) applied to protected entries — bounds how "old" a
    /// frequently-reused prefix can look, so it survives LRU pressure.
    pub protect_age_cap: u64,
    /// Minimum residency (ticks) after a restore before a candidate may be
    /// evicted again — anti-thrash. Resident-only callers (Task 1) pass
    /// `restored_at = 0`, so this never triggers for them.
    pub min_residency_ticks: u64,
}

impl Default for SlruConfig {
    fn default() -> Self {
        Self {
            protect_threshold: 2,
            protect_age_cap: 1 << 20,
            min_residency_ticks: 0,
        }
    }
}

/// D5 (pool-redesign §5.1): pure-LRU scoring, the KV pool's default. Score is
/// a strictly monotone-decreasing function of `last_access` (older
/// `last_access` → higher score → evicted first), so `argmax(score)` under
/// strict `>` is equivalent to today's raw-timestamp `argmin(ts)` under
/// strict `<`, INCLUDING the pre-existing first-encountered tie-break
/// behavior. `hit_count` / `depth` / `restored_at` / `pinned` are
/// deliberately ignored — that's the point: this policy is pure LRU so
/// wiring it into `pick_lru_path` doesn't change KV eviction behavior by
/// default. It NEVER returns `Protected`, not even when `c.pinned` is true —
/// this is deliberate, it's what keeps KV eviction byte-identical to today's
/// raw-timestamp comparison (GPU-pin protection for KV is out of scope here).
#[derive(Debug, Clone, Copy, Default)]
pub struct RawLruPolicy;

impl EvictionPolicy for RawLruPolicy {
    fn decide(&self, c: &EvictCandidate) -> EvictDecision {
        EvictDecision::Evict(c.now.saturating_sub(c.last_access) as f64)
    }
}

/// Default scoring: SLRU (protected segment for reused prefixes) + anti-thrash
/// min-residency + depth weighting (pool-redesign §5.1). The single concrete
/// `EvictionPolicy` shipped in Task 1.
#[derive(Debug, Clone, Default)]
pub struct DefaultSlruPolicy {
    pub cfg: SlruConfig,
}

impl DefaultSlruPolicy {
    pub fn new(cfg: SlruConfig) -> Self {
        Self { cfg }
    }
}

impl DefaultSlruPolicy {
    /// ADR `docs/architecture/adr-host-kv-tier.md` §7.3 (Wave 5) — a
    /// host-resident GDN candidate's onward demote (host->disk) is a cheap,
    /// often-free (§7.2 WriteThrough) metadata operation, whereas a
    /// device-resident candidate's demote is a real d2h+PCIe copy. Under
    /// equal age, prefer evicting the cheaper-to-demote host-resident
    /// candidate by boosting its score. PLACEHOLDER — TODO: tune via A/B
    /// (ADR §9(10) supplies the real constant once measured; `radix.rs`'s
    /// `PRIORITY_IMMUNITY_MIN_TOKENS` doc documents the same placeholder
    /// discipline). Pre-host-tier callers pass `tier: Resident`, which this
    /// multiplier never touches — byte-identical scoring is preserved.
    const HOST_DEMOTE_COST_MULTIPLIER: f64 = 2.0;
}

impl EvictionPolicy for DefaultSlruPolicy {
    fn decide(&self, c: &EvictCandidate) -> EvictDecision {
        if c.pinned {
            return EvictDecision::Protected;
        }
        // Anti-thrash: a just-restored candidate is protected for the
        // min-residency window (no-op when restored_at == 0).
        if c.restored_at != 0
            && c.now.saturating_sub(c.restored_at) < self.cfg.min_residency_ticks
        {
            return EvictDecision::Protected;
        }
        let age = c.now.saturating_sub(c.last_access);
        // SLRU: cap the effective age of protected (frequently-reused) prefixes.
        let aged = if c.hit_count >= self.cfg.protect_threshold {
            age.min(self.cfg.protect_age_cap)
        } else {
            age
        };
        // Higher score evicted first: old + rarely-hit + shallow ⇒ high score.
        let denom = (1.0 + c.hit_count as f64) * (0.5 + 0.5 * c.depth as f64);
        let mut score = aged as f64 / denom;
        // Wave 5 (ADR §7.3): demote-cost multiplier — see the constant's doc.
        if matches!(c.tier, crate::radix::Tier::HostResident) {
            score *= Self::HOST_DEMOTE_COST_MULTIPLIER;
        }
        EvictDecision::Evict(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand() -> EvictCandidate {
        EvictCandidate {
            now: 1000,
            last_access: 0,
            hit_count: 0,
            depth: 0.0,
            restored_at: 0,
            pinned: false,
            tier: crate::radix::Tier::Resident,
        }
    }

    #[test]
    fn pinned_is_protected() {
        let p = DefaultSlruPolicy::default();
        let mut c = cand();
        c.pinned = true;
        assert_eq!(p.decide(&c), EvictDecision::Protected);
    }

    #[test]
    fn older_scores_higher() {
        let p = DefaultSlruPolicy::default();
        let mut old = cand();
        old.last_access = 0; // age 1000
        let mut fresh = cand();
        fresh.last_access = 900; // age 100
        let (so, sf) = (p.decide(&old), p.decide(&fresh));
        match (so, sf) {
            (EvictDecision::Evict(a), EvictDecision::Evict(b)) => assert!(a > b),
            _ => panic!("both should be evictable"),
        }
    }

    #[test]
    fn reused_prefix_protected_segment_lowers_score() {
        let p = DefaultSlruPolicy::default();
        let mut hot = cand();
        hot.last_access = 0;
        hot.hit_count = 10; // >= protect_threshold ⇒ age capped + big denom
        let mut cold = cand();
        cold.last_access = 0;
        cold.hit_count = 0;
        match (p.decide(&hot), p.decide(&cold)) {
            (EvictDecision::Evict(h), EvictDecision::Evict(c)) => assert!(h < c),
            _ => panic!("both evictable"),
        }
    }

    #[test]
    fn deeper_prefix_scores_lower() {
        let p = DefaultSlruPolicy::default();
        let mut shallow = cand();
        shallow.last_access = 0;
        shallow.depth = 0.0;
        let mut deep = cand();
        deep.last_access = 0;
        deep.depth = 1.0;
        match (p.decide(&shallow), p.decide(&deep)) {
            (EvictDecision::Evict(s), EvictDecision::Evict(d)) => assert!(s > d),
            _ => panic!("both evictable"),
        }
    }

    #[test]
    fn min_residency_protects_just_restored() {
        let p = DefaultSlruPolicy::new(SlruConfig {
            min_residency_ticks: 500,
            ..Default::default()
        });
        let mut c = cand();
        c.now = 1000;
        c.restored_at = 800; // 200 < 500 ⇒ protected
        assert_eq!(p.decide(&c), EvictDecision::Protected);
        c.restored_at = 400; // 600 >= 500 ⇒ evictable
        assert!(matches!(p.decide(&c), EvictDecision::Evict(_)));
    }

    #[test]
    fn raw_lru_scores_purely_by_age() {
        let p = RawLruPolicy;
        let mut old = cand();
        old.last_access = 0; // age 1000
        let mut fresh = cand();
        fresh.last_access = 900; // age 100
        match (p.decide(&old), p.decide(&fresh)) {
            (EvictDecision::Evict(a), EvictDecision::Evict(b)) => assert!(a > b),
            _ => panic!("both should be evictable"),
        }
    }

    #[test]
    fn raw_lru_never_protects_even_when_pinned() {
        let p = RawLruPolicy;
        let mut c = cand();
        c.pinned = true;
        assert!(matches!(p.decide(&c), EvictDecision::Evict(_)));
    }

    #[test]
    fn raw_lru_ignores_hit_count_and_depth() {
        let p = RawLruPolicy;
        let mut a = cand();
        a.last_access = 0;
        a.hit_count = 0;
        a.depth = 0.0;
        let mut b = cand();
        b.last_access = 0;
        b.hit_count = 10;
        b.depth = 1.0;
        match (p.decide(&a), p.decide(&b)) {
            (EvictDecision::Evict(sa), EvictDecision::Evict(sb)) => assert_eq!(sa, sb),
            _ => panic!("both evictable"),
        }
    }

    #[test]
    fn coupling_env_parse() {
        assert_eq!(EvictCoupling::from_env_str("independent"), EvictCoupling::Independent);
        // `bundled_leaf` is reserved/unimplemented → falls back to Independent
        // (not BundledLeaf) so it can't arm a driver-thread panic. It will map
        // to BundledLeaf only once that mode is actually implemented.
        assert_eq!(EvictCoupling::from_env_str("bundled_leaf"), EvictCoupling::Independent);
        assert_eq!(EvictCoupling::from_env_str("garbage"), EvictCoupling::Independent);
        assert_eq!(EvictCoupling::default(), EvictCoupling::Independent);
    }
}
