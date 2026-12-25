// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Execution of one `ScheduledAction::PrefillGroup` (plan CT-2/CT-4/CT-5, L2-6).
//!
//! The driver's `PrefillGroup` arm calls only [`execute_prefill_group`]. The
//! engine state (slots, KV blocks, GPU forward) sits behind [`GroupHost`], so
//! the all-or-none admission, the single forward, the atomic failure and the
//! group forward ids are unit-tested without a GPU (V04) with a fake host.
//! This file is NOT behind the `sycl` feature.

use std::sync::atomic::{AtomicU64, Ordering};

use laiath_cache::cache::ReqId;

/// Engine-global id of group forwards; 0 means "not grouped" (CT-4), so the
/// first id is 1.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
static NEXT_GROUP_FWD_ID: AtomicU64 = AtomicU64::new(1);

/// Writes one log line with a single `write(2)`. `eprintln!` on the unbuffered stderr issues one write
/// per format piece, so a concurrent tracing line can land inside it and tear the line the V10/V09 drivers
/// parse (`prefill_group_failed gid=<tracing line>`).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn emit_line(mut s: String) {
    s.push('\n');
    // One `{}` piece = one write(2) on the unbuffered stderr; `eprint!` (unlike a raw
    // `stderr().write_all`) is still captured by libtest.
    eprint!("{s}");
}

macro_rules! group_log {
    ($($arg:tt)*) => { $crate::prefill_group::emit_line(format!($($arg)*)) };
}
pub(crate) use group_log;

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn next_group_fwd_id() -> u64 {
    NEXT_GROUP_FWD_ID.fetch_add(1, Ordering::Relaxed)
}

/// Why admitting one member failed.
#[derive(Debug)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub enum AdmitErr {
    /// KV block pool (or slot) exhausted: retry later when other work frees it.
    PoolExhausted,
    /// Any other error: the group fails (CT-5).
    Other(String),
}

/// What the driver learns from one group action.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub enum GroupOutcome {
    /// One forward ran for the members; `fwd_id` is shared by all of them.
    Done { fwd_id: u64 },
    /// Admission did not fit; nothing is held, the scheduler re-emits the
    /// same sub-group on a later step.
    Deferred,
    /// The whole group failed (CT-5); `fail_all` ran.
    Failed,
    /// Fewer than 2 members stayed groupable after `prune` (CT-A7): every
    /// member was released and ungrouped, no forward ran; they continue as
    /// ordinary requests.
    Declined,
}

/// `engine.prefill_group_kind` -> `GroupKind` (DA-5): absent or `cold` is a
/// cold group, `prefix_suffix` the AutoThink shape; any other value is an
/// error, never silently `cold`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn parse_group_kind(v: Option<&str>) -> Result<laiath_runtime::scheduler::GroupKind, String> {
    use laiath_runtime::scheduler::GroupKind;
    match v.map(str::trim) {
        None | Some("cold") => Ok(GroupKind::Cold),
        Some("prefix_suffix") => Ok(GroupKind::PrefixSuffix),
        Some(other) => Err(format!(
            "engine.prefill_group_kind must be `cold` or `prefix_suffix`, got `{other}`"
        )),
    }
}

/// Per-member facts that decide whether a follower may run in a PrefixSuffix
/// group forward (CT-A7).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub struct PsMemberChecks {
    /// Plain bf16 paged KV: no TQ/OSCAR, `shared_fa_kv_backing` present.
    pub plain_paged_kv: bool,
    pub radix_enabled: bool,
    pub session_pos_zero: bool,
    pub text_only: bool,
    pub dflash2_tap: bool,
    /// A deferred spec take (`parked_spec`, priority scheduling only) is still pending: the S2 pass takes it only on an ordinary prefill action.
    pub spec_take_pending: bool,
}

/// Why a member cannot be grouped (None = it can). Pure, table-tested.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn ps_decline_reason(c: &PsMemberChecks) -> Option<&'static str> {
    if !c.plain_paged_kv {
        Some("kv_backing")
    } else if !c.radix_enabled {
        Some("radix_off")
    } else if !c.session_pos_zero {
        Some("not_cold")
    } else if !c.text_only {
        Some("images")
    } else if c.dflash2_tap {
        Some("dflash2")
    } else if c.spec_take_pending {
        Some("spec_take_pending")
    } else {
        None
    }
}

/// Members to ungroup because their actual replay windows (known only after
/// `Prepare`) sum past the group token limit: the largest windows go first
/// until the rest fits (CT-A7). Ties keep the later member out first.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn oversize_prunes(windows: &[(ReqId, usize)], limit: usize) -> Vec<ReqId> {
    let mut total: usize = windows.iter().map(|&(_, w)| w).sum();
    let mut order: Vec<(ReqId, usize)> = windows.to_vec();
    order.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)));
    let mut out = Vec::new();
    for (m, w) in order {
        if total <= limit {
            break;
        }
        total -= w;
        out.push(m);
    }
    out
}

/// The engine side of a group action.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub trait GroupHost {
    /// Per-member forward result (the first-token logits).
    type Output;

    /// A cancel flag is set on `m` or on any other member of its group.
    fn cancelled(&self, m: ReqId) -> bool;
    /// Take a slot + KV blocks for `m` (cold paged cache).
    fn admit(&mut self, m: ReqId) -> Result<(), AdmitErr>;
    /// Give back what `admit` took for `m`.
    fn release(&mut self, m: ReqId);
    /// Work outside this sub-group holds resources that will be freed later.
    fn other_work_running(&self, members: &[ReqId]) -> bool;
    /// Prompt length of an admitted member (for `m_total`).
    fn prompt_len(&self, m: ReqId) -> usize;
    /// ONE multi-sequence forward over the members, in order.
    fn forward(&mut self, members: &[ReqId]) -> Result<Vec<Self::Output>, anyhow::Error>;
    /// Hand `m` its logits: it enters decode (first-token readout).
    fn complete(&mut self, m: ReqId, out: Self::Output, fwd_id: u64);
    /// Fail every member of `gid` (the sub-group `members` and any still queued
    /// in later sub-groups) with one error and free what they hold. Returns N,
    /// the number of members of the gid.
    fn fail_all(&mut self, gid: u64, members: &[ReqId], reason: &str) -> usize;
    /// After ALL admits, before the forward: the members that cannot join the
    /// batched forward (CT-A7). Default none, so the Cold host is unchanged.
    fn prune(&mut self, _admitted: &[ReqId]) -> Vec<ReqId> {
        Vec::new()
    }
    /// Hand the declined members back to the scheduler as ordinary requests
    /// (`Scheduler::ungroup`). Called after their `release`. Default no-op.
    fn ungroup(&mut self, _members: &[ReqId]) {}
    /// Reason printed on the `prefill_group_declined` line of the last `prune`.
    fn decline_reason(&self) -> &'static str {
        "declined"
    }
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn fail<H: GroupHost>(host: &mut H, gid: u64, members: &[ReqId], reason: &str) -> GroupOutcome {
    let n = host.fail_all(gid, members, reason);
    group_log!("prefill_group_failed gid={gid} n={n} reason={reason}");
    GroupOutcome::Failed
}

/// Run one sub-group: all-or-none admission, one forward, per-member complete.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn execute_prefill_group<H: GroupHost>(
    host: &mut H,
    gid: u64,
    members: &[ReqId],
) -> GroupOutcome {
    if members.iter().any(|&m| host.cancelled(m)) {
        return fail(host, gid, members, "cancel");
    }
    for (i, &m) in members.iter().enumerate() {
        match host.admit(m) {
            Ok(()) => {}
            Err(AdmitErr::PoolExhausted) if host.other_work_running(members) => {
                for &a in &members[..i] {
                    host.release(a);
                }
                return GroupOutcome::Deferred;
            }
            Err(e) => {
                for &a in &members[..i] {
                    host.release(a);
                }
                let reason = match e {
                    AdmitErr::PoolExhausted => "admit_pool_exhausted",
                    AdmitErr::Other(_) => "admit",
                };
                if let AdmitErr::Other(msg) = &e {
                    eprintln!("prefill_group admit error gid={gid}: {msg}");
                }
                return fail(host, gid, members, reason);
            }
        }
    }
    let pruned = host.prune(members);
    let active: Vec<ReqId>;
    let members: &[ReqId] = if pruned.is_empty() {
        members
    } else {
        // Fewer than 2 left -> the whole sub-group is ungrouped.
        let keep: Vec<ReqId> = members.iter().copied().filter(|m| !pruned.contains(m)).collect();
        let declined: Vec<ReqId> = if keep.len() < 2 { members.to_vec() } else { pruned };
        for &m in &declined {
            host.release(m);
        }
        host.ungroup(&declined);
        group_log!(
            "prefill_group_declined gid={gid} reason={} members={}",
            host.decline_reason(),
            declined.len()
        );
        if keep.len() < 2 {
            return GroupOutcome::Declined;
        }
        active = keep;
        &active
    };
    // A cancel that landed while the members were being admitted/prepared:
    // fail the whole group before the forward instead of running it.
    if members.iter().any(|&m| host.cancelled(m)) {
        for &m in members {
            host.release(m);
        }
        return fail(host, gid, members, "cancel");
    }
    match host.forward(members) {
        Err(e) => {
            eprintln!("prefill_group forward error gid={gid}: {e:#}");
            for &m in members {
                host.release(m);
            }
            fail(host, gid, members, "forward")
        }
        Ok(outs) if outs.len() != members.len() => {
            for &m in members {
                host.release(m);
            }
            fail(host, gid, members, "forward_arity")
        }
        Ok(outs) => {
            let fwd_id = next_group_fwd_id();
            let m_total: usize = members.iter().map(|&m| host.prompt_len(m)).sum();
            group_log!(
                "prefill_group_forward gid={gid} n_seqs={} m_total={m_total} fwd_id={fwd_id}",
                members.len()
            );
            for (&m, out) in members.iter().zip(outs) {
                host.complete(m, out, fwd_id);
            }
            GroupOutcome::Done { fwd_id }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    const PAGE: usize = 64;

    /// 4 members x 5413 tokens (V07 shape), 4 slots, KV pool in blocks of 64.
    struct FakeHost {
        gid_members: Vec<ReqId>,
        lens: HashMap<ReqId, usize>,
        max_slots: usize,
        pool_blocks: usize,
        slots: usize,
        blocks: usize,
        held: HashSet<ReqId>,
        others_running: bool,
        forward_err: bool,
        cancel: HashSet<ReqId>,
        forward_calls: usize,
        completed: Vec<(ReqId, u64)>,
        failed: Vec<(u64, String, usize)>,
    }

    impl FakeHost {
        fn new(pool_blocks: usize) -> Self {
            let gid_members: Vec<ReqId> = vec![1, 2, 3, 4];
            let lens = gid_members.iter().map(|&m| (m, 5413)).collect();
            FakeHost {
                gid_members,
                lens,
                max_slots: 4,
                pool_blocks,
                slots: 0,
                blocks: 0,
                held: HashSet::new(),
                others_running: true,
                forward_err: false,
                cancel: HashSet::new(),
                forward_calls: 0,
                completed: Vec::new(),
                failed: Vec::new(),
            }
        }
        fn need(&self, m: ReqId) -> usize {
            self.lens[&m].div_ceil(PAGE)
        }
    }

    impl GroupHost for FakeHost {
        type Output = u32;
        fn cancelled(&self, m: ReqId) -> bool {
            self.cancel.contains(&m)
        }
        fn admit(&mut self, m: ReqId) -> Result<(), AdmitErr> {
            let need = self.need(m);
            if self.slots + 1 > self.max_slots || self.blocks + need > self.pool_blocks {
                return Err(AdmitErr::PoolExhausted);
            }
            self.slots += 1;
            self.blocks += need;
            self.held.insert(m);
            Ok(())
        }
        fn release(&mut self, m: ReqId) {
            if self.held.remove(&m) {
                self.slots -= 1;
                self.blocks -= self.need(m);
            }
        }
        fn other_work_running(&self, _members: &[ReqId]) -> bool {
            self.others_running
        }
        fn prompt_len(&self, m: ReqId) -> usize {
            self.lens[&m]
        }
        fn forward(&mut self, members: &[ReqId]) -> Result<Vec<u32>, anyhow::Error> {
            self.forward_calls += 1;
            if self.forward_err {
                anyhow::bail!("injected forward error");
            }
            Ok(members.iter().map(|&m| m as u32).collect())
        }
        fn complete(&mut self, m: ReqId, _out: u32, fwd_id: u64) {
            self.completed.push((m, fwd_id));
        }
        fn fail_all(&mut self, gid: u64, members: &[ReqId], reason: &str) -> usize {
            // members of the sub-group release what they hold; the queued 4th
            // member is failed too (it holds nothing).
            for &m in members {
                self.release(m);
            }
            let n = self.gid_members.len();
            self.failed.push((gid, reason.to_string(), n));
            n
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_admission_all_or_none() {
        // 85 blocks per member; a pool of 3 members + 10 blocks: the 4th admit
        // of the sub-group returns PoolExhausted.
        let mut h = FakeHost::new(3 * 85 + 10);
        let out = execute_prefill_group(&mut h, 7, &[1, 2, 3, 4]);
        assert_eq!(out, GroupOutcome::Deferred);
        assert_eq!(h.slots, 0, "admitted members released");
        assert_eq!(h.blocks, 0, "admitted blocks released");
        assert_eq!(h.forward_calls, 0, "no forward on a deferred sub-group");
        assert!(h.completed.is_empty());
        assert!(h.failed.is_empty());

        // The same pool admits the 3-member sub-group.
        let out = execute_prefill_group(&mut h, 7, &[1, 2, 3]);
        assert!(matches!(out, GroupOutcome::Done { .. }));
        assert_eq!(h.forward_calls, 1);
        assert_eq!(h.slots, 3);

        // PoolExhausted with nothing else running: the group fails (CT-5).
        let mut h = FakeHost::new(3 * 85 + 10);
        h.others_running = false;
        let out = execute_prefill_group(&mut h, 7, &[1, 2, 3, 4]);
        assert_eq!(out, GroupOutcome::Failed);
        assert_eq!((h.slots, h.blocks, h.forward_calls), (0, 0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_member_error_fails_all() {
        // Injected forward error on sub-group 1 (3 members): all 4 members of
        // the gid fail with one reason, nothing stays held.
        let mut h = FakeHost::new(10_000);
        h.forward_err = true;
        let out = execute_prefill_group(&mut h, 9, &[1, 2, 3]);
        assert_eq!(out, GroupOutcome::Failed);
        assert_eq!(h.failed, vec![(9, "forward".to_string(), 4)]);
        assert_eq!((h.slots, h.blocks), (0, 0));
        assert!(h.completed.is_empty());

        // A cancel flag on one member before the forward: same.
        let mut h = FakeHost::new(10_000);
        h.cancel.insert(2);
        let out = execute_prefill_group(&mut h, 9, &[1, 2, 3]);
        assert_eq!(out, GroupOutcome::Failed);
        assert_eq!(h.failed, vec![(9, "cancel".to_string(), 4)]);
        assert_eq!((h.slots, h.blocks, h.forward_calls), (0, 0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_outcome_fwd_ids() {
        let mut h = FakeHost::new(10_000);
        let a = execute_prefill_group(&mut h, 5, &[1, 2, 3]);
        let b = execute_prefill_group(&mut h, 5, &[4]);
        let (GroupOutcome::Done { fwd_id: ida }, GroupOutcome::Done { fwd_id: idb }) = (a, b) else {
            panic!("both sub-groups must complete");
        };
        assert!(ida != 0 && idb != 0);
        assert!(idb > ida, "ids strictly increase");
        let ids: Vec<u64> = h.completed.iter().map(|&(_, id)| id).collect();
        assert_eq!(ids, vec![ida, ida, ida, idb], "members of a sub-group share one id");
        let distinct: HashSet<u64> = ids.into_iter().collect();
        assert_eq!(distinct.len(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn feature_trace_prefill_forward_fields() {
        use laiath_engine_abi::{RFeatureTrace, RPollOutcomeVariant, ENGINE_ABI_VERSION};
        fn assert_copy<T: Copy>() {}
        assert_copy::<RFeatureTrace>();
        let t = RFeatureTrace::default();
        assert_eq!(t.prefill_forwards, 0);
        assert_eq!(t.prefill_group_fwd_id, 0);
        assert_eq!(ENGINE_ABI_VERSION, "0.37.0");
        assert!(std::mem::size_of::<RPollOutcomeVariant>() <= 64 * std::mem::size_of::<usize>());
    }

    // ---- PrefixSuffix host shape (V03 prefill_group_ps_*) -------------------

    /// Followers 2..=4 of an AutoThink gid (the leader, 1, is not in a group
    /// forward). Counters mirror what the real host owns per member: a radix
    /// match lock taken by admit, a pending reservation completed at harvest
    /// (admit) or at fail, KV blocks for the window, a slot.
    struct PsHost {
        window: HashMap<ReqId, usize>,
        limit: usize,
        pool_blocks: usize,
        max_slots: usize,
        slots: usize,
        blocks: usize,
        locks: usize,
        /// followers whose reservation is still pending
        reservations: HashSet<ReqId>,
        held: HashSet<ReqId>,
        leader_published: bool,
        others_running: bool,
        forward_err: bool,
        admit_err_at: Option<ReqId>,
        cancel: HashSet<ReqId>,
        cancel_on_admit: Option<ReqId>,
        events: Vec<String>,
        forward_calls: Vec<Vec<ReqId>>,
        completed: Vec<(ReqId, u64)>,
        finish_queue: Vec<ReqId>,
        ungrouped: Vec<ReqId>,
        failed: Vec<(u64, String, usize)>,
        ineligible: HashSet<ReqId>,
        declined_now: Vec<ReqId>,
        /// invariant violations seen by the mock; every test ends with `assert_clean`
        violations: Vec<String>,
    }

    impl PsHost {
        fn new(win: usize) -> Self {
            let followers: Vec<ReqId> = vec![2, 3, 4];
            PsHost {
                window: followers.iter().map(|&m| (m, win)).collect(),
                limit: 16384,
                pool_blocks: 10_000,
                max_slots: 4,
                slots: 0,
                blocks: 0,
                locks: 0,
                reservations: followers.iter().copied().collect(),
                held: HashSet::new(),
                leader_published: false,
                others_running: true,
                forward_err: false,
                admit_err_at: None,
                cancel: HashSet::new(),
                cancel_on_admit: None,
                events: Vec::new(),
                forward_calls: Vec::new(),
                completed: Vec::new(),
                finish_queue: Vec::new(),
                ungrouped: Vec::new(),
                failed: Vec::new(),
                ineligible: HashSet::new(),
                declined_now: Vec::new(),
                violations: Vec::new(),
            }
        }
        fn assert_clean(&self) {
            assert!(self.violations.is_empty(), "mock invariant violations: {:?}", self.violations);
        }
        fn need(&self, m: ReqId) -> usize {
            self.window[&m].div_ceil(PAGE)
        }
        fn leader_publish(&mut self) {
            self.leader_published = true;
            self.events.push("publish".into());
        }
        fn counters(&self) -> (usize, usize, usize, usize) {
            (self.slots, self.blocks, self.locks, self.reservations.len())
        }
    }

    impl GroupHost for PsHost {
        type Output = u32;
        fn cancelled(&self, m: ReqId) -> bool {
            self.cancel.contains(&m)
        }
        fn admit(&mut self, m: ReqId) -> Result<(), AdmitErr> {
            if !self.leader_published {
                self.violations.push(format!("follower {m} admitted before the leader published"));
            }
            self.events.push(format!("admit{m}"));
            if self.cancel_on_admit == Some(m) {
                self.cancel.insert(m);
            }
            if self.admit_err_at == Some(m) {
                return Err(AdmitErr::Other("injected admit error".into()));
            }
            if self.ineligible.contains(&m) {
                // declined at prune: nothing is prepared or held
                self.declined_now.push(m);
                return Ok(());
            }
            let need = self.need(m);
            if self.slots + 1 > self.max_slots || self.blocks + need > self.pool_blocks {
                return Err(AdmitErr::PoolExhausted);
            }
            // relookup+harvest: take the match lock, complete the reservation
            self.locks += 1;
            self.reservations.remove(&m);
            self.slots += 1;
            self.blocks += need;
            self.held.insert(m);
            Ok(())
        }
        fn release(&mut self, m: ReqId) {
            if self.held.remove(&m) {
                self.slots -= 1;
                self.blocks -= self.need(m);
                self.locks -= 1;
            }
        }
        fn other_work_running(&self, _members: &[ReqId]) -> bool {
            self.others_running
        }
        fn prompt_len(&self, m: ReqId) -> usize {
            self.window[&m]
        }
        fn prune(&mut self, admitted: &[ReqId]) -> Vec<ReqId> {
            let mut out = self.declined_now.clone();
            let ws: Vec<(ReqId, usize)> = admitted
                .iter()
                .filter(|m| !out.contains(m))
                .map(|&m| (m, self.window[&m]))
                .collect();
            out.extend(oversize_prunes(&ws, self.limit));
            out
        }
        fn ungroup(&mut self, members: &[ReqId]) {
            self.ungrouped.extend_from_slice(members);
        }
        fn forward(&mut self, members: &[ReqId]) -> Result<Vec<u32>, anyhow::Error> {
            self.events.push("forward".into());
            self.forward_calls.push(members.to_vec());
            if self.forward_err {
                anyhow::bail!("injected forward error");
            }
            Ok(members.iter().map(|&m| m as u32).collect())
        }
        fn complete(&mut self, m: ReqId, _out: u32, fwd_id: u64) {
            self.events.push(format!("complete{m}"));
            self.completed.push((m, fwd_id));
            // the same tick's ordinary list gets the member for Finish
            self.finish_queue.push(m);
        }
        fn fail_all(&mut self, gid: u64, members: &[ReqId], reason: &str) -> usize {
            for &m in members {
                self.release(m);
            }
            // every follower of the gid: held ones (never admitted) lose their
            // pending reservation at finalize (T-02)
            let ids: Vec<ReqId> = self.window.keys().copied().collect();
            for m in ids {
                self.release(m);
                self.reservations.remove(&m);
            }
            let n = self.window.len() + 1;
            self.failed.push((gid, reason.to_string(), n));
            n
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_ps_order() {
        // Leader publishes, THEN the follower sub-group is admitted (relookup
        // + install per follower in index order), ONE forward over the
        // prepared windows, then each follower completes and is queued into
        // the same tick's ordinary list for the tail.
        let mut h = PsHost::new(41);
        h.leader_publish();
        let out = execute_prefill_group(&mut h, 11, &[2, 3, 4]);
        let GroupOutcome::Done { fwd_id } = out else { panic!("expected Done, got {out:?}") };
        assert_eq!(
            h.events,
            vec!["publish", "admit2", "admit3", "admit4", "forward", "complete2", "complete3", "complete4"]
        );
        assert_eq!(h.forward_calls, vec![vec![2, 3, 4]], "one forward over all windows");
        assert_eq!(h.completed, vec![(2, fwd_id), (3, fwd_id), (4, fwd_id)]);
        assert_eq!(h.finish_queue, vec![2, 3, 4]);
        assert_eq!(h.reservations.len(), 0, "reservations completed at harvest");
        assert_eq!(h.locks, 3, "locks stay until the ordinary tail / finalize");
        h.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_ps_member_error_fails_all() {
        // Forward error: all 4 members of the gid fail with one reason.
        let mut h = PsHost::new(45);
        h.leader_publish();
        h.forward_err = true;
        assert_eq!(execute_prefill_group(&mut h, 9, &[2, 3, 4]), GroupOutcome::Failed);
        assert_eq!(h.failed, vec![(9, "forward".to_string(), 4)]);
        assert_eq!(h.counters(), (0, 0, 0, 0), "slots, blocks, locks, reservations");
        assert!(h.completed.is_empty());
        h.assert_clean();

        // Admit error at member 3 of 3 after members 2 was prepared.
        let mut h = PsHost::new(45);
        h.leader_publish();
        h.admit_err_at = Some(3);
        assert_eq!(execute_prefill_group(&mut h, 9, &[2, 3, 4]), GroupOutcome::Failed);
        assert_eq!(h.failed, vec![(9, "admit".to_string(), 4)]);
        assert_eq!(h.counters(), (0, 0, 0, 0));
        assert_eq!(h.forward_calls.len(), 0);
        h.assert_clean();

        // PoolExhausted with nothing else running fails too, counters clean.
        let mut h = PsHost::new(45);
        h.leader_publish();
        h.max_slots = 2;
        h.others_running = false;
        assert_eq!(execute_prefill_group(&mut h, 9, &[2, 3, 4]), GroupOutcome::Failed);
        assert_eq!(h.failed, vec![(9, "admit_pool_exhausted".to_string(), 4)]);
        assert_eq!(h.counters(), (0, 0, 0, 0));
        h.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_ps_member_cancel_fails_all() {
        let mut h = PsHost::new(45);
        h.leader_publish();
        h.cancel.insert(3);
        assert_eq!(execute_prefill_group(&mut h, 9, &[2, 3, 4]), GroupOutcome::Failed);
        assert_eq!(h.failed, vec![(9, "cancel".to_string(), 4)]);
        assert_eq!(h.forward_calls.len(), 0, "no forward after a cancel");
        assert_eq!(h.counters(), (0, 0, 0, 0));
        assert!(h.events.iter().all(|e| !e.starts_with("admit")), "cancel is checked before any admit");
        h.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_ps_cancel_during_admit_skips_forward() {
        let mut h = PsHost::new(45);
        h.leader_publish();
        h.cancel_on_admit = Some(4);
        assert_eq!(execute_prefill_group(&mut h, 9, &[2, 3, 4]), GroupOutcome::Failed);
        assert_eq!(h.failed, vec![(9, "cancel".to_string(), 4)]);
        assert_eq!(h.forward_calls.len(), 0, "a cancel seen after admit must not run the forward");
        assert_eq!(h.counters(), (0, 0, 0, 0));
        h.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_ps_decline_oversize_window() {
        // pure rule: largest windows leave first until the rest fits
        assert_eq!(oversize_prunes(&[(2, 45), (3, 45), (4, 45)], 135), Vec::<ReqId>::new());
        assert_eq!(oversize_prunes(&[(2, 45), (3, 5413), (4, 45)], 200), vec![3]);
        assert_eq!(oversize_prunes(&[(2, 100), (3, 100), (4, 100)], 250), vec![4]);

        // one snapshot miss: member 3's window is the whole 5413-row prompt;
        // 2 members remain -> they run one forward, member 3 is ungrouped.
        let mut h = PsHost::new(45);
        h.window.insert(3, 5413);
        h.limit = 1000;
        h.leader_publish();
        let out = execute_prefill_group(&mut h, 5, &[2, 3, 4]);
        assert!(matches!(out, GroupOutcome::Done { .. }));
        assert_eq!(h.ungrouped, vec![3]);
        assert_eq!(h.forward_calls, vec![vec![2, 4]]);
        assert_eq!(h.counters().2, 2, "member 3's lock was released by the decline");
        h.assert_clean();

        // fewer than 2 left -> all ungrouped, no forward over an oversized batch
        let mut h = PsHost::new(45);
        h.window.insert(3, 5413);
        h.window.insert(4, 5413);
        h.limit = 1000;
        h.leader_publish();
        assert_eq!(execute_prefill_group(&mut h, 5, &[2, 3, 4]), GroupOutcome::Declined);
        assert_eq!(h.ungrouped, vec![2, 3, 4]);
        assert!(h.forward_calls.is_empty());
        assert_eq!(h.counters().0.max(h.counters().1).max(h.counters().2), 0);
        assert!(h.failed.is_empty(), "a decline is not a failure");
        h.assert_clean();

        // an ineligible member (image / dflash2 tap) is declined the same way
        let mut h = PsHost::new(45);
        h.ineligible.insert(4);
        h.leader_publish();
        let out = execute_prefill_group(&mut h, 5, &[2, 3, 4]);
        assert!(matches!(out, GroupOutcome::Done { .. }));
        assert_eq!(h.ungrouped, vec![4]);
        assert_eq!(h.forward_calls, vec![vec![2, 3]]);
        h.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_ps_kind_parse() {
        use laiath_runtime::scheduler::GroupKind;
        assert_eq!(parse_group_kind(None), Ok(GroupKind::Cold));
        assert_eq!(parse_group_kind(Some("cold")), Ok(GroupKind::Cold));
        assert_eq!(parse_group_kind(Some("prefix_suffix")), Ok(GroupKind::PrefixSuffix));
        for bad in ["", "Cold", "prefix-suffix", "none"] {
            let e = parse_group_kind(Some(bad)).expect_err("a bad value is an error, never cold");
            assert!(e.contains("engine.prefill_group_kind"), "{e}");
        }
        let ok = PsMemberChecks {
            plain_paged_kv: true,
            radix_enabled: true,
            session_pos_zero: true,
            text_only: true,
            dflash2_tap: false,
            spec_take_pending: false,
        };
        assert_eq!(ps_decline_reason(&ok), None);
        assert_eq!(ps_decline_reason(&PsMemberChecks { plain_paged_kv: false, ..ok }), Some("kv_backing"));
        assert_eq!(ps_decline_reason(&PsMemberChecks { radix_enabled: false, ..ok }), Some("radix_off"));
        assert_eq!(ps_decline_reason(&PsMemberChecks { session_pos_zero: false, ..ok }), Some("not_cold"));
        assert_eq!(ps_decline_reason(&PsMemberChecks { text_only: false, ..ok }), Some("images"));
        assert_eq!(ps_decline_reason(&PsMemberChecks { dflash2_tap: true, ..ok }), Some("dflash2"));
        // Positive control: reverting the spec_take_pending arm fails this row.
        assert_eq!(ps_decline_reason(&PsMemberChecks { spec_take_pending: true, ..ok }), Some("spec_take_pending"));
        // The existing order stays: dflash2 wins over spec_take_pending.
        assert_eq!(
            ps_decline_reason(&PsMemberChecks { dflash2_tap: true, spec_take_pending: true, ..ok }),
            Some("dflash2")
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_group_ps_deferred_readmit() {
        // The pool exhausts at member 4 with other work running: Deferred,
        // members 2-3 restored (locks 0, blocks 0), no forward.
        let mut h = PsHost::new(45);
        h.leader_publish();
        h.max_slots = 2;
        let before_res = h.reservations.len();
        assert_eq!(execute_prefill_group(&mut h, 3, &[2, 3, 4]), GroupOutcome::Deferred);
        assert_eq!((h.slots, h.blocks, h.locks), (0, 0, 0));
        assert!(h.forward_calls.is_empty() && h.failed.is_empty());
        // harvest completed the reservations of the members admitted before the
        // exhaustion; the held one still has its own
        assert!(h.reservations.len() < before_res && h.reservations.contains(&4));

        // Next tick, room again: the re-admit reaches the same prepared state,
        // completes, and the blocks equal one batch's worth.
        h.max_slots = 4;
        let out = execute_prefill_group(&mut h, 3, &[2, 3, 4]);
        assert!(matches!(out, GroupOutcome::Done { .. }));
        assert_eq!(h.forward_calls, vec![vec![2, 3, 4]]);
        assert_eq!((h.slots, h.locks), (3, 3));
        assert_eq!(h.blocks, 3 * h.need(2));
        assert_eq!(h.reservations.len(), 0);
        // every follower finishes: counters back to the pre-request level
        for m in [2, 3, 4] {
            h.release(m);
        }
        assert_eq!(h.counters(), (0, 0, 0, 0));
        h.assert_clean();
    }
}
