// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Independent GDN-eviction LRU chain (pool-redesign §2.1 / §5.3 / D-5).
//!
//! SGLang's `mamba_lru` equivalent: a doubly-linked LRU over exactly those
//! radix nodes that currently hold GDN snapshots (`gdn_slot_ids` non-empty).
//! GDN-pressure eviction pops the coldest from the head in **O(1)** instead of
//! the old full-tree O(N) `collect_evictable_leaves` scan.
//!
//! ## Lock architecture (design-code-deltas D-5)
//!
//! pool-redesign §2.1 sketches `prev/next` as fields *inside* `RadixNode`, but
//! §2.3 INV-ORDER mandates a single chain lock taken strictly AFTER the node
//! lock (never reverse). Storing links inside each node's `RwLock` would force
//! locking neighbour nodes to splice — an adjacent-node deadlock and an
//! INV-ORDER violation. So the entire list (prev/next/head/tail) lives behind
//! ONE `Mutex<MambaLruList>` on `RadixTree`. Nodes are identified by the
//! address of their `Arc<RwLock<RadixNode>>` allocation (`Arc::as_ptr as
//! usize`); the list holds `Weak` handles so a dropped node simply dangles and
//! is lazily reaped from the head (≤ `DANGLING_SCAN_CAP`).
//!
//! The node itself carries only `in_mamba_lru: bool` (behind its own
//! `RwLock`) for the INV-SYNC fast check `in_mamba_lru == (gdn_slot_ids
//! non-empty)` and the push-vs-move decision at mount points.
//!
//! Call order at every mount point (INV-ORDER, §2.3): hold the node write lock
//! → set `in_mamba_lru` → take this `Mutex` → O(1) splice → release both →
//! fire release hook. Strictly node→chain, never reverse.

use std::collections::HashMap;
use std::sync::{Arc, RwLock, Weak};

use crate::radix::{RadixNode, TokenId};

/// Cap on dangling (dropped-node) entries scanned per head-pop before giving
/// up — keeps the O(1) head pop from degrading into O(dangling). A background
/// sweep handles the tail (pool-redesign §5.5).
pub const DANGLING_SCAN_CAP: usize = 32;

/// Stable, never-reused identity for a radix node = its monotonic `node_uid`
/// (D-5 ABA fix, 2026-06-06). The previous `Arc::as_ptr`-address scheme
/// collided when a freed node's address was reused by a fresh `Arc` under
/// concurrent insert/evict (A-V8). `node_uid` is assigned once at creation
/// from a global monotonic counter and never recycled.
pub type NodeId = u64;

struct Link {
    /// Weak handle to the node — dangles (upgrade fails) once the node drops.
    node: Weak<RwLock<RadixNode>>,
    /// Full token path from root to this node. Needed at eviction time to
    /// drive the existing root-walking `strip_gdn_from_node` / `remove_leaf`
    /// (they take `full_path`). A node's full path is invariant across splits
    /// (splits insert ancestors but never change a node's root-to-node token
    /// sequence). Host RAM only; consistent with the existing
    /// `Candidate.path: Vec<TokenId>` clones on the old scan path.
    path: Vec<TokenId>,
    prev: Option<NodeId>,
    next: Option<NodeId>,
}

/// Doubly-linked LRU list. Head = coldest (evicted first), tail = hottest
/// (most-recently touched). All state behind the owning `Mutex`.
#[derive(Default)]
pub struct MambaLruList {
    links: HashMap<NodeId, Link>,
    head: Option<NodeId>,
    tail: Option<NodeId>,
}

impl MambaLruList {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of linked nodes (incl. not-yet-reaped danglers).
    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    /// True iff this node is currently in the chain.
    pub fn contains(&self, id: NodeId) -> bool {
        self.links.contains_key(&id)
    }

    /// Append a node at the tail (hottest). No-op if already present — callers
    /// must use `move_to_tail` for touch. The node's `in_mamba_lru` flag is
    /// set by the caller under the node write lock BEFORE this call. `id` is the
    /// node's monotonic `node_uid` (read by the caller under its node lock);
    /// `path` is the full root-to-node token sequence (for root-walking evict).
    pub fn push_tail(&mut self, id: NodeId, node: &Arc<RwLock<RadixNode>>, path: Vec<TokenId>) {
        if self.links.contains_key(&id) {
            return;
        }
        let old_tail = self.tail;
        self.links.insert(
            id,
            Link {
                node: Arc::downgrade(node),
                path,
                prev: old_tail,
                next: None,
            },
        );
        match old_tail {
            Some(t) => {
                if let Some(l) = self.links.get_mut(&t) {
                    l.next = Some(id);
                }
            }
            None => self.head = Some(id),
        }
        self.tail = Some(id);
    }

    /// Move an already-linked node to the tail (LRU touch on hit). If the node
    /// is not linked, this is a no-op (caller decides push vs move via the
    /// node's `in_mamba_lru` flag).
    pub fn move_to_tail(&mut self, id: NodeId) {
        if self.tail == Some(id) || !self.links.contains_key(&id) {
            return;
        }
        self.unlink_id(id);
        // Re-link at tail (entry still exists; just fix pointers).
        let old_tail = self.tail;
        if let Some(l) = self.links.get_mut(&id) {
            l.prev = old_tail;
            l.next = None;
        }
        match old_tail {
            Some(t) => {
                if let Some(l) = self.links.get_mut(&t) {
                    l.next = Some(id);
                }
            }
            None => self.head = Some(id),
        }
        self.tail = Some(id);
    }

    /// Detach a node from the chain entirely (on strip / remove / reclaim).
    /// Returns true if it was present. Caller clears `in_mamba_lru` under the
    /// node write lock.
    pub fn remove(&mut self, id: NodeId) -> bool {
        if !self.links.contains_key(&id) {
            return false;
        }
        self.unlink_id(id);
        self.links.remove(&id);
        true
    }

    /// Unlink `id` from its neighbours WITHOUT removing its map entry — used
    /// internally by `move_to_tail` (which re-links) and `remove` (which then
    /// drops the entry). Fixes head/tail if `id` was an end.
    fn unlink_id(&mut self, id: NodeId) {
        let (prev, next) = match self.links.get(&id) {
            Some(l) => (l.prev, l.next),
            None => return,
        };
        match prev {
            Some(p) => {
                if let Some(l) = self.links.get_mut(&p) {
                    l.next = next;
                }
            }
            None => self.head = next,
        }
        match next {
            Some(n) => {
                if let Some(l) = self.links.get_mut(&n) {
                    l.prev = prev;
                }
            }
            None => self.tail = prev,
        }
    }

    /// Peek up to `w` live nodes from the chain head, in head→tail order,
    /// WITHOUT removing them from the chain (same non-mutating contract as
    /// `peek_coldest_live`). Lazily reaps dangling entries along the way, up
    /// to the shared `DANGLING_SCAN_CAP` budget — dangling reaps do not count
    /// against the `w` live-node budget, but do count against the cap, and
    /// hitting the cap stops the whole walk (returning whatever was
    /// collected so far).
    ///
    /// Returned nodes are NOT yet removed from the chain — the caller
    /// inspects each one (lock_ref / pinned / anti-thrash) and then either
    /// `remove`s it (evicted) or `move_to_tail`s it (given another chance).
    pub fn peek_window_live(
        &mut self,
        w: usize,
    ) -> Vec<(NodeId, Arc<RwLock<RadixNode>>, Vec<TokenId>)> {
        let mut out = Vec::new();
        let mut scanned = 0usize;
        let mut cur = self.head;
        while out.len() < w {
            let Some(id) = cur else { break };
            let upgraded = self
                .links
                .get(&id)
                .and_then(|l| l.node.upgrade().map(|arc| (id, arc, l.path.clone())));
            match upgraded {
                Some(triple) => {
                    out.push(triple);
                    cur = self.links.get(&id).and_then(|l| l.next);
                }
                None => {
                    // Dangling — node was dropped. Reap and advance.
                    let next = self.links.get(&id).and_then(|l| l.next);
                    self.remove(id);
                    scanned += 1;
                    if scanned >= DANGLING_SCAN_CAP {
                        break;
                    }
                    cur = next;
                }
            }
        }
        out
    }

    /// Peek the coldest live node from the head, WITHOUT removing it from the
    /// chain (same non-mutating contract as `peek_window_live`), lazily
    /// discarding up to `DANGLING_SCAN_CAP` dropped (dangling) entries along
    /// the way. Returns the upgraded `Arc` of the coldest live node + its
    /// stored full path, or `None` if the chain is empty / only danglers
    /// remain within the scan budget.
    ///
    /// Implemented in terms of `peek_window_live(1)` so there's a single
    /// traversal implementation.
    pub fn peek_coldest_live(
        &mut self,
    ) -> Option<(NodeId, Arc<RwLock<RadixNode>>, Vec<TokenId>)> {
        self.peek_window_live(1).into_iter().next()
    }

    /// Background / test-time full sweep of dangling entries. Returns count
    /// reaped. Not on the hot path.
    pub fn sweep_dangling(&mut self) -> usize {
        let dead: Vec<NodeId> = self
            .links
            .iter()
            .filter(|(_, l)| l.node.upgrade().is_none())
            .map(|(id, _)| *id)
            .collect();
        let n = dead.len();
        for id in dead {
            self.remove(id);
        }
        n
    }

    /// Test-only: head→tail id order, skipping danglers. Used to assert chain
    /// ordering invariants.
    #[cfg(test)]
    pub fn live_order(&self) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut cur = self.head;
        while let Some(id) = cur {
            if let Some(l) = self.links.get(&id) {
                if l.node.upgrade().is_some() {
                    out.push(id);
                }
                cur = l.next;
            } else {
                break;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radix::RadixNode;

    fn mk_node() -> Arc<RwLock<RadixNode>> {
        Arc::new(RwLock::new(RadixNode::new_leaf_for_test()))
    }

    /// Read a node's monotonic uid (the chain identity) under a read lock.
    fn uid(n: &Arc<RwLock<RadixNode>>) -> NodeId {
        n.read().unwrap().node_uid
    }

    fn push(l: &mut MambaLruList, n: &Arc<RwLock<RadixNode>>) {
        l.push_tail(uid(n), n, vec![]);
    }

    #[test]
    fn push_and_order() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        let c = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        push(&mut l, &c);
        assert_eq!(l.live_order(), vec![uid(&a), uid(&b), uid(&c)]);
        assert_eq!(l.len(), 3);
    }

    #[test]
    fn push_tail_idempotent() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        push(&mut l, &a);
        push(&mut l, &a);
        assert_eq!(l.len(), 1);
    }

    #[test]
    fn move_to_tail_touches() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        let c = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        push(&mut l, &c);
        l.move_to_tail(uid(&a)); // a was head → now tail
        assert_eq!(l.live_order(), vec![uid(&b), uid(&c), uid(&a)]);
    }

    #[test]
    fn remove_fixes_ends() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        let c = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        push(&mut l, &c);
        l.remove(uid(&b)); // middle
        assert_eq!(l.live_order(), vec![uid(&a), uid(&c)]);
        l.remove(uid(&a)); // head
        assert_eq!(l.live_order(), vec![uid(&c)]);
        l.remove(uid(&c)); // tail → empty
        assert!(l.is_empty());
    }

    #[test]
    fn peek_coldest_is_head() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        let (id, coldest, _path) = l.peek_coldest_live().unwrap();
        assert_eq!(id, uid(&a));
        assert_eq!(uid(&coldest), uid(&a));
    }

    #[test]
    fn dangling_reaped_on_peek() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        drop(a); // a dangles
        let (id, coldest, _path) = l.peek_coldest_live().unwrap();
        assert_eq!(id, uid(&b)); // a reaped, b is coldest live
        assert_eq!(uid(&coldest), uid(&b));
        assert_eq!(l.len(), 1);
    }

    #[test]
    fn peek_window_w1_matches_peek_coldest_live() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        let (id_w, node_w, _path_w) = l.peek_window_live(1).into_iter().next().unwrap();
        let (id_c, node_c, _path_c) = l.peek_coldest_live().unwrap();
        assert_eq!(id_w, id_c);
        assert_eq!(uid(&node_w), uid(&node_c));
        assert_eq!(id_w, uid(&a));
    }

    #[test]
    fn peek_window_returns_head_order_up_to_w() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        let c = mk_node();
        let d = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        push(&mut l, &c);
        push(&mut l, &d);
        let ids: Vec<NodeId> = l.peek_window_live(3).iter().map(|(id, _, _)| *id).collect();
        assert_eq!(ids, vec![uid(&a), uid(&b), uid(&c)]);
        let all: Vec<NodeId> = l.peek_window_live(10).iter().map(|(id, _, _)| *id).collect();
        assert_eq!(all, vec![uid(&a), uid(&b), uid(&c), uid(&d)]);
    }

    #[test]
    fn peek_window_reaps_danglers_like_peek_coldest() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        drop(a); // a dangles
        let ids: Vec<NodeId> = l.peek_window_live(2).iter().map(|(id, _, _)| *id).collect();
        assert_eq!(ids, vec![uid(&b)]); // a reaped, only b remains live
        assert_eq!(l.len(), 1);
    }

    #[test]
    fn sweep_dangling_clears_dead() {
        let mut l = MambaLruList::new();
        let a = mk_node();
        let b = mk_node();
        let c = mk_node();
        push(&mut l, &a);
        push(&mut l, &b);
        push(&mut l, &c);
        drop(a);
        drop(c);
        assert_eq!(l.sweep_dangling(), 2);
        assert_eq!(l.live_order(), vec![uid(&b)]);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23b1_mamba_lru_contains() {
        let mut l = MambaLruList::new();
        let n = Arc::new(RwLock::new(RadixNode::new_leaf_for_test()));
        let id = n.read().unwrap().node_uid;
        assert!(!l.contains(id));
        l.push_tail(id, &n, vec![]);
        assert!(l.contains(id));
        assert!(l.remove(id));
        assert!(!l.contains(id));
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    fn wp28c_node() -> Arc<RwLock<RadixNode>> {
        Arc::new(RwLock::new(RadixNode::new_leaf_for_test()))
    }

    fn wp28c_uid(n: &Arc<RwLock<RadixNode>>) -> NodeId {
        n.read().unwrap().node_uid
    }

    fn wp28c_list(nodes: &[&Arc<RwLock<RadixNode>>]) -> MambaLruList {
        let mut l = MambaLruList::new();
        for n in nodes {
            l.push_tail(wp28c_uid(n), n, vec![]);
        }
        l
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_move_to_tail_tail_and_unknown_are_noops() {
        let a = wp28c_node();
        let b = wp28c_node();
        let mut l = wp28c_list(&[&a, &b]);
        let before = l.live_order();
        l.move_to_tail(wp28c_uid(&b)); // already the tail
        assert_eq!(l.live_order(), before);
        l.move_to_tail(u64::MAX); // not linked
        assert_eq!(l.live_order(), before);
        assert_eq!(l.len(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_move_to_tail_middle_relinks_both_neighbours() {
        let a = wp28c_node();
        let b = wp28c_node();
        let c = wp28c_node();
        let mut l = wp28c_list(&[&a, &b, &c]);
        l.move_to_tail(wp28c_uid(&b));
        assert_eq!(l.live_order(), vec![wp28c_uid(&a), wp28c_uid(&c), wp28c_uid(&b)]);
        l.move_to_tail(wp28c_uid(&a)); // head -> tail
        assert_eq!(l.live_order(), vec![wp28c_uid(&c), wp28c_uid(&b), wp28c_uid(&a)]);
        let (id, _, _) = l.peek_coldest_live().unwrap();
        assert_eq!(id, wp28c_uid(&c));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_unlink_id_unknown_leaves_chain_untouched() {
        let a = wp28c_node();
        let b = wp28c_node();
        let mut l = wp28c_list(&[&a, &b]);
        l.unlink_id(u64::MAX);
        assert_eq!(l.live_order(), vec![wp28c_uid(&a), wp28c_uid(&b)]);
        assert_eq!(l.head, Some(wp28c_uid(&a)));
        assert_eq!(l.tail, Some(wp28c_uid(&b)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_remove_unknown_false_and_tail_head_fix_ends() {
        let a = wp28c_node();
        let b = wp28c_node();
        let c = wp28c_node();
        let mut l = wp28c_list(&[&a, &b, &c]);
        assert!(!l.remove(u64::MAX));
        assert_eq!(l.len(), 3);
        assert!(l.remove(wp28c_uid(&c))); // tail: tail <- prev
        assert_eq!(l.tail, Some(wp28c_uid(&b)));
        assert!(l.remove(wp28c_uid(&a))); // head: head <- next
        assert_eq!(l.head, Some(wp28c_uid(&b)));
        assert!(l.remove(wp28c_uid(&b))); // last element
        assert_eq!(l.head, None);
        assert_eq!(l.tail, None);
        assert!(l.is_empty());
        l.push_tail(wp28c_uid(&a), &a, vec![]);
        assert_eq!(l.live_order(), vec![wp28c_uid(&a)]);
    }
}
