// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DropKV host logic (plan.md C-5, per-set revision "C-3/C-4/C-5 rev.").
//!
//! Pure CPU. One token set per (FA layer, KV head): `set = fa_rank * n_kv + g`. Every set has the
//! same size, so one `new_len` applies to all sets. Selection per set: MaxPool1D (kappa 11, stride
//! 1, padding 5, edge-clamped) over LOGICAL order, then protections (+inf), then top-`new_len`;
//! equal scores evict the lower logical index first. Holes below `new_len` are filled by moving
//! kept tokens that sit at physical index >= `new_len` (order-free, D-3).
//!
//! Selection is a local implementation with a deterministic tie-break.

use crate::cache::Session;

/// MaxPool1D kernel size (D-5 rev.).
pub const POOL_KAPPA: usize = 11;

#[derive(Debug, Clone)]
pub struct DropKvConfig {
    pub budget_ratio: f32,
    /// Protected recent window (logical tail), 8.
    pub window: usize,
    /// Lower bound of the budget, 64.
    pub min_keep: usize,
}

impl DropKvConfig {
    pub fn new(budget_ratio: f32) -> Self {
        Self { budget_ratio, window: 8, min_keep: 64 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct DropKvState {
    /// Per set (fa_rank * n_kv + g): physical slot -> logical token position.
    pub logical_pos: Vec<Vec<u32>>,
    /// Per set: MTP physical slot -> logical id for an offset-1 request (M-4a); the last slot is
    /// the pending newest id. Always a permutation of the set's kept ids; unused for offset 0.
    pub mtp_logical: Vec<Vec<u32>>,
    pub budget_tokens: Option<usize>,
    /// Radix-matched prefix (page-rounded, C-9): never evicted, never moved.
    pub protected_prefix: usize,
    pub rounds: u32,
    pub evicted_total: usize,
    pub steps_since_round: usize,
    pub evicted_any: bool,
    /// Logical position the next appended token receives (= tokens seen so far).
    pub next_logical: u32,
}

/// Result of one selection round. `moves[set]` holds `(src, dst)` physical token indices.
#[derive(Debug, Clone, PartialEq)]
pub struct EvictPlan {
    pub moves: Vec<Vec<(u32, u32)>>,
    /// Offset-1 MTP moves per set (M-4a): `(src, dst)` over MTP slots `[0, new_len - 1)`.
    pub mtp_moves: Vec<Vec<(u32, u32)>>,
    pub new_len: usize,
    pub evicted: usize,
    pub blocks_before: usize,
    pub blocks_after: usize,
}

/// B = max(min_keep, ceil(ratio x prompt_len)).
pub fn budget_tokens(cfg: &DropKvConfig, prompt_len: usize) -> usize {
    let b = (cfg.budget_ratio as f64 * prompt_len as f64).ceil() as usize;
    b.max(cfg.min_keep)
}

/// True when a prompt of this length will need eviction (radix publish is then skipped, D-4).
pub fn will_evict(cfg: &DropKvConfig, prompt_len: usize) -> bool {
    prompt_len > budget_tokens(cfg, prompt_len)
}

impl DropKvState {
    pub fn new(n_sets: usize, protected_prefix: usize) -> Self {
        Self { logical_pos: vec![Vec::new(); n_sets], mtp_logical: vec![Vec::new(); n_sets], protected_prefix, ..Self::default() }
    }

    /// Append identity-new logical positions so every set has `kv_len` entries. Newly appended
    /// physical slots (prefill rows, decode steps) hold the next logical positions in order.
    pub fn extend_to(&mut self, kv_len: usize) {
        let have = self.logical_pos.first().map_or(0, |v| v.len());
        for _ in have..kv_len {
            for set in self.logical_pos.iter_mut() {
                set.push(self.next_logical);
            }
            for set in self.mtp_logical.iter_mut() {
                set.push(self.next_logical);
            }
            self.next_logical += 1;
        }
    }
}

/// MaxPool1D with edge clamping: `out[i] = max(x[clamp(i-pad .. i+pad)])`, kernel `2*pad+1`.
pub fn maxpool1d_edge(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    (0..n)
        .map(|i| {
            let lo = i.saturating_sub(pad);
            let hi = (i + pad).min(n - 1);
            x[lo..=hi].iter().copied().fold(f32::NEG_INFINITY, f32::max)
        })
        .collect()
}

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// Selection + hole-fill plan. `scores[set][phys]` for `phys < kv_len`.
pub fn plan_eviction(
    scores: &[Vec<f32>],
    st: &DropKvState,
    kv_len: usize,
    budget: usize,
    window: usize,
    page_size: usize,
) -> EvictPlan {
    let n_sets = scores.len();
    let prefix = st.protected_prefix.min(kv_len);
    let win = window.min(kv_len);
    let protected_count = (prefix + win).min(kv_len);
    let new_len = if kv_len <= budget { kv_len } else { budget.max(protected_count).min(kv_len) };
    let blocks_before = ceil_div(kv_len, page_size);
    let blocks_after = ceil_div(new_len, page_size);
    if new_len >= kv_len {
        return EvictPlan {
            moves: vec![Vec::new(); n_sets],
            mtp_moves: vec![Vec::new(); n_sets],
            new_len: kv_len,
            evicted: 0,
            blocks_before,
            blocks_after: blocks_before,
        };
    }

    let mut moves_all = Vec::with_capacity(n_sets);
    let mut mtp_all = Vec::with_capacity(n_sets);
    let mut id_kept: Vec<bool> = vec![false; st.next_logical as usize];
    let mut order: Vec<u32> = Vec::with_capacity(kv_len);
    let mut ordered_scores: Vec<f32> = Vec::with_capacity(kv_len);
    let mut eff: Vec<f32> = vec![0.0; kv_len];
    let mut idx: Vec<u32> = Vec::with_capacity(kv_len);
    let mut kept = vec![false; kv_len];
    for (set, sc) in scores.iter().enumerate().take(n_sets) {
        assert_eq!(sc.len(), kv_len, "scores[{set}] length != kv_len");
        let lp = &st.logical_pos[set];
        assert_eq!(lp.len(), kv_len, "logical_pos[{set}] length != kv_len");
        let ml = &st.mtp_logical[set];
        assert_eq!(ml.len(), kv_len, "mtp_logical[{set}] length != kv_len");
        // Physical slots in logical order.
        order.clear();
        order.extend(0..kv_len as u32);
        if !lp.windows(2).all(|w| w[0] <= w[1]) {
            order.sort_unstable_by_key(|&p| lp[p as usize]);
        }
        ordered_scores.clear();
        ordered_scores.extend(order.iter().map(|&p| {
            let s = sc[p as usize];
            if s.is_nan() { f32::NEG_INFINITY } else { s }
        }));
        let pooled = maxpool1d_edge(&ordered_scores, POOL_KAPPA / 2);
        for (r, &p) in order.iter().enumerate() {
            eff[p as usize] = pooled[r];
        }
        // Protections: radix prefix (physical == logical, never moved) and the logical tail.
        for e in eff.iter_mut().take(prefix) {
            *e = f32::INFINITY;
        }
        for &p in order.iter().skip(kv_len - win) {
            eff[p as usize] = f32::INFINITY;
        }
        // Top new_len by (score desc, logical desc): equal score evicts the lower logical first.
        idx.clear();
        idx.extend(0..kv_len as u32);
        let cmp = |a: &u32, b: &u32| {
            eff[*b as usize]
                .total_cmp(&eff[*a as usize])
                .then(lp[*b as usize].cmp(&lp[*a as usize]))
        };
        idx.select_nth_unstable_by(new_len - 1, cmp);
        kept.iter_mut().for_each(|k| *k = false);
        for &p in &idx[..new_len] {
            kept[p as usize] = true;
        }
        let holes = (0..new_len).filter(|&p| !kept[p]);
        let srcs = (new_len..kv_len).filter(|&p| kept[p]);
        let moves: Vec<(u32, u32)> = srcs.zip(holes).map(|(s, d)| (s as u32, d as u32)).collect();
        debug_assert_eq!(moves.len(), (new_len..kv_len).filter(|&p| kept[p]).count());
        moves_all.push(moves);
        // M-4a offset-1 MTP layout: slot p is kept iff its logical id is a kept id of this set;
        // holes in [0, B), sources in [B, kv_len - 1) (the pending last slot excluded), B = new_len - 1.
        for p in (0..kv_len).filter(|&p| kept[p]) {
            id_kept[lp[p] as usize] = true;
        }
        let is_kept = |p: usize| id_kept[ml[p] as usize];
        let b = new_len.saturating_sub(1);
        let holes = (0..b).filter(|&p| !is_kept(p));
        let srcs = (b..kv_len - 1).filter(|&p| is_kept(p));
        let mtp: Vec<(u32, u32)> = srcs.zip(holes).map(|(s, d)| (s as u32, d as u32)).collect();
        // The newest id is in the protected tail when win > 0, so |holes| == |sources|.
        debug_assert!(win == 0 || is_kept(kv_len - 1));
        debug_assert!(win == 0 || mtp.len() == (b..kv_len - 1).filter(|&p| is_kept(p)).count());
        for &id in lp.iter() {
            id_kept[id as usize] = false;
        }
        mtp_all.push(mtp);
    }
    EvictPlan { moves: moves_all, mtp_moves: mtp_all, new_len, evicted: kv_len - new_len, blocks_before, blocks_after }
}

/// Commit a plan on host state after the device moves succeeded. Position bookkeeping (DA-1):
/// `pos` shrinks to the physical length, `mrope_position_delta` grows by the same amount so the
/// RoPE position `pos + mrope_position_delta` of the next token is unchanged.
pub fn apply_plan(st: &mut DropKvState, kv: &mut Session, plan: &EvictPlan) {
    for (set, moves) in plan.moves.iter().enumerate() {
        let lp = &mut st.logical_pos[set];
        for &(src, dst) in moves {
            lp[dst as usize] = lp[src as usize];
        }
        lp.truncate(plan.new_len);
        let ml = &mut st.mtp_logical[set];
        if plan.evicted > 0 {
            for &(src, dst) in &plan.mtp_moves[set] {
                ml[dst as usize] = ml[src as usize];
            }
            let newest = *ml.last().expect("mtp_logical non-empty");
            ml.truncate(plan.new_len - 1);
            ml.push(newest);
        } else {
            ml.truncate(plan.new_len);
        }
    }
    kv.pos -= plan.evicted;
    kv.mrope_position_delta += plan.evicted as i64;
    st.rounds += 1;
    st.evicted_total += plan.evicted;
    st.steps_since_round = 0;
    if plan.evicted > 0 {
        st.evicted_any = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::GdnGeometry;
    use crate::memory::BlockPool;
    use crate::LayerType;

    const PAGE: usize = 64;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / (1u64 << 24) as f32
    }

    fn rand_scores(n_sets: usize, n: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut s = seed;
        (0..n_sets).map(|_| (0..n).map(|_| lcg(&mut s)).collect()).collect()
    }

    fn state_for(n_sets: usize, kv_len: usize, prefix: usize) -> DropKvState {
        let mut st = DropKvState::new(n_sets, prefix);
        st.extend_to(kv_len);
        st
    }

    fn paged_kv(pos: usize, delta: i64) -> Session {
        let mut s = Session::new_paged(&[LayerType::FullAttention], 1, 8, 4096, GdnGeometry::NONE);
        s.pos = pos;
        s.mrope_position_delta = delta;
        s
    }

    /// Per-set invariants of a plan on the state it was computed from.
    fn check_plan(st: &DropKvState, plan: &EvictPlan, kv_len: usize, prefix: usize, window: usize) {
        for (set, moves) in plan.moves.iter().enumerate() {
            let mut seen_s = std::collections::HashSet::new();
            let mut seen_d = std::collections::HashSet::new();
            for &(s, d) in moves {
                assert!((s as usize) >= plan.new_len && (s as usize) < kv_len);
                assert!((d as usize) >= prefix && (d as usize) < plan.new_len);
                assert!(seen_s.insert(s) && seen_d.insert(d));
            }
            // Protected logicals survive (moved or in place).
            let lp = &st.logical_pos[set];
            let mut after = lp.clone();
            for &(s, d) in moves {
                after[d as usize] = after[s as usize];
            }
            after.truncate(plan.new_len);
            let after: std::collections::HashSet<u32> = after.into_iter().collect();
            let mut sorted: Vec<u32> = lp.clone();
            sorted.sort_unstable();
            for &l in sorted.iter().take(prefix) {
                assert!(after.contains(&l), "prefix token {l} lost in set {set}");
            }
            for &l in sorted.iter().skip(kv_len - window.min(kv_len)) {
                assert!(after.contains(&l), "window token {l} lost in set {set}");
            }
            assert_eq!(after.len(), plan.new_len);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plan_matrix() {
        for &kv_len in &[1000usize, 4096, 16384, 32000] {
            for &prefix in &[0usize, 128] {
                for &ratio in &[0.10f32, 0.25] {
                    let cfg = DropKvConfig::new(ratio);
                    let budget = budget_tokens(&cfg, kv_len);
                    let st = state_for(4, kv_len, prefix);
                    let scores = rand_scores(4, kv_len, kv_len as u64 + prefix as u64);
                    let plan = plan_eviction(&scores, &st, kv_len, budget, cfg.window, PAGE);
                    assert_eq!(plan.new_len, budget.max(prefix + cfg.window));
                    assert_eq!(plan.evicted, kv_len - plan.new_len);
                    assert_eq!(plan.blocks_before, kv_len.div_ceil(PAGE));
                    assert_eq!(plan.blocks_after, plan.new_len.div_ceil(PAGE));
                    check_plan(&st, &plan, kv_len, prefix, cfg.window);

                    // Charge == release on a real pool.
                    let mut pool = BlockPool::with_blocks(1184, 4194304, PAGE);
                    let ids = pool.alloc_n(plan.blocks_before).unwrap();
                    let free0 = pool.free_count();
                    for &id in &ids[plan.blocks_after..] {
                        pool.free(id).unwrap();
                    }
                    assert_eq!(pool.free_count(), free0 + (plan.blocks_before - plan.blocks_after));
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_plan_keeps_rope_position() {
        let kv_len = 1000;
        let cfg = DropKvConfig::new(0.25);
        let budget = budget_tokens(&cfg, kv_len);
        let mut st = state_for(3, kv_len, 0);
        let scores = rand_scores(3, kv_len, 7);
        let plan = plan_eviction(&scores, &st, kv_len, budget, cfg.window, PAGE);
        for delta in [0i64, 5, -3] {
            let mut sess = paged_kv(kv_len, delta);
            let before = sess.pos as i64 + sess.mrope_position_delta;
            let mut st2 = st.clone();
            apply_plan(&mut st2, &mut sess, &plan);
            assert_eq!(sess.pos as i64 + sess.mrope_position_delta, before);
            assert_eq!(sess.pos, plan.new_len);
            assert!(st2.logical_pos.iter().all(|v| v.len() == plan.new_len));
        }
        let mut sess = paged_kv(kv_len, 0);
        apply_plan(&mut st, &mut sess, &plan);
        assert_eq!((st.rounds, st.evicted_total, st.evicted_any), (1, plan.evicted, true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn protected_never_evicted() {
        let (kv_len, prefix, window, budget) = (1000usize, 128usize, 8usize, 250usize);
        let st = state_for(4, kv_len, prefix);
        // Adversarial: prefix and window tokens get the lowest scores.
        let mut scores = rand_scores(4, kv_len, 99);
        for s in scores.iter_mut() {
            for (i, v) in s.iter_mut().enumerate() {
                if i < prefix || i >= kv_len - window {
                    *v = -1.0;
                }
            }
        }
        let plan = plan_eviction(&scores, &st, kv_len, budget, window, PAGE);
        check_plan(&st, &plan, kv_len, prefix, window);
        for moves in &plan.moves {
            for &(s, d) in moves {
                assert!((s as usize) >= prefix && (d as usize) >= prefix);
            }
        }
        // Second round on a compacted, permuted state: logical window still protected.
        let mut st = st;
        let mut sess = paged_kv(kv_len, 0);
        apply_plan(&mut st, &mut sess, &plan);
        st.extend_to(plan.new_len + 8);
        let kv2 = plan.new_len + 8;
        let scores2: Vec<Vec<f32>> = (0..4)
            .map(|set| {
                (0..kv2)
                    .map(|p| if st.logical_pos[set][p] as usize >= 990 || p < prefix { -1.0 } else { 0.5 })
                    .collect()
            })
            .collect();
        let plan2 = plan_eviction(&scores2, &st, kv2, budget, window, PAGE);
        assert_eq!(plan2.evicted, 8);
        check_plan(&st, &plan2, kv2, prefix, window);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn order_free_attention_equivalence() {
        let (kv_len, d, budget, window) = (600usize, 8usize, 150usize, 8usize);
        let mut seed = 5u64;
        let k: Vec<Vec<f32>> = (0..kv_len).map(|_| (0..d).map(|_| lcg(&mut seed) - 0.5).collect()).collect();
        let v: Vec<Vec<f32>> = (0..kv_len).map(|_| (0..d).map(|_| lcg(&mut seed) - 0.5).collect()).collect();
        let q: Vec<f32> = (0..d).map(|_| lcg(&mut seed) - 0.5).collect();
        let st = state_for(1, kv_len, 0);
        let scores = rand_scores(1, kv_len, 3);
        let plan = plan_eviction(&scores, &st, kv_len, budget, window, PAGE);
        // Hole-filled physical layout.
        let mut pk = k.clone();
        let mut pv = v.clone();
        for &(s, dst) in &plan.moves[0] {
            pk[dst as usize] = pk[s as usize].clone();
            pv[dst as usize] = pv[s as usize].clone();
        }
        pk.truncate(plan.new_len);
        pv.truncate(plan.new_len);
        // Ordered kept set: logical order of the tokens that survive.
        let mut st2 = st.clone();
        let mut sess = paged_kv(kv_len, 0);
        apply_plan(&mut st2, &mut sess, &plan);
        let mut kept_logical = st2.logical_pos[0].clone();
        kept_logical.sort_unstable();
        let ok: Vec<&Vec<f32>> = kept_logical.iter().map(|&l| &k[l as usize]).collect();
        let ov: Vec<&Vec<f32>> = kept_logical.iter().map(|&l| &v[l as usize]).collect();
        let attend = |ks: Vec<&Vec<f32>>, vs: Vec<&Vec<f32>>| -> Vec<f32> {
            let logits: Vec<f32> =
                ks.iter().map(|kr| kr.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>()).collect();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let z: f32 = e.iter().sum();
            let mut out = vec![0.0f32; d];
            for (w, vr) in e.iter().zip(&vs) {
                for i in 0..d {
                    out[i] += w / z * vr[i];
                }
            }
            out
        };
        let a = attend(ok, ov);
        let b = attend(pk.iter().collect(), pv.iter().collect());
        let num: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
        let den: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(num / den <= 1e-5, "rel err {}", num / den);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn transition_table() {
        let sets = 4;
        // no-evict when kv_len <= budget
        let st = state_for(sets, 200, 0);
        let p = plan_eviction(&rand_scores(sets, 200, 1), &st, 200, 250, 8, PAGE);
        assert_eq!((p.new_len, p.evicted, p.blocks_after), (200, 0, p.blocks_before));
        assert!(p.moves.iter().all(|m| m.is_empty()));
        assert!(!will_evict(&DropKvConfig::new(0.25), 64));
        assert!(will_evict(&DropKvConfig::new(0.25), 1000));

        // prefill round
        let mut st = state_for(sets, 1000, 0);
        let mut sess = paged_kv(1000, 0);
        let p = plan_eviction(&rand_scores(sets, 1000, 2), &st, 1000, 250, 8, PAGE);
        assert_eq!((p.new_len, p.evicted), (250, 750));
        check_plan(&st, &p, 1000, 0, 8);
        apply_plan(&mut st, &mut sess, &p);

        // repeated round on the already-compacted state: nothing to do
        let p = plan_eviction(&rand_scores(sets, 250, 3), &st, 250, 250, 8, PAGE);
        assert_eq!((p.new_len, p.evicted), (250, 0));

        // decode round: 8 appended steps, evicts exactly 8
        st.extend_to(258);
        sess.pos += 8;
        let p = plan_eviction(&rand_scores(sets, 258, 4), &st, 258, 250, 8, PAGE);
        assert_eq!((p.new_len, p.evicted), (250, 8));
        check_plan(&st, &p, 258, 0, 8);
        apply_plan(&mut st, &mut sess, &p);
        assert_eq!(sess.pos, 250);
        assert_eq!(st.rounds, 2);
        // next-appended token gets a fresh logical position after every earlier one
        st.extend_to(251);
        assert_eq!(st.logical_pos[0][250], 1008);

        // protected prefix > budget: new_len = prefix + window
        let st = state_for(sets, 1000, 512);
        let p = plan_eviction(&rand_scores(sets, 1000, 5), &st, 1000, 250, 8, PAGE);
        assert_eq!((p.new_len, p.evicted), (520, 480));
        check_plan(&st, &p, 1000, 512, 8);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn maxpool_edge_clamp() {
        let naive = |x: &[f32], pad: usize| -> Vec<f32> {
            (0..x.len())
                .map(|i| {
                    (-(pad as i64)..=pad as i64)
                        .map(|o| x[(i as i64 + o).clamp(0, x.len() as i64 - 1) as usize])
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .collect()
        };
        for n in [1usize, 3, 5, 11, 40] {
            let x = rand_scores(1, n, n as u64).remove(0);
            assert_eq!(maxpool1d_edge(&x, 5), naive(&x, 5));
        }
        // Spike at index 0 reaches indices 0..=5 only (edge clamp adds nothing beyond it).
        let mut x = vec![0.0f32; 20];
        x[0] = 9.0;
        let y = maxpool1d_edge(&x, 5);
        assert!(y[..=5].iter().all(|&v| v == 9.0) && y[6..].iter().all(|&v| v == 0.0));

        // Pooling is applied per set before the protections: the neighbours of a spike are kept.
        let n = 100;
        let mut sc = vec![vec![0.0f32; n]; 1];
        sc[0][50] = 1.0;
        let st = state_for(1, n, 0);
        let plan = plan_eviction(&sc, &st, n, 11, 0, PAGE);
        let mut sess = paged_kv(n, 0);
        let mut st2 = st.clone();
        apply_plan(&mut st2, &mut sess, &plan);
        let mut kept = st2.logical_pos[0].clone();
        kept.sort_unstable();
        assert_eq!(kept, (45u32..=55).collect::<Vec<_>>());
    }
}
