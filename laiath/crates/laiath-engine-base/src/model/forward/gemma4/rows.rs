// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-only helpers of the batched Gemma 4 speculative paths (no SYCL calls):
//! the padded session-major row layout, the per-session device-array bundle
//! layout with its guards, and the per-call trace tag.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;

/// Session cap of the batched entries: the argmax session mask has 64 bits.
pub(crate) const G4_MAX_SESSIONS: usize = 64;

/// Session-major padded rows: session i owns rows `[i*mx, i*mx + m[i])` of
/// `t = n*mx`. A padding row (`j >= m[i]`) carries the last valid token of
/// session i at position `pos0[i] + j`; it is never written to KV, never
/// attended, and its results are dropped on host.
pub(crate) struct RaggedRows {
    pub(crate) n: usize,
    pub(crate) mx: usize,
    pub(crate) t: usize,
    pub(crate) m: Vec<usize>,
}

impl RaggedRows {
    pub(crate) fn new(m: &[usize]) -> Self {
        let n = m.len();
        let mx = m.iter().copied().max().unwrap_or(0);
        Self { n, mx, t: n * mx, m: m.to_vec() }
    }

    pub(crate) fn row(&self, i: usize, j: usize) -> usize {
        i * self.mx + j
    }

    #[allow(dead_code)]
    pub(crate) fn valid(&self, row: usize) -> bool {
        row < self.t && row % self.mx < self.m[row / self.mx]
    }

    /// Absolute position of every row, padding rows included.
    pub(crate) fn positions(&self, pos0: &[usize]) -> Vec<i32> {
        pos0.iter()
            .flat_map(|&p| (0..self.mx).map(move |j| (p + j) as i32))
            .collect()
    }

    /// Token of every row. Every session of `tps` holds at least one token.
    pub(crate) fn flat_tokens(&self, tps: &[Vec<u32>]) -> Vec<u32> {
        tps.iter()
            .flat_map(|t| (0..self.mx).map(move |j| t[j.min(t.len() - 1)]))
            .collect()
    }
}

/// Request guards of the batched verify, checked before anything is mutated.
/// A session with a single row cannot skip its seed K/V write: the row would
/// then write nothing.
pub(crate) fn g4_verify_guards(m: &[usize], skip_row0: &[bool]) -> Result<()> {
    let n = m.len();
    if n == 0 || n > G4_MAX_SESSIONS {
        anyhow::bail!("gemma4 batched verify: n={n} sessions, served range is 1..={G4_MAX_SESSIONS}");
    }
    if skip_row0.len() != n {
        anyhow::bail!("gemma4 batched verify: {} skip_row0 flags for n={n}", skip_row0.len());
    }
    for (s, (&rows, &skip)) in m.iter().zip(skip_row0).enumerate() {
        if rows == 0 {
            anyhow::bail!("gemma4 batched verify: session {s} has no token");
        }
        if rows == 1 && skip {
            anyhow::bail!("gemma4 batched verify: session {s} has M=1 and asks to skip the row-0 K/V write");
        }
    }
    Ok(())
}

/// One session's entry of the per-session device arrays. `pools` holds, per
/// attention rank, the device addresses `[k_pool, v_pool, block_table]`.
pub(crate) struct G4SessRow {
    pub(crate) pools: Vec<[u64; 3]>,
    /// Absolute position of row 0.
    pub(crate) pos0: usize,
    /// Row-0 attend length.
    pub(crate) kv_len0: usize,
    pub(crate) m_valid: usize,
    pub(crate) skip_row0: bool,
    /// Block-table capacity in pages.
    pub(crate) nblk: usize,
}

/// Offsets (in u64 words) of the packed bundle: per rank `k_pool[n]`,
/// `v_pool[n]`, `bt[n]`, then `pos0[n]`, `kv_len0[n]`, `m_valid[n]`,
/// `skip_row0[n]`, `nblk[n]`.
#[derive(Clone, Copy)]
pub(crate) struct G4SessLayout {
    pub(crate) n: usize,
    pub(crate) ranks: usize,
}

impl G4SessLayout {
    pub(crate) fn k_pool(&self, rank: usize) -> usize { 3 * self.n * rank }
    pub(crate) fn v_pool(&self, rank: usize) -> usize { self.k_pool(rank) + self.n }
    pub(crate) fn bt(&self, rank: usize) -> usize { self.k_pool(rank) + 2 * self.n }
    pub(crate) fn pos0(&self) -> usize { 3 * self.n * self.ranks }
    pub(crate) fn kv_len0(&self) -> usize { self.pos0() + self.n }
    pub(crate) fn m_valid(&self) -> usize { self.pos0() + 2 * self.n }
    pub(crate) fn skip_row0(&self) -> usize { self.pos0() + 3 * self.n }
    pub(crate) fn nblk(&self) -> usize { self.pos0() + 4 * self.n }
    pub(crate) fn words(&self) -> usize { self.pos0() + 5 * self.n }
}

/// The packed bundle plus `max_end = max_s(kv_len0[s] + m_valid[s] - 1)`.
pub(crate) struct G4SessPacked {
    pub(crate) layout: G4SessLayout,
    pub(crate) words: Vec<u64>,
    pub(crate) max_end: usize,
}

pub(crate) fn g4_sess_pack(sessions: &[G4SessRow], page_size: usize) -> Result<G4SessPacked> {
    let n = sessions.len();
    if n == 0 || n > G4_MAX_SESSIONS {
        anyhow::bail!("gemma4 session bundle: n={n} sessions, served range is 1..={G4_MAX_SESSIONS}");
    }
    if page_size == 0 || page_size % 16 != 0 {
        anyhow::bail!("gemma4 session bundle: page_size {page_size} is not a multiple of 16");
    }
    let ranks = sessions[0].pools.len();
    if ranks == 0 {
        anyhow::bail!("gemma4 session bundle: no attention rank");
    }
    let layout = G4SessLayout { n, ranks };
    let mut words = vec![0u64; layout.words()];
    let mut max_end = 0;
    for (s, row) in sessions.iter().enumerate() {
        if row.pools.len() != ranks {
            anyhow::bail!("gemma4 session bundle: session {s} has {} ranks, session 0 has {ranks}", row.pools.len());
        }
        if row.m_valid == 0 || row.kv_len0 == 0 {
            anyhow::bail!("gemma4 session bundle: session {s} has m_valid={} kv_len0={}", row.m_valid, row.kv_len0);
        }
        if row.kv_len0 + row.m_valid > row.nblk * page_size {
            anyhow::bail!(
                "gemma4 session bundle: session {s} needs {} + {} positions, block table holds {} pages of {page_size}",
                row.kv_len0, row.m_valid, row.nblk
            );
        }
        for (rank, p) in row.pools.iter().enumerate() {
            words[layout.k_pool(rank) + s] = p[0];
            words[layout.v_pool(rank) + s] = p[1];
            words[layout.bt(rank) + s] = p[2];
        }
        words[layout.pos0() + s] = row.pos0 as u64;
        words[layout.kv_len0() + s] = row.kv_len0 as u64;
        words[layout.m_valid() + s] = row.m_valid as u64;
        words[layout.skip_row0() + s] = row.skip_row0 as u64;
        words[layout.nblk() + s] = row.nblk as u64;
        max_end = max_end.max(row.kv_len0 + row.m_valid - 1);
    }
    Ok(G4SessPacked { layout, words, max_end })
}

static G4_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Trace tag of one batched call: `g4_<kind>|<name>=<v>|...|c=<seq>`, `seq`
/// unique per call in the process. Empty when tracing is off (the unit tests
/// format regardless).
pub(crate) fn g4_call_tag(kind: &str, fields: &[(&str, usize)]) -> String {
    let seq = G4_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    if !(cfg!(test) || laiath_kernels::trace::enabled()) {
        return String::new();
    }
    let mut tag = format!("g4_{kind}");
    for (name, value) in fields {
        tag.push_str(&format!("|{name}={value}"));
    }
    tag.push_str(&format!("|c={seq}"));
    tag
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ragged_rows_pad_with_last_valid_token() {
        let rows = RaggedRows::new(&[1, 2, 3, 3]);
        assert_eq!((rows.n, rows.mx, rows.t), (4, 3, 12));
        let valid: Vec<usize> = (0..rows.t).filter(|&r| rows.valid(r)).collect();
        assert_eq!(valid, vec![0, 3, 4, 6, 7, 8, 9, 10, 11]);
        assert_eq!(rows.row(2, 1), 7);
        assert_eq!(
            rows.positions(&[10, 20, 30, 40]),
            vec![10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42]
        );
        let tps = vec![vec![1], vec![2, 3], vec![4, 5, 6], vec![7, 8, 9]];
        assert_eq!(rows.flat_tokens(&tps), vec![1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ragged_rows_uniform_m_has_no_padding() {
        let rows = RaggedRows::new(&[2, 2]);
        assert_eq!((rows.mx, rows.t), (2, 4));
        assert!((0..rows.t).all(|r| rows.valid(r)));
        assert_eq!(rows.flat_tokens(&[vec![1, 2], vec![3, 4]]), vec![1, 2, 3, 4]);
    }

    fn sess(ranks: usize, s: u64, kv_len0: usize, m_valid: usize, nblk: usize) -> G4SessRow {
        G4SessRow {
            pools: (0..ranks as u64).map(|r| [1000 * s + 3 * r, 1000 * s + 3 * r + 1, 1000 * s + 3 * r + 2]).collect(),
            pos0: kv_len0 - 1,
            kv_len0,
            m_valid,
            skip_row0: s % 2 == 1,
            nblk,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_sess_bundle_layout_offsets() {
        for n in [1usize, 4] {
            for ranks in [5usize, 25] {
                let sessions: Vec<G4SessRow> =
                    (0..n).map(|s| sess(ranks, s as u64, 10 + s, 1 + s % 3, 8)).collect();
                let p = g4_sess_pack(&sessions, 64).unwrap();
                assert_eq!(p.words.len(), 3 * n * ranks + 5 * n);
                for s in 0..n {
                    for r in 0..ranks {
                        let base = 1000 * s as u64 + 3 * r as u64;
                        assert_eq!(p.words[p.layout.k_pool(r) + s], base);
                        assert_eq!(p.words[p.layout.v_pool(r) + s], base + 1);
                        assert_eq!(p.words[p.layout.bt(r) + s], base + 2);
                    }
                    assert_eq!(p.words[p.layout.pos0() + s], 9 + s as u64);
                    assert_eq!(p.words[p.layout.kv_len0() + s], 10 + s as u64);
                    assert_eq!(p.words[p.layout.m_valid() + s], 1 + s as u64 % 3);
                    assert_eq!(p.words[p.layout.skip_row0() + s], s as u64 % 2);
                    assert_eq!(p.words[p.layout.nblk() + s], 8);
                }
                let max_end = (0..n).map(|s| 10 + s + 1 + s % 3 - 1).max().unwrap();
                assert_eq!(p.max_end, max_end);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_sess_bundle_layout_guards() {
        assert!(g4_sess_pack(&[sess(5, 0, 126, 2, 2)], 64).is_ok());
        assert!(g4_sess_pack(&[sess(5, 0, 127, 2, 2)], 64).is_err());
        let many: Vec<G4SessRow> = (0..65).map(|s| sess(5, s, 10, 1, 8)).collect();
        assert!(g4_sess_pack(&many, 64).is_err());
        assert!(g4_verify_guards(&[2; 65], &[false; 65]).is_err());
        assert!(g4_verify_guards(&[], &[]).is_err());
        assert!(g4_verify_guards(&[1, 3], &[true, false]).is_err());
        assert!(g4_verify_guards(&[1, 3], &[false, true]).is_ok());
    }
}

#[cfg(test)]
mod g4_call_tag_tests {
    use super::g4_call_tag;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn g4_call_tag_orders_fields_and_advances_seq() {
        let split = |tag: String| -> (String, u64) {
            let (head, seq) = tag.rsplit_once("|c=").expect("c= field");
            (head.to_string(), seq.parse().expect("seq number"))
        };
        let (a, ca) = split(g4_call_tag("verify", &[("b", 3), ("m", 2)]));
        let (b, cb) = split(g4_call_tag("draft", &[("b", 1), ("k", 0)]));
        assert_eq!(a, "g4_verify|b=3|m=2");
        assert_eq!(b, "g4_draft|b=1|k=0");
        assert!(cb > ca);
    }
}
