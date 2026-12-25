// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DropKV eviction round (plan.md C-7 / C-8 / "C-3/C-4 landed").
//!
//! Flow of `dropkv_round`: (a) buffers + window check; (b) per FA rank KD1 scores -> D2H;
//! (c) `plan_eviction` over the per-set score vectors; (d) `kd2_triples` per rank (all validated
//! before the first H2D); (e) inside the `commit_after_device` closure: per rank H2D triples ->
//! KD2, then one `gpu.sync()` (latches a device fault) checked with `gpu.has_fault()`; (f) on Ok re-upload the device block-table mirrors,
//! reset the ring, print `DROPKV_EVICT`.
//!
//! The host-only parts (`kd2_triples`, `release_tail_blocks`, `commit_after_device`) are not
//! sycl-gated so they are unit-tested on any host.

use std::collections::HashSet;
use std::sync::Mutex;

use anyhow::Result;
use laiath_cache::cache::{KVCacheCoordinator, Session};
use laiath_cache::dropkv::{apply_plan, DropKvState, EvictPlan};
use laiath_cache::memory::BlockId;

/// Which engine phase triggered the round (`DROPKV_EVICT phase=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropKvPhase {
    Prefill,
    Decode,
}

impl DropKvPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            DropKvPhase::Prefill => "prefill",
            DropKvPhase::Decode => "decode",
        }
    }
}

/// Flatten the per-set moves of FA rank `rank` into the KD2 `[n, 3]` i32 `(kv_head, src, dst)`
/// list. Err unless every `src < kv_len`, `src >= plan.new_len > dst` and src / dst are each
/// distinct within a kv head (KD2 would skip a violating entry silently).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn kd2_triples(plan: &EvictPlan, rank: usize, n_kv: usize, kv_len: usize) -> Result<Vec<i32>> {
    if plan.moves.len() < (rank + 1) * n_kv {
        anyhow::bail!(
            "dropkv_round: kd2_triples rank={rank} needs sets {}..{} but plan has {}",
            rank * n_kv, (rank + 1) * n_kv, plan.moves.len()
        );
    }
    let mut out = Vec::new();
    for g in 0..n_kv {
        let mut seen_s = HashSet::new();
        let mut seen_d = HashSet::new();
        for &(src, dst) in &plan.moves[rank * n_kv + g] {
            let (s, d) = (src as usize, dst as usize);
            if s >= kv_len || s < plan.new_len || d >= plan.new_len {
                anyhow::bail!(
                    "dropkv_round: kd2_triples rank={rank} kv_head={g} invalid move src={s} dst={d} new_len={} kv_len={kv_len}",
                    plan.new_len
                );
            }
            if !seen_s.insert(src) || !seen_d.insert(dst) {
                anyhow::bail!("dropkv_round: kd2_triples rank={rank} kv_head={g} duplicate src={s} or dst={d}");
            }
            out.extend_from_slice(&[g as i32, src as i32, dst as i32]);
        }
    }
    Ok(out)
}

/// The FA rank whose per-head selection the MTP head follows: the last FA layer (M-D4).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn mtp_follow_rank(n_fa: usize) -> usize {
    n_fa - 1
}

/// M-D4 / M-4: MTP moves of one head (set). MTP rows exist for slots `[0, mtp_len)`,
/// `o = kv_len - mtp_len` in {0, 1}. o = 0: the FA set's moves. o = 1: the newest slot
/// `kv_len - 1` must be kept, then `plan.mtp_moves[set]` (selection by logical id, M-4a).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn mtp_moves(plan: &EvictPlan, set: usize, kv_len: usize, mtp_len: usize) -> Result<Vec<(u32, u32)>> {
    if mtp_len > kv_len || kv_len - mtp_len > 1 {
        anyhow::bail!("mtp_moves: offset kv_len={kv_len} - mtp_len={mtp_len} must be 0 or 1");
    }
    let o = kv_len - mtp_len;
    if plan.new_len > kv_len || plan.new_len < o {
        anyhow::bail!("mtp_moves: invalid new_len={} kv_len={kv_len} offset={o}", plan.new_len);
    }
    if set >= plan.moves.len() {
        anyhow::bail!("mtp_moves: set {set} >= plan sets {}", plan.moves.len());
    }
    if o == 0 {
        return Ok(plan.moves[set].clone());
    }
    let newest = kv_len - 1;
    let kept = if newest < plan.new_len {
        !plan.moves[set].iter().any(|&(_, d)| d as usize == newest)
    } else {
        plan.moves[set].iter().any(|&(s, _)| s as usize == newest)
    };
    if !kept {
        anyhow::bail!("mtp_moves: offset 1 but newest slot {newest} is not kept");
    }
    if set >= plan.mtp_moves.len() {
        anyhow::bail!("mtp_moves: set {set} >= plan mtp sets {}", plan.mtp_moves.len());
    }
    Ok(plan.mtp_moves[set].clone())
}

/// KD2 `[n, 3]` triples for the MTP pool (per head g from FA set `rank * n_kv + g`). Err unless
/// every `src < mtp_len`, `src >= new_m > dst` and src / dst are distinct within a head.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn mtp_kd2_triples(
    plan: &EvictPlan,
    rank: usize,
    n_kv: usize,
    kv_len: usize,
    mtp_len: usize,
) -> Result<Vec<i32>> {
    if plan.moves.len() < (rank + 1) * n_kv {
        anyhow::bail!(
            "dropkv_round: mtp_kd2_triples rank={rank} needs sets {}..{} but plan has {}",
            rank * n_kv, (rank + 1) * n_kv, plan.moves.len()
        );
    }
    let mut out = Vec::new();
    for g in 0..n_kv {
        let mv = mtp_moves(plan, rank * n_kv + g, kv_len, mtp_len)?;
        let new_m = plan.new_len - (kv_len - mtp_len);
        let mut seen_s = HashSet::new();
        let mut seen_d = HashSet::new();
        for &(src, dst) in &mv {
            let (s, d) = (src as usize, dst as usize);
            if s >= mtp_len || s < new_m || d >= new_m {
                anyhow::bail!("dropkv_round: mtp_kd2_triples kv_head={g} invalid move src={s} dst={d} new_m={new_m} mtp_len={mtp_len}");
            }
            if !seen_s.insert(src) || !seen_d.insert(dst) {
                anyhow::bail!("dropkv_round: mtp_kd2_triples kv_head={g} duplicate src={s} or dst={d}");
            }
            out.extend_from_slice(&[g as i32, src as i32, dst as i32]);
        }
    }
    Ok(out)
}

/// M-5: MTP bookkeeping after an Ok round. The offset `session_pos_before - kv_pos` must be 0
/// or 1 and stays the same; `kv_pos + mrope_delta` (the next RoPE position) is unchanged.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn mtp_after_round(
    kv_pos: usize,
    session_pos_before: usize,
    mrope_delta: i64,
    evicted: usize,
) -> Result<(usize, i64)> {
    if kv_pos > session_pos_before || session_pos_before - kv_pos > 1 {
        anyhow::bail!("mtp_after_round: offset session_pos={session_pos_before} - kv_pos={kv_pos} must be 0 or 1");
    }
    if evicted > kv_pos {
        anyhow::bail!("mtp_after_round: evicted {evicted} > kv_pos {kv_pos}");
    }
    Ok((kv_pos - evicted, mrope_delta + evicted as i64))
}

/// F-5: element offset of session `session`'s `m` rows in the batched verify's `[M_total, row_elems]`
/// f32 buffers (`buf.fa_q` / `buf.fa_out`); equals the SDP's `i * m * n_heads * head_dim`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn dropkv_tap_elem_offset(session: usize, m: usize, row_elems: usize) -> usize {
    session * m * row_elems
}

fn check_table_lens(fa_tables: &[Vec<i32>], mtp_table: &Option<&mut Vec<i32>>, blocks_after: usize) -> Result<()> {
    for (rank, t) in fa_tables.iter().enumerate() {
        if t.len() < blocks_after {
            anyhow::bail!("dropkv_round: rank {rank} block table len {} < blocks_after {blocks_after}", t.len());
        }
    }
    if let Some(m) = mtp_table {
        if m.len() < blocks_after {
            anyhow::bail!("dropkv_round: mtp block table len {} < blocks_after {blocks_after}", m.len());
        }
    }
    Ok(())
}

/// C-8: truncate every FA rank table (and the MTP table when Some, it mirrors fa0) to
/// `blocks_after` and return each distinct tail block id to the pool once. `BlockPool::free`
/// errors (e.g. DoubleFree) are propagated. The caller must not hold `coord` (RT-07).
pub fn release_tail_blocks(
    fa_tables: &mut [Vec<i32>],
    mtp_table: Option<&mut Vec<i32>>,
    coord: &Mutex<KVCacheCoordinator>,
    blocks_after: usize,
) -> Result<Vec<BlockId>> {
    check_table_lens(fa_tables, &mtp_table, blocks_after)?;
    let mut seen = HashSet::new();
    let mut tail: Vec<BlockId> = Vec::new();
    for t in fa_tables.iter_mut() {
        for &id in &t[blocks_after..] {
            if seen.insert(id) {
                tail.push(id as BlockId);
            }
        }
        t.truncate(blocks_after);
    }
    if let Some(m) = mtp_table {
        m.truncate(blocks_after);
    }
    let mut guard = coord.lock().map_err(|_| anyhow::anyhow!("dropkv_round: coord mutex poisoned"))?;
    let mut first_err: Option<anyhow::Error> = None;
    for &id in &tail {
        if let Err(e) = guard.pool_mut().free(id) {
            if first_err.is_none() {
                first_err = Some(anyhow::Error::new(e).context(format!("dropkv_round: free tail block {id}")));
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(tail),
    }
}

/// C-7 commit: run `device_moves` (KD2 on every rank + the checked sync) first; its Err returns
/// with `session`, `st`, the tables and the pool untouched. On Ok apply the plan to the host
/// state and release the tail blocks.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn commit_after_device<F: FnOnce() -> Result<()>>(
    device_moves: F,
    session: &mut Session,
    st: &mut DropKvState,
    fa_tables: &mut [Vec<i32>],
    mtp_table: Option<&mut Vec<i32>>,
    coord: &Mutex<KVCacheCoordinator>,
    plan: &EvictPlan,
) -> Result<Vec<BlockId>> {
    check_table_lens(fa_tables, &mtp_table, plan.blocks_after)?;
    device_moves()?;
    apply_plan(st, session, plan);
    release_tail_blocks(fa_tables, mtp_table, coord, plan.blocks_after)
}

/// Min over sets of the set's newest (max) logical id; `None` when there is no non-empty set or
/// any set is empty. Every set keeps the newest id, so this equals `next_logical - 1` after a
/// round (printed in `DROPKV_ROUND kept_newest_min=`).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn kept_newest_min(logical_pos: &[Vec<u32>]) -> Option<u32> {
    let mut min: Option<u32> = None;
    for set in logical_pos {
        let newest = *set.iter().max()?;
        min = Some(min.map_or(newest, |m| m.min(newest)));
    }
    min
}

#[cfg(feature = "sycl")]
pub fn dropkv_round(
    weights: &crate::model::weights::ModelWeights,
    session: &mut Session,
    gc: &mut crate::model::session_cache::GpuSessionCache,
    st: &mut DropKvState,
    cfg: &laiath_cache::dropkv::DropKvConfig,
    phase: DropKvPhase,
    req: &str,
    mtp_kv_pos: Option<usize>,
    gpu: &laiath_kernels::gpu::GpuDevice,
) -> Result<Option<EvictPlan>> {
    use crate::model::session_cache::{DropKvRing, DropKvRoundBufs};
    use laiath_kernels::elementwise_q4_0::{laiath_dropkv_score_paged_bf16, laiath_kv_move_tokens_paged_bf16};
    use laiath_kernels::gpu::laiath_gpu_memcpy_d2d;
    use std::time::Instant;

    let Some(budget) = st.budget_tokens else { return Ok(None) };
    let kv_len = session.pos;
    if kv_len <= budget {
        return Ok(None);
    }
    let n_heads = weights.config.n_heads;
    let n_kv = weights.config.n_kv_heads;
    let head_dim = weights.config.head_dim;
    let page_size = gc.page_size;
    if page_size == 0 {
        anyhow::bail!("dropkv_round: paged KV is required (page_size == 0)");
    }
    let n_fa = gc.fa_block_tables.as_ref().map_or(0, |t| t.len());
    if n_fa == 0 || gc.fa_block_tables_dev.as_ref().map_or(0, |t| t.len()) != n_fa {
        anyhow::bail!("dropkv_round: no FA block tables (n_fa={n_fa})");
    }
    for r in 0..n_fa {
        if gc.is_swa_rank(r) {
            anyhow::bail!("dropkv_round: SWA rank {r} is not supported");
        }
    }
    let backing = gc.fa_backing.clone().ok_or_else(|| anyhow::anyhow!("dropkv_round: fa_backing missing"))?;
    if st.logical_pos.len() != n_fa * n_kv {
        anyhow::bail!("dropkv_round: logical_pos sets {} != {}", st.logical_pos.len(), n_fa * n_kv);
    }
    // MTP target (KD-M REUSE): Err before any device call when the pool or its table is absent.
    let mtp_target: Option<(usize, *mut u16, *mut u16, i32, *const i32)> = match mtp_kv_pos {
        Some(mp) => {
            let mb = gc.mtp_backing.as_ref().ok_or_else(|| anyhow::anyhow!("dropkv_round: mtp_backing missing"))?;
            let dev = gc.mtp_block_table_dev.as_ref()
                .ok_or_else(|| anyhow::anyhow!("dropkv_round: mtp block table is None while an MTP target is given"))?;
            Some((mp, mb.k_mut_ptr(0), mb.v_mut_ptr(0), mb.blocks_for(0) as i32, dev.as_ptr()))
        }
        None => None,
    };
    st.extend_to(kv_len);

    // (a) buffers + window check.
    let cap = session.max_context;
    if kv_len > cap {
        anyhow::bail!("dropkv_round: kv_len {kv_len} > session max_context {cap}");
    }
    if gc.dropkv_bufs.is_none() {
        gc.dropkv_bufs = Some(DropKvRoundBufs::new(gpu, cap, n_kv, n_heads, head_dim)?);
    }
    let w = {
        let ring = gc.dropkv_ring.as_ref().ok_or_else(|| anyhow::anyhow!("dropkv_round: dropkv_ring not enabled"))?;
        let w = ring.len(0);
        for r in 0..n_fa {
            if ring.len(r) != w {
                anyhow::bail!("dropkv_round: ring len mismatch rank {r}: {} vs {w}", ring.len(r));
            }
        }
        w
    };
    if w == 0 || w > kv_len {
        anyhow::bail!("dropkv_round: invalid window w={w} kv_len={kv_len}");
    }
    let row = n_heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    // (b) per rank: stage -> KD1 -> D2H.
    let t_score = Instant::now();
    let mut sets: Vec<Vec<f32>> = Vec::with_capacity(n_fa * n_kv);
    let mut host = vec![0f32; n_kv * kv_len];
    for rank in 0..n_fa {
        let ring = gc.dropkv_ring.as_ref().unwrap();
        let bufs = gc.dropkv_bufs.as_ref().unwrap();
        let s0 = ring.chrono_slot(rank, 0);
        let (q_ptr, a_ptr) = if s0 == 0 {
            (ring.q_buf(rank).as_ptr(), ring.a_buf(rank).as_ptr())
        } else {
            let first = DropKvRing::WINDOW - s0;
            if w < first {
                anyhow::bail!("dropkv_round: staging rank {rank} w={w} < first segment {first}");
            }
            let second = w - first;
            for (src, dst) in [(ring.q_buf(rank), &bufs.q_stage), (ring.a_buf(rank), &bufs.a_stage)] {
                let rc = unsafe {
                    let a = laiath_gpu_memcpy_d2d(
                        dst.as_mut_ptr() as *mut u8, src.as_ptr().add(s0 * row) as *const u8, (first * row * 4) as i64);
                    if a != 0 { a } else if second > 0 {
                        laiath_gpu_memcpy_d2d(
                            dst.as_mut_ptr().add(first * row) as *mut u8, src.as_ptr() as *const u8, (second * row * 4) as i64)
                    } else { 0 }
                };
                if rc != 0 {
                    gpu.sync();
                    anyhow::bail!("dropkv_round: window staging failed rank={rank} rc={rc}");
                }
            }
            (bufs.q_stage.as_ptr(), bufs.a_stage.as_ptr())
        };
        let rc = unsafe {
            laiath_dropkv_score_paged_bf16(
                q_ptr, a_ptr,
                backing.k_ptr(rank), backing.v_ptr(rank),
                gc.fa_block_tables_dev.as_ref().unwrap()[rank].as_ptr(),
                page_size as i32, backing.blocks_for(rank) as i32, kv_len as i32, w as i32,
                n_heads as i32, n_kv as i32, head_dim as i32, scale,
                bufs.scores.as_mut_ptr(), bufs.scratch.as_mut_ptr(),
            )
        };
        if rc < 0 {
            gpu.sync();
            anyhow::bail!("dropkv_round: KD1 score failed rank={rank} rc={rc}");
        }
        bufs.scores.copy_to_host(&mut host).map_err(|e| {
            gpu.sync();
            anyhow::anyhow!("dropkv_round: scores D2H failed rank={rank}: {e}")
        })?;
        for g in 0..n_kv {
            sets.push(host[g * kv_len..(g + 1) * kv_len].to_vec());
        }
    }
    let score_ms = t_score.elapsed().as_secs_f64() * 1e3;

    // (c) select.
    let plan = laiath_cache::dropkv::plan_eviction(&sets, st, kv_len, budget, cfg.window, page_size);
    if plan.evicted == 0 {
        return Ok(None);
    }

    // (d) triples for every rank, validated before the first H2D.
    let triples: Vec<Vec<i32>> = (0..n_fa)
        .map(|r| kd2_triples(&plan, r, n_kv, kv_len))
        .collect::<Result<_>>()?;
    let mtp_triples: Option<Vec<i32>> = match mtp_target {
        Some((mp, ..)) => Some(mtp_kd2_triples(&plan, mtp_follow_rank(n_fa), n_kv, kv_len, mp)?),
        None => None,
    };

    // (e) device moves inside the commit closure.
    let t_move = Instant::now();
    let kv_before = kv_len;
    let delta_before = session.mrope_position_delta;
    let protected_prefix = st.protected_prefix;
    let coord = gc.coord.clone().ok_or_else(|| anyhow::anyhow!("dropkv_round: coord missing"))?;
    let bt_ptrs: Vec<*const i32> = gc.fa_block_tables_dev.as_ref().unwrap().iter().map(|b| b.as_ptr()).collect();
    let k_ptrs: Vec<*mut u16> = (0..n_fa).map(|r| backing.k_mut_ptr(r)).collect();
    let v_ptrs: Vec<*mut u16> = (0..n_fa).map(|r| backing.v_mut_ptr(r)).collect();
    let totals: Vec<i32> = (0..n_fa).map(|r| backing.blocks_for(r) as i32).collect();
    let bufs = gc.dropkv_bufs.as_ref().unwrap();
    let closure = || -> Result<()> {
        for rank in 0..n_fa {
            let t = &triples[rank];
            let n_moves = t.len() / 3;
            if n_moves == 0 {
                continue;
            }
            bufs.moves.copy_from_host(t).map_err(|e| {
                gpu.sync();
                anyhow::anyhow!("dropkv_round: moves H2D failed rank={rank}: {e}")
            })?;
            let rc = unsafe {
                laiath_kv_move_tokens_paged_bf16(
                    k_ptrs[rank], v_ptrs[rank], bt_ptrs[rank], page_size as i32, totals[rank],
                    bufs.moves.as_ptr(), n_moves as i32, n_kv as i32, head_dim as i32,
                )
            };
            if rc < 0 {
                gpu.sync();
                anyhow::bail!("dropkv_round: KD2 move failed rank={rank} rc={rc}");
            }
        }
        if let (Some((_, mk, mv, mtotal, mbt)), Some(t)) = (mtp_target, mtp_triples.as_ref()) {
            let n_moves = t.len() / 3;
            if n_moves > 0 {
                bufs.moves.copy_from_host(t).map_err(|e| {
                    gpu.sync();
                    anyhow::anyhow!("dropkv_round: mtp moves H2D failed: {e}")
                })?;
                let rc = unsafe {
                    laiath_kv_move_tokens_paged_bf16(
                        mk, mv, mbt, page_size as i32, mtotal,
                        bufs.moves.as_ptr(), n_moves as i32, n_kv as i32, head_dim as i32,
                    )
                };
                if rc < 0 {
                    gpu.sync();
                    anyhow::bail!("dropkv_round: KD2 mtp move failed rc={rc}");
                }
            }
        }
        gpu.sync();
        if gpu.has_fault() {
            anyhow::bail!("dropkv_round: gpu sync after KD2 reported a device fault");
        }
        Ok(())
    };
    let fa_tables = gc.fa_block_tables.as_mut().unwrap();
    let freed = commit_after_device(
        closure, session, st, fa_tables, gc.mtp_block_table.as_mut(), &coord, &plan,
    )?;
    let move_ms = t_move.elapsed().as_secs_f64() * 1e3;

    // (f) re-upload device mirrors, reset the ring, log.
    {
        let fa_dev = gc.fa_block_tables_dev.as_ref().unwrap();
        for (rank, host_table) in gc.fa_block_tables.as_ref().unwrap().iter().enumerate() {
            fa_dev[rank].copy_from_host(host_table).map_err(|e| {
                gpu.sync();
                anyhow::anyhow!("dropkv_round: block table re-upload failed rank={rank}: {e}")
            })?;
        }
        if let (Some(tbl), Some(dev)) = (gc.mtp_block_table.as_ref(), gc.mtp_block_table_dev.as_ref()) {
            dev.copy_from_host(tbl).map_err(|e| {
                gpu.sync();
                anyhow::anyhow!("dropkv_round: mtp block table re-upload failed: {e}")
            })?;
        }
    }
    let ring_pushed = gc.dropkv_ring.as_ref().unwrap().pushed(0);
    gc.dropkv_ring.as_mut().unwrap().reset();
    eprintln!(
        "DROPKV_EVICT req={} phase={} round={} kv_before={} kv_after={} evicted={} protected_prefix={} blocks_freed={} score_ms={:.2} move_ms={:.2}",
        req, phase.as_str(), st.rounds, kv_before, session.pos, plan.evicted, protected_prefix, freed.len(), score_ms, move_ms
    );
    eprintln!(
        "DROPKV_ROUND req={} phase={} round={} n_fa={} n_kv={} sets={} mtp_table={} pos_before={} pos_after={} rope_next_before={} rope_next_after={} next_logical={} kept_newest_min={} evicted_total={} ring_pushed={}",
        req, phase.as_str(), st.rounds, n_fa, n_kv, st.logical_pos.len(),
        gc.mtp_block_table.is_some() as u8, kv_before, session.pos,
        kv_before as i64 + delta_before, session.pos as i64 + session.mrope_position_delta,
        st.next_logical, kept_newest_min(&st.logical_pos).map_or(-1i64, |v| v as i64),
        st.evicted_total, ring_pushed
    );
    Ok(Some(plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_cache::cache::GdnGeometry;
    use laiath_cache::dropkv::{budget_tokens, plan_eviction, DropKvConfig};
    use laiath_cache::memory::BlockPool;
    use laiath_cache::LayerType;

    const PAGE: usize = 64;

    fn coord(blocks: usize) -> Mutex<KVCacheCoordinator> {
        Mutex::new(KVCacheCoordinator::new(
            BlockPool::with_blocks(blocks, 4194304, PAGE),
            vec![LayerType::FullAttention],
        ))
    }

    fn free_count(c: &Mutex<KVCacheCoordinator>) -> usize {
        c.lock().unwrap().pool().free_count()
    }

    fn session(pos: usize) -> Session {
        let mut s = Session::new_paged(&[LayerType::FullAttention], 1, 8, 4096, GdnGeometry::NONE);
        s.pos = pos;
        s.mrope_position_delta = 3;
        s
    }

    fn plan_for(n_sets: usize, kv_len: usize) -> (DropKvState, EvictPlan) {
        let cfg = DropKvConfig::new(0.25);
        let budget = budget_tokens(&cfg, kv_len);
        let mut st = DropKvState::new(n_sets, 0);
        st.extend_to(kv_len);
        let mut seed = 12345u64;
        let scores: Vec<Vec<f32>> = (0..n_sets)
            .map(|_| {
                (0..kv_len)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 40) as f32
                    })
                    .collect()
            })
            .collect();
        let plan = plan_eviction(&scores, &st, kv_len, budget, cfg.window, PAGE);
        (st, plan)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_tail_release_accounting() {
        for with_mtp in [false, true] {
            let c = coord(1184);
            let initial = free_count(&c);
            let kv_len: usize = 32000;
            let before = kv_len.div_ceil(PAGE);
            let ids: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(before).unwrap().into_iter().map(|b| b as i32).collect();
            let mut tables: Vec<Vec<i32>> = vec![ids.clone(); 16];
            let mut mtp = ids.clone();
            let blocks_after = 8000usize.div_ceil(PAGE);
            let freed = release_tail_blocks(&mut tables, if with_mtp { Some(&mut mtp) } else { None }, &c, blocks_after).unwrap();
            assert_eq!(freed.len(), before - blocks_after);
            assert!(tables.iter().all(|t| t.len() == blocks_after));
            assert_eq!(mtp.len(), if with_mtp { blocks_after } else { before });
            assert_eq!(free_count(&c), initial - before + freed.len());

            // Grow by 70 tokens, appending from the pool like ensure_paged_block_capacity.
            let need = (8000 + 70usize).div_ceil(PAGE) - blocks_after;
            let extra: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(need).unwrap().into_iter().map(|b| b as i32).collect();
            for t in tables.iter_mut() {
                t.extend_from_slice(&extra);
            }
            if with_mtp {
                mtp.extend_from_slice(&extra);
            }
            let uniq: HashSet<i32> = tables[0].iter().copied().collect();
            assert_eq!(uniq.len(), tables[0].len(), "duplicate id after growth");

            // Drop-equivalent free loop with errors checked.
            let mut seen = HashSet::new();
            for t in &tables {
                for &id in t {
                    if seen.insert(id) {
                        c.lock().unwrap().pool_mut().free(id as BlockId).expect("DoubleFree");
                    }
                }
            }
            assert_eq!(free_count(&c), initial);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_commit_round_all_or_nothing() {
        let kv_len = 1000;
        let (st0, plan) = plan_for(2, kv_len);
        assert!(plan.evicted > 0 && plan.blocks_after < plan.blocks_before);
        let c = coord(64);
        let ids: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(plan.blocks_before).unwrap().into_iter().map(|b| b as i32).collect();
        let free0 = free_count(&c);

        // Err path: everything unchanged.
        let mut sess = session(kv_len);
        let mut st = st0.clone();
        let mut tables = vec![ids.clone(); 2];
        let mut mtp = ids.clone();
        let r = commit_after_device(
            || anyhow::bail!("injected device error"),
            &mut sess, &mut st, &mut tables, Some(&mut mtp), &c, &plan,
        );
        assert!(r.is_err());
        assert_eq!((sess.pos, sess.mrope_position_delta), (kv_len, 3));
        assert_eq!(st.logical_pos, st0.logical_pos);
        assert_eq!((st.rounds, st.evicted_total), (0, 0));
        assert!(tables.iter().all(|t| *t == ids) && mtp == ids);
        assert_eq!(free_count(&c), free0);

        // Ok path: everything applied together.
        let freed = commit_after_device(
            || Ok(()), &mut sess, &mut st, &mut tables, Some(&mut mtp), &c, &plan,
        )
        .unwrap();
        assert_eq!(sess.pos, plan.new_len);
        assert_eq!(sess.mrope_position_delta, 3 + plan.evicted as i64);
        assert_eq!(sess.pos as i64 + sess.mrope_position_delta, kv_len as i64 + 3);
        assert_eq!((st.rounds, st.evicted_total), (1, plan.evicted));
        assert!(st.logical_pos.iter().all(|v| v.len() == plan.new_len));
        assert!(tables.iter().all(|t| t.len() == plan.blocks_after) && mtp.len() == plan.blocks_after);
        assert_eq!(freed.len(), plan.blocks_before - plan.blocks_after);
        assert_eq!(free_count(&c), free0 + freed.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_kd2_triples() {
        let (n_kv, ranks, kv_len) = (4usize, 2usize, 200usize);
        let mk = |moves: Vec<Vec<(u32, u32)>>| EvictPlan {
            mtp_moves: vec![Vec::new(); moves.len()], moves, new_len: 100, evicted: 100, blocks_before: 4, blocks_after: 2,
        };
        let mut moves: Vec<Vec<(u32, u32)>> = Vec::new();
        for set in 0..ranks * n_kv {
            moves.push(if set == 5 { Vec::new() } else { vec![(100 + set as u32, set as u32), (150, 50 + set as u32)] });
        }
        let plan = mk(moves);
        for r in 0..ranks {
            let t = kd2_triples(&plan, r, n_kv, kv_len).unwrap();
            let mut want = Vec::new();
            for g in 0..n_kv {
                for &(s, d) in &plan.moves[r * n_kv + g] {
                    want.extend_from_slice(&[g as i32, s as i32, d as i32]);
                }
            }
            assert_eq!(t, want, "rank {r}");
        }
        assert_eq!(kd2_triples(&plan, 1, n_kv, kv_len).unwrap().len(), 18);
        let empty = mk(vec![Vec::new(); ranks * n_kv]);
        assert!(kd2_triples(&empty, 0, n_kv, kv_len).unwrap().is_empty());
        let bad = |mv: (u32, u32), kl: usize| {
            let mut m = vec![Vec::new(); ranks * n_kv];
            m[0] = vec![mv];
            kd2_triples(&mk(m), 0, n_kv, kl).is_err()
        };
        assert!(bad((200, 5), kv_len)); // src >= kv_len
        assert!(bad((99, 5), kv_len)); // src < new_len
        assert!(bad((150, 100), kv_len)); // dst >= new_len
        let mut m = vec![Vec::new(); ranks * n_kv];
        m[0] = vec![(150, 1), (150, 2)];
        assert!(kd2_triples(&mk(m), 0, n_kv, kv_len).is_err()); // dup src
        let mut m = vec![Vec::new(); ranks * n_kv];
        m[0] = vec![(150, 1), (151, 1)];
        assert!(kd2_triples(&mk(m), 0, n_kv, kv_len).is_err()); // dup dst
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 40) as f32
    }

    /// One plan over `n_sets` random-score sets at the current `kv_len` of `st`.
    fn round_plan(st: &DropKvState, n_sets: usize, kv_len: usize, budget: usize, seed: &mut u64) -> EvictPlan {
        let scores: Vec<Vec<f32>> = (0..n_sets).map(|_| (0..kv_len).map(|_| lcg(seed)).collect()).collect();
        plan_eviction(&scores, st, kv_len, budget, 8, PAGE)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_mtp_after_round_invariants() {
        for (kv_pos, before) in [(500usize, 500usize), (499, 500), (8, 9), (0, 0), (0, 1)] {
            for evicted in [0usize, 1, kv_pos.min(300)] {
                if evicted > kv_pos {
                    continue;
                }
                let (np, nd) = mtp_after_round(kv_pos, before, 7, evicted).unwrap();
                assert_eq!((np, nd), (kv_pos - evicted, 7 + evicted as i64));
                assert_eq!(before - kv_pos, (before - evicted) - np, "offset unchanged");
                assert_eq!(np as i64 + nd, kv_pos as i64 + 7, "next rope position unchanged");
            }
        }
        assert!(mtp_after_round(498, 500, 0, 1).is_err()); // offset 2
        assert!(mtp_after_round(0, 5, 0, 0).is_err()); // offset 5
        assert!(mtp_after_round(501, 500, 0, 1).is_err()); // kv_pos > session pos
        assert!(mtp_after_round(10, 10, 0, 11).is_err()); // evicted > kv_pos
        assert!(mtp_after_round(9, 10, 0, 10).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_mtp_lockstep_follows_rank() {
        let (n_fa, n_kv, kv_len) = (3usize, 2usize, 1000usize);
        assert_eq!(mtp_follow_rank(n_fa), 2);
        let (st, plan) = plan_for(n_fa * n_kv, kv_len);
        assert!(plan.evicted > 0);
        let rank = mtp_follow_rank(n_fa);
        for g in 0..n_kv {
            let fa = &plan.moves[rank * n_kv + g];
            // Offset 0: identical to the FA moves.
            assert_eq!(mtp_moves(&plan, rank * n_kv + g, kv_len, kv_len).unwrap(), *fa);
            // Offset 1: tagged-slot simulation; kept set = FA kept set below kv_len - 1.
            let mtp_len = kv_len - 1;
            let mv = mtp_moves(&plan, rank * n_kv + g, kv_len, mtp_len).unwrap();
            let mut tags: Vec<u32> = (0..kv_len as u32).collect();
            let mut fa_tags = tags.clone();
            for &(s, d) in fa {
                fa_tags[d as usize] = fa_tags[s as usize];
            }
            fa_tags.truncate(plan.new_len);
            for &(s, d) in &mv {
                tags[d as usize] = tags[s as usize];
            }
            let new_m = plan.new_len - 1;
            tags.truncate(new_m);
            let mut want: Vec<u32> = fa_tags.iter().copied().filter(|&t| t != kv_len as u32 - 1).collect();
            let mut got = tags.clone();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "head {g}");
            assert_eq!(want.len(), new_m);
        }
        let ok = mtp_kd2_triples(&plan, rank, n_kv, kv_len, kv_len - 1).unwrap();
        assert_eq!(ok.len() % 3, 0);
        assert_eq!(mtp_kd2_triples(&plan, rank, n_kv, kv_len, kv_len).unwrap(), kd2_triples(&plan, rank, n_kv, kv_len).unwrap());
        // Offset 2 and an unkept newest slot on offset 1 are Err.
        assert!(mtp_moves(&plan, rank * n_kv, kv_len, kv_len - 2).is_err());
        assert!(mtp_kd2_triples(&plan, rank, n_kv, kv_len, kv_len - 2).is_err());
        let no_fa = EvictPlan { moves: vec![Vec::new(); n_fa * n_kv], ..plan.clone() };
        assert!(mtp_moves(&no_fa, rank * n_kv, kv_len, kv_len - 1).is_err());
        assert!(mtp_moves(&plan, rank * n_kv, kv_len, kv_len + 1).is_err());

        // The MTP table equals the fa0 table after commit_after_device.
        let c = coord(64);
        let ids: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(plan.blocks_before).unwrap().into_iter().map(|b| b as i32).collect();
        let mut sess = session(kv_len);
        let mut st = st;
        let mut tables = vec![ids.clone(); n_fa];
        let mut mtp = ids.clone();
        commit_after_device(|| Ok(()), &mut sess, &mut st, &mut tables, Some(&mut mtp), &c, &plan).unwrap();
        assert_eq!(mtp, tables[0]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_mtp_lockstep_matrix() {
        let cfg = DropKvConfig::new(0.25);
        let mut seed = 99u64;
        for kv_len0 in [1000usize, 4096, 16384, 32000] {
            for offset in [0usize, 1] {
                for protected in [0usize, 128] {
                    for committed in [1usize, 2, 3, 9] {
                        let c = coord(1184);
                        let initial = free_count(&c);
                        let budget = budget_tokens(&cfg, kv_len0);
                        let mut st = DropKvState::new(2, protected);
                        st.extend_to(kv_len0);
                        let mut sess = session(kv_len0);
                        sess.max_context = 40000;
                        let mut kv_pos = kv_len0 - offset;
                        let mut mrope: i64 = 0;
                        let mut tbl_len = kv_len0.div_ceil(PAGE);
                        let ids: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(tbl_len).unwrap().into_iter().map(|b| b as i32).collect();
                        let mut tables = vec![ids.clone(); 16];
                        let mut mtp = ids.clone();
                        let mut owned = tbl_len;
                        let mut released = 0usize;
                        for cycle in 0..2 {
                            let pos_before = sess.pos;
                            let plan = round_plan(&st, 2, pos_before, budget, &mut seed);
                            assert!(plan.evicted > 0, "kv_len0={kv_len0} cycle={cycle}");
                            mtp_kd2_triples(&plan, 1, 1, pos_before, kv_pos).unwrap();
                            let rope_before = kv_pos as i64 + mrope;
                            let freed = commit_after_device(
                                || Ok(()), &mut sess, &mut st, &mut tables, Some(&mut mtp), &c, &plan,
                            )
                            .unwrap();
                            released += freed.len();
                            let (np, nd) = mtp_after_round(kv_pos, pos_before, mrope, plan.evicted).unwrap();
                            kv_pos = np;
                            mrope = nd;
                            assert_eq!(kv_pos, plan.new_len - offset);
                            assert_eq!(sess.pos - kv_pos, offset);
                            assert_eq!(kv_pos as i64 + mrope, rope_before, "rope_next unchanged");
                            assert_eq!(mtp, tables[0]);
                            tbl_len = plan.blocks_after;
                            // ensure step (no coord guard held).
                            let need = (sess.pos + committed + 1).div_ceil(PAGE);
                            if need > tbl_len {
                                let extra: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(need - tbl_len).unwrap().into_iter().map(|b| b as i32).collect();
                                for t in tables.iter_mut() {
                                    t.extend_from_slice(&extra);
                                }
                                mtp.extend_from_slice(&extra);
                                owned += extra.len();
                            }
                            owned -= freed.len();
                            assert!(tables.iter().all(|t| t.len() >= need) && mtp.len() >= need);
                            assert_eq!(free_count(&c), initial - owned, "charge == release");
                            // The cycle's committed tokens arrive.
                            sess.pos += committed;
                            kv_pos += committed;
                            st.extend_to(sess.pos);
                            assert!(sess.pos > budget);
                        }
                        assert!(released > 0);
                    }
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_dflash2_cadence_matrix() {
        let cfg = DropKvConfig::new(0.25);
        let mut seed = 777u64;
        for kv_len0 in [1000usize, 4096, 16384, 32000] {
            for protected in [0usize, 128] {
                for committed in [1usize, 4, 8] {
                    let c = coord(1280);
                    let initial = free_count(&c);
                    let budget = budget_tokens(&cfg, kv_len0);
                    let mut st = DropKvState::new(2, protected);
                    st.extend_to(kv_len0);
                    let mut sess = session(kv_len0);
                    sess.max_context = 40000;
                    // DFlash2 `start` = logical position of the next token; advanced with pos.
                    let mut start = kv_len0;
                    let delta0 = sess.mrope_position_delta;
                    let mut tbl_len = kv_len0.div_ceil(PAGE);
                    let ids: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(tbl_len).unwrap().into_iter().map(|b| b as i32).collect();
                    let mut tables = vec![ids; 16];
                    let mut owned = tbl_len;
                    let mut evicted_total = 0usize;
                    for round in 0..3 {
                        // Simulated verifies until >= 8 committed tokens since the last round.
                        let mut since = 0usize;
                        while since < 8 {
                            // Verify ensure: 8 staged rows written at pos..pos+8.
                            let need = (sess.pos + 8).div_ceil(PAGE);
                            if need > tbl_len {
                                let extra: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(need - tbl_len).unwrap().into_iter().map(|b| b as i32).collect();
                                for t in tables.iter_mut() {
                                    t.extend_from_slice(&extra);
                                }
                                owned += extra.len();
                                tbl_len = need;
                            }
                            assert!(tables.iter().all(|t| t.len() >= (sess.pos + 8).div_ceil(PAGE)));
                            sess.pos += committed;
                            start += committed;
                            st.extend_to(sess.pos);
                            since += committed;
                        }
                        let pos_before = sess.pos;
                        let rope_before = sess.pos as i64 + sess.mrope_position_delta;
                        let start_before = start;
                        let plan = round_plan(&st, 2, pos_before, budget, &mut seed);
                        assert!(plan.evicted > 0, "kv_len0={kv_len0} round={round}");
                        let freed = commit_after_device(|| Ok(()), &mut sess, &mut st, &mut tables, None, &c, &plan).unwrap();
                        evicted_total += plan.evicted;
                        owned -= freed.len();
                        tbl_len = plan.blocks_after;
                        assert_eq!(start, start_before, "start unchanged by the host round");
                        assert_eq!(start - sess.pos, evicted_total, "gap == evicted_total");
                        assert_eq!(sess.pos as i64 + sess.mrope_position_delta, rope_before, "pos + delta unchanged");
                        assert_eq!(sess.mrope_position_delta, delta0 + evicted_total as i64);
                        assert_eq!(st.next_logical as usize, start, "next_logical == start");
                        let newest = st.next_logical - 1;
                        for lp in &st.logical_pos {
                            assert_eq!(lp.len(), sess.pos);
                            assert!(lp.contains(&newest), "newest id kept");
                        }
                        assert_eq!(free_count(&c), initial - owned, "charge == release");
                    }
                    // Next simulated verify's ensure keeps capacity >= ceil((pos + 8) / 64).
                    let need = (sess.pos + 8).div_ceil(PAGE);
                    if need > tbl_len {
                        let extra: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(need - tbl_len).unwrap().into_iter().map(|b| b as i32).collect();
                        for t in tables.iter_mut() {
                            t.extend_from_slice(&extra);
                        }
                    }
                    assert!(tables.iter().all(|t| t.len() >= need));
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_verify_tap_offsets() {
        let (n, m, row) = (2usize, 8usize, 24 * 256usize);
        let (n_heads, head_dim) = (24usize, 256usize);
        let ranges: Vec<(usize, usize)> = (0..n)
            .map(|i| {
                let o = dropkv_tap_elem_offset(i, m, row);
                // The SDP's own per-session expression (verify.rs `q_off_elems`).
                assert_eq!(o, i * m * n_heads * head_dim);
                (o, o + m * row)
            })
            .collect();
        assert_eq!(ranges[0], (0, 8 * row));
        assert_eq!(ranges[1], (8 * row, 16 * row));
        assert!(ranges[0].1 <= ranges[1].0, "disjoint");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_mtp_offset_lockstep() {
        let cfg = DropKvConfig::new(0.25);
        let mut seed = 4242u64;
        let n_fa = 2usize;
        let rank = mtp_follow_rank(n_fa);
        for offset in [1usize, 0] {
            for protected in [0usize, 128] {
                for committed in 1..=3usize {
                    let kv_len0 = 600usize;
                    let budget = budget_tokens(&cfg, kv_len0);
                    let mut st = DropKvState::new(n_fa, protected);
                    st.extend_to(kv_len0);
                    let mut sess = session(kv_len0);
                    let mut kv_pos = kv_len0 - offset;
                    // MTP slot tags: logical id of the main row that produced the MTP row.
                    let mut mtp: Vec<Option<u32>> = vec![None; kv_len0 + 64];
                    for (t, slot) in mtp.iter_mut().enumerate().take(kv_pos) {
                        *slot = Some(t as u32);
                    }
                    // Next logical id that has no MTP row yet (the draft writes it at slot kv_pos).
                    let mut next_mtp_id = kv_pos as u32;
                    let mut rounds = 0;
                    for _cycle in 0..3 {
                        let pos_before = sess.pos;
                        let plan = round_plan(&st, n_fa, pos_before, budget, &mut seed);
                        assert!(plan.evicted > 0);
                        let tr = mtp_kd2_triples(&plan, rank, 1, pos_before, kv_pos).unwrap();
                        for t in tr.chunks(3) {
                            assert!(mtp[t[1] as usize].is_some(), "source row must be a written MTP row");
                            mtp[t[2] as usize] = mtp[t[1] as usize];
                        }
                        apply_plan(&mut st, &mut sess, &plan);
                        let (np, _) = mtp_after_round(kv_pos, pos_before, 0, plan.evicted).unwrap();
                        kv_pos = np;
                        rounds += 1;
                        assert_eq!(sess.pos - kv_pos, offset, "offset unchanged");
                        assert!(mtp[..kv_pos].iter().all(|s| s.is_some()), "every slot < kv_pos' valid");
                        let main: Vec<u32> = st.logical_pos[rank].clone();
                        let newest = *main.iter().max().unwrap();
                        let mut want: Vec<u32> = main.iter().copied().filter(|&l| offset == 0 || l != newest).collect();
                        let mut got: Vec<u32> = mtp[..kv_pos].iter().map(|s| s.unwrap()).collect();
                        want.sort_unstable();
                        got.sort_unstable();
                        assert_eq!(got, want, "offset={offset} prot={protected} c={committed} round={rounds} valid MTP ids == main kept ids (minus newest on offset 1)");
                        // Slot kv_pos' holds no kept row: no kept id is only there (the sets above are
                        // equal and duplicate-free, so any copy at kv_pos' is stale and the draft overwrites it).
                        assert_eq!(got.windows(2).filter(|w| w[0] == w[1]).count(), 0);
                        // Committed tokens arrive; the draft writes MTP rows kv_pos'.. for main slots.
                        let target_pos = sess.pos + committed;
                        sess.pos = target_pos;
                        st.extend_to(target_pos);
                        for m in &mut mtp[kv_pos..target_pos - offset] {
                            *m = Some(next_mtp_id);
                            next_mtp_id += 1;
                        }
                        assert_eq!(next_mtp_id as usize, st.next_logical as usize - offset);
                        kv_pos = target_pos - offset;
                        assert_eq!(sess.pos - kv_pos, offset);
                    }
                    assert_eq!(rounds, 3);
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_kept_newest_min() {
        assert_eq!(kept_newest_min(&[]), None);
        assert_eq!(kept_newest_min(&[Vec::new()]), None);
        assert_eq!(kept_newest_min(&[vec![0, 5, 3], Vec::new()]), None);
        assert_eq!(kept_newest_min(&[vec![4, 2]]), Some(4));
        assert_eq!(kept_newest_min(&[vec![7]]), Some(7));
        // Ragged rows: min over the per-set max.
        assert_eq!(kept_newest_min(&[vec![0, 9, 3], vec![1, 6], vec![8, 2, 4, 0]]), Some(6));
    }

    /// 35B (`qwen35moe`) state-shape twin: n_fa 10, n_kv 2 (20 sets), MTP head follows rank 9.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_geometry_35b_matrix() {
        const N_FA: usize = 10;
        const N_KV: usize = 2;
        let n_sets = N_FA * N_KV;
        let cfg = DropKvConfig::new(0.25);
        let mut seed = 35u64;
        assert_eq!(mtp_follow_rank(N_FA), 9);
        // (with_mtp, offset, committed per round)
        let paths: [(bool, usize, usize); 5] = [(false, 0, 1), (true, 0, 2), (true, 1, 1), (true, 1, 2), (true, 1, 3)];
        for kv_len0 in [1000usize, 16384, 20538, 32000] {
            for protected in [0usize, 128] {
                for &(with_mtp, offset, committed) in &paths {
                    let c = coord(1184);
                    let initial = free_count(&c);
                    let budget = budget_tokens(&cfg, kv_len0);
                    let mut st = DropKvState::new(n_sets, protected);
                    st.extend_to(kv_len0);
                    let mut sess = session(kv_len0);
                    sess.max_context = 40000;
                    let mut tables: Vec<Vec<i32>> = vec![Vec::new(); N_FA];
                    let mut mtp: Vec<i32> = Vec::new();
                    let mut kv_pos = kv_len0 - offset;
                    let mut evicted_sum = 0usize;
                    for round in 0..3 {
                        // ensure_paged_block_capacity: ids are allocated once and shared by every table.
                        let need = (sess.pos + committed + 1).div_ceil(PAGE);
                        if need > tables[0].len() {
                            let extra: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(need - tables[0].len()).unwrap()
                                .into_iter().map(|b| b as i32).collect();
                            for t in tables.iter_mut() {
                                t.extend_from_slice(&extra);
                            }
                        }
                        if with_mtp {
                            mtp = tables[0].clone();
                        }
                        let owned = tables[0].len();
                        assert_eq!(free_count(&c), initial - owned, "charge before round");

                        let pos_before = sess.pos;
                        let rope_before = sess.pos as i64 + sess.mrope_position_delta;
                        let plan = round_plan(&st, n_sets, pos_before, budget, &mut seed);
                        assert!(plan.evicted > 0, "kv_len0={kv_len0} round={round}");
                        for r in 0..N_FA {
                            kd2_triples(&plan, r, N_KV, pos_before).unwrap();
                        }
                        if with_mtp {
                            let t = mtp_kd2_triples(&plan, mtp_follow_rank(N_FA), N_KV, pos_before, kv_pos).unwrap();
                            let want: Vec<i32> = if offset == 0 {
                                kd2_triples(&plan, 9, N_KV, pos_before).unwrap()
                            } else {
                                let mut w = Vec::new();
                                for g in 0..N_KV {
                                    for &(s, d) in &plan.mtp_moves[9 * N_KV + g] {
                                        w.extend_from_slice(&[g as i32, s as i32, d as i32]);
                                    }
                                }
                                w
                            };
                            assert_eq!(t, want, "MTP moves are rank 9's sets");
                        }
                        let freed = commit_after_device(
                            || Ok(()), &mut sess, &mut st, &mut tables,
                            if with_mtp { Some(&mut mtp) } else { None }, &c, &plan,
                        )
                        .unwrap();
                        evicted_sum += plan.evicted;
                        if with_mtp {
                            let (np, nd) = mtp_after_round(kv_pos, pos_before, sess.mrope_position_delta - plan.evicted as i64, plan.evicted).unwrap();
                            kv_pos = np;
                            assert_eq!(kv_pos, plan.new_len - offset);
                            assert_eq!(nd, sess.mrope_position_delta);
                            assert_eq!(mtp, tables[0]);
                        }
                        assert_eq!(st.logical_pos.len(), n_sets);
                        assert!(st.logical_pos.iter().all(|v| v.len() == sess.pos));
                        assert_eq!(sess.pos as i64 + sess.mrope_position_delta, rope_before, "pos + delta unchanged");
                        assert_eq!(kept_newest_min(&st.logical_pos), Some(st.next_logical - 1), "newest id kept in every set");
                        assert_eq!(st.evicted_total, evicted_sum);
                        let delta_blocks = plan.blocks_before - plan.blocks_after;
                        assert!(
                            (delta_blocks..=delta_blocks + 1).contains(&freed.len()),
                            "freed {} not in [{}, {}]", freed.len(), delta_blocks, delta_blocks + 1
                        );
                        let owned_after = tables[0].len();
                        assert_eq!(free_count(&c), initial - owned_after, "charge == release");
                        // Committed tokens arrive.
                        sess.pos += committed;
                        kv_pos += committed;
                        st.extend_to(sess.pos);
                    }
                    assert_eq!(st.rounds, 3);
                }
            }
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use laiath_cache::cache::GdnGeometry;
    use laiath_cache::memory::BlockPool;
    use laiath_cache::LayerType;

    const PAGE: usize = 64;

    fn plan(moves: Vec<Vec<(u32, u32)>>, mtp_moves: Vec<Vec<(u32, u32)>>, new_len: usize) -> EvictPlan {
        EvictPlan { moves, mtp_moves, new_len, evicted: 0, blocks_before: 4, blocks_after: 2 }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn round_plan_selects_victims() {
        assert_eq!(DropKvPhase::Prefill.as_str(), "prefill");
        assert_eq!(DropKvPhase::Decode.as_str(), "decode");
        assert_eq!(mtp_follow_rank(4), 3);
        assert_eq!(dropkv_tap_elem_offset(2, 3, 5), 30);

        // kd2_triples: too few sets, ok, invalid, duplicate.
        let p = plan(vec![vec![(10, 1)], vec![(11, 2)]], vec![vec![(9, 1)], vec![(9, 2)]], 8);
        assert!(kd2_triples(&p, 1, 2, 20).is_err());
        assert_eq!(kd2_triples(&p, 0, 2, 20).unwrap(), vec![0, 10, 1, 1, 11, 2]);
        assert!(kd2_triples(&p, 0, 2, 10).is_err());

        // mtp_moves branches.
        assert!(mtp_moves(&p, 0, 20, 21).is_err()); // mtp_len > kv_len
        assert!(mtp_moves(&p, 0, 20, 18).is_err()); // offset 2
        assert!(mtp_moves(&p, 0, 5, 5).is_err()); // new_len > kv_len
        assert!(mtp_moves(&p, 5, 20, 20).is_err()); // set out of range
        assert_eq!(mtp_moves(&p, 0, 20, 20).unwrap(), vec![(10, 1)]);
        // offset 1, newest slot 19 >= new_len, not a src -> not kept
        assert!(mtp_moves(&p, 0, 20, 19).is_err());
        // offset 1, newest kept as a src
        let pk = plan(vec![vec![(19, 1)]], vec![vec![(18, 1)]], 8);
        assert_eq!(mtp_moves(&pk, 0, 20, 19).unwrap(), vec![(18, 1)]);
        // offset 1, newest slot below new_len and overwritten as dst -> not kept
        let po = plan(vec![vec![(7, 4)]], vec![vec![]], 5);
        assert!(mtp_moves(&po, 0, 5, 4).is_err());
        // offset 1, newest slot below new_len and not a dst -> kept; mtp set missing
        let pm = plan(vec![vec![(7, 1)]], vec![], 5);
        assert!(mtp_moves(&pm, 0, 5, 4).is_err());
        // new_len < offset
        let pz = plan(vec![vec![]], vec![vec![]], 0);
        assert!(mtp_moves(&pz, 0, 5, 4).is_err());

        // mtp_kd2_triples.
        assert!(mtp_kd2_triples(&pk, 1, 1, 20, 19).is_err());
        let t = mtp_kd2_triples(&pk, 0, 1, 20, 19).unwrap();
        assert_eq!(t, vec![0, 18, 1]);
        let bad_src = plan(vec![vec![(19, 1)]], vec![vec![(30, 1)]], 8);
        assert!(mtp_kd2_triples(&bad_src, 0, 1, 20, 19).is_err());
        let dup = plan(vec![vec![(19, 1)]], vec![vec![(18, 1), (17, 1)]], 8);
        assert!(mtp_kd2_triples(&dup, 0, 1, 20, 19).is_err());
        let dup_s = plan(vec![vec![(19, 1)]], vec![vec![(18, 1), (18, 2)]], 8);
        assert!(mtp_kd2_triples(&dup_s, 0, 1, 20, 19).is_err());
        assert!(mtp_kd2_triples(&p, 0, 2, 20, 20).unwrap().len() == 6);

        // kept_newest_min.
        assert_eq!(kept_newest_min(&[]), None);
        assert_eq!(kept_newest_min(&[vec![]]), None);
        assert_eq!(kept_newest_min(&[vec![1, 9, 3], vec![4, 5]]), Some(5));

        // mtp_after_round.
        assert_eq!(mtp_after_round(10, 11, 2, 3).unwrap(), (7, 5));

        // release_tail_blocks / commit_after_device error branches.
        let c = Mutex::new(KVCacheCoordinator::new(
            BlockPool::with_blocks(16, 4194304, PAGE),
            vec![LayerType::FullAttention],
        ));
        let ids: Vec<i32> = c.lock().unwrap().pool_mut().alloc_n(4).unwrap().into_iter().map(|b| b as i32).collect();
        let mut short = vec![ids[..1].to_vec()];
        assert!(release_tail_blocks(&mut short, None, &c, 2).is_err());
        let mut tabs = vec![ids.clone()];
        let mut short_mtp = ids[..1].to_vec();
        assert!(release_tail_blocks(&mut tabs, Some(&mut short_mtp), &c, 2).is_err());
        // free a tail block first so the second free is a DoubleFree.
        c.lock().unwrap().pool_mut().free(ids[3] as BlockId).unwrap();
        assert!(release_tail_blocks(&mut tabs, None, &c, 2).is_err());
        assert_eq!(tabs[0].len(), 2);

        let mut sess = Session::new_paged(&[LayerType::FullAttention], 1, 8, 4096, GdnGeometry::NONE);
        let mut st = DropKvState::new(1, 0);
        let mut tabs = vec![ids[..1].to_vec()];
        let pl = plan(vec![vec![]], vec![vec![]], 8);
        let r = commit_after_device(|| Ok(()), &mut sess, &mut st, &mut tabs, None, &c, &pl);
        assert!(r.is_err(), "table shorter than blocks_after");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;
    use laiath_cache::memory::BlockPool;
    use laiath_cache::LayerType;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22c_release_tail_blocks_poisoned_coord_mutex_errors() {
        let c = Mutex::new(KVCacheCoordinator::new(
            BlockPool::with_blocks(8, 4194304, 64),
            vec![LayerType::FullAttention],
        ));
        // Poison the mutex: a thread panics while holding the guard.
        let joined = std::thread::scope(|s| {
            s.spawn(|| {
                let _g = c.lock().unwrap();
                panic!("wp22c intentional poison");
            })
            .join()
        });
        assert!(joined.is_err());
        assert!(c.is_poisoned());
        let mut tables: Vec<Vec<i32>> = vec![vec![0, 1, 2]];
        let err = release_tail_blocks(&mut tables, None, &c, 1).unwrap_err();
        assert!(format!("{err:#}").contains("coord mutex poisoned"), "{err:#}");
    }
}
