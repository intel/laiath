// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 2-card serving bodies of `mod driver` (child module; moved verbatim from state.rs, plan 18.3 M5).

use super::*;

    // ---------------------------------------------------------------------------------------------------------
    // 2-card serving (WP7b, plan 5.2 / 5.3, RT-28 / RT-33). The driver thread is the `McRuntime` control thread.
    //
    // `state.gpu` sites in this file in 2-card mode (the view is `bound_view(-1)`: no runtime, no queues):
    //  - forward entries: `run_prefill_chunk` and `run_decode_step` branch at their top to `mc_run_prefill_chunk` /
    //    `mc_run_decode_step` (everything below them, incl. the admission session-cache builds 19107-19735 and the
    //    chunk-level fault take, is not reached);
    //  - fault take / reset: a worker error is the `McRuntime` call's `Err` (request error, runtime failed and
    //    re-created by the next call); `recover_device_after_fault` drops the runtime and never calls `reset()`;
    //  - sync_all (4550, Gemma4 SWA turn tip) and the build_gpu_cache / dflash2 / dspine / Gemma4-MTP / spec verify
    //    sites (7079..13941, 20202..23374, 24074, 24264, 25120..25718): reachable only with MTP / spec / Gemma4 /
    //    SWA, all refused at config (`multicard_config`), so unreachable; `step_spec_verify` fails the step;
    //  - 8237 (prefill pipeline release on the Fatal arm): skipped in 2-card mode;
    //  - slot free: `finalize` -> `mc_slot_free` (also releases the session's GDN snapshots that no radix entry took);
    //  - radix (WP7c, plan 5.1): the coordinator `state.coord` is the one block id space; GDN slot ids come from the
    //    host `GdnSlotIds` of the `McRuntime` (`state.gdn_state_pool` is None in 2-card mode); the tree's GDN release
    //    hook pushes into `McRuntime::gdn_release_sender()` (`mc_install_gdn_hook`). Hit: `mc_radix_hit_prefill`
    //    (seed the slot's block ids from the entry, `GdnRestore`, COW tail with `BlockCopy`, suffix from pos0 =
    //    matched). Insert: `finalize` builds the `PrefixEntry` from `mc_finalize_block_refs` / `mc_finalize_gdn`
    //    (never from `slot.gpu_cache`, which stays None). Snapshots: `mc_capture_snapshot` after each prefill chunk
    //    (`gdn_alloc` evicting through the tree). The decode-start snapshot trim (3610) is offload-only and
    //    offload is refused at config, so it has no 2-card branch.
    //  - `gdn_pool.inc_ref` call sites and their 2-card branch (RT-47): hint save (try_publish_hint_entry): gpu_cache
    //    None -> `facts` None -> "not_saved", never reached; mid-prefill publish (16466): not called in 2-card mode;
    //    finalize drain (26448) / matched-rung seed (18323): replaced by `mc_finalize_gdn` and the
    //    `gdn_inc_ref` loop of `mc_radix_hit_prefill`; MTP / spec / dspark publishes: refused at config.
    // ---------------------------------------------------------------------------------------------------------

    /// The one slot id both workers use (2-card serving is `max_concurrent == 1`, refused otherwise at config).
    #[cfg(feature = "multicard")]
    const MC_SLOT: usize = 0;

    #[cfg(feature = "multicard")]
    static MC_RT: std::sync::Mutex<
        Option<laiath_multicard::control::McRuntime<laiath_multicard::control::RankBackend>>,
    > = std::sync::Mutex::new(None);

    /// A prefill has opened `MC_SLOT` on the workers and `mc_slot_free` has not run since.
    #[cfg(feature = "multicard")]
    static MC_SLOT_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Driver-side facts about the running runtime and the one session (lock order: `MC_RT`, then `MC_SESS`).
    #[cfg(feature = "multicard")]
    struct McSess {
        /// Block-id space of the running runtime (`RankShared::ids`): the hit seed and the finalize insert read it.
        rs: Option<Arc<laiath_multicard::control::RankShared>>,
        /// `SlotFree` commands completed since the runtime was built = `MC_SLOT`'s release epoch on both workers.
        epoch: u64,
        /// GDN slots the session holds by `gdn_inc_ref` (the matched entry's deeper rungs): `(pos, id)`.
        inherited: Vec<(usize, laiath_cache::GdnSlotId)>,
        /// The radix tree whose GDN release hook feeds the runtime's release queue.
        tree: Option<Arc<laiath_cache::radix::RadixTree>>,
    }

    #[cfg(feature = "multicard")]
    static MC_SESS: std::sync::Mutex<McSess> =
        std::sync::Mutex::new(McSess { rs: None, epoch: 0, inherited: Vec::new(), tree: None });

    /// Snapshots skipped because no GDN slot could be freed (`MC-POOL snap_skipped`).
    #[cfg(feature = "multicard")]
    static MC_SNAP_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    #[cfg(feature = "multicard")]
    fn mc_sess() -> std::sync::MutexGuard<'static, McSess> {
        MC_SESS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Per-session cap of resident GDN snapshots (inherited + own); `LAIATH_GDN_BOUNDARY_CAP` like single-card, default 4.
    #[cfg(feature = "multicard")]
    fn mc_snap_cap() -> usize {
        std::env::var("LAIATH_GDN_BOUNDARY_CAP").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0).unwrap_or(4)
    }

    /// Evicts every radix entry of a dead runtime (its KV and GDN pools are gone): the GDN hook is cleared first, the
    /// new runtime's host ids start empty. Entries locked by a live match stay (the next flush takes them).
    #[cfg(feature = "multicard")]
    fn mc_flush_radix() {
        let tree = mc_sess().tree.clone();
        let Some(tree) = tree else { return };
        tree.set_gdn_release_hook(None);
        let mut n = 0usize;
        for kind in [laiath_cache::radix::ResourceKind::GdnSlots, laiath_cache::radix::ResourceKind::AnyEvictable] {
            while n < 1_000_000 && tree.evict_one_lru(kind) {
                n += 1;
            }
        }
        if n > 0 {
            eprintln!("[multicard] flushed {n} radix evictions of the dead runtime");
        }
    }

    /// Feeds the tree's GDN release hook into the runtime's release queue (push only: it runs under the coordinator
    /// lock and never touches a worker channel).
    #[cfg(feature = "multicard")]
    fn mc_install_gdn_hook(
        state: &Arc<EngineState>,
        rt: &laiath_multicard::control::McRuntime<laiath_multicard::control::RankBackend>,
    ) {
        let tree = state.coord.lock().ok().and_then(|g| g.radix_tree().cloned());
        if let Some(tree) = &tree {
            let q = rt.gdn_release_sender();
            tree.set_gdn_release_hook(Some(Box::new(move |slots| q.push(slots))));
        }
        mc_sess().tree = tree;
    }

    /// `LAIATH_MC_POOL_TRACE=1`: `MC-POOL` per rank and `MC-GDN-REFS` after every routed command.
    #[cfg(feature = "multicard")]
    fn mc_trace(
        state: &Arc<EngineState>,
        rt: &mut laiath_multicard::control::McRuntime<laiath_multicard::control::RankBackend>,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_MC_POOL_TRACE").ok().as_deref() == Some("1")) {
            return;
        }
        // Queued releases are applied first so the host figure and the tree figure describe the same instant.
        let _ = rt.drain_all();
        let blocks_free = state.coord.try_lock().map(|g| g.pool().free_count() as i64).unwrap_or(-1);
        let skipped = MC_SNAP_SKIPPED.load(Ordering::Relaxed);
        for rank in 0..2 {
            println!("{}", laiath_multicard::control::mc_pool_line(rank, rt.gdn_free_count(), blocks_free, skipped));
        }
        let (tree, inherited) = {
            let s = mc_sess();
            (s.tree.clone(), s.inherited.len() as u64)
        };
        let in_tree: u64 = tree.map(|t| t.gdn_node_dump().iter().map(|e| e.2 as u64).sum()).unwrap_or(0);
        let radix = in_tree + inherited + rt.session_mirror(MC_SLOT).snaps.len() as u64;
        println!("{}", laiath_multicard::control::mc_gdn_refs_line(rt.gdn_ref_sum(), radix));
    }

    #[cfg(feature = "multicard")]
    fn mc_build_runtime(
        state: &Arc<EngineState>,
    ) -> anyhow::Result<laiath_multicard::control::McRuntime<laiath_multicard::control::RankBackend>> {
        use laiath_multicard::control::{McConfig, McRuntime, RankBackend, RankShared};
        use laiath_multicard::shard::{ModelGeometry, ShardSpec};
        let devices = state
            .multicard_devices
            .clone()
            .ok_or_else(|| anyhow::anyhow!("mc_build_runtime: engine.multicard_devices is not set"))?;
        let total_blocks = state.coord.lock().map_err(|_| anyhow::anyhow!("coord poisoned"))?.pool().total_blocks();
        let gdn_slots = std::env::var("LAIATH_GDN_SNAPSHOT_SLOTS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(16);
        let model = std::path::PathBuf::from(&state.gguf_path);
        let cache_dir = std::env::var_os("LAIATH_MC_CACHE_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| {
            model.parent().map(|p| p.join("mc-rank-cache")).unwrap_or_else(|| std::path::PathBuf::from("mc-rank-cache"))
        });
        let geo = ModelGeometry::from_gguf(&laiath_model::gguf::GgufFile::open(&model)?)?;
        let specs = [ShardSpec::for_rank(0, 2, &geo)?, ShardSpec::for_rank(1, 2, &geo)?];
        let cfg = McConfig {
            devices,
            model,
            cache_dir,
            max_ctx: state.max_ctx,
            total_blocks,
            gdn_slots,
            coord: Some(state.coord.clone()),
            loopback: false,
            check_replicated: laiath_diag::diag_env!("LAIATH_MC_CHECK_REPLICATED").ok().as_deref() == Some("1"),
        };
        let rs = RankShared::new(&cfg, specs.clone(), state.coord.clone());
        {
            // A new runtime starts with empty host GDN ids, release epoch 0 and no inherited snapshots.
            let mut s = mc_sess();
            s.rs = Some(rs.clone());
            s.epoch = 0;
            s.inherited.clear();
        }
        McRuntime::new(
            cfg,
            |rank, c| laiath_multicard::rankfile::ensure(&c.model, &specs[rank], &c.cache_dir, None),
            move |rank, l0, file, shared| RankBackend::new(rank, l0, file, shared, rs.clone()),
        )
    }

    /// Runs `f` on the (lazily built, re-created after a failure) runtime. Control thread only.
    #[cfg(feature = "multicard")]
    fn mc_call<R>(
        state: &Arc<EngineState>,
        f: impl FnOnce(&mut laiath_multicard::control::McRuntime<laiath_multicard::control::RankBackend>) -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        let mut g = MC_RT.lock().map_err(|_| anyhow::anyhow!("multicard runtime mutex poisoned"))?;
        if g.as_ref().is_some_and(|rt| rt.is_failed()) {
            eprintln!("[multicard] runtime failed earlier: re-creating it");
            *g = None;
            MC_SLOT_OPEN.store(false, Ordering::SeqCst);
            mc_flush_radix();
        }
        if g.is_none() {
            // Entries of an earlier runtime name GDN pool slots and KV blocks that no longer exist.
            mc_flush_radix();
            let rt = mc_build_runtime(state)?;
            mc_install_gdn_hook(state, &rt);
            *g = Some(rt);
            MC_SLOT_OPEN.store(false, Ordering::SeqCst);
        }
        let rt = g.as_mut().expect("runtime built above");
        let r = f(rt);
        mc_trace(state, rt);
        r
    }

    /// Runs `f` on the runtime only when it is built and healthy (finalize must not build one just to read it).
    #[cfg(feature = "multicard")]
    fn mc_with_live<R>(
        f: impl FnOnce(&mut laiath_multicard::control::McRuntime<laiath_multicard::control::RankBackend>) -> R,
    ) -> Option<R> {
        let mut g = MC_RT.lock().ok()?;
        g.as_mut().filter(|rt| !rt.is_failed()).map(f)
    }

    /// Drops the runtime (workers shut down); the next call re-creates it. No `gpu.reset()` (RT-28).
    #[cfg(feature = "multicard")]
    pub(super) fn mc_drop_runtime(site: &str) {
        eprintln!("[multicard] dropping the runtime after a fault at {site}; it is re-created by the next request");
        if let Ok(mut g) = MC_RT.lock() {
            *g = None;
        }
        MC_SLOT_OPEN.store(false, Ordering::SeqCst);
        {
            let mut s = mc_sess();
            s.rs = None;
            s.epoch = 0;
            s.inherited.clear();
        }
        mc_flush_radix();
    }

    /// `McCmd::SlotFree` to both workers for the session slot, when one is open. GDN snapshots the session still owns
    /// (no radix entry took them) and the rungs it inherited are released first.
    #[cfg(feature = "multicard")]
    pub(super) fn mc_slot_free(state: &Arc<EngineState>) {
        use laiath_multicard::control::McCmd;
        if !MC_SLOT_OPEN.swap(false, Ordering::SeqCst) {
            return;
        }
        let r = mc_call(state, |rt| {
            let mut ids: Vec<laiath_cache::GdnSlotId> = rt.session_snaps_take(MC_SLOT).into_iter().map(|(_, g)| g).collect();
            ids.extend(mc_sess().inherited.drain(..).map(|(_, g)| g));
            if !ids.is_empty() {
                rt.slot_cmd(McCmd::GdnRelease { slots: ids })?;
            }
            rt.slot_cmd(McCmd::SlotFree { slot: MC_SLOT })
        });
        match r {
            Ok(()) => mc_sess().epoch += 1,
            Err(e) => eprintln!("[multicard] SlotFree failed: {e:#}"),
        }
    }

    /// One `GdnSnapshot` of the live session state at `at` (the chunk end, or a position stashed mid-chunk). The slot
    /// id comes from the host ids, evicting radix snapshots when none is free; with nothing evictable the snapshot is
    /// skipped and counted (`snap_skipped`). The session keeps at most `mc_snap_cap()` snapshots (lowest position out).
    #[cfg(feature = "multicard")]
    fn mc_capture_snapshot(state: &Arc<EngineState>, at: usize) -> anyhow::Result<()> {
        use laiath_multicard::control::McCmd;
        let tree = mc_sess().tree.clone();
        mc_call(state, |rt| {
            if rt.session_mirror(MC_SLOT).snaps.iter().any(|(p, _)| *p == at) || mc_sess().inherited.iter().any(|(p, _)| *p == at) {
                return Ok(());
            }
            // The evict closure only calls the tree (which pushes into the release queue); no coordinator lock is held.
            let id = rt.gdn_alloc(&mut || {
                tree.as_ref().is_some_and(|t| t.evict_one_lru(laiath_cache::radix::ResourceKind::GdnSlots))
            })?;
            let Some(id) = id else {
                MC_SNAP_SKIPPED.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            };
            if let Err(e) = rt.slot_cmd(McCmd::GdnSnapshot { slot: MC_SLOT, at, gdn_slot: id }) {
                let _ = rt.slot_cmd(McCmd::GdnRelease { slots: vec![id] });
                return Err(e);
            }
            // Cap: the lowest position (own or inherited) goes first.
            loop {
                let own = rt.session_mirror(MC_SLOT).snaps.clone();
                let inh = mc_sess().inherited.clone();
                if own.len() + inh.len() <= mc_snap_cap() {
                    return Ok(());
                }
                let lo_own = own.iter().min_by_key(|(p, _)| *p).copied();
                let lo_inh = inh.iter().min_by_key(|(p, _)| *p).copied();
                match (lo_own, lo_inh) {
                    (Some((po, go)), Some((pi, _))) if po < pi => rt.drop_session_snap(MC_SLOT, go)?,
                    (Some((po, _)), Some((pi, gi))) if po >= pi => {
                        mc_sess().inherited.retain(|(_, g)| *g != gi);
                        rt.slot_cmd(McCmd::GdnRelease { slots: vec![gi] })?;
                    }
                    (Some((_, go)), None) => rt.drop_session_snap(MC_SLOT, go)?,
                    (None, Some((_, gi))) => {
                        mc_sess().inherited.retain(|(_, g)| *g != gi);
                        rt.slot_cmd(McCmd::GdnRelease { slots: vec![gi] })?;
                    }
                    _ => return Ok(()),
                }
            }
        })
    }

    /// Prefills `tokens` at the session's position on both cards, advances the driver session, and takes the radix
    /// snapshot of this span: at the chunk end when it is at or below the persist length, or at the persist length
    /// when that falls inside the span (stashed by the worker). Returns rank 0's last-row logits.
    #[cfg(feature = "multicard")]
    fn mc_prefill_span(state: &Arc<EngineState>, slot: &mut RequestSlot, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        use laiath_multicard::control::{advance_driver_session, StepOpts};
        let pos0 = slot.session.pos;
        let end = pos0 + tokens.len();
        anyhow::ensure!(end <= state.max_ctx, "multicard: prefill of {} tokens at pos {pos0} exceeds max_ctx {}", tokens.len(), state.max_ctx);
        let persist = slot.radix_persist_len.min(slot.radix_insert_tokens.len());
        let want_snap = slot.radix_match.is_some() && !slot.radix_disabled;
        let snap_at = if !want_snap {
            None
        } else if end <= persist {
            Some(end)
        } else if pos0 < persist {
            Some(persist)
        } else {
            None
        };
        let opts = StepOpts { snap_at: snap_at.filter(|p| *p < end), ..StepOpts::default() };
        let step = mc_call(state, |rt| rt.prefill(MC_SLOT, tokens, pos0, opts))?;
        MC_SLOT_OPEN.store(true, Ordering::SeqCst);
        if let Err(e) = advance_driver_session(&mut slot.session, &step, tokens) {
            mc_drop_runtime("prefill session position mismatch");
            return Err(e);
        }
        if let Some(at) = snap_at {
            mc_capture_snapshot(state, at)?;
        }
        Ok(step.out.logits)
    }

    /// Radix hit on the first prefill call of a request (plan 5.1): the matched entry's coordinator block ids seed the
    /// slot (shared head blocks `inc_ref`'d, a copy-on-write tail block with the entry's tail copied by `BlockCopy`),
    /// `GdnRestore` loads the snapshot at `snap_pos` into the live state on both cards, the deeper rungs are
    /// inherited with `gdn_inc_ref`, and the suffix `prompt[snap_pos..]` is prefilled from pos0 = snap_pos in
    /// scheduler-sized windows. Rule for the restored position and PLE history: the workers keep them in host maps keyed
    /// by the pool slot id (written by `GdnSnapshot`, replicated on both ranks), `GdnRestore` sets the worker's
    /// session position and history from them, and every later `Prefill` is checked against the driver's position
    /// by `advance_driver_session`, so a wrong snapshot position fails the request instead of corrupting it.
    /// Returns `(tokens the scheduler advances by, rank 0 last-row logits)`.
    #[cfg(feature = "multicard")]
    fn mc_radix_hit_prefill(state: &Arc<EngineState>, slot: &mut RequestSlot) -> anyhow::Result<(usize, Vec<f32>)> {
        use laiath_multicard::control::McCmd;
        let snap_pos = slot.radix_snap_pos.ok_or_else(|| anyhow::anyhow!("mc_radix_hit_prefill: no radix snapshot position"))?;
        let entry = slot
            .radix_match
            .as_ref()
            .and_then(|m| m.entry.clone())
            .ok_or_else(|| anyhow::anyhow!("radix hit at {snap_pos} without a matched entry"))?;
        let gdn_from = entry
            .gdn_slot_ids
            .iter()
            .find(|(p, _)| *p == snap_pos)
            .map(|(_, g)| *g)
            .ok_or_else(|| anyhow::anyhow!("radix hit at {snap_pos}: the entry holds no resident GDN snapshot at that position"))?;
        let layer0: Vec<laiath_cache::memory::BlockId> = entry.block_refs.first().cloned().unwrap_or_default();
        let page = laiath_multicard::memory::PAGE;
        anyhow::ensure!(entry.page_size as usize == page, "radix hit: entry page size {} != {page}", entry.page_size);
        let (head_n_full, tail) = (snap_pos / page, snap_pos % page);
        anyhow::ensure!(
            layer0.len() >= head_n_full + usize::from(tail > 0),
            "radix hit at {snap_pos}: the entry names {} blocks, {} are needed",
            layer0.len(),
            head_n_full + usize::from(tail > 0)
        );
        let full_prompt = real_tokens_from_radix_key_view(&slot.radix_insert_tokens, &slot.pending_images);
        let full_len = full_prompt.len();
        anyhow::ensure!(full_len > snap_pos, "radix hit at {snap_pos} covers the whole prompt ({full_len} tokens)");

        // The runtime must exist (and own the id space) before ids are seeded into it.
        mc_call(state, |_| Ok(()))?;
        let (rs, epoch) = {
            let s = mc_sess();
            (s.rs.clone().ok_or_else(|| anyhow::anyhow!("multicard runtime has no block-id space"))?, s.epoch)
        };

        // This session's references: one `inc_ref` per shared head block, one new block for the COW tail.
        let (ids, cow): (Vec<laiath_cache::memory::BlockId>, Option<(usize, usize)>) = {
            let mut guard = state.coord.lock().map_err(|_| anyhow::anyhow!("coord poisoned"))?;
            let tree = guard.radix_tree().cloned();
            let mut got: Vec<laiath_cache::memory::BlockId> = Vec::new();
            for &b in &layer0[..head_n_full] {
                if let Err(e) = guard.pool_mut().inc_ref(b) {
                    for &p in &got {
                        let _ = guard.pool_mut().free(p);
                    }
                    anyhow::bail!("radix hit: inc_ref shared block {b}: {e:?}");
                }
                got.push(b);
            }
            let mut cow = None;
            if tail > 0 {
                match guard.alloc_n_with_evict(1, tree.as_deref()) {
                    Ok(v) => {
                        cow = Some((layer0[head_n_full] as usize, v[0] as usize));
                        got.push(v[0]);
                    }
                    Err(e) => {
                        for &p in &got {
                            let _ = guard.pool_mut().free(p);
                        }
                        anyhow::bail!("radix hit: COW tail block alloc failed: {e:?}");
                    }
                }
            }
            (got, cow)
        };
        rs.ids.seed_owned(MC_SLOT, epoch, ids);
        // From here the slot is open: any failure frees it (ids, snapshots, inherited rungs) through `mc_slot_free`.
        MC_SLOT_OPEN.store(true, Ordering::SeqCst);

        // Rungs of the matched entry up to and including the restored tip, highest first, up to the session cap. The
        // tip is inherited too (single-card `seed_from_matched` keeps `p <= matched_len` with snap_pos protected), so
        // the entry this request writes at finalize still carries it; without it the insert drops the old entry's
        // tip and the next identical request misses.
        let mut inherit: Vec<(usize, laiath_cache::GdnSlotId)> =
            entry.gdn_slot_ids.iter().filter(|(p, _)| *p > 0 && *p <= snap_pos).copied().collect();
        inherit.sort_by_key(|(p, _)| std::cmp::Reverse(*p));
        inherit.truncate(mc_snap_cap());
        mc_call(state, |rt| {
            rt.slot_cmd(McCmd::GdnRestore { slot: MC_SLOT, from: gdn_from })?;
            if let Some((src, dst)) = cow {
                rt.slot_cmd(McCmd::BlockCopy { src, dst })?;
            }
            for (pos, g) in &inherit {
                rt.gdn_inc_ref(*g)?;
                mc_sess().inherited.push((*pos, *g));
            }
            Ok(())
        })?;
        slot.session.pos = snap_pos;
        slot.actual_prefill_tokens = (full_len - snap_pos) as u32;
        let chunk = state.scheduler.lock().expect("scheduler poisoned").prefill_chunk_size().max(1);
        let mut logits = Vec::new();
        for window in full_prompt[snap_pos..].chunks(chunk) {
            logits = mc_prefill_span(state, slot, window)?;
        }
        Ok((full_len, logits))
    }

    /// Entry block refs of a finished 2-card session (finalize): the first `ceil(persist / page)` coordinator ids of
    /// the slot, one fresh `inc_ref` each for the entry (the session's own references are freed by `SlotFree`).
    /// Empty when the slot holds fewer blocks (runtime rebuilt): the entry is then not inserted with KV.
    #[cfg(feature = "multicard")]
    pub(super) fn mc_finalize_block_refs(
        state: &Arc<EngineState>,
        persist_token_len: usize,
    ) -> (Vec<Vec<laiath_cache::memory::BlockId>>, u32, usize) {
        let page = laiath_multicard::memory::PAGE;
        let none = (Vec::new(), page as u32, 0usize);
        let n = persist_token_len.div_ceil(page);
        if n == 0 || !MC_SLOT_OPEN.load(Ordering::SeqCst) {
            return none;
        }
        let (rs, epoch) = {
            let s = mc_sess();
            (s.rs.clone(), s.epoch)
        };
        let Some(ids) = rs.and_then(|rs| rs.ids.peek(MC_SLOT, epoch, n)) else { return none };
        let Ok(mut guard) = state.coord.lock() else { return none };
        let mut acquired: Vec<laiath_cache::memory::BlockId> = Vec::new();
        for &id in &ids {
            if let Err(e) = guard.pool_mut().inc_ref(id) {
                tracing::warn!("2-card radix insert inc_ref block_id={id} failed: {e:?}");
                for &p in &acquired {
                    let _ = guard.pool_mut().free(p);
                }
                return none;
            }
            acquired.push(id);
        }
        let n_fa = state.weights.layer_types.iter().filter(|t| matches!(t, laiath_cache::LayerType::FullAttention)).count();
        (vec![ids; n_fa.max(1)], page as u32, 2 * 2 * page)
    }

    /// The GDN snapshots the new entry takes (finalize): the session's own mirror and its inherited rungs, positions
    /// at or below the persist length, one per position (own wins), at most `mc_snap_cap()` (highest kept). The entry
    /// takes over their host references; every other id is released with `GdnRelease`.
    #[cfg(feature = "multicard")]
    pub(super) fn mc_finalize_gdn(persist_token_len: usize) -> Vec<(usize, laiath_cache::GdnSlotId)> {
        use laiath_multicard::control::McCmd;
        let Some(Ok(kept)) = mc_with_live(|rt| -> anyhow::Result<Vec<(usize, laiath_cache::GdnSlotId)>> {
            let own = rt.session_snaps_take(MC_SLOT);
            let inherited: Vec<(usize, laiath_cache::GdnSlotId)> = mc_sess().inherited.drain(..).collect();
            let mut kept: Vec<(usize, laiath_cache::GdnSlotId)> = Vec::new();
            let mut drop_ids: Vec<laiath_cache::GdnSlotId> = Vec::new();
            for (p, g) in own.into_iter().chain(inherited) {
                if p <= persist_token_len && !kept.iter().any(|(q, _)| *q == p) {
                    kept.push((p, g));
                } else {
                    drop_ids.push(g);
                }
            }
            kept.sort_by_key(|(p, _)| *p);
            while kept.len() > mc_snap_cap() {
                drop_ids.push(kept.remove(0).1);
            }
            if !drop_ids.is_empty() {
                rt.slot_cmd(McCmd::GdnRelease { slots: drop_ids })?;
            }
            Ok(kept)
        }) else {
            return Vec::new();
        };
        kept
    }

    #[cfg(feature = "multicard")]
    pub(super) fn mc_serving(state: &EngineState) -> bool {
        state.multicard_devices.is_some()
    }

    #[cfg(feature = "multicard")]
    pub(super) fn mc_run_prefill_chunk(
        state: &Arc<EngineState>,
        slots: &mut HashMap<ReqId, RequestSlot>,
        req_id: ReqId,
        token_ids: &[u32],
        replay: GroupReplay,
    ) -> Result<(), anyhow::Error> {
        anyhow::ensure!(replay == GroupReplay::Off, "multicard: prefill groups are not served in 2-card mode");
        let chunk_start = Instant::now();
        let slot = slots
            .get_mut(&req_id)
            .ok_or_else(|| anyhow::anyhow!("mc_run_prefill_chunk: req {req_id:?} not in slots"))?;
        // Refuse before any prefill what the 2-card decode refuses (same rule as `mc_run_decode_step`), so no prompt
        // is prefilled and no token is emitted for such a request. Logprobs are served (plan R16 / DA-8: rank 0 sees
        // the gathered full-vocabulary row).
        anyhow::ensure!(
            matches!(slot.sampling, Sampling::Greedy) && slot.grammar.is_none() && slot.allowed_token_ids.is_none(),
            "2-card decode serves greedy sampling only (no grammar or allowed ids)"
        );
        slot.prefill_chunk_count = slot.prefill_chunk_count.saturating_add(1);
        // A radix hit is served on the request's first call and replays the whole suffix there (the scheduler then
        // advances by the full prompt length, as the single-card hit path does).
        let (n_prefilled, logits) = if slot.radix_snap_pos.is_some() && slot.session.pos == 0 {
            match mc_radix_hit_prefill(state, slot) {
                Ok(r) => r,
                Err(e) => {
                    // Same rollback as the single-card hit setup failure: release the match lock, free the slot's
                    // blocks and snapshots, and let the scheduler re-emit the chunk (which then runs cold).
                    eprintln!("[multicard] radix hit failed (req {req_id:?}): {e:#}; the request is retried cold");
                    if let Some(ref mr) = slot.radix_match {
                        if release_radix_lock_for_cold_fallback(state, mr) {
                            slot.radix_match_unlocked_early = true;
                        }
                    }
                    slot.radix_snap_pos = None;
                    slot.warm_guard = None;
                    slot.actual_prefill_tokens = 0;
                    slot.session.pos = 0;
                    mc_slot_free(state);
                    return Err(e);
                }
            }
        } else {
            (token_ids.len(), mc_prefill_span(state, slot, token_ids)?)
        };
        let chunk_elapsed_ms = chunk_start.elapsed().as_millis() as u64;
        {
            let mut sched = state.scheduler.lock().expect("scheduler poisoned");
            sched.on_prefill_complete(req_id, n_prefilled);
            sched.on_prefill_chunk_timing(req_id, chunk_elapsed_ms);
        }
        let post = state
            .scheduler
            .lock()
            .expect("scheduler poisoned")
            .get_request(req_id)
            .map(|r| r.state)
            .unwrap_or(RequestState::Completed);
        if post == RequestState::Decoding {
            let slot = slots.get_mut(&req_id).expect("slot present");
            slot.prefill_ms = slot.t_prefill_start.elapsed().as_millis() as u64;
            slot.t_decode_start = Some(Instant::now());
            slot.last_prefill_logits = Some(logits.clone());
            sample_first_decode_token(state, slots, req_id, logits);
        } else if post != RequestState::Completed && post != RequestState::Prefilling {
            anyhow::bail!("multicard: unexpected scheduler state {post:?} after a prefill chunk (MTP / spec are refused)");
        }
        Ok(())
    }

    #[cfg(feature = "multicard")]
    pub(super) fn mc_run_decode_step(
        state: &Arc<EngineState>,
        slots: &mut HashMap<ReqId, RequestSlot>,
        req_id: ReqId,
        input_token: u32,
    ) -> Result<(), ()> {
        use laiath_multicard::control::{advance_driver_session, StepOpts};
        let t_step = Instant::now();
        let slot = slots.get_mut(&req_id).ok_or(())?;
        slot.cb_decode_steps_total = slot.cb_decode_steps_total.saturating_add(1);
        if !matches!(slot.sampling, Sampling::Greedy) || slot.grammar.is_some() || slot.allowed_token_ids.is_some() {
            record_decode_error(
                slot,
                "multicard_decode",
                req_id,
                anyhow::anyhow!("2-card decode serves greedy sampling only (no grammar or allowed ids)"),
            );
            return Err(());
        }
        let pos = slot.session.pos;
        // Logprobs: rank 0 returns its gathered full-vocabulary row and the host computes log-softmax + top-k from it
        // (the token stays rank 0's argmax).
        let opts = StepOpts { want_logits: slot.want_logprobs, ..StepOpts::default() };
        let step = match mc_call(state, |rt| rt.decode(MC_SLOT, input_token, pos, opts)) {
            Ok(s) => s,
            Err(e) => {
                record_decode_error(slot, "multicard_decode", req_id, e);
                return Err(());
            }
        };
        if let Err(e) = advance_driver_session(&mut slot.session, &step, &[input_token]) {
            mc_drop_runtime("decode session position mismatch");
            record_decode_error(slot, "multicard_decode", req_id, e);
            return Err(());
        }
        let Some(raw) = step.out.next_token else {
            record_decode_error(slot, "multicard_decode", req_id, anyhow::anyhow!("rank 0 returned no token"));
            return Err(());
        };
        if slot.want_logprobs && step.out.logits.is_empty() {
            record_decode_error(slot, "multicard_decode", req_id, anyhow::anyhow!("rank 0 returned no logits row for logprobs"));
            return Err(());
        }
        let next_token = take_forced_think_close(slot).unwrap_or(raw);
        slot.generated_history.push(next_token);
        if !state.tokenizer.is_eos_like(next_token) {
            if slot.want_logprobs {
                // Same host computation as `sample_first_decode_token`.
                let row = &step.out.logits;
                let k = slot.top_logprobs_k as usize;
                let (logsumexp, mut top) = laiath_sampling::log_softmax_topk(row, k);
                let chosen_logprob = row.get(next_token as usize).map(|&l| l - logsumexp).unwrap_or(f32::NEG_INFINITY);
                top.truncate(k);
                top.retain(|&(_, lp)| lp.is_finite());
                emit_token_text_with_logprobs(&state.tokenizer, slot, next_token, TokenLogprobs { chosen_logprob, top });
            } else {
                emit_token_text(&state.tokenizer, slot, next_token);
            }
        }
        let scheduler_done = state.scheduler.lock().expect("scheduler poisoned").on_decode_complete(req_id, next_token);
        if scheduler_done {
            slot.finish_reason = if state.tokenizer.is_eos_like(next_token) {
                RFinishReasonVariant::Stop
            } else {
                RFinishReasonVariant::Length
            };
        }
        let dt_us = t_step.elapsed().as_micros() as u64;
        slot.decode_active_us = slot.decode_active_us.saturating_add(dt_us);
        let sys_a_before = state.sys_decode_active_us.fetch_add(dt_us, Ordering::Relaxed);
        let sys_t_before = state.sys_decode_tokens.fetch_add(1, Ordering::Relaxed);
        if slot.sys_decode_active_us_at_start.is_none() {
            slot.sys_decode_active_us_at_start = Some(sys_a_before);
            slot.sys_decode_tokens_at_start = Some(sys_t_before);
        }
        Ok(())
    }
