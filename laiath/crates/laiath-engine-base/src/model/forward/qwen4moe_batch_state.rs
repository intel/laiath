// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe batched round state: the per-round session pointer bundle (plan C-BUNDLE, WP-S1q4).
//!
//! One [`Bundle`] holds, in ONE pinned device-visible buffer written once per forward, every per-session / per-row
//! array the batched `_sess` kernel entries read (C-FFI): the row descriptor (`sess_row0`, `row_sess`, `row_pos`,
//! positions `[3R]`), per GDN layer the state / conv / lazy-log pointer arrays of `laiath_qwen4moe_gdn_core1_rows_lazy_sess`,
//! per FA layer the block-table pointers and block counts, the MTP block tables (draft) and the PLE conv in / out
//! pointers per row. The kernels read the arrays in place (pinned USM host memory, the same device-visible table
//! mechanism as `Q4mShared::issue_copies`), so the bundle needs no device-side copy at all: the single host write of
//! the whole bundle per forward is [`Bundle::build`] (DA-5). Every host loop in this file builds tables; none
//! encloses a kernel launch (DA-1).
//!
//! `layer` arguments are ABSOLUTE layer indices (`il` of the layer loop); the GDN / FA sub-index is derived with
//! `gc.sub_idx(il)` here.
//!
//! GDN conv state: the last row of a session writes its conv state to the session's twin buffer
//! (`Q4mSessState::conv_twin`, never the live buffer: the kernels refuse a written range overlapping `conv_in[0]`);
//! after the forward [`Bundle::apply_conv_swaps`] exchanges the live and twin handles on the host for every
//! committed layer of every session (no launch).

#![cfg(feature = "sycl")]

use std::sync::Mutex;

use anyhow::{anyhow, ensure, Result};
use laiath_kernels::gpu::HostBuffer;

use crate::model::arch::qwen4moe_ple::ple_state_elems;
use crate::model::mtp_qwen4moe::{Q4mShared, Q4M_BATCH_ROWS_MAX, Q4M_BATCH_SESS_MAX};
use crate::model::weights::{LayerType, ModelWeights};

use super::qwen4moe_attn::KvSlot;
use super::qwen4moe_batch::{count_launch, Q4mBatchRows, Q4mVerifyEntry};
use super::qwen4moe_verify::{LazyArgs, LazyLayer, VERIFY_M_MAX};

/// Pinned bundle buffers returned by dropped bundles, reused by the next forward (no allocation per round).
static BUNDLE_POOL: Mutex<Vec<HostBuffer>> = Mutex::new(Vec::new());

fn pool_take(pool: &Mutex<Vec<HostBuffer>>, bytes: usize) -> Result<HostBuffer> {
    {
        let mut g = pool.lock().map_err(|_| anyhow!("qwen4moe batch bundle: buffer pool poisoned"))?;
        if let Some(i) = g.iter().position(|b| b.size() >= bytes) {
            return Ok(g.swap_remove(i));
        }
    }
    // Round up to 64 KiB so a slightly larger later round reuses the same allocation.
    let cap = (bytes + 0xFFFF) & !0xFFFF;
    HostBuffer::new(cap).map_err(|e| anyhow!("qwen4moe batch bundle: pinned alloc of {cap} bytes: {e:?}"))
}

fn pool_put(pool: &Mutex<Vec<HostBuffer>>, b: HostBuffer) {
    if let Ok(mut g) = pool.lock() {
        g.push(b);
    }
}

/// Bump allocator over the bundle buffer (8-byte aligned sections).
struct Lay {
    at: usize,
}

impl Lay {
    fn take(&mut self, bytes: usize) -> usize {
        let o = self.at;
        self.at += (bytes + 7) & !7;
        o
    }
}

/// Write `data` at byte offset `off` of the pinned bundle buffer.
fn put<T: Copy>(hb: &HostBuffer, off: usize, data: &[T]) {
    let bytes = std::mem::size_of_val(data);
    debug_assert!(off + bytes <= hb.size());
    // SAFETY: `off + bytes <= hb.size()` by construction of the layout (checked above in debug builds, the layout
    // is computed from the same M / R / layer counts that size the buffer).
    unsafe { hb.write(off, std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes)) };
}

/// Device pointers for `laiath_qwen4moe_gdn_core1_rows_lazy_sess` of one GDN layer (C-FFI argument order).
#[derive(Clone, Copy)]
pub(crate) struct GdnSessView {
    pub(crate) conv_in: *const *const f32,
    pub(crate) conv_out: *const *mut f32,
    pub(crate) state_base: *const *mut f32,
    pub(crate) state_final: *const *mut f32,
    pub(crate) log_rd: *const *const f32,
    pub(crate) log_wr: *const *mut f32,
    pub(crate) n_rep: *const i32,
    pub(crate) log_off: *const i32,
    pub(crate) write_base: *const i32,
    pub(crate) sess_row0: *const i32,
    pub(crate) n_sess: i32,
    pub(crate) rows: i32,
}

/// Device pointers for the `_sess` FA glue / indexer entries of one FA layer (or of the MTP head: `draft_attn`).
#[derive(Clone, Copy)]
pub(crate) struct AttnSessView {
    pub(crate) block_tables: *const *const i32,
    pub(crate) n_blocks: *const i32,
    pub(crate) row_sess: *const i32,
    pub(crate) row_pos: *const i32,
    pub(crate) sess_row0: *const i32,
    /// `[3R]` positions (`row_pos` on the 3 rope axes).
    pub(crate) positions: *const i32,
    pub(crate) n_sess: i32,
    pub(crate) rows: i32,
}

/// Device pointers for `laiath_ple_mix_rows_snap_sess_f32`.
#[derive(Clone, Copy)]
pub(crate) struct PleSessView {
    pub(crate) conv_in: *const *const f32,
    pub(crate) conv_out: *const *mut f32,
    pub(crate) rows: i32,
}

/// Table offsets and host bookkeeping of one GDN layer.
struct GdnLayer {
    conv_in: usize,
    conv_out: usize,
    state_base: usize,
    state_final: usize,
    log_rd: usize,
    log_wr: usize,
    n_rep: usize,
    log_off: usize,
    write_base: usize,
    /// Per session: the layer's lazy handle and the launch args computed at build.
    lazy: Vec<LazyLayer>,
    args: Vec<LazyArgs>,
}

/// The per-round pointer bundle (see the module comment).
pub(crate) struct Bundle {
    hb: Option<HostBuffer>,
    m: usize,
    r: usize,
    /// Rows of each session (`n_s`), the `m` argument of its lazy commit.
    n_rows: Vec<usize>,
    sess_row0: usize,
    row_sess: usize,
    row_pos: usize,
    pos3: usize,
    ple_in: usize,
    ple_out: usize,
    mtp_bt: usize,
    mtp_nb: usize,
    /// Indexed by absolute layer index.
    gdn: Vec<Option<GdnLayer>>,
    fa: Vec<Option<(usize, usize)>>,
    /// Absolute GDN layers whose lazy commit succeeded (their conv twins swap in [`Bundle::apply_conv_swaps`]).
    committed: Vec<usize>,
}

impl Drop for Bundle {
    fn drop(&mut self) {
        if let Some(b) = self.hb.take() {
            pool_put(&BUNDLE_POOL, b);
        }
    }
}

/// Validate the C-ROWS descriptor against the sessions' row counts; returns (M, R).
fn check_rows(rows: &Q4mBatchRows, n_s: &[usize]) -> Result<(usize, usize)> {
    let m = n_s.len();
    ensure!((1..=Q4M_BATCH_SESS_MAX).contains(&m), "qwen4moe batch bundle: {m} sessions not in 1..={Q4M_BATCH_SESS_MAX}");
    ensure!(rows.sess_row0.len() == m + 1, "qwen4moe batch bundle: sess_row0 len {} != M+1 = {}", rows.sess_row0.len(), m + 1);
    let r = rows.sess_row0[m] as usize;
    ensure!(
        (1..=Q4M_BATCH_ROWS_MAX).contains(&r) && rows.row_sess.len() == r && rows.row_pos.len() == r,
        "qwen4moe batch bundle: R={r} rows (row_sess {}, row_pos {}) not in 1..={Q4M_BATCH_ROWS_MAX}",
        rows.row_sess.len(), rows.row_pos.len()
    );
    for (s, &n) in n_s.iter().enumerate() {
        ensure!(
            (1..=VERIFY_M_MAX).contains(&n) && (rows.sess_row0[s + 1] - rows.sess_row0[s]) as usize == n,
            "qwen4moe batch bundle: session {s} has {n} rows, descriptor says {}",
            rows.sess_row0[s + 1] - rows.sess_row0[s]
        );
    }
    Ok((m, r))
}

impl Bundle {
    /// Build the bundle of one batched verify forward: `entries` in round order (the order of `rows`). Every
    /// session's lazy GDN layers must be settled (no open verify: the caller `resolve_open`s them first), else Err.
    pub(crate) fn build(
        entries: &mut [Q4mVerifyEntry<'_>], weights: &ModelWeights, _sh: &mut Q4mShared, rows: &Q4mBatchRows,
    ) -> Result<Bundle> {
        let n_s: Vec<usize> = entries.iter().map(|e| e.ids.len()).collect();
        let (m, r) = check_rows(rows, &n_s)?;
        let g4 = weights.qwen4moe.as_ref().ok_or_else(|| anyhow!("qwen4moe batch bundle: model has no qwen4moe globals"))?;
        let n_layers = weights.layers.len();
        let (n_gdn, conv_len, page_ok) = {
            let gc = &*entries[0].gc;
            (gc.gdn_states.len(), gc.gdn_conv_states.first().map_or(0, |b| b.len()), gc.page_size != 0)
        };
        ensure!(page_ok, "qwen4moe batch bundle: paged KV required (page_size == 0)");
        ensure!(n_gdn > 0 && conv_len > 0, "qwen4moe batch bundle: session cache has no GDN layers");

        // ---- layout (depends only on M, R and the layer counts) ----
        let (p, i4) = (std::mem::size_of::<usize>(), std::mem::size_of::<i32>());
        let mut lay = Lay { at: 0 };
        let sess_row0 = lay.take((m + 1) * i4);
        let row_sess = lay.take(r * i4);
        let row_pos = lay.take(r * i4);
        let pos3 = lay.take(3 * r * i4);
        let ple_in = lay.take(r * p);
        let ple_out = lay.take(r * p);
        let mtp_bt = lay.take(m * p);
        let mtp_nb = lay.take(m * i4);
        let mut gdn: Vec<Option<GdnLayer>> = Vec::with_capacity(n_layers);
        let mut fa: Vec<Option<(usize, usize)>> = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            if weights.layers[il].layer_type == LayerType::Gdn {
                gdn.push(Some(GdnLayer {
                    conv_in: lay.take(r * p), conv_out: lay.take(r * p), state_base: lay.take(m * p),
                    state_final: lay.take(m * p), log_rd: lay.take(m * p), log_wr: lay.take(m * p),
                    n_rep: lay.take(m * i4), log_off: lay.take(m * i4), write_base: lay.take(m * i4),
                    lazy: Vec::with_capacity(m), args: Vec::with_capacity(m),
                }));
                fa.push(None);
            } else {
                gdn.push(None);
                fa.push(Some((lay.take(m * p), lay.take(m * i4))));
            }
        }
        let total = lay.at;
        let hb = pool_take(&BUNDLE_POOL, total)?;
        let mut b = Bundle {
            hb: Some(hb), m, r, n_rows: n_s, sess_row0, row_sess, row_pos, pos3, ple_in, ple_out,
            mtp_bt, mtp_nb, gdn, fa, committed: Vec::new(),
        };
        // On any Err below `b` drops and returns its buffer to the pool.

        // ---- descriptor (C-ROWS) ----
        {
            let hb = b.hb.as_ref().expect("set above");
            put(hb, sess_row0, &rows.sess_row0[..]);
            put(hb, row_sess, &rows.row_sess[..]);
            put(hb, row_pos, &rows.row_pos[..]);
            let pos3_host: Vec<i32> = [&rows.row_pos[..], &rows.row_pos[..], &rows.row_pos[..]].concat();
            put(hb, pos3, &pos3_host);
        }

        // ---- per-session tables ----
        let conv_elems = ple_state_elems(&g4.ple_params);
        let mut ple_in_h = vec![std::ptr::null::<f32>(); r];
        let mut ple_out_h = vec![std::ptr::null_mut::<f32>(); r];
        let mut mtp_bt_h = vec![std::ptr::null::<i32>(); m];
        let mut mtp_nb_h = vec![0i32; m];
        for (s, e) in entries.iter().enumerate() {
            let (r0, n) = (rows.sess_row0[s] as usize, b.n_rows[s]);
            // PLE conv chain: row 0 reads the live state, row t > 0 the slot t - 1; row t < n - 1 writes slot t, the
            // last row the live state in place (the solo `ple_mix_rows_snap` contract).
            let live = e.gc.ple_conv_state.as_ref().ok_or_else(|| anyhow!("qwen4moe batch bundle: session {s} has no ple_conv_state"))?;
            ensure!(live.len() == conv_elems, "qwen4moe batch bundle: session {s} ple_conv_state len {} != {conv_elems}", live.len());
            let slots = e.st.row_snaps.ple_slot_ptrs(n - 1, conv_elems).ok_or_else(|| {
                anyhow!("qwen4moe batch bundle: session {s} needs {} PLE snapshot slots (rows {n}), not allocated / too many", n - 1)
            })?;
            for t in 0..n {
                ple_in_h[r0 + t] = if t == 0 { live.as_ptr() } else { slots[t - 1] as *const f32 };
                ple_out_h[r0 + t] = if t + 1 < n { slots[t] } else { live.as_mut_ptr() };
            }
            // MTP head block table (draft view; valid for the draft rows of the same sessions).
            let sl = e.st.kv.slot();
            mtp_bt_h[s] = sl.block_table;
            mtp_nb_h[s] = e.st.kv.max_ctx.div_ceil(sl.page.max(1)) as i32;
        }
        {
            let hb = b.hb.as_ref().expect("set above");
            put(hb, ple_in, &ple_in_h);
            put(hb, ple_out, &ple_out_h);
            put(hb, mtp_bt, &mtp_bt_h);
            put(hb, mtp_nb, &mtp_nb_h);
        }

        // ---- per-layer tables ----
        for il in 0..n_layers {
            if b.gdn[il].is_some() {
                let mut ci = vec![std::ptr::null::<f32>(); r];
                let mut co = vec![std::ptr::null_mut::<f32>(); r];
                let mut sb = vec![std::ptr::null_mut::<f32>(); m];
                let mut sf = vec![std::ptr::null_mut::<f32>(); m];
                let mut lrd = vec![std::ptr::null::<f32>(); m];
                let mut lwr = vec![std::ptr::null_mut::<f32>(); m];
                let (mut nrep, mut loff, mut wbase) = (vec![0i32; m], vec![0i32; m], vec![0i32; m]);
                let mut lazy = Vec::with_capacity(m);
                let mut args = Vec::with_capacity(m);
                for (s, e) in entries.iter().enumerate() {
                    let (r0, n) = (rows.sess_row0[s] as usize, b.n_rows[s]);
                    let gc = &*e.gc;
                    let g = gc.sub_idx(il);
                    ensure!(
                        g < gc.gdn_states.len() && gc.gdn_conv_states[g].len() == conv_len,
                        "qwen4moe batch bundle: session {s} layer {il}: GDN state / conv shape differs from session 0"
                    );
                    let sn = e.st.row_snaps.layer(g);
                    let lz = sn.lazy.ok_or_else(|| anyhow!("qwen4moe batch bundle: session {s} layer {il}: lazy GDN commit not available"))?;
                    ensure!(
                        sn.n >= 1 && sn.n + 1 >= n && !sn.gdn[0].is_null(),
                        "qwen4moe batch bundle: session {s} layer {il}: {} snapshot slots allocated for {n} rows", sn.n
                    );
                    let a = lz.launch_args(n).ok_or_else(|| {
                        anyhow!("qwen4moe batch bundle: session {s} layer {il}: an earlier verify is still open (resolve_open first)")
                    })?;
                    // Row conv chain as `gdn_verify_rows_mrow`: t = 0 live, t > 0 slot t - 1; t < n - 1 writes slot t,
                    // the last row writes the session's twin (swapped with the live state by `apply_conv_swaps`).
                    ensure!(
                        e.st.conv_twin.len() == gc.gdn_conv_states.len() && e.st.conv_twin[g].len() == conv_len,
                        "qwen4moe batch bundle: session {s} layer {il}: conv twin missing or of another length"
                    );
                    let twin = e.st.conv_twin[g].as_mut_ptr();
                    for t in 0..n {
                        ci[r0 + t] = if t == 0 { gc.gdn_conv_states[g].as_ptr() } else { sn.conv[t - 1] as *const f32 };
                        co[r0 + t] = if t + 1 < n { sn.conv[t] } else { twin };
                    }
                    sb[s] = gc.gdn_states[g].as_mut_ptr();
                    sf[s] = sn.gdn[0];
                    lrd[s] = a.log_rd;
                    lwr[s] = a.log_wr;
                    nrep[s] = a.n_rep;
                    loff[s] = a.log_off;
                    wbase[s] = a.write_base;
                    lazy.push(lz);
                    args.push(a);
                }
                let hb = b.hb.as_ref().expect("set above");
                let gl = b.gdn[il].as_mut().expect("checked is_some");
                put(hb, gl.conv_in, &ci);
                put(hb, gl.conv_out, &co);
                put(hb, gl.state_base, &sb);
                put(hb, gl.state_final, &sf);
                put(hb, gl.log_rd, &lrd);
                put(hb, gl.log_wr, &lwr);
                put(hb, gl.n_rep, &nrep);
                put(hb, gl.log_off, &loff);
                put(hb, gl.write_base, &wbase);
                gl.lazy = lazy;
                gl.args = args;
            } else if let Some((bt_off, nb_off)) = b.fa[il] {
                let mut bts = vec![std::ptr::null::<i32>(); m];
                let mut nbs = vec![0i32; m];
                for (s, e) in entries.iter().enumerate() {
                    let slot = KvSlot::from_gc(il, &*e.gc)?;
                    ensure!(slot.page > 0, "qwen4moe batch bundle: session {s} layer {il}: page size 0");
                    bts[s] = slot.block_table;
                    nbs[s] = e.session.max_context.div_ceil(slot.page) as i32;
                }
                let hb = b.hb.as_ref().expect("set above");
                put(hb, bt_off, &bts);
                put(hb, nb_off, &nbs);
            }
        }
        Ok(b)
    }

    /// Bundle of one batched DRAFT step: only the descriptor and the MTP block tables (`draft_attn`), one
    /// `kvs[s]` per session in `rows` order (the heads bound to each session's `mtp_block_table_dev`).
    pub(crate) fn build_draft(
        kvs: &[&crate::model::mtp_qwen4moe::Qwen4MoeMtpKv], rows: &Q4mBatchRows,
    ) -> Result<Bundle> {
        let m = kvs.len();
        ensure!((1..=Q4M_BATCH_SESS_MAX).contains(&m), "qwen4moe batch bundle: {m} sessions not in 1..={Q4M_BATCH_SESS_MAX}");
        ensure!(rows.sess_row0.len() == m + 1, "qwen4moe batch bundle: sess_row0 len {} != M+1 = {}", rows.sess_row0.len(), m + 1);
        let r = rows.sess_row0[m] as usize;
        ensure!(
            (1..=Q4M_BATCH_ROWS_MAX).contains(&r) && rows.row_sess.len() == r && rows.row_pos.len() == r,
            "qwen4moe batch bundle: draft R={r} not in 1..={Q4M_BATCH_ROWS_MAX}"
        );
        let n_rows: Vec<usize> = (0..m).map(|s| (rows.sess_row0[s + 1] - rows.sess_row0[s]) as usize).collect();
        let (p, i4) = (std::mem::size_of::<usize>(), std::mem::size_of::<i32>());
        let mut lay = Lay { at: 0 };
        let sess_row0 = lay.take((m + 1) * i4);
        let row_sess = lay.take(r * i4);
        let row_pos = lay.take(r * i4);
        let pos3 = lay.take(3 * r * i4);
        let mtp_bt = lay.take(m * p);
        let mtp_nb = lay.take(m * i4);
        let hb = pool_take(&BUNDLE_POOL, lay.at)?;
        put(&hb, sess_row0, &rows.sess_row0[..]);
        put(&hb, row_sess, &rows.row_sess[..]);
        put(&hb, row_pos, &rows.row_pos[..]);
        let pos3_host: Vec<i32> = [&rows.row_pos[..], &rows.row_pos[..], &rows.row_pos[..]].concat();
        put(&hb, pos3, &pos3_host);
        let mut bts = vec![std::ptr::null::<i32>(); m];
        let mut nbs = vec![0i32; m];
        for (s, kv) in kvs.iter().enumerate() {
            let sl = kv.slot();
            bts[s] = sl.block_table;
            nbs[s] = kv.max_ctx.div_ceil(sl.page.max(1)) as i32;
        }
        put(&hb, mtp_bt, &bts);
        put(&hb, mtp_nb, &nbs);
        Ok(Bundle {
            hb: Some(hb), m, r, n_rows, sess_row0, row_sess, row_pos, pos3, ple_in: 0, ple_out: 0,
            mtp_bt, mtp_nb, gdn: Vec::new(), fa: Vec::new(), committed: Vec::new(),
        })
    }

    fn base(&self) -> *const u8 {
        self.hb.as_ref().expect("bundle buffer live").as_ptr()
    }

    fn at<T>(&self, off: usize) -> *const T {
        unsafe { self.base().add(off) as *const T }
    }

    /// Sessions in the round.
    pub(crate) fn n_sess(&self) -> usize {
        self.m
    }

    /// Rows in the round (R).
    pub(crate) fn rows(&self) -> usize {
        self.r
    }

    /// Pointer arrays of GDN layer `layer` (absolute layer index) for `laiath_qwen4moe_gdn_core1_rows_lazy_sess`.
    pub(crate) fn gdn(&self, layer: usize) -> GdnSessView {
        let g = self.gdn.get(layer).and_then(|g| g.as_ref()).unwrap_or_else(|| panic!("qwen4moe batch bundle: layer {layer} is not a GDN layer"));
        GdnSessView {
            conv_in: self.at(g.conv_in), conv_out: self.at(g.conv_out), state_base: self.at(g.state_base),
            state_final: self.at(g.state_final), log_rd: self.at(g.log_rd), log_wr: self.at(g.log_wr),
            n_rep: self.at(g.n_rep), log_off: self.at(g.log_off), write_base: self.at(g.write_base),
            sess_row0: self.at(self.sess_row0), n_sess: self.m as i32, rows: self.r as i32,
        }
    }

    /// Block tables / counts of FA layer `layer` (absolute layer index) and the row descriptor.
    pub(crate) fn attn(&self, layer: usize) -> AttnSessView {
        let (bt, nb) = self.fa.get(layer).copied().flatten().unwrap_or_else(|| panic!("qwen4moe batch bundle: layer {layer} is not an FA layer"));
        self.attn_view(bt, nb)
    }

    /// Block tables / counts of the MTP head pools (draft step; WP-S1q5) and the row descriptor.
    pub(crate) fn draft_attn(&self) -> AttnSessView {
        self.attn_view(self.mtp_bt, self.mtp_nb)
    }

    fn attn_view(&self, bt: usize, nb: usize) -> AttnSessView {
        AttnSessView {
            block_tables: self.at(bt), n_blocks: self.at(nb), row_sess: self.at(self.row_sess),
            row_pos: self.at(self.row_pos), sess_row0: self.at(self.sess_row0), positions: self.at(self.pos3),
            n_sess: self.m as i32, rows: self.r as i32,
        }
    }

    /// PLE conv in / out pointers per row (verify bundles only).
    pub(crate) fn ple(&self) -> PleSessView {
        assert!(self.ple_in != 0 || self.ple_out != 0, "qwen4moe batch bundle: no PLE view in a draft bundle");
        PleSessView { conv_in: self.at(self.ple_in), conv_out: self.at(self.ple_out), rows: self.r as i32 }
    }

    /// After the `_sess` GDN launch of layer `layer` (absolute index) returned `ok` (rc == 0): record every session's
    /// lazy verify (`LazyLayer::commit`) and remember the layer for [`Self::apply_conv_swaps`] (no launch).
    /// `ok == false`: no cell changes.
    pub(crate) fn commit_lazy(&mut self, layer: usize, ok: bool) -> Result<()> {
        if !ok {
            return Ok(());
        }
        let g = self.gdn.get(layer).and_then(|g| g.as_ref()).ok_or_else(|| anyhow!("qwen4moe batch bundle: layer {layer} is not a GDN layer"))?;
        ensure!(g.lazy.len() == self.m && g.args.len() == self.m, "qwen4moe batch bundle: layer {layer} lazy args not built");
        for s in 0..self.m {
            g.lazy[s].commit(self.n_rows[s], &g.args[s]);
        }
        self.committed.push(layer);
        Ok(())
    }

    /// Host swap of the live conv state and the twin the last rows wrote, for every committed layer of every session
    /// (an ownership exchange of equal-length plain buffers; no launch). Call once after the forward, whether it
    /// returned Ok or Err, so the live conv state of a committed layer is always the one its lazy verify wrote.
    pub(crate) fn apply_conv_swaps(&mut self, entries: &mut [Q4mVerifyEntry<'_>]) -> Result<()> {
        ensure!(entries.len() == self.m, "qwen4moe batch bundle: {} entries for {} sessions", entries.len(), self.m);
        for il in std::mem::take(&mut self.committed) {
            for e in entries.iter_mut() {
                let g = e.gc.sub_idx(il);
                ensure!(
                    g < e.gc.gdn_conv_states.len() && g < e.st.conv_twin.len() && g < e.st.conv_swapped.len(),
                    "qwen4moe batch bundle: layer {il}: no conv buffer pair to swap"
                );
                std::mem::swap(&mut e.gc.gdn_conv_states[g], &mut e.st.conv_twin[g]);
                e.st.conv_swapped[g] = !e.st.conv_swapped[g];
            }
        }
        Ok(())
    }
}
