// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe batched MTP draft over M sessions (plan C-ROUND `draft_qwen4moe_batch`, WP-S1q5, D1 / D2 / D30).
//!
//! One draft step for all M sessions: the multi-session copy of `mtp_forward_qwen4moe` (`qwen4moe_mtp.rs`, the
//! `MtpNeed::Draft` body with the `LAIATH_Q4M_MTP_BATCHED2` hc route) over R = sum of the sessions' rows. Step 1 of a
//! round carries each session's catch-up rows (ragged, `toks.len()` = kept rows of its last verify, the leading rows
//! of a session only write head KV: they take the same row path and their stream output is unused); a chain step
//! carries one row per session. Every stage is ONE launch over all R rows (or all M session rows for the head);
//! there is no loop over sessions or rows around a kernel call (DA-1) and no serial fallback: a configuration
//! one of the entries cannot take returns `Err` (C-REFUSE), never a per-row path.
//!
//! The h input rows come from `Q4mSessState::hc_src` (`Batch(r)`: rows `r..r + n` of the shared stream scratch,
//! `Tail`: the session's prefill tail row): one `laiath_qwen4moe_multi_copy_f32` into a staging area and one d2d
//! copy into the scratch stream (the sources may be rows of that stream, so no direct gather). After the step every
//! session's `hc_src` is `Batch(row of its last row)`: the chain step's h row is that row of this step's output
//! stream (the block's own pre-mixer output, as `MtpOut::hc_out`).
//!
//! Descriptor arrays (per-session MTP block tables, row -> session, row -> position) live in the pinned
//! device-visible buffer `Q4mShared::desc` (allocated in `Q4mShared::new`), written once per step and read by the
//! `_sess` kernels.

#![cfg(feature = "sycl")]

use anyhow::{bail, ensure, Result};
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::qwen4moe as kd1;
use laiath_kernels::qwen4moe_mtp_moe::{laiath_qwen4moe_mtp_moe_q5k, MtpMoeScratch, Q5View, MTP_MOE_M_MAX, MTP_MOE_SHAPE};
use laiath_kernels::qwen4moe_mtp_rows::{laiath_qwen4moe_mtp_cat_rows, Q5kMrowMat, Q5K_MROW_M_MAX};

use crate::model::arch::qwen4moe_kv::{self, Qwen4MoeKv, KPOOL};
use crate::model::arch::qwen4moe_mtp::Qwen4MoeMtpHead;
use crate::model::mtp_qwen4moe::{Q4mHcSrc, Q4mSessState, Q4mShared, Q4M_BATCH_ROWS_MAX, Q4M_BATCH_SESS_MAX};
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{KQuantSoa, ModelWeights, Q5kSoaExperts};

use super::qwen4moe_attn::Qwen4MoeAttnScratch;
use super::qwen4moe_batch::Q4M_BATCH_LAUNCHES;
use super::qwen4moe_mtp::{mtp_moe_q5k_ok, q5k_mat, q5k_mrow_on, q5k_mrow_rows};
use super::qwen4moe_mtp_attn::{q5k, IDX_EPS, IDX_N_ROT, KV_STRIDE};
use super::qwen4moe_prefill::{check_rc, hc_a, upload, PinSlot, HC};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::hc_mix as k5;

/// One session of a batched draft step: `toks.len()` rows at head positions `pos0 ..`, the h rows named by
/// `st.hc_src` (`Batch(r)`: `toks.len()` consecutive rows from `r`; `Tail`: `toks.len() == 1`).
pub struct Q4mDraftEntry<'a> {
    pub gc: &'a mut GpuSessionCache,
    pub st: &'a mut Q4mSessState,
    pub toks: &'a [u32],
    pub pos0: usize,
}

/// Result of one batched draft step: the draft argmax per entry (its last row), the kernel calls this forward made
/// (`Q4M_BATCH_LAUNCHES` delta) and R = rows of the step.
#[derive(Clone, Debug)]
pub struct Q4mDraftOut {
    pub argmax: Vec<u32>,
    pub launches: u32,
    pub rows: u32,
}

/// Bytes of the descriptor area in the pinned buffer (see [`Desc`]).
pub(crate) const DESC_BYTES: usize = 2048;

/// Offsets (bytes) of the descriptor arrays inside the pinned buffer; `M <= 16`, `R <= 80`.
struct Desc {
    base: *mut u8,
}

impl Desc {
    const BT: usize = 0; // [M] *const i32, 8 B each (128 B)
    const NBLK: usize = 128; // [M] i32
    const ROW_SESS: usize = 192; // [R] i32
    const ROW_POS: usize = 512; // [R] i32
    const SESS_ROW0: usize = 832; // [M + 1] i32
    const END: usize = 904;

    fn bt(&self) -> *const *const i32 {
        unsafe { self.base.add(Self::BT) as *const *const i32 }
    }
    fn nblk(&self) -> *const i32 {
        unsafe { self.base.add(Self::NBLK) as *const i32 }
    }
    fn row_sess(&self) -> *const i32 {
        unsafe { self.base.add(Self::ROW_SESS) as *const i32 }
    }
    fn row_pos(&self) -> *const i32 {
        unsafe { self.base.add(Self::ROW_POS) as *const i32 }
    }
    fn sess_row0(&self) -> *const i32 {
        unsafe { self.base.add(Self::SESS_ROW0) as *const i32 }
    }
}

const _: () = assert!(Desc::END <= DESC_BYTES);
const _: () = assert!(Desc::NBLK >= Desc::BT + Q4M_BATCH_SESS_MAX * 8);
const _: () = assert!(Desc::ROW_SESS >= Desc::NBLK + Q4M_BATCH_SESS_MAX * 4);
const _: () = assert!(Desc::ROW_POS >= Desc::ROW_SESS + Q4M_BATCH_ROWS_MAX * 4);
const _: () = assert!(Desc::SESS_ROW0 >= Desc::ROW_POS + Q4M_BATCH_ROWS_MAX * 4);
const _: () = assert!(Desc::END >= Desc::SESS_ROW0 + (Q4M_BATCH_SESS_MAX + 1) * 4);

fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Counts every kernel call of this forward on the shared batch launch counter (DA-4).
struct Lc {
    start: u32,
}

impl Lc {
    fn new() -> Self {
        Self { start: Q4M_BATCH_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed) }
    }
    fn n(&self, k: u32) {
        Q4M_BATCH_LAUNCHES.fetch_add(k, std::sync::atomic::Ordering::Relaxed);
    }
    fn delta(&self) -> u32 {
        Q4M_BATCH_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed).wrapping_sub(self.start)
    }
}

/// One draft step for every entry (C-ROUND). See the module doc.
pub fn draft_qwen4moe_batch(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    gpu: &GpuDevice,
    entries: &mut [Q4mDraftEntry<'_>],
    sh: &mut Q4mShared,
) -> Result<Q4mDraftOut> {
    let m_sess = entries.len();
    ensure!(
        (1..=Q4M_BATCH_SESS_MAX).contains(&m_sess),
        "qwen4moe batch draft: {m_sess} sessions not in 1..={Q4M_BATCH_SESS_MAX}"
    );
    let rows: usize = entries.iter().map(|e| e.toks.len()).sum();
    ensure!(
        entries.iter().all(|e| !e.toks.is_empty()) && rows <= Q4M_BATCH_ROWS_MAX,
        "qwen4moe batch draft: {rows} rows (every entry needs >= 1) exceed Q4M_BATCH_ROWS_MAX={Q4M_BATCH_ROWS_MAX}"
    );
    let kvcfg = super::qwen4moe_batch::kv_for(weights)?;
    let Some(mut s) = sh.buf.qwen4moe_pf.take() else {
        bail!("qwen4moe batch draft: shared scratch has no qwen4moe_pf");
    };
    let r = body(weights, head, &kvcfg, gpu, entries, sh, &mut s, rows);
    if r.is_err() {
        // Launches of the failed step may still be queued; drain them before the next round touches the shared
        // pinned descriptor. The success path ends in a blocking argmax readback.
        gpu.sync();
    }
    sh.buf.qwen4moe_pf = Some(s);
    r
}

#[allow(clippy::too_many_arguments)]
fn body(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    kvcfg: &Qwen4MoeKv,
    gpu: &GpuDevice,
    entries: &mut [Q4mDraftEntry<'_>],
    sh: &mut Q4mShared,
    s: &mut crate::model::forward::qwen4moe_prefill::Qwen4MoePrefillScratch,
    rows: usize,
) -> Result<Q4mDraftOut> {
    let lc = Lc::new();
    let m_sess = entries.len();
    let hidden = weights.hidden_size;
    let wide = HC * hidden;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let layer = &head.layer;
    let Some(q4) = layer.qwen4moe.as_ref() else {
        bail!("qwen4moe batch draft: MTP block {} has no qwen4moe layer weights", head.blk);
    };
    let Some(fa) = layer.fa.as_ref() else {
        bail!("qwen4moe batch draft: MTP block {} has no FA weights", head.blk);
    };
    // Every kernel row cap this step calls, against R (the entries refuse; no split into smaller launches).
    for (name, cap) in [
        ("Q5K_MROW_M_MAX", Q5K_MROW_M_MAX),
        ("HC_MIX_MROW_MAX", kd1::HC_MIX_MROW_MAX),
        ("MTP_MOE_M_MAX", MTP_MOE_M_MAX),
        // The step calls the `_sess` glue / indexer entries (KB5), whose row cap is BATCH_ATTN_ROWS_MAX, not the
        // solo `fa_verify_glue` cap FA_VERIFY_GLUE_M_MAX.
        ("BATCH_ATTN_ROWS_MAX", laiath_kernels::qwen4moe_batch_attn::BATCH_ATTN_ROWS_MAX),
    ] {
        ensure!(rows <= cap, "qwen4moe batch draft: {rows} rows exceed the kernel row cap {name}={cap}");
    }
    ensure!(
        q5k_mrow_on() && hidden % 256 == 0 && (HC, hidden, s.low_rank) == kd1::HC_MIX_DECODE_SHAPE,
        "qwen4moe batch draft: needs the Q5_K m-row route (LAIATH_Q4M_MTP_BATCHED, LAIATH_PREFILL_SOA_KQ*) and the hc mix shape"
    );
    ensure!(s.lo.len() >= rows * s.low_rank && s.res.len() >= rows * wide, "qwen4moe batch draft: stream scratch smaller than {rows} rows");

    // ---- per-session geometry: MTP KV slot, row descriptors (host) ----
    let mut sess_row0 = Vec::with_capacity(m_sess + 1);
    let mut row_sess = Vec::with_capacity(rows);
    let mut row_pos = Vec::with_capacity(rows);
    let mut ids: Vec<u32> = Vec::with_capacity(rows);
    let mut bts: Vec<*const i32> = Vec::with_capacity(m_sess);
    let mut nblk: Vec<i32> = Vec::with_capacity(m_sess);
    let mut max_ctx = 0usize;
    let first = entries[0].st.kv.slot();
    let (k_mut, v_mut, idx_mut, k_ro, v_ro, pool_rows, page) =
        (first.k_mut, first.v_mut, first.idx_mut, first.k_ro, first.v_ro, first.pool_rows, first.page);
    ensure!(page != 0 && page % KPOOL == 0, "qwen4moe batch draft: MTP page {page} is not a multiple of KPOOL");
    for (si, e) in entries.iter_mut().enumerate() {
        let n = e.toks.len();
        let ctx = e.st.kv.max_ctx;
        ensure!(ctx > 0 && e.pos0 + n <= ctx, "qwen4moe batch draft: session {si} rows [{}, {}) exceed the MTP KV max_ctx {ctx}", e.pos0, e.pos0 + n);
        let sl = e.st.kv.slot();
        ensure!(
            sl.k_mut == k_mut && sl.v_mut == v_mut && sl.idx_mut == idx_mut && sl.pool_rows == pool_rows && sl.page == page,
            "qwen4moe batch draft: session {si} head KV is not a slot of the shared MTP sub-pool"
        );
        // The head rows ride the trunk block table, which must already cover them (as `draft_call`).
        e.gc.ensure_paged_block_capacity_self(e.pos0 + n - 1)?;
        sess_row0.push(row_sess.len() as i32);
        for t in 0..n {
            row_sess.push(si as i32);
            row_pos.push((e.pos0 + t) as i32);
        }
        ids.extend_from_slice(e.toks);
        bts.push(sl.block_table);
        nblk.push(ctx.div_ceil(page) as i32);
        max_ctx = max_ctx.max(ctx);
    }
    sess_row0.push(rows as i32);

    // ---- descriptor arrays into the pinned device-visible buffer ----
    let pinbuf = &sh.desc;
    unsafe {
        pinbuf.write(Desc::BT, bytes_of(&bts));
        pinbuf.write(Desc::NBLK, bytes_of(&nblk));
        pinbuf.write(Desc::ROW_SESS, bytes_of(&row_sess));
        pinbuf.write(Desc::ROW_POS, bytes_of(&row_pos));
        pinbuf.write(Desc::SESS_ROW0, bytes_of(&sess_row0));
    }
    let desc = Desc { base: pinbuf.as_mut_ptr() };

    let buf = &mut sh.buf;
    let (emb, en, cat) = (&mut sh.emb, &mut sh.en, &mut sh.cat);
    ensure!(cat.len() >= rows * wide && en.len() >= m_sess * hidden && emb.len() >= rows * hidden, "qwen4moe batch draft: draft scratch too small");

    // ---- positions [3R] and the e(t) rows (host dequant as the trunk) ----
    // In-queue copies through the pinned verify staging buffer (`upload`, slots Pos / Emb, sized for
    // Q4M_BATCH_ROWS_MAX rows as the batch verify) instead of two blocking `copy_from_host` calls that drain the
    // queue (#323 bf2d3fb33). Reuse rule: the slots are rewritten only after a blocking readback (the previous draft
    // step's or verify's argmax readback; the error path drains with gpu.sync()), so the earlier copy out of them is
    // complete. Same bytes reach the same device buffers in the same queue order. `LAIATH_Q4M_VERIFY_PIN=0` restores
    // the blocking copies.
    let positions = [row_pos.clone(), row_pos.clone(), row_pos.clone()].concat();
    let e_rows = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        crate::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, &ids, hidden)?
    };
    {
        let need: usize = s.pin_sizes_rows(Q4M_BATCH_ROWS_MAX).iter().sum();
        if s.pin.as_ref().map_or(true, |p| p.size() < need) {
            if s.pin.is_some() {
                gpu.sync();
            }
            s.pin = Some(laiath_kernels::gpu::HostBuffer::new(need)?);
        }
    }
    let sizes = s.pin_sizes_rows(Q4M_BATCH_ROWS_MAX);
    upload(&mut s.pin, sizes, PinSlot::Pos, &buf.positions, &positions, true)?;
    upload(&mut s.pin, sizes, PinSlot::Emb, emb, &e_rows, true)?;

    // ---- h rows: sources (`hc_src`) -> staging in `cat` (one multi-copy) -> the scratch stream (one d2d) ----
    {
        let mut src: Vec<*const f32> = Vec::with_capacity(m_sess);
        let mut dst: Vec<*mut f32> = Vec::with_capacity(m_sess);
        let mut cnt: Vec<i32> = Vec::with_capacity(m_sess);
        let mut row0 = 0usize;
        for e in entries.iter() {
            let n = e.toks.len();
            match e.st.hc_src {
                Q4mHcSrc::Batch(r) => {
                    ensure!(r + n <= Q4M_BATCH_ROWS_MAX, "qwen4moe batch draft: h rows [{r}, {}) beyond the stream scratch", r + n);
                    src.push(unsafe { s.res.as_ptr().add(r * wide) });
                }
                Q4mHcSrc::Tail => {
                    ensure!(n == 1, "qwen4moe batch draft: a prefill-tail h source feeds one row, got {n}");
                    let Some(t) = e.st.hc_tail.as_ref() else { bail!("qwen4moe batch draft: Tail h source without hc_tail") };
                    src.push(t.as_ptr());
                }
                Q4mHcSrc::Unset => bail!("qwen4moe batch draft: session has no h row (hc_src unset)"),
            }
            dst.push(unsafe { cat.as_mut_ptr().add(row0 * wide) });
            cnt.push((n * wide) as i32);
            row0 += n;
        }
        check_rc("batch draft h gather", unsafe {
            laiath_kernels::qwen4moe_verify_commit::laiath_qwen4moe_multi_copy_f32(&src, &dst, &cnt)
        })?;
        lc.n(1);
        check_rc("batch draft h stage", unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                s.res.as_mut_ptr() as *mut u8, cat.as_ptr() as *const u8, (rows * wide * std::mem::size_of::<f32>()) as i64,
            )
        })?;
    }

    // ---- hnorm (grouped RMS per stream) of the h rows into `xn`, enorm + cat rows, eh_proj into the stream ----
    unsafe {
        hc_a(s, k5::HC_MODE_NORM_ONLY, std::ptr::null(), 0, head.hnorm.as_ptr(), std::ptr::null(), true, false, eps, 0, rows)?;
    }
    lc.n(1);
    check_rc("batch draft cat rows", unsafe {
        laiath_qwen4moe_mtp_cat_rows(
            emb.as_ptr(), head.enorm.as_ptr(), s.xn.as_ptr(), cat.as_mut_ptr(), rows as i32, HC as i32, hidden as i32, eps)
    })?;
    lc.n(1);
    {
        let Some(w) = q5k_mat(head.eh_proj_dtype, &head.eh_proj_kq_soa, s.res.as_mut_ptr(), hidden) else {
            bail!("qwen4moe batch draft: eh_proj is not a Q5_K SOA matrix (no per-row alternative)");
        };
        // 4 hc streams per row: 4R <= 320 = Q5K_MROW_ROWS_MAX rows in ONE launch (KB8), weights read once.
        q5k_mrow_rows("batch draft eh_proj q5k mrow", [w, Q5kMrowMat::NONE, Q5kMrowMat::NONE], cat.as_ptr(), rows * HC, 2 * hidden)?;
        lc.n(1);
    }

    // ---- attention-side hc mix (NORM_ONLY, inject) of the 4-stream rows into `scratch` ----
    let w8 = |w: &crate::model::arch::qwen4moe::HcWeight| w.q8();
    let (Some(ai), Some(ad), Some(au), Some(fi), Some(fd), Some(fu), Some(hd), Some(hu)) = (
        w8(&q4.hc_attn_inject), w8(&q4.hc_attn_down), w8(&q4.hc_attn_up), w8(&q4.hc_ffn_inject), w8(&q4.hc_ffn_down),
        w8(&q4.hc_ffn_up), w8(&head.hc_head_down), w8(&head.hc_head_up),
    ) else {
        bail!("qwen4moe batch draft: block {} hc weights are not Q8_0 (LAIATH_Q4M_MTP_HC_Q8=0 has no m-row kernel)", head.blk);
    };
    let np = std::ptr::null::<f32>();
    let mix = |mode: i32, block_out: *const f32, p: usize, gamma: *const f32, inj: Option<(*const u16, *const i8)>,
               dn: (*const u16, *const i8), up: (*const u16, *const i8), out: *mut f32, inj_out: bool| -> i32 {
        let inj = inj.unwrap_or((std::ptr::null(), std::ptr::null()));
        let inj_o = if inj_out { s.inj[1 - p].as_mut_ptr() } else { std::ptr::null_mut() };
        unsafe {
            kd1::laiath_qwen4moe_hc_mix_mrow_q8(
                mode, rows as i32, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), gamma, inj.0, inj.1, dn.0, dn.1, up.0,
                up.1, s.lo.as_mut_ptr(), out, inj_o, HC as i32, hidden as i32, s.low_rank as i32, eps,
            )
        }
    };
    check_rc("batch draft attn hc mix", mix(k5::HC_MODE_NORM_ONLY, np, 0, layer.attn_norm.as_ptr(), Some(ai), ad, au, buf.scratch.as_mut_ptr(), true))?;
    lc.n(1);

    // ---- FA + indexer on the block's own layer over every session's own head KV (KB5 `_sess` entries) ----
    {
        // The sparse FA reads the f32 buffers only; hide the bf16 shadows (as the solo draft and the trunk).
        let sb = buf.scratch_bf16.take();
        let ob = buf.attn_out_bf16.take();
        let r = fa_rows(
            weights, fa, q4, head.blk, kvcfg, gpu, &mut *buf, &desc, entries, rows, max_ctx, page,
            (k_mut, v_mut, idx_mut, k_ro, v_ro, pool_rows), &lc,
        );
        buf.scratch_bf16 = sb;
        buf.attn_out_bf16 = ob;
        r?;
    }

    // ---- FFN mix (COMBINE, inject) into `scratch2`, MoE (Q5_K routed + shared, expert union over all rows) ----
    let mixer_out: *const f32 = buf.attn_out.as_ptr();
    let moe_in = buf.scratch2.as_mut_ptr();
    check_rc("batch draft ffn hc mix", mix(k5::HC_MODE_COMBINE, mixer_out, 1, layer.post_attention_norm.as_ptr(), Some(fi), fd, fu, moe_in, true))?;
    lc.n(1);
    ensure!(mtp_moe_q5k_ok(&layer.moe), "qwen4moe batch draft: block {} MoE is not all-Q5_K (no per-row alternative)", head.blk);
    {
        let moe = &layer.moe;
        let sc = &mut sh.moe;
        ensure!(
            sc.matches(weights.n_experts, weights.n_experts_used, weights.intermediate_size, hidden)
                && (hidden, weights.intermediate_size, weights.n_experts, weights.n_experts_used) == MTP_MOE_SHAPE,
            "qwen4moe batch draft: MTP MoE scratch / shape does not match the model"
        );
        let kq = |v: &Option<KQuantSoa>| match v {
            Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) => Some(Q5View {
                d: d.as_ptr(), dmin: dmin.as_ptr(), sc: scales.as_ptr(), qh: qh.as_ptr(), qs: qs.as_ptr(),
            }),
            _ => None,
        };
        let ex = |v: &Q5kSoaExperts| Q5View {
            d: v.d.as_ptr(), dmin: v.dmin.as_ptr(), sc: v.scales.as_ptr(), qh: v.qh.as_ptr(), qs: v.qs.as_ptr(),
        };
        let (Some(gq), Some(uq), Some(dq)) =
            (moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref(), moe.down_exps_q5k_soa.as_ref())
        else {
            bail!("qwen4moe batch draft: no Q5_K SOA routed views");
        };
        let (Some(sg), Some(su), Some(sd)) = (kq(&moe.gate_shexp_kq_soa), kq(&moe.up_shexp_kq_soa), kq(&moe.down_shexp_kq_soa)) else {
            bail!("qwen4moe batch draft: no Q5_K SOA shared-expert views");
        };
        let scr = MtpMoeScratch {
            logits: sc.logits.as_mut_ptr(), idx: sc.topk_idx.as_mut_ptr(), wgt: sc.topk_wgt.as_mut_ptr(),
            sh_gate: sc.sh_gate.as_mut_ptr(), sh_up: sc.sh_up.as_mut_ptr(), sh_act: sc.sh_act.as_mut_ptr(),
            sh_scalar: sc.sh_scalar.as_mut_ptr(), act: sc.act.as_mut_ptr(), ctr: sc.ctr.as_mut_ptr(),
        };
        let rc = unsafe {
            laiath_qwen4moe_mtp_moe_q5k(
                [ex(gq), ex(uq), ex(dq)], [sg, su, sd], moe.gate_inp.as_ptr() as *const f32,
                moe.gate_inp_shexp.as_ptr() as *const f32, moe_in as *const f32, s.block_out.as_mut_ptr(), rows as i32, scr,
                hidden as i32, weights.intermediate_size as i32, weights.n_experts as i32, weights.n_experts_used as i32,
            )
        };
        check_rc("batch draft moe q5k", rc)?;
        lc.n(1);
    }

    // ---- head COMBINE + hc_head_* collapse of every row (res becomes the output stream, `mixed` the collapse) ----
    check_rc("batch draft head hc mix", mix(k5::HC_MODE_COMBINE, s.block_out.as_ptr(), 0, head.hc_head_norm.as_ptr(), None, hd, hu, s.mixed.as_mut_ptr(), false))?;
    lc.n(1);

    // ---- last row of every session -> compact [M, hidden] (one multi-copy), draft head over M rows (one launch) ----
    {
        let mut src: Vec<*const f32> = Vec::with_capacity(m_sess);
        let mut dst: Vec<*mut f32> = Vec::with_capacity(m_sess);
        let cnt = vec![hidden as i32; m_sess];
        for si in 0..m_sess {
            let last = sess_row0[si + 1] as usize - 1;
            src.push(unsafe { s.mixed.as_ptr().add(last * hidden) });
            dst.push(unsafe { en.as_mut_ptr().add(si * hidden) });
        }
        check_rc("batch draft head rows gather", unsafe {
            laiath_kernels::qwen4moe_verify_commit::laiath_qwen4moe_multi_copy_f32(&src, &dst, &cnt)
        })?;
        lc.n(1);
    }
    let rc = unsafe {
        super::qwen4moe_draft_head::draft_head_subset_rows(
            weights, sh.draft_q4.as_deref(), en.as_ptr(), buf.argmax_out.as_mut_ptr(), vocab, hidden, head.special_tail_lo, m_sess,
        )
    };
    let Some(rc) = rc else {
        bail!("qwen4moe batch draft: no SOA Q8_0 m-row output weight view for the draft head (refused at batch boot)");
    };
    check_rc("batch draft LM head subset rows", rc)?;
    lc.n(1);
    let mut a = vec![0i32; m_sess];
    buf.argmax_out.copy_to_host(&mut a)?;

    // The chain step's h row of session s is its last row of this step's output stream.
    for (si, e) in entries.iter_mut().enumerate() {
        e.st.hc_src = Q4mHcSrc::Batch(sess_row0[si + 1] as usize - 1);
    }
    Ok(Q4mDraftOut { argmax: a.into_iter().map(|v| v as u32).collect(), launches: lc.delta(), rows: rows as u32 })
}

/// The FA layer of the draft over R rows of M sessions: Q+gate / K / V in one `q5k_mrow` launch, split + norm/RoPE +
/// the K/V pool writes in one `fa_verify_glue_sess` launch, indexer + sparse FA in one `idx_attn_mrow2_sess` call,
/// gate + output projection in two launches (the o_proj under the row-invariant scope: one grid-split launch for any R).
#[allow(clippy::too_many_arguments)]
fn fa_rows(
    weights: &ModelWeights,
    fa: &crate::model::weights::FaWeights,
    q4: &crate::model::arch::qwen4moe::Qwen4MoeLayerWeights,
    blk: usize,
    kv: &Qwen4MoeKv,
    gpu: &GpuDevice,
    buf: &mut crate::model::scratch::ScratchBuffers,
    desc: &Desc,
    entries: &[Q4mDraftEntry<'_>],
    rows: usize,
    max_ctx: usize,
    page: usize,
    pools: (*mut u16, *mut u16, *mut u16, *const u16, *const u16, i32),
    lc: &Lc,
) -> Result<()> {
    let (k_mut, v_mut, idx_mut, k_ro, v_ro, pool_rows) = pools;
    let m_sess = entries.len();
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        bail!("qwen4moe batch draft: block {blk} has no indexer weights");
    };
    ensure!(fa.attn_gate.is_none() && weights.hadamard.is_none(), "qwen4moe batch draft: separate attn_gate / Hadamard FA has no batch kernel");
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let hidden = weights.hidden_size;
    let rope_fa = weights.config.rope.fa;
    ensure!(
        n_kv * head_dim == KV_STRIDE as usize
            && (head_dim, rope_fa.dim_count as usize) == kd1::FA_DECODE_GLUE_SHAPE
            && hidden % 256 == 0
            && kd1::idx_attn_decode_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim, kv.top_k / KPOOL).is_none(),
        "qwen4moe batch draft: block {blk} FA shape / context is outside the batch kernels"
    );
    let (qg_dim, kv_dim, o_dim) = (n_heads * head_dim * 2, n_kv * head_dim, n_heads * head_dim);
    ensure!(
        buf.fa_q_gate.len() >= rows * qg_dim && buf.fa_k.len() >= rows * kv_dim && buf.fa_v.len() >= rows * kv_dim
            && buf.scratch.len() >= rows * hidden,
        "qwen4moe batch draft: FA scratch smaller than {rows} rows"
    );
    let (Some(wq), Some(wk), Some(wv)) = (
        q5k(fa.attn_q_dtype, &fa.attn_q_kq_soa, buf.fa_q_gate.as_mut_ptr(), qg_dim),
        q5k(fa.attn_k_dtype, &fa.attn_k_kq_soa, buf.fa_k.as_mut_ptr(), kv_dim),
        q5k(fa.attn_v_dtype, &fa.attn_v_kq_soa, buf.fa_v.as_mut_ptr(), kv_dim),
    ) else {
        bail!("qwen4moe batch draft: block {blk} q/k/v are not Q5_K SOA matrices");
    };
    let page_i = page as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;

    check_rc("batch draft q5k_mrow q/k/v", unsafe {
        laiath_kernels::qwen4moe_mtp_rows::laiath_qwen4moe_q5k_mrow([wq, wk, wv], buf.scratch.as_ptr(), hidden as i32, rows as i32)
    })?;
    lc.n(1);
    {
        use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
        FA_Q_BF16.with(|c| c.set(false));
        FA_OUT_BF16.with(|c| c.set(false));
    }
    check_rc("batch draft fa_verify_glue_sess", unsafe {
        laiath_kernels::qwen4moe_batch_attn::laiath_qwen4moe_fa_verify_glue_sess(
            rows as i32, buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(), buf.fa_k.as_mut_ptr(),
            buf.fa_v.as_ptr(), fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(),
            buf.mrope_section.as_ptr(), k_mut, v_mut, desc.bt(), desc.nblk(), desc.row_sess(), 0, page_i, n_heads as i32,
            n_kv as i32, head_dim as i32, rope_fa.dim_count as i32, rope_fa.theta_base, 1e-6,
        )
    })?;
    lc.n(1);

    // Indexer group + sparse FA of all rows in one call; scratch sized for R rows (re-made when too small).
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let base = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured");
    let (nf, nu) = laiath_kernels::qwen4moe_batch_attn::idx_attn_mrow2_sess_scratch(base.max_ctx, Q4M_BATCH_ROWS_MAX);
    if base.mrow.as_ref().is_none_or(|(f, c)| f.len() < nf || c.len() < nu) {
        if base.mrow.is_some() {
            gpu.sync();
        }
        base.mrow = None;
        let ctr = gpu.alloc::<u32>(nu)?;
        ctr.copy_from_host(&vec![0u32; nu])?;
        base.mrow = Some((gpu.alloc::<f32>(nf)?, ctr));
    }
    let ld_s = laiath_kernels::qwen4moe_batch_attn::idx_attn_mrow2_sess_ld_s(base.max_ctx) as i32;
    let (scr, ctr) = base.mrow.as_ref().expect("mrow scratch");
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let rc = unsafe {
        use laiath_kernels::qwen4moe_idx_attn_mrow2::{IDX_MROW2_RPT, IDX_MROW2_SPLIT};
        laiath_kernels::qwen4moe_batch_attn::laiath_qwen4moe_idx_attn_mrow2_sess(
            rows as i32, buf.scratch.as_ptr(), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16, iq_norm.as_ptr(),
            ik_norm.as_ptr(), idx_mut, desc.bt(), desc.nblk(), desc.row_sess(), desc.row_pos(), desc.sess_row0(),
            m_sess as i32, 0, page_i, buf.fa_q.as_ptr(), k_ro, v_ro, KV_STRIDE, pool_rows, top_g, kv.n_q_heads as i32,
            n_kv as i32, hidden as i32, IDX_N_ROT, freq_base, IDX_EPS, scale, buf.fa_out.as_mut_ptr(), scr.as_mut_ptr(), ld_s,
            ctr.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT,
        )
    };
    if rc != 0 {
        bail!("qwen4moe batch draft: block {blk} idx_attn_mrow2_sess failed rc={rc} (rows {rows}, sessions {m_sess}, page {page})");
    }
    lc.n(1);
    for e in entries {
        for p in e.pos0..e.pos0 + e.toks.len() {
            qwen4moe_kv::note_query(p + 1, kv.top_k);
        }
    }

    // Gate + output projection: sigmoid-mul into gate_bf16, then ONE bf16-in K-quant projection over all rows.
    let gate_ok = buf.gate_bf16.as_ref().is_some_and(|b| b.len() >= rows * o_dim);
    // The solo draft's Tier A test (`qwen4moe_mtp_attn::gate_out_tail`): a bf16io o_proj kernel alone does not take
    // the Tier A arm, it also needs the attn_out_bf16 shadow, which the caller hid for this layer (as the solo does).
    let tier_a = crate::model::utils::has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa)
        && buf.attn_out_bf16.is_some()
        && gate_ok;
    ensure!(
        gate_ok
            && fa.attn_output_kq_soa.is_some()
            && crate::model::utils::has_bf16_matvec_input(fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa)
            && !tier_a
            && (rows * o_dim) % 64 == 0
            && buf.fa_gate.len() >= rows * o_dim
            && buf.fa_out.len() >= rows * o_dim
            && buf.attn_out.len() >= rows * hidden,
        "qwen4moe batch draft: block {blk} gate + output projection has no m-row arm (no per-row alternative)"
    );
    crate::model::layers::attention_qwen::DK2_GATE_DONE.with(|c| c.take());
    let gate_bf16 = buf.gate_bf16.as_ref().expect("checked").as_mut_ptr();
    check_rc("batch draft FA gate sigmoid-mul bf16out", unsafe {
        elementwise::laiath_esimd_sigmoid_mul_bf16out(buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), gate_bf16, (rows * o_dim) as i32)
    })?;
    lc.n(1);
    // Row-invariant scope: one grid-split launch for any R (rows equal the m = 1 call), never the wide DPAS arm.
    let _ri = crate::model::utils::RowInvariantMultiM::enter();
    check_rc("batch draft FA attn_output bf16in rows", unsafe {
        crate::model::utils::quant_matvec_bf16in_kq_m(
            fa.attn_output_dtype, &fa.attn_output_kq_soa, gate_bf16 as *const u16, buf.attn_out.as_mut_ptr(), hidden as i32,
            o_dim as i32, rows as i32,
        )
    })?;
    lc.n(1);
    Ok(())
}
