// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Layer-lockstep decode, batched layer step (WP-LOCKSTEP-BATCH, plan.md 17/18): ONE layer application
//! over `m` co-batched decode rows (2..=16), each row bitwise equal to the solo m=1 decode.
//!
//! Op classes (C-ROWEXACT):
//! * (a) elementwise / rows-argument kernels (`rms`, clips, casts, sigmoid, mul, add): the SOLO kernel entry
//!   with the row count or element count scaled by `m`; proven per op by the U1 test below.
//! * (b) the K-split `laiath_matvec_f32_m` through `matvec_rows(.., ksplit = true)`, taken only where
//!   `matvec_k_split(m, nrows, ncols)` holds (router, sink, message-gate down projection); otherwise a
//!   per-row `laiath_matvec_f32` (class c).
//! * (c) per-row m=1 call on row i's slice: every q8 projection, the block / message `mix`, K/V conv, both
//!   post convs, `kv_write`, SDP, the gate forget / gain projections and the MoE when it needs >1 wave.
//!
//! Never used (not row-exact): the m-row `proj_q8`, `message_gate_rows`, `mix_rows`, `kv_write_rows`.
//!
//! Hidden state: each row's own `DecodeScratch` stays authoritative (`app_enter`, `body_begin`, `body_end`
//! and the cascade arm are untouched). Per application the rows' hidden vectors are gathered into
//! `LockstepScratch::h` by D2D copy, and the layer output is scattered back the same way.

use anyhow::{anyhow, ensure, Result};
use laiath_kernels::elementwise as ew;
use laiath_kernels::elementwise_q4_0 as ew0;
use laiath_kernels::gpu::{laiath_gpu_memcpy_d2d_async, DeviceBuffer, DeviceView, GpuDevice};
use std::ptr::{null, null_mut};

use super::attention::{self, SdpCall, HEAD_DIM, N_KV_HEADS, N_Q_HEADS, REL_DIM};
use super::config::Inkling2Config;
use super::driver::{
    alloc_buf, ck, clip_qk_rows, conv_kv, copy_f32, gate_apply_n, gate_fuse_off, gate_p, kv_write, matvec_k_split, matvec_rows, mix_cached, q8_matvec_dec_m, residual_add_n,
    rms_rows, DecodeScratch, GateP, H, MAX_BLOCKS, MAX_RANK, MAX_STATES, NKV, NQ, REL_N,
};
use super::forward::{self, App};
use super::kv::{self, Inkling2State, KvView};
use super::moe::{self, MoeScratch, SyncCount};
use crate::model::weights::ModelWeights;

/// Rows reserved by the lockstep scratch (= the cascade kernel's row limit).
pub(crate) const LOCKSTEP_CAP: usize = 16;

/// Whether a step over `n` rows takes the lockstep path: `false` for n < 2 (solo loop), `true` for
/// 2..=`LOCKSTEP_CAP`, an error beyond the cap (C-LSCRATCH: never a silent per-row path).
pub(crate) fn lockstep_rows(n: usize) -> Result<bool> {
    ensure!(n <= LOCKSTEP_CAP, "inkling2_loop: lockstep n {n} exceeds LockstepScratch cap {LOCKSTEP_CAP}");
    Ok(n >= 2)
}

/// Offsets (in f32) of the arena regions; every region is `[cap][width]` (planes `[k][cap][width]`).
#[derive(Clone, Copy)]
struct Lay {
    h: usize,
    hout: usize,
    res: usize,
    a: usize,
    aout: usize,
    x: usize,
    x2: usize,
    nm: usize,
    moe_out: usize,
    cv: usize,
    gout: usize,
    gf: usize,
    gg: usize,
    gt: usize,
    msg: usize,
    mixout: usize,
    rows: usize,
    cat: usize,
    cat_t: usize,
    hid: usize,
    q: usize,
    og: usize,
    gl: usize,
    gs: usize,
    gated: usize,
    kraw: usize,
    vraw: usize,
    kc: usize,
    vc: usize,
    vn: usize,
    taps: usize,
    rel: usize,
    sink: usize,
    rl: usize,
    total: usize,
}

impl Lay {
    fn new(cap: usize) -> Self {
        let mut t = 0usize;
        let mut take = |n: usize| {
            let o = t;
            t += n.div_ceil(16) * 16;
            o
        };
        let h = take(cap * H);
        let hout = take(cap * H);
        let res = take(cap * H);
        let a = take(cap * H);
        let aout = take(cap * H);
        let x = take(cap * H);
        let x2 = take(cap * H);
        let nm = take(cap * H);
        let moe_out = take(cap * H);
        let cv = take(cap * H);
        let gout = take(cap * H);
        let gf = take(cap * H);
        let gg = take(cap * H);
        let gt = take(cap * H);
        let msg = take(4 * cap * H);
        let mixout = take(3 * cap * H);
        let rows = take(3 * cap * H);
        let cat = take(2 * cap * H);
        let cat_t = take(2 * cap * H);
        let hid = take(cap * MAX_RANK);
        let q = take(cap * NQ);
        let og = take(cap * NQ);
        let gl = take(cap * NQ);
        let gs = take(cap * NQ);
        let gated = take(cap * NQ);
        let kraw = take(cap * NKV);
        let vraw = take(cap * NKV);
        let kc = take(cap * NKV);
        let vc = take(cap * NKV);
        let vn = take(cap * NKV);
        let taps = take(cap * 32);
        let rel = take(cap * REL_N);
        let sink = take(cap * N_Q_HEADS);
        let rl = take(cap * moe::N_EXPERT);
        let total = t;
        Self {
            h, hout, res, a, aout, x, x2, nm, moe_out, cv, gout, gf, gg, gt, msg, mixout, rows, cat, cat_t, hid, q, og, gl, gs, gated, kraw, vraw, kc,
            vc, vn, taps, rel, sink, rl, total,
        }
    }
}

/// Device scratch of the batched lockstep step (C-LSCRATCH): allocated once for `cap` rows, held by row 0's
/// `DecodeScratch`, no per-step allocation.
pub(crate) struct LockstepScratch {
    f: DeviceBuffer<f32>,
    /// `[2][cap][NQ]` bf16: q rows, then SDP output rows.
    bf: DeviceBuffer<u16>,
    /// `[cap]` per-row `log_tau` of the step.
    tau: DeviceBuffer<f32>,
    ones: DeviceBuffer<f32>,
    o: Lay,
    cap: usize,
    pub(crate) moe: MoeScratch,
    pub(crate) sync: SyncCount,
}

impl LockstepScratch {
    pub(crate) fn alloc(gpu: &GpuDevice, cap: usize) -> Result<Self> {
        ensure!(cap >= 1, "inkling2_loop lockstep: cap 0");
        let o = Lay::new(cap);
        let ones = alloc_buf::<f32>(gpu, NQ, "lockstep ones")?;
        ones.copy_from_host(&vec![1.0f32; NQ]).map_err(|e| anyhow!("inkling2_loop lockstep ones: {e:?}"))?;
        Ok(Self {
            f: alloc_buf::<f32>(gpu, o.total, "lockstep arena")?,
            bf: alloc_buf::<u16>(gpu, 2 * cap * NQ, "lockstep bf16")?,
            tau: alloc_buf::<f32>(gpu, cap, "lockstep tau")?,
            ones,
            o,
            cap,
            moe: MoeScratch::alloc(gpu, cap)?,
            sync: SyncCount::default(),
        })
    }

    /// Device bytes `alloc(gpu, cap)` allocates (RA-8); the `MoeScratch` term is `MoeScratch::device_bytes`.
    pub(crate) fn device_bytes(cap: usize) -> u64 {
        (Lay::new(cap).total * 4 + 2 * cap * NQ * 2 + cap * 4 + NQ * 4) as u64 + MoeScratch::device_bytes(moe::N_USED * cap)
    }

    /// Upload the per-row q / rel tau of this step: `log_tau(pos_i)`, the value `qkr_scales` gives a global
    /// application (`body_begin` uploads the same value into each row's own 4-float tau).
    pub(crate) fn upload_tau(&self, cfg: &Inkling2Config, poss: &[usize]) -> Result<()> {
        ensure!(poss.len() <= self.cap, "inkling2_loop lockstep: {} rows > cap {}", poss.len(), self.cap);
        let mut t = vec![1.0f32; self.cap];
        for (i, &p) in poss.iter().enumerate() {
            t[i] = attention::log_tau(p, cfg.log_scale_alpha, cfg.log_scale_floor);
        }
        self.tau.copy_from_host(&t).map_err(|e| anyhow!("inkling2_loop lockstep tau upload: {e:?}"))
    }

    fn p(&self, off: usize) -> *mut f32 {
        // SAFETY: every offset of `Lay` is inside the `o.total` allocation.
        unsafe { self.f.as_mut_ptr().add(off) }
    }
}

/// `dst = src` over `n` f32 by device copy (a bit copy; ordered with the next kernel on the queue).
unsafe fn d2d(dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
    unsafe { ck(laiath_gpu_memcpy_d2d_async(dst as *mut u8, src as *const u8, (n * 4) as i64), "lockstep d2d") }
}

/// `out[t][r] = w[r] . x[t]` for `m` rows: class (b) K-split `_m` entry where `matvec_k_split` holds, else the
/// m=1 `laiath_matvec_f32` per row (class c).
unsafe fn matvec_b(w: *const f32, x: *const f32, out: *mut f32, m: usize, nrows: usize, ncols: usize) -> Result<()> {
    unsafe {
        if matvec_k_split(m, nrows, ncols) {
            return ck(matvec_rows(w, x, out, m, nrows, ncols, true), "lockstep matvec rows");
        }
        for i in 0..m {
            ck(ew::laiath_matvec_f32(w, x.add(i * ncols), out.add(i * nrows), nrows as i32, ncols as i32), "lockstep matvec row")?;
        }
    }
    Ok(())
}

/// Test-only (S4 perf r7 C2): when set, the lockstep gate runs the forget / gain projections as per-row m=1
/// `laiath_matvec_f32` calls (HEAD) instead of one `laiath_matvec_f32_m` per weight.
#[cfg(test)]
pub(crate) static GATE_MROWS_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test-only (S4 perf r7 C4): when set, the global-layer conv taps run per row (`conv_kv`, HEAD) instead of one
/// `matvec_b` over the m rows.
#[cfg(test)]
pub(crate) static CONV_TAPS_M_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn gate_mrows_off() -> bool {
    #[cfg(test)]
    {
        GATE_MROWS_OFF.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[inline]
fn conv_taps_m_off() -> bool {
    #[cfg(test)]
    {
        CONV_TAPS_M_OFF.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Batched MessageGate over `m` rows (`h`, `msg`, `out`: `[m][H]`, `out` aliases neither input): the m=1
/// `message_gate` op sequence with the rows-argument forms; the `[2H] -> rank` down projection is class (b).
/// S4 perf r7: the `[m][2H]` input is one `rms_norm_mt_pair_ld` (C3; bitwise to rms x2 + transpose), the
/// forget / gain projections (`[H] x rank`, served by the t2d ncols-64 body) are one `laiath_matvec_f32_m` per
/// weight (C2; row t bitwise to the m=1 call into `gf + t*H`, K-T1 `matvec_f32_m_ncols64_matches_solo_rows`:
/// the m=1 and `_m` calls both take the t2d path, 64 B weight / 16 B output), and the tail is one
/// `message_gate_combine` (C3; bitwise to the 6-launch chain, K-U1).
unsafe fn message_gate_ls(ls: &LockstepScratch, m: usize, h: *const f32, msg: *const f32, g: &GateP, out: *mut f32, eps: f32) -> Result<()> {
    ensure!(g.rank <= MAX_RANK, "inkling2_loop: gate rank {} > {MAX_RANK}", g.rank);
    ensure!(m >= 1 && m <= ls.cap, "inkling2_loop: lockstep gate rows {m} outside 1..={}", ls.cap);
    let o = &ls.o;
    let (cat, cat_t, hid, gf, gg, gt) = (ls.p(o.cat), ls.p(o.cat_t), ls.p(o.hid), ls.p(o.gf), ls.p(o.gg), ls.p(o.gt));
    let n = m * H;
    unsafe {
        let ones = ls.ones.as_ptr();
        let fused = !gate_fuse_off();
        if fused {
            ck(ew::laiath_esimd_rms_norm_mt_pair_ld(h, msg, ones, cat_t, m as i32, H as i32, eps, (2 * H) as i32), "gate cat")?;
        } else {
            rms_rows(h, ones, cat, m, H, eps)?;
            rms_rows(msg, ones, cat.add(n), m, H, eps)?;
            ck(ew::laiath_transpose_htd_to_thd_f32(cat, cat_t, 2, m as i32, H as i32), "gate cat")?;
        }
        matvec_b(g.down, cat_t, hid, m, g.rank, 2 * H)?;
        if m > 1 && !gate_mrows_off() {
            ck(ew0::laiath_matvec_f32_m(g.forget, hid, gf, m as i32, H as i32, g.rank as i32), "gate forget m")?;
            ck(ew0::laiath_matvec_f32_m(g.gain, hid, gg, m as i32, H as i32, g.rank as i32), "gate gain m")?;
        } else {
            for i in 0..m {
                ck(ew::laiath_matvec_f32(g.forget, hid.add(i * g.rank), gf.add(i * H), H as i32, g.rank as i32), "gate forget")?;
                ck(ew::laiath_matvec_f32(g.gain, hid.add(i * g.rank), gg.add(i * H), H as i32, g.rank as i32), "gate gain")?;
            }
        }
        if fused {
            return ck(ew::laiath_inkling2_message_gate_combine_f32(gf, gg, h, msg, out, n as i32), "gate combine");
        }
        ck(ew::laiath_esimd_logit_softcap(gf, 1.0, n as i32), "gate tanh f")?;
        ck(ew::laiath_esimd_logit_softcap(gg, 1.0, n as i32), "gate tanh g")?;
        ck(ew::laiath_esimd_mul(gf, h, gt, n as i32), "gate f*h")?;
        ck(ew::laiath_esimd_mul(gg, msg, out, n as i32), "gate g*m")?;
        ck(ew::laiath_scaled_add(out, h, 1.0, n as i32), "gate +h")?;
        ck(ew::laiath_scaled_add(out, gt, -1.0, n as i32), "gate -f*h")
    }
}

/// Block states `[blk(0..nb), last]` of one row for `mix`.
fn states_of(sc: &DecodeScratch, nb: usize, last: *const f32) -> ([*const f32; MAX_STATES], usize) {
    let mut s = [null::<f32>(); MAX_STATES];
    for (k, v) in s.iter_mut().enumerate().take(nb) {
        *v = sc.blk(k);
    }
    s[nb] = last;
    (s, nb + 1)
}

/// One layer application for all `pairs.len()` rows (`1..=ls.cap`), mutating each row's `cur` / `nb` exactly as
/// `layer_step(.., Part::All, None)` does. All rows share `app`, `nb`, `n_prev` (they start together).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn layer_step_lockstep(
    weights: &ModelWeights, cfg: &Inkling2Config, app: &App, pairs: &mut [(Inkling2State, DecodeScratch)], views: &[KvView], poss: &[usize],
    n_prevs: &[usize], pool: &std::sync::Mutex<crate::model::inkling2_slot_pool::Inkling2SlotPool>, ls: &mut LockstepScratch,
) -> Result<()> {
    let m = pairs.len();
    ensure!(m >= 1 && m <= ls.cap && views.len() == m && poss.len() == m && n_prevs.len() == m, "inkling2_loop lockstep: row count mismatch");
    let (nb, cur, n_prev) = (pairs[0].1.nb, pairs[0].1.cur, n_prevs[0]);
    ensure!(
        pairs.iter().all(|p| p.1.nb == nb && p.1.cur == cur) && n_prevs.iter().all(|&x| x == n_prev),
        "inkling2_loop lockstep: rows diverged (nb / cur / n_prev differ)"
    );
    let phys = app.phys as usize;
    let slot = app.slot as usize;
    let lw = &weights.layers[phys];
    let i2 = lw.inkling2.as_deref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no inkling2 tensors"))?;
    let fa = lw.fa.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no attention weights"))?;
    let eps = cfg.rms_eps;
    let boundary = forward::opens_block(phys, cfg.attn_res_block_size);
    let ctrl = i2.loop_ctrl.as_ref();
    if app.pass >= 2 && cfg.is_loop_layer(phys) && ctrl.is_none() {
        anyhow::bail!("inkling2_loop: loop layer {phys} pass {} has no loop controller tensors", app.pass);
    }
    let gated = app.pass >= 2 && ctrl.is_some();
    let rank = cfg.gate_rank;
    let cap = ls.cap;
    let o = ls.o;
    let (h, hout, res_b, a, aout, x, x2, nm, moe_out, cv, gout) =
        (ls.p(o.h), ls.p(o.hout), ls.p(o.res), ls.p(o.a), ls.p(o.aout), ls.p(o.x), ls.p(o.x2), ls.p(o.nm), ls.p(o.moe_out), ls.p(o.cv), ls.p(o.gout));
    let (msg, mixout, rows_b) = (ls.p(o.msg), ls.p(o.mixout), ls.p(o.rows));
    let plane = |base: *mut f32, k: usize| unsafe { base.add(k * cap * H) };
    let ones = ls.ones.as_ptr();
    let tau_rows: *const f32 = if app.global { ls.tau.as_ptr() } else { null() };
    let (qb, kraw, vraw, kc, vc, vn, taps) = (ls.p(o.q), ls.p(o.kraw), ls.p(o.vraw), ls.p(o.kc), ls.p(o.vc), ls.p(o.vn), ls.p(o.taps));
    let (rel, sink, og, gl, gs, gated_o) = (ls.p(o.rel), ls.p(o.sink), ls.p(o.og), ls.p(o.gl), ls.p(o.gs), ls.p(o.gated));
    let (qbf, obf) = (ls.bf.as_mut_ptr(), unsafe { ls.bf.as_mut_ptr().add(cap * NQ) });

    unsafe {
        // Gather the rows' hidden vectors.
        for i in 0..m {
            d2d(h.add(i * H), pairs[i].1.h(), H)?;
        }

        // Messages of this loop layer (class c per row): mix over the previous pass' states with `msg_query`.
        let mut gates: Option<([*const f32; 3], [GateP; 3])> = None;
        if gated {
            let c = ctrl.unwrap();
            let mq = c.msg_query.as_ptr();
            let qs: [*const f32; 4] = std::array::from_fn(|j| mq.add(j * H));
            for i in 0..m {
                let sc = &pairs[i].1;
                let mut srcs = [null::<f32>(); MAX_STATES];
                for (k, s) in srcs.iter_mut().enumerate().take(n_prev + 1) {
                    *s = sc.prev(k);
                }
                let outs: [*mut f32; 4] = std::array::from_fn(|j| plane(msg, j).add(i * H));
                mix_cached(sc, &srcs[..n_prev + 1], sc.nprev(), n_prev + 1, &qs, &outs)?;
            }
            gates = Some((
                [plane(msg, 0) as *const f32, plane(msg, 1) as *const f32, plane(msg, 2) as *const f32],
                [gate_p(&c.q, rank), gate_p(&c.k, rank), gate_p(&c.v, rank)],
            ));
        }

        // Attention input rows.
        let rows_out: [*mut f32; 3] = std::array::from_fn(|j| plane(rows_b, j));
        let rowp: [*const f32; 3] = if app.global {
            let aq = i2.attn_res_query.as_ref().ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no attn_res_query"))?.as_ptr();
            let norms = |v: &Option<DeviceView<f32>>, what: &str| -> Result<*const f32> {
                v.as_ref().map(|d| d.as_ptr()).ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no {what}"))
            };
            let inp = [norms(&i2.attn_q_inp_norm, "attn_q_inp_norm")?, norms(&i2.attn_k_inp_norm, "attn_k_inp_norm")?, norms(&i2.attn_v_inp_norm, "attn_v_inp_norm")?];
            let mo: [*mut f32; 3] = std::array::from_fn(|j| plane(mixout, j));
            let q3 = [aq, aq.add(H), aq.add(2 * H)];
            for i in 0..m {
                let sc = &pairs[i].1;
                let (st, ns) = states_of(sc, nb, h.add(i * H));
                let outs: [*mut f32; 3] = std::array::from_fn(|j| mo[j].add(i * H));
                mix_cached(sc, &st[..ns], sc.nblk(), nb, &q3, &outs)?;
            }
            for j in 0..3 {
                let src: *const f32 = match &gates {
                    Some((msgs, gw)) => {
                        message_gate_ls(ls, m, mo[j], msgs[j], &gw[j], gout, eps)?;
                        gout
                    }
                    None => mo[j],
                };
                rms_rows(src, inp[j], rows_out[j], m, H, eps)?;
            }
            [rows_out[0], rows_out[1], rows_out[2]]
        } else {
            let x0: *const f32 = match i2.attn_res_query.as_ref() {
                Some(aq) => {
                    let mo0 = plane(mixout, 0);
                    for i in 0..m {
                        let sc = &pairs[i].1;
                        let (st, ns) = states_of(sc, nb, h.add(i * H));
                        mix_cached(sc, &st[..ns], sc.nblk(), nb, &[aq.as_ptr()], &[mo0.add(i * H)])?;
                    }
                    mo0
                }
                None => h,
            };
            match &gates {
                Some((msgs, gw)) => {
                    for j in 0..3 {
                        message_gate_ls(ls, m, x0, msgs[j], &gw[j], gout, eps)?;
                        rms_rows(gout, lw.attn_norm.as_ptr(), rows_out[j], m, H, eps)?;
                    }
                    [rows_out[0], rows_out[1], rows_out[2]]
                }
                None => {
                    rms_rows(x0, lw.attn_norm.as_ptr(), rows_out[0], m, H, eps)?;
                    [rows_out[0]; 3]
                }
            }
        };
        let (rq, rk, rv) = (rowp[0], rowp[1], rowp[2]);

        // Attention. Projections / convs per row (class c), clips and casts over all rows (class a).
        let proj = |v: &Option<DeviceView<f32>>, what: &str| -> Result<Option<*const f32>> {
            if !app.global {
                return Ok(None);
            }
            v.as_ref().map(|d| Some(d.as_ptr())).ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no {what}"))
        };
        let (pk, pv) = (proj(&i2.attn_k_conv_proj, "attn_k_conv_proj")?, proj(&i2.attn_v_conv_proj, "attn_v_conv_proj")?);
        // q / k / v projections over all m rows (one weight read per wave; row i bit-identical to the m=1 call).
        ck(q8_matvec_dec_m(fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, rq, qb, NQ as i32, H as i32, m), "attn_q")?;
        ck(q8_matvec_dec_m(fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, rk, kraw, NKV as i32, H as i32, m), "attn_k")?;
        ck(q8_matvec_dec_m(fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, rv, vraw, NKV as i32, H as i32, m), "attn_v")?;
        if let (Some(pk), Some(pv), true) = (pk, pv, m > 1 && !conv_taps_m_off()) {
            // S4 perf r7 C4: global-layer taps of all m rows per weight in one `matvec_b` (`[32] x H`: the K-split
            // `_m`, row i bitwise to the m=1 `conv_kv` taps call, KB5), then the per-row conv with the same taps.
            matvec_b(pk, rk, taps, m, N_KV_HEADS * 4, H)?;
            for i in 0..m {
                let cs = views[i].conv_layer_ptr(slot);
                forward::short_conv(kraw.add(i * NKV), i2.attn_k_conv.as_ptr(), taps.add(i * 32), cs.add(kv::CONV_OFF_K), kc.add(i * NKV), 1, NKV as i32, N_KV_HEADS as i32)?;
            }
            matvec_b(pv, rv, taps, m, N_KV_HEADS * 4, H)?;
            for i in 0..m {
                let cs = views[i].conv_layer_ptr(slot);
                forward::short_conv(vraw.add(i * NKV), i2.attn_v_conv.as_ptr(), taps.add(i * 32), cs.add(kv::CONV_OFF_V), vc.add(i * NKV), 1, NKV as i32, N_KV_HEADS as i32)?;
            }
        } else {
            for i in 0..m {
                let cs = views[i].conv_layer_ptr(slot);
                conv_kv(kraw.add(i * NKV), i2.attn_k_conv.as_ptr(), pk, rk.add(i * H), taps.add(i * 32), cs.add(kv::CONV_OFF_K), kc.add(i * NKV))?;
                conv_kv(vraw.add(i * NKV), i2.attn_v_conv.as_ptr(), pv, rv.add(i * H), taps.add(i * 32), cs.add(kv::CONV_OFF_V), vc.add(i * NKV))?;
            }
        }
        clip_qk_rows(m, qb, kc, i2.attn_q_clip.as_ptr(), tau_rows, cfg.qk_clip)?;
        rms_rows(vc, ones, vn, m * N_KV_HEADS, HEAD_DIM, eps)?;
        for i in 0..m {
            let (kvv, slot_pos) = (&views[i], poss[i]);
            let nblk = kvv.n_blocks;
            kv_write(kvv.k_pool(slot).as_mut_ptr(), kvv.table(slot).as_ptr(), nblk, slot_pos, kc.add(i * NKV))?;
            kv_write(kvv.v_pool(slot).as_mut_ptr(), kvv.table(slot).as_ptr(), nblk, slot_pos, vn.add(i * NKV))?;
        }
        ck(q8_matvec_dec_m(i2.attn_rel_dtype, i2.attn_rel.as_ptr(), &i2.attn_rel_soa, rq, rel, REL_N as i32, H as i32, m), "attn_rel")?;
        ck(
            ew::laiath_inkling2_l2clip_scale_f32(rel, rel, i2.attn_rel_clip.as_ptr(), tau_rows, cfg.relative_clip, m as i32, N_Q_HEADS as i32, REL_DIM as i32),
            "rel clip",
        )?;
        matvec_b(i2.attn_sink_proj.as_ptr(), rq, sink, m, N_Q_HEADS, H)?;
        ck(ew::laiath_f32_to_bf16(qb, qbf, (m * NQ) as i32), "q to bf16")?;
        for i in 0..m {
            let kvv = &views[i];
            let call = SdpCall {
                q: qbf.add(i * NQ),
                o: obf.add(i * NQ),
                norm_alpha: ones,
                kv_pool_k: kvv.k_pool(slot).as_ptr(),
                kv_pool_v: kvv.v_pool(slot).as_ptr(),
                block_table: kvv.table(slot).as_ptr(),
                n_blocks_per_session: kvv.n_blocks as i32,
                total_pool_blocks: kvv.pool_blocks(slot) as i32,
                rel_states: rel.add(i * REL_N),
                rel_proj: i2.attn_rel_bias.as_ptr(),
                rel_extent: attention::rel_extent(app.global, cfg.relative_extent) as i32,
                sink: sink.add(i * N_Q_HEADS),
                window: if app.global { 0 } else { kv::WINDOW as i32 },
            };
            attention::sdp_paged(&call, poss[i], 1, pairs[i].0.layout.swa_sub_chunk())?;
        }
        ck(ew0::laiath_esimd_bf16_to_f32_copy(obf, og, (m * NQ) as i32), "o to f32")?;
        let gw = fa.attn_gate.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no attn_gate"))?;
        ck(q8_matvec_dec_m(fa.attn_gate_dtype, gw.as_ptr(), &fa.attn_gate_soa, rq, gl, NQ as i32, H as i32, m), "attn_gate")?;
        gate_apply_n(gs, gl, og, gated_o, m * NQ)?;
        ck(
            q8_matvec_dec_m(fa.attn_output_dtype, fa.attn_output.as_ptr(), &fa.attn_output_soa, gated_o, aout, H as i32, NQ as i32, m),
            "attn_output",
        )?;
        for i in 0..m {
            let cs = views[i].conv_layer_ptr(slot);
            forward::short_conv(aout.add(i * H), i2.attn_post_conv.as_ptr(), null(), cs.add(kv::CONV_OFF_ATTN_POST), a.add(i * H), 1, H as i32, 1)?;
        }

        // Boundary: the layer INPUT joins the block states and the residual is the attention output only.
        let res: *const f32 = if boundary {
            ensure!(nb < MAX_BLOCKS, "inkling2_loop: block states overflow");
            for (i, p) in pairs.iter_mut().enumerate() {
                p.1.push_block(h.add(i * H))?;
            }
            a
        } else {
            residual_add_n(h, a, res_b, m * H)?;
            res_b
        };
        let nb2 = pairs[0].1.nb;

        // MLP input: mix over blocks + residual (class c), ffn gate on loop passes >= 2, ffn_norm, router, MoE.
        let ffn_norm = lw.ffn_norm.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no ffn_norm"))?;
        for i in 0..m {
            let sc = &pairs[i].1;
            let (st, ns) = states_of(sc, nb2, res.add(i * H));
            mix_cached(sc, &st[..ns], sc.nblk(), nb2, &[i2.ffn_res_query.as_ptr()], &[x.add(i * H)])?;
        }
        let mlp_in: *const f32 = if gated {
            let c = ctrl.unwrap();
            message_gate_ls(ls, m, x, plane(msg, 3), &gate_p(&c.ffn, rank), x2, eps)?;
            x2
        } else {
            x
        };
        rms_rows(mlp_in, ffn_norm.as_ptr(), nm, m, H, eps)?;
        let rl = ls.p(o.rl);
        matvec_b(lw.moe.gate_inp.as_ptr(), nm, rl, m, moe::N_EXPERT, H)?;
        let eb = lw.moe.exp_probs_b.as_ref().map(|d| d.as_ptr()).unwrap_or(null());
        if !moe::call_decode_rows(phys, nm, rl, eb, m, null(), moe_out, null_mut(), &mut ls.moe, pool, &mut ls.sync)? {
            // RA-7 fallback: the rows need more than one pool wave; the m=1 call per row.
            for i in 0..m {
                moe::call_with_pool(
                    phys, nm.add(i * H), rl.add(i * moe::N_EXPERT), eb, 1, null(), moe_out.add(i * H), null_mut(), &mut ls.moe, pool, &mut ls.sync,
                )?;
            }
        }
        for i in 0..m {
            let cs = views[i].conv_layer_ptr(slot);
            forward::short_conv(moe_out.add(i * H), i2.ffn_post_conv.as_ptr(), null(), cs.add(kv::CONV_OFF_FFN_POST), cv.add(i * H), 1, H as i32, 1)?;
        }
        residual_add_n(res, cv, hout, m * H)?;

        // Scatter the layer output back to each row's scratch.
        for (i, p) in pairs.iter_mut().enumerate() {
            d2d(p.1.h_other(), hout.add(i * H), H)?;
            p.1.cur = 1 - p.1.cur;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::arch::inkling2_loop::driver::{
        clip_qk, decode_step_inkling2, decode_step_inkling2_lockstep, gate_apply, message_gate, residual_add, sink_logits,
    };
    use crate::model::arch::inkling2_loop::prefill::prefill_with_cache_inkling2;
    use crate::model::arch::inkling2_loop::weights::init_inkling2_pool;
    use crate::model::forward_result::DecodeOpts;
    use crate::model::gguf::GgufFile;
    use crate::model::inkling2_slot_pool::ResidentKnob;
    use crate::model::session_cache::GpuSessionCache;

    #[test]
    fn lockstep_rows_bounds() {
        assert!(!lockstep_rows(0).unwrap());
        assert!(!lockstep_rows(1).unwrap());
        assert!(lockstep_rows(2).unwrap());
        assert!(lockstep_rows(LOCKSTEP_CAP).unwrap());
        let e = lockstep_rows(LOCKSTEP_CAP + 1).unwrap_err().to_string();
        assert!(e.contains("exceeds LockstepScratch cap 16"), "{e}");
        let (h, i) = (moe::HIDDEN as u64, moe::INTER as u64);
        assert_eq!(MoeScratch::device_bytes(128), 128 * (28 + 8 * h + 18 * i));
    }

    const EPS: f32 = 1e-6;

    fn rnd(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn dev(gpu: &GpuDevice, v: &[f32]) -> DeviceBuffer<f32> {
        let b = gpu.alloc::<f32>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    }

    fn zeros(gpu: &GpuDevice, n: usize) -> DeviceBuffer<f32> {
        dev(gpu, &vec![0f32; n])
    }

    fn rd(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).unwrap();
        v
    }

    fn rd16(b: &DeviceBuffer<u16>, n: usize) -> Vec<u16> {
        let mut v = vec![0u16; n];
        b.copy_to_host(&mut v).unwrap();
        v
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Row-batched result vs per-row reference, equal as f32 bits; one `OP-BITWISE` line. Positive control
    /// (S-586): a one-bit flip in the batched result must be detected by the same comparison.
    fn check(op: &str, class: &str, m: usize, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{op} m={m}: length");
        assert!(!got.is_empty() && got.iter().any(|v| *v != 0.0), "{op} m={m}: all-zero result, the op did not run");
        assert_eq!(bits(got), bits(want), "{op} m={m}: batched rows differ from the m=1 reference");
        let mut bad = bits(got);
        bad[got.len() / 2] ^= 1;
        assert_ne!(bad, bits(want), "{op} m={m}: control mutation not detected");
        println!("OP-BITWISE op={op} class={class} m={m} eq=1");
    }

    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lockstep_ops_rows_match_m1_bitwise() {
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let mut seed = 0x10C4_57E9u64;
        let sc1 = DecodeScratch::alloc(&gpu, 1, 8).expect("decode scratch");
        let ls = LockstepScratch::alloc(&gpu, LOCKSTEP_CAP).expect("lockstep scratch");
        let ones_nq = dev(&gpu, &vec![1.0f32; NQ]);
        let w_h: Vec<f32> = rnd(&mut seed, H, 0.5).iter().map(|v| v + 1.0).collect();
        let w_hd = dev(&gpu, &w_h);
        let w_q = dev(&gpu, &rnd(&mut seed, NQ, 0.5).iter().map(|v| v + 1.0).collect::<Vec<_>>());
        let w_sink = dev(&gpu, &rnd(&mut seed, N_Q_HEADS * H, 0.05));
        let w_router = dev(&gpu, &rnd(&mut seed, moe::N_EXPERT * H, 0.05));
        let w_rel_scale = dev(&gpu, &rnd(&mut seed, REL_N, 0.5).iter().map(|v| v + 1.0).collect::<Vec<_>>());
        let (g_down, g_forget, g_gain) = (
            dev(&gpu, &rnd(&mut seed, 64 * 2 * H, 0.02)),
            dev(&gpu, &rnd(&mut seed, H * 64, 0.3)),
            dev(&gpu, &rnd(&mut seed, H * 64, 0.3)),
        );
        let gp = GateP { down: g_down.as_ptr(), forget: g_forget.as_ptr(), gain: g_gain.as_ptr(), rank: 64 };
        let thr = 22.627f32;

        for &m in &[2usize, 3, 4, 16] {
            // rms over m rows of H.
            let xh = dev(&gpu, &rnd(&mut seed, m * H, 3.0));
            let got = zeros(&gpu, m * H);
            unsafe { rms_rows(xh.as_ptr(), w_hd.as_ptr(), got.as_mut_ptr(), m, H, EPS).unwrap() };
            let want = zeros(&gpu, m * H);
            for i in 0..m {
                unsafe { rms_rows(xh.as_ptr().add(i * H), w_hd.as_ptr(), want.as_mut_ptr().add(i * H), 1, H, EPS).unwrap() };
            }
            check("rms", "a", m, &rd(&got, m * H), &rd(&want, m * H));

            // v-norm: m * 8 rows of 128.
            let xv = dev(&gpu, &rnd(&mut seed, m * NKV, 2.0));
            let got = zeros(&gpu, m * NKV);
            unsafe { rms_rows(xv.as_ptr(), ones_nq.as_ptr(), got.as_mut_ptr(), m * N_KV_HEADS, HEAD_DIM, EPS).unwrap() };
            let want = zeros(&gpu, m * NKV);
            for i in 0..m {
                unsafe { rms_rows(xv.as_ptr().add(i * NKV), ones_nq.as_ptr(), want.as_mut_ptr().add(i * NKV), N_KV_HEADS, HEAD_DIM, EPS).unwrap() };
            }
            check("rms_vnorm", "a", m, &rd(&got, m * NKV), &rd(&want, m * NKV));

            // q / k clip, with a per-row tau (global) and without (sliding).
            let taus: Vec<f32> = (0..m).map(|i| attention::log_tau(9000 + 777 * i, 0.1, 8192)).collect();
            let tau_d = dev(&gpu, &taus);
            let qh = rnd(&mut seed, m * NQ, 6.0);
            let kh = rnd(&mut seed, m * NKV, 8.0);
            for (name, use_tau) in [("clip_qk_tau", true), ("clip_qk_notau", false)] {
                let (qg, kg) = (dev(&gpu, &qh), dev(&gpu, &kh));
                let tp = if use_tau { tau_d.as_ptr() } else { null() };
                unsafe { clip_qk_rows(m, qg.as_mut_ptr(), kg.as_mut_ptr(), w_q.as_ptr(), tp, thr).unwrap() };
                let (qw, kw) = (dev(&gpu, &qh), dev(&gpu, &kh));
                for i in 0..m {
                    let ti = dev(&gpu, &[taus[i]]);
                    let tp = if use_tau { ti.as_ptr() } else { null() };
                    unsafe { clip_qk(qw.as_mut_ptr().add(i * NQ), kw.as_mut_ptr().add(i * NKV), w_q.as_ptr(), tp, null(), thr).unwrap() };
                }
                check(&format!("{name}_q"), "a", m, &rd(&qg, m * NQ), &rd(&qw, m * NQ));
                check(&format!("{name}_k"), "a", m, &rd(&kg, m * NKV), &rd(&kw, m * NKV));
            }

            // rel clip.
            let relh = rnd(&mut seed, m * REL_N, 4.0);
            let rg = dev(&gpu, &relh);
            unsafe {
                ck(
                    ew::laiath_inkling2_l2clip_scale_f32(rg.as_mut_ptr(), rg.as_mut_ptr(), w_rel_scale.as_ptr(), tau_d.as_ptr(), 12.0, m as i32, N_Q_HEADS as i32, REL_DIM as i32),
                    "rel clip rows",
                )
                .unwrap()
            };
            let rw = dev(&gpu, &relh);
            for i in 0..m {
                let ti = dev(&gpu, &[taus[i]]);
                unsafe {
                    ck(
                        ew::laiath_inkling2_l2clip_scale_f32(
                            rw.as_mut_ptr().add(i * REL_N), rw.as_mut_ptr().add(i * REL_N), w_rel_scale.as_ptr(), ti.as_ptr(), 12.0, 1, N_Q_HEADS as i32, REL_DIM as i32,
                        ),
                        "rel clip row",
                    )
                    .unwrap()
                };
            }
            check("rel_clip", "a", m, &rd(&rg, m * REL_N), &rd(&rw, m * REL_N));

            // sink (class b): matvec_rows K-split vs sink_logits.
            let xs = dev(&gpu, &rnd(&mut seed, m * H, 1.5));
            assert!(matvec_k_split(m, N_Q_HEADS, H), "sink m={m}: K-split condition must hold");
            let got = zeros(&gpu, m * N_Q_HEADS);
            unsafe { matvec_b(w_sink.as_ptr(), xs.as_ptr(), got.as_mut_ptr(), m, N_Q_HEADS, H).unwrap() };
            let want = zeros(&gpu, m * N_Q_HEADS);
            for i in 0..m {
                unsafe { sink_logits(xs.as_ptr().add(i * H), w_sink.as_ptr(), want.as_mut_ptr().add(i * N_Q_HEADS)).unwrap() };
            }
            check("sink", "b", m, &rd(&got, m * N_Q_HEADS), &rd(&want, m * N_Q_HEADS));

            // router (class b) vs the m=1 `laiath_matvec_f32`.
            assert!(matvec_k_split(m, moe::N_EXPERT, H), "router m={m}: K-split condition must hold");
            let got = zeros(&gpu, m * moe::N_EXPERT);
            unsafe { matvec_b(w_router.as_ptr(), xs.as_ptr(), got.as_mut_ptr(), m, moe::N_EXPERT, H).unwrap() };
            let want = zeros(&gpu, m * moe::N_EXPERT);
            for i in 0..m {
                unsafe {
                    ck(ew::laiath_matvec_f32(w_router.as_ptr(), xs.as_ptr().add(i * H), want.as_mut_ptr().add(i * moe::N_EXPERT), moe::N_EXPERT as i32, H as i32), "router").unwrap()
                };
            }
            check("router", "b", m, &rd(&got, m * moe::N_EXPERT), &rd(&want, m * moe::N_EXPERT));

            // bf16 casts over m * NQ.
            let qx = dev(&gpu, &rnd(&mut seed, m * NQ, 5.0));
            let bg = gpu.alloc::<u16>(m * NQ).unwrap();
            let bw = gpu.alloc::<u16>(m * NQ).unwrap();
            unsafe {
                ck(ew::laiath_f32_to_bf16(qx.as_ptr(), bg.as_mut_ptr(), (m * NQ) as i32), "cast rows").unwrap();
                for i in 0..m {
                    ck(ew::laiath_f32_to_bf16(qx.as_ptr().add(i * NQ), bw.as_mut_ptr().add(i * NQ), NQ as i32), "cast row").unwrap();
                }
            }
            let (ug, uw) = (rd16(&bg, m * NQ), rd16(&bw, m * NQ));
            assert!(ug.iter().any(|v| *v != 0), "f32_to_bf16 m={m}: all-zero");
            assert_eq!(ug, uw, "f32_to_bf16 m={m}: batched rows differ");
            println!("OP-BITWISE op=f32_to_bf16 class=a m={m} eq=1");
            let (fg, fw) = (zeros(&gpu, m * NQ), zeros(&gpu, m * NQ));
            unsafe {
                ck(ew0::laiath_esimd_bf16_to_f32_copy(bg.as_ptr(), fg.as_mut_ptr(), (m * NQ) as i32), "uncast rows").unwrap();
                for i in 0..m {
                    ck(ew0::laiath_esimd_bf16_to_f32_copy(bw.as_ptr().add(i * NQ), fw.as_mut_ptr().add(i * NQ), NQ as i32), "uncast row").unwrap();
                }
            }
            check("bf16_to_f32", "a", m, &rd(&fg, m * NQ), &rd(&fw, m * NQ));

            // sigmoid gate: gate_apply_n vs gate_apply.
            let gl = dev(&gpu, &rnd(&mut seed, m * NQ, 4.0));
            let (gs, got) = (zeros(&gpu, m * NQ), zeros(&gpu, m * NQ));
            unsafe { gate_apply_n(gs.as_mut_ptr(), gl.as_ptr(), qx.as_ptr(), got.as_mut_ptr(), m * NQ).unwrap() };
            let want = zeros(&gpu, m * NQ);
            for i in 0..m {
                unsafe { gate_apply(&sc1, gl.as_ptr().add(i * NQ), qx.as_ptr().add(i * NQ), want.as_mut_ptr().add(i * NQ)).unwrap() };
            }
            check("gate_apply", "a", m, &rd(&got, m * NQ), &rd(&want, m * NQ));

            // residual add.
            let rb = dev(&gpu, &rnd(&mut seed, m * H, 2.0));
            let got = zeros(&gpu, m * H);
            unsafe { residual_add_n(xh.as_ptr(), rb.as_ptr(), got.as_mut_ptr(), m * H).unwrap() };
            let want = zeros(&gpu, m * H);
            for i in 0..m {
                unsafe { residual_add(xh.as_ptr().add(i * H), rb.as_ptr().add(i * H), want.as_mut_ptr().add(i * H)).unwrap() };
            }
            check("residual_add", "a", m, &rd(&got, m * H), &rd(&want, m * H));

            // MessageGate (down projection class b, forget / gain per row): whole gate vs `message_gate`.
            assert!(matvec_k_split(m, 64, 2 * H), "gate down m={m}: K-split condition must hold");
            let msg = dev(&gpu, &rnd(&mut seed, m * H, 2.0));
            let got = zeros(&gpu, m * H);
            unsafe { message_gate_ls(&ls, m, xh.as_ptr(), msg.as_ptr(), &gp, got.as_mut_ptr(), EPS).unwrap() };
            let want = zeros(&gpu, m * H);
            for i in 0..m {
                unsafe { message_gate(&sc1, xh.as_ptr().add(i * H), msg.as_ptr().add(i * H), &gp, want.as_mut_ptr().add(i * H), EPS).unwrap() };
            }
            check("message_gate", "b", m, &rd(&got, m * H), &rd(&want, m * H));
        }

        // S4 perf r7 C2: gate forget / gain `[H] x rank` as one `laiath_matvec_f32_m` vs m=1 calls into the same
        // `[m][H]` layout (`gf + t*H`), m = 1..8, distinct per-row inputs; row t must not depend on m or the rows.
        let gf_buf = zeros(&gpu, LOCKSTEP_CAP * H);
        for &(wname, wp) in &[("forget", g_forget.as_ptr()), ("gain", g_gain.as_ptr())] {
            for m in 1usize..=8 {
                let hid = dev(&gpu, &rnd(&mut seed, m * 64, 1.5));
                let got = zeros(&gpu, m * H);
                unsafe { ck(ew0::laiath_matvec_f32_m(wp, hid.as_ptr(), got.as_mut_ptr(), m as i32, H as i32, 64), "u1 gate m").unwrap() };
                for i in 0..m {
                    unsafe {
                        ck(ew::laiath_matvec_f32(wp, hid.as_ptr().add(i * 64), gf_buf.as_mut_ptr().add(i * H), H as i32, 64), "u1 gate m1").unwrap()
                    };
                }
                check(&format!("gate_{wname}_m"), "b", m, &rd(&got, m * H), &rd(&gf_buf, m * H));
            }
        }
    }

    // ---- U2: real GGUF ----

    fn gguf_path() -> std::path::PathBuf {
        std::env::var_os("INKLING2_GGUF").map(std::path::PathBuf::from).unwrap_or_else(|| {
            laiath_test_meta::model_path("Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf")
        })
    }
    const MAX_CTX: usize = 2048;

    fn default_knob() -> ResidentKnob {
        if crate::model::expert_tiers::read_ttm_limit_bytes().is_some() {
            ResidentKnob::Auto
        } else {
            ResidentKnob::Gib(2.0)
        }
    }

    fn new_session(w: &ModelWeights) -> crate::cache::Session {
        crate::cache::Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, MAX_CTX, w.config.gdn_geometry())
    }

    fn new_cache(w: &ModelWeights, s: &crate::cache::Session, gpu: &GpuDevice) -> GpuSessionCache {
        let c = GpuSessionCache::from_session_standalone(s, w, gpu).expect("gpu session cache");
        assert!(c.fa_backing.is_some(), "inkling2_loop standalone cache has no 48-rank backing");
        c
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
    }

    struct Set {
        s: Vec<crate::cache::Session>,
        c: Vec<GpuSessionCache>,
        first: Vec<u32>,
    }

    /// Prompt of row `r`: length from {1030, 37, 300, 1100} (row 0 crosses `kv::WINDOW`), seeded content distinct per row.
    fn prompt(r: usize) -> Vec<u32> {
        let len = [1030usize, 37, 300, 1100][r % 4];
        let mut seed = 0x1234_5678_9abc_def0u64 ^ (0x9E37_79B9u64.wrapping_mul(r as u64 + 1));
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                1000 + ((seed >> 33) % 100_000) as u32
            })
            .collect()
    }

    fn make_set(w: &ModelWeights, gpu: &GpuDevice, rows: &[usize]) -> Set {
        let (mut s, mut c, mut first) = (Vec::new(), Vec::new(), Vec::new());
        for &r in rows {
            let mut sess = new_session(w);
            let mut cache = new_cache(w, &sess, gpu);
            let ids = prompt(r);
            let res = prefill_with_cache_inkling2(w, &ids, &mut sess, gpu, Some(&mut cache)).expect("prefill");
            first.push(res.next_token.unwrap_or_else(|| argmax(&res.logits)));
            s.push(sess);
            c.push(cache);
        }
        Set { s, c, first }
    }

    /// Solo decode of `steps` steps of every row; returns `(tokens fed [step][row], logits [step][row])`.
    fn solo_run(w: &ModelWeights, gpu: &GpuDevice, set: &mut Set, steps: usize) -> (Vec<Vec<u32>>, Vec<Vec<Vec<f32>>>) {
        let n = set.s.len();
        let mut toks = set.first.clone();
        let (mut fed, mut logits) = (Vec::new(), Vec::new());
        for _ in 0..steps {
            fed.push(toks.clone());
            let mut rows = Vec::new();
            for i in 0..n {
                let r = decode_step_inkling2(w, toks[i], &mut set.s[i], gpu, Some(&mut set.c[i]), DecodeOpts::default()).expect("solo step");
                toks[i] = argmax(&r.logits);
                rows.push(r.logits);
            }
            logits.push(rows);
        }
        (fed, logits)
    }

    fn lock_step(w: &ModelWeights, gpu: &GpuDevice, set: &mut Set, active: &[usize], toks: &[u32]) -> Vec<Vec<f32>> {
        let mut sr: Vec<&mut crate::cache::Session> = set.s.iter_mut().enumerate().filter(|(i, _)| active.contains(i)).map(|(_, s)| s).collect();
        let mut cr: Vec<&mut GpuSessionCache> = set.c.iter_mut().enumerate().filter(|(i, _)| active.contains(i)).map(|(_, c)| c).collect();
        let opts = vec![DecodeOpts::default(); active.len()];
        decode_step_inkling2_lockstep(w, toks, &mut sr, gpu, &mut cr, &opts).expect("lockstep step").into_iter().map(|r| r.logits).collect()
    }

    fn lock_run(w: &ModelWeights, gpu: &GpuDevice, set: &mut Set, fed: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
        let all: Vec<usize> = (0..set.s.len()).collect();
        fed.iter().map(|t| lock_step(w, gpu, set, &all, t)).collect()
    }

    fn rows_equal(a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>]) -> (usize, usize) {
        let (mut eq, mut of) = (0, 0);
        for (sa, sb) in a.iter().zip(b) {
            for (ra, rb) in sa.iter().zip(sb) {
                of += 1;
                if bits(ra) == bits(rb) {
                    eq += 1;
                }
            }
        }
        (eq, of)
    }

    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn lockstep_rows_match_solo_bitwise_real_gguf() {
        let gguf_path = gguf_path();
        if !gguf_path.exists() {
            eprintln!("SKIP: inkling2 gguf not found: {}", gguf_path.display());
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let gguf = GgufFile::open(&gguf_path).expect("open gguf");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
        weights.convert_layers_q8_to_soa(&gpu).expect("q8 soa");
        init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");
        let w = &weights;

        // n = 9 / 10: lm_head groups 8 + 1 (the g == 1 pad arm inside lockstep) and 8 + 2 (S4 perf r5 L1).
        for (n, steps) in [(2usize, 8usize), (3, 8), (4, 8), (8, 2), (9, 2), (10, 2), (16, 2)] {
            let rows: Vec<usize> = (0..n).collect();
            let mut solo = make_set(w, &gpu, &rows);
            let (fed, solo_logits) = solo_run(w, &gpu, &mut solo, steps);
            drop(solo);
            let mut a = make_set(w, &gpu, &rows);
            assert_eq!(a.first, fed[0], "n={n}: lockstep set starts from the solo first tokens");
            let la = lock_run(w, &gpu, &mut a, &fed);
            drop(a);
            let (eq, of) = rows_equal(&la, &solo_logits);
            assert!(of > 0, "n={n}: no rows compared");
            assert_eq!(eq, of, "n={n}: lockstep rows differ from the solo decode");
            // In-test R2R: the same lockstep run from fresh sessions.
            let mut b = make_set(w, &gpu, &rows);
            let lb = lock_run(w, &gpu, &mut b, &fed);
            drop(b);
            let (req, rof) = rows_equal(&lb, &la);
            assert!(rof > 0 && req == rof, "n={n}: lockstep run-to-run differs ({req} of {rof})");
            println!("LOCKSTEP-BITWISE n={n} steps={steps} rows_equal={eq} of={of} r2r=1");
        }

        // Membership: 4 rows x 3 steps, drop row 0, 3 rows x 3 steps, add a fresh row, 4 rows x 3 steps.
        {
            let rows: Vec<usize> = (0..5).collect();
            let mut solo = make_set(w, &gpu, &rows);
            let mut lock = make_set(w, &gpu, &rows);
            assert_eq!(solo.first, lock.first);
            let mut toks = solo.first.clone();
            let (mut eq, mut of) = (0usize, 0usize);
            for active in [vec![0usize, 1, 2, 3], vec![1, 2, 3], vec![1, 2, 3, 4]] {
                for _ in 0..3 {
                    let fed: Vec<u32> = active.iter().map(|&i| toks[i]).collect();
                    let got = lock_step(w, &gpu, &mut lock, &active, &fed);
                    for (k, &i) in active.iter().enumerate() {
                        let r = decode_step_inkling2(w, toks[i], &mut solo.s[i], &gpu, Some(&mut solo.c[i]), DecodeOpts::default()).expect("solo step");
                        of += 1;
                        if bits(&r.logits) == bits(&got[k]) {
                            eq += 1;
                        }
                        toks[i] = argmax(&r.logits);
                    }
                }
            }
            assert!(of > 0 && eq == of, "membership: {eq} of {of} rows equal");
            println!("LOCKSTEP-MEMBERSHIP steps=9 rows_equal={eq} of={of}");
        }

        // RA-8: the lockstep scratch plus the cascade buffers fit the 512 MiB margin.
        let casc_bufs_bytes = (2 * LOCKSTEP_CAP * NQ * 2 + LOCKSTEP_CAP * REL_N * 4 + LOCKSTEP_CAP * N_Q_HEADS * 4) as u64;
        let bytes = LockstepScratch::device_bytes(LOCKSTEP_CAP) + casc_bufs_bytes;
        assert!(bytes <= 536_870_912, "lockstep scratch {bytes} bytes exceeds the 512 MiB margin");
        println!("INKLING2-LOCKSTEP-SCRATCH cap=16 bytes={bytes} margin=536870912 fits=1");
    }

    /// One lockstep step of every row of `set` with per-row options.
    fn lock_step_opts(w: &ModelWeights, gpu: &GpuDevice, set: &mut Set, toks: &[u32], opts: &[DecodeOpts]) -> Vec<crate::model::forward_result::ForwardResult> {
        let mut sr: Vec<&mut crate::cache::Session> = set.s.iter_mut().collect();
        let mut cr: Vec<&mut GpuSessionCache> = set.c.iter_mut().collect();
        decode_step_inkling2_lockstep(w, toks, &mut sr, gpu, &mut cr, opts).expect("lockstep step")
    }

    /// S4 perf r5 L1: the grouped lm_head tail of the lockstep step (one call + one D2H per `LM_GROUP` rows)
    /// against the per-row `body_end` reference (`LM_ROWS_OFF`), per row bitwise: logits, next token, logprobs,
    /// over per-row option mixes (skip rows, EOS mask, logprobs top-k). Twin sets from the same prompts advance
    /// by the same fed tokens, one step per mix.
    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn lockstep_lm_rows_match_per_row_ref_bitwise_real_gguf() {
        use crate::model::arch::inkling2_loop::driver::LM_ROWS_OFF;
        use std::sync::atomic::Ordering;
        struct ResetLm;
        impl Drop for ResetLm {
            fn drop(&mut self) {
                LM_ROWS_OFF.store(false, Ordering::SeqCst);
            }
        }
        let _guard = ResetLm;
        let gguf_path = gguf_path();
        if !gguf_path.exists() {
            eprintln!("SKIP: inkling2 gguf not found: {}", gguf_path.display());
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let gguf = GgufFile::open(&gguf_path).expect("open gguf");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
        weights.convert_layers_q8_to_soa(&gpu).expect("q8 soa");
        init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");
        let w = &weights;

        let bits_lp = |l: &Option<crate::model::forward_result::TokenLogprobs>| {
            l.as_ref().map(|l| (l.chosen_logprob.to_bits(), l.top.iter().map(|(t, v)| (*t, v.to_bits())).collect::<Vec<_>>()))
        };
        let mut total_logit_rows = 0usize;
        for n in [2usize, 3, 4, 9] {
            let rows: Vec<usize> = (0..n).collect();
            let mut r = make_set(w, &gpu, &rows);
            let mut b = make_set(w, &gpu, &rows);
            assert_eq!(r.first, b.first, "n={n}: twin sets start from the same tokens");
            let mut toks = r.first.clone();
            let mut prev_tok0 = toks[0];
            for mix in ["default", "skip1", "skip02", "eos0", "logprobs"] {
                let opts: Vec<DecodeOpts> = (0..n)
                    .map(|i| {
                        let mut o = DecodeOpts::default();
                        match mix {
                            "skip1" => o.skip_lm_head = i == 1,
                            "skip02" => o.skip_lm_head = i == 0 || i == 2,
                            "eos0" if i == 0 => {
                                o.mask_eos = true;
                                o.eos_id = prev_tok0;
                            }
                            "logprobs" => {
                                o.want_logprobs = true;
                                o.top_logprobs_k = if i % 2 == 0 { 1 } else { 5 };
                            }
                            _ => {}
                        }
                        o
                    })
                    .collect();
                LM_ROWS_OFF.store(true, Ordering::SeqCst);
                let rr = lock_step_opts(w, &gpu, &mut r, &toks, &opts);
                LM_ROWS_OFF.store(false, Ordering::SeqCst);
                let rb = lock_step_opts(w, &gpu, &mut b, &toks, &opts);
                assert_eq!(rr.len(), n);
                assert_eq!(rb.len(), n);
                let mut eq = 0usize;
                for i in 0..n {
                    let (x, y) = (&rr[i], &rb[i]);
                    assert_eq!(x.logits.is_empty(), opts[i].skip_lm_head, "n={n} mix={mix} row {i}: ref logits presence");
                    if !x.logits.is_empty() {
                        total_logit_rows += 1;
                    }
                    if bits(&x.logits) == bits(&y.logits) && x.next_token == y.next_token && bits_lp(&x.logprobs) == bits_lp(&y.logprobs) {
                        eq += 1;
                    } else {
                        let nd = x.logits.iter().zip(&y.logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        let md = x.logits.iter().zip(&y.logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        eprintln!(
                            "LM-ROWS-DIFF n={n} mix={mix} row={i} len={}/{} ndiff={nd} maxabs={md} tok={:?}/{:?}",
                            x.logits.len(),
                            y.logits.len(),
                            x.next_token,
                            y.next_token
                        );
                    }
                    assert_eq!(opts[i].want_logprobs && !opts[i].skip_lm_head, y.logprobs.is_some(), "n={n} mix={mix} row {i}: logprobs presence");
                }
                println!("LM-ROWS-BITWISE n={n} mix={mix} rows_equal={eq} of={n}");
                assert_eq!(eq, n, "n={n} mix={mix}: grouped lm_head rows differ from the per-row reference");
                // Next fed tokens: the row's argmax, or its last token again on a skip row (same on both sets).
                for i in 0..n {
                    if let Some(t) = rr[i].next_token {
                        toks[i] = t;
                    }
                }
                prev_tok0 = toks[0];
            }
        }
        assert!(total_logit_rows > 0, "no logits rows compared");
    }

    /// S4 perf r6 A: the cached normalised block / previous-pass states of the decode `mix` (`mix_cached`, filled by
    /// `push_block` and `app_enter`) against the HEAD path that normalises every state on every call
    /// (`MIXNORM_OFF`), per row bitwise: logits, next token, and the final hidden row `h` plus the output-mix row.
    /// Twin sets from the same prompts, fed the same tokens; every decode step crosses the block boundaries and
    /// the loop passes >= 2 (message mix over `prev`). Lockstep for n in {2, 4, 9}, then solo for n = 2.
    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn mix_norm_cache_matches_ref_bitwise_real_gguf() {
        use crate::model::arch::inkling2_loop::driver::MIXNORM_OFF;
        use std::sync::atomic::Ordering;
        struct ResetMix;
        impl Drop for ResetMix {
            fn drop(&mut self) {
                MIXNORM_OFF.store(false, Ordering::SeqCst);
            }
        }
        let _guard = ResetMix;
        let gguf_path = gguf_path();
        if !gguf_path.exists() {
            eprintln!("SKIP: inkling2 gguf not found: {}", gguf_path.display());
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let gguf = GgufFile::open(&gguf_path).expect("open gguf");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
        weights.convert_layers_q8_to_soa(&gpu).expect("q8 soa");
        init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");
        let w = &weights;
        let hid = |set: &Set, i: usize| bits(&set.c[i].inkling2.as_ref().expect("inkling2 decode scratch").1.final_rows_host());

        const STEPS: usize = 4;
        for n in [2usize, 4, 9] {
            let rows: Vec<usize> = (0..n).collect();
            let mut r = make_set(w, &gpu, &rows);
            let mut b = make_set(w, &gpu, &rows);
            assert_eq!(r.first, b.first, "n={n}: twin sets start from the same tokens");
            let mut toks = r.first.clone();
            let opts = vec![DecodeOpts::default(); n];
            let (mut eq, mut of) = (0usize, 0usize);
            for step in 0..STEPS {
                MIXNORM_OFF.store(true, Ordering::SeqCst);
                let rr = lock_step_opts(w, &gpu, &mut r, &toks, &opts);
                MIXNORM_OFF.store(false, Ordering::SeqCst);
                let rb = lock_step_opts(w, &gpu, &mut b, &toks, &opts);
                for i in 0..n {
                    of += 1;
                    let same = bits(&rr[i].logits) == bits(&rb[i].logits) && rr[i].next_token == rb[i].next_token && hid(&r, i) == hid(&b, i);
                    if same {
                        eq += 1;
                    } else {
                        eprintln!("R6-MIXNORM-DIFF lockstep n={n} step={step} row={i} tok={:?}/{:?}", rr[i].next_token, rb[i].next_token);
                    }
                    toks[i] = rr[i].next_token.unwrap_or_else(|| argmax(&rr[i].logits));
                }
            }
            println!("R6-MIXNORM-BITWISE n={n} steps={STEPS} rows_equal={eq} of={of}");
            assert!(of > 0 && eq == of, "n={n}: cached-norm lockstep rows differ from the ref ({eq} of {of})");
        }

        // Solo decode (`decode_body`), n = 2.
        {
            let rows = [0usize, 1];
            let mut r = make_set(w, &gpu, &rows);
            let mut b = make_set(w, &gpu, &rows);
            assert_eq!(r.first, b.first, "solo: twin sets start from the same tokens");
            let mut toks = r.first.clone();
            let (mut eq, mut of) = (0usize, 0usize);
            for step in 0..STEPS {
                for i in 0..rows.len() {
                    MIXNORM_OFF.store(true, Ordering::SeqCst);
                    let x = decode_step_inkling2(w, toks[i], &mut r.s[i], &gpu, Some(&mut r.c[i]), DecodeOpts::default()).expect("solo ref step");
                    MIXNORM_OFF.store(false, Ordering::SeqCst);
                    let y = decode_step_inkling2(w, toks[i], &mut b.s[i], &gpu, Some(&mut b.c[i]), DecodeOpts::default()).expect("solo step");
                    of += 1;
                    if bits(&x.logits) == bits(&y.logits) && x.next_token == y.next_token && hid(&r, i) == hid(&b, i) {
                        eq += 1;
                    } else {
                        eprintln!("R6-MIXNORM-DIFF solo step={step} row={i}");
                    }
                    toks[i] = argmax(&x.logits);
                }
            }
            println!("R6-MIXNORM-BITWISE solo n=2 steps={STEPS} rows_equal={eq} of={of}");
            assert!(of > 0 && eq == of, "solo: cached-norm rows differ from the ref ({eq} of {of})");
        }
    }

    /// S4 perf r7 T3: the path behind `flag` (set = HEAD ref path) vs the r7 path (clear), twin sets from the same
    /// prompts fed the same tokens, per row bitwise on logits, next token and the final hidden row; lockstep for
    /// n in {2, 4, 9} (multi-step, block boundaries and loop passes >= 2 crossed), then solo `decode_body` n = 2 when
    /// `solo`. Prints `R7-<item>-BITWISE`.
    fn r7_flag_twin(flag: &'static std::sync::atomic::AtomicBool, item: &str, solo: bool) {
        use std::sync::atomic::Ordering;
        struct Reset(&'static std::sync::atomic::AtomicBool);
        impl Drop for Reset {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }
        let _guard = Reset(flag);
        let gguf_path = gguf_path();
        if !gguf_path.exists() {
            eprintln!("SKIP: inkling2 gguf not found: {}", gguf_path.display());
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let gguf = GgufFile::open(&gguf_path).expect("open gguf");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
        weights.convert_layers_q8_to_soa(&gpu).expect("q8 soa");
        init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");
        let w = &weights;
        let hid = |set: &Set, i: usize| bits(&set.c[i].inkling2.as_ref().expect("inkling2 decode scratch").1.final_rows_host());

        const STEPS: usize = 4;
        for n in [2usize, 4, 9] {
            let rows: Vec<usize> = (0..n).collect();
            let mut r = make_set(w, &gpu, &rows);
            let mut b = make_set(w, &gpu, &rows);
            assert_eq!(r.first, b.first, "{item} n={n}: twin sets start from the same tokens");
            let mut toks = r.first.clone();
            let opts = vec![DecodeOpts::default(); n];
            let (mut eq, mut of) = (0usize, 0usize);
            for step in 0..STEPS {
                flag.store(true, Ordering::SeqCst);
                let rr = lock_step_opts(w, &gpu, &mut r, &toks, &opts);
                flag.store(false, Ordering::SeqCst);
                let rb = lock_step_opts(w, &gpu, &mut b, &toks, &opts);
                for i in 0..n {
                    of += 1;
                    let same = bits(&rr[i].logits) == bits(&rb[i].logits) && rr[i].next_token == rb[i].next_token && hid(&r, i) == hid(&b, i);
                    if same {
                        eq += 1;
                    } else {
                        eprintln!("R7-{item}-DIFF lockstep n={n} step={step} row={i} tok={:?}/{:?}", rr[i].next_token, rb[i].next_token);
                    }
                    toks[i] = rr[i].next_token.unwrap_or_else(|| argmax(&rr[i].logits));
                }
            }
            println!("R7-{item}-BITWISE n={n} steps={STEPS} rows_equal={eq} of={of}");
            assert!(of > 0 && eq == of, "{item} n={n}: lockstep rows differ from the ref ({eq} of {of})");
        }
        if !solo {
            return;
        }
        let rows = [0usize, 1];
        let mut r = make_set(w, &gpu, &rows);
        let mut b = make_set(w, &gpu, &rows);
        assert_eq!(r.first, b.first, "{item} solo: twin sets start from the same tokens");
        let mut toks = r.first.clone();
        let (mut eq, mut of) = (0usize, 0usize);
        for step in 0..STEPS {
            for i in 0..rows.len() {
                flag.store(true, Ordering::SeqCst);
                let x = decode_step_inkling2(w, toks[i], &mut r.s[i], &gpu, Some(&mut r.c[i]), DecodeOpts::default()).expect("solo ref step");
                flag.store(false, Ordering::SeqCst);
                let y = decode_step_inkling2(w, toks[i], &mut b.s[i], &gpu, Some(&mut b.c[i]), DecodeOpts::default()).expect("solo step");
                of += 1;
                if bits(&x.logits) == bits(&y.logits) && x.next_token == y.next_token && hid(&r, i) == hid(&b, i) {
                    eq += 1;
                } else {
                    eprintln!("R7-{item}-DIFF solo step={step} row={i}");
                }
                toks[i] = argmax(&x.logits);
            }
        }
        println!("R7-{item}-BITWISE solo n=2 steps={STEPS} rows_equal={eq} of={of}");
        assert!(of > 0 && eq == of, "{item} solo: rows differ from the ref ({eq} of {of})");
    }

    /// R7 C2: lockstep gate forget / gain as one `_m` per weight vs per-row m=1 calls (`GATE_MROWS_OFF`).
    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn r7_gate_mrows_matches_ref_bitwise_real_gguf() {
        r7_flag_twin(&GATE_MROWS_OFF, "GATE-MROWS", false);
    }

    /// R7 C1: multi-query mix logits / softmax in one launch each vs the per-query loop (`MIX_MQ_OFF`).
    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn r7_mix_mq_matches_ref_bitwise_real_gguf() {
        r7_flag_twin(&crate::model::arch::inkling2_loop::driver::MIX_MQ_OFF, "MIX-MQ", true);
    }

    /// R7 C3: gate `pair_ld` + `message_gate_combine` vs rms x2 (+ transpose) and the 6-launch tail (`GATE_FUSE_OFF`).
    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn r7_gate_fuse_matches_ref_bitwise_real_gguf() {
        r7_flag_twin(&crate::model::arch::inkling2_loop::driver::GATE_FUSE_OFF, "GATE-FUSE", true);
    }

    /// R7 C4: global-layer conv taps over the m rows in one `matvec_b` vs per-row `conv_kv` (`CONV_TAPS_M_OFF`).
    #[laiath_test_macros::laiath_test(wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn r7_conv_taps_m_matches_ref_bitwise_real_gguf() {
        r7_flag_twin(&CONV_TAPS_M_OFF, "CONV-TAPS-M", false);
    }
}
