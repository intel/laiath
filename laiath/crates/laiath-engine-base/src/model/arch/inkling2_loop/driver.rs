// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 device decode driver (WP3b1b, plan.md C-DRIVER): one token through the 48-application
//! schedule on device, `lm_head_rows` (200058) logits out.
//!
//! Every sub-step is a `pub(crate)` fn over device pointers so the unit tests can call it alone; there
//! is no host fallback and no oneDNN route. The only per-step host traffic is the embedding row upload,
//! the tau upload, one routed-id D2H per MoE application (counted in `SyncCount`) and the logits D2H.
//!
//! Per application (HF `modeling_inkling2_loop.py`, mirrored by the host refs of `forward.rs`):
//! attention input (mix over the block states + current hidden, optional MessageGate on loop passes
//! >= 2) -> q/k/v projections, K/V short conv (dynamic taps on global), q/k L2 clip (tau on q only),
//! v unweighted RMS, KV write, rel_states, sink, KD2 SDP, sigmoid output gate, `attn_output`, post conv
//! -> boundary append / residual -> MLP-input mix (+ ffn gate) -> `ffn_norm` -> MoE -> post conv -> add.

use anyhow::{anyhow, bail, ensure, Result};
use laiath_kernels::elementwise as ew;
use laiath_kernels::elementwise_q4_0 as ew0;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::ptr::{null, null_mut};

use super::attention::{self, SdpCall, HEAD_DIM, N_KV_HEADS, N_Q_HEADS, REL_DIM};
use super::config::Inkling2Config;
use super::forward::{self, App};
use super::kv::{self, Inkling2State, KvView};
use super::moe::{self, MoeScratch, SyncCount};
use crate::model::forward_result::{DecodeOpts, ForwardResult};
use crate::model::utils::{embed_lookup, quant_matvec};
use crate::model::weights::{tensor_dtype, ModelWeights};

pub(crate) const H: usize = 2304;
pub(crate) const NQ: usize = N_Q_HEADS * HEAD_DIM; // 3072
pub(crate) const NKV: usize = N_KV_HEADS * HEAD_DIM; // 1024
pub(crate) const REL_N: usize = N_Q_HEADS * REL_DIM; // 384
pub(crate) const MAX_RANK: usize = 64;
pub(crate) const MAX_STATES: usize = 5;
pub(crate) const MAX_BLOCKS: usize = 4;
/// Queries one `mix_rows` call may batch into one multi-query weighted sum (S4 perf r8 M1); the prefill
/// `logit_t` region holds `MIX_MQ` weight slices of `MAX_STATES * cap`.
pub(crate) const MIX_MQ: usize = 4;
/// Epsilon of the block / message mixes (host `forward::block_mix`).
pub(crate) const MIX_EPS: f32 = 1e-6;

pub(crate) fn ck(rc: i32, what: &str) -> Result<()> {
    if rc != 0 {
        bail!("inkling2_loop driver: {what} failed rc={rc}");
    }
    Ok(())
}

/// Minimum row count for the tiled f32 matvec entry (its own 8x8 token x row tile branch).
pub(crate) const MATVEC_TILED_MIN_M: usize = 8;

/// True when `m` rows go to `laiath_matvec_f32_batched_tiled`.
pub(crate) const fn matvec_tiled(m: usize) -> bool {
    m >= MATVEC_TILED_MIN_M
}

/// K-split route (`laiath_matvec_f32_m`) bounds, from the gpu0 microbench of WP-F32MATVEC-S3p-R3
/// (decode_8k round 3): the batched/tiled entries give one sub-group a whole K row, so a small
/// `m * nrows` leaves the GPU idle (e.g. 8x1x2304 7.9 us vs <= 3.0; 8x128x2304 18.8 vs 5.0), while the
/// `_m` entry loses for short K (ncols = 64: 16.2 vs 4.3 us) and for large `m * nrows` (512x128x2304:
/// 214.7 vs 32.0 us; 64x128x2304 28.7 vs 20.0 us).
pub(crate) const MATVEC_M_MIN_NCOLS: usize = 1024;
pub(crate) const MATVEC_M_MAX_OUT: usize = 4096;

/// True when `(m, nrows, ncols)` goes to `laiath_matvec_f32_m`.
pub(crate) const fn matvec_k_split(m: usize, nrows: usize, ncols: usize) -> bool {
    ncols >= MATVEC_M_MIN_NCOLS && ncols % 64 == 0 && m * nrows <= MATVEC_M_MAX_OUT
}

/// Row-batched f32 matvec `out[t][r] = w[r] . x[t]` for `m` rows. Reuse considered: with `ksplit` (verify
/// rows only), small shapes go to the existing K-split `laiath_matvec_f32_m` (bit-identical per token to
/// `laiath_matvec_f32`); otherwise the tiled entry (bit-identical to the untiled one, ULT
/// `inkling2_matvec_tiled_bitexact`) is used for m >= 8; the untiled entry is kept for m < 8 (precedent:
/// qwen4exp_moe.rs router). Prefill chunks pass `ksplit = false`: the `_m` route reduces in another order
/// than the tiled one, and taking it only for small `m * nrows` would make a token's bits depend on the
/// chunk size it lands in (U3 `chunk_invariance_real_gguf`).
pub(crate) unsafe fn matvec_rows(w: *const f32, x: *const f32, out: *mut f32, m: usize, nrows: usize, ncols: usize, ksplit: bool) -> i32 {
    unsafe {
        if ksplit && matvec_k_split(m, nrows, ncols) {
            ew0::laiath_matvec_f32_m(w, x, out, m as i32, nrows as i32, ncols as i32)
        } else if matvec_tiled(m) {
            ew0::laiath_matvec_f32_batched_tiled(w, x, out, m as i32, nrows as i32, ncols as i32)
        } else {
            ew0::laiath_matvec_f32_batched(w, x, out, m as i32, nrows as i32, ncols as i32)
        }
    }
}

pub(crate) fn alloc_buf<T: Copy>(gpu: &GpuDevice, n: usize, what: &str) -> Result<DeviceBuffer<T>> {
    gpu.alloc::<T>(n).map_err(|e| anyhow!("inkling2_loop driver scratch {what}: {e:?}"))
}

/// Offsets (in f32) of the named regions of the scratch arena; every region is 64-byte aligned.
struct Off {
    ones: usize,
    pre: usize,
    blk: usize,
    prev: usize,
    normed: usize,
    nblk: usize,
    nprev: usize,
    mixl: usize,
    mixp: usize,
    msg: usize,
    mixout: usize,
    rows: usize,
    gout: usize,
    cat: usize,
    hid: usize,
    gf: usize,
    gg: usize,
    gt: usize,
    q: usize,
    kraw: usize,
    vraw: usize,
    kc: usize,
    vc: usize,
    vn: usize,
    taps: usize,
    rel: usize,
    sink: usize,
    o: usize,
    gl: usize,
    gs: usize,
    gated: usize,
    aout: usize,
    a: usize,
    res: usize,
    x: usize,
    x2: usize,
    nm: usize,
    rl: usize,
    moe_out: usize,
    cv: usize,
    fin: usize,
    total: usize,
}

impl Off {
    fn new() -> Self {
        let mut t = 0usize;
        let mut take = |n: usize| {
            let o = t;
            t += n.div_ceil(16) * 16;
            o
        };
        let ones = take(NQ);
        let pre = take(H);
        let blk = take(MAX_BLOCKS * H);
        let prev = take(MAX_BLOCKS * H);
        let normed = take(MAX_STATES * H);
        let nblk = take(MAX_STATES * H);
        let nprev = take(MAX_STATES * H);
        // `[nq][ns]` logits / weights of one mix call (nq <= 4 queries, S4 perf r7 C1).
        let mixl = take(4 * MAX_STATES);
        let mixp = take(4 * MAX_STATES);
        let msg = take(4 * H);
        let mixout = take(3 * H);
        let rows = take(3 * H);
        let gout = take(H);
        let cat = take(2 * H);
        let hid = take(MAX_RANK);
        let gf = take(H);
        let gg = take(H);
        let gt = take(H);
        let q = take(NQ);
        let kraw = take(NKV);
        let vraw = take(NKV);
        let kc = take(NKV);
        let vc = take(NKV);
        let vn = take(NKV);
        let taps = take(32);
        let rel = take(REL_N);
        let sink = take(N_Q_HEADS);
        let o = take(NQ);
        let gl = take(NQ);
        let gs = take(NQ);
        let gated = take(NQ);
        let aout = take(H);
        let a = take(H);
        let res = take(H);
        let x = take(H);
        let x2 = take(H);
        let nm = take(H);
        let rl = take(128);
        let moe_out = take(H);
        let cv = take(H);
        let fin = take(H);
        let total = t;
        Self {
            ones, pre, blk, prev, normed, nblk, nprev, mixl, mixp, msg, mixout, rows, gout, cat, hid, gf, gg, gt, q, kraw, vraw, kc, vc, vn,
            taps, rel, sink, o, gl, gs, gated, aout, a, res, x, x2, nm, rl, moe_out, cv, fin, total,
        }
    }
}

/// Persistent decode scratch (one per `GpuSessionCache`), plus the per-step block bookkeeping.
pub struct DecodeScratch {
    f: DeviceBuffer<f32>,
    o: Off,
    hs: [DeviceBuffer<f32>; 2],
    pub(super) cur: usize,
    bf: DeviceBuffer<u16>,
    tau: DeviceBuffer<f32>,
    /// `[LM_GROUP][lm_rows]` logits of one `lm_head_logits` call (row 0 is the 1-row result).
    logits: DeviceBuffer<f32>,
    /// `[LM_GROUP][H]` bf16 lm_head input of the SOA route.
    lm_bf: DeviceBuffer<u16>,
    lm_rows: usize,
    pub(crate) moe: MoeScratch,
    pub(crate) sync: SyncCount,
    /// Per-session counters of the chunked prefill (WP3b2a); they live beside the decode scratch because the
    /// session cache field set is closed (RT-158). The chunk-sized prefill arena itself is one engine-wide
    /// buffer (`Inkling2GlobalWeights::prefill`), so a session adds no chunk-sized scratch (RA-3 counts
    /// one set; t131 H3b).
    pub(crate) prefill: super::prefill::PrefillLog,
    /// Block states held in `blk[0..nb]`; `n_pre` = blocks after the prelude.
    pub(super) nb: usize,
    n_pre: usize,
    /// Batch SDP buffers of the layer-lockstep cascade path; built on first use, held by row 0's scratch.
    casc: Option<CascBufs>,
    /// Batched lockstep step scratch (WP-LOCKSTEP-BATCH); built on first use, held by row 0's scratch.
    pub(super) lockstep: Option<super::lockstep::LockstepScratch>,
}

impl DecodeScratch {
    /// `moe_chunk` sizes the MoE scratch (decode calls it with m = 1 only, so `alloc_pair` passes 1),
    /// `lm_rows` the logits buffer.
    pub fn alloc(gpu: &GpuDevice, moe_chunk: usize, lm_rows: usize) -> Result<Self> {
        let o = Off::new();
        let f = alloc_buf::<f32>(gpu, o.total, "arena")?;
        let ones = vec![1.0f32; NQ];
        f.copy_from_host(&ones).map_err(|e| anyhow!("inkling2_loop driver ones: {e:?}"))?;
        Ok(Self {
            f,
            o,
            hs: [alloc_buf(gpu, H, "h0")?, alloc_buf(gpu, H, "h1")?],
            cur: 0,
            bf: alloc_buf(gpu, 2 * NQ, "bf16")?,
            tau: alloc_buf(gpu, 4, "tau")?,
            logits: alloc_buf(gpu, LM_GROUP * lm_rows.max(1), "logits")?,
            lm_bf: alloc_buf(gpu, LM_GROUP * H, "lm_bf16")?,
            lm_rows,
            moe: MoeScratch::alloc(gpu, moe_chunk.max(1))?,
            sync: SyncCount::default(),
            prefill: Default::default(),
            nb: 0,
            n_pre: 0,
            casc: None,
            lockstep: None,
        })
    }

    /// Request reset of a recycled scratch (`Inkling2Recycle`): block bookkeeping and the prefill chunk log.
    /// No device work; every kernel writes its scratch before reading it within a chunk/step.
    pub fn reset_for_request(&mut self) {
        self.nb = 0;
        self.n_pre = 0;
        self.cur = 0;
        // The chunk-sized prefill arena is engine-wide (`Inkling2GlobalWeights::prefill`); the pair holds only
        // its per-session counters, so the request reset clears the chunk log here.
        self.prefill.chunk_log.clear();
    }

    fn p(&self, off: usize) -> *mut f32 {
        // SAFETY: every offset of `Off` is inside the `o.total` allocation.
        unsafe { self.f.as_mut_ptr().add(off) }
    }
    pub(super) fn ones(&self) -> *const f32 {
        self.p(self.o.ones)
    }
    pub(super) fn h(&self) -> *mut f32 {
        self.hs[self.cur].as_mut_ptr()
    }
    pub(super) fn h_other(&self) -> *mut f32 {
        self.hs[1 - self.cur].as_mut_ptr()
    }
    pub(super) fn blk(&self, i: usize) -> *mut f32 {
        self.p(self.o.blk + i * H)
    }
    /// Previous-pass state `i` (loop layers, pass >= 2); read by the batched lockstep step.
    pub(super) fn prev(&self, i: usize) -> *const f32 {
        self.p(self.o.prev + i * H)
    }
    /// `[MAX_STATES][H]` cached `rms_rows(blk(k))` for `k < nb` (written by `push_block`); slot `nb` is the
    /// scratch slot of the normalised `last` state of a `mix_cached` call.
    pub(super) fn nblk(&self) -> *mut f32 {
        self.p(self.o.nblk)
    }
    /// `[MAX_STATES][H]` cached `rms_rows(prev(k))` for `k <= n_prev` (written by `app_enter` on a loop restart).
    pub(super) fn nprev(&self) -> *mut f32 {
        self.p(self.o.nprev)
    }
    /// Boundary: block state `nb` = `src`, plus its cached normalised copy `nblk[nb]` (read by `mix_cached`).
    /// The norm reads `blk(nb)` itself, so the cache holds exactly the bits `mix` computes from that state.
    pub(super) unsafe fn push_block(&mut self, src: *const f32) -> Result<()> {
        ensure!(self.nb < MAX_BLOCKS, "inkling2_loop: block states overflow");
        unsafe {
            copy_f32(self.blk(self.nb), src, H)?;
            rms_rows(self.blk(self.nb), self.ones(), self.nblk().add(self.nb * H), 1, H, MIX_EPS)?;
        }
        self.nb += 1;
        Ok(())
    }
    /// Test-only: the final hidden row `h` and the output-mix row `mixout` of the last step, `[2][H]` on the host.
    #[cfg(test)]
    pub(crate) fn final_rows_host(&self) -> Vec<f32> {
        let mut out = vec![0f32; H];
        self.hs[self.cur].copy_to_host(&mut out).expect("h D2H");
        let mut arena = vec![0f32; self.o.total];
        self.f.copy_to_host(&mut arena).expect("arena D2H");
        out.extend_from_slice(&arena[self.o.mixout..self.o.mixout + H]);
        out
    }
}

/// `dst = src` over `n` f32 (no device copy kernel exists: zero + `scaled_add(1)`).
pub(crate) unsafe fn copy_f32(dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
    unsafe {
        ck(ew::laiath_zero(dst, n as i32), "zero")?;
        ck(ew::laiath_scaled_add(dst, src, 1.0, n as i32), "copy")
    }
}

/// RMSNorm over `rows` rows of `cols` (decode and prefill alike): one T=8 workgroup per row
/// (`laiath_esimd_rms_norm_mt`, SLM tree-reduce; same math as the single-work-item kernel, only the
/// summation order differs, so decode m=1 and prefill m>1 stay the same function).
pub(crate) unsafe fn rms_rows(x: *const f32, w: *const f32, dst: *mut f32, rows: usize, cols: usize, eps: f32) -> Result<()> {
    unsafe { ck(ew::laiath_esimd_rms_norm_mt(x, w, dst, rows as i32, cols as i32, eps), "rms_norm") }
}

/// Device pointers of one MessageGate (`down` [rank][2H], `forget` / `gain` [H][rank]).
#[derive(Clone, Copy)]
pub(crate) struct GateP {
    pub down: *const f32,
    pub forget: *const f32,
    pub gain: *const f32,
    pub rank: usize,
}

/// MessageGate (host `forward::controller`): `h - f*h + g*m` with `f/g = tanh(W * down(rms(h)|rms(m)))`.
/// `out` must not alias `h` or `m`.
pub(crate) unsafe fn message_gate(sc: &DecodeScratch, h: *const f32, m: *const f32, g: &GateP, out: *mut f32, eps: f32) -> Result<()> {
    ensure!(g.rank <= MAX_RANK, "inkling2_loop: gate rank {} > {MAX_RANK}", g.rank);
    let (cat, hid, f, gg, t) = (sc.p(sc.o.cat), sc.p(sc.o.hid), sc.p(sc.o.gf), sc.p(sc.o.gg), sc.p(sc.o.gt));
    let fused = !gate_fuse_off();
    unsafe {
        if fused {
            // S4 perf r7 C3: `[rms(h) | rms(m)]` in one launch (m = 1 row of the `[m][2H]` interleave = the
            // `cat` layout; bitwise to the two `rms_rows`, ULT test_inkling2_r4_rms_pair_ld_bitwise).
            ck(ew::laiath_esimd_rms_norm_mt_pair_ld(h, m, sc.ones(), cat, 1, H as i32, eps, (2 * H) as i32), "gate cat")?;
        } else {
            rms_rows(h, sc.ones(), cat, 1, H, eps)?;
            rms_rows(m, sc.ones(), cat.add(H), 1, H, eps)?;
        }
        ck(ew::laiath_matvec_f32(g.down, cat, hid, g.rank as i32, (2 * H) as i32), "gate down")?;
        ck(ew::laiath_matvec_f32(g.forget, hid, f, H as i32, g.rank as i32), "gate forget")?;
        ck(ew::laiath_matvec_f32(g.gain, hid, gg, H as i32, g.rank as i32), "gate gain")?;
        if fused {
            // Fused tanh(f), tanh(g), g*m + h - f*h (bit-identical to the 6-launch chain below, ULT K-U1).
            return ck(ew::laiath_inkling2_message_gate_combine_f32(f, gg, h, m, out, H as i32), "gate combine");
        }
        ck(ew::laiath_esimd_logit_softcap(f, 1.0, H as i32), "gate tanh f")?;
        ck(ew::laiath_esimd_logit_softcap(gg, 1.0, H as i32), "gate tanh g")?;
        ck(ew::laiath_esimd_mul(f, h, t, H as i32), "gate f*h")?;
        ck(ew::laiath_esimd_mul(gg, m, out, H as i32), "gate g*m")?;
        ck(ew::laiath_scaled_add(out, h, 1.0, H as i32), "gate +h")?;
        ck(ew::laiath_scaled_add(out, t, -1.0, H as i32), "gate -f*h")
    }
}

/// Test-only (S4 perf r7 C3): when set, `message_gate` and the lockstep gate run the HEAD chains (rms x2
/// (+ transpose) and the 6-launch tail) instead of `rms_norm_mt_pair_ld` + `message_gate_combine`.
#[cfg(test)]
pub(crate) static GATE_FUSE_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
pub(crate) fn gate_fuse_off() -> bool {
    #[cfg(test)]
    {
        GATE_FUSE_OFF.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test-only (S4 perf r7 C1): when set, `mix_normed` runs the per-query logit / scale / softmax loop (HEAD).
#[cfg(test)]
pub(crate) static MIX_MQ_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn mix_mq_off() -> bool {
    #[cfg(test)]
    {
        MIX_MQ_OFF.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Block / message mix (host `forward::block_mix`): rms-normalise each state (eps 1e-6), per query
/// `softmax(normed . q / sqrt(H))` weights over the states, `outs[j]` = weighted sum of the normed rows.
pub(crate) unsafe fn mix(sc: &DecodeScratch, states: &[*const f32], queries: &[*const f32], outs: &[*mut f32]) -> Result<()> {
    let ns = states.len();
    ensure!(ns >= 1 && ns <= MAX_STATES, "inkling2_loop: mix over {ns} states");
    ensure!(queries.len() == outs.len(), "inkling2_loop: mix queries/outs mismatch");
    let normed = sc.p(sc.o.normed);
    unsafe {
        for (i, s) in states.iter().enumerate() {
            rms_rows(*s, sc.ones(), normed.add(i * H), 1, H, MIX_EPS)?;
        }
        mix_normed(sc, normed, ns, queries, outs)
    }
}

/// Test-only (S4 perf r6 A): when set, every `mix_cached` call runs `mix` (HEAD path: every state normalised per
/// call into `normed`) instead of reading the cached normalised states.
#[cfg(test)]
pub(crate) static MIXNORM_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Decode `mix` with cached normalised states: `normed[0..nc]` already hold `rms_rows(states[k])` (written when the
/// state was written: `push_block`, `app_enter`), so only `states[nc]` (the `last` state, if `nc < ns`) is
/// normalised, into `normed[nc]`. `laiath_esimd_rms_norm_mt` computes row r from row r alone (one workgroup per
/// row), so the logits / softmax / weighted sum read the same bits as `mix` over `states` (S4 perf r6 A).
pub(crate) unsafe fn mix_cached(
    sc: &DecodeScratch, states: &[*const f32], normed: *mut f32, nc: usize, queries: &[*const f32], outs: &[*mut f32],
) -> Result<()> {
    #[cfg(test)]
    if MIXNORM_OFF.load(std::sync::atomic::Ordering::SeqCst) {
        return unsafe { mix(sc, states, queries, outs) };
    }
    let ns = states.len();
    ensure!(ns >= 1 && ns <= MAX_STATES, "inkling2_loop: mix over {ns} states");
    ensure!(nc <= ns && ns - nc <= 1, "inkling2_loop: mix over {ns} states with {nc} cached");
    unsafe {
        if nc < ns {
            rms_rows(states[nc], sc.ones(), normed.add(nc * H), 1, H, MIX_EPS)?;
        }
        mix_normed(sc, normed, ns, queries, outs)
    }
}

/// Per query: `softmax(normed . q / sqrt(H))` over the `ns` normalised rows, `outs[j]` = their weighted sum.
/// S4 perf r7 C1: with `nq > 1` queries stored contiguously (`queries[j] = queries[0] + j*H`: the message and
/// global-input query tensors) and `ns > 1`, the logits of all queries are one K-split `laiath_matvec_f32_m`
/// (row j bitwise to the solo `laiath_matvec_f32`, KB5), one `mul_scalar` over `nq*ns` and one
/// `softmax(nrows = nq)` (one sub-group per row, row j independent of the others); the weighted sum stays per
/// query. Same function per query as the loop below (T3 `MIX_MQ_OFF`).
unsafe fn mix_normed(sc: &DecodeScratch, normed: *const f32, ns: usize, queries: &[*const f32], outs: &[*mut f32]) -> Result<()> {
    let (l, pr) = (sc.p(sc.o.mixl), sc.p(sc.o.mixp));
    let nq = queries.len();
    unsafe {
        if nq > 1 && ns > 1 && !mix_mq_off() && queries.iter().enumerate().all(|(j, q)| *q == queries[0].add(j * H)) {
            ensure!(nq * ns <= 4 * MAX_STATES, "inkling2_loop: mix {nq} queries x {ns} states exceed the logit scratch");
            ck(ew0::laiath_matvec_f32_m(normed, queries[0], l, nq as i32, ns as i32, H as i32), "mix logits m")?;
            ck(ew::laiath_esimd_mul_scalar(l, 1.0 / (H as f32).sqrt(), (nq * ns) as i32), "mix scale")?;
            ck(ew::laiath_softmax(l, pr, nq as i32, ns as i32), "mix softmax")?;
            for (j, out) in outs.iter().enumerate() {
                ck(ew::laiath_weighted_sum_rows(*out, normed, pr.add(j * ns), ns as i32, H as i32), "mix weighted sum")?;
            }
            return Ok(());
        }
        for (q, out) in queries.iter().zip(outs) {
            if ns == 1 {
                copy_f32(*out, normed, H)?;
                continue;
            }
            ck(ew::laiath_matvec_f32(normed, *q, l, ns as i32, H as i32), "mix logits")?;
            ck(ew::laiath_esimd_mul_scalar(l, 1.0 / (H as f32).sqrt(), ns as i32), "mix scale")?;
            ck(ew::laiath_softmax(l, pr, 1, ns as i32), "mix softmax")?;
            ck(ew::laiath_weighted_sum_rows(*out, normed, pr, ns as i32, H as i32), "mix weighted sum")?;
        }
    }
    Ok(())
}

/// Global-layer input rows (host `forward::global_inputs`): 3-query mix, per-row gate j with message j
/// on loop passes >= 2 (`gates` Some), then the weighted `attn_{q,k,v}_inp_norm`. Rows land in `rows`.
pub(crate) unsafe fn global_rows(
    sc: &DecodeScratch, states: &[*const f32], q3: [*const f32; 3], gates: Option<([*const f32; 3], [GateP; 3])>,
    inp_norm: [*const f32; 3], eps: f32, rows: [*mut f32; 3], cached: bool,
) -> Result<()> {
    let mo = [sc.p(sc.o.mixout), sc.p(sc.o.mixout + H), sc.p(sc.o.mixout + 2 * H)];
    unsafe {
        if cached {
            // Decode: `states` = [blk(0..nb), h] with `nblk[0..nb]` cached.
            mix_cached(sc, states, sc.nblk(), states.len() - 1, &q3, &mo)?;
        } else {
            mix(sc, states, &q3, &mo)?;
        }
        for j in 0..3 {
            let src = match &gates {
                Some((msgs, gw)) => {
                    message_gate(sc, mo[j], msgs[j], &gw[j], sc.p(sc.o.gout), eps)?;
                    sc.p(sc.o.gout) as *const f32
                }
                None => mo[j] as *const f32,
            };
            rms_rows(src, inp_norm[j], rows[j], 1, H, eps)?;
        }
    }
    Ok(())
}

/// Sliding-layer input rows (host `forward::sliding_inputs`): with gates (loop pass >= 2) row j =
/// `attn_norm(gate_j(x0, m_j))`; otherwise one row `attn_norm(x0)` returned three times.
pub(crate) unsafe fn sliding_rows(
    sc: &DecodeScratch, x0: *const f32, gates: Option<([*const f32; 3], [GateP; 3])>, attn_norm: *const f32, eps: f32,
    rows: [*mut f32; 3],
) -> Result<[*const f32; 3]> {
    unsafe {
        match gates {
            Some((msgs, gw)) => {
                for j in 0..3 {
                    message_gate(sc, x0, msgs[j], &gw[j], sc.p(sc.o.gout), eps)?;
                    rms_rows(sc.p(sc.o.gout), attn_norm, rows[j], 1, H, eps)?;
                }
                Ok([rows[0], rows[1], rows[2]])
            }
            None => {
                rms_rows(x0, attn_norm, rows[0], 1, H, eps)?;
                Ok([rows[0]; 3])
            }
        }
    }
}

/// The three attention input rows of an application. The q row is the source of every q-side op
/// (`attn_q`, `attn_rel`, `attn_sink_proj`, `attn_gate`), the k row feeds `attn_k` and the K conv taps,
/// the v row feeds `attn_v` and the V conv taps.
#[derive(Clone, Copy)]
pub(crate) struct AttnRows {
    pub q: *const f32,
    pub k: *const f32,
    pub v: *const f32,
}

impl AttnRows {
    pub(crate) fn q_side(&self) -> *const f32 {
        self.q
    }
}

/// `sink[24] = W_sink [24][H] . src`.
pub(crate) unsafe fn sink_logits(src: *const f32, w: *const f32, out: *mut f32) -> Result<()> {
    unsafe { ck(ew::laiath_matvec_f32(w, src, out, N_Q_HEADS as i32, H as i32), "sink") }
}

/// `out = sigmoid(gate_logits) * attn_o` over `[3072]`.
pub(crate) unsafe fn gate_apply(sc: &DecodeScratch, gate_logits: *const f32, attn_o: *const f32, out: *mut f32) -> Result<()> {
    let gs = sc.p(sc.o.gs);
    unsafe {
        ck(ew::laiath_esimd_sigmoid(gate_logits, gs, NQ as i32), "gate sigmoid")?;
        ck(ew::laiath_esimd_mul(attn_o, gs, out, NQ as i32), "gate mul")
    }
}

/// q: scale + clip (+ `q_tau`), k: clip (+ `k_tau`, null in the forward: HF applies no tau to K). In place.
pub(crate) unsafe fn clip_qk(q: *mut f32, k: *mut f32, q_scale: *const f32, q_tau: *const f32, k_tau: *const f32, thr: f32) -> Result<()> {
    unsafe {
        ck(ew::laiath_inkling2_l2clip_scale_f32(q, q, q_scale, q_tau, thr, 1, N_Q_HEADS as i32, HEAD_DIM as i32), "q clip")?;
        ck(ew::laiath_inkling2_l2clip_scale_f32(k, k, null(), k_tau, thr, 1, N_KV_HEADS as i32, HEAD_DIM as i32), "k clip")
    }
}

/// K or V short conv: static on sliding (`proj` None), dynamic taps `proj . row` on global.
pub(crate) unsafe fn conv_kv(
    x: *const f32, w: *const f32, proj: Option<*const f32>, row: *const f32, taps: *mut f32, state: *mut f32, out: *mut f32,
) -> Result<()> {
    unsafe {
        match proj {
            Some(p) => {
                ck(ew::laiath_matvec_f32(p, row, taps, (N_KV_HEADS * 4) as i32, H as i32), "conv taps")?;
                forward::short_conv(x, w, taps, state, out, 1, NKV as i32, N_KV_HEADS as i32)
            }
            None => forward::short_conv(x, w, null(), state, out, 1, NKV as i32, N_KV_HEADS as i32),
        }
    }
}

/// Write one K or V row at the logical position `pos` through the slot's block table.
pub(crate) unsafe fn kv_write(pool: *mut u16, bt: *const i32, n_blocks: usize, pos: usize, src: *const f32) -> Result<()> {
    unsafe {
        ck(
            ew0::laiath_kv_write_pos_bf16_paged(pool, bt, 0, n_blocks as i32, kv::PAGE as i32, pos as i32, NKV as i32, src),
            "kv write",
        )
    }
}

/// `dst = a + b` over `[H]`.
pub(crate) unsafe fn residual_add(a: *const f32, b: *const f32, dst: *mut f32) -> Result<()> {
    unsafe { ck(ew::laiath_esimd_add(a, b, dst, H as i32), "residual add") }
}

// ---------------------------------------------------------------------------------------------
// Row-batched forms (WP3b2a): the same sub-steps over `m` token rows. Every buffer is laid out as
// `[state or slot][cap][width]`, so a state's `m` live rows are contiguous at its base pointer.
// ---------------------------------------------------------------------------------------------

/// Raw scratch pointers of the row-batched sub-steps (`cap` = rows reserved per state).
#[derive(Clone, Copy)]
pub(crate) struct RowBufs {
    pub ones: *const f32,
    pub cap: usize,
    /// `[MAX_STATES][cap][H]` normalised states.
    pub normed: *mut f32,
    /// `[MAX_STATES][cap]` logits / weights (+ a transposed twin).
    pub logit: *mut f32,
    pub logit_t: *mut f32,
    /// `[2][cap][H]` rms rows and the `[cap][2H]` interleave of them.
    pub cat: *mut f32,
    pub cat_t: *mut f32,
    /// `[cap][MAX_RANK]`.
    pub hid: *mut f32,
    pub gf: *mut f32,
    pub gg: *mut f32,
    pub gt: *mut f32,
    /// `[cap][H]` gated-row staging and `[3][cap][H]` mix outputs.
    pub gout: *mut f32,
    pub mixout: *mut f32,
    /// `matvec_rows` may take the K-split route (verify rows only, never a prefill chunk).
    pub ksplit: bool,
}

/// Row-batched MessageGate over `m` rows: `out = h - f*h + g*msg` per row. `out` aliases neither input.
pub(crate) unsafe fn message_gate_rows(b: &RowBufs, m: usize, h: *const f32, msg: *const f32, g: &GateP, out: *mut f32, eps: f32) -> Result<()> {
    unsafe { message_gate_rows_h(b, m, h, msg, g, out, eps, false) }
}

/// True in the reference run of the e2e glue check (`MIX_SPAN_OFF`, test builds only).
#[inline]
fn glue_ref_chain() -> bool {
    #[cfg(test)]
    {
        MIX_SPAN_OFF.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `message_gate_rows` body. `h_ready`: the h half of `b.cat_t` (`[m][2H]`, columns `0..H`) already holds
/// `rms(h)` from `laiath_esimd_rms_norm_mt_pair_ld` (S4 perf r4 F2b: `sliding_rows_m` normalises `x0` once for
/// its three gates); only the message half is normalised here. The reference chain ignores it.
#[allow(clippy::too_many_arguments)]
unsafe fn message_gate_rows_h(
    b: &RowBufs, m: usize, h: *const f32, msg: *const f32, g: &GateP, out: *mut f32, eps: f32, h_ready: bool,
) -> Result<()> {
    ensure!(g.rank <= MAX_RANK, "inkling2_loop: gate rank {} > {MAX_RANK}", g.rank);
    ensure!(m >= 1 && m <= b.cap, "inkling2_loop: gate rows {m} outside 1..={}", b.cap);
    let n = m * H;
    // The reference run keeps the HEAD chains (rms x2 + transpose; 6-launch combine).
    let ref_chain = glue_ref_chain();
    unsafe {
        if ref_chain {
            rms_rows(h, b.ones, b.cat, m, H, eps)?;
            rms_rows(msg, b.ones, b.cat.add(n), m, H, eps)?;
            ck(ew::laiath_transpose_htd_to_thd_f32(b.cat, b.cat_t, 2, m as i32, H as i32), "gate cat")?;
        } else {
            // S4 perf r4 F2: both rms rows written straight into the `[m][2H]` interleave, each row bitwise equal
            // to rms_rows + transpose (ULT test_inkling2_r4_rms_pair_ld_bitwise). Writes `m * 2H <= cap * 2H`.
            let x0 = if h_ready { null() } else { h };
            ck(ew::laiath_esimd_rms_norm_mt_pair_ld(x0, msg, b.ones, b.cat_t, m as i32, H as i32, eps, (2 * H) as i32), "gate cat")?;
        }
        ck(matvec_rows(g.down, b.cat_t, b.hid, m, g.rank, 2 * H, b.ksplit), "gate down")?;
        ck(matvec_rows(g.forget, b.hid, b.gf, m, H, g.rank, b.ksplit), "gate forget")?;
        ck(matvec_rows(g.gain, b.hid, b.gg, m, H, g.rank, b.ksplit), "gate gain")?;
        // Fused tanh(gf), tanh(gg), g*m + h - f*h in one launch (bit-identical to the 6-launch chain below,
        // ULT K-U1). gf/gg/gt have no reader after this call.
        if !ref_chain {
            return ck(ew::laiath_inkling2_message_gate_combine_f32(b.gf, b.gg, h, msg, out, n as i32), "gate combine");
        }
        ck(ew::laiath_esimd_logit_softcap(b.gf, 1.0, n as i32), "gate tanh f")?;
        ck(ew::laiath_esimd_logit_softcap(b.gg, 1.0, n as i32), "gate tanh g")?;
        ck(ew::laiath_esimd_mul(b.gf, h, b.gt, n as i32), "gate f*h")?;
        ck(ew::laiath_esimd_mul(b.gg, msg, out, n as i32), "gate g*m")?;
        ck(ew::laiath_scaled_add(out, h, 1.0, n as i32), "gate +h")?;
        ck(ew::laiath_scaled_add(out, b.gt, -1.0, n as i32), "gate -f*h")
    }
}

/// Test-only: when set, `mix_rows` runs the HEAD per-slot logit loop (reference run of the e2e glue check).
#[cfg(test)]
pub(crate) static MIX_SPAN_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test-only: when set, `mix_rows` runs one `_m_rows` weighted sum per query (HEAD, reference run of the
/// S4 perf r8 M1 check) instead of one multi-query `laiath_mix_wsum_f32_mq_rows` launch.
#[cfg(test)]
pub(crate) static MIX_WSUM_FUSED_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Test-only: multi-query weighted-sum launches (route control of the r8 M1 e2e check).
#[cfg(test)]
pub(crate) static MIX_MQ_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Row-batched block / message mix over `m` rows: per row `softmax(normed . q / sqrt(H))` over the
/// states, weighted sum of the normed rows. `nbase` = `[ns][cap][H]` normalised states (slot stride
/// `b.cap * H`); slots `0..ns-1` are already normalised, and the last slot is normalised here from `fresh`
/// when it is `Some` (else it is read as normalised too). `widx` = the row-index table for k = ns (C-WIDX).
/// Reuse considered: the existing gathered weighted-sum entry `laiath_moe_weighted_sum_f32_m_rows` replaces
/// transpose + zero + ns x `laiath_scaled_add_ptr_m`; bit-identical (ULT `inkling2_mix_wsum_bitexact`).
pub(crate) unsafe fn mix_rows(
    b: &RowBufs, m: usize, nbase: *mut f32, ns: usize, fresh: Option<*const f32>, widx: *const i32, queries: &[*const f32], outs: &[*mut f32],
) -> Result<()> {
    ensure!(ns >= 1 && ns <= MAX_STATES, "inkling2_loop: mix over {ns} states");
    ensure!(queries.len() == outs.len(), "inkling2_loop: mix queries/outs mismatch");
    ensure!(m >= 1 && m <= b.cap, "inkling2_loop: mix rows {m} outside 1..={}", b.cap);
    let n = m * H;
    #[cfg(test)]
    let wsum_fused_off = MIX_WSUM_FUSED_OFF.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let wsum_fused_off = false;
    // S4 perf r8 M1: several queries over the same states share one weighted-sum launch that reads each
    // state value once (`laiath_mix_wsum_f32_mq_rows`, each output bitwise equal to its `_m_rows` call, K-T1
    // test_inkling2_r8_mix_wsum_mq_bitwise). Query qi's weights go to the `logit_t` slice qi.
    // The MIX_SPAN_OFF reference chain keeps its HEAD softmax buffers, so it also keeps the per-query sum.
    let mq = !wsum_fused_off && !glue_ref_chain() && ns > 1 && queries.len() > 1 && queries.len() <= MIX_MQ;
    if mq {
        let lo = nbase as usize;
        let hi = lo + ns * b.cap * H * std::mem::size_of::<f32>();
        for o in outs {
            let (a, z) = (*o as usize, *o as usize + n * std::mem::size_of::<f32>());
            ensure!(z <= lo || a >= hi, "inkling2_loop: multi-query mix output overlaps the states");
        }
    }
    unsafe {
        if let Some(s) = fresh {
            rms_rows(s, b.ones, nbase.add((ns - 1) * b.cap * H), m, H, MIX_EPS)?;
        }
        for (qi, (q, out)) in queries.iter().zip(outs).enumerate() {
            if ns == 1 {
                copy_f32(*out, nbase, n)?;
                continue;
            }
            // Full chunk: the ns slots sit at stride `cap * H == m * H`, i.e. one `[ns*m][H]` row block, and the
            // output `logit[i*m + t]` is the layout the loop below writes. One launch instead of ns: the tiled
            // matvec computes each (t, r) independently of M (ULT `inkling2_matvec_tiled_bitexact`). K-split is
            // excluded: its `_m` route reduces in another order (see the comment at `matvec_rows`).
            #[cfg(test)]
            let span_off = MIX_SPAN_OFF.load(std::sync::atomic::Ordering::SeqCst);
            #[cfg(not(test))]
            let span_off = false;
            if !span_off && !b.ksplit && m == b.cap && ns > 1 {
                ensure!(ns * m <= MAX_STATES * b.cap, "inkling2_loop: mix logit span {} exceeds the logit region", ns * m);
                ck(matvec_rows(*q, nbase, b.logit, ns * m, 1, H, false), "mix logits")?;
            } else {
                for i in 0..ns {
                    ck(matvec_rows(*q, nbase.add(i * b.cap * H), b.logit.add(i * m), m, 1, H, b.ksplit), "mix logits")?;
                }
            }
            // [ns][m] -> [m][ns], scale, softmax over the states; the weights stay [m][ns].
            let scale = 1.0 / (H as f32).sqrt();
            let wts = if span_off {
                ck(ew::laiath_transpose_htd_to_thd_f32(b.logit, b.logit_t, ns as i32, m as i32, 1), "mix logits T")?;
                ck(ew::laiath_esimd_mul_scalar(b.logit_t, scale, (ns * m) as i32), "mix scale")?;
                ck(ew::laiath_softmax(b.logit_t, b.logit, m as i32, ns as i32), "mix softmax")?;
                b.logit
            } else {
                // S4 perf r4 F1: the three launches above in one, bitwise per row (ULT
                // test_inkling2_r4_softmax_cols_scaled_bitwise). Reads `logit` [ns][m], writes `logit_t` [m][ns]
                // (distinct regions: the kernel refuses src/dst overlap).
                let wt = if mq { b.logit_t.add(qi * MAX_STATES * b.cap) } else { b.logit_t };
                ck(ew::laiath_softmax_cols_scaled(b.logit, wt, m as i32, ns as i32, scale), "mix softmax")?;
                wt
            };
            if !mq {
                ck(ew0::laiath_moe_weighted_sum_f32_m_rows(nbase, widx, wts, null(), *out, null_mut(), m as i32, ns as i32, H as i32), "mix weighted sum")?;
            }
        }
        if mq {
            let d = |j: usize| if j < outs.len() { outs[j] } else { null_mut() };
            let ws = (MAX_STATES * b.cap) as i32;
            ck(
                ew0::laiath_mix_wsum_f32_mq_rows(nbase, widx, b.logit_t, ws, d(0), d(1), d(2), d(3), outs.len() as i32, m as i32, ns as i32, H as i32),
                "mix weighted sum mq",
            )?;
            #[cfg(test)]
            MIX_MQ_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    Ok(())
}

/// HEAD `mix_rows` verbatim (reference for U4 / U6): normalises every raw state per call.
#[cfg(test)]
pub(crate) unsafe fn mix_rows_ref(b: &RowBufs, m: usize, states: &[*const f32], queries: &[*const f32], outs: &[*mut f32]) -> Result<()> {
    let ns = states.len();
    ensure!(ns >= 1 && ns <= MAX_STATES, "inkling2_loop: mix over {ns} states");
    ensure!(queries.len() == outs.len(), "inkling2_loop: mix queries/outs mismatch");
    ensure!(m >= 1 && m <= b.cap, "inkling2_loop: mix rows {m} outside 1..={}", b.cap);
    let n = m * H;
    unsafe {
        for (i, s) in states.iter().enumerate() {
            rms_rows(*s, b.ones, b.normed.add(i * b.cap * H), m, H, MIX_EPS)?;
        }
        for (q, out) in queries.iter().zip(outs) {
            if ns == 1 {
                copy_f32(*out, b.normed, n)?;
                continue;
            }
            for i in 0..ns {
                ck(matvec_rows(*q, b.normed.add(i * b.cap * H), b.logit.add(i * m), m, 1, H, b.ksplit), "mix logits")?;
            }
            // [ns][m] -> [m][ns], scale, softmax over the states, back to [ns][m].
            ck(ew::laiath_transpose_htd_to_thd_f32(b.logit, b.logit_t, ns as i32, m as i32, 1), "mix logits T")?;
            ck(ew::laiath_esimd_mul_scalar(b.logit_t, 1.0 / (H as f32).sqrt(), (ns * m) as i32), "mix scale")?;
            ck(ew::laiath_softmax(b.logit_t, b.logit, m as i32, ns as i32), "mix softmax")?;
            ck(ew::laiath_transpose_htd_to_thd_f32(b.logit, b.logit_t, m as i32, ns as i32, 1), "mix weights T")?;
            ck(ew::laiath_zero(*out, n as i32), "mix zero")?;
            for i in 0..ns {
                // dst[t*H + j] += w_i[t] * normed_i[t*H + j] (the `m >= 0` form of the KD-10 kernel).
                ck(ew::laiath_scaled_add_ptr_m(*out, b.normed.add(i * b.cap * H), b.logit_t.add(i * m), m as i32, H as i32), "mix weighted sum")?;
            }
        }
    }
    Ok(())
}


/// Row-batched `global_rows`: 3-query mix, per-row gate j with message j on loop passes >= 2, then the
/// weighted `attn_{q,k,v}_inp_norm`. Rows land in `rows`. `nbase` / `ns` / `fresh` / `widx` as in `mix_rows`.
pub(crate) unsafe fn global_rows_m(
    b: &RowBufs, m: usize, nbase: *mut f32, ns: usize, fresh: Option<*const f32>, widx: *const i32, q3: [*const f32; 3],
    gates: Option<([*const f32; 3], [GateP; 3])>, inp_norm: [*const f32; 3], eps: f32, rows: [*mut f32; 3],
) -> Result<()> {
    let bh = b.cap * H;
    let mo = [b.mixout, unsafe { b.mixout.add(bh) }, unsafe { b.mixout.add(2 * bh) }];
    unsafe {
        mix_rows(b, m, nbase, ns, fresh, widx, &q3, &mo)?;
        global_rows_tail(b, m, &mo, gates, inp_norm, eps, rows)
    }
}

/// Gate + input-norm tail shared by `global_rows_m` and the test reference.
unsafe fn global_rows_tail(
    b: &RowBufs, m: usize, mo: &[*mut f32; 3], gates: Option<([*const f32; 3], [GateP; 3])>, inp_norm: [*const f32; 3], eps: f32,
    rows: [*mut f32; 3],
) -> Result<()> {
    unsafe {
        for j in 0..3 {
            let src = match &gates {
                Some((msgs, gw)) => {
                    message_gate_rows(b, m, mo[j], msgs[j], &gw[j], b.gout, eps)?;
                    b.gout as *const f32
                }
                None => mo[j] as *const f32,
            };
            rms_rows(src, inp_norm[j], rows[j], m, H, eps)?;
        }
    }
    Ok(())
}

/// HEAD `global_rows_m` verbatim (reference for U6): raw state list into `mix_rows_ref`.
#[cfg(test)]
pub(crate) unsafe fn global_rows_m_ref(
    b: &RowBufs, m: usize, states: &[*const f32], q3: [*const f32; 3], gates: Option<([*const f32; 3], [GateP; 3])>,
    inp_norm: [*const f32; 3], eps: f32, rows: [*mut f32; 3],
) -> Result<()> {
    let bh = b.cap * H;
    let mo = [b.mixout, unsafe { b.mixout.add(bh) }, unsafe { b.mixout.add(2 * bh) }];
    unsafe {
        mix_rows_ref(b, m, states, &q3, &mo)?;
        global_rows_tail(b, m, &mo, gates, inp_norm, eps, rows)
    }
}

/// Row-batched `sliding_rows`: with gates row j = `attn_norm(gate_j(x0, m_j))`, else one row returned
/// three times.
pub(crate) unsafe fn sliding_rows_m(
    b: &RowBufs, m: usize, x0: *const f32, gates: Option<([*const f32; 3], [GateP; 3])>, attn_norm: *const f32, eps: f32,
    rows: [*mut f32; 3],
) -> Result<[*const f32; 3]> {
    unsafe {
        match gates {
            Some((msgs, gw)) => {
                // S4 perf r4 F2b: rms(x0) is the same for the three gates; normalise it once into the h half of
                // `cat_t`, which nothing else writes until the last gate (each gate writes the message half,
                // hid / gf / gg and gout only). The reference run recomputes it per gate (HEAD).
                let hoist = !glue_ref_chain();
                if hoist {
                    ck(ew::laiath_esimd_rms_norm_mt_pair_ld(x0, null(), b.ones, b.cat_t, m as i32, H as i32, eps, (2 * H) as i32), "gate cat h")?;
                }
                for j in 0..3 {
                    message_gate_rows_h(b, m, x0, msgs[j], &gw[j], b.gout, eps, hoist)?;
                    rms_rows(b.gout, attn_norm, rows[j], m, H, eps)?;
                }
                Ok([rows[0], rows[1], rows[2]])
            }
            None => {
                rms_rows(x0, attn_norm, rows[0], m, H, eps)?;
                Ok([rows[0]; 3])
            }
        }
    }
}

/// K or V short conv over `m` tokens: static on sliding (`proj` None), per-token dynamic taps
/// `proj . row[t]` (`taps` = `[m][8][4]`) on global. The conv state advances by `m` tokens.
/// `ksplit` as in `matvec_rows` (verify rows only). `hist` as in `forward::short_conv_hist`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn conv_kv_rows(
    m: usize, x: *const f32, w: *const f32, proj: Option<*const f32>, rows: *const f32, taps: *mut f32, state: *mut f32, out: *mut f32,
    ksplit: bool, hist: Option<*mut f32>,
) -> Result<()> {
    unsafe {
        match proj {
            Some(p) => {
                ck(matvec_rows(p, rows, taps, m, N_KV_HEADS * 4, H, ksplit), "conv taps")?;
                forward::short_conv_hist(x, w, taps, state, out, m as i32, NKV as i32, N_KV_HEADS as i32, hist)
            }
            None => forward::short_conv_hist(x, w, null(), state, out, m as i32, NKV as i32, N_KV_HEADS as i32, hist),
        }
    }
}

/// q: scale + clip with a per-token `q_tau` row (null = none); k: plain clip (HF applies no tau to K).
/// In place over `m` tokens.
pub(crate) unsafe fn clip_qk_rows(m: usize, q: *mut f32, k: *mut f32, q_scale: *const f32, q_tau: *const f32, thr: f32) -> Result<()> {
    unsafe {
        ck(ew::laiath_inkling2_l2clip_scale_f32(q, q, q_scale, q_tau, thr, m as i32, N_Q_HEADS as i32, HEAD_DIM as i32), "q clip")?;
        ck(ew::laiath_inkling2_l2clip_scale_f32(k, k, null(), null(), thr, m as i32, N_KV_HEADS as i32, HEAD_DIM as i32), "k clip")
    }
}

/// Write `m` K or V rows at logical positions `pos..pos+m` through the slot's block table.
pub(crate) unsafe fn kv_write_rows(pool: *mut u16, bt: *const i32, n_blocks: usize, pos: usize, m: usize, src: *const f32) -> Result<()> {
    unsafe {
        ck(
            ew0::laiath_kv_write_pos_bf16_paged_m(pool, bt, 0, n_blocks as i32, kv::PAGE as i32, pos as i32, NKV as i32, m as i32, src),
            "kv write rows",
        )
    }
}

/// `out = sigmoid(gate_logits) * attn_o` over `n` floats.
pub(crate) unsafe fn gate_apply_n(gs: *mut f32, gate_logits: *const f32, attn_o: *const f32, out: *mut f32, n: usize) -> Result<()> {
    unsafe {
        ck(ew::laiath_esimd_sigmoid(gate_logits, gs, n as i32), "gate sigmoid")?;
        ck(ew::laiath_esimd_mul(attn_o, gs, out, n as i32), "gate mul")
    }
}

/// `dst = a + b` over `n` floats.
pub(crate) unsafe fn residual_add_n(a: *const f32, b: *const f32, dst: *mut f32, n: usize) -> Result<()> {
    unsafe { ck(ew::laiath_esimd_add(a, b, dst, n as i32), "residual add") }
}

/// Final mix over `states` (one row each) with `query`, `output_norm`, LM head over the real rows and
/// the final softcap, D2H of the `lm_head_rows` logits. The decode scratch supplies the buffers.
pub(crate) unsafe fn head_row(
    weights: &ModelWeights, cfg: &Inkling2Config, sc: &DecodeScratch, states: &[*const f32], query: *const f32,
) -> Result<Vec<f32>> {
    let eps = cfg.rms_eps;
    let rows = sc.lm_rows;
    unsafe {
        mix(sc, states, &[query], &[sc.p(sc.o.mixout)])?;
        rms_rows(sc.p(sc.o.mixout), weights.output_norm.as_ptr(), sc.p(sc.o.fin), 1, H, eps)?;
        lm_head_logits(weights, cfg, sc, sc.p(sc.o.fin), 1)?;
    }
    let mut logits = vec![0f32; rows];
    sc.logits.copy_to_host(&mut logits).map_err(|e| anyhow!("inkling2_loop logits D2H: {e:?}"))?;
    Ok(logits)
}

/// Multi-row head (S3 WP2, C-VERIFY): row `r` of `m` runs the same `mix` -> `rms_rows` -> `quant_matvec` ->
/// `logit_softcap` as `head_row`, full vocabulary (exact recompute, rule 9). `states_of(r)` gives the
/// state pointers of row `r`. The final-norm output of every row is left in `fin_out` (device `[m][H]`),
/// so a tap (id 48) and the head-input dump read exactly the row the LM head saw. Logits (D2H) are
/// computed only for rows `>= logits_from`; the returned vec is `[m - logits_from][lm_rows]`.
/// HEAD per-row head, kept as the test reference of `head_mix_rows` + `head_logits_rows` (WP-PERROW-HEAD).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn head_rows_ref(
    weights: &ModelWeights, cfg: &Inkling2Config, sc: &DecodeScratch, m: usize, states_of: &dyn Fn(usize) -> Vec<*const f32>,
    query: *const f32, fin_out: *mut f32, logits_from: usize,
) -> Result<Vec<f32>> {
    let eps = cfg.rms_eps;
    let rows = sc.lm_rows;
    ensure!(logits_from <= m, "inkling2_loop: head_rows logits_from {logits_from} > rows {m}");
    let mut out = vec![0f32; (m - logits_from) * rows];
    unsafe {
        for r in 0..m {
            let states = states_of(r);
            mix(sc, &states, &[query], &[sc.p(sc.o.mixout)])?;
            let fin = sc.p(sc.o.fin);
            rms_rows(sc.p(sc.o.mixout), weights.output_norm.as_ptr(), fin, 1, H, eps)?;
            copy_f32(fin_out.add(r * H), fin, H)?;
            if r < logits_from {
                continue;
            }
            ck(quant_matvec(weights.output_dtype, weights.output.as_ptr(), &None, fin, sc.logits.as_mut_ptr(), rows as i32, H as i32), "lm_head")?;
            ck(ew::laiath_esimd_logit_softcap(sc.logits.as_mut_ptr(), cfg.final_logit_softcap, rows as i32), "final softcap")?;
            let dst = &mut out[(r - logits_from) * rows..(r - logits_from + 1) * rows];
            sc.logits.copy_to_host(dst).map_err(|e| anyhow!("inkling2_loop logits D2H: {e:?}"))?;
        }
    }
    Ok(out)
}

/// Row-batched head mix + final norm over `m` rows (WP-PERROW-HEAD): every raw state (`states[i]` = `[m][H]`,
/// row stride H) is normalised into `b.normed` slot i, one `mix_rows` with `query` (`widx` = the C-WIDX table
/// for `states.len()` states, null for one state), then `output_norm` into `fin_out` (`[m][H]`). The same
/// function as the per-row `head_rows_ref`; only the matvec / weighted-sum kernels differ (batched forms).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn head_mix_rows(
    weights: &ModelWeights, eps: f32, b: &RowBufs, m: usize, states: &[*const f32], widx: *const i32, query: *const f32, fin_out: *mut f32,
) -> Result<()> {
    let ns = states.len();
    ensure!(ns >= 1 && ns <= MAX_STATES, "inkling2_loop: head mix over {ns} states");
    unsafe {
        for (i, s) in states.iter().enumerate() {
            rms_rows(*s, b.ones, b.normed.add(i * b.cap * H), m, H, MIX_EPS)?;
        }
        mix_rows(b, m, b.normed, ns, None, widx, &[query], &[b.mixout])?;
        rms_rows(b.mixout, weights.output_norm.as_ptr(), fin_out, m, H, eps)
    }
}

/// Rows per `lm_head_logits` call (the size of the decode-scratch logits / bf16 buffers).
pub(crate) const LM_GROUP: usize = 8;

/// LM head + final softcap of `g` rows (1..=LM_GROUP) of `fin` (row stride H) into `sc.logits[0..g*lm_rows]`,
/// full vocabulary. Every inkling2 lm_head call (solo decode, verify / prefill rows, DSpark draft) goes here,
/// so every path computes the same function (rule 9). With the Q8_0 SOA copy (`Inkling2GlobalWeights::lm_head_soa`)
/// the rows are rounded to bf16 on device and take ONE `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` call (one
/// weight read for all rows); a single row is sent as m=2 (the row twice) because that FFI's m=1 arm is a
/// different kernel with different rounding, so row r is bitwise the same for every g (ULT
/// `inkling2_lmhead_q8_bf16in_row_invariant_and_close`). Without the SOA copy (other output dtypes), the AoS
/// f32 `quant_matvec` runs once per row.
pub(crate) unsafe fn lm_head_logits(
    weights: &ModelWeights, cfg: &Inkling2Config, sc: &DecodeScratch, fin: *const f32, g: usize,
) -> Result<()> {
    unsafe { lm_head_core(weights, cfg, sc, LmIn::Contig(fin, g)) }
}

/// `lm_head_logits` over `fins.len()` (1..=LM_GROUP) rows that are not contiguous (one H row each, e.g. the
/// `fin` rows of the lockstep rows' own scratches): row k's logits land at `sc.logits[k*lm_rows..]`. Same
/// function per row as the 1-row `lm_head_logits` call, bitwise: the bf16 cast is elementwise (one cast per
/// row), the m-row matvec is row invariant, and the softcap runs once per row over `lm_rows` (see `lm_head_core`).
pub(crate) unsafe fn lm_head_logits_rows(weights: &ModelWeights, cfg: &Inkling2Config, sc: &DecodeScratch, fins: &[*const f32]) -> Result<()> {
    unsafe { lm_head_core(weights, cfg, sc, LmIn::Rows(fins)) }
}

/// Input rows of `lm_head_core`: `g` contiguous rows at stride H, or one pointer per row.
enum LmIn<'a> {
    Contig(*const f32, usize),
    Rows(&'a [*const f32]),
}

impl LmIn<'_> {
    fn g(&self) -> usize {
        match self {
            LmIn::Contig(_, g) => *g,
            LmIn::Rows(r) => r.len(),
        }
    }
    fn row(&self, r: usize) -> *const f32 {
        match self {
            // SAFETY: r < g, and the caller guarantees g rows of H at `fin`.
            LmIn::Contig(fin, _) => unsafe { fin.add(r * H) },
            LmIn::Rows(rows) => rows[r],
        }
    }
}

/// Shared body of `lm_head_logits` / `lm_head_logits_rows`.
unsafe fn lm_head_core(weights: &ModelWeights, cfg: &Inkling2Config, sc: &DecodeScratch, inp: LmIn<'_>) -> Result<()> {
    let g = inp.g();
    ensure!(g >= 1 && g <= LM_GROUP, "inkling2_loop: lm_head group {g} outside 1..={LM_GROUP}");
    let rows = sc.lm_rows;
    let soa = if weights.output_dtype == 8 { weights.inkling2.as_ref().and_then(|g| g.lm_head_soa.as_ref()) } else { None };
    unsafe {
        if let Some((s, v)) = soa {
            let bf = sc.lm_bf.as_mut_ptr();
            match &inp {
                LmIn::Contig(fin, _) => ck(ew::laiath_f32_to_bf16(*fin, bf, (g * H) as i32), "lm_head input to bf16")?,
                LmIn::Rows(fins) => {
                    for (k, f) in fins.iter().enumerate() {
                        ck(ew::laiath_f32_to_bf16(*f, bf.add(k * H), H as i32), "lm_head input to bf16")?;
                    }
                }
            }
            if g == 1 {
                ck(ew::laiath_f32_to_bf16(inp.row(0), bf.add(H), H as i32), "lm_head input to bf16 (pad row)")?;
            }
            ck(
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                    s.as_ptr(), v.as_ptr(), bf, sc.logits.as_mut_ptr(), rows as i32, H as i32, g.max(2) as i32,
                ),
                "lm_head soa bf16in_m",
            )?;
        } else {
            for r in 0..g {
                ck(quant_matvec(weights.output_dtype, weights.output.as_ptr(), &None, inp.row(r), sc.logits.as_mut_ptr().add(r * rows), rows as i32, H as i32), "lm_head")?;
            }
        }
        match &inp {
            LmIn::Contig(..) => ck(ew::laiath_esimd_logit_softcap(sc.logits.as_mut_ptr(), cfg.final_logit_softcap, (g * rows) as i32), "final softcap"),
            // One softcap per row over exactly `lm_rows`, the call the 1-row path makes: the softcap kernel's tail
            // (the last `lm_rows % block` elements) rounds differently from its vector body, so one `g*lm_rows`
            // call would move row 0's tail into the body and change its bits.
            LmIn::Rows(_) => {
                for r in 0..g {
                    ck(ew::laiath_esimd_logit_softcap(sc.logits.as_mut_ptr().add(r * rows), cfg.final_logit_softcap, rows as i32), "final softcap")?;
                }
                Ok(())
            }
        }
    }
}

/// LM head + final softcap + D2H for rows `logits_from..m` of `fin` (`[m][H]`), in groups of `LM_GROUP` rows
/// through `lm_head_logits` (full vocabulary). Returns `[m - logits_from][lm_rows]`.
pub(crate) unsafe fn head_logits_rows(
    weights: &ModelWeights, cfg: &Inkling2Config, sc: &DecodeScratch, m: usize, fin: *const f32, logits_from: usize,
) -> Result<Vec<f32>> {
    let rows = sc.lm_rows;
    ensure!(logits_from <= m, "inkling2_loop: head logits_from {logits_from} > rows {m}");
    let mut out = vec![0f32; (m - logits_from) * rows];
    let mut r0 = logits_from;
    while r0 < m {
        let g = (m - r0).min(LM_GROUP);
        unsafe { lm_head_logits(weights, cfg, sc, fin.add(r0 * H), g)? };
        let dst = &mut out[(r0 - logits_from) * rows..(r0 - logits_from + g) * rows];
        sc.logits.copy_to_host(dst).map_err(|e| anyhow!("inkling2_loop logits D2H: {e:?}"))?;
        r0 += g;
    }
    Ok(out)
}

pub(crate) fn gate_p(c: &super::weights::Inkling2CtrlSet, rank: usize) -> GateP {
    GateP { down: c.down.as_ptr(), forget: c.forget.as_ptr(), gain: c.gain.as_ptr(), rank }
}

/// Decode m=1 projection. Q8_0 at the four inkling2 attention shapes with a resident SOA copy goes to
/// `laiath_q8_0_matvec_decode_m1_soa` (K-split kernel, kernel_optimizer run s1p_decode4k_q8_matvec_r6);
/// anything else takes the generic AoS `quant_matvec` path.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn q8_matvec_dec(
    dtype: u32, packed: *const u8, soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    let tuned = matches!((nrows, ncols), (1024, 2304) | (384, 2304) | (3072, 2304) | (2304, 3072));
    if dtype == 8 && tuned {
        if let Some((s, v)) = soa.as_ref() {
            return unsafe { laiath_kernels::dequant::laiath_q8_0_matvec_decode_m1_soa(s.as_ptr(), v.as_ptr(), input, output, nrows, ncols) };
        }
    }
    unsafe { quant_matvec(dtype, packed, &None, input, output, nrows, ncols) }
}

/// m-row form of [`q8_matvec_dec`] for the lockstep wave: input f32 [m][ncols], output f32 [m][nrows]. The
/// tuned shapes with a resident SOA copy go to `laiath_q8_0_matvec_decode_m_soa` (weights read once for all
/// rows; row j bit-identical to the m1 kernel on row j, so a lockstep row equals the solo row); everything
/// else runs [`q8_matvec_dec`] per row.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn q8_matvec_dec_m(
    dtype: u32, packed: *const u8, soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: usize,
) -> i32 {
    let tuned = matches!((nrows, ncols), (1024, 2304) | (384, 2304) | (3072, 2304) | (2304, 3072));
    if dtype == 8 && tuned && (1..=16).contains(&m) {
        if let Some((s, v)) = soa.as_ref() {
            return unsafe { laiath_kernels::dequant::laiath_q8_0_matvec_decode_m_soa(s.as_ptr(), v.as_ptr(), input, output, nrows, ncols, m as i32) };
        }
    }
    for i in 0..m {
        let rc = unsafe {
            q8_matvec_dec(dtype, packed, soa, input.add(i * ncols as usize), output.add(i * nrows as usize), nrows, ncols)
        };
        if rc != 0 {
            return rc;
        }
    }
    0
}

/// Which part of a layer application `layer_step` runs. `Pre` (global applications only) stops after the
/// SDP inputs (q bf16, rel_states, sink) are written; `Post` resumes with the SDP output already in place.
/// `All` is the solo m=1 path.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    All,
    Pre,
    Post,
}

/// Row slot of the batch SDP buffers (cascade path): the row's q (bf16), SDP output (bf16), rel_states and
/// sink live here instead of in its own scratch, so one cascade call reads all rows' inputs contiguously.
#[derive(Clone, Copy)]
struct CascSlot {
    q: *mut u16,
    o: *mut u16,
    rel: *mut f32,
    sink: *mut f32,
}

/// Batch SDP buffers of the cascade path, for up to `CASC_MAX_ROWS` rows (the kernel's row limit).
pub(crate) struct CascBufs {
    q: DeviceBuffer<u16>,
    o: DeviceBuffer<u16>,
    rel: DeviceBuffer<f32>,
    sink: DeviceBuffer<f32>,
}

const CASC_MAX_ROWS: usize = 16;

impl CascBufs {
    fn alloc(gpu: &GpuDevice) -> Result<Self> {
        Ok(Self {
            q: alloc_buf(gpu, CASC_MAX_ROWS * NQ, "casc q")?,
            o: alloc_buf(gpu, CASC_MAX_ROWS * NQ, "casc o")?,
            rel: alloc_buf(gpu, CASC_MAX_ROWS * REL_N, "casc rel")?,
            sink: alloc_buf(gpu, CASC_MAX_ROWS * N_Q_HEADS, "casc sink")?,
        })
    }
    fn slot(&self, i: usize) -> CascSlot {
        // SAFETY: `i < CASC_MAX_ROWS`, every buffer holds `CASC_MAX_ROWS` rows.
        unsafe {
            CascSlot {
                q: self.q.as_mut_ptr().add(i * NQ),
                o: self.o.as_mut_ptr().add(i * NQ),
                rel: self.rel.as_mut_ptr().add(i * REL_N),
                sink: self.sink.as_mut_ptr().add(i * N_Q_HEADS),
            }
        }
    }
}

/// One layer application (mutates `sc.cur`, `sc.nb`). `part`/`slot`: see [`Part`] / [`CascSlot`]; the solo
/// path is `Part::All` with no slot.
#[allow(clippy::too_many_arguments)]
unsafe fn layer_step(
    weights: &ModelWeights, cfg: &Inkling2Config, st: &Inkling2State, kvv: &KvView, sc: &mut DecodeScratch, app: &App, pos: usize, n_prev: usize,
    pool: &std::sync::Mutex<crate::model::inkling2_slot_pool::Inkling2SlotPool>, part: Part, slot_override: Option<CascSlot>,
) -> Result<()> {
    let phys = app.phys as usize;
    let slot = app.slot as usize;
    let lw = &weights.layers[phys];
    let i2 = lw.inkling2.as_deref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no inkling2 tensors"))?;
    let fa = lw.fa.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no attention weights"))?;
    let eps = cfg.rms_eps;
    let boundary = forward::opens_block(phys, cfg.attn_res_block_size);
    let ctrl = i2.loop_ctrl.as_ref();
    if app.pass >= 2 && cfg.is_loop_layer(phys) && ctrl.is_none() {
        bail!("inkling2_loop: loop layer {phys} pass {} has no loop controller tensors", app.pass);
    }
    let gated = app.pass >= 2 && ctrl.is_some();
    let o = &sc.o;
    let (msg, rows_off) = (o.msg, o.rows);
    let h = sc.h();
    let rank = cfg.gate_rank;

    // Messages of this loop layer: mix over the previous pass' [blocks.., hidden] with `msg_query`.
    let mut msgs3 = None;
    if gated && part != Part::Post {
        let c = ctrl.unwrap();
        let mut srcs = [null::<f32>(); MAX_STATES];
        for (i, s) in srcs.iter_mut().enumerate().take(n_prev + 1) {
            *s = sc.p(sc.o.prev + i * H);
        }
        let mq = c.msg_query.as_ptr();
        let qs: [*const f32; 4] = std::array::from_fn(|j| unsafe { mq.add(j * H) });
        let outs: [*mut f32; 4] = std::array::from_fn(|j| sc.p(msg + j * H));
        unsafe { mix_cached(sc, &srcs[..n_prev + 1], sc.nprev(), n_prev + 1, &qs, &outs)? };
        msgs3 = Some((
            [sc.p(msg) as *const f32, sc.p(msg + H) as *const f32, sc.p(msg + 2 * H) as *const f32],
            [gate_p(&c.q, rank), gate_p(&c.k, rank), gate_p(&c.v, rank)],
        ));
    }

    // Attention input rows.
    let mut states = [null::<f32>(); MAX_STATES];
    for (i, s) in states.iter_mut().enumerate().take(sc.nb) {
        *s = sc.blk(i);
    }
    states[sc.nb] = h;
    let ns = sc.nb + 1;
    let rows_out: [*mut f32; 3] = std::array::from_fn(|j| sc.p(rows_off + j * H));
    let rowp: [*const f32; 3] = unsafe {
        if part == Part::Post {
            // Global only (`Pre` ran): the attention input rows are already in the scratch.
            ensure!(app.global, "inkling2_loop: split layer step on a sliding application");
            [rows_out[0], rows_out[1], rows_out[2]]
        } else if app.global {
            let aq = i2.attn_res_query.as_ref().ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no attn_res_query"))?.as_ptr();
            let norms = |v: &Option<laiath_kernels::gpu::DeviceView<f32>>, what: &str| -> Result<*const f32> {
                v.as_ref().map(|d| d.as_ptr()).ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no {what}"))
            };
            let inp = [norms(&i2.attn_q_inp_norm, "attn_q_inp_norm")?, norms(&i2.attn_k_inp_norm, "attn_k_inp_norm")?, norms(&i2.attn_v_inp_norm, "attn_v_inp_norm")?];
            global_rows(sc, &states[..ns], [aq, aq.add(H), aq.add(2 * H)], msgs3, inp, eps, rows_out, true)?;
            [rows_out[0], rows_out[1], rows_out[2]]
        } else {
            let x0: *const f32 = match i2.attn_res_query.as_ref() {
                Some(aq) => {
                    mix_cached(sc, &states[..ns], sc.nblk(), sc.nb, &[aq.as_ptr()], &[sc.p(sc.o.mixout)])?;
                    sc.p(sc.o.mixout)
                }
                None => h,
            };
            sliding_rows(sc, x0, msgs3, lw.attn_norm.as_ptr(), eps, rows_out)?
        }
    };
    let rows = AttnRows { q: rowp[0], k: rowp[1], v: rowp[2] };

    // Attention.
    let (q, kraw, vraw, kc, vc, vn, taps) = (sc.p(sc.o.q), sc.p(sc.o.kraw), sc.p(sc.o.vraw), sc.p(sc.o.kc), sc.p(sc.o.vc), sc.p(sc.o.vn), sc.p(sc.o.taps));
    let (rel, sink, og, gl, gated_o, aout, a) = (sc.p(sc.o.rel), sc.p(sc.o.sink), sc.p(sc.o.o), sc.p(sc.o.gl), sc.p(sc.o.gated), sc.p(sc.o.aout), sc.p(sc.o.a));
    let (qbf, obf) = (sc.bf.as_mut_ptr(), unsafe { sc.bf.as_mut_ptr().add(NQ) });
    // Cascade path: the SDP inputs / output live in the row's slot of the batch buffers.
    let (rel, sink, qbf, obf) = match slot_override {
        Some(s) => (s.rel, s.sink, s.q, s.o),
        None => (rel, sink, qbf, obf),
    };
    let tau: *const f32 = if app.global { sc.tau.as_ptr() } else { null() };
    let cs = kvv.conv_layer_ptr(slot);
    unsafe {
        if part != Part::Post {
        ck(q8_matvec_dec(fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, rows.q, q, NQ as i32, H as i32), "attn_q")?;
        ck(q8_matvec_dec(fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, rows.k, kraw, NKV as i32, H as i32), "attn_k")?;
        ck(q8_matvec_dec(fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, rows.v, vraw, NKV as i32, H as i32), "attn_v")?;
        let proj = |v: &Option<laiath_kernels::gpu::DeviceView<f32>>, what: &str| -> Result<Option<*const f32>> {
            if !app.global {
                return Ok(None);
            }
            v.as_ref().map(|d| Some(d.as_ptr())).ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no {what}"))
        };
        conv_kv(kraw, i2.attn_k_conv.as_ptr(), proj(&i2.attn_k_conv_proj, "attn_k_conv_proj")?, rows.k, taps, cs.add(kv::CONV_OFF_K), kc)?;
        conv_kv(vraw, i2.attn_v_conv.as_ptr(), proj(&i2.attn_v_conv_proj, "attn_v_conv_proj")?, rows.v, taps, cs.add(kv::CONV_OFF_V), vc)?;
        clip_qk(q, kc, i2.attn_q_clip.as_ptr(), tau, null(), cfg.qk_clip)?;
        rms_rows(vc, sc.ones(), vn, N_KV_HEADS, HEAD_DIM, eps)?;
        // N1: the session cache's device table of this rank and the engine backing rows; the table
        // length is `paged_table_blocks`, not the logical block count.
        let nblk = kvv.n_blocks;
        kv_write(kvv.k_pool(slot).as_mut_ptr(), kvv.table(slot).as_ptr(), nblk, pos, kc)?;
        kv_write(kvv.v_pool(slot).as_mut_ptr(), kvv.table(slot).as_ptr(), nblk, pos, vn)?;
        // rel_states from the q-side row, then its own clip (+ tau on global).
        ck(q8_matvec_dec(i2.attn_rel_dtype, i2.attn_rel.as_ptr(), &i2.attn_rel_soa, rows.q_side(), rel, REL_N as i32, H as i32), "attn_rel")?;
        ck(
            ew::laiath_inkling2_l2clip_scale_f32(rel, rel, i2.attn_rel_clip.as_ptr(), tau, cfg.relative_clip, 1, N_Q_HEADS as i32, REL_DIM as i32),
            "rel clip",
        )?;
        sink_logits(rows.q_side(), i2.attn_sink_proj.as_ptr(), sink)?;
        ck(ew::laiath_f32_to_bf16(q, qbf, NQ as i32), "q to bf16")?;
        }
        if part == Part::Pre {
            return Ok(());
        }
        if part == Part::All {
            let pool_blocks = kvv.pool_blocks(slot) as i32;
            let call = SdpCall {
                q: qbf,
                o: obf,
                norm_alpha: sc.ones(),
                kv_pool_k: kvv.k_pool(slot).as_ptr(),
                kv_pool_v: kvv.v_pool(slot).as_ptr(),
                block_table: kvv.table(slot).as_ptr(),
                n_blocks_per_session: kvv.n_blocks as i32,
                total_pool_blocks: pool_blocks,
                rel_states: rel,
                rel_proj: i2.attn_rel_bias.as_ptr(),
                rel_extent: attention::rel_extent(app.global, cfg.relative_extent) as i32,
                sink,
                window: if app.global { 0 } else { kv::WINDOW as i32 },
            };
            attention::sdp_paged(&call, pos, 1, st.layout.swa_sub_chunk())?;
        }
        ck(ew0::laiath_esimd_bf16_to_f32_copy(obf, og, NQ as i32), "o to f32")?;
        let gw = fa.attn_gate.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no attn_gate"))?;
        ck(q8_matvec_dec(fa.attn_gate_dtype, gw.as_ptr(), &fa.attn_gate_soa, rows.q_side(), gl, NQ as i32, H as i32), "attn_gate")?;
        gate_apply(sc, gl, og, gated_o)?;
        ck(q8_matvec_dec(fa.attn_output_dtype, fa.attn_output.as_ptr(), &fa.attn_output_soa, gated_o, aout, H as i32, NQ as i32), "attn_output")?;
        forward::short_conv(aout, i2.attn_post_conv.as_ptr(), null(), cs.add(kv::CONV_OFF_ATTN_POST), a, 1, H as i32, 1)?;
    }

    // Boundary: the layer INPUT joins the block states and the residual is the attention output only.
    let res: *const f32 = if boundary {
        unsafe { sc.push_block(h)? };
        a
    } else {
        unsafe { residual_add(h, a, sc.p(sc.o.res))? };
        sc.p(sc.o.res)
    };

    // MLP input: mix over blocks + residual, ffn gate on loop passes >= 2, ffn_norm, MoE, post conv.
    let mut st2 = [null::<f32>(); MAX_STATES];
    for (i, s) in st2.iter_mut().enumerate().take(sc.nb) {
        *s = sc.blk(i);
    }
    st2[sc.nb] = res;
    let (x, nm, rl, moe_out, cv) = (sc.p(sc.o.x), sc.p(sc.o.nm), sc.p(sc.o.rl), sc.p(sc.o.moe_out), sc.p(sc.o.cv));
    let ffn_norm = lw.ffn_norm.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no ffn_norm"))?;
    unsafe {
        mix_cached(sc, &st2[..sc.nb + 1], sc.nblk(), sc.nb, &[i2.ffn_res_query.as_ptr()], &[x])?;
        let mlp_in: *const f32 = if gated {
            let c = ctrl.unwrap();
            message_gate(sc, x, sc.p(msg + 3 * H), &gate_p(&c.ffn, rank), sc.p(sc.o.x2), eps)?;
            sc.p(sc.o.x2)
        } else {
            x
        };
        rms_rows(mlp_in, ffn_norm.as_ptr(), nm, 1, H, eps)?;
        ck(ew::laiath_matvec_f32(lw.moe.gate_inp.as_ptr(), nm, rl, moe::N_EXPERT as i32, H as i32), "router")?;
        let eb = lw.moe.exp_probs_b.as_ref().map(|d| d.as_ptr()).unwrap_or(null());
        let sync = &mut sc.sync as *mut SyncCount;
        moe::call_with_pool(phys, nm, rl, eb, 1, null(), moe_out, null_mut(), &mut sc.moe, pool, &mut *sync)?;
        forward::short_conv(moe_out, i2.ffn_post_conv.as_ptr(), null(), cs.add(kv::CONV_OFF_FFN_POST), cv, 1, H as i32, 1)?;
        residual_add(res, cv, sc.h_other())?;
    }
    sc.cur = 1 - sc.cur;
    Ok(())
}

/// The per-session device state pair (conv state, decode scratch), sized for `max_context`. K/V rows
/// live in the engine backing and the block tables in the session cache (`KvView`).
pub(crate) fn alloc_pair(weights: &ModelWeights, _cfg: &Inkling2Config, max_context: usize, gpu: &GpuDevice) -> Result<(Inkling2State, DecodeScratch)> {
    let chunk = kv::effective_chunk();
    let st = Inkling2State::alloc(gpu, kv::KvLayout::new(max_context, chunk)?)?;
    // Decode's only MoE call is m = 1 (`call_with_pool(.., 1, ..)` above); a chunk-sized MoeScratch per
    // session was ~2.6 GB at chunk 8192 that RA-3 never counted (t131 H3b).
    let sc = DecodeScratch::alloc(gpu, 1, forward::lm_head_rows(&weights.config))?;
    Ok((st, sc))
}

/// True when a recycled pair fits a request of `max_context`: same KV layout. The prefill arena is not part
/// of the pair (one engine-wide `PrefillScratch`, rebuilt by the chunk call on a cap change).
pub fn pair_reusable(pair: &(Inkling2State, DecodeScratch), max_context: usize) -> bool {
    let chunk = kv::effective_chunk();
    match kv::KvLayout::new(max_context, chunk) {
        Ok(l) => l == pair.0.layout,
        Err(_) => false,
    }
}

/// Engine-held scratch kept between inkling2 spec requests (device scratch only: no KV, no conv state).
pub struct Inkling2Recycle {
    pub pair: (Inkling2State, DecodeScratch),
    pub taps: super::taps::Inkling2Taps,
}

/// The K/V view of a session cache: the engine backing plus the cache's device block tables.
pub(crate) fn kv_view(gc: &crate::model::session_cache::GpuSessionCache) -> Result<KvView<'_>> {
    let backing = gc.fa_backing.as_deref().ok_or_else(|| anyhow!("inkling2_loop: session cache has no engine kv backing"))?;
    let tables = gc.fa_block_tables_dev.as_deref().ok_or_else(|| anyhow!("inkling2_loop: session cache has no device block tables"))?;
    ensure!(tables.len() == kv::N_SLOTS, "inkling2_loop: {} block tables, expected {}", tables.len(), kv::N_SLOTS);
    let conv_pool = gc.gdn_state_pool.as_deref().ok_or_else(|| anyhow!("inkling2_loop: session cache has no conv pool (ensure_live_conv)"))?;
    let conv_slot = gc.live_gdn_slot.ok_or_else(|| anyhow!("inkling2_loop: session cache has no live conv slot (ensure_live_conv)"))?;
    Ok(KvView { backing, tables, n_blocks: tables[0].len(), conv_pool, conv_slot })
}

/// One token through the 48-application schedule; returns `lm_head_rows` logits.
pub fn decode_step_inkling2(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut crate::model::session_cache::GpuSessionCache>,
    opts: DecodeOpts,
) -> Result<ForwardResult> {
    let pos = session.pos;
    ensure!(pos + 1 <= session.max_context, "inkling2_loop decode: context overflow {} > {}", pos + 1, session.max_context);
    let gc = gpu_cache.ok_or_else(|| anyhow!("inkling2_loop decode requires Some(gpu_cache)"))?;
    let cfg = weights.config.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop decode: config has no inkling2 section"))?;
    ensure!(weights.hidden_size == H && cfg.hidden_size == H, "inkling2_loop decode: hidden size {} != {H}", weights.hidden_size);
    // N1 ids: the generic paged growth takes global ids from the engine coordinator and fills the SWA
    // ring entries, before this token's kv_write.
    gc.ensure_paged_block_capacity_self(pos)?;
    kv::ensure_live_conv(gc, gpu)?;
    let mut pair = match gc.inkling2.take() {
        Some(p) => p,
        None => alloc_pair(weights, cfg, session.max_context, gpu)?,
    };
    // The state goes back to the cache on every exit, error included.
    let result = kv_view(gc).and_then(|view| decode_body(weights, cfg, token_id, pos, &pair.0, &view, &mut pair.1, opts));
    gc.inkling2 = Some(pair);
    let r = result?;
    session.pos = pos + 1;
    Ok(r)
}

fn decode_body(
    weights: &ModelWeights, cfg: &Inkling2Config, token_id: u32, pos: usize, st: &Inkling2State, kvv: &KvView, sc: &mut DecodeScratch, opts: DecodeOpts,
) -> Result<ForwardResult> {
    let pool = expert_pool(weights, cfg)?;
    let apps = forward::build_apps(cfg)?;
    body_begin(weights, cfg, token_id, pos, kvv, sc)?;
    let mut n_prev = 0usize;
    for app in &apps {
        app_enter(cfg, sc, app, &mut n_prev)?;
        unsafe { layer_step(weights, cfg, st, kvv, sc, app, pos, n_prev, pool, Part::All, None)? };
    }
    body_end(weights, cfg, sc, opts)
}

/// Layer-lockstep decode of `n >= 1` co-batched rows (one token each). Every row runs the same ops over
/// its own scratch, tables and conv slot as `decode_step_inkling2` (so each row's logits equal its solo
/// m=1 logits bitwise); the rows only advance application by application together, so that on a global
/// application whose rows share leading KV blocks the SDP is one cascade call (KR1, bitwise equal to the
/// solo kernel per row). `Ok(false)` from the cascade runs the solo SDP kernel per row instead.
pub fn decode_step_inkling2_lockstep(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu: &GpuDevice,
    gcs: &mut [&mut crate::model::session_cache::GpuSessionCache],
    opts: &[DecodeOpts],
) -> Result<Vec<ForwardResult>> {
    let n = tokens.len();
    ensure!(n >= 1 && n == sessions.len() && n == gcs.len() && n == opts.len(), "inkling2_loop lockstep: row count mismatch");
    let cfg = weights.config.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop decode: config has no inkling2 section"))?;
    ensure!(weights.hidden_size == H && cfg.hidden_size == H, "inkling2_loop decode: hidden size {} != {H}", weights.hidden_size);
    let poss: Vec<usize> = sessions.iter().map(|s| s.pos).collect();
    for i in 0..n {
        ensure!(poss[i] + 1 <= sessions[i].max_context, "inkling2_loop decode: context overflow {} > {}", poss[i] + 1, sessions[i].max_context);
        gcs[i].ensure_paged_block_capacity_self(poss[i])?;
        kv::ensure_live_conv(&mut *gcs[i], gpu)?;
    }
    let mut pairs: Vec<(Inkling2State, DecodeScratch)> = Vec::with_capacity(n);
    let mut taken_err = None;
    for i in 0..n {
        match gcs[i].inkling2.take() {
            Some(p) => pairs.push(p),
            None => match alloc_pair(weights, cfg, sessions[i].max_context, gpu) {
                Ok(p) => pairs.push(p),
                Err(e) => {
                    taken_err = Some(e);
                    break;
                }
            },
        }
    }
    // The state pairs go back to their caches on every exit, error included.
    let result = match taken_err {
        Some(e) => Err(e),
        None => lockstep_body(weights, cfg, tokens, &poss, &mut pairs, gcs, gpu, opts),
    };
    for (i, p) in pairs.into_iter().enumerate() {
        gcs[i].inkling2 = Some(p);
    }
    let r = result?;
    for i in 0..n {
        sessions[i].pos = poss[i] + 1;
    }
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
fn lockstep_body(
    weights: &ModelWeights, cfg: &Inkling2Config, tokens: &[u32], poss: &[usize], pairs: &mut [(Inkling2State, DecodeScratch)],
    gcs: &[&mut crate::model::session_cache::GpuSessionCache], gpu: &GpuDevice, opts: &[DecodeOpts],
) -> Result<Vec<ForwardResult>> {
    use super::batched::{cascade_enabled_from, cascade_global_attention, shared_prefix_blocks, CascadeCall};
    let n = tokens.len();
    let views: Vec<KvView> = gcs.iter().map(|g| kv_view(&**g)).collect::<Result<_>>()?;
    let pool = expert_pool(weights, cfg)?;
    let apps = forward::build_apps(cfg)?;
    for i in 0..n {
        body_begin(weights, cfg, tokens[i], poss[i], &views[i], &mut pairs[i].1)?;
    }
    let cascade_on = (2..=CASC_MAX_ROWS).contains(&n) && cascade_enabled_from(std::env::var("LAIATH_CASCADE_SDP").ok().as_deref());
    let mut slots: Vec<CascSlot> = Vec::new();
    if cascade_on {
        if pairs[0].1.casc.is_none() {
            pairs[0].1.casc = Some(CascBufs::alloc(gpu)?);
        }
        let b = pairs[0].1.casc.as_ref().unwrap();
        slots = (0..n).map(|i| b.slot(i)).collect();
    }
    // Batched lockstep step (WP-LOCKSTEP-BATCH): one row-exact layer step over all rows; n = 1 keeps the solo loop.
    // The scratch stays in `pairs[0].1.lockstep` (taken per application), so an error never drops it (C-LSCRATCH).
    let use_ls = super::lockstep::lockstep_rows(n)?;
    if use_ls {
        if pairs[0].1.lockstep.is_none() {
            pairs[0].1.lockstep = Some(super::lockstep::LockstepScratch::alloc(gpu, super::lockstep::LOCKSTEP_CAP)?);
        }
        let s = pairs[0].1.lockstep.as_mut().unwrap();
        s.sync = SyncCount::default();
        s.upload_tau(cfg, poss)?;
    }
    let kv_lens_us: Vec<usize> = poss.iter().map(|p| p + 1).collect();
    let kv_lens_i32: Vec<i32> = kv_lens_us.iter().map(|&l| l as i32).collect();
    let mut n_prevs = vec![0usize; n];
    for app in &apps {
        for i in 0..n {
            app_enter(cfg, &mut pairs[i].1, app, &mut n_prevs[i])?;
        }
        let slot = app.slot as usize;
        // Shared leading global block ids of this application's rows; 0 = run each row solo.
        let mut prefix = 0usize;
        if cascade_on && app.global {
            let tables: Vec<&[i32]> = gcs.iter().filter_map(|g| g.fa_block_tables.as_ref().and_then(|t| t.get(slot)).map(|v| v.as_slice())).collect();
            let same_pool = views.iter().all(|v| {
                v.k_pool(slot).as_ptr() == views[0].k_pool(slot).as_ptr() && v.v_pool(slot).as_ptr() == views[0].v_pool(slot).as_ptr() && v.n_blocks == views[0].n_blocks
            });
            if tables.len() == n && same_pool {
                prefix = shared_prefix_blocks(&tables, &kv_lens_us, kv::PAGE);
            }
        }
        if prefix == 0 {
            if use_ls {
                let mut s = pairs[0].1.lockstep.take().ok_or_else(|| anyhow!("inkling2_loop: lockstep scratch missing"))?;
                let r = unsafe { super::lockstep::layer_step_lockstep(weights, cfg, app, pairs, &views, poss, &n_prevs, pool, &mut s) };
                pairs[0].1.lockstep = Some(s);
                r?;
                continue;
            }
            for i in 0..n {
                let (st, sc) = &mut pairs[i];
                unsafe { layer_step(weights, cfg, st, &views[i], sc, app, poss[i], n_prevs[i], pool, Part::All, None)? };
            }
            continue;
        }
        for i in 0..n {
            let (st, sc) = &mut pairs[i];
            unsafe { layer_step(weights, cfg, st, &views[i], sc, app, poss[i], n_prevs[i], pool, Part::Pre, Some(slots[i]))? };
        }
        let i2 = weights.layers[app.phys as usize].inkling2.as_deref().ok_or_else(|| anyhow!("inkling2_loop: layer {} has no inkling2 tensors", app.phys))?;
        let rel_proj = i2.attn_rel_bias.as_ptr();
        let rel_extent = attention::rel_extent(true, cfg.relative_extent) as i32;
        let ones = pairs[0].1.ones();
        let bts: Vec<*const i32> = views.iter().map(|v| v.table(slot).as_ptr()).collect();
        let call = CascadeCall {
            q: slots[0].q,
            o: slots[0].o,
            norm_alpha: ones,
            kv_lens: &kv_lens_i32,
            kv_pool_k: views[0].k_pool(slot).as_ptr(),
            kv_pool_v: views[0].v_pool(slot).as_ptr(),
            block_tables: &bts,
            n_blocks_per_session: views[0].n_blocks as i32,
            prefix_blocks: prefix,
            rel_states: slots[0].rel,
            rel_proj,
            rel_extent,
            sink: slots[0].sink,
        };
        if !unsafe { cascade_global_attention(&call)? } {
            for i in 0..n {
                let c = SdpCall {
                    q: slots[i].q,
                    o: slots[i].o,
                    norm_alpha: ones,
                    kv_pool_k: views[i].k_pool(slot).as_ptr(),
                    kv_pool_v: views[i].v_pool(slot).as_ptr(),
                    block_table: bts[i],
                    n_blocks_per_session: views[i].n_blocks as i32,
                    total_pool_blocks: views[i].pool_blocks(slot) as i32,
                    rel_states: slots[i].rel,
                    rel_proj,
                    rel_extent,
                    sink: slots[i].sink,
                    window: 0,
                };
                unsafe { attention::sdp_paged(&c, poss[i], 1, pairs[i].0.layout.swa_sub_chunk())? };
            }
        }
        for i in 0..n {
            let (st, sc) = &mut pairs[i];
            unsafe { layer_step(weights, cfg, st, &views[i], sc, app, poss[i], n_prevs[i], pool, Part::Post, Some(slots[i]))? };
        }
    }
    if use_ls {
        let s_sync = pairs[0].1.lockstep.as_ref().map(|s| (s.sync.d2h, s.sync.h2d)).unwrap_or((0, 0));
        pairs[0].1.sync.d2h += s_sync.0;
        pairs[0].1.sync.h2d += s_sync.1;
    }
    #[cfg(test)]
    let lm_ref = LM_ROWS_OFF.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    let lm_ref = false;
    if lm_ref {
        // Reference run: the per-row `body_end` loop (one lm_head call + one D2H per row).
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(body_end(weights, cfg, &mut pairs[i].1, opts[i])?);
        }
        return Ok(out);
    }
    lockstep_end(weights, cfg, pairs, opts)
}

/// Test-only: when set, `lockstep_body` runs the per-row `body_end` loop (reference run of the lm-rows check).
#[cfg(test)]
pub(crate) static LM_ROWS_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tail of the lockstep step (S4 perf r5 L1): the per-row `body_end_fin` in row order, then the rows that need
/// logits in groups of up to `LM_GROUP` through ONE `lm_head_logits_rows` call each (one weight read) into
/// `pairs[0]`'s logits / bf16 slots, ONE D2H per group, split per row for the host argmax / logprobs. Each
/// row's logits are bitwise its per-row `body_end` logits (the m-row kernel is row invariant, ULT
/// `inkling2_lmhead_q8_bf16in_row_invariant_and_close`); `skip_lm_head` rows return the empty result.
fn lockstep_end(weights: &ModelWeights, cfg: &Inkling2Config, pairs: &mut [(Inkling2State, DecodeScratch)], opts: &[DecodeOpts]) -> Result<Vec<ForwardResult>> {
    let n = pairs.len();
    let rows = pairs[0].1.lm_rows;
    ensure!(pairs.iter().all(|p| p.1.lm_rows == rows), "inkling2_loop lockstep: rows disagree on lm_rows");
    let mut need = Vec::with_capacity(n);
    for i in 0..n {
        need.push(body_end_fin(weights, cfg, &mut pairs[i].1, opts[i])?);
    }
    let idx: Vec<usize> = (0..n).filter(|&i| need[i]).collect();
    let mut logits_of: Vec<Option<Vec<f32>>> = vec![None; n];
    for grp in idx.chunks(LM_GROUP) {
        // The fin rows are read by the group's casts after every row's `rms_rows` (one in-order queue); the bf16
        // and logits slots of `pairs[0]` are written only here, and the blocking D2H ends each group's use.
        let fins: Vec<*const f32> = grp.iter().map(|&i| pairs[i].1.p(pairs[i].1.o.fin) as *const f32).collect();
        let sc0 = &pairs[0].1;
        unsafe { lm_head_logits_rows(weights, cfg, sc0, &fins)? };
        let mut buf = vec![0f32; grp.len() * rows];
        sc0.logits.copy_to_host(&mut buf).map_err(|e| anyhow!("inkling2_loop logits D2H: {e:?}"))?;
        for (k, &i) in grp.iter().enumerate().rev() {
            logits_of[i] = Some(buf.split_off(k * rows));
        }
    }
    Ok(logits_of.into_iter().zip(opts).map(|(l, o)| l.map_or_else(skip_result, |l| body_end_host(l, *o))).collect())
}

fn expert_pool<'a>(weights: &'a ModelWeights, cfg: &Inkling2Config) -> Result<&'a std::sync::Mutex<crate::model::inkling2_slot_pool::Inkling2SlotPool>> {
    ensure!(cfg.gate_rank <= MAX_RANK, "inkling2_loop decode: gate rank {} > {MAX_RANK}", cfg.gate_rank);
    let g = weights.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop: weights carry no inkling2 globals"))?;
    g.pool.get().ok_or_else(|| anyhow!("inkling2_loop: expert pool not initialised"))
}

/// Embedding + `token_embd_norm` of one decode token into `sc` (everything before the application loop).
fn body_begin(weights: &ModelWeights, cfg: &Inkling2Config, token_id: u32, pos: usize, kvv: &KvView, sc: &mut DecodeScratch) -> Result<()> {
    let g = weights.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop: weights carry no inkling2 globals"))?;
    if pos == 0 {
        kvv.reset_conv()?;
    }
    // Embedding row + weighted norm (`token_embd_norm`).
    let hidden = embed_lookup(&weights.token_embd_cpu, tensor_dtype(&weights.gguf, "token_embd.weight"), &[token_id], H)?;
    ensure!(hidden.len() == H, "inkling2_loop: embedding row {} != {H}", hidden.len());
    sc.cur = 0;
    sc.nb = 0;
    sc.n_pre = 0;
    sc.sync = SyncCount::default();
    sc.hs[0].copy_from_host(&hidden).map_err(|e| anyhow!("inkling2_loop embedding upload: {e:?}"))?;
    let eps = cfg.rms_eps;
    // One tau per step (`qkr_scales` on a global app; global apps share q/rel tau).
    let probe = App { phys: 0, pass: 1, slot: 0, global: true };
    let tau = attention::qkr_scales(&probe, pos, cfg.log_scale_alpha, cfg.log_scale_floor).0.unwrap_or(1.0);
    sc.tau.copy_from_host(&[tau; 4]).map_err(|e| anyhow!("inkling2_loop tau upload: {e:?}"))?;
    unsafe {
        rms_rows(sc.hs[0].as_ptr(), g.token_embd_norm.as_ptr(), sc.h_other(), 1, H, eps)?;
    }
    sc.cur = 1;
    Ok(())
}

/// Loop-start bookkeeping before application `app` (block states of the previous pass).
fn app_enter(cfg: &Inkling2Config, sc: &mut DecodeScratch, app: &App, n_prev: &mut usize) -> Result<()> {
    if app.phys as usize == cfg.loop_start {
        unsafe {
            if app.pass == 1 {
                copy_f32(sc.p(sc.o.pre), sc.h(), H)?;
                sc.n_pre = sc.nb;
            } else {
                let np = sc.nb.checked_sub(sc.n_pre + 1).ok_or_else(|| anyhow!("inkling2_loop: loop restart with no block states"))?;
                ensure!(np < MAX_STATES - 1, "inkling2_loop: too many previous block states {np}");
                for i in 0..np {
                    copy_f32(sc.p(sc.o.prev + i * H), sc.blk(sc.n_pre + 1 + i), H)?;
                }
                copy_f32(sc.p(sc.o.prev + np * H), sc.h(), H)?;
                // Cached normalised previous-pass states for every message mix of this pass (one m-row launch;
                // row k reads prev(k) only, so each row equals the per-call `mix` norm).
                rms_rows(sc.p(sc.o.prev), sc.ones(), sc.nprev(), np + 1, H, MIX_EPS)?;
                copy_f32(sc.h(), sc.p(sc.o.pre), H)?;
                sc.nb = sc.n_pre;
                *n_prev = np;
            }
        }
    }
    Ok(())
}

/// Output mix, norm, LM head, softcap and the host argmax / logprobs of one row after its last application.
fn body_end(weights: &ModelWeights, cfg: &Inkling2Config, sc: &mut DecodeScratch, opts: DecodeOpts) -> Result<ForwardResult> {
    if !body_end_fin(weights, cfg, sc, opts)? {
        return Ok(skip_result());
    }
    unsafe { lm_head_logits(weights, cfg, sc, sc.p(sc.o.fin), 1)? };
    let mut logits = vec![0f32; sc.lm_rows];
    sc.logits.copy_to_host(&mut logits).map_err(|e| anyhow!("inkling2_loop logits D2H: {e:?}"))?;
    Ok(body_end_host(logits, opts))
}

/// Result of a `skip_lm_head` row.
fn skip_result() -> ForwardResult {
    ForwardResult { logits: Vec::new(), all_logits: None, hidden_state: None, all_hidden_states: None, next_token: None, logprobs: None }
}

/// Device part of `body_end`: output mix over [blocks.., hidden] into `mixout` (every row), then for a row
/// that needs logits the output_norm into `fin`. Returns whether the row needs logits (`!skip_lm_head`).
fn body_end_fin(weights: &ModelWeights, cfg: &Inkling2Config, sc: &mut DecodeScratch, opts: DecodeOpts) -> Result<bool> {
    let g = weights.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop: weights carry no inkling2 globals"))?;
    let eps = cfg.rms_eps;
    unsafe {
        let mut states = [null::<f32>(); MAX_STATES];
        for (i, s) in states.iter_mut().enumerate().take(sc.nb) {
            *s = sc.blk(i);
        }
        states[sc.nb] = sc.h();
        mix_cached(sc, &states[..sc.nb + 1], sc.nblk(), sc.nb, &[g.output_res_query.as_ptr()], &[sc.p(sc.o.mixout)])?;
        if opts.skip_lm_head {
            return Ok(false);
        }
        rms_rows(sc.p(sc.o.mixout), weights.output_norm.as_ptr(), sc.p(sc.o.fin), 1, H, eps)?;
    }
    Ok(true)
}

/// Host part of `body_end`: argmax (with the EOS mask) and the #512 logprobs over one full-vocabulary row.
fn body_end_host(logits: Vec<f32>, opts: DecodeOpts) -> ForwardResult {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if opts.mask_eos && i as u32 == opts.eos_id {
            continue;
        }
        if best.map_or(true, |(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    let next_token = best.map(|(i, _)| i as u32);
    let logprobs = if opts.want_logprobs {
        next_token.map(|t| host_logprobs(&logits, t, opts.mask_eos, opts.eos_id, opts.top_logprobs_k))
    } else {
        None
    };
    ForwardResult {
        logits,
        all_logits: None,
        hidden_state: None,
        all_hidden_states: None,
        next_token,
        logprobs,
    }
}

/// #512 logprobs on the host logits row (already copied back for the argmax): log-softmax + top-`k`,
/// with a masked EOS treated as -inf like `laiath_logprobs_topk_rows`, so top[0] is the chosen token.
fn host_logprobs(logits: &[f32], chosen: u32, mask_eos: bool, eos_id: u32, k: u8) -> crate::model::forward_result::TokenLogprobs {
    let k = (k as usize).clamp(1, crate::model::forward_result::MAX_TOP_LOGPROBS_K);
    let masked;
    let row = if mask_eos && (eos_id as usize) < logits.len() {
        let mut v = logits.to_vec();
        v[eos_id as usize] = f32::NEG_INFINITY;
        masked = v;
        &masked[..]
    } else {
        logits
    };
    let (logsumexp, mut top) = laiath_sampling::log_softmax_topk(row, k);
    top.truncate(k);
    top.retain(|&(_, lp)| lp.is_finite());
    crate::model::forward_result::TokenLogprobs {
        chosen_logprob: row.get(chosen as usize).map(|&l| l - logsumexp).unwrap_or(f32::NEG_INFINITY),
        top,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::forward::{block_mix, controller, global_inputs, sliding_inputs, GateW};

    #[test]
    fn matvec_tiled_guard() {
        assert_eq!(MATVEC_TILED_MIN_M, 8);
        for m in 1..=7usize {
            assert!(!matvec_tiled(m), "m={m} must keep the untiled entry");
        }
        for m in [8usize, 9, 259, 290, 512] {
            assert!(matvec_tiled(m), "m={m} must use the tiled entry");
        }
    }

    #[test]
    fn matvec_k_split_guard() {
        assert!(matvec_k_split(8, 1, 2304));
        assert!(matvec_k_split(8, 128, 2304));
        assert!(matvec_k_split(64, 64, 4608));
        assert!(matvec_k_split(512, 1, 2304));
        assert!(!matvec_k_split(4, 2304, 64), "gate forget/gain (ncols = rank) stays batched");
        assert!(!matvec_k_split(64, 128, 2304), "m*nrows > 4096 stays tiled");
        assert!(!matvec_k_split(512, 128, 2304));
        assert!(!matvec_k_split(8, 1, 1000), "ncols % 64 != 0");
    }

    /// fp32 reduction-order tolerance, relative to s = sum|w*x| of the dot (worst-case bound ~ ncols * eps
    /// = 4608 * 6e-8 = 2.7e-4; typical ~ sqrt(ncols) * eps, far below 1e-4).
    const KSPLIT_TOL: f64 = 1e-4;

    /// Kernel-level, full routed domain: `matvec_rows` and the previous route each within `KSPLIT_TOL * s`
    /// of an f64 CPU dot, within `2 * KSPLIT_TOL * s` of each other, the `_m` route no less accurate than
    /// the previous route vs f64, and on the `_m` route bit-equal per token to `laiath_matvec_f32`.
    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn matvec_rows_k_split_matches_previous_route() {
        // SAFETY: set before any device/queue init in this test; the ULT runs with --test-threads=1,
        // so no other thread reads the environment concurrently.
        unsafe { std::env::set_var("LAIATH_QUEUE_PROFILING", "0") };
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let mut seed = 0xF32_0003u64;
        let (mut routed, mut bit_checked) = (0usize, 0usize);
        // Worst f64-relative error (|y - exact| / sum|w*x|) over the shapes the `_m` route takes.
        let (mut worst_old, mut worst_new) = (0f64, 0f64);
        for &ncols in &[1024usize, 2304, 4608] {
            for &nrows in &[1usize, 5, 16, 64, 128] {
                let w = rnd(&mut seed, nrows * ncols, 1.0);
                let dw = dev(&gpu, &w);
                for &m in &[1usize, 2, 3, 4, 5, 6, 7, 8, 64, 512] {
                    let x = rnd(&mut seed, m * ncols, 1.0);
                    let dx = dev(&gpu, &x);
                    let (d_new, d_old) = (dev(&gpu, &vec![0f32; m * nrows]), dev(&gpu, &vec![0f32; m * nrows]));
                    unsafe {
                        assert_eq!(matvec_rows(dw.as_ptr(), dx.as_ptr(), d_new.as_mut_ptr(), m, nrows, ncols, true), 0);
                        let rc = if matvec_tiled(m) {
                            ew0::laiath_matvec_f32_batched_tiled(dw.as_ptr(), dx.as_ptr(), d_old.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
                        } else {
                            ew0::laiath_matvec_f32_batched(dw.as_ptr(), dx.as_ptr(), d_old.as_mut_ptr(), m as i32, nrows as i32, ncols as i32)
                        };
                        assert_eq!(rc, 0);
                    }
                    gpu.sync();
                    let (new, old) = (rd(&d_new, m * nrows), rd(&d_old, m * nrows));
                    // Both routes are fp32 reductions over `ncols` terms in different orders, so neither is the
                    // reference: compare each to an f64 CPU dot, scaled by s = sum|w*x| (the reduction-order
                    // error bound grows with s, not with |result|). Stated tolerance: KSPLIT_TOL * s per route,
                    // 2 * KSPLIT_TOL * s between routes.
                    let (mut e_old, mut e_new, mut a_old, mut a_new) = (0f64, 0f64, 0f64, 0f64);
                    for t in 0..m {
                        for r in 0..nrows {
                            let (wr, xt) = (&w[r * ncols..(r + 1) * ncols], &x[t * ncols..(t + 1) * ncols]);
                            let (mut exact, mut s) = (0f64, 0f64);
                            for (&wv, &xv) in wr.iter().zip(xt) {
                                let p = wv as f64 * xv as f64;
                                exact += p;
                                s += p.abs();
                            }
                            let s = s.max(f64::MIN_POSITIVE);
                            let (a, b) = (new[t * nrows + r] as f64, old[t * nrows + r] as f64);
                            let (da, db) = ((a - exact).abs(), (b - exact).abs());
                            assert!(da <= KSPLIT_TOL * s, "new route vs f64: m={m} nrows={nrows} ncols={ncols} t={t} r={r}: {a} vs {exact} (s={s})");
                            assert!(db <= KSPLIT_TOL * s, "old route vs f64: m={m} nrows={nrows} ncols={ncols} t={t} r={r}: {b} vs {exact} (s={s})");
                            assert!((a - b).abs() <= 2.0 * KSPLIT_TOL * s, "new vs old: m={m} nrows={nrows} ncols={ncols} t={t} r={r}: {a} vs {b} (s={s})");
                            e_new = e_new.max(da / s);
                            e_old = e_old.max(db / s);
                            a_new = a_new.max(da);
                            a_old = a_old.max(db);
                        }
                    }
                    let ks = matvec_k_split(m, nrows, ncols);
                    println!(
                        "INK2-KSPLIT-ERR m={m} nrows={nrows} ncols={ncols} route={} old_abs={a_old:.3e} old_rel_s={e_old:.3e} new_abs={a_new:.3e} new_rel_s={e_new:.3e}",
                        if ks { "_m" } else { "prev" }
                    );
                    if ks {
                        worst_old = worst_old.max(e_old);
                        worst_new = worst_new.max(e_new);
                    }
                    if ks {
                        routed += 1;
                        let d_solo = dev(&gpu, &vec![0f32; nrows]);
                        for t in 0..m.min(4) {
                            unsafe {
                                assert_eq!(ew0::laiath_matvec_f32(dw.as_ptr(), dx.as_ptr().add(t * ncols), d_solo.as_mut_ptr(), nrows as i32, ncols as i32), 0);
                            }
                            gpu.sync();
                            let solo = rd(&d_solo, nrows);
                            let got: Vec<u32> = new[t * nrows..(t + 1) * nrows].iter().map(|v| v.to_bits()).collect();
                            let want: Vec<u32> = solo.iter().map(|v| v.to_bits()).collect();
                            assert_eq!(got, want, "_m route not bit-equal to laiath_matvec_f32: m={m} t={t} nrows={nrows} ncols={ncols}");
                            bit_checked += 1;
                        }
                    }
                }
            }
        }
        assert!(routed > 0 && bit_checked > 0, "no shape reached the _m route; the test is vacuous");
        println!("INK2-KSPLIT routed={routed} bit_checked={bit_checked} worst_old_rel_s={worst_old:.3e} worst_new_rel_s={worst_new:.3e}");
        // The `_m` route must be no less accurate than the route it replaces (2x headroom for order noise;
        // 1e-7 floor = fp32 epsilon scale, so an exact old route does not make the bound zero).
        assert!(
            worst_new <= 2.0 * worst_old.max(1e-7),
            "_m route less accurate than the previous route vs f64: new {worst_new:.3e} > 2 x old {worst_old:.3e}"
        );
    }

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

    fn rd(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).unwrap();
        v
    }

    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    fn dot(w: &[f32], x: &[f32]) -> f32 {
        w.iter().zip(x).map(|(a, b)| a * b).sum()
    }

    /// Host gate weights + their device copies.
    struct Gate {
        d: (Vec<f32>, Vec<f32>, Vec<f32>),
        b: (DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>),
    }

    fn mk_gate(gpu: &GpuDevice, seed: &mut u64) -> Gate {
        let d = (rnd(seed, 64 * 2 * H, 0.02), rnd(seed, H * 64, 0.3), rnd(seed, H * 64, 0.3));
        let b = (dev(gpu, &d.0), dev(gpu, &d.1), dev(gpu, &d.2));
        Gate { d, b }
    }

    fn gp(g: &Gate) -> GateP {
        GateP { down: g.b.0.as_ptr(), forget: g.b.1.as_ptr(), gain: g.b.2.as_ptr(), rank: 64 }
    }

    fn gw(g: &Gate) -> GateW<'_> {
        GateW { down: &g.d.0, forget: &g.d.1, gain: &g.d.2, rank: 64 }
    }

    /// #512 host logprobs of the decode row: top[0] is the chosen token, k sorted finite values <= 0,
    /// a masked EOS is no alternative.
    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_logprobs_top_matches_chosen() {
        let logits = [1.0f32, 5.0, 3.0, 4.0, 2.0];
        let lp = host_logprobs(&logits, 1, false, 1, 3);
        assert_eq!(lp.top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 3, 2]);
        assert_eq!(lp.chosen_logprob, lp.top[0].1);
        assert!(lp.top.windows(2).all(|w| w[0].1 >= w[1].1) && lp.top.iter().all(|t| t.1.is_finite() && t.1 <= 0.0));
        // EOS (id 1) masked: chosen is the next best (3), EOS is not an alternative.
        let lp = host_logprobs(&logits, 3, true, 1, 5);
        assert_eq!(lp.top[0].0, 3);
        assert_eq!(lp.chosen_logprob, lp.top[0].1);
        assert!(lp.top.iter().all(|t| t.0 != 1));
        assert_eq!(lp.top.len(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn driver_substeps_match_host_refs() {
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let sc = DecodeScratch::alloc(&gpu, 1, 8).unwrap();
        let eps = 1e-6f32;
        let mut seed = 0x1234_5678u64;

        // MessageGate vs host controller; control: the gate on the raw concat (no norm) differs.
        let (hh, mm) = (rnd(&mut seed, H, 1.0), rnd(&mut seed, H, 1.0));
        let g0 = mk_gate(&gpu, &mut seed);
        let (hd, md, out) = (dev(&gpu, &hh), dev(&gpu, &mm), dev(&gpu, &vec![0f32; H]));
        unsafe { message_gate(&sc, hd.as_ptr(), md.as_ptr(), &gp(&g0), out.as_mut_ptr(), eps).unwrap() };
        let got = rd(&out, H);
        let want = controller(&hh, &mm, &g0.d.0, &g0.d.1, &g0.d.2, 64, eps);
        let d = maxdiff(&got, &want);
        assert!(d <= 1e-3, "message gate maxdiff {d}");
        let cat: Vec<f32> = hh.iter().chain(&mm).cloned().collect();
        let hid: Vec<f32> = (0..64).map(|r| dot(&g0.d.0[r * 2 * H..(r + 1) * 2 * H], &cat)).collect();
        let raw: Vec<f32> = (0..H)
            .map(|j| {
                let f = dot(&g0.d.1[j * 64..(j + 1) * 64], &hid).tanh();
                let gn = dot(&g0.d.2[j * 64..(j + 1) * 64], &hid).tanh();
                hh[j] - f * hh[j] + gn * mm[j]
            })
            .collect();
        assert!(maxdiff(&got, &raw) > 1e-3, "control: the raw-concat gate must differ");

        // Block mix and post-MoE residual.
        let blocks: Vec<Vec<f32>> = (0..3).map(|_| rnd(&mut seed, H, 1.0)).collect();
        let cur = rnd(&mut seed, H, 1.0);
        let q = rnd(&mut seed, H, 1.0);
        let bd: Vec<DeviceBuffer<f32>> = blocks.iter().map(|b| dev(&gpu, b)).collect();
        let (cd, qd, mo) = (dev(&gpu, &cur), dev(&gpu, &q), dev(&gpu, &vec![0f32; H]));
        let mut sp: Vec<*const f32> = bd.iter().map(|b| b.as_ptr()).collect();
        sp.push(cd.as_ptr());
        unsafe { mix(&sc, &sp, &[qd.as_ptr()], &[mo.as_mut_ptr()]).unwrap() };
        let mut hs: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
        hs.push(&cur);
        let d = maxdiff(&rd(&mo, H), &block_mix(&hs, &q));
        assert!(d <= 1e-3, "block mix maxdiff {d}");
        let (ra, rb) = (rnd(&mut seed, H, 1.0), rnd(&mut seed, H, 1.0));
        let (rad, rbd, ro) = (dev(&gpu, &ra), dev(&gpu, &rb), dev(&gpu, &vec![0f32; H]));
        unsafe { residual_add(rad.as_ptr(), rbd.as_ptr(), ro.as_mut_ptr()).unwrap() };
        let wantr: Vec<f32> = ra.iter().zip(&rb).map(|(a, b)| a + b).collect();
        assert!(maxdiff(&rd(&ro, H), &wantr) <= 1e-3, "post-MoE residual");

        // Global 3-row composition (pass 2 with messages) and sliding pass-2 3-row input.
        let gates: Vec<Gate> = (0..3).map(|_| mk_gate(&gpu, &mut seed)).collect();
        let msgs: Vec<Vec<f32>> = (0..3).map(|_| rnd(&mut seed, H, 1.0)).collect();
        let msd: Vec<DeviceBuffer<f32>> = msgs.iter().map(|m| dev(&gpu, m)).collect();
        let msp = [msd[0].as_ptr(), msd[1].as_ptr(), msd[2].as_ptr()];
        let gpd = [gp(&gates[0]), gp(&gates[1]), gp(&gates[2])];
        let gwh = [gw(&gates[0]), gw(&gates[1]), gw(&gates[2])];
        let mrefs: [&[f32]; 3] = [&msgs[0], &msgs[1], &msgs[2]];
        let q3: Vec<Vec<f32>> = (0..3).map(|_| rnd(&mut seed, H, 1.0)).collect();
        let q3d: Vec<DeviceBuffer<f32>> = q3.iter().map(|v| dev(&gpu, v)).collect();
        let norms: Vec<Vec<f32>> = (0..3).map(|_| rnd(&mut seed, H, 0.5).iter().map(|v| v + 1.0).collect()).collect();
        let nd: Vec<DeviceBuffer<f32>> = norms.iter().map(|v| dev(&gpu, v)).collect();
        let outs: Vec<DeviceBuffer<f32>> = (0..3).map(|_| dev(&gpu, &vec![0f32; H])).collect();
        let op = [outs[0].as_mut_ptr(), outs[1].as_mut_ptr(), outs[2].as_mut_ptr()];
        unsafe {
            global_rows(
                &sc, &sp, [q3d[0].as_ptr(), q3d[1].as_ptr(), q3d[2].as_ptr()], Some((msp, gpd)),
                [nd[0].as_ptr(), nd[1].as_ptr(), nd[2].as_ptr()], eps, op, false,
            )
            .unwrap()
        };
        let q3r: [&[f32]; 3] = [&q3[0], &q3[1], &q3[2]];
        let nr: [&[f32]; 3] = [&norms[0], &norms[1], &norms[2]];
        let gwant = global_inputs(&hs, &q3r, Some((&mrefs, &gwh)), &nr, eps);
        let gdev: Vec<Vec<f32>> = outs.iter().map(|b| rd(b, H)).collect();
        for j in 0..3 {
            let d = maxdiff(&gdev[j], &gwant[j]);
            assert!(d <= 1e-3, "global row {j} maxdiff {d}");
        }

        let attn_norm: Vec<f32> = rnd(&mut seed, H, 0.5).iter().map(|v| v + 1.0).collect();
        let and = dev(&gpu, &attn_norm);
        let souts: Vec<DeviceBuffer<f32>> = (0..3).map(|_| dev(&gpu, &vec![0f32; H])).collect();
        let sop = [souts[0].as_mut_ptr(), souts[1].as_mut_ptr(), souts[2].as_mut_ptr()];
        let rp = unsafe { sliding_rows(&sc, cd.as_ptr(), Some((msp, gpd)), and.as_ptr(), eps, sop).unwrap() };
        assert!(rp[0] != rp[1] && rp[1] != rp[2], "pass-2 sliding rows are three distinct rows");
        let swant = sliding_inputs(&cur, Some((&mrefs, &gwh)), &attn_norm, 2, eps);
        let sdev: Vec<Vec<f32>> = souts.iter().map(|b| rd(b, H)).collect();
        for j in 0..3 {
            let d = maxdiff(&sdev[j], &swant[j]);
            assert!(d <= 1e-3, "sliding row {j} maxdiff {d}");
        }
        let one_row = sliding_inputs(&cur, None, &attn_norm, 1, eps);
        assert!(maxdiff(&sdev[0], &one_row[0]) > 1e-3, "control: the one-row form must differ");

        // Attention sub-step cell: sliding pass-2 rows and global rows, 3 distinct rows q/k/v.
        let w_sink = rnd(&mut seed, N_Q_HEADS * H, 0.05);
        let w_gate = rnd(&mut seed, NQ * H, 0.05);
        let (wsd, wgd) = (dev(&gpu, &w_sink), dev(&gpu, &w_gate));
        let attn_o = rnd(&mut seed, NQ, 1.0);
        let aod = dev(&gpu, &attn_o);
        let sk = dev(&gpu, &vec![0f32; N_Q_HEADS]);
        let sk_ctl = dev(&gpu, &vec![0f32; N_Q_HEADS]);
        let gl = dev(&gpu, &vec![0f32; NQ]);
        let go = dev(&gpu, &vec![0f32; NQ]);
        for (name, rows_dev, rows_host) in [("sliding pass-2", &souts, &sdev), ("global", &outs, &gdev)] {
            let r = AttnRows { q: rows_dev[0].as_ptr(), k: rows_dev[1].as_ptr(), v: rows_dev[2].as_ptr() };
            assert!(r.q_side() == r.q, "{name}: q-side ops read the q row");
            assert!(maxdiff(&rows_host[0], &rows_host[1]) > 1e-3 && maxdiff(&rows_host[1], &rows_host[2]) > 1e-3, "{name}: rows distinct");
            unsafe {
                sink_logits(r.q_side(), wsd.as_ptr(), sk.as_mut_ptr()).unwrap();
                let wantk: Vec<f32> = (0..N_Q_HEADS).map(|h| dot(&w_sink[h * H..(h + 1) * H], &rows_host[0])).collect();
                let d = maxdiff(&rd(&sk, N_Q_HEADS), &wantk);
                assert!(d <= 1e-3, "{name}: sink maxdiff {d}");
                sink_logits(r.k, wsd.as_ptr(), sk_ctl.as_mut_ptr()).unwrap();
                assert!(maxdiff(&rd(&sk_ctl, N_Q_HEADS), &wantk) > 1e-3, "{name}: control: sink fed from row k must differ");
                // Gated o_proj input: sigmoid(W_g . row_q) * attn_out (stand-in f32 W_g for the Q8_0 matvec).
                ck(ew::laiath_matvec_f32(wgd.as_ptr(), r.q_side(), gl.as_mut_ptr(), NQ as i32, H as i32), "test gate matvec").unwrap();
                gate_apply(&sc, gl.as_ptr(), aod.as_ptr(), go.as_mut_ptr()).unwrap();
            }
            let wantg: Vec<f32> =
                (0..NQ).map(|i| attn_o[i] / (1.0 + (-dot(&w_gate[i * H..(i + 1) * H], &rows_host[0])).exp())).collect();
            let d = maxdiff(&rd(&go, NQ), &wantg);
            assert!(d <= 1e-3, "{name}: gated attn_out maxdiff {d}");
        }
    }

    fn bf16_to_f32(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn global_k_rows_have_no_tau() {
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let (pos, thr) = (9000usize, 22.627f32);
        let tau = attention::log_tau(pos, 0.1, 8192);
        assert!(tau > 1.0, "tau at pos {pos} must exceed 1 ({tau})");
        let mut seed = 0xBEEFu64;
        let qh = rnd(&mut seed, NQ, 6.0);
        let kh = rnd(&mut seed, NKV, 8.0);
        let scale: Vec<f32> = rnd(&mut seed, NQ, 0.5).iter().map(|v| v + 1.0).collect();
        let (qd, kd, sd, td) = (dev(&gpu, &qh), dev(&gpu, &kh), dev(&gpu, &scale), dev(&gpu, &[tau]));
        unsafe { clip_qk(qd.as_mut_ptr(), kd.as_mut_ptr(), sd.as_ptr(), td.as_ptr(), null(), thr).unwrap() };
        let (qg, kg) = (rd(&qd, NQ), rd(&kd, NKV));
        let mut qw = Vec::new();
        for h in 0..N_Q_HEADS {
            let r = h * HEAD_DIM..(h + 1) * HEAD_DIM;
            qw.extend(attention::l2_clip(&qh[r.clone()], Some(&scale[r]), thr).iter().map(|v| v * tau));
        }
        let mut kw = Vec::new();
        for h in 0..N_KV_HEADS {
            kw.extend(attention::l2_clip(&kh[h * HEAD_DIM..(h + 1) * HEAD_DIM], None, thr));
        }
        assert!(maxdiff(&qg, &qw) <= 1e-3, "q rows = clip * tau: {}", maxdiff(&qg, &qw));
        assert!(maxdiff(&kg, &kw) <= 1e-3, "k rows = clip, no tau: {}", maxdiff(&kg, &kw));
        // The clip must be active (else the tau check proves nothing).
        assert!(maxdiff(&kw, &kh) > 1e-3, "k clip inactive");

        // Pool rows: the K write at pos 9000 holds the no-tau clip (bf16 rounding allowed).
        let rows = kv::roundup_page(pos + 1);
        let nblk = rows / kv::PAGE;
        let pool = gpu.alloc::<u16>(rows * NKV).unwrap();
        pool.copy_from_host(&vec![0u16; rows * NKV]).unwrap();
        let bt = gpu.alloc::<i32>(nblk).unwrap();
        bt.copy_from_host(&(0..nblk as i32).collect::<Vec<_>>()).unwrap();
        unsafe { kv_write(pool.as_mut_ptr(), bt.as_ptr(), nblk, pos, kd.as_ptr()).unwrap() };
        let mut all = vec![0u16; rows * NKV];
        pool.copy_to_host(&mut all).unwrap();
        let row: Vec<f32> = all[pos * NKV..(pos + 1) * NKV].iter().map(|&u| bf16_to_f32(u)).collect();
        for (i, (a, b)) in row.iter().zip(&kw).enumerate() {
            assert!((a - b).abs() <= 1e-3 + 4.5e-3 * b.abs(), "K pool row elem {i}: {a} vs {b}");
        }

        // Control: a tau pointer for k scales the k rows by tau and must differ.
        let (q2, k2) = (dev(&gpu, &qh), dev(&gpu, &kh));
        unsafe { clip_qk(q2.as_mut_ptr(), k2.as_mut_ptr(), sd.as_ptr(), td.as_ptr(), td.as_ptr(), thr).unwrap() };
        assert!(maxdiff(&rd(&k2, NKV), &kw) > 1e-3, "control: k with tau must differ from the no-tau clip");
    }
}
