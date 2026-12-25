// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 chunked prefill driver (WP3b2a, plan.md C-PREFILL, RT-143/146/158/163/164).
//!
//! `prefill_from_pos_inkling2` splits the input into pieces of the effective chunk (the C-SLOT chunk,
//! `max_pairs / 8`) and calls `prefill_chunk_inkling2` once per piece. A chunk pushes `q_len` rows through
//! the same 48-application schedule as decode, row-batched (`driver::layer_step_rows`-style forms):
//! per-slot conv state and KV pools persist across chunk calls, SWA attention is split by
//! `kv::swa_sub_chunk` inside `attention::sdp_paged`, and MoE is one `moe::call_with_pool(.., m = q_len)`
//! per MoE application. The final mix, norm and LM head run on the LAST row only.
//!
//! There is no prefill-time host fallback: a nonzero kernel return is a forward error with the code.

use anyhow::{bail, Result};

/// RT-143 q_len guard, host-side (outside the sycl gate): a chunk call refuses more rows than the chunk
/// the state and the MoE scratch were sized for.
pub fn check_prefill_q_len(q_len: usize, chunk: usize) -> Result<()> {
    if q_len > chunk {
        bail!("inkling2_loop: prefill q_len {q_len} exceeds chunk {chunk}");
    }
    Ok(())
}

/// Image splice clipping (WP4, R6): the piece `[piece_start, piece_start + piece_len)` of an image span
/// (all positions relative to the same origin, `row_off` = ViT row of the piece's first row) against the
/// chunk `[chunk_start, chunk_start + chunk_len)`. Returns `(chunk_relative_row0, vit_row_start, n_rows)`
/// of the overlap, `None` when the two do not intersect.
pub fn splice_clip(
    piece_start: usize, piece_len: usize, row_off: usize, chunk_start: usize, chunk_len: usize,
) -> Option<(usize, usize, usize)> {
    let lo = piece_start.max(chunk_start);
    let hi = (piece_start + piece_len).min(chunk_start + chunk_len);
    if lo >= hi {
        return None;
    }
    Some((lo - chunk_start, row_off + (lo - piece_start), hi - lo))
}

/// Dump file stem of one image and one chunk call: `j` is the absolute start position of the chunk piece,
/// unique per chunk call whatever the scheduler chunk size (a span split across chunks is never overwritten).
pub fn splice_dump_stem(image: usize, chunk_start: usize) -> String {
    format!("splice-{image}-c{chunk_start}")
}

#[cfg(feature = "sycl")]
pub use device::{
    forward_inkling2_prefill, prefill_chunk_inkling2, prefill_chunk_inkling2_ex, prefill_chunk_inkling2_splice, prefill_from_pos_inkling2,
    prefill_from_pos_inkling2_vit, prefill_with_cache_inkling2, verify_rows_inkling2, verify_rows_inkling2_hist, verify_rows_inkling2_n,
    ChunkExtra, Inkling2VerifySeg, PrefillLog, PrefillScratch, RowSplice,
};

#[cfg(feature = "sycl")]
mod device {
    use anyhow::{anyhow, bail, ensure, Result};
    use laiath_kernels::elementwise as ew;
    use laiath_kernels::elementwise_q4_0 as ew0;
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
    use std::ptr::{null, null_mut};

    use crate::model::arch::inkling2_loop::attention::{self, SdpCall, N_KV_HEADS, N_Q_HEADS};
    use crate::model::arch::inkling2_loop::config::Inkling2Config;
    use crate::model::arch::inkling2_loop::driver::{
        alloc_buf, alloc_pair, ck, kv_view, clip_qk_rows, conv_kv_rows, copy_f32, gate_p, global_rows_m, head_logits_rows, head_mix_rows, head_row, kv_write_rows,
        message_gate_rows, matvec_rows, mix_rows, residual_add_n, rms_rows, sliding_rows_m, DecodeScratch, GateP, RowBufs, H, MAX_BLOCKS, MAX_RANK,
        MAX_STATES, MIX_EPS, MIX_MQ, NKV, NQ, REL_N,
    };
    #[cfg(test)]
    use crate::model::arch::inkling2_loop::driver::{global_rows_m_ref, mix_rows_ref};
    use crate::model::arch::inkling2_loop::forward::{self, App};
    use crate::model::arch::inkling2_loop::kv::{self, Inkling2State, KvView};
    use crate::model::arch::inkling2_loop::moe::{self, MoeScratch, SyncCount};
    use crate::model::arch::inkling2_loop::taps::{tap_slot, Inkling2Taps, N_TAPS, TAP_H};
    use crate::model::forward_result::ForwardResult;
    use crate::model::utils::{embed_lookup, kq_grain_arm, quant_matvec_batched, quant_matvec_batched_soa_kq_g, IQ_GEMM_GRAIN};
    use crate::model::weights::{tensor_dtype, ModelWeights};
    use laiath_kernels::gpu::DeviceView;

    /// Prefill projection: Q8_0 with a prefill SOA copy and m > 1 goes to the oneDNN grain GEMM
    /// (`IQ_GEMM_GRAIN`); everything else (m == 1, other dtypes, no SOA copy) takes the AoS path as before.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn proj_q8(
        dtype: u32, packed: &DeviceView<u8>, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>, input: *const f32, output: *mut f32,
        m: i32, n: i32, k: i32, gpu: &GpuDevice,
    ) -> i32 {
        if soa.is_some() && kq_grain_arm(dtype, m, IQ_GEMM_GRAIN) {
            // The grain entry is untraced manual FFI; under LAIATH_TRACE_KERNELS give it its own record so the
            // sync trace stops charging its device time to the next traced kernel. Off by default (one cached load).
            if !laiath_kernels::trace::enabled() {
                return quant_matvec_batched_soa_kq_g(dtype, packed.as_ptr(), soa, &None, input, output, m, n, k, gpu, IQ_GEMM_GRAIN);
            }
            let t0 = laiath_kernels::trace::now_ns();
            let rc = quant_matvec_batched_soa_kq_g(dtype, packed.as_ptr(), soa, &None, input, output, m, n, k, gpu, IQ_GEMM_GRAIN);
            laiath_kernels::trace::sync_if_enabled();
            let dur = laiath_kernels::trace::now_ns() - t0;
            laiath_kernels::trace::record("inkling2_proj_q8_grain", "f32", "f32", &format!("m={m} n={n} k={k}"), t0, dur);
            rc
        } else {
            quant_matvec_batched(dtype, packed.as_ptr(), &None, input, output, m, n, k)
        }
    }

    /// C-REF (RT-109): when set, `chunk_body` / `layer_step_rows` run the HEAD glue lines verbatim.
    #[cfg(test)]
    pub(crate) static REF_GLUE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    #[cfg(test)]
    fn ref_glue() -> bool {
        REF_GLUE.load(std::sync::atomic::Ordering::SeqCst)
    }
    #[cfg(not(test))]
    #[inline(always)]
    fn ref_glue() -> bool {
        false
    }

    /// C-WIDX: offset (in i32) of the row-index table for `k` states, `k` in `2..=MAX_STATES`.
    pub(crate) const fn widx_off(k: usize, cap: usize) -> usize {
        (k - 2) * MAX_STATES * cap
    }

    /// C-WIDX: total entries of the table (`k = MAX_STATES` ends at this length).
    pub(crate) const fn widx_len(cap: usize) -> usize {
        (MAX_STATES - 1) * MAX_STATES * cap
    }

    /// Offsets (in f32) of the prefill arena regions, each `[slot][cap][width]`, 64-byte aligned.
    macro_rules! regions {
        ($cap:ident; $($name:ident: $w:expr),* $(,)?) => {
            struct POff {
                $($name: usize,)*
                total: usize,
            }
            impl POff {
                fn new($cap: usize) -> Self {
                    let mut t = 0usize;
                    $(
                        let $name = {
                            let o = t;
                            t += ($w).div_ceil(16) * 16;
                            o
                        };
                    )*
                    Self { $($name,)* total: t }
                }
            }
        };
    }

    regions! { cap;
        ones: NQ,
        pre: cap * H,
        blk: MAX_BLOCKS * cap * H,
        prev: MAX_BLOCKS * cap * H,
        normed: MAX_STATES * cap * H,
        logit: MAX_STATES * cap,
        logit_t: MIX_MQ * MAX_STATES * cap,
        msg: 4 * cap * H,
        mixout: 3 * cap * H,
        rows: 3 * cap * H,
        gout: cap * H,
        cat: 2 * cap * H,
        cat_t: 2 * cap * H,
        hid: cap * MAX_RANK,
        gf: cap * H,
        gg: cap * H,
        gt: cap * H,
        q: cap * NQ,
        kraw: cap * NKV,
        vraw: cap * NKV,
        kc: cap * NKV,
        vc: cap * NKV,
        vn: cap * NKV,
        taps: cap * 32,
        rel: cap * REL_N,
        sink: cap * N_Q_HEADS,
        o: cap * NQ,
        gl: cap * NQ,
        gs: cap * NQ,
        gated: cap * NQ,
        aout: cap * H,
        a: cap * H,
        res: cap * H,
        x: cap * H,
        x2: cap * H,
        nm: cap * H,
        rl: cap * moe::N_EXPERT,
        moe_out: cap * H,
        cv: cap * H,
    }

    /// Per-session prefill counters (`DecodeScratch::prefill`): swapped into the shared `PrefillScratch`
    /// for the duration of one chunk call, so `sync` / `chunk_log` stay per session.
    #[derive(Default)]
    pub struct PrefillLog {
        /// Cumulative host round trips of every chunk call since the session state was built.
        pub(crate) sync: SyncCount,
        /// Per chunk call of the latest `prefill_from_pos_inkling2` entry (see `PrefillScratch::chunk_log`).
        pub(crate) chunk_log: Vec<(SyncCount, u64)>,
    }

    /// Prefill scratch: one arena for `cap` rows plus its own `MoeScratch(cap)` and `SyncCount`. One
    /// engine-wide instance (`Inkling2GlobalWeights::prefill`, behind a mutex) serves every session, so the
    /// RA-3 single-set scratch term matches what is allocated (t131 H3b: one set per session at chunk 8192
    /// overcommitted host RAM under concurrent sessions). The arena is transient per chunk call; only
    /// `sync` / `chunk_log` carry session meaning and are swapped with the session's `PrefillLog`.
    pub struct PrefillScratch {
        f: DeviceBuffer<f32>,
        o: POff,
        hs: [DeviceBuffer<f32>; 2],
        bf: DeviceBuffer<u16>,
        tau: DeviceBuffer<f32>,
        /// C-WIDX gathered-row index tables for the mix weighted sum, filled once at `alloc`.
        pub(crate) widx: DeviceBuffer<i32>,
        pub(crate) moe: MoeScratch,
        /// Cumulative host round trips of every chunk call since the session state was built.
        pub(crate) sync: SyncCount,
        /// Per chunk call of the latest `prefill_from_pos_inkling2` entry: the `SyncCount` delta and the
        /// pool `waves` delta of that call (read by the U1 sync-count asserts).
        pub(crate) chunk_log: Vec<(SyncCount, u64)>,
        /// Tap / head staging `[4][m][H]` f32 (WP-PERROW-HEAD), allocated on the first chunk that wants taps,
        /// all-row logits or the head input; never per chunk.
        stage: Option<DeviceBuffer<f32>>,
        /// Current chunk is a verify round (`ChunkExtra::verify`): `matvec_rows` may take the K-split route.
        ksplit: bool,
        cap: usize,
        cur: usize,
        nb: usize,
        n_pre: usize,
    }

    impl PrefillScratch {
        /// `chunk` = the effective chunk the session state was built with.
        pub fn alloc(gpu: &GpuDevice, chunk: usize) -> Result<Self> {
            let cap = chunk.max(1);
            let o = POff::new(cap);
            let f = alloc_buf::<f32>(gpu, o.total, "prefill arena")?;
            f.copy_from_host(&vec![1.0f32; NQ]).map_err(|e| anyhow!("inkling2_loop prefill ones: {e:?}"))?;
            // `o.ones` is offset 0; the copy above fills the head of the arena.
            debug_assert_eq!(o.ones, 0);
            let mut tab = vec![0i32; widx_len(cap)];
            for k in 2..=MAX_STATES {
                let off = widx_off(k, cap);
                for t in 0..cap {
                    for j in 0..k {
                        tab[off + t * k + j] = (j * cap + t) as i32;
                    }
                }
            }
            let widx = alloc_buf::<i32>(gpu, tab.len(), "prefill widx")?;
            widx.copy_from_host(&tab).map_err(|e| anyhow!("inkling2_loop prefill widx upload: {e:?}"))?;
            Ok(Self {
                f,
                o,
                hs: [alloc_buf(gpu, cap * H, "prefill h0")?, alloc_buf(gpu, cap * H, "prefill h1")?],
                bf: alloc_buf(gpu, 2 * cap * NQ, "prefill bf16")?,
                tau: alloc_buf(gpu, cap, "prefill tau")?,
                widx,
                moe: MoeScratch::alloc(gpu, cap)?,
                sync: SyncCount::default(),
                chunk_log: Vec::new(),
                stage: None,
                ksplit: false,
                cap,
                cur: 0,
                nb: 0,
                n_pre: 0,
            })
        }

        /// Row capacity the scratch was built with.
        pub(crate) fn cap(&self) -> usize {
            self.cap
        }

        /// Row-index table for `k` states (`2 <= k <= MAX_STATES`).
        pub(crate) fn widx(&self, k: usize) -> *const i32 {
            assert!(k >= 2 && k <= MAX_STATES, "inkling2_loop: widx table for {k} states");
            // SAFETY: `widx_off(k) + k * cap <= widx_len(cap)` for every k in range.
            unsafe { self.widx.as_ptr().add(widx_off(k, self.cap)) }
        }
        /// Table for a mix over `ns` states; a one-state mix takes no table.
        fn widx_ns(&self, ns: usize) -> *const i32 {
            if ns >= 2 { self.widx(ns) } else { null() }
        }
        /// Normalised-state slot `i` of the arena (`[MAX_STATES][cap][H]`).
        fn normed(&self, i: usize) -> *mut f32 {
            self.p(self.o.normed + i * self.cap * H)
        }
        fn p(&self, off: usize) -> *mut f32 {
            // SAFETY: every offset of `POff` is inside the `o.total` allocation.
            unsafe { self.f.as_mut_ptr().add(off) }
        }
        fn h(&self) -> *mut f32 {
            self.hs[self.cur].as_mut_ptr()
        }
        fn h_other(&self) -> *mut f32 {
            self.hs[1 - self.cur].as_mut_ptr()
        }
        fn blk(&self, i: usize) -> *mut f32 {
            self.p(self.o.blk + i * self.cap * H)
        }
        fn prev(&self, i: usize) -> *mut f32 {
            self.p(self.o.prev + i * self.cap * H)
        }
        pub(crate) fn rb(&self) -> RowBufs {
            RowBufs {
                ones: self.p(self.o.ones),
                cap: self.cap,
                normed: self.p(self.o.normed),
                logit: self.p(self.o.logit),
                logit_t: self.p(self.o.logit_t),
                cat: self.p(self.o.cat),
                cat_t: self.p(self.o.cat_t),
                hid: self.p(self.o.hid),
                gf: self.p(self.o.gf),
                gg: self.p(self.o.gg),
                gt: self.p(self.o.gt),
                gout: self.p(self.o.gout),
                mixout: self.p(self.o.mixout),
                ksplit: self.ksplit,
            }
        }
    }

    /// Cacheless prefill does not exist for this arch: the KV state is the session's (RT-146).
    pub fn forward_inkling2_prefill(_weights: &ModelWeights, _input_ids: &[u32], _gpu: &GpuDevice) -> Result<ForwardResult> {
        bail!("inkling2_loop: no cacheless forward; requires the session KV state")
    }

    /// Prefill of an empty session (`session.pos == 0`); allocates the session state on first use.
    pub fn prefill_with_cache_inkling2(
        weights: &ModelWeights, input_ids: &[u32], session: &mut crate::cache::Session, gpu: &GpuDevice,
        gpu_cache: Option<&mut crate::model::session_cache::GpuSessionCache>,
    ) -> Result<ForwardResult> {
        ensure!(session.pos == 0, "inkling2_loop: prefill_with_cache requires an empty session (pos == 0), got {}", session.pos);
        prefill_from_pos_inkling2(weights, input_ids, session, gpu, gpu_cache, 0)
    }

    /// Prefill `input_ids` at `start_pos`: split into effective-chunk pieces, one `prefill_chunk_inkling2`
    /// call per piece (RT-164); returns the LAST row's logits.
    pub fn prefill_from_pos_inkling2(
        weights: &ModelWeights, input_ids: &[u32], session: &mut crate::cache::Session, gpu: &GpuDevice,
        gpu_cache: Option<&mut crate::model::session_cache::GpuSessionCache>, start_pos: usize,
    ) -> Result<ForwardResult> {
        ensure!(!input_ids.is_empty(), "inkling2_loop: prefill of an empty input");
        ensure!(
            session.pos == start_pos,
            "inkling2_loop: prefill_from_pos session.pos {} != start_pos {start_pos}", session.pos
        );
        ensure!(
            start_pos + input_ids.len() <= session.max_context,
            "inkling2_loop prefill: context overflow {} > {}", start_pos + input_ids.len(), session.max_context
        );
        let gc = gpu_cache.ok_or_else(|| anyhow!("inkling2_loop prefill requires Some(gpu_cache)"))?;
        if let Some((_, sc)) = gc.inkling2.as_mut() {
            sc.prefill.chunk_log.clear();
        }
        let chunk = kv::effective_chunk().max(1);
        let mut pos = start_pos;
        let mut last = None;
        // Diagnostic dump (debug-dump class): target taps, head input and per-row argmax of the whole prompt.
        let dump = laiath_diag::diag_env!("LAIATH_INKLING2_TAP_DUMP").ok().filter(|d| !d.is_empty());
        if let Some(dir) = dump {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).map_err(|e| anyhow!("inkling2_loop tap dump dir {dir:?}: {e}"))?;
            let n = input_ids.len();
            let taps = Inkling2Taps::alloc(gpu, n)?;
            let (mut head_in, mut argmax) = (Vec::with_capacity(n * H), Vec::with_capacity(n));
            for piece in input_ids.chunks(chunk) {
                let mut hi = Vec::new();
                let ex = ChunkExtra { taps: Some((&taps, pos - start_pos)), all_logits: None, head_in: Some(&mut hi), verify: false, hist: None };
                let mut al = Vec::new();
                let ex = ChunkExtra { all_logits: Some(&mut al), ..ex };
                let r = prefill_chunk_inkling2_ex(weights, piece, session, gpu, gc, pos, ex)?;
                let all = r.all_logits.as_deref().unwrap_or(&[]);
                let rows = all.len() / piece.len();
                for row in all.chunks(rows.max(1)) {
                    let mut best = (0usize, f32::NEG_INFINITY);
                    for (i, &v) in row.iter().enumerate() {
                        if v > best.1 {
                            best = (i, v);
                        }
                    }
                    argmax.push(best.0 as f32);
                }
                head_in.extend_from_slice(&hi);
                pos += piece.len();
                last = Some(r);
            }
            let th = taps.to_host(n)?;
            crate::model::utils::save_npy(&dir.join("taps.npy"), &th, &[n, N_TAPS, TAP_H]);
            crate::model::utils::save_npy(&dir.join("head_in.npy"), &head_in, &[n, TAP_H]);
            crate::model::utils::save_npy(&dir.join("logits_argmax.npy"), &argmax, &[n]);
            return last.ok_or_else(|| anyhow!("inkling2_loop: prefill produced no chunk"));
        }
        for piece in input_ids.chunks(chunk) {
            last = Some(prefill_chunk_inkling2(weights, piece, session, gpu, gc, pos)?);
            pos += piece.len();
        }
        last.ok_or_else(|| anyhow!("inkling2_loop: prefill produced no chunk"))
    }

    /// Multi-row verify (S3 WP2, C-VERIFY): one chunk forward of `tokens` (K+1 rows) from the committed
    /// position `pos0`; row `i` of `logits_out` (`[tokens.len()][lm_rows]`, full vocabulary, exact) predicts
    /// the token at `pos0 + i + 1`. `taps_out` (rows >= `tokens.len()`) receives the 4 taps of row `i` at
    /// buffer row `i`. `session.pos` advances by `tokens.len()`; the KV / conv state rollback after a
    /// rejection is the caller's (WP5).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_rows_inkling2(
        weights: &ModelWeights, session: &mut crate::cache::Session, gpu: &GpuDevice, gc: &mut crate::model::session_cache::GpuSessionCache,
        pos0: usize, tokens: &[u32], logits_out: &mut Vec<f32>, taps_out: Option<&Inkling2Taps>,
    ) -> Result<()> {
        verify_rows_inkling2_hist(weights, session, gpu, gc, pos0, tokens, logits_out, taps_out, None)
    }

    /// `verify_rows_inkling2` that also writes the conv history of every application into `hist`
    /// (`ChunkExtra::hist`; `tokens.len() <= kv::CONV_HIST_MAX_ROWS`). `None` is `verify_rows_inkling2`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_rows_inkling2_hist(
        weights: &ModelWeights, session: &mut crate::cache::Session, gpu: &GpuDevice, gc: &mut crate::model::session_cache::GpuSessionCache,
        pos0: usize, tokens: &[u32], logits_out: &mut Vec<f32>, taps_out: Option<&Inkling2Taps>, hist: Option<*mut f32>,
    ) -> Result<()> {
        ensure!(!tokens.is_empty(), "inkling2_loop verify: no rows");
        ensure!(
            hist.is_none() || tokens.len() <= kv::CONV_HIST_MAX_ROWS,
            "inkling2_loop verify: {} rows exceed the conv history capacity {}", tokens.len(), kv::CONV_HIST_MAX_ROWS
        );
        let mut al = Vec::new();
        let ex = ChunkExtra { taps: taps_out.map(|t| (t, 0)), all_logits: Some(&mut al), head_in: None, verify: true, hist };
        let r = prefill_chunk_inkling2_ex(weights, tokens, session, gpu, gc, pos0, ex)?;
        *logits_out = r.all_logits.ok_or_else(|| anyhow!("inkling2_loop verify: no all-row logits"))?;
        Ok(())
    }

    /// One segment of an N-session verify step (S4 WP4, C-VERIFY-N): the session, its cache, the committed
    /// position `pos0` and the K+1 rows `tokens`; row `i` of `logits_out` predicts `pos0 + i + 1`.
    pub struct Inkling2VerifySeg<'a> {
        pub session: &'a mut crate::cache::Session,
        pub gc: &'a mut crate::model::session_cache::GpuSessionCache,
        pub pos0: usize,
        pub tokens: &'a [u32],
        pub logits_out: &'a mut Vec<f32>,
        pub taps_out: Option<&'a Inkling2Taps>,
    }

    /// N-segment verify in one step (plan.md 8.4 level-2): each segment is its solo `verify_rows_inkling2`
    /// chunk forward, so every segment's rows equal its solo verify bitwise (C-INVARIANT); the segments
    /// share the step, not a fused forward.
    pub fn verify_rows_inkling2_n(weights: &ModelWeights, gpu: &GpuDevice, segs: &mut [Inkling2VerifySeg<'_>]) -> Result<()> {
        for seg in segs.iter_mut() {
            verify_rows_inkling2(weights, seg.session, gpu, seg.gc, seg.pos0, seg.tokens, seg.logits_out, seg.taps_out)?;
        }
        Ok(())
    }

    /// One chunk of `input_ids.len()` rows at `start_pos` through the 48-application schedule; advances
    /// `session.pos`. The state pair goes back to the cache on every exit, error included.
    pub fn prefill_chunk_inkling2(
        weights: &ModelWeights, input_ids: &[u32], session: &mut crate::cache::Session, gpu: &GpuDevice,
        gc: &mut crate::model::session_cache::GpuSessionCache, start_pos: usize,
    ) -> Result<ForwardResult> {
        prefill_chunk_inkling2_ex(weights, input_ids, session, gpu, gc, start_pos, ChunkExtra::default())
    }

    /// Optional outputs of a chunk (S3 WP2). All `None` = today's last-row-only path, unchanged (RT-30, DA-22).
    #[derive(Default)]
    pub struct ChunkExtra<'a> {
        /// Tap buffer and the buffer row that chunk row 0 writes to.
        pub taps: Option<(&'a Inkling2Taps, usize)>,
        /// Receives the all-row logits `[rows][lm_rows]` of the chunk.
        pub all_logits: Option<&'a mut Vec<f32>>,
        /// Receives the LM-head input rows (final-norm output) `[rows][H]` of the chunk.
        pub head_in: Option<&'a mut Vec<f32>>,
        /// Verify round (`verify_rows_inkling2` and the rollback re-forward of its accepted rows): small
        /// row-batched f32 matvecs may take the K-split route. A prefill chunk never does, so a token's bits
        /// do not depend on its chunk size.
        pub verify: bool,
        /// Verify-history target (`Inkling2Snapshot::hist_target`, S3 perf round 3): device
        /// `[48][kv::CONV_HIST_ROWS][CONV_STRIDE]` f32; application slot `s` writes rows `[state before | x]`
        /// of its 4 convs at `hist + s * CONV_HIST_ROWS * CONV_STRIDE + channel offset`. Only a verify chunk
        /// of at most `CONV_HIST_MAX_ROWS` rows sets it; `None` = no history (prefill, decode, re-forward).
        pub hist: Option<*mut f32>,
    }

    /// `prefill_chunk_inkling2` with the tap / all-row-logits outputs of `ex`.
    pub fn prefill_chunk_inkling2_ex(
        weights: &ModelWeights, input_ids: &[u32], session: &mut crate::cache::Session, gpu: &GpuDevice,
        gc: &mut crate::model::session_cache::GpuSessionCache, start_pos: usize, ex: ChunkExtra<'_>,
    ) -> Result<ForwardResult> {
        prefill_chunk_inkling2_splice(weights, input_ids, session, gpu, gc, start_pos, ex, &[])
    }

    /// Image rows that overwrite chunk rows after `embed_norm` (WP4, R6): rows `[row0, row0 + rows.len() / H)`
    /// of the chunk. `image`, `span_start` (absolute position of the image's first token), `span_len` (the
    /// image's full row count) and `chunk` (absolute start position of the chunk piece) only label the
    /// `LAIATH_VIT_DUMP_DIR` splice dump.
    pub struct RowSplice<'a> {
        pub row0: usize,
        pub rows: &'a [f32],
        pub image: usize,
        pub span_start: usize,
        pub span_len: usize,
        pub chunk: usize,
    }

    /// `prefill_chunk_inkling2_ex` with image rows spliced over the embedding rows. An empty `splice` is the
    /// text-only path, unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk_inkling2_splice(
        weights: &ModelWeights, input_ids: &[u32], session: &mut crate::cache::Session, gpu: &GpuDevice,
        gc: &mut crate::model::session_cache::GpuSessionCache, start_pos: usize, mut ex: ChunkExtra<'_>, splice: &[RowSplice<'_>],
    ) -> Result<ForwardResult> {
        let q_len = input_ids.len();
        ensure!(q_len >= 1, "inkling2_loop: prefill chunk of 0 rows");
        ensure!(session.pos == start_pos, "inkling2_loop: prefill chunk session.pos {} != start_pos {start_pos}", session.pos);
        ensure!(
            start_pos + q_len <= session.max_context,
            "inkling2_loop prefill: context overflow {} > {}", start_pos + q_len, session.max_context
        );
        let cfg = weights.config.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop prefill: config has no inkling2 section"))?;
        ensure!(weights.hidden_size == H && cfg.hidden_size == H, "inkling2_loop prefill: hidden size {} != {H}", weights.hidden_size);
        // A chunk is at most one effective chunk long. Its start need not be page-aligned: every K/V write and
        // read below is addressed by absolute position (the unaligned form supersedes
        // the ring-aligned one; LAIATH_PREFILL_CHUNK_SIZE=16 emits starts 16, 32, ...).
        let c_eff = kv::effective_chunk();
        ensure!(q_len <= c_eff, "inkling2_loop prefill: chunk of {q_len} rows exceeds the effective chunk {c_eff}");
        // N1 ids: global ids from the engine coordinator and the SWA ring entries, before this chunk's kv_write.
        gc.ensure_paged_block_capacity_self(start_pos + q_len - 1)?;
        kv::ensure_live_conv(gc, gpu)?;
        let mut pair = match gc.inkling2.take() {
            Some(p) => p,
            None => alloc_pair(weights, cfg, session.max_context, gpu)?,
        };
        let result = (|| -> Result<Vec<f32>> {
            super::check_prefill_q_len(q_len, pair.0.layout.chunk)?;
            let view = kv_view(gc)?;
            let g = weights.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop: weights carry no inkling2 globals"))?;
            // One engine-wide prefill arena (t131 H3b); the lock is held for the chunk call, so concurrent
            // sessions' chunks run one at a time on it.
            let mut shared = g.prefill.lock().map_err(|_| anyhow!("inkling2_loop: shared prefill scratch lock poisoned"))?;
            if shared.as_ref().map_or(true, |p| p.cap() != pair.0.layout.chunk.max(1)) {
                *shared = None;
                *shared = Some(PrefillScratch::alloc(gpu, pair.0.layout.chunk)?);
            }
            let ps = shared.as_mut().ok_or_else(|| anyhow!("inkling2_loop: shared prefill scratch missing"))?;
            std::mem::swap(&mut ps.sync, &mut pair.1.prefill.sync);
            std::mem::swap(&mut ps.chunk_log, &mut pair.1.prefill.chunk_log);
            let r = chunk_body(weights, cfg, input_ids, start_pos, &pair.0, &view, &pair.1, ps, gpu, &mut ex, splice);
            std::mem::swap(&mut ps.sync, &mut pair.1.prefill.sync);
            std::mem::swap(&mut ps.chunk_log, &mut pair.1.prefill.chunk_log);
            r
        })();
        gc.inkling2 = Some(pair);
        let logits = result?;
        session.pos = start_pos + q_len;
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in logits.iter().enumerate() {
            if best.map_or(true, |(_, b)| v > b) {
                best = Some((i, v));
            }
        }
        Ok(ForwardResult {
            logits,
            all_logits: ex.all_logits.take().map(std::mem::take),
            hidden_state: None,
            all_hidden_states: None,
            next_token: best.map(|(i, _)| i as u32),
            logprobs: None,
        })
    }

    /// Prefill `input_ids` at `start_pos` with image rows spliced over the embedding rows (WP4, R6, R21).
    /// `pending_vits` carry call-relative spans (`splice_start`, `splice_len`, `embedding_row_offset` as
    /// `pending_vits_for_images` builds them); each effective-chunk piece clips them with `splice_clip`.
    /// Positions stay sequential (no M-RoPE). The ViT forward of a cache MISS runs before the first chunk and
    /// is pushed to `computed_embeddings`. An empty `pending_vits` is exactly `prefill_from_pos_inkling2`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_from_pos_inkling2_vit(
        weights: &ModelWeights, input_ids: &[u32], session: &mut crate::cache::Session, gpu: &GpuDevice,
        gpu_cache: Option<&mut crate::model::session_cache::GpuSessionCache>, start_pos: usize,
        pending_vits: &[crate::model::forward::qwen::mrope::PendingVitSplice<'_>],
        computed_embeddings: &mut Vec<(usize, std::sync::Arc<Vec<f32>>)>,
    ) -> Result<ForwardResult> {
        if pending_vits.is_empty() {
            return prefill_from_pos_inkling2(weights, input_ids, session, gpu, gpu_cache, start_pos);
        }
        ensure!(!input_ids.is_empty(), "inkling2_loop: prefill of an empty input");
        ensure!(
            session.pos == start_pos,
            "inkling2_loop: prefill_from_pos session.pos {} != start_pos {start_pos}", session.pos
        );
        ensure!(
            start_pos + input_ids.len() <= session.max_context,
            "inkling2_loop prefill: context overflow {} > {}", start_pos + input_ids.len(), session.max_context
        );
        let gc = gpu_cache.ok_or_else(|| anyhow!("inkling2_loop prefill requires Some(gpu_cache)"))?;
        if let Some((_, sc)) = gc.inkling2.as_mut() {
            sc.prefill.chunk_log.clear();
        }
        // One ViT output per image (a cache HIT reuses the cached rows), computed before the first chunk.
        let mut vit_outs: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
        for pv in pending_vits {
            ensure!(
                pv.vit_weights.config.out_hidden_size == H,
                "inkling2_loop splice: ViT output hidden size {} != model hidden size {H}", pv.vit_weights.config.out_hidden_size
            );
            let out = if let Some(c) = pv.cached_embedding.as_ref() {
                c.clone()
            } else if let Some((_, m)) = vit_outs.iter().find(|(i, _)| *i == pv.image_index) {
                m.clone()
            } else {
                let o = std::sync::Arc::new(crate::model::vit_forward::vit_forward_one_image_at(
                    pv.vit_weights,
                    gpu,
                    &crate::model::vit_forward::VitImageInput { pixel_values: pv.pixel_values, grid_thw: pv.image_grid_thw },
                    pv.image_index,
                )?);
                computed_embeddings.push((pv.image_index, o.clone()));
                o
            };
            ensure!(
                out.len() == pv.full_splice_len * H,
                "inkling2_loop splice: ViT output rows {} != full_splice_len {}", out.len() / H, pv.full_splice_len
            );
            ensure!(
                pv.splice_start + pv.splice_len <= input_ids.len(),
                "inkling2_loop splice: range [{}, {}) out of bounds for {} rows",
                pv.splice_start, pv.splice_start + pv.splice_len, input_ids.len()
            );
            if !vit_outs.iter().any(|(i, _)| *i == pv.image_index) {
                vit_outs.push((pv.image_index, out));
            }
        }
        let chunk = kv::effective_chunk().max(1);
        let mut pos = start_pos;
        let mut last = None;
        for piece in input_ids.chunks(chunk) {
            let off = pos - start_pos;
            let mut rows: Vec<RowSplice<'_>> = Vec::new();
            for pv in pending_vits {
                let Some((row0, src, n)) = super::splice_clip(pv.splice_start, pv.splice_len, pv.embedding_row_offset, off, piece.len())
                else {
                    continue;
                };
                let Some((_, out)) = vit_outs.iter().find(|(i, _)| *i == pv.image_index) else { continue };
                rows.push(RowSplice {
                    row0,
                    rows: &out[src * H..(src + n) * H],
                    image: pv.image_index,
                    span_start: start_pos + pv.splice_start - pv.embedding_row_offset,
                    span_len: pv.full_splice_len,
                    chunk: pos,
                });
            }
            last = Some(prefill_chunk_inkling2_splice(weights, piece, session, gpu, gc, pos, ChunkExtra::default(), &rows)?);
            pos += piece.len();
        }
        last.ok_or_else(|| anyhow!("inkling2_loop: prefill produced no chunk"))
    }

    /// Overwrite the chunk's normed embedding rows (`ps.h()`) with the image rows; with `LAIATH_VIT_DUMP_DIR`
    /// set, write the pre/post rows of `[span_start - 1, span_start + span_len + 1)` that lie in this chunk
    /// (`splice-<k>-c<j>.pre.npy`, `.post.npy`, `.json`; `j` = absolute chunk start position; RT-33).
    ///
    /// # Safety
    /// `ps.h()` must hold the chunk's `m` normed rows.
    unsafe fn apply_splice(ps: &PrefillScratch, m: usize, start_pos: usize, splice: &[RowSplice<'_>]) -> Result<()> {
        ck(laiath_kernels::gpu::laiath_gpu_sync(), "splice sync")?;
        let dump = laiath_diag::diag_env!("LAIATH_VIT_DUMP_DIR").ok().filter(|d| !d.is_empty());
        for sp in splice {
            ensure!(sp.rows.len() % H == 0, "inkling2_loop splice: {} floats is not whole rows of {H}", sp.rows.len());
            let n = sp.rows.len() / H;
            ensure!(sp.row0 + n <= m, "inkling2_loop splice: rows [{}, {}) exceed the chunk of {m} rows", sp.row0, sp.row0 + n);
            // Dump window in chunk-relative rows.
            let win = dump.as_ref().and_then(|_| {
                let lo = sp.span_start.saturating_sub(1).max(start_pos);
                let hi = (sp.span_start + sp.span_len + 1).min(start_pos + m);
                (lo < hi).then_some((lo, hi))
            });
            let read = |lo: usize, hi: usize| -> Result<Vec<f32>> {
                let mut v = vec![0f32; (hi - lo) * H];
                let src = ps.h().add((lo - start_pos) * H);
                ck(laiath_kernels::gpu::laiath_gpu_memcpy_d2h(v.as_mut_ptr() as *mut u8, src as *const u8, (v.len() * 4) as i64), "splice dump d2h")?;
                Ok(v)
            };
            let pre = match win {
                Some((lo, hi)) => Some(read(lo, hi)?),
                None => None,
            };
            ck(
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d(ps.h().add(sp.row0 * H) as *mut u8, sp.rows.as_ptr() as *const u8, (sp.rows.len() * 4) as i64),
                "splice h2d",
            )?;
            if let (Some(dir), Some((lo, hi)), Some(pre)) = (dump.as_ref(), win, pre) {
                let post = read(lo, hi)?;
                let dir = std::path::Path::new(dir);
                std::fs::create_dir_all(dir).map_err(|e| anyhow!("inkling2_loop splice dump dir {dir:?}: {e}"))?;
                let stem = super::splice_dump_stem(sp.image, sp.chunk);
                crate::model::utils::save_npy(&dir.join(format!("{stem}.pre.npy")), &pre, &[hi - lo, H]);
                crate::model::utils::save_npy(&dir.join(format!("{stem}.post.npy")), &post, &[hi - lo, H]);
                let json = format!("{{\"s\": {}, \"n\": {}, \"chunk\": {}, \"row0\": {lo}, \"rows\": {}}}\n", sp.span_start, sp.span_len, sp.chunk, hi - lo);
                std::fs::write(dir.join(format!("{stem}.json")), json).map_err(|e| anyhow!("inkling2_loop splice dump json: {e}"))?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn chunk_body(
        weights: &ModelWeights, cfg: &Inkling2Config, ids: &[u32], start_pos: usize, st: &Inkling2State, kvv: &KvView, sc: &DecodeScratch,
        ps: &mut PrefillScratch, gpu: &GpuDevice, ex: &mut ChunkExtra<'_>, splice: &[RowSplice<'_>],
    ) -> Result<Vec<f32>> {
        ensure!(cfg.gate_rank <= MAX_RANK, "inkling2_loop prefill: gate rank {} > {MAX_RANK}", cfg.gate_rank);
        let m = ids.len();
        ensure!(m >= 1 && m <= ps.cap, "inkling2_loop prefill: rows {m} outside 1..={}", ps.cap);
        let g = weights.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop: weights carry no inkling2 globals"))?;
        let pool = g.pool.get().ok_or_else(|| anyhow!("inkling2_loop: expert pool not initialised"))?;
        let apps = forward::build_apps(cfg)?;
        if start_pos == 0 {
            kvv.reset_conv()?;
        }
        let hidden = embed_lookup(&weights.token_embd_cpu, tensor_dtype(&weights.gguf, "token_embd.weight"), ids, H)?;
        ensure!(hidden.len() == m * H, "inkling2_loop: embedding rows {} != {}", hidden.len(), m * H);
        ps.cur = 0;
        ps.nb = 0;
        ps.n_pre = 0;
        ps.ksplit = ex.verify;
        ensure!(
            ex.hist.is_none() || m <= kv::CONV_HIST_MAX_ROWS,
            "inkling2_loop prefill: conv history for {m} rows exceeds {}", kv::CONV_HIST_MAX_ROWS
        );
        let hist = ex.hist;
        let sync0 = ps.sync;
        let waves0 = pool.lock().map_err(|_| anyhow!("inkling2_loop: expert pool lock poisoned"))?.stats().waves;
        ps.hs[0].copy_from_host(&hidden).map_err(|e| anyhow!("inkling2_loop prefill embedding upload: {e:?}"))?;
        // One tau per token row (`log_tau` of its absolute position); global apps use it on q and rel.
        let taus: Vec<f32> = (0..m).map(|t| attention::log_tau(start_pos + t, cfg.log_scale_alpha, cfg.log_scale_floor)).collect();
        ps.tau.copy_from_host(&taus).map_err(|e| anyhow!("inkling2_loop prefill tau upload: {e:?}"))?;
        let eps = cfg.rms_eps;
        let last = (m - 1) * H;
        let want_head = ex.taps.is_some() || ex.all_logits.is_some() || ex.head_in.is_some();
        if want_head && ps.stage.is_none() {
            ps.stage = Some(alloc_buf::<f32>(gpu, 4 * ps.cap * H, "prefill tap stage")?);
        }
        // Slot s of the chunk's m rows at `stage + s * m * H` (device `[4][m][H]`); null when no head extra is wanted.
        let stage: *mut f32 = ps.stage.as_ref().map_or(null_mut(), |b| b.as_mut_ptr());
        let logits = unsafe {
            rms_rows(ps.hs[0].as_ptr(), g.token_embd_norm.as_ptr(), ps.h_other(), m, H, eps)?;
            ps.cur = 1;
            // HF scatters image rows after `Inkling2NormedEmbedding`: overwrite the normed rows in `ps.h()`.
            if !splice.is_empty() {
                apply_splice(ps, m, start_pos, splice)?;
            }
            let mut n_prev = 0usize;
            let mut normed_ready = false;
            for (ai, app) in apps.iter().enumerate() {
                let tail_next = apps.get(ai + 1).is_some_and(|nx| !(nx.phys as usize == cfg.loop_start && nx.pass >= 2));
                if app.phys as usize == cfg.loop_start {
                    if app.pass == 1 {
                        copy_f32(ps.p(ps.o.pre), ps.h(), m * H)?;
                        ps.n_pre = ps.nb;
                    } else {
                        n_prev = ps.nb.checked_sub(ps.n_pre + 1).ok_or_else(|| anyhow!("inkling2_loop: loop restart with no block states"))?;
                        ensure!(n_prev < MAX_STATES - 1, "inkling2_loop: too many previous block states {n_prev}");
                        // C-NCACHE: `prev` holds the normalised previous-pass states (read only by the message mix).
                        #[allow(unused_mut)]
                        let mut refd = false;
                        #[cfg(test)]
                        if ref_glue() {
                            for i in 0..n_prev {
                                copy_f32(ps.prev(i), ps.blk(ps.n_pre + 1 + i), m * H)?;
                            }
                            copy_f32(ps.prev(n_prev), ps.h(), m * H)?;
                            refd = true;
                        }
                        if !refd {
                            let ones = ps.p(ps.o.ones) as *const f32;
                            for i in 0..n_prev {
                                rms_rows(ps.blk(ps.n_pre + 1 + i), ones, ps.prev(i), m, H, MIX_EPS)?;
                            }
                            rms_rows(ps.h(), ones, ps.prev(n_prev), m, H, MIX_EPS)?;
                        }
                        copy_f32(ps.h(), ps.p(ps.o.pre), m * H)?;
                        ps.nb = ps.n_pre;
                    }
                }
                // C-TAP: the layer INPUT hidden of application id `ai` (`ps.h()` here, before the layer runs).
                if let (Some((tp, row0)), Some(slot)) = (ex.taps, tap_slot(ai)) {
                    ensure!(row0 + m <= tp.rows, "inkling2_loop taps: rows {row0}+{m} exceed buffer {}", tp.rows);
                    // Rows of `ps.h()` are contiguous (stride H): one copy into stage slot `slot`; the
                    // `[4][m][H] -> [m][4][H]` transpose into `taps` runs once after the head.
                    ck(laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(stage.add(slot * m * H) as *mut u8, ps.h() as *const u8, (m * H * 4) as i64), "tap stage copy")?;
                }
                normed_ready = layer_step_rows(weights, cfg, st, kvv, ps, app, start_pos, m, n_prev, pool, gpu, normed_ready, tail_next, hist)?;
            }
            if ex.taps.is_none() && ex.all_logits.is_none() && ex.head_in.is_none() {
                // Output mix, norm and LM head on the LAST row only (unchanged no-draft path).
                let mut states = [null::<f32>(); MAX_STATES];
                for (i, s) in states.iter_mut().enumerate().take(ps.nb) {
                    *s = ps.blk(i).add(last);
                }
                states[ps.nb] = ps.h().add(last);
                head_row(weights, cfg, sc, &states[..ps.nb + 1], g.output_res_query.as_ptr())?
            } else {
                // Multi-row head, batched over the m rows (WP-PERROW-HEAD): mix + norm once for all rows into
                // stage slot 3 (tap 48 / head input), LM head per row for rows >= `from`.
                let nb = ps.nb;
                let mut states = [null::<f32>(); MAX_STATES];
                for (i, s) in states.iter_mut().enumerate().take(nb) {
                    *s = ps.blk(i);
                }
                states[nb] = ps.h();
                let fin = stage.add(3 * m * H);
                let from = if ex.all_logits.is_some() { 0 } else { m - 1 };
                let rb = ps.rb();
                head_mix_rows(weights, eps, &rb, m, &states[..nb + 1], ps.widx_ns(nb + 1), g.output_res_query.as_ptr(), fin)?;
                let out = head_logits_rows(weights, cfg, sc, m, fin, from)?;
                if let Some((tp, row0)) = ex.taps {
                    ck(laiath_kernels::elementwise::laiath_transpose_htd_to_thd_f32(stage, tp.ptr(row0, 0), 4, m as i32, H as i32), "tap stage transpose")?;
                }
                if let Some(hi) = ex.head_in.as_deref_mut() {
                    let mut v = vec![0f32; m * H];
                    let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2h(v.as_mut_ptr() as *mut u8, fin as *const u8, (m * H * 4) as i64);
                    ensure!(rc == 0, "inkling2_loop head input D2H rc={rc}");
                    *hi = v;
                }
                let rows = out.len() / (m - from);
                let last_row = out[(m - 1 - from) * rows..].to_vec();
                if let Some(al) = ex.all_logits.as_deref_mut() {
                    *al = out;
                }
                last_row
            }
        };
        let waves1 = pool.lock().map_err(|_| anyhow!("inkling2_loop: expert pool lock poisoned"))?.stats().waves;
        ps.chunk_log.push((SyncCount { d2h: ps.sync.d2h - sync0.d2h, h2d: ps.sync.h2d - sync0.h2d }, waves1 - waves0));
        Ok(logits)
    }

    /// One layer application over `m` rows (mutates `ps.cur`, `ps.nb`); mirrors `driver::layer_step`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn layer_step_rows(
        weights: &ModelWeights, cfg: &Inkling2Config, st: &Inkling2State, kvv: &KvView, ps: &mut PrefillScratch, app: &App, start_pos: usize, m: usize,
        n_prev: usize, pool: &std::sync::Mutex<crate::model::inkling2_slot_pool::Inkling2SlotPool>, gpu: &GpuDevice,
        normed_ready_in: bool, tail_next: bool, hist: Option<*mut f32>,
    ) -> Result<bool> {
        // C-TAIL: `normed_ready` = slot `nb` already holds rms(hp) from the previous layer end (never in the HEAD path).
        let normed_ready = normed_ready_in && !ref_glue();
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
        let (cap, bh, n) = (ps.cap, ps.cap * H, m * H);
        let rb = ps.rb();
        let hp = ps.h();
        let rank = cfg.gate_rank;
        let msg = ps.o.msg;

        // Messages of this loop layer: mix over the previous pass' [blocks.., hidden] with `msg_query`.
        let mut msgs3 = None;
        if gated {
            let c = ctrl.unwrap();
            let mq = c.msg_query.as_ptr();
            let qs: [*const f32; 4] = std::array::from_fn(|j| unsafe { mq.add(j * H) });
            let outs: [*mut f32; 4] = std::array::from_fn(|j| ps.p(msg + j * bh));
            #[allow(unused_mut)]
            let mut refd = false;
            #[cfg(test)]
            if ref_glue() {
                let mut srcs = [null::<f32>(); MAX_STATES];
                for (i, s) in srcs.iter_mut().enumerate().take(n_prev + 1) {
                    *s = ps.prev(i);
                }
                unsafe { mix_rows_ref(&rb, m, &srcs[..n_prev + 1], &qs, &outs)? };
                refd = true;
            }
            if !refd {
                // `prev` slots are already normalised (restart); slot stride cap * H like `normed`.
                unsafe { mix_rows(&rb, m, ps.prev(0), n_prev + 1, None, ps.widx_ns(n_prev + 1), &qs, &outs)? };
            }
            msgs3 = Some((
                [ps.p(msg) as *const f32, ps.p(msg + bh) as *const f32, ps.p(msg + 2 * bh) as *const f32],
                [gate_p(&c.q, rank), gate_p(&c.k, rank), gate_p(&c.v, rank)],
            ));
        }

        // Attention input rows. C-NCACHE: `normed` slots 0..nb hold the normalised block states, slot nb is
        // normalised from `hp` inside the mix.
        let ns = ps.nb + 1;
        let rows_out: [*mut f32; 3] = std::array::from_fn(|j| ps.p(ps.o.rows + j * bh));
        let rowp: [*const f32; 3] = unsafe {
            if app.global {
                let aq = i2.attn_res_query.as_ref().ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no attn_res_query"))?.as_ptr();
                let norms = |v: &Option<laiath_kernels::gpu::DeviceView<f32>>, what: &str| -> Result<*const f32> {
                    v.as_ref().map(|d| d.as_ptr()).ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no {what}"))
                };
                let inp = [norms(&i2.attn_q_inp_norm, "attn_q_inp_norm")?, norms(&i2.attn_k_inp_norm, "attn_k_inp_norm")?, norms(&i2.attn_v_inp_norm, "attn_v_inp_norm")?];
                #[allow(unused_mut)]
                let mut refd = false;
                #[cfg(test)]
                if ref_glue() {
                    let mut states = [null::<f32>(); MAX_STATES];
                    for (i, s) in states.iter_mut().enumerate().take(ps.nb) {
                        *s = ps.blk(i);
                    }
                    states[ps.nb] = hp;
                    global_rows_m_ref(&rb, m, &states[..ns], [aq, aq.add(H), aq.add(2 * H)], msgs3, inp, eps, rows_out)?;
                    refd = true;
                }
                if !refd {
                    let fresh = if normed_ready {
                        #[cfg(test)]
                        GLUE_MIX_SKIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        None
                    } else {
                        Some(hp as *const f32)
                    };
                    global_rows_m(&rb, m, rb.normed, ns, fresh, ps.widx_ns(ns), [aq, aq.add(H), aq.add(2 * H)], msgs3, inp, eps, rows_out)?;
                }
                [rows_out[0], rows_out[1], rows_out[2]]
            } else {
                let x0: *const f32 = match i2.attn_res_query.as_ref() {
                    Some(aq) => {
                        #[allow(unused_mut)]
                        let mut refd = false;
                        #[cfg(test)]
                        if ref_glue() {
                            let mut states = [null::<f32>(); MAX_STATES];
                            for (i, s) in states.iter_mut().enumerate().take(ps.nb) {
                                *s = ps.blk(i);
                            }
                            states[ps.nb] = hp;
                            mix_rows_ref(&rb, m, &states[..ns], &[aq.as_ptr()], &[rb.mixout])?;
                            refd = true;
                        }
                        if !refd {
                            let fresh = if normed_ready {
                                #[cfg(test)]
                                GLUE_MIX_SKIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                None
                            } else {
                                Some(hp as *const f32)
                            };
                            mix_rows(&rb, m, rb.normed, ns, fresh, ps.widx_ns(ns), &[aq.as_ptr()], &[rb.mixout])?;
                        }
                        rb.mixout
                    }
                    None => hp,
                };
                sliding_rows_m(&rb, m, x0, msgs3, lw.attn_norm.as_ptr(), eps, rows_out)?
            }
        };
        let (row_q, row_k, row_v) = (rowp[0], rowp[1], rowp[2]);

        // Attention over the chunk.
        let (q, kraw, vraw, kc, vc, vn, taps) = (ps.p(ps.o.q), ps.p(ps.o.kraw), ps.p(ps.o.vraw), ps.p(ps.o.kc), ps.p(ps.o.vc), ps.p(ps.o.vn), ps.p(ps.o.taps));
        let (rel, sink, og, gl, gated_o, aout, a) = (ps.p(ps.o.rel), ps.p(ps.o.sink), ps.p(ps.o.o), ps.p(ps.o.gl), ps.p(ps.o.gated), ps.p(ps.o.aout), ps.p(ps.o.a));
        let (qbf, obf) = (ps.bf.as_mut_ptr(), unsafe { ps.bf.as_mut_ptr().add(cap * NQ) });
        let tau: *const f32 = if app.global { ps.tau.as_ptr() } else { null() };
        let ones = ps.p(ps.o.ones) as *const f32;
        let cs = kvv.conv_layer_ptr(slot);
        ensure!(slot < kv::N_SLOTS, "inkling2_loop: application slot {slot} >= {}", kv::N_SLOTS);
        // This application's verify-history base (`ChunkExtra::hist`); channel offsets as for `cs`.
        let hs: Option<*mut f32> = hist.map(|h| unsafe { h.add(slot * kv::CONV_HIST_ROWS * kv::CONV_STRIDE) });
        let hoff = |off: usize| hs.map(|h| unsafe { h.add(off) });
        unsafe {
            ck(proj_q8(fa.attn_q_dtype, &fa.attn_q, &fa.attn_q_soa, row_q, q, m as i32, NQ as i32, H as i32, gpu), "attn_q")?;
            ck(proj_q8(fa.attn_k_dtype, &fa.attn_k, &fa.attn_k_soa, row_k, kraw, m as i32, NKV as i32, H as i32, gpu), "attn_k")?;
            ck(proj_q8(fa.attn_v_dtype, &fa.attn_v, &fa.attn_v_soa, row_v, vraw, m as i32, NKV as i32, H as i32, gpu), "attn_v")?;
            let proj = |v: &Option<laiath_kernels::gpu::DeviceView<f32>>, what: &str| -> Result<Option<*const f32>> {
                if !app.global {
                    return Ok(None);
                }
                v.as_ref().map(|d| Some(d.as_ptr())).ok_or_else(|| anyhow!("inkling2_loop: global layer {phys} has no {what}"))
            };
            conv_kv_rows(m, kraw, i2.attn_k_conv.as_ptr(), proj(&i2.attn_k_conv_proj, "attn_k_conv_proj")?, row_k, taps, cs.add(kv::CONV_OFF_K), kc, rb.ksplit, hoff(kv::CONV_OFF_K))?;
            conv_kv_rows(m, vraw, i2.attn_v_conv.as_ptr(), proj(&i2.attn_v_conv_proj, "attn_v_conv_proj")?, row_v, taps, cs.add(kv::CONV_OFF_V), vc, rb.ksplit, hoff(kv::CONV_OFF_V))?;
            // S4 perf r4 F4: the q clip writes bf16 straight into `qbf` (bitwise equal to clip + `laiath_f32_to_bf16`,
            // ULT test_inkling2_r4_l2clip_bf16out_bitwise); the f32 q has no reader after the bf16 cast.
            // The reference run keeps clip_qk_rows + the cast below (HEAD).
            let ref_q = ref_glue();
            if ref_q {
                clip_qk_rows(m, q, kc, i2.attn_q_clip.as_ptr(), tau, cfg.qk_clip)?;
            } else {
                ck(
                    ew::laiath_inkling2_l2clip_scale_f32_bf16out(
                        q, qbf, i2.attn_q_clip.as_ptr(), tau, cfg.qk_clip, m as i32, N_Q_HEADS as i32, attention::HEAD_DIM as i32,
                    ),
                    "q clip bf16",
                )?;
                ck(ew::laiath_inkling2_l2clip_scale_f32(kc, kc, null(), null(), cfg.qk_clip, m as i32, N_KV_HEADS as i32, attention::HEAD_DIM as i32), "k clip")?;
            }
            rms_rows(vc, ones, vn, m * N_KV_HEADS, attention::HEAD_DIM, eps)?;
            let nblk = kvv.n_blocks;
            kv_write_rows(kvv.k_pool(slot).as_mut_ptr(), kvv.table(slot).as_ptr(), nblk, start_pos, m, kc)?;
            kv_write_rows(kvv.v_pool(slot).as_mut_ptr(), kvv.table(slot).as_ptr(), nblk, start_pos, m, vn)?;
            // rel_states from the q-side row, then its own clip (+ per-token tau on global).
            ck(proj_q8(i2.attn_rel_dtype, &i2.attn_rel, &i2.attn_rel_soa, row_q, rel, m as i32, REL_N as i32, H as i32, gpu), "attn_rel")?;
            ck(
                ew::laiath_inkling2_l2clip_scale_f32(
                    rel, rel, i2.attn_rel_clip.as_ptr(), tau, cfg.relative_clip, m as i32, N_Q_HEADS as i32, attention::REL_DIM as i32,
                ),
                "rel clip",
            )?;
            ck(matvec_rows(i2.attn_sink_proj.as_ptr(), row_q, sink, m, N_Q_HEADS, H, rb.ksplit), "sink")?;
            if ref_q {
                ck(ew::laiath_f32_to_bf16(q, qbf, (m * NQ) as i32), "q to bf16")?;
            }
            let pool_blocks = kvv.pool_blocks(slot) as i32;
            let call = SdpCall {
                q: qbf,
                o: obf,
                norm_alpha: ones,
                kv_pool_k: kvv.k_pool(slot).as_ptr(),
                kv_pool_v: kvv.v_pool(slot).as_ptr(),
                block_table: kvv.table(slot).as_ptr(),
                n_blocks_per_session: nblk as i32,
                total_pool_blocks: pool_blocks,
                rel_states: rel,
                rel_proj: i2.attn_rel_bias.as_ptr(),
                rel_extent: attention::rel_extent(app.global, cfg.relative_extent) as i32,
                sink,
                window: if app.global { 0 } else { kv::WINDOW as i32 },
            };
            attention::sdp_paged(&call, start_pos, m, st.layout.swa_sub_chunk())?;
            let gw = fa.attn_gate.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no attn_gate"))?;
            ck(proj_q8(fa.attn_gate_dtype, gw, &fa.attn_gate_soa, row_q, gl, m as i32, NQ as i32, H as i32, gpu), "attn_gate")?;
            if ref_q {
                // HEAD: widen o to f32, then sigmoid(gl) * og in the `gate_apply_n` order.
                ck(ew0::laiath_esimd_bf16_to_f32_copy(obf, og, (m * NQ) as i32), "o to f32")?;
                crate::model::arch::inkling2_loop::driver::gate_apply_n(ps.p(ps.o.gs), gl, og, gated_o, m * NQ)?;
            } else {
                // S4 perf r4 F3: one launch reads o as bf16 (exact `<< 16` widen) and applies sigmoid(gl) * o, bitwise
                // equal to bf16_to_f32_copy + `laiath_esimd_sigmoid_mul` (ULT test_inkling2_r4_sigmoid_mul_bf16in_bitwise);
                // `og` is not written.
                ck(ew0::laiath_esimd_sigmoid_mul_bf16in(gl, obf, gated_o, (m * NQ) as i32), "attn gate")?;
            }
            ck(proj_q8(fa.attn_output_dtype, &fa.attn_output, &fa.attn_output_soa, gated_o, aout, m as i32, H as i32, NQ as i32, gpu), "attn_output")?;
            forward::short_conv_hist(aout, i2.attn_post_conv.as_ptr(), null(), cs.add(kv::CONV_OFF_ATTN_POST), a, m as i32, H as i32, 1, hoff(kv::CONV_OFF_ATTN_POST))?;
        }

        // Boundary: the layer INPUT joins the block states and the residual is the attention output only.
        let ref_path = ref_glue();
        let mut fresh_ffn: Option<*const f32> = None;
        let res: *const f32 = if boundary {
            ensure!(ps.nb < MAX_BLOCKS, "inkling2_loop: block states overflow");
            unsafe {
                copy_f32(ps.blk(ps.nb), hp, n)?;
                if !ref_path {
                    // C-NCACHE: cache rms(blk(nb)). Rewrites the slot an attention mix already wrote from the
                    // same `hp` (bit-identical); a sliding layer with no `attn_res_query` runs no such mix (RT-114).
                    rms_rows(hp, ones, ps.normed(ps.nb), m, H, MIX_EPS)?;
                }
            }
            ps.nb += 1;
            fresh_ffn = Some(a as *const f32);
            a
        } else {
            #[allow(unused_mut)]
            let mut r_ref: Option<*const f32> = None;
            #[cfg(test)]
            if ref_path {
                let r = ps.p(ps.o.res);
                unsafe { residual_add_n(hp, a, r, n)? };
                r_ref = Some(r as *const f32);
            }
            match r_ref {
                Some(r) => r,
                None => {
                    // C-FUSE: hp += a in place and normed(nb) = rms(hp); `hp` is read afterwards only as `res`.
                    unsafe { ck(ew::laiath_esimd_fused_add_rms_norm_f32(hp, a, ones, ps.normed(ps.nb), m as i32, H as i32, MIX_EPS), "fused add rms")? };
                    hp as *const f32
                }
            }
        };

        // MLP input: mix over blocks + residual, ffn gate on loop passes >= 2, ffn_norm, MoE, post conv.
        let nst2 = ps.nb + 1;
        let (x, nm, rl, moe_out, cv) = (ps.p(ps.o.x), ps.p(ps.o.nm), ps.p(ps.o.rl), ps.p(ps.o.moe_out), ps.p(ps.o.cv));
        let ffn_norm = lw.ffn_norm.as_ref().ok_or_else(|| anyhow!("inkling2_loop: layer {phys} has no ffn_norm"))?;
        let h_next = ps.h_other();
        unsafe {
            #[allow(unused_mut)]
            let mut refd = false;
            #[cfg(test)]
            if ref_path {
                let mut st2 = [null::<f32>(); MAX_STATES];
                for (i, s) in st2.iter_mut().enumerate().take(ps.nb) {
                    *s = ps.blk(i);
                }
                st2[ps.nb] = res;
                mix_rows_ref(&rb, m, &st2[..nst2], &[i2.ffn_res_query.as_ptr()], &[x])?;
                refd = true;
            }
            if !refd {
                mix_rows(&rb, m, rb.normed, nst2, fresh_ffn, ps.widx_ns(nst2), &[i2.ffn_res_query.as_ptr()], &[x])?;
            }
            let mlp_in: *const f32 = if gated {
                let c = ctrl.unwrap();
                message_gate_rows(&rb, m, x, ps.p(msg + 3 * bh), &gate_p(&c.ffn, rank), ps.p(ps.o.x2), eps)?;
                ps.p(ps.o.x2)
            } else {
                x
            };
            rms_rows(mlp_in, ffn_norm.as_ptr(), nm, m, H, eps)?;
            ck(matvec_rows(lw.moe.gate_inp.as_ptr(), nm, rl, m, moe::N_EXPERT, H, rb.ksplit), "router")?;
            let eb = lw.moe.exp_probs_b.as_ref().map(|d| d.as_ptr()).unwrap_or(null());
            moe::call_with_pool(phys, nm, rl, eb, m, null(), moe_out, null_mut(), &mut ps.moe, pool, &mut ps.sync)?;
            forward::short_conv_hist(moe_out, i2.ffn_post_conv.as_ptr(), null(), cs.add(kv::CONV_OFF_FFN_POST), cv, m as i32, H as i32, 1, hoff(kv::CONV_OFF_FFN_POST))?;
            if !ref_path && !boundary && tail_next {
                // C-TAIL: hp = res + cv in place and normed(nb) = rms(hp) for the next application's mix.
                // The f32 in-place entry (never `_bf16out`): bit-identical to residual_add_n + the mix rms.
                ensure!(res == hp as *const f32, "inkling2_loop: tail fuse needs res == h");
                ck(ew::laiath_esimd_fused_add_rms_norm_f32(hp, cv, ones, ps.normed(ps.nb), m as i32, H as i32, MIX_EPS), "tail fused add rms")?;
                #[cfg(test)]
                GLUE_TAIL_FUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(true);
            }
            #[cfg(test)]
            GLUE_TAIL_ADD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            residual_add_n(res, cv, h_next, n)?;
        }
        ps.cur = 1 - ps.cur;
        Ok(false)
    }

    /// C-TAIL path counters (test only): layer ends fused / plain, and mix sites that skipped the rms.
    #[cfg(test)]
    pub(crate) static GLUE_TAIL_FUSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(test)]
    pub(crate) static GLUE_TAIL_ADD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(test)]
    pub(crate) static GLUE_MIX_SKIP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    // `GateP` is used by the row helpers' signatures only; keep the import honest.
    #[allow(dead_code)]
    fn _gate_p_type(_: GateP) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_q_len_guard() {
        // Boundary: exactly the chunk is accepted, one more row is refused.
        assert!(check_prefill_q_len(512, 512).is_ok());
        assert!(check_prefill_q_len(1, 512).is_ok());
        let e = check_prefill_q_len(513, 512).unwrap_err().to_string();
        assert_eq!(e, "inkling2_loop: prefill q_len 513 exceeds chunk 512");
        assert!(e.starts_with("inkling2_loop:"), "{e}");
        assert!(!e.contains("slot ids exceed"), "{e}");
        // Positive control: the guard tracks the chunk (a chunk of 513 admits 513 rows), so a constant
        // `Err` or `Ok` would fail one of these.
        assert!(check_prefill_q_len(513, 513).is_ok());
        assert!(check_prefill_q_len(513, 512).is_err());
        assert!(check_prefill_q_len(1025, 1024).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_dump_stem_unique_per_chunk_start() {
        // Two chunk calls inside one effective-chunk window (512) must not share a stem.
        assert_ne!(splice_dump_stem(0, 0), splice_dump_stem(0, 64));
        assert_eq!(splice_dump_stem(0, 64), "splice-0-c64");
        // Different images at the same start differ too.
        assert_ne!(splice_dump_stem(0, 64), splice_dump_stem(1, 64));
        // Positive control: the same image and start give the same stem.
        assert_eq!(splice_dump_stem(2, 64), splice_dump_stem(2, 64));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_clip() {
        // (piece_start, piece_len, row_off, chunk_start, chunk_len) -> (chunk_row0, vit_row_start, n)
        let table: [((usize, usize, usize, usize, usize), Option<(usize, usize, usize)>); 7] = [
            // span wholly inside the chunk
            ((10, 10, 0, 0, 30), Some((10, 0, 10))),
            // span starts in an earlier chunk, ends inside this one
            ((5, 20, 0, 10, 20), Some((0, 5, 15))),
            // span starts inside the chunk, runs past its end
            ((15, 20, 0, 0, 20), Some((15, 0, 5))),
            // span covers the whole chunk (starts before, ends after)
            ((0, 100, 0, 32, 16), Some((0, 32, 16))),
            // piece with a nonzero source row offset (a later piece of the same image)
            ((40, 8, 24, 36, 8), Some((4, 24, 4))),
            // disjoint on either side, and touching edges
            ((0, 10, 0, 20, 10), None),
            ((10, 10, 0, 0, 10), None),
        ];
        for ((ps, pl, ro, cs, cl), want) in table {
            assert_eq!(super::splice_clip(ps, pl, ro, cs, cl), want, "piece [{ps}+{pl}) row_off {ro} vs chunk [{cs}+{cl})");
        }
        // Positive control: the rows a clip names are exactly the ones inside both ranges, so a shifted
        // chunk start changes the answer.
        assert_ne!(super::splice_clip(10, 10, 0, 0, 30), super::splice_clip(10, 10, 0, 5, 30));
        assert_eq!(super::splice_clip(10, 10, 0, 5, 30), Some((5, 0, 10)));
    }

    #[cfg(feature = "sycl")]
    mod device {
        use super::super::*;
        use super::super::device::proj_q8;
        use crate::model::arch::inkling2_loop::driver::decode_step_inkling2;
        use crate::model::arch::inkling2_loop::kv;
        use crate::model::arch::inkling2_loop::weights::init_inkling2_pool;
        use crate::model::forward_result::DecodeOpts;
        use crate::model::gguf::GgufFile;
        use crate::model::inkling2_slot_pool::ResidentKnob;
        use crate::model::session_cache::GpuSessionCache;
        use crate::model::weights::ModelWeights;
        use laiath_kernels::gpu::GpuDevice;

        /// Real Inkling-2-Mini GGUF: `INKLING2_GGUF` env override, else the file under the model
        /// root `$LAIATH_MODEL_DIR`.
        fn gguf_path() -> std::path::PathBuf {
            std::env::var_os("INKLING2_GGUF").map(std::path::PathBuf::from).unwrap_or_else(|| {
                laiath_test_meta::model_path("Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf")
            })
        }
        const MAX_CTX: usize = 2048;

        /// Expert budget for the real-GGUF tests: `Auto` when the TTM limit is readable (Linux), else
        /// the forced 2 GiB budget. `Auto` refuses an unknown limit by design (RA-3,
        /// `inkling2_slot_pool::guard`), and a box without `/sys/module/ttm` (Windows UMA CI) has none.
        fn default_knob() -> ResidentKnob {
            if crate::model::expert_tiers::read_ttm_limit_bytes().is_some() {
                ResidentKnob::Auto
            } else {
                ResidentKnob::Gib(2.0)
            }
        }

        fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
        }

        fn argmax(v: &[f32]) -> usize {
            v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
        }

        fn new_session(w: &ModelWeights) -> crate::cache::Session {
            crate::cache::Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, MAX_CTX, w.config.gdn_geometry())
        }

        fn new_cache(w: &ModelWeights, s: &crate::cache::Session, gpu: &GpuDevice) -> GpuSessionCache {
            let c = GpuSessionCache::from_session_standalone(s, w, gpu).expect("gpu session cache");
            // N1: the per-session cache carries the 48-rank engine backing the forward reads.
            assert!(c.fa_backing.is_some(), "inkling2_loop standalone cache has no 48-rank backing");
            c
        }

        fn lcg(seed: &mut u64) -> u64 {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *seed >> 33
        }

        /// Random Q8_0 AoS bytes for `n * k` weights: per 32-weight block an f16 scale (about 0.008..0.016) and 32 i8.
        fn rand_q8_aos(n: usize, k: usize, seed: &mut u64) -> Vec<u8> {
            let mut out = Vec::with_capacity(n * k / 32 * 34);
            for _ in 0..n * k / 32 {
                let sc: u16 = 0x2000 + (lcg(seed) & 0x3ff) as u16;
                out.extend_from_slice(&sc.to_le_bytes());
                for _ in 0..32 {
                    out.push((lcg(seed) & 0xff) as u8);
                }
            }
            out
        }

        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn q8_prefill_route_matches_loop() {
            let gpu = match GpuDevice::init() {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("SKIP: no sycl device: {e:?}");
                    return;
                }
            };
            let mut seed = 0x0ddc_0ffe_e123_4567u64;
            // (n, k): q/gate 3072x2304, k/v 1024x2304, rel 384x2304, output 2304x3072.
            let shapes = [(3072usize, 2304usize), (1024, 2304), (384, 2304), (2304, 3072)];
            for &(n, k) in &shapes {
                let aos = rand_q8_aos(n, k, &mut seed);
                let mut arena = laiath_kernels::gpu::DeviceArena::new(&gpu, aos.len() + 4096).expect("aos arena");
                let packed = arena.alloc::<u8>(aos.len()).expect("aos alloc");
                packed.copy_from_host(&aos).expect("aos upload");
                let (pair, _soa_arena) = crate::model::weights::soa_convert_one(&packed, 8, &gpu).expect("soa convert");
                let soa = Some(pair);

                let m_big = 512usize;
                let m_tail = 259usize;
                let input: Vec<f32> = (0..m_big * k).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let inp = gpu.alloc::<f32>(m_big * k).expect("input");
                inp.copy_from_host(&input).expect("input upload");

                let run = |f: &dyn Fn(i32, *mut f32) -> i32, m: usize| -> Vec<f32> {
                    let out = gpu.alloc::<f32>(m * n).expect("output");
                    let rc = f(m as i32, out.as_mut_ptr());
                    assert_eq!(rc, 0, "rc {rc} for {n}x{k} m={m}");
                    let mut h = vec![0f32; m * n];
                    out.copy_to_host(&mut h).expect("download");
                    h
                };
                let grain = |m: i32, o: *mut f32| unsafe { proj_q8(8, &packed, &soa, inp.as_ptr(), o, m, n as i32, k as i32, &gpu) };
                let aos_loop = |m: i32, o: *mut f32| unsafe {
                    crate::model::utils::quant_matvec_batched(8, packed.as_ptr(), &None, inp.as_ptr(), o, m, n as i32, k as i32)
                };

                for &m in &[m_big, m_tail] {
                    let g1 = run(&grain, m);
                    let g2 = run(&grain, m);
                    assert!(g1.iter().zip(&g2).all(|(a, b)| a.to_bits() == b.to_bits()), "proj_q8 not bit-identical across calls {n}x{k} m={m}");
                    let r = run(&aos_loop, m);
                    let mut maxdiff = 0f32;
                    let mut over = 0usize;
                    for (a, b) in g1.iter().zip(&r) {
                        let d = (a - b).abs();
                        maxdiff = maxdiff.max(d);
                        if d > 0.05 && d > 0.05 * b.abs() {
                            over += 1;
                        }
                    }
                    let pct = 100.0 * over as f64 / g1.len() as f64;
                    println!("Q8ROUTE shape={n}x{k} m={m} maxdiff={maxdiff} over={pct:.4}");
                    assert!(maxdiff <= 1.0, "maxdiff {maxdiff} above 1.0 for {n}x{k} m={m}");
                    assert!(pct <= 3.0,"{pct}% of elements outside tolerance for {n}x{k} m={m}");
                    if m == m_tail {
                        let big = run(&grain, m_big);
                        assert!(
                            big[..m_tail * n].iter().zip(&g1).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "M=259 rows not bit-equal to rows 0..259 of M=512 for {n}x{k}"
                        );
                    }
                }

                // m = 1 control: the AoS path is kept, so the output equals the plain AoS call bit for bit.
                let c1 = run(&grain, 1);
                let c2 = run(&aos_loop, 1);
                assert!(c1.iter().zip(&c2).all(|(a, b)| a.to_bits() == b.to_bits()), "m=1 differs from the AoS path for {n}x{k}");
            }
        }

        /// U4 (WP-PERF-R9): the cached-normalisation mix (`mix_rows`, table from `ps.widx`) equals the HEAD
        /// `mix_rows_ref` bit for bit over ns 1..=5, m {1,13,290,512}, 1 and 3 queries, fresh last state or not.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn mix_cached_matches_ref() {
            use super::super::device::{widx_len, widx_off};
            use crate::model::arch::inkling2_loop::driver::{copy_f32, mix_rows, mix_rows_ref, rms_rows, H, MAX_STATES, MIX_EPS};
            let gpu = GpuDevice::init().expect("GPU init");
            let cap = 512usize;
            let ps = PrefillScratch::alloc(&gpu, cap).expect("prefill scratch");
            let rb = ps.rb();
            // Table bounds (RT-108).
            for k in 2..=MAX_STATES {
                assert!(widx_off(k, cap) + k * cap <= widx_len(cap), "table k={k} overruns the buffer");
            }
            assert_eq!(ps.widx.len(), widx_len(cap), "widx buffer length");
            let mut tab = vec![0i32; widx_len(cap)];
            ps.widx.copy_to_host(&mut tab).expect("widx d2h");
            let off5 = widx_off(MAX_STATES, cap);
            for t in 0..cap {
                for j in 0..MAX_STATES {
                    assert_eq!(tab[off5 + t * MAX_STATES + j], (j * cap + t) as i32, "k=5 table entry t={t} j={j}");
                }
            }
            println!("INK2-WIDX-OK k=2..5 len={}", widx_len(cap));

            let mut seed = 0x51a7_e5ee_d00d_1234u64;
            let mut rnd = |n: usize, scale: f32| -> Vec<f32> {
                (0..n).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * scale).collect()
            };
            let raw: Vec<_> = (0..MAX_STATES)
                .map(|_| {
                    let b = gpu.alloc::<f32>(cap * H).expect("raw state");
                    b.copy_from_host(&rnd(cap * H, 3.0)).expect("raw upload");
                    b
                })
                .collect();
            let qd = gpu.alloc::<f32>(3 * H).expect("queries");
            qd.copy_from_host(&rnd(3 * H, 1.0)).expect("q upload");
            let o_ref = gpu.alloc::<f32>(3 * cap * H).expect("out ref");
            let o_new = gpu.alloc::<f32>(3 * cap * H).expect("out new");
            let raw_p: Vec<*const f32> = raw.iter().map(|b| b.as_ptr()).collect();
            let qs_all: Vec<*const f32> = (0..3).map(|j| unsafe { qd.as_ptr().add(j * H) }).collect();
            let outs = |o: &laiath_kernels::gpu::DeviceBuffer<f32>, nq: usize| -> Vec<*mut f32> {
                (0..nq).map(|j| unsafe { o.as_mut_ptr().add(j * cap * H) }).collect()
            };
            let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let mut shapes = 0usize;
            let mut span = 0usize;
            let mut host_out = |o: &laiath_kernels::gpu::DeviceBuffer<f32>| -> Vec<f32> {
                gpu.sync();
                let mut h = vec![0f32; 3 * cap * H];
                o.copy_to_host(&mut h).expect("out d2h");
                h
            };
            for ns in 1..=MAX_STATES {
                for &m in &[1usize, 13, 290, 512] {
                    for &nq in &[1usize, 3] {
                        unsafe { mix_rows_ref(&rb, m, &raw_p[..ns], &qs_all[..nq], &outs(&o_ref, nq)).expect("mix_rows_ref") };
                        let href = host_out(&o_ref);
                        for fresh in [true, false] {
                            let norm_n = if fresh { ns - 1 } else { ns };
                            for i in 0..norm_n {
                                unsafe { rms_rows(raw_p[i], rb.ones, rb.normed.add(i * cap * H), m, H, MIX_EPS).expect("rms") };
                            }
                            let w = if ns >= 2 { ps.widx(ns) } else { std::ptr::null() };
                            let f = if fresh { Some(raw_p[ns - 1]) } else { None };
                            unsafe { mix_rows(&rb, m, rb.normed, ns, f, w, &qs_all[..nq], &outs(&o_new, nq)).expect("mix_rows") };
                            let hnew = host_out(&o_new);
                            let mut diff = 0usize;
                            for j in 0..nq {
                                let (a, b) = (j * cap * H, j * cap * H + m * H);
                                diff += bits(&href[a..b], &hnew[a..b]);
                            }
                            println!("INK2-MIX-DIFF ns={ns} m={m} nq={nq} fresh={} diff={diff}", fresh as u8);
                            assert_eq!(diff, 0, "mix differs at ns={ns} m={m} nq={nq} fresh={fresh}");
                            shapes += 1;
                            if m == cap && ns > 1 && !rb.ksplit {
                                span += 1;
                            }
                        }
                    }
                }
            }
            println!("INK2-MIX-SHAPES n={shapes}");
            assert_eq!(shapes, 80);
            println!("INK2-MIX-SPAN n={span}");
            assert!(span > 0, "no shape took the span route");

            // Blindness control (RT-113): ns 3, m 13, slot 0 left raw instead of normalised -> must differ.
            let (ns, m) = (3usize, 13usize);
            unsafe { mix_rows_ref(&rb, m, &raw_p[..ns], &qs_all[..1], &outs(&o_ref, 1)).expect("ctl ref") };
            let href = host_out(&o_ref);
            unsafe {
                copy_f32(rb.normed, raw_p[0], m * H).expect("raw slot 0");
                rms_rows(raw_p[1], rb.ones, rb.normed.add(cap * H), m, H, MIX_EPS).expect("rms");
                mix_rows(&rb, m, rb.normed, ns, Some(raw_p[2]), ps.widx(ns), &qs_all[..1], &outs(&o_new, 1)).expect("ctl new");
            }
            let hnew = host_out(&o_new);
            let cdiff = bits(&href[..m * H], &hnew[..m * H]);
            println!("INK2-MIX-CONTROL diff={cdiff}");
            assert!(cdiff > 0, "blindness control: a raw slot 0 left the mix unchanged");
        }

        /// WP-PERROW-HEAD (behavioral-guidelines section 9): the batched head (`head_mix_rows` +
        /// `head_logits_rows`, tap stage + one transpose) computes the same function as the HEAD per-row
        /// `head_rows_ref` on random states, m {1,7,512}, ns {1,2,5}, `from` = m-1 (spec) and 0 (verify /
        /// all_logits), full vocabulary. Tap slots 0-2 byte-exact, fin rows <= 1e-5, logits within the default
        /// tolerance (bf16-in SOA lm_head vs the f32 AoS reference) + argmax equal outside a near-tie.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn head_batched_matches_per_row_ref() {
            use crate::model::arch::inkling2_loop::driver::{head_logits_rows, head_mix_rows, head_rows_ref, DecodeScratch, H, MAX_STATES};
            use crate::model::arch::inkling2_loop::config::Inkling2Config;
            use crate::model::arch::inkling2_loop::forward;
            use crate::model::arch::inkling2_loop::taps::{tap_offset, N_TAPS};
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
            let weights = ModelWeights::load(&gguf, &gpu).expect("load");
            let icfg = Inkling2Config::from_gguf(&gguf).expect("inkling2 config");
            let cfg = &icfg;
            let g = weights.inkling2.as_ref().expect("inkling2 globals");
            let cap = 512usize;
            let ps = PrefillScratch::alloc(&gpu, cap).expect("prefill scratch");
            let rb = ps.rb();
            let sc = DecodeScratch::alloc(&gpu, cap, forward::lm_head_rows(&weights.config)).expect("decode scratch");
            let lm_rows = forward::lm_head_rows(&weights.config);
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            let mut rnd = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * scale).collect() };
            let raw: Vec<_> = (0..MAX_STATES)
                .map(|_| {
                    let b = gpu.alloc::<f32>(cap * H).expect("raw state");
                    b.copy_from_host(&rnd(cap * H, 3.0)).expect("raw upload");
                    b
                })
                .collect();
            let raw_p: Vec<*const f32> = raw.iter().map(|b| b.as_ptr()).collect();
            let fin_ref = gpu.alloc::<f32>(cap * H).expect("fin ref");
            let stage = gpu.alloc::<f32>(N_TAPS * cap * H).expect("stage");
            let taps = gpu.alloc::<f32>(cap * N_TAPS * H).expect("taps");
            // A different query: control that the comparison is not blind.
            let alt_q = gpu.alloc::<f32>(H).expect("alt query");
            alt_q.copy_from_host(&rnd(H, 1.0)).expect("alt q upload");
            let host = |b: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize| -> Vec<f32> {
                gpu.sync();
                let mut v = vec![0f32; n];
                b.copy_to_host(&mut v).expect("d2h");
                v
            };
            let maxd = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let argmax = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0;
            let mut shapes = 0usize;
            for &ns in &[1usize, 2, 5] {
                for &m in &[1usize, 7, 512] {
                    for from in [m - 1, 0] {
                        let states: Vec<*const f32> = raw_p[..ns].to_vec();
                        let widx = if ns >= 2 { ps.widx(ns) } else { std::ptr::null() };
                        let states_of = |r: usize| -> Vec<*const f32> { states.iter().map(|&p| p.wrapping_add(r * H)).collect() };
                        let want = unsafe { head_rows_ref(&weights, cfg, &sc, m, &states_of, g.output_res_query.as_ptr(), fin_ref.as_mut_ptr(), from).expect("ref head") };
                        let href = host(&fin_ref, m * H);
                        // Tap slots 0-2: the three layer-tap copies, then slot 3 = head output, one transpose.
                        for slot in 0..3 {
                            let rc = unsafe {
                                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(stage.as_mut_ptr().add(slot * m * H) as *mut u8, raw_p[slot] as *const u8, (m * H * 4) as i64)
                            };
                            assert_eq!(rc, 0);
                        }
                        let fin = unsafe { stage.as_mut_ptr().add(3 * m * H) };
                        unsafe { head_mix_rows(&weights, cfg.rms_eps, &rb, m, &states, widx, g.output_res_query.as_ptr(), fin).expect("batched mix") };
                        let got = unsafe { head_logits_rows(&weights, cfg, &sc, m, fin, from).expect("batched logits") };
                        let rc = unsafe { laiath_kernels::elementwise::laiath_transpose_htd_to_thd_f32(stage.as_ptr(), taps.as_mut_ptr(), 4, m as i32, H as i32) };
                        assert_eq!(rc, 0);
                        let th = host(&taps, m * N_TAPS * H);
                        let hs = host(&stage, N_TAPS * m * H);
                        for slot in 0..3 {
                            let src = host(&raw[slot], m * H);
                            for r in 0..m {
                                let o = tap_offset(r, slot);
                                assert!(
                                    th[o..o + H].iter().zip(&src[r * H..(r + 1) * H]).all(|(a, b)| a.to_bits() == b.to_bits()),
                                    "tap slot {slot} row {r} not byte-exact"
                                );
                            }
                        }
                        let fin_new = &hs[3 * m * H..4 * m * H];
                        for r in 0..m {
                            let o = tap_offset(r, 3);
                            assert!(
                                th[o..o + H].iter().zip(&fin_new[r * H..(r + 1) * H]).all(|(a, b)| a.to_bits() == b.to_bits()),
                                "tap slot 3 row {r} not the head output"
                            );
                        }
                        let dfin = fin_new.iter().zip(&href).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0f32, f32::max);
                        assert!(dfin <= 1e-5, "fin rows differ {dfin} at ns={ns} m={m} from={from}");
                        assert_eq!(got.len(), want.len());
                        // S3 perf r1: the batched head takes the Q8_0 SOA bf16-in lm_head (input rounded to bf16)
                        // while `head_rows_ref` stays the exact f32 AoS reference, so logits compare with the
                        // model-forward-contract default tolerance (abs-OR-rel 0.05, 3% quota) and the argmax
                        // with the near-tie margin (5.6).
                        let dl = maxd(&got, &want);
                        for r in 0..(m - from) {
                            let (gr, wr) = (&got[r * lm_rows..(r + 1) * lm_rows], &want[r * lm_rows..(r + 1) * lm_rows]);
                            let over = gr.iter().zip(wr).filter(|(a, b)| (*a - *b).abs() > 0.05 && (*a - *b).abs() > 0.05 * b.abs()).count();
                            assert!(over * 100 <= lm_rows * 3, "logits row {} over tolerance {over} (max {dl}) ns={ns} m={m}", r + from);
                            let (ag, aw) = (argmax(gr), argmax(wr));
                            let margin = wr[aw] - wr[ag];
                            assert!(ag == aw || margin <= 2.0 * maxd(gr, wr), "argmax row {} ns={ns} m={m}: {ag} vs {aw} margin {margin}", r + from);
                        }
                        println!("INK2-HEAD-BATCHED ns={ns} m={m} from={from} max_logit_diff={dl}");
                        println!("INK2-HEAD-BATCH ns={ns} m={m} from={from} dfin={dfin:e} dlogit={dl:e}");
                        // Control (ns >= 2): another query must move the fin rows past the 1e-5 bound.
                        if ns >= 2 {
                            unsafe { head_mix_rows(&weights, cfg.rms_eps, &rb, m, &states, widx, alt_q.as_ptr(), fin).expect("control mix") };
                            let cs = host(&stage, N_TAPS * m * H);
                            let cd = cs[3 * m * H..4 * m * H].iter().zip(&href).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0f32, f32::max);
                            assert!(cd > 1e-5, "blindness control: a wrong query left the head rows unchanged ({cd})");
                        }
                        shapes += 1;
                    }
                }
            }
            assert_eq!(shapes, 18);
            println!("INK2-HEAD-BATCH-SHAPES n={shapes}");
        }

        /// U6 (WP-PERF-R9, RT-109): the new glue (cached norms, fused add+rms, gathered weighted sum) equals
        /// the HEAD glue (`REF_GLUE`) bit for bit on prefill and decode logits over a 1700-token prefill.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn prefill_glue_matches_ref_real_gguf() {
            use super::super::device::{GLUE_MIX_SKIP, GLUE_TAIL_ADD, GLUE_TAIL_FUSED, REF_GLUE};
            use std::sync::atomic::Ordering::SeqCst;
            fn tail() -> [usize; 3] {
                [GLUE_TAIL_FUSED.load(SeqCst), GLUE_TAIL_ADD.load(SeqCst), GLUE_MIX_SKIP.load(SeqCst)]
            }
            e2e_ref_compare(&REF_GLUE, "glue", default_knob(), Some(tail));
        }

        /// Shared body of the bitexact end-to-end checks: 1700 seeded ids, chunk 512, runs N1 / R (`flag` true)
        /// / N2, determinism precondition, then R == N1 bitwise on prefill logits and on the decode logits after.
        /// `paths` reads the route counters (RT-125 / C-TAIL) and is checked per `tag`.
        fn e2e_ref_compare(
            flag: &'static std::sync::atomic::AtomicBool, tag: &str, knob: ResidentKnob, paths: Option<fn() -> [usize; 3]>,
        ) {
            use crate::model::arch::inkling2_loop::driver::MIX_SPAN_OFF;
            use std::sync::atomic::Ordering;
            struct ResetRef(&'static std::sync::atomic::AtomicBool);
            impl Drop for ResetRef {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::SeqCst);
                    MIX_SPAN_OFF.store(false, Ordering::SeqCst);
                }
            }
            let _guard = ResetRef(flag);
            let (diff_line, knob_name) = match tag {
                "glue" => ("INK2-E2E-DIFF", "auto"),
                "moecast" => ("INK2-E2E-MOECAST-DIFF", "auto"),
                "moecast_mw" => ("INK2-E2E-MOECAST-MW-DIFF", "gib2"),
                "r8-M1" => ("R8-M1-DIFF", "auto"),
                "r8-R1" => ("R8-R1-DIFF", "auto"),
                other => panic!("unknown e2e tag {other}"),
            };
            let moecast = tag.starts_with("moecast");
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
            assert_eq!(kv::effective_chunk(), 512, "assumes the arch default chunk (LAIATH_PREFILL_CHUNK_SIZE unset)");
            init_inkling2_pool(&weights, MAX_CTX, 512, knob, 512 << 20, 0, 0).expect("pool");
            let mut seed = 0x1234_5678_9abc_def0u64;
            let ids: Vec<u32> = (0..1700)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    1000 + ((seed >> 33) % 100_000) as u32
                })
                .collect();
            let read = || paths.map(|f| f()).unwrap_or([0; 3]);
            let run = |ref_on: bool| -> (Vec<f32>, Vec<f32>, [usize; 3]) {
                flag.store(ref_on, Ordering::SeqCst);
                if tag == "glue" {
                    MIX_SPAN_OFF.store(ref_on, Ordering::SeqCst);
                }
                let before = read();
                let mut s = new_session(&weights);
                let mut c = new_cache(&weights, &s, &gpu);
                let r = prefill_with_cache_inkling2(&weights, &ids, &mut s, &gpu, Some(&mut c)).expect("prefill");
                let tok = r.next_token.expect("prefill argmax");
                let d = decode_step_inkling2(&weights, tok, &mut s, &gpu, Some(&mut c), DecodeOpts::default()).expect("decode step");
                flag.store(false, Ordering::SeqCst);
                MIX_SPAN_OFF.store(false, Ordering::SeqCst);
                let after = read();
                (r.logits, d.logits, [after[0] - before[0], after[1] - before[1], after[2] - before[2]])
            };
            let nbits = |a: &[f32], b: &[f32]| -> usize {
                assert_eq!(a.len(), b.len());
                a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
            };
            let (p1, d1, c1) = run(false);
            if moecast {
                // Wave control (RT-122): slots of the first MoE layer and the multiwave count after N1.
                let g = weights.inkling2.as_ref().expect("inkling2 globals");
                let st = g.pool.get().expect("pool").lock().expect("pool lock");
                let n_slots = st.n_slots(0).expect("n_slots layer 0");
                let multiwave = st.stats().multiwave;
                println!("INK2-E2E-MOECAST-WAVES knob={knob_name} n_slots={n_slots} multiwave={multiwave}");
                if tag == "moecast_mw" {
                    assert!(multiwave > 0, "Gib(2.0) knob gave no multiwave MoE call (n_slots={n_slots}): TESTSET-WRONG on the knob value");
                }
            }
            let (pr, dr, cr) = run(true);
            let (p2, d2, c2) = run(false);
            if let Some(_) = paths {
                if let Some(id) = tag.strip_prefix("r8-") {
                    // c[0] = launches of the new route.
                    println!("R8-{id}-PATH n1_new={} r_new={} n2_new={}", c1[0], cr[0], c2[0]);
                    assert!(c1[0] > 0 && cr[0] == 0 && c2[0] > 0, "r8 {id} path control: N1/N2 must run the new route, R none of it");
                } else if moecast {
                    // c[0] = MOE_CAST_NEW, c[1] = MOE_CAST_REF.
                    println!("INK2-E2E-MOECAST-PATH n1_new={} n1_ref={} r_new={} r_ref={} n2_new={} n2_ref={}", c1[0], c1[1], cr[0], cr[1], c2[0], c2[1]);
                    assert!(c1[0] > 0 && c1[1] == 0 && cr[0] == 0 && cr[1] > 0 && c2[0] > 0 && c2[1] == 0, "moe cast path control: N1/N2 must run only the new route, R only the ref route");
                } else {
                    // c[0] = fused, c[1] = add, c[2] = mix skip.
                    println!(
                        "INK2-E2E-TAIL n1_fused={} n1_add={} n1_skip={} r_fused={} r_add={} r_skip={} n2_fused={} n2_add={} n2_skip={}",
                        c1[0], c1[1], c1[2], cr[0], cr[1], cr[2], c2[0], c2[1], c2[2]
                    );
                    assert_eq!(c1, [148, 44, 148], "tail counts of N1 [fused, add, skip]");
                    assert_eq!(cr, [0, 192, 0], "tail counts of R [fused, add, skip]");
                    assert_eq!(c2, [148, 44, 148], "tail counts of N2 [fused, add, skip]");
                }
            }
            let n1n2 = nbits(&p1, &p2) + nbits(&d1, &d2);
            if n1n2 != 0 {
                println!("{diff_line} chunk=512 n1n2={n1n2} prefill=- decode=-");
                panic!("prefill not run-to-run deterministic");
            }
            let (pd, dd) = (nbits(&pr, &p1), nbits(&dr, &d1));
            println!("{diff_line} chunk=512 n1n2={n1n2} prefill={pd} decode={dd}");
            assert_eq!(pd, 0, "prefill logits differ between the reference ({tag}) and the new route");
            assert_eq!(dd, 0, "decode logits differ between the reference ({tag}) and the new route");
            if let Some(id) = tag.strip_prefix("r8-") {
                println!("R8-{id}-BITWISE prefill_logits={} decode_logits={}", pr.len(), dr.len());
            }
        }

        /// S4 perf r8 M1: the multi-query mix weighted sum equals the per-query `_m_rows` sums (`MIX_WSUM_FUSED_OFF`)
        /// bit for bit on prefill and decode logits over a 1700-token prefill.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn r8_mix_wsum_fused_matches_ref_real_gguf() {
            use crate::model::arch::inkling2_loop::driver::{MIX_MQ_LAUNCHES, MIX_WSUM_FUSED_OFF};
            fn cnt() -> [usize; 3] {
                [MIX_MQ_LAUNCHES.load(std::sync::atomic::Ordering::SeqCst), 0, 0]
            }
            e2e_ref_compare(&MIX_WSUM_FUSED_OFF, "r8-M1", default_knob(), Some(cnt));
        }

        /// S4 perf r8 R1: the packed-geometry bf16 gated act equals the u16-geometry entry (`GATED_ACT_GEOM_OFF`)
        /// bit for bit on prefill and decode logits over a 1700-token prefill.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn r8_gated_act_geom_matches_ref_real_gguf() {
            use crate::model::arch::inkling2_loop::moe::{GATED_ACT_GEOM_OFF, GATED_ACT_PK_LAUNCHES};
            fn cnt() -> [usize; 3] {
                [GATED_ACT_PK_LAUNCHES.load(std::sync::atomic::Ordering::SeqCst), 0, 0]
            }
            e2e_ref_compare(&GATED_ACT_GEOM_OFF, "r8-R1", default_knob(), Some(cnt));
        }

        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn moe_cast_route_matches_ref_real_gguf() {
            use crate::model::arch::inkling2_loop::moe::{MOE_CAST_NEW, MOE_CAST_REF, REF_MOE_CAST};
            fn cnt() -> [usize; 3] {
                [MOE_CAST_NEW.load(std::sync::atomic::Ordering::SeqCst), MOE_CAST_REF.load(std::sync::atomic::Ordering::SeqCst), 0]
            }
            e2e_ref_compare(&REF_MOE_CAST, "moecast", default_knob(), Some(cnt));
        }

        /// RT-122: the same with a 2 GiB expert budget so MoE applications split into several waves and
        /// `combine_prefill` reads `dn_bf16` written by more than one wave.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn moe_cast_route_multiwave_matches_ref_real_gguf() {
            use crate::model::arch::inkling2_loop::moe::{MOE_CAST_NEW, MOE_CAST_REF, REF_MOE_CAST};
            fn cnt() -> [usize; 3] {
                [MOE_CAST_NEW.load(std::sync::atomic::Ordering::SeqCst), MOE_CAST_REF.load(std::sync::atomic::Ordering::SeqCst), 0]
            }
            e2e_ref_compare(&REF_MOE_CAST, "moecast_mw", ResidentKnob::Gib(2.0), Some(cnt));
        }

        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn chunk_invariance_real_gguf() {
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
            // The engine's default (non-streaming) load: retains the host weight cache for the pool.
            let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
            weights.convert_layers_q8_to_soa(&gpu).expect("q8 soa");
            assert_eq!(kv::effective_chunk(), 512, "U1 assumes the arch default chunk (LAIATH_PREFILL_CHUNK_SIZE unset)");
            init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");
            println!("CHUNK-INV knob={:?} margin_bytes={}", default_knob(), 512u64 << 20);
            let g = weights.inkling2.as_ref().expect("inkling2 globals");
            assert!(g.pool.get().is_some(), "expert pool initialised");
            let pool = g.pool.get().unwrap();

            // 1700 deterministic token ids in the real vocabulary.
            let mut seed = 0x1234_5678_9abc_def0u64;
            let ids: Vec<u32> = (0..1700)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    1000 + ((seed >> 33) % 100_000) as u32
                })
                .collect();

            // Side A: one prefill_with_cache of the whole input (internal split 512/512/512/164).
            let mut sa = new_session(&weights);
            let mut ca = new_cache(&weights, &sa, &gpu);
            let ra = prefill_with_cache_inkling2(&weights, &ids, &mut sa, &gpu, Some(&mut ca)).expect("side A");
            assert_eq!(sa.pos, 1700);
            {
                let (_, sc) = ca.inkling2.as_ref().expect("state pair");
                let log = &sc.prefill.chunk_log;
                assert_eq!(log.len(), 4, "side A runs 4 chunk calls (512/512/512/164)");
                for (i, (s, waves)) in log.iter().enumerate() {
                    assert_eq!(s.d2h, 48, "chunk {i}: one routed-id D2H per MoE application");
                    assert_eq!(s.h2d, 48 * 2 + waves, "chunk {i}: h2d = sum over 48 calls of (2 + n_waves), pool waves {waves}");
                    assert!(*waves >= 48, "chunk {i}: every call runs at least one wave ({waves})");
                }
            }
            // One decode step: d2h 48, h2d 48 (every call one wave of an already-resident set or one fetch).
            let st_before = pool.lock().unwrap().stats().waves;
            let _ = decode_step_inkling2(&weights, ra.next_token.expect("argmax"), &mut sa, &gpu, Some(&mut ca), DecodeOpts::default())
                .expect("decode step");
            let dwaves = pool.lock().unwrap().stats().waves - st_before;
            let dsync = ca.inkling2.as_ref().unwrap().1.sync;
            assert_eq!((dsync.d2h, dsync.h2d), (48, 48), "decode SyncCount after prefill (pool waves delta {dwaves})");
            drop(ca);
            // t131 H3b: the prefill arena is one engine-wide buffer; side B (a new session) reuses it.
            let arena_a = g.prefill.lock().unwrap().as_ref().expect("shared prefill scratch after side A").widx.as_ptr() as usize;

            // Side B: four prefill_from_pos calls of 448/448/448/356 (64-aligned starts) in one session.
            let mut sb = new_session(&weights);
            let mut cb = new_cache(&weights, &sb, &gpu);
            let mut pos = 0usize;
            let mut rb = None;
            for n in [448usize, 448, 448, 356] {
                rb = Some(prefill_from_pos_inkling2(&weights, &ids[pos..pos + n], &mut sb, &gpu, Some(&mut cb), pos).expect("side B"));
                pos += n;
            }
            let rb = rb.unwrap();
            assert_eq!(sb.pos, 1700);
            assert_eq!(cb.inkling2.as_ref().expect("state pair").1.prefill.chunk_log.len(), 1, "side B log = latest entry only");
            drop(cb);
            let arena_b = g.prefill.lock().unwrap().as_ref().expect("shared prefill scratch after side B").widx.as_ptr() as usize;
            assert_eq!(arena_a, arena_b, "side B reused the engine-wide prefill arena (no per-session prefill scratch)");
            println!("CHUNK-INV shared-prefill-arena=ok");
            let d_ab = maxdiff(&ra.logits, &rb.logits);
            assert_eq!(argmax(&ra.logits), argmax(&rb.logits), "same last-row argmax for 512x3+164 and 448x3+356");
            println!("CHUNK-INV maxdiff={d_ab}");

            // Control: the same 403 tokens whole vs 384 + 19 with the conv state reset between the chunks.
            let ids403 = &ids[..403];
            let mut sr = new_session(&weights);
            let mut cr = new_cache(&weights, &sr, &gpu);
            let rr = prefill_with_cache_inkling2(&weights, ids403, &mut sr, &gpu, Some(&mut cr)).expect("control ref");
            drop(cr);
            let mut sk = new_session(&weights);
            let mut ck = new_cache(&weights, &sk, &gpu);
            prefill_from_pos_inkling2(&weights, &ids403[..384], &mut sk, &gpu, Some(&mut ck), 0).expect("control 384");
            {
                let pool = ck.gdn_state_pool.as_ref().expect("conv pool");
                pool.zero_conv_slot(ck.live_gdn_slot.expect("live conv slot")).expect("reset_conv");
            }
            let rk = prefill_from_pos_inkling2(&weights, &ids403[384..], &mut sk, &gpu, Some(&mut ck), 384).expect("control 19");
            let d_ctl = maxdiff(&rr.logits, &rk.logits);
            println!("CHUNK-INV control={d_ctl}");
            assert!(d_ctl > (10.0 * d_ab).max(1e-4), "control (conv reset between chunks) must differ: {d_ctl} vs maxdiff {d_ab}");
        }

        /// WP-SCRATCH-S3p-R4 (section 9, same function): a scratch pair recycled across requests
        /// (`reset_for_request`) gives bit-equal results to a fresh allocation on the spec path (taps +
        /// verify), the all_logits path and the no-draft path; `pair_reusable` refuses a layout change.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn recycled_scratch_matches_fresh_real_gguf() {
            use crate::model::arch::inkling2_loop::driver::{alloc_pair, pair_reusable, DecodeScratch};
            use crate::model::arch::inkling2_loop::kv::Inkling2State;
            use crate::model::arch::inkling2_loop::taps::Inkling2Taps;
            type Pair = (Inkling2State, DecodeScratch);

            // SAFETY: single-threaded test (--test-threads=1), set before any device work.
            unsafe { std::env::set_var("LAIATH_QUEUE_PROFILING", "0") };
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
            assert_eq!(kv::effective_chunk(), 512, "assumes the arch default chunk (LAIATH_PREFILL_CHUNK_SIZE unset)");
            init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");

            let mk_ids = |n: usize, mut seed: u64| -> Vec<u32> {
                (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        1000 + ((seed >> 33) % 100_000) as u32
                    })
                    .collect()
            };
            let ids = mk_ids(1100, 0x1234_5678_9abc_def0);
            let other = mk_ids(700, 0x0fed_cba9_8765_4321);
            let vtok: Vec<u32> = mk_ids(8, 0x5555_aaaa_1111_2222);

            struct SpecOut {
                chunk_logits: Vec<Vec<f32>>,
                chunk_taps: Vec<Vec<f32>>,
                verify_logits: Vec<f32>,
                verify_taps: Vec<f32>,
                log_len: usize,
            }
            // Spec path: chunked prefill with taps (512/512/76 for 1100 ids), then one 8-row verify with taps.
            let spec_run = |gc: &mut GpuSessionCache, taps: &Inkling2Taps, ids: &[u32]| -> SpecOut {
                let mut s = new_session(&weights);
                let (mut chunk_logits, mut chunk_taps) = (Vec::new(), Vec::new());
                let mut pos = 0usize;
                for piece in ids.chunks(512) {
                    let ex = ChunkExtra { taps: Some((taps, 0)), ..ChunkExtra::default() };
                    let r = prefill_chunk_inkling2_ex(&weights, piece, &mut s, &gpu, gc, pos, ex).expect("spec chunk");
                    chunk_logits.push(r.logits);
                    chunk_taps.push(taps.to_host(piece.len()).expect("taps D2H"));
                    pos += piece.len();
                }
                let mut verify_logits = Vec::new();
                verify_rows_inkling2(&weights, &mut s, &gpu, gc, pos, &vtok, &mut verify_logits, Some(taps)).expect("verify");
                let verify_taps = taps.to_host(vtok.len()).expect("verify taps D2H");
                let log_len = gc.inkling2.as_ref().expect("pair").1.prefill.chunk_log.len();
                SpecOut { chunk_logits, chunk_taps, verify_logits, verify_taps, log_len }
            };
            let vocab_rows = |v: &[f32]| -> Vec<usize> {
                let w = v.len() / vtok.len();
                v.chunks(w).map(argmax).collect()
            };

            // Side A: fresh cache + fresh taps.
            let sess0 = new_session(&weights);
            let mut ca = new_cache(&weights, &sess0, &gpu);
            let taps = Inkling2Taps::alloc(&gpu, 512).expect("taps");
            let a = spec_run(&mut ca, &taps, &ids);
            assert_eq!(a.log_len, 4, "3 chunks + 1 verify round in the chunk log");

            // Dirty the scratch: A's pair and taps run a different prompt in a second fresh cache.
            let pair_a: Pair = ca.inkling2.take().expect("A pair");
            drop(ca);
            let mut cb = new_cache(&weights, &sess0, &gpu);
            cb.inkling2 = Some(pair_a);
            let _ = spec_run(&mut cb, &taps, &other);

            // Side C: that dirty pair after `reset_for_request` in a third fresh cache, same taps buffer.
            let mut pair_c: Pair = cb.inkling2.take().expect("dirty pair");
            drop(cb);
            assert!(pair_reusable(&pair_c, MAX_CTX), "a pair built for MAX_CTX is reusable for MAX_CTX");
            pair_c.1.reset_for_request();
            assert_eq!(pair_c.1.prefill.chunk_log.len(), 0, "reset clears the chunk log");
            let mut cc = new_cache(&weights, &sess0, &gpu);
            cc.inkling2 = Some(pair_c);
            let c = spec_run(&mut cc, &taps, &ids);
            assert_eq!(c.log_len, a.log_len, "recycled chunk_log length equals a fresh request's");
            assert_eq!(c.chunk_logits.len(), 3);
            for k in 0..3 {
                assert!(bits_eq(&a.chunk_logits[k], &c.chunk_logits[k]), "chunk {k} last-row logits differ (recycled vs fresh)");
                assert!(bits_eq(&a.chunk_taps[k], &c.chunk_taps[k]), "chunk {k} taps differ (recycled vs fresh)");
            }
            assert!(bits_eq(&a.verify_logits, &c.verify_logits), "verify all-row logits differ (recycled vs fresh)");
            assert!(bits_eq(&a.verify_taps, &c.verify_taps), "verify taps differ (recycled vs fresh)");
            assert_eq!(vocab_rows(&a.verify_logits), vocab_rows(&c.verify_logits), "full-vocabulary argmax per verify row");
            // Positive control: the compare is not vacuous, a different prompt gives different logits.
            let mut cd = new_cache(&weights, &sess0, &gpu);
            let d = spec_run(&mut cd, &taps, &other);
            assert!(!bits_eq(&a.chunk_logits[0], &d.chunk_logits[0]), "control: different prompts must differ");
            drop(cd);

            // all_logits path: 64-id chunk, fresh pair vs the recycled pair.
            let pair_c: Pair = cc.inkling2.take().expect("C pair");
            drop(cc);
            let all_run = |gc: &mut GpuSessionCache| -> Vec<f32> {
                let mut s = new_session(&weights);
                let mut al = Vec::new();
                let ex = ChunkExtra { all_logits: Some(&mut al), ..ChunkExtra::default() };
                let r = prefill_chunk_inkling2_ex(&weights, &ids[..64], &mut s, &gpu, gc, 0, ex).expect("all_logits chunk");
                r.all_logits.expect("all-row logits")
            };
            let mut ce = new_cache(&weights, &sess0, &gpu);
            let ea = all_run(&mut ce);
            drop(ce);
            let mut pair_e = pair_c;
            pair_e.1.reset_for_request();
            let mut cf = new_cache(&weights, &sess0, &gpu);
            cf.inkling2 = Some(pair_e);
            let eb = all_run(&mut cf);
            assert!(bits_eq(&ea, &eb), "all_logits differ (recycled vs fresh)");

            // No-draft path: prefill_from_pos (last-row head) then one decode step, fresh vs recycled.
            let nd_run = |gc: &mut GpuSessionCache| -> (Vec<f32>, Vec<f32>) {
                let mut s = new_session(&weights);
                let r = prefill_from_pos_inkling2(&weights, &ids[..600], &mut s, &gpu, Some(&mut *gc), 0).expect("no-draft prefill");
                let tok = r.next_token.expect("argmax");
                let dr = decode_step_inkling2(&weights, tok, &mut s, &gpu, Some(gc), DecodeOpts::default()).expect("decode step");
                (r.logits, dr.logits)
            };
            let mut cg = new_cache(&weights, &sess0, &gpu);
            let (pa, da) = nd_run(&mut cg);
            drop(cg);
            let mut pair_f: Pair = cf.inkling2.take().expect("F pair");
            drop(cf);
            pair_f.1.reset_for_request();
            let mut ch = new_cache(&weights, &sess0, &gpu);
            ch.inkling2 = Some(pair_f);
            let (pb, db) = nd_run(&mut ch);
            assert!(bits_eq(&pa, &pb), "no-draft prefill logits differ (recycled vs fresh)");
            assert!(bits_eq(&da, &db), "decode logits differ (recycled vs fresh)");

            // A layout change (different max_context) is refused, so the engine allocates afresh.
            let cfg = weights.config.inkling2.as_ref().expect("inkling2 config");
            let other_pair = alloc_pair(&weights, cfg, MAX_CTX / 2, &gpu).expect("alloc other pair");
            assert!(!pair_reusable(&other_pair, MAX_CTX), "a pair with another layout must not be reused");
            assert!(pair_reusable(&other_pair, MAX_CTX / 2), "control: the same layout is reusable");
        }

        /// Section 9 (same function on every path): the rollback re-forward of a partial accept
        /// (`Inkling2Snapshot::restore_and_commit`) computes the accepted rows exactly as the verify round
        /// did. One 8-row verify from `pos` (side A) vs verify, restore + re-forward of the first 3 rows, then
        /// a 5-row verify of the rest (side B): B's 5 rows are bit-equal to A's rows 3..8. Control: the same
        /// re-forward on the prefill route (`ChunkExtra::default()`, the round-4 code) differs.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn rollback_reforward_matches_verify_real_gguf() {
            use crate::model::arch::inkling2_loop::rollback::Inkling2Snapshot;

            // SAFETY: single-threaded test (--test-threads=1), set before any device work.
            unsafe { std::env::set_var("LAIATH_QUEUE_PROFILING", "0") };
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
            assert_eq!(kv::effective_chunk(), 512, "assumes the arch default chunk (LAIATH_PREFILL_CHUNK_SIZE unset)");
            init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");

            let mut seed = 0x2468_ace0_1357_9bdfu64;
            let ids: Vec<u32> = (0..600).map(|_| 1000 + (lcg(&mut seed) % 100_000) as u32).collect();
            let vtok: Vec<u32> = (0..8).map(|_| 1000 + (lcg(&mut seed) % 100_000) as u32).collect();
            const KEPT: usize = 3;

            // Prompt prefill (512 + 88) into a fresh session/cache with the snapshot slot; returns pos.
            let prompt = |s: &mut crate::cache::Session, gc: &mut GpuSessionCache| -> usize {
                kv::ensure_live_conv_with_snapshot(gc, &gpu).expect("conv + snapshot slots");
                let mut pos = 0usize;
                for piece in ids.chunks(512) {
                    prefill_chunk_inkling2(&weights, piece, s, &gpu, gc, pos).expect("prompt chunk");
                    pos += piece.len();
                }
                pos
            };
            let rows = |v: &[f32], n: usize| -> Vec<Vec<f32>> {
                let w = v.len() / n;
                v.chunks(w).map(|r| r.to_vec()).collect()
            };

            // Side A: one 8-row verify.
            let mut sa = new_session(&weights);
            let mut ca = new_cache(&weights, &sa, &gpu);
            let pos = prompt(&mut sa, &mut ca);
            let mut la = Vec::new();
            verify_rows_inkling2(&weights, &mut sa, &gpu, &mut ca, pos, &vtok, &mut la, None).expect("verify A");
            let ra = rows(&la, 8);
            drop(ca);

            // Side B (reforward = true) / control (reforward = false): verify 8, restore, re-forward KEPT
            // rows, verify the remaining 8 - KEPT rows.
            let side = |verify_route: bool| -> Vec<Vec<f32>> {
                let mut s = new_session(&weights);
                let mut gc = new_cache(&weights, &s, &gpu);
                let pos = prompt(&mut s, &mut gc);
                let mut snap = Inkling2Snapshot::new(&gc).expect("snapshot slot");
                snap.take(pos);
                let mut l = Vec::new();
                verify_rows_inkling2(&weights, &mut s, &gpu, &mut gc, pos, &vtok, &mut l, None).expect("verify 8");
                if verify_route {
                    snap.restore_and_commit(&weights, &mut s, &gpu, &mut gc, &vtok[..KEPT]).expect("restore + re-forward");
                } else {
                    assert!(snap.restore_and_commit(&weights, &mut s, &gpu, &mut gc, &[]).expect("restore").is_none());
                    prefill_chunk_inkling2(&weights, &vtok[..KEPT], &mut s, &gpu, &mut gc, pos).expect("prefill-route re-forward");
                }
                assert_eq!(s.pos, pos + KEPT);
                let mut l2 = Vec::new();
                verify_rows_inkling2(&weights, &mut s, &gpu, &mut gc, pos + KEPT, &vtok[KEPT..], &mut l2, None).expect("verify rest");
                drop(snap);
                rows(&l2, 8 - KEPT)
            };
            let rb = side(true);
            for (i, r) in rb.iter().enumerate() {
                assert!(bits_eq(&ra[KEPT + i], r), "row {} differs after the re-forward (maxdiff {})", KEPT + i, maxdiff(&ra[KEPT + i], r));
                assert_eq!(argmax(&ra[KEPT + i]), argmax(r), "full-vocabulary argmax row {}", KEPT + i);
            }
            // Control: the prefill-route re-forward leaves a different committed state.
            let rc = side(false);
            let d_ctl = (0..rc.len()).map(|i| maxdiff(&ra[KEPT + i], &rc[i])).fold(0.0, f32::max);
            println!("REFORWARD-VS-VERIFY control maxdiff={d_ctl}");
            assert!(d_ctl > 0.0, "control: the prefill-route re-forward must differ from the verify route");
        }

        /// Section 9, S3 perf round 3 (exact skip-replay): for every KEPT in 1..=7, `commit_from_verify(KEPT)` after
        /// an 8-row verify with the conv history (side C) leaves (a) the live conv slot of all 48 applications
        /// bitwise equal to `restore_and_commit` (side B), (b) the same `session.pos`, (c) next-verify all-row
        /// logits bit-equal to side B and to one plain 8-row verify (side A), (d) the same full-vocabulary
        /// argmax. Every history verify's logits equal side A (the history write does not change the forward).
        /// Negative control: committing KEPT +- 1 rows leaves different conv bytes.
        /// Exception by route (`kq_grain_arm`, m > 1): side B's 1-row re-forward at KEPT = 1 takes the plain
        /// matvec, so its state is not the verified one (C is, and its rest logits equal A bitwise); the 1-row rest
        /// verify at KEPT = 7 is not A's route, so there C == B bitwise and only the argmax is compared to A.
        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn commit_from_verify_matches_restore_real_gguf() {
            use crate::model::arch::inkling2_loop::rollback::Inkling2Snapshot;

            // SAFETY: single-threaded test (--test-threads=1), set before any device work.
            unsafe { std::env::set_var("LAIATH_QUEUE_PROFILING", "0") };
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
            assert_eq!(kv::effective_chunk(), 512, "assumes the arch default chunk (LAIATH_PREFILL_CHUNK_SIZE unset)");
            init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");

            let mut seed = 0x1357_9bdf_2468_ace0u64;
            let ids: Vec<u32> = (0..600).map(|_| 1000 + (lcg(&mut seed) % 100_000) as u32).collect();
            let vtok: Vec<u32> = (0..8).map(|_| 1000 + (lcg(&mut seed) % 100_000) as u32).collect();
            let rows = |v: &[f32], n: usize| -> Vec<Vec<f32>> {
                let w = v.len() / n;
                v.chunks(w).map(|r| r.to_vec()).collect()
            };
            // Live conv slot bytes of the 48 applications.
            let conv_bytes = |gc: &GpuSessionCache| -> Vec<f32> {
                let pool = gc.gdn_state_pool.as_ref().expect("conv pool");
                let live = gc.live_gdn_slot.expect("live conv slot");
                let n = kv::CONV_ROWS * kv::CONV_STRIDE;
                let mut out = vec![0f32; kv::N_SLOTS * n];
                for il in 0..kv::N_SLOTS {
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                            out[il * n..].as_mut_ptr() as *mut u8, pool.gdn_conv_state_ptr(il, live) as *const u8, (n * 4) as i64,
                        )
                    };
                    assert_eq!(rc, 0, "conv D2H layer {il}");
                }
                out
            };

            let mut s = new_session(&weights);
            let mut gc = new_cache(&weights, &s, &gpu);
            kv::ensure_live_conv_with_snapshot(&mut gc, &gpu).expect("conv + snapshot slots");
            let mut pos = 0usize;
            for piece in ids.chunks(512) {
                prefill_chunk_inkling2(&weights, piece, &mut s, &gpu, &mut gc, pos).expect("prompt chunk");
                pos += piece.len();
            }
            let conv0 = conv_bytes(&gc);
            let mut snap = Inkling2Snapshot::new_with_history(&gc, &gpu).expect("snapshot slot + history");

            // Side A: one plain 8-row verify (no history), then back to the anchor.
            snap.take(pos);
            let mut la = Vec::new();
            verify_rows_inkling2(&weights, &mut s, &gpu, &mut gc, pos, &vtok, &mut la, None).expect("verify A");
            let ra = rows(&la, 8);
            assert!(snap.restore_and_commit(&weights, &mut s, &gpu, &mut gc, &[]).expect("restore").is_none());
            assert!(bits_eq(&conv_bytes(&gc), &conv0), "restore to the anchor");

            let verify_hist = |snap: &mut Inkling2Snapshot, s: &mut crate::cache::Session, gc: &mut GpuSessionCache| {
                snap.take(pos);
                let h = snap.hist_target(8).expect("history target");
                let mut l = Vec::new();
                verify_rows_inkling2_hist(&weights, s, &gpu, gc, pos, &vtok, &mut l, None, Some(h)).expect("verify with history");
                assert!(bits_eq(&l, &la), "the history write changed the verify logits");
                assert_eq!(s.pos, pos + 8);
                h
            };
            let mut fails: Vec<String> = Vec::new();
            let mut off_route: Vec<usize> = Vec::new();
            for kept in 1..=7usize {
                // Side C: verify 8 with history, commit_from_verify(kept), verify the rest.
                let hptr = verify_hist(&mut snap, &mut s, &mut gc);
                let hn = kv::N_SLOTS * kv::CONV_HIST_ROWS * kv::CONV_STRIDE;
                let mut hist_host = vec![0f32; hn];
                let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(hist_host.as_mut_ptr() as *mut u8, hptr as *const u8, (hn * 4) as i64) };
                assert_eq!(rc, 0, "hist D2H");
                snap.commit_from_verify(&mut s, kept).expect("commit_from_verify");
                assert_eq!(s.pos, pos + kept, "(b) session.pos after commit_from_verify");
                let conv_c = conv_bytes(&gc);
                let mut lc = Vec::new();
                verify_rows_inkling2(&weights, &mut s, &gpu, &mut gc, pos + kept, &vtok[kept..], &mut lc, None).expect("verify rest C");
                // Side B: from the same snapshot (pre-verify conv), restore + re-forward kept rows, verify the rest.
                snap.restore_and_commit(&weights, &mut s, &gpu, &mut gc, &vtok[..kept]).expect("restore + re-forward");
                assert_eq!(s.pos, pos + kept, "(b) session.pos after restore_and_commit");
                let conv_b = conv_bytes(&gc);
                let mut lb = Vec::new();
                verify_rows_inkling2(&weights, &mut s, &gpu, &mut gc, pos + kept, &vtok[kept..], &mut lb, None).expect("verify rest B");
                let (rc_, rb_) = (rows(&lc, 8 - kept), rows(&lb, 8 - kept));
                let conv_cb = bits_eq(&conv_c, &conv_b);
                let ca = (0..8 - kept).all(|i| bits_eq(&rc_[i], &ra[kept + i]));
                let ba = (0..8 - kept).all(|i| bits_eq(&rb_[i], &ra[kept + i]));
                let cb = (0..8 - kept).all(|i| bits_eq(&rc_[i], &rb_[i]));
                let md_ba = (0..8 - kept).map(|i| maxdiff(&rb_[i], &ra[kept + i])).fold(0.0, f32::max);
                let am_ca = (0..8 - kept).all(|i| argmax(&rc_[i]) == argmax(&ra[kept + i]));
                let am_cb = (0..8 - kept).all(|i| argmax(&rc_[i]) == argmax(&rb_[i]));
                println!(
                    "CFV-TABLE kept={kept} conv_C==B={conv_cb} conv_maxdiff={} rest_C==A={ca} rest_B==A={ba} rest_C==B={cb} rest_B_vs_A_maxdiff={md_ba} argmax_C==A={am_ca} argmax_C==B={am_cb}",
                    maxdiff(&conv_c, &conv_b)
                );
                // Route rule (`kq_grain_arm`: the grain GEMM needs m > 1): a 1-row forward takes the plain matvec,
                // so (i) the 1-row re-forward of side B at kept = 1 is not the verify's route, and (ii) the 1-row
                // rest verify at kept = 7 is not side A's route. Every other comparison is on one route and bitwise.
                if 8 - kept >= 2 && !ca {
                    fails.push(format!("kept={kept}: multi-row rest verify of C differs from A"));
                }
                if kept >= 2 && !(conv_cb && cb) {
                    fails.push(format!("kept={kept}: multi-row re-forward B reproduces the verify route but C differs (conv {conv_cb}, rest {cb})"));
                }
                if !(am_ca && am_cb) {
                    fails.push(format!("kept={kept}: full-vocabulary argmax differs (C==A {am_ca}, C==B {am_cb})"));
                }
                if !ba {
                    off_route.push(kept);
                }
                // Negative control: kept off by one gives other conv bytes than side B.
                assert!(snap.restore_and_commit(&weights, &mut s, &gpu, &mut gc, &[]).expect("restore").is_none());
                verify_hist(&mut snap, &mut s, &mut gc);
                let off = if kept > 1 { kept - 1 } else { kept + 1 };
                snap.commit_from_verify(&mut s, off).expect("commit_from_verify off by one");
                let conv_n = conv_bytes(&gc);
                assert!(!bits_eq(&conv_n, &conv_c), "negative control kept={kept} off={off}: conv must differ from commit_from_verify(kept)");
                assert!(!bits_eq(&conv_n, &conv_b), "negative control kept={kept} off={off}: conv must differ from restore_and_commit(kept)");
                // Back to the anchor for the next kept.
                assert!(snap.restore_and_commit(&weights, &mut s, &gpu, &mut gc, &[]).expect("restore").is_none());
                assert!(bits_eq(&conv_bytes(&gc), &conv0), "kept={kept}: back at the anchor");
                println!("COMMIT-FROM-VERIFY kept={kept}: done; off-by-one control differs");
            }
            println!("CFV-OFF-ROUTE kept values whose restore_and_commit re-forward does not reproduce the verify: {off_route:?}");
            assert!(fails.is_empty(), "commit_from_verify equivalence failures: {fails:#?}");
            // Refusals: no history verify since take, and kept outside 1..=rows.
            snap.take(pos);
            assert!(snap.commit_from_verify(&mut s, 3).is_err(), "commit without a history verify is refused");
            assert!(snap.hist_target(9).is_none(), "9 rows exceed the history capacity");
            drop(snap);
        }

        /// Top1 - top2 logit margin of one vector.
        fn margin(v: &[f32]) -> f32 {
            let (mut t1, mut t2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &x in v {
                if x > t1 {
                    t2 = t1;
                    t1 = x;
                } else if x > t2 {
                    t2 = x;
                }
            }
            t1 - t2
        }

        /// Prefill `ids`; returns the session, cache and the step-0 logits.
        fn prefill_side(w: &ModelWeights, ids: &[u32], gpu: &GpuDevice) -> (crate::cache::Session, GpuSessionCache, Vec<f32>) {
            let mut s = new_session(w);
            let mut c = new_cache(w, &s, gpu);
            let r = prefill_with_cache_inkling2(w, ids, &mut s, gpu, Some(&mut c)).expect("prefill");
            assert_eq!(s.pos, ids.len());
            (s, c, r.logits)
        }

        /// 64 decode steps. `feed = Some(ids)`: teacher forcing; `None`: greedy from `first`, returns the fed ids.
        fn decode_side(
            w: &ModelWeights, s: &mut crate::cache::Session, c: &mut GpuSessionCache, gpu: &GpuDevice, first: &[f32],
            feed: Option<&[u32]>,
        ) -> (Vec<Vec<f32>>, Vec<u32>) {
            let mut out: Vec<Vec<f32>> = Vec::with_capacity(64);
            let mut fed = Vec::with_capacity(64);
            let mut prev = first.to_vec();
            for k in 0..64 {
                let id = match feed {
                    Some(f) => f[k],
                    None => argmax(&prev) as u32,
                };
                fed.push(id);
                let r = decode_step_inkling2(w, id, s, gpu, Some(&mut *c), DecodeOpts::default()).expect("decode step");
                prev = r.logits.clone();
                out.push(r.logits);
            }
            (out, fed)
        }

        fn bits_eq(a: &[f32], b: &[f32]) -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        }

        /// (agree, maxdiff, flips as (step, side-b margin)) over paired vectors; `base` is the step number of index 0.
        fn compare(x: &[Vec<f32>], b: &[Vec<f32>], base: usize) -> (usize, f32, Vec<(usize, f32)>) {
            let mut agree = 0;
            let mut md = 0f32;
            let mut flips = Vec::new();
            for (i, (xv, bv)) in x.iter().zip(b).enumerate() {
                md = md.max(maxdiff(xv, bv));
                if argmax(xv) == argmax(bv) {
                    agree += 1;
                } else {
                    flips.push((base + i, margin(bv)));
                }
            }
            (agree, md, flips)
        }

        fn fmt_flips(f: &[(usize, f32)]) -> String {
            if f.is_empty() {
                "none".to_string()
            } else {
                f.iter().map(|(k, m)| format!("{k}:{m}")).collect::<Vec<_>>().join(",")
            }
        }

        #[laiath_test_macros::laiath_test(
            wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
        fn soa_route_matches_aos_real_gguf() {
            use crate::model::arch::inkling2_loop::weights::{restore_q8_attn_soa_views, take_q8_attn_soa_views};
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
            assert_eq!(kv::effective_chunk(), 512, "assumes the arch default chunk (LAIATH_PREFILL_CHUNK_SIZE unset)");
            init_inkling2_pool(&weights, MAX_CTX, 512, default_knob(), 512 << 20, 0, 0).expect("pool");

            let mut seed = 0x1234_5678_9abc_def0u64;
            let ids: Vec<u32> = (0..1700)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    1000 + ((seed >> 33) % 100_000) as u32
                })
                .collect();

            // Side A: HEAD routes, greedy.
            let (a_logits, a_dec, fed) = {
                let (mut s, mut c, l0) = prefill_side(&weights, &ids, &gpu);
                let (d, fed) = decode_side(&weights, &mut s, &mut c, &gpu, &l0, None);
                (l0, d, fed)
            };
            let mut a_all = vec![a_logits];
            a_all.extend(a_dec);

            let taken = take_q8_attn_soa_views(&mut weights);
            let count = taken.count;
            assert_eq!(count, 144, "24 layers x 6 Q8_0 attention tensors; a different count means the GGUF or SOA build changed");

            // Side B: exact AoS path, teacher forced.
            let (b0, b_dec) = {
                let (mut s, mut c, l0) = prefill_side(&weights, &ids, &gpu);
                let (d, _) = decode_side(&weights, &mut s, &mut c, &gpu, &l0, Some(&fed));
                (l0, d)
            };
            // Side B': decode noise floor.
            let bp_dec = {
                let (mut s, mut c, l0) = prefill_side(&weights, &ids, &gpu);
                decode_side(&weights, &mut s, &mut c, &gpu, &l0, Some(&fed)).0
            };
            // Side C: exact prefill, then restore the views for the decode steps.
            let (c0, c_dec) = {
                let (mut s, mut c, l0) = prefill_side(&weights, &ids, &gpu);
                restore_q8_attn_soa_views(&mut weights, taken);
                let (d, _) = decode_side(&weights, &mut s, &mut c, &gpu, &l0, Some(&fed));
                (l0, d)
            };

            let mut b_all = vec![b0.clone()];
            b_all.extend(b_dec.iter().cloned());
            let bb_equal = b_dec.iter().zip(&bp_dec).all(|(x, y)| bits_eq(x, y));
            let c0_equal = bits_eq(&c0, &b0);
            let (agree, md, flips) = compare(&a_all, &b_all, 0);
            let (dec_agree, dec_md, dec_flips) = compare(&c_dec, &b_dec, 1);
            println!(
                "NUMDRIFT soa_views={count} steps=65 agree={agree} maxdiff={md} flips={} bb_equal={} c0_equal={} dec_agree={dec_agree}/64 dec_maxdiff={dec_md} dec_flips={}",
                fmt_flips(&flips),
                bb_equal as u8,
                c0_equal as u8,
                fmt_flips(&dec_flips),
            );

            assert!(bb_equal, "decode noise floor: side B' differs from side B");
            assert!(c0_equal, "exact prefill not run-to-run deterministic (C_0 != B_0)");
            assert!(agree >= 62, "A vs B agree {agree} of 65");
            assert!(flips.iter().all(|&(_, m)| m <= 1.0), "A vs B flip with margin above 1.0: {flips:?}");
            assert!(md > 0.0, "A vs B identical: the SOA prefill route did not run");
            assert!(dec_md > 0.0, "C vs B identical: the decode SOA route did not run");
            assert!(dec_agree >= 61, "C vs B dec_agree {dec_agree} of 64");
            assert!(dec_flips.iter().all(|&(_, m)| m <= 1.0), "C vs B flip with margin above 1.0: {dec_flips:?}");
            println!("NUMDRIFT-OK soa_views=144 steps=65 agree={agree} dec_agree={dec_agree}");
        }
    }
}
