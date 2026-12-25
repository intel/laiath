// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 batched AR step (S4 WP1, plan.md 8.1, C-BATCH / C-INVARIANT / C-LOG `INKLING2-BATCH step`).
//!
//! Host-only pieces (row bookkeeping, routing predicate, step log) are top-level non-sycl fns with a plain
//! `#[cfg(test)]` module. The device host `batched_decode_n_sessions_inkling2`
//! is sycl-gated.
//!
//! Batch invariance (C-INVARIANT): every row runs the m=1 decode path (`driver::decode_step_inkling2`) over
//! its own scratch, block table, ring line and conv slot, so each row's logits equal its solo logits bitwise
//! whatever else is in the batch (Q8_0 projections, MoE experts + combine, glue all keep the m=1 reduction
//! order; f32 matvecs, LM head and SDP are the same kernels per row).

/// One co-batched decode row (greedy; sampled / grammar / logprobs-with-grammar rows decode solo upstream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2Row {
    pub token: u32,
    /// Session position the token is written at.
    pub pos: usize,
    pub mask_eos: bool,
    pub want_logprobs: bool,
    pub top_logprobs_k: u8,
}

/// Which decode host serves a batched step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchHost {
    /// This module's `batched_decode_n_sessions_inkling2`.
    Inkling2,
    /// The generic Qwen N-session host.
    Qwen,
}

/// Routing predicate of `batched_decode_n_sessions_lp_qwen`: an inkling2_loop model never bails, it takes
/// the inkling2 host.
pub fn batch_host_for(is_inkling2_loop: bool) -> BatchHost {
    if is_inkling2_loop {
        BatchHost::Inkling2
    } else {
        BatchHost::Qwen
    }
}

/// Log line for a step of `n` rows when `n` differs from the previous step's row count (`prev` is
/// updated); `None` when unchanged.
pub fn batch_step_line(prev: &mut usize, n: usize) -> Option<String> {
    if *prev == n {
        return None;
    }
    *prev = n;
    Some(format!("INKLING2-BATCH step n={n}"))
}

/// `LAIATH_CASCADE_SDP` gate (default on; `0`/`off`/`false`/`no` turns the cascade off).
pub fn cascade_enabled_from(v: Option<&str>) -> bool {
    !matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Number of leading global-KV block ids shared by ALL rows (plan.md 8.6 single definition, RT-32),
/// capped so the prefix stays inside the shortest row (`prefix * page <= min kv_len`, else the kernel
/// returns -1). `tables[i]` is row i's host global block table, `kv_lens[i]` its kv length. Fewer than
/// 2 rows share nothing.
pub fn shared_prefix_blocks(tables: &[&[i32]], kv_lens: &[usize], page: usize) -> usize {
    if tables.len() < 2 || tables.len() != kv_lens.len() || page == 0 {
        return 0;
    }
    let cap = kv_lens.iter().map(|&l| l / page).min().unwrap_or(0).min(tables.iter().map(|t| t.len()).min().unwrap_or(0));
    (0..cap).take_while(|&b| tables.iter().all(|t| t[b] == tables[0][b])).count()
}

/// `INKLING2-CASCADE prefix_blocks=<k> n=<N>` (C-LOG); `None` when no prefix is shared (the cascade is
/// not used then).
pub fn cascade_line(prefix_blocks: usize, n: usize) -> Option<String> {
    (prefix_blocks > 0 && n >= 2).then(|| format!("INKLING2-CASCADE prefix_blocks={prefix_blocks} n={n}"))
}

#[cfg(feature = "sycl")]
mod device {
    use super::*;
    use crate::model::forward_result::{BatchedDecodeResult, DecodeOpts};
    use crate::model::session_cache::GpuSessionCache;
    use crate::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LAST_N: AtomicUsize = AtomicUsize::new(0);
    static LAST_CASCADE: AtomicUsize = AtomicUsize::new(usize::MAX);

    /// One cascade call over the co-batched rows of ONE global application (KR1 FFI, C-CASCADE consumer).
    /// `q`/`o` are `[n_rows, 24, 128]` bf16, `rel_states` `[n_rows, 24, 16]` and `sink` `[n_rows, 24]` f32
    /// (device), `kv_lens` and `block_tables` (device pointers of each row's table) are host arrays.
    pub struct CascadeCall<'a> {
        pub q: *const u16,
        pub o: *mut u16,
        pub norm_alpha: *const f32,
        pub kv_lens: &'a [i32],
        pub kv_pool_k: *const u16,
        pub kv_pool_v: *const u16,
        pub block_tables: &'a [*const i32],
        pub n_blocks_per_session: i32,
        pub prefix_blocks: usize,
        pub rel_states: *const f32,
        pub rel_proj: *const f32,
        pub rel_extent: i32,
        pub sink: *const f32,
    }

    /// `Ok(true)` = the cascade ran (output equals the solo m=1 call bitwise); `Ok(false)` = nothing was
    /// launched (kernel rc 1 or gate off or no shared prefix) and the caller runs the solo kernel per
    /// row; rc -1 is an invalid-argument error. Logs `INKLING2-CASCADE` when the shared prefix changes.
    ///
    /// # Safety
    /// Pointers valid for the shapes of [`CascadeCall`].
    pub unsafe fn cascade_global_attention(c: &CascadeCall<'_>) -> anyhow::Result<bool> {
        let n = c.kv_lens.len();
        anyhow::ensure!(n == c.block_tables.len(), "inkling2_loop cascade: kv_lens/block_tables length mismatch");
        if c.prefix_blocks == 0 || n < 2 || !cascade_enabled_from(std::env::var("LAIATH_CASCADE_SDP").ok().as_deref()) {
            return Ok(false);
        }
        let mut shared_splits = 0i32;
        let rc = unsafe {
            laiath_kernels::attention::laiath_sdp_cascade_relbias_sink_paged_hd128(
                c.q,
                c.o,
                c.norm_alpha,
                n as i32,
                c.kv_lens.as_ptr(),
                super::super::attention::N_Q_HEADS as i32,
                super::super::attention::N_KV_HEADS as i32,
                c.kv_pool_k,
                c.kv_pool_v,
                c.block_tables.as_ptr(),
                super::super::kv::PAGE as i32,
                c.n_blocks_per_session,
                c.prefix_blocks as i32,
                c.rel_states,
                c.rel_proj,
                c.rel_extent,
                c.sink,
                0,
                &mut shared_splits,
            )
        };
        match rc {
            0 => {
                if LAST_CASCADE.swap(c.prefix_blocks, Ordering::Relaxed) != c.prefix_blocks {
                    if let Some(l) = cascade_line(c.prefix_blocks, n) {
                        eprintln!("{l}");
                    }
                }
                Ok(true)
            }
            1 => Ok(false),
            _ => anyhow::bail!("inkling2_loop: cascade attention failed rc={rc} (n={n}, prefix_blocks={})", c.prefix_blocks),
        }
    }

    /// Layer-lockstep applies to 2..=16 rows (the cascade kernel's row range) with `LAIATH_CASCADE_SDP` on;
    /// its non-cascade layer applications are one batched row-exact step (`lockstep.rs`).
    fn lockstep_usable(n: usize) -> bool {
        (2..=16).contains(&n) && cascade_enabled_from(std::env::var("LAIATH_CASCADE_SDP").ok().as_deref())
    }

    /// N-row batched AR step: row `i` (`rows[i]`, `sessions[i]`, `gpu_caches[i]`) advances one token.
    /// `advanced` is set before the first row writes session state.
    pub fn batched_decode_n_sessions_inkling2(
        weights: &ModelWeights,
        rows: &[Inkling2Row],
        sessions: &mut [&mut crate::cache::Session],
        gpu_caches: &mut [&mut GpuSessionCache],
        gpu: &GpuDevice,
        eos_id: u32,
        advanced: &std::cell::Cell<bool>,
    ) -> anyhow::Result<BatchedDecodeResult> {
        let n = rows.len();
        anyhow::ensure!(n == sessions.len() && n == gpu_caches.len(), "inkling2_loop batched step: row/session/cache count mismatch");
        let mut prev = LAST_N.load(Ordering::Relaxed);
        if let Some(l) = batch_step_line(&mut prev, n) {
            LAST_N.store(prev, Ordering::Relaxed);
            eprintln!("{l}");
        }
        let mut next_tokens = Vec::with_capacity(n);
        let mut logprobs = Vec::with_capacity(n);
        // n >= 2 with the cascade on (and within the kernel's row limit): layer-lockstep decode, so the
        // global SDP of rows sharing leading KV blocks is one cascade call, and every other application is one
        // batched step whose rows stay bitwise equal to the solo decode (C-ROWEXACT); otherwise the per-row loop below.
        if lockstep_usable(n) {
            for (i, r) in rows.iter().enumerate() {
                anyhow::ensure!(sessions[i].pos == r.pos, "inkling2_loop batched step: row {i} pos {} != session pos {}", r.pos, sessions[i].pos);
            }
            let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
            let opts: Vec<DecodeOpts> = rows
                .iter()
                .map(|r| DecodeOpts {
                    want_hidden: false,
                    mask_eos: r.mask_eos,
                    eos_id,
                    want_logprobs: r.want_logprobs,
                    top_logprobs_k: r.top_logprobs_k,
                    ..DecodeOpts::default()
                })
                .collect();
            advanced.set(true);
            let outs = super::super::driver::decode_step_inkling2_lockstep(weights, &tokens, sessions, gpu, gpu_caches, &opts)?;
            for (i, out) in outs.into_iter().enumerate() {
                let t = out.next_token.ok_or_else(|| anyhow::anyhow!("inkling2_loop batched step: row {i} produced no token"))?;
                next_tokens.push(t);
                logprobs.push(out.logprobs);
            }
            return Ok(BatchedDecodeResult { next_tokens, logprobs });
        }
        for i in 0..n {
            let r = &rows[i];
            anyhow::ensure!(sessions[i].pos == r.pos, "inkling2_loop batched step: row {i} pos {} != session pos {}", r.pos, sessions[i].pos);
            let opts = DecodeOpts {
                want_hidden: false,
                mask_eos: r.mask_eos,
                eos_id,
                want_logprobs: r.want_logprobs,
                top_logprobs_k: r.top_logprobs_k,
                ..DecodeOpts::default()
            };
            advanced.set(true);
            let out = super::super::driver::decode_step_inkling2(weights, r.token, &mut *sessions[i], gpu, Some(&mut *gpu_caches[i]), opts)?;
            let t = out.next_token.ok_or_else(|| anyhow::anyhow!("inkling2_loop batched step: row {i} produced no token"))?;
            next_tokens.push(t);
            logprobs.push(out.logprobs);
        }
        Ok(BatchedDecodeResult { next_tokens, logprobs })
    }
}

#[cfg(feature = "sycl")]
pub use device::{batched_decode_n_sessions_inkling2, cascade_global_attention, CascadeCall};

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn shared_prefix_blocks_detected() {
        let page = 64;
        let a = [5, 6, 7, 8];
        let b = [5, 6, 9, 10];
        let c = [11, 12, 13, 14];
        // partial: two leading ids shared.
        assert_eq!(shared_prefix_blocks(&[&a, &b], &[300, 300], page), 2);
        // none: first id differs.
        assert_eq!(shared_prefix_blocks(&[&a, &c], &[300, 300], page), 0);
        assert_eq!(shared_prefix_blocks(&[&a, &b, &c], &[300; 3], page), 0);
        // all: identical tables, capped by the shortest row (130 / 64 = 2 blocks).
        assert_eq!(shared_prefix_blocks(&[&a, &a], &[256, 130], page), 2);
        assert_eq!(shared_prefix_blocks(&[&a, &a], &[256, 256], page), 4);
        // single row / mismatched lens share nothing.
        assert_eq!(shared_prefix_blocks(&[&a], &[256], page), 0);
        assert_eq!(shared_prefix_blocks(&[&a, &a], &[256], page), 0);
        // log line and gate.
        assert_eq!(cascade_line(2, 3).as_deref(), Some("INKLING2-CASCADE prefix_blocks=2 n=3"));
        assert_eq!(cascade_line(0, 3), None);
        assert!(cascade_enabled_from(None) && cascade_enabled_from(Some("1")) && !cascade_enabled_from(Some("0")));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_routes_to_batched_host() {
        assert_eq!(batch_host_for(true), BatchHost::Inkling2);
        assert_eq!(batch_host_for(false), BatchHost::Qwen);
        let mut prev = 0usize;
        assert_eq!(batch_step_line(&mut prev, 2).as_deref(), Some("INKLING2-BATCH step n=2"));
        assert_eq!(batch_step_line(&mut prev, 2), None);
        assert_eq!(batch_step_line(&mut prev, 3).as_deref(), Some("INKLING2-BATCH step n=3"));
    }
}
