// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 attention host layer (WP4, plan.md section 3 item 3; RR rows q clip..Attn scale).
//!
//! Host math helpers (L2 clip, log tau, relative-position states) plus the KD2 paged call wrapper
//! with the SWA sub-chunk split of C-SLOT / RT-106. A nonzero kernel return is a forward error with
//! the code in the message; there is no fallback tier and no oneDNN route (plan.md section 11).
//!
//! Per application the forward composes (device ops outside this file noted in the WP report):
//! q/k/v projections -> K/V short conv (`forward::short_conv`, KD3) -> q: `attn_q_clip` scale then
//! L2 clip, k: L2 clip, v: unweighted RMS -> log tau on global apps -> `rel_states` from
//! `attn_rel` (clip by `attn_rel_clip`, tau on global) -> `sink` from `attn_sink_proj` -> [`sdp_paged`]
//! -> sigmoid output gate -> `wo` -> `attn_post_conv` (KD3).

use anyhow::{bail, Result};

pub const N_Q_HEADS: usize = 24;
pub const N_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
/// Relative-position state width per head (`attn_rel` = 2304 x 24*16, `attn_rel_bias` = [1024][16]).
pub const REL_DIM: usize = 16;
/// Relative-bias extent of a sliding-window application (`attn_rel_bias` rows).
pub const SWA_REL_EXTENT: usize = 1024;

/// Per-vector L2 clip: `x * min(threshold / (||x|| + 1e-6), 1)`, all in F32. `scale` (the Q path's
/// `attn_q_clip` per-channel vector) multiplies BEFORE the clip; the K path passes `None`.
pub fn l2_clip(x: &[f32], scale: Option<&[f32]>, threshold: f32) -> Vec<f32> {
    let scaled: Vec<f32> = match scale {
        Some(s) => x.iter().zip(s).map(|(a, b)| a * b).collect(),
        None => x.to_vec(),
    };
    let norm = scaled.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = (threshold / (norm + 1e-6)).min(1.0);
    scaled.iter().map(|v| v * f).collect()
}

/// Log-scaling factor of global applications: `1 + alpha * ln(max((pos + 1) / floor, 1))`.
pub fn log_tau(pos: usize, alpha: f32, floor: usize) -> f32 {
    1.0 + alpha * (((pos + 1) as f32) / floor as f32).max(1.0).ln()
}

/// Per-application tau rows `(q_tau, k_tau, rel_tau)` (RT-127, DA-16): `log_tau(pos, ..)` for q and
/// rel on global applications, ALWAYS `None` for k (plain L2 clip on K; HF:556-560, :701-711).
pub(crate) fn qkr_scales(app: &super::forward::App, pos: usize, alpha: f32, floor: usize) -> (Option<f32>, Option<f32>, Option<f32>) {
    if app.global {
        let t = log_tau(pos, alpha, floor);
        (Some(t), None, Some(t))
    } else {
        (None, None, None)
    }
}

/// Relative-bias extent of an application: `rel_extent` (config `relative_extent`) on global
/// applications, 1024 on sliding-window ones.
pub fn rel_extent(global: bool, cfg_rel_extent: usize) -> usize {
    if global {
        cfg_rel_extent
    } else {
        SWA_REL_EXTENT
    }
}

/// One KD2 call over a single layer application.
///
/// All pointers are device pointers. `rel_states` `[q_len, 24, 16]` f32 and `rel_proj`
/// `[rel_extent][16]` f32 are both null for no bias; `sink` `[q_len, 24]` f32 (null = none);
/// `window` 0 = global, else 1024. `total_pool_blocks` = physical blocks of the slot
/// (`G/16` global, `R/16` SWA).
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub struct SdpCall {
    pub q: *const u16,
    pub o: *mut u16,
    /// `[24, 128]` f32 all ones (plain SDP).
    pub norm_alpha: *const f32,
    pub kv_pool_k: *const u16,
    pub kv_pool_v: *const u16,
    pub block_table: *const i32,
    pub n_blocks_per_session: i32,
    pub total_pool_blocks: i32,
    pub rel_states: *const f32,
    pub rel_proj: *const f32,
    pub rel_extent: i32,
    pub sink: *const f32,
    pub window: i32,
}

/// Run KD2 for `q_len` tokens whose first position is `start_pos` (so `kv_len = start_pos + q_len`
/// for the whole call). A sliding-window call (`window > 0`) is split into sub-chunks of at most
/// `sub_chunk` tokens (RT-106, `KvLayout::swa_sub_chunk`) so the ring never holds fewer than
/// `window - 1 + q_len` rows; a global call goes through unsplit. The chunk's K/V must already be in
/// the pool.
///
/// # Safety
/// Pointers valid for the shapes above; `q`/`o` are `[q_len, 24, 128]` bf16.
#[cfg(feature = "sycl")]
pub unsafe fn sdp_paged(c: &SdpCall, start_pos: usize, q_len: usize, sub_chunk: usize) -> Result<()> {
    let sub = if c.window > 0 { sub_chunk.max(1) } else { q_len.max(1) };
    let mut off = 0usize;
    for n in super::kv::split_sub_chunks(q_len, sub) {
        let rc = unsafe {
            laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(
                c.q.add(off * N_Q_HEADS * HEAD_DIM),
                c.o.add(off * N_Q_HEADS * HEAD_DIM),
                c.norm_alpha,
                n as i32,
                (start_pos + off + n) as i32,
                N_Q_HEADS as i32,
                N_KV_HEADS as i32,
                c.kv_pool_k,
                c.kv_pool_v,
                c.block_table,
                super::kv::PAGE as i32,
                c.n_blocks_per_session,
                c.total_pool_blocks,
                if c.rel_states.is_null() { c.rel_states } else { c.rel_states.add(off * N_Q_HEADS * REL_DIM) },
                c.rel_proj,
                c.rel_extent,
                if c.sink.is_null() { c.sink } else { c.sink.add(off * N_Q_HEADS) },
                c.window,
            )
        };
        if rc != 0 {
            bail!("inkling2_loop: KD2 attention failed rc={rc} (q_len={n}, start_pos={})", start_pos + off);
        }
        off += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU reference of one head: scores = q.k * 1/sqrt(d) + rel bias gathered by distance (zero
    /// outside `[0, extent)`), key allowed iff `i - j < window` (0 = no window), plus the sink as an
    /// extra zero-value logit (unscaled); softmax over scores + sink, sink column dropped.
    fn attention_ref(q: &[Vec<f32>], k: &[Vec<f32>], v: &[Vec<f32>], rel_states: &[Vec<f32>], rel_proj: &[Vec<f32>], sink: Option<&[f32]>, window: usize) -> Vec<Vec<f32>> {
        let t = q.len();
        let d = q[0].len();
        let scale = 1.0 / (d as f32).sqrt();
        (0..t)
            .map(|i| {
                let mut logits = Vec::new();
                let mut js = Vec::new();
                for j in 0..=i {
                    if window > 0 && i - j >= window {
                        continue;
                    }
                    let mut s = q[i].iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f32>() * scale;
                    s += rel_bias(&rel_states[i], rel_proj, i - j);
                    logits.push(s);
                    js.push(j);
                }
                let mut mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                if let Some(s) = sink {
                    mx = mx.max(s[i]);
                }
                let ex: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
                let z: f32 = ex.iter().sum::<f32>() + sink.map_or(0.0, |s| (s[i] - mx).exp());
                let mut o = vec![0f32; d];
                for (e, &j) in ex.iter().zip(&js) {
                    for c in 0..d {
                        o[c] += e / z * v[j][c];
                    }
                }
                o
            })
            .collect()
    }

    /// Bias at distance `dist`: `rel_states . rel_proj[dist]` for `0 <= dist < extent`, else 0.
    fn rel_bias(states: &[f32], proj: &[Vec<f32>], dist: usize) -> f32 {
        if dist >= proj.len() {
            return 0.0;
        }
        states.iter().zip(&proj[dist]).map(|(a, b)| a * b).sum()
    }

    fn rnd_vec(seed: &mut u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn l2_clip_bounds_norm_and_scale_first() {
            let x = vec![30.0f32, 40.0]; // norm 50 > 22.627
            let y = l2_clip(&x, None, 22.627);
            let n = y.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((n - 22.627).abs() < 1e-3, "{n}");
            // Below threshold: untouched.
            let s = vec![0.3f32, 0.4];
            for (a, b) in l2_clip(&s, None, 22.627).iter().zip(&s) {
                assert!((a - b).abs() < 1e-6);
            }
            // Per-channel scale applies before the clip: scale [2,0] zeroes channel 1 then clips.
            let z = l2_clip(&x, Some(&[2.0, 0.0]), 22.627);
            assert!((z[0] - 22.627).abs() < 1e-3 && z[1] == 0.0);
            // Control: clipping after an unscaled path would keep channel 1.
            assert!(y[1] > 1.0);
        }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn log_tau_floor_and_growth() {
            assert_eq!(log_tau(0, 0.1, 8192), 1.0);
            assert_eq!(log_tau(8190, 0.1, 8192), 1.0); // pos+1 == floor -> ln 1
            let t = log_tau(2 * 8192 - 1, 0.1, 8192);
            assert!((t - (1.0 + 0.1 * 2f32.ln())).abs() < 1e-6);
            assert!(log_tau(100_000, 0.1, 8192) > t);
        }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qkr_scales_tau_q_rel_only() {
        use super::super::forward::App;
        let g = App { phys: 11, pass: 2, slot: 29, global: true };
        let w = App { phys: 7, pass: 2, slot: 25, global: false };
        let (q, k, r) = qkr_scales(&g, 9000, 0.1, 8192);
        let want = 1.0 + 0.1 * (9001f32 / 8192.0).ln();
        assert!((q.unwrap() - want).abs() < 1e-6 && (r.unwrap() - want).abs() < 1e-6);
        assert!(q.unwrap() > 1.0);
        assert_eq!(k, None);
        assert_eq!(qkr_scales(&w, 9000, 0.1, 8192), (None, None, None));
        assert_eq!(qkr_scales(&g, 100, 0.1, 8192), (Some(1.0), None, Some(1.0)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rel_bias_gather_zero_outside_extent() {
            let proj: Vec<Vec<f32>> = (0..3).map(|d| vec![(d + 1) as f32, 0.0]).collect();
            let st = vec![1.0f32, 5.0];
            assert_eq!(rel_bias(&st, &proj, 0), 1.0);
            assert_eq!(rel_bias(&st, &proj, 2), 3.0);
            assert_eq!(rel_bias(&st, &proj, 3), 0.0); // distance >= extent
            assert_eq!(rel_extent(false, 4096), 1024);
            assert_eq!(rel_extent(true, 4096), 4096);
            // Attention output changes when the bias is on (control).
            let mut seed = 7u64;
            let (d, r, t) = (4, 2, 5);
            let mk = |s: &mut u64, n: usize, w: usize| -> Vec<Vec<f32>> { (0..n).map(|_| rnd_vec(s, w)).collect() };
            let (q, k, v) = (mk(&mut seed, t, d), mk(&mut seed, t, d), mk(&mut seed, t, d));
            let rs = mk(&mut seed, t, r);
            let big: Vec<Vec<f32>> = (0..t).map(|d| vec![3.0 * d as f32, -3.0]).collect(); // varies with distance (a constant shift is softmax-invariant)
            let a = attention_ref(&q, &k, &v, &rs, &big, None, 0);
            let b = attention_ref(&q, &k, &v, &rs, &[], None, 0);
            assert!(a.iter().flatten().zip(b.iter().flatten()).any(|(x, y)| (x - y).abs() > 1e-4));
        }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn sink_is_extra_zero_value_logit() {
            // All scores 0, V = ones: out = T/(T+1) at row T-1 (rows 0..=T-1 attended) with sink 0.
            let (d, t) = (2, 4);
            let q = vec![vec![0f32; d]; t];
            let k = q.clone();
            let v = vec![vec![1f32; d]; t];
            let rs = vec![vec![0f32; 2]; t];
            let sink = vec![0f32; t];
            let o = attention_ref(&q, &k, &v, &rs, &[], Some(&sink), 0);
            for i in 0..t {
                let want = (i + 1) as f32 / (i + 2) as f32;
                assert!((o[i][0] - want).abs() < 1e-6, "row {i}: {}", o[i][0]);
            }
            // Very negative sink = no sink.
            let neg = vec![-1e4f32; t];
            let o2 = attention_ref(&q, &k, &v, &rs, &[], Some(&neg), 0);
            let o3 = attention_ref(&q, &k, &v, &rs, &[], None, 0);
            assert_eq!(o2, o3);
            assert!((o3[t - 1][0] - 1.0).abs() < 1e-6);
            // Window: key i-j >= window dropped.
            let mut v2 = v.clone();
            v2[0] = vec![100.0; d];
            let w = attention_ref(&q, &k, &v2, &rs, &[], None, 2);
            assert!((w[3][0] - 1.0).abs() < 1e-6); // row 3 sees keys 2,3 only
            let nw = attention_ref(&q, &k, &v2, &rs, &[], None, 0);
            assert!(nw[3][0] > 10.0);
        }
}
