// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 forward building blocks: the 48-application loop schedule (C-SLOT), attention-residual
//! block mixing, the loop controller, output mix, final softcap and the LM-head row count (C-VOCAB).
//!
//! The schedule and the math helpers are host-only and unit-tested; `conv` wraps the KD3 call on
//! device state. Weights are indexed by `phys`, state by `slot`.

use anyhow::{bail, Result};

use super::config::Inkling2Config;
use crate::model::config::ModelConfig;

/// One layer application of the loop schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct App {
    pub phys: u16,
    /// 1-based pass number.
    pub pass: u8,
    pub slot: u16,
    pub global: bool,
}

/// Total application slots the Mini schedule must produce (24 + 2 * 12, DA-15).
const N_SLOTS: usize = 48;

/// Build the application table: pass 1 walks `0..n_layers`, passes 2 and 3 walk `loop_start..loop_end`
/// only (the prelude and the postlude run once; the postlude follows the last pass).
///
/// Order of execution: prelude `0..loop_start`, then `cfg.loop_count` passes over the core, then the
/// postlude `loop_end..n_layers`. Slot = phys for pass 1, else
/// `n_phys + (pass-2)*(end-start) + (phys-start)` (slots 0..48, plan.md C-SLOT).
pub fn build_apps(cfg: &Inkling2Config) -> Result<Vec<App>> {
    let (s, e, n) = (cfg.loop_start, cfg.loop_end, cfg.n_layers);
    if !(s < e && e <= n) {
        bail!("inkling2_loop: bad loop range {s}..{e} for {n} layers");
    }
    let core = e - s;
    let passes = cfg.loop_count;
    let slots = n + passes.saturating_sub(1) * core;
    if passes == 0 || slots != N_SLOTS {
        bail!("inkling2_loop: loop.count={passes} unsupported (slots {slots} != {N_SLOTS})");
    }
    let mut apps = Vec::with_capacity(slots);
    let mk = |phys: usize, pass: usize| -> App {
        let slot = if pass == 1 { phys } else { n + (pass - 2) * core + (phys - s) };
        App { phys: phys as u16, pass: pass as u8, slot: slot as u16, global: cfg.is_global(phys) }
    };
    for p in 0..s {
        apps.push(mk(p, 1));
    }
    for pass in 1..=passes {
        for p in s..e {
            apps.push(mk(p, pass));
        }
    }
    for p in e..n {
        apps.push(mk(p, 1));
    }
    Ok(apps)
}

/// `slot_is_global[slot]` for every slot (index by `App::slot`).
pub fn slot_globals(apps: &[App]) -> Vec<bool> {
    let mut v = vec![false; apps.len()];
    for a in apps {
        v[a.slot as usize] = a.global;
    }
    v
}

/// C-VOCAB: rows the LM head computes and the length of every logits row (200058, never the padded
/// 201024 of `output.weight`).
pub fn lm_head_rows(cfg: &ModelConfig) -> usize {
    real_rows(cfg.vocab_size, cfg.inkling2.as_ref().map(|c| c.padded_vocab))
}

/// `lm_head_rows` over plain numbers; the tokenizer count caps the rows when below the padded count.
pub fn real_rows(vocab_size: usize, padded_vocab: Option<usize>) -> usize {
    match padded_vocab {
        Some(p) => vocab_size.min(p),
        None => vocab_size,
    }
}

/// Final logit softcap: `cap * tanh(x / cap)`.
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// Unweighted RMS norm (no learned scale): `x / sqrt(mean(x^2) + eps)`.
pub fn rms_unweighted(x: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / ((ms + eps as f64).sqrt());
    x.iter().map(|v| (*v as f64 * inv) as f32).collect()
}

/// Weighted RMS norm: `rms_unweighted(x) * w`.
pub fn rms_weighted(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    rms_unweighted(x, eps).iter().zip(w).map(|(a, b)| a * b).collect()
}

/// Attention-residual mix (block size 6): unweighted RMS (1e-6) of the earlier block states and the
/// current state, softmax over `states` of `dot(query, normed_i) / sqrt(n_embd)`, output = the
/// softmax-weighted sum of the normed states.
pub fn block_mix(states: &[&[f32]], query: &[f32]) -> Vec<f32> {
    let h = query.len();
    let normed: Vec<Vec<f32>> = states.iter().map(|s| rms_unweighted(s, 1e-6)).collect();
    let scale = 1.0 / (h as f64).sqrt();
    let logits: Vec<f64> = normed
        .iter()
        .map(|n| n.iter().zip(query).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale)
        .collect();
    let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
    let z: f64 = ex.iter().sum();
    let mut out = vec![0f32; h];
    for (n, e) in normed.iter().zip(&ex) {
        let p = e / z;
        for (o, v) in out.iter_mut().zip(n) {
            *o += (p * *v as f64) as f32;
        }
    }
    out
}

/// True when physical layer `phys` opens a new attention-residual block (pushes its input to the
/// block list and adds no residual).
pub fn opens_block(phys: usize, block_size: usize) -> bool {
    phys % block_size == 0
}

/// Output mix: `block_mix(blocks + cur, output_res_query)` then `output_norm` (weighted RMS).
pub fn output_mix(blocks: &[&[f32]], cur: &[f32], output_res_query: &[f32], output_norm: &[f32], eps: f32) -> Vec<f32> {
    let mut states: Vec<&[f32]> = blocks.to_vec();
    states.push(cur);
    let mixed = block_mix(&states, output_res_query);
    rms_weighted(&mixed, output_norm, eps)
}

/// Loop controller (MessageGate host reference, HF:93-97): `gate_in = [rms(cur); rms(msg)]` (2H,
/// unweighted, both inputs normed), `hid = down x gate_in` with `down[r*2H + i]` (torch `[rank][2H]`),
/// `f = tanh(forget_w hid)`, `g = tanh(gain_w hid)` with `w[j*rank + r]` (torch `[H][rank]`), result
/// `(1-f)*cur + g*msg` (DA-14).
pub fn controller(cur: &[f32], msg: &[f32], down: &[f32], forget_w: &[f32], gain_w: &[f32], rank: usize, eps: f32) -> Vec<f32> {
    let h = cur.len();
    let mut x = rms_unweighted(cur, eps);
    x.extend(rms_unweighted(msg, eps));
    let mut hid = vec![0f64; rank];
    for (r, hr) in hid.iter_mut().enumerate() {
        for (i, xi) in x.iter().enumerate() {
            *hr += *xi as f64 * down[r * 2 * h + i] as f64;
        }
    }
    (0..h)
        .map(|j| {
            let (mut f, mut g) = (0f64, 0f64);
            for (r, hr) in hid.iter().enumerate() {
                f += hr * forget_w[j * rank + r] as f64;
                g += hr * gain_w[j * rank + r] as f64;
            }
            let (f, g) = (f.tanh(), g.tanh());
            (cur[j] as f64 - f * cur[j] as f64 + g * msg[j] as f64) as f32
        })
        .collect()
}

/// Weights of one MessageGate (`down`, `forget`, `gain` in the DA-14 layout).
#[derive(Clone, Copy)]
pub(crate) struct GateW<'a> {
    pub down: &'a [f32],
    pub forget: &'a [f32],
    pub gain: &'a [f32],
    pub rank: usize,
}

impl GateW<'_> {
    pub(crate) fn apply(&self, h: &[f32], m: &[f32], eps: f32) -> Vec<f32> {
        controller(h, m, self.down, self.forget, self.gain, self.rank, eps)
    }
}

/// Messages and gates of the q/k/v streams of a loop application on passes >= 2.
pub(crate) type Gates3<'a> = (&'a [&'a [f32]; 3], &'a [GateW<'a>; 3]);

/// Global-layer input rows `[q_in, k_in, v_in]` (HF:1052, :1083-1090, :1159-1170; LC:321-356): the
/// 3-query attention-residual mix gives three rows; on passes >= 2 (`gates` Some) row j is the `h` of
/// gate j; row j then goes through its own weighted `attn_{q,k,v}_inp_norm`.
pub(crate) fn global_inputs(states: &[&[f32]], query3: &[&[f32]; 3], gates: Option<Gates3>, inp_norms: &[&[f32]; 3], eps: f32) -> [Vec<f32>; 3] {
    std::array::from_fn(|j| {
        let mut row = block_mix(states, query3[j]);
        if let Some((msgs, gw)) = gates {
            row = gw[j].apply(&row, msgs[j], eps);
        }
        rms_weighted(&row, inp_norms[j], eps)
    })
}

/// Sliding-layer input rows `[q_in, k_in, v_in]` (HF:1008-1013; RT-140, DA-17): pass 1 and non-loop
/// sliding give one row `attn_norm(h)` repeated; loop applications on passes >= 2 (`gates` Some) give
/// `row_j = attn_norm(gate_j(h, m_j))` with one shared `attn_norm` weight.
pub(crate) fn sliding_inputs(h: &[f32], gates: Option<Gates3>, attn_norm: &[f32], pass: u8, eps: f32) -> [Vec<f32>; 3] {
    match gates {
        Some((msgs, gw)) if pass >= 2 => std::array::from_fn(|j| rms_weighted(&gw[j].apply(h, msgs[j], eps), attn_norm, eps)),
        _ => {
            let r = rms_weighted(h, attn_norm, eps);
            [r.clone(), r.clone(), r]
        }
    }
}

/// KD3 call wrapper (host contract in `kd3-design.md`): the residual scale is applied inside the
/// entry from whether `dyn_taps` is null; `out` never aliases `x`; nonzero return is a forward error.
///
/// # Safety
/// All pointers are device pointers valid for the shapes passed; `state` points at
/// `slot_conv_base + channel offset` of a `[3][6656]` f32 slot.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn short_conv(
    x: *const f32, w: *const f32, dyn_taps: *const f32, state: *mut f32, out: *mut f32,
    n_tokens: i32, channels: i32, n_heads: i32,
) -> Result<()> {
    let rc = unsafe {
        laiath_kernels::elementwise::laiath_inkling2_short_conv_f32(
            x, w, dyn_taps, state, super::kv::CONV_STRIDE as i32, out, n_tokens, channels, n_heads, 4,
        )
    };
    if rc != 0 {
        bail!("inkling2_loop: short conv failed rc={rc}");
    }
    Ok(())
}

/// `short_conv` with the optional history output: `Some(hist)` (same addressing as `state`, stride
/// `CONV_STRIDE`) receives rows `[state before | x]` (`3 + n_tokens` rows, `n_tokens <= 8`); `None` is
/// exactly `short_conv`.
///
/// # Safety
/// As `short_conv`; `hist` is valid for `3 + n_tokens` rows and aliases none of the other buffers.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn short_conv_hist(
    x: *const f32, w: *const f32, dyn_taps: *const f32, state: *mut f32, out: *mut f32,
    n_tokens: i32, channels: i32, n_heads: i32, hist: Option<*mut f32>,
) -> Result<()> {
    let Some(hist) = hist else {
        return unsafe { short_conv(x, w, dyn_taps, state, out, n_tokens, channels, n_heads) };
    };
    let rc = unsafe {
        laiath_kernels::elementwise::laiath_inkling2_short_conv_hist_f32(
            x, w, dyn_taps, state, super::kv::CONV_STRIDE as i32, out, n_tokens, channels, n_heads, 4, hist,
        )
    };
    if rc != 0 {
        bail!("inkling2_loop: short conv (history) failed rc={rc}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::arch::inkling2_loop::config::tests::synthetic_gguf;

    fn cfg() -> Inkling2Config {
        Inkling2Config::from_gguf(&synthetic_gguf()).unwrap()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn app_table_slots() {
        let apps = build_apps(&cfg()).unwrap();
        assert_eq!(apps.len(), 48);
        let mut slots: Vec<u16> = apps.iter().map(|a| a.slot).collect();
        slots.sort();
        assert_eq!(slots, (0..48u16).collect::<Vec<_>>());
        // Globals: phys {5,11,17,23}, 11 and 17 across 3 passes: 2 + 2*3 = 8.
        let g: Vec<&App> = apps.iter().filter(|a| a.global).collect();
        assert_eq!(g.len(), 8);
        assert!(g.iter().all(|a| [5, 11, 17, 23].contains(&a.phys)));
        assert_eq!(apps.iter().filter(|a| a.phys == 11).count(), 3);
        assert_eq!(apps.iter().filter(|a| a.phys == 3).count(), 1);
        // Slot formula.
        for a in &apps {
            let want = if a.pass == 1 { a.phys as usize } else { 24 + (a.pass as usize - 2) * 12 + (a.phys as usize - 6) };
            assert_eq!(a.slot as usize, want);
        }
        // Execution order: prelude, 3 core passes, postlude.
        assert_eq!(apps[0].phys, 0);
        assert_eq!((apps[6].phys, apps[6].pass), (6, 1));
        assert_eq!((apps[18].phys, apps[18].pass), (6, 2));
        assert_eq!((apps[42].phys, apps[42].pass), (18, 1));
        assert_eq!(slot_globals(&apps).iter().filter(|&&g| g).count(), 8);
        // Negative control: a bad loop range is rejected.
        let mut c = cfg();
        c.loop_end = 99;
        assert!(build_apps(&c).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lm_head_rows_is_real_vocab() {
        // Synthetic config: tokenizer count 200058, output.weight rows (padded_vocab) 201024.
        let c = cfg();
        assert_eq!(c.padded_vocab, 201_024);
        let rows = real_rows(200_058, Some(c.padded_vocab));
        assert_eq!(rows, 200_058);
        let logits = vec![0f32; rows];
        assert_eq!(logits.len(), 200_058);
        // Control: the padded count would leak 966 rows.
        assert_ne!(c.padded_vocab, rows);
        // Softcap 30 stays bounded.
        assert!(softcap(1e6, 30.0) <= 30.0 && softcap(0.0, 30.0) == 0.0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn block_mix_matches_direct_formula() {
        // Deterministic pseudo-random states.
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let h = 32;
        let states: Vec<Vec<f32>> = (0..4).map(|_| (0..h).map(|_| rnd() * 3.0).collect()).collect();
        let q: Vec<f32> = (0..h).map(|_| rnd()).collect();
        let refs: Vec<&[f32]> = states.iter().map(|s| s.as_slice()).collect();
        let got = block_mix(&refs, &q);
        // Direct formula in f64.
        let normed: Vec<Vec<f64>> = states
            .iter()
            .map(|s| {
                let ms = s.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / h as f64;
                s.iter().map(|v| *v as f64 / (ms + 1e-6).sqrt()).collect()
            })
            .collect();
        let lg: Vec<f64> = normed.iter().map(|n| n.iter().zip(&q).map(|(a, b)| a * *b as f64).sum::<f64>() / (h as f64).sqrt()).collect();
        let z: f64 = lg.iter().map(|l| l.exp()).sum();
        for j in 0..h {
            let want: f64 = normed.iter().zip(&lg).map(|(n, l)| l.exp() / z * n[j]).sum();
            assert!((got[j] as f64 - want).abs() < 1e-5, "j={j}: {} vs {want}", got[j]);
        }
        // Control: a different query changes the mix.
        let q2: Vec<f32> = q.iter().map(|v| -v * 5.0).collect();
        let other = block_mix(&refs, &q2);
        assert!(got.iter().zip(&other).any(|(a, b)| (a - b).abs() > 1e-4));
        // Block opening rule.
        assert!(opens_block(0, 6) && opens_block(6, 6) && !opens_block(7, 6));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn controller_zero_weights_is_identity() {
        let h = 4;
        let rank = 2;
        let cur = vec![1.0f32, -2.0, 3.0, 0.5];
        let msg = vec![0.3f32, 0.1, -0.2, 0.9];
        let zeros = |n: usize| vec![0f32; n];
        let out = controller(&cur, &msg, &zeros(2 * h * rank), &zeros(rank * h), &zeros(rank * h), rank, 1e-6);
        assert_eq!(out, cur);
        // Control: a nonzero gain path moves the output toward msg.
        let mut gain = zeros(rank * h);
        gain.iter_mut().for_each(|v| *v = 1.0);
        let down = vec![0.5f32; 2 * h * rank];
        let out2 = controller(&cur, &msg, &down, &zeros(rank * h), &gain, rank, 1e-6);
        assert_ne!(out2, cur);
    }

    fn rnd_vec(seed: &mut u64, n: usize, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * amp
            })
            .collect()
    }

    /// Direct torch-layout gate formula (f64): down `[rank][2H]`, forget/gain `[H][rank]`.
    fn gate_direct(h: &[f32], m: &[f32], down: &[f32], fw: &[f32], gw: &[f32], rank: usize, eps: f64) -> Vec<f64> {
        let n = h.len();
        let rms = |x: &[f32]| -> Vec<f64> {
            let ms = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64;
            x.iter().map(|v| *v as f64 / (ms + eps).sqrt()).collect()
        };
        let mut x = rms(h);
        x.extend(rms(m));
        let hid: Vec<f64> = (0..rank).map(|r| (0..2 * n).map(|i| x[i] * down[r * 2 * n + i] as f64).sum()).collect();
        (0..n)
            .map(|j| {
                let f = (0..rank).map(|r| hid[r] * fw[j * rank + r] as f64).sum::<f64>().tanh();
                let g = (0..rank).map(|r| hid[r] * gw[j * rank + r] as f64).sum::<f64>().tanh();
                (1.0 - f) * h[j] as f64 + g * m[j] as f64
            })
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn controller_matches_torch_layout() {
        let (h, rank) = (6, 3);
        let mut s = 99u64;
        let (cur, msg) = (rnd_vec(&mut s, h, 2.0), rnd_vec(&mut s, h, 2.0));
        let down = rnd_vec(&mut s, 2 * h * rank, 1.0);
        let (fw, gw) = (rnd_vec(&mut s, h * rank, 1.0), rnd_vec(&mut s, h * rank, 1.0));
        let got = controller(&cur, &msg, &down, &fw, &gw, rank, 1e-6);
        let want = gate_direct(&cur, &msg, &down, &fw, &gw, rank, 1e-6);
        for j in 0..h {
            assert!((got[j] as f64 - want[j]).abs() < 1e-5, "j={j}");
        }
        // Control: the old transposed layout (down[i*rank+r], w[r*H+j]) gives a different answer.
        let tr = |w: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            let mut o = vec![0f32; w.len()];
            for a in 0..rows {
                for b in 0..cols {
                    o[b * rows + a] = w[a * cols + b];
                }
            }
            o
        };
        let (d2, f2, g2) = (tr(&down, rank, 2 * h), tr(&fw, h, rank), tr(&gw, h, rank));
        let old = controller(&cur, &msg, &d2, &f2, &g2, rank, 1e-6);
        assert!(got.iter().zip(&old).any(|(a, b)| (a - b).abs() > 1e-3));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn loop_count_required_and_drives_table() {
        use crate::model::gguf::GgufValue;
        let mut g = synthetic_gguf();
        g.metadata.remove("inkling2_loop.loop.count");
        let err = Inkling2Config::from_gguf(&g).unwrap_err();
        assert!(format!("{err:#}").contains("loop.count"), "{err:#}");
        assert_eq!(build_apps(&cfg()).unwrap().len(), 48);
        // Control: count 2 or 4 leaves a table that is not 48 slots and is rejected at load.
        for n in [2u32, 4] {
            let mut g = synthetic_gguf();
            g.metadata.insert("inkling2_loop.loop.count".into(), GgufValue::U32(n));
            let c = Inkling2Config::from_gguf(&g).unwrap();
            let e = build_apps(&c).unwrap_err();
            assert!(format!("{e:#}").contains("loop.count") && format!("{e:#}").contains("!= 48"), "{e:#}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn controller_norms_both_inputs() {
        let (h, rank) = (8, 2);
        let mut s = 5u64;
        let (cur, msg) = (rnd_vec(&mut s, h, 5.0), rnd_vec(&mut s, h, 0.3));
        let down = rnd_vec(&mut s, 2 * h * rank, 1.0);
        let (fw, gw) = (rnd_vec(&mut s, h * rank, 1.0), rnd_vec(&mut s, h * rank, 1.0));
        let got = controller(&cur, &msg, &down, &fw, &gw, rank, 1e-6);
        let want = gate_direct(&cur, &msg, &down, &fw, &gw, rank, 1e-6);
        assert!(got.iter().zip(&want).all(|(a, b)| (*a as f64 - b).abs() < 1e-5));
        // Control: a raw concat with no norm differs.
        let hid: Vec<f64> = (0..rank)
            .map(|r| cur.iter().chain(&msg).enumerate().map(|(i, v)| *v as f64 * down[r * 2 * h + i] as f64).sum())
            .collect();
        let raw: Vec<f64> = (0..h)
            .map(|j| {
                let f = (0..rank).map(|r| hid[r] * fw[j * rank + r] as f64).sum::<f64>().tanh();
                let g = (0..rank).map(|r| hid[r] * gw[j * rank + r] as f64).sum::<f64>().tanh();
                (1.0 - f) * cur[j] as f64 + g * msg[j] as f64
            })
            .collect();
        assert!(got.iter().zip(&raw).any(|(a, b)| (*a as f64 - b).abs() > 1e-3));
    }

    struct GateOwn {
        down: Vec<f32>,
        fw: Vec<f32>,
        gw: Vec<f32>,
    }

    fn mk_gates(s: &mut u64, h: usize, rank: usize) -> Vec<GateOwn> {
        (0..3)
            .map(|_| GateOwn { down: rnd_vec(s, 2 * h * rank, 1.0), fw: rnd_vec(s, h * rank, 1.0), gw: rnd_vec(s, h * rank, 1.0) })
            .collect()
    }

    fn views(g: &[GateOwn], rank: usize) -> [GateW<'_>; 3] {
        std::array::from_fn(|j| GateW { down: &g[j].down, forget: &g[j].fw, gain: &g[j].gw, rank })
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn global_inputs_three_rows() {
        let (h, rank, eps) = (8usize, 2usize, 1e-6f32);
        let mut s = 21u64;
        let st: Vec<Vec<f32>> = (0..3).map(|_| rnd_vec(&mut s, h, 3.0)).collect();
        let states: Vec<&[f32]> = st.iter().map(|v| v.as_slice()).collect();
        let q3: Vec<Vec<f32>> = (0..3).map(|_| rnd_vec(&mut s, h, 2.0)).collect();
        let q3r: [&[f32]; 3] = [&q3[0], &q3[1], &q3[2]];
        let norms: Vec<Vec<f32>> = (0..3).map(|_| rnd_vec(&mut s, h, 1.0).iter().map(|v| v + 1.5).collect()).collect();
        let nr: [&[f32]; 3] = [&norms[0], &norms[1], &norms[2]];
        // Pass 1: three distinct rows = inp_norm_j(block_mix(q_j)).
        let r1 = global_inputs(&states, &q3r, None, &nr, eps);
        for j in 0..3 {
            let want = rms_weighted(&block_mix(&states, q3r[j]), nr[j], eps);
            assert!(r1[j].iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        assert!(r1[0].iter().zip(&r1[1]).any(|(a, b)| (a - b).abs() > 1e-3));
        // Pass 2: gate j consumes row j and message j, then the row's own inp norm.
        let g = mk_gates(&mut s, h, rank);
        let gv = views(&g, rank);
        let msgs: Vec<Vec<f32>> = (0..3).map(|_| rnd_vec(&mut s, h, 1.0)).collect();
        let mr: [&[f32]; 3] = [&msgs[0], &msgs[1], &msgs[2]];
        let r2 = global_inputs(&states, &q3r, Some((&mr, &gv)), &nr, eps);
        for j in 0..3 {
            let hj = block_mix(&states, q3r[j]);
            let gd = gate_direct(&hj, mr[j], &g[j].down, &g[j].fw, &g[j].gw, rank, eps as f64);
            let gf: Vec<f32> = gd.iter().map(|v| *v as f32).collect();
            let want = rms_weighted(&gf, nr[j], eps);
            assert!(r2[j].iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5), "row {j}");
        }
        // Control: one shared row (query 0) for q/k/v differs from the 3-row result.
        let shared = rms_weighted(&block_mix(&states, q3r[0]), nr[1], eps);
        assert!(r1[1].iter().zip(&shared).any(|(a, b)| (a - b).abs() > 1e-3));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn sliding_inputs_three_rows() {
        let (h, rank, eps) = (8usize, 2usize, 1e-6f32);
        let mut s = 77u64;
        let cur = rnd_vec(&mut s, h, 3.0);
        let norm: Vec<f32> = rnd_vec(&mut s, h, 1.0).iter().map(|v| v + 1.5).collect();
        let g = mk_gates(&mut s, h, rank);
        let gv = views(&g, rank);
        let msgs: Vec<Vec<f32>> = (0..3).map(|_| rnd_vec(&mut s, h, 1.0)).collect();
        let mr: [&[f32]; 3] = [&msgs[0], &msgs[1], &msgs[2]];
        let p2 = sliding_inputs(&cur, Some((&mr, &gv)), &norm, 2, eps);
        for j in 0..3 {
            let gd = gate_direct(&cur, mr[j], &g[j].down, &g[j].fw, &g[j].gw, rank, eps as f64);
            let gf: Vec<f32> = gd.iter().map(|v| *v as f32).collect();
            let want = rms_weighted(&gf, &norm, eps);
            assert!(p2[j].iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "row {j}");
        }
        // Pass 1: one row attn_norm(h) repeated, even when gates are supplied.
        let p1 = sliding_inputs(&cur, Some((&mr, &gv)), &norm, 1, eps);
        let one = rms_weighted(&cur, &norm, eps);
        assert!(p1.iter().all(|r| *r == one));
        // Control: the one-row version differs from the pass-2 rows.
        assert!(p2.iter().all(|r| r.iter().zip(&one).any(|(a, b)| (a - b).abs() > 1e-3)));
    }
}
