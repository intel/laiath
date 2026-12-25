// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host f32 references of every DSpine numeric step (no GPU, no `sycl`).
//!
//! These are the unit-test oracles of the device kernels and of the round
//! wiring, and they carry the integer helpers the round driver uses
//! (`dspine_accept`, `dspine_round_width`, `dspine_cut`, `dspine_width`).
//!
//! Rounding points follow `dspine_mlx/bridge.py` (`DSpineBridge.__call__`,
//! `build_serial_tables`) and `dspine_mlx/propose.py` (`greedy`, `_chain`).
//! Every value that the reference rounds to bf16 is stored as an `f32` that
//! holds the bf16 value; weights passed in are taken as already bf16-exact.
//! Bridge rounding points: layer sum, normalised row, read-GEMM result
//! (`projected`), code, packed q/s/v, message, write-GEMM result (`delta`),
//! stream out, next-norm outputs.

use half::bf16;

/// `np.finfo(float32).tiny`, the clamp under the row RMS square root.
pub const F32_TINY: f32 = 1.175_494_4e-38;

#[inline]
fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Dimensions of one bridge write: `t` rows (anchor row 0 + block), hidden
/// `h`, code size `c`, rank `r`.
#[derive(Clone, Copy, Debug)]
pub struct BridgeDims {
    pub t: usize,
    pub h: usize,
    pub c: usize,
    pub r: usize,
}

/// Pre-write state kept for the refinement (`stash` in the python bridge).
#[derive(Clone, Debug)]
pub struct BridgeStash {
    /// bf16 `[T,H]`.
    pub raw: Vec<f32>,
    /// f32 `[T]`.
    pub rms: Vec<f32>,
    /// bf16 `[T,3R]` (q | s | v).
    pub packed: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct BridgeRef {
    /// bf16 `[T,H]`, the next layer's input norm of `out`.
    pub normed: Vec<f32>,
    /// bf16 `[T,H]`, the stream after the write.
    pub out: Vec<f32>,
    pub stash: BridgeStash,
}

/// One bridge write (`bridge.py:104-163`).
///
/// `raw` `[T,H]` is the layer sum; `read_w` `[C,H]`; `anchor_code` `[C]` is the
/// dequantised codebook row of the anchor token; `packed_w` `[3R,C]`;
/// `gate_b` `[R]`; `write_w` `[H,R]`; `next_norm_w` `[H]`.
/// `rms_eps` is the next norm's eps (inside the rsqrt); `bridge_eps` is the
/// bridge eps (added to the RMS and to the code norm).
#[allow(clippy::too_many_arguments)]
pub fn dspine_bridge_ref(
    raw: &[f32],
    read_w: &[f32],
    anchor_code: &[f32],
    packed_w: &[f32],
    gate_b: &[f32],
    write_w: &[f32],
    next_norm_w: &[f32],
    rms_eps: f32,
    bridge_eps: f32,
    dims: BridgeDims,
) -> BridgeRef {
    let BridgeDims { t, h, c, r } = dims;
    assert_eq!(raw.len(), t * h);
    assert_eq!(read_w.len(), c * h);
    assert_eq!(anchor_code.len(), c);
    assert_eq!(packed_w.len(), 3 * r * c);
    assert_eq!(gate_b.len(), r);
    assert_eq!(write_w.len(), h * r);
    assert_eq!(next_norm_w.len(), h);
    let sqrt_c = (c as f32).sqrt();

    let f: Vec<f32> = raw.iter().map(|&x| bf(x)).collect();
    let mut rms = vec![0f32; t];
    let mut codes = vec![0f32; t * c];
    for ti in 0..t {
        let row = &f[ti * h..(ti + 1) * h];
        let ms = row.iter().map(|x| x * x).sum::<f32>() / h as f32;
        rms[ti] = ms.max(F32_TINY).sqrt();
        let normalized: Vec<f32> = row.iter().map(|&x| bf(x / (rms[ti] + bridge_eps))).collect();
        let mut projected = vec![0f32; c];
        for ci in 0..c {
            // bf16 x bf16 matmul returns bf16 (bridge.py:116-118).
            projected[ci] = bf((0..h).map(|hi| normalized[hi] * read_w[ci * h + hi]).sum());
        }
        let pn = projected.iter().map(|x| x * x).sum::<f32>().sqrt();
        for ci in 0..c {
            codes[ti * c + ci] = bf(sqrt_c * projected[ci] / (pn + bridge_eps));
        }
    }
    // Row 0 is the anchor: its code is the (scaled) codebook row.
    for ci in 0..c {
        codes[ci] = bf(sqrt_c * anchor_code[ci]);
    }

    let mut packed = vec![0f32; t * 3 * r];
    for ti in 0..t {
        for j in 0..3 * r {
            let acc: f32 = (0..c).map(|ci| codes[ti * c + ci] * packed_w[j * c + ci]).sum();
            packed[ti * 3 * r + j] = bf(acc);
        }
    }

    // message row 0 = 0; row t>=1 = bf16(gate(q[t] + s[t-1] + b) * v[t-1]).
    let mut message = vec![0f32; t * r];
    for ti in 1..t {
        for ri in 0..r {
            let q = packed[ti * 3 * r + ri];
            let s = packed[(ti - 1) * 3 * r + r + ri];
            let v = packed[(ti - 1) * 3 * r + 2 * r + ri];
            message[ti * r + ri] = bf(sigmoid(q + s + gate_b[ri]) * v);
        }
    }

    let mut out = vec![0f32; t * h];
    let mut normed = vec![0f32; t * h];
    for ti in 0..t {
        for hi in 0..h {
            // bf16 x bf16 matmul returns bf16 (bridge.py:147-149).
            let delta: f32 = bf((0..r).map(|ri| message[ti * r + ri] * write_w[hi * r + ri]).sum());
            let not_anchor = if ti == 0 { 0.0 } else { 1.0 };
            out[ti * h + hi] = bf(f[ti * h + hi] + (rms[ti] * delta) * not_anchor);
        }
        let x = &out[ti * h..(ti + 1) * h];
        let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / h as f32 + rms_eps).sqrt();
        for hi in 0..h {
            let y = bf(x[hi] * inv);
            normed[ti * h + hi] = bf(y * next_norm_w[hi]);
        }
    }

    BridgeRef { normed, out, stash: BridgeStash { raw: f, rms, packed } }
}

/// Vocabulary-wide refinement tables (`bridge.py:166-219`).
/// `head_rows` `[V,H]`, `norm_w` `[H]`, `write_w` `[H,R]`, `pv_w` `[2R,C]`
/// (`[pred_gate; prev]`), `codebook` `[V,C]`. Returns bf16 `TG [V,R]` and
/// `TSV [V,2R]` (cols `[0,R)` = pred-gate part, `[R,2R)` = value part).
#[allow(clippy::too_many_arguments)] // host oracle mirrors the device kernel argument list
pub fn dspine_tables_ref(
    head_rows: &[f32],
    norm_w: &[f32],
    write_w: &[f32],
    pv_w: &[f32],
    codebook: &[f32],
    v: usize,
    h: usize,
    r: usize,
    c: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(head_rows.len(), v * h);
    assert_eq!(norm_w.len(), h);
    assert_eq!(write_w.len(), h * r);
    assert_eq!(pv_w.len(), 2 * r * c);
    assert_eq!(codebook.len(), v * c);
    let sqrt_c = (c as f32).sqrt();
    let mut tg = vec![0f32; v * r];
    let mut tsv = vec![0f32; v * 2 * r];
    for vi in 0..v {
        let scaled: Vec<f32> = (0..h).map(|hi| bf(head_rows[vi * h + hi] * norm_w[hi])).collect();
        for ri in 0..r {
            let acc: f32 = (0..h).map(|hi| scaled[hi] * write_w[hi * r + ri]).sum();
            tg[vi * r + ri] = bf(acc);
        }
        let cb: Vec<f32> = (0..c).map(|ci| bf(sqrt_c * codebook[vi * c + ci])).collect();
        for j in 0..2 * r {
            let acc: f32 = (0..c).map(|ci| cb[ci] * pv_w[j * c + ci]).sum();
            tsv[vi * 2 * r + j] = bf(acc);
        }
    }
    (tg, tsv)
}

/// Greedy chain of the serial-table refinement (`propose.py:191-216`, `_chain`).
///
/// `raw` `[n,H]`, `rms` `[n]`, `q` `[n,R]` are the stash rows `[1..]`;
/// `cand` `[n,K]` (K ids per row, ascending in score); `head_rows_of_cand`
/// `[n,K,H]` the target head rows of `cand`; `tg` is the full `TG [V,R]`,
/// `tsv` the full `TSV [V,2R]` (gathered here by `cand` / the sender ids);
/// `anchor` the id feeding row 0. Ties keep the lowest candidate index.
/// `first_exact` must equal `n_layers - 1` (serial_table refines the last
/// layer's write only), else `Err`.
#[allow(clippy::too_many_arguments)]
pub fn dspine_refine_ref(
    raw: &[f32],
    rms: &[f32],
    q: &[f32],
    cand: &[u32],
    head_rows_of_cand: &[f32],
    norm_w: &[f32],
    tg: &[f32],
    tsv: &[f32],
    gate_b: &[f32],
    anchor: u32,
    k: usize,
    r: usize,
    first_exact: usize,
    n_layers: usize,
) -> Result<Vec<u32>, String> {
    if n_layers == 0 || first_exact != n_layers - 1 {
        return Err(format!(
            "dspine refine: first_exact={first_exact} must equal n_layers-1 (n_layers={n_layers}); \
             serial_table refines the last write only"
        ));
    }
    let h = norm_w.len();
    if k == 0 || cand.is_empty() || cand.len() % k != 0 {
        return Err("dspine refine: cand length must be a nonzero multiple of k".into());
    }
    let n = cand.len() / k;
    if raw.len() != n * h
        || rms.len() != n
        || q.len() != n * r
        || head_rows_of_cand.len() != n * k * h
        || gate_b.len() != r
    {
        return Err("dspine refine: shape mismatch".into());
    }

    // idx[i][kk]: best candidate of row i given sender slot kk.
    let mut idx = vec![0usize; n * k];
    for i in 0..n {
        let base: Vec<f32> = (0..k)
            .map(|kp| {
                (0..h)
                    .map(|hi| (raw[i * h + hi] * norm_w[hi]) * head_rows_of_cand[(i * k + kp) * h + hi])
                    .sum()
            })
            .collect();
        for kk in 0..k {
            let sid = if i == 0 { anchor } else { cand[(i - 1) * k + kk] } as usize;
            let m: Vec<f32> = (0..r)
                .map(|ri| {
                    sigmoid(q[i * r + ri] + tsv[sid * 2 * r + ri] + gate_b[ri]) * tsv[sid * 2 * r + r + ri]
                })
                .collect();
            let mut best = f32::NEG_INFINITY;
            let mut best_k = 0usize;
            for kp in 0..k {
                let tgc = cand[i * k + kp] as usize;
                let s: f32 = (0..r).map(|ri| m[ri] * tg[tgc * r + ri]).sum();
                let score = base[kp] + rms[i] * s;
                if score > best {
                    best = score;
                    best_k = kp;
                }
            }
            idx[i * k + kk] = best_k;
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut j = idx[0];
    for i in 0..n {
        out.push(cand[i * k + j]);
        if i + 1 < n {
            j = idx[(i + 1) * k + j];
        }
    }
    Ok(out)
}

/// Longest prefix where the draft token equals the target's posterior
/// (`dflash2.rs:1296-1303`).
pub fn dspine_accept(chosen: &[u32], posterior: &[u32]) -> usize {
    chosen.iter().zip(posterior).take_while(|(a, b)| a == b).count()
}

/// Width of the next round: `min(width, remaining + 1)`.
pub fn dspine_round_width(width: usize, remaining: usize) -> usize {
    width.min(remaining + 1)
}

/// Cut the accepted tokens of a round: at most `max_left` tokens are kept and
/// the first stop token (kept itself) ends the round. Returns
/// `(kept_len, stop_hit)`; `stop_hit` is true only when a stop token was kept.
pub fn dspine_cut(accepted: &[u32], stop_ids: &[u32], max_left: usize) -> (usize, bool) {
    let n = accepted.len().min(max_left);
    match accepted[..n].iter().position(|t| stop_ids.contains(t)) {
        Some(i) => (i + 1, true),
        None => (n, false),
    }
}

/// AR EOS-mask parity (the greedy AR decode masks EOS while fewer than `mask_min`
/// tokens are generated, `state.rs` decode fast path, `LAIATH_EOS_MASK_MIN_TOKENS`):
/// number of leading verify rows whose prediction the AR path makes with EOS masked.
/// Row `j` predicts the token after `generated + j` generated tokens.
pub fn dspine_eos_masked_rows(generated: usize, mask_min: usize, m: usize) -> usize {
    mask_min.saturating_sub(generated).min(m)
}

/// Argmax of one logits row with `skip` excluded (lowest index wins a tie).
pub fn dspine_argmax_excluding(row: &[f32], skip: u32) -> u32 {
    let mut best = (usize::MAX, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if i as u32 != skip && (best.0 == usize::MAX || v > best.1) {
            best = (i, v);
        }
    }
    best.0 as u32
}

/// Verify width from the config value: 0 = default 16; 4, 8, 12, 16 are valid.
pub fn dspine_width(cfg: u32) -> Result<usize, String> {
    match cfg {
        0 => Ok(16),
        4 | 8 | 12 | 16 => Ok(cfg as usize),
        _ => Err(format!("dspine_width: {cfg} is not one of 0 (default 16), 4, 8, 12, 16")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f64, what: &str) {
        let tol = 0.05 + 0.05 * b.abs();
        assert!((a as f64 - b).abs() <= tol, "{what}: got {a}, want {b}");
    }

    fn w(i: usize, j: usize) -> f32 {
        (((i * 7 + j * 3) % 9) as f32 - 4.0) * 0.125
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn bridge_rows() {
        let d = BridgeDims { t: 3, h: 8, c: 4, r: 2 };
        let (t, h, c, r) = (d.t, d.h, d.c, d.r);
        let mut raw = vec![0f32; t * h];
        for ti in [0usize, 2] {
            for hi in 0..h {
                raw[ti * h + hi] = (((ti * 5 + hi * 3) % 7) as f32 - 3.0) * 0.25;
            }
        }
        // row 1 stays all-zero: exercises the RMS clamp.
        let read_w: Vec<f32> = (0..c * h).map(|x| w(x / h, x % h)).collect();
        let anchor_code = vec![0.5f32, -0.25, 0.75, 0.125];
        let packed_w: Vec<f32> = (0..3 * r * c).map(|x| w(x / c + 1, x % c)).collect();
        let gate_b = vec![0.125f32, -0.25];
        let write_w: Vec<f32> = (0..h * r).map(|x| w(x / r + 2, x % r)).collect();
        let nn_w = vec![1.0f32; h];
        let (rms_eps, beps) = (1e-6f32, 1e-6f32);
        let o = dspine_bridge_ref(&raw, &read_w, &anchor_code, &packed_w, &gate_b, &write_w, &nn_w, rms_eps, beps, d);

        // anchor row: message 0 and not_anchor 0 -> out row 0 == raw row 0 exactly.
        for (hi, &x) in raw.iter().enumerate().take(h) {
            assert_eq!(o.out[hi], bf(x), "anchor row unchanged");
        }
        // rms clamp row: finite, positive, tiny; out row 1 ~ 0.
        assert!(o.stash.rms[1] > 0.0 && o.stash.rms[1].is_finite() && o.stash.rms[1] < 1e-18);
        for hi in 0..h {
            assert!(o.out[h + hi].abs() < 1e-6 && o.normed.iter().all(|x| x.is_finite()));
        }
        // f64 oracle without bf16 rounding.
        let f: Vec<f64> = raw.iter().map(|&x| x as f64).collect();
        let sc = (c as f64).sqrt();
        let mut packed = vec![0f64; t * 3 * r];
        let mut rmsv = vec![0f64; t];
        for ti in 0..t {
            let ms = (0..h).map(|hi| f[ti * h + hi].powi(2)).sum::<f64>() / h as f64;
            rmsv[ti] = ms.sqrt().max(1e-19);
            let nrm: Vec<f64> = (0..h).map(|hi| f[ti * h + hi] / (rmsv[ti] + 1e-6)).collect();
            let proj: Vec<f64> = (0..c)
                .map(|ci| (0..h).map(|hi| nrm[hi] * read_w[ci * h + hi] as f64).sum())
                .collect();
            let pn = proj.iter().map(|x| x * x).sum::<f64>().sqrt();
            let codes: Vec<f64> = (0..c)
                .map(|ci| if ti == 0 { sc * anchor_code[ci] as f64 } else { sc * proj[ci] / (pn + 1e-6) })
                .collect();
            for j in 0..3 * r {
                packed[ti * 3 * r + j] = (0..c).map(|ci| codes[ci] * packed_w[j * c + ci] as f64).sum();
            }
        }
        for ti in 0..t {
            close(o.stash.rms[ti], rmsv[ti], "rms");
            for j in 0..3 * r {
                close(o.stash.packed[ti * 3 * r + j], packed[ti * 3 * r + j], "packed");
            }
        }
        for ti in 1..t {
            let msg: Vec<f64> = (0..r)
                .map(|ri| {
                    let z = packed[ti * 3 * r + ri] + packed[(ti - 1) * 3 * r + r + ri] + gate_b[ri] as f64;
                    packed[(ti - 1) * 3 * r + 2 * r + ri] / (1.0 + (-z).exp())
                })
                .collect();
            for hi in 0..h {
                let delta: f64 = (0..r).map(|ri| msg[ri] * write_w[hi * r + ri] as f64).sum();
                close(o.out[ti * h + hi], f[ti * h + hi] + rmsv[ti] * delta, "out");
            }
        }

        // Write-GEMM rounding row (bridge.py:147-149): t=2, h=c=r=1, hand-checked.
        // row 1: f=-3, rms=3, code=-1; message = bf(0.5 * v0) = 1+2^-7; write_w = 1+2^-7;
        // delta = 1+2^-6+2^-14 -> bf16 1+2^-6. out = bf(-3 + 3*bf(delta)) = 0.046875;
        // the unrounded delta would give bf(0.047058..) = 0.04711914.
        let d1 = BridgeDims { t: 2, h: 1, c: 1, r: 1 };
        let o1 = dspine_bridge_ref(
            &[1.0, -3.0], &[1.0], &[1.0], &[0.0, 0.0, 2.015625], &[0.0], &[1.0078125], &[1.0], 1e-6, 1e-6, d1,
        );
        assert_eq!(o1.stash.rms[1], 3.0);
        assert_eq!(o1.stash.packed[3 + 2], -2.015625, "code of row 1 is -1");
        assert_eq!(o1.out[0], 1.0, "anchor row unchanged");
        assert_eq!(o1.out[1], 0.046875, "write-GEMM result rounds to bf16 before rms * delta");

        // Read-GEMM rounding row (bridge.py:116-118): t=2, h=2, c=2, r=1.
        // row 1: raw [1,1] -> rms 1, normalized [1,1]; read_w [C,H] = [[1,1],[1.0078125,1.25]] ->
        // projected [2, 2.2578125], bf16 [2, 2.25]. packed_w picks code0, code1 into packed[3], packed[4].
        // Rounded: 0.94140625 / 1.0546875; the unrounded projected would give 0.9375 / 1.0625.
        let d2 = BridgeDims { t: 2, h: 2, c: 2, r: 1 };
        let o2 = dspine_bridge_ref(
            &[1.0, 1.0, 1.0, 1.0],
            &[1.0, 1.0, 1.0078125, 1.25],
            &[1.0, 1.0],
            &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            &[0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            1e-6,
            1e-6,
            d2,
        );
        assert_eq!(o2.stash.packed[3], 0.94140625, "read-GEMM result rounds to bf16 (bridge.py:116-118)");
        assert_eq!(o2.stash.packed[4], 1.0546875, "read-GEMM result rounds to bf16 (bridge.py:116-118)");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn tables_rows() {
        let (v, h, r, c) = (5usize, 4usize, 2usize, 3usize);
        let mut head = vec![0f32; v * h];
        head[..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        let norm_w = [1.1f32, 1.0, 1.0, 1.0];
        let write_w = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]; // [H=4,R=2]
        let pv_w = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]; // [4,3]
        let mut cb = vec![0f32; v * c];
        cb[0] = 1.0; // v0 = [1,0,0]
        cb[c + 1] = 2.0; // v1 = [0,2,0]
        cb[2 * c..3 * c].copy_from_slice(&[1.0, 1.0, 1.0]); // v2
        let (tg, tsv) = dspine_tables_ref(&head, &norm_w, &write_w, &pv_w, &cb, v, h, r, c);
        // TG[0] = bf16([bf16(1.1)=1.1015625, 2, 3, 4] @ write_w) = [4.09375 (4.1015625 rounded), 5].
        assert_eq!(&tg[0..2], &[4.09375, 5.0]);
        assert!(tg[2..].iter().all(|&x| x == 0.0));
        // TSV: bf16(sqrt3)=1.734375, bf16(2 sqrt3)=3.46875, row v2 sum 5.203125 ties to even 5.1875.
        assert_eq!(&tsv[0..4], &[1.734375, 0.0, 0.0, 1.734375]);
        assert_eq!(&tsv[4..8], &[0.0, 3.46875, 0.0, 3.46875]);
        assert_eq!(&tsv[8..12], &[1.734375, 1.734375, 1.734375, 5.1875]);
        assert!(tsv[12..].iter().all(|&x| x == 0.0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn refine_rows() {
        // V=6, H=1, R=1, n=4, K=3; tvg = 0, q = 0, gate_b = 0 -> gate = 0.5.
        let (k, r) = (3usize, 1usize);
        let cand: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0];
        let hv = [1.0f32, 1.0, 0.0, 2.0, 0.0, 0.0];
        let head: Vec<f32> = cand.iter().map(|&c| hv[c as usize]).collect();
        let g = [0.0f32, 0.0, 4.0, 0.0, 4.0, 0.0];
        let tvv = [2.0f32, 0.0, 0.0, 0.0, 2.0, 0.0];
        let tg: Vec<f32> = g.to_vec();
        let mut tsv = vec![0f32; 6 * 2];
        for vi in 0..6 {
            tsv[vi * 2 + 1] = tvv[vi];
        }
        let raw = [1.0f32; 4];
        let rms = [1.0f32; 4];
        let q = [0.0f32; 4];
        let run = |first_exact, n_layers| {
            dspine_refine_ref(&raw, &rms, &q, &cand, &head, &[1.0], &tg, &tsv, &[0.0], 5, k, r, first_exact, n_layers)
        };
        // row0 tie base [1,1,0] -> lowest index 0 (token 0); row1 sender slot 0 raises
        // candidate 1 -> 4; row2 sender slot 1 raises candidate 1 -> 2; row3 base -> index 2 -> 0.
        assert_eq!(run(4, 5).unwrap(), vec![0, 4, 2, 0]);
        assert!(run(3, 5).is_err());
        assert!(run(0, 0).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn accept_cut_rows() {
        assert_eq!(dspine_accept(&[1, 2, 3], &[1, 2, 3, 9]), 3);
        assert_eq!(dspine_accept(&[1, 2, 3], &[1, 5, 3]), 1);
        assert_eq!(dspine_accept(&[1, 2], &[7, 2]), 0);
        assert_eq!(dspine_accept(&[], &[1]), 0);

        assert_eq!(dspine_round_width(16, 100), 16);
        assert_eq!(dspine_round_width(16, 5), 6);
        assert_eq!(dspine_round_width(8, 0), 1);

        let stop = [99u32];
        assert_eq!(dspine_cut(&[99, 1, 2], &stop, 10), (1, true)); // stop at index 0
        assert_eq!(dspine_cut(&[1, 99, 2], &stop, 10), (2, true)); // mid
        assert_eq!(dspine_cut(&[1, 2, 99], &stop, 10), (3, true)); // last
        assert_eq!(dspine_cut(&[1, 2, 3], &stop, 10), (3, false)); // none
        assert_eq!(dspine_cut(&[1, 2, 3], &stop, 2), (2, false)); // max cut
        assert_eq!(dspine_cut(&[1, 2, 99], &stop, 2), (2, false)); // stop beyond the max cut
        assert_eq!(dspine_cut(&[1, 99, 3], &stop, 2), (2, true)); // stop at the max boundary
        assert_eq!(dspine_cut(&[1, 2], &stop, 0), (0, false));

        // AR EOS mask parity: anchor counted (generated >= 1), mask_min 4.
        assert_eq!(dspine_eos_masked_rows(1, 4, 16), 3);
        assert_eq!(dspine_eos_masked_rows(3, 4, 16), 1);
        assert_eq!(dspine_eos_masked_rows(4, 4, 16), 0);
        assert_eq!(dspine_eos_masked_rows(9, 4, 16), 0);
        assert_eq!(dspine_eos_masked_rows(1, 4, 2), 2);
        assert_eq!(dspine_eos_masked_rows(1, 0, 16), 0);
        assert_eq!(dspine_argmax_excluding(&[0.1, 5.0, 3.0, 3.0], 1), 2); // tie -> lowest index
        assert_eq!(dspine_argmax_excluding(&[0.1, 5.0, 3.0], 0), 1);
        assert_eq!(dspine_argmax_excluding(&[-2.0, -1.0], 1), 0);

        assert_eq!(dspine_width(0), Ok(16));
        for ok in [4u32, 8, 12, 16] {
            assert_eq!(dspine_width(ok), Ok(ok as usize));
        }
        assert!(dspine_width(5).is_err());
        assert!(dspine_width(32).is_err());
    }
}
