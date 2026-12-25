// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MiniCPM5 router predictor (side GGUF `minicpm5_predictor`), task `11-30-minicpm5-s5-predictor`.
//!
//! For target block b in `first..=last`:
//! `score_b(t) = sigmoid(W_pred_b @ ffn_norm[b-1](t) + W_prev_b @ ffn_norm[b](t-1)) + bias_b`,
//! predicted set = top-16. Everything except `PredictorDevice` is host only (no feature gate).
//! The prefetch hook is out of scope: this module only loads, scores and counts hits.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use anyhow::{anyhow, bail, Result};

use super::gguf::GgufFile;

/// Hidden size the predictor is trained for (also the GGML fastest axis of every weight).
pub const N_EMBD: usize = 2048;
/// Routed expert count.
pub const N_EXPERT: usize = 160;
/// Experts selected per token.
pub const TOP_K: usize = 16;
/// Hit rate of a uniformly random 16-of-160 set.
pub const CHANCE: f64 = TOP_K as f64 / N_EXPERT as f64;

/// Target model dims the predictor must match (C-DIMS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetDims {
    pub n_embd: usize,
    pub n_expert: usize,
    pub top_k: usize,
    pub first_moe_block: usize,
    pub n_blocks: usize,
}

/// The predictor KV values; `None` = key missing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredictorMeta {
    pub arch: Option<String>,
    pub input_mode: Option<String>,
    pub n_embd: Option<u32>,
    pub n_expert: Option<u32>,
    pub top_k: Option<u32>,
    pub layer_offset: Option<u32>,
    pub first_target_block: Option<u32>,
    pub last_target_block: Option<u32>,
}

impl PredictorMeta {
    pub fn from_gguf(g: &GgufFile) -> Self {
        let s = |k: &str| g.get_str(k).ok().map(|v| v.to_string());
        let u = |k: &str| g.get_u32(k).ok();
        Self {
            arch: s("general.architecture"),
            input_mode: s("predictor.input_mode"),
            n_embd: u("predictor.n_embd"),
            n_expert: u("predictor.n_expert"),
            top_k: u("predictor.top_k"),
            layer_offset: u("predictor.layer_offset"),
            first_target_block: u("predictor.first_target_block"),
            last_target_block: u("predictor.last_target_block"),
        }
    }
}

fn mismatch(key: &str, file: String, target: String) -> anyhow::Error {
    anyhow!("predictor mismatch: {key} file={file} target={target}")
}

fn check_u32(key: &str, file: Option<u32>, target: usize) -> Result<()> {
    match file {
        Some(v) if v as usize == target => Ok(()),
        Some(v) => Err(mismatch(key, v.to_string(), target.to_string())),
        None => Err(mismatch(key, "missing".into(), target.to_string())),
    }
}

/// C-DIMS refusal matrix. The error is `predictor mismatch: <key> file=<v> target=<v>`.
pub fn validate(meta: &PredictorMeta, t: &TargetDims) -> Result<()> {
    match meta.arch.as_deref() {
        Some("minicpm5_predictor") => {}
        Some(v) => return Err(mismatch("general.architecture", v.into(), "minicpm5_predictor".into())),
        None => return Err(mismatch("general.architecture", "missing".into(), "minicpm5_predictor".into())),
    }
    match meta.input_mode.as_deref() {
        Some("current_previous") => {}
        Some(v) => return Err(mismatch("input_mode", v.into(), "current_previous".into())),
        None => return Err(mismatch("input_mode", "missing".into(), "current_previous".into())),
    }
    check_u32("n_embd", meta.n_embd, t.n_embd)?;
    check_u32("n_expert", meta.n_expert, t.n_expert)?;
    check_u32("top_k", meta.top_k, t.top_k)?;
    check_u32("layer_offset", meta.layer_offset, 1)?;
    check_u32("first_target_block", meta.first_target_block, t.first_moe_block)?;
    check_u32("last_target_block", meta.last_target_block, t.n_blocks.saturating_sub(1))?;
    // The module's layout and kernels are fixed at 2048 / 160 / 16.
    if t.n_embd != N_EMBD || t.n_expert != N_EXPERT || t.top_k != TOP_K {
        bail!(
            "predictor mismatch: dims file={}x{}x{} target={}x{}x{}",
            N_EMBD, N_EXPERT, TOP_K, t.n_embd, t.n_expert, t.top_k
        );
    }
    Ok(())
}

/// Read one F32 tensor of exactly `dims` from the file (own ungated reader).
fn read_f32_tensor(g: &GgufFile, file: &mut File, name: &str, dims: &[u64]) -> Result<Vec<f32>> {
    let info = g.tensor_info(name).ok_or_else(|| anyhow!("tensor {name}: not found"))?;
    if info.dtype != 0 {
        bail!("tensor {name}: dtype {} is not F32", info.dtype_name());
    }
    if info.dims.as_slice() != dims {
        bail!("tensor {name}: dims {:?} != expected {:?}", info.dims, dims);
    }
    let n: usize = dims.iter().map(|&d| d as usize).product();
    file.seek(SeekFrom::Start(g.tensor_data_offset(info)))?;
    let mut bytes = vec![0u8; n * 4];
    file.read_exact(&mut bytes)
        .map_err(|e| anyhow!("tensor {name}: read failed: {e}"))?;
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Predictor weights on the host, f32 (C-LAYOUT): block b row e starts at
/// `((b - first) * 160 + e) * 2048`; bias at `(b - first) * 160 + e`.
#[derive(Debug, Clone)]
pub struct PredictorHost {
    pub first: usize,
    pub last: usize,
    pub w_pred: Vec<f32>,
    pub w_prev: Vec<f32>,
    pub bias: Vec<f32>,
}

impl PredictorHost {
    pub fn n_blocks(&self) -> usize { self.last - self.first + 1 }

    /// Total f32 bytes held.
    pub fn bytes(&self) -> usize { (self.w_pred.len() + self.w_prev.len() + self.bias.len()) * 4 }

    pub fn load(path: &str, target: &TargetDims) -> Result<Self> {
        let g = GgufFile::open(path)?;
        let meta = PredictorMeta::from_gguf(&g);
        validate(&meta, target)?;
        let first = meta.first_target_block.unwrap() as usize;
        let last = meta.last_target_block.unwrap() as usize;
        let mut file = File::open(path)?;
        let wd = [N_EMBD as u64, N_EXPERT as u64];
        let bd = [N_EXPERT as u64];
        let nb = last - first + 1;
        let mut w_pred = Vec::with_capacity(nb * N_EXPERT * N_EMBD);
        let mut w_prev = Vec::with_capacity(nb * N_EXPERT * N_EMBD);
        let mut bias = Vec::with_capacity(nb * N_EXPERT);
        for b in first..=last {
            w_pred.extend(read_f32_tensor(&g, &mut file, &format!("blk.{b}.ffn_gate_inp_pred.weight"), &wd)?);
            w_prev.extend(read_f32_tensor(&g, &mut file, &format!("blk.{b}.ffn_gate_inp_pred_prev.weight"), &wd)?);
            bias.extend(read_f32_tensor(&g, &mut file, &format!("blk.{b}.exp_probs_b_pred.bias"), &bd)?);
        }
        Ok(Self { first, last, w_pred, w_prev, bias })
    }

    /// Start of block b row e in `w_pred` / `w_prev`.
    pub fn row_index(&self, b: usize, e: usize) -> usize { ((b - self.first) * N_EXPERT + e) * N_EMBD }

    pub fn bias_index(&self, b: usize, e: usize) -> usize { (b - self.first) * N_EXPERT + e }

    /// Block b slices: (w_pred [160*2048], w_prev [160*2048], bias [160]).
    pub fn block(&self, b: usize) -> (&[f32], &[f32], &[f32]) {
        let w0 = self.row_index(b, 0);
        let b0 = self.bias_index(b, 0);
        (
            &self.w_pred[w0..w0 + N_EXPERT * N_EMBD],
            &self.w_prev[w0..w0 + N_EXPERT * N_EMBD],
            &self.bias[b0..b0 + N_EXPERT],
        )
    }
}

/// The target's own router weights/bias for blocks `first..=last`, host only, same layout.
#[derive(Debug, Clone)]
pub struct TargetRouterHost {
    pub first: usize,
    pub last: usize,
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
}

impl TargetRouterHost {
    pub fn load(g: &GgufFile, first: usize, last: usize) -> Result<Self> {
        let mut file = File::open(&g.path)?;
        let wd = [N_EMBD as u64, N_EXPERT as u64];
        let bd = [N_EXPERT as u64];
        let nb = last - first + 1;
        let mut w = Vec::with_capacity(nb * N_EXPERT * N_EMBD);
        let mut bias = Vec::with_capacity(nb * N_EXPERT);
        for b in first..=last {
            w.extend(read_f32_tensor(g, &mut file, &format!("blk.{b}.ffn_gate_inp.weight"), &wd)?);
            bias.extend(read_f32_tensor(g, &mut file, &format!("blk.{b}.exp_probs_b.bias"), &bd)?);
        }
        Ok(Self { first, last, w, bias })
    }

    /// Block b slices: (w [160*2048], bias [160]).
    pub fn block(&self, b: usize) -> (&[f32], &[f32]) {
        let w0 = ((b - self.first) * N_EXPERT) * N_EMBD;
        let b0 = (b - self.first) * N_EXPERT;
        (&self.w[w0..w0 + N_EXPERT * N_EMBD], &self.bias[b0..b0 + N_EXPERT])
    }
}

/// Result of `cpu_topk`: `ids` sorted ascending (first k used), `gap` = score[k-1] - score[k].
#[derive(Debug, Clone, PartialEq)]
pub struct TopK {
    pub ids: [u16; TOP_K],
    pub gap: f32,
}

/// CPU f32 reference (C-SCORE). `w_rows` is `[n_expert * n_embd]` (row e contiguous); the logit
/// is accumulated in f64 then cast to f32; `score = 1/(1+exp(-logit)) + bias` in f32; order by
/// score descending, stable (lower index first on ties), truncate k. Same rule as the engine's
/// `minicpm5_router_reference` (`layers/moe_qwen.rs`, test-only there).
pub fn cpu_topk(
    w_rows: &[f32],
    w2_rows: Option<&[f32]>,
    bias: &[f32],
    x: &[f32],
    y: Option<&[f32]>,
    k: usize,
) -> TopK {
    assert!((1..=TOP_K).contains(&k) && k < bias.len());
    let n_expert = bias.len();
    let n_embd = x.len();
    assert_eq!(w_rows.len(), n_expert * n_embd);
    let mut score = vec![0f32; n_expert];
    for e in 0..n_expert {
        let mut acc = 0f64;
        let row = &w_rows[e * n_embd..(e + 1) * n_embd];
        for i in 0..n_embd {
            acc += row[i] as f64 * x[i] as f64;
        }
        if let (Some(w2), Some(y)) = (w2_rows, y) {
            let row2 = &w2[e * n_embd..(e + 1) * n_embd];
            for i in 0..n_embd {
                acc += row2[i] as f64 * y[i] as f64;
            }
        }
        let logit = acc as f32;
        score[e] = 1.0f32 / (1.0f32 + (-logit).exp()) + bias[e];
    }
    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap());
    let gap = score[order[k - 1]] - score[order[k]];
    let mut ids = [0u16; TOP_K];
    let mut sel: Vec<u16> = order[..k].iter().map(|&i| i as u16).collect();
    sel.sort_unstable();
    ids[..k].copy_from_slice(&sel);
    TopK { ids, gap }
}

/// Outcome of comparing two selected sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Agree,
    NearTie,
    Hard,
}

/// Sets equal -> `Agree`; unequal and `gap < tie_eps` -> `NearTie`; else `Hard`.
pub fn compare(a: &[u16], b: &[u16], gap: f32, tie_eps: f32) -> Cmp {
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_unstable();
    sb.sort_unstable();
    if sa == sb {
        Cmp::Agree
    } else if gap < tie_eps {
        Cmp::NearTie
    } else {
        Cmp::Hard
    }
}

fn overlap(a: &[i32], b: &[i32]) -> u64 {
    a.iter().filter(|x| b.contains(x)).count() as u64
}

/// Per-block hit counters for the predictor and the two baselines (C-HIT).
#[derive(Debug, Clone)]
pub struct HitRate {
    first: usize,
    n: Vec<u64>,
    pred: Vec<u64>,
    prev: Vec<u64>,
    wrx: Vec<u64>,
}

impl HitRate {
    pub fn new(first: usize, last: usize) -> Self {
        let nb = last - first + 1;
        Self { first, n: vec![0; nb], pred: vec![0; nb], prev: vec![0; nb], wrx: vec![0; nb] }
    }

    pub fn n_blocks(&self) -> usize { self.n.len() }

    /// Count `|pred n real|`, `|prev_real n real|` and `|wrx n real|` for block b.
    pub fn add(&mut self, b: usize, pred: &[i32], real: &[i32], prev_real: &[i32], wrx: &[i32]) {
        let i = b - self.first;
        self.n[i] += 1;
        self.pred[i] += overlap(pred, real);
        self.prev[i] += overlap(prev_real, real);
        self.wrx[i] += overlap(wrx, real);
    }

    pub fn count(&self, b: usize) -> u64 { self.n[b - self.first] }

    fn rate_of(&self, v: &[u64], b: usize) -> f64 {
        let i = b - self.first;
        if self.n[i] == 0 { 0.0 } else { v[i] as f64 / (TOP_K as u64 * self.n[i]) as f64 }
    }

    fn mean_of(&self, v: &[u64]) -> f64 {
        let blocks: Vec<usize> = (0..self.n.len()).filter(|&i| self.n[i] > 0).collect();
        if blocks.is_empty() {
            return 0.0;
        }
        blocks.iter().map(|&i| self.rate_of(v, self.first + i)).sum::<f64>() / blocks.len() as f64
    }

    /// `hits / (16 * n)` for block b (0 when no row was added).
    pub fn rate(&self, b: usize) -> f64 { self.rate_of(&self.pred, b) }
    pub fn prev_rate(&self, b: usize) -> f64 { self.rate_of(&self.prev, b) }
    pub fn wrx_rate(&self, b: usize) -> f64 { self.rate_of(&self.wrx, b) }
    /// Mean of the per-block rates over blocks that have at least one row.
    pub fn mean(&self) -> f64 { self.mean_of(&self.pred) }
    pub fn prev_mean(&self) -> f64 { self.mean_of(&self.prev) }
    pub fn wrx_mean(&self) -> f64 { self.mean_of(&self.wrx) }
    pub fn chance(&self) -> f64 { CHANCE }
}

/// Host-only row assembly (C-ROW): holds the current and previous captured row.
/// `x(b)` = cur norm slot b-1, `y(b)` = prev norm slot b, `real(b)` = cur topk slot b,
/// `prev_real(b)` = prev topk slot b. `scored()` is true from the 2nd row after `reset()`.
#[derive(Debug, Clone)]
pub struct RowState {
    n_layers: usize,
    n_embd: usize,
    k: usize,
    cur_norm: Vec<f32>,
    prev_norm: Vec<f32>,
    cur_topk: Vec<i32>,
    prev_topk: Vec<i32>,
    rows: usize,
}

impl RowState {
    pub fn new(n_layers: usize, n_embd: usize, k: usize) -> Self {
        Self {
            n_layers,
            n_embd,
            k,
            cur_norm: vec![0.0; n_layers * n_embd],
            prev_norm: vec![0.0; n_layers * n_embd],
            cur_topk: vec![0; n_layers * k],
            prev_topk: vec![0; n_layers * k],
            rows: 0,
        }
    }

    pub fn reset(&mut self) { self.rows = 0; }

    /// `norm` is `[n_layers * n_embd]`, `topk` is `[n_layers * k]`.
    pub fn push(&mut self, norm: &[f32], topk: &[i32]) {
        assert_eq!(norm.len(), self.n_layers * self.n_embd, "RowState::push norm length");
        assert_eq!(topk.len(), self.n_layers * self.k, "RowState::push topk length");
        std::mem::swap(&mut self.cur_norm, &mut self.prev_norm);
        std::mem::swap(&mut self.cur_topk, &mut self.prev_topk);
        self.cur_norm.copy_from_slice(norm);
        self.cur_topk.copy_from_slice(topk);
        self.rows += 1;
    }

    pub fn scored(&self) -> bool { self.rows >= 2 }

    fn norm_slot(v: &[f32], il: usize, n: usize) -> &[f32] { &v[il * n..(il + 1) * n] }
    fn topk_slot(v: &[i32], il: usize, k: usize) -> &[i32] { &v[il * k..(il + 1) * k] }

    pub fn x(&self, b: usize) -> &[f32] { Self::norm_slot(&self.cur_norm, b - 1, self.n_embd) }
    pub fn y(&self, b: usize) -> &[f32] { Self::norm_slot(&self.prev_norm, b, self.n_embd) }
    pub fn cur_norm(&self, il: usize) -> &[f32] { Self::norm_slot(&self.cur_norm, il, self.n_embd) }
    pub fn real(&self, b: usize) -> &[i32] { Self::topk_slot(&self.cur_topk, b, self.k) }
    pub fn prev_real(&self, b: usize) -> &[i32] { Self::topk_slot(&self.prev_topk, b, self.k) }
}

// ---------------------------------------------------------------------------------------------
// Lookahead coverage (WP6, plan.md §C-CAP / DA-9). Host only, no feature gate.
// ---------------------------------------------------------------------------------------------

/// Verdict tolerance: `supported = coverage(k) >= coverage(1) - LOOKAHEAD_TOL`.
pub const LOOKAHEAD_TOL: f64 = 0.10;

/// Report-only verdict (DA-9): k = 1 is always supported (it is its own reference).
pub fn lookahead_verdict(coverage_k: f64, coverage_1: f64) -> bool {
    coverage_k >= coverage_1 - LOOKAHEAD_TOL
}

/// `LOOKAHEAD-VERDICT kind=<token|block> k=<n> coverage=<f> supported=<0|1>` (4 decimals).
pub fn lookahead_verdict_line(kind: &str, k: usize, coverage_k: f64, coverage_1: f64) -> String {
    format!(
        "LOOKAHEAD-VERDICT kind={kind} k={k} coverage={coverage_k:.4} supported={}",
        lookahead_verdict(coverage_k, coverage_1) as u8
    )
}

struct LookaheadRow {
    pos: u32,
    /// Predicted top-16 per block `first..=last` (P_b(t)).
    pred: Vec<Vec<i32>>,
    /// Real router top-16 per block `first..=last` (R_b(t)).
    real: Vec<Vec<i32>>,
}

/// Token and block coverage over captured rows. Rows are grouped by sequence and paired by
/// position (`t` with `t+k` must exist in the same sequence); nothing pairs across sequences.
pub struct Lookahead {
    first: usize,
    last: usize,
    seqs: Vec<Vec<LookaheadRow>>,
}

impl Lookahead {
    pub fn new(first: usize, last: usize) -> Self {
        Self { first, last, seqs: Vec::new() }
    }

    pub fn begin_sequence(&mut self) {
        self.seqs.push(Vec::new());
    }

    /// Add one scored row at `pos` to the current sequence. `pred` / `real` hold one set per
    /// block `first..=last`.
    pub fn add_row(&mut self, pos: u32, pred: Vec<Vec<i32>>, real: Vec<Vec<i32>>) {
        let nb = self.last - self.first + 1;
        assert_eq!(pred.len(), nb, "Lookahead::add_row pred blocks");
        assert_eq!(real.len(), nb, "Lookahead::add_row real blocks");
        if self.seqs.is_empty() {
            self.begin_sequence();
        }
        self.seqs.last_mut().unwrap().push(LookaheadRow { pos, pred, real });
    }

    /// Run `host` over one captured sequence: `rows` yields `(pos, norm [n_layers*n_embd],
    /// topk [27*16], blocks 1..27)`. A position gap resets the `(t-1)` state; the first row
    /// after a reset only seeds it (it has no previous row, so it is not scored).
    pub fn add_sequence<'a>(
        &mut self,
        host: &PredictorHost,
        n_layers: usize,
        rows: impl Iterator<Item = (u32, &'a [f32], &'a [i32])>,
    ) {
        self.begin_sequence();
        let mut st = RowState::new(n_layers, N_EMBD, TOP_K);
        let mut prev_pos: Option<u32> = None;
        for (pos, norm, topk27) in rows {
            if prev_pos.is_some_and(|p| p + 1 != pos) {
                st.reset();
            }
            prev_pos = Some(pos);
            let mut topk = vec![0i32; TOP_K];
            topk.extend_from_slice(topk27);
            st.push(norm, &topk);
            if !st.scored() {
                continue;
            }
            let mut pred = Vec::new();
            let mut real = Vec::new();
            for b in self.first..=self.last {
                let (wp, wv, bias) = host.block(b);
                let t = cpu_topk(wp, Some(wv), bias, st.x(b), Some(st.y(b)), TOP_K);
                pred.push(t.ids.iter().map(|&i| i as i32).collect());
                real.push(st.real(b).to_vec());
            }
            self.add_row(pos, pred, real);
        }
    }

    fn row_at(seq: &[LookaheadRow], pos: u32) -> Option<&LookaheadRow> {
        seq.iter().find(|r| r.pos == pos)
    }

    /// Mean over rows t and blocks b of `|P_b(t) n R_b(t+k)| / 16`; `None` without a pair.
    pub fn token_coverage(&self, k: usize) -> Option<f64> {
        let (mut hit, mut n) = (0u64, 0u64);
        for seq in &self.seqs {
            for r in seq {
                let Some(f) = Self::row_at(seq, r.pos + k as u32) else { continue };
                for i in 0..r.pred.len() {
                    hit += overlap(&r.pred[i], &f.real[i]);
                    n += 1;
                }
            }
        }
        (n > 0).then(|| hit as f64 / (TOP_K as u64 * n) as f64)
    }

    /// Mean over rows t and predicted blocks q = b+1 of `|P_q(t) n R_{q+k-1}(t)| / 16`
    /// (k = 1 is the same-block reference); `None` without a pair.
    pub fn block_coverage(&self, k: usize) -> Option<f64> {
        if k < 1 {
            return None;
        }
        let (mut hit, mut n) = (0u64, 0u64);
        for seq in &self.seqs {
            for r in seq {
                for q in 0..r.pred.len() {
                    let Some(rb) = r.real.get(q + k - 1) else { continue };
                    hit += overlap(&r.pred[q], rb);
                    n += 1;
                }
            }
        }
        (n > 0).then(|| hit as f64 / (TOP_K as u64 * n) as f64)
    }

    /// Verdict lines: token k = 1..7 and block k = 1..4 (skipping k without data).
    pub fn verdict_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(c1) = self.token_coverage(1) {
            for k in 1..=7 {
                if let Some(c) = self.token_coverage(k) {
                    out.push(lookahead_verdict_line("token", k, c, c1));
                }
            }
        }
        if let Some(c1) = self.block_coverage(1) {
            for k in 1..=4 {
                if let Some(c) = self.block_coverage(k) {
                    out.push(lookahead_verdict_line("block", k, c, c1));
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Device part
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "sycl")]
mod device {
    use super::*;
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};

    /// Predictor weights (f32) and scratch on the device.
    pub struct PredictorDevice {
        first: usize,
        last: usize,
        w_pred: DeviceView<f32>,
        w_prev: DeviceView<f32>,
        bias: DeviceView<f32>,
        x: DeviceView<f32>,
        y: DeviceView<f32>,
        logit_a: DeviceView<f32>,
        logit_b: DeviceView<f32>,
        sum: DeviceView<f32>,
        ids: DeviceView<i32>,
        wgt: DeviceView<f32>,
        _arena: DeviceArena,
    }

    fn pad16(bytes: usize) -> usize { (bytes + 15) & !15 }

    impl PredictorDevice {
        pub fn upload(host: &PredictorHost, gpu: &GpuDevice) -> Result<Self> {
            let f = std::mem::size_of::<f32>();
            let total = pad16(host.w_pred.len() * f)
                + pad16(host.w_prev.len() * f)
                + pad16(host.bias.len() * f)
                + 2 * pad16(N_EMBD * f)
                + 3 * pad16(N_EXPERT * f)
                + pad16(TOP_K * 4)
                + pad16(TOP_K * f)
                + 4096;
            let mut arena = DeviceArena::new(gpu, total)?;
            let w_pred = arena.alloc::<f32>(host.w_pred.len())?;
            let w_prev = arena.alloc::<f32>(host.w_prev.len())?;
            let bias = arena.alloc::<f32>(host.bias.len())?;
            w_pred.copy_from_host(&host.w_pred)?;
            w_prev.copy_from_host(&host.w_prev)?;
            bias.copy_from_host(&host.bias)?;
            let x = arena.alloc::<f32>(N_EMBD)?;
            let y = arena.alloc::<f32>(N_EMBD)?;
            let logit_a = arena.alloc::<f32>(N_EXPERT)?;
            let logit_b = arena.alloc::<f32>(N_EXPERT)?;
            let sum = arena.alloc::<f32>(N_EXPERT)?;
            let ids = arena.alloc::<i32>(TOP_K)?;
            let wgt = arena.alloc::<f32>(TOP_K)?;
            Ok(Self { first: host.first, last: host.last, w_pred, w_prev, bias, x, y, logit_a, logit_b, sum, ids, wgt, _arena: arena })
        }

        /// Predicted top-16 of block b from host slices x, y (n_embd f32 each), ids ascending.
        pub fn predict_block(&self, gpu: &GpuDevice, b: usize, x: &[f32], y: &[f32]) -> Result<[i32; 16]> {
            if b < self.first || b > self.last {
                bail!("predict_block: block {b} outside {}..={}", self.first, self.last);
            }
            if x.len() != N_EMBD || y.len() != N_EMBD {
                bail!("predict_block: x/y length {}/{} != {N_EMBD}", x.len(), y.len());
            }
            self.x.copy_from_host(x)?;
            self.y.copy_from_host(y)?;
            let wo = (b - self.first) * N_EXPERT * N_EMBD;
            let bo = (b - self.first) * N_EXPERT;
            unsafe {
                let rc = elementwise::laiath_matvec_f32(
                    self.w_pred.as_ptr().add(wo), self.x.as_ptr(), self.logit_a.as_mut_ptr(),
                    N_EXPERT as i32, N_EMBD as i32);
                if rc != 0 { bail!("predict_block: matvec(W_pred) rc={rc}"); }
                let rc = elementwise::laiath_matvec_f32(
                    self.w_prev.as_ptr().add(wo), self.y.as_ptr(), self.logit_b.as_mut_ptr(),
                    N_EXPERT as i32, N_EMBD as i32);
                if rc != 0 { bail!("predict_block: matvec(W_prev) rc={rc}"); }
                let rc = elementwise::laiath_esimd_add(
                    self.logit_a.as_ptr(), self.logit_b.as_ptr(), self.sum.as_mut_ptr(), N_EXPERT as i32);
                if rc != 0 { bail!("predict_block: add rc={rc}"); }
                let rc = elementwise::laiath_top_k_gating(
                    self.sum.as_ptr(), self.bias.as_ptr().add(bo),
                    self.ids.as_mut_ptr(), self.wgt.as_mut_ptr(),
                    1, N_EXPERT as i32, TOP_K as i32,
                    elementwise::TOP_K_GATING_SIGMOID_BIAS, 1.0);
                if rc != 0 { bail!("predict_block: top_k_gating rc={rc}"); }
            }
            gpu.sync();
            let mut out = [0i32; 16];
            self.ids.copy_to_host(&mut out)?;
            out.sort_unstable();
            Ok(out)
        }
    }
}

#[cfg(feature = "sycl")]
pub use device::PredictorDevice;

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> TargetDims {
        TargetDims { n_embd: 2048, n_expert: 160, top_k: 16, first_moe_block: 1, n_blocks: 28 }
    }

    fn good_meta() -> PredictorMeta {
        PredictorMeta {
            arch: Some("minicpm5_predictor".into()),
            input_mode: Some("current_previous".into()),
            n_embd: Some(2048),
            n_expert: Some(160),
            top_k: Some(16),
            layer_offset: Some(1),
            first_target_block: Some(1),
            last_target_block: Some(27),
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn validate_accepts_target_dims() {
        validate(&good_meta(), &dims()).unwrap();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn validate_refuses_mismatch() {
        type Edit = fn(&mut PredictorMeta);
        let cases: Vec<(&str, Edit)> = vec![
            ("general.architecture", |m| m.arch = Some("llama".into())),
            ("input_mode", |m| m.input_mode = Some("current".into())),
            ("n_embd", |m| m.n_embd = Some(1024)),
            ("n_expert", |m| m.n_expert = Some(128)),
            ("top_k", |m| m.top_k = Some(8)),
            ("layer_offset", |m| m.layer_offset = Some(0)),
            ("first_target_block", |m| m.first_target_block = Some(2)),
            ("last_target_block", |m| m.last_target_block = Some(26)),
            ("last_target_block", |m| m.last_target_block = None),
            ("general.architecture", |m| m.arch = None),
            ("n_embd", |m| m.n_embd = None),
        ];
        for (key, edit) in cases {
            let mut m = good_meta();
            edit(&mut m);
            let e = validate(&m, &dims()).unwrap_err().to_string();
            assert!(e.starts_with("predictor mismatch: "), "{e}");
            assert!(e.contains(&format!("predictor mismatch: {key} file=")), "key {key}: {e}");
        }
        // missing key reads as file=missing
        let mut m = good_meta();
        m.top_k = None;
        assert!(validate(&m, &dims()).unwrap_err().to_string().contains("top_k file=missing"));
        // target side: n_blocks = 27 -> last_target_block must be 26
        let mut d = dims();
        d.n_blocks = 27;
        assert!(validate(&good_meta(), &d).unwrap_err().to_string().contains("last_target_block"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_topk_matches_router_rule() {
        // Restated rule of minicpm5_router_reference: f32 sigmoid per logit, order by s + bias
        // descending (stable, lower index first on ties), truncate k.
        fn reference(logits: &[f32], bias: &[f32], k: usize) -> Vec<usize> {
            let s: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| (s[b] + bias[b]).partial_cmp(&(s[a] + bias[a])).unwrap());
            idx.truncate(k);
            idx
        }
        let mut rng = Lcg(7);
        let w: Vec<f32> = (0..N_EXPERT * N_EMBD).map(|_| rng.next() * 0.05).collect();
        let x: Vec<f32> = (0..N_EMBD).map(|_| rng.next()).collect();
        let bias: Vec<f32> = (0..N_EXPERT).map(|_| 255.0 + rng.next() * 0.1).collect();
        let logits: Vec<f32> = (0..N_EXPERT)
            .map(|e| {
                let mut a = 0f64;
                for i in 0..N_EMBD { a += w[e * N_EMBD + i] as f64 * x[i] as f64; }
                a as f32
            })
            .collect();
        let mut want: Vec<u16> = reference(&logits, &bias, 16).into_iter().map(|i| i as u16).collect();
        want.sort_unstable();
        let got = cpu_topk(&w, None, &bias, &x, None, 16);
        assert_eq!(got.ids.to_vec(), want);
        assert!(got.gap >= 0.0);
        // y path: W_prev @ y adds to the logit
        let w2: Vec<f32> = (0..N_EXPERT * N_EMBD).map(|_| rng.next() * 0.05).collect();
        let y: Vec<f32> = (0..N_EMBD).map(|_| rng.next()).collect();
        let a = cpu_topk(&w, Some(&w2), &bias, &x, Some(&y), 16);
        let logits2: Vec<f32> = (0..N_EXPERT)
            .map(|e| {
                let mut s = 0f64;
                for i in 0..N_EMBD {
                    s += w[e * N_EMBD + i] as f64 * x[i] as f64 + w2[e * N_EMBD + i] as f64 * y[i] as f64;
                }
                s as f32
            })
            .collect();
        let mut want2: Vec<u16> = reference(&logits2, &bias, 16).into_iter().map(|i| i as u16).collect();
        want2.sort_unstable();
        assert_eq!(a.ids.to_vec(), want2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn predictor_bias_precision_f32() {
        // Biases sit near 255.3 where bf16 resolves 1.0 and f32 resolves ~1.5e-5.
        let n = 4;
        let mut bias = vec![255.28f32; N_EXPERT];
        for b in bias.iter_mut().take(16) { *b = 255.30; }
        bias[20] = 255.299;
        assert!(bias[20] != bias[0] && bias[20] > 255.28 && bias[20] < 255.30);
        let mut w = vec![0f32; N_EXPERT * n];
        let x = vec![1.0f32, 0.0, 0.0, 0.0];
        let base = cpu_topk(&w, None, &bias, &x, None, 16);
        assert_eq!(base.ids.to_vec(), (0u16..16).collect::<Vec<_>>());
        // a logit edit below 0.01 moves expert 20 over the boundary
        w[20 * n] = 0.008;
        let edited = cpu_topk(&w, None, &bias, &x, None, 16);
        assert_ne!(base.ids, edited.ids);
        assert!(edited.ids.contains(&20));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn layout_index_expert_major() {
        let first = 1;
        let last = 3;
        let nb = last - first + 1;
        let host = PredictorHost {
            first,
            last,
            w_pred: (0..nb * N_EXPERT * N_EMBD).map(|i| i as f32).collect(),
            w_prev: (0..nb * N_EXPERT * N_EMBD).map(|i| -(i as f32)).collect(),
            bias: (0..nb * N_EXPERT).map(|i| i as f32).collect(),
        };
        assert_eq!(host.row_index(1, 0), 0);
        assert_eq!(host.row_index(1, 1), N_EMBD);
        assert_eq!(host.row_index(2, 0), N_EXPERT * N_EMBD);
        assert_eq!(host.row_index(3, 5), (2 * N_EXPERT + 5) * N_EMBD);
        assert_eq!(host.bias_index(3, 5), 2 * N_EXPERT + 5);
        let (wp, wv, bs) = host.block(2);
        assert_eq!(wp[0], (N_EXPERT * N_EMBD) as f32);
        assert_eq!(wv[1], -((N_EXPERT * N_EMBD + 1) as f32));
        assert_eq!(wp.len(), N_EXPERT * N_EMBD);
        assert_eq!(bs[0], N_EXPERT as f32);
        assert_eq!(bs.len(), N_EXPERT);
        assert_eq!(host.bytes(), (2 * nb * N_EXPERT * N_EMBD + nb * N_EXPERT) * 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn compare_near_tie_vs_hard() {
        let a: Vec<u16> = (0..16).collect();
        let mut same = a.clone();
        same.reverse();
        let mut other = a.clone();
        other[15] = 99;
        assert_eq!(compare(&a, &same, 0.0, 0.01), Cmp::Agree);
        assert_eq!(compare(&a, &other, 0.001, 0.01), Cmp::NearTie);
        assert_eq!(compare(&a, &other, 0.05, 0.01), Cmp::Hard);
        assert_eq!(compare(&a, &other, 0.01, 0.01), Cmp::Hard);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hitrate_accumulates_sets() {
        let mut h = HitRate::new(1, 27);
        let real: Vec<i32> = (0..16).collect();
        let pred_full = real.clone();
        let pred_half: Vec<i32> = (8..24).collect(); // 8 hits
        let none: Vec<i32> = (100..116).collect();
        h.add(1, &pred_full, &real, &none, &pred_half);
        h.add(1, &pred_half, &real, &none, &pred_half);
        assert_eq!(h.count(1), 2);
        assert!((h.rate(1) - (16.0 + 8.0) / 32.0).abs() < 1e-12);
        assert_eq!(h.prev_rate(1), 0.0);
        assert!((h.wrx_rate(1) - 0.5).abs() < 1e-12);
        h.add(2, &none, &real, &real, &none);
        assert_eq!(h.rate(2), 0.0);
        assert_eq!(h.prev_rate(2), 1.0);
        // mean over the blocks that have rows: (0.75 + 0.0) / 2
        assert!((h.mean() - 0.375).abs() < 1e-12);
        assert!((h.prev_mean() - 0.5).abs() < 1e-12);
        assert!((h.wrx_mean() - 0.25).abs() < 1e-12);
        assert!((h.chance() - 0.1).abs() < 1e-12);
        assert_eq!(h.n_blocks(), 27);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn row_state_marker_rows() {
        let (nl, ne, k) = (28usize, 4usize, 3usize);
        let marker = |t: usize, slot: usize| (1000 * t + slot) as f32;
        let mk = |t: usize| {
            let mut norm = vec![0f32; nl * ne];
            let mut topk = vec![0i32; nl * k];
            for s in 0..nl {
                for i in 0..ne { norm[s * ne + i] = marker(t, s); }
                for i in 0..k { topk[s * k + i] = marker(t, s) as i32 + i as i32; }
            }
            (norm, topk)
        };
        let mut rs = RowState::new(nl, ne, k);
        for t in 1..=3 {
            let (n, tk) = mk(t);
            rs.push(&n, &tk);
            if t == 1 {
                assert!(!rs.scored());
                continue;
            }
            assert!(rs.scored());
            for b in 1..=27 {
                assert!(rs.x(b).iter().all(|&v| v == marker(t, b - 1)), "x t={t} b={b}");
                assert!(rs.y(b).iter().all(|&v| v == marker(t - 1, b)), "y t={t} b={b}");
                assert!(rs.cur_norm(b).iter().all(|&v| v == marker(t, b)), "cur t={t} b={b}");
                let want: Vec<i32> = (0..k).map(|i| marker(t, b) as i32 + i as i32).collect();
                assert_eq!(rs.real(b), &want[..]);
                let wantp: Vec<i32> = (0..k).map(|i| marker(t - 1, b) as i32 + i as i32).collect();
                assert_eq!(rs.prev_real(b), &wantp[..]);
            }
        }
        rs.reset();
        let (n, tk) = mk(4);
        rs.push(&n, &tk);
        assert!(!rs.scored());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn real_predictor_file_loads() {
        fn env_file(var: &str) -> String {
            let p = std::env::var(var).unwrap_or_else(|_| panic!("{var} is not set"));
            assert!(std::path::Path::new(&p).is_file(), "{var}={p} is not a file");
            p
        }
        let pred_path = env_file("LAIATH_PRED_GGUF");
        let target_path = env_file("LAIATH_PRED_TARGET_GGUF");
        let tg = GgufFile::open(&target_path).unwrap();
        let cfg = super::super::config::ModelConfig::from_gguf(&tg).unwrap();
        let moe = cfg.moe.as_ref().expect("target has no MoE config");
        let td = TargetDims {
            n_embd: cfg.hidden_size,
            n_expert: moe.n_experts,
            top_k: moe.n_experts_used,
            first_moe_block: cfg.leading_dense_blocks,
            n_blocks: cfg.n_layers,
        };
        let host = PredictorHost::load(&pred_path, &td).unwrap();
        let nb = host.n_blocks();
        println!("PREDICTOR-LOAD ok blocks={} tensors={} bytes={}", nb, nb * 3, host.bytes());
        let router = TargetRouterHost::load(&tg, host.first, host.last).unwrap();
        let mut equal = 0;
        for b in host.first..=host.last {
            let (_, _, pb) = host.block(b);
            let (_, tb) = router.block(b);
            if pb.iter().zip(tb).all(|(a, c)| a.to_bits() == c.to_bits()) { equal += 1; }
        }
        println!("TARGET-ROUTER ok blocks={nb} bias_equal={equal}");
        let mut bad = td;
        bad.n_blocks = 27;
        let msg = PredictorHost::load(&pred_path, &bad).unwrap_err().to_string();
        let key = msg
            .strip_prefix("predictor mismatch: ")
            .and_then(|r| r.split_whitespace().next())
            .unwrap_or_else(|| panic!("unexpected refusal: {msg}"));
        println!("PREDICTOR-REFUSE key={key}");
    }

    fn set16(base: i32) -> Vec<i32> { (base..base + 16).collect() }

    fn close(a: Option<f64>, b: f64) -> bool { (a.unwrap() - b).abs() < 1e-12 }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lookahead_token_coverage_per_k() {
        // blocks 1..=2, rows at pos 0,1,2; every real set = 0..16; pred(0)=pred(2)=0..16, pred(1)=8..24.
        let mut la = Lookahead::new(1, 2);
        la.begin_sequence();
        for (pos, p) in [(0u32, 0), (1, 8), (2, 0)] {
            la.add_row(pos, vec![set16(p); 2], vec![set16(0); 2]);
        }
        // k=1: t=0 -> 16, t=1 -> 8 (2 blocks each): (32+16)/(16*4)
        assert!(close(la.token_coverage(1), 0.75));
        // k=2: only t=0 pairs with t=2: full overlap
        assert!(close(la.token_coverage(2), 1.0));
        // no pair at k=3
        assert!(la.token_coverage(3).is_none());
        // a second sequence never pairs with the first (positions 0..2 repeat there)
        la.begin_sequence();
        la.add_row(0, vec![set16(100); 2], vec![set16(0); 2]);
        assert!(close(la.token_coverage(1), 0.75));
        // positive control: a position gap removes the pair
        let mut gap = Lookahead::new(1, 2);
        gap.add_row(0, vec![set16(0); 2], vec![set16(0); 2]);
        gap.add_row(2, vec![set16(0); 2], vec![set16(0); 2]);
        assert!(gap.token_coverage(1).is_none());
        assert!(close(gap.token_coverage(2), 1.0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lookahead_block_coverage_per_k() {
        // blocks 1..=3, one row. P: 0..16, 8..24, 100..116. R: 0..16, 0..16, 8..24.
        let mut la = Lookahead::new(1, 3);
        la.begin_sequence();
        la.add_row(
            0,
            vec![set16(0), set16(8), set16(100)],
            vec![set16(0), set16(0), set16(8)],
        );
        // k=1 (same block): 16 + 8 + 0 over 3 blocks
        assert!(close(la.block_coverage(1), 24.0 / 48.0));
        // k=2: P_1 vs R_2 = 16, P_2 vs R_3 = 16
        assert!(close(la.block_coverage(2), 1.0));
        // k=3: P_1 vs R_3 = 8
        assert!(close(la.block_coverage(3), 0.5));
        assert!(la.block_coverage(4).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lookahead_verdict_rule() {
        for c in [0.0, 0.3, 0.75, 1.0] {
            assert!(lookahead_verdict(c, c), "k=1 is always supported");
        }
        assert!(lookahead_verdict(0.70, 0.75));
        assert!(!lookahead_verdict(0.64, 0.75), "drop > 0.10 -> unsupported");
        assert!(lookahead_verdict(0.9, 0.75));
        assert_eq!(
            lookahead_verdict_line("token", 3, 0.5, 0.75),
            "LOOKAHEAD-VERDICT kind=token k=3 coverage=0.5000 supported=0"
        );
        assert_eq!(
            lookahead_verdict_line("block", 2, 0.7, 0.75),
            "LOOKAHEAD-VERDICT kind=block k=2 coverage=0.7000 supported=1"
        );
    }
}
