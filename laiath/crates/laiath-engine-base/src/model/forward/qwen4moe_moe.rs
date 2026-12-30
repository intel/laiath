// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MoE decode adapter (plan §7.4, KD1 B.0 steps 1-5, C-MOE; WP4).
//!
//! One layer, `m <= 64` token rows (decode; `moe_prefill` slices longer chunks), routed by the gate/up dtype of the layer:
//! - 12 / 13 (Q4_K / Q5_K, layers 8-39): the shared qwen35moe K-quant route. The mixed rows are in
//!   `buf.scratch2` (copied there unless the caller already wrote them there), the bf16 shadow is synced,
//!   `moe_forward` runs and `buf.moe_accum` (f32, authoritative) is the output (routed + gated shared
//!   expert, NO residual: the caller adds it).
//! - 23 (IQ4_XS, layers 0-7): router -> E1 (`laiath_moe_iq4xs_gate_up_swiglu_rows_f32`) -> Q5_K SOA batched
//!   down -> weighted sum -> shared expert (Q8_0) with sigmoid gate. No fallback: any other dtype or any
//!   rc != 0 is an error naming layer, dtype, op, rc.
//!
//! Copy-and-adapt (C-SEP): nothing here is shared with the Flash Next MoE arm.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, ensure, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe as kd1;

use crate::model::bf16_act;
use crate::model::scratch::ScratchBuffers;
use crate::model::weights::{LayerWeights, ModelWeights, MoeWeights};

/// Largest `m` that takes the decode route (KD1 B.0; WP5 slices prefill in rows of this size).
pub const MOE_M_MAX: usize = 64;

/// GGML dtype ids: Q4_K, Q5_K (K-quant route), IQ4_XS (E1 route).
pub(super) const DTYPE_Q4_K: u32 = 12;
pub(super) const DTYPE_Q5_K: u32 = 13;
pub(super) const DTYPE_IQ4_XS: u32 = 23;
/// IQ4_XS block: 256 values in 136 bytes.
const IQ4XS_BLOCK_BYTES: usize = 136;
const QK_K: usize = 256;

// ---- WP-S1p12 expert-union probe (diag only: `LAIATH_Q4M_EXPERT_UNION=1`, a count run, never a timing run) ----

thread_local! {
    /// `(layer, gate dtype, distinct routed experts, m)` per probed MoE layer call, drained by `dflash2_generate`.
    static EXPERT_UNION_REC: std::cell::RefCell<Vec<(usize, u32, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn expert_union_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_EXPERT_UNION").ok().as_deref() == Some("1"))
}

/// Clear this thread's probe records (called before the round loop).
pub(crate) fn expert_union_reset() {
    EXPERT_UNION_REC.with(|r| r.borrow_mut().clear());
}

/// Take this thread's probe records (called after the round loop).
pub(crate) fn expert_union_drain() -> Vec<(usize, u32, usize, usize)> {
    EXPERT_UNION_REC.with(|r| std::mem::take(&mut *r.borrow_mut()))
}

/// Count the distinct routed experts of the `m > 1` rows `x` at layer `il`: router matvec + softmax top-k into the
/// scratch `s.logits` / `s.topk_idx` (the same two kernels as `moe_iq4xs_routed`), a blocking sync and a D2H of the
/// `m*k` ids. The f32 router can differ from the K-quant route's bf16-shadow router at near ties (inferred): a count,
/// not an identity claim. The caller's own route recomputes `s.logits` / `s.topk_idx` afterwards.
fn expert_union_probe(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, m: usize, s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let (hidden, n_experts, k) = (weights.hidden_size, weights.n_experts, weights.n_experts_used);
    if m < 2 || m > MOE_M_MAX || moe.gate_inp.len() < n_experts * hidden || !s.matches(n_experts, k, weights.intermediate_size, hidden) {
        return Ok(());
    }
    let mi = m as i32;
    check_rc(il, moe.gate_exp_dtype, "union probe router matvec", unsafe {
        elementwise::laiath_matvec_f32_batched(
            moe.gate_inp.as_ptr() as *const f32, x, s.logits.as_mut_ptr(), mi, n_experts as i32, hidden as i32)
    })?;
    check_rc(il, moe.gate_exp_dtype, "union probe top_k_softmax", unsafe {
        elementwise::laiath_top_k_softmax_batched(
            s.logits.as_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), mi, n_experts as i32, k as i32)
    })?;
    unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    let mut ids = vec![0i32; m * k];
    s.topk_idx.copy_to_host(&mut ids).map_err(|e| anyhow::anyhow!("qwen4moe moe layer={il}: union probe ids d2h: {e:?}"))?;
    ids.sort_unstable();
    ids.dedup();
    EXPERT_UNION_REC.with(|r| r.borrow_mut().push((il, moe.gate_exp_dtype, ids.len(), m)));
    Ok(())
}

/// q4m-dec-A diag (never a timing run): `LAIATH_Q4M_MOE_XDUMP=<file>` appends the input rows of the first 20000
/// Q4_K m-row MoE calls as records `[layer u32][m u32][m * hidden f32]` (blocking sync + D2H per call), so the
/// standalone kernel bench replays the real routing of a serving run.
fn q4k_rows_xdump(il: usize, x: *const f32, m: usize, hidden: usize) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<std::sync::Mutex<(std::fs::File, usize)>>> = std::sync::OnceLock::new();
    let Some(f) = FILE.get_or_init(|| {
        let p = laiath_diag::diag_env!("LAIATH_Q4M_MOE_XDUMP").ok()?;
        std::fs::OpenOptions::new().create(true).append(true).open(p).ok().map(|f| std::sync::Mutex::new((f, 0usize)))
    }) else { return };
    let mut g = f.lock().unwrap();
    if g.1 >= 20000 { return; }
    g.1 += 1;
    let mut h = vec![0f32; m * hidden];
    unsafe {
        laiath_kernels::gpu::laiath_gpu_sync();
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(h.as_mut_ptr() as *mut u8, x as *const u8, (m * hidden * 4) as i64);
    }
    let mut buf = Vec::with_capacity(8 + h.len() * 4);
    buf.extend_from_slice(&(il as u32).to_le_bytes());
    buf.extend_from_slice(&(m as u32).to_le_bytes());
    for v in &h { buf.extend_from_slice(&v.to_le_bytes()); }
    let _ = g.0.write_all(&buf);
}

/// q4m-dec-H diag (never a timing run): `LAIATH_H_IQ4_XDUMP=<file>` appends the input rows of the first 2400 IQ4_XS
/// m-row MoE calls (layers 0..7) in the `LAIATH_Q4M_MOE_XDUMP` record format, for the IQ4_XS kernel bench.
fn h_iq4_rows_xdump(il: usize, x: *const f32, m: usize, hidden: usize) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<std::sync::Mutex<(std::fs::File, usize)>>> = std::sync::OnceLock::new();
    let Some(f) = FILE.get_or_init(|| {
        let p = laiath_diag::diag_env!("LAIATH_H_IQ4_XDUMP").ok()?;
        std::fs::OpenOptions::new().create(true).append(true).open(p).ok().map(|f| std::sync::Mutex::new((f, 0usize)))
    }) else { return };
    let mut g = f.lock().unwrap();
    if g.1 >= 2400 { return; }
    g.1 += 1;
    let mut h = vec![0f32; m * hidden];
    unsafe {
        laiath_kernels::gpu::laiath_gpu_sync();
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(h.as_mut_ptr() as *mut u8, x as *const u8, (m * hidden * 4) as i64);
    }
    let mut buf = Vec::with_capacity(8 + h.len() * 4);
    buf.extend_from_slice(&(il as u32).to_le_bytes());
    buf.extend_from_slice(&(m as u32).to_le_bytes());
    for v in &h { buf.extend_from_slice(&v.to_le_bytes()); }
    let _ = g.0.write_all(&buf);
}

/// Device scratch of the IQ4_XS decode route (and the shared expert), for up to `MOE_M_MAX` rows.
pub struct Qwen4MoeMoeScratch {
    pub(super) logits: DeviceBuffer<f32>,
    pub(super) topk_idx: DeviceBuffer<i32>,
    pub(super) topk_wgt: DeviceBuffer<f32>,
    /// E1 output `[m*k, ffn]`.
    pub(super) act: DeviceBuffer<f32>,
    /// Down output `[m*k, hidden]`.
    down_out: DeviceBuffer<f32>,
    pub(super) sh_gate: DeviceBuffer<f32>,
    sh_up: DeviceBuffer<f32>,
    pub(super) sh_act: DeviceBuffer<f32>,
    pub(super) sh_down: DeviceBuffer<f32>,
    pub(super) sh_scalar: DeviceBuffer<f32>,
    /// Arrival tickets of `laiath_qwen4moe_moe_q5k_decode` / `..._q5k_decode_rows` (one per row, up to the row cap 20):
    /// `kd1::Q4M_MOE_CTR_WORDS` words, zeroed once here; the kernels reset every ticket they use.
    pub(super) q5k_ctr: DeviceBuffer<u32>,
    /// Expert-offload record-pointer table (C-PTR): `MOE_OFFLOAD_M_MAX * k` device-readable pointers, token-major.
    pub(super) rec_tbl: DeviceBuffer<u64>,
    /// Shared-expert scratch of the IQ4_XS prefill route at the full chunk row count (grown on demand to the
    /// largest `m` seen; never allocated by a decode-only scratch).
    pf_sh: Option<ShexpRows>,
    /// Device scratch shared by `laiath_qwen4moe_moe_iq4_prefill` (IQ4_XS layers, round P1) and
    /// `laiath_qwen4moe_moe_kq_prefill` (Q4_K layers, round P2): the layers run one after another on the in-order
    /// queue, so one buffer of the larger of the two sizes serves both. Sized for the largest `m` seen (grown on
    /// demand like `pf_sh`; never allocated by a decode-only scratch).
    pf_routed: Option<DeviceBuffer<u8>>,
    n_experts: usize,
    k: usize,
    ffn: usize,
    hidden: usize,
    /// Row capacity of the decode-route scratch (`MOE_M_MAX` by default; the batched verify allocates 80).
    rows: usize,
}

/// Shared-expert buffers for `rows` rows: gate/up/act `[rows, ffn]`, down `[rows, hidden]`, gate scalar `[rows]`.
struct ShexpRows {
    /// gate rows [0, rows) then up rows [rows, 2 rows): one allocation, so the pair GEMM writes both.
    gate_up: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    down: DeviceBuffer<f32>,
    scalar: DeviceBuffer<f32>,
    rows: usize,
}

/// Raw shared-expert scratch pointers for `m` rows (each buffer holds at least `m` rows).
struct ShexpPtrs {
    gate: *mut f32,
    up: *mut f32,
    act: *mut f32,
    down: *mut f32,
    scalar: *mut f32,
}

/// Element counts of the fixed decode-route buffers of `Qwen4MoeMoeScratch::alloc_rows` (one list shared by the
/// constructor and `moe_fixed_scratch_bytes`).
struct FixedElems {
    n_ctr: usize,
    logits: usize,
    topk: usize,
    act: usize,
    down_out: usize,
    sh_ffn: usize,
    sh_down: usize,
    sh_scalar: usize,
    rec_tbl: usize,
}

fn fixed_elems(nrows: usize, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> FixedElems {
    let rows = nrows * k;
    FixedElems {
        n_ctr: nrows.max(kd1::Q4M_MOE_CTR_WORDS),
        logits: nrows * n_experts,
        topk: rows,
        act: rows * ffn,
        down_out: rows * hidden,
        sh_ffn: nrows * ffn,
        sh_down: nrows * hidden,
        sh_scalar: nrows,
        rec_tbl: kd1::MOE_OFFLOAD_M_MAX * k,
    }
}

/// Bytes of the fixed decode-route buffers for `max_rows` rows (`alloc` uses `MOE_M_MAX`): ticket buffer (u32),
/// logits, topk weights, act, down_out, shared gate/up/act/down/scalar (f32), topk idx (i32), record table (u64).
pub(crate) fn moe_fixed_scratch_bytes(max_rows: usize, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> u64 {
    let e = fixed_elems(max_rows.max(MOE_M_MAX), n_experts, k, ffn, hidden);
    let words4 = e.n_ctr + e.logits + 2 * e.topk + e.act + e.down_out + 3 * e.sh_ffn + e.sh_down + e.sh_scalar;
    (words4 as u64) * 4 + (e.rec_tbl as u64) * 8
}

/// Bytes of the shared-expert prefill scratch for `m` rows (`pf_sh_ptrs`): 3 x `[m, ffn]`, `[m, hidden]`, `[m]`, f32.
pub(crate) fn pf_sh_bytes(m: usize, ffn: usize, hidden: usize) -> u64 {
    (m as u64) * (3 * ffn as u64 + hidden as u64 + 1) * 4
}

/// Bytes of the routed prefill scratch for `m` rows (the largest of the IQ4_XS, K-quant and Q5_K routes).
pub(crate) fn pf_routed_bytes(m: usize) -> usize {
    kd1::moe_iq4_prefill_scratch_bytes(m)
        .max(kd1::moe_kq_prefill_scratch_bytes(m))
        .max(kd1::moe_q5k_prefill_scratch_bytes(m))
}

impl Qwen4MoeMoeScratch {
    pub fn alloc(gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> Result<Self> {
        Self::alloc_rows(gpu, n_experts, k, ffn, hidden, MOE_M_MAX)
    }

    /// Scratch for up to `max_rows` decode-route rows (`>= MOE_M_MAX`; the prefill chunk loop still slices at
    /// `MOE_M_MAX`). One q5k ticket per row (at least `kd1::Q4M_MOE_CTR_WORDS` words).
    pub fn alloc_rows(gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize, max_rows: usize) -> Result<Self> {
        let nrows = max_rows.max(MOE_M_MAX);
        let e = fixed_elems(nrows, n_experts, k, ffn, hidden);
        let n_ctr = e.n_ctr;
        let q5k_ctr = gpu.alloc::<u32>(n_ctr)?;
        q5k_ctr.copy_from_host(&vec![0u32; n_ctr])?;
        ensure!(q5k_ctr.len() == n_ctr, "qwen4moe moe scratch: ticket buffer holds {} words, want {n_ctr}", q5k_ctr.len());
        Ok(Self {
            logits: gpu.alloc::<f32>(e.logits)?,
            topk_idx: gpu.alloc::<i32>(e.topk)?,
            topk_wgt: gpu.alloc::<f32>(e.topk)?,
            act: gpu.alloc::<f32>(e.act)?,
            down_out: gpu.alloc::<f32>(e.down_out)?,
            sh_gate: gpu.alloc::<f32>(e.sh_ffn)?,
            sh_up: gpu.alloc::<f32>(e.sh_ffn)?,
            sh_act: gpu.alloc::<f32>(e.sh_ffn)?,
            sh_down: gpu.alloc::<f32>(e.sh_down)?,
            sh_scalar: gpu.alloc::<f32>(e.sh_scalar)?,
            q5k_ctr,
            rec_tbl: gpu.alloc::<u64>(e.rec_tbl)?,
            pf_sh: None,
            pf_routed: None,
            n_experts,
            k,
            ffn,
            hidden,
            rows: nrows,
        })
    }

    /// The 64-row shared-expert scratch (decode route, `m <= MOE_M_MAX`).
    fn sh_ptrs(&mut self) -> ShexpPtrs {
        ShexpPtrs {
            gate: self.sh_gate.as_mut_ptr(),
            up: self.sh_up.as_mut_ptr(),
            act: self.sh_act.as_mut_ptr(),
            down: self.sh_down.as_mut_ptr(),
            scalar: self.sh_scalar.as_mut_ptr(),
        }
    }

    /// Shared-expert scratch for `m` prefill rows, grown to `m` when smaller. A grow waits for the queue first:
    /// the old buffers may still be read by kernels of an earlier chunk.
    fn pf_sh_ptrs(&mut self, m: usize, gpu: &GpuDevice) -> Result<ShexpPtrs> {
        if self.pf_sh.as_ref().is_none_or(|b| b.rows < m) {
            if self.pf_sh.is_some() {
                gpu.sync();
            }
            self.pf_sh = None;
            self.pf_sh = Some(ShexpRows {
                gate_up: gpu.alloc::<f32>(2 * m * self.ffn)?,
                act: gpu.alloc::<f32>(m * self.ffn)?,
                down: gpu.alloc::<f32>(m * self.hidden)?,
                scalar: gpu.alloc::<f32>(m)?,
                rows: m,
            });
            debug_assert_eq!(
                self.pf_sh.as_ref().map(|b| {
                    (b.gate_up.len() + b.act.len() + b.down.len() + b.scalar.len()) as u64 * 4
                }),
                Some(pf_sh_bytes(m, self.ffn, self.hidden))
            );
        }
        let b = self.pf_sh.as_mut().expect("pf_sh allocated above");
        Ok(ShexpPtrs {
            gate: b.gate_up.as_mut_ptr(),
            up: unsafe { b.gate_up.as_mut_ptr().add(b.rows * self.ffn) },
            act: b.act.as_mut_ptr(),
            down: b.down.as_mut_ptr(),
            scalar: b.scalar.as_mut_ptr(),
        })
    }

    /// Routed prefill scratch for `m` rows of either grouped-XMX route (IQ4_XS or Q4_K layer): at least the larger
    /// of `moe_iq4_prefill_scratch_bytes(m)` and `moe_kq_prefill_scratch_bytes(m)`, grown when smaller. A grow
    /// waits for the queue first: the old buffer may still be read by kernels of an earlier layer or chunk.
    fn pf_routed_scratch(&mut self, m: usize, gpu: &GpuDevice) -> Result<(*mut u8, usize)> {
        let bytes = pf_routed_bytes(m);
        if self.pf_routed.as_ref().is_none_or(|b| b.len() < bytes) {
            if self.pf_routed.is_some() {
                gpu.sync();
            }
            self.pf_routed = None;
            self.pf_routed = Some(gpu.alloc::<u8>(bytes)?);
        }
        let b = self.pf_routed.as_mut().expect("pf_routed allocated above");
        Ok((b.as_mut_ptr(), b.len()))
    }

    pub fn matches(&self, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> bool {
        self.n_experts == n_experts && self.k == k && self.ffn == ffn && self.hidden == hidden
    }
}

pub(super) fn check_rc(il: usize, dtype: u32, op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op={op} failed rc={rc}");
    }
    Ok(())
}

/// One-shot `[moe] qwen4moe layer=<L> route=<r> <phase>` line per (layer, route, phase); `phase` is
/// `decode` or `prefill`.
fn note_route(il: usize, route: &str, phase: &str) {
    static SEEN: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let slot = &SEEN[(route == "iq4xs") as usize + 2 * (phase == "prefill") as usize];
    if il < 64 {
        let bit = 1u64 << il;
        if slot.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
            return;
        }
    }
    eprintln!("[moe] qwen4moe layer={il} route={route} {phase}");
}

/// MoE of layer `il` over `m` rows at `x` (f32 `[m, hidden]`, device). The result (routed + gated shared
/// expert, no residual) is written to `out` (f32 `[m, hidden]`, device). `buf` carries the K-quant route's
/// scratch (`scratch2`, `moe_accum`, ...); `s` the IQ4_XS route's.
pub(crate) fn moe_decode(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe moe layer={il}: no such layer");
    };
    moe_decode_with(layer, weights, il, x, out, m, s, buf, gpu)
}

/// `moe_decode` on an explicit layer (a layer outside `weights.layers`, e.g. the MTP block). `il` labels
/// logs and errors only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_decode_with(
    layer: &LayerWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    moe_decode_layer(&layer.moe, weights, il, x, out, m, s, buf, gpu)
}

/// `moe_decode` on an explicit `MoeWeights` (the unit test loads one layer only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_decode_layer(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    if m == 0 || m > s.rows {
        bail!("qwen4moe moe layer={il}: m={m} outside 1..={}", s.rows);
    }
    // C-GATE: an offloaded trunk layer fetches its experts through the host pool (never block 40: il >= n_layers).
    if weights.qwen4_offload.as_ref().is_some_and(|o| o.is_offloaded(il, &weights.layers)) {
        return super::qwen4moe_moe_offload::moe_offload_rows(moe, weights, il, x, out, m, s, "decode");
    }
    if m > 1 && expert_union_on() {
        expert_union_probe(moe, weights, il, x, m, s)?;
    }
    let dtype = moe.gate_exp_dtype;
    match dtype {
        DTYPE_Q4_K | DTYPE_Q5_K => {
            note_route(il, "kquant", "decode");
            if m == 1 && dtype == DTYPE_Q4_K {
                moe_q4k_decode_fused(moe, weights, il, x, out, s)
            } else if m == 1 && dtype == DTYPE_Q5_K {
                moe_q5k_decode_fused(moe, weights, il, x, out, s)
            } else {
                moe_kquant(moe, weights, il, x, out, m, buf, gpu)
            }
        }
        DTYPE_IQ4_XS => {
            note_route(il, "iq4xs", "decode");
            if m == 1 {
                moe_iq4xs_decode_fused(moe, weights, il, x, out, s)
            } else {
                moe_iq4xs_rows(moe, weights, il, x, out, m, s, gpu)
            }
        }
        d => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no route"),
    }
}

/// IQ4_XS arm at m = 1: the whole `moe_iq4xs_rows` chain (router, top-k softmax, E1, Q5_K SOA down,
/// weighted sum, Q8_0 shared expert with sigmoid gate) in the 3-launch `laiath_qwen4moe_moe_iq4xs_decode`
/// (kernel_optimizer q4m_s1p_moe_decode_r1). Scratch: `s.logits`, `s.topk_idx`, `s.topk_wgt`, `s.act`,
/// `s.sh_act`, `s.sh_scalar`. No fallback: any other layout or shape, or rc != 0, is an error.
pub(super) fn moe_iq4xs_decode_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32,
    s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_IQ4XS_DECODE_SHAPE {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_IQ4_XS || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not IQ4_XS / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: LAIATH_Q5K_SHUFFLE set, the fused decode reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_iq4xs_decode", unsafe {
        kd1::laiath_qwen4moe_moe_iq4xs_decode(
            x, moe.gate_inp.as_ptr() as *const f32, moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), hidden as i32, ffn as i32, n_experts as i32, k as i32)
    })
}

/// Q4_K gate/up arm at m = 1: the whole `moe_kquant` chain (bf16 router, top-k softmax, Q4_K SOA gate/up swiglu,
/// Q5_K SOA down, weighted sum, Q8_0 shared expert with sigmoid gate) in the 3-launch
/// `laiath_qwen4moe_moe_q4k_decode` (kernel_optimizer q4m_s1p_moe_kq_decode_r1). Scratch: `s.logits`,
/// `s.topk_idx`, `s.topk_wgt`, `s.act`, `s.sh_act`, `s.sh_scalar`, `s.sh_down` (bf16(x) as f32). No fallback:
/// any other layout, dtype or shape, or rc != 0, is an error.
pub(super) fn moe_q4k_decode_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32,
    s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_Q4K_DECODE_SHAPE {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_Q4_K || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q4_K / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q4k_soa.as_ref(), moe.up_exps_q4k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q4_k soa: no SOA view (gate_exps_q4k_soa / up_exps_q4k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: LAIATH_Q5K_SHUFFLE set, the fused decode reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_q4k_decode", unsafe {
        kd1::laiath_qwen4moe_moe_q4k_decode(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qs.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(),
            hidden as i32, ffn as i32, n_experts as i32, k as i32)
    })
}

/// Q5_K gate/up arm at m = 1 (layers 32-39): the whole `moe_kquant` chain (bf16 router, top-k softmax, Q5_K SOA
/// gate/up swiglu, Q6_K SOA down, weighted sum, Q8_0 shared expert with sigmoid gate) in the 3-launch
/// `laiath_qwen4moe_moe_q5k_decode` (kernel_optimizer q4m_s1p_moe_q5k_decode_r1). Scratch: `s.logits`,
/// `s.topk_idx`, `s.topk_wgt`, `s.act`, `s.sh_act`, `s.sh_scalar`, `s.sh_down` (bf16(x) as f32), `s.sh_gate`
/// (x sub-block sums), `s.q5k_ctr`. No fallback: any other layout, dtype or shape, or rc != 0, is an error.
pub(super) fn moe_q5k_decode_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32,
    s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    const DTYPE_Q6_K: u32 = 14;
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_Q5K_DECODE_SHAPE {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_Q5_K || moe.down_exp_dtype != DTYPE_Q6_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q5_K / Q6_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q5_k soa: no SOA view (gate_exps_q5k_soa / up_exps_q5k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q6k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q6_k soa: no SOA view (down_exps_q6k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: LAIATH_Q5K_SHUFFLE set, the fused decode reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_q5k_decode", unsafe {
        kd1::laiath_qwen4moe_moe_q5k_decode(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qh.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qh.as_ptr(), uq.qs.as_ptr(),
            dq.ql.as_ptr(), dq.qh.as_ptr(), dq.scales.as_ptr() as *const i8, dq.d.as_ptr() as *const u16,
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), s.sh_gate.as_mut_ptr(),
            s.q5k_ctr.as_mut_ptr(), hidden as i32, ffn as i32, n_experts as i32, k as i32)
    })
}

/// MoE of layer `il` over `m` prompt rows (`m` up to the scratch row count of `buf`): same in/out contract as
/// [`moe_decode`]. Q4_K layers (8-31) run the grouped-XMX `laiath_qwen4moe_moe_kq_prefill` over all `m` rows
/// (round P2; `m` up to `MOE_KQ_PREFILL_M_MAX`), then the shared expert; Q5_K layers (32-39) run the grouped-XMX
/// `laiath_qwen4moe_moe_q5k_prefill` (Q5_K gate/up, Q6_K down; `m` up to `MOE_Q5K_PREFILL_M_MAX`), then the shared
/// expert; IQ4_XS layers run the
/// grouped-XMX `laiath_qwen4moe_moe_iq4_prefill` over all `m` rows (round P1; `m` up to `MOE_IQ4_PREFILL_M_MAX`),
/// then the shared expert.
pub(crate) fn moe_prefill(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe moe layer={il}: no such layer");
    };
    moe_prefill_with(layer, weights, il, x, out, m, s, buf, gpu)
}

/// `moe_prefill` on an explicit layer (see [`moe_decode_with`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_prefill_with(
    layer: &LayerWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    moe_prefill_layer(&layer.moe, weights, il, x, out, m, s, buf, gpu)
}

/// Run a routed prefill kernel over `m` rows in row blocks of at most `ROUTED_ROWS_MAX` (the grouped-XMX prefill
/// kernels take m <= 4096, `MOE_*_PREFILL_M_MAX`); rows are independent, so the split is exact.
const ROUTED_ROWS_MAX: usize = 4096;
const _: () = assert!(ROUTED_ROWS_MAX <= kd1::MOE_IQ4_PREFILL_M_MAX && ROUTED_ROWS_MAX <= kd1::MOE_KQ_PREFILL_M_MAX
    && ROUTED_ROWS_MAX <= kd1::MOE_Q5K_PREFILL_M_MAX);
fn routed_rows(
    weights: &ModelWeights, x: *const f32, out: *mut f32, m: usize,
    mut f: impl FnMut(*const f32, *mut f32, usize) -> Result<()>,
) -> Result<()> {
    let hidden = weights.hidden_size;
    let mut r0 = 0usize;
    while r0 < m {
        let mi = (m - r0).min(ROUTED_ROWS_MAX);
        f(unsafe { x.add(r0 * hidden) }, unsafe { out.add(r0 * hidden) }, mi)?;
        r0 += mi;
    }
    Ok(())
}

/// `moe_prefill` on an explicit `MoeWeights` (the unit test loads one layer only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_prefill_layer(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    // The qwen4moe prefill hc mix wrote x (= scratch2) and its RNE bf16 copy (scratch2_bf16): the shared expert's
    // gate / up take the copy instead of restaging x in each f32-in GEMM call (same bits, same primitive).
    let x_bf16 = if std::mem::replace(&mut buf.scratch2_bf16_fresh, false) && std::ptr::eq(x, buf.scratch2.as_ptr()) {
        buf.scratch2_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else {
        None
    };
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    if m == 0 {
        bail!("qwen4moe moe layer={il}: prefill with m == 0");
    }
    // C-GATE: an offloaded trunk layer (never block 40: il >= n_layers) takes one of two arms. A short chunk
    // (m <= prefill_ondemand_max_m()) loads only the routed experts through the offload route + experts pair; it
    // never touches the prefill prefetch pool, so no whole-layer read starts. A longer chunk stages the whole layer
    // from the store into one reusable device image and runs the resident prefill below on a staged view.
    if weights.qwen4_offload.as_ref().is_some_and(|o| o.is_offloaded(il, &weights.layers)) {
        H_DEFER_REQ.with(|r| r.set(false));
        if m <= prefill_ondemand_max_m()? {
            crate::model::kernels::kernel_tier_once("q4m_prefill_moe", verify_moe_dtype_name(moe.gate_exp_dtype), "ondemand");
            let hidden = weights.hidden_size;
            super::qwen4moe_moe_offload::prefill_cpu_boundary(weights, il)?;
            for (r0, len) in kd1::q4m_rows_ranges(m, Some(kd1::MOE_OFFLOAD_M_MAX)) {
                let (xt, ot) = unsafe { (x.add(r0 * hidden), out.add(r0 * hidden)) };
                super::qwen4moe_moe_offload::moe_offload(moe, weights, il, xt, ot, len, s, "prefill")?;
            }
            return Ok(());
        }
        return super::qwen4moe_moe_stage::moe_prefill_staged(moe, weights, il, x, out, m, s, buf, gpu);
    }
    moe_prefill_resident(moe, weights, il, x, x_bf16, out, m, s, buf, gpu)
}

/// The resident prefill body of [`moe_prefill_layer`] (per-band route over the `moe` routed views); the offload
/// stage calls it on a staged view, the offload test on a resident reference layer. `m >= 1`, softmax gating are
/// checked by the caller. `x_bf16`: the RNE bf16 copy of `x` for the shared expert's gate / up, or `None` (the
/// shared expert stages `x` itself; same bits).
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_prefill_resident(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, x_bf16: Option<*const u16>, out: *mut f32,
    m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    // q4m-dec-H4 LAIATH_H_MOE_DEFER: the caller asked to defer the routed combine (see h_moe_defer_request); only when
    // the shared expert takes the glue path (its down GEMM can write S alone) and one routed call covers all m rows.
    let want = H_DEFER_REQ.with(|r| r.replace(false)) && crate::model::utils::prefill_onednn_rows(m) && m <= ROUTED_ROWS_MAX && shexp_glue_enabled()
        && moe.down_shexp_dtype == 8 && matches!(&moe.down_shexp_kq_soa, Some(crate::model::weights::KQuantSoa::Q8_0 { .. }));
    match moe.gate_exp_dtype {
        DTYPE_Q4_K => {
            note_route(il, "kquant", "prefill");
            // Routed experts (bf16 router, top-k, grouped Q4_K gate/up + Q5_K down, weighted sum) over all `m` rows
            // into `out` ...
            let d = h_defer_routed(want, m, || routed_rows(weights, x, out, m, |xs, os, mi| moe_q4k_prefill_routed(moe, weights, il, xs, os, mi, s, gpu)))?;
            // ... then the gated shared expert once over all `m` rows (the prefill Q8_0 GEMM arm), added into `out`.
            let p = s.pf_sh_ptrs(m, gpu)?;
            h_defer_done(d, moe_shexp_q8(moe, weights, il, x, x_bf16, out, m, &p, gpu, d.as_ref())?);
            Ok(())
        }
        DTYPE_Q5_K => {
            note_route(il, "kquant", "prefill");
            // Routed experts (bf16 router, top-k, grouped Q5_K gate/up + Q6_K down, weighted sum) over all `m` rows
            // into `out` ...
            let d = h_defer_routed(want, m, || routed_rows(weights, x, out, m, |xs, os, mi| moe_q5k_prefill_routed(moe, weights, il, xs, os, mi, s, gpu)))?;
            // ... then the gated shared expert once over all `m` rows (the prefill Q8_0 GEMM arm), added into `out`.
            let p = s.pf_sh_ptrs(m, gpu)?;
            h_defer_done(d, moe_shexp_q8(moe, weights, il, x, x_bf16, out, m, &p, gpu, d.as_ref())?);
            Ok(())
        }
        DTYPE_IQ4_XS => {
            note_route(il, "iq4xs", "prefill");
            // Routed experts (router, top-k, grouped gate/up + down, weighted sum) over all `m` rows into `out` ...
            let d = h_defer_routed(want, m, || routed_rows(weights, x, out, m, |xs, os, mi| moe_iq4xs_prefill_routed(moe, weights, il, xs, os, mi, s, gpu)))?;
            // ... then the gated shared expert once over all `m` rows (the prefill Q8_0 GEMM arm), added into `out`.
            let p = s.pf_sh_ptrs(m, gpu)?;
            h_defer_done(d, moe_shexp_q8(moe, weights, il, x, x_bf16, out, m, &p, gpu, d.as_ref())?);
            Ok(())
        }
        d => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no route"),
    }
}

/// `LAIATH_Q4M_VERIFY_PERROW_MOE` (default on; `0` disables): the per-row snapshot MTP verify runs every row
/// through the AR fused decode MoE ([`moe_verify_rows`]) instead of [`moe_prefill`].
pub(crate) fn verify_perrow_moe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_PERROW_MOE").map_or(true, |v| v != "0"))
}

/// Default of `LAIATH_Q4M_PREFILL_ONDEMAND_M`.
const PREFILL_ONDEMAND_M_DEFAULT: usize = 256;

/// Value of `LAIATH_Q4M_PREFILL_ONDEMAND_M`: unset = [`PREFILL_ONDEMAND_M_DEFAULT`], `0` = stage every chunk; an
/// unparsable value is an error.
fn parse_prefill_ondemand_m(v: Option<&str>) -> Result<usize> {
    let Some(v) = v else {
        return Ok(PREFILL_ONDEMAND_M_DEFAULT);
    };
    match v.parse::<usize>() {
        Ok(n) => Ok(n),
        Err(e) => bail!("LAIATH_Q4M_PREFILL_ONDEMAND_M={v:?}: not a row count ({e})"),
    }
}

#[cfg(test)]
thread_local! {
    /// Test override of [`prefill_ondemand_max_m`] (replaces the env read on this thread).
    static PREFILL_ONDEMAND_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Set (`Some`) or clear (`None`) the test override; returns the previous value.
#[cfg(test)]
pub(super) fn set_prefill_ondemand_override(v: Option<usize>) -> Option<usize> {
    PREFILL_ONDEMAND_OVERRIDE.with(|o| o.replace(v))
}

/// `LAIATH_Q4M_PREFILL_ONDEMAND_M` (default 256, read once): the largest prefill chunk of an offloaded layer that
/// loads only the routed experts instead of staging the whole layer; `0` = always stage.
fn prefill_ondemand_max_m() -> Result<usize> {
    #[cfg(test)]
    if let Some(v) = PREFILL_ONDEMAND_OVERRIDE.with(|o| o.get()) {
        return Ok(v);
    }
    static MAX: std::sync::OnceLock<std::result::Result<usize, String>> = std::sync::OnceLock::new();
    MAX.get_or_init(|| {
        let v = std::env::var_os("LAIATH_Q4M_PREFILL_ONDEMAND_M").map(|v| v.to_string_lossy().into_owned());
        parse_prefill_ondemand_m(v.as_deref()).map_err(|e| e.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

/// Lowercase dtype name of a verify MoE gate/up dtype for the `q4m_verify_moe` KERNEL-TIER lines (C-VERIFY).
pub(crate) fn verify_moe_dtype_name(dtype: u32) -> &'static str {
    match dtype {
        DTYPE_Q4_K => "q4_k",
        DTYPE_Q5_K => "q5_k",
        DTYPE_IQ4_XS => "iq4_xs",
        _ => "other",
    }
}

/// MoE of layer `il` over the `m` rows of an MTP verify as `m` AR decode MoE calls (WP-R1A): row t runs the fused
/// m = 1 kernel of its route (`moe_iq4xs_decode_fused` / `moe_q4k_decode_fused` / `moe_q5k_decode_fused`, shared
/// expert included) on `x` row t into `out` row t, so every row is bit-equal to the AR step on the same input. The
/// rows share the single-row scratch of `s` one after another on the in-order queue. Same in/out contract as
/// [`moe_prefill`].
pub(crate) fn moe_verify_rows(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize, s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe moe layer={il}: no such layer");
    };
    let moe = &layer.moe;
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    let hidden = weights.hidden_size;
    let dtype = moe.gate_exp_dtype;
    // C-GATE: an offloaded layer runs the pool-fed route + experts pair for all m rows, one call per range of at most
    // MOE_OFFLOAD_M_MAX rows (a DFlash2 verify is up to VERIFY_M_MAX = 8 rows wide).
    if weights.qwen4_offload.as_ref().is_some_and(|o| o.is_offloaded(il, &weights.layers)) {
        crate::model::kernels::kernel_tier_once("q4m_verify_moe", verify_moe_dtype_name(dtype), "offload");
        return super::qwen4moe_moe_offload::moe_offload_rows(moe, weights, il, x, out, m, s, "verify");
    }
    // WP-S1p12: the solo snapshot verify enters here, not `moe_decode_layer` (which only tests call with m > 1).
    if m > 1 && expert_union_on() {
        expert_union_probe(moe, weights, il, x, m, s)?;
    }
    // One weight read for the m rows (MoE m-row track, LAIATH_Q4M_VERIFY_MOE_MROW): row t is bit-equal to the m = 1
    // call below on row t.
    if dtype == DTYPE_Q4_K && (2..=kd1::MOE_Q4K_DECODE_ROWS_M_MAX).contains(&m) && verify_moe_mrow() {
        crate::model::kernels::kernel_tier_once("q4m_verify_moe", verify_moe_dtype_name(dtype), "fast");
        return moe_q4k_decode_rows_fused(moe, weights, il, x, out, m, s);
    }
    if dtype == DTYPE_IQ4_XS && (2..=kd1::MOE_Q4K_DECODE_ROWS_M_MAX).contains(&m) && verify_moe_mrow() {
        crate::model::kernels::kernel_tier_once("q4m_verify_moe", verify_moe_dtype_name(dtype), "fast");
        return moe_iq4xs_decode_rows_fused(moe, weights, il, x, out, m, s);
    }
    if dtype == DTYPE_Q5_K && (2..=kd1::MOE_Q4K_DECODE_ROWS_M_MAX).contains(&m) && verify_moe_mrow() {
        crate::model::kernels::kernel_tier_once("q4m_verify_moe", verify_moe_dtype_name(dtype), "fast");
        return moe_q5k_decode_rows_fused(moe, weights, il, x, out, m, s);
    }
    crate::model::kernels::kernel_tier_once("q4m_verify_moe", verify_moe_dtype_name(dtype), "perrow");
    super::qwen4moe_verify::igpu_verify_rowloop_refuse("moe_rows", m, true, !verify_moe_mrow())?;
    for t in 0..m {
        let (xt, ot) = unsafe { (x.add(t * hidden), out.add(t * hidden)) };
        match dtype {
            DTYPE_Q4_K => moe_q4k_decode_fused(moe, weights, il, xt, ot, s)?,
            DTYPE_Q5_K => moe_q5k_decode_fused(moe, weights, il, xt, ot, s)?,
            DTYPE_IQ4_XS => moe_iq4xs_decode_fused(moe, weights, il, xt, ot, s)?,
            d => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no route"),
        }
    }
    Ok(())
}

/// MoE of layer `il` over the `m` rows (1..=`s.rows`, up to 80) of a batched verify in ONE m-row call of the layer's
/// route (`moe_*_decode_rows`, KB2: each distinct routed expert of the union of all rows read once). Unlike
/// [`moe_verify_rows`] there is no per-row loop and no knob: a dtype or shape the rows kernels do not take is an error
/// (no serial alternative, DA-1). Same in/out contract as [`moe_verify_rows`].
pub(crate) fn moe_verify_rows_batch(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize, s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe moe layer={il}: no such layer");
    };
    let moe = &layer.moe;
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    if m == 0 || m > s.rows {
        bail!("qwen4moe moe layer={il}: batched m={m} outside 1..={}", s.rows);
    }
    match moe.gate_exp_dtype {
        DTYPE_Q4_K => moe_q4k_decode_rows_fused(moe, weights, il, x, out, m, s),
        DTYPE_IQ4_XS => moe_iq4xs_decode_rows_fused(moe, weights, il, x, out, m, s),
        DTYPE_Q5_K => moe_q5k_decode_rows_fused(moe, weights, il, x, out, m, s),
        d => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no rows route"),
    }
}

/// MoE of layer `il` over `rows` rows for the batched body (WP-MOE2; plan.md 30.2): rows == 1 runs the fused m = 1
/// symbol of the dtype; more rows run ONE PR 297 rows call per `q4m_rows_ranges(rows, Some(MOE_Q4K_DECODE_ROWS_M_MAX))`
/// range (row t bit-equal to the m = 1 symbol; a one-row tail range runs the m = 1 symbol). Reads no knob. Same in/out
/// contract as [`moe_decode`]; the ranges share the scratch of `s` one after another on the in-order queue.
pub(crate) fn moe_rows_fused(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, rows: usize, s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe moe layer={il}: no such layer");
    };
    let moe = &layer.moe;
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    if rows == 0 {
        bail!("qwen4moe moe layer={il}: rows=0");
    }
    let hidden = weights.hidden_size;
    let dtype = moe.gate_exp_dtype;
    // C-GATE (main #337): an offloaded trunk layer has no resident routed views; it runs the pool-fed route + experts
    // pair per range of at most MOE_OFFLOAD_M_MAX rows (each row bit-equal to the m = 1 kernel, as for decode).
    if weights.qwen4_offload.as_ref().is_some_and(|o| o.is_offloaded(il, &weights.layers)) {
        return super::qwen4moe_moe_offload::moe_offload_rows(moe, weights, il, x, out, rows, s, "decode");
    }
    // The rows kernels take up to MOE_Q4K_DECODE_ROWS_M_MAX (80) rows; a range never exceeds the scratch rows.
    for (r0, len) in kd1::q4m_rows_ranges(rows, Some(kd1::MOE_Q4K_DECODE_ROWS_M_MAX.min(s.rows))) {
        let (xt, ot) = unsafe { (x.add(r0 * hidden), out.add(r0 * hidden)) };
        match (dtype, len) {
            (DTYPE_Q4_K, 1) => moe_q4k_decode_fused(moe, weights, il, xt, ot, s)?,
            (DTYPE_Q5_K, 1) => moe_q5k_decode_fused(moe, weights, il, xt, ot, s)?,
            (DTYPE_IQ4_XS, 1) => moe_iq4xs_decode_fused(moe, weights, il, xt, ot, s)?,
            (DTYPE_Q4_K, _) => moe_q4k_decode_rows_fused(moe, weights, il, xt, ot, len, s)?,
            (DTYPE_Q5_K, _) => moe_q5k_decode_rows_fused(moe, weights, il, xt, ot, len, s)?,
            (DTYPE_IQ4_XS, _) => moe_iq4xs_decode_rows_fused(moe, weights, il, xt, ot, len, s)?,
            (d, _) => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no route"),
        }
    }
    Ok(())
}

/// `LAIATH_Q4M_VERIFY_MOE_MROW` (default on; `0` disables): [`moe_verify_rows`] runs every MoE layer of an MTP verify
/// (2 <= m <= 5; Q4_K, IQ4_XS and Q5_K gate/up) in one m-row call ([`moe_q4k_decode_rows_fused`],
/// [`moe_iq4xs_decode_rows_fused`], [`moe_q5k_decode_rows_fused`]) instead of m AR calls.
pub(crate) fn verify_moe_mrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_MOE_MROW").map_or(true, |v| v != "0"))
}

/// Q4_K gate/up layer over the `m` rows of an MTP verify (2 <= m <= 5) in the 3-launch
/// `laiath_qwen4moe_moe_q4k_decode_rows` (each distinct routed expert, the router and the shared expert read once;
/// row t bit-equal to [`moe_q4k_decode_fused`] on row t). Same checks and the same scratch as the m = 1 call, row t
/// at row offset t (the scratch holds `MOE_M_MAX` rows).
pub(super) fn moe_q4k_decode_rows_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_Q4K_DECODE_SHAPE || m > s.rows {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode_rows: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, m {m}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_Q4_K || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q4_K / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q4k_soa.as_ref(), moe.up_exps_q4k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q4_k soa: no SOA view (gate_exps_q4k_soa / up_exps_q4k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode_rows: no bf16 router (gate_inp_bf16 is None)");
    };
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode_rows: LAIATH_Q5K_SHUFFLE set, the kernel reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode_rows: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode_rows: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    q4k_rows_xdump(il, x, m, hidden);
    check_rc(il, dtype, "moe_q4k_decode_rows", unsafe {
        kd1::laiath_qwen4moe_moe_q4k_decode_rows(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qs.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(),
            hidden as i32, ffn as i32, n_experts as i32, k as i32, m as i32)
    })
}

/// IQ4_XS gate/up layer over the `m` rows of an MTP verify (2 <= m <= 5) in the 3-launch
/// `laiath_qwen4moe_moe_iq4xs_decode_rows` (each distinct routed expert read once for the m rows; row t bit-equal to
/// [`moe_iq4xs_decode_fused`] on row t). Same checks and the same scratch as the m = 1 call, row t at row offset t.
pub(super) fn moe_iq4xs_decode_rows_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_IQ4XS_DECODE_SHAPE || m > s.rows {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode_rows: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, m {m}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_IQ4_XS || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not IQ4_XS / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode_rows: LAIATH_Q5K_SHUFFLE set, the kernel reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode_rows: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode_rows: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    h_iq4_rows_xdump(il, x, m, hidden);
    check_rc(il, dtype, "moe_iq4xs_decode_rows", unsafe {
        kd1::laiath_qwen4moe_moe_iq4xs_decode_rows(
            x, moe.gate_inp.as_ptr() as *const f32, moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), hidden as i32, ffn as i32, n_experts as i32, k as i32, m as i32)
    })
}

/// Q5_K gate/up layer over the `m` rows of an MTP verify (2 <= m <= 5) in the 3-launch
/// `laiath_qwen4moe_moe_q5k_decode_rows` (each distinct routed expert's gate/up read once for the m rows; row t
/// bit-equal to [`moe_q5k_decode_fused`] on row t). Same checks and the same scratch as the m = 1 call, row t at row
/// offset t (xs at `s.sh_gate` row stride 64, tickets `s.q5k_ctr[t]`).
pub(super) fn moe_q5k_decode_rows_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    const DTYPE_Q6_K: u32 = 14;
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_Q5K_DECODE_SHAPE || m > s.rows {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, m {m}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_Q5_K || moe.down_exp_dtype != DTYPE_Q6_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q5_K / Q6_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q5_k soa: no SOA view (gate_exps_q5k_soa / up_exps_q5k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q6k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q6_k soa: no SOA view (down_exps_q6k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows: LAIATH_Q5K_SHUFFLE set, the fused decode reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_q5k_decode_rows", unsafe {
        kd1::laiath_qwen4moe_moe_q5k_decode_rows(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qh.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qh.as_ptr(), uq.qs.as_ptr(),
            dq.ql.as_ptr(), dq.qh.as_ptr(), dq.scales.as_ptr() as *const i8, dq.d.as_ptr() as *const u16,
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), s.sh_gate.as_mut_ptr(),
            s.q5k_ctr.as_mut_ptr(), hidden as i32, ffn as i32, n_experts as i32, k as i32, m as i32)
    })
}

/// IQ4_XS prefill routed part over all `m` rows (1 <= m <= `MOE_IQ4_PREFILL_M_MAX`) in the grouped-XMX
/// `laiath_qwen4moe_moe_iq4_prefill` (round P1): router, top-8 softmax, per-expert gate/up SwiGLU and Q5_K SOA down,
/// slot-order weighted sum; writes the routed result to `out` (no shared expert). Scratch: `s.pf_routed` (grown to
/// `m`). No fallback: another dtype, layout or shape, `m` above the maximum, LAIATH_Q5K_SHUFFLE or rc != 0 is an
/// error naming layer, dtype and op.
#[allow(clippy::too_many_arguments)]
fn moe_iq4xs_prefill_routed(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_IQ4_PREFILL_SHAPE {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4_prefill: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}) unsupported");
    }
    if m == 0 || m > kd1::MOE_IQ4_PREFILL_M_MAX {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4_prefill: m={m} outside 1..={}", kd1::MOE_IQ4_PREFILL_M_MAX);
    }
    if moe.up_exp_dtype != DTYPE_IQ4_XS || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not IQ4_XS / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4_prefill: LAIATH_Q5K_SHUFFLE set, the prefill kernel reads the legacy Q5_K qh layout only");
    }
    let (scratch, scratch_bytes) = s.pf_routed_scratch(m, gpu)?;
    check_rc(il, dtype, "moe_iq4_prefill", unsafe {
        kd1::laiath_qwen4moe_moe_iq4_prefill(
            x, moe.gate_inp.as_ptr() as *const f32, moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            out, scratch, scratch_bytes as i64, m as i32, hidden as i32, ffn as i32, n_experts as i32, k as i32)
    })
}

/// Q4_K prefill routed part over all `m` rows (1 <= m <= `MOE_KQ_PREFILL_M_MAX`) in the grouped-XMX
/// `laiath_qwen4moe_moe_kq_prefill` (round P2): bf16 router, top-8 softmax, per-expert Q4_K gate/up SwiGLU and Q5_K
/// SOA down, slot-order weighted sum; writes the routed result to `out` (no shared expert). Scratch: `s.pf_routed`
/// (grown to `m`). No fallback: another dtype, layout or shape, a missing SOA view or bf16 router, `m` above the
/// maximum, LAIATH_Q5K_SHUFFLE or rc != 0 is an error naming layer, dtype and op.
#[allow(clippy::too_many_arguments)]
fn moe_q4k_prefill_routed(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_KQ_PREFILL_SHAPE {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}) unsupported");
    }
    if m == 0 || m > kd1::MOE_KQ_PREFILL_M_MAX {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: m={m} outside 1..={}", kd1::MOE_KQ_PREFILL_M_MAX);
    }
    if moe.up_exp_dtype != DTYPE_Q4_K || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q4_K / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q4k_soa.as_ref(), moe.up_exps_q4k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q4_k soa: no SOA view (gate_exps_q4k_soa / up_exps_q4k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: LAIATH_Q5K_SHUFFLE set, the prefill kernel reads the legacy Q5_K qh layout only");
    }
    let (scratch, scratch_bytes) = s.pf_routed_scratch(m, gpu)?;
    check_rc(il, dtype, "moe_kq_prefill", unsafe {
        kd1::laiath_qwen4moe_moe_kq_prefill(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qs.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            out, scratch, scratch_bytes as i64, m as i32, hidden as i32, ffn as i32, n_experts as i32, k as i32)
    })
}

/// Q5_K prefill routed part over all `m` rows (1 <= m <= `MOE_Q5K_PREFILL_M_MAX`) in the grouped-XMX
/// `laiath_qwen4moe_moe_q5k_prefill`: bf16 router, top-8 softmax, per-expert Q5_K gate/up SwiGLU and Q6_K SOA down,
/// slot-order weighted sum; writes the routed result to `out` (no shared expert). Scratch: `s.pf_routed` (grown to
/// `m`). No fallback: another dtype, layout or shape, a missing SOA view or bf16 router, `m` above the maximum,
/// LAIATH_Q5K_SHUFFLE or rc != 0 is an error naming layer, dtype and op.
#[allow(clippy::too_many_arguments)]
fn moe_q5k_prefill_routed(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    const DTYPE_Q6_K: u32 = 14;
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if (hidden, ffn, n_experts, k) != kd1::MOE_Q5K_PREFILL_SHAPE {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_prefill: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}) unsupported");
    }
    if m == 0 || m > kd1::MOE_Q5K_PREFILL_M_MAX {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_prefill: m={m} outside 1..={}", kd1::MOE_Q5K_PREFILL_M_MAX);
    }
    if moe.up_exp_dtype != DTYPE_Q5_K || moe.down_exp_dtype != DTYPE_Q6_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q5_K / Q6_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q5_k soa: no SOA view (gate_exps_q5k_soa / up_exps_q5k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q6k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q6_k soa: no SOA view (down_exps_q6k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_prefill: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_prefill: LAIATH_Q5K_SHUFFLE set, the prefill kernel reads the legacy Q5_K qh layout only");
    }
    let (scratch, scratch_bytes) = s.pf_routed_scratch(m, gpu)?;
    check_rc(il, dtype, "moe_q5k_prefill", unsafe {
        kd1::laiath_qwen4moe_moe_q5k_prefill(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qh.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qh.as_ptr(), uq.qs.as_ptr(),
            dq.ql.as_ptr(), dq.qh.as_ptr(), dq.scales.as_ptr() as *const i8, dq.d.as_ptr() as *const u16,
            out, scratch, scratch_bytes as i64, m as i32, hidden as i32, ffn as i32, n_experts as i32, k as i32)
    })
}

/// K-quant arm (C-MOE): scratch2 <- x, bf16 sync, shared `moe_forward`, f32 `moe_accum` -> `out`.
#[allow(clippy::too_many_arguments)]
fn moe_kquant(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    let hidden = weights.hidden_size;
    let dtype = moe.gate_exp_dtype;
    let bytes = (m * hidden * std::mem::size_of::<f32>()) as i64;
    if x != buf.scratch2.as_ptr() {
        let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(buf.scratch2.as_mut_ptr() as *mut u8, x as *const u8, bytes) };
        check_rc(il, dtype, "copy x -> scratch2", rc)?;
    }
    // The router reads the bf16 shadow at seq_len 1; keep it equal to the f32 rows.
    bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, m * hidden);
    super::qwen::layer_dispatch::moe_forward(moe, weights, buf, m, gpu, il)?;
    // `moe_forward_qwen` may leave only the bf16 mirror fresh (decode.rs:1514): f32 is authoritative here.
    // It writes the bf16 mirror only when it hands the kernel bf16 I/O pointers (`seq_len == 1 || bf16_io_ok`,
    // moe_qwen.rs fused per-token call); for m > 1 without bf16 I/O the f32 `moe_accum` is the only output and
    // the mirror is stale, so copying it back would overwrite the result.
    let bf16_written = m == 1 || super::qwen::phase_state::moe_bf16_io_ok();
    if bf16_written && buf.moe_accum_bf16.is_some() && buf.scratch2_bf16.is_some() {
        bf16_act::sync_from_bf16(&buf.moe_accum_bf16, &buf.moe_accum, m * hidden);
    }
    if out as *const f32 != buf.moe_accum.as_ptr() {
        // Ordered async copy on the in-order queue (anchored at the next kernel submit, gpu_runtime.cpp
        // EventChainLazy): the blocking copy drained the queue once per K-quant layer. Every consumer of `out`
        // is a kernel (the next COMBINE / the head) or follows a queue drain.
        let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(out as *mut u8, buf.moe_accum.as_ptr() as *const u8, bytes) };
        check_rc(il, dtype, "copy moe_accum -> out", rc)?;
    }
    Ok(())
}

/// IQ4_XS arm = KD1 B.0 decode steps 1-5 over `m <= MOE_M_MAX` rows (64-row shared-expert scratch).
#[allow(clippy::too_many_arguments)]
fn moe_iq4xs_rows(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    moe_iq4xs_routed(moe, weights, il, x, out, m, s)?;
    let p = s.sh_ptrs();
    moe_shexp_q8(moe, weights, il, x, None, out, m, &p, gpu, None).map(|_| ())
}

/// KD1 B.0 steps 1-4 (router, top-k softmax, E1, Q5_K down, weighted sum) over `m <= MOE_M_MAX` rows: writes
/// the routed result to `out`.
#[allow(clippy::too_many_arguments)]
fn moe_iq4xs_routed(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch,
) -> Result<()> {
    let hidden = weights.hidden_size;
    let n_experts = weights.n_experts;
    let k = weights.n_experts_used;
    let ffn = weights.intermediate_size;
    let dtype = moe.gate_exp_dtype;
    if m == 0 || m > s.rows {
        bail!("qwen4moe moe layer={il}: routed m={m} outside 1..={}", s.rows);
    }
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    if moe.up_exp_dtype != DTYPE_IQ4_XS {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} != gate dtype", moe.up_exp_dtype);
    }
    if moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: down dtype {} != {DTYPE_Q5_K}", moe.down_exp_dtype);
    }
    if hidden % QK_K != 0 || ffn % QK_K != 0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: hidden {hidden} / ffn {ffn} not a multiple of {QK_K}");
    }
    let (mi, rows) = (m as i32, (m * k) as i32);

    // 1. router + softmax top-k (token-major rows r = t*k + j).
    check_rc(il, dtype, "router matvec", unsafe {
        elementwise::laiath_matvec_f32_batched(
            moe.gate_inp.as_ptr() as *const f32, x, s.logits.as_mut_ptr(), mi, n_experts as i32, hidden as i32)
    })?;
    check_rc(il, dtype, "top_k_softmax", unsafe {
        elementwise::laiath_top_k_softmax_batched(
            s.logits.as_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), mi, n_experts as i32, k as i32)
    })?;

    // 2. E1: act = silu(Wg x) * (Wu x).
    let gate_stride = (ffn * (hidden / QK_K) * IQ4XS_BLOCK_BYTES) as i64;
    check_rc(il, dtype, "E1 gate_up_swiglu", unsafe {
        kd1::laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
            moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(), gate_stride, x, s.topk_idx.as_ptr(), s.act.as_mut_ptr(),
            rows, ffn as i32, hidden as i32, k as i32, n_experts as i32)
    })?;

    // 3. down (Q5_K SOA, batched over the m*k (token, slot) rows, device expert ids).
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    check_rc(il, dtype, "down q5_k soa batched", unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
            dq.d.as_ptr(), dq.dmin.as_ptr(), dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            s.topk_idx.as_ptr(), s.act.as_ptr(), s.down_out.as_mut_ptr(), hidden as i32, ffn as i32, rows)
    })?;

    // 4. weighted combine over the k experts (fixed order, no residual).
    check_rc(il, dtype, "weighted_sum", unsafe {
        elementwise::laiath_moe_weighted_sum_f32_m(
            s.down_out.as_ptr(), s.topk_wgt.as_ptr(), std::ptr::null(), out, std::ptr::null_mut(),
            mi, k as i32, hidden as i32)
    })
}

/// `LAIATH_Q4M_SHEXP_GLUE=0`: old shared-expert prefill chain (f32 swiglu, staged down, matvec + sigmoid +
/// scaled_add). Default: the fused glue path in `moe_shexp_q8`.
fn shexp_glue_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_SHEXP_GLUE").map_or(true, |v| v != "0"))
}

/// KD1 B.0 step 5: shared expert (Q8_0 trio) with the sigmoid gate over `m` rows of `x`, added into `out`.
/// `p` holds at least `m` rows. `quant_matvec_batched_soa_kq` takes its oneDNN Q8_0 GEMM arm when
/// `prefill_onednn_rows(m)` holds (`m > 64`, or `m >= LAIATH_QWEN4_SMALLM_ONEDNN` in a small-m prefill scope).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
/// `LAIATH_Q4M_PAIR_GEMM=0`: shared-expert gate / up as two single GEMMs (default: one batched pair GEMM,
/// bit-identical, `prefill_onednn_rows(m)`, both Q8_0 with the bf16 input).
pub(crate) fn pair_gemm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_PAIR_GEMM").ok().as_deref() != Some("0"))
}

fn moe_shexp_q8(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, x_bf16: Option<*const u16>, out: *mut f32,
    m: usize, p: &ShexpPtrs, gpu: &GpuDevice, defer: Option<&laiath_kernels::hc_mix::MoeDeferred>,
) -> Result<bool> {
    let hidden = weights.hidden_size;
    let shared_ffn = weights.intermediate_size;
    let mi = m as i32;
    let sh = |op: &str, dt: u32, packed: *const u8, soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
              kq: &Option<crate::model::weights::KQuantSoa>, input: *const f32, dst: *mut f32, nrows: usize, ncols: usize| -> Result<()> {
        check_rc(il, dt, op, unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(dt, packed, soa, kq, input, dst, mi, nrows as i32, ncols as i32, gpu)
        })
    };
    // gate / up: the bf16-in entries when the caller has x's RNE bf16 copy (else the f32-in staging path).
    let shb = |op: &str, dt: u32, packed: *const u8, soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
               kq: &Option<crate::model::weights::KQuantSoa>, dst: *mut f32| -> Result<()> {
        check_rc(il, dt, op, unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in(
                dt, packed, soa, kq, x_bf16, x, dst, mi, shared_ffn as i32, hidden as i32, gpu)
        })
    };
    let pair_done = match (x_bf16, &moe.gate_shexp_kq_soa, &moe.up_shexp_kq_soa) {
        (Some(xb), Some(crate::model::weights::KQuantSoa::Q8_0 { scales: s0, values: v0 }),
         Some(crate::model::weights::KQuantSoa::Q8_0 { scales: s1, values: v1 }))
            if crate::model::utils::prefill_onednn_rows(m) && pair_gemm_enabled() && moe.shexp_dtype == 8 && moe.up_shexp_dtype == 8 =>
        {
            let rc = unsafe {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_pair(
                    s0.as_ptr() as *const u16, v0.as_ptr() as *const i8, s1.as_ptr() as *const u16,
                    v1.as_ptr() as *const i8, xb, p.gate, p.up, mi, shared_ffn as i32, hidden as i32)
            };
            if rc != -5 { check_rc(il, moe.shexp_dtype, "shexp gate+up pair", rc)?; }
            rc == 0
        }
        _ => false,
    };
    if pair_done {
    } else if x_bf16.is_some() {
        shb("shexp gate", moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa, p.gate)?;
        shb("shexp up", moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_soa, &moe.up_shexp_kq_soa, p.up)?;
    } else {
        sh("shexp gate", moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
           x, p.gate, shared_ffn, hidden)?;
        sh("shexp up", moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
           x, p.up, shared_ffn, hidden)?;
    }
    // Glue path (`prefill_onednn_rows(m)`, Q8_0 down): gate = sigmoid(row dot) first, swiglu straight to RNE bf16 in the `act`
    // buffer (= the down GEMM's own staging, bit-identical), and the down GEMM adds `scalar[t] * down[t, :]` into
    // `out` in its epilogue (oneDNN binary_mul + sum post-ops). rc -5 (WOQ arm / K % 256) -> the old chain.
    if crate::model::utils::prefill_onednn_rows(m) && shexp_glue_enabled() && moe.down_shexp_dtype == 8 {
        if let Some(crate::model::weights::KQuantSoa::Q8_0 { scales, values }) = &moe.down_shexp_kq_soa {
            let dbg = laiath_diag::diag_env!("LAIATH_Q4M_SHEXP_GLUE_DBG").is_ok_and(|v| v == "1");
            let ds = |tag: &str| if dbg { let t = std::time::Instant::now(); gpu.sync(); eprintln!("[shexp_glue_dbg] il={il} {tag} sync_ms={:.2}", t.elapsed().as_secs_f64() * 1e3); };
            ds("enter");
            check_rc(il, moe.shexp_dtype, "shexp gate rowdot_sigmoid", unsafe {
                kd1::laiath_qwen4moe_rowdot_sigmoid(x, moe.gate_inp_shexp.as_ptr() as *const f32, p.scalar, mi, hidden as i32)
            })?;
            ds("rowdot");
            let act_bf16 = p.act as *mut u16;
            check_rc(il, moe.shexp_dtype, "shexp swiglu_bf16", unsafe {
                kd1::laiath_qwen4moe_swiglu_bf16(p.gate as *const f32, p.up as *const f32, act_bf16, (m * shared_ffn) as i32)
            })?;
            ds("swiglu_bf16");
            // q4m-dec-H4 deferred routed combine: out gets S alone (no sum post-op); the next hc combine adds C.
            let rc = unsafe {
                if defer.is_some() {
                    laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_rowscale_set(
                        scales.as_ptr() as *const u16, values.as_ptr() as *const i8, act_bf16 as *const u16, out,
                        p.scalar as *const f32, mi, hidden as i32, shared_ffn as i32)
                } else {
                    laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_rowscale_acc(
                        scales.as_ptr() as *const u16, values.as_ptr() as *const i8, act_bf16 as *const u16, out,
                        p.scalar as *const f32, mi, hidden as i32, shared_ffn as i32)
                }
            };
            ds("down_acc");
            if rc != -5 {
                return check_rc(il, moe.down_shexp_dtype, "shexp down rowscale_acc", rc).map(|_| defer.is_some());
            }
            static FB: std::sync::Once = std::sync::Once::new();
            FB.call_once(|| eprintln!("[moe] qwen4moe shexp glue: rowscale_acc rc -5, old down chain"));
        }
    }
    // q4m-dec-H4: a deferred routed combine that the glue path did not take is materialised here (normal kernel).
    if let Some(d) = defer {
        check_rc(il, moe.shexp_dtype, "h moe defer flush", unsafe { laiath_kernels::hc_mix::h_moe_defer_flush(d, out) })?;
    }
    check_rc(il, moe.shexp_dtype, "shexp swiglu", unsafe {
        elementwise::laiath_esimd_swiglu(p.gate as *const f32, p.up as *const f32, p.act, (m * shared_ffn) as i32)
    })?;
    sh("shexp down", moe.down_shexp_dtype, moe.down_shexp.as_ptr(), &moe.down_shexp_soa, &moe.down_shexp_kq_soa,
       p.act as *const f32, p.down, hidden, shared_ffn)?;
    check_rc(il, moe.shexp_dtype, "shexp gate_inp", unsafe {
        elementwise::laiath_matvec_f32_batched(moe.gate_inp_shexp.as_ptr() as *const f32, x, p.scalar, mi, 1, hidden as i32)
    })?;
    check_rc(il, moe.shexp_dtype, "shexp sigmoid", unsafe {
        elementwise::laiath_esimd_sigmoid(p.scalar as *const f32, p.scalar, mi)
    })?;
    check_rc(il, moe.shexp_dtype, "shexp scaled_add", unsafe {
        elementwise::laiath_scaled_add_ptr_m(out, p.down as *const f32, p.scalar as *const f32, mi, hidden as i32)
    })?;
    Ok(false)
}

// ---- q4m-dec-H4 LAIATH_H_MOE_DEFER (default off) ----
// The prefill layer loop asks the next moe_prefill to skip the routed combine (h_moe_defer_request); the routed call
// records down / pos / wgt instead of writing C, the shared expert writes S = its gated down alone into `out`, and the
// next layer's hc combine computes block_out = fl(C + S) in-kernel (laiath_esimd_hc_combine_norm_rms_moe), bit-equal to
// the combine + sum post-op chain. h_moe_defer_take hands the record to the loop (None: nothing deferred, out = C + S).
thread_local! {
    static H_DEFER_REQ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static H_DEFER_OUT: std::cell::Cell<Option<laiath_kernels::hc_mix::MoeDeferred>> = const { std::cell::Cell::new(None) };
}

/// `LAIATH_H_MOE_DEFER=1` (default off).
pub(crate) fn h_moe_defer_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_H_MOE_DEFER").is_ok_and(|v| v == "1"))
}

/// Ask the next [`moe_prefill`] (this thread) to defer its routed combine.
pub(crate) fn h_moe_defer_request(on: bool) {
    H_DEFER_REQ.with(|r| r.set(on));
    H_DEFER_OUT.with(|o| o.set(None));
}

/// The deferred combine of the last [`moe_prefill`] (once), or None (then `out` holds the full MoE output).
pub(crate) fn h_moe_defer_take() -> Option<laiath_kernels::hc_mix::MoeDeferred> {
    H_DEFER_OUT.with(|o| o.take())
}

fn h_defer_routed(
    want: bool, m: usize, f: impl FnOnce() -> Result<()>,
) -> Result<Option<laiath_kernels::hc_mix::MoeDeferred>> {
    if !want {
        return f().map(|_| None);
    }
    laiath_kernels::hc_mix::h_moe_defer_arm(true);
    let r = f();
    let d = laiath_kernels::hc_mix::h_moe_defer_pending();   // also disarms
    r?;
    if let Some(d) = d.as_ref().filter(|d| d.m != m) {
        bail!("qwen4moe moe: deferred combine rows {} != m {m}", d.m);
    }
    Ok(d)
}

fn h_defer_done(d: Option<laiath_kernels::hc_mix::MoeDeferred>, s_only: bool) {
    if s_only {
        H_DEFER_OUT.with(|o| o.set(d));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::GgufFile;

    /// R5 / U1: the adapter on one real K-quant layer (layer 8) equals the shared `moe_forward_qwen`
    /// reference output with no residual. Control: a different input row gives a different output.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn adapter_kquant_layer_equals_reference() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
        let il = 8usize;
        let mut layer = weights.load_layer(il, &gpu).expect("load_layer");
        assert!(matches!(layer.moe.gate_exp_dtype, DTYPE_Q4_K | DTYPE_Q5_K), "layer {il} is not a K-quant layer");
        let hidden = weights.hidden_size;
        // The engine's bf16 router shadow (weights.rs: built after the layers load when bf16_act is on).
        if bf16_act::is_enabled() && layer.moe.gate_inp_bf16.is_none() {
            let n = layer.moe.gate_inp.len();
            let b = gpu.alloc::<u16>(n).expect("alloc gate_inp_bf16");
            let rc = unsafe {
                elementwise::laiath_esimd_f32_to_bf16_copy(layer.moe.gate_inp.as_ptr() as *const f32, b.as_mut_ptr(), n as i32)
            };
            assert_eq!(rc, 0, "gate_inp bf16 conversion");
            layer.moe.gate_inp_bf16 = Some(b);
        }

        let mut buf = ScratchBuffers::alloc_soa(&gpu, 1, 1, &weights).expect("scratch");
        let mut s = Qwen4MoeMoeScratch::alloc(&gpu, weights.n_experts, weights.n_experts_used, weights.intermediate_size, hidden)
            .expect("moe scratch");

        let row = |seed: u32| -> Vec<f32> {
            (0..hidden as u32)
                .map(|i| (((i.wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(7919))) >> 8) & 0xffff) as f32 / 32768.0 - 1.0)
                .collect()
        };
        let run_ref = |buf: &mut ScratchBuffers, x: &[f32]| -> Vec<f32> {
            buf.scratch2.copy_from_host(x).unwrap();
            bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, hidden);
            super::super::qwen::layer_dispatch::moe_forward(&layer.moe, &weights, buf, 1, &gpu, il).unwrap();
            if buf.moe_accum_bf16.is_some() && buf.scratch2_bf16.is_some() {
                bf16_act::sync_from_bf16(&buf.moe_accum_bf16, &buf.moe_accum, hidden);
            }
            let mut v = vec![0f32; hidden];
            buf.moe_accum.copy_to_host(&mut v).unwrap();
            v
        };

        let x0 = row(1);
        let reference = run_ref(&mut buf, &x0);
        let xdev = gpu.alloc::<f32>(hidden).unwrap();
        let odev = gpu.alloc::<f32>(hidden).unwrap();
        xdev.copy_from_host(&x0).unwrap();
        // The K-quant chain adapter (m > 1 rows still take it) is bit-equal.
        moe_kquant(&layer.moe, &weights, il, xdev.as_ptr(), odev.as_mut_ptr(), 1, &mut buf, &gpu).unwrap();
        gpu.sync(); // the result copy is async (ordered before the next kernel, not before a host read)
        let mut got = vec![0f32; hidden];
        odev.copy_to_host(&mut got).unwrap();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert!(reference.iter().any(|v| *v != 0.0), "reference output is all zero");
        assert_eq!(bits(&got), bits(&reference), "adapter output differs from the moe_forward_qwen reference");
        // m = 1 on a Q4_K layer takes the fused `moe_q4k_decode_fused` (f32 intermediates): within 1e-2 of
        // max |ref| of the chain, whose routed sum and output are rounded to bf16.
        if layer.moe.gate_exp_dtype == DTYPE_Q4_K {
            moe_decode_layer(&layer.moe, &weights, il, xdev.as_ptr(), odev.as_mut_ptr(), 1, &mut s, &mut buf, &gpu).unwrap();
            let mut fused = vec![0f32; hidden];
            odev.copy_to_host(&mut fused).unwrap();
            let mx = reference.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = fused.iter().zip(&reference).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            println!("adapter layer={il} fused m=1 vs reference: max_abs {d:e} max_ref {mx:e}");
            assert!(d <= 1e-2 * mx, "fused m=1 decode differs from the reference: {d} vs max {mx}");
        }

        // Control: another input row must change the output (the comparison is not vacuous).
        let other = run_ref(&mut buf, &row(2));
        assert_ne!(bits(&other), bits(&reference), "control: a different input gives the same output");
    }

    /// U19 / DA-18: on an IQ4_XS layer (layer 0) loaded and converted like the engine does, the E1 route's
    /// down step (Q5_K SOA, device expert ids) equals the host Q5_K reference per (token, slot) row.
    /// Control: row 0 against the reference of a different expert is far off.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn iq4xs_layer_soa_down_equals_host_reference() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        let il = 0usize;
        let layer = &weights.layers[il];
        assert_eq!(layer.moe.gate_exp_dtype, DTYPE_IQ4_XS, "layer 0 gate dtype");
        assert_eq!(layer.moe.down_exp_dtype, DTYPE_Q5_K, "layer 0 down dtype");
        assert_eq!(layer.moe.down_exps.len(), 0, "AOS down view must be gone after the uniform conversion");
        assert!(layer.moe.down_exps_q5k_soa.is_some(), "layer 0 has no Q5_K SOA down view");
        assert!(layer._kq_source_arena.is_none(), "layer 0 _kq_source_arena not freed");

        let (hidden, ffn, k, n_experts) = (weights.hidden_size, weights.intermediate_size, weights.n_experts_used, weights.n_experts);
        let m = 2usize;
        let mut buf = ScratchBuffers::alloc_soa(&gpu, 1, 1, &weights).expect("scratch");
        let mut s = Qwen4MoeMoeScratch::alloc(&gpu, n_experts, k, ffn, hidden).expect("moe scratch");
        let row = |seed: u32| -> Vec<f32> {
            (0..hidden as u32)
                .map(|i| (((i.wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(7919))) >> 8) & 0xffff) as f32 / 32768.0 - 1.0)
                .collect()
        };
        let mut x = row(1);
        x.extend(row(2));
        let xdev = gpu.alloc::<f32>(m * hidden).unwrap();
        let odev = gpu.alloc::<f32>(m * hidden).unwrap();
        xdev.copy_from_host(&x).unwrap();
        moe_decode_layer(&layer.moe, &weights, il, xdev.as_ptr(), odev.as_mut_ptr(), m, &mut s, &mut buf, &gpu)
            .expect("moe_decode_layer m=2");
        gpu.sync(); // a K-quant layer's result copy is async (ordered before the next kernel only)

        let rows = m * k;
        let mut topk = vec![0i32; rows];
        let mut act = vec![0f32; rows * ffn];
        let mut down = vec![0f32; rows * hidden];
        s.topk_idx.copy_to_host(&mut topk).unwrap();
        s.act.copy_to_host(&mut act).unwrap();
        s.down_out.copy_to_host(&mut down).unwrap();
        let mut out = vec![0f32; m * hidden];
        odev.copy_to_host(&mut out).unwrap();

        let down_w = weights.read_tensor_bytes("blk.0.ffn_down_exps.weight").expect("read down_exps");
        let b = hidden * (ffn / QK_K) * 176;
        let reference = |e: usize, r: usize| -> Vec<f32> {
            let mut y = vec![0f32; hidden];
            laiath_model::reference::dequant::dequant_matvec_q5_k(&down_w[e * b..(e + 1) * b], &act[r * ffn..(r + 1) * ffn], &mut y, hidden, ffn);
            y
        };
        let ratio = |got: &[f32], want: &[f32]| -> (f32, f32) {
            let mx = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = got.iter().zip(want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            (d / mx.max(f32::MIN_POSITIVE), mx)
        };
        for r in 0..rows {
            let e = topk[r];
            assert!(e >= 0 && (e as usize) < n_experts, "row {r}: expert id {e} outside 0..{n_experts}");
            let want = reference(e as usize, r);
            let (rel, mx) = ratio(&down[r * hidden..(r + 1) * hidden], &want);
            assert!(mx > 0.0, "row {r}: reference is all zero");
            assert!(rel <= 1e-4, "row {r} expert {e}: max|got-ref|/max|ref| = {rel} > 1e-4");
        }
        // Control: the same device row against another expert's reference must be far off.
        let e0 = topk[0] as usize;
        let wrong = reference((e0 + 1) % n_experts, 0);
        let (rel_wrong, _) = ratio(&down[..hidden], &wrong);
        assert!(rel_wrong > 1e-2, "control: wrong-expert reference ratio {rel_wrong} <= 1e-2 (check is vacuous)");
        assert!(out.iter().all(|v| v.is_finite()), "final output has a non-finite value");
        assert!(out.iter().any(|v| *v != 0.0), "final output is all zero");
    }

    /// A0: on IQ4_XS layer 0 at m = 130 (two full 64-row slices and a 2-row tail), `moe_prefill_layer` (shared
    /// expert once over all rows, the m > 64 Q8_0 GEMM arm) equals the per-slice `moe_decode_layer` route per row
    /// within the bf16 GEMM tolerance. Control: row 0 against row 1 of the reference is far off.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn iq4xs_prefill_full_m_shexp_equals_sliced() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        let il = 0usize;
        let layer = &weights.layers[il];
        assert_eq!(layer.moe.gate_exp_dtype, DTYPE_IQ4_XS, "layer 0 gate dtype");
        let (hidden, ffn, k, n_experts) = (weights.hidden_size, weights.intermediate_size, weights.n_experts_used, weights.n_experts);
        let m = 130usize;
        let mut buf = ScratchBuffers::alloc_soa(&gpu, 1, 1, &weights).expect("scratch");
        let x: Vec<f32> = (0..(m * hidden) as u32)
            .map(|i| ((i.wrapping_mul(2654435761) >> 8) & 0xffff) as f32 / 32768.0 - 1.0)
            .collect();
        let xdev = gpu.alloc::<f32>(m * hidden).unwrap();
        xdev.copy_from_host(&x).unwrap();
        let pf = gpu.alloc::<f32>(m * hidden).unwrap();
        let rf = gpu.alloc::<f32>(m * hidden).unwrap();
        let mut s = Qwen4MoeMoeScratch::alloc(&gpu, n_experts, k, ffn, hidden).expect("moe scratch");
        moe_prefill_layer(&layer.moe, &weights, il, xdev.as_ptr(), pf.as_mut_ptr(), m, &mut s, &mut buf, &gpu)
            .expect("moe_prefill_layer m=130");
        let mut r0 = 0usize;
        while r0 < m {
            let n = MOE_M_MAX.min(m - r0);
            let (xs, os) = unsafe { (xdev.as_ptr().add(r0 * hidden), rf.as_mut_ptr().add(r0 * hidden)) };
            moe_decode_layer(&layer.moe, &weights, il, xs, os, n, &mut s, &mut buf, &gpu).expect("moe_decode_layer slice");
            r0 += n;
        }
        gpu.sync();
        let (mut got, mut want) = (vec![0f32; m * hidden], vec![0f32; m * hidden]);
        pf.copy_to_host(&mut got).unwrap();
        rf.copy_to_host(&mut want).unwrap();
        let rel = |a: &[f32], b: &[f32]| -> f32 {
            let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            let den: f32 = b.iter().map(|y| y * y).sum();
            (num / den.max(f32::MIN_POSITIVE)).sqrt()
        };
        let mut worst = 0f32;
        for r in 0..m {
            let (g, w) = (&got[r * hidden..(r + 1) * hidden], &want[r * hidden..(r + 1) * hidden]);
            assert!(g.iter().all(|v| v.is_finite()), "row {r}: non-finite output");
            let e = rel(g, w);
            worst = worst.max(e);
            assert!(e <= 2e-2, "row {r}: rel_l2(prefill, sliced) = {e} > 2e-2");
        }
        eprintln!("A0 iq4xs prefill vs sliced: worst row rel_l2 = {worst}");
        let wrong = rel(&got[..hidden], &want[hidden..2 * hidden]);
        assert!(wrong > 0.2, "control: row 0 vs reference row 1 rel_l2 {wrong} <= 0.2 (check is vacuous)");
    }
}

#[cfg(test)]
mod pf_routed_bytes_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_ondemand_knob_parse() {
        assert_eq!(parse_prefill_ondemand_m(None).expect("unset"), 256);
        assert_eq!(parse_prefill_ondemand_m(Some("0")).expect("zero"), 0);
        assert_eq!(parse_prefill_ondemand_m(Some("38")).expect("38"), 38);
        let err = parse_prefill_ondemand_m(Some("abc")).expect_err("unparsable").to_string();
        assert!(err.contains("LAIATH_Q4M_PREFILL_ONDEMAND_M"), "error does not name the variable: {err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf_routed_bytes_values() {
        // the IQ4_XS / K-quant routes alone gave 166_441_216; the Q5_K route can only raise it
        assert!(pf_routed_bytes(2048) >= 166_441_216);
        for m in [64usize, 1257, 2048] {
            assert_eq!(
                pf_routed_bytes(m),
                kd1::moe_iq4_prefill_scratch_bytes(m)
                    .max(kd1::moe_kq_prefill_scratch_bytes(m))
                    .max(kd1::moe_q5k_prefill_scratch_bytes(m))
            );
        }
        assert!(pf_routed_bytes(2048) > pf_routed_bytes(64));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf_routed_bytes_sh_and_fixed_parts() {
        let (ffn, hidden) = (512usize, 2048usize);
        assert_eq!(pf_sh_bytes(1257, ffn, hidden), 4 * 1257 * (3 * 512 + 2048 + 1));
        let (n_exp, k) = (256usize, 8usize);
        let nrows = MOE_M_MAX;
        let rows = nrows * k;
        let f32s = nrows * n_exp + rows + rows * ffn + rows * hidden + 3 * nrows * ffn + nrows * hidden + nrows;
        let u32s = nrows.max(kd1::Q4M_MOE_CTR_WORDS);
        let want = 4 * (f32s + rows + u32s) as u64 + 8 * (kd1::MOE_OFFLOAD_M_MAX * k) as u64;
        assert_eq!(moe_fixed_scratch_bytes(MOE_M_MAX, n_exp, k, ffn, hidden), want);
        // positive control: a different row cap changes the value.
        assert_ne!(moe_fixed_scratch_bytes(80, n_exp, k, ffn, hidden), want);
    }
}
