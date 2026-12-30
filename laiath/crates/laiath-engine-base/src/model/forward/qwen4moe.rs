// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe single-token decode (Qwen4-35B-A3B, WP4; plan §7.4/§7.5, C-HC, C-PLE, C-MOE; DA-1, DA-6, DA-7).
//!
//! Copy-and-adapt of the Flash Next decode (`forward/qwen4exp.rs`, C-SEP): no code is shared with it.
//! Entered from `decode_step_impl_qwen` through the arch divert (decode.rs, after the Flash Next one).
//! One token: embedding -> hyper-connection (K5) residual of 4 streams x hidden -> per layer
//! [PLE layer: PLE (K4 + K7) between the combine and the norm of the mixer mix] mixer mix -> GDN (shared
//! code) or FA with indexer (`qwen4moe_attn::fa_indexer_decode`) -> FFN mix -> MoE (`qwen4moe_moe::moe_decode`)
//! -> head mix with `output_hc_*` -> LM head. The hc low rank, PLE dims and Q heads come from the model.
//! Every rc != 0 is an `anyhow::bail!` naming op + rc. No stop / eos logic here (DA-6).

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, HostBuffer};
use laiath_kernels::hc_mix as k5;
use laiath_kernels::qwen4moe as q4m_k;
use laiath_kernels::ple as k7;

use crate::model::arch::qwen4moe::{HcWeight, Qwen4MoeGlobals, Qwen4MoeLayerWeights};
use crate::model::arch::qwen4moe_kv::Qwen4MoeKv;
use crate::model::arch::qwen4moe_ple::{gather_rows, ple_row_ids, ple_state_elems, PleParams, PLE_N_HEADS};
use crate::model::bf16_act;
use crate::model::forward_result::{DecodeOpts, ForwardResult, TokenLogprobs, MAX_TOP_LOGPROBS_K};
use crate::model::kernels::kernel_tier_once;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{LayerType, ModelWeights};

use super::qwen::layer_dispatch::gdn_forward;
use super::qwen4moe_attn::fa_indexer_decode;
use super::qwen4moe_gdn::gdn_decode_fused_inproj;
use super::qwen4moe_moe::{moe_decode, Qwen4MoeMoeScratch};

/// Hyper-connection streams (K5).
pub const HC: usize = 4;
/// BF16 GGUF dtype id (K4 `quant_matvec(30, ..)`).
const DTYPE_BF16: u32 = 30;

/// Lean token boundary stage layout (see `Qwen4MoeDecodeScratch::stage`).
const STAGE_BYTES: usize = 16 * 1024;
const STAGE_ARGMAX_OFF: usize = 16;
const STAGE_EMB_OFF: usize = 64;

/// `LAIATH_QWEN4MOE_DECODE_LEAN` (default 1), read once; prints `[qwen4moe_decode] lean=<0|1>` on the first
/// decode step.
fn decode_lean() -> bool {
    static LEAN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEAN.get_or_init(|| {
        let on = std::env::var("LAIATH_QWEN4MOE_DECODE_LEAN").map_or(true, |v| v != "0");
        eprintln!("[qwen4moe_decode] lean={}", on as u8);
        on
    })
}

// DFlash2 capture: the tap of target layer `L` (extract list entry) is the state at the top of layer `L + 1`
// (`hidden_states[L + 1]`).
/// Which per-layer value the DFlash2 capture writes (`LAIATH_DFLASH2_CAPTURE`, plan C-CAP / Q1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureValue {
    /// Collapsed block input of layer L+1 (default).
    Hcin,
    /// Mean of the 4 residual streams after the COMBINE of layer L+1.
    Mean,
    /// Residual stream 0 after the COMBINE of layer L+1.
    S0,
}

impl CaptureValue {
    pub fn name(self) -> &'static str {
        match self {
            CaptureValue::Hcin => "hcin",
            CaptureValue::Mean => "mean",
            CaptureValue::S0 => "s0",
        }
    }
}

/// `LAIATH_DFLASH2_CAPTURE` (`hcin` default, `mean`, `s0`), read per call (once per forward chunk). An invalid
/// value is an error (no silent default); call it at server start to fail early. Logs `KERNEL-TIER op=df2_capture`
/// once per value.
pub fn capture_value() -> Result<CaptureValue> {
    let v = match std::env::var("LAIATH_DFLASH2_CAPTURE") {
        Err(_) => CaptureValue::Hcin,
        Ok(s) => match s.as_str() {
            "" | "hcin" => CaptureValue::Hcin,
            "mean" => CaptureValue::Mean,
            "s0" => CaptureValue::S0,
            other => bail!("LAIATH_DFLASH2_CAPTURE={other:?}: expected hcin, mean or s0"),
        },
    };
    kernel_tier_once("df2_capture", v.name(), "fast");
    Ok(v)
}

/// Capture tap at the top of layer `il` (call right after the COMBINE of `il` for `Mean`/`S0`, or after the mixer
/// mix for `Hcin`): when `il - 1` is in the installed extract list, writes the selected value of `m` rows into
/// column block k of the BF16 target. `res` is `[m, 4, hidden]` f32; `hcin` is `[m, hidden]` f32. Shared by
/// prefill and verify (`run_chunk`).
pub(crate) fn capture_tap_q4m(
    which: CaptureValue,
    res_stage: bool,
    il: usize,
    row0: usize,
    m: usize,
    hidden: usize,
    res: *const f32,
    hcin: *const f32,
) -> Result<()> {
    // `res_stage` = the call site is right after the COMBINE (serves Mean/S0); else after the mixer mix (Hcin).
    if (which != CaptureValue::Hcin) != res_stage || il == 0 {
        return Ok(());
    }
    use super::qwen::phase_state::{capture_tap_gpu_strided, EXTRACT_LAYERS};
    let hit = EXTRACT_LAYERS.with(|el| {
        el.borrow().as_ref().and_then(|l| l.iter().position(|&x| x + 1 == il).map(|k| (k, l.len())))
    });
    let Some((k, n)) = hit else { return Ok(()) };
    match which {
        CaptureValue::Hcin => capture_tap_gpu_strided(k, n, hidden, row0, m, hcin, 0, 1),
        CaptureValue::Mean => capture_tap_gpu_strided(k, n, hidden, row0, m, res, HC * hidden, HC),
        CaptureValue::S0 => capture_tap_gpu_strided(k, n, hidden, row0, m, res, HC * hidden, 1),
    }
}

/// Staged sibling of [`capture_tap_q4m`] for the ragged DFlash2 verify (C-S2-CAPTURE v2): the same site filter and the
/// same cast (`laiath_f32_to_bf16_strided`, same `n_avg` and source stride as the solo tap) over all `m` rows of all
/// sessions, but into column block k of the staging buffer `stage` (`[m, layers.len() * hidden]` bf16, one launch)
/// instead of a session's `thc_gpu`; the caller scatters the rows to the sessions afterwards. Returns `true` when a
/// launch was issued (the caller counts it and prints the tier line).
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_tap_q4m_staged(
    which: CaptureValue,
    res_stage: bool,
    il: usize,
    layers: &[usize],
    stage: *mut u16,
    m: usize,
    hidden: usize,
    res: *const f32,
    hcin: *const f32,
) -> Result<bool> {
    if (which != CaptureValue::Hcin) != res_stage || il == 0 {
        return Ok(false);
    }
    let Some(k) = layers.iter().position(|&x| x + 1 == il) else { return Ok(false) };
    let row_stride = layers.len() * hidden;
    let (src, src_stride, n_avg) = match which {
        CaptureValue::Hcin => (hcin, 0usize, 1usize),
        CaptureValue::Mean => (res, HC * hidden, HC),
        CaptureValue::S0 => (res, HC * hidden, 1),
    };
    let rc = unsafe {
        laiath_kernels::elementwise::laiath_f32_to_bf16_strided(
            src, src_stride as i32, stage.add(k * hidden), row_stride as i32, hidden as i32, m as i32, n_avg as i32,
        )
    };
    if rc != 0 {
        bail!("capture_tap_q4m_staged: laiath_f32_to_bf16_strided failed rc={rc} (layer {} rows={m} n_avg={n_avg})", il - 1);
    }
    Ok(true)
}

static DECODE_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DECODE_LEAN_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Drains the queue when a step leaves by an error after async stage copies were enqueued, before the
/// scratch (and its pinned stage) are dropped. Disarmed on every non-error return.
struct StageSyncGuard {
    armed: bool,
}

impl Drop for StageSyncGuard {
    fn drop(&mut self) {
        if self.armed {
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        }
    }
}

/// Low-rank width of the hc down/up projections: `{arch}.hyper_connection.low_rank` (256).
fn hc_low_rank(weights: &ModelWeights) -> Result<usize> {
    let key = format!("{}.hyper_connection.low_rank", weights.config.arch);
    let v = weights.gguf.get_u32(&key).map_err(|e| anyhow::anyhow!("qwen4moe decode: {e}"))? as usize;
    if v == 0 || v % 64 != 0 {
        bail!("qwen4moe decode: {key} = {v} is not a positive multiple of 64");
    }
    Ok(v)
}

/// Device scratch of one qwen4moe decode step (ntok = 1), stored in `ScratchBuffers::qwen4moe_dec`.
pub struct Qwen4MoeDecodeScratch {
    /// `[hc * hidden]` residual streams.
    pub res: DeviceBuffer<f32>,
    /// Ping-pong inject logits, 4 f32 each.
    pub inj: [DeviceBuffer<f32>; 2],
    /// hc mix kernel scratch (`q4m_k::HC_MIX_DECODE_SCRATCH`): low-rank activation + per-stream rinv.
    pub lo: DeviceBuffer<f32>,
    /// `[hidden]` collapsed stream (K5 `hc_pre`).
    pub mixed: DeviceBuffer<f32>,
    /// `[hidden]` embedding at layer 0.
    pub block_out: DeviceBuffer<f32>,
    /// PLE: gathered embedding `[emb_len]`, K4 key `[conv_channels]`, K4 value `[hidden]`, K7 gate `[4]`.
    pub emb: DeviceBuffer<f32>,
    pub key: DeviceBuffer<f32>,
    pub val: DeviceBuffer<f32>,
    pub ple_gate: DeviceBuffer<f32>,
    pub emb_host: Vec<f32>,
    /// Pinned staging of `emb` for the async PLE-layer row upload; `None` = `copy_from_host` fallback.
    pub emb_pin: Option<HostBuffer>,
    /// Pinned 16 KiB stage of the lean token boundary: [0,16) positions i32 x3 + pad, [16,20) argmax i32,
    /// [64, 64 + 4*hidden) embedding f32 (`LAIATH_QWEN4MOE_DECODE_LEAN`).
    pub stage: HostBuffer,
    /// False while async copies out of `stage` may still be in flight (the stage is rewritten only after a
    /// full queue drain).
    pub stage_free: bool,
    /// MoE scratch (IQ4_XS route, shared expert).
    pub moe: Qwen4MoeMoeScratch,
    pub hidden: usize,
    pub low_rank: usize,
    pub emb_len: usize,
    pub conv_channels: usize,
    pub n_experts: usize,
    pub n_used: usize,
    pub ffn: usize,
}

impl Qwen4MoeDecodeScratch {
    pub fn alloc(gpu: &GpuDevice, weights: &ModelWeights, low_rank: usize, p: &PleParams) -> Result<Self> {
        let hidden = weights.hidden_size;
        if p.conv_channels != HC * hidden {
            bail!("qwen4moe decode: ple conv channels {} != hc {HC} x hidden {hidden}", p.conv_channels);
        }
        let (n_experts, n_used, ffn) = (weights.n_experts, weights.n_experts_used, weights.intermediate_size);
        Ok(Self {
            res: gpu.alloc::<f32>(HC * hidden)?,
            inj: [gpu.alloc::<f32>(HC)?, gpu.alloc::<f32>(HC)?],
            lo: gpu.alloc::<f32>(q4m_k::HC_MIX_DECODE_SCRATCH)?,
            mixed: gpu.alloc::<f32>(hidden)?,
            block_out: gpu.alloc::<f32>(hidden)?,
            emb: gpu.alloc::<f32>(p.emb_len)?,
            key: gpu.alloc::<f32>(p.conv_channels)?,
            val: gpu.alloc::<f32>(hidden)?,
            ple_gate: gpu.alloc::<f32>(HC)?,
            emb_host: vec![0.0; p.emb_len],
            emb_pin: HostBuffer::new(p.emb_len * std::mem::size_of::<f32>()).ok(),
            stage: HostBuffer::new(STAGE_BYTES.max(STAGE_EMB_OFF + hidden * std::mem::size_of::<f32>()))?,
            stage_free: true,
            moe: Qwen4MoeMoeScratch::alloc(gpu, n_experts, n_used, ffn, hidden)?,
            hidden,
            low_rank,
            emb_len: p.emb_len,
            conv_channels: p.conv_channels,
            n_experts,
            n_used,
            ffn,
        })
    }

    pub fn ensure(slot: &mut Option<Self>, gpu: &GpuDevice, weights: &ModelWeights, low_rank: usize, p: &PleParams) -> Result<()> {
        if slot.as_ref().is_some_and(|s| {
            s.hidden == weights.hidden_size
                && s.low_rank == low_rank
                && s.emb_len == p.emb_len
                && s.conv_channels == p.conv_channels
                && s.n_experts == weights.n_experts
                && s.n_used == weights.n_experts_used
                && s.ffn == weights.intermediate_size
        }) {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, weights, low_rank, p)?);
        Ok(())
    }
}

pub fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4moe decode {op} failed rc={rc}");
    }
    Ok(())
}

/// Keep the host `Session.ple_history` equal to the device-side carrier `GpuSessionCache.ple_history` (a
/// `from_radix_hit` restore returns the restored history through the latter). Copies gc -> session when
/// they differ; returns whether it copied.
pub fn ple_history_sync(gc_hist: &[u32], sess_hist: &mut Vec<u32>) -> bool {
    if gc_hist == sess_hist.as_slice() {
        return false;
    }
    sess_hist.clear();
    sess_hist.extend_from_slice(gc_hist);
    true
}

/// Row ids of the step that decodes `tok` after `hist` (the same formation as `ple_block`).
fn ple_ids_for(hist: &[u32], tok: u32, params: &PleParams) -> [i32; PLE_N_HEADS] {
    let mut h: Vec<u32> = hist.to_vec();
    h.push(tok);
    ple_row_ids(&h, params)
}

/// Push `tok` and keep the last `keep` tokens (same rule as `Session::ple_history_push`).
fn push_keep(hist: &mut Vec<u32>, tok: u32, keep: usize) {
    hist.push(tok);
    if hist.len() > keep {
        let drop = hist.len() - keep;
        hist.drain(..drop);
    }
}

/// K5 step A without norm or inject: the PLE layer's residual COMBINE before `ple_block` (shared kernel).
pub unsafe fn hc_combine_only(s: &Qwen4MoeDecodeScratch, block_out: *const f32, p: usize, eps: f32) -> Result<()> {
    let np = std::ptr::null_mut();
    let rc = unsafe {
        k5::laiath_esimd_hc_combine_norm(
            k5::HC_MODE_COMBINE, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), std::ptr::null(),
            std::ptr::null(), np, std::ptr::null_mut(), np, 1, HC as i32, s.hidden as i32, eps,
        )
    };
    check_rc("hc_combine_norm", rc)?;
    kernel_tier_once("hc_mix", "f32", "fast");
    Ok(())
}

/// K5 steps A-E of one mix in two launches (`laiath_qwen4moe_hc_mix_decode`): residual update in `s.res`,
/// grouped norm with `gamma`, inject logits `s.inj[p] -> s.inj[1 - p]` when `w_inject` is set, down, low-rank
/// act, up and stream collapse into `out`. Only hc 4 / hidden 2048 / low_rank 256 (checked by the caller).
/// `il` / `what` name the mix in the error (`what`: mixer, ffn or head).
#[allow(clippy::too_many_arguments)]
pub unsafe fn hc_mix(
    s: &Qwen4MoeDecodeScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: Option<&HcWeight>, w_down: &HcWeight, w_up: &HcWeight, out: *mut f32, eps: f32, il: usize, what: &str,
) -> Result<()> {
    let inj_out = if w_inject.is_none() { std::ptr::null_mut() } else { s.inj[1 - p].as_mut_ptr() };
    let rc = if let (Some(dn), Some(up)) = (w_down.q8(), w_up.q8()) {
        // Q8_0 SOA pairs; inject `None` = both null.
        let inj = match w_inject {
            None => (std::ptr::null(), std::ptr::null()),
            Some(w) => match w.q8() {
                Some(pair) => pair,
                None => bail!("qwen4moe decode layer {il} {what} hc_mix: inject is BF16 but down/up are Q8_0"),
            },
        };
        let rc = unsafe {
            q4m_k::laiath_qwen4moe_hc_mix_decode_q8(
                mode, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), gamma, inj.0, inj.1, dn.0, dn.1, up.0, up.1,
                s.lo.as_mut_ptr(), out, inj_out, HC as i32, s.hidden as i32, s.low_rank as i32, eps,
            )
        };
        if rc == 0 {
            kernel_tier_once("hc_mix", "q8_0", "fast");
        }
        rc
    } else if let (Some(dn), Some(up)) = (w_down.bf16(), w_up.bf16()) {
        let inj = match w_inject {
            None => std::ptr::null(),
            Some(w) => match w.bf16() {
                Some(ptr) => ptr,
                None => bail!("qwen4moe decode layer {il} {what} hc_mix: inject is Q8_0 but down/up are BF16"),
            },
        };
        let rc = unsafe {
            q4m_k::laiath_qwen4moe_hc_mix_decode(
                mode, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), gamma, inj, dn, up,
                s.lo.as_mut_ptr(), out, inj_out, HC as i32, s.hidden as i32, s.low_rank as i32, eps,
            )
        };
        if rc == 0 {
            kernel_tier_once("hc_mix", "f32", "fast");
        }
        rc
    } else {
        bail!("qwen4moe decode layer {il} {what} hc_mix: down/up mix Q8_0 and BF16 weights");
    };
    if rc != 0 {
        bail!("qwen4moe decode layer {il} {what} hc_mix failed rc={rc}");
    }
    Ok(())
}

/// M-RoPE position of the decode row on the 3 axes: `pos + mrope_position_delta` (C-B; mirrors
/// `qwen/decode.rs` `mrope_pos`). `pos` stays the KV slot; the delta is 0 for a text-only request, so the
/// result is exactly `pos` there. `LAIATH_Q4V_TEST_DELTA_ZERO` (diagnostics only) forces the delta to 0.
fn decode_positions3(pos: usize, delta: i64) -> [i32; 3] {
    static FORCE_ZERO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let force_zero = *FORCE_ZERO.get_or_init(|| {
        let on = laiath_diag::diag_env!("LAIATH_Q4V_TEST_DELTA_ZERO").is_ok();
        if on {
            eprintln!("[q4v] test knob LAIATH_Q4V_TEST_DELTA_ZERO active: decode M-RoPE position delta forced to 0");
        }
        on
    });
    let delta = if force_zero { 0 } else { delta };
    [(pos as i64 + delta) as i32; 3]
}

/// M-RoPE positions of an m-row verify chunk at KV slot `pos0`: `[axis][t] = pos0 + t + delta` (3 x m, axis-major).
/// Each row is [`decode_positions3`] of its own slot, so the delta handling (and its diagnostic override) is shared.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn q4m_verify_positions3(pos0: usize, m: usize, delta: i64) -> Vec<i32> {
    let rows: Vec<[i32; 3]> = (0..m).map(|t| decode_positions3(pos0 + t, delta)).collect();
    (0..3).flat_map(|a| rows.iter().map(move |r| r[a])).collect()
}

/// A text-only prefill resets the decode position delta of a session an image request used before.
pub(crate) fn reset_text_prefill_delta(session: &mut crate::cache::Session) {
    session.mrope_position_delta = 0;
}

pub fn decode_step_qwen4moe(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    opts: DecodeOpts,
) -> Result<ForwardResult, anyhow::Error> {
    let pos = session.pos;
    anyhow::ensure!(pos > 0, "decode_step_qwen4moe requires a prefilled session (pos > 0)");
    anyhow::ensure!(pos + 1 <= session.max_context, "context overflow: {} > {}", pos + 1, session.max_context);
    let Some(gc) = gpu_cache else {
        bail!("qwen4moe decode requires the GPU-resident session cache");
    };
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe decode: model has no qwen4moe globals");
    };
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let low_rank = hc_low_rank(weights)?;
    let kv = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow::anyhow!(e))?;
    let ple_layer = g4.ple_params.layer;
    if (HC, hidden, low_rank) != q4m_k::HC_MIX_DECODE_SHAPE {
        bail!(
            "qwen4moe decode hc mix: (hc, hidden, low_rank) = ({HC}, {hidden}, {low_rank}) is not the supported {:?}",
            q4m_k::HC_MIX_DECODE_SHAPE
        );
    }

    // Restore -> session history before the first row-id formation.
    ple_history_sync(&gc.ple_history, &mut session.ple_history);

    // C-PF: issue the PLE row gather now (same ids ple_block forms), so it overlaps layer 0.
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
        // Normally a no-op: the previous step's drained point already issued these ids.
        pf.ensure_issued(vec![ple_ids_for(session.ple_history(), token_id, &g4.ple_params)]);
    }

    // Persistent scratch.
    let mut buf = match gc.scratch.take() {
        Some(b) => b,
        None => ScratchBuffers::alloc_soa(gpu, 1, 1, weights)?,
    };
    Qwen4MoeDecodeScratch::ensure(&mut buf.qwen4moe_dec, gpu, weights, low_rank, &g4.ple_params)?;
    let mut s = buf.qwen4moe_dec.take().expect("qwen4moe_dec ensured");

    let lean = decode_lean();
    // Declared after `buf` and `s`, so it drops (and drains the queue) before they do on an error return.
    let mut guard = StageSyncGuard { armed: false };
    let mut lean_copies = false;

    // Embedding (host dequant) -> block_out; layer 0 INIT broadcasts it to every stream.
    let emb = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        crate::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, &[token_id], hidden)?
    };
    if lean && s.stage_free && emb.len() == hidden {
        let pos3 = decode_positions3(pos, session.mrope_position_delta);
        unsafe {
            s.stage.write(0, std::slice::from_raw_parts(pos3.as_ptr() as *const u8, 12));
            s.stage.write(STAGE_EMB_OFF, std::slice::from_raw_parts(emb.as_ptr() as *const u8, hidden * 4));
        }
        s.stage_free = false;
        guard.armed = true;
        check_rc("positions h2d async", unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(buf.positions.as_mut_ptr() as *mut u8, s.stage.as_ptr(), 12)
        })?;
        check_rc("embedding h2d async", unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                s.block_out.as_mut_ptr() as *mut u8, s.stage.as_ptr().add(STAGE_EMB_OFF), (hidden * 4) as i64,
            )
        })?;
        lean_copies = true;
    } else {
        buf.positions.copy_from_host(&decode_positions3(pos, session.mrope_position_delta))?;
        s.block_out.copy_from_host(&emb)?;
    }

    let mut p = 0usize; // inj[p] holds the inject logits of the previous mix
    let mut block_prev: *const f32 = s.block_out.as_ptr();
    // LAIATH_DUMP_HIDDEN (C-DUMP): read once; `None` = no sync, no copy. Rank 0, one row at `pos`.
    let dump = super::qwen4moe_dump::DumpWriter::global();
    let dump_call = dump.map(|d| d.begin_call()).unwrap_or(0);

    for il in 0..weights.n_layers {
        let layer = &weights.layers[il];
        let Some(q4) = layer.qwen4moe.as_ref() else {
            bail!("qwen4moe layer {il}: no qwen4moe layer weights");
        };
        let w_up_attn = &q4.hc_attn_up;
        let w_down_attn = &q4.hc_attn_down;
        let w_inj_attn = Some(&q4.hc_attn_inject);

        // ---- mixer mix (A-E) ----
        let attn_out = buf.scratch.as_mut_ptr();
        let gamma = layer.attn_norm.as_ptr();
        unsafe {
            if il == 0 {
                hc_mix(&s, k5::HC_MODE_INIT, block_prev, p, gamma, w_inj_attn, w_down_attn, w_up_attn, attn_out, eps, il, "mixer")?;
            } else if il == ple_layer {
                // COMBINE (gamma null), PLE on the residual, then NORM_ONLY + inject.
                hc_combine_only(&s, block_prev, p, eps)?;
                if let Some(d) = dump {
                    d.write(dump_call, 0, il - 1, "res", pos, 1, s.res.as_ptr(), 4 * hidden)?;
                }
                ple_block(weights, g4, q4, token_id, session, gc, &mut s, eps)?;
                hc_mix(
                    &s, k5::HC_MODE_NORM_ONLY, std::ptr::null(), p, gamma, w_inj_attn, w_down_attn, w_up_attn,
                    attn_out, eps, il, "mixer",
                )?;
            } else {
                hc_mix(&s, k5::HC_MODE_COMBINE, block_prev, p, gamma, w_inj_attn, w_down_attn, w_up_attn, attn_out, eps, il, "mixer")?;
                if let Some(d) = dump {
                    d.write(dump_call, 0, il - 1, "res", pos, 1, s.res.as_ptr(), 4 * hidden)?;
                }
            }
            p = 1 - p;
        }

        // ---- mixer ----
        if layer.layer_type == LayerType::Gdn {
            let gdn = layer.gdn.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4moe layer {il}: GDN layer without GdnWeights"))?;
            let gdn_idx = gc.sub_idx(il);
            gc.flush_gdn_f32_shadow();
            std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
            std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
            if !gc.gdn_states_bf16.is_empty() {
                if let Some(ref mut b) = buf.gdn_state_bf16 {
                    std::mem::swap(b, &mut gc.gdn_states_bf16[gdn_idx]);
                }
                if let Some(ref mut b) = buf.conv_state_gpu_bf16 {
                    std::mem::swap(b, &mut gc.gdn_conv_states_bf16[gdn_idx]);
                }
            }
            // The four Q8_0 input projections run as one launch (qwen4moe_gdn); a layer that does
            // not fit it, or LAIATH_QWEN4MOE_GDN_INPROJ_FUSED=0, keeps the shared gdn_forward.
            static GDN_INPROJ_FUSED_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let fused_on = *GDN_INPROJ_FUSED_ON
                .get_or_init(|| std::env::var("LAIATH_QWEN4MOE_GDN_INPROJ_FUSED").map_or(true, |v| v != "0"));
            let fused = if fused_on { gdn_decode_fused_inproj(gdn, weights, &mut buf, gpu, il) } else { Ok(false) };
            let r = match fused {
                Ok(true) => Ok(()),
                Ok(false) => gdn_forward(gdn, weights, &mut buf, 1, gpu, il, None, true, false, true),
                Err(e) => Err(e),
            };
            std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
            std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
            if !gc.gdn_states_bf16.is_empty() {
                if let Some(ref mut b) = buf.gdn_state_bf16 {
                    std::mem::swap(b, &mut gc.gdn_states_bf16[gdn_idx]);
                }
                if let Some(ref mut b) = buf.conv_state_gpu_bf16 {
                    std::mem::swap(b, &mut gc.gdn_conv_states_bf16[gdn_idx]);
                }
            }
            r?;
        } else {
            // `fa_indexer_decode` syncs bf16 -> f32 scratch at entry (bf16 canonical when present),
            // so the f32 `scratch` is mirrored into the shadow first.
            bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
            let tier_a = fa_indexer_decode(weights, il, pos, session.max_context, &kv, &mut buf, gpu, gc)?;
            if !tier_a {
                bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden);
            }
        }
        let mixer_out: *const f32 = buf.attn_out.as_ptr();
        if let Some(d) = dump {
            d.write(dump_call, 0, il, "mixer", pos, 1, mixer_out, hidden)?;
        }

        // ---- FFN mix (A-E) + MoE ----
        // The collapsed stream is written straight into `scratch2` (the MoE input of the shared K-quant
        // route) and the MoE result stays in `moe_accum`, so the adapter copies nothing (C-MOE).
        let moe_in = buf.scratch2.as_mut_ptr();
        unsafe {
            hc_mix(
                &s, k5::HC_MODE_COMBINE, mixer_out, p, layer.post_attention_norm.as_ptr(),
                Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up, moe_in, eps, il, "ffn",
            )?;
            p = 1 - p;
        }
        let moe_out = buf.moe_accum.as_mut_ptr();
        moe_decode(weights, il, moe_in as *const f32, moe_out, 1, &mut s.moe, &mut buf, gpu)?;
        block_prev = buf.moe_accum.as_ptr();
        if let Some(d) = dump {
            d.write(dump_call, 0, il, "moe", pos, 1, block_prev, hidden)?;
        }
    }

    // ---- head: COMBINE with output_hc_norm, output_hc down/up, collapse ----
    unsafe {
        hc_mix(
            &s, k5::HC_MODE_COMBINE, block_prev, p, weights.output_norm.as_ptr(), None,
            &g4.output_hc_down, &g4.output_hc_up, s.mixed.as_mut_ptr(),
            eps, weights.n_layers, "head",
        )?;
    }
    if let Some(d) = dump {
        // The head COMBINE added the last layer's MoE output to `s.res` (collapse writes `s.mixed`, not `s.res`).
        d.write(dump_call, 0, weights.n_layers - 1, "res", pos, 1, s.res.as_ptr(), 4 * hidden)?;
    }

    // ---- tail (copy of the qwen35 decode tail) ----
    let want_hidden = opts.want_hidden;
    let hidden_out = if want_hidden {
        let mut h = vec![0.0f32; hidden];
        s.mixed.copy_to_host(&mut h)?;
        Some(h)
    } else {
        None
    };

    if opts.skip_lm_head {
        if let Some(dst) = opts.store_hidden_to {
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(
                    dst as *mut u8,
                    s.mixed.as_ptr() as *const u8,
                    (hidden * std::mem::size_of::<f32>()) as i64,
                );
            }
        }
        // No argmax read here: the step's own leading `device_sync` drains the round (WAR rule).
        session.pos += 1;
        guard.armed = false; // the next step's blocking copies drain (stage_free stays false)
        buf.qwen4moe_dec = Some(s);
        gc.scratch = Some(buf);
        return Ok(ForwardResult {
            logits: Vec::new(),
            all_logits: None,
            hidden_state: hidden_out,
            all_hidden_states: None,
            next_token: None,
            logprobs: None,
        });
    }

    // LM head on the weight's own dtype: no dtype literal.
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype, weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
            s.mixed.as_ptr(), buf.logits.as_mut_ptr(), 1, vocab as i32, hidden as i32, gpu,
        )
    };
    check_rc("LM head", rc)?;

    let lean_argmax = lean && !opts.want_logprobs && !opts.want_logits;
    let steps = DECODE_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let lean_steps = if lean_copies && lean_argmax {
        DECODE_LEAN_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    } else {
        DECODE_LEAN_STEPS.load(std::sync::atomic::Ordering::Relaxed)
    };
    if steps.is_power_of_two() {
        eprintln!("[qwen4moe_decode] steps={steps} lean_steps={lean_steps}");
    }

    let (next_token, token_logprobs) = if opts.want_logprobs {
        let k = (opts.top_logprobs_k as usize).clamp(1, MAX_TOP_LOGPROBS_K);
        let rc = unsafe {
            elementwise::laiath_logprobs_topk_rows(
                buf.logits.as_ptr(), vocab as i32, opts.eos_id as i32, if opts.mask_eos { 1 } else { 0 }, k as i32,
                buf.logprobs_lse.as_mut_ptr(), buf.logprobs_ids.as_mut_ptr(), buf.logprobs_logits.as_mut_ptr(), 1,
            )
        };
        check_rc("logprobs_topk_rows", rc)?;
        let mut lse = [0.0f32; 1];
        let mut ids = vec![0i32; k];
        let mut logits_top = vec![0.0f32; k];
        buf.logprobs_lse.copy_to_host(&mut lse)?;
        buf.logprobs_ids.copy_to_host(&mut ids)?;
        buf.logprobs_logits.copy_to_host(&mut logits_top)?;
        let top: Vec<(u32, f32)> = ids
            .iter()
            .zip(logits_top.iter())
            .filter(|&(&id, _)| id >= 0)
            .map(|(&id, &lg)| (id as u32, lg - lse[0]))
            .collect();
        (ids[0] as u32, Some(TokenLogprobs { chosen_logprob: logits_top[0] - lse[0], top }))
    } else if lean_argmax {
        // Token lands in the pinned stage; one queue wait drains every enqueued command (copies included).
        let slot = unsafe { s.stage.as_mut_ptr().add(STAGE_ARGMAX_OFF) as *mut i32 };
        let rc = unsafe {
            elementwise::laiath_argmax_f32(
                buf.logits.as_ptr(), vocab as i32, opts.eos_id as i32, if opts.mask_eos { 1 } else { 0 }, slot,
            )
        };
        check_rc("argmax", rc)?;
        check_rc("argmax sync", unsafe { laiath_kernels::gpu::laiath_gpu_sync() })?;
        let tok = unsafe { slot.read_volatile() };
        s.stage_free = true;
        guard.armed = false;
        (tok as u32, None)
    } else {
        let rc = unsafe {
            elementwise::laiath_argmax_f32(
                buf.logits.as_ptr(), vocab as i32, opts.eos_id as i32, if opts.mask_eos { 1 } else { 0 },
                buf.argmax_out.as_mut_ptr(),
            )
        };
        check_rc("argmax", rc)?;
        let mut a = [0i32; 1];
        buf.argmax_out.copy_to_host(&mut a)?;
        (a[0] as u32, None)
    };

    // C-PF: issue the next step's ids now. `ple_block` already pushed `token_id`, so the session history
    // here is the next entry's history.
    if !opts.want_logits {
        if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
            pf.issue_drain(vec![ple_ids_for(session.ple_history(), next_token, &g4.ple_params)]);
        }
    }

    let logits_host = if opts.want_logits {
        let mut h = vec![0.0f32; vocab];
        buf.logits.copy_to_host(&mut h)?;
        h
    } else {
        Vec::new()
    };

    session.pos += 1;
    guard.armed = false; // the copy_to_host reads above drained the queue
    buf.qwen4moe_dec = Some(s);
    gc.scratch = Some(buf);
    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: hidden_out,
        all_hidden_states: None,
        next_token: Some(next_token),
        logprobs: token_logprobs,
    })
}

/// Upload the 16 gathered PLE rows into `s.emb`. Pinned path: `HostBuffer::write` then
/// `async_copy_to_device` (no blocking wait). `emb_pin == None` keeps the blocking `copy_from_host` and
/// counts `pin_fallback`. Returns true when the pinned path was used.
///
/// WAR rule: `emb_pin` is next written at the PLE layer of step N+1. Before that the in-order queue has
/// drained at step N's drained-point readback (argmax / logprobs), or, on the skip_lm_head path (no
/// readback), at step N+1's blocking `buf.positions.copy_from_host` and `s.block_out.copy_from_host`,
/// which run before `ple_block`. A later change that makes those two async must add a wait on the
/// previous `emb_pin` copy.
fn ple_upload_rows(s: &Qwen4MoeDecodeScratch, rows: &[f32]) -> Result<bool> {
    if rows.len() != s.emb_len {
        bail!("qwen4moe PLE rows len {} != {}", rows.len(), s.emb_len);
    }
    let Some(pin) = s.emb_pin.as_ref() else {
        s.emb.copy_from_host(rows)?;
        crate::model::arch::qwen4moe_ple::note_pin_fallback();
        return Ok(false);
    };
    let bytes = std::mem::size_of_val(rows);
    // SAFETY: `rows` is `bytes` initialised bytes; `pin` has `emb_len * 4` bytes.
    unsafe { pin.write(0, std::slice::from_raw_parts(rows.as_ptr() as *const u8, bytes)) };
    pin.async_copy_to_device(s.emb.as_mut_ptr() as *mut u8, 0, bytes)?;
    Ok(true)
}

/// PLE at the PLE layer (C-PLE): host row gather, K4 key/value, K7 on the residual. The token is pushed
/// into both history carriers right after the row ids are formed.
#[allow(clippy::too_many_arguments)]
pub fn ple_block(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    q4: &Qwen4MoeLayerWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gc: &mut GpuSessionCache,
    s: &mut Qwen4MoeDecodeScratch,
    eps: f32,
) -> Result<()> {
    let pp = &g4.ple_params;
    let (Some(ple_key), Some(ple_value), Some(conv1d), Some(nk), Some(nq), Some(nc)) = (
        q4.ple_key.as_ref(), q4.ple_value.as_ref(), q4.ple_conv1d.as_ref(),
        q4.ple_norm_key.as_ref(), q4.ple_norm_query.as_ref(), q4.ple_norm_conv.as_ref(),
    ) else {
        bail!("qwen4moe PLE layer {}: missing ple tensors", pp.layer);
    };
    let conv_elems = ple_state_elems(pp);
    let Some(conv_state) = gc.ple_conv_state.as_ref() else {
        bail!("qwen4moe PLE: GpuSessionCache has no ple_conv_state");
    };
    if conv_state.len() < conv_elems {
        bail!("qwen4moe PLE: ple_conv_state len {} < {conv_elems}", conv_state.len());
    }

    // Row ids from history ++ [token]; then push into both carriers (keep ngram_size - 1 tokens).
    let keep = pp.ngram_size - 1;
    let mut hist: Vec<u32> = session.ple_history().to_vec();
    hist.push(token_id);
    let ids = ple_row_ids(&hist, pp);
    session.ple_history_push(token_id, keep);
    push_keep(&mut gc.ple_history, token_id, keep);

    if let Some(pf) = g4.ple_prefetch.as_ref() {
        // C-PF: rows from the prefetch worker (or the sync gather inside collect on a miss / sync mode).
        let rows = pf.collect(&[ids]).map_err(|e| anyhow::anyhow!("qwen4moe PLE prefetch: {e}"))?;
        ple_upload_rows(s, &rows)?;
    } else {
        if g4.ple_source == crate::model::arch::qwen4moe_ple::PleSourceKind::Ssd {
            bail!("qwen4moe PLE: ple_source=ssd but no SSD prefetcher is attached");
        }
        let Some(wc) = weights.weight_cache() else {
            bail!("qwen4moe PLE: no weight cache (the PLE table is read from the mmap)");
        };
        let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
        gather_rows(table, g4.ple.row_bytes, pp.head_dim, &ids, &mut s.emb_host)
            .map_err(|e| anyhow::anyhow!("qwen4moe PLE gather: {e}"))?;
        ple_upload_rows(s, &s.emb_host)?;
    }

    let hidden = s.hidden;
    check_rc("ple key matvec", unsafe {
        crate::model::utils::quant_matvec(
            DTYPE_BF16, ple_key.as_ptr(), &None, s.emb.as_ptr(), s.key.as_mut_ptr(), (HC * hidden) as i32, pp.emb_len as i32,
        )
    })?;
    check_rc("ple value matvec", unsafe {
        crate::model::utils::quant_matvec(
            DTYPE_BF16, ple_value.as_ptr(), &None, s.emb.as_ptr(), s.val.as_mut_ptr(), hidden as i32, pp.emb_len as i32,
        )
    })?;
    let rc = unsafe {
        k7::laiath_ple_mix_f32(
            s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
            conv1d.as_ptr() as *const u16, conv_state.as_mut_ptr(), s.ple_gate.as_mut_ptr(),
            1, HC as i32, hidden as i32, pp.conv_kernel as i32, pp.ngram_size as i32, eps,
        )
    };
    check_rc("ple_mix", rc)?;
    kernel_tier_once("ple_mix", "f32", "fast");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify-chunk positions are `pos0 + t + delta` on all 3 axes; delta 0 is the old flat table.
    #[test]
    fn q4m_verify_positions_use_delta() {
        let flat: Vec<i32> = (50..54).collect();
        assert_eq!(q4m_verify_positions3(50, 4, 0), [flat.clone(), flat.clone(), flat].concat());
        let sh: Vec<i32> = (13..17).collect();
        assert_eq!(q4m_verify_positions3(50, 4, -37), [sh.clone(), sh.clone(), sh].concat());
        assert_eq!(q4m_verify_positions3(50, 4, 12).len(), 12);
    }

    /// C-B: decode positions are `pos + delta` on all 3 axes (the fill of the device position buffer).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="VIT", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_pos_plus_delta() {
        assert_eq!(decode_positions3(100, 0), [100; 3]);
        assert_eq!(decode_positions3(100, -37), [63; 3]);
        assert_eq!(decode_positions3(100, 12), [112; 3]);
    }

    /// A text-only prefill resets the session delta (the dispatcher calls `reset_text_prefill_delta`), so a text
    /// request after an image request on the same session decodes at `pos`. Control: without the reset the stale
    /// delta shifts the decode position.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="VIT", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_delta_reset_after_text() {
        let geom = laiath_cache::cache::GdnGeometry { n_v_heads: 1, s_k: 1, s_v: 1, qkv_dim: 1, conv_kernel_size: 1 };
        let mut session = crate::cache::Session::new(&[], 1, 1, 8, geom);
        // An image request left a non-zero delta on the session.
        session.mrope_position_delta = -37;
        assert_eq!(decode_positions3(100, session.mrope_position_delta), [63; 3]);
        reset_text_prefill_delta(&mut session);
        assert_eq!(session.mrope_position_delta, 0);
        assert_eq!(decode_positions3(55, session.mrope_position_delta), [55; 3]);
    }

    /// A restore leaves gc ahead of the session; the sync copies it, and is a no-op when equal.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_history_sync_copies_restored() {
        let mut sess: Vec<u32> = Vec::new();
        assert!(ple_history_sync(&[7, 9], &mut sess));
        assert_eq!(sess, vec![7, 9]);
        assert!(!ple_history_sync(&[7, 9], &mut sess));
        assert_eq!(sess, vec![7, 9]);
    }

    /// The drain ids (history after the push ++ next token) equal the next entry's ids after the sync.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_drain_ids_match_next_entry() {
        let mut offs = [0u64; PLE_N_HEADS];
        let mut vocab = [0u64; PLE_N_HEADS];
        for h in 0..offs.len() {
            vocab[h] = 20_000_003 + 10 * h as u64;
            offs[h] = if h == 0 { 0 } else { offs[h - 1] + vocab[h - 1] };
        }
        let p = PleParams {
            ngram_size: 3, heads_per_ngram: 8, conv_kernel: 4, eos_token_id: 248044, image_token_id: 248056,
            layer_multipliers: [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9],
            head_offsets: offs, head_vocab_sizes: vocab,
            head_dim: 128, emb_len: 2048, conv_channels: 8192, layer: 1,
        };
        let keep = p.ngram_size - 1;
        let mut sess: Vec<u32> = Vec::new();
        let mut gc: Vec<u32> = Vec::new();
        let toks: Vec<u32> = (0..keep as u32 + 6).map(|i| 1000 + i * 37).collect();
        let mut cap_reached = false;
        for w in toks.windows(2) {
            let (tok, next) = (w[0], w[1]);
            ple_history_sync(&gc, &mut sess);
            // step N: ple_block pushes `tok` into both carriers, then the drained point forms the drain ids.
            push_keep(&mut sess, tok, keep);
            push_keep(&mut gc, tok, keep);
            cap_reached |= sess.len() == keep;
            let drain = ple_ids_for(&sess, next, &p);
            // step N+1 entry: sync (no restore), then the entry ids.
            ple_history_sync(&gc, &mut sess);
            assert_eq!(drain, ple_ids_for(&sess, next, &p));
            // control: a restored gc history changes the entry ids, so the drain ids would be stale.
            let restored: Vec<u32> = vec![7, 9, 11];
            let mut sess2 = sess.clone();
            ple_history_sync(&restored, &mut sess2);
            assert_ne!(drain, ple_ids_for(&sess2, next, &p));
        }
        assert!(cap_reached, "history cap must be reached");
    }
}
