// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp M-row verify (S1q2b; plan.md 11 C-VERIFY, 11c V1/V5, 11d D-MIXER, 11e D-PLE).
//!
//! `verify_qwen4exp` runs M = K + 1 <= 5 rows through its OWN body, the m-row mirror of `decode_step_qwen4exp`
//! (`forward/qwen4exp.rs:231-314`): hc rows (`hc_a_rows` / `hc_bcde_rows`), PLE rows (`ple_rows`, decode's
//! `ple_block` per row), GDN mixer = the decode `gdn_forward(.., 1, ..)` once per row (`gdn_rows`), FA mixer =
//! the decode FA site once per row (`fa_indexer_rows`), `moe_rows`, head COMBINE over all rows, `proj_rows` LM head,
//! the decode argmax per row. Every row is bitwise equal to a decode step from the same state; no prefill kernel
//! is called. `Qwen4ExpSnapshot` is the reject rollback (recurrent state only: FA / indexer KV are positional and
//! rewritten by the replay).

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, DeviceView, GpuDevice, HostBuffer};
use laiath_kernels::hc_mix as k5;

use crate::cache::Session;
use crate::model::arch::qwen4exp::QWEN4EXP_PLE_LAYER;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{KQuantSoa, LayerType, ModelWeights};

use super::qwen::layer_dispatch::gdn_forward;
use super::qwen4exp::{decode_table_maintain, decode_table_maintain_pre, ple_history_sync};
use super::qwen4exp_attn::{fa_indexer_rows, Q4eFaTarget};
use super::qwen4exp_moe::{moe_rows, Qwen4ExpMoeRowsScratch, Qwen4ExpMoeScratch};
use super::qwen4exp_rows::{hc_a_rows, hc_bcde_rows, ple_hist_push, ple_rows, proj_rows, Qwen4ExpRowsScratch};
pub use super::qwen4moe_verify::VerifyOut;

/// Largest qwen4exp verify run (1 + the MTP draft depth `K_MAX`), bounded by the fused GDN core rows kernel
/// (`GDN_CORE_ROWS_MAX_M`). Its own constant: `qwen4moe_verify::VERIFY_M_MAX` is 8 for the qwen4moe DFlash2 verify.
pub const VERIFY_M_MAX: usize = 5;

/// IQ4_XS: `output.weight`.
const DTYPE_IQ4_XS: u32 = 23;

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4exp verify {op} failed rc={rc}");
    }
    Ok(())
}

/// Device copy of `bytes` bytes (`dst` and `src` device pointers).
fn d2d(op: &str, dst: *mut u8, src: *const u8, bytes: usize) -> Result<()> {
    check_rc(op, unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst, src, bytes as i64) })
}

/// WP-S1q26e (C-GATHER, plan.md 34.4): every qwen4exp embedding site gathers its rows on the device from
/// `weights.token_embd` (KG1 kernel) into `dst` (`[ids.len(), hidden]` f32, queue-ordered), from ids it put in `ids_dev`.
/// `stage = Some(pinned)`: the ids go by `HostBuffer::write` + `async_copy_to_device` (queue-ordered, no blocking h2d;
/// the caller's WAR argument decides when the stage may be rewritten) and the call returns true (a pinned buffer may
/// still be read by the queue; `*staged` is set true right after the async copy, for the callers' error paths);
/// `None`: a blocking 4 B/row `copy_from_host`.
/// Every id is checked `< vocab` on the host before the upload (Err names the id).
pub(crate) fn embed_gather_rows(
    weights: &ModelWeights, ids: &[u32], ids_dev: &DeviceBuffer<i32>, stage: Option<&HostBuffer>, staged: &mut bool,
    dst: *mut f32,
) -> Result<()> {
    let (hidden, vocab) = (weights.hidden_size, weights.vocab_size);
    anyhow::ensure!(weights.token_embd.len() > 0, "qwen4exp embed gather: token_embd is not on the device (arch qwen4exp)");
    anyhow::ensure!(
        crate::model::weights::tensor_dtype(&weights.gguf, "token_embd.weight") == DTYPE_IQ4_XS,
        "qwen4exp embed gather: token_embd.weight is not IQ4_XS"
    );
    let n = ids.len();
    anyhow::ensure!(n >= 1 && n <= ids_dev.len(), "qwen4exp embed gather: {n} rows vs ids capacity {}", ids_dev.len());
    let mut ids_i32 = Vec::with_capacity(n);
    for &id in ids {
        anyhow::ensure!((id as usize) < vocab, "qwen4exp embed gather: token id {id} >= vocab {vocab}");
        ids_i32.push(id as i32);
    }
    if let Some(st) = stage {
        let bytes = n * std::mem::size_of::<i32>();
        anyhow::ensure!(bytes <= st.size(), "qwen4exp embed gather: ids {bytes} B > staging {} B", st.size());
        unsafe { st.write(0, std::slice::from_raw_parts(ids_i32.as_ptr() as *const u8, bytes)) };
        st.async_copy_to_device(ids_dev.as_mut_ptr() as *mut u8, 0, bytes)?;
        *staged = true;
    } else {
        ids_dev.copy_from_host(&ids_i32)?;
    }
    check_rc("embed gather", unsafe {
        laiath_kernels::dequant_q4_0::laiath_dequant_gather_rows_iq4_xs(
            weights.token_embd.as_ptr(), ids_dev.as_ptr(), n as i32, dst, hidden as i32, vocab as i32)
    })
}

/// Device scratch of `verify_qwen4exp` (no `ScratchBuffers` slot exists for it; the owner, `Qwen4ExpMtpScratch`
/// of S1q4, holds one and passes it to every call).
pub struct Qwen4ExpVerifyScratch {
    pub(crate) rows: Qwen4ExpRowsScratch,
    pub(crate) moe: Qwen4ExpMoeRowsScratch,
    /// m-row staging of the GDN mixer (`gdn_rows`).
    gdn_stage: GdnRowsStage,
    /// `[M, hidden]` mixer outputs.
    mixer_out: DeviceBuffer<f32>,
    /// `[M, vocab]` LM head logits.
    pub(crate) logits: DeviceBuffer<f32>,
    /// H5: `m` masked + `e <= m` unmasked argmax results (`2 * VERIFY_M_MAX`), read back once.
    pub(crate) argmax: DeviceBuffer<i32>,
    /// H3 / WP-S1q26e: pinned staging of the token ids (`VERIFY_M_MAX` i32) and their device copy. Written only at
    /// the start of a verify call that ends with the blocking argmax readback (DA-38).
    ids_stage: HostBuffer,
    pub(crate) ids_dev: DeviceBuffer<i32>,
    hidden: usize,
    vocab: usize,
}

fn dev_bytes<T: Copy>(b: &DeviceBuffer<T>) -> usize {
    b.len() * std::mem::size_of::<T>()
}

/// Bytes of the buffers a `Qwen4ExpRowsScratch` owns (U9 work-bytes sums).
pub(crate) fn rows_scratch_bytes(r: &Qwen4ExpRowsScratch) -> usize {
    [&r.res, &r.xn, &r.gate, &r.mixed, &r.block_out, &r.emb, &r.key, &r.val, &r.ple_gate]
        .iter()
        .map(|b| dev_bytes(b))
        .sum::<usize>()
        + r.inj.iter().map(dev_bytes).sum::<usize>()
        + dev_bytes(&r.lo)
        + r.emb_host.len() * std::mem::size_of::<f32>()
}

/// Bytes of the buffers a `Qwen4ExpMoeRowsScratch` owns.
pub(crate) fn moe_rows_scratch_bytes(s: &Qwen4ExpMoeRowsScratch) -> usize {
    [&s.logits, &s.gu, &s.down, &s.sh_g, &s.sh_u, &s.sh_o, &s.sh_s, &s.topk_w].iter().map(|b| dev_bytes(b)).sum::<usize>()
        + dev_bytes(&s.packed)
        + dev_bytes(&s.chunks)
        + dev_bytes(&s.topk_idx)
        + s.logits_host.len() * std::mem::size_of::<f32>()
}

/// Test-only counters: verify calls and H5 argmax readbacks (U3 smoke: one readback per verify).
#[cfg(test)]
pub(crate) static VERIFY_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static VERIFY_ARGMAX_READBACKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// H5: the argmax of `m` logits rows with ONE readback: row r takes the masked argmax (`eos` excluded) iff
/// `r < eos_rows`; then, when `eos_rows > 0`, the unmasked argmax of rows `< e` (`e = min(eos_rows, m)`).
/// Returns the tokens and the bitmask (bit r iff r < e and the unmasked argmax of row r is `eos`).
/// Same tie-break (lowest index) and EOS rule as `laiath_argmax_f32` per row.
///
/// Launch-order INVARIANT (RT-103, DA-36): the masked launch over m rows comes first, then the unmasked launch
/// over e <= m rows, and no other `laiath_argmax_f32_m*` call is issued between the two launches and the one
/// readback. `argmax_f32_m_impl` keeps a process-wide partial scratch and frees it with no wait when it grows
/// (element_wise_int4.cpp:3693-3701); with m first, the second launch (e <= m) never grows it while the first is
/// pending.
pub(crate) fn argmax_rows(
    logits: *const f32, vocab: usize, eos: u32, m: usize, eos_rows: usize, argmax: &DeviceBuffer<i32>,
) -> Result<(Vec<u32>, u32)> {
    let e = eos_rows.min(m);
    anyhow::ensure!(m >= 1 && m + e <= argmax.len(), "qwen4exp verify argmax: {m} + {e} rows > {}", argmax.len());
    let mask_bits: u64 = if e == 0 { 0 } else { (1u64 << e) - 1 };
    check_rc("argmax rows", unsafe {
        elementwise::laiath_argmax_f32_m_sessmask(
            logits, vocab as i32, eos as i32, mask_bits, 1, argmax.as_mut_ptr(), m as i32)
    })?;
    if e > 0 {
        check_rc("argmax eos rows", unsafe {
            elementwise::laiath_argmax_f32_m(
                logits, vocab as i32, eos as i32, 0, argmax.as_mut_ptr().add(m), e as i32)
        })?;
    }
    let mut a = vec![0i32; m + e];
    argmax.copy_to_host(&mut a)?;
    #[cfg(test)]
    VERIFY_ARGMAX_READBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut eos_top = 0u32;
    for r in 0..e {
        if a[m + r] as u32 == eos {
            eos_top |= 1u32 << r;
        }
    }
    Ok((a[..m].iter().map(|&t| t as u32).collect(), eos_top))
}

impl Qwen4ExpVerifyScratch {
    pub fn new(gpu: &GpuDevice, weights: &ModelWeights) -> Result<Self> {
        let (hidden, vocab) = (weights.hidden_size, weights.vocab_size);
        let mut rows = None;
        Qwen4ExpRowsScratch::ensure(&mut rows, gpu, hidden, VERIFY_M_MAX)?;
        let mut moe = None;
        Qwen4ExpMoeRowsScratch::ensure(
            &mut moe, gpu, weights.n_experts, weights.n_experts_used, weights.intermediate_size, hidden, VERIFY_M_MAX,
        )?;
        Ok(Self {
            rows: rows.expect("rows scratch ensured"),
            moe: moe.expect("moe rows scratch ensured"),
            gdn_stage: GdnRowsStage::new(gpu, weights, VERIFY_M_MAX)?,
            mixer_out: gpu.alloc::<f32>(VERIFY_M_MAX * hidden)?,
            logits: gpu.alloc::<f32>(VERIFY_M_MAX * vocab)?,
            argmax: gpu.alloc::<i32>(2 * VERIFY_M_MAX)?,
            ids_stage: HostBuffer::new(VERIFY_M_MAX * std::mem::size_of::<i32>())?,
            ids_dev: gpu.alloc::<i32>(VERIFY_M_MAX)?,
            hidden,
            vocab,
        })
    }

    /// Bytes of every buffer this scratch owns (device and pinned staging; U9 / RT-107).
    pub fn work_bytes(&self) -> usize {
        rows_scratch_bytes(&self.rows)
            + moe_rows_scratch_bytes(&self.moe)
            + dev_bytes(&self.gdn_stage.qkv)
            + dev_bytes(&self.gdn_stage.gate)
            + dev_bytes(&self.gdn_stage.out_in)
            + dev_bytes(&self.mixer_out)
            + dev_bytes(&self.logits)
            + dev_bytes(&self.argmax)
            + self.ids_stage.size()
            + dev_bytes(&self.ids_dev)
    }

    /// The `[VERIFY_M_MAX, vocab]` LM-head logits the last verify wrote (valid after its blocking argmax readback).
    /// Read-only: a sampled MTP round copies the first m rows to the host (plan 34.20.3a, WP-S1q32w).
    pub(crate) fn logits_dev(&self) -> &DeviceBuffer<f32> {
        &self.logits
    }

    /// Allocate on first use; re-allocate when the model shape differs.
    pub fn ensure(slot: &mut Option<Self>, gpu: &GpuDevice, weights: &ModelWeights) -> Result<()> {
        if slot.as_ref().is_some_and(|s| s.hidden == weights.hidden_size && s.vocab == weights.vocab_size) {
            return Ok(());
        }
        *slot = Some(Self::new(gpu, weights)?);
        Ok(())
    }
}

/// Swap the GDN state of layer `gdn_idx` between the cache and the scratch exactly as decode does
/// (`forward/qwen4exp.rs:264-273`); an involution.
pub(crate) fn gdn_swap(buf: &mut ScratchBuffers, gc: &mut GpuSessionCache, gdn_idx: usize) {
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
}

/// m-row staging of the GDN mixer sites that run as one m-row launch (`gdn_rows`): the attn_qkv and attn_gate
/// outputs `[m, qkv_dim]` / `[m, v_dim]` and the ssm_out inputs `[m, v_dim]`.
pub struct GdnRowsStage {
    qkv: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    out_in: DeviceBuffer<f32>,
    m_cap: usize,
    qkv_dim: usize,
    v_dim: usize,
}

impl GdnRowsStage {
    pub fn new(gpu: &GpuDevice, weights: &ModelWeights, m_cap: usize) -> Result<Self> {
        let cfg = weights.config.gdn();
        let (qkv_dim, v_dim) = (cfg.qkv_dim(), cfg.n_v_heads * cfg.s_v);
        Ok(Self {
            qkv: gpu.alloc::<f32>(m_cap * qkv_dim)?,
            gate: gpu.alloc::<f32>(m_cap * v_dim)?,
            out_in: gpu.alloc::<f32>(m_cap * v_dim)?,
            m_cap,
            qkv_dim,
            v_dim,
        })
    }
}

/// IQ weight on the AOS route: the m-row KD2 GEMV `laiath_dequant_matvec_iq_m` (via `proj_rows`) gives each row
/// bitwise equal to the m = 1 decode GEMV the decode body launches for it.
pub(crate) fn iq_rows_ok(dtype: u32, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>, kq: &Option<KQuantSoa>) -> bool {
    matches!(dtype, 20 | 21 | 23) && soa.is_none() && kq.is_none()
}

/// Queue-ordered device copy (no host wait).
fn d2d_q(op: &str, dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
    check_rc(op, unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(dst as *mut u8, src as *const u8, (n * std::mem::size_of::<f32>()) as i64)
    })
}

/// GDN mixer over `m` rows (plan 11d D-MIXER; perf hotspot 1): each row bitwise equal to the decode call
/// `gdn_forward(.., 1, .., None, true, false, true)` from the same state. The IQ input projections (attn_qkv,
/// attn_gate) and the IQ ssm_out run once for all m rows (`laiath_dequant_matvec_iq_m`, KD2: per-row bits of
/// the m = 1 decode GEMV); the rest of the decode body runs per row in row order on the swapped-in state:
/// ssm_alpha / ssm_beta (and any non-IQ projection) as the decode launch on row r, the staged qkv / gate row
/// copied into `buf.qkv` / `buf.gate`, `gdn_decode_mid_f32` (conv, gates, recurrence, gated norm), then the
/// ssm_out input row staged. m = 1, or a layer `gdn_decode_split_ok` refuses, runs `gdn_forward` per row
/// (`gdn_rows_decode`). `rows_in` / `rows_out` are device `[m, hidden]` f32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_rows(
    weights: &ModelWeights,
    il: usize,
    m: usize,
    rows_in: *const f32,
    rows_out: *mut f32,
    stage: &GdnRowsStage,
    buf: &mut ScratchBuffers,
    gc: &mut GpuSessionCache,
    gpu: &GpuDevice,
    mut ckpt: Option<&mut Qwen4ExpRowCkpt>,
) -> Result<()> {
    use crate::model::layers::gdn::{gdn_decode_mid_f32, gdn_decode_split_ok};
    use crate::model::utils::{
        iq_grain_for, quant_matvec_batched_soa_kq_bf16in_g, quant_matvec_batched_soa_kq_g,
        quant_matvec_batched_with_bf16_weight_io_g,
    };
    let layer = &weights.layers[il];
    let gdn = layer.gdn.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4exp layer {il}: GDN layer without GdnWeights"))?;
    let cfg = weights.config.gdn();
    let (qkv_dim, v_dim, nv) = (cfg.qkv_dim(), cfg.n_v_heads * cfg.s_v, cfg.n_v_heads);
    if m < 2 || m > stage.m_cap || stage.qkv_dim != qkv_dim || stage.v_dim != v_dim || !gdn_decode_split_ok(gdn, weights, buf) {
        return gdn_rows_decode(weights, il, m, rows_in, rows_out, buf, gc, gpu, ckpt);
    }
    let hidden = weights.hidden_size;
    let grain = iq_grain_for(weights.config.arch_tag());
    let (m_i, h_i, qkv_i, v_i, nv_i) = (m as i32, hidden as i32, qkv_dim as i32, v_dim as i32, nv as i32);
    let qkv_m = iq_rows_ok(gdn.attn_qkv_dtype, &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa);
    let gate_m = iq_rows_ok(gdn.attn_gate_dtype, &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa);
    let out_m = iq_rows_ok(gdn.ssm_out_dtype, &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa);
    let rc = |op: &str, rc: i32| -> Result<()> {
        if rc != 0 {
            bail!("qwen4exp verify layer {il} gdn rows {op} failed rc={rc}");
        }
        Ok(())
    };

    // F1 (gdn_q4e_core): attn_qkv / attn_gate m-row, then alpha / beta + conv .. gated norm of all m rows in ONE
    // launch (each row bit-equal to the chain below; checkpoint slots written by the kernel), then ssm_out m-row.
    if qkv_m && gate_m && out_m && crate::model::layers::gdn_q4e_core::core_ok(gdn, weights, buf, m) {
        unsafe {
            proj_rows(gpu, gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &None, &None, rows_in, stage.qkv.as_mut_ptr(), m_i, qkv_i, h_i)?;
            proj_rows(gpu, gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &None, &None, rows_in, stage.gate.as_mut_ptr(), m_i, v_i, h_i)?;
        }
        let gdn_idx = gc.sub_idx(il);
        gc.flush_gdn_f32_shadow();
        gdn_swap(buf, gc, gdn_idx);
        let r = (|| -> Result<()> {
            let slots = match ckpt.as_deref_mut() {
                Some(c) => c.gdn_slot_ptrs(m - 1, gdn_idx, buf)?,
                None => Vec::new(),
            };
            crate::model::layers::gdn_q4e_core::core_rows(
                gdn, weights, buf, gpu, m, rows_in, stage.qkv.as_ptr(), stage.gate.as_ptr(), stage.out_in.as_mut_ptr(), &slots)
        })();
        gdn_swap(buf, gc, gdn_idx);
        r?;
        unsafe {
            proj_rows(gpu, gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &None, &None, stage.out_in.as_ptr(), rows_out, m_i, h_i, v_i)?;
        }
        return Ok(());
    }

    // m-row input projections (read only `rows_in`).
    unsafe {
        if qkv_m {
            proj_rows(gpu, gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &None, &None, rows_in, stage.qkv.as_mut_ptr(), m_i, qkv_i, h_i)?;
        }
        if gate_m {
            proj_rows(gpu, gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &None, &None, rows_in, stage.gate.as_mut_ptr(), m_i, v_i, h_i)?;
        }
    }

    let gdn_idx = gc.sub_idx(il);
    gc.flush_gdn_f32_shadow();
    gdn_swap(buf, gc, gdn_idx);
    let mut r_out: Result<()> = Ok(());
    for r in 0..m {
        let step = (|| -> Result<()> {
            let x = unsafe { rows_in.add(r * hidden) };
            // The four input projections of row r, as `gdn_forward` launches them at seq_len 1 (the bf16 input
            // shadow is never read at m = 1, so `None` takes the same arm).
            if qkv_m {
                d2d_q("gdn qkv row", buf.qkv.as_mut_ptr(), unsafe { stage.qkv.as_ptr().add(r * qkv_dim) }, qkv_dim)?;
            } else {
                rc("qkv", unsafe {
                    quant_matvec_batched_soa_kq_bf16in_g(
                        gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa, None,
                        x, buf.qkv.as_mut_ptr(), 1, qkv_i, h_i, gpu, grain)
                })?;
            }
            for (dt, w, soa, kq, out) in [
                (gdn.ssm_alpha_dtype, &gdn.ssm_alpha, &gdn.ssm_alpha_soa, &gdn.ssm_alpha_kq_soa, buf.alpha.as_mut_ptr()),
                (gdn.ssm_beta_dtype, &gdn.ssm_beta, &gdn.ssm_beta_soa, &gdn.ssm_beta_kq_soa, buf.beta.as_mut_ptr()),
            ] {
                rc("alpha/beta", unsafe {
                    if kq.is_some() {
                        quant_matvec_batched_soa_kq_bf16in_g(dt, w.as_ptr(), soa, kq, None, x, out, 1, nv_i, h_i, gpu, grain)
                    } else {
                        quant_matvec_batched_with_bf16_weight_io_g(dt, w.as_ptr(), soa, None, None, x, out, 1, nv_i, h_i, grain)
                    }
                })?;
            }
            if gate_m {
                d2d_q("gdn gate row", buf.gate.as_mut_ptr(), unsafe { stage.gate.as_ptr().add(r * v_dim) }, v_dim)?;
            } else {
                rc("gate", unsafe {
                    quant_matvec_batched_soa_kq_bf16in_g(
                        gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa, None,
                        x, buf.gate.as_mut_ptr(), 1, v_i, h_i, gpu, grain)
                })?;
            }
            gdn_decode_mid_f32(gdn, weights, buf, gpu, il)?;
            if out_m {
                d2d_q("gdn out row", unsafe { stage.out_in.as_mut_ptr().add(r * v_dim) }, buf.gdn_out.as_ptr(), v_dim)
            } else {
                rc("ssm_out", unsafe {
                    quant_matvec_batched_soa_kq_g(
                        gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa,
                        buf.gdn_out.as_ptr(), rows_out.add(r * hidden), 1, h_i, v_i, gpu, grain)
                })
            }
        })();
        // WP-S1q13: slot r = the state after row r (r < m - 1); the conv handles ping-pong every row, so the
        // handles are read here, after the row returned.
        let step = match (step, ckpt.as_deref_mut()) {
            (Ok(()), Some(c)) if r + 1 < m => c.capture_gdn(gpu, &*gc, r, gdn_idx, &*buf, false),
            (s, _) => s,
        };
        if step.is_err() {
            r_out = step;
            break;
        }
    }
    gdn_swap(buf, gc, gdn_idx);
    r_out?;
    if out_m {
        unsafe {
            proj_rows(gpu, gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &None, &None, stage.out_in.as_ptr(), rows_out, m_i, h_i, v_i)?;
        }
    }
    Ok(())
}

/// The decode GDN site once per row (state swapped in once as decode does): per row r copy row r ->
/// `buf.scratch`, `gdn_forward(.., 1, .., None, true, false, true)`, copy `buf.attn_out` -> out row r. No other
/// write than decode makes (decode does not sync `scratch_bf16` in the GDN branch).
#[allow(clippy::too_many_arguments)]
fn gdn_rows_decode(
    weights: &ModelWeights,
    il: usize,
    m: usize,
    rows_in: *const f32,
    rows_out: *mut f32,
    buf: &mut ScratchBuffers,
    gc: &mut GpuSessionCache,
    gpu: &GpuDevice,
    mut ckpt: Option<&mut Qwen4ExpRowCkpt>,
) -> Result<()> {
    let layer = &weights.layers[il];
    let gdn = layer.gdn.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4exp layer {il}: GDN layer without GdnWeights"))?;
    let hidden = weights.hidden_size;
    let row_bytes = hidden * std::mem::size_of::<f32>();
    let gdn_idx = gc.sub_idx(il);
    gc.flush_gdn_f32_shadow();
    gdn_swap(buf, gc, gdn_idx);
    let mut r_out: Result<()> = Ok(());
    for r in 0..m {
        let step = (|| -> Result<()> {
            d2d("gdn row in", buf.scratch.as_mut_ptr() as *mut u8, unsafe { rows_in.add(r * hidden) } as *const u8, row_bytes)?;
            gdn_forward(gdn, weights, buf, 1, gpu, il, None, true, false, true)?;
            d2d("gdn row out", unsafe { rows_out.add(r * hidden) } as *mut u8, buf.attn_out.as_ptr() as *const u8, row_bytes)
        })();
        // WP-S1q13: the bf16 shadows are written on this path, so they are captured too (flagged per layer).
        let step = match (step, ckpt.as_deref_mut()) {
            (Ok(()), Some(c)) if r + 1 < m => {
                #[cfg(test)]
                GDN_ROWS_DECODE_CAPTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                c.capture_gdn(gpu, &*gc, r, gdn_idx, &*buf, true)
            }
            (s, _) => s,
        };
        if step.is_err() {
            r_out = step;
            break;
        }
    }
    gdn_swap(buf, gc, gdn_idx);
    r_out
}

/// [`verify_qwen4exp_ex`] without logits: the contract signature of plan 11 C-VERIFY (plus the scratch owner's
/// `vs`). Returns the rows' (masked) argmax and optionally the post-last-layer hc rows, and the number of
/// masked rows whose unmasked argmax was `eos` (H12; the popcount of `verify_qwen4exp_ex`'s bitmask).
#[allow(clippy::too_many_arguments)]
pub fn verify_qwen4exp(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    vs: &mut Qwen4ExpVerifyScratch,
    want_hc_rows: bool,
    eos_mask_rows: usize,
    eos: u32,
    ckpt: Option<&mut Qwen4ExpRowCkpt>,
) -> Result<(VerifyOut, u32)> {
    let (out, mask) =
        verify_qwen4exp_ex(weights, ids, session, gpu, gc, vs, false, want_hc_rows, eos_mask_rows, eos, ckpt, None)?;
    Ok((out, mask.count_ones()))
}

/// Verify `ids` (M in 1..=5) at `session.pos`: writes FA / indexer KV at `[P, P + M)`, advances GDN / PLE state,
/// `session.pos += M`. Rows `r < eos_mask_rows` take the masked argmax (`eos` excluded); for them the unmasked
/// argmax is also taken; the returned u32 is the per-row BITMASK (bit `r` set iff row `r < eos_mask_rows` and its
/// unmasked argmax == `eos`; M <= 5 fits). `want_logits` returns `[M, vocab]` host logits;
/// `want_hc_rows` returns `[M, 4 * hidden]` (the residual after the head COMBINE, H11). `hc_dev` = Some copies the
/// same rows device-to-device (queue-ordered) into `hc_dev[..m * 4 * hidden]` (H4). No stop logic.
#[allow(clippy::too_many_arguments)]
pub fn verify_qwen4exp_ex(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    vs: &mut Qwen4ExpVerifyScratch,
    want_logits: bool,
    want_hc_rows: bool,
    eos_mask_rows: usize,
    eos: u32,
    ckpt: Option<&mut Qwen4ExpRowCkpt>,
    hc_dev: Option<&DeviceBuffer<f32>>,
) -> Result<(VerifyOut, u32)> {
    verify_qwen4exp_ex_maint(
        weights, ids, session, gpu, gc, vs, want_logits, want_hc_rows, eos_mask_rows, eos, ckpt, hc_dev, false,
    )
}

/// [`verify_qwen4exp_ex`] with the maintenance mode of the MTP caller (WP-S1q78): `maint_pre` and
/// the overlap knob on (default; `LAIATH_Q4E_MAINT_OVERLAP=0` = off) runs only the `pre` half at the drained point (the `post` half runs after the next
/// draft chain, `Q4eSpec::do_drafts`); otherwise the serial `decode_table_maintain`.
#[allow(clippy::too_many_arguments)]
pub fn verify_qwen4exp_ex_maint(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    vs: &mut Qwen4ExpVerifyScratch,
    want_logits: bool,
    want_hc_rows: bool,
    eos_mask_rows: usize,
    eos: u32,
    ckpt: Option<&mut Qwen4ExpRowCkpt>,
    hc_dev: Option<&DeviceBuffer<f32>>,
    maint_pre: bool,
) -> Result<(VerifyOut, u32)> {
    let m = ids.len();
    anyhow::ensure!((1..=VERIFY_M_MAX).contains(&m), "qwen4exp verify: {m} rows not in 1..={VERIFY_M_MAX}");
    let pos = session.pos;
    anyhow::ensure!(pos > 0, "qwen4exp verify requires a prefilled session (pos > 0)");
    anyhow::ensure!(pos + m <= session.max_context, "context overflow: {pos} + {m} > {}", session.max_context);
    if weights.qwen4exp.is_none() {
        bail!("qwen4exp verify: model has no qwen4exp globals");
    }
    anyhow::ensure!(
        vs.hidden == weights.hidden_size && vs.vocab == weights.vocab_size,
        "qwen4exp verify: scratch shape does not match the model"
    );

    // DA-16: restore -> session history before the first row-id formation.
    ple_history_sync(&gc.ple_history, &mut session.ple_history);

    // The decode scratch (same acquisition as `decode_step_qwen4exp`).
    let mut buf = match gc.scratch.take() {
        Some(b) => b,
        None => ScratchBuffers::alloc_soa(gpu, 1, 1, weights)?,
    };
    let ensured = Qwen4ExpMoeScratch::ensure(
        &mut buf.qwen4exp_moe, gpu, weights.n_experts, weights.n_experts_used, weights.intermediate_size, weights.hidden_size,
    );
    let result = match ensured {
        Ok(()) => {
            let mut ms = buf.qwen4exp_moe.take().expect("qwen4exp_moe ensured");
            let mut staged = false;
            let r = verify_body(
                weights, ids, session, gpu, gc, &mut buf, &mut ms, vs, want_logits, want_hc_rows, eos_mask_rows, eos, ckpt,
                hc_dev, &mut staged, maint_pre,
            );
            buf.qwen4exp_moe = Some(ms);
            // RT-108: a call that issued the staging copy and then failed before its final readback drains the
            // queue, so a later `HostBuffer` drop never frees pinned memory a DMA still reads. The rc is ignored.
            if r.is_err() && staged {
                let _ = unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            }
            r
        }
        Err(e) => Err(e),
    };
    gc.scratch = Some(buf);
    let out = result?;
    session.pos += m;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn verify_body(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    buf: &mut ScratchBuffers,
    ms: &mut Qwen4ExpMoeScratch,
    vs: &mut Qwen4ExpVerifyScratch,
    want_logits: bool,
    want_hc_rows: bool,
    eos_mask_rows: usize,
    eos: u32,
    mut ckpt: Option<&mut Qwen4ExpRowCkpt>,
    hc_dev: Option<&DeviceBuffer<f32>>,
    staged: &mut bool,
    maint_pre: bool,
) -> Result<(VerifyOut, u32)> {
    #[cfg(test)]
    VERIFY_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let m = ids.len();
    let pos0 = session.pos;
    let hidden = weights.hidden_size;
    let vocab = weights.vocab_size;
    let eps = weights.config.rms_eps;
    let g4 = weights.qwen4exp.as_ref().expect("checked by the caller");
    let wide = 4 * hidden;
    let Qwen4ExpVerifyScratch { rows, moe, gdn_stage, mixer_out, logits, argmax, ids_stage, ids_dev, .. } = vs;

    // Embedding rows (device gather) -> block_out; layer 0 INIT broadcasts each to its 4 streams.
    {
        // H3: pinned ids staging + queue-ordered upload (no blocking h2d). The host write happens at the start of a
        // call that ends with the blocking argmax readback of H5, so no earlier copy still reads the staging, and
        // the previous call's gather (reader of `ids_dev`) is drained by the same readback.
        embed_gather_rows(weights, ids, ids_dev, Some(ids_stage), staged, rows.block_out.as_mut_ptr())?;
    }

    let mut p = 0usize; // inj[p] holds the inject logits of the previous mix
    let mut block_prev: *const f32 = rows.block_out.as_ptr();
    let np = std::ptr::null();

    for il in 0..weights.n_layers {
        let layer = &weights.layers[il];
        let Some(q4) = layer.qwen4exp.as_ref() else {
            bail!("qwen4exp layer {il}: no qwen4exp layer weights");
        };
        let w_up_attn = q4.hc_attn_up.as_ptr() as *const u16;
        let w_down_attn = q4.hc_attn_down.as_ptr() as *const u16;
        let w_inj_attn = q4.hc_attn_inject.as_ptr() as *const u16;

        // ---- mixer mix (A-E) ----
        unsafe {
            if il == 0 {
                hc_a_rows(rows, k5::HC_MODE_INIT, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, m, eps, 0)?;
                p = 1 - p;
            } else if il == QWEN4EXP_PLE_LAYER {
                // COMBINE (gamma null), PLE on the residual rows (decode `ple_block` per row), then NORM_ONLY + inject.
                hc_a_rows(rows, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, m, eps, 0)?;
                ple_rows(weights, ids, 0, session, gc, rows, eps, ckpt.as_deref_mut())?;
                hc_a_rows(rows, k5::HC_MODE_NORM_ONLY, np, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, m, eps, 0)?;
                p = 1 - p;
            } else {
                hc_a_rows(rows, k5::HC_MODE_COMBINE, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, m, eps, 0)?;
                p = 1 - p;
            }
            hc_bcde_rows(rows, w_down_attn, w_up_attn, rows.mixed.as_mut_ptr(), m, 0)?;
        }

        // ---- mixer (rows in = rows.mixed, rows out = mixer_out) ----
        if layer.layer_type == LayerType::Gdn {
            gdn_rows(weights, il, m, rows.mixed.as_ptr(), mixer_out.as_mut_ptr(), gdn_stage, buf, gc, gpu, ckpt.as_deref_mut())?;
        } else {
            let target = Q4eFaTarget::trunk(weights, gc, il)?;
            fa_indexer_rows(
                &target, pos0, m, rows.mixed.as_ptr(), mixer_out.as_mut_ptr(), session.max_context, buf, gpu, gc,
            )?;
        }

        // ---- FFN mix (A-E) + MoE ----
        unsafe {
            hc_a_rows(
                rows, k5::HC_MODE_COMBINE, mixer_out.as_ptr(), p, layer.post_attention_norm.as_ptr(),
                q4.hc_ffn_inject.as_ptr() as *const u16, true, true, m, eps, 0,
            )?;
            p = 1 - p;
            hc_bcde_rows(rows, q4.hc_ffn_down.as_ptr() as *const u16, q4.hc_ffn_up.as_ptr() as *const u16, rows.mixed.as_mut_ptr(), m, 0)?;
        }
        moe_rows(weights, il, rows.mixed.as_ptr(), rows.block_out.as_mut_ptr(), m, moe, ms, gpu)?;
        block_prev = rows.block_out.as_ptr();
    }

    // ---- head: COMBINE with output_hc_norm over all rows, hc rows (H11), output hc down/up, collapse ----
    unsafe {
        hc_a_rows(rows, k5::HC_MODE_COMBINE, block_prev, p, weights.output_norm.as_ptr(), std::ptr::null(), true, false, m, eps, 0)?;
    }
    if let Some(dst) = hc_dev {
        // H4: the residual rows stay on the device; queue-ordered, so the final argmax readback drains it.
        anyhow::ensure!(dst.len() >= m * wide, "qwen4exp verify: hc_dev holds {} f32 < {}", dst.len(), m * wide);
        d2d_q("hc rows dev", dst.as_mut_ptr(), rows.res.as_ptr(), m * wide)?;
    }
    let hc_rows = if want_hc_rows {
        let mut h = vec![0.0f32; m * wide];
        rows.res.copy_to_host(&mut h)?;
        Some(h)
    } else {
        None
    };
    unsafe {
        hc_bcde_rows(
            rows, g4.output_hc_down.as_ptr() as *const u16, g4.output_hc_up.as_ptr() as *const u16,
            rows.mixed.as_mut_ptr(), m, 0,
        )?;
        // LM head rows (KD2 `laiath_dequant_matvec_iq_m` form, IQ4_XS), then the decode argmax per row.
        proj_rows(
            gpu, DTYPE_IQ4_XS, weights.output.as_ptr(), &None, &None, rows.mixed.as_ptr(), logits.as_mut_ptr(),
            m as i32, vocab as i32, hidden as i32,
        )?;
    }
    let (next, eos_top) = argmax_rows(logits.as_ptr(), vocab, eos, m, eos_mask_rows, argmax)?;
    let logits_host = if want_logits {
        let mut h = vec![0.0f32; m * vocab];
        logits.copy_to_host(&mut h)?;
        Some(h)
    } else {
        None
    };

    // Drained point (the argmax readbacks above observed the round's last kernel), as decode.
    if maint_pre && crate::model::expert_host_pool::maint_overlap_on() {
        decode_table_maintain_pre(weights)?;
    } else {
        decode_table_maintain(weights)?;
    }
    Ok((VerifyOut { argmax: next, logits: logits_host, hc_rows }, eos_top))
}

fn alloc_like<T: Copy>(gpu: &GpuDevice, src: &[DeviceBuffer<T>]) -> Result<Vec<DeviceBuffer<T>>> {
    src.iter().map(|b| Ok(gpu.alloc::<T>(b.len())?)).collect()
}

fn bytes_of<T: Copy>(v: &[DeviceBuffer<T>]) -> usize {
    v.iter().map(|b| b.len() * std::mem::size_of::<T>()).sum()
}

fn d2d_buf<T: Copy>(op: &str, dst: &DeviceBuffer<T>, src: &DeviceBuffer<T>) -> Result<()> {
    anyhow::ensure!(dst.len() == src.len(), "qwen4exp snapshot {op}: len {} != {}", dst.len(), src.len());
    d2d(op, dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, src.len() * std::mem::size_of::<T>())
}

/// Rollback snapshot of every recurrent qwen4exp state (plan 11 C-VERIFY; precedent `Qwen4MoeSnapshot`): per GDN
/// layer the state and conv state (f32, plus the bf16 copies when the cache holds them), the PLE conv state, both
/// PLE token histories and `session.pos`. FA K/V and the indexer pool are positional (every row a later call reads
/// is rewritten by the replay of the accepted tokens), so they have no snapshot. `ensure` allocates once;
/// `restore` copies into the existing cache buffers and never frees or reallocates.
pub struct Qwen4ExpSnapshot {
    pub(crate) gdn: Vec<DeviceBuffer<f32>>,
    conv: Vec<DeviceBuffer<f32>>,
    gdn_bf16: Vec<DeviceBuffer<u16>>,
    conv_bf16: Vec<DeviceBuffer<u16>>,
    ple_conv: Option<DeviceBuffer<f32>>,
    ready: bool,
    gc_ple_history: Vec<u32>,
    sess_ple_history: Vec<u32>,
    pub(crate) pos: usize,
    taken: bool,
}

impl Default for Qwen4ExpSnapshot {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen4ExpSnapshot {
    pub fn new() -> Self {
        Self {
            gdn: Vec::new(), conv: Vec::new(), gdn_bf16: Vec::new(), conv_bf16: Vec::new(), ple_conv: None,
            ready: false, gc_ple_history: Vec::new(), sess_ple_history: Vec::new(), pos: 0, taken: false,
        }
    }

    /// Device bytes held (0 before `ensure`).
    pub fn bytes(&self) -> usize {
        bytes_of(&self.gdn) + bytes_of(&self.conv) + bytes_of(&self.gdn_bf16) + bytes_of(&self.conv_bf16)
            + self.ple_conv.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<f32>())
    }

    /// Allocate buffers shaped like `gc`'s state (once; a later call checks the shapes still match).
    pub fn ensure(&mut self, gpu: &GpuDevice, gc: &GpuSessionCache) -> Result<()> {
        if self.ready {
            anyhow::ensure!(
                self.gdn.len() == gc.gdn_states.len() && self.conv.len() == gc.gdn_conv_states.len()
                    && self.gdn_bf16.len() == gc.gdn_states_bf16.len() && self.conv_bf16.len() == gc.gdn_conv_states_bf16.len()
                    && self.ple_conv.as_ref().map(|b| b.len()) == gc.ple_conv_state.as_ref().map(|b| b.len()),
                "qwen4exp snapshot: the session cache shape changed after the first ensure"
            );
            return Ok(());
        }
        self.gdn = alloc_like(gpu, &gc.gdn_states)?;
        self.conv = alloc_like(gpu, &gc.gdn_conv_states)?;
        self.gdn_bf16 = alloc_like(gpu, &gc.gdn_states_bf16)?;
        self.conv_bf16 = alloc_like(gpu, &gc.gdn_conv_states_bf16)?;
        self.ple_conv = match gc.ple_conv_state.as_ref() {
            Some(b) => Some(gpu.alloc::<f32>(b.len())?),
            None => None,
        };
        self.ready = true;
        Ok(())
    }

    /// Copy the recurrent state and `session.pos` out. Call before the verify that may be rolled back.
    pub fn take(&mut self, gc: &mut GpuSessionCache, session: &Session) -> Result<()> {
        anyhow::ensure!(self.ready, "qwen4exp snapshot: take before ensure");
        gc.flush_gdn_f32_shadow();
        for (d, s) in self.gdn.iter().zip(&gc.gdn_states) { d2d_buf("gdn", d, s)?; }
        for (d, s) in self.conv.iter().zip(&gc.gdn_conv_states) { d2d_buf("gdn conv", d, s)?; }
        for (d, s) in self.gdn_bf16.iter().zip(&gc.gdn_states_bf16) { d2d_buf("gdn bf16", d, s)?; }
        for (d, s) in self.conv_bf16.iter().zip(&gc.gdn_conv_states_bf16) { d2d_buf("gdn conv bf16", d, s)?; }
        if let (Some(d), Some(s)) = (self.ple_conv.as_ref(), gc.ple_conv_state.as_ref()) {
            d2d_buf("ple conv", d, s)?;
        }
        self.gc_ple_history.clear();
        self.gc_ple_history.extend_from_slice(&gc.ple_history);
        self.sess_ple_history.clear();
        self.sess_ple_history.extend_from_slice(&session.ple_history);
        self.pos = session.pos;
        self.taken = true;
        Ok(())
    }

    /// Copy the snapshot back into the live buffers and reset `session.pos` / the PLE histories. The caller then
    /// replays the accepted tokens.
    pub fn restore(&self, gc: &mut GpuSessionCache, session: &mut Session) -> Result<()> {
        anyhow::ensure!(self.taken, "qwen4exp snapshot: restore before take");
        anyhow::ensure!(
            self.gdn.len() == gc.gdn_states.len() && self.conv.len() == gc.gdn_conv_states.len()
                && self.gdn_bf16.len() == gc.gdn_states_bf16.len() && self.conv_bf16.len() == gc.gdn_conv_states_bf16.len(),
            "qwen4exp snapshot: restore into a cache of a different shape"
        );
        for (d, s) in gc.gdn_states.iter().zip(&self.gdn) { d2d_buf("gdn", d, s)?; }
        for (d, s) in gc.gdn_conv_states.iter().zip(&self.conv) { d2d_buf("gdn conv", d, s)?; }
        for (d, s) in gc.gdn_states_bf16.iter().zip(&self.gdn_bf16) { d2d_buf("gdn bf16", d, s)?; }
        for (d, s) in gc.gdn_conv_states_bf16.iter().zip(&self.conv_bf16) { d2d_buf("gdn conv bf16", d, s)?; }
        if let (Some(d), Some(s)) = (gc.ple_conv_state.as_ref(), self.ple_conv.as_ref()) {
            d2d_buf("ple conv", d, s)?;
        }
        gc.ple_history.clear();
        gc.ple_history.extend_from_slice(&self.gc_ple_history);
        session.ple_history.clear();
        session.ple_history.extend_from_slice(&self.sess_ple_history);
        session.pos = self.pos;
        Ok(())
    }
}

/// Test-only count of fallback-path (`gdn_rows_decode`) checkpoint captures (RT-90).
#[cfg(test)]
pub(crate) static GDN_ROWS_DECODE_CAPTURES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test-only count of [`Qwen4ExpRowCkpt::restore`] calls.
#[cfg(test)]
pub(crate) static CKPT_RESTORES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Queue-ordered u16 device copy (bf16 shadows).
fn d2d_q_u16(op: &str, dst: *mut u16, src: *const u16, n: usize) -> Result<()> {
    check_rc(op, unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(dst as *mut u8, src as *const u8, (n * std::mem::size_of::<u16>()) as i64)
    })
}

/// Queue-ordered copy `dst <- src` of equal-length buffers.
fn d2d_buf_q<T: Copy>(op: &str, dst: &DeviceBuffer<T>, src: &DeviceBuffer<T>) -> Result<()> {
    anyhow::ensure!(dst.len() == src.len(), "qwen4exp ckpt {op}: len {} != {}", dst.len(), src.len());
    check_rc(op, unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
            dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, (src.len() * std::mem::size_of::<T>()) as i64,
        )
    })
}

/// Non-owning per-layer views of one arena (running element offsets, as `session_cache.rs` slices its arenas).
fn arena_views<T: Copy>(arena: &DeviceBuffer<T>, lens: &[usize]) -> Vec<DeviceBuffer<T>> {
    let mut off = 0usize;
    lens.iter()
        .map(|&n| {
            let v = DeviceBuffer::<T>::borrow_bytes(arena, off * std::mem::size_of::<T>(), n);
            off += n;
            v
        })
        .collect()
}

/// WP-S1q13: per-row recurrent checkpoints of a verify (no-replay rollback). Slot r holds the state after verify
/// row r (r < m - 1) of every GDN layer (f32 state, f32 conv; bf16 state / conv only for layers the fallback path
/// captured), plus the PLE conv state. After a reject with n accepted drafts, [`Self::restore`] makes slot n the
/// live state: the f32 GDN state by a handle swap with `home` tracking (a copy for conv / bf16 / PLE), so no trunk
/// pass runs. Every swap is undone by [`Self::home_back`] (every exit). FA K/V, the indexer pool and the head KV
/// are positional: both arms leave identical pools. Precedent: `Qwen4MoeRowSnaps`.
#[derive(Default)]
pub struct Qwen4ExpRowCkpt {
    lens_state: Vec<usize>,
    lens_conv: Vec<usize>,
    lens_state_bf16: Vec<usize>,
    lens_conv_bf16: Vec<usize>,
    ple_len: usize,
    bf16_on: bool,
    // Owning arenas, one per kind and slot (H1: <= 5 allocations per slot).
    gdn_arena: Vec<DeviceBuffer<f32>>,
    conv_arena: Vec<DeviceBuffer<f32>>,
    ple_arena: Vec<DeviceBuffer<f32>>,
    gdn_bf16_arena: Vec<DeviceBuffer<u16>>,
    conv_bf16_arena: Vec<DeviceBuffer<u16>>,
    // Non-owning per-layer views, `[slot][gdn layer]`.
    gdn: Vec<Vec<DeviceBuffer<f32>>>,
    conv: Vec<Vec<DeviceBuffer<f32>>>,
    gdn_bf16: Vec<Vec<DeviceBuffer<u16>>>,
    conv_bf16: Vec<Vec<DeviceBuffer<u16>>>,
    /// `[slot][layer]`: the bf16 copies of that slot / layer were captured by the last verify.
    bf16_flag: Vec<Vec<bool>>,
    /// `gc.gdn_states[i]` device addresses before the first swap since the last `home_back` (empty = no swap).
    home: Vec<usize>,
    gc_ple_history: Vec<u32>,
    sess_ple_history: Vec<u32>,
    pre_pos: usize,
}

static HOME_LOST_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Qwen4ExpRowCkpt {
    pub fn new() -> Self {
        Self::default()
    }

    /// Slots allocated.
    pub fn slots(&self) -> usize {
        self.gdn_arena.len()
    }

    /// Device bytes held by the owning arenas.
    pub fn bytes(&self) -> u64 {
        let f = std::mem::size_of::<f32>() as u64;
        let h = std::mem::size_of::<u16>() as u64;
        let sum = |v: &[DeviceBuffer<f32>]| v.iter().map(|b| b.len() as u64 * f).sum::<u64>();
        let sum16 = |v: &[DeviceBuffer<u16>]| v.iter().map(|b| b.len() as u64 * h).sum::<u64>();
        sum(&self.gdn_arena) + sum(&self.conv_arena) + sum(&self.ple_arena) + sum16(&self.gdn_bf16_arena)
            + sum16(&self.conv_bf16_arena)
    }

    /// A swap is outstanding (some `gc.gdn_states[i]` is a slot view).
    pub fn home_pending(&self) -> bool {
        !self.home.is_empty()
    }

    /// Test hook: pretend a swap is outstanding.
    #[cfg(test)]
    pub(crate) fn test_set_home(&mut self, h: Vec<usize>) {
        self.home = h;
    }

    /// Drop every slot view and arena (views own nothing; `ensure` rebuilds the arenas).
    pub fn reset(&mut self) {
        crate::eprint_line("[q4e_mtp] ckpt reset reason=home-not-empty");
        *self = Self::default();
    }

    /// True when a slot view aliases a live `gc.gdn_states` / conv handle (never, by construction).
    pub(crate) fn aliases_gc(&self, gc: &GpuSessionCache) -> bool {
        let live: Vec<usize> =
            gc.gdn_states.iter().chain(&gc.gdn_conv_states).map(|b| b.as_ptr() as usize).collect();
        self.gdn.iter().flatten().chain(self.conv.iter().flatten()).any(|b| live.contains(&(b.as_ptr() as usize)))
    }

    /// Allocate (or grow to) `slots` slots shaped like `gc`'s state; never shrinks. Each slot: one arena per kind.
    pub fn ensure(&mut self, gpu: &GpuDevice, gc: &GpuSessionCache, slots: usize) -> Result<()> {
        anyhow::ensure!((1..VERIFY_M_MAX).contains(&slots), "qwen4exp ckpt: {slots} slots not in 1..{VERIFY_M_MAX}");
        let Some(ple) = gc.ple_conv_state.as_ref() else {
            bail!("qwen4exp ckpt: GpuSessionCache has no ple_conv_state");
        };
        let lens = |v: &[DeviceBuffer<f32>]| v.iter().map(|b| b.len()).collect::<Vec<_>>();
        let lens16 = |v: &[DeviceBuffer<u16>]| v.iter().map(|b| b.len()).collect::<Vec<_>>();
        if self.gdn_arena.is_empty() {
            self.lens_state = lens(&gc.gdn_states);
            self.lens_conv = lens(&gc.gdn_conv_states);
            self.lens_state_bf16 = lens16(&gc.gdn_states_bf16);
            self.lens_conv_bf16 = lens16(&gc.gdn_conv_states_bf16);
            self.ple_len = ple.len();
        } else {
            anyhow::ensure!(
                self.lens_state == lens(&gc.gdn_states) && self.lens_conv == lens(&gc.gdn_conv_states)
                    && self.lens_state_bf16 == lens16(&gc.gdn_states_bf16)
                    && self.lens_conv_bf16 == lens16(&gc.gdn_conv_states_bf16) && self.ple_len == ple.len(),
                "qwen4exp ckpt: the session cache shape changed after the first ensure"
            );
        }
        while self.gdn_arena.len() < slots {
            self.add_slot(gpu)?;
        }
        Ok(())
    }

    fn add_slot(&mut self, gpu: &GpuDevice) -> Result<()> {
        let (ns, nc) = (self.lens_state.iter().sum::<usize>().max(1), self.lens_conv.iter().sum::<usize>().max(1));
        let ga = gpu.alloc::<f32>(ns)?;
        let ca = gpu.alloc::<f32>(nc)?;
        let pa = gpu.alloc::<f32>(self.ple_len.max(1))?;
        self.gdn.push(arena_views(&ga, &self.lens_state));
        self.conv.push(arena_views(&ca, &self.lens_conv));
        self.gdn_arena.push(ga);
        self.conv_arena.push(ca);
        self.ple_arena.push(pa);
        self.bf16_flag.push(vec![false; self.lens_state.len()]);
        if self.bf16_on {
            self.add_slot_bf16(gpu)?;
        }
        Ok(())
    }

    fn add_slot_bf16(&mut self, gpu: &GpuDevice) -> Result<()> {
        let ga = gpu.alloc::<u16>(self.lens_state_bf16.iter().sum::<usize>().max(1))?;
        let ca = gpu.alloc::<u16>(self.lens_conv_bf16.iter().sum::<usize>().max(1))?;
        self.gdn_bf16.push(arena_views(&ga, &self.lens_state_bf16));
        self.conv_bf16.push(arena_views(&ca, &self.lens_conv_bf16));
        self.gdn_bf16_arena.push(ga);
        self.conv_bf16_arena.push(ca);
        Ok(())
    }

    /// RT-93: the bf16 arenas exist only after the first fallback capture that has bf16 shadows.
    fn ensure_bf16(&mut self, gpu: &GpuDevice) -> Result<()> {
        if self.bf16_on {
            return Ok(());
        }
        self.bf16_on = true;
        while self.gdn_bf16_arena.len() < self.gdn_arena.len() {
            self.add_slot_bf16(gpu)?;
        }
        Ok(())
    }

    /// Before the verify that may be rolled back: sync the two PLE histories (RT-92), then take the host copies of
    /// both histories and `session.pos`.
    pub fn begin(&mut self, gc: &GpuSessionCache, session: &mut Session) {
        ple_history_sync(&gc.ple_history, &mut session.ple_history);
        self.gc_ple_history.clear();
        self.gc_ple_history.extend_from_slice(&gc.ple_history);
        self.sess_ple_history.clear();
        self.sess_ple_history.extend_from_slice(&session.ple_history);
        self.pre_pos = session.pos;
    }

    /// `session.pos` taken by [`Self::begin`].
    pub fn pre_pos(&self) -> usize {
        self.pre_pos
    }

    /// F1 (gdn_q4e_core): the f32 (state, conv) slot buffers of slots `0..n` for layer `gdn_idx`, written by the
    /// fused core directly (the `capture_gdn(.., with_bf16 = false)` contract: same buffers, f32 only).
    pub(crate) fn gdn_slot_ptrs(&mut self, n: usize, gdn_idx: usize, buf: &ScratchBuffers) -> Result<Vec<(*mut f32, *mut f32)>> {
        (0..n)
            .map(|slot| {
                anyhow::ensure!(
                    slot < self.gdn.len() && gdn_idx < self.lens_state.len(),
                    "qwen4exp ckpt slots: slot {slot} layer {gdn_idx} outside {} slots x {} layers", self.gdn.len(), self.lens_state.len()
                );
                let (ds, dc) = (&self.gdn[slot][gdn_idx], &self.conv[slot][gdn_idx]);
                anyhow::ensure!(
                    ds.len() == buf.gdn_state.len() && dc.len() == buf.conv_state_gpu.len(),
                    "qwen4exp ckpt slots: layer {gdn_idx} len {}/{} != {}/{}", ds.len(), dc.len(), buf.gdn_state.len(), buf.conv_state_gpu.len()
                );
                self.bf16_flag[slot][gdn_idx] = false;
                Ok((ds.as_mut_ptr(), dc.as_mut_ptr()))
            })
            .collect()
    }

    /// Slot `slot` <- the layer state currently swapped into `buf` (after verify row `slot`). The conv handle
    /// ping-pongs every row, so it is read now. `with_bf16`: also the bf16 shadows (fallback path only).
    pub(crate) fn capture_gdn(
        &mut self,
        gpu: &GpuDevice,
        gc: &GpuSessionCache,
        slot: usize,
        gdn_idx: usize,
        buf: &ScratchBuffers,
        with_bf16: bool,
    ) -> Result<()> {
        anyhow::ensure!(
            slot < self.gdn.len() && gdn_idx < self.lens_state.len(),
            "qwen4exp ckpt capture: slot {slot} layer {gdn_idx} outside {} slots x {} layers", self.gdn.len(), self.lens_state.len()
        );
        let bf = with_bf16
            && !self.lens_state_bf16.is_empty()
            && buf.gdn_state_bf16.is_some()
            && buf.conv_state_gpu_bf16.is_some();
        if bf {
            self.ensure_bf16(gpu)?;
        }
        let (ds, dc) = (&self.gdn[slot][gdn_idx], &self.conv[slot][gdn_idx]);
        anyhow::ensure!(
            ds.len() == buf.gdn_state.len() && dc.len() == buf.conv_state_gpu.len(),
            "qwen4exp ckpt capture: layer {gdn_idx} len {}/{} != {}/{}", ds.len(), dc.len(), buf.gdn_state.len(), buf.conv_state_gpu.len()
        );
        debug_assert!(
            gc.gdn_states.iter().chain(&gc.gdn_conv_states).all(|b| b.as_ptr() != ds.as_ptr() && b.as_ptr() != dc.as_ptr()),
            "qwen4exp ckpt capture: a slot handle equals a live gc handle"
        );
        d2d_q("ckpt gdn", ds.as_mut_ptr(), buf.gdn_state.as_ptr(), ds.len())?;
        d2d_q("ckpt conv", dc.as_mut_ptr(), buf.conv_state_gpu.as_ptr(), dc.len())?;
        if bf {
            let (sb, cb) = (buf.gdn_state_bf16.as_ref().expect("checked"), buf.conv_state_gpu_bf16.as_ref().expect("checked"));
            let (ds16, dc16) = (&self.gdn_bf16[slot][gdn_idx], &self.conv_bf16[slot][gdn_idx]);
            anyhow::ensure!(ds16.len() == sb.len() && dc16.len() == cb.len(), "qwen4exp ckpt capture: bf16 layer {gdn_idx} len differs");
            d2d_q_u16("ckpt gdn bf16", ds16.as_mut_ptr(), sb.as_ptr(), ds16.len())?;
            d2d_q_u16("ckpt conv bf16", dc16.as_mut_ptr(), cb.as_ptr(), dc16.len())?;
        }
        self.bf16_flag[slot][gdn_idx] = bf;
        Ok(())
    }

    /// Slot `slot` <- the PLE conv state `live` (after verify row `slot`).
    pub(crate) fn capture_ple(&self, slot: usize, live: &DeviceBuffer<f32>) -> Result<()> {
        let dst = self.ple_arena.get(slot).ok_or_else(|| anyhow::anyhow!("qwen4exp ckpt: no PLE slot {slot}"))?;
        anyhow::ensure!(live.len() == self.ple_len && dst.len() >= live.len(), "qwen4exp ckpt: ple len {} != {}", live.len(), self.ple_len);
        d2d_q("ckpt ple", dst.as_mut_ptr(), live.as_ptr(), live.len())
    }

    /// Make slot `slot` (the state after verify row `slot`, i.e. `slot + 1` kept rows `ids[..=slot]`) the live
    /// state: f32 GDN state by a handle swap (recorded in `home`), conv / bf16 / PLE conv by device copy into the
    /// handles `gc` holds now, both PLE histories rebuilt from the host copies of [`Self::begin`], then
    /// `session.pos = pre_pos + slot + 1`.
    pub fn restore(&mut self, slot: usize, ids: &[u32], gc: &mut GpuSessionCache, session: &mut Session) -> Result<()> {
        anyhow::ensure!(slot < self.gdn.len() && slot < ids.len(), "qwen4exp ckpt restore: slot {slot} of {} (ids {})", self.gdn.len(), ids.len());
        anyhow::ensure!(
            gc.gdn_states.len() == self.lens_state.len() && gc.gdn_conv_states.len() == self.lens_conv.len(),
            "qwen4exp ckpt restore: into a cache of a different shape"
        );
        for (d, l) in gc.gdn_states.iter().zip(&self.lens_state) {
            anyhow::ensure!(d.len() == *l, "qwen4exp ckpt restore: gdn len {} != {l}", d.len());
        }
        if self.home.is_empty() {
            self.home = gc.gdn_states.iter().map(|b| b.as_ptr() as usize).collect();
        }
        for (d, s) in gc.gdn_states.iter_mut().zip(self.gdn[slot].iter_mut()) {
            std::mem::swap(d, s);
        }
        for (d, s) in gc.gdn_conv_states.iter().zip(&self.conv[slot]) {
            d2d_buf_q("ckpt conv restore", d, s)?;
        }
        if self.bf16_on && !gc.gdn_states_bf16.is_empty() {
            for i in 0..gc.gdn_states_bf16.len().min(self.bf16_flag[slot].len()) {
                if self.bf16_flag[slot][i] {
                    d2d_buf_q("ckpt gdn bf16 restore", &gc.gdn_states_bf16[i], &self.gdn_bf16[slot][i])?;
                    d2d_buf_q("ckpt conv bf16 restore", &gc.gdn_conv_states_bf16[i], &self.conv_bf16[slot][i])?;
                }
            }
        }
        if let Some(d) = gc.ple_conv_state.as_ref() {
            anyhow::ensure!(d.len() == self.ple_len, "qwen4exp ckpt restore: ple len {} != {}", d.len(), self.ple_len);
            check_rc("ckpt ple restore", unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    d.as_mut_ptr() as *mut u8, self.ple_arena[slot].as_ptr() as *const u8, (d.len() * std::mem::size_of::<f32>()) as i64,
                )
            })?;
        }
        gc.ple_history.clear();
        gc.ple_history.extend_from_slice(&self.gc_ple_history);
        session.ple_history.clear();
        session.ple_history.extend_from_slice(&self.sess_ple_history);
        for &t in &ids[..=slot] {
            ple_hist_push(session, &mut gc.ple_history, t);
        }
        session.pos = self.pre_pos + slot + 1;
        #[cfg(test)]
        CKPT_RESTORES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Undo every swap of [`Self::restore`]: phase 1 (host only, cannot fail) swaps each home handle back into
    /// `gc` and clears `home`; phase 2 queues the content copies slot -> `gc.gdn_states[i]` and returns the first
    /// error. After phase 1 no slot aliases `gc`, whatever phase 2 returns. No-op with `home` empty.
    pub fn home_back(&mut self, gc: &mut GpuSessionCache) -> Result<()> {
        if self.home.is_empty() {
            return Ok(());
        }
        let home = std::mem::take(&mut self.home);
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut lost = 0usize;
        for (i, &h) in home.iter().enumerate() {
            let Some(d) = gc.gdn_states.get_mut(i) else {
                lost += 1;
                continue;
            };
            if d.as_ptr() as usize == h {
                continue;
            }
            match (0..self.gdn.len()).find(|&t| self.gdn[t].get(i).is_some_and(|b| b.as_ptr() as usize == h)) {
                Some(t) => {
                    std::mem::swap(d, &mut self.gdn[t][i]);
                    pairs.push((i, t));
                }
                None => lost += 1,
            }
        }
        if lost > 0 && !HOME_LOST_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::eprint_line(&format!("[q4e_mtp] ckpt home_back: {lost} layer(s) lost their home buffer"));
        }
        let mut first: Result<()> = Ok(());
        for (i, t) in pairs {
            let r = d2d_buf_q("ckpt home_back", &gc.gdn_states[i], &self.gdn[t][i]);
            if first.is_ok() {
                first = r;
            }
        }
        first
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::arch::qwen4exp_kv::{KPOOL, TOP_K};
    use crate::model::bf16_act;
    use crate::model::forward::qwen4exp::decode_step_qwen4exp;
    use crate::model::forward::qwen4exp_prefill::prefill_qwen4exp;
    use crate::model::forward::qwen4exp_rows::tests::{d2h_bits, fresh, load_trunk, ndiff, prompt, rand_f32, up};
    use crate::model::forward_result::DecodeOpts;

    pub(crate) fn argmax(l: &[f32]) -> u32 {
        let mut b = 0usize;
        for (i, &v) in l.iter().enumerate() {
            if v > l[b] {
                b = i;
            }
        }
        b as u32
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    pub(crate) fn decode_logits(w: &ModelWeights, gpu: &GpuDevice, s: &mut Session, gc: &mut GpuSessionCache, tok: u32) -> Vec<f32> {
        decode_step_qwen4exp(w, tok, s, gpu, Some(gc), DecodeOpts::default()).expect("decode").logits
    }

    /// The decode scratch `res` after the last decode step (the residual rows after the head COMBINE).
    fn dec_res_bits(gc: &GpuSessionCache, n: usize) -> Vec<u32> {
        let s = gc.scratch.as_ref().and_then(|b| b.qwen4exp_dec.as_ref()).expect("decode scratch");
        d2h_bits(s.res.as_ptr(), n)
    }

    /// RT-44 poison: `buf.positions` holds a position no verify row has.
    fn poison_positions(w: &ModelWeights, gpu: &GpuDevice, gc: &mut GpuSessionCache, p: usize) {
        let buf = gc.scratch.take().unwrap_or_else(|| ScratchBuffers::alloc_soa(gpu, 1, 1, w).expect("scratch"));
        buf.positions.copy_from_host(&[(p + 1000) as i32; 3]).unwrap();
        gc.scratch = Some(buf);
    }

    fn prefilled(
        w: &ModelWeights, gpu: &GpuDevice, p: usize, max_ctx: usize,
    ) -> (Session, GpuSessionCache, Vec<f32>) {
        let (mut session, mut gc) = fresh(w, gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let r = prefill_qwen4exp(w, &prompt(p), &mut session, gpu, Some(&mut gc), 0).expect("prefill");
        (session, gc, r.logits)
    }

    /// WP-S1q26m U2 (REPORT): verify device time with the host submit hidden behind a device blocker vs the plain
    /// verify wall time, m = 3, accept path (drafts = AR tokens). Needs `LAIATH_TRACE_KERNELS=1` to count the
    /// blocking copies/syncs inside one verify (`drains`, read from the JSONL trace; the trace is read once per
    /// process so the timing runs with it on: `trace=on`, which only adds host work). `hidden=full` only when
    /// drains == 0. dev = T(blocker + verify) - T_b; wall = T(verify alone); host timing around submit ... sync.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn verify_device_vs_wall() {
        use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
        use laiath_kernels::gpu::laiath_gpu_sync;
        use std::time::Instant;

        const BN: usize = 10240;
        const M3: usize = 3;
        let Some((gpu, weights)) = load_trunk() else { return };
        let sync = || assert_eq!(unsafe { laiath_gpu_sync() }, 0, "sync");
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        // Blocker: heavy matvec repeated until one blocker lasts >= 60 ms (well above the ~15 ms verify submit).
        let bw = gpu.alloc::<u16>(BN * BN).unwrap();
        bw.copy_from_host(&vec![0u16; BN * BN]).unwrap();
        let bx = gpu.alloc::<f32>(BN).unwrap();
        bx.copy_from_host(&vec![0f32; BN]).unwrap();
        let by = gpu.alloc::<f32>(BN).unwrap();
        let blocker = |reps: usize| {
            for _ in 0..reps {
                let rc = unsafe {
                    laiath_bf16w_matvec_f32io_m(bw.as_ptr(), bx.as_ptr(), by.as_ptr() as *mut f32, 1, BN as i32, BN as i32)
                };
                assert_eq!(rc, 0, "blocker rc");
            }
        };
        blocker(20);
        sync();
        let t = Instant::now();
        blocker(20);
        sync();
        let per = (t.elapsed().as_secs_f64() * 1e3 / 20.0).max(1e-3);
        let reps = ((60.0 * 1.25 / per).ceil() as usize).max(20);

        let mut vs = Qwen4ExpVerifyScratch::new(&gpu, &weights).unwrap();
        let ctx = 2100usize;
        let p = (ctx / KPOOL) * KPOOL + KPOOL - 2;
        let (mut session, mut gc, pl) = prefilled(&weights, &gpu, p, p + 16);
        let mut snap = Qwen4ExpSnapshot::new();
        snap.ensure(&gpu, &gc).unwrap();
        snap.take(&mut gc, &session).unwrap();
        let mut c = vec![argmax(&pl)];
        for j in 0..(M3 - 1) {
            let l = decode_logits(&weights, &gpu, &mut session, &mut gc, c[j]);
            c.push(argmax(&l));
        }
        let ids = c[..M3].to_vec();

        macro_rules! prep {
            () => {{
                snap.restore(&mut gc, &mut session).unwrap();
                sync();
            }};
        }
        macro_rules! verify {
            () => {{
                let (vo, _) = verify_qwen4exp_ex(
                    &weights, &ids, &mut session, &gpu, &mut gc, &mut vs, false, false, 0, 0, None, None,
                )
                .expect("verify");
                assert_eq!(vo.argmax.len(), M3);
                assert_eq!(session.pos, p + M3);
            }};
        }

        // Warm-up (lazy allocations, kernel JIT).
        prep!();
        verify!();
        sync();

        // Trace pass: count the blocking copies/syncs inside one verify.
        let trace_on = laiath_kernels::trace::enabled();
        let mut drains: Option<usize> = None;
        if trace_on {
            let path = laiath_diag::diag_env!("LAIATH_TRACE_FILE").unwrap_or_else(|_| "kernel-trace.jsonl".to_string());
            prep!();
            laiath_kernels::trace::flush();
            let off = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) as usize;
            verify!();
            sync();
            laiath_kernels::trace::flush();
            let all = std::fs::read(&path).unwrap_or_default();
            let tail = String::from_utf8_lossy(&all[off.min(all.len())..]).to_string();
            let blocking = [
                "laiath_gpu_memcpy_d2h", "laiath_gpu_memcpy_d2h_copy_queue", "laiath_gpu_memcpy_h2d",
                "laiath_gpu_sync", "laiath_gpu_sync_all",
            ];
            let mut total = 0usize;
            for name in blocking {
                let k = tail.matches(&format!(r#""name":"{name}""#)).count();
                if k > 0 {
                    println!("VERIFY-DRAIN site={name} n={k}");
                    total += k;
                }
            }
            drains = Some(total);
        }

        // Timing pass: T_b alone, T(verify alone) = wall, T(blocker + verify); warm-up + median of 5 each.
        let mut t_b = Vec::new();
        let mut wall = Vec::new();
        let mut bv = Vec::new();
        for i in 0..6 {
            sync();
            let t = Instant::now();
            blocker(reps);
            sync();
            let tb = t.elapsed().as_secs_f64() * 1e3;
            prep!();
            let t = Instant::now();
            verify!();
            sync();
            let w = t.elapsed().as_secs_f64() * 1e3;
            prep!();
            let t = Instant::now();
            blocker(reps);
            verify!();
            sync();
            let d = t.elapsed().as_secs_f64() * 1e3;
            if i > 0 {
                t_b.push(tb);
                wall.push(w);
                bv.push(d);
            }
        }
        let (t_b, wall_ms, t_bv) = (median(t_b), median(wall), median(bv));
        let dev_ms = t_bv - t_b;
        let (dr, hid) = match drains {
            Some(n) => (n.to_string(), if n == 0 { "full" } else { "partial" }),
            None => ("n/a".to_string(), "partial"),
        };
        let tr = if trace_on { " trace=on" } else { "" };
        println!(
            "VERIFY-SPLIT m=3 wall_ms={wall_ms:.3} dev_ms={dev_ms:.3} submit_hidden_ms={:.3} drains={dr} hidden={hid} blocker_ms={t_b:.2}{tr}",
            wall_ms - dev_ms
        );
        println!("RAN verify_split");
    }


    /// WP-S1q14 U1 (H5): the batched argmax pair (`argmax_rows`: masked launch over m rows, unmasked launch over
    /// e <= m rows, one readback) equals the per-row `laiath_argmax_f32` of the old loop: tokens and EOS bits, on
    /// random rows, a row with a tie at the max (lower index wins), a row whose max is `eos`. A NaN row is
    /// compared and printed (`NAN-SAME`), not asserted. Loads no model.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn argmax_batch_equals_per_row() {
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                println!("SKIP: no gpu ({e:?})");
                return;
            }
        };
        let vocab = 248_320usize;
        let eos = 7u32;
        let logits = gpu.alloc::<f32>(VERIFY_M_MAX * vocab).unwrap();
        let am = gpu.alloc::<i32>(2 * VERIFY_M_MAX).unwrap();
        let one = gpu.alloc::<i32>(1).unwrap();
        // The old per-row loop: one launch and one readback per call.
        let per_row = |r: usize, mask: i32| -> u32 {
            let rc = unsafe {
                elementwise::laiath_argmax_f32(logits.as_ptr().add(r * vocab), vocab as i32, eos as i32, mask, one.as_mut_ptr())
            };
            assert_eq!(rc, 0, "per-row argmax rc");
            let mut a = [0i32; 1];
            one.copy_to_host(&mut a).unwrap();
            a[0] as u32
        };
        let (mut cases, mut mask_effect, mut eos_row0_unmasked) = (0usize, 0usize, 0usize);
        for m in 1..=VERIFY_M_MAX {
            for e in 0..=m {
                for variant in 0..2usize {
                    let mut h = rand_f32(m * vocab, 1.0, 0x1000 + (m * 16 + e * 2 + variant) as u64);
                    if variant == 0 {
                        // row 0: a tie at the maximum (lower index must win); last row's maximum is `eos`.
                        h[100] = 10.0;
                        h[5000] = 10.0;
                        if m > 1 {
                            h[(m - 1) * vocab + eos as usize] = 20.0;
                        }
                    } else {
                        // row 0's maximum is `eos`; row 1 (if any) carries a tie.
                        h[eos as usize] = 20.0;
                        if m > 1 {
                            h[vocab + 9000] = 11.0;
                            h[vocab + 9001] = 11.0;
                        }
                    }
                    logits.copy_from_host(&h).unwrap();
                    let (tok, bits_eos) = argmax_rows(logits.as_ptr(), vocab, eos, m, e, &am).expect("argmax_rows");
                    let (mut want_tok, mut want_bits) = (Vec::new(), 0u32);
                    for r in 0..m {
                        if r < e {
                            if per_row(r, 0) == eos {
                                want_bits |= 1u32 << r;
                            }
                            want_tok.push(per_row(r, 1));
                        } else {
                            want_tok.push(per_row(r, 0));
                        }
                    }
                    assert_eq!(tok, want_tok, "m={m} e={e} variant={variant}: tokens differ");
                    assert_eq!(bits_eos, want_bits, "m={m} e={e} variant={variant}: eos bits differ");
                    if variant == 0 {
                        assert_eq!(tok[0], 100, "m={m} e={e}: tie did not resolve to the lower index");
                    }
                    if variant == 1 {
                        if e >= 1 {
                            // Positive control: the mask is observed (row 0 masked != its unmasked `eos`).
                            assert_ne!(tok[0], eos, "m={m} e={e}: masked row 0 still returned eos");
                            assert_eq!(bits_eos & 1, 1, "m={m} e={e}: row 0 eos bit not set");
                            mask_effect += 1;
                        } else {
                            assert_eq!(tok[0], eos, "m={m} e=0: unmasked row 0 must return eos");
                            eos_row0_unmasked += 1;
                        }
                    }
                    cases += 1;
                }
            }
        }
        assert!(mask_effect > 0 && eos_row0_unmasked > 0, "control: the eos cases never ran");
        // NaN row (no real logits row holds NaN): compared and printed, not asserted.
        logits.copy_from_host(&vec![f32::NAN; vocab]).unwrap();
        let (nan_tok, _) = argmax_rows(logits.as_ptr(), vocab, eos, 1, 0, &am).expect("nan batch");
        let nan_ref = per_row(0, 0);
        println!("NAN-SAME={} (batch={} per_row={})", (nan_tok[0] == nan_ref) as u8, nan_tok[0], nan_ref);
        println!("RAN q4e_argmax_batch cases={cases}");
    }

    /// U1: M = 0, M = 6 and a context overflow are Err (no state touched); `pos += M` on Ok.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn verify_bounds() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let p = 300usize;
        let (mut session, mut gc, logits) = prefilled(&weights, &gpu, p, p + 3);
        let mut vs = Qwen4ExpVerifyScratch::new(&gpu, &weights).unwrap();
        let t0 = argmax(&logits);
        for (name, ids) in [("m0", vec![]), ("m6", vec![t0; 6]), ("overflow", vec![t0; 4])] {
            let r = verify_qwen4exp(&weights, &ids, &mut session, &gpu, &mut gc, &mut vs, false, 0, 0, None);
            assert!(r.is_err(), "{name}: expected Err");
            assert_eq!(session.pos, p, "{name}: pos moved on Err");
        }
        let (out, eos_top) =
            verify_qwen4exp(&weights, &[t0; 3], &mut session, &gpu, &mut gc, &mut vs, true, 0, 0, None).expect("m3 fits exactly");
        assert_eq!(session.pos, p + 3, "pos += M on Ok");
        assert_eq!(out.argmax.len(), 3);
        assert_eq!(out.hc_rows.as_ref().map(|h| h.len()), Some(3 * 4 * weights.hidden_size));
        assert_eq!(eos_top, 0);
        let r = verify_qwen4exp(&weights, &[t0; 1], &mut session, &gpu, &mut gc, &mut vs, false, 0, 0, None);
        assert!(r.is_err(), "pos + 1 > max_context must be Err");
        println!("RAN q4e_verify_bounds");
    }

    /// WP-S1q26e U1 (DA-79 [invariant], case V24): the device IQ4_XS gather equals the CPU `embed_lookup` rows,
    /// bitwise, for (a) every one of the vocab rows and (b) 64 special ids + 4096 consecutive prompt ids at each of
    /// the five embedding sites' own buffers (trunk prefill pass, head fill tile, verify, head Draft chunk, AR decode).
    /// This proves ROW EQUALITY only; "every site calls the gather" is the WP's grep acceptance (RT-298).
    /// Positive control: the same compare against rows of the neighbouring id must differ, and one flipped bit in a
    /// CPU row must be counted.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn embed_sites_equal_cpu() {
        use crate::model::forward::qwen4exp::Qwen4ExpDecodeScratch;
        use crate::model::forward::qwen4exp_mtp::Qwen4ExpMtpKv;
        use crate::model::forward::qwen4exp_prefill::Qwen4ExpPrefillScratch;
        let Some((gpu, weights)) = load_trunk() else { return };
        let (hidden, vocab) = (weights.hidden_size, weights.vocab_size);
        let cpu = |ids: &[u32]| -> Vec<u32> {
            let v = crate::model::utils::embed_lookup(&weights.token_embd_cpu, DTYPE_IQ4_XS, ids, hidden).unwrap();
            bits(&v)
        };

        // (a) all vocab rows through the gather entry, 16384 rows per call.
        const CHUNK: usize = 16384;
        let ids_dev = gpu.alloc::<i32>(CHUNK).unwrap();
        let dst = gpu.alloc::<f32>(CHUNK * hidden).unwrap();
        let mut staged = false;
        let mut nd_all = 0usize;
        let mut t0 = 0usize;
        while t0 < vocab {
            let ids: Vec<u32> = (t0..(t0 + CHUNK).min(vocab)).map(|i| i as u32).collect();
            embed_gather_rows(&weights, &ids, &ids_dev, None, &mut staged, dst.as_mut_ptr()).unwrap();
            let got = d2h_bits(dst.as_ptr(), ids.len() * hidden);
            nd_all += ndiff(&got, &cpu(&ids));
            t0 += ids.len();
        }
        assert_eq!(nd_all, 0, "(a) gather rows != CPU embed_lookup rows");
        // An id outside [0, vocab) is an Err naming the id (host check, nothing queued).
        let e = embed_gather_rows(&weights, &[vocab as u32], &ids_dev, None, &mut staged, dst.as_mut_ptr()).unwrap_err();
        assert!(e.to_string().contains(&vocab.to_string()), "Err must name the id: {e}");

        // (b) the five sites' own buffers.
        const EOS: u32 = 248044;
        let mut all: Vec<u32> = vec![0, 1, 2, vocab as u32 - 1, vocab as u32 - 2, EOS, EOS - 1, EOS + 1];
        let mut x = 0x9E37u32;
        while all.len() < 64 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            all.push(x % vocab as u32);
        }
        all.extend(crate::model::forward::qwen4exp_rows::tests::prompt(4096));

        let mut pf: Option<Qwen4ExpPrefillScratch> = None;
        Qwen4ExpPrefillScratch::ensure(&mut pf, &gpu, hidden, 64, 4, 64, false).unwrap();
        let pf = pf.unwrap();
        let vs = Qwen4ExpVerifyScratch::new(&gpu, &weights).unwrap();
        let mut dec: Option<Qwen4ExpDecodeScratch> = None;
        Qwen4ExpDecodeScratch::ensure(&mut dec, &gpu, hidden).unwrap();
        let dec = dec.unwrap();
        let kv = Qwen4ExpMtpKv::alloc(&gpu, &weights, 512, KPOOL, Qwen4ExpMtpKv::head_blocks(0, 512, KPOOL)).unwrap();

        // (site, rows per call, ids device copy, pinned stage, destination, width of the destination in rows)
        let sites: [(&str, usize, &DeviceBuffer<i32>, Option<&HostBuffer>, *mut f32); 6] = [
            ("S1 trunk prefill pass", 64, &pf.ids_dev, None, pf.block_out.as_mut_ptr()),
            ("S2 head fill tile", 64, &pf.ids_dev, None, pf.block_out.as_mut_ptr()),
            ("S3 verify", VERIFY_M_MAX, &vs.ids_dev, Some(&vs.ids_stage), vs.rows.block_out.as_mut_ptr()),
            ("S4 head Draft chunk (async ids)", 8, &kv.ids_dev, Some(&kv.ids_stage), kv.e_raw.as_mut_ptr()),
            ("S4 head KvOnly chunk (blocking ids)", 8, &kv.ids_dev, None, kv.e_raw.as_mut_ptr()),
            ("S5 AR decode", 1, &dec.ids_dev, None, dec.block_out.as_mut_ptr()),
        ];
        let mut nd_sites = 0usize;
        let mut rows_checked = 0usize;
        for (name, per, idd, stage, dstp) in sites {
            let mut s = false;
            for ch in all.chunks(per) {
                embed_gather_rows(&weights, ch, idd, stage, &mut s, dstp).unwrap();
                let got = d2h_bits(dstp as *const f32, ch.len() * hidden);
                let want = cpu(ch);
                let nd = ndiff(&got, &want);
                if nd != 0 {
                    eprintln!("{name}: {nd} differing words for ids {:?}", &ch[..ch.len().min(4)]);
                }
                nd_sites += nd;
                rows_checked += ch.len();
                // positive control: the neighbouring id's rows are not these rows; a flipped bit is counted.
                if ch.len() == 1 && ch[0] % 512 == 0 {
                    let nb = cpu(&[(ch[0] + 1) % vocab as u32]);
                    assert!(ndiff(&got, &nb) > 0, "{name}: control: neighbour row compares equal");
                    let mut flipped = want.clone();
                    flipped[0] ^= 1;
                    assert_eq!(ndiff(&got, &flipped), 1, "{name}: control: flipped bit not counted");
                }
            }
        }
        assert_eq!(nd_sites, 0, "(b) a site's rows != CPU embed_lookup rows");
        assert_eq!(rows_checked, 6 * all.len());
        println!("RAN embed_sites rows={vocab} sites=5 ndiff={}", nd_all + nd_sites);
    }

    /// U2: every verify row == a decode step from the same state, bitwise (logits and hc rows), plus the next
    /// decode token from each end state (RT-22, RT-36; `buf.positions` poisoned, RT-44).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn verify_rows_bitwise_equal_decode() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let (hidden, vocab) = (weights.hidden_size, weights.vocab_size);
        let wide = 4 * hidden;
        let mut vs = Qwen4ExpVerifyScratch::new(&gpu, &weights).unwrap();
        let hc_dev = gpu.alloc::<f32>(VERIFY_M_MAX * wide).unwrap();
        for (ctx, want_sparse) in [(300usize, false), (2100usize, true)] {
            let p = (ctx / KPOOL) * KPOOL + KPOOL - 2; // rows P..P+m straddle a KPOOL group boundary
            let max_ctx = p + 16;
            let (mut session, mut gc, pl) = prefilled(&weights, &gpu, p, max_ctx);
            let mut snap = Qwen4ExpSnapshot::new();
            snap.ensure(&gpu, &gc).unwrap();
            snap.take(&mut gc, &session).unwrap();
            // AR chain c0..c5: the ids a draft would carry when every draft is right.
            let mut c = vec![argmax(&pl)];
            for j in 0..5 {
                let l = decode_logits(&weights, &gpu, &mut session, &mut gc, c[j]);
                c.push(argmax(&l));
            }
            let (mut rows, mut nd_total) = (0usize, 0usize);
            let mut sparse = false;
            for m in 2..=5usize {
                snap.restore(&mut gc, &mut session).unwrap();
                poison_positions(&weights, &gpu, &mut gc, p);
                // U6 (FIX9): the 12 FA layers of one verify share `(pos0, m)`, so the m-row positions ring is
                // written once per verify call (this call's key differs from the previous call's: m or p changed).
                let w0 = crate::model::forward::qwen4exp_attn::POS_RING_WRITES.load(std::sync::atomic::Ordering::SeqCst);
                let (vo, _) =
                    verify_qwen4exp_ex(&weights, &c[..m], &mut session, &gpu, &mut gc, &mut vs, true, true, 0, 0, None, None).expect("verify");
                assert_eq!(session.pos, p + m);
                let wn = crate::model::forward::qwen4exp_attn::POS_RING_WRITES.load(std::sync::atomic::Ordering::SeqCst) - w0;
                assert_eq!(wn, 1, "ctx={ctx} m={m}: positions ring writes per verify call");
                println!("VERIFY-POS-WRITES m={m} n={wn}");
                let (vlog, vhc) = (vo.logits.expect("logits"), vo.hc_rows.expect("hc rows"));
                // U2 (WP-S1q14 H4): the same rows again from the restored state with `hc_dev` and no host copy:
                // the device copy equals the host `hc_rows` bitwise (a poisoned destination proves the copy ran).
                snap.restore(&mut gc, &mut session).unwrap();
                poison_positions(&weights, &gpu, &mut gc, p);
                hc_dev.copy_from_host(&vec![f32::from_bits(0x7fc0_dead); VERIFY_M_MAX * wide]).unwrap();
                let (vo2, _) = verify_qwen4exp_ex(
                    &weights, &c[..m], &mut session, &gpu, &mut gc, &mut vs, false, false, 0, 0, None, Some(&hc_dev),
                )
                .expect("verify with hc_dev");
                assert!(vo2.hc_rows.is_none(), "want_hc_rows = false returns no host rows");
                assert_eq!(session.pos, p + m);
                let dev_hc = d2h_bits(hc_dev.as_ptr(), m * wide);
                let nd_dev = ndiff(&dev_hc, &bits(&vhc));
                assert_eq!(nd_dev, 0, "ctx={ctx} m={m}: device hc rows differ from the host hc rows ({nd_dev})");
                assert_ne!(&dev_hc[..wide], &dev_hc[wide..2 * wide], "control: device hc rows 0 and 1 equal");
                assert_eq!(vo2.argmax, vo.argmax, "ctx={ctx} m={m}: argmax differs with hc_dev");
                nd_total += nd_dev;
                let next_v = decode_logits(&weights, &gpu, &mut session, &mut gc, c[m]);
                snap.restore(&mut gc, &mut session).unwrap();
                for r in 0..m {
                    let l = decode_logits(&weights, &gpu, &mut session, &mut gc, c[r]);
                    let hc = dec_res_bits(&gc, wide);
                    let nd_l = ndiff(&bits(&l), &bits(&vlog[r * vocab..(r + 1) * vocab]));
                    let nd_h = ndiff(&hc, &bits(&vhc[r * wide..(r + 1) * wide]));
                    assert_eq!(nd_l, 0, "ctx={ctx} m={m} row {r}: logits differ ({nd_l})");
                    assert_eq!(nd_h, 0, "ctx={ctx} m={m} row {r}: hc row differs ({nd_h})");
                    assert_eq!(vo.argmax[r], c[r + 1], "ctx={ctx} m={m} row {r}: argmax != AR chain");
                    nd_total += nd_l + nd_h;
                    rows += 1;
                }
                let next_d = decode_logits(&weights, &gpu, &mut session, &mut gc, c[m]);
                let nd_n = ndiff(&bits(&next_v), &bits(&next_d));
                assert_eq!(nd_n, 0, "ctx={ctx} m={m}: next decode token logits differ ({nd_n})");
                // Control: rows differ from each other (a constant-row bug cannot pass).
                assert_ne!(bits(&vlog[..vocab]), bits(&vlog[vocab..2 * vocab]), "control: rows 0 and 1 equal");
                sparse = (p + m).div_ceil(KPOOL) > TOP_K / KPOOL;
            }
            assert_eq!(sparse, want_sparse, "ctx={ctx}: sparse regime");
            println!("RAN q4e_verify_bitwise ctx={ctx} sparse={} m=2..5 rows={rows} ndiff={nd_total}", sparse as u8);
        }
    }

    /// U3: reject rollback past 2048 (RT-7, RT-17): verify 5 rows (rows 2.. wrong ids), restore, replay the
    /// accepted 2, then 8 decode tokens equal a plain decode run, bitwise.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn rollback_replay_equals_decode() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let vocab = weights.vocab_size;
        let p = 2100usize;
        let (mut session, mut gc, pl) = prefilled(&weights, &gpu, p, p + 32);
        let mut vs = Qwen4ExpVerifyScratch::new(&gpu, &weights).unwrap();
        let mut snap = Qwen4ExpSnapshot::new();
        snap.ensure(&gpu, &gc).unwrap();
        snap.take(&mut gc, &session).unwrap();
        // Plain decode run: feeds seq[0..10]; lref[j] = logits after feeding seq[j].
        let mut seq = vec![argmax(&pl)];
        let mut lref: Vec<Vec<f32>> = Vec::new();
        for j in 0..10 {
            let l = decode_logits(&weights, &gpu, &mut session, &mut gc, seq[j]);
            seq.push(argmax(&l));
            lref.push(l);
        }
        // Verify with wrong ids on rows 2..5, then roll back and replay the accepted 2.
        snap.restore(&mut gc, &mut session).unwrap();
        let wrong = |t: u32| (t + 7) % vocab as u32;
        let ids5 = [seq[0], seq[1], wrong(seq[2]), wrong(seq[3]), wrong(seq[4])];
        let (vo, _) = verify_qwen4exp(&weights, &ids5, &mut session, &gpu, &mut gc, &mut vs, false, 0, 0, None).expect("verify 5");
        assert_eq!(vo.argmax[0], seq[1], "row 0 follows the AR chain");
        assert_eq!(session.pos, p + 5);
        snap.restore(&mut gc, &mut session).unwrap();
        assert_eq!(session.pos, p);
        verify_qwen4exp(&weights, &[seq[0], seq[1]], &mut session, &gpu, &mut gc, &mut vs, false, 0, 0, None).expect("replay");
        assert_eq!(session.pos, p + 2);
        let mut nd_total = 0;
        for j in 2..10 {
            let l = decode_logits(&weights, &gpu, &mut session, &mut gc, seq[j]);
            let nd = ndiff(&bits(&l), &bits(&lref[j]));
            assert_eq!(nd, 0, "decode token {} after rollback + replay differs ({nd})", j - 2);
            nd_total += nd;
        }
        assert_eq!(nd_total, 0);
        // Control: same sequence but WITHOUT snap.restore; only the position is reset by hand, so the GDN
        // recurrent/conv state still carries the wrong rows and the logits must differ from the plain run.
        snap.restore(&mut gc, &mut session).unwrap();
        verify_qwen4exp(&weights, &ids5, &mut session, &gpu, &mut gc, &mut vs, false, 0, 0, None).expect("verify 5 (control)");
        assert_eq!(session.pos, p + 5);
        session.pos = p; // no snap.restore: recurrent state is left dirty
        verify_qwen4exp(&weights, &[seq[0], seq[1]], &mut session, &gpu, &mut gc, &mut vs, false, 0, 0, None).expect("replay (control)");
        assert_eq!(session.pos, p + 2);
        let lc = decode_logits(&weights, &gpu, &mut session, &mut gc, seq[2]);
        let control_ndiff = ndiff(&bits(&lc), &bits(&lref[2]));
        assert!(control_ndiff > 0, "control: logits equal the plain run without the rollback restore (U3 is vacuous)");
        println!("RAN q4e_rollback_replay control_ndiff={control_ndiff}");
    }

    /// Raw state of one GDN layer (f32 + bf16 buffers, recurrent + conv).
    struct LayerState {
        f32s: [Vec<f32>; 2],
        bf16: [Vec<u16>; 2],
    }

    fn read_state(gc: &GpuSessionCache, idx: usize) -> LayerState {
        let rd = |b: &DeviceBuffer<f32>| {
            let mut v = vec![0.0f32; b.len()];
            b.copy_to_host(&mut v).unwrap();
            v
        };
        let rd16 = |v: &Vec<DeviceBuffer<u16>>| {
            v.get(idx)
                .map(|b| {
                    let mut o = vec![0u16; b.len()];
                    b.copy_to_host(&mut o).unwrap();
                    o
                })
                .unwrap_or_default()
        };
        LayerState {
            f32s: [rd(&gc.gdn_states[idx]), rd(&gc.gdn_conv_states[idx])],
            bf16: [rd16(&gc.gdn_states_bf16), rd16(&gc.gdn_conv_states_bf16)],
        }
    }

    fn write_state(gc: &GpuSessionCache, idx: usize, s: &LayerState) {
        gc.gdn_states[idx].copy_from_host(&s.f32s[0]).unwrap();
        gc.gdn_conv_states[idx].copy_from_host(&s.f32s[1]).unwrap();
        if !s.bf16[0].is_empty() {
            gc.gdn_states_bf16[idx].copy_from_host(&s.bf16[0]).unwrap();
            gc.gdn_conv_states_bf16[idx].copy_from_host(&s.bf16[1]).unwrap();
        }
    }

    fn state_bits(s: &LayerState) -> (Vec<u32>, Vec<u32>, Vec<u16>, Vec<u16>) {
        (bits(&s.f32s[0]), bits(&s.f32s[1]), s.bf16[0].clone(), s.bf16[1].clone())
    }

    /// The decode GDN site once per row (state swapped as decode does); `clobber` = a device row put through
    /// `scratch -> scratch_bf16` before the real row is copied into the f32 `scratch` only (an unsynced shadow).
    #[allow(clippy::too_many_arguments)]
    fn gdn_ref_rows(
        w: &ModelWeights, il: usize, m: usize, rows_in: *const f32, rows_out: *mut f32, buf: &mut ScratchBuffers,
        gc: &mut GpuSessionCache, gpu: &GpuDevice, other: Option<*const f32>, sync_row: bool,
    ) {
        let hidden = w.hidden_size;
        let gdn = w.layers[il].gdn.as_ref().unwrap();
        let idx = gc.sub_idx(il);
        gc.flush_gdn_f32_shadow();
        gdn_swap(buf, gc, idx);
        for r in 0..m {
            let row = unsafe { rows_in.add(r * hidden) };
            if let Some(o) = other {
                d2d("t other", buf.scratch.as_mut_ptr() as *mut u8, o as *const u8, hidden * 4).unwrap();
                bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
            }
            d2d("t row", buf.scratch.as_mut_ptr() as *mut u8, row as *const u8, hidden * 4).unwrap();
            if sync_row {
                bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
            }
            gdn_forward(gdn, w, buf, 1, gpu, il, None, true, false, true).expect("decode gdn_forward");
            d2d("t out", unsafe { rows_out.add(r * hidden) } as *mut u8, buf.attn_out.as_ptr() as *const u8, hidden * 4).unwrap();
        }
        gdn_swap(buf, gc, idx);
    }

    /// U5: `gdn_rows` == m decode `gdn_forward(.., 1, ..)` calls per layer (RT-35): output rows, recurrent and
    /// conv state; a read of an unsynced bf16 shadow shows as `STALE-SHADOW`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn gdn_rows_equal_decode() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let hidden = weights.hidden_size;
        let (_session, mut gc, _) = prefilled(&weights, &gpu, 300, 320);
        let mut buf = gc.scratch.take().unwrap_or_else(|| ScratchBuffers::alloc_soa(&gpu, 1, 1, &weights).expect("scratch"));
        let gdn_layers: Vec<usize> =
            (0..weights.n_layers).filter(|&l| weights.layers[l].layer_type == LayerType::Gdn).collect();
        let stage = GdnRowsStage::new(&gpu, &weights, 5).unwrap();
        // Every GDN layer: each (attn_qkv, attn_gate, ssm_out) dtype mix of the m-row / per-row split is covered.
        let picks = gdn_layers.clone();
        for &il in &picks {
            let g = weights.layers[il].gdn.as_ref().unwrap();
            println!("q4e_gdn_rows layer={il} qkv={} gate={} out={} alpha={}", g.attn_qkv_dtype, g.attn_gate_dtype, g.ssm_out_dtype, g.ssm_alpha_dtype);
            let idx = gc.sub_idx(il);
            gc.flush_gdn_f32_shadow();
            let saved = read_state(&gc, idx);
            let rows_in = up(&gpu, &rand_f32(5 * hidden, 1.0, 0x6D + il as u64));
            let other = up(&gpu, &rand_f32(hidden, 3.0, 0x7E + il as u64));
            let (out_a, out_b, out_c) = (
                up(&gpu, &vec![0.0f32; 5 * hidden]), up(&gpu, &vec![0.0f32; 5 * hidden]), up(&gpu, &vec![0.0f32; 5 * hidden]),
            );
            for m in 1..=5usize {
                write_state(&gc, idx, &saved);
                gdn_rows(&weights, il, m, rows_in.as_ptr(), out_a.as_mut_ptr(), &stage, &mut buf, &mut gc, &gpu, None).expect("gdn_rows");
                let st_a = state_bits(&read_state(&gc, idx));
                let ra = d2h_bits(out_a.as_ptr(), m * hidden);

                write_state(&gc, idx, &saved);
                gdn_ref_rows(&weights, il, m, rows_in.as_ptr(), out_c.as_mut_ptr(), &mut buf, &mut gc, &gpu, None, true);
                let st_c = state_bits(&read_state(&gc, idx));
                let rc = d2h_bits(out_c.as_ptr(), m * hidden);

                write_state(&gc, idx, &saved);
                gdn_ref_rows(&weights, il, m, rows_in.as_ptr(), out_b.as_mut_ptr(), &mut buf, &mut gc, &gpu, Some(other.as_ptr()), false);
                let st_b = state_bits(&read_state(&gc, idx));
                let rb = d2h_bits(out_b.as_ptr(), m * hidden);

                if ndiff(&rb, &rc) != 0 || st_b != st_c {
                    println!("STALE-SHADOW layer={il}");
                    panic!("layer {il} m={m}: the clobbered-shadow reference differs from the unclobbered one");
                }
                assert_eq!(ndiff(&ra, &rb), 0, "layer {il} m={m}: gdn_rows output rows differ from decode");
                assert!(st_a == st_b, "layer {il} m={m}: gdn_rows recurrent / conv state differs from decode");
                assert!(ra.iter().any(|&v| v != 0), "control: gdn output is all zero");
                assert!(st_a.0 != bits(&saved.f32s[0]) || st_a.2 != saved.bf16[0], "control: the state did not advance");
            }
        }
        gc.scratch = Some(buf);
        println!("RAN q4e_gdn_rows m=1..5 ndiff=0");
    }

    /// Everything a rollback must reproduce, as host bits.
    struct Obs {
        layers: Vec<(Vec<u32>, Vec<u32>, Vec<u16>, Vec<u16>)>,
        ple: Vec<u32>,
        gc_hist: Vec<u32>,
        sess_hist: Vec<u32>,
        pos: usize,
    }

    impl PartialEq for Obs {
        fn eq(&self, o: &Self) -> bool {
            self.layers == o.layers && self.ple == o.ple && self.gc_hist == o.gc_hist && self.sess_hist == o.sess_hist
                && self.pos == o.pos
        }
    }

    fn observe(gc: &GpuSessionCache, session: &Session) -> Obs {
        let pc = gc.ple_conv_state.as_ref().expect("ple conv state");
        let mut ple = vec![0.0f32; pc.len()];
        pc.copy_to_host(&mut ple).unwrap();
        Obs {
            layers: (0..gc.gdn_states.len()).map(|i| state_bits(&read_state(gc, i))).collect(),
            ple: bits(&ple),
            gc_hist: gc.ple_history.clone(),
            sess_hist: session.ple_history().to_vec(),
            pos: session.pos,
        }
    }

    /// 4 greedy decode steps from `first`: the logits bits of each.
    fn four_logits(w: &ModelWeights, gpu: &GpuDevice, s: &mut Session, gc: &mut GpuSessionCache, first: u32) -> Vec<Vec<u32>> {
        let mut tok = first;
        let mut out = Vec::new();
        for _ in 0..4 {
            let l = decode_logits(w, gpu, s, gc, tok);
            tok = argmax(&l);
            out.push(bits(&l));
        }
        out
    }

    fn gdn_ptrs(gc: &GpuSessionCache) -> Vec<usize> {
        gc.gdn_states.iter().map(|b| b.as_ptr() as usize).collect()
    }

    /// Verify ids for `n` accepted drafts: rows `<= n` follow the AR stream `c[cur..]`, later rows are wrong.
    fn ids_with_prefix(c: &[u32], cur: usize, m: usize, n: usize, vocab: usize) -> Vec<u32> {
        (0..m).map(|j| if j <= n { c[cur + j] } else { (c[cur + j] + 7) % vocab as u32 }).collect()
    }

    /// Arm A: verify `ids` with the row checkpoint, restore slot `slot`, observe, 4 decode steps, home-back.
    #[allow(clippy::too_many_arguments)]
    fn arm_ckpt(
        w: &ModelWeights, gpu: &GpuDevice, session: &mut Session, gc: &mut GpuSessionCache, vs: &mut Qwen4ExpVerifyScratch,
        ckpt: &mut Qwen4ExpRowCkpt, base: &Qwen4ExpSnapshot, ids: &[u32], slot: usize,
    ) -> (Obs, u32, Vec<Vec<u32>>) {
        base.restore(gc, session).unwrap();
        ckpt.ensure(gpu, gc, ids.len() - 1).unwrap();
        ckpt.begin(gc, session);
        let (vo, _) = verify_qwen4exp_ex(w, ids, session, gpu, gc, vs, false, false, 0, 0, Some(&mut *ckpt), None).expect("verify");
        ckpt.restore(slot, ids, gc, session).expect("ckpt restore");
        assert!(!ckpt.aliases_gc(gc), "a slot handle equals a live gc handle");
        let obs = observe(gc, session);
        let next = vo.argmax[slot];
        let lg = four_logits(w, gpu, session, gc, next);
        ckpt.home_back(gc).expect("home_back");
        (obs, next, lg)
    }

    /// Arm B: `Qwen4ExpSnapshot` take / verify / restore / replay of `ids[..=n]`, observe, 4 decode steps.
    #[allow(clippy::too_many_arguments)]
    fn arm_replay(
        w: &ModelWeights, gpu: &GpuDevice, session: &mut Session, gc: &mut GpuSessionCache, vs: &mut Qwen4ExpVerifyScratch,
        snap: &mut Qwen4ExpSnapshot, base: &Qwen4ExpSnapshot, ids: &[u32], n: usize,
    ) -> (Obs, u32, Vec<Vec<u32>>) {
        base.restore(gc, session).unwrap();
        snap.ensure(gpu, gc).unwrap();
        snap.take(gc, session).unwrap();
        let (vo, _) = verify_qwen4exp_ex(w, ids, session, gpu, gc, vs, false, false, 0, 0, None, None).expect("verify");
        snap.restore(gc, session).unwrap();
        verify_qwen4exp_ex(w, &ids[..=n], session, gpu, gc, vs, false, false, 0, 0, None, None).expect("replay");
        let obs = observe(gc, session);
        let next = vo.argmax[n];
        let lg = four_logits(w, gpu, session, gc, next);
        (obs, next, lg)
    }

    /// (a)/(c): every (m, n) of `ms` at P straddling a KPOOL boundary in the sparse regime; returns (cases, controls).
    fn ckpt_cases(w: &ModelWeights, gpu: &GpuDevice, ms: &[usize]) -> (usize, usize) {
        let vocab = w.vocab_size;
        let p = (2100 / KPOOL) * KPOOL + KPOOL - 2;
        let (mut session, mut gc, pl) = prefilled(w, gpu, p, p + 16);
        let mut vs = Qwen4ExpVerifyScratch::new(gpu, w).unwrap();
        let mut base = Qwen4ExpSnapshot::new();
        base.ensure(gpu, &gc).unwrap();
        base.take(&mut gc, &session).unwrap();
        let mut c = vec![argmax(&pl)];
        for j in 0..5 {
            let l = decode_logits(w, gpu, &mut session, &mut gc, c[j]);
            c.push(argmax(&l));
        }
        let (mut ckpt, mut snap) = (Qwen4ExpRowCkpt::new(), Qwen4ExpSnapshot::new());
        let (mut cases, mut controls) = (0usize, 0usize);
        for &m in ms {
            for n in 0..=m - 2 {
                let ids = ids_with_prefix(&c, 0, m, n, vocab);
                let home = gdn_ptrs(&gc);
                let a = arm_ckpt(w, gpu, &mut session, &mut gc, &mut vs, &mut ckpt, &base, &ids, n);
                assert_eq!(gdn_ptrs(&gc), home, "m={m} n={n}: home-back did not return the recorded gc.gdn_states handles");
                assert!(!ckpt.home_pending(), "m={m} n={n}: home still pending after home_back");
                let b = arm_replay(w, gpu, &mut session, &mut gc, &mut vs, &mut snap, &base, &ids, n);
                assert!(a.0 == b.0, "m={m} n={n}: recurrent / conv / PLE state, histories or pos differ from the replay arm");
                assert_eq!(a.1, b.1, "m={m} n={n}: next token differs");
                assert!(a.2 == b.2, "m={m} n={n}: the 4 decode logits after the rollback differ from the replay arm");
                // Control: restoring one row further keeps a wrong row, so the state must differ (not vacuous).
                if n + 2 <= m - 1 {
                    let ctl = arm_ckpt(w, gpu, &mut session, &mut gc, &mut vs, &mut ckpt, &base, &ids, n + 1);
                    assert!(ctl.0 != b.0, "m={m} n={n}: control restore(n+1) equals the n-row replay state");
                    controls += 1;
                }
                cases += 1;
            }
        }
        (cases, controls)
    }

    /// (b): one gc, chained rounds: [(m, n)] with n == m - 1 a full accept (no restore); the same step stream on the
    /// checkpoint arm and on the take / restore + replay arm, observed after every step.
    fn ckpt_chain(w: &ModelWeights, gpu: &GpuDevice, steps: &[(usize, usize)]) -> usize {
        let vocab = w.vocab_size;
        let p = (2100 / KPOOL) * KPOOL + KPOOL - 2;
        let (mut session, mut gc, pl) = prefilled(w, gpu, p, p + 24);
        let mut vs = Qwen4ExpVerifyScratch::new(gpu, w).unwrap();
        let mut base = Qwen4ExpSnapshot::new();
        base.ensure(gpu, &gc).unwrap();
        base.take(&mut gc, &session).unwrap();
        let mut sv = vec![argmax(&pl)];
        for j in 0..10 {
            let l = decode_logits(w, gpu, &mut session, &mut gc, sv[j]);
            sv.push(argmax(&l));
        }
        let (mut ckpt, mut snap) = (Qwen4ExpRowCkpt::new(), Qwen4ExpSnapshot::new());

        // Arm A.
        base.restore(&mut gc, &mut session).unwrap();
        let home = gdn_ptrs(&gc);
        let (mut obs_a, mut cur) = (Vec::new(), 0usize);
        for &(m, n) in steps {
            let ids = ids_with_prefix(&sv, cur, m, n, vocab);
            ckpt.ensure(gpu, &gc, m - 1).unwrap();
            ckpt.begin(&gc, &mut session);
            verify_qwen4exp_ex(w, &ids, &mut session, gpu, &mut gc, &mut vs, false, false, 0, 0, Some(&mut ckpt), None).expect("verify");
            if n < m - 1 {
                ckpt.restore(n, &ids, &mut gc, &mut session).expect("ckpt restore");
            }
            assert!(!ckpt.aliases_gc(&gc), "step m={m} n={n}: a slot handle equals a live gc handle");
            obs_a.push(observe(&gc, &session));
            cur += n + 1;
        }
        let lg_a = four_logits(w, gpu, &mut session, &mut gc, sv[cur]);
        ckpt.home_back(&mut gc).expect("home_back");
        assert_eq!(gdn_ptrs(&gc), home, "chain: home-back did not return the recorded gc.gdn_states handles");

        // Arm B.
        base.restore(&mut gc, &mut session).unwrap();
        let (mut obs_b, mut cur) = (Vec::new(), 0usize);
        for &(m, n) in steps {
            let ids = ids_with_prefix(&sv, cur, m, n, vocab);
            snap.ensure(gpu, &gc).unwrap();
            snap.take(&mut gc, &session).unwrap();
            verify_qwen4exp_ex(w, &ids, &mut session, gpu, &mut gc, &mut vs, false, false, 0, 0, None, None).expect("verify");
            if n < m - 1 {
                snap.restore(&mut gc, &mut session).unwrap();
                verify_qwen4exp_ex(w, &ids[..=n], &mut session, gpu, &mut gc, &mut vs, false, false, 0, 0, None, None).expect("replay");
            }
            obs_b.push(observe(&gc, &session));
            cur += n + 1;
        }
        let lg_b = four_logits(w, gpu, &mut session, &mut gc, sv[cur]);
        for (i, (a, b)) in obs_a.iter().zip(&obs_b).enumerate() {
            assert!(a == b, "chain step {i} {:?}: state differs from the replay arm", steps[i]);
        }
        assert!(lg_a == lg_b, "chain: the 4 decode logits at the end differ from the replay arm");
        steps.len()
    }

    /// U1 (WP-S1q13): checkpoint restore == replay, every (m, n), chained rounds, and the decode-fallback path.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn row_ckpt_restore_equals_replay() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let table = crate::model::expert_ssd_store::table_active() as u8;
        // (a) single rounds, split path.
        let (cases, controls) = ckpt_cases(&weights, &gpu, &[2, 3, 4, 5]);
        assert!(controls > 0, "control: no case ran the restore(n+1) control");
        println!("RAN q4e_row_ckpt cases={cases} table_active={table}");
        // (b) chained (RT-89): (m=3,n=0) restore, (m=3,n=2) full accept, (m=5,n=1) restore, (m=2,n=0) restore.
        let steps = ckpt_chain(&weights, &gpu, &[(3, 0), (3, 2), (5, 1), (2, 0)]);
        println!("RAN q4e_row_ckpt_chain steps={steps}");
        // (c) fallback (RT-90): `gdn_rows_decode` captures (the bf16 shadows too) for both arms.
        GDN_ROWS_DECODE_CAPTURES.store(0, std::sync::atomic::Ordering::Relaxed);
        unsafe { std::env::set_var("LAIATH_PROFILE_GDN_SUBSTEPS", "1") };
        let fb = ckpt_cases(&weights, &gpu, &[2, 4]);
        unsafe { std::env::remove_var("LAIATH_PROFILE_GDN_SUBSTEPS") };
        let captures = GDN_ROWS_DECODE_CAPTURES.load(std::sync::atomic::Ordering::Relaxed);
        assert!(captures > 0, "fallback: gdn_rows_decode captured nothing (the env knob did not route the fallback)");
        println!("RAN q4e_row_ckpt_fallback cases={} captures={captures}", fb.0);
    }

    /// F1 (gdn_q4e_core): the fused GDN core == the per-launch chain (LAIATH_Q4E_GDN_FUSED=0), bitwise, on the real
    /// trunk: (a) every GDN layer, m = 1..5, `gdn_rows` (verify) and the decode `gdn_forward` per row (AR), output
    /// rows + recurrent / conv state; every layer must take the fused path. (b) full verify with the row
    /// checkpoint, m = 2..5: logits, hc rows, every layer's state and every checkpoint slot, knob on vs off.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn gdn_core_fused_equals_chain() {
        use crate::model::layers::gdn_q4e_core::{core_ok, FORCE};
        let Some((gpu, weights)) = load_trunk() else { return };
        let hidden = weights.hidden_size;
        // (a) layer level
        let (_s0, mut gc, _) = prefilled(&weights, &gpu, 300, 320);
        let mut buf = gc.scratch.take().unwrap_or_else(|| ScratchBuffers::alloc_soa(&gpu, 1, 1, &weights).expect("scratch"));
        let stage = GdnRowsStage::new(&gpu, &weights, 5).unwrap();
        let gdn_layers: Vec<usize> =
            (0..weights.n_layers).filter(|&l| weights.layers[l].layer_type == LayerType::Gdn).collect();
        let mut fused = 0usize;
        let mut rows = 0usize;
        for &il in &gdn_layers {
            FORCE.with(|f| f.set(Some(true)));
            if core_ok(weights.layers[il].gdn.as_ref().unwrap(), &weights, &buf, 5) {
                fused += 1;
            }
            let idx = gc.sub_idx(il);
            gc.flush_gdn_f32_shadow();
            let saved = read_state(&gc, idx);
            let rows_in = up(&gpu, &rand_f32(5 * hidden, 1.0, 0x91 + il as u64));
            let out = up(&gpu, &vec![0.0f32; 5 * hidden]);
            for m in 1..=5usize {
                let mut got = Vec::new();
                for on in [false, true] {
                    FORCE.with(|f| f.set(Some(on)));
                    write_state(&gc, idx, &saved);
                    gdn_rows(&weights, il, m, rows_in.as_ptr(), out.as_mut_ptr(), &stage, &mut buf, &mut gc, &gpu, None).expect("gdn_rows");
                    let v = (d2h_bits(out.as_ptr(), m * hidden), state_bits(&read_state(&gc, idx)));
                    write_state(&gc, idx, &saved);
                    gdn_ref_rows(&weights, il, m, rows_in.as_ptr(), out.as_mut_ptr(), &mut buf, &mut gc, &gpu, None, true);
                    let d = (d2h_bits(out.as_ptr(), m * hidden), state_bits(&read_state(&gc, idx)));
                    got.push((v, d));
                }
                let ((v_off, d_off), (v_on, d_on)) = (&got[0], &got[1]);
                assert_eq!(ndiff(&v_off.0, &v_on.0), 0, "layer {il} m={m}: verify rows, fused != chain");
                assert!(v_off.1 == v_on.1, "layer {il} m={m}: verify state, fused != chain");
                assert_eq!(ndiff(&d_off.0, &d_on.0), 0, "layer {il} m={m}: decode rows, fused != chain");
                assert!(d_off.1 == d_on.1, "layer {il} m={m}: decode state, fused != chain");
                assert!(v_on.0.iter().any(|&b| b != 0), "control: gdn output is all zero");
                assert!(v_on.1.0 != bits(&saved.f32s[0]), "control: the state did not advance");
                rows += m;
            }
        }
        FORCE.with(|f| f.set(None));
        gc.scratch = Some(buf);
        assert_eq!(fused, gdn_layers.len(), "every qwen4exp GDN layer must take the fused core");
        println!("RAN q4e_gdn_core_fused layers={} fused={fused} rows={rows} ndiff=0", gdn_layers.len());

        // (b) full verify with the row checkpoint
        let vocab = weights.vocab_size;
        let p = 300usize;
        let (mut session, mut gc, pl) = prefilled(&weights, &gpu, p, p + 16);
        let mut vs = Qwen4ExpVerifyScratch::new(&gpu, &weights).unwrap();
        let mut base = Qwen4ExpSnapshot::new();
        base.ensure(&gpu, &gc).unwrap();
        base.take(&mut gc, &session).unwrap();
        let mut c = vec![argmax(&pl)];
        for j in 0..5 {
            let l = decode_logits(&weights, &gpu, &mut session, &mut gc, c[j]);
            c.push(argmax(&l));
        }
        let mut ckpt = Qwen4ExpRowCkpt::new();
        for m in 2..=5usize {
            let mut arms = Vec::new();
            for on in [false, true] {
                FORCE.with(|f| f.set(Some(on)));
                base.restore(&mut gc, &mut session).unwrap();
                ckpt.ensure(&gpu, &gc, m - 1).unwrap();
                ckpt.begin(&gc, &mut session);
                let (vo, _) = verify_qwen4exp_ex(&weights, &c[..m], &mut session, &gpu, &mut gc, &mut vs, true, true, 0, 0, Some(&mut ckpt), None)
                    .expect("verify");
                let slots: Vec<(Vec<u32>, Vec<u32>)> = (0..m - 1)
                    .flat_map(|s| (0..gc.gdn_states.len()).map(move |i| (s, i)))
                    .map(|(s, i)| (d2h_bits(ckpt.gdn[s][i].as_ptr(), ckpt.gdn[s][i].len()), d2h_bits(ckpt.conv[s][i].as_ptr(), ckpt.conv[s][i].len())))
                    .collect();
                let layers: Vec<_> = (0..gc.gdn_states.len()).map(|i| state_bits(&read_state(&gc, i))).collect();
                arms.push((bits(&vo.logits.expect("logits")), bits(&vo.hc_rows.expect("hc")), layers, slots, vo.argmax.clone()));
            }
            FORCE.with(|f| f.set(None));
            let (a, b) = (&arms[0], &arms[1]);
            assert_eq!(ndiff(&a.0, &b.0), 0, "m={m}: verify logits, fused != chain");
            assert_eq!(ndiff(&a.1, &b.1), 0, "m={m}: verify hc rows, fused != chain");
            assert!(a.2 == b.2, "m={m}: layer states, fused != chain");
            assert!(a.3 == b.3, "m={m}: checkpoint slots, fused != chain");
            assert_eq!(a.4, b.4, "m={m}: argmax");
            assert_eq!(a.0.len(), m * vocab);
            println!("RAN q4e_gdn_core_fused_verify m={m} slots={} ndiff=0", a.3.len());
        }
    }
}
