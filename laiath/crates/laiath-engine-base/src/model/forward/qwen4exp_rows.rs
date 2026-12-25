// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp m-row verify primitives (S1q2a; plan.md 11 / 11d / 11e; C-ROWS, C-FA-TARGET).
//!
//! Each primitive gives, for m rows (1..=8), per-row results bitwise equal to the decode launches run once per
//! row (KD2, `scope/kd2-verify-mrow.md` "verify launch (chosen)"). Mixer sites call the decode mixer function
//! itself once per row (`qwen4exp_attn::fa_indexer_rows`). No prefill kernel is used anywhere here (no oneDNN
//! IQ / `onednn_prefill_dense_*`, `bf16w_gemm`, `conv1d_depthwise_with_state`, `laiath_esimd_sigmoid`), and no
//! new kernel or FFI is added.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::bf16w;
use laiath_kernels::dequant_iq;
use laiath_kernels::gpu::{DeviceBuffer, DeviceView, GpuDevice};
use laiath_kernels::hc_mix as k5;
use laiath_kernels::ple as k7;

use crate::model::arch::qwen4exp::QWEN4EXP_PLE_LAYER;
use crate::model::arch::qwen4exp_ple::{gather_rows, ple_row_ids, PLE_CONV_CHANNELS, PLE_EMB_LEN};
use crate::model::gdn_state_pool::{QWEN4EXP_PLE_HISTORY, QWEN4EXP_PLE_STATE_ELEMS};
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{KQuantSoa, ModelWeights};

/// Hyper-connection streams and the low-rank width of the hc down/up projections (K5), as `qwen4exp.rs`.
const HC: usize = 4;
const HC_LOW_RANK: usize = 320;
/// BF16 GGUF dtype id.
const DTYPE_BF16: u32 = 30;
/// GGML dtypes `proj_rows` serves: IQ4_XS, IQ3_S, IQ4_NL (KD2 `laiath_dequant_matvec_iq_m`), Q6_K, Q8_0, Q2_0
/// (the decode m1 kernel per row), BF16 (`laiath_bf16w_matvec_f32io_m`).
const PROJ_DTYPES: [u32; 7] = [23, 21, 20, 14, 8, 42, 30];
/// Largest verify block (the `laiath_dequant_matvec_iq_m` bound).
const M_MAX: usize = 8;

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4exp rows {op} failed rc={rc}");
    }
    Ok(())
}

/// Device scratch of the m-row hc / PLE primitives (C-ROWS): the m-row twin of `Qwen4ExpDecodeScratch`.
pub struct Qwen4ExpRowsScratch {
    /// `[m, hc * hidden]` residual streams.
    pub res: DeviceBuffer<f32>,
    /// Ping-pong inject logits `[m, 4]` each.
    pub inj: [DeviceBuffer<f32>; 2],
    /// `[m, hc * hidden]` normed streams.
    pub xn: DeviceBuffer<f32>,
    /// `[m, 320]` low-rank activation.
    pub lo: DeviceBuffer<f32>,
    /// `[m, hc * hidden]` up-projection gate.
    pub gate: DeviceBuffer<f32>,
    /// `[m, hidden]` collapsed stream (`hc_pre`).
    pub mixed: DeviceBuffer<f32>,
    /// `[m, hidden]` block output (MoE output / embedding rows).
    pub block_out: DeviceBuffer<f32>,
    /// PLE (one row at a time, as decode): gathered embedding, K4 key / value, K7 gate.
    pub emb: DeviceBuffer<f32>,
    pub key: DeviceBuffer<f32>,
    pub val: DeviceBuffer<f32>,
    pub ple_gate: DeviceBuffer<f32>,
    pub emb_host: Vec<f32>,
    pub hidden: usize,
    pub m_cap: usize,
}

impl Qwen4ExpRowsScratch {
    fn alloc(gpu: &GpuDevice, hidden: usize, m_cap: usize) -> Result<Self> {
        Ok(Self {
            res: gpu.alloc::<f32>(m_cap * HC * hidden)?,
            inj: [gpu.alloc::<f32>(m_cap * HC)?, gpu.alloc::<f32>(m_cap * HC)?],
            xn: gpu.alloc::<f32>(m_cap * HC * hidden)?,
            lo: gpu.alloc::<f32>(m_cap * HC_LOW_RANK)?,
            gate: gpu.alloc::<f32>(m_cap * HC * hidden)?,
            mixed: gpu.alloc::<f32>(m_cap * hidden)?,
            block_out: gpu.alloc::<f32>(m_cap * hidden)?,
            emb: gpu.alloc::<f32>(PLE_EMB_LEN)?,
            key: gpu.alloc::<f32>(PLE_CONV_CHANNELS)?,
            val: gpu.alloc::<f32>(hidden)?,
            ple_gate: gpu.alloc::<f32>(HC)?,
            emb_host: vec![0.0; PLE_EMB_LEN],
            hidden,
            m_cap,
        })
    }

    /// Allocate on first use; re-allocate when `hidden` differs or `m_cap` grows.
    pub fn ensure(slot: &mut Option<Self>, gpu: &GpuDevice, hidden: usize, m_cap: usize) -> Result<()> {
        if slot.as_ref().is_some_and(|s| s.hidden == hidden && s.m_cap >= m_cap) {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, hidden, m_cap)?);
        Ok(())
    }
}

fn check_m(op: &str, m: usize, s: &Qwen4ExpRowsScratch) -> Result<()> {
    if m == 0 || m > M_MAX || m > s.m_cap {
        bail!("qwen4exp rows {op}: m={m} outside 1..=min({M_MAX}, {})", s.m_cap);
    }
    Ok(())
}

/// m-row projection `y[m, nrows] = W x[m, ncols]`. Reuses: IQ dtypes -> `laiath_dequant_matvec_iq_m` (KD2, the
/// decode IQ kernel with m rows); BF16 -> `laiath_bf16w_matvec_f32io_m`; Q6_K / Q8_0 / Q2_0 -> the decode
/// `shexp_matvec` (m = 1) once per row. No prefill kernel (no oneDNN IQ, no `bf16w_gemm`); a dtype outside
/// `PROJ_DTYPES` is an Err, never a fallback kernel.
///
/// # Safety
/// Device pointers valid for the shapes given.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn proj_rows(
    gpu: &GpuDevice,
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<KQuantSoa>,
    x: *const f32,
    y: *mut f32,
    m: i32,
    nrows: i32,
    ncols: i32,
) -> Result<()> {
    if m < 1 || m as usize > M_MAX {
        bail!("qwen4exp rows proj_rows: m={m} outside 1..={M_MAX}");
    }
    if !PROJ_DTYPES.contains(&dtype) {
        bail!("qwen4exp rows proj_rows: dtype {dtype} outside {PROJ_DTYPES:?}");
    }
    let has_soa = soa.is_some() || kq_soa.is_some();
    match dtype {
        23 | 21 | 20 => {
            if has_soa {
                bail!("qwen4exp rows proj_rows: IQ dtype {dtype} with an SOA view (decode keeps IQ on the AOS route)");
            }
            check_rc("iq_m", unsafe { dequant_iq::laiath_dequant_matvec_iq_m(dtype as i32, packed, x, y, m, nrows, ncols) })
        }
        30 => {
            if has_soa {
                bail!("qwen4exp rows proj_rows: BF16 with an SOA view");
            }
            check_rc("bf16w_m", unsafe { bf16w::laiath_bf16w_matvec_f32io_m(packed as *const u16, x, y, m, nrows, ncols) })
        }
        _ => {
            for r in 0..m as usize {
                let rc = unsafe {
                    super::qwen4exp_moe::shexp_matvec(
                        gpu, dtype, packed, soa, kq_soa, x.add(r * ncols as usize), y.add(r * nrows as usize), 1, nrows, ncols)
                };
                check_rc("per-row decode matvec", rc)?;
            }
            Ok(())
        }
    }
}

/// K5 step A over m rows: `laiath_esimd_hc_combine_norm` with `ntok = m` (KD2
/// `kd2_hc_ple_elementwise_mrow_bit_identical`); reuses the decode launch of `hc_a`, no prefill kernel.
/// `res` / `xn` rows are `[hc * hidden]`, `block_out` rows `[hidden]`, inject rows `[4]`.
///
/// # Safety
/// Device pointers valid for m rows. `row0` offsets `res`, `inj[p]`, `inj[1 - p]` and `xn` by whole rows (the m
/// rows processed are rows `row0 .. row0 + m` of those buffers); `block_out` is passed already offset by the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn hc_a_rows(
    s: &Qwen4ExpRowsScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: *const u16, with_xn: bool, inj_out: bool, m: usize, eps: f32, row0: usize,
) -> Result<()> {
    check_m("hc_a_rows", m, s)?;
    check_m("hc_a_rows row0", row0 + m, s)?;
    let wide = HC * s.hidden;
    check_rc("hc_combine_norm", unsafe {
        k5::laiath_esimd_hc_combine_norm(
            mode,
            s.res.as_mut_ptr().add(row0 * wide),
            block_out,
            s.inj[p].as_ptr().add(row0 * HC),
            gamma,
            w_inject,
            if with_xn { s.xn.as_mut_ptr().add(row0 * wide) } else { std::ptr::null_mut() },
            std::ptr::null_mut(),
            if inj_out { s.inj[1 - p].as_mut_ptr().add(row0 * HC) } else { std::ptr::null_mut() },
            m as i32,
            HC as i32,
            s.hidden as i32,
            eps,
        )
    })
}

/// K5 steps B-E over m rows: down (`laiath_bf16w_matvec_f32io_m`, m), low-rank act (`n = m * 320`), up, collapse
/// (`hc_pre`, ntok m) into `out` `[m, hidden]`; the decode `hc_bcde` launches with m (KD2), no prefill kernel.
///
/// # Safety
/// Device pointers valid for m rows. `row0` offsets the `xn` input by whole rows; `lo`, `gate` use rows `0..m` and
/// `out` is passed already offset by the caller.
pub(crate) unsafe fn hc_bcde_rows(
    s: &Qwen4ExpRowsScratch, w_down: *const u16, w_up: *const u16, out: *mut f32, m: usize, row0: usize,
) -> Result<()> {
    check_m("hc_bcde_rows", m, s)?;
    check_m("hc_bcde_rows row0", row0 + m, s)?;
    let wide = (HC * s.hidden) as i32;
    let m_i = m as i32;
    let xn = unsafe { s.xn.as_ptr().add(row0 * HC * s.hidden) };
    // `LAIATH_HC_BCDE_FUSED` (default on): the same four steps as two launches, bit-identical per row
    // (`laiath_esimd_hc_bcde_fused`, task 12-11 F4); rc -4 (shape / alignment) keeps the chain below.
    if k5::hc_bcde_fused_enabled() && (HC, s.hidden, HC_LOW_RANK) == k5::HC_BCDE_FUSED_SHAPE {
        let rc = unsafe {
            k5::laiath_esimd_hc_bcde_fused(
                xn, w_down, w_up, s.lo.as_mut_ptr(), out, m_i, HC as i32, s.hidden as i32, HC_LOW_RANK as i32)
        };
        if rc != -4 {
            check_rc("hc_bcde_fused", rc)?;
            crate::model::kernels::kernel_tier_once("hc_bcde_fused_rows", "f32,bf16", "fast");
            return Ok(());
        }
    }
    check_rc("hc down", unsafe {
        bf16w::laiath_bf16w_matvec_f32io_m(w_down, xn, s.lo.as_mut_ptr(), m_i, HC_LOW_RANK as i32, wide)
    })?;
    check_rc("hc lowrank_act", unsafe {
        k5::laiath_esimd_hc_lowrank_act(s.lo.as_mut_ptr(), std::ptr::null_mut(), m_i * HC_LOW_RANK as i32, HC as i32)
    })?;
    check_rc("hc up", unsafe {
        bf16w::laiath_bf16w_matvec_f32io_m(w_up, s.lo.as_ptr(), s.gate.as_mut_ptr(), m_i, wide, HC_LOW_RANK as i32)
    })?;
    check_rc("hc_pre", unsafe {
        k5::laiath_esimd_hc_pre(xn, s.gate.as_ptr(), out, std::ptr::null_mut(), m_i, HC as i32, s.hidden as i32)
    })
}

/// PLE over the residual rows `row0 .. row0 + tokens.len()` of `s.res` (plan 11e D-PLE, RT-46): per row the
/// decode `ple_block` body (`qwen4exp.rs`, repeated here; the test compares against it): row ids from `session.ple_history() ++
/// [token]`, push into `session.ple_history` and `gc.ple_history`, row gather (prefetch worker `collect` or the
/// mmap), K4 key / value `quant_matvec(BF16)` m = 1, `laiath_ple_mix_f32(.., ntok 1, ..)` advancing
/// `gc.ple_conv_state` in place. Rows run in order; `ple_mix_rows_snap_f32` is not used.
/// The caller keeps `session.ple_history` and `gc.ple_history` in sync first (`ple_history_sync`).
pub(crate) fn ple_rows(
    weights: &ModelWeights,
    tokens: &[u32],
    row0: usize,
    session: &mut crate::cache::Session,
    gc: &mut GpuSessionCache,
    s: &mut Qwen4ExpRowsScratch,
    eps: f32,
    mut ckpt: Option<&mut super::qwen4exp_verify::Qwen4ExpRowCkpt>,
) -> Result<()> {
    if tokens.is_empty() || row0 + tokens.len() > s.m_cap || tokens.len() > M_MAX {
        bail!("qwen4exp rows ple_rows: rows {row0}..{} outside the scratch ({} rows)", row0 + tokens.len(), s.m_cap);
    }
    let Some(g4) = weights.qwen4exp.as_ref() else {
        bail!("qwen4exp rows ple_rows: model has no qwen4exp globals");
    };
    let Some(q4) = weights.layers[QWEN4EXP_PLE_LAYER].qwen4exp.as_ref() else {
        bail!("qwen4exp PLE layer {QWEN4EXP_PLE_LAYER}: no qwen4exp layer weights");
    };
    let (Some(ple_key), Some(ple_value), Some(conv1d), Some(nk), Some(nq), Some(nc)) = (
        q4.ple_key.as_ref(), q4.ple_value.as_ref(), q4.ple_conv1d.as_ref(),
        q4.ple_norm_key.as_ref(), q4.ple_norm_query.as_ref(), q4.ple_norm_conv.as_ref(),
    ) else {
        bail!("qwen4exp PLE layer {QWEN4EXP_PLE_LAYER}: missing ple tensors");
    };
    let conv_elems = g4.ple_params.conv_hist_cols() * PLE_CONV_CHANNELS;
    if conv_elems != QWEN4EXP_PLE_STATE_ELEMS {
        bail!("qwen4exp PLE conv state elems {conv_elems} != pool {QWEN4EXP_PLE_STATE_ELEMS}");
    }
    let Some(conv_state) = gc.ple_conv_state.as_ref() else {
        bail!("qwen4exp PLE: GpuSessionCache has no ple_conv_state");
    };
    if conv_state.len() < conv_elems {
        bail!("qwen4exp PLE: ple_conv_state len {} < {conv_elems}", conv_state.len());
    }
    let hidden = s.hidden;
    for (i, &tok) in tokens.iter().enumerate() {
        let r = row0 + i;
        let mut hist: Vec<u32> = session.ple_history().to_vec();
        hist.push(tok);
        let ids = ple_row_ids(&hist, &g4.ple_params);
        ple_hist_push(session, &mut gc.ple_history, tok);
        // The row buffers are reused row after row: `copy_from_host` is blocking (drains the queue).
        if let Some(pf) = g4.ple_prefetch.as_ref() {
            let rows = pf.collect(&[ids]).map_err(|e| anyhow::anyhow!("qwen4exp PLE prefetch: {e}"))?;
            if rows.len() != PLE_EMB_LEN {
                bail!("qwen4exp PLE rows len {} != {PLE_EMB_LEN}", rows.len());
            }
            s.emb.copy_from_host(&rows)?;
        } else {
            let Some(wc) = weights.weight_cache() else {
                bail!("qwen4exp PLE: no weight cache (the PLE table is read from the mmap)");
            };
            let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
            gather_rows(table, g4.ple.row_bytes, &ids, &mut s.emb_host)
                .map_err(|e| anyhow::anyhow!("qwen4exp PLE gather: {e}"))?;
            s.emb.copy_from_host(&s.emb_host)?;
        }
        check_rc("ple key matvec", unsafe {
            crate::model::utils::quant_matvec(
                DTYPE_BF16, ple_key.as_ptr(), &None, s.emb.as_ptr(), s.key.as_mut_ptr(), (HC * hidden) as i32, PLE_EMB_LEN as i32,
            )
        })?;
        check_rc("ple value matvec", unsafe {
            crate::model::utils::quant_matvec(
                DTYPE_BF16, ple_value.as_ptr(), &None, s.emb.as_ptr(), s.val.as_mut_ptr(), hidden as i32, PLE_EMB_LEN as i32,
            )
        })?;
        check_rc("ple_mix", unsafe {
            k7::laiath_ple_mix_f32(
                s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr().add(r * HC * hidden), nk.as_ptr(), nq.as_ptr(),
                nc.as_ptr(), conv1d.as_ptr() as *const u16, conv_state.as_mut_ptr(), s.ple_gate.as_mut_ptr(),
                1, HC as i32, hidden as i32, 4, 3, eps,
            )
        })?;
        // WP-S1q13: PLE slot i = the conv state after row i (i < m - 1), queue-ordered after the mix.
        if i + 1 < tokens.len() {
            if let Some(c) = ckpt.as_deref_mut() {
                c.capture_ple(i, conv_state)?;
            }
        }
    }
    Ok(())
}

/// Push one input token into both PLE histories (`session` and `gc`, each capped at `QWEN4EXP_PLE_HISTORY`):
/// the decode `ple_block` push, shared by [`ple_rows`] and the row-checkpoint restore.
pub(crate) fn ple_hist_push(session: &mut crate::cache::Session, gc_history: &mut Vec<u32>, tok: u32) {
    session.ple_history_push(tok, QWEN4EXP_PLE_HISTORY);
    gc_history.push(tok);
    if gc_history.len() > QWEN4EXP_PLE_HISTORY {
        let drop = gc_history.len() - QWEN4EXP_PLE_HISTORY;
        gc_history.drain(..drop);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cache::Session;
    use crate::model::arch::qwen4exp_kv::{KPOOL, TOP_K};
    use crate::model::bf16_act;
    use crate::model::forward::qwen4exp_attn::{fa_indexer_decode, fa_indexer_rows_tap, Q4eFaTarget};
    use crate::model::forward::qwen4exp_moe::{moe_decode, moe_rows, Qwen4ExpMoeRowsScratch, Qwen4ExpMoeScratch, ROWS_SLOT_CAP_TEST};
    use crate::model::forward::qwen4exp_prefill::prefill_qwen4exp;
    use crate::model::gguf::GgufFile;
    use crate::model::scratch::ScratchBuffers;

    const SKIP: &str = "SKIP: LAIATH_Q4E_GGUF unset";

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    pub(crate) fn rand_f32(n: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| ((lcg(&mut s) % 20001) as f32 / 10000.0 - 1.0) * scale).collect()
    }

    pub(crate) fn up(gpu: &GpuDevice, v: &[f32]) -> DeviceBuffer<f32> {
        let b = gpu.alloc::<f32>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    }

    pub(crate) fn d2h_bits(ptr: *const f32, n: usize) -> Vec<u32> {
        let mut v = vec![0.0f32; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr() as *mut u8, ptr as *const u8, (n * 4) as i64);
        }
        v.iter().map(|f| f.to_bits()).collect()
    }

    pub(crate) fn ndiff(a: &[u32], b: &[u32]) -> usize {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(x, y)| x != y).count()
    }

    pub(crate) fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1000 + ((i % 16) * 131 + i / 16) % 5000).collect()
    }

    /// The trunk as the server loads it (first shard named by `LAIATH_Q4E_GGUF`); `None` = skip.
    pub(crate) fn load_trunk() -> Option<(GpuDevice, ModelWeights)> {
        let (gpu, weights) = load_trunk_no_tiers()?;
        init_tiers(&weights, &gpu);
        Some((gpu, weights))
    }

    /// `load_trunk` without the tiered pool, for a fixture that loads more VRAM (the MTP head) first and then
    /// calls `init_tiers` itself, in the server's order.
    pub(crate) fn load_trunk_no_tiers() -> Option<(GpuDevice, ModelWeights)> {
        let Ok(path) = std::env::var("LAIATH_Q4E_GGUF") else {
            println!("{SKIP}");
            return None;
        };
        if let Ok(a) = std::env::var("LAIATH_Q4E_SERVER_ARGS") {
            println!("q4e rows test: LAIATH_Q4E_SERVER_ARGS={a} (tier args are applied through the process env of the run)");
        }
        let gguf = GgufFile::open(&path).expect("open gguf");
        let gpu = GpuDevice::init().expect("GPU init");
        install_offload(&gguf, &gpu);
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        Some((gpu, weights))
    }

    /// The server boot's offload decision (`lib.rs` `from_config`: qwen4exp `weights_fit` over the trunk tensors
    /// plus the MTP head named by `LAIATH_Q4E_MTP_GGUF` unless `LAIATH_NO_MTP`, `resolve_moe_offload`,
    /// `install_offload_decision`), installed before `ModelWeights::load` as there. Without it every
    /// `moe_ssd_enabled()` reader falls back to the legacy env (off unless `LAIATH_MOE_SSD_ENABLE=1`).
    pub(crate) fn install_offload(gguf: &GgufFile, gpu: &GpuDevice) {
        use crate::model::moe_offload_policy::{parse_offload_request, resolve_offload, OffloadInputs};
        const KV_HEADROOM_BYTES: u64 = 4_500u64 * 1024 * 1024; // lib.rs MOE_FIT_HEADROOM_BYTES
        let cfg = crate::model::config::ModelConfig::from_gguf(gguf).expect("q4e test: model config");
        let mut weight_bytes: u64 =
            gguf.tensors.iter().map(|t| crate::model::weight_util::tensor_byte_size(t) as u64).sum();
        if std::env::var_os("LAIATH_NO_MTP").is_none() {
            if let Ok(p) = std::env::var("LAIATH_Q4E_MTP_GGUF") {
                weight_bytes += crate::model::arch::qwen4exp_mtp::Qwen4ExpMtpHead::bytes_for(&p, &cfg)
                    .expect("q4e test: head bytes");
            }
        }
        let var = |k: &str| std::env::var(k).ok();
        let d = resolve_offload(&OffloadInputs {
            request: parse_offload_request(var("LAIATH_MOE_SSD_ENABLE").as_deref()),
            discrete: matches!(gpu.platform_kind(), laiath_kernels::gpu::PlatformKind::DiscreteVRAM),
            weights_fit: weight_bytes.saturating_add(KV_HEADROOM_BYTES) <= gpu.global_mem_size(),
            smoe_env: var("LAIATH_SMOE_ENABLE"),
            arena_env: var("LAIATH_SMOE_PREFILL_ARENA"),
        });
        println!("q4e test: {}", crate::model::moe_offload_policy::format_resolved_line(&d));
        crate::model::expert_ssd_store::install_offload_decision(d).expect("q4e test: install offload decision");
    }

    /// The server boot's dGPU 3-tier expert pool step (`lib.rs` `dgpu_tiered` block, budget + host-budget shrink +
    /// `init_decode_ssd_pool_tiered`): without it the first `with_decode_ssd_pool` lazily builds the legacy pool,
    /// which opens a combined SSD expert store a split qwen4exp GGUF does not have (`os error 2`). Same gate as the
    /// server: a no-op off DiscreteVRAM or with the offload / tier flags off. Every trunk-loading test calls this.
    pub(crate) fn init_tiers(weights: &ModelWeights, gpu: &GpuDevice) {
        use crate::model::expert_tiers::{
            dgpu_tier_budget, host_budget_ok, read_ttm_limit_bytes, HostBudgetInputs, TierBudgetInputs, OS_RESERVE_BYTES,
        };
        use crate::model::{expert_shard_source as shard, expert_ssd_store as st};
        const KV_HEADROOM_BYTES: u64 = 4_500u64 * 1024 * 1024; // lib.rs MOE_FIT_HEADROOM_BYTES
        let tiered = matches!(gpu.platform_kind(), laiath_kernels::gpu::PlatformKind::DiscreteVRAM)
            && st::moe_ssd_enabled()
            && st::dgpu_tiers_enabled();
        if !tiered {
            println!("q4e test: dGPU tiers off (platform or flags); the pool stays lazy as on the server");
            return;
        }
        let slot_bytes = shard::expert_slot_bytes(weights.gguf(), weights.n_layers, weights.n_experts);
        assert!(slot_bytes > 0, "q4e test: no expert slot bytes in the trunk GGUF");
        let arena_layer_cap = shard::layer_image_bytes(weights.gguf(), weights.n_layers);
        let reserve = 2 * (arena_layer_cap as u64 + st::prefill_staging_slots() as u64 * slot_bytes as u64);
        crate::model::forward::qwen4exp_prefill::set_prefill_arena_reserve(reserve);
        let mem_available = laiath_kernels::gpu::host_available_memory_bytes();
        let inputs = TierBudgetInputs {
            slot_bytes,
            total_experts: weights.n_layers * weights.n_experts,
            n_experts_per_layer: weights.n_experts,
            pool_fraction: st::moe_ssd_pool_fraction(),
            host_request_bytes: st::moe_host_tier_mb_for(true) << 20,
            mem_available,
            host_kv_bytes: crate::model::host_blob_store::HOST_BLOB_STORE_BUDGET_BYTES,
            prefill_host_bytes: 4 * arena_layer_cap,
            os_reserve_bytes: OS_RESERVE_BYTES,
            device_cap: gpu.global_mem_size(),
            weights_live: laiath_kernels::vram_tracker::snapshot().0 as u64,
            prefill_arena_reserve: reserve,
            kv_headroom: KV_HEADROOM_BYTES,
        };
        let mut budget = dgpu_tier_budget(&inputs).expect("q4e test: tier budget");
        let hb = host_budget_ok(&HostBudgetInputs {
            n2: budget.host_slots_max,
            slot_bytes: slot_bytes as u64,
            ring_bytes: 2 * arena_layer_cap as u64,
            kv_h_bytes: inputs.host_kv_bytes as u64,
            ttm_limit: read_ttm_limit_bytes(),
            mem_available,
            os_reserve: inputs.os_reserve_bytes as u64,
        });
        if !hb.ok {
            let mut shrunk = inputs.clone();
            shrunk.host_request_bytes = hb.fit_n2.max(inputs.n_experts_per_layer + 1) * slot_bytes;
            budget = dgpu_tier_budget(&shrunk).expect("q4e test: shrunk tier budget");
            budget.host_shrunk = true;
        }
        let mtp_k = std::env::var("LAIATH_MTP_DRAFT_SIZE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|k| k.clamp(1, 8))
            .unwrap_or(2);
        crate::model::cpu_expert::set_seq_cap_hint(crate::model::cpu_expert::seq_cap_for(1, mtp_k));
        weights.init_decode_ssd_pool_tiered(gpu, &budget, hb.ok).expect("q4e test: init_decode_ssd_pool_tiered");
        println!(
            "q4e test: tiers vram_slots={} host_slots_max={} coverage_full={} host_budget_ok={}",
            budget.vram_slots, budget.host_slots_max, budget.coverage_full as u8, hb.ok as u8
        );
    }

    pub(crate) fn fresh(weights: &ModelWeights, gpu: &GpuDevice, max_ctx: usize) -> (Session, GpuSessionCache) {
        let session =
            Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, max_ctx, weights.config.gdn_geometry());
        let gc = GpuSessionCache::from_session_standalone(&session, weights, gpu).expect("gpu cache");
        (session, gc)
    }

    /// U1: `moe_rows` == m `moe_decode` calls, layer 3 and the last layer; plus the overflow branch (RT-49).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn moe_rows_equal_decode() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let (hidden, ne, k, ffn) = (weights.hidden_size, weights.n_experts, weights.n_experts_used, weights.intermediate_size);
        let mut dec = None;
        Qwen4ExpMoeScratch::ensure(&mut dec, &gpu, ne, k, ffn, hidden).unwrap();
        let mut dec = dec.unwrap();
        let mut rs = None;
        Qwen4ExpMoeRowsScratch::ensure(&mut rs, &gpu, ne, k, ffn, hidden, M_MAX).unwrap();
        let mut rs = rs.unwrap();
        let arm = if crate::model::expert_ssd_store::table_active() { "table" } else { "host" };
        let x = up(&gpu, &rand_f32(5 * hidden, 1.0, 0xA1));
        let out_ref = up(&gpu, &vec![0.0f32; 5 * hidden]);
        let out_rows = up(&gpu, &vec![0.0f32; 5 * hidden]);
        for il in [3usize, weights.n_layers - 1] {
            for m in 1..=5usize {
                for r in 0..m {
                    moe_decode(&weights, il, unsafe { x.as_ptr().add(r * hidden) }, unsafe { out_ref.as_mut_ptr().add(r * hidden) }, &mut dec, &gpu)
                        .expect("moe_decode");
                }
                moe_rows(&weights, il, x.as_ptr(), out_rows.as_mut_ptr(), m, &mut rs, &mut dec, &gpu).expect("moe_rows");
                let (a, b) = (d2h_bits(out_ref.as_ptr(), m * hidden), d2h_bits(out_rows.as_ptr(), m * hidden));
                let nd = ndiff(&a, &b);
                assert_eq!(nd, 0, "layer {il} m={m} arm={arm}: moe_rows != decode ({nd} floats)");
                assert!(a.iter().any(|&v| v != 0), "control: decode output is all zero");
                if m >= 2 {
                    assert_ne!(a[..hidden], a[hidden..2 * hidden], "control: rows 0 and 1 must differ");
                }
            }
        }
        println!("RAN q4e_moe_rows arm={arm} m=1..5 ndiff=0");
        // Overflow (RT-49): a slot cap below m * k forces the per-row `moe_decode` branch.
        ROWS_SLOT_CAP_TEST.store(k, std::sync::atomic::Ordering::Relaxed);
        for m in 2..=5usize {
            for r in 0..m {
                moe_decode(&weights, 3, unsafe { x.as_ptr().add(r * hidden) }, unsafe { out_ref.as_mut_ptr().add(r * hidden) }, &mut dec, &gpu)
                    .expect("moe_decode");
            }
            moe_rows(&weights, 3, x.as_ptr(), out_rows.as_mut_ptr(), m, &mut rs, &mut dec, &gpu).expect("moe_rows overflow");
            let nd = ndiff(&d2h_bits(out_ref.as_ptr(), m * hidden), &d2h_bits(out_rows.as_ptr(), m * hidden));
            assert_eq!(nd, 0, "overflow m={m}: per-row branch != decode");
        }
        ROWS_SLOT_CAP_TEST.store(0, std::sync::atomic::Ordering::Relaxed);
        println!("RAN q4e_moe_rows overflow=1 ndiff=0");
    }

    /// Bytes of the paged K or V blocks `b0..=b1` of one FA layer (layout: block id * page * 512 bf16, as the
    /// `laiath_kv_write_pos_bf16_paged` writer addresses a block of `page` rows).
    fn kv_blocks(ptr: *const u16, bt: &[i32], b0: usize, b1: usize, page: usize) -> Vec<u16> {
        let per = page * 512;
        let mut v = Vec::new();
        for b in b0..=b1 {
            let mut blk = vec![0u16; per];
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                    blk.as_mut_ptr() as *mut u8, ptr.add(bt[b] as usize * per) as *const u8, (per * 2) as i64);
            }
            v.extend(blk);
        }
        v
    }

    /// bf16 elements per index-pool row (raw key | pooled key).
    const IDX_ROW_ELEMS: usize = 256;

    /// Bytes of the paged pool blocks `b0..=b1` with `row_elems` u16 per row (block id * page rows).
    fn pool_blocks(ptr: *const u16, bt: &[i32], b0: usize, b1: usize, page: usize, row_elems: usize) -> Vec<u16> {
        let per = page * row_elems;
        let mut v = Vec::new();
        for b in b0..=b1 {
            let mut blk = vec![0u16; per];
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                    blk.as_mut_ptr() as *mut u8, ptr.add(bt[b] as usize * per) as *const u8, (per * 2) as i64);
            }
            v.extend(blk);
        }
        v
    }

    /// Zero the pool rows of positions `[p, p + m)` (`row_elems` u16 each).
    fn zero_pool_rows(ptr: *mut u16, bt: &[i32], p: usize, m: usize, page: usize, row_elems: usize) {
        let z = vec![0u16; row_elems];
        for pos in p..p + m {
            let row = bt[pos / page] as usize * page + pos % page;
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(
                    ptr.add(row * row_elems) as *mut u8, z.as_ptr() as *const u8, (row_elems * 2) as i64);
            }
        }
    }

    fn put_kv_blocks(ptr: *mut u16, bt: &[i32], b0: usize, page: usize, data: &[u16]) {
        let per = page * 512;
        for (i, blk) in data.chunks(per).enumerate() {
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(
                    ptr.add(bt[b0 + i] as usize * per) as *mut u8, blk.as_ptr() as *const u8, (per * 2) as i64);
            }
        }
    }

    /// U2: `fa_indexer_rows` == m `fa_indexer_decode` calls (RT-36, RT-44): attn_out rows, written K/V and the
    /// `sel` rows; the `buf.positions` poison makes a missing or write-once position write fail.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn fa_rows_equal_decode() {
        let Some((gpu, weights)) = load_trunk() else { return };
        // The engine init reserves the pinned h2d bounce arena (lib.rs); reserve it here too, so the row copies run
        // under the server's copy routing (an h2d copy of a device row then reads it before the queue drains).
        assert_eq!(laiath_kernels::gpu::laiath_gpu_h2d_staged_reserve(2 * 1024 * 1024), 0, "h2d bounce reserve");
        let hidden = weights.hidden_size;
        // Every FA layer (each attn_q / k / v / output dtype mix of the m-row path, perf K2).
        let fa_layers: Vec<usize> = (0..weights.n_layers).filter(|&l| weights.layers[l].fa.is_some()).collect();
        assert!(!fa_layers.is_empty(), "an FA layer");
        for (ctx, want_sparse) in [(300usize, false), (2100usize, true)] {
            let p = (ctx / KPOOL) * KPOOL + KPOOL - 2; // rows P..P+m straddle a KPOOL group boundary
            let max_ctx = p + 16;
            let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
            gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
            prefill_qwen4exp(&weights, &prompt(p), &mut session, &gpu, Some(&mut gc), 0).expect("prefill");
            let mut buf = match gc.scratch.take() {
                Some(b) => b,
                None => ScratchBuffers::alloc_soa(&gpu, 1, 1, &weights).expect("scratch"),
            };
            let mut sparse = false;
            for &il in &fa_layers {
            let f = weights.layers[il].fa.as_ref().unwrap();
            println!(
                "q4e_fa_rows layer={il} q={} k={} v={} out={} q_soa={} out_soa={} shadow={}",
                f.attn_q_dtype, f.attn_k_dtype, f.attn_v_dtype, f.attn_output_dtype,
                f.attn_q_soa.is_some() || f.attn_q_kq_soa.is_some(),
                f.attn_output_soa.is_some() || f.attn_output_kq_soa.is_some(), buf.scratch_bf16.is_some()
            );
            let page = gc.page_size;
            let fa_idx = gc.sub_idx(il);
            let bt_dev = &gc.fa_block_tables_dev.as_ref().expect("block tables")[fa_idx];
            let mut bt = vec![0i32; bt_dev.len()];
            bt_dev.copy_to_host(&mut bt).unwrap();
            let x = up(&gpu, &rand_f32(5 * hidden, 1.0, 0xB2));
            let out_ref = up(&gpu, &vec![0.0f32; 5 * hidden]);
            let out_rows = up(&gpu, &vec![0.0f32; 5 * hidden]);
            for m in 1..=5usize {
                let (b0, b1) = (p / page, (p + m - 1) / page);
                let (k_mut, v_mut, k_ro, v_ro, idx_mut, idx_ro) = {
                    let t = Q4eFaTarget::trunk(&weights, &gc, il).unwrap();
                    (t.k_mut, t.v_mut, t.k_ro, t.v_ro, t.idx_mut, t.idx_ro)
                };
                let snap0 = (kv_blocks(k_ro, &bt, b0, b1, page), kv_blocks(v_ro, &bt, b0, b1, page));
                // Reference: m decode steps, `buf.positions` written as decode does.
                let mut sel_ref: Vec<Vec<i32>> = Vec::new();
                for r in 0..m {
                    buf.positions.copy_from_host(&[(p + r) as i32; 3]).unwrap();
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            buf.scratch.as_mut_ptr() as *mut u8, x.as_ptr().add(r * hidden) as *const u8, (hidden * 4) as i64)
                    };
                    assert_eq!(rc, 0, "reference row in");
                    bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
                    let tier_a = fa_indexer_decode(&weights, il, p + r, max_ctx, &mut buf, &gpu, &mut gc).expect("decode FA");
                    if !tier_a {
                        bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden);
                    }
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            out_ref.as_mut_ptr().add(r * hidden) as *mut u8, buf.attn_out.as_ptr() as *const u8, (hidden * 4) as i64)
                    };
                    assert_eq!(rc, 0, "reference row out");
                    sel_ref.push(read_sel(&buf, p + r));
                }
                let snap_a = (kv_blocks(k_ro, &bt, b0, b1, page), kv_blocks(v_ro, &bt, b0, b1, page));
                assert!(snap_a != snap0, "control: the reference run wrote no K/V (m={m})");
                let idx_a = pool_blocks(idx_ro, &bt, b0, b1, page, IDX_ROW_ELEMS);
                // Restore the pre-run K/V; zero the index rows [p, p + m) the reference wrote (raw and pooled halves:
                // a zero pooled key scores 0 and drops its group in the sparse regime, so a rows path that scores
                // before it writes / pools the rows' index keys, or never writes them, fails below); poison
                // `buf.positions` (the per-row branch must write each row's position; the m-row branch reads only its
                // own stage positions, and its RoPE positions are checked by the bit compare of distinct rows).
                put_kv_blocks(k_mut, &bt, b0, page, &snap0.0);
                put_kv_blocks(v_mut, &bt, b0, page, &snap0.1);
                zero_pool_rows(idx_mut, &bt, p, m, page, IDX_ROW_ELEMS);
                assert!(pool_blocks(idx_ro, &bt, b0, b1, page, IDX_ROW_ELEMS) != idx_a, "control: index rows not zeroed (m={m})");
                buf.positions.copy_from_host(&[(p + 1000) as i32; 3]).unwrap();
                println!("pos_rows={p}..{} poisoned=1 idx_rows_zeroed=1", p + m - 1);
                let target = Q4eFaTarget::trunk(&weights, &gc, il).unwrap();
                let mut sel_rows: Vec<Vec<i32>> = Vec::new();
                let ld_sel = buf.qwen4exp_attn.as_ref().expect("attn scratch").ld_sel;
                let mrow = crate::model::forward::qwen4exp_attn::fa_rows_m_ok(&target, m, &buf);
                fa_indexer_rows_tap(&target, p, m, x.as_ptr(), out_rows.as_mut_ptr(), max_ctx, &mut buf, &gpu, &gc, |r, _b, sel| {
                    sel_rows.push(read_sel_ptr(sel, ld_sel, p + r));
                    Ok(())
                })
                .expect("fa_indexer_rows");
                let snap_b = (kv_blocks(k_ro, &bt, b0, b1, page), kv_blocks(v_ro, &bt, b0, b1, page));
                let nd_out = ndiff(&d2h_bits(out_ref.as_ptr(), m * hidden), &d2h_bits(out_rows.as_ptr(), m * hidden));
                assert_eq!(nd_out, 0, "ctx={ctx} layer={il} m={m} mrow={mrow}: attn_out rows differ ({nd_out})");
                assert!(snap_a.0 == snap_b.0 && snap_a.1 == snap_b.1, "ctx={ctx} layer={il} m={m}: written K/V differ");
                let idx_b = pool_blocks(idx_ro, &bt, b0, b1, page, IDX_ROW_ELEMS);
                assert!(idx_a == idx_b, "ctx={ctx} layer={il} m={m}: written index rows differ");
                assert_eq!(sel_ref, sel_rows, "ctx={ctx} layer={il} m={m}: sel rows differ");
                // Control: rows differ from each other (a constant-row bug cannot pass).
                if m >= 2 {
                    assert_ne!(d2h_bits(out_rows.as_ptr(), hidden), d2h_bits(unsafe { out_rows.as_ptr().add(hidden) }, hidden), "control: rows 0 and 1 equal");
                }
                println!("q4e_fa_rows ctx={ctx} layer={il} m={m} mrow={} ndiff=0", mrow as u8);
                sparse = (p + m).div_ceil(KPOOL) > TOP_K / KPOOL;
            }
            }
            assert_eq!(sparse, want_sparse, "ctx={ctx}: sparse regime");
            println!("RAN q4e_fa_rows ctx={ctx} sparse={} layers={} m=1..5 ndiff=0", sparse as u8, fa_layers.len());
            gc.scratch = Some(buf);
        }
    }

    /// The written part of the decode `sel` row for position `pos`: `sel[0 .. n_sel(pos, top_g))`. The select
    /// kernel leaves entries past `n_sel` unwritten and the sparse FA reads only `n_sel` entries
    /// (`esimd_attention_qwen4exp_indexer.cpp` entry contract), so the tail is stale scratch and not compared.
    fn read_sel(buf: &ScratchBuffers, pos: usize) -> Vec<i32> {
        let s = buf.qwen4exp_attn.as_ref().expect("attn scratch");
        let ns = laiath_kernels::qwen4exp_indexer::n_sel(pos, TOP_K / KPOOL);
        assert!(ns > 0 && ns <= s.ld_sel, "q4e test: n_sel({pos})={ns} outside ld_sel={}", s.ld_sel);
        let mut v = vec![0i32; ns];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr() as *mut u8, s.sel.as_ptr() as *const u8, (ns * 4) as i64);
        }
        v
    }

    /// [`read_sel`] from the row pointer `fa_indexer_rows_tap` hands its tap (the m-row stage or the decode scratch).
    fn read_sel_ptr(sel: *const i32, ld_sel: usize, pos: usize) -> Vec<i32> {
        assert!(!sel.is_null(), "q4e test: null sel row");
        let ns = laiath_kernels::qwen4exp_indexer::n_sel(pos, TOP_K / KPOOL);
        assert!(ns > 0 && ns <= ld_sel, "q4e test: n_sel({pos})={ns} outside ld_sel={ld_sel}");
        let mut v = vec![0i32; ns];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr() as *mut u8, sel as *const u8, (ns * 4) as i64);
        }
        v
    }

    /// Reference of one `hc_a` row (decode form: `ntok = 1` at row offsets).
    #[allow(clippy::too_many_arguments)]
    unsafe fn hc_a_ref(
        s: &Qwen4ExpRowsScratch, r: usize, mode: i32, blk: *const f32, p: usize, gamma: *const f32, winj: *const u16, eps: f32,
    ) {
        let (h, w) = (s.hidden, HC * s.hidden);
        let rc = unsafe {
            k5::laiath_esimd_hc_combine_norm(
                mode, s.res.as_mut_ptr().add(r * w), if blk.is_null() { blk } else { blk.add(r * h) },
                s.inj[p].as_ptr().add(r * HC), gamma, winj, s.xn.as_mut_ptr().add(r * w), std::ptr::null_mut(),
                s.inj[1 - p].as_mut_ptr().add(r * HC), 1, HC as i32, h as i32, eps)
        };
        assert_eq!(rc, 0);
    }

    /// U3: `proj_rows` / `hc_a_rows` / `hc_bcde_rows` / `ple_rows` == the decode forms run per row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn rows_primitives_equal_decode() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let (hidden, eps) = (weights.hidden_size, weights.config.rms_eps);
        // --- projections: every shexp site of every layer, and the LM head ---
        let mut dtypes = std::collections::BTreeSet::new();
        for il in 0..weights.n_layers {
            let moe = &weights.layers[il].moe;
            let ffn = weights.intermediate_size;
            let sites: [(u32, *const u8, &Option<(DeviceView<u8>, DeviceView<u8>)>, &Option<KQuantSoa>, usize, usize); 3] = [
                (moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa, ffn, hidden),
                (moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_soa, &moe.up_shexp_kq_soa, ffn, hidden),
                (moe.down_shexp_dtype, moe.down_shexp.as_ptr(), &moe.down_shexp_soa, &moe.down_shexp_kq_soa, hidden, ffn),
            ];
            for (dt, w, soa, kq, nr, nc) in sites {
                dtypes.insert(dt);
                check_proj(&gpu, dt, w, soa, kq, nr, nc, 0xC0 + il as u64, false);
            }
        }
        dtypes.insert(23);
        check_proj(&gpu, 23, weights.output.as_ptr(), &None, &None, weights.vocab_size, hidden, 0xD0, true);
        println!("RAN q4e_rows_primitives dtypes={} hc_modes=3", dtypes.len());

        // --- hc: INIT / COMBINE / NORM_ONLY + B-E ---
        let (mut s_rows, mut s_ref) = (None, None);
        Qwen4ExpRowsScratch::ensure(&mut s_rows, &gpu, hidden, M_MAX).unwrap();
        Qwen4ExpRowsScratch::ensure(&mut s_ref, &gpu, hidden, M_MAX).unwrap();
        let (mut s_rows, s_ref) = (s_rows.unwrap(), s_ref.unwrap());
        let layer = &weights.layers[0];
        let q4 = layer.qwen4exp.as_ref().expect("layer 0 qwen4exp");
        let (w_up, w_down, w_inj) = (
            q4.hc_attn_up.as_ptr() as *const u16, q4.hc_attn_down.as_ptr() as *const u16, q4.hc_attn_inject.as_ptr() as *const u16);
        let w = HC * hidden;
        for m in 1..=5usize {
            for (mode, name) in [(k5::HC_MODE_INIT, "INIT"), (k5::HC_MODE_COMBINE, "COMBINE"), (k5::HC_MODE_NORM_ONLY, "NORM_ONLY")] {
                let res0 = rand_f32(M_MAX * w, 1.0, 0xE0);
                let inj0 = rand_f32(M_MAX * HC, 0.5, 0xE1);
                for s in [&s_rows, &s_ref] {
                    s.res.copy_from_host(&res0).unwrap();
                    s.inj[0].copy_from_host(&inj0).unwrap();
                }
                let blk = up(&gpu, &rand_f32(M_MAX * hidden, 1.0, 0xE2));
                let blk_p = if mode == k5::HC_MODE_NORM_ONLY { std::ptr::null() } else { blk.as_ptr() };
                unsafe {
                    hc_a_rows(&s_rows, mode, blk_p, 0, layer.attn_norm.as_ptr(), w_inj, true, true, m, eps, 0).expect("hc_a_rows");
                    for r in 0..m {
                        hc_a_ref(&s_ref, r, mode, blk_p, 0, layer.attn_norm.as_ptr(), w_inj, eps);
                    }
                }
                for (a, b, n, what) in [
                    (&s_rows.res, &s_ref.res, m * w, "res"), (&s_rows.xn, &s_ref.xn, m * w, "xn"),
                    (&s_rows.inj[1], &s_ref.inj[1], m * HC, "inj"),
                ] {
                    assert_eq!(ndiff(&d2h_bits(a.as_ptr(), n), &d2h_bits(b.as_ptr(), n)), 0, "hc_a_rows {name} m={m} {what}");
                }
            }
            // B-E from the same xn rows.
            let xn0 = rand_f32(M_MAX * w, 1.0, 0xE3);
            for s in [&s_rows, &s_ref] {
                s.xn.copy_from_host(&xn0).unwrap();
            }
            let (out_rows, out_ref) = (up(&gpu, &vec![0.0f32; M_MAX * hidden]), up(&gpu, &vec![0.0f32; M_MAX * hidden]));
            unsafe {
                hc_bcde_rows(&s_rows, w_down, w_up, out_rows.as_mut_ptr(), m, 0).expect("hc_bcde_rows");
                for r in 0..m {
                    let wide = w as i32;
                    let (xn, lo, gate) = (s_ref.xn.as_ptr().add(r * w), s_ref.lo.as_mut_ptr().add(r * HC_LOW_RANK), s_ref.gate.as_mut_ptr().add(r * w));
                    assert_eq!(bf16w::laiath_bf16w_matvec_f32io_m(w_down, xn, lo, 1, HC_LOW_RANK as i32, wide), 0);
                    assert_eq!(k5::laiath_esimd_hc_lowrank_act(lo, std::ptr::null_mut(), HC_LOW_RANK as i32, HC as i32), 0);
                    assert_eq!(bf16w::laiath_bf16w_matvec_f32io_m(w_up, lo, gate, 1, wide, HC_LOW_RANK as i32), 0);
                    assert_eq!(k5::laiath_esimd_hc_pre(xn, gate, out_ref.as_mut_ptr().add(r * hidden), std::ptr::null_mut(), 1, HC as i32, hidden as i32), 0);
                }
            }
            assert_eq!(ndiff(&d2h_bits(out_rows.as_ptr(), m * hidden), &d2h_bits(out_ref.as_ptr(), m * hidden)), 0, "hc_bcde_rows m={m}");
        }

        // --- PLE (RT-46): from one PLE state (300-token prefill), ple_rows(m ids) vs m calls of decode's own
        // `ple_block` (one token at a time, state advancing row by row, as m decode steps do) ---
        use crate::model::forward::qwen4exp::{ple_block, Qwen4ExpDecodeScratch};
        let max_ctx = 320;
        let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        prefill_qwen4exp(&weights, &prompt(300), &mut session, &gpu, Some(&mut gc), 0).expect("prefill");
        let state_n = gc.ple_conv_state.as_ref().unwrap().len();
        let mut st0 = vec![0.0f32; state_n];
        gc.ple_conv_state.as_ref().unwrap().copy_to_host(&mut st0).unwrap();
        let (gh0, sh0) = (gc.ple_history.clone(), session.ple_history.clone());
        let res0 = rand_f32(M_MAX * w, 1.0, 0xF0);
        let toks: Vec<u32> = (0..5u32).map(|i| 2000 + i * 37).collect();
        let mut sp = None;
        Qwen4ExpRowsScratch::ensure(&mut sp, &gpu, hidden, M_MAX).unwrap();
        let mut sp = sp.unwrap();
        let mut sd = None;
        Qwen4ExpDecodeScratch::ensure(&mut sd, &gpu, hidden).unwrap();
        let mut sd = sd.unwrap();
        let g4 = weights.qwen4exp.as_ref().expect("qwen4exp globals");
        let q4p = weights.layers[QWEN4EXP_PLE_LAYER].qwen4exp.as_ref().expect("PLE layer weights");
        for m in 1..=5usize {
            let restore = |gc: &mut GpuSessionCache, session: &mut Session| {
                gc.ple_conv_state.as_ref().unwrap().copy_from_host(&st0).unwrap();
                gc.ple_history = gh0.clone();
                session.ple_history = sh0.clone();
            };
            restore(&mut gc, &mut session);
            sp.res.copy_from_host(&res0).unwrap();
            ple_rows(&weights, &toks[..m], 0, &mut session, &mut gc, &mut sp, eps, None).expect("ple_rows");
            let got_res = d2h_bits(sp.res.as_ptr(), m * w);
            let mut got_st = vec![0.0f32; state_n];
            gc.ple_conv_state.as_ref().unwrap().copy_to_host(&mut got_st).unwrap();
            let (got_gh, got_sh) = (gc.ple_history.clone(), session.ple_history.clone());
            // Reference: decode's own `ple_block`, one token per call, on the one-row decode scratch.
            restore(&mut gc, &mut session);
            let mut want_res: Vec<u32> = Vec::with_capacity(m * w);
            for r in 0..m {
                sd.res.copy_from_host(&res0[r * w..(r + 1) * w]).unwrap();
                ple_block(&weights, g4, q4p, toks[r], &mut session, &mut gc, &mut sd, eps).expect("decode ple_block");
                want_res.extend(d2h_bits(sd.res.as_ptr(), w));
            }
            let mut want_st = vec![0.0f32; state_n];
            gc.ple_conv_state.as_ref().unwrap().copy_to_host(&mut want_st).unwrap();
            assert_eq!(ndiff(&got_res, &want_res), 0, "ple_rows m={m}: res rows differ from decode ple_block");
            assert_eq!(ndiff(&got_res, &d2h_bits(up(&gpu, &res0).as_ptr(), m * w)) > 0, true, "control: PLE left the residual unchanged");
            assert!(got_st.iter().map(|f| f.to_bits()).eq(want_st.iter().map(|f| f.to_bits())), "ple_rows m={m}: conv state differs");
            assert_eq!(got_gh, gc.ple_history, "ple_rows m={m}: gc.ple_history differs");
            assert_eq!(got_sh, session.ple_history, "ple_rows m={m}: session.ple_history differs");
        }
        println!("RAN q4e_ple_rows m=1..5 ndiff=0");
    }

    /// `proj_rows` vs m calls of the decode site (`shexp_matvec` m = 1; the LM head via `quant_matvec`).
    #[allow(clippy::too_many_arguments)]
    fn check_proj(
        gpu: &GpuDevice, dt: u32, w: *const u8, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>, kq: &Option<KQuantSoa>,
        nr: usize, nc: usize, seed: u64, head: bool,
    ) {
        let x = up(gpu, &rand_f32(5 * nc, 1.0, seed));
        let y_ref = up(gpu, &vec![0.0f32; 5 * nr]);
        for r in 0..5usize {
            let rc = unsafe {
                if head {
                    crate::model::utils::quant_matvec(dt, w, &None, x.as_ptr().add(r * nc), y_ref.as_mut_ptr().add(r * nr), nr as i32, nc as i32)
                } else {
                    super::super::qwen4exp_moe::shexp_matvec(
                        gpu, dt, w, soa, kq, x.as_ptr().add(r * nc), y_ref.as_mut_ptr().add(r * nr), 1, nr as i32, nc as i32)
                }
            };
            assert_eq!(rc, 0, "decode site dtype {dt}");
        }
        let want = d2h_bits(y_ref.as_ptr(), 5 * nr);
        assert!(want.iter().any(|&v| v != 0), "control: decode output zero (dtype {dt})");
        for m in 1..=5usize {
            let y = up(gpu, &vec![0.0f32; 5 * nr]);
            unsafe { proj_rows(gpu, dt, w, soa, kq, x.as_ptr(), y.as_mut_ptr(), m as i32, nr as i32, nc as i32) }
                .unwrap_or_else(|e| panic!("proj_rows dtype {dt} m={m}: {e}"));
            assert_eq!(ndiff(&d2h_bits(y.as_ptr(), m * nr), &want[..m * nr]), 0, "proj_rows dtype {dt} {nr}x{nc} m={m}");
        }
    }
}
