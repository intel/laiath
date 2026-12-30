// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Always-on dense MLP component, shared by Gemma 4 and Qwen3.8-27B-Dense
//! (ADR-007).
//!
//! Sibling to `attention.rs` and `moe.rs` — represents one layer-level
//! component. In Gemma 4 every layer has BOTH a dense MLP and an MoE
//! block running in parallel on the same residual; the MLP is NOT a
//! fused shared-expert (which is why it lives in its own module rather
//! than inside `moe.rs`). In Qwen3.8-27B-Dense the dense MLP is the
//! layer's ONLY FFN — there is no MoE block at all.
//!
//! Tensor shapes (Gemma 4 26B-A4B, all Q8_0 in the unsloth UD-Q4_K_M GGUF):
//!   gate: [hidden=2816, intermediate=2112]
//!   up:   [hidden=2816, intermediate=2112]
//!   down: [intermediate=2112, hidden=2816]
//!
//! Tensor shapes (Qwen3.8-27B-Dense, Q4_K/Q4_K/Q6_K):
//!   gate: [hidden=5120, intermediate=17408]
//!   up:   [hidden=5120, intermediate=17408]
//!   down: [intermediate=17408, hidden=5120]
//!
//! Activation: Gemma 4 uses `gelu_pytorch_tanh`, applied as
//! `gate * gelu_tanh(up)` (matches vLLM's `gelu_and_mul` /
//! `get_act_and_mul_fn("gelu_tanh")`). Qwen3.8-27B-Dense uses plain SwiGLU,
//! `silu(gate) * up` (ADR-007 §4.4) — the standard Qwen dense-FFN
//! activation, distinct from Gemma's GeGLU.
//!
//! Output buffer: Gemma 4 writes to `buf.shared_down` because its caller
//! still has post-MLP norms + MoE-branch merge logic to run afterward
//! (`forward/gemma4/layer.rs`). Qwen3.8-27B-Dense has no such follow-up —
//! its FFN call site (`ffn_forward`) is a drop-in replacement for
//! `moe_forward`, whose contract is "read `buf.scratch2`, write
//! `buf.moe_accum`" (`prefill.rs:1112-1137`) — so the dense path writes
//! directly to `buf.moe_accum` instead.
//!
//! Scratch reuse: `MoeConfig.shared_intermediate` is overwritten by
//! `from_gguf` to each arch's dense-FFN intermediate width (Gemma:
//! `dense_mlp_intermediate` = 2112; Qwen3.8-27B-Dense: the synthesized
//! placeholder's `shared_intermediate` = `feed_forward_length` = 17408),
//! so the existing `ScratchBuffers.shared_{gate_out, up_out, act, down}`
//! buffers are sized correctly for either arch's dense MLP without any
//! scratch-allocation change. Neither arch has a shared expert in its MoE
//! branch (Gemma has none; Qwen3.8-27B-Dense has no MoE branch at all), so
//! reusing those slots costs nothing.

#![cfg(feature = "sycl")]

use anyhow::Result;
use std::sync::atomic::{AtomicU64, Ordering};
use laiath_kernels::gpu::GpuDevice;

use super::super::config::ModelArch;
use super::super::weights::{DenseMlpWeights, KQuantSoa, LayerWeights, ModelWeights};
use super::super::forward::ScratchBuffers;
use super::super::forward::gemma4::prefill_dense_m_bucket;
use super::super::utils::{
    quant_matvec_batched_soa_kq, quant_matvec_batched_soa_kq_no_onednn, quant_matvec_bf16in_kq_m,
};

/// ADR-007 Phase 5: decode (`m<=64`) dense-FFN matvec fast path switch. The
/// pre-existing scalar `quant_matvec_batched_soa_kq` path (`m>64` gate in
/// `utils.rs`) never routes decode's `m=1` dense-FFN through an ESIMD kernel, costing
/// ~285x per-token vs the GDN/FA layers in the same model. Originally two
/// kernel-reuse variants (`a`/`b`) were A/B'd here; `b` (fused MoE-shexp
/// kernels) was dropped after benchmarking showed statistically tied
/// throughput with `a` (chunked `quant_matvec_bf16in_kq_m`) — `a` is simpler
/// (no bf16-accumulator zero+sync+backsync dance), keeps f32 down-projection
/// precision (b's kernel natively outputs bf16), and needs no special-casing
/// for the `LAIATH_DUMP_DENSE_FFN_RAW` debug-dump path (b's fused gate+up+
/// SwiGLU call makes the intermediate gate_out/up_out unobtainable). Opt-out:
/// enabled by default (unset or any value other than `"0"`); set
/// `LAIATH_DENSE_FFN_M64=0` to force the scalar path, matching this
/// codebase's other opt-out switches (e.g. `LAIATH_GDN_PREFILL_BF16`,
/// `LAIATH_MTP_FAST_DRAFT`). The env var is read once and cached
/// (`OnceLock`) since it cannot change within a process lifetime.
pub(crate) fn dense_ffn_m64_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LAIATH_DENSE_FFN_M64").ok().as_deref() != Some("0")
    })
}

/// Cached the same way as `dense_ffn_m64_enabled` — read once per process,
/// since these debug switches can't change within a process lifetime either
/// and are checked on the hot decode path.
fn dense_ffn_dump_raw_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| laiath_diag::diag_env!("LAIATH_DUMP_DENSE_FFN_RAW").is_ok())
}

/// Fused SwiGLU + ffn_down-input Hadamard rotate (`laiath_esimd_swiglu_hadamard_rotate`)
/// on the Qwen35Dense prefill FFN. Opt-out: on unless `LAIATH_SWIGLU_HAD_FUSED=0`
/// (then the `laiath_esimd_swiglu` + `laiath_esimd_hadamard_rotate_oop` chain runs).
fn swiglu_had_fused_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LAIATH_SWIGLU_HAD_FUSED").ok().as_deref() != Some("0"))
}

fn dense_ffn_dbg_dispatch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| laiath_diag::diag_env!("LAIATH_DBG_DISPATCH").is_ok())
}

/// Chunked wrapper around `quant_matvec_bf16in_kq_m`, which caps at `m<=32`
/// internally. Each row's output is independent, so splitting `m` into
/// `<=32`-row calls is bit-safe (never changes any output vs one larger call
/// at the same m-band) — it just lets this fast path serve the full `m<=64`
/// dense-FFN band in a bounded number of dispatches.
#[inline]
unsafe fn quant_matvec_bf16in_kq_chunked(
    dtype: u32,
    kq_soa: &Option<KQuantSoa>,
    input: *const u16,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
    m: i32,
) -> i32 {
    // 32, or ROW_INVARIANT_MAX_M (i32::MAX, FIX16-K: was 128) inside a
    // RowInvariantMultiM verify (S3 KD: one grid-split launch for the whole
    // m_total, so this loop runs once there).
    let chunk_cap: i32 = super::super::utils::multi_m_dispatch_cap() as i32;
    let row_bytes_in = (ncols as usize) * std::mem::size_of::<u16>();
    let row_bytes_out = (nrows as usize) * std::mem::size_of::<f32>();
    let mut done: i32 = 0;
    while done < m {
        let chunk_m = (m - done).min(chunk_cap);
        let rc = unsafe {
            quant_matvec_bf16in_kq_m(
                dtype,
                kq_soa,
                (input as *const u8).add(done as usize * row_bytes_in) as *const u16,
                (output as *mut u8).add(done as usize * row_bytes_out) as *mut f32,
                nrows,
                ncols,
                chunk_m,
            )
        };
        if rc != 0 {
            return rc;
        }
        done += chunk_m;
    }
    0
}

/// Variant `a`: chunked generic bf16in ESIMD matvec (`quant_matvec_bf16in_kq_m`,
/// already used by GDN/FA layers) for gate/up/down, with a bf16 shadow
/// inserted for the SwiGLU output (down's input). `down_out_ptr` is the
/// caller-computed destination (`buf.moe_accum` for Qwen dense, `buf.shared_down`
/// for Gemma 4), unchanged from the scalar path.
unsafe fn run_dense_ffn_variant_a(
    mlp: &DenseMlpWeights,
    buf: &mut ScratchBuffers,
    hidden: usize,
    intermediate: usize,
    m: usize,
    down_out_ptr: *mut f32,
) -> i32 {
    use crate::model::bf16_act;

    let mh = m * hidden;
    let mi = m * intermediate;

    bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, mh);
    let input_bf16 = buf.scratch2_bf16.as_ref().unwrap().as_ptr();

    let rc = unsafe {
        quant_matvec_bf16in_kq_chunked(
            mlp.gate_dtype, &mlp.gate_kq_soa,
            input_bf16, buf.shared_gate_out.as_mut_ptr(),
            intermediate as i32, hidden as i32, m as i32,
        )
    };
    if rc != 0 { return rc; }

    let rc = unsafe {
        quant_matvec_bf16in_kq_chunked(
            mlp.up_dtype, &mlp.up_kq_soa,
            input_bf16, buf.shared_up_out.as_mut_ptr(),
            intermediate as i32, hidden as i32, m as i32,
        )
    };
    if rc != 0 { return rc; }

    let rc = unsafe {
        laiath_kernels::elementwise::laiath_esimd_swiglu(
            buf.shared_gate_out.as_ptr(), buf.shared_up_out.as_ptr(),
            buf.shared_act.as_mut_ptr(), mi as i32,
        )
    };
    if rc != 0 { return rc; }

    bf16_act::f32_to_bf16(&buf.shared_act, buf.shared_act_bf16.as_ref().unwrap(), mi);
    let act_bf16 = buf.shared_act_bf16.as_ref().unwrap().as_ptr();

    unsafe {
        quant_matvec_bf16in_kq_chunked(
            mlp.down_dtype, &mlp.down_kq_soa,
            act_bf16, down_out_ptr,
            hidden as i32, intermediate as i32, m as i32,
        )
    }
}

/// Attempts the dense-FFN `m<=64` fast path (on by default; disabled via
/// `LAIATH_DENSE_FFN_M64=0`). Returns `Ok(true)` if it ran successfully
/// (caller should return), `Ok(false)` if preconditions were not met or the
/// kernel call failed (caller falls through to the existing scalar path for
/// the WHOLE `m`, never partially applied).
fn try_dense_ffn_m64_fast_path(
    mlp: &DenseMlpWeights,
    buf: &mut ScratchBuffers,
    hidden: usize,
    intermediate: usize,
    m: usize,
    down_out_ptr: *mut f32,
    is_qwen_dense: bool,
) -> bool {
    // FIX16-K: with RI on, any m (ROW_INVARIANT_MAX_M = i32::MAX, was 128).
    let m_cap = if super::super::utils::row_invariant_multi_m() {
        super::super::utils::ROW_INVARIANT_MAX_M
    } else {
        64
    };
    if !dense_ffn_m64_enabled() || m == 0 || m > m_cap {
        return false;
    }
    // H-2: the fast path always calls `laiath_esimd_swiglu` (Qwen's plain
    // SwiGLU), but Gemma 4 needs GeGLU with swapped operands (see the
    // scalar path below). Express the intent explicitly rather than
    // relying on the incidental dtype mismatch (Gemma 4's Q8_0 gate/up
    // failing the `gate_dtype == 12` check below) to exclude it.
    if !is_qwen_dense {
        return false;
    }
    // down_dtype accepts both Q6_K (14) and Q4_K (12): this Q4_K_M GGUF
    // mixes down-projection precision per layer (the standard llama.cpp
    // Q4_K_M scheme upgrades some layers' down_proj to Q6_K) — exactly
    // half of this model's 64 layers use each. `quant_matvec_bf16in_kq_m`
    // already dispatches on `down_dtype` generically, so narrowing to
    // `==14` only left the other half of the layers on the slow scalar
    // path for no reason.
    if !(mlp.gate_dtype == 12 && mlp.up_dtype == 12 && matches!(mlp.down_dtype, 12 | 14)) {
        return false;
    }
    if mlp.gate_kq_soa.is_none() || mlp.up_kq_soa.is_none() || mlp.down_kq_soa.is_none() {
        return false;
    }
    if buf.scratch2_bf16.is_none() || buf.shared_act_bf16.is_none() {
        return false;
    }
    // H-1: under the GDN bf16 residual-carrier config (`stage3_fadonor &&
    // LAIATH_GDN_PREFILL_BF16_RESIDUAL`, default ON — scratch.rs:1009,1023,
    // 1162), `buf.scratch2` / `buf.shared_act` can be shrunk to a 1-element
    // placeholder because the real data lives in their bf16 shadows instead.
    // `run_dense_ffn_variant_a` reads the f32 `scratch2` unconditionally
    // (`sync_to_bf16`), so without this guard it would silently read/convert
    // garbage past the 1-element allocation instead of falling back.
    if buf.scratch2.len() < m * hidden || buf.shared_act.len() < m * intermediate {
        return false;
    }
    // Release capacity check (whole-m fall through, same contract as above):
    // `shared_act_bf16` holds `shared_act_bf16_rows(unused_seq)` rows.
    if buf.shared_act_bf16.as_ref().map_or(0, |b| b.len()) < m * intermediate {
        return false;
    }
    if dense_ffn_dump_raw_enabled() {
        return false;
    }

    let dbg = dense_ffn_dbg_dispatch_enabled();

    let rc = unsafe { run_dense_ffn_variant_a(mlp, buf, hidden, intermediate, m, down_out_ptr) };

    if rc != 0 {
        if dbg {
            eprintln!("[dispatch] dense_ffn_m64 rc={rc} m={m} hidden={hidden} intermediate={intermediate} — falling back to scalar path");
        }
        return false;
    }
    if m > 64 {
        DENSE_FFN_FAST_WIDE_FIRED.fetch_add(1, Ordering::Relaxed);
    }
    if dbg {
        eprintln!("[dispatch] dense_ffn_m64 FIRED m={m} hidden={hidden} intermediate={intermediate}");
    }
    true
}

/// Count of dense-FFN fast-path launches with m > 64 (RowInvariantMultiM wide verify).
static DENSE_FFN_FAST_WIDE_FIRED: AtomicU64 = AtomicU64::new(0);

/// Number of fired dense-FFN fast-path calls with m > 64 since process start.
pub fn dense_ffn_fast_fired_wide() -> u64 {
    DENSE_FFN_FAST_WIDE_FIRED.load(Ordering::Relaxed)
}

/// C-ROT / C-ROTBUF: rotate `rows x width` f32 activations from `src` into
/// `ScratchBuffers.rot` with the out-of-place K3 (one read of `src`, one write of
/// `rot`; no d2d copy) and return its pointer (the matmuls read it; the source stays
/// unrotated for residual / non-rotated readers).
/// `perm` = `Some((hd, nk, rep))` for the `gdn_v_grouped` `ssm_out` input.
pub(crate) fn rotate_into_scratch(
    h: &super::super::hadamard::HadamardDevice,
    buf: &mut ScratchBuffers,
    src: *const f32,
    rows: usize,
    width: usize,
    perm: Option<(usize, usize, usize)>,
    gpu: &GpuDevice,
) -> Result<*const f32> {
    buf.ensure_rot(gpu, rows, width)?;
    let dst = buf.rot.as_ref().expect("rot ensured").as_mut_ptr();
    // 12-10 S1 item B: the fused prefill add+rms_norm+cast+rotate kernel already wrote
    // exactly this rotation (same src, dst, rows, width, no perm). The token is
    // one-shot: any rotate call consumes it, so a later call always rotates.
    let pre = PREROT.with(|c| c.take());
    if perm.is_none() && pre == Some((src as usize, dst as usize, rows, width)) {
        return Ok(dst as *const f32);
    }
    // This rotate rewrites `rot`: an item C seed on it is stale.
    #[cfg(feature = "sycl")]
    super::super::utils::clear_ptq1_0_seeded();
    unsafe { h.rotate_into(src, dst, rows, width, false, perm)? };
    Ok(dst as *const f32)
}

thread_local! {
    /// 12-10 S1 item B: `(src, rot, rows, width)` of a rotation the fused prefill
    /// kernel `laiath_esimd_add_rms_norm_hadamard` already wrote into `buf.rot`.
    static PREROT: std::cell::Cell<Option<(usize, usize, usize, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Record that `buf.rot` holds `rotate(src)` for `rows x width` (set right after the
/// fused prefill kernel; consumed by the next [`rotate_into_scratch`] call).
pub(crate) fn set_prerotated(src: *const f32, rot: *const f32, rows: usize, width: usize) {
    PREROT.with(|c| c.set(Some((src as usize, rot as usize, rows, width))));
}

/// Drop any pending pre-rotation token (a non-`rotate_into_scratch` writer of
/// `buf.rot`, or prefill entry / exit).
pub(crate) fn clear_prerotated() {
    PREROT.with(|c| c.set(None));
    // Any `buf.rot` writer that drops the pre-rotation also drops the item C seed.
    #[cfg(feature = "sycl")]
    super::super::utils::clear_ptq1_0_seeded();
}

/// Run the dense MLP for `seq_len` tokens.
///
/// On entry: `buf.scratch2` holds the pre-MLP-norm input (the caller
/// applied the arch's pre-FFN norm to populate it — Gemma's `ffn_norm` or
/// Qwen's `post_attention_norm`).
/// On exit: Gemma 4 writes `buf.shared_down` (shape `[seq_len, hidden]`),
/// ready to merge with the MoE branch's output via elementwise add.
/// Qwen3.8-27B-Dense writes `buf.moe_accum` directly (see module docs) —
/// its caller (`ffn_forward`) needs no further merge step.
pub(crate) fn dense_mlp_forward(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: Option<usize>,
) -> Result<()> {
    dense_mlp_forward_at(layer, weights, buf, seq_len, gpu, layer_idx, 0)
}

/// [`dense_mlp_forward`] over `seq_len` rows starting at row `row0` of `buf.scratch2`
/// (input) and `buf.moe_accum` (output). WP-S1q2b: lets the rotated batched forward
/// chunk more than 64 rows (PTQ1_0 K1m is row-invariant only up to 64 rows) without
/// copying. `row0 == 0` is exactly the unchunked call; `row0 > 0` skips the dtype-12
/// fast path (it reads `scratch2` from row 0).
pub(crate) fn dense_mlp_forward_at(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: Option<usize>,
    row0: usize,
) -> Result<()> {
    // GeGLU/SwiGLU live in `elementwise` (Stage B.2 binding), not `elementwise_q4_0`.
    use laiath_kernels::elementwise::{laiath_esimd_geglu, laiath_esimd_swiglu};

    let mlp = layer
        .dense_mlp
        .as_ref()
        .expect("layer must have dense_mlp populated");

    let is_qwen_dense = matches!(weights.config.arch_tag(), ModelArch::Qwen35Dense);
    // MiniCPM5 leading dense blocks: SwiGLU into `moe_accum` like Qwen35Dense (the
    // layer has no MoE branch to merge), width `dense_ffn_intermediate`.
    let is_minicpm5 = matches!(weights.config.arch_tag(), ModelArch::MiniCpm5);
    let swiglu_to_accum = is_qwen_dense || is_minicpm5;

    let hidden = weights.hidden_size;
    let intermediate = if is_qwen_dense {
        weights.config.moe().shared_intermediate
    } else if is_minicpm5 {
        weights.config.dense_ffn_intermediate
    } else {
        let intermediate = weights.config.gemma4().dense_mlp_intermediate;
        debug_assert_eq!(intermediate, weights.config.moe().shared_intermediate,
            "MoeConfig.shared_intermediate must mirror Gemma4Config.dense_mlp_intermediate \
             (set in ModelConfig::from_gguf)");
        intermediate
    };

    // out = act @ mlp.down.T destination — Gemma 4 writes `shared_down`
    // (post-MLP merge with the MoE branch still to come); Qwen3.8-27B-Dense
    // writes `moe_accum` directly (no MoE branch, no merge step). Computed
    // early so both the ADR-007 Phase 5 fast path below and the scalar path
    // (step 4) share it.
    let down_out_ptr = if swiglu_to_accum {
        // SAFETY: the caller sized `moe_accum` for `row0 + seq_len` rows.
        unsafe { buf.moe_accum.as_mut_ptr().add(row0 * hidden) }
    } else {
        buf.shared_down.as_mut_ptr()
    };

    // ADR-007 Phase 5: decode/small-prefill (`m<=64`) dense-FFN fast path,
    // on by default (disable via `LAIATH_DENSE_FFN_M64=0`). Falls through to
    // the existing scalar path below (unchanged) when off, ineligible, or
    // the kernel call fails.
    // Inside a RowInvariantMultiM verify (S3 KD) the rows are the verify's own
    // m_total (`shared_act_bf16` sized by `shared_act_bf16_rows`): no prefill bucketing.
    let m_bucket = if super::super::utils::row_invariant_multi_m() {
        seq_len
    } else {
        prefill_dense_m_bucket(seq_len)
    };
    if row0 == 0 && try_dense_ffn_m64_fast_path(mlp, buf, hidden, intermediate, m_bucket, down_out_ptr, is_qwen_dense) {
        return Ok(());
    }
    // FIX16-K Goal 6 (C-RILIFT, DA-23): the scalar path below is not
    // row-invariant above 64 rows (`quant_matvec_batched_soa_kq` at the bucketed
    // m; its oneDNN arm is now off in RI scope, leaving a per-token launch loop),
    // so a fast path declined inside RowInvariantMultiM is an error, never a
    // silent fallback.
    // PTQ1_0 (143) gate/up/down at m <= 64 is exempt: there the path below is
    // row-invariant and fast (bucket == m; `ptq1_0_matvec_batched` runs the
    // multi-row K1m, rows bit-identical to the decode K1; per-row rotate and
    // fused SwiGLU+rotate), i.e. the same kernels decode_step_fast runs at m=1.
    let ptq1_0_ri_ok = seq_len <= 64
        && mlp.gate_dtype == 143 && mlp.up_dtype == 143 && mlp.down_dtype == 143;
    // A Gemma 4 batched verify / draft (G4BatchScope) is exempt too: there every
    // dense matvec below is one m-grid launch over all rows or an error
    // (`mgrid_scope_route`), never a per-row loop, and the GeGLU is elementwise.
    let g4_batch_ok = super::super::utils::in_g4_batch_scope();
    if super::super::utils::row_invariant_multi_m() && !ptq1_0_ri_ok && !g4_batch_ok {
        return Err(anyhow::anyhow!(
            "dense_mlp layer {}: RowInvariantMultiM fast path declined at m={seq_len} \
             (no row-invariant scalar fallback)",
            layer_idx.map(|l| l.to_string()).unwrap_or_else(|| "?".into())
        ));
    }

    // C-ROT: gate + up share one rotated copy of the post-norm input (one rotation per input).
    let normed_ptr = match weights.hadamard.as_ref() {
        Some(h) => { let src = unsafe { buf.scratch2.as_ptr().add(row0 * hidden) }; rotate_into_scratch(h, buf, src, prefill_dense_m_bucket(seq_len), hidden, None, gpu)? }
        None => unsafe { buf.scratch2.as_ptr().add(row0 * hidden) },
    };

    // -------------------------------------------------------------------
    // 1. gate = x @ mlp.gate.T   →  [seq, intermediate]
    // -------------------------------------------------------------------
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            mlp.gate_dtype,
            mlp.gate.as_ptr(),
            &mlp.gate_soa,
            &mlp.gate_kq_soa,
            normed_ptr,
            buf.shared_gate_out.as_mut_ptr(),
            prefill_dense_m_bucket(seq_len) as i32,
            intermediate as i32,
            hidden as i32,
            gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("dense_mlp gate proj failed (rc={rc})")); }

    // -------------------------------------------------------------------
    // 2. up = x @ mlp.up.T   →  [seq, intermediate]
    // -------------------------------------------------------------------
    // normed_ptr is unchanged since the gate GEMM read it at the same m/k: let the PTQ1_0
    // K2 entry reuse its bf16 X stage (no-op for other dtypes / m <= 64 / RI).
    let up_reuse = mlp.gate_dtype == 143 && mlp.up_dtype == 143;
    let rc = unsafe {
        let call = || quant_matvec_batched_soa_kq(
            mlp.up_dtype,
            mlp.up.as_ptr(),
            &mlp.up_soa,
            &mlp.up_kq_soa,
            normed_ptr,
            buf.shared_up_out.as_mut_ptr(),
            prefill_dense_m_bucket(seq_len) as i32,
            intermediate as i32,
            hidden as i32,
            gpu,
        );
        if up_reuse { super::super::utils::with_ptq1_0_x_reuse(call) } else { call() }
    };
    if rc != 0 { return Err(anyhow::anyhow!("dense_mlp up proj failed (rc={rc})")); }

    // -------------------------------------------------------------------
    // 3. act = activation(gate, up)   →  [seq, intermediate]
    //    Qwen3.8-27B-Dense: SwiGLU, `laiath_esimd_swiglu(gate, up, dst)`
    //    computes `dst = silu(gate) * up`.
    //    Gemma 4: GeGLU. Stage B.2's `laiath_esimd_geglu(A, B, dst)`
    //    computes `dst = A * gelu_tanh(B)`. vLLM's GeluAndMul does
    //    `gelu(x[:d]) * x[d:]` where x[:d] is gate (shard 0) and x[d:]
    //    is up (shard 1) — i.e., `out = gelu(gate) * up`. To get that
    //    from the kernel we swap: pass up_out as A (multiplier) and
    //    gate_out as B (gelu input).
    // -------------------------------------------------------------------
    // Sanity check: the GEMMs above dispatch at the bucketed M
    // (`prefill_dense_m_bucket(seq_len)`), so the caller's scratch alloc
    // must cover at least that many rows or those GEMMs would read/write
    // OOB. The activation kernel below processes only the raw (unbucketed)
    // `seq_len * intermediate` elements, which is harmless on its own —
    // this assertion exists purely to catch a future drift between the
    // bucketed-M GEMM dispatch and the allocated scratch capacity.
    debug_assert!(
        prefill_dense_m_bucket(seq_len) * intermediate <= buf.shared_gate_out.len(),
        "dense_mlp: bucketed M ({}) * intermediate ({intermediate}) exceeds \
         shared_gate_out capacity ({}) — scratch alloc must be sized to \
         prefill_dense_m_bucket(seq_len)",
        prefill_dense_m_bucket(seq_len), buf.shared_gate_out.len(),
    );

    // ADR-007 Phase 4 bring-up (task #45): dump the raw gate-proj/up-proj
    // substage buffers BEFORE the activation call, not after. Under
    // in-place SwiGLU aliasing (`dense_act_aliases_gate`, scratch.rs),
    // `shared_gate_out`'s post-SwiGLU contents are the activation output,
    // not the true gate-proj values — dumping after the call would read
    // corrupted data regardless of arch, so this ordering is required
    // (not merely a nicety) rather than gated on aliasing being active.
    // Gated on `LAIATH_DUMP_DENSE_FFN_RAW=<dir>` AND a real `layer_idx`
    // (callers that don't track one, e.g. the Gemma 4 decode/batched paths,
    // pass `None` and this is a no-op for them — Gemma 4 already has its
    // own `dump_buf_main_pl_inter` mechanism on the main prefill path).
    if let (Some(il), Ok(dir)) = (layer_idx, laiath_diag::diag_env!("LAIATH_DUMP_DENSE_FFN_RAW")) {
        std::fs::create_dir_all(&dir).ok();
        gpu.sync();
        let shape = [seq_len, intermediate];
        let mut gate_h = vec![0.0f32; seq_len * intermediate];
        buf.shared_gate_out.copy_to_host(&mut gate_h).ok();
        crate::model::utils::save_npy(&std::path::Path::new(&dir).join(format!("layer_{il:02}_ffn_gate_out.npy")), &gate_h, &shape);
        let mut up_h = vec![0.0f32; seq_len * intermediate];
        buf.shared_up_out.copy_to_host(&mut up_h).ok();
        crate::model::utils::save_npy(&std::path::Path::new(&dir).join(format!("layer_{il:02}_ffn_up_out.npy")), &up_h, &shape);
    }

    // Fused SwiGLU + ffn_down-input rotate (kernel_optimizer run
    // laiath_swiglu_hadamard_fuse_s1perf_prefill_r8): one launch reads gate/up and
    // writes `rot` directly, bit-identical to steps 3 + C-ROT below. `shared_act`
    // is not written on this path; its only other readers are the
    // LAIATH_DUMP_DENSE_FFN_RAW dump and the MiniCPM5 m-grid down GEMM, both
    // excluded here. rc != 0 (unknown width, etc.) falls back to the chain.
    let fused_rot: Option<*const f32> = match weights.hadamard.as_ref() {
        Some(h) if is_qwen_dense && !is_minicpm5 && swiglu_had_fused_enabled() && !dense_ffn_dump_raw_enabled() => {
            let rows = prefill_dense_m_bucket(seq_len);
            buf.ensure_rot(gpu, rows, intermediate)?;
            let dst = buf.rot.as_ref().expect("rot ensured").as_mut_ptr();
            clear_prerotated(); // this launch overwrites `rot`
            // 12-10 S1 item C: also write the down GEMM's bf16 X stage (prefill LGRF arm only).
            let stage = if mlp.down_dtype == 143 {
                super::super::utils::ptq1_0_stage_block(dst, rows, hidden, intermediate)
            } else {
                None
            };
            let rc = unsafe {
                h.swiglu_rotate_into(
                    buf.shared_gate_out.as_ptr(),
                    buf.shared_up_out.as_ptr(),
                    dst,
                    stage.map_or(std::ptr::null_mut(), |s| s.0),
                    rows,
                    intermediate,
                )
            };
            if rc == 0 {
                if let Some((xb, arena_gen)) = stage {
                    super::super::utils::seed_ptq1_0_stage(dst, rows, intermediate, xb, arena_gen);
                }
                Some(dst as *const f32)
            } else {
                None
            }
        }
        _ => None,
    };

    let rc = if fused_rot.is_some() { 0 } else { unsafe {
        if swiglu_to_accum {
            // Bucketed M (not raw `seq_len`): the gate/up-proj GEMMs above
            // (steps 1-2) dispatch at `prefill_dense_m_bucket(seq_len)`
            // rows, writing that many rows into `shared_gate_out`/
            // `shared_up_out`. Under in-place SwiGLU aliasing
            // (`dense_act_aliases_gate`, scratch.rs), `shared_act` shares
            // `shared_gate_out`'s memory, so every bucket-tail row the GEMM
            // wrote must also be consumed here — otherwise the unconsumed
            // tail rows retain stale gate-proj values instead of SwiGLU
            // output, which the down-proj GEMM (step 4, also bucketed)
            // then reads as garbage input for those tail rows.
            laiath_esimd_swiglu(
                buf.shared_gate_out.as_ptr(),
                buf.shared_up_out.as_ptr(),
                buf.shared_act.as_mut_ptr(),
                (prefill_dense_m_bucket(seq_len) * intermediate) as i32,
            )
        } else {
            laiath_esimd_geglu(
                buf.shared_up_out.as_ptr(),    // A — multiplied as-is
                buf.shared_gate_out.as_ptr(),  // B — fed to gelu_tanh
                buf.shared_act.as_mut_ptr(),
                (seq_len * intermediate) as i32,
            )
        }
    } };
    if rc != 0 { return Err(anyhow::anyhow!("dense_mlp activation failed (rc={rc})")); }

    // Dump the post-activation buffer right after it's computed (see the
    // gate/up dump above, moved BEFORE the activation call for the same
    // reason: `shared_act` must be read here, immediately after step 3,
    // before anything else can retire it).
    if let (Some(il), Ok(dir)) = (layer_idx, laiath_diag::diag_env!("LAIATH_DUMP_DENSE_FFN_RAW")) {
        std::fs::create_dir_all(&dir).ok();
        gpu.sync();
        let shape = [seq_len, intermediate];
        let mut act_h = vec![0.0f32; seq_len * intermediate];
        buf.shared_act.copy_to_host(&mut act_h).ok();
        crate::model::utils::save_npy(&std::path::Path::new(&dir).join(format!("layer_{il:02}_ffn_act_out.npy")), &act_h, &shape);
    }

    // -------------------------------------------------------------------
    // 4. out = act @ mlp.down.T   →  [seq, hidden]
    //    MiniCPM5 skips the oneDNN arm: at its K=8192 -> N=2048 shape the
    //    oneDNN GEMM output differs bit-wise between identical requests, which
    //    breaks greedy byte-equality; the per-token SOA path is bit-stable.
    // -------------------------------------------------------------------
    // C-ROT: ffn_down input R17408 (out-of-place rotate into `rot`; `shared_act` stays untouched).
    let down_in_ptr = match (fused_rot, weights.hadamard.as_ref()) {
        (Some(rot), _) => rot,
        (None, Some(h)) => { let src = buf.shared_act.as_ptr(); rotate_into_scratch(h, buf, src, prefill_dense_m_bucket(seq_len), intermediate, None, gpu)? }
        (None, None) => buf.shared_act.as_ptr(),
    };
    let down_gemm = if is_minicpm5 {
        quant_matvec_batched_soa_kq_no_onednn
    } else {
        quant_matvec_batched_soa_kq
    };
    // WP-PF4: minicpm5 only; one m-grid launch over the bucketed rows, else today's call.
    let mgrid_done = is_minicpm5 && unsafe {
        crate::model::utils::quant_matvec_mgrid_f32(
            crate::model::utils::MgridSite::DenseDown,
            mlp.down_dtype,
            &mlp.down_kq_soa,
            buf.shared_act.as_ptr(),
            down_out_ptr,
            hidden as i32,
            intermediate as i32,
            prefill_dense_m_bucket(seq_len) as i32,
        )
    };
    if !mgrid_done {
    let rc = unsafe {
        down_gemm(
            mlp.down_dtype,
            mlp.down.as_ptr(),
            &mlp.down_soa,
            &mlp.down_kq_soa,
            down_in_ptr,
            down_out_ptr,
            prefill_dense_m_bucket(seq_len) as i32,
            hidden as i32,
            intermediate as i32,
            gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("dense_mlp down proj failed (rc={rc})")); }
    }

    Ok(())
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22d1_dense_ffn_fast_fired_wide_reads_counter() {
        // Counter-reader: equals the static, and is stable absent a fire.
        let a = dense_ffn_fast_fired_wide();
        assert_eq!(a, DENSE_FFN_FAST_WIDE_FIRED.load(Ordering::Relaxed));
        DENSE_FFN_FAST_WIDE_FIRED.fetch_add(1, Ordering::Relaxed);
        assert_eq!(dense_ffn_fast_fired_wide(), a + 1);
        DENSE_FFN_FAST_WIDE_FIRED.fetch_sub(1, Ordering::Relaxed);
        assert_eq!(dense_ffn_fast_fired_wide(), a);
    }
}
