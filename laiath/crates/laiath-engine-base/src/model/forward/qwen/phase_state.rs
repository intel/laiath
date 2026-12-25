// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Shared per-thread state for the Qwen forward phases.
//!
//! Issue #643. The forward path needs three RAII / thread_local
//! channels that cross phase boundaries: DFlash hidden-state extraction
//! (set_extract_layers / take_extracted_hidden), per-layer dump tag
//! (set_dump_tag / dump_tag), and the fused-MoE bf16 per-token I/O gate
//! (MoeBf16IoGuard / moe_bf16_io_ok). They live here so every phase
//! sibling (prefill, decode, batched_decode, verify, streaming, ...)
//! can reach the same slot — fragmenting the TLS would break the
//! contract that one decode_step / fast_batched_verify call sees its
//! own `set_extract_layers` configuration.

#![cfg(feature = "sycl")]

use std::cell::RefCell;
use laiath_kernels::gpu::DeviceBuffer;

thread_local! {
    pub(crate) static EXTRACT_LAYERS: RefCell<Option<Vec<usize>>> = const { RefCell::new(None) };
    /// GPU-resident tap-capture target (see `set_extract_layers_gpu`). Set
    /// alongside `EXTRACT_LAYERS`; the two are always installed/cleared
    /// together. Holds a raw, non-owning device pointer into a buffer the
    /// caller (DSpark driver / `run_dspark_speculative_qwen`) owns for the
    /// whole forward call this hook is active around.
    pub(crate) static EXTRACT_GPU_TARGET: RefCell<Option<ExtractGpuTarget>> = const { RefCell::new(None) };
    /// N-session batched sibling of `EXTRACT_GPU_TARGET` — one target per
    /// co-batched session, index-aligned with `batched_verify_n_sessions_
    /// m_qwen`'s `tokens_per_session`/`sessions`/`gpu_caches` (DFlash2
    /// real-batching gap B1). Installed/cleared together with
    /// `EXTRACT_LAYERS` by `set_extract_layers_gpu_bf16_batched`, exactly as
    /// the solo `EXTRACT_GPU_TARGET` is. Mutually exclusive with
    /// `EXTRACT_GPU_TARGET` in practice (solo vs. batched callers never
    /// overlap), but both are cleared by `clear_extract_layers()` so a
    /// stale batched target can never leak into a later solo call.
    pub(crate) static EXTRACT_GPU_TARGETS_BATCHED: RefCell<Option<Vec<ExtractGpuTarget>>> = const { RefCell::new(None) };
    /// Filename tag for per-layer hidden dumps. decode_step_impl and
    /// fast_batched_verify both read this and append it to
    /// `hidden_after_layer_XX{tag}.npy`. Empty = no tag. Used by the
    /// layer-by-layer divergence hunt: the golden driver bumps the tag to
    /// `_step0`, `_step1`, ... between decode_step_fast calls; the batched
    /// driver sets it to `_tok0`, `_tok1`, ... per token row in the dump.
    pub(crate) static DUMP_TAG: RefCell<String> = const { RefCell::new(String::new()) };
    /// Gate for the fused MoE kernel's per-token bf16 I/O path at seq_len > 1.
    /// Set true by `fast_batched_verify` (which populates scratch2_bf16 for
    /// all M tokens before calling moe_forward). Default false means prefill
    /// and the legacy seq>1 callers (who don't populate scratch2_bf16) stick
    /// with f32 MoE + post-sync — bit-identical to the pre-change behavior.
    pub(crate) static MOE_BF16_IO_OK: RefCell<bool> = const { RefCell::new(false) };
    /// Set by `gdn::gdn_forward` to record whether the last call took the
    /// bf16 prefill path (which leaves the pre-conv channels-first values in
    /// `qkv_conv_bf16`, NOT the f32 `qkv_conv`). The cold-prefill caller reads
    /// this immediately after gdn_forward to choose the bf16-input conv-state
    /// save (`laiath_gdn_save_conv_state_bf16` reading qkv_conv_bf16) over the
    /// f32 save — so we never reconstruct the full seq*qkv_dim f32 buffer just
    /// to read its last `conv_pad` columns (the dominant bf16 prefill-TTFT
    /// regression). Reset false at every gdn_forward entry.
    pub(crate) static GDN_BF16_PREFILL_RAN: RefCell<bool> = const { RefCell::new(false) };
    /// Set by `gdn::gdn_forward` when the f32 forward/no-state path ran the
    /// fused prep kernel (`laiath_esimd_gdn_prep_f32`), which wrote the new
    /// conv history into `conv_state_new` (with history: in place into
    /// `conv_state_gpu` plus a device copy into `conv_state_new`) and did NOT fill the f32
    /// `qkv_conv`. The callers skip their `laiath_gdn_save_conv_state` read of
    /// `qkv_conv` when this is true. Reset false at every gdn_forward entry.
    pub(crate) static GDN_PREP_FUSED_SAVED_CONV: RefCell<bool> = const { RefCell::new(false) };
    /// Set by `moe_forward_qwen` when its per-token fused arm wrote the MoE
    /// output to `moe_accum_bf16` only (the bf16-out arm: `seq_len == 1` or
    /// `bf16_io_ok`), leaving f32 `moe_accum` unwritten. Reset false at every
    /// `moe_forward_qwen` entry. Prefill callers, whose residual reads the f32
    /// `moe_accum`, sync bf16 -> f32 when this is true (a 1-token prefill chunk).
    pub(crate) static MOE_BF16_OUT_RAN: RefCell<bool> = const { RefCell::new(false) };
}

/// True when the per-token fused MoE arm writes its output to the bf16
/// accumulator only: the bf16 I/O arm is selected (`seq_len == 1` or
/// `bf16_io_ok`) and the `moe_accum_bf16` buffer exists.
pub(crate) fn moe_fused_bf16_out(seq_len: usize, bf16_io_ok: bool, has_accum_bf16: bool) -> bool {
    (seq_len == 1 || bf16_io_ok) && has_accum_bf16
}

/// Record whether the last `moe_forward_qwen` wrote its output to bf16 only.
pub(crate) fn set_moe_bf16_out_ran(v: bool) {
    MOE_BF16_OUT_RAN.with(|c| *c.borrow_mut() = v);
}

/// Read and clear the bf16-out flag of the last `moe_forward_qwen`.
pub(crate) fn take_moe_bf16_out_ran() -> bool {
    MOE_BF16_OUT_RAN.with(|c| std::mem::replace(&mut *c.borrow_mut(), false))
}

/// Record whether the last `gdn_forward` already wrote `conv_state_new`
/// through the fused f32 prep kernel.
pub(crate) fn set_gdn_prep_fused_saved_conv(v: bool) {
    GDN_PREP_FUSED_SAVED_CONV.with(|c| *c.borrow_mut() = v);
}

/// True if the last `gdn_forward` wrote `conv_state_new` itself (fused f32
/// prep); the f32 `qkv_conv` was not filled, so the caller must skip its save.
pub(crate) fn gdn_prep_fused_saved_conv() -> bool {
    GDN_PREP_FUSED_SAVED_CONV.with(|c| *c.borrow())
}

/// Record whether the last `gdn_forward` took the bf16 prefill path.
pub(crate) fn set_gdn_bf16_prefill_ran(v: bool) {
    GDN_BF16_PREFILL_RAN.with(|c| *c.borrow_mut() = v);
}

/// True if the last `gdn_forward` ran the bf16 prefill path (qkv_conv_bf16
/// holds the pre-conv values; the f32 qkv_conv was NOT reconstructed).
pub(crate) fn gdn_bf16_prefill_ran() -> bool {
    GDN_BF16_PREFILL_RAN.with(|c| *c.borrow())
}

/// Temporarily enable the fused MoE bf16 per-token I/O path. The guard
/// resets to false on drop so prefill / decode_step_impl (which share the
/// same thread_local) aren't affected. RAII avoids accidental state leak
/// on error paths. Opt-in from fast_batched_verify when
/// `LAIATH_BATCHED_MOE_BF16=1` — otherwise the M>1 path stays on f32+sync.
pub(crate) struct MoeBf16IoGuard;
impl MoeBf16IoGuard {
    pub(crate) fn new() -> Self {
        MOE_BF16_IO_OK.with(|v| *v.borrow_mut() = true);
        Self
    }
}
impl Drop for MoeBf16IoGuard {
    fn drop(&mut self) {
        MOE_BF16_IO_OK.with(|v| *v.borrow_mut() = false);
    }
}

pub(crate) fn moe_bf16_io_ok() -> bool {
    MOE_BF16_IO_OK.with(|v| *v.borrow())
}

/// Set the dump filename tag (read by `LAIATH_DUMP_DECODE` /
/// `LAIATH_DUMP_BATCHED_VERIFY` hooks in forward.rs). Empty = no tag.
pub fn set_dump_tag(tag: &str) {
    DUMP_TAG.with(|t| *t.borrow_mut() = tag.to_string());
}

pub(crate) fn dump_tag() -> String {
    DUMP_TAG.with(|t| t.borrow().clone())
}

/// ADR-016 Change 1: the tap-capture destination is either the legacy F32
/// buffer (DSpark/DFlash1 — bit-identical, unchanged) or a BF16 buffer
/// (DFlash2's `thc_gpu`, written directly in BF16 via the same
/// `laiath_f32_to_bf16` cast `dflash.rs`'s old `tcat_bf16` used to apply at
/// read time — bit-exact by construction, just moved to write time).
pub(crate) enum ExtractGpuDst {
    F32(*mut f32),
    Bf16(*mut u16),
}

/// GPU-resident tap-capture target installed by `set_extract_layers_gpu`
/// (F32) or `set_extract_layers_gpu_bf16` (BF16). `dst` points at row 0 of
/// a `[max_ctx, n_extract*hidden]` buffer (non-owning — the caller's
/// `DeviceBuffer` must outlive every forward call this is installed
/// across); `dst_row_start` is the row this forward call's captures begin
/// writing at (local row `r` of the call lands at absolute row
/// `dst_row_start + r`).
pub(crate) struct ExtractGpuTarget {
    dst: ExtractGpuDst,
    dst_row_start: usize,
}

/// Install the GPU-resident tap-capture hook for the next prefill/decode/
/// verify forward call. Each matching layer's post-FFN-residual hidden
/// state is written DIRECTLY into `dst_ptr`'s buffer via device-to-device
/// copy (see `capture_tap_gpu`) — no host round trip. `dst_ptr` + the
/// buffer it points into are owned by the caller (the DSpark driver) for
/// the lifetime of the call this is installed around; `dst_row_start` is
/// where this call's own rows (0..rows) land within that buffer.
///
/// Replaces the old copy-to-host `EXTRACTED_HIDDEN`/`take_extracted_hidden`
/// path — ADR-008's DSpark round loop was its only real consumer, and it
/// no longer needs a host-side copy (see `spec_decode/dspark.rs`).
pub fn set_extract_layers_gpu(layers: &[usize], dst_ptr: *mut f32, dst_row_start: usize) {
    EXTRACT_LAYERS.with(|el| *el.borrow_mut() = Some(layers.to_vec()));
    EXTRACT_GPU_TARGET.with(|t| {
        *t.borrow_mut() = Some(ExtractGpuTarget { dst: ExtractGpuDst::F32(dst_ptr), dst_row_start })
    });
}

/// ADR-016 Change 1: BF16 sibling of `set_extract_layers_gpu`, for
/// DFlash2's `thc_gpu` (which is now allocated as a `[max_ctx,
/// n_extract*hidden]` BF16 buffer instead of F32 — see
/// `spec_decode/dspark.rs::alloc_thc_gpu_bf16`). Each captured row is cast
/// F32→BF16 via `laiath_f32_to_bf16` at write time (see `capture_tap_gpu`)
/// instead of the old read-time cast into `dflash.rs`'s deleted
/// `tcat_bf16` scratch — bit-exact, same kernel, same rounding.
pub fn set_extract_layers_gpu_bf16(layers: &[usize], dst_ptr: *mut u16, dst_row_start: usize) {
    EXTRACT_LAYERS.with(|el| *el.borrow_mut() = Some(layers.to_vec()));
    EXTRACT_GPU_TARGET.with(|t| {
        *t.borrow_mut() = Some(ExtractGpuTarget { dst: ExtractGpuDst::Bf16(dst_ptr), dst_row_start })
    });
}

/// Clear the tap-capture hook installed by `set_extract_layers_gpu`. Call
/// once the forward pass it was installed around has returned — the
/// capture writes land directly in the caller's GPU buffer during the
/// call itself, so there is nothing left to drain here.
pub fn clear_extract_layers() {
    EXTRACT_LAYERS.with(|el| *el.borrow_mut() = None);
    EXTRACT_GPU_TARGET.with(|t| *t.borrow_mut() = None);
    EXTRACT_GPU_TARGETS_BATCHED.with(|t| *t.borrow_mut() = None);
}

/// N-session batched sibling of `set_extract_layers_gpu_bf16` (DFlash2
/// real-batching, Gap B1). `targets[i] = (dst_ptr, dst_row_start)` is
/// session `i`'s own `thc_gpu` buffer + row offset — index-aligned with
/// `batched_verify_n_sessions_m_qwen`'s `tokens_per_session`/`sessions`/
/// `gpu_caches`/`slots` (the same order `dflash2_verify_step_batched`
/// builds its per-session vectors in). Each session owns a distinct
/// `thc_gpu` buffer (unlike MTP's shared-per-slot scratch), so — unlike the
/// solo hook, which has exactly one `(dst_ptr, dst_row_start)` pair for the
/// whole call — this needs one pair per co-batched session.
pub fn set_extract_layers_gpu_bf16_batched(layers: &[usize], targets: &[(*mut u16, usize)]) {
    EXTRACT_LAYERS.with(|el| *el.borrow_mut() = Some(layers.to_vec()));
    let list: Vec<ExtractGpuTarget> = targets
        .iter()
        .map(|&(dst_ptr, dst_row_start)| ExtractGpuTarget { dst: ExtractGpuDst::Bf16(dst_ptr), dst_row_start })
        .collect();
    EXTRACT_GPU_TARGETS_BATCHED.with(|t| *t.borrow_mut() = Some(list));
}

/// Write one tap capture directly into the installed `EXTRACT_GPU_TARGET`
/// buffer via row-strided device-to-device copies. `src` holds `rows`
/// contiguous rows of `hidden` F32 elements each (the forward pass's
/// `buf.hidden`); `li` is this tap's column-block index (this layer's
/// position within the `layers` list passed to `set_extract_layers_gpu`)
/// and `n_extract` is that list's length (`layers.len()`), together giving
/// the destination row stride `n_extract * hidden` and column offset
/// `li * hidden` — matching `DFlashWeights.fc`'s expected
/// `[ctx, n_extract*hidden]` layout (`model/drafts/dflash.rs`).
///
/// Enqueued async on the GPU's in-order queue (no per-row `.wait()`) —
/// mirrors the established many-small-d2d-copies pattern already used by
/// `session_cache.rs`'s MoE expert-gather; the next kernel that reads the
/// destination buffer (`dflash_forward`'s fc matmul) is ordered after
/// these by the same in-order queue, so no extra sync is required here.
/// No-op if no target is installed (extraction not requested).
pub(crate) fn capture_tap_gpu(
    li: usize,
    n_extract: usize,
    hidden: usize,
    rows: usize,
    src: &DeviceBuffer<f32>,
) {
    EXTRACT_GPU_TARGET.with(|t| {
        let target = t.borrow();
        let Some(tgt) = target.as_ref() else { return };
        let row_stride = n_extract * hidden;
        match tgt.dst {
            ExtractGpuDst::F32(dst_ptr) => {
                let row_bytes = (hidden * std::mem::size_of::<f32>()) as i64;
                for r in 0..rows {
                    // SAFETY: src has `rows` rows of `hidden` f32 each
                    // (caller contract); dst_ptr's buffer has `>=
                    // dst_row_start + rows` rows of `n_extract * hidden`
                    // f32 each (DSpark driver's `max_ctx` sizing — see
                    // `spec_decode/dspark.rs::alloc_thc_gpu`).
                    let src_ptr = unsafe { src.as_ptr().add(r * hidden) } as *const u8;
                    let dst_row = tgt.dst_row_start + r;
                    let dst = unsafe { dst_ptr.add(dst_row * row_stride + li * hidden) } as *mut u8;
                    unsafe {
                        let _ = laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(dst, src_ptr, row_bytes);
                    }
                }
            }
            ExtractGpuDst::Bf16(dst_ptr) => {
                // ADR-016 Change 1: cast at write time (K2 strided cast, n_avg = 1 equals
                // `laiath_f32_to_bf16` bit for bit), one launch for all `rows` rows.
                let dst = unsafe { dst_ptr.add(tgt.dst_row_start * row_stride + li * hidden) };
                unsafe {
                    let _ = laiath_kernels::elementwise::laiath_f32_to_bf16_strided(
                        src.as_ptr(), 0, dst, row_stride as i32, hidden as i32, rows as i32, 1,
                    );
                }
            }
        }
    });
}

/// DFlash2 capture of a strided source (qwen4moe): `rows` rows at `src` with row stride `src_row_stride` f32
/// (0 = contiguous `n_avg*hidden`), each `bf16(mean over n_avg streams of hidden)`, written into column block
/// `li` of the installed BF16 target (row stride `n_extract*hidden`). One K2 launch. No-op without a target;
/// errors when the installed target is F32 (the qwen4moe capture is BF16 only).
pub(crate) fn capture_tap_gpu_strided(
    li: usize,
    n_extract: usize,
    hidden: usize,
    row0: usize,
    rows: usize,
    src: *const f32,
    src_row_stride: usize,
    n_avg: usize,
) -> anyhow::Result<()> {
    EXTRACT_GPU_TARGET.with(|t| {
        let target = t.borrow();
        let Some(tgt) = target.as_ref() else { return Ok(()) };
        let ExtractGpuDst::Bf16(dst_ptr) = tgt.dst else {
            anyhow::bail!("capture_tap_gpu_strided: F32 capture target is not supported");
        };
        let row_stride = n_extract * hidden;
        let dst = unsafe { dst_ptr.add((tgt.dst_row_start + row0) * row_stride + li * hidden) };
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16_strided(
                src, src_row_stride as i32, dst, row_stride as i32, hidden as i32, rows as i32, n_avg as i32,
            )
        };
        if rc != 0 {
            anyhow::bail!("laiath_f32_to_bf16_strided failed rc={rc} (li={li} rows={rows} n_avg={n_avg})");
        }
        Ok(())
    })
}

/// N-session batched sibling of `capture_tap_gpu` (DFlash2 real-batching,
/// Gap B1). `src` holds `n * m` rows of `hidden` F32 elements each, laid out
/// session-major (`batched_verify_n_sessions_m_qwen`'s row layout: session
/// `i`'s `m` rows occupy `src[i*m .. (i+1)*m]` — see that function's
/// `flat_tokens`/`hidden_host` construction). Each session `i` is captured
/// into `EXTRACT_GPU_TARGETS_BATCHED`'s `i`-th target independently, exactly
/// as `capture_tap_gpu` captures a single session's `m` rows into the solo
/// `EXTRACT_GPU_TARGET`. No-op if no batched target is installed.
pub(crate) fn capture_tap_gpu_batched(
    li: usize,
    n_extract: usize,
    hidden: usize,
    n: usize,
    m: usize,
    src: &DeviceBuffer<f32>,
) {
    EXTRACT_GPU_TARGETS_BATCHED.with(|t| {
        let targets = t.borrow();
        let Some(list) = targets.as_ref() else { return };
        debug_assert_eq!(
            list.len(), n,
            "capture_tap_gpu_batched: {} installed targets but n={n} sessions",
            list.len(),
        );
        let row_stride = n_extract * hidden;
        for (i, tgt) in list.iter().enumerate().take(n) {
            match tgt.dst {
                ExtractGpuDst::F32(dst_ptr) => {
                    let row_bytes = (hidden * std::mem::size_of::<f32>()) as i64;
                    for r in 0..m {
                        let src_ptr = unsafe { src.as_ptr().add((i * m + r) * hidden) } as *const u8;
                        let dst_row = tgt.dst_row_start + r;
                        let dst = unsafe { dst_ptr.add(dst_row * row_stride + li * hidden) } as *mut u8;
                        unsafe {
                            let _ = laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(dst, src_ptr, row_bytes);
                        }
                    }
                }
                ExtractGpuDst::Bf16(dst_ptr) => {
                    for r in 0..m {
                        let src_ptr = unsafe { src.as_ptr().add((i * m + r) * hidden) };
                        let dst_row = tgt.dst_row_start + r;
                        let dst = unsafe { dst_ptr.add(dst_row * row_stride + li * hidden) };
                        unsafe {
                            let _ = laiath_kernels::elementwise::laiath_f32_to_bf16(
                                src_ptr, dst, hidden as i32,
                            );
                        }
                    }
                }
            }
        }
    });
}

/// GPU-resident GDN state checkpoint for speculative decoding rollback.
/// Holds DeviceBuffer copies of all GDN recurrent + conv1d state.
pub struct GpuGdnCheckpoint {
    pub pos: usize,
    pub gdn_states: Vec<DeviceBuffer<f32>>,
    pub gdn_conv_states: Vec<DeviceBuffer<f32>>,
    // DEBUG (default-off, LAIATH_GDN_CKPT_BF16=1): live bf16 shadow snapshots.
    // When populated, restore_gdn restores these DIRECTLY instead of re-deriving
    // bf16 from f32 — so the golden_mtp_ar probe reproduces the LIVE bf16 conv
    // state real verify reads (via rollback_gdn_to_committed), not truncate(f32).
    pub gdn_states_bf16: Vec<DeviceBuffer<u16>>,
    pub gdn_conv_states_bf16: Vec<DeviceBuffer<u16>>,
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    // Host-only: the tap-capture hook lives in thread_local state; null device
    // pointers are stored but never dereferenced here. Cleared at the end so
    // the thread-local is restored (safe under --test-threads=1).
    #[test]
    fn wp22a2_set_extract_layers_gpu_installs_f32_target() {
        clear_extract_layers();
        set_extract_layers_gpu(&[3, 7, 11], std::ptr::null_mut::<f32>(), 5);
        EXTRACT_LAYERS.with(|el| {
            assert_eq!(el.borrow().as_deref(), Some(&[3usize, 7, 11][..]));
        });
        EXTRACT_GPU_TARGET.with(|t| {
            let b = t.borrow();
            let tgt = b.as_ref().expect("target installed");
            assert_eq!(tgt.dst_row_start, 5);
            assert!(matches!(tgt.dst, ExtractGpuDst::F32(p) if p.is_null()));
        });
        clear_extract_layers();
        EXTRACT_LAYERS.with(|el| assert!(el.borrow().is_none()));
        EXTRACT_GPU_TARGET.with(|t| assert!(t.borrow().is_none()));
    }

    /// H3: the bf16-out arm is taken at seq_len 1 or with bf16 I/O, only when
    /// the bf16 accumulator exists; the flag is read once (take clears it).
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn moe_bf16_out_flag_copies_only_when_bf16_out_arm_ran() {
        assert!(moe_fused_bf16_out(1, false, true));
        assert!(moe_fused_bf16_out(4, true, true));
        assert!(!moe_fused_bf16_out(2, false, true));
        assert!(!moe_fused_bf16_out(1, false, false));
        assert!(!moe_fused_bf16_out(4, true, false));

        set_moe_bf16_out_ran(false);
        assert!(!take_moe_bf16_out_ran(), "no bf16-out arm: no copy");
        set_moe_bf16_out_ran(true);
        assert!(take_moe_bf16_out_ran(), "bf16-out arm ran: copy");
        assert!(!take_moe_bf16_out_ran(), "take clears the flag");
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use laiath_kernels::gpu::GpuDevice;

    const HIDDEN: usize = 4;

    fn bf16_of(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    /// `capture_tap_gpu`, F32 destination: rows land at `dst_row_start + r`, column block `li`,
    /// every other element of the `[max_ctx, n_extract*hidden]` buffer keeps its sentinel; with no
    /// target installed the call is a no-op. The thread-local is cleared at the end.
    #[test]
    fn wp28f2_capture_tap_gpu_f32_writes_row_strided_block() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let (n_extract, rows, li, start, max_ctx) = (2usize, 2usize, 1usize, 1usize, 4usize);
        let stride = n_extract * HIDDEN;
        let src = gpu.alloc::<f32>(rows * HIDDEN).unwrap();
        let src_h: Vec<f32> = (0..rows * HIDDEN).map(|i| 1.0 + i as f32).collect();
        src.copy_from_host(&src_h).unwrap();
        let dst = gpu.alloc::<f32>(max_ctx * stride).unwrap();
        dst.copy_from_host(&vec![-1.0f32; max_ctx * stride]).unwrap();

        clear_extract_layers();
        capture_tap_gpu(li, n_extract, HIDDEN, rows, &src);
        let mut out = vec![0f32; max_ctx * stride];
        dst.copy_to_host(&mut out).unwrap();
        assert!(out.iter().all(|v| *v == -1.0), "no target installed: dst untouched");

        set_extract_layers_gpu(&[3, 7], dst.as_mut_ptr(), start);
        capture_tap_gpu(li, n_extract, HIDDEN, rows, &src);
        clear_extract_layers();
        dst.copy_to_host(&mut out).unwrap();
        let mut want = vec![-1.0f32; max_ctx * stride];
        for r in 0..rows {
            for c in 0..HIDDEN {
                want[(start + r) * stride + li * HIDDEN + c] = src_h[r * HIDDEN + c];
            }
        }
        assert_eq!(out, want);
    }

    /// `capture_tap_gpu`, BF16 destination: the F32 -> bf16 cast writes the same rows/columns
    /// (small integers are exactly representable, so the bits are the top half of the f32).
    #[test]
    fn wp28f2_capture_tap_gpu_bf16_casts_into_row_block() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let (n_extract, rows, li, start, max_ctx) = (2usize, 2usize, 0usize, 2usize, 4usize);
        let stride = n_extract * HIDDEN;
        let src = gpu.alloc::<f32>(rows * HIDDEN).unwrap();
        let src_h: Vec<f32> = (0..rows * HIDDEN).map(|i| 1.0 + i as f32).collect();
        src.copy_from_host(&src_h).unwrap();
        let dst = gpu.alloc::<u16>(max_ctx * stride).unwrap();
        dst.copy_from_host(&vec![0xFFFFu16; max_ctx * stride]).unwrap();

        set_extract_layers_gpu_bf16(&[3, 7], dst.as_mut_ptr(), start);
        capture_tap_gpu(li, n_extract, HIDDEN, rows, &src);
        clear_extract_layers();
        let mut out = vec![0u16; max_ctx * stride];
        dst.copy_to_host(&mut out).unwrap();
        let mut want = vec![0xFFFFu16; max_ctx * stride];
        for r in 0..rows {
            for c in 0..HIDDEN {
                want[(start + r) * stride + li * HIDDEN + c] = bf16_of(src_h[r * HIDDEN + c]);
            }
        }
        assert_eq!(out, want);
    }

    /// `capture_tap_gpu_batched`: session `i` of `n` takes rows `i*m..(i+1)*m` of the session-major
    /// source into its own buffer at its own `dst_row_start` - one session with a BF16 target
    /// (installed via the public setter), one with an F32 target (pushed to the thread-local directly);
    /// with no batched target installed the call is a no-op.
    #[test]
    fn wp28f2_capture_tap_gpu_batched_routes_each_session() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let (n_extract, n, m, li, max_ctx) = (1usize, 2usize, 2usize, 0usize, 4usize);
        let stride = n_extract * HIDDEN;
        let src = gpu.alloc::<f32>(n * m * HIDDEN).unwrap();
        let src_h: Vec<f32> = (0..n * m * HIDDEN).map(|i| 1.0 + i as f32).collect();
        src.copy_from_host(&src_h).unwrap();
        let dst_bf = gpu.alloc::<u16>(max_ctx * stride).unwrap();
        dst_bf.copy_from_host(&vec![0xFFFFu16; max_ctx * stride]).unwrap();
        let dst_f32 = gpu.alloc::<f32>(max_ctx * stride).unwrap();
        dst_f32.copy_from_host(&vec![-1.0f32; max_ctx * stride]).unwrap();

        clear_extract_layers();
        capture_tap_gpu_batched(li, n_extract, HIDDEN, n, m, &src);
        let mut out_f = vec![0f32; max_ctx * stride];
        dst_f32.copy_to_host(&mut out_f).unwrap();
        assert!(out_f.iter().all(|v| *v == -1.0), "no batched target installed: no-op");

        set_extract_layers_gpu_bf16_batched(&[5], &[(dst_bf.as_mut_ptr(), 0)]);
        EXTRACT_GPU_TARGETS_BATCHED.with(|t| {
            t.borrow_mut().as_mut().unwrap().push(ExtractGpuTarget {
                dst: ExtractGpuDst::F32(dst_f32.as_mut_ptr()),
                dst_row_start: 2,
            });
        });
        capture_tap_gpu_batched(li, n_extract, HIDDEN, n, m, &src);
        clear_extract_layers();

        let mut out_b = vec![0u16; max_ctx * stride];
        dst_bf.copy_to_host(&mut out_b).unwrap();
        dst_f32.copy_to_host(&mut out_f).unwrap();
        let mut want_b = vec![0xFFFFu16; max_ctx * stride];
        let mut want_f = vec![-1.0f32; max_ctx * stride];
        for r in 0..m {
            for c in 0..HIDDEN {
                want_b[r * stride + c] = bf16_of(src_h[(0 * m + r) * HIDDEN + c]);
                want_f[(2 + r) * stride + c] = src_h[(1 * m + r) * HIDDEN + c];
            }
        }
        assert_eq!(out_b, want_b, "session 0 -> bf16 buffer rows 0..m");
        assert_eq!(out_f, want_f, "session 1 -> f32 buffer rows 2..2+m");
    }
}
