// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Step-1 BF16-activation simulation gate.
//!
//! Runtime switch (env var `LAIATH_BF16_ACT`) that, when set, inserts an
//! in-place fp32 -> bf16 -> fp32 round-trip on every activation buffer after
//! its producing kernel. Numerically equivalent to storing the buffer in
//! bf16 (bf16 rounding is idempotent). KV cache writes are also gated so the
//! host-side `Vec<f32>` K/V behave as bf16 at read-back time.
//!
//! When the switch is off, `maybe_roundtrip*` are no-ops — no kernel is
//! submitted, so the switch-off code path is bit-identical to the prior
//! main binary.
//!
//! Part of the four-stage migration documented in
//! `.laiath/tasks/04-21-bf16-activation-pipeline/prd.md`:
//!   1. round-trip probe (this module)
//!   2. rewrite each kernel to take bf16* I/O
//!   3. drop round-trips per-kernel as they land
//!   4. all kernels bf16 — this module becomes a no-op and can be deleted
//!
//! The gate is read once at first call; setting / unsetting `LAIATH_BF16_ACT`
//! mid-process has no effect.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicI8, Ordering};

// int4-pure port: route through elementwise_q4_0 which holds the bf16 FFI
// bindings the pure-Q4_0 forward path needs. Aliased to `elementwise` so the
// body of this file matches the qwen reference unchanged.
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::DeviceBuffer;
// -1 = not initialized, 0 = off, 1 = on. Controls whether decode_step skips
// the post-output_norm f32 hidden-state D->H copy. Set to 1 by callers that
// don't consume `hidden_state` (i.e. MTP is off). When set in combination
// with the bf16 path, the `sync_from_bf16(scratch)` and `hidden_out` D->H
// are BOTH skipped and the LM head reads bf16 scratch directly via
// `quant_matvec_bf16in`.
static SKIP_MTP_HIDDEN_STATE: AtomicI8 = AtomicI8::new(-1);

/// BF16 activation is unconditionally enabled. The f32 fallback path is
/// retained for diagnostic use but never triggered in normal operation.
#[inline(always)]
pub fn is_enabled() -> bool {
    true
}

/// Whether LAIATH_SKIP_MTP_HIDDEN is set. Callers that don't consume
/// `ForwardResult.hidden_state` (e.g. the bench and openai-API decode loops
/// which only call `decode_step` when MTP is disabled) should set this so
/// `decode_step` can skip the post-output_norm sync + D->H and let the LM
/// head read the bf16 scratch directly when bf16_act is on. Cached after
/// first read.
pub fn skip_mtp_hidden() -> bool {
    match SKIP_MTP_HIDDEN_STATE.load(Ordering::Relaxed) {
        1 => true,
        0 => false,
        _ => {
            let v = std::env::var("LAIATH_SKIP_MTP_HIDDEN")
                .map(|s| !matches!(s.as_str(), "" | "0" | "false" | "False"))
                .unwrap_or(false);
            SKIP_MTP_HIDDEN_STATE.store(i8::from(v), Ordering::Relaxed);
            if v {
                eprintln!(
                    "[forward] LAIATH_SKIP_MTP_HIDDEN=1 — decode_step skips \
                     final sync_from_bf16 + 8KB hidden_state D->H; LM head \
                     reads bf16 scratch directly (MTP path disabled)."
                );
            }
            v
        }
    }
}

/// Round-39: relaxed-parity gate. When LAIATH_SKIP_ROUNDTRIP=1, all
/// maybe_roundtrip / maybe_roundtrip_ptr calls become no-ops globally.
/// Saves ~1.5-2.0s/iter at 16K (eliminates 222 calls × ~9ms each on the
/// in-place f32->bf16->f32 simulation kernel). Output remains coherent
/// because most downstream consumers do their own bf16 truncation
/// (sync_to_bf16, oneDNN bf16-input internal staging, etc).
#[inline]
fn roundtrip_skip() -> bool {
    static CACHE: AtomicI8 = AtomicI8::new(-1);
    match CACHE.load(Ordering::Relaxed) {
        1 => true,
        0 => false,
        _ => {
            let v = std::env::var("LAIATH_SKIP_ROUNDTRIP")
                .map(|s| !matches!(s.as_str(), "" | "0" | "false" | "False"))
                .unwrap_or(false);
            CACHE.store(i8::from(v), Ordering::Relaxed);
            if v {
                eprintln!("[forward] LAIATH_SKIP_ROUNDTRIP=1 — bf16_act::maybe_roundtrip calls become no-ops (relaxed parity).");
            }
            v
        }
    }
}

/// Whether every `maybe_roundtrip*` call is a no-op (switch off or
/// `LAIATH_SKIP_ROUNDTRIP=1`). Fused kernels that drop a round-trip point
/// between two producers gate on this to stay bit-identical to the chain.
#[inline]
pub fn roundtrip_is_noop() -> bool {
    !is_enabled() || roundtrip_skip()
}

/// Round-trip the first `n` elements of a `DeviceBuffer<f32>` in place.
/// No-op when the switch is off.
#[inline]
pub fn maybe_roundtrip(buf: &DeviceBuffer<f32>, n: usize) {
    if !is_enabled() || n == 0 || roundtrip_skip() {
        return;
    }
    let rc = unsafe { elementwise::laiath_bf16_roundtrip(buf.as_mut_ptr(), n as i32) };
    if rc != 0 {
        eprintln!("[forward] bf16_roundtrip returned {rc} for n={n}");
    }
}

/// Round-trip `n` elements starting at a raw pointer (for offset-into-buffer
/// cases like per-token KV writes). No-op when the switch is off.
#[inline]
pub fn maybe_roundtrip_ptr(ptr: *mut f32, n: usize) {
    if !is_enabled() || n == 0 || roundtrip_skip() {
        return;
    }
    let rc = unsafe { elementwise::laiath_bf16_roundtrip(ptr, n as i32) };
    if rc != 0 {
        eprintln!("[forward] bf16_roundtrip_ptr returned {rc} for n={n}");
    }
}

/// Step-2 helper: f32 -> bf16 bulk copy. `src` and `dst` must refer to
/// distinct device allocations (no in-place conversion). Panics on kernel
/// failure since f32<->bf16 conversion is trivial and cannot fail on valid
/// inputs.
#[inline]
pub fn f32_to_bf16(src: &DeviceBuffer<f32>, dst: &DeviceBuffer<u16>, n: usize) {
    if n == 0 { return; }
    let rc = unsafe {
        elementwise::laiath_esimd_f32_to_bf16_copy(src.as_ptr(), dst.as_mut_ptr(), n as i32)
    };
    assert_eq!(rc, 0, "f32_to_bf16 failed: rc={rc}, n={n}");
}

/// Step-2 helper: bf16 -> f32 bulk copy.
#[inline]
pub fn bf16_to_f32(src: &DeviceBuffer<u16>, dst: &DeviceBuffer<f32>, n: usize) {
    if n == 0 { return; }
    let rc = unsafe {
        elementwise::laiath_esimd_bf16_to_f32_copy(src.as_ptr(), dst.as_mut_ptr(), n as i32)
    };
    assert_eq!(rc, 0, "bf16_to_f32 failed: rc={rc}, n={n}");
}

/// Step-2 sync helper used at helper-boundary points where the bf16 shadow
/// is the canonical storage but the helper (gdn/fa/moe) still operates on
/// the f32 buffer. Copies `src_bf16 -> dst_f32` when the shadow is
/// allocated (i.e. bf16_act is on). No-op otherwise.
#[inline]
pub fn sync_from_bf16(src_bf16: &Option<DeviceBuffer<u16>>, dst_f32: &DeviceBuffer<f32>, n: usize) {
    if let Some(b) = src_bf16.as_ref() {
        bf16_to_f32(b, dst_f32, n);
    }
}

/// Mirror of `sync_from_bf16`: copies `src_f32 -> dst_bf16` when the shadow
/// is allocated. Used after helpers write to the f32 buffer to propagate
/// the result back to the bf16 canonical.
#[inline]
pub fn sync_to_bf16(src_f32: &DeviceBuffer<f32>, dst_bf16: &Option<DeviceBuffer<u16>>, n: usize) {
    if let Some(b) = dst_bf16.as_ref() {
        f32_to_bf16(src_f32, b, n);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use laiath_kernels::gpu::GpuDevice;

    /// `maybe_roundtrip_ptr` (@115): 1 + 2^-20 is not representable in bf16 and rounds to 1.0
    /// on device, unless the process-wide `LAIATH_SKIP_ROUNDTRIP` gate is on (then unchanged).
    /// n == 0 is an early return. The gate caches in a static (W2-GLOBAL): the @59/@88 closure
    /// rows are RESIDUE, the gate is only read here via `roundtrip_skip()`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22b1_maybe_roundtrip_ptr_rounds_to_bf16() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let v = 1.0f32 + 2f32.powi(-20);
        let buf = gpu.alloc::<f32>(4).unwrap();
        buf.copy_from_host(&[v; 4]).unwrap();
        maybe_roundtrip_ptr(buf.as_mut_ptr(), 0);
        let mut out = [0f32; 4];
        buf.copy_to_host(&mut out).unwrap();
        assert_eq!(out, [v; 4], "n=0 must not touch the buffer");
        maybe_roundtrip_ptr(buf.as_mut_ptr(), 4);
        buf.copy_to_host(&mut out).unwrap();
        let want = if roundtrip_skip() { v } else { 1.0f32 };
        assert_eq!(out, [want; 4]);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use laiath_kernels::gpu::GpuDevice;

    /// `skip_mtp_hidden`: a cached 1 / 0 is returned as is; an uninitialised cache (-1) is
    /// filled from `LAIATH_SKIP_MTP_HIDDEN` ("1" -> true, "0" -> false). The module-private
    /// cache and the env var are restored at the end (W2-GLOBAL: local reset, same test).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28i1_skip_mtp_hidden_cache_and_env() {
        let saved_state = SKIP_MTP_HIDDEN_STATE.load(Ordering::Relaxed);
        let saved_env = std::env::var("LAIATH_SKIP_MTP_HIDDEN").ok();

        SKIP_MTP_HIDDEN_STATE.store(1, Ordering::Relaxed);
        assert!(skip_mtp_hidden());
        SKIP_MTP_HIDDEN_STATE.store(0, Ordering::Relaxed);
        assert!(!skip_mtp_hidden());

        // SAFETY: --test-threads=1; the env var is restored at the end of this test.
        unsafe { std::env::set_var("LAIATH_SKIP_MTP_HIDDEN", "1") };
        SKIP_MTP_HIDDEN_STATE.store(-1, Ordering::Relaxed);
        assert!(skip_mtp_hidden());
        assert_eq!(SKIP_MTP_HIDDEN_STATE.load(Ordering::Relaxed), 1, "true is cached");

        // SAFETY: as above.
        unsafe { std::env::set_var("LAIATH_SKIP_MTP_HIDDEN", "0") };
        SKIP_MTP_HIDDEN_STATE.store(-1, Ordering::Relaxed);
        assert!(!skip_mtp_hidden());
        assert_eq!(SKIP_MTP_HIDDEN_STATE.load(Ordering::Relaxed), 0, "false is cached");

        // SAFETY: as above.
        unsafe {
            match saved_env {
                Some(v) => std::env::set_var("LAIATH_SKIP_MTP_HIDDEN", v),
                None => std::env::remove_var("LAIATH_SKIP_MTP_HIDDEN"),
            }
        }
        SKIP_MTP_HIDDEN_STATE.store(saved_state, Ordering::Relaxed);
    }

    /// `maybe_roundtrip`: n == 0 leaves the buffer untouched; n > 0 rounds 1 + 2^-20 to 1.0
    /// in bf16 unless the process-wide `LAIATH_SKIP_ROUNDTRIP` gate is on (then unchanged).
    /// Elements past `n` are never touched.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28i1_maybe_roundtrip_n_zero_and_prefix() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let v = 1.0f32 + 2f32.powi(-20);
        let buf = gpu.alloc::<f32>(4).unwrap();
        buf.copy_from_host(&[v; 4]).unwrap();
        maybe_roundtrip(&buf, 0);
        let mut out = [0f32; 4];
        buf.copy_to_host(&mut out).unwrap();
        assert_eq!(out, [v; 4], "n=0 must not touch the buffer");
        maybe_roundtrip(&buf, 2);
        buf.copy_to_host(&mut out).unwrap();
        let want = if roundtrip_skip() { v } else { 1.0f32 };
        assert_eq!(out, [want, want, v, v], "only the first n elements are rounded");
    }
}
