// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Declarative kernel dispatch table.
//!
//! Replaces the `match dtype { 8 => ..., 12 => ..., 14 => ... }` arms that used
//! to sit in `forward.rs::quant_matvec` and the `match moe.down_exp_dtype`
//! arm in `moe_forward`. Adding a new quant format now means adding one entry
//! to the `QUANT_KERNELS` table below, not editing match arms sprinkled across
//! forward / MoE / SOA code.
//!
//! Scope of this module:
//!   - Rust-side per-row matvec dispatch (`quant_matvec`, `down_block_bytes`).
//!   - SOA-eligibility probe (`supports_soa`) used by `convert_layers_q8_to_soa`
//!     conceptually, though the explicit `dtype == Q8_0` checks there are
//!     already clear and low-friction; not forcing them through this table.
//!
//! Out of scope:
//!   - The C-side `laiath_moe_fused` internal dispatch on `down_dtype` /
//!     `shexp_dtype`. That's a SYCL kernel; keeping the branch inside C avoids
//!     FFI'ing function pointers. If-else there is mirrored by this table —
//!     when a new dtype shows up, both sides need updating. The table stays
//!     the authoritative registry and the C-side is written to match.

#![cfg(feature = "sycl")]

use laiath_kernels::{dequant, elementwise, gpu::DeviceView};
// int4-pure port: additive, zero-cost on default path. Pure-Q4_0 dequant lives
// in its own module so the baseline build doesn't pick it up.
use laiath_kernels::{dequant_q4_0};

/// Common signature for a per-row matvec that takes a packed weight pointer
/// plus an optional SOA (scales, values) pair for Q8_0. Non-Q8_0 kernels
/// ignore the `soa` argument; the unified signature keeps callers simple.
pub type MatvecFn = unsafe fn(
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
) -> i32;

// int4-pure port: additive, zero-cost on default path.
/// Step-3 bf16 I/O variant: input and output are packed bf16 (u16).
/// Only implemented for dtypes that have a bf16 ESIMD GEMV kernel.
pub type MatvecBf16Fn = unsafe fn(
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const u16,
    output: *mut u16,
    nrows: i32,
    ncols: i32,
) -> i32;

/// bf16-in → f32-out variant that takes a `KQuantSoa` enum (per-dtype multi-view
/// SOA) instead of the 2-view tuple. Used by K-quants (Q4_K/Q5_K/Q6_K) and Q8_0
/// on the fast decode path where the downstream consumer (SDP, fused_add_rms_norm,
/// etc.) expects f32 input.
///
/// Gated on `int4-pure` because `KQuantSoa` lives in `weights` and is itself
/// gated on `int4-pure` (see `model/weights.rs`).
pub type MatvecBf16InF32OutFn = unsafe fn(
    packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
) -> i32;

/// bf16-in → bf16-out variant that takes a `KQuantSoa` enum. Used by the bf16
/// GDN decode path for K-quant (Q4_K/Q5_K/Q6_K) and Q8_0 projections where both
/// input and output are bf16 (e.g. QKV, gate, ssm_out on the bf16 fast path).
/// Internal accumulation stays f32 for precision; the final result is
/// bf16-rounded on store.
pub type MatvecKQuantBf16IoFn = unsafe fn(
    packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16,
    output: *mut u16,
    nrows: i32,
    ncols: i32,
) -> i32;

/// Declarative entry for one quant format.
pub struct QuantKernel {
    /// GGML dtype code (matches `GgufTensorInfo::dtype`).
    pub id: u32,
    /// Short name for diagnostics.
    pub name: &'static str,
    /// Bytes per 256-element super-block, `None` for formats where rows aren't
    /// super-block-packed (e.g. F32). Used to compute expert-stride and row-
    /// stride in the MoE fused kernel and elsewhere.
    pub bytes_per_256: Option<usize>,
    /// Row-level matvec kernel (handles SOA internally if applicable).
    pub matvec: MatvecFn,
    // int4-pure port: additive, zero-cost on default path.
    /// Step-3 bf16 I/O variant. `None` for dtypes without a bf16 ESIMD kernel.
    /// When present and LAIATH_BF16_ACT is on, the decode layer loop calls this
    /// instead of `matvec` to avoid bf16↔f32 conversion at helper boundaries.
    pub matvec_bf16: Option<MatvecBf16Fn>,
    /// bf16-in / f32-out variant for K-quants + Q8_0. Consumes the `KQuantSoa`
    /// enum, not the 2-view tuple. `None` for dtypes without a SOA bf16in kernel.
    /// Used by FA/LM-head dispatch sites when bf16 scratch is available and the
    /// downstream consumer wants f32.
    pub matvec_bf16in_f32out: Option<MatvecBf16InF32OutFn>,
    /// bf16-in / bf16-out variant for K-quants + Q8_0 via `KQuantSoa`.
    /// Used by the bf16 GDN decode path (QKV/gate/ssm_out projections).
    pub matvec_kquant_bf16io: Option<MatvecKQuantBf16IoFn>,
    /// Whether this dtype benefits from / supports SOA conversion
    /// (scales/values split). Currently only Q8_0.
    pub supports_soa: bool,
}

// ---- per-kernel wrappers that normalize to MatvecFn signature -------------

unsafe fn q8_matvec_wrap(
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    if let Some((scales, values)) = soa {
        dequant::laiath_esimd_dequant_matvec_q8_0_soa(
            scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols)
    } else {
        dequant::laiath_esimd_dequant_matvec_q8_0(packed, input, output, nrows, ncols)
    }
}

unsafe fn q6k_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    dequant::laiath_esimd_dequant_matvec_q6_k(packed, input, output, nrows, ncols)
}

unsafe fn q3k_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    dequant::laiath_dequant_matvec_q3_k(packed, input, output, nrows, ncols)
}

unsafe fn ptq1_0_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    dequant::laiath_esimd_dequant_matvec_ptq1_0(packed, input, output, nrows, ncols)
}

unsafe fn q4k_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    dequant::laiath_dequant_matvec_q4_k(packed, input, output, nrows, ncols)
}

unsafe fn q5k_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    // Scalar Q5_K kept as the dispatcher choice: the ESIMD variant had a
    // small rounding delta that flipped close argmax decisions on Qwen3.6
    // until that was stabilized (see memory `qwen36-early-eos-bug.md`).
    dequant::laiath_dequant_matvec_q5_k(packed, input, output, nrows, ncols)
}

unsafe fn f32_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    // GGUF tensor data is 4-byte aligned for F32 so the reinterpret cast
    // is safe. Used for Qwen3.6 `ssm_alpha`/`ssm_beta` (unquantized 32 rows).
    elementwise::laiath_matvec_f32(packed as *const f32, input, output, nrows, ncols)
}

// bf16-in → f32-out wrappers for K-quants + Q8_0 via KQuantSoa.
// These call the `_bf16in` C FFI symbols and produce f32 output (for
// downstream consumers like SDP / fused_add_rms_norm).

unsafe fn q8_matvec_bf16in_f32out_wrap_soa(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q8_0 { scales, values }) => {
            dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols)
        }
        _ => -1,
    }
}

unsafe fn q6k_matvec_bf16in_f32out_wrap_soa(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q6K { ql, qh, scales, d }) => {
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                input, output, nrows, ncols)
        }
        _ => -1,
    }
}

unsafe fn q4k_matvec_bf16in_f32out_wrap_soa(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => {
            dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols)
        }
        _ => -1,
    }
}

unsafe fn q5k_matvec_bf16in_f32out_wrap_soa(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) => {
            dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols)
        }
        _ => -1,
    }
}

// bf16-in → bf16-out wrappers for K-quants + Q8_0 via KQuantSoa.
// These call the `_bf16io` C FFI symbols (bf16 input, bf16 output, f32
// accumulation internally). Used by the bf16 GDN decode path where both
// the normed hidden input and the projection output stay bf16.

unsafe fn q8_matvec_kquant_bf16io_wrap(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q8_0 { scales, values }) => {
            dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols)
        }
        _ => -1,
    }
}

unsafe fn q6k_matvec_kquant_bf16io_wrap(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q6K { ql, qh, scales, d }) => {
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16io(
                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                input, output, nrows, ncols)
        }
        _ => -1,
    }
}

unsafe fn q4k_matvec_kquant_bf16io_wrap(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => {
            dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16io(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols)
        }
        _ => -1,
    }
}

unsafe fn q5k_matvec_kquant_bf16io_wrap(
    _packed: *const u8,
    soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) => {
            dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16io(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols)
        }
        _ => -1,
    }
}

// int4-pure port: additive, zero-cost on default path. Q4_0 wrappers route
// through the pure-Q4_0 dequant module shipped under feature = "int4-pure".
unsafe fn q4_0_matvec_wrap(
    packed: *const u8, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    if let Some((scales, qs)) = soa {
        dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa(
            scales.as_ptr(), qs.as_ptr(), input, output, nrows, ncols)
    } else {
        dequant_q4_0::laiath_esimd_dequant_matvec_q4_0(packed, input, output, nrows, ncols)
    }
}

unsafe fn q4_0_matvec_bf16_wrap(
    _packed: *const u8, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const u16, output: *mut u16, nrows: i32, ncols: i32,
) -> i32 {
    if let Some((scales, qs)) = soa {
        dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16(
            scales.as_ptr(), qs.as_ptr(), input, output, nrows, ncols)
    } else {
        // No SOA available — should not happen for Q4_0-pure models.
        -1
    }
}

// qwen38 IQ formats (plan.md s7 K3): packed AOS only (no SOA shadow). Each
// wrapper prints `KERNEL-TIER op=matvec dtype=<name> tier=fast` once (C-LOG)
// so a boot log proves the GPU kernel ran; WP5b's shared C-LOG helper may
// take this line over.
fn iq_tier_once(flag: &std::sync::atomic::AtomicBool, name: &str) {
    if !flag.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=matvec dtype={name} tier=fast");
    }
}

unsafe fn iq4_xs_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    iq_tier_once(&T, "IQ4_XS");
    laiath_kernels::dequant_iq::laiath_dequant_matvec_iq4_xs(packed, input, output, nrows, ncols)
}

unsafe fn iq4_nl_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    iq_tier_once(&T, "IQ4_NL");
    laiath_kernels::dequant_iq::laiath_dequant_matvec_iq4_nl(packed, input, output, nrows, ncols)
}

unsafe fn iq3_s_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    iq_tier_once(&T, "IQ3_S");
    laiath_kernels::dequant_iq::laiath_dequant_matvec_iq3_s(packed, input, output, nrows, ncols)
}

unsafe fn iq3_xxs_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    iq_tier_once(&T, "IQ3_XXS");
    laiath_kernels::dequant_iq::laiath_dequant_matvec_iq3_xxs(packed, input, output, nrows, ncols)
}

// ---- the table -----------------------------------------------------------

/// All Rust-side supported per-row matvec kernels, keyed by GGML dtype.
/// Add a new row to support a new quant format (e.g. IQ3_S) — the rest of the
/// codebase picks it up automatically.
pub static QUANT_KERNELS: &[QuantKernel] = &[
    QuantKernel {
        id: 0, name: "F32", bytes_per_256: None,
        matvec: f32_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        // Q8_0 blocks are 34 bytes per 32 elements = 272 bytes per 256.
        id: 8, name: "Q8_0", bytes_per_256: Some(272),
        matvec: q8_matvec_wrap,
        matvec_bf16: None,
        // Q8_0 SOA bf16-in → f32-out hook via KQuantSoa::Q8_0.
        matvec_bf16in_f32out: Some(q8_matvec_bf16in_f32out_wrap_soa),
        // Q8_0 SOA bf16-in → bf16-out hook via KQuantSoa::Q8_0.
        matvec_kquant_bf16io: Some(q8_matvec_kquant_bf16io_wrap),
        supports_soa: true,
    },
    // int4-pure port: additive, zero-cost on default path. The Q4_0 entry is
    // only compiled under feature = "int4-pure" because the pure Q4_0 dequant
    // lives in its own kernel crate module (dequant_q4_0).
    QuantKernel {
        id: 2, name: "Q4_0", bytes_per_256: Some(144),
        matvec: q4_0_matvec_wrap,
        matvec_bf16: Some(q4_0_matvec_bf16_wrap),
        // Q4_0 uses the 2-view SOA tuple and the existing `matvec_bf16`
        // (bf16-in → bf16-out) kernels; not the KQuantSoa hooks.
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        // Q3_K: 110 bytes per 256 values, GGUF block layout (no SOA repack in S1).
        id: 11, name: "Q3_K", bytes_per_256: Some(110),
        matvec: q3k_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        // PTQ1_0 (143): 28 bytes per 128 values = 56 per 256, on-disk layout (no repack).
        // No bf16-input hooks: AR decode takes the f32 path (L2-RT RT-39).
        id: 143, name: "PTQ1_0", bytes_per_256: Some(56),
        matvec: ptq1_0_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        id: 12, name: "Q4_K", bytes_per_256: Some(144),
        matvec: q4k_matvec_wrap,
        matvec_bf16: None,
        // Q4_K SOA bf16-in → f32-out hook via KQuantSoa::Q4K.
        matvec_bf16in_f32out: Some(q4k_matvec_bf16in_f32out_wrap_soa),
        // Q4_K SOA bf16-in → bf16-out hook via KQuantSoa::Q4K.
        matvec_kquant_bf16io: Some(q4k_matvec_kquant_bf16io_wrap),
        supports_soa: true,
    },
    QuantKernel {
        id: 13, name: "Q5_K", bytes_per_256: Some(176),
        matvec: q5k_matvec_wrap,
        matvec_bf16: None,
        // Q5_K SOA bf16-in → f32-out hook via KQuantSoa::Q5K.
        matvec_bf16in_f32out: Some(q5k_matvec_bf16in_f32out_wrap_soa),
        // Q5_K SOA bf16-in → bf16-out hook via KQuantSoa::Q5K.
        matvec_kquant_bf16io: Some(q5k_matvec_kquant_bf16io_wrap),
        supports_soa: true,
    },
    QuantKernel {
        id: 14, name: "Q6_K", bytes_per_256: Some(210),
        matvec: q6k_matvec_wrap,
        matvec_bf16: None,
        // Q6_K SOA bf16-in → f32-out hook via KQuantSoa::Q6K.
        matvec_bf16in_f32out: Some(q6k_matvec_bf16in_f32out_wrap_soa),
        // Q6_K SOA bf16-in → bf16-out hook via KQuantSoa::Q6K.
        matvec_kquant_bf16io: Some(q6k_matvec_kquant_bf16io_wrap),
        supports_soa: true,
    },
    QuantKernel {
        // qwen38 K1 (plan.md s7): Q2_0 (ggml type 42) blocks are 18 bytes per
        // 64 elements = 72 bytes per 256. AOS only (no SOA conversion).
        id: 42, name: "Q2_0", bytes_per_256: Some(72),
        matvec: q2_0_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    // qwen38 IQ formats (plan.md s7 K3). bytes_per_256: IQ4_NL 8 x 18,
    // IQ3_S 110, IQ4_XS 136 (dequant_ref::block_shape). AOS only.
    QuantKernel {
        id: 20, name: "IQ4_NL", bytes_per_256: Some(144),
        matvec: iq4_nl_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        id: 21, name: "IQ3_S", bytes_per_256: Some(110),
        matvec: iq3_s_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        id: 18, name: "IQ3_XXS", bytes_per_256: Some(98),
        matvec: iq3_xxs_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        id: 23, name: "IQ4_XS", bytes_per_256: Some(136),
        matvec: iq4_xs_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    // qwen38 IQ2 family (plan.md s7 K2). bytes_per_256: IQ2_XXS 66, IQ2_S 82,
    // IQ1_M 56 (weight_util block sizes). AOS only.
    QuantKernel {
        id: 16, name: "IQ2_XXS", bytes_per_256: Some(66),
        matvec: iq2_xxs_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        id: 22, name: "IQ2_S", bytes_per_256: Some(82),
        matvec: iq2_s_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    QuantKernel {
        id: 29, name: "IQ1_M", bytes_per_256: Some(56),
        matvec: iq1_m_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
    // qwen38 K4 (plan.md s7): BF16 weights (ggml type 30), raw file bytes,
    // not block-quantized. Batched (prefill) arm: utils.rs quant_matvec_batched.
    QuantKernel {
        id: 30, name: "BF16", bytes_per_256: None,
        matvec: bf16_matvec_wrap,
        matvec_bf16: None,
        matvec_bf16in_f32out: None,
        matvec_kquant_bf16io: None,
        supports_soa: false,
    },
];

/// BF16 (type 30) weight matvec (K4). Ignores `soa`; requires ncols % 64 == 0
/// (returns -4 otherwise). Prints the C-LOG
/// `KERNEL-TIER op=matvec dtype=BF16 tier=fast` line on first dispatch.
unsafe fn bf16_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !T.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=matvec dtype=BF16 tier=fast");
    }
    laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m(packed as *const u16, input, output, 1, nrows, ncols)
}

/// IQ2_XXS / IQ2_S / IQ1_M AOS matvec (K2). Ignore `soa`; require ncols % 256 == 0
/// (return -4 otherwise). Print `KERNEL-TIER op=matvec dtype=<name> tier=fast` once.
unsafe fn iq2_xxs_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    iq_tier_once(&T, "IQ2_XXS");
    laiath_kernels::dequant_iq2::laiath_esimd_dequant_matvec_iq2_xxs(packed, input, output, nrows, ncols)
}

unsafe fn iq2_s_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    iq_tier_once(&T, "IQ2_S");
    laiath_kernels::dequant_iq2::laiath_esimd_dequant_matvec_iq2_s(packed, input, output, nrows, ncols)
}

unsafe fn iq1_m_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    iq_tier_once(&T, "IQ1_M");
    laiath_kernels::dequant_iq2::laiath_esimd_dequant_matvec_iq1_m(packed, input, output, nrows, ncols)
}

/// Q2_0 (type 42) AOS matvec (K1). Ignores `soa`; requires ncols % 64 == 0 and
/// nrows % 4 == 0 (returns -4 otherwise). Prints the C-LOG
/// `KERNEL-TIER op=matvec dtype=Q2_0 tier=fast` line on first dispatch.
unsafe fn q2_0_matvec_wrap(
    packed: *const u8, _soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !T.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=matvec dtype=Q2_0 tier=fast");
    }
    laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0(packed, input, output, nrows, ncols)
}


/// Look up the kernel descriptor for `dtype`. Panics with a clear error when
/// an unsupported dtype is encountered — a new quant format needs a new entry
/// in `QUANT_KERNELS`.
#[inline]
pub fn lookup_quant(dtype: u32) -> &'static QuantKernel {
    QUANT_KERNELS
        .iter()
        .find(|k| k.id == dtype)
        .unwrap_or_else(|| panic!("no quant kernel registered for dtype {dtype}; \
            add a QuantKernel entry in model/kernels.rs"))
}

/// Bytes per 256-element super-block for block-quantized dtypes. Used to size
/// expert-stride when the MoE fused kernel needs to index per-expert into a
/// packed block tensor. Panics if the dtype is not a blocked format.
#[inline]
pub fn bytes_per_256(dtype: u32) -> usize {
    lookup_quant(dtype).bytes_per_256
        .unwrap_or_else(|| panic!(
            "dtype {dtype} ({}) is not a 256-elem super-block format",
            lookup_quant(dtype).name))
}

/// Once-per-(op, dtype) KERNEL-TIER print (C-LOG). The first call for a pair prints
/// `[laiath] KERNEL-TIER op=<op> dtype=<dtype> tier=<tier>` and returns true; later calls
/// print nothing and return false. Existing `iq_tier_once` sites are not refactored.
pub(crate) fn kernel_tier_once(op: &str, dtype: &str, tier: &str) -> bool {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<HashSet<(String, String)>>> = OnceLock::new();
    let set = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let first = set.lock().unwrap().insert((op.to_string(), dtype.to_string()));
    if first {
        eprintln!("[laiath] KERNEL-TIER op={op} dtype={dtype} tier={tier}");
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="kernel-tier-log", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kernel_tier_once_dedups() {
        assert!(kernel_tier_once("ut_dedup_op", "UT_A", "fast"));
        assert!(!kernel_tier_once("ut_dedup_op", "UT_A", "fast"));
        assert!(kernel_tier_once("ut_dedup_op", "UT_B", "fast"));
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::{bytes_per_256, lookup_quant};
    use crate::model::weights::KQuantSoa;
    use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};

    const NROWS: usize = 32;
    const NCOLS: usize = 256;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[should_panic(expected = "no quant kernel registered for dtype 9999")]
    fn lookup_quant_unknown_dtype_panics() {
        let _ = lookup_quant(9999);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[should_panic(expected = "not a 256-elem super-block format")]
    fn bytes_per_256_f32_panics() {
        let _ = bytes_per_256(0);
    }

    /// Every bf16 wrapper reached through the table returns -1 when no SOA
    /// is supplied (null pointers are never dereferenced on that path).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kquant_bf16_wrappers_return_minus_one_without_soa() {
        let no_kq: Option<KQuantSoa> = None;
        let no_pair: Option<(DeviceView<u8>, DeviceView<u8>)> = None;
        let (inp, out16, out32) = (
            std::ptr::null::<u16>(), std::ptr::null_mut::<u16>(), std::ptr::null_mut::<f32>());
        for dtype in [8u32, 12, 13, 14] {
            let k = lookup_quant(dtype);
            let f = k.matvec_bf16in_f32out.expect("bf16in_f32out hook");
            let g = k.matvec_kquant_bf16io.expect("kquant_bf16io hook");
            let rc_a = unsafe { f(std::ptr::null(), &no_kq, inp, out32, 4, 256) };
            let rc_b = unsafe { g(std::ptr::null(), &no_kq, inp, out16, 4, 256) };
            assert_eq!(rc_a, -1, "bf16in_f32out dtype {dtype}");
            assert_eq!(rc_b, -1, "kquant_bf16io dtype {dtype}");
        }
        let q40 = lookup_quant(2).matvec_bf16.expect("q4_0 bf16 hook");
        let rc = unsafe { q40(std::ptr::null(), &no_pair, inp, out16, 4, 256) };
        assert_eq!(rc, -1, "q4_0 bf16 without soa");
    }

    /// A SOA of the wrong variant is rejected by every bf16 wrapper.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kquant_wrappers_reject_mismatched_soa_variant() {
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let mut arena = DeviceArena::new(&gpu, 1 << 16).expect("arena");
        let mut view = || arena.alloc::<u8>(64).expect("view");
        // Every dtype is handed a variant that is not its own.
        let wrong = |dtype: u32, v: &mut dyn FnMut() -> DeviceView<u8>| -> Option<KQuantSoa> {
            Some(match dtype {
                8 => KQuantSoa::Q4K { d: v(), dmin: v(), scales: v(), qs: v() },
                12 => KQuantSoa::Q5K { d: v(), dmin: v(), scales: v(), qh: v(), qs: v() },
                13 => KQuantSoa::Q6K { ql: v(), qh: v(), scales: v(), d: v() },
                _ => KQuantSoa::Q8_0 { scales: v(), values: v() },
            })
        };
        let inp = gpu.alloc::<u16>(NCOLS).expect("in");
        let out16 = gpu.alloc::<u16>(NROWS).expect("out16");
        let out32 = gpu.alloc::<f32>(NROWS).expect("out32");
        for dtype in [8u32, 12, 13, 14] {
            let soa = wrong(dtype, &mut view);
            let k = lookup_quant(dtype);
            let rc_a = unsafe {
                (k.matvec_bf16in_f32out.unwrap())(
                    std::ptr::null(), &soa, inp.as_ptr(), out32.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32)
            };
            let rc_b = unsafe {
                (k.matvec_kquant_bf16io.unwrap())(
                    std::ptr::null(), &soa, inp.as_ptr(), out16.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32)
            };
            assert_eq!(rc_a, -1, "bf16in_f32out dtype {dtype}");
            assert_eq!(rc_b, -1, "kquant_bf16io dtype {dtype}");
        }
    }

    /// F32 dtype wrapper: output equals the host dot product.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn f32_matvec_wrap_matches_host() {
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let w: Vec<f32> = (0..NROWS * NCOLS)
            .map(|i| (((i / NCOLS) * 5 + (i % NCOLS) * 2) % 7) as f32 * 0.125 - 0.3)
            .collect();
        let x: Vec<f32> = (0..NCOLS).map(|k| ((k * 3) % 11) as f32 * 0.25 - 1.0).collect();
        let w_dev = gpu.alloc::<f32>(w.len()).expect("w");
        w_dev.copy_from_host(&w).expect("h2d w");
        let x_dev = gpu.alloc::<f32>(NCOLS).expect("x");
        x_dev.copy_from_host(&x).expect("h2d x");
        let out = gpu.alloc::<f32>(NROWS).expect("out");
        let no_soa = None;
        let rc = unsafe {
            (lookup_quant(0).matvec)(
                w_dev.as_ptr() as *const u8, &no_soa, x_dev.as_ptr(), out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32)
        };
        assert_eq!(rc, 0, "f32 matvec rc");
        let mut got = vec![0f32; NROWS];
        out.copy_to_host(&mut got).expect("d2h");
        for n in 0..NROWS {
            let want: f32 = (0..NCOLS).map(|k| w[n * NCOLS + k] * x[k]).sum();
            assert!((got[n] - want).abs() <= 0.05 + 0.02 * want.abs(),
                "row {n}: got {} want {want}", got[n]);
        }
    }

    /// Q4_K / Q5_K / Q6_K scalar wrappers on all-zero packed blocks write
    /// exact zeros over a pre-filled output.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4k_q5k_q6k_matvec_wrap_zero_weights_zero_output() {
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let x_dev = gpu.alloc::<f32>(NCOLS).expect("x");
        x_dev.copy_from_host(&vec![1.0f32; NCOLS]).expect("h2d x");
        let no_soa = None;
        for dtype in [12u32, 13, 14] {
            let bytes = NROWS * bytes_per_256(dtype);
            let w = gpu.alloc::<u8>(bytes).expect("w");
            w.copy_from_host(&vec![0u8; bytes]).expect("h2d w");
            let out = gpu.alloc::<f32>(NROWS).expect("out");
            out.copy_from_host(&vec![1.0f32; NROWS]).expect("h2d out");
            let rc = unsafe {
                (lookup_quant(dtype).matvec)(
                    w.as_ptr(), &no_soa, x_dev.as_ptr(), out.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32)
            };
            assert_eq!(rc, 0, "dtype {dtype} rc");
            let mut got = vec![9.0f32; NROWS];
            out.copy_to_host(&mut got).expect("d2h");
            assert!(got.iter().all(|&v| v == 0.0), "dtype {dtype} output {got:?}");
        }
    }
}
