// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Speculative-decoding draft heads.
//!
//! Issue #643 audit: `forward_dflash.rs` and `forward_gemma4_mtp.rs`
//! are NOT peer architectures of the main Qwen/Gemma 4 backbone.
//! They are small auxiliary models that exist only to feed the
//! speculative-decoding loop — DFlash is a 5-layer non-causal
//! cross-attention head used by Qwen's spec-decode; gemma4_mtp is
//! the 4-layer MTP head paired with Gemma 4's main backbone.
//!
//! Their previous `forward_*` filenames misled by suggesting they
//! were peers of `forward_qwen` / `forward_gemma4`. They are not —
//! both consume hidden states extracted from a main forward pass and
//! produce candidate tokens for verify.

pub mod dflash;
#[cfg(feature = "sycl")]
pub mod dspark_inkling;
/// Draft pool row-index table for the DSpark radix seed/publish (no `sycl`).
pub mod draft_rows;
/// DSpine draft forward + ctx ingest (spec_solo, S2 WP3); only the pure
/// window helpers build without `sycl`.
pub mod dspine;
#[cfg(feature = "sycl")]
pub mod gemma4_mtp;
/// YaRN-scaled RoPE for the DSpark draft (ADR-008 §5.7 item 1 / risk R2).
/// Host-side inv-freq precompute + the GPU-resident table it uploads.
pub mod yarn_rope;
