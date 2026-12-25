// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-arch module skeleton — PR-2 of the peer-arch decompose epic
//! (issue #643).
//!
//! This module exists to establish the **physical sibling shape** of the
//! peer-arch tree before the body-move PRs (PR-3..PR-10) lift code into
//! it. Today both submodules are empty stubs:
//!
//! ```text
//! model/arch/
//!   ├── mod.rs          (this file — empty marker)
//!   ├── qwen35moe.rs    (PR-2 placeholder — bodies arrive in PR-3..PR-8)
//!   └── gemma4.rs       (PR-2 placeholder — bodies arrive in PR-3..PR-8)
//! ```
//!
//! The legacy flat-file layout (`model/forward.rs`, `model/forward_gemma4.rs`,
//! `model/mtp.rs`, `model/mtp_gemma4.rs`, `model/layers/{moe,attention}.rs`,
//! `model/layers/{moe_gemma4,attention_gemma4,attention_gemma4_decode}.rs`)
//! is **unchanged** in PR-2. The body migration is sequenced as:
//!
//! - PR-3: ScratchBuffers → per-arch [`QwenScratch`] / [`Gemma4Scratch`]
//!   (lifted into `arch/{qwen35moe,gemma4}.rs::scratch`).
//! - PR-4: LayerWeights / MoeWeights enum split.
//! - PR-6: `prefill_with_cache_qwen` / `prefill_from_pos_qwen` / `decode_step_*`
//!   bodies move from `forward.rs` into `arch/qwen35moe.rs::prefill` etc.,
//!   `forward_gemma4*.rs` content moves into `arch/gemma4.rs`.
//! - PR-8: GGUF loader bodies move into `arch/{qwen35moe,gemma4}.rs::loader`.
//!
//! This skeleton commit makes the destination tree visible to readers and
//! to grep, so subsequent moves don't read as "where did this come from".

pub mod qwen35moe;
pub mod gemma4;
pub mod minicpm5;
pub mod qwen4exp;
pub mod qwen4exp_kv;
pub mod qwen4exp_mtp;
pub mod qwen4exp_ple;
pub mod qwen4moe;
pub mod qwen4moe_mtp;
pub mod qwen4moe_kv;
pub mod qwen4moe_ple;
pub mod qwen4moe_ple_ssd;
pub mod inkling2_loop;
