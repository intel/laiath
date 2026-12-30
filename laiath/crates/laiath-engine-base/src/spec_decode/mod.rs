// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Speculative decoding drivers.
//!
//! This module hosts the per-architecture spec-decode orchestration
//! that composes a target model's verify path with a draft model's
//! propose path. Currently:
//!
//! - `dflash`: DFlash draft (non-causal cross-attention, 5 layers) +
//!   Qwen3-8B dense target.
//! - `dspark`: same DFlash draft forward, production GDN-hybrid Qwen
//!   target (ADR-008). See `dspark.rs`'s module doc for the round layout.
//! - `dflash2`: DFlash2 draft (5-layer non-causal cross-attention +
//!   GroupedDynamicCausalConv + CandidateSelector), same GDN-hybrid Qwen
//!   target as `dspark` (ADR-009). See `dflash2.rs`'s module doc.

pub mod dflash;
pub mod dflash2;
pub mod dflash2_adapt;
pub mod dspark;
pub mod inkling2_spec;
pub mod dspine;
pub mod dspine_ref;
pub mod request_kind;
pub mod verify_rows;
