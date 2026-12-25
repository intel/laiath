// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 mini arch module (`general.architecture == "inkling2_loop"`).
//!
//! 24 physical layers (AE x24), layers 6..18 form a loop body run 3 times (48 layer applications per
//! token), NVFP4 experts on layers 0-19. This module holds the config parse and the weights loader;
//! the forward lives with its own WPs.

pub mod attention;
pub mod batched;
pub mod config;
#[cfg(feature = "sycl")]
pub mod driver;
pub mod forward;
pub mod kv;
#[cfg(feature = "sycl")]
pub mod lockstep;
pub mod moe;
pub mod prefill;
pub mod rollback;
pub mod taps;
pub mod weights;

/// Inkling-2 marker type; the `Arch*` trait surfaces are empty stubs today.
#[derive(Debug, Clone, Copy, Default)]
pub struct Inkling2LoopArch;

impl crate::model::arches::ArchForward for Inkling2LoopArch {}
impl crate::model::arches::ArchScratch for Inkling2LoopArch {}
impl crate::model::arches::ArchLoader for Inkling2LoopArch {}
impl crate::model::arches::ArchKvLayout for Inkling2LoopArch {}
