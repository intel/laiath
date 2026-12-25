// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card (2xB70 TP+EP) layer. New crate: the single-card forward path and memory control are not touched.
//! Every module is declared here so no later work package edits this file; modules that need the SYCL runtime
//! are behind `feature = "sycl"`.

// Lets `memory.rs` (included by path from tests/forward_unit.rs) name `laiath_multicard::blocks` in both crates.
#[cfg(feature = "sycl")]
extern crate self as laiath_multicard;

pub mod comm;
pub mod harness_cli;
pub mod rankfile;
pub mod shard;
pub mod topology;

#[cfg(feature = "sycl")]
pub mod blocks;
#[cfg(feature = "sycl")]
pub mod card;
#[cfg(feature = "sycl")]
pub mod control;
#[cfg(feature = "sycl")]
pub mod forward_qwen4moe;
#[cfg(feature = "sycl")]
pub mod forward_qwen4moe_prefill;
#[cfg(feature = "sycl")]
pub mod loader;
#[cfg(feature = "sycl")]
pub mod memory;
