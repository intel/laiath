// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Rust 2024 requires explicit unsafe{} blocks inside unsafe fn bodies.
// Suppress until a full edition migration is done.
#![allow(unsafe_op_in_unsafe_fn)]

// Façade modules — point at sibling crates directly per ADR-6=C / P-1.
pub mod memory;
pub mod cache;
pub mod scheduler;
pub mod reference;

// Reverse-shim: native modules live in laiath-engine-base after
// Commit 2 (δ-3.d). Re-exported here for one transition release so
// downstream consumers (laiath-bench, in-tree tests, legacy api path)
// compile unchanged. Removal release named in CHANGELOG (δ-3.k).
pub use laiath_engine_base::{model, spec_decode};
