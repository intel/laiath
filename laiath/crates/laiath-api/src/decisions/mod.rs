// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Native `POST /v1/decisions` support (phase 1).

pub mod cache;
pub mod config;
pub mod job;
pub mod loops;
pub mod preflight;
pub mod prompt;
pub mod readout;
pub mod schema;
pub mod think;

#[cfg(all(feature = "sycl", feature = "http"))]
mod handler;
#[cfg(all(feature = "sycl", feature = "http"))]
pub use handler::{decisions, flush_cache};
