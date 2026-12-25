// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

use laiath_test_macros::laiath_test;

// Omitting tier= is permitted (default-T2 + tier_explicit=false; plan §3).
#[laiath_test(wl = "WL-04", suite = "CI", status = "active", needs_gpu = "no", model = "qwen3-8b")]
#[test]
fn t() {}

fn main() {}
