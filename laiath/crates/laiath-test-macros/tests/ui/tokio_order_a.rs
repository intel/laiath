// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Both attribute orders MUST compile; the macro is purely additive
// (emits a sibling static, never wraps the fn).

use laiath_test_macros::laiath_test;

#[laiath_test(wl = "WL-04", suite = "CI", tier = "T2", status = "active", needs_gpu = "no", model = "qwen3-8b")]
#[test]
fn t() {}

fn main() {}
