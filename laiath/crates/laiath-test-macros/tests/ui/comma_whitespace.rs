// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

use laiath_test_macros::laiath_test;

#[laiath_test(wl = "WL-04 , WL-05", suite = "CI", tier = "T2", status = "active", needs_gpu = "no", model = "qwen3-8b")]
#[test]
fn t() {}

fn main() {}
