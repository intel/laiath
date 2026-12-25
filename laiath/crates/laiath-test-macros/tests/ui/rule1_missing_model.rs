// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Rule 1: model= is required.
use laiath_test_macros::laiath_test;

#[laiath_test(
    wl = "WL-04",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "no"
)]
#[test]
fn t() {}

fn main() {}
