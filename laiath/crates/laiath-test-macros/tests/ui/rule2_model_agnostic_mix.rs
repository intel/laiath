// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Rule 2 (ADR-4): `model="model-agnostic"` is mutually exclusive with
// specific model names.
use laiath_test_macros::laiath_test;

#[laiath_test(
    wl = "WL-04",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "no",
    model = "model-agnostic,qwen3-8b"
)]
#[test]
fn t() {}

fn main() {}
