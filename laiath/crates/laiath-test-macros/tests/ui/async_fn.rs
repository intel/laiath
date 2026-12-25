// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `async fn` token sequence: `find_fn_ident` must take the ident immediately
// following `fn`, regardless of `async` preceding `fn`. We don't pull in
// tokio here (would add a dev-dep just for one fixture); instead we annotate
// a plain `async fn` and ensure the macro emits cleanly.

use laiath_test_macros::laiath_test;

#[laiath_test(wl = "WL-04", suite = "CI", tier = "T2", status = "active", needs_gpu = "no", model = "qwen3-8b")]
async fn foo() {}

fn main() {
    let _ = foo();
}
