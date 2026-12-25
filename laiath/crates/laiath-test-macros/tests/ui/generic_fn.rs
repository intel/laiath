// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Generic fn: `find_fn_ident` must take the ident immediately following `fn`,
// before the `<T: Default>` token group is encountered.

use laiath_test_macros::laiath_test;

#[laiath_test(wl = "WL-04", suite = "CI", tier = "T2", status = "active", needs_gpu = "no", model = "qwen3-8b")]
#[allow(dead_code)]
fn foo<T: Default>() -> T { T::default() }

fn main() {
    let _: u32 = foo::<u32>();
}
