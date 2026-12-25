// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ABI v0.29 tokenize-reuse fields on `RFeatureTrace` (append-only after `pinned_bytes`).

#![cfg(test)]

use laiath_engine_abi::{RFeatureTrace, ENGINE_ABI_VERSION};
use std::mem::offset_of;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn tokenize_fields_appended_last() {
    assert_eq!(ENGINE_ABI_VERSION, "0.37.0");
    let last_old = offset_of!(RFeatureTrace, pinned_bytes);
    let us = offset_of!(RFeatureTrace, tokenize_us);
    let reused = offset_of!(RFeatureTrace, tokenize_reused_tokens);
    let hash = offset_of!(RFeatureTrace, prompt_ids_hash);
    assert!(us > last_old);
    assert!(reused > us);
    assert!(hash > reused);

    let d = RFeatureTrace::default();
    assert_eq!(d.tokenize_us, 0);
    assert_eq!(d.tokenize_reused_tokens, 0);
    assert_eq!(d.prompt_ids_hash, 0);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
