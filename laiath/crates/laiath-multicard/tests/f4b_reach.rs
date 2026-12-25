// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Compile-only reach check (F4b): the four engine-base items the multi-card glue calls must be nameable from this crate.
#![cfg(feature = "sycl")]
#![allow(dead_code)]

use laiath_engine_base::model::forward::qwen::layer_dispatch::{fa_apply_gate_and_out, fa_forward_kv_only, gdn_forward};
use laiath_engine_base::model::forward::qwen4moe_gdn::gdn_rows_device_conv_no_snap;

fn _f4b_reach() -> [usize; 4] {
    [gdn_forward as usize, fa_forward_kv_only as usize, fa_apply_gate_and_out as usize, gdn_rows_device_conv_no_snap as usize]
}
