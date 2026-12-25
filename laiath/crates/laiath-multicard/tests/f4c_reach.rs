// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Compile-only reach check (F4c, plan 18.17 / 18.18): every engine-base item and ScratchBuffers field the multi-card copies use must be nameable from this crate.
#![cfg(feature = "sycl")]
#![allow(dead_code)]

use laiath_engine_base::model::forward::qwen::layer_dispatch::{
    fa_q_bf16, quant_matvec_batched_g, quant_matvec_bf16in, reset_fa_bf16_flags,
    reset_gdn_bf16_prefill_ran, IQ_GEMM_GRAIN,
};
use laiath_engine_base::model::scratch::ScratchBuffers;

fn _f4c_items() -> (usize, usize, usize, usize, usize, i32) {
    (
        reset_fa_bf16_flags as usize,
        fa_q_bf16 as usize,
        reset_gdn_bf16_prefill_ran as usize,
        quant_matvec_bf16in as usize,
        quant_matvec_batched_g as usize,
        IQ_GEMM_GRAIN,
    )
}

fn _f4c_fields(b: &mut ScratchBuffers) {
    let _ = (
        &mut b.qkv, &mut b.alpha, &mut b.beta, &mut b.gate, &mut b.gdn_out, &mut b.norm_buf,
        &mut b.conv_state_new, &mut b.fa_q_gate, &mut b.fa_q, &mut b.fa_k, &mut b.fa_v,
        &mut b.fa_gate, &mut b.fa_out, &mut b.mrope_section,
    );
}
