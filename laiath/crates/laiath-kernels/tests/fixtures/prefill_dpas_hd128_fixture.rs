// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Seed-only prefill DPAS HD128 fixture (MiniCPM5 attention shape: 32 q heads, 2 kv heads).
// Included inside `mod hd128` of esimd_attention_dpas_prefill_ult.rs so the constants
// do not collide with the hd256 fixture constants at the crate root.
//
// Q/K distribution: N(0, 0.0625); V: Uniform[-0.5, 0.5] (same generators as hd256).

pub const FIXTURE_SEED: u64 = 0xC0FF_EE12_80DE_ADBF;
pub const N_Q_HEADS: usize = 32;
pub const N_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
