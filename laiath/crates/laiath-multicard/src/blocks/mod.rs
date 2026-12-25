// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card copies of the engine-base GDN / attention TP2 glue (plan 18.16 - 18.18): the single-card forward path
//! keeps its own functions untouched; these copies call the TP2 kernel entries of `laiath-multicard-kernels`.

pub mod mc_attn;
pub mod mc_gdn;
pub mod mc_moe;
