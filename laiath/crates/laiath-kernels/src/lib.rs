// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// SYCL kernel FFI bindings for LAIATH.
//
// Kernel source files in sycl/ directory, compiled by build.rs using icpx.
// Build: cargo build --features sycl
//
// Without the "sycl" feature, only type definitions and enums are available
// (no actual GPU calls).

// Rust 2024 requires explicit unsafe{} blocks inside unsafe fn bodies.
// Suppress until a full edition migration is done.
#![allow(unsafe_op_in_unsafe_fn)]

pub mod attention;
#[cfg(feature = "sycl")]
pub mod cpu_expert;
// Pure pool phase types: ungated so default-feature builds can format MOMENT rows (plan 17.16).
pub mod cpu_expert_phase;
pub mod dequant;
// DSpine bridge / TG-TSV tables / refinement (sycl/dspine_bridge.cpp, KB).
pub mod dspine;
pub mod elementwise;
pub mod gated_delta_net;
pub mod gpu;
#[cfg(feature = "sycl")]
pub mod onednn;

#[cfg(feature = "sycl")]
pub mod exec_ctx;

// TurboQuant KV cache decompression (Phase 2: standalone decompress-to-bf16).
#[cfg(feature = "sycl")]
pub mod turboquant;

// OSCAR INT2 KV-quant compress binding (#528). Module always present so the
// CPU-side constant + docs are visible without the sycl feature; the FFI fn is
// sycl-gated inside.
pub mod oscar;

// --- int4-pure parallel FFI module set ------
// These modules declare the Q4_0 SOA / DPAS / LGRF FFI symbols the
// forward_int4 path needs. They coexist with the existing dequant/
// elementwise modules; both sets point at the same laiath_kernels DLL.
// The trace::record wrappers re-use the shared crate::trace module.
pub mod dequant_q4_0;
pub mod elementwise_q4_0;

// qwen38 IQ4_XS / IQ4_NL / IQ3_S kernels (plan.md s7 K3).
pub mod dequant_iq;

// qwen4moe KD1: IQ4_XS routed gate/up rows + runtime-GQA sparse FA.
pub mod qwen4moe;

// qwen4moe MTP verify LM head (m <= 5 rows, one weight pass, fused argmax).
pub mod qwen4moe_lm_head;
pub mod q8_0_dpas_rows;

// qwen4moe MTP verify m-row Q8_0 matvec (up to 3 matrices sharing one input, one launch).
pub mod qwen4moe_q8_mrow;

// qwen4moe MTP block row kernels (m-row Q5_K matvec, enorm+cat rows, row broadcast, router+gate).
pub mod qwen4moe_mtp_rows;

// qwen4moe MTP block all-Q5_K MoE (router .. shared expert, 3 launches, m <= 8).
pub mod qwen4moe_mtp_moe;
pub mod qwen4moe_draft_head_q4r;

// qwen4moe MTP batch (KB4): GDN core over R rows of M sessions, lazy commit (one K1 + one K2 launch).
pub mod qwen4moe_batch_gdn;

// qwen4moe MTP verify state commit: multi-array f32 copy in one launch (fagdn track).
pub mod qwen4moe_verify_commit;

// qwen4moe MTP verify m-row indexer group + sparse FA, schedule variant 2 (fagdn track).
pub mod qwen4moe_idx_attn_mrow2;
pub mod qwen4moe_idx_attn_vrow;
pub mod qwen4moe_batch_attn;
// 12-11 S2 KR-K1b: B70 dense R-row kernels of the ragged DFlash2 verify (R <= 32, one weight read).
pub mod qwen4moe_df2b_rrow;
// 12-11 S2 KR-K1a: B70 MoE R-row kernels of the ragged DFlash2 verify (R <= 32, one entry call).
pub mod qwen4moe_moe_rrow;

// qwen38 Q2_0 (ggml type 42) kernels (plan.md s7 K1).
pub mod dequant_q2_0;

// qwen38 IQ2_S / IQ2_XXS / IQ1_M kernels (plan.md s7 K2).
pub mod dequant_iq2;

// qwen38 BF16-weight matvec / GEMM (plan.md s7 K4).
pub mod bf16w;

// qwen4exp PLE mix kernel (plan.md s7 K7).
pub mod ple;

// qwen4exp k-pool indexer + sparse FA kernels (plan.md s7 K6).
pub mod qwen4exp_indexer;

// qwen4exp hyper-connection mix kernels (plan.md s7 K5).
pub mod hc_mix;

// qwen4exp GDN decode core over m rows (task 12-11-qwen38-flash-iq2-mtp, perf fusion F1).
pub mod qwen4exp_gdn;

// Tracer (shared by all FFI modules). The qwen files
// reference trace; define the module here so they can find it.
pub mod trace;

// Tracked-allocations peak-VRAM tracker (K-084 (cache-observability — deleted, no replacement, issue #1177) §5).
pub mod vram_tracker;

// ESIMD -> scalar fallback counter (K-084 (cache-observability — deleted, no replacement, issue #1177) §7). Counters live C++-side in
// sycl/gpu_runtime.cpp; this module exposes a Rust snapshot reader (issue #224).
pub mod fallback;

// Level Zero Sysman observability surface (frequency / power / temp / engine /
// memory state). Windows-only; runtime-loads ze_loader.dll. Frequency is the
// only subsystem currently implemented; the others are stubs with explicit
// extension points — see `sysman/mod.rs` for the playbook.
#[cfg(target_os = "windows")]
pub mod sysman;

// Level Zero Tools/Metrics (zet) memory-bandwidth profiler. Windows-only;
// runtime-loads ze_loader.dll. Reads the GPU's OA / MDAPI hardware counters
// (the MemoryProfile group's GPU_MEMORY_BYTE_{READ,WRITE}_RATE metrics) that
// `zes` (Sysman) cannot expose on the LNL iGPU. This is an OA-EXCLUSIVE,
// on-demand profiling pass — distinct from the always-on `sysman` sidecar —
// so it lives in its own module. See `zet/mod.rs`.
#[cfg(target_os = "windows")]
pub mod zet;

#[cfg(feature = "sycl")]
unsafe extern "C" {
    fn laiath_kernel_submit_count() -> u64;
}

/// Kernel device submissions counted by `LAIATH_COUNT_SUBMIT()` (sycl/ffi.h) since DLL
/// load: one per call of each batched / row-raised entry (RT-2). 0 without `sycl`.
#[cfg(feature = "sycl")]
pub fn submit_count() -> u64 {
    // SAFETY: argument-free relaxed atomic load in the kernels DLL (sycl/gpu_runtime.cpp).
    unsafe { laiath_kernel_submit_count() }
}

/// Kernel device submissions counted by `LAIATH_COUNT_SUBMIT()`; 0 without `sycl`.
#[cfg(not(feature = "sycl"))]
pub fn submit_count() -> u64 {
    0
}

// Public re-export so the API / bench layers can read the snapshot
// without depending on the submodule path directly.
pub use vram_tracker::{
    record_alloc as vram_record_alloc, record_free as vram_record_free,
    reset_peak as vram_reset_peak, snapshot as vram_snapshot,
};
