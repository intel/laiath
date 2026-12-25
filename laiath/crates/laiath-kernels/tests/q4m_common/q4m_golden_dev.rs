// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Device gate of the qwen4moe batched-decode golden hashes (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality).
//! Every such golden was captured by the pre-edit run of its kernel WP on box laiath-ci-port (Intel Arc Pro B70;
//! the `u*_preedit.log` files under the task's scratch/). The bytes are a product of the device's codegen: the main
//! kernel DLL AOT-compiles only `ptl` (build.rs `PTL_DEVICE_ARG`) and every other GPU JIT-compiles the spir64 image
//! with its own driver, and that ISA differs by device (a CI build, Kernel ULT on LNL: the idx attn decode
//! kernel `q4i_run` JIT-compiles with 2752 B of spill on Arc 130V and with none on B70, and its golden differs from
//! table r1 on; same device binding as `KV1_GOLDEN` in gpu_fused_kv_multi_m_vs_2launch.rs). A golden is therefore
//! asserted only on its capture device. On any other device the hash and its comparison are written to stderr
//! outside the libtest capture (so the line shows in a CI log even when the test passes) and not asserted; the
//! per-row (rows vs m = 1) and run-to-run checks of the same kernels stay device-relative and run everywhere.
#![allow(dead_code)]

use laiath_kernels::gpu::GpuDevice;
use std::io::Write;

/// Device-name fragment of the capture device of every golden that uses this gate.
pub const GOLDEN_DEVICE: &str = "Arc(TM) Pro B70";

/// `true` when `gpu` is the capture device (the caller asserts `got == want`); otherwise writes one
/// `GOLDEN-UNCALIBRATED <tag> device=... hash=... want=... EQUAL|DIFF` line to stderr and returns `false`.
pub fn golden_on(gpu: &GpuDevice, tag: &str, got: u64, want: u64) -> bool {
    let dev = gpu.device_name();
    if dev.contains(GOLDEN_DEVICE) {
        return true;
    }
    let verdict = if got == want { "EQUAL" } else { "DIFF" };
    let _ = writeln!(
        std::io::stderr(),
        "GOLDEN-UNCALIBRATED {tag} device=\"{dev}\" hash={got:#018x} want={want:#018x} {verdict} \
         (golden captured on {GOLDEN_DEVICE}; not asserted on this device)"
    );
    false
}
