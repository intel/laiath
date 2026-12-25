// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-P1 ULT: the queue-profiling switch of the main + MoE queues.
//!
//! The queue is process-global, so each body runs in a child process (parent spawns
//! `current_exe()` with `QPS_CHILD=<mode>`; exactly one child per spawn, no recursion: the child
//! branch never spawns).
//! (a) default (never called): both queues profiled (mask 3) and a kernel has a device time.
//! (b) `set_queue_profiling(false)`: mask 0, device time -1, same kernel output as (a), mask 0 kept
//!     after `recycle_queue`.
//!
//! cargo test --release -p laiath-kernels --features sycl --test queue_profiling_switch_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_test_last_kernel_device_ns;
use laiath_kernels::elementwise_q4_0::laiath_bf16_roundtrip;
use laiath_kernels::gpu::{queue_profiling, set_queue_profiling, GpuDevice};

const N: usize = 256;

/// Parent side: run test `name` once in a child with `QPS_CHILD=mode`; return the child's stdout.
fn run_child(name: &str, mode: &str) -> String {
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", name, "--test-threads=1", "--nocapture"])
        .env("QPS_CHILD", mode)
        .output()
        .expect("spawn the queue-profiling child");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    for l in stdout.lines().chain(String::from_utf8_lossy(&out.stderr).lines()) {
        println!("  [child] {l}");
    }
    assert!(out.status.success(), "{name} child ({mode}) failed: {}", out.status);
    assert!(
        stdout.lines().any(|l| l.contains("test result: ok. 1 passed")),
        "{name} child ({mode}) exited 0 but ran 0 tests"
    );
    stdout
}

fn out_line(stdout: &str) -> String {
    stdout
        .lines()
        .find(|l| l.starts_with("QPS-OUT "))
        .unwrap_or_else(|| panic!("no QPS-OUT line in child stdout"))
        .to_string()
}

/// Child side: launch one small kernel, return (device_ns, output bits as a string).
fn launch_kernel(gpu: &GpuDevice) -> (i64, String) {
    let host: Vec<f32> = (0..N).map(|i| (i as f32) * 0.37 - 11.0).collect();
    let buf = gpu.alloc::<f32>(N).expect("alloc");
    buf.copy_from_host(&host).expect("h2d");
    gpu.sync();
    let rc = unsafe { laiath_bf16_roundtrip(buf.as_mut_ptr(), N as i32) };
    assert_eq!(rc, 0, "bf16 roundtrip rc");
    let ns = laiath_test_last_kernel_device_ns();
    gpu.sync();
    let mut back = vec![0f32; N];
    buf.copy_to_host(&mut back).expect("d2h");
    let bits: Vec<String> = back.iter().map(|v| format!("{:08x}", v.to_bits())).collect();
    (ns, bits.join(","))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn queue_profiling_default_on() {
    if std::env::var("QPS_CHILD").is_err() {
        let s = run_child("queue_profiling_default_on", "on");
        assert!(s.lines().any(|l| l.starts_with("QPS-OUT ")), "child printed no QPS-OUT");
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    assert_eq!(queue_profiling(), 3, "default: main and MoE queues must both be profiled");
    let (ns, bits) = launch_kernel(&gpu);
    assert!(ns >= 0, "profiling on but device time is {ns}");
    println!("
QPS-OUT {bits}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn queue_profiling_switch_off() {
    if std::env::var("QPS_CHILD").is_err() {
        let off = run_child("queue_profiling_switch_off", "off");
        let on = run_child("queue_profiling_default_on", "on");
        assert_eq!(out_line(&off), out_line(&on), "kernel output differs with profiling off vs on");
        return;
    }
    set_queue_profiling(false);
    let gpu = GpuDevice::init().expect("GPU init");
    assert_eq!(queue_profiling(), 0, "switch off: neither queue may be profiled");
    let (ns, bits) = launch_kernel(&gpu);
    assert_eq!(ns, -1, "profiling off but device time is {ns}");
    gpu.recycle_queue();
    assert_eq!(queue_profiling(), 0, "recycled queues must keep profiling off");
    println!("
QPS-OUT {bits}");
}
