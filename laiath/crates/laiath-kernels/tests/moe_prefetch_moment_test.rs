// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Prefetch drain-timeout MOMENT block (plan §17.2 C-MOMENT2, §17.3 site `moe_prefetch.drain`, KD1).
//!
//! A drain whose fence sits behind a held worker (test flag HOLD_WORKER) times out after
//! PF_DRAIN_BOUND_MS and must print, from the C++ decision point, the DEADLINE-MISS line and one
//! MOMENT block with the worker's phase. The block goes to the process's stderr, so the parent test
//! re-runs this binary on the child test only and parses the child's stderr. Its own binary: a
//! drain timeout latches prefetch off for the rest of the process.
//!
//! Needs a GPU (the child fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test moe_prefetch_moment_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{
    prefetch_test, raw_free_tracked, raw_malloc_device_only, raw_memcpy_h2d, raw_moe_prefetch_drain,
    raw_moe_prefetch_stage, GpuDevice, HostBuffer, PrefetchStage,
};
use std::time::{Duration, Instant};

const CHILD_ENV: &str = "LAIATH_PF_MOMENT_CHILD";
const SITE: &str = "moe_prefetch.drain";

/// Device buffer holding `bytes` (zero-filled to `n` bytes when `bytes` is shorter).
fn dev(n: usize, bytes: &[u8]) -> *mut u8 {
    let p = raw_malloc_device_only(n);
    assert!(!p.is_null(), "raw_malloc_device_only({n})");
    let mut v = vec![0u8; n];
    v[..bytes.len()].copy_from_slice(bytes);
    assert_eq!(raw_memcpy_h2d(p, v.as_ptr(), n), 0, "h2d");
    p
}

/// Child half: returns at once unless `LAIATH_PF_MOMENT_CHILD` is set. Holds the worker, stages one
/// job (starts the worker), drains (times out: rc 1), releases the worker, tears the runtime down.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_drain_moment_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let (p, sb) = (4usize, 4096usize);
    let table: Vec<u8> = (0..64u64).flat_map(|k| (0x1000_0000 + k * 0x1000).to_le_bytes()).collect();
    let idx: Vec<u8> = [0i32, 1, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let wgt: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let bufs = [
        (dev(table.len(), &table), table.len()),
        (dev(idx.len(), &idx), idx.len()),
        (dev(wgt.len(), &wgt), wgt.len()),
        (dev(16 * p, &[]), 16 * p),
        (dev(8 * p, &[]), 8 * p),
        (dev(2 * p * sb, &[]), 2 * p * sb),
        (dev(16, &[]), 16),
    ];
    let plan = HostBuffer::new(32 * p).expect("malloc_host plan mirror");
    unsafe { std::ptr::write_bytes(plan.as_mut_ptr(), 0, 32 * p) };

    prefetch_test::set_flags(prefetch_test::HOLD_WORKER);
    let rc = raw_moe_prefetch_stage(&PrefetchStage {
        table_layer: bufs[0].0 as *const u64, pred_idx: bufs[1].0 as *const i32, pred_wgt: bufs[2].0 as *const f32,
        n_tok: 1, n_used: 4, key_base: 0, vram_lo: 0, vram_hi: 0,
        tags: bufs[3].0 as *mut u64, used: bufs[4].0 as *mut u32, plan: plan.as_mut_ptr() as *mut u64,
        slots: bufs[5].0, slot_bytes: sb, p, parity: 0, generation: 1, pf: bufs[6].0 as *mut u32, min_wgt: 0.0,
    });
    assert_eq!(rc, 0, "stage");
    let t0 = Instant::now();
    let rc = raw_moe_prefetch_drain();
    eprintln!("[child] drain rc={rc} elapsed_ms={}", t0.elapsed().as_millis());
    assert_eq!(rc, 1, "drain behind a held worker must time out (rc 1)");

    // Release the worker: the latch discards the job (nothing touched), then the fence completes.
    prefetch_test::set_flags(0);
    let tw = Instant::now();
    while prefetch_test::stats().done < 1 {
        assert!(tw.elapsed() < Duration::from_secs(10), "worker did not pop the job after release");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(prefetch_test::stats().discarded, 1, "the job must be discarded by the drain-timeout latch");
    for (ptr, n) in bufs {
        raw_free_tracked(ptr, n);
    }
    drop(plan);
    drop(gpu); // runtime teardown: pf_shutdown (drain latched -> rc 1 at once; the worker stops in time)
    eprintln!("PF_MOMENT_CHILD_DONE");
}

fn kv<'a>(toks: &[&'a str], key: &str) -> Option<&'a str> {
    toks.iter().find_map(|t| t.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_drain_timeout_emits_moment() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    // Exactly one spawn of this binary, on the child test only.
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["prefetch_drain_moment_child", "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn child test binary");
    let pid = child.id().to_string();
    let out = child.wait_with_output().expect("wait for child test binary");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let stderr = stderr.replace("\r\n", "\n"); // Windows CRT text-mode stderr writes \n as \r\n (moe_prefetch.cpp emit_moment)
    eprintln!("---- child stderr ----\n{stderr}---- end child stderr ----");
    assert!(out.status.success(), "child failed: {:?}", out.status);
    assert!(stderr.contains("PF_MOMENT_CHILD_DONE"), "child did not finish");

    let lines: Vec<&str> = stderr.lines().filter(|l| l.starts_with("[laiath] ")).collect();
    // One drain timeout -> exactly the 5 lines of one block, in order, contiguous among [laiath] lines;
    // no shutdown block (the released worker stops within the bound).
    assert_eq!(lines.len(), 5, "expected one DEADLINE-MISS + MOMENT block: {lines:#?}");
    let toks: Vec<Vec<&str>> = lines.iter().map(|l| l["[laiath] ".len()..].split_whitespace().collect()).collect();
    let kinds: Vec<&str> = toks.iter().map(|t| t[0]).collect();
    assert_eq!(kinds, ["DEADLINE-MISS", "MOMENT", "MOMENT-ROW", "MOMENT-ROW", "MOMENT-END"]);
    for t in &toks {
        assert_eq!(t[1], format!("site={SITE}"), "{t:?}");
        assert_eq!(t[2], format!("pid={pid}"), "{t:?}");
    }
    // The block lines are adjacent in the raw stderr (one write).
    let start = stderr.find(lines[0]).unwrap();
    let block_len: usize = lines.iter().map(|l| l.len() + 1).sum();
    assert_eq!(&stderr[start..start + block_len], lines.iter().map(|l| format!("{l}\n")).collect::<String>());

    let miss = &toks[0];
    assert_eq!(kv(miss, "timeout_ms"), Some("1000"));
    assert_eq!(kv(miss, "wait"), Some("fence"));
    let waited: u64 = kv(miss, "waited_ms").and_then(|v| v.parse().ok()).expect("waited_ms=<n>");
    assert!(waited >= 990, "waited_ms={waited}");
    assert_eq!(lines[1], format!("[laiath] MOMENT site={SITE} pid={pid} status=ok rows=2"));
    assert_eq!(
        &toks[2][3..],
        ["timeout_ms=1000", "fence_id=1", "fifo=2", "jobs_in_fifo=1", "fence_next=1", "fence_done=0", "latch=2"]
    );
    let w = &toks[3][3..];
    assert_eq!(&w[..3], ["w=0", "phase=hold", "seq=0"], "{w:?}");
    let in_phase: u64 = kv(w, "in_phase_ms").and_then(|v| v.parse().ok()).expect("in_phase_ms=<n>");
    assert!(in_phase >= 500, "held worker in_phase_ms={in_phase} (held since before the 1000 ms drain wait)");
    assert_eq!(w.len(), 4, "{w:?}");
    assert_eq!(lines[4], format!("[laiath] MOMENT-END site={SITE} pid={pid}"));
    // The decision itself is unchanged: the legacy drain-timeout line follows the block.
    let legacy = stderr.find("[LAIATH] moe_prefetch drain timeout bound_ms=1000").expect("legacy drain timeout line");
    assert!(legacy > start, "legacy line must follow the block");
    eprintln!("[moment] site={SITE} waited_ms={waited} in_phase_ms={in_phase} lines=5");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
