// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MOMENT diagnostics block (plan §17.2, C-MOMENT2): what the engine prints when a deadline is missed.
//!
//! Every deadline site calls [`deadline_miss`]: the `[laiath] DEADLINE-MISS` line first and unconditionally (a crash or
//! hang while reading the rows still leaves the signal), then one MOMENT block (rows, or `status=failed reason=<token>`)
//! written with a single `write_all` on the locked stderr so other threads' lines cannot interleave inside it.
//!
//! ```text
//! [laiath] DEADLINE-MISS site=<site> pid=<pid> <detail k=v ...>
//! [laiath] MOMENT site=<site> pid=<pid> status=ok rows=<n>
//! [laiath] MOMENT-ROW site=<site> pid=<pid> <row>      (n times)
//! [laiath] MOMENT-END site=<site> pid=<pid>
//! ```
//! or `[laiath] MOMENT site=<site> pid=<pid> status=failed reason=<token>` then `MOMENT-END`. `<site>` matches
//! `[a-z0-9_.]+`; reasons: `no-phases`, `pool-not-started`, `ffi-rc-<n>`, `panic`, `unwinding`.
//!
//! Not feature-gated (RA-15): the grammar and its tests build without `sycl`.

use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};

use laiath_kernels::cpu_expert_phase::CpuExpWorkerPhase;

const TAG: &str = "[laiath]";

/// Keep a row on one line (the grammar is line based).
fn one_line(s: &str) -> String {
    s.replace(['\n', '\r'], " ")
}

/// `[laiath] DEADLINE-MISS site=<site> pid=<pid> <detail>` (with trailing newline).
pub fn format_miss_line(site: &str, pid: u32, detail: &str) -> String {
    let d = one_line(detail);
    let d = d.trim();
    if d.is_empty() {
        format!("{TAG} DEADLINE-MISS site={site} pid={pid}\n")
    } else {
        format!("{TAG} DEADLINE-MISS site={site} pid={pid} {d}\n")
    }
}

/// The MOMENT block as one String (every line ends with `\n`). Pure. `rows` is `Err(reason)` when the rows could not
/// be read; whitespace in a reason is replaced by `_` so the token stays one word.
pub fn format_block(site: &str, pid: u32, rows: Result<Vec<String>, &str>) -> String {
    let mut out = String::new();
    match rows {
        Ok(rows) => {
            out.push_str(&format!("{TAG} MOMENT site={site} pid={pid} status=ok rows={}\n", rows.len()));
            for r in &rows {
                out.push_str(&format!("{TAG} MOMENT-ROW site={site} pid={pid} {}\n", one_line(r)));
            }
        }
        Err(reason) => {
            let token: String = reason.chars().map(|c| if c.is_whitespace() { '_' } else { c }).collect();
            out.push_str(&format!("{TAG} MOMENT site={site} pid={pid} status=failed reason={token}\n"));
        }
    }
    out.push_str(&format!("{TAG} MOMENT-END site={site} pid={pid}\n"));
    out
}

/// Pool rows: the `leader` row first (the caller's `timeout_ms=... seq=...` text), then one row per worker:
/// `w=<i> phase=<name> seq=<seq> in_phase_ms=<in_phase_ns / 1_000_000>`. `in_phase_ns` is read on the pool's own clock
/// inside the FFI call, so it is printed as is (never derived from `t_enter_ns`). Pure.
pub fn format_pool_rows(leader: &str, workers: &[CpuExpWorkerPhase]) -> Vec<String> {
    let mut rows = Vec::with_capacity(workers.len() + 1);
    rows.push(leader.to_string());
    for (i, w) in workers.iter().enumerate() {
        rows.push(format!(
            "w={i} phase={} seq={} in_phase_ms={}",
            w.name(),
            w.seq,
            w.in_phase_ns / 1_000_000
        ));
    }
    rows
}

#[cfg(test)]
thread_local! {
    static TEST_BLOCKS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Test capture: the blocks `deadline_miss` emitted on this thread since the last call (cfg(test) only; production
/// prints only). Every deadline site runs on the caller's thread, so the test thread sees them.
#[cfg(test)]
pub fn take_test_blocks() -> Vec<String> {
    TEST_BLOCKS.with(|b| std::mem::take(&mut *b.borrow_mut()))
}

/// One locked `write_all` (the reentrant stderr lock is the one `eprintln!` takes, so Rust threads cannot interleave).
fn emit(text: &str) {
    let mut e = std::io::stderr().lock();
    let _ = e.write_all(text.as_bytes());
    let _ = e.flush();
}

/// A deadline at `site` was missed. Prints the DEADLINE-MISS line (with `detail`, `k=v` text) first, then runs
/// `rows_fn` and prints the MOMENT block. `rows_fn` runs under `catch_unwind` (`reason=panic`) and is never called
/// while this thread is already unwinding (`reason=unwinding`): a panic there would abort the process (DA-32).
pub fn deadline_miss<F>(site: &str, detail: &str, rows_fn: F)
where
    F: FnOnce() -> Result<Vec<String>, &'static str>,
{
    let pid = std::process::id();
    emit(&format_miss_line(site, pid, detail));
    let rows = if std::thread::panicking() {
        Err("unwinding")
    } else {
        match catch_unwind(AssertUnwindSafe(rows_fn)) {
            Ok(r) => r,
            Err(_) => Err("panic"),
        }
    };
    let block = format_block(site, pid, rows);
    #[cfg(test)]
    TEST_BLOCKS.with(|b| b.borrow_mut().push(block.clone()));
    emit(&block);
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_kernels::cpu_expert_phase::CpuExpWorkerPhase;

    fn w(phase: u32, seq: u32, t_enter_ns: u64, in_phase_ns: u64) -> CpuExpWorkerPhase {
        CpuExpWorkerPhase { phase, seq, t_enter_ns, in_phase_ns }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn format_block_ok() {
        let s = format_block(
            "cpu_expert.join",
            42,
            Ok(vec!["timeout_ms=20 seq=3".to_string(), "w=0 phase=hold\nseq=3".to_string()]),
        );
        assert_eq!(
            s,
            "[laiath] MOMENT site=cpu_expert.join pid=42 status=ok rows=2\n\
             [laiath] MOMENT-ROW site=cpu_expert.join pid=42 timeout_ms=20 seq=3\n\
             [laiath] MOMENT-ROW site=cpu_expert.join pid=42 w=0 phase=hold seq=3\n\
             [laiath] MOMENT-END site=cpu_expert.join pid=42\n"
        );
        assert_eq!(
            format_miss_line("cpu_expert.join", 42, "timeout_ms=20 waited_ms=21"),
            "[laiath] DEADLINE-MISS site=cpu_expert.join pid=42 timeout_ms=20 waited_ms=21\n"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn format_block_failed() {
        assert_eq!(
            format_block("disk_backing.spill_wait", 7, Err("no-phases")),
            "[laiath] MOMENT site=disk_backing.spill_wait pid=7 status=failed reason=no-phases\n\
             [laiath] MOMENT-END site=disk_backing.spill_wait pid=7\n"
        );
        // A reason with whitespace stays one token.
        assert!(format_block("s", 1, Err("ffi rc 3")).contains("reason=ffi_rc_3\n"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn format_pool_rows_grammar() {
        // t_enter_ns is on the pool's own clock and must not feed in_phase_ms; phase 99 is an unknown code.
        let ws = [w(1, 7, u64::MAX, 12_345_678), w(10, 6, 5, 999_999), w(99, 0, 0, 3_000_000_000)];
        let rows = format_pool_rows("timeout_ms=20 seq=7", &ws);
        assert_eq!(
            rows,
            vec![
                "timeout_ms=20 seq=7",
                "w=0 phase=hold seq=7 in_phase_ms=12",
                "w=1 phase=idle seq=6 in_phase_ms=0",
                "w=2 phase=unknown seq=0 in_phase_ms=3000",
            ]
        );
        assert_eq!(format_pool_rows("timeout_ms=20", &[]), vec!["timeout_ms=20"]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn deadline_miss_panic_and_unwinding_reasons() {
        take_test_blocks();
        deadline_miss("moment.t_panic", "", || panic!("rows_fn blew up"));
        let b = take_test_blocks();
        assert_eq!(b.len(), 1);
        assert!(b[0].contains("status=failed reason=panic\n"), "{}", b[0]);

        // While this thread unwinds, rows_fn must not run (DA-32): the flag proves it was never called.
        struct OnDrop;
        impl Drop for OnDrop {
            fn drop(&mut self) {
                let called = std::cell::Cell::new(false);
                deadline_miss("moment.t_unwind", "", || {
                    called.set(true);
                    Ok(vec![])
                });
                assert!(!called.get());
            }
        }
        let r = std::thread::spawn(|| {
            let _g = OnDrop;
            panic!("unwind on purpose");
        })
        .join();
        assert!(r.is_err());
        // The unwinding thread's capture is thread-local to it; the contract here is no abort and no double panic.
    }

    /// Child half of `emit_child_stderr_contract`: returns at once unless `LAIATH_MOMENT_CHILD` is set, so a plain
    /// `cargo test` run is unaffected. Two threads call `deadline_miss` (N times each) while a third prints noise.
    /// Every loop is bounded by a constant; nothing here spawns a process.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn emit_child_only() {
        if std::env::var_os("LAIATH_MOMENT_CHILD").is_none() {
            return;
        }
        let noise = std::thread::spawn(|| {
            for i in 0..NOISE {
                eprintln!("[noise] interleave {i}");
            }
        });
        let mut hs = Vec::new();
        for site in ["moment.t_a", "moment.t_b"] {
            hs.push(std::thread::spawn(move || {
                for i in 0..N {
                    deadline_miss(site, &format!("timeout_ms=20 n={i}"), || {
                        if site == "moment.t_b" && i % 2 == 1 {
                            Err("no-phases")
                        } else {
                            Ok(format_pool_rows(
                                &format!("timeout_ms=20 seq={i}"),
                                &[w(1, i as u32, 1, 5_000_000), w(2, i as u32, 2, 6_000_000)],
                            ))
                        }
                    });
                }
            }));
        }
        for h in hs {
            assert!(h.join().is_ok(), "joined thread panicked");
        }
        assert!(noise.join().is_ok(), "joined thread panicked");
    }

    const N: usize = 20;
    const NOISE: usize = 200;

    /// `key=value` token lookup in a whitespace split line.
    fn kv<'a>(toks: &[&'a str], key: &str) -> Option<&'a str> {
        toks.iter().find_map(|t| t.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
    }

    fn site_ok(s: &str) -> bool {
        !s.is_empty() && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '.')
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn emit_child_stderr_contract() {
        // The child re-enters this binary on `emit_child_only` only, never on this test: exactly one spawn, no loop.
        if std::env::var_os("LAIATH_MOMENT_CHILD").is_some() {
            return;
        }
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["moment::tests::emit_child_only", "--exact", "--nocapture", "--test-threads=1"])
            .env("LAIATH_MOMENT_CHILD", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn child test binary");
        let pid = child.id();
        let out = child.wait_with_output().expect("wait for child test binary");
        assert!(out.status.success(), "child failed: {}", String::from_utf8_lossy(&out.stderr));
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();

        // site -> (DEADLINE-MISS lines seen, blocks completed, failed blocks)
        let mut count: std::collections::HashMap<String, (usize, usize, usize)> = Default::default();
        // (site, rows announced, rows seen, failed block)
        let mut open: Option<(String, usize, usize, bool)> = None;
        let mut noise = 0usize;
        for line in stderr.lines() {
            if line.starts_with("[noise]") {
                noise += 1;
            }
            let rest = line.strip_prefix("[laiath] ");
            if let Some((site, n, seen, failed)) = open.as_mut() {
                // Inside a block only that block's own lines may appear (the block is one write).
                let rest = rest.unwrap_or_else(|| panic!("block of {site} interrupted by {line:?}"));
                let toks: Vec<&str> = rest.split_whitespace().collect();
                assert_eq!(kv(&toks, "site"), Some(site.as_str()), "foreign line in block: {line:?}");
                assert_eq!(kv(&toks, "pid"), Some(pid.to_string().as_str()), "{line:?}");
                match toks[0] {
                    "MOMENT-ROW" => {
                        assert!(!*failed, "row in a failed block: {line:?}");
                        *seen += 1;
                    }
                    "MOMENT-END" => {
                        assert_eq!(toks.len(), 3, "{line:?}");
                        assert_eq!(*seen, *n,"rows= vs rows seen for {site}");
                        let c = count.get_mut(site.as_str()).unwrap();
                        c.1 += 1;
                        if *failed {
                            c.2 += 1;
                        }
                        open = None;
                    }
                    other => panic!("unexpected {other} inside block: {line:?}"),
                }
                continue;
            }
            let Some(rest) = rest else { continue };
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let site = kv(&toks, "site").unwrap_or_else(|| panic!("no site=: {line:?}")).to_string();
            assert!(site_ok(&site), "{line:?}");
            assert_eq!(kv(&toks, "pid"), Some(pid.to_string().as_str()), "{line:?}");
            let c = count.entry(site.clone()).or_default();
            match toks[0] {
                "DEADLINE-MISS" => c.0 += 1,
                "MOMENT" => {
                    assert!(c.0 > c.1, "MOMENT block before its DEADLINE-MISS: {line:?}");
                    match kv(&toks, "status") {
                        Some("ok") => {
                            let n: usize = kv(&toks, "rows").and_then(|r| r.parse().ok()).expect("rows=<n>");
                            open = Some((site, n, 0, false));
                        }
                        Some("failed") => {
                            let reason = kv(&toks, "reason").expect("reason=<token>");
                            assert_eq!(reason, "no-phases");
                            open = Some((site, 0, 0, true));
                        }
                        other => panic!("bad status {other:?}: {line:?}"),
                    }
                }
                other => panic!("{other} outside a block: {line:?}"),
            }
        }
        assert!(open.is_none(), "stderr ended inside a block");
        assert_eq!(noise, NOISE, "noise thread output missing");
        assert_eq!(count["moment.t_a"], (N, N, 0));
        assert_eq!(count["moment.t_b"], (N, N, N / 2));
        assert_eq!(count.len(), 2);
    }
}
