// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Default-off host memory sampler (issue 312 memprof).
//!
//! `LAIATH_MEMPROF_HZ=<float>` (with `LAIATH_MEMTRACE_LOG=<path>`) starts one thread that
//! appends `[memprof.host] key=value ...` lines to the memtrace file sink at that rate.
//! Unset: no thread, no /proc reads, no counters read, no extra log line.

use std::collections::HashMap;
use std::fmt::Write as _;

/// Parse `/proc/meminfo`-style text (`Key:   123 kB`) into key -> first numeric value.
pub fn parse_meminfo(text: &str) -> HashMap<&str, u64> {
    let mut m = HashMap::new();
    for line in text.lines() {
        let Some((k, rest)) = line.split_once(':') else { continue };
        if let Some(v) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
            m.insert(k.trim(), v);
        }
    }
    m
}

/// Parse `key value` lines (`/proc/vmstat`) or `key:\tvalue ...` lines (`/proc/self/status`,
/// `/proc/self/io`): the first numeric token after the key (separator `:` or whitespace).
pub fn parse_kv_file(text: &str) -> HashMap<&str, u64> {
    let mut m = HashMap::new();
    for line in text.lines() {
        let mut it = line.split(|c: char| c == ':' || c.is_whitespace()).filter(|t| !t.is_empty());
        let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
        if let Ok(v) = v.parse::<u64>() {
            m.insert(k, v);
        }
    }
    m
}

/// Parse `/proc/pressure/memory`: returns (some_avg10, some_total, full_avg10, full_total).
pub fn parse_psi(text: &str) -> (String, u64, String, u64) {
    let (mut sa, mut st, mut fa, mut ft) = ("0.00".to_string(), 0, "0.00".to_string(), 0);
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let kind = it.next().unwrap_or("");
        let (mut avg, mut tot) = ("0.00".to_string(), 0u64);
        for t in it {
            if let Some(v) = t.strip_prefix("avg10=") {
                avg = v.to_string();
            } else if let Some(v) = t.strip_prefix("total=") {
                tot = v.parse().unwrap_or(0);
            }
        }
        match kind {
            "some" => (sa, st) = (avg, tot),
            "full" => (fa, ft) = (avg, tot),
            _ => {}
        }
    }
    (sa, st, fa, ft)
}

/// Start the sampler thread when `LAIATH_MEMPROF_HZ` is a positive float. Idempotent.
#[cfg(target_os = "linux")]
pub fn start_if_enabled() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let Some(hz) = std::env::var("LAIATH_MEMPROF_HZ").ok().and_then(|v| v.parse::<f64>().ok()) else {
            return;
        };
        if !(hz > 0.0 && hz.is_finite()) {
            return;
        }
        let period = std::time::Duration::from_secs_f64(1.0 / hz);
        let _ = std::thread::Builder::new().name("memprof-host".into()).spawn(move || loop {
            crate::memtrace::file_log(format_args!("[memprof.host] {}", sample_line()));
            std::thread::sleep(period);
        });
    });
}

#[cfg(not(target_os = "linux"))]
pub fn start_if_enabled() {}

#[cfg(target_os = "linux")]
fn sample_line() -> String {
    let rd = |p: &str| std::fs::read_to_string(p).unwrap_or_default();
    let mi_t = rd("/proc/meminfo");
    let mi = parse_meminfo(&mi_t);
    let vm_t = rd("/proc/vmstat");
    let vm = parse_kv_file(&vm_t);
    let st_t = rd("/proc/self/status");
    let st = parse_kv_file(&st_t);
    let io_t = rd("/proc/self/io");
    let io = parse_kv_file(&io_t);
    let (sa, stt, fa, ft) = parse_psi(&rd("/proc/pressure/memory"));
    let g = |m: &HashMap<&str, u64>, k: &str| m.get(k).copied().unwrap_or(0);
    let mut o = String::new();
    for k in ["MemAvailable", "MemFree", "Cached", "Dirty", "Writeback", "SwapFree", "Mapped"] {
        let _ = write!(o, "{}={} ", k, g(&mi, k));
    }
    let _ = write!(o, "psi_some_avg10={sa} psi_some_total={stt} psi_full_avg10={fa} psi_full_total={ft} ");
    for k in ["pgmajfault", "pgpgin", "pswpin", "pswpout"] {
        let _ = write!(o, "{}={} ", k, g(&vm, k));
    }
    for k in ["VmRSS", "RssFile", "RssAnon", "RssShmem"] {
        let _ = write!(o, "{}={} ", k, g(&st, k));
    }
    let _ = write!(o, "rchar={} read_bytes={} ", g(&io, "rchar"), g(&io, "read_bytes"));
    #[cfg(feature = "sycl")]
    let (sr, sb, sn) = crate::model::ssd_io_pool::store_io_counters();
    #[cfg(not(feature = "sycl"))]
    let (sr, sb, sn) = (0u64, 0u64, 0u64);
    let _ = write!(o, "store_reads={sr} store_bytes={sb} store_read_ns={sn} ");
    let _ = write!(
        o,
        "gpu_live={} host_pinned_live={}",
        laiath_kernels::vram_tracker::snapshot().0,
        laiath_kernels::vram_tracker::host_pinned_snapshot().0
    );
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn meminfo_parse() {
        let m = parse_meminfo("MemTotal:       16000 kB\nMemAvailable:    1234 kB\nbad line\nCached:  55 kB\n");
        assert_eq!(m["MemAvailable"], 1234);
        assert_eq!(m["Cached"], 55);
        assert!(!m.contains_key("bad line"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_parse_status_vmstat_io() {
        let st = parse_kv_file("Name:\tx\nVmRSS:\t  4096 kB\nRssFile:\t12 kB\n");
        assert_eq!(st["VmRSS"], 4096);
        assert_eq!(st["RssFile"], 12);
        assert!(!st.contains_key("Name"));
        let vm = parse_kv_file("pgmajfault 77\npgpgin 9\n");
        assert_eq!(vm["pgmajfault"], 77);
        let io = parse_kv_file("rchar: 100\nread_bytes: 4096\n");
        assert_eq!(io["rchar"], 100);
        assert_eq!(io["read_bytes"], 4096);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn psi_parse() {
        let t = "some avg10=1.50 avg60=0.00 avg300=0.00 total=1000\nfull avg10=0.25 avg60=0.00 avg300=0.00 total=500\n";
        assert_eq!(parse_psi(t), ("1.50".to_string(), 1000, "0.25".to_string(), 500));
        assert_eq!(parse_psi(""), ("0.00".to_string(), 0, "0.00".to_string(), 0));
    }
}
