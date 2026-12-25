// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Stuck / quiet fixture targets for the harness liveness judge (one binary, argv[1] picks the mode).
//   stuck spin                  worker threads in spin_worker run a tight loop forever, no output
//   stuck deadlock              two threads each hold one mutex and wait forever on the other's
//   stuck gpuwait               worker threads block forever inside zeEventHostSynchronize (GPU-wait frame)
//   stuck phased <secs>         one process, threads started in sequence alternating phase_a / phase_b
//                               (CPU busy, frames move between sample windows), then exit 0
//   stuck quiet-children <secs> re-execs `stuck burn 1500` in sequence for <secs> seconds (pids churn), exit 0
//   stuck burn <ms>             busy loop for <ms> then exit 0
//   stuck tick <n>              calls probe_tick(i) once per 100 ms for i in 0..n, prints `tick <i>` (flushed)
//                               after each call, then exit 0; probe_never(i) exists but is never called
//                               (probe live target: a probe at probe_tick hits, one at probe_never never does)
// Every mode writes READY to the file named by env READY once its threads run. There is deliberately no
// periodic heartbeat: a heartbeat write would be output/io progress and mask a stuck verdict.
// Termination: spin / deadlock / gpuwait run until the harness kills them; phased, quiet-children and burn are
// bounded by their argument (quiet-children re-execs only `burn`, which never spawns); tick runs n iterations.
use std::hint::black_box;
use std::io::Write;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

static GPU_LOCK: Mutex<bool> = Mutex::new(false);
static GPU_CV: Condvar = Condvar::new();

fn write_ready() {
    if let Ok(path) = std::env::var("READY") {
        let _ = std::fs::write(path, "READY");
    }
}

fn busy_for(d: Duration) {
    let start = Instant::now();
    let mut n: u64 = 0;
    while start.elapsed() < d {
        for _ in 0..100_000 {
            n = black_box(n.wrapping_add(1));
        }
    }
    black_box(n);
}

#[inline(never)]
fn spin_worker() {
    let mut n: u64 = 0;
    loop {
        n = black_box(n.wrapping_add(1));
    }
}

#[inline(never)]
fn phase_a(ms: u64) {
    busy_for(Duration::from_millis(ms));
}

#[inline(never)]
fn phase_b(ms: u64) {
    busy_for(Duration::from_millis(ms));
}

// Stands in for the Level Zero host wait: matches stacks._GPU_WAIT and stays a distinct frame under -O.
#[no_mangle]
#[inline(never)]
pub extern "C" fn zeEventHostSynchronize(_event: usize) -> i32 {
    let mut guard = GPU_LOCK.lock().unwrap();
    while !*guard {
        guard = GPU_CV.wait(guard).unwrap();
    }
    black_box(0)
}

#[inline(never)]
fn gpu_worker() {
    black_box(zeEventHostSynchronize(black_box(1)));
}

// Probe targets: unmangled and non-inlined so `dprintf probe_tick` (gdb) and `bp probe_tick` (cdb) resolve by name.
#[no_mangle]
#[inline(never)]
pub extern "C" fn probe_tick(i: u64) -> u64 {
    black_box(i.wrapping_add(1))
}

// Never called: the call site in `tick` is guarded by a condition that is false at run time.
#[no_mangle]
#[inline(never)]
pub extern "C" fn probe_never(i: u64) -> u64 {
    black_box(i.wrapping_add(2))
}

fn park_forever() -> ! {
    loop {
        thread::sleep(Duration::from_secs(3600));
    }
}

fn arg_num(i: usize, what: &str) -> u64 {
    std::env::args()
        .nth(i)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            eprintln!("usage: stuck <mode> <{}>", what);
            std::process::exit(2);
        })
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    match mode.as_str() {
        "spin" => {
            for i in 0..2 {
                thread::Builder::new()
                    .name(format!("spin-{}", i))
                    .spawn(spin_worker)
                    .unwrap();
            }
            thread::sleep(Duration::from_millis(300));
            write_ready();
            park_forever();
        }
        "deadlock" => {
            let a = Arc::new(Mutex::new(()));
            let b = Arc::new(Mutex::new(()));
            let (a1, b1) = (a.clone(), b.clone());
            let (a2, b2) = (a.clone(), b.clone());
            thread::spawn(move || {
                let _ga = a1.lock().unwrap();
                thread::sleep(Duration::from_millis(300));
                let _gb = b1.lock().unwrap();
            });
            thread::spawn(move || {
                let _gb = b2.lock().unwrap();
                thread::sleep(Duration::from_millis(300));
                let _ga = a2.lock().unwrap();
            });
            thread::sleep(Duration::from_millis(600));
            write_ready();
            park_forever();
        }
        "gpuwait" => {
            for i in 0..2 {
                thread::Builder::new()
                    .name(format!("gpuwait-{}", i))
                    .spawn(gpu_worker)
                    .unwrap();
            }
            thread::sleep(Duration::from_millis(300));
            write_ready();
            park_forever();
        }
        "phased" => {
            let secs = arg_num(2, "secs");
            let deadline = Instant::now() + Duration::from_secs(secs);
            let mut first = true;
            let mut a_next = true;
            while Instant::now() < deadline {
                let h = thread::spawn(move || {
                    if a_next {
                        phase_a(1000);
                    } else {
                        phase_b(1000);
                    }
                });
                if first {
                    write_ready();
                    first = false;
                }
                h.join().unwrap();
                a_next = !a_next;
            }
        }
        "quiet-children" => {
            let secs = arg_num(2, "secs");
            let exe = std::env::current_exe().unwrap();
            let deadline = Instant::now() + Duration::from_secs(secs);
            write_ready();
            while Instant::now() < deadline {
                let _ = std::process::Command::new(&exe)
                    .args(["burn", "1500"])
                    .env_remove("READY")
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
            }
        }
        "burn" => {
            let ms = arg_num(2, "ms");
            write_ready();
            busy_for(Duration::from_millis(ms));
        }
        "tick" => {
            let n = arg_num(2, "n");
            write_ready();
            for i in 0..n {
                black_box(probe_tick(black_box(i)));
                if black_box(i) == u64::MAX {
                    black_box(probe_never(i));
                }
                println!("tick {}", i);
                let _ = std::io::stdout().flush();
                thread::sleep(Duration::from_millis(100));
            }
        }
        _ => {
            eprintln!("usage: stuck <spin|deadlock|gpuwait|phased <secs>|quiet-children <secs>|burn <ms>|tick <n>>");
            std::process::exit(2);
        }
    }
}
