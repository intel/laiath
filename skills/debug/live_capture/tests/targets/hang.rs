// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Live-capture acceptance target: four workers share one stack (hang_worker), main writes a heartbeat.
// Usage: hang <heartbeat-file>
use std::thread;
use std::time::Duration;

#[inline(never)]
fn hang_worker() {
    let mut n: u64 = 0;
    loop {
        n = std::hint::black_box(n.wrapping_add(1));
        thread::sleep(Duration::from_millis(50));
    }
}

fn main() {
    let hb = std::env::args().nth(1).expect("usage: hang <heartbeat-file>");
    for i in 0..4 {
        thread::Builder::new()
            .name(format!("worker-{i}"))
            .spawn(hang_worker)
            .unwrap();
    }
    let mut counter: u64 = 0;
    loop {
        counter += 1;
        let _ = std::fs::write(&hb, counter.to_string());
        thread::sleep(Duration::from_millis(200));
    }
}
