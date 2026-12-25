// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Live-capture acceptance target: one crash per run, selected by argv[1].
//   av     null write (SIGSEGV / access violation)
//   abort  panic (build with -C panic=abort)
//   throw  Windows only: RaiseException(0xE06D7363); on other platforms prints "throw: windows-only", exit 2
#[inline(never)]
fn fault_here() {
    unsafe { std::ptr::write_volatile(std::hint::black_box(std::ptr::null_mut::<u32>()), 1) }
}

#[inline(never)]
fn panic_here() {
    panic!("panic_here");
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn RaiseException(code: u32, flags: u32, n: u32, args: *const usize);
}

#[cfg(windows)]
#[inline(never)]
fn raise_cxx_like() {
    unsafe { RaiseException(0xE06D7363, 0, 0, std::ptr::null()) }
}

#[cfg(windows)]
fn throw_mode() {
    raise_cxx_like();
}

#[cfg(not(windows))]
fn throw_mode() {
    println!("throw: windows-only");
    std::process::exit(2);
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    eprintln!("pid {} mode {}", std::process::id(), mode);
    match mode.as_str() {
        "av" => fault_here(),
        "abort" => panic_here(),
        "throw" => throw_mode(),
        _ => {
            eprintln!("modes: av abort throw");
            std::process::exit(2);
        }
    }
}
