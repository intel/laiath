// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! K-U1 (task 12-08-inkling-2-mini-enable-s4-perf, `wp/WP-PF2-KERNEL.md`): bitwise ULT for
//! `laiath_inkling2_message_gate_combine_f32` (esimd_elementwise.cpp) against the HEAD launch
//! chain at the end of `inkling2_loop/driver.rs` `message_gate_rows`:
//! `logit_softcap(gf, 1)`, `logit_softcap(gg, 1)`, `esimd_mul(gf, h, gt)`, `esimd_mul(gg, msg, out)`,
//! `scaled_add(out, h, 1)`, `scaled_add(out, gt, -1)`.
//!   1. n in 1..=65 (every tail length), 127, 7, 4096+5, 512*2304, 512*3072: random f32 in
//!      [-30, 30] plus specials (0, -0, +/-inf, NaN, subnormals, +/-20.5, +/-20 around the tanh
//!      clamp, f32 max) placed in the full-chunk and tail regions of every input: the output bits
//!      equal the chain's (diff == 0, NaN included), and gf / gg are left unchanged;
//!   2. bad calls (null, n <= 0, out overlapping an input) return -4;
//!   3. timing at n = 512*2304 (fused vs the 6-launch chain), `INK2-MSGGATE-TIME`.
//!
//! Run:
//! ```cmd
//! cd laiath && cargo test -p laiath-kernels --features sycl --release \
//!   --test gpu_inkling2_msggate_ult -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const H: usize = 2304;

fn prand(seed: u64, i: usize) -> f32 {
    let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 60.0 - 30.0
}

const SPECIALS: [f32; 14] = [
    0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0e-40, -1.0e-40,
    20.5, -20.5, 20.0, -20.0, 19.999, f32::MAX, f32::MIN_POSITIVE,
];

/// Random values with the specials written at the head and (when it exists) the tail chunk;
/// `rot` shifts the specials so the four inputs see different pairings.
fn gen_in(n: usize, seed: u64, rot: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n).map(|i| prand(seed, i)).collect();
    let ns = SPECIALS.len();
    for k in 0..ns.min(n) {
        v[k] = SPECIALS[(k + rot) % ns];
    }
    let tail0 = n / 64 * 64;
    if tail0 >= ns && tail0 < n {
        for k in 0..ns.min(n - tail0) {
            v[tail0 + k] = SPECIALS[(k + rot + 3) % ns];
        }
    }
    v
}

fn up(gpu: &GpuDevice, v: &[f32]) -> DeviceBuffer<f32> {
    let b = gpu.alloc::<f32>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

fn down(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    b.copy_to_host(&mut v).expect("d2h");
    v
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The HEAD chain of message_gate_rows (gf / gg overwritten in place, as there).
unsafe fn chain(gf: &DeviceBuffer<f32>, gg: &DeviceBuffer<f32>, h: &DeviceBuffer<f32>, msg: &DeviceBuffer<f32>,
                gt: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, n: usize) {
    let n = n as i32;
    unsafe {
        assert_eq!(ew::laiath_esimd_logit_softcap(gf.as_mut_ptr(), 1.0, n), 0);
        assert_eq!(ew::laiath_esimd_logit_softcap(gg.as_mut_ptr(), 1.0, n), 0);
        assert_eq!(ew::laiath_esimd_mul(gf.as_ptr(), h.as_ptr(), gt.as_mut_ptr(), n), 0);
        assert_eq!(ew::laiath_esimd_mul(gg.as_ptr(), msg.as_ptr(), out.as_mut_ptr(), n), 0);
        assert_eq!(ew::laiath_scaled_add(out.as_mut_ptr(), h.as_ptr(), 1.0, n), 0);
        assert_eq!(ew::laiath_scaled_add(out.as_mut_ptr(), gt.as_ptr(), -1.0, n), 0);
    }
}

/// Returns (number of differing elements, first differing index).
fn check_one(gpu: &GpuDevice, n: usize, seed: u64) -> (usize, Option<usize>) {
    let vf = gen_in(n, seed, 0);
    let vg = gen_in(n, seed + 1, 5);
    let vh = gen_in(n, seed + 2, 9);
    let vm = gen_in(n, seed + 3, 12);
    let (cf, cg, dh, dm) = (up(gpu, &vf), up(gpu, &vg), up(gpu, &vh), up(gpu, &vm));
    let gt = gpu.alloc::<f32>(n).expect("alloc");
    let cout = gpu.alloc::<f32>(n).expect("alloc");
    unsafe { chain(&cf, &cg, &dh, &dm, &gt, &cout, n) };
    let want = down(&cout, n);

    let (ff, fg) = (up(gpu, &vf), up(gpu, &vg));
    let fout = up(gpu, &vec![f32::from_bits(0x7FC0_DEAD); n]);
    let rc = unsafe {
        ew::laiath_inkling2_message_gate_combine_f32(ff.as_ptr(), fg.as_ptr(), dh.as_ptr(), dm.as_ptr(),
                                                     fout.as_mut_ptr(), n as i32)
    };
    assert_eq!(rc, 0, "n={n}: combine rc");
    let got = down(&fout, n);
    assert_eq!(bits(&down(&ff, n)), bits(&vf), "n={n}: gf modified");
    assert_eq!(bits(&down(&fg, n)), bits(&vg), "n={n}: gg modified");
    let (wb, gb) = (bits(&want), bits(&got));
    let mut nd = 0usize;
    let mut first = None;
    for i in 0..n {
        if wb[i] != gb[i] {
            if first.is_none() {
                first = Some(i);
                eprintln!("  n={n} first diff at {i}: gf={:e} gg={:e} h={:e} msg={:e} want={:e} ({:#010x}) got={:e} ({:#010x})",
                          vf[i], vg[i], vh[i], vm[i], want[i], wb[i], got[i], gb[i]);
            }
            nd += 1;
        }
    }
    (nd, first)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_message_gate_combine_bitwise_vs_chain() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut ns: Vec<usize> = (1..=65).collect();
    ns.extend_from_slice(&[127, 7, 4096 + 5, 512 * H, 512 * 3072]);
    let mut total = 0usize;
    for (k, &n) in ns.iter().enumerate() {
        let (nd, _) = check_one(&gpu, n, 0x1000 + k as u64 * 17);
        if n <= 65 && nd == 0 {
            continue;
        }
        println!("INK2-MSGGATE-BITWISE n={n} diff={nd}");
        total += nd;
    }
    println!("INK2-MSGGATE-BITWISE n=1..65 diff=(see above if non-zero)");
    assert_eq!(total, 0, "fused message-gate combine differs from the HEAD chain in {total} values");
    println!("*** PASS *** inkling2 message-gate combine bitwise == HEAD chain");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_message_gate_combine_bad_calls() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = 256usize;
    let a = gpu.alloc::<f32>(4 * n).expect("alloc");
    let o = gpu.alloc::<f32>(n).expect("alloc");
    let p = a.as_ptr();
    let call = |gf: *const f32, gg: *const f32, h: *const f32, m: *const f32, out: *mut f32, n: i32| unsafe {
        ew::laiath_inkling2_message_gate_combine_f32(gf, gg, h, m, out, n)
    };
    let (g1, g2, g3, g4) = unsafe { (p, p.add(n), p.add(2 * n), p.add(3 * n)) };
    assert_eq!(call(g1, g2, g3, g4, o.as_mut_ptr(), n as i32), 0);
    assert_eq!(call(g1, g2, g3, g4, o.as_mut_ptr(), 0), -4);
    assert_eq!(call(std::ptr::null(), g2, g3, g4, o.as_mut_ptr(), n as i32), -4);
    assert_eq!(call(g1, g2, g3, g4, std::ptr::null_mut(), n as i32), -4);
    // out == h, and out overlapping msg by one element.
    assert_eq!(call(g1, g2, g3, g4, g3 as *mut f32, n as i32), -4);
    assert_eq!(call(g1, g2, g3, g4, unsafe { g4.sub(n - 1) } as *mut f32, n as i32), -4);
    gpu.sync();
    println!("*** PASS *** inkling2 message-gate combine bad calls");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_message_gate_combine_time() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = 512 * H;
    let (gf, gg, h, m) = (up(&gpu, &gen_in(n, 1, 0)), up(&gpu, &gen_in(n, 2, 0)), up(&gpu, &gen_in(n, 3, 0)), up(&gpu, &gen_in(n, 4, 0)));
    let gt = gpu.alloc::<f32>(n).expect("alloc");
    let out = gpu.alloc::<f32>(n).expect("alloc");
    const IT: usize = 200;
    for _ in 0..10 {
        unsafe { chain(&gf, &gg, &h, &m, &gt, &out, n) };
        unsafe { ew::laiath_inkling2_message_gate_combine_f32(gf.as_ptr(), gg.as_ptr(), h.as_ptr(), m.as_ptr(), out.as_mut_ptr(), n as i32) };
    }
    gpu.sync();
    let t = std::time::Instant::now();
    for _ in 0..IT {
        unsafe { chain(&gf, &gg, &h, &m, &gt, &out, n) };
    }
    gpu.sync();
    let chain_us = t.elapsed().as_secs_f64() * 1e6 / IT as f64;
    let t = std::time::Instant::now();
    for _ in 0..IT {
        let rc = unsafe { ew::laiath_inkling2_message_gate_combine_f32(gf.as_ptr(), gg.as_ptr(), h.as_ptr(), m.as_ptr(), out.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0);
    }
    gpu.sync();
    let fused_us = t.elapsed().as_secs_f64() * 1e6 / IT as f64;
    let gbs = 5.0 * 4.0 * n as f64 / (fused_us * 1e-6) / 1e9;
    println!("INK2-MSGGATE-TIME n={n} fused_us={fused_us:.1} chain_us={chain_us:.1} speedup={:.2}x fused_GBps={gbs:.1} per_chunk_saving_ms(96 gates)={:.1}",
             chain_us / fused_us, (chain_us - fused_us) * 96.0 / 1000.0);
}
