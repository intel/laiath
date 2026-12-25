// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: `laiath_dflash2_grouped_dyn_conv_{bf16,f32}` SYCL kernels
//! (ADR-010 §5 task 2).
//!
//! The kernel exists solely to replace the host `grouped_dynamic_convolve`
//! (`laiath-engine-base/src/model/drafts/dflash.rs:394`) without changing a
//! single output bit — ADR-010's whole contract is bit-exact parity with the
//! host code the DFlash2 accept-length pass bar was measured against. So the
//! bar here is BIT-EXACT, not "close":
//!
//!   * f32 variant  — output f32 bit patterns identical to the host reference.
//!   * bf16 variant — output u16 bit patterns identical to the host reference
//!     narrowed by `laiath_f32_to_bf16`'s round-to-nearest-even.
//!
//! Coverage: `q_len in {1, 2, 8}` x `phase in {0, 1}` x `{bf16, f32}`, at both
//! the real checkpoint shape (`hidden=5120, group_size=16, kernel_size=2`) and
//! small hand-verifiable shapes. `q_len=1` is the important edge case: every
//! `o >= 1` tap is causally zero-padded away, so it exercises only that path.
//!
//! Run: cargo test -p laiath-kernels --features sycl --test gpu_dflash2_grouped_dyn_conv_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;

/// Host oracle `grouped_dynamic_convolve`
/// (`dflash.rs:394-426`), including its accumulation order (`offset` outer,
/// `+=` into a zero-initialized row) — that order is what the kernel must
/// reproduce bit-for-bit, so it is deliberately NOT restructured here.
///
/// Differs from the host fn in one way only: `base` is the FULL `[2,
/// kernel_size, hidden]` tensor and is sliced by `phase` here, matching the
/// kernel's signature (the host caller pre-slices instead).
fn host_grouped_dynamic_convolve(
    hidden: &[f32],
    dynamic_full: &[f32],
    phase: usize,
    base_full: &[f32],
    t: usize,
    hidden_size: usize,
    group_size: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let groups = hidden_size / group_size;
    let dyn_row_stride = 2 * kernel_size * groups;
    let dyn_phase_off = phase * kernel_size * groups;
    let base = &base_full[phase * kernel_size * hidden_size
        ..(phase + 1) * kernel_size * hidden_size];
    let mut out = vec![0f32; t * hidden_size];
    for ti in 0..t {
        for offset in 0..kernel_size {
            if offset > ti {
                continue; // causal zero-pad: h[ti-offset < 0] = 0
            }
            let src_row = ti - offset;
            let dyn_row = &dynamic_full[ti * dyn_row_stride + dyn_phase_off + offset * groups
                ..ti * dyn_row_stride + dyn_phase_off + (offset + 1) * groups];
            let base_row = &base[offset * hidden_size..(offset + 1) * hidden_size];
            let h_row = &hidden[src_row * hidden_size..(src_row + 1) * hidden_size];
            let out_row = &mut out[ti * hidden_size..(ti + 1) * hidden_size];
            for c in 0..hidden_size {
                let g = c / group_size;
                out_row[c] += (base_row[c] + dyn_row[g]) * h_row[c];
            }
        }
    }
    out
}

/// `laiath_f32_to_bf16`'s exact rounding (`element_wise.cpp:2939-2941`).
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let bias = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(bias) >> 16) as u16
}

/// BF16 -> F32 bare bit-widen, matching `dflash.rs:468-470`.
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Deterministic pseudo-random f32 in roughly [-1, 1). Seeded per call site so
/// each shape/phase combination gets different data. A splitmix64-style hash
/// rather than a smooth `sin` so neighbouring channels are uncorrelated — the
/// point is to catch a 1-ulp accumulation-order or FP-contraction divergence,
/// which needs many independent chances.
fn prand(seed: u64, i: usize) -> f32 {
    let mut z = seed
        .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / 8_388_608.0) - 1.0
}

struct Shape {
    q_len: usize,
    hidden: usize,
    group_size: usize,
    kernel_size: usize,
}

/// Runs BOTH dtype variants at BOTH phases for one shape and asserts
/// bit-exactness against the host oracle. Returns nothing; panics on mismatch.
fn check_shape(gpu: &GpuDevice, name: &str, s: &Shape) {
    let Shape { q_len, hidden, group_size, kernel_size } = *s;
    let groups = hidden / group_size;
    let dyn_len = q_len * 2 * kernel_size * groups;
    let base_len = 2 * kernel_size * hidden;
    let n = q_len * hidden;

    // Shared inputs; the seed folds the shape in so no two shapes share data.
    let seed = (q_len as u64) << 32 | (hidden as u64) << 8 | kernel_size as u64;
    let dyn_f32: Vec<f32> = (0..dyn_len).map(|i| prand(seed ^ 0xD1, i)).collect();
    let base_f32: Vec<f32> = (0..base_len).map(|i| prand(seed ^ 0xB2, i)).collect();

    let d_dyn = gpu.alloc::<f32>(dyn_len).expect("alloc dyn");
    d_dyn.copy_from_host(&dyn_f32).expect("h2d dyn");
    let d_base = gpu.alloc::<f32>(base_len).expect("alloc base");
    d_base.copy_from_host(&base_f32).expect("h2d base");

    for phase in 0..2usize {
        // ---------------- f32 variant ("finish") ----------------
        let h_f32: Vec<f32> = (0..n).map(|i| prand(seed ^ 0xF3 ^ phase as u64, i)).collect();
        let want = host_grouped_dynamic_convolve(
            &h_f32, &dyn_f32, phase, &base_f32, q_len, hidden, group_size, kernel_size,
        );

        let d_h = gpu.alloc::<f32>(n).expect("alloc h f32");
        d_h.copy_from_host(&h_f32).expect("h2d h f32");
        let d_out = gpu.alloc::<f32>(n).expect("alloc out f32");
        let rc = unsafe {
            elementwise::laiath_dflash2_grouped_dyn_conv_f32(
                d_h.as_ptr(), d_dyn.as_ptr(), d_base.as_ptr(), d_out.as_mut_ptr(),
                q_len as i32, hidden as i32, group_size as i32, kernel_size as i32,
                phase as i32,
            )
        };
        assert_eq!(rc, 0, "{name} phase={phase} f32 kernel rc={rc}");
        let mut got = vec![0f32; n];
        d_out.copy_to_host(&mut got).expect("d2h f32");

        let mut mismatches = 0usize;
        let mut first: Option<(usize, f32, f32)> = None;
        for i in 0..n {
            if got[i].to_bits() != want[i].to_bits() {
                mismatches += 1;
                if first.is_none() {
                    first = Some((i, got[i], want[i]));
                }
            }
        }
        println!(
            "{name} phase={phase} f32 : n={n} bitexact_mismatches={mismatches}"
        );
        if let Some((i, g, w)) = first {
            panic!(
                "{name} phase={phase} f32 NOT bit-exact: {mismatches}/{n} differ; \
                 first at i={i} (t={}, c={}) gpu={g:e} (0x{:08x}) host={w:e} (0x{:08x})",
                i / hidden, i % hidden, g.to_bits(), w.to_bits()
            );
        }

        // ---------------- bf16 variant ("prepare") ----------------
        // Inputs are genuine bf16 values (round the f32 draws down to bf16), so
        // the widen is lossless exactly as it is in production.
        let h_bf16: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16(prand(seed ^ 0xA4 ^ phase as u64, i)))
            .collect();
        let h_widened: Vec<f32> = h_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let want_f32 = host_grouped_dynamic_convolve(
            &h_widened, &dyn_f32, phase, &base_f32, q_len, hidden, group_size, kernel_size,
        );
        let want_bf16: Vec<u16> = want_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let d_hb = gpu.alloc::<u16>(n).expect("alloc h bf16");
        d_hb.copy_from_host(&h_bf16).expect("h2d h bf16");
        let d_outb = gpu.alloc::<u16>(n).expect("alloc out bf16");
        let rc = unsafe {
            elementwise::laiath_dflash2_grouped_dyn_conv_bf16(
                d_hb.as_ptr() as *const core::ffi::c_void,
                d_dyn.as_ptr(), d_base.as_ptr(),
                d_outb.as_mut_ptr() as *mut core::ffi::c_void,
                q_len as i32, hidden as i32, group_size as i32, kernel_size as i32,
                phase as i32,
            )
        };
        assert_eq!(rc, 0, "{name} phase={phase} bf16 kernel rc={rc}");
        let mut got_b = vec![0u16; n];
        d_outb.copy_to_host(&mut got_b).expect("d2h bf16");

        let mut mismatches = 0usize;
        let mut first: Option<(usize, u16, u16)> = None;
        for i in 0..n {
            if got_b[i] != want_bf16[i] {
                mismatches += 1;
                if first.is_none() {
                    first = Some((i, got_b[i], want_bf16[i]));
                }
            }
        }
        println!(
            "{name} phase={phase} bf16: n={n} bitexact_mismatches={mismatches}"
        );
        if let Some((i, g, w)) = first {
            panic!(
                "{name} phase={phase} bf16 NOT bit-exact: {mismatches}/{n} differ; \
                 first at i={i} (t={}, c={}) gpu=0x{g:04x} ({}) host=0x{w:04x} ({})",
                i / hidden, i % hidden, bf16_to_f32(g), bf16_to_f32(w)
            );
        }
    }
}

/// Real checkpoint shape (`hidden=5120, group_size=16, kernel_size=2`) at every
/// `q_len` the DFlash2 draft actually uses, plus `q_len=1` for the pure
/// causal-zero-pad path.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dflash2_grouped_dyn_conv_real_shape() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for q_len in [1usize, 2, 8] {
        check_shape(
            &gpu,
            &format!("real q_len={q_len}"),
            &Shape { q_len, hidden: 5120, group_size: 16, kernel_size: 2 },
        );
    }
    println!("*** PASS (real shape, bit-exact) ***");
}

/// Smaller synthetic shapes: a non-power-of-two hidden, a `group_size=1`
/// degenerate case (every channel its own group) and `kernel_size=3` so the
/// causal ramp spans more than one padded row.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dflash2_grouped_dyn_conv_synthetic_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");

    let shapes = [
        // Under one workgroup (tail guard), hidden not a multiple of 256.
        Shape { q_len: 2, hidden: 48, group_size: 16, kernel_size: 2 },
        // group_size = 1: dyn is per-channel, no sharing.
        Shape { q_len: 3, hidden: 32, group_size: 1, kernel_size: 2 },
        // kernel_size = 3: t=0 pads 2 taps, t=1 pads 1.
        Shape { q_len: 4, hidden: 64, group_size: 8, kernel_size: 3 },
        // q_len = 1 with kernel_size = 3: ALL non-zero taps padded away.
        Shape { q_len: 1, hidden: 64, group_size: 8, kernel_size: 3 },
    ];
    for s in &shapes {
        check_shape(
            &gpu,
            &format!("synth q={} h={} G={} K={}", s.q_len, s.hidden, s.group_size, s.kernel_size),
            s,
        );
    }
    println!("*** PASS (synthetic shapes, bit-exact) ***");
}

/// Independent hand-computed A16 check, structurally identical to
/// `dflash.rs::conv_tests::matches_hand_computed_a16_formula` but run through
/// the DEVICE kernel and extended to cover `phase=1` (which the host unit test
/// leaves zeroed). Guards against the reference port above and the kernel
/// sharing a mistake — the only case here whose expected values do not come
/// from that shared port.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dflash2_grouped_dyn_conv_hand_computed() {
    let gpu = GpuDevice::init().expect("GPU init");

    let (q_len, hidden, group_size, kernel_size) = (2usize, 4usize, 2usize, 2usize);
    let h: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    // dyn: [t, 2, kernel_size, groups] = [2, 2, 2, 2]. Phase 0 is the first 4
    // of each row, phase 1 the last 4 (distinct values, unlike the host test).
    let dyn_f32: Vec<f32> = vec![
        0.1, 0.2, 0.3, 0.4, /* phase1: */ 1.5, 1.25, 1.125, 1.0625, // t=0
        0.5, 0.6, 0.7, 0.8, /* phase1: */ 2.5, 2.25, 2.125, 2.0625, // t=1
    ];
    // base: [2, kernel_size, hidden].
    let base: Vec<f32> = vec![
        1.0, 1.0, 1.0, 1.0, // phase 0, offset 0
        2.0, 2.0, 2.0, 2.0, // phase 0, offset 1
        4.0, 4.0, 4.0, 4.0, // phase 1, offset 0
        8.0, 8.0, 8.0, 8.0, // phase 1, offset 1
    ];

    // phase 0 (identical to the host unit test's expectation):
    //   t=0 (offset 1 causally zeroed):
    //     c0 (1+0.1)*1=1.1   c1 (1+0.1)*2=2.2   c2 (1+0.2)*3=3.6   c3 (1+0.2)*4=4.8
    //   t=1: c0 (1+0.5)*5+(2+0.7)*1=10.2  c1 (1+0.5)*6+(2+0.7)*2=14.4
    //        c2 (1+0.6)*7+(2+0.8)*3=19.6  c3 (1+0.6)*8+(2+0.8)*4=24.0
    //
    // phase 1 (all values exact binary fractions, so this is exact in f32):
    //   t=0: c0 (4+1.5)*1=5.5      c1 (4+1.5)*2=11.0
    //        c2 (4+1.25)*3=15.75   c3 (4+1.25)*4=21.0
    //   t=1: c0 (4+2.5)*5+(8+2.125)*1=32.5+10.125=42.625
    //        c1 (4+2.5)*6+(8+2.125)*2=39.0+20.25=59.25
    //        c2 (4+2.25)*7+(8+2.0625)*3=43.75+30.1875=73.9375
    //        c3 (4+2.25)*8+(8+2.0625)*4=50.0+40.25=90.25
    let expected: [[f32; 8]; 2] = [
        [1.1, 2.2, 3.6, 4.8, 10.2, 14.4, 19.6, 24.0],
        [5.5, 11.0, 15.75, 21.0, 42.625, 59.25, 73.9375, 90.25],
    ];

    let n = q_len * hidden;
    let d_dyn = gpu.alloc::<f32>(dyn_f32.len()).expect("alloc");
    d_dyn.copy_from_host(&dyn_f32).expect("h2d");
    let d_base = gpu.alloc::<f32>(base.len()).expect("alloc");
    d_base.copy_from_host(&base).expect("h2d");
    let d_h = gpu.alloc::<f32>(n).expect("alloc");
    d_h.copy_from_host(&h).expect("h2d");
    let d_out = gpu.alloc::<f32>(n).expect("alloc");

    for phase in 0..2usize {
        let rc = unsafe {
            elementwise::laiath_dflash2_grouped_dyn_conv_f32(
                d_h.as_ptr(), d_dyn.as_ptr(), d_base.as_ptr(), d_out.as_mut_ptr(),
                q_len as i32, hidden as i32, group_size as i32, kernel_size as i32,
                phase as i32,
            )
        };
        assert_eq!(rc, 0, "hand-computed phase={phase} rc={rc}");
        let mut got = vec![0f32; n];
        d_out.copy_to_host(&mut got).expect("d2h");
        for i in 0..n {
            let want = expected[phase][i];
            println!("phase={phase} i={i}: gpu={got:?}[{i}]={} want={want}", got[i]);
            // 1e-5 (not bit-exact) only here: the phase-0 constants above are
            // decimal literals hand-derived on paper, not f32 round-trips. The
            // bit-exactness bar is enforced by the two tests above.
            assert!(
                (got[i] - want).abs() < 1e-5,
                "hand-computed phase={phase} i={i}: got {} want {want}", got[i]
            );
        }
    }
    println!("*** PASS (hand-computed A16, both phases) ***");
}

/// Guards the `phase != 0 && phase != 1` / `hidden % group_size` parameter
/// validation — a silently-wrong slice here would be a numerics bug that the
/// bit-exactness tests above cannot see (they never pass a bad param).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dflash2_grouped_dyn_conv_rejects_bad_params() {
    let gpu = GpuDevice::init().expect("GPU init");
    let d = gpu.alloc::<f32>(64).expect("alloc");

    let call = |q_len: i32, hidden: i32, group_size: i32, kernel_size: i32, phase: i32| unsafe {
        elementwise::laiath_dflash2_grouped_dyn_conv_f32(
            d.as_ptr(), d.as_ptr(), d.as_ptr(), d.as_mut_ptr(),
            q_len, hidden, group_size, kernel_size, phase,
        )
    };
    assert_ne!(call(1, 16, 4, 2, 2), 0, "phase=2 must be rejected");
    assert_ne!(call(1, 16, 4, 2, -1), 0, "phase=-1 must be rejected");
    assert_ne!(call(1, 18, 4, 2, 0), 0, "hidden%group_size!=0 must be rejected");
    assert_ne!(call(0, 16, 4, 2, 0), 0, "q_len=0 must be rejected");
    assert_ne!(call(1, 16, 4, 0, 0), 0, "kernel_size=0 must be rejected");
    println!("*** PASS (parameter validation) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
