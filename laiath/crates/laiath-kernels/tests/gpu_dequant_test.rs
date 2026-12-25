// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: dequant-matvec SYCL kernels on Intel iGPU.
//!
//! Run with: cargo test -p laiath-kernels --features sycl --test gpu_dequant_test
//!
//! This test:
//! 1. Initializes the GPU device
//! 2. Constructs quantized weight data on CPU
//! 3. Uploads to device, runs kernel, downloads result
//! 4. Compares with CPU reference implementation

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;

/// Encode f32 to IEEE 754 half-precision (FP16) little-endian bytes.
fn f32_to_f16_le(val: f32) -> [u8; 2] {
    half::f16::from_f32(val).to_bits().to_le_bytes()
}

/// Build a Q8_0 block: 32 weights with given scale and int8 values.
fn make_q8_0_block(scale: f32, quants: &[i8; 32]) -> Vec<u8> {
    let mut block = Vec::with_capacity(34);
    let d = f32_to_f16_le(scale);
    block.extend_from_slice(&d);
    for &q in quants {
        block.push(q as u8);
    }
    assert_eq!(block.len(), 34);
    block
}

/// Build a Q4_0 block: 32 weights packed as 16 nibble-pairs.
fn make_q4_0_block(scale: f32, nibbles: &[u8; 16]) -> Vec<u8> {
    let mut block = Vec::with_capacity(18);
    let d = f32_to_f16_le(scale);
    block.extend_from_slice(&d);
    block.extend_from_slice(nibbles);
    assert_eq!(block.len(), 18);
    block
}

/// CPU reference: Q8_0 dequant-matvec (single row).
fn cpu_dequant_matvec_q8_0(weight: &[u8], x: &[f32], nrows: usize, ncols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; nrows];
    laiath_core::reference::dequant::dequant_matvec_q8_0(weight, x, &mut y, nrows, ncols);
    y
}

/// CPU reference: Q4_0 dequant-matvec.
fn cpu_dequant_matvec_q4_0(weight: &[u8], x: &[f32], nrows: usize, ncols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; nrows];
    laiath_core::reference::dequant::dequant_matvec_q4_0(weight, x, &mut y, nrows, ncols);
    y
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_init_and_info() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let name = gpu.device_name();
    println!("GPU Device: {name}");
    println!("Global Memory: {} MB", gpu.global_mem_size() / (1024 * 1024));
    println!("Sub-group sizes: {:?}", gpu.sub_group_sizes());
    assert!(!name.is_empty(), "device name should not be empty");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_q8_0_dequant_matvec() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    let nrows = 4;
    let ncols = 64; // 2 Q8_0 blocks per row
    let blocks_per_row = ncols / 32;

    // Build weight data: nrows × blocks_per_row blocks
    let mut weight_data = Vec::new();
    for row in 0..nrows {
        for b in 0..blocks_per_row {
            let scale = 0.01 * (row + 1) as f32;
            let mut quants = [0i8; 32];
            for i in 0..32 {
                quants[i] = ((b * 32 + i) as i8).wrapping_mul(3);
            }
            weight_data.extend(make_q8_0_block(scale, &quants));
        }
    }

    // Input vector: all 1.0 for simplicity
    let input = vec![1.0f32; ncols];

    // CPU reference
    let expected = cpu_dequant_matvec_q8_0(&weight_data, &input, nrows, ncols);

    // GPU execution
    let d_weight = gpu.alloc::<u8>(weight_data.len()).expect("alloc weight");
    let d_input = gpu.alloc::<f32>(ncols).expect("alloc input");
    let d_output = gpu.alloc::<f32>(nrows).expect("alloc output");

    d_weight.copy_from_host(&weight_data).expect("h2d weight");
    d_input.copy_from_host(&input).expect("h2d input");

    // Zero output
    let zeros = vec![0.0f32; nrows];
    d_output.copy_from_host(&zeros).expect("h2d output");

    // Run kernel
    unsafe {
        dequant::dispatch_dequant_matvec(
            dequant::QuantFormat::Q8_0,
            d_weight.as_ptr() as *const u8,
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            nrows,
            ncols,
        )
        .expect("Q8_0 kernel failed");
    }

    // Download result
    let mut result = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut result).expect("d2h output");

    // Compare
    let mut max_err: f32 = 0.0;
    for i in 0..nrows {
        let err = (result[i] - expected[i]).abs();
        if err > max_err {
            max_err = err;
        }
        println!(
            "  row {i}: GPU={:.6}, CPU={:.6}, err={:.2e}",
            result[i], expected[i], err
        );
    }

    println!("Q8_0 max error: {:.2e}", max_err);
    assert!(max_err < 1e-3, "Q8_0 max error {max_err} exceeds threshold 1e-3");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_q4_0_dequant_matvec() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    let nrows = 4;
    let ncols = 64; // 2 Q4_0 blocks per row
    let blocks_per_row = ncols / 32;

    let mut weight_data = Vec::new();
    for row in 0..nrows {
        for _b in 0..blocks_per_row {
            let scale = 0.05 * (row + 1) as f32;
            // Nibble pattern: varying values 0-15
            let mut nibbles = [0u8; 16];
            for i in 0..16 {
                let lo = (i % 16) as u8;
                let hi = ((i + 3) % 16) as u8;
                nibbles[i] = lo | (hi << 4);
            }
            weight_data.extend(make_q4_0_block(scale, &nibbles));
        }
    }

    let input = vec![1.0f32; ncols];
    let expected = cpu_dequant_matvec_q4_0(&weight_data, &input, nrows, ncols);

    let d_weight = gpu.alloc::<u8>(weight_data.len()).expect("alloc");
    let d_input = gpu.alloc::<f32>(ncols).expect("alloc");
    let d_output = gpu.alloc::<f32>(nrows).expect("alloc");

    d_weight.copy_from_host(&weight_data).expect("h2d");
    d_input.copy_from_host(&input).expect("h2d");
    d_output.copy_from_host(&vec![0.0f32; nrows]).expect("h2d");

    unsafe {
        dequant::dispatch_dequant_matvec(
            dequant::QuantFormat::Q4_0,
            d_weight.as_ptr() as *const u8,
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            nrows,
            ncols,
        )
        .expect("Q4_0 kernel failed");
    }

    let mut result = vec![0.0f32; nrows];
    d_output.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for i in 0..nrows {
        let err = (result[i] - expected[i]).abs();
        if err > max_err {
            max_err = err;
        }
        println!(
            "  row {i}: GPU={:.6}, CPU={:.6}, err={:.2e}",
            result[i], expected[i], err
        );
    }

    println!("Q4_0 max error: {:.2e}", max_err);
    assert!(max_err < 1e-3, "Q4_0 max error {max_err} exceeds threshold 1e-3");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_q6_k_dequant_matvec_odd_and_even_blocks() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    for &(nrows, ncols) in &[(32usize, 256usize), (32, 512), (32, 768), (5, 256), (5, 768)] {
        let blocks_per_row = ncols / 256;
        let total_blocks = nrows * blocks_per_row;
        let weight_bytes = total_blocks * 210;

        // 1. All-zero Q6_K weights with poisoned trailing sentinels beyond weight/input bounds
        //    to catch any 2-block VL=512 tail over-read on odd super-block counts.
        let mut zero_w = vec![0u8; weight_bytes + 512];
        for b in &mut zero_w[weight_bytes..] {
            *b = 0xFF;
        }
        let mut ones_x = vec![1.0f32; ncols + 256];
        for v in &mut ones_x[ncols..] {
            *v = 1e6;
        }
        let mut ql_zero = vec![0u8; total_blocks * 128 + 256];
        ql_zero[total_blocks * 128..].fill(0xFF);
        let mut qh_zero = vec![0u8; total_blocks * 64 + 128];
        qh_zero[total_blocks * 64..].fill(0xFF);
        let mut sc_zero = vec![0u8; total_blocks * 16 + 64];
        sc_zero[total_blocks * 16..].fill(0xFF);
        let mut d_zero = vec![0u8; total_blocks * 2 + 16];
        d_zero[total_blocks * 2..].fill(0xFF);

        let dw_zero = gpu.alloc::<u8>(zero_w.len()).expect("alloc zero_w");
        let dx_zero = gpu.alloc::<f32>(ones_x.len()).expect("alloc ones_x");
        let dout = gpu.alloc::<f32>(nrows).expect("alloc out");
        dw_zero.copy_from_host(&zero_w).expect("h2d zero_w");
        dx_zero.copy_from_host(&ones_x).expect("h2d ones_x");
        dout.copy_from_host(&vec![7.0f32; nrows]).expect("prefill out");

        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q6_k(
                dw_zero.as_ptr(), dx_zero.as_ptr(), dout.as_mut_ptr(), nrows as i32, ncols as i32,
            )
        };
        assert_eq!(rc, 0, "zero q6_k aos ({nrows}x{ncols}) rc");
        let mut got_zero_aos = vec![9.0f32; nrows];
        dout.copy_to_host(&mut got_zero_aos).expect("d2h zero aos");
        assert!(
            got_zero_aos.iter().all(|&v| v == 0.0),
            "zero q6_k aos ({nrows}x{ncols}) had non-zero output: {got_zero_aos:?}"
        );

        let dql_z = gpu.alloc::<u8>(ql_zero.len()).expect("alloc ql_z");
        let dqh_z = gpu.alloc::<u8>(qh_zero.len()).expect("alloc qh_z");
        let dsc_z = gpu.alloc::<u8>(sc_zero.len()).expect("alloc sc_z");
        let dd_z = gpu.alloc::<u8>(d_zero.len()).expect("alloc d_z");
        dql_z.copy_from_host(&ql_zero).expect("h2d ql_z");
        dqh_z.copy_from_host(&qh_zero).expect("h2d qh_z");
        dsc_z.copy_from_host(&sc_zero).expect("h2d sc_z");
        dd_z.copy_from_host(&d_zero).expect("h2d d_z");
        dout.copy_from_host(&vec![7.0f32; nrows]).expect("prefill soa out");

        let rc = unsafe {
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                dql_z.as_ptr(), dqh_z.as_ptr(), dsc_z.as_ptr(), dd_z.as_ptr(),
                dx_zero.as_ptr(), dout.as_mut_ptr(), nrows as i32, ncols as i32,
            )
        };
        assert_eq!(rc, 0, "zero q6_k soa ({nrows}x{ncols}) rc");
        let mut got_zero_soa = vec![9.0f32; nrows];
        dout.copy_to_host(&mut got_zero_soa).expect("d2h zero soa");
        assert!(
            got_zero_soa.iter().all(|&v| v == 0.0),
            "zero q6_k soa ({nrows}x{ncols}) had non-zero output: {got_zero_soa:?}"
        );

        // 2. Non-trivial Q6_K weights: CPU reference parity + AOS/SOA bit-exactness.
        let mut weight_data = Vec::with_capacity(weight_bytes + 512);
        let mut ql_plane = Vec::with_capacity(total_blocks * 128 + 256);
        let mut qh_plane = Vec::with_capacity(total_blocks * 64 + 128);
        let mut sc_plane = Vec::with_capacity(total_blocks * 16 + 64);
        let mut d_plane = Vec::with_capacity(total_blocks * 2 + 16);
        for blk_idx in 0..total_blocks {
            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            let mut sc = [0u8; 16];
            for i in 0..128 {
                ql[i] = ((blk_idx * 17 + i * 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                qh[i] = ((blk_idx * 31 + i * 11) & 0xFF) as u8;
            }
            for i in 0..16 {
                let s = ((blk_idx * 5 + i * 3) % 15) as i8 - 7;
                sc[i] = s as u8;
            }
            let d = f32_to_f16_le(0.02 + 0.003 * ((blk_idx % 7) as f32));
            weight_data.extend_from_slice(&ql);
            weight_data.extend_from_slice(&qh);
            weight_data.extend_from_slice(&sc);
            weight_data.extend_from_slice(&d);
            ql_plane.extend_from_slice(&ql);
            qh_plane.extend_from_slice(&qh);
            sc_plane.extend_from_slice(&sc);
            d_plane.extend_from_slice(&d);
        }
        let weight_ref = weight_data.clone();
        weight_data.resize(weight_bytes + 512, 0xFF);
        ql_plane.resize(total_blocks * 128 + 256, 0xFF);
        qh_plane.resize(total_blocks * 64 + 128, 0xFF);
        sc_plane.resize(total_blocks * 16 + 64, 0xFF);
        d_plane.resize(total_blocks * 2 + 16, 0xFF);

        let mut input: Vec<f32> = (0..ncols)
            .map(|c| ((c * 13 % 29) as f32 - 14.0) * 0.05)
            .collect();
        let input_ref = input.clone();
        input.resize(ncols + 256, 1e6);

        let mut expected = vec![0.0f32; nrows];
        laiath_model::reference::dequant::dequant_matvec_q6_k(
            &weight_ref, &input_ref, &mut expected, nrows, ncols,
        );
        let scale = expected.iter().fold(1.0f32, |m, v| m.max(v.abs()));

        let dw = gpu.alloc::<u8>(weight_data.len()).expect("alloc w");
        let dx = gpu.alloc::<f32>(input.len()).expect("alloc x");
        dw.copy_from_host(&weight_data).expect("h2d w");
        dx.copy_from_host(&input).expect("h2d x");

        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q6_k(
                dw.as_ptr(), dx.as_ptr(), dout.as_mut_ptr(), nrows as i32, ncols as i32,
            )
        };
        assert_eq!(rc, 0, "q6_k aos ({nrows}x{ncols}) rc");
        let mut got_aos = vec![0.0f32; nrows];
        dout.copy_to_host(&mut got_aos).expect("d2h aos");

        let dql = gpu.alloc::<u8>(ql_plane.len()).expect("alloc ql");
        let dqh = gpu.alloc::<u8>(qh_plane.len()).expect("alloc qh");
        let dsc = gpu.alloc::<u8>(sc_plane.len()).expect("alloc sc");
        let dd = gpu.alloc::<u8>(d_plane.len()).expect("alloc d");
        dql.copy_from_host(&ql_plane).expect("h2d ql");
        dqh.copy_from_host(&qh_plane).expect("h2d qh");
        dsc.copy_from_host(&sc_plane).expect("h2d sc");
        dd.copy_from_host(&d_plane).expect("h2d d");

        let rc = unsafe {
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                dql.as_ptr(), dqh.as_ptr(), dsc.as_ptr(), dd.as_ptr(),
                dx.as_ptr(), dout.as_mut_ptr(), nrows as i32, ncols as i32,
            )
        };
        assert_eq!(rc, 0, "q6_k soa ({nrows}x{ncols}) rc");
        let mut got_soa = vec![0.0f32; nrows];
        dout.copy_to_host(&mut got_soa).expect("d2h soa");

        for i in 0..nrows {
            let err = (got_aos[i] - expected[i]).abs();
            assert!(
                err <= 2e-3 * scale,
                "q6_k aos ({nrows}x{ncols}) row {i}: got {} expected {} err {err}",
                got_aos[i], expected[i],
            );
            assert_eq!(
                got_soa[i].to_bits(),
                got_aos[i].to_bits(),
                "q6_k soa vs aos bit mismatch ({nrows}x{ncols}) row {i}: soa={} aos={}",
                got_soa[i], got_aos[i],
            );
        }
    }

    // Reject ncols not divisible by QK_K=256.
    let rc_aos_bad = unsafe {
        laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q6_k(
            std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 4, 128,
        )
    };
    assert_eq!(rc_aos_bad, -1, "invalid ncols=128 aos");
    let rc_soa_bad = unsafe {
        dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null_mut(), 4, 128,
        )
    };
    assert_eq!(rc_soa_bad, -1, "invalid ncols=128 soa");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
