// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bonsai MTP draft embedding: composed device gather (C-K143G) + inverse Hadamard rotate
//! vs the host helper `mtp_draft_embed_row` (plan WP-S1q1 U2, RT-24).
//!
//! Run:
//!   cd laiath && LAIATH_TEST_GPU=1 LAIATH_TEST_BONSAI_GGUF=<ternary bonsai gguf> \
//!     cargo test -p laiath-core --release --features sycl \
//!     --test bonsai_mtp_draft_embed_test -- draft_embed_device_matches_host --exact --nocapture
//! Without the env the test prints `SKIP: <reason>` (a SKIP is a failed ULT row).

#![cfg(feature = "sycl")]

use laiath_core::model::gguf::GgufFile;
use laiath_core::model::mtp_qwen::{mtp_draft_embed_row, mtp_draft_embed_rows_device};
use laiath_core::model::ptq1_0::dequant_row;
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

fn gpu_enabled() -> bool {
    std::env::var("LAIATH_TEST_GPU").ok().as_deref() == Some("1")
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn draft_embed_device_matches_host() {
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let Ok(path) = std::env::var("LAIATH_TEST_BONSAI_GGUF") else {
        eprintln!("SKIP: LAIATH_TEST_BONSAI_GGUF not set");
        return;
    };

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open bonsai gguf");
    let weights = ModelWeights::load(&gguf, &gpu).expect("load bonsai");
    let hidden = weights.hidden_size;
    let vocab = weights.vocab_size;
    assert!(
        weights.config.embed_inverse_signs().is_some() && weights.hadamard.is_some(),
        "trunk is not Hadamard-rotated: the test needs the rotated bonsai gguf"
    );
    let bytes_per_row = hidden / 128 * 28;

    let ids: [u32; 3] = [0, 1, (vocab - 1) as u32];
    for &id in &ids {
        let host = mtp_draft_embed_row(&weights, id).expect("host helper row");
        let max_host = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));

        let ids_dev = gpu.alloc::<u32>(1).expect("alloc ids");
        ids_dev.copy_from_host(&[id]).expect("upload id");
        let out = gpu.alloc::<f32>(hidden).expect("alloc out");
        let rc = mtp_draft_embed_rows_device(&weights, ids_dev.as_ptr(), 1, out.as_ptr() as *mut f32, &gpu)
            .expect("device gather + rotate");
        assert_eq!(rc, 0, "id {id}: gather rc={rc}");
        gpu.sync();
        let mut dev = vec![0.0f32; hidden];
        out.copy_to_host(&mut dev).expect("download row");

        let max_diff = dev.iter().zip(&host).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let max_rel = max_diff / max_host.max(f32::MIN_POSITIVE);
        assert!(
            max_diff <= 1e-5 * max_host,
            "id {id}: device row differs from host helper: max_diff={max_diff} max_host={max_host}"
        );

        // The unrotated dequant of the same row must differ from the (rotated) device row.
        let off = id as usize * bytes_per_row;
        let mut unrot = vec![0.0f32; hidden];
        dequant_row(&weights.token_embd_cpu[off..off + bytes_per_row], &mut unrot);
        let differs = dev.iter().zip(&unrot).any(|(a, b)| (a - b).abs() > 1e-5 * max_host);
        assert!(differs, "id {id}: device row equals the unrotated row (rotation missing)");

        println!("K3ROT id={id} rc={rc} max_rel={max_rel:e} differs_unrotated={}", differs as i32);
    }
}
