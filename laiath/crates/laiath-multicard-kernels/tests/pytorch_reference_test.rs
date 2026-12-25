// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Validate laiath-multicard-kernels SYCL kernels against a reference (RC28 pair of the multi-card crate).
//!
//! Holds the numeric kernels of `sycl/` (today `laiath_mc_add_f32`); the peer-infrastructure exports are covered by
//! tests/mc_peer_two_card.rs and tests/mc_ctx_two_thread.rs.
//!
//! Run: cargo test -p laiath-multicard-kernels --features sycl --release --test pytorch_reference_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1; feature= set per test).

/// KD1 (multi-card 2 x B70): the all-reduce reduce kernel `laiath_mc_add_f32` (laiath-multicard-kernels sycl/mc_peer.cpp) on one card, vs a
/// CPU f32 reference (no reference tensors exist: the kernel is an elementwise f32 add, so the host sum of the same
/// inputs is exact). Covers a non-power-of-two length, the in-place form (out aliases either operand, as the
/// all-reduce calls it) and n = 0. The two-card push + reduce paths are in tests/mc_peer_two_card.rs.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="multicard", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_mc_add_f32_vs_cpu() {
    use core::ffi::c_void;
    use laiath_multicard_kernels::mc_peer::{DeviceCtx, SharedCtx};

    // Deterministic non-integer floats in [-64, 64), no denormals.
    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((x >> 40) as f32) / (1u64 << 24) as f32 * 128.0 - 64.0
            })
            .collect()
    }
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    let n = 100_003usize;
    let bytes = n * 4;
    let sh = SharedCtx::new(&[0]).expect("shared ctx on L0 GPU 0");
    let c = DeviceCtx::new(0, &sh).expect("ctx 0");
    let alloc = || c.rx_alloc(bytes).expect("rx_alloc");
    let (da, db, dout) = (alloc(), alloc(), alloc());
    let up = |d: *mut c_void, h: &[f32]| unsafe { c.copy_d2d(d, h.as_ptr() as *const c_void, bytes) }.expect("h2d");
    let down = |d: *mut c_void| {
        let mut h = vec![0f32; n];
        unsafe { c.copy_d2d(h.as_mut_ptr() as *mut c_void, d, bytes) }.expect("d2h");
        h
    };
    let ha = data(n, 11);
    let hb = data(n, 12);
    let want: Vec<f32> = ha.iter().zip(&hb).map(|(x, y)| x + y).collect();
    up(da, &ha);
    up(db, &hb);
    up(dout, &vec![f32::NAN; n]); // poison: an element the kernel skips fails the compare

    unsafe { c.add_f32(dout as *mut f32, da as *const f32, db as *const f32, n) }.expect("add out-of-place");
    assert_eq!(bits(&down(dout)), bits(&want), "laiath_mc_add_f32 out-of-place != CPU f32 sum");
    // Operand order is fixed by rank (DA-1); f32 add is commutative, so the swapped call must match bit for bit.
    unsafe { c.add_f32(dout as *mut f32, db as *const f32, da as *const f32, n) }.expect("add swapped");
    assert_eq!(bits(&down(dout)), bits(&want), "laiath_mc_add_f32 swapped operands != CPU f32 sum");
    // In place, out aliases rank0_operand (rank 0 form P_0 + RX_0), then rank1_operand (rank 1 form RX_1 + P_1).
    unsafe { c.add_f32(da as *mut f32, da as *const f32, db as *const f32, n) }.expect("add in-place rank0");
    assert_eq!(bits(&down(da)), bits(&want), "laiath_mc_add_f32 in-place (out == rank0_operand) != CPU f32 sum");
    up(da, &ha);
    unsafe { c.add_f32(db as *mut f32, da as *const f32, db as *const f32, n) }.expect("add in-place rank1");
    assert_eq!(bits(&down(db)), bits(&want), "laiath_mc_add_f32 in-place (out == rank1_operand) != CPU f32 sum");
    // n = 0 is a no-op that returns 0 and leaves out untouched.
    let before = bits(&down(dout));
    unsafe { c.add_f32(dout as *mut f32, da as *const f32, da as *const f32, 0) }.expect("add n=0");
    assert_eq!(bits(&down(dout)), before, "laiath_mc_add_f32 n=0 wrote out");

    for p in [da, db, dout] {
        unsafe { c.free(p) };
    }
    drop(c);
    drop(sh);
    println!("*** PASS *** laiath_mc_add_f32 vs CPU f32 reference (n={n})");
}

// ---------------------------------------------------------------------------
// KD3 forks (multi-card 2 x B70, KDLL-2a..2d): per-card TP2 / EP qwen4moe kernels of sycl/mc_qwen4moe_*.cpp. No
// reference tensors exist for these shapes: each test compares the fork's per-card call with the single-card
// laiath-kernels base entry at its full shape on identical seeded inputs (tests/support/kd3_tp2_shapes.rs).
// ---------------------------------------------------------------------------

// The shared helpers are copied whole; later KDLL-2 families use the ones the GDN proofs do not.
#[allow(dead_code)]
mod kd3_tp2 {
    include!("support/kd3_tp2_shapes.rs");
}

/// KDLL-2a: `laiath_mc_qwen4moe_gdn_inproj_tp2` (sycl/mc_qwen4moe_gdn.cpp) at (4096, 16, 2048, 2048) vs the
/// single-card `laiath_qwen4moe_gdn_inproj_decode` at (8192, 32, 4096, 2048): both row halves bit-exact.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_gdn_inproj_4096_16() {
    kd3_tp2::gdn_inproj_4096_16();
}

/// KDLL-2a: `laiath_mc_qwen4moe_gdn_core_decode_tp2` (sycl/mc_qwen4moe_gdn.cpp) at (8, 16, 128, 2048) per rank vs the
/// single-card `laiath_qwen4moe_gdn_core_decode` at (16, 32, 128, 2048): state and conv tail bit-exact, out sum close.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_gdn_core_8_16() {
    kd3_tp2::gdn_core_8_16();
}

/// KDLL-2b: `laiath_mc_qwen4moe_idx_attn_decode_tp2` (sycl/mc_qwen4moe_attn.cpp) at 8 q / 1 kv, kv stride 256 per rank
/// vs the single-card `laiath_qwen4moe_idx_attn_decode` at 16 / 2 / 512: out heads 8r..8r+7 and idx_pool bit-exact.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_sparse_fa_8_1() {
    kd3_tp2::sparse_fa_8_1();
}

/// KDLL-2c: `laiath_mc_qwen4moe_moe_iq4xs_decode_ep` (sycl/mc_qwen4moe_moe_decode.cpp) at expert_base 0 / 128,
/// n_local 128 vs the single-card `laiath_qwen4moe_moe_iq4xs_decode`: ids equal, non-local act rows 0, out sum close;
/// r2r bit-exact; out-of-range EP / shared_ffn values refused (-4).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_ep_base128() {
    kd3_tp2::moe_ep_base128();
}

/// KDLL-2c: an EP rank of the iq4xs fork writes nothing past its router-width logits / top-8 / scratch buffers, and
/// its 256 router logits match a CPU f64 dot (m = 1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_router_logits_guard_m1() {
    kd3_tp2::router_logits_guard_m1();
}

/// KDLL-2c: iq4xs fork, EP 2 x 128 + shared expert TP2 256 per rank vs the single-card base entry (ids / weights /
/// logits bit-exact, out sum close); the fork at (0, 256, 512) equals the base entry bit for bit.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_shared256_routed512_iq4xs() {
    kd3_tp2::moe_shared256_routed512(kd3_tp2::Arm::Iq4);
}

/// KDLL-2c: as `qwen4moe_moe_shared256_routed512_iq4xs` for the q4k fork `laiath_mc_qwen4moe_moe_q4k_decode_ep`
/// (sycl/mc_qwen4moe_moe_decode.cpp; unbound ticket-counter branch): EP 2 x 128 + shared TP2 256 per rank vs the
/// single-card base entry `laiath_qwen4moe_moe_q4k_decode` (ids / weights / logits bit-exact, out sum close); the fork
/// at (0, 256, 512) equals the base entry bit for bit; r2r of a rank call bit-exact.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_shared256_routed512_q4k() {
    kd3_tp2::moe_shared256_routed512(kd3_tp2::Arm::Q4k);
}

/// KDLL-2c: as `qwen4moe_moe_shared256_routed512_iq4xs` for the q5k fork `laiath_mc_qwen4moe_moe_q5k_decode_ep`
/// (sycl/mc_qwen4moe_moe_decode.cpp): EP 2 x 128 + shared TP2 256 per rank vs the single-card base entry
/// `laiath_qwen4moe_moe_q5k_decode` (ids / weights / logits bit-exact, out sum close); the fork at (0, 256, 512) equals
/// the base entry bit for bit; r2r of a rank call bit-exact.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_shared256_routed512_q5k() {
    kd3_tp2::moe_shared256_routed512(kd3_tp2::Arm::Q5k);
}

/// KDLL-2d: RT-30 at m = 2048: the prefill fork `laiath_mc_qwen4moe_moe_iq4_prefill_ep` (sycl/mc_qwen4moe_moe_prefill.cpp)
/// at (expert_base 0, n_local 256) refuses a scratch one byte short and writes nothing past its scratch or output.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_router_logits_guard_m2048() {
    kd3_tp2::router_logits_guard_m2048();
}

/// KDLL-2d: grouped IQ4_XS prefill fork `laiath_mc_qwen4moe_moe_iq4_prefill_ep` at m = 300 and m = 2, EP 2 x 128 vs the
/// single-card fork instance: ids / weights bit-exact, rows with no local slot 0, rank sum close; the single-card base
/// entry `laiath_qwen4moe_moe_iq4_prefill` == the fork at (0, 256) bit for bit; r2r; out-of-range EP refused (-4).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_ep_prefill_iq4xs() {
    kd3_tp2::moe_ep_prefill(kd3_tp2::Arm::Iq4);
}

/// KDLL-2d: as `qwen4moe_moe_ep_prefill_iq4xs` for the Q4_K prefill fork `laiath_mc_qwen4moe_moe_kq_prefill_ep`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_ep_prefill_q4k() {
    kd3_tp2::moe_ep_prefill(kd3_tp2::Arm::Q4k);
}

/// KDLL-2d: Q5_K EP prefill route (slices 5 + 5 + 1 through `laiath_mc_qwen4moe_moe_q5k_decode_rows_ep` and the m = 1
/// fork), EP 2 x 128 + shared TP2 256: ids / weights equal, every row == the m = 1 fork, rank sum close; the single-card
/// base entries over the same slices == the fork at (0, 256, 512) bit for bit.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_ep_prefill_q5k() {
    kd3_tp2::moe_ep_prefill_q5k();
}

/// KDLL-2d: `laiath_mc_qwen4moe_moe_q5k_decode_rows_ep` at m = 2, EP 2 x 128 + shared TP2 256 (row contract vs the m = 1
/// fork, rank sum close, base `laiath_qwen4moe_moe_q5k_decode_rows` == fork (0, 256, 512) bits); m = 1 and
/// out-of-range EP / shared_ffn refused (-4).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_moe_ep_rows_m2() {
    kd3_tp2::moe_ep_rows_m2();
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
