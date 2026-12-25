// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! r5 base-bytes fixtures (WP-R5-E / E0, RT-40): input generators, product-entry runners, fixture reader/writer.
//!
//! Included by `r5_base_fixture_capture.rs` and (later WPs) by the S1 / G4 / G6 tests via
//! `#[path = "fixtures/r5_base_reader.rs"] mod r5_base;` so every test regenerates the SAME seeded inputs and compares the
//! current product output with the files captured at the base commit under `tests/fixtures/r5_base/`.
//!
//! Cases (MiniCPM5-2B decode, 16 q / 2 kv heads, head_dim 128):
//!   sdp_al{1,127,128,129,1140,4096,16384}: paged decode SDP `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
//!       seq_q=1, qhpt=2, cs = decode ladder (128 up to 4096, 256, 512 at 16384 = the cs>=256 row), part_out/part_max/part_lse + dst
//!   q4k_{6144x2048,2048x2048,2048x6144}: `laiath_dequant_matvec_q4_k_soa_aosparity` (fast-try ESIMD path), seeded SoA weights
//!   q6k_{2048x6144,130560x2048}: `laiath_esimd_dequant_matvec_q6_k_soa_aosparity` (UNGATED shapes: the aosparity fallback)
//! Files are raw little-endian f32. Reader output: `FIXTURE_EQ <case> n_bitdiff=<n>`.

#![allow(dead_code)]

use laiath_kernels::attention;
use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;
use std::path::PathBuf;

pub const HEAD_DIM: usize = 128;
pub const N_Q_HEADS: usize = 16;
pub const N_KV_HEADS: usize = 2;
pub const PAGE_SIZE: usize = 64;
pub const SDP_ATTEND_LENS: [usize; 7] = [1, 127, 128, 129, 1140, 4096, 16384];
pub const Q4K_SHAPES: [(usize, usize); 3] = [(6144, 2048), (2048, 2048), (2048, 6144)];
pub const Q6K_SHAPES: [(usize, usize); 2] = [(2048, 6144), (130560, 2048)];

// ---------------------------------------------------------------- fixture files

pub fn fixture_dir() -> PathBuf {
    laiath_test_meta::manifest_dir!().join("tests").join("fixtures").join("r5_base")
}

pub fn read_f32(file: &str) -> Option<Vec<f32>> {
    let bytes = std::fs::read(fixture_dir().join(file)).ok()?;
    assert_eq!(bytes.len() % 4, 0, "fixture {file} length is not a multiple of 4");
    Some(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub fn write_f32(file: &str, v: &[f32]) {
    std::fs::create_dir_all(fixture_dir()).expect("create fixture dir");
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(fixture_dir().join(file), bytes).expect("write fixture");
}

pub fn n_bitdiff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "bitdiff length mismatch");
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// Compares `got` with fixture `file`; prints `FIXTURE_EQ <case> n_bitdiff=<n>` and returns n. Missing file panics.
pub fn fixture_eq(case: &str, file: &str, got: &[f32]) -> usize {
    let want = read_f32(file).unwrap_or_else(|| panic!("FIXTURE_MISSING {file} (capture at base first)"));
    assert_eq!(want.len(), got.len(), "fixture {file} length {} != got {}", want.len(), got.len());
    let n = n_bitdiff(&want, got);
    println!("FIXTURE_EQ {case} n_bitdiff={n}");
    n
}

/// REORDER-exempt GEMV shapes are not bit-equal to the base fixture, but they must stay within the error the oracle ULTs
/// allow. gpu_q4k_decode_shapes_r5_ult.rs asserts, in the metric of `reorder_err`, err(base, oracle) <= 1e-3 and
/// err(new, oracle) <= max(2 * err(base, oracle), 3e-5), so err(new, base) <= 1e-3 + 2e-3 = 3e-3 (triangle inequality).
/// Q6K measured values are far inside it (gpu_q6k_decode_shapes_r5_ult.rs:2, err_new 3.4e-4, err_fb 1.6e-4).
/// A zeroed or wrong kernel gives O(1).
pub const REORDER_VS_BASE_MAX: f64 = 3e-3;

/// max over rows of |got - base| / (|base| + 1e-3 * rms(base)) (same metric as the oracle ULTs).
pub fn reorder_err(file: &str, got: &[f32]) -> f64 {
    let base = read_f32(file).unwrap_or_else(|| panic!("FIXTURE_MISSING {file}"));
    assert_eq!(base.len(), got.len(), "fixture {file} length {} != got {}", base.len(), got.len());
    assert!(got.iter().all(|x| x.is_finite()), "{file}: NaN/Inf in current output");
    let r = (base.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / base.len() as f64).sqrt();
    got.iter().zip(&base).map(|(g, b)| (*g as f64 - *b as f64).abs() / (b.abs() as f64 + 1e-3 * r)).fold(0.0, f64::max)
}

/// Asserts a REORDER-exempt output against its base fixture; prints `FIXTURE_REORDER <case> err=<e> bound=<b>`.
pub fn assert_reorder_close(case: &str, file: &str, got: &[f32]) {
    let e = reorder_err(file, got);
    println!("FIXTURE_REORDER {case} err={e:.3e} bound={REORDER_VS_BASE_MAX:.1e}");
    assert!(e <= REORDER_VS_BASE_MAX, "{case}: err vs base fixture {e:e} > {REORDER_VS_BASE_MAX:e}");
}

// ---------------------------------------------------------------- generators

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        ((r * (2.0 * std::f64::consts::PI * u2).cos()) * 0.0625) as f32
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 33) as u8
    }
}

fn bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

/// The product decode cs ladder (`attention_qwen.rs:2865`, attend_len <= 131072).
pub fn decode_cs(attend_len: usize) -> i32 {
    if attend_len <= 4096 {
        128
    } else if attend_len <= 8192 {
        256
    } else if attend_len <= 24000 {
        512
    } else if attend_len <= 48000 {
        1024
    } else {
        2048
    }
}

pub struct SdpInputs {
    pub attend_len: usize,
    pub pool_pos: usize,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub block_table: Vec<i32>,
    pub q: Vec<f32>,
}

pub fn sdp_inputs(attend_len: usize) -> SdpInputs {
    let seed = 0x5EED_0000u64 ^ attend_len as u64;
    let n_blocks = attend_len.div_ceil(PAGE_SIZE);
    let pool_pos = n_blocks * PAGE_SIZE;
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let total = pool_pos * per_pos;
    let (mut rk, mut rv) = (Lcg(seed), Lcg(seed ^ 0x5555_5555));
    let mut kl = vec![0u16; total];
    let mut vl = vec![0u16; total];
    for pos in 0..attend_len {
        for i in 0..per_pos {
            kl[pos * per_pos + i] = bf16(rk.normal());
            vl[pos * per_pos + i] = bf16(rv.normal());
        }
    }
    let mut rb = Lcg(seed ^ 0xDEAD_BEEF);
    let mut bt: Vec<i32> = (0..n_blocks as i32).collect();
    for i in (1..n_blocks).rev() {
        let j = (rb.next_u64() as usize) % (i + 1);
        bt.swap(i, j);
    }
    let per_page = PAGE_SIZE * per_pos;
    let mut k = vec![0u16; total];
    let mut v = vec![0u16; total];
    for lp in 0..n_blocks {
        let (s, d) = (lp * per_page, bt[lp] as usize * per_page);
        k[d..d + per_page].copy_from_slice(&kl[s..s + per_page]);
        v[d..d + per_page].copy_from_slice(&vl[s..s + per_page]);
    }
    let mut rq = Lcg(seed ^ 0xABCD_1000);
    let q = (0..N_Q_HEADS * HEAD_DIM).map(|_| rq.normal()).collect();
    SdpInputs { attend_len, pool_pos, k, v, block_table: bt, q }
}

pub struct SdpOut {
    pub dst: Vec<f32>,
    pub part_out: Vec<f32>,
    pub part_max: Vec<f32>,
    pub part_lse: Vec<f32>,
}

/// One product-entry call at seq_q = 1, qhpt = 2, cs = decode ladder (what `llama/layer.rs::decode_attention` passes).
pub fn run_sdp(gpu: &GpuDevice, inp: &SdpInputs) -> SdpOut {
    let attend = inp.attend_len;
    let cs = decode_cs(attend);
    let chunk_num = (attend as i32 + cs - 1) / cs;
    let row = N_Q_HEADS * HEAD_DIM;
    let d_q = gpu.alloc::<f32>(row).unwrap();
    d_q.copy_from_host(&inp.q).unwrap();
    let d_k = gpu.alloc::<u16>(inp.k.len()).unwrap();
    d_k.copy_from_host(&inp.k).unwrap();
    let d_v = gpu.alloc::<u16>(inp.v.len()).unwrap();
    d_v.copy_from_host(&inp.v).unwrap();
    let d_bt = gpu.alloc::<i32>(inp.block_table.len()).unwrap();
    d_bt.copy_from_host(&inp.block_table).unwrap();
    let d_out = gpu.alloc::<f32>(row).unwrap();
    let po = chunk_num as usize * row;
    let ps = chunk_num as usize * N_Q_HEADS;
    let d_po = gpu.alloc::<f32>(po).unwrap();
    let d_pm = gpu.alloc::<f32>(ps).unwrap();
    let d_pl = gpu.alloc::<f32>(ps).unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(),
            d_out.as_mut_ptr(),
            d_po.as_mut_ptr(),
            d_pm.as_mut_ptr(),
            d_pl.as_mut_ptr(),
            1,
            inp.pool_pos as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            (attend - 1) as i32,
            2,
            cs,
            cs,
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0,
            0,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "SDP decode rc={rc} attend_len={attend} cs={cs}");
    let mut o = SdpOut { dst: vec![0.0; row], part_out: vec![0.0; po], part_max: vec![0.0; ps], part_lse: vec![0.0; ps] };
    d_out.copy_to_host(&mut o.dst).unwrap();
    d_po.copy_to_host(&mut o.part_out).unwrap();
    d_pm.copy_to_host(&mut o.part_max).unwrap();
    d_pl.copy_to_host(&mut o.part_lse).unwrap();
    o
}

pub struct Q4kInputs {
    pub nrows: usize,
    pub ncols: usize,
    pub d: Vec<u16>,
    pub dmin: Vec<u16>,
    pub sc: Vec<u8>,
    pub qs: Vec<u8>,
    pub input: Vec<f32>,
}

pub fn q4k_inputs(nrows: usize, ncols: usize) -> Q4kInputs {
    let plane = nrows * (ncols / 256);
    let mut r = Lcg(0xA4C0_0000 ^ (nrows as u64) ^ ((ncols as u64) << 20));
    let d = (0..plane).map(|_| half::f16::from_f32(0.003 + 0.012 * r.unit()).to_bits()).collect();
    let dmin = (0..plane).map(|_| half::f16::from_f32(0.001 + 0.006 * r.unit()).to_bits()).collect();
    let sc = (0..plane * 12).map(|_| r.byte()).collect();
    let qs = (0..plane * 128).map(|_| r.byte()).collect();
    let input = (0..ncols).map(|_| 2.0 * r.unit() - 1.0).collect();
    Q4kInputs { nrows, ncols, d, dmin, sc, qs, input }
}

pub fn run_q4k(gpu: &GpuDevice, inp: &Q4kInputs) -> Vec<f32> {
    let plane = inp.d.len();
    let d_d = gpu.alloc::<u16>(plane).unwrap();
    d_d.copy_from_host(&inp.d).unwrap();
    let d_m = gpu.alloc::<u16>(plane).unwrap();
    d_m.copy_from_host(&inp.dmin).unwrap();
    let d_s = gpu.alloc::<u8>(plane * 12).unwrap();
    d_s.copy_from_host(&inp.sc).unwrap();
    let d_q = gpu.alloc::<u8>(plane * 128).unwrap();
    d_q.copy_from_host(&inp.qs).unwrap();
    let d_in = gpu.alloc::<f32>(inp.ncols).unwrap();
    d_in.copy_from_host(&inp.input).unwrap();
    let d_out = gpu.alloc::<f32>(inp.nrows).unwrap();
    d_out.copy_from_host(&vec![0f32; inp.nrows]).unwrap();
    let rc = unsafe {
        dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
            d_d.as_ptr() as *const u8,
            d_m.as_ptr() as *const u8,
            d_s.as_ptr(),
            d_q.as_ptr(),
            d_in.as_ptr(),
            d_out.as_mut_ptr(),
            inp.nrows as i32,
            inp.ncols as i32,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "q4k rc={rc} {}x{}", inp.nrows, inp.ncols);
    let mut out = vec![0f32; inp.nrows];
    d_out.copy_to_host(&mut out).unwrap();
    out
}

pub struct Q6kInputs {
    pub nrows: usize,
    pub ncols: usize,
    pub ql: Vec<u8>,
    pub qh: Vec<u8>,
    pub sc: Vec<u8>,
    pub d: Vec<u16>,
    pub input: Vec<f32>,
}

pub fn q6k_inputs(nrows: usize, ncols: usize) -> Q6kInputs {
    let plane = nrows * (ncols / 256);
    let mut r = Lcg(0xA6C0_0000 ^ (nrows as u64) ^ ((ncols as u64) << 20));
    let ql = (0..plane * 128).map(|_| r.byte()).collect();
    let qh = (0..plane * 64).map(|_| r.byte()).collect();
    let sc = (0..plane * 16).map(|_| ((r.byte() % 64) as i32 - 32) as i8 as u8).collect();
    let d = (0..plane).map(|_| half::f16::from_f32(0.0004 + 0.002 * r.unit()).to_bits()).collect();
    let input = (0..ncols).map(|_| 2.0 * r.unit() - 1.0).collect();
    Q6kInputs { nrows, ncols, ql, qh, sc, d, input }
}

pub fn run_q6k(gpu: &GpuDevice, inp: &Q6kInputs) -> Vec<f32> { run_q6k_flags(gpu, inp, 0) }

/// `run_q6k` through the `_ex` entry with a caller-role `flags` word (0 = the role-free entry; `Q6K_M1_FLAG_LM_HEAD`
/// = the llama-arch lm_head, the only caller that may take the <8,1> lm_head config).
pub fn run_q6k_flags(gpu: &GpuDevice, inp: &Q6kInputs, flags: i32) -> Vec<f32> {
    let plane = inp.d.len();
    let d_ql = gpu.alloc::<u8>(plane * 128).unwrap();
    d_ql.copy_from_host(&inp.ql).unwrap();
    let d_qh = gpu.alloc::<u8>(plane * 64).unwrap();
    d_qh.copy_from_host(&inp.qh).unwrap();
    let d_sc = gpu.alloc::<u8>(plane * 16).unwrap();
    d_sc.copy_from_host(&inp.sc).unwrap();
    let d_d = gpu.alloc::<u16>(plane).unwrap();
    d_d.copy_from_host(&inp.d).unwrap();
    let d_in = gpu.alloc::<f32>(inp.ncols).unwrap();
    d_in.copy_from_host(&inp.input).unwrap();
    let d_out = gpu.alloc::<f32>(inp.nrows).unwrap();
    d_out.copy_from_host(&vec![0f32; inp.nrows]).unwrap();
    let rc = unsafe {
        dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(
            d_ql.as_ptr(),
            d_qh.as_ptr(),
            d_sc.as_ptr(),
            d_d.as_ptr() as *const u8,
            d_in.as_ptr(),
            d_out.as_mut_ptr(),
            inp.nrows as i32,
            inp.ncols as i32,
            flags,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "q6k rc={rc} {}x{} flags={flags}", inp.nrows, inp.ncols);
    let mut out = vec![0f32; inp.nrows];
    d_out.copy_to_host(&mut out).unwrap();
    out
}

// ---------------------------------------------------------------- per-case compare / capture

pub fn sdp_files(attend: usize) -> [(String, &'static str); 4] {
    [
        (format!("sdp_al{attend}_dst.f32"), "dst"),
        (format!("sdp_al{attend}_part_out.f32"), "part_out"),
        (format!("sdp_al{attend}_part_max.f32"), "part_max"),
        (format!("sdp_al{attend}_part_lse.f32"), "part_lse"),
    ]
}

/// Compare the current product SDP output at `attend` with the base fixtures. Returns the summed n_bitdiff
/// (prints one `FIXTURE_EQ sdp_al<N>_<array>` line per array and one `FIXTURE_EQ sdp_al<N> n_bitdiff=<sum>` line).
pub fn check_sdp(gpu: &GpuDevice, attend: usize) -> usize {
    let o = run_sdp(gpu, &sdp_inputs(attend));
    let arrays: [&[f32]; 4] = [&o.dst, &o.part_out, &o.part_max, &o.part_lse];
    let mut total = 0;
    for ((file, name), got) in sdp_files(attend).iter().zip(arrays) {
        total += fixture_eq(&format!("sdp_al{attend}_{name}"), file, got);
    }
    println!("FIXTURE_EQ sdp_al{attend} n_bitdiff={total}");
    total
}

pub fn check_q4k(gpu: &GpuDevice, nrows: usize, ncols: usize) -> usize {
    let got = run_q4k(gpu, &q4k_inputs(nrows, ncols));
    let n = fixture_eq(&format!("q4k_{nrows}x{ncols}"), &format!("q4k_{nrows}x{ncols}.f32"), &got);
    n
}

pub fn check_q6k(gpu: &GpuDevice, nrows: usize, ncols: usize) -> usize {
    let got = run_q6k(gpu, &q6k_inputs(nrows, ncols));
    fixture_eq(&format!("q6k_{nrows}x{ncols}"), &format!("q6k_{nrows}x{ncols}.f32"), &got)
}

/// Capture is opt-in (same rule as `R6_CAPTURE` in r6_reader.rs): only with env `R5_CAPTURE=1`, set by hand at the base
/// commit. Without it a missing fixture fails the caller, so a CI run never baselines against the code under test.
pub fn capture_enabled() -> bool {
    std::env::var("R5_CAPTURE").map(|v| v == "1").unwrap_or(false)
}

/// Lists every r5 fixture file the checks read.
pub fn all_fixture_files() -> Vec<String> {
    let mut v: Vec<String> = SDP_ATTEND_LENS.iter().flat_map(|&al| sdp_files(al).map(|(f, _)| f)).collect();
    v.extend(Q4K_SHAPES.iter().map(|&(nr, nc)| format!("q4k_{nr}x{nc}.f32")));
    v.extend(Q6K_SHAPES.iter().map(|&(nr, nc)| format!("q6k_{nr}x{nc}.f32")));
    v
}

/// Writes every missing fixture from two bit-identical product runs (run-to-run divergence at base panics instead of
/// writing). Existing files are never overwritten. Returns the number of files written. Without `R5_CAPTURE=1` it
/// writes nothing and panics `FIXTURE_MISSING` when any fixture is absent.
pub fn capture_missing(gpu: &GpuDevice) -> usize {
    if !capture_enabled() {
        let missing: Vec<String> = all_fixture_files().into_iter().filter(|f| !fixture_dir().join(f).exists()).collect();
        assert!(missing.is_empty(), "FIXTURE_MISSING {missing:?} (capture with R5_CAPTURE=1 at the base commit)");
        return 0;
    }
    let mut written = 0;
    for &al in &SDP_ATTEND_LENS {
        let files = sdp_files(al);
        if files.iter().all(|(f, _)| fixture_dir().join(f).exists()) {
            continue;
        }
        let inp = sdp_inputs(al);
        let (a, b) = (run_sdp(gpu, &inp), run_sdp(gpu, &inp));
        let (aa, bb): ([&[f32]; 4], [&[f32]; 4]) =
            ([&a.dst, &a.part_out, &a.part_max, &a.part_lse], [&b.dst, &b.part_out, &b.part_max, &b.part_lse]);
        for (((file, name), x), y) in files.iter().zip(aa).zip(bb) {
            assert_eq!(n_bitdiff(x, y), 0, "base SDP al={al} {name} differs run-to-run; refusing to capture");
            write_f32(file, x);
            written += 1;
        }
        println!("FIXTURE_CAPTURED sdp_al{al} cs={} chunk_num={}", decode_cs(al), (al as i32 + decode_cs(al) - 1) / decode_cs(al));
    }
    for &(nr, nc) in &Q4K_SHAPES {
        let f = format!("q4k_{nr}x{nc}.f32");
        if fixture_dir().join(&f).exists() {
            continue;
        }
        let inp = q4k_inputs(nr, nc);
        let (a, b) = (run_q4k(gpu, &inp), run_q4k(gpu, &inp));
        assert_eq!(n_bitdiff(&a, &b), 0, "base q4k {nr}x{nc} differs run-to-run; refusing to capture");
        write_f32(&f, &a);
        written += 1;
        println!("FIXTURE_CAPTURED q4k_{nr}x{nc}");
    }
    for &(nr, nc) in &Q6K_SHAPES {
        let f = format!("q6k_{nr}x{nc}.f32");
        if fixture_dir().join(&f).exists() {
            continue;
        }
        let inp = q6k_inputs(nr, nc);
        let (a, b) = (run_q6k(gpu, &inp), run_q6k(gpu, &inp));
        assert_eq!(n_bitdiff(&a, &b), 0, "base q6k {nr}x{nc} differs run-to-run; refusing to capture");
        write_f32(&f, &a);
        written += 1;
        println!("FIXTURE_CAPTURED q6k_{nr}x{nc}");
    }
    written
}
