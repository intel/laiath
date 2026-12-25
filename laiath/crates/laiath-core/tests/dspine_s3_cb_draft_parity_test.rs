// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpine S3 batched-draft parity binary (testset case V04,
//! `.laiath/tasks/11-09-dspine-qwen38-27b-s3-quality/plan.md` Kernel routing).
//!
//! Shared by kernel items KE (batched draft attention) and KF (batched bridge
//! write / refinement) and by WP1 (step tests): each owner appends its own
//! section below; this header (`gpu_enabled`) is common. Every test runs only
//! with `LAIATH_TEST_GPU=1` and prints `SKIP: <reason>` when it did not run.
//! Env: `LAIATH_TEST_QWEN_GGUF` (target), `LAIATH_TEST_DSPINE_GGUF` (draft).
//!
//! Run (V04):
//!   cd laiath && LAIATH_TEST_GPU=1 LAIATH_TEST_QWEN_GGUF=<target gguf> \
//!     LAIATH_TEST_DSPINE_GGUF=<draft gguf> cargo test --release --features sycl \
//!     -p laiath-core --test dspine_s3_cb_draft_parity_test -- <names> --exact \
//!     --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;

fn gpu_enabled() -> bool {
    std::env::var("LAIATH_TEST_GPU").ok().as_deref() == Some("1")
}

// ---------------------------------------------------------------------------
// KF — batched bridge write over n*16 rows (per-session anchor code) and
// batched refinement over n*15 rows (one shared stash layout).
// Contract + tolerances: .laiath/tasks/11-09-dspine-qwen38-27b-s3-quality/
// kernel/KF-design.md. Oracle: the S2 single-session entries
// (`laiath_dspine_bridge_write`, `laiath_dspine_refine_idx`), run once per
// session; the batched rows of session s must equal them bit for bit.
// ---------------------------------------------------------------------------
mod kf {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::PathBuf;

    use laiath_core::model::gguf::GgufFile;
    use laiath_kernels::dspine as kd;
    use laiath_kernels::gpu::{laiath_gpu_memcpy_d2d_async, DeviceBuffer, GpuDevice};

    pub const H: usize = 5120;
    pub const C: usize = 1024;
    pub const R: usize = 512;
    pub const V: usize = 248_320;
    pub const T: usize = 16;
    pub const L: usize = 5;
    pub const K: usize = kd::DSPINE_REFINE_K;
    pub const BRIDGE_EPS: f32 = 1e-6;
    pub const CHUNK: usize = 8192;
    /// Session counts of the V04 matrix.
    pub const NS: [usize; 3] = [1, 2, 4];

    pub fn env_path(key: &str) -> Option<PathBuf> {
        let p = PathBuf::from(std::env::var(key).ok()?);
        p.exists().then_some(p)
    }

    /// Raw bytes + dtype of one GGUF tensor.
    pub fn tensor_bytes(g: &GgufFile, f: &mut File, name: &str) -> (Vec<u8>, u32) {
        let info = g.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
        let n: u64 = info.dims.iter().product();
        let size = match info.dtype {
            0 => n * 4,
            30 => n * 2,
            12 => n / 256 * 144,
            14 => n / 256 * 210,
            d => panic!("tensor {name}: dtype {d} not handled by the KF test reader"),
        };
        f.seek(SeekFrom::Start(g.tensor_data_offset(info))).expect("seek");
        let mut buf = vec![0u8; size as usize];
        f.read_exact(&mut buf).expect("read tensor");
        (buf, info.dtype)
    }
    fn as_u16(b: &[u8]) -> Vec<u16> {
        b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    fn as_f32(b: &[u8], dtype: u32) -> Vec<f32> {
        match dtype {
            0 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            30 => as_u16(b).into_iter().map(|u| f32::from_bits((u as u32) << 16)).collect(),
            d => panic!("as_f32: dtype {d}"),
        }
    }
    pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let d = gpu.alloc::<T>(v.len()).expect("alloc");
        d.copy_from_host(v).expect("h2d");
        d
    }
    pub fn down<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        d.copy_to_host(&mut v).expect("d2h");
        v
    }
    /// D2D copy of `n` elements: `src[0..n]` -> `dst[off..off+n]` (element offsets).
    pub fn d2d<T: Copy>(dst: &DeviceBuffer<T>, off: usize, src: &DeviceBuffer<T>, n: usize) {
        let sz = std::mem::size_of::<T>();
        let rc = unsafe {
            laiath_gpu_memcpy_d2d_async((dst.as_mut_ptr() as *mut u8).add(off * sz), src.as_ptr() as *const u8, (n * sz) as i64)
        };
        assert_eq!(rc, 0, "d2d");
    }

    /// Draft bridge tensors in the KB D23 layout, uploaded from the GGUF bytes.
    pub struct D23 {
        pub read: Vec<DeviceBuffer<u16>>,
        pub write: Vec<DeviceBuffer<u16>>,
        pub packed_w: DeviceBuffer<u16>,
        pub gate_b: DeviceBuffer<f32>,
        pub codebook: DeviceBuffer<u8>,
        pub cb_dtype: u32,
        pub next_norm: Vec<DeviceBuffer<f32>>,
        pub rms_eps: f32,
    }
    pub fn load_d23(gpu: &GpuDevice, path: &PathBuf) -> D23 {
        let g = GgufFile::open(path).expect("open draft gguf");
        let mut f = File::open(path).expect("open draft file");
        let rms_eps = g.get_f32("dflash.attention.layer_norm_rms_epsilon").expect("rms eps");
        let (mut read, mut write, mut next_norm) = (Vec::new(), Vec::new(), Vec::new());
        for l in 0..L {
            let (b, dt) = tensor_bytes(&g, &mut f, &format!("blk.{l}.dspine_read.weight"));
            assert_eq!(dt, 30);
            read.push(up(gpu, &as_u16(&b)));
            let (b, dt) = tensor_bytes(&g, &mut f, &format!("blk.{l}.dspine_write.weight"));
            assert_eq!(dt, 30);
            write.push(up(gpu, &as_u16(&b)));
            let nn = if l + 1 < L { format!("blk.{}.attn_norm.weight", l + 1) } else { "output_norm.weight".into() };
            let (b, dt) = tensor_bytes(&g, &mut f, &nn);
            next_norm.push(up(gpu, &as_f32(&b, dt)));
        }
        let mut packed = Vec::with_capacity(3 * R * C);
        for name in ["dspine_gate.weight", "dspine_pred_gate.weight", "dspine_prev.weight"] {
            let (b, dt) = tensor_bytes(&g, &mut f, name);
            assert_eq!(dt, 30);
            packed.extend(as_u16(&b));
        }
        assert_eq!(packed.len(), 3 * R * C);
        let (b, dt) = tensor_bytes(&g, &mut f, "dspine_gate.bias");
        let gate_b = as_f32(&b, dt);
        let (cb, cb_dtype) = tensor_bytes(&g, &mut f, "dspine_codebook.weight");
        D23 {
            read,
            write,
            packed_w: up(gpu, &packed),
            gate_b: up(gpu, &gate_b),
            codebook: up(gpu, &cb),
            cb_dtype,
            next_norm,
            rms_eps,
        }
    }

    /// Target `output.weight` (Q6_K) as SOA device planes.
    pub struct Head {
        pub ql: DeviceBuffer<u8>,
        pub qh: DeviceBuffer<u8>,
        pub sc: DeviceBuffer<u8>,
        pub d: DeviceBuffer<u8>,
    }
    pub fn load_head(gpu: &GpuDevice, path: &PathBuf) -> Head {
        let g = GgufFile::open(path).expect("open target gguf");
        let mut f = File::open(path).expect("open target file");
        let (aos, dt) = tensor_bytes(&g, &mut f, "output.weight");
        assert_eq!(dt, 14, "target output.weight must be Q6_K");
        let (ql, qh, sc, d) = laiath_core::model::weights::split_q6k_to_soa(&aos);
        Head { ql: up(gpu, &ql), qh: up(gpu, &qh), sc: up(gpu, &sc), d: up(gpu, &d) }
    }

    /// Full TG / TSV on device (S2 KB build, chunk 8192).
    pub fn build_tables(gpu: &GpuDevice, w: &D23, head: &Head) -> (DeviceBuffer<u16>, DeviceBuffer<u16>) {
        let tg = gpu.alloc::<u16>(V * R).unwrap();
        let tsv = gpu.alloc::<u16>(V * 2 * R).unwrap();
        let sb = kd::laiath_dspine_tables_scratch_bytes(CHUNK as i32, H as i32, C as i32, R as i32);
        let scratch = gpu.alloc::<u8>(sb).unwrap();
        let rc = unsafe {
            kd::laiath_dspine_build_tables(
                head.ql.as_ptr(), head.qh.as_ptr(), head.sc.as_ptr() as *const i8, head.d.as_ptr() as *const u16,
                w.next_norm[L - 1].as_ptr(), w.write[L - 1].as_ptr(), w.packed_w.as_ptr().add(R * C),
                w.codebook.as_ptr(), w.cb_dtype as i32,
                V as i32, H as i32, C as i32, R as i32, CHUNK as i32,
                tg.as_mut_ptr(), tsv.as_mut_ptr(), scratch.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "build_tables rc");
        gpu.sync();
        (tg, tsv)
    }

    /// Deterministic pseudo-hidden rows (xorshift, per-row scale 0.5..4.5).
    pub fn pseudo_rows(seed: u64, t: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v = Vec::with_capacity(t * H);
        for row in 0..t {
            let scale = 0.5 + (row % 9) as f32 * 0.5;
            for _ in 0..H {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = (s >> 40) as f32 / (1u64 << 24) as f32;
                v.push((u * 2.0 - 1.0) * scale);
            }
        }
        v
    }

    /// Pseudo top-16 candidate rows: 16 distinct ids per row, ascending (the
    /// KB candidate-order contract). Row r of session `seed` shares a few ids
    /// with its neighbour so the sender rows overlap as in a real chain.
    pub fn pseudo_cand(seed: u64, rows: usize) -> Vec<i32> {
        let mut s = seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1;
        let mut out = Vec::with_capacity(rows * K);
        let mut prev: Vec<i32> = Vec::new();
        for _ in 0..rows {
            let mut ids: Vec<i32> = prev.iter().take(3).copied().collect();
            while ids.len() < K {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let id = (s % V as u64) as i32;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            ids.sort_unstable();
            prev = ids.clone();
            out.extend(ids);
        }
        out
    }

    /// Device outputs of a bridge write over `rows` rows.
    pub struct Bridge {
        pub x: DeviceBuffer<f32>,
        pub codes: DeviceBuffer<u16>,
        pub raw: DeviceBuffer<f32>,
        pub rms: DeviceBuffer<f32>,
        pub packed: DeviceBuffer<f32>,
        pub out: DeviceBuffer<f32>,
        pub normed: DeviceBuffer<u16>,
        pub scratch: DeviceBuffer<u8>,
    }
    pub fn bridge_alloc(gpu: &GpuDevice, n: usize) -> Bridge {
        let rows = n * T;
        let sb = kd::laiath_dspine_bridge_scratch_bytes(rows as i32, H as i32, C as i32, R as i32);
        assert!(sb > 0);
        Bridge {
            x: gpu.alloc(rows * H).unwrap(),
            codes: gpu.alloc(n * C).unwrap(),
            raw: gpu.alloc(rows * H).unwrap(),
            rms: gpu.alloc(rows).unwrap(),
            packed: gpu.alloc(rows * 3 * R).unwrap(),
            out: gpu.alloc(rows * H).unwrap(),
            normed: gpu.alloc(rows * H).unwrap(),
            scratch: gpu.alloc(sb).unwrap(),
        }
    }

    /// Host copies of one bridge write (bit patterns).
    #[derive(PartialEq)]
    pub struct BridgeHost {
        pub codes: Vec<u16>,
        pub raw: Vec<u32>,
        pub rms: Vec<u32>,
        pub packed: Vec<u32>,
        pub out: Vec<u32>,
        pub normed: Vec<u16>,
    }
    fn bits(v: Vec<f32>) -> Vec<u32> {
        v.into_iter().map(f32::to_bits).collect()
    }
    /// Session `s` slice of a batched bridge (rows `s*T..s*T+T`).
    pub fn bridge_host(b: &Bridge, n: usize, s: usize) -> BridgeHost {
        let codes = down(&b.codes, n * C)[s * C..(s + 1) * C].to_vec();
        let raw = bits(down(&b.raw, n * T * H)[s * T * H..(s + 1) * T * H].to_vec());
        let rms = bits(down(&b.rms, n * T)[s * T..(s + 1) * T].to_vec());
        let packed = bits(down(&b.packed, n * T * 3 * R)[s * T * 3 * R..(s + 1) * T * 3 * R].to_vec());
        let out = bits(down(&b.out, n * T * H)[s * T * H..(s + 1) * T * H].to_vec());
        let normed = down(&b.normed, n * T * H)[s * T * H..(s + 1) * T * H].to_vec();
        BridgeHost { codes, raw, rms, packed, out, normed }
    }
    /// Count of differing elements per tensor: codes, raw, rms, packed, out, normed.
    pub fn bridge_diff(a: &BridgeHost, b: &BridgeHost) -> [usize; 6] {
        fn nd<T: PartialEq>(x: &[T], y: &[T]) -> usize {
            x.iter().zip(y).filter(|(p, q)| p != q).count() + x.len().abs_diff(y.len())
        }
        [nd(&a.codes, &b.codes), nd(&a.raw, &b.raw), nd(&a.rms, &b.rms), nd(&a.packed, &b.packed), nd(&a.out, &b.out), nd(&a.normed, &b.normed)]
    }

    /// S2 single-session bridge (the oracle): `codebook_rows_bf16(anchor)` then
    /// `laiath_dspine_bridge_write` over T rows.
    pub fn solo_bridge(gpu: &GpuDevice, w: &D23, b: &Bridge, l: usize, x: &[f32], anchor: u32) {
        b.x.copy_from_host(x).unwrap();
        let rc = unsafe {
            kd::laiath_dspine_codebook_rows_bf16(
                w.codebook.as_ptr(), w.cb_dtype as i32, anchor as i32, 1, C as i32, (C as f32).sqrt(), b.codes.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "codebook_rows_bf16 rc");
        let rc = unsafe {
            kd::laiath_dspine_bridge_write(
                b.x.as_ptr(), w.read[l].as_ptr(), b.codes.as_ptr(), w.packed_w.as_ptr(), w.gate_b.as_ptr(),
                w.write[l].as_ptr(), w.next_norm[l].as_ptr(), w.rms_eps, BRIDGE_EPS,
                T as i32, H as i32, C as i32, R as i32,
                b.raw.as_mut_ptr(), b.rms.as_mut_ptr(), b.packed.as_mut_ptr(), b.out.as_mut_ptr(),
                b.normed.as_mut_ptr(), b.scratch.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "bridge_write rc");
        gpu.sync();
    }

    /// S3 batched bridge: one gather of the n anchor codes, one
    /// `laiath_dspine_bridge_write_n` over n*T rows.
    pub fn batched_bridge(gpu: &GpuDevice, w: &D23, b: &Bridge, l: usize, xs: &[f32], anchors_d: &DeviceBuffer<i32>, n: usize) {
        b.x.copy_from_host(xs).unwrap();
        let rc = unsafe {
            kd::laiath_dspine_codebook_gather_bf16(
                w.codebook.as_ptr(), w.cb_dtype as i32, anchors_d.as_ptr(), n as i32, V as i32, C as i32,
                (C as f32).sqrt(), b.codes.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "codebook_gather_bf16 rc");
        let rc = unsafe {
            kd::laiath_dspine_bridge_write_n(
                b.x.as_ptr(), w.read[l].as_ptr(), b.codes.as_ptr(), w.packed_w.as_ptr(), w.gate_b.as_ptr(),
                w.write[l].as_ptr(), w.next_norm[l].as_ptr(), w.rms_eps, BRIDGE_EPS,
                n as i32, T as i32, H as i32, C as i32, R as i32,
                b.raw.as_mut_ptr(), b.rms.as_mut_ptr(), b.packed.as_mut_ptr(), b.out.as_mut_ptr(),
                b.normed.as_mut_ptr(), b.scratch.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "bridge_write_n rc");
        gpu.sync();
    }
}

/// KF (V04): for n in {1, 2, 4}, the batched bridge write of each of the 5
/// draft layers and the batched refinement over the layer-4 stash equal the
/// S2 single-session entries run once per session, bit for bit, per session
/// and per row (anchor code, raw, rms, packed, out, normed; idx, scores and
/// the host chain picks). Sessions get distinct inputs and anchors, and two
/// sessions share one anchor id (gather duplicates). The refinement is also
/// checked in isolation (batched scorer over the concatenated solo stashes),
/// so a bridge difference and a scorer difference are told apart. Guard row:
/// an anchor id outside [0, V) gathers a NaN code row, never an OOB read.
/// Refine guard row (FIX3, KF-OOB-1, n = 2): session 1 row 3 holds a -1 and a
/// V candidate; their scores are -inf, no pick names them, and every other
/// score / idx entry equals the call with the two ids replaced by valid ones
/// (except the next row's entries whose sender is a replaced id: their sender
/// message is 0 by contract, so those are checked finite instead).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_draft_bridge_refine_parity() {
    use kf::*;
    use laiath_kernels::dspine as kd;
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let (Some(dpath), Some(tpath)) = (env_path("LAIATH_TEST_DSPINE_GGUF"), env_path("LAIATH_TEST_QWEN_GGUF")) else {
        eprintln!("SKIP: LAIATH_TEST_DSPINE_GGUF / LAIATH_TEST_QWEN_GGUF unset or missing");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let w = load_d23(&gpu, &dpath);
    let head = load_head(&gpu, &tpath);
    let (tg, tsv) = build_tables(&gpu, &w, &head);
    // Session anchors: real token ids; sessions 1 and 3 share one id.
    let anchors_all: [u32; 4] = [9707, 151_643, 220, 151_643];
    let np = T - 1;

    // Guard row: ids -1 and V gather NaN rows (0x7FC0), id 5 a real row.
    {
        let ids = up(&gpu, &[-1i32, V as i32, 5]);
        let out = gpu.alloc::<u16>(3 * C).unwrap();
        let rc = unsafe {
            kd::laiath_dspine_codebook_gather_bf16(w.codebook.as_ptr(), w.cb_dtype as i32, ids.as_ptr(), 3, V as i32, C as i32, 1.0, out.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        gpu.sync();
        let o = down(&out, 3 * C);
        let nan_rows = o[..2 * C].iter().all(|&u| u == 0x7FC0);
        let row5 = gpu.alloc::<u16>(C).unwrap();
        let rc = unsafe { kd::laiath_dspine_codebook_rows_bf16(w.codebook.as_ptr(), w.cb_dtype as i32, 5, 1, C as i32, 1.0, row5.as_mut_ptr()) };
        assert_eq!(rc, 0);
        gpu.sync();
        let real_eq = o[2 * C..] == down(&row5, C)[..];
        println!("CB_KF_GATHER_GUARD oob_nan_rows={} real_row_equal={}", nan_rows as u8, real_eq as u8);
        assert!(nan_rows && real_eq, "codebook gather guard row failed");
    }

    let solo = bridge_alloc(&gpu, 1);
    let mut fails: Vec<String> = Vec::new();
    let mut guard_ok: Option<bool> = None;
    for &n in &NS {
        let batch = bridge_alloc(&gpu, n);
        let anchors = &anchors_all[..n];
        let anchors_d = up(&gpu, &anchors.iter().map(|&a| a as i32).collect::<Vec<_>>());
        let mut solo_l4: Vec<BridgeHost> = Vec::new();
        for l in 0..L {
            let xs_per: Vec<Vec<f32>> = (0..n).map(|s| pseudo_rows(7000 + 97 * l as u64 + s as u64, T)).collect();
            let xs: Vec<f32> = xs_per.concat();
            batched_bridge(&gpu, &w, &batch, l, &xs, &anchors_d, n);
            let mut eq = 0usize;
            let mut diffs = Vec::new();
            for s in 0..n {
                solo_bridge(&gpu, &w, &solo, l, &xs_per[s], anchors[s]);
                let hs = bridge_host(&solo, 1, 0);
                let hb = bridge_host(&batch, n, s);
                let d = bridge_diff(&hb, &hs);
                if d.iter().all(|&x| x == 0) {
                    eq += 1;
                } else {
                    diffs.push(format!("s{s}:{d:?}"));
                }
                if l == L - 1 {
                    solo_l4.push(hs);
                }
            }
            println!(
                "CB_KF_BRIDGE n={n} layer={l} sessions_equal={eq}/{n} diffs(codes,raw,rms,packed,out,normed)=[{}]",
                diffs.join(" ")
            );
            if eq != n {
                fails.push(format!("bridge n={n} layer={l}"));
            }
        }

        // Refinement. Candidates: per-session pseudo top-16 rows (ascending ids).
        let cand_per: Vec<Vec<i32>> = (0..n).map(|s| pseudo_cand(31 + s as u64, np)).collect();
        let cand_all: Vec<i32> = cand_per.concat();
        let cand_d = up(&gpu, &cand_all);
        let idx_b = gpu.alloc::<i32>(n * np * K).unwrap();
        let sc_b = gpu.alloc::<f32>(n * np * K * K).unwrap();
        let cand_s = gpu.alloc::<i32>(np * K).unwrap();
        let idx_s = gpu.alloc::<i32>(np * K).unwrap();
        let sc_s = gpu.alloc::<f32>(np * K * K).unwrap();
        let (ql, qh, hsc, hd) = (head.ql.as_ptr(), head.qh.as_ptr(), head.sc.as_ptr() as *const i8, head.d.as_ptr() as *const u16);
        let refine_n = |raw: *const f32, rms: *const f32, packed: *const f32| {
            let rc = unsafe {
                kd::laiath_dspine_refine_idx_n(
                    raw, rms, packed, n as i32, T as i32, cand_d.as_ptr(), anchors_d.as_ptr(),
                    ql, qh, hsc, hd, w.next_norm[L - 1].as_ptr(), tg.as_ptr(), tsv.as_ptr(), w.gate_b.as_ptr(),
                    H as i32, R as i32, V as i32, idx_b.as_mut_ptr(), sc_b.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "refine_idx_n rc");
            gpu.sync();
            (down(&idx_b, n * np * K), bits_f(down(&sc_b, n * np * K * K)))
        };
        // Solo oracle per session: S2 refine on the session's solo layer-4 stash.
        let mut solo_idx: Vec<Vec<i32>> = Vec::new();
        let mut solo_sc: Vec<Vec<u32>> = Vec::new();
        let solo_raw = gpu.alloc::<f32>(n * T * H).unwrap();
        let solo_rms = gpu.alloc::<f32>(n * T).unwrap();
        let solo_pk = gpu.alloc::<f32>(n * T * 3 * R).unwrap();
        for s in 0..n {
            let hs = &solo_l4[s];
            let raw_f: Vec<f32> = hs.raw.iter().map(|&b| f32::from_bits(b)).collect();
            let rms_f: Vec<f32> = hs.rms.iter().map(|&b| f32::from_bits(b)).collect();
            let pk_f: Vec<f32> = hs.packed.iter().map(|&b| f32::from_bits(b)).collect();
            let (r1, r2, r3) = (up(&gpu, &raw_f), up(&gpu, &rms_f), up(&gpu, &pk_f));
            // Concatenated solo stash (isolation run of the batched scorer).
            d2d(&solo_raw, s * T * H, &r1, T * H);
            d2d(&solo_rms, s * T, &r2, T);
            d2d(&solo_pk, s * T * 3 * R, &r3, T * 3 * R);
            cand_s.copy_from_host(&cand_per[s]).unwrap();
            let rc = unsafe {
                kd::laiath_dspine_refine_idx(
                    r1.as_ptr(), r2.as_ptr(), r3.as_ptr(), T as i32, cand_s.as_ptr(), anchors[s] as i32,
                    ql, qh, hsc, hd, w.next_norm[L - 1].as_ptr(), tg.as_ptr(), tsv.as_ptr(), w.gate_b.as_ptr(),
                    H as i32, R as i32, V as i32, idx_s.as_mut_ptr(), sc_s.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "refine_idx rc");
            gpu.sync();
            solo_idx.push(down(&idx_s, np * K));
            solo_sc.push(bits_f(down(&sc_s, np * K * K)));
        }
        gpu.sync();
        let cmp = |label: &str, idx: &[i32], sc: &[u32], fails: &mut Vec<String>| {
            let mut eq = 0usize;
            let mut picks_eq = 0usize;
            let mut detail = Vec::new();
            for s in 0..n {
                let ib = &idx[s * np * K..(s + 1) * np * K];
                let sb = &sc[s * np * K * K..(s + 1) * np * K * K];
                let ni = ib.iter().zip(&solo_idx[s]).filter(|(a, b)| a != b).count();
                let ns = sb.iter().zip(&solo_sc[s]).filter(|(a, b)| a != b).count();
                let cand_u: Vec<u32> = cand_per[s].iter().map(|&c| c as u32).collect();
                let pb = kd::dspine_chain(ib, &cand_u, K);
                let ps = kd::dspine_chain(&solo_idx[s], &cand_u, K);
                if ni == 0 && ns == 0 {
                    eq += 1;
                } else {
                    detail.push(format!("s{s}:idx={ni},score={ns}"));
                }
                if pb == ps {
                    picks_eq += 1;
                }
            }
            println!(
                "CB_KF_REFINE {label} n={n} sessions_equal={eq}/{n} picks_equal={picks_eq}/{n} rows={} [{}]",
                n * np, detail.join(" ")
            );
            if eq != n || picks_eq != n {
                fails.push(format!("refine {label} n={n}"));
            }
        };
        // (a) Scorer in isolation: batched scorer over the concatenated solo stashes.
        let (idx_iso, sc_iso) = refine_n(solo_raw.as_ptr(), solo_rms.as_ptr(), solo_pk.as_ptr());
        cmp("iso", &idx_iso, &sc_iso, &mut fails);
        // (b) End to end: batched scorer over the batched layer-4 stash.
        let (idx_e2e, sc_e2e) = refine_n(batch.raw.as_ptr(), batch.rms.as_ptr(), batch.packed.as_ptr());
        cmp("e2e", &idx_e2e, &sc_e2e, &mut fails);

        // (c) Refine guard row (FIX3 KF-OOB-1): n = 2, session 1 row 3 =
        // [-1, 5, 7, .., 31, V] vs the reference row [3, 5, 7, .., 31, 33].
        if n == 2 {
            let g_bad = np + 3; // global proposal row of session 1 row 3
            let bad_slots = [0usize, K - 1];
            let valid: Vec<i32> = (0..(K as i32 - 2)).map(|j| 5 + 2 * j).collect();
            let mut row_bad = vec![-1i32];
            row_bad.extend(&valid);
            row_bad.push(V as i32);
            let mut row_ref = vec![3i32];
            row_ref.extend(&valid);
            row_ref.push(33);
            let mut cand_bad = cand_all.clone();
            cand_bad[g_bad * K..(g_bad + 1) * K].copy_from_slice(&row_bad);
            let mut cand_ref = cand_all.clone();
            cand_ref[g_bad * K..(g_bad + 1) * K].copy_from_slice(&row_ref);
            let run = |cand: &[i32]| {
                let cd = up(&gpu, cand);
                let rc = unsafe {
                    kd::laiath_dspine_refine_idx_n(
                        batch.raw.as_ptr(), batch.rms.as_ptr(), batch.packed.as_ptr(), n as i32, T as i32,
                        cd.as_ptr(), anchors_d.as_ptr(),
                        ql, qh, hsc, hd, w.next_norm[L - 1].as_ptr(), tg.as_ptr(), tsv.as_ptr(), w.gate_b.as_ptr(),
                        H as i32, R as i32, V as i32, idx_b.as_mut_ptr(), sc_b.as_mut_ptr(),
                    )
                };
                gpu.sync();
                (rc, down(&idx_b, n * np * K), down(&sc_b, n * np * K * K))
            };
            let (rc_b, idx_g, sc_g) = run(&cand_bad);
            let (rc_r, idx_r, sc_r) = run(&cand_ref);
            // Bad row: every sender's score at the two invalid slots is -inf.
            let mut bad_inf = rc_b == 0 && rc_r == 0;
            for kk in 0..K {
                for &kp in &bad_slots {
                    bad_inf &= sc_g[g_bad * K * K + kk * K + kp] == f32::NEG_INFINITY;
                }
            }
            // No pick of the bad row names an invalid slot.
            let picks_valid = (0..K).all(|kk| !bad_slots.contains(&(idx_g[g_bad * K + kk] as usize)));
            // Others: every score / idx bit-exact, except the bad row's invalid slots
            // and the next row's senders that are replaced ids (finite instead).
            let mut others_eq = true;
            let mut n_diff = 0usize;
            for g in 0..n * np {
                for kk in 0..K {
                    let sender_replaced = g == g_bad + 1 && bad_slots.contains(&kk);
                    for kp in 0..K {
                        if g == g_bad && bad_slots.contains(&kp) {
                            continue;
                        }
                        let e = g * K * K + kk * K + kp;
                        if sender_replaced {
                            if !sc_g[e].is_finite() {
                                others_eq = false;
                                n_diff += 1;
                            }
                        } else if sc_g[e].to_bits() != sc_r[e].to_bits() {
                            others_eq = false;
                            n_diff += 1;
                        }
                    }
                    if !sender_replaced && g != g_bad && idx_g[g * K + kk] != idx_r[g * K + kk] {
                        others_eq = false;
                        n_diff += 1;
                    }
                }
            }
            println!(
                "CB_KF_REFINE_GUARD bad_slots_inf={} picks_valid={} others_equal={} (rc={rc_b},{rc_r} diffs={n_diff})",
                bad_inf as u8, picks_valid as u8, others_eq as u8
            );
            guard_ok = Some(bad_inf && picks_valid && others_eq);
        }

        // Timing (reported, not gated): one bridge_write_n over n*T rows at layer 0,
        // 20 back-to-back calls after a warm-up (inputs left from the last layer run).
        {
            let call = || unsafe {
                kd::laiath_dspine_bridge_write_n(
                    batch.x.as_ptr(), w.read[0].as_ptr(), batch.codes.as_ptr(), w.packed_w.as_ptr(), w.gate_b.as_ptr(),
                    w.write[0].as_ptr(), w.next_norm[0].as_ptr(), w.rms_eps, BRIDGE_EPS,
                    n as i32, T as i32, H as i32, C as i32, R as i32,
                    batch.raw.as_mut_ptr(), batch.rms.as_mut_ptr(), batch.packed.as_mut_ptr(), batch.out.as_mut_ptr(),
                    batch.normed.as_mut_ptr(), batch.scratch.as_mut_ptr(),
                )
            };
            assert_eq!(call(), 0);
            gpu.sync();
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                assert_eq!(call(), 0);
            }
            gpu.sync();
            println!("CB_KF_TIME n={n} bridge_write_n_us={:.1}", t0.elapsed().as_secs_f64() * 1e6 / 20.0);
        }
    }
    let ok = fails.is_empty();
    println!("CB_KF ns=1,2,4 layers={L} bridge_refine_equal={}", ok as u8);
    assert!(ok, "KF batched parity failed: {fails:?}");
    assert_eq!(guard_ok, Some(true), "KF refine guard row (FIX3 KF-OOB-1) failed");
}

fn bits_f(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

// ---------------------------------------------------------------------------
// KE — batched block-causal draft attention
// (`laiath_esimd_dspine_attn_nsess_lgrf`, sycl/sdp_gqa_noncausal_nsess_lgrf.cpp).
//
// Inputs per session s (draft dims: 32/8 heads, head dim 128, block 16):
//   * an n_kv-head ctx cache [NKV, cap_s, HD] whose row c holds absolute
//     position cache_base_s + c (one session has cache_base > 0, the rebased
//     window cache), window [win_start_s, ctx_len_s), win_start =
//     ctx_len - (8192 - 1) when ctx_len >= 8192 (`dspine_win_start`);
//   * its 16 block K/V rows and 16 q rows, pooled across sessions at row
//     s*16 + i ([NKV|NH, n*16, HD]).
// Cache rows OUTSIDE the window (before win_start, and the slack after
// ctx_len where S2 wrote the block rows) are filled with a BF16 NaN: one read
// of them turns the output NaN, so the window bounds and the "block rows come
// from the pooled buffer" contract are both checked.
//
// Gates:
//   P1  batched n (4 and 2) is BIT-EXACT to n solo n_sessions=1 calls (the
//       kernel has no cross-thread dependency; anything less is session-axis
//       aliasing).
//   P2  n=1 equals the S2 KA entry output: the S2 chain (contiguous window +
//       block K/V -> `laiath_repeat_kv_bf16` x2 -> `laiath_gqa_attention_
//       noncausal_ct(causal_tail = 16)`) on the same values, gate max_abs and
//       max_abs/peak <= 5e-3 and cossim >= 0.9999 (the DFlash2 n-session
//       kernel's gate vs the oneDNN path it replaced: both round the softmax
//       probabilities to bf16 before P.V, ~1 bf16 ulp is the floor).
//   P3  vs an f64 CPU reference for block rows 0/7/15 of every head (same
//       5e-3 gate as S2 `dspine_attn_block_causal_parity`), plus the mask
//       engagement proof (block V rows carry +2.0; row 0 must sit > 10x its
//       error away from the unmasked answer).
//   P4  unsupported shapes / invalid scalars return 1 (no launch).
// ---------------------------------------------------------------------------

mod ke {
    pub const NH: usize = 32;
    pub const NKV: usize = 8;
    pub const HD: usize = 128;
    pub const T: usize = 16;
    pub const W: usize = 8192;
    pub const ROWS: &[usize] = &[0, 7, 15];
    pub const TOL_ABS: f32 = 5e-3;
    pub const TOL_REL: f32 = 5e-3;
    pub const COSSIM_GATE: f64 = 0.9999;
    pub const BLOCK_V_BIAS: f32 = 2.0;
    pub const BF16_NAN: u16 = 0x7FC0;
    /// Cache rows allocated past ctx_len (S2's block slot + slack), poisoned.
    pub const SLACK: usize = 32;

    pub fn to_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        let bias = 0x7FFF + ((bits >> 16) & 1);
        (bits.wrapping_add(bias) >> 16) as u16
    }

    pub fn from_bf16(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }

    /// xorshift64 Box-Muller N(0, 0.5^2), BF16-rounded.
    pub fn synth_bf16(n: usize, seed: u64) -> Vec<u16> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next_u = move || -> f64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let r = (-2.0 * next_u().ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * next_u();
            out.push(to_bf16((r * th.cos() * 0.5) as f32));
            if out.len() < n {
                out.push(to_bf16((r * th.sin() * 0.5) as f32));
            }
        }
        out
    }

    pub fn win_start(ctx_len: usize) -> usize {
        if ctx_len >= W { ctx_len - (W - 1) } else { 0 }
    }

    /// One session's host data.
    pub struct Sess {
        pub ctx_len: usize,
        pub win_start: usize,
        pub cache_base: usize,
        pub cap: usize,
        /// [NKV, cap, HD]; window rows real, every other row BF16 NaN.
        pub k_cache: Vec<u16>,
        pub v_cache: Vec<u16>,
        /// [NKV, T, HD] block K/V (V carries +BLOCK_V_BIAS).
        pub k_blk: Vec<u16>,
        pub v_blk: Vec<u16>,
        /// [NH, T, HD]
        pub q: Vec<u16>,
    }

    impl Sess {
        pub fn new(ctx_len: usize, cache_base: usize, seed: u64) -> Sess {
            let ws = win_start(ctx_len);
            assert!(cache_base <= ws, "cache_base {cache_base} > win_start {ws}");
            let cap = ctx_len - cache_base + SLACK;
            let mut k_cache = synth_bf16(NKV * cap * HD, seed + 1);
            let mut v_cache = synth_bf16(NKV * cap * HD, seed + 2);
            for h in 0..NKV {
                for c in 0..cap {
                    let pos = cache_base + c;
                    if pos < ws || pos >= ctx_len {
                        for d in 0..HD {
                            k_cache[(h * cap + c) * HD + d] = BF16_NAN;
                            v_cache[(h * cap + c) * HD + d] = BF16_NAN;
                        }
                    }
                }
            }
            let k_blk = synth_bf16(NKV * T * HD, seed + 3);
            let v_blk: Vec<u16> = synth_bf16(NKV * T * HD, seed + 4)
                .into_iter()
                .map(|x| to_bf16(from_bf16(x) + BLOCK_V_BIAS))
                .collect();
            let q = synth_bf16(NH * T * HD, seed + 5);
            Sess { ctx_len, win_start: ws, cache_base, cap, k_cache, v_cache, k_blk, v_blk, q }
        }

        pub fn ctx_rows(&self) -> usize {
            self.ctx_len - self.win_start
        }

        pub fn seq_k(&self) -> usize {
            self.ctx_rows() + T
        }

        /// Contiguous [NKV, seq_k, HD] window + block (the S2 cache view
        /// `[win_start, ctx_len + T)` after the block rows were written).
        pub fn window(&self, cache: &[u16], blk: &[u16]) -> Vec<u16> {
            let (sk, cr) = (self.seq_k(), self.ctx_rows());
            let off = self.win_start - self.cache_base;
            let mut out = vec![0u16; NKV * sk * HD];
            for h in 0..NKV {
                for j in 0..cr {
                    let src = (h * self.cap + off + j) * HD;
                    out[(h * sk + j) * HD..(h * sk + j + 1) * HD].copy_from_slice(&cache[src..src + HD]);
                }
                for i in 0..T {
                    let src = (h * T + i) * HD;
                    out[(h * sk + cr + i) * HD..(h * sk + cr + i + 1) * HD].copy_from_slice(&blk[src..src + HD]);
                }
            }
            out
        }
    }

    /// f64 reference for one (head, block row) over the contiguous window
    /// `k`/`v` [NKV, seq_k, HD]; `visible` = leading window rows attended.
    #[allow(clippy::too_many_arguments)]
    pub fn ref_row(
        q: &[u16], k: &[u16], v: &[u16], seq_k: usize, h: usize, row: usize, visible: usize,
        scale: f64,
    ) -> Vec<f64> {
        let kvh = h / (NH / NKV);
        let qv: Vec<f64> = (0..HD).map(|d| from_bf16(q[(h * T + row) * HD + d]) as f64).collect();
        let mut sc = vec![0f64; visible];
        let mut mx = f64::NEG_INFINITY;
        for (j, s) in sc.iter_mut().enumerate() {
            let base = (kvh * seq_k + j) * HD;
            let mut dot = 0f64;
            for d in 0..HD {
                dot += qv[d] * from_bf16(k[base + d]) as f64;
            }
            *s = dot * scale;
            if *s > mx {
                mx = *s;
            }
        }
        let mut den = 0f64;
        for s in sc.iter_mut() {
            *s = (*s - mx).exp();
            den += *s;
        }
        let mut out = vec![0f64; HD];
        for (j, p) in sc.iter().enumerate() {
            let base = (kvh * seq_k + j) * HD;
            for d in 0..HD {
                out[d] += p * from_bf16(v[base + d]) as f64;
            }
        }
        for o in out.iter_mut() {
            *o /= den;
        }
        out
    }

    pub fn cossim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    /// Pool per-session [H, T, HD] arrays into [H, n*T, HD] (row s*T + i).
    pub fn pool(parts: &[&[u16]], heads: usize) -> Vec<u16> {
        let n = parts.len();
        let mut out = vec![0u16; heads * n * T * HD];
        for (s, p) in parts.iter().enumerate() {
            for h in 0..heads {
                for i in 0..T {
                    let dst = (h * n * T + s * T + i) * HD;
                    let src = (h * T + i) * HD;
                    out[dst..dst + HD].copy_from_slice(&p[src..src + HD]);
                }
            }
        }
        out
    }

    /// Session s's [NH, T, HD] slice out of a pooled [NH, n*T, HD] output.
    pub fn unpool(out: &[f32], n: usize, s: usize) -> Vec<f32> {
        let mut r = vec![0f32; NH * T * HD];
        for h in 0..NH {
            for i in 0..T {
                let src = (h * n * T + s * T + i) * HD;
                r[(h * T + i) * HD..(h * T + i + 1) * HD].copy_from_slice(&out[src..src + HD]);
            }
        }
        r
    }
}

/// Device copies of one session's ctx cache (kept alive for the whole test).
struct KeDev {
    k: laiath_kernels::gpu::DeviceBuffer<u16>,
    v: laiath_kernels::gpu::DeviceBuffer<u16>,
}

/// One batched (or solo, n=1) KE call over `ss` with their device caches.
fn ke_run(gpu: &GpuDevice, ss: &[&ke::Sess], devs: &[&KeDev], scale: f32) -> (i32, Vec<f32>) {
    use ke::*;
    use laiath_kernels::attention;
    let n = ss.len();
    let q = pool(&ss.iter().map(|s| s.q.as_slice()).collect::<Vec<_>>(), NH);
    let kb = pool(&ss.iter().map(|s| s.k_blk.as_slice()).collect::<Vec<_>>(), NKV);
    let vb = pool(&ss.iter().map(|s| s.v_blk.as_slice()).collect::<Vec<_>>(), NKV);
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_kb = gpu.alloc::<u16>(kb.len()).expect("alloc k_blk");
    let d_vb = gpu.alloc::<u16>(vb.len()).expect("alloc v_blk");
    d_q.copy_from_host(&q).expect("h2d q");
    d_kb.copy_from_host(&kb).expect("h2d k_blk");
    d_vb.copy_from_host(&vb).expect("h2d v_blk");
    let kp: Vec<u64> = devs.iter().map(|d| d.k.as_ptr() as u64).collect();
    let vp: Vec<u64> = devs.iter().map(|d| d.v.as_ptr() as u64).collect();
    let params: Vec<i32> = ss
        .iter()
        .flat_map(|s| [s.ctx_len as i32, s.win_start as i32, s.cache_base as i32, (s.cap * HD) as i32])
        .collect();
    let d_kp = gpu.alloc::<u64>(n).expect("alloc k ptrs");
    let d_vp = gpu.alloc::<u64>(n).expect("alloc v ptrs");
    let d_par = gpu.alloc::<i32>(4 * n).expect("alloc params");
    d_kp.copy_from_host(&kp).expect("h2d k ptrs");
    d_vp.copy_from_host(&vp).expect("h2d v ptrs");
    d_par.copy_from_host(&params).expect("h2d params");
    let d_out = gpu.alloc::<f32>(NH * n * T * HD).expect("alloc out");
    // n=1 reads these host scalars instead of `d_par`; n>=2 ignores them.
    let p0 = &params[0..4];
    let rc = unsafe {
        attention::laiath_esimd_dspine_attn_nsess_lgrf(
            d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
            n as i32, T as i32, NH as i32, NKV as i32, HD as i32, scale,
            d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
            d_par.as_ptr(), p0[0], p0[1], p0[2], p0[3],
        )
    };
    gpu.sync();
    let mut out = vec![0f32; NH * n * T * HD];
    if rc == 0 {
        d_out.copy_to_host(&mut out).expect("d2h out");
    }
    (rc, out)
}

/// The S2 KA chain for one session: window + block contiguous ->
/// repeat_kv x2 -> `_ct(causal_tail = T)`. Returns ([NH, T, HD], ms per call).
fn ke_s2_chain(gpu: &GpuDevice, s: &ke::Sess, scale: f32) -> (Vec<f32>, f64) {
    use ke::*;
    use laiath_kernels::{attention, elementwise};
    let sk = s.seq_k();
    let kw = s.window(&s.k_cache, &s.k_blk);
    let vw = s.window(&s.v_cache, &s.v_blk);
    let d_q = gpu.alloc::<u16>(s.q.len()).expect("alloc q");
    let d_k = gpu.alloc::<u16>(kw.len()).expect("alloc k");
    let d_v = gpu.alloc::<u16>(vw.len()).expect("alloc v");
    let d_ke = gpu.alloc::<u16>(NH * sk * HD).expect("alloc k_exp");
    let d_ve = gpu.alloc::<u16>(NH * sk * HD).expect("alloc v_exp");
    let d_o = gpu.alloc::<f32>(NH * T * HD).expect("alloc out");
    d_q.copy_from_host(&s.q).expect("h2d q");
    d_k.copy_from_host(&kw).expect("h2d k");
    d_v.copy_from_host(&vw).expect("h2d v");
    let (ski, nh, nkv, hd, t) = (sk as i32, NH as i32, NKV as i32, HD as i32, T as i32);
    let run = || unsafe {
        assert_eq!(elementwise::laiath_repeat_kv_bf16(d_k.as_ptr(), d_ke.as_mut_ptr(), nkv, nh, ski, hd, ski * hd), 0);
        assert_eq!(elementwise::laiath_repeat_kv_bf16(d_v.as_ptr(), d_ve.as_mut_ptr(), nkv, nh, ski, hd, ski * hd), 0);
        assert_eq!(attention::laiath_gqa_attention_noncausal_ct(
            d_q.as_ptr(), d_ke.as_ptr(), d_ve.as_ptr(), d_o.as_mut_ptr(), t, ski, nh, nkv, hd, scale, t), 0);
    };
    run();
    gpu.sync();
    let mut out = vec![0f32; NH * T * HD];
    d_o.copy_to_host(&mut out).expect("d2h out");
    const REPS: usize = 5;
    let t0 = std::time::Instant::now();
    for _ in 0..REPS {
        run();
    }
    gpu.sync();
    (out, t0.elapsed().as_secs_f64() * 1e3 / REPS as f64)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_draft_attn_parity() {
    use ke::*;
    use laiath_kernels::attention;

    if !gpu_enabled() {
        println!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: GPU init failed: {e:?}");
            return;
        }
    };
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (HD as f32).sqrt();

    // (ctx_len, cache_base): ragged, one > 8192 window with a rebased cache
    // (win_start 809, cache_base 700); then a 2-session batch at the window
    // edge (ctx 8192: win_start 1) next to a 16-row ctx (exact tile).
    let batches: [&[(usize, usize)]; 2] = [&[(40, 0), (300, 0), (2100, 0), (9000, 700)], &[(8192, 1), (16, 0)]];
    let mut all_ok = true;

    for (bi, spec) in batches.iter().enumerate() {
        let sess: Vec<Sess> = spec
            .iter()
            .enumerate()
            .map(|(i, &(c, b))| Sess::new(c, b, 0xE5_0000 + (bi as u64) * 100 + i as u64 * 10 + c as u64))
            .collect();
        let devs: Vec<KeDev> = sess
            .iter()
            .map(|s| {
                let k = gpu.alloc::<u16>(s.k_cache.len()).expect("alloc k cache");
                let v = gpu.alloc::<u16>(s.v_cache.len()).expect("alloc v cache");
                k.copy_from_host(&s.k_cache).expect("h2d k cache");
                v.copy_from_host(&s.v_cache).expect("h2d v cache");
                KeDev { k, v }
            })
            .collect();
        let n = sess.len();
        let refs: Vec<&Sess> = sess.iter().collect();
        let drefs: Vec<&KeDev> = devs.iter().collect();

        // Batched call.
        let (rc, out_b) = ke_run(&gpu, &refs, &drefs, scale);
        assert_eq!(rc, 0, "batched n={n} rc={rc}");
        let nan_b = out_b.iter().filter(|x| !x.is_finite()).count();

        // Timing of the batched call (one layer, warm; includes the test's
        // own uploads, so it is an upper bound).
        let t_b = {
            const REPS: usize = 5;
            let t0 = std::time::Instant::now();
            for _ in 0..REPS {
                let _ = ke_run(&gpu, &refs, &drefs, scale);
            }
            t0.elapsed().as_secs_f64() * 1e3 / REPS as f64
        };

        let mut bitexact = 0usize;
        let mut s2_ms = 0f64;
        let ctxs: Vec<String> = sess.iter().map(|s| s.ctx_len.to_string()).collect();
        for (si, s) in sess.iter().enumerate() {
            let got = unpool(&out_b, n, si);

            // P1: solo n=1 call, bit-exact to the batched slice.
            let (rc1, solo) = ke_run(&gpu, &[s], &[&devs[si]], scale);
            assert_eq!(rc1, 0, "solo rc={rc1}");
            let diff_bits = solo.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            if diff_bits == 0 {
                bitexact += 1;
            }

            // P2: vs the S2 KA chain.
            let (s2, ms) = ke_s2_chain(&gpu, s, scale);
            s2_ms += ms;
            let mut max_abs = 0f32;
            let mut peak = 0f32;
            for (a, b) in solo.iter().zip(&s2) {
                max_abs = max_abs.max((a - b).abs());
                peak = peak.max(b.abs());
            }
            let rel = max_abs / peak.max(1e-12);
            let cs = cossim(&solo, &s2);
            let p2 = max_abs <= TOL_ABS && rel <= TOL_REL && cs >= COSSIM_GATE && solo.iter().all(|x| x.is_finite());

            // P3: f64 reference on rows 0/7/15, every head, + mask engagement.
            let sk = s.seq_k();
            let kw = s.window(&s.k_cache, &s.k_blk);
            let vw = s.window(&s.v_cache, &s.v_blk);
            let mut err3 = 0f32;
            let mut peak3 = 0f32;
            let mut gap = f32::INFINITY;
            for &row in ROWS {
                for h in 0..NH {
                    let r = ref_row(&s.q, &kw, &vw, sk, h, row, s.ctx_rows() + row + 1, scale as f64);
                    let base = (h * T + row) * HD;
                    for d in 0..HD {
                        err3 = err3.max((solo[base + d] - r[d] as f32).abs());
                        peak3 = peak3.max((r[d] as f32).abs());
                    }
                    if row == 0 {
                        let ru = ref_row(&s.q, &kw, &vw, sk, h, 0, sk, scale as f64);
                        let g = (0..HD).map(|d| (solo[base + d] - ru[d] as f32).abs()).fold(0f32, f32::max);
                        gap = gap.min(g);
                    }
                }
            }
            let rel3 = err3 / peak3.max(1e-12);
            let p3 = err3 < TOL_ABS && rel3 < TOL_REL && gap > 10.0 * err3 && gap > 1e-3;

            println!(
                "KE_SESSION n={n} s={si} ctx={} win_start={} cache_base={} seq_k={sk} bitexact={} \
                 s2_max_abs={max_abs:.3e} s2_rel={rel:.3e} s2_cossim={cs:.6} ref_max_abs={err3:.3e} \
                 ref_rel={rel3:.3e} row0_gap_vs_unmasked={gap:.3e} p2={} p3={}",
                s.ctx_len, s.win_start, s.cache_base, (diff_bits == 0) as u8, p2 as u8, p3 as u8,
            );
            all_ok &= diff_bits == 0 && p2 && p3;
        }
        println!(
            "KE_ATTN n={n} sessions_bitexact={bitexact} ctx={} nonfinite={nan_b} \
             batched_ms={t_b:.3} s2_chain_sum_ms={s2_ms:.3}",
            ctxs.join(","),
        );
        all_ok &= bitexact == n && nan_b == 0;
    }

    // P4: unsupported shape / invalid scalar input -> 1, nothing launched.
    let d_dummy = gpu.alloc::<u16>(NH * T * HD).expect("alloc dummy");
    let d_o = gpu.alloc::<f32>(NH * T * HD).expect("alloc o");
    let d_p = gpu.alloc::<u64>(1).expect("alloc p");
    let call = |seq_q: i32, hd: i32, ctx: i32, ws: i32, cb: i32| unsafe {
        attention::laiath_esimd_dspine_attn_nsess_lgrf(
            d_dummy.as_ptr(), d_o.as_mut_ptr(), d_dummy.as_ptr(), d_dummy.as_ptr(),
            1, seq_q, NH as i32, NKV as i32, hd, scale,
            d_p.as_ptr() as *const *const u16, d_p.as_ptr() as *const *const u16,
            std::ptr::null(), ctx, ws, cb, (64 * HD) as i32,
        )
    };
    let rc_seq = call(8, HD as i32, 10, 0, 0);
    let rc_hd = call(T as i32, 256, 10, 0, 0);
    let rc_base = call(T as i32, HD as i32, 10, 0, 3);
    let rc_win = call(T as i32, HD as i32, 10, 11, 0);
    println!("KE_INVALID seq_q8={rc_seq} hd256={rc_hd} base_gt_win={rc_base} win_gt_ctx={rc_win}");
    assert!(rc_seq == 1 && rc_hd == 1 && rc_base == 1 && rc_win == 1, "invalid inputs must return 1");

    println!("KE_ATTN_DONE pass={}", all_ok as u8);
    assert!(all_ok, "KE parity failed (see KE_SESSION / KE_ATTN lines)");
}

// ---------------------------------------------------------------------------
// WP1 — step-level tests of `dspine_draft_step_batched` (plan C-BDRAFT, V04).
// Sessions get synthetic (seeded) target taps ingested into their own draft ctx
// cache, so the draft step runs with no target forward. Reference for
// `sessions_equal`: each session's own `dspine_draft_step_batched` call at n=1
// (plan C-KE "V04 reference"), exact token equality. The S2 `dspine_draft_step`
// is reported (CB_DRAFT_S2_REPORT), never asserted (d-s3q-v04-solo-ref).
// ---------------------------------------------------------------------------
mod step {
    use std::collections::BTreeMap;
    use std::io::{Read, Seek, SeekFrom};

    use laiath_core::model::drafts::dflash::DFlashCtxCache;
    use laiath_core::model::drafts::dspine::{dspine_ingest_ctx, DSpineRoundScratch};
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::weights_dspine::DSpineWeights;
    use laiath_core::spec_decode::dspine::{
        dspine_draft_step, dspine_draft_step_batched, DSpinePhase, DSpineRoundCtx, DSpineScratch,
        DSpineSlotState, DSpineTables,
    };
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    /// Ctx lengths of the V04 matrix: ragged, one window > 8192.
    pub const CTXS: [usize; 4] = [40, 300, 2100, 9000];
    /// Ctx-ingest slab rows of a session's round scratch.
    pub const CHUNK_T: usize = 512;
    pub const WIDTH: usize = 16;
    /// FIX14 RT-228: sessions of the n = 9 leg (rows 9 x 15 = 135, above the 120-row head chunk).
    pub const N_WIDE: usize = 9;
    /// Ctx lengths of sessions 4..9 (cycling 40 / 300 / 2100 / 40 / 300; distinct prompt index i).
    pub const WIDE_EXTRA_CTXS: [usize; 5] = [40, 300, 2100, 40, 300];

    /// `CB_DRAFT_FIT` line printed before the 9-slot scratch alloc, so an alloc Err fails with it above.
    pub fn fit_line(env: &Env) -> String {
        let line = format!(
            "CB_DRAFT_FIT n={N_WIDE} rows={} global={} used={}",
            N_WIDE * 15,
            env.gpu.global_mem_size(),
            laiath_kernels::vram_tracker::snapshot().0,
        );
        println!("{line}");
        line
    }

    pub struct Env {
        pub gpu: GpuDevice,
        pub weights: ModelWeights,
        pub dw: DSpineWeights,
        pub tables: DSpineTables,
    }

    /// Loads target + draft; `None` (with a printed `SKIP:`) when the test is not enabled.
    pub fn env() -> Option<Env> {
        if !super::gpu_enabled() {
            eprintln!("SKIP: LAIATH_TEST_GPU != 1");
            return None;
        }
        let (Some(dpath), Some(tpath)) = (
            super::kf::env_path("LAIATH_TEST_DSPINE_GGUF"),
            super::kf::env_path("LAIATH_TEST_QWEN_GGUF"),
        ) else {
            eprintln!("SKIP: LAIATH_TEST_DSPINE_GGUF / LAIATH_TEST_QWEN_GGUF unset or missing");
            return None;
        };
        let gpu = GpuDevice::init().expect("GPU init");
        let gguf = GgufFile::open(&tpath).expect("open target gguf");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
        // K-quant SOA shadows (the Q6_K head the draft step reads), as the engine init does.
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let dw = DSpineWeights::load(&dpath, weights.vocab_size, &gpu).expect("DSpineWeights::load");
        let tables = DSpineTables::build(&dw, &weights, &gpu).expect("DSpineTables::build");
        Some(Env { gpu, weights, dw, tables })
    }

    /// One session's draft-side state: taps buffer, ctx cache, round scratch, slot.
    pub struct Sess {
        pub thc: DeviceBuffer<u16>,
        pub ctx: DFlashCtxCache,
        pub round: DSpineRoundScratch,
        pub slot: DSpineSlotState,
        pub ctx_len: usize,
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 33
    }

    /// Taps buffer with seeded pseudo-random bf16 values (magnitude < 0.5), `rows` rows.
    pub fn synth_thc(env: &Env, seed: u64, rows: usize) -> DeviceBuffer<u16> {
        let n_extract = env.dw.config.target_layer_ids.len();
        let elems = rows * n_extract * env.weights.hidden_size;
        let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD5A6_1266_F0C9_392C;
        let host: Vec<u16> = (0..elems)
            .map(|_| {
                let v = (lcg(&mut st) % 2000) as f32 / 2000.0 - 0.5;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let buf = env.gpu.alloc::<u16>(elems).expect("alloc thc");
        buf.copy_from_host(&host).expect("thc h2d");
        buf
    }

    /// Fresh draft ctx cache + round scratch with `thc` ingested up to exactly `ctx_len` rows.
    pub fn ingested(env: &Env, thc: &DeviceBuffer<u16>, ctx_len: usize) -> (DFlashCtxCache, DSpineRoundScratch) {
        let (mut ctx, mut round) =
            DSpineRoundScratch::alloc(&env.dw, ctx_len + 64, CHUNK_T, &env.gpu).expect("DSpineRoundScratch::alloc");
        ctx.invalidate_ctx_cache();
        let mut done = 0usize;
        while done < ctx_len {
            let upto = (done + CHUNK_T).min(ctx_len);
            dspine_ingest_ctx(&env.dw, thc, upto, &mut ctx, &mut round).expect("dspine_ingest_ctx");
            done = upto;
        }
        assert_eq!(ctx.valid_ctx_len(), ctx_len);
        (ctx, round)
    }

    pub fn slot_for(ctx_len: usize, seed: u64) -> DSpineSlotState {
        let mut st = seed ^ 0xA5A5_5A5A;
        let ids: Vec<u32> = (0..=ctx_len).map(|_| 1000 + (lcg(&mut st) % 100_000) as u32).collect();
        DSpineSlotState::new(ids, ctx_len, 1000, Vec::new(), false, 0)
    }

    pub fn session(env: &Env, idx: usize, ctx_len: usize) -> Sess {
        let thc = synth_thc(env, 7 + idx as u64, CHUNK_T + 16);
        let (ctx, round) = ingested(env, &thc, ctx_len);
        Sess { thc, ctx, round, slot: slot_for(ctx_len, 31 + idx as u64), ctx_len }
    }

    /// One `dspine_draft_step_batched` call over `idxs` of `sessions`; returns each session's
    /// 15 chosen ids and resets the slots to `ReadyToDraft` (the ctx caches are untouched).
    pub fn batched_chosen(
        env: &Env,
        rctx: &DSpineRoundCtx,
        scratch: &mut DSpineScratch,
        sessions: &mut [Sess],
        idxs: &[usize],
    ) -> Vec<Vec<u32>> {
        let mut thcs: Vec<&DeviceBuffer<u16>> = Vec::new();
        let mut ctxs: Vec<&mut DFlashCtxCache> = Vec::new();
        let mut rounds: Vec<&mut DSpineRoundScratch> = Vec::new();
        let mut slots: Vec<&mut DSpineSlotState> = Vec::new();
        for (i, s) in sessions.iter_mut().enumerate() {
            if !idxs.contains(&i) {
                continue;
            }
            let Sess { thc, ctx, round, slot, .. } = s;
            thcs.push(&*thc);
            ctxs.push(ctx);
            rounds.push(round);
            slots.push(slot);
        }
        dspine_draft_step_batched(&env.weights, rctx, &thcs, scratch, &mut ctxs, &mut rounds, &env.gpu, &mut slots)
            .expect("dspine_draft_step_batched");
        let out: Vec<Vec<u32>> = slots.iter().map(|s| s.chosen.clone()).collect();
        for s in slots.iter_mut() {
            assert_eq!(s.phase, DSpinePhase::ReadyToVerify);
            s.phase = DSpinePhase::ReadyToDraft;
        }
        out
    }

    /// S2 `dspine_draft_step` for one session on a fresh ctx/round scratch (same synthetic taps):
    /// its chosen ids and, per position, the top1 - top2 logit gap of its top-16 values.
    pub fn s2_chosen(env: &Env, rctx: &DSpineRoundCtx, scratch: &DSpineScratch, s: &Sess) -> (Vec<u32>, Vec<f32>) {
        let (mut ctx, mut round) = ingested(env, &s.thc, s.ctx_len);
        let mut slot = slot_for(s.ctx_len, 0);
        slot.output_ids = s.slot.output_ids.clone();
        dspine_draft_step(&env.weights, rctx, &s.thc, scratch, &mut ctx, &mut round, &env.gpu, &mut slot)
            .expect("dspine_draft_step (S2)");
        let vals = scratch.read_topk_val(15).expect("read_topk_val");
        let gaps = (0..15)
            .map(|j| {
                let row = &vals[j * 16..(j + 1) * 16];
                let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for &v in row {
                    if v > a {
                        b = a;
                        a = v;
                    } else if v > b {
                        b = v;
                    }
                }
                a - b
            })
            .collect();
        (slot.chosen.clone(), gaps)
    }

    // --- trace reading (launch count) ---

    pub fn trace_path() -> String {
        assert!(
            laiath_kernels::trace::enabled(),
            "cb_draft_launch_count_constant needs LAIATH_TRACE_KERNELS=1 (and LAIATH_TRACE_FILE)"
        );
        std::env::var("LAIATH_TRACE_FILE").unwrap_or_else(|_| "kernel-trace.jsonl".to_string())
    }

    pub fn trace_offset(path: &str) -> u64 {
        laiath_kernels::trace::flush();
        std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
    }

    fn json_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
        let pat = format!("\"{key}\":\"");
        let i = line.find(&pat)? + pat.len();
        let j = line[i..].find('"')? + i;
        Some(&line[i..j])
    }

    /// Kernel event counts by name recorded under forward tag `tag` since byte offset `from`
    /// (runtime events `laiath_gpu_*` are not kernel launches, except `laiath_gpu_memcpy*` and
    /// `laiath_gpu_copy*`, which are kept so the caller can classify them as copies).
    pub fn events_since(path: &str, from: u64, tag: &str) -> BTreeMap<String, usize> {
        laiath_kernels::trace::flush();
        let mut out = BTreeMap::new();
        let Ok(mut f) = std::fs::File::open(path) else { return out };
        if f.seek(SeekFrom::Start(from)).is_err() {
            return out;
        }
        let mut buf = String::new();
        let _ = f.read_to_string(&mut buf);
        for line in buf.lines() {
            if !line.contains("\"ph\":\"X\"") {
                continue;
            }
            let (Some(name), Some(fwd)) = (json_field(line, "name"), json_field(line, "fwd")) else { continue };
            let is_copy = name.starts_with("laiath_gpu_memcpy") || name.starts_with("laiath_gpu_copy");
            if fwd != tag || (name.starts_with("laiath_gpu_") && !is_copy) {
                continue;
            }
            *out.entry(name.to_string()).or_insert(0) += 1;
        }
        out
    }
}

/// V04 step test: the batched draft step's 15 chosen tokens of every session equal the tokens
/// of the same session's `dspine_draft_step_batched` call at n=1 (exact, no tolerance, no
/// skip), for n = 4 (ctx 40, 300, 2100, 9000: ragged, one window > 8192) and n = 2 (300,
/// 9000). Before the assertion, per session alone, the S2 `dspine_draft_step` on the same
/// taps/anchor is compared with the n=1 batched tokens and reported (non-gating,
/// d-s3q-v04-solo-ref): `CB_DRAFT_S2_REPORT n=1 ctx=<c> match=<k>/15 gaps=<g1,..|none>`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_draft_step_equals_solo() {
    use laiath_core::spec_decode::dspine::{DSpineRoundCtx, DSpineScratch};
    use step::*;
    let Some(env) = env() else { return };
    let rctx = DSpineRoundCtx::new(&env.dw, &env.tables, &env.weights, 0, WIDTH).expect("DSpineRoundCtx::new");
    let fit = fit_line(&env);
    let mut scratch = DSpineScratch::alloc(&rctx, &env.weights, N_WIDE, &env.gpu)
        .unwrap_or_else(|e| panic!("{fit}
DSpineScratch::alloc: {e:#}"));
    let mut sessions: Vec<Sess> = CTXS.iter().enumerate().map(|(i, &c)| session(&env, i, c)).collect();
    for (k, &c) in WIDE_EXTRA_CTXS.iter().enumerate() {
        sessions.push(session(&env, CTXS.len() + k, c));
    }
    assert_eq!(sessions.len(), N_WIDE);

    // Reference: each session alone through the batched entry (n = 1).
    let solo: Vec<Vec<u32>> = (0..sessions.len())
        .map(|s| batched_chosen(&env, &rctx, &mut scratch, &mut sessions, &[s]).remove(0))
        .collect();

    // Non-gating S2 step report, printed before any assertion.
    for (s, sess) in sessions.iter().enumerate().take(CTXS.len()) {
        let (s2, gaps) = s2_chosen(&env, &rctx, &scratch, sess);
        let matched = s2.iter().zip(&solo[s]).filter(|(a, b)| a == b).count();
        let gap_list: Vec<String> = s2
            .iter()
            .zip(&solo[s])
            .zip(&gaps)
            .filter(|((a, b), _)| a != b)
            .map(|(_, g)| format!("{g:.4}"))
            .collect();
        println!(
            "CB_DRAFT_S2_REPORT n=1 ctx={} match={matched}/15 gaps={}",
            sess.ctx_len,
            if gap_list.is_empty() { "none".to_string() } else { gap_list.join(",") }
        );
    }

    // Batched n = 4 and n = 2 vs the n = 1 reference.
    let mut all_ok = true;
    for idxs in [vec![0usize, 1, 2, 3], vec![1usize, 3], (0..N_WIDE).collect::<Vec<usize>>()] {
        let batched = batched_chosen(&env, &rctx, &mut scratch, &mut sessions, &idxs);
        let equal = idxs.iter().zip(&batched).filter(|&(&s, b)| *b == solo[s]).count();
        let ctxs: Vec<String> = idxs.iter().map(|&s| sessions[s].ctx_len.to_string()).collect();
        println!("CB_DRAFT n={} sessions_equal={equal} ctx={}", idxs.len(), ctxs.join(","));
        for (&s, b) in idxs.iter().zip(&batched) {
            if *b != solo[s] {
                println!("CB_DRAFT_DIFF n={} session={s} ctx={} batched={b:?} solo={:?}", idxs.len(), sessions[s].ctx_len, solo[s]);
            }
        }
        all_ok &= equal == idxs.len();
        if idxs.len() == N_WIDE {
            assert_eq!(equal, N_WIDE, "CB_DRAFT n=9 sessions_equal != 9");
        }
    }
    assert!(all_ok, "batched draft step tokens differ from the n=1 per-session reference (see CB_DRAFT lines)");
}

/// V04 step test: the kernel-launch count of one batched draft step is the same for n = 1, 2, 4
/// (`CB_DRAFT_LAUNCH_CONST ns=1,2,4 distinct=1`). Every event name of the measured call is
/// classified into three classes:
/// - `gather`: starts with `laiath_dequant_gather_row`. The target embed gather takes one token
///   id, so there is one per session (anchor embed); printed as `anchor_gather=<g>`, asserted `g == n`.
/// - `copy`: starts with `laiath_gpu_memcpy` or `laiath_gpu_copy`. The head input compaction
///   issues one `laiath_gpu_memcpy_d2d_async` per session (`spec_decode/dspine.rs` batched step),
///   so the copy count is affine in n: `c(n) = fixed + n * per`, asserted `per == 1`, `fixed >= 0`.
/// - `kernel`: every other name (forward, head GEMV, top-k, refine); its count is asserted constant
///   (distinct == 1 over n = 1, 2, 4).
/// Sessions are pre-ingested, so the per-session `ingest_ctx_view` of `dspine_forward_batched`
/// issues no event (`ingest_ctx_rows` returns before any launch when `ctx_len <= valid`, and the
/// rebase arm is false at an unchanged ctx_len). The constancy claim holds for n <= 8 (rows chunk
/// at `ROW_INVARIANT_MAX_M = 128`, the head at 120 rows); this test covers n in {1, 2, 4}.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_draft_launch_count_constant() {
    use laiath_core::spec_decode::dspine::{DSpineRoundCtx, DSpineScratch};
    use step::*;
    let Some(env) = env() else { return };
    let path = trace_path();
    let rctx = DSpineRoundCtx::new(&env.dw, &env.tables, &env.weights, 0, WIDTH).expect("DSpineRoundCtx::new");
    let fit = fit_line(&env);
    let mut scratch = DSpineScratch::alloc(&rctx, &env.weights, N_WIDE, &env.gpu)
        .unwrap_or_else(|e| panic!("{fit}
DSpineScratch::alloc: {e:#}"));
    let ctxs = [40usize, 300, 2100, 300, 40, 300, 2100, 300, 40];
    let mut sessions: Vec<Sess> = ctxs.iter().enumerate().map(|(i, &c)| session(&env, i, c)).collect();

    let mut totals: Vec<usize> = Vec::new();
    let mut copies: Vec<usize> = Vec::new();
    for idxs in [vec![0usize], vec![0, 1], vec![0, 1, 2, 3], (0..N_WIDE).collect::<Vec<usize>>()] {
        let n = idxs.len();
        // Warm-up (JIT), then the measured call under its own forward tag.
        batched_chosen(&env, &rctx, &mut scratch, &mut sessions, &idxs);
        let tag = format!("dspine_draft_step_batched|b={n}");
        let from = trace_offset(&path);
        {
            let _scope = laiath_kernels::trace::FwdScope::new(&tag);
            batched_chosen(&env, &rctx, &mut scratch, &mut sessions, &idxs);
        }
        let events = events_since(&path, from, &tag);
        let gather: usize = events.iter().filter(|(k, _)| k.starts_with("laiath_dequant_gather_row")).map(|(_, v)| *v).sum();
        let copy: usize = events
            .iter()
            .filter(|(k, _)| k.starts_with("laiath_gpu_memcpy") || k.starts_with("laiath_gpu_copy"))
            .map(|(_, v)| *v)
            .sum();
        let total: usize = events.values().sum::<usize>() - gather - copy;
        println!("CB_DRAFT_LAUNCH n={n} kernels={total} anchor_gather={gather} copies={copy}");
        println!("CB_DRAFT_LAUNCH_NAMES n={n} {events:?}");
        assert_eq!(gather, n, "one anchor embed gather per session");
        totals.push(total);
        copies.push(copy);
    }
    let mut distinct = totals.clone();
    distinct.sort_unstable();
    distinct.dedup();
    println!("CB_DRAFT_LAUNCH_CONST ns=1,2,4,9 distinct={}", distinct.len());
    // Copies: c(n) = fixed + n * per (signed arithmetic: a decreasing count must print, not wrap).
    let (c1, c2, c4) = (copies[0] as i64, copies[1] as i64, copies[2] as i64);
    let per = c2 - c1;
    let fixed = c1 - per;
    let affine = c4 == fixed + 4 * per;
    let c9 = copies[3] as i64;
    println!("CB_DRAFT_COPIES ns=1,2,4 per_session={per} fixed={fixed} affine={}", affine as u8);
    assert!(totals[0] > 0, "no kernel events recorded (is LAIATH_TRACE_FILE the file the engine writes?)");
    assert_eq!(distinct.len(), 1, "draft step kernel launch count depends on n: {totals:?}");
    assert!(affine, "draft step copy count is not affine in n: {copies:?}");
    assert_eq!(per, 1, "exactly one head-input compaction copy per session: {copies:?}");
    assert!(fixed >= 0, "negative fixed copy count: {copies:?}");
    assert_eq!(c9, fixed + 9 * per, "draft step copy count at n = 9 is not fixed + 9 * per: {copies:?}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
