// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! r6 HEAD fixtures (WP-R6-E0 / E0d, RT-83, C-R6-2): seeded input generators, product-entry runners, fixture IO, sha256
//! manifest and the write-once capture rule. Included via `#[path = "fixtures/r6_base/r6_reader.rs"] mod r6;` by
//! `r5_base_fixture_capture.rs` (capture + verify) and by every later r6 WP ULT that compares against the HEAD bytes.
//!
//! Fixtures live next to this file (`tests/fixtures/r6_base/`), captured at HEAD f959fd58b624 BEFORE any r6 kernel edit:
//!   q4k_{6144x2048,2048x2048,2048x6144,256x2048}.f32   `laiath_dequant_matvec_q4_k_soa_aosparity` (product m=1 entry), seeded SoA weights
//!   qkv_seg.f32                                         `..._m1_seg` Q 2048 + K 256 + V 256 outputs concatenated (one launch)
//!   rope_kvw_{q,k}.f32 rope_kvw_{kpool,vpool}.u16       `laiath_rope_neox` Q(16 heads) / K(2) then `laiath_kv_write_pos_bf16_paged_m` K, V at pos 1139
//!   add_2048.f32 rms_2048.f32                           `laiath_esimd_add` / `laiath_esimd_rms_norm_mt`
//!   swiglu_6144.f32                                     `laiath_esimd_swiglu`
//!   q6k_down_2048x6144.f32                              `laiath_esimd_dequant_matvec_q6_k_soa_aosparity` (seeded weights AND seeded 6144-wide input: no
//!                                                       real swiglu activation dump exists for llama decode)
//!   real_hidden_step<NNN>.f32 / lm_head_real_step<NNN>.f32   REAL product decode hidden (post final norm, 2048 f32) and the lm_head fallback output on it.
//!                                                       Captured only when `R6_REAL_HIDDEN_DIR` names a dir of `hidden_step<k>.f32` dumps.
//! Capture rule (C-R6-2): files are written ONLY under env `R6_CAPTURE=1` (no WP ULT sets it), never overwritten, and only from two
//! bit-identical runs. `MANIFEST.sha256` lists `<sha256> <bytes> <file>`; `verify_manifest` reads the manifest from `git show HEAD:` when
//! it is committed there (else the working tree, printed `MANIFEST_SOURCE=working-tree`), and every fixture's sha256 must equal it.

#![allow(dead_code)]

use laiath_kernels::dequant;
use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;
use std::path::PathBuf;

#[path = "../r5_base_reader.rs"]
pub mod r5;

pub const HEAD_SHA: &str = "f959fd58b6248dfa2baab085b060d7de3059cb9d";
pub const HIDDEN: usize = 2048;
pub const INTER: usize = 6144;
pub const VOCAB: usize = 130560;
pub const KV_STRIDE: usize = 256;
pub const ROPE_POS: usize = 1139; // attend 1140
pub const ROPE_ATTEND: usize = 1140;
pub const EPS: f32 = 1e-6;
pub const Q4K_FIXTURE_SHAPES: [(usize, usize); 4] = [(6144, 2048), (2048, 2048), (2048, 6144), (256, 2048)];
pub const REAL_STEPS_LM: [usize; 5] = [0, 64, 128, 176, 255];
pub const MANIFEST: &str = "MANIFEST.sha256";

// ---------------------------------------------------------------- sha256 (no crate in the kernels dev-deps)

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v[7] = v[6];
            v[6] = v[5];
            v[5] = v[4];
            v[4] = v[3].wrapping_add(t1);
            v[3] = v[2];
            v[2] = v[1];
            v[1] = v[0];
            v[0] = t1.wrapping_add(t2);
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

// ---------------------------------------------------------------- fixture files

pub fn fixture_dir() -> PathBuf {
    laiath_test_meta::manifest_dir!().join("tests").join("fixtures").join("r6_base")
}

pub fn capture_enabled() -> bool {
    std::env::var("R6_CAPTURE").map(|v| v == "1").unwrap_or(false)
}

pub fn read_bytes(file: &str) -> Option<Vec<u8>> {
    std::fs::read(fixture_dir().join(file)).ok()
}

/// Write-once: refuses without `R6_CAPTURE=1`, and never overwrites an existing file.
pub fn write_once(file: &str, bytes: &[u8]) {
    assert!(capture_enabled(), "FIXTURE_PROTECTED: {file} write refused, R6_CAPTURE=1 is not set");
    let p = fixture_dir().join(file);
    assert!(!p.exists(), "FIXTURE_PROTECTED: {file} exists; fixtures are write-once");
    std::fs::write(p, bytes).expect("write fixture");
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Number of differing `width`-byte words (4 = f32 words, 2 = u16 words) between two byte slices of equal length.
pub fn n_bitdiff(a: &[u8], b: &[u8], width: usize) -> usize {
    assert_eq!(a.len(), b.len(), "bitdiff length mismatch {} vs {}", a.len(), b.len());
    a.chunks(width).zip(b.chunks(width)).filter(|(x, y)| x != y).count()
}

/// Compare `got` with fixture `file`; prints `FIXTURE_EQ <case> n_bitdiff=<n>` and returns n.
pub fn fixture_eq(case: &str, file: &str, got: &[u8], width: usize) -> usize {
    let want = read_bytes(file).unwrap_or_else(|| panic!("FIXTURE_MISSING {file} (capture with R6_CAPTURE=1 at HEAD first)"));
    let n = n_bitdiff(&want, got, width);
    println!("FIXTURE_EQ {case} n_bitdiff={n}");
    n
}

// ---------------------------------------------------------------- manifest

fn git_show(rel: &str) -> Option<Vec<u8>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(laiath_test_meta::manifest_dir!())
        .arg("show")
        .arg(format!("HEAD:./tests/fixtures/r6_base/{rel}"))
        .output()
        .ok()?;
    if out.status.success() { Some(out.stdout) } else { None }
}

pub fn manifest_text(files: &[(String, Vec<u8>)]) -> String {
    let mut s = format!("# r6_base fixtures captured at HEAD {HEAD_SHA}\n");
    let mut v: Vec<&(String, Vec<u8>)> = files.iter().collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    for (f, b) in v {
        s += &format!("{} {} {}\n", sha256_hex(b), b.len(), f);
    }
    s
}

pub fn list_fixture_files() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(fixture_dir())
        .map(|d| d.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).collect())
        .unwrap_or_default();
    v.retain(|f| f.ends_with(".f32") || f.ends_with(".u16"));
    v.sort();
    v
}

pub fn parse_manifest(text: &str) -> Vec<(String, usize, String)> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let p: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(p.len(), 3, "bad manifest line {l:?}");
            (p[0].to_string(), p[1].parse().expect("manifest bytes"), p[2].to_string())
        })
        .collect()
}

/// Verifies every manifest entry against the on-disk fixture, and (when committed) the manifest and each fixture against
/// `git show HEAD:`. Returns the number of problems (0 = clean). Prints `MANIFEST_SOURCE=` and `MANIFEST_VERIFY ...`.
pub fn verify_manifest(manifest_override: Option<&str>) -> usize {
    let wt = std::fs::read_to_string(fixture_dir().join(MANIFEST)).ok();
    let git = git_show(MANIFEST).map(|b| String::from_utf8_lossy(&b).to_string());
    let (text, source) = match (manifest_override, &git, &wt) {
        (Some(t), _, _) => (t.to_string(), "override"),
        (None, Some(g), _) => (g.clone(), "git-HEAD"),
        (None, None, Some(w)) => (w.clone(), "working-tree"),
        _ => panic!("MANIFEST_MISSING: neither git HEAD nor the working tree has {MANIFEST}"),
    };
    println!("MANIFEST_SOURCE={source}{}", if source == "working-tree" { " (manifest not committed at HEAD yet: WP start state)" } else { "" });
    let mut bad = 0;
    if manifest_override.is_none() {
        if let (Some(g), Some(w)) = (&git, &wt) {
            if g != w {
                println!("MANIFEST_VERIFY FAIL working-tree manifest differs from git HEAD");
                bad += 1;
            }
        }
    }
    let entries = parse_manifest(&text);
    assert!(!entries.is_empty(), "empty manifest");
    for (sha, len, file) in &entries {
        let disk = read_bytes(file);
        let ok_disk = disk.as_ref().map(|b| b.len() == *len && sha256_hex(b) == *sha).unwrap_or(false);
        let ok_git = match git_show(file) {
            Some(g) => sha256_hex(&g) == *sha,
            None => true, // not committed yet
        };
        if !ok_disk || !ok_git {
            println!("MANIFEST_VERIFY FAIL {file} disk_ok={ok_disk} git_ok={ok_git}");
            bad += 1;
        }
    }
    if manifest_override.is_none() {
        for f in list_fixture_files() {
            if !entries.iter().any(|e| e.2 == f) {
                println!("MANIFEST_VERIFY FAIL {f} is on disk but not in the manifest");
                bad += 1;
            }
        }
    }
    println!("MANIFEST_VERIFY entries={} problems={bad}", entries.len());
    bad
}

// ---------------------------------------------------------------- seeded generators (shared with the r5 Lcg through r5 inputs)

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn signed(&mut self) -> f32 {
        2.0 * self.unit() - 1.0
    }
}

pub fn seeded(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut r = Lcg(0x6AB5_0000 ^ seed);
    (0..n).map(|_| r.signed() * scale).collect()
}

// ---------------------------------------------------------------- cases: each returns the bytes of one fixture run

pub fn run_q4k_case(gpu: &GpuDevice, nr: usize, nc: usize) -> Vec<u8> {
    f32_bytes(&r5::run_q4k(gpu, &r5::q4k_inputs(nr, nc)))
}

pub fn run_q6k_down(gpu: &GpuDevice) -> Vec<u8> {
    let mut inp = r5::q6k_inputs(2048, 6144);
    inp.input = seeded(0xD0, 6144, 1.0);
    f32_bytes(&r5::run_q6k(gpu, &inp))
}

/// Q (2048x2048) + K (256x2048) + V (256x2048) in ONE `m1_seg` launch on the shared 2048-wide input; outputs concatenated.
pub fn run_qkv_seg(gpu: &GpuDevice) -> Vec<u8> {
    let (q, k) = (r5::q4k_inputs(2048, 2048), r5::q4k_inputs(256, 2048));
    let mut v = r5::q4k_inputs(256, 2048);
    v.qs.reverse();
    use laiath_kernels::gpu::DeviceBuffer as Db;
    struct W(Db<u16>, Db<u16>, Db<u8>, Db<u8>);
    let up = |i: &r5::Q4kInputs| {
        let plane = i.d.len();
        let w = W(
            gpu.alloc::<u16>(plane).unwrap(),
            gpu.alloc::<u16>(plane).unwrap(),
            gpu.alloc::<u8>(plane * 12).unwrap(),
            gpu.alloc::<u8>(plane * 128).unwrap(),
        );
        w.0.copy_from_host(&i.d).unwrap();
        w.1.copy_from_host(&i.dmin).unwrap();
        w.2.copy_from_host(&i.sc).unwrap();
        w.3.copy_from_host(&i.qs).unwrap();
        w
    };
    let (wq, wk, wv) = (up(&q), up(&k), up(&v));
    let x = gpu.alloc::<f32>(2048).unwrap();
    x.copy_from_host(&q.input).unwrap();
    let (oq, ok, ov) = (gpu.alloc::<f32>(2048).unwrap(), gpu.alloc::<f32>(256).unwrap(), gpu.alloc::<f32>(256).unwrap());
    let seg = |w: &W, out: *mut f32, rows: i32| dequant::LaiathQ4kSeg {
        d: w.0.as_ptr() as *const u8, dmin: w.1.as_ptr() as *const u8, sc: w.2.as_ptr(), qs: w.3.as_ptr(), out, rows,
    };
    let segs = [seg(&wq, oq.as_mut_ptr(), 2048), seg(&wk, ok.as_mut_ptr(), 256), seg(&wv, ov.as_mut_ptr(), 256)];
    let rc = unsafe { dequant::laiath_dequant_matvec_q4_k_soa_m1_seg(segs.as_ptr(), 3, x.as_ptr(), 2048) };
    gpu.sync();
    assert_eq!(rc, 0, "qkv seg rc={rc}");
    let mut out = vec![0f32; 2048 + 256 + 256];
    oq.copy_to_host(&mut out[..2048]).unwrap();
    ok.copy_to_host(&mut out[2048..2304]).unwrap();
    ov.copy_to_host(&mut out[2304..]).unwrap();
    f32_bytes(&out)
}

pub struct RopeKvw {
    pub q: Vec<u8>,
    pub k: Vec<u8>,
    pub kpool: Vec<u8>,
    pub vpool: Vec<u8>,
}

/// Product decode sequence at attend 1140: rope Q (16 heads), rope K (2 heads), paged bf16 K write then V write at position 1139
/// through the shuffled block table of `r5::sdp_inputs(1140)`; pools start zeroed so the fixture is the written bytes only.
pub fn run_rope_kvw(gpu: &GpuDevice) -> RopeKvw {
    let bt = r5::sdp_inputs(ROPE_ATTEND).block_table;
    let n_blocks = bt.len();
    let pool_len = n_blocks * r5::PAGE_SIZE * KV_STRIDE;
    let (q, k, v) = (seeded(0x51, 2048, 1.0), seeded(0x52, 256, 1.0), seeded(0x53, 256, 1.0));
    let (dq, dk, dv) = (gpu.alloc::<f32>(2048).unwrap(), gpu.alloc::<f32>(256).unwrap(), gpu.alloc::<f32>(256).unwrap());
    dq.copy_from_host(&q).unwrap();
    dk.copy_from_host(&k).unwrap();
    dv.copy_from_host(&v).unwrap();
    let pos = gpu.alloc::<i32>(1).unwrap();
    pos.copy_from_host(&[ROPE_POS as i32]).unwrap();
    let dbt = gpu.alloc::<i32>(n_blocks).unwrap();
    dbt.copy_from_host(&bt).unwrap();
    let (kp, vp) = (gpu.alloc::<u16>(pool_len).unwrap(), gpu.alloc::<u16>(pool_len).unwrap());
    kp.copy_from_host(&vec![0u16; pool_len]).unwrap();
    vp.copy_from_host(&vec![0u16; pool_len]).unwrap();
    unsafe {
        assert_eq!(elementwise::laiath_rope_neox(dq.as_ptr(), dq.as_mut_ptr(), pos.as_ptr(), 1, 16, 128, 128, 10000.0), 0);
        assert_eq!(elementwise::laiath_rope_neox(dk.as_ptr(), dk.as_mut_ptr(), pos.as_ptr(), 1, 2, 128, 128, 10000.0), 0);
        let (pg, nb) = (r5::PAGE_SIZE as i32, n_blocks as i32);
        assert_eq!(laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(kp.as_mut_ptr(), dbt.as_ptr(), 0, nb, pg, ROPE_POS as i32, KV_STRIDE as i32, 1, dk.as_ptr()), 0);
        assert_eq!(laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(vp.as_mut_ptr(), dbt.as_ptr(), 0, nb, pg, ROPE_POS as i32, KV_STRIDE as i32, 1, dv.as_ptr()), 0);
    }
    gpu.sync();
    let (mut oq, mut ok) = (vec![0f32; 2048], vec![0f32; 256]);
    dq.copy_to_host(&mut oq).unwrap();
    dk.copy_to_host(&mut ok).unwrap();
    let (mut okp, mut ovp) = (vec![0u16; pool_len], vec![0u16; pool_len]);
    kp.copy_to_host(&mut okp).unwrap();
    vp.copy_to_host(&mut ovp).unwrap();
    RopeKvw { q: f32_bytes(&oq), k: f32_bytes(&ok), kpool: u16_bytes(&okp), vpool: u16_bytes(&ovp) }
}

/// (add output, rms output): `laiath_esimd_add` of two seeded 2048 vectors, then `laiath_esimd_rms_norm_mt` of the sum.
pub fn run_add_rms(gpu: &GpuDevice) -> (Vec<u8>, Vec<u8>) {
    let (a, b, w) = (seeded(0xA1, HIDDEN, 4.0), seeded(0xA2, HIDDEN, 4.0), seeded(0xA3, HIDDEN, 0.2));
    let w: Vec<f32> = w.iter().map(|x| 1.0 + x).collect();
    let (da, db, dw) = (gpu.alloc::<f32>(HIDDEN).unwrap(), gpu.alloc::<f32>(HIDDEN).unwrap(), gpu.alloc::<f32>(HIDDEN).unwrap());
    da.copy_from_host(&a).unwrap();
    db.copy_from_host(&b).unwrap();
    dw.copy_from_host(&w).unwrap();
    let (ds, dn) = (gpu.alloc::<f32>(HIDDEN).unwrap(), gpu.alloc::<f32>(HIDDEN).unwrap());
    unsafe {
        assert_eq!(elementwise::laiath_esimd_add(da.as_ptr(), db.as_ptr(), ds.as_mut_ptr(), HIDDEN as i32), 0);
        assert_eq!(elementwise::laiath_esimd_rms_norm_mt(ds.as_ptr(), dw.as_ptr(), dn.as_mut_ptr(), 1, HIDDEN as i32, EPS), 0);
    }
    gpu.sync();
    let (mut s, mut n) = (vec![0f32; HIDDEN], vec![0f32; HIDDEN]);
    ds.copy_to_host(&mut s).unwrap();
    dn.copy_to_host(&mut n).unwrap();
    (f32_bytes(&s), f32_bytes(&n))
}

pub fn run_swiglu(gpu: &GpuDevice) -> Vec<u8> {
    let (g, u) = (seeded(0x61, INTER, 6.0), seeded(0x62, INTER, 6.0));
    let (dg, du, dd) = (gpu.alloc::<f32>(INTER).unwrap(), gpu.alloc::<f32>(INTER).unwrap(), gpu.alloc::<f32>(INTER).unwrap());
    dg.copy_from_host(&g).unwrap();
    du.copy_from_host(&u).unwrap();
    unsafe { assert_eq!(elementwise::laiath_esimd_swiglu(dg.as_ptr(), du.as_ptr(), dd.as_mut_ptr(), INTER as i32), 0) };
    gpu.sync();
    let mut o = vec![0f32; INTER];
    dd.copy_to_host(&mut o).unwrap();
    f32_bytes(&o)
}

/// lm_head fallback (`laiath_esimd_dequant_matvec_q6_k_soa_aosparity`, ungated 130560x2048 shape) on a given 2048-wide hidden,
/// seeded Q6K weights (the r5 generator). One weight upload is reused for all hiddens.
pub struct LmHead {
    d_ql: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_qh: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_sc: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_d: laiath_kernels::gpu::DeviceBuffer<u16>,
    d_in: laiath_kernels::gpu::DeviceBuffer<f32>,
    d_out: laiath_kernels::gpu::DeviceBuffer<f32>,
}

impl LmHead {
    pub fn new(gpu: &GpuDevice) -> Self {
        let inp = r5::q6k_inputs(VOCAB, HIDDEN);
        let plane = inp.d.len();
        let me = LmHead {
            d_ql: gpu.alloc::<u8>(plane * 128).unwrap(),
            d_qh: gpu.alloc::<u8>(plane * 64).unwrap(),
            d_sc: gpu.alloc::<u8>(plane * 16).unwrap(),
            d_d: gpu.alloc::<u16>(plane).unwrap(),
            d_in: gpu.alloc::<f32>(HIDDEN).unwrap(),
            d_out: gpu.alloc::<f32>(VOCAB).unwrap(),
        };
        me.d_ql.copy_from_host(&inp.ql).unwrap();
        me.d_qh.copy_from_host(&inp.qh).unwrap();
        me.d_sc.copy_from_host(&inp.sc).unwrap();
        me.d_d.copy_from_host(&inp.d).unwrap();
        me
    }

    pub fn run(&self, gpu: &GpuDevice, hidden: &[f32]) -> Vec<u8> {
        assert_eq!(hidden.len(), HIDDEN);
        self.d_in.copy_from_host(hidden).unwrap();
        let rc = unsafe {
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                self.d_ql.as_ptr(), self.d_qh.as_ptr(), self.d_sc.as_ptr(), self.d_d.as_ptr() as *const u8,
                self.d_in.as_ptr(), self.d_out.as_mut_ptr(), VOCAB as i32, HIDDEN as i32)
        };
        gpu.sync();
        assert_eq!(rc, 0, "lm_head rc={rc}");
        let mut out = vec![0f32; VOCAB];
        self.d_out.copy_to_host(&mut out).unwrap();
        f32_bytes(&out)
    }
}

// ---------------------------------------------------------------- the E0d list: (file, width, runner)

/// Every non-real-hidden fixture as (file, bytes) from ONE run.
pub fn run_all_synthetic(gpu: &GpuDevice) -> Vec<(String, usize, Vec<u8>)> {
    let mut v: Vec<(String, usize, Vec<u8>)> = Vec::new();
    for &(nr, nc) in &Q4K_FIXTURE_SHAPES {
        v.push((format!("q4k_{nr}x{nc}.f32"), 4, run_q4k_case(gpu, nr, nc)));
    }
    v.push(("qkv_seg.f32".into(), 4, run_qkv_seg(gpu)));
    let r = run_rope_kvw(gpu);
    v.push(("rope_kvw_q.f32".into(), 4, r.q));
    v.push(("rope_kvw_k.f32".into(), 4, r.k));
    v.push(("rope_kvw_kpool.u16".into(), 2, r.kpool));
    v.push(("rope_kvw_vpool.u16".into(), 2, r.vpool));
    let (a, n) = run_add_rms(gpu);
    v.push(("add_2048.f32".into(), 4, a));
    v.push(("rms_2048.f32".into(), 4, n));
    v.push(("swiglu_6144.f32".into(), 4, run_swiglu(gpu)));
    v.push(("q6k_down_2048x6144.f32".into(), 4, run_q6k_down(gpu)));
    v
}

pub fn real_hidden_dir() -> Option<PathBuf> {
    std::env::var("R6_REAL_HIDDEN_DIR").ok().filter(|s| !s.is_empty()).map(PathBuf::from)
}

/// Real-hidden fixtures: the product dumps are copied under `real_hidden_step<NNN>.f32` and the lm_head output on
/// `REAL_STEPS_LM` as `lm_head_real_step<NNN>.f32`. Returns (file, width, bytes) rows; empty when no dump dir.
pub fn run_real_hidden(gpu: &GpuDevice) -> Vec<(String, usize, Vec<u8>)> {
    let mut v = Vec::new();
    let Some(dir) = real_hidden_dir() else { return v };
    let mut lm: Option<LmHead> = None;
    for step in 0..256usize {
        let p = dir.join(format!("hidden_step{step}.f32"));
        let Ok(b) = std::fs::read(&p) else { continue };
        assert_eq!(b.len(), HIDDEN * 4, "{} is not 2048 f32", p.display());
        v.push((format!("real_hidden_step{step:03}.f32"), 4, b.clone()));
        if REAL_STEPS_LM.contains(&step) {
            let lm = lm.get_or_insert_with(|| LmHead::new(gpu));
            v.push((format!("lm_head_real_step{step:03}.f32"), 4, lm.run(gpu, &bytes_f32(&b))));
        }
    }
    v
}
