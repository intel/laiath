// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB5: the attention `_sess` entries over R rows of M sessions in one call
//! (`laiath_kernels::qwen4moe_batch_attn`).
//!
//! `batch_attn_sess_bitident`: sessions with ragged row counts n_s (1..=5) and spread positions (0, 3, 63 / 64 /
//! 125 / 255 / 511 page boundaries, 1000, 4093, 4095, 8191, 16383 at the LONG_NV boundary, 17000 on the radix
//! path), each with its own shuffled pages of one shared pool, at M in {1, 2, 4, 8, 16} (R = 5 .. 55) and M = 16
//! with n_s = 5 (R = 80):
//!  - `laiath_qwen4moe_idx_attn_mrow2_sess` (real indexer weights of FA layer 3 of `LAIATH_Q4M_GGUF`): out rows and
//!    the whole index pool equal the solo `laiath_qwen4moe_idx_attn_mrow2` called per session on that session's
//!    rows (shipped schedule at every M; every schedule at M = 16), bitwise; a second call on its own result gives
//!    the same bits and leaves every ticket at 0;
//!  - `laiath_qwen4moe_fa_verify_glue_sess`: q_out / gate / roped k and the whole K / V pools equal the solo
//!    `laiath_qwen4moe_fa_verify_glue` per session, bitwise;
//!  - the draft shape on an MTP pool (block-40 indexer weights, its own pages): catch-up rows n_s in 1..=3, then one
//!    row per session, against the draft's solo `laiath_qwen4moe_idx_attn_mrow` and the solo glue;
//!  - every call raises `laiath_kernels::submit_count()` by its fixed count (glue 1, indexer 7 at split 1 / 6 at
//!    split 0) at every M and R (DA-13); refused calls (rows 81, n_sess > rows) submit nothing;
//!  - a session whose device descriptor is inconsistent (position past its pages) writes no pool row and NaN out
//!    rows, the other sessions of the call are unaffected.
//!
//! `r2r_qwen4moe_batch_attn_sess`: M = 8, R = 40, both entries twice on outputs never cleared, bitwise equal.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_batch_attn_test -- --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use laiath_kernels::bf16w::laiath_bf16w_gemm_f32io;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::laiath_qwen4exp_idx_kwrite_pool_m;
use laiath_kernels::qwen4moe::{
    idx_attn_mrow_ld_s, idx_attn_mrow_scratch, laiath_qwen4moe_fa_verify_glue, laiath_qwen4moe_idx_attn_mrow,
    IDX_ATTN_MROW_MAX,
};
use laiath_kernels::qwen4moe_batch_attn::{
    idx_attn_mrow2_sess_ld_s, idx_attn_mrow2_sess_scratch, idx_mrow2_sess_submits,
    laiath_qwen4moe_fa_verify_glue_sess, laiath_qwen4moe_idx_attn_mrow2_sess, BATCH_ATTN_ROWS_MAX,
    BATCH_ATTN_SESS_ROWS_MAX, FA_VERIFY_GLUE_SESS_SUBMITS,
};
use laiath_kernels::qwen4moe_idx_attn_mrow2::{laiath_qwen4moe_idx_attn_mrow2, IDX_MROW2_RPT, IDX_MROW2_SPLIT};
use laiath_kernels::submit_count;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

const HIDDEN: usize = 2048;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const KVS: usize = NKV * HD;
const PAGE: usize = 64;
const TOP_G: usize = 512;
const MAX_CTX: usize = 32_768;
const IDX_ROW: usize = 256;
const QD: usize = 512;
const KD: usize = 128;
const N_ROT: i32 = 64;
const FREQ: f32 = 1.0e7;
const EPS: f32 = 1e-6;
const DT_BF16: u32 = 30;
const DT_F32: u32 = 0;
const HIST_CHUNK: usize = 4096;
const OUT_ROW: usize = NH * HD;
const QG_ROW: usize = NH * 2 * HD;
const QO_ROW: usize = NH * HD;
const GLUE_THETA: f32 = 1.0e7;
const MROPE: [i32; 3] = [11, 11, 10];
/// Rows per session of the "full" layouts (M16full, the r2r call).
const SESS_ROWS_ROOM: usize = 5;
/// Pages per session: room for pos0 + 8 rows (12-11 S2 KR-K1c: `BATCH_ATTN_SESS_ROWS_MAX` 5 -> 8).
const PAGE_ROWS_ROOM: usize = 8;

/// Trunk sessions (pos0, n_s).
const TRUNK: [(usize, usize); 16] = [
    (64, 3), (1000, 5), (4095, 2), (125, 5), (17000, 4), (0, 2), (2046, 3), (8191, 2),
    (511, 1), (3, 4), (4093, 5), (16383, 5), (700, 3), (63, 2), (9000, 5), (255, 4),
];
/// MTP (draft) sessions (pos0, catch-up rows n_s).
const MTP: [(usize, usize); 8] = [(300, 3), (2047, 1), (5000, 2), (64, 1), (9999, 3), (127, 1), (4096, 2), (70, 3)];

/// The two tests share the process-wide submit counter: one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> { (0..n).map(|_| s * self.normal()).collect() }
}

fn bf16(v: f32) -> u16 { ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16 }
fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}
fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }
fn bytes_f32(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn bytes_u16(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

fn read_tensor(gguf: &GgufFile, name: &str, dtype: u32, nbytes: usize) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, dtype, "{name}: dtype {} != {dtype}", t.dtype);
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}
fn u16s(b: &[u8]) -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() }
fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// One call's submission count: `f` returns the kernel rc (must be 0), the counter must rise by `want`.
fn counted(name: &str, want: u64, f: impl FnOnce() -> i32) {
    let c0 = submit_count();
    let rc = f();
    let c1 = submit_count();
    assert_eq!(rc, 0, "{name}: rc");
    assert_eq!(c1 - c0, want, "{name}: submit_count delta");
}

fn cmp_rows(name: &str, got: &[f32], want: &[f32], row_len: usize) {
    assert_eq!(got.len(), want.len());
    if bits(got) != bits(want) {
        let i = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
        panic!("{name}: row {} element {} got {} want {}", i / row_len, i % row_len, got[i], want[i]);
    }
}
fn cmp_u16(name: &str, got: &[u16], want: &[u16], row_len: usize) {
    if got != want {
        let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
        let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
        panic!("{name}: {n} u16 differ, first at pool row {} col {}", i / row_len, i % row_len);
    }
}

struct Layer {
    iq: DeviceBuffer<u16>,
    ik: DeviceBuffer<u16>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
}
fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.indexer.{s}.weight");
    Layer {
        iq: upload(gpu, &u16s(&read_tensor(gguf, &n("q_proj"), DT_BF16, QD * HIDDEN * 2))),
        ik: upload(gpu, &u16s(&read_tensor(gguf, &n("k_proj"), DT_BF16, KD * HIDDEN * 2))),
        qn: upload(gpu, &f32s(&read_tensor(gguf, &n("q_norm"), DT_F32, KD * 4))),
        kn: upload(gpu, &f32s(&read_tensor(gguf, &n("k_norm"), DT_F32, KD * 4))),
    }
}

/// One session of a pool: its block table (own pages).
struct Sess {
    nb: usize,
    bt: DeviceBuffer<i32>,
}

/// A pool shared by sessions: index-pool history of every page of every session, K/V pools (random bf16, read by
/// the sparse FA), zeroed glue K/V pools (written by the glue).
struct Pool {
    layer: Layer,
    sess: Vec<Sess>,
    rows: usize,
    hist: Vec<u16>,
    kp: DeviceBuffer<u16>,
    vp: DeviceBuffer<u16>,
    glue_init: Vec<u16>,
}

fn build_pool(gpu: &GpuDevice, gguf: &GgufFile, layer_id: usize, sess: &[(usize, usize)], seed: u64) -> Pool {
    let layer = load_layer(gpu, gguf, layer_id);
    let mut rng = Rng::new(seed);
    let nbs: Vec<usize> = sess.iter().map(|&(p, _)| (p + PAGE_ROWS_ROOM).div_ceil(PAGE)).collect();
    let np: usize = nbs.iter().sum();
    let mut pages: Vec<i32> = (0..np as i32).collect();
    for i in (1..pages.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        pages.swap(i, j);
    }
    let rows = np * PAGE;
    let mut off = 0;
    let ss: Vec<Sess> = sess.iter().zip(&nbs).map(|(_, &nb)| {
        let s = Sess { nb, bt: upload(gpu, &pages[off..off + nb]) };
        off += nb;
        s
    }).collect();
    // Index-pool history: raw keys Wk . x_t of every position of every session's pages, pooled by the production
    // kwrite (2 x blocks reused; rope makes the pooled keys distinct).
    let pool = upload(gpu, &vec![0u16; rows * IDX_ROW]);
    let d_xh = gpu.alloc::<f32>(HIST_CHUNK * HIDDEN).unwrap();
    let d_kh = gpu.alloc::<f32>(HIST_CHUNK * KD).unwrap();
    let xs: Vec<Vec<f32>> = (0..2).map(|_| rng.vec(HIST_CHUNK * HIDDEN, 1.0)).collect();
    let mut blk = 0;
    for s in &ss {
        let n = s.nb * PAGE;
        let mut p0 = 0;
        while p0 < n {
            let c = HIST_CHUNK.min(n - p0);
            d_xh.copy_from_host(&xs[blk % 2]).unwrap();
            blk += 1;
            unsafe {
                assert_eq!(laiath_bf16w_gemm_f32io(layer.ik.as_ptr(), d_xh.as_ptr(), d_kh.as_mut_ptr(), c as i32,
                    KD as i32, HIDDEN as i32, 0), 0);
                assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(pool.as_mut_ptr(), s.bt.as_ptr(), 0, s.nb as i32,
                    PAGE as i32, p0 as i32, c as i32, d_kh.as_ptr(), layer.kn.as_ptr(), N_ROT, FREQ, EPS), 0);
            }
            gpu.sync();
            p0 += c;
        }
    }
    let hist = d2h(&pool, rows * IDX_ROW);
    let kp = upload(gpu, &(0..rows * KVS).map(|_| bf16(rng.normal())).collect::<Vec<_>>());
    let vp = upload(gpu, &(0..rows * KVS).map(|_| bf16(rng.normal())).collect::<Vec<_>>());
    let glue_init = (0..rows * KVS).map(|i| (i % 65521) as u16).collect();
    Pool { layer, sess: ss, rows, hist, kp, vp, glue_init }
}

/// Device row descriptor of one call: sessions `ids` with rows `ns[i]` at positions `pos0 + t`.
struct Desc {
    rows: usize,
    n_sess: usize,
    /// (session index in the pool, first row, n_s, pos0)
    spans: Vec<(usize, usize, usize, usize)>,
    bts: DeviceBuffer<u64>,
    nbs: DeviceBuffer<i32>,
    row_sess: DeviceBuffer<i32>,
    row_pos: DeviceBuffer<i32>,
    sess_row0: DeviceBuffer<i32>,
    positions: DeviceBuffer<i32>,
}
fn positions_of(row_pos: &[i32]) -> Vec<i32> {
    // [3 R]: axis 0 = the position (the KV write position), axes 1 / 2 distinct values (layout check).
    let r = row_pos.len();
    (0..3 * r).map(|i| row_pos[i % r] + [0, 3, 11][i / r]).collect()
}
fn desc(gpu: &GpuDevice, p: &Pool, call: &[(usize, usize, usize)]) -> Desc {
    // call: (session index, n_s, pos0)
    let mut spans = Vec::new();
    let (mut row_sess, mut row_pos, mut sess_row0) = (Vec::new(), Vec::new(), vec![0i32]);
    for (k, &(si, n, pos0)) in call.iter().enumerate() {
        spans.push((si, row_pos.len(), n, pos0));
        for t in 0..n {
            row_sess.push(k as i32);
            row_pos.push((pos0 + t) as i32);
        }
        sess_row0.push(row_pos.len() as i32);
    }
    let bts: Vec<u64> = call.iter().map(|&(si, _, _)| p.sess[si].bt.as_ptr() as u64).collect();
    let nbs: Vec<i32> = call.iter().map(|&(si, _, _)| p.sess[si].nb as i32).collect();
    Desc {
        rows: row_pos.len(),
        n_sess: call.len(),
        spans,
        bts: upload(gpu, &bts),
        nbs: upload(gpu, &nbs),
        positions: upload(gpu, &positions_of(&row_pos)),
        row_sess: upload(gpu, &row_sess),
        row_pos: upload(gpu, &row_pos),
        sess_row0: upload(gpu, &sess_row0),
    }
}

/// Scratch sets: solo mrow / mrow2 (MAX_CTX), _sess (MAX_CTX, 80 rows).
struct Scr {
    solo: DeviceBuffer<f32>,
    solo_ctr: DeviceBuffer<u32>,
    solo_ld: usize,
    sess: DeviceBuffer<f32>,
    sess_ctr: DeviceBuffer<u32>,
    sess_ctr_n: usize,
    sess_ld: usize,
}
fn scratch(gpu: &GpuDevice) -> Scr {
    let (sf, su) = idx_attn_mrow_scratch(MAX_CTX);
    let (bf, bu) = idx_attn_mrow2_sess_scratch(MAX_CTX, BATCH_ATTN_ROWS_MAX);
    Scr {
        solo: gpu.alloc::<f32>(sf).unwrap(),
        solo_ctr: upload(gpu, &vec![0u32; su]),
        solo_ld: idx_attn_mrow_ld_s(MAX_CTX),
        sess: gpu.alloc::<f32>(bf).unwrap(),
        sess_ctr: upload(gpu, &vec![0u32; bu]),
        sess_ctr_n: bu,
        sess_ld: idx_attn_mrow2_sess_ld_s(MAX_CTX),
    }
}

fn sess_call(p: &Pool, d: &Desc, x: &DeviceBuffer<f32>, fq: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>,
             out: &DeviceBuffer<f32>, s: &Scr, rpt: i32, split: i32) -> i32 {
    let w = &p.layer;
    unsafe {
        laiath_qwen4moe_idx_attn_mrow2_sess(
            d.rows as i32, x.as_ptr(), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
            d.bts.as_ptr() as *const *const i32, d.nbs.as_ptr(), d.row_sess.as_ptr(), d.row_pos.as_ptr(),
            d.sess_row0.as_ptr(), d.n_sess as i32, 0, PAGE as i32, fq.as_ptr(), p.kp.as_ptr(), p.vp.as_ptr(),
            KVS as i32, p.rows as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS,
            1.0 / (HD as f32).sqrt(), out.as_mut_ptr(), s.sess.as_mut_ptr(), s.sess_ld as i32, s.sess_ctr.as_mut_ptr(),
            rpt, split)
    }
}

/// Solo reference of every session of `d`: mrow2 (verify; `mrow2 = true`) or mrow (draft) on its rows; a session of
/// more than `IDX_ATTN_MROW_MAX` (5) rows runs as the engine's verify does (qwen4moe_attn.rs: `n_ch = ceil(n / 5)`
/// chunks of `n / n_ch + (ci < n % n_ch)` rows at their own positions).
#[allow(clippy::too_many_arguments)]
fn solo_idx(p: &Pool, d: &Desc, x: &DeviceBuffer<f32>, fq: &DeviceBuffer<f32>, pool: &DeviceBuffer<u16>,
            out: &DeviceBuffer<f32>, s: &Scr, mrow2: bool) -> i32 {
    let w = &p.layer;
    let mut acc = 0;
    for &(si, r0s, n, pos0s) in &d.spans {
        let ss = &p.sess[si];
        let n_ch = n.div_ceil(IDX_ATTN_MROW_MAX);
        let mut t0 = 0;
        for ci in 0..n_ch {
            let mc = n / n_ch + usize::from(ci < n % n_ch);
            let (r0, pos0) = (r0s + t0, pos0s + t0);
            let rc = unsafe {
                let (xp, fp, op) = (x.as_ptr().add(r0 * HIDDEN), fq.as_ptr().add(r0 * OUT_ROW), out.as_mut_ptr().add(r0 * OUT_ROW));
                if mrow2 {
                    laiath_qwen4moe_idx_attn_mrow2(
                        mc as i32, xp, w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
                        ss.bt.as_ptr(), 0, ss.nb as i32, PAGE as i32, fp, p.kp.as_ptr(), p.vp.as_ptr(), KVS as i32,
                        p.rows as i32, pos0 as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS,
                        1.0 / (HD as f32).sqrt(), op, s.solo.as_mut_ptr(), s.solo_ld as i32, s.solo_ctr.as_mut_ptr(),
                        IDX_MROW2_RPT, IDX_MROW2_SPLIT)
                } else {
                    laiath_qwen4moe_idx_attn_mrow(
                        mc as i32, xp, w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
                        ss.bt.as_ptr(), 0, ss.nb as i32, PAGE as i32, fp, p.kp.as_ptr(), p.vp.as_ptr(), KVS as i32,
                        p.rows as i32, pos0 as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS,
                        1.0 / (HD as f32).sqrt(), op, s.solo.as_mut_ptr(), s.solo_ld as i32, s.solo_ctr.as_mut_ptr())
                }
            };
            assert_eq!(rc, 0, "solo idx call session {si} pos {pos0} rows {mc} of {n}");
            acc |= rc;
            t0 += mc;
        }
    }
    acc
}

/// Indexer check of one call: solo per session vs one _sess call, out + whole index pool; then a second _sess call
/// on its own result (same bits, tickets back at 0).
#[allow(clippy::too_many_arguments)]
fn check_idx(gpu: &GpuDevice, p: &Pool, d: &Desc, s: &Scr, rng: &mut Rng, mrow2: bool, scheds: &[(i32, i32)],
             label: &str) {
    let r = d.rows;
    let x = upload(gpu, &rng.vec(r * HIDDEN, 1.0));
    let fq = upload(gpu, &rng.vec(r * OUT_ROW, 3.0));
    let out_a = upload(gpu, &vec![f32::NAN; r * OUT_ROW]);
    let pool_a = upload(gpu, &p.hist);
    solo_idx(p, d, &x, &fq, &pool_a, &out_a, s, mrow2);
    gpu.sync();
    let oa = d2h(&out_a, r * OUT_ROW);
    let pa = d2h(&pool_a, p.rows * IDX_ROW);
    assert!(oa.iter().all(|v| v.is_finite()) && oa.iter().any(|v| *v != 0.0), "{label}: solo out degenerate");
    for &(rpt, split) in scheds {
        let name = format!("{label} idx_sess R={r} M={} rpt={rpt} split={split}", d.n_sess);
        let out_b = upload(gpu, &vec![f32::NAN; r * OUT_ROW]);
        let pool_b = upload(gpu, &p.hist);
        counted(&name, idx_mrow2_sess_submits(split), || sess_call(p, d, &x, &fq, &pool_b, &out_b, s, rpt, split));
        gpu.sync();
        let ob = d2h(&out_b, r * OUT_ROW);
        cmp_rows(&format!("{name} out"), &ob, &oa, OUT_ROW);
        let pb = d2h(&pool_b, p.rows * IDX_ROW);
        cmp_u16(&format!("{name} idx pool"), &pb, &pa, IDX_ROW);
        counted(&name, idx_mrow2_sess_submits(split), || sess_call(p, d, &x, &fq, &pool_b, &out_b, s, rpt, split));
        gpu.sync();
        assert_eq!(bits(&ob), bits(&d2h(&out_b, r * OUT_ROW)), "{name}: second call out differs");
        assert!(pb == d2h(&pool_b, p.rows * IDX_ROW), "{name}: second call pool differs");
        assert!(d2h(&s.sess_ctr, s.sess_ctr_n).iter().all(|&c| c == 0), "{name}: tickets not reset");
        println!("BATCH-ATTN-IDX {name} out_bitdiff=0 pool_bitdiff=0");
    }
}

/// Glue inputs of one call.
struct GlueIn {
    qg: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    mrope: DeviceBuffer<i32>,
}
fn glue_in(gpu: &GpuDevice, r: usize, rng: &mut Rng) -> GlueIn {
    GlueIn {
        qg: rng.vec(r * QG_ROW, 2.0),
        k: rng.vec(r * KVS, 2.0),
        v: rng.vec(r * KVS, 2.0),
        qn: upload(gpu, &rng.vec(HD, 1.0)),
        kn: upload(gpu, &rng.vec(HD, 1.0)),
        mrope: upload(gpu, &MROPE[..]),
    }
}
/// Glue outputs: q_out, gate, k (in place), K pool, V pool.
struct GlueOut {
    q: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    kp: DeviceBuffer<u16>,
    vp: DeviceBuffer<u16>,
}
fn glue_out(gpu: &GpuDevice, p: &Pool, gi: &GlueIn, r: usize) -> GlueOut {
    GlueOut {
        q: upload(gpu, &vec![f32::NAN; r * QO_ROW]),
        g: upload(gpu, &vec![f32::NAN; r * QO_ROW]),
        k: upload(gpu, &gi.k),
        kp: upload(gpu, &p.glue_init),
        vp: upload(gpu, &p.glue_init),
    }
}
fn glue_sess_call(d: &Desc, qg: &DeviceBuffer<f32>, v: &DeviceBuffer<f32>, gi: &GlueIn, o: &GlueOut) -> i32 {
    unsafe {
        laiath_qwen4moe_fa_verify_glue_sess(
            d.rows as i32, qg.as_ptr(), o.q.as_mut_ptr(), o.g.as_mut_ptr(), o.k.as_mut_ptr(), v.as_ptr(), gi.qn.as_ptr(),
            gi.kn.as_ptr(), d.positions.as_ptr(), gi.mrope.as_ptr(), o.kp.as_mut_ptr(), o.vp.as_mut_ptr(),
            d.bts.as_ptr() as *const *const i32, d.nbs.as_ptr(), d.row_sess.as_ptr(), 0, PAGE as i32, NH as i32,
            NKV as i32, HD as i32, N_ROT, GLUE_THETA, EPS)
    }
}
fn read_glue(o: &GlueOut, p: &Pool, r: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u16>, Vec<u16>) {
    (d2h(&o.q, r * QO_ROW), d2h(&o.g, r * QO_ROW), d2h(&o.k, r * KVS), d2h(&o.kp, p.rows * KVS), d2h(&o.vp, p.rows * KVS))
}

fn check_glue(gpu: &GpuDevice, p: &Pool, d: &Desc, rng: &mut Rng, label: &str) {
    let r = d.rows;
    let gi = glue_in(gpu, r, rng);
    let qg = upload(gpu, &gi.qg);
    let v = upload(gpu, &gi.v);
    // solo per session: its rows, its [3 n_s] positions, its block table
    let a = glue_out(gpu, p, &gi, r);
    let row_pos: Vec<i32> = d.spans.iter().flat_map(|&(_, _, n, p0)| (0..n).map(move |t| (p0 + t) as i32)).collect();
    for &(si, r0, n, pos0) in &d.spans {
        let ss = &p.sess[si];
        let pos_s = upload(gpu, &positions_of(&row_pos[r0..r0 + n]));
        let rc = unsafe {
            laiath_qwen4moe_fa_verify_glue(
                n as i32, qg.as_ptr().add(r0 * QG_ROW), a.q.as_mut_ptr().add(r0 * QO_ROW), a.g.as_mut_ptr().add(r0 * QO_ROW),
                a.k.as_mut_ptr().add(r0 * KVS), v.as_ptr().add(r0 * KVS), gi.qn.as_ptr(), gi.kn.as_ptr(), pos_s.as_ptr(),
                gi.mrope.as_ptr(), a.kp.as_mut_ptr(), a.vp.as_mut_ptr(), ss.bt.as_ptr(), 0, ss.nb as i32, PAGE as i32,
                pos0 as i32, NH as i32, NKV as i32, HD as i32, N_ROT, GLUE_THETA, EPS)
        };
        assert_eq!(rc, 0, "{label}: solo glue session {si}");
        gpu.sync();
    }
    let ra = read_glue(&a, p, r);
    let b = glue_out(gpu, p, &gi, r);
    let name = format!("{label} glue_sess R={r} M={}", d.n_sess);
    counted(&name, FA_VERIFY_GLUE_SESS_SUBMITS, || glue_sess_call(d, &qg, &v, &gi, &b));
    gpu.sync();
    let rb = read_glue(&b, p, r);
    cmp_rows(&format!("{name} q_out"), &rb.0, &ra.0, QO_ROW);
    cmp_rows(&format!("{name} gate"), &rb.1, &ra.1, QO_ROW);
    cmp_rows(&format!("{name} k"), &rb.2, &ra.2, KVS);
    cmp_u16(&format!("{name} k_pool"), &rb.3, &ra.3, KVS);
    cmp_u16(&format!("{name} v_pool"), &rb.4, &ra.4, KVS);
    assert!(rb.3 != p.glue_init, "{name}: k_pool not written");
    println!("BATCH-ATTN-GLUE {name} bitdiff=0");
}

fn open() -> (GgufFile, GpuDevice) {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    (GgufFile::open(&path).expect("open gguf"), GpuDevice::init().expect("GPU init"))
}

const ALL_SCHED: [(i32, i32); 6] = [(2, 1), (2, 0), (4, 1), (4, 0), (8, 1), (8, 0)];

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_attn_sess_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (gguf, gpu) = open();
    let gpu = &gpu;
    let trunk = build_pool(gpu, &gguf, 3, &TRUNK, 0x7B5A_0003);
    let s = scratch(gpu);
    let mut rng = Rng::new(0xB5A7_2026);
    let shipped = [(IDX_MROW2_RPT, IDX_MROW2_SPLIT)];
    let call_of = |ids: std::ops::Range<usize>, full: bool| -> Vec<(usize, usize, usize)> {
        ids.map(|i| (i, if full { SESS_ROWS_ROOM } else { TRUNK[i].1 }, TRUNK[i].0)).collect()
    };
    // (sessions, n_s = 5 for all) -> R: M=1 5, M=2 8, M=4 15, M=8 26, M=16 55, M=16 full 80.
    let cases: Vec<(Vec<(usize, usize, usize)>, &str)> = vec![
        (call_of(1..2, false), "M1"),
        (call_of(0..2, false), "M2"),
        (vec![(0, 3, 64), (3, 5, 125), (4, 4, 17000), (11, 5, 16383)], "M4"),
        (call_of(0..8, false), "M8"),
        (call_of(0..16, false), "M16"),
        (call_of(0..16, true), "M16full"),
    ];
    for (call, label) in &cases {
        let d = desc(gpu, &trunk, call);
        let sched: &[(i32, i32)] = if *label == "M16" { &ALL_SCHED } else { &shipped };
        check_idx(gpu, &trunk, &d, &s, &mut rng, true, sched, label);
        check_glue(gpu, &trunk, &d, &mut rng, label);
    }
    assert_eq!(cases.last().map(|c| c.0.iter().map(|e| e.1).sum::<usize>()), Some(BATCH_ATTN_ROWS_MAX));

    // Refusals: no submission.
    {
        let d = desc(gpu, &trunk, &call_of(0..16, true));
        let x = gpu.alloc::<f32>(81 * HIDDEN).unwrap();
        let fq = gpu.alloc::<f32>(81 * OUT_ROW).unwrap();
        let out = gpu.alloc::<f32>(81 * OUT_ROW).unwrap();
        let pool = upload(gpu, &trunk.hist);
        let c0 = submit_count();
        let w = &trunk.layer;
        let bad = |rows: i32, n_sess: i32| unsafe {
            laiath_qwen4moe_idx_attn_mrow2_sess(
                rows, x.as_ptr(), w.iq.as_ptr(), w.ik.as_ptr(), w.qn.as_ptr(), w.kn.as_ptr(), pool.as_mut_ptr(),
                d.bts.as_ptr() as *const *const i32, d.nbs.as_ptr(), d.row_sess.as_ptr(), d.row_pos.as_ptr(),
                d.sess_row0.as_ptr(), n_sess, 0, PAGE as i32, fq.as_ptr(), trunk.kp.as_ptr(), trunk.vp.as_ptr(),
                KVS as i32, trunk.rows as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, N_ROT, FREQ, EPS,
                1.0 / (HD as f32).sqrt(), out.as_mut_ptr(), s.sess.as_mut_ptr(), s.sess_ld as i32,
                s.sess_ctr.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT)
        };
        assert_eq!(bad(81, 16), -4);
        assert_eq!(bad(4, 5), -4);
        assert_eq!(bad(80, 17), -4);
        assert_eq!(bad(0, 1), -4);
        let gi = glue_in(gpu, 1, &mut rng);
        let qg = upload(gpu, &gi.qg);
        let v = upload(gpu, &gi.v);
        let o = glue_out(gpu, &trunk, &gi, 1);
        let mut d81 = desc(gpu, &trunk, &call_of(0..1, false));
        d81.rows = 81;
        assert_eq!(glue_sess_call(&d81, &qg, &v, &gi, &o), -2);
        d81.rows = 0;
        assert_eq!(glue_sess_call(&d81, &qg, &v, &gi, &o), -2);
        assert_eq!(submit_count(), c0, "a refused call made a submission");
    }

    // Device-side guard: session 1 claims a position past its pages (pos0 = its pages * 64): no pool row written
    // for it, NaN out rows; sessions 0 and 2 still equal their solo calls.
    {
        let past = trunk.sess[1].nb * PAGE;
        let good = [(0usize, 3usize, 64usize), (2, 2, 4095)];
        let d = desc(gpu, &trunk, &[good[0], (1, 2, past), good[1]]);
        let dg = desc(gpu, &trunk, &good);
        let r = d.rows;
        let x = upload(gpu, &rng.vec(r * HIDDEN, 1.0));
        let fq = upload(gpu, &rng.vec(r * OUT_ROW, 3.0));
        let out = upload(gpu, &vec![0f32; r * OUT_ROW]);
        let pool = upload(gpu, &trunk.hist);
        counted("guard idx_sess", idx_mrow2_sess_submits(IDX_MROW2_SPLIT),
                || sess_call(&trunk, &d, &x, &fq, &pool, &out, &s, IDX_MROW2_RPT, IDX_MROW2_SPLIT));
        gpu.sync();
        let o = d2h(&out, r * OUT_ROW);
        assert!(o[3 * OUT_ROW..5 * OUT_ROW].iter().all(|v| v.is_nan()), "guard: bad session out rows not NaN");
        // reference: the two good sessions alone (rows 0..3 and 5..7 of x / fq)
        let xs = d2h(&x, r * HIDDEN);
        let fs = d2h(&fq, r * OUT_ROW);
        let xg = upload(gpu, &[&xs[..3 * HIDDEN], &xs[5 * HIDDEN..]].concat());
        let fg = upload(gpu, &[&fs[..3 * OUT_ROW], &fs[5 * OUT_ROW..]].concat());
        let out_g = upload(gpu, &vec![f32::NAN; 5 * OUT_ROW]);
        let pool_g = upload(gpu, &trunk.hist);
        solo_idx(&trunk, &dg, &xg, &fg, &pool_g, &out_g, &s, true);
        gpu.sync();
        let og = d2h(&out_g, 5 * OUT_ROW);
        cmp_rows("guard good rows", &[&o[..3 * OUT_ROW], &o[5 * OUT_ROW..]].concat(), &og, OUT_ROW);
        cmp_u16("guard pool", &d2h(&pool, trunk.rows * IDX_ROW), &d2h(&pool_g, trunk.rows * IDX_ROW), IDX_ROW);
        println!("BATCH-ATTN-GUARD bad session skipped (NaN out, no pool write), good sessions bit-identical");
    }

    // Draft shape on an MTP pool (block-40 weights): catch-up rows, then one row per session.
    let mtp = build_pool(gpu, &gguf, 40, &MTP, 0x7B5A_0040);
    let step1: Vec<(usize, usize, usize)> = MTP.iter().enumerate().map(|(i, &(p, n))| (i, n, p)).collect();
    let step2: Vec<(usize, usize, usize)> = MTP.iter().enumerate().map(|(i, &(p, n))| (i, 1, p + n)).collect();
    for (call, label) in [(step1, "draft-catchup"), (step2, "draft-step2")] {
        let d = desc(gpu, &mtp, &call);
        check_idx(gpu, &mtp, &d, &s, &mut rng, false, &[(IDX_MROW2_RPT, IDX_MROW2_SPLIT)], label);
        check_glue(gpu, &mtp, &d, &mut rng, label);
    }
    println!("*** PASS batch_attn_sess_bitident ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_qwen4moe_batch_attn_sess() {
    use r2r_util::assert_r2r_bitexact;
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (gguf, gpu) = open();
    let gpu = &gpu;
    let trunk = build_pool(gpu, &gguf, 3, &TRUNK[..8], 0x7B5A_0003);
    let s = scratch(gpu);
    let mut rng = Rng::new(0x2E2E_2026);
    let call: Vec<(usize, usize, usize)> = (0..8).map(|i| (i, SESS_ROWS_ROOM, TRUNK[i].0)).collect();
    let d = desc(gpu, &trunk, &call);
    assert_eq!((d.rows, d.n_sess), (40, 8));
    let r = d.rows;
    let x = upload(gpu, &rng.vec(r * HIDDEN, 1.0));
    let fq = upload(gpu, &rng.vec(r * OUT_ROW, 3.0));
    // Outputs (and the pools the calls write) allocated once, never cleared between the runs.
    let out = gpu.alloc::<f32>(r * OUT_ROW).unwrap();
    let pool = upload(gpu, &trunk.hist);
    assert_r2r_bitexact(2, || {
        counted("r2r idx_sess", idx_mrow2_sess_submits(IDX_MROW2_SPLIT),
                || sess_call(&trunk, &d, &x, &fq, &pool, &out, &s, IDX_MROW2_RPT, IDX_MROW2_SPLIT));
        gpu.sync();
        let mut v = bytes_f32(&d2h(&out, r * OUT_ROW));
        v.extend(bytes_u16(&d2h(&pool, trunk.rows * IDX_ROW)));
        v
    });
    let gi = glue_in(gpu, r, &mut rng);
    let qg = upload(gpu, &gi.qg);
    let v = upload(gpu, &gi.v);
    let o = glue_out(gpu, &trunk, &gi, r);
    let k_in = gi.k.clone();
    assert_r2r_bitexact(2, || {
        o.k.copy_from_host(&k_in).unwrap(); // the input k (roped in place); the other outputs are never cleared
        counted("r2r glue_sess", FA_VERIFY_GLUE_SESS_SUBMITS, || glue_sess_call(&d, &qg, &v, &gi, &o));
        gpu.sync();
        let rr = read_glue(&o, &trunk, r);
        let mut b = bytes_f32(&rr.0);
        b.extend(bytes_f32(&rr.1));
        b.extend(bytes_f32(&rr.2));
        b.extend(bytes_u16(&rr.3));
        b.extend(bytes_u16(&rr.4));
        b
    });
    println!("*** PASS r2r_qwen4moe_batch_attn_sess (M=8 R=40, idx + glue, 2 runs bitwise equal) ***");
}

// ---------------------------------------------------------------- 12-11 S2 KR-K1c helpers (gpu_qwen4moe_df2b_test.rs)
/// `df2b_sess_bitident_ns8`, attention part: `idx_attn_mrow2_sess` and `fa_verify_glue_sess` with n_s 6..8 rows per
/// session (the raised `BATCH_ATTN_SESS_ROWS_MAX`) alone and in mixed tables, positions across page and LONG_NV
/// boundaries; each call vs the solo entries per session ([`check_idx`]: out + whole index pool, a second call on
/// its own result, tickets at 0; [`check_glue`]: q / gate / k + K / V pools), bitwise.
#[allow(dead_code)]
pub(crate) fn df2b_ns8_check(gguf: &GgufFile, gpu: &GpuDevice) {
    assert_eq!(BATCH_ATTN_SESS_ROWS_MAX, 8);
    let trunk = build_pool(gpu, gguf, 3, &TRUNK, 0x7B5A_0D2B);
    let s = scratch(gpu);
    let mut rng = Rng::new(0xD2B8_2026);
    let shipped = [(IDX_MROW2_RPT, IDX_MROW2_SPLIT)];
    let at = |i: usize, n: usize| (i, n, TRUNK[i].0);
    let cases: Vec<(Vec<(usize, usize, usize)>, &str)> = vec![
        (vec![at(1, 6)], "N1{6}"),
        (vec![at(3, 7)], "N1{7}"),
        (vec![at(10, 8)], "N1{8}"),
        (vec![at(1, 8), at(11, 8), at(2, 2), at(0, 3)], "N4{8,8,2,3}"),
        (vec![at(4, 1), at(5, 1), at(7, 1), at(8, 1)], "N4{1,1,1,1}"),
        (vec![at(12, 6), at(14, 6), at(6, 6), at(3, 6)], "4x6"),
        (vec![at(9, 8), at(10, 8), at(13, 8), at(15, 8)], "4x8"),
        (vec![at(1, 6), at(4, 7), at(8, 8), at(0, 1)], "N4{6,7,8,1}"),
        ((0..10).map(|i| at(i, 8)).collect(), "N10x8"),
    ];
    for (call, label) in &cases {
        assert!(call.iter().all(|e| (1..=BATCH_ATTN_SESS_ROWS_MAX).contains(&e.1)));
        let d = desc(gpu, &trunk, call);
        let sched: &[(i32, i32)] = if *label == "4x8" { &ALL_SCHED } else { &shipped };
        check_idx(gpu, &trunk, &d, &s, &mut rng, true, sched, label);
        check_glue(gpu, &trunk, &d, &mut rng, label);
    }
    println!("DF2B-NS8 idx_attn_mrow2_sess + fa_verify_glue_sess ok ({} tables)", cases.len());
}

/// `df2b_budget`, attention `_sess` rows: ONE `_sess` call (indexer, glue) over sessions of `ns` rows (positions of
/// the first trunk sessions) vs the solo entries per session on the same buffers (indexer in the engine's <= 5-row
/// chunks), timed by `tm` (us). Returns [(op, sess, solo); 2].
#[allow(dead_code)]
pub(crate) fn df2b_ns8_time(gguf: &GgufFile, gpu: &GpuDevice, ns: &[usize],
                            tm: &mut dyn FnMut(&mut dyn FnMut() -> i32) -> f64) -> [(&'static str, f64, f64); 2] {
    let trunk = build_pool(gpu, gguf, 3, &TRUNK[..ns.len()], 0x7B5A_71AE);
    let s = scratch(gpu);
    let mut rng = Rng::new(0x71AE_2026);
    let call: Vec<(usize, usize, usize)> = ns.iter().enumerate().map(|(i, &n)| (i, n, TRUNK[i].0)).collect();
    let d = desc(gpu, &trunk, &call);
    let r = d.rows;
    let x = upload(gpu, &rng.vec(r * HIDDEN, 1.0));
    let fq = upload(gpu, &rng.vec(r * OUT_ROW, 3.0));
    let out = upload(gpu, &vec![0f32; r * OUT_ROW]);
    let pool = upload(gpu, &trunk.hist);
    let i_sess = tm(&mut || sess_call(&trunk, &d, &x, &fq, &pool, &out, &s, IDX_MROW2_RPT, IDX_MROW2_SPLIT));
    let i_solo = tm(&mut || solo_idx(&trunk, &d, &x, &fq, &pool, &out, &s, true));
    let gi = glue_in(gpu, r, &mut rng);
    let qg = upload(gpu, &gi.qg);
    let v = upload(gpu, &gi.v);
    let o = glue_out(gpu, &trunk, &gi, r);
    let g_sess = tm(&mut || glue_sess_call(&d, &qg, &v, &gi, &o));
    let row_pos: Vec<i32> = d.spans.iter().flat_map(|&(_, _, n, p0)| (0..n).map(move |t| (p0 + t) as i32)).collect();
    let pos_s: Vec<DeviceBuffer<i32>> =
        d.spans.iter().map(|&(_, r0, n, _)| upload(gpu, &positions_of(&row_pos[r0..r0 + n]))).collect();
    let g_solo = tm(&mut || {
        let mut acc = 0;
        for (k, &(si, r0, n, pos0)) in d.spans.iter().enumerate() {
            let ss = &trunk.sess[si];
            acc |= unsafe {
                laiath_qwen4moe_fa_verify_glue(
                    n as i32, qg.as_ptr().add(r0 * QG_ROW), o.q.as_mut_ptr().add(r0 * QO_ROW),
                    o.g.as_mut_ptr().add(r0 * QO_ROW), o.k.as_mut_ptr().add(r0 * KVS), v.as_ptr().add(r0 * KVS),
                    gi.qn.as_ptr(), gi.kn.as_ptr(), pos_s[k].as_ptr(), gi.mrope.as_ptr(), o.kp.as_mut_ptr(),
                    o.vp.as_mut_ptr(), ss.bt.as_ptr(), 0, ss.nb as i32, PAGE as i32, pos0 as i32, NH as i32, NKV as i32,
                    HD as i32, N_ROT, GLUE_THETA, EPS)
            };
        }
        acc
    });
    gpu.sync();
    [("idx_attn_mrow2_sess", i_sess, i_solo), ("fa_verify_glue_sess", g_sess, g_solo)]
}
