// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Opt-in capture of the MiniCPM5 router input and router top-k per layer.
//!
//! Process-global and OFF by default. Only the s5 predictor bench bin calls
//! `enable`. With capture off the decode loop pays one relaxed atomic load per
//! layer and no engine buffer is written. With capture on, the hook enqueues
//! async D2D copies of the f32 `scratch2` (ffn_norm output) and of
//! `moe_g_topk_idx` into private slots; it never syncs and never writes an
//! engine buffer. `read` syncs once and copies both slots to host.
//!
//! Scope: only the resident single-token decode branch of
//! `decode_step_impl_qwen` is hooked. Prefill, batched decode, verify and
//! DSpark paths are not hooked: if `enabled()` is set and one of them runs,
//! nothing is captured by this one-row capture. The DSpark verify route has its
//! own M-row capture (`rows_enabled`, `LAIATH_ROUTE_CAPTURE_DUMP`, see below). The streaming
//! branch is not hooked either; it sets `streaming_taken()` so the bench bin
//! can refuse the run.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static ENABLED: AtomicBool = AtomicBool::new(false);
static STREAMING_TAKEN: AtomicBool = AtomicBool::new(false);
static FFN_INPUT_CALLS: AtomicU64 = AtomicU64::new(0);
static ROUTER_CALLS: AtomicU64 = AtomicU64::new(0);

/// True when capture was enabled (one relaxed load).
#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// `(ffn_input_calls, router_calls)` since the last `enable`.
pub fn counts() -> (u64, u64) {
    (FFN_INPUT_CALLS.load(Relaxed), ROUTER_CALLS.load(Relaxed))
}

/// True when the streaming MoE branch ran while capture was enabled.
pub fn streaming_taken() -> bool {
    STREAMING_TAKEN.load(Relaxed)
}

/// Called by the streaming branch (guarded by `enabled()` at the call site).
pub fn note_streaming() {
    STREAMING_TAKEN.store(true, Relaxed);
}

/// Host copy of the captured rows of one decode step.
pub struct CaptureHost {
    /// `[n_layers * n_embd]` f32, row il = ffn_norm output of layer il.
    pub norm: Vec<f32>,
    /// `[n_layers * k]` i32, row il = router top-k ids of layer il.
    pub topk: Vec<i32>,
}

#[cfg(feature = "sycl")]
mod dev {
    use super::*;
    use laiath_kernels::gpu::{self, DeviceBuffer, GpuDevice};
    use std::sync::Mutex;

    pub struct Slots {
        pub norm: DeviceBuffer<f32>,
        pub topk: DeviceBuffer<i32>,
        pub n_layers: usize,
        pub n_embd: usize,
        pub k: usize,
    }

    pub static SLOTS: Mutex<Option<Slots>> = Mutex::new(None);

    pub fn enable(g: &GpuDevice, n_layers: usize, n_embd: usize, k: usize) -> anyhow::Result<()> {
        let norm = g
            .alloc::<f32>(n_layers * n_embd)
            .map_err(|e| anyhow::anyhow!("router_capture norm alloc: {e:?}"))?;
        let topk = g
            .alloc::<i32>(n_layers * k)
            .map_err(|e| anyhow::anyhow!("router_capture topk alloc: {e:?}"))?;
        FFN_INPUT_CALLS.store(0, Relaxed);
        ROUTER_CALLS.store(0, Relaxed);
        STREAMING_TAKEN.store(false, Relaxed);
        *SLOTS.lock().unwrap() = Some(Slots { norm, topk, n_layers, n_embd, k });
        ENABLED.store(true, Relaxed);
        Ok(())
    }

    pub fn on_ffn_input(il: usize, src: &DeviceBuffer<f32>, _g: &GpuDevice) {
        let guard = SLOTS.lock().unwrap();
        let Some(s) = guard.as_ref() else { return };
        if il >= s.n_layers {
            return;
        }
        let bytes = (s.n_embd * 4) as i64;
        let rc = unsafe {
            gpu::laiath_gpu_memcpy_d2d_async(
                (s.norm.as_mut_ptr() as *mut u8).add(il * s.n_embd * 4),
                src.as_ptr() as *const u8,
                bytes,
            )
        };
        if rc != 0 {
            eprintln!("[router_capture] d2d norm il={il} rc={rc}");
        }
        FFN_INPUT_CALLS.fetch_add(1, Relaxed);
    }

    pub fn on_router(il: usize, src: &DeviceBuffer<i32>, _g: &GpuDevice) {
        let guard = SLOTS.lock().unwrap();
        let Some(s) = guard.as_ref() else { return };
        if il >= s.n_layers {
            return;
        }
        let bytes = (s.k * 4) as i64;
        let rc = unsafe {
            gpu::laiath_gpu_memcpy_d2d_async(
                (s.topk.as_mut_ptr() as *mut u8).add(il * s.k * 4),
                src.as_ptr() as *const u8,
                bytes,
            )
        };
        if rc != 0 {
            eprintln!("[router_capture] d2d topk il={il} rc={rc}");
        }
        ROUTER_CALLS.fetch_add(1, Relaxed);
    }

    pub fn read(_g: &GpuDevice) -> anyhow::Result<CaptureHost> {
        let guard = SLOTS.lock().unwrap();
        let s = guard
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("router_capture not enabled"))?;
        let rc = unsafe { gpu::laiath_gpu_sync() };
        if rc != 0 {
            anyhow::bail!("router_capture sync rc={rc}");
        }
        let mut norm = vec![0f32; s.n_layers * s.n_embd];
        let mut topk = vec![0i32; s.n_layers * s.k];
        s.norm
            .copy_to_host(&mut norm)
            .map_err(|e| anyhow::anyhow!("router_capture norm d2h: {e:?}"))?;
        s.topk
            .copy_to_host(&mut topk)
            .map_err(|e| anyhow::anyhow!("router_capture topk d2h: {e:?}"))?;
        Ok(CaptureHost { norm, topk })
    }
}

#[cfg(feature = "sycl")]
pub use dev::{enable, on_ffn_input, on_router, read};

/// Turn capture off; with `sycl` it also drops the device slots.
pub fn disable() {
    ENABLED.store(false, Relaxed);
    #[cfg(feature = "sycl")]
    {
        *dev::SLOTS.lock().unwrap() = None;
    }
}

// ---------------------------------------------------------------------------------------------
// DSpark-route M-row capture and dump (WP6, plan.md §C-CAP). Opt-in via
// `LAIATH_ROUTE_CAPTURE_DUMP=<file>`; unset = no buffering, no file. Separate from the AR
// one-row slots above (their `enabled()` flag is untouched).
// ---------------------------------------------------------------------------------------------

use std::io::{self, Read, Write};

/// Record tag (`MCRD`) and sequence-marker tag (`MCSS`).
pub const REC_TAG: u32 = 0x4D43_5244;
pub const SEQ_TAG: u32 = 0x4D43_5353;
/// Layers (blocks 0..27) and router blocks (1..27) of a MiniCPM5 record.
pub const DUMP_LAYERS: usize = 28;
pub const DUMP_TOPK_BLOCKS: usize = 27;
pub const DUMP_EMBD: usize = 2048;
pub const DUMP_K: usize = 16;
/// True when a model's dims match the fixed dump layout (guards the row copies).
pub fn dump_layout_matches(n_layers: usize, n_embd: usize, n_used: usize) -> bool {
    n_layers == DUMP_LAYERS && n_embd == DUMP_EMBD && n_used == DUMP_K
}
/// Bytes of one record: tag + position + topk + norm = 231112.
pub const REC_BYTES: usize = 8 + DUMP_TOPK_BLOCKS * DUMP_K * 4 + DUMP_LAYERS * DUMP_EMBD * 4;

static ROWS_ENABLED: AtomicBool = AtomicBool::new(false);
static SEQ_COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// True when the M-row capture slots are armed (one relaxed load).
#[inline]
pub fn rows_enabled() -> bool {
    ROWS_ENABLED.load(Relaxed)
}

/// Dump file path from `LAIATH_ROUTE_CAPTURE_DUMP` (default unset), `None` when unset or empty;
/// read only in a `diagnostics` build.
pub fn dump_path() -> Option<String> {
    laiath_diag::diag_env!("LAIATH_ROUTE_CAPTURE_DUMP").ok().filter(|s| !s.is_empty())
}

/// Next process-global sequence index (one per `dspark_generate` call).
pub fn next_sequence_index() -> u32 {
    SEQ_COUNTER.fetch_add(1, Relaxed)
}

/// One captured verify row on the host: `norm` is `[28 * 2048]` (block il = ffn_norm of layer
/// il), `topk` is `[28 * 16]` (block il = router top-16 of layer il; block 0 is dense, unused).
#[derive(Debug, Clone, PartialEq)]
pub struct DumpRow {
    pub norm: Vec<f32>,
    pub topk: Vec<i32>,
}

/// Record writer. Generic over the sink so tests write to memory.
pub struct DumpWriter<W: Write> {
    w: W,
}

impl<W: Write> DumpWriter<W> {
    pub fn new(w: W) -> Self {
        Self { w }
    }

    /// Sequence marker: tag + sequence index (8 B).
    pub fn begin_sequence(&mut self, idx: u32) -> io::Result<()> {
        self.w.write_all(&SEQ_TAG.to_le_bytes())?;
        self.w.write_all(&idx.to_le_bytes())
    }

    /// One record at absolute position `pos` (topk blocks 1..27, norm blocks 0..27).
    pub fn write_record(&mut self, pos: u32, row: &DumpRow) -> io::Result<()> {
        assert_eq!(row.norm.len(), DUMP_LAYERS * DUMP_EMBD, "DumpRow norm length");
        assert_eq!(row.topk.len(), DUMP_LAYERS * DUMP_K, "DumpRow topk length");
        let mut buf = Vec::with_capacity(REC_BYTES);
        buf.extend_from_slice(&REC_TAG.to_le_bytes());
        buf.extend_from_slice(&pos.to_le_bytes());
        for v in &row.topk[DUMP_K..] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in &row.norm {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(buf.len(), REC_BYTES);
        self.w.write_all(&buf)
    }

    /// Flush one verify round: only the committed rows `0..=accept_len` (accepted rows plus the
    /// bonus row) at positions `pos_start..=pos_start+accept_len`; rejected rows are dropped.
    pub fn write_round(&mut self, rows: &[DumpRow], pos_start: u32, accept_len: usize) -> io::Result<()> {
        let n = (accept_len + 1).min(rows.len());
        for (i, row) in rows[..n].iter().enumerate() {
            self.write_record(pos_start + i as u32, row)?;
        }
        self.w.flush()
    }

    pub fn into_inner(self) -> W {
        self.w
    }
}

/// One record read back.
#[derive(Debug, Clone, PartialEq)]
pub struct DumpRecord {
    pub pos: u32,
    /// `[27 * 16]`, blocks 1..27.
    pub topk: Vec<i32>,
    /// `[28 * 2048]`, blocks 0..27.
    pub norm: Vec<f32>,
}

/// Records of one sequence (between two markers).
#[derive(Debug, Clone, PartialEq)]
pub struct DumpSeq {
    pub index: u32,
    pub records: Vec<DumpRecord>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DumpRead {
    pub seqs: Vec<DumpSeq>,
}

impl DumpRead {
    pub fn n_records(&self) -> usize {
        self.seqs.iter().map(|s| s.records.len()).sum()
    }

    /// Positions strictly increasing within every sequence.
    pub fn monotonic(&self) -> bool {
        self.seqs.iter().all(|s| s.records.windows(2).all(|w| w[1].pos > w[0].pos))
    }

    /// Next position = previous + 1 within every sequence (RT-5, DA-9).
    pub fn contiguous(&self) -> bool {
        self.seqs.iter().all(|s| s.records.windows(2).all(|w| w[1].pos == w[0].pos + 1))
    }

    /// `CAPTURE-DUMP records=<n> sequences=<s> monotonic=<0|1> contiguous=<0|1>`.
    pub fn summary_line(&self) -> String {
        format!(
            "CAPTURE-DUMP records={} sequences={} monotonic={} contiguous={}",
            self.n_records(),
            self.seqs.len(),
            self.monotonic() as u8,
            self.contiguous() as u8
        )
    }
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<Option<u32>> {
    let mut b = [0u8; 4];
    let mut got = 0;
    while got < 4 {
        let n = r.read(&mut b[got..])?;
        if n == 0 {
            return if got == 0 { Ok(None) } else { Err(io::ErrorKind::UnexpectedEof.into()) };
        }
        got += n;
    }
    Ok(Some(u32::from_le_bytes(b)))
}

fn need_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    read_u32(r)?.ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))
}

/// Parse a whole dump. A record before any sequence marker or an unknown tag is an error.
pub fn read_dump<R: Read>(mut r: R) -> io::Result<DumpRead> {
    let mut out = DumpRead::default();
    while let Some(tag) = read_u32(&mut r)? {
        match tag {
            SEQ_TAG => {
                let index = need_u32(&mut r)?;
                out.seqs.push(DumpSeq { index, records: Vec::new() });
            }
            REC_TAG => {
                let pos = need_u32(&mut r)?;
                let mut tb = vec![0u8; DUMP_TOPK_BLOCKS * DUMP_K * 4];
                r.read_exact(&mut tb)?;
                let mut nb = vec![0u8; DUMP_LAYERS * DUMP_EMBD * 4];
                r.read_exact(&mut nb)?;
                let topk = tb.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let norm = nb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let Some(seq) = out.seqs.last_mut() else {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "record before sequence marker"));
                };
                seq.records.push(DumpRecord { pos, topk, norm });
            }
            t => {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unknown tag {t:#x}")));
            }
        }
    }
    Ok(out)
}

type FileDump = DumpWriter<std::io::BufWriter<std::fs::File>>;
static DUMP: std::sync::Mutex<Option<FileDump>> = std::sync::Mutex::new(None);

/// Open (first call creates/truncates the file) the env dump and write a sequence marker with a
/// fresh process-global index. `Ok(false)` when the env is unset (nothing buffered, no file).
pub fn dump_begin_sequence() -> io::Result<bool> {
    let Some(path) = dump_path() else { return Ok(false) };
    let mut g = DUMP.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if g.is_none() {
        *g = Some(DumpWriter::new(std::io::BufWriter::new(std::fs::File::create(&path)?)));
    }
    let idx = next_sequence_index();
    let w = g
        .as_mut()
        .ok_or_else(|| io::Error::other("router_capture dump writer missing after open"))?;
    w.begin_sequence(idx)?;
    w.w.flush()?;
    Ok(true)
}

/// Flush one round's committed rows to the env dump (no-op when it was never opened).
pub fn dump_write_round(rows: &[DumpRow], pos_start: u32, accept_len: usize) -> io::Result<()> {
    match DUMP.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
        Some(w) => w.write_round(rows, pos_start, accept_len),
        None => Ok(()),
    }
}

#[cfg(feature = "sycl")]
mod rows_dev {
    use super::*;
    use laiath_kernels::gpu::{self, DeviceBuffer, GpuDevice};
    use std::sync::Mutex;

    struct RowSlots {
        norm: DeviceBuffer<f32>,
        topk: DeviceBuffer<i32>,
        m_max: usize,
    }

    static ROW_SLOTS: Mutex<Option<RowSlots>> = Mutex::new(None);

    /// Allocate `m_max`-row slots (`[DUMP_LAYERS][m_max][..]`) and arm the M-row capture.
    pub fn enable_rows(g: &GpuDevice, m_max: usize) -> anyhow::Result<()> {
        let norm = g
            .alloc::<f32>(DUMP_LAYERS * m_max * DUMP_EMBD)
            .map_err(|e| anyhow::anyhow!("router_capture rows norm alloc: {e:?}"))?;
        let topk = g
            .alloc::<i32>(DUMP_LAYERS * m_max * DUMP_K)
            .map_err(|e| anyhow::anyhow!("router_capture rows topk alloc: {e:?}"))?;
        *ROW_SLOTS.lock().unwrap() = Some(RowSlots { norm, topk, m_max });
        ROWS_ENABLED.store(true, Relaxed);
        Ok(())
    }

    pub fn disable_rows() {
        ROWS_ENABLED.store(false, Relaxed);
        *ROW_SLOTS.lock().unwrap() = None;
    }

    /// Async D2D copy of the `m` f32 ffn_norm rows of layer `il` (`src` = row-major `[m*n_embd]`).
    pub fn on_ffn_input_rows(il: usize, src: &DeviceBuffer<f32>, m: usize, _g: &GpuDevice) {
        let guard = ROW_SLOTS.lock().unwrap();
        let Some(s) = guard.as_ref() else { return };
        if il >= DUMP_LAYERS || m == 0 || m > s.m_max {
            return;
        }
        let rc = unsafe {
            gpu::laiath_gpu_memcpy_d2d_async(
                (s.norm.as_mut_ptr() as *mut u8).add(il * s.m_max * DUMP_EMBD * 4),
                src.as_ptr() as *const u8,
                (m * DUMP_EMBD * 4) as i64,
            )
        };
        if rc != 0 {
            eprintln!("[router_capture] d2d norm rows il={il} m={m} rc={rc}");
        }
    }

    /// Async D2D copy of the `m` router top-16 rows of layer `il` (call after its `ffn_forward`).
    pub fn on_router_rows(il: usize, src: &DeviceBuffer<i32>, m: usize, _g: &GpuDevice) {
        let guard = ROW_SLOTS.lock().unwrap();
        let Some(s) = guard.as_ref() else { return };
        if il >= DUMP_LAYERS || m == 0 || m > s.m_max {
            return;
        }
        let rc = unsafe {
            gpu::laiath_gpu_memcpy_d2d_async(
                (s.topk.as_mut_ptr() as *mut u8).add(il * s.m_max * DUMP_K * 4),
                src.as_ptr() as *const u8,
                (m * DUMP_K * 4) as i64,
            )
        };
        if rc != 0 {
            eprintln!("[router_capture] d2d topk rows il={il} m={m} rc={rc}");
        }
    }

    /// Sync once and return the `m` captured rows of the last verify.
    pub fn read_rows(_g: &GpuDevice, m: usize) -> anyhow::Result<Vec<DumpRow>> {
        let guard = ROW_SLOTS.lock().unwrap();
        let s = guard.as_ref().ok_or_else(|| anyhow::anyhow!("router_capture rows not enabled"))?;
        anyhow::ensure!(m <= s.m_max, "router_capture read_rows m={m} > m_max={}", s.m_max);
        let rc = unsafe { gpu::laiath_gpu_sync() };
        if rc != 0 {
            anyhow::bail!("router_capture rows sync rc={rc}");
        }
        let mut norm = vec![0f32; DUMP_LAYERS * s.m_max * DUMP_EMBD];
        let mut topk = vec![0i32; DUMP_LAYERS * s.m_max * DUMP_K];
        s.norm
            .copy_to_host(&mut norm)
            .map_err(|e| anyhow::anyhow!("router_capture rows norm d2h: {e:?}"))?;
        s.topk
            .copy_to_host(&mut topk)
            .map_err(|e| anyhow::anyhow!("router_capture rows topk d2h: {e:?}"))?;
        let mut rows = Vec::with_capacity(m);
        for t in 0..m {
            let mut rn = Vec::with_capacity(DUMP_LAYERS * DUMP_EMBD);
            let mut rk = Vec::with_capacity(DUMP_LAYERS * DUMP_K);
            for il in 0..DUMP_LAYERS {
                let n0 = (il * s.m_max + t) * DUMP_EMBD;
                rn.extend_from_slice(&norm[n0..n0 + DUMP_EMBD]);
                let k0 = (il * s.m_max + t) * DUMP_K;
                rk.extend_from_slice(&topk[k0..k0 + DUMP_K]);
            }
            rows.push(DumpRow { norm: rn, topk: rk });
        }
        Ok(rows)
    }
}

#[cfg(feature = "sycl")]
pub use rows_dev::{disable_rows, enable_rows, on_ffn_input_rows, on_router_rows, read_rows};

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capture_disabled_by_default() {
        assert!(!enabled());
        assert_eq!(counts(), (0, 0));
        assert!(!streaming_taken());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dump_layout_guard_checks_all_dims() {
        assert!(dump_layout_matches(28, 2048, 16));
        assert!(!dump_layout_matches(28, 4096, 16));
        assert!(!dump_layout_matches(28, 2048, 8));
        assert!(!dump_layout_matches(27, 2048, 16));
    }

    fn row(seed: i32) -> DumpRow {
        DumpRow {
            norm: (0..DUMP_LAYERS * DUMP_EMBD).map(|i| (seed * 1000 + (i % 97) as i32) as f32).collect(),
            topk: (0..DUMP_LAYERS * DUMP_K).map(|i| seed * 100 + (i % 16) as i32).collect(),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capture_dump_record_roundtrip() {
        assert_eq!(REC_BYTES, 231112);
        let mut w = DumpWriter::new(Vec::<u8>::new());
        w.begin_sequence(7).unwrap();
        let r = row(3);
        w.write_record(42, &r).unwrap();
        let bytes = w.into_inner();
        assert_eq!(bytes.len(), 8 + REC_BYTES);
        assert_eq!(&bytes[..4], &SEQ_TAG.to_le_bytes());
        let d = read_dump(&bytes[..]).unwrap();
        assert_eq!(d.seqs.len(), 1);
        assert_eq!(d.seqs[0].index, 7);
        let rec = &d.seqs[0].records[0];
        assert_eq!(rec.pos, 42);
        assert_eq!(rec.topk, r.topk[DUMP_K..].to_vec());
        assert_eq!(rec.norm, r.norm);
        // positive control: a record before any marker is refused
        assert!(read_dump(&bytes[8..]).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capture_dump_keeps_accepted_rows_only() {
        let buffered: Vec<DumpRow> = (0..7).map(row).collect();
        let mut w = DumpWriter::new(Vec::<u8>::new());
        for (seq, pos_start) in [(0u32, 10u32), (1, 50)] {
            w.begin_sequence(seq).unwrap();
            w.write_round(&buffered, pos_start, 3).unwrap();
        }
        let bytes = w.into_inner();
        assert_eq!(bytes.len(), 2 * (8 + 4 * REC_BYTES));
        let d = read_dump(&bytes[..]).unwrap();
        assert_eq!(d.seqs.len(), 2);
        assert_eq!(d.n_records(), 8);
        for (s, pos0) in d.seqs.iter().zip([10u32, 50]) {
            assert_eq!(s.records.len(), 4);
            let pos: Vec<u32> = s.records.iter().map(|r| r.pos).collect();
            assert_eq!(pos, vec![pos0, pos0 + 1, pos0 + 2, pos0 + 3]);
            // rows 0..=3 kept, rows 4..7 (rejected) dropped
            assert_eq!(s.records[3].norm, buffered[3].norm);
        }
        assert!(d.monotonic() && d.contiguous());
        assert!(d.summary_line().ends_with("monotonic=1 contiguous=1"));
        // gap sub-case: positions 10, 12 -> monotonic but not contiguous
        let mut g = DumpWriter::new(Vec::<u8>::new());
        g.begin_sequence(0).unwrap();
        g.write_record(10, &buffered[0]).unwrap();
        g.write_record(12, &buffered[1]).unwrap();
        let gd = read_dump(&g.into_inner()[..]).unwrap();
        assert!(gd.monotonic());
        assert!(!gd.contiguous());
        assert!(gd.summary_line().ends_with("monotonic=1 contiguous=0"));
    }
}
