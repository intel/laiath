// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe PLE table row reader over the SSD (`per_layer_token_embd.weight` rows, never mapped).
//!
//! `PleSsdRows` serves the rows of the table with positioned, sector-aligned reads (O_DIRECT where the
//! platform has it) and keeps a bounded CLOCK `RowCache` of recently used rows. Contract C-SRC / C-SSDROWS
//! (plan.md section 7): `rows(ids_sorted_unique)` returns bytes equal to `table[id*row_bytes..][..row_bytes]`.
//!
//! Reuse-before-new: the existing entry considered is `SsdIoPool::read_batch` (`ssd_io_pool.rs:163`); it is
//! rejected because its jobs are expert `ReadJob`s over `LayerFiles` / `CombinedHeader`, not byte rows of one file.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// O_DIRECT sector size (read offsets and lengths are multiples of it).
const SECTOR: u64 = 4096;
/// A merged read spans at most this many bytes.
const MAX_SPAN: u64 = 64 * 1024;
/// Scoped read threads are used only from this many spans on.
const PAR_MIN_SPANS: usize = 8;
const DEFAULT_THREADS: usize = 8;

/// One merged read: `[start, end)` file bytes (sector multiples) and the rows (id, file offset) it serves.
struct Span {
    start: u64,
    end: u64,
    rows: Vec<(i32, u64)>,
}

/// Bounded CLOCK cache of whole rows (slab of `cap * row_bytes`). Behind one `Mutex` in `PleSsdRows`.
struct RowCache {
    row_bytes: usize,
    cap: usize,
    slab: Vec<u8>,
    /// Row id held by each slot, -1 empty.
    slot_id: Vec<i32>,
    referenced: Vec<bool>,
    index: HashMap<i32, usize>,
    hand: usize,
}

impl RowCache {
    fn new(row_bytes: usize, cap: usize) -> Self {
        Self {
            row_bytes,
            cap,
            slab: vec![0u8; cap * row_bytes],
            slot_id: vec![-1; cap],
            referenced: vec![false; cap],
            index: HashMap::new(),
            hand: 0,
        }
    }

    /// Copy the cached row `id` into `out` and mark it referenced; false on a miss.
    fn get(&mut self, id: i32, out: &mut [u8]) -> bool {
        match self.index.get(&id) {
            Some(&s) => {
                out.copy_from_slice(&self.slab[s * self.row_bytes..(s + 1) * self.row_bytes]);
                self.referenced[s] = true;
                true
            }
            None => false,
        }
    }

    /// Insert-if-absent (RT-41): a racing duplicate read finds the id present and does nothing.
    fn insert(&mut self, id: i32, row: &[u8]) {
        if self.cap == 0 || self.index.contains_key(&id) {
            return;
        }
        // CLOCK sweep: take an empty or unreferenced slot, clearing reference bits on the way (<= 2 * cap steps).
        let s = loop {
            let s = self.hand;
            self.hand = (self.hand + 1) % self.cap;
            if self.slot_id[s] < 0 || !self.referenced[s] {
                break s;
            }
            self.referenced[s] = false;
        };
        let old = self.slot_id[s];
        if old >= 0 && self.index.get(&old) == Some(&s) {
            self.index.remove(&old);
        }
        self.slab[s * self.row_bytes..(s + 1) * self.row_bytes].copy_from_slice(row);
        self.slot_id[s] = id;
        self.referenced[s] = false;
        self.index.insert(id, s);
    }
}

/// Positioned read of up to `buf.len()` bytes at `off`; short counts are possible.
#[cfg(unix)]
fn pread(file: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, off)
}

#[cfg(windows)]
fn pread(file: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, off)
}

/// Sector-aligned row reader of one table inside a file (`base` = byte offset of row 0).
pub struct PleSsdRows {
    file: File,
    base: u64,
    row_bytes: usize,
    n_rows: u64,
    file_len: u64,
    threads: usize,
    cache: Mutex<RowCache>,
    reads: AtomicU64,
    bytes: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    read_us: AtomicU64,
    ran: AtomicBool,
}

impl PleSsdRows {
    /// `direct = true` opens with O_DIRECT / NO_BUFFERING and fails (naming the path and the OS error) when
    /// the open fails; there is no buffered fallback. `direct = false` is for tests (tmpfs has no O_DIRECT).
    /// Reads `LAIATH_QWEN4MOE_PLE_SSD_THREADS` (default 8, 1 = inline) once.
    pub fn open(path: &Path, base: u64, row_bytes: usize, n_rows: u64, cache_bytes: usize, direct: bool) -> Result<Self, String> {
        let threads = std::env::var("LAIATH_QWEN4MOE_PLE_SSD_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_THREADS);
        Self::open_with_threads(path, base, row_bytes, n_rows, cache_bytes, direct, threads)
    }

    pub(crate) fn open_with_threads(
        path: &Path,
        base: u64,
        row_bytes: usize,
        n_rows: u64,
        cache_bytes: usize,
        direct: bool,
        threads: usize,
    ) -> Result<Self, String> {
        if row_bytes == 0 {
            return Err("ple ssd: row_bytes is 0".to_string());
        }
        let mut oo = std::fs::OpenOptions::new();
        oo.read(true);
        if direct {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            {
                use std::os::unix::fs::OpenOptionsExt;
                const O_DIRECT: i32 = 0o40000;
                oo.custom_flags(O_DIRECT);
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
                oo.custom_flags(FILE_FLAG_NO_BUFFERING);
            }
            #[cfg(not(any(all(target_os = "linux", target_arch = "x86_64"), windows)))]
            {
                return Err(format!(
                    "ple ssd: open {} (direct=true): O_DIRECT is not supported on this target",
                    path.display()
                ));
            }
        }
        let file = oo.open(path).map_err(|e| format!("ple ssd: open {} (direct={direct}): {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("ple ssd: stat {}: {e}", path.display()))?
            .len();
        let table_end = n_rows
            .checked_mul(row_bytes as u64)
            .and_then(|t| t.checked_add(base))
            .ok_or_else(|| "ple ssd: table size overflows u64".to_string())?;
        if table_end > file_len {
            return Err(format!(
                "ple ssd: table {} needs bytes up to {table_end} but the file has {file_len}",
                path.display()
            ));
        }
        Ok(Self {
            file,
            base,
            row_bytes,
            n_rows,
            file_len,
            threads: threads.max(1),
            cache: Mutex::new(RowCache::new(row_bytes, cache_bytes / row_bytes)),
            reads: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            read_us: AtomicU64::new(0),
            ran: AtomicBool::new(false),
        })
    }

    /// Merge the sorted unique `ids` into sector-aligned spans of at most `MAX_SPAN` bytes.
    fn spans(&self, ids: &[i32]) -> Vec<Span> {
        let rb = self.row_bytes as u64;
        let mut out: Vec<Span> = Vec::new();
        for &id in ids {
            let off = self.base + id as u64 * rb;
            let start = off / SECTOR * SECTOR;
            let end = (off + rb).div_ceil(SECTOR) * SECTOR;
            if let Some(last) = out.last_mut() {
                if start <= last.end && end.max(last.end) - last.start <= MAX_SPAN {
                    last.end = last.end.max(end);
                    last.rows.push((id, off));
                    continue;
                }
            }
            out.push(Span { start, end, rows: vec![(id, off)] });
        }
        out
    }

    /// Read one span and return its rows. A short read is accepted only at EOF and only when it still covers
    /// every row of the span (RT-40); nothing is padded or read beyond EOF.
    fn read_span(&self, span: &Span) -> Result<Vec<(i32, Vec<u8>)>, String> {
        let len = (span.end - span.start) as usize;
        let mut raw = vec![0u8; len + SECTOR as usize];
        let al = raw.as_ptr().align_offset(SECTOR as usize);
        let buf = &mut raw[al..al + len];
        let mut filled = 0usize;
        while filled < len {
            let offset = span.start + filled as u64;
            if offset >= self.file_len {
                break;
            }
            match pread(&self.file, &mut buf[filled..], offset) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("ple ssd: read at {offset} len {}: {e}", len - filled)),
            }
        }
        let rb = self.row_bytes as u64;
        let need = span.rows.iter().map(|&(_, off)| off + rb).max().unwrap_or(span.start) - span.start;
        if (filled as u64) < need {
            return Err(format!(
                "ple ssd: short read at {} filled {filled} of {need} needed bytes (file length {})",
                span.start, self.file_len
            ));
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(filled as u64, Ordering::Relaxed);
        Ok(span
            .rows
            .iter()
            .map(|&(id, off)| {
                let o = (off - span.start) as usize;
                (id, buf[o..o + self.row_bytes].to_vec())
            })
            .collect())
    }

    /// Row bytes of the strictly ascending unique `ids_sorted_unique`; cache hits are copied out under the
    /// lock, misses are read without it and inserted afterwards.
    pub fn rows(&self, ids_sorted_unique: &[i32]) -> Result<HashMap<i32, Vec<u8>>, String> {
        for &id in ids_sorted_unique {
            if id < 0 || id as u64 >= self.n_rows {
                return Err(format!("ple row {id} outside the table ({} rows)", self.n_rows));
            }
        }
        self.ran.store(true, Ordering::Relaxed);
        let mut out: HashMap<i32, Vec<u8>> = HashMap::with_capacity(ids_sorted_unique.len());
        let mut missing: Vec<i32> = Vec::new();
        {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            for &id in ids_sorted_unique {
                let mut row = vec![0u8; self.row_bytes];
                if cache.get(id, &mut row) {
                    out.insert(id, row);
                } else {
                    missing.push(id);
                }
            }
        }
        self.hits.fetch_add((ids_sorted_unique.len() - missing.len()) as u64, Ordering::Relaxed);
        self.misses.fetch_add(missing.len() as u64, Ordering::Relaxed);
        if missing.is_empty() {
            return Ok(out);
        }

        let spans = self.spans(&missing);
        let t0 = Instant::now();
        let mut fetched: Vec<(i32, Vec<u8>)> = Vec::with_capacity(missing.len());
        if self.threads > 1 && spans.len() >= PAR_MIN_SPANS {
            let n = self.threads.min(spans.len());
            let chunk = spans.len().div_ceil(n);
            #[allow(clippy::type_complexity)] // per-thread result shape is read once, at the join
            let results: Vec<Result<Vec<(i32, Vec<u8>)>, String>> = std::thread::scope(|sc| {
                let hs: Vec<_> = spans
                    .chunks(chunk)
                    .map(|part| {
                        sc.spawn(move || {
                            let mut v = Vec::new();
                            for s in part {
                                v.extend(self.read_span(s)?);
                            }
                            Ok(v)
                        })
                    })
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err("ple ssd: read thread panicked".to_string())))
                    .collect()
            });
            for r in results {
                fetched.extend(r?);
            }
        } else {
            for s in &spans {
                fetched.extend(self.read_span(s)?);
            }
        }
        self.read_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);

        {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            for (id, row) in &fetched {
                cache.insert(*id, row);
            }
        }
        out.extend(fetched);
        Ok(out)
    }

    /// Misses counted since the last stats line (a delta read for per-call miss accounting).
    pub fn miss_count(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// `[ple_ssd] stats ...` line; resets the counters. `None` when no `rows()` call ran since the last take.
    pub fn take_stats_line(&self) -> Option<String> {
        if !self.ran.swap(false, Ordering::Relaxed) {
            return None;
        }
        let cache_rows = self.cache.lock().unwrap_or_else(|p| p.into_inner()).index.len();
        Some(format!(
            "[ple_ssd] stats reads={} bytes={} hits={} misses={} cache_rows={} read_us_total={}",
            self.reads.swap(0, Ordering::Relaxed),
            self.bytes.swap(0, Ordering::Relaxed),
            self.hits.swap(0, Ordering::Relaxed),
            self.misses.swap(0, Ordering::Relaxed),
            cache_rows,
            self.read_us.swap(0, Ordering::Relaxed),
        ))
    }

    /// Test probes: (hits, misses, cached rows, slab bytes).
    #[cfg(test)]
    fn probe(&self) -> (u64, u64, usize, usize) {
        let c = self.cache.lock().unwrap();
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed), c.index.len(), c.slab.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::arch::qwen4moe_ple::{gather_rows_batched, PLE_N_HEADS};
    use std::path::PathBuf;
    use std::sync::Arc;

    const HD: usize = 128;
    /// IQ4_NL row of 128 elements: 4 blocks of 18 bytes.
    const RB: usize = 72;

    fn tmp_file(name: &str, base: usize, table: &[u8]) -> PathBuf {
        let dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/run"));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("ple_ssd_{name}_{}.bin", std::process::id()));
        let mut bytes = vec![0xA5u8; base];
        bytes.extend_from_slice(table);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    /// Synthetic IQ4_NL table (finite f16 scale high byte 0x3c at `i % 18 == 1`).
    fn synth(n_rows: usize) -> Vec<u8> {
        let mut t = vec![0u8; n_rows * RB];
        let mut x = 0x9e37_79b9u32;
        for (i, b) in t.iter_mut().enumerate() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (x >> 24) as u8;
            if i % 18 == 1 {
                *b = 0x3c;
            }
        }
        t
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    fn want(table: &[u8], id: i32) -> &[u8] {
        &table[id as usize * RB..(id as usize + 1) * RB]
    }

    fn check_rows(got: &HashMap<i32, Vec<u8>>, ids: &[i32], table: &[u8]) {
        assert_eq!(got.len(), ids.len());
        for &id in ids {
            assert_eq!(got[&id].as_slice(), want(table, id), "row {id}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ssd_rows_equal_mmap_gather() {
        let n = 5000usize;
        let table = synth(n);
        let path = tmp_file("gather", 0, &table);
        for threads in [1usize, 8] {
            let ssd = PleSsdRows::open_with_threads(&path, 0, RB, n as u64, 1 << 20, false, threads).unwrap();
            let mut rng = Lcg(7 + threads as u64);
            for set in 0..50 {
                // 24 ids, one per 200-row band (14,400 B apart): every id is its own non-adjacent span.
                let mut ids: Vec<i32> = (0..24).map(|j| (j * 200 + (rng.next() % 100) as usize) as i32).collect();
                ids.sort_unstable();
                ids.dedup();
                let got = ssd.rows(&ids).unwrap();
                check_rows(&got, &ids, &table);

                // gather_rows_batched over a table holding only the fetched rows is bit-equal to the full table.
                let mut sparse = vec![0u8; n * RB];
                for (&id, row) in &got {
                    sparse[id as usize * RB..(id as usize + 1) * RB].copy_from_slice(row);
                }
                let tok: Vec<[i32; PLE_N_HEADS]> = (0..4)
                    .map(|t| {
                        let mut a = [0i32; PLE_N_HEADS];
                        for (k, v) in a.iter_mut().enumerate() {
                            *v = ids[(t * 5 + k * 3 + set) % ids.len()];
                        }
                        a
                    })
                    .collect();
                let mut o_full = vec![0f32; tok.len() * HD * PLE_N_HEADS];
                let mut o_ssd = vec![0f32; o_full.len()];
                gather_rows_batched(&table, RB, HD, &tok, &mut o_full).unwrap();
                gather_rows_batched(&sparse, RB, HD, &tok, &mut o_ssd).unwrap();
                let b = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
                assert_eq!(b(&o_full), b(&o_ssd), "threads {threads} set {set}");
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ssd_rows_sector_crossing_and_eviction() {
        let n = 300usize;
        let base = 192usize;
        let table = synth(n);
        let path = tmp_file("cross", base, &table);
        assert_ne!((base + n * RB) % 4096, 0, "table must end inside a sector");
        let last = n as i32 - 1;
        let sets: Vec<Vec<i32>> = vec![
            vec![last],
            vec![last - 1],
            vec![last - 2],
            vec![0],
            vec![0, 1, last - 2, last - 1, last],
            vec![53, 54, 55, 56],
            (0..n as i32).collect(),
        ];
        // ids 53..=55 sit around the first 4096 boundary: base + 54*72 = 4080 .. 4152.
        assert!(base + 54 * RB < 4096 && base + 55 * RB > 4096);
        for cache_bytes in [0usize, 3 * RB, 1 << 20] {
            let ssd = PleSsdRows::open_with_threads(&path, base as u64, RB, n as u64, cache_bytes, false, 4).unwrap();
            let slab0 = ssd.probe().3;
            assert_eq!(slab0, (cache_bytes / RB) * RB);
            for _ in 0..2 {
                for ids in &sets {
                    check_rows(&ssd.rows(ids).unwrap(), ids, &table);
                    let (_, _, cached, slab) = ssd.probe();
                    assert_eq!(slab, slab0, "slab bytes constant");
                    assert!(cached <= cache_bytes / RB, "cache_rows {cached} <= capacity");
                }
            }
        }
        // hits / misses are counted.
        let ssd = PleSsdRows::open_with_threads(&path, base as u64, RB, n as u64, 1 << 20, false, 1).unwrap();
        ssd.rows(&[5, 9]).unwrap();
        assert_eq!((ssd.probe().0, ssd.probe().1), (0, 2));
        ssd.rows(&[5, 9, 11]).unwrap();
        assert_eq!((ssd.probe().0, ssd.probe().1), (2, 3));
        let line = ssd.take_stats_line().expect("rows ran");
        assert!(line.starts_with("[ple_ssd] stats reads=") && line.contains(" hits=2 misses=3 cache_rows=3 "), "{line}");
        assert!(ssd.take_stats_line().is_none(), "None without rows() since the last take");
        // EOF (RT-40): a table larger than the file is refused.
        let e = PleSsdRows::open_with_threads(&path, base as u64, RB, n as u64 + 1, 0, false, 1).err().expect("open past EOF");
        assert!(e.contains("needs bytes"), "{e}");
        // Range (RT-44).
        for bad in [-1i32, n as i32] {
            let e = ssd.rows(&[bad]).unwrap_err();
            assert!(e.contains("outside the table"), "{e}");
        }
        std::fs::remove_file(&path).ok();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ssd_rows_equal_mmap_real_shard() {
        let Ok(gguf_path) = std::env::var("LAIATH_Q4M_PLE_GGUF") else {
            eprintln!("SKIP: ssd_rows_equal_mmap_real_shard LAIATH_Q4M_PLE_GGUF is unset");
            return;
        };
        let gguf = crate::model::gguf::GgufFile::open(&gguf_path).expect("open gguf");
        let info = gguf
            .tensor_info(super::super::qwen4moe_ple::Qwen4MoePle::TENSOR)
            .expect("per_layer_token_embd.weight in this shard")
            .clone();
        let (path, base) = gguf.tensor_location(&info);
        let path = path.to_path_buf();
        let n_rows = info.dims[1];
        let ssd = PleSsdRows::open(&path, base, RB, n_rows, 8 << 20, true).expect("O_DIRECT open");
        let f = File::open(&path).unwrap();
        // SAFETY: read-only map of a model file nobody writes during the test.
        let mm = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let table = &mm[base as usize..base as usize + n_rows as usize * RB];
        let mut rng = Lcg(42);
        let mut ids: Vec<i32> = (0..4096).map(|_| (rng.next() % n_rows) as i32).collect();
        ids.extend([0, n_rows as i32 - 3, n_rows as i32 - 2, n_rows as i32 - 1]);
        ids.sort_unstable();
        ids.dedup();
        for chunk in ids.chunks(256) {
            let got = ssd.rows(chunk).unwrap();
            for &id in chunk {
                assert_eq!(got[&id].as_slice(), &table[id as usize * RB..(id as usize + 1) * RB], "row {id}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ssd_rows_concurrent_eviction() {
        let n = 16_500usize;
        let table = Arc::new(synth(n));
        let path = tmp_file("conc", 0, &table);
        for (cap_rows, universe) in [(3usize, 32usize), (64, 128)] {
            let ssd = Arc::new(PleSsdRows::open_with_threads(&path, 0, RB, n as u64, cap_rows * RB, false, 8).unwrap());
            let hs: Vec<_> = (0..8u64)
                .map(|t| {
                    let ssd = Arc::clone(&ssd);
                    let table = Arc::clone(&table);
                    std::thread::spawn(move || {
                        let mut rng = Lcg(1000 + t * 31 + cap_rows as u64);
                        for _ in 0..500 {
                            let want_n = 8 + (rng.next() % 9) as usize;
                            let mut pool: Vec<i32> = (0..universe).map(|k| (k * 128 + 5) as i32).collect();
                            for i in 0..want_n {
                                let j = i + (rng.next() as usize) % (pool.len() - i);
                                pool.swap(i, j);
                            }
                            let mut ids = pool[..want_n].to_vec();
                            ids.sort_unstable();
                            let got = ssd.rows(&ids).unwrap();
                            check_rows(&got, &ids, &table);
                            assert!(ssd.probe().2 <= cap_rows, "cache_rows <= capacity");
                        }
                    })
                })
                .collect();
            for h in hs {
                assert!(h.join().is_ok(), "joined thread panicked");
            }
            assert!(ssd.probe().2 <= cap_rows);
        }
        std::fs::remove_file(&path).ok();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ssd_rows_direct_open_error() {
        let dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/run"));
        let p = dir.join(format!("ple_ssd_missing_{}.bin", std::process::id()));
        let os = File::open(&p).unwrap_err().to_string();
        let e = PleSsdRows::open(&p, 0, RB, 10, 0, true).err().expect("missing path must fail");
        assert!(e.contains(&p.display().to_string()), "{e}");
        assert!(e.contains(&os), "OS error text `{os}` in `{e}`");
    }
}
