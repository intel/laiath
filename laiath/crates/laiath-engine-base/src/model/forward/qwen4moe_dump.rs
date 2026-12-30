// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe per-layer hidden-state dump (`LAIATH_DUMP_HIDDEN=<dir>`; multicard plan 6.1, C-DUMP, R13).
//!
//! Per forward call (one decode step, or one prefill / verify body chunk) and per layer `l` the forward writes
//! three f32 tensors for the call's `m` rows:
//!   `mixer` `[m, hidden]`  mixer output (`buf.attn_out`),
//!   `moe`   `[m, hidden]`  MoE output (decode `buf.moe_accum`, prefill `s.block_out`),
//!   `res`   `[m, 4, hidden]` the four HC residual streams after layer `l`'s MoE output was combined into them
//!           (the next layer's step-A COMBINE; for `l = n_layers - 1` the head COMBINE). The head collapse
//!           (down/up mix) is NOT applied: layer 39 has the same shape as every other layer.
//! Files: `<dir>/rank<r>/l<LL>.<tensor>.f32`, appended per call; one `<dir>/index.jsonl` with rows
//! `{call, rank, layer, tensor, pos0, m, file, offset, n}` (`file` relative to `<dir>`, `offset` in bytes, `n` in f32).
//! One shared writer serves the single-card forward (rank 0) and the 2-card forward (WP4). Unset variable:
//! [`DumpWriter::global`] is `None`, the forward does no sync, no allocation and no copy.

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

struct Inner {
    index: File,
    /// Bytes already written per data file (relative path -> length): the next row's `offset`.
    lens: HashMap<PathBuf, u64>,
}

/// Appends dump rows under one directory. Thread-safe (two card threads may share one writer).
pub struct DumpWriter {
    dir: PathBuf,
    calls: AtomicU64,
    inner: Mutex<Inner>,
}

impl DumpWriter {
    /// Writer over `dir` (created if absent). `index.jsonl` is truncated.
    pub fn new(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir).with_context(|| format!("dump dir {}", dir.display()))?;
        let index = File::create(dir.join("index.jsonl")).context("dump index.jsonl")?;
        Ok(Self { dir: dir.to_path_buf(), calls: AtomicU64::new(0), inner: Mutex::new(Inner { index, lens: HashMap::new() }) })
    }

    /// Writer from `LAIATH_DUMP_HIDDEN` (read through `diag_env!`), `None` when unset or empty.
    pub fn from_env() -> Option<Self> {
        let dir = laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok().filter(|d| !d.is_empty())?;
        match Self::new(Path::new(&dir)) {
            Ok(w) => {
                eprintln!("[qwen4moe_dump] LAIATH_DUMP_HIDDEN={dir}");
                Some(w)
            }
            Err(e) => {
                eprintln!("[qwen4moe_dump] disabled: {e:#}");
                None
            }
        }
    }

    /// The process-wide writer of the single-card forward, built once from the environment.
    pub fn global() -> Option<&'static DumpWriter> {
        static G: std::sync::OnceLock<Option<DumpWriter>> = std::sync::OnceLock::new();
        G.get_or_init(Self::from_env).as_ref()
    }

    /// Next call id (0, 1, ...): one per decode step / body chunk.
    pub fn begin_call(&self) -> u64 {
        self.calls.fetch_add(1, Ordering::Relaxed)
    }

    /// Id of the most recent [`Self::begin_call`] (0 before any call): the single-card prefill head dump belongs to
    /// the chunk whose `run_chunk` just ran.
    pub fn last_call(&self) -> u64 {
        self.calls.load(Ordering::Relaxed).saturating_sub(1)
    }

    /// Append `data` (f32, `n = data.len()`) as the rows of `tensor` of `layer`.
    #[allow(clippy::too_many_arguments)]
    pub fn write_host(&self, call: u64, rank: usize, layer: usize, tensor: &str, pos0: usize, m: usize, data: &[f32]) -> Result<()> {
        let rel = PathBuf::from(format!("rank{rank}")).join(format!("l{layer:02}.{tensor}.f32"));
        let mut g = self.inner.lock().map_err(|_| anyhow::anyhow!("dump writer poisoned"))?;
        let offset = g.lens.get(&rel).copied().unwrap_or_default();
        let abs = self.dir.join(&rel);
        if let Some(p) = abs.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut f = OpenOptions::new().create(true).append(true).open(&abs).with_context(|| format!("dump {}", abs.display()))?;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        f.write_all(&bytes)?;
        g.lens.insert(rel.clone(), offset + bytes.len() as u64);
        let mut row = serde_json::Map::new();
        row.insert("call".to_string(), serde_json::Value::from(call));
        row.insert("rank".to_string(), serde_json::Value::from(rank));
        row.insert("layer".to_string(), serde_json::Value::from(layer));
        row.insert("tensor".to_string(), serde_json::Value::from(tensor));
        row.insert("pos0".to_string(), serde_json::Value::from(pos0));
        row.insert("m".to_string(), serde_json::Value::from(m));
        row.insert("file".to_string(), serde_json::Value::from(rel.to_string_lossy().replace('\\', "/")));
        row.insert("offset".to_string(), serde_json::Value::from(offset));
        row.insert("n".to_string(), serde_json::Value::from(data.len()));
        let row = serde_json::Value::Object(row);
        writeln!(g.index, "{row}")?;
        g.index.flush()?;
        Ok(())
    }

    /// Drain the device queue, copy `n` f32 from `device_ptr` to the host and append them (see [`Self::write_host`]).
    #[cfg(feature = "sycl")]
    #[allow(clippy::too_many_arguments)]
    pub fn write(&self, call: u64, rank: usize, layer: usize, tensor: &str, pos0: usize, m: usize, device_ptr: *const f32, n: usize) -> Result<()> {
        let nbytes = n.checked_mul(4).and_then(|b| i64::try_from(b).ok()).ok_or_else(|| anyhow::anyhow!("qwen4moe dump size overflow layer {layer} {tensor} n={n}"))?;
        let mut host = vec![0.0f32; n];
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_sync();
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(host.as_mut_ptr() as *mut u8, device_ptr as *const u8, nbytes)
        };
        if rc != 0 {
            anyhow::bail!("qwen4moe dump d2h layer {layer} {tensor} failed rc={rc}");
        }
        self.write_host(call, rank, layer, tensor, pos0, m, &host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn two_calls_round_trip_with_index() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../.laiath/tmp/run")
            .join(format!("qwen4moe_dump_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let w = DumpWriter::new(&dir).unwrap();
        let c0 = w.begin_call();
        let c1 = w.begin_call();
        assert_eq!((c0, c1), (0, 1));
        let a: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..4).map(|i| 100.0 + i as f32).collect();
        w.write_host(c0, 0, 3, "mixer", 0, 3, &a).unwrap();
        w.write_host(c1, 0, 3, "mixer", 3, 2, &b).unwrap();
        w.write_host(c1, 1, 39, "res", 3, 1, &b).unwrap();

        let rows: Vec<serde_json::Value> = std::fs::read_to_string(dir.join("index.jsonl")).unwrap()
            .lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["file"], "rank0/l03.mixer.f32");
        assert_eq!((rows[0]["call"].as_u64(), rows[0]["offset"].as_u64(), rows[0]["n"].as_u64()), (Some(0), Some(0), Some(6)));
        assert_eq!((rows[1]["call"].as_u64(), rows[1]["offset"].as_u64(), rows[1]["n"].as_u64()), (Some(1), Some(24), Some(4)));
        assert_eq!((rows[1]["pos0"].as_u64(), rows[1]["m"].as_u64()), (Some(3), Some(2)));
        assert_eq!(rows[2]["file"], "rank1/l39.res.f32");
        assert_eq!(rows[2]["rank"], 1);
        assert_eq!(rows[2]["offset"], 0);

        let raw = std::fs::read(dir.join("rank0/l03.mixer.f32")).unwrap();
        let got: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let want: Vec<f32> = a.iter().chain(b.iter()).copied().collect();
        assert_eq!(got, want);
        // positive control: reading at the wrong offset does not give call 1's rows
        assert_ne!(&got[0..4], &want[6..10]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
