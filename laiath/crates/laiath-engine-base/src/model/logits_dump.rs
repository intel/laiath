// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Env-gated writer of full-vocab pre-sampler logits rows (C-LOGITS).
//!
//! `LAIATH_DUMP_LOGITS=<dir>` turns it on; `LAIATH_DUMP_LOGITS_MODE=ids` keeps
//! only the index lines (no row bytes). Unset or empty: no file, no work.
//! Files: `<dir>/logits.bin` (little-endian f32 rows back to back) and
//! `<dir>/logits.jsonl` (one line per row).
//!
//! `dump_decode_logits_dbg` in the engine was considered and rejected (top-5
//! only, hard-coded Qwen ids, chosen token unknown at its call site).

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

struct Inner {
    bin: File,
    idx: File,
    rows: u64,
    warned: bool,
}

pub struct LogitsDump {
    ids_only: bool,
    inner: Mutex<Inner>,
}

impl LogitsDump {
    /// Process-wide instance from the environment, read once.
    pub fn from_env() -> Option<&'static LogitsDump> {
        static CELL: OnceLock<Option<LogitsDump>> = OnceLock::new();
        CELL.get_or_init(|| {
            let dir = laiath_diag::diag_env!("LAIATH_DUMP_LOGITS").ok()?;
            if dir.is_empty() {
                return None;
            }
            let ids_only = laiath_diag::diag_env!("LAIATH_DUMP_LOGITS_MODE")
                .map(|m| m == "ids")
                .unwrap_or(false);
            match LogitsDump::open(Path::new(&dir), ids_only) {
                Ok(d) => Some(d),
                Err(e) => {
                    tracing::warn!("LAIATH_DUMP_LOGITS: cannot open {dir}: {e}");
                    None
                }
            }
        })
        .as_ref()
    }

    /// True when the dump is on and writes full rows.
    pub fn full_mode_on() -> bool {
        Self::from_env().is_some_and(|d| !d.ids_only)
    }

    /// True when this dump writes full rows (not ids-only).
    pub fn writes_rows(&self) -> bool {
        !self.ids_only
    }

    pub fn open(dir: &Path, ids_only: bool) -> io::Result<LogitsDump> {
        std::fs::create_dir_all(dir)?;
        Ok(LogitsDump {
            ids_only,
            inner: Mutex::new(Inner {
                bin: File::create(dir.join("logits.bin"))?,
                idx: File::create(dir.join("logits.jsonl"))?,
                rows: 0,
                warned: false,
            }),
        })
    }

    /// `pos` = absolute index of the last token the forward consumed.
    pub fn write_row(&self, phase: Phase, seq: u64, pos: usize, row: &[f32], chosen: u32) {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let full = !self.ids_only && !row.is_empty();
        let phase_s = match phase {
            Phase::Prefill => "prefill",
            Phase::Decode => "decode",
        };
        let (row_s, n_vocab) = if full {
            (g.rows.to_string(), row.len())
        } else {
            ("null".to_string(), 0)
        };
        let line = format!(
            "{{\"phase\":\"{phase_s}\",\"seq\":{seq},\"pos\":{pos},\"row\":{row_s},\"n_vocab\":{n_vocab},\"chunk\":null,\"chosen\":{chosen}}}\n"
        );
        let res = (|| -> io::Result<()> {
            if full {
                let mut buf = Vec::with_capacity(row.len() * 4);
                for v in row {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                g.bin.write_all(&buf)?;
                g.bin.flush()?;
            }
            g.idx.write_all(line.as_bytes())?;
            g.idx.flush()
        })();
        match res {
            Ok(()) => {
                if full {
                    g.rows += 1;
                }
            }
            Err(e) => {
                if !g.warned {
                    g.warned = true;
                    tracing::warn!("LAIATH_DUMP_LOGITS: write failed: {e}");
                }
            }
        }
    }
}

/// Free function form of [`LogitsDump::full_mode_on`].
pub fn full_mode_on() -> bool {
    LogitsDump::full_mode_on()
}
