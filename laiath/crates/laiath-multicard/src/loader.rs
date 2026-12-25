// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Rank-local weight load (WP3a, C-RANKFILE). `prepare_rank_files` runs on the control thread (RT-49); `load_rank`
//! runs on a bound worker thread: it opens the prepared shard-1 path (no write) and calls the unchanged
//! `ModelWeights::load`. Under a bound context every allocation is device USM (plan 5.4): nothing here writes a
//! loaded buffer through a host pointer, and a device-only arena failure is reported, never retried in shared memory.

use std::path::Path;

use anyhow::{Context, Result};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

use crate::shard::{nbytes, ShardSpec};

pub use crate::rankfile::prepare_rank_files;

/// Tensors that stay on the host (`token_embd` = `token_embd_cpu`, the PLE table); everything else is uploaded.
fn is_host_table(name: &str) -> bool {
    name == "token_embd.weight" || name == "per_layer_token_embd.weight"
}

/// Sum of the rank file's device-resident tensor bytes (file sizes, shard 1; the loader exposes no per-load
/// delta of `GpuDevice::global_mem_size` or of the weight arenas, and the hc Q8 -> BF16 widening is not counted).
fn device_bytes_of(g: &GgufFile) -> u64 {
    g.tensors.iter().filter(|t| !is_host_table(&t.name)).filter_map(|t| nbytes(t.dtype, &t.dims).ok()).map(|n| n as u64).sum()
}

/// Loads the prepared rank file `prepared_path` (shard 1 from `prepare_rank_files`) onto `gpu` (the worker's bound view).
/// Prints `MC-LOAD rank=<r> device_bytes=<n> experts=<local experts>` after the load.
pub fn load_rank(prepared_path: &Path, spec: &ShardSpec, gpu: &GpuDevice) -> Result<ModelWeights> {
    let rank = spec.rank;
    let gguf = GgufFile::open(prepared_path).with_context(|| format!("open rank file {}", prepared_path.display()))?;
    let device_bytes = device_bytes_of(&gguf);
    let loaded = ModelWeights::load(&gguf, gpu).and_then(|mut w| {
        w.convert_layers_q8_to_soa(gpu)?;
        Ok(w)
    });
    match loaded {
        Ok(w) => {
            println!("MC-LOAD rank={rank} device_bytes={device_bytes} experts={}", spec.experts.len());
            Ok(w)
        }
        Err(e) => {
            if format!("{e:#}").to_ascii_lowercase().contains("alloc") {
                println!("MC-LOAD rank={rank} error=alloc bytes={device_bytes}");
            }
            Err(e.context(format!("rank {rank}: load {}", prepared_path.display())))
        }
    }
}
