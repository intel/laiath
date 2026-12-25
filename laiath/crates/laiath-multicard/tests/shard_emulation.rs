// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP3c: shard math on one card. A reduced 4-layer qwen4moe model (layers 0-3 = GDN GDN GDN FA, written by
//! `rankfile::ensure(.., layers: Some(4))`) runs (a) as world 1 through the unchanged single-card
//! `prefill_qwen4moe` / `decode_step_qwen4moe` and (b) as world 2 through the sharded forward with both ranks on
//! card 0 (`Transport::Loopback`, `--cards 0,0`). Both runs write the C-DUMP tree (`LAIATH_DUMP_HIDDEN`); rank 0's
//! `mixer` / `moe` tensors (already all-reduced) and the final logits are compared per tensor. PROXY: with both
//! ranks on one card the only difference is reduction-order noise, so cosine must be >= 0.99999.
//!
//! The dump writer is process-global (one `index.jsonl`), so the reference run goes first and the index rows
//! before the line count taken after it belong to the reference; the rest to the 2-rank run. One fixture runs
//! both once for the four tests (`--test-threads=1`, one process).
//!
//! Env: `MC_MODEL_DIR` (model directory, panics when unset), `MC_CACHE_DIR` (rank-file cache and dump root, panics
//! when unset: the box root disk is small, nothing is written under HOME).
#![cfg(feature = "sycl")]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, ensure};
use laiath_cache::memory::BlockPool;
use laiath_engine_base::cache::{KVCacheCoordinator, Session};
use laiath_engine_base::model::forward::qwen4moe::decode_step_qwen4moe;
use laiath_engine_base::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_engine_base::model::forward_result::DecodeOpts;
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::session_cache::GpuSessionCache;
use laiath_engine_base::model::weights::{LayerType, ModelWeights};
use laiath_kernels::gpu::GpuDevice;
use laiath_multicard::control::{McConfig, McRuntime, RankBackend, RankShared, StepOpts};
use laiath_multicard::harness_cli::resolve_first_shard;
use laiath_multicard::memory::PAGE;
use laiath_multicard::rankfile;
use laiath_multicard::shard::{ModelGeometry, ShardSpec};

const LAYERS: usize = 4;
const PROMPT: usize = 64;
const DECODE: usize = 4;
const MAX_CTX: usize = 256;
const COS_MIN: f64 = 0.99999;

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is unset (shard_emulation needs the model dir and a cache dir)")))
}

/// 64 fixed pseudo-token ids (LCG), all inside the vocabulary.
fn prompt_ids() -> Vec<u32> {
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    (0..PROMPT)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            1000 + ((x >> 33) % 100_000) as u32
        })
        .collect()
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, x) in v.iter().enumerate() {
        if x.total_cmp(&v[best]).is_gt() {
            best = i;
        }
    }
    best as u32
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine over different lengths");
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 && nb == 0.0 { 1.0 } else { d / (na.sqrt() * nb.sqrt()).max(1e-300) }
}

/// Positive control: the same `a` with its second half zeroed must NOT pass the threshold (the assert binds).
fn control_fails(a: &[f32]) {
    let mut m = a.to_vec();
    let h = m.len() / 2;
    m[h..].iter_mut().for_each(|v| *v = 0.0);
    let c = cos(a, &m);
    assert!(c < COS_MIN, "mutated control still passes the threshold (cos {c}): the comparison is vacuous");
}

/// Reference: the unchanged single-card path on the world-1 reduced file. Field order = drop order.
struct Single {
    cur: Option<(Session, GpuSessionCache)>,
    weights: ModelWeights,
    gpu: GpuDevice,
}

impl Single {
    fn new(path: &Path) -> Result<Self> {
        let gguf = GgufFile::open(path).with_context(|| format!("open {}", path.display()))?;
        let gpu = GpuDevice::init().map_err(|e| anyhow!("GpuDevice::init: {e:?}"))?;
        let mut weights = ModelWeights::load(&gguf, &gpu)?;
        weights.convert_layers_q8_to_soa(&gpu)?;
        Ok(Self { cur: None, weights, gpu })
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let w = &self.weights;
        let mut session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, MAX_CTX, w.config.gdn_geometry());
        let mut gc = GpuSessionCache::from_session_standalone(&session, w, &self.gpu)?;
        gc.ensure_paged_block_capacity_self(ids.len() - 1)?;
        let r = prefill_qwen4moe(w, ids, &mut session, &self.gpu, Some(&mut gc), 0)?;
        self.cur = Some((session, gc));
        Ok(r.logits)
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        let (s, gc) = self.cur.as_mut().ok_or_else(|| anyhow!("decode before prefill"))?;
        gc.ensure_paged_block_capacity_self(s.pos)?;
        Ok(decode_step_qwen4moe(&self.weights, token, s, &self.gpu, Some(gc), DecodeOpts::default())?.logits)
    }
}

#[derive(Clone, Debug)]
struct Row {
    layer: usize,
    tensor: String,
    pos0: usize,
    m: usize,
    file: String,
    offset: u64,
    n: usize,
}

struct Emu {
    dump: PathBuf,
    /// Rank-0 dump rows of the reference run / the 2-rank run, in call order.
    ref_rows: Vec<Row>,
    mc_rows: Vec<Row>,
    /// Logits rows: prefill, then `DECODE` decode steps.
    ref_logits: Vec<Vec<f32>>,
    mc_logits: Vec<Vec<f32>>,
}

fn parse_rows(lines: &[&str]) -> Result<Vec<Row>> {
    let mut out = Vec::new();
    for l in lines {
        let v: serde_json::Value = serde_json::from_str(l).with_context(|| format!("index row {l}"))?;
        if v["rank"].as_u64() != Some(0) {
            continue;
        }
        out.push(Row {
            layer: v["layer"].as_u64().ok_or_else(|| anyhow!("row without layer: {l}"))? as usize,
            tensor: v["tensor"].as_str().ok_or_else(|| anyhow!("row without tensor: {l}"))?.to_string(),
            pos0: v["pos0"].as_u64().unwrap_or(0) as usize,
            m: v["m"].as_u64().unwrap_or(0) as usize,
            file: v["file"].as_str().ok_or_else(|| anyhow!("row without file: {l}"))?.to_string(),
            offset: v["offset"].as_u64().unwrap_or(0),
            n: v["n"].as_u64().unwrap_or(0) as usize,
        });
    }
    Ok(out)
}

fn run_all() -> Result<Emu> {
    let model_dir = env_path("MC_MODEL_DIR");
    let cache = env_path("MC_CACHE_DIR");
    let shard1 = resolve_first_shard(&model_dir)?;
    std::fs::create_dir_all(&cache)?;
    let dump = cache.join(format!("shard-emu-dump-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dump);
    // Before the first forward: the process-global dump writer reads the variable once.
    // SAFETY: set in the fixture before any other thread of this test process exists or reads the environment.
    unsafe { std::env::set_var("LAIATH_DUMP_HIDDEN", &dump) };

    let geo = ModelGeometry::from_gguf(&GgufFile::open(&shard1)?)?;
    let spec1 = ShardSpec::for_rank(0, 1, &geo)?;
    let specs = [ShardSpec::for_rank(0, 2, &geo)?, ShardSpec::for_rank(1, 2, &geo)?];
    let ref_file = rankfile::ensure(&shard1, &spec1, &cache, Some(LAYERS))?;
    let rank_files = laiath_multicard::loader::prepare_rank_files(&specs, &shard1, &cache, Some(LAYERS))?;

    let ids = prompt_ids();
    // Reference run (decode inputs are the reference's own argmax chain; the 2-rank run is fed the same tokens).
    let mut ref_logits = Vec::new();
    let mut feed = Vec::new();
    {
        let mut s = Single::new(&ref_file)?;
        ref_logits.push(s.prefill(&ids)?);
        let mut cur = argmax(&ref_logits[0]);
        for _ in 0..DECODE {
            feed.push(cur);
            let l = s.decode(cur)?;
            cur = argmax(&l);
            ref_logits.push(l);
        }
    }
    let index = dump.join("index.jsonl");
    let after_ref = std::fs::read_to_string(&index).with_context(|| format!("read {} (is LAIATH_DUMP_HIDDEN honoured: diagnostics feature?)", index.display()))?;
    let ref_lines: Vec<&str> = after_ref.lines().filter(|l| !l.trim().is_empty()).collect();
    let boundary = ref_lines.len();
    ensure!(boundary > 0, "the reference run wrote no dump rows");

    // 2-rank Loopback run.
    let total_blocks = MAX_CTX.div_ceil(PAGE) + 16;
    let mk_cfg = || McConfig {
        devices: vec![0, 0],
        model: shard1.clone(),
        cache_dir: cache.clone(),
        max_ctx: MAX_CTX,
        total_blocks,
        gdn_slots: 4,
        coord: None,
        loopback: true,
        check_replicated: false,
    };
    let layer_types: Vec<LayerType> = (0..LAYERS).map(|l| if l % 4 == 3 { LayerType::FullAttention } else { LayerType::Gdn }).collect();
    let pool = BlockPool::with_blocks(total_blocks.max(64), PAGE, PAGE);
    let coord = Arc::new(Mutex::new(KVCacheCoordinator::new(pool, layer_types)));
    let rs = RankShared::new(&mk_cfg(), specs.clone(), coord);
    let mut mc_logits = Vec::new();
    {
        let mut rt = McRuntime::<RankBackend>::new(
            mk_cfg(),
            |rank, _cfg| Ok(rank_files[rank].clone()),
            |rank, l0, file, shared| RankBackend::new(rank, l0, file, shared, rs.clone()),
        )?;
        mc_logits.push(rt.prefill(0, &ids, 0, StepOpts::default())?.out.logits);
        for (i, t) in feed.iter().enumerate() {
            let st = rt.decode(0, *t, PROMPT + i, StepOpts { want_logits: true, ..StepOpts::default() })?;
            mc_logits.push(st.out.logits);
        }
        // Dropping the runtime joins both workers.
    }
    let all = std::fs::read_to_string(&index)?;
    let lines: Vec<&str> = all.lines().filter(|l| !l.trim().is_empty()).collect();
    ensure!(lines.len() > boundary, "the 2-rank run wrote no dump rows");
    Ok(Emu { dump, ref_rows: parse_rows(&lines[..boundary])?, mc_rows: parse_rows(&lines[boundary..])?, ref_logits, mc_logits })
}

fn emu() -> &'static Emu {
    static F: OnceLock<std::result::Result<Emu, String>> = OnceLock::new();
    match F.get_or_init(|| run_all().map_err(|e| format!("{e:#}"))) {
        Ok(e) => e,
        Err(e) => panic!("shard_emulation fixture failed: {e}"),
    }
}

fn read_row(dump: &Path, r: &Row) -> Vec<f32> {
    use std::io::{Read, Seek, SeekFrom};
    let p = dump.join(&r.file);
    let mut f = std::fs::File::open(&p).unwrap_or_else(|e| panic!("open {}: {e}", p.display()));
    f.seek(SeekFrom::Start(r.offset)).unwrap();
    let mut b = vec![0u8; r.n * 4];
    f.read_exact(&mut b).unwrap_or_else(|e| panic!("read {} @{}: {e}", p.display(), r.offset));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Compares every call of `(layer, tensor)` between the reference and the 2-rank run: 1 prefill + `DECODE` rows.
fn check_tensor(test: &str, layer: usize, tensor: &str) {
    let e = emu();
    let pick = |rows: &[Row]| rows.iter().filter(|r| r.layer == layer && r.tensor == tensor).cloned().collect::<Vec<Row>>();
    let (a, b) = (pick(&e.ref_rows), pick(&e.mc_rows));
    assert_eq!(a.len(), 1 + DECODE, "{test}: reference has {} calls of l{layer}.{tensor}, want {}", a.len(), 1 + DECODE);
    assert_eq!(b.len(), a.len(), "{test}: 2-rank run has {} calls of l{layer}.{tensor}, reference {}", b.len(), a.len());
    let mut cos_min = 1.0f64;
    for (i, (ra, rb)) in a.iter().zip(&b).enumerate() {
        assert_eq!((ra.pos0, ra.m, ra.n), (rb.pos0, rb.m, rb.n), "{test}: call {i} shape differs: {ra:?} vs {rb:?}");
        let (x, y) = (read_row(&e.dump, ra), read_row(&e.dump, rb));
        assert!(x.iter().chain(&y).all(|v| v.is_finite()), "{test}: call {i} has a non-finite value");
        if i == 0 {
            control_fails(&x);
        }
        let c = cos(&x, &y);
        println!("SHARD-EMU {test} call={i} pos0={} m={} cos={c:.7}", ra.pos0, ra.m);
        assert!(c >= COS_MIN, "{test}: call {i} cos {c} < {COS_MIN}");
        cos_min = cos_min.min(c);
    }
    println!("SHARD-EMU {test} cos_min={cos_min:.7}");
}

#[test]
#[ignore]
fn gdn_layer_shard_sum() {
    check_tensor("gdn_layer_shard_sum", 0, "mixer");
}

#[test]
#[ignore]
fn fa_layer_shard_sum() {
    check_tensor("fa_layer_shard_sum", 3, "mixer");
}

#[test]
#[ignore]
fn moe_layer_shard_sum() {
    check_tensor("moe_layer_shard_sum", 0, "moe");
}

#[test]
#[ignore]
fn lm_head_shard_gather() {
    let e = emu();
    assert_eq!(e.ref_logits.len(), 1 + DECODE);
    assert_eq!(e.mc_logits.len(), e.ref_logits.len());
    control_fails(&e.ref_logits[0]);
    let mut cos_min = 1.0f64;
    for (i, (a, b)) in e.ref_logits.iter().zip(&e.mc_logits).enumerate() {
        assert_eq!(a.len(), b.len(), "row {i}: logits length {} vs {}", a.len(), b.len());
        let c = cos(a, b);
        let (ta, tb) = (argmax(a), argmax(b));
        println!("SHARD-EMU lm_head_shard_gather row={i} cos={c:.7} argmax_ref={ta} argmax_mc={tb}");
        assert_eq!(ta, tb, "row {i}: argmax differs");
        assert!(c >= COS_MIN, "row {i}: logits cos {c} < {COS_MIN}");
        cos_min = cos_min.min(c);
    }
    println!("SHARD-EMU lm_head_shard_gather cos_min={cos_min:.7}");
}
