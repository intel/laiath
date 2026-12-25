// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Rank-local GGUF writer (C-RANKFILE, plan.md section 4, RT-27 / RT-36 / RT-41 / RT-49 / RT-54 / RT-59).
//!
//! A rank model is a 2-shard split GGUF: shard 1 `<cache>/<stem>.r<rank>of<world>[.L<n>]-00001-of-00002.gguf`
//! holds the rank's sliced tensors, the full `token_embd` and all metadata; shard 2 is ONE shared file
//! `<cache>/<stem>.ple.gguf` (only `per_layer_token_embd.weight`) linked as `<same stem>-00002-of-00002.gguf`.
//! The unchanged `ModelWeights::load` then opens the rank set like any split GGUF.
//!
//! Every file is written at a unique temp name and renamed into place. Files are reused only while the
//! `multicard.*` stamp (source size / mtime, format, spec version, file length) matches; the PLE file
//! also checks a crc32 of its tensor bytes.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, ensure, Context, Result};
use laiath_model::gguf::{GgufFile, GgufValue};

use crate::shard::{nbytes, ShardSpec, Slice};

/// On-disk layout version of the rank files.
pub const FORMAT: u32 = 1;
/// Bumped by any change of the slicing rules or of the metadata rewrite (a stale rank file is then rewritten).
pub const SPEC_VERSION: u32 = 1;
const PLE_NAME: &str = "per_layer_token_embd.weight";
const CHUNK: usize = 8 << 20;

/// Internal knobs; `Default` is production. Tests set `spec_version`, `no_hard_link` and `writes`.
#[derive(Clone)]
pub(crate) struct Opts {
    pub spec_version: u32,
    /// Test hook: make `hard_link` fail so the fallback chain runs.
    pub no_hard_link: bool,
    /// Test observable: counts every file written.
    pub writes: Option<Arc<AtomicUsize>>,
}

impl Default for Opts {
    fn default() -> Self {
        Self { spec_version: SPEC_VERSION, no_hard_link: false, writes: None }
    }
}

// ---------------------------------------------------------------- GGUF encoding

fn put_str(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(&(s.len() as u64).to_le_bytes());
    o.extend_from_slice(s.as_bytes());
}

fn tag(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn put_payload(o: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => o.push(*x),
        GgufValue::I8(x) => o.push(*x as u8),
        GgufValue::U16(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => o.push(*x as u8),
        GgufValue::String(s) => put_str(o, s),
        GgufValue::U64(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Array(items) => {
            let et = items.first().map(tag).unwrap_or(4);
            o.extend_from_slice(&et.to_le_bytes());
            o.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                put_payload(o, it);
            }
        }
    }
}

pub(crate) struct OutTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub nbytes: usize,
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// (header bytes, per-tensor data offsets, data start, file length).
fn layout(meta: &[(String, GgufValue)], tensors: &[OutTensor], alignment: u64) -> (Vec<u8>, Vec<u64>, u64, u64) {
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut off = 0u64;
    for t in tensors {
        offsets.push(off);
        off = align_up(off + t.nbytes as u64, alignment);
    }
    let data_len = tensors.last().map(|t| offsets[offsets.len() - 1] + t.nbytes as u64).unwrap_or(0);
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    h.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        put_str(&mut h, k);
        h.extend_from_slice(&tag(v).to_le_bytes());
        put_payload(&mut h, v);
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        put_str(&mut h, &t.name);
        h.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            h.extend_from_slice(&d.to_le_bytes());
        }
        h.extend_from_slice(&t.dtype.to_le_bytes());
        h.extend_from_slice(&off.to_le_bytes());
    }
    let data_start = align_up(h.len() as u64, alignment);
    (h, offsets, data_start, data_start + data_len)
}

fn set_meta(meta: &mut Vec<(String, GgufValue)>, key: &str, v: GgufValue) {
    match meta.iter_mut().find(|(k, _)| k == key) {
        Some(e) => e.1 = v,
        None => meta.push((key.to_string(), v)),
    }
}

type Sink<'a> = &'a mut dyn FnMut(&[u8]) -> Result<()>;

/// Writes a GGUF at `path`. `produce(i, sink)` streams tensor i's bytes. With `crc_key` the crc32 of all
/// tensor bytes is stored under that key (a fixed-size U32, so the header is rewritten in place at the end).
pub(crate) fn write_gguf(
    path: &Path,
    meta: &mut Vec<(String, GgufValue)>,
    tensors: &[OutTensor],
    alignment: u64,
    crc_key: Option<&str>,
    produce: &mut dyn FnMut(usize, Sink) -> Result<()>,
) -> Result<()> {
    let (header, offsets, data_start, _len) = layout(meta, tensors, alignment);
    let mut w = BufWriter::with_capacity(1 << 20, File::create(path).with_context(|| format!("create {}", path.display()))?);
    w.write_all(&header)?;
    let mut pos = header.len() as u64;
    let mut hasher = crc32fast::Hasher::new();
    let zeros = [0u8; 4096];
    let pad = |w: &mut BufWriter<File>, pos: &mut u64, to: u64| -> Result<()> {
        while *pos < to {
            let n = ((to - *pos) as usize).min(zeros.len());
            w.write_all(&zeros[..n])?;
            *pos += n as u64;
        }
        Ok(())
    };
    for (i, t) in tensors.iter().enumerate() {
        pad(&mut w, &mut pos, data_start + offsets[i])?;
        let mut written = 0usize;
        produce(i, &mut |chunk: &[u8]| {
            hasher.update(chunk);
            w.write_all(chunk)?;
            written += chunk.len();
            Ok(())
        })?;
        ensure!(written == t.nbytes, "tensor {}: produced {written} bytes, expected {}", t.name, t.nbytes);
        pos += written as u64;
    }
    if let Some(key) = crc_key {
        set_meta(meta, key, GgufValue::U32(hasher.finalize()));
        let (h2, ..) = layout(meta, tensors, alignment);
        ensure!(h2.len() == header.len(), "header length changed when the crc was stored");
        let mut f = w.into_inner().map_err(|e| anyhow!("flush: {e}"))?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&h2)?;
        f.flush()?;
    } else {
        w.flush()?;
    }
    Ok(())
}

// ---------------------------------------------------------------- GGUF header reader (no sibling shards)

pub(crate) struct Header {
    pub meta: HashMap<String, GgufValue>,
    /// (name, dims, dtype, offset)
    pub tensors: Vec<(String, Vec<u64>, u32, u64)>,
    pub data_start: u64,
}

fn rd<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn rd_str(r: &mut impl Read) -> Result<String> {
    let n = u64::from_le_bytes(rd(r)?) as usize;
    ensure!(n <= 64 << 20, "string of {n} bytes");
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8(b)?)
}

fn rd_value(r: &mut impl Read, t: u32) -> Result<GgufValue> {
    Ok(match t {
        0 => GgufValue::U8(u8::from_le_bytes(rd(r)?)),
        1 => GgufValue::I8(i8::from_le_bytes(rd(r)?)),
        2 => GgufValue::U16(u16::from_le_bytes(rd(r)?)),
        3 => GgufValue::I16(i16::from_le_bytes(rd(r)?)),
        4 => GgufValue::U32(u32::from_le_bytes(rd(r)?)),
        5 => GgufValue::I32(i32::from_le_bytes(rd(r)?)),
        6 => GgufValue::F32(f32::from_le_bytes(rd(r)?)),
        7 => GgufValue::Bool(u8::from_le_bytes(rd(r)?) != 0),
        8 => GgufValue::String(rd_str(r)?),
        9 => {
            let et = u32::from_le_bytes(rd(r)?);
            let n = u64::from_le_bytes(rd(r)?);
            ensure!(n <= 1 << 24, "array of {n} elements");
            GgufValue::Array((0..n).map(|_| rd_value(r, et)).collect::<Result<_>>()?)
        }
        10 => GgufValue::U64(u64::from_le_bytes(rd(r)?)),
        11 => GgufValue::I64(i64::from_le_bytes(rd(r)?)),
        12 => GgufValue::F64(f64::from_le_bytes(rd(r)?)),
        _ => bail!("unknown gguf value type {t}"),
    })
}

pub(crate) fn read_header(path: &Path) -> Result<Header> {
    let mut r = BufReader::new(File::open(path)?);
    ensure!(&rd::<4>(&mut r)? == b"GGUF", "not a GGUF file");
    ensure!(u32::from_le_bytes(rd(&mut r)?) == 3, "GGUF version != 3");
    let nt = u64::from_le_bytes(rd(&mut r)?);
    let nkv = u64::from_le_bytes(rd(&mut r)?);
    ensure!(nt <= 1 << 20 && nkv <= 1 << 16, "implausible header counts");
    let mut meta = HashMap::new();
    for _ in 0..nkv {
        let k = rd_str(&mut r)?;
        let t = u32::from_le_bytes(rd(&mut r)?);
        meta.insert(k, rd_value(&mut r, t)?);
    }
    let mut tensors = Vec::new();
    for _ in 0..nt {
        let name = rd_str(&mut r)?;
        let nd = u32::from_le_bytes(rd(&mut r)?) as usize;
        ensure!(nd <= 8, "n_dims {nd}");
        let dims = (0..nd).map(|_| Ok(u64::from_le_bytes(rd(&mut r)?))).collect::<Result<Vec<_>>>()?;
        let dtype = u32::from_le_bytes(rd(&mut r)?);
        let off = u64::from_le_bytes(rd(&mut r)?);
        tensors.push((name, dims, dtype, off));
    }
    let align = meta.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32).max(1);
    let data_start = align_up(r.stream_position()?, align);
    Ok(Header { meta, tensors, data_start })
}

// ---------------------------------------------------------------- source stamp, names

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    size: u64,
    mtime: u64,
}

fn source_stamp(g: &GgufFile) -> Result<Stamp> {
    let (mut size, mut mtime) = (0u64, 0u64);
    for s in &g.shards {
        let m = fs::metadata(&s.path).with_context(|| format!("stat {}", s.path.display()))?;
        size += m.len();
        let t = m.modified()?.duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        mtime = mtime.max(t);
    }
    Ok(Stamp { size, mtime })
}

/// `<stem>` of the source first shard with a trailing `-0000k-of-0000n` removed.
fn src_prefix(src_first_shard: &Path) -> Result<String> {
    let name = src_first_shard.file_name().and_then(|n| n.to_str()).ok_or_else(|| anyhow!("bad source path"))?;
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let b = stem.as_bytes();
    let tail = 15;
    if b.len() > tail {
        let t = &b[b.len() - tail..];
        if t[0] == b'-' && &t[6..10] == b"-of-" && t[1..6].iter().all(u8::is_ascii_digit) && t[10..].iter().all(u8::is_ascii_digit) {
            return Ok(stem[..stem.len() - tail].to_string());
        }
    }
    Ok(stem.to_string())
}

fn rank_stem(prefix: &str, spec: &ShardSpec, layers: Option<usize>) -> String {
    match layers {
        Some(n) => format!("{prefix}.r{}of{}.L{n}", spec.rank, spec.world),
        None => format!("{prefix}.r{}of{}", spec.rank, spec.world),
    }
}

fn tmp_name(path: &Path) -> PathBuf {
    let tid: String = format!("{:?}", std::thread::current().id()).chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut n = path.file_name().unwrap_or_default().to_os_string();
    n.push(format!(".tmp.{}.{tid}.{nanos}", std::process::id()));
    path.with_file_name(n)
}

fn count_write(o: &Opts) {
    if let Some(c) = &o.writes {
        c.fetch_add(1, Ordering::SeqCst);
    }
}

fn finish(tmp: &Path, dst: &Path) -> Result<()> {
    fs::rename(tmp, dst).with_context(|| format!("rename {} -> {}", tmp.display(), dst.display()))
}

// ---------------------------------------------------------------- source tensor reader

struct SrcReader {
    files: HashMap<PathBuf, File>,
}

impl SrcReader {
    fn new() -> Self {
        Self { files: HashMap::new() }
    }

    fn file(&mut self, p: &Path) -> Result<&mut File> {
        use std::collections::hash_map::Entry;
        match self.files.entry(p.to_path_buf()) {
            Entry::Occupied(e) => Ok(e.into_mut()),
            Entry::Vacant(e) => Ok(e.insert(File::open(p).with_context(|| format!("open {}", p.display()))?)),
        }
    }

    fn read_at(&mut self, p: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
        let f = self.file(p)?;
        f.seek(SeekFrom::Start(off))?;
        let mut b = vec![0u8; len];
        f.read_exact(&mut b).with_context(|| format!("read {len} B at {off} of {}", p.display()))?;
        Ok(b)
    }
}

// ---------------------------------------------------------------- metadata rewrite

/// Scalar `<arch>.*` keys divided by the world size.
const DIVIDED: [&str; 7] = [
    "attention.head_count",
    "attention.head_count_kv",
    "ssm.group_count",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "expert_count",
    "expert_shared_feed_forward_length",
];
/// Per-layer arrays whose value divides by the world size (0 stays 0).
const PER_LAYER_DIVIDED: [&str; 2] = ["attention.head_count", "attention.head_count_kv"];
/// Per-layer arrays that are only truncated to the kept layers.
/// `recurrent_layers` and `compress_ratios` (Qwen4, length block_count incl. the nextn block) are
/// never read by the engine (layer types come from `full_attention_interval`); never divided.
const PER_LAYER_KEPT: [&str; 5] = [
    "attention.sliding_window_pattern",
    "feed_forward_length",
    "attention.layer_types",
    "attention.recurrent_layers",
    "attention.compress_ratios",
];

fn map_int(v: &GgufValue, f: impl Fn(u64) -> Result<u64>) -> Result<GgufValue> {
    let n = v.as_u64().ok_or_else(|| anyhow!("not a non-negative integer: {v:?}"))?;
    let m = f(n)?;
    Ok(match v {
        GgufValue::U8(_) => GgufValue::U8(m as u8),
        GgufValue::U16(_) => GgufValue::U16(m as u16),
        GgufValue::U32(_) => GgufValue::U32(m as u32),
        GgufValue::I32(_) => GgufValue::I32(m as i32),
        GgufValue::U64(_) => GgufValue::U64(m),
        GgufValue::I64(_) => GgufValue::I64(m as i64),
        _ => bail!("unsupported integer type {v:?}"),
    })
}

fn divide(v: &GgufValue, world: usize, key: &str) -> Result<GgufValue> {
    map_int(v, |n| {
        ensure!(n == 0 || n % world as u64 == 0, "{key} = {n} is not divisible by world {world}");
        Ok(n / world as u64)
    })
}

/// Number of trailing blocks that carry `blk.<i>.nextn.*` tensors (the embedded MTP head).
fn nextn_blocks(g: &GgufFile, block_count: usize) -> usize {
    (0..block_count).rev().take_while(|i| {
        let p = format!("blk.{i}.nextn.");
        g.tensors.iter().any(|t| t.name.starts_with(&p))
    }).count()
}

fn tensor_block(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn dropped(name: &str, keep: usize) -> bool {
    name.contains(".nextn.") || tensor_block(name).is_some_and(|i| i >= keep)
}

/// Per-rank metadata of shard 1 and the number of kept decoder layers.
fn rank_metadata(g: &GgufFile, spec: &ShardSpec, layers: Option<usize>, stamp: Stamp, o: &Opts) -> Result<(Vec<(String, GgufValue)>, usize)> {
    let arch = g.get_str("general.architecture")?.to_string();
    let k = |s: &str| format!("{arch}.{s}");
    let block_count = g.get_u32(&k("block_count"))? as usize;
    let n_dec = block_count - nextn_blocks(g, block_count);
    let keep = layers.unwrap_or(n_dec);
    ensure!(keep >= 1 && keep <= n_dec, "layers {keep} outside 1..={n_dec}");
    let world = spec.world;
    let mut meta = Vec::new();
    let mut keys: Vec<&String> = g.metadata.keys().collect();
    keys.sort();
    for key in keys {
        if key.starts_with("split.") || key.starts_with("multicard.") {
            continue;
        }
        let v = &g.metadata[key];
        let out = match key.strip_prefix(&format!("{arch}.")) {
            Some("block_count") => GgufValue::U32(keep as u32),
            Some("nextn_predict_layers") => map_int(v, |_| Ok(0))?,
            Some(rest) => match v {
                GgufValue::Array(a) if a.len() == block_count => {
                    let kept: &[GgufValue] = &a[..keep];
                    if PER_LAYER_DIVIDED.contains(&rest) {
                        GgufValue::Array(kept.iter().map(|e| divide(e, world, key)).collect::<Result<_>>()?)
                    } else if PER_LAYER_KEPT.contains(&rest) {
                        GgufValue::Array(kept.to_vec())
                    } else {
                        bail!("per-layer array {key} (length block_count) has no per-rank rule");
                    }
                }
                GgufValue::Array(_) => v.clone(),
                _ if DIVIDED.contains(&rest) => divide(v, world, key)?,
                _ => v.clone(),
            },
            None => v.clone(),
        };
        meta.push((key.clone(), out));
    }
    let u = |x: usize| GgufValue::U32(x as u32);
    for (key, v) in [
        ("split.no", GgufValue::U16(0)),
        ("split.count", GgufValue::U16(2)),
        ("multicard.format", GgufValue::U32(FORMAT)),
        ("multicard.spec_version", GgufValue::U32(o.spec_version)),
        ("multicard.rank", u(spec.rank)),
        ("multicard.world", u(world)),
        ("multicard.layers", u(keep)),
        ("multicard.expert_base", u(spec.experts.start)),
        ("multicard.source_size", GgufValue::U64(stamp.size)),
        ("multicard.source_mtime", GgufValue::U64(stamp.mtime)),
        ("multicard.file_bytes", GgufValue::U64(0)),
    ] {
        meta.push((key.to_string(), v));
    }
    Ok((meta, keep))
}

fn mc_u64(h: &Header, key: &str) -> Option<u64> {
    h.meta.get(key).and_then(|v| v.as_u64())
}

// ---------------------------------------------------------------- PLE file

fn ple_path(cache: &Path, prefix: &str) -> PathBuf {
    cache.join(format!("{prefix}.ple.gguf"))
}

fn crc_of_range(path: &Path, start: u64, len: u64) -> Result<u32> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(start))?;
    let mut h = crc32fast::Hasher::new();
    let mut buf = vec![0u8; CHUNK];
    let mut left = len;
    while left > 0 {
        let n = (left as usize).min(CHUNK);
        f.read_exact(&mut buf[..n])?;
        h.update(&buf[..n]);
        left -= n as u64;
    }
    Ok(h.finalize())
}

fn ple_reusable(path: &Path, stamp: Stamp, o: &Opts) -> bool {
    let check = || -> Result<bool> {
        let len = fs::metadata(path)?.len();
        let h = read_header(path)?;
        let ok = mc_u64(&h, "multicard.format") == Some(FORMAT as u64)
            && mc_u64(&h, "multicard.spec_version") == Some(o.spec_version as u64)
            && mc_u64(&h, "multicard.source_size") == Some(stamp.size)
            && mc_u64(&h, "multicard.source_mtime") == Some(stamp.mtime)
            && mc_u64(&h, "multicard.file_bytes") == Some(len)
            && h.tensors.len() == 1
            && h.data_start + nbytes(h.tensors[0].2, &h.tensors[0].1)? as u64 == len;
        if !ok {
            return Ok(false);
        }
        let want = mc_u64(&h, "multicard.data_crc32").ok_or_else(|| anyhow!("no crc"))? as u32;
        Ok(crc_of_range(path, h.data_start, len - h.data_start)? == want)
    };
    check().unwrap_or(false)
}

/// Writes (or reuses) the shared PLE shard. RT-49 / RT-59.
fn ensure_ple(g: &GgufFile, cache: &Path, prefix: &str, stamp: Stamp, o: &Opts) -> Result<PathBuf> {
    let path = ple_path(cache, prefix);
    if ple_reusable(&path, stamp, o) {
        return Ok(path);
    }
    let t = g.tensor_info(PLE_NAME).ok_or_else(|| anyhow!("source has no {PLE_NAME}"))?;
    let nb = nbytes(t.dtype, &t.dims)?;
    let (loc, off) = g.tensor_location(t);
    let loc = loc.to_path_buf();
    let arch = g.get_str("general.architecture")?.to_string();
    let mut meta = vec![
        ("general.architecture".to_string(), GgufValue::String(arch)),
        ("split.no".to_string(), GgufValue::U16(1)),
        ("split.count".to_string(), GgufValue::U16(2)),
        ("multicard.format".to_string(), GgufValue::U32(FORMAT)),
        ("multicard.spec_version".to_string(), GgufValue::U32(o.spec_version)),
        ("multicard.role".to_string(), GgufValue::String("ple".into())),
        ("multicard.source_size".to_string(), GgufValue::U64(stamp.size)),
        ("multicard.source_mtime".to_string(), GgufValue::U64(stamp.mtime)),
        ("multicard.file_bytes".to_string(), GgufValue::U64(0)),
        ("multicard.data_crc32".to_string(), GgufValue::U32(0)),
    ];
    if g.metadata.contains_key("general.alignment") {
        meta.push(("general.alignment".to_string(), g.metadata["general.alignment"].clone()));
    }
    let outs = [OutTensor { name: PLE_NAME.to_string(), dims: t.dims.clone(), dtype: t.dtype, nbytes: nb }];
    let (.., len) = layout(&meta, &outs, g.alignment);
    set_meta(&mut meta, "multicard.file_bytes", GgufValue::U64(len));
    let tmp = tmp_name(&path);
    let res = write_gguf(&tmp, &mut meta, &outs, g.alignment, Some("multicard.data_crc32"), &mut |_, sink| {
        let mut f = File::open(&loc)?;
        f.seek(SeekFrom::Start(off))?;
        let mut left = nb;
        let mut buf = vec![0u8; CHUNK.min(nb.max(1))];
        while left > 0 {
            let n = left.min(buf.len());
            f.read_exact(&mut buf[..n])?;
            sink(&buf[..n])?;
            left -= n;
        }
        Ok(())
    });
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    finish(&tmp, &path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })?;
    count_write(o);
    Ok(path)
}

// ---------------------------------------------------------------- shard 1

fn shard1_reusable(path: &Path, spec: &ShardSpec, layers: Option<usize>, stamp: Stamp, o: &Opts) -> bool {
    let check = || -> Result<bool> {
        let len = fs::metadata(path)?.len();
        let h = read_header(path)?;
        Ok(mc_u64(&h, "multicard.format") == Some(FORMAT as u64)
            && mc_u64(&h, "multicard.spec_version") == Some(o.spec_version as u64)
            && mc_u64(&h, "multicard.rank") == Some(spec.rank as u64)
            && mc_u64(&h, "multicard.world") == Some(spec.world as u64)
            && layers.is_none_or(|n| mc_u64(&h, "multicard.layers") == Some(n as u64))
            && mc_u64(&h, "multicard.source_size") == Some(stamp.size)
            && mc_u64(&h, "multicard.source_mtime") == Some(stamp.mtime)
            && mc_u64(&h, "multicard.file_bytes") == Some(len))
    };
    check().unwrap_or(false)
}

fn write_shard1(g: &GgufFile, spec: &ShardSpec, layers: Option<usize>, stamp: Stamp, path: &Path, o: &Opts) -> Result<()> {
    let (mut meta, keep) = rank_metadata(g, spec, layers, stamp, o)?;
    let mut plan: Vec<(usize, Slice)> = Vec::new();
    let mut outs: Vec<OutTensor> = Vec::new();
    for (i, t) in g.tensors.iter().enumerate() {
        if t.name == PLE_NAME || dropped(&t.name, keep) {
            continue;
        }
        let sl = spec.slice_for(&t.name, &t.dims).with_context(|| format!("tensor {}", t.name))?;
        outs.push(OutTensor { name: t.name.clone(), dims: sl.sliced_dims(&t.dims), dtype: t.dtype, nbytes: sl.sliced_nbytes(t.dtype, &t.dims)? });
        plan.push((i, sl));
    }
    let (.., len) = layout(&meta, &outs, g.alignment);
    set_meta(&mut meta, "multicard.file_bytes", GgufValue::U64(len));
    let mut src = SrcReader::new();
    let tmp = tmp_name(path);
    let res = write_gguf(&tmp, &mut meta, &outs, g.alignment, None, &mut |k, sink| {
        let (i, sl) = &plan[k];
        let t = &g.tensors[*i];
        let (loc, off) = g.tensor_location(t);
        let full = src.read_at(loc, off, nbytes(t.dtype, &t.dims)?)?;
        sink(&sl.apply(t.dtype, &t.dims, &full)?)
    });
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    finish(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })?;
    count_write(o);
    Ok(())
}

// ---------------------------------------------------------------- shard-2 link (RT-54)

#[cfg(unix)]
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a valid NUL-terminated path and `st` a valid out-pointer.
    (unsafe { libc::statvfs(c.as_ptr(), &mut st) } == 0).then(|| st.f_bavail as u64 * st.f_frsize as u64)
}

#[cfg(not(unix))]
fn free_bytes(_dir: &Path) -> Option<u64> {
    None
}

#[cfg(unix)]
fn try_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(not(unix))]
fn try_symlink(_target: &Path, _link: &Path) -> std::io::Result<()> {
    Err(std::io::Error::other("symlink unsupported on this platform"))
}

/// Points `link` (shard 2 name) at the shared PLE file: hard link, else relative symlink, else copy. The link is
/// created at a temp name and renamed over `link`, so an existing link is replaced atomically.
fn link_shard2(ple: &Path, link: &Path, o: &Opts) -> Result<&'static str> {
    let tmp = tmp_name(link);
    let method = if !o.no_hard_link && fs::hard_link(ple, &tmp).is_ok() {
        "hard"
    } else if try_symlink(Path::new(ple.file_name().ok_or_else(|| anyhow!("bad ple path"))?), &tmp).is_ok() {
        "sym"
    } else {
        let size = fs::metadata(ple)?.len();
        let dir = link.parent().unwrap_or(Path::new("."));
        match free_bytes(dir) {
            Some(free) => ensure!(
                free >= size + (1 << 30),
                "shard-2 link failed (hard link, symlink) and only {free} B are free in {} (copy needs {} B + 1 GB)",
                dir.display(),
                size
            ),
            None => bail!("shard-2 link failed (hard link, symlink, copy fallback needs a statvfs free-space check, unavailable here)"),
        }
        fs::copy(ple, &tmp).with_context(|| "copy PLE shard")?;
        "copy"
    };
    let r = finish(&tmp, link);
    // rename(2) of two names of the same inode is a no-op that leaves `tmp` behind.
    let _ = fs::remove_file(&tmp);
    r?;
    println!("MC-RANKFILE link={method}");
    Ok(method)
}

// ---------------------------------------------------------------- public API

fn ensure_rank(g: &GgufFile, prefix: &str, spec: &ShardSpec, cache: &Path, layers: Option<usize>, stamp: Stamp, ple: &Path, o: &Opts) -> Result<PathBuf> {
    let stem = rank_stem(prefix, spec, layers);
    let shard1 = cache.join(format!("{stem}-00001-of-00002.gguf"));
    let shard2 = cache.join(format!("{stem}-00002-of-00002.gguf"));
    if !shard1_reusable(&shard1, spec, layers, stamp, o) {
        write_shard1(g, spec, layers, stamp, &shard1, o)?;
    }
    link_shard2(ple, &shard2, o)?;
    Ok(shard1)
}

pub(crate) fn ensure_with(src_first_shard: &Path, spec: &ShardSpec, cache_dir: &Path, layers: Option<usize>, o: &Opts) -> Result<PathBuf> {
    fs::create_dir_all(cache_dir)?;
    let g = GgufFile::open(src_first_shard)?;
    let stamp = source_stamp(&g)?;
    let prefix = src_prefix(src_first_shard)?;
    let ple = ensure_ple(&g, cache_dir, &prefix, stamp, o)?;
    ensure_rank(&g, &prefix, spec, cache_dir, layers, stamp, &ple, o)
}

/// C-RANKFILE: the shard-1 path of `spec`'s rank file, written or reused (and its shard-2 link and the shared PLE file).
pub fn ensure(src_first_shard: &Path, spec: &ShardSpec, cache_dir: &Path, layers: Option<usize>) -> Result<PathBuf> {
    ensure_with(src_first_shard, spec, cache_dir, layers, &Opts::default())
}

pub(crate) fn prepare_with(specs: &[ShardSpec], src_first_shard: &Path, cache_dir: &Path, layers: Option<usize>, o: &Opts) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(cache_dir)?;
    let g = GgufFile::open(src_first_shard)?;
    let stamp = source_stamp(&g)?;
    let prefix = src_prefix(src_first_shard)?;
    let ple = ensure_ple(&g, cache_dir, &prefix, stamp, o)?;
    specs.iter().map(|s| ensure_rank(&g, &prefix, s, cache_dir, layers, stamp, &ple, o)).collect()
}

/// Writes the shared PLE file first, then each rank's shard 1 and shard-2 link, serially (control thread, before the
/// workers spawn: RT-49). Returns the shard-1 paths in `specs` order.
pub fn prepare_rank_files(specs: &[ShardSpec], src_first_shard: &Path, cache_dir: &Path, layers: Option<usize>) -> Result<Vec<PathBuf>> {
    prepare_with(specs, src_first_shard, cache_dir, layers, &Opts::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::ModelGeometry;
    use std::sync::Barrier;

    fn testdir(name: &str) -> PathBuf {
        // `.laiath/tmp/run` of the checkout (repo rule: no /tmp).
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.laiath/tmp/run").join(format!("mc-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn pattern(n: usize, seed: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(31).wrapping_add(seed * 7) % 251) as u8).collect()
    }

    const Q8: u32 = 8;
    const Q4K: u32 = 12;
    const IQ4NL: u32 = 20;
    const F32: u32 = 0;

    fn fixture_tensors() -> Vec<(String, Vec<u64>, u32)> {
        let mut t: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![64, 16], Q8),
            (PLE_NAME.into(), vec![64, 10], IQ4NL),
            ("output.weight".into(), vec![64, 16], Q8),
            ("output_norm.weight".into(), vec![64], F32),
        ];
        for i in 0..4 {
            let b = |s: &str| format!("blk.{i}.{s}");
            if i < 3 {
                t.push((b("attn_qkv_gate.weight"), vec![64, 768], Q8));
                t.push((b("ssm_beta_alpha.weight"), vec![64, 16], Q8));
                t.push((b("ssm_a"), vec![8], F32));
                t.push((b("ssm_dt.bias"), vec![8], F32));
                t.push((b("ssm_conv1d.weight"), vec![4, 512], F32));
                t.push((b("ssm_norm.weight"), vec![32], F32));
                t.push((b("ssm_out.weight"), vec![256, 64], Q8));
            } else {
                t.push((b("attn_q.weight"), vec![64, 128], Q8));
                t.push((b("attn_k.weight"), vec![64, 64], Q8));
                t.push((b("attn_v.weight"), vec![64, 64], Q8));
                t.push((b("attn_output.weight"), vec![128, 64], Q8));
                t.push((b("attn_q_norm.weight"), vec![32], F32));
            }
            t.push((b("ffn_gate_inp.weight"), vec![64, 4], F32));
            t.push((b("ffn_gate_exps.weight"), vec![256, 8, 4], Q4K));
            t.push((b("ffn_up_exps.weight"), vec![256, 8, 4], Q4K));
            t.push((b("ffn_down_exps.weight"), vec![256, 64, 4], Q4K));
            t.push((b("ffn_gate_shexp.weight"), vec![64, 64], Q8));
            t.push((b("ffn_up_shexp.weight"), vec![64, 64], Q8));
            t.push((b("ffn_down_shexp.weight"), vec![64, 64], Q8));
            t.push((b("ffn_gate_inp_shexp.weight"), vec![64], F32));
        }
        t.push(("blk.4.nextn.eh_proj.weight".into(), vec![64, 64], Q8));
        t
    }

    fn fixture_meta(extra: &[(&str, GgufValue)]) -> Vec<(String, GgufValue)> {
        let u = |x: u32| GgufValue::U32(x);
        let mut m: Vec<(String, GgufValue)> = vec![
            ("general.architecture".into(), GgufValue::String("tst".into())),
            ("tst.block_count".into(), u(5)),
            ("tst.attention.head_count".into(), u(4)),
            ("tst.attention.head_count_kv".into(), u(2)),
            ("tst.attention.key_length".into(), u(32)),
            ("tst.ssm.group_count".into(), u(4)),
            ("tst.ssm.time_step_rank".into(), u(8)),
            ("tst.ssm.state_size".into(), u(32)),
            ("tst.ssm.inner_size".into(), u(256)),
            ("tst.expert_count".into(), u(4)),
            ("tst.expert_used_count".into(), u(2)),
            ("tst.expert_shared_feed_forward_length".into(), u(64)),
            ("tst.nextn_predict_layers".into(), u(1)),
            ("tokenizer.ggml.tokens".into(), GgufValue::Array((0..16).map(|i| GgufValue::String(format!("t{i}"))).collect())),
        ];
        for (k, v) in extra {
            m.retain(|(mk, _)| mk != k);
            m.push((k.to_string(), v.clone()));
        }
        m
    }

    /// Writes the synthetic source GGUF; returns its path.
    fn make_source(dir: &Path, file: &str, extra: &[(&str, GgufValue)]) -> PathBuf {
        let path = dir.join(file);
        let spec = fixture_tensors();
        let outs: Vec<OutTensor> = spec.iter().map(|(n, d, t)| OutTensor { name: n.clone(), dims: d.clone(), dtype: *t, nbytes: nbytes(*t, d).unwrap() }).collect();
        let mut meta = fixture_meta(extra);
        write_gguf(&path, &mut meta, &outs, 32, None, &mut |i, sink| sink(&pattern(outs[i].nbytes, i))).unwrap();
        path
    }

    fn geo_of(src: &Path) -> ModelGeometry {
        ModelGeometry::from_gguf(&GgufFile::open(src).unwrap()).unwrap()
    }

    fn specs(src: &Path) -> [ShardSpec; 2] {
        let g = geo_of(src);
        [ShardSpec::for_rank(0, 2, &g).unwrap(), ShardSpec::for_rank(1, 2, &g).unwrap()]
    }

    fn tensor_bytes(g: &GgufFile, name: &str) -> Vec<u8> {
        let t = g.tensor_info(name).unwrap_or_else(|| panic!("no tensor {name}"));
        let (p, off) = g.tensor_location(t);
        let mut f = File::open(p).unwrap();
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut b = vec![0u8; nbytes(t.dtype, &t.dims).unwrap()];
        f.read_exact(&mut b).unwrap();
        b
    }

    /// Inverse of `Slice::apply` for the test: places a rank's slice into `full`.
    fn scatter(sl: &Slice, dtype: u32, dims: &[u64], part: &[u8], full: &mut [u8]) {
        let (be, bb) = crate::shard::dtype_block(dtype).unwrap();
        let mut at = 0;
        match sl {
            Slice::Whole => full.copy_from_slice(part),
            Slice::Rows(rs) => {
                let unit = full.len() / *dims.last().unwrap() as usize;
                for r in rs {
                    full[r.start * unit..r.end * unit].copy_from_slice(&part[at..at + r.len() * unit]);
                    at += r.len() * unit;
                }
            }
            Slice::Cols(rs) => {
                let rowb = nbytes(dtype, &dims[..1]).unwrap();
                let nrows = full.len() / rowb;
                for row in 0..nrows {
                    for r in rs {
                        let n = r.len() / be * bb;
                        let d = row * rowb + r.start / be * bb;
                        full[d..d + n].copy_from_slice(&part[at..at + n]);
                        at += n;
                    }
                }
            }
            Slice::Experts(r) => {
                let unit = full.len() / dims[2] as usize;
                full[r.start * unit..r.end * unit].copy_from_slice(part);
            }
        }
    }

    fn same_file(a: &Path, b: &Path) -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let (ma, mb) = (fs::metadata(a).unwrap(), fs::metadata(b).unwrap());
            ma.ino() == mb.ino() && ma.dev() == mb.dev()
        }
        #[cfg(not(unix))]
        {
            fs::read(a).unwrap() == fs::read(b).unwrap()
        }
    }

    fn shard2_of(shard1: &Path) -> PathBuf {
        let n = shard1.file_name().unwrap().to_str().unwrap().replace("-00001-of-00002", "-00002-of-00002");
        shard1.with_file_name(n)
    }

    fn counted(spec_version: u32) -> (Opts, Arc<AtomicUsize>) {
        let c = Arc::new(AtomicUsize::new(0));
        (Opts { spec_version, no_hard_link: false, writes: Some(c.clone()) }, c)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn roundtrip_reassembles() {
        let dir = testdir("roundtrip");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let sg = GgufFile::open(&src).unwrap();
        let mut full: HashMap<String, Vec<u8>> = HashMap::new();
        for t in &sg.tensors {
            if t.name.contains(".nextn.") {
                continue;
            }
            full.insert(t.name.clone(), vec![0u8; nbytes(t.dtype, &t.dims).unwrap()]);
        }
        for (r, s) in sp.iter().enumerate() {
            let p = ensure(&src, s, &cache, None).unwrap();
            let g = GgufFile::open(&p).unwrap();
            assert_eq!(g.get_u32("tst.attention.head_count").unwrap(), 2);
            assert_eq!(g.get_u32("tst.attention.head_count_kv").unwrap(), 1);
            assert_eq!(g.get_u32("tst.ssm.group_count").unwrap(), 2);
            assert_eq!(g.get_u32("tst.ssm.time_step_rank").unwrap(), 4);
            assert_eq!(g.get_u32("tst.ssm.inner_size").unwrap(), 128);
            assert_eq!(g.get_u32("tst.expert_count").unwrap(), 2);
            assert_eq!(g.get_u32("tst.expert_used_count").unwrap(), 2);
            assert_eq!(g.get_u32("tst.expert_shared_feed_forward_length").unwrap(), 32);
            assert_eq!(g.get_u32("tst.block_count").unwrap(), 4);
            assert_eq!(g.get_u32("tst.nextn_predict_layers").unwrap(), 0);
            assert_eq!(g.get_u32("multicard.rank").unwrap() as usize, r);
            assert_eq!(g.get_u32("multicard.world").unwrap(), 2);
            assert_eq!(g.get_u32("multicard.expert_base").unwrap() as usize, 2 * r);
            assert_eq!(g.metadata["split.no"].as_u64(), Some(0));
            assert_eq!(g.metadata["split.count"].as_u64(), Some(2));
            let toks = match &g.metadata["tokenizer.ggml.tokens"] {
                GgufValue::Array(a) => a.len(),
                _ => 0,
            };
            assert_eq!(toks, 16, "full token list kept");
            assert!(g.tensors.iter().all(|t| !t.name.contains(".nextn.")), "nextn tensors dropped");
            for t in &sg.tensors {
                if t.name.contains(".nextn.") {
                    continue;
                }
                let sl = s.slice_for(&t.name, &t.dims).unwrap();
                let got = g.tensor_info(&t.name).unwrap_or_else(|| panic!("rank file lacks {}", t.name));
                assert_eq!(got.dims, sl.sliced_dims(&t.dims), "{} dims", t.name);
                let part = tensor_bytes(&g, &t.name);
                if sl == Slice::Whole {
                    assert_eq!(part, tensor_bytes(&sg, &t.name), "{} replicated bytes", t.name);
                }
                scatter(&sl, t.dtype, &t.dims, &part, full.get_mut(&t.name).unwrap());
            }
        }
        for t in &sg.tensors {
            if let Some(f) = full.get(&t.name) {
                assert_eq!(f, &tensor_bytes(&sg, &t.name), "{} reassembled byte-exactly", t.name);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn real_file_array_rules() {
        // Shaped like the real Qwen4 file: block_count 5 (4 decoder + 1 nextn), two
        // block_count-length arrays, and verbatim arrays of other lengths.
        let arr = |n: usize| GgufValue::Array((0..n).map(|i| GgufValue::U32(i as u32 + 1)).collect());
        let real: Vec<(&str, GgufValue)> = vec![
            ("tst.attention.recurrent_layers", arr(5)),
            ("tst.attention.compress_ratios", arr(5)),
            ("tst.ple.layers", arr(1)),
            ("tst.ple.layer_multipliers", arr(3)),
            ("tst.ple.head_offsets", arr(16)),
            ("tst.ple.head_vocab_sizes", arr(16)),
            ("tst.rope.dimension_sections", arr(4)),
        ];
        let dir = testdir("array_rules");
        let src = make_source(&dir, "src.gguf", &real);
        let sp = specs(&src);
        let len = |g: &GgufFile, k: &str| match &g.metadata[k] {
            GgufValue::Array(a) => a.len(),
            v => panic!("{k} not an array: {v:?}"),
        };
        for (r, s) in sp.iter().enumerate() {
            let p = ensure(&src, s, &dir.join(format!("cache{r}")), None).unwrap();
            let g = GgufFile::open(&p).unwrap();
            for k in ["tst.attention.recurrent_layers", "tst.attention.compress_ratios"] {
                assert_eq!(len(&g, k), 4, "{k} truncated to kept layers");
                // truncate-only: values untouched (never divided)
                match &g.metadata[k] {
                    GgufValue::Array(a) => assert_eq!(a.iter().map(|e| e.as_u64().unwrap()).collect::<Vec<_>>(), vec![1, 2, 3, 4]),
                    _ => unreachable!(),
                }
            }
            for (k, n) in [("tst.ple.layers", 1), ("tst.ple.layer_multipliers", 3), ("tst.ple.head_offsets", 16), ("tst.ple.head_vocab_sizes", 16), ("tst.rope.dimension_sections", 4)] {
                assert_eq!(len(&g, k), n, "{k} verbatim");
            }
        }
        // negative control: an unknown array of length block_count still has no rule.
        let bad = make_source(&dir, "bad.gguf", &[("tst.mystery_per_layer", arr(5))]);
        let bsp = specs(&bad);
        let err = ensure(&bad, &bsp[0], &dir.join("cache_bad"), None).unwrap_err();
        assert!(format!("{err:#}").contains("no per-rank rule"), "got: {err:#}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn shared_ple_shard_opens() {
        let dir = testdir("ple_opens");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let paths = prepare_rank_files(&sp, &src, &cache, None).unwrap();
        let sg = GgufFile::open(&src).unwrap();
        let want = tensor_bytes(&sg, PLE_NAME);
        for p in &paths {
            assert!(p.to_str().unwrap().ends_with(".r0of2-00001-of-00002.gguf") || p.to_str().unwrap().ends_with(".r1of2-00001-of-00002.gguf"));
            let g = GgufFile::open(p).unwrap();
            assert_eq!(g.shards.len(), 2);
            let t = g.tensor_info(PLE_NAME).unwrap();
            assert_eq!(t.shard, 1, "PLE resolves to shard 2");
            assert_eq!(g.tensor_location(t).0, shard2_of(p).as_path());
            assert_eq!(tensor_bytes(&g, PLE_NAME), want);
            assert_eq!(g.tensor_info("token_embd.weight").unwrap().shard, 0, "token_embd stays in shard 1");
        }
        assert!(same_file(&shard2_of(&paths[0]), &shard2_of(&paths[1])), "both ranks' shard 2 are the same file");
        assert!(same_file(&shard2_of(&paths[0]), &ple_path(&cache, "src")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ensure_rewrites_on_spec_change() {
        let dir = testdir("spec_change");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let (o1, c) = counted(1);
        let p = ensure_with(&src, &sp[0], &cache, None, &o1).unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 2, "PLE + shard 1 written");
        ensure_with(&src, &sp[0], &cache, None, &o1).unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 2, "unchanged spec reuses both files");
        let (o2, c2) = counted(2);
        ensure_with(&src, &sp[0], &cache, None, &o2).unwrap();
        assert_eq!(c2.load(Ordering::SeqCst), 2, "spec_version change rewrites both files");
        assert_eq!(mc_u64(&read_header(&p).unwrap(), "multicard.spec_version"), Some(2));
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ensure_rejects_truncated() {
        let dir = testdir("truncated");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let (o, c) = counted(SPEC_VERSION);
        let p = ensure_with(&src, &sp[1], &cache, None, &o).unwrap();
        let len = fs::metadata(&p).unwrap().len();
        let before = fs::read(&p).unwrap();
        File::options().write(true).open(&p).unwrap().set_len(len - 1).unwrap();
        ensure_with(&src, &sp[1], &cache, None, &o).unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 3, "truncated shard 1 rewritten, PLE reused");
        assert_eq!(fs::read(&p).unwrap(), before);
        let ple = ple_path(&cache, "src");
        let plen = fs::metadata(&ple).unwrap().len();
        File::options().write(true).open(&ple).unwrap().set_len(plen - 1).unwrap();
        ensure_with(&src, &sp[1], &cache, None, &o).unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 4, "truncated PLE rewritten");
        assert_eq!(fs::metadata(&ple).unwrap().len(), plen);
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn per_layer_arrays_rewritten() {
        let dir = testdir("per_layer");
        let arr = |v: [u32; 5]| GgufValue::Array(v.iter().map(|x| GgufValue::U32(*x)).collect());
        let src = make_source(&dir, "src.gguf", &[("tst.attention.head_count_kv", arr([0, 0, 0, 2, 0])), ("tst.attention.head_count", arr([0, 0, 0, 4, 0]))]);
        let sp = specs(&src);
        let p = ensure(&src, &sp[0], &dir.join("cache"), None).unwrap();
        let g = GgufFile::open(&p).unwrap();
        assert_eq!(g.metadata["tst.attention.head_count_kv"].as_u32_array().unwrap(), vec![0, 0, 0, 1]);
        assert_eq!(g.metadata["tst.attention.head_count"].as_u32_array().unwrap(), vec![0, 0, 0, 2]);
        // An unknown per-layer array is an error naming the key (RT-41).
        let bad = make_source(&dir, "bad.gguf", &[("tst.weird_per_layer", arr([1, 2, 3, 4, 5]))]);
        let e = ensure(&bad, &specs(&bad)[0], &dir.join("cache2"), None).unwrap_err().to_string();
        assert!(e.contains("tst.weird_per_layer"), "{e}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ensure_concurrent_ranks() {
        let dir = testdir("concurrent");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let barrier = Barrier::new(2);
        let paths: Vec<PathBuf> = std::thread::scope(|s| {
            let hs: Vec<_> = sp.iter().map(|spec| {
                let (src, cache, barrier) = (&src, &cache, &barrier);
                s.spawn(move || {
                    barrier.wait();
                    ensure(src, spec, cache, None)
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap().unwrap()).collect()
        });
        let ple = ple_path(&cache, "src");
        let h = read_header(&ple).unwrap();
        let sg = GgufFile::open(&src).unwrap();
        let want = tensor_bytes(&sg, PLE_NAME);
        let all = fs::read(&ple).unwrap();
        assert_eq!(all.len() as u64, h.data_start + want.len() as u64, "PLE length = header + source PLE bytes");
        assert_eq!(&all[h.data_start as usize..], &want[..]);
        assert!(same_file(&shard2_of(&paths[0]), &ple) && same_file(&shard2_of(&paths[1]), &ple));
        assert!(fs::read_dir(&cache).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().contains(".tmp.")), "no temp file left");
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_reuse_checks_crc() {
        let dir = testdir("crc");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let (o, c) = counted(SPEC_VERSION);
        ensure_with(&src, &sp[0], &cache, None, &o).unwrap();
        let ple = ple_path(&cache, "src");
        let good = fs::read(&ple).unwrap();
        let mut bad = good.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xff; // same length, one flipped data byte
        fs::write(&ple, &bad).unwrap();
        ensure_with(&src, &sp[0], &cache, None, &o).unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 3, "flipped byte: PLE rewritten, shard 1 reused");
        assert_eq!(fs::read(&ple).unwrap(), good);
        // Changed source size: both files rewritten.
        make_source(&dir, "src.gguf", &[("general.name", GgufValue::String("changed".into()))]);
        ensure_with(&src, &sp[0], &cache, None, &o).unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 5, "changed source rewrites PLE and shard 1");
        let _ = fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ensure_relinks_on_rewrite() {
        let dir = testdir("relink");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let (o1, _) = counted(1);
        let p = ensure_with(&src, &sp[0], &cache, None, &o1).unwrap();
        assert!(shard2_of(&p).exists());
        let (o2, _) = counted(2);
        let p2 = ensure_with(&src, &sp[0], &cache, None, &o2).unwrap();
        assert_eq!(p, p2);
        let g = GgufFile::open(&p2).unwrap();
        assert_eq!(g.shards.len(), 2);
        assert!(same_file(&shard2_of(&p2), &ple_path(&cache, "src")), "new link valid");
        let _ = fs::remove_dir_all(&dir);
    }

    // Unix only: with the hard link refused, the symlink and the copy fallback exist only on unix by design
    // (`try_symlink` and `free_bytes` are stubs elsewhere, link_shard2 bails), so this path cannot run on Windows.
    #[cfg(unix)]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn link_fallback_symlink() {
        let dir = testdir("symlink");
        let src = make_source(&dir, "src.gguf", &[]);
        let sp = specs(&src);
        let cache = dir.join("cache");
        let o = Opts { no_hard_link: true, ..Opts::default() };
        let p = ensure_with(&src, &sp[0], &cache, None, &o).unwrap();
        assert!(fs::symlink_metadata(shard2_of(&p)).unwrap().file_type().is_symlink(), "shard 2 is a symlink");
        let g = GgufFile::open(&p).unwrap();
        assert_eq!(g.shards.len(), 2);
        assert_eq!(tensor_bytes(&g, PLE_NAME), tensor_bytes(&GgufFile::open(&src).unwrap(), PLE_NAME));
        let _ = fs::remove_dir_all(&dir);
    }
}
