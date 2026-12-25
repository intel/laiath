// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Minimal hand-rolled safetensors reader supporting single-shard and
//! multi-shard (HuggingFace `model.safetensors.index.json`) layouts.
//!
//! Safetensors format (per shard):
//!   `[u64 le header_len] [header_len bytes JSON] [raw tensor data]`
//!
//! Multi-shard index format (HF convention):
//! ```json
//! {
//!   "metadata": { "total_size": <bytes> },
//!   "weight_map": {
//!     "tensor.name": "model-00003-of-00005.safetensors",
//!     ...
//!   }
//! }
//! ```
//!
//! This loader keeps one `File` handle per shard (max ~5) to avoid
//! per-tensor `open()` syscalls while loading a multi-GB model, and reads
//! tensors on demand — so peak host memory stays bounded by the
//! largest single tensor rather than the full file size. That matters
//! on iGPU UMA where we have 24 GB to split between weights, scratch,
//! and KV cache.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};

// ---------------------------------------------------------------------------
// Dtype
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorDtype {
    Bf16,
    F16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
}

impl SafetensorDtype {
    #[allow(clippy::should_implement_trait)] // fallible inherent parser; FromStr would change the pub API
    pub fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "BF16" => Self::Bf16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F64" => Self::F64,
            "I8" => Self::I8,
            "I16" => Self::I16,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "U8" => Self::U8,
            "U16" => Self::U16,
            "U32" => Self::U32,
            "U64" => Self::U64,
            "BOOL" => Self::Bool,
            other => bail!("unsupported safetensor dtype: {other:?}"),
        })
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::Bf16 | Self::F16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

// ---------------------------------------------------------------------------
// TensorInfo
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: SafetensorDtype,
    pub shape: Vec<usize>,
    /// Byte offsets within the tensor-data section (AFTER the header).
    pub data_offsets: (u64, u64),
    /// Index into `SafetensorsIndex::shards`.
    pub shard_idx: usize,
}

impl TensorInfo {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn byte_size(&self) -> usize {
        (self.data_offsets.1 - self.data_offsets.0) as usize
    }
}

// ---------------------------------------------------------------------------
// Per-shard state
// ---------------------------------------------------------------------------

struct Shard {
    path: PathBuf,
    /// File handle kept open for the lifetime of the loader.
    file: File,
    /// Absolute file offset where tensor data starts (= 8 + header_len).
    data_offset: u64,
}

// ---------------------------------------------------------------------------
// SafetensorsIndex
// ---------------------------------------------------------------------------

/// Unified view over one or more safetensor shards.
///
/// Construct with [`load_single`] for a standalone `.safetensors` file (e.g.
/// the DFlash draft), or [`load_multi_shard`] for a HuggingFace-style index
/// JSON (`model.safetensors.index.json` alongside 5 shards, Qwen3-8B).
pub struct SafetensorsIndex {
    /// Tensor name → metadata (+ which shard holds it).
    tensors: HashMap<String, TensorInfo>,
    /// One entry per shard file.
    shards: Vec<Shard>,
}

impl SafetensorsIndex {
    /// Load a single-shard safetensors file (no index.json).
    pub fn load_single(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path)
            .with_context(|| format!("opening safetensors shard {path:?}"))?;
        let (tensor_map, data_offset) = parse_header(&path, &mut file)?;

        let tensors = tensor_map
            .into_iter()
            .map(|(name, info)| (
                name,
                TensorInfo {
                    dtype: info.dtype,
                    shape: info.shape,
                    data_offsets: info.data_offsets,
                    shard_idx: 0,
                },
            ))
            .collect();
        let shard = Shard { path, file, data_offset };
        Ok(Self { tensors, shards: vec![shard] })
    }

    /// Load a multi-shard HuggingFace layout:
    ///
    /// - `index_json_path` points at `model.safetensors.index.json`.
    /// - Shard files sit in the same directory, named by the `weight_map`.
    pub fn load_multi_shard(index_json_path: impl AsRef<Path>) -> Result<Self> {
        let index_path = index_json_path.as_ref();
        let base_dir = index_path.parent().ok_or_else(|| {
            anyhow!("index path {index_path:?} has no parent directory")
        })?;

        let index_bytes = std::fs::read(index_path)
            .with_context(|| format!("reading {index_path:?}"))?;
        let index_json: serde_json::Value = serde_json::from_slice(&index_bytes)
            .with_context(|| format!("parsing {index_path:?}"))?;

        let weight_map = index_json.get("weight_map").and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("index json missing weight_map object"))?;

        // Collect the distinct shard filenames in the order we first see them.
        let mut shard_name_to_idx: HashMap<String, usize> = HashMap::new();
        let mut shard_names: Vec<String> = Vec::new();
        for (_tensor_name, shard_name_val) in weight_map.iter() {
            let shard_name = shard_name_val.as_str().ok_or_else(|| {
                anyhow!("weight_map value {shard_name_val:?} is not a string")
            })?;
            if !shard_name_to_idx.contains_key(shard_name) {
                shard_name_to_idx.insert(shard_name.to_string(), shard_names.len());
                shard_names.push(shard_name.to_string());
            }
        }

        // Open each shard once and parse its header.
        let mut shards = Vec::with_capacity(shard_names.len());
        // tensor-name → (shard_idx, shard-local TensorInfo)
        let mut all_tensors: HashMap<String, (usize, ParsedTensor)> = HashMap::new();

        for (shard_idx, shard_name) in shard_names.iter().enumerate() {
            let shard_path = base_dir.join(shard_name);
            let mut file = File::open(&shard_path)
                .with_context(|| format!("opening safetensors shard {shard_path:?}"))?;
            let (tensor_map, data_offset) = parse_header(&shard_path, &mut file)?;

            for (name, info) in tensor_map {
                if let Some(prev) = all_tensors.insert(name.clone(), (shard_idx, info)) {
                    bail!(
                        "tensor {name:?} appears in both shard {prev_shard} and shard {shard_name}",
                        prev_shard = shard_names[prev.0],
                    );
                }
            }

            shards.push(Shard {
                path: shard_path,
                file,
                data_offset,
            });
        }

        // Cross-check: every name listed in index.json must be present in one
        // of the shard headers (prevents silent mismatches between index and
        // actual shard contents).
        for tensor_name in weight_map.keys() {
            if !all_tensors.contains_key(tensor_name) {
                bail!(
                    "index.json lists {tensor_name:?} but no shard header contains it"
                );
            }
        }

        let tensors = all_tensors
            .into_iter()
            .map(|(name, (shard_idx, info))| {
                (
                    name,
                    TensorInfo {
                        dtype: info.dtype,
                        shape: info.shape,
                        data_offsets: info.data_offsets,
                        shard_idx,
                    },
                )
            })
            .collect();

        Ok(Self { tensors, shards })
    }

    /// All tensor names, unordered.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Read the raw bytes of a tensor (dtype-agnostic). Zero-allocates on the
    /// common path via `Vec::with_capacity + read_exact`.
    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self.tensors.get(name)
            .ok_or_else(|| anyhow!("tensor {name:?} not found in index"))?
            .clone();
        let shard = &mut self.shards[info.shard_idx];
        let file_offset = shard.data_offset + info.data_offsets.0;
        let byte_size = (info.data_offsets.1 - info.data_offsets.0) as usize;

        shard.file.seek(SeekFrom::Start(file_offset))
            .with_context(|| format!("seek to {file_offset} in {:?}", shard.path))?;
        let mut buf = vec![0u8; byte_size];
        shard.file.read_exact(&mut buf)
            .with_context(|| format!(
                "reading {byte_size} bytes for tensor {name:?} at {:?}",
                shard.path
            ))?;
        Ok(buf)
    }

    /// Read a BF16 tensor into a `Vec<u16>` (BF16 bit pattern reinterpreted).
    pub fn read_tensor_bf16(&mut self, name: &str) -> Result<Vec<u16>> {
        let info = self.tensor_info(name)
            .ok_or_else(|| anyhow!("tensor {name:?} not found"))?;
        if info.dtype != SafetensorDtype::Bf16 {
            bail!("tensor {name:?} is {:?}, not BF16", info.dtype);
        }
        let bytes = self.read_tensor_bytes(name)?;
        if bytes.len() % 2 != 0 {
            bail!("bf16 tensor {name:?} has odd byte length {}", bytes.len());
        }
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out)
    }

    /// Read an F32 tensor into a `Vec<f32>`.
    pub fn read_tensor_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor_info(name)
            .ok_or_else(|| anyhow!("tensor {name:?} not found"))?;
        if info.dtype != SafetensorDtype::F32 {
            bail!("tensor {name:?} is {:?}, not F32", info.dtype);
        }
        let bytes = self.read_tensor_bytes(name)?;
        if bytes.len() % 4 != 0 {
            bail!("f32 tensor {name:?} has byte length {} not a multiple of 4", bytes.len());
        }
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Total declared byte size across all tensors (sanity-check number).
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values()
            .map(|t| t.data_offsets.1 - t.data_offsets.0)
            .sum()
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }
}

// ---------------------------------------------------------------------------
// Header parsing
// ---------------------------------------------------------------------------

struct ParsedTensor {
    dtype: SafetensorDtype,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

/// Parse the 8-byte header length + JSON header from `file`, leaving the
/// file cursor just past the header (at the start of tensor data).
///
/// Returns `(tensor_map, absolute_data_offset)`.
fn parse_header(
    shard_path: &Path,
    file: &mut File,
) -> Result<(HashMap<String, ParsedTensor>, u64)> {
    file.seek(SeekFrom::Start(0))
        .with_context(|| format!("seek to 0 in {shard_path:?}"))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .with_context(|| format!("reading header len from {shard_path:?}"))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > 100 * 1024 * 1024 {
        bail!("safetensors header of {header_len} bytes is implausibly large ({shard_path:?})");
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)
        .with_context(|| format!("reading {header_len}-byte header from {shard_path:?}"))?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("parsing safetensors header JSON in {shard_path:?}"))?;

    let obj = header.as_object().ok_or_else(|| {
        anyhow!("safetensors header is not a JSON object in {shard_path:?}")
    })?;

    let mut out = HashMap::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let entry = val.as_object().ok_or_else(|| {
            anyhow!("entry {name:?} in {shard_path:?} is not a JSON object")
        })?;
        let dtype_str = entry.get("dtype").and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("tensor {name:?} missing dtype"))?;
        let dtype = SafetensorDtype::from_str(dtype_str)?;

        let shape: Vec<usize> = entry.get("shape").and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("tensor {name:?} missing shape"))?
            .iter()
            .map(|v| v.as_u64().map(|u| u as usize).ok_or_else(|| {
                anyhow!("tensor {name:?} shape has non-integer entry")
            }))
            .collect::<Result<_>>()?;

        let offsets: Vec<u64> = entry.get("data_offsets").and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("tensor {name:?} missing data_offsets"))?
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| {
                anyhow!("tensor {name:?} data_offsets has non-integer entry")
            }))
            .collect::<Result<_>>()?;
        if offsets.len() != 2 {
            bail!("tensor {name:?} data_offsets has {} entries, expected 2", offsets.len());
        }

        // Consistency: declared byte range must match shape × dtype.byte_size.
        let expected_bytes = shape.iter().product::<usize>() * dtype.byte_size();
        let actual_bytes = (offsets[1] - offsets[0]) as usize;
        if expected_bytes != actual_bytes {
            bail!(
                "tensor {name:?}: declared {dtype:?} × shape {shape:?} = {expected_bytes} bytes, \
                 but data_offsets span {actual_bytes} bytes in {shard_path:?}"
            );
        }

        out.insert(name.clone(), ParsedTensor {
            dtype,
            shape,
            data_offsets: (offsets[0], offsets[1]),
        });
    }

    // Absolute offset into the file at which tensor data begins.
    let data_offset = 8 + header_len;
    Ok((out, data_offset))
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use std::io::Write;

    fn cdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("qpc-st-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_st(path: &Path, header: &str, data: &[u8]) {
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(data).unwrap();
    }

    fn load_err(dir: &Path, header: &str) -> String {
        let p = dir.join("e.safetensors");
        write_st(&p, header, &[0u8; 16]);
        match SafetensorsIndex::load_single(&p) {
            Ok(_) => panic!("expected error for header {header}"),
            Err(e) => format!("{e:#}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_header_variants() {
        let dir = cdir("hdr");
        // dtype table
        for (s, sz) in [
            ("BF16", 2), ("F16", 2), ("F32", 4), ("F64", 8), ("I8", 1), ("I16", 2),
            ("I32", 4), ("I64", 8), ("U8", 1), ("U16", 2), ("U32", 4), ("U64", 8), ("BOOL", 1),
        ] {
            assert_eq!(SafetensorDtype::from_str(s).unwrap().byte_size(), sz, "{s}");
        }
        assert!(SafetensorDtype::from_str("NOPE").is_err());

        // single shard: bf16 [2] (4 B) + f32 [2] (8 B) + metadata entry
        let hdr = r#"{"__metadata__":{"a":"b"},"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&0x3f80u16.to_le_bytes());
        data.extend_from_slice(&0x4000u16.to_le_bytes());
        data.extend_from_slice(&1.5f32.to_le_bytes());
        data.extend_from_slice(&(-2.0f32).to_le_bytes());
        let p = dir.join("one.safetensors");
        write_st(&p, hdr, &data);
        let mut idx = SafetensorsIndex::load_single(&p).unwrap();
        assert_eq!(idx.num_shards(), 1);
        assert_eq!(idx.total_tensor_bytes(), 12);
        let mut names: Vec<&str> = idx.tensor_names().collect();
        names.sort();
        assert_eq!(names, vec!["w", "x"]);
        let ti = idx.tensor_info("w").unwrap();
        assert_eq!(ti.num_elements(), 2);
        assert_eq!(ti.byte_size(), 4);
        assert!(idx.tensor_info("zz").is_none());
        assert_eq!(idx.read_tensor_bf16("w").unwrap(), vec![0x3f80, 0x4000]);
        assert_eq!(idx.read_tensor_f32("x").unwrap(), vec![1.5, -2.0]);
        assert_eq!(idx.read_tensor_bytes("w").unwrap().len(), 4);
        assert!(idx.read_tensor_bytes("zz").is_err());
        assert!(idx.read_tensor_bf16("zz").is_err());
        assert!(idx.read_tensor_f32("zz").is_err());
        assert!(idx.read_tensor_bf16("x").is_err()); // dtype mismatch
        assert!(idx.read_tensor_f32("w").is_err());
        assert!(SafetensorsIndex::load_single(dir.join("missing.safetensors")).is_err());

        // truncated tensor data -> read_exact error
        let hdr_t = r#"{"t":{"dtype":"U8","shape":[64],"data_offsets":[0,64]}}"#;
        let pt = dir.join("trunc.safetensors");
        write_st(&pt, hdr_t, &[1u8; 8]);
        let mut it = SafetensorsIndex::load_single(&pt).unwrap();
        assert!(it.read_tensor_bytes("t").is_err());

        // header error variants
        let big = dir.join("big.safetensors");
        std::fs::write(&big, ((100u64 * 1024 * 1024) + 1).to_le_bytes()).unwrap();
        let e = format!("{:#}", SafetensorsIndex::load_single(&big).err().unwrap());
        assert!(e.contains("implausibly large"), "{e}");
        let short = dir.join("short.safetensors");
        std::fs::write(&short, [1u8, 2, 3]).unwrap();
        assert!(SafetensorsIndex::load_single(&short).is_err());
        let trunc_hdr = dir.join("trunchdr.safetensors");
        std::fs::write(&trunc_hdr, 50u64.to_le_bytes()).unwrap();
        assert!(SafetensorsIndex::load_single(&trunc_hdr).is_err());
        assert!(load_err(&dir, "not json {").contains("parsing safetensors header JSON"));
        assert!(load_err(&dir, "[1,2]").contains("not a JSON object"));
        assert!(load_err(&dir, r#"{"a":5}"#).contains("is not a JSON object"));
        assert!(load_err(&dir, r#"{"a":{"shape":[1],"data_offsets":[0,1]}}"#).contains("missing dtype"));
        assert!(load_err(&dir, r#"{"a":{"dtype":"XX","shape":[1],"data_offsets":[0,1]}}"#).contains("unsupported"));
        assert!(load_err(&dir, r#"{"a":{"dtype":"U8","data_offsets":[0,1]}}"#).contains("missing shape"));
        assert!(load_err(&dir, r#"{"a":{"dtype":"U8","shape":["x"],"data_offsets":[0,1]}}"#).contains("non-integer"));
        assert!(load_err(&dir, r#"{"a":{"dtype":"U8","shape":[1]}}"#).contains("missing data_offsets"));
        assert!(load_err(&dir, r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":["x",1]}}"#).contains("non-integer"));
        assert!(load_err(&dir, r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1,2]}}"#).contains("expected 2"));
        assert!(load_err(&dir, r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,1]}}"#).contains("declared"));

        // multi shard
        let s0 = dir.join("s0.safetensors");
        let s1 = dir.join("s1.safetensors");
        write_st(&s0, r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#, &[7, 8]);
        write_st(&s1, r#"{"b":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}"#, &[1, 2, 3]);
        let ij = dir.join("model.safetensors.index.json");
        std::fs::write(&ij, r#"{"weight_map":{"a":"s0.safetensors","b":"s1.safetensors"}}"#).unwrap();
        let mut m = SafetensorsIndex::load_multi_shard(&ij).unwrap();
        assert_eq!(m.num_shards(), 2);
        assert_eq!(m.total_tensor_bytes(), 5);
        assert_eq!(m.read_tensor_bytes("a").unwrap(), vec![7, 8]);
        assert_eq!(m.read_tensor_bytes("b").unwrap(), vec![1, 2, 3]);

        // multi-shard errors
        let mj = |name: &str, body: &str| {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            format!("{:#}", SafetensorsIndex::load_multi_shard(&p).err().unwrap())
        };
        assert!(SafetensorsIndex::load_multi_shard(dir.join("none.json")).is_err());
        assert!(mj("bad.json", "{{").contains("parsing"));
        assert!(mj("nowm.json", "{}").contains("weight_map"));
        assert!(mj("nostr.json", r#"{"weight_map":{"a":1}}"#).contains("not a string"));
        assert!(mj("noshard.json", r#"{"weight_map":{"a":"gone.safetensors"}}"#).contains("opening"));
        assert!(mj("missing.json", r#"{"weight_map":{"a":"s0.safetensors","zz":"s0.safetensors"}}"#)
            .contains("no shard header contains"));
        // same tensor name in two shards
        let s2 = dir.join("s2.safetensors");
        write_st(&s2, r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#, &[9]);
        assert!(mj("dup.json", r#"{"weight_map":{"a":"s0.safetensors","c":"s2.safetensors"}}"#)
            .contains("appears in both"));
        // path with no parent
        assert!(SafetensorsIndex::load_multi_shard("").is_err());
    }
}
