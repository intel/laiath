// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// GGUF file parser for LAIATH.
//
// GGUF v3 format (from gguf.h):
//   1. Magic "GGUF" (4 bytes)
//   2. Version (u32)
//   3. Number of tensors (i64)
//   4. Number of KV pairs (i64)
//   5. KV pairs: key (string) + type + value
//   6. Tensor descriptors: name + ndim + dims + type + offset
//   7. Tensor data blob (aligned)
//
// This parser reads metadata and tensor info without loading tensor data.
// Tensor data is accessed via mmap at runtime.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::{Path, PathBuf};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid magic: expected GGUF, got {0:?}")]
    InvalidMagic([u8; 4]),
    #[error("unsupported version: {0}")]
    UnsupportedVersion(u32),
    #[error("key not found: {0}")]
    KeyNotFound(String),
    #[error("type mismatch for key '{key}': expected {expected}, got {got}")]
    TypeMismatch { key: String, expected: &'static str, got: u32 },
    #[error("unknown gguf value type: {0}")]
    UnknownType(u32),
    #[error("GGUF header limit: {0}")]
    HeaderLimit(String),
    #[error("split gguf: {0}")]
    Split(String),
}

const MAX_STRING_BYTES: u64 = 64 << 20;
const MAX_ARRAY_ELEMS: u64 = 16_777_216;
const MAX_N_KV: u64 = 65_536;
const MAX_N_TENSORS: u64 = 1_048_576;
const MAX_N_DIMS: u32 = 8;
const MAX_TOTAL_VALUES: u64 = 8_388_608;
const MAX_TOTAL_STRING_BYTES: u64 = 128 << 20;
const MAX_ARRAY_DEPTH: u32 = 4;
const PREALLOC_CAP: u64 = 4096;

fn prealloc(count: u64) -> usize {
    count.min(PREALLOC_CAP) as usize
}

/// Per-file parse budget: the file length plus running totals.
struct Budget {
    file_len: u64,
    values_left: u64,
    string_bytes_left: u64,
}

impl Budget {
    /// `n` (a count or length read from the file) must be <= the absolute cap and <= the file length.
    fn check(&self, what: &str, n: u64, cap: u64, cap_label: &str) -> Result<(), GgufError> {
        if n > cap {
            return Err(GgufError::HeaderLimit(format!("{what} {n} exceeds {cap_label} cap / file size {}", self.file_len)));
        }
        if n > self.file_len {
            return Err(GgufError::HeaderLimit(format!("{what} {n} exceeds file size {}", self.file_len)));
        }
        Ok(())
    }

    fn take_values(&mut self, n: u64) -> Result<(), GgufError> {
        if n > self.values_left {
            return Err(GgufError::HeaderLimit(format!(
                "total value count exceeds {MAX_TOTAL_VALUES} per-file total cap (needs {n} more, {} left)", self.values_left)));
        }
        self.values_left -= n;
        Ok(())
    }
}

// GGUF value types
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) => Some(*v as u32),
            Self::U64(v) => Some(*v as u32),
            _ => None,
        }
    }
    /// Non-negative integer value as u64 (U8/U16/U32/U64/I32/I64).
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I32(v) => u64::try_from(*v).ok(),
            Self::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u32_array(&self) -> Option<Vec<u32>> {
        match self {
            Self::Array(arr) => arr.iter().map(|v| v.as_u32()).collect(),
            _ => None,
        }
    }
    pub fn as_bool_array(&self) -> Option<Vec<bool>> {
        match self {
            Self::Array(arr) => {
                arr.iter().map(|v| match v {
                    GgufValue::Bool(b) => Some(*b),
                    GgufValue::I8(b) => Some(*b != 0),
                    GgufValue::U8(b) => Some(*b != 0),
                    _ => None,
                }).collect()
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    pub dtype: u32,     // ggml_type enum
    pub offset: u64,    // offset in data blob of the owning shard
    pub n_elements: u64,
    /// Index into `GgufFile::shards` of the file holding this tensor's data (0 for single-file models).
    pub shard: u16,
}

impl TensorInfo {
    pub fn dtype_name(&self) -> &'static str {
        match self.dtype {
            0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1",
            6 => "Q5_0", 7 => "Q5_1", 8 => "Q8_0", 9 => "Q8_1",
            10 => "Q2_K", 11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K",
            14 => "Q6_K", 15 => "Q8_K", 30 => "BF16",
            16 => "IQ2_XXS", 20 => "IQ4_NL", 21 => "IQ3_S", 22 => "IQ2_S",
            23 => "IQ4_XS", 29 => "IQ1_M", 40 => "NVFP4", 42 => "Q2_0",
            143 => "PTQ1_0",
            _ => "unknown",
        }
    }
}

/// One file of a (possibly split) GGUF model.
#[derive(Debug, Clone)]
pub struct GgufShard {
    pub path: PathBuf,
    /// Byte offset where this shard's tensor data begins.
    pub data_offset: u64,
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_map: HashMap<String, usize>,
    pub data_offset: u64,  // byte offset where tensor data begins (shard 0)
    pub alignment: u64,
    /// Shard table; shard 0 is `path` / `data_offset`. Single-file models hold exactly one entry.
    pub shards: Vec<GgufShard>,
}

struct ParsedShard {
    version: u32,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    data_offset: u64,
    alignment: u64,
}

fn split_u32(metadata: &HashMap<String, GgufValue>, key: &str) -> Option<u32> {
    match metadata.get(key)? {
        GgufValue::U16(v) => Some(*v as u32),
        GgufValue::U8(v) => Some(*v as u32),
        v => v.as_u32(),
    }
}

/// Upper bound on `split.count`: a tensor's owning shard is a `u16` (`TensorInfo::shard`), and the bound
/// keeps a crafted header from making `split_shard_paths` allocate one `PathBuf` per claimed shard.
const MAX_SPLIT_COUNT: u32 = u16::MAX as u32;

/// Shard paths `<stem>-0000k-of-0000n.gguf` for k = 1..=count, derived from shard 1's path.
pub fn split_shard_paths(first: &Path, count: u32) -> Result<Vec<PathBuf>, GgufError> {
    if count == 0 {
        return Err(GgufError::Split("split.count is 0".into()));
    }
    if count > MAX_SPLIT_COUNT {
        return Err(GgufError::Split(format!("split.count {count} exceeds limit {MAX_SPLIT_COUNT}")));
    }
    let name = first.file_name().and_then(|n| n.to_str())
        .ok_or_else(|| GgufError::Split(format!("bad shard path {}", first.display())))?;
    let stem = name.strip_suffix(".gguf")
        .ok_or_else(|| GgufError::Split(format!("shard name {name} does not end in .gguf")))?;
    // Tail `-NNNNN-of-NNNNN` (15 bytes).
    let tail = 15;
    let ok = stem.len() > tail && stem.is_char_boundary(stem.len() - tail) && {
        let tb = &stem.as_bytes()[stem.len() - tail..];
        tb[0] == b'-' && &tb[6..10] == b"-of-"
            && tb[1..6].iter().all(u8::is_ascii_digit) && tb[10..].iter().all(u8::is_ascii_digit)
    };
    if !ok {
        return Err(GgufError::Split(format!("shard name {name} is not <stem>-0000k-of-0000n.gguf")));
    }
    let prefix = &stem[..stem.len() - tail];
    let dir = first.parent().map(Path::to_path_buf).unwrap_or_default();
    Ok((1..=count).map(|k| dir.join(format!("{prefix}-{k:05}-of-{count:05}.gguf"))).collect())
}

fn parse_one(path: &Path) -> Result<ParsedShard, GgufError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut bud = Budget { file_len, values_left: MAX_TOTAL_VALUES, string_bytes_left: MAX_TOTAL_STRING_BYTES };
        let mut r = BufReader::new(file);

        // 1. Magic
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        // 2. Version
        let version = read_u32(&mut r)?;
        if version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        // 3. Counts
        let n_tensors = read_u64(&mut r)?;
        let n_kv = read_u64(&mut r)?;
        bud.check("n_tensors", n_tensors, MAX_N_TENSORS, "1048576")?;
        bud.check("n_kv", n_kv, MAX_N_KV, "65536")?;

        // 4. KV pairs
        let mut metadata = HashMap::with_capacity(prealloc(n_kv));
        for _ in 0..n_kv {
            let key = read_string(&mut r, &mut bud)?;
            let value = read_value(&mut r, &mut bud)?;
            metadata.insert(key, value);
        }

        // Get alignment
        let alignment = metadata.get("general.alignment")
            .and_then(|v| v.as_u32())
            .map(|v| v as u64)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(GgufError::HeaderLimit(format!("general.alignment {alignment} is not a non-zero power of two")));
        }

        // 5. Tensor descriptors
        let mut tensors = Vec::with_capacity(prealloc(n_tensors));
        let mut descriptors = Vec::new();
        for _ in 0..n_tensors as usize {
            let name = read_string(&mut r, &mut bud)?;
            let n_dims = read_u32(&mut r)?;
            if n_dims > MAX_N_DIMS {
                return Err(GgufError::HeaderLimit(format!("tensor {name} n_dims {n_dims} exceeds {MAX_N_DIMS} cap / file size {file_len}")));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            let mut n_elements = 1u64;
            for _ in 0..n_dims {
                let d = read_i64(&mut r)? as u64;
                n_elements = n_elements.checked_mul(d).ok_or_else(|| {
                    GgufError::HeaderLimit(format!("tensor {name} n_elements overflows u64 at dim {d} (file size {file_len})"))
                })?;
                dims.push(d);
            }
            let dtype = read_u32(&mut r)?;
            let offset = read_u64(&mut r)?;
            descriptors.push(offset);

            tensors.push(TensorInfo { name, n_dims, dims, dtype, offset, n_elements, shard: 0 });
        }

        // 6. Data offset = current position, aligned
        let current_pos = r.stream_position()?;
        let data_offset = align_up(current_pos, alignment);
        for (t, &offset) in tensors.iter().zip(&descriptors) {
            if data_offset.checked_add(offset).is_none_or(|p| p > file_len) {
                return Err(GgufError::HeaderLimit(format!(
                    "tensor {} data starts past end of file (data offset {data_offset} + {offset} > file size {file_len})", t.name)));
            }
        }

        Ok(ParsedShard { version, metadata, tensors, data_offset, alignment })
}

impl GgufFile {
    /// Open a GGUF file. When shard 1 of a split model is given (`split.count > 1`), the sibling shards
    /// are parsed too (header only) and every tensor records its owning shard.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref().to_path_buf();
        let ParsedShard { version, metadata, mut tensors, data_offset, alignment } = parse_one(&path)?;
        let mut shards = vec![GgufShard { path: path.clone(), data_offset }];

        let count = split_u32(&metadata, "split.count").unwrap_or(0);
        if count > 1 {
            let paths = split_shard_paths(&path, count)?;
            for (k, p) in paths.iter().enumerate().skip(1) {
                let sib = parse_one(p)?;
                if let Some(no) = split_u32(&sib.metadata, "split.no") {
                    if no as usize != k {
                        return Err(GgufError::Split(format!(
                            "{} has split.no {no}, expected {k}", p.display())));
                    }
                }
                shards.push(GgufShard { path: p.clone(), data_offset: sib.data_offset });
                tensors.extend(sib.tensors.into_iter().map(|mut t| { t.shard = k as u16; t }));
            }
        }

        let tensor_map = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { path, version, metadata, tensors, tensor_map, data_offset, alignment, shards })
    }

    pub fn get_str(&self, key: &str) -> Result<&str, GgufError> {
        self.metadata.get(key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| GgufError::KeyNotFound(key.to_string()))
    }

    pub fn get_u32(&self, key: &str) -> Result<u32, GgufError> {
        self.metadata.get(key)
            .and_then(|v| v.as_u32())
            .ok_or_else(|| GgufError::KeyNotFound(key.to_string()))
    }

    pub fn get_f32(&self, key: &str) -> Result<f32, GgufError> {
        self.metadata.get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| GgufError::KeyNotFound(key.to_string()))
    }

    /// Array of non-negative integers (U8/U16/U32/U64/I32/I64) as `Vec<u64>`.
    pub fn get_u64_array(&self, key: &str) -> Result<Vec<u64>, GgufError> {
        match self.metadata.get(key) {
            None => Err(GgufError::KeyNotFound(key.to_string())),
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_u64())
                .collect::<Option<Vec<u64>>>()
                .ok_or_else(|| GgufError::TypeMismatch {
                    key: key.to_string(),
                    expected: "array of unsigned integers",
                    got: GGUF_TYPE_ARRAY,
                }),
            Some(_) => Err(GgufError::TypeMismatch {
                key: key.to_string(),
                expected: "array",
                got: GGUF_TYPE_ARRAY,
            }),
        }
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_map.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Data offset of a shard-0 tensor (single-file models, mtp, vit, dflash). Split-aware callers use `tensor_location`.
    pub fn tensor_data_offset(&self, tensor: &TensorInfo) -> u64 {
        debug_assert_eq!(tensor.shard, 0, "tensor_data_offset on a non-first shard tensor; use tensor_location");
        self.data_offset + tensor.offset
    }

    /// Owning shard file and absolute byte offset of a tensor's data.
    pub fn tensor_location(&self, tensor: &TensorInfo) -> (&Path, u64) {
        let sh = &self.shards[tensor.shard as usize];
        (sh.path.as_path(), sh.data_offset + tensor.offset)
    }
}

fn align_up(v: u64, alignment: u64) -> u64 {
    v.div_ceil(alignment) * alignment
}

fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_i8(r: &mut impl Read) -> io::Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_u16(r: &mut impl Read) -> io::Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_i16(r: &mut impl Read) -> io::Result<i16> {
    Ok(read_u16(r)? as i16)
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32(r: &mut impl Read) -> io::Result<i32> {
    Ok(read_u32(r)? as i32)
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64(r: &mut impl Read) -> io::Result<i64> {
    Ok(read_u64(r)? as i64)
}

fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

fn read_string(r: &mut impl Read, bud: &mut Budget) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    bud.check("string length", len, MAX_STRING_BYTES, "64 MiB")?;
    if len > bud.string_bytes_left {
        return Err(GgufError::HeaderLimit(format!(
            "string length {len} exceeds 128 MiB per-file total string cap ({} bytes left)", bud.string_bytes_left)));
    }
    bud.string_bytes_left -= len;
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_value(r: &mut impl Read, bud: &mut Budget) -> Result<GgufValue, GgufError> {
    let vtype = read_u32(r)?;
    bud.take_values(1)?;
    read_value_of_type(r, vtype, bud, 0)
}

/// `depth` = number of enclosing arrays.
fn read_value_of_type(r: &mut impl Read, vtype: u32, bud: &mut Budget, depth: u32) -> Result<GgufValue, GgufError> {
    match vtype {
        GGUF_TYPE_UINT8 => Ok(GgufValue::U8(read_u8(r)?)),
        GGUF_TYPE_INT8 => Ok(GgufValue::I8(read_i8(r)?)),
        GGUF_TYPE_UINT16 => Ok(GgufValue::U16(read_u16(r)?)),
        GGUF_TYPE_INT16 => Ok(GgufValue::I16(read_i16(r)?)),
        GGUF_TYPE_UINT32 => Ok(GgufValue::U32(read_u32(r)?)),
        GGUF_TYPE_INT32 => Ok(GgufValue::I32(read_i32(r)?)),
        GGUF_TYPE_FLOAT32 => Ok(GgufValue::F32(read_f32(r)?)),
        GGUF_TYPE_BOOL => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        GGUF_TYPE_STRING => Ok(GgufValue::String(read_string(r, bud)?)),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            bud.check("array count", count, MAX_ARRAY_ELEMS, "16777216")?;
            if count > 0 && depth >= MAX_ARRAY_DEPTH {
                return Err(GgufError::HeaderLimit(format!("array nesting depth exceeds {MAX_ARRAY_DEPTH} cap (file size {})", bud.file_len)));
            }
            bud.take_values(count)?;
            let mut arr = Vec::with_capacity(prealloc(count));
            for _ in 0..count {
                arr.push(read_value_of_type(r, elem_type, bud, depth + 1)?);
            }
            Ok(GgufValue::Array(arr))
        }
        GGUF_TYPE_UINT64 => Ok(GgufValue::U64(read_u64(r)?)),
        GGUF_TYPE_INT64 => Ok(GgufValue::I64(read_i64(r)?)),
        GGUF_TYPE_FLOAT64 => Ok(GgufValue::F64(read_f64(r)?)),
        _ => Err(GgufError::UnknownType(vtype)),
    }
}

/// Test-only GGUF v3 byte writer (0 tensors) shared by downstream fixtures.
#[doc(hidden)]
pub mod test_support {
    use super::*;

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn type_of(v: &GgufValue) -> u32 {
        match v {
            GgufValue::U8(_) => GGUF_TYPE_UINT8,
            GgufValue::I8(_) => GGUF_TYPE_INT8,
            GgufValue::U16(_) => GGUF_TYPE_UINT16,
            GgufValue::I16(_) => GGUF_TYPE_INT16,
            GgufValue::U32(_) => GGUF_TYPE_UINT32,
            GgufValue::I32(_) => GGUF_TYPE_INT32,
            GgufValue::F32(_) => GGUF_TYPE_FLOAT32,
            GgufValue::Bool(_) => GGUF_TYPE_BOOL,
            GgufValue::String(_) => GGUF_TYPE_STRING,
            GgufValue::Array(_) => GGUF_TYPE_ARRAY,
            GgufValue::U64(_) => GGUF_TYPE_UINT64,
            GgufValue::I64(_) => GGUF_TYPE_INT64,
            GgufValue::F64(_) => GGUF_TYPE_FLOAT64,
        }
    }

    fn put_payload(out: &mut Vec<u8>, v: &GgufValue) {
        match v {
            GgufValue::U8(x) => out.push(*x),
            GgufValue::I8(x) => out.push(*x as u8),
            GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::Bool(x) => out.push(*x as u8),
            GgufValue::String(x) => put_str(out, x),
            GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::Array(items) => {
                // An empty array has no element to infer a type from: write STRING.
                let et = items.first().map_or(GGUF_TYPE_STRING, type_of);
                out.extend_from_slice(&et.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for it in items {
                    put_payload(out, it);
                }
            }
        }
    }

    /// GGUF v3 bytes holding `kv` and zero tensors.
    pub fn gguf_bytes(kv: &[(&str, GgufValue)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            put_str(&mut out, k);
            out.extend_from_slice(&type_of(v).to_le_bytes());
            put_payload(&mut out, v);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_bytes_roundtrip() {
        let kv = [
            ("general.architecture", GgufValue::String("qwen35".into())),
            ("flag", GgufValue::Bool(true)),
            ("n", GgufValue::U32(42)),
            ("names", GgufValue::Array(vec![GgufValue::String("a".into()), GgufValue::String("bc".into())])),
            ("ids", GgufValue::Array(vec![GgufValue::I32(-1), GgufValue::I32(7)])),
            ("empty", GgufValue::Array(vec![])),
        ];
        let bytes = test_support::gguf_bytes(&kv);
        let path = std::env::temp_dir().join(format!("laiath_gguf_roundtrip_{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let g = GgufFile::open(&path);
        let _ = std::fs::remove_file(&path);
        let g = g.expect("open");
        assert_eq!(g.version, 3);
        assert!(g.tensors.is_empty());
        assert_eq!(g.metadata.len(), kv.len());
        assert_eq!(g.get_str("general.architecture").unwrap(), "qwen35");
        assert_eq!(g.get_u32("n").unwrap(), 42);
        assert!(matches!(g.metadata["flag"], GgufValue::Bool(true)));
        match &g.metadata["names"] {
            GgufValue::Array(a) => {
                assert_eq!(a.len(), 2);
                assert_eq!(a[1].as_str(), Some("bc"));
            }
            o => panic!("names: {o:?}"),
        }
        match &g.metadata["ids"] {
            GgufValue::Array(a) => assert!(matches!((&a[0], &a[1]), (GgufValue::I32(-1), GgufValue::I32(7)))),
            o => panic!("ids: {o:?}"),
        }
        assert!(matches!(&g.metadata["empty"], GgufValue::Array(a) if a.is_empty()));
    }

    // ---- header caps (WP1b) ----

    fn caps_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("laiath_gguf_caps_{tag}_{}.gguf", std::process::id()))
    }

    fn open_bytes(tag: &str, bytes: &[u8], set_len: Option<u64>) -> Result<GgufFile, GgufError> {
        let path = caps_path(tag);
        std::fs::write(&path, bytes)?;
        if let Some(n) = set_len {
            std::fs::OpenOptions::new().write(true).open(&path)?.set_len(n)?;
        }
        let r = GgufFile::open(&path);
        let _ = std::fs::remove_file(&path);
        r
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// Header (v3) with raw n_tensors / n_kv and no body.
    fn raw_header(n_tensors: u64, n_kv: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&n_tensors.to_le_bytes());
        b.extend_from_slice(&n_kv.to_le_bytes());
        b
    }

    /// Header, one KV `k` of `vtype`, then `tail` (the value payload start).
    fn one_kv(vtype: u32, tail: &[u8]) -> Vec<u8> {
        let mut b = raw_header(0, 1);
        put_str(&mut b, "k");
        b.extend_from_slice(&vtype.to_le_bytes());
        b.extend_from_slice(tail);
        b
    }

    fn one_tensor(name: &str, dims: &[u64], offset: u64) -> Vec<u8> {
        let mut b = raw_header(1, 0);
        put_str(&mut b, name);
        b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&offset.to_le_bytes());
        b
    }

    fn assert_limit(tag: &str, r: Result<GgufFile, GgufError>, needle: &str) {
        match r {
            Err(GgufError::HeaderLimit(m)) => assert!(m.contains(needle), "{tag}: message {m:?} lacks {needle:?}"),
            Err(e) => panic!("{tag}: expected HeaderLimit, got {e}"),
            Ok(_) => panic!("{tag}: expected HeaderLimit, got Ok"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_caps_reject_file_len_table() {
        let mut arr = Vec::new();
        arr.extend_from_slice(&GGUF_TYPE_UINT8.to_le_bytes());
        arr.extend_from_slice(&u64::MAX.to_le_bytes());
        let rows: Vec<(&str, Vec<u8>, &str)> = vec![
            ("string_len", one_kv(GGUF_TYPE_STRING, &u64::MAX.to_le_bytes()), "string length"),
            ("array_count", one_kv(GGUF_TYPE_ARRAY, &arr), "array count"),
            ("n_kv", raw_header(0, u64::MAX), "n_kv"),
            ("n_tensors", raw_header(u64::MAX, 0), "n_tensors"),
            ("n_dims", one_tensor("t", &[1; 9], 0), "n_dims 9"),
            ("n_elements", one_tensor("t", &[1u64 << 40, 1 << 40], 0), "n_elements"),
        ];
        for (tag, bytes, needle) in rows {
            assert_limit(tag, open_bytes(&format!("fl_{tag}"), &bytes, None), needle);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_caps_reject_absolute_table() {
        const MIB: u64 = 1 << 20;
        let strs = |n: u64, count: usize| {
            let mut b = raw_header(0, count as u64);
            for i in 0..count {
                put_str(&mut b, &format!("k{i}"));
                b.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                b.extend_from_slice(&(n * MIB).to_le_bytes());
                // payload is the sparse zero tail; only the next key header is needed for rows with count > 1
                if i + 1 < count {
                    b.resize(b.len() + (n * MIB) as usize, 0);
                }
            }
            b
        };
        let mut arr = Vec::new();
        arr.extend_from_slice(&GGUF_TYPE_UINT8.to_le_bytes());
        arr.extend_from_slice(&20_000_000u64.to_le_bytes());
        let rows: Vec<(&str, Vec<u8>, u64, &str)> = vec![
            ("a_string_100mib", strs(100, 1), 1024 * MIB, "64 MiB cap"),
            ("b_three_60mib", strs(60, 3), 256 * MIB, "128 MiB per-file total string cap"),
            ("c_array_20m", one_kv(GGUF_TYPE_ARRAY, &arr), 64 * MIB, "16777216 cap"),
            ("d_n_kv", raw_header(0, 70_000), MIB, "65536 cap"),
            ("e_n_tensors", raw_header(1_100_000, 0), 8 * MIB, "1048576 cap"),
        ];
        for (tag, bytes, len, needle) in rows {
            assert_limit(tag, open_bytes(&format!("abs_{tag}"), &bytes, Some(len)), needle);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_caps_reject_nesting_depth() {
        let mut tail = Vec::new();
        for _ in 0..100_000 {
            tail.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
            tail.extend_from_slice(&1u64.to_le_bytes());
        }
        let bytes = one_kv(GGUF_TYPE_ARRAY, &tail);
        let h = std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || open_bytes("depth", &bytes, None))
            .unwrap();
        let r = match h.join() { Ok(v) => v, Err(_) => panic!("deep nesting must not overflow the stack") };
        assert_limit("depth", r, "nesting depth");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_caps_reject_alignment_zero() {
        let bytes = test_support::gguf_bytes(&[("general.alignment", GgufValue::U32(0))]);
        assert_limit("align0", open_bytes("align0", &bytes, None), "general.alignment");
        let bytes = test_support::gguf_bytes(&[("general.alignment", GgufValue::U32(24))]);
        assert_limit("align24", open_bytes("align24", &bytes, None), "general.alignment");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_caps_reject_tensor_past_eof() {
        let bytes = one_tensor("blk.0.w", &[4], 1 << 40);
        assert_limit("eof", open_bytes("eof", &bytes, None), "tensor blk.0.w data starts past end of file");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_caps_accept_real_models() {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "gguf") {
                    out.push(p);
                }
            }
        }
        let Some(dir) = std::env::var_os("LAIATH_TEST_GGUF_DIR") else { return };
        let mut files = Vec::new();
        walk(Path::new(&dir), &mut files);
        files.sort();
        let (mut opened, mut rejected) = (0usize, 0usize);
        for p in &files {
            match GgufFile::open(p) {
                Ok(_) => opened += 1,
                Err(e) => {
                    rejected += 1;
                    println!("GGUF_CAPS_REJECTED {}: {e}", p.display());
                }
            }
        }
        println!("GGUF_CAPS_REAL opened={opened} rejected={rejected}");
        assert_eq!(rejected, 0);
    }


    const DEFAULT_TEST_MODEL: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

    // Returns the test model path if it exists on disk, or `None` so the caller can skip.
    // CI sets `LAIATH_TEST_GGUF`; dev machines fall back to the hardcoded path.
    fn test_model() -> Option<String> {
        let path = std::env::var("LAIATH_TEST_GGUF")
            .unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_TEST_MODEL));
        if std::path::Path::new(&path).exists() {
            Some(path)
        } else {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF to override)");
            None
        }
    }

    // note: GGUF format-parser unit tests — header/metadata/tensor-info parsing.
    // No GPU and no model-specific assertions in body. Reclassified to T1
    // (framework, CPU-mock) which satisfies the ADR-5 exemption and Rule 3.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_gguf_header() {
        let Some(path) = test_model() else { return };
        let gguf = GgufFile::open(&path).expect("Failed to open GGUF");

        println!("Version: {}", gguf.version);
        println!("KV pairs: {}", gguf.metadata.len());
        println!("Tensors: {}", gguf.tensors.len());
        println!("Data offset: 0x{:X}", gguf.data_offset);
        println!("Alignment: {}", gguf.alignment);

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.tensors.len(), 733);
    }

    // note: GGUF format-parser unit tests — header/metadata/tensor-info parsing.
    // No GPU and no model-specific assertions in body. Reclassified to T1
    // (framework, CPU-mock) which satisfies the ADR-5 exemption and Rule 3.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_model_metadata() {
        let Some(path) = test_model() else { return };
        let gguf = GgufFile::open(&path).expect("Failed to open GGUF");

        // Print all KV pairs
        println!("\n=== Metadata ===");
        let mut keys: Vec<_> = gguf.metadata.keys().collect();
        keys.sort();
        for key in &keys {
            let val = &gguf.metadata[*key];
            match val {
                GgufValue::String(s) => println!("  {key} = \"{s}\""),
                GgufValue::U32(v) => println!("  {key} = {v} (u32)"),
                GgufValue::I32(v) => println!("  {key} = {v} (i32)"),
                GgufValue::F32(v) => println!("  {key} = {v} (f32)"),
                GgufValue::Bool(v) => println!("  {key} = {v} (bool)"),
                GgufValue::U64(v) => println!("  {key} = {v} (u64)"),
                GgufValue::Array(arr) => println!("  {key} = [array, len={}]", arr.len()),
                _ => println!("  {key} = {val:?}"),
            }
        }

        // Verify key model params
        let arch = gguf.get_str("general.architecture").expect("no arch");
        println!("\nArchitecture: {arch}");
    }

    // note: GGUF format-parser unit tests — header/metadata/tensor-info parsing.
    // No GPU and no model-specific assertions in body. Reclassified to T1
    // (framework, CPU-mock) which satisfies the ADR-5 exemption and Rule 3.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_tensor_info() {
        let Some(path) = test_model() else { return };
        let gguf = GgufFile::open(&path).expect("Failed to open GGUF");

        // Print first 20 tensors
        println!("\n=== Tensors (first 20) ===");
        for (i, t) in gguf.tensors.iter().take(20).enumerate() {
            println!("  [{i:3}] {} — dims={:?}, dtype={} ({}), offset=0x{:X}, elements={}",
                     t.name, t.dims, t.dtype, t.dtype_name(), t.offset, t.n_elements);
        }

        // Count tensor types
        let mut type_counts: HashMap<u32, usize> = HashMap::new();
        for t in &gguf.tensors {
            *type_counts.entry(t.dtype).or_default() += 1;
        }
        println!("\n=== Tensor type distribution ===");
        for (dtype, count) in &type_counts {
            let name = gguf.tensors.iter().find(|t| t.dtype == *dtype).unwrap().dtype_name();
            println!("  {name} (type {dtype}): {count} tensors");
        }
    }

    fn mmproj_gguf() -> String {
        laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/mmproj-BF16.gguf")
    }
    fn hf_vision_config_json() -> String {
        laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/config.json")
    }

    fn mmproj_test_paths() -> Option<(String, String)> {
        if !Path::new(&mmproj_gguf()).exists() {
            eprintln!("SKIP: mmproj GGUF not found at '{}'", mmproj_gguf());
            return None;
        }
        if !Path::new(&hf_vision_config_json()).exists() {
            eprintln!("SKIP: HF config.json not found at '{}'", hf_vision_config_json());
            return None;
        }
        Some((mmproj_gguf(), hf_vision_config_json()))
    }

    // Metadata/shape parity test (Qwen3.5/3.6-VL Phase 2, task #8 verification
    // item #3): the mmproj GGUF's `clip.vision.*` metadata must match the HF
    // checkpoint's `vision_config` fields it was converted from. Uses only
    // `laiath-model`'s GGUF parser (no GPU, no `sycl` feature) — safe to run
    // in any sandbox, unlike the GPU-loading tests in
    // `laiath-engine-base/src/model/vit.rs`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_mmproj_metadata_matches_hf_vision_config() {
        let Some((mmproj_path, config_path)) = mmproj_test_paths() else { return };

        let gguf = GgufFile::open(&mmproj_path).expect("open mmproj gguf");
        assert_eq!(gguf.get_str("general.architecture").unwrap(), "clip");
        assert_eq!(gguf.get_str("general.type").unwrap(), "mmproj");

        let config_str = std::fs::read_to_string(&config_path).expect("read config.json");
        let config: serde_json::Value =
            serde_json::from_str(&config_str).expect("parse config.json");
        let vision_config = &config["vision_config"];
        assert!(!vision_config.is_null(), "config.json missing vision_config");

        // clip.vision.block_count <-> vision_config.depth
        let block_count = gguf.get_u32("clip.vision.block_count").unwrap();
        let depth = vision_config["depth"].as_u64().unwrap() as u32;
        assert_eq!(block_count, depth, "clip.vision.block_count != vision_config.depth");

        // clip.vision.embedding_length <-> vision_config.hidden_size
        let embedding_length = gguf.get_u32("clip.vision.embedding_length").unwrap();
        let hidden_size = vision_config["hidden_size"].as_u64().unwrap() as u32;
        assert_eq!(embedding_length, hidden_size,
            "clip.vision.embedding_length != vision_config.hidden_size");

        // clip.vision.feed_forward_length <-> vision_config.intermediate_size
        let feed_forward_length = gguf.get_u32("clip.vision.feed_forward_length").unwrap();
        let intermediate_size = vision_config["intermediate_size"].as_u64().unwrap() as u32;
        assert_eq!(feed_forward_length, intermediate_size,
            "clip.vision.feed_forward_length != vision_config.intermediate_size");

        // clip.vision.attention.head_count <-> vision_config.num_heads
        let head_count = gguf.get_u32("clip.vision.attention.head_count").unwrap();
        let num_heads = vision_config["num_heads"].as_u64().unwrap() as u32;
        assert_eq!(head_count, num_heads,
            "clip.vision.attention.head_count != vision_config.num_heads");

        // clip.vision.patch_size <-> vision_config.patch_size
        let patch_size = gguf.get_u32("clip.vision.patch_size").unwrap();
        let hf_patch_size = vision_config["patch_size"].as_u64().unwrap() as u32;
        assert_eq!(patch_size, hf_patch_size,
            "clip.vision.patch_size != vision_config.patch_size");

        // clip.vision.spatial_merge_size <-> vision_config.spatial_merge_size
        let spatial_merge_size = gguf.get_u32("clip.vision.spatial_merge_size").unwrap();
        let hf_spatial_merge_size = vision_config["spatial_merge_size"].as_u64().unwrap() as u32;
        assert_eq!(spatial_merge_size, hf_spatial_merge_size,
            "clip.vision.spatial_merge_size != vision_config.spatial_merge_size");

        // clip.vision.image_size <-> derived from vision_config.num_position_embeddings
        // and patch_size (`config.json`'s vision_config has no direct
        // `image_size` field — re-derived here rather than assumed, per the
        // brief's "don't guess" instruction): num_position_embeddings is the
        // square of (image_size / patch_size), so
        // image_size = patch_size * sqrt(num_position_embeddings).
        let image_size = gguf.get_u32("clip.vision.image_size").unwrap();
        let num_position_embeddings =
            vision_config["num_position_embeddings"].as_u64().unwrap() as u32;
        let side = (num_position_embeddings as f64).sqrt();
        assert_eq!(side.fract(), 0.0,
            "num_position_embeddings ({num_position_embeddings}) is not a perfect square");
        let derived_image_size = hf_patch_size * (side as u32);
        assert_eq!(image_size, derived_image_size,
            "clip.vision.image_size != patch_size * sqrt(num_position_embeddings)");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_read_ints_le_from_slice() {
        let mut s: &[u8] = &[0xFF, 0x80, 0x34, 0x12, 0x00, 0x80, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x80,
            1, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        let total = s.len();
        assert_eq!(read_u8(&mut s).unwrap(), 255);
        assert_eq!(read_i8(&mut s).unwrap(), -128);
        assert_eq!(read_u16(&mut s).unwrap(), 0x1234);
        assert_eq!(read_i16(&mut s).unwrap(), -32768);
        assert_eq!(read_u32(&mut s).unwrap(), 0xFFFF_FFFF);
        assert_eq!(read_i32(&mut s).unwrap(), i32::MIN);
        assert_eq!(read_u64(&mut s).unwrap(), 1);
        assert_eq!(read_i64(&mut s).unwrap(), -1);
        assert_eq!(total, 1 + 1 + 2 + 2 + 4 + 4 + 8 + 8);
        assert!(s.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_read_floats_le_from_slice() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.25f64).to_le_bytes());
        let mut s: &[u8] = &bytes;
        assert_eq!(read_f32(&mut s).unwrap(), 1.5);
        assert_eq!(read_f64(&mut s).unwrap(), -2.25);
        assert!(s.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_read_short_input_is_eof() {
        fn eof<T>(r: io::Result<T>) -> bool {
            matches!(r, Err(e) if e.kind() == io::ErrorKind::UnexpectedEof)
        }
        assert!(eof(read_u8(&mut &[][..])));
        assert!(eof(read_i8(&mut &[][..])));
        assert!(eof(read_u16(&mut &[1u8][..])));
        assert!(eof(read_i16(&mut &[1u8][..])));
        assert!(eof(read_u32(&mut &[1u8, 2, 3][..])));
        assert!(eof(read_i32(&mut &[1u8, 2, 3][..])));
        assert!(eof(read_u64(&mut &[1u8; 7][..])));
        assert!(eof(read_i64(&mut &[1u8; 7][..])));
        assert!(eof(read_f32(&mut &[1u8, 2, 3][..])));
        assert!(eof(read_f64(&mut &[1u8; 7][..])));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_open_scalar_kv_types_roundtrip() {
        let kv = [
            ("k.i8", GgufValue::I8(-5)),
            ("k.u16", GgufValue::U16(65000)),
            ("k.i16", GgufValue::I16(-300)),
            ("k.f64", GgufValue::F64(-2.25)),
            ("k.u8", GgufValue::U8(200)),
            ("k.u64", GgufValue::U64(1 << 40)),
            ("k.i64", GgufValue::I64(-(1 << 40))),
            ("k.i32", GgufValue::I32(-70000)),
            ("k.f32", GgufValue::F32(1.5)),
        ];
        let bytes = test_support::gguf_bytes(&kv);
        let path = std::env::temp_dir().join(format!("laiath_gguf_cov_scalars_{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let g = GgufFile::open(&path);
        let _ = std::fs::remove_file(&path);
        let g = g.expect("open");
        assert_eq!(g.metadata.len(), kv.len());
        assert!(matches!(g.metadata["k.i8"], GgufValue::I8(-5)));
        assert!(matches!(g.metadata["k.u16"], GgufValue::U16(65000)));
        assert!(matches!(g.metadata["k.i16"], GgufValue::I16(-300)));
        assert!(matches!(g.metadata["k.f64"], GgufValue::F64(v) if v == -2.25));
        assert!(matches!(g.metadata["k.u8"], GgufValue::U8(200)));
        assert!(matches!(g.metadata["k.u64"], GgufValue::U64(v) if v == 1 << 40));
        assert!(matches!(g.metadata["k.i64"], GgufValue::I64(v) if v == -(1 << 40)));
        assert!(matches!(g.metadata["k.i32"], GgufValue::I32(-70000)));
        assert!(matches!(g.metadata["k.f32"], GgufValue::F32(v) if v == 1.5));
    }

    // --- split GGUF (synthetic fixtures written under the test temp dir) ---

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    /// Minimal GGUF v3: u16 `split.no` / `split.count` KVs (when `split` is Some) and F32 tensors
    /// `(name, n_elements, offset)` with `payload` bytes after the aligned header.
    fn write_shard(path: &Path, split: Option<(u16, u16)>, tensors: &[(&str, u64, u64)], payload: usize) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as i64).to_le_bytes());
        b.extend_from_slice(&(split.map_or(0i64, |_| 2)).to_le_bytes());
        if let Some((no, count)) = split {
            for (k, v) in [("split.no", no), ("split.count", count)] {
                put_str(&mut b, k);
                b.extend_from_slice(&GGUF_TYPE_UINT16.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        for (name, n, off) in tensors {
            put_str(&mut b, name);
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(*n as i64).to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        }
        let aligned = align_up(b.len() as u64, GGUF_DEFAULT_ALIGNMENT) as usize;
        b.resize(aligned + payload, 0);
        std::fs::write(path, b).unwrap();
    }

    fn split_fixture(tag: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("laiath-gguf-split-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");
        // `split.no` is 0-based (llama.cpp gguf-split), the file name 1-based.
        write_shard(&p1, Some((0, 2)), &[("a.weight", 8, 0)], 32);
        write_shard(&p2, Some((1, 2)), &[("b.weight", 4, 0), ("c.weight", 4, 64)], 96);
        (dir, p1)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn split_shard_paths_from_first() {
        let p = Path::new("/models/q-00001-of-00003.gguf");
        let v = split_shard_paths(p, 3).unwrap();
        let names: Vec<_> = v.iter().map(|x| x.file_name().unwrap().to_str().unwrap().to_string()).collect();
        assert_eq!(names, ["q-00001-of-00003.gguf", "q-00002-of-00003.gguf", "q-00003-of-00003.gguf"]);
        assert!(split_shard_paths(p, 0).is_err());
        assert!(split_shard_paths(Path::new("/models/plain.gguf"), 2).is_err());
    }

    /// D-3 (SDL505): a huge `split.count` is rejected before any allocation.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn split_shard_paths_rejects_count_above_limit() {
        let p = Path::new("/models/q-00001-of-00003.gguf");
        assert_eq!(split_shard_paths(p, MAX_SPLIT_COUNT).unwrap().len(), MAX_SPLIT_COUNT as usize);
        for c in [MAX_SPLIT_COUNT + 1, 0x082d_0000, u32::MAX] {
            assert!(matches!(split_shard_paths(p, c), Err(GgufError::Split(_))), "count {c}");
        }
    }

    /// D-3 regression: the libFuzzer OOM input (190 bytes, split.count 0x082d0000) opened as shard 1.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn open_d3_fuzz_oom_input_is_an_error() {
        // 174-byte libFuzzer crash input (split.count = 0x082d0000), embedded so the test needs no fuzz corpus.
        let data: &[u8] = &[
            0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x0b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x73, 0x70, 0x6c, 0x69,
            0x74, 0x2e, 0x63, 0x6f, 0x75, 0x6e, 0x74, 0x04, 0x00, 0x00, 0x00, 0x03,
            0x00, 0x00, 0x2d, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x73,
            0x70, 0x6c, 0x69, 0x74, 0x2e, 0x6e, 0x6f, 0x04, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x74,
            0x6f, 0x6b, 0x65, 0x6e, 0x5f, 0x65, 0x6d, 0x62, 0x64, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x17, 0x00, 0x00, 0xa5, 0xa5, 0xa5, 0xa5,
            0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0x0c, 0x00, 0x12, 0xa5, 0xff, 0xa5, 0xa5,
            0xa5, 0xa5, 0xa5, 0xa5, 0x56, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5,
            0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5,
        ];
        let dir = std::env::temp_dir().join(format!("laiath-gguf-d3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m-00001-of-00002.gguf");
        std::fs::write(&p, data).unwrap();
        match GgufFile::open(&p) {
            Err(GgufError::Split(m)) => assert!(m.contains("exceeds limit"), "{m}"),
            Err(e) => panic!("expected the split.count bound, got {e:?}"),
            Ok(_) => panic!("crafted split.count opened"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dtype_table_iq_and_q2_0() {
        let name = |dtype| TensorInfo { name: String::new(), n_dims: 0, dims: vec![], dtype, offset: 0, n_elements: 0, shard: 0 }.dtype_name();
        assert_eq!(
            [16, 20, 21, 22, 23, 29, 42].map(name),
            ["IQ2_XXS", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M", "Q2_0"]
        );
        assert_eq!(name(99), "unknown");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn split_opens_sibling_shards() {
        let (dir, p1) = split_fixture("open");
        let g = GgufFile::open(&p1).unwrap();
        assert_eq!(g.shards.len(), 2);
        assert_eq!(g.shards[0].path, p1);
        assert_eq!(g.shards[0].data_offset, g.data_offset);
        assert_eq!(g.tensors.len(), 3);
        assert!(g.tensor_info("a.weight").is_some() && g.tensor_info("c.weight").is_some());
        // a missing sibling is an error, not a silent single-shard model
        std::fs::remove_file(&g.shards[1].path).unwrap();
        assert!(GgufFile::open(&p1).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn split_tensor_resolves_owner_shard() {
        let (dir, p1) = split_fixture("owner");
        let g = GgufFile::open(&p1).unwrap();
        let a = g.tensor_info("a.weight").unwrap();
        let c = g.tensor_info("c.weight").unwrap();
        assert_eq!((a.shard, c.shard), (0, 1));
        let (pa, oa) = g.tensor_location(a);
        let (pc, oc) = g.tensor_location(c);
        assert_eq!(pa, g.shards[0].path.as_path());
        assert_eq!(pc, g.shards[1].path.as_path());
        assert_eq!(oa, g.shards[0].data_offset + a.offset);
        assert_eq!(oc, g.shards[1].data_offset + 64);
        let _ = std::fs::remove_dir_all(dir);
    }
}
