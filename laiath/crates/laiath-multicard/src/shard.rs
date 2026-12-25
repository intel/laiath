// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `ShardSpec`: which slice of every tensor a rank owns (plan.md section 1 table, C-SHARD), and the byte
//! slicing of one tensor by such a slice. Pure host code: no GPU, no engine-base types.
//!
//! GGUF dims are `[K (fastest), rows, ..., outermost]`. Three slice kinds cover every sharded role:
//! `Rows` (ranges of the outermost dim: row-major, so each range is one contiguous byte range), `Cols`
//! (ranges of dim 0 = K, cut at whole quant blocks) and `Experts` (ranges of dim 2 of a `[K, N, E]` tensor).
//! Everything else is replicated (`Whole`, copied as is).

use std::ops::Range;

use anyhow::{anyhow, bail, ensure, Result};
use laiath_model::gguf::{GgufFile, GgufValue};

/// Model dimensions the slicing rules need (all read from the GGUF; no hard-coded model).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelGeometry {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// GDN qk heads (`ssm.group_count`).
    pub gdn_qk_heads: usize,
    /// GDN V heads (`ssm.time_step_rank`).
    pub gdn_v_heads: usize,
    /// GDN head size (`ssm.state_size`).
    pub gdn_head_dim: usize,
    pub n_experts: usize,
    /// Shared-expert intermediate size (`expert_shared_feed_forward_length`).
    pub shexp_ffn: usize,
    /// Rows of the `output` tensor.
    pub vocab_rows: usize,
}

fn first_u32(g: &GgufFile, key: &str) -> Result<usize> {
    match g.metadata.get(key) {
        Some(GgufValue::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_u32())
            .find(|&v| v != 0)
            .map(|v| v as usize)
            .ok_or_else(|| anyhow!("{key}: no non-zero u32 element")),
        Some(v) => v.as_u32().map(|v| v as usize).ok_or_else(|| anyhow!("{key}: not an integer")),
        None => bail!("missing GGUF key {key}"),
    }
}

impl ModelGeometry {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.get_str("general.architecture")?.to_string();
        let k = |s: &str| format!("{arch}.{s}");
        let out = g.tensor_info("output.weight").ok_or_else(|| anyhow!("no output.weight tensor"))?;
        ensure!(out.dims.len() == 2, "output.weight is not 2-D");
        Ok(Self {
            n_heads: first_u32(g, &k("attention.head_count"))?,
            n_kv_heads: first_u32(g, &k("attention.head_count_kv"))?,
            head_dim: first_u32(g, &k("attention.key_length"))?,
            gdn_qk_heads: first_u32(g, &k("ssm.group_count"))?,
            gdn_v_heads: first_u32(g, &k("ssm.time_step_rank"))?,
            gdn_head_dim: first_u32(g, &k("ssm.state_size"))?,
            n_experts: first_u32(g, &k("expert_count"))?,
            shexp_ffn: first_u32(g, &k("expert_shared_feed_forward_length"))?,
            vocab_rows: out.dims[1] as usize,
        })
    }
}

/// C-SHARD: the ranges one rank owns (plan.md section 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardSpec {
    pub rank: usize,
    pub world: usize,
    pub fa_heads: Range<usize>,
    /// First kv head of the rank (`kv_heads.start`); with 2 kv heads and world 2 it is the rank.
    pub kv_head: usize,
    pub kv_heads: Range<usize>,
    pub gdn_qk: Range<usize>,
    /// V heads of the rank: one range per `v_heads / qk_heads` tile (V head h maps to qk head h % qk_heads).
    pub gdn_v: Vec<Range<usize>>,
    pub experts: Range<usize>,
    pub shexp_rows: Range<usize>,
    pub vocab_rows: Range<usize>,
    pub geo: ModelGeometry,
}

fn part(n: usize, rank: usize, world: usize, what: &str) -> Result<Range<usize>> {
    ensure!(n % world == 0, "{what} = {n} is not divisible by world {world}");
    let w = n / world;
    Ok(rank * w..(rank + 1) * w)
}

impl ShardSpec {
    pub fn for_rank(rank: usize, world: usize, geo: &ModelGeometry) -> Result<Self> {
        ensure!(world >= 1 && rank < world, "rank {rank} / world {world}");
        let gdn_qk = part(geo.gdn_qk_heads, rank, world, "gdn qk heads")?;
        ensure!(geo.gdn_v_heads % geo.gdn_qk_heads == 0, "gdn v heads {} not a multiple of qk heads {}", geo.gdn_v_heads, geo.gdn_qk_heads);
        let gdn_v = (0..geo.gdn_v_heads / geo.gdn_qk_heads)
            .map(|j| j * geo.gdn_qk_heads + gdn_qk.start..j * geo.gdn_qk_heads + gdn_qk.end)
            .collect();
        let kv_heads = part(geo.n_kv_heads, rank, world, "kv heads")?;
        ensure!(geo.n_heads % geo.n_kv_heads == 0, "n_heads not a multiple of n_kv_heads");
        Ok(Self {
            rank,
            world,
            fa_heads: part(geo.n_heads, rank, world, "attention heads")?,
            kv_head: kv_heads.start,
            kv_heads,
            gdn_qk,
            gdn_v,
            experts: part(geo.n_experts, rank, world, "experts")?,
            shexp_rows: part(geo.shexp_ffn, rank, world, "shared expert ffn")?,
            vocab_rows: part(geo.vocab_rows, rank, world, "vocab rows")?,
            geo: geo.clone(),
        })
    }

    fn v_scaled(&self, f: usize, base: usize) -> Vec<Range<usize>> {
        self.gdn_v.iter().map(|r| base + r.start * f..base + r.end * f).collect()
    }

    /// Slice of the tensor `name` with GGUF `dims` for this rank. Unlisted roles are replicated.
    pub fn slice_for(&self, name: &str, dims: &[u64]) -> Result<Slice> {
        let g = &self.geo;
        let rest = match name.strip_prefix("blk.") {
            Some(r) => r.split_once('.').map(|(_, t)| t).ok_or_else(|| anyhow!("bad tensor name {name}"))?,
            None => name,
        };
        let d = |i: usize| -> Result<usize> { dims.get(i).map(|&v| v as usize).ok_or_else(|| anyhow!("{name}: dim {i} missing")) };
        let rows_of = |want: usize, what: &str| -> Result<()> {
            ensure!(d(dims.len() - 1)? == want, "{name}: {what} expects {want} outer rows, tensor has {}", dims[dims.len() - 1]);
            Ok(())
        };
        let s = g.gdn_head_dim;
        let qk_rows = g.gdn_qk_heads * s;
        let qkv_rows = 2 * qk_rows + g.gdn_v_heads * s;
        Ok(match rest {
            "output.weight" => {
                rows_of(g.vocab_rows, "vocab rows")?;
                Slice::Rows(vec![self.vocab_rows.clone()])
            }
            "attn_qkv_gate.weight" => {
                let gate = g.gdn_v_heads * s;
                rows_of(qkv_rows + gate, "fused qkv+gate")?;
                let mut r = vec![self.gdn_qk.start * s..self.gdn_qk.end * s, qk_rows + self.gdn_qk.start * s..qk_rows + self.gdn_qk.end * s];
                r.extend(self.v_scaled(s, 2 * qk_rows));
                r.extend(self.v_scaled(s, qkv_rows));
                Slice::Rows(r)
            }
            "ssm_conv1d.weight" => {
                rows_of(qkv_rows, "conv channels")?;
                let mut r = vec![self.gdn_qk.start * s..self.gdn_qk.end * s, qk_rows + self.gdn_qk.start * s..qk_rows + self.gdn_qk.end * s];
                r.extend(self.v_scaled(s, 2 * qk_rows));
                Slice::Rows(r)
            }
            "ssm_beta_alpha.weight" => {
                rows_of(2 * g.gdn_v_heads, "beta+alpha")?;
                let mut r = self.v_scaled(1, 0);
                r.extend(self.v_scaled(1, g.gdn_v_heads));
                Slice::Rows(r)
            }
            "ssm_a" | "ssm_dt.bias" => {
                rows_of(g.gdn_v_heads, "v heads")?;
                Slice::Rows(self.v_scaled(1, 0))
            }
            "ssm_out.weight" => {
                ensure!(d(0)? == g.gdn_v_heads * s, "{name}: K {} != v_heads x head_dim", d(0)?);
                Slice::Cols(self.v_scaled(s, 0))
            }
            "attn_q.weight" => {
                let outer = d(dims.len() - 1)?;
                ensure!(outer % g.n_heads == 0, "{name}: {outer} rows not a multiple of {} heads", g.n_heads);
                let rpp = outer / g.n_heads;
                Slice::Rows(vec![self.fa_heads.start * rpp..self.fa_heads.end * rpp])
            }
            "attn_k.weight" | "attn_v.weight" => {
                let outer = d(dims.len() - 1)?;
                ensure!(outer % g.n_kv_heads == 0, "{name}: {outer} rows not a multiple of {} kv heads", g.n_kv_heads);
                let rpp = outer / g.n_kv_heads;
                Slice::Rows(vec![self.kv_heads.start * rpp..self.kv_heads.end * rpp])
            }
            "attn_output.weight" => {
                ensure!(d(0)? % g.n_heads == 0, "{name}: K {} not a multiple of {} heads", d(0)?, g.n_heads);
                let kph = d(0)? / g.n_heads;
                Slice::Cols(vec![self.fa_heads.start * kph..self.fa_heads.end * kph])
            }
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
                ensure!(dims.len() == 3 && d(2)? == g.n_experts, "{name}: expected [K, N, {}] experts", g.n_experts);
                Slice::Experts(self.experts.clone())
            }
            "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => {
                rows_of(g.shexp_ffn, "shared expert rows")?;
                Slice::Rows(vec![self.shexp_rows.clone()])
            }
            "ffn_down_shexp.weight" => {
                ensure!(d(0)? == g.shexp_ffn, "{name}: K {} != shared ffn {}", d(0)?, g.shexp_ffn);
                Slice::Cols(vec![self.shexp_rows.clone()])
            }
            _ => Slice::Whole,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Slice {
    Whole,
    /// Ranges of the outermost dim, concatenated in the listed order.
    Rows(Vec<Range<usize>>),
    /// Ranges of dim 0 (K), concatenated in the listed order; each cut at whole quant blocks.
    Cols(Vec<Range<usize>>),
    /// Range of dim 2 of a `[K, N, E]` tensor.
    Experts(Range<usize>),
}

/// (elements, bytes) of one quant block of a ggml dtype.
pub fn dtype_block(dtype: u32) -> Result<(usize, usize)> {
    Ok(match dtype {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 | 20 => (32, 18),
        7 => (32, 24),
        8 => (32, 34),
        11 | 21 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        16 => (256, 66),
        22 => (256, 82),
        23 => (256, 136),
        29 => (256, 56),
        42 => (64, 18),
        40 => (64, 36),
        143 => (128, 28),
        _ => bail!("unsupported ggml dtype {dtype}"),
    })
}

/// Byte size of a tensor of `dims` (dim 0 must be a whole number of blocks).
pub fn nbytes(dtype: u32, dims: &[u64]) -> Result<usize> {
    let (be, bb) = dtype_block(dtype)?;
    let d0 = *dims.first().ok_or_else(|| anyhow!("0-dim tensor"))? as usize;
    ensure!(d0 % be == 0, "dim 0 = {d0} is not a multiple of the {be}-element block of dtype {dtype}");
    Ok(dims.iter().skip(1).map(|&d| d as usize).product::<usize>() * (d0 / be) * bb)
}

fn total(rs: &[Range<usize>]) -> usize {
    rs.iter().map(|r| r.len()).sum()
}

impl Slice {
    /// Ranges along the sliced axis (`None` for `Whole`).
    pub fn axis_ranges(&self) -> Option<Vec<Range<usize>>> {
        match self {
            Slice::Whole => None,
            Slice::Rows(r) | Slice::Cols(r) => Some(r.clone()),
            Slice::Experts(r) => Some(vec![r.clone()]),
        }
    }

    /// Dims of the sliced tensor.
    pub fn sliced_dims(&self, dims: &[u64]) -> Vec<u64> {
        let mut out = dims.to_vec();
        match self {
            Slice::Whole => {}
            Slice::Rows(r) => *out.last_mut().unwrap() = total(r) as u64,
            Slice::Cols(r) => out[0] = total(r) as u64,
            Slice::Experts(r) => out[2] = r.len() as u64,
        }
        out
    }

    /// Bounds and block-alignment check (a K cut must fall on whole quant blocks).
    pub fn validate(&self, dtype: u32, dims: &[u64]) -> Result<()> {
        let (be, _) = dtype_block(dtype)?;
        match self {
            Slice::Whole => {}
            Slice::Rows(rs) => {
                let n = *dims.last().ok_or_else(|| anyhow!("0-dim tensor"))? as usize;
                ensure!(rs.iter().all(|r| r.start <= r.end && r.end <= n), "row range outside {n} rows: {rs:?}");
            }
            Slice::Cols(rs) => {
                let k = dims[0] as usize;
                for r in rs {
                    ensure!(r.start <= r.end && r.end <= k, "K range {r:?} outside K = {k}");
                    ensure!(r.start % be == 0 && r.end % be == 0, "K range {r:?} is not aligned to the {be}-element block of dtype {dtype}");
                }
            }
            Slice::Experts(r) => {
                ensure!(dims.len() == 3 && r.end <= dims[2] as usize, "expert range {r:?} outside {dims:?}");
            }
        }
        Ok(())
    }

    /// Byte size of the sliced tensor.
    pub fn sliced_nbytes(&self, dtype: u32, dims: &[u64]) -> Result<usize> {
        self.validate(dtype, dims)?;
        nbytes(dtype, &self.sliced_dims(dims))
    }

    /// The sliced tensor's bytes from the full tensor's bytes.
    pub fn apply(&self, dtype: u32, dims: &[u64], src: &[u8]) -> Result<Vec<u8>> {
        self.validate(dtype, dims)?;
        ensure!(src.len() == nbytes(dtype, dims)?, "source has {} bytes, dims {dims:?} need {}", src.len(), nbytes(dtype, dims)?);
        let mut out = Vec::with_capacity(self.sliced_nbytes(dtype, dims)?);
        match self {
            Slice::Whole => out.extend_from_slice(src),
            Slice::Rows(rs) => {
                let unit = src.len() / *dims.last().ok_or_else(|| anyhow!("0-dim tensor"))? as usize;
                for r in rs {
                    out.extend_from_slice(&src[r.start * unit..r.end * unit]);
                }
            }
            Slice::Cols(rs) => {
                let (be, bb) = dtype_block(dtype)?;
                let row_bytes = nbytes(dtype, &dims[..1])?;
                for row in src.chunks_exact(row_bytes) {
                    for r in rs {
                        out.extend_from_slice(&row[r.start / be * bb..r.end / be * bb]);
                    }
                }
            }
            Slice::Experts(r) => {
                let unit = src.len() / dims[2] as usize;
                out.extend_from_slice(&src[r.start * unit..r.end * unit]);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn qwen4() -> ModelGeometry {
        ModelGeometry {
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            gdn_qk_heads: 16,
            gdn_v_heads: 32,
            gdn_head_dim: 128,
            n_experts: 256,
            shexp_ffn: 512,
            vocab_rows: 248320,
        }
    }

    /// Axis ranges of rank 0 and rank 1 must tile `[0, axis)` exactly once.
    fn assert_partition(name: &str, mut all: Vec<Range<usize>>, axis: usize) {
        all.retain(|r| !r.is_empty());
        all.sort_by_key(|r| r.start);
        let mut at = 0;
        for r in &all {
            assert_eq!(r.start, at, "{name}: gap or overlap at {at} in {all:?}");
            at = r.end;
        }
        assert_eq!(at, axis, "{name}: ranges end at {at}, axis is {axis}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ranges_cover_once() {
        let geo = qwen4();
        let specs = [ShardSpec::for_rank(0, 2, &geo).unwrap(), ShardSpec::for_rank(1, 2, &geo).unwrap()];
        // (name, dims, dtype, sliced axis length)
        let roles: [(&str, Vec<u64>, u32, usize); 14] = [
            ("blk.0.attn_qkv_gate.weight", vec![2048, 12288], 8, 12288),
            ("blk.0.ssm_beta_alpha.weight", vec![2048, 64], 8, 64),
            ("blk.0.ssm_a", vec![32], 0, 32),
            ("blk.0.ssm_dt.bias", vec![32], 0, 32),
            ("blk.0.ssm_conv1d.weight", vec![4, 8192], 0, 8192),
            ("blk.0.ssm_out.weight", vec![4096, 2048], 8, 4096),
            ("blk.3.attn_q.weight", vec![2048, 8192], 8, 8192),
            ("blk.3.attn_q.weight", vec![2048, 4096], 8, 4096),
            ("blk.3.attn_k.weight", vec![2048, 512], 8, 512),
            ("blk.3.attn_output.weight", vec![4096, 2048], 8, 4096),
            ("blk.1.ffn_up_exps.weight", vec![2048, 512, 256], 12, 256),
            ("blk.1.ffn_gate_shexp.weight", vec![2048, 512], 8, 512),
            ("blk.1.ffn_down_shexp.weight", vec![512, 2048], 8, 512),
            ("output.weight", vec![2048, 248320], 13, 248320),
        ];
        for (name, dims, dtype, axis) in roles {
            let mut all = Vec::new();
            for sp in &specs {
                let sl = sp.slice_for(name, &dims).unwrap();
                sl.validate(dtype, &dims).unwrap_or_else(|e| panic!("{name}: {e}"));
                all.extend(sl.axis_ranges().unwrap_or_else(|| panic!("{name} is replicated")));
            }
            assert_partition(name, all, axis);
        }
        // Replicated roles stay whole.
        for n in ["token_embd.weight", "blk.0.ffn_gate_inp.weight", "blk.3.attn_q_norm.weight", "blk.0.hc_attn_up.weight", "blk.3.indexer.q_proj.weight"] {
            assert_eq!(specs[1].slice_for(n, &[64, 8]).unwrap(), Slice::Whole, "{n}");
        }
        // Positive control: a K cut that falls inside a Q8_0 block is rejected (the check is not vacuous).
        let bad = Slice::Cols(vec![0..48]);
        assert!(bad.validate(8, &[4096, 4]).is_err());
        // Wrong geometry is an error, not a silent mis-slice.
        assert!(specs[0].slice_for("blk.0.attn_qkv_gate.weight", &[2048, 12000]).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_v_heads_tiled() {
        let geo = qwen4();
        for r in 0..2usize {
            let sp = ShardSpec::for_rank(r, 2, &geo).unwrap();
            let heads: Vec<usize> = sp.gdn_v.iter().flat_map(|x| x.clone()).collect();
            let want: Vec<usize> = (8 * r..8 * r + 8).chain(16 + 8 * r..16 + 8 * r + 8).collect();
            assert_eq!(heads, want);
            // every local V head maps to a local qk head: h % 16 in the rank's qk range
            assert!(heads.iter().all(|h| sp.gdn_qk.contains(&(h % 16))));
            assert_eq!(sp.gdn_qk, 8 * r..8 * r + 8);
            assert_eq!(sp.fa_heads, 8 * r..8 * r + 8);
            assert_eq!(sp.kv_head, r);
            assert_eq!(sp.experts, 128 * r..128 * r + 128);
            assert_eq!(sp.shexp_rows, 256 * r..256 * r + 256);
            assert_eq!(sp.vocab_rows, 124160 * r..124160 * r + 124160);
        }
        // Byte slicing: rank 1 conv1d rows are the Q/K/V channel ranges of its heads.
        let sp = ShardSpec::for_rank(1, 2, &geo).unwrap();
        let dims = [4u64, 8192];
        let src: Vec<u8> = (0..8192u32).flat_map(|c| [c as f32; 4].map(f32::to_le_bytes)).flatten().collect();
        let out = sp.slice_for("blk.0.ssm_conv1d.weight", &dims).unwrap().apply(0, &dims, &src).unwrap();
        assert_eq!(out.len(), (4096) * 16);
        let first = f32::from_le_bytes(out[0..4].try_into().unwrap());
        assert_eq!(first as usize, 8 * 128, "Q rows start at qk head 8");
        let v0 = f32::from_le_bytes(out[2048 * 16..2048 * 16 + 4].try_into().unwrap());
        assert_eq!(v0 as usize, 4096 + 8 * 128, "V rows start at V head 8");
    }
}
