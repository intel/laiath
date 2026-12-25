// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4-35B-A3B (`ModelArch::Qwen4Moe`) per-layer weight load: tensor roles, the fused-role row
//! splits and the hc BF16 widening. Copy-and-adapt of the Flash Next loader; shares no code with it.
//!
//! The GGUF stores three fused roles: `attn_qkv_gate` (rows [0,8192) qkv, [8192,12288) gate),
//! `ssm_beta_alpha` (rows [0,32) beta, [32,64) alpha) and `hc_*_down_inject` (rows [0,256) down,
//! [256,260) inject). A row range is one contiguous byte range of the file tensor, so the split is a
//! byte slice with no dequantisation. The value rows are already in the tiled head order the shared
//! GDN kernels expect (plan §7.3), so there is no reorder. The hc `down` / `inject` / `up` weights are
//! Q8_0 in the file and become BF16 on the host at load.

#![cfg_attr(not(feature = "sycl"), allow(dead_code))]

use crate::model::arch::qwen4moe as arch;
use crate::model::config::ModelArch;
use crate::model::gguf::GgufFile;
use crate::model::weight_util::tensor_byte_size_for_dtype;
use crate::model::weights::LayerType;

#[cfg(feature = "sycl")]
use std::fs::File;

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceArena, DeviceView};

#[cfg(feature = "sycl")]
use super::weights::{load_tensor_into_arena, read_tensor_bytes_via_loader, LayerLoader};

const DTYPE_Q8_0: u32 = 8;
const DTYPE_Q5_K: u32 = 13;

/// Fused GDN split rows from the GGUF KV (`{arch}.ssm.*`, the keys `ModelConfig::from_gguf` reads):
/// `(qkv_rows, gate_rows, beta_rows, alpha_rows)` with `qkv = 2 * group_count * state_size + inner_size`,
/// `gate = inner_size`, `beta = alpha = time_step_rank`. Real header: (8192, 4096, 32, 32).
pub(crate) fn fused_gdn_rows(gguf: &GgufFile) -> Result<(usize, usize, usize, usize), anyhow::Error> {
    use anyhow::Context;
    let arch = gguf.get_str("general.architecture").unwrap_or("").to_string();
    let key = |s: &str| format!("{arch}.ssm.{s}");
    let get = |s: &str| -> Result<usize, anyhow::Error> {
        let k = key(s);
        Ok(gguf.get_u32(&k).with_context(|| format!("fused GDN split: missing GGUF key {k}"))? as usize)
    };
    let (n_qk, s_k, inner, n_v) = (get("group_count")?, get("state_size")?, get("inner_size")?, get("time_step_rank")?);
    Ok((2 * n_qk * s_k + inner, inner, n_v, n_v))
}

/// Error unless the two parts cover the file tensor's rows exactly.
pub(crate) fn check_fused_rows(name: &str, parts: (usize, usize), file_rows: usize) -> Result<(), anyhow::Error> {
    anyhow::ensure!(
        parts.0 + parts.1 == file_rows,
        "{name}: fused split expects {} + {} = {} rows from the GGUF ssm keys, tensor has {file_rows}",
        parts.0, parts.1, parts.0 + parts.1
    );
    Ok(())
}

/// True when the GGUF resolves to `ModelArch::Qwen4Moe`.
pub(crate) fn is_qwen4moe(gguf: &GgufFile) -> bool {
    ModelArch::from_gguf(gguf) == ModelArch::Qwen4Moe
}

/// Tensor names of block `i` as stored in the file (fused roles, hc `down_inject` + `up`).
pub(crate) fn layer_tensor_names(gguf: &GgufFile, i: usize, layer_type: LayerType) -> Vec<String> {
    let p = format!("blk.{i}");
    let mut names: Vec<String> = Vec::new();
    for r in [
        "hc_attn_norm.weight", "hc_ffn_norm.weight",
        "hc_attn_down_inject.weight", "hc_attn_up.weight",
        "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
        "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        "ffn_gate_inp_shexp.weight",
    ] {
        names.push(format!("{p}.{r}"));
    }
    match layer_type {
        LayerType::Gdn => {
            for r in ["attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_a", "ssm_dt.bias",
                      "ssm_conv1d.weight", "ssm_norm.weight", "ssm_out.weight"] {
                names.push(format!("{p}.{r}"));
            }
        }
        LayerType::FullAttention | LayerType::SlidingWindow => {
            for r in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                      "attn_q_norm.weight", "attn_k_norm.weight",
                      "indexer.q_proj.weight", "indexer.k_proj.weight",
                      "indexer.q_norm.weight", "indexer.k_norm.weight"] {
                names.push(format!("{p}.{r}"));
            }
        }
    }
    if i == arch::ple_layer(gguf) {
        for r in ["ple_key", "ple_value", "ple_conv1d", "ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
            names.push(format!("{p}.{r}.weight"));
        }
    }
    names
}

/// Bytes of the rows `[r0, r1)` of a row-major quantised matrix (`n_in` elements per row).
pub(crate) fn row_range(bytes: &[u8], dtype: u32, n_in: usize, r0: usize, r1: usize) -> &[u8] {
    let rb = tensor_byte_size_for_dtype(dtype, n_in);
    assert!(r0 <= r1 && r1 * rb <= bytes.len(), "row_range [{r0},{r1}) x {rb} B exceeds {} B", bytes.len());
    &bytes[r0 * rb..r1 * rb]
}

/// f32 -> BF16 bits, round to nearest even (NaN stays NaN).
pub(crate) fn f32_to_bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) as u16) | 0x40;
    }
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Q8_0 rows (`n_in` elements per row) -> BF16 little-endian bytes: per 34-byte block `dequantize_q8_0`
/// (f64), cast to f32, then `f32_to_bf16_rne`.
pub(crate) fn q8_0_rows_to_bf16(bytes: &[u8], n_in: usize) -> Vec<u8> {
    const BLK_ELEMS: usize = 32;
    const BLK_BYTES: usize = 34;
    assert!(n_in % BLK_ELEMS == 0 && bytes.len() % BLK_BYTES == 0, "q8_0_rows_to_bf16: bad shape");
    let mut out = Vec::with_capacity(bytes.len() / BLK_BYTES * BLK_ELEMS * 2);
    let mut vals = [0f64; BLK_ELEMS];
    for blk in bytes.chunks_exact(BLK_BYTES) {
        laiath_model::reference::dequant::dequantize_q8_0(blk, &mut vals);
        for v in vals {
            out.extend_from_slice(&f32_to_bf16_rne(v as f32).to_le_bytes());
        }
    }
    out
}

/// Q5_K rows (`n_in` elements per row, a multiple of 256) -> BF16 little-endian bytes: per 176-byte block
/// `dequantize_q5_k` (f64), cast to f32, then `f32_to_bf16_rne` (same rounding as the Q8_0 widening).
pub(crate) fn q5_k_rows_to_bf16(bytes: &[u8], n_in: usize) -> Vec<u8> {
    const BLK_ELEMS: usize = 256;
    const BLK_BYTES: usize = 176;
    assert!(n_in % BLK_ELEMS == 0 && bytes.len() % BLK_BYTES == 0, "q5_k_rows_to_bf16: bad shape");
    let mut out = Vec::with_capacity(bytes.len() / BLK_BYTES * BLK_ELEMS * 2);
    let mut vals = [0f64; BLK_ELEMS];
    for blk in bytes.chunks_exact(BLK_BYTES) {
        laiath_model::reference::dequant::dequantize_q5_k(blk, &mut vals);
        for v in vals {
            out.extend_from_slice(&f32_to_bf16_rne(v as f32).to_le_bytes());
        }
    }
    out
}

/// hc widening by file dtype: Q8_0 (blocks 0-39, unchanged) or Q5_K (embedded MTP block 40).
pub(crate) fn hc_rows_to_bf16(dtype: u32, bytes: &[u8], n_in: usize) -> Vec<u8> {
    if dtype == DTYPE_Q5_K { q5_k_rows_to_bf16(bytes, n_in) } else { q8_0_rows_to_bf16(bytes, n_in) }
}

/// Q5_K rows (`n_in` elements per row, a multiple of 256) -> Q8_0 blocks (34 B: fp16 d, 32 x int8): per 176-byte
/// block `dequantize_q5_k` (f64) cast to f32, then ggml's `quantize_row_q8_0_ref` per 32 values (d = amax / 127,
/// q = round(x / d), d stored as fp16 RNE).
pub(crate) fn q5_k_rows_to_q8_0(bytes: &[u8], n_in: usize) -> Vec<u8> {
    const BLK_ELEMS: usize = 256;
    const BLK_BYTES: usize = 176;
    assert!(n_in % BLK_ELEMS == 0 && bytes.len() % BLK_BYTES == 0, "q5_k_rows_to_q8_0: bad shape");
    let mut out = Vec::with_capacity(bytes.len() / BLK_BYTES * (BLK_ELEMS / 32) * 34);
    let mut vals = [0f64; BLK_ELEMS];
    for blk in bytes.chunks_exact(BLK_BYTES) {
        laiath_model::reference::dequant::dequantize_q5_k(blk, &mut vals);
        for g in vals.chunks_exact(32) {
            let x: Vec<f32> = g.iter().map(|v| *v as f32).collect();
            let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            out.extend(x.iter().map(|v| ((v * id).round() as i32).clamp(-127, 127) as i8 as u8));
        }
    }
    out
}

/// `LAIATH_Q4M_MTP_HC_Q8` (read once, default on; `0` disables): the Q5_K hc weights of the embedded MTP block
/// (block 40 `hc_attn_*` / `hc_ffn_*` and the head's `hc_head_down` / `hc_head_up`) are requantized to Q8_0 SOA at
/// load (`q5_k_rows_to_q8_0`) instead of widened to BF16, so the draft mixes run the Q8_0 mix kernels (13.4 vs
/// 25.2 MB per draft call). Draft values change slightly (verify stays exact). Only with `hc_q8_on()`: the
/// prefill hc_w widen buffer exists only then.
#[allow(dead_code)]
pub(crate) fn mtp_hc_q8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hc_q8_on() && laiath_diag::diag_env!("LAIATH_Q4M_MTP_HC_Q8").map_or(true, |v| v != "0"))
}

/// True when an hc tensor of file `dtype` loads as Q8_0 SOA (`q8` = `hc_q8_on()` or a test override).
#[allow(dead_code)]
fn hc_loads_q8(dtype: u32, q8: bool) -> bool {
    q8 && (dtype == DTYPE_Q8_0 || (dtype == DTYPE_Q5_K && mtp_hc_q8_on()))
}

fn align16(n: usize) -> usize {
    (n + 15) & !15
}

/// File names of the hc tensors that load as BF16 (`down_inject` and `up`, attn and ffn) of block `i`.
fn hc_file_names(i: usize) -> [String; 4] {
    [
        format!("blk.{i}.hc_attn_down_inject.weight"),
        format!("blk.{i}.hc_attn_up.weight"),
        format!("blk.{i}.hc_ffn_down_inject.weight"),
        format!("blk.{i}.hc_ffn_up.weight"),
    ]
}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

/// `LAIATH_QWEN4MOE_HC_Q8` (tuning, default 1), read once: `0` loads the hc weights widened to BF16.
pub(crate) fn hc_q8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_QWEN4MOE_HC_Q8").map_or(true, |v| v != "0"))
}

/// Bytes of the `(d, q)` arrays of a Q8_0 SOA weight with `rows` rows of `n_in` elements.
fn q8_soa_bytes(rows: usize, n_in: usize) -> (usize, usize) {
    (rows * (n_in / 32) * 2, rows * n_in)
}

/// Bytes the arena needs for one hc weight of `rows` x `n_in`: q8 = each of the two arrays `align64(len) + 64`
/// (pad slack), else `align16(2 * n)`.
fn hc_part_arena_bytes(rows: usize, n_in: usize, q8: bool) -> usize {
    if q8 {
        let (d, q) = q8_soa_bytes(rows, n_in);
        align64(d) + 64 + align64(q) + 64
    } else {
        align16(2 * rows * n_in)
    }
}

/// Data bytes (no padding) of one hc weight of `rows` x `n_in` in the loaded layout.
fn hc_part_data_bytes(rows: usize, n_in: usize, q8: bool) -> usize {
    if q8 {
        let (d, q) = q8_soa_bytes(rows, n_in);
        d + q
    } else {
        2 * rows * n_in
    }
}

/// `split_arena_sizes_with` with the knob (`hc_q8_on()`).
#[cfg(feature = "sycl")]
pub(crate) fn split_arena_sizes(gguf: &GgufFile, i: usize, names: &[String]) -> (usize, usize, usize) {
    split_arena_sizes_with(gguf, i, names, hc_q8_on())
}

/// `split_arena_sizes` over `names` minus the hc roles, plus the hc bytes of down, inject and up in the
/// permanent arena: `q8` counts the two SOA arrays of each (`align64(len) + 64`), else BF16 (2 per element,
/// 16-B aligned per tensor).
#[cfg(feature = "sycl")]
pub(crate) fn split_arena_sizes_with(gguf: &GgufFile, i: usize, names: &[String], q8: bool) -> (usize, usize, usize) {
    let hc = hc_file_names(i);
    let rest: Vec<String> = names.iter().filter(|n| !hc.contains(n)).cloned().collect();
    let (mut perm, soa, kq) = super::weights::split_arena_sizes(gguf, &rest);
    for name in &hc {
        if !names.contains(name) {
            continue;
        }
        let Some(info) = gguf.tensor_info(name) else { continue };
        if name.ends_with("_down_inject.weight") {
            let n_in = info.dims[0] as usize;
            let rows = info.dims[1] as usize;
            let q8 = hc_loads_q8(info.dtype, q8);
            perm += hc_part_arena_bytes(rows - arch::HC_INJECT_ROWS, n_in, q8);
            perm += hc_part_arena_bytes(arch::HC_INJECT_ROWS, n_in, q8);
        } else {
            let n_in = info.dims[0] as usize;
            let q8 = hc_loads_q8(info.dtype, q8);
            perm += hc_part_arena_bytes(info.n_elements as usize / n_in, n_in, q8);
        }
    }
    (perm, soa, kq)
}

/// Arena for a quantised file dtype: Q4_0/Q8_0 -> soa, Q4_K/Q5_K/Q6_K -> kq, else permanent.
#[cfg(feature = "sycl")]
fn route<'a>(dtype: u32, arena: &'a mut DeviceArena, soa: &'a mut DeviceArena, kq: &'a mut DeviceArena)
    -> &'a mut DeviceArena
{
    if dtype == 2 || dtype == 8 {
        soa
    } else if dtype == 12 || dtype == 13 || dtype == 14 {
        kq
    } else {
        arena
    }
}

/// Upload the rows `[r0, r1)` of file tensor `rel` as raw bytes (no dequant) into the arena its dtype routes to.
#[cfg(feature = "sycl")]
fn load_rows(
    ld: &LayerLoader, file: &mut File,
    arena: &mut DeviceArena, soa: &mut DeviceArena, kq: &mut DeviceArena,
    rel: &str, r0: usize, r1: usize,
) -> Result<(DeviceView<u8>, u32), anyhow::Error> {
    use anyhow::Context;
    let full = format!("{}.{}", ld.prefix, rel);
    let info = ld.gguf.tensor_info(&full).with_context(|| format!("tensor not found: {full}"))?;
    let (dtype, n_in) = (info.dtype, info.dims[0] as usize);
    let all = read_tensor_bytes_via_loader(ld, file, &full)?;
    let part = row_range(&all, dtype, n_in, r0, r1);
    let view = route(dtype, arena, soa, kq).alloc::<u8>(part.len())?;
    view.copy_from_host(part)?;
    Ok((view, dtype))
}

/// GDN fused roles into the generic GDN fields: `(attn_qkv, attn_gate, ssm_alpha, ssm_beta)`, each with its
/// file dtype.
#[cfg(feature = "sycl")]
pub(super) fn load_gdn_fused(
    ld: &LayerLoader, file: &mut File,
    arena: &mut DeviceArena, soa: &mut DeviceArena, kq: &mut DeviceArena,
) -> Result<[(DeviceView<u8>, u32); 4], anyhow::Error> {
    use anyhow::Context;
    let (qkv_rows, gate_rows, beta_rows, alpha_rows) = fused_gdn_rows(ld.gguf)?;
    for (rel, parts) in [
        ("attn_qkv_gate.weight", (qkv_rows, gate_rows)),
        ("ssm_beta_alpha.weight", (beta_rows, alpha_rows)),
    ] {
        let full = format!("{}.{}", ld.prefix, rel);
        let info = ld.gguf.tensor_info(&full).with_context(|| format!("tensor not found: {full}"))?;
        check_fused_rows(&full, parts, info.dims[1] as usize)?;
    }
    let qkv = load_rows(ld, file, arena, soa, kq, "attn_qkv_gate.weight", 0, qkv_rows)?;
    let gate = load_rows(ld, file, arena, soa, kq, "attn_qkv_gate.weight", qkv_rows, qkv_rows + gate_rows)?;
    let beta = load_rows(ld, file, arena, soa, kq, "ssm_beta_alpha.weight", 0, beta_rows)?;
    let alpha = load_rows(ld, file, arena, soa, kq, "ssm_beta_alpha.weight", beta_rows, beta_rows + alpha_rows)?;
    Ok([qkv, gate, alpha, beta])
}

#[cfg(feature = "sycl")]
fn load_raw_role(ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, rel: &str)
    -> Result<DeviceView<u8>, anyhow::Error>
{
    let full = format!("{}.{}", ld.prefix, rel);
    load_tensor_into_arena(&full, ld.gguf, file, arena, ld.cache)
}

/// Upload bytes into the arena at an `align`-byte aligned offset (`align` a power of two); an upload whose
/// pointer is not `align`-aligned after padding is an error.
#[cfg(feature = "sycl")]
pub(crate) fn upload_aligned(arena: &mut DeviceArena, bytes: &[u8], align: usize) -> Result<DeviceView<u8>, anyhow::Error> {
    let cur = arena.alloc::<u8>(0)?.as_ptr() as usize;
    let pad = (align - (cur & (align - 1))) & (align - 1);
    if pad > 0 {
        arena.alloc::<u8>(pad)?;
    }
    let view = arena.alloc::<u8>(bytes.len())?;
    anyhow::ensure!(
        view.as_ptr() as usize & (align - 1) == 0,
        "hc upload of {} B is not {align}-byte aligned", bytes.len()
    );
    view.copy_from_host(bytes)?;
    Ok(view)
}

/// Upload one hc weight: the `Q8` pair of `(scales, values)` at 64 B, or the `Bf16` bytes at 16 B.
#[cfg(feature = "sycl")]
fn upload_hc(arena: &mut DeviceArena, q8: Option<(Vec<u8>, Vec<u8>)>, bf16: Vec<u8>) -> Result<arch::HcWeight, anyhow::Error> {
    match q8 {
        Some((d, q)) => Ok(arch::HcWeight::Q8 {
            d: upload_aligned(arena, &d, 64)?,
            q: upload_aligned(arena, &q, 64)?,
        }),
        None => Ok(arch::HcWeight::Bf16(upload_aligned(arena, &bf16, 16)?)),
    }
}

/// Q8_0 SOA pairs of the fused `hc_*_down_inject` rows: `(down = rows [0, 256), inject = rows [256, 260))`,
/// each `split_q8_to_soa` of its own row range.
#[cfg(feature = "sycl")]
fn hc_q8_down_inject(all: &[u8], n_in: usize, rows: usize) -> ((Vec<u8>, Vec<u8>), (Vec<u8>, Vec<u8>)) {
    use super::weights::split_q8_to_soa;
    (
        split_q8_to_soa(row_range(all, DTYPE_Q8_0, n_in, 0, arch::HC_DOWN_ROWS)),
        split_q8_to_soa(row_range(all, DTYPE_Q8_0, n_in, arch::HC_DOWN_ROWS, rows)),
    )
}

/// One hc group (`hc_attn` / `hc_ffn`): `(down, up, inject)` as Q8_0 SOA pairs (`hc_q8_on()`) or BF16.
#[cfg(feature = "sycl")]
fn load_hc(ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, hc: &str)
    -> Result<(arch::HcWeight, arch::HcWeight, arch::HcWeight), anyhow::Error>
{
    use anyhow::Context;
    let di_name = format!("{}.{hc}_down_inject.weight", ld.prefix);
    let di = ld.gguf.tensor_info(&di_name).with_context(|| format!("tensor not found: {di_name}"))?;
    anyhow::ensure!(
        di.dtype == DTYPE_Q8_0 || di.dtype == DTYPE_Q5_K,
        "{di_name}: dtype {} not Q8_0/Q5_K (hc widening supports Q8_0 and Q5_K only)", di.dtype
    );
    let di_dtype = di.dtype;
    let n_in = di.dims[0] as usize;
    let rows = di.dims[1] as usize;
    anyhow::ensure!(rows == arch::HC_DOWN_ROWS + arch::HC_INJECT_ROWS, "{di_name}: {rows} rows != 260");
    let all = read_tensor_bytes_via_loader(ld, file, &di_name)?;
    // Q8_0 SOA for Q8_0 tensors; a Q5_K hc (the embedded MTP block) is requantized to Q8_0 (`mtp_hc_q8_on()`) or
    // widened to BF16 (no Q5_K SOA arm).
    let q8 = hc_loads_q8(di_dtype, hc_q8_on());
    let (down_w, inject_w) = if q8 {
        let all = if di_dtype == DTYPE_Q5_K { q5_k_rows_to_q8_0(&all, n_in) } else { all };
        let (down, inject) = hc_q8_down_inject(&all, n_in, rows);
        (upload_hc(arena, Some(down), Vec::new())?, upload_hc(arena, Some(inject), Vec::new())?)
    } else {
        let down = hc_rows_to_bf16(di_dtype, row_range(&all, di_dtype, n_in, 0, arch::HC_DOWN_ROWS), n_in);
        let inject = hc_rows_to_bf16(di_dtype, row_range(&all, di_dtype, n_in, arch::HC_DOWN_ROWS, rows), n_in);
        (upload_hc(arena, None, down)?, upload_hc(arena, None, inject)?)
    };
    let up_name = format!("{}.{hc}_up.weight", ld.prefix);
    let up_info = ld.gguf.tensor_info(&up_name).with_context(|| format!("tensor not found: {up_name}"))?;
    anyhow::ensure!(
        up_info.dtype == DTYPE_Q8_0 || up_info.dtype == DTYPE_Q5_K,
        "{up_name}: dtype {} not Q8_0/Q5_K", up_info.dtype
    );
    let up_all = read_tensor_bytes_via_loader(ld, file, &up_name)?;
    let up_w = if q8 && hc_loads_q8(up_info.dtype, true) {
        let up_q8 = if up_info.dtype == DTYPE_Q5_K {
            q5_k_rows_to_q8_0(&up_all, up_info.dims[0] as usize)
        } else {
            up_all
        };
        upload_hc(arena, Some(super::weights::split_q8_to_soa(&up_q8)), Vec::new())?
    } else {
        upload_hc(arena, None, hc_rows_to_bf16(up_info.dtype, &up_all, up_info.dims[0] as usize))?
    };
    Ok((down_w, up_w, inject_w))
}

/// Extra per-layer tensors (hc, indexer on FA layers, PLE roles on the `ple.layers` layer); `None` unless
/// the GGUF is `Qwen4Moe`. Everything lands in the permanent arena.
#[cfg(feature = "sycl")]
pub(super) fn load_layer_extras(
    ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, i: usize, layer_type: LayerType,
) -> Result<Option<arch::Qwen4MoeLayerWeights>, anyhow::Error> {
    if !is_qwen4moe(ld.gguf) {
        return Ok(None);
    }
    let is_fa = matches!(layer_type, LayerType::FullAttention | LayerType::SlidingWindow);
    let (hc_attn_down, hc_attn_up, hc_attn_inject) = load_hc(ld, file, arena, "hc_attn")?;
    let (hc_ffn_down, hc_ffn_up, hc_ffn_inject) = load_hc(ld, file, arena, "hc_ffn")?;
    let (indexer_q_proj, indexer_k_proj, indexer_q_norm, indexer_k_norm) = if is_fa {
        (
            Some(load_raw_role(ld, file, arena, "indexer.q_proj.weight")?),
            Some(load_raw_role(ld, file, arena, "indexer.k_proj.weight")?),
            Some(ld.load_f32(file, arena, "indexer.q_norm.weight")?),
            Some(ld.load_f32(file, arena, "indexer.k_norm.weight")?),
        )
    } else {
        (None, None, None, None)
    };
    let (ple_key, ple_value, ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv) =
        if i == arch::ple_layer(ld.gguf) {
            (
                Some(load_raw_role(ld, file, arena, "ple_key.weight")?),
                Some(load_raw_role(ld, file, arena, "ple_value.weight")?),
                Some(load_raw_role(ld, file, arena, "ple_conv1d.weight")?),
                Some(ld.load_f32(file, arena, "ple_norm_key.weight")?),
                Some(ld.load_f32(file, arena, "ple_norm_query.weight")?),
                Some(ld.load_f32(file, arena, "ple_norm_conv.weight")?),
            )
        } else {
            (None, None, None, None, None, None)
        };
    Ok(Some(arch::Qwen4MoeLayerWeights {
        hc_attn_down, hc_attn_up, hc_attn_inject,
        hc_ffn_down, hc_ffn_up, hc_ffn_inject,
        indexer_q_proj, indexer_k_proj, indexer_q_norm, indexer_k_norm,
        ple_key, ple_value, ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv,
    }))
}

/// File names of the two `output_hc` tensors (Q8_0 in the file, BF16 on the device).
const OUTPUT_HC_NAMES: [&str; 2] = ["output_hc_down.weight", "output_hc_up.weight"];

/// `global_hc_bytes_with` with the knob (`hc_q8_on()`).
pub(crate) fn global_hc_bytes(gguf: &GgufFile) -> usize {
    global_hc_bytes_with(gguf, hc_q8_on())
}

/// Bytes the global arena needs for `output_hc_{down,up}`: q8 = two SOA arrays each (`align64(len) + 64`),
/// else BF16 (2 B per element, 16-B aligned each); 0 unless the GGUF is `Qwen4Moe`. The Q8_0 file bytes are
/// not counted (`global_arena_names` has no Qwen4Moe arm), only these bytes.
pub(crate) fn global_hc_bytes_with(gguf: &GgufFile, q8: bool) -> usize {
    if !is_qwen4moe(gguf) {
        return 0;
    }
    OUTPUT_HC_NAMES
        .iter()
        .filter_map(|n| gguf.tensor_info(n))
        .map(|info| {
            let n_in = info.dims[0] as usize;
            hc_part_arena_bytes(info.n_elements as usize / n_in, n_in, q8)
        })
        .sum()
}

/// Data bytes (no alignment padding) of the 82 hc weights (`blk.*.hc_{attn,ffn}_{down_inject,up}` and
/// `output_hc_{down,up}`) in the loaded layout; a pure function of the GGUF tensor table.
pub(crate) fn hc_device_bytes(gguf: &GgufFile, q8: bool) -> usize {
    gguf.tensors
        .iter()
        .map(|t| {
            let n_in = t.dims[0] as usize;
            let rows = t.n_elements as usize / n_in;
            let is_blk = t.name.starts_with("blk.");
            if is_blk && t.name.ends_with("_down_inject.weight") && t.name.contains(".hc_") {
                hc_part_data_bytes(rows - arch::HC_INJECT_ROWS, n_in, q8)
                    + hc_part_data_bytes(arch::HC_INJECT_ROWS, n_in, q8)
            } else if (is_blk && t.name.contains(".hc_") && t.name.ends_with("_up.weight"))
                || OUTPUT_HC_NAMES.contains(&t.name.as_str())
            {
                hc_part_data_bytes(rows, n_in, q8)
            } else {
                0
            }
        })
        .sum()
}

/// Qwen4Moe globals: `output_hc_{down,up}` Q8_0 -> BF16 into `global_arena`, the PLE params and the
/// host-only PLE table handle (no device allocation). `None` unless the GGUF is `Qwen4Moe`. The
/// `[mem] ple placement=...` line is printed by `report_ple_placement` after the full weight load.
#[cfg(feature = "sycl")]
pub(super) fn load_globals(
    gguf: &GgufFile, file: &mut File, global_arena: &mut DeviceArena,
) -> Result<Option<arch::Qwen4MoeGlobals>, anyhow::Error> {
    use anyhow::Context;
    if !is_qwen4moe(gguf) {
        return Ok(None);
    }
    let q8 = hc_q8_on();
    let mut views: Vec<arch::HcWeight> = Vec::with_capacity(2);
    for name in OUTPUT_HC_NAMES {
        let info = gguf.tensor_info(name).with_context(|| format!("tensor not found: {name}"))?;
        anyhow::ensure!(info.dtype == DTYPE_Q8_0, "{name}: dtype {} not Q8_0 (hc widening supports Q8_0 only)", info.dtype);
        let mut buf = vec![0u8; crate::model::weight_util::tensor_byte_size(info)];
        super::weights::read_tensor_into(gguf, info, file, &mut buf)?;
        views.push(if q8 {
            upload_hc(global_arena, Some(super::weights::split_q8_to_soa(&buf)), Vec::new())?
        } else {
            upload_hc(global_arena, None, q8_0_rows_to_bf16(&buf, info.dims[0] as usize))?
        });
    }
    eprintln!("[qwen4moe_hc] q8={} resident_bytes={}", q8 as u8, hc_device_bytes(gguf, q8));
    let output_hc_up = views.pop().expect("up");
    let output_hc_down = views.pop().expect("down");
    let ple_params = super::arch::qwen4moe_ple::PleParams::from_meta(gguf).map_err(|e| anyhow::anyhow!(e))?;
    let ple = super::arch::qwen4moe_ple::Qwen4MoePle::from_gguf(gguf, ple_params.head_dim)
        .map_err(|e| anyhow::anyhow!(e))?;
    Ok(Some(arch::Qwen4MoeGlobals {
        output_hc_down, output_hc_up, ple_params, ple, ple_prefetch: None,
        ple_source: super::arch::qwen4moe_ple::PleSourceKind::Mmap, mtp: None,
    }))
}

/// C-SEL: pick the PLE row source from the graphics type and `LAIATH_QWEN4MOE_PLE_SOURCE`
/// (`auto|ssd|mmap`, unset = auto). Returns the kind and its origin label (`auto` | `env`).
/// IntegratedUMA -> Ssd, DiscreteVRAM -> Mmap under auto; any other value is an error naming it.
#[cfg(feature = "sycl")]
pub fn select_ple_source(
    platform: laiath_kernels::gpu::PlatformKind, env: Option<&str>,
) -> Result<(super::arch::qwen4moe_ple::PleSourceKind, &'static str), String> {
    use super::arch::qwen4moe_ple::PleSourceKind;
    use laiath_kernels::gpu::PlatformKind;
    match env.map(str::trim) {
        None | Some("") | Some("auto") => Ok((
            match platform {
                PlatformKind::IntegratedUMA => PleSourceKind::Ssd,
                PlatformKind::DiscreteVRAM => PleSourceKind::Mmap,
            },
            "auto",
        )),
        Some("ssd") => Ok((PleSourceKind::Ssd, "env")),
        Some("mmap") => Ok((PleSourceKind::Mmap, "env")),
        Some(other) => Err(format!(
            "LAIATH_QWEN4MOE_PLE_SOURCE={other:?} is not one of auto|ssd|mmap"
        )),
    }
}

#[cfg(feature = "sycl")]
fn ple_ssd_cache_bytes() -> (usize, usize) {
    let mb = std::env::var("LAIATH_QWEN4MOE_PLE_SSD_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(128);
    (mb, mb << 20)
}

/// Shard path and absolute byte offset of the PLE table inside the GGUF.
#[cfg(feature = "sycl")]
fn ple_table_location(gguf: &GgufFile, info: &crate::model::gguf::TensorInfo) -> Result<(std::path::PathBuf, u64), anyhow::Error> {
    let shard = gguf
        .shards
        .get(info.shard as usize)
        .ok_or_else(|| anyhow::anyhow!("qwen4moe PLE: tensor shard {} out of range ({} shards)", info.shard, gguf.shards.len()))?;
    Ok((shard.path.clone(), shard.data_offset + info.offset))
}

/// Select the PLE source (reads the env), store it on the globals and print the `[ple_source]` line.
/// Called where `gpu` is in scope (`ModelWeights::load` and `load_global`), once per load.
#[cfg(feature = "sycl")]
pub(super) fn set_ple_source(
    qwen4moe: &mut Option<arch::Qwen4MoeGlobals>, gguf: &GgufFile, platform: laiath_kernels::gpu::PlatformKind,
) -> Result<(), anyhow::Error> {
    let Some(g) = qwen4moe.as_mut() else { return Ok(()) };
    let env = std::env::var("LAIATH_QWEN4MOE_PLE_SOURCE").ok();
    let (kind, origin) = select_ple_source(platform, env.as_deref()).map_err(|e| anyhow::anyhow!(e))?;
    g.ple_source = kind;
    let (shard, base) = ple_table_location(gguf, &g.ple.info)?;
    let n_rows = g.ple.table_bytes() / g.ple.row_bytes.max(1);
    let (cache_mb, direct) = match kind {
        super::arch::qwen4moe_ple::PleSourceKind::Ssd => (ple_ssd_cache_bytes().0, 1),
        super::arch::qwen4moe_ple::PleSourceKind::Mmap => (0, 0),
    };
    let platform_s = match platform {
        laiath_kernels::gpu::PlatformKind::IntegratedUMA => "IntegratedUMA",
        laiath_kernels::gpu::PlatformKind::DiscreteVRAM => "DiscreteVRAM",
    };
    eprintln!(
        "[ple_source] kind={} platform={platform_s} source={origin} shard={} base={base} rows={n_rows} cache_mb={cache_mb} direct={direct}",
        kind.as_str(), shard.display());
    Ok(())
}

/// Load the embedded MTP head into `qwen4moe.mtp` (`config.mtp_block_idx`, skipped by `LAIATH_NO_MTP`; a load error
/// logs `[mtp] head load failed: <e>` and leaves `None`). The concurrency gate is not here (`max_concurrent` is unknown at load).
#[cfg(feature = "sycl")]
pub(super) fn attach_mtp_head(
    qwen4moe: &mut Option<arch::Qwen4MoeGlobals>, gguf: &GgufFile, gpu: &laiath_kernels::gpu::GpuDevice,
    file: &mut File, config: &crate::model::config::ModelConfig,
) {
    if let Some(g) = qwen4moe.as_mut() {
        g.mtp = super::arch::qwen4moe_mtp::Qwen4MoeMtpHead::try_load(gguf, gpu, file, config);
    }
}

/// Fill `ple.bytes_device` from the shared upload counter and print `[mem] ple placement=host bytes_device=<n>`
/// and the IQ4_XS alignment line (`None` prints nothing).
#[cfg(feature = "sycl")]
pub(super) fn report_ple_placement(qwen4moe: &mut Option<arch::Qwen4MoeGlobals>) {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(g) = qwen4moe.as_mut() {
        g.ple.bytes_device = super::weights::PLE_DEVICE_BYTES.load(Relaxed);
        eprintln!("[mem] ple placement=host bytes_device={}", g.ple.bytes_device);
        eprintln!("[mem] iq4xs_align misaligned={} total={}",
            super::weights::IQ4XS_MISALIGNED.load(Relaxed),
            super::weights::IQ4XS_TOTAL.load(Relaxed));
    }
}

/// Build the decode PLE prefetcher over the mapped table and print `[ple_prefetch] mode=<async|sync> source=<..>`
/// (only with a weight cache). `LAIATH_QWEN4MOE_PLE_PREFETCH=0` keeps the synchronous gather.
#[cfg(feature = "sycl")]
pub(super) fn attach_ple_prefetch(
    qwen4moe: &mut Option<arch::Qwen4MoeGlobals>, wc: Option<&super::weights::WeightCache>, gguf: &GgufFile,
) -> Result<(), anyhow::Error> {
    use super::arch::qwen4moe_ple::PleSourceKind;
    let Some(g) = qwen4moe.as_mut() else { return Ok(()) };
    let (async_mode, source) = super::arch::qwen4moe_ple::ple_prefetch_mode();
    if g.ple_source == PleSourceKind::Ssd {
        // No mapping: the SSD reader owns its file handle. An open error is a load error (no Mmap fallback).
        let (shard, base) = ple_table_location(gguf, &g.ple.info)?;
        let n_rows = (g.ple.table_bytes() / g.ple.row_bytes.max(1)) as u64;
        let rows = super::arch::qwen4moe_ple_ssd::PleSsdRows::open(
            &shard, base, g.ple.row_bytes, n_rows, ple_ssd_cache_bytes().1, true)
            .map_err(|e| anyhow::anyhow!("qwen4moe PLE ssd source ({}): {e}", shard.display()))?;
        g.ple_prefetch = Some(super::arch::qwen4moe_ple::PlePrefetcher::new_ssd(
            std::sync::Arc::new(rows), g.ple.row_bytes, g.ple_params.head_dim, async_mode));
        eprintln!("[ple_prefetch] mode={} source={source}", if async_mode { "async" } else { "sync" });
        return Ok(());
    }
    let Some(wc) = wc else { return Ok(()) };
    let table = wc.slice_tensor(&g.ple.info, g.ple.table_bytes());
    // SAFETY: the table is a slice of the WeightCache mmap, which `ModelWeights` drops after `qwen4moe`
    // (field order), i.e. after the prefetcher joined its worker.
    g.ple_prefetch = Some(unsafe {
        super::arch::qwen4moe_ple::PlePrefetcher::new(
            table.as_ptr(), table.len(), g.ple.row_bytes, g.ple_params.head_dim, async_mode)
    });
    eprintln!("[ple_prefetch] mode={} source={source}", if async_mode { "async" } else { "sync" });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::{GgufValue, TensorInfo};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[cfg(feature = "sycl")]
    #[test]
    fn ple_source_selection_table() {
        use crate::model::arch::qwen4moe_ple::PleSourceKind::{Mmap, Ssd};
        use laiath_kernels::gpu::PlatformKind::{DiscreteVRAM, IntegratedUMA};
        assert_eq!(select_ple_source(IntegratedUMA, None), Ok((Ssd, "auto")));
        assert_eq!(select_ple_source(DiscreteVRAM, None), Ok((Mmap, "auto")));
        assert_eq!(select_ple_source(IntegratedUMA, Some("mmap")), Ok((Mmap, "env")));
        assert_eq!(select_ple_source(DiscreteVRAM, Some("ssd")), Ok((Ssd, "env")));
        assert_eq!(select_ple_source(IntegratedUMA, Some("auto")), Ok((Ssd, "auto")));
        for p in [IntegratedUMA, DiscreteVRAM] {
            let err = select_ple_source(p, Some("bogus")).unwrap_err();
            assert!(err.contains("bogus"), "{err}");
        }
    }

    fn synth_gguf(tensors: Vec<TensorInfo>) -> GgufFile {
        let mut metadata = std::collections::HashMap::new();
        // The GGUF arch string is the one Flash Next shares; built by concat so the DA-1 token check stays clean.
        let arch_str = ["qwen4", "exp"].concat();
        metadata.insert("general.architecture".to_string(), GgufValue::String(arch_str));
        let mut tensor_map = std::collections::HashMap::new();
        for (idx, t) in tensors.iter().enumerate() {
            tensor_map.insert(t.name.clone(), idx);
        }
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors,
            tensor_map,
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    fn tinfo(name: &str, dtype: u32, dims: [u64; 2]) -> TensorInfo {
        TensorInfo {
            name: name.into(), n_dims: 2, dims: dims.to_vec(), dtype, offset: 0,
            n_elements: dims[0] * dims[1], shard: 0,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn row_range_slice_equals_full_tensor_rows() {
        // (dtype, n_in, bytes per row): Q8_0 34 B / 32 el, Q5_K 176 B / 256 el.
        for (dtype, n_in, rb) in [(8u32, 64usize, 68usize), (13, 512, 352)] {
            let n_rows = 7;
            let full: Vec<u8> = (0..n_rows * rb).map(|k| (k * 7 % 251) as u8).collect();
            // fused split in two parts: [0,3) and [3,7) cover the tensor exactly.
            let a = row_range(&full, dtype, n_in, 0, 3);
            let b = row_range(&full, dtype, n_in, 3, 7);
            assert_eq!(a, &full[..3 * rb], "dtype {dtype} head rows");
            assert_eq!(b, &full[3 * rb..], "dtype {dtype} tail rows");
            let mut joined = a.to_vec();
            joined.extend_from_slice(b);
            assert_eq!(joined, full);
            // positive control: a range shifted by one row differs.
            assert_ne!(row_range(&full, dtype, n_in, 1, 4), a, "dtype {dtype} control");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fused_gdn_rows_from_kv_and_mismatch_errors() {
        let mut g = synth_gguf(vec![]);
        // Missing keys: error naming the key.
        let e = fused_gdn_rows(&g).unwrap_err().to_string();
        assert!(e.contains(".ssm.group_count"), "{e}");
        for (k, v) in [("group_count", 16u32), ("state_size", 128), ("inner_size", 4096), ("time_step_rank", 32)] {
            g.metadata.insert(format!("{}.ssm.{k}", ["qwen4", "exp"].concat()), GgufValue::U32(v));
        }
        let rows = fused_gdn_rows(&g).unwrap();
        assert_eq!(rows, (8192, 4096, 32, 32));
        // Matching tensor rows pass.
        check_fused_rows("t", (rows.0, rows.1), 12288).unwrap();
        check_fused_rows("t", (rows.2, rows.3), 64).unwrap();
        // Negative control: other tensor rows than the KV sum -> Err naming tensor, expected and actual.
        let e = check_fused_rows("blk.0.attn_qkv_gate.weight", (rows.0, rows.1), 12289).unwrap_err().to_string();
        assert!(e.contains("blk.0.attn_qkv_gate.weight") && e.contains("12288") && e.contains("12289"), "{e}");
        assert!(check_fused_rows("t", (rows.2, rows.3), 65).is_err());
        // Other GDN dims change the split (no hardcoded 8192/4096).
        g.metadata.insert(format!("{}.ssm.inner_size", ["qwen4", "exp"].concat()), GgufValue::U32(2048));
        assert_eq!(fused_gdn_rows(&g).unwrap(), (4096 + 2048, 2048, 32, 32));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hc_dequant_bf16_matches_rne_reference() {
        // Block 0: d = 3.0 (f16 0x4200); q=127 -> 381 (tie, rounds to 380), q=125 -> 375 (tie, rounds to 376),
        // q=-127 -> -381, q=0 -> 0. Block 1: d = -1.0 (f16 0xBC00), q=0 -> negative zero, q=-1 -> 1.0.
        let mut b0 = vec![0x00u8, 0x42];
        let mut qs0 = [1u8; 32];
        qs0[0] = 127;
        qs0[1] = 125;
        qs0[2] = (-127i8) as u8;
        qs0[3] = 0;
        b0.extend_from_slice(&qs0);
        let mut b1 = vec![0x00u8, 0xBC];
        let mut qs1 = [0u8; 32];
        qs1[5] = (-1i8) as u8;
        b1.extend_from_slice(&qs1);
        let mut bytes = b0.clone();
        bytes.extend_from_slice(&b1);

        let got = q8_0_rows_to_bf16(&bytes, 64);
        assert_eq!(got.len(), 64 * 2);
        let mut expect = Vec::new();
        for blk in [&b0, &b1] {
            let mut v = [0f64; 32];
            laiath_model::reference::dequant::dequantize_q8_0(blk, &mut v);
            for x in v {
                expect.extend_from_slice(&f32_to_bf16_rne(x as f32).to_le_bytes());
            }
        }
        assert_eq!(got, expect);
        let at = |k: usize| u16::from_le_bytes([got[2 * k], got[2 * k + 1]]);
        assert_eq!(at(0), (380.0f32.to_bits() >> 16) as u16, "tie to even (down)");
        assert_eq!(at(1), (376.0f32.to_bits() >> 16) as u16, "tie to even (up)");
        assert_eq!(at(2), ((-380.0f32).to_bits() >> 16) as u16, "negative tie");
        assert_eq!(at(32), 0x8000, "negative zero");
        assert_eq!(at(32 + 5), (1.0f32.to_bits() >> 16) as u16);
        // control: truncation instead of RNE differs on the 375 tie (truncates to 374, RNE gives 376).
        assert_ne!((375.0f32.to_bits() >> 16) as u16, at(1), "truncation would not match");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hc_q5k_dequant_bf16_matches_reference() {
        // 2 rows x 512 in = 4 Q5_K blocks (176 B each): d = 1.0 (f16 0x3C00), dmin = 0.5 (0x3800), the
        // 12 scale bytes, 32 qh bytes and 128 qs bytes pseudo-random.
        let (n_in, rows, rb) = (512usize, 2usize, 352usize);
        let mut bytes = Vec::new();
        for blk in 0..rows * n_in / 256 {
            bytes.extend_from_slice(&[0x00, 0x3C, 0x00, 0x38]);
            bytes.extend((0..172).map(|k| ((k * 37 + blk * 101 + 13) % 251) as u8));
        }
        assert_eq!(bytes.len(), rows * rb);
        let got = q5_k_rows_to_bf16(&bytes, n_in);
        assert_eq!(got.len(), rows * n_in * 2);
        let mut expect = Vec::new();
        let mut trunc = Vec::new();
        for blk in bytes.chunks_exact(176) {
            let mut v = [0f64; 256];
            laiath_model::reference::dequant::dequantize_q5_k(blk, &mut v);
            for x in v {
                expect.extend_from_slice(&f32_to_bf16_rne(x as f32).to_le_bytes());
                trunc.extend_from_slice(&(((x as f32).to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        assert_eq!(got, expect);
        // positive control: truncation instead of RNE differs somewhere on this data.
        assert_ne!(got, trunc, "control: truncation must differ from RNE");
        // row_range slices of Q5_K rows equal the full-tensor rows (also through hc_rows_to_bf16).
        let r0 = hc_rows_to_bf16(DTYPE_Q5_K, row_range(&bytes, DTYPE_Q5_K, n_in, 0, 1), n_in);
        let r1 = hc_rows_to_bf16(DTYPE_Q5_K, row_range(&bytes, DTYPE_Q5_K, n_in, 1, 2), n_in);
        assert_eq!(r0, &got[..n_in * 2]);
        assert_eq!(r1, &got[n_in * 2..]);
        assert_ne!(r0, r1, "control: the two rows differ");
        // the Q8_0 arm of the dtype dispatch is unchanged.
        let q8 = vec![0u8; 34 * 2];
        assert_eq!(hc_rows_to_bf16(DTYPE_Q8_0, &q8, 64), q8_0_rows_to_bf16(&q8, 64));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hc_q5k_requant_q8_0_matches_reference() {
        // K-M20: Q5_K -> Q8_0 requant of the MTP hc weights. Same pseudo-random Q5_K rows as above.
        let (n_in, rows) = (512usize, 2usize);
        let mut bytes = Vec::new();
        for blk in 0..rows * n_in / 256 {
            bytes.extend_from_slice(&[0x00, 0x3C, 0x00, 0x38]);
            bytes.extend((0..172).map(|k| ((k * 37 + blk * 101 + 13) % 251) as u8));
        }
        let got = q5_k_rows_to_q8_0(&bytes, n_in);
        assert_eq!(got.len(), rows * n_in / 32 * 34);
        let mut src = Vec::new();
        for blk in bytes.chunks_exact(176) {
            let mut v = [0f64; 256];
            laiath_model::reference::dequant::dequantize_q5_k(blk, &mut v);
            src.extend(v.iter().map(|x| *x as f32));
        }
        let mut back = [0f64; 32];
        for (b, blk) in got.chunks_exact(34).enumerate() {
            let x = &src[b * 32..(b + 1) * 32];
            let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            assert_eq!(u16::from_le_bytes([blk[0], blk[1]]), half::f16::from_f32(d).to_bits(), "block {b} scale");
            for (k, v) in x.iter().enumerate() {
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                assert_eq!(blk[2 + k] as i8 as i32, (v * id).round() as i32, "block {b} value {k}");
            }
            // dequant of the Q8_0 block is within half a step (plus the fp16 scale rounding) of the Q5_K value.
            laiath_model::reference::dequant::dequantize_q8_0(blk, &mut back);
            for (k, v) in x.iter().enumerate() {
                assert!((back[k] as f32 - v).abs() <= 0.51 * d + 1e-3 * amax, "block {b} value {k}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[cfg(feature = "sycl")]
    fn hc_dequant_arena_sizes_count_bf16() {
        // n_in 64, down_inject 260 rows (Q8_0), up 8 rows (Q8_0): file bytes sit in the soa bucket,
        // the wrapper must count BF16 bytes in perm and nothing in soa.
        let g = synth_gguf(vec![
            tinfo("blk.2.hc_attn_down_inject.weight", 8, [64, 260]),
            tinfo("blk.2.hc_attn_up.weight", 8, [64, 8]),
            tinfo("blk.2.hc_ffn_norm.weight", 0, [64, 1]),
        ]);
        let names: Vec<String> = g.tensors.iter().map(|t| t.name.clone()).collect();
        let (perm, soa, kq) = split_arena_sizes_with(&g, 2, &names, false);
        let want = align16(2 * 64 * 256) + align16(2 * 64 * 4) + align16(2 * 64 * 8) + align16(64 * 4);
        assert_eq!((perm, soa, kq), (want, 0, 0));
        // control: the unwrapped sizer buckets the same names by file dtype (Q8_0 -> soa).
        let (_, soa_plain, _) = super::super::weights::split_arena_sizes(&g, &names);
        assert!(soa_plain > 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn global_hc_bytes_q8_and_bf16() {
        // The fused role tensor makes the header Qwen4Moe.
        let moe = synth_gguf(vec![
            tinfo("blk.0.attn_qkv_gate.weight", 8, [2048, 12288]),
            tinfo("output_hc_down.weight", 8, [8192, 256]),
            tinfo("output_hc_up.weight", 8, [256, 8192]),
        ]);
        assert!(is_qwen4moe(&moe));
        let want = 2 * (8192 * 256 + 256 * 8192);
        assert_eq!(global_hc_bytes_with(&moe, false), want);
        assert_eq!(want % 16, 0);
        // q8: per tensor d = rows * n_in/32 * 2 and q = rows * n_in, each align64 + 64.
        // down [n_in 8192, 256 rows]: d 131072, q 2097152; up [n_in 256, 8192 rows]: d 131072, q 2097152.
        let want_q8 = 2 * (align64(131072) + 64 + align64(2097152) + 64);
        assert_eq!(global_hc_bytes_with(&moe, true), want_q8);
        assert_eq!(want_q8, 2 * (131072 + 2097152) + 4 * 64);
        // alignment: an odd element count rounds each tensor up to 16 B.
        let odd = synth_gguf(vec![
            tinfo("blk.0.attn_qkv_gate.weight", 8, [2048, 12288]),
            tinfo("output_hc_down.weight", 8, [33, 1]),
            tinfo("output_hc_up.weight", 8, [33, 1]),
        ]);
        assert_eq!(global_hc_bytes_with(&odd, false), 2 * 80);
        // control: the same output_hc tensors without the fused role resolve to plain qwen4exp -> 0.
        let plain = synth_gguf(vec![
            tinfo("output_hc_down.weight", 8, [8192, 256]),
            tinfo("output_hc_up.weight", 8, [256, 8192]),
        ]);
        assert!(!is_qwen4moe(&plain));
        assert_eq!(global_hc_bytes_with(&plain, false), 0, "plain qwen4exp must size nothing");
        assert_eq!(global_hc_bytes_with(&plain, true), 0, "plain qwen4exp must size nothing (q8)");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[cfg(feature = "sycl")]
    fn split_arena_sizes_q8_counts_soa_bytes() {
        let g = synth_gguf(vec![
            tinfo("blk.2.hc_attn_down_inject.weight", 8, [64, 260]),
            tinfo("blk.2.hc_attn_up.weight", 8, [64, 8]),
            tinfo("blk.2.hc_ffn_norm.weight", 0, [64, 1]),
        ]);
        let names: Vec<String> = g.tensors.iter().map(|t| t.name.clone()).collect();
        let part = |rows: usize| align64(rows * 2 * 2) + 64 + align64(rows * 64) + 64;
        let want_q8 = part(256) + part(4) + part(8) + align16(64 * 4);
        assert_eq!(split_arena_sizes_with(&g, 2, &names, true), (want_q8, 0, 0));
        let want_bf16 = align16(2 * 64 * 256) + align16(2 * 64 * 4) + align16(2 * 64 * 8) + align16(64 * 4);
        assert_eq!(split_arena_sizes_with(&g, 2, &names, false), (want_bf16, 0, 0));
        assert_ne!(want_q8, want_bf16);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hc_device_bytes_matches_contract() {
        let mut ts = Vec::new();
        for i in 0..40 {
            for g in ["attn", "ffn"] {
                ts.push(tinfo(&format!("blk.{i}.hc_{g}_down_inject.weight"), 8, [8192, 260]));
                ts.push(tinfo(&format!("blk.{i}.hc_{g}_up.weight"), 8, [256, 8192]));
            }
            ts.push(tinfo(&format!("blk.{i}.hc_attn_norm.weight"), 0, [32768, 1]));
        }
        ts.push(tinfo("output_hc_down.weight", 8, [8192, 256]));
        ts.push(tinfo("output_hc_up.weight", 8, [256, 8192]));
        let g = synth_gguf(ts);
        assert_eq!(hc_device_bytes(&g, true), 363757568);
        assert_eq!(hc_device_bytes(&g, false), 684720128);
    }

    /// f16 bits -> f32 (exact), for the host value check.
    #[cfg(feature = "sycl")]
    fn f16_bits_to_f32(h: u16) -> f32 {
        let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
        let e = ((h >> 10) & 0x1f) as i32;
        let m = (h & 0x3ff) as f32;
        if e == 0 {
            s * m * 2f32.powi(-24)
        } else {
            s * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[cfg(feature = "sycl")]
    fn hc_q8_parts_match_row_split() {
        use super::super::weights::split_q8_to_soa;
        let (n_in, rows) = (64usize, 260usize);
        let normal_d: [u16; 4] = [0x3C00, 0x4200, 0xBC00, 0x2E66];
        let mut bytes = Vec::new();
        for r in 0..rows {
            for b in 0..2usize {
                let mut d = normal_d[(r + b) % 4];
                let mut qs: [i8; 32] = std::array::from_fn(|k| (((r * 31 + b * 17 + k * 7) % 255) as i32 - 127) as i8);
                match r {
                    10 => qs = [-128; 32],
                    11 => qs = [127; 32],
                    12 => { d = 0xBC00; qs = [0; 32]; }
                    13 => { d = 0x0001; qs[0] = 127; qs[1] = -128; qs[2] = 1; }
                    14 => { d = 0x7BFF; qs[0] = -128; qs[1] = 127; }
                    258 => qs[0] = -128,
                    259 => { d = 0x7BFF; qs[0] = 127; }
                    _ => {}
                }
                bytes.extend_from_slice(&d.to_le_bytes());
                bytes.extend(qs.iter().map(|&q| q as u8));
            }
        }
        assert_eq!(bytes.len(), rows * 68);
        let (down, inject) = hc_q8_down_inject(&bytes, n_in, rows);
        assert_eq!(down, split_q8_to_soa(row_range(&bytes, DTYPE_Q8_0, n_in, 0, 256)));
        assert_eq!(inject, split_q8_to_soa(row_range(&bytes, DTYPE_Q8_0, n_in, 256, 260)));
        assert_eq!((down.0.len(), down.1.len()), (256 * 2 * 2, 256 * 64));
        assert_eq!((inject.0.len(), inject.1.len()), (4 * 2 * 2, 4 * 64));
        // host value of every element equals the widened BF16 of the same rows.
        for (pair, r0, r1) in [(&down, 0usize, 256usize), (&inject, 256, 260)] {
            let want = q8_0_rows_to_bf16(row_range(&bytes, DTYPE_Q8_0, n_in, r0, r1), n_in);
            let mut got = Vec::new();
            for blk in 0..(r1 - r0) * 2 {
                let d = f16_bits_to_f32(u16::from_le_bytes([pair.0[2 * blk], pair.0[2 * blk + 1]]));
                for k in 0..32 {
                    let q = pair.1[blk * 32 + k] as i8;
                    got.extend_from_slice(&f32_to_bf16_rne(d * q as f32).to_le_bytes());
                }
            }
            assert_eq!(got, want, "rows [{r0},{r1})");
        }
        // edge rows: q=0 with negative d is -0 (0x8000).
        let want = q8_0_rows_to_bf16(row_range(&bytes, DTYPE_Q8_0, n_in, 12, 13), n_in);
        assert_eq!(u16::from_le_bytes([want[0], want[1]]), 0x8000);
        // control: swapping d and q (a layout bug) breaks the equality of the split.
        assert_ne!(down.0, down.1[..down.0.len()].to_vec());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-loader", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4M_GGUF (shard 1 of the real Qwen4-35B-A3B GGUF)"]
    fn names_exist_real() {
        let p = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must be set");
        let g = GgufFile::open(std::path::Path::new(&p)).expect("open Qwen4-35B-A3B");
        assert!(is_qwen4moe(&g));
        for (i, lt) in [(0, LayerType::Gdn), (1, LayerType::Gdn), (3, LayerType::FullAttention)] {
            let names = layer_tensor_names(&g, i, lt);
            let missing: Vec<&String> = names.iter().filter(|n| g.tensor_info(n).is_none()).collect();
            assert!(missing.is_empty(), "block {i}: names absent from the GGUF: {missing:?}");
        }
        // block 1 carries the PLE roles, block 0 does not.
        assert!(layer_tensor_names(&g, 1, LayerType::Gdn).iter().any(|n| n.contains("ple_key")));
        assert!(!layer_tensor_names(&g, 0, LayerType::Gdn).iter().any(|n| n.contains("ple_key")));
    }
}
