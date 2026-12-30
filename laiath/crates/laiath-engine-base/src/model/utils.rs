// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Shared forward-pass helper functions.
//
// Extracted from forward.rs to eliminate duplication.

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::DeviceView;

/// Save f32 slice as a .npy file (NumPy format, C-order). Used only
/// from sycl-gated debug-dump call sites in mtp.rs / forward.rs.
#[cfg(feature = "sycl")]
pub(crate) fn save_npy(path: &std::path::Path, data: &[f32], shape: &[usize]) {
    use std::io::Write;
    // Build header
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", "))
    };
    let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {}, }}", shape_str);
    // Pad header to 64-byte alignment (magic(6) + version(2) + header_len(2) + header + \n)
    let prefix_len = 10; // magic(6) + major(1) + minor(1) + header_len(2)
    let total = prefix_len + header.len() + 1; // +1 for trailing \n
    let padding = (64 - (total % 64)) % 64;
    let header_len = header.len() + padding + 1; // includes padding spaces + \n

    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(b"\x93NUMPY").unwrap(); // magic
    f.write_all(&[1u8, 0u8]).unwrap(); // version 1.0
    f.write_all(&(header_len as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    for _ in 0..padding { f.write_all(b" ").unwrap(); }
    f.write_all(b"\n").unwrap();
    // Data: f32 little-endian
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes).unwrap();
}

/// Load an f32 .npy file (NumPy format, C-order, dtype=`<f4`) to a flat Vec<f32>.
/// Header parsing matches the writer in `save_npy` (versions 1 and 2);
/// strict on dtype but tolerant of arbitrary shape (caller checks element count).
/// Used by the per-layer input-injection diagnostic path in
/// `forward_gemma4_prefill` (LAIATH_GEMMA4_INJECT_INPUT_DIR).
#[cfg(feature = "sycl")]
pub(crate) fn load_npy_f32(path: &std::path::Path) -> Result<Vec<f32>, anyhow::Error> {
    let data = std::fs::read(path)
        .map_err(|e| anyhow::anyhow!("load_npy_f32: read {path:?}: {e}"))?;
    if data.len() < 10 || &data[..6] != b"\x93NUMPY" {
        return Err(anyhow::anyhow!("load_npy_f32: bad magic in {path:?}"));
    }
    let major = data[6];
    let (header_len, header_off) = if major == 1 {
        (u16::from_le_bytes([data[8], data[9]]) as usize, 10usize)
    } else {
        (u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize, 12usize)
    };
    let header = std::str::from_utf8(&data[header_off..header_off + header_len])
        .map_err(|e| anyhow::anyhow!("load_npy_f32: header utf8 in {path:?}: {e}"))?;
    if !header.contains("'<f4'") && !header.contains("'<f4'") {
        return Err(anyhow::anyhow!(
            "load_npy_f32: {path:?} not <f4 (header={header:?})"
        ));
    }
    let body_off = header_off + header_len;
    let body = &data[body_off..];
    if body.len() % 4 != 0 {
        return Err(anyhow::anyhow!("load_npy_f32: {path:?} body not 4-aligned"));
    }
    Ok(body.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// CPU-side embedding lookup: dequant `len(input_ids)` rows from a packed
/// `token_embd.weight` tensor (Qwen3.5: Q8_0; Qwen3.6: Q4_K). Returns a flat
/// `[len(input_ids) * hidden_size]` Vec<f32> in row-major (token-major) order,
/// suitable for `buf.hidden.copy_from_host(&out)`.
///
/// Supports Q4_0 (dtype=2), Q8_0 (dtype=8), Q4_K (dtype=12), Q6_K (dtype=14) and IQ4_XS (dtype=23, host
/// dequant through `laiath_model::dequant_ref`).
#[cfg(feature = "sycl")]
pub fn embed_lookup(
    embd_data: &[u8],
    embd_dtype: u32,
    input_ids: &[u32],
    hidden_size: usize,
) -> Result<Vec<f32>, anyhow::Error> {
    // Multi-row prompts: the same per-row reference dequant, rows split over threads (bit-identical).
    if input_ids.len() < 64 {
        return embed_lookup_rot(embd_data, embd_dtype, input_ids, hidden_size, None);
    }
    let mut out = vec![0.0f32; input_ids.len() * hidden_size];
    let nth = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let per = input_ids.len().div_ceil(nth);
    let res: Vec<Result<(), anyhow::Error>> = std::thread::scope(|sc| {
        let hs: Vec<_> = out.chunks_mut(per * hidden_size).zip(input_ids.chunks(per)).map(|(o, ids)| {
            sc.spawn(move || -> Result<(), anyhow::Error> {
                let v = embed_lookup_rot(embd_data, embd_dtype, ids, hidden_size, None)?;
                o.copy_from_slice(&v);
                Ok(())
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|p| {
            // Keep the panic payload: the bare "thread panicked" text hid the cause.
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "<non-string panic payload>".to_string());
            Err(anyhow::anyhow!("embed_lookup thread panicked: {msg}"))
        })).collect()
    });
    for r in res { r?; }
    Ok(out)
}

/// `embed_lookup` plus the Hadamard inverse rotation on each gathered row.
/// `inverse_signs` = `ModelConfig::embed_inverse_signs()` (`Some` only when `token_embd` is
/// in the spec's inverse set); applied as `h = s * (H z)` (WHT first, then sign) on the
/// dtype-143 arm. `None` = plain lookup (every model without `prism.hadamard.*`).
#[cfg(feature = "sycl")]
pub fn embed_lookup_rot(
    embd_data: &[u8],
    embd_dtype: u32,
    input_ids: &[u32],
    hidden_size: usize,
    inverse_signs: Option<&[f32]>,
) -> Result<Vec<f32>, anyhow::Error> {
    let (block_elems, block_bytes): (usize, usize) = match embd_dtype {
        2 => (32, 18),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        20 | 23 => laiath_model::dequant_ref::block_shape(embd_dtype).expect("IQ4_NL/IQ4_XS block shape"),
        143 => (128, 28),
        _ => return Err(anyhow::anyhow!(
            "embed_lookup: unsupported token_embd dtype {embd_dtype} (only Q4_0=2, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, IQ4_XS=23, PTQ1_0=143 implemented)"
        )),
    };
    let blocks_per_row = hidden_size / block_elems;
    let bytes_per_row = blocks_per_row * block_bytes;
    // An id past the table is a caller bug (T03 vconc: a Qwen-VL image id reached the
    // Inkling-2 table); name it instead of a slice-range panic.
    let table_rows = if bytes_per_row == 0 { 0 } else { embd_data.len() / bytes_per_row };
    if let Some((pos, &id)) = input_ids.iter().enumerate().find(|&(_, &id)| id as usize >= table_rows) {
        return Err(anyhow::anyhow!(
            "embed_lookup: token id {id} at position {pos} is out of range for token_embd with {table_rows} rows"
        ));
    }

    // Row-independent, so rows are split across threads (a 4096-row chunk takes
    // ~8-15 ms single-threaded, on the GPU-idle critical path before the first
    // kernel). Each row is computed exactly as before: the result is bit-identical.
    if embd_dtype == 20 || embd_dtype == 23 {
        static TIER_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !TIER_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[laiath] KERNEL-TIER op=embed dtype={} tier=fallback", if embd_dtype == 20 { "IQ4_NL" } else { "IQ4_XS" });
        }
    }
    let embed_rows = |ids: &[u32], dst: &mut [f32]| -> Result<(), anyhow::Error> {
        if embd_dtype == 20 || embd_dtype == 23 {
            for (t, &id) in ids.iter().enumerate() {
                let row_offset = (id as usize) * bytes_per_row;
                let row_bytes = &embd_data[row_offset..row_offset + bytes_per_row];
                laiath_model::dequant_ref::dequant_row(embd_dtype, row_bytes, &mut dst[t * hidden_size..(t + 1) * hidden_size])
                    .map_err(|e| anyhow::anyhow!(e))?;
            }
            return Ok(());
        }
        let mut row_f64 = vec![0.0_f64; hidden_size];
        for (t, &id) in ids.iter().enumerate() {
            let row_offset = (id as usize) * bytes_per_row;
            let row_bytes = &embd_data[row_offset..row_offset + bytes_per_row];
            if embd_dtype == 143 {
                let base = t * hidden_size;
                super::ptq1_0::dequant_row(row_bytes, &mut dst[base..base + hidden_size]);
                if let Some(signs) = inverse_signs {
                    super::hadamard::rotate_cpu(&mut dst[base..base + hidden_size], signs, true);
                }
                continue;
            }
            for b in 0..blocks_per_row {
                let block = &row_bytes[b * block_bytes..(b + 1) * block_bytes];
                let blk = &mut row_f64[b * block_elems..(b + 1) * block_elems];
                match embd_dtype {
                    2  => laiath_model::reference::dequant::dequantize_q4_0(block, blk),
                    8  => laiath_model::reference::dequant::dequantize_q8_0(block, blk),
                    12 => laiath_model::reference::dequant::dequantize_q4_k(block, blk),
                    13 => laiath_model::reference::dequant::dequantize_q5_k(block, blk),
                    14 => laiath_model::reference::dequant::dequantize_q6_k(block, blk),
                    _ => unreachable!(),
                }
            }
            let base = t * hidden_size;
            for d in 0..hidden_size {
                dst[base + d] = row_f64[d] as f32;
            }
        }
        Ok(())
    };

    let n_rows = input_ids.len();
    let mut out = vec![0.0f32; n_rows * hidden_size];
    const MIN_ROWS_PER_THREAD: usize = 64;
    const MAX_THREADS: usize = 16;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MAX_THREADS)
        .min(n_rows / MIN_ROWS_PER_THREAD)
        .max(1);
    if n_threads == 1 {
        embed_rows(input_ids, &mut out)?;
    } else {
        let rows_per = n_rows.div_ceil(n_threads);
        let res: Vec<Result<(), anyhow::Error>> = std::thread::scope(|s| {
            let handles: Vec<_> = input_ids
                .chunks(rows_per)
                .zip(out.chunks_mut(rows_per * hidden_size))
                .map(|(ids, dst)| {
                    let embed_rows = &embed_rows;
                    s.spawn(move || embed_rows(ids, dst))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("embed_lookup worker panicked")).collect()
        });
        for r in res { r?; }
    }
    Ok(out)
}

/// Dtype-aware matvec dispatcher. Looks up the right kernel from the
/// `super::kernels::QUANT_KERNELS` table. Adding a new quant format is one
/// entry in that table -- no changes here.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    (super::kernels::lookup_quant(dtype).matvec)(packed, soa, input, output, nrows, ncols)
}

/// KD-5: IQ4_XS (dtype 23) oneDNN arm threshold, the measured crossover (kd/KD-5-design.md s10:
/// the arm wins at m >= 16 on every shape). IQ4_NL / IQ3_S (20 / 21) keep 64.
#[allow(dead_code)]
pub(crate) const IQ4_XS_ARM_MIN_M: i32 = 16;
/// Arm threshold of dtypes 20 / 21 (same value as `ROUND9_BF16_BT_MIN_M`, which is sycl-gated).
#[allow(dead_code)]
const IQ_ARM_DEFAULT_MIN_M: i32 = 64;

/// True when the IQ dtype (20 / 21 / 23) at batch `m` takes the oneDNN bf16 GEMM arm.
#[allow(dead_code)]
#[inline]
pub(crate) fn iq_arm_route(dtype: u32, m: i32) -> bool {
    match dtype {
        23 => m >= IQ4_XS_ARM_MIN_M,
        18 | 20 | 21 => m >= IQ_ARM_DEFAULT_MIN_M,
        _ => false,
    }
}

/// Fixed row grain of the qwen4exp IQ projection GEMMs (C-GRAIN, plan §18.19, §18.21). A numerics
/// constant, not a tunable: it must equal `KD16_GRAIN` in
/// `laiath-kernels/tests/gpu_iq4_xs_gemm_test.rs`, the grain U-K1 proves bit-invariant. 512 and
/// 1024 are not bit-invariant on all shapes (KD-16 §10).
#[allow(dead_code)]
pub(crate) const IQ_GEMM_GRAIN: i32 = 256;

/// True when the Q6_K (14) / Q8_0 (8) grain arm is taken: `grain > 0` and m > 1 (C-GRAIN-ALL,
/// plan §18.22). Pure; no env read.
#[allow(dead_code)]
#[inline]
pub(crate) fn kq_grain_arm(dtype: u32, m: i32, grain: i32) -> bool {
    grain > 0 && matches!(dtype, 14 | 8) && m > 1
}

/// Grain passed by the sites of `arch`: `IQ_GEMM_GRAIN` for qwen4exp, 0 (today's routing)
/// otherwise. The grain now covers every qwen4exp GEMM dtype (IQ, Q6_K, Q8_0); name kept.
#[allow(dead_code)]
#[inline]
pub(crate) fn iq_grain_for(arch: super::config::ModelArch) -> i32 {
    if arch == super::config::ModelArch::Qwen4Exp { IQ_GEMM_GRAIN } else { 0 }
}

/// True when the BF16 GEMM takes the fixed `grain` (qwen4exp only): dtype 30, m > 1, grain > 0.
#[allow(dead_code)]
#[inline]
pub(crate) fn bf16_grain_arm(dtype: u32, m: i32, grain: i32) -> bool {
    grain > 0 && dtype == 30 && m > 1
}

/// True when the IQ arm is taken: with `grain > 0` every IQ dtype (20 / 21 / 23) at m > 1,
/// otherwise the `iq_arm_route` threshold.
#[allow(dead_code)]
#[inline]
pub(crate) fn iq_arm_take(dtype: u32, m: i32, grain: i32) -> bool {
    if grain > 0 { matches!(dtype, 18 | 20 | 21 | 23) && m > 1 } else { iq_arm_route(dtype, m) }
}

/// Tier of an IQ per-token loop that ran at `m` (plan §8.8, DA-29): `None` when the arm was not
/// eligible (loop is legitimate), `capped` for the documented bf16 staging cap (rc -4, > 256 MiB),
/// else `fallback`.
#[allow(dead_code)]
pub(crate) fn iq_loop_tier(dtype: u32, m: i32, rc: i32, nrows: i32, ncols: i32, grain: i32) -> Option<&'static str> {
    if !iq_arm_take(dtype, m, grain) { return None; }
    if rc == -4 && (nrows as i64) * (ncols as i64) * 2 > (256i64 << 20) {
        Some("capped")
    } else {
        Some("fallback")
    }
}

#[cfg(test)]
thread_local! {
    /// WP-S1q30a: arm of the last quant / bf16 gemm call (`fast:<arm>` = a fast arm returned rc 0, `fallback:<arm>` = a
    /// loop). Set on every call at the sites that print the `KERNEL-TIER` echo; read by the test leaf hooks.
    static LAST_ARM: std::cell::Cell<&'static str> = const { std::cell::Cell::new("none") };
}

/// Test-only: record the arm of this call.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn arm_tag(a: &'static str) {
    LAST_ARM.with(|c| c.set(a));
}

/// Test-only: the last arm tag; resets it to `none`.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn arm_take() -> &'static str {
    LAST_ARM.with(|c| c.replace("none"))
}

/// Print `KERNEL-TIER op=gemm dtype=<name> tier=<t> reason=rc<rc> m= shape=` once per (dtype, t)
/// at an IQ per-token loop site with m > 1.
#[cfg(feature = "sycl")]
fn iq_loop_echo(dtype: u32, m: i32, rc: i32, nrows: i32, ncols: i32, grain: i32) {
    if m <= 1 { return; }
    let Some(t) = iq_loop_tier(dtype, m, rc, nrows, ncols, grain) else { return };
    use std::sync::atomic::{AtomicBool, Ordering};
    // slots 0..4 fallback, 4..8 capped; IQ3_XXS (18) has its own slot 3
    static T: [AtomicBool; 8] = [
        AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false),
        AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];
    let slot = match dtype { 20 => 0, 21 => 1, 18 => 3, _ => 2 } + if t == "capped" { 4 } else { 0 };
    if !T[slot].swap(true, Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=gemm dtype={} tier={} reason=rc{} m={} shape={}x{}",
            super::kernels::lookup_quant(dtype).name, t, rc, m, nrows, ncols);
    }
}

#[cfg(test)]
mod tests {
    use super::{bf16_grain_arm, iq_arm_route, iq_arm_take, iq_grain_for, iq_loop_tier, kq_grain_arm, IQ_GEMM_GRAIN};
    use crate::model::config::ModelArch;
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn iq_loop_tier_table() {
        let g = IQ_GEMM_GRAIN;
        let f = Some("fallback");
        for (d, m, rc, gr, nr, nc, want) in [
            (23u32, 1i32, 0i32, g, 12288i32, 2560i32, None), (23, 15, 0, g, 12288, 2560, f),
            (23, 16, 0, g, 12288, 2560, f), (21, 1, 0, g, 12288, 2560, None),
            (21, 63, 0, g, 12288, 2560, f), (23, 15, 0, 0, 12288, 2560, None),
            (21, 63, 0, 0, 12288, 2560, None), (23, 16, 0, 0, 12288, 2560, f),
            (21, 64, -4, g, 6144, 2560, f), (23, 2048, -4, g, 248320, 2560, Some("capped")),
            (42, 2048, 0, g, 12288, 2560, None),
        ] {
            assert_eq!(iq_loop_tier(d, m, rc, nr, nc, gr), want, "d={d} m={m} rc={rc} g={gr} {nr}x{nc}");
        }
    }

    /// T03 vconc regression: an id past the table returns an error naming it (single
    /// and multi-thread paths), never a slice-range panic; in-range ids still embed.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn embed_lookup_out_of_table_id_is_error() {
        // Q8_0, hidden 32: one 34-byte block per row, 4 rows (scale 0 -> zeros).
        let table = vec![0u8; 4 * 34];
        assert!(super::embed_lookup(&table, 8, &[0, 3], 32).is_ok());
        let e = super::embed_lookup(&table, 8, &[1, 4], 32).unwrap_err().to_string();
        assert!(e.contains("token id 4") && e.contains("4 rows"), "{e}");
        let mut ids = vec![0u32; 200];
        ids[150] = 248_056;
        let e = super::embed_lookup(&table, 8, &ids, 32).unwrap_err().to_string();
        assert!(e.contains("token id 248056"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn bf16_grain_route_qwen4exp_only() {
        for (d, m, g, want) in [
            (30u32, 1i32, 256i32, false), (30, 2, 256, true), (30, 8, 256, true),
            (30, 9, 256, true), (30, 2048, 256, true), (30, 2048, 0, false),
            (23, 2048, 256, false), (0, 2048, 256, false),
        ] {
            assert_eq!(bf16_grain_arm(d, m, g), want, "d={d} m={m} g={g}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn kq_grain_route_qwen4exp_only() {
        for (d, m, g, want) in [
            (14u32, 1i32, 256i32, false), (14, 2, 256, true), (14, 63, 256, true),
            (14, 64, 256, true), (14, 2048, 256, true), (8, 2, 256, true),
            (12, 2048, 256, false), (23, 2048, 256, false), (30, 2048, 256, false),
            (14, 2048, 0, false), (8, 2048, 0, false),
        ] {
            assert_eq!(kq_grain_arm(d, m, g), want, "d={d} m={m} g={g}");
        }
        assert_eq!(iq_grain_for(ModelArch::Qwen4Exp), 256);
        assert_eq!(iq_grain_for(ModelArch::Other), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn iq_grain_route_qwen4exp_only() {
        assert_eq!(iq_grain_for(ModelArch::Qwen4Exp), IQ_GEMM_GRAIN);
        assert_eq!(iq_grain_for(ModelArch::Qwen35Moe), 0);
        assert_eq!(iq_grain_for(ModelArch::Other), 0);
        let g = IQ_GEMM_GRAIN;
        for (d, m, gr, want) in [
            (23u32, 1i32, g, false), (23, 2, g, true), (23, 15, g, true), (21, 2, g, true),
            (21, 63, g, true), (20, 2048, g, true), (30, 2048, g, false), (42, 2048, g, false),
            (0, 2048, g, false), (23, 2, 0, false), (23, 15, 0, false), (23, 16, 0, true),
            (21, 63, 0, false), (21, 64, 0, true),
        ] {
            assert_eq!(iq_arm_take(d, m, gr), want, "d={d} m={m} g={gr}");
        }
        assert_eq!(IQ_GEMM_GRAIN, 256);
        assert_eq!(2048 % IQ_GEMM_GRAIN, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn iq4xs_arm_threshold_16() {
        assert!(iq_arm_route(23, 16) && !iq_arm_route(23, 15));
        for d in [20u32, 21] {
            assert!(iq_arm_route(d, 64) && !iq_arm_route(d, 63));
        }
    }
}

/// Minimum M (seq_len) for Q4_0 SOA DPAS GEMM dispatch. Below this threshold
/// the per-token GEMV loop is faster (GEMM launch + tiling overhead dominates
/// at small M). Empirical ULT at (M, K, N)=(32, 2048, 8192) showed ~3x
/// speedup, so 16 is a conservative threshold; decode (M=1) always falls back.
#[cfg(feature = "sycl")]
pub(crate) const QUANT_MATVEC_BATCHED_THRESHOLD: i32 = 16;

/// PTQ1_0 (dtype 143) batched matvec: `m > 64 && !row_invariant_multi_m()` runs
/// the K2 GEMM `laiath_esimd_gemm_ptq1_0`; `m <= 64` runs the multi-row K1m
/// `laiath_esimd_dequant_matvec_ptq1_0_m` (rows bit-identical to K1); m > 64 under
/// RI, a K2 rc != 0 at m > 64, or a K1m rc != 0 runs the per-token K1 loop. FIRING line only in the `rc == 0` branch (after the call),
/// once per (m,n,k) under `LAIATH_DBG_DISPATCH`; a non-zero rc prints the fixed
/// fallback line once per (rc,m,n,k) with no env flag (C-K2, DA-20).
#[cfg(feature = "sycl")]
std::thread_local! {
    static PTQ1_0_REUSE_X: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with the PTQ1_0 K2 "same input as the previous K2 call" hint set (flag bit0 of
/// `laiath_esimd_gemm_ptq1_0_ex`): the caller asserts the input buffer was not written since
/// the previous PTQ1_0 GEMM, which read it at the same m/k (gate->up, qkv->z prefill pairs).
/// The LGRF entry still re-stages unless it can prove its bf16 X stage is intact, and the
/// output is bitwise identical either way. Only the m > 64 non-RI K2 arm reads the hint.
#[cfg(feature = "sycl")]
pub(crate) fn with_ptq1_0_x_reuse<R>(f: impl FnOnce() -> R) -> R {
    PTQ1_0_REUSE_X.with(|c| c.set(true));
    let r = f();
    PTQ1_0_REUSE_X.with(|c| c.set(false));
    r
}

// 12-10 S1 item C: a prefill producer kernel (fused norm+rotate, fused swiglu+rotate) wrote
// the bf16 X stage of its output into the pgq arena and seeded the LGRF X-stage record. The
// seed is one-shot: the NEXT ptq1_0_matvec_batched call takes it (whatever its arm) and
// passes flag bit0 only when it reads that same (input, m, k); every writer of the producer
// output buffer clears it ([`clear_ptq1_0_seeded`]). The LGRF entry checks only
// (input, M, K, queue, arena generation), never the buffer contents: a missed clear after a
// non-arena write of the producer output, with the generation unchanged, would reuse a stale
// stage. Every such writer must call [`clear_ptq1_0_seeded`].
#[cfg(feature = "sycl")]
std::thread_local! {
    static PTQ1_0_SEEDED: std::cell::Cell<Option<(usize, i32, i32)>> = const { std::cell::Cell::new(None) };
}

/// Drop any pending item C seed (call whenever the seeded producer output is rewritten).
#[cfg(feature = "sycl")]
pub(crate) fn clear_ptq1_0_seeded() {
    PTQ1_0_SEEDED.with(|c| c.set(None));
}

/// 12-10 S1 item C: a pgq-arena bf16 stage block for a producer whose output `input`
/// (`m x k` f32) is the next PTQ1_0 GEMM's X (`m x n x k`), when that GEMM takes the
/// prefill LGRF arm (m > 64, RI off, LGRF fused/short-K shape) and `LAIATH_FUSED_STAGE_X`
/// is not `0`. Returns `(stage, generation)`; after the producer kernel returns 0 the caller
/// passes both to [`seed_ptq1_0_stage`]. `None` = no fold (the GEMM stages X itself).
#[cfg(feature = "sycl")]
pub(crate) fn ptq1_0_stage_block(input: *const f32, m: usize, n: usize, k: usize) -> Option<(*mut u16, u64)> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let en = *ENABLED.get_or_init(|| std::env::var("LAIATH_FUSED_STAGE_X").map(|v| v != "0").unwrap_or(true));
    if !en || m <= 64 || row_invariant_multi_m() || (input as usize) % 16 != 0 {
        return None;
    }
    let (mi, ni, ki) = (i32::try_from(m).ok()?, i32::try_from(n).ok()?, i32::try_from(k).ok()?);
    if unsafe { laiath_kernels::onednn::laiath_esimd_gemm_ptq1_0_lgrf_shape(mi, ni, ki) } != 1 {
        return None;
    }
    // Same request size as the LGRF entry's own stage (M*K*2 + 64).
    let xb = unsafe { laiath_kernels::onednn::laiath_pgq_staging_scratch(m * k * 2 + 64) };
    if xb.is_null() || (xb as usize) % 64 != 0 {
        return None;
    }
    let arena_gen = unsafe { laiath_kernels::onednn::laiath_pgq_staging_generation() };
    Some((xb as *mut u16, arena_gen))
}

/// Seed the LGRF X-stage record and the one-shot hint after the producer wrote `stage`.
#[cfg(feature = "sycl")]
pub(crate) fn seed_ptq1_0_stage(input: *const f32, m: usize, k: usize, stage: *mut u16, arena_gen: u64) {
    unsafe {
        laiath_kernels::onednn::laiath_esimd_gemm_ptq1_0_seed_x(input, m as i32, k as i32, stage as *mut u8, arena_gen)
    };
    PTQ1_0_SEEDED.with(|c| c.set(Some((input as usize, m as i32, k as i32))));
}

#[cfg(feature = "sycl")]
unsafe fn ptq1_0_matvec_batched(
    packed: *const u8,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    // Item C seed is one-shot: consumed by this call whatever arm runs.
    let seeded = PTQ1_0_SEEDED.with(|c| c.take());
    if m > 64 && !row_invariant_multi_m() {
        static FIRED: std::sync::Mutex<Option<std::collections::HashSet<(i32, i32, i32)>>> =
            std::sync::Mutex::new(None);
        static FALLBACK: std::sync::Mutex<Option<std::collections::HashSet<(i32, i32, i32, i32)>>> =
            std::sync::Mutex::new(None);
        let reuse = PTQ1_0_REUSE_X.with(|c| c.get()) || seeded == Some((input as usize, m, ncols));
        let flags = if reuse { 1 } else { 0 };
        let rc = unsafe {
            laiath_kernels::onednn::laiath_esimd_gemm_ptq1_0_ex(packed, input, output, m, nrows, ncols, flags)
        };
        if rc == 0 {
            if laiath_diag::diag_env!("LAIATH_DBG_DISPATCH").is_ok() {
                let first = FIRED.lock().unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(Default::default).insert((m, nrows, ncols));
                if first {
                    eprintln!("[dispatch] ptq1_0 onednn FIRING m={m} n={nrows} k={ncols}");
                }
            }
            return 0;
        }
        let first = FALLBACK.lock().unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default).insert((rc, m, nrows, ncols));
        if first {
            eprintln!("[LAIATH] ptq1_0 onednn rc={rc} m={m} n={nrows} k={ncols} falling back to K1");
        }
    }
    // K1m (C-K143M, WP-S1qK1): one multi-row launch for m <= 64, every output row
    // bit-identical to K1 on that input row. m > 64 (RI, or after a K2 rc != 0) keeps
    // the K1 loop below (RT-36); a K1m rc != 0 echoes once per shape and runs the loop.
    if m <= 64 {
        static K1M_FIRED: std::sync::Mutex<Option<std::collections::HashSet<(i32, i32, i32)>>> =
            std::sync::Mutex::new(None);
        static K1M_FALLBACK: std::sync::Mutex<Option<std::collections::HashSet<(i32, i32, i32, i32)>>> =
            std::sync::Mutex::new(None);
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_ptq1_0_m(packed, input, output, m, nrows, ncols)
        };
        if rc == 0 {
            if laiath_diag::diag_env!("LAIATH_DBG_DISPATCH").is_ok() {
                let first = K1M_FIRED.lock().unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(Default::default).insert((m, nrows, ncols));
                if first {
                    eprintln!("[dispatch] ptq1_0 k1m FIRING m={m} n={nrows} k={ncols}");
                }
            }
            return 0;
        }
        let first = K1M_FALLBACK.lock().unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default).insert((rc, m, nrows, ncols));
        if first {
            eprintln!("[LAIATH] ptq1_0 k1m rc={rc} m={m} n={nrows} k={ncols} falling back to K1");
        }
    }
    let kernel = super::kernels::lookup_quant(143).matvec;
    crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_ptq1_0_k1", m as usize);
    for t in 0..m {
        let ip = unsafe { input.offset((t as isize) * (ncols as isize)) };
        let op = unsafe { output.offset((t as isize) * (nrows as isize)) };
        let rc = unsafe { kernel(packed, &None, ip, op, nrows, ncols) };
        if rc != 0 { return rc; }
    }
    0
}

/// Batched M-row matvec for prefill: replaces `for t in 0..M { quant_matvec(...) }`
/// with one kernel launch when a batched path exists. For Q4_0 SOA with
/// `M >= QUANT_MATVEC_BATCHED_THRESHOLD` and valid tile alignment
/// (nrows % 32 == 0), dispatches the DPAS GEMM kernel. Otherwise falls back
/// to the per-row GEMV loop (identical behavior to the pre-batching code).
///
/// Output layout matches the per-row loop: `output[t * nrows + n]`, i.e. row-
/// major `[M, nrows]`.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_batched(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    quant_matvec_batched_g(dtype, packed, soa, input, output, m, nrows, ncols, 0)
}

/// BF16 GEMM through `laiath_bf16w_gemm_f32io` at `grain`; echoes
/// `KERNEL-TIER op=gemm dtype=BF16 tier=fast grain=<grain>` once per grain value (m > 1 only).
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn bf16w_gemm_g(
    w: *const u16, x: *const f32, y: *mut f32,
    m: i32, nrows: i32, ncols: i32, grain: i32,
) -> i32 {
    let rc = laiath_kernels::bf16w::laiath_bf16w_gemm_f32io(w, x, y, m, nrows, ncols, grain);
    #[cfg(test)]
    if rc == 0 {
        arm_tag("fast:bf16");
    }
    if rc == 0 && m > 1 {
        static SEEN: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());
        let first = {
            let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if g.contains(&grain) { false } else { g.push(grain); true }
        };
        if first {
            eprintln!("[laiath] KERNEL-TIER op=gemm dtype=BF16 tier=fast grain={}", grain);
        }
    }
    rc
}

/// BF16 GEMM through the DPAS entry `laiath_bf16w_gemm_dpas_f32io` (qwen4exp only); echoes
/// `KERNEL-TIER op=gemm dtype=BF16 tier=fast core=dpas` once per process (m > 1 only).
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn bf16w_gemm_dpas(
    w: *const u16, x: *const f32, y: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    let rc = laiath_kernels::bf16w::laiath_bf16w_gemm_dpas_f32io(w, x, y, m, nrows, ncols);
    #[cfg(test)]
    if rc == 0 {
        arm_tag("fast:bf16_dpas");
    }
    if rc == 0 && m > 1 {
        static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !T.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[laiath] KERNEL-TIER op=gemm dtype=BF16 tier=fast core=dpas");
        }
    }
    rc
}

/// qwen4exp-only funnel over `quant_matvec_batched_g`: the BF16 grain arm (dtype 30, m > 1,
/// grain > 0) goes to the DPAS entry. Call it only where `grain` is `IQ_GEMM_GRAIN` in a qwen4exp
/// file or comes from `iq_grain_for(arch)`; with grain 0 it is `quant_matvec_batched_g` exactly.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_batched_gq(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    grain: i32,
) -> i32 {
    if bf16_grain_arm(dtype, m, grain) {
        return bf16w_gemm_dpas(packed as *const u16, input, output, m, nrows, ncols);
    }
    quant_matvec_batched_g(dtype, packed, soa, input, output, m, nrows, ncols, grain)
}

/// `quant_matvec_batched` with the IQ GEMM row `grain` (C-GRAIN): `grain > 0` sends every IQ
/// dtype at m > 1 to the oneDNN arm at that grain; 0 keeps the threshold routing.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_batched_g(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    grain: i32,
) -> i32 {
    if dtype == 143 {
        #[cfg(test)]
        arm_tag("fast:ptq1_0");
        return ptq1_0_matvec_batched(packed, input, output, m, nrows, ncols);
    }
    // Q4_0 SOA batched DPAS GEMM path.
    if dtype == 2 && m >= QUANT_MATVEC_BATCHED_THRESHOLD
        && (nrows % 32) == 0 && (ncols % 32) == 0
    {
        if let Some((scales, qs)) = soa {
            #[cfg(test)]
            arm_tag("fast:q4_0_dpas");
            return laiath_kernels::dequant_q4_0::laiath_esimd_dpas_gemm_q4_0_soa(
                scales.as_ptr(), qs.as_ptr(),
                input, output, m, nrows, ncols);
        }
    }
    // f32 (unquantized) batched matvec — used by Qwen3.6 GDN ssm_alpha/beta
    // where weights are stored as plain f32 and were previously calling
    // laiath_matvec_f32 per token. At prefill seq_len=2659, the per-token
    // loop was the dominant prefill cost for Q4_K_M/Q5_K_M (40% device time
    // per unitrace, ~5s/forward at 30 GDN layers × 2 projections × 2659 tok).
    if dtype == 0 && m > 1 {
        #[cfg(test)]
        arm_tag("fast:f32_batched");
        return laiath_kernels::elementwise_q4_0::laiath_matvec_f32_batched(
            packed as *const f32, input, output, m, nrows, ncols);
    }
    // qwen38 IQ4_NL / IQ3_S / IQ4_XS (plan.md s7 K3): bf16 dequant + oneDNN
    // GEMM at prefill M. rc -4 = bf16 staging over the 256 MiB cap (lm_head)
    // or a non-IQ shape: keep the per-token IQ matvec loop below.
    let mut arm_rc = 0i32;
    if iq_arm_take(dtype, m, grain) {
        let rc = laiath_kernels::dequant_iq::laiath_onednn_prefill_dense_iq_f32in(
            dtype as i32, packed, input, output, m, nrows, ncols, grain);
        if rc == 0 {
            #[cfg(test)]
            arm_tag("fast:iq_onednn");
            use std::sync::atomic::AtomicBool;
            // once per (dtype, grain class): slots 0..4 grain 0, 4..8 grain > 0; IQ3_XXS (18) has its own slot 3
            static T: [AtomicBool; 8] = [
                AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false),
                AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];
            let slot = match dtype { 20 => 0, 21 => 1, 18 => 3, _ => 2 } + if grain > 0 { 4 } else { 0 };
            if !T[slot].swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[laiath] KERNEL-TIER op=gemm dtype={} tier=fast grain={}",
                    super::kernels::lookup_quant(dtype).name, grain);
            }
            return 0;
        }
        if rc != -4 { return rc; }
        arm_rc = rc;
    }
    // qwen38 BF16 weights (plan.md s7 K4): m <= 8 ESIMD matvec, else RNE
    // staging + deterministic oneDNN bf16 GEMM. No per-token fallback.
    if dtype == 30 && m > 1 {
        return bf16w_gemm_g(
            packed as *const u16, input, output, m, nrows, ncols,
            if bf16_grain_arm(dtype, m, grain) { grain } else { 0 });
    }
    // qwen4exp Q2_0 (dtype 42) batched matvec; m = 1 keeps `q2_0_matvec_wrap` below.
    if dtype == 42 && m > 1 {
        #[cfg(test)]
        arm_tag("fast:q2_0");
        static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !T.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[laiath] KERNEL-TIER op=gemm dtype=Q2_0 tier=fast");
        }
        return laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_m(
            packed, input, output, m, nrows, ncols);
    }
    // Fallback: per-token GEMV loop (bit-identical to pre-batching code).
    #[cfg(test)]
    arm_tag("fallback:loop");
    iq_loop_echo(dtype, m, arm_rc, nrows, ncols, grain);
    crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_batched_matvec_pertoken", m as usize);
    for t in 0..m {
        let ip = input.offset((t as isize) * (ncols as isize));
        let op = output.offset((t as isize) * (nrows as isize));
        let rc = (super::kernels::lookup_quant(dtype).matvec)(
            packed, soa, ip, op, nrows, ncols);
        if rc != 0 { return rc; }
    }
    0
}

/// Round-9 — f32-weight matvec with optional bf16-weight oneDNN fast path.
/// When `weight_bf16` is `Some` AND m ≥ threshold, dispatches the
/// `laiath_onednn_matmul_bf16_bt_f32in` GEMM (bf16×bf16→f32, XMX on Xe2).
/// Otherwise falls back to `quant_matvec_batched` with the f32 weight.
///
/// Expected layout (matches `laiath_matvec_f32_batched`):
///   weight (f32 or bf16): `[nrows, ncols]` row-major (i.e. `[N, K]`).
///   input  f32: `[m, ncols]` row-major.
///   output f32: `[m, nrows]` row-major.
///
/// The oneDNN FFI internally stages f32 input → bf16 in a static device
/// scratch (16 MB default, grows on demand), so callers do NOT need to
/// pre-convert. The weight side is pre-converted once at weight-load time
/// (see `weights.rs` Round-9 Phase 9A/9B) — this halves DRAM-traffic for
/// the dominant prefill cost (router 80→40 MB, α/β 7.5→3.8 MB).
///
/// Threshold: `M >= ROUND9_BF16_BT_MIN_M` (default 64). Below that the
/// per-row GEMV / f32-batched matvec amortizes worse than the oneDNN
/// dispatch overhead. Toggleable via env: set the corresponding caller
/// gate (LAIATH_BF16_ROUTER=0, LAIATH_BF16_GDN_AB=0) to disable; this
/// helper itself does NOT gate — callers are expected to skip the
/// `weight_bf16` Option entirely when the gate is off.
#[cfg(feature = "sycl")]
pub(crate) const ROUND9_BF16_BT_MIN_M: i32 = 64;

/// Truthy rule of the Rust reader of `LAIATH_PREFILL_ONEDNN_DETERMINISTIC`: set, non-empty, not "0",
/// not "off". It gates skipping the f32-input oneDNN fallback, which stays opt-in (the bf16-input `_det`
/// GEMM uses `prefill_bf16_bt_det_value`, on by default). The C++ reader (`prefill_gemm_quant.cpp` `pgq_env_det`, the dense
/// prefill oneDNN primitives) differs on unset / empty since issue 301: deterministic by default,
/// off only for "0" / "off"; both readers agree on every explicit value.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn prefill_onednn_det_value(v: Option<&str>) -> bool {
    matches!(v, Some(s) if !s.is_empty() && s != "0" && s != "off")
}

/// Programmatic override of `LAIATH_PREFILL_ONEDNN_DETERMINISTIC` (multi-card only; never called on the
/// single-card path). Inert until `force_prefill_onednn_deterministic` runs.
#[cfg(feature = "sycl")]
static FORCE_DET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Forces the deterministic prefill oneDNN path on both the Rust readers and the C++ reader (C-DET).
#[cfg(feature = "sycl")]
pub fn force_prefill_onednn_deterministic() {
    FORCE_DET.store(true, std::sync::atomic::Ordering::SeqCst);
    // SAFETY: FFI call, no pointers involved.
    unsafe { laiath_kernels::onednn::laiath_set_prefill_onednn_deterministic(1) };
}

/// `LAIATH_PREFILL_ONEDNN_DETERMINISTIC`, read once.
#[cfg(feature = "sycl")]
pub(crate) fn prefill_onednn_deterministic() -> bool {
    if FORCE_DET.load(std::sync::atomic::Ordering::SeqCst) {
        return true;
    }
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        prefill_onednn_det_value(std::env::var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC").ok().as_deref())
    })
}

/// Rule of the bf16-input `_det` GEMM choice: the C++ reader's rule (deterministic unless the value is
/// "0" or "off"; unset and empty mean on), unlike `prefill_onednn_det_value`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn prefill_bf16_bt_det_value(v: Option<&str>) -> bool {
    !matches!(v, Some("0") | Some("off"))
}

/// Whether `onednn_bf16_bt_prefill` takes the deterministic primitive, read once.
#[cfg(feature = "sycl")]
pub(crate) fn prefill_bf16_bt_deterministic() -> bool {
    if FORCE_DET.load(std::sync::atomic::Ordering::SeqCst) {
        return true;
    }
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        prefill_bf16_bt_det_value(std::env::var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC").ok().as_deref())
    })
}

/// `c[m, n] = a[m, k] @ b[n, k]^T` (bf16 in, f32 out), the
/// `laiath_onednn_matmul_bf16_bt` contract. By default it dispatches the
/// `set_deterministic` batched sibling with batch=1 (same `[N, K]` weight
/// layout): the plain primitive varies run to run at prefill shapes (M=4096/2919,
/// K=2048, N=256 router, and M=127 video prompts, on Qwen3.6-35B-A3B).
/// `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=0` / `off` selects the plain primitive
/// (`prefill_bf16_bt_det_value`).
/// There is no deterministic `_f32in` variant: when the knob is `=1` callers skip
/// the f32-input oneDNN GEMM and use their f32 fallback; that skip stays opt-in.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn onednn_bf16_bt_prefill(
    a_bf16: *const u16, b_bf16: *const u16, c_f32: *mut f32, m: i32, k: i32, n: i32,
) -> i32 {
    if prefill_bf16_bt_deterministic() {
        unsafe { laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched_bt_det(a_bf16, b_bf16, c_f32, 1, m, k, n) }
    } else {
        unsafe { laiath_kernels::onednn::laiath_onednn_matmul_bf16_bt(a_bf16, b_bf16, c_f32, m, k, n) }
    }
}

#[cfg(test)]
mod prefill_det_env_tests {
    use super::prefill_onednn_det_value;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn det_env_truthy_rule_rust_reader() {
        // `prefill_onednn_det_value` only (the f32-input skip): unset / empty are off here, while the C++ reader
        // (pgq_env_det) and `prefill_bf16_bt_det_value` treat them as on (issue 301); explicit values agree.
        assert!(!prefill_onednn_det_value(None));
        assert!(!prefill_onednn_det_value(Some("")));
        assert!(!prefill_onednn_det_value(Some("0")));
        assert!(!prefill_onednn_det_value(Some("off")));
        assert!(prefill_onednn_det_value(Some("1")));
        assert!(prefill_onednn_det_value(Some("on")));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bf16_bt_det_default_on() {
        // The bf16-input `_det` GEMM follows the C++ reader (issue 301): on unless "0" / "off".
        assert!(super::prefill_bf16_bt_det_value(None));
        assert!(super::prefill_bf16_bt_det_value(Some("")));
        assert!(super::prefill_bf16_bt_det_value(Some("1")));
        assert!(!super::prefill_bf16_bt_det_value(Some("0")));
        assert!(!super::prefill_bf16_bt_det_value(Some("off")));
    }
}

#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_batched_with_bf16_weight(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    weight_bf16: Option<*const u16>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    quant_matvec_batched_with_bf16_weight_io(
        dtype, packed, soa, weight_bf16, None, input, output, m, nrows, ncols)
}

/// Round-17 — same as `quant_matvec_batched_with_bf16_weight` but with an
/// optional bf16-input fast-path. When BOTH `weight_bf16` AND `input_bf16`
/// are `Some` AND m ≥ threshold, dispatches `laiath_onednn_matmul_bf16_bt`
/// (true bf16-input, no internal staging — saves ~5 ms/call). Otherwise
/// behaves identically to the f32-input variant.
///
/// Lossless when `input_bf16` was populated from `input` via
/// `bf16_act::sync_to_bf16` after a `maybe_roundtrip` — bf16 contents are
/// the high-16 bits of the rounded f32 buffer, exactly what `_f32in`'s
/// internal `(f32_bits >> 16)` truncation produces.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_batched_with_bf16_weight_io(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    weight_bf16: Option<*const u16>,
    input_bf16: Option<*const u16>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    quant_matvec_batched_with_bf16_weight_io_g(
        dtype, packed, soa, weight_bf16, input_bf16, input, output, m, nrows, ncols, 0)
}

/// `quant_matvec_batched_with_bf16_weight_io` with the GEMM row `grain` on the final fallthrough.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_batched_with_bf16_weight_io_g(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    weight_bf16: Option<*const u16>,
    input_bf16: Option<*const u16>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    grain: i32,
) -> i32 {
    if let Some(b_bf16) = weight_bf16 {
        if m >= ROUND9_BF16_BT_MIN_M {
            if let Some(a_bf16) = input_bf16 {
                // Round-17: true bf16-input GEMM (no f32→bf16 staging).
                let rc = onednn_bf16_bt_prefill(a_bf16, b_bf16, output, m, ncols, nrows);
                if rc == 0 { return 0; }
                let next = if prefill_onednn_deterministic() { "f32" } else { "f32in" };
                eprintln!("[LAIATH] matmul_bf16_bt rc={rc} m={m} k={ncols} n={nrows}, falling through to {next}");
            }
            // Fallback: f32-input variant (stages f32→bf16 internally); it has
            // no deterministic form, so the deterministic mode skips it.
            if !prefill_onednn_deterministic() {
                let rc = laiath_kernels::onednn::laiath_onednn_matmul_bf16_bt_f32in(
                    input, b_bf16, output, m, ncols, nrows);
                if rc == 0 { return 0; }
                eprintln!("[LAIATH] matmul_bf16_bt_f32in rc={rc} m={m} k={ncols} n={nrows}, falling through to f32");
            }
        }
    }
    // Fallback: existing f32 dispatch.
    quant_matvec_batched_gq(dtype, packed, soa, input, output, m, nrows, ncols, grain)
}

// === int4-pure bf16 matvec helpers ===
// These are used by layers/{gdn, attention, moe}.rs and
// the int4 orchestration in forward.rs. Compiled out on default builds.

#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn has_bf16_matvec(dtype: u32) -> bool {
    super::kernels::lookup_quant(dtype).matvec_bf16.is_some()
}

/// Whether a bf16-input matvec (producing f32 output) is available for the
/// given dtype.
///
/// Returns true for:
/// - Q4_0 (dtype==2) when the legacy 2-view SOA tuple is populated, OR
/// - Any dtype whose `QUANT_KERNELS.matvec_bf16in_f32out` hook is `Some` AND
///   the corresponding `KQuantSoa` variant is populated (Q4_K / Q5_K / Q6_K /
///   Q8_0 when converted to SOA via `convert_layers_to_soa`).
///
/// Used by FA / LM-head dispatch sites to decide whether to route through
/// `quant_matvec_bf16in` (consumes bf16 scratch directly) or fall back to
/// `quant_matvec` (f32 path with implicit bf16→f32 conversion).
#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn has_bf16_matvec_input(
    dtype: u32,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
) -> bool {
    // Legacy Q4_0 path: 2-view tuple.
    if dtype == 2 && soa.is_some() {
        return true;
    }
    // KQuantSoa path: kernel hook + matching enum variant populated
    // (K-quants + Q8_0 via M1 kernel port).
    if kq_soa.is_some() && super::kernels::lookup_quant(dtype).matvec_bf16in_f32out.is_some() {
        return true;
    }
    false
}

/// Whether a bf16-in → bf16-out matvec via `KQuantSoa` is available for
/// the given dtype. Returns true when the dtype's `matvec_kquant_bf16io` hook
/// is `Some` AND the `KQuantSoa` variant is populated. Used by the FA
/// attn_output projection and the bf16 GDN decode path to decide whether to
/// route through the bf16io path (bf16 input → bf16 output, skipping the f32
/// intermediate + sync).
///
/// Covers Q4_K, Q5_K, Q6_K, Q8_0 via the `matvec_kquant_bf16io` hooks wired
/// in `kernels.rs`. Q4_0 uses the legacy `matvec_bf16` (2-view SOA tuple) and
/// is NOT covered by this function — check `has_bf16_matvec` for Q4_0.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn has_kquant_bf16io(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
) -> bool {
    if kq_soa.is_some() {
        if super::kernels::lookup_quant(dtype).matvec_kquant_bf16io.is_some() {
            return true;
        }
    }
    false
}

#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    let k = super::kernels::lookup_quant(dtype);
    (k.matvec_bf16.unwrap())(packed, soa, input, output, nrows, ncols)
}

/// bf16-input → f32-output matvec dispatcher. Routes on dtype:
/// - Q4_0 (2): legacy 2-view SOA direct path (preserves existing bit-exact behavior).
/// - K-quants + Q8_0: `matvec_bf16in_f32out` hook via `KQuantSoa`.
///
/// Returns -1 if no bf16in kernel / SOA is available for the given dtype.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16in(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    // Q4_0 legacy path — zero behavior change vs pre-KQuantSoa.
    if dtype == 2 {
        if let Some((scales, qs)) = soa {
            return laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                scales.as_ptr(), qs.as_ptr(), input, output, nrows, ncols);
        }
        return -1;
    }
    // KQuantSoa path — K-quants + Q8_0.
    let k = super::kernels::lookup_quant(dtype);
    if let Some(hook) = k.matvec_bf16in_f32out {
        return hook(packed, kq_soa, input, output, nrows, ncols);
    }
    -1
}

/// bf16-input, bf16-output matvec via `KQuantSoa`. Dispatches to the
/// `matvec_kquant_bf16io` hook in `QUANT_KERNELS`. Returns -1 if the dtype's
/// hook or `kq_soa` is missing — caller must check `has_kquant_bf16io` first.
///
/// Internal accumulation stays f32 for precision; the final result is
/// bf16-rounded on store (same semantics as `quant_matvec_bf16` for Q4_0).
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_kquant_bf16io(
    dtype: u32,
    packed: *const u8,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    let k = super::kernels::lookup_quant(dtype);
    if let Some(hook) = k.matvec_kquant_bf16io {
        return hook(packed, kq_soa, input, output, nrows, ncols);
    }
    -1
}

/// Multi-M Q4_0 SOA bf16-in → f32-out matvec. One kernel launch handles `m`
/// activation rows against the same weight (loaded once from DRAM). Per-
/// (row, m) math is bit-identical to M seq=1 `quant_matvec_bf16in` calls.
/// Returns -1 when dtype ≠ Q4_0 SOA or m outside [1, 32] (caller must fall back).
/// Input layout: [m, ncols] bf16. Output layout: [m, nrows] f32.
///
/// The underlying `_bf16in_m` kernel hard-caps at m<=15 (no DPAS variant for
/// Q4_0 here); m in (15, 32] is handled by an internal balanced split into
/// <=15-row sub-calls so the external `MAX_M_PER_DISPATCH` chunk cap
/// (`verify.rs`) can stay uniform at 32 across every dtype including Q4_0.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16in_m(
    dtype: u32,
    _packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if dtype != 2 || m < 1 || m > 32 { return -1; }
    if m > 15 {
        let half = m / 2;
        let row_bytes_in  = (ncols as usize) * std::mem::size_of::<u16>();
        let row_bytes_out = (nrows as usize) * std::mem::size_of::<f32>();
        let rc1 = unsafe { quant_matvec_bf16in_m(dtype, _packed, soa, input, output, nrows, ncols, half) };
        if rc1 != 0 { return rc1; }
        return unsafe {
            quant_matvec_bf16in_m(
                dtype, _packed, soa,
                (input as *const u8).add(half as usize * row_bytes_in) as *const u16,
                (output as *mut u8).add(half as usize * row_bytes_out) as *mut f32,
                nrows, ncols, m - half,
            )
        };
    }
    if let Some((scales, qs)) = soa {
        return laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(
            scales.as_ptr(), qs.as_ptr(), input, output, nrows, ncols, m);
    }
    -1
}

/// Multi-M Q4_0 SOA bf16-in → bf16-out matvec. See `quant_matvec_bf16in_m`
/// for semantics (m<=32, internal split for m>15). Output layout: [m, nrows] bf16.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16_m(
    dtype: u32,
    _packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if dtype != 2 || m < 1 || m > 32 { return -1; }
    if m > 15 {
        let half = m / 2;
        let row_bytes_in  = (ncols as usize) * std::mem::size_of::<u16>();
        let row_bytes_out = (nrows as usize) * std::mem::size_of::<u16>();
        let rc1 = unsafe { quant_matvec_bf16_m(dtype, _packed, soa, input, output, nrows, ncols, half) };
        if rc1 != 0 { return rc1; }
        return unsafe {
            quant_matvec_bf16_m(
                dtype, _packed, soa,
                (input as *const u8).add(half as usize * row_bytes_in) as *const u16,
                (output as *mut u8).add(half as usize * row_bytes_out) as *mut u16,
                nrows, ncols, m - half,
            )
        };
    }
    if let Some((scales, qs)) = soa {
        return laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(
            scales.as_ptr(), qs.as_ptr(), input, output, nrows, ncols, m);
    }
    -1
}

/// Multi-M bf16-in → f32-out matvec for K-quants + Q8_0 via `KQuantSoa`.
/// Dispatches to the dtype-specific `_bf16in_m` C FFI kernel. Returns -1 if
/// no multi-M kernel is available for the given dtype or if `kq_soa` is None.
/// Input layout: [m, ncols] bf16 row-major. Output layout: [m, nrows] f32.
/// `m` must be in [1, 32]; values outside that range return -1.
///
/// m in (16, 32]: the SOA `_bf16in_m` kernels (all dtypes) hard-cap at m<=15;
/// the DPAS `_m` kernels (Q8_0/Q6_K/Q4_K/Q5_K, see below) accept m up to 32.
/// So for m>16 on a DPAS-ineligible shape this function internally splits into
/// two <=16-row sub-calls rather than exposing that chunking to every call site —
/// `verify.rs`'s `MAX_M_PER_DISPATCH` chunk cap can then safely target 32 for
/// every dtype including Q4_K/Q5_K (SOA-only, m<=15 kernel limit).
/// `LAIATH_DPAS_GGEMV_M32` read once and cached (was re-read from the
/// environment on every multi-M matvec call, 25x/round in DFlash2's case).
#[cfg(feature = "sycl")]
#[inline]
fn dpas_ggemv_m32_enabled() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !row_invariant_multi_m()
        && *CACHE.get_or_init(|| std::env::var("LAIATH_DPAS_GGEMV_M32").ok().as_deref() != Some("0"))
}

thread_local! {
    static IN_G4_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Per-row dense matvec refusals inside a [`G4BatchScope`], process-wide.
static G4_BATCH_ROWLOOP_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// RAII scope of the Gemma 4 batched verify / draft entries. While live on a
/// thread, a dense matvec takes the m-grid launch or fails (never a per-row
/// loop) and the Gemma 4 MoE takes the grouped arm. `Drop` restores the
/// previous value.
pub struct G4BatchScope {
    prev: bool,
}

impl G4BatchScope {
    pub fn enter(active: bool) -> Self {
        let prev = IN_G4_BATCH.with(|c| c.replace(active));
        G4BatchScope { prev }
    }
}

impl Drop for G4BatchScope {
    fn drop(&mut self) {
        let prev = self.prev;
        IN_G4_BATCH.with(|c| c.set(prev));
    }
}

/// `true` while a [`G4BatchScope`] is live on this thread.
pub fn in_g4_batch_scope() -> bool {
    IN_G4_BATCH.with(|c| c.get())
}

thread_local! {
    static IN_G4_DENSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// RAII scope of the unbatched Gemma 4 decode step and solo verify. While live
/// on a thread (and outside a [`G4BatchScope`]), a Q8_0 dense matvec runs the
/// m-row verify GEMV (`laiath_q8_0_soa_f32in_m_verify_gemv`), the same kernel
/// the batched verify uses, so an AR decode row and a verify row are bit-equal.
/// Other dtypes and models are unaffected. `Drop` restores the previous value.
pub struct G4DenseScope {
    prev: bool,
}

impl G4DenseScope {
    pub fn enter() -> Self {
        let prev = IN_G4_DENSE.with(|c| c.replace(true));
        G4DenseScope { prev }
    }
}

impl Drop for G4DenseScope {
    fn drop(&mut self) {
        let prev = self.prev;
        IN_G4_DENSE.with(|c| c.set(prev));
    }
}

/// `true` while a [`G4DenseScope`] is live on this thread.
pub fn in_g4_dense_scope() -> bool {
    IN_G4_DENSE.with(|c| c.get())
}

/// The Gemma 4 dense Q8_0 routes take `laiath_q8_0_soa_f32in_m_verify_gemv`
/// (default). `LAIATH_G4_Q8_VERIFY_GEMV=0` is the rollback switch: the batched
/// routes go back to `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m` and the
/// unbatched ones to the per-token aosparity loop (bit-equal to each other).
#[cfg(feature = "sycl")]
fn g4_q8_verify_gemv_enabled() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| std::env::var("LAIATH_G4_Q8_VERIFY_GEMV").ok().as_deref() != Some("0"))
}

/// Number of dense matvec calls a [`G4BatchScope`] could not serve in one launch.
pub fn g4_batch_rowloop_hits() -> u64 {
    G4_BATCH_ROWLOOP_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where a dense matvec goes: `Mgrid(dtype)` = one m-grid launch, `Legacy` = the
/// unscoped body, `Refuse` = error inside a [`G4BatchScope`].
#[cfg(any(feature = "sycl", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route { Mgrid(u32), Legacy, Refuse }

/// Inside the scope only Q8_0 (dtype 8) is served, from the `KQuantSoa::Q8_0`
/// views or, with no K-quant views, the 2-view SOA tuple, for every m >= 1.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn mgrid_scope_route(
    dtype: u32,
    kq_variant: Option<KqKind>,
    has_soa_tuple: bool,
    m: i32,
    in_scope: bool,
) -> Route {
    if !in_scope { return Route::Legacy; }
    let has_views = match kq_variant {
        Some(k) => k == KqKind::Q8_0,
        None => has_soa_tuple,
    };
    if dtype == 8 && m >= 1 && has_views { Route::Mgrid(dtype) } else { Route::Refuse }
}

/// Why the batched Gemma 4 verify / draft cannot gather embedding rows from this target (`None` = it can): the rows
/// come from the device SOA view of a tied Q8_0 LM head.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn g4_embed_refusal(dtype: u32, has_output_weight: bool, has_soa: bool) -> Option<&'static str> {
    if dtype != 8 || has_output_weight {
        Some("the token embedding is not a tied Q8_0 tensor")
    } else if !has_soa {
        Some("the tied LM head has no SOA form (output_soa)")
    } else {
        None
    }
}

/// True when a layer's MoE experts can be served inside a [`G4BatchScope`]: the grouped kernels read resident
/// experts only, not the SSD slot pool.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn g4_batch_moe_served(is_resident: bool) -> bool {
    is_resident
}

/// One dense matvec of the batched Gemma 4 path, as `mgrid_scope_route` sees it.
#[cfg(any(feature = "sycl", test))]
pub(crate) struct G4Matvec {
    pub layer: usize,
    pub name: &'static str,
    pub dtype: u32,
    pub kq: Option<KqKind>,
    pub has_soa: bool,
}

/// The facts of a target that decide whether the batched Gemma 4 MTP path serves it.
#[cfg(any(feature = "sycl", test))]
pub(crate) struct G4TargetShape {
    pub output_dtype: u32,
    pub has_output_weight: bool,
    pub has_output_soa: bool,
    pub output_kq: Option<KqKind>,
    pub n_layers: usize,
    pub matvecs: Vec<G4Matvec>,
    /// One entry per resident layer: its MoE experts are resident.
    pub moe_resident: Vec<bool>,
}

/// Why the batched Gemma 4 MTP path cannot serve a target (`None` = it can), naming the first failed condition.
/// Built from the predicates the forward itself applies, so the pool gate and the runtime checks cannot drift.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn g4_mtp_target_refusal(t: &G4TargetShape) -> Option<String> {
    if let Some(why) = g4_embed_refusal(t.output_dtype, t.has_output_weight, t.has_output_soa) {
        return Some(why.to_string());
    }
    // The LM head call passes no 2-view tuple, only its K-quant view.
    if !matches!(mgrid_scope_route(t.output_dtype, t.output_kq, false, 1, true), Route::Mgrid(_)) {
        return Some(format!("the LM head has no Q8_0 m-grid view (dtype {})", t.output_dtype));
    }
    if t.moe_resident.len() < t.n_layers {
        return Some(format!("only {} of {} layers are resident", t.moe_resident.len(), t.n_layers));
    }
    if let Some(v) = t.matvecs.iter()
        .find(|v| !matches!(mgrid_scope_route(v.dtype, v.kq, v.has_soa, 1, true), Route::Mgrid(_)))
    {
        return Some(format!("layer {} {} is not a Q8_0 m-grid matvec (dtype {})", v.layer, v.name, v.dtype));
    }
    t.moe_resident.iter().position(|&r| !g4_batch_moe_served(r))
        .map(|il| format!("layer {il} MoE experts are not resident"))
}

/// [`g4_mtp_target_refusal`] of loaded weights (call after the SOA conversion).
#[cfg(feature = "sycl")]
pub(crate) fn g4_mtp_weights_refusal(weights: &super::weights::ModelWeights) -> Option<String> {
    let mut matvecs = Vec::new();
    for (layer, l) in weights.layers.iter().enumerate() {
        let mut push = |name, dtype, kq: &Option<super::weights::KQuantSoa>, has_soa| {
            matvecs.push(G4Matvec { layer, name, dtype, kq: kq_kind(kq), has_soa });
        };
        if let Some(fa) = l.fa.as_ref() {
            push("attn_q", fa.attn_q_dtype, &fa.attn_q_kq_soa, fa.attn_q_soa.is_some());
            push("attn_k", fa.attn_k_dtype, &fa.attn_k_kq_soa, fa.attn_k_soa.is_some());
            push("attn_v", fa.attn_v_dtype, &fa.attn_v_kq_soa, fa.attn_v_soa.is_some());
            push("attn_output", fa.attn_output_dtype, &fa.attn_output_kq_soa, fa.attn_output_soa.is_some());
        }
        if let Some(mlp) = l.dense_mlp.as_ref() {
            push("ffn_gate", mlp.gate_dtype, &mlp.gate_kq_soa, mlp.gate_soa.is_some());
            push("ffn_up", mlp.up_dtype, &mlp.up_kq_soa, mlp.up_soa.is_some());
            push("ffn_down", mlp.down_dtype, &mlp.down_kq_soa, mlp.down_soa.is_some());
        }
    }
    g4_mtp_target_refusal(&G4TargetShape {
        output_dtype: weights.output_dtype,
        has_output_weight: weights.gguf.tensor_map.contains_key("output.weight"),
        has_output_soa: weights.output_soa.is_some(),
        output_kq: kq_kind(&weights.output_kq_soa),
        n_layers: weights.n_layers,
        matvecs,
        moe_resident: weights.layers.iter().map(|l| l.moe.gate_up_exps_q4k_soa.is_some()).collect(),
    })
}

#[cfg(test)]
mod g4_mtp_pool_gate_tests {
    use super::{g4_mtp_target_refusal, G4Matvec, G4TargetShape, KqKind};

    /// The Q4_K_M target: tied Q8_0 embedding, Q8_0 dense weights, resident MoE.
    fn q4_k_m() -> G4TargetShape {
        let names = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
        G4TargetShape {
            output_dtype: 8,
            has_output_weight: false,
            has_output_soa: true,
            output_kq: Some(KqKind::Q8_0),
            n_layers: 30,
            matvecs: (0..30)
                .flat_map(|layer| {
                    names.map(|name| G4Matvec { layer, name, dtype: 8, kq: None, has_soa: true })
                })
                .collect(),
            moe_resident: vec![true; 30],
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn g4_mtp_pool_gate_table() {
        assert_eq!(g4_mtp_target_refusal(&q4_k_m()), None);
        let rows: [(&str, fn(&mut G4TargetShape), &str); 7] = [
            ("bf16 embedding", |t| t.output_dtype = 30, "tied Q8_0"),
            ("untied", |t| t.has_output_weight = true, "tied Q8_0"),
            ("no SOA", |t| t.has_output_soa = false, "output_soa"),
            ("no LM head view", |t| t.output_kq = None, "LM head"),
            ("Q4_K dense", |t| {
                t.matvecs[11].dtype = 12;
                t.matvecs[11].kq = Some(KqKind::Q4K);
            }, "layer 1 ffn_gate is not a Q8_0 m-grid matvec (dtype 12)"),
            ("streamed layers", |t| t.moe_resident.truncate(3), "3 of 30 layers"),
            ("SSD experts", |t| t.moe_resident[7] = false, "layer 7 MoE experts are not resident"),
        ];
        for (case, mutate, named) in rows {
            let mut t = q4_k_m();
            mutate(&mut t);
            let why = g4_mtp_target_refusal(&t).unwrap_or_else(|| panic!("{case}: a pool was allowed"));
            assert!(why.contains(named), "{case}: {why}");
        }
    }
}

thread_local! {
    static ROW_INVARIANT_MULTI_M: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True while a [`RowInvariantMultiM`] scope is live on this thread: the m>15
/// multi-M GEMVs skip the wide DPAS arm and take the balanced split into <=15-row
/// SOA calls, whose per-row math does not depend on m (the m<=15 numerics).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[inline]
pub(crate) fn row_invariant_multi_m() -> bool {
    ROW_INVARIANT_MULTI_M.with(|c| c.get())
}

/// Multi-M row bound inside a [`RowInvariantMultiM`] scope: none. The grid-split
/// SOA kernels (Q4_K/Q5_K/Q6_K `_bf16in_m` / `_bf16io_m`) and the decode-order
/// K/V m-row kernels serve any m in ONE launch (esimd_dequant_matvec.cpp,
/// FIX16-K dispatch 1). FIX16-K (C-RILIFT): was 128
/// (= the old kernel bound `LAIATH_SOA_M_GRID_MAX`, 8 sessions x 16 rows); the
/// only bound on m_total is now memory (RA-15). `i32::MAX`, never `usize::MAX`:
/// every caller casts `as i32` (RT-229), and `usize::MAX as i32` is -1.
pub(crate) const ROW_INVARIANT_MAX_M: usize = i32::MAX as usize;

/// Row cap of one multi-M GEMV dispatch at the call sites (`verify.rs`
/// `MAX_M_PER_DISPATCH`, FA/dense-FFN gates): 32 by default; inside a
/// [`RowInvariantMultiM`] scope [`ROW_INVARIANT_MAX_M`] (no bound), because
/// there the K-quant GEMVs take the single grid-split SOA launch for any m (S3
/// KD fused N x M verify: launch count constant in N and M, prd D15).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[inline]
pub(crate) fn multi_m_dispatch_cap() -> usize {
    if row_invariant_multi_m() { ROW_INVARIANT_MAX_M } else { 32 }
}

/// Scope guard for a verify whose rows must equal the seq=1 decode (DSpine verify,
/// greedy byte equality with AR): the wide m>15 DPAS fp16 GEMV arm changes every
/// row's logits with the row count. Restores the previous value on drop.
pub struct RowInvariantMultiM(bool);

impl RowInvariantMultiM {
    pub fn enter() -> Self {
        Self(ROW_INVARIANT_MULTI_M.with(|c| c.replace(true)))
    }
}

impl Drop for RowInvariantMultiM {
    fn drop(&mut self) {
        let prev = self.0;
        ROW_INVARIANT_MULTI_M.with(|c| c.set(prev));
    }
}

thread_local! {
    static QWEN4_SMALLM_PREFILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Default lower row bound of the Qwen4 small-m prefill oneDNN route (see [`Qwen4SmallmPrefill`]).
/// Measured on B70 (Qwen4-35B-A3B Q4_K_M): the per-row loop costs ~5.4 ms/row per chunk, the oneDNN
/// arms ~65-75 ms per chunk at m 91..260, so the crossover is near m = 9..10.
pub(crate) const QWEN4_SMALLM_ONEDNN_DEFAULT_MIN_M: usize = 10;

/// Parse `LAIATH_QWEN4_SMALLM_ONEDNN`: unset or empty -> the default min m; `0` -> off (`None`); `N` -> min m N
/// (values above 64 change nothing, the plain m > 64 gate already covers them); anything else -> the default.
pub(crate) fn qwen4_smallm_onednn_parse(v: Option<&str>) -> Option<usize> {
    match v.map(str::trim) {
        None | Some("") => Some(QWEN4_SMALLM_ONEDNN_DEFAULT_MIN_M),
        Some("0") => None,
        Some(s) => Some(s.parse::<usize>().ok().filter(|&n| n > 0).unwrap_or(QWEN4_SMALLM_ONEDNN_DEFAULT_MIN_M)),
    }
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn qwen4_smallm_onednn_min_m() -> Option<usize> {
    static CACHE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| qwen4_smallm_onednn_parse(std::env::var("LAIATH_QWEN4_SMALLM_ONEDNN").ok().as_deref()))
}

/// Pure gate: the m > 64 prefill GEMM arms also serve `m >= min_m` while a Qwen4 chunk-major prefill scope is
/// live (never inside a row-invariant scope).
pub(crate) fn prefill_onednn_rows_with(m: usize, scope: bool, row_invariant: bool, min_m: Option<usize>) -> bool {
    m > 64 || (scope && !row_invariant && min_m.is_some_and(|n| m >= n))
}

/// Row gate of the prefill oneDNN / bf16-staged GEMM arms (was `m > 64` at every site). Outside a
/// [`Qwen4SmallmPrefill`] scope this is exactly `m > 64`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[inline]
pub(crate) fn prefill_onednn_rows(m: usize) -> bool {
    m > 64 || prefill_onednn_rows_with(m, QWEN4_SMALLM_PREFILL.with(|c| c.get()), row_invariant_multi_m(), qwen4_smallm_onednn_min_m())
}

/// `i32` form of [`prefill_onednn_rows`] (negative m -> false).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[inline]
pub(crate) fn prefill_onednn_rows_i32(m: i32) -> bool {
    m > 0 && prefill_onednn_rows(m as usize)
}

/// Scope guard for one Qwen4 chunk-major prefill chunk (`prefill_qwen4moe_impl`): inside it the dense linears,
/// the shared expert and the FA glue take their m > 64 oneDNN arms from `LAIATH_QWEN4_SMALLM_ONEDNN` rows
/// (default 10) instead of the per-row matvec loop. The arms' result depends on m (bf16-staged GEMM, not
/// row-invariant), the same class every m > 64 prefill chunk already has; verify and decode never enter it.
/// `LAIATH_QWEN4_SMALLM_ONEDNN=0` turns it off. Restores the previous value on drop.
pub struct Qwen4SmallmPrefill(bool);

impl Qwen4SmallmPrefill {
    pub fn enter() -> Self {
        Self(QWEN4_SMALLM_PREFILL.with(|c| c.replace(true)))
    }
}

impl Drop for Qwen4SmallmPrefill {
    fn drop(&mut self) {
        let prev = self.0;
        QWEN4_SMALLM_PREFILL.with(|c| c.set(prev));
    }
}

thread_local! {
    static DECODE_ORDER_M: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// R2R batch-invariance fix: true while a [`DecodeOrderM`] scope
/// is live on this thread. Inside it every m-row op of the batched N-session AR
/// decode takes a launch whose row r is bit-equal to the seq=1 decode kernel on
/// row r (Q8_0 GEMVs, Q6_K LM head without the DPAS arm, FA K/V, router top-k,
/// MoE, SDP). Batch membership then cannot change a session's tokens.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[inline]
pub(crate) fn decode_order_m_active() -> bool {
    DECODE_ORDER_M.with(|c| c.get())
}

/// Scope guard of [`decode_order_m_active`]; restores the previous value on drop.
pub struct DecodeOrderM(bool);

impl DecodeOrderM {
    pub fn enter() -> Self {
        Self(DECODE_ORDER_M.with(|c| c.replace(true)))
    }
}

impl Drop for DecodeOrderM {
    fn drop(&mut self) {
        let prev = self.0;
        DECODE_ORDER_M.with(|c| c.set(prev));
    }
}

/// R2R: `LAIATH_BATCHED_DECODE_ORDER=0` turns the batched AR decode back to the
/// pre-fix (not batch-invariant) kernels, for perf A/B only. Read once.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn batched_decode_order_enabled() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| std::env::var("LAIATH_BATCHED_DECODE_ORDER").ok().as_deref() != Some("0"))
}

/// FIX11 (DA-24): true while the m-row FA K/V projection must take the 1-row
/// decode reduction order (`fa_forward_kv_only_batched` RI arm): inside a
/// RowInvariantMultiM verify or a [`DecodeOrderM`] batched AR decode.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[inline]
pub(crate) fn kv_decode_order_active() -> bool {
    row_invariant_multi_m() || decode_order_m_active()
}

/// K-quant SOA kind of a projection (`KQuantSoa` variant), the input of
/// [`fa_kv_decode_pair`].
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KqKind { Q4K, Q5K, Q6K, Q8_0 }

#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn kq_kind(kq: &Option<super::weights::KQuantSoa>) -> Option<KqKind> {
    use super::weights::KQuantSoa;
    match kq {
        Some(KQuantSoa::Q4K { .. }) => Some(KqKind::Q4K),
        Some(KQuantSoa::Q5K { .. }) => Some(KqKind::Q5K),
        Some(KQuantSoa::Q6K { .. }) => Some(KqKind::Q6K),
        Some(KQuantSoa::Q8_0 { .. }) => Some(KqKind::Q8_0),
        None => None,
    }
}

/// A (K, V) dtype pair served by a fused 1-row `_kv` decode kernel.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvPair { Q8_0Q8_0, Q4KQ4K, Q4KQ6K }

impl KvPair {
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    pub(crate) fn name(self) -> &'static str {
        match self { KvPair::Q8_0Q8_0 => "q8_0_q8_0", KvPair::Q4KQ4K => "q4_k_q4_k", KvPair::Q4KQ6K => "q4_k_q6_k" }
    }
}

/// FIX11 (DA-24): the fused 1-row K/V pair the seq=1 decode takes, or None when
/// decode runs the two 1-row SOA launches. Pure (no env read: the caller reads
/// `LAIATH_FA_KV_FUSED` into `fused_enabled`). Shared by the decode gate
/// (`fa_forward_kv_only_qwen`) and the RowInvariantMultiM m-row arm
/// (`fa_forward_kv_only_batched`), so verify picks the decode order of the very
/// pair decode used. Q8_0 needs the legacy `attn_k_soa`/`attn_v_soa` (RT-164).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn fa_kv_decode_pair(
    fused_enabled: bool, use_bf16in: bool,
    k_dtype: u32, v_dtype: u32,
    k_legacy_soa: bool, v_legacy_soa: bool,
    k_kq: Option<KqKind>, v_kq: Option<KqKind>,
    k_dim: usize, v_dim: usize,
) -> Option<KvPair> {
    const GGML_Q8_0: u32 = 8;
    if !fused_enabled || !use_bf16in || k_dim != v_dim { return None; }
    if k_dtype == GGML_Q8_0 && v_dtype == GGML_Q8_0 && k_legacy_soa && v_legacy_soa {
        return Some(KvPair::Q8_0Q8_0);
    }
    match (k_kq, v_kq) {
        (Some(KqKind::Q4K), Some(KqKind::Q4K)) => Some(KvPair::Q4KQ4K),
        (Some(KqKind::Q4K), Some(KqKind::Q6K)) => Some(KvPair::Q4KQ6K),
        _ => None,
    }
}

/// K/V route of `fa_forward_kv_only_batched` (FIX11, DA-24).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvRoute {
    /// Flag off: today's path (fused `_m`, 2-launch, DPAS, per-token loop).
    Legacy,
    /// ONE launch of the decode-order m-row form of the pair.
    DecodeOrderM(KvPair),
    /// Decode runs the 1-row SOA: the 2-launch m-row SOA `quant_matvec_bf16in_kq_m`.
    SoaM2Launch,
}

impl KvRoute {
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    pub(crate) fn arm_name(self) -> String {
        match self {
            KvRoute::Legacy => "legacy".to_string(),
            KvRoute::DecodeOrderM(p) => format!("decode_order_m_{}", p.name()),
            KvRoute::SoaM2Launch => "2launch_soa_m".to_string(),
        }
    }
}

/// Route never depends on `m` (C-LAUNCH: launch count constant in m; m=1
/// included, RT-161).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn kv_route(active: bool, pair: Option<KvPair>, _m: usize) -> KvRoute {
    if !active { return KvRoute::Legacy; }
    match pair { Some(p) => KvRoute::DecodeOrderM(p), None => KvRoute::SoaM2Launch }
}

/// rc -> Err of the RI arm: any nonzero rc is an error naming the arm (no
/// 2-launch retry after DecodeOrderM, no per-token loop; RT-160).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn kv_rc_result(route: KvRoute, rc: i32) -> Result<(), String> {
    if rc == 0 { return Ok(()); }
    Err(format!("FA K/V projection arm={} failed rc={rc} (RowInvariantMultiM: no fallback)", route.arm_name()))
}

/// Host wrapper of the FIX11 decode-order m-row `_kv` kernels: ONE launch for
/// K+V of `m` rows; row r bit-equal to the 1-row `_kv` kernel of `pair` on
/// row r. Returns -1 when the weights do not carry the pair's SOA.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quant_matvec_bf16in_kv_decode_order_m(
    pair: KvPair,
    k_soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    v_soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    k_kq: &Option<super::weights::KQuantSoa>,
    v_kq: &Option<super::weights::KQuantSoa>,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    use super::weights::KQuantSoa;
    use laiath_kernels::dequant as dq;
    match (pair, k_soa, v_soa, k_kq, v_kq) {
        (KvPair::Q8_0Q8_0, Some((ks, kv)), Some((vs, vv)), _, _) => unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
                ks.as_ptr(), kv.as_ptr(), vs.as_ptr(), vv.as_ptr(),
                input, k_out, v_out, nrows, ncols, m)
        },
        (KvPair::Q4KQ4K, _, _,
         Some(KQuantSoa::Q4K { d: k_d, dmin: k_dmin, scales: k_sc, qs: k_qs }),
         Some(KQuantSoa::Q4K { d: v_d, dmin: v_dmin, scales: v_sc, qs: v_qs })) => unsafe {
            dq::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
                k_d.as_ptr(), k_dmin.as_ptr(), k_sc.as_ptr(), k_qs.as_ptr(),
                v_d.as_ptr(), v_dmin.as_ptr(), v_sc.as_ptr(), v_qs.as_ptr(),
                input, k_out, v_out, nrows, ncols, m)
        },
        (KvPair::Q4KQ6K, _, _,
         Some(KQuantSoa::Q4K { d: k_d, dmin: k_dmin, scales: k_sc, qs: k_qs }),
         Some(KQuantSoa::Q6K { ql: v_ql, qh: v_qh, scales: v_sc, d: v_d })) => unsafe {
            dq::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
                k_d.as_ptr(), k_dmin.as_ptr(), k_sc.as_ptr(), k_qs.as_ptr(),
                v_ql.as_ptr(), v_qh.as_ptr(), v_sc.as_ptr(), v_d.as_ptr(),
                input, k_out, v_out, nrows, ncols, m)
        },
        _ => -1,
    }
}

/// `LAIATH_DPAS_GEMV_M` read once and cached (see `dpas_ggemv_m32_enabled`).
#[cfg(feature = "sycl")]
#[inline]
fn dpas_gemv_m_enabled() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| std::env::var("LAIATH_DPAS_GEMV_M").ok().as_deref() != Some("0"))
}

/// `LAIATH_Q4K_BMG_BATCHED_META` read once and cached (see `dpas_ggemv_m32_enabled`).
#[cfg(feature = "sycl")]
#[inline]
fn q4k_batched_meta_enabled() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| std::env::var("LAIATH_Q4K_BMG_BATCHED_META").ok().as_deref() != Some("0"))
}

/// Active GPU family, cached: the uncached lookup is an FFI + device-name
/// string query, too heavy for this per-GEMV hot path. Only read from kernel
/// dispatch, which always runs after `GpuDevice::init*`.
#[cfg(feature = "sycl")]
#[inline]
fn cached_gpu_family() -> laiath_kernels::gpu::GpuFamily {
    static CACHE: std::sync::OnceLock<laiath_kernels::gpu::GpuFamily> = std::sync::OnceLock::new();
    *CACHE.get_or_init(laiath_kernels::gpu::current_gpu_family)
}

/// Per-process registry of DecodeOrderM declines: (op, reason) pairs where a
/// batched AR decode op ran a legacy (not batch-invariant) kernel.
struct DeclineRegistry {
    seen: std::sync::Mutex<Vec<(String, String)>>,
    any: std::sync::atomic::AtomicBool,
}

impl DeclineRegistry {
    const fn new() -> Self {
        Self { seen: std::sync::Mutex::new(Vec::new()), any: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Record (op, reason); returns the log line on the first record of that pair.
    fn record(&self, op: &str, reason: &str) -> Option<String> {
        self.any.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut seen = self.seen.lock().unwrap_or_else(|p| p.into_inner());
        if seen.iter().any(|(o, r)| o == op && r == reason) {
            return None;
        }
        seen.push((op.to_string(), reason.to_string()));
        Some(decode_order_decline_line(op, reason))
    }
}

static DECLINES: DeclineRegistry = DeclineRegistry::new();

/// Stable line format of a decode-order decline.
fn decode_order_decline_line(op: &str, reason: &str) -> String {
    format!("[decode-order] batch_invariant=false op={op} reason={reason}")
}

/// R2R: record that a [`DecodeOrderM`] scope reached `op` without a decode-order
/// form (`reason` e.g. `dtype=13`); the op then is NOT batch-invariant. One ERROR
/// line on the first record of each (op, reason). Call before the legacy kernel runs.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn record_decode_order_decline(op: &str, reason: &str) {
    if let Some(line) = DECLINES.record(op, reason) {
        tracing::error!("{line}");
    }
}

/// True once any decode-order decline was recorded in this process (batched
/// telemetry and tests read it).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn decode_order_declined() -> bool {
    DECLINES.any.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod decode_order_decline_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_order_decline_registry_once_per_pair() {
        let reg = DeclineRegistry::new();
        assert!(!reg.any.load(std::sync::atomic::Ordering::Relaxed));
        let l = reg.record("quant_matvec_bf16in_kq_m", "dtype=13").expect("first record emits");
        assert_eq!(l, "[decode-order] batch_invariant=false op=quant_matvec_bf16in_kq_m reason=dtype=13");
        assert!(reg.any.load(std::sync::atomic::Ordering::Relaxed));
        assert!(reg.record("quant_matvec_bf16in_kq_m", "dtype=13").is_none(), "same pair is silent");
        assert!(reg.record("quant_matvec_bf16in_kq_m", "dtype=2").is_some(), "new reason emits");
        assert!(reg.record("moe_routed", "dtype=13").is_some(), "new op emits");
        assert_eq!(reg.seen.lock().unwrap().len(), 3);
    }
}

/// R2R decode-order arm of [`quant_matvec_bf16in_kq_m`]: `Some(rc)` when the
/// dtype has an m-row launch whose row r is bit-equal to the seq=1 decode
/// GEMV (`QUANT_KERNELS` `matvec_bf16in_f32out`) on row r, else `None`.
///   * Q8_0: `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m`.
///   * Q6_K: the SOA `_bf16in_m` kernel (#1247 parity form: 1-row ladder and
///     body, m only a grid split), never the DPAS arm (m >= 6).
#[cfg(feature = "sycl")]
unsafe fn decode_order_bf16in_kq_m(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> Option<i32> {
    use super::weights::KQuantSoa;
    match kq_soa {
        Some(KQuantSoa::Q8_0 { scales, values }) if dtype == 8 => Some(unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m)
        }),
        Some(KQuantSoa::Q6K { ql, qh, scales, d }) if dtype == 14 => Some(unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                input, output, nrows, ncols, m)
        }),
        _ => {
            record_decode_order_decline("quant_matvec_bf16in_kq_m", &format!("dtype={dtype}"));
            None
        }
    }
}

/// R2R decode-order arm of [`quant_matvec_bf16io_kq_m`] (see the bf16in twin).
///   * Q8_0: `laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m`.
#[cfg(feature = "sycl")]
unsafe fn decode_order_bf16io_kq_m(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> Option<i32> {
    use super::weights::KQuantSoa;
    match kq_soa {
        Some(KQuantSoa::Q8_0 { scales, values }) if dtype == 8 => Some(unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m)
        }),
        _ => {
            record_decode_order_decline("quant_matvec_bf16io_kq_m", &format!("dtype={dtype}"));
            None
        }
    }
}

/// True when `quant_matvec_bf16in_kq_m` sends a Q4_K SOA weight `[nrows, ncols]` at `m` rows to the wide fp16-DPAS
/// entry `laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf` (the m > 15 arm of `quant_matvec_bf16in_kq_m_impl` with
/// `allow_dpas`; outside a RowInvariantMultiM scope by `dpas_ggemv_m32_enabled`, and outside a DecodeOrderM scope so
/// that scope's decline record stays where it was). The muse-glimmer drafter replaces exactly these calls with its own
/// entry (drafts/dflash.rs `run_proj_mg_q4k`); every other caller is unchanged.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn q4k_wide_dpas_route(nrows: i32, ncols: i32, m: i32) -> bool {
    !decode_order_m_active()
        && m > 15
        && m <= 32
        && dpas_ggemv_m32_enabled()
        && dpas_gemv_m_enabled()
        && nrows >= 1024
        && nrows % 8 == 0
        && ncols % 256 == 0
}

#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16in_kq_m(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    unsafe { quant_matvec_bf16in_kq_m_impl(dtype, kq_soa, input, output, nrows, ncols, m, true) }
}

/// SOA-only sibling of `quant_matvec_bf16in_kq_m` (t290 RT-96): the m-batched Q8_0 / Q6_K arms never take the
/// fp16-DPAS kernel, so each output row is the same SOA kernel's result for every `m`. Used by the DFlash2 draft
/// lm_head, whose `chosen` tokens must not change with the verify width (`sel = width - 1` switches to DPAS at
/// m >= 6 on the shared fn). Existing entry considered (a flag on all callers), rejected because only the draft
/// head needs width-invariant numerics: MTP and the verify keep their DPAS routes. Host-side dispatch, no kernel source.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16in_kq_m_soa(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    unsafe { quant_matvec_bf16in_kq_m_impl(dtype, kq_soa, input, output, nrows, ncols, m, false) }
}

/// S2/perf round 7b route: the m in [16, 32] Q8_0 single SOA launch is taken only by the SOA-only entry
/// (`allow_dpas == false`); every DPAS-allowed caller keeps the balanced split (and its DPAS-fp16 leaves).
#[inline]
pub(crate) fn q8_0_soa_merge_route(allow_dpas: bool, m: i32) -> bool {
    !allow_dpas && m > 15 && m <= 32
}

#[cfg(test)]
mod q8_0_soa_merge_route_tests {
    use super::q8_0_soa_merge_route;
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q8_0_soa_merge_route_only_soa_entry() {
        for m in 16..=32 {
            assert!(q8_0_soa_merge_route(false, m), "SOA-only entry m={m} must take the single launch");
            assert!(!q8_0_soa_merge_route(true, m), "DPAS-allowed caller m={m} must keep the split");
        }
        for m in [-1, 0, 1, 8, 15, 33, 64] {
            assert!(!q8_0_soa_merge_route(false, m) && !q8_0_soa_merge_route(true, m), "m={m}");
        }
    }
}

#[cfg(feature = "sycl")]
#[inline]
unsafe fn quant_matvec_bf16in_kq_m_impl(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
    allow_dpas: bool,
) -> i32 {
    use super::weights::KQuantSoa;
    if decode_order_m_active() {
        if let Some(rc) = unsafe { decode_order_bf16in_kq_m(dtype, kq_soa, input, output, nrows, ncols, m) } {
            return rc;
        }
    }
    let ri = row_invariant_multi_m();
    // FIX16-K: the RI bound is ROW_INVARIANT_MAX_M = i32::MAX (was 128, the old
    // kernel grid bound), so inside RowInvariantMultiM no m >= 1 is rejected.
    if m < 1 || m > (if ri { ROW_INVARIANT_MAX_M as i32 } else { 32 }) { return -1; }
    if ri && m > 15 {
        // S3 KD: inside a RowInvariantMultiM scope the K-quants take ONE
        // grid-split SOA launch for any m (FIX16-K: no upper bound). Per-row math
        // == the <=15-row SOA leaves of the split below (same kernel body, the
        // m axis is only a grid dimension), so rows stay m-invariant, and the
        // launch count no longer grows with m (or with the co-batch width).
        let rc = match kq_soa {
            Some(KQuantSoa::Q6K { ql, qh, scales, d }) if dtype == 14 => unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                    ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                    input, output, nrows, ncols, m)
            },
            Some(KQuantSoa::Q4K { d, dmin, scales, qs }) if dtype == 12 => unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                    d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                    input, output, nrows, ncols, m)
            },
            Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if dtype == 13 => unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                    d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                    input, output, nrows, ncols, m)
            },
            _ => -1,
        };
        if rc == 0 {
            return 0;
        }
        // Q8_0 (no grid-split SOA kernel) or a declined shape: the balanced
        // split below, which recurses for any m.
    }
    if m > 15 {
        // m in (15, 32]: try the wide DPAS kernel directly first (Q8_0/Q6_K/
        // Q4_K/Q5_K, m up to 32, single dispatch — the actual perf payoff for
        // this range; weight read once for the whole m, not split). Any
        // DPAS-ineligible shape/dtype falls through to a balanced recursive
        // split into <=15-row sub-calls (the SOA `_bf16in_m` kernels' true
        // hard limit is m<=15, not 16).
        //
        // Q4_K/Q5_K were SOA-only until the DFlash2 real-MxN batching work:
        // co-batching N>=2 sessions at 8 verify rows each puts EVERY per-layer
        // projection at m_total>=16, which used to recursively split 16->8+8
        // and re-stream the whole 16.9 GB Q4_K_M weight set once per sub-call.
        // On a weight-bandwidth-bound decode that exactly cancels the batching
        // win (measured: `gemv` kernel count 369 -> 738 from N=1 to N=2, verify
        // wall 1.92x for 2x the sessions). The flat `_m` DPAS kernels
        // (esimd_dpas_ggemv_q4_k_m_lgrf.cpp / esimd_dpas_ggemv_q5_k_m_lgrf.cpp)
        // close that gap; they are the flat dense siblings of the pre-existing
        // MoE-chunked `_chunked_lgrf` Q4_K/Q5_K DPAS kernels.
        // Kill-switch: LAIATH_DPAS_GGEMV_M32=0 disables the wide (m>15, up to
        // 32) DPAS_SUBS=2 kernel path specifically, independent of
        // LAIATH_DPAS_GEMV_M (which gates the pre-existing m<=15 DPAS route
        // below). Lets the M_SUBS=2 extension be A/B'd or rolled back at
        // runtime without touching the already-validated m<=15 path. Default ON.
        //
        // `ncols` on this (m>15) arm: the ceiling is LIFTED for the three
        // K-quants and DELIBERATELY KEPT at 4096 for Q8_0. The old blanket
        // `ncols <= 4096` was a MEASUREMENT-SCOPE bound, not an architectural
        // one, and it silently excluded DFlash2's own production shapes
        // (Q4_K 17408x5120, Q5_K 5120x6144, Q6_K lm_head 248320x5120 — all
        // ncols > 4096, all forced into the re-streaming SOA split). Those
        // three are now measured (see below) so their bound is gone. Q8_0
        // keeps 4096 because no Q8_0 shape wider than that has been measured
        // and none of DFlash2's Q8_0 tensors need it — lifting it there would
        // be an unmeasured change to a path this work has no reason to touch.
        //
        // Verified against the kernel bodies, not assumed: in
        // esimd_dpas_ggemv_q{4_k,5_k,6_k,8_0}_m_lgrf.cpp nothing scales with
        // ncols except the trip count of the `blk` K-loop. Per-iteration
        // register pressure is fixed (w_tile = N_TILE*QK_K fp16 = 4 KiB = 64
        // of the 256 GRF under -doubleGRF; acc = M_SUBS*128 f32 = 8..16 GRF),
        // there is no SLM, and the only width-dependent quantity is the u32
        // activation byte offset `row*ncols*2`, which at m<=32 does not
        // overflow until ncols ~ 67M. So deep-K costs ITERATIONS, not
        // registers.
        // Measured at the production shapes (LNL / Arc 140V, warm, 20 iters,
        // tests/q4k_q5k_dpas_m_wide_bench.rs). SOA-split ms vs wide-DPAS ms:
        //   Q4_K 17408x5120  m=16: 1.872 -> 1.217 (1.54x)  m=32: 3.648 -> 1.469 (2.48x)
        //   Q5_K  5120x6144  m=16: 0.817 -> 0.529 (1.55x)  m=32: 1.568 -> 0.636 (2.47x)
        //   Q6_K 248320x5120 m=16: 31.39 -> 19.87 (1.58x)  m=32: 62.93 -> 22.72 (2.77x)
        // DPAS wall stays ~flat in m; the SOA split's cost grows near-linearly
        // in the number of <=15-row leaves (m=16 -> 2 leaves, m=32 -> 4).
        // Consistent with the earlier ncols=4096 Q8_0 measurement
        // (q8_0_ssm_out_deepk_dpas_vs_soa_bench): m=18 -37%, m=32 -64%.
        //
        // The m<=15 arms below deliberately KEEP their existing narrower
        // per-dtype ncols bounds — this change must not perturb the N=1
        // (m_total<=15, single-dispatch-already) path.
        let dpas_m32_enabled = dpas_ggemv_m32_enabled();
        let dpas_m_enabled = allow_dpas && dpas_m32_enabled && dpas_gemv_m_enabled();
        let dpas_shape_ok = dpas_m_enabled && nrows >= 1024 && (nrows % 8) == 0;
        // Per-dtype K modulus the corresponding wide-m kernel enforces itself
        // (it returns -3 otherwise, which would just cost a wasted FFI call).
        let dtype_ok = match kq_soa {
            Some(KQuantSoa::Q8_0 { .. }) if dtype == 8  => (ncols % 32) == 0 && ncols <= 4096,
            Some(KQuantSoa::Q6K  { .. }) if dtype == 14 => (ncols % 256) == 0,
            Some(KQuantSoa::Q4K  { .. }) if dtype == 12 => (ncols % 256) == 0,
            Some(KQuantSoa::Q5K  { .. }) if dtype == 13 => (ncols % 256) == 0,
            _ => false,
        };
        let wide_dpas_eligible = dpas_shape_ok && dtype_ok;
        if wide_dpas_eligible {
            let rc = match kq_soa {
                Some(KQuantSoa::Q8_0 { scales, values }) => unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
                        scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m)
                },
                Some(KQuantSoa::Q6K { ql, qh, scales, d }) => unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                        ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                        input, output, nrows, ncols, m)
                },
                Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
                        d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                        input, output, nrows, ncols, m)
                },
                Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) => unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf(
                        d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                        input, output, nrows, ncols, m)
                },
                _ => -1,
            };
            if rc == 0 {
                return 0;
            }
            // DPAS failed -> fall through to the split SOA path below.
        }
        // S2/perf round 7b, SOA-only entry (`quant_matvec_bf16in_kq_m_soa`, the
        // DFlash2 draft head, allow_dpas == false) ONLY: the Q8_0 SOA `_bf16in_m`
        // kernel takes m <= 32 in ONE launch (weight read once). For this entry the
        // split below bottoms out in SOA leaves (the m <= 15 Q8_0 arm never takes
        // DPAS when allow_dpas is false), and the merged launch's rows are
        // bit-identical to those leaves (same kernel body; m only sizes the
        // unrolled loop, gpu_q8_0_soa_m32_vs_leaves_test), so for it this is a
        // launch merge, not a numeric change. Callers with allow_dpas == true
        // (MTP, dspine, verify) keep the split: inside a RowInvariantMultiM scope
        // or with LAIATH_DPAS_GGEMV_M32=0 their leaves take the narrow DPAS-fp16
        // arm, whose numerics differ from SOA. m > 32 (RI scope only) still
        // splits, each leaf landing here. No retry on rc != 0: the SOA leaves run
        // the same kernel and would fail the same way.
        if let Some(KQuantSoa::Q8_0 { scales, values }) = kq_soa {
            if dtype == 8 && q8_0_soa_merge_route(allow_dpas, m) {
                return unsafe {
                    laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                        scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m)
                };
            }
        }
        // Balanced split; recurses (each half re-checks m>15) so this is
        // correct for any m up to 32 (e.g. 17 -> 8+9, 32 -> 16+16 -> each
        // 16 splits again into 8+8, bottoming out at the <=15 SOA limit).
        let half = m / 2;
        let row_bytes_in  = (ncols as usize) * std::mem::size_of::<u16>();
        let row_bytes_out = (nrows as usize) * std::mem::size_of::<f32>();
        let rc1 = unsafe { quant_matvec_bf16in_kq_m_impl(dtype, kq_soa, input, output, nrows, ncols, half, allow_dpas) };
        if rc1 != 0 { return rc1; }
        let rc2 = unsafe {
            quant_matvec_bf16in_kq_m_impl(
                dtype, kq_soa,
                (input as *const u8).add(half as usize * row_bytes_in) as *const u16,
                (output as *mut u8).add(half as usize * row_bytes_out) as *mut f32,
                nrows, ncols, m - half, allow_dpas,
            )
        };
        return rc2;
    }
    // Kill-switch: LAIATH_DPAS_GEMV_M=0 forces the SOA path for the m-batched
    // GEMVs (Q8_0 + Q6_K lm_head). Lets us A/B the fp16-DPAS dispatch against
    // SOA at runtime (e.g. to isolate any MTP accept-rate impact) without a
    // rebuild. Default ON (DPAS enabled where the gate matches).
    let dpas_m_enabled = allow_dpas && dpas_gemv_m_enabled();
    match kq_soa {
        Some(KQuantSoa::Q8_0 { scales, values }) if dtype == 8 => {
            // Q8_0 GEMV dispatch (data-driven, measured on throttled PTL/B390
            // ~99 GB/s, WL-11 Qwen3.6 MTP verify shapes). The scalar SOA kernel
            // is at the DRAM roofline for m<=3 but becomes ALU-bound at m>=6
            // (m serial XVE dot-products per K-chunk). The DPAS-fp16 LGRF kernel
            // does all m partials per K-tile in XMX, so wall time is flat in m.
            //
            // Route to DPAS-fp16 ONLY where it measured a clear win at m=9:
            //   m >= 6  (draft m=3 stays on SOA — at roofline + accuracy-sensitive)
            //   nrows >= 1024  (narrow-N under-fills the XMX tile: N512/N256 -> SOA)
            //   ncols <= 4096  (raised from 2048, Bug #C: re-measured deep-K
            //     K=4096 ssm_out shape at m=9 — DPAS wins -36% there too, see
            //     the m>15 wide-DPAS arm's comment above for the full
            //     m=9/18/32 numbers. Old ncols<=2048/"SOA ksplit8 wins" note
            //     was never actually re-checked at m=9 for this exact shape.)
            //   nrows % 8 == 0 (DPAS N_TILE=8 hard requirement; e.g. N=145 -> SOA)
            // Wins captured: N2048K2048 -25%, N1024K2048 -9%, N4096K2048 -23%,
            // shexp gate/up N2048K512 -56%, ssm_out N2048K4096 -36% (m=9). Any
            // DPAS error rc falls back to SOA.
            let use_dpas = dpas_m_enabled && m >= 6 && nrows >= 1024 && ncols <= 4096 && (nrows % 8) == 0;
            if use_dpas {
                let rc = laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
                    scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m);
                if rc == 0 {
                    return 0;
                }
                // DPAS failed (e.g. LGRF DLL absent on a JIT-only GPU) -> SOA.
            }
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m)
        }
        Some(KQuantSoa::Q6K { ql, qh, scales, d }) if dtype == 14 => {
            // DPAS-fp16 win for the lm_head / vocab projection (N=248320 K=2048).
            // Measured (throttled PTL/B390, isolated cache-busted harness): the
            // scalar SOA kernel is at the DRAM read roofline for m<=3 (4.0ms, 95%
            // roofline) but falls to 68% roofline at m=9 (5.6ms = 1.43x of m=3 for
            // ~1.4% more bytes) — the Q6_K dequant ALU (4-bit nibble + 2-bit
            // high-bit recombine + per-sub-block int8 scale) stalls under throttle
            // and stops hiding behind the read. The DPAS-fp16 LGRF kernel does all
            // m partials per K-tile in XMX, so wall is ~flat in m: m=9 -> 3.91ms
            // (97% roofline) = -30% vs SOA (~1.7ms/round). argmax preserved vs
            // fp32 CPU ref on m=3/6/8/9 (correctness_lm_head_q6k_dpas_m).
            //
            // Same gate shape as the Q8_0 m DPAS arm above:
            //   m >= 6        (draft m=3 stays on SOA — already at roofline)
            //   nrows >= 1024 (narrow-N under-fills the XMX N_TILE=8)
            //   ncols <= 2048 (lm_head K=2048; deeper-K not measured -> SOA)
            //   nrows % 8 == 0 (DPAS N_TILE=8 hard requirement)
            // Any DPAS error rc (e.g. LGRF DLL absent on a JIT-only GPU) -> SOA.
            let use_dpas = dpas_m_enabled && m >= 6 && nrows >= 1024 && ncols <= 2048 && (nrows % 8) == 0;
            if use_dpas {
                let rc = laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                    ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                    input, output, nrows, ncols, m);
                if rc == 0 {
                    return 0;
                }
                // DPAS failed -> SOA fallback.
            }
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                input, output, nrows, ncols, m)
        }
        Some(KQuantSoa::Q4K { d, dmin, scales, qs }) if dtype == 12 => {
            // The baseline `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m` now
            // has the batched/vectorized-metadata load (folded in directly,
            // q4k_batched_meta_bit_identity's 64-point bit-identity gate) that
            // the ADR-014 P2 `_hoist` kernel used to be the only way to get at
            // m<=3. `_hoist` is measured 1.28-1.72x SLOWER than the baseline
            // at every M now (17408x5120: m=2 1.28x, m=3 1.32x, m=4 1.51x,
            // m=8 1.72x) since it still carries the pre-#1263 runtime-trip m
            // loop and a redundant per-chunk decode cache. Route unconditionally
            // to the baseline kernel; `_hoist` stays exported for
            // q4k_hoist_bit_identity_test / dflash2_largem_proj_arm_equiv only.
            //
            // m==1 on Arc Pro B70: the baseline `_m` wrapper forwards m==1 to
            // the older scalar-metadata seq=1 kernel; `_batched_meta` ports
            // the batched-metadata load onto seq=1 (bit-identical, 1.454x at
            // 17408x5120, +14.5% E2E decode TPS on B70). Unmeasured elsewhere,
            // so every other family keeps the baseline. Any error rc -> baseline.
            if m == 1
                && q4k_batched_meta_enabled()
                && cached_gpu_family() == laiath_kernels::gpu::GpuFamily::BmgB70
            {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(
                    d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                    input, output, nrows, ncols);
                if rc == 0 {
                    return 0;
                }
            }
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols, m)
        }
        Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if dtype == 13 => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols, m)
        }
        _ => -1,
    }
}

/// Fused multi-M K/V bf16-in -> f32-out matvec (feature-enable: fused K/V
/// weight-projection kernel design doc, field 5). One launch computes both
/// the K and V multi-M GEMVs against the SAME shared bf16 activation,
/// replacing two separate `quant_matvec_bf16in_kq_m` calls in
/// `fa_forward_kv_only_batched`. `input` is `[m, ncols]`; `k_out`/`v_out` are
/// each `[m, nrows]` (K and V share `nrows`/`ncols`). `m` must be in [2,32];
/// values outside that range return -1.
///
/// Declines to fuse (-1) if EITHER K or V would have taken the DPAS arm in
/// the reference `quant_matvec_bf16in_kq_m` (field 6): that reference DPAS
/// arm requires `m>=6 && nrows>=1024 && nrows%8==0`, plus a per-dtype ncols
/// bound (Q8_0: `ncols<=4096`; Q6_K: `ncols<=2048`; Q4_K/Q5_K have no m<=15
/// DPAS arm). At `m>15` the reference instead takes the WIDE DPAS arm, which
/// covers all four dtypes (Q8_0/Q6_K/Q4_K/Q5_K) with no ncols ceiling.
/// Declining there keeps the fused kernel's numerics bit-identical to the
/// 2-launch DPAS-using reference in that regime — the caller falls back to
/// the existing 2-launch path unchanged (field 5/field 11 item 10).
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16in_kv_fused_m(
    k_dtype: u32, k_kq_soa: &Option<super::weights::KQuantSoa>,
    v_dtype: u32, v_kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16,
    k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    use super::weights::KQuantSoa;
    if m < 2 || m > 32 { return -1; }

    fn ref_uses_dpas(dtype: u32, kq_soa: &Option<KQuantSoa>, nrows: i32, ncols: i32, m: i32) -> bool {
        if nrows < 1024 || (nrows % 8) != 0 { return false; }
        if m > 15 {
            // A RowInvariantMultiM scope turns the wide arm off: the reference is then SOA.
            if row_invariant_multi_m() { return false; }
            // Mirrors `quant_matvec_bf16in_kq_m`'s WIDE (m>15) arm: no numeric
            // ncols ceiling, per-dtype super-block modulus only, and Q4_K/Q5_K
            // now included (flat `_m` DPAS kernels added for the DFlash2
            // co-batching work). MUST be kept in sync with that arm — this is
            // the whole reason the fused K/V kernel declines to fuse: if the
            // 2-launch reference would go through DPAS, fusing (which is
            // SOA-exact) would silently produce different numerics.
            return match (dtype, kq_soa) {
                (8,  Some(KQuantSoa::Q8_0 { .. })) => (ncols % 32) == 0 && ncols <= 4096,
                (14, Some(KQuantSoa::Q6K  { .. })) => (ncols % 256) == 0,
                (12, Some(KQuantSoa::Q4K  { .. })) => (ncols % 256) == 0,
                (13, Some(KQuantSoa::Q5K  { .. })) => (ncols % 256) == 0,
                _ => false,
            };
        }
        // m<=15: the pre-existing narrow arms, unchanged.
        if m < 6 { return false; }
        match (dtype, kq_soa) {
            (8, Some(KQuantSoa::Q8_0 { .. })) => ncols <= 4096,
            (14, Some(KQuantSoa::Q6K { .. })) => ncols <= 2048,
            _ => false,
        }
    }
    if ref_uses_dpas(k_dtype, k_kq_soa, nrows, ncols, m)
        || ref_uses_dpas(v_dtype, v_kq_soa, nrows, ncols, m)
    {
        return -1;
    }

    // PERF decline-to-fuse (independent of the correctness gate above): at
    // (Q8_0,Q8_0) m==2 the fused single launch measured 0.757x vs 2 launches
    // (49.28us vs 37.28us, N=500 warm) — a real 24% regression, so decline and
    // let the caller keep the 2-launch path. This is a perf heuristic, NOT a
    // numerics-correctness gate; the fused output is still bit-identical here.
    // Only Q8_0/Q8_0 m==2 regresses; Q4_K/Q4_K (0.991x) and Q4_K/Q6_K (1.006x)
    // at m==2 are within noise, and all m>=4 combos speed up (1.04x-1.14x), so
    // no threshold is applied to those.
    if m == 2 && k_dtype == 8 && v_dtype == 8 {
        return -1;
    }

    if m > 15 {
        // Balanced split, identical pattern to `quant_matvec_bf16in_kq_m`'s
        // m>15 arm: per-element independence means split grouping does not
        // change any output bit.
        let half = m / 2;
        let row_bytes_in  = (ncols as usize) * std::mem::size_of::<u16>();
        let row_bytes_out = (nrows as usize) * std::mem::size_of::<f32>();
        let rc1 = unsafe {
            quant_matvec_bf16in_kv_fused_m(
                k_dtype, k_kq_soa, v_dtype, v_kq_soa,
                input, k_out, v_out, nrows, ncols, half)
        };
        if rc1 != 0 { return rc1; }
        let rc2 = unsafe {
            quant_matvec_bf16in_kv_fused_m(
                k_dtype, k_kq_soa, v_dtype, v_kq_soa,
                (input as *const u8).add(half as usize * row_bytes_in) as *const u16,
                (k_out as *mut u8).add(half as usize * row_bytes_out) as *mut f32,
                (v_out as *mut u8).add(half as usize * row_bytes_out) as *mut f32,
                nrows, ncols, m - half,
            )
        };
        return rc2;
    }

    match (k_dtype, k_kq_soa, v_dtype, v_kq_soa) {
        (8, Some(KQuantSoa::Q8_0 { scales: k_scales, values: k_values }),
         8, Some(KQuantSoa::Q8_0 { scales: v_scales, values: v_values })) => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m(
                k_scales.as_ptr(), k_values.as_ptr(),
                v_scales.as_ptr(), v_values.as_ptr(),
                input, k_out, v_out, nrows, ncols, m)
        }
        (12, Some(KQuantSoa::Q4K { d: k_d, dmin: k_dmin, scales: k_scales, qs: k_qs }),
         12, Some(KQuantSoa::Q4K { d: v_d, dmin: v_dmin, scales: v_scales, qs: v_qs })) => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
                k_d.as_ptr(), k_dmin.as_ptr(), k_scales.as_ptr(), k_qs.as_ptr(),
                v_d.as_ptr(), v_dmin.as_ptr(), v_scales.as_ptr(), v_qs.as_ptr(),
                input, k_out, v_out, nrows, ncols, m)
        }
        (12, Some(KQuantSoa::Q4K { d: k_d, dmin: k_dmin, scales: k_scales, qs: k_qs }),
         14, Some(KQuantSoa::Q6K { ql: v_ql, qh: v_qh, scales: v_scales, d: v_d })) => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
                k_d.as_ptr(), k_dmin.as_ptr(), k_scales.as_ptr(), k_qs.as_ptr(),
                v_ql.as_ptr(), v_qh.as_ptr(), v_scales.as_ptr(), v_d.as_ptr(),
                input, k_out, v_out, nrows, ncols, m)
        }
        _ => -1,
    }
}

/// Multi-M bf16-in → bf16-out matvec for K-quants + Q8_0 via `KQuantSoa`.
/// Output is bf16 (bit-identical to per-token `_bf16io` seq=1 rounding).
/// Used by FA attn_output multi-M to preserve MTP accept rate.
///
/// `m` up to 32 accepted here: all four dtypes' `_bf16io_m` SOA kernels
/// hard-cap at m<=15 (no DPAS bf16-out variant exists), so m>15 is handled by
/// an internal two-way split into <=15-row sub-calls, keeping the external
/// `MAX_M_PER_DISPATCH` chunk cap uniform across every call site/dtype.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_bf16io_kq_m(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    use super::weights::KQuantSoa;
    if decode_order_m_active() {
        if let Some(rc) = unsafe { decode_order_bf16io_kq_m(dtype, kq_soa, input, output, nrows, ncols, m) } {
            return rc;
        }
    }
    let ri = row_invariant_multi_m();
    // FIX16-K: RI bound i32::MAX (was 128), as in `quant_matvec_bf16in_kq_m`.
    if m < 1 || m > (if ri { ROW_INVARIANT_MAX_M as i32 } else { 32 }) { return -1; }
    if ri && m > 15 {
        // S3 KD: one grid-split SOA bf16-out launch for any m inside a
        // RowInvariantMultiM scope (see the twin note in
        // `quant_matvec_bf16in_kq_m`).
        let rc = match kq_soa {
            Some(KQuantSoa::Q6K { ql, qh, scales, d }) if dtype == 14 => unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(
                    ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                    input, output, nrows, ncols, m)
            },
            Some(KQuantSoa::Q4K { d, dmin, scales, qs }) if dtype == 12 => unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
                    d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                    input, output, nrows, ncols, m)
            },
            Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if dtype == 13 => unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(
                    d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                    input, output, nrows, ncols, m)
            },
            _ => -1,
        };
        if rc == 0 {
            return 0;
        }
    }
    if m > 15 {
        // m in (15, 32]: try the wide bf16-out DPAS kernel first (Q8_0 only —
        // same compute path as quant_matvec_bf16in_kq_m's wide-DPAS arm, with
        // only the final store differing (bf16 cast, not f32); this reuses
        // the already-validated DPAS f32-accumulate math unchanged and adds
        // no new numerics beyond the existing SOA _bf16io_m kernels' own
        // rounding convention (static_cast<bfloat16> + bit_cast<u16>). Q6_K/
        // Q4_K/Q5_K have no bf16-out DPAS kernel yet, so they (and any
        // DPAS-ineligible shape) fall through to the balanced recursive split.
        // Same kill-switches as the bf16in wide-DPAS arm so this can be A/B'd
        // or rolled back at runtime without a rebuild. ncols<=4096 matches
        // the bf16in wide-DPAS arm's Bug #C relaxation (same K-agnostic
        // compute path, only the store differs) — no in-scope caller
        // currently drives this arm past ncols=2048 (FA O-proj is
        // hidden<->hidden, 2048x2048), so this is a consistency choice, not
        // independently re-benchmarked at deep-K for the bf16io variant.
        let dpas_m32_enabled = dpas_ggemv_m32_enabled();
        let dpas_m_enabled = dpas_m32_enabled && dpas_gemv_m_enabled();
        let dpas_shape_ok = dpas_m_enabled && nrows >= 1024 && ncols <= 4096 && (nrows % 8) == 0;
        let dtype_ok = matches!(kq_soa, Some(KQuantSoa::Q8_0 { .. }) if dtype == 8);
        let wide_dpas_eligible = dpas_shape_ok && dtype_ok;
        if wide_dpas_eligible {
            if let Some(KQuantSoa::Q8_0 { scales, values }) = kq_soa {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
                        scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m)
                };
                if rc == 0 {
                    return 0;
                }
                // DPAS failed -> fall through to the split SOA path below.
            }
        }
        // Balanced split; recurses (each half re-checks m>15) so this is
        // correct even for the m=32 case (16+16 -> each half splits again
        // into 8+8, since the SOA kernel's true limit is 15, not 16).
        let half = m / 2;
        let row_bytes_in  = (ncols as usize) * std::mem::size_of::<u16>();
        let row_bytes_out = (nrows as usize) * std::mem::size_of::<u16>();
        let rc1 = unsafe { quant_matvec_bf16io_kq_m(dtype, kq_soa, input, output, nrows, ncols, half) };
        if rc1 != 0 { return rc1; }
        let rc2 = unsafe {
            quant_matvec_bf16io_kq_m(
                dtype, kq_soa,
                (input as *const u8).add(half as usize * row_bytes_in) as *const u16,
                (output as *mut u8).add(half as usize * row_bytes_out) as *mut u16,
                nrows, ncols, m - half,
            )
        };
        return rc2;
    }
    match kq_soa {
        Some(KQuantSoa::Q8_0 { scales, values }) if dtype == 8 => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m)
        }
        Some(KQuantSoa::Q6K { ql, qh, scales, d }) if dtype == 14 => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(
                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                input, output, nrows, ncols, m)
        }
        Some(KQuantSoa::Q4K { d, dmin, scales, qs }) if dtype == 12 => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols, m)
        }
        Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if dtype == 13 => {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                input, output, nrows, ncols, m)
        }
        _ => -1,
    }
}

/// SOA-aware batched matvec for prefill. Leverages the fact that under
/// `LAIATH_BF16_ACT=1`, f32 activation buffers (`buf.scratch`, etc.) have
/// been round-tripped through bf16 via `bf16_act::maybe_roundtrip` — so
/// every f32 element is already bf16-representable. Converting f32→bf16
/// here is a lossless repack: the bit pattern of the bf16 high half equals
/// the bf16 value produced by the roundtrip.
///
/// Dispatch:
///   * Q4_0 SOA + m >= 16 + aligned: DPAS GEMM (existing fast path).
///   * K-quants (Q4_K/Q5_K/Q6_K) or Q8_0 + kq_soa populated + bf16 enabled:
///     allocate transient bf16 scratch, f32→bf16 convert, dispatch the
///     existing `_soa_bf16in{,_m}` SOA kernel (output f32 directly).
///     Multi-M chunked in blocks of 15 when m > 15.
///   * Otherwise: fallback to per-token `quant_matvec` loop (AOS read).
///
/// Used by `gdn_forward` / `fa_forward` prefill to STOP reading the K-quant
/// AOS pointer, enabling the non-MoE K-quant source arenas to be dropped
/// just like the Q4_0/Q8_0 source arenas.
#[cfg(feature = "sycl")]
pub unsafe fn quant_matvec_batched_soa_kq(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    gpu: &laiath_kernels::gpu::GpuDevice,
) -> i32 {
    quant_matvec_batched_soa_kq_g(dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu, 0)
}

/// [`quant_matvec_batched_soa_kq`] with the caller role of the Q6_K SoA m=1 GEMV. `Q6kM1Role::Default`
/// is exactly [`quant_matvec_batched_soa_kq`]; only the llama-arch lm_head (`forward/llama` decode and
/// prefill) passes `Q6kM1Role::LlamaLmHead` (the kernel's <8,1> lm_head config, WP-R6-LM). The role only
/// reaches the Q6_K per-token SOA call; every other dtype and arm ignores it.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quant_matvec_batched_soa_kq_role(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    gpu: &laiath_kernels::gpu::GpuDevice,
    role: laiath_kernels::dequant::Q6kM1Role,
) -> i32 {
    quant_matvec_batched_soa_kq_g_role(dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu, 0, role)
}

/// Print `KERNEL-TIER op=gemm dtype=<Q6_K|Q8_0> tier=fast grain=<grain>` once per (dtype, grain
/// class), for m > 1 callers (grain binding as passed to the FFI). Other dtypes are ignored.
#[cfg(feature = "sycl")]
fn kq_echo_once(dtype: u32, grain: i32) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static T: [AtomicBool; 4] = [AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];
    let slot = match dtype { 14 => 0, 8 => 1, _ => return } + if grain > 0 { 2 } else { 0 };
    if !T[slot].swap(true, Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=gemm dtype={} tier=fast grain={}",
            super::kernels::lookup_quant(dtype).name, grain);
    }
}

/// `quant_matvec_batched_soa_kq` with the fixed row `grain` (C-GRAIN-ALL, plan §18.22): when
/// `kq_grain_arm(dtype, m, grain)` the Q6_K / Q8_0 call goes to the KD-18 oneDNN entry at `grain`
/// (no env gate, no m > 64 test, no SOA-loop fallback; a non-zero rc is returned). Otherwise the
/// legacy body, with grain 0 at the FFI.
#[cfg(feature = "sycl")]
pub(crate) unsafe fn quant_matvec_batched_soa_kq_g(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    gpu: &laiath_kernels::gpu::GpuDevice,
    grain: i32,
) -> i32 {
    quant_matvec_batched_soa_kq_g_role(dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu, grain,
        laiath_kernels::dequant::Q6kM1Role::Default)
}

/// [`quant_matvec_batched_soa_kq_g`] with the Q6_K m=1 caller role (see [`quant_matvec_batched_soa_kq_role`]).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_matvec_batched_soa_kq_g_role(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    _gpu: &laiath_kernels::gpu::GpuDevice,
    grain: i32,
    role: laiath_kernels::dequant::Q6kM1Role,
) -> i32 {
    // Gemma 4 batched scope: no oneDNN, grain or per-row arm below may run.
    if in_g4_batch_scope() {
        return quant_matvec_batched_soa_kq_no_onednn_role(
            dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, _gpu, role);
    }
    // Gemma 4 unbatched decode / solo verify: the Q8_0 dense matvec runs the same
    // m-row kernel as the batched verify (row r bit-equal for every m). A refused
    // shape falls through to the legacy body.
    if dtype == 8 && m >= 1 && in_g4_dense_scope() && g4_q8_verify_gemv_enabled() {
        if let Some((scales, values)) = g4_q8_views(soa, kq_soa) {
            let rc = laiath_kernels::dequant::laiath_q8_0_soa_f32in_m_verify_gemv(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m);
            if rc == 0 {
                #[cfg(test)]
                arm_tag("fast:g4_q8_verify_gemv");
                return 0;
            }
        }
    }
    // PTQ1_0 (143): K2 GEMM at m > 64, else per-token K1 (no soa / kq_soa).
    if dtype == 143 {
        #[cfg(test)]
        arm_tag("fast:ptq1_0");
        return ptq1_0_matvec_batched(packed, input, output, m, nrows, ncols);
    }
    if kq_grain_arm(dtype, m, grain) {
        use super::weights::KQuantSoa;
        let stats_t0 = if dtype == 8 { q8_shape_stats_begin(m, _gpu) } else { None };
        let rc = match (dtype, kq_soa, soa) {
            (14, Some(KQuantSoa::Q6K { ql, qh, scales, d }), _) => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q6_k_f32in(
                    ql.as_ptr(), qh.as_ptr(),
                    scales.as_ptr() as *const i8,
                    d.as_ptr() as *const u16,
                    input, output, m, nrows, ncols, grain)
            }
            (8, Some(KQuantSoa::Q8_0 { scales, values }), _) => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_f32in(
                    scales.as_ptr() as *const u16,
                    values.as_ptr() as *const i8,
                    input, output, m, nrows, ncols, grain)
            }
            (8, None, Some((scales, values))) => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_f32in(
                    scales.as_ptr() as *const u16,
                    values.as_ptr() as *const i8,
                    input, output, m, nrows, ncols, grain)
            }
            _ => {
                eprintln!("[LAIATH] kq grain arm: no entry for dtype={dtype} layout (kq_soa={} soa={}) grain={grain} m={m}; rc=2",
                    kq_soa.is_some(), soa.is_some());
                return 2;
            }
        };
        q8_shape_stats_end(stats_t0, nrows, ncols, m, "grain_onednn", _gpu);
        if rc == 0 { kq_echo_once(dtype, grain); }
        #[cfg(test)]
        if rc == 0 {
            arm_tag("fast:kq_grain_onednn");
        }
        return rc;
    }
    // --- M > 64 oneDNN prefill-GEMM arm (per moe-quant-gemm-kernels skill) ---
    // Dispatches dense quant matmul through dequant/shuffle → shared 16 MB
    // device scratch → oneDNN. Currently enabled for Q4_K only; other dtypes
    // continue down their existing SOA-aosparity M-loop path.  Gate with
    // LAIATH_PREFILL_M64_ONEDNN=0 to disable and fall back.
    //
    // Alignment gate: oneDNN bf16 matmul is happy at any N/K on BMG; no
    // divisibility constraint needed here. ULT verified at (1348, 2048, 2048)
    // and all three LAIATH tensor shapes.
    //
    // FIX16-K Goal 5 (C-RILIFT): never inside a RowInvariantMultiM scope. The
    // oneDNN GEMM's per-row result depends on m (not row-invariant), so no RI
    // caller (fused N x M verify, m_total > 64) may reach it; prefill unchanged.
    if prefill_onednn_rows_i32(m)
        && !row_invariant_multi_m()
        && std::env::var("LAIATH_PREFILL_M64_ONEDNN").ok().as_deref() != Some("0")
    {
        // Q4_0 oneDNN arm — ON by default. Measured at M=2659 prefill (4K
        // tokens) on BMG: oneDNN bf16×u4+K-grouped-fp16-scale+zp=8 takes
        // 5.04s vs DPAS-Q4_0 GEMM's 8.06s (−37%). The earlier assumption
        // that DPAS wins at large M was wrong — oneDNN's batched compute
        // efficiency dominates when m is large enough to amortize the
        // nibble-shuffle + scale-transpose preprocessing.
        //
        // Set LAIATH_PREFILL_M64_ONEDNN_Q4_0=0 to fall back to the DPAS
        // GEMM path (useful for A/B or if oneDNN regresses in a future rev).
        let gate_q4_0 = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q4_0").ok().as_deref() != Some("0");
        if gate_q4_0 && dtype == 2 {
            if let Some((scales, qs)) = soa {
                let rc = laiath_kernels::onednn::laiath_onednn_prefill_dense_q4_0_f32in(
                    scales.as_ptr() as *const u16,
                    qs.as_ptr(),
                    input, output, m, nrows, ncols);
                if rc == 0 {
                    #[cfg(test)]
                    arm_tag("fast:q4_0_onednn");
                    return 0;
                }
                eprintln!("[LAIATH] prefill_dense_q4_0 oneDNN rc={rc} m={m} nrows={nrows} ncols={ncols}, falling through");
            }
        }
        // Q8_0 SOA arm — wire the oneDNN dense GEMM through the Q8_0 SOA pair
        // when the caller passes `kq_soa: None` but `soa: Some((scales, values))`.
        // This is the layout Gemma 4's `DenseMlpWeights` uses (Q8_0 dense MLP
        // gate/up/down). Without this arm the dense MLP at M>64 falls through
        // to the per-token `laiath_esimd_dequant_matvec_q8_0_soa` loop —
        // 145k+ kernel launches per 1.6k-token prefill in the trace, which is
        // why Gemma 4 prefill ran ~12× slower than Qwen at the same size.
        let gate_q8_0_soa = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q8_0_SOA").ok().as_deref() != Some("0");
        if gate_q8_0_soa && dtype == 8 && kq_soa.is_none() {
            if let Some((scales, values)) = soa {
                if laiath_diag::diag_env!("LAIATH_DBG_DISPATCH").is_ok() {
                    eprintln!("[dispatch] q8_0 soa onednn FIRING m={m} nrows={nrows} ncols={ncols}");
                }
                let rc = laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_f32in(
                    scales.as_ptr() as *const u16,
                    values.as_ptr() as *const i8,
                    input, output, m, nrows, ncols, 0);
                if rc == 0 {
                    #[cfg(test)]
                    arm_tag("fast:q8_0_soa_onednn");
                    return 0;
                }
                eprintln!("[LAIATH] prefill_dense_q8_0_soa oneDNN rc={rc} m={m} nrows={nrows} ncols={ncols}, falling through");
            }
        }
        if let Some(kq) = kq_soa {
            use super::weights::KQuantSoa;
            // Per-dtype kill switches. Default ON for all four K-quant/Q8_0
            // dtypes. Q5_K observed a small MTP accept-rate drop (97→71% on
            // the Q4_0-draft path) from oneDNN bf16 rounding vs the scalar
            // SOA-aosparity path, so this lets you disable specific dtypes
            // without losing Q4_K's 47% TTFT win.
            let gate_q4k = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q4K").ok().as_deref() != Some("0");
            let gate_q5k = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q5K").ok().as_deref() != Some("0");
            let gate_q6k = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q6K").ok().as_deref() != Some("0");
            let gate_q8_0 = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q8_0").ok().as_deref() != Some("0");
            // `d`/`dmin` are DeviceView<u8> holding fp16 bytes (LAIATH SOA
            // stores the native GGML block layout verbatim). Cast to *const
            // u16 for the FFI which typed the scales as fp16. Scales that are
            // 6-bit packed (Q4_K / Q5_K) and int8 (Q6_K) stay as *const u8 /
            // *const i8 respectively.
            let rc: i32 = match (dtype, kq) {
                (12, KQuantSoa::Q4K { d, dmin, scales, qs }) if gate_q4k => {
                    laiath_kernels::onednn::laiath_onednn_prefill_dense_q4_k_f32in(
                        d.as_ptr() as *const u16,
                        dmin.as_ptr() as *const u16,
                        scales.as_ptr(), qs.as_ptr(),
                        input, output, m, nrows, ncols)
                }
                (13, KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if gate_q5k => {
                    laiath_kernels::onednn::laiath_onednn_prefill_dense_q5_k_f32in(
                        d.as_ptr() as *const u16,
                        dmin.as_ptr() as *const u16,
                        scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                        input, output, m, nrows, ncols)
                }
                (14, KQuantSoa::Q6K { ql, qh, scales, d }) if gate_q6k => {
                    laiath_kernels::onednn::laiath_onednn_prefill_dense_q6_k_f32in(
                        ql.as_ptr(), qh.as_ptr(),
                        scales.as_ptr() as *const i8,
                        d.as_ptr() as *const u16,
                        input, output, m, nrows, ncols, 0)
                }
                (8, KQuantSoa::Q8_0 { scales, values }) if gate_q8_0 => {
                    laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_f32in(
                        scales.as_ptr() as *const u16,
                        values.as_ptr() as *const i8,
                        input, output, m, nrows, ncols, 0)
                }
                _ => 1, // no match or gated off -> fall through to existing path
            };
            if rc == 0 {
                #[cfg(test)]
                arm_tag("fast:kq_onednn");
                kq_echo_once(dtype, 0);
                return 0;
            }
            if rc < 0 {
                eprintln!("[LAIATH] prefill_dense oneDNN rc={rc} dtype={dtype} m={m} nrows={nrows} ncols={ncols}, falling through");
            }
        }
    }

    #[cfg(test)]
    arm_tag("fallback:soa_kq_no_onednn");
    quant_matvec_batched_soa_kq_no_onednn_role(dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, _gpu, role)
}

/// [`quant_matvec_batched_soa_kq`] without the M > 64 oneDNN arm: Q4_0 DPAS,
/// then the per-token K-quant/Q8_0 SOA aosparity loop, then the AOS fallback.
/// For callers that need run-to-run bit-stable output: the oneDNN bf16 GEMM at
/// M=256 K=8192 N=2048 (MiniCPM5 dense down) differs bit-wise between identical
/// requests in one 256-column tile, the per-token path does not.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quant_matvec_batched_soa_kq_no_onednn(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    gpu: &laiath_kernels::gpu::GpuDevice,
) -> i32 {
    quant_matvec_batched_soa_kq_no_onednn_role(dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu,
        laiath_kernels::dequant::Q6kM1Role::Default)
}

/// [`quant_matvec_batched_soa_kq_no_onednn`] with the Q6_K m=1 caller role (see [`quant_matvec_batched_soa_kq_role`]).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_matvec_batched_soa_kq_no_onednn_role(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    _gpu: &laiath_kernels::gpu::GpuDevice,
    role: laiath_kernels::dequant::Q6kM1Role,
) -> i32 {
    let route = mgrid_scope_route(dtype, kq_kind(kq_soa), soa.is_some(), m, in_g4_batch_scope());
    if route != Route::Legacy {
        return g4_batch_matvec(route, dtype, soa, kq_soa, input, output, m, nrows, ncols);
    }

    // Q4_0 SOA DPAS GEMM fast path — unchanged.
    if dtype == 2 && m >= QUANT_MATVEC_BATCHED_THRESHOLD
        && (nrows % 32) == 0 && (ncols % 32) == 0
    {
        if let Some((scales, qs)) = soa {
            return laiath_kernels::dequant_q4_0::laiath_esimd_dpas_gemm_q4_0_soa(
                scales.as_ptr(), qs.as_ptr(),
                input, output, m, nrows, ncols);
        }
    }

    // K-quant / Q8_0 SOA "aosparity" path. Bit-identical to the AOS scalar
    // kernel because the `laiath_dequant_matvec_q{4,5}_k_soa_aosparity` and
    // `laiath_esimd_dequant_matvec_q6_k_soa_aosparity` /
    // `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` kernels use the same
    // per-block math and same warp reduction order as the AOS scalar kernels
    // — they just read (d, dmin, scales, qh, qs) from separate SOA arrays
    // instead of the interleaved `block_q*_K` struct. No reduction-order
    // change. Set LAIATH_PREFILL_SOA_KQ=0 to disable and fall back to the
    // legacy per-token AOS path.
    let enable_soa_kq = std::env::var("LAIATH_PREFILL_SOA_KQ")
        .ok().as_deref() != Some("0");
    if laiath_diag::diag_env!("LAIATH_DBG_DISPATCH").is_ok() {
        use super::weights::KQuantSoa;
        let variant = match kq_soa {
            Some(KQuantSoa::Q4K {..}) => "Q4K",
            Some(KQuantSoa::Q5K {..}) => "Q5K",
            Some(KQuantSoa::Q6K {..}) => "Q6K",
            Some(KQuantSoa::Q8_0 {..}) => "Q8_0",
            None => "None",
        };
        eprintln!("[dispatch] dtype={dtype} m={m} nrows={nrows} ncols={ncols} kq_variant={} soa.is_some()={}",
            variant, soa.is_some());
    }
    // Per-dtype gates for SOA prefill routing. All four dtypes' SOA kernels
    // are now bit-identical to the AOS path (verified 0-diff under
    // LAIATH_DBG_AOSPARITY=1):
    //   Q4_K (dtype=12): `laiath_dequant_matvec_q4_k_soa_aosparity`
    //     — scalar SOA clone of scalar AOS `laiath_dequant_matvec_q4_k`.
    //   Q5_K (dtype=13): `laiath_dequant_matvec_q5_k_soa_aosparity`
    //     — scalar SOA clone.
    //   Q6_K (dtype=14): `laiath_esimd_dequant_matvec_q6_k_soa_aosparity`
    //     — ESIMD SOA clone of ESIMD AOS `laiath_esimd_dequant_matvec_q6_k`
    //       (not the scalar kernel — the dispatcher in kernels.rs uses the
    //       ESIMD variant, so the SOA aosparity is the ESIMD clone).
    //   Q8_0 (dtype=8):  existing `laiath_esimd_dequant_matvec_q8_0_soa`
    //     — reused directly; `q8_matvec_wrap` already routes to this when
    //       the 2-view SOA tuple is populated, so the KQuantSoa::Q8_0 dispatch
    //       hits the same ISA.
    // All four gates default to ON. Set `LAIATH_PREFILL_SOA_KQ_<DT>=0` to
    // disable a specific dtype's SOA routing (diagnostic).
    let gate_q4k  = std::env::var("LAIATH_PREFILL_SOA_KQ_Q4K").ok().as_deref() != Some("0");
    let gate_q5k  = std::env::var("LAIATH_PREFILL_SOA_KQ_Q5K").ok().as_deref() != Some("0");
    let gate_q6k  = std::env::var("LAIATH_PREFILL_SOA_KQ_Q6K").ok().as_deref() != Some("0");
    let gate_q8_0 = std::env::var("LAIATH_PREFILL_SOA_KQ_Q8_0").ok().as_deref() != Some("0");
    if enable_soa_kq {
        if let Some(kq) = kq_soa {
            use super::weights::KQuantSoa;
            let mut rc_total: i32 = 0;
            let mut used_soa = false;
            match kq {
                KQuantSoa::Q4K { d, dmin, scales, qs } if dtype == 12 && gate_q4k => {
                    used_soa = true;
                    crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_soa_kq_q4k", m as usize);
                    for t in 0..m {
                        let ip = input.offset((t as isize) * (ncols as isize));
                        let op = output.offset((t as isize) * (nrows as isize));
                        let rc = laiath_kernels::dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                            d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                            ip, op, nrows, ncols);
                        if rc != 0 { rc_total = rc; break; }
                    }
                }
                KQuantSoa::Q5K { d, dmin, scales, qh, qs } if dtype == 13 && gate_q5k => {
                    used_soa = true;
                    crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_soa_kq_q5k", m as usize);
                    for t in 0..m {
                        let ip = input.offset((t as isize) * (ncols as isize));
                        let op = output.offset((t as isize) * (nrows as isize));
                        let rc = laiath_kernels::dequant::laiath_dequant_matvec_q5_k_soa_aosparity(
                            d.as_ptr(), dmin.as_ptr(), scales.as_ptr(),
                            qh.as_ptr(), qs.as_ptr(),
                            ip, op, nrows, ncols);
                        if rc != 0 { rc_total = rc; break; }
                    }
                }
                KQuantSoa::Q6K { ql, qh, scales, d } if dtype == 14 && gate_q6k => {
                    used_soa = true;
                    crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_soa_kq_q6k", m as usize);
                    for t in 0..m {
                        let ip = input.offset((t as isize) * (ncols as isize));
                        let op = output.offset((t as isize) * (nrows as isize));
                        // ESIMD SOA clone — same ISA as AOS `laiath_esimd_dequant_matvec_q6_k`.
                        // Default role: the role-free entry, unchanged; the llama lm_head role: the _ex entry.
                        let rc = if role == laiath_kernels::dequant::Q6kM1Role::Default {
                            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                                ip, op, nrows, ncols)
                        } else {
                            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(
                                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                                ip, op, nrows, ncols, role.flags())
                        };
                        if rc != 0 { rc_total = rc; break; }
                    }
                }
                KQuantSoa::Q8_0 { scales, values } if dtype == 8 && gate_q8_0 => {
                    used_soa = true;
                    let stats_t0 = q8_shape_stats_begin(m, _gpu);
                    // Qwen4 small-m: one m-row launch, bit-equal to the row loop below (per-shape tile table).
                    let one_launch = match q8_mgrid_small_m_tm(nrows, ncols, m) {
                        Some(tm) if qwen4moe_active() && q8_smallm_mgrid_on() => {
                            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
                                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m, tm);
                            if rc == 0 {
                                mgrid_print_once(format!("q8 {nrows}x{ncols}"),
                                    &format!("[prefill-q8-mgrid] used shape={nrows}x{ncols} tm={tm} m={m}"));
                            }
                            rc == 0
                        }
                        _ => false,
                    };
                    if !one_launch {
                    crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_soa_kq_q8_0", m as usize);
                    for t in 0..m {
                        let ip = input.offset((t as isize) * (ncols as isize));
                        let op = output.offset((t as isize) * (nrows as isize));
                        // AOS-parity ESIMD SOA — bit-identical to
                        // `laiath_esimd_dequant_matvec_q8_0` (scalar `sum`,
                        // no rotating accumulators). The existing
                        // `laiath_esimd_dequant_matvec_q8_0_soa` variant
                        // uses 8 rotating partials + 2-block unroll and
                        // is NOT bit-identical to AOS (~5e-6 drift) —
                        // enough to collapse MTP accept rate.
                        let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                            scales.as_ptr(), values.as_ptr(),
                            ip, op, nrows, ncols);
                        if rc != 0 { rc_total = rc; break; }
                    }
                    }
                    q8_shape_stats_end(stats_t0, nrows, ncols, m, if one_launch { "routed" } else { "rowloop" }, _gpu);
                }
                _ => {}
            }
            if used_soa && rc_total == 0 {
                // Optional bit-level validation vs the AOS reference kernel.
                // Enable with LAIATH_DBG_AOSPARITY=1 — runs AOS into a shadow
                // buffer and reports the element-wise max|diff|. Used to
                // establish which dtypes have compiler-identical output
                // (Q4_K, Q5_K: 0 diff; Q6_K, Q8_0: ~5e-6 max|d|, defaults off).
                if laiath_diag::diag_env!("LAIATH_DBG_AOSPARITY").is_ok() {
                    let nel = (m as usize) * (nrows as usize);
                    if let Ok(aos_ref) = _gpu.alloc::<f32>(nel) {
                        _gpu.sync();
                        let mut h_soa = vec![0f32; nel];
                        h_soa.copy_from_slice(std::slice::from_raw_parts(output, nel));
                        crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_soa_kq_aosparity_ref", m as usize);
                        for t in 0..m {
                            let ip = input.offset((t as isize) * (ncols as isize));
                            let op = aos_ref.as_mut_ptr().offset((t as isize) * (nrows as isize));
                            let _ = (super::kernels::lookup_quant(dtype).matvec)(
                                packed, soa, ip, op, nrows, ncols);
                        }
                        _gpu.sync();
                        let mut h_aos = vec![0f32; nel];
                        h_aos.copy_from_slice(std::slice::from_raw_parts(aos_ref.as_ptr(), nel));
                        let mut n_neq = 0usize;
                        let mut mx = 0f32;
                        let mut first_bad = usize::MAX;
                        for i in 0..nel {
                            if h_soa[i] != h_aos[i] {
                                if first_bad == usize::MAX { first_bad = i; }
                                n_neq += 1;
                                let d = (h_soa[i] - h_aos[i]).abs();
                                if d > mx { mx = d; }
                            }
                        }
                        eprintln!("[aosparity-diff] dtype={dtype} m={m} nrows={nrows} ncols={ncols} n_bitneq={n_neq}/{nel} max|d|={:.6e}", mx);
                        if first_bad != usize::MAX {
                            let t_bad = first_bad / (nrows as usize);
                            let n_bad = first_bad % (nrows as usize);
                            eprintln!("[aosparity-first] dtype={dtype} t={t_bad} row={n_bad} soa={:.9e} (0x{:08x}) aos={:.9e} (0x{:08x})",
                                h_soa[first_bad], h_soa[first_bad].to_bits(),
                                h_aos[first_bad], h_aos[first_bad].to_bits());
                        }
                    }
                }
                return 0;
            }
        }
    }

    // Fallback: per-token f32 path (bit-identical to pre-batching code).
    iq_loop_echo(dtype, m, 0, nrows, ncols, 0);
    crate::model::forward::qwen4moe_verify_rule::note_scoped_rowloop("utils_soa_kq_fallback_f32", m as usize);
    let stats_t0 = if dtype == 8 { q8_shape_stats_begin(m, _gpu) } else { None };
    for t in 0..m {
        let ip = input.offset((t as isize) * (ncols as isize));
        let op = output.offset((t as isize) * (nrows as isize));
        let rc = (super::kernels::lookup_quant(dtype).matvec)(
            packed, soa, ip, op, nrows, ncols);
        if rc != 0 { return rc; }
    }
    q8_shape_stats_end(stats_t0, nrows, ncols, m, "fallback_f32", _gpu);
    0
}

/// The Q8_0 SOA (scales, values) views of a dense tensor: the `KQuantSoa::Q8_0`
/// views or, with no K-quant views, the 2-view SOA tuple.
#[cfg(feature = "sycl")]
fn g4_q8_views<'a>(
    soa: &'a Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &'a Option<super::weights::KQuantSoa>,
) -> Option<(&'a DeviceView<u8>, &'a DeviceView<u8>)> {
    use super::weights::KQuantSoa;
    match kq_soa {
        Some(KQuantSoa::Q8_0 { scales, values }) => Some((scales, values)),
        Some(_) => None,
        None => soa.as_ref().map(|(scales, values)| (scales, values)),
    }
}

/// The dense matvec of a [`G4BatchScope`]: one m-grid launch, or one printed line,
/// a counter bump and a non-zero rc. The m-grid gate env knobs do not apply.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
unsafe fn g4_batch_matvec(
    route: Route,
    dtype: u32,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    let views = g4_q8_views(soa, kq_soa);
    let miss = match (route, views) {
        (Route::Mgrid(_), Some((scales, values))) => {
            if g4_q8_verify_gemv_enabled() {
                let rc = laiath_kernels::dequant::laiath_q8_0_soa_f32in_m_verify_gemv(
                    scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m);
                if rc == 0 { return 0; }
            }
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(
                scales.as_ptr(), values.as_ptr(), input, output, nrows, ncols, m);
            if rc == 0 { return 0; }
            MgridMiss::Rc(rc)
        }
        _ if m < 1 => MgridMiss::M,
        _ if dtype != 8 => MgridMiss::Dtype,
        _ => MgridMiss::KqSoa,
    };
    G4_BATCH_ROWLOOP_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    eprintln!("[g4_batch] mgrid miss dtype={dtype} nrows={nrows} ncols={ncols} m={m} reason={}",
        mgrid_reason(&miss));
    match miss { MgridMiss::Rc(rc) => rc, _ => -4 }
}

/// `LAIATH_QWEN4_SMALLM_SHAPE_STATS=1` (diagnostic, off by default; needs a `diagnostics` build): for a
/// Qwen4 process, the Q8_0 GEMV calls at m in 2..=64 reaching the dense dispatch are counted per
/// (nrows, ncols, arm, m bin) with a `gpu.sync()`-bracketed wall time; a background thread prints the
/// cumulative table (`[q8-shape-stats]` lines) every 3 s while it changed. The syncs perturb latency, so
/// a run with the variable set is not a latency measurement.
#[cfg(feature = "sycl")]
fn q8_shape_stats_on() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| laiath_diag::diag_env!("LAIATH_QWEN4_SMALLM_SHAPE_STATS").ok().as_deref() == Some("1"))
}

/// Key: (nrows, ncols, arm, m-bin upper edge); value: (calls, wall ms, sum of m).
#[cfg(feature = "sycl")]
type Q8ShapeStatsMap = std::collections::HashMap<(i32, i32, &'static str, i32), (u64, f64, u64)>;

#[cfg(feature = "sycl")]
fn q8_shape_stats_map() -> &'static std::sync::Mutex<(Q8ShapeStatsMap, u64)> {
    static MAP: std::sync::OnceLock<std::sync::Mutex<(Q8ShapeStatsMap, u64)>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        std::thread::spawn(|| {
            let mut last = 0u64;
            let mut snap = 0u64;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(3));
                let Ok(g) = q8_shape_stats_map().lock() else { return };
                if g.1 == last { continue; }
                last = g.1;
                snap += 1;
                let mut rows: Vec<_> = g.0.iter().collect();
                rows.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap_or(std::cmp::Ordering::Equal));
                let tot_ms: f64 = rows.iter().map(|r| r.1 .1).sum();
                eprintln!("[q8-shape-stats] snap={snap} calls={} ms={tot_ms:.3}", g.1);
                for ((r, c, arm, mb), (n, ms, msum)) in rows {
                    eprintln!("[q8-shape-stats] snap={snap} shape={r}x{c} arm={arm} mbin_le={mb} calls={n} ms={ms:.3} mean_m={:.2}",
                        *msum as f64 / (*n).max(1) as f64);
                }
            }
        });
        std::sync::Mutex::new((Q8ShapeStatsMap::new(), 0))
    })
}

#[cfg(feature = "sycl")]
fn q8_shape_stats_begin(m: i32, gpu: &laiath_kernels::gpu::GpuDevice) -> Option<std::time::Instant> {
    if !(2..=64).contains(&m) || !qwen4moe_active() || !q8_shape_stats_on() { return None; }
    gpu.sync();
    Some(std::time::Instant::now())
}

#[cfg(feature = "sycl")]
fn q8_shape_stats_end(t0: Option<std::time::Instant>, nrows: i32, ncols: i32, m: i32, arm: &'static str,
    gpu: &laiath_kernels::gpu::GpuDevice) {
    let Some(t0) = t0 else { return };
    gpu.sync();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let mb = match m { 2..=4 => 4, 5..=8 => 8, 9..=16 => 16, 17..=32 => 32, _ => 64 };
    if let Ok(mut g) = q8_shape_stats_map().lock() {
        let e = g.0.entry((nrows, ncols, arm, mb)).or_insert((0, 0.0, 0));
        e.0 += 1;
        e.1 += ms;
        e.2 += m as u64;
        g.1 += 1;
    }
}

/// WP-PF4: the MiniCPM5 prefill sites that route through one m-grid GEMV launch.
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MgridSite { ShexpGate, ShexpUp, ShexpDown, DenseDown, AttnQ, AttnGate, AttnK, AttnV, AttnO }

#[cfg(any(feature = "sycl", test))]
impl MgridSite {
    fn name(self) -> &'static str {
        match self {
            MgridSite::ShexpGate => "shexp_gate",
            MgridSite::ShexpUp => "shexp_up",
            MgridSite::ShexpDown => "shexp_down",
            MgridSite::DenseDown => "dense_down",
            MgridSite::AttnQ => "attn_q",
            MgridSite::AttnGate => "attn_gate",
            MgridSite::AttnK => "attn_k",
            MgridSite::AttnV => "attn_v",
            MgridSite::AttnO => "attn_o",
        }
    }
}

/// Why the m-grid helper did not take a call (caller then runs today's per-token call).
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MgridMiss { Gate, M, Dtype, KqSoa, SoaEnv, Rc(i32) }

#[cfg(any(feature = "sycl", test))]
fn mgrid_dtype_name(dtype: u32) -> &'static str {
    match dtype { 12 => "q4_k", 14 => "q6_k", _ => "other" }
}

#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn mgrid_reason(miss: &MgridMiss) -> &'static str {
    match miss {
        MgridMiss::Gate => "gate",
        MgridMiss::M => "m",
        MgridMiss::Dtype => "dtype",
        MgridMiss::KqSoa => "kq_soa",
        MgridMiss::SoaEnv => "soa_env",
        MgridMiss::Rc(_) => "rc",
    }
}

/// `[prefill-mgrid] used site=<s> dtype=<q4_k|q6_k> m=<m>`.
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
pub(crate) fn mgrid_used_line(site: MgridSite, dtype: u32, m: i32) -> String {
    format!("[prefill-mgrid] used site={} dtype={} m={}", site.name(), mgrid_dtype_name(dtype), m)
}

/// Fallback line for a miss; `None` for the silent `Gate` and `M` misses.
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
pub(crate) fn mgrid_fallback_line(site: MgridSite, dtype: u32, miss: &MgridMiss) -> Option<String> {
    if matches!(miss, MgridMiss::Gate | MgridMiss::M) { return None; }
    let rc = match miss { MgridMiss::Rc(r) => r.to_string(), _ => "none".to_string() };
    Some(format!("[prefill-mgrid] fallback site={} dtype={} reason={} rc={}",
        site.name(), mgrid_dtype_name(dtype), mgrid_reason(miss), rc))
}

/// `LAIATH_MC5_PF4_OFF=1` turns the m-grid route off.
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
pub(crate) fn pf4_off_parse(s: Option<&str>) -> bool { s == Some("1") }

#[cfg(feature = "sycl")]
fn pf4_route_on() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        let off = pf4_off_parse(std::env::var("LAIATH_MC5_PF4_OFF").ok().as_deref());
        if off { eprintln!("[prefill-mgrid] route=off reason=env"); } else { eprintln!("[prefill-mgrid] route=on"); }
        !off
    })
}

static QWEN4MOE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Marks this process as serving a Qwen4-35B-A3B (`ModelArch::Qwen4Moe`) model; set once at model load.
#[allow(dead_code)]
pub(crate) fn set_qwen4moe_active() {
    QWEN4MOE_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn qwen4moe_active() -> bool {
    QWEN4MOE_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Smallest m served by the Q8_0 m-row kernel route (`q8_mgrid_small_m_tm`). Below m = 16 (verify
/// widths m = 2..8) the listed TMs run 0.70-0.84x of the row loop on several shapes, so those m keep the
/// row loop.
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
pub(crate) const Q8_MGRID_MIN_M: i32 = 16;

/// Tile size TM of the one-launch Q8_0 m-row kernel (`..._esimd_m_sweep`) for a Qwen4 dense linear
/// `nrows x ncols` at `m` in `Q8_MGRID_MIN_M..=64`; `None` keeps the per-row loop. The kernel is
/// bit-identical to the row loop at every m in 2..=64 and every TM on each listed shape (bench
/// `qwen4_q8_mgrid_bench`); a shape is listed when the chosen TM is at least 1.1x faster than the row loop
/// at m = 27 and m = 46. Inside a `Qwen4SmallmPrefill` scope at m >= `LAIATH_QWEN4_SMALLM_ONEDNN`
/// (default 10) the oneDNN arm runs first, so this route serves Qwen4 m 16..64 outside that scope
/// (verify, MTP/DFlash2) and inside it only with the knob `0` or above m. 2048x4096 (1.00x / 1.03x at its
/// best TM 16) and unmeasured shapes are not listed. 12288x2048, 64x2048, 8192x256 and 260x8192 were not
/// seen in the DFlash2 profile run but are kept (other Qwen4 profiles were not measured).
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
pub(crate) fn q8_mgrid_small_m_tm(nrows: i32, ncols: i32, m: i32) -> Option<i32> {
    if !(Q8_MGRID_MIN_M..=64).contains(&m) { return None; }
    match (nrows, ncols) {
        (2048, 512) | (8192, 256) => Some(16),
        (8192, 2048) | (4096, 2048) | (12288, 2048) => Some(8),
        (512, 2048) => Some(4),
        (32, 2048) | (64, 2048) | (260, 8192) => Some(1),
        _ => None,
    }
}

/// `LAIATH_QWEN4_SMALLM_MGRID=0` turns the Qwen4 small-m Q8_0 m-row route off (default on).
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
pub(crate) fn q8_smallm_mgrid_parse(s: Option<&str>) -> bool { s != Some("0") }

#[cfg(feature = "sycl")]
fn q8_smallm_mgrid_on() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| q8_smallm_mgrid_parse(std::env::var("LAIATH_QWEN4_SMALLM_MGRID").ok().as_deref()))
}

/// Print `line` once per `key` for the process.
#[cfg(feature = "sycl")]
fn mgrid_print_once(key: String, line: &str) {
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = std::sync::OnceLock::new();
    let set = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let first = set.lock().map(|mut g| g.insert(key)).unwrap_or(false);
    if first { eprintln!("{line}"); }
}

/// One m-grid launch or the reason it did not happen (nothing is written on a miss).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mgrid_try(
    _site: MgridSite,
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> Result<(), MgridMiss> {
    use super::weights::KQuantSoa;
    if !pf4_route_on() { return Err(MgridMiss::Gate); }
    if m < 2 { return Err(MgridMiss::M); }
    if dtype != 12 && dtype != 14 { return Err(MgridMiss::Dtype); }
    let ok_variant = match (dtype, kq_soa) {
        (12, Some(KQuantSoa::Q4K { .. })) | (14, Some(KQuantSoa::Q6K { .. })) => true,
        _ => false,
    };
    if !ok_variant { return Err(MgridMiss::KqSoa); }
    // Same parse as the SOA per-token arm in `quant_matvec_batched_soa_kq_no_onednn`.
    let enable_soa_kq = std::env::var("LAIATH_PREFILL_SOA_KQ").ok().as_deref() != Some("0");
    let gate_dt = if dtype == 12 {
        std::env::var("LAIATH_PREFILL_SOA_KQ_Q4K").ok().as_deref() != Some("0")
    } else {
        std::env::var("LAIATH_PREFILL_SOA_KQ_Q6K").ok().as_deref() != Some("0")
    };
    if !(enable_soa_kq && gate_dt) { return Err(MgridMiss::SoaEnv); }
    let rc = match kq_soa {
        Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => laiath_kernels::dequant::laiath_dequant_matvec_q4_k_soa_aosparity_m(
            d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(), input, output, nrows, ncols, m),
        Some(KQuantSoa::Q6K { ql, qh, scales, d }) => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(
            ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(), input, output, nrows, ncols, m),
        _ => return Err(MgridMiss::KqSoa),
    };
    if rc != 0 { return Err(MgridMiss::Rc(rc)); }
    Ok(())
}

/// WP-PF4 helper: true when one m-grid launch produced `output` ([m, nrows]);
/// false (nothing written) means the caller runs today's per-token call unchanged.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quant_matvec_mgrid_f32(
    site: MgridSite,
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input: *const f32, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> bool {
    match mgrid_try(site, dtype, kq_soa, input, output, nrows, ncols, m) {
        Ok(()) => {
            mgrid_print_once(format!("u {} {}", site.name(), mgrid_dtype_name(dtype)), &mgrid_used_line(site, dtype, m));
            true
        }
        Err(miss) => {
            if let Some(line) = mgrid_fallback_line(site, dtype, &miss) {
                mgrid_print_once(format!("f {} {}", site.name(), mgrid_reason(&miss)), &line);
            }
            false
        }
    }
}

#[cfg(test)]
mod g4_batch_scope_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mgrid_scope_route_table() {
        for m in 1..=64 {
            // Both Q8_0 views: the KQuantSoa::Q8_0 variant and the bare SOA tuple.
            assert_eq!(mgrid_scope_route(8, Some(KqKind::Q8_0), false, m, true), Route::Mgrid(8), "m={m}");
            assert_eq!(mgrid_scope_route(8, None, true, m, true), Route::Mgrid(8), "m={m}");
        }
        assert_eq!(mgrid_scope_route(12, Some(KqKind::Q4K), false, 4, true), Route::Refuse);
        assert_eq!(mgrid_scope_route(14, Some(KqKind::Q6K), true, 1, true), Route::Refuse);
        assert_eq!(mgrid_scope_route(2, None, true, 8, true), Route::Refuse);
        assert_eq!(mgrid_scope_route(8, Some(KqKind::Q4K), true, 4, true), Route::Refuse);
        assert_eq!(mgrid_scope_route(8, None, false, 4, true), Route::Refuse);
        assert_eq!(mgrid_scope_route(8, None, true, 0, true), Route::Refuse);
        for dtype in [2, 8, 12, 14] {
            assert_eq!(mgrid_scope_route(dtype, None, true, 4, false), Route::Legacy);
        }
        assert_eq!(mgrid_scope_route(8, Some(KqKind::Q8_0), false, 1, false), Route::Legacy);
    }
}

#[cfg(test)]
mod q8_mgrid_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q8_mgrid_tm_table() {
        for (nr, nc, tm) in [
            (2048, 512, 16), (8192, 256, 16), (8192, 2048, 8), (4096, 2048, 8), (12288, 2048, 8),
            (512, 2048, 4), (32, 2048, 1), (64, 2048, 1), (260, 8192, 1),
        ] {
            for m in [16, 27, 46, 64] {
                assert_eq!(q8_mgrid_small_m_tm(nr, nc, m), Some(tm), "{nr}x{nc} m={m}");
            }
            for m in 2..Q8_MGRID_MIN_M {
                assert_eq!(q8_mgrid_small_m_tm(nr, nc, m), None, "{nr}x{nc} m={m}");
            }
        }
        for (nr, nc) in [(2048, 4096), (4096, 4096), (1, 1)] {
            assert_eq!(q8_mgrid_small_m_tm(nr, nc, 32), None, "{nr}x{nc}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q8_mgrid_m_range_and_env() {
        for m in [i32::MIN, -1, 0, 1, 65, 128, i32::MAX] {
            assert_eq!(q8_mgrid_small_m_tm(512, 2048, m), None, "m={m}");
        }
        assert_eq!(Q8_MGRID_MIN_M, 16);
        assert_eq!(q8_mgrid_small_m_tm(512, 2048, 15), None);
        assert_eq!(q8_mgrid_small_m_tm(512, 2048, 16), Some(4));
        assert_eq!(q8_mgrid_small_m_tm(512, 2048, 64), Some(4));
        assert!(q8_smallm_mgrid_parse(None));
        assert!(q8_smallm_mgrid_parse(Some("1")));
        assert!(!q8_smallm_mgrid_parse(Some("0")));
    }

    /// Qwen4 small-m prefill oneDNN route: env parse and the row gate truth table. Outside the scope (and inside
    /// a row-invariant scope) the gate is exactly the old `m > 64`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_smallm_onednn_gate() {
        let d = QWEN4_SMALLM_ONEDNN_DEFAULT_MIN_M;
        assert_eq!(d, 10);
        assert_eq!(qwen4_smallm_onednn_parse(None), Some(d));
        assert_eq!(qwen4_smallm_onednn_parse(Some("")), Some(d));
        assert_eq!(qwen4_smallm_onednn_parse(Some("0")), None);
        assert_eq!(qwen4_smallm_onednn_parse(Some("16")), Some(16));
        assert_eq!(qwen4_smallm_onednn_parse(Some(" 2 ")), Some(2));
        assert_eq!(qwen4_smallm_onednn_parse(Some("x")), Some(d));
        assert_eq!(qwen4_smallm_onednn_parse(Some("-3")), Some(d));
        for m in [0usize, 1, 9, 10, 32, 64, 65, 4096] {
            let old = m > 64;
            // No scope, or a row-invariant scope, or the knob off: the old gate.
            assert_eq!(prefill_onednn_rows_with(m, false, false, Some(d)), old, "m={m} no scope");
            assert_eq!(prefill_onednn_rows_with(m, true, true, Some(d)), old, "m={m} RI");
            assert_eq!(prefill_onednn_rows_with(m, true, false, None), old, "m={m} off");
            // Scope live: m >= min m also takes the arms.
            assert_eq!(prefill_onednn_rows_with(m, true, false, Some(d)), m >= d, "m={m} scope");
        }
        assert!(prefill_onednn_rows_with(2, true, false, Some(2)));
        assert!(!prefill_onednn_rows_with(1, true, false, Some(2)));
        // The thread-local scope nests and restores; this test thread starts outside it.
        assert!(!prefill_onednn_rows(32));
        {
            let _g = Qwen4SmallmPrefill::enter();
            {
                let _ri = RowInvariantMultiM::enter();
                assert!(!prefill_onednn_rows(32), "RI wins inside the scope");
            }
            if qwen4_smallm_onednn_min_m().is_some_and(|n| n <= 32) {
                assert!(prefill_onednn_rows(32));
                assert!(prefill_onednn_rows_i32(32));
            }
            assert!(!prefill_onednn_rows_i32(-5));
        }
        assert!(!prefill_onednn_rows(32), "scope restored on drop");
        assert!(prefill_onednn_rows_i32(65));
    }
}

#[cfg(test)]
mod pf4_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf4_off_parse_cases() {
        assert!(!pf4_off_parse(None));
        assert!(pf4_off_parse(Some("1")));
        assert!(!pf4_off_parse(Some("0")));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf4_mgrid_lines_cases() {
        use MgridMiss::*;
        use MgridSite::*;
        assert_eq!(mgrid_used_line(DenseDown, 14, 512), "[prefill-mgrid] used site=dense_down dtype=q6_k m=512");
        assert_eq!(mgrid_fallback_line(ShexpDown, 12, &Rc(-3)).as_deref(),
            Some("[prefill-mgrid] fallback site=shexp_down dtype=q4_k reason=rc rc=-3"));
        assert_eq!(mgrid_fallback_line(ShexpUp, 12, &KqSoa).as_deref(),
            Some("[prefill-mgrid] fallback site=shexp_up dtype=q4_k reason=kq_soa rc=none"));
        assert_eq!(mgrid_fallback_line(ShexpGate, 12, &SoaEnv).as_deref(),
            Some("[prefill-mgrid] fallback site=shexp_gate dtype=q4_k reason=soa_env rc=none"));
        assert_eq!(mgrid_fallback_line(DenseDown, 8, &Dtype).as_deref(),
            Some("[prefill-mgrid] fallback site=dense_down dtype=other reason=dtype rc=none"));
        assert_eq!(mgrid_fallback_line(DenseDown, 14, &Gate), None);
        assert_eq!(mgrid_fallback_line(DenseDown, 14, &M), None);
        let pairs = [(ShexpGate, 12u32), (ShexpUp, 12), (ShexpDown, 12), (ShexpDown, 14), (DenseDown, 14),
            (AttnQ, 12u32), (AttnGate, 12), (AttnK, 12), (AttnV, 12), (AttnV, 14), (AttnO, 12)];
        let misses = [Dtype, KqSoa, SoaEnv, Rc(-1)];
        for (s, d) in pairs {
            let used = mgrid_used_line(s, d, 65);
            let prefix = format!("[prefill-mgrid] used site={} dtype={}", s.name(), mgrid_dtype_name(d));
            assert!(used.starts_with(&prefix), "{used}");
            for ms in &misses {
                let fb = mgrid_fallback_line(s, d, ms).unwrap();
                assert!(!fb.starts_with("[prefill-mgrid] used"), "{fb}");
                assert!(fb.starts_with(&format!("[prefill-mgrid] fallback site={}", s.name())), "{fb}");
            }
        }
    }
}

/// Round-19A.2 — same as `quant_matvec_batched_soa_kq` but with an optional
/// bf16-input fast-path. When `input_bf16` is `Some` AND m > 64 AND a
/// bf16-input prefill_dense oneDNN FFI exists for the given dtype/SOA,
/// dispatches the bf16-input variant (skipping the internal f32→bf16
/// staging the `_f32in` variant performs each call). On any rc != 0 the
/// bf16 path silently falls through to the existing `_f32in` path
/// (`quant_matvec_batched_soa_kq`) — which is bit-identical because the
/// f32 input was pre-rounded to bf16 by `bf16_act::maybe_roundtrip` and
/// the bf16 shadow is the high-16 bits of that rounded f32, exactly what
/// the `_f32in` variant's internal staging produces.
///
/// Used by GDN attn_qkv/gate, FA Q+gate/K/V, MoE shared-expert gate/up/down
/// to consume the `scratch_bf16` / `scratch2_bf16` shadow buffers populated
/// by Round-17 instead of restaging f32→bf16 inside every FFI call.
///
/// Gate: `LAIATH_PREFILL_M64_BF16IN=0` falls back to the `_f32in` path
/// even when `input_bf16` is provided. Default ON.
#[cfg(feature = "sycl")]
pub(crate) unsafe fn quant_matvec_batched_soa_kq_bf16in(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input_bf16: Option<*const u16>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    gpu: &laiath_kernels::gpu::GpuDevice,
) -> i32 {
    quant_matvec_batched_soa_kq_bf16in_g(
        dtype, packed, soa, kq_soa, input_bf16, input, output, m, nrows, ncols, gpu, 0)
}

/// `quant_matvec_batched_soa_kq_bf16in` with the fixed row `grain` (C-GRAIN-ALL, plan §18.22):
/// `kq_grain_arm` sends Q6_K / Q8_0 at m > 1 to the KD-18 entry at that grain, no env gate, no
/// m > 64 test, no fallback (a non-zero rc is returned). Otherwise the legacy body.
#[cfg(feature = "sycl")]
pub(crate) unsafe fn quant_matvec_batched_soa_kq_bf16in_g(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input_bf16: Option<*const u16>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    gpu: &laiath_kernels::gpu::GpuDevice,
    grain: i32,
) -> i32 {
    if kq_grain_arm(dtype, m, grain) {
        let Some(in_bf16) = input_bf16 else {
            return quant_matvec_batched_soa_kq_g(
                dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu, grain);
        };
        use super::weights::KQuantSoa;
        let rc = match (dtype, kq_soa) {
            (14, Some(KQuantSoa::Q6K { ql, qh, scales, d })) => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q6_k(
                    ql.as_ptr(), qh.as_ptr(),
                    scales.as_ptr() as *const i8,
                    d.as_ptr() as *const u16,
                    in_bf16, output, m, nrows, ncols, grain)
            }
            (8, Some(KQuantSoa::Q8_0 { scales, values })) => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0(
                    scales.as_ptr() as *const u16,
                    values.as_ptr() as *const i8,
                    in_bf16, output, m, nrows, ncols, grain)
            }
            // No bf16-in entry for this layout: the f32 grain arm decides (pair-only Q8_0) or
            // returns 2 loudly.
            _ => return quant_matvec_batched_soa_kq_g(
                dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu, grain),
        };
        if rc == 0 { kq_echo_once(dtype, grain); }
        return rc;
    }
    if let Some(in_bf16) = input_bf16 {
        if prefill_bf16in_try(dtype, soa, kq_soa, in_bf16, output, m, nrows, ncols) {
            return 0;
        }
    }
    // Fall through: the existing f32-input dispatcher (which itself
    // dispatches `_f32in` oneDNN FFIs for m>64, then SOA-aosparity, then
    // per-token AOS). Bit-identical to the pre-Round-19A.2 behavior.
    quant_matvec_batched_soa_kq_g(
        dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu, grain)
}

/// Pure gate of the bf16-in oneDNN prefill dispatch: the exact conditions of
/// the body of [`prefill_bf16in_try`] (m > 64, the two global env gates, and a
/// Q4_0 SOA or K-quant/Q8_0 SOA match with its own env gate). `kq_kind` is the
/// dtype code of the `KQuantSoa` variant (12/13/14/8) or `None`.
/// `getenv` is injected so the test needs no process env.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn bf16in_gate_open(
    dtype: u32,
    soa_present: bool,
    kq_kind: Option<u32>,
    m: i32,
    getenv: &dyn Fn(&str) -> Option<String>,
) -> bool {
    let on = |k: &str| getenv(k).as_deref() != Some("0");
    if !(prefill_onednn_rows_i32(m) && on("LAIATH_PREFILL_M64_ONEDNN") && on("LAIATH_PREFILL_M64_BF16IN")) {
        return false;
    }
    if dtype == 2 && soa_present && on("LAIATH_PREFILL_M64_ONEDNN_Q4_0") {
        return true;
    }
    match (dtype, kq_kind) {
        (12, Some(12)) => on("LAIATH_PREFILL_M64_ONEDNN_Q4K"),
        (13, Some(13)) => on("LAIATH_PREFILL_M64_ONEDNN_Q5K"),
        (14, Some(14)) => on("LAIATH_PREFILL_M64_ONEDNN_Q6K"),
        (8, Some(8)) => on("LAIATH_PREFILL_M64_ONEDNN_Q8_0"),
        _ => false,
    }
}

/// True when [`quant_matvec_batched_soa_kq_bf16in`] would attempt the bf16-in
/// oneDNN FFI for this weight (the FFI can still return non-zero).
#[cfg(feature = "sycl")]
pub(crate) fn prefill_bf16in_will_dispatch(
    dtype: u32,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    m: i32,
) -> bool {
    use super::weights::KQuantSoa;
    let kq_kind = kq_soa.as_ref().map(|k| match k {
        KQuantSoa::Q4K { .. } => 12,
        KQuantSoa::Q5K { .. } => 13,
        KQuantSoa::Q6K { .. } => 14,
        KQuantSoa::Q8_0 { .. } => 8,
    });
    bf16in_gate_open(dtype, soa.is_some(), kq_kind, m, &|k| std::env::var(k).ok())
}

/// The bf16-in oneDNN attempt of [`quant_matvec_batched_soa_kq_bf16in`]:
/// `true` when an FFI ran and returned 0 (output written), `false` when the
/// caller must take the f32-input path (which reads the f32 input buffer).
#[cfg(feature = "sycl")]
pub(crate) unsafe fn prefill_bf16in_try(
    dtype: u32,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<super::weights::KQuantSoa>,
    in_bf16: *const u16,
    output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> bool {
    {
        if prefill_onednn_rows_i32(m)
            && std::env::var("LAIATH_PREFILL_M64_ONEDNN").ok().as_deref() != Some("0")
            && std::env::var("LAIATH_PREFILL_M64_BF16IN").ok().as_deref() != Some("0")
        {
            // Q4_0: native bf16-in FFI (no internal staging).
            let gate_q4_0 = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q4_0").ok().as_deref() != Some("0");
            if gate_q4_0 && dtype == 2 {
                if let Some((scales, qs)) = soa {
                    let rc = laiath_kernels::onednn::laiath_onednn_prefill_dense_q4_0(
                        scales.as_ptr() as *const u16,
                        qs.as_ptr(),
                        in_bf16, output, m, nrows, ncols);
                    if rc == 0 { return true; }
                    eprintln!("[LAIATH] prefill_dense_q4_0 (bf16in) oneDNN rc={rc} m={m} nrows={nrows} ncols={ncols}, falling through to f32in");
                }
            }
            // K-quants + Q8_0: native bf16-in FFIs.
            if let Some(kq) = kq_soa {
                use super::weights::KQuantSoa;
                let gate_q4k  = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q4K").ok().as_deref()  != Some("0");
                let gate_q5k  = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q5K").ok().as_deref()  != Some("0");
                let gate_q6k  = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q6K").ok().as_deref()  != Some("0");
                let gate_q8_0 = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q8_0").ok().as_deref() != Some("0");
                let rc: i32 = match (dtype, kq) {
                    (12, KQuantSoa::Q4K { d, dmin, scales, qs }) if gate_q4k => {
                        laiath_kernels::onednn::laiath_onednn_prefill_dense_q4_k(
                            d.as_ptr() as *const u16,
                            dmin.as_ptr() as *const u16,
                            scales.as_ptr(), qs.as_ptr(),
                            in_bf16, output, m, nrows, ncols)
                    }
                    (13, KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if gate_q5k => {
                        laiath_kernels::onednn::laiath_onednn_prefill_dense_q5_k(
                            d.as_ptr() as *const u16,
                            dmin.as_ptr() as *const u16,
                            scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                            in_bf16, output, m, nrows, ncols)
                    }
                    (14, KQuantSoa::Q6K { ql, qh, scales, d }) if gate_q6k => {
                        laiath_kernels::onednn::laiath_onednn_prefill_dense_q6_k(
                            ql.as_ptr(), qh.as_ptr(),
                            scales.as_ptr() as *const i8,
                            d.as_ptr() as *const u16,
                            in_bf16, output, m, nrows, ncols, 0)
                    }
                    (8, KQuantSoa::Q8_0 { scales, values }) if gate_q8_0 => {
                        laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0(
                            scales.as_ptr() as *const u16,
                            values.as_ptr() as *const i8,
                            in_bf16, output, m, nrows, ncols, 0)
                    }
                    _ => 1, // no match -> fall through to f32in
                };
                if rc == 0 { kq_echo_once(dtype, 0); return true; }
                if rc < 0 {
                    eprintln!("[LAIATH] prefill_dense (bf16in) oneDNN rc={rc} dtype={dtype} m={m} nrows={nrows} ncols={ncols}, falling through to f32in");
                }
            }
        }
    }
    false
}

#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn quant_matvec_batched_soa_kq_bf16out(
    dtype: u32,
    kq_soa: &Option<super::weights::KQuantSoa>,
    input_bf16: *const u16, output_bf16: *mut u16,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    if !prefill_onednn_rows_i32(m)
        || std::env::var("LAIATH_PREFILL_M64_ONEDNN").ok().as_deref() == Some("0")
    {
        return -1;
    }
    if let Some(kq) = kq_soa {
        use super::weights::KQuantSoa;
        let gate_q4k  = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q4K").ok().as_deref()  != Some("0");
        let gate_q5k  = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q5K").ok().as_deref()  != Some("0");
        let gate_q6k  = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q6K").ok().as_deref()  != Some("0");
        let gate_q8_0 = std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q8_0").ok().as_deref() != Some("0");
        let rc: i32 = match (dtype, kq) {
            (12, KQuantSoa::Q4K { d, dmin, scales, qs }) if gate_q4k => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q4_k_bf16out(
                    d.as_ptr() as *const u16,
                    dmin.as_ptr() as *const u16,
                    scales.as_ptr(), qs.as_ptr(),
                    input_bf16, output_bf16, m, nrows, ncols)
            }
            (13, KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if gate_q5k => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q5_k_bf16out(
                    d.as_ptr() as *const u16,
                    dmin.as_ptr() as *const u16,
                    scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                    input_bf16, output_bf16, m, nrows, ncols)
            }
            (14, KQuantSoa::Q6K { ql, qh, scales, d }) if gate_q6k => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q6_k_bf16out(
                    ql.as_ptr(), qh.as_ptr(),
                    scales.as_ptr() as *const i8,
                    d.as_ptr() as *const u16,
                    input_bf16, output_bf16, m, nrows, ncols)
            }
            (8, KQuantSoa::Q8_0 { scales, values }) if gate_q8_0 => {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_bf16out(
                    scales.as_ptr() as *const u16,
                    values.as_ptr() as *const i8,
                    input_bf16, output_bf16, m, nrows, ncols)
            }
            _ => -1, // no match -> caller falls back to f32-out + sync_to_bf16
        };
        if rc == 0 { kq_echo_once(dtype, 0); }
        return rc;
    }
    -1
}


#[cfg(feature = "sycl")]
#[inline]
pub(crate) unsafe fn dequant_matvec_by_dtype_raw(
    dtype: u32,
    weight: *const u8,
    input: *const f32,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
) -> i32 {
    use laiath_kernels::dequant_q4_0 as dequant;
    match dtype {
        2  => dequant::laiath_esimd_dequant_matvec_q4_0(weight, input, output, nrows, ncols),
        8  => dequant::laiath_esimd_dequant_matvec_q8_0(weight, input, output, nrows, ncols),
        12 => dequant::laiath_dequant_matvec_q4_k(weight, input, output, nrows, ncols),
        13 => dequant::laiath_dequant_matvec_q5_k(weight, input, output, nrows, ncols),
        14 => dequant::laiath_esimd_dequant_matvec_q6_k(weight, input, output, nrows, ncols),
        _  => -1,
    }
}

/// Max concurrent sessions the cascade shared-prefix SDP partitions the
/// `sdp_part_*` buffers for. The MTP scratch pool is sized to `max_concurrent`;
/// at `--max-concurrent 4` (mc=4) the scheduler co-schedules N=4 sessions into
/// one batched MTP round, so the cascade is invoked at N≤4. This MUST be ≥ the
/// scheduler's `pool_size` (= max_concurrent) or the batched cascade fails:
///   - draft: `ensure_cascade_draft_part_ptrs(n)` sizes at `seq_len = n *
///     CASCADE_VERIFY_M`; the `alloc_soa` gate `seq_len <= MAX_CASCADE_N *
///     CASCADE_VERIFY_M` must hold so `cascade_part_regions == MAX_CASCADE_N ≥ n`
///     (else `cascade_part_ptrs(n)` → None → Err → all sessions
///     `CapacityExhausted`). At N=4: seq_len=16 needs MAX_CASCADE_N≥4 (3→12<16
///     gave 1 region — the mc=4 cascade-on off-by-one).
///   - verify: `m_total = n*m` (k=2 → m=3 → 12); the `assert!(cascade_part_regions
///     >= n)` in verify.rs needs MAX_CASCADE_N≥n (3→3 regions, assert!(3>=4) panic).
/// Raising 3→4 grows the single batched `multi_scratch` instance by one
/// per-session region (`MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * n_heads * head_dim`
/// f32 ≈ 8 MB at Qwen3.6 FA dims; gated to the batched instance only). N≤3 is
/// byte-identical: it still requests/indexes only its 3 regions (the 4-region
/// buffer's 4th region is never touched at N≤3); the n=3 kernel template and
/// dispatch are unchanged. The kernel already instantiates the N=4 template
/// (sdp_cascade_shared_lgrf.cpp DISPATCH_CASCADE_CS(4,*)) and accepts n≤4 at the
/// FFI guards — this constant was the sole remaining cap. Single-session decode /
/// prefill use region 0 only (slots [0..chunk_num)), unaffected.
///
/// SDP_ARBITRARY_BATCH_DPAS_PLAN.md step 1 (arbitrary N): the batched-tail DPAS
/// kernel (`submit_tail_phase1_nsess_dpas` / FFI
/// `laiath_esimd_cascade_tail_phase1_nsess_lgrf`) is N-agnostic at the compute
/// level (runtime `n_sessions` + device pointer arrays) and is now ALSO the
/// default non-cascade SDP path (verify.rs, `if !cascade_active`), which runs
/// unconditionally for every batched verify call regardless of N. Raised 4→16
/// to cover realistic `--max-concurrent` values well beyond the old N≤4
/// cascade-only cap; this is a pure scratch-capacity bump (no kernel template
/// param changes — the tail kernel takes n_sessions as a runtime arg, not a
/// template N_T), costing ~4× more `sdp_part_*`/`cascade_tail_*` VRAM in the
/// batched `multi_scratch` instance only (≈32 MB at Qwen3.6 FA dims). The
/// dedicated shared-prefix cascade stage (`laiath_esimd_cascade_shared_prefix_sdp_lgrf`)
/// keeps its own independent n∈[2,4] FFI guard (orthogonal optional
/// optimization, unaffected by this constant). If a deployment ever needs
/// `max_concurrent` > 16, raise this further (or thread `max_concurrent`
/// through `alloc_soa` to size exactly) — flagged as a trade-off below.
#[cfg(feature = "sycl")]
pub(crate) const MAX_CASCADE_N: usize = 16;

/// Max Q-rows (M) reserved per cascade session region in the `sdp_part_*`
/// buffers. The cascade verify path runs M = accepted-draft rows ≤ 4 (the
/// `m >= 1 && m <= 4` contract asserted in verify.rs); the draft cascade runs
/// M = 1. The buffer previously reserved `SDP_MAX_SEQ_Q`(=8) Q-rows/session —
/// 2× the real max — purely as headroom. Right-sizing to the asserted M≤4 is a
/// pure dead-reservation reclaim: the kernel only ever writes
/// `chunk_num * m * n_heads` row-slots per session with m≤4 and chunk_num≤
/// `MAX_CHUNK_TOTAL`, so `MAX_CHUNK_TOTAL * CASCADE_VERIFY_M` slots/session is
/// exactly the true max. (Single-session region 0 indexes by the actual `m`,
/// not this constant, so it is unaffected and stays within one region.)
#[cfg(any(feature = "sycl", test))]
pub(crate) const CASCADE_VERIFY_M: usize = 4;

/// Phase2 chunk-slot cap per session: shared prefix (≤128 chunks at CS=2048,
/// S≤262144) + divergent tail (≤128 chunks). The cascade phase2 merge accepts
/// chunk_num ≤ 256. Raised from 128 → 256 for the arbitrary-N DPAS SDP
/// unification (N up to 8, CS up to 2048, S up to 262K tokens).
#[cfg(any(feature = "sycl", test))]
pub(crate) const MAX_CHUNK_TOTAL: usize = 256;

/// Minimum prefill `seq_len` to route through the batched Q4_0 MoE
/// group-GEMM (`moe_forward_prefill_group_gemm`). Enabled at seq_len>=65,
/// matching the dense M>64 cut. The prior correctness bug was traced to
/// a host/kernel mismatch on `MAX_M_PER_CHUNK` (see moe.rs comment) — the
/// LGRF kernel processes exactly M_TILE=16 rows per chunk but Rust was
/// producing chunks of up to 256 rows. Fixed by capping at 16 host-side.
/// Override via `LAIATH_MOE_GGEMM_MIN_SEQ_LEN` (set to `usize::MAX` to
/// disable entirely).
#[cfg(feature = "sycl")]
pub(crate) fn moe_group_gemm_min_seq_len() -> usize {
    match std::env::var("LAIATH_MOE_GGEMM_MIN_SEQ_LEN") {
        Ok(s) => s.parse().unwrap_or(MOE_GROUP_GEMM_MIN_SEQ_LEN),
        Err(_) => MOE_GROUP_GEMM_MIN_SEQ_LEN,
    }
}

#[cfg(feature = "sycl")]
pub(crate) const MOE_GROUP_GEMM_MIN_SEQ_LEN: usize = 65;

/// Append the per-layer FA K/V activations to `<dir>/layer_<il>_k.f32` and
/// `<dir>/layer_<il>_v.f32` as raw little-endian f32 (no header, no dep on
/// bytemuck). Used by the `LAIATH_DUMP_QKV` calibration hook (#528) to harvest
/// real post-RoPE K / pre-write V vectors for computing OSCAR `.oscar_rot`
/// rotations offline. Each call appends `n_elems` f32 values (= seq_len *
/// n_kv_heads * head_dim for one prefill); successive prefills concatenate.
///
/// Diagnostic-only: copies device buffers to host and writes synchronously.
/// Never invoked unless `LAIATH_DUMP_QKV` is set, so it has zero cost on the
/// normal inference path.
#[cfg(feature = "sycl")]
pub(crate) fn append_qkv_dump(
    dir: &str,
    il: usize,
    fa_k: &laiath_kernels::gpu::DeviceBuffer<f32>,
    fa_v: &laiath_kernels::gpu::DeviceBuffer<f32>,
    n_elems: usize,
) {
    use std::io::Write;

    let dump_one = |target: &str, src: &laiath_kernels::gpu::DeviceBuffer<f32>| {
        let mut host = vec![0f32; n_elems];
        if let Err(e) = src.copy_to_host(&mut host) {
            eprintln!("[LAIATH_DUMP_QKV] layer {il} {target}: copy_to_host failed: {e:?}");
            return;
        }
        let mut bytes = Vec::with_capacity(n_elems * 4);
        for v in &host {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let path = std::path::Path::new(dir).join(format!("layer_{il}_{target}.f32"));
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(mut f) => {
                if let Err(e) = f.write_all(&bytes) {
                    eprintln!("[LAIATH_DUMP_QKV] write {} failed: {e:?}", path.display());
                }
            }
            Err(e) => eprintln!("[LAIATH_DUMP_QKV] open {} failed: {e:?}", path.display()),
        }
    };

    dump_one("k", fa_k);
    dump_one("v", fa_v);
}


#[cfg(test)]
mod row_invariant_multi_m_tests {
    use super::{row_invariant_multi_m, RowInvariantMultiM};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn row_invariant_scope_turns_wide_dpas_off_and_restores() {
        assert!(!row_invariant_multi_m());
        {
            let _outer = RowInvariantMultiM::enter();
            assert!(row_invariant_multi_m());
            #[cfg(feature = "sycl")]
            assert!(!super::dpas_ggemv_m32_enabled());
            {
                let _inner = RowInvariantMultiM::enter();
                assert!(row_invariant_multi_m());
            }
            assert!(row_invariant_multi_m()); // inner drop restores the outer value
        }
        assert!(!row_invariant_multi_m());
        // thread-local: another thread never sees this thread's scope
        let _s = RowInvariantMultiM::enter();
        assert!(!std::thread::spawn(row_invariant_multi_m).join().unwrap_or(true));
    }
}

#[cfg(test)]
mod kv_pair_tests {
    use super::{fa_kv_decode_pair, kv_rc_result, kv_route, KqKind, KvPair, KvRoute};
    use super::{multi_m_dispatch_cap, RowInvariantMultiM, ROW_INVARIANT_MAX_M};

    /// FIX16-K U4 (RT-229): the lifted RI bound survives the `as i32` cast of
    /// every caller (above the 272-row V20 / U1 m), and the default cap returns
    /// when the scope drops.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ri_cap_cast_rows() {
        assert_eq!(multi_m_dispatch_cap(), 32);
        {
            let _ri = RowInvariantMultiM::enter();
            assert!(multi_m_dispatch_cap() as i32 > 272, "cap {}", multi_m_dispatch_cap() as i32);
            assert!(ROW_INVARIANT_MAX_M as i32 > 272, "bound {}", ROW_INVARIANT_MAX_M as i32);
            assert_eq!(multi_m_dispatch_cap() as i32, i32::MAX);
        }
        assert_eq!(multi_m_dispatch_cap(), 32);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fa_kv_decode_pair_rows() {
        const Q8: u32 = 8; const Q4K: u32 = 12; const Q5K: u32 = 13; const Q6K: u32 = 14;
        let p = |fe: bool, bf: bool, kd: u32, vd: u32, kl: bool, vl: bool,
                 kk: Option<KqKind>, vk: Option<KqKind>, kdim: usize, vdim: usize| {
            fa_kv_decode_pair(fe, bf, kd, vd, kl, vl, kk, vk, kdim, vdim)
        };
        let (q4, q6, q5, q8) = (Some(KqKind::Q4K), Some(KqKind::Q6K), Some(KqKind::Q5K), Some(KqKind::Q8_0));
        assert_eq!(p(true, true, Q8, Q8, true, true, None, None, 1024, 1024), Some(KvPair::Q8_0Q8_0));
        assert_eq!(p(true, true, Q8, Q8, false, false, q8, q8, 1024, 1024), None);
        assert_eq!(p(true, true, Q4K, Q4K, false, false, q4, q4, 1024, 1024), Some(KvPair::Q4KQ4K));
        assert_eq!(p(true, true, Q4K, Q6K, false, false, q4, q6, 1024, 1024), Some(KvPair::Q4KQ6K));
        assert_eq!(p(true, true, Q4K, Q5K, false, false, q4, q5, 1024, 1024), None);
        assert_eq!(p(true, true, Q4K, Q6K, false, false, q4, q6, 1024, 512), None);
        assert_eq!(p(true, false, Q4K, Q6K, false, false, q4, q6, 1024, 1024), None);
        assert_eq!(p(false, true, Q4K, Q6K, false, false, q4, q6, 1024, 1024), None);
        assert_eq!(p(false, true, Q8, Q8, true, true, None, None, 1024, 1024), None);
        for m in [1usize, 2, 16, 128] {
            assert_eq!(kv_route(true, Some(KvPair::Q4KQ6K), m), KvRoute::DecodeOrderM(KvPair::Q4KQ6K));
            assert_eq!(kv_route(false, Some(KvPair::Q4KQ6K), m), KvRoute::Legacy);
            assert_eq!(kv_route(false, None, m), KvRoute::Legacy);
        }
        assert_eq!(kv_route(true, None, 1), KvRoute::SoaM2Launch);
        let dm = kv_route(true, Some(KvPair::Q4KQ4K), 16);
        assert!(kv_rc_result(dm, 0).is_ok());
        let e = kv_rc_result(dm, -1).unwrap_err();
        assert!(e.contains("decode_order_m_q4_k_q4_k") && e.contains("rc=-1"), "{e}");
        let e = kv_rc_result(kv_route(true, None, 16), -1).unwrap_err();
        assert!(e.contains("2launch_soa_m") && e.contains("rc=-1"), "{e}");
    }
}

#[cfg(all(test, feature = "sycl"))]
mod embed_lookup_tests {
    use super::embed_lookup;

    /// Q6_K (dtype 14) rows must decode to exactly what the reference
    /// dequantizer produces (256 elems / 210 B per block); the 4B decision model
    /// Q4_K_M GGUF stores `token_embd` as Q6_K.
    #[test]
    fn embed_lookup_q6_k_matches_reference_dequant() {
        let hidden = 512usize; // 2 blocks per row
        let rows = 3usize;
        let mut data = vec![0u8; rows * (hidden / 256) * 210];
        // Deterministic non-trivial bytes; keep the f16 scale (last 2 bytes of
        // each block) finite and small.
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131).wrapping_add(7) & 0xff) as u8;
        }
        for blk in data.chunks_mut(210) {
            blk[208] = 0x00;
            blk[209] = 0x2c; // f16 0x2c00 = 0.0625
        }
        let ids = [2u32, 0, 1];
        let got = embed_lookup(&data, 14, &ids, hidden).expect("Q6_K embed_lookup");
        assert_eq!(got.len(), ids.len() * hidden);
        for (t, &id) in ids.iter().enumerate() {
            let mut want = vec![0.0f64; hidden];
            for b in 0..hidden / 256 {
                let off = (id as usize * (hidden / 256) + b) * 210;
                laiath_model::reference::dequant::dequantize_q6_k(
                    &data[off..off + 210],
                    &mut want[b * 256..(b + 1) * 256],
                );
            }
            for d in 0..hidden {
                assert_eq!(got[t * hidden + d], want[d] as f32, "token {t} dim {d}");
            }
        }
        assert!(got.iter().any(|v| *v != 0.0), "test data decoded to all zeros");
    }

    /// Q5_K (dtype 13) rows must decode to exactly what the reference dequantizer produces
    /// (256 elems / 176 B per block); the Qwen4-35B-A3B GGUF stores `token_embd` as Q5_K.
    #[test]
    fn embed_lookup_q5_k_matches_reference_dequant() {
        let hidden = 512usize; // 2 blocks per row
        let rows = 2usize;
        let mut data = vec![0u8; rows * (hidden / 256) * 176];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131).wrapping_add(7) & 0xff) as u8;
        }
        for blk in data.chunks_mut(176) {
            // d and dmin (f16 at bytes 0..4): finite, small.
            blk[0] = 0x00;
            blk[1] = 0x2c; // 0.0625
            blk[2] = 0x00;
            blk[3] = 0x28; // 0.03125
        }
        let ids = [1u32, 0];
        let got = embed_lookup(&data, 13, &ids, hidden).expect("Q5_K embed_lookup");
        assert_eq!(got.len(), ids.len() * hidden);
        for (t, &id) in ids.iter().enumerate() {
            let mut want = vec![0.0f64; hidden];
            for b in 0..hidden / 256 {
                let off = (id as usize * (hidden / 256) + b) * 176;
                laiath_model::reference::dequant::dequantize_q5_k(
                    &data[off..off + 176],
                    &mut want[b * 256..(b + 1) * 256],
                );
            }
            for d in 0..hidden {
                assert_eq!(got[t * hidden + d], want[d] as f32, "token {t} dim {d}");
            }
        }
        assert!(got.iter().any(|v| *v != 0.0), "test data decoded to all zeros");
        // positive control: the two rows decode differently, so a wrong row offset would fail above.
        assert_ne!(got[..hidden], got[hidden..], "rows must differ");
    }

    /// IQ4_NL (dtype 20) token_embd: host dequant through `dequant_ref`, row offsets honoured.
    #[test]
    fn embed_lookup_iq4_nl_matches_reference_dequant() {
        let hidden = 64usize; // 2 blocks of 32 per row
        let bpr = (hidden / 32) * 18;
        let mut table = vec![0u8; 3 * bpr];
        for (i, b) in table.iter_mut().enumerate() {
            *b = if i % 18 == 1 { 0x3c } else { (i * 37 % 251) as u8 }; // finite f16 scale high byte
        }
        let got = embed_lookup(&table, 20, &[2, 0], hidden).expect("IQ4_NL embed_lookup");
        let mut want = vec![0.0f32; 2 * hidden];
        laiath_model::dequant_ref::dequant_row(20, &table[2 * bpr..3 * bpr], &mut want[..hidden]).unwrap();
        laiath_model::dequant_ref::dequant_row(20, &table[..bpr], &mut want[hidden..]).unwrap();
        assert_eq!(got, want);
        assert!(got.iter().any(|v| *v != 0.0));
        assert_ne!(got[..hidden], got[hidden..], "rows must differ");
    }

    #[test]
    fn embed_lookup_rejects_unknown_dtype() {
        assert!(embed_lookup(&[0u8; 64], 99, &[0], 32).is_err());
    }
}

/// The GPU tests of this file share one process-global GPU queue: `GpuDevice::drop`
/// shuts it down with no refcount, so under the parallel test runner the first test
/// to finish tears the queue down under the others (SIGSEGV). Each GPU test holds
/// this lock for the life of its device; the device drops before the lock.
#[cfg(all(test, feature = "sycl"))]
mod gpu_test_lock {
    use laiath_kernels::gpu::GpuDevice;

    static UTILS_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(super) struct LockedGpu {
        gpu: GpuDevice, // declared first: dropped (queue shut down) before `_lock`
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl std::ops::Deref for LockedGpu {
        type Target = GpuDevice;
        fn deref(&self) -> &GpuDevice {
            &self.gpu
        }
    }

    pub(super) fn locked_gpu() -> LockedGpu {
        let lock = UTILS_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init() failed: test requires a real GPU: {e:?}"));
        LockedGpu { gpu, _lock: lock }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::{quant_matvec, quant_matvec_batched, QUANT_MATVEC_BATCHED_THRESHOLD};
    use laiath_kernels::gpu::DeviceArena;

    const NROWS: usize = 32;
    // The Q4_0 SOA GEMV (`laiath_esimd_dequant_matvec_q4_0_soa`) supports ncols % 256 == 0 only.
    const NCOLS: usize = 256;

    fn input_for(m: usize) -> Vec<f32> {
        (0..m * NCOLS)
            .map(|i| {
                let (t, k) = (i / NCOLS, i % NCOLS);
                ((t * 7 + k * 3) % 11) as f32 * 0.25 - 1.0
            })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 0.05 + 0.02 * w.abs();
            assert!((g - w).abs() <= tol, "{what}[{i}]: got {g} want {w}");
        }
    }

    /// dtype 0 (f32) and dtype 2 (Q4_0 SOA) dispatch arms of `quant_matvec`
    /// and `quant_matvec_batched`, below and above the batched threshold,
    /// against a host matvec. Q4_0 weights are constant (nibbles 9 -> value 1,
    /// f16 scale 1.0) so the host reference is independent of nibble order.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quant_matvec_dispatch_types() {
        let gpu = super::gpu_test_lock::locked_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 20).expect("arena");

        // f32 weights [NROWS, NCOLS].
        let w_f32: Vec<f32> = (0..NROWS * NCOLS)
            .map(|i| {
                let (n, k) = (i / NCOLS, i % NCOLS);
                ((n * 5 + k * 2) % 7) as f32 * 0.125 - 0.3
            })
            .collect();
        let w_dev = gpu.alloc::<f32>(w_f32.len()).expect("alloc w");
        w_dev.copy_from_host(&w_f32).expect("h2d w");

        // Q4_0 SOA: one f16 scale (2 B) and 16 B of nibbles per 32-weight block.
        let nblocks = NROWS * NCOLS / 32;
        let scales_v = arena.alloc::<u8>(nblocks * 2).expect("scales");
        let qs_v = arena.alloc::<u8>(nblocks * 16).expect("qs");
        let scales_h: Vec<u8> = (0..nblocks).flat_map(|_| [0x00u8, 0x3c]).collect(); // f16 1.0
        scales_v.copy_from_host(&scales_h).expect("h2d scales");
        qs_v.copy_from_host(&vec![0x99u8; nblocks * 16]).expect("h2d qs");
        let soa = Some((scales_v, qs_v));
        let no_soa = None;

        let m_small = (QUANT_MATVEC_BATCHED_THRESHOLD as usize) / 4;
        let m_big = QUANT_MATVEC_BATCHED_THRESHOLD as usize * 2;
        assert!(m_small > 1 && m_small < QUANT_MATVEC_BATCHED_THRESHOLD as usize);

        for &m in &[1usize, m_small, m_big] {
            let input_h = input_for(m);
            let in_dev = gpu.alloc::<f32>(input_h.len()).expect("alloc in");
            in_dev.copy_from_host(&input_h).expect("h2d in");
            let out_dev = gpu.alloc::<f32>(m * NROWS).expect("alloc out");

            // Host references.
            let want_f32: Vec<f32> = (0..m * NROWS)
                .map(|i| {
                    let (t, n) = (i / NROWS, i % NROWS);
                    (0..NCOLS).map(|k| w_f32[n * NCOLS + k] * input_h[t * NCOLS + k]).sum()
                })
                .collect();
            let want_q4: Vec<f32> = (0..m * NROWS)
                .map(|i| {
                    let t = i / NROWS;
                    (0..NCOLS).map(|k| input_h[t * NCOLS + k]).sum()
                })
                .collect();

            let mut got = vec![0f32; m * NROWS];

            // dtype 0: batched (loop for m == 1, f32 batched kernel for m > 1).
            let rc = unsafe {
                quant_matvec_batched(
                    0, w_dev.as_ptr() as *const u8, &no_soa,
                    in_dev.as_ptr(), out_dev.as_mut_ptr(),
                    m as i32, NROWS as i32, NCOLS as i32)
            };
            assert_eq!(rc, 0, "f32 batched rc (m={m})");
            out_dev.copy_to_host(&mut got).expect("d2h");
            assert_close(&got, &want_f32, &format!("f32 batched m={m}"));

            // dtype 2: Q4_0 SOA batched (GEMV loop below threshold, DPAS above).
            let rc = unsafe {
                quant_matvec_batched(
                    2, std::ptr::null(), &soa,
                    in_dev.as_ptr(), out_dev.as_mut_ptr(),
                    m as i32, NROWS as i32, NCOLS as i32)
            };
            assert_eq!(rc, 0, "q4_0 batched rc (m={m})");
            out_dev.copy_to_host(&mut got).expect("d2h");
            assert_close(&got, &want_q4, &format!("q4_0 batched m={m}"));
        }

        // Single-row dispatcher, both dtypes.
        let input_h = input_for(1);
        let in_dev = gpu.alloc::<f32>(NCOLS).expect("alloc in");
        in_dev.copy_from_host(&input_h).expect("h2d in");
        let out_dev = gpu.alloc::<f32>(NROWS).expect("alloc out");
        let mut got = vec![0f32; NROWS];
        let rc = unsafe {
            quant_matvec(0, w_dev.as_ptr() as *const u8, &no_soa,
                in_dev.as_ptr(), out_dev.as_mut_ptr(), NROWS as i32, NCOLS as i32)
        };
        assert_eq!(rc, 0, "f32 quant_matvec rc");
        out_dev.copy_to_host(&mut got).expect("d2h");
        let want: Vec<f32> = (0..NROWS)
            .map(|n| (0..NCOLS).map(|k| w_f32[n * NCOLS + k] * input_h[k]).sum())
            .collect();
        assert_close(&got, &want, "f32 quant_matvec");

        let rc = unsafe {
            quant_matvec(2, std::ptr::null(), &soa,
                in_dev.as_ptr(), out_dev.as_mut_ptr(), NROWS as i32, NCOLS as i32)
        };
        assert_eq!(rc, 0, "q4_0 quant_matvec rc");
        out_dev.copy_to_host(&mut got).expect("d2h");
        let s: f32 = input_h.iter().sum();
        assert_close(&got, &vec![s; NROWS], "q4_0 quant_matvec");
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    // WP21a (t180): wave-2 coverage tests; the wave-1 `cov_tests` module above stays untouched (W2-MOD).
    use super::*;
    use crate::model::kernels::bytes_per_256;
    use crate::model::weights::KQuantSoa;
    use laiath_kernels::gpu::{DeviceArena, DeviceView};

    const NROWS: usize = 32;
    const NCOLS: usize = 256;

    fn bf16_bits(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    // Same generator as `cov_tests::input_for` (values are multiples of 0.25, exact in bf16).
    fn input_f32(m: usize) -> Vec<f32> {
        (0..m * NCOLS)
            .map(|i| {
                let (t, k) = (i / NCOLS, i % NCOLS);
                ((t * 7 + k * 3) % 11) as f32 * 0.25 - 1.0
            })
            .collect()
    }

    fn row_sums(x: &[f32], m: usize) -> Vec<f32> {
        (0..m).map(|t| x[t * NCOLS..(t + 1) * NCOLS].iter().sum()).collect()
    }

    // Constant-weight kernels give out[t][n] == sum_k x[t][k] for every weight row n.
    fn expand_rows(sums: &[f32]) -> Vec<f32> {
        sums.iter().flat_map(|s| std::iter::repeat(*s).take(NROWS)).collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what} length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 0.05 + 0.02 * w.abs();
            assert!((g - w).abs() <= tol, "{what}[{i}]: got {g} want {w}");
        }
    }

    fn init_gpu() -> super::gpu_test_lock::LockedGpu {
        super::gpu_test_lock::locked_gpu()
    }

    fn upload(arena: &mut DeviceArena, bytes: &[u8]) -> DeviceView<u8> {
        let v = arena.alloc::<u8>(bytes.len()).expect("arena alloc");
        v.copy_from_host(bytes).expect("h2d");
        v
    }

    // Q4_0 SOA with every nibble 9 (value 1) and f16 scale 1.0.
    fn q4_0_soa(arena: &mut DeviceArena) -> Option<(DeviceView<u8>, DeviceView<u8>)> {
        let nblocks = NROWS * NCOLS / 32;
        let scales: Vec<u8> = (0..nblocks).flat_map(|_| [0x00u8, 0x3c]).collect();
        Some((upload(arena, &scales), upload(arena, &vec![0x99u8; nblocks * 16])))
    }

    // Q8_0 SOA with every int8 value 1 and the given f16 scale bytes.
    fn q8_0_pair(arena: &mut DeviceArena, scale: [u8; 2]) -> (DeviceView<u8>, DeviceView<u8>) {
        let nblocks = NROWS * NCOLS / 32;
        let scales: Vec<u8> = (0..nblocks).flat_map(|_| scale).collect();
        (upload(arena, &scales), upload(arena, &vec![1u8; nblocks * 32]))
    }

    fn zeros(arena: &mut DeviceArena) -> DeviceView<u8> {
        upload(arena, &vec![0u8; NROWS * 256])
    }

    fn q4k_zero(arena: &mut DeviceArena) -> KQuantSoa {
        KQuantSoa::Q4K { d: zeros(arena), dmin: zeros(arena), scales: zeros(arena), qs: zeros(arena) }
    }

    fn q6k_zero(arena: &mut DeviceArena) -> KQuantSoa {
        KQuantSoa::Q6K { ql: zeros(arena), qh: zeros(arena), scales: zeros(arena), d: zeros(arena) }
    }

    fn tmp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("wp21a_{}_{}.npy", name, std::process::id()))
    }

    fn npy(major: u8, header: &[u8], body: &[u8]) -> Vec<u8> {
        let mut v = b"\x93NUMPY".to_vec();
        v.extend_from_slice(&[major, 0]);
        if major == 1 {
            v.extend_from_slice(&(header.len() as u16).to_le_bytes());
        } else {
            v.extend_from_slice(&(header.len() as u32).to_le_bytes());
        }
        v.extend_from_slice(header);
        v.extend_from_slice(body);
        v
    }

    /// `save_npy` -> `load_npy_f32` round trip for 2-D and 1-D shapes; the written
    /// header is 64-byte aligned and spells the shape numpy-style.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_npy_roundtrip_1d_and_2d() {
        let data = [1.0f32, 2.5, -3.0, 4.25, 0.0, 7.0];
        for (name, shape, want_text) in [("2d", vec![2usize, 3], "(2, 3)"), ("1d", vec![6usize], "(6,)")] {
            let p = tmp_path(name);
            save_npy(&p, &data, &shape);
            let raw = std::fs::read(&p).expect("read back");
            let header_len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            assert_eq!((10 + header_len) % 64, 0, "{name} header not 64-aligned");
            assert_eq!(raw.len(), 10 + header_len + data.len() * 4);
            let text = String::from_utf8_lossy(&raw[10..10 + header_len]).to_string();
            assert!(text.contains(want_text), "{name}: {text}");
            assert_eq!(load_npy_f32(&p).expect("load"), data.to_vec(), "{name}");
            let _ = std::fs::remove_file(&p);
        }
    }

    /// Every error branch of `load_npy_f32` plus the version-2 header form.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_load_npy_f32_rejects_malformed() {
        let hdr = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }";
        let body: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let run = |name: &str, bytes: &[u8]| {
            let p = tmp_path(name);
            std::fs::write(&p, bytes).expect("write");
            let r = load_npy_f32(&p);
            let _ = std::fs::remove_file(&p);
            r
        };
        let missing = tmp_path("missing");
        let e = load_npy_f32(&missing).unwrap_err().to_string();
        assert!(e.contains("load_npy_f32: read"), "{e}");
        let e = run("magic", b"hello world, not npy").unwrap_err().to_string();
        assert!(e.contains("bad magic"), "{e}");
        assert_eq!(run("v1", &npy(1, hdr, &body)).unwrap(), vec![1.5, -2.0]);
        assert_eq!(run("v2", &npy(2, hdr, &body)).unwrap(), vec![1.5, -2.0]);
        let e = run("f8", &npy(1, b"{'descr': '<f8', 'shape': (2,), }", &body)).unwrap_err().to_string();
        assert!(e.contains("not <f4"), "{e}");
        let e = run("align", &npy(1, hdr, &body[..7])).unwrap_err().to_string();
        assert!(e.contains("not 4-aligned"), "{e}");
        let e = run("utf8", &npy(1, &[0xff, 0xfe], &body)).unwrap_err().to_string();
        assert!(e.contains("header utf8"), "{e}");
    }

    /// `DecodeOrderM` scope: enter sets the thread-local, drop restores the previous value.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_decode_order_m_scope_enters_and_restores() {
        assert!(!decode_order_m_active());
        {
            let _outer = DecodeOrderM::enter();
            assert!(decode_order_m_active());
            assert!(kv_decode_order_active());
            {
                let _inner = DecodeOrderM::enter();
                assert!(decode_order_m_active());
            }
            assert!(decode_order_m_active(), "inner drop restores the outer value");
        }
        assert!(!decode_order_m_active());
    }

    /// `decode_order_declined` reads the process registry flag (read only: the
    /// global is never written here, W2-GLOBAL).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_decode_order_declined_reads_registry_flag() {
        assert_eq!(decode_order_declined(), DECLINES.any.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// `quant_matvec_batched_with_bf16_weight{,_io}`: no bf16 weight -> f32 dispatch;
    /// bf16 weight below / above `ROUND9_BF16_BT_MIN_M`, with and without a bf16 input.
    /// Host reference: dot product of the f32 weights (exact in bf16) and the input.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_bf16_weight_dispatch_paths() {
        let gpu = init_gpu();
        let w_f32: Vec<f32> = (0..NROWS * NCOLS)
            .map(|i| (((i / NCOLS) * 5 + (i % NCOLS) * 2) % 7) as f32 * 0.125 - 0.25)
            .collect();
        let w_dev = gpu.alloc::<f32>(w_f32.len()).expect("w");
        w_dev.copy_from_host(&w_f32).expect("h2d w");
        let w_bf: Vec<u16> = w_f32.iter().map(|v| bf16_bits(*v)).collect();
        let w_bf_dev = gpu.alloc::<u16>(w_bf.len()).expect("w bf16");
        w_bf_dev.copy_from_host(&w_bf).expect("h2d w bf16");
        let no_soa: Option<(DeviceView<u8>, DeviceView<u8>)> = None;
        let min_m = ROUND9_BF16_BT_MIN_M as usize;
        for m in [4usize, min_m] {
            let x = input_f32(m);
            let x_dev = gpu.alloc::<f32>(x.len()).expect("x");
            x_dev.copy_from_host(&x).expect("h2d x");
            let x_bf: Vec<u16> = x.iter().map(|v| bf16_bits(*v)).collect();
            let x_bf_dev = gpu.alloc::<u16>(x_bf.len()).expect("x bf16");
            x_bf_dev.copy_from_host(&x_bf).expect("h2d x bf16");
            let out = gpu.alloc::<f32>(m * NROWS).expect("out");
            let want: Vec<f32> = (0..m * NROWS)
                .map(|i| {
                    let (t, n) = (i / NROWS, i % NROWS);
                    (0..NCOLS).map(|k| w_f32[n * NCOLS + k] * x[t * NCOLS + k]).sum()
                })
                .collect();
            let (mi, nr, nc) = (m as i32, NROWS as i32, NCOLS as i32);
            let w_ptr = w_dev.as_ptr() as *const u8;
            let check = |what: &str, rc: i32| {
                assert_eq!(rc, 0, "{what} rc (m={m})");
                let mut got = vec![0f32; m * NROWS];
                out.copy_to_host(&mut got).expect("d2h");
                assert_close(&got, &want, &format!("{what} m={m}"));
            };
            check("no bf16 weight", unsafe {
                quant_matvec_batched_with_bf16_weight(
                    0, w_ptr, &no_soa, None, x_dev.as_ptr(), out.as_mut_ptr(), mi, nr, nc)
            });
            check("bf16 weight, f32 input", unsafe {
                quant_matvec_batched_with_bf16_weight(
                    0, w_ptr, &no_soa, Some(w_bf_dev.as_ptr()), x_dev.as_ptr(), out.as_mut_ptr(), mi, nr, nc)
            });
            check("bf16 weight, bf16 input", unsafe {
                quant_matvec_batched_with_bf16_weight_io(
                    0, w_ptr, &no_soa, Some(w_bf_dev.as_ptr()), Some(x_bf_dev.as_ptr()),
                    x_dev.as_ptr(), out.as_mut_ptr(), mi, nr, nc)
            });
            check("io without bf16 weight", unsafe {
                quant_matvec_batched_with_bf16_weight_io(
                    0, w_ptr, &no_soa, None, Some(x_bf_dev.as_ptr()),
                    x_dev.as_ptr(), out.as_mut_ptr(), mi, nr, nc)
            });
        }
    }

    /// Q4_0 SOA bf16 matvec family. Constant weights (value 1, scale 1.0) make every
    /// output equal the input row sum; `quant_matvec_bf16in_m` splits m > 15 into two
    /// sub-launches and rejects dtype != 2, m outside [1, 32] and a missing SOA.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_q4_0_bf16_matvec_family() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 20).expect("arena");
        let soa = q4_0_soa(&mut arena);
        let no_soa: Option<(DeviceView<u8>, DeviceView<u8>)> = None;

        // quant_matvec_bf16: bf16 in, bf16 out, one row.
        let x = input_f32(1);
        let x_bf: Vec<u16> = x.iter().map(|v| bf16_bits(*v)).collect();
        let x_bf_dev = gpu.alloc::<u16>(NCOLS).expect("x");
        x_bf_dev.copy_from_host(&x_bf).expect("h2d x");
        let out16 = gpu.alloc::<u16>(NROWS).expect("out16");
        let rc = unsafe {
            quant_matvec_bf16(2, std::ptr::null(), &soa, x_bf_dev.as_ptr(), out16.as_mut_ptr(),
                NROWS as i32, NCOLS as i32)
        };
        assert_eq!(rc, 0, "quant_matvec_bf16 rc");
        let mut got16 = vec![0u16; NROWS];
        out16.copy_to_host(&mut got16).expect("d2h");
        let got: Vec<f32> = got16.iter().map(|b| bf16_to_f32(*b)).collect();
        assert_close(&got, &expand_rows(&row_sums(&x, 1)), "quant_matvec_bf16");

        // quant_matvec_bf16in_m: direct (m=4) and split (m=20 -> 10 + 10).
        for m in [4usize, 20] {
            let x = input_f32(m);
            let x_bf: Vec<u16> = x.iter().map(|v| bf16_bits(*v)).collect();
            let x_dev = gpu.alloc::<u16>(x_bf.len()).expect("x");
            x_dev.copy_from_host(&x_bf).expect("h2d x");
            let out = gpu.alloc::<f32>(m * NROWS).expect("out");
            let rc = unsafe {
                quant_matvec_bf16in_m(2, std::ptr::null(), &soa, x_dev.as_ptr(), out.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32, m as i32)
            };
            assert_eq!(rc, 0, "bf16in_m rc (m={m})");
            let mut got = vec![0f32; m * NROWS];
            out.copy_to_host(&mut got).expect("d2h");
            assert_close(&got, &expand_rows(&row_sums(&x, m)), &format!("bf16in_m m={m}"));
        }

        // Rejections.
        let x_dev = gpu.alloc::<u16>(20 * NCOLS).expect("x");
        let out = gpu.alloc::<f32>(20 * NROWS).expect("out");
        let call = |dtype: u32, s: &Option<(DeviceView<u8>, DeviceView<u8>)>, m: i32| unsafe {
            quant_matvec_bf16in_m(dtype, std::ptr::null(), s, x_dev.as_ptr(), out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m)
        };
        assert_eq!(call(8, &soa, 4), -1, "dtype != 2");
        assert_eq!(call(2, &soa, 0), -1, "m = 0");
        assert_eq!(call(2, &soa, 33), -1, "m = 33");
        assert_eq!(call(2, &no_soa, 4), -1, "no soa");
        assert_eq!(call(2, &no_soa, 20), -1, "no soa, split path propagates rc1");
    }

    /// `quant_matvec_bf16in_kv_decode_order_m`: Q8_0 pair (K scale 1.0, V scale 2.0 so
    /// the two outputs differ), Q4K/Q4K and Q4K/Q6K pairs on all-zero weights (exact
    /// zeros over a pre-filled output) and the unsupported-combination `-1` arm.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_kv_decode_order_m_pairs() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 21).expect("arena");
        let m = 4usize;
        let x = input_f32(m);
        let x_bf: Vec<u16> = x.iter().map(|v| bf16_bits(*v)).collect();
        let x_dev = gpu.alloc::<u16>(x_bf.len()).expect("x");
        x_dev.copy_from_host(&x_bf).expect("h2d x");
        let k_out = gpu.alloc::<f32>(m * NROWS).expect("k_out");
        let v_out = gpu.alloc::<f32>(m * NROWS).expect("v_out");
        let fill = |v: f32| {
            k_out.copy_from_host(&vec![v; m * NROWS]).expect("fill k");
            v_out.copy_from_host(&vec![v; m * NROWS]).expect("fill v");
        };
        let read = || {
            let (mut k, mut v) = (vec![0f32; m * NROWS], vec![0f32; m * NROWS]);
            k_out.copy_to_host(&mut k).expect("d2h k");
            v_out.copy_to_host(&mut v).expect("d2h v");
            (k, v)
        };
        let none_soa: Option<(DeviceView<u8>, DeviceView<u8>)> = None;
        let none_kq: Option<KQuantSoa> = None;
        let run = |pair: KvPair, ks: &Option<(DeviceView<u8>, DeviceView<u8>)>,
                   vs: &Option<(DeviceView<u8>, DeviceView<u8>)>,
                   kk: &Option<KQuantSoa>, vk: &Option<KQuantSoa>| unsafe {
            quant_matvec_bf16in_kv_decode_order_m(
                pair, ks, vs, kk, vk, x_dev.as_ptr(), k_out.as_mut_ptr(), v_out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m as i32)
        };

        // Q8_0 / Q8_0.
        let k_soa = Some(q8_0_pair(&mut arena, [0x00, 0x3c])); // f16 1.0
        let v_soa = Some(q8_0_pair(&mut arena, [0x00, 0x40])); // f16 2.0
        fill(7.0);
        assert_eq!(run(KvPair::Q8_0Q8_0, &k_soa, &v_soa, &none_kq, &none_kq), 0, "q8_0 pair rc");
        let (k, v) = read();
        let sums = expand_rows(&row_sums(&x, m));
        assert_close(&k, &sums, "q8_0 K");
        assert_close(&v, &sums.iter().map(|s| 2.0 * s).collect::<Vec<_>>(), "q8_0 V");

        // Q4K / Q4K and Q4K / Q6K on zero weights.
        let (k4, v4) = (Some(q4k_zero(&mut arena)), Some(q4k_zero(&mut arena)));
        fill(7.0);
        assert_eq!(run(KvPair::Q4KQ4K, &none_soa, &none_soa, &k4, &v4), 0, "q4k/q4k rc");
        let (k, v) = read();
        assert!(k.iter().chain(&v).all(|x| *x == 0.0), "q4k/q4k output not zero");
        let v6 = Some(q6k_zero(&mut arena));
        fill(7.0);
        assert_eq!(run(KvPair::Q4KQ6K, &none_soa, &none_soa, &k4, &v6), 0, "q4k/q6k rc");
        let (k, v) = read();
        assert!(k.iter().chain(&v).all(|x| *x == 0.0), "q4k/q6k output not zero");

        // Pair and weights disagree -> -1.
        assert_eq!(run(KvPair::Q4KQ4K, &none_soa, &none_soa, &none_kq, &none_kq), -1);
        assert_eq!(run(KvPair::Q8_0Q8_0, &none_soa, &none_soa, &k4, &v4), -1);
        assert_eq!(run(KvPair::Q4KQ6K, &none_soa, &none_soa, &k4, &k4), -1);
    }

    /// Decode-order arms of the kq_m dispatchers: Q8_0 (f32 and bf16 output) and Q6_K.
    /// The decline arm writes the process-wide `DECLINES` registry, so it is residue (W2-GLOBAL).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_decode_order_kq_m_arms() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 20).expect("arena");
        let m = 4usize;
        let x = input_f32(m);
        let x_bf: Vec<u16> = x.iter().map(|v| bf16_bits(*v)).collect();
        let x_dev = gpu.alloc::<u16>(x_bf.len()).expect("x");
        x_dev.copy_from_host(&x_bf).expect("h2d x");
        let (scales, values) = q8_0_pair(&mut arena, [0x00, 0x3c]);
        let q8 = Some(KQuantSoa::Q8_0 { scales, values });
        let want = expand_rows(&row_sums(&x, m));

        let out = gpu.alloc::<f32>(m * NROWS).expect("out");
        let rc = unsafe {
            decode_order_bf16in_kq_m(8, &q8, x_dev.as_ptr(), out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m as i32)
        };
        assert_eq!(rc, Some(0), "q8_0 bf16in");
        let mut got = vec![0f32; m * NROWS];
        out.copy_to_host(&mut got).expect("d2h");
        assert_close(&got, &want, "q8_0 bf16in");

        let out16 = gpu.alloc::<u16>(m * NROWS).expect("out16");
        let rc = unsafe {
            decode_order_bf16io_kq_m(8, &q8, x_dev.as_ptr(), out16.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m as i32)
        };
        assert_eq!(rc, Some(0), "q8_0 bf16io");
        let mut got16 = vec![0u16; m * NROWS];
        out16.copy_to_host(&mut got16).expect("d2h");
        let got: Vec<f32> = got16.iter().map(|b| bf16_to_f32(*b)).collect();
        assert_close(&got, &want, "q8_0 bf16io");

        // Q6_K on zero weights: exact zeros over a pre-filled output.
        let q6 = Some(q6k_zero(&mut arena));
        out.copy_from_host(&vec![7.0f32; m * NROWS]).expect("fill");
        let rc = unsafe {
            decode_order_bf16in_kq_m(14, &q6, x_dev.as_ptr(), out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m as i32)
        };
        assert_eq!(rc, Some(0), "q6_k bf16in");
        let mut got = vec![9.0f32; m * NROWS];
        out.copy_to_host(&mut got).expect("d2h");
        assert!(got.iter().all(|v| *v == 0.0), "q6_k output not zero");
    }

    /// `dequant_matvec_by_dtype_raw` on raw blocks: Q4_0 / Q8_0 constant weights
    /// (output = input sum), Q4_K / Q5_K / Q6_K zero blocks (exact zeros), unknown dtype -1.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_dequant_matvec_by_dtype_raw_all_dtypes() {
        let gpu = init_gpu();
        let x = input_f32(1);
        let x_dev = gpu.alloc::<f32>(NCOLS).expect("x");
        x_dev.copy_from_host(&x).expect("h2d x");
        let out = gpu.alloc::<f32>(NROWS).expect("out");
        let nblocks = NROWS * NCOLS / 32;
        let q4_0: Vec<u8> = (0..nblocks).flat_map(|_| {
            let mut b = vec![0x00u8, 0x3c];
            b.extend_from_slice(&[0x99u8; 16]);
            b
        }).collect();
        let q8_0: Vec<u8> = (0..nblocks).flat_map(|_| {
            let mut b = vec![0x00u8, 0x3c];
            b.extend_from_slice(&[1u8; 32]);
            b
        }).collect();
        let want = vec![x.iter().sum::<f32>(); NROWS];
        for (dtype, bytes) in [(2u32, q4_0), (8u32, q8_0)] {
            let w = gpu.alloc::<u8>(bytes.len()).expect("w");
            w.copy_from_host(&bytes).expect("h2d w");
            let rc = unsafe {
                dequant_matvec_by_dtype_raw(dtype, w.as_ptr(), x_dev.as_ptr(), out.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32)
            };
            assert_eq!(rc, 0, "dtype {dtype} rc");
            let mut got = vec![0f32; NROWS];
            out.copy_to_host(&mut got).expect("d2h");
            assert_close(&got, &want, &format!("dtype {dtype}"));
        }
        for dtype in [12u32, 13, 14] {
            let bytes = NROWS * bytes_per_256(dtype);
            let w = gpu.alloc::<u8>(bytes).expect("w");
            w.copy_from_host(&vec![0u8; bytes]).expect("h2d w");
            out.copy_from_host(&vec![7.0f32; NROWS]).expect("fill");
            let rc = unsafe {
                dequant_matvec_by_dtype_raw(dtype, w.as_ptr(), x_dev.as_ptr(), out.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32)
            };
            assert_eq!(rc, 0, "dtype {dtype} rc");
            let mut got = vec![9.0f32; NROWS];
            out.copy_to_host(&mut got).expect("d2h");
            assert!(got.iter().all(|v| *v == 0.0), "dtype {dtype} output {got:?}");
        }
        let w = gpu.alloc::<u8>(64).expect("w");
        let rc = unsafe {
            dequant_matvec_by_dtype_raw(99, w.as_ptr(), x_dev.as_ptr(), out.as_mut_ptr(),
                NROWS as i32, NCOLS as i32)
        };
        assert_eq!(rc, -1, "unknown dtype");
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w3 {
    // WP28e (t199): wave-3 coverage tests; the existing cov_tests modules above stay untouched (W3-MOD).
    // RESIDUE rows of this brief (no test, W2-GLOBAL / device fault):
    //   utils.rs batched_decode_order_enabled @584 and {closure}@586: OnceLock process global read once.
    //   utils.rs {closure}@778 (poisoned-mutex recovery) and record_decode_order_decline @798: they write the
    //     process-wide DECLINES registry or need a poisoned lock, and the decline arm of decode_order_bf16in_kq_m @841.
    //   utils.rs quant_matvec_batched @157 per-row rc != 0 return and quant_matvec_batched_with_bf16_weight_io
    //     @245 oneDNN rc != 0 fall-through lines: they need a device or library failure.
    use super::*;
    use crate::model::weights::KQuantSoa;
    use laiath_kernels::gpu::{DeviceArena, DeviceBuffer, DeviceView, GpuDevice};

    const NCOLS: usize = 256;
    type Soa = Option<(DeviceView<u8>, DeviceView<u8>)>;
    const F16_ONE: [u8; 2] = [0x00, 0x3c];
    const F16_TWO: [u8; 2] = [0x00, 0x40];

    struct EnvGuard {
        name: &'static str,
        prev: Option<String>,
    }

    impl EnvGuard {
        fn set(name: &'static str, val: &str) -> Self {
            let prev = std::env::var(name).ok();
            // SAFETY: tests run with --test-threads=1; the previous value is restored in Drop.
            unsafe { std::env::set_var(name, val) };
            Self { name, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                // SAFETY: --test-threads=1; restores the value saved in `set`.
                Some(p) => unsafe { std::env::set_var(self.name, p) },
                // SAFETY: --test-threads=1; the variable was unset before `set`.
                None => unsafe { std::env::remove_var(self.name) },
            }
        }
    }

    fn bf16_bits(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    // Values are multiples of 0.25 (exact in bf16 and fp16).
    fn input_f32(m: usize) -> Vec<f32> {
        (0..m * NCOLS)
            .map(|i| {
                let (t, k) = (i / NCOLS, i % NCOLS);
                ((t * 7 + k * 3) % 11) as f32 * 0.25 - 1.0
            })
            .collect()
    }

    // Constant-weight kernels give out[t][n] == scale * sum_k x[t][k] for every weight row n.
    fn want_sums(x: &[f32], m: usize, nrows: usize, scale: f32) -> Vec<f32> {
        (0..m)
            .flat_map(|t| {
                let s: f32 = x[t * NCOLS..(t + 1) * NCOLS].iter().sum();
                std::iter::repeat(s * scale).take(nrows)
            })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what} length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 0.05 + 0.02 * w.abs();
            assert!((g - w).abs() <= tol, "{what}[{i}]: got {g} want {w}");
        }
    }

    fn check_sums(rc: i32, got: &[f32], want: &[f32], what: &str) {
        assert_eq!(rc, 0, "{what} rc");
        assert_close(got, want, what);
    }

    fn check_zero(rc: i32, got: &[f32], what: &str) {
        assert_eq!(rc, 0, "{what} rc");
        assert!(got.iter().all(|v| *v == 0.0), "{what} output not zero: {:?}", &got[..got.len().min(4)]);
    }

    // A declined call returns -1 before any launch: the 7.0 pre-fill stays.
    fn check_untouched(rc: i32, got: &[f32], what: &str) {
        assert_eq!(rc, -1, "{what} rc");
        assert!(got.iter().all(|v| *v == 7.0), "{what} output was written");
    }

    fn init_gpu() -> super::gpu_test_lock::LockedGpu {
        super::gpu_test_lock::locked_gpu()
    }

    fn upload(arena: &mut DeviceArena, bytes: &[u8]) -> DeviceView<u8> {
        let v = arena.alloc::<u8>(bytes.len()).expect("arena alloc");
        v.copy_from_host(bytes).expect("h2d");
        v
    }

    fn q8_pair(arena: &mut DeviceArena, nrows: usize, scale: [u8; 2]) -> (DeviceView<u8>, DeviceView<u8>) {
        let nblocks = nrows * NCOLS / 32;
        let scales: Vec<u8> = (0..nblocks).flat_map(|_| scale).collect();
        (upload(arena, &scales), upload(arena, &vec![1u8; nblocks * 32]))
    }

    // Q4_0 SOA with every nibble 9 (value 1) and f16 scale 1.0.
    fn q4_0_soa(arena: &mut DeviceArena, nrows: usize) -> Soa {
        let nblocks = nrows * NCOLS / 32;
        let scales: Vec<u8> = (0..nblocks).flat_map(|_| F16_ONE).collect();
        Some((upload(arena, &scales), upload(arena, &vec![0x99u8; nblocks * 16])))
    }

    fn q4_0_aos(nrows: usize) -> Vec<u8> {
        (0..nrows * NCOLS / 32)
            .flat_map(|_| {
                let mut b = F16_ONE.to_vec();
                b.extend_from_slice(&[0x99u8; 16]);
                b
            })
            .collect()
    }

    fn kq_q8(arena: &mut DeviceArena, nrows: usize, scale: [u8; 2]) -> Option<KQuantSoa> {
        let (scales, values) = q8_pair(arena, nrows, scale);
        Some(KQuantSoa::Q8_0 { scales, values })
    }

    // All-zero K-quant SOA (dtype 12 / 13 / 14): every field is nrows*NCOLS bytes, more than any kernel reads.
    fn kq_zero(arena: &mut DeviceArena, dtype: u32, nrows: usize) -> Option<KQuantSoa> {
        let n = nrows * NCOLS;
        let mut z = || upload(arena, &vec![0u8; n]);
        match dtype {
            12 => Some(KQuantSoa::Q4K { d: z(), dmin: z(), scales: z(), qs: z() }),
            13 => Some(KQuantSoa::Q5K { d: z(), dmin: z(), scales: z(), qh: z(), qs: z() }),
            14 => Some(KQuantSoa::Q6K { ql: z(), qh: z(), scales: z(), d: z() }),
            _ => panic!("kq_zero: dtype {dtype}"),
        }
    }

    fn dev_bf16(gpu: &GpuDevice, x: &[f32]) -> DeviceBuffer<u16> {
        let b = gpu.alloc::<u16>(x.len()).expect("alloc bf16");
        b.copy_from_host(&x.iter().map(|v| bf16_bits(*v)).collect::<Vec<u16>>()).expect("h2d bf16");
        b
    }

    fn dev_f32(gpu: &GpuDevice, x: &[f32]) -> DeviceBuffer<f32> {
        let b = gpu.alloc::<f32>(x.len()).expect("alloc f32");
        b.copy_from_host(x).expect("h2d f32");
        b
    }

    fn out_f32(gpu: &GpuDevice, n: usize, fill: f32) -> DeviceBuffer<f32> {
        dev_f32(gpu, &vec![fill; n])
    }

    fn out_bf16(gpu: &GpuDevice, n: usize, fill: f32) -> DeviceBuffer<u16> {
        let b = gpu.alloc::<u16>(n).expect("alloc out bf16");
        b.copy_from_host(&vec![bf16_bits(fill); n]).expect("fill bf16");
        b
    }

    fn read_f32(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).expect("d2h f32");
        v
    }

    fn read_bf16(b: &DeviceBuffer<u16>, n: usize) -> Vec<f32> {
        let mut v = vec![0u16; n];
        b.copy_to_host(&mut v).expect("d2h bf16");
        v.iter().map(|x| bf16_to_f32(*x)).collect()
    }

    /// `fa_kv_decode_pair` is pure: every gate and the (K, V) kind match.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_fa_kv_decode_pair_arms() {
        let (q4, q6) = (Some(KqKind::Q4K), Some(KqKind::Q6K));
        assert_eq!(fa_kv_decode_pair(false, true, 8, 8, true, true, None, None, 64, 64), None, "flag off");
        assert_eq!(fa_kv_decode_pair(true, false, 8, 8, true, true, None, None, 64, 64), None, "no bf16in");
        assert_eq!(fa_kv_decode_pair(true, true, 8, 8, true, true, None, None, 64, 128), None, "dim mismatch");
        assert_eq!(fa_kv_decode_pair(true, true, 8, 8, true, true, None, None, 64, 64), Some(KvPair::Q8_0Q8_0));
        assert_eq!(fa_kv_decode_pair(true, true, 8, 8, true, false, None, None, 64, 64), None, "V not legacy soa");
        assert_eq!(fa_kv_decode_pair(true, true, 12, 8, true, true, None, None, 64, 64), None, "K not Q8_0");
        assert_eq!(fa_kv_decode_pair(true, true, 12, 12, false, false, q4, q4, 64, 64), Some(KvPair::Q4KQ4K));
        assert_eq!(fa_kv_decode_pair(true, true, 12, 14, false, false, q4, q6, 64, 64), Some(KvPair::Q4KQ6K));
        assert_eq!(fa_kv_decode_pair(true, true, 14, 12, false, false, q6, q4, 64, 64), None, "Q6K/Q4K");
        assert_eq!(fa_kv_decode_pair(true, true, 12, 12, false, false, q4, None, 64, 64), None, "V none");
        assert_eq!(fa_kv_decode_pair(true, true, 12, 12, false, false, None, None, 64, 64), None, "none/none");
    }

    /// `has_bf16_matvec_input` and `has_kquant_bf16io` over the dtype x soa x kq_soa grid.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_bf16_input_predicates_grid() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 22).expect("arena");
        let soa = q4_0_soa(&mut arena, 32);
        let no_soa: Soa = None;
        let no_kq: Option<KQuantSoa> = None;
        let q8 = kq_q8(&mut arena, 32, F16_ONE);
        let q4k = kq_zero(&mut arena, 12, 32);
        assert!(has_bf16_matvec_input(2, &soa, &no_kq), "Q4_0 legacy soa");
        assert!(!has_bf16_matvec_input(2, &no_soa, &no_kq), "Q4_0 without soa");
        assert!(has_bf16_matvec_input(8, &no_soa, &q8), "Q8_0 kq soa");
        assert!(has_bf16_matvec_input(12, &no_soa, &q4k), "Q4_K kq soa");
        assert!(!has_bf16_matvec_input(12, &no_soa, &no_kq), "Q4_K without kq soa");
        assert!(!has_bf16_matvec_input(8, &soa, &no_kq), "legacy soa only counts for Q4_0");
        assert!(has_kquant_bf16io(8, &q8));
        assert!(has_kquant_bf16io(12, &q4k));
        assert!(!has_kquant_bf16io(14, &no_kq), "no kq soa");
    }

    /// `quant_matvec_bf16in`: Q4_0 legacy soa (and its missing-soa -1), Q8_0 constant
    /// weights through the kq hook, K-quant zero weights, and the no-kq -1 arm.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_quant_matvec_bf16in_dispatch_arms() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 23).expect("arena");
        let nr = 32usize;
        let x = input_f32(1);
        let xd = dev_bf16(&gpu, &x);
        let want = want_sums(&x, 1, nr, 1.0);
        let soa = q4_0_soa(&mut arena, nr);
        let no_soa: Soa = None;
        let no_kq: Option<KQuantSoa> = None;
        let call = |dtype: u32, s: &Soa, kq: &Option<KQuantSoa>| {
            let out = out_f32(&gpu, nr, 7.0);
            let rc = unsafe {
                quant_matvec_bf16in(dtype, std::ptr::null(), s, kq, xd.as_ptr(), out.as_mut_ptr(),
                    nr as i32, NCOLS as i32)
            };
            (rc, read_f32(&out, nr))
        };
        let (rc, got) = call(2, &soa, &no_kq);
        check_sums(rc, &got, &want, "q4_0 soa");
        let q8 = kq_q8(&mut arena, nr, F16_ONE);
        let (rc, got) = call(8, &no_soa, &q8);
        check_sums(rc, &got, &want, "q8_0 kq hook");
        for dtype in [12u32, 13, 14] {
            let kq = kq_zero(&mut arena, dtype, nr);
            let (rc, got) = call(dtype, &no_soa, &kq);
            check_zero(rc, &got, &format!("dtype {dtype} zero weights"));
        }
    }

    /// `quant_matvec_bf16_m` (Q4_0 soa bf16 out): direct m=4, balanced split m=20,
    /// and every -1 arm (dtype, m range, missing soa on the direct and the split path).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_quant_matvec_bf16_m_split_and_rejects() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 20).expect("arena");
        let nr = 32usize;
        let soa = q4_0_soa(&mut arena, nr);
        let no_soa: Soa = None;
        for m in [4usize, 20] {
            let x = input_f32(m);
            let xd = dev_bf16(&gpu, &x);
            let out = out_bf16(&gpu, m * nr, 7.0);
            let rc = unsafe {
                quant_matvec_bf16_m(2, std::ptr::null(), &soa, xd.as_ptr(), out.as_mut_ptr(),
                    nr as i32, NCOLS as i32, m as i32)
            };
            check_sums(rc, &read_bf16(&out, m * nr), &want_sums(&x, m, nr, 1.0), &format!("bf16_m m={m}"));
        }
        let xd = dev_bf16(&gpu, &input_f32(20));
        let out = out_bf16(&gpu, 20 * nr, 7.0);
        let call = |dtype: u32, s: &Soa, m: i32| unsafe {
            quant_matvec_bf16_m(dtype, std::ptr::null(), s, xd.as_ptr(), out.as_mut_ptr(),
                nr as i32, NCOLS as i32, m)
        };
        assert_eq!(call(8, &soa, 4), -1, "dtype != 2");
        assert_eq!(call(2, &soa, 0), -1, "m = 0");
        assert_eq!(call(2, &soa, 33), -1, "m = 33");
        assert_eq!(call(2, &no_soa, 4), -1, "no soa");
        assert_eq!(call(2, &no_soa, 20), -1, "no soa, split path propagates rc1");
    }

    /// `quant_matvec_batched` fall-through arms: Q4_0 without soa (AOS per-row loop) and a
    /// row count that is not a multiple of 32 (soa GEMV loop instead of the DPAS GEMM).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_quant_matvec_batched_fallthrough_arms() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 20).expect("arena");
        let m = QUANT_MATVEC_BATCHED_THRESHOLD as usize;
        let x = input_f32(m);
        let xd = dev_f32(&gpu, &x);
        let nr = 32usize;
        let aos = q4_0_aos(nr);
        let w = gpu.alloc::<u8>(aos.len()).expect("aos w");
        w.copy_from_host(&aos).expect("h2d aos");
        let no_soa: Soa = None;
        let out = out_f32(&gpu, m * nr, 7.0);
        let rc = unsafe {
            quant_matvec_batched(2, w.as_ptr(), &no_soa, xd.as_ptr(), out.as_mut_ptr(),
                m as i32, nr as i32, NCOLS as i32)
        };
        check_sums(rc, &read_f32(&out, m * nr), &want_sums(&x, m, nr, 1.0), "q4_0 aos loop");
        // nrows = 48: 48 % 32 != 0, so the GEMM guard fails and the soa GEMV loop runs.
        let nr = 48usize;
        let soa = q4_0_soa(&mut arena, nr);
        let out = out_f32(&gpu, m * nr, 7.0);
        let rc = unsafe {
            quant_matvec_batched(2, std::ptr::null(), &soa, xd.as_ptr(), out.as_mut_ptr(),
                m as i32, nr as i32, NCOLS as i32)
        };
        check_sums(rc, &read_f32(&out, m * nr), &want_sums(&x, m, nr, 1.0), "q4_0 soa loop nrows=48");
    }

    fn fused(gpu: &GpuDevice, kd: u32, kk: &Option<KQuantSoa>, vd: u32, vk: &Option<KQuantSoa>,
             x: &DeviceBuffer<u16>, nrows: usize, m: usize) -> (i32, Vec<f32>, Vec<f32>) {
        let ko = out_f32(gpu, m * nrows, 7.0);
        let vo = out_f32(gpu, m * nrows, 7.0);
        let rc = unsafe {
            quant_matvec_bf16in_kv_fused_m(kd, kk, vd, vk, x.as_ptr(), ko.as_mut_ptr(), vo.as_mut_ptr(),
                nrows as i32, NCOLS as i32, m as i32)
        };
        (rc, read_f32(&ko, m * nrows), read_f32(&vo, m * nrows))
    }

    /// `quant_matvec_bf16in_kv_fused_m`: m range, the Q8_0 m==2 perf decline, fused kernels with
    /// known outputs, the balanced split, and `ref_uses_dpas` declines (wide m>15 arm, narrow
    /// m in 6..=15 arm, RowInvariantMultiM turning the wide arm off).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_kv_fused_m_decline_and_dispatch() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 26).expect("arena");

        // nrows = 32: below the DPAS row floor, so ref_uses_dpas is false.
        let nr = 32usize;
        let x2d = dev_bf16(&gpu, &input_f32(2));
        let q8k = kq_q8(&mut arena, nr, F16_ONE);
        let q8v = kq_q8(&mut arena, nr, F16_TWO);
        let (rc, k, v) = fused(&gpu, 8, &q8k, 8, &q8v, &x2d, nr, 1);
        check_untouched(rc, &k, "m=1 K");
        check_untouched(rc, &v, "m=1 V");
        let (rc, k, v) = fused(&gpu, 8, &q8k, 8, &q8v, &x2d, nr, 33);
        check_untouched(rc, &k, "m=33 K");
        check_untouched(rc, &v, "m=33 V");
        let (rc, k, v) = fused(&gpu, 8, &q8k, 8, &q8v, &x2d, nr, 2);
        check_untouched(rc, &k, "Q8_0/Q8_0 m=2 perf decline K");
        check_untouched(rc, &v, "Q8_0/Q8_0 m=2 perf decline V");
        let x4 = input_f32(4);
        let x4d = dev_bf16(&gpu, &x4);
        let (rc, k, v) = fused(&gpu, 8, &q8k, 8, &q8v, &x4d, nr, 4);
        check_sums(rc, &k, &want_sums(&x4, 4, nr, 1.0), "q8_0/q8_0 m=4 K");
        assert_close(&v, &want_sums(&x4, 4, nr, 2.0), "q8_0/q8_0 m=4 V");
        let z4a = kq_zero(&mut arena, 12, nr);
        let z4b = kq_zero(&mut arena, 12, nr);
        let z6 = kq_zero(&mut arena, 14, nr);
        let (rc, k, v) = fused(&gpu, 12, &z4a, 12, &z4b, &x4d, nr, 4);
        check_zero(rc, &k, "q4k/q4k m=4 K");
        check_zero(rc, &v, "q4k/q4k m=4 V");
        let (rc, k, v) = fused(&gpu, 12, &z4a, 14, &z6, &x4d, nr, 4);
        check_zero(rc, &k, "q4k/q6k m=4 K");
        check_zero(rc, &v, "q4k/q6k m=4 V");
        let (rc, _, _) = fused(&gpu, 14, &z6, 12, &z4a, &x4d, nr, 4);
        assert_eq!(rc, -1, "q6k/q4k pair has no fused kernel");
        let x20d = dev_bf16(&gpu, &input_f32(20));
        let (rc, k, v) = fused(&gpu, 12, &z4a, 12, &z4b, &x20d, nr, 20);
        check_zero(rc, &k, "q4k/q4k m=20 split K");
        check_zero(rc, &v, "q4k/q4k m=20 split V");
        let (rc, _, _) = fused(&gpu, 14, &z6, 12, &z4a, &x20d, nr, 20);
        assert_eq!(rc, -1, "split propagates rc1 of an unsupported pair");

        // nrows = 1024: eligible for the reference DPAS arms, so the fused call declines.
        let nr = 1024usize;
        let q8a = kq_q8(&mut arena, nr, F16_ONE);
        let q8b = kq_q8(&mut arena, nr, F16_ONE);
        let q4a = kq_zero(&mut arena, 12, nr);
        let q4b = kq_zero(&mut arena, 12, nr);
        let q5 = kq_zero(&mut arena, 13, nr);
        let q6 = kq_zero(&mut arena, 14, nr);
        let (rc, k, _) = fused(&gpu, 8, &q8a, 12, &q4a, &x20d, nr, 20);
        check_untouched(rc, &k, "wide arm Q8_0 K");
        let (rc, k, _) = fused(&gpu, 13, &q5, 12, &q4a, &x20d, nr, 20);
        check_untouched(rc, &k, "wide arm Q5_K K");
        let (rc, k, _) = fused(&gpu, 14, &q6, 12, &q4a, &x20d, nr, 20);
        check_untouched(rc, &k, "wide arm Q6_K K");
        {
            let _ri = RowInvariantMultiM::enter();
            let (rc, k, v) = fused(&gpu, 12, &q4a, 12, &q4b, &x20d, nr, 20);
            check_zero(rc, &k, "RowInvariantMultiM q4k/q4k m=20 K");
            check_zero(rc, &v, "RowInvariantMultiM q4k/q4k m=20 V");
        }
        // m < 6: no narrow DPAS arm, the fused Q8_0 kernel runs.
        let (rc, k, v) = fused(&gpu, 8, &q8a, 8, &q8b, &x4d, nr, 4);
        check_sums(rc, &k, &want_sums(&x4, 4, nr, 1.0), "nrows=1024 q8_0 m=4 K");
        assert_close(&v, &want_sums(&x4, 4, nr, 1.0), "nrows=1024 q8_0 m=4 V");
        // m in 6..=15: Q8_0 / Q6_K decline, Q4_K does not.
        let x8d = dev_bf16(&gpu, &input_f32(8));
        let (rc, k, _) = fused(&gpu, 8, &q8a, 8, &q8b, &x8d, nr, 8);
        check_untouched(rc, &k, "narrow arm Q8_0");
        let (rc, k, _) = fused(&gpu, 14, &q6, 12, &q4a, &x8d, nr, 8);
        check_untouched(rc, &k, "narrow arm Q6_K");
        let (rc, k, v) = fused(&gpu, 12, &q4a, 12, &q4b, &x8d, nr, 8);
        check_zero(rc, &k, "narrow arm q4k/q4k K");
        check_zero(rc, &v, "narrow arm q4k/q4k V");
    }

    fn kq_in(gpu: &GpuDevice, dtype: u32, kq: &Option<KQuantSoa>, x: &DeviceBuffer<u16>,
             nrows: usize, m: i32) -> (i32, Vec<f32>) {
        let n = (m.max(1) as usize) * nrows;
        let out = out_f32(gpu, n, 7.0);
        let rc = unsafe {
            quant_matvec_bf16in_kq_m(dtype, kq, x.as_ptr(), out.as_mut_ptr(), nrows as i32, NCOLS as i32, m)
        };
        (rc, read_f32(&out, n))
    }

    fn kq_io(gpu: &GpuDevice, dtype: u32, kq: &Option<KQuantSoa>, x: &DeviceBuffer<u16>,
             nrows: usize, m: i32) -> (i32, Vec<f32>) {
        let n = (m.max(1) as usize) * nrows;
        let out = out_bf16(gpu, n, 7.0);
        let rc = unsafe {
            quant_matvec_bf16io_kq_m(dtype, kq, x.as_ptr(), out.as_mut_ptr(), nrows as i32, NCOLS as i32, m)
        };
        (rc, read_bf16(&out, n))
    }

    /// `quant_matvec_bf16in_kq_m` end to end: range checks, DecodeOrderM and RowInvariantMultiM
    /// scopes, the wide m>15 arm (DPAS-eligible nrows=1024 and the split at nrows=32), and the
    /// per-dtype m<=15 arms. Q8_0 uses constant weights (output = row sum), K-quants zero weights.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_bf16in_kq_m_arms() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 26).expect("arena");
        let none_kq: Option<KQuantSoa> = None;
        let (x4, x9, x20) = (input_f32(4), input_f32(9), input_f32(20));
        let (x4d, x9d, x20d) = (dev_bf16(&gpu, &x4), dev_bf16(&gpu, &x9), dev_bf16(&gpu, &x20));

        let nr = 32usize;
        let q8 = kq_q8(&mut arena, nr, F16_ONE);
        let z4 = kq_zero(&mut arena, 12, nr);
        let z5 = kq_zero(&mut arena, 13, nr);
        let z6 = kq_zero(&mut arena, 14, nr);
        let (rc, got) = kq_in(&gpu, 8, &q8, &x4d, nr, 0);
        check_untouched(rc, &got, "m=0");
        let (rc, got) = kq_in(&gpu, 8, &q8, &x4d, nr, 33);
        check_untouched(rc, &got, "m=33");
        {
            let _dec = DecodeOrderM::enter();
            let (rc, got) = kq_in(&gpu, 8, &q8, &x4d, nr, 4);
            check_sums(rc, &got, &want_sums(&x4, 4, nr, 1.0), "decode-order q8_0 m=4");
            let (rc, got) = kq_in(&gpu, 14, &z6, &x4d, nr, 4);
            check_zero(rc, &got, "decode-order q6_k m=4");
        }
        {
            let _ri = RowInvariantMultiM::enter();
            for (dtype, kq) in [(14u32, &z6), (12, &z4), (13, &z5)] {
                let (rc, got) = kq_in(&gpu, dtype, kq, &x20d, nr, 20);
                check_zero(rc, &got, &format!("RowInvariantMultiM grid-split dtype {dtype} m=20"));
            }
            let (rc, got) = kq_in(&gpu, 8, &q8, &x20d, nr, 20);
            check_sums(rc, &got, &want_sums(&x20, 20, nr, 1.0), "RowInvariantMultiM q8_0 split m=20");
        }
        let (rc, got) = kq_in(&gpu, 8, &q8, &x20d, nr, 20);
        check_sums(rc, &got, &want_sums(&x20, 20, nr, 1.0), "split q8_0 m=20");
        let (rc, got) = kq_in(&gpu, 12, &z4, &x20d, nr, 20);
        check_zero(rc, &got, "split q4_k m=20");
        let (rc, got) = kq_in(&gpu, 8, &q8, &x4d, nr, 4);
        check_sums(rc, &got, &want_sums(&x4, 4, nr, 1.0), "soa q8_0 m=4");
        for (dtype, kq) in [(12u32, &z4), (13, &z5), (14, &z6)] {
            let (rc, got) = kq_in(&gpu, dtype, kq, &x4d, nr, 4);
            check_zero(rc, &got, &format!("soa dtype {dtype} m=4"));
        }
        let (rc, got) = kq_in(&gpu, 8, &none_kq, &x4d, nr, 4);
        check_untouched(rc, &got, "no kq soa");

        // nrows = 1024: DPAS-eligible shapes (a failing DPAS launch falls back to the SOA arms;
        // both give the same constant-weight output).
        let nr = 1024usize;
        let q8 = kq_q8(&mut arena, nr, F16_ONE);
        let z4 = kq_zero(&mut arena, 12, nr);
        let z5 = kq_zero(&mut arena, 13, nr);
        let z6 = kq_zero(&mut arena, 14, nr);
        let (rc, got) = kq_in(&gpu, 8, &q8, &x20d, nr, 20);
        check_sums(rc, &got, &want_sums(&x20, 20, nr, 1.0), "wide q8_0 m=20 nrows=1024");
        for (dtype, kq) in [(14u32, &z6), (12, &z4), (13, &z5)] {
            let (rc, got) = kq_in(&gpu, dtype, kq, &x20d, nr, 20);
            check_zero(rc, &got, &format!("wide dtype {dtype} m=20 nrows=1024"));
        }
        let (rc, got) = kq_in(&gpu, 8, &q8, &x9d, nr, 9);
        check_sums(rc, &got, &want_sums(&x9, 9, nr, 1.0), "q8_0 m=9 nrows=1024");
        let (rc, got) = kq_in(&gpu, 14, &z6, &x9d, nr, 9);
        check_zero(rc, &got, "q6_k m=9 nrows=1024");
        let (rc, got) = kq_in(&gpu, 12, &z4, &x9d, nr, 9);
        check_zero(rc, &got, "q4_k m=9 nrows=1024");
        let x1d = dev_bf16(&gpu, &input_f32(1));
        let (rc, got) = kq_in(&gpu, 12, &z4, &x1d, nr, 1);
        check_zero(rc, &got, "q4_k m=1 nrows=1024");
    }

    /// `quant_matvec_bf16io_kq_m` (bf16 output): same grid as the bf16in twin, plus the wide
    /// bf16-out Q8_0 DPAS arm. Outputs are bf16-rounded, compared with the shared tolerance.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_bf16io_kq_m_arms() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 26).expect("arena");
        let none_kq: Option<KQuantSoa> = None;
        let (x4, x20) = (input_f32(4), input_f32(20));
        let (x4d, x20d) = (dev_bf16(&gpu, &x4), dev_bf16(&gpu, &x20));

        let nr = 32usize;
        let q8 = kq_q8(&mut arena, nr, F16_ONE);
        let z4 = kq_zero(&mut arena, 12, nr);
        let z5 = kq_zero(&mut arena, 13, nr);
        let z6 = kq_zero(&mut arena, 14, nr);
        let (rc, got) = kq_io(&gpu, 8, &q8, &x4d, nr, 0);
        check_untouched(rc, &got, "m=0");
        let (rc, got) = kq_io(&gpu, 8, &q8, &x4d, nr, 33);
        check_untouched(rc, &got, "m=33");
        {
            let _dec = DecodeOrderM::enter();
            let (rc, got) = kq_io(&gpu, 8, &q8, &x4d, nr, 4);
            check_sums(rc, &got, &want_sums(&x4, 4, nr, 1.0), "decode-order q8_0 bf16io m=4");
        }
        {
            let _ri = RowInvariantMultiM::enter();
            for (dtype, kq) in [(14u32, &z6), (12, &z4), (13, &z5)] {
                let (rc, got) = kq_io(&gpu, dtype, kq, &x20d, nr, 20);
                check_zero(rc, &got, &format!("RowInvariantMultiM grid-split dtype {dtype} m=20"));
            }
            let (rc, got) = kq_io(&gpu, 8, &q8, &x20d, nr, 20);
            check_sums(rc, &got, &want_sums(&x20, 20, nr, 1.0), "RowInvariantMultiM q8_0 split m=20");
        }
        let (rc, got) = kq_io(&gpu, 8, &q8, &x20d, nr, 20);
        check_sums(rc, &got, &want_sums(&x20, 20, nr, 1.0), "split q8_0 m=20");
        let (rc, got) = kq_io(&gpu, 14, &z6, &x20d, nr, 20);
        check_zero(rc, &got, "split q6_k m=20");
        let (rc, got) = kq_io(&gpu, 8, &q8, &x4d, nr, 4);
        check_sums(rc, &got, &want_sums(&x4, 4, nr, 1.0), "soa q8_0 m=4");
        for (dtype, kq) in [(12u32, &z4), (13, &z5), (14, &z6)] {
            let (rc, got) = kq_io(&gpu, dtype, kq, &x4d, nr, 4);
            check_zero(rc, &got, &format!("soa dtype {dtype} m=4"));
        }
        let (rc, got) = kq_io(&gpu, 8, &none_kq, &x4d, nr, 4);
        check_untouched(rc, &got, "no kq soa");

        let nr = 1024usize;
        let q8 = kq_q8(&mut arena, nr, F16_ONE);
        let z6 = kq_zero(&mut arena, 14, nr);
        let (rc, got) = kq_io(&gpu, 8, &q8, &x20d, nr, 20);
        check_sums(rc, &got, &want_sums(&x20, 20, nr, 1.0), "wide q8_0 bf16io m=20 nrows=1024");
        let (rc, got) = kq_io(&gpu, 14, &z6, &x20d, nr, 20);
        check_zero(rc, &got, "wide q6_k bf16io m=20 nrows=1024");
    }

    fn soa_kq(gpu: &GpuDevice, dtype: u32, packed: *const u8, soa: &Soa, kq: &Option<KQuantSoa>,
              x: &DeviceBuffer<f32>, nrows: usize, m: usize) -> (i32, Vec<f32>) {
        let out = out_f32(gpu, m * nrows, 7.0);
        let rc = unsafe {
            quant_matvec_batched_soa_kq(dtype, packed, soa, kq, x.as_ptr(), out.as_mut_ptr(),
                m as i32, nrows as i32, NCOLS as i32, gpu)
        };
        (rc, read_f32(&out, m * nrows))
    }

    /// `quant_matvec_batched_soa_kq`: the m>64 oneDNN arms (Q4_0, Q8_0 soa pair, K-quants), the
    /// per-call env gates switched off in turn (set and restored in the test), and the m<=64
    /// aosparity / per-token fallback arms. Constant weights -> row sums, zero weights -> 0.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_soa_kq_prefill_arms() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 24).expect("arena");
        let nr = 32usize;
        let none_kq: Option<KQuantSoa> = None;
        let no_soa: Soa = None;
        let null = std::ptr::null::<u8>();
        let (x65, x4) = (input_f32(65), input_f32(4));
        let (x65d, x4d) = (dev_f32(&gpu, &x65), dev_f32(&gpu, &x4));
        let (w65, w4) = (want_sums(&x65, 65, nr, 1.0), want_sums(&x4, 4, nr, 1.0));
        let soa4 = q4_0_soa(&mut arena, nr);
        let soa8 = Some(q8_pair(&mut arena, nr, F16_ONE));

        // Q4_0, m > 64: oneDNN arm, then each gate off -> DPAS GEMM.
        let (rc, got) = soa_kq(&gpu, 2, null, &soa4, &none_kq, &x65d, nr, 65);
        check_sums(rc, &got, &w65, "q4_0 m=65 oneDNN");
        for name in ["LAIATH_PREFILL_M64_ONEDNN_Q4_0", "LAIATH_PREFILL_M64_ONEDNN"] {
            let _g = EnvGuard::set(name, "0");
            let (rc, got) = soa_kq(&gpu, 2, null, &soa4, &none_kq, &x65d, nr, 65);
            check_sums(rc, &got, &w65, &format!("q4_0 m=65 with {name}=0"));
        }
        // Q4_0 without soa: per-token AOS loop.
        let aos = q4_0_aos(nr);
        let aos_dev = gpu.alloc::<u8>(aos.len()).expect("aos");
        aos_dev.copy_from_host(&aos).expect("h2d aos");
        let (rc, got) = soa_kq(&gpu, 2, aos_dev.as_ptr(), &no_soa, &none_kq, &x65d, nr, 65);
        check_sums(rc, &got, &w65, "q4_0 m=65 aos loop");

        // Q8_0 soa pair with kq_soa None, m > 64: oneDNN soa arm (debug print on), gate off.
        {
            let _dbg = EnvGuard::set("LAIATH_DBG_DISPATCH", "1");
            let (rc, got) = soa_kq(&gpu, 8, null, &soa8, &none_kq, &x65d, nr, 65);
            check_sums(rc, &got, &w65, "q8_0 soa m=65 oneDNN");
        }
        {
            let _g = EnvGuard::set("LAIATH_PREFILL_M64_ONEDNN_Q8_0_SOA", "0");
            let (rc, got) = soa_kq(&gpu, 8, null, &soa8, &none_kq, &x65d, nr, 65);
            check_sums(rc, &got, &w65, "q8_0 soa m=65 gate off");
        }

        // Q8_0 KQuantSoa, m > 64: oneDNN arm, gate off -> SOA aosparity loop.
        let kq8 = kq_q8(&mut arena, nr, F16_ONE);
        let (rc, got) = soa_kq(&gpu, 8, null, &no_soa, &kq8, &x65d, nr, 65);
        check_sums(rc, &got, &w65, "q8_0 kq m=65 oneDNN");
        {
            let _g = EnvGuard::set("LAIATH_PREFILL_M64_ONEDNN_Q8_0", "0");
            let (rc, got) = soa_kq(&gpu, 8, null, &no_soa, &kq8, &x65d, nr, 65);
            check_sums(rc, &got, &w65, "q8_0 kq m=65 gate off");
        }
        // K-quants, zero weights: m > 64 (oneDNN), gate off (aosparity loop), then m <= 64.
        for (dtype, gate) in [
            (12u32, "LAIATH_PREFILL_M64_ONEDNN_Q4K"),
            (13, "LAIATH_PREFILL_M64_ONEDNN_Q5K"),
            (14, "LAIATH_PREFILL_M64_ONEDNN_Q6K"),
        ] {
            let kq = kq_zero(&mut arena, dtype, nr);
            let (rc, got) = soa_kq(&gpu, dtype, null, &no_soa, &kq, &x65d, nr, 65);
            check_zero(rc, &got, &format!("dtype {dtype} m=65 oneDNN"));
            {
                let _g = EnvGuard::set(gate, "0");
                let (rc, got) = soa_kq(&gpu, dtype, null, &no_soa, &kq, &x65d, nr, 65);
                check_zero(rc, &got, &format!("dtype {dtype} m=65 {gate}=0"));
            }
            let (rc, got) = soa_kq(&gpu, dtype, null, &no_soa, &kq, &x4d, nr, 4);
            check_zero(rc, &got, &format!("dtype {dtype} m=4 aosparity"));
        }
        // m <= 64 with the dispatch debug line.
        {
            let _dbg = EnvGuard::set("LAIATH_DBG_DISPATCH", "1");
            let (rc, got) = soa_kq(&gpu, 8, null, &no_soa, &kq8, &x4d, nr, 4);
            check_sums(rc, &got, &w4, "q8_0 kq m=4 aosparity");
            for dtype in [12u32, 13, 14] {
                let kq = kq_zero(&mut arena, dtype, nr);
                let (rc, got) = soa_kq(&gpu, dtype, null, &no_soa, &kq, &x4d, nr, 4);
                check_zero(rc, &got, &format!("dtype {dtype} m=4 debug print"));
            }
            let (rc, got) = soa_kq(&gpu, 8, null, &soa8, &none_kq, &x4d, nr, 4);
            check_sums(rc, &got, &w4, "q8_0 soa m=4 debug print, kq none");
        }
        // SOA routing gates off -> the per-token fallback with the soa pair.
        for name in ["LAIATH_PREFILL_SOA_KQ", "LAIATH_PREFILL_SOA_KQ_Q8_0"] {
            let _g = EnvGuard::set(name, "0");
            let (rc, got) = soa_kq(&gpu, 8, null, &soa8, &kq8, &x4d, nr, 4);
            check_sums(rc, &got, &w4, &format!("q8_0 m=4 with {name}=0"));
        }
        // f32 weights, kq none: per-token f32 matvec, host dot product reference.
        let w_f32: Vec<f32> = (0..nr * NCOLS)
            .map(|i| (((i / NCOLS) * 5 + (i % NCOLS) * 2) % 7) as f32 * 0.125 - 0.25)
            .collect();
        let w_dev = dev_f32(&gpu, &w_f32);
        let want: Vec<f32> = (0..4 * nr)
            .map(|i| {
                let (t, n) = (i / nr, i % nr);
                (0..NCOLS).map(|k| w_f32[n * NCOLS + k] * x4[t * NCOLS + k]).sum()
            })
            .collect();
        let (rc, got) = soa_kq(&gpu, 0, w_dev.as_ptr() as *const u8, &no_soa, &none_kq, &x4d, nr, 4);
        check_sums(rc, &got, &want, "f32 per-token fallback");
    }

    /// `quant_matvec_batched_soa_kq_bf16in` (bf16-input oneDNN arms and every gate that skips them)
    /// and `quant_matvec_batched_soa_kq_bf16out` (oneDNN bf16-out arms, -1 arms).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28e_soa_kq_bf16in_and_bf16out_arms() {
        let gpu = init_gpu();
        let mut arena = DeviceArena::new(&gpu, 1 << 24).expect("arena");
        let nr = 32usize;
        let none_kq: Option<KQuantSoa> = None;
        let no_soa: Soa = None;
        let null = std::ptr::null::<u8>();
        let (x65, x4) = (input_f32(65), input_f32(4));
        let (x65d, x4d) = (dev_f32(&gpu, &x65), dev_f32(&gpu, &x4));
        let (x65b, x4b) = (dev_bf16(&gpu, &x65), dev_bf16(&gpu, &x4));
        let (w65, w4) = (want_sums(&x65, 65, nr, 1.0), want_sums(&x4, 4, nr, 1.0));
        let soa4 = q4_0_soa(&mut arena, nr);
        let kq8 = kq_q8(&mut arena, nr, F16_ONE);
        let z4 = kq_zero(&mut arena, 12, nr);
        let z5 = kq_zero(&mut arena, 13, nr);
        let z6 = kq_zero(&mut arena, 14, nr);

        let call_in = |dtype: u32, soa: &Soa, kq: &Option<KQuantSoa>, inb: Option<&DeviceBuffer<u16>>,
                       x: &DeviceBuffer<f32>, m: usize| {
            let out = out_f32(&gpu, m * nr, 7.0);
            let rc = unsafe {
                quant_matvec_batched_soa_kq_bf16in(dtype, null, soa, kq, inb.map(|b| b.as_ptr()),
                    x.as_ptr(), out.as_mut_ptr(), m as i32, nr as i32, NCOLS as i32, &gpu)
            };
            (rc, read_f32(&out, m * nr))
        };
        // m > 64 with a bf16 shadow: oneDNN bf16-input arms.
        let (rc, got) = call_in(2, &soa4, &none_kq, Some(&x65b), &x65d, 65);
        check_sums(rc, &got, &w65, "q4_0 bf16in m=65");
        let (rc, got) = call_in(8, &no_soa, &kq8, Some(&x65b), &x65d, 65);
        check_sums(rc, &got, &w65, "q8_0 bf16in m=65");
        for (dtype, kq) in [(12u32, &z4), (13, &z5), (14, &z6)] {
            let (rc, got) = call_in(dtype, &no_soa, kq, Some(&x65b), &x65d, 65);
            check_zero(rc, &got, &format!("dtype {dtype} bf16in m=65"));
        }
        // Gates that skip the bf16-input arms fall through to the f32-input dispatcher.
        for name in ["LAIATH_PREFILL_M64_BF16IN", "LAIATH_PREFILL_M64_ONEDNN", "LAIATH_PREFILL_M64_ONEDNN_Q4_0"] {
            let _g = EnvGuard::set(name, "0");
            let (rc, got) = call_in(2, &soa4, &none_kq, Some(&x65b), &x65d, 65);
            check_sums(rc, &got, &w65, &format!("q4_0 bf16in m=65 with {name}=0"));
        }
        {
            let _g = EnvGuard::set("LAIATH_PREFILL_M64_ONEDNN_Q8_0", "0");
            let (rc, got) = call_in(8, &no_soa, &kq8, Some(&x65b), &x65d, 65);
            check_sums(rc, &got, &w65, "q8_0 bf16in m=65 q8_0 gate off");
        }
        let (rc, got) = call_in(8, &no_soa, &kq8, None, &x65d, 65);
        check_sums(rc, &got, &w65, "q8_0 m=65 without bf16 shadow");
        let (rc, got) = call_in(8, &no_soa, &kq8, Some(&x4b), &x4d, 4);
        check_sums(rc, &got, &w4, "q8_0 m=4 skips the m>64 arm");

        let call_out = |dtype: u32, kq: &Option<KQuantSoa>, m: usize| {
            let out = out_bf16(&gpu, m * nr, 7.0);
            let rc = unsafe {
                quant_matvec_batched_soa_kq_bf16out(dtype, kq, x65b.as_ptr(), out.as_mut_ptr(),
                    m as i32, nr as i32, NCOLS as i32)
            };
            (rc, read_bf16(&out, m * nr))
        };
        let (rc, got) = call_out(8, &kq8, 4);
        check_untouched(rc, &got, "bf16out m <= 64");
        {
            let _g = EnvGuard::set("LAIATH_PREFILL_M64_ONEDNN", "0");
            let (rc, got) = call_out(8, &kq8, 65);
            check_untouched(rc, &got, "bf16out with the oneDNN gate off");
        }
        let (rc, got) = call_out(8, &none_kq, 65);
        check_untouched(rc, &got, "bf16out without kq soa");
        {
            let _g = EnvGuard::set("LAIATH_PREFILL_M64_ONEDNN_Q8_0", "0");
            let (rc, got) = call_out(8, &kq8, 65);
            check_untouched(rc, &got, "bf16out q8_0 gate off");
        }
        let (rc, got) = call_out(8, &kq8, 65);
        check_sums(rc, &got, &w65, "bf16out q8_0 m=65");
        for (dtype, kq) in [(12u32, &z4), (13, &z5), (14, &z6)] {
            let (rc, got) = call_out(dtype, kq, 65);
            check_zero(rc, &got, &format!("bf16out dtype {dtype} m=65"));
        }
    }
}

#[cfg(test)]
mod bf16in_gate_tests {
    use super::bf16in_gate_open;

    /// The O-projection bf16-in gate (llama prefill `fa_obf16` direct feed):
    /// open for Q4_K at m > 64, closed by each env gate, by m <= 64, and by a
    /// dtype/SOA mismatch.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bf16in_gate_open_matches_dispatch_conditions() {
        let none = |_: &str| None;
        let off = |name: &'static str| move |k: &str| if k == name { Some("0".to_string()) } else { None };
        assert!(bf16in_gate_open(12, false, Some(12), 65, &none));
        assert!(!bf16in_gate_open(12, false, Some(12), 64, &none), "m <= 64");
        assert!(!bf16in_gate_open(12, false, Some(12), 65, &off("LAIATH_PREFILL_M64_BF16IN")));
        assert!(!bf16in_gate_open(12, false, Some(12), 65, &off("LAIATH_PREFILL_M64_ONEDNN")));
        assert!(!bf16in_gate_open(12, false, Some(12), 65, &off("LAIATH_PREFILL_M64_ONEDNN_Q4K")));
        assert!(!bf16in_gate_open(12, false, None, 65, &none), "no kq soa");
        assert!(!bf16in_gate_open(12, false, Some(14), 65, &none), "dtype/soa mismatch");
        assert!(bf16in_gate_open(2, true, None, 65, &none), "q4_0 soa");
        assert!(!bf16in_gate_open(2, true, None, 65, &off("LAIATH_PREFILL_M64_ONEDNN_Q4_0")));
        assert!(bf16in_gate_open(8, false, Some(8), 65, &none));
        assert!(!bf16in_gate_open(8, false, Some(8), 65, &off("LAIATH_PREFILL_M64_ONEDNN_Q8_0")));
    }
}

#[cfg(all(test, feature = "sycl"))]
mod embed_lookup_parallel_tests {
    use super::embed_lookup;

    /// The row-parallel `embed_lookup` (>= 64 rows per thread) must equal the
    /// one-row-at-a-time (single-thread) result bit for bit.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parallel_embed_lookup_is_bit_identical_to_row_by_row() {
        // Q8_0 (dtype 8): 32 elements per 34-byte block, f16 scale first.
        let hidden = 64usize;
        let vocab = 300usize;
        let bytes_per_row = (hidden / 32) * 34;
        let mut seed = 12345u32;
        let mut table = vec![0u8; vocab * bytes_per_row];
        for (i, b) in table.iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
            if i % 34 == 0 { *b = 0x00; }
            if i % 34 == 1 { *b = 0x3C; } // f16 scale 1.0: finite
        }
        let ids: Vec<u32> = (0..1000u32).map(|i| (i * 7919) % vocab as u32).collect();
        let all = embed_lookup(&table, 8, &ids, hidden).unwrap();
        assert_eq!(all.len(), ids.len() * hidden);
        for (t, &id) in ids.iter().enumerate() {
            let one = embed_lookup(&table, 8, &[id], hidden).unwrap();
            let got = &all[t * hidden..(t + 1) * hidden];
            assert!(one.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()), "row {t} id {id}");
        }
    }
}
