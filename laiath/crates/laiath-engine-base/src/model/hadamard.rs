// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Hadamard activation rotation for `prism.hadamard.*` GGUFs (Ternary Bonsai).
//!
//! Spec (level-2 card, `wp/WP2a.md` Facts): forward `W*x = W_f*(H*(D*x))`, i.e. sign
//! multiply first, then the normalized Sylvester WHT per consecutive 1024-block of the
//! input dimension. The tied-output / embedding inverse is `h = s * (H z)` (WHT first,
//! then the sign multiply). `gdn_v_grouped` permutes `ssm_out` inputs before the sign.
//!
//! This file holds the parsed spec, the CPU reference (oracle for the K3 device kernel
//! and the embedding inverse) and the Rust wrapper of the K3 FFI.

use std::collections::HashSet;

/// Rotation block size fixed by the spec (`prism.hadamard.block_size`).
pub const HAD_BLOCK: usize = 1024;

/// Parsed `prism.hadamard.*` metadata. `None` in `ModelConfig` when the GGUF has no
/// `prism.hadamard.version` (the unchanged path).
#[derive(Debug, Clone)]
pub struct RotationSpec {
    pub version: u32,
    pub tied_output: bool,
    pub block_size: usize,
    /// Distinct rotation widths, in `sign_widths` order.
    pub widths: Vec<usize>,
    /// One +/-1 sign vector per entry of `widths` (length = width).
    pub signs: Vec<Vec<f32>>,
    /// Tensor names whose matmul input is rotated.
    pub weight_names: HashSet<String>,
    /// Tensor names reconstructed with the inverse rotation (`token_embd.weight`).
    pub inverse_weight_names: HashSet<String>,
    pub gdn_v_grouped: bool,
}

impl RotationSpec {
    /// Sign vector for `width`, if the spec carries one.
    pub fn signs_for(&self, width: usize) -> Option<&[f32]> {
        self.widths.iter().position(|w| *w == width).map(|i| self.signs[i].as_slice())
    }

    /// True when the matmul of tensor `name` reads a rotated input.
    pub fn is_rotated(&self, name: &str) -> bool {
        self.weight_names.contains(name)
    }

    /// Sign vector to use for the inverse rotation of tensor `name` (the gathered row of
    /// width `width`); `None` when `name` is not in the inverse set.
    pub fn inverse_signs(&self, name: &str, width: usize) -> Option<&[f32]> {
        if self.inverse_weight_names.contains(name) { self.signs_for(width) } else { None }
    }
}

pub mod spec {
    //! Parse of `prism.hadamard.*` (keys: version u32, tied_output bool, block_size u32,
    //! transform str, axis str, sign_mode str, sign_widths i32[], sign_values i32[],
    //! weight_names str[], inverse_weight_names str[], gdn_v_grouped bool).
    use super::{RotationSpec, HAD_BLOCK};
    use crate::model::gguf::GgufValue;
    use anyhow::{bail, Context, Result};
    use std::collections::{HashMap, HashSet};

    const P: &str = "prism.hadamard.";

    fn int_array(v: &GgufValue) -> Option<Vec<i64>> {
        match v {
            GgufValue::Array(a) => a
                .iter()
                .map(|e| match e {
                    GgufValue::I32(x) => Some(*x as i64),
                    GgufValue::U32(x) => Some(*x as i64),
                    GgufValue::I8(x) => Some(*x as i64),
                    GgufValue::U8(x) => Some(*x as i64),
                    GgufValue::I16(x) => Some(*x as i64),
                    GgufValue::U16(x) => Some(*x as i64),
                    GgufValue::I64(x) => Some(*x),
                    GgufValue::U64(x) => Some(*x as i64),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    fn str_set(v: Option<&GgufValue>) -> Option<HashSet<String>> {
        match v {
            None => Some(HashSet::new()),
            Some(GgufValue::Array(a)) => a
                .iter()
                .map(|e| e.as_str().map(|s| s.to_string()))
                .collect(),
            _ => None,
        }
    }

    fn get_bool(m: &HashMap<String, GgufValue>, key: &str, default: bool) -> bool {
        match m.get(key) {
            Some(GgufValue::Bool(b)) => *b,
            Some(GgufValue::U8(b)) => *b != 0,
            Some(GgufValue::I8(b)) => *b != 0,
            _ => default,
        }
    }

    /// `Ok(None)` when `prism.hadamard.version` is absent; a malformed spec is an error
    /// (never a silent fallback to an unrotated, garbage-producing path).
    pub fn parse(m: &HashMap<String, GgufValue>) -> Result<Option<RotationSpec>> {
        let Some(version) = m.get(&format!("{P}version")).and_then(|v| v.as_u32()) else {
            return Ok(None);
        };
        let block_size = m
            .get(&format!("{P}block_size"))
            .and_then(|v| v.as_u32())
            .unwrap_or(HAD_BLOCK as u32) as usize;
        if block_size != HAD_BLOCK {
            bail!("prism.hadamard.block_size {block_size} unsupported (only {HAD_BLOCK})");
        }
        if let Some(t) = m.get(&format!("{P}transform")).and_then(|v| v.as_str()) {
            if t != "normalized-sylvester-walsh-hadamard" {
                bail!("prism.hadamard.transform '{t}' unsupported");
            }
        }
        if let Some(a) = m.get(&format!("{P}axis")).and_then(|v| v.as_str()) {
            if a != "input-last-dimension" {
                bail!("prism.hadamard.axis '{a}' unsupported");
            }
        }
        let widths: Vec<usize> = m
            .get(&format!("{P}sign_widths"))
            .and_then(int_array)
            .context("prism.hadamard.sign_widths missing or not an integer array")?
            .into_iter()
            .map(|w| w as usize)
            .collect();
        for w in &widths {
            if *w == 0 || w % block_size != 0 {
                bail!("prism.hadamard.sign_widths entry {w} is not a multiple of {block_size}");
            }
        }
        let sign_mode = m
            .get(&format!("{P}sign_mode"))
            .and_then(|v| v.as_str())
            .unwrap_or("explicit");
        let signs: Vec<Vec<f32>> = match sign_mode {
            "identity" => widths.iter().map(|w| vec![1.0f32; *w]).collect(),
            "explicit" => {
                let vals = m
                    .get(&format!("{P}sign_values"))
                    .and_then(int_array)
                    .context("prism.hadamard.sign_values missing or not an integer array")?;
                let total: usize = widths.iter().sum();
                if vals.len() != total {
                    bail!("prism.hadamard.sign_values len {} != sum(sign_widths) {total}", vals.len());
                }
                let mut out = Vec::with_capacity(widths.len());
                let mut off = 0usize;
                for w in &widths {
                    let mut v = Vec::with_capacity(*w);
                    for x in &vals[off..off + w] {
                        match *x {
                            1 => v.push(1.0f32),
                            -1 => v.push(-1.0f32),
                            o => bail!("prism.hadamard.sign_values entry {o} is not +/-1"),
                        }
                    }
                    off += w;
                    out.push(v);
                }
                out
            }
            other => bail!("prism.hadamard.sign_mode '{other}' unsupported"),
        };
        let weight_names = str_set(m.get(&format!("{P}weight_names")))
            .context("prism.hadamard.weight_names is not a string array")?;
        let inverse_weight_names = str_set(m.get(&format!("{P}inverse_weight_names")))
            .context("prism.hadamard.inverse_weight_names is not a string array")?;
        Ok(Some(RotationSpec {
            version,
            tied_output: get_bool(m, &format!("{P}tied_output"), false),
            block_size,
            widths,
            signs,
            weight_names,
            inverse_weight_names,
            gdn_v_grouped: get_bool(m, &format!("{P}gdn_v_grouped"), false),
        }))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn ints(v: impl IntoIterator<Item = i32>) -> GgufValue {
            GgufValue::Array(v.into_iter().map(GgufValue::I32).collect())
        }

        fn synthetic() -> HashMap<String, GgufValue> {
            let mut m = HashMap::new();
            m.insert(format!("{P}version"), GgufValue::U32(1));
            m.insert(format!("{P}tied_output"), GgufValue::Bool(false));
            m.insert(format!("{P}block_size"), GgufValue::U32(1024));
            m.insert(
                format!("{P}transform"),
                GgufValue::String("normalized-sylvester-walsh-hadamard".into()),
            );
            m.insert(format!("{P}axis"), GgufValue::String("input-last-dimension".into()));
            m.insert(format!("{P}sign_mode"), GgufValue::String("explicit".into()));
            m.insert(format!("{P}sign_widths"), ints([5120, 6144, 17408]));
            // sign pattern distinguishes the three slices: width 5120 -> +1 at even i,
            // 6144 -> all -1, 17408 -> -1 when i % 3 == 0.
            let mut vals = Vec::new();
            vals.extend((0..5120).map(|i| if i % 2 == 0 { 1 } else { -1 }));
            vals.extend((0..6144).map(|_| -1));
            vals.extend((0..17408).map(|i| if i % 3 == 0 { -1 } else { 1 }));
            m.insert(format!("{P}sign_values"), ints(vals));
            let names: Vec<GgufValue> = (0..401)
                .map(|i| GgufValue::String(format!("blk.{i}.w.weight")))
                .collect();
            m.insert(format!("{P}weight_names"), GgufValue::Array(names));
            m.insert(
                format!("{P}inverse_weight_names"),
                GgufValue::Array(vec![GgufValue::String("token_embd.weight".into())]),
            );
            m.insert(format!("{P}gdn_v_grouped"), GgufValue::Bool(true));
            m
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn spec_parse() {
            let m = synthetic();
            let s = parse(&m).unwrap().expect("spec present");
            assert_eq!(s.version, 1);
            assert_eq!(s.block_size, 1024);
            assert_eq!(s.widths, vec![5120, 6144, 17408]);
            assert_eq!(s.weight_names.len(), 401);
            assert_eq!(s.inverse_weight_names.len(), 1);
            assert!(s.gdn_v_grouped);
            assert!(!s.tied_output);
            let s0 = s.signs_for(5120).unwrap();
            let s1 = s.signs_for(6144).unwrap();
            let s2 = s.signs_for(17408).unwrap();
            assert_eq!((s0.len(), s1.len(), s2.len()), (5120, 6144, 17408));
            assert!(s0.iter().enumerate().all(|(i, v)| *v == if i % 2 == 0 { 1.0 } else { -1.0 }));
            assert!(s1.iter().all(|v| *v == -1.0));
            assert!(s2.iter().enumerate().all(|(i, v)| *v == if i % 3 == 0 { -1.0 } else { 1.0 }));
            assert!(s.signs_for(4096).is_none());
            assert!(s.is_rotated("blk.7.w.weight"));
            assert!(!s.is_rotated("blk.401.w.weight"));
            assert!(s.inverse_signs("token_embd.weight", 5120).is_some());
            assert!(s.inverse_signs("blk.0.w.weight", 5120).is_none());

            // None without the version key (DA-3); malformed sign values are an error.
            let mut none = synthetic();
            none.remove(&format!("{P}version"));
            assert!(parse(&none).unwrap().is_none());
            let mut bad = synthetic();
            bad.insert(format!("{P}sign_values"), ints([1, -1]));
            assert!(parse(&bad).is_err());
        }
    }
}

/// In-place normalized Sylvester WHT of one 1024-block.
fn fwht_block(b: &mut [f32]) {
    debug_assert_eq!(b.len(), HAD_BLOCK);
    let mut h = 1;
    while h < HAD_BLOCK {
        let mut i = 0;
        while i < HAD_BLOCK {
            for j in i..i + h {
                let (x, y) = (b[j], b[j + h]);
                b[j] = x + y;
                b[j + h] = x - y;
            }
            i += 2 * h;
        }
        h *= 2;
    }
    let scale = 1.0 / (HAD_BLOCK as f32).sqrt();
    for v in b.iter_mut() {
        *v *= scale;
    }
}

/// C-MTP-OFF (companion only): an embedded MTP head shares the trunk's rotated
/// embedding/output and is loaded on any trunk; a companion (`--mtp-gguf`) head is not
/// rotated, so a Hadamard-rotated model (`spec.is_some()`) never gets one.
pub fn embedded_mtp_allowed(spec: Option<&RotationSpec>, companion: bool) -> bool {
    !companion || spec.is_none()
}

/// CPU reference rotation of `x` (rows of `signs.len()` floats). Forward = sign then
/// per-1024-block WHT; inverse = per-1024-block WHT then sign (`h = s * (H z)`).
pub fn rotate_cpu(x: &mut [f32], signs: &[f32], inverse: bool) {
    let width = signs.len();
    assert!(width > 0 && width % HAD_BLOCK == 0, "width {width} not a multiple of {HAD_BLOCK}");
    assert_eq!(x.len() % width, 0, "x len {} not a multiple of width {width}", x.len());
    for row in x.chunks_mut(width) {
        if !inverse {
            for (v, s) in row.iter_mut().zip(signs) {
                *v *= *s;
            }
        }
        for blk in row.chunks_mut(HAD_BLOCK) {
            fwht_block(blk);
        }
        if inverse {
            for (v, s) in row.iter_mut().zip(signs) {
                *v *= *s;
            }
        }
    }
}

/// `gdn_v_grouped` row permutation (C-K3 flat formula, ggml ne order):
/// `out[h + hd*(r + rep*k)] = in[h + hd*(k + nk*r)]` for h < hd, k < nk, r < rep.
pub fn gdn_v_group_perm_cpu(x: &[f32], hd: usize, nk: usize, rep: usize) -> Vec<f32> {
    assert_eq!(x.len(), hd * nk * rep);
    let mut out = vec![0.0f32; x.len()];
    for k in 0..nk {
        for r in 0..rep {
            for h in 0..hd {
                out[h + hd * (r + rep * k)] = x[h + hd * (k + nk * r)];
            }
        }
    }
    out
}

/// Per-width sign vectors resident on the device (uploaded once at load).
#[cfg(feature = "sycl")]
pub struct HadamardDevice {
    signs: Vec<(usize, laiath_kernels::gpu::DeviceBuffer<f32>)>,
}

#[cfg(feature = "sycl")]
unsafe extern "C" {
    fn laiath_esimd_hadamard_rotate(
        x: *mut f32,
        signs: *const f32,
        n_rows: i32,
        width: i32,
        block: i32,
        inverse: i32,
        perm_hd: i32,
        perm_nk: i32,
        perm_rep: i32,
    ) -> i32;
    fn laiath_esimd_hadamard_rotate_oop(
        src: *const f32,
        dst: *mut f32,
        signs: *const f32,
        n_rows: i32,
        width: i32,
        block: i32,
        inverse: i32,
        perm_hd: i32,
        perm_nk: i32,
        perm_rep: i32,
    ) -> i32;
    fn laiath_esimd_swiglu_hadamard_rotate(
        gate: *const f32,
        up: *const f32,
        dst: *mut f32,
        signs: *const f32,
        n_rows: i32,
        width: i32,
        block: i32,
    ) -> i32;
    fn laiath_esimd_add_rms_norm_hadamard(
        hidden: *mut f32,
        delta: *const f32,
        weight: *const f32,
        normed: *mut f32,
        normed_bf16: *mut u16,
        rot: *mut f32,
        signs: *const f32,
        nrows: i32,
        rot_rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn laiath_esimd_add_rms_norm_hadamard_stage(
        hidden: *mut f32,
        delta: *const f32,
        weight: *const f32,
        normed: *mut f32,
        normed_bf16: *mut u16,
        rot: *mut f32,
        stage: *mut u16,
        signs: *const f32,
        nrows: i32,
        rot_rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn laiath_esimd_swiglu_hadamard_rotate_stage(
        gate: *const f32,
        up: *const f32,
        dst: *mut f32,
        stage: *mut u16,
        signs: *const f32,
        n_rows: i32,
        width: i32,
        block: i32,
    ) -> i32;
    fn laiath_esimd_fa_gate_hadamard_stage(
        o_bf16: *const u16,
        gate: *const f32,
        rot: *mut f32,
        stage: *mut u16,
        signs: *const f32,
        n_rows: i32,
        width: i32,
    ) -> i32;
    fn laiath_esimd_gdn_norm_swiglu_hadamard_stage(
        x: *const f32,
        weight: *const f32,
        gate: *const f32,
        rot: *mut f32,
        stage: *mut u16,
        signs: *const f32,
        n_rows: i32,
        width: i32,
        perm_hd: i32,
        perm_nk: i32,
        perm_rep: i32,
        eps: f32,
    ) -> i32;
}

#[cfg(feature = "sycl")]
impl HadamardDevice {
    /// Upload each sign vector of `spec` once as f32.
    pub fn upload(
        spec: &RotationSpec,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        let mut signs = Vec::with_capacity(spec.widths.len());
        for (w, s) in spec.widths.iter().zip(&spec.signs) {
            let buf = gpu.alloc::<f32>(s.len())?;
            buf.copy_from_host(s)?;
            signs.push((*w, buf));
        }
        Ok(Self { signs })
    }

    pub fn signs_for(&self, width: usize) -> Option<&laiath_kernels::gpu::DeviceBuffer<f32>> {
        self.signs.iter().find(|(w, _)| *w == width).map(|(_, b)| b)
    }

    /// Rotate `n_rows` rows of `width` f32 at `x` in place (K3, C-K3). `perm` =
    /// `Some((hd, nk, rep))` applies the forward-only `gdn_v_grouped` gather first
    /// (`ssm_out` inputs); `None` is the no-permutation sentinel (`perm_rep = 0`).
    ///
    /// # Safety
    /// `x` must be a valid, 16-byte aligned device pointer to `n_rows * width` f32.
    pub unsafe fn rotate(
        &self,
        x: *mut f32,
        n_rows: usize,
        width: usize,
        inverse: bool,
        perm: Option<(usize, usize, usize)>,
    ) -> Result<(), anyhow::Error> {
        let signs = self
            .signs_for(width)
            .ok_or_else(|| anyhow::anyhow!("hadamard: no sign vector of width {width}"))?;
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        let rc = unsafe {
            laiath_esimd_hadamard_rotate(
                x,
                signs.as_ptr(),
                n_rows as i32,
                width as i32,
                HAD_BLOCK as i32,
                inverse as i32,
                hd as i32,
                nk as i32,
                rep as i32,
            )
        };
        if rc != 0 {
            anyhow::bail!("laiath_esimd_hadamard_rotate rc={rc} rows={n_rows} width={width} inverse={inverse}");
        }
        Ok(())
    }

    /// Rotate `n_rows` rows of `width` f32 from `src` into `dst` (K3 out-of-place;
    /// `src` is left untouched). Same arithmetic as [`Self::rotate`], so the output
    /// is bit-identical to copying `src` to `dst` and rotating `dst` in place.
    /// Emits a `laiath_esimd_hadamard_rotate_oop` kernel-trace event when tracing.
    ///
    /// # Safety
    /// `src` / `dst` must be valid, 16-byte aligned device pointers to `n_rows * width`
    /// f32 that are either identical (in place) or non-overlapping.
    pub unsafe fn rotate_into(
        &self,
        src: *const f32,
        dst: *mut f32,
        n_rows: usize,
        width: usize,
        inverse: bool,
        perm: Option<(usize, usize, usize)>,
    ) -> Result<(), anyhow::Error> {
        let signs = self
            .signs_for(width)
            .ok_or_else(|| anyhow::anyhow!("hadamard: no sign vector of width {width}"))?;
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        let call = || unsafe {
            laiath_esimd_hadamard_rotate_oop(
                src,
                dst,
                signs.as_ptr(),
                n_rows as i32,
                width as i32,
                HAD_BLOCK as i32,
                inverse as i32,
                hd as i32,
                nk as i32,
                rep as i32,
            )
        };
        let rc = if laiath_kernels::trace::enabled() {
            let t0 = laiath_kernels::trace::now_ns();
            let rc = call();
            laiath_kernels::trace::sync_if_enabled();
            let dur = laiath_kernels::trace::now_ns() - t0;
            let shape = format!("rows={n_rows} width={width} inverse={} perm_rep={rep}", inverse as i32);
            laiath_kernels::trace::record("laiath_esimd_hadamard_rotate_oop", "f32", "f32", &shape, t0, dur);
            rc
        } else {
            call()
        };
        if rc != 0 {
            anyhow::bail!("laiath_esimd_hadamard_rotate_oop rc={rc} rows={n_rows} width={width} inverse={inverse}");
        }
        Ok(())
    }

    /// Fused SwiGLU + forward rotate: `dst = rotate(silu(gate) * up)` for `n_rows`
    /// rows of `width` f32 (no permutation), without writing the SwiGLU output.
    /// Bit-identical to `laiath_esimd_swiglu` followed by [`Self::rotate_into`]
    /// (forward, `perm = None`). Returns the kernel rc (0 = done; non-zero = the
    /// caller runs the two-kernel chain instead). An unknown `width` returns -4.
    /// Emits a `laiath_esimd_swiglu_hadamard_rotate` kernel-trace event when tracing.
    ///
    /// # Safety
    /// `gate` / `up` / `dst` must be valid, 16-byte aligned device pointers to
    /// `n_rows * width` f32; `dst` must not overlap `gate` or `up`. `stage` (12-10 S1
    /// item C) is null, or a 16-byte aligned device pointer to `n_rows * width` u16
    /// disjoint from the other ranges that also receives the bf16 copy of `dst`
    /// (`laiath_esimd_swiglu_hadamard_rotate_stage`).
    pub unsafe fn swiglu_rotate_into(
        &self,
        gate: *const f32,
        up: *const f32,
        dst: *mut f32,
        stage: *mut u16,
        n_rows: usize,
        width: usize,
    ) -> i32 {
        let Some(signs) = self.signs_for(width) else {
            return -4;
        };
        let call = || unsafe {
            if stage.is_null() {
                laiath_esimd_swiglu_hadamard_rotate(
                    gate,
                    up,
                    dst,
                    signs.as_ptr(),
                    n_rows as i32,
                    width as i32,
                    HAD_BLOCK as i32,
                )
            } else {
                laiath_esimd_swiglu_hadamard_rotate_stage(
                    gate,
                    up,
                    dst,
                    stage,
                    signs.as_ptr(),
                    n_rows as i32,
                    width as i32,
                    HAD_BLOCK as i32,
                )
            }
        };
        if laiath_kernels::trace::enabled() {
            let t0 = laiath_kernels::trace::now_ns();
            let rc = call();
            laiath_kernels::trace::sync_if_enabled();
            let dur = laiath_kernels::trace::now_ns() - t0;
            let shape = format!("rows={n_rows} width={width}");
            let name = if stage.is_null() {
                "laiath_esimd_swiglu_hadamard_rotate"
            } else {
                "laiath_esimd_swiglu_hadamard_rotate_stage"
            };
            laiath_kernels::trace::record(name, "f32", "f32", &shape, t0, dur);
            rc
        } else {
            call()
        }
    }

    /// Fused prefill residual add + RMSNorm + bf16 cast + forward rotate (12-10 S1 item B):
    /// `hidden += delta` (when `delta` is non-null), `normed = rms_norm(hidden) * weight`,
    /// `normed_bf16 = bf16_rne(normed)` (when non-null), `rot = rotate(normed)` for
    /// `rot_rows >= nrows` rows (rows past `nrows` rotate `normed` as-is). Bit-identical to the
    /// `laiath_esimd_add` -> `laiath_esimd_rms_norm` -> `laiath_esimd_f32_to_bf16_copy` ->
    /// [`Self::rotate_into`] chain. Returns the kernel rc (0 = done; non-zero = the caller runs
    /// the chain). An unknown `width` returns -4. Emits a kernel-trace event when tracing.
    ///
    /// # Safety
    /// All pointers are valid, 16-byte aligned device pointers (`hidden` / `delta`:
    /// `nrows * width` f32; `normed` / `rot`: `rot_rows * width` f32; `normed_bf16`:
    /// `nrows * width` u16; `weight`: `width` f32); written ranges are pairwise disjoint.
    /// `stage` (12-10 S1 item C) is null, or `rot_rows * width` u16 that also receives the
    /// bf16 copy of `rot` (`laiath_esimd_add_rms_norm_hadamard_stage`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn add_rms_norm_rotate_into(
        &self,
        hidden: *mut f32,
        delta: *const f32,
        weight: *const f32,
        normed: *mut f32,
        normed_bf16: *mut u16,
        rot: *mut f32,
        stage: *mut u16,
        nrows: usize,
        rot_rows: usize,
        width: usize,
        eps: f32,
    ) -> i32 {
        let Some(signs) = self.signs_for(width) else {
            return -4;
        };
        let call = || unsafe {
            if stage.is_null() {
                laiath_esimd_add_rms_norm_hadamard(
                    hidden,
                    delta,
                    weight,
                    normed,
                    normed_bf16,
                    rot,
                    signs.as_ptr(),
                    nrows as i32,
                    rot_rows as i32,
                    width as i32,
                    eps,
                )
            } else {
                laiath_esimd_add_rms_norm_hadamard_stage(
                    hidden,
                    delta,
                    weight,
                    normed,
                    normed_bf16,
                    rot,
                    stage,
                    signs.as_ptr(),
                    nrows as i32,
                    rot_rows as i32,
                    width as i32,
                    eps,
                )
            }
        };
        if laiath_kernels::trace::enabled() {
            let t0 = laiath_kernels::trace::now_ns();
            let rc = call();
            laiath_kernels::trace::sync_if_enabled();
            let dur = laiath_kernels::trace::now_ns() - t0;
            let shape = format!("rows={nrows} rot_rows={rot_rows} width={width} add={}", !delta.is_null() as i32);
            let name = if stage.is_null() {
                "laiath_esimd_add_rms_norm_hadamard"
            } else {
                "laiath_esimd_add_rms_norm_hadamard_stage"
            };
            laiath_kernels::trace::record(name, "f32", "f32", &shape, t0, dur);
            rc
        } else {
            call()
        }
    }

    /// Fused FA output gate + forward rotate (12-10 S1 item D2):
    /// `rot = rotate(sigmoid(gate) * f32(o_bf16))` for `n_rows` rows of `width` (no
    /// permutation), without writing the f32 attention output or the sigmoid. Bit-identical
    /// to `laiath_bf16_to_f32_copy` -> `laiath_esimd_sigmoid` -> `laiath_esimd_mul` ->
    /// [`Self::rotate_into`]. Returns the kernel rc (0 = done; non-zero = the caller runs
    /// the chain). An unknown `width` returns -4. Emits a kernel-trace event when tracing.
    ///
    /// # Safety
    /// `o_bf16` (u16) / `gate` / `rot` (f32) are valid, 16-byte aligned device pointers to
    /// `n_rows * width` elements; `rot` overlaps neither input. `stage` is null, or
    /// `n_rows * width` u16 disjoint from the others receiving the bf16 copy of `rot`.
    pub unsafe fn fa_gate_rotate_into(
        &self,
        o_bf16: *const u16,
        gate: *const f32,
        rot: *mut f32,
        stage: *mut u16,
        n_rows: usize,
        width: usize,
    ) -> i32 {
        let Some(signs) = self.signs_for(width) else {
            return -4;
        };
        let call = || unsafe {
            laiath_esimd_fa_gate_hadamard_stage(o_bf16, gate, rot, stage, signs.as_ptr(), n_rows as i32, width as i32)
        };
        if laiath_kernels::trace::enabled() {
            let t0 = laiath_kernels::trace::now_ns();
            let rc = call();
            laiath_kernels::trace::sync_if_enabled();
            let dur = laiath_kernels::trace::now_ns() - t0;
            let shape = format!("rows={n_rows} width={width} stage={}", !stage.is_null() as i32);
            laiath_kernels::trace::record("laiath_esimd_fa_gate_hadamard_stage", "bf16", "f32", &shape, t0, dur);
            rc
        } else {
            call()
        }
    }

    /// Fused GDN output RMSNorm + SiLU gate + forward rotate with the `gdn_v_grouped` gather
    /// (12-10 S1 item D1):`rot = rotate_perm(rms_norm_swiglu_f32_gdn(x, weight, gate))`,
    /// heads of `perm.0 == 128` columns, without writing the norm output. Bit-identical to
    /// `laiath_rms_norm_swiglu_f32_gdn` -> [`Self::rotate_into`] (forward, `Some(perm)`).
    /// Returns the kernel rc (0 = done; non-zero = the caller runs the chain).
    ///
    /// # Safety
    /// `x` / `gate` / `rot` are valid, 16-byte aligned device pointers to `n_rows * width`
    /// f32 (`rot` disjoint from the inputs); `weight` holds 128 f32. `stage` is null, or
    /// `n_rows * width` u16 disjoint from the others receiving the bf16 copy of `rot`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_norm_swiglu_rotate_into(
        &self,
        x: *const f32,
        weight: *const f32,
        gate: *const f32,
        rot: *mut f32,
        stage: *mut u16,
        n_rows: usize,
        width: usize,
        perm: (usize, usize, usize),
        eps: f32,
    ) -> i32 {
        let Some(signs) = self.signs_for(width) else {
            return -4;
        };
        let (hd, nk, rep) = perm;
        let call = || unsafe {
            laiath_esimd_gdn_norm_swiglu_hadamard_stage(
                x,
                weight,
                gate,
                rot,
                stage,
                signs.as_ptr(),
                n_rows as i32,
                width as i32,
                hd as i32,
                nk as i32,
                rep as i32,
                eps,
            )
        };
        if laiath_kernels::trace::enabled() {
            let t0 = laiath_kernels::trace::now_ns();
            let rc = call();
            laiath_kernels::trace::sync_if_enabled();
            let dur = laiath_kernels::trace::now_ns() - t0;
            let shape = format!("rows={n_rows} width={width} perm_rep={rep} stage={}", !stage.is_null() as i32);
            laiath_kernels::trace::record("laiath_esimd_gdn_norm_swiglu_hadamard_stage", "f32", "f32", &shape, t0, dur);
            rc
        } else {
            call()
        }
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
    fn embedded_mtp_allowed_rotated() {
        assert!(embedded_mtp_allowed(Some(&mtp_gate_spec()), false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn companion_mtp_refused_rotated() {
        assert!(!embedded_mtp_allowed(Some(&mtp_gate_spec()), true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn embedded_mtp_allowed_unrotated() {
        assert!(embedded_mtp_allowed(None, false));
        assert!(embedded_mtp_allowed(None, true));
    }

    fn mtp_gate_spec() -> RotationSpec {
        RotationSpec {
            version: 1,
            tied_output: true,
            block_size: HAD_BLOCK,
            widths: vec![HAD_BLOCK],
            signs: vec![vec![1.0; HAD_BLOCK]],
            weight_names: HashSet::new(),
            inverse_weight_names: HashSet::new(),
            gdn_v_grouped: false,
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() % 2001) as f32 / 1000.0 - 1.0
        }
        fn sign(&mut self) -> f32 {
            if self.next() & 1 == 0 { 1.0 } else { -1.0 }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fwht_roundtrip() {
        let mut g = Lcg(7);
        for width in [5120usize, 6144, 17408] {
            let signs: Vec<f32> = (0..width).map(|_| g.sign()).collect();
            let x: Vec<f32> = (0..2 * width).map(|_| g.f()).collect();
            let mut y = x.clone();
            rotate_cpu(&mut y, &signs, false);
            assert!(y.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-3), "rotation is a no-op");
            rotate_cpu(&mut y, &signs, true);
            for (i, (a, b)) in y.iter().zip(&x).enumerate() {
                assert!((a - b).abs() < 1e-5, "width {width} idx {i}: {a} vs {b}");
            }
        }
        // H of a unit vector = normalized sign column (signs = +1 / -1 at j).
        let scale = 1.0 / 32.0f32;
        for (j, sj) in [(0usize, 1.0f32), (37, -1.0), (1023, 1.0)] {
            let mut signs = vec![1.0f32; 1024];
            signs[j] = sj;
            let mut e = vec![0.0f32; 1024];
            e[j] = 1.0;
            rotate_cpu(&mut e, &signs, false);
            for (i, v) in e.iter().enumerate() {
                let odd = (i & j).count_ones() % 2 == 1;
                let want = sj * if odd { -scale } else { scale };
                assert!((v - want).abs() < 1e-6, "j {j} i {i}: {v} vs {want}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn embed_inverse_order() {
        let mut g = Lcg(11);
        let width = 5120;
        let signs: Vec<f32> = (0..width).map(|_| g.sign()).collect();
        let h: Vec<f32> = (0..width).map(|_| g.f()).collect();
        let mut z = h.clone();
        rotate_cpu(&mut z, &signs, false);
        let mut back = z.clone();
        rotate_cpu(&mut back, &signs, true);
        for (a, b) in back.iter().zip(&h) {
            assert!((a - b).abs() < 1e-5);
        }
        // Positive control: the swapped order H (s * z) does NOT return h.
        let mut swapped = z.clone();
        rotate_cpu(&mut swapped, &signs, false);
        let max_diff = swapped.iter().zip(&h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff > 1e-2, "swapped order unexpectedly equals h (max diff {max_diff})");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_v_grouped_perm() {
        let x: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let got = gdn_v_group_perm_cpu(&x, 2, 3, 2);
        let want: Vec<f32> = [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11].iter().map(|v| *v as f32).collect();
        assert_eq!(got, want);

        let (hd, nk, rep) = (128usize, 16usize, 3usize);
        let n = hd * nk * rep;
        let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 7.0).collect();
        let got = gdn_v_group_perm_cpu(&x, hd, nk, rep);
        for h in 0..hd {
            for k in 0..nk {
                for r in 0..rep {
                    assert_eq!(got[h + hd * (r + rep * k)], x[h + hd * (k + nk * r)], "h{h} k{k} r{r}");
                }
            }
        }
        // It is a permutation (every source element used once).
        let mut seen = got.clone();
        seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut orig = x.clone();
        orig.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(seen, orig);
    }
}
