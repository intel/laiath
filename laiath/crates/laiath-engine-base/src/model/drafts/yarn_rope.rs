// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! YaRN-scaled RoPE for the DSpark / DFlash draft model.
//!
//! # Why this exists
//!
//! The DSpark draft (`Qwen3.8-27B-DSpark`) uses **YaRN-scaled RoPE**, while
//! its target (Qwen3.8-27B) uses plain partial RoPE at θ=1e7 with no scaling.
//! Running the draft with the target's unscaled RoPE is ADR-008 risk **R2**:
//! it degrades *smoothly with sequence position*, which is indistinguishable
//! from the long-context accept-rate decay DSpark is being measured for. So it
//! has to be right from day one.
//!
//! # The exact formula (transformers v5.12.1, verified against source)
//!
//! `modeling_rope_utils.py::_compute_yarn_parameters` (v5.12.1, lines 327-459):
//!
//! ```text
//!   dim   = head_dim * partial_rotary_factor        // 128 * 1.0 = 128
//!   base  = rope_theta                              // 1e7
//!   pos_freqs[i]             = base^(2i / dim)      // i in [0, dim/2)
//!   inv_freq_extrapolation[i] = 1 / pos_freqs[i]     // == plain RoPE
//!   inv_freq_interpolation[i] = 1 / (factor * pos_freqs[i])
//!
//!   find_correction_dim(r) = dim * ln(orig_max / (r * 2π)) / (2 * ln(base))
//!   low  = max(floor(find_correction_dim(beta_fast)), 0)      // truncate=True
//!   high = min(ceil (find_correction_dim(beta_slow)), dim - 1)
//!
//!   ramp[i]  = clamp((i - low) / (high - low), 0, 1)   // i in [0, dim/2)
//!   ext_f[i] = 1 - ramp[i]
//!   inv_freq[i] = interpolation[i] * (1 - ext_f[i]) + extrapolation[i] * ext_f[i]
//! ```
//!
//! Note the deliberate asymmetry reproduced verbatim from HF: `low`/`high` are
//! in units of the FULL `dim` (0..=dim-1) while the ramp index `i` runs over
//! `dim/2`. This is upstream's convention, not a bug to "fix" here — matching
//! it bit-for-bit is the whole point.
//!
//! Plus the attention temperature (`modeling_rope_utils.py:405-415`):
//!
//! ```text
//!   get_mscale(s) = 1.0                     if s <= 1
//!                 = 0.1 * ln(s) + 1.0       otherwise
//!   attention_factor = rope_parameters["attention_factor"]        if present
//!                    = get_mscale(factor) / get_mscale(factor)    (mscale pair)
//!                    = get_mscale(factor)                         otherwise
//! ```
//!
//! For DSpark's config neither `attention_factor` nor `mscale`/`mscale_all_dim`
//! is present, so `attention_factor = 0.1*ln(32) + 1 = 1.3465735902799727`.
//!
//! It is applied as an **amplitude** on cos/sin
//! (`models/qwen3/modeling_qwen3.py::Qwen3RotaryEmbedding.forward`:
//! `cos = emb.cos() * self.attention_scaling`), so it CANNOT be folded into
//! `inv_freq`. That is why the kernel entry point takes a separate
//! `out_scale`.
//!
//! `rope_type == "yarn"` is **static**: `dynamic_rope_update`
//! (`modeling_rope_utils.py:120-128`) only re-derives inv_freq for
//! `"dynamic"`/`"longrope"`. So one host-side precompute at model-load time is
//! exact for all positions — no per-step recomputation.
//!
//! # Rotary fraction
//!
//! `dflash.py` builds its rotary embedding with a plain
//! `Qwen3RotaryEmbedding(config)` and its `apply_rotary_pos_emb` uses
//! `rotate_half` over the FULL last dim. There is no `partial_rotary_factor`
//! in `dflash.py` nor in the draft's `config.json`, and HF defaults it to 1.0.
//! ⇒ the draft rotates all `head_dim = 128` dims (64 inv-freq entries), unlike
//! LAIATH's partial-rotary Qwen3.5/3.8 target convention.

use anyhow::Result;

use super::super::weights_dflash::DFlashConfig;

#[cfg(feature = "sycl")]
use anyhow::{anyhow, bail};
#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

/// HF default for `rope_parameters.beta_fast` when absent
/// (`modeling_rope_utils.py:419`). Also DSpark's declared value.
pub const YARN_DEFAULT_BETA_FAST: f64 = 32.0;
/// HF default for `rope_parameters.beta_slow` when absent
/// (`modeling_rope_utils.py:420`). Also DSpark's declared value.
pub const YARN_DEFAULT_BETA_SLOW: f64 = 1.0;

/// `get_mscale(scale)` from `_compute_yarn_parameters` with `mscale = 1`.
fn get_mscale(scale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * scale.ln() + 1.0
    }
}

/// YaRN attention temperature (`attention_factor` / `mscale`), for the common
/// case where the config supplies neither `attention_factor` nor the
/// `mscale`/`mscale_all_dim` pair.
///
/// Applied by HF as `cos *= attention_factor; sin *= attention_factor`, i.e.
/// an amplitude on the rotated Q and K — which scales the Q·K logits by
/// `attention_factor²`.
pub fn yarn_attention_factor(factor: f64) -> f32 {
    get_mscale(factor) as f32
}

/// `find_correction_dim` from `_compute_yarn_parameters`.
fn find_correction_dim(num_rotations: f64, dim: f64, base: f64, max_position: f64) -> f64 {
    (dim * (max_position / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
        / (2.0 * base.ln())
}

/// `find_correction_range` from `_compute_yarn_parameters`, with HF's default
/// `truncate = True`.
fn find_correction_range(
    low_rot: f64,
    high_rot: f64,
    dim: f64,
    base: f64,
    max_position: f64,
    truncate: bool,
) -> (f64, f64) {
    let mut low = find_correction_dim(low_rot, dim, base, max_position);
    let mut high = find_correction_dim(high_rot, dim, base, max_position);
    if truncate {
        low = low.floor();
        high = high.ceil();
    }
    (low.max(0.0), high.min(dim - 1.0))
}

/// Compute the YaRN-adjusted inverse-frequency table, `[rope_dim / 2]` F32.
///
/// Computed in f64 and
/// narrowed to f32 only at the end (strictly more accurate than the plain
/// kernel's in-kernel f32 `pow`).
///
/// * `rope_dim` — the number of ROTATED dims (`head_dim * partial_rotary_factor`;
///   128 for the DSpark draft). Must be even and > 0.
/// * `truncate` — HF's `rope_parameters["truncate"]`, default `true`.
pub fn yarn_inv_freq(
    rope_dim: usize,
    rope_theta: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    original_max_position: usize,
    truncate: bool,
) -> Result<Vec<f32>> {
    if rope_dim == 0 || rope_dim % 2 != 0 {
        anyhow::bail!("yarn_inv_freq: rope_dim must be even and > 0, got {rope_dim}");
    }
    if rope_theta.is_nan() || rope_theta <= 1.0 {
        anyhow::bail!("yarn_inv_freq: rope_theta must be > 1, got {rope_theta}");
    }
    if factor.is_nan() || factor <= 0.0 {
        anyhow::bail!("yarn_inv_freq: factor must be > 0, got {factor}");
    }
    if original_max_position == 0 {
        anyhow::bail!("yarn_inv_freq: original_max_position_embeddings must be > 0");
    }

    let dim = rope_dim as f64;
    let half = rope_dim / 2;

    let (low, mut high) = find_correction_range(
        beta_fast,
        beta_slow,
        dim,
        rope_theta,
        original_max_position as f64,
        truncate,
    );
    // `linear_ramp_factor`'s singularity guard, verbatim.
    if low == high {
        high += 0.001;
    }

    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        let pos_freq = rope_theta.powf(2.0 * i as f64 / dim);
        let extrapolation = 1.0 / pos_freq;
        let interpolation = 1.0 / (factor * pos_freq);
        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        let ext_f = 1.0 - ramp;
        out.push((interpolation * (1.0 - ext_f) + extrapolation * ext_f) as f32);
    }
    Ok(out)
}

/// Derive `(inv_freq, attention_scaling)` for a [`DFlashConfig`] that declares
/// `rope_type == "yarn"`. Returns `None` when the config declares no scaling
/// (or a non-YaRN type), in which case callers keep the plain scalar-theta
/// RoPE path.
///
/// `beta_fast`/`beta_slow` are not carried on [`DFlashConfig`] (and the DSpark
/// GGUF converter emits no KV for them), so HF's defaults 32/1 are used —
/// which are also exactly the values `dspark_config.json` declares. See the
/// module docs and the ADR-008 report note.
pub fn yarn_params_for_config(cfg: &DFlashConfig) -> Result<Option<(Vec<f32>, f32)>> {
    let ty = match cfg.rope_scaling_type.as_deref() {
        None => return Ok(None),
        Some(t) => t,
    };
    // HF transformers' `rope_type: "default"` is unscaled RoPE (its
    // `_compute_default_rope_parameters` ignores `factor`), i.e. the plain
    // scalar-theta path. Accept it only with no non-unit factor declared, so a
    // config that actually expects scaling still refuses loudly below.
    if ty.eq_ignore_ascii_case("default") {
        return match cfg.rope_scaling_factor {
            None => Ok(None),
            Some(1.0) => Ok(None),
            Some(f) => anyhow::bail!(
                "DFlash draft declares rope_type=\"default\" with factor={f}; \
                 a non-unit factor implies scaling LAIATH would not apply"
            ),
        };
    }
    if !ty.eq_ignore_ascii_case("yarn") {
        // Loud, not silent: an unrecognized scaling type on the draft is
        // exactly the R2-class silent-quality trap this module exists to
        // close. Refuse rather than fall back to unscaled RoPE.
        anyhow::bail!(
            "DFlash draft declares rope_type={ty:?}, which has no LAIATH \
             implementation. Only \"yarn\" (and absent = plain RoPE) are \
             supported; refusing to silently run unscaled RoPE."
        );
    }
    let factor = cfg.rope_scaling_factor.ok_or_else(|| {
        anyhow::anyhow!("DFlash draft rope_type=yarn but rope_parameters.factor is missing")
    })? as f64;
    let orig = cfg.rope_scaling_original_max_position.ok_or_else(|| {
        anyhow::anyhow!(
            "DFlash draft rope_type=yarn but \
             rope_parameters.original_max_position_embeddings is missing"
        )
    })?;

    let inv_freq = yarn_inv_freq(
        cfg.rope_dim,
        cfg.rope_theta as f64,
        factor,
        YARN_DEFAULT_BETA_FAST,
        YARN_DEFAULT_BETA_SLOW,
        orig,
        true,
    )?;
    Ok(Some((inv_freq, yarn_attention_factor(factor))))
}

// ---------------------------------------------------------------------------
// GPU-resident table
// ---------------------------------------------------------------------------

/// Device-resident YaRN inv-freq table + attention scaling, uploaded once at
/// draft-scratch-alloc time. 64 f32 = 256 bytes for the DSpark draft.
#[cfg(feature = "sycl")]
pub struct YarnRopeTable {
    inv_freq: DeviceBuffer<f32>,
    attention_scaling: f32,
    /// Number of rotated dims this table was built for; asserted at use.
    rope_dim: usize,
}

#[cfg(feature = "sycl")]
impl YarnRopeTable {
    /// Build + upload the table if `cfg` declares YaRN scaling; `Ok(None)`
    /// when it declares no scaling. Errors (rather than falling back to
    /// unscaled RoPE) on a declared-but-unsupported scaling type.
    pub fn from_config(cfg: &DFlashConfig, gpu: &GpuDevice) -> Result<Option<Self>> {
        let Some((inv_freq, attention_scaling)) = yarn_params_for_config(cfg)? else {
            return Ok(None);
        };
        let buf = gpu
            .alloc::<f32>(inv_freq.len())
            .map_err(|e| anyhow!("yarn inv_freq alloc ({} elems): {e:?}", inv_freq.len()))?;
        buf.copy_from_host(&inv_freq)
            .map_err(|e| anyhow!("yarn inv_freq H2D upload: {e:?}"))?;
        eprintln!(
            "[dflash] YaRN RoPE enabled: rope_dim={} theta={:.3e} factor={:?} \
             orig_max_pos={:?} attention_scaling={attention_scaling:.10} \
             inv_freq[0]={:.6e} inv_freq[{}]={:.6e}",
            cfg.rope_dim,
            cfg.rope_theta,
            cfg.rope_scaling_factor,
            cfg.rope_scaling_original_max_position,
            inv_freq[0],
            inv_freq.len() - 1,
            inv_freq[inv_freq.len() - 1],
        );
        Ok(Some(Self { inv_freq: buf, attention_scaling, rope_dim: cfg.rope_dim }))
    }

    pub fn attention_scaling(&self) -> f32 {
        self.attention_scaling
    }

    /// Host copy of the uploaded table, for oracle comparison in tests.
    #[doc(hidden)]
    pub fn debug_inv_freq(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.inv_freq.len()];
        self.inv_freq
            .copy_to_host(&mut out)
            .map_err(|e| anyhow!("yarn inv_freq D2H: {e:?}"))?;
        Ok(out)
    }
}

/// Apply the draft's asymmetric NeoX RoPE **in place**, taking the YaRN
/// inv-freq path when `yarn` is `Some` and the plain scalar-theta path
/// otherwise.
///
/// In-place (`x` as both source and destination) is safe: each work-item
/// reads and writes exactly the pair `(base+i, base+i+n_rot/2)`, and those
/// pairs are disjoint across `i < n_rot/2`.
///
/// # Safety
/// `x` must be a device pointer with at least `n_tokens * n_heads * head_dim`
/// F32 elements.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn rope_asymmetric_maybe_yarn(
    yarn: Option<&YarnRopeTable>,
    x: *mut f32,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    rope_theta: f32,
    pos_offset: usize,
) -> Result<()> {
    use laiath_kernels::elementwise;

    let rc = match yarn {
        Some(y) => {
            if y.rope_dim != n_rot {
                bail!(
                    "YaRN table built for rope_dim={} but RoPE called with n_rot={n_rot}",
                    y.rope_dim
                );
            }
            unsafe {
                elementwise::laiath_rope_neox_asymmetric_invfreq(
                    x,
                    x,
                    n_tokens as i32,
                    n_heads as i32,
                    head_dim as i32,
                    n_rot as i32,
                    y.inv_freq.as_ptr(),
                    pos_offset as i32,
                    y.attention_scaling,
                )
            }
        }
        None => unsafe {
            elementwise::laiath_rope_neox_asymmetric(
                x,
                x,
                n_tokens as i32,
                n_heads as i32,
                head_dim as i32,
                n_rot as i32,
                rope_theta,
                pos_offset as i32,
            )
        },
    };
    if rc != 0 {
        bail!("rope_asymmetric_maybe_yarn failed (rc={rc}, yarn={})", yarn.is_some());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // DSpark draft's declared RoPE parameters
    // ($LAIATH_MODEL_DIR/Qwen3.8-27B-GGUF/dspark_config.json).
    const DIM: usize = 128;
    const THETA: f64 = 1.0e7;
    const FACTOR: f64 = 32.0;
    const ORIG: usize = 8192;

    fn dspark_table() -> Vec<f32> {
        yarn_inv_freq(
            DIM,
            THETA,
            FACTOR,
            YARN_DEFAULT_BETA_FAST,
            YARN_DEFAULT_BETA_SLOW,
            ORIG,
            true,
        )
        .expect("yarn_inv_freq")
    }

    /// Known-good values derived by executing HF v5.12.1's
    /// `_compute_yarn_parameters` algebra in f64 for this exact config
    /// (see the module docs for the transcribed formula). These pin the
    /// blend boundaries: `low = floor(14.720549...) = 14`,
    /// `high = ceil(28.481920...) = 29`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn test_yarn_inv_freq_matches_hf_reference_values() {
        let t = dspark_table();
        assert_eq!(t.len(), DIM / 2, "one inv-freq per NeoX pair");

        // (index, expected) from the f64 evaluation of HF's formula.
        let checks: &[(usize, f64)] = &[
            (0, 1.0),
            (1, 0.777_365_030_238_775_8),
            (13, 0.037_855_152_492_586_3),
            (14, 0.029_427_271_762_092_817),
            (15, 0.021_398_340_977_978_332),
            (20, 0.003_977_462_493_404_294),
            (21, 0.002_765_919_340_590_718_3),
            (28, 8.298_824_765_533_96e-5),
            (29, 2.103_657_445_045_307e-5),
            (30, 1.635_309_733_379_671e-5),
            (63, 4.019_990_452_928_045e-9),
        ];
        for &(i, want) in checks {
            let got = t[i] as f64;
            let rel = (got - want).abs() / want.abs().max(f64::MIN_POSITIVE);
            assert!(
                rel < 1e-6,
                "inv_freq[{i}]: got {got:.17e}, want {want:.17e} (rel {rel:.3e})"
            );
        }
    }

    /// Structural properties of the YaRN blend, independent of the pinned
    /// numbers above:
    ///   - strictly decreasing (higher dim ⇒ lower frequency);
    ///   - dims `i <= low` are PURE EXTRAPOLATION, i.e. bit-identical to
    ///     plain unscaled RoPE — this is the property that makes YaRN a
    ///     no-op for short contexts and is the direct check that we have
    ///     not accidentally applied `factor` everywhere;
    ///   - dims `i >= high` are PURE INTERPOLATION, i.e. exactly
    ///     `plain / factor`;
    ///   - every entry lies between the two bracketing curves.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn test_yarn_inv_freq_blend_structure() {
        let t = dspark_table();
        let plain: Vec<f64> = (0..DIM / 2)
            .map(|i| 1.0 / THETA.powf(2.0 * i as f64 / DIM as f64))
            .collect();

        for i in 0..DIM / 2 - 1 {
            assert!(t[i] > t[i + 1], "inv_freq must decrease at i={i}");
        }

        // low = 14, high = 29 for this config.
        let (low, high) = (14usize, 29usize);
        for i in 0..=low {
            let rel = ((t[i] as f64 - plain[i]) / plain[i]).abs();
            assert!(
                rel < 1e-6,
                "i={i} (<= low) must be pure extrapolation == plain RoPE, rel {rel:.3e}"
            );
        }
        for i in high..DIM / 2 {
            let want = plain[i] / FACTOR;
            let rel = ((t[i] as f64 - want) / want).abs();
            assert!(
                rel < 1e-6,
                "i={i} (>= high) must be pure interpolation == plain/factor, rel {rel:.3e}"
            );
        }
        for i in 0..DIM / 2 {
            let lo = plain[i] / FACTOR;
            let hi = plain[i];
            let g = t[i] as f64;
            assert!(
                g >= lo * (1.0 - 1e-6) && g <= hi * (1.0 + 1e-6),
                "i={i}: {g:.6e} outside [{lo:.6e}, {hi:.6e}]"
            );
        }
    }

    /// `attention_factor` for DSpark's `factor = 32` and no
    /// `attention_factor` / `mscale` in the config:
    /// `0.1 * ln(32) + 1 = 1.3465735902799727`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn test_yarn_attention_factor() {
        let got = yarn_attention_factor(FACTOR) as f64;
        let want = 0.1 * FACTOR.ln() + 1.0;
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        assert!((want - 1.346_573_590_279_972_7).abs() < 1e-12);
        // factor <= 1 must be a no-op temperature.
        assert_eq!(yarn_attention_factor(1.0), 1.0);
        assert_eq!(yarn_attention_factor(0.5), 1.0);
    }

    /// `factor = 1` degenerates to plain RoPE for EVERY dim (extrapolation and
    /// interpolation coincide), regardless of the blend range.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn test_yarn_factor_one_is_plain_rope() {
        let t = yarn_inv_freq(DIM, THETA, 1.0, 32.0, 1.0, ORIG, true).expect("yarn");
        for (i, &ti) in t.iter().enumerate().take(DIM / 2) {
            let plain = 1.0 / THETA.powf(2.0 * i as f64 / DIM as f64);
            let rel = ((ti as f64 - plain) / plain).abs();
            assert!(rel < 1e-6, "factor=1 must equal plain RoPE at i={i}: rel {rel:.3e}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn test_yarn_inv_freq_rejects_bad_params() {
        assert!(yarn_inv_freq(127, THETA, FACTOR, 32.0, 1.0, ORIG, true).is_err());
        assert!(yarn_inv_freq(0, THETA, FACTOR, 32.0, 1.0, ORIG, true).is_err());
        assert!(yarn_inv_freq(DIM, 1.0, FACTOR, 32.0, 1.0, ORIG, true).is_err());
        assert!(yarn_inv_freq(DIM, THETA, 0.0, 32.0, 1.0, ORIG, true).is_err());
        assert!(yarn_inv_freq(DIM, THETA, FACTOR, 32.0, 1.0, 0, true).is_err());
    }

    // dspark-enable V11: the MiniCPM-V-4.7 DSpark draft declares HF
    // `rope_type: "default"`, factor 1.0 (plain RoPE).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn test_yarn_params_rope_type_default_is_plain_rope() {
        let dir = std::env::temp_dir().join(format!("laiath_ropedefault_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("config.json");
        std::fs::write(&p, r#"{"block_size":15,"num_hidden_layers":5,"num_target_layers":40,
            "hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
            "intermediate_size":6144,"rms_norm_eps":1e-6,"max_position_embeddings":262144,
            "rope_parameters":{"rope_type":"default","factor":1.0,"rope_theta":10000000.0}}"#).unwrap();
        let cfg = crate::model::weights_dflash::DFlashConfig::from_hf_config_json(&p).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(cfg.rope_scaling_type.as_deref(), Some("default"));
        assert!(yarn_params_for_config(&cfg).unwrap().is_none());

        let mut c = cfg.clone();
        c.rope_scaling_factor = None;
        assert!(yarn_params_for_config(&c).unwrap().is_none());
        c.rope_scaling_factor = Some(4.0);
        assert!(yarn_params_for_config(&c).is_err(), "default + non-unit factor must refuse");
        c.rope_scaling_type = Some("linear".into());
        c.rope_scaling_factor = Some(1.0);
        assert!(yarn_params_for_config(&c).is_err(), "unknown types still refuse");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// Parse a DSpark-shaped HF config whose `rope_parameters` body is `rp`
    /// (same JSON shape as `test_yarn_params_rope_type_default_is_plain_rope`).
    fn wp22b1_cfg(tag: &str, rp: &str) -> DFlashConfig {
        let dir = std::env::temp_dir().join(format!("laiath_wp22b1_yarn_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("config.json");
        std::fs::write(&p, format!(r#"{{"block_size":15,"num_hidden_layers":5,"num_target_layers":40,
            "hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
            "intermediate_size":6144,"rms_norm_eps":1e-6,"max_position_embeddings":262144,
            "rope_parameters":{rp}}}"#)).unwrap();
        let cfg = DFlashConfig::from_hf_config_json(&p).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        cfg
    }

    /// Covers the two `ok_or_else` closures (@228 factor missing, @231 original_max_position
    /// missing); the error text is fixed by construction. The complete config is checked
    /// against `yarn_attention_factor` (existing helper).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn wp22b1_yarn_params_missing_yarn_fields_refuse() {
        let c = wp22b1_cfg("nofactor",
            r#"{"rope_type":"yarn","original_max_position_embeddings":8192,"rope_theta":10000000.0}"#);
        let e = yarn_params_for_config(&c).unwrap_err().to_string();
        assert!(e.contains("parameters.factor is missing"), "{e}");

        let c = wp22b1_cfg("noorig",
            r#"{"rope_type":"yarn","factor":32.0,"rope_theta":10000000.0}"#);
        let e = yarn_params_for_config(&c).unwrap_err().to_string();
        assert!(e.contains("original_max_position_embeddings is missing"), "{e}");

        let c = wp22b1_cfg("full",
            r#"{"rope_type":"yarn","factor":32.0,"original_max_position_embeddings":8192,"rope_theta":10000000.0}"#);
        let (inv, att) = yarn_params_for_config(&c).unwrap().unwrap();
        assert_eq!(inv.len(), 64);
        assert_eq!(att, yarn_attention_factor(32.0));
    }

    /// Covers `YarnRopeTable::attention_scaling` (@293). Oracle: `yarn_params_for_config`
    /// host values.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn wp22b1_yarn_table_attention_scaling_matches_host() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let c = wp22b1_cfg("gpu",
            r#"{"rope_type":"yarn","factor":32.0,"original_max_position_embeddings":8192,"rope_theta":10000000.0}"#);
        let (host_inv, host_att) = yarn_params_for_config(&c).unwrap().unwrap();
        let table = YarnRopeTable::from_config(&c, &gpu).unwrap().expect("yarn table");
        assert_eq!(table.attention_scaling(), host_att);
        assert_eq!(table.debug_inv_freq().unwrap(), host_inv);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // The only test here is sycl-gated; without sycl the glob is unused.
    #[cfg(feature = "sycl")]
    use super::*;

    /// `rope_asymmetric_maybe_yarn` (@321): the n_rot-mismatch bail, the YaRN-table arm and the
    /// plain-theta arm. Oracle: host NeoX rotation from the table's own `debug_inv_freq`
    /// (yarn) and `theta^(-2i/n_rot)` (plain); mismatch text is fixed by construction.
    /// Closures @275/@277 (alloc / H2D error mappers) are RESIDUE: need a device fault.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn wp28i2_rope_maybe_yarn_arms_match_host() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let dir = std::env::temp_dir().join(format!("laiath_wp28i2_yarn_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("config.json");
        std::fs::write(&p, r#"{"block_size":15,"num_hidden_layers":5,"num_target_layers":40,
            "hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
            "intermediate_size":6144,"rms_norm_eps":1e-6,"max_position_embeddings":262144,
            "rope_parameters":{"rope_type":"yarn","factor":32.0,
            "original_max_position_embeddings":8192,"rope_theta":10000000.0}}"#).unwrap();
        let cfg = DFlashConfig::from_hf_config_json(&p).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let table = YarnRopeTable::from_config(&cfg, &gpu).unwrap().expect("yarn table");

        let (n_tokens, n_heads, head_dim, n_rot, pos_offset) = (3usize, 2usize, 128usize, 128usize, 5usize);
        let n = n_tokens * n_heads * head_dim;
        let x: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let buf = gpu.alloc::<f32>(n).unwrap();

        // mismatch arm: rejected before any kernel launch
        let e = unsafe {
            rope_asymmetric_maybe_yarn(Some(&table), buf.as_mut_ptr(), n_tokens, n_heads, head_dim, 64, 1e4, 0)
        }
        .unwrap_err()
        .to_string();
        assert!(e.contains("YaRN table built for rope_dim=128 but RoPE called with n_rot=64"), "{e}");

        let host = |inv: &[f32], scale: f64| -> Vec<f32> {
            let half = n_rot / 2;
            let mut out = x.clone();
            for t in 0..n_tokens {
                let pos = (pos_offset + t) as f64;
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * head_dim;
                    for i in 0..half {
                        let f = pos * inv[i] as f64;
                        let (c, s) = (f.cos() * scale, f.sin() * scale);
                        let (x0, x1) = (x[base + i] as f64, x[base + i + half] as f64);
                        out[base + i] = (x0 * c - x1 * s) as f32;
                        out[base + i + half] = (x0 * s + x1 * c) as f32;
                    }
                }
            }
            out
        };
        let close = |a: &[f32], b: &[f32]| {
            for (i, (u, v)) in a.iter().zip(b).enumerate() {
                assert!((u - v).abs() < 2e-3, "elem {i}: gpu {u} host {v}");
            }
        };

        // yarn arm
        buf.copy_from_host(&x).unwrap();
        unsafe {
            rope_asymmetric_maybe_yarn(Some(&table), buf.as_mut_ptr(), n_tokens, n_heads, head_dim, n_rot, 1e4, pos_offset)
        }
        .unwrap();
        let mut got = vec![0f32; n];
        buf.copy_to_host(&mut got).unwrap();
        close(&got, &host(&table.debug_inv_freq().unwrap(), table.attention_scaling() as f64));

        // plain-theta arm
        buf.copy_from_host(&x).unwrap();
        unsafe { rope_asymmetric_maybe_yarn(None, buf.as_mut_ptr(), n_tokens, n_heads, head_dim, n_rot, 1e4, pos_offset) }
            .unwrap();
        buf.copy_to_host(&mut got).unwrap();
        let inv: Vec<f32> = (0..n_rot / 2).map(|i| 1e4f64.powf(-2.0 * i as f64 / n_rot as f64) as f32).collect();
        close(&got, &host(&inv, 1.0));
    }
}
