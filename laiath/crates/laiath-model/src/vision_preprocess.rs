// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Standalone reimplementation of HuggingFace transformers'
//! `Qwen2VLImageProcessor` (`image_processing_pil_qwen2_vl.py`) preprocessing
//! pipeline, bit-for-bit, for the `Qwen/Qwen3.5-35B-A3B` checkpoint's vision
//! tower config (`patch_size=16`, `spatial_merge_size=2`,
//! `temporal_patch_size=2`).
//!
//! Scope (Phase 1 of the vision-enablement plan): this module is
//! standalone. It is NOT wired into any live request path, `EngineRequest`,
//! or the tokenizer/engine state machine. It exists so `pixel_values` /
//! `image_grid_thw` can be produced from raw image bytes and numerically
//! diffed against the local transformers install, ahead of the GGUF/mmproj
//! loading (Phase 2) and GPU ViT forward (Phase 4) work that will actually
//! consume it.
//!
//! Reference: `image_processing_pil_qwen2_vl.py:57-83` (`smart_resize`) and
//! `:143-224` (`_preprocess`) in transformers==5.5.4.

use anyhow::{Context, Result};

/// CLIP/OpenAI normalization constants used by `Qwen2VLImageProcessor`
/// (`image_utils.OPENAI_CLIP_MEAN` / `OPENAI_CLIP_STD`). Not used by this
/// checkpoint's config (see `VisionPreprocessConfig::default`'s doc
/// comment) — kept for reference/other checkpoints that may use them.
pub const OPENAI_CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const OPENAI_CLIP_STD: [f32; 3] = [0.26862955, 0.2613026, 0.2757771];

/// Vision preprocessing configuration for one checkpoint.
///
/// `min_pixels`/`max_pixels` are flagged in the vision-enablement plan as
/// "unverified locally": no `preprocessor_config.json` exists in the local
/// HF cache snapshot for this checkpoint (never fetched, no network access
/// available to retrieve it), so these two values are carried over from an
/// earlier draft of the design doc rather than confirmed against a real
/// config file. Treat them as provisional until a real
/// `preprocessor_config.json` is obtained (see plan's Open Questions §1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionPreprocessConfig {
    pub patch_size: u32,
    pub merge_size: u32,
    pub temporal_patch_size: u32,
    /// Provisional, unverified locally — see struct doc comment.
    pub min_pixels: u32,
    /// Provisional, unverified locally — see struct doc comment.
    pub max_pixels: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl Default for VisionPreprocessConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            merge_size: 2,
            temporal_patch_size: 2,
            // Provisional: 65536 = 256*256, 16777216 = 4096*4096. Not
            // confirmed against a real preprocessor_config.json for this
            // checkpoint (see struct doc comment / plan Open Questions §1).
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            // Confirmed against the real checkpoint's
            // `preprocessor_config.json` (found at
            // `$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/preprocessor_config.json`,
            // `image_processor_type: "Qwen2VLImageProcessorFast"`):
            // `image_mean: [0.5, 0.5, 0.5]`, `image_std: [0.5, 0.5, 0.5]`.
            // NOT the OPENAI_CLIP_MEAN/STD default the processor class falls
            // back to when unconfigured.
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        }
    }
}

/// Round-half-to-even ("banker's rounding"), matching Python 3's built-in
/// `round()` used by `smart_resize`. Rust's `f64::round()` is
/// round-half-away-from-zero, which disagrees with Python exactly on
/// half-integer inputs (e.g. `round(0.5)` -> 0 in Python, 1 in Rust), so
/// this is a manual port rather than a direct `f64::round()` call.
fn round_half_to_even(x: f64) -> f64 {
    let floor = x.floor();
    let diff = x - floor;
    if diff < 0.5 {
        floor
    } else if diff > 0.5 {
        floor + 1.0
    } else {
        // Exactly halfway: round to the even neighbor.
        if (floor as i64) % 2 == 0 {
            floor
        } else {
            floor + 1.0
        }
    }
}

/// `image_processing_pil_qwen2_vl.py:57-83`'s `smart_resize`.
///
/// Rescales `(height, width)` so that: both dimensions are divisible by
/// `factor`; the total pixel count lands within `[min_pixels, max_pixels]`;
/// and the aspect ratio is preserved as closely as possible.
///
/// # Panics
///
/// Panics if `max(height, width) / min(height, width) > 200`, matching the
/// Python reference's `ValueError` (this is an input precondition
/// violation, not a runtime/IO failure, so it is not modeled as a
/// recoverable `Result` error here).
pub fn smart_resize(height: u32, width: u32, factor: u32, min_pixels: u32, max_pixels: u32) -> (u32, u32) {
    let (h, w) = (height as f64, width as f64);
    let f = factor as f64;
    assert!(
        h.max(w) / h.min(w) <= 200.0,
        "absolute aspect ratio must be smaller than 200, got {}",
        h.max(w) / h.min(w)
    );

    let mut h_bar = round_half_to_even(h / f) * f;
    let mut w_bar = round_half_to_even(w / f) * f;

    if h_bar * w_bar > max_pixels as f64 {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = (f).max((h / beta / f).floor() * f);
        w_bar = (f).max((w / beta / f).floor() * f);
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }

    (h_bar as u32, w_bar as u32)
}

/// PIL's cubic convolution filter with `a = -0.5` (`Resample.c`'s
/// `cubic_filter`), support radius 2.0. This is the kernel behind
/// `PIL.Image.Resampling.BICUBIC`.
fn cubic_filter(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Fixed-point precision (in bits) used for resize filter coefficients,
/// matching PIL's `Resample.c` (`PRECISION_BITS = 32 - 8 - 2`). PIL
/// accumulates convolutions in fixed-point integer arithmetic (not
/// floating point), which changes rounding at half-integer boundaries
/// relative to a naive `f64` + round-to-nearest implementation — matching
/// this exactly is required for bit-for-bit parity with PIL's `clip8`.
const PRECISION_BITS: i32 = 32 - 8 - 2;

/// Precomputed per-output-pixel filter: `(left_bound, weights)` where
/// `weights[i]` applies to source pixel `left_bound + i`. Weights are
/// pre-normalized (sum to 1.0 in floating point) then quantized to
/// fixed-point `i32` matching PIL's `normalize_coeffs_8bpc`.
struct ResampleFilter {
    bounds: Vec<(i64, i64)>, // (min_src_index, size)
    weights: Vec<Vec<i32>>,  // fixed-point, scaled by 1 << PRECISION_BITS
}

/// Precompute 1-D resample filters for each output coordinate, replicating
/// PIL's `Resample.c` `precompute_coeffs`: support is widened (and the
/// filter argument rescaled) by `max(1.0, in_size/out_size)` when
/// downsampling, which acts as an implicit box/anti-alias pre-filter; when
/// upsampling the support stays at the base radius (2.0 for cubic).
fn precompute_coeffs(in_size: usize, out_size: usize) -> ResampleFilter {
    let in_size_f = in_size as f64;
    let out_size_f = out_size as f64;
    let scale = in_size_f / out_size_f;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale; // cubic filter support radius = 2.0

    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = Vec::with_capacity(out_size);

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support).floor() as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support).ceil() as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        let xsize = xmax - xmin;

        let mut w = Vec::with_capacity(xsize as usize);
        let mut ww_sum = 0.0f64;
        for x in 0..xsize {
            let arg = (xmin + x) as f64 - center + 0.5;
            let ww = cubic_filter(arg / filterscale);
            w.push(ww);
            ww_sum += ww;
        }
        if ww_sum != 0.0 {
            for ww in &mut w {
                *ww /= ww_sum;
            }
        }

        // Quantize to fixed-point, matching PIL's `normalize_coeffs_8bpc`:
        // `(int)(-0.5 + w * (1 << PRECISION_BITS))` for negative weights,
        // `(int)(0.5 + w * (1 << PRECISION_BITS))` for non-negative weights
        // (i.e. round-half-away-from-zero at the fixed-point scale, done via
        // truncating cast after adding the appropriately-signed 0.5 bias).
        let scale_i = (1i64 << PRECISION_BITS) as f64;
        let w_fixed: Vec<i32> = w
            .iter()
            .map(|&ww| {
                let scaled = ww * scale_i;
                let biased = if scaled < 0.0 { scaled - 0.5 } else { scaled + 0.5 };
                biased as i32
            })
            .collect();

        bounds.push((xmin, xsize));
        weights.push(w_fixed);
    }

    ResampleFilter { bounds, weights }
}

/// Clamp fixed-point accumulator `ss` (already including the
/// round-to-nearest bias of `1 << (PRECISION_BITS - 1)` and shifted right
/// by `PRECISION_BITS`) to `[0, 255]`, matching PIL's `clip8` (`Resample.c`).
fn clip8(ss: i32) -> u8 {
    let v = ss >> PRECISION_BITS;
    if v <= 0 {
        0
    } else if v >= 255 {
        255
    } else {
        v as u8
    }
}

/// Hand-rolled reimplementation of PIL's `BICUBIC` resize
/// (`Image.Resampling.BICUBIC`, `Resample.c`'s `ImagingResampleHorizontal`
/// then `ImagingResampleVertical`), replacing the `image` crate's builtin
/// filters (which numerically diverge from PIL's exact cubic-convolution
/// kernel + antialiasing-on-downsample behavior). Operates on an RGB8
/// image, resizing to `(out_width, out_height)`.
///
/// PIL always resamples horizontally first, then vertically, rounding and
/// clamping to `u8` after the horizontal pass (matching `Resample.c`'s
/// intermediate `UINT8` image), before the vertical pass.
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
fn pil_bicubic_resize(
    src: &image::RgbImage,
    out_width: u32,
    out_height: u32,
) -> image::RgbImage {
    let in_width = src.width() as usize;
    let in_height = src.height() as usize;
    let out_width = out_width as usize;
    let out_height = out_height as usize;
    const CH: usize = 3;

    // Rounding bias added before the fixed-point shift in `clip8`, matching
    // PIL's `Resample.c` (`1 << (PRECISION_BITS - 1)`).
    const ROUND_BIAS: i32 = 1 << (PRECISION_BITS - 1);

    // Horizontal pass: (in_height, in_width, CH) -> (in_height, out_width, CH).
    let h_filter = precompute_coeffs(in_width, out_width);
    let mut horiz = vec![0u8; in_height * out_width * CH];
    for y in 0..in_height {
        for ox in 0..out_width {
            let (xmin, xsize) = h_filter.bounds[ox];
            let w = &h_filter.weights[ox];
            for c in 0..CH {
                let mut acc: i32 = ROUND_BIAS;
                for i in 0..xsize as usize {
                    let sx = (xmin as usize) + i;
                    let px = src.get_pixel(sx as u32, y as u32).0[c];
                    acc += px as i32 * w[i];
                }
                horiz[(y * out_width + ox) * CH + c] = clip8(acc);
            }
        }
    }

    // Vertical pass: (in_height, out_width, CH) -> (out_height, out_width, CH).
    let v_filter = precompute_coeffs(in_height, out_height);
    let mut out = image::RgbImage::new(out_width as u32, out_height as u32);
    for oy in 0..out_height {
        let (ymin, ysize) = v_filter.bounds[oy];
        let w = &v_filter.weights[oy];
        for ox in 0..out_width {
            let mut acc = [ROUND_BIAS; CH];
            for i in 0..ysize as usize {
                let sy = (ymin as usize) + i;
                for c in 0..CH {
                    acc[c] += horiz[(sy * out_width + ox) * CH + c] as i32 * w[i];
                }
            }
            let pixel = image::Rgb([clip8(acc[0]), clip8(acc[1]), clip8(acc[2])]);
            out.put_pixel(ox as u32, oy as u32, pixel);
        }
    }

    out
}

/// Decode `raw_bytes` into an RGB8 image via the `image` crate (`zune-jpeg`
/// for JPEG inputs, matching the crate's other builtin decoders for
/// everything else).
///
/// Note: `zune-jpeg`'s JPEG decode was empirically found to diverge from
/// PIL's decode (which goes through libjpeg-turbo) by +/-1/255 on ~0.27% of
/// pixels (IDCT/chroma-upsampling rounding differences) — see
/// `preprocess_image_matches_python_oracle_on_mathv_1327`'s doc comment for
/// the resulting tolerance on the production-path oracle test, and
/// `resize_and_normalize_logic_is_bit_exact_given_identical_decoded_bytes`
/// for a decoder-independent bit-exact check of the resize/normalize logic.
/// A libjpeg-turbo decode path (via the `turbojpeg` crate) was evaluated as
/// a way to remove this divergence at the source, but was found to be
/// 2.7x-5.3x slower in this environment (no NASM available, so it had to be
/// built without SIMD) and pulls in a C toolchain build dependency plus a
/// native/unsafe FFI surface; `turbojpeg` is therefore kept as a
/// test-only (`dev-dependencies`) fixture decoder rather than used on the
/// production preprocessing path.
fn decode_to_rgb8(raw_bytes: &[u8]) -> Result<image::RgbImage> {
    let img = image::load_from_memory(raw_bytes).context("failed to decode image")?;
    Ok(img.to_rgb8())
}

/// Decode `raw_bytes` and run the full `Qwen2VLImageProcessor` pipeline:
/// decode -> resize (smart_resize + bicubic-equivalent interpolation) ->
/// rescale (`/255`) -> normalize (CLIP mean/std) -> temporal-pad -> patchify
/// (reshape/permute/flatten).
///
/// Returns `(pixel_values, image_grid_thw)` where `pixel_values` is the
/// flattened `[grid_t*grid_h*grid_w, C*temporal_patch_size*patch_size*patch_size]`
/// tensor (row-major, matching the Python reference's final `.reshape(...)`)
/// and `image_grid_thw = [grid_t, grid_h, grid_w]`.
///
/// Resize uses [`pil_bicubic_resize`], a hand-rolled reimplementation of
/// PIL's exact `BICUBIC` cubic-convolution kernel (`a = -0.5`, support
/// radius 2.0, widened/antialiased support when downsampling, horizontal
/// pass then vertical pass with `u8` rounding/clamping in between) rather
/// than the `image` crate's builtin filters, which were empirically found
/// to diverge numerically from PIL (verified against `mathv-1327.jpg` via
/// the Python oracle).
pub fn preprocess_image(raw_bytes: &[u8], cfg: &VisionPreprocessConfig) -> Result<(Vec<f32>, [usize; 3])> {
    let rgb_src = decode_to_rgb8(raw_bytes)?;
    preprocess_rgb8(&rgb_src, cfg)
}

/// Same pipeline as [`preprocess_image`] (resize -> rescale -> normalize ->
/// temporal-pad -> patchify), but starting from an already-decoded RGB8
/// image rather than raw encoded bytes. Factored out so the decoder used to
/// produce `rgb_src` is a free choice of the caller — production code always
/// goes through [`preprocess_image`] (`decode_to_rgb8`, `image`crate/
/// zune-jpeg), while `resize_and_normalize_logic_is_bit_exact_given_identical_decoded_bytes`
/// below feeds it a libjpeg-turbo-decoded buffer to isolate the
/// resize/normalize/permute logic from decoder choice.
fn preprocess_rgb8(rgb_src: &image::RgbImage, cfg: &VisionPreprocessConfig) -> Result<(Vec<f32>, [usize; 3])> {
    let (width, height) = (rgb_src.width(), rgb_src.height());

    // `smart_resize` asserts these as preconditions; the image here is
    // client-supplied, so reject it with an error instead of panicking.
    if width == 0 || height == 0 {
        anyhow::bail!("image has a zero dimension ({width}x{height})");
    }
    if u64::from(width.max(height)) > 200 * u64::from(width.min(height)) {
        anyhow::bail!("absolute aspect ratio must be smaller than 200, got {width}x{height}");
    }

    let factor = cfg.patch_size * cfg.merge_size;
    let (resized_height, resized_width) =
        smart_resize(height, width, factor, cfg.min_pixels, cfg.max_pixels);
    if u64::from(resized_height) * u64::from(resized_width) < u64::from(height) * u64::from(width) {
        eprintln!("[vision] image downscaled {width}x{height} -> {resized_width}x{resized_height}");
    }

    // PIL-exact BICUBIC resize (see `pil_bicubic_resize` doc comment).
    let rgb = pil_bicubic_resize(rgb_src, resized_width, resized_height);

    let grid_h = (resized_height / cfg.patch_size) as usize;
    let grid_w = (resized_width / cfg.patch_size) as usize;
    let grid_t: usize = 1;

    // Single frame, temporal-padded by repeating it for every temporal slot.
    let frame = normalize_frame_chw(&rgb, cfg);
    let mut out = vec![0f32; patchify_len(grid_t, grid_h, grid_w, cfg)];
    for tp in 0..cfg.temporal_patch_size as usize {
        patchify_frame_into(&mut out, &frame, 0, tp, grid_t, grid_h, grid_w, cfg);
    }

    Ok((out, [grid_t, grid_h, grid_w]))
}

/// rescale (/255) + normalize one resized RGB8 frame, laid out as [C][H][W]
/// (channel-major, matching the Python reference's HWC->pre-reshape tensor
/// before it inserts the channel axis in the 10-D reshape of
/// [`patchify_frame_into`]).
fn normalize_frame_chw(rgb: &image::RgbImage, cfg: &VisionPreprocessConfig) -> Vec<f32> {
    let channels: usize = 3;
    let h = rgb.height() as usize;
    let w = rgb.width() as usize;
    let mut frame = vec![0f32; channels * h * w];
    for y in 0..h {
        for x in 0..w {
            let px = rgb.get_pixel(x as u32, y as u32);
            for c in 0..channels {
                let v = px.0[c] as f32 / 255.0;
                let normalized = (v - cfg.image_mean[c]) / cfg.image_std[c];
                frame[c * h * w + y * w + x] = normalized;
            }
        }
    }
    frame
}

/// Element count of the patchified output `[grid_t*grid_h*grid_w, C*T*P*P]`.
fn patchify_len(grid_t: usize, grid_h: usize, grid_w: usize, cfg: &VisionPreprocessConfig) -> usize {
    let p = cfg.patch_size as usize;
    grid_t * grid_h * grid_w * 3 * cfg.temporal_patch_size as usize * p * p
}

/// Scatter one normalized `[C][H][W]` frame into the patchified output as
/// temporal slot `tp` of temporal group `tg`.
///
/// Reference reshape to (1, grid_t, temporal_patch_size, C, grid_h/merge,
/// merge, patch, grid_w/merge, merge, patch) then permute
/// (0,1,4,7,5,8,3,2,6,9) then flatten to
/// (grid_t*grid_h*grid_w, C*temporal_patch_size*patch_size*patch_size):
/// the axes become [batch,grid_t,gh,gw,mh,mw,c,t,ph,pw], so the row axis nests
/// (grid_t, gh, gw, mh, mw) — NOT (gh, mh, gw, mw) — and the column axis is
/// (c, t, ph, pw) (verified against a numpy reproduction of the Python
/// reshape/transpose/reshape sequence).
#[allow(clippy::too_many_arguments)]
fn patchify_frame_into(
    out: &mut [f32],
    frame: &[f32],
    tg: usize,
    tp: usize,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    cfg: &VisionPreprocessConfig,
) {
    let channels: usize = 3;
    let patch_size = cfg.patch_size as usize;
    let merge_size = cfg.merge_size as usize;
    let temporal_patch_size = cfg.temporal_patch_size as usize;
    let h = grid_h * patch_size;
    let w = grid_w * patch_size;
    debug_assert!(tg < grid_t && tp < temporal_patch_size);
    debug_assert_eq!(frame.len(), channels * h * w);
    let gh_groups = grid_h / merge_size;
    let gw_groups = grid_w / merge_size;
    let row_len = channels * temporal_patch_size * patch_size * patch_size;

    for gh in 0..gh_groups {
        for gw in 0..gw_groups {
            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    let row = tg * grid_h * grid_w
                        + ((gh * gw_groups + gw) * merge_size + mh) * merge_size
                        + mw;
                    let row_base = row * row_len;
                    for c in 0..channels {
                        for ph in 0..patch_size {
                            let src_h = gh * merge_size * patch_size + mh * patch_size + ph;
                            let src_w = gw * merge_size * patch_size + mw * patch_size;
                            let src_idx = c * h * w + src_h * w + src_w;
                            let dst = row_base + ((c * temporal_patch_size + tp) * patch_size + ph) * patch_size;
                            out[dst..dst + patch_size].copy_from_slice(&frame[src_idx..src_idx + patch_size]);
                        }
                    }
                }
            }
        }
    }
}

impl VisionPreprocessConfig {
    /// Video processor config of the Qwen3.6-35B-A3B checkpoint
    /// (`video_preprocessor_config.json`: `size.longest_edge` 25165824,
    /// `size.shortest_edge` 4096, patch 16, temporal 2, merge 2, mean/std 0.5).
    pub fn video() -> Self {
        Self {
            patch_size: 16,
            merge_size: 2,
            temporal_patch_size: 2,
            min_pixels: 4_096,
            max_pixels: 25_165_824,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        }
    }

    /// Inkling-2 image processor config (`Inkling2ImageProcessor`: patch 20,
    /// merge 2, no temporal slot, mean = std = 0.5; mmproj header and RA-6
    /// agree). `min_pixels`/`max_pixels` are unused: the Inkling processor has
    /// no resize and no pixel cap (`--max-ctx` bounds large images through the
    /// admission token check).
    pub fn inkling2() -> Self {
        Self {
            patch_size: 20,
            merge_size: 2,
            temporal_patch_size: 1,
            min_pixels: 0,
            max_pixels: u32::MAX,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        }
    }
}

/// Decode `raw_bytes` (alpha kept) and run the Inkling-2 image pipeline,
/// see [`preprocess_rgba8_inkling2`].
pub fn preprocess_image_inkling2(raw_bytes: &[u8], cfg: &VisionPreprocessConfig) -> Result<(Vec<f32>, [usize; 3])> {
    let img = image::load_from_memory(raw_bytes).context("failed to decode image")?;
    preprocess_rgba8_inkling2(&img.to_rgba8(), cfg)
}

/// Inkling-2 preprocessing from a decoded RGBA8 image, mirroring
/// `image_processing_inkling2.py` (`Inkling2ImageProcessor`, in-library copy
/// read 2026-12-20): `convert_to_rgb` :59-70 composites alpha onto an 8-px
/// checkerboard (204/153, `(rgb*a + bg*(255-a) + 127) // 255`; opaque pixels
/// are unchanged); `_preprocess` :73-98 pads the image at the bottom/right to
/// `ceil(H/tile)*tile x ceil(W/tile)*tile` (`tile = patch*merge = 40`) with
/// fill -1.0 on the 0-255 scale BEFORE rescale (/255) and normalize, with NO
/// resize and no pixel cap, then cuts it into `(rows, cols, 40, 40, C)` tiles.
///
/// Returns `(pixel_values, [1, grid_h, grid_w])` with the PRE-merge patch grid
/// (`grid_h = 2*rows`, `grid_w = 2*cols`). `pixel_values` is
/// `[grid_h*grid_w, patch*patch*3]` rows (HWC inside a row: ph, pw, c), ordered
/// (gh, gw, mh, mw) so the 4 rows of one merged token are adjacent; the same
/// data as the HF `(n_merged, 40, 40, 3)` tile.
pub fn preprocess_rgba8_inkling2(
    rgba: &image::RgbaImage,
    cfg: &VisionPreprocessConfig,
) -> Result<(Vec<f32>, [usize; 3])> {
    let (width, height) = (rgba.width() as usize, rgba.height() as usize);
    if width == 0 || height == 0 {
        anyhow::bail!("image has a zero dimension ({width}x{height})");
    }
    let patch = cfg.patch_size as usize;
    let merge = cfg.merge_size as usize;
    let tile = patch * merge;
    let rows = height.div_ceil(tile);
    let cols = width.div_ceil(tile);
    let row_len = patch * patch * 3;
    let pad_norm = |c: usize| (-1.0f32 / 255.0 - cfg.image_mean[c]) / cfg.image_std[c];

    let mut out = vec![0f32; rows * merge * cols * merge * row_len];
    for gh in 0..rows {
        for gw in 0..cols {
            for mh in 0..merge {
                for mw in 0..merge {
                    let row = ((gh * cols + gw) * merge + mh) * merge + mw;
                    let base = row * row_len;
                    for ph in 0..patch {
                        let y = gh * tile + mh * patch + ph;
                        for pw in 0..patch {
                            let x = gw * tile + mw * patch + pw;
                            let dst = base + (ph * patch + pw) * 3;
                            if y >= height || x >= width {
                                for c in 0..3 {
                                    out[dst + c] = pad_norm(c);
                                }
                            } else {
                                let px = rgba.get_pixel(x as u32, y as u32).0;
                                let a = i32::from(px[3]);
                                let bg = if ((y / 8) + (x / 8)) % 2 == 0 { 204 } else { 153 };
                                for c in 0..3 {
                                    let v = (i32::from(px[c]) * a + bg * (255 - a) + 127) / 255;
                                    out[dst + c] = (v as f32 / 255.0 - cfg.image_mean[c]) / cfg.image_std[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out, [1, rows * merge, cols * merge]))
}

/// Largest temporal-group patch count (`(h_bar/16)*(w_bar/16)`) the ViT path
/// accepts for one video group (plan.md L2-PRE-3).
pub const MAX_VIDEO_GROUP_PATCHES: usize = 49152;

/// HF `video_processing_qwen3_vl.py` `smart_resize` (L35-61): the pixel
/// budget is over ALL frames; the over-budget scale uses `num_frames` (not
/// `t_bar`) in beta.
pub fn smart_resize_video(
    num_frames: usize,
    height: u32,
    width: u32,
    temporal_factor: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32)> {
    if height < factor || width < factor {
        let side = if height < factor { height } else { width };
        anyhow::bail!("video frame side {side} is smaller than the resize factor {factor}");
    }
    if u64::from(height.max(width)) > 200 * u64::from(height.min(width)) {
        anyhow::bail!("absolute aspect ratio must be smaller than 200, got {width}x{height}");
    }
    let (h, w, f) = (f64::from(height), f64::from(width), f64::from(factor));
    let n = num_frames as f64;
    let tf = temporal_factor as usize;
    let t_bar = (num_frames.div_ceil(tf) * tf) as f64;
    let mut h_bar = round_half_to_even(h / f) * f;
    let mut w_bar = round_half_to_even(w / f) * f;
    if t_bar * h_bar * w_bar > f64::from(max_pixels) {
        let beta = ((n * h * w) / f64::from(max_pixels)).sqrt();
        h_bar = f.max((h / beta / f).floor() * f);
        w_bar = f.max((w / beta / f).floor() * f);
    } else if t_bar * h_bar * w_bar < f64::from(min_pixels) {
        let beta = (f64::from(min_pixels) / (n * h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// Per temporal group timestamp: indices padded with the last one to a
/// multiple of `merge` (the temporal group size), `ts = idx / fps`, group
/// value = (first + last timestamp of the group) / 2.
pub fn video_group_timestamps(indices: &[u32], fps: f64, merge: usize) -> Vec<f64> {
    if indices.is_empty() || merge == 0 {
        return Vec::new();
    }
    let padded = indices.len().div_ceil(merge) * merge;
    let at = |i: usize| f64::from(indices[i.min(indices.len() - 1)]) / fps;
    (0..padded / merge)
        .map(|g| (at(g * merge) + at(g * merge + merge - 1)) / 2.0)
        .collect()
}

/// Header-only result of [`plan_video`].
#[derive(Debug, Clone, PartialEq)]
pub struct VideoPlan {
    pub grid_thw: [usize; 3],
    /// Resized `(height, width)` of every frame.
    pub resized_hw: (u32, u32),
    pub timestamps: Vec<f64>,
}

/// Decoded video: patchified tensor `[t*h*w, 3*2*16*16]`, grid and group timestamps.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoPreprocessed {
    pub pixel_values: Vec<f32>,
    pub grid_thw: [usize; 3],
    pub timestamps: Vec<f64>,
}

fn frame_header_size(bytes: &[u8]) -> Result<(u32, u32)> {
    image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to read video frame header")?
        .into_dimensions()
        .context("failed to read video frame header")
}

/// Header-only half of [`preprocess_video`]: frame sizes from the image
/// headers, one-size and side checks, `smart_resize_video`, timestamps and the
/// per-group cap. No pixel is decoded.
pub fn plan_video(
    frames: &[&[u8]],
    fps: f64,
    frames_indices: &[u32],
    cfg: &VisionPreprocessConfig,
) -> Result<VideoPlan> {
    if frames.is_empty() {
        anyhow::bail!("video has no frames");
    }
    if frames_indices.len() != frames.len() {
        anyhow::bail!(
            "video frames_indices has {} entries for {} frames",
            frames_indices.len(),
            frames.len()
        );
    }
    if !(fps.is_finite() && fps > 0.0) {
        anyhow::bail!("video fps must be finite and > 0, got {fps}");
    }
    let (w0, h0) = frame_header_size(frames[0]).context("video frame 0")?;
    for (i, f) in frames.iter().enumerate().skip(1) {
        let (w, h) = frame_header_size(f).with_context(|| format!("video frame {i}"))?;
        if (w, h) != (w0, h0) {
            anyhow::bail!("video frame {i} has size {w}x{h}, expected {w0}x{h0}");
        }
    }
    let factor = cfg.patch_size * cfg.merge_size;
    let (rh, rw) = smart_resize_video(
        frames.len(),
        h0,
        w0,
        cfg.temporal_patch_size,
        factor,
        cfg.min_pixels,
        cfg.max_pixels,
    )?;
    let grid_t = frames.len().div_ceil(cfg.temporal_patch_size as usize);
    let grid_h = (rh / cfg.patch_size) as usize;
    let grid_w = (rw / cfg.patch_size) as usize;
    let p = grid_h * grid_w;
    if p > MAX_VIDEO_GROUP_PATCHES {
        anyhow::bail!(
            "video temporal group of {p} patches exceeds the per-group limit of {MAX_VIDEO_GROUP_PATCHES} (a 1-frame video above 12582912 pixels); send at least 2 frames or smaller frames"
        );
    }
    Ok(VideoPlan {
        grid_thw: [grid_t, grid_h, grid_w],
        resized_hw: (rh, rw),
        timestamps: video_group_timestamps(frames_indices, fps, cfg.temporal_patch_size as usize),
    })
}

/// Video preprocessing as HF `Qwen3VLVideoProcessor`: one budget resize over
/// all frames, PIL-exact bicubic per frame, odd count padded with the last
/// frame, real two-frame temporal patches. Decodes one frame at a time after
/// [`plan_video`] has validated every header (plan.md L2-PRE-1).
pub fn preprocess_video(
    frames: &[&[u8]],
    fps: f64,
    frames_indices: &[u32],
    cfg: &VisionPreprocessConfig,
) -> Result<VideoPreprocessed> {
    let plan = plan_video(frames, fps, frames_indices, cfg)?;
    let [grid_t, grid_h, grid_w] = plan.grid_thw;
    let (rh, rw) = plan.resized_hw;
    let mut out = vec![0f32; patchify_len(grid_t, grid_h, grid_w, cfg)];
    let tps = cfg.temporal_patch_size as usize;
    for (i, bytes) in frames.iter().enumerate() {
        let rgb_src = decode_to_rgb8(bytes).with_context(|| format!("video frame {i}"))?;
        let rgb = pil_bicubic_resize(&rgb_src, rw, rh);
        drop(rgb_src);
        let frame = normalize_frame_chw(&rgb, cfg);
        drop(rgb);
        patchify_frame_into(&mut out, &frame, i / tps, i % tps, grid_t, grid_h, grid_w, cfg);
        if i + 1 == frames.len() {
            // Pad the odd tail with the last frame.
            for pad_tp in (i % tps + 1)..tps {
                patchify_frame_into(&mut out, &frame, i / tps, pad_tp, grid_t, grid_h, grid_w, cfg);
            }
        }
    }
    Ok(VideoPreprocessed {
        pixel_values: out,
        grid_thw: plan.grid_thw,
        timestamps: plan.timestamps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Ground-truth (h_bar, w_bar) pairs generated by running the actual
    // Python `smart_resize` from `image_processing_pil_qwen2_vl.py` (via
    // the local transformers==5.5.4 install) with factor=32 (patch_size=16
    // * merge_size=2), min_pixels=65536, max_pixels=16777216.

    const FACTOR: u32 = 32;
    const MIN_PIXELS: u32 = 65_536;
    const MAX_PIXELS: u32 = 16_777_216;

    /// D-2 (SDL505): a client image with aspect ratio > 200 or a zero
    /// dimension returns an error from `preprocess_image`, no panic.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn preprocess_image_rejects_extreme_aspect_ratio_without_panic() {
        let cfg = VisionPreprocessConfig::default();
        for (w, h) in [(1u32, 300u32), (300, 1), (1, 201)] {
            let img = image::RgbImage::new(w, h);
            let mut png = Vec::new();
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
                .unwrap();
            let r = std::panic::catch_unwind(|| preprocess_image(&png, &cfg));
            let r = r.unwrap_or_else(|_| panic!("preprocess_image panicked on {w}x{h}"));
            let err = r.expect_err("extreme aspect ratio must be rejected");
            assert!(err.to_string().contains("aspect ratio"), "{w}x{h}: {err}");
        }
        // Exactly 200 is still accepted (the reference's bound is inclusive).
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(image::RgbImage::new(1, 200))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert!(preprocess_image(&png, &cfg).is_ok());
        // Zero dimension (decoders normally refuse it; the guard covers the decoded path).
        let err = preprocess_rgb8(&image::RgbImage::new(0, 5), &cfg).expect_err("zero dim");
        assert!(err.to_string().contains("zero dimension"), "{err}");
    }

    /// D-2 regression: the libFuzzer crash input (1x300 PNG, config byte 00).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn preprocess_image_d2_fuzz_crash_input_is_an_error() {
        // 97-byte libFuzzer crash input (byte 0 = config flags, rest = image bytes), embedded so the test needs no fuzz corpus.
        let data: &[u8] = &[
            0x00, 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00,
            0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01,
            0x2c, 0x08, 0x02, 0x00, 0x00, 0x00, 0x8d, 0x32, 0x4e, 0x82, 0x00, 0x00,
            0x00, 0x27, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x01,
            0x56, 0x46, 0xa6, 0x51, 0xcc, 0x38, 0x1a, 0x06, 0xac, 0xa3, 0x61, 0xc0,
            0x30, 0x72, 0xc2, 0x80, 0x81, 0xe1, 0xf7, 0x7f, 0x70, 0xf6, 0x1f, 0x04,
            0x6e, 0x21, 0x16, 0x03, 0x00, 0x26, 0x39, 0x0b, 0x3f, 0x7a, 0x8d, 0x02,
            0x79, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60,
            0x82,
        ];
        let mut cfg = VisionPreprocessConfig::default();
        if data[0] & 1 != 0 {
            cfg.min_pixels = 4_096;
            cfg.max_pixels = 262_144;
        }
        assert!(preprocess_image(&data[1..], &cfg).is_err());
    }

    #[test]
    fn smart_resize_mathv_1327_dimensions() {
        // mathv-1327.jpg actual dimensions (via PIL Image.open(...).size =
        // (401, 393), i.e. width=401, height=393).
        assert_eq!(
            smart_resize(393, 401, FACTOR, MIN_PIXELS, MAX_PIXELS),
            (384, 416)
        );
    }

    #[test]
    fn smart_resize_small_square_min_pixels_clamp() {
        // 100x100 lands below min_pixels after the initial round, exercising
        // the min_pixels clamp branch.
        assert_eq!(
            smart_resize(100, 100, FACTOR, MIN_PIXELS, MAX_PIXELS),
            (256, 256)
        );
    }

    #[test]
    fn smart_resize_large_image_max_pixels_clamp() {
        // 5000x3000 exercises the max_pixels clamp branch.
        assert_eq!(
            smart_resize(5000, 3000, FACTOR, MIN_PIXELS, MAX_PIXELS),
            (4992, 3008)
        );
    }

    #[test]
    fn smart_resize_tiny_image_min_pixels_clamp() {
        // 10x10 exercises the min_pixels clamp branch from a much smaller
        // starting point than the 100x100 case above.
        assert_eq!(
            smart_resize(10, 10, FACTOR, MIN_PIXELS, MAX_PIXELS),
            (256, 256)
        );
    }

    #[test]
    fn smart_resize_round_half_to_even_low_side() {
        // height=16 -> 16/32 = 0.5 -> Python round() ties to even -> 0.
        // Regression guard for the round-half-to-even port (Rust's
        // f64::round() would instead tie away from zero -> 1).
        assert_eq!(
            smart_resize(16, 400, FACTOR, MIN_PIXELS, MAX_PIXELS),
            (64, 1280)
        );
    }

    #[test]
    fn smart_resize_round_half_to_even_next_tie() {
        // height=48 -> 48/32 = 1.5 -> Python round() ties to even -> 2.
        assert_eq!(
            smart_resize(48, 400, FACTOR, MIN_PIXELS, MAX_PIXELS),
            (96, 768)
        );
    }

    #[test]
    fn round_half_to_even_matches_python_round() {
        // Python: round(0.5)=0, round(1.5)=2, round(2.5)=2, round(3.5)=4.
        assert_eq!(round_half_to_even(0.5), 0.0);
        assert_eq!(round_half_to_even(1.5), 2.0);
        assert_eq!(round_half_to_even(2.5), 2.0);
        assert_eq!(round_half_to_even(3.5), 4.0);
    }

    // -----------------------------------------------------------------
    // Numeric ground-truth verification against the real HuggingFace
    // transformers `Qwen2VLImageProcessorPil` reference implementation.
    //
    // Fixtures are produced by `workloads/scripts/vision_preprocess_oracle.py`
    // (requires a local Python env with `transformers` + `PIL` importable;
    // not run in CI). If the dumped `.bin` fixture is not present (e.g. a
    // CI machine without that Python env), this test skips gracefully
    // rather than failing — same convention as `jinja_render.rs`'s
    // GGUF-path test (`test_model()` / "SKIP: ..." pattern).
    // -----------------------------------------------------------------

    /// `mathv-1327.jpg`'s `image_grid_thw` as printed by the Python oracle
    /// (`workloads/scripts/vision_preprocess_oracle.py`) run against the
    /// real `transformers==5.5.4` `Qwen2VLImageProcessorPil` with
    /// patch_size=16, merge_size=2, temporal_patch_size=2,
    /// min_pixels=65536, max_pixels=16777216:
    /// `image_grid_thw: [[1, 24, 26]]`.
    const ORACLE_GRID_THW: [usize; 3] = [1, 24, 26];

    fn fixture_bin_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("workloads")
            .join("scripts")
            .join("mathv-1327.pixel_values.f32.bin")
    }

    fn image_jpg_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("workloads")
            .join("prompts")
            .join("mathv-1327.jpg")
    }

    fn read_f32_bin(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read fixture bin");
        assert_eq!(bytes.len() % 4, 0, "fixture bin length must be a multiple of 4 bytes");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn preprocess_image_matches_python_oracle_on_mathv_1327() {
        let fixture_path = fixture_bin_path();
        if !fixture_path.exists() {
            eprintln!(
                "SKIP: oracle fixture not found at '{}' (run workloads/scripts/vision_preprocess_oracle.py to generate it)",
                fixture_path.display()
            );
            return;
        }

        let img_path = image_jpg_path();
        let raw_bytes = std::fs::read(&img_path)
            .unwrap_or_else(|e| panic!("failed to read test image at {}: {e}", img_path.display()));

        let cfg = VisionPreprocessConfig::default();
        let (pixel_values, grid_thw) =
            preprocess_image(&raw_bytes, &cfg).expect("preprocess_image should succeed on mathv-1327.jpg");

        assert_eq!(
            grid_thw, ORACLE_GRID_THW,
            "image_grid_thw mismatch vs. Python oracle"
        );

        let expected = read_f32_bin(&fixture_path);
        assert_eq!(
            pixel_values.len(),
            expected.len(),
            "pixel_values length mismatch vs. Python oracle fixture"
        );

        let mut max_abs_diff = 0f32;
        for (a, b) in pixel_values.iter().zip(expected.iter()) {
            let diff = (a - b).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
        }
        eprintln!("preprocess_image_matches_python_oracle_on_mathv_1327: max_abs_diff = {max_abs_diff}");

        // Numeric closeness (NOT bit-exact) to the Python oracle.
        //
        // This test exercises `preprocess_image`, the actual production
        // entry point, which decodes JPEGs via the `image` crate's
        // `zune-jpeg` (pure Rust) — see `decode_to_rgb8`'s doc comment for
        // why libjpeg-turbo (what PIL/the oracle uses) is deliberately NOT
        // used in production.
        //
        // The resize step (`pil_bicubic_resize`) is a hand-rolled PIL
        // `BICUBIC` reimplementation (cubic convolution, a=-0.5, support
        // 2.0, downsample-antialiasing support widening, fixed-point
        // `PRECISION_BITS` accumulation matching `Resample.c`) and was
        // empirically verified to be **bit-exact** with PIL: feeding it
        // PIL's own decoded RGB bytes for `mathv-1327.jpg` and diffing the
        // resized output against PIL's own resize of those same bytes
        // yields max_abs_diff == 0 across all 479232 output bytes (see
        // `resize_and_normalize_logic_is_bit_exact_given_identical_decoded_bytes`
        // below, which proves this in isolation from decoder choice).
        //
        // JPEG decoding is the sole remaining source of divergence here:
        // `zune-jpeg` and PIL (via libjpeg-turbo) decode `mathv-1327.jpg` to
        // RGB buffers differing by +/-1 on ~0.27% of pixels (1278/472779
        // bytes) — IDCT/chroma-upsampling rounding-mode differences between
        // the two decoder implementations, not a resize/permute/normalize
        // bug. That +/-1/255 raw-pixel diff, propagated through `/255` and
        // divided by the smallest CLIP std (~0.2686), reaches up to ~0.03 in
        // normalized space. 0.05 gives headroom above the observed ~0.03
        // while still catching any real regression in the resize/normalize
        // pipeline (those bugs produce much larger diffs, not sub-percent
        // per-pixel noise).
        const MAX_ALLOWED_DIFF: f32 = 0.05;
        assert!(
            max_abs_diff < MAX_ALLOWED_DIFF,
            "max-abs-diff {max_abs_diff} vs. Python oracle exceeds the zune-jpeg-vs-libjpeg-turbo decoder tolerance of {MAX_ALLOWED_DIFF}"
        );
    }

    /// Proves the resize/normalize/permute pipeline itself (everything in
    /// [`preprocess_rgb8`]) is bit-exact against the Python oracle, isolated
    /// from JPEG decoder choice: this test decodes `mathv-1327.jpg` via
    /// `turbojpeg::decompress` (libjpeg-turbo, the same decoder PIL/the
    /// oracle uses — a test-only fixture decoder, see the `turbojpeg`
    /// `dev-dependencies` entry in `Cargo.toml`), then runs it through
    /// [`preprocess_rgb8`] directly (bypassing production's
    /// `decode_to_rgb8`/zune-jpeg).
    ///
    /// If this test ever fails, it means the resize/normalize/permute logic
    /// itself regressed — not a decoder artifact (unlike
    /// `preprocess_image_matches_python_oracle_on_mathv_1327`, which is
    /// production-decoder-sensitive and uses a relaxed tolerance for that
    /// reason).
    ///
    /// Gated behind the `turbojpeg-fixture` feature (Phase 5c): `turbojpeg`'s
    /// native build requires a NASM assembler that isn't available in every
    /// sandbox (see the `Cargo.toml` dependency comment). Run with
    /// `cargo test -p laiath-model --features turbojpeg-fixture` in an
    /// environment with NASM installed.
    #[cfg(feature = "turbojpeg-fixture")]
    #[test]
    fn resize_and_normalize_logic_is_bit_exact_given_identical_decoded_bytes() {
        let fixture_path = fixture_bin_path();
        if !fixture_path.exists() {
            eprintln!(
                "SKIP: oracle fixture not found at '{}' (run workloads/scripts/vision_preprocess_oracle.py to generate it)",
                fixture_path.display()
            );
            return;
        }

        let img_path = image_jpg_path();
        let raw_bytes = std::fs::read(&img_path)
            .unwrap_or_else(|e| panic!("failed to read test image at {}: {e}", img_path.display()));

        // Decode via libjpeg-turbo (matching PIL/the oracle's decoder
        // exactly), not the `image` crate/zune-jpeg used in production.
        let decoded = turbojpeg::decompress(&raw_bytes, turbojpeg::PixelFormat::RGB)
            .expect("turbojpeg decode of mathv-1327.jpg should succeed");
        let rgb_src = image::RgbImage::from_raw(decoded.width as u32, decoded.height as u32, decoded.pixels)
            .expect("turbojpeg decode produced a buffer of unexpected size");

        let cfg = VisionPreprocessConfig::default();
        let (pixel_values, grid_thw) = preprocess_rgb8(&rgb_src, &cfg)
            .expect("preprocess_rgb8 should succeed on turbojpeg-decoded mathv-1327.jpg");

        assert_eq!(
            grid_thw, ORACLE_GRID_THW,
            "image_grid_thw mismatch vs. Python oracle"
        );

        let expected = read_f32_bin(&fixture_path);
        assert_eq!(
            pixel_values.len(),
            expected.len(),
            "pixel_values length mismatch vs. Python oracle fixture"
        );

        let mut max_abs_diff = 0f32;
        for (a, b) in pixel_values.iter().zip(expected.iter()) {
            let diff = (a - b).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
        }
        eprintln!(
            "resize_and_normalize_logic_is_bit_exact_given_identical_decoded_bytes: max_abs_diff = {max_abs_diff}"
        );

        assert_eq!(
            max_abs_diff, 0.0,
            "max-abs-diff {max_abs_diff} vs. Python oracle should be exactly 0 given identical (libjpeg-turbo-decoded) input bytes"
        );
    }

    // -----------------------------------------------------------------
    // Video path (plan.md C-PRE, L2-PRE-1..3)
    // -----------------------------------------------------------------

    fn png_of(img: image::RgbImage) -> Vec<u8> {
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        png
    }

    fn video_smart(n: usize, h: u32, w: u32) -> Result<(u32, u32)> {
        let c = VisionPreprocessConfig::video();
        smart_resize_video(n, h, w, 2, 32, c.min_pixels, c.max_pixels)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn smart_resize_video_budget_branches_and_errors() {
        // In budget.
        assert_eq!(video_smart(2, 64, 64).unwrap(), (64, 64));
        // Over budget: beta uses n=33 (not t_bar=34): HF gives 640x1152 (h x w).
        assert_eq!(video_smart(33, 720, 1280).unwrap(), (640, 1152));
        // Under budget: ceil branch.
        assert_eq!(video_smart(1, 32, 32).unwrap(), (64, 64));
        // Ties round half to even: 48x80 -> 64x64 after the ceil branch.
        assert_eq!(video_smart(2, 48, 80).unwrap(), (64, 64));
        // Side below the factor.
        let e = video_smart(2, 16, 64).unwrap_err().to_string();
        assert_eq!(e, "video frame side 16 is smaller than the resize factor 32");
        let e = video_smart(2, 64, 31).unwrap_err().to_string();
        assert_eq!(e, "video frame side 31 is smaller than the resize factor 32");
        // Aspect ratio.
        assert!(video_smart(2, 32, 32 * 201).unwrap_err().to_string().contains("aspect ratio"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_mixed_size_rejected_from_headers_alone() {
        let a = png_of(image::RgbImage::new(64, 64));
        let b = png_of(image::RgbImage::new(96, 64));
        // Corrupt the pixel data of frame 1 so a decode would fail with a
        // different error: the size error must fire first (headers only).
        let mut b_bad = b.clone();
        let n = b_bad.len();
        for byte in &mut b_bad[n - 20..n - 12] {
            *byte ^= 0xff;
        }
        let cfg = VisionPreprocessConfig::video();
        let err = preprocess_video(&[&a, &b_bad], 24.0, &[0, 1], &cfg).unwrap_err().to_string();
        assert_eq!(err, "video frame 1 has size 96x64, expected 64x64");
        let err = plan_video(&[&a, &b], 24.0, &[0, 1], &cfg).unwrap_err().to_string();
        assert_eq!(err, "video frame 1 has size 96x64, expected 64x64");
        // Side < 32 from the header.
        let tiny = png_of(image::RgbImage::new(16, 64));
        let err = plan_video(&[&tiny, &tiny], 24.0, &[0, 1], &cfg).unwrap_err().to_string();
        assert_eq!(err, "video frame side 16 is smaller than the resize factor 32");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_group_timestamps_odd_count_and_default_fps() {
        let ts = video_group_timestamps(&[0, 1, 2], 24.0, 2);
        assert_eq!(ts.len(), 2);
        assert!((ts[0] - 0.5 / 24.0).abs() < 1e-12);
        // Odd count: index 2 padded with itself.
        assert!((ts[1] - 2.0 / 24.0).abs() < 1e-12);
        assert!(video_group_timestamps(&[], 24.0, 2).is_empty());
        let ts = video_group_timestamps(&[0, 12, 24, 36], 2.0, 2);
        assert_eq!(ts, vec![3.0, 15.0]);
    }

    /// Frame f, pixel (x, y) red value: distinct per (frame, 16x16 patch).
    fn synthetic_frame_png(f: u32) -> Vec<u8> {
        let mut img = image::RgbImage::new(64, 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let patch = (y / 16) * 4 + (x / 16);
                img.put_pixel(x, y, image::Rgb([(f * 50 + patch * 3) as u8, 7, 200]));
            }
        }
        png_of(img)
    }

    fn norm(v: u32) -> f32 {
        (v as f32 / 255.0 - 0.5) / 0.5
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_three_frames_repeat_last_and_patch_order() {
        let pngs: Vec<Vec<u8>> = (0..4).map(synthetic_frame_png).collect();
        let cfg = VisionPreprocessConfig::video();
        // 4 frames, 2 groups, 64x64 -> grid [2,4,4].
        let refs: Vec<&[u8]> = pngs.iter().map(|v| v.as_slice()).collect();
        let v4 = preprocess_video(&refs, 24.0, &[0, 1, 2, 3], &cfg).unwrap();
        assert_eq!(v4.grid_thw, [2, 4, 4]);
        assert_eq!(v4.pixel_values.len(), 2 * 16 * 1536);
        // Row order [t][gh][gw][mh][mw]; columns [c][tp][ph][pw].
        for tg in 0..2usize {
            for gh in 0..2usize {
                for gw in 0..2usize {
                    for mh in 0..2usize {
                        for mw in 0..2usize {
                            let row = tg * 16 + ((gh * 2 + gw) * 2 + mh) * 2 + mw;
                            let patch = ((gh * 2 + mh) * 4 + (gw * 2 + mw)) as u32;
                            for tp in 0..2usize {
                                let f = (tg * 2 + tp) as u32;
                                let got = v4.pixel_values[row * 1536 + (tp * 16) * 16];
                                let want = norm(f * 50 + patch * 3);
                                assert!((got - want).abs() < 1e-5, "row {row} tp {tp}: {got} vs {want}");
                            }
                        }
                    }
                }
            }
        }
        // 3 frames: grid_t 2, the last frame repeated in the final temporal slot.
        let v3 = preprocess_video(&refs[..3], 24.0, &[0, 1, 2], &cfg).unwrap();
        assert_eq!(v3.grid_thw, [2, 4, 4]);
        assert_eq!(v3.timestamps.len(), 2);
        for row in 16..32usize {
            for c in 0..3usize {
                for k in 0..256usize {
                    let a = v3.pixel_values[row * 1536 + (c * 2) * 256 + k];
                    let b = v3.pixel_values[row * 1536 + (c * 2 + 1) * 256 + k];
                    assert_eq!(a, b, "row {row} c {c} k {k}");
                }
            }
        }
        // The first group still holds two distinct frames.
        assert_ne!(v3.pixel_values[0], v3.pixel_values[256]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plan_video_per_group_cap() {
        let cfg = VisionPreprocessConfig::video();
        let big = png_of(image::RgbImage::new(4100, 3100));
        // 1 frame is enlarged to ~max_pixels: 272x360 = 97920 patches -> rejected before decode.
        let err = plan_video(&[&big], 24.0, &[0], &cfg).unwrap_err().to_string();
        assert!(
            err.contains("video temporal group of 97920 patches exceeds the per-group limit of 49152"),
            "{err}"
        );
        // Truncated bytes prove the cap fires before any pixel decode.
        let err = preprocess_video(&[&big[..big.len() / 2]], 24.0, &[0], &cfg);
        assert!(err.is_err());
        // 2 frames 4096x3072 -> [2,192,256] (49152 patches) accepted.
        let full = png_of(image::RgbImage::new(4096, 3072));
        let p = plan_video(&[&full, &full], 24.0, &[0, 1], &cfg).unwrap();
        assert_eq!(p.grid_thw, [1, 192, 256]);
        // 3 frames 4100x3100 -> 2 groups under the cap.
        let p = plan_video(&[&big, &big, &big], 24.0, &[0, 1, 2], &cfg).unwrap();
        assert_eq!(p.grid_thw[0], 2);
        assert!(p.grid_thw[1] * p.grid_thw[2] <= MAX_VIDEO_GROUP_PATCHES);
    }

    /// Env-gated HF oracle: for each input dir under `LAIATH_VIDEO_ORACLE_DIR`
    /// (`frames/*.png` + `meta.json`) write the engine outputs next to it; the
    /// compare step lives in the WP-VS1q1 driver (plan.md C-ORACLE).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_preprocess_matches_hf_oracle() {
        let Some(dir) = std::env::var_os("LAIATH_VIDEO_ORACLE_DIR") else {
            eprintln!("SKIP: LAIATH_VIDEO_ORACLE_DIR unset");
            return;
        };
        let cfg = VisionPreprocessConfig::video();
        let mut inputs: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
            .expect("read oracle dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("frames").is_dir() && p.join("meta.json").is_file())
            .collect();
        inputs.sort();
        assert!(!inputs.is_empty(), "no oracle inputs under the oracle dir");
        for input in inputs {
            let name = input.file_name().unwrap().to_string_lossy().to_string();
            let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(input.join("frames"))
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "png"))
                .collect();
            paths.sort();
            let bytes: Vec<Vec<u8>> = paths.iter().map(|p| std::fs::read(p).unwrap()).collect();
            let refs: Vec<&[u8]> = bytes.iter().map(|v| v.as_slice()).collect();
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(input.join("meta.json")).unwrap()).unwrap();
            let fps = meta["fps"].as_f64().expect("meta.fps");
            let idx: Vec<u32> = meta["frames_indices"]
                .as_array()
                .expect("meta.frames_indices")
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            if name == "big1" {
                let (w, h) = frame_header_size(refs[0]).unwrap();
                let (rh, rw) =
                    smart_resize_video(refs.len(), h, w, 2, 32, cfg.min_pixels, cfg.max_pixels).unwrap();
                let grid = [refs.len().div_ceil(2), (rh / 16) as usize, (rw / 16) as usize];
                std::fs::write(input.join("engine_grid.json"), serde_json::to_vec(&grid).unwrap()).unwrap();
                let rejected = plan_video(&refs, fps, &idx, &cfg)
                    .err()
                    .is_some_and(|e| e.to_string().contains("per-group limit"));
                std::fs::write(input.join("engine_rejected.json"), if rejected { "true" } else { "false" })
                    .unwrap();
                eprintln!("video oracle {name}: grid {grid:?} rejected {rejected}");
                continue;
            }
            let v = preprocess_video(&refs, fps, &idx, &cfg)
                .unwrap_or_else(|e| panic!("preprocess_video {name}: {e:#}"));
            let mut raw = Vec::with_capacity(v.pixel_values.len() * 4);
            for x in &v.pixel_values {
                raw.extend_from_slice(&x.to_le_bytes());
            }
            std::fs::write(input.join("engine_pixel_values.bin"), raw).unwrap();
            std::fs::write(input.join("engine_grid.json"), serde_json::to_vec(&v.grid_thw).unwrap()).unwrap();
            std::fs::write(
                input.join("engine_timestamps.json"),
                serde_json::to_vec(&v.timestamps).unwrap(),
            )
            .unwrap();
            eprintln!("video oracle {name}: grid {:?}", v.grid_thw);
        }
    }

    fn inkling2_norm(v: f32) -> f32 {
        (v / 255.0 - 0.5) / 0.5
    }

    /// WP3 U1: 120 (high) x 80 (wide) image -> grid [1,6,4], 24 rows of 1200,
    /// row 0 = HWC of the top-left 20x20 block, rows ordered (gh,gw,mh,mw).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_grid_rows_and_hwc_order() {
        let cfg = VisionPreprocessConfig::inkling2();
        let (w, h) = (80u32, 120u32);
        let rgba = image::RgbaImage::from_fn(w, h, |x, y| {
            image::Rgba([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8, 255])
        });
        let (px, grid) = preprocess_rgba8_inkling2(&rgba, &cfg).unwrap();
        assert_eq!(grid, [1, 6, 4]);
        assert_eq!(px.len(), 24 * 1200);
        // Row 0: top-left 20x20 block, HWC.
        for ph in 0..20usize {
            for pw in 0..20usize {
                let p = rgba.get_pixel(pw as u32, ph as u32).0;
                for c in 0..3 {
                    assert_eq!(px[(ph * 20 + pw) * 3 + c], inkling2_norm(p[c] as f32));
                }
            }
        }
        // (gh,gw,mh,mw) order: row index of (gh=1,gw=2,mh=1,mw=0) in a 3x2-tile grid
        // (rows=3 tiles high, cols=2 tiles wide): ((1*2+... uses cols=2).
        let (gh, gw, mh, mw) = (1usize, 1usize, 1usize, 0usize);
        let row = ((gh * 2 + gw) * 2 + mh) * 2 + mw;
        let (y0, x0) = (gh * 40 + mh * 20, gw * 40 + mw * 20);
        let p = rgba.get_pixel(x0 as u32 + 3, y0 as u32 + 5).0;
        for c in 0..3 {
            assert_eq!(px[row * 1200 + (5 * 20 + 3) * 3 + c], inkling2_norm(p[c] as f32));
        }
    }

    /// WP3 U1: no resize; a 100x60 (high x wide) image pads bottom/right to
    /// 120x80 with fill -1.0 (0-255 scale) before normalize.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_pads_bottom_right_without_resize() {
        let cfg = VisionPreprocessConfig::inkling2();
        let rgba = image::RgbaImage::from_pixel(60, 100, image::Rgba([255, 255, 255, 255]));
        let (px, grid) = preprocess_rgba8_inkling2(&rgba, &cfg).unwrap();
        assert_eq!(grid, [1, 6, 4]);
        let pad = (-1.0f32 / 255.0 - 0.5) / 0.5;
        // Tile (gh=0, gw=1): x 40..80, valid x < 60. Row (gh0,gw1,mh0,mw1): x 60..80 all pad.
        let row = ((0 * 2 + 1) * 2 + 0) * 2 + 1;
        assert_eq!(px[row * 1200], pad);
        // Row (gh0,gw1,mh0,mw0): x 40..60 valid white = 1.0.
        let row = ((0 * 2 + 1) * 2 + 0) * 2;
        assert_eq!(px[row * 1200], 1.0);
        // Bottom: tile gh=2 (y 80..120), valid y < 100: mh=1 (y 100..120) pad.
        let row = ((2 * 2 + 0) * 2 + 1) * 2;
        assert_eq!(px[row * 1200], pad);
        let row = ((2 * 2 + 0) * 2) * 2;
        assert_eq!(px[row * 1200], 1.0);
    }

    /// WP3 U1: an alpha-0 pixel composites onto the 8-px checkerboard
    /// (204 on even cells, 153 on odd).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_rgba_alpha_zero_uses_checkerboard() {
        let cfg = VisionPreprocessConfig::inkling2();
        let rgba = image::RgbaImage::from_pixel(40, 40, image::Rgba([10, 20, 30, 0]));
        let (px, _) = preprocess_rgba8_inkling2(&rgba, &cfg).unwrap();
        // (x=0,y=0) cell 0 -> 204; (x=8,y=0) cell 1 -> 153.
        assert_eq!(px[0], inkling2_norm(204.0));
        assert_eq!(px[8 * 3], inkling2_norm(153.0));
        // Opaque RGB is unchanged by the composite.
        let (v, _) = preprocess_rgba8_inkling2(
            &image::RgbaImage::from_pixel(40, 40, image::Rgba([10, 20, 30, 255])),
            &cfg,
        )
        .unwrap();
        assert_eq!(v[0], inkling2_norm(10.0));
        assert_eq!(v[2], inkling2_norm(30.0));
    }
}
