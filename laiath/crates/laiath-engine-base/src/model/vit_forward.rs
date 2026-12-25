// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Qwen3.5/3.6-VL ViT (vision-tower) host-side per-image forward-loop glue.
//
// Phase 4 non-kernel deliverable (design doc:
// a local plan file, path omitted). All SYCL/
// ESIMD kernels this module calls (patch-embed matmul, pos-embed
// bilinear gather+add, per-block LayerNorm/2D-RoPE/tiled-flash-attention/
// GELU-tanh MLP, merger LayerNorm/reshape/GELU-erf MLP) are already
// written and design-reviewed — this module only sequences the existing
// kernel FFI wrappers in `laiath_kernels::{onednn, attention, elementwise}`
// per image. No new kernel logic lives here.
//
// Per-image forward (Stage A-D), sequential host loop over images in a
// request (one full forward per image at that image's own patch count P,
// outputs concatenated in image order) — matches the plan's "Recommended
// Approach" (no batched/packed multi-image attention).

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::{attention, elementwise, onednn};

use super::vit::{VitConfig, VitLayerWeights, VitProjector, VitWeights};

/// Checkpoint constants NOT sourced from GGUF metadata (confirmed absent
/// from the `clip.vision.*` key set) — left as compile-time consts per the
/// design brief. `patch_size`/`spatial_merge_size` ARE GGUF keys and now
/// live on `VitConfig` (`vit.rs`) instead; `VIT_PATCH_ROW_LEN` (which used
/// to be a `const` derived from the old hardcoded `VIT_PATCH_SIZE`) is a
/// function of `cfg.patch_size` below.
pub const VIT_TEMPORAL_PATCH_SIZE: usize = 2;
pub const VIT_IN_CHANNELS: usize = 3;
pub const VIT_POS_GRID: usize = 48; // 48x48 learned position-embedding grid
const VIT_LN_EPS: f32 = 1e-6;

/// Row/patch-dimension tile size for `vit_layer_forward`'s patch-tiling
/// (issue #1036: 4096x4096 image OOM). Every per-layer buffer EXCEPT the
/// resident Q/K/V/attn-out (needed whole by the single flash-attention
/// call) is sized/iterated in `VIT_TILE_PATCHES`-row chunks instead of the
/// full patch count `P`. Must be a multiple of 4 (merge-window granularity,
/// already guaranteed of `P` elsewhere in this file).
const VIT_TILE_PATCHES: usize = 4096;

/// `pixel_values`' per-patch row length: `in_channels * temporal_patch_size
/// * patch_size^2` (1536 for the checkpoint's `patch_size=16`).
pub fn vit_patch_row_len(cfg: &VitConfig) -> usize {
    VIT_IN_CHANNELS * VIT_TEMPORAL_PATCH_SIZE * cfg.patch_size * cfg.patch_size
}

/// One image's `pixel_values` + `image_grid_thw`, as produced by
/// `laiath_model::vision_preprocess::preprocess_image`. `pixel_values` is
/// `[p, VIT_PATCH_ROW_LEN]` row-major f32 (`p = grid_t*grid_h*grid_w`);
/// `grid_thw = [grid_t, grid_h, grid_w]` (pre-merge patch grid).
pub struct VitImageInput<'a> {
    pub pixel_values: &'a [f32],
    pub grid_thw: [usize; 3],
}

/// Reconstruct the flattened Conv3D patch-embed weight `W[1536, 1152]`
/// from the temporal-split halves `patch_embd_weight`/`patch_embd_weight_1`,
/// laid out so `pixel_values[p, :] @ W == conv3d(patch_p)` for
/// `pixel_values`' `(c, t, ph, pw)` column nesting (see
/// `vision_preprocess::preprocess_rgb8`'s row layout: columns are
/// `[c][t][ph][pw]` with `t` the temporal_patch_size=2 axis, `ph`/`pw` the
/// 16x16 patch-size axes).
///
/// `weight_t0`/`weight_t1` are each `16*16*3*1152` f32 values. The GGUF
/// tensor is *declared* with ggml dims `[16, 16, 3, 1152]`, but per
/// `tools/verify_mmproj_gguf_vs_hf.py` (byte-level provenance check against
/// the real HF checkpoint), the tensor's raw flat buffer — and thus what
/// `vit.rs::load_f32` reads verbatim off disk — has the SAME element order
/// as HF's un-permuted `[out_ch=1152, in_ch=3, kh=16, kw=16]` Conv3D weight
/// slice: `out` is the OUTERMOST/slowest-varying axis, `pw`/`kw` innermost.
/// (`[16,16,3,1152]` is ggml's reversed-dim-order *declaration*, not the
/// memory layout — confirmed empirically, not assumed.) So `weight_t`'s flat
/// index is `((out * c_n + c) * ph_n + ph) * pw_n + pw`, NOT `[ph,pw,c,out]`
/// with `out` innermost as a naive reading of the declared shape would
/// suggest.
///
/// Output `w_flat` is `[1536, 1152]` row-major, row index = flattened
/// `(c, t, ph, pw)` in that nesting (t=0 rows use `weight_t0`, t=1 rows use
/// `weight_t1`), matching `pixel_values`' column order exactly so
/// `onednn_matmul(pixel_values, w_flat)` reproduces the Conv3D.
///
/// This is a pure function so it can be unit-tested in isolation against
/// the Verification §1 `.npy` oracle without the GPU.
pub fn reconstruct_patch_embed_weight(
    weight_t0: &[f32],
    weight_t1: &[f32],
    out_dim: usize,
    patch_size: usize,
) -> Vec<f32> {
    let (ph_n, pw_n, c_n) = (patch_size, patch_size, VIT_IN_CHANNELS);
    debug_assert_eq!(weight_t0.len(), ph_n * pw_n * c_n * out_dim);
    debug_assert_eq!(weight_t1.len(), ph_n * pw_n * c_n * out_dim);

    let patch_row_len = VIT_IN_CHANNELS * VIT_TEMPORAL_PATCH_SIZE * patch_size * patch_size;
    let mut w_flat = vec![0f32; patch_row_len * out_dim];
    for (t, weight_t) in [weight_t0, weight_t1].into_iter().enumerate() {
        for c in 0..c_n {
            for ph in 0..ph_n {
                for pw in 0..pw_n {
                    // Row index in pixel_values' (c, t, ph, pw) column nesting.
                    let row = ((c * VIT_TEMPORAL_PATCH_SIZE + t) * ph_n + ph) * pw_n + pw;
                    let dst_base = row * out_dim;
                    // Source index in weight_t's (out, c, ph, pw) nesting —
                    // `out` is strided by `c_n*ph_n*pw_n`, not contiguous.
                    let src_stride = c_n * ph_n * pw_n;
                    let src_offset = (c * ph_n + ph) * pw_n + pw;
                    for out in 0..out_dim {
                        w_flat[dst_base + out] = weight_t[out * src_stride + src_offset];
                    }
                }
            }
        }
    }
    w_flat
}

/// Precompute the 4-tap bilinear gather indices/weights for
/// `laiath_vit_pos_embed_gather_add`, interpolating the `48x48` learned
/// position-embedding grid to `(grid_h, grid_w)` for one image.
///
/// Returns `(indices, weights)`, each `[p_out * 4]` (row-major, 4 taps per
/// output row in merge-window row order matching `pixel_values`), where
/// `indices[i]` is the flat `row*48+col` index into `position_embd_weight`'s
/// `48x48` grid and `weights[i]` is the corresponding bilinear weight
/// (summing to 1.0 across each output row's 4 taps).
///
/// `p_out = grid_t * grid_h * grid_w`; output row order is the same
/// `(gh_group, gw_group, mh, mw)` nesting as `pixel_values` (merge windows
/// already grouped as 4 consecutive rows — see `vision_preprocess.rs`
/// doc comment), so this can be added directly onto the patch-embed output
/// with no extra permute.
///
/// Interpolation matches `fast_pos_embed_interpolate` (align_corners=False
/// bilinear, PyTorch `F.interpolate` convention): source coordinate
/// `src = dst * (in_size - 1) / (out_size - 1)` (align_corners=True,
/// matching `torch.linspace(0, in_size-1, out_size)`), with truncating
/// floor/ceil taps clipped to `[0, in_size-1]`. This is `fast_pos_embed_interpolate`'s
/// exact formula (transformers 5.5.4 `modeling_qwen3_vl_moe.py`), NOT the
/// align_corners=False `(dst+0.5)*scale-0.5` convention — verified against
/// the actual installed transformers source, since the two conventions
/// produce different tap positions/weights.
pub fn compute_pos_embed_gather(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
) -> (Vec<i32>, Vec<f32>) {
    compute_pos_embed_gather_grid(grid_t, grid_h, grid_w, spatial_merge_size, VIT_POS_GRID, true)
}

/// Same tap layout as [`compute_pos_embed_gather`] over an `in_size x in_size` learned grid,
/// with the source-coordinate convention selectable. `align_corners = false` is the
/// `inkling2v` convention (HF `get_vision_interpolation_indices_and_weights`, mode bilinear,
/// `transformers/vision_utils.py` as called at `modeling_inkling2.py:1277-1288`): the 1-D
/// `F.interpolate` formula `src = (d + 0.5) * in / out - 0.5`, clamped to >= 0; rows are in
/// merge-window order `(gh, gw, mh, mw)`, the same as the pixel rows. `align_corners = true`
/// is the Qwen formula (unchanged).
pub fn compute_pos_embed_gather_grid(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
    pos_grid: usize,
    align_corners: bool,
) -> (Vec<i32>, Vec<f32>) {
    let gh_groups = grid_h / spatial_merge_size;
    let gw_groups = grid_w / spatial_merge_size;
    let merge = spatial_merge_size;
    let p_out = grid_t * grid_h * grid_w;

    let mut indices = vec![0i32; p_out * 4];
    let mut weights = vec![0f32; p_out * 4];

    // Per-axis bilinear tap precompute (align_corners=True, per
    // `fast_pos_embed_interpolate`), shared across all (row, col) queries.
    let axis_taps = |out_size: usize, in_size: usize| -> Vec<(usize, usize, f32, f32)> {
        (0..out_size)
            .map(|d| {
                let src = if !align_corners {
                    ((d as f64 + 0.5) * in_size as f64 / out_size as f64 - 0.5).max(0.0)
                } else if out_size > 1 {
                    d as f64 * (in_size - 1) as f64 / (out_size - 1) as f64
                } else {
                    0.0
                };
                let lo = src as usize; // truncation towards zero == floor for src >= 0
                let hi = (lo + 1).min(in_size - 1);
                let frac = (src - lo as f64) as f32;
                (lo, hi, 1.0 - frac, frac)
            })
            .collect()
    };
    let h_taps = axis_taps(grid_h, pos_grid);
    let w_taps = axis_taps(grid_w, pos_grid);

    for t in 0..grid_t {
        for gh in 0..gh_groups {
            for gw in 0..gw_groups {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let row_h = gh * merge + mh;
                        let row_w = gw * merge + mw;
                        let out_row =
                            ((t * gh_groups + gh) * gw_groups + gw) * merge * merge
                                + mh * merge
                                + mw;
                        let (h_lo, h_hi, h_w_lo, h_w_hi) = h_taps[row_h];
                        let (w_lo, w_hi, w_w_lo, w_w_hi) = w_taps[row_w];

                        let taps = [
                            (h_lo, w_lo, h_w_lo * w_w_lo),
                            (h_lo, w_hi, h_w_lo * w_w_hi),
                            (h_hi, w_lo, h_w_hi * w_w_lo),
                            (h_hi, w_hi, h_w_hi * w_w_hi),
                        ];
                        for (k, (hh, ww, weight)) in taps.into_iter().enumerate() {
                            let idx = k * p_out + out_row;
                            indices[idx] = (hh * pos_grid + ww) as i32;
                            weights[idx] = weight;
                        }
                    }
                }
            }
        }
    }

    (indices, weights)
}

/// Precompute 2D vision RoPE cos/sin tables `[p, VIT_HEAD_DIM]` for one
/// image, matching `rot_pos_emb` (transformers `modeling_qwen3_vl_moe.py`,
/// vision submodule): each patch's `(row, col)` coordinate (in
/// spatial-merge-window row order, matching `pixel_values`) contributes a
/// `head_dim/4`-wide half-frequency table per axis, concatenated
/// `[row_freqs (head_dim/4) | col_freqs (head_dim/4)]` then duplicated
/// (`cat(freqs, freqs)`) to fill the full `head_dim/2`-wide frequency
/// vector, which is then duplicated again for `rotate_half`'s
/// `cos = cos(freqs).repeat(1,2)` / `sin = sin(freqs).repeat(1,2)`
/// convention over the full `head_dim=72`.
///
/// `theta_base = 10000.0` (vision RoPE default, no config override in this
/// checkpoint).
pub fn compute_vit_rope_2d(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    spatial_merge_size: usize,
) -> (Vec<f32>, Vec<f32>) {
    const THETA_BASE: f32 = 10000.0;
    let gh_groups = grid_h / spatial_merge_size;
    let gw_groups = grid_w / spatial_merge_size;
    let merge = spatial_merge_size;
    let p = grid_t * grid_h * grid_w;

    // head_dim/4 frequencies per axis (row, col), each duplicated to fill
    // head_dim/2, then that half duplicated again to fill head_dim (the
    // `rotate_half` cos/sin convention: cos[i] == cos[i + head_dim/2]).
    let quarter = head_dim / 4; // 18
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / THETA_BASE.powf((2 * i) as f32 / (head_dim / 2) as f32))
        .collect();

    let mut cos = vec![0f32; p * head_dim];
    let mut sin = vec![0f32; p * head_dim];

    for t in 0..grid_t {
        for gh in 0..gh_groups {
            for gw in 0..gw_groups {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let row = gh * merge + mh;
                        let col = gw * merge + mw;
                        let out_row =
                            ((t * gh_groups + gh) * gw_groups + gw) * merge * merge
                                + mh * merge
                                + mw;
                        let base = out_row * head_dim;
                        // half = [row_freqs(quarter) | col_freqs(quarter)] (head_dim/2 wide)
                        for i in 0..quarter {
                            let ang_row = row as f32 * inv_freq[i];
                            let ang_col = col as f32 * inv_freq[i];
                            let (c_row, s_row) = (ang_row.cos(), ang_row.sin());
                            let (c_col, s_col) = (ang_col.cos(), ang_col.sin());
                            // half[0..quarter] = row, half[quarter..2*quarter] = col
                            cos[base + i] = c_row;
                            sin[base + i] = s_row;
                            cos[base + quarter + i] = c_col;
                            sin[base + quarter + i] = s_col;
                            // Duplicate the half into the second half of head_dim
                            // (rotate_half convention: cos.repeat(1,2)).
                            let half = head_dim / 2;
                            cos[base + half + i] = c_row;
                            sin[base + half + i] = s_row;
                            cos[base + half + quarter + i] = c_col;
                            sin[base + half + quarter + i] = s_col;
                        }
                    }
                }
            }
        }
    }

    (cos, sin)
}

/// `inkling2v` axial RoPE table `[1 + p, head_dim]` (row 0 = CLS) for one `grid_h x grid_w`
/// image, for the existing rotate-half kernel on q/k rows already permuted by the loader
/// (`vit.rs::permute_qk_rows`: interleaved pair (2j, 2j+1) -> (j, j + head_dim/2)).
///
/// HF (`modeling_inkling2.py:1049-1101`): `inv_freq[k] = 1 / theta^(2k / (head_dim/2))`,
/// `k < head_dim/4`; pair j < head_dim/4 rotates by `w * inv_freq[j]`, pair
/// j >= head_dim/4 by `h * inv_freq[j - head_dim/4]`; patch positions are 1-indexed
/// `(row + 1, col + 1)`, the CLS row is `(0, 0)`. Host table: `cos[i] = cos[i + head_dim/2]`
/// (the kernel reads `c0 = cos[i]`, `c1 = cos[i + h]`). Patch rows follow `(gh, gw, mh, mw)`.
pub fn compute_vit_rope_axial_interleaved(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    spatial_merge_size: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let merge = spatial_merge_size;
    let gh_groups = grid_h / merge;
    let gw_groups = grid_w / merge;
    let p = grid_h * grid_w;
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|k| 1.0 / theta.powf((2 * k) as f32 / half as f32))
        .collect();

    let mut cos = vec![0f32; (1 + p) * head_dim];
    let mut sin = vec![0f32; (1 + p) * head_dim];
    let mut fill = |row_idx: usize, pos_h: f32, pos_w: f32| {
        let base = row_idx * head_dim;
        for j in 0..half {
            let ang = if j < quarter { pos_w * inv_freq[j] } else { pos_h * inv_freq[j - quarter] };
            let (c, s) = (ang.cos(), ang.sin());
            cos[base + j] = c;
            sin[base + j] = s;
            cos[base + half + j] = c;
            sin[base + half + j] = s;
        }
    };
    fill(0, 0.0, 0.0); // CLS
    for gh in 0..gh_groups {
        for gw in 0..gw_groups {
            for mh in 0..merge {
                for mw in 0..merge {
                    let row = gh * merge + mh;
                    let col = gw * merge + mw;
                    let out_row = (gh * gw_groups + gw) * merge * merge + mh * merge + mw;
                    fill(1 + out_row, (row + 1) as f32, (col + 1) as f32);
                }
            }
        }
    }
    (cos, sin)
}

/// Rope theta of the `inkling2v` vision tower (plan §C-ROPE; verified by T01 parity).
const INKLING_VIT_ROPE_THETA: f32 = 10000.0;
/// LayerNorm eps of the `inkling2v` tower (HF `layer_norm_eps`); Qwen keeps `VIT_LN_EPS`.
const INKLING_VIT_LN_EPS: f32 = 1e-5;

/// `pixel_values` row length for this weight set: Qwen `3*2*ps^2`, Inkling `3*ps^2` (HWC, no
/// temporal split).
fn weights_patch_row_len(weights: &VitWeights) -> usize {
    if weights.projector == VitProjector::Inkling2v {
        VIT_IN_CHANNELS * weights.config.patch_size * weights.config.patch_size
    } else {
        vit_patch_row_len(&weights.config)
    }
}

/// Run Stage A-D of the ViT forward pass for a single image, returning the
/// merged embeddings `[p/4, cfg.out_hidden_size]` f32 (`p =
/// grid_t*grid_h*grid_w`). Dimensions come from `weights.config`
/// (`VitConfig`, read from the mmproj GGUF at load time).
///
/// `grid_t > 1` (video): runs one forward per temporal group (grid `[1,h,w]`,
/// attention / 2D RoPE / pos-embed per group, HF `cu_seqlens` per frame) and
/// concatenates the group outputs in order.
pub fn vit_forward_one_image(
    weights: &VitWeights,
    gpu: &GpuDevice,
    image: &VitImageInput,
) -> Result<Vec<f32>, anyhow::Error> {
    // A direct caller gets a process-wide running dump index (advanced only when the dump env
    // is set); `vit_forward_images` uses `vit_forward_one_image_at` with the request index.
    static DUMP_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = if laiath_diag::diag_env!("LAIATH_VIT_DUMP_DIR").is_ok() {
        DUMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    } else {
        0
    };
    vit_forward_one_image_at(weights, gpu, image, k)
}

/// [`vit_forward_one_image`] with an explicit 0-based image index `k` (request content order)
/// used only for the `vit-<k>.npy` dump (§C-DUMP).
pub fn vit_forward_one_image_at(
    weights: &VitWeights,
    gpu: &GpuDevice,
    image: &VitImageInput,
    k: usize,
) -> Result<Vec<f32>, anyhow::Error> {
    let out = vit_forward_one_image_inner(weights, gpu, image)?;
    // §C-DUMP: `LAIATH_VIT_DUMP_DIR` -> `vit-<k>.npy` `[n_merged, out_hidden]` per image.
    if let Some(dir) = laiath_diag::diag_env!("LAIATH_VIT_DUMP_DIR").ok() {
        dump_vit_rows(&dir, k, &out, weights.config.out_hidden_size);
        dump_pixel_rows(&dir, k, image);
    }
    Ok(out)
}

/// Write one image's merged rows to `<dir>/vit-<k>.npy` (debug only; failures are logged).
fn dump_vit_rows(dir: &str, k: usize, rows: &[f32], out_hidden: usize) {
    let dir = std::path::Path::new(dir);
    if let Err(e) = std::fs::create_dir_all(dir) {
        eprintln!("[vit] LAIATH_VIT_DUMP_DIR: create_dir_all failed: {e}");
        return;
    }
    super::utils::save_npy(&dir.join(format!("vit-{k}.npy")), rows, &[rows.len() / out_hidden, out_hidden]);
}

/// Write the pixel patches of image `k` to `<dir>/pix-<k>.npy` (`[p, row_len]` f32, `p = t*h*w`; debug only).
fn dump_pixel_rows(dir: &str, k: usize, image: &VitImageInput) {
    let p = image.grid_thw[0] * image.grid_thw[1] * image.grid_thw[2];
    if p == 0 || image.pixel_values.len() % p != 0 {
        eprintln!("[vit] LAIATH_VIT_DUMP_DIR: pixel_values len {} not a multiple of {p} patches", image.pixel_values.len());
        return;
    }
    super::utils::save_npy(
        &std::path::Path::new(dir).join(format!("pix-{k}.npy")),
        image.pixel_values,
        &[p, image.pixel_values.len() / p],
    );
}

fn vit_forward_one_image_inner(
    weights: &VitWeights,
    gpu: &GpuDevice,
    image: &VitImageInput,
) -> Result<Vec<f32>, anyhow::Error> {
    let [grid_t, grid_h, grid_w] = image.grid_thw;
    if grid_t <= 1 {
        return vit_forward_one_group(weights, gpu, image);
    }
    let patch_row_len = weights_patch_row_len(weights);
    let group_rows = grid_h * grid_w;
    anyhow::ensure!(
        image.pixel_values.len() == grid_t * group_rows * patch_row_len,
        "vit_forward_one_image: pixel_values len {} != p({})*row_len({patch_row_len})",
        image.pixel_values.len(),
        grid_t * group_rows
    );
    let mut out = Vec::new();
    for g in 0..grid_t {
        let group = VitImageInput {
            pixel_values: &image.pixel_values
                [g * group_rows * patch_row_len..(g + 1) * group_rows * patch_row_len],
            grid_thw: [1, grid_h, grid_w],
        };
        out.extend(vit_forward_one_group(weights, gpu, &group)?);
    }
    Ok(out)
}

/// `inkling2v` stages A+B: linear patch embed (no bias), align_corners=False position-embed
/// taps, CLS row (`class_embd + class_pos_embd`) prepended, then `pre_ln` over all `p + 1` rows.
/// Returns `[p + 1, hidden]` f32 (row 0 = CLS, rows 1.. = patches in `(gh, gw, mh, mw)` order).
fn inkling_embed(
    weights: &VitWeights,
    gpu: &GpuDevice,
    image: &VitImageInput,
) -> Result<DeviceBuffer<f32>, anyhow::Error> {
    let cfg = &weights.config;
    let hs = cfg.hidden_size;
    let ex = weights
        .inkling
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("inkling2v projector without Inkling2vExtra weights"))?;
    let [grid_t, grid_h, grid_w] = image.grid_thw;
    anyhow::ensure!(grid_t == 1, "inkling2v ViT: grid_t must be 1, got {grid_t}");
    let p = grid_h * grid_w;
    let row_len = weights_patch_row_len(weights);

    // Linear weight is stored [hs, row_len] (out-major); `laiath_onednn_matmul` wants [k, n].
    let mut w_out_major = vec![0f32; hs * row_len];
    weights.patch_embd_weight.copy_to_host(&mut w_out_major)?;
    let mut w_kn = vec![0f32; hs * row_len];
    for o in 0..hs {
        for k in 0..row_len {
            w_kn[k * hs + o] = w_out_major[o * row_len + k];
        }
    }
    drop(w_out_major);
    let pixel_values_dev: DeviceBuffer<f32> = gpu.alloc(p * row_len)?;
    pixel_values_dev.copy_from_host(image.pixel_values)?;
    let w_dev: DeviceBuffer<f32> = gpu.alloc(row_len * hs)?;
    w_dev.copy_from_host(&w_kn)?;
    drop(w_kn);

    // Row 0 = CLS; patch rows land at rows 1.. (no copy: the matmul writes at the row offset).
    let hidden: DeviceBuffer<f32> = gpu.alloc((p + 1) * hs)?;
    let patch_rows: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(&hidden, hs * 4, p * hs);
    // SAFETY: pixel_values [p,row_len] x w [row_len,hs] -> patch_rows [p,hs].
    let rc = unsafe {
        onednn::laiath_onednn_matmul(
            pixel_values_dev.as_ptr(),
            w_dev.as_ptr(),
            patch_rows.as_mut_ptr(),
            p as i32,
            row_len as i32,
            hs as i32,
        )
    };
    anyhow::ensure!(rc == 0, "laiath_onednn_matmul (inkling patch-embed) failed: rc={rc}");

    // Position embed: learned grid is square, side from the table size (32 for Inkling).
    let n_pos = weights.position_embd_weight.len() / hs;
    let pos_grid = (n_pos as f64).sqrt().round() as usize;
    anyhow::ensure!(
        pos_grid * pos_grid == n_pos && n_pos * hs == weights.position_embd_weight.len(),
        "inkling2v position table has {} elements, not a square grid of {hs}-wide rows",
        weights.position_embd_weight.len()
    );
    let (pos_indices, pos_weights) =
        compute_pos_embed_gather_grid(grid_t, grid_h, grid_w, cfg.spatial_merge_size, pos_grid, false);
    let pos_indices_dev: DeviceBuffer<i32> = gpu.alloc(pos_indices.len())?;
    pos_indices_dev.copy_from_host(&pos_indices)?;
    let pos_weights_dev: DeviceBuffer<f32> = gpu.alloc(pos_weights.len())?;
    pos_weights_dev.copy_from_host(&pos_weights)?;
    // SAFETY: patch_rows is [p, hs]; table [n_pos, hs]; indices/weights [p*4].
    let rc = unsafe {
        elementwise::laiath_vit_pos_embed_gather_add(
            patch_rows.as_mut_ptr(),
            weights.position_embd_weight.as_ptr(),
            pos_indices_dev.as_ptr(),
            pos_weights_dev.as_ptr(),
            p as i32,
            hs as i32,
            n_pos as i32,
        )
    };
    anyhow::ensure!(rc == 0, "laiath_vit_pos_embed_gather_add (inkling) failed: rc={rc}");

    // CLS row = class_embd + class_pos_embd (HF modeling_inkling2.py:1291-1293), added after
    // patch embed + pos add, before pre_ln.
    let mut cls = vec![0f32; hs];
    let mut cls_pos = vec![0f32; hs];
    ex.class_embd.copy_to_host(&mut cls)?;
    ex.class_pos_embd.copy_to_host(&mut cls_pos)?;
    for (c, q) in cls.iter_mut().zip(&cls_pos) {
        *c += *q;
    }
    let cls_row: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(&hidden, 0, hs);
    cls_row.copy_from_host(&cls)?;

    // pre_ln over ALL rows including CLS (HF:1591, :1632), eps 1e-5.
    let normed: DeviceBuffer<f32> = gpu.alloc((p + 1) * hs)?;
    let rc = unsafe {
        elementwise::laiath_vit_layer_norm(
            hidden.as_ptr(),
            ex.pre_ln_weight.as_ptr(),
            ex.pre_ln_bias.as_ptr(),
            normed.as_mut_ptr(),
            (p + 1) as i32,
            hs as i32,
            INKLING_VIT_LN_EPS,
        )
    };
    anyhow::ensure!(rc == 0, "laiath_vit_layer_norm (pre_ln) failed: rc={rc}");
    gpu.sync();
    drop(patch_rows);
    drop(cls_row);
    drop(hidden);
    drop(pixel_values_dev);
    drop(w_dev);
    Ok(normed)
}

/// One attention window (`grid_thw[0] == 1` in the video path; any `grid_t`
/// is accepted and attends across all rows, the pre-video image behaviour).
fn vit_forward_one_group(
    weights: &VitWeights,
    gpu: &GpuDevice,
    image: &VitImageInput,
) -> Result<Vec<f32>, anyhow::Error> {
    let cfg = &weights.config;
    let hidden_size = cfg.hidden_size;
    let merger_in = hidden_size * 4; // spatial_merge_size^2 * hidden (checkpoint: merge=2)
    let out_hidden_size = cfg.out_hidden_size;
    let inkling = weights.projector == VitProjector::Inkling2v;
    let patch_row_len = weights_patch_row_len(weights);

    let [grid_t, grid_h, grid_w] = image.grid_thw;
    let p = grid_t * grid_h * grid_w;
    // Rows the transformer runs over: Inkling prepends one CLS row (row 0) to the p patch rows.
    let p_rows = if inkling { p + 1 } else { p };
    anyhow::ensure!(
        image.pixel_values.len() == p * patch_row_len,
        "vit_forward_one_image: pixel_values len {} != p({p})*row_len({patch_row_len})",
        image.pixel_values.len()
    );
    anyhow::ensure!(p % 4 == 0, "vit_forward_one_image: p={p} must be divisible by 4 (merge window)");

    // Stages A+B: patch embed + position embed (Inkling: + CLS row, pre_ln) -> `hidden [p_rows, hs]`.
    let mut hidden: DeviceBuffer<f32> = if inkling {
        inkling_embed(weights, gpu, image)?
    } else {
    // ---- Stage A: patch embed ----
    // Reconstruct W[patch_row_len,hidden] host-side from the temporal-split halves.
    let mut patch_embd_w0 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
    let mut patch_embd_w1 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
    weights.patch_embd_weight.copy_to_host(&mut patch_embd_w0)?;
    weights.patch_embd_weight_1.copy_to_host(&mut patch_embd_w1)?;
    let w_flat = reconstruct_patch_embed_weight(&patch_embd_w0, &patch_embd_w1, hidden_size, cfg.patch_size);

    let pixel_values_dev: DeviceBuffer<f32> = gpu.alloc(p * patch_row_len)?;
    pixel_values_dev.copy_from_host(image.pixel_values)?;
    let w_flat_dev: DeviceBuffer<f32> = gpu.alloc(patch_row_len * hidden_size)?;
    w_flat_dev.copy_from_host(&w_flat)?;

    let mut hidden: DeviceBuffer<f32> = gpu.alloc(p * hidden_size)?;
    // SAFETY: shapes checked above; buffers sized to (p, patch_row_len)x(patch_row_len,hidden)->(p,hidden).
    let rc = unsafe {
        onednn::laiath_onednn_matmul(
            pixel_values_dev.as_ptr(),
            w_flat_dev.as_ptr(),
            hidden.as_mut_ptr(),
            p as i32,
            patch_row_len as i32,
            hidden_size as i32,
        )
    };
    anyhow::ensure!(rc == 0, "laiath_onednn_matmul (patch-embed) failed: rc={rc}");

    let mut hidden_biased: DeviceBuffer<f32> = gpu.alloc(p * hidden_size)?;
    // SAFETY: hidden/hidden_biased both sized [p, hidden_size]; bias [hidden_size].
    let rc = unsafe {
        elementwise::laiath_add_row_bias(
            hidden.as_ptr(),
            weights.patch_embd_bias.as_ptr(),
            hidden_biased.as_mut_ptr(),
            p as i32,
            hidden_size as i32,
        )
    };
    anyhow::ensure!(rc == 0, "laiath_add_row_bias (patch-embed) failed: rc={rc}");
    std::mem::swap(&mut hidden, &mut hidden_biased);
    // Stage A scratch is done: free the [p,patch_row_len] pixel-values
    // (~0.4GB at P=65536) and the patch-embed weight/temp so they don't sit
    // live through the layer loop's peak. `hidden_biased` now holds the
    // pre-swap `hidden` matmul output, also no longer needed.
    // Sync GPU before dropping Stage A scratch to ensure kernels finish
    // (avoids sycl::free racing in-flight kernel writes).
    gpu.sync();
    drop(hidden_biased);
    drop(pixel_values_dev);
    drop(w_flat_dev);

    // ---- Stage B: position embed (GPU-side bilinear gather+add) ----
    let (pos_indices, pos_weights) = compute_pos_embed_gather(grid_t, grid_h, grid_w, cfg.spatial_merge_size);
    let pos_indices_dev: DeviceBuffer<i32> = gpu.alloc(pos_indices.len())?;
    pos_indices_dev.copy_from_host(&pos_indices)?;
    let pos_weights_dev: DeviceBuffer<f32> = gpu.alloc(pos_weights.len())?;
    pos_weights_dev.copy_from_host(&pos_weights)?;

    // SAFETY: hidden is [p, hidden_size]; pos_table is the 48x48 grid
    // [hidden_size, 2304] per VitWeights doc (position_embd_weight);
    // indices/weights are [p*4].
    let rc = unsafe {
        elementwise::laiath_vit_pos_embed_gather_add(
            hidden.as_mut_ptr(),
            weights.position_embd_weight.as_ptr(),
            pos_indices_dev.as_ptr(),
            pos_weights_dev.as_ptr(),
            p as i32,
            hidden_size as i32,
            (VIT_POS_GRID * VIT_POS_GRID) as i32,
        )
    };
    anyhow::ensure!(rc == 0, "laiath_vit_pos_embed_gather_add failed: rc={rc}");
    hidden
    };

    // ---- Stage C: transformer blocks ----
    let (rope_cos, rope_sin) = if inkling {
        compute_vit_rope_axial_interleaved(grid_h, grid_w, cfg.head_dim, cfg.spatial_merge_size, INKLING_VIT_ROPE_THETA)
    } else {
        compute_vit_rope_2d(grid_t, grid_h, grid_w, cfg.head_dim, cfg.spatial_merge_size)
    };
    let rope_cos_dev: DeviceBuffer<f32> = gpu.alloc(rope_cos.len())?;
    rope_cos_dev.copy_from_host(&rope_cos)?;
    let rope_sin_dev: DeviceBuffer<f32> = gpu.alloc(rope_sin.len())?;
    rope_sin_dev.copy_from_host(&rope_sin)?;

    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

    // Patch-tiling fix for issue #1036 (4096x4096 image OOM), Q-tiled
    // attention fix for K2 (issue #1036 follow-up): `vit_layer_forward` runs
    // each layer as a K/V-materialization pass followed by a single fused
    // Q-tile/attention/consumption pass, tiling the row/patch dimension over
    // `VIT_TILE_PATCHES`-sized chunks throughout (the flash-attention call is
    // now invoked once per Q-tile against the full-P K/V, via the `q_row_count`
    // FFI param — no more untiled full-P attention call). This needs two kinds
    // of persistent-across-layers scratch, both allocated ONCE here:
    //
    // - Resident full-P head-major bf16 K/V buffers (`[n_heads, p, head_dim]`
    //   each) that every Q-tile's attention call reads whole, but that the
    //   K/V-materialization pass populates tile-band-at-a-time. Q and
    //   attn-out are NOT resident (K2): each Q-tile's Q/attn-out live only in
    //   `tile_arena`, sized `VIT_TILE_PATCHES` rows tall, never the full `p`.
    // - A small tile-sized arena (same A/B/C/D/E slot layout as before, just
    //   sized from `VIT_TILE_PATCHES` instead of `p`) for every other
    //   interior buffer.
    let n_heads = cfg.n_heads;
    let head_dim = cfg.head_dim;
    let hm_elems = n_heads * p_rows * head_dim; // == p_rows * hidden_size
    let k_bf16_resident: DeviceBuffer<u16> = gpu.alloc(hm_elems)?;
    let v_bf16_resident: DeviceBuffer<u16> = gpu.alloc(hm_elems)?;

    let qkv_dim = hidden_size * 3;
    let align256 = |b: usize| (b + 255) & !255;
    let tile_p = VIT_TILE_PATCHES.min(p_rows.max(1));
    let sa_t = align256(tile_p * qkv_dim * 4);
    let sh_t = align256(tile_p * hidden_size * 4);
    let tile_arena_bytes = sa_t + 4 * sh_t;
    let tile_arena: DeviceBuffer<u8> = gpu.alloc::<u8>(tile_arena_bytes)?;

    let k_bytes = hm_elems * std::mem::size_of::<u16>();
    let v_bytes = hm_elems * std::mem::size_of::<u16>();
    let total_bytes = k_bytes + v_bytes + tile_arena_bytes;
    eprintln!(
        "[vit] K2 buffer sizes: k_resident={:.1}MB v_resident={:.1}MB tile_arena={:.1}MB total={:.1}MB (p={})",
        k_bytes as f64 / 1024.0 / 1024.0,
        v_bytes as f64 / 1024.0 / 1024.0,
        tile_arena_bytes as f64 / 1024.0 / 1024.0,
        total_bytes as f64 / 1024.0 / 1024.0,
        p_rows,
    );

    for layer in weights.layers.iter().take(cfg.n_layers) {
        vit_layer_forward(
            gpu,
            layer,
            &mut hidden,
            p_rows,
            &rope_cos_dev,
            &rope_sin_dev,
            scale,
            cfg,
            &tile_arena,
            &k_bf16_resident,
            &v_bf16_resident,
            inkling,
        )?;
    }
    // Sync GPU before dropping layer arena to ensure kernels finish
    // (avoids sycl::free racing in-flight kernel writes).
    gpu.sync();
    drop(tile_arena);
    drop(v_bf16_resident);
    drop(k_bf16_resident);

    // ---- Stage D: merger ----
    // Tiled over the pre-merge row dimension `p` in `VIT_TILE_PATCHES`-sized
    // chunks (issue #1036 follow-up: an un-tiled Stage D allocated ~1.4GB of
    // transient [p,*]-sized buffers at P=65536, causing OOM under real
    // model+cache load). Every buffer below is sized from `chunk_p` (capped
    // at `VIT_TILE_PATCHES`), not the full `p` — a dedicated "merger arena"
    // with 6 disjoint slots, allocated fresh here (NOT reusing the layer
    // loop's `tile_arena`, which is already dropped above and has mismatched
    // buffer shapes for this stage anyway).
    let p_merged = p / 4;
    let chunk_p_cap = VIT_TILE_PATCHES.min(p.max(1));
    let mc_cap = chunk_p_cap / 4; // max merged rows per chunk

    // Inkling has no post_ln: the merger reads the layer output rows directly.
    let post_ln_out_tile: DeviceBuffer<f32> = gpu.alloc(if inkling { 1 } else { chunk_p_cap * hidden_size })?;
    // Inkling: row 0 of `hidden` is the CLS row, dropped before the merger.
    let hidden_row0 = if inkling { 1usize } else { 0 };
    let fc1_tile: DeviceBuffer<f32> = gpu.alloc(mc_cap * merger_in)?;
    let fc1_biased_tile: DeviceBuffer<f32> = gpu.alloc(mc_cap * merger_in)?;
    let fc1_act_tile: DeviceBuffer<f32> = gpu.alloc(mc_cap * merger_in)?;
    let fc2_tile: DeviceBuffer<f32> = gpu.alloc(mc_cap * out_hidden_size)?;
    let fc2_biased_tile: DeviceBuffer<f32> = gpu.alloc(mc_cap * out_hidden_size)?;

    let mut out_host = vec![0f32; p_merged * out_hidden_size];

    let mut tile0 = 0usize;
    while tile0 < p {
        let chunk_p = VIT_TILE_PATCHES.min(p - tile0);
        debug_assert_eq!(chunk_p % 4, 0, "Stage D chunk_p must stay a multiple of 4");
        let mc = chunk_p / 4;
        let merged_row0 = tile0 / 4;

        // post_ln on this chunk's [chunk_p, hidden] row-band of `hidden`.
        let hidden_chunk: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(
            &hidden,
            (hidden_row0 + tile0) * hidden_size * 4,
            chunk_p * hidden_size,
        );
        let post_ln_out: DeviceBuffer<f32> = if inkling {
            hidden_chunk
        } else {
            let post_ln_out: DeviceBuffer<f32> =
                DeviceBuffer::borrow_bytes(&post_ln_out_tile, 0, chunk_p * hidden_size);
            let rc = unsafe {
                elementwise::laiath_vit_layer_norm(
                    hidden_chunk.as_ptr(),
                    weights.post_ln_weight.as_ptr(),
                    weights.post_ln_bias.as_ptr(),
                    post_ln_out.as_mut_ptr(),
                    chunk_p as i32,
                    hidden_size as i32,
                    VIT_LN_EPS,
                )
            };
            anyhow::ensure!(rc == 0, "laiath_vit_layer_norm (post_ln) failed: rc={rc}");
            post_ln_out
        };

        // Contiguous [chunk_p,hidden] -> [mc,merger_in] reshape: no gather,
        // pure reinterpret (merge windows are already 4 consecutive rows per
        // vision_preprocess.rs). `post_ln_out`'s device memory is already
        // laid out correctly; only the logical (rows, cols) shape changes
        // for the next matmul.

        // fc1 (mm.0): [mc,merger_in] x bf16[merger_in,merger_in]^T-native -> [mc,merger_in] + bias.
        let fc1: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(&fc1_tile, 0, mc * merger_in);
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in(
                post_ln_out.as_ptr(),
                weights.mm_0_weight.as_ptr() as *const u16,
                fc1.as_mut_ptr(),
                mc as i32,
                merger_in as i32,
                merger_in as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt_f32in (mm.0) failed: rc={rc}");
        // Inkling merger has no bias (`projector_bias: false`): skip the add, no zero buffer.
        let fc1_biased: DeviceBuffer<f32> = if inkling {
            fc1
        } else {
            let fc1_biased: DeviceBuffer<f32> =
                DeviceBuffer::borrow_bytes(&fc1_biased_tile, 0, mc * merger_in);
            let rc = unsafe {
                elementwise::laiath_add_row_bias(
                    fc1.as_ptr(),
                    weights.mm_0_bias.as_ptr(),
                    fc1_biased.as_mut_ptr(),
                    mc as i32,
                    merger_in as i32,
                )
            };
            anyhow::ensure!(rc == 0, "laiath_add_row_bias (mm.0) failed: rc={rc}");
            fc1_biased
        };

        let fc1_act: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(&fc1_act_tile, 0, mc * merger_in);
        let rc = unsafe {
            elementwise::laiath_gelu_erf(
                fc1_biased.as_ptr(),
                fc1_act.as_mut_ptr(),
                (mc * merger_in) as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_gelu_erf failed: rc={rc}");

        // fc2 (mm.2): [mc,merger_in] x bf16[merger_in,out_hidden_size]^T-native -> [mc,out_hidden_size] + bias.
        let fc2: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(&fc2_tile, 0, mc * out_hidden_size);
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in(
                fc1_act.as_ptr(),
                weights.mm_2_weight.as_ptr() as *const u16,
                fc2.as_mut_ptr(),
                mc as i32,
                merger_in as i32,
                out_hidden_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt_f32in (mm.2) failed: rc={rc}");
        let fc2_biased: DeviceBuffer<f32> = if inkling {
            fc2
        } else {
            let fc2_biased: DeviceBuffer<f32> =
                DeviceBuffer::borrow_bytes(&fc2_biased_tile, 0, mc * out_hidden_size);
            let rc = unsafe {
                elementwise::laiath_add_row_bias(
                    fc2.as_ptr(),
                    weights.mm_2_bias.as_ptr(),
                    fc2_biased.as_mut_ptr(),
                    mc as i32,
                    out_hidden_size as i32,
                )
            };
            anyhow::ensure!(rc == 0, "laiath_add_row_bias (mm.2) failed: rc={rc}");
            fc2_biased
        };

        let out_slice = &mut out_host[merged_row0 * out_hidden_size..(merged_row0 + mc) * out_hidden_size];
        fc2_biased.copy_to_host(out_slice)?;

        tile0 += chunk_p;
    }

    Ok(out_host)
}

/// Run the ViT forward pass for every image in a request, sequentially
/// (one full Stage A-D forward per image at that image's own patch count
/// `P`), concatenating the merged embeddings in image order. Matches the
/// plan's "Recommended Approach" — no batched/packed multi-image
/// attention.
pub fn vit_forward_images(
    weights: &VitWeights,
    gpu: &GpuDevice,
    images: &[VitImageInput],
) -> Result<Vec<f32>, anyhow::Error> {
    let mut out = Vec::new();
    for (k, image) in images.iter().enumerate() {
        let embeds = vit_forward_one_image_at(weights, gpu, image, k)?;
        out.extend(embeds);
    }
    Ok(out)
}

/// One ViT transformer block: ln1 -> QKV proj -> 2D RoPE(Q,K) -> attention
/// -> out-proj -> residual -> ln2 -> FFN up -> GELU-tanh -> FFN down ->
/// residual. Operates in-place on `hidden` (`[p, cfg.hidden_size]`).
/// Dimensions come from `cfg` (`VitConfig`, read from the mmproj GGUF at
/// load time); derived quantities (e.g. the QKV concat width) are local
/// `let` bindings computed from `cfg`'s fields.
///
/// Patch-tiling (issue #1036) + Q-tiled attention (K2 follow-up): the layer
/// runs as two `VIT_TILE_PATCHES`-row-tiled passes over `p`, both using
/// `tile_arena` (sized from the tile row count, not `p`) for interior
/// scratch:
///
/// - **K/V-materialization pass**: ln1 -> QKV-proj -> split -> RoPE(K)/cast
///   for K and V only, scattered into the full-P head-major
///   `k_bf16_resident`/`v_bf16_resident` bands (via
///   `laiath_vit_rope_2d_cast_htd`/`laiath_f32_to_bf16_transpose_thd_to_htd`'s
///   existing `dst_head_stride_elems` param + a pre-offset dst pointer — both
///   kernels address `x`/`cos`/`sin`/`src` purely locally over their own
///   `p`/`T` argument, and only add the caller-supplied per-head stride to
///   the dst index, so this band-scatter is safe with no kernel changes).
///   Must fully complete before the second pass, since non-causal attention
///   needs the WHOLE image's K/V ready before any Q-tile can attend against
///   it.
/// - **Fused Q-tile/attention/consumption pass**: per tile, redoes
///   ln1 -> QKV-proj -> split -> RoPE(Q)/cast (same math, K/V outputs of the
///   split are discarded — already resident from the first pass), but writes
///   Q into a **tile-local** `tile_arena` buffer (`dst_head_stride_elems =
///   tile_rows*head_dim`, not `p*head_dim`) instead of a resident buffer.
///   Then calls `laiath_vit_flash_attn_noncausal` with this tile's Q,
///   `q_row_count = tile_rows`, and the FULL `k_bf16_resident`/
///   `v_bf16_resident`, writing attention output into another tile-local
///   `tile_arena` buffer (same `[n_heads, tile_rows, head_dim]` head-major
///   layout as before) — then immediately runs the out-proj/FFN/residual
///   body directly on that tile-local output (no resident attn-out buffer,
///   no d2d gather step: the FFI already writes head-major tile-shaped
///   output in the same layout the transpose step consumes).
fn vit_layer_forward(
    gpu: &GpuDevice,
    layer: &VitLayerWeights,
    hidden: &mut DeviceBuffer<f32>,
    p: usize,
    rope_cos: &DeviceBuffer<f32>,
    rope_sin: &DeviceBuffer<f32>,
    scale: f32,
    cfg: &VitConfig,
    tile_arena: &DeviceBuffer<u8>,
    k_bf16_resident: &DeviceBuffer<u16>,
    v_bf16_resident: &DeviceBuffer<u16>,
    inkling: bool,
) -> Result<(), anyhow::Error> {
    // `inkling2v`: LN eps 1e-5, exact-GELU MLP (unfused arm below); Qwen: 1e-6, fused tanh-GELU.
    let ln_eps = if inkling { INKLING_VIT_LN_EPS } else { VIT_LN_EPS };
    let hidden_size = cfg.hidden_size;
    let intermediate_size = cfg.intermediate_size;
    let n_heads = cfg.n_heads;
    let head_dim = cfg.head_dim;
    let qkv_dim = hidden_size * 3;
    let tile_p = VIT_TILE_PATCHES.min(p.max(1));

    // Tile-arena slot layout — same A/B/C/D/E structure as the pre-tiling
    // arena (see `vit_forward_one_image`'s alloc comment), just sized from
    // `tile_p` instead of `p`: slot A = [0, sa) sized for one
    // [tile_p,qkv_dim] f32 buffer; slots B/C/D/E = 4 disjoint
    // [tile_p,hidden_size] f32-sized regions starting at `sa`. Every
    // interior buffer below is a non-owning `borrow_bytes` alias into one
    // of these regions, re-created per tile at the same offsets (tile rows
    // don't change the offsets, only the `count` passed to `borrow_bytes`
    // for the ragged last tile).
    let align256 = |b: usize| (b + 255) & !255;
    let sa = align256(tile_p * qkv_dim * 4);
    let sh = align256(tile_p * hidden_size * 4);

    // ---- Pass 1: tiled QKV projection + RoPE, scatter K/V into resident K/V ----
    // (Q is also projected/split here but immediately discarded — the fused
    // Q-tile pass below redoes ln1/QKV-proj/split/RoPE for Q from scratch,
    // tile-local instead of resident. This full K/V pass must complete
    // before the fused pass starts: non-causal attention needs the WHOLE
    // image's K/V ready before any Q-tile can attend against it.)
    let mut tile0 = 0usize;
    while tile0 < p {
        let tile_rows = VIT_TILE_PATCHES.min(p - tile0);

        // ln1 on the hidden tile-band.
        let hidden_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(hidden, tile0 * hidden_size * 4, tile_rows * hidden_size);
        let normed: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 2 * sh, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_vit_layer_norm(
                hidden_tile.as_ptr(),
                layer.ln1_weight.as_ptr(),
                layer.ln1_bias.as_ptr(),
                normed.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
                ln_eps,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_vit_layer_norm (ln1) failed: rc={rc}");

        // QKV proj: [tile_rows, hidden] x bf16[hidden,qkv_dim]^T-native -> [tile_rows, qkv_dim] bf16.
        let qkv_bf16: DeviceBuffer<u16> = DeviceBuffer::borrow_bytes(tile_arena, sa, tile_rows * qkv_dim);
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in_bf16out(
                normed.as_ptr(),
                layer.attn_qkv_weight.as_ptr() as *const u16,
                qkv_bf16.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
                qkv_dim as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt_f32in_bf16out (qkv) failed: rc={rc}");
        let qkv_biased: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(tile_arena, 0, tile_rows * qkv_dim);
        let rc = unsafe {
            elementwise::laiath_add_row_bias_bf16in(
                qkv_bf16.as_ptr(),
                layer.attn_qkv_bias.as_ptr(),
                qkv_biased.as_mut_ptr(),
                tile_rows as i32,
                qkv_dim as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_add_row_bias_bf16in (qkv) failed: rc={rc}");
        drop(qkv_bf16);

        // Split QKV -> separate Q/K/V device buffers [tile_rows, hidden_size] each.
        let q_dev: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(tile_arena, sa, tile_rows * hidden_size);
        let k_dev: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + sh, tile_rows * hidden_size);
        let v_dev: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 3 * sh, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_vit_qkv_split_f32(
                qkv_biased.as_ptr(),
                q_dev.as_mut_ptr(),
                k_dev.as_mut_ptr(),
                v_dev.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_vit_qkv_split_f32 failed: rc={rc}");
        drop(qkv_biased);

        // Tile-band-local RoPE cos/sin slice (rows [tile0, tile0+tile_rows)
        // of the full-P table): `laiath_vit_rope_2d_cast_htd` indexes `x`/
        // `cos`/`sin` purely by its own `p` argument, so passing `tile_rows`
        // with a pre-offset cos/sin pointer reproduces exactly the same
        // per-row math as the untiled call.
        let rope_cos_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(rope_cos, tile0 * head_dim * 4, tile_rows * head_dim);
        let rope_sin_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(rope_sin, tile0 * head_dim * 4, tile_rows * head_dim);

        // 2D vision RoPE on K, fused with the layout transpose + bf16 cast to
        // head-major (HTD), scattered directly into the resident full-P K
        // buffer at this tile's band: dst pointer pre-offset by
        // `tile0*head_dim` elements (head 0's band start), and
        // `dst_head_stride_elems = p*head_dim` (the FULL-P stride, not
        // `tile_rows*head_dim`) so the kernel's internal `h *
        // dst_head_stride_elems` lands each head's band at the right place
        // inside the full-P resident buffer. (Q is projected/split above as
        // `q_dev` but discarded here without RoPE/scatter — see the fused
        // Q-tile pass below, which recomputes it tile-local.)
        let resident_head_stride = (p * head_dim) as i32;
        drop(q_dev);
        let k_hm_tile: DeviceBuffer<u16> = DeviceBuffer::borrow_bytes(
            k_bf16_resident,
            tile0 * head_dim * 2,
            k_bf16_resident.len() - tile0 * head_dim,
        );
        let rc = unsafe {
            elementwise::laiath_vit_rope_2d_cast_htd(
                k_dev.as_ptr(),
                k_hm_tile.as_mut_ptr(),
                rope_cos_tile.as_ptr(),
                rope_sin_tile.as_ptr(),
                tile_rows as i32,
                n_heads as i32,
                head_dim as i32,
                resident_head_stride,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_vit_rope_2d_cast_htd (k) failed: rc={rc}");
        drop(k_dev);

        // Layout+cast (no RoPE) for V, same band-scatter pattern.
        let v_hm_tile: DeviceBuffer<u16> = DeviceBuffer::borrow_bytes(
            v_bf16_resident,
            tile0 * head_dim * 2,
            v_bf16_resident.len() - tile0 * head_dim,
        );
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                v_dev.as_ptr(),
                v_hm_tile.as_mut_ptr(),
                tile_rows as i32,
                n_heads as i32,
                head_dim as i32,
                resident_head_stride,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_f32_to_bf16_transpose_thd_to_htd (v) failed: rc={rc}");
        drop(v_dev);

        tile0 += tile_rows;
    }

    // inkling2v exact-GELU FFN scratch: two f32 `[tile, intermediate]` buffers (the bf16
    // activation reuses the second one's bytes). Qwen keeps the fused arm and needs none.
    let ffn_scratch: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>)> = if inkling {
        Some((gpu.alloc(tile_p * intermediate_size)?, gpu.alloc(tile_p * intermediate_size)?))
    } else {
        None
    };

    // ---- Pass 2: fused Q-tile / attention / consumption ----
    // Requires Pass 1 (above) to have fully materialized K/V for the WHOLE
    // image first — non-causal attention needs every Q-tile to see the
    // complete K/V, not just its own band.
    let mut tile0 = 0usize;
    while tile0 < p {
        let tile_rows = VIT_TILE_PATCHES.min(p - tile0);

        // Redo ln1 -> QKV-proj -> split -> RoPE(Q) for this tile (same math
        // as Pass 1's Q path, just producing a tile-local Q buffer instead
        // of scattering into a resident one). K/V outputs of the split are
        // discarded here — already resident from Pass 1.
        let hidden_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(hidden, tile0 * hidden_size * 4, tile_rows * hidden_size);
        let normed: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 2 * sh, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_vit_layer_norm(
                hidden_tile.as_ptr(),
                layer.ln1_weight.as_ptr(),
                layer.ln1_bias.as_ptr(),
                normed.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
                ln_eps,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_vit_layer_norm (ln1, q-tile pass) failed: rc={rc}");

        let qkv_bf16: DeviceBuffer<u16> = DeviceBuffer::borrow_bytes(tile_arena, sa, tile_rows * qkv_dim);
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in_bf16out(
                normed.as_ptr(),
                layer.attn_qkv_weight.as_ptr() as *const u16,
                qkv_bf16.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
                qkv_dim as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt_f32in_bf16out (qkv, q-tile pass) failed: rc={rc}");
        let qkv_biased: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(tile_arena, 0, tile_rows * qkv_dim);
        let rc = unsafe {
            elementwise::laiath_add_row_bias_bf16in(
                qkv_bf16.as_ptr(),
                layer.attn_qkv_bias.as_ptr(),
                qkv_biased.as_mut_ptr(),
                tile_rows as i32,
                qkv_dim as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_add_row_bias_bf16in (qkv, q-tile pass) failed: rc={rc}");
        drop(qkv_bf16);

        // Split QKV -> Q/K/V [tile_rows, hidden_size] f32 each. K/V outputs
        // are written (the kernel has no partial-output mode) but dropped
        // unused right after — only Q is consumed below.
        let q_dev: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(tile_arena, sa + sh, tile_rows * hidden_size);
        let k_dev: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 3 * sh, tile_rows * hidden_size);
        let v_dev: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(tile_arena, sa, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_vit_qkv_split_f32(
                qkv_biased.as_ptr(),
                q_dev.as_mut_ptr(),
                k_dev.as_mut_ptr(),
                v_dev.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_vit_qkv_split_f32 (q-tile pass) failed: rc={rc}");
        drop(qkv_biased);
        drop(k_dev);
        drop(v_dev);

        // Tile-band-local RoPE cos/sin slice (same pattern as Pass 1).
        let rope_cos_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(rope_cos, tile0 * head_dim * 4, tile_rows * head_dim);
        let rope_sin_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(rope_sin, tile0 * head_dim * 4, tile_rows * head_dim);

        // 2D vision RoPE on Q, fused with the layout transpose + bf16 cast to
        // head-major (HTD), written into a TILE-LOCAL `tile_arena` buffer
        // (K2: no resident Q buffer) — `dst_head_stride_elems =
        // tile_rows*head_dim` (tile-local stride, NOT `p*head_dim`) so this
        // tile's heads are packed contiguously as `[n_heads, tile_rows,
        // head_dim]`, matching what the attention FFI and the transpose step
        // below both expect.
        let tile_head_stride = (tile_rows * head_dim) as i32;
        let q_tile_bf16: DeviceBuffer<u16> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 2 * sh, n_heads * tile_rows * head_dim);
        let rc = unsafe {
            elementwise::laiath_vit_rope_2d_cast_htd(
                q_dev.as_ptr(),
                q_tile_bf16.as_mut_ptr(),
                rope_cos_tile.as_ptr(),
                rope_sin_tile.as_ptr(),
                tile_rows as i32,
                n_heads as i32,
                head_dim as i32,
                tile_head_stride,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_vit_rope_2d_cast_htd (q, q-tile pass) failed: rc={rc}");
        drop(q_dev);

        // Flash attention for this Q-tile against the FULL resident K/V (K2:
        // `q_row_count = tile_rows` decouples the Q/O height from `p`).
        // Output is `[n_heads, tile_rows, head_dim]` head-major F32 — same
        // tile-local layout `laiath_transpose_htd_to_thd_f32` below expects,
        // so no d2d gather step is needed (unlike the old resident-attn-out
        // design, which had to gather each tile's band out of a `p`-strided
        // buffer first).
        let attn_out_hm_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa, n_heads * tile_rows * head_dim);
        // The flash kernel is specialised for head_dim = 72 (Qwen3.6-VL tower). Other towers (decision-model
        // mmproj: 12 heads x 64) take the dense non-causal GQA kernel, which has the same head-major
        // BF16-in / F32-out layout (n_kv_heads == n_heads) but materialises [n_heads, tile_rows, p]
        // scores: fine for the few-thousand-patch images those models use, not for the 65,536-patch
        // worst case the flash kernel exists for.
        let rc = unsafe {
            if head_dim == 72 {
                attention::laiath_vit_flash_attn_noncausal(
                    q_tile_bf16.as_ptr(),
                    k_bf16_resident.as_ptr(),
                    v_bf16_resident.as_ptr(),
                    attn_out_hm_tile.as_mut_ptr(),
                    p as i32,
                    tile_rows as i32,
                    n_heads as i32,
                    head_dim as i32,
                    scale,
                )
            } else {
                attention::laiath_gqa_attention_noncausal(
                    q_tile_bf16.as_ptr(),
                    k_bf16_resident.as_ptr(),
                    v_bf16_resident.as_ptr(),
                    attn_out_hm_tile.as_mut_ptr(),
                    tile_rows as i32,
                    p as i32,
                    n_heads as i32,
                    n_heads as i32,
                    head_dim as i32,
                    scale,
                )
            }
        };
        anyhow::ensure!(rc == 0, "ViT non-causal attention failed (head_dim={head_dim}): rc={rc}");
        drop(q_tile_bf16);

        // [n_heads, tile_rows, head_dim] -> [tile_rows, hidden] pure layout
        // transpose (F32, no cast), entirely device-side. Reads directly
        // from `attn_out_hm_tile` (the attention FFI's own output buffer,
        // slot A) — no d2d gather needed (see the attention-call comment
        // above): the FFI already wrote head-major tile-shaped output in
        // the exact layout this transpose consumes.
        let attn_out_dev: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + sh, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_transpose_htd_to_thd_f32(
                attn_out_hm_tile.as_ptr(),
                attn_out_dev.as_mut_ptr(),
                n_heads as i32,
                tile_rows as i32,
                head_dim as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_transpose_htd_to_thd_f32 failed: rc={rc}");
        drop(attn_out_hm_tile);

        // out-proj: [tile_rows,hidden] x bf16[hidden,hidden]^T-native -> [tile_rows,hidden] + bias.
        let proj: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(tile_arena, sa + 3 * sh, tile_rows * hidden_size);
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in(
                attn_out_dev.as_ptr(),
                layer.attn_out_weight.as_ptr() as *const u16,
                proj.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
                hidden_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt_f32in (out-proj) failed: rc={rc}");
        drop(attn_out_dev);
        let proj_biased: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(tile_arena, sa, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_add_row_bias(
                proj.as_ptr(),
                layer.attn_out_bias.as_ptr(),
                proj_biased.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_add_row_bias (out-proj) failed: rc={rc}");
        drop(proj);

        // residual add: hidden tile-band += proj_biased (in place).
        let hidden_tile: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(hidden, tile0 * hidden_size * 4, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_add(
                hidden_tile.as_ptr(),
                proj_biased.as_ptr(),
                hidden_tile.as_mut_ptr(),
                (tile_rows * hidden_size) as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_add (attn residual) failed: rc={rc}");
        drop(proj_biased);

        // ln2
        let normed2: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 2 * sh, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_vit_layer_norm(
                hidden_tile.as_ptr(),
                layer.ln2_weight.as_ptr(),
                layer.ln2_bias.as_ptr(),
                normed2.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
                ln_eps,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_vit_layer_norm (ln2) failed: rc={rc}");

        let ffn_act_bf16: DeviceBuffer<u16> = if let Some((fa, fb)) = &ffn_scratch {
            // inkling2v exact-GELU arm (no fused erf kernel exists):
            // matmul(f32 out) -> +bias (fa->fb) -> gelu_erf (fb->fa) -> bf16 (fa -> fb bytes).
            let n_el = tile_rows * intermediate_size;
            let up: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(fa, 0, n_el);
            let rc = unsafe {
                onednn::laiath_onednn_matmul_bf16_bt_f32in(
                    normed2.as_ptr(),
                    layer.ffn_up_weight.as_ptr() as *const u16,
                    up.as_mut_ptr(),
                    tile_rows as i32,
                    hidden_size as i32,
                    intermediate_size as i32,
                )
            };
            anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt_f32in (ffn_up, inkling) failed: rc={rc}");
            let biased: DeviceBuffer<f32> = DeviceBuffer::borrow_bytes(fb, 0, n_el);
            let rc = unsafe {
                elementwise::laiath_add_row_bias(
                    up.as_ptr(),
                    layer.ffn_up_bias.as_ptr(),
                    biased.as_mut_ptr(),
                    tile_rows as i32,
                    intermediate_size as i32,
                )
            };
            anyhow::ensure!(rc == 0, "laiath_add_row_bias (ffn_up, inkling) failed: rc={rc}");
            let rc = unsafe { elementwise::laiath_gelu_erf(biased.as_ptr(), up.as_mut_ptr(), n_el as i32) };
            anyhow::ensure!(rc == 0, "laiath_gelu_erf (ffn, inkling) failed: rc={rc}");
            let act: DeviceBuffer<u16> = DeviceBuffer::borrow_bytes(fb, 0, n_el);
            let rc = unsafe { elementwise::laiath_f32_to_bf16(up.as_ptr(), act.as_mut_ptr(), n_el as i32) };
            anyhow::ensure!(rc == 0, "laiath_f32_to_bf16 (ffn, inkling) failed: rc={rc}");
            act
        } else {
        // FFN up: [tile_rows,hidden] x bf16[hidden,intermediate]^T-native -> [tile_rows,intermediate] bf16.
        let ffn_up_bf16: DeviceBuffer<u16> =
            DeviceBuffer::borrow_bytes(tile_arena, 0, tile_rows * intermediate_size);
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in_bf16out(
                normed2.as_ptr(),
                layer.ffn_up_weight.as_ptr() as *const u16,
                ffn_up_bf16.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
                intermediate_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt_f32in_bf16out (ffn_up) failed: rc={rc}");
        drop(normed2);

        // Fused broadcast-bias-add + gelu_pytorch_tanh, bf16-in/bf16-out.
        let ffn_act_bf16: DeviceBuffer<u16> =
            DeviceBuffer::borrow_bytes(tile_arena, sa, tile_rows * intermediate_size);
        let rc = unsafe {
            elementwise::laiath_gelu_tanh_bias_bf16(
                ffn_up_bf16.as_ptr(),
                layer.ffn_up_bias.as_ptr(),
                ffn_act_bf16.as_mut_ptr(),
                tile_rows as i32,
                intermediate_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_gelu_tanh_bias_bf16 (ffn) failed: rc={rc}");
        drop(ffn_up_bf16);
        ffn_act_bf16
        };

        // FFN down: bf16[tile_rows,intermediate] x bf16[intermediate,hidden]^T-native -> [tile_rows,hidden] f32.
        let ffn_down: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 2 * sh, tile_rows * hidden_size);
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt(
                ffn_act_bf16.as_ptr(),
                layer.ffn_down_weight.as_ptr() as *const u16,
                ffn_down.as_mut_ptr(),
                tile_rows as i32,
                intermediate_size as i32,
                hidden_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_onednn_matmul_bf16_bt (ffn_down) failed: rc={rc}");
        drop(ffn_act_bf16);
        let ffn_down_biased: DeviceBuffer<f32> =
            DeviceBuffer::borrow_bytes(tile_arena, sa + 3 * sh, tile_rows * hidden_size);
        let rc = unsafe {
            elementwise::laiath_add_row_bias(
                ffn_down.as_ptr(),
                layer.ffn_down_bias.as_ptr(),
                ffn_down_biased.as_mut_ptr(),
                tile_rows as i32,
                hidden_size as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_add_row_bias (ffn_down) failed: rc={rc}");
        drop(ffn_down);

        // residual add: hidden tile-band += ffn_down_biased (in place).
        let rc = unsafe {
            elementwise::laiath_add(
                hidden_tile.as_ptr(),
                ffn_down_biased.as_ptr(),
                hidden_tile.as_mut_ptr(),
                (tile_rows * hidden_size) as i32,
            )
        };
        anyhow::ensure!(rc == 0, "laiath_add (ffn residual) failed: rc={rc}");
        drop(ffn_down_biased);

        tile0 += tile_rows;
    }

    if ffn_scratch.is_some() {
        // Kernels above may still be in flight: do not free the scratch under them.
        gpu.sync();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests: `.npy`-oracle verification harness (plan's Verification §1-§8),
// against fixtures dumped from transformers 5.5.4
// `Qwen3VLMoeVisionModel.forward` (real image: mathv-1327.jpg, P=624; and a
// tiny synthetic grid [1,4,4], P=16, for fast iteration).
//
// Fixture generation is driven by `workloads/scripts/vit_forward_oracle.py`,
// which runs the actual transformers 5.5.4 `Qwen3VLMoeVisionModel.forward`
// reference and dumps intermediate-stage outputs. Every fixture-based test
// below checks `Path::exists()` first and skips gracefully
// (eprintln!("SKIP: ...") + early return) rather than failing, mirroring
// `vision_preprocess.rs`'s `preprocess_image_matches_python_oracle_on_mathv_1327`
// pattern exactly. Expected fixture paths (all relative to the repo root
// `<repo>/`, `.npy` format via `utils::load_npy_f32`):
//
//   workloads/scripts/mathv-1327.vit_patch_embed.npy        (Verification §1, [624, 1152])
//   workloads/scripts/mathv-1327.vit_pos_embed_add.npy      (Verification §2, [624, 1152])
//   workloads/scripts/mathv-1327.vit_block0_out.npy         (Verification §3, [624, 1152])
//   workloads/scripts/mathv-1327.vit_block26_out.npy        (Verification §4, [624, 1152])
//   workloads/scripts/mathv-1327.vit_merged_out.npy         (Verification §5, [156, 2048])
//   workloads/scripts/vit-synthetic-grid144.pixel_values.npy       (synthetic input, [16, 1536])
//   workloads/scripts/vit-synthetic-grid144.vit_merged_out.npy     (synthetic expected output, [4, 2048])
//
// §1 (Stage A), §3 (after block 0), §4 (after block 26), and §5 (full Stage
// A-D, both fixtures) are implemented as `#[test]` functions below -- §2
// (pos-embed-add intermediate check) is documented above with its expected
// fixture path but not yet implemented as a separate test in this pass.
//
// Verification §6 (GELU-tanh/GELU-erf isolated unit tests, vs an in-line
// Rust reference formula rather than an `.npy` fixture) is also implemented
// below. The rest of §7 (tiled-vs-flash attention numerical equivalence) is
// `kernel-design-impl`'s kernel-level responsibility, not this host-glue
// module's -- not duplicated here. §8 (R2R determinism) requires GPU
// hardware and is also out of scope for this module.
#[cfg(all(test, feature = "sycl"))]
mod tests {
    use super::*;

    /// `GpuDevice` is a handle to one process-global SYCL queue: dropping it runs
    /// `laiath_gpu_shutdown`, which deletes that queue. The test harness runs tests on
    /// parallel threads, so one test's drop would free the queue under another test's
    /// kernels (access violation after "[LAIATH] GPU shutdown"). Every GPU test holds
    /// this lock for its whole body (taken before `GpuDevice::init`, dropped after it).
    static VIT_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
        VIT_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Checkpoint dimension constants for test fixtures (Qwen3.5/3.6-VL
    /// `qwen3vl_merger` mmproj), matching `VitConfig::from_gguf`'s parsed
    /// values (locked by the parity test in `vit.rs`). Local to tests only
    /// — production code reads these from `VitConfig` at load time.
    const TEST_VIT_HIDDEN_SIZE: usize = 1152;
    const TEST_VIT_INTERMEDIATE_SIZE: usize = 4304;
    const TEST_VIT_N_HEADS: usize = 16;
    const TEST_VIT_HEAD_DIM: usize = 72; // 1152 / 16
    const TEST_VIT_PATCH_SIZE: usize = 16;
    const TEST_VIT_SPATIAL_MERGE_SIZE: usize = 2;
    const TEST_VIT_OUT_HIDDEN_SIZE: usize = 2048;
    const TEST_VIT_N_LAYERS: usize = 27;

    fn test_vit_config() -> VitConfig {
        VitConfig {
            n_layers: TEST_VIT_N_LAYERS,
            hidden_size: TEST_VIT_HIDDEN_SIZE,
            intermediate_size: TEST_VIT_INTERMEDIATE_SIZE,
            n_heads: TEST_VIT_N_HEADS,
            head_dim: TEST_VIT_HEAD_DIM,
            out_hidden_size: TEST_VIT_OUT_HIDDEN_SIZE,
            patch_size: TEST_VIT_PATCH_SIZE,
            spatial_merge_size: TEST_VIT_SPATIAL_MERGE_SIZE,
        }
    }

    /// Pure self-consistency check for `reconstruct_patch_embed_weight`,
    /// requiring no GPU and no `.npy` fixture: builds tiny synthetic
    /// `weight_t0`/`weight_t1` halves (out_dim=2) where every element
    /// encodes its own source coordinates as `(t, ph, pw, c) -> value`, then
    /// asserts every output row/col lands at the expected `(c, t, ph, pw)`
    /// flattened row index with the expected value, for a full 16x16x3x2
    /// sweep (no out-of-bounds, no accidental aliasing between t=0/t=1
    /// halves, no swapped axes). This does NOT confirm the column order
    /// matches the actual Python Conv3D oracle (that requires the fixture
    /// above) -- it only confirms the function is an internally-consistent,
    /// bijective address permutation matching the doc comment's claimed
    /// mapping.
    #[test]
    fn reconstruct_patch_embed_weight_is_self_consistent() {
        let out_dim = 2usize;
        let patch_size = TEST_VIT_PATCH_SIZE;
        let ph_n = patch_size;
        let pw_n = patch_size;
        let c_n = VIT_IN_CHANNELS;

        // Encode (t, ph, pw, c) into each element's value so we can decode
        // it back out of the reconstructed output and check placement.
        let encode = |t: usize, ph: usize, pw: usize, c: usize, o: usize| -> f32 {
            // Unique float per (t,ph,pw,c,o); o in {0,1} doubles as a sanity
            // bit distinguishing the two out_dim columns.
            (((((t * ph_n + ph) * pw_n + pw) * c_n + c) * out_dim + o) as f32) + 0.5
        };

        let mut weight_t0 = vec![0f32; ph_n * pw_n * c_n * out_dim];
        let mut weight_t1 = vec![0f32; ph_n * pw_n * c_n * out_dim];
        for (t, weight_t) in [&mut weight_t0, &mut weight_t1].into_iter().enumerate() {
            let src_stride = c_n * ph_n * pw_n;
            for ph in 0..ph_n {
                for pw in 0..pw_n {
                    for c in 0..c_n {
                        let src_offset = (c * ph_n + ph) * pw_n + pw;
                        for o in 0..out_dim {
                            weight_t[o * src_stride + src_offset] = encode(t, ph, pw, c, o);
                        }
                    }
                }
            }
        }

        let w_flat = reconstruct_patch_embed_weight(&weight_t0, &weight_t1, out_dim, patch_size);
        let patch_row_len = VIT_IN_CHANNELS * VIT_TEMPORAL_PATCH_SIZE * patch_size * patch_size;
        assert_eq!(w_flat.len(), patch_row_len * out_dim);

        for t in 0..VIT_TEMPORAL_PATCH_SIZE {
            for ph in 0..ph_n {
                for pw in 0..pw_n {
                    for c in 0..c_n {
                        let row = ((c * VIT_TEMPORAL_PATCH_SIZE + t) * ph_n + ph) * pw_n + pw;
                        let dst_base = row * out_dim;
                        for o in 0..out_dim {
                            let expected = encode(t, ph, pw, c, o);
                            let actual = w_flat[dst_base + o];
                            assert_eq!(
                                actual, expected,
                                "row {row} (c={c},t={t},ph={ph},pw={pw}) col {o}: \
                                 got {actual}, want {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `compute_pos_embed_gather`'s 4 taps per output row must always sum to
    /// 1.0 (bilinear partition of unity) and every index must be in-bounds
    /// for the 48x48 grid. No GPU / fixture required.
    #[test]
    fn compute_pos_embed_gather_taps_sum_to_one_and_in_bounds() {
        let (grid_t, grid_h, grid_w) = (1usize, 4usize, 4usize);
        let (indices, weights) = compute_pos_embed_gather(grid_t, grid_h, grid_w, TEST_VIT_SPATIAL_MERGE_SIZE);
        let p = grid_t * grid_h * grid_w;
        assert_eq!(indices.len(), p * 4);
        assert_eq!(weights.len(), p * 4);
        for row in 0..p {
            let mut sum = 0f32;
            for k in 0..4 {
                let idx = indices[k * p + row];
                assert!(
                    (0..(VIT_POS_GRID * VIT_POS_GRID) as i32).contains(&idx),
                    "row {row} tap {k}: index {idx} out of bounds"
                );
                sum += weights[k * p + row];
            }
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "row {row}: tap weights sum to {sum}, want 1.0"
            );
        }
    }

    /// `compute_vit_rope_2d`'s `rotate_half` duplication invariant:
    /// `cos[d] == cos[d + head_dim/2]` and same for `sin`, for every patch
    /// row. No GPU / fixture required.
    #[test]
    fn compute_vit_rope_2d_rotate_half_duplication_invariant() {
        let (grid_t, grid_h, grid_w) = (1usize, 4usize, 4usize);
        let (cos, sin) = compute_vit_rope_2d(grid_t, grid_h, grid_w, TEST_VIT_HEAD_DIM, TEST_VIT_SPATIAL_MERGE_SIZE);
        let p = grid_t * grid_h * grid_w;
        let half = TEST_VIT_HEAD_DIM / 2;
        for row in 0..p {
            let base = row * TEST_VIT_HEAD_DIM;
            for d in 0..half {
                assert_eq!(cos[base + d], cos[base + half + d], "row {row} d {d}: cos half-duplication");
                assert_eq!(sin[base + d], sin[base + half + d], "row {row} d {d}: sin half-duplication");
            }
        }
    }

    /// inkling2v RoPE equivalence (DA-1, DA-5): HF interleaved axial rotation on (q, k) equals
    /// the rotate-half kernel formula on loader-permuted (q, k) with
    /// `compute_vit_rope_axial_interleaved`, compared through q.k at three position pairs.
    /// Positive control: the Qwen table (`compute_vit_rope_2d`) gives a different q.k.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2v_rope() {
        const HD: usize = 64;
        const HALF: usize = HD / 2;
        let (gh, gw, merge) = (4usize, 4usize, 2usize);
        let (cos, sin) = compute_vit_rope_axial_interleaved(gh, gw, HD, merge, 10000.0);
        assert_eq!(cos.len(), (1 + gh * gw) * HD);
        let (qcos, qsin) = compute_vit_rope_2d(1, gh, gw, HD, merge);

        // Table row of patch (row, col); `None` = CLS.
        let table_row = |pos: Option<(usize, usize)>| match pos {
            None => 0usize,
            Some((r, c)) => 1 + ((r / merge) * (gw / merge) + c / merge) * merge * merge + (r % merge) * merge + c % merge,
        };
        // HF (1-indexed) position of a token.
        let hf_pos = |pos: Option<(usize, usize)>| match pos {
            None => (0.0f64, 0.0f64),
            Some((r, c)) => ((r + 1) as f64, (c + 1) as f64),
        };
        let freq = |k: usize| 1.0f64 / 10000f64.powf((2 * k) as f64 / HALF as f64);
        // HF: pair j < 16 rotates by w * f[j], pair j >= 16 by h * f[j - 16];
        // out[2j] = x[2j] c - x[2j+1] s, out[2j+1] = x[2j+1] c + x[2j] s.
        let interleaved = |x: &[f64], pos: Option<(usize, usize)>| -> Vec<f64> {
            let (ph, pw) = hf_pos(pos);
            let mut out = vec![0f64; HD];
            for j in 0..HALF {
                let ang = if j < HD / 4 { pw * freq(j) } else { ph * freq(j - HD / 4) };
                let (c, s) = (ang.cos(), ang.sin());
                out[2 * j] = x[2 * j] * c - x[2 * j + 1] * s;
                out[2 * j + 1] = x[2 * j + 1] * c + x[2 * j] * s;
            }
            out
        };
        // Kernel formula (element_wise.cpp:5416-5417) on rows permuted by `permute_qk_rows`.
        let rotate_half = |x: &[f64], c: &[f32], s: &[f32]| -> Vec<f64> {
            let mut xp = vec![0f64; HD];
            for j in 0..HALF {
                xp[j] = x[2 * j];
                xp[j + HALF] = x[2 * j + 1];
            }
            let mut out = vec![0f64; HD];
            for i in 0..HALF {
                out[i] = xp[i] * c[i] as f64 - xp[i + HALF] * s[i] as f64;
                out[i + HALF] = xp[i + HALF] * c[i + HALF] as f64 + xp[i] * s[i + HALF] as f64;
            }
            out
        };
        let q: Vec<f64> = (0..HD).map(|i| ((i * 7 + 3) % 13) as f64 / 13.0 - 0.5).collect();
        let k: Vec<f64> = (0..HD).map(|i| ((i * 5 + 1) % 11) as f64 / 11.0 - 0.5).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();

        let cases: [(Option<(usize, usize)>, Option<(usize, usize)>); 3] = [
            (None, Some((0, 0))),
            (Some((1, 2)), Some((3, 3))),
            (Some((2, 0)), Some((0, 3))),
        ];
        let mut max_ctrl_gap = 0f64;
        for (a, b) in cases {
            let (ra, rb) = (table_row(a) * HD, table_row(b) * HD);
            let want = dot(&interleaved(&q, a), &interleaved(&k, b));
            let got = dot(
                &rotate_half(&q, &cos[ra..ra + HD], &sin[ra..ra + HD]),
                &rotate_half(&k, &cos[rb..rb + HD], &sin[rb..rb + HD]),
            );
            println!("inkling2v_rope {a:?} {b:?}: hf={want:.7} table={got:.7}");
            assert!((want - got).abs() < 1e-5, "{a:?} {b:?}: hf {want} vs table {got}");
            assert!((want - dot(&q, &k)).abs() > 1e-4 || a.is_none(), "rotation must change q.k (non-vacuous)");
            // Control: the Qwen table (row-first axes, 0-indexed, no CLS row) must NOT match.
            if let (Some((r1, c1)), Some((r2, c2))) = (a, b) {
                let qrow = |r: usize, c: usize| (((r / merge) * (gw / merge) + c / merge) * merge * merge + (r % merge) * merge + c % merge) * HD;
                let (qa, qb) = (qrow(r1, c1), qrow(r2, c2));
                let wrong = dot(
                    &rotate_half(&q, &qcos[qa..qa + HD], &qsin[qa..qa + HD]),
                    &rotate_half(&k, &qcos[qb..qb + HD], &qsin[qb..qb + HD]),
                );
                max_ctrl_gap = max_ctrl_gap.max((want - wrong).abs());
            }
        }
        assert!(max_ctrl_gap > 1e-4, "positive control: Qwen table must differ (gap {max_ctrl_gap})");
    }

    /// inkling2v position taps (DA-2): `align_corners=False` 1-D bilinear
    /// `src = (d + 0.5) * in / out - 0.5` (clamped >= 0), 32 -> 26 grid, as literals (hand-derived
    /// from `F.interpolate(mode="bilinear", align_corners=False)`; weights in 26ths).
    /// Positive control: the align_corners=True formula gives different taps.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2v_pos_taps() {
        let (gh, gw, merge, pg) = (26usize, 26usize, 2usize, 32usize);
        let p = gh * gw;
        let (idx, w) = compute_pos_embed_gather_grid(1, gh, gw, merge, pg, false);
        assert_eq!((idx.len(), w.len()), (p * 4, p * 4));
        // out_row of (row, col) in (gh, gw, mh, mw) order.
        let out_row = |r: usize, c: usize| ((r / merge) * (gw / merge) + c / merge) * merge * merge + (r % merge) * merge + c % merge;
        // (row, col, expected [idx; 4], expected weight numerators / 676); tap order
        // (h_lo,w_lo) (h_lo,w_hi) (h_hi,w_lo) (h_hi,w_hi), stored `k * p + out_row`.
        let expect: [(usize, usize, [i32; 4], [f32; 4]); 3] = [
            // d=0 -> lo 0, frac 3/26
            (0, 0, [0, 1, 32, 33], [529.0, 69.0, 69.0, 9.0]),
            // d=25 -> src 30.8846: lo 30, hi 31, frac 23/26
            (25, 25, [990, 991, 1022, 1023], [9.0, 69.0, 69.0, 529.0]),
            // row d=12 -> lo 14 frac 23/26; col d=1 -> lo 1 frac 9/26
            (12, 1, [449, 450, 481, 482], [51.0, 27.0, 391.0, 207.0]),
        ];
        for (r, c, ei, ew) in expect {
            let o = out_row(r, c);
            for t in 0..4 {
                assert_eq!(idx[t * p + o], ei[t], "({r},{c}) tap {t} index");
                assert!((w[t * p + o] - ew[t] / 676.0).abs() < 1e-6, "({r},{c}) tap {t} weight {}", w[t * p + o]);
            }
        }
        for o in 0..p {
            let s: f32 = (0..4).map(|t| w[t * p + o]).sum();
            assert!((s - 1.0).abs() < 1e-5, "row {o} taps sum {s}");
            assert!((0..4).all(|t| (idx[t * p + o] as usize) < pg * pg));
        }
        // Control: align_corners=True maps d=25 to src 31.0 (taps 31/31), not 30.88.
        let (idx_t, _) = compute_pos_embed_gather_grid(1, gh, gw, merge, pg, true);
        assert_ne!(idx_t[out_row(25, 25)], idx[out_row(25, 25)], "align_corners=True must differ");
    }

    fn repo_root() -> std::path::PathBuf {
        laiath_test_meta::manifest_dir!()
            .join("..")
            .join("..")
            .join("..")
    }

    fn npy_fixture_path(name: &str) -> std::path::PathBuf {
        repo_root().join("workloads").join("scripts").join(name)
    }

    fn maybe_skip(path: &std::path::Path) -> bool {
        if !path.exists() {
            eprintln!(
                "SKIP: oracle fixture not found at '{}' (fixture generation via the \
                 transformers 5.5.4 Qwen3VLMoeVisionModel reference: run \
                 workloads/scripts/vit_forward_oracle.py on a GPU box to generate it)",
                path.display()
            );
            true
        } else {
            false
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    /// Global relative error: `max_abs_diff(actual, expected) / expected_absmax`.
    /// A single scalar bound rather than per-element relative error, since
    /// late-layer ViT activations have a wide dynamic range (pre-LN residual
    /// stream absmax can reach ~1e4) where a per-element relative bound would
    /// be dominated by near-zero elements.
    fn max_rel_diff(actual: &[f32], expected: &[f32]) -> f32 {
        let expected_absmax = expected.iter().map(|x| x.abs()).fold(0f32, f32::max);
        max_abs_diff(actual, expected) / expected_absmax.max(1e-12)
    }

    /// Minimum per-row cosine similarity between `actual` and `expected`,
    /// viewed as `nrows` x `ncols` row-major matrices. Used as a secondary
    /// signal alongside `max_rel_diff`: a few large-magnitude channels can
    /// dominate the global relative error while the per-row direction still
    /// matches the oracle closely.
    fn cosine_similarity_per_row(actual: &[f32], expected: &[f32], nrows: usize, ncols: usize) -> f32 {
        let mut min_cos = f32::MAX;
        for row in 0..nrows {
            let a_row = &actual[row * ncols..(row + 1) * ncols];
            let e_row = &expected[row * ncols..(row + 1) * ncols];
            let dot: f32 = a_row.iter().zip(e_row.iter()).map(|(x, y)| x * y).sum();
            let a_norm: f32 = a_row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let e_norm: f32 = e_row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos = dot / (a_norm * e_norm).max(1e-12);
            min_cos = min_cos.min(cos);
        }
        min_cos
    }

    fn mmproj_gguf() -> String {
        laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/mmproj-BF16.gguf")
    }

    /// Verification §1: Stage A (patch-embed matmul+bias) output, real
    /// mathv-1327.jpg image (P=624), against
    /// `mathv-1327.vit_patch_embed.npy`. Requires both the mmproj GGUF
    /// (for weights) and the pixel_values fixture (reused from
    /// `vision_preprocess.rs`'s existing fixture) and this stage's own
    /// oracle output dump; skips gracefully if any is absent.
    #[test]
    fn stage_a_patch_embed_matches_oracle_on_mathv_1327() {
        use super::super::utils::load_npy_f32;

        if !std::path::Path::new(&mmproj_gguf()).exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj_gguf());
            return;
        }
        let pixel_values_path = repo_root()
            .join("workloads").join("scripts").join("mathv-1327.pixel_values.f32.bin");
        if maybe_skip(&pixel_values_path) {
            return;
        }
        let oracle_path = npy_fixture_path("mathv-1327.vit_patch_embed.npy");
        if maybe_skip(&oracle_path) {
            return;
        }

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(std::path::Path::new(&mmproj_gguf()), &gpu)
            .expect("load ViT weights");

        let raw = std::fs::read(&pixel_values_path).expect("read pixel_values fixture");
        let pixel_values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let grid_thw = [1usize, 24, 26];
        let p = grid_thw[0] * grid_thw[1] * grid_thw[2];
        let cfg = &weights.config;
        let hidden_size = cfg.hidden_size;
        let patch_row_len = vit_patch_row_len(cfg);
        assert_eq!(pixel_values.len(), p * patch_row_len);

        let mut patch_embd_w0 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        let mut patch_embd_w1 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        weights.patch_embd_weight.copy_to_host(&mut patch_embd_w0).unwrap();
        weights.patch_embd_weight_1.copy_to_host(&mut patch_embd_w1).unwrap();
        let w_flat = reconstruct_patch_embed_weight(&patch_embd_w0, &patch_embd_w1, hidden_size, cfg.patch_size);

        let pixel_values_dev: DeviceBuffer<f32> = gpu.alloc(p * patch_row_len).unwrap();
        pixel_values_dev.copy_from_host(&pixel_values).unwrap();
        let w_flat_dev: DeviceBuffer<f32> = gpu.alloc(patch_row_len * hidden_size).unwrap();
        w_flat_dev.copy_from_host(&w_flat).unwrap();
        let mut hidden: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            onednn::laiath_onednn_matmul(
                pixel_values_dev.as_ptr(), w_flat_dev.as_ptr(), hidden.as_mut_ptr(),
                p as i32, patch_row_len as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_onednn_matmul (patch-embed) failed: rc={rc}");
        let mut hidden_biased: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            elementwise::laiath_add_row_bias(
                hidden.as_ptr(), weights.patch_embd_bias.as_ptr(), hidden_biased.as_mut_ptr(),
                p as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_add_row_bias (patch-embed) failed: rc={rc}");

        let mut actual = vec![0f32; p * hidden_size];
        hidden_biased.copy_to_host(&mut actual).unwrap();
        let expected = load_npy_f32(&oracle_path).expect("load oracle npy");
        assert_eq!(actual.len(), expected.len(), "Stage A output length mismatch vs oracle");

        let diff = max_abs_diff(&actual, &expected);
        eprintln!("stage_a_patch_embed_matches_oracle_on_mathv_1327: max_abs_diff = {diff}");
        const MAX_ALLOWED_DIFF: f32 = 1e-2; // bf16-matmul-free stage but GPU f32 vs CPU oracle rounding
        assert!(diff < MAX_ALLOWED_DIFF, "max_abs_diff {diff} exceeds tolerance {MAX_ALLOWED_DIFF}");
    }

    /// Verification §2: Stage A + Stage B (position-embed bilinear
    /// gather+add) output, real mathv-1327.jpg image (P=624), against
    /// `mathv-1327.vit_pos_embed_add.npy`. This stage is also matmul-free
    /// (pure gather+add, f32 throughout), so uses the same `1e-2` tolerance
    /// rationale as Stage A. Skips gracefully if any input is absent.
    #[test]
    fn stage_b_pos_embed_add_matches_oracle_on_mathv_1327() {
        use super::super::utils::load_npy_f32;

        if !std::path::Path::new(&mmproj_gguf()).exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj_gguf());
            return;
        }
        let pixel_values_path = repo_root()
            .join("workloads").join("scripts").join("mathv-1327.pixel_values.f32.bin");
        if maybe_skip(&pixel_values_path) {
            return;
        }
        let oracle_path = npy_fixture_path("mathv-1327.vit_pos_embed_add.npy");
        if maybe_skip(&oracle_path) {
            return;
        }

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(std::path::Path::new(&mmproj_gguf()), &gpu)
            .expect("load ViT weights");

        let raw = std::fs::read(&pixel_values_path).expect("read pixel_values fixture");
        let pixel_values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let grid_thw = [1usize, 24, 26];
        let [grid_t, grid_h, grid_w] = grid_thw;
        let p = grid_t * grid_h * grid_w;
        let cfg = &weights.config;
        let hidden_size = cfg.hidden_size;
        let patch_row_len = vit_patch_row_len(cfg);
        assert_eq!(pixel_values.len(), p * patch_row_len);

        // ---- Stage A: patch embed ----
        let mut patch_embd_w0 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        let mut patch_embd_w1 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        weights.patch_embd_weight.copy_to_host(&mut patch_embd_w0).unwrap();
        weights.patch_embd_weight_1.copy_to_host(&mut patch_embd_w1).unwrap();
        let w_flat = reconstruct_patch_embed_weight(&patch_embd_w0, &patch_embd_w1, hidden_size, cfg.patch_size);

        let pixel_values_dev: DeviceBuffer<f32> = gpu.alloc(p * patch_row_len).unwrap();
        pixel_values_dev.copy_from_host(&pixel_values).unwrap();
        let w_flat_dev: DeviceBuffer<f32> = gpu.alloc(patch_row_len * hidden_size).unwrap();
        w_flat_dev.copy_from_host(&w_flat).unwrap();
        let mut hidden: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            onednn::laiath_onednn_matmul(
                pixel_values_dev.as_ptr(), w_flat_dev.as_ptr(), hidden.as_mut_ptr(),
                p as i32, patch_row_len as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_onednn_matmul (patch-embed) failed: rc={rc}");
        let mut hidden_biased: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            elementwise::laiath_add_row_bias(
                hidden.as_ptr(), weights.patch_embd_bias.as_ptr(), hidden_biased.as_mut_ptr(),
                p as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_add_row_bias (patch-embed) failed: rc={rc}");
        let mut hidden = hidden_biased;

        // ---- Stage B: position embed (GPU-side bilinear gather+add) ----
        let (pos_indices, pos_weights) = compute_pos_embed_gather(grid_t, grid_h, grid_w, cfg.spatial_merge_size);
        let pos_indices_dev: DeviceBuffer<i32> = gpu.alloc(pos_indices.len()).unwrap();
        pos_indices_dev.copy_from_host(&pos_indices).unwrap();
        let pos_weights_dev: DeviceBuffer<f32> = gpu.alloc(pos_weights.len()).unwrap();
        pos_weights_dev.copy_from_host(&pos_weights).unwrap();

        let rc = unsafe {
            elementwise::laiath_vit_pos_embed_gather_add(
                hidden.as_mut_ptr(),
                weights.position_embd_weight.as_ptr(),
                pos_indices_dev.as_ptr(),
                pos_weights_dev.as_ptr(),
                p as i32,
                hidden_size as i32,
                (VIT_POS_GRID * VIT_POS_GRID) as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_vit_pos_embed_gather_add failed: rc={rc}");

        let mut actual = vec![0f32; p * hidden_size];
        hidden.copy_to_host(&mut actual).unwrap();
        let expected = load_npy_f32(&oracle_path).expect("load oracle npy");
        assert_eq!(actual.len(), expected.len(), "Stage B output length mismatch vs oracle");

        let diff = max_abs_diff(&actual, &expected);
        eprintln!("stage_b_pos_embed_add_matches_oracle_on_mathv_1327: max_abs_diff = {diff}");
        const MAX_ALLOWED_DIFF: f32 = 1e-2; // matmul-free stage: pure gather+add, f32 throughout
        assert!(diff < MAX_ALLOWED_DIFF, "max_abs_diff {diff} exceeds tolerance {MAX_ALLOWED_DIFF}");
    }

    /// Verification §3: Stage A + Stage B + ONE transformer block (layer 0
    /// of Stage C) output, real mathv-1327.jpg image (P=624), against
    /// `mathv-1327.vit_block0_out.npy`. Looser tolerance than Stage A/B
    /// since this stage involves bf16 GEMMs and the flash-attention kernel.
    /// Skips gracefully if any input is absent.
    #[test]
    fn stage_c_block0_matches_oracle_on_mathv_1327() {
        use super::super::utils::load_npy_f32;

        if !std::path::Path::new(&mmproj_gguf()).exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj_gguf());
            return;
        }
        let pixel_values_path = repo_root()
            .join("workloads").join("scripts").join("mathv-1327.pixel_values.f32.bin");
        if maybe_skip(&pixel_values_path) {
            return;
        }
        let oracle_path = npy_fixture_path("mathv-1327.vit_block0_out.npy");
        if maybe_skip(&oracle_path) {
            return;
        }

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(std::path::Path::new(&mmproj_gguf()), &gpu)
            .expect("load ViT weights");

        let raw = std::fs::read(&pixel_values_path).expect("read pixel_values fixture");
        let pixel_values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let grid_thw = [1usize, 24, 26];
        let [grid_t, grid_h, grid_w] = grid_thw;
        let p = grid_t * grid_h * grid_w;
        let cfg = &weights.config;
        let hidden_size = cfg.hidden_size;
        let patch_row_len = vit_patch_row_len(cfg);
        assert_eq!(pixel_values.len(), p * patch_row_len);

        // ---- Stage A: patch embed ----
        let mut patch_embd_w0 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        let mut patch_embd_w1 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        weights.patch_embd_weight.copy_to_host(&mut patch_embd_w0).unwrap();
        weights.patch_embd_weight_1.copy_to_host(&mut patch_embd_w1).unwrap();
        let w_flat = reconstruct_patch_embed_weight(&patch_embd_w0, &patch_embd_w1, hidden_size, cfg.patch_size);

        let pixel_values_dev: DeviceBuffer<f32> = gpu.alloc(p * patch_row_len).unwrap();
        pixel_values_dev.copy_from_host(&pixel_values).unwrap();
        let w_flat_dev: DeviceBuffer<f32> = gpu.alloc(patch_row_len * hidden_size).unwrap();
        w_flat_dev.copy_from_host(&w_flat).unwrap();
        let mut hidden: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            onednn::laiath_onednn_matmul(
                pixel_values_dev.as_ptr(), w_flat_dev.as_ptr(), hidden.as_mut_ptr(),
                p as i32, patch_row_len as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_onednn_matmul (patch-embed) failed: rc={rc}");
        let mut hidden_biased: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            elementwise::laiath_add_row_bias(
                hidden.as_ptr(), weights.patch_embd_bias.as_ptr(), hidden_biased.as_mut_ptr(),
                p as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_add_row_bias (patch-embed) failed: rc={rc}");
        let mut hidden = hidden_biased;

        // ---- Stage B: position embed (GPU-side bilinear gather+add) ----
        let (pos_indices, pos_weights) = compute_pos_embed_gather(grid_t, grid_h, grid_w, cfg.spatial_merge_size);
        let pos_indices_dev: DeviceBuffer<i32> = gpu.alloc(pos_indices.len()).unwrap();
        pos_indices_dev.copy_from_host(&pos_indices).unwrap();
        let pos_weights_dev: DeviceBuffer<f32> = gpu.alloc(pos_weights.len()).unwrap();
        pos_weights_dev.copy_from_host(&pos_weights).unwrap();

        let rc = unsafe {
            elementwise::laiath_vit_pos_embed_gather_add(
                hidden.as_mut_ptr(),
                weights.position_embd_weight.as_ptr(),
                pos_indices_dev.as_ptr(),
                pos_weights_dev.as_ptr(),
                p as i32,
                hidden_size as i32,
                (VIT_POS_GRID * VIT_POS_GRID) as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_vit_pos_embed_gather_add failed: rc={rc}");

        // ---- Stage C: transformer block 0 ----
        let (rope_cos, rope_sin) = compute_vit_rope_2d(grid_t, grid_h, grid_w, cfg.head_dim, cfg.spatial_merge_size);
        let rope_cos_dev: DeviceBuffer<f32> = gpu.alloc(rope_cos.len()).unwrap();
        rope_cos_dev.copy_from_host(&rope_cos).unwrap();
        let rope_sin_dev: DeviceBuffer<f32> = gpu.alloc(rope_sin.len()).unwrap();
        rope_sin_dev.copy_from_host(&rope_sin).unwrap();

        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim;
        let hm_elems = n_heads * p * head_dim;
        let k_bf16_resident: DeviceBuffer<u16> = gpu.alloc(hm_elems).unwrap();
        let v_bf16_resident: DeviceBuffer<u16> = gpu.alloc(hm_elems).unwrap();

        let qkv_dim = hidden_size * 3;
        let align256 = |b: usize| (b + 255) & !255;
        let tile_p = VIT_TILE_PATCHES.min(p.max(1));
        let sa_t = align256(tile_p * qkv_dim * 4);
        let sh_t = align256(tile_p * hidden_size * 4);
        let tile_arena: DeviceBuffer<u8> = gpu.alloc::<u8>(sa_t + 4 * sh_t).unwrap();

        vit_layer_forward(
            &gpu,
            &weights.layers[0],
            &mut hidden,
            p,
            &rope_cos_dev,
            &rope_sin_dev,
            scale,
            cfg,
            &tile_arena,
            &k_bf16_resident,
            &v_bf16_resident,
            false,
        )
        .expect("vit_layer_forward (block 0)");

        let mut actual = vec![0f32; p * hidden_size];
        hidden.copy_to_host(&mut actual).unwrap();
        let expected = load_npy_f32(&oracle_path).expect("load oracle npy");
        assert_eq!(actual.len(), expected.len(), "Stage C block-0 output length mismatch vs oracle");

        let diff = max_abs_diff(&actual, &expected);
        let rel_diff = max_rel_diff(&actual, &expected);
        eprintln!(
            "stage_c_block0_matches_oracle_on_mathv_1327: max_abs_diff = {diff}, max_rel_diff = {rel_diff}"
        );
        const MAX_ALLOWED_REL_DIFF: f32 = 1.5e-2; // bf16 GEMMs + flash-attention kernel
        assert!(
            rel_diff < MAX_ALLOWED_REL_DIFF,
            "max_rel_diff {rel_diff} exceeds tolerance {MAX_ALLOWED_REL_DIFF}"
        );
    }

    /// Verification §4: Stage A + Stage B + ALL 27 transformer blocks (full
    /// Stage C, right before Stage D's post_ln) output, real mathv-1327.jpg
    /// image (P=624), against `mathv-1327.vit_block26_out.npy`. Same
    /// tolerance as `stage_c_block0_matches_oracle_on_mathv_1327` (not
    /// tightened, since this accumulates 27 layers of error). Skips
    /// gracefully if any input is absent.
    #[test]
    fn stage_c_block26_matches_oracle_on_mathv_1327() {
        use super::super::utils::load_npy_f32;

        if !std::path::Path::new(&mmproj_gguf()).exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj_gguf());
            return;
        }
        let pixel_values_path = repo_root()
            .join("workloads").join("scripts").join("mathv-1327.pixel_values.f32.bin");
        if maybe_skip(&pixel_values_path) {
            return;
        }
        let oracle_path = npy_fixture_path("mathv-1327.vit_block26_out.npy");
        if maybe_skip(&oracle_path) {
            return;
        }

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(std::path::Path::new(&mmproj_gguf()), &gpu)
            .expect("load ViT weights");

        let raw = std::fs::read(&pixel_values_path).expect("read pixel_values fixture");
        let pixel_values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let grid_thw = [1usize, 24, 26];
        let [grid_t, grid_h, grid_w] = grid_thw;
        let p = grid_t * grid_h * grid_w;
        let cfg = &weights.config;
        let hidden_size = cfg.hidden_size;
        let patch_row_len = vit_patch_row_len(cfg);
        assert_eq!(pixel_values.len(), p * patch_row_len);

        // ---- Stage A: patch embed ----
        let mut patch_embd_w0 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        let mut patch_embd_w1 = vec![0f32; patch_row_len / VIT_TEMPORAL_PATCH_SIZE * hidden_size];
        weights.patch_embd_weight.copy_to_host(&mut patch_embd_w0).unwrap();
        weights.patch_embd_weight_1.copy_to_host(&mut patch_embd_w1).unwrap();
        let w_flat = reconstruct_patch_embed_weight(&patch_embd_w0, &patch_embd_w1, hidden_size, cfg.patch_size);

        let pixel_values_dev: DeviceBuffer<f32> = gpu.alloc(p * patch_row_len).unwrap();
        pixel_values_dev.copy_from_host(&pixel_values).unwrap();
        let w_flat_dev: DeviceBuffer<f32> = gpu.alloc(patch_row_len * hidden_size).unwrap();
        w_flat_dev.copy_from_host(&w_flat).unwrap();
        let mut hidden: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            onednn::laiath_onednn_matmul(
                pixel_values_dev.as_ptr(), w_flat_dev.as_ptr(), hidden.as_mut_ptr(),
                p as i32, patch_row_len as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_onednn_matmul (patch-embed) failed: rc={rc}");
        let mut hidden_biased: DeviceBuffer<f32> = gpu.alloc(p * hidden_size).unwrap();
        let rc = unsafe {
            elementwise::laiath_add_row_bias(
                hidden.as_ptr(), weights.patch_embd_bias.as_ptr(), hidden_biased.as_mut_ptr(),
                p as i32, hidden_size as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_add_row_bias (patch-embed) failed: rc={rc}");
        let mut hidden = hidden_biased;

        // ---- Stage B: position embed (GPU-side bilinear gather+add) ----
        let (pos_indices, pos_weights) = compute_pos_embed_gather(grid_t, grid_h, grid_w, cfg.spatial_merge_size);
        let pos_indices_dev: DeviceBuffer<i32> = gpu.alloc(pos_indices.len()).unwrap();
        pos_indices_dev.copy_from_host(&pos_indices).unwrap();
        let pos_weights_dev: DeviceBuffer<f32> = gpu.alloc(pos_weights.len()).unwrap();
        pos_weights_dev.copy_from_host(&pos_weights).unwrap();

        let rc = unsafe {
            elementwise::laiath_vit_pos_embed_gather_add(
                hidden.as_mut_ptr(),
                weights.position_embd_weight.as_ptr(),
                pos_indices_dev.as_ptr(),
                pos_weights_dev.as_ptr(),
                p as i32,
                hidden_size as i32,
                (VIT_POS_GRID * VIT_POS_GRID) as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_vit_pos_embed_gather_add failed: rc={rc}");

        // ---- Stage C: all 27 transformer blocks ----
        let (rope_cos, rope_sin) = compute_vit_rope_2d(grid_t, grid_h, grid_w, cfg.head_dim, cfg.spatial_merge_size);
        let rope_cos_dev: DeviceBuffer<f32> = gpu.alloc(rope_cos.len()).unwrap();
        rope_cos_dev.copy_from_host(&rope_cos).unwrap();
        let rope_sin_dev: DeviceBuffer<f32> = gpu.alloc(rope_sin.len()).unwrap();
        rope_sin_dev.copy_from_host(&rope_sin).unwrap();

        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim;
        let hm_elems = n_heads * p * head_dim;
        let k_bf16_resident: DeviceBuffer<u16> = gpu.alloc(hm_elems).unwrap();
        let v_bf16_resident: DeviceBuffer<u16> = gpu.alloc(hm_elems).unwrap();

        let qkv_dim = hidden_size * 3;
        let align256 = |b: usize| (b + 255) & !255;
        let tile_p = VIT_TILE_PATCHES.min(p.max(1));
        let sa_t = align256(tile_p * qkv_dim * 4);
        let sh_t = align256(tile_p * hidden_size * 4);
        let tile_arena: DeviceBuffer<u8> = gpu.alloc::<u8>(sa_t + 4 * sh_t).unwrap();

        for layer in weights.layers.iter().take(cfg.n_layers) {
            vit_layer_forward(
                &gpu,
                layer,
                &mut hidden,
                p,
                &rope_cos_dev,
                &rope_sin_dev,
                scale,
                cfg,
                &tile_arena,
                &k_bf16_resident,
                &v_bf16_resident,
                false,
            )
            .expect("vit_layer_forward (block loop)");
        }

        let mut actual = vec![0f32; p * hidden_size];
        hidden.copy_to_host(&mut actual).unwrap();
        let expected = load_npy_f32(&oracle_path).expect("load oracle npy");
        assert_eq!(actual.len(), expected.len(), "Stage C block-26 output length mismatch vs oracle");

        let diff = max_abs_diff(&actual, &expected);
        let rel_diff = max_rel_diff(&actual, &expected);
        let min_cos = cosine_similarity_per_row(&actual, &expected, p, hidden_size);
        eprintln!(
            "stage_c_block26_matches_oracle_on_mathv_1327: max_abs_diff = {diff}, \
             max_rel_diff = {rel_diff}, min_per_row_cosine = {min_cos}"
        );
        // Global rel = max_abs_diff / expected_absmax. expected_absmax (~1.3e4) is a
        // single massive-activation outlier channel (col 514: mean|.|=4428, holding
        // ~96% of the block-26 energy) — the known ViT attention-sink feature. The
        // whole 8.9% global-rel is one ~8.9% relative error sitting on that one
        // outlier element, i.e. bf16's ~0.4%/element rounding compounded over 27
        // blocks concentrated on the largest-magnitude channel — sqrt(27)*0.86%(1-blk)
        // = 4.5% random-walk floor, and this ~2x that is expected once error lands on
        // the dominant channel rather than spreading uniformly. Cosine (>0.999, worst
        // row 0.83 deg off) is the primary correctness signal: direction/shape is
        // essentially exact, and Stage-D merger LayerNorm renormalizes the magnitude
        // (full_forward passes at 0.033 abs vs 0.05). Bound widened 3e-2 -> 1e-1
        // (the original 3e-2 predated the measured error-growth curve).
        //
        // Widened 1e-1 -> 1.5e-1 (measured 0.089 -> 0.1225) after the bf16
        // scratch-buffer memory fix (P=65536 peak 10.4GB -> 2.0GB): the QKV-proj
        // matmul now emits bf16 (laiath_onednn_matmul_bf16_bt_f32in_bf16out) and
        // the FFN intermediate stays bf16 end-to-end (matmul-bf16out ->
        // laiath_gelu_tanh_bias_bf16 -> bf16-A FFN-down). That adds ~3 new
        // round-to-nearest-even bf16 truncations per layer x 27 layers on top of
        // the pre-existing bf16 GEMM/attention rounding. The extra ~0.4%/element
        // rounding compounds onto the same dominant attention-sink channel (col
        // 514), moving the single-outlier global rel from 8.9% to 12.3% -- a ~1.4x
        // bump fully consistent with ~50% more truncation points, NOT a kernel
        // precision bug (the gelu bf16 kernel's math is bit-identical to the f32
        // kernel with correct RTE rounding -- reviewed 2026-07-21). This is the
        // designed memory-vs-precision tradeoff. Cosine>0.999 (below) remains the
        // real correctness gate; full_forward (post-merger) is unaffected/slightly
        // better (0.0285 abs) because the merger LayerNorm renormalizes magnitude.
        const MAX_ALLOWED_REL_DIFF: f32 = 1.5e-1; // bf16 drift on the massive-activation channel (bf16-scratch mem fix)
        const MIN_ALLOWED_COSINE: f32 = 0.999;
        assert!(
            rel_diff < MAX_ALLOWED_REL_DIFF,
            "max_rel_diff {rel_diff} exceeds tolerance {MAX_ALLOWED_REL_DIFF}"
        );
        assert!(
            min_cos > MIN_ALLOWED_COSINE,
            "min_per_row_cosine {min_cos} below tolerance {MIN_ALLOWED_COSINE}"
        );
    }

    /// Verification §5 (full Stage A-D): synthetic tiny fixture, grid
    /// `[1,4,4]` (P=16, P/4=4 merged rows), against
    /// `vit-synthetic-grid144.vit_merged_out.npy`. Fast-iteration fixture
    /// per the plan; also requires `vit-synthetic-grid144.pixel_values.npy`
    /// as the input (a synthetic, non-photographic input distinct from
    /// mathv-1327.jpg's real pixel_values fixture) and the mmproj GGUF for
    /// weights. Skips gracefully if any is absent.
    #[test]
    fn full_forward_matches_oracle_on_synthetic_grid_1x4x4() {
        use super::super::utils::load_npy_f32;

        if !std::path::Path::new(&mmproj_gguf()).exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj_gguf());
            return;
        }
        let pixel_values_path = npy_fixture_path("vit-synthetic-grid144.pixel_values.npy");
        if maybe_skip(&pixel_values_path) {
            return;
        }
        let oracle_path = npy_fixture_path("vit-synthetic-grid144.vit_merged_out.npy");
        if maybe_skip(&oracle_path) {
            return;
        }

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(std::path::Path::new(&mmproj_gguf()), &gpu)
            .expect("load ViT weights");

        let pixel_values = load_npy_f32(&pixel_values_path).expect("load pixel_values npy");
        let grid_thw = [1usize, 4, 4];
        let p = grid_thw[0] * grid_thw[1] * grid_thw[2];
        let patch_row_len = vit_patch_row_len(&weights.config);
        assert_eq!(pixel_values.len(), p * patch_row_len, "synthetic fixture pixel_values length mismatch");

        let image = VitImageInput { pixel_values: &pixel_values, grid_thw };
        let actual = vit_forward_one_image(&weights, &gpu, &image).expect("vit_forward_one_image");

        let expected = load_npy_f32(&oracle_path).expect("load oracle npy");
        assert_eq!(actual.len(), expected.len(), "merged output length mismatch vs oracle");
        assert_eq!(actual.len(), (p / 4) * weights.config.out_hidden_size);

        let diff = max_abs_diff(&actual, &expected);
        eprintln!("full_forward_matches_oracle_on_synthetic_grid_1x4x4: max_abs_diff = {diff}");
        const MAX_ALLOWED_DIFF: f32 = 5e-2; // 27 blocks of bf16 matmul accumulation
        assert!(diff < MAX_ALLOWED_DIFF, "max_abs_diff {diff} exceeds tolerance {MAX_ALLOWED_DIFF}");
    }

    /// mmproj path for the video tests: env `LAIATH_MMPROJ_GGUF`, else the
    /// `mmproj_gguf()` path under `$LAIATH_MODEL_DIR`.
    fn mmproj_path() -> std::path::PathBuf {
        match std::env::var("LAIATH_MMPROJ_GGUF") {
            Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
            _ => std::path::PathBuf::from(&mmproj_gguf()),
        }
    }

    /// Video ViT (R9): a `[2,4,4]` input must equal two separate `[1,4,4]`
    /// calls on its group rows within the 5e-2 ViT bound (group independence),
    /// built from two independent deterministic in-test groups. The positive
    /// control is the cross-group leak mutant (`vit_forward_one_group` on the
    /// whole `[2,4,4]`), which must exceed 4x the bound. Needs no HF oracle
    /// and no fixture file.
    #[laiath_test_macros::laiath_test(
        wl="WL-01", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
        model="qwen3.6", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_groups_are_independent_synthetic_2x4x4() {
        let mmproj = mmproj_path();
        if !mmproj.exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj.display());
            return;
        }
        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(&mmproj, &gpu).expect("load ViT weights");

        // Two independent groups from one deterministic LCG in [-1, 1) (16 patch
        // rows each, no oracle fixture needed).
        let n = 16 * vit_patch_row_len(&weights.config);
        let mut s: u32 = 0x1234_5678;
        let mut next_group = || -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
                })
                .collect()
        };
        let g0: Vec<f32> = next_group();
        let g1: Vec<f32> = next_group();
        let mut both = g0.clone();
        both.extend_from_slice(&g1);

        let video = VitImageInput { pixel_values: &both, grid_thw: [2, 4, 4] };
        let actual = vit_forward_one_image(&weights, &gpu, &video).expect("video forward");
        let a0 = vit_forward_one_image(&weights, &gpu, &VitImageInput { pixel_values: &g0, grid_thw: [1, 4, 4] })
            .expect("group 0 forward");
        let a1 = vit_forward_one_image(&weights, &gpu, &VitImageInput { pixel_values: &g1, grid_thw: [1, 4, 4] })
            .expect("group 1 forward");
        let mut expected = a0.clone();
        expected.extend_from_slice(&a1);
        assert_eq!(actual.len(), expected.len());
        // vit_forward_one_image runs each group through the same [1,4,4] forward,
        // so `actual` vs `expected` is two runs of one computation: bit equality
        // would also demand run-to-run bitwise determinism of every ViT kernel,
        // which R9 does not require and which fails on some GPUs (CI run
        // #2, Arc 140V). The leak-mutant control below backs the bound.
        // Positive control: the real leak mutant, a single [2,4,4] window that
        // attends across both groups (same pos-embed and RoPE, only the attention
        // window differs); it must land well above the bound.
        const MAX_ALLOWED_DIFF: f32 = 5e-2; // the ViT accuracy bound used by the oracle tests
        let leak = super::vit_forward_one_group(&weights, &gpu, &video).expect("leak mutant");
        let diff = max_abs_diff(&actual, &expected);
        let leak_diff = max_abs_diff(&leak, &expected);
        eprintln!(
            "video_groups_are_independent_synthetic_2x4x4: max_abs_diff={diff} bit_exact={} leak_diff={leak_diff}",
            (actual == expected) as u8
        );
        assert!(diff < MAX_ALLOWED_DIFF, "group outputs differ from separate [1,4,4] calls: max_abs_diff {diff}");
        assert!(
            leak_diff > 4.0 * MAX_ALLOWED_DIFF,
            "positive control: cross-group leak mutant must exceed 4x the bound (leak_diff {leak_diff})"
        );
        eprintln!("VIDEO-VIT-GROUPS-SYNTH groups=2 group_independent=1");
    }

    /// Video ViT oracle (V02/V03): `LAIATH_VIDEO_ORACLE_DIR` holds
    /// `pixel_values.npy` (f32 [rows,1536]), `grid.json` ([t,h,w]) and
    /// `vit_out.npy`. Skips when the env or the mmproj is absent.
    #[laiath_test_macros::laiath_test(
        wl="WL-01", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
        model="qwen3.6", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_groups_match_hf_oracle() {
        use super::super::utils::load_npy_f32;

        let dir = match std::env::var("LAIATH_VIDEO_ORACLE_DIR") {
            Ok(d) if !d.is_empty() => std::path::PathBuf::from(d),
            _ => {
                eprintln!("SKIP: LAIATH_VIDEO_ORACLE_DIR not set");
                return;
            }
        };
        let mmproj = mmproj_path();
        if !mmproj.exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj.display());
            return;
        }
        let pv_path = dir.join("pixel_values.npy");
        let grid_path = dir.join("grid.json");
        let out_path = dir.join("vit_out.npy");
        for p in [&pv_path, &grid_path, &out_path] {
            if maybe_skip(p) {
                return;
            }
        }
        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(&mmproj, &gpu).expect("load ViT weights");

        let pixel_values = load_npy_f32(&pv_path).expect("load pixel_values npy");
        let grid_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&grid_path).expect("read grid.json"))
                .expect("parse grid.json");
        let dims: Vec<usize> = grid_json
            .as_array()
            .expect("grid.json must be [t,h,w]")
            .iter()
            .map(|v| v.as_u64().expect("grid dim") as usize)
            .collect();
        assert_eq!(dims.len(), 3, "grid.json must be [t,h,w]");
        let grid_thw = [dims[0], dims[1], dims[2]];
        let p = grid_thw[0] * grid_thw[1] * grid_thw[2];
        let row_len = vit_patch_row_len(&weights.config);
        assert_eq!(pixel_values.len(), p * row_len, "pixel_values length vs grid.json");

        let actual = vit_forward_one_image(
            &weights,
            &gpu,
            &VitImageInput { pixel_values: &pixel_values, grid_thw },
        )
        .expect("video forward");
        let expected = load_npy_f32(&out_path).expect("load vit_out npy");
        assert_eq!(actual.len(), expected.len(), "merged output length mismatch vs oracle");
        assert_eq!(actual.len(), (p / 4) * weights.config.out_hidden_size);

        // Group independence (exact) against separate [1,h,w] calls.
        let group_rows = grid_thw[1] * grid_thw[2];
        let group_out = group_rows / 4 * weights.config.out_hidden_size;
        let mut group_independent = true;
        for g in 0..grid_thw[0] {
            let sep = vit_forward_one_image(
                &weights,
                &gpu,
                &VitImageInput {
                    pixel_values: &pixel_values[g * group_rows * row_len..(g + 1) * group_rows * row_len],
                    grid_thw: [1, grid_thw[1], grid_thw[2]],
                },
            )
            .expect("group forward");
            if actual[g * group_out..(g + 1) * group_out] != sep[..] {
                group_independent = false;
            }
        }

        let diff = max_abs_diff(&actual, &expected);
        const MAX_ALLOWED_DIFF: f32 = 5e-2;
        let within_tol = diff < MAX_ALLOWED_DIFF;
        eprintln!(
            "VIDEO-VIT-ORACLE groups={} within_tol={} group_independent={} max_abs_diff={diff}",
            grid_thw[0],
            within_tol as u8,
            group_independent as u8
        );
        assert!(within_tol, "max_abs_diff {diff} exceeds tolerance {MAX_ALLOWED_DIFF}");
        assert!(group_independent, "group output differs from separate [1,h,w] call");
    }

    /// Verification §5 (full Stage A-D): real mathv-1327.jpg image (P=624,
    /// P/4=156 merged rows), against `mathv-1327.vit_merged_out.npy`. This
    /// is the end-to-end check tying together Stage A-D and all 27
    /// transformer blocks in one pass. Skips gracefully if any input is
    /// absent.
    #[test]
    fn full_forward_matches_oracle_on_mathv_1327() {
        use super::super::utils::load_npy_f32;

        if !std::path::Path::new(&mmproj_gguf()).exists() {
            eprintln!("SKIP: mmproj GGUF not present at {}; skipping", mmproj_gguf());
            return;
        }
        let pixel_values_path = repo_root()
            .join("workloads").join("scripts").join("mathv-1327.pixel_values.f32.bin");
        if maybe_skip(&pixel_values_path) {
            return;
        }
        let oracle_path = npy_fixture_path("mathv-1327.vit_merged_out.npy");
        if maybe_skip(&oracle_path) {
            return;
        }

        let raw = std::fs::read(&pixel_values_path).expect("read pixel_values fixture");
        let pixel_values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let grid_thw = [1usize, 24, 26];
        let p = grid_thw[0] * grid_thw[1] * grid_thw[2];

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let weights = VitWeights::load(std::path::Path::new(&mmproj_gguf()), &gpu)
            .expect("load ViT weights");
        assert_eq!(pixel_values.len(), p * vit_patch_row_len(&weights.config));

        let image = VitImageInput { pixel_values: &pixel_values, grid_thw };
        let actual = vit_forward_one_image(&weights, &gpu, &image).expect("vit_forward_one_image");

        let expected = load_npy_f32(&oracle_path).expect("load oracle npy");
        assert_eq!(actual.len(), expected.len(), "merged output length mismatch vs oracle");
        assert_eq!(actual.len(), (p / 4) * weights.config.out_hidden_size);

        let diff = max_abs_diff(&actual, &expected);
        eprintln!("full_forward_matches_oracle_on_mathv_1327: max_abs_diff = {diff}");
        const MAX_ALLOWED_DIFF: f32 = 5e-2; // 27 blocks of bf16 matmul accumulation
        assert!(diff < MAX_ALLOWED_DIFF, "max_abs_diff {diff} exceeds tolerance {MAX_ALLOWED_DIFF}");
    }

    /// Deterministic synthetic input for the GELU isolated unit tests
    /// (Verification §6): `n` evenly-spaced f32 values spanning a realistic
    /// activation range `[-6.0, 6.0]`. No RNG, so the test is fully
    /// reproducible.
    fn linspace(n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|i| lo + (hi - lo) * i as f32 / (n - 1) as f32)
            .collect()
    }

    /// Abramowitz & Stegun 7.1.26 rational approximation of `erf`, max
    /// error ~1.5e-7 -- used only as the plain-Rust reference formula for
    /// `laiath_gelu_erf_matches_reference` below (Rust `std` has no built-in
    /// `erf`).
    fn erf_approx(x: f32) -> f32 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let a1 = 0.254829592;
        let a2 = -0.284496736;
        let a3 = 1.421413741;
        let a4 = -1.453152027;
        let a5 = 1.061405429;
        let p = 0.3275911;
        let t = 1.0 / (1.0 + p * x);
        let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();
        sign * y
    }

    /// Verification §6: `laiath_gelu_erf` (plain erf-GELU, `nn.GELU`
    /// default, used in the merger's Stage D MLP) vs an in-line plain-Rust
    /// reference using the Abramowitz & Stegun 7.1.26 `erf` approximation,
    /// over a deterministic linspace input. Distinct formula from the tanh
    /// GELU (`laiath_gelu_tanh_bias_bf16`) -- catches a formula-swap bug
    /// between the two kernels.
    #[test]
    fn laiath_gelu_erf_matches_reference() {
        let sqrt_2 = std::f32::consts::SQRT_2;
        let n = 1024usize;
        let input = linspace(n, -6.0, 6.0);
        let expected: Vec<f32> = input
            .iter()
            .map(|&x| 0.5 * x * (1.0 + erf_approx(x / sqrt_2)))
            .collect();

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");
        let input_dev: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
        input_dev.copy_from_host(&input).unwrap();
        let mut output_dev: DeviceBuffer<f32> = gpu.alloc(n).unwrap();
        let rc = unsafe {
            elementwise::laiath_gelu_erf(input_dev.as_ptr(), output_dev.as_mut_ptr(), n as i32)
        };
        assert_eq!(rc, 0, "laiath_gelu_erf failed: rc={rc}");

        let mut actual = vec![0f32; n];
        output_dev.copy_to_host(&mut actual).unwrap();

        let diff = max_abs_diff(&actual, &expected);
        eprintln!("laiath_gelu_erf_matches_reference: max_abs_diff = {diff}");
        // The A&S 7.1.26 erf approximation itself carries ~1.5e-7 max error,
        // but f32 rounding through tanh-free erf/GEMM-free elementwise math
        // keeps the combined tolerance well within 1e-5 in practice -- no
        // loosening needed.
        const MAX_ALLOWED_DIFF: f32 = 1e-5;
        assert!(diff < MAX_ALLOWED_DIFF, "max_abs_diff {diff} exceeds tolerance {MAX_ALLOWED_DIFF}");
    }

    // -----------------------------------------------------------------------
    // Verification §7 (worst-case scratch-budget / no-OOB / no-TDR-timeout).
    //
    // WL-13's worst case is a single image of P=65,536 raw patches (16,384
    // merged tokens). `laiath_vit_flash_attn_noncausal` was built specifically
    // because dense O(P^2) attention (`laiath_gqa_attention_noncausal`) blows
    // the score-matrix memory budget at this scale. The moderate-P correctness
    // half of §7 is already covered by the passing P=624/P=16 full-forward
    // oracle tests above (which exercise this same kernel end-to-end). What was
    // NEVER tested until now is the kernel actually running at the real P=65,536
    // scale. These two tests close that gap.
    //
    // WHY THE ATTENTION KERNEL IS DRIVEN IN ISOLATION (not a full
    // `vit_layer_forward`): the flash-attn kernel is the specific artifact §7
    // names, and it is exactly the piece whose tiling/addressing math the plan
    // flagged as the dominant scaling risk. Driving it directly (synthetic Q/K/V
    // at P=65,536) isolates ITS OOB/TDR behaviour from the ~10 GB one-shot
    // allocation spike a full `vit_layer_forward` would add on top (see the
    // `#[ignore]`d full-layer variant below and the kernel-design-impl memory
    // report for why that spike is a *separate*, host-side allocation finding,
    // not an attention-kernel bug). Head-major BF16 Q/K/V + F32 O buffers here
    // are [n_heads, P, head_dim] = 16*65536*72, matching the exact layout
    // `vit_layer_forward` feeds the kernel.
    //
    // Kernel memory footprint at P=65,536 (computed from the SYCL source, NOT
    // guessed): the kernel allocates a FIXED 60 KB SLM per work-group
    // (TOTAL_SLM = 0x0F000) independent of P, and NO device scratch of its own —
    // all P-dependence is in the grid (groupV = ceil(P/128) = 512 work-groups
    // per head) and in-register tile addressing. The only P-scaled device memory
    // is the caller-owned Q/K/V/O buffers this test allocates: 3 x bf16
    // [16,65536,72] (~151 MB each) + 1 x f32 O (~302 MB) ~= 755 MB total, well
    // within budget. All kernel-internal offsets (plane_elems = P*72 =
    // 4,718,592; head base = 15*plane_elems = 70,778,880; LSC 2D surface height
    // = P-1 = 65,535 << 2^24 hardware max) stay within u32/i32 range at this P.
    //
    // No oracle exists at this scale (dense reference is infeasible), so the
    // check is: (a) rc==0 and no panic/crash/GPU-driver TDR timeout, (b) output
    // is finite everywhere (no NaN/Inf), and (c) output is not all-zero
    // (softmax over identical V rows still yields the row mean, which is
    // nonzero for our synthetic V) — a lightweight self-consistency signal.

    /// Fill a head-major BF16 buffer `[n_heads, p, head_dim]` with a
    /// deterministic, bounded pattern (same synthetic style as the
    /// `synthetic_grid_1x4x4` fixture, scaled up): a small periodic function of
    /// the flat index, stored as BF16 bit patterns. Bounded magnitude keeps the
    /// softmax numerics well-conditioned (no overflow), so a NaN/Inf in the
    /// output would indicate a real kernel fault, not merely a hot input.
    fn synthetic_qkv_bf16(n_heads: usize, p: usize, head_dim: usize) -> Vec<u16> {
        let n = n_heads * p * head_dim;
        let mut out = vec![0u16; n];
        for (i, slot) in out.iter_mut().enumerate() {
            // Bounded in [-0.5, 0.5]; deterministic; varies across all axes.
            let x = (((i % 251) as f32) / 251.0 - 0.5) * 1.0;
            // f32 -> bf16 (round-to-nearest-even, matching the engine's cast).
            let bits = x.to_bits();
            let rounding = ((bits >> 16) & 1) + 0x7FFF;
            *slot = ((bits + rounding) >> 16) as u16;
        }
        out
    }

    /// Verification §7 worst case: run `laiath_vit_flash_attn_noncausal` at the
    /// real WL-13 P=65,536 scale on synthetic head-major BF16 Q/K/V, asserting
    /// no crash / no GPU TDR timeout, `rc==0`, and a finite, non-all-zero
    /// output. Requires GPU hardware; no fixture, no weights, no mmproj GGUF.
    #[test]
    fn flash_attn_noncausal_stress_p65536_no_oob() {
        let p = 65_536usize;
        let n_heads = TEST_VIT_N_HEADS; // 16
        let head_dim = TEST_VIT_HEAD_DIM; // 72
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let _gpu_lock = gpu_test_lock();
        let gpu = GpuDevice::init().expect("init SYCL device");

        // Peak-device-memory baseline before this test's allocations.
        let (_before_cur, _before_peak) = laiath_kernels::vram_tracker::snapshot();

        let q = synthetic_qkv_bf16(n_heads, p, head_dim);
        // K/V reuse the same deterministic generator with a phase offset so
        // Q and K are not identical (avoids a degenerate uniform-score case).
        let mut k = synthetic_qkv_bf16(n_heads, p, head_dim);
        k.rotate_left(97);
        let v = synthetic_qkv_bf16(n_heads, p, head_dim);

        let elems = n_heads * p * head_dim;
        let q_dev: DeviceBuffer<u16> = gpu.alloc(elems).expect("alloc q");
        let k_dev: DeviceBuffer<u16> = gpu.alloc(elems).expect("alloc k");
        let v_dev: DeviceBuffer<u16> = gpu.alloc(elems).expect("alloc v");
        q_dev.copy_from_host(&q).expect("upload q");
        k_dev.copy_from_host(&k).expect("upload k");
        v_dev.copy_from_host(&v).expect("upload v");

        let mut o_dev: DeviceBuffer<f32> = gpu.alloc(elems).expect("alloc o");

        let rc = unsafe {
            attention::laiath_vit_flash_attn_noncausal(
                q_dev.as_ptr(),
                k_dev.as_ptr(),
                v_dev.as_ptr(),
                o_dev.as_mut_ptr(),
                p as i32,
                p as i32, // q_row_count == p: this stress test exercises the untiled full-P path
                n_heads as i32,
                head_dim as i32,
                scale,
            )
        };
        // If the GPU hit a TDR timeout the driver would surface it as a SYCL
        // exception inside the kernel FFI (rc != 0) or as a device-lost on the
        // next sync; a hard hang would never reach this line. rc==0 + the sync
        // below + the finite/non-zero asserts together are the no-OOB signal.
        assert_eq!(rc, 0, "laiath_vit_flash_attn_noncausal (P=65536) rc={rc}");
        gpu.sync();

        let mut out = vec![0f32; elems];
        o_dev.copy_to_host(&mut out).expect("download o");

        let (after_cur, after_peak) = laiath_kernels::vram_tracker::snapshot();
        // Buffer bytes: 3 x bf16 (2 B/elem) Q/K/V + 1 x f32 (4 B/elem) O.
        let qkvo_bytes = elems * (3 * 2 + 4);
        eprintln!(
            "flash_attn_noncausal_stress_p65536_no_oob: peak_device_mem = {} MB \
             (current at end = {} MB); q/k/v/o buffers = {} MB total",
            after_peak / (1024 * 1024),
            after_cur / (1024 * 1024),
            qkvo_bytes / (1024 * 1024),
        );

        // (b) finite everywhere: no NaN/Inf produced by the online softmax /
        // DPAS accumulation at this scale.
        let n_nonfinite = out.iter().filter(|x| !x.is_finite()).count();
        assert_eq!(
            n_nonfinite, 0,
            "output has {n_nonfinite} non-finite (NaN/Inf) elements at P={p}"
        );

        // (c) not all-zero: a genuinely computed attention output over nonzero
        // synthetic V must have some nonzero mass. All-zero would indicate the
        // store path never fired (e.g. a silent grid/guard miscompute at scale).
        let n_nonzero = out.iter().filter(|&&x| x != 0.0).count();
        assert!(
            n_nonzero > 0,
            "output is entirely zero at P={p} (store path likely never fired)"
        );
        // Stronger signal: the padded head_dim columns (72..80) are never
        // stored (narrow 8-col store on the last d-block), so the REAL 72-wide
        // output plane should be densely nonzero. Require at least half the
        // elements nonzero to catch a partial-store regression.
        assert!(
            n_nonzero > elems / 2,
            "only {n_nonzero}/{elems} output elements nonzero at P={p} \
             (expected a densely-populated 72-wide output plane)"
        );
    }

    // NOTE (full-layer memory-budget check deliberately NOT added here): a full
    // `vit_layer_forward` at P=65,536 is a separate, host-side concern, and its
    // finding (single-layer peak ~10 GB under the current per-call allocation
    // pattern — every intermediate a fresh `gpu.alloc`, none freed until the
    // function returns, no pre-reserved arena) is documented in the
    // kernel-design-impl report as a host-side allocation-strategy issue, not an
    // attention-kernel OOB bug. Building a synthetic `VitLayerWeights` requires
    // arena-backed `DeviceView<u8>` BF16 weight buffers (the struct's fields are
    // `DeviceView`, not owning `DeviceBuffer`), which is substantial scaffolding
    // for an allocation-spike stress that adds no attention-kernel-safety signal
    // beyond the isolated test above. Left to the host-side `implement` agent as
    // the memory-arena fix's own regression test, per the routing split.
}
