// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! M-RoPE (multi-axis rotary position embedding) position-id computation
//! for Qwen3.5/3.6-VL, Phase 3 of the image-support epic.
//!
//! Qwen3.5 MoE `get_rope_index` / `get_vision_position_ids`
//! (`transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py:1455-1602`,
//! transformers 5.5.4). Pure host-side logic — no GPU dependency — so it
//! is unconditionally compiled (not `#[cfg(feature = "sycl")]`) and
//! unit-testable without the sycl toolchain.
//!
//! Scope: images via [`compute_mrope_position_ids`]; video via
//! [`compute_mrope_position_ids_vision`] (one `(1,h,w)` grid per temporal
//! group, runs of any listed vision token id).
//!
//! Behavior with no image present (`image_grid_thw = None` or empty):
//! all three axes equal today's flat `0..seq_len` — bit-identical to the
//! pre-M-RoPE 1D position scheme. This is the regression guard: every
//! current call site passes `None` (no live image request exists yet),
//! so today's forward passes are byte-identical after this change.

/// Phase 5d (vision-support epic) — everything a cold prefill call needs to
/// splice one image's ViT embeddings into the token-embedding buffer AND
/// compute the correct M-RoPE axes for the same request, bundled into one
/// small struct so both consumers (the `compute_mrope_position_ids` call and
/// the post-embed-lookup splice in `prefill_with_cache_qwen`) can be threaded
/// down through the prefill call chain via a single new `Option<_>`
/// parameter. Mirrors `laiath_engine::state::PendingImageSplice` (the
/// admission-time struct Phase 5c stashed on `RequestSlot`) but lives here
/// (engine-base) since `laiath-engine`'s struct isn't visible to
/// `laiath-engine-base`. Field values are copied straight across at the
/// `state.rs` call sites that have images; every other call site passes an
/// empty slice.
///
/// `Clone` (added for the legacy MTP-bypass Gap A fix,
/// `generate_speculative_soa`): lets that call site clone each per-image
/// splice into whichever cold-prefill chunk(s) it overlaps (issue #1059's
/// `intersect_chunk` / `owned_images.to_vec()`), without fighting move
/// semantics on a slice consumed by value downstream. No
/// longer `Copy` (ViT embedding cache, 2026-07): `cached_embedding` below
/// is an owned `Option<Arc<Vec<f32>>>`, which isn't `Copy`.
#[derive(Clone)]
pub struct PendingVitSplice<'a> {
    /// The vision-tower weights to run the ViT forward against. `#[cfg(sycl)]`
    /// only (like `vit_forward`/`vit::VitWeights` themselves) — this module
    /// (`mrope.rs`) is otherwise sycl-independent, so the field is gated
    /// rather than gating the whole struct, keeping
    /// `compute_mrope_position_ids`'s test-only callers (no sycl feature)
    /// unaffected.
    #[cfg(feature = "sycl")]
    pub vit_weights: &'a crate::model::vit::VitWeights,
    #[cfg(not(feature = "sycl"))]
    pub _phantom: std::marker::PhantomData<&'a ()>,
    /// Raw preprocessed pixel patches, `[p, VIT_PATCH_ROW_LEN]` row-major f32
    /// (`p = grid_t*grid_h*grid_w`) — passed straight to
    /// `vit_forward::VitImageInput::pixel_values`.
    pub pixel_values: &'a [f32],
    /// Pre-merge patch-grid size `[t, h, w]` — passed to both
    /// `vit_forward::VitImageInput::grid_thw` and (widened to
    /// `(u32,u32,u32)`) `compute_mrope_position_ids`'s `image_grid_thw`.
    pub image_grid_thw: [usize; 3],
    /// Chunk-relative destination offset (Phase B, chunk-straddling image
    /// splice): index into THIS chunk's output buffer where the overlap
    /// between the image's absolute splice span and this chunk starts.
    /// No longer an absolute prompt position — see
    /// [`image_chunk_intersection`].
    pub splice_start: usize,
    /// Chunk-relative overlap length: number of image rows that land in
    /// THIS chunk (may be less than the image's full row count when the
    /// image straddles a chunk boundary). No longer the full image-token
    /// run length — see [`full_splice_len`](Self::full_splice_len) for
    /// that and [`image_chunk_intersection`].
    pub splice_len: usize,
    /// Total image-token run length (`n_merged =
    /// t*(h/spatial_merge_size)*(w/spatial_merge_size)`), i.e. the full
    /// ViT output row count for this image, used to assert the ViT
    /// forward's (or cached) output length regardless of how much of it
    /// lands in this chunk.
    pub full_splice_len: usize,
    /// Source-row offset into the FULL ViT output (`vit_out`) where this
    /// chunk's overlap slice begins. `0` when the image starts inside (or
    /// at the start of) this chunk; positive when the image started in an
    /// earlier chunk and this chunk only sees a later row range. See
    /// [`image_chunk_intersection`].
    pub embedding_row_offset: usize,
    /// ViT embedding cache (2026-07). `Some` = cache HIT: the already
    /// -computed full merged ViT output (`full_splice_len * hidden_size`
    /// f32s) for this exact image, reused verbatim by the prefill
    /// vit-splice block instead of running
    /// `vit_forward::vit_forward_one_image`. `None` = cache MISS: prefill
    /// runs the ViT forward as before. `Arc`-wrapped (issue #1059, N-image
    /// and cross-chunk MTP-bypass support) so a HIT is a cheap refcount bump
    /// instead of a full `Vec<f32>` deep copy — the same computed embedding
    /// is shared across every later chunk that touches this image's tail
    /// rows. Mirrors
    /// `laiath_engine::state::PendingImageSplice::cached_embedding`.
    pub cached_embedding: Option<std::sync::Arc<Vec<f32>>>,
    /// Index of this image's `PendingImageSplice` within the request's
    /// `pending_images` list (Phase B). Used to key the
    /// `computed_embeddings` write-back after a cache-MISS ViT forward, so
    /// the newly computed embedding can be stashed back onto the correct
    /// `PendingImageSplice` for reuse by later chunks.
    pub image_index: usize,
    /// Content-addressed image hash (issue #1417 Track A — vision
    /// prefix-cache). Copied straight from `PendingImageSplice::image_hash`
    /// so the call site can key a `VitOutputCache::release` after this
    /// chunk's prefill call returns (the splice that consumed the cache's
    /// `Arc` reservation is done by then), without needing to re-borrow
    /// `pending_images` (already consumed/moved by that point at several
    /// call sites).
    pub image_hash: u128,
}

/// FNV-1a 64 hash of each `hidden`-wide row of `src`, over the row's
/// `f32::to_bits().to_le_bytes()` (bit-exact). Diagnostic helper for the
/// `vit_splice_rows` trace (`LAIATH_TRACE_SPLICE_ROWS`). Trailing values
/// that do not fill a row are ignored; `hidden == 0` yields no rows.
pub fn splice_row_hashes(src: &[f32], hidden: usize) -> Vec<u64> {
    if hidden == 0 {
        return Vec::new();
    }
    src.chunks_exact(hidden)
        .map(|row| {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for v in row {
                for b in v.to_bits().to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            h
        })
        .collect()
}

/// Each hash as 16 lowercase hex digits, comma-joined, no spaces.
pub fn hex_hashes(hashes: &[u64]) -> String {
    hashes.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(",")
}

/// `t:h:w` per row, comma-joined, no spaces. Mismatched axis lengths are a
/// `debug_assert` failure; in release the shortest axis bounds the output.
pub fn mrope_triples(t: &[i32], h: &[i32], w: &[i32]) -> String {
    debug_assert!(t.len() == h.len() && h.len() == w.len(), "mrope_triples: axis length mismatch");
    t.iter()
        .zip(h)
        .zip(w)
        .map(|((t, h), w)| format!("{t}:{h}:{w}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Intersect one image's ABSOLUTE splice span (`[splice_start_abs,
/// splice_start_abs+splice_len)` in the fully expanded prompt) with one
/// chunk's ABSOLUTE token range (`[chunk_start_abs,
/// chunk_start_abs+chunk_len)`), Phase B (chunk-straddling image splice).
///
/// Returns `None` when the two ranges don't overlap (this chunk doesn't
/// touch the image at all). Otherwise returns
/// `(chunk_relative_start, embedding_row_offset, overlap_len)`:
/// - `chunk_relative_start` — offset into THIS chunk's output buffer where
///   the overlap begins (`overlap_start - chunk_start_abs`).
/// - `embedding_row_offset` — offset into the image's FULL ViT output
///   where the overlap's source rows begin (`overlap_start -
///   splice_start_abs`).
/// - `overlap_len` — number of rows in the overlap.
pub fn image_chunk_intersection(
    splice_start_abs: usize,
    splice_len: usize,
    chunk_start_abs: usize,
    chunk_len: usize,
) -> Option<(usize, usize, usize)> {
    let overlap_start = splice_start_abs.max(chunk_start_abs);
    let overlap_end = (splice_start_abs + splice_len).min(chunk_start_abs + chunk_len);
    if overlap_start >= overlap_end {
        return None;
    }
    let chunk_relative_start = overlap_start - chunk_start_abs;
    let embedding_row_offset = overlap_start - splice_start_abs;
    let overlap_len = overlap_end - overlap_start;
    Some((chunk_relative_start, embedding_row_offset, overlap_len))
}

/// Rows `[lo, hi)` of a 3-axis M-RoPE position table, one slice per axis. The per-chunk slice of a prefill
/// that builds the table once (Qwen4Moe vision prefill): an image span that straddles a chunk edge keeps the
/// positions the whole-prompt table gave it.
pub fn mrope_chunk_slice(table: &[Vec<i32>; 3], lo: usize, hi: usize) -> Result<[&[i32]; 3], String> {
    if lo > hi || table.iter().any(|a| hi > a.len()) {
        return Err(format!("mrope_chunk_slice: range [{lo}, {hi}) outside table of {} rows", table[0].len()));
    }
    Ok([&table[0][lo..hi], &table[1][lo..hi], &table[2][lo..hi]])
}

/// Compute the 3-axis (temporal, height, width) M-RoPE position ids for one
/// sequence of `input_ids`.
///
/// Mirrors `get_rope_index`: walks `input_ids`, splitting it into
/// contiguous runs of "text" (any token != `image_token_id`) and "image"
/// (a maximal run of `image_token_id` tokens). Each text run advances all
/// three axes by `arange(len) + current_pos`. Each image run consumes one
/// entry of `image_grid_thw` (in order) and emits the vision position ids
/// per [`vision_position_ids`], then advances `current_pos` by
/// `max(grid_h, grid_w) / spatial_merge_size`.
///
/// `image_grid_thw` entries are `(t, h, w)` **pre-merge** patch-grid sizes
/// (i.e. before dividing by `spatial_merge_size`), matching the HF
/// `image_grid_thw` tensor convention. The number of image tokens in the
/// matching run of `input_ids` must equal
/// `t * (h / spatial_merge_size) * (w / spatial_merge_size)` (asserted).
///
/// When `image_grid_thw` is `None` or empty, returns three identical
/// `0..input_ids.len()` copies — bit-identical to today's flat 1D scheme
/// (the regression guard: every existing call site passes `None`).
///
/// Image-only entry point: delegates to
/// [`compute_mrope_position_ids_vision`] with `[image_token_id]`. Video
/// input uses the vision variant with both ids.
pub fn compute_mrope_position_ids(
    input_ids: &[u32],
    image_grid_thw: Option<&[(u32, u32, u32)]>,
    image_token_id: u32,
    spatial_merge_size: u32,
) -> Result<[Vec<i32>; 3], String> {
    compute_mrope_position_ids_vision(
        input_ids,
        image_grid_thw,
        &[image_token_id],
        spatial_merge_size,
    )
}

/// Like [`compute_mrope_position_ids`], but a vision run is a maximal run of
/// ONE id in `vision_token_ids` (an adjacent run of a different member id
/// starts a new run); each run is one vision run consuming the next `grids` entry in
/// token order. A video is given as one `(1,h,w)` grid per temporal group
/// (each group is its own `<|video_pad|>` run, separated by the timestamp
/// text, which gets normal text positions), matching HF `get_rope_index`
/// on a video whose `video_grid_thw` is split per frame group.
pub fn compute_mrope_position_ids_vision(
    input_ids: &[u32],
    image_grid_thw: Option<&[(u32, u32, u32)]>,
    vision_token_ids: &[u32],
    spatial_merge_size: u32,
) -> Result<[Vec<i32>; 3], String> {
    let is_vision = |id: u32| vision_token_ids.contains(&id);
    let seq_len = input_ids.len();

    let grids = match image_grid_thw {
        Some(g) if !g.is_empty() => g,
        _ => {
            // No image present: identity 1D positions on all 3 axes.
            let axis: Vec<i32> = (0..seq_len as i32).collect();
            return Ok([axis.clone(), axis.clone(), axis]);
        }
    };

    let mut axis_t: Vec<i32> = Vec::with_capacity(seq_len);
    let mut axis_h: Vec<i32> = Vec::with_capacity(seq_len);
    let mut axis_w: Vec<i32> = Vec::with_capacity(seq_len);

    let mut current_pos: i64 = 0;
    let mut grid_idx = 0usize;
    let mut i = 0usize;
    while i < seq_len {
        if is_vision(input_ids[i]) {
            // Contiguous run of vision tokens -> one grid_thw entry.
            let start = i;
            let run_id = input_ids[start];
            while i < seq_len && input_ids[i] == run_id {
                i += 1;
            }
            let run_len = i - start;

            let &(t, h, w) = match grids.get(grid_idx) {
                Some(g) => g,
                None => {
                    return Err(format!(
                        "compute_mrope_position_ids: image run at [{start}, {i}) has no \
                         matching image_grid_thw entry (grid_idx={grid_idx}, {} entries \
                         provided)",
                        grids.len()
                    ));
                }
            };
            grid_idx += 1;

            let (t_pos, h_pos, w_pos) =
                vision_position_ids(current_pos, t, h, w, spatial_merge_size);
            if t_pos.len() != run_len {
                return Err(format!(
                    "compute_mrope_position_ids: image run length {run_len} != grid_thw \
                     ({t},{h},{w}) merged token count {} (spatial_merge_size={spatial_merge_size})",
                    t_pos.len(),
                ));
            }
            axis_t.extend(t_pos);
            axis_h.extend(h_pos);
            axis_w.extend(w_pos);

            current_pos += (h.max(w) / spatial_merge_size) as i64;
        } else {
            // Contiguous run of text tokens.
            let start = i;
            while i < seq_len && !is_vision(input_ids[i]) {
                i += 1;
            }
            let run_len = i - start;
            for k in 0..run_len {
                let p = current_pos + k as i64;
                axis_t.push(p as i32);
                axis_h.push(p as i32);
                axis_w.push(p as i32);
            }
            current_pos += run_len as i64;
        }
    }

    Ok([axis_t, axis_h, axis_w])
}

/// `get_vision_position_ids` (`temp_merge_size = 1`; video groups use `t = 1`,
/// `time_interval = 1`, matching the one call site in `get_rope_index`).
///
/// `grid_thw` is the pre-merge `(t, h, w)` patch-grid size;
/// `spatial_merge_size` divides `h` and `w` only (not `t`). Returns
/// `(temporal, height, width)` position-id vectors, each of length
/// `t * (h/spatial_merge_size) * (w/spatial_merge_size)`, offset by
/// `start_position`.
fn vision_position_ids(
    start_position: i64,
    t: u32,
    h: u32,
    w: u32,
    spatial_merge_size: u32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let llm_grid_t = t; // temp_merge_size = 1 (images only)
    let llm_grid_h = h / spatial_merge_size;
    let llm_grid_w = w / spatial_merge_size;

    let image_seq_length = (llm_grid_h * llm_grid_w * llm_grid_t) as usize;
    let mut position_width = Vec::with_capacity(image_seq_length);
    let mut position_height = Vec::with_capacity(image_seq_length);
    let position_temporal = vec![start_position as i32; image_seq_length];

    // position_width = arange(start, start+llm_grid_w).repeat(llm_grid_h * llm_grid_t)
    for _ in 0..(llm_grid_h * llm_grid_t) {
        for x in 0..llm_grid_w {
            position_width.push((start_position + x as i64) as i32);
        }
    }
    // position_height = arange(start, start+llm_grid_h).repeat_interleave(llm_grid_w * llm_grid_t)
    for y in 0..llm_grid_h {
        for _ in 0..(llm_grid_w * llm_grid_t) {
            position_height.push((start_position + y as i64) as i32);
        }
    }

    (position_temporal, position_height, position_width)
}

/// Compute `session.mrope_position_delta` from the FULL 3-axis M-RoPE
/// position table for the entire (expanded) prompt, Phase B (chunk-
/// straddling image splice) bugfix.
///
/// `mrope_position_delta` is write-once, set during chunk 1 of chunked
/// prefill (`prefill_with_cache_qwen`) and never recomputed by later chunks
/// (`prefill_from_pos_qwen`). It must therefore be derived from the FULL
/// table (`full_positions`, covering the whole prompt) — NOT from chunk 1's
/// own slice — otherwise a high-water-mark (image H/W axis, or later text
/// positions) that falls outside chunk 1 is missed and every decode-time
/// RoPE position for the rest of the request is corrupted (decode uses
/// `pos + mrope_position_delta`).
///
/// Mirrors transformers' `rope_deltas`:
/// `delta = (max_axis_value_over_full_prompt + 1) - full_prompt_len`.
pub fn mrope_position_delta_from_full_table(full_positions: &[Vec<i32>; 3]) -> i64 {
    let full_prompt_len = full_positions[0].len();
    let global_max_axis_pos = full_positions.iter()
        .flat_map(|axis| axis.iter().copied())
        .max()
        .unwrap_or(-1);
    (global_max_axis_pos as i64 + 1) - full_prompt_len as i64
}

/// `session.mrope_position_delta` for a prefill that does NOT start at
/// position 0 (`prefill_from_pos_qwen`). A cold chunked prefill sets the
/// delta in chunk 1 (`prefill_with_cache_qwen`); a radix-hit replay starts at
/// `snap_pos > 0` and never runs chunk 1, so the delta stayed 0 and every
/// decode RoPE position (`pos + delta`) of a vision request was off by the
/// whole delta after a replay (V08: replay prefill bit-exact, decode
/// diverges from token 1). A delta already set (chunk 1 ran, or DropKV moved
/// it) is kept; with a table and delta 0 the full-table delta is derived,
/// the same value chunk 1 would have set. No table (text-only): unchanged.
pub fn resume_mrope_delta(current_delta: i64, full_positions: Option<&[Vec<i32>; 3]>) -> i64 {
    match full_positions {
        Some(p) if current_delta == 0 => mrope_position_delta_from_full_table(p),
        _ => current_delta,
    }
}

/// Derive the 32-slot `axis_of_slot` lookup table from `mrope_section`
/// (interleaved M-RoPE axis assignment per frequency slot).
///
/// `apply_interleaved_mrope`
/// (`modeling_qwen3_5_moe.py:158-173`): frequency slot layout starts as
/// all-T (axis 0), then H (axis 1) overwrites slots
/// `1, 4, 7, ..., mrope_section[1]*3 - 2`, and W (axis 2) overwrites slots
/// `2, 5, 8, ..., mrope_section[2]*3 - 1`. Consumed host-side for testing;
/// the kernel-side lookup table (`mrope_axis_of_slot` in
/// `element_wise.cpp`) mirrors this logic.
///
/// For `mrope_section = [11, 11, 10]` (Qwen3.5/3.6-VL, `11+11+10 == 32`
/// frequency slots) this yields `[0,1,2,0,1,2,...,0,1]` (32 entries; slot
/// 30 -> T, slot 31 -> H, since the W axis runs out at slot 30).
pub fn axis_of_slot(mrope_section: [usize; 3]) -> Vec<u8> {
    let n_slots = mrope_section.iter().sum();
    let mut axis = vec![0u8; n_slots]; // default: T (axis 0)
    for (dim, offset) in [(1usize, 1usize), (2usize, 2usize)] {
        let length = mrope_section[dim] * 3;
        let mut idx = offset;
        while idx < length {
            axis[idx] = dim as u8;
            idx += 3;
        }
    }
    axis
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a_row(row: &[f32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for v in row {
            for b in v.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_rows_distinct_and_identical() {
        let src = [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let h = splice_row_hashes(&src, 4);
        assert_eq!(h.len(), 3);
        assert_eq!(h[0], h[1]);
        assert_ne!(h[0], h[2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_rows_matches_byte_definition() {
        let row = [1.5f32, -2.25, 0.0, 1e-3];
        assert_eq!(splice_row_hashes(&row, 4), vec![fnv1a_row(&row)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_rows_signed_zero_differs() {
        let h = splice_row_hashes(&[-0.0f32, 1.0, 0.0, 1.0], 2);
        assert_ne!(h[0], h[1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_rows_hex_hashes_and_image_hash_width() {
        assert_eq!(hex_hashes(&[1, u64::MAX]), "0000000000000001,ffffffffffffffff");
        assert_eq!(format!("{:032x}", 1u128).len(), 32);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_rows_mrope_triples() {
        assert_eq!(mrope_triples(&[4, 4], &[5, 5], &[6, 7]), "4:5:6,4:5:7");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[should_panic]
    #[cfg(debug_assertions)]
    fn splice_rows_mrope_triples_mismatch_asserts() {
        let _ = mrope_triples(&[1, 2], &[1], &[1, 2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn splice_rows_empty() {
        assert!(splice_row_hashes(&[], 4).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_groups_with_timestamp_text_between() {
        let v = 248_057u32;
        let ids: Vec<u32> = vec![10, v, v, v, v, 11, 12, v, v, v, v, 13];
        let grids = [(1u32, 4, 4), (1, 4, 4)];
        let [t, h, w] =
            compute_mrope_position_ids_vision(&ids, Some(&grids), &[248_056, v], 2).unwrap();
        assert_eq!(t, vec![0, 1, 1, 1, 1, 3, 4, 5, 5, 5, 5, 7]);
        assert_eq!(h, vec![0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7]);
        assert_eq!(w, vec![0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resume_mrope_delta_video_table_equals_full_table() {
        // A radix-hit replay of a video request (snap_pos > 0, delta 0) must derive
        // the same delta chunk 1 of a cold prefill would have set.
        let v = 248_057u32;
        let ids: Vec<u32> = vec![10, v, v, v, v, 11, 12, v, v, v, v, 13];
        let grids = [(1u32, 4, 4), (1, 4, 4)];
        let table =
            compute_mrope_position_ids_vision(&ids, Some(&grids), &[248_056, v], 2).unwrap();
        let full = mrope_position_delta_from_full_table(&table);
        assert_ne!(full, 0, "a video table has a non-zero delta");
        assert_eq!(resume_mrope_delta(0, Some(&table)), full);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mixed_image_then_video_order() {
        let (img, vid) = (248_056u32, 248_057u32);
        let ids: Vec<u32> = vec![img, img, img, img, 9, vid, vid, vid, vid];
        let grids = [(1u32, 4, 4), (1, 4, 4)];
        let [t, h, w] =
            compute_mrope_position_ids_vision(&ids, Some(&grids), &[img, vid], 2).unwrap();
        assert_eq!(t, vec![0, 0, 0, 0, 2, 3, 3, 3, 3]);
        assert_eq!(h, vec![0, 0, 1, 1, 2, 3, 3, 4, 4]);
        assert_eq!(w, vec![0, 1, 0, 1, 2, 3, 4, 3, 4]);
        // A video id is not a vision run for the image-only delegate.
        assert!(compute_mrope_position_ids(&ids, Some(&grids[..1]), img, 2).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn adjacent_runs_of_different_ids_are_two_runs() {
        let (img, vid) = (248_056u32, 248_057u32);
        let ids: Vec<u32> = vec![img, img, img, img, vid, vid, vid, vid];
        let grids = [(1u32, 4, 4), (1, 4, 4)];
        let [t, _h, _w] =
            compute_mrope_position_ids_vision(&ids, Some(&grids), &[img, vid], 2).unwrap();
        // First run starts at 0, second run starts at max(h,w)/merge = 2.
        assert_eq!(t, vec![0, 0, 0, 0, 2, 2, 2, 2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn delegate_equals_vision_fn_on_image_only_input() {
        let img = 248_056u32;
        let ids: Vec<u32> = vec![1, 2, img, img, img, img, img, img, 3, img, img, img, img];
        let grids = [(1u32, 4, 6), (1, 4, 4)];
        let a = compute_mrope_position_ids(&ids, Some(&grids), img, 2).unwrap();
        let b = compute_mrope_position_ids_vision(&ids, Some(&grids), &[img], 2).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn no_image_is_identity_1d() {
        let ids: Vec<u32> = (100..110).collect();
        let [t, h, w] = compute_mrope_position_ids(&ids, None, 248056, 2).unwrap();
        let expected: Vec<i32> = (0..10).collect();
        assert_eq!(t, expected);
        assert_eq!(h, expected);
        assert_eq!(w, expected);
    }

    #[test]
    fn empty_image_grid_is_identity_1d() {
        let ids: Vec<u32> = (0..5).collect();
        let [t, h, w] = compute_mrope_position_ids(&ids, Some(&[]), 248056, 2).unwrap();
        let expected: Vec<i32> = (0..5).collect();
        assert_eq!(t, expected);
        assert_eq!(h, expected);
        assert_eq!(w, expected);
    }

    #[test]
    fn missing_grid_thw_entry_returns_err_not_panic() {
        // Two SEPARATE image runs (split by a text token) but only one
        // grid_thw entry: the second run's lookup used to panic!() on the
        // missing entry; must now return a graceful Err.
        let image_token_id = 248_056u32;
        let ids: Vec<u32> = [
            image_token_id, image_token_id, 9u32, image_token_id, image_token_id,
        ].to_vec();
        // merged token count = t * (h/merge) * (w/merge) = 1*2*1 = 2, so the
        // first run matches cleanly and the second run's missing entry is
        // what triggers the error.
        let grid_thw = [(1u32, 4, 2)];
        let err = compute_mrope_position_ids(&ids, Some(&grid_thw), image_token_id, 2)
            .unwrap_err();
        assert!(err.contains("no matching image_grid_thw entry"), "got: {err}");
    }

    #[test]
    fn grid_thw_run_len_mismatch_returns_err_not_panic() {
        // grid_thw merged token count (1*1*1=1) doesn't match the actual
        // image run length (2 tokens) — used to assert_eq!()/panic; must
        // now return a graceful Err.
        let image_token_id = 248_056u32;
        let ids: Vec<u32> = [1u32, image_token_id, image_token_id].to_vec();
        let grid_thw = [(1u32, 1, 1)];
        let err = compute_mrope_position_ids(&ids, Some(&grid_thw), image_token_id, 2)
            .unwrap_err();
        assert!(err.contains("!= grid_thw"), "got: {err}");
    }

    #[test]
    fn image_chunk_intersection_wholly_inside() {
        // Image spans [10, 20) inside chunk [0, 30).
        let r = image_chunk_intersection(10, 10, 0, 30);
        assert_eq!(r, Some((10, 0, 10)));
    }

    #[test]
    fn image_chunk_intersection_straddle_left() {
        // Image spans [5, 25) but chunk starts at 10 (started in an
        // earlier chunk, continues into this one): overlap [10, 25).
        let r = image_chunk_intersection(5, 20, 10, 20);
        // overlap_start=10, overlap_end=min(25,30)=25 -> len 15
        // chunk_relative_start = 10-10 = 0
        // embedding_row_offset = 10-5 = 5
        assert_eq!(r, Some((0, 5, 15)));
    }

    #[test]
    fn image_chunk_intersection_straddle_right() {
        // Image spans [15, 35) starting inside chunk [0, 20), extends past
        // the chunk end: overlap [15, 20).
        let r = image_chunk_intersection(15, 20, 0, 20);
        assert_eq!(r, Some((15, 0, 5)));
    }

    #[test]
    fn image_chunk_intersection_disjoint() {
        // Image spans [0, 10), chunk starts at 20: no overlap.
        let r = image_chunk_intersection(0, 10, 20, 10);
        assert_eq!(r, None);
    }

    #[test]
    fn mrope_delta_uses_full_table_not_chunk1_slice() {
        // Chunk-straddle scenario: a "boxy" (non-degenerate H/W) image
        // straddles the chunk 1 / chunk 2 boundary. 2 text tokens, then a
        // 1x4x4 image (spatial_merge_size=2 -> merged grid 1x2x2 = 4 image
        // tokens; H/W axes advance only 2 positions per 4 emitted tokens,
        // since `current_pos += max(llm_grid_h, llm_grid_w)`, not
        // `run_len`). Chunk 1 sees the 2 text tokens + the image's first 2
        // tokens only; chunk 2 continues with the image's remaining 2
        // tokens (no trailing text). Full-table max axis value (3) is
        // reached only once the WHOLE image is accounted for, and
        // `full_prompt_len` (6) is likewise only correct over the whole
        // table — so `(chunk1_max + 1) - chunk1_len` (the buggy, chunk-1-
        // only computation) diverges from `(global_max + 1) - full_len`
        // (the fixed, full-table computation).
        let image_token_id = 248_056u32;
        let chunk1_ids: Vec<u32> = [1u32, 2]
            .into_iter()
            .chain(std::iter::repeat_n(image_token_id, 2))
            .collect();
        let full_ids: Vec<u32> = chunk1_ids.iter().copied()
            .chain(std::iter::repeat_n(image_token_id, 2))
            .collect();
        let grid_thw = [(1u32, 4, 4)]; // merged: 1*2*2 = 4 image tokens

        let chunk1_len = chunk1_ids.len();
        let full_len = full_ids.len();

        let full_positions = compute_mrope_position_ids(
            &full_ids, Some(&grid_thw), image_token_id, 2,
        ).unwrap();

        // BUGGY (pre-fix) computation: slice to chunk 1 only.
        let chunk1_max = full_positions.iter()
            .flat_map(|axis| axis[..chunk1_len].iter().copied())
            .max()
            .unwrap();
        let buggy_delta = (chunk1_max as i64 + 1) - chunk1_len as i64;

        // FIXED computation: full table, full prompt length.
        let fixed_delta = mrope_position_delta_from_full_table(&full_positions);

        let global_max = full_positions.iter()
            .flat_map(|axis| axis.iter().copied())
            .max()
            .unwrap();
        let expected_fixed_delta = (global_max as i64 + 1) - full_len as i64;

        assert_eq!(fixed_delta, expected_fixed_delta);
        assert_ne!(
            fixed_delta, buggy_delta,
            "test fixture didn't actually exercise the chunk1-vs-full-prompt divergence"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resume_mrope_delta_sets_delta_on_replay_start() {
        // 2 text tokens + a 1x4x4 image (4 merged tokens) + 2 text tokens:
        // the full-table delta is negative (H/W axes advance 2 per 4 tokens).
        let image_token_id = 248_056u32;
        let ids: Vec<u32> = [1u32, 2].into_iter()
            .chain(std::iter::repeat_n(image_token_id, 4))
            .chain([3u32, 4])
            .collect();
        let table = compute_mrope_position_ids(&ids, Some(&[(1u32, 4, 4)]), image_token_id, 2).unwrap();
        let full = mrope_position_delta_from_full_table(&table);
        assert_ne!(full, 0, "fixture must have a non-zero delta");
        // Replay start: chunk 1 never ran, delta still 0 -> full-table delta.
        assert_eq!(resume_mrope_delta(0, Some(&table)), full);
        // Chunk 1 ran (or DropKV moved it): kept.
        assert_eq!(resume_mrope_delta(full, Some(&table)), full);
        assert_eq!(resume_mrope_delta(full + 5, Some(&table)), full + 5);
        // Text-only session (no table): unchanged.
        assert_eq!(resume_mrope_delta(0, None), 0);
    }

    #[test]
    fn axis_of_slot_matches_expected_table() {
        let table = axis_of_slot([11, 11, 10]);
        let mut expected = Vec::with_capacity(32);
        for i in 0..32u8 {
            expected.push(if i == 30 { 0 } else if i == 31 { 1 } else { i % 3 });
        }
        assert_eq!(table.len(), 32);
        assert_eq!(table, expected);
    }

    // -- Issue #1059: `generate.rs::intersect_chunk` coverage ---------------
    //
    // `intersect_chunk` (the legacy MTP-bypass's N-image / cross-chunk
    // per-chunk splicer) is a thin `imgs.iter().filter_map(image_chunk_
    // intersection).collect()` wrapper around this module's own
    // `image_chunk_intersection` — it can't be unit-tested directly from
    // here because it operates on `PendingVitSplice`, whose `vit_weights`
    // field is a real GPU-backed `&VitWeights` reference under the `sycl`
    // feature (this crate's normal test-build feature set) with no mock/
    // cheap construction path anywhere in the codebase, and fabricating one
    // would require GPU init (out of scope: no GPU/E2E tests for #1059).
    // These tests instead exercise the exact same iterate-and-intersect
    // pattern `intersect_chunk` performs, directly against
    // `image_chunk_intersection`, using `(splice_start_abs, full_splice_len)`
    // tuples standing in for a `pending_vits: &[PendingVitSplice]` slice —
    // this is the pure-host-logic core `intersect_chunk` adds no behavior
    // on top of (see its doc comment / the module doc comment above).

    #[test]
    fn intersect_chunk_pattern_two_images_different_chunks() {
        // Image 0 at absolute [10, 20), image 1 at absolute [600, 610),
        // chunk_size = 512.
        let images = [(10usize, 10usize), (600usize, 10usize)];

        // Chunk 0: [0, 512) — only image 0 overlaps.
        let hits_chunk0: Vec<_> = images.iter()
            .filter_map(|&(start, len)| image_chunk_intersection(start, len, 0, 512))
            .collect();
        assert_eq!(hits_chunk0, vec![(10, 0, 10)]);

        // Chunk 1: [512, 1024) — only image 1 overlaps.
        let hits_chunk1: Vec<_> = images.iter()
            .filter_map(|&(start, len)| image_chunk_intersection(start, len, 512, 512))
            .collect();
        // chunk_relative_start = 600-512=88, embedding_row_offset=0, len=10
        assert_eq!(hits_chunk1, vec![(88, 0, 10)]);
    }

    #[test]
    fn intersect_chunk_pattern_single_image_spans_three_chunks() {
        // Image at absolute [100, 4200) (full_splice_len = 4100),
        // chunk_size = 2048.
        let start = 100usize;
        let full_len = 4100usize;

        let c0 = image_chunk_intersection(start, full_len, 0, 2048);
        assert_eq!(c0, Some((100, 0, 1948)));

        let c1 = image_chunk_intersection(start, full_len, 2048, 2048);
        assert_eq!(c1, Some((0, 1948, 2048)));

        let c2 = image_chunk_intersection(start, full_len, 4096, 2048);
        assert_eq!(c2, Some((0, 3996, 104)));
    }

    #[test]
    fn intersect_chunk_pattern_empty_images_yields_empty_for_any_chunk() {
        let images: [(usize, usize); 0] = [];
        let hits: Vec<_> = images.iter()
            .filter_map(|&(start, len)| image_chunk_intersection(start, len, 0, 512))
            .collect();
        assert!(hits.is_empty());
    }

    #[test]
    fn cached_embedding_fold_back_shares_arc_not_deep_copy() {
        // Mirrors `generate.rs`'s cold-chunked fold-back: a chunk-0 MISS
        // computes an embedding, wraps it in an `Arc`, and a later chunk's
        // intersection carries a clone of that `Arc` (cheap refcount bump)
        // rather than a deep `Vec<f32>` copy.
        let computed = std::sync::Arc::new(vec![1.0f32, 2.0, 3.0, 4.0]);
        assert_eq!(std::sync::Arc::strong_count(&computed), 1);

        // Fold-back: stash into the "cached_embedding" slot for reuse by
        // chunk 1 (mirrors `owned_images[i].cached_embedding = Some(emb)`).
        let cached_embedding: Option<std::sync::Arc<Vec<f32>>> = Some(computed.clone());
        assert_eq!(std::sync::Arc::strong_count(&computed), 2);

        // Chunk 1 reuses it (mirrors the prefill vit-splice MISS/HIT branch
        // in `prefill_with_cache_qwen`/`prefill_from_pos_qwen`): cloning the
        // `Option<Arc<_>>` again must not deep-copy the underlying `Vec`.
        let reused = cached_embedding.clone();
        assert_eq!(std::sync::Arc::strong_count(&computed), 3);
        assert_eq!(reused.unwrap().as_slice(), computed.as_slice());
    }

    // -- Issue #1059: `generate_speculative_soa` radix-hit replay-window
    // invariant (see the `debug_assert!` in the `(true, Some(hit))` match
    // arm) -----------------------------------------------------------------

    /// Mirrors the exact boolean condition of the `debug_assert!` guarding
    /// the radix-hit suffix-replay branch: every pending image's absolute
    /// splice span must lie entirely before `snap_pos` or entirely at/after
    /// `prompt_len` (i.e. it must not intersect the replay window
    /// `[snap_pos, prompt_len)` at all). This is the strict form of the
    /// invariant; the engine relaxed it (issue #1417: a hit may now overlap
    /// an image span as long as it does not land inside one image's synthetic
    /// segment), so radix is not force-disabled for image requests.
    fn replay_window_invariant_holds(
        images: &[(usize, usize)], // (splice_start, splice_len)
        snap_pos: usize,
        prompt_len: usize,
    ) -> bool {
        images.iter().all(|&(splice_start, splice_len)| {
            splice_start + splice_len <= snap_pos || splice_start >= prompt_len
        })
    }

    #[test]
    fn replay_window_invariant_holds_when_no_images() {
        assert!(replay_window_invariant_holds(&[], 100, 200));
    }

    #[test]
    fn replay_window_invariant_holds_when_image_entirely_before_snap() {
        // Image [10, 20) fully before snap_pos=100.
        assert!(replay_window_invariant_holds(&[(10, 10)], 100, 200));
    }

    #[test]
    fn replay_window_invariant_holds_when_image_entirely_after_prompt() {
        // Image [250, 260) fully at/after prompt_len=200 (shouldn't happen
        // in practice, but the condition permits it).
        assert!(replay_window_invariant_holds(&[(250, 10)], 100, 200));
    }

    #[test]
    fn replay_window_invariant_fails_when_image_intersects_window() {
        // Image [90, 110) straddles snap_pos=100 — intersects the replay
        // window [100, 200).
        assert!(!replay_window_invariant_holds(&[(90, 20)], 100, 200));
    }
}
