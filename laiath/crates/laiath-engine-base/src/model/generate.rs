// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Text generation loop for single-session inference.
//
// Production path: `generate_speculative_soa()` — MTP spec-decode with batched verify.
// Legacy path: `generate_cached()` — simple KV-cached greedy decode (int4).

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::GpuDevice;
#[cfg(feature = "sycl")]
use laiath_kernels::trace_span;

#[cfg(feature = "sycl")]
use super::weights::ModelWeights;
#[cfg(feature = "sycl")]
use super::forward::int4::{prefill, decode_step};
#[cfg(feature = "sycl")]
use crate::cache::Session;
#[cfg(feature = "sycl")]
use super::tokenizer::Tokenizer;

#[cfg(feature = "sycl")]
use laiath_sampling::RowLogprobs;
#[cfg(feature = "sycl")]
use super::eos_mask::apply_stop_mask;
#[cfg(feature = "sycl")]
use crate::spec_decode::dspark::DSparkStopMask;
#[cfg(feature = "sycl")]
use crate::spec_decode::verify_rows::{greedy_rows_logprobs, verify_rows_to_host};

pub use laiath_sampling::{apply_penalties, argmax, sample_top_p, GenerateConfig, SamplingParams};

/// Request state of a sampled or logprobs MTP request. A greedy request without logprobs passes none.
#[cfg(feature = "sycl")]
pub struct SpecSampling {
    /// `None` = greedy (the request is here for its logprobs).
    pub params: Option<SamplingParams>,
    /// Per-request xorshift state (0 = unseeded, thread RNG).
    pub rng: u64,
    /// `Some(k)`: report the chosen logprob and the top `k` alternatives.
    pub logprobs: Option<usize>,
    pub stop_mask: DSparkStopMask,
}

/// Token 0 of a sampled or logprobs request, chosen from the host prefill row under the AR first-token stop mask: a
/// sampled request draws it (first RNG step), a greedy one keeps `greedy`. Returns the token and its logprob entry.
/// An empty or short row is an error, never a silent greedy token.
#[cfg(feature = "sycl")]
fn first_row_token(
    s: &mut SpecSampling,
    logits: &[f32],
    vocab: usize,
    greedy: u32,
) -> anyhow::Result<(u32, Option<RowLogprobs>)> {
    if logits.len() < vocab || vocab == 0 {
        anyhow::bail!("prefill returned {} logits, the first token needs {vocab}", logits.len());
    }
    let mut row = logits[..vocab].to_vec();
    let masked = s.stop_mask.ids(0);
    let Some(params) = s.params.as_ref() else {
        // A masked (eos-like) argmax ends the request and carries no entry.
        let lp = s.logprobs.filter(|_| !masked.contains(&greedy)).map(|k| {
            apply_stop_mask(&mut row, &masked);
            laiath_sampling::row_logprobs(&row, greedy, k)
        });
        return Ok((greedy, lp));
    };
    let run = laiath_sampling::sampled_accept(
        &mut row, vocab, &[], params, &[], &mut s.rng, s.logprobs,
        &mut |_, row| apply_stop_mask(row, &masked),
    );
    let Some((_, first)) = run.accepted_bonus() else {
        anyhow::bail!("sampled first token: no token drawn");
    };
    Ok((first, run.logprobs.into_iter().next()))
}

/// OSCAR INT2 enable helper (#528). Mirrors the inline TQ-enable blocks: gated
/// on `LAIATH_KV_FORMAT=oscar_int2`; reads the two `.oscar_rot` rotation file
/// paths from `LAIATH_OSCAR_ROT_K` / `LAIATH_OSCAR_ROT_V`; calls `enable_oscar`
/// once if not already enabled and the context meets the optional min. A no-op
/// (returns Ok) when OSCAR is not selected — so callers can invoke it
/// unconditionally next to the TQ block without changing the bf16/TQ paths.
/// Resolve the TurboQuant preset to enable for this session from the
/// environment, or `None` if TQ is off / the min-context gate fails.
///
/// Returns `(key_mode, skip_layers)`: `key_mode` is the resolved TQ `KvFormat`
/// (k3v4 or k8v4) to pass to `enable_turboquant`; `skip_layers` is the parsed
/// `LAIATH_TQ_SKIP_LAYERS` list. Centralizes the env-detection logic shared by
/// the three `enable_turboquant` call sites (radix-hit replay, cold prefill,
/// bench Case 3). Returns `None` for bf16 / OSCAR / sub-min-context.
#[cfg(feature = "sycl")]
fn tq_key_mode_from_env(session: &Session) -> Option<(laiath_cache::KvFormat, Vec<usize>)> {
    let key_mode = std::env::var("LAIATH_KV_FORMAT")
        .map(|v| laiath_cache::KvFormat::from_env_str(&v))
        .unwrap_or(laiath_cache::KvFormat::Bf16);
    if !key_mode.is_turboquant() {
        return None;
    }
    let min_ctx: usize = std::env::var("LAIATH_TQ_MIN_CONTEXT")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if session.max_context < min_ctx {
        return None;
    }
    let skip_layers: Vec<usize> = std::env::var("LAIATH_TQ_SKIP_LAYERS")
        .ok().filter(|s| !s.is_empty())
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_default();
    Some((key_mode, skip_layers))
}

#[cfg(feature = "sycl")]
fn maybe_enable_oscar(
    gpu_cache: &mut super::forward::int4::GpuSessionCache,
    gpu: &GpuDevice,
    session: &Session,
    weights: &ModelWeights,
) -> Result<(), anyhow::Error> {
    use laiath_cache::KvFormat;
    if gpu_cache.kv_format == KvFormat::OscarInt2 {
        return Ok(()); // already enabled
    }
    let selected = std::env::var("LAIATH_KV_FORMAT")
        .map(|v| v == "oscar_int2")
        .unwrap_or(false);
    if !selected {
        return Ok(());
    }
    let min_ctx: usize = std::env::var("LAIATH_OSCAR_MIN_CONTEXT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if session.max_context < min_ctx {
        return Ok(());
    }
    let rot_k = std::env::var("LAIATH_OSCAR_ROT_K").map_err(|_| {
        anyhow::anyhow!("LAIATH_KV_FORMAT=oscar_int2 requires LAIATH_OSCAR_ROT_K (path to k .oscar_rot)")
    })?;
    let rot_v = std::env::var("LAIATH_OSCAR_ROT_V").map_err(|_| {
        anyhow::anyhow!("LAIATH_KV_FORMAT=oscar_int2 requires LAIATH_OSCAR_ROT_V (path to v .oscar_rot)")
    })?;
    if laiath_diag::diag_env!("LAIATH_DBG_OSCAR_PAGED").is_ok() {
        eprintln!("[dbg-oscar-paged] maybe_enable_oscar: enabling, fa_backing_oscar_set={}",
            gpu_cache.fa_backing_oscar.is_some());
    }
    gpu_cache.enable_oscar(
        gpu,
        session.max_context,
        weights.n_kv_heads,
        weights.head_dim,
        std::path::Path::new(&rot_k),
        std::path::Path::new(&rot_v),
    )
}

/// P2.7-b (PRD Row 1 / Row 3): radix-hit descriptor passed into
/// `generate_speculative_soa` when the caller has already performed a
/// `match_prefix_and_lock` on the prompt and wants the speculative
/// decode to seed from shared blocks + forked GDN instead of running a
/// cold prefill.
///
/// - `snap_pos` is the GDN snapshot position picked from the entry (must
///   satisfy `snap_pos <= aligned_matched_len`, see
///   `laiath_cache::radix::assert_radix_hit_snapshot_contract`).
/// - `head_block_refs[layer]` is the per-FA-layer BlockId sequence
///   covering `[0..snap_pos)` tokens.
/// - `entry_gdn_slot` is the slot to fork into a fresh live-session slot.
/// - `mtp_filled` mirrors `PrefixEntry.mtp_filled`; when false and the
///   caller is an MTP session, we MUST replay MTP 1-layer prefill on
///   `prompt[snap_pos..]` after AR prefill_from_pos.
#[cfg(feature = "sycl")]
pub struct RadixHitInfo<'a> {
    pub snap_pos: usize,
    /// Page-aligned length of the FA-KV prefix the caller can actually reuse
    /// (`MatchResult.aligned_matched_len`). ALWAYS `>= snap_pos`: the GDN
    /// snapshot at `snap_pos` sits within the matched prefix. FA KV is
    /// positional (any prefix is reusable), so `from_radix_hit` installs the
    /// entry's shared blocks over `[0..reuse_matched_len)` — NOT just
    /// `[0..snap_pos)`. This eliminates the offload replay-window pool spike:
    /// without it the `[snap_pos..reuse_matched_len)` region gets RE-ALLOCATED
    /// as fresh blocks while the locked entry still holds identical ones,
    /// doubling live blocks mid-turn → `alloc_n_with_evict` exhaustion → 503.
    /// GDN is recurrent, so it still replays `[snap_pos..prompt_len]`; the
    /// replay's FA writes over `[snap_pos..reuse_matched_len)` land on the
    /// reused blocks bit-exactly (deterministic regeneration).
    pub reuse_matched_len: usize,
    pub head_block_refs: &'a [Vec<laiath_cache::memory::BlockId>],
    pub entry_gdn_slot: Option<laiath_cache::GdnSlotId>,
    /// mc=1 direct-restore (Option A, GDN over-subscription fix): when true,
    /// `entry_gdn_slot` is a CALLER-OWNED, un-tree-recorded slot restored from
    /// disk for THIS turn only. `from_radix_hit` adopts it DIRECTLY as the live
    /// slot (no fork), folding the restore+fork 2-slot peak into 1. Set only at
    /// mc=1 on the disk-restore path; false for resident hits / mc>=2.
    pub own_live_slot: bool,
    pub mtp_filled: bool,
}
/// Greedy decode with KV cache (O(n) total instead of O(n²)).
///
/// Steps:
///   1. Prefill all prompt tokens → save KV state in session.
///   2. Decode loop: single-token forward using session KV cache.
///
/// The session is created internally with max_context tokens.
/// Returns generated token IDs (not including the prompt).
#[cfg(feature = "sycl")]
pub fn generate_cached(
    weights: &ModelWeights,
    tokenizer: &Tokenizer,
    prompt_ids: Vec<u32>,
    config: &GenerateConfig,
    gpu: &GpuDevice,
) -> Result<Vec<u32>, anyhow::Error> {
    let max_context = prompt_ids.len() + config.max_new_tokens + 16;
    let mut session = Session::new(
        &weights.layer_types,
        weights.n_kv_heads,
        weights.head_dim,
        max_context,
        weights.config.gdn_geometry(),
    );

    // Step 1: Prefill — process entire prompt, build KV cache
    let prefill_result = prefill(weights, &prompt_ids, &mut session, gpu)?;
    let first_token = argmax(&prefill_result.logits);
    eprintln!("[generate_cached] prefill done, first_token={first_token}");

    let mut generated = vec![first_token];
    if config.stop_on_eos && first_token == tokenizer.eos_token_id {
        return Ok(generated);
    }

    // Step 2: Decode loop — one token at a time, O(1) per step
    for step in 1..config.max_new_tokens {
        let last_token = *generated.last().unwrap();
        let result = decode_step(weights, last_token, &mut session, gpu, None, None)?;
        let next_id = argmax(&result.logits);

        eprintln!(
            "[generate_cached] step={} pos={} next_id={} eos={}",
            step, session.pos, next_id, tokenizer.eos_token_id,
        );

        generated.push(next_id);
        if config.stop_on_eos && next_id == tokenizer.eos_token_id {
            break;
        }
    }

    Ok(generated)
}

// === SOA-path generate implementations ===
//
// The non-SOA `generate_speculative` / `generate_speculative_ext` functions
// and their supporting types (`SpecOptions`, `SpeculativeStats`,
// `SpeculativeStatsWithState`) were removed along with the
// `legacy-in-process-engine` feature. The production path uses
// `generate_speculative_soa` below.
//
// TOMBSTONE — do not re-add non-SOA speculative decode here.

// === SOA-path generate implementations (int4-pure feature) ===

#[cfg(feature = "sycl")]
use super::forward::int4::prefill as prefill_soa;

/// Configuration for the SOA-path generate loop.
#[cfg(feature = "sycl")]
pub struct GenerateConfigSoa {
    /// Maximum number of new tokens to generate (not counting the prompt).
    pub max_new_tokens: usize,
    /// Stop on EOS token. Default: true.
    pub stop_on_eos: bool,
    /// MTP draft size (k): number of sequential MTP drafts per round. Default 2.
    /// k=2 is the sweet spot on Qwen3.6-35B-A3B Q4_K_M math-tail: +35% over AR
    /// with 83% accept; k=3 rarely wins once verify-batch cost is paid. k=1 is
    /// safer for unpredictable prompts. See tests_e2e/logs/q4km_8000_fix_*.
    pub mtp_draft_size: usize,
    /// Prompt-offset hint (plan K5b (2)): absolute token position P at which every
    /// prefill / replay chunk is cut so the GDN snapshot at P is captured and
    /// ladder-protected (`GpuSessionCache::pin_snap_pos`). `None` keeps the exact
    /// pre-hint chunk sequence.
    pub snapshot_boundary: Option<usize>,
}

#[cfg(feature = "sycl")]
impl Default for GenerateConfigSoa {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            stop_on_eos: true,
            mtp_draft_size: 2,
            snapshot_boundary: None,
        }
    }
}

/// End of the next prefill chunk starting at `pos` whose natural end is `natural_end`
/// (plan K5b (2)): the hint `boundary` when it lies strictly inside `(pos, natural_end)`,
/// else `natural_end`. Pure; not behind `sycl` (its callers are).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn hint_chunk_end(pos: usize, natural_end: usize, boundary: Option<usize>) -> usize {
    match boundary {
        Some(b) if b > pos && b < natural_end => b,
        _ => natural_end,
    }
}

/// Chunk plan of a prefill window `[start, start + len)` (plan K5b (2)-(3), FIX3 F3):
/// the UNHINTED chunk ends (`start + k*chunk`, clamped; `extra_cut` splits the final
/// natural chunk when strictly inside it, as the cold loop's image-end cut does), plus
/// the hint `boundary` as one extra cut when strictly inside and not already an end.
/// Each entry is `(absolute end, joins_next)`: `joins_next` marks a piece cut at P only,
/// whose MTP hidden rows belong to the same natural chunk as the next piece. With
/// `boundary == None` the ends are exactly the unhinted loop's. Pure; not behind `sycl`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn hint_chunk_plan(
    start: usize,
    len: usize,
    chunk: usize,
    boundary: Option<usize>,
    extra_cut: Option<usize>,
) -> Vec<(usize, bool)> {
    let end = start + len;
    let chunk = chunk.max(1);
    let mut ends: Vec<usize> = Vec::new();
    let mut e = start;
    while e < end {
        e = (e + chunk).min(end);
        ends.push(e);
    }
    if let Some(t) = extra_cut {
        if ends.len() >= 2 {
            let last_start = ends[ends.len() - 2];
            if t > last_start && t < end {
                let at = ends.len() - 1;
                ends.insert(at, t);
            }
        }
    }
    let mut out: Vec<(usize, bool)> = ends.iter().map(|&e| (e, false)).collect();
    if let Some(b) = boundary {
        if b > start && b < end && !ends.contains(&b) {
            let i = ends.partition_point(|&e| e < b);
            out.insert(i, (b, true));
        }
    }
    out
}

/// Keep the MTP hidden rows of the pieces of one natural chunk together: prepend the
/// rows held from a `joins_next` piece to this chunk's rows, then hold this chunk's
/// rows when it joins the next one (FIX3 F3). Rows are row-major, so joining is a concat.
#[cfg(feature = "sycl")]
fn join_hidden_rows(
    res: &mut super::forward_result::ForwardResult,
    carry: &mut Option<Vec<f32>>,
    joins_next: bool,
) {
    if let (Some(prev), Some(h)) = (carry.take(), res.all_hidden_states.as_mut()) {
        let mut v = prev;
        v.extend_from_slice(h);
        *h = v;
    }
    if joins_next {
        *carry = res.all_hidden_states.take();
    }
}

/// Issue #1059 — intersect a slice of ABSOLUTE-positioned `PendingVitSplice`s
/// (as passed into `generate_speculative_soa`) against one chunk's absolute
/// token range, returning chunk-relative splices for just the images that
/// overlap this chunk (mirrors `state.rs`'s `pending_vits_for_images`, but
/// operating on an already-built `PendingVitSplice` slice instead of raw
/// `PendingImageSplice`s, since this function receives the former).
///
/// Pure host-side logic (only calls `image_chunk_intersection` and
/// clones/rewrites `PendingVitSplice` fields — no GPU dispatch), so this is
/// NOT gated on `feature = "sycl"` (unlike its caller,
/// `generate_speculative_soa`): it stays unconditionally compiled, mirroring
/// `compute_mrope_position_ids` / `image_chunk_intersection` in `mrope.rs`.
/// Its only caller (`generate_speculative_soa`) IS sycl-gated, so it is dead
/// in the non-sycl (host-test) build — the iterate-and-intersect pattern it
/// adds no behavior on top of is covered directly against
/// `image_chunk_intersection` in `mrope.rs`'s tests (see the note there).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn intersect_chunk<'a>(
    imgs: &[super::forward::qwen::mrope::PendingVitSplice<'a>],
    chunk_start_abs: usize,
    chunk_len: usize,
) -> Vec<super::forward::qwen::mrope::PendingVitSplice<'a>> {
    imgs.iter()
        .filter_map(|img| {
            super::forward::qwen::mrope::image_chunk_intersection(
                img.splice_start, img.full_splice_len, chunk_start_abs, chunk_len,
            )
            .map(|(cr_start, row_off, overlap)| {
                let mut v = img.clone();
                v.splice_start = cr_start;
                v.splice_len = overlap;
                v.embedding_row_offset = row_off;
                v
            })
        })
        .collect()
}

/// Speculative decoding with MTP (Multi-Token Prediction) — SOA path.
///
/// Draft K tokens with the MTP head (~1/40 cost per token), then verify against
/// the main model. Uses interleaved verify: decode one token at a time during
/// verification and stop at first rejection, so GDN state is always correct
/// without rollback.
///
/// A greedy request's output is identical to standard greedy decoding (verified
/// tokens always come from the main model). A sampled request (`sampling`) draws
/// every verify row as the AR sampler would.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "sycl")]
pub fn generate_speculative_soa<F, G, C>(
    weights: &super::weights::ModelWeights,
    mtp: &super::mtp::MtpHeadWeightsSoa,
    mtp_buf: &mut super::mtp::MtpScratchBuffersQwen35Moe,
    tokenizer: &super::tokenizer::Tokenizer,
    prompt_ids: Vec<u32>,
    config: &GenerateConfigSoa,
    gpu: &GpuDevice,
    // P2.7-b Part 2: optional radix-hit descriptor. When `Some(_)` the
    // caller has already performed a `match_prefix_and_lock` on the prompt
    // and we route through `GpuSessionCache::from_radix_hit` +
    // `prefill_from_pos(prompt[snap_pos..])` instead of cold prefill.
    // Callers that don't use radix (bench, cold-path state.rs) pass `None`.
    radix_hit: Option<&RadixHitInfo<'_>>,
    // Vision-support epic Gap A / issue #1059: everything a cold-prefill
    // call needs to splice ALL of the request's images' ViT embeddings into
    // the token-embedding buffer AND compute the correct M-RoPE axes,
    // threaded down to the cold-prefill calls below
    // (`prefill_with_cache_int4`/`prefill_from_pos_int4`). Absolute
    // (prompt-relative, NOT chunk-relative) splice positions for ALL images
    // — the per-chunk intersection is computed internally (`intersect_chunk`)
    // for each chunk this function prefills. Mirrors the AR path's
    // `pending_vits_for_images` (state.rs). Empty for every text-only
    // request and every non-Qwen-VL caller (bench, tests) — bit-identical
    // regression guard. Issue #1059 widened this legacy single-user MTP
    // bypass from a single `Option<&PendingVitSplice>` (image 2..N silently
    // dropped) to a full slice with per-chunk intersection and M-RoPE
    // threading (see `mrope_positions` below), removing the
    // `single_image_fits_one_chunk` gate that used to protect this path in
    // `state.rs`.
    pending_vits: &[super::forward::qwen::mrope::PendingVitSplice<'_>],
    // Issue #1059: the request's precomputed full-prompt 3-axis M-RoPE
    // position table (`laiath_engine::state.rs`'s `precomputed_mrope_positions`,
    // computed once at admission over the fully expanded prompt). Threaded
    // onto the internal `Session` (mirrors the AR path's
    // `session.mrope_positions = precomputed_mrope_positions` at
    // `state.rs:4610`) so a cross-chunk image gets correct M-RoPE positions
    // instead of the flat 1D fallback. `None` for text-only requests.
    mrope_positions: Option<&[Vec<i32>; 3]>,
    // P2.7-b Part 2: Paged-backend plumbing. When ALL FOUR are `Some(_)`
    // the function runs the Paged FA/MTP path (from_session_with_paged
    // cold, from_radix_hit on hit) and builds the MTP side-channel
    // internally from `gpu_cache.mtp_block_table_dev`. When any is
    // `None`, falls back to `from_session` cold path
    // — byte-identical to pr-196 (this is the bench path).
    coord: Option<&std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>>,
    fa_backing: Option<std::sync::Arc<super::shared_kv_backing::SharedKvBacking>>,
    fa_backing_tq: Option<std::sync::Arc<super::shared_kv_backing::SharedKvBackingTq>>,
    fa_backing_oscar: Option<std::sync::Arc<super::shared_kv_backing::SharedKvBackingOscar>>,
    mtp_backing: Option<std::sync::Arc<super::shared_kv_backing::SharedKvBacking>>,
    gdn_pool: Option<std::sync::Arc<super::gdn_state_pool::GdnStatePool>>,
    gdn_snapshot_policy: super::session_cache::GdnSnapshotPolicy,
    // Called once per emitted token in order, with its logprob entry when asked for; `false` = cancel seen: the
    // run ends after that token.
    mut on_token: F,
    // Called once per round on the bonus token before it is emitted and fed back (never on a
    // bonus that is a stop: an eos-like token with `stop_on_eos`). The bonus KV
    // is written by the next verify as `verify_tokens[0]`, so substitution is KV-exact.
    mut bonus_hook: G,
    // Read once per round after the verify; the accepted run is clamped to it before the
    // commit pass (thinking budget, issue 387). `|| usize::MAX` = no clamp.
    mut accept_cap: C,
    // `Some` for a sampled or logprobs request only; `None` = greedy without logprobs.
    mut sampling: Option<&mut SpecSampling>,
) -> Result<SpeculativeStatsSoa, anyhow::Error>
where
    F: FnMut(u32, &str, Option<RowLogprobs>) -> bool,
    G: FnMut(u32) -> u32,
    C: FnMut() -> usize,
{
    use super::forward::int4::{GpuSessionCache, decode_step_fast, fast_batched_verify,
                         set_dump_tag};

    // k = draft size per round. Clamped to [1,8] (Qwen3.6 MTP head trained for up to 8).
    let k = config.mtp_draft_size.clamp(1, 8);

    let max_context = prompt_ids.len() + config.max_new_tokens + k + 16;
    let mut session = Session::new(
        &weights.layer_types,
        weights.n_kv_heads,
        weights.head_dim,
        max_context,
        weights.config.gdn_geometry(),
    );
    // Issue #1059: mirror the AR path's `session.mrope_positions =
    // precomputed_mrope_positions` (state.rs:4610) so cross-chunk images get
    // correct M-RoPE positions instead of the flat 1D fallback.
    session.mrope_positions = mrope_positions.cloned();

    // Begin prefill timing — everything up to "entering spec-decode loop".
    let t_prefill = std::time::Instant::now();

    // Top-level span for the whole spec-decode session. Every kernel dispatched
    // from here onward gets depth >= 1 in the kernel trace.
    let _s_session = trace_span!(
        "generate_speculative",
        "k={} prompt_tokens={} max_new={}",
        k, prompt_ids.len(), config.max_new_tokens
    );

    // P2.7-b Part 2: Decide backend. Paged when coord is present AND at
    // least one of fa_backing (bf16) or fa_backing_tq (TQ) is set.
    let paged_mode = coord.is_some()
        && (fa_backing.is_some() || fa_backing_tq.is_some());

    // Prefill + gpu_cache build. Three cases:
    //  1. Paged + radix_hit=Some → `from_radix_hit` + `prefill_from_pos(snap_pos..)`
    //  2. Paged + radix_hit=None → `from_session_with_paged` + `prefill_with_cache`
    //  3. Bench (no coord)       → `prefill_soa` (cold) + `from_session`
    use super::forward::int4::{prefill_from_pos as prefill_from_pos_int4,
                               prefill_with_cache as prefill_with_cache_int4};

    let (prefill_result, mut gpu_cache, mtp_replay_start): (super::forward::ForwardResult,
                                                            GpuSessionCache,
                                                            Option<usize>) =
        match (paged_mode, radix_hit) {
            (true, Some(hit)) => {
                // Case 1: Paged + radix hit. Install shared blocks + forked GDN
                // via from_radix_hit, then prefill only the suffix.
                let fa_back = fa_backing.clone();
                let fa_back_tq = fa_backing_tq.clone();
                let fa_back_oscar = fa_backing_oscar.clone();
                let mtp_back = mtp_backing.clone();
                let coord_arc = coord.unwrap();
                let mut gc = {
                    let _s = trace_span!("from_radix_hit",
                        "snap_pos={} head_n={}", hit.snap_pos,
                        hit.head_block_refs.first().map(|v| v.len()).unwrap_or(0));
                    GpuSessionCache::from_radix_hit(
                        &session, weights, gpu,
                        gdn_pool.clone(), fa_back, fa_back_tq, fa_back_oscar, mtp_back,
                        coord_arc,
                        hit.head_block_refs,
                        hit.snap_pos,
                        hit.reuse_matched_len,
                        hit.entry_gdn_slot,
                        hit.own_live_slot,
                    )?
                };
                // Extend block_tables to cover the remaining prompt positions
                // (up to prompt_len-1). from_radix_hit sized only for head_n pages.
                let prompt_tail = prompt_ids.len().saturating_sub(1);
                gc.ensure_paged_block_capacity(coord_arc, prompt_tail)?;

                // Enable TurboQuant before suffix replay so KV writes go to TQ pool.
                if let Some((key_mode, skip_layers)) = tq_key_mode_from_env(&session) {
                    gc.enable_turboquant(
                        gpu, session.max_context, weights.n_kv_heads, weights.head_dim,
                        &skip_layers, key_mode,
                    )?;
                }
                // OSCAR INT2 (#528): sibling of the TQ-enable above; no-op
                // unless LAIATH_KV_FORMAT=oscar_int2.
                maybe_enable_oscar(&mut gc, gpu, &session, weights)?;
                // Prompt-offset hint (plan K5b (2)): the ladder keeps P.
                if let Some(b) = config.snapshot_boundary {
                    gc.pin_snap_pos = Some(b);
                }

                // Replay window: [snap_pos..prompt_len], chunked.
                session.pos = hit.snap_pos;
                let suffix: Vec<u32> = if prompt_ids.len() > hit.snap_pos {
                    prompt_ids[hit.snap_pos..].to_vec()
                } else {
                    // Degenerate: snap_pos == prompt_len. Replay last token
                    // so we get logits.
                    session.pos = hit.snap_pos.saturating_sub(1);
                    prompt_ids.last().copied().into_iter().collect()
                };
                let r = {
                    let start_pos = session.pos;
                    let suffix_len = suffix.len();
                    let _s = trace_span!("prefill_from_pos_chunked",
                        "start={} suffix_len={}", start_pos, suffix_len);

                    let prefill_chunk_size: usize = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
                        .ok().and_then(|s| s.parse().ok())
                        .unwrap_or(512);

                    // Issue #1417 S8: radix is NO LONGER force-disabled for
                    // image-bearing requests (the caller's `radix_snap_pos`
                    // guard — `laiath-engine::state.rs`'s
                    // "Gap A item 4 relaxation" comment — now only rejects a
                    // hit landing strictly inside an image's synthetic-id
                    // segment, not any hit whose window merely overlaps a
                    // real image span), so a pending image CAN intersect the
                    // replay window here. Thread it through per-chunk, same
                    // as Case 2 (paged cold) below: `owned_images` is a
                    // mutable working copy so a later chunk touching the
                    // same image's tail rows reuses the embedding computed
                    // by an earlier chunk's ViT-forward miss.
                    let mut owned_images: Vec<super::forward::qwen::mrope::PendingVitSplice<'_>> =
                        pending_vits.to_vec();
                    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
                    // Prompt-offset hint (plan K5b (2)): a P strictly inside the replay
                    // window forces the chunked branch so a chunk ends exactly at P.
                    let boundary_inside = config.snapshot_boundary
                        .is_some_and(|b| b > start_pos && b < start_pos + suffix_len);
                    if suffix_len <= prefill_chunk_size && !boundary_inside {
                        let cv = intersect_chunk(&owned_images, start_pos, suffix_len);
                        prefill_from_pos_int4(weights, &suffix, &mut session, gpu,
                            Some(&mut gc), start_pos, cv, &mut computed_embeddings)?
                    } else {
                        // Chunked suffix replay
                        let mut last_result = None;
                        let mut pos = 0usize;
                        // FIX3 (F3): the unhinted grid plus P as one extra cut; the
                        // pieces of one natural chunk join their MTP hidden rows.
                        let plan = hint_chunk_plan(
                            start_pos, suffix_len, prefill_chunk_size,
                            config.snapshot_boundary, None,
                        );
                        let mut carry: Option<Vec<f32>> = None;
                        for (end_abs, joins_next) in plan {
                            let chunk_end = end_abs - start_pos;
                            let chunk = &suffix[pos..chunk_end];
                            let abs_pos = start_pos + pos;
                            let last_token_pos = abs_pos + chunk.len() - 1;
                            gc.ensure_paged_block_capacity(coord_arc, last_token_pos)?;
                            let cv = intersect_chunk(&owned_images, abs_pos, chunk.len());
                            let mut res = prefill_from_pos_int4(
                                weights, chunk, &mut session, gpu, Some(&mut gc), abs_pos, cv,
                                &mut computed_embeddings,
                            )?;
                            join_hidden_rows(&mut res, &mut carry, joins_next);
                            last_result = Some(res);
                            for (idx, emb) in computed_embeddings.drain(..) {
                                if let Some(im) = owned_images.iter_mut().find(|im| im.image_index == idx) {
                                    im.cached_embedding = Some(emb);
                                }
                            }
                            pos = chunk_end;
                            // Prompt-offset hint (plan K5b (3)): the one new capture of the
                            // replay, at P after the chunk that ends there (the replay takes
                            // no other chunk-end snapshot).
                            if let Some(b) = config.snapshot_boundary {
                                if start_pos + pos == b {
                                    let tree_for_hint = coord_arc.lock().ok()
                                        .and_then(|g| g.radix_tree().cloned());
                                    gc.capture_snapshot_at_chunk_end(
                                        b, hit.snap_pos, tree_for_hint.as_deref(),
                                        gdn_snapshot_policy, None, None,
                                    );
                                }
                            }
                        }
                        last_result.unwrap()
                    }
                };
                (r, gc, Some(hit.snap_pos))
            }
            (true, None) => {
                // Case 2: Paged cold. Build paged gpu_cache, then run prefill
                // in chunk-sized pieces so each chunk ends on a boundary — a
                // post-chunk `capture_snapshot_at_chunk_end` grabs GDN state
                // AT that boundary (not mislabeled state-at-end-of-full-prefill).
                // The result is used by the warm turn's `match_prefix_and_lock`
                // + `from_radix_hit` fork.
                let fa_back = fa_backing.clone();
                let fa_back_tq = fa_backing_tq.clone();
                let fa_back_oscar = fa_backing_oscar.clone();
                let mtp_back = mtp_backing.clone();
                let coord_arc = coord.unwrap();
                let mut gc = {
                    let coord_guard = coord_arc.lock()
                        .map_err(|_| anyhow::anyhow!("coord mutex poisoned"))?;
                    let backend = coord_guard.backend().ok_or_else(|| {
                        anyhow::anyhow!("Paged mode but coordinator has no backend")
                    })?;
                    GpuSessionCache::from_session_with_paged(
                        &session, weights, gpu, backend,
                        gdn_pool.clone(), fa_back, fa_back_tq, fa_back_oscar, mtp_back,
                        coord_arc.clone(),
                    )?
                };
                gc.allocate_paged_blocks(coord_arc, prompt_ids.len())?;

                // Enable TurboQuant BEFORE prefill so prefill_with_cache can
                // write KV directly to the TQ paged pool.
                if let Some((key_mode, skip_layers)) = tq_key_mode_from_env(&session) {
                    gc.enable_turboquant(
                        gpu, session.max_context, weights.n_kv_heads, weights.head_dim,
                        &skip_layers, key_mode,
                    )?;
                }
                // OSCAR INT2 (#528): sibling of the TQ-enable above; no-op
                // unless LAIATH_KV_FORMAT=oscar_int2.
                maybe_enable_oscar(&mut gc, gpu, &session, weights)?;
                // Prompt-offset hint (plan K5b (2)): the ladder keeps P.
                if let Some(b) = config.snapshot_boundary {
                    gc.pin_snap_pos = Some(b);
                }

                // Chunked prefill — bounds peak scratch memory to ~chunk_size
                // positions (~50 MB at 512) instead of scaling with prompt
                // length (would be ~14 GB at 32K). Each chunk calls
                // prefill_from_pos which allocates+frees ScratchBuffers
                // per chunk. Chunk 1 uses prefill_with_cache (pos=0),
                // subsequent chunks use prefill_from_pos (pos>0).
                let prefill_chunk_size: usize = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
                    .ok().and_then(|s| s.parse().ok())
                    .unwrap_or(512);

                let r = {
                    let _s = trace_span!("prefill_paged_cold_chunked",
                        "prompt_tokens={} chunk_size={}", prompt_ids.len(), prefill_chunk_size);

                    let total_len = prompt_ids.len();
                    let mut last_result;

                    // Issue #1059: `owned_images` is a mutable working copy of
                    // `pending_vits` (absolute-positioned) that gets its
                    // `cached_embedding` folded back in after each chunk's
                    // ViT-forward MISS, so a later chunk touching the same
                    // image's tail rows reuses the already-computed embedding
                    // instead of re-running the GPU ViT forward. Mirrors the
                    // AR path's `slot.pending_images[idx].cached_embedding`
                    // write-back (state.rs).
                    let mut owned_images: Vec<super::forward::qwen::mrope::PendingVitSplice<'_>> =
                        pending_vits.to_vec();
                    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();

                    // Prompt-offset hint (plan K5b (2)): a P strictly inside the prompt
                    // forces the chunked branch so a chunk ends exactly at P.
                    let boundary_inside = config.snapshot_boundary
                        .is_some_and(|b| b > 0 && b < total_len);
                    if total_len <= prefill_chunk_size && !boundary_inside {
                        let cv = intersect_chunk(&owned_images, 0, total_len);
                        last_result = Some(prefill_with_cache_int4(
                            weights, &prompt_ids, &mut session, gpu, Some(&mut gc),
                            cv, &mut computed_embeddings,
                        )?);
                    } else {
                        // MID-SEQUENCE SNAPSHOT FIX (2026-06-07): the design
                        // (OFFLOAD-REDESIGN §spill-trigger-timing) is "capture one GDN
                        // snapshot at EACH prefill chunk end" — that is what lets
                        // a PARTIAL-prefix radix hit select a snapshot `<= matched`
                        // and `restore`/fork it (the whole point of GDN offload on
                        // long contexts). The AR path honors this (state.rs:4445);
                        // the MTP cold-prefill loop below previously captured NOTHING
                        // per chunk — only one tail snapshot post-prefill (line ~515)
                        // — so a 6553-tok context had snaps only at the tip and every
                        // partial hit fell back to cold replay (measured: sel_pos=-1).
                        // Capturing per chunk end deposits snaps at {chunk_size,
                        // 2·chunk_size, …}; boundedness is the existing
                        // BOUNDARY_CAP_PER_ENTRY=4 geometric-bucket eviction inside
                        // `capture_snapshot_at_chunk_end`.
                        let snap_tree: Option<std::sync::Arc<laiath_cache::radix::RadixTree>> =
                            coord_arc.lock().ok().and_then(|g| g.radix_tree().cloned());

                        // P2 (Gemma4 SWA modulo-ring small slab, §5.6a): no
                        // per-chunk eviction needed — the SWA block-table maps
                        // logical page `P → P % S`, so a fresh page's write
                        // overwrites the oldest (out-of-window) slot in place.
                        // The mark-free evict path was removed (§4d).

                        // Chunk 1: uses prefill_with_cache (session.pos == 0).
                        // Issue #1059: chunk 2+ below can now also carry image
                        // tokens (any image's absolute span straddling this
                        // chunk boundary), via `intersect_chunk` + the
                        // per-chunk fold-back of `computed_embeddings`.
                        // FIX3 (F3): `snap_target` (the image-end cut of the final
                        // natural chunk) is folded into the unhinted grid; P is the
                        // one extra cut and its pieces join their MTP hidden rows.
                        let snap_target: Option<usize> = owned_images
                            .iter()
                            .map(|im| im.splice_start + im.splice_len)
                            .max();
                        let plan = hint_chunk_plan(
                            0, total_len, prefill_chunk_size,
                            config.snapshot_boundary, snap_target,
                        );
                        let mut carry: Option<Vec<f32>> = None;
                        let chunk1_end = plan[0].0;
                        let chunk1 = &prompt_ids[..chunk1_end];
                        let cv = intersect_chunk(&owned_images, 0, chunk1_end);
                        let mut res1 = prefill_with_cache_int4(
                            weights, chunk1, &mut session, gpu, Some(&mut gc),
                            cv, &mut computed_embeddings,
                        )?;
                        join_hidden_rows(&mut res1, &mut carry, plan[0].1);
                        last_result = Some(res1);
                        for (idx, emb) in computed_embeddings.drain(..) {
                            if let Some(im) = owned_images.iter_mut().find(|im| im.image_index == idx) {
                                im.cached_embedding = Some(emb);
                            }
                        }
                        // chunk1_end < total_len here (else-branch ⇒ total_len >
                        // prefill_chunk_size), so this is an intermediate boundary
                        // worth a mid-sequence snapshot. The tail is captured
                        // separately post-prefill, so skip when at total_len.
                        if session.pos < total_len {
                            gc.capture_snapshot_at_chunk_end(
                                session.pos, 0, snap_tree.as_deref(),
                                gdn_snapshot_policy, None, None,
                            );
                        }

                        // Vision prefix-cache (issue #1417 S5): force a
                        // Cache-kind GDN snapshot at the first legal boundary
                        // at/after every pending image's end, so a later
                        // turn's radix hit can select a post-image snapshot
                        // (S6) instead of falling into the #1417 "dead zone"
                        // (image sits inside what would otherwise be the
                        // LAST chunk, whose own end == total_len is skipped
                        // by the `pos < total_len` gate below). Only the
                        // *final* chunk needs the split — any earlier
                        // (genuinely intermediate) chunk boundary already
                        // captures a snapshot unconditionally, so if that
                        // boundary already lands at/after the image there is
                        // nothing to force. `owned_images` holds each
                        // image's absolute, un-intersected span (`intersect_chunk`
                        // only mutates the per-call `cv` copy), so
                        // `splice_start + splice_len` is the image's true end.
                        // (`snap_target` is computed above, with the chunk plan.)

                        // Chunk 2+: uses prefill_from_pos
                        let mut pos = chunk1_end;
                        for &(chunk_end, joins_next) in &plan[1..] {
                            let chunk = &prompt_ids[pos..chunk_end];
                            let last_token_pos = pos + chunk.len() - 1;
                            gc.ensure_paged_block_capacity(coord_arc, last_token_pos)?;
                            let cv = intersect_chunk(&owned_images, pos, chunk.len());
                            let mut res = prefill_from_pos_int4(
                                weights, chunk, &mut session, gpu, Some(&mut gc), pos, cv,
                                &mut computed_embeddings,
                            )?;
                            join_hidden_rows(&mut res, &mut carry, joins_next);
                            last_result = Some(res);
                            for (idx, emb) in computed_embeddings.drain(..) {
                                if let Some(im) = owned_images.iter_mut().find(|im| im.image_index == idx) {
                                    im.cached_embedding = Some(emb);
                                }
                            }
                            pos = chunk_end;
                            // Per-chunk-end snapshot for intermediate boundaries
                            // (the final chunk's tail is covered post-prefill).
                            if pos < total_len {
                                gc.capture_snapshot_at_chunk_end(
                                    session.pos, 0, snap_tree.as_deref(),
                                gdn_snapshot_policy, None, None,
                                );
                            }
                        }
                    }
                    last_result.unwrap()
                };
                (r, gc, None)
            }
            (false, _) => {
                // Case 3: bench (no coord). Byte-identical to pr-196 HEAD.
                let r = {
                    let _s = trace_span!("prefill", "prompt_tokens={}", prompt_ids.len());
                    prefill_soa(weights, &prompt_ids, &mut session, gpu)?
                };
                let gc = GpuSessionCache::from_session_standalone(&session, weights, gpu)?;
                (r, gc, None)
            }
        };

    // TurboQuant KV cache: enable for Case 3 (bench). Paged cases (1 & 2)
    // already enabled TQ before prefill above.
    if !gpu_cache.kv_format.is_turboquant() {
        if let Some((key_mode, skip_layers)) = tq_key_mode_from_env(&session) {
            gpu_cache.enable_turboquant(
                gpu, session.max_context, weights.n_kv_heads, weights.head_dim,
                &skip_layers, key_mode,
            )?;
        }
    }
    // OSCAR INT2 (#528): sibling of the TQ-enable above; no-op unless
    // LAIATH_KV_FORMAT=oscar_int2.
    maybe_enable_oscar(&mut gpu_cache, gpu, &session, weights)?;

    // ADR-018 Change B: this legacy single-request CLI/bench driver has no
    // engine-level `GdnPertokPool` to borrow — it owns one locally, sized
    // for the single in-flight session it ever verifies (slot 0).
    let mut pertok_pool = super::gdn_pertok_pool::GdnPertokPool::new(1);
    const GDN_POOL_SLOT: usize = 0;

    // P2.7-b Row 1 A2: capture a GDN snapshot at end-of-prefill so the
    // warm turn's `match_prefix_and_lock` has a snap_pos ≤ matched_len.
    //
    // Uses `capture_snapshot_at_chunk_end` (no interval gate) so short
    // replay windows still get a snapshot. Captures at `session.pos - 1`
    // so the lookup filter `p < prompt_len` passes for identical-prompt
    // warm requests (where prompt_len == session.pos). Replay cost: 1
    // extra token (negligible). See issue #459.
    if paged_mode && session.pos > 0 {
        let prev_pos = mtp_replay_start.unwrap_or(0);
        let tree_for_capture = coord
            .and_then(|c| c.lock().ok().and_then(|g| g.radix_tree().cloned()));
        gpu_cache.capture_snapshot_at_chunk_end(
            session.pos - 1,
            prev_pos,
            tree_for_capture.as_deref(),
            gdn_snapshot_policy,
            None,
            None,
        );
    }

    // Token 0 of a sampled or logprobs request comes from the host prefill row, as on AR.
    let greedy_first = argmax(&prefill_result.logits);
    let (first_token, first_lp) = match sampling.as_deref_mut() {
        None => (greedy_first, None),
        Some(s) => first_row_token(s, &prefill_result.logits, weights.vocab_size, greedy_first)?,
    };
    let first_text = tokenizer.decode(&[first_token]);
    // Set once `on_token` reports a cancel; no further token is drawn or emitted.
    let mut cancelled = !on_token(first_token, &first_text, first_lp);

    let mut generated = vec![first_token];
    if config.stop_on_eos && tokenizer.is_eos_like(first_token) {
        return Ok(SpeculativeStatsSoa {
            generated, cancelled, total_drafted: 0, total_accepted: 0,
            rounds_step0_survived: 0, rounds_step1_survived: 0, rounds_total: 0,
            prefill_ms: t_prefill.elapsed().as_millis() as u64,
            decode_ms: 0,
            finalize_info: None,
        });
    }

    // Hidden state from prefill for first MTP draft
    let mut last_hidden = prefill_result.hidden_state
        .expect("prefill must return hidden_state for MTP");

    // Build MTP side-channel from gpu_cache (if Paged AND MTP block-table present).
    // Required for any paged MTP kernel call — bench path ignores this.
    let mtp_paged: Option<super::mtp::MtpPagedSideChannel> = {
        if gpu_cache.mtp_block_table_dev.is_some() {
            let bt = gpu_cache.mtp_block_table_dev.as_ref().unwrap().as_ptr();
            let blocks_per_session =
                session.max_context.div_ceil(gpu_cache.page_size) as i32;
            Some(super::mtp::MtpPagedSideChannel {
                block_table_dev: bt,
                page_size: gpu_cache.page_size as i32,
                n_blocks_per_session: blocks_per_session,
            })
        } else {
            None
        }
    };

    // Build MTP KV cache. Three sub-cases keyed on (radix hit, suffix length):
    //
    //   * Cold (radix_hit=None): full-prompt mtp_prefill covers [0..prompt_len].
    //   * Radix hit + suffix empty (snap_pos == prompt_len): no replay needed —
    //     MTP KV at [0..snap_pos) is either reused-from-pool (mtp_filled=true)
    //     or absent (mtp_filled=false; AR-insert × MTP-hit gap per PRD R2).
    //   * Radix hit + suffix non-empty: replay MTP over [snap_pos..prompt_len].
    //     This is REQUIRED regardless of mtp_filled, because the warm session's
    //     suffix tokens typically diverge from the cold session's at the final
    //     few positions (e.g. WL-03 `def calculate_average(` vs `def calculate_median(`),
    //     so stale MTP KV from cold's suffix would poison the draft stream.
    //     mtp_filled=true just means positions [0..snap_pos) are already in the
    //     shared MTP pool and do NOT need replay.
    //     mtp_filled=false means positions [0..snap_pos) are NOT in the pool;
    //     the replay only covers the suffix so [0..snap_pos) stays empty — MTP
    //     draft attention reads FA KV (present from radix-reuse) via the standard
    //     attention path, so drafting still advances; per-position MTP state at
    //     [0..snap_pos) is not consumed after prefill.
    let all_hidden = prefill_result.all_hidden_states
        .expect("prefill must return all_hidden_states for MTP");
    // Stage 2 (Change B): the main model's per-layer scratch is still alive in
    // the session cache and its f32 GDN donor buffers are 100% dead now (MTP
    // prefill runs strictly after the whole main prefill). Hand it to
    // mtp_prefill_soa so the bp_* scratch can overlay onto those donors instead
    // of owning fresh allocs. Immutable borrow — disjoint from `mtp_buf` (the
    // process-global EngineState.mtp_scratch) and `gpu`, so no aliasing.
    let mtp_donor = gpu_cache.chunked_scratch.as_ref();
    // Vision-support epic Gap B: mirror the main model's per-request M-RoPE
    // delta onto the MTP scratch so the draft head's RoPE position (which
    // reads only its own private KV cache position, never `session.pos`)
    // stays aligned after an image prefill shifts `session.pos` semantics.
    // `session.mrope_position_delta` is 0 for every text-only request (set
    // by `prefill_with_cache_qwen`/left at its `Session::new` default of 0
    // otherwise) — bit-identical regression guard for all non-image call
    // sites. Image and video requests are radix-keyed by `radix_key_view`
    // (`laiath-engine::state.rs`, synthetic ids over the item's span head), so a
    // radix-hit replay can carry a vision item; the delta mirrored here is the
    // session delta (a replay derives it via `resume_mrope_delta`).
    mtp_buf.mrope_delta = session.mrope_position_delta;
    match (mtp_replay_start, radix_hit) {
        (Some(snap_pos), Some(_hit)) if snap_pos >= prompt_ids.len() => {
            // Degenerate: prompt ends exactly at snap_pos. No MTP suffix
            // to replay; keep kv_pos aligned so next-token decode lands
            // at the right position.
            mtp_buf.kv.set_kv_pos(snap_pos);
        }
        (Some(snap_pos), Some(_hit)) => {
            // Radix hit with non-empty suffix — replay MTP over
            // [snap_pos..prompt_len]. Covers BOTH:
            //   - mtp_filled=true + divergent suffix: overwrite stale MTP KV
            //     that cold's session wrote for the same positions.
            //   - mtp_filled=false: the AR-insert × MTP-hit fallback.
            // all_hidden came from prefill_from_pos — it covers only the
            // suffix, so the token ids must also be sliced accordingly.
            mtp_buf.kv.set_kv_pos(snap_pos);
            let suffix_ids = &prompt_ids[snap_pos..];
            // TODO(P2.7-c metrics): bump laiath_mtp_radix_replay_copies_total.
            super::mtp::mtp_prefill_soa(
                mtp, weights, &all_hidden, suffix_ids, mtp_buf, gpu, mtp_paged, mtp_donor)?;
        }
        _ => {
            // Cold: full-prompt MTP prefill. P2.7-b: callees no longer reset
            // kv_pos — set it here explicitly so the write lands at 0.
            mtp_buf.kv.set_kv_pos(0);
            super::mtp::mtp_prefill_soa(
                mtp, weights, &all_hidden, &prompt_ids, mtp_buf, gpu, mtp_paged, mtp_donor)?;
        }
    }

    // End of prefill / start of steady-state decode.
    let prefill_ms = t_prefill.elapsed().as_millis() as u64;
    let t_decode = std::time::Instant::now();

    let mut last_confirmed = first_token;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut rounds_step0_survived = 0u32;
    let mut rounds_step1_survived = 0u32;
    let mut rounds_total = 0u32;
    // Track previous session.pos for per-round GDN snapshot capture. The
    // post-prefill capture above consumed `[prev_prefill_pos, session.pos]`,
    // Phase timing accumulators (enabled via LAIATH_MTP_PROFILE)
    let profile = laiath_diag::diag_env!("LAIATH_MTP_PROFILE").is_ok();
    let mut t_draft = std::time::Duration::ZERO;
    let mut t_verify = std::time::Duration::ZERO;
    let mut t_emit = std::time::Duration::ZERO;
    let mut n_rounds = 0usize;

    // Per-phase timestamp capture. Each round collects wall-time markers at
    // known CPU sync points to attribute round-wall to pipeline phases.
    // Enable with LAIATH_MTP_PHASE=1. Only prints at end of run; summary
    // stats avoid per-round log spam.
    let phase_enabled = laiath_diag::diag_env!("LAIATH_MTP_PHASE").ok().as_deref() == Some("1");
    let mut phase_rounds: Vec<[u64; 8]> = Vec::new();
    // Use an absolute timestamp so we can measure inter-round gaps too.
    let t_phase_origin = std::time::Instant::now();
    let phase_labels = ["round_start", "draft_done", "verify_done", "rollback_done", "emit_done", "round_end"];

    let mut _round_idx: u64 = 0;
    // Host copy of the verify rows of a sampled round.
    let mut rows_host: Vec<f32> = Vec::new();
    // A cancel at token 0 skips the loop, so the finalize below still hands back its snapshots.
    while !cancelled && generated.len() < config.max_new_tokens {
        let _t_round_start = std::time::Instant::now();
        // Per-round span. Depth 1 under generate_speculative. Every
        // kernel inside will appear at depth 2+.
        let _s_round = trace_span!(
            "spec_round",
            "n={} generated={}",
            _round_idx, generated.len()
        );
        _round_idx += 1;
        // phase_ts are all ABSOLUTE timestamps since t_phase_origin. That
        // way we can compute both intra-round phase deltas AND inter-round
        // gaps (round_end_N -> round_start_{N+1}).
        let mut phase_ts = [0u64; 8];
        let mut phase_idx = 0;
        phase_ts[phase_idx] = t_phase_origin.elapsed().as_micros() as u64;
        phase_idx += 1;

        // --- 1. Save MTP KV pos for draft-rejection rollback ---
        // (Main-model GDN is NOT touched by mtp_draft_step, so no GDN checkpoint
        // is needed here. Only MTP's own KV cache is modified during drafting.)
        let mtp_kv_checkpoint = mtp_buf.kv.kv_pos();

        // --- 2. Draft K tokens with MTP head ---
        let t1 = std::time::Instant::now();
        let mut draft_tokens = Vec::with_capacity(k);
        let mut draft_token = last_confirmed;
        let draft_start_pos = session.pos; // position after last confirmed token

        // Chained draft: all k draft steps keep their argmax token_id
        // device-resident; we batch the k-int D->H at end of the k-loop.
        // Step 0's input token (`last_confirmed`, host-resident) is pre-
        // written into `argmax_out[7]` (reserved preload slot) as an async
        // H->D, so step 0 can use the same `mtp_draft_step_chained` path
        // as steps 1+. This eliminates all k D->H waits inside the loop.
        let chained_draft = std::env::var("LAIATH_MTP_CHAINED_DRAFT")
            .ok().as_deref() != Some("0")
            && laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_err()
            && k < 8;  // slot 7 reserved as preload
        use std::sync::atomic::{AtomicBool, Ordering};
        static PROBE_SOA: AtomicBool = AtomicBool::new(false);
        if !PROBE_SOA.swap(true, Ordering::Relaxed) {
            eprintln!("[mtp_spec] chained_draft={} k={}", chained_draft, k);
        }
        if chained_draft {
            // Stage last_confirmed into the preload scratch via async H->D.
            mtp_buf.preload_tok_host[0] = last_confirmed as i32;
            unsafe {
                // Slot 7 of argmax_out is the preload target.
                let preload_ptr = mtp_buf.argmax_out.as_mut_ptr().add(7);
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    preload_ptr as *mut u8,
                    mtp_buf.preload_tok_host.as_ptr() as *const u8,
                    std::mem::size_of::<i32>() as i64,
                );
            }
        }

        // Draft phase span — encloses all k MTP draft sub-steps. Opened
        // just for the for-loop; closed by the inner block scope below.
        let __draft_span_guard = trace_span!("draft", "k={}", k);
        for i in 0..k {
            let _s_di = trace_span!("mtp_draft_step", "i={}", i);
            let prev_host_hidden: Option<&[f32]> = if i == 0 {
                Some(last_hidden.as_slice())
            } else {
                None
            };
            let result = if chained_draft {
                let prev_slot = if i == 0 { 7 } else { i - 1 };
                let prev_ptr = unsafe {
                    mtp_buf.argmax_out.as_ptr().add(prev_slot) as *const i32
                };
                super::mtp::mtp_draft_step_chained(
                    mtp, weights, prev_host_hidden, prev_ptr,
                    draft_start_pos + i, mtp_buf, gpu, false, i, mtp_paged,
                )?
            } else {
                super::mtp::mtp_draft_step_soa(
                    mtp, weights, prev_host_hidden, draft_token,
                    draft_start_pos + i, mtp_buf, gpu, false, mtp_paged,
                )?
            };
            if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() && i == 0 {
                let mut indexed: Vec<(usize, f32)> = result.logits.iter().enumerate()
                    .map(|(i, &v)| (i, v)).collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let top5: Vec<String> = indexed[..5].iter()
                    .map(|(id, logit)| format!("{}({:.2})", id, logit)).collect();
                eprintln!("[mtp_draft_top5] pos={} input_tok={} -> draft={} top5=[{}]",
                    draft_start_pos + i, draft_token, result.token_id, top5.join(", "));
            }
            if chained_draft {
                draft_tokens.push(u32::MAX);  // batched D->H below fills these
            } else {
                draft_tokens.push(result.token_id);
                draft_token = result.token_id;
            }
        }
        // Batched D->H of all k draft token IDs in ONE wait. Replaces
        // k separate 4-byte blocking D->Hs (~3 ms each) with one.
        if chained_draft {
            let mut tok_host = vec![0i32; 8];
            mtp_buf.argmax_out.copy_to_host(&mut tok_host)?;
            for i in 0..k {
                draft_tokens[i] = tok_host[i] as u32;
            }
        }
        // Close the "draft" span now — verify is a sibling, not a child.
        drop(__draft_span_guard);
        total_drafted += k;
        if profile { t_draft += t1.elapsed(); }
        if phase_enabled {
            phase_ts[phase_idx] = t_phase_origin.elapsed().as_micros() as u64;
            phase_idx += 1;
        }

        // --- 3. Rollback MTP KV pos for verify ---
        // Draft wrote K/V entries at kv_pos..kv_pos+k that may be rejected.
        // Main-model KV is untouched by drafting, so no main-model rollback.
        mtp_buf.kv.set_kv_pos(mtp_kv_checkpoint);

        // --- 4. Interleaved verify ---
        // verify_tokens = [last_confirmed, draft[0], ..., draft[K-1]]
        let t3 = std::time::Instant::now();
        let mut verify_tokens = Vec::with_capacity(k + 1);
        verify_tokens.push(last_confirmed);
        verify_tokens.extend_from_slice(&draft_tokens);

        let mut accepted = 0usize;
        let mut bonus_token = 0u32;
        let mut bonus_hidden = Vec::new();

        // Batched verify: single forward pass over all M=k+1 verify tokens.
        // Amortizes weight loads (Q4_0 GEMV -> DPAS GEMM at M>=16 threshold, KV
        // layer state + LM head matrix loaded once per pass). Returns
        // per-position argmax + per-position post-norm hidden state.
        //
        // State rollback: `fast_batched_verify` unconditionally advances GDN
        // state + session.pos by M. When some drafts are rejected, the GDN
        // state has integrated past the accepted prefix.
        //
        // Fast rollback path (default): the verify pass emits per-token
        // state snapshots, so rollback is a D->D memcpy from the appropriate
        // snapshot slab. No pre-verify checkpoint needed — skip the 60
        // gpu.alloc + 60 D->D memcpys that would otherwise fire every round
        // (measured 8 ms allocation + ~60 ms copy on Qwen3.6 Arc B390).
        //
        // Legacy rollback path: retain the checkpoint so the old
        // restore_gdn + replay path continues to work when opted in via
        // LAIATH_FAST_ROLLBACK=0.
        let verify_start_pos = session.pos;
        let fast_rollback_env = std::env::var("LAIATH_FAST_ROLLBACK").ok().as_deref() != Some("0");
        let gdn_snapshot = if fast_rollback_env {
            None
        } else {
            Some(gpu_cache.checkpoint_gdn(&session, gpu)?)
        };

        // DIVERGENCE PROBE: on the first round only, compare golden
        // (decode_step_fast x M) argmax + optional per-layer hidden dumps
        // against the batched path. Activated by LAIATH_DIVERGENCE_PROBE=1.
        // Adds per-token hidden dumps when LAIATH_DUMP_DECODE / _BATCHED_VERIFY
        // are set. Exits after the probe.
        // Probe any round specified by LAIATH_DIVERGENCE_PROBE_ROUND (default 1).
        // total_drafted was just incremented by k above, so after round N it
        // equals N*k; current round number = total_drafted / k.
        let probe_round: usize = laiath_diag::diag_env!("LAIATH_DIVERGENCE_PROBE_ROUND")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let current_round = total_drafted / k;
        if laiath_diag::diag_env!("LAIATH_DIVERGENCE_PROBE").is_ok() {
            // Divergence probe requires the legacy checkpoint (we rewind
            // state multiple times). Caller must set LAIATH_FAST_ROLLBACK=0
            // when using the probe.
            let snap = gdn_snapshot.as_ref()
                .expect("LAIATH_DIVERGENCE_PROBE requires LAIATH_FAST_ROLLBACK=0 to populate checkpoint");

            // Golden pass: M x decode_step_fast.
            let mut golden_argmax = Vec::with_capacity(verify_tokens.len());
            for (i, &vtok) in verify_tokens.iter().enumerate() {
                if current_round == probe_round {
                    set_dump_tag(&format!("_tok{i}"));
                }
                let r = decode_step_fast(
                    weights, vtok, &mut session, gpu, Some(&mut gpu_cache),
                    tokenizer.eos_token_id, false, false,
                )?;
                golden_argmax.push(r.next_token);
            }
            set_dump_tag("");

            // Restore state and run batched pass.
            gpu_cache.restore_gdn(snap, &mut session)?;
            session.pos = verify_start_pos;
            let batched_res = fast_batched_verify(
                weights, &verify_tokens, &mut session, gpu, &mut gpu_cache, &mut pertok_pool, GDN_POOL_SLOT,
                tokenizer.eos_token_id, false, false,
            )?;

            let mut mismatches = 0;
            for i in 0..verify_tokens.len() {
                if golden_argmax[i] != batched_res.next_tokens[i] { mismatches += 1; }
            }
            eprintln!("[divergence_probe] round={} M={} golden={:?} batched={:?} mismatches={}",
                current_round, verify_tokens.len(), golden_argmax, batched_res.next_tokens,
                mismatches);

            if current_round == probe_round {
                eprintln!("[divergence_probe] probe round reached — exiting");
                std::process::exit(0);
            }

            // Restore state so the real verify runs on clean state.
            gpu_cache.restore_gdn(snap, &mut session)?;
            session.pos = verify_start_pos;
        }

        let verify_res = {
            let _s = trace_span!("verify", "M={}", verify_tokens.len());
            fast_batched_verify(
                weights, &verify_tokens, &mut session, gpu, &mut gpu_cache, &mut pertok_pool, GDN_POOL_SLOT,
                tokenizer.eos_token_id, false, true,
            )?
        };
        if phase_enabled {
            phase_ts[phase_idx] = t_phase_origin.elapsed().as_micros() as u64;
            phase_idx += 1;
        }
        let verify_ids = verify_res.next_tokens.clone();
        let verify_hiddens = verify_res.hidden_states
            .expect("want_hidden=true must return per-position hiddens");

        // Thinking-budget close cap (issue 387, C5), read once per round before the accept.
        let cap = accept_cap();
        // One entry per kept row `0..=accepted`; empty when no logprobs are asked for.
        let mut kept_lps: Vec<Option<RowLogprobs>> = Vec::new();

        // Sampled: each verify row is drawn as AR draws it until a draw leaves its draft; the accept length and the
        // bonus are the run's. The cap limits the rows, so the RNG steps equal AR's. The rows are read here, before
        // a rollback re-verify overwrites them.
        let mut sampled: Option<(usize, u32)> = None;
        if let Some(SpecSampling { params: Some(params), rng, logprobs, stop_mask }) = sampling.as_deref_mut() {
            let vocab = weights.vocab_size;
            let n_rows = cap.saturating_add(1).min(verify_tokens.len());
            verify_rows_to_host(&gpu_cache, 0, n_rows, vocab, &mut rows_host)?;
            // `generated` ends at this round's `last_confirmed`: the AR penalty history.
            let run = laiath_sampling::sampled_accept(
                &mut rows_host, vocab, &draft_tokens[..n_rows - 1], params, &generated, rng, *logprobs,
                &mut |i, row| apply_stop_mask(row, &stop_mask.ids(generated.len() + i)),
            );
            let Some(accepted_bonus) = run.accepted_bonus() else {
                anyhow::bail!("sampled run has no bonus (accepted {}, {} tokens)", run.accepted, run.tokens.len());
            };
            sampled = Some(accepted_bonus);
            kept_lps = run.logprobs.into_iter().map(Some).collect();
        }

        if let Some((run_accepted, run_bonus)) = sampled {
            // The rows were capped, so the close cap cannot cut a sampled run (and `verify_ids` holds argmaxes).
            debug_assert!(run_accepted <= cap);
            accepted = run_accepted;
            bonus_token = run_bonus;
            bonus_hidden = verify_hiddens[run_accepted].clone();
        } else {
            for (i, _) in verify_tokens.iter().enumerate() {
                let verify_id = verify_ids[i];

                if i < k {
                    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
                        eprintln!(
                            "[mtp_verify_batched] i={}: draft={} verify={} {}",
                            i, draft_tokens[i], verify_id,
                            if verify_id == draft_tokens[i] { "MATCH" } else { "REJECT" },
                        );
                    }
                    if verify_id == draft_tokens[i] {
                        accepted += 1;
                    } else {
                        bonus_token = verify_id;
                        bonus_hidden = verify_hiddens[i].clone();
                        break;
                    }
                } else {
                    bonus_token = verify_id;
                    bonus_hidden = verify_hiddens[i].clone();
                }
            }

            // Close cap: clamp the accepted run before the commit pass, as a natural rejection at row `cap` (slot
            // counterpart state.rs `step_spec_verify` cut). `verify_ids[cap] == draft_tokens[cap]` here: the
            // target's own argmax.
            if accepted > cap {
                accepted = cap;
                bonus_token = verify_ids[cap];
                bonus_hidden = verify_hiddens[cap].clone();
            }

            // Greedy + logprobs: the kept rows, each under its position's AR stop mask.
            if let Some(SpecSampling { params: None, logprobs: Some(top_k), stop_mask, .. }) = sampling.as_deref() {
                let masked: Vec<Vec<u32>> = (0..=accepted).map(|i| stop_mask.ids(generated.len() + i)).collect();
                kept_lps = greedy_rows_logprobs(
                    gpu, &gpu_cache, 0, accepted + 1, weights.vocab_size, &verify_ids[..=accepted], *top_k,
                    stop_mask.eos, &masked,
                )?;
            }
        }

        // Commit pass: if we rejected some drafts, we need to rewind GDN +
        // conv state to the accepted prefix. Two modes:
        //
        //  - Fast rollback (default; opt out with LAIATH_FAST_ROLLBACK=0):
        //    the verify pass emitted per-token state snapshots; a D->D memcpy
        //    from snapshot `n_committed - 1` restores state with zero kernel
        //    replays.
        //  - Legacy: restore the pre-verify checkpoint and replay
        //    fast_batched_verify on the accepted prefix (reruns every layer).
        //
        // In the all-accepted path (common at small k) both paths are no-ops.
        let n_committed = accepted + 1;
        if n_committed < verify_tokens.len() {
            if fast_rollback_env && pertok_pool.m_cap() >= verify_tokens.len() {
                let commit_idx = n_committed - 1;
                gpu_cache.rollback_gdn_to_committed(&pertok_pool, GDN_POOL_SLOT, &mut session, verify_start_pos, commit_idx);
            } else {
                let snap = gdn_snapshot.as_ref()
                    .expect("legacy rollback path requires LAIATH_FAST_ROLLBACK=0");
                gpu_cache.restore_gdn(snap, &mut session)?;
                session.pos = verify_start_pos;
                let _commit = fast_batched_verify(
                    weights, &verify_tokens[..n_committed],
                    &mut session, gpu, &mut gpu_cache, &mut pertok_pool, GDN_POOL_SLOT,
                    tokenizer.eos_token_id, false, false,
                )?;
            }
        }
        if phase_enabled {
            phase_ts[phase_idx] = t_phase_origin.elapsed().as_micros() as u64;
            phase_idx += 1;
        }

        total_accepted += accepted;
        if accepted >= 1 { rounds_step0_survived += 1; }
        if accepted >= 2 { rounds_step1_survived += 1; }
        rounds_total += 1;
        if profile { t_verify += t3.elapsed(); }

        // --- 5. Emit accepted draft tokens + bonus ---
        let t4 = std::time::Instant::now();
        // Never emit past max_new_tokens: a round commits up to k+1 tokens.
        let mut hit_eos = false;
        let mut hit_len = false;
        for i in 0..accepted {
            let tok = draft_tokens[i];
            let text = tokenizer.decode(&[tok]);
            cancelled = !on_token(tok, &text, kept_lps.get_mut(i).and_then(Option::take));
            generated.push(tok);
            if config.stop_on_eos && tokenizer.is_eos_like(tok) {
                hit_eos = true;
                break;
            }
            if cancelled {
                break;
            }
            if generated.len() >= config.max_new_tokens {
                hit_len = true;
                break;
            }
        }

        if hit_len || cancelled {
            break;
        }

        if !hit_eos {
            let mut lp = kept_lps.get_mut(accepted).and_then(Option::take);
            if !(config.stop_on_eos && tokenizer.is_eos_like(bonus_token)) {
                let substituted = bonus_hook(bonus_token);
                if substituted != bonus_token {
                    // The entry belongs to the drawn id; a substituted token carries none.
                    lp = None;
                }
                bonus_token = substituted;
            }
            let text = tokenizer.decode(&[bonus_token]);
            cancelled = !on_token(bonus_token, &text, lp);
            generated.push(bonus_token);
            if config.stop_on_eos && tokenizer.is_eos_like(bonus_token) {
                hit_eos = true;
            }
        }

        if hit_eos || cancelled {
            break;
        }

        if phase_enabled {
            phase_ts[phase_idx] = t_phase_origin.elapsed().as_micros() as u64;
            phase_idx += 1;
        }

        // --- 6. Prepare next round ---
        // Advance MTP KV pos for accepted drafts + bonus token
        mtp_buf.kv.set_kv_pos(mtp_kv_checkpoint + accepted + 1);
        last_confirmed = bonus_token;
        last_hidden = bonus_hidden;
        if profile {
            t_emit += t4.elapsed();
            n_rounds += 1;
        }

        // P2.7-b Row 1 A2: per-round GDN snapshot capture. `session.pos` was
        // advanced by `fast_batched_verify` to `verify_start_pos + n_committed`,
        // then potentially rolled back by `rollback_gdn_to_committed` — either
        // way it now reflects the accepted prefix of this round. Passing
        // `prev_pos_for_snap` as the low watermark avoids re-capturing a
        // snapshot already taken this run.
        if phase_enabled {
            // round_end marker (post-emit, after last_hidden assign).
            // Captured as absolute time since t_phase_origin so we can
            // compute gaps to the next round's round_start.
            phase_ts[phase_idx] = t_phase_origin.elapsed().as_micros() as u64;
            phase_rounds.push(phase_ts);
        }

        if laiath_diag::diag_env!("LAIATH_MTP_DIAG").is_ok() {
            eprintln!(
                "[mtp_diag] round: drafted={k}, accepted={accepted}, bonus={bonus_token}, \
                 total_accepted={total_accepted}/{total_drafted} ({:.0}%)",
                if total_drafted > 0 { 100.0 * total_accepted as f64 / total_drafted as f64 } else { 0.0 }
            );
        }
    }

    // Emit per-phase summary when LAIATH_MTP_PHASE=1 was set.
    if phase_enabled && !phase_rounds.is_empty() {
        // Drop first round (warmup / JIT) then compute per-phase stats.
        let sample = if phase_rounds.len() > 1 { &phase_rounds[1..] } else { &phase_rounds[..] };
        let _n = sample.len() as f64;

        fn stats_soa(mut v: Vec<f64>) -> (f64, f64, f64, f64) {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (mean, v[v.len()/2], v[0], v[v.len()-1])
        }

        eprintln!("[mtp_phase] per-round averages (excluding round 1 warmup), n={}:", sample.len());
        for i in 1..phase_labels.len() {
            let deltas: Vec<f64> = sample.iter()
                .map(|ts| (ts[i].saturating_sub(ts[i-1])) as f64)
                .collect();
            let (mean, med, min, max) = stats_soa(deltas);
            eprintln!("  {:>14} -> {:>14}: mean={:7.0}us median={:7.0}us min={:7.0}us max={:7.0}us",
                phase_labels[i-1], phase_labels[i], mean, med, min, max);
        }

        // Full round wall = round_end[N] - round_start[N]
        let totals: Vec<f64> = sample.iter().map(|ts| (ts[5] - ts[0]) as f64).collect();
        let (mean, med, min, max) = stats_soa(totals);
        eprintln!("  round total (start->end): mean={:.0}us median={:.0}us min={:.0}us max={:.0}us",
            mean, med, min, max);

        // Inter-round wall = next round_start[N+1] - round_end[N]
        let gaps: Vec<f64> = sample.windows(2)
            .map(|w| (w[1][0] - w[0][5]) as f64).collect();
        if !gaps.is_empty() {
            let (mean, med, min, max) = stats_soa(gaps);
            eprintln!("  INTER-ROUND GAP (round_end -> next round_start): mean={:.0}us median={:.0}us min={:.0}us max={:.0}us",
                mean, med, min, max);
        }

        // Round-to-round full period = next round_start - this round_start
        // This is the ACTUAL wall between the same sync points across rounds.
        let periods: Vec<f64> = sample.windows(2)
            .map(|w| (w[1][0] - w[0][0]) as f64).collect();
        if !periods.is_empty() {
            let (mean, med, min, max) = stats_soa(periods);
            eprintln!("  ROUND-TO-ROUND WALL (round_start -> next round_start): mean={:.0}us median={:.0}us min={:.0}us max={:.0}us",
                mean, med, min, max);
        }
    }

    if profile {
        let to_ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        let r = n_rounds.max(1) as f64;
        eprintln!(
            "[mtp_profile] rounds={n_rounds}  per-round avg (ms):  draft={:.2}  verify={:.2}  emit={:.2}",
            to_ms(t_draft) / r, to_ms(t_verify) / r, to_ms(t_emit) / r,
        );
    }

    // Avg tokens per round = avg_accepted + 1 (bonus). This is the actual
    // effective M that the batched verify amortizes weight loads across —
    // higher = more headroom above baseline TPS.
    if n_rounds > 0 {
        let avg_accept = total_accepted as f64 / n_rounds as f64;
        eprintln!(
            "[mtp_diag] avg tokens/round (accept+1) = {:.2}  (rounds={n_rounds}, \
             total_accepted={total_accepted}/{total_drafted}, {:.0}% accept)",
            avg_accept + 1.0,
            if total_drafted > 0 { 100.0 * total_accepted as f64 / total_drafted as f64 } else { 0.0 }
        );
    }

    let decode_ms = t_decode.elapsed().as_millis() as u64;

    // Sync GPU state back to session for multi-turn continuity
    gpu_cache.sync_to_session(&mut session, weights)?;

    // P2.7-b Row 1 A2 (exit): build finalize_info for the caller's
    // radix_insert step, but only on the Paged path. Mirrors the AR finalize
    // in state.rs:1770+ exactly:
    //   - block_refs cloned from fa_block_tables[0] (index-aliased dual-pool)
    //     and duplicated per FA layer to preserve PrefixEntry schema.
    //   - gdn_slot_ids drained from `pending_snapshots` + a final-state
    //     capture at session.pos if no per-boundary snap already covered it.
    //   - kv_bytes / page_size / final_token_len derived from the paged cache.
    // The caller is responsible for inc_ref'ing each BlockId (twice under
    // mtp_filled=true — once for FA pool, once for MTP pool, ADR-12 Q1
    // index-aliasing) and for dec_ref'ing / releasing snapshots on the
    // cancel / error path.
    let finalize_info: Option<SpeculativeFinalizeInfo> = if paged_mode {
        let page_size = gpu_cache.page_size as u32;
        let final_pos = session.pos;
        // P1 (§5.1 Step 5): capture the FA-CLASS full-length sequence into the
        // radix block_refs (NOT `tables.first()`, which is the distinct SWA
        // sequence for Gemma4 since il=0 is SWA). Radix must hold the FA ids so
        // inc_ref / Drop-free stay symmetric on FA ids; SWA ids stay session-
        // private in P1. Qwen all-FA → first non-SWA rank = 0 → unchanged.
        let first_fa = gpu_cache.first_fa_rank();
        let block_refs: Vec<Vec<laiath_cache::memory::BlockId>> = {
            let mut out: Vec<Vec<laiath_cache::memory::BlockId>> = Vec::new();
            if let Some(ref tables) = gpu_cache.fa_block_tables {
                let fa_seq: Vec<laiath_cache::memory::BlockId> = tables
                    .get(first_fa)
                    .map(|t| t.iter().map(|&bid| bid as laiath_cache::memory::BlockId).collect())
                    .unwrap_or_default();
                for _ in 0..tables.len() {
                    out.push(fa_seq.clone());
                }
            }
            out
        };
        // Drain per-boundary snapshots and capture a final-state snap at
        // session.pos if needed. Snapshots past final_pos (possible if the
        // session got truncated mid-flight) are released.
        let gdn_slot_ids: Vec<(usize, laiath_cache::GdnSlotId)> = {
            let mut v: Vec<(usize, laiath_cache::GdnSlotId)> = Vec::new();
            let drained: Vec<(usize, laiath_cache::GdnSlotId)> =
                gpu_cache.pending_snapshots.drain(..).collect();
            if let Some(pool_arc) = gdn_pool.as_ref() {
                for (pos, slot_id) in drained {
                    if pos <= final_pos {
                        v.push((pos, slot_id));
                    } else {
                        pool_arc.dec_ref(slot_id);
                    }
                }
                let already_final = v.iter().any(|(p, _)| *p == final_pos);
                if !already_final {
                    // Pool-pressure guard: finalize snap is always > matched_len
                    // of the next turn (by the 4-token close-tag gap), so it
                    // contributes nothing to sel_pos. When the pool is tight,
                    // capturing it triggers geometric eviction that drops the
                    // highest-useful chunk-boundary snap, degrading sel_pos.
                    let skip_finalize = pool_arc.free_slots().0 < 6;
                    if !skip_finalize {
                        // FR-4 reactive: fetch the radix tree from coord so
                        // pool exhaustion at finalize triggers LRU eviction
                        // rather than silently dropping the final snapshot.
                        let tree_for_capture = coord
                            .and_then(|c| c.lock().ok().and_then(|g| g.radix_tree().cloned()));
                        match pool_arc.capture_with_ple_evict(
                            &gpu_cache.gdn_states, &gpu_cache.gdn_conv_states,
                            gpu_cache.ple_live(&gpu_cache.ple_history),
                            tree_for_capture.as_deref(),
                        ) {
                            Ok(slot_id) => {
                                v.push((final_pos, slot_id));
                                tracing::info!(
                                    event = "radix_snapshot_captured",
                                    pos = final_pos,
                                    slot_id = slot_id.0,
                                    src = "mtp_final",
                                );
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "mtp finalize GDN snapshot failed: {e}; entry keeps only per-boundary snapshots"
                                );
                            }
                        }
                    } else {
                        tracing::debug!(
                            event = "radix_snapshot_skipped_pool_tight",
                            pos = final_pos,
                            free = pool_arc.free_slots().0,
                            src = "mtp_final",
                        );
                    }
                }
                v.sort_by_key(|(p, _)| *p);
            } else {
                // No GDN pool (FA-free or init failed) — drop any drained snaps.
                // pending_snapshots is empty-by-default in that case so this
                // arm is typically unreachable.
                debug_assert!(drained.is_empty(),
                    "pending_snapshots non-empty but gdn_pool is None");
            }
            v
        };
        // kv_bytes matches AR finalize: blocks_per_layer_sum * kv_stride * (K+V) * bf16_sz.
        let kv_stride = weights.n_kv_heads * weights.head_dim;
        let blocks_per_layer_sum: usize = block_refs.iter().map(|v| v.len()).sum();
        let legacy = if !block_refs.is_empty() {
            blocks_per_layer_sum * (gpu_cache.page_size) * kv_stride * 2 * 2
        } else {
            0
        };
        let kv_bytes = crate::model::session_cache::radix_entry_kv_bytes(
            &block_refs,
            gpu_cache.fa_class_block_bytes(),
            legacy,
        );
        Some(SpeculativeFinalizeInfo {
            block_refs,
            gdn_slot_ids,
            page_size,
            final_token_len: final_pos,
            kv_bytes,
        })
    } else {
        None
    };

    Ok(SpeculativeStatsSoa {
        generated, cancelled, total_drafted, total_accepted,
        rounds_step0_survived, rounds_step1_survived, rounds_total,
        prefill_ms, decode_ms,
        finalize_info,
    })
}

/// Statistics from a speculative decoding run (SOA path).
#[cfg(feature = "sycl")]
pub struct SpeculativeStatsSoa {
    pub generated: Vec<u32>,
    /// `on_token` reported a cancel and the run ended there.
    pub cancelled: bool,
    pub total_drafted: usize,
    pub total_accepted: usize,
    /// Stats: number of verify rounds where draft step 0 survived (accepted >= 1).
    pub rounds_step0_survived: u32,
    /// Stats: number of verify rounds where draft step 1 survived (accepted >= 2, k=2 only).
    pub rounds_step1_survived: u32,
    /// Stats: total number of verify rounds completed.
    pub rounds_total: u32,
    /// Wall-time (ms) spent in prefill (main-model forward + mtp_prefill +
    /// GPU cache init). Callers should subtract this from total wall to get
    /// a decode-only TPS that is comparable to AR's reported `tok/s`.
    pub prefill_ms: u64,
    /// Wall-time (ms) spent in the spec-decode loop itself. This is the
    /// "steady-state" decode wall that should be used for per-token TPS.
    pub decode_ms: u64,
    /// P2.7-b Part 2: radix-insert payload. `Some(_)` iff the run used a
    /// Paged `GpuSessionCache` (either via `from_radix_hit` or
    /// `from_session_with_paged`). The caller in `state.rs::run_mtp_speculative`
    /// drains this on success + `!cancelled` to insert a new MTP-filled
    /// `PrefixEntry` under ADR-12 Q2. `None` on bench paths.
    pub finalize_info: Option<SpeculativeFinalizeInfo>,
}

/// Finalize payload for MTP-radix insert (P2.7-b Part 2). Mirrors the AR
/// finalize block in state.rs:1520+ but shaped for the self-contained
/// spec-decode path (which never goes through `handle_open` / `finalize`).
#[cfg(feature = "sycl")]
pub struct SpeculativeFinalizeInfo {
    /// Per-FA-layer BlockId sequence covering `[0..session.pos)`. Caller
    /// must `BlockPool.inc_ref` each unique id before constructing the
    /// `PrefixEntry` (the radix tree owns the refcount).
    pub block_refs: Vec<Vec<laiath_cache::memory::BlockId>>,
    /// `(pos, slot)` GDN snapshots drained from `gpu_cache.pending_snapshots`
    /// + one final-state snapshot at `session.pos` (captured during
    /// finalize). Caller passes these verbatim into `PrefixEntry.gdn_slot_ids`.
    pub gdn_slot_ids: Vec<(usize, laiath_cache::GdnSlotId)>,
    /// Page size copied from `SharedBlockPool.page_size()`. Used for
    /// `PrefixEntry.page_size`.
    pub page_size: u32,
    /// `session.pos` at end of run (prompt_len + generated_len).
    pub final_token_len: usize,
    /// Derived KV-bytes for dual-LRU accounting. Follows the same
    /// formula as state.rs AR finalize: `sum(blocks_per_layer) * page_size
    /// * kv_stride * bf16_sz * 2 (K+V)`.
    pub kv_bytes: usize,
}

#[cfg(test)]
mod tests {
    use super::{hint_chunk_end, hint_chunk_plan};

    /// FIX3 F3 / DA-18: the plan keeps the unhinted grid, P is one extra cut, and the
    /// joined span of the final natural chunk equals the unhinted final chunk.
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn hint_chunk_plan_rows() {
        let cases: &[(usize, usize, usize)] =
            &[(0, 3000, 512), (1100, 500, 512), (1100, 2000, 512), (0, 1600, 4096)];
        for &(start, len, c) in cases {
            let end = start + len;
            let unhinted: Vec<usize> = hint_chunk_plan(start, len, c, None, None)
                .iter().map(|&(e, j)| { assert!(!j); e }).collect();
            // independent reference grid
            let mut want = Vec::new();
            let mut k = 1;
            while start + (k - 1) * c < end { want.push((start + k * c).min(end)); k += 1; }
            assert_eq!(unhinted, want, "none start={start} len={len} c={c}");
            let last_start = if want.len() >= 2 { want[want.len() - 2] } else { start };
            let ps = [Some(start + c), Some(start + c / 2), Some(start + 1), Some(end - 1),
                      Some(start), Some(end), Some(end + 100), Some(start.saturating_sub(1)),
                      Some(last_start + 1)];
            for p in ps {
                let plan = hint_chunk_plan(start, len, c, p, None);
                let ends: Vec<usize> = plan.iter().map(|&(e, _)| e).collect();
                let inside = p.is_some_and(|b| b > start && b < end);
                let mut exp = unhinted.clone();
                if let (true, Some(b)) = (inside, p) {
                    if !exp.contains(&b) {
                        let i = exp.partition_point(|&e| e < b);
                        exp.insert(i, b);
                    }
                }
                assert_eq!(ends, exp, "p={p:?} start={start} len={len} c={c}");
                assert_eq!(*ends.last().unwrap(), end);
                // joined span of the final natural chunk == the unhinted final chunk span
                let mut i = plan.len() - 1;
                while i > 0 && plan[i - 1].1 { i -= 1; }
                let span_start = if i == 0 { start } else { plan[i - 1].0 };
                assert_eq!(span_start, last_start, "span p={p:?} start={start} len={len} c={c}");
                assert!(!plan.last().unwrap().1);
                assert_eq!(plan.iter().filter(|x| x.1).count(), usize::from(ends.len() > unhinted.len()));
            }
        }
        // extra_cut (image-end cut) splits only the final natural chunk of a multi-chunk window
        let cut = hint_chunk_plan(0, 1200, 512, None, Some(1100));
        assert_eq!(cut, vec![(512, false), (1024, false), (1100, false), (1200, false)]);
        assert_eq!(hint_chunk_plan(0, 1200, 512, None, Some(700)), vec![(512, false), (1024, false), (1200, false)]);
        assert_eq!(hint_chunk_plan(0, 400, 512, None, Some(200)), vec![(400, false)]);
    }

    /// Plan K5b (2): `hint_chunk_end` returns the boundary only when strictly inside (pos, natural).
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn hint_chunk_cut_rows() {
        // (pos, natural_end, boundary, expected)
        let rows: &[(usize, usize, Option<usize>, usize)] = &[
            (0, 512, None, 512),
            (0, 512, Some(300), 300),
            (512, 1024, Some(1000), 1000),
            (0, 512, Some(1), 1),
            (0, 512, Some(511), 511),
            (512, 1024, Some(512), 1024),
            (0, 512, Some(512), 512),
            (512, 1024, Some(100), 1024),
            (0, 512, Some(900), 512),
            (0, 512, Some(0), 512),
        ];
        for &(pos, nat, b, want) in rows {
            assert_eq!(hint_chunk_end(pos, nat, b), want, "pos={pos} nat={nat} b={b:?}");
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::cache::GdnGeometry;
    use laiath_cache::LayerType;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_generate_config_soa_default_values() {
        let c = GenerateConfigSoa::default();
        assert_eq!(c.max_new_tokens, 256);
        assert!(c.stop_on_eos);
        assert_eq!(c.mtp_draft_size, 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_tq_key_mode_env_unset_is_none() {
        let session = Session::new(&[LayerType::FullAttention], 1, 8, 16, GdnGeometry::NONE);
        let mode = laiath_cache::KvFormat::from_env_str(
            &std::env::var("LAIATH_KV_FORMAT").unwrap_or_default(),
        );
        let got = tq_key_mode_from_env(&session);
        if mode.is_turboquant() {
            // Process env selects TQ: the result is Some only above the min-context gate.
            let min_ctx: usize = std::env::var("LAIATH_TQ_MIN_CONTEXT")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            assert_eq!(got.is_some(), 16 >= min_ctx);
        } else {
            assert!(got.is_none());
        }
    }
}
