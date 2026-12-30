// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Model loading, weight manager, UMA memory path
pub mod arches;
pub mod eos_mask;
pub mod logits_dump;

/// Per-arch peer modules — PR-2 of the peer-arch decompose epic
/// (issue #643). Sibling-shape skeleton today; PR-3..PR-10 lift bodies
/// from the legacy flat layout (`forward*.rs`, `layers/*_gemma4.rs`,
/// `mtp*.rs`) into `arch::qwen35moe` / `arch::gemma4`.
pub mod arch;

/// Single-source-of-truth predicate for arch dispatch
/// (currently `is_gemma4`). Called from each Qwen phase entry point
/// to fan out to the Gemma 4 sibling. Issue #643.
pub mod arch_dispatch;

/// Per-KV-format dispatcher trait — PR-5 of the peer-arch decompose
/// epic (issue #643). Trait surface only; the 22+ inline KV-format
/// ladders in forward.rs collapse onto these methods in a follow-up
/// implementation PR.
pub mod kv_backend;
pub mod chat_template;
pub mod config;
/// Hadamard activation rotation (`prism.hadamard.*`, Ternary Bonsai): spec, CPU reference, K3 wrapper.
pub mod hadamard;
/// Shared NVMe offload backing store (KV + GDN). The header/format/ModelTag/crc
/// core is host-only (no GPU) so it unit-tests anywhere; the GPU↔host transfer
/// + async writer pieces are sycl-gated within the module.
pub mod disk_backing;
/// Host-RAM tier for the radix prefix cache (`docs/architecture/adr-host-kv-tier.md`
/// Wave 2) — a standalone, byte-budgeted `HostBlobStore` for evicted KV
/// objects, KV SWA-window objects, and GDN snapshots. NOT yet wired into
/// radix/spill/restore/`state.rs` (Waves 3-5). Gated on `sycl` because it is
/// built on `HostBuffer` (`sycl::malloc_host`, pinned, non-migrating —
/// deliberately NOT `expert_host_pool.rs`'s `malloc_shared` allocator; see
/// the module doc for why).
#[cfg(feature = "sycl")]
pub mod host_blob_store;
/// Gemma4 SWA window host-RAM snapshot/restore (issue #1063). Async capture
/// of a chunk-boundary's SWA ring bytes into host RAM, so a later radix hit
/// can restore them before replay instead of attending to whatever the ring
/// currently holds. Host-only (no GPU types), but only ever constructed for
/// the resident (non-offload) Gemma4 config — see `EngineState::from_config`.
pub mod swa_snapshot;
pub mod expert_cache;
/// On-disk SOA expert store for the MoE SSD-offload prototype (Section B of
/// `docs/features/moe-expert-ssd-offload.md`). Gated on `sycl` because it
/// reuses `weights::split_q{4,5,6}k_to_soa`, which are themselves
/// `#[cfg(feature = "sycl")]` (same gate `ExpertCache`'s own
/// `write_soa_planes` sits behind).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub mod expert_ssd_store;
/// Host-side bounded LRU pool of on-disk SOA expert records (Section C of
/// `docs/features/moe-expert-ssd-offload.md`). Gated on `sycl` because it
/// depends on `expert_ssd_store`'s types (same gate).
#[cfg(feature = "sycl")]
pub mod expert_host_pool;
/// Persistent SSD read-thread pool + unlocked claim/read/publish layer fetch.
#[cfg(feature = "sycl")]
pub mod ssd_io_pool;
/// Prefill SOA read-ahead double buffer (Task #6 of
/// `docs/features/moe-expert-ssd-offload.md`). Gated on `sycl` because it
/// depends on `expert_ssd_store`'s types (same gate).
#[cfg(feature = "sycl")]
pub mod expert_prefill_pool;
/// Gemma4 SSD-offload (issue #1172), Step 3: slot-window + expert-id remap
/// pool. Peer to `expert_host_pool::HostSoaPool` (Qwen's design) but built
/// on fixed-size `Q4kSoaExperts`/`Q5_1SoaExperts` "slot arenas" instead of
/// scattered per-expert USM pointers, so existing Gemma4 MoE kernels can
/// consume slot ids in place of expert ids unmodified. Gated on `sycl` for
/// the same reason as its siblings above.
#[cfg(feature = "sycl")]
pub mod expert_slot_pool;
/// dGPU 3-tier SMoE expert offload (VRAM -> pinned host -> SSD): pure,
/// sycl-free tier logic (budget formulas, exclusive host tier, counters).
/// Task `10-08-dgpu-smoe-3tier`.
pub mod expert_tiers;
pub mod mem_budget;
/// Inkling-2 routed-expert offload slot pool, wave split, slot-fill fence and pre-flight guard
/// (task `12-08-inkling-2-mini-enable-s1-quality`, WP7). Host-testable; the production backend is `sycl`-gated.
pub mod inkling2_slot_pool;
/// Shard-mmap cold tier of the dGPU 3-tier expert offload for split GGUF models (qwen4exp): expert
/// byte ranges read straight from the shard mmaps, no combined SSD store. Task `11-10-qwen38-flash-next-iq2xs-s1-quality`, WP8b.
pub mod expert_shard_source;
/// dGPU device-resident expert table: sycl-free plane offsets, maintenance
/// state machine (A/B/C) and prefill gather plan. Task `10-10-dgpu-smoe-perf`.
pub mod expert_table;
/// dGPU table-path expert prefetch: device predictor + measurement probe. Task `10-18-dgpu-prefetch`.
pub mod expert_prefetch;
/// MiniCPM5 router predictor (side GGUF): loader, CPU reference, hit-rate math, device scorer. Task `11-30-minicpm5-s5-predictor`.
pub mod router_predictor;
/// Pure offload-default policy (on/off resolver). Task `10-16-dgpu-smoe-default`.
pub mod moe_offload_policy;
/// CPU-side expert compute for host-tier experts: knobs, policy, windows, stats (sycl-free decisions). Task `10-20-smoe-cpu-expert-impl`.
pub mod cpu_expert;
/// Pure policy fns for the batched-path trim (GDN init plan, resident-GDN gate,
/// last-row offsets, multi-row lm_head / batched GDN projection gates). cfg-free.
/// Task `10-30-batched-path-trim`.
pub mod batched_trim_policy;

/// Per-forward-pass scratch buffers (`ScratchBuffers` struct +
/// `ensure_*` lazy allocators + `alloc_soa` constructor). Peer-shared:
/// both `forward_qwen` and `forward_gemma4` consume this single type.
pub mod scratch;

/// Per-session GPU cache (`GpuSessionCache` + impl + Drop). Holds GDN
/// shadows, FA paged backings, MoE batched scratch, multi-N
/// decode/verify scratch. Peer-shared.
pub mod session_cache;

/// Debug-only DropKV eviction emulation (Gate v2, env `LAIATH_DEBUG_DROPKV_KEEP`).
pub mod dropkv_emu;

/// DropKV eviction round (plan.md C-7/C-8): score, select, move, shrink, release.
pub mod dropkv_round;

/// Forward-pass IO types: `ForwardResult` / `TokenLogprobs` /
/// `MAX_TOP_LOGPROBS_K` / `DecodeOpts` / `FastDecodeResult` /
/// `BatchedDecodeResult` / `BatchedVerifyResult`. Public IO of the
/// forward bodies; peer-shared.
pub mod forward_result;

/// Back-compat shim: the Qwen forward driver moved to
/// `model::forward::qwen` (issue #643 audit follow-up). This shim
/// keeps the historical `crate::model::forward_qwen::*` path working.
#[cfg(feature = "sycl")]
pub mod forward_qwen {
    pub use crate::model::forward::qwen::*;
}

/// Deprecation shim for the historical `model::forward` path.
/// Resolves to `forward_qwen::*` for one release; new code should reach
/// for `model::forward_qwen` directly so the asymmetry vs
/// `model::forward_gemma4` is visible at the use site.
pub mod forward;

pub mod utils;
pub mod kernels;
pub mod layers;
pub mod generate;
pub mod dense;

/// Speculative-decoding draft heads (`dflash`, `gemma4_mtp`).
/// Issue #643: these are NOT peer architectures of the main Qwen /
/// Gemma 4 backbones — they are small auxiliary models that consume
/// hidden states from a main forward pass and feed the speculative
/// decode loop. Their previous `forward_*` filenames misled.
pub mod drafts;
/// Back-compat shim: the Gemma 4 forward driver moved to
/// `model::forward::gemma4` (issue #643 follow-up). This shim keeps
/// the historical `crate::model::forward_gemma4::*` path working
/// for one release.
#[cfg(feature = "sycl")]
pub mod forward_gemma4 {
    pub use crate::model::forward::gemma4::*;
}
pub mod gguf;

/// Qwen 3.5 / 3.6 MTP head (single-layer MoE MTP). Peer of
/// `mtp_gemma4` (the Gemma4Assistant arch loader).
pub mod mtp_qwen;

/// Deprecation shim for the historical `model::mtp` path. Resolves to
/// `mtp_qwen::*` for one release; new code should reach for `mtp_qwen`
/// directly so the asymmetry vs `mtp_gemma4` is visible at the use site.
#[cfg(feature = "sycl")]
pub mod mtp {
    pub use super::mtp_qwen::*;
}

/// Gemma 4 MTP head (Gemma4Assistant arch — 4-layer hybrid SWA+FA dense
/// transformer with pre/post projection and cross-attention to main's KV).
/// Peer of `mtp_qwen` (Qwen 3.5/3.6 single-layer MoE MTP).
#[cfg(feature = "sycl")]
pub mod mtp_gemma4;

/// Qwen4-35B-A3B MTP state: the block-40 MTP KV (contiguous backing, identity block table) and the MTP scratch.
#[cfg(feature = "sycl")]
pub mod mtp_qwen4moe;
pub mod mtp_qwen4moe_policy;
/// Qwen3.8 Flash-Next (qwen4exp) MTP speculative loop (C-LOOP): trunk verify + head draft on the shared round loop.
#[cfg(feature = "sycl")]
pub mod mtp_qwen4exp;
pub mod mtp_qwen4exp_check;
// Gemma 4 MTP forward driver moved to `model::drafts::gemma4_mtp` —
// it is a draft head, not a forward peer (issue #643).
pub mod safetensors;
pub mod tokenizer;
pub mod weight_util;
pub mod ptq1_0;
pub mod quant;
pub mod weights;
pub mod weights_dflash;
pub mod weights_dspine;
mod weights_llama;
mod weights_muse_glimmer;
pub(crate) mod weights_qwen4moe;
/// SMOE (SSD expert-offload) prefill pipelining — Lever A/B of the
/// smoe-pruned-v2-wl14-gaps task: reusable pinned host buffer + reusable
/// `DeviceArena` slot (double-buffered) feeding ONE bulk async H2D copy per
/// layer instead of ~12-14 small synchronous copies, gated behind
/// `LAIATH_SMOE_PREFILL_ARENA` (implied on by `--ssd-moe-enable`/
/// `LAIATH_MOE_SSD_ENABLE=1` as of the flag consolidation; unset/`=0` is
/// byte-identical to the pre-arena path). Gated on `sycl` — depends on
/// `weights`'s `Q4kSoaExperts`/etc and `laiath_kernels::gpu`'s
/// `DeviceArena`/`HostBuffer` (both sycl-only types).
#[cfg(feature = "sycl")]
pub mod prefill_soa_arena;

/// Qwen3.5/3.6-VL ViT (vision-tower) weights, loaded from a separate
/// mmproj GGUF file (`general.architecture = "clip"`). Peer of `mtp_qwen`
/// / `mtp_gemma4`: an independent-GGUF companion loader, own `DeviceArena`,
/// independent of the main model's `WeightCache`.
#[cfg(feature = "sycl")]
pub mod vit;

/// Host-side per-image ViT forward-loop glue (Stage A-D), sequenced on top
/// of `vit::VitWeights`. Phase 4 non-kernel deliverable; see module doc.
#[cfg(feature = "sycl")]
pub mod vit_forward;

#[cfg(feature = "sycl")]
pub mod bf16_act;

// OSCAR G2 (#528): thread-local measurement hook that degrades FA K/V with the
// verified CPU-reference OSCAR roundtrip just before attention, so a prefill
// can be re-run with OSCAR-INT2 KV for end-to-end logit cos-sim. No-op unless a
// context is installed; the production kernel path is separate.
#[cfg(feature = "sycl")]
pub mod oscar_g2;

// W5 — GDN pool live/cache reserve arithmetic, extracted GPU-free so it runs
// in parallel CI (the pool itself is sycl-gated; the reserve math is not).
pub mod gdn_reserve;

// Vision prefix-cache (issue #1417 Track A) — process-level cross-request
// cache of ViT-forward outputs. Pure host-side logic (like
// `forward::qwen::mrope`), so unconditionally compiled and unit-testable
// without the sycl toolchain even though its only production callers
// (EngineState, prefill.rs) live behind that feature.
pub mod vit_output_cache;

// Phase 2.4 (ADR-2) — cross-session GDN snapshot pool. Constructed lazily
// by EngineState; each slot owns f32 (+ optional
// bf16) GDN recurrent + conv state for one radix snapshot boundary.
#[cfg(feature = "sycl")]
pub mod gdn_state_pool;

// Phase 2.6-f (ADR-13) — engine-side backing buffers for the SGLang-style
// paged KV pool. `laiath_cache::SharedBlockPool` is a shape descriptor only
// (no device memory, tier-compliant with `docs/architecture/authoritative-architecture.md` §2.0); the actual
// `DeviceBuffer<u16>` K + V arrays live here, sized from the matching
// descriptor. Construction and lookup both happen at engine-init; the
// int4::prefill paged KV write path reads the pointers via
// `EngineState.shared_fa_kv_backing.as_ref()?.k_ptr(layer_rank)`.
#[cfg(feature = "sycl")]
pub mod shared_kv_backing;

#[cfg(feature = "sycl")]
pub mod mtp_scratch_pool;

// ADR-018 Change B — driver-owned pool of per-token GDN/conv rollback
// snapshots, replacing the old per-session `GpuSessionCache` fields.
#[cfg(feature = "sycl")]
pub mod gdn_pertok_pool;
