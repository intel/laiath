---
type: report
status: DONE
last_reviewed: 2026-10-26
---
# LAIATH Engine Feature Matrix

An index from agentic workload types to the engine features that exist in code, each with the
file that implements it and the doc that describes it. It is a map, not a spec: mechanisms,
eligibility rules and limits live in the linked feature docs. Every feature row was checked
against the code tree; paths are under `laiath/crates/`.

## 1. Workload -> feature map

| Workload | Features (implementation anchor) | What it gives |
|---|---|---|
| Tool calling and API execution | OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`; Anthropic `/v1/messages` and `/v1/messages/count_tokens`; native `/v1/decisions` (`laiath-api/src/server.rs`); SSE streaming (`laiath-api/src/protocol/openai/handler.rs`, `protocol/anthropic/sse.rs`); tool-call parsing (`laiath-api/src/tool_parser/`); grammar-constrained decoding via llguidance (`laiath-grammar/`) | OpenAI- and Anthropic-shaped requests; constrained JSON / tool-call output on the autoregressive path only (see `xgrammar-integration.md`) |
| Multi-turn chat, cross-session reuse | Radix prefix cache with GDN snapshots (`laiath-cache/src/radix.rs`, `mamba_lru.rs`); NVMe spill of cold KV/GDN snapshots with `--nvme-offload-dir` (`laiath-api/src/bin/laiath-api.rs:nvme_offload_dir`; `radix.rs` spill hooks) | Prefix reuse across requests; cold snapshots can move to disk (`radix-attention.md`, `radix-nvme-offload.md`) |
| Fast single-stream decode | Speculative decoding: MTP, DFlash2, DSpark, Gemma 4 MTP (flags `--mtp-gguf`, `--dflash2-draft`, `--dspark-draft`; `laiath-engine-base/src/model/drafts/`, `mtp_qwen.rs`); GDN fused kernels (`laiath-kernels/sycl/esimd_gated_delta_net.cpp`, `bf16_gdn_kernels.cpp`) | Draft-and-verify decode; fused GDN conv / recurrence kernels (`mtp-speculative-decoding.md`, `dflash-speculative-decoding.md`, `gemma4-mtp-speculative-decoding.md`) |
| Multiple concurrent sessions | Continuous batching of decode and verify (`laiath-engine/src/state.rs`, `laiath-runtime/src/scheduler.rs`); cascade shared-prefix decode attention (`laiath-kernels/src/attention.rs`); chunked prefill (`--prefill-chunk-size`, `laiath-api/src/bin/laiath-api.rs:prefill_chunk_size`) | N-session decode / verify forward; shared system-prompt prefix attention computed once (`continuous-batching.md`, `cascade-attention.md`, `chunked-prefill.md`) |
| Memory-constrained deployment | TurboQuant KV (`--kv-cache-dtype turboquant_k3v4` or `turboquant_k8v4`, `laiath-api.rs:kv_cache_dtype`); MoE expert SSD offload with host pool and device expert table (`--ssd-moe-enable`, `laiath-engine-base/src/model/expert_host_pool.rs`, `expert_ssd_store.rs`); optional CPU expert compute (`--moe-cpu-experts`, `laiath-kernels/cpu/cpu_expert.cpp`) | smaller KV; experts paged from SSD through host to device (`turboquant.md`, `moe-expert-ssd-offload.md`, `smoe-cpu-expert-compute.md`, `dgpu-smoe-3tier-table-mode.md`) |
| Long context state | GDN state pool plus radix GDN snapshots (`laiath-cache/src/lib.rs`, `radix.rs`); `LayerType::SlidingWindow` layers for Gemma 4, whose read kernel caps attention at `sliding_window` tokens (`laiath-cache/src/lib.rs`) | bounded state per GDN layer; windowed attention on Gemma 4 SWA layers (`gdn-snapshot-retention-policy.md`, `swa-ring-radix-interaction.md`) |
| Multimodal input | Qwen3-VL vision path with M-RoPE and an mmproj splice (`--mmproj`, `laiath-engine-base/src/model/config.rs`) | images on `qwen35moe` and `qwen35` architectures only; Gemma 4 rejects images at prefill (`qwen3vl-vision-support.md`) |

## 2. Reading guide

- Which features are on by default, and which combinations are refused, is decided per feature and per model architecture. Do not infer it from this table; use the linked doc and `laiath-api --help`.
- Linked feature docs may lag the code; check each doc against the current code.
