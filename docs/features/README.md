# Feature documentation

One page per engine feature, grouped by topic. Each page describes what the feature does, when it is
active, how to configure it and its known limits. Code paths are given as file and symbol names under
`laiath/crates/`. Environment variables are listed in `laiath/crates/laiath-diag/env-registry.md`.

Start with [laiath-engine-feature-matrix.md](laiath-engine-feature-matrix.md): it maps agentic workload
types to the features and docs below.

## API and request handling

| Doc | Topic |
|---|---|
| [completions-endpoint.md](completions-endpoint.md) | `/v1/completions` raw-prompt route |
| [native-decisions-api.md](native-decisions-api.md) | Native `/v1/decisions` endpoint |
| [tool-call-render-parse.md](tool-call-render-parse.md) | Tool-call rendering into the chat template and parsing of model output |
| [tool-call-history-render.md](tool-call-history-render.md) | Rendering of tool-call history scalars |
| [xgrammar-integration.md](xgrammar-integration.md) | Grammar-constrained decoding (llguidance backend; the file name predates the backend) |
| [session-management-api.md](session-management-api.md) | Cache-session admin verbs |
| [kv-lifecycle-placement-hints.md](kv-lifecycle-placement-hints.md) | Per-plan KV retention hints on chat completions |
| [prompt-offset-gdn-pin-hint.md](prompt-offset-gdn-pin-hint.md) | Per-request GDN snapshot pin hint |
| [prompt-reuse-tokenize-table.md](prompt-reuse-tokenize-table.md) | Incremental tokenization of rendered prompts |
| [priority-scheduling.md](priority-scheduling.md) | Request priority levels |

## Scheduling and batching

| Doc | Topic |
|---|---|
| [scheduler.md](scheduler.md) | Scheduler policy and engine driver loop |
| [continuous-batching.md](continuous-batching.md) | Batched decode and verify across sessions |
| [chunked-prefill.md](chunked-prefill.md) | Prefill split into chunks interleaved with decode |
| [cascade-attention.md](cascade-attention.md) | Shared-prefix decode attention |
| [multicard-tp-ep.md](multicard-tp-ep.md) | Two-card tensor and expert parallel serving |

## KV cache

| Doc | Topic |
|---|---|
| [radix-attention.md](radix-attention.md) | Prefix-tree KV cache reuse |
| [radix-nvme-offload.md](radix-nvme-offload.md) | Spill and restore of radix KV and GDN state to NVMe |
| [hierarchical-kv.md](hierarchical-kv.md) | Capacity view of the tiered KV state machine |
| [gdn-snapshot-retention-policy.md](gdn-snapshot-retention-policy.md) | Which GDN snapshots a conversation keeps |
| [swa-ring-radix-interaction.md](swa-ring-radix-interaction.md) | Sliding-window KV ring with radix reuse |
| [turboquant.md](turboquant.md) | KV cache compression |
| [dropkv-kv-eviction.md](dropkv-kv-eviction.md) | Prompt-time KV eviction |
| [tokendance-multi-agent-kv-sharing.md](tokendance-multi-agent-kv-sharing.md) | Multi-agent KV sharing (covered by radix and cascade attention) |

## Speculative decoding

| Doc | Topic |
|---|---|
| [mtp-speculative-decoding.md](mtp-speculative-decoding.md) | Multi-token-prediction head drafting |
| [gemma4-mtp-speculative-decoding.md](gemma4-mtp-speculative-decoding.md) | Gemma 4 MTP |
| [dflash-speculative-decoding.md](dflash-speculative-decoding.md) | DFlash, DFlash2 and DSpine drafters |
| [dspark-speculative-decoding.md](dspark-speculative-decoding.md) | DSpark block drafter |
| [inkling2-mtp-spec.md](inkling2-mtp-spec.md) | Speculative decoding for the Inkling-2 architecture |
| [qwen4exp-mtp.md](qwen4exp-mtp.md) | MTP on the qwen4exp architecture |
| [qwen4moe-mtp-batched.md](qwen4moe-mtp-batched.md) | Batched MTP on Qwen4Moe |

## MoE and expert offload

| Doc | Topic |
|---|---|
| [moe-expert-loading.md](moe-expert-loading.md) | VRAM LRU expert cache for streamed weights |
| [moe-expert-ssd-offload.md](moe-expert-ssd-offload.md) | On-disk expert store with host and tiered pools |
| [dgpu-smoe-3tier-table-mode.md](dgpu-smoe-3tier-table-mode.md) | Three-tier expert table mode on a discrete GPU |
| [smoe-cpu-expert-compute.md](smoe-cpu-expert-compute.md) | CPU-side compute for host-tier experts |
| [minicpm5-dspark-offload.md](minicpm5-dspark-offload.md) | DSpark with expert offload on MiniCPM5 |

## Quantization and weight loading

| Doc | Topic |
|---|---|
| [quant-q3-k.md](quant-q3-k.md) | Q3_K |
| [quant-q5-k-m.md](quant-q5-k-m.md) | Q5_K (Q5_K_M files) |
| [quant-iq-family.md](quant-iq-family.md) | IQ family and type-42 weights |
| [quant-nvfp4.md](quant-nvfp4.md) | NVFP4 |
| [quant-ptq1-0.md](quant-ptq1-0.md) | PTQ1_0 ternary weights |
| [hadamard-rotated-weights.md](hadamard-rotated-weights.md) | Weights stored in a Hadamard basis |
| [split-gguf-loading.md](split-gguf-loading.md) | Multi-file GGUF loading |

## Model-specific features

| Doc | Topic |
|---|---|
| [qwen4moe-model-support.md](qwen4moe-model-support.md), [qwen4moe-batched-decode.md](qwen4moe-batched-decode.md), [qwen4moe-igpu-ssd-ple.md](qwen4moe-igpu-ssd-ple.md) | Qwen4Moe |
| [hyper-connections.md](hyper-connections.md), [hashed-ngram-per-layer-embedding.md](hashed-ngram-per-layer-embedding.md) | qwen4exp architecture components |
| [inkling2-loop-model-support.md](inkling2-loop-model-support.md), [inkling2-concurrency.md](inkling2-concurrency.md), [inkling2-vision-support.md](inkling2-vision-support.md), [looped-layers.md](looped-layers.md) | Inkling-2 |
| [minicpm5-moe.md](minicpm5-moe.md), [minicpm5-router-predictor.md](minicpm5-router-predictor.md) | MiniCPM5 |
| [qwen3vl-vision-support.md](qwen3vl-vision-support.md) | Image and video input |
| [model-forward-contract.md](model-forward-contract.md) | Developer guide: what each model forward owns |

## Registry and tooling files

| File | Purpose |
|---|---|
| [feature-registry.yaml](feature-registry.yaml), [feature-registry.schema.json](feature-registry.schema.json) | Machine-readable feature status registry and its schema |
| [platform-properties.json](platform-properties.json) | Model and platform property list used by harness tooling |
| [test-metadata-registry.md](test-metadata-registry.md) | Test metadata registry and CI test selection |
| [harness-monitor-perf-observability.md](harness-monitor-perf-observability.md) | Harness monitor perf views (a tooling page, not an engine feature) |
| [feature-pool.md](feature-pool.md), `modules/` | Output of the research-cycle script (external signal backlog and archives) |
