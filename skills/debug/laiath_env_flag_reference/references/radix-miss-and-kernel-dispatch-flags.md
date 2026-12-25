# Radix-miss config and kernel dispatch / perf A-B flags

### Radix-miss config (cache-hit-too-low cases — `debug-decision-tree` Branch N)
These are **config/tuning** variables: they work in every build (no `diagnostics` feature needed). Each has a CLI twin that only sets the env when the env is unset and the CLI value is non-zero (`laiath-api.rs:714-753`); an explicit env wins. Defaults are the ones in the code, checked 2026-12.

| Var / CLI | Default | Effect on radix hit | Where |
|---|---|---|---|
| `LAIATH_PREFILL_CHUNK_SIZE` / `--prefill-chunk-size` | per arch (CLI help: qwen35moe 4096, gemma4 2048, others 512) | GDN snapshot rungs are captured at prefill **chunk ends**: a shared prefix shorter than the first chunk end has no usable rung (KV matches, GDN cannot resume → cold). Gemma 4 reuses only at multiples of the chunk | `laiath-api.rs:726`, `session_cache.rs` |
| `LAIATH_GDN_SNAPSHOT_SLOTS` / `--gdn-snapshot-slots` | 16 (12 with NVMe offload) | Total GDN snapshot pool; ~90 MB/slot on Qwen3.6. `0` disables the pool | `lib.rs:2949`, `gdn_state_pool.rs:893` |
| `LAIATH_GDN_RESERVED_LIVE` | `max_concurrent + 1`, clamped to `slots − 1` | Slots kept for live sessions. `cache_region = slots − reserved_live` bounds the retained ladder; warns `gdn_reserve_clamped` / `gdn_cache_region_small` | `lib.rs:2972`, `gdn_reserve.rs:23` |
| `LAIATH_GDN_BOUNDARY_CAP` | 4 (offload profile sets it to the slot count) | Max rungs retained per radix entry: `min(slots − 2, cap, cache_region)` | `session_cache.rs:1137` |
| `LAIATH_GDN_SNAPSHOT_POLICY` / `--gdn-snapshot-policy` | `geometric` | `recent` keeps the tip-most rungs (multi-turn); `geometric` spreads them | `session_cache.rs:646` |
| `LAIATH_GDN_SNAPSHOT_INTERVAL` | 0 | Mid-decode snapshot cadence; ignored on the prefill path | `session_cache.rs` |
| `LAIATH_POOL_BLOCKS` / `--pool-blocks`, `LAIATH_POOL_CUSHION` / `--pool-cushion` | pool = `max_concurrent × ceil(max_ctx/64) × cushion + 8`; cushion 2 when `max_concurrent <= 1` or offload, else 3 (`--pool-cushion` help text says 1x/3x: stale) | KV block pool shared by live sessions and cached prefixes; eviction is reactive on allocation failure, so a tight pool evicts the cached prefix | `lib.rs:2016`, `lib.rs:2403` |
| `LAIATH_PREFIX_WAIT` / `--prefix-wait` | off | Concurrent same-prefix requests defer behind the peer's pending insert instead of all missing | `laiath-api.rs:736` |
| `LAIATH_RADIX_MIDFLIGHT_SHARE` / `--radix-midflight-share` | off | Publish after every prefill chunk for truly concurrent cold siblings; on sequential workloads it exhausts the GDN pool | `laiath-api.rs:648` |
| `LAIATH_DFLASH2_RADIX` / `--dflash2-radix` | unset: on for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) and Qwen4Moe with a radix route, off otherwise; `0` off | DFlash2 sessions skip the radix cache entirely when it resolves off (`--no-dflash2-radix`, a Qwen3.8-27B target that does not fit device memory, other targets) | `laiath-api.rs:dflash2_radix`, `lib.rs:dflash2_radix_decide` |
| `LAIATH_EVICT_PROTECT_THRESHOLD`, `LAIATH_EVICT_MIN_RESIDENCY_TICKS`, `LAIATH_EVICT_POLICY`, `LAIATH_EVICT_COUPLING` | 2, 0, —, `Independent` (`BundledLeaf` is unimplemented) | GDN-pressure eviction policy | `radix.rs` |
| `LAIATH_GDN_PIN_CAP`, `LAIATH_GDN_PIN_KV_BLOCKS` | unset | Hint pins hold GDN slots / KV blocks outside the evictable set | `state.rs:169`, `radix.rs` |
| `LAIATH_KV_TIERS` / `--kv-tiers`, `LAIATH_KV_SPILL_POLICY`, `LAIATH_GDN_SPILL_POLICY`, `LAIATH_SPILL_FRESH_FINALIZE` | tiers 2; offload profile sets `selective:1` | Offload demote/restore behaviour (needs `LAIATH_NVME_OFFLOAD_DIR`) | `radix.rs`, `laiath-api.rs:806` |
| `LAIATH_TOKENIZE_REUSE`, `_TTL_S`, `_BUDGET_MB` | off | Prompt-reuse tokenizer table (tokenization only, not KV) | `laiath-api.rs` |
| `LAIATH_DEFAULT_THINKING` / `--default-thinking` | `on` | Changes the rendered template, hence the token prefix that the radix key compares | `laiath-api.rs:570` |
| `LAIATH_RADIX_CACHE_MB` | **removed** — setting it has no effect | — | `radix_deprecated_env_noop_test.rs` |

Read these first when a case misses: `LAIATH_HTTP_TRACE_FILE` (diagnostics build) writes the launch argv and every `LAIATH_*` value, `LAIATH_VERBOSE=1` prints `[mem] BlockPool sizing: ...`, `LAIATH_PROMPT_IDS_HASH` logs prompt-id hashes (compare two requests), `LAIATH_RADIX_TAIL_DIAG` and `LAIATH_GDN_TRACE` trace the tail and the ladder, `LAIATH_OFFLOAD_TIMING` the offload path.


### Kernel dispatch / perf A-B (long tail — grep by prefix when bisecting)
| Var family | Purpose | Where |
|---|---|---|
| `LAIATH_SDP_BF16IO`, `LAIATH_DPAS_GGEMV`, `LAIATH_GDN_AB_FUSED`, `LAIATH_SKIP_ROUNDTRIP` | The "TTFT suite" — forced ON at startup unless pinned; server prints a `[perf-defaults]` banner with resolved state (**check this banner first** for perf regressions) | `laiath-api.rs`, `laiath-kernels/src/attention.rs`, `moe_qwen.rs`, `bf16_act.rs` |
| `LAIATH_BATCHED_MOE_*`, `LAIATH_MOE_*` (`SCATTER_V2`, `EXPERT_STREAM*`, `DRAIN_N`, `RECYCLE_N`, `GGEMM_MIN_SEQ_LEN`), `LAIATH_KQUANT_MOE_*`, `LAIATH_BF16_ROUTER` | MoE kernel dispatch A/B (batching, fusion, dequant strategy, scatter version, expert streaming) | `layers/moe_qwen.rs`, `model/scratch.rs` |
| `LAIATH_GEMMA4_*` dispatch (`BATCHED_OPROJ`, `BF16_ROUTER`, `FULLSEQ_MOE`, `WS_DPAS_*`, `WS_MREUSE_DOWN`, `KQ_MIN_NT`, `DECODE_GEGLU_ROWS4`, `PREFILL_M_BUCKET`, `FA_FLASH2`) | Gemma4-specific per-kernel dispatch A/B | `forward/gemma4/*.rs`, `layers/{moe_gemma4,attention_gemma4_decode}.rs` |
| `LAIATH_PREFILL_M64_ONEDNN` (+ `_Q4K`, `_Q4_0`, `_Q5K`, `_Q6K`, `_Q8_0`, `_Q8_0_SOA`), `LAIATH_PREFILL_ONEDNN_DETERMINISTIC`, `LAIATH_PREFILL_SOA_KQ*` | oneDNN vs custom-SYCL dispatch gates per quant format (the bare `LAIATH_PREFILL_M64_ONEDNN` is the coarse switch; `LAIATH_USE_ONEDNN` no longer exists in the code) — see `ONEDNN_INTEGRATION.md` | `model/utils.rs` |
| `LAIATH_BATCHED_DECODE_ORDER` | Default on. `0` = the batched N-session AR decode runs the pre-fix kernels (not batch-invariant: a session's tokens can depend on its co-batched sessions); perf A/B only. Read once. | `model/utils.rs` (`batched_decode_order_enabled`) |
| `LAIATH_DECODE_ORDER_Q8_WR` | Default on. `0` = the decode-order m-row Q8_0 GEMV runs its per-token pass instead of the weight-reuse pass; the two forms are bit-equal. Read once per process in the kernel library. | `laiath-kernels/sycl/esimd_dequant_matvec.cpp` |
| `LAIATH_FORCE_SCALAR_SDP` | Forces scalar (non-vectorized) SDP — use to rule out a vectorized-SDP correctness bug | `layers/attention_qwen.rs` |
| (long tail) `LAIATH_DPAS_GGEMV_M32`, `_GEMV_M`, `LAIATH_MULTI_M_GEMV`, `LAIATH_AOSPARITY_VECACC`, `LAIATH_GDN_QKV_FORCE_AOSPARITY`, `LAIATH_GDN_ESIMD_RESHAPE`, `LAIATH_FA_KV_FUSED*`, `LAIATH_FA_OPROJ_BF16OUT`, `LAIATH_GDN_FUSED_4PROJ`, `LAIATH_GDN_PREFILL_*BF16*`, `LAIATH_BF16_NORM_DIRECT`, `LAIATH_LM_HEAD_BF16IN`, `LAIATH_Q5K_SHUFFLE`, `LAIATH_DISABLE_R95_PREFILL_HD256`, `LAIATH_OSCAR_PREFILL_BF16SDP`, `LAIATH_TQ_PREFILL_BF16SDP` | Narrow attention/GDN/GEMV kernel-variant A/B gates (dtype in/out, fusion, vectorization) — mostly on by default; grep the name in `layers/{attention_qwen,attention_gemma4,gdn}.rs`, `model/utils.rs`, `model/scratch.rs` when bisecting a perf regression | see grep |
