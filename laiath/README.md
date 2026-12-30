# LAIATH

High-performance LLM inference engine for Intel Xe3 iGPUs (Panther Lake) and the Arc Pro B70 discrete GPU.

Serves **Qwen3.6 35B-A3B** with MTP speculative decoding, radix prefix caching and continuous batching across concurrent sessions (measured decode rates are in [Supported Models](#supported-models)). Also supports **gemma-4-26B-A4B-it**, **Qwen3.8-27B** (MTP, DSpark, and DFlash2 speculative decoding) , **MiniCPM-V-4.7-35B-A3B** (DSpark, SSD expert offload) and **Qwen4-35B-A3B** (MTP and DFlash2 speculative decoding, 3-tier expert offload). Supported GPUs: Intel Xe3 iGPU (Panther Lake / PTL) and Intel Arc Pro B70 dGPU.

## Prerequisites

> **Quick Start:** For pre-flight dependency checking and the manual Linux / Windows install steps (no installer script exists) see [`docs/setup/PREFLIGHT_GUIDE.md`](../docs/setup/PREFLIGHT_GUIDE.md).

- **Rust** 1.88.0 (pinned in `rust-toolchain.toml`; edition 2024). On a box with no Rust, install `rustup` first (from rustup.rs; not checked on a box), then run `rustup toolchain install 1.88.0 --component rustfmt --component clippy`, the command given in `rust-toolchain.toml`.
- **llguidance / toktrie** — come from crates.io (Cargo.toml); no submodule. The submodule `skills/profiling/vtune-lite` is optional for a build; `skills/optimization/kernel_optimizer` is in-tree.
- **Intel oneAPI Base Toolkit 2026.1.0** (DPC++/SYCL compiler + ESIMD; the only validated version)
- **Linux:** compute-runtime **26.05.37020.3** with IGC **2.28.4** (includes `ocloc`, which is not part of oneAPI on Linux).
- **Intel GPU** — Xe3 iGPU (Panther Lake / PTL) or Arc Pro B70 discrete GPU
- **Windows 11** or Linux with up-to-date Intel GPU drivers. On Linux: the compute runtime packages `intel-opencl-icd libze-intel-gpu1 libze1 libze-dev intel-ocloc clinfo` (with `intel-metrics-discovery` and `xpu-smi` optional), and your user in the `render` and `video` groups (a new login is needed).
- **GGUF model file** — see [Supported Models](#supported-models) (`Qwen3.6-35B-A3B`, `gemma-4-26B-A4B-it`, `Qwen3.8-27B`, `MiniCPM-V-4.7-35B-A3B`, or `Qwen4-35B-A3B`)
- *(optional, for speculative decoding)* a sibling `*-MTP.gguf` draft head, or a DSpark draft checkpoint (Qwen3.8-27B, MiniCPM-V-4.7-35B-A3B) / DFlash2 draft checkpoint (Qwen3.8-27B and Qwen4-35B-A3B)

## Environment Setup

oneAPI SYCL runtime DLLs must be on PATH before any GPU build or run, otherwise binaries fail at launch with `STATUS_DLL_NOT_FOUND`:

```bash
# Windows (Git Bash / MSYS2)
export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:/c/Program Files (x86)/Intel/oneAPI/compiler/2026.1/bin:/c/Program Files (x86)/Intel/oneAPI/ocloc/2026.1/bin:$PATH"

# Linux
source /opt/intel/oneapi/setvars.sh
```

### Linux: installing oneAPI

LAIATH needs two oneAPI components on Linux: the DPC++/C++ compiler (`icpx`) and oneDNN (headers and libraries under `$ONEAPI_ROOT/dnnl/latest`). Use Base Toolkit **2026.1.0**. `ocloc` is not in oneAPI 2026.1 on Linux: install it with the pinned compute-runtime / IGC stack (`docs/setup/PREFLIGHT_GUIDE.md`, Linux step 4).

- With root: add Intel's oneAPI apt repository and key, then `sudo apt-get install -y intel-basekit` (download and install require about 14 GiB peak: ~11 GiB installed plus ~2.3 GiB installer and ~2.3 GiB temporary extraction footprint; if disk is tight, pass `--extract-folder $HOME/.cache/laiath-scratch/<task>/oneapi-extract`).
- Without root: use Intel's offline installer script from the oneAPI download page with the silent options `-a --silent --cli --eula accept` and an install directory you own (`--install-dir`). These flags have not been checked against an installer; confirm them with the installer's `--help` first. Run the installer from a scratch directory outside the checkout, not from the repo root: one run (observed once, not re-checked) extracted about 2 GB of payload into the current directory, and an aborted run leaves it there. Or pass the installer's extract-folder option (`--extract-folder`; not checked, confirm with `--help`). Where the offline installer file is stored for your team is not recorded in the repo; ask the box owner.
- After either route: `source "$ONEAPI_ROOT/setvars.sh"` (default `ONEAPI_ROOT` is `/opt/intel/oneapi`; for a user-mode install it is the directory you chose), then run the post-install check in the oneDNN section below.

The release build also produces `laiath_kernels.dll`, which laiath-api loads implicitly — keep `target/release/` on PATH at runtime:

```bash
export PATH="$PWD/target/release:$PATH"
```

## oneDNN

LAIATH's prefill MoE/GEMM kernels link **oneDNN**. By default `laiath-kernels/
build.rs` resolves it from the active oneAPI install (`$ONEAPI_ROOT/dnnl/latest`,
falling back to the standard install path) — no env var or Git LFS pull needed.
Required components for this build: the oneAPI DPC++/C++ compiler (`icpx`) and oneDNN, plus `ocloc` (from oneAPI on Windows, from the `intel-ocloc` package on Linux). `laiath-kernels/build.rs` reads the oneDNN version from `include/oneapi/dnnl/dnnl_version.h` under the oneDNN root, looks for `include/oneapi/dnnl/dnnl.hpp` there when it resolves the root, and links `-ldnnl`. Post-install check (Linux, after `source "$ONEAPI_ROOT/setvars.sh"`):

```bash
icpx --version
command -v ocloc
test -f "$ONEAPI_ROOT/dnnl/latest/include/oneapi/dnnl/dnnl_version.h" && echo "oneDNN headers present"
test -f "$ONEAPI_ROOT/dnnl/latest/include/oneapi/dnnl/dnnl.hpp" && echo "dnnl.hpp present"
```

A failing line names the missing component. If the combined toolkit installer you used does not ship oneDNN, install the oneDNN component separately or set `DNNL_ROOT` to your own oneDNN install (below).
Release packages are self-contained (SYCL/UR/TBB/oneDNN all copied from the same
build-time install), so there's no version-skew risk between the build machine's
oneDNN and its SYCL runtime.

`build.rs` also co-locates the resolved `dnnl.dll` next to the built `.exe`
(`target/release/dnnl.dll`) automatically, so the Windows loader can't pick up a
different oneDNN off `PATH`. No manual copy step is required.

**`DNNL_ROOT` manual override.** `build.rs` also honors an explicit `DNNL_ROOT`
env var, which wins over the active-oneAPI auto-resolve above. Set it only if
you have your own oneDNN build you deliberately want to link against:

```bash
export DNNL_ROOT="/path/to/your/oneDNN/install"
```

## Build

The API server binary requires the `sycl` feature flag for GPU kernels; the HTTP surface adds `http`. Both `/v1/chat/completions` and `/v1/messages` are mounted unconditionally:

```bash
# OpenAI + Anthropic compatible API server (laiath-api) + engine cdylib.
cargo build \
  -p laiath-engine --features sycl \
  -p laiath-api    --features sycl,http \
  --release

# CPU-only (unit tests, no GPU)
cargo build
```

Dev builds add the `diagnostics` cargo feature to enable debug environment variables (`/version` reports `"diagnostics": true`); shipped builds omit it and ignore those variables. The variable inventory is in `laiath/crates/laiath-diag/env-registry.md`.

Build artifacts land in `target/release/`, including `dnnl.dll` — `build.rs`
co-locates it automatically (see "oneDNN" above), no manual copy step needed.

## Run: OpenAI + Anthropic API Server (laiath-api)

```bash
target/release/laiath-api.exe \
  --gguf /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --max-ctx 8192 --max-concurrent 4

# With MTP speculative decoding (multi-session aware —
# pool scales with --max-concurrent so MTP and continuous batching coexist)
target/release/laiath-api.exe \
  --gguf /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --mtp-gguf /path/to/Qwen3.6-35B-A3B-MTP.gguf \
  --max-concurrent 4 --port 8080

# Gemma 4 26B-A4B-it with MTP (same flag shape as Qwen).
# The api auto-detects the MTP head's GGUF arch (`gemma4_mtp` vs Qwen-shape)
# and routes to the matching forward driver internally; the user passes
# the exact same flags regardless of model family.
# K=2 chained drafting is the default; set LAIATH_GEMMA4_MTP_K=1 to force K=1.
target/release/laiath-api.exe \
  --gguf /path/to/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mtp-gguf /path/to/mtp-gemma-4-26B-A4B-it.gguf \
  --max-concurrent 1 --max-ctx 8192 --port 8080

# Qwen3.8-27B with DSpark speculative decoding.
target/release/laiath-api.exe \
  --gguf /path/to/Qwen3.8-27B-Q4_K_M.gguf \
  --dspark-draft /path/to/Qwen3.8-27B-DSpark \
  --max-concurrent 1 --max-ctx 8192 --port 8080

# Qwen3.8-27B with DSpine speculative decoding (single greedy session;
# --dspine-width 4|8|12|16 sets the verify width, default 16).
target/release/laiath-api.exe   --gguf /path/to/Qwen3.8-27B-Q4_K_M.gguf   --dspine-draft /path/to/<dspine-draft>.gguf   --no-mtp --max-concurrent 1 --max-ctx 16384 --kv-cache-dtype bf16 --port 8080

# Qwen3.8-27B with DFlash2 speculative decoding (block_size fixed at 8
# by the checkpoint's own metadata). The examples here use
# --max-concurrent 1; higher concurrency needs --dflash2-cobatch-width
# (the CI profiles run --max-concurrent 4 --dflash2-cobatch-width 4
# --dflash2-radix) and warns at engine init when the width is below
# --max-concurrent.
target/release/laiath-api.exe \
  --gguf /path/to/Qwen3.8-27B-Q4_K_M.gguf \
  --dflash2-draft /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --no-mtp --max-concurrent 1 --max-ctx 8192 --kv-cache-dtype bf16 --port 8080
```

### API server flags

| Flag | Default | Description |
|------|---------|-------------|
| `--gguf` | (required) | GGUF model path |
| `--host` | `127.0.0.1` | Bind address; a non-loopback address requires `--tls-cert` and `--tls-key` (the server refuses to start otherwise) |
| `--tls-cert <PATH>` | (none) | PEM certificate chain, leaf first, no root (use your organization's PKI/CA bundle). Requires `--tls-key`; serves HTTPS |
| `--tls-key <PATH>` | (none) | PEM private key (PKCS#8, SEC1 or PKCS#1). Requires `--tls-cert`. At start-up the certificate is refused when expired, not yet valid, SHA-1/MD5 signed, or RSA < 2048 / EC < 256 bits; on Unix a key readable by group or others is refused (`chmod 600`) |
| `--tls-min-version <1.2\|1.3>` | `1.2` | Lowest TLS version of the HTTPS listener; `1.3` serves TLS 1.3 only |
| `--tls-ca-bundle <PATH>` (env `LAIATH_TLS_CA_BUNDLE`) | (none) | PEM file of extra CA certificates trusted by the outbound `image_url`/document fetch, added to the built-in roots (validation stays on) |
| env `LAIATH_ALLOW_HTTP_PROXY=1` | (unset) | Accept an `http://` `HTTPS_PROXY` for the outbound fetch CONNECT tunnel (default: refused; the hop to the proxy is plaintext, the tunnelled TLS session is still verified; one warning per process) |
| `--port` | `8080` | Bind port |
| `--enable-admin` | `false` | Mount `/shutdown` and `/v1/admin/*` (off by default; no authentication) |
| `--allowed-host <HOST>` | (none, repeatable) | Extra `Host` header name accepted besides loopback names and the bound IP |
| `--cors-origin` | `off` | CORS policy for read-only endpoints; `off` sends no CORS headers |
| `--max-ctx` | `8192` | Max context length pre-allocated per session |
| `--max-tokens` | `256` | Default max generation tokens |
| `--max-concurrent` | `4` | Max concurrent requests in scheduler. `1` = single-session path; `≥ 2` enables the batched-decode kernels when two or more sessions are eligible. |
| `--mtp-gguf <gguf>` | (auto-detect) | MTP draft GGUF for speculative decoding |
| `--no-mtp` | `false` | Disable MTP even if a sibling `-MTP.gguf` exists |
| `--dspark-draft <path>` | (none) | DSpark draft model (directory or `.gguf`/`.safetensors` file). `Qwen35Dense` arch only; mutually exclusive with `--mtp-gguf` / embedded NextN auto-detect |
| `--no-dspark` | `false` | Disable DSpark even if `--dspark-draft` is set (A/B scripting) |
| `--dspark-block-size N` | `3` | DSpark drafted tokens per round (verify width `N+1`). `0` = use the draft checkpoint's own declared block size (clamped ≤15, verify width ≤16) |
| `--dspark-verify-k N` | `0` (auto: `min(5, block_size)`) | DSpark verify depth K: draft tokens verified per round (verify width `K+1`); K greater than `--dspark-block-size` is refused |
| `--dspark-confidence-threshold <f32>` | (none, opt-in) | DSpark dynamic verify-width truncation via the confidence head's running survival product. Omit to always verify the full drafted block (matches the reference implementation) |
| `--dflash2-draft <gguf>` | (none) | DFlash2 draft checkpoint — a `general.architecture = "dflash"` GGUF (not a DSpark checkpoint). `Qwen35Dense` arch only; mutually exclusive with `--dspark-draft` / `--mtp-gguf` / embedded NextN auto-detect. No block-size flag — the checkpoint's own metadata fixes it at 8 |
| `--no-dflash2` | `false` | Disable DFlash2 even if `--dflash2-draft` is set (A/B scripting) |
| `--dspine-draft <gguf>` | (none) | DSpine draft checkpoint — a `general.architecture = "dflash"` GGUF with `dflash.attention.causal = true` and no selector rank (a DFlash2 file is rejected here, and a DSpine file under `--dflash2-draft`). `Qwen35Dense` arch only; MTP > DFlash2 > DSpark take precedence at init. Single session, greedy requests; grammar, sampled or per-request `engine.disable_mtp` requests, and a busy DSpine slot, fall back to AR |
| `--no-dspine` | `false` | Disable DSpine even if `--dspine-draft` is set (A/B scripting; wins over `--dspine-draft`) |
| `--dspine-width N` | `16` | DSpine verify width: `4`, `8`, `12` or `16` |
| `--kv-cache-dtype <fmt>` | `bf16` | GPU-resident KV cache dtype: `bf16`, `turboquant_k3v4` (3-bit keys + 4-bit values), `turboquant_k8v4` (FP8 E4M3 keys + 4-bit values, near-lossless) |
| `--gdn-snapshot-policy <policy>` | `geometric` | GDN snapshot retention: `geometric` (spreads across deep/mid/tip buckets, best for single-turn/variable-depth reuse) or `recent` (keeps the highest/tip-most snapshots, best for multi-turn conversation) |
| `--gdn-snapshot-slots N` | `0` (engine default: 16 resident-only / 12 offload-on) | Number of GDN boundary-snapshot slots in the init-time slab (~90 MB/slot on Qwen3.6). Effective cache region is `slots − (max_concurrent + 1)` |
| `--pool-cushion N` | `0` (auto: 2x at `max_concurrent<=1` or with NVMe offload, else 3x) | BlockPool sizing multiplier — pool sizes at `max_concurrent × ceil(max_ctx / page_size) × cushion + 8`. Raise for heavy N-turn radix probes. |
| `--pool-blocks N` | `0` (auto: the cushion formula) | Resident KV BlockPool size in 64-token blocks, decoupled from `--max-ctx`. Must hold the retained radix prefix plus all live sessions; too small evicts cached prefixes (`LAIATH_POOL_BLOCKS`) |
| `--prefill-chunk-size N` | `0` (auto: per-arch default — qwen35moe→4096, gemma4→2048, others→512) | Chunked-prefill granularity in tokens. Per-session prefill scratch scales with chunk size, so at `--max-concurrent ≥ 2` the concurrent sessions' scratch sums — set smaller (e.g. `256`) to bound aggregate concurrent-prefill working set |
| `--mmproj <gguf>` | (none) | Vision-tower GGUF for image inputs. Must be passed explicitly (no sibling-file auto-detection); omitting it disables vision support |
| `--kv-tiers N` | `2` | KV demote topology: `1` GPU only, `2` GPU→SSD when an offload dir is set (else GPU→CPU), `3` GPU→CPU→SSD (`LAIATH_KV_TIERS`) |
| `--nvme-offload-dir <path>` | (none) | Enable NVMe KV/GDN offload, spilling cold cache to this directory; applies verified offload-on defaults for the GDN snapshot pool, spill policy, and ladder retention |
| `--http-trace-file <path>` | (none) | When set, appends every inbound HTTP request (method, path, content-type, full body for non-GET) plus response status to this file — useful when an embedding host discards laiath's stdout/stderr so `--log-dir` can't capture the wire |
| `--default-system "..."` | "You are a helpful assistant." | System prompt when client sends none |
| `--profiles-file <json>` | (none) | Virtual model profiles JSON |
| `--model-alias ALIAS=LOCAL_ID` | (none) | Repeatable. Maps an alias to the loaded model id |
| `--engine <id>` | (autodetect) | Override engine selection cascade |
| `--engines-manifest <toml>` | (next-to-exe / user-config) | Override `engines.toml` location |
| `--log-format text\|json` | `text` | Log output format (`LAIATH_LOG_FORMAT` env) |
| `--log-dir <path>` | (none) | Daily-rotating JSON log directory (`LAIATH_LOG_DIR` env) |
| `--list-devices` | `false` | Print the available Level-Zero GPUs (index, name, memory, iGPU/dGPU) and exit; `--gguf` is not required |
| `--device <index>` | (SYCL default GPU) | Select the GPU by Level-Zero device index (see `--list-devices`); `LAIATH_GPU` env still wins |
| `--radix-midflight-share` | `false` | Publish a session's in-progress KV/GDN state to the radix tree after every prefill chunk, so a truly concurrent sibling can fork it. Off by default: a sequential workload gains nothing and the extra nodes exhaust the GDN snapshot pool (`LAIATH_RADIX_MIDFLIGHT_SHARE`) |
| `--dflash2-radix` | `false` | Force radix prefix reuse on for DFlash2 sessions. Default without a flag: default on for a Qwen4Moe target on a discrete GPU (ragged engine at mc > 1; at mc 1 the mc 1 solo route serves radix itself: rung cap `prompt_len - 2047`, `seed_radix_replay_base` + replay ingest, chunk-end rungs, prompt-key publish, echo `[dflash2_solo] radix ...`); default on for a Qwen3.8-27B (`qwen35`) target at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) (at mc 1 the N=1 bypass serves radix itself, as the Qwen4Moe solo route, image requests stay cold; above 1 its scheduler slots serve radix; discrete GPU and PTL iGPU; allocates the engine-wide `shared_fa_kv_backing` + `gdn_state_pool`, about 4-6.5 GB) and off for other DFlash2 targets unless `=1`; on the PTL iGPU a Qwen4Moe target resolves off even with `=1` / the flag (not honoured there). Needs memory headroom for the retained snapshots (`LAIATH_DFLASH2_RADIX`) |
| `--no-dflash2-radix` | `false` | Force DFlash2 radix prefix reuse off (opt out of the Qwen4Moe and Qwen3.8-27B (any mc, when it fits device memory) defaults, the memory opt-out; skips the shared KV/GDN snapshot pools, `LAIATH_DFLASH2_RADIX=0`; at mc 1 the solo route then runs today's path unchanged) |
| `--gemma4-swa-tail-snapshots` | `false` | Gemma 4: honour `prompt_tail_snapshot` (turn tip) and keep `prompt_offset_hint` SWA windows as hint keys; the SWA snapshot stager splits its cap (16) into grid 12 (at most 3 hints) + 4 tips. Off: grid keeps 16, no tip (`LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS`) |
| `--dflash2-cobatch-width N` | (env / default) | DFlash2 co-batch width; a value below `--max-concurrent` logs a warning at engine init |
| `--prefix-wait` | `false` | Concurrent requests with a shared prefix reserve one pending radix insert and defer behind the peer; requests with the same `prompt_offset_hint` share one GDN save (`LAIATH_PREFIX_WAIT`) |
| `--ssd-moe-enable` | `false` | MoE expert offload ON: SSD expert pool + SMOE substitution + reusable-arena pipelined prefill, as one unit. On a dGPU it runs the three-tier VRAM → pinned host → SSD table mode |
| `--no-smoe-substitution` | `false` | With `--ssd-moe-enable`, disable SMOE expert substitution; misses are always loaded exactly |
| `--moe-prefetch` | `false` | dGPU table mode only: next-layer expert prefetch (needs `--ssd-moe-enable`) |
| `--moe-cpu-experts` | `false` | dGPU table mode only: compute host-tier experts on the CPU from the pinned host slots instead of copying them over PCIe (`--moe-cpu-experts-f32` selects f32 instead of int8 numerics) |
| `--device-pin-budget-bytes <N>` | `0` | Budget for device-pinned cache (`LAIATH_DEVICE_PIN_BUDGET_BYTES`) |
| `--dropkv-budget <ratio>` | (off) | DropKV KV eviction: keep this fraction (0–1) of the prompt's KV after prefill, evict 8 tokens every 8 decode steps. Requires `--no-mtp`, `--kv-cache-dtype bf16`, `--max-concurrent 1`, dense qwen35 |
| `--tokenize-reuse` | `false` | Turn the prompt-reuse tokenizer table on (`LAIATH_TOKENIZE_REUSE=1`) |
| `--mtp-draft-size N` | (engine default 2) | MTP draft depth `k` for the Qwen3.6 continuous-batching path, clamped to `1..=8` (`LAIATH_MTP_DRAFT_SIZE`) |
| `--tq-min-context N` | `0` | TurboQuant gate: sessions with a smaller max context keep bf16 KV (`0` = always compress) |
| `--tq-skip-layers <list>` | (none) | Comma-separated FA layer indices that keep bf16 KV under TurboQuant |
| `--default-thinking on\|off` | `on` | Thinking policy for requests with no preference (`LAIATH_DEFAULT_THINKING`); CI and perf runs pass `off` |
| `--raw-completions` | `false` | Make `POST /v1/completions` a raw completion endpoint: the prompt is tokenized as-is, with no chat template (`LAIATH_RAW_COMPLETIONS`) |
| `--decision-config <path>` | (`decision_config.json` beside the GGUF) | Decision-model config for the native decisions endpoint (`LAIATH_DECISION_CONFIG`) |
| `--model-root <dir>` | (none, repeatable) | Directory the `POST /v1/admin/decisions/preflight` endpoint may read GGUF / decision-config files from; the endpoint answers 403 without it |
| `--vit-cache-images N` | `8` | Vision prefix cache: distinct images cached across requests; `0` disables it. Only takes effect with `--mmproj` |
| `--vit-cache-dtype f32\|bf16` | `f32` | Vision prefix-cache storage dtype (`bf16` halves the footprint and is lossy) |
| `--request-log <path>` | (none) | JSONL file of per-request events (`request_start`, `prefill_done`, `request_done`) for offline analysis |
| `--ssd-pool-stats` | `false` | Collect expert-pool hit/miss statistics, exposed in `laiath_metrics.features` (`LAIATH_SSD_POOL_STATS`) |
| `--debug-dump-file <path>` | (none) | JSONL file of periodic engine debug-dump captures, plus one line on a known engine error path |
| `--debug-dump-interval-s N` | `300` | Seconds between periodic captures when `--debug-dump-file` is set |

### Gemma 4 MTP env knobs (optional)

These tune the Gemma 4 MTP path at runtime. They have no effect on Qwen models (the api auto-routes by GGUF arch).

| Env | Default | Effect |
|-----|---------|--------|
| `LAIATH_GEMMA4_MTP_K` | `2` | Chained-draft length. `1` = single draft per round. `2` = K=2 chained drafting (default — ~74% K=2 accept on the broad-corpus benchmark, ~35% throughput vs K=1). |
| `LAIATH_GEMMA4_MTP_USE_MAIN_EMBED` | `1` | When `1` (default): MTP draft uses MAIN's `token_embd` × `sqrt(backbone_hidden=2816)` per HF candidate-generator semantics (~80% K=1 / ~74% K=2 on broad corpus). Set `0` to fall back to MTP-tied embed × `sqrt(mtp_hidden=1024)` — bit-validated debug path; ~10% on broad corpus. |
| `LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM` | unset (post-norm) | Set `1` to feed the pre-output-norm hidden into MTP `pre_projection` instead of post-output-norm. HF semantic is post-norm; this knob exists for ablation. |

**Security defaults.** The server binds to loopback (`127.0.0.1`), sends no CORS headers, leaves `/shutdown` and `/v1/admin/*` unmounted unless `--enable-admin` is set, and refuses requests with an unexpected `Host` header (and admin requests with an `Origin` header). Binding `--host` to a non-loopback address requires `--tls-cert` and `--tls-key` (HTTPS, TLS 1.3 and 1.2 only, Intel TLS BKM Table 29 cipher suites) and also logs a warning; loopback stays plain HTTP unless both are given. With a specific IP bind and a DNS name in the certificate, pass `--allowed-host <dns-name>` (a wildcard bind such as `0.0.0.0` has the Host check off). TLS adds no authentication, so do not expose the port to untrusted networks. Remote `image_url` and document URLs must use `https` (`http` is rejected with 400).

### Endpoints

| Path | Method | Purpose |
|------|--------|---------|
| `/v1/chat/completions` | POST | OpenAI chat (SSE streaming + non-streaming). `tools` array, `thinking: true \| "low"\|"medium"\|"high" \| <integer 1..8192>`, reasoning tokens on `delta.reasoning_content`. |
| `/v1/messages` | POST | Anthropic Messages API. Streaming + non-streaming. `thinking: {type: "enabled", budget_tokens: N}` (0 = unlimited). |
| `/v1/completions` | POST | OpenAI text completions; with `--raw-completions` the prompt is tokenized as-is. |
| `/v1/responses`, `/v1/responses/:response_id` | POST, GET | OpenAI Responses API. |
| `/v1/messages/count_tokens` | POST | Anthropic token counting. |
| `/v1/decisions` | POST | Native decisions endpoint (needs `--decision-config`). |
| `/v1/models`, `/v1/models/:model_id` | GET | Loaded model id (and any registered `--model-alias` mappings). |
| `/version` | GET | Build info, including `diagnostics` (the effective debug-variable switch). |
| `/v1/metrics` | GET | Prometheus text exposition. Dual-scope counters + ttft/tpot/prefill histograms (p50/p95/p99). |
| `/v1/stats` | GET | JSON dual-scope snapshot: `{session, alltime, histograms, saved_at}`. |
| `/v1/stats/reset-session` | POST | Zero session counters; `alltime` untouched. |
| `/health` | GET | Liveness — 200 once listener binds. |
| `/ready` | GET | Readiness — 200 once weights are loaded. Poll before first request. |
| `/shutdown`, `/v1/admin/*` | POST, GET | Admin routes (cache `open_session`, `set_priority`, `pin`, `demote`, `release`; `debug/dump`; `gpu/bw-profile`; `sysman/*`; `decisions/*`). Mounted only with `--enable-admin`; no authentication. |

A per-response sibling key `laiath_metrics` carries `prefill_ms`, `decode_ms`, `decode_tps`, `server_ttft_ms`, `reasoning_tokens`, `content_tokens`, and `finish_reason_detail` — kept outside the standard `usage` block to survive strict OpenAI SDK parsing.

**Thinking budget enforcement**: the numeric budget (OpenAI integer/`"low"`/`"medium"`/`"high"`, or Anthropic `budget_tokens`) is a real constraint, not just a hint — once a request's reasoning-token count hits the budget, the engine force-closes the reasoning section by injecting `</think>` into both the streamed output and the model's own KV, and normal content generation continues from there. Under MTP speculative decoding the close may overshoot the budget by up to K-1 tokens (K = speculative draft depth), since a whole speculative round can be accepted before the check runs. In three cases the enforcement falls back to a stream-only close (the budget is still honoured for API-visible `reasoning_tokens` counting/splitting, but `</think>` is NOT injected into the model's own KV): (a) vocabs with no single-token `</think>` id (text-fallback detection), (b) the legacy Qwen and Gemma4 standalone MTP-bypass decode paths, which have no per-token feedback point into the model, and (c) requests using a grammar session (JSON mode / constrained tool-call decoding), where forcing `</think>` would desync the grammar from the actually-emitted token.

### Example: curl

```bash
# Wait for server readiness
while [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/ready)" != "200" ]; do sleep 2; done

# Non-streaming
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.6-35B-A3B-UD-Q4_K_M","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":100}'

# Streaming
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.6-35B-A3B-UD-Q4_K_M","messages":[{"role":"user","content":"Tell me a joke"}],"stream":true,"max_tokens":100}'
```

### Example: Python (openai SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
response = client.chat.completions.create(
    model="Qwen3.6-35B-A3B-UD-Q4_K_M",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    max_tokens=100,
)
print(response.choices[0].message.content)
```

## Test

```bash
# Rust unit tests (no GPU, no model)
cargo test --workspace

# GPU kernel tests (needs GPU, no model)
cargo test -p laiath-kernels --features sycl --release \
  --test gpu_attention_test \
  --test gpu_elementwise_test \
  --test gpu_gdn_test \
  --test pytorch_reference_test \
  --test gpu_dense_kernels_test \
  -- --test-threads=1

# E2E tests (needs GPU + model file)
LAIATH_TEST_GGUF="/path/to/model.gguf" \
  cargo test -p laiath-core --features sycl --release \
  --test e2e_30_test -- --test-threads=1

# Perf-sweep end-to-end via pytest (needs running laiath-api)
# (a Python environment with pytest and the workloads requirements)
cd workloads/tests_e2e
pytest test_perf_sweep.py::test_perf_sweep_bf16 \
    --base-url http://127.0.0.1:8080/v1 -v
```

`--test-threads=1` is required for GPU tests — parallel `malloc_shared` causes `AllocFailed`.

## Architecture

Rust workspace under `laiath/crates/` (post engine-DLL split, ADR-004 / ADR-005):

```
laiath-kernels       SYCL/ESIMD FFI (dequant-matvec, attention, GDN, MoE, batched-N kernels)
laiath-cache         Block pool, KV session, cache coordinator, RadixTree, LayerType
laiath-sampling      argmax, top-p / top-k nucleus sampling
laiath-model         GGUF parser, tokenizer, chat template, CPU reference impls
(laiath-bench removed; `inspect_gguf` is now a bin of laiath-core)
laiath-runtime       Scheduler (continuous batching, chunked prefill, admission)
laiath-core          Orchestration façade; re-exports from laiath-engine-base
laiath-engine-abi    Stable ABI types between api and engine cdylibs
laiath-engine-base   Forward pass, weights, layers, session, MTP, spec_decode, batched_decode_n_sessions
laiath-engine        Engine cdylib (default + int4-pure paths unified)
laiath-diag          Debug-environment gate and registry (`diagnostics` feature; inventory in `crates/laiath-diag/env-registry.md`)
laiath-api           OpenAI + Anthropic-compatible HTTP server (SSE + non-stream)
laiath-grammar       llguidance / xgrammar integration
laiath-test-meta     Test registry (`laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md`)
laiath-test-macros   `laiath_test` proc macros
```

See [`../docs/architecture/authoritative-architecture.md`](../docs/architecture/authoritative-architecture.md) for the sole normative architecture reference. Any non-trivial change is judged against it; refactors update it in the same PR.

## Key Features

- **ESIMD/DPAS kernels** for Intel Xe3 (Panther Lake) and Arc Pro B70
- **UMA zero-copy** shared-memory architecture on the iGPU (no PCIe bottleneck); on the discrete B70, a three-tier MoE expert offload (VRAM → pinned host memory → SSD)
- **Hybrid attention** GDN (30 layers) + Full Attention (10 layers) for Qwen3.6
- **MoE fused kernel** routes 8/256 experts per token, fully GPU-async
- **Continuous batching** batched-N decode kernels for multi-session inference
- **MTP speculative decoding** (Multi-Token Prediction draft head, multi-session aware)
- **DSpine speculative decoding** (Qwen3.8-27B) — causal block draft with serial refinement and a single wide verify round; byte-equal to AR
- **DSpark / DFlash2 speculative decoding** (DSpark: Qwen3.8-27B and MiniCPM-V-4.7-35B-A3B; DFlash2: Qwen3.8-27B) — external draft-model checkpoints with dynamic verify-width control (DSpark) or a trained candidate-selector verifying a fixed 8-token block (DFlash2)
- **Radix prefix cache** Paged KV + RadixTree + GDN snapshot pool for warm-start prefills
- **KV pin / evict control** — `execution_plan.placement_hints` sets per-request agent role, eviction policy and p0–p3 placement priority up to pinning; `prompt_offset_hint` (UTF-8 byte offset where the shared prefix ends; OpenAI, Completions and Anthropic APIs) pins the GDN snapshot and KV at that position, and `--prefix-wait` makes concurrent requests that share the prefix save it once
- **OpenAI + Anthropic APIs** drop-in compatible HTTP surface
- **Tool calling** OpenAI-compatible function calling with caller-defined `tools`; the engine renders the tool prompt and parses tool calls
- **Config-driven** dimensions from `ModelConfig`; modular: new attention/FFN types = 1 file + 1 enum variant

## Supported Models

| Model | Format | Decode | Notes |
|-------|--------|--------|-------|
| [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/blob/edc6f12e7bb90602ca1d34faecbec9844137b7fe/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf) (UD-Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF/file/view/a2a9fd3585d658243e64acd133f247980392f82b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf) | GGUF Q4_K_M | ~49.2 tok/s single (MTP, PTL) | Primary target |
| [gemma-4-26B-A4B-it](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/b19ae878a3d8d38352d69c370321f94ff98023a0/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf) (UD-Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/unsloth/gemma-4-26B-A4B-it-GGUF/file/view/2269ea6f731256436d9a207880a7a5fa37482264/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf) | GGUF Q4_K_M | ~25.3 tok/s single (MTP, PTL) | 30 layers (25 SWA + 5 FA), 8/128 MoE; MTP speculative decoding + long-context to 32K (SWA KV offload) |
| [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/65ca473c4b541e5be2d509e2407b7d43988dfc90/Qwen3.8-27B-Q4_K_M.gguf) (Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/unsloth/Qwen3.8-27B-GGUF/file/view/d7e4524557ccb88b39f5ab3a925f62f7fec49502/Qwen3.8-27B-Q4_K_M.gguf) | GGUF Q4_K_M | ~77.6 tok/s single (DFlash2, B70) | 64 layers (48 GDN + 16 FA), dense FFN; MTP, DSpark, DFlash2, and DSpine speculative decoding |
| [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M) (UD-Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/tree/665334bb323f5d8132b7589111c5e794695a14a1/UD-Q4_K_M) | GGUF Q4_K_M (~35.2 GB, two files) | ~307.9 tok/s single (DFlash2, B70; 1K to 32K average) | `qwen4moe` arch, 40 layers (30 GDN + 10 FA), MoE 8/256 experts; MTP and DFlash2 speculative decoding, vision, 3-tier expert offload |
| [MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf/blob/79be4992b5d7a100c5976b9c309cf7f68ba7f141/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf) (Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/openbmb/MiniCPM-V-4.7-35B-A3B-gguf/file/view/5fcbaa6634a98f5c8c52cd199ca93682cfaedb28/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf) (newer file revision) | GGUF Q4_K_M (~21.2 GB) | DSpark 1.24–1.32× over AR, 1K–16K context | `qwen35moe` arch, 40 layers (30 GDN + 10 FA), MoE; DSpark speculative decoding and SSD expert offload |
| [Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/f71afa90d5f8f07f0518b6105eaf9b50e2c6d210/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf) (PTQ1_0, MTP) · [ModelScope](https://www.modelscope.cn/models/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/file/view/7d514b3e5efec2964456e23ddf012cc209b71ca8/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf) | GGUF PTQ1_0 (~6.2 GB) | ~29.2 tok/s single (MTP, PTL) | `qwen35` arch, 65 layers, dense FFN, Hadamard-rotated ternary weights; the Q2_0 and PQ2_0 `-mtp` files of the same commit are also in use |
| [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/b74025117049301344ce12fd704b2059fda58811/MiniCPM5-2B-Q4_K_M.gguf) (Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/openbmb/MiniCPM5-2B-GGUF/file/view/7b592407d80c86fd561a9a02411a504b6bd96b88/MiniCPM5-2B-Q4_K_M.gguf) | GGUF Q4_K_M (~1.6 GB) | ~217.9 tok/s single (B70) | `llama` arch, 42 layers, dense |
| [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/19bf97a66719d0165f6f8082a9d59581912a3863/Inkling-2-Mini-UD-Q4_K_M.gguf) (UD-Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/unsloth/Inkling-2-Mini-GGUF/file/view/3e31b8fa95d7c8339b4180adf1e8c6f1e060dcdd/Inkling-2-Mini-UD-Q4_K_M.gguf) | GGUF Q4_K_M (~16.6 GB) | ~19.5 tok/s single (no draft, PTL) | `inkling2_loop` arch, 24 layers, MoE 8/128 experts; MTP speculative decoding, batched decode |

The Qwen4-35B-A3B rate is the average over the 1K to 32K perf-sweep prompts at commit `0e5f91d41` (issue 553). The other decode rates, except the MiniCPM-V row, are measured with one session at temperature 0, one run each, best of the perf-sweep 1K to 8K prompts (about 600 to 6,500 prompt tokens), engine at commit `dad88ad04`. PTL is a Panther Lake iGPU (Arc B390); B70 is an Arc Pro B70 dGPU.

## Tool Calling

LAIATH supports OpenAI-compatible function calling: pass your own `tools` array and read `tool_calls` from the response.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="dummy")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "What is the weather in Paris?"}],
    tools=tools,
)
print(response.choices[0].message.tool_calls)
```

## Documentation

| Doc | Description |
|-----|-------------|
| [`../docs/architecture/authoritative-architecture.md`](../docs/architecture/authoritative-architecture.md) | Sole normative architecture reference |
| [`../docs/features/continuous-batching.md`](../docs/features/continuous-batching.md) | Continuous batching feature spec (5-step scheduler, MTP integration, EWMA chunk sizing) |
| [`../docs/features/chunked-prefill.md`](../docs/features/chunked-prefill.md) | Chunked-prefill feature spec |
| [`../docs/features/radix-attention.md`](../docs/features/radix-attention.md) | Radix prefix cache + GDN snapshot pool |
| [`../docs/features/kv-lifecycle-placement-hints.md`](../docs/features/kv-lifecycle-placement-hints.md) | `execution_plan` placement hints (role, eviction policy, p0–p3 priority, pin) |
| [`../docs/features/prompt-offset-gdn-pin-hint.md`](../docs/features/prompt-offset-gdn-pin-hint.md) | Prompt-offset GDN pin hint and `--prefix-wait` save dedup |
| [`../docs/features/mtp-speculative-decoding.md`](../docs/features/mtp-speculative-decoding.md) | MTP draft head architecture |
| [`../docs/features/`](../docs/features/) | Feature specs, one file per feature (machine-readable index: `feature-registry.yaml`) |
| [`../docs/models/`](../docs/models/) | Per-model roofline and performance analysis reports |
| [`../docs/LAIATH_manifesto.md`](../docs/LAIATH_manifesto.md) | Project governance |
| [`../CLAUDE.md`](../CLAUDE.md) | Laiath harness entry |
