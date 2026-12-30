---
type: reference
---

# Try the engine

LAIATH's experimental inference engine runs GGUF models on Intel GPUs (Panther Lake Xe3 iGPU and Arc Pro B70) and serves an OpenAI-compatible and an Anthropic-compatible HTTP API. There are no prebuilt packages: you build it from this repository.

To work on the engine with the AI harness instead, see [Try the harness](try-the-harness.md). Flags, environment variables and test commands in full are in [`laiath/README.md`](../../laiath/README.md).

## 1. What you need

| Item | Requirement |
| --- | --- |
| GPU | Intel Panther Lake (Xe3 iGPU) with 32 GB or more unified memory (about 28 GB GPU-addressable), or an Intel Arc Pro B70 |
| OS | Windows 11, or Linux |
| GPU driver | A current Intel GPU driver. On Linux the validated pair is compute-runtime 26.05.37020.3 with IGC 2.28.4 (it includes `ocloc`, which oneAPI does not ship on Linux), and your user must be in the `render` and `video` groups |
| Compiler | Rust 1.88.0 (pinned in `rust-toolchain.toml`) and Intel oneAPI Base Toolkit 2026.1.0 (`icpx`; the only validated version) |
| Model | A GGUF file from the supported list in the [README](../../README.md#-supported-models) |

Nothing installs these for you. Follow [the pre-flight guide](../setup/PREFLIGHT_GUIDE.md) for the full steps (Linux: steps 0-9; Windows: steps 1-9), then run its verify step. A quick check that the GPU is visible: `sycl-ls` must list a `[level_zero:gpu]` device.

## 2. Build

Get the code, if you have not already (use this repository's clone URL):

```bash
git clone <repository-url> laiath-repo
cd laiath-repo
```

Load the oneAPI environment, and keep using the same shell for the build and the run. On Linux:

```bash
source /opt/intel/oneapi/setvars.sh
```

On Windows (Git Bash), put the oneAPI runtime on PATH instead, otherwise binaries fail at launch with `STATUS_DLL_NOT_FOUND`:

```bash
export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:/c/Program Files (x86)/Intel/oneAPI/compiler/2026.1/bin:/c/Program Files (x86)/Intel/oneAPI/ocloc/2026.1/bin:$PATH"
```

Then build from the `laiath/` directory:

```bash
cd laiath
cargo build -p laiath-engine -p laiath-api --features sycl,http --release
```

The server binary and the engine library land in `laiath/target/release/` (`laiath-api` on Linux, `laiath-api.exe` on Windows). A CPU-only `cargo build` is enough for the unit tests but cannot run a model.

On Windows the oneAPI setup script needs a specific shell setup; see the "Windows oneAPI environment" note in `.claude/rules/environment-and-shell.md`. If you use Claude Code, `/laiath:build-laiath-api` runs the whole build as a checked runbook ([guide](../../.claude/commands/laiath/build-laiath-api.md)).

## 3. Run the server

Build first (section 2). Then, in the same shell and still in `laiath/`, point `--gguf` at the model file.

On Linux, binaries built after the rpath change (rpath `$ORIGIN`) find their kernel libraries next to the executable and need no `LD_LIBRARY_PATH`. For an older binary, run this once per shell before starting the server. The build puts the kernel libraries in `target/release/`, and the Linux loader does not search that directory by itself:

```bash
export LD_LIBRARY_PATH="$PWD/target/release:$LD_LIBRARY_PATH"
```

Start the server:

```bash
target/release/laiath-api \
  --gguf /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M-MTP.gguf \
  --max-concurrent 3 --max-ctx 64000 \
  --host 127.0.0.1 --port 8080
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--gguf <path>` | required | The model. GGUF files listed in the [README](../../README.md#-supported-models):<br>[`Qwen3.6-35B-A3B-UD-Q4_K_M-MTP.gguf`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf) ([ModelScope](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/file/view/8350b673bcc0b2ae8eb2f7659a19d02fa8c78dc4/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf))<br>[`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/b19ae878a3d8d38352d69c370321f94ff98023a0/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf) ([ModelScope](https://www.modelscope.cn/models/unsloth/gemma-4-26B-A4B-it-GGUF/file/view/2269ea6f731256436d9a207880a7a5fa37482264/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf))<br>[`Qwen4-35B-A3B-UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M) ([ModelScope](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/tree/665334bb323f5d8132b7589111c5e794695a14a1/UD-Q4_K_M), two files)<br>[`Qwen3.8-27B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/65ca473c4b541e5be2d509e2407b7d43988dfc90/Qwen3.8-27B-Q4_K_M.gguf) ([ModelScope](https://www.modelscope.cn/models/unsloth/Qwen3.8-27B-GGUF/file/view/d7e4524557ccb88b39f5ab3a925f62f7fec49502/Qwen3.8-27B-Q4_K_M.gguf))<br>[`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/f71afa90d5f8f07f0518b6105eaf9b50e2c6d210/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf) ([ModelScope](https://www.modelscope.cn/models/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/file/view/7d514b3e5efec2964456e23ddf012cc209b71ca8/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf))<br>[`MiniCPM5-2B-Q4_K_M.gguf`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/b74025117049301344ce12fd704b2059fda58811/MiniCPM5-2B-Q4_K_M.gguf) ([ModelScope](https://www.modelscope.cn/models/openbmb/MiniCPM5-2B-GGUF/file/view/7b592407d80c86fd561a9a02411a504b6bd96b88/MiniCPM5-2B-Q4_K_M.gguf))<br>[`Inkling-2-Mini-UD-Q4_K_M.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/19bf97a66719d0165f6f8082a9d59581912a3863/Inkling-2-Mini-UD-Q4_K_M.gguf) ([ModelScope](https://www.modelscope.cn/models/unsloth/Inkling-2-Mini-GGUF/file/view/3e31b8fa95d7c8339b4180adf1e8c6f1e060dcdd/Inkling-2-Mini-UD-Q4_K_M.gguf)) |
| `--max-concurrent <N>` | `4` | How many sessions run together (continuous batching) |
| `--max-ctx <tokens>` | `8192` | Context length reserved per session; it sets how much KV-cache memory is used |
| `--host` | `127.0.0.1` | Bind address. A non-loopback address requires `--tls-cert` and `--tls-key`; the server refuses to start without them |
| `--port` | `8080` | Bind port |
| `--mtp-gguf <path>` | auto-detect | The MTP draft head, for MTP speculative decoding. A sibling `*-MTP.gguf` is detected automatically; `--no-mtp` turns it off |

Memory is the usual limit: the weights, the KV cache for `--max-ctx` times `--max-concurrent`, and scratch pools must fit in GPU-addressable memory. `/laiath:memory-formula` computes the budget for a model and context before you start.

Speculative decoding and other options are per model:

| Goal | Flags (in addition to `--gguf`) |
| --- | --- |
| MTP on Qwen3.6-35B-A3B or gemma-4-26B-A4B-it | `--mtp-gguf <MTP head file>` |
| DSpark on Qwen3.8-27B | `--dspark-draft <draft directory>` |
| DSpine on Qwen3.8-27B | `--dspine-draft <draft.gguf> --no-mtp --max-concurrent 1 --kv-cache-dtype bf16` |
| DFlash2 on Qwen3.8-27B | `--dflash2-draft <draft.gguf> --no-mtp --kv-cache-dtype bf16` (higher concurrency needs `--dflash2-cobatch-width`) |

The complete flag table and per-model examples are in [`laiath/README.md`](../../laiath/README.md#run-openai--anthropic-api-server-laiath-api). Each feature's doc under [`docs/features/`](../features/) states its own defaults and limits.

## 4. Send a request

Wait until the weights are loaded (`/ready` returns 200), then call the API:

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/ready

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.6-35B-A3B-UD-Q4_K_M-MTP","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":100,"thinking":false}'
```

The example sets `"thinking": false`: with thinking on, Qwen3.6 can use all 100 tokens on reasoning and return an empty `content`. Add `"stream": true` for server-sent events. The `model` value is the loaded model's id; `GET /v1/models` lists it.

| Path | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat, streaming and non-streaming, tool calls, reasoning budget |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/completions`, `/v1/responses` | OpenAI completions and Responses API |
| `GET /ready`, `/health`, `/version` | Readiness, liveness and build info |
| `GET /v1/metrics`, `/v1/stats` | Prometheus metrics and a JSON snapshot (TTFT, per-token time, prefill) |

Each response also carries a `laiath_metrics` object (`prefill_ms`, `decode_ms`, `decode_tps`, `server_ttft_ms`) beside the standard `usage` block, so you can read speed without a separate benchmark.

An OpenAI-compatible SDK works by pointing its base URL at `http://127.0.0.1:8080/v1`. The server has no user authentication; keep it on the loopback address unless you front it with your own access control and TLS.

`/laiath:start-laiath-api` and `/laiath:stop-laiath-api` do the same steps with readiness and shared-GPU hygiene checks ([start guide](../../.claude/commands/laiath/start-laiath-api.md), [stop guide](../../.claude/commands/laiath/stop-laiath-api.md)).

## 5. Run the tests

From `laiath/`:

```bash
# Rust unit tests: no GPU, no model
cargo test --workspace

# GPU kernel tests: needs a GPU, no model. GPU tests need one thread.
cargo test -p laiath-kernels --features sycl --release \
  --test gpu_attention_test --test gpu_elementwise_test --test gpu_gdn_test \
  --test pytorch_reference_test --test gpu_dense_kernels_test -- --test-threads=1

# End-to-end: needs a GPU and a model file
LAIATH_TEST_GGUF="/path/to/model.gguf" \
  cargo test -p laiath-core --features sycl --release --test e2e_30_test -- --test-threads=1
```

The end-to-end quality and performance cases that CI runs live in [`workloads/`](../../workloads/); `/laiath:run-case-local` and `/laiath:run-ci-local` run them against a local server.

## 6. Run the perf sweep

The perf sweep in [`workloads/`](../../workloads/) measures time to first token and decode speed at growing prompt sizes. It does not start a server: you start one with the flags of the model's profile, then run the pytest driver against it.

**Terminal 1: the server.** Stop the server from section 3 first; run one at a time. Set it up as in sections 2 and 3 (`setvars.sh`, `LD_LIBRARY_PATH`, from `laiath/`), then, for Qwen3.6-35B-A3B, use the file with the embedded MTP head (no `--mtp-gguf` is needed):

```bash
target/release/laiath-api \
  --gguf /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M-MTP.gguf \
  --max-concurrent 1 --max-ctx 37888 --kv-cache-dtype bf16 \
  --host 127.0.0.1 --port 8080
```

**Terminal 2: the sweep**, from the repository root. Create the Python environment once:

```bash
python3 -m venv .venv
.venv/bin/pip install pytest requests pyyaml
```

On Windows use `python` and `.venv/Scripts/` instead of `python3` and `.venv/bin/`. Then run the sweep:

```bash
export LAIATH_WL_REPORT_DIR="$PWD/perf-report"
cd workloads/tests_e2e

# one size (4K)
../../.venv/bin/pytest "test_perf_sweep.py::test_perf_sweep_bf16[4k]" --base-url http://127.0.0.1:8080/v1 -s

# every size of this model (1K to 32K)
../../.venv/bin/pytest test_perf_sweep.py::test_perf_sweep_bf16 --base-url http://127.0.0.1:8080/v1 -s
```

Each case warms up, pauses, then sends the same prompt twice. `-s` shows one `SUMMARY` line per case with the time to first token and both decode rates; the full numbers are in `perf-sweep-<size>.json` under `perf-report/`. Without `LAIATH_WL_REPORT_DIR` the reports go to a pytest temporary directory. The size labels are nominal: the "4K" prompt is about 2,500 tokens on Qwen3.6.

Other models have their own test in the same file and their own server profile under [`workloads/ci-profiles/`](../../workloads/ci-profiles/).

## 7. Troubleshooting

- **`STATUS_DLL_NOT_FOUND` at launch (Windows):** the oneAPI runtime directories are not on `PATH`; repeat the `export PATH=...` line in section 2.
- **`liblaiath_kernels.so: cannot open shared object file` (Linux):** the binary predates the rpath change: rebuild it, or set `LD_LIBRARY_PATH` as shown in section 3, from `laiath/`.
- **`libsycl.so` or another oneAPI library not found (Linux):** this shell has not run `source /opt/intel/oneapi/setvars.sh` (section 2).
- **No `[level_zero:gpu]` in `sycl-ls`:** the GPU runtime or driver is not usable. On Linux check the compute-runtime versions and the `render` and `video` groups (log out and in after a change); on Windows use the oneAPI shell setup in the rules note linked in section 2.
- **Server exits while loading, or an allocation error:** the model plus `--max-ctx` times `--max-concurrent` does not fit; lower either, or use `/laiath:memory-formula`.
- **`AllocFailed` in GPU tests:** you ran them in parallel; add `-- --test-threads=1`.
- **Anything else:** `GET /version` shows the build and whether diagnostics are on; the debug-variable inventory is `laiath/crates/laiath-diag/env-registry.md`.

## 8. Where to read more

- [`laiath/README.md`](../../laiath/README.md): every flag, the endpoints in full, and the crate layout.
- [Authoritative architecture](../architecture/authoritative-architecture.md): how the engine is built.
- [`docs/features/`](../features/): each feature's design, defaults and measured results.
- [`docs/models/`](../models/): per-model requirements.
