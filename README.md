<p align="center">
  <img src="docs/assets/logo.png" alt="LAIATH" width="420">
</p>

<p align="center">
  <em>An AI-native engineering harness for building specialized LLM inference engines,<br>
  and the experimental engine it builds for Intel GPUs and agent workloads.</em>
</p>

<p align="center">
  <a href="#try-the-harness"><strong>Try Harness</strong></a> ·
  <a href="#run-the-engine"><strong>Run Engine</strong></a> ·
  <a href="#-supported-models">Models</a> ·
  <a href="#-features">Features</a> ·
  <a href="docs/LAIATH_manifesto.md">Manifesto</a>
</p>

> [!NOTE]
> **Experimental project.** LAIATH is a reference stack for research and evaluation only. Its experimental inference engine is not a replacement for OpenVINO, SGLang, vLLM, or llama.cpp.

---

## 💡 What LAIATH is

Use **LAIATH’s AI-native engineering harness** to tailor on-device LLM inference to **your workload, your model, and your hardware**. Start with the modular **Engine Core** and optimize the parts that matter most to your agents.

Give the **[Harness](.laiath/workflow.md)** a goal, and it guides coding agents (Claude Code) through design, implementation, review, and validation. You can reuse the same [skills](.harness/INDEX.md), [engineering knowledge](docs/harness/), and tests as your workload evolves.

The **[Engine Core](docs/architecture/authoritative-architecture.md)** gives you a working engine with modules you can combine, modify, and evaluate together.

When a GPU kernel is the bottleneck, the **[kernel loop](skills/optimization/kernel_optimizer/README.md)** takes over: the harness profiles the workload to find the hotspot, then a multi-agent optimizer grows a tree of kernel candidates, checks each one for correctness before speed, and wires the best verified kernel back into the engine.

<details>
<summary><strong>▶ Watch the demo</strong> · From your agentic workflow to a custom inference engine</summary>

https://github.com/user-attachments/assets/a343547e-1536-4390-a401-fc5e479665eb

</details>

## 🤖 Supported Models

Expand a model for capabilities, recommended settings, and downloads. All weights are GGUF files; speeds are single-session decode peaks.

### Panther Lake (PTL) · Arc B390 iGPU

<details>
<summary><strong>Qwen3.6-35B-A3B</strong> · <code>49.2&nbsp;tok/s</code> · MTP · vision</summary>

Start here if your coding agent needs to read screenshots as well as code.

- **Recommended setup** — Panther Lake (Arc B390), `UD-Q4_K_M` (about 20.5 GB), [MTP](docs/features/mtp-speculative-decoding.md).
- **Capabilities** — Text and vision, prefix reuse, multi-session batching, MoE expert offload.
- **Architecture** — MoE (256 experts, 8 active), hybrid GDN and full attention.

[Hugging Face](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/blob/edc6f12e7bb90602ca1d34faecbec9844137b7fe/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf) · [ModelScope](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF/file/view/a2a9fd3585d658243e64acd133f247980392f82b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf) · [Run guide](docs/getting-started/try-the-engine.md)

</details>

<details>
<summary><strong>gemma-4-26B-A4B-it</strong> · <code>25.3&nbsp;tok/s</code> · MTP</summary>

Run concurrent text sessions and move expert weights to SSD when memory is tight.

- **Recommended setup** — Panther Lake (Arc B390), `UD-Q4_K_M` (about 16.9 GB), [MTP](docs/features/mtp-speculative-decoding.md).
- **Capabilities** — Text only, prefix reuse, multi-session batching, MoE expert offload.
- **Architecture** — MoE (128 experts, 8 active), sliding-window and full attention.

[Hugging Face](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/b19ae878a3d8d38352d69c370321f94ff98023a0/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf) · [ModelScope](https://www.modelscope.cn/models/unsloth/gemma-4-26B-A4B-it-GGUF/file/view/2269ea6f731256436d9a207880a7a5fa37482264/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf) · [Run guide](docs/getting-started/try-the-engine.md)

</details>

<details>
<summary><strong>Ternary-Bonsai-2.5-27B</strong> · <code>29.2&nbsp;tok/s</code> · MTP · vision</summary>

Run a vision-capable 27B model with 1.75-bit ternary weights.

- **Recommended setup** — Panther Lake (Arc B390), `PTQ1_0` (about 6.2 GB), [MTP](docs/features/mtp-speculative-decoding.md).
- **Capabilities** — Text and vision, prefix reuse, multi-session batching.
- **Architecture** — Dense, hybrid GDN and full attention.

[Hugging Face](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/f71afa90d5f8f07f0518b6105eaf9b50e2c6d210/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf) · [ModelScope](https://www.modelscope.cn/models/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/file/view/7d514b3e5efec2964456e23ddf012cc209b71ca8/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf) · [Run guide](docs/getting-started/try-the-engine.md)

</details>

<details>
<summary><strong>Inkling-2-Mini</strong> · <code>19.5&nbsp;tok/s</code> · no draft · vision</summary>

Test [DSpark](docs/features/dspark-speculative-decoding.md) against the no-draft result above on a model with looped layers.

- **Recommended setup** — Panther Lake (Arc B390), `UD-Q4_K_M` (about 16.6 GB), no draft.
- **Capabilities** — Text and vision, prefix reuse, multi-session batching. No expert offload.
- **Architecture** — MoE (128 experts, 8 active) with looped layers.

[Hugging Face](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/19bf97a66719d0165f6f8082a9d59581912a3863/Inkling-2-Mini-UD-Q4_K_M.gguf) · [ModelScope](https://www.modelscope.cn/models/unsloth/Inkling-2-Mini-GGUF/file/view/3e31b8fa95d7c8339b4180adf1e8c6f1e060dcdd/Inkling-2-Mini-UD-Q4_K_M.gguf) · [Run guide](docs/getting-started/try-the-engine.md)

</details>

### Arc Pro B70 · Discrete GPU

<details>
<summary><strong>Qwen4-35B-A3B</strong> · <code>307.9&nbsp;tok/s</code> · DFlash2 · vision</summary>

Run a 35B MoE with its experts spread over VRAM, host RAM and SSD (3-tier offload).

- **Recommended setup** — Arc Pro B70, `UD-Q4_K_M` (about 35.2 GB), [DFlash2](docs/features/dflash-speculative-decoding.md#12-qwen4-35b-a3b-arch-qwen4moe-target).
- **Capabilities** — Text and vision, prefix reuse, multi-session batching, MoE expert offload.
- **Architecture** — MoE (256 experts, 8 active), hybrid GDN and full attention.
- **3-tier expert offload** — Arc Pro B50 (16 GB): 57.7 tok/s with MTP, 92.9% VRAM hit rate, 79.3% of the bandwidth roofline ([details](docs/features/moe-expert-ssd-offload.md#125-three-tier-offload-results-on-arc-pro-b50-and-b70)).

[Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M) · [ModelScope](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/tree/665334bb323f5d8132b7589111c5e794695a14a1/UD-Q4_K_M) · [Run guide](docs/getting-started/try-the-engine.md)

</details>

<details>
<summary><strong>Qwen3.8-27B</strong> · <code>77.6&nbsp;tok/s</code> · DFlash2 · vision</summary>

Compare four speculative decoding methods on one dense model.

- **Recommended setup** — Arc Pro B70, `Q4_K_M` (about 17.1 GB), [DFlash2](docs/features/dflash-speculative-decoding.md).
- **Capabilities** — Text and vision, prefix reuse, multi-session batching.
- **Other decoding options** — [MTP](docs/features/mtp-speculative-decoding.md), [DSpark](docs/features/dspark-speculative-decoding.md), [DSpine](docs/features/dflash-speculative-decoding.md#35-dspine-s1-ar-path).
- **Architecture** — Dense, hybrid GDN and full attention.

[Hugging Face](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/65ca473c4b541e5be2d509e2407b7d43988dfc90/Qwen3.8-27B-Q4_K_M.gguf) · [ModelScope](https://www.modelscope.cn/models/unsloth/Qwen3.8-27B-GGUF/file/view/d7e4524557ccb88b39f5ab3a925f62f7fec49502/Qwen3.8-27B-Q4_K_M.gguf) · [Run guide](docs/getting-started/try-the-engine.md)

</details>

<details>
<summary><strong>MiniCPM5-2B</strong> · <code>217.9&nbsp;tok/s</code> · standard</summary>

Use the smallest download to test a single text session.

- **Recommended setup** — Arc Pro B70, `Q4_K_M` (about 1.6 GB), standard decoding.
- **Capabilities** — Text only, prefix reuse, single session only. No speculative decoding.
- **Architecture** — Dense.

[Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/b74025117049301344ce12fd704b2059fda58811/MiniCPM5-2B-Q4_K_M.gguf) · [ModelScope](https://www.modelscope.cn/models/openbmb/MiniCPM5-2B-GGUF/file/view/7b592407d80c86fd561a9a02411a504b6bd96b88/MiniCPM5-2B-Q4_K_M.gguf) · [Run guide](docs/getting-started/try-the-engine.md)

</details>

<details>
<summary>How we measured decode speed</summary>

Each rate is the best single-session decode speed from one run of the [perf sweep](workloads/tests_e2e/test_perf_sweep.py) over its 1K–8K prompts (about 600–6,500 prompt tokens), at temperature 0, with the decoding mode shown, on engine commit `dad88ad04`. The Qwen4-35B-A3B rate is measured differently: the average over the 1K–32K prompts at engine commit `0e5f91d41`. Your speed will vary with prompt length, concurrency, and workload.

Plan memory for the KV cache (`--max-ctx` × `--max-concurrent`) and scratch pools on top of the GGUF weights; `/laiath:memory-formula` computes the budget. Per-model roofline reports are in [`docs/models/`](docs/models/).

</details>

## 🚀 Features

Each feature below came out of a harness task on a real agent workload. Expand one for the mechanism and the modules behind it.

<details>
<summary><strong>Share context across agents</strong> · <code>77.1% → 90.7%</code> context reuse on Qwen3.6-35B-A3B</summary>

The baseline cached a shared code prefix without managing Gated DeltaNet (GDN) state. Saving both KV and GDN state exactly where the shared code ended improved reuse by 13.6 percentage points.

- [Continuous batching](docs/features/continuous-batching.md) prioritizes decoding. [Chunked prefill](docs/features/chunked-prefill.md) splits long prompts into chunks (4K tokens by default on the Qwen models) so other sessions can keep generating.
- [Radix attention](docs/features/radix-attention.md) reuses cached prefixes across turns. [Cascade attention](docs/features/cascade-attention.md) reads a common prefix once for a batch of sessions.
- [Pin a shared prefix](docs/features/prompt-offset-gdn-pin-hint.md) by setting `prompt_offset_hint` to the byte offset where it ends. The engine retains the KV cache and GDN state at that boundary. With `--prefix-wait`, concurrent requests can share the first prefill.

</details>

<details>
<summary><strong>Speed up decoding</strong> · Up to <code>3.7×</code> throughput with DFlash2 on Qwen3.8-27B</summary>

| Method | How it works | Reported decode speedup |
| --- | --- | --- |
| [MTP](docs/features/mtp-speculative-decoding.md) | The model drafts its own tokens with multi-token prediction. | 1.4–1.8× on Qwen3.6-35B-A3B |
| [DFlash2](docs/features/dflash-speculative-decoding.md) | A diffusion draft proposes a block for verification. Supports continuous batching across eight sessions. | Up to 3.7× on Qwen3.8-27B |
| [DSpark](docs/features/dspark-speculative-decoding.md) | A Markov draft uses a confidence head. | Up to 2.9× on Qwen3.8-27B |
| [DSpine](docs/features/dflash-speculative-decoding.md#35-dspine-s1-ar-path) | The engine refines a draft block, then verifies it in one pass. Output is byte-equal to standard decoding. | 1.2–2.8× on Qwen3.8-27B, one session on PTL |

These approximate speedups come from separate experiments against standard autoregressive decoding. See the linked reports for each configuration.

</details>

<details>
<summary><strong>Reduce memory use</strong> · <code>6.8 GB</code> freed on Qwen3.6-35B-A3B with a ~15% drop in decode speed</summary>

Moving selected experts to SSD freed about 6.8 GB of unified memory for a longer context. The B70 uses a different memory layout.

- [Set cache priorities](docs/features/kv-lifecycle-placement-hints.md) with `execution_plan`. Specify the agent role, eviction policy, and placement priority (`p0`–`p3`), including pinning.
- [Expert offload](docs/features/moe-expert-ssd-offload.md) moves expert weights between unified memory and SSD on PTL. On B70, it uses VRAM, pinned host memory, and SSD.

</details>

<details>
<summary><strong>Optimize GPU kernels with the kernel loop</strong> · <code>2.72×</code> on a Q4_K GEMV kernel, <code>98.4%</code> of roofline on PTL</summary>

The [kernel optimizer](skills/optimization/kernel_optimizer/README.md) took the engine's Q4_K dequant GEMV kernel (m=8, 6144×5120) on the Arc B390 from 0.4785 ms to 0.1758 ms, 98.4% of the memory-bound roofline.

- [Profiling](skills/optimization/trace_skill/) ranks kernel and host-overhead hotspots from host traces and device traces.
- The optimizer takes one hotspot, reproduces its baseline on the box, and searches a tree of SYCL, ESIMD, or SYCL-TLA candidates under a budget.
- Correctness is checked before speed, and every speedup is re-measured by an agent that did not write the kernel, with the GPU clock locked.
- The best verified kernel is integrated into the engine, then reviewed for races and out-of-bounds access and run twice for run-to-run determinism.

</details>

## 🏁 Getting started

LAIATH ships no prebuilt packages: clone this repository and follow the [pre-flight guide](docs/setup/PREFLIGHT_GUIDE.md) for [Linux](docs/setup/PREFLIGHT_GUIDE.md#-linux-install-steps) or [Windows](docs/setup/PREFLIGHT_GUIDE.md#-windows-install-steps). Nothing installs software for you. The harness and the engine are independent; start with either.

### Try the harness

About 10 minutes to set up. You need Git, Python 3.10+, and [Claude Code](https://claude.com/claude-code); building and validating engine changes also needs an Intel GPU, local or a remote box the task names.

Create the `.venv` from the [harness guide](docs/getting-started/try-the-harness.md#1-set-up-in-5-minutes), run `claude` in the repository root, and paste a goal in plain language. The harness picks the task type, works on an isolated `feat/<slug>` branch, and runs scope, design, implementation, review, and validation for you. For example:

> Task type: model-enable
>
> Enable `<model name>` in LAIATH from `<GGUF path or Hugging Face URL>` on Arc Pro B70. Greedy output must match the Hugging Face reference token for token, with no regression on the models already supported. Then add speculative decoding and report decode speed from 1K to 8K prompts.

The full template is in [`prompts/model-enable.md`](docs/getting-started/prompts/model-enable.md).

**[→ Harness guide](docs/getting-started/try-the-harness.md)**: setup, how a session works, and a [prompt template per task type](docs/getting-started/prompts/README.md): enable a model or feature, small feature, debug, perf optimization, PR review, and more.

### Run the engine

You need a Panther Lake iGPU (32 GB or more unified memory) or an Arc Pro B70, Rust 1.88.0, Intel oneAPI 2026.1.0, and a GGUF model from the [list above](#-supported-models). Load the oneAPI environment, then build and start the server from `laiath/`:

```bash
cd laiath
cargo build -p laiath-engine -p laiath-api --features sycl,http --release
target/release/laiath-api --gguf /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --port 8080
```

The server speaks the OpenAI and Anthropic APIs on `127.0.0.1:8080`.

**[→ Engine guide](docs/getting-started/try-the-engine.md)**: oneAPI setup on Linux and Windows, run flags per model and speculative-decoding mode, a first request, tests, the perf sweep, and troubleshooting.

<a id="engine-architecture"></a>
## 🏗️ Engine Architecture

<details>
<summary><strong>Show the layer diagram</strong> · Where to make a change</summary>

<img src="docs/assets/engine.svg" alt="The API calls the engine driver, which runs model-specific code above the scheduler, sampling, and Intel GPU kernels." width="100%">

The API calls `laiath-engine` through the `EngineRoot` ABI. Its driver thread manages engine state and calls the statically linked `engine-base`. Each model’s forward pass selects operations and kernel fusion points.

| If you want to change…           | Start here                                        |
| -------------------------------- | ------------------------------------------------- |
| Model execution or speculation   | L4 · `model/`, `model/layers/` and `spec_decode/` |
| Request admission or state reuse | L3 · Runtime scheduler, sessions and block pool   |
| Token selection                  | L2 · Sampling                                     |
| GPU execution                    | L1 · `laiath-kernels`, SYCL/ESIMD and oneDNN      |

[Architecture guide](docs/architecture/authoritative-architecture.md) · [Engine build and tests](laiath/README.md)

</details>

## 📚 Further reading

<details>
<summary>Guides, design docs, and reports</summary>

| Topic                                      | Where                                                                                              |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| Try the harness: enable a model or feature, debug | [docs/getting-started/try-the-harness.md](docs/getting-started/try-the-harness.md) |
| Try the engine: build, run, test | [docs/getting-started/try-the-engine.md](docs/getting-started/try-the-engine.md) |
| How LAIATH is governed                     | [docs/LAIATH_manifesto.md](docs/LAIATH_manifesto.md)                                               |
| Authoritative architecture                 | [docs/architecture/authoritative-architecture.md](docs/architecture/authoritative-architecture.md) |
| Build, run, test the engine                | [laiath/README.md](laiath/README.md)                                                               |
| Feature registry (machine-readable intent) | [docs/features/feature-registry.yaml](docs/features/feature-registry.yaml)                         |
| Per-model support records and roofline reports | [docs/models/](docs/models/)                                                                     |
| Harness workflow                           | [.laiath/workflow.md](.laiath/workflow.md)                                                         |
| AI assistant entry (harness rules)         | [CLAUDE.md](CLAUDE.md)                                                                             |

</details>

---

[Report a security issue](SECURITY.md) · [Apache License 2.0](LICENSE)
