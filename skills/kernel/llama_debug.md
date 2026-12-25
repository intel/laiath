# llama.cpp Q4_K_M Hidden-State Debug Skill

## Purpose

Stand up `llama.cpp` inference on the **exact same GGUF (`Q4_K_M`)** LAIATH loads, dump **per-layer
prefill hidden states** in-process via `cb_eval`, and compare layer-by-layer against LAIATH. Full
C++ (`hs-dump.cpp` + `CMakeLists.txt`) and Python (`golden_dump.py`) dumper sources plus container,
CUDA, and AVX-512 troubleshooting live in
[`references/llama_debug_dumpers_and_recipes.md`](references/llama_debug_dumpers_and_recipes.md).

| Reference | [`vllm_mtp_debug.md`](./vllm_mtp_debug.md) | **`llama_debug.md` (this skill)** |
|---|---|---|
| Engine & weights | vLLM on **bf16** HF safetensors | `llama.cpp` on the **identical Q4_K_M GGUF** |
| Question answered | Are model semantics right in bf16? | Is a remaining gap **quantization roundoff** or a **LAIATH bug**? |

---

## ⚠️ Before you start — pick one of the 3 paths, or STOP and ask

| Path | What it is | Setup cost | Fidelity |
|---|---|---|---|
| **1 — Remote CUDA formal `ggml-org/llama.cpp`** (Part A) | Upstream repo + native C++ `llama-hs-dump` on GPU | Highest (SSH GPU box + CUDA build) | **Golden** — upstream `ggml`, GPU, zero `ctypes` fragility |
| **2 — Local CPU formal `ggml-org/llama.cpp`** (Part B) | Upstream repo + `llama-hs-dump` on local MSVC/gcc CPU | Medium (local CMake + C++ compiler, ~25 GB RAM) | Golden `ggml` semantics; CPU-vs-GPU floor only (`cos >= 0.9985`) |
| **3 — `llama-cpp-python` pip** (Part C) | `pip install llama-cpp-python` + `golden_dump.py` `ctypes` hook | Lowest (1 pip install) | Good, but pinned to vendored `ggml` ABI offsets |

**Mandatory gate:** If the user prompt did not specify Path 1, 2, or 3, **STOP and ask** a 1-sentence
clarifying question before building or installing anything. All three produce the identical `.npz`
schema (`cos >= 0.9985` pairwise across all 40 layers).

---

## Part 1: Strategy (read first, all paths)

1. **Rule #1 — Dumped tensors are the oracle:** Never compare LAIATH against a hand-written PyTorch
   script that can repeat LAIATH's own bug.
2. **Rule #2 — Find the FIRST divergent layer:** Walk `input_embed -> layer_00 .. layer_39 -> final_norm`,
   locate the first cosine drop, and test that layer's op in NumPy on `llama.cpp`'s dumped input.
3. **Rule #3 — Identical token IDs:** Use raw prompt mode (`add_bos=True`) and assert exact `token_ids`
   equality before comparing hidden states.
4. **Rule #4 — Servers do NOT expose hidden states:** `llama-server` and `llama_cpp.server` return
   text/logits only; hidden states require in-process `cb_eval` (`llama-hs-dump` or `golden_dump.py`).

---

## Part 2: Shared Data Format & `compare.py`

### 2.1 Tensor names (`qwen35moe` / `llama-graph.cpp`) & `.npz` schema

| `.npz` key | `ggml` node name | Shape & dtype | Meaning & sanity check |
|---|---|---|---|
| `token_ids` | *(input batch)* | `int32 [n_tok]` | Exact prompt token IDs (BOS included for raw prompt) |
| `input_embed` | `model.input_embed` | `f32 [n_tok, 2048]` | Token embeddings (`HF hidden_states[0]`) |
| `layer_00`..`layer_39` | `l_out-0`..`l_out-39` | `f32 [n_tok, 2048]` | Post-layer residual stream (`HF hidden_states[i+1]`) |
| `final_norm` | `norm` | `f32 [n_tok, 2048]` | **Pre-weight** final RMSNorm (`std == 1.0000` exact; do NOT capture post-weight `result_norm`/`h_nextn`!) |

Paths 1 & 2 write per-tensor `.npy` files to `$HS_DUMP_OUT`; pack them into `.npz`:

```python
import numpy as np
d = "<HS_DUMP_OUT>"
save = {"token_ids": np.load(f"{d}/token_ids.npy"), "input_embed": np.load(f"{d}/input_embed.npy"),
        **{f"layer_{i:02d}": np.load(f"{d}/layer_{i:02d}.npy") for i in range(40)},
        "final_norm": np.load(f"{d}/final_norm.npy")}
np.savez("golden.npz", **save)
```

### 2.2 `compare.py` — Layer-by-layer divergence check

```python
import numpy as np, sys
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
assert (a["token_ids"] == b["token_ids"]).all(), "token mismatch -> stop"
def cos(x, y):
    x, y = x.ravel().astype(np.float64), y.ravel().astype(np.float64)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
print(f"{'tensor':12s} {'maxabsdiff':>11s} {'rel_l2':>10s} {'cos':>10s}")
for k in ["input_embed"] + [f"layer_{i:02d}" for i in range(40)] + ["final_norm"]:
    x, y = a[k], b[k]
    print(f"{k:12s} {float(np.abs(x-y).max()):11.4e} {float(np.linalg.norm((x-y).ravel())/np.linalg.norm(x.ravel())):10.3e} {cos(x,y):10.6f}")
```

*(Note: if `python compare.py` exits `127` silently with no output on a non-AVX-512 CPU, your Python
env's OpenBLAS/NumPy binary hits SIGILL on `x @ y` — switch Python envs; see Recipes § 3 item 5.)*

**Interpretation:**
- **`cos > 0.999` everywhere:** LAIATH matches `llama.cpp` `Q4_K_M` (any gap vs vLLM bf16 is quant floor).
- **`cos` drops at `layer_K`:** Bug lives inside layer `K` (check GDN linear-attn vs full-attn vs MoE).
- **Norms diverge while `cos ~ 1.0`:** Scaling / RMSNorm convention bug (`w` vs `1 + w`).
- **CPU vs GPU floor:** `0.9999+` on layers `0..30`, `0.9985–0.9998` on upper full-attention layers `31..39`.

---

## Path 1 (Part A): Remote CUDA Formal `ggml-org/llama.cpp`

Example box (adapt to yours): `ssh -p <port> root@<ip>` (container `d9bb79375282`, L40 `sm_89`,
driver `570.86` -> CUDA `<= 12.8`, proxy `<proxy-url>`).

1. **Install toolchain & verify GPU survives (`A.2.1` & `A.3.1`):**
   ```bash
   export https_proxy=<proxy> http_proxy=<proxy> DEBIAN_FRONTEND=noninteractive
   apt-get update -qq && apt-get install -y -qq build-essential cmake git cuda-toolkit-12-8
   nvidia-smi -L >/dev/null 2>&1 && echo GPU_OK || echo GPU_LOST_needs_host_container_restart
   ```
   *(Installing `cuda-toolkit-*` inside a running container triggers `systemctl daemon-reload` and
   revokes GPU cgroups — if `GPU_LOST`, ask the host operator to `docker restart <container>`.)*
2. **Clone, add `examples/hs-dump`, and build (`A.2.3` & `A.4.2`):**
   Copy `hs-dump.cpp` and `CMakeLists.txt` from
   [`references/llama_debug_dumpers_and_recipes.md`](references/llama_debug_dumpers_and_recipes.md) § 1
   into `<repo>/examples/hs-dump/`, register `add_subdirectory(hs-dump)` in `examples/CMakeLists.txt`,
   and keep `https_proxy` exported during `cmake --build` (else `tools/ui` download hangs, Recipes § 3):
   ```bash
   export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDACXX=/usr/local/cuda-12.8/bin/nvcc
   cmake -B build -DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
   cmake --build build --config Release --target llama-hs-dump llama-completion llama-server -j$(nproc)
   ```
3. **Smoke-test & dump prefill hidden states (`-n 0` = prefill only):**
   Use `llama-completion` (NEVER `llama-cli -no-cnv`, which loops forever on `/dev/null`), and dump:
   ```bash
   HS_DUMP_OUT=/root/hs/llamacpp_gpu CUDA_VISIBLE_DEVICES=0 \
     ./build/bin/llama-hs-dump -m /root/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 999 -p "The capital of France is" -n 0
   ```

---

## Path 2 (Part B): Local CPU Formal `ggml-org/llama.cpp` (No GPU Needed)

Requires `git`, `cmake >= 3.14`, MSVC (VS 2022) or `gcc`/`clang`, and `~25 GB` free RAM for a 35B `Q4_K_M` GGUF:

1. Copy `hs-dump.cpp` + `CMakeLists.txt` (already `_WIN32`-portable via `_mkdir`) from
   [`references/llama_debug_dumpers_and_recipes.md`](references/llama_debug_dumpers_and_recipes.md) § 1
   into `<repo>/examples/hs-dump/` and add `add_subdirectory(hs-dump)` to `examples/CMakeLists.txt`.
2. Configure & build:
   ```bash
   # Windows (MSVC):
   cmake -B build -G "Visual Studio 17 2022" -A x64 -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build build --config Release --target llama-hs-dump llama-completion -j$(nproc)
   # Linux/macOS: omit -G / -A; binary is build/bin/llama-hs-dump
   ```
3. Dump prefill tensors (`-ngl 0 -n 0`), then pack `.npy` -> `.npz` (§ 2.1) and run `compare.py`:
   ```bash
   HS_DUMP_OUT=./hs_cpu build/bin/Release/llama-hs-dump.exe -m <model.gguf> -ngl 0 -p "The capital of France is" -n 0
   ```

---

## Path 3 (Part C): `llama-cpp-python` (`pip` + `ctypes` `cb_eval` Hook)

1. **Install & verify backend (`C.2`):**
   - CPU: `pip install --no-cache-dir llama-cpp-python`
   - CUDA: export `CUDA_HOME`, `CUDACXX`, `CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89"`,
     and run `pip install --force-reinstall --no-cache-dir --no-binary llama-cpp-python llama-cpp-python`
     (verify `verbose=True` logs `"assigned to device CUDA0"`, not silent CPU fallback).
2. **Run `golden_dump.py` (`C.4b`–`C.5.2`):**
   Save `golden_dump.py` from
   [`references/llama_debug_dumpers_and_recipes.md`](references/llama_debug_dumpers_and_recipes.md) § 2
   (rebuilds `llm._ctx.ctx` via `llama_new_context_with_model` so `cb_eval` fires on prefill) and run:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python golden_dump.py --model <model.gguf> --n-gpu-layers -1 \
     --prompt "The capital of France is" --out golden_gpu.npz
   ```
   (`--n-gpu-layers 0` for CPU; add `--chat` only when explicitly testing chat-template wrapping.)

---

## Quick Reference & Critical Gotchas

- **Kill remote servers safely:** `pkill -9 -f "[l]lama-server"` or `pkill -9 -f "[l]lama_cpp.server"` (brackets prevent killing the SSH subshell).
- **Never use `llama-cli -no-cnv`:** Use `llama-completion` for one-shot CLI generation.
- **Capture `norm`, never `result_norm`/`h_nextn`:** `norm` is pre-weight (`std == 1.0000`); `result_norm` is post-weight.
- **Full sources & troubleshooting:** [`references/llama_debug_dumpers_and_recipes.md`](references/llama_debug_dumpers_and_recipes.md).
