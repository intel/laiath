# vLLM MTP/Main Model Debug Skill

## Purpose

Dump per-layer and per-intermediate tensors from vLLM's main model and MTP head, and compare
layer-by-layer against LAIATH to isolate numerical divergence (proven on Qwen3.5 `0% -> 67% -> 96%`
MTP acceptance bugs). Full vLLM patcher code, stage-by-stage scripts, Windows Git Bash runner, and
Round 1/2 post-mortems live in
[`references/vllm_mtp_debug_patchers.md`](references/vllm_mtp_debug_patchers.md).

---

## Part 1: Debug Strategy (read this first)

### Rule #1: Ground truth is vLLM, not your own PyTorch reference

Never validate LAIATH against a hand-written PyTorch snippet that could share the exact same
assumption bug (e.g. standard `RMSNorm` instead of `GemmaRMSNorm`). Always compare:

```text
HF safetensors weights  ->  vLLM inference  ->  dumped tensors  (ground truth)
                        \-> LAIATH inference ->  dumped tensors  (under test)
```

### Rule #2: Find the first layer of divergence, then drill in

Walk every layer from `layer 0` through `layer N-1` + MTP rather than staring at final logits. At
the first divergent op, check in order:
1. **Norm magnitude (`||L_out||` vs `||V_out||`):** `> 10%` gap signals a missing norm or scale factor.
2. **Cosine similarity (`cos(L_out, V_out)`):** `> 0.99` = aligned direction; `< 0.95` = real divergence.
3. **First 4 elements (`[:4]`):** Exposes sign flips, dtype casts, or index shifts hidden by `cos_sim`.
4. **Manual NumPy recomputation:** Apply candidate formulas (`w * x / rms` vs `(1 + w) * x / rms`) to
   vLLM's dumped *input* tensor and match against vLLM's dumped *output* (`~1e-5` bf16 floor).

### Rule #3: Use identical raw token inputs on both sides

Query vLLM via `/v1/completions` (never `/v1/chat/completions`), pass `--raw-prompt` on LAIATH, and
verify exact token-ID equality before comparing any tensor.

---

## Part 2: Remote Setup (Example Reference Box)

- **SSH & Container:** `ssh -p <port> root@<ip>` (Docker `8a59d7d8335d`; 8× NVIDIA L40, use `CUDA_VISIBLE_DEVICES=6,7`).
- **Env & Proxy:** `source /opt/miniforge3/etc/profile.d/conda.sh && conda activate torch` with `https_proxy=<proxy-url>`, `http_proxy=<proxy-url>`, `HF_ENDPOINT=<hf-mirror-url>`.
- **Model cache:** `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/ec2d4ece1ffb563322cbee9a48fe0e3fcbce0307`.

---

## Part 3: Gotchas (these cost hours if missed)

1. **Kill ALL vLLM worker processes before restart (`3.1`):** Killing only the front-end leaves `EngineCore` workers holding VRAM. Kill `vllm|VLLM` PIDs and confirm `nvidia-smi` shows `~17 MiB` on GPUs `6,7`.
2. **Always pass `--enforce-eager` (`3.2`):** `@support_torch_compile` crashes forward hooks and mid-function tensor saves unless eager mode is forced (`~5–8 min` startup).
3. **`Qwen3_5Model` skips `Qwen3NextModel.__init__` (`3.3`):** `super(Qwen3NextModel, self).__init__()` bypasses parent `__init__`, so hooks in `Qwen3NextModel.__init__` never fire. Patch inside `Qwen3NextModel.forward()` (which `Qwen3_5Model` inherits).
4. **First 2 calls (`call0`, `call1`) are all-zero CUDA warmup (`3.4`):** Real prefill starts at `call2` (`(h.norm(dim=-1) > 0.1).sum().item() == prompt_len`); decode is `call3+`.
5. **vLLM drops custom env vars across worker forks (`3.5`):** Gate dumps with file sentinels (`os.path.exists("/tmp/enable_mtp_dump")` / `touch` / `rm`), never custom `VLLM_*` env vars.
6. **Wait for `"startup complete"` (`3.6`):** Grep `/tmp/vllm.log` for `"startup complete"` before sending requests.
7. **Windows path, cp1252 & Git Bash `setvars.bat` quirks (`3.7`–`3.8`):** Use ASCII (`->`, `...`, `[ok]`) in Python prints. Calling `setvars.bat` from Git Bash `cmd //c` fails with `STATUS_DLL_NOT_FOUND` due to MSYS `PATH` pollution — invoke `cmd.exe /c run_mtp.bat` from Python with a scrubbed Windows `PATH` (full recipe in [`references/vllm_mtp_debug_patchers.md`](references/vllm_mtp_debug_patchers.md) § 1).
8. **iGPU full-load OOM (`3.9`):** `Q8_0` (`~21 GB`) + MTP overflows 16 GB iGPU (`UR_RESULT_ERROR_OUT_OF_RESOURCES`); use `Q4_K_M` (`~11 GB`) or streaming mode.

---

## Part 4: Two Patching Strategies

Full copy-pasteable patch snippets for Strategies A, B, and C live in
[`references/vllm_mtp_debug_patchers.md`](references/vllm_mtp_debug_patchers.md) § 2:

### Strategy A: Forward-hooks (eager mode only)
Register `register_forward_hook` on `self.fc`, `self.pre_fc_norm_embedding`, and `self.pre_fc_norm_hidden` inside `Qwen3_5MultiTokenPredictor.__init__` (gated by `/tmp/enable_mtp_dump`). Breaks if `torch.compile` is active.

### Strategy B: Forward-body patching (ROBUST — preferred for MTP)
Patch `Qwen3_5MultiTokenPredictor.forward()` directly around `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `torch.cat`, and `self.fc`, saving `prev_hidden_raw`, `inputs_embeds_raw`, `emb_normed`, `hid_normed`, `concat`, and `fc_out` to `/tmp/mtp_dump/mtp_fc_call{_cnt}.pt`. Capturing both input (`prev_hidden_raw`) and output (`hid_normed`) lets pure NumPy verify `(1 + w) * x / rms` vs `w * x / rms` immediately.

### Strategy C: Main model per-layer dump
Patch the layer loop inside `Qwen3NextModel.forward()` (`vllm/model_executor/models/qwen3_next.py`), gated by `/tmp/enable_main_dump`, saving `hidden`, `residual`, and `positions` to `/tmp/main_dump/layer{layer_idx}_call{self._dump_count}.pt`.
- **Critical residual rule:** Each vLLM layer returns `(moe_out, residual)` — the true post-layer hidden state is **`hidden + residual`**, NOT `hidden` alone (`self.norm(hidden_states, residual)` fuses them at the end of `forward()`).

---

## Part 5: End-to-End Capture Workflow

```bash
# 1. Kill stale vLLM workers, apply idempotent patch_mtp_dump.py, reset dump dirs & sentinels:
ssh -p <port> root@<ip> 'ps aux | grep -E "vllm|VLLM" | grep -v grep | awk "{print \$2}" | xargs -r kill -9 2>/dev/null; sleep 3'
scp -P 2222 patch_mtp_dump.py root@<ip>:/tmp/
ssh -p <port> root@<ip> 'cd /tmp && python3 patch_mtp_dump.py && rm -rf /tmp/main_dump /tmp/mtp_dump && touch /tmp/enable_main_dump /tmp/enable_mtp_dump'

# 2. Launch vLLM with --enforce-eager and wait ~7 min for "startup complete":
ssh -p <port> root@<ip> 'source /opt/miniforge3/etc/profile.d/conda.sh && conda activate torch && export https_proxy=<proxy-url> http_proxy=<proxy-url> HF_ENDPOINT=<hf-mirror-url> CUDA_VISIBLE_DEVICES=6,7 && nohup vllm serve Qwen/Qwen3.5-35B-A3B --max-model-len 4096 --port 8000 --tensor-parallel-size 2 --enforce-eager --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": 1}" > /tmp/vllm.log 2>&1 & echo started'
ssh -p <port> root@<ip> 'grep "startup complete" /tmp/vllm.log && echo READY'

# 3. Send 3-5 raw /v1/completions requests ("The capital of France is", max_tokens=3, temperature=0),
#    scp /tmp/main_dump and /tmp/mtp_dump locally, and verify call2 has nonzero_rows == prompt_len.
```

---

## Part 6: Comparison Scripts

### 6.1 Layer-by-layer cosine (finds first divergence)

```python
import numpy as np, torch
LDIR, VDIR = r"<share>\laiath_raw_5tok", r"<share>\vllm_main"
print(f"{'L':>3} | {'L_norm':>7} {'V_norm':>7} | {'cos':>8} | L_dir[:4]          V_dir[:4]")
for L in range(40):
    h_l = np.load(f"{LDIR}/layer{L:02}.npy").reshape(-1, 2048)[-1]
    d   = torch.load(f"{VDIR}/layer{L}_call2.pt", weights_only=False)
    h_v = (d["hidden"] + (d["residual"] if d["residual"] is not None else 0)).float().numpy()[-1]
    cos = np.dot(h_l, h_v) / (np.linalg.norm(h_l) * np.linalg.norm(h_v) + 1e-12)
    print(f"{L:>3} | {np.linalg.norm(h_l):7.2f} {np.linalg.norm(h_v):7.2f} | {cos:8.4f} | "
          f"{[round(x,3) for x in (h_l/np.linalg.norm(h_l))[:4]]}  {[round(x,3) for x in (h_v/np.linalg.norm(h_v))[:4]]}")
```

- **`6.2`–`6.5` (Full scripts in [`references/vllm_mtp_debug_patchers.md`](references/vllm_mtp_debug_patchers.md) § 3):**
  - **6.2 MTP stage-by-stage comparison:** Compare `prev_hidden`, `hid_normed`, and `fc_out` norms + cosines.
  - **6.3 Manual NumPy op check:** Discriminate `w * x / rms` vs `(1 + w) * x / rms` against `hid_normed`.
  - **6.4 GGUF vs safetensors weight check:** Inspect `gguf_w - hf_w` (`== 1.0` when `llama.cpp` pre-shifted Gemma norm weights).
  - **6.5 Best-matching-row search:** Correlate LAIATH's first-draft vector against all `seq_len` rows of vLLM MTP prefill (`row != seq_len - 1` proves a RoPE / `kv_pos` off-by-one).
- **`6.6` Prompt & dump-gate alignment:** Always match exact token length when LAIATH dump gates filter on `draft_pos`.

---

## Part 7: Proven Bug Patterns & Data Reference (`Parts 7–8`)

Full post-mortems in [`references/vllm_mtp_debug_patchers.md`](references/vllm_mtp_debug_patchers.md) § 4:
- **GemmaRMSNorm `+1.0` (`0% -> 67%`):** Missing `+1.0` weight shift in MTP GGUF converter (`pre_fc_norm_hidden`).
- **Module-boundary norm stage (`67% -> 88%`):** Feeding pre-`output_norm` hidden (`norm 16.4`) instead of post-`output_norm` hidden (`norm 107.1`) into MTP (`forward.rs`, `mtp.rs`).
- **RoPE `kv_pos` off-by-one (`88% -> 96%`):** RoPE-ing first real draft K with `draft_pos` (`seq_len`) while writing K to slot `buf.kv_pos` (`seq_len - 1`); always drive RoPE from `buf.kv_pos`.

**Dump keys (`Part 8`):** `main_dump/layer{L}_call{C}.pt` -> `{hidden, residual, positions}` (true state = `hidden + residual`); `mtp_dump/mtp_fc_call{C}.pt` -> `{prev_hidden_raw, inputs_embeds_raw, emb_normed, hid_normed, concat, fc_out}`.
