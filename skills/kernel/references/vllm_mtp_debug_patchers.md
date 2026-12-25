# vLLM MTP/Main Model Debug — Patchers, Comparison Scripts & Post-Mortems

Companion reference for [`../vllm_mtp_debug.md`](../vllm_mtp_debug.md). Contains the clean Windows oneAPI Git Bash runner (§ 3.8), full forward-hook and forward-body patch snippets (Strategies A, B, C), full comparison & GGUF-inspection scripts (§§ 6.2–6.5), and the Round 1 (`0% -> 67%` GemmaRMSNorm) + Round 2 (`67% -> 96%` post-`output_norm` & `kv_pos` RoPE) post-mortems.

---

## 1. Running `laiath-bench.exe` from Git Bash with Clean oneAPI `PATH` (§ 3.8)

Calling `setvars.bat` directly via Git Bash `cmd //c ...` fails with `STATUS_DLL_NOT_FOUND` (`api-ms-win-core-delayload-l1-1-0.dll`) due to MSYS `PATH` pollution. Launch via Python `subprocess` with a clean Windows-only `env`:

```python
# run_laiath_py.py
import os, subprocess

clean_env = {
    "PATH": r"C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;"
            r"C:\Windows\System32\WindowsPowerShell\v1.0",
    "SYSTEMROOT":  r"C:\Windows",
    "USERPROFILE": os.environ["USERPROFILE"],
    "TEMP":        os.environ["TEMP"],
    "TMP":         os.environ["TMP"],
    "COMSPEC":     r"C:\Windows\System32\cmd.exe",
}
subprocess.run(["cmd.exe", "/c", r"C:\path\to\run_mtp.bat"], env=clean_env, timeout=600)
```

With `run_mtp.bat` resetting `PATH` on line 1 before `setvars.bat`:

```bat
@echo off
set PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" > nul
cd /d <repo>\laiath
set LAIATH_DUMP_MTP=<share>\laiath_mtp_fresh
echo The capital of France is | target\release\laiath-bench.exe ^
  C:\...\Qwen3.5-35B-A3B-Q4_K_M.gguf ^
  --full-load --mtp --raw-prompt --max-tokens 30
```

---

## 2. Full vLLM Patch Snippets (Part 4: Strategies A, B, C)

### Strategy A: Submodule `register_forward_hook` (Eager Mode Only)

```python
# vllm/model_executor/models/qwen3_5_mtp.py — end of Qwen3_5MultiTokenPredictor.__init__
import os as _os
if _os.path.exists("/tmp/enable_mtp_dump"):
    _dump_dir = "/tmp/mtp_dump"
    _os.makedirs(_dump_dir, exist_ok=True)
    _state = {"count": 0, "dir": _dump_dir}
    def _make_hook(name):
        def _hook(mod, inp, out):
            if _state["count"] >= 5:
                return
            import torch as _t
            data = {"out": out.detach().cpu()} if not isinstance(out, tuple) \
                   else {f"out{i}": v.detach().cpu() for i, v in enumerate(out)}
            for i, v in enumerate(inp):
                if hasattr(v, "detach"):
                    data[f"in{i}"] = v.detach().cpu()
            _t.save(data, f"{_state['dir']}/{name}_call{_state['count']}.pt")
        return _hook
    self.fc.register_forward_hook(_make_hook("fc"))
    self.pre_fc_norm_embedding.register_forward_hook(_make_hook("enorm"))
    self.pre_fc_norm_hidden.register_forward_hook(_make_hook("hnorm"))
```

### Strategy B: Forward-Body Patching Inside `Qwen3_5MultiTokenPredictor.forward()` (Recommended)

Captures both raw inputs and post-norm outputs around `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, and `fc`, gated by `/tmp/enable_mtp_dump`:

```python
import os as _os
_do_dump = _os.path.exists("/tmp/enable_mtp_dump") and getattr(self, "_mtp_count", 0) < 5
if _do_dump:
    _prev_hidden_raw = hidden_states.detach().cpu()
    _inputs_embeds_raw = inputs_embeds.detach().cpu()

inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
hidden_states = self.pre_fc_norm_hidden(hidden_states)

if _do_dump:
    _emb_normed = inputs_embeds.detach().cpu()
    _hid_normed = hidden_states.detach().cpu()

hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
if _do_dump:
    _concat = hidden_states.detach().cpu()

hidden_states = self.fc(hidden_states)
if _do_dump:
    import torch as _t
    _os.makedirs("/tmp/mtp_dump", exist_ok=True)
    _cnt = getattr(self, "_mtp_count", 0)
    _t.save({
        "prev_hidden_raw":   _prev_hidden_raw,
        "inputs_embeds_raw": _inputs_embeds_raw,
        "emb_normed": _emb_normed,
        "hid_normed": _hid_normed,      # exposes GemmaRMSNorm (1 + w) vs w
        "concat":     _concat,
        "fc_out":     hidden_states.detach().cpu(),
    }, f"/tmp/mtp_dump/mtp_fc_call{_cnt}.pt")
    self._mtp_count = _cnt + 1
residual = None
```

### Strategy C: Main Model Per-Layer Dump Inside `Qwen3NextModel.forward()`

Patch `Qwen3NextModel.forward()` (`vllm/model_executor/models/qwen3_next.py` — `Qwen3_5Model` inherits `forward()` even though it skips `Qwen3NextModel.__init__`):

```python
import os as _os
if not hasattr(self, "_dump_count"):
    self._dump_count = 0
_do_dump = _os.path.exists("/tmp/enable_main_dump") and self._dump_count < 10

for layer_idx, layer in enumerate(
    islice(self.layers, self.start_layer, self.end_layer),
    start=self.start_layer,
):
    hidden_states, residual = layer(
        positions=positions, hidden_states=hidden_states, residual=residual,
    )
    if _do_dump:
        import torch as _t
        _os.makedirs("/tmp/main_dump", exist_ok=True)
        _t.save({
            "hidden":    hidden_states.detach().cpu(),
            "residual":  residual.detach().cpu() if residual is not None else None,
            "positions": positions.detach().cpu() if positions is not None else None,
        }, f"/tmp/main_dump/layer{layer_idx}_call{self._dump_count}.pt")

if _do_dump:
    self._dump_count += 1
```

> **Residual fusion reminder:** True layer output in vLLM is `hidden + residual`, NOT `hidden` alone!

---

## 3. Extended Comparison & Diagnostic Scripts (Part 6.2–6.5)

### 6.2 Stage-by-Stage MTP Intermediate Comparison

```python
import numpy as np, torch
LDIR = r"<share>\laiath_mtp"
VDIR = r"<share>\vllm_mtp"

l = {k: np.load(f"{LDIR}/mtp_{k}.npy") for k in ["prev_hidden", "concat", "fc_out", "hidden_out", "logits"]}
v = torch.load(f"{VDIR}/mtp_fc_call2.pt", weights_only=False)
v = {k: v[k].float().numpy() for k in v}

def cmp(name, L, V):
    cos = np.dot(L.flatten(), V.flatten()) / (np.linalg.norm(L) * np.linalg.norm(V) + 1e-12)
    print(f"{name:20s} cos={cos:.4f}  L_norm={np.linalg.norm(L):7.2f} V_norm={np.linalg.norm(V):7.2f}")
    print(f"                      L[:4]={L.flatten()[:4].round(3).tolist()}  V[:4]={V.flatten()[:4].round(3).tolist()}")

cmp("prev_hidden", l["prev_hidden"],   v["prev_hidden_raw"][-1])
cmp("hid_normed",  l["concat"][2048:], v["hid_normed"][-1])
cmp("fc_out",      l["fc_out"],        v["fc_out"][-1])
```

### 6.3 Manual NumPy Formula Discrimination (`w * x / rms` vs `(1 + w) * x / rms`)

```python
x = v["prev_hidden_raw"][-1]
rms = np.sqrt(np.mean(x ** 2) + 1e-6)
print("standard diff:", np.abs((hnorm_w * x / rms) - v["hid_normed"][-1]).max())
print("gemma    diff:", np.abs(((1.0 + hnorm_w) * x / rms) - v["hid_normed"][-1]).max())  # ~1e-5bf16 floor
```

### 6.4 GGUF vs Safetensors Norm-Weight Convention Check

```python
import gguf, numpy as np
from safetensors import safe_open

reader = gguf.GGUFReader("Qwen3.5-35B-A3B-Q8_0.gguf")
gguf_w = next(np.array(t.data[:8]) for t in reader.tensors if t.name == "blk.0.attn_norm.weight")
with safe_open("model.safetensors-00001-of-00014.safetensors", "pt") as f:
    hf_w = f.get_tensor("model.layers.0.input_layernorm.weight").float().numpy()[:8]
print("gguf - hf =", gguf_w[:4] - hf_w[:4])  # 1.0 confirms llama.cpp pre-added +1 for GemmaRMSNorm
```

### 6.5 Best-Matching-Row Search (Catches RoPE / `kv_pos` Off-by-One Bugs)

```python
d = torch.load(f"vllm_mtp/mtp_fc_call{prefill_call}.pt", weights_only=False)
prev = d["prev_hidden_raw"].float().numpy()   # [seq_len, 2048]
for r in range(prev.shape[0]):
    c = np.dot(l_prev, prev[r]) / (np.linalg.norm(l_prev) * np.linalg.norm(prev[r]) + 1e-12)
    print(f"vLLM row {r}: cos={c:.4f}")
# First real draft for a seq_len prompt MUST match row seq_len - 1; matching seq_len - 2 proves an off-by-one!
```

---

## 4. Case Post-Mortems (Parts 7 & 7.5)

1. **Round 1 (`0% -> 67%` MTP acceptance — GemmaRMSNorm `+1.0`):**
   - *False start:* Hand-written PyTorch MTP reference used standard RMSNorm (`w * x / rms`), matching LAIATH and hiding the bug.
   - *Resolution via vLLM dumps:* Main model matched (`cos > 0.994` across all 40 layers); `mtp_fc` diverged at `hid_normed`; manual NumPy check proved `(1 + w) * x / rms` (`diff ~ 1e-5`), and GGUF inspection confirmed main-model converter added `+1.0` while `convert_mtp_safetensors_to_gguf.py` omitted it.
2. **Round 2A (`67% -> 88%` — Pre- vs Post-`output_norm` hand-off to MTP):**
   - *Symptom:* `LAIATH prev_hidden norm = 16.42` vs `vLLM prev_hidden norm = 107.08` (`6.5×` scale gap; main-model LM-head argmax is scale-invariant, hiding it in AR mode).
   - *Fix:* Copy `all_hidden` / `hidden_out` **after** `output_norm` in `forward.rs`, and return post-MTP-`output_norm` `buf.normed` in `mtp_draft_step` (`mtp.rs`).
3. **Round 2B (`88% -> 96%` — `mtp_draft_step` RoPE position off-by-one):**
   - *Symptom:* Norms matched (`110.76` vs `110.98`), but first-draft `cos_sim` matched vLLM row `3` (`0.81`) better than expected row `4` (`0.72`) on a 5-token prompt.
   - *Root cause & fix:* `mtp_prefill` fills slots `0..seq_len-2`, leaving slot `seq_len-1` (`buf.kv_pos`) for the first real draft, while `draft_pos` passed `session.pos = seq_len`. Using `buf.kv_pos` for RoPE (`buf.positions.copy_from_host(&[buf.kv_pos as i32])?`) raised acceptance to **96%** (`cos_sim >= 0.9957`).
4. **One-shot idempotent patch script:** Keep remote vLLM edits in an idempotent `patch_mtp_dump.py` script (`scp -P 2222 patch_mtp_dump.py root@<ip>:/tmp/`) that checks whether sentinel markers are already present before patching.
