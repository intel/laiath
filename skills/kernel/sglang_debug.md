# SGLang Debug Skill — Environment Setup & Tensor Dumping

## Purpose

Generic methodology and tooling for (1) getting a working multi-GPU SGLang
environment running for debugging, and (2) dumping per-operator tensors
from any SGLang-served model for layer-by-layer comparison against a
reference implementation. Companion to `vllm_mtp_debug.md` — same debug
philosophy (Rules #1-#3 below), different tooling, because SGLang ships a
native per-operator dumper that vLLM lacks.

Model- or task-specific findings built on top of this skill (architecture
notes, accept-rate measurements, per-model patch code, etc.) belong in
their own docs, not here — see the bottom of this file for pointers to
ones that exist.

---

## Part 1: Debug Strategy (read `vllm_mtp_debug.md` Part 1 first — same rules)

Rule #1 (ground truth is the reference engine, not your own PyTorch),
Rule #2 (find first divergence layer, then drill: norm → cos_sim → first-4
elements → manual recompute), and Rule #3 (identical inputs both sides,
use raw prompts not chat templates) all apply verbatim. The only
SGLang-specific addition:

### Rule #4: The native dumper only reaches models shaped like `XxxForCausalLM.model.layers`

SGLang's built-in tensor dumper (`--debug-tensor-dump-output-folder`)
assumes a `<top>.model.layers[i]` module layout. Most target/backbone
models fit this and dumping "just works" with **zero source patching**.
Any auxiliary model that doesn't fit this shape — a speculative-decoding
draft model built as a flat `nn.Module` with `self.layers` directly at the
top and no `.model` wrapper, for instance — will hit the dumper's
`top_level_module_name="model"` search failing to match, and **that
crashes the whole server**, not just the one dump (see Gotcha 3.1). Such
models need a manual `register_forward_hook` patch instead (Part 4,
Strategy B) — the *technique* is generic, the patch code is necessarily
per-model since it targets specific attribute names.

---

## Part 2: Environment Setup Pattern

These are the pieces that matter for getting *any* multi-GPU SGLang server
running on a fresh box/container, independent of which model you're
serving:

- **GPU restriction**: `CUDA_VISIBLE_DEVICES=0,1` (or whichever indices
  you're allowed) — set on every launch, not just once.
- **`--shm-size` must be set at container creation**, not after (Gotcha
  3.8) — required for any `--tp-size > 1` run.
- **Driver and torch CUDA build must genuinely match** — not just "torch
  detects a GPU," but the driver's real (not apparent) CUDA-version
  ceiling must cover what your installed `torch`/`sgl_kernel` wheels were
  built against (Gotcha 3.9). Check with `nvidia-smi` **on the bare host**,
  not only inside a container.
- **`LD_LIBRARY_PATH` for CUDA runtime libs**: modern `pip`-installed
  `torch` scatters its CUDA dependencies (`cudart`, `nvrtc`, `nccl`,
  `cublas`, ...) across many separate `nvidia/<pkg>/lib/` directories
  rather than one shared location. Don't hand-symlink individual `.so`
  files — glob them all:
  ```bash
  ENVBIN=/path/to/conda/env/bin
  NVLIB=$(python3 -c "
  import glob
  dirs = glob.glob('/path/to/conda/env/lib/python3.11/site-packages/nvidia/*/lib')
  dirs.append('/path/to/conda/env/lib/python3.11/site-packages/torch/lib')
  print(':'.join(dirs))
  ")
  env CUDA_VISIBLE_DEVICES=0,1 PATH="$ENVBIN:$PATH" LD_LIBRARY_PATH="$NVLIB" \
    "$ENVBIN/python" -m sglang.launch_server ...
  ```
- **Proxy + package mirror** (if your network requires it): set
  `https_proxy`/`http_proxy` and an `HF_ENDPOINT` mirror *before* any
  `pip install` or model download, and remember Xet-based HF downloads can
  bypass an `HF_ENDPOINT` override entirely — set `HF_HUB_DISABLE_XET=1`
  if downloads fail with Xet/CAS errors despite the mirror being reachable.
- **Conda env per project** is simplest for iterating on SGLang version /
  CUDA version combinations without fighting a shared env.

---

## Part 3: Gotchas

### 3.1 Native dumper hard-crashes on models without a `.model` wrapper

```
File ".../tensor_dump_forward_hook.py", line 162, in register_forward_hook_for_model
    model_top_level_module_matched
AssertionError: model should have a module named model
```

`maybe_register_debug_tensor_dump_hook` is called unconditionally for
**every** ModelRunner (target *and* any draft/auxiliary worker) when
`--debug-tensor-dump-output-folder` is set — there's no algorithm-based
guard. If an auxiliary model builds its layers directly at the top level
(no `.model` wrapper), the dumper's `top_level_module_name="model"` search
(env-overridable via `TENSOR_DUMP_TOP_LEVEL_MODULE_NAME`) never matches,
and there's no valid override value — no submodule at any level fits the
assumed `<top>.layers` layout. **This takes the whole server down**, not
just that one model's dump. Workarounds:
- Dump the target/backbone model only: run the server **without** the
  feature that constructs the problematic auxiliary model (e.g. without
  `--speculative-algorithm` if it's a draft model), so its ModelRunner is
  never built.
- Dump the auxiliary model: use a manual `register_forward_hook` patch
  (Part 4, Strategy B) instead of the native flag.

### 3.2 CUDA graphs auto-disable with the native dumper (unlike vLLM)

Unlike vLLM (which needs an explicit `--enforce-eager`), SGLang detects
`--debug-tensor-dump-output-folder` and disables CUDA graphs + server
warmup automatically:
```
[warn] Cuda graph and server warmup are disabled because of using tensor dump mode
```
No extra flag needed for the native path. **But** a manual
`register_forward_hook` patch (Part 4, Strategy B) is *not* covered by
this auto-disable — pass `--disable-cuda-graph` yourself, or the hooks
won't fire during graph replay (same underlying reason as vLLM's
`torch.compile` gotcha: a Python hook can't observe a captured/replayed
graph).

### 3.3 Residual-pattern tuple outputs

Some SGLang ops return `(hidden, residual)` tuples (fused norm+residual),
dumped as a `list[2]` under one key instead of a plain tensor — e.g. a
layer with no residual yet (the very first layer) dumps a plain tensor,
but every subsequent layer's equivalent op dumps a 2-element list. The
true per-layer hidden state is `out0 + out1` when it's a list. Same
convention as vLLM (`vllm_mtp_debug.md` Part 4 Strategy C) — always check
`isinstance(v, list)` before using a dumped value.

### 3.4 `--debug-tensor-dump-layers` only filters numeric submodules directly under `<top>.layers`

Passing `--debug-tensor-dump-layers 0 1` still dumps embedding, final-norm,
and logits-processor keys every pass (they're not under the
`model.layers.N` prefix, so the layer allow-list doesn't apply to them).
Don't be surprised those keys appear even with a narrow layer list.

### 3.5 `Pass{N}.pt` is per-TP-rank; no warmup passes to skip

Dumps land in `{output_folder}/TP{rank}_PP{pp}_Rank{r}_pid{pid}/Pass{NNNNN}.pt`
— one dir per TP rank (own pid). Since warmup is disabled in dump mode
(3.2), **Pass00000 is the real prefill**, not a zero-tensor warmup call
like vLLM's `call0`/`call1`. A 3-token `max_tokens` request produces
exactly 4 passes (1 prefill + 3 decode), no warmup noise to filter out.

### 3.6 `pkill -f <pattern>` matches its own invoking shell

If your remote one-liner contains the same string you're trying to kill
(e.g. `pkill -f "sglang.launch_server"` inside a script whose own command
line contains that text), it kills the shell running the command itself —
SSH exits 255 with no output, looking like a dead connection. Use
`ps aux | grep "python -m sglang" | grep -v grep` to find PIDs, then
`kill -9 <pid>` explicitly, never a self-matching `pkill -f`.

### 3.7 SGLang spawns 2 processes per server (launcher + scheduler)

`ps aux | grep "python -m sglang"` shows two PIDs for one server (the
`launch_server` entrypoint plus a scheduler subprocess). Kill both, or the
scheduler holds GPU memory after the launcher dies.

### 3.8 Default Docker `/dev/shm` (64MB) breaks multi-GPU NCCL init

`--tp-size 2` (or any multi-GPU run) fails at `PyNcclCommunicator` /
`ncclCommInitRank` with `RuntimeError: NCCL error: unhandled system error`
— even with `NCCL_DEBUG=INFO` set, no useful NCCL-level log line appears
because it fails before NCCL's own logging initializes. Root cause: NCCL
allocates shared-memory segments for its channels, and Docker's default
`/dev/shm` is only 64MB (`df -h /dev/shm` confirms). This is **not**
fixable from inside a running container — `mount -o remount,size=16G
/dev/shm` fails with `permission denied` (no `SYS_ADMIN` cap). Must be set
at container **creation** time:
```bash
docker run -idt --name X --gpus all --shm-size=32g -p <host-port>:22 <image> bash
```
If you inherited a container without this, `docker commit` it (preserves
the whole filesystem) and `docker run` a replacement with `--shm-size`
added; don't try to work around it in-place.

### 3.9 CUDA-version reporting can be genuinely unreliable — verify on the bare host before concluding you need a from-source build

If `sgl_kernel`/`sglang-kernel`'s prebuilt binary fails to load with an
architecture complaint (e.g. "no build for your compute capability") or a
driver-version complaint (`CUDA driver version is insufficient for CUDA
runtime version`), check `nvidia-smi` **on the bare host**, outside any
container, before assuming the fix requires building the kernel from
source for a missing SM variant. A CUDA-version mismatch between what
torch/sgl_kernel were built against and what the driver *truly* (not just
apparently, via a container's own reporting) supports produces symptoms
that look identical to a genuine missing-architecture problem. Things that
can make in-container `nvidia-smi` output misleading or genuinely change
across a container restart even with an unchanged driver build number:
- A CUDA forward-compatibility shim bundled in the container's base image
  (`/usr/local/cuda-*/compat/libcuda.so.*`) — note this only affects
  `libcuda.so`-mediated calls, not NVML (`nvidia-smi`'s own version
  banner comes from NVML), so it can't explain an NVML-reported version
  change by itself.
- Manual modification of `/usr/local/cuda` inside a container — deleting
  or restructuring it can silently break whatever the base image's CUDA
  setup was providing, in a way that survives `docker restart` (it's part
  of the container's own writable layer). If in doubt, diff behavior
  against a **fresh, untouched** container from the same base image
  before concluding the *host* is the problem.
- The actual, durable fix if the host driver's genuine ceiling is too low
  for what your software needs: a real host driver upgrade (needs host
  admin / sudo, and stopping every container with an open `/dev/nvidia*`
  handle first) — not a container-side workaround.

---

## Part 4: Two Dump Strategies

### Strategy A: Native dumper (models that fit the `.model.layers` shape — zero patching)

```bash
ENVBIN=/path/to/conda/env/bin
NVLIB=$(python3 -c "
import glob
dirs = glob.glob('/path/to/conda/env/lib/python3.11/site-packages/nvidia/*/lib')
dirs.append('/path/to/conda/env/lib/python3.11/site-packages/torch/lib')
print(':'.join(dirs))
")
env CUDA_VISIBLE_DEVICES=0,1 PATH="$ENVBIN:$PATH" LD_LIBRARY_PATH="$NVLIB" \
  "$ENVBIN/python" -m sglang.launch_server \
  --model-path <target-model> --trust-remote-code --tp-size 2 \
  --host 0.0.0.0 --port 30000 \
  --debug-tensor-dump-output-folder <dump_dir> \
  --debug-tensor-dump-layers 0 1        # omit to dump all layers
```
Don't enable any feature that constructs an incompatible auxiliary model
at the same time (see Gotcha 3.1). The dump format is a dict keyed by
module dotted-path (matching `model.safetensors.index.json` naming) —
see Part 6.

### Strategy B: Manual forward-hook patch (models the native dumper can't reach)

Patch the auxiliary model's `__init__` (site-packages), right after its
layer stack is constructed, with a file-existence/env-var-gated hook
registration:

```python
import os as _os
if _os.environ.get("MY_DUMP_DIR"):
    _dump_dir = _os.environ["MY_DUMP_DIR"]
    _os.makedirs(_dump_dir, exist_ok=True)
    _state = {"count": 0}
    def _make_hook(name):
        def _hook(mod, inp, out):
            if _state["count"] >= 20:
                return
            import torch as _t
            data = {}
            if isinstance(out, tuple):
                for i, v in enumerate(out):
                    if hasattr(v, "detach"):
                        data[f"out{i}"] = v.detach().cpu()
            elif hasattr(out, "detach"):
                data["out"] = out.detach().cpu()
            for i, v in enumerate(inp):
                if hasattr(v, "detach"):
                    data[f"in{i}"] = v.detach().cpu()
            _t.save(data, f"{_dump_dir}/{name}_call{_state['count']}.pt")
            _state["count"] += 1
        return _hook
    for _i, _layer in enumerate(self.layers):
        _layer.register_forward_hook(_make_hook(f"layer{_i}"))
    # repeat for any other named submodules you want to capture
```

Then launch with your env var set and `--disable-cuda-graph` (see 3.2).
Keep a pre-patch backup of the file (`cp foo.py foo.py.orig_backup`) so
you can revert — the patch is inert whenever the env var is unset, so
it's safe to leave applied. Which exact submodules to hook is inherently
model-specific; see per-model docs for worked examples.

---

## Part 5: Complete Workflow Template

### 5.1 Launch with dumping enabled

```bash
ssh -p <port> root@<host> '
ENVBIN=/path/to/conda/env/bin
NVLIB=$(python3 -c "
import glob
dirs = glob.glob(\"/path/to/conda/env/lib/python3.11/site-packages/nvidia/*/lib\")
dirs.append(\"/path/to/conda/env/lib/python3.11/site-packages/torch/lib\")
print(\":\".join(dirs))
")
rm -rf <dump_dir>
nohup env CUDA_VISIBLE_DEVICES=0,1 PATH="$ENVBIN:$PATH" LD_LIBRARY_PATH="$NVLIB" \
  "$ENVBIN/python" -m sglang.launch_server \
  --model-path <target-model> --trust-remote-code --tp-size 2 \
  --host 0.0.0.0 --port 30000 \
  --debug-tensor-dump-output-folder <dump_dir> \
  --debug-tensor-dump-layers 0 1 \
  > <dump_dir>_test.log 2>&1 < /dev/null & disown'
```

Wait ~50s (fast — no CUDA graph capture in dump mode), then check
readiness: `grep "fired up and ready" <dump_dir>_test.log`.

### 5.2 Trigger inference

```python
import urllib.request, json
payload = {"model": "default", "messages": [{"role": "user", "content": "Hi"}],
           "max_tokens": 3, "temperature": 0}
req = urllib.request.Request("http://<host>:30000/v1/chat/completions",
    data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
print(json.loads(urllib.request.urlopen(req, timeout=60).read()))
```

### 5.3 Download and compare

```bash
scp -P <port> -r root@<host>:<dump_dir> ./sglang_target_dump/
```
```python
# adapt from vllm_mtp_debug.md Part 6.1 — same technique, different key format
import torch
d = torch.load("sglang_target_dump/TP0_PP0_Rank0_pid.../Pass00000.pt", weights_only=False)
def resolve(v):
    return (v[0] + v[1]) if isinstance(v, list) else v
h = resolve(d["model.layers.0.<some_submodule>"]).float().numpy()
# compare h[-1] (last position) against the reference implementation's
# dump the same way as vllm_mtp_debug.md Part 6.1 — cos_sim, norms,
# first-4 elements, manual recompute.
```

---

## Part 6: Data Structure Reference

### `{output_folder}/TP{r}_PP{p}_Rank{n}_pid{pid}/Pass{NNNNN}.pt` (native dumper)
Dict keyed by module dotted-path (matches `model.safetensors.index.json`
naming), values are that module's `.forward()` output (`.cpu()`'d), or a
`list[2]` for `(hidden, residual)`-returning ops (3.3). `Pass00000` is the
real prefill (no warmup to skip, see 3.5); subsequent passes are decode
steps, 1 (or up to gamma+1 for a spec-decode verify round) tokens each.
Exact keys present depend entirely on the model's module tree — inspect
with `d.keys()` rather than assuming a fixed schema.

### `{MY_DUMP_DIR}/{name}_call{N}.pt` (manual patch, Strategy B)
Each file has `in0..`, `out` (or `out0`/`out1` for tuple-returning
modules). Call index is a global counter across all hooked modules, not
per-module — sort by mtime or correlate against the server log's request
timing to match calls to a specific request.

---

## Related docs

- `vllm_mtp_debug.md` — same methodology, vLLM tooling (manual patching
  only, no native dumper).
- DSpark/Qwen3.8-27B-specific findings (concrete patch code for the
  `DFlashDraftModel` module tree, accept-length/rate measurements, the
  CUDA-version-reporting incident narrative for that specific box) —
  `<share>/dspark/qwen38_dspark_debug_notes.md`.
