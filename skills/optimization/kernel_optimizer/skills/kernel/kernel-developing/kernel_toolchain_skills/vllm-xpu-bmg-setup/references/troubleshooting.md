# Troubleshooting — vLLM on XPU (BMG)

## 1. triton vs triton-xpu Conflict

**Symptom**: `AttributeError: module 'triton' has no attribute 'language'`

**Cause**: Both NVIDIA `triton` and Intel `triton-xpu` installed. Or `triton` was uninstalled but left a skeleton directory.

**Fix**:
```bash
pip uninstall -y triton triton-xpu
rm -rf $(python -c "import site; print(site.getsitepackages()[0])")/triton/
pip install triton-xpu==3.6.0
```

**Note**: Building vLLM (`pip install -e .`) re-installs NVIDIA `triton` as a transitive dependency. Must fix again after every build.

## 2. Spawn Multiprocessing Error

**Symptom**: `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase...`

**Cause**: XPU forces `spawn` multiprocessing (not `fork`). Code at module level gets re-executed in child process.

**Fix**: Wrap all code in `main()` with guard:
```python
def main():
    from vllm import LLM, SamplingParams
    # ... your code ...

if __name__ == "__main__":
    main()
```

## 3. ImportError: vllm.__file__ is None

**Symptom**: `TypeError: expected str, bytes or os.PathLike object, not NoneType` when importing vllm.

**Cause**: Running script from outside the vLLM source directory when using editable install (`pip install -e .`).

**Fix**: Always `cd ~/vllm_env/vllm` before running scripts.

## 4. device='xpu' Not a Valid Argument

**Symptom**: `TypeError: LLM.__init__() got an unexpected keyword argument 'device'`

**Cause**: vLLM auto-detects XPU. There is no `device` parameter.

**Fix**: Remove `device='xpu'` from `LLM()` constructor. Just use:
```python
llm = LLM(model=MODEL_PATH, dtype="bfloat16", trust_remote_code=True, max_model_len=2048)
```

## 5. Monkey-Patching Doesn't Work in Child Process

**Symptom**: Patches applied in main process don't take effect (e.g., FA2 tracing shows nothing).

**Cause**: XPU uses `spawn` multiprocessing — child process re-imports everything from scratch.

**Fix**: Patch at module level BEFORE any vllm imports, so child process picks it up on re-import:
```python
import vllm_xpu_kernels.flash_attn_interface as _fa_mod
_orig_func = _fa_mod.flash_attn_varlen_func
def _traced_fa(**kwargs):
    # ... tracing logic ...
    return _orig_func(**kwargs)
_fa_mod.flash_attn_varlen_func = _traced_fa

# THEN import vllm
def main():
    from vllm import LLM, SamplingParams
    ...
```

## 6. oneAPI Version Mismatch

**Symptom**: SYCL compilation errors or runtime failures.

**Required**: oneAPI 2025.3.x (any patch: 2025.3.0 or 2025.3.1 both work).

**Check**:
```bash
ls ~/intel/oneapi/compiler/
icpx --version
```

## 7. KV Cache: Extend Does NOT Reuse Previous Cache in Offline Mode

**Symptom**: 2nd round of conversation re-prefills all tokens (including round 1 tokens).

**Cause**: In offline mode (`llm.chat()`), each call is independent. vLLM does NOT carry over KV cache between `llm.chat()` calls. The full conversation is re-tokenized and re-prefilled each time.

**Note**: This is expected behavior for offline/batch inference. Online serving mode (via API server) does support KV cache persistence across requests with prefix caching.

## 8. ~1 ms GPU idle per decode step with long-running kernels (Level Zero copy-through-lock)

**Symptom**: decode steps are host-bound; the GPU idles ~1 ms per step although every kernel is fast.
Seen with the TP2 decode megakernel in vLLM 0.31 (2026-10-30, driver 25.44 / 25.48).

**Cause**: a small H2D copy (the first block-table `copy_` in `_prepare_inputs`) takes the Level Zero
CPU-copy ("copy through lock") path, which waits until the in-order queue has drained — i.e. the whole
previous forward. Stack: `sycl::queue::memcpy` → `urEnqueueUSMMemcpy` (L0 v2 adapter) →
`libze_intel_gpu` `sched_yield`.

**Fix**: `NEOReadDebugKeys=1` + `ExperimentalCopyThroughLock=0`, set in the launcher **before** the
workers spawn (children inherit it). Fixed upstream in intel/compute-runtime eb81cf6 (NEO-19860,
2026-09-17, "gate cpu copy on in-order counter completion"); not in release 26.35. Drop the keys once the
installed driver contains it.

**How it was found**: XPU-event step timing + per-statement host timing + a SIGUSR2 native backtrace
(no ptrace inside the container) — see
`kernel_basic_skills/hw-profile-and-asm-analysis/references/resident-kernel-timing-methods.md`.
