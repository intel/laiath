---
name: vllm-xpu-bmg-setup
description: Use this skill when setting up, running, testing, or debugging vLLM on Intel XPU (Battlemage/BMG discrete GPU). Covers the full BKM from oneAPI installation through vLLM build, model inference, multi-round conversation, kernel testing (Triton and SYCL-based vllm-xpu-kernels), and the complete XPU kernel stack (FlashAttention v2, GEMM via oneMKL, LoRA bgmv, Fused MoE, Triton MLA sparse). BMG is the product name for the Xe2 discrete GPU architecture.
---

# vLLM on Intel XPU (Battlemage/BMG) — Full Setup BKM

Internal platform notes: see `an internal-only file`.

Complete guide for building and running vLLM on Intel Battlemage (BMG) discrete GPU.

---

## Quick-Reference Rules (must follow every time)

### Environment activation (every terminal session)
```bash
conda activate vllm_xpu
source ~/intel/oneapi/setvars.sh --force
cd ~/vllm_env/vllm
```

### XPU auto-detection
- vLLM auto-detects XPU when built with `VLLM_TARGET_DEVICE=xpu`. Do **NOT** pass `device='xpu'` to the `LLM()` constructor.

### Spawn multiprocessing
- XPU forces `spawn` (not `fork`). All scripts **must** use `if __name__ == '__main__':` guard.

### Editable install path
- vLLM is installed with `pip install -e .`. Scripts importing vllm must run from within the `~/vllm_env/vllm/` directory.

### triton-xpu conflict
- Building vLLM re-installs NVIDIA `triton` as a transitive dependency, which breaks `triton-xpu`. After every `pip install` that touches vllm deps, check and fix:
  ```bash
  pip uninstall -y triton triton-xpu
  rm -rf $(python -c "import site; print(site.getsitepackages()[0])")/triton/
  pip install triton-xpu==3.6.0
  ```

---

## Setup Overview: Manual vs Automated

### Manual Steps (user must do)

| Step | Why manual |
|------|-----------|
| **GPU driver installation** | Requires root, kernel modules, system reboot |
| **Intel oneAPI 2025.3 DPC++ compiler** | Large offline installer (~2 GB), requires `sudo`, specific version needed |
| **Proxy configuration** | Site-specific, needed for pip/modelscope downloads |

### Automated Steps (scripts/commands)

| Step | Command |
|------|---------|
| Create conda env | `conda create -n vllm_xpu python=3.12 -y` |
| Install pip requirements | `pip install -r requirements/xpu.txt --extra-index-url https://download.pytorch.org/whl/xpu` |
| Fix triton-xpu conflict | See triton-xpu section above |
| Build vLLM from source | `VLLM_TARGET_DEVICE=xpu pip install -e .` |
| Download model | `modelscope download --model OpenBMB/MiniCPM4-0.5B --local_dir ./models/MiniCPM4-0.5B` |

---

## Step-by-Step Setup

### 1. Prerequisites Check

```bash
# Check GPU visibility
clinfo | head -20
xpu-smi discovery

# Check driver
dpkg -l | grep intel.*level-zero

# Check oneAPI version (need 2025.3.x)
ls ~/intel/oneapi/compiler/
source ~/intel/oneapi/setvars.sh --force
icpx --version  # should show 2025.3.x
```

### 2. Install oneAPI 2025.3 (Manual)

The DPC++ compiler 2025.3 is required. Install via:
- **APT** (if on Ubuntu with Intel repo): `sudo apt install intel-oneapi-compiler-dpcpp-cpp-2025.3`
- **Offline installer**: Download from Intel Registration Center, run `sudo sh l_dpcpp-cpp-compiler_p_2025.3.x_offline.sh`
- Install path: `~/intel/oneapi/` (default)

**Note**: oneCCL is NOT needed for single-GPU setups. Only needed for multi-GPU with BMG-specific build (2021.15.7).

### 3. Create Conda Environment

```bash
conda create -n vllm_xpu python=3.12 -y
conda activate vllm_xpu
```

### 4. Install Dependencies and Build vLLM

```bash
cd ~/vllm_env/vllm
source ~/intel/oneapi/setvars.sh --force

# Install XPU requirements (includes torch 2.10.0+xpu, vllm_xpu_kernels v0.1.3)
pip install -r requirements/xpu.txt --extra-index-url https://download.pytorch.org/whl/xpu

# Fix triton-xpu
pip uninstall -y triton triton-xpu
rm -rf $(python -c "import site; print(site.getsitepackages()[0])")/triton/
pip install triton-xpu==3.6.0

# Build vLLM for XPU
VLLM_TARGET_DEVICE=xpu pip install -e .

# Fix triton again (build reinstalls nvidia triton)
pip uninstall -y triton triton-xpu
rm -rf $(python -c "import site; print(site.getsitepackages()[0])")/triton/
pip install triton-xpu==3.6.0

# Verify
python -c "import vllm; print('vLLM OK'); import torch; print(f'XPU available: {torch.xpu.is_available()}')"
```

### 5. Download Model

```bash
pip install modelscope
# Set proxy if needed: export https_proxy=http://your-proxy:port
modelscope download --model OpenBMB/MiniCPM4-0.5B --local_dir ~/vllm_env/models/MiniCPM4-0.5B
```

### 6. Run Inference

```bash
cd ~/vllm_env/vllm
python test_minicpm4_xpu.py          # simple offline inference
python test_minicpm4_2round.py       # 2-round conversation with FA2 tracing
```

---

## XPU Kernel Stack

All kernels used when running a model like MiniCPM4-0.5B on XPU:

| Operation | Kernel | Implementation | Source |
|-----------|--------|----------------|--------|
| **Attention (prefill/extend/decode)** | FlashAttention v2 (paged) | SYCL binary (`_vllm_fa2_C.abi3.so`) | `vllm_xpu_kernels` package |
| **GEMM (all linear layers)** | oneMKL via `F.linear` | `torch.nn.functional.linear` → oneMKL | PyTorch XPU backend |
| **LoRA (bgmv_shrink/expand)** | SYCL native kernel | `_xpu_C.abi3.so` | `vllm_xpu_kernels` |
| **Fused MoE** | SYCL kernel | `_moe_C.abi3.so` + `libgrouped_gemm_xe_2.so` | `vllm_xpu_kernels` |
| **MLA sparse attention** | Triton kernel | `triton-xpu` JIT | `vllm/v1/attention/ops/xpu_mla_sparse.py` |
| **RoPE, RMSNorm, etc.** | Triton / PyTorch native | Various | vLLM + PyTorch |

### Key Architecture Details

**Paged FlashAttention v2**: ALL attention phases (prefill, extend/2nd-prefill, decode) use paged KV cache. The `block_table` and `seqused_k` parameters are always present. There is NO non-paged path in vLLM V1 XPU.

**GEMM dispatch chain**:
```
model layer → linear.py:228 → dispatch_unquantized_gemm() → F.linear → oneMKL
```
- `vllm/model_executor/layers/utils.py:278-284`: XPU falls through to `default_unquantized_gemm` = `F.linear`

**LoRA SYCL kernel math** (bgmv_shrink):
```
outputs[b, r] = scale * sum_h(inputs[b, h] * weights[indices[b], r, h])
```
One workgroup per (batch, rank) pair, vectorized loads (vec_size 1/2/4/8), `sycl::reduce_over_group`.

**XPU attention wrapper**: `vllm/_xpu_ops.py` wraps `vllm_xpu_kernels.flash_attn_interface.flash_attn_varlen_func`:
- `block_table is None` → non-paged (cu_seqlens_k) — NOT used in V1
- `block_table is not None` → paged (seqused_k) — ALWAYS used

**InfLLMv2 sparse attention**: Only wired for DeepSeek V3.2 in vLLM, NOT for MiniCPM models.

### vllm_xpu_kernels v0.1.3 Package Contents

Located at `$CONDA_PREFIX/lib/python3.12/site-packages/vllm_xpu_kernels/`:
- `_C.abi3.so` — Core C ops
- `_vllm_fa2_C.abi3.so` — FlashAttention v2
- `_xpu_C.abi3.so` — LoRA bgmv ops
- `_moe_C.abi3.so` — Fused MoE
- `libattn_kernels_xe_2.so`, `libgdn_attn_kernels_xe_2.so` — Arch-specific attention
- `libgrouped_gemm_xe_2.so` — Grouped GEMM for MoE
- `flash_attn_interface.py` — Python FA2 interface
- `fused_moe_interface.py` — Python Fused MoE interface
- `quantization/_quantize_convert.py` — GPTQ, AWQ, dynamic quantization

---

## Running Kernel Tests

### Triton-based: MLA Sparse Attention (2 tests)
```bash
cd ~/vllm_env/vllm
conda activate vllm_xpu && source ~/intel/oneapi/setvars.sh --force
pytest tests/kernels/attention/test_xpu_mla_sparse.py -v
# Expected: 2/2 passed (fp16, bf16)
```

### SYCL-based: LoRA Punica Ops (8 tests)
```bash
pytest tests/lora/test_punica_xpu_ops.py -v
# Expected: 8/8 passed (bgmv_shrink, bgmv_expand × fp16/bf16; expand_nslices × 2/3 slices × fp16/bf16)
```

---

## MiniCPM4-0.5B Model Details

| Parameter | Value |
|-----------|-------|
| Architecture | `MiniCPMForCausalLM` (vLLM's `minicpm.py`, NOT HuggingFace's) |
| Hidden size | 1024 |
| Layers | 24 |
| Q heads | 16, KV heads: 2 (GQA 8:1) |
| Head dim | 64 |
| Intermediate | 4096 |
| Vocab | 73448 |
| RoPE | longrope (long_factor + short_factor) |
| Embedding scale | `scale_emb=12`, `dim_model_base=256`, `scale_depth=1.4` |
| dtype | bfloat16 |

---

## Sample Code

| Asset | Description |
|-------|-------------|
| `assets/test_minicpm4_xpu.py` | Simple 3-prompt offline inference on XPU |
| `assets/test_minicpm4_2round.py` | 2-round conversation with FA2 paged/non-paged tracing |

---

## Reference Files

| File | Contents |
|------|----------|
| `references/kernel-stack.md` | Detailed kernel dispatch chains, shapes, and call paths |
| `references/troubleshooting.md` | Common errors and fixes (triton, spawn, import, patching) |

---

## Related Skills

| Skill | When to use |
|-------|-------------|
| `sdp-kernels` | Writing custom ESIMD Flash Attention kernels (Xe2/Xe3) |
| `sdp-sparse-mask` | Sparse mask SDP kernels for BMG |
| `onednn-fp8-gemm` | OneDNN FP8 quantized GEMM (different hardware, PTL) |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
