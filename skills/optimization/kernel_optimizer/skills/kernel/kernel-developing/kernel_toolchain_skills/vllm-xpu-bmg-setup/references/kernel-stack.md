# XPU Kernel Stack — Detailed Dispatch Chains

## 1. Attention: FlashAttention v2 (SYCL, Paged)

### Call chain
```
MiniCPMAttention.forward()
  → Attention.forward()
    → XPUAttentionBackend
      → vllm/_xpu_ops.py::xpu_ops.flash_attn_varlen_func()
        → vllm_xpu_kernels.flash_attn_interface.flash_attn_varlen_func()
          → _vllm_fa2_C.abi3.so (SYCL binary)
```

### Key parameters
- `q`: `[total_tokens, num_heads, head_dim]` — e.g. `[16, 16, 64]` for 16-token prefill
- `k`, `v`: stored in paged KV cache blocks
- `block_table`: `[num_seqs, max_blocks_per_seq]` — maps seq to KV cache block indices
- `cu_seqlens_q`: cumulative query sequence lengths, e.g. `[0, 16]`
- `cu_seqlens_k`: max possible KV length (capacity), e.g. `[0, 256]`
- `seqused_k`: actual KV tokens used per sequence, e.g. `[16]`
- `max_seqlen_q`, `max_seqlen_k`: max values for the batch

### Paged attention in all phases
- **Prefill**: block_table present, seqused_k = prompt length
- **Extend (2nd prefill)**: block_table present, seqused_k = total context so far
- **Decode**: block_table present, q has 1 token per seq, seqused_k increments by 1

### MiniCPM4-0.5B shapes
- GQA: 16 Q heads, 2 KV heads, head_dim=64
- Prefill 16 tokens: q=(16, 16, 64), 24 layers × 1 FA call = 24 calls
- Decode 1 token: q=(1, 16, 64), 24 calls per token

## 2. GEMM: oneMKL via F.linear

### Call chain
```
QKVParallelLinear / MergedColumnParallelLinear / RowParallelLinear
  → linear.py:228 UnquantizedLinearMethod.apply()
    → dispatch_unquantized_gemm()
      → default_unquantized_gemm()  (XPU path)
        → F.linear(x, weight, bias)
          → oneMKL GEMM kernel (via PyTorch XPU backend)
```

### Dispatch logic (vllm/model_executor/layers/utils.py:278-284)
```python
def dispatch_unquantized_gemm():
    if current_platform.is_rocm():
        return rocm_unquantized_gemm
    elif current_platform.is_cpu():
        return cpu_unquantized_gemm
    else:
        return default_unquantized_gemm  # F.linear
```

### MiniCPM4-0.5B GEMM shapes per layer
| Layer | Weight shape | Prefill (B=16) | Decode (B=1) |
|-------|-------------|----------------|--------------|
| QKV proj | [1152, 1024] | [16, 1024] × [1024, 1152] | [1, 1024] × [1024, 1152] |
| O proj | [1024, 1024] | [16, 1024] × [1024, 1024] | [1, 1024] × [1024, 1024] |
| Gate+Up proj | [8192, 1024] | [16, 1024] × [1024, 8192] | [1, 1024] × [1024, 8192] |
| Down proj | [1024, 4096] | [16, 4096] × [4096, 1024] | [1, 4096] × [4096, 1024] |

Note: QKV is merged — Q(1024) + K(128) + V(128) = 1152 (16 Q heads + 2 KV heads, head_dim=64).

## 3. LoRA: SYCL bgmv Kernels

### Call chain
```
vllm/lora/ops/xpu_ops/lora_ops.py
  → bgmv_shrink() → torch.ops._xpu_C.bgmv_shrink()
  → bgmv_expand() → torch.ops._xpu_C.bgmv_expand()
  → bgmv_expand_slice() → torch.ops._xpu_C.bgmv_expand_slice()
    → _xpu_C.abi3.so (SYCL binary)
```

### bgmv_shrink math
```
outputs[b, r] = scale * sum_h(inputs[b, h] * weights[indices[b], r, h])
```
- One workgroup per (batch, rank) pair
- Vectorized loads (vec_size 1/2/4/8)
- `sycl::reduce_over_group` for reduction

### SYCL source (in vllm-xpu-kernels repo)
- `csrc/xpu/lora/lora_shrink.cpp`
- `csrc/xpu/lora/lora_expand.cpp`

## 4. Fused MoE: SYCL Kernel

### Available in vllm_xpu_kernels
- `_moe_C.abi3.so` — Fused MoE dispatch
- `libgrouped_gemm_xe_2.so` — Grouped GEMM backend for Xe2
- `fused_moe_interface.py` — Python interface

### Note
MiniCPM4-0.5B does NOT use MoE. This kernel is used by models like DeepSeek V3.

## 5. MLA Sparse Attention: Triton Kernel

### Call chain
```
vllm/v1/attention/ops/xpu_mla_sparse.py
  → triton_bf16_mla_sparse_interface()
    → Triton JIT kernel (compiled via triton-xpu for Intel GPU)
```

### Note
Only wired for DeepSeek V3.2 MLA architecture. NOT used by MiniCPM models.
Tested shapes: s_q=1, s_kv=256, h_q=64, h_kv=1, d_qk=576, d_v=512, topk=128.

## 6. Other Ops

- **RoPE**: Handled by vLLM's rotary embedding implementation
- **RMSNorm**: PyTorch native or Triton kernel
- **Embedding + LM head**: `F.linear` → oneMKL (tied weights in MiniCPM4)
- **scale_emb=12**: Input embeddings scaled by 12 before first layer
- **scale_depth=1.4**: Layer outputs scaled by `1.4 / sqrt(num_layers)`
