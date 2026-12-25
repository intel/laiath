---
name: moe-vllm-integration
description: >
  vLLM integration for ESIMD MoE kernels on Intel XPU. Covers dispatch logic,
  transposed scale management, environment variables, prefix caching gotchas,
  E2E benchmarking methodology, and roofline analysis.
  Parent skill: moe-kernels.
---

# MoE vLLM Integration

Integration of ESIMD MoE kernels into vLLM V1 for MiniCPM5 on Intel XPU.

## Dispatch Logic (minicpm5_moe.py)

```python
def forward(self, hidden_states, router_logits):
    M = hidden_states.shape[0]

    if ESIMD_MOE_ENABLED and tp_size == 1 and not is_sequence_parallel:
        if M > 64:
            return self._esimd_prefill_forward(hidden_states, router_logits)
        elif M <= 8:
            return self._esimd_forward(hidden_states, router_logits)

    # Fallback: vLLM SharedFusedMoE (Triton)
    return self.experts(hidden_states, router_logits)
```

### Dispatch Thresholds
| M Range | Path | Reason |
|---------|------|--------|
| M ≤ 8 | ESIMD decode | Memory-bound GEMV, 370 GB/s |
| 9 ≤ M ≤ 64 | Triton fallback | Neither GEMV nor GGEMV efficient |
| M > 64 | ESIMD prefill | Compute-bound GGEMV/oneDNN (136T claim superseded, see moe-kernels §2) |

## Key Methods

### _esimd_routing()
Shared routing for both decode and prefill:
```python
def _esimd_routing(self, router_logits, num_tokens):
    topk = self.experts.moe_config.experts_per_token  # 16
    num_experts = router_logits.size(-1)               # 160

    if num_experts == 160 and topk == 16:
        # Fused ESIMD kernel (10x faster than PyTorch)
        _esimd_moe_sigmoid_topk(logits.half(), bias, out_weights, out_ids, 160, 16)
    else:
        # PyTorch fallback: sigmoid + topk + renorm
        scores = torch.sigmoid(router_logits.float())
        if bias is not None: scores += bias.unsqueeze(0)
        topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1)
        topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
```

### _ensure_transposed_scales()
One-time lazy creation of transposed scale tensors for oneDNN:
```python
def _ensure_transposed_scales(self):
    if self._scales_transposed: return
    # w13_scales: [E, 2*N, K/GS] → [E, K/GS, 2*N]
    self.w13_scales_t = self.w13_scales.permute(0, 2, 1).contiguous()
    # w2_scales: [E, K, N/GS] → [E, N/GS, K]
    self.w2_scales_t = self.w2_scales.permute(0, 2, 1).contiguous()
    self._scales_transposed = True
```

### Shared Expert Handling
```python
# Shared expert is a regular gated FFN (not MoE), intermediate=512
if self.shared_experts is not None:
    shared_output = self.shared_experts(hidden_states)

# Final: routed_output * scaling + shared_output
output = moe_output * self.routed_scaling_factor + shared_output
```

## Prefix Caching — Critical Benchmarking Gotcha

vLLM V1 enables **automatic prefix caching (APC)** by default.

### The Problem
When running the same prompt multiple times (warmup + N runs), runs after the first
get 100% KV cache hit and **skip all prefill compute entirely**:
```
Run 0: 7890ms  (real prefill)
Run 1:  161ms  (FAKE — cached KV, no compute!)
Run 2:  161ms  (FAKE)
```

### The Fix
```python
llm = LLM(
    model=MODEL_PATH,
    enable_prefix_caching=False,  # CRITICAL
    ...
)

# Also add explicit GPU sync for accurate timing:
torch.xpu.synchronize()
t0 = time.perf_counter()
out = llm.generate([prompt], sp)
torch.xpu.synchronize()
t1 = time.perf_counter()
```

### Real vs Fake Numbers (25K tokens)
| Metric | With APC (FAKE) | Without APC (REAL) |
|--------|----------------|-------------------|
| Triton TTFT | ~161ms | **8025ms** |
| ESIMD TTFT | ~179ms | **4269ms** |
| Speedup | 0.9x (meaningless) | **1.88x** (real) |

## Chunked Prefill

vLLM V1 default `max_num_batched_tokens = 8192`. A 25K prompt is processed in ~3 chunks:
- Chunk 1: M=8192 tokens
- Chunk 2: M=8192 tokens
- Chunk 3: M=~8617 tokens

Each chunk goes through all 28 layers. ESIMD MoE log confirms: `ESIMD MoE prefill: M=8192`.

## Roofline Analysis (25K tokens, 96 TFLOPS FP16 DPAS)

### Per-Token FLOPs (all 28 layers)
| Component | Layers | FLOPs/token/layer | Total/token |
|-----------|--------|-------------------|-------------|
| Attention qkv+o (gated Q) | 28 | 52.4M | 1,468M |
| MoE routed (topk=16, N=512) | 27 | 100.7M | 2,718M |
| Shared expert (N=512, gated) | 27 | 6.3M | 170M |
| Dense layer 0 FFN (N=8192) | 1 | 100.7M | 101M |
| **Total** | | | **4,456M** |

### 25K Token Summary
| Metric | Value |
|--------|-------|
| Total linear FLOPs | **111.4 TFLOP** |
| Roofline @ 96T | **1.16s** |
| ESIMD measured (dense attn) | 4.27s → 26.1 TFLOPS (27%) |
| Triton measured (dense attn) | 8.03s → 13.9 TFLOPS (14.5%) |

Gap from roofline due to: O(n²) attention SDP, Python scheduling, vLLM overhead.

### MiniCPM5 Architecture Notes
- `intermediate_size = 8192` → dense layer 0 FFN only
- `moe_intermediate_size = 512` → per routed expert AND shared expert
- Shared expert: `moe_intermediate_size × n_shared_experts = 512 × 1 = 512`
- `use_gated_attention = true` → Q heads doubled (8192 → 4096 Q + 4096 gate)

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MINICPM5_ESIMD_MOE` | `0` | Enable ESIMD MoE kernels |
| `MINICPM5_ESIMD_MOE_TS` | `0` | Force transposed scales in decode |
| `MINICPM5_MOE_INSPECT` | `0` | Dump tensor shapes/values on first call |

## E2E Test Scripts

### test_prefill_walltime.py
Clean wall-time measurement with:
- `enable_prefix_caching=False`
- `torch.xpu.synchronize()` before/after timing
- Configurable attention backend (dense vs sparse)
- 2 warmup runs (covers oneDNN JIT)

```bash
python tests/e2e/test_prefill_walltime.py --tokens 25000 --attn ESIMD_ATTN
python tests/e2e/test_prefill_walltime.py --tokens 25000 --attn INFLLMV2_ESIMD_ATTN
python tests/e2e/test_prefill_walltime.py --tokens 25000 --esimd-only
```

### test_moe_prefill_e2e_compare.py
Side-by-side Triton vs ESIMD comparison with Wikipedia 25K prompts.
Creates and destroys LLM between runs to ensure clean state.

## Assets

- [minicpm5_moe.py](assets/minicpm5_moe.py) — vLLM model: dispatch logic, routing, scale management (1097 lines)
- [test_prefill_walltime.py](assets/test_prefill_walltime.py) — E2E wall-time benchmark with APC disabled
- [test_moe_prefill_e2e_compare.py](assets/test_moe_prefill_e2e_compare.py) — Side-by-side Triton vs ESIMD comparison

## References

- [prefix-caching-gotcha.md](references/prefix-caching-gotcha.md) — APC causes fake benchmarks: 161ms vs real 8025ms
- [dispatch-thresholds.md](references/dispatch-thresholds.md) — M-based decode/prefill/fallback routing, chunked prefill
- [roofline-analysis.md](references/roofline-analysis.md) — 111.4 TFLOP at 96T peak, per-component FLOPs breakdown

## Related Skills
- `kernel_xpu_integration_linux` — Build system, doubleGRF, op registration
- `vllm-xpu-bmg-setup` — vLLM setup, model loading, runtime config
- `infllmv2-sparse-attention` — Sparse attention (combined with MoE for long context)
- `esimd-kernel-testing` — Correctness/perf testing methodology
