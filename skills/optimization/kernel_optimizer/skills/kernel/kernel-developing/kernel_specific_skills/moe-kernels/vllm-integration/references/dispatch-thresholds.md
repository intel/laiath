# MoE Dispatch Thresholds: Decode vs Prefill vs Fallback

## Token Count-Based Dispatch

```python
def forward(self, hidden_states, router_logits):
    M = hidden_states.shape[0]  # total tokens in batch

    if ESIMD_MOE_ENABLED and tp_size == 1 and not is_sequence_parallel:
        if M > 64:
            return self._esimd_prefill_forward(hidden_states, router_logits)
        elif M <= 8:
            return self._esimd_forward(hidden_states, router_logits)

    # Fallback: vLLM SharedFusedMoE (Triton)
    return self.experts(hidden_states, router_logits)
```

## Why These Thresholds

### M ≤ 8: ESIMD Decode (Memory-Bound GEMV)

At small batch sizes, MoE is memory-bandwidth-bound. Each expert's weight matrix
(~512KB for w13, ~256KB for w2) must be loaded regardless of how many tokens use it.

**ESIMD decode** uses dequant_dot fusion + ROWS batching to maximize bandwidth:
- M=1: 295 GB/s (65.6% of peak)
- M=8: 370 GB/s (82.2% of peak)

**Why not M ≤ 16?** Beyond M=8, the per-token compute starts to matter, and
the GEMV kernel's single-thread-per-dot-product model becomes less efficient
than tiled GEMM approaches.

### M > 64: ESIMD Prefill (Compute-Bound GGEMV/oneDNN)

At large batch sizes, MoE becomes compute-bound. The DPAS systolic array needs
enough tokens to fill its pipeline efficiently.

**GGEMV** (DPAS 8×8, doubleGRF): efficient when expert has ≤64 tokens.
Tiling is MS=4 × 16 = 64 max tokens. Beyond 64, would need multi-pass.

**oneDNN**: efficient for >64 tokens per expert. JIT-compiled matmul with
W4A16 INT4 support, pre-cached primitives.

**Dispatch within prefill**: CPU routing counts tokens per expert, then:
- Expert with ≤64 tokens → GGEMV
- Expert with >64 tokens → oneDNN

### 9 ≤ M ≤ 64: Triton Fallback (Gap Region)

This range is a compromise:
- Too many tokens for efficient per-token GEMV (input amortization lost)
- Too few tokens for DPAS to reach high utilization
- Triton's fused MoE kernel handles this range adequately

In practice, this gap is rarely hit during inference:
- Decode: M = batch_size (typically 1-8 for single-request serving)
- Prefill: M = chunk_size (typically 8192 per chunk)

## Chunked Prefill Impact

vLLM V1 uses `max_num_batched_tokens = 8192` by default. A 25K-token prompt
is split into ~3 chunks of M≈8192. Each chunk goes through all 28 layers,
with each MoE layer seeing M=8192 → ESIMD prefill path.

The ESIMD prefill log confirms: `ESIMD MoE prefill: M=8192, num_chunks=34`
(34 = number of active experts, each getting M/E×topk ≈ 819 tokens on average).

## Guard Conditions

### `tp_size == 1`
ESIMD MoE kernels don't support tensor parallelism (weight sharding across GPUs).
Falls back to Triton for multi-GPU setups.

### `not is_sequence_parallel`
Sequence parallelism splits M across GPUs, changing the dispatch math.
Not supported by ESIMD kernels.

### `MINICPM5_ESIMD_MOE` Environment Variable
Master switch, defaults to `0` (disabled). Set to `1` to enable ESIMD MoE.
This allows side-by-side comparison with Triton on the same binary.
