# Prefix Caching Gotcha: Fake Benchmark Numbers in vLLM V1

## The Bug in Benchmarking

vLLM V1 enables **automatic prefix caching (APC)** by default. When running repeated
prompts (typical in benchmarking: warmup + N timed runs), the second run onwards gets
100% KV cache hit and **skips all prefill compute entirely**.

### Observed Symptoms

```
Run 0 (warmup):  7890ms  ← real prefill, all layers executed
Run 1 (timed):    161ms  ← FAKE! KV cache fully reused, zero compute
Run 2 (timed):    161ms  ← FAKE!
Run 3 (timed):    160ms  ← FAKE!
Average:          161ms   ← completely wrong
```

The 161ms is just the overhead of: prompt tokenization + KV cache lookup + 1 decode step.
No attention, no MoE, no GEMM executed.

### Why It's Hard to Detect

- No warning or log message from vLLM about cache hit
- The model still generates correct output (KV cache is valid)
- Numbers look plausible for short prompts (~500 tokens)
- Only obvious at long context (25K tokens) where real prefill should be 4-8 seconds

## The Fix

```python
llm = LLM(
    model=MODEL_PATH,
    enable_prefix_caching=False,  # CRITICAL: disable APC
    enforce_eager=True,
    ...
)
```

### Additional Timing Fixes

```python
# GPU sync barriers for accurate wall-time
torch.xpu.synchronize()
t0 = time.perf_counter()
output = llm.generate([prompt], sampling_params)
torch.xpu.synchronize()
t1 = time.perf_counter()
wall_time = t1 - t0
```

Without `torch.xpu.synchronize()`, the timing may not include GPU kernel completion,
especially for async dispatch on XPU.

### Warmup Runs

Use 2 warmup runs (not 1) before timing:
- Warmup 1: triggers SYCL JIT, oneDNN primitive creation, memory allocation
- Warmup 2: verifies steady-state (sometimes warmup 1 triggers cold-start paths
  that don't recur)

## Real vs Fake Numbers (25K tokens, MiniCPM5)

| Metric | With APC (FAKE) | Without APC (REAL) |
|--------|----------------|-------------------|
| Triton MoE TTFT | ~161ms | **8025ms** |
| ESIMD MoE TTFT | ~179ms | **4269ms** |
| Speedup | 0.9x (meaningless) | **1.88x** (real) |
| Sparse + ESIMD | ~163ms | **3462ms** |
| Sparse speedup | 0.98x (meaningless) | **2.28x** (real) |

The "with APC" numbers show ~1x speedup because both paths skip compute entirely.
Only with APC disabled do real kernel differences appear.

## When APC Is Legitimate

APC is a valid optimization for production serving with repeated/shared prefixes
(e.g., system prompts). It should only be disabled for:
- Kernel performance benchmarking
- MoE dispatch path testing
- Attention backend comparison
- Any measurement where prefill compute matters
