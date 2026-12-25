# qsa_sparse_sdp_prefill — QSA-shape sparse SDP pilot (Xe2-BMG B70)

Execution vehicle for the **`dsa-qsa-sparse-attention`** strategy skill:
per-query TOKEN-level selections (Qwen3.8-Flash-Next QSA shape) consumed by a
sparse SDP on Intel Xe2.

## Shapes (exact QSA, bf16, KV NOT paged)

| Buffer | Shape | Notes |
|---|---|---|
| `q` | [4096, 24, 256] bf16 | Q-chunk = last 4096 tokens of the context |
| `k`, `v` | [131072, 2, 256] bf16 | contiguous, 128K tokens, 2 kv heads |
| `block_indices` | [4096, 512] int32 | per query: 512 selected 4-token block START positions |
| `output` | [4096, 24, 256] bf16 | heads ordered; kv-head group g owns heads g*12..g*12+11 |

Selection semantics: query `i` sees causal prefix `SKV-4096+i+1`; its 512
blocks are ONE frozen random draw (seed 1234): 511 uniformly-random fully
visible blocks + the query's own (possibly partial) block, sorted ascending,
deduped. Cross-query overlap is random by construction → union/W-gated reuse
is NOT expected to pay; per-query execution (Form A) is the design target.

Budget per query: 512×4 = 2048 tokens of 128K → 1.6% sparsity.
Memory-bound by construction: ~25 MFLOP vs ~4 MB KV per query ≈ 12 FLOP/B.

## Run order (target box)

```bat
:: 1. materialize buffers + frozen reference + baseline timing (~GB-scale gathers, slow)
launch_pytorch_xpu.bat gen_pilot_data.py

:: 2. (one-time) absolutize contract paths for THIS machine
python fix_contract_paths.py

:: 3. launch the kernel_optimizer workflow with input_contract.json
```

`SMOKE=1` shrinks shapes (SQ=8, SKV=8192) for a fast script sanity check.

## Optimization intent (for design_agent — full strategy in the skill)

- Memory-bound: never read unselected K/V; never re-read per q head (12
  heads share one selection; M-tile = GQA group).
- Varying-gather ban: sorted runs → control-flow loop of uniform-base
  regular block loads into SLM; coalesce adjacent blocks into longer runs.
- hd=256 GRF: Q in SLM; head_dim half-split for the AV accumulator.
- DPAS: k=16 fixed; {m,n} = {4-8, 16} swappable; heads on M, never N.

## Baseline

Eager PyTorch (gather + einsum softmax attention per kv-head group), timed
via `reproduce_baseline.py` (documented baseline-only count: warmup 3 /
iters 10 — each call gathers ~16 GB through torch indexing).
