---
type: design-note
---
# When to ask kernel_optimizer for a megakernel / monokernel

For upstream (pipeline) agents and people who write Input Contracts. A
**megakernel** (also called a monokernel here) is a resident (persistent) kernel design per
decoder layer per step -- usually ONE kernel, at most a few (the contract's limit is
`max_kernels_per_call`, default 8): the mixer (attention / GDN), the MoE with its shared expert, and under TP
both all-reduces inside the kernel. It is a different product from a faster
single op, so the caller decides whether to ask for it. kernel_optimizer's
director_agent applies the same rule (its advisory `mega_candidate` flag), and
design_agent follows it.

## The rule

Ask for a megakernel when **all** of these hold:

| # | condition | why (evidence, conditions in the cited skill) |
|---|---|---|
| 1 | **MoE model**, and the module is a whole decoder layer (or its mixer + MoE part) | Every measured win is on MoE layers. The active weights per token are small, so a layer's time at decode is 100-200 us, and fixed costs are a large share of it: launches, glue kernels, collectives and stage tails. At TP1 that is ~36 us of glue per layer; at TP2 it is ~18 us of XCCL per layer. For dense models only a faster all-reduce has been measured: on Qwen4 (dense) at TP2, 5.87 vs 10.91 us per all-reduce, at most 0.65 ms per token. There is no evidence for a dense-layer megakernel yet |
| 2 | **decode**, with **fewer than 8 tokens per step**, counting speculative decoding: batch x (k+1) for an MTP / EAGLE verify of k draft tokens, and the drafter's own steps | The gain shrinks with rows: the 1K-prompt TP2 TPOT on Xe2 was 5.31 vs 7.34 ms at c=1 (1.38x) and 12.24 vs 13.76 ms at c=8 (1.12x). At 8 rows the fixed per-layer overhead is shared by 8 rows and little is left to win. Wider steps (and prefill) stay on the standard kernels. The integrations serve at most 8 tokens a step |
| 3 | **Xe2 (B60 / B65 / B70) with TP >= 2** | At TP2 the in-kernel all-reduce replaces ~18 us of library collectives per layer with ~7.5 us. Measured on B70 TP2: attention + MoE layer 154.9 vs 196.5 us, GDN + MoE layer 99.5 vs 134 us. At TP1 on Xe2, nearly all of the single-card gain (265 vs 361-367 us) came from a better attention kernel, not from fusing (non-attention ~137 vs ~142 us). Ask for the better attention kernel there, not for a fused layer |

Other device families: the internal rule is in
`an internal-only file`.

Also check these before asking:

- **Core count**: the resident grid is one work-group per Xe core, and every
  work-group must be resident at once. A device with fewer cores than the
  variant expects deadlocks unless a variant for it exists (B70 32 cores; B60
  20 cores was functional, untuned).
- **The pipeline can keep the standard path** for every shape the megakernel
  does not serve: prefill, more than 8 tokens, mixed decode + verify batches.
  It must also make all ranks agree on which path a step takes.
- **Graph capture**: the kernel will be replayed from a graph, so its epochs /
  tags live in device memory. A host value baked into a recorded graph replays
  unchanged. The oneCCL Arc all-reduce failed in XPU graphs for exactly this
  reason.

When a condition fails, ask for the separate kernels instead (one contract per
op, or a module with `fusion_scope: "free"` or `"keep_stages"`).

## How to ask (Input Contract fields)

```json
"kernel": {
  "name": "moe_layer_decode_tp2",
  "op_kind": "decoder_layer_decode",
  "combination": ["moe_layer_decode_tp2"],
  "mega": true,
  "stages": [
    {"name": "attn_front", "ops": "residual add + RMSNorm + fp8 qkv GEMV + q/k norm + RoPE + KV write", "baseline_symbol": "..."},
    {"name": "attn", "ops": "paged decode attention", "baseline_symbol": "..."},
    {"name": "o_proj", "ops": "output gate + fp8 o_proj", "baseline_symbol": "...", "allreduce_after": true},
    {"name": "moe", "ops": "RMSNorm + router top-k + routed experts + shared expert", "baseline_symbol": "...", "allreduce_after": true}
  ],
  "axes": {"batch": 1, "seq_q": 1, "n_q_heads": 8, "n_kv_heads": 1, "head_dim": 256, "context_len": 32768,
           "streamed_weight_bytes": 0, "active_weight_params": 0}
},
"platform": {"device": "Xe2-BMG B70", "backend": "auto", "gpu_ids": "1,3",
             "tp": {"size": 2, "comm": "in_kernel_p2p", "allreduces_per_call": 2, "allreduce_bytes": 4096}},
"baseline": {"kind": "reference_impl", "source_path": "...", "callable": "ref_layer:run",
             "stage_chain": {"callable": "chain_layer:run", "launcher": "torchrun --nproc-per-node 2 chain_layer.py"},
             "ref_source": "stage_chain_dump",
             "ref_crosscheck": {"callable": "eager_layer:run", "scope": "batch 1, context 2048, unsharded, one card"}},
"io_buffers": {"format": "bin",
  "input_bins": [{"name": "hidden", "path": "...", "shape": [1, 4096], "dtype": "bf16"},
                 {"name": "k_cache", "path": "...", "shape": ["..."], "dtype": "fp8", "rank_paths": ["...", "..."]}],
  "output_bins": [{"name": "hidden_out", "path": "...", "shape": [1, 4096], "dtype": "bf16"},
                  {"name": "residual_out", "path": "...", "shape": [1, 4096], "dtype": "bf16"},
                  {"name": "k_cache_out", "path": "...", "shape": ["..."], "dtype": "fp8", "inplace_of": "k_cache",
                   "rank_paths": ["...", "..."]}]}
```

(with `"capture_safe": true` in `kernel` when the pipeline replays the layer
from a graph)

- **Mega = mono = at most 8 kernels.** `"mega": true`, `"mono": true` and
  `"fusion_scope": "mega"` are the same requirement; set any one. It is
  enforced: verify counts the kernel launches per call per rank (every queue)
  and the driver rejects a candidate above `"max_kernels_per_call"` (default
  8, at most 8); the run becomes a megakernel run (impl on the strongest
  model). The default is not 1 because a latency-bound stage can need its own
  launch shape: in the Qwen4 QSA layer a WG-specialized indexer front kernel
  plus a back-half kernel (2 launches) beat the single kernel, 147.4 vs
  179.8 µs (`megakernel-decode/references/case-qwen4-indexer-tp2-b70.md`).
  For exactly one launch use `"fusion_scope": "one_kernel"` or
  `"max_kernels_per_call": 1`. Words in `hints` / `task` ("use mono") are
  not enforced. Caller rules: `workflow/user_discipline.md` Rule 13.
- `stages` + `baseline.stage_chain` give the run a real yardstick: the chain
  of existing kernels the pipeline runs today, timed per stage. An eager
  reference alone makes every speedup meaningless; director refuses a module
  without a chain unless `baseline.no_chain_reason` says why none exists.
- Under `platform.tp`, `io_buffers` entries are per rank (`rank_paths`, with
  `shard_axis` + `full_path` so the shards can be checked against the unsharded
  tensor). Director checks the cards' PCIe links and peer bandwidth before
  anything runs.
- `axes.streamed_weight_bytes` / `active_weight_params` are per rank under TP.
- **Every output, every side effect.** List hidden and residual outputs and
  every in-place write as an output with `inplace_of` (the KV-cache write is
  the input's post-call state). The golden ULT gates every declared output;
  an undeclared write is never checked, and director refuses a module whose
  stages write into an input that no output declares.
- `kernel.capture_safe: true` when the pipeline replays the layer from a
  graph: per-call values (epochs, tags) must live in device memory. verify
  checks the source and a violating candidate is never accepted. Graph-level
  work (capture ranges, metadata refresh) stays with the pipeline.
- **Reference dumped from the chain (`baseline.ref_source:
  "stage_chain_dump"`) -- megakernel / monokernel modules only.** A
  100+-op layer has no practical hand-written reference, and hand-written
  ones drift from production (one pilot re-quantized block-FP8 weights as
  per-tensor). The pipeline may then dump inputs and every output from its
  own layer forward at the hook point: real weights and KV cache, the
  original quantization, each rank's actual tensors as `rank_paths`, every
  output including in-place writes, with known-bad paths off (no oneCCL ARC
  all-reduce, eager or graphs off for the dump). Because the reference is
  then the baseline itself, `baseline.ref_crosscheck` is required: an
  independent eager implementation (not the chain's kernels or collectives)
  that kernel_optimizer gates the dump against, at least on a reduced case.
  The caller should do the dump (it knows the hook point); if the output
  files are absent, benchmark_agent dumps through `stage_chain`. For
  anything that is not a mega/mono module the caller provides the reference
  (`upstream_reference`, the default).

Field reference: `workflow/contracts/input_contract.schema.json`. Kernel
design for the megakernel:
`skills/kernel/kernel-developing/kernel_specific_skills/megakernel-decode/SKILL.md`;
multi-GPU testing: `skills/kernel/kernel-developing/kernel_toolchain_skills/multi-gpu-tp-kernel-testing/SKILL.md`.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
