# New-model / new-dtype-combination enablement (codified from #1004, #1006/#1014→#1015)

These bugs are specific to enabling a model whose tensors combine quant dtypes in a
combination that has never been exercised before (e.g. Qwen3.6-pruned-v2's 192-expert,
K-quant-GDN, mixed-dtype shexp/down_shexp) — before this, some dispatch site's default/
fallthrough arm was dead code; the new model makes it live for the first time.

- **New dtype combination → page fault or silent OOB, not a crash at the call site.**
  A dispatch `match`/`switch` that lacks an explicit arm for the new dtype combination will
  fall through to a **default arm written for a different dtype's layout** (e.g.
  reinterpreting a Q4_K buffer as Q8_0) — this does not fail loudly; it either produces
  silent wrong numbers (if the over/under-read stays in-bounds) or an async GPU page fault
  reported by the driver as a generic `OUT_OF_DEVICE_MEMORY`/`DEVICE_LOST` (see
  `gather-tdr-info` skill — don't trust that self-reported category over `classification ==
  "Page Fault"` ground truth). **Decision**: when enabling a new dtype/expert-count
  combination, grep every `match`/`switch` on the relevant dtype field for a `_ =>` /
  default arm and confirm it is a hard error, not a silent reinterpretation.
- **Two conceptually-related tensors sharing ONE dtype/config field → check they can actually
  diverge for the new model.** #1004 found FOUR separate sites of the same mistake: code
  assumed `gate_shexp`/`up_shexp`/`down_shexp` (or similar sibling tensors) always share one
  dtype, then read/wrote using the wrong sibling's dtype field once a model (pruned-v2)
  requantized only one of them differently. **Decision**: when a new model has ANY tensor
  pair that could independently vary (up/down, alpha/beta, gate/up), grep every use-site of
  the shared field name — don't assume dtype symmetry holds just because it always has before.
- **Use-after-free / dangling-pointer guard covers only ONE of several populated-field
  variants.** A null-check guarded against `field_a` being null (the originally-envisioned
  dtype's populated field) but a different dtype populates `field_b` instead, leaving the
  guard blind and a freed/dangling pointer still gets dereferenced. **Decision**: when an
  arena/buffer is conditionally freed based on "did dtype X still need this," verify the
  freed-check covers every dtype variant that could have populated it, not just the first
  one implemented.
- **CPU-expert shadow numerics wrong at AR M=1 (audit section 5: newtest3 graph, rel_l2 0.41; newtest0 -5
  similar).** The CPU path of the CPU-expert feature (`cpu_expert.rs`; not the bf16 shadow buffer of
  Branch E) can be correct at prefill M>1 and wrong at the autoregressive single-row step. Shadow numerics
  must be compared per M, not once: **Decision**: for a new model with CPU experts, compare the CPU path
  against the GPU path at M=1 as well as M>1 (rel_l2 per layer) before blaming the GPU kernels or the dtype.
- **Perf/vectorization-tier audit when reusing an existing dispatch ladder for a new dtype.**
  #1015 found a dispatch slot where sibling dtypes in the IDENTICAL fallback branch had
  different vectorization tiers — one sibling had an ESIMD kernel, the new dtype's sibling
  was still a bare scalar kernel, because nobody had written the ESIMD variant for that
  specific dtype yet (a coverage gap, not a design regression). **Decision**: when enabling a
  new dtype that reuses an existing dispatch ladder, audit every OTHER branch in the same
  ladder for GRF layout / memory pattern (block_load vs scalar) / SOA-vs-AOS / compute method
  — a "the code path is correct" audit is not the same as "the code path is at parity," and a
  silently-scalar fallback for one specific dtype combination is easy to miss without this
  explicit sibling-comparison pass.
