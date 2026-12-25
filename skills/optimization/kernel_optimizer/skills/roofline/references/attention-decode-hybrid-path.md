# Attention-decode hybrid path and the generalized-M XMX gate

## Attention-decode hybrid path (`ATTENTION_DECODE_OP_KINDS`) + the generalized-M XMX gate

Some kernels' real cost is driven by a hidden axis (e.g. cached `context_len`)
that never appears in any single `io_buffers` entry's shape, and whose K/V
arrive sub-byte-packed across several buffers -- `infer_mnk`'s generic
2-input/1-output matmul-shape heuristic cannot represent this without lying
about shapes. For any `kernel.op_kind` listed in `roofline_calc.py`'s
`ATTENTION_DECODE_OP_KINDS`, `compute_flops_and_bound_path` takes a hard
early-return into `compute_attention_decode_hybrid_flops`, which reads
`kernel.axes` (`batch`, `seq_q`, `n_q_heads`, `n_kv_heads`, `head_dim`,
`context_len` -- required on the contract for these op_kinds) instead of
buffer shapes, and prices additive terms, each against its own correct
roofline: the QK^T+PV matmul-like term, the per-query preprocessing term
(FWHT rotation on Q -- QUANTIZED FLAVOR ONLY, priced once per query, not
scaled by `context_len`), the K/V dequant term (QUANTIZED FLAVOR ONLY,
scaled by `n_kv_heads`, not `n_q_heads`, reflecting GQA reuse), and the
softmax term (reusing the existing `OP_KIND_FORMULAS["softmax"]` tuple).
The set is PAGE-AGNOSTIC: `sdp_decode_paged_quant` (TQ/K3V4: attention +
FWHT + dequant + softmax) and `sdp_decode` (plain bf16: attention +
softmax only) share the formula -- page layout never enters any term.
This is fully additive -- only fires for an `op_kind` exactly in that set,
every other kernel's computation is unaffected.

> NOTE: per-op_kind roofline formula coverage (formulas + skills + scripts)
> beyond these two decode flavors is planned future work; the flat
> `fallback_generic_*` path below is the intended stopgap until then.

**Causal masking** (`axes.is_causal`, default `false` when absent): scales
the matmul term and the softmax term by `causal_frac` (0.5 for the common
square `seq_q == context_len` case, the general triangular fraction
otherwise) — NOT the FWHT or dequant terms, which cost the same regardless
of how much of the score matrix ends up masked out. **Get this wrong for a
genuinely causal kernel and the compute floor is priced against the full
bidirectional score matrix — roughly 2x too high** — which then makes the
ROI classifier under-report real headroom (a kernel sitting at 50% of its
true causal floor looks like it's already near a, fictitiously loose,
ceiling). This is not hypothetical: a real run's `meta.hints` text baked
in the uncorrected ~2x-inflated floor for a contract whose own `task`
free-text said "causal" — confirmed via that run's `trace/roofline.json`,
where `attn_flops` exactly matched the full non-causal count. Fixed
2026-08-18; any contract for a causal `ATTENTION_DECODE_OP_KINDS` kernel
must set `axes.is_causal: true` explicitly, and any hand-written `hints`
text quoting a FLOP/ms figure should be re-derived from the corrected
tool output, not copied from an old run.

**The generalized-M XMX gate is a general principle, not specific to any one
kernel.** The `M>=4` DPAS/XMX gate isn't literally "this one query's own row
count" -- it's "how many independent query rows can be batched into one
matmul instruction without changing the result." For GQA attention, the
`group_size = n_q_heads / n_kv_heads` query heads sharing one KV head all
multiply against the *same* K/V data, so they can legally be batched into one
larger-M matmul: the correct gate uses `m_eff = seq_q * group_size`, not the
naive per-query-head `seq_q` alone. A `seq_q=3` decode step looks below the
gate in isolation, but an 8:1 GQA ratio pushes the batchable group to
`m_eff=24`. This reflects the roofline ceiling's own definition (the
theoretically-best-achievable implementation), independent of whether any
given `design_agent` candidate actually performs the batching --
`design_agent` is never shown this number, same as every other roofline
value (see the ROI section above). **Any future op_kind with a small
per-item M but a provably-batchable shared dimension** (a GQA head-group
here, or any other reduction a candidate could legally fuse across without
changing results) **should use this batched effective M for its own XMX
gate** -- check for it explicitly per op_kind rather than defaulting to the
naive per-item M.
