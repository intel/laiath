# Branch E — Divergence appears as a STEP FUNCTION exactly at a chunk/resume/pass boundary → suspect a DECOUPLED GATE / stale shadow-buffer, not gradual KV growth

> Codified from two separate real bugs that cost the most investigation time in the
> 192-expert (Qwen3.6-pruned-v2) enablement: #1004
> item 8 (decode-time stale f32 MoE scratch, fixed in #1005) and
> #1017 (chunked-prefill GDN bf16
> residual carrier, fixed in #1018) — **the exact same bug shape**, found twice, ~a session apart.

- **Symptom**: Output is correct up to a boundary (end of layer N-1 / end of chunk 1 / end of
  a resumed pass), then wrong from the very first position/layer *after* the boundary —
  uniformly wrong across everything past it, not a slow degradation. A hidden-state diff
  against golden shows the FIRST divergent layer/position sits exactly at the boundary, at a
  magnitude consistent with reading garbage, not with compounding rounding error.
- **Decision**: Suspect a **decoupled-gate / stale-shadow-buffer** handoff, not KV re-use and
  not kernel math. Specifically: some optimization maintains a bf16 (or otherwise shadow)
  "fast" copy of a buffer, gated by condition **G1** ("did the producer take the fast path
  this time?"). Some downstream consumer reads that shadow buffer unconditionally, or under a
  **different** condition **G2** that looks related but isn't the same check. When a
  model-specific config (a new dtype, a new quant combination, a new expert count) makes G1
  false while G2 still lets the consumer read the shadow buffer, the consumer reads **stale**
  data left over from the last time the producer actually ran the fast path — often the
  previous layer, the previous chunk, or (worse) session start.
- **Why this masquerades as something else**: the *selection*/*routing* logic upstream is
  often still correct (e.g. MoE expert routing, or which layer runs which path) — only the
  *data* fed into the correct branch is wrong. This makes the bug invisible to anything that
  only checks "did we call the right function," and it can look layer-0-clean / boundary-1-clean
  if the first pass happens to take the slow (always-fresh) path — see #1004 item 8's
  "why layer-0-clean looked like a state-saturation signature" note.
- **Check in order**:
  1. **Find G1 and G2 as two SEPARATE conditions**, not one. Grep for every reader of the
     shadow buffer and every writer of it; write down each one's actual gating expression.
     Do not assume they're the same condition just because they look like they should be.
  2. **Force G1 false while G2 stays true** (or vice versa) and see if the corruption appears/
     disappears deterministically — this is the fastest confirming experiment, faster than a
     full golden-hidden-state diff.
  3. **Bisection technique**: compare the SUSPECT STATEFUL COMPONENT's own raw output (not the
     final model output) between the broken run and a working control, at a position/boundary
     both configs process identically (e.g. the last token before a chunk boundary, computed
     both with and without chunking). If that component's own output is byte-identical between
     the two, the component itself (and its state handoff) is **exonerated** — the corruption
     is downstream, in whatever consumes that component's output next. This is what separated
     "GDN state handoff is fine" from "the bf16 residual carrier reads stale `attn_out_bf16`"
     in #1017 — GDN's own `attn_out` hashed identically across the broken/working runs, so the
     hunt moved one hop downstream instead of re-litigating GDN.
  4. **Isolating experiment**: if there is a config knob that removes the boundary entirely
     (a bigger chunk size, a non-chunked code path, a different KV-resume mode), run the exact
     same input through it. If the bug disappears, it is boundary-specific by definition — stop
     looking at per-token kernel math, it is not the target.
- **Caveat**: do not confuse this with [Branch B](branch-b-late-divergence-kv.md) (late-only,
  *gradually growing* divergence from real KV re-use / accumulated state) — the tell is the
  SHAPE of the divergence-vs-position curve: a step at one exact position ⇒ Branch E; a
  gradual/compounding ramp ⇒ Branch B.
