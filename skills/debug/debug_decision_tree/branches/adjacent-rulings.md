# Adjacent rulings (same category, not in the core tree)

These belong to GAP-05 and frequently co-occur — consult when the core branches don't fit:

- **Utilization at zero with memory still occupied → classify as a HANG, not idle.**
  Compute empty + memory occupied + server still answers health checks ⇒ treat as hung
  (page fault or SW hang), not waiting for input. Split: page fault → appears in
  memory-access traces; SW hang → CPU-side loop stuck, check return codes and add
  stage-level tracing. *(For crash/TDR dumps, route to the `gather-tdr-info` skill.)*
- **Memory-footprint analysis → three-way comparison.** Trace Qwen API, Gemma API, and
  Gemma bench. Bench-vs-API (same model) isolates request-lifecycle allocations;
  Gemma-API-vs-Qwen-API isolates architecture-specific allocations.
- **TQ (TurboQuant) divergence → verify non-TQ layers first, then isolate TQ.** Confirm
  non-TQ hidden states match the reference (cosine ≥ ~0.999); if they do, the forward pass
  up to the TQ point is correct and TQ can be isolated as the variable.
- **2-session MTP works but single-session AR is wrong → investigate the path that differs.**
  The bug lives in the code path that differs between single-session AR and batched MTP,
  not in TQ itself. Compare dispatch sequences and TQ application points of both paths.
