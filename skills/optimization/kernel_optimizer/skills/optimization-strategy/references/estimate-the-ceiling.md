# Estimate the ceiling before building

Moved out of `optimization-strategy/SKILL.md` (the entry file) to keep it small; the section below is unchanged.

## Estimate the ceiling before building

Before a new kernel or variant, estimate what it can save at best, and compare with the
caller's threshold (the e2e threshold is set by the pipeline, e.g. LAIATH; the method here is the
kernel-level part):
- best case = (current time − own roofline, or − an ablation floor) × calls per request;
- an ablation floor is cheaper than a design: turn the suspected cost off and time the rest
  (`kernel_basic_skills/hw-profile-and-asm-analysis/references/ablation-ladder.md`);
- if the best case is below the threshold, do not build it; write the estimate down instead.

Rule (R, three cases on one model, Qwen4-35B-A3B 4K prefill, B70, 2026-12):
- mHC down + act v3: best 163.7 µs vs oneDNN 177 + 3 µs → ≈ 1.3 ms per 4K, below the 3 ms bar →
  not wired. The ceiling diag (xn L1-resident, 122 µs) said even perfect xn access gives ~4.5 ms.
- Host pre-prefill fixes: all measured items together ≈ 1.5 ms, inside the 5-rep e2e noise → not done.
- MoE fused down + combine: projected 32 × 62 + 8 × 41 µs ≈ 2.3 ms before building; measured
  e2e layer sum 273.8 → 269.9 ms (−3.9 ms; vtune-lite: Q5_K 1252 → 1148 µs, Q6_K 1341 → 1259 µs per
  layer, i.e. the prediction was low but the sign and size class were right) → built.

Two checks for decode steps with hundreds of launches (2026-12-22, DF2 verify, B70):
- size the ceiling from **standalone** kernel times, not from per-kernel event timing in the
  engine, which adds ~5.7 us per launch and overstated the headroom about 2x;
- before more kernel work, measure GPU idle per step (step time − summed device time). 1.2-1.5 ms
  idle in a 15.9 ms round, plus 250-300 us of serial host prep between dependent phases, points to a
  per-step graph or a megakernel, not to another single-kernel round. Method:
  `kernel_basic_skills/hw-profile-and-asm-analysis/references/serving-step-measurement-traps.md`.
