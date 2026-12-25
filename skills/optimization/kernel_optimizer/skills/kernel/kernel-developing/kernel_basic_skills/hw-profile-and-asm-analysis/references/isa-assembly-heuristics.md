# Hardware Profile & Assembly Analysis — ISA / Assembly-Reading Heuristics

Extracted from [`../SKILL.md`](../SKILL.md). Read alongside the curated `hw_profile` trend and counter tables in `SKILL.md`.

## ISA / assembly-reading heuristics

`hw_profile.asm`: `asm_path` (the disassembled `.asm` file `verify_agent`
produced — read it directly if you need to confirm something these summary
counters don't capture), plus counters `dpas_count`, `mov_count`,
`send_count`, `spill_fill_detected` (bool), and free-text `notes`.

**For DPAS-claiming nodes, read `notes` FIRST**: `verify_agent` records the
native-lowering verdict there (per its DPAS-lowering duty) —
"NATIVE DPAS CONFIRMED" vs "DPAS LOWERING UNPROVEN" vs the collection-artifact
explanation. The XMX counters alone can lie: a short collection window over a
multi-kernel exe has been observed producing `xmx_active_pct = 0` with ALU
totals implausibly LOWER than a single-phase pass — the artifact, not
emulation (the same candidate's zebin asm provably contained native
`dpas.8x8`, and the rerun with a longer window showed real XMX execution).
When a node's XMX counters and its `notes` verdict disagree, trust the
`notes`/asm; when the counters show 0 and totals are internally inconsistent
(whole-kernel ALU below a phase's ALU), treat the profile as suspect rather
than re-deriving an "emulation" conclusion design-side.

Reading tips (apply to any DPAS/XMX kernel):

- **DPAS density**: count consecutive `dpas.8x8` (or similar) instructions
  between intervening `send`/`mov` blocks. Dense runs = the pipeline is
  staying fed; frequent interruption = data isn't ready when needed (pairs
  with a high `sbid_pct`/`send_pct` stall reading).
- **Register spill/fill**: scratch send/MOV needs its hot path and real traffic located.
  **Superseded (2026-11-16)**: the old "shrink the tile/add GRF almost unconditionally; spill
  always regresses" was too strong. Compare the net effect of spill cost, parallelism, and fewer
  phases; likewise, zero spill does not prove a kernel is faster. List private area, GRF spill,
  and flag spill separately; a missing field is unknown. Pre-declared hard resource thresholds
  still apply; do not relax them ad hoc because a candidate is fast.
- **`mov` count**: large blocks of `mov` (especially register-shuffle
  patterns, not simple copies) indicate register-transpose overhead — a
  candidate for SLM-based transpose instead (`lsc_slm_scatter`), or doing a
  type conversion (fp32→fp16) before the transpose instead of after (halves
  the register traffic moved).
- **`send` count**: proportional to memory-op count; cross-check against
  `instructions.send` — if this ISA-level count is far higher than
  what the algorithm's declared load/store count would predict, some of it
  is spill traffic, not real data movement.
- **`{Atomic}` tag on DPAS** (visible directly in the `.asm`, not
  summarized in a counter): indicates the compiler chained consecutive DPAS
  ops into the systolic pipeline without an intervening drain — a sign of
  good DPAS scheduling; its absence where you expected chaining is worth
  investigating.
- **`math.exp` / other transcendental op count**: for softmax/nonlinear
  kernels, a high count relative to the element count suggests the
  nonlinear op isn't vectorized as tightly as it could be.
- **Sync instructions**: separate scoreboard dependency waits, WG/grid barriers, and memory
  fences; their wait scope and visibility differ. **Superseded (2026-11-16)**: the old "every
  sync drains the whole pipeline" was too strong. Locate the cost from the arrival tail, the
  dependency chain, and the real wait time, then compare split arrive/wait, the necessary memory
  semantics, or task redistribution. Do not blindly delete syncs by instruction count.
- **Two kernels, same algorithm, one slower?** Diff them phase by phase instead of
  reading counters: opcode histogram with SIMD32 = 2 issue cycles, SWSB producer→wait
  slack per producer type, send/DPAS order, ablation ladder (loads-only / no-dequant /
  no-DPAS / no-reduction, same byte volume), L2-resident run, and in-kernel `%tsc`
  timestamps. Method + scripts: [`isa-slack-tsc-ablation.md`](isa-slack-tsc-ablation.md)
  (worked example: `gemv-gguf-quant/iq2-xxs`, sycl-tla brought to ESIMD parity).
- **Before any profile of a multi-kernel op, compare per-phase device time with the wall time per call**: a
  host-side queue construction / device→host read per call made one candidate 14.7 ms wall vs 0.66 ms of GPU
  work, unnoticed for 7 runs — `kernel_specific_skills/quantized-kv-fused-sdp/tq-k3v4-decode-b70/references/measurement.md`.
