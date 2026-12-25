# Q4_K gate_up: 52% -> 86% of roofline at m = 16384 (B70, ESIMD)

Case: Qwen4-35B-A3B MoE prefill, Q4_K gate_up (H 2048, 256 experts, top-8, expert FF 512, so
gate|up N = 1024, K = 2048). FLOP = 2·m·8·1024·2048. Base kernel: `launch_gate_up_kq_v1<false,
false, 26>` (OPT 26 = SB3 + LEAN + RAWPF) from this skill's design. B70, clock locked at 2800 MHz
with a 290 W power cap. Under load it runs at 2380–2480 MHz. % is of peak **at the measured clock**,
peak(f) = 154.9 TF · f / 2600. Timing: in-sequence event median over interleaved ABBA rounds,
8 × 200 per m. A/A noise sd ≤ 0.3%. act_freq was sampled during each window.
Evidence grade: the final rows were measured in 2 sessions on one card. Rules
marked **R** reproduced on ≥ 2 cards or boxes.

## Ladder (µs, % at clock; all rows bitwise equal to the base, f64 rel_l2 2.18e-4 unless noted)

| step | m = 4096 | m = 8192 | m = 16384 | layout change |
|---|---|---|---|---|
| base OPT 26 | ~1850 (51.6) | ~3535 (54.6) | ~6887 (55.9) | no |
| v3 + E1 + E2 + msb + mbat | 1479 (63.8) | 2741 (69.8) | 5211 (72.6) | no |
| persistent (qe1) | ~1414 (67.1) | ~2606 (73.8) | ~4960 (77.0) | no |
| **g_b7 = persistent + BT + C7** | **1311–1318 (73.3–73.7)** | **2390–2395 (82.1)** | **4463–4467 (86.3–86.6)** | **no** |
| g_pb7 = g_b7 + PKS | 1251 (77) | 2296 (85.3) | 4307–4315 (89.1–89.5) | **yes — not recommended** |

E2 changes the min-term numerics. rel_l2 vs f64 stays at 2.18e-4, the same as the base. Every row
after E2 is bitwise equal to the E2 row.

**Layout policy:** g_pb7 is recorded only as an observation. KO must not require a weight-layout
change from its users. A packed layout may be used only if the caller already provides it. See
`../../../../../../optimization-strategy/references/weight-layout-policy.md`.

## What each step does

- **E1 (R):** the SB3 buffer index `b % 3` was narrowed to an i8 urem. That urem has no inline
  lowering, so it became `call __vc_builtin_urem_i8`. IGC put a full scoreboard drain
  (`sync.allrd/allwr null`) around every call and ret, which exposed a whole L2 round trip in every
  block. A bit table `(0x24924 >> 2b) & 3` removes the calls and drains. Seen in the box JIT and in
  local AOT ISA. **Grep the ISA for `call` and `sync.all* null` in any kernel with `%` on a small
  index.**
- **v3:** a 64-pair tile, one 32-thread WG per Xe-core, 108 KB SLM.
- **E2:** the min term uses a 2-part split instead of 3, so it needs 1 DPAS per group.
- **msb (R):** moved x staging. The split-barrier wait and the x(b+1) gather go at block top; the
  SLM store, fence and signal go after sp 0's qs loads, before its first DPAS. With this, staging +
  barrier went from −15% to ≈ 0% in the ablation ladder.
- **persistent:** one WG per Xe-core loops over tiles. It claims tiles through an atomic ticket
  shared in SLM, and stages the next tile's first x block during block 7, so there is no full
  barrier between tiles. The 8 epilogue gathers are batched into one.
- **BT:** all scale gathers (sw, d/dmin, both matrices) and the next x fetch are issued first at
  block top, and the rescale is branch-free. Before BT, the `b > 0` / `b + 1 < QB` branches split
  the block top into basic blocks, so three memory waits ran in series. Stall sampling also showed
  IGC reusing each gather's address register right away, which serialized the gathers.
- **C7:** each K block runs as 16 half-steps. The next step's dequant runs while the current
  step's 16 DPAS execute. The next qs loads are issued right after the last dequant, and qs loads
  bypass L1.
- **PKS (layout change):** per (matrix, expert, 16-row group, block), one 256 B record that holds
  sw0..2 and d|dmin, read with 1 block load instead of 6 + 4 gathers. Doing the same repack inside
  the kernel each tile (a workspace in global memory) recovered only half the gain. A per-tile SLM
  copy does not fit: 128 KB per tile.

## Rules and observations

- **Interactions flip sign with the base.** Re-measure each component on the final stack.
  - XF (x fetch before the scale gathers): +3% on BT alone, −6% on non-persistent BT on the
    second box, and harmful on persistent + C7.
  - Start stagger: hurts BT+XF but helps BT+PKS+XF, and hurts g_b7.
  - C7 pays only together with BT and, on the non-persistent kernel, the stagger.
- **Register allocator (R):** part of the persistent and C7 gains comes from IGC picking a
  bank-conflict-aware RA, `GRAPH_COLORING_{FF,RR}_BC_RA` (66–83 conflicts instead of 165). Adding
  a few scalars can fall back to the plain RA (+3.7%). Check the RA type in the dump after every
  change.
- **Same semantics, different code:** writing the interleaved min term as an unrolled loop with a
  constant-folded `if` was 11% slower than straight-line code, with no spill. Re-time after any
  hot-loop edit.
- **Null-destination `lsc_prefetch_2d` takes an SBID on BMG** (`null:0 {$n}`). qs prefetch at
  distance 1–4 cost +0.7 to +4.9%.
- **Threads re-align on their own.** In-kernel timestamps show the 4 threads of an EU start each
  block within ~1.8K cycles of each other. Forced offsets of 3–11K cycles decay within 3–5 tiles.
  Running 2 of 4 threads half a block ahead did not raise XMX/ALU co-activity (0.55 of independent
  in all cases).
- **Do not move per-block work to the tile end with 1 WG per core.** The whole core reaches the
  tile end together, so the work is fully exposed (min term at tile end: +1.5%).
- **Stalls on the v3 base (unitrace):** SBID 26% of EU time. Scale gathers are 39% of SBID samples,
  SLM A + min loads 17.5%, x staging 12%, qs 10%, barrier 0.5%. XMX and ALU were co-active only
  4–6% of the time. Remaining cost on g_b7-class kernels: scale decode chain, min term and SLM A
  loads, ~6% each. DPAS + qs loads alone run at 94%.
- **Measurement (R):** gate_up run alone for long periods drops the clock by ~21% under the power
  cap, so always report % at the measured clock. On a 230 W-capped box, variants that save ALU work
  raise the clock, which biases cycle comparisons. VTune needs `perf_event_paranoid ≤ 1` and
  `ptrace_scope = 0`; without them, unitrace works with `observation_paranoid = 0` alone.

## Tried, no gain (base in brackets; cycles)

- [v1/OPT 26]
  - E3 rescale fold.
  - E4 register prefetch of sw/d/dmin: +0.5%.
  - R2 next-block decode before the barrier: +1.3..3.4%.
  - qs two steps ahead: +5.4%.
  - Named-barrier ring: +8..9%.
  - Full barrier: +8.6%.
  - Byte-parallel decode: ±0.
- [v3]
  - 8+8-row v4: +22..27%.
  - SWE (next sw at block end): +4%; it helps only v1 OPT 27.
  - Register qs prefetch: spills.
- [v3+E2+msb+mbat]
  - Min term at tile end: +1.5%.
  - lsc qs prefetch: +0.7..4.9%.
  - Reused 2D payload: +5%.
  - SLM A double buffer: ±0.
  - Interleaved min term (MIL+LZB): −2.4% alone, but worse once stacked with BT.
  - IGC `-Xfinalizer` knobs (-DPASBundleReduction, -scheduleforDPASMacro, -multiplePipeSched):
    0..+4%. They are also per program, not per kernel.
- [BT]
  - Transposed 2D sw load: +2%.
  - 3-word sw gather: +0.8%.
  - L1 prefetch of scales: +5..6.5%.
  - Carrying next-block scales in registers: +5.5..9.6%.
  - Only half of the PKS record: d/dmin part +2.7%, sw part −2.4%.
- [persistent]
  - Static tile assignment: +10..21%.
  - Branch-free full-tile epilogue: +2.4%.
  - Next tile's qs or scales carried over the epilogue: +8..9%.
