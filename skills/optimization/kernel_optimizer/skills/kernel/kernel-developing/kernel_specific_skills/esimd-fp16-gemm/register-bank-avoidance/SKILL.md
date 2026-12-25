---
name: register-bank-avoidance
description: >
  oneDNN-derived pattern (token `vav` = VAvoid register scheme in the
  XeHPC-family bf16 GEMM kernel that measured 73% roofline on PTL): GRF bank
  conflict avoidance for DPAS operands, accumulators and address registers.
  Load this skill when a GEMM kernel's DPAS issue rate is below expected, when
  profiling shows GRF bank stalls, or when adding a large accumulator tile
  (2048+ acc cells) on Xe2/Xe3.
---

# Register Bank Conflict Avoidance (oneDNN `vav`)

## Meaning in oneDNN (source evidence)

- `vav` → `strategy.registerScheme = GEMMStrategy::VAvoid` (`strategy_parser.cpp:282`).
  The register allocator **staggers banks** between the two DPAS operands, the C accumulator, and the address registers.
  This avoids multiple accesses to the same GRF bank in one cycle (each GRF bank can serve only one read/write per cycle).

## How oneDNN uses it (PTL measured baseline)

On PTL, 3.11.2 picks **both the bf16 and the INT4 kernel with `vav` on**:
`... wg 4x8 xaf st vav hi pt ...` (bf16) and `... wg 4x2 sys af st k128 grf256
sm sn vav di sr bf cc hi pt ...` (INT4). With a large accumulator tile this is oneDNN's
default configuration, not an option.

## Our current state

- node 23: 2048 acc cells (32×64) + a/b tile + address registers. The GRF allocation has had no
  bank-conflict analysis. icpx's register allocator does not guarantee bank staggering for DPAS.
- Symptom signals: DPAS issue rate below ~1/cycle; in the asm, many nop
  or mov instructions inserted between consecutive dpas just to satisfy bank constraints.

## ESIMD implementation suggestions

1. **Diagnose first**: dump the compiled asm (the golden ULT asm collection flow). For each
   `dpas`, record the operand GRF numbers (r0-r255). Check whether same-cycle accesses fall in the same bank
   (bank = reg & 0xF; in double-GRF mode bank = (reg>>1) & 0xF).
2. **Manual staggering**: when the accumulator array is blocked by (m,n), offset adjacent blocks by half a GRF granule
   (e.g. +16 regs offset in the n direction). Allocate the a/b tile and the accumulator in different bank halves.
3. If icpx has a flag like `-Xs "-options -GRFBankConflict..."`, try the flag first, then hand-written allocation.

## Expected gain and risk

- Gain: higher DPAS dual-issue / per-cycle rate (bank pressure of VNNI 8-channel DPAS is a
  known bottleneck on the Xe family). oneDNN turns it on for both precisions = the gain is most likely positive.
- Risk: the GRF layout fragments after staggering → spill. Large change surface (the whole accumulator indexing scheme).

## Validation method

asm-level bank-conflict count (the diagnose step) + before/after DPAS issue rate (VTune
GPU instruction statistics). Correctness: register reordering does not change results. First validate in small steps on node 23's
(32,64) layout (stagger only the a/b tile), then do the full change.
