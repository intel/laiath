---
name: stall-after-load
description: >
  oneDNN-derived pattern (token `st` = stallAfterLoad in the XeHPC-family bf16
  GEMM kernel that measured 73% roofline on PTL): insert an explicit stall
  after memory loads so the scheduler can overlap the load latency with
  independent DPAS work instead of serializing the dependency chain. Load
  this skill when a GEMM K-loop shows load-to-use stalls in profiling, or
  when trying instruction-scheduling tweaks on Xe3.
---

# Stall After Load (oneDNN `st`)

## Meaning in oneDNN (source evidence)

- `st` → `strategy.stallAfterLoad = true` (`strategy_parser.cpp:347`):
  insert an explicit stall (`nop`/`sync`) after the load instruction. This **actively gives the hardware scheduler a
  pause point**, so later independent DPAS instructions issue early, instead of the dependency chain on the load result
  blocking the whole pipeline.

## How oneDNN uses it (PTL measured baseline)

Both selected kernels, bf16 and INT4, **have `st` on** (`... xaf st vav hi pt ...`).
Note that it works together with `di` (delayABInc, present in INT4): address increments are also delayed, which shrinks the
dependency surface of XVE instructions.

## Our current state

- node 23: load→DPAS latency is hidden naturally by double buffering. There is **no explicit stall or scheduling
  hint**. icpx's instruction scheduler orders ESIMD's mixed send/DPAS stream conservatively.
- If VTune shows LSU idle / DPAS waiting (pipeline drain), that is the target scenario of this
  pattern.

## ESIMD implementation suggestions

1. After the b-tile load (or SLM block load), insert an explicit `nop` / dependency-free instruction,
   and check whether the DPAS issue time moves earlier.
2. Prefer **hardware-level** methods: right after `lsc_load_2d`, issue the prefetch for the next K-block
   (together with the prefetch-distance-sweep sub-skill). A stall is the last resort.
3. If icpx supports scheduling-related `-Xs` options or inline asm `{sched group}` syntax,
   prefer the syntax over hand-written nop.

## Expected gain and risk

- Gain: DPAS utilization up by a few percentage points (oneDNN evidence: on for both precisions). Implementation cost
  is very low (one instruction).
- Risk: an explicit stall can also reduce overlap (if hardware scheduling is already good). The PTL EU
  scheduler behavior must be measured. **If the gain is negative, turn it off and record it.**

## Validation method

Single-variable experiment: node 23 source ± the stall instruction, 200 iters each. Use VTune to look at the DPAS
issue rate and LSU idle. Correctness is not affected. This axis has lower priority than
persistent/walk/prefetch. Do those three first; treat st as a side experiment.
