---
name: prefetch-distance-sweep
description: >
  oneDNN-derived pattern (prefetch distances `@48`/`@56` in the XeHPC-family
  bf16 GEMM kernel that measured 73% roofline on PTL): explicit
  `lsc_prefetch_2d` issued N K-blocks ahead of consumption, with the distance
  swept as a tuning knob. Load this skill when adding or tuning prefetch to a
  GEMM K-loop on PTL/Xe3 — the campaign's PF-SWEEP axis was never tried.
---

# Prefetch Distance Sweep (oneDNN `+M64,64@8` / `@48` `@56`)

## Meaning in oneDNN (source evidence)

The prefetch segment of the strategy (`strategy_parser.cpp:164-181`): `+<access><ka_prefetch>@<dist>`
- `+` = prefetch on; `M`/`m` = Block2D access type; `64` = ka_prefetch (each prefetch
  covers 64 K elements); **`@48` = prefetch distance 48 (issued 48 K-steps ahead)**.

## How oneDNN uses it (PTL measured baseline)

The XeHPC-family bf16 kernel that 3.11.2 picks on PTL:
`at16+m64@48 am32+m32@56 ...`. **A prefetch distance 48, B prefetch distance 56** (B is slightly deeper,
because B is the main traffic). The Xe2-family INT4 kernel uses `@8` (shallow distance, u4 traffic is small).

## Our current state

- **PF-SWEEP is an axis never tried in the whole 25-node campaign** (recorded in the main skill's
  observation points table).
- node 20 only changed the b-gather width (K=64) and did not sweep the distance. k_slice 128/256 is the SLM
  slice granularity, not a prefetch distance.
- Old BMG evidence: any prefetch distance ≥1 lost 8–24% (compute-bound, XVE pressure).
  **Not verified on PTL**, and oneDNN shows on PTL that 48/56 helps.

## ESIMD implementation suggestions

1. In the K-loop, use `lsc_prefetch_2d<T,BW,BH,N,L1H,L2H>(ptr, surfW, surfH,
   surfPitch, x, y)` (the main skill's 6-argument form, no payload) to prefetch the next / next-but-one
   K-block.
2. **Make the distance a template parameter**: `PF_DIST ∈ {0, 8, 16, 32, 48, 56, 64}`, swept in one build
   (the golden ULT macro-grid mechanism can be used directly).
3. Sweep the A and B distances separately (oneDNN evidence: B is 8 deeper than A).

## Expected gain and risk

- Gain: LSU latency fully hidden (the latency of the K-loop dependency chain load→DPAS can be covered by
  prefetch). oneDNN's measured 48/56 is a credible starting point.
- Risk: more XVE pressure (one instruction per prefetch) → clock throttling (BMG evidence). A distance that is too deep
  wastes L2 capacity. If every distance loses on PTL, close this axis and record it (consistent with BMG).

## Validation method

ULT grid sweep (many macro sets in one build), 200 iters per set, take the mean; compare against PF_DIST=0.
Correctness: prefetch does not change semantics, the rel_rms threshold is unchanged. If VTune shows less LSU idle
but a lower clock, that is the XVE-pressure signal.
