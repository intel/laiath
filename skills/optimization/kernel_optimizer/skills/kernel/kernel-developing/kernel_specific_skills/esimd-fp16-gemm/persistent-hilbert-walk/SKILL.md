---
name: persistent-hilbert-walk
description: >
  oneDNN-derived pattern (tokens `pt` + `hi` from the XeHPC-family bf16 GEMM
  kernel that measured 73% roofline on PTL): persistent workgroups that
  fetch tiles via a global atomic counter and walk the M/N tile grid in
  Hilbert-like order. Load this skill when a GEMM kernel is limited by L2
  reuse of weights (each weight tile re-read per N-tile), or when WG
  launch/teardown overhead is visible, or when sweep-testing walk orders on
  PTL/Xe3.
---

# Persistent Kernel + Hilbert-like Tile Walk (oneDNN `pt` + `hi`)

## Meaning in oneDNN (source evidence)

- `pt` → `strategy.persistent = true` (`strategy_parser.cpp:457`): WGs stay resident and
  pick up tile tasks through a global atomic counter, instead of one WG per tile.
- `hi` → `strategy.cWalkOrder = WalkOrder::Hilbertlike` (`strategy_parser.cpp:451`):
  C-matrix tiles are traversed along a Hilbert-like curve (`bo`=Boustrophedon back-and-forth is the next-lower alternative).

## How oneDNN uses it (PTL measured baseline)

The XeHPC-family bf16 kernel that 3.11.2 picks on PTL (19.55 ms / 73% roofline) **turns on both
`pt` and `hi`**: `... wg 4x8 xaf st vav hi pt sr br sb64 bk0 sm sn grf256 sys kv afb`.
The Xe2-family INT4 kernel also turns on `pt` (`... wg 4x2 sys af st k128 grf256 sm sn vav di sr bf cc
hi pt sb128 np ...`). persistent + Hilbert is oneDNN's default combination for GEMM on the Xe family.

## Our current state

- node 23 (SLM WS (32,64) doubleGRF, 26.93 ms): **not persistent**, each WG
  computes one fixed tile. Walk order has not been swept systematically (the esimd-fp16-gemm main skill records
  old evidence that walk order did not help on BMG; not verified on PTL).
- The 44.5 MB Q4K weights are re-read once per N-tile (about 20 times). **The L2 reuse window depends on
  the tile traversal order in the N direction.** This is the biggest opportunity for this pattern on Q4K.

## ESIMD implementation suggestions

1. **Persistent skeleton**: launch exactly 12×k WGs (12 XE cores). Each WG loops on
   `atomic_fetch_add` (lsc atomic global counter) to take the next (m,n) tile task,
   and exits when the counter goes out of range.
2. **Hilbert walk**: map the tile index with `z_deinterleave_even/odd` bit operations (the main
   skill already has the code). Validate both M-first and N-first.
3. Turn on `pt` alone first (grid-stride simple order), then add `hi`, to attribute the gains separately.

## Expected gain and risk

- Gain: higher weight L2 hit rate (adjacent N neighbors of the same tile share weight blocks). WG start/stop
  overhead is amortized. oneDNN turning on both tokens together shows they are orthogonal and stack.
- Risk: atomic pickup latency (~tens of ns once per tile; negligible share when there are 5000+ tiles).
  If the persistent WG count > hardware slots, they get scheduled in a second wave. Always keep it ≤ 12×occupancy.

## Validation method

In the ULT, compare three configs: grid-stride (current) / +pt / +pt+hi, 200 iters each. Also use
VTune/GTpin to look at L2 hit rate and WG residency time. Correctness: the output is independent per tile (order
does not affect results), the rel_rms threshold is unchanged.
