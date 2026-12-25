# Kernel Specific Skills — Notes for design_agent / impl_agent

Extracted from `SKILL.md` for `kernel-specific-skills` (full text, unchanged).

## Note for design_agent / impl_agent: common capabilities live elsewhere too

Each skill below is an operator-family recipe, but its `assets/`/`templates/`
code and several of its pattern sections instantiate **common, operator-agnostic
capabilities** (merge-select branchless elementwise ops, SLM-as-LUT, strided
`select<N,stride>` widening, hoisted rare branches, dispatch ladders, scalar-
gather avoidance). Those are consolidated — with pointers back to the worked
examples here — in
`kernel_basic_skills/esimd-codegen-hygiene/SKILL.md` ("Common capabilities
extracted from kernel-specific skills" + "template/asset code corpus"). Read
that consolidation before deep-diving a specific skill: it tells you which
idiom to look for where, and the corpus itself is a legitimate style
reference even for skills whose operator has nothing to do with the kernel
you're working on.

## Note for design_agent / impl_agent: skills are cross-platform; measured numbers are per-platform

The SDP/GEMM/GEMV/linear-attention skills below are **cross-platform**
(Xe2/Xe3): their patterns, tiling, DPAS operand contracts, and methodology
apply to both generations (the ISA-level constants — GRF/thread, max WG
threads with doubleGRF, DPAS SD=8/RC=8 — are identical across Xe2 (LNL/BMG)
and Xe3 (PTL), and production validates the same binaries against both). The one
remaining arch-prefixed skill, `xe3-esimd-kernels`, is genuinely
PTL-platform-specific (wave-count/occupancy guidance that differs from Xe2).

What *does* differ between generations, and must be re-derived per target,
is core count and memory bandwidth (Xe2 BMG: ~32 XeCores, ~581 GB/s
dedicated VRAM; Xe3 PTL: ~12 XeCores, ~104-105 GB/s shared LPDDR5x — a
~5x gap) — this changes occupancy/wave-count strategy, roofline
ridge-point/BW-bound thresholds, tile-walk-order assumptions (e.g. whether
all WGs of a tiling scheme can run concurrently), and prefetch-depth sweet
spots. Per-platform measured numbers come from the resolved
`skills/HW/<platform>/SKILL.md`, never from a skill's worked example.

**Practical rule**: read the skill for the *pattern* (dispatch shape, SLM
role, reduction-splitting strategy, branchless loop restructuring, etc.),
and treat any *numeric constant* tied to occupancy, tile size, or a
BW/latency threshold — including the "Platform-observed evidence" sections
at the bottom of several skills — as a starting point to re-sweep on the
actual target, not a value to copy verbatim.
