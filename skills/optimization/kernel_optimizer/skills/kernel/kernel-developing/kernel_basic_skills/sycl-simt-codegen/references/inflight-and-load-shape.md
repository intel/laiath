# Bytes in flight before the first wait, and load shape (SYCL SIMT)

Conditions for every number below unless stated: Arc Pro B70 (BMG), 32 WGs, SIMD16, in-kernel
clock (min WG entry → max WG exit, 2799.92 ticks/µs), **read-only 128 MiB eviction** for "cold",
3 alternating A/B pairs. Shapes: routed-MoE UP K2560 × 10 experts × I160 INT4 group128 (4.224 MB
incl. scales); GDN QKV+BA 4120 rows × K2560 (5.44 MB). Source: decode-layer campaign 2026-11,
see `kernel_specific_skills/sycl-persistent-decode-layer/references/attempt-log.md`.

## 1. The lever that worked: issue more weight bytes before the first consume

| version (UP, 1024 thr / 128 GRF) | first-wait window (final ISA) | cold µs | note |
|---|---:|---:|---|
| original: per batch load → wait → unpack → FMA | 256 B/SG (12.5 KiB/WG) | 11.58 | |
| v7: each lane consumes 8 contiguous K; all weight loads of the K512 bank issued, then the activation loads, then unpack/FMA | 512 B/SG (25 KiB/WG) | **9.26** (+25% BW) | static MOV 329→182, instr 807→695 — not only Little's law |

Reproduced in the full layer: cold GDN −2.01 µs, QSA −2.21 µs; same-service E2E −0.126 ms.
The candidate still reaches only ~456 GB/s (85% of 600 GB/s would be 510); a no-compute
read of the same bytes reaches 500–530 GB/s. **No universal "N KiB in flight ⇒ 85%" threshold
was found** — the Little's-law estimate (~20 KiB/Xe-core for 600 GB/s) is a direction, not a
target. Counter-example: an HC DOWN stage already at 516 GB/s (86%) with a 2560 B/SG window got
slower with every wider-bank variant (3/3).

## 2. How to measure the window

- Map each weight `send` in the **selected** zebin (see `igc-scheduling-and-isa-audit.md`) back
  to the weight pointer (struct offset → const reg → vISA pointer). Do not count activation or
  parameter reloads as weight bytes (an early count of 1024 B was activations — voided).
- Stop counting at the first `sync`/`$N.dst` dependency on a weight register **or at the first
  reuse of a pending SBID token** — Xe2 has a finite token pool. A reference kernel's "65 loads /
  4160 B before first explicit wait" was really 32 loads / 2048 B/SG; 40 of 236 windows shrank
  after applying the SBID bound.
- Scalar tail branches make the "first path" ambiguous; drop such points unless the CFG is audited.

## 3. Shapes that did / did not help

| change | result | level |
|---|---|---|
| K512 as 2×256 B instead of 4×128 B | standalone ≈ tie (10.81 vs 11.02 µs); full QSA layer −2.14 µs (kept) | observation |
| K640 bank (256+256+64+64 B) | +4.8 µs cold standalone; cause = 2 extra `d16u32` scale loads/iter (W/X/S ablation: gap vanishes only when scales are nulled) | observation + ablation |
| K640 with aligned d32-pair scale read + half select | 18.97→9.88 µs standalone, bit-identical — but full GDN layer still +1.17 µs | observation |
| whole-K2560 bank (v8) | UP 9.0→12.4 µs, QKV 16.2→46.0 µs | rule (2 shapes) |
| DOWN wide banks (window 160→640/1280 B) | 8.89→10.15/14.96 µs | rule |
| DOWN row-bank 2/4/8 rows | hot −30%, read-only cold ≤ −0.43 µs, dirty cold worse, 512-thr worse | rule |
| `uint32 Vec16` per lane (64 B) | split into 16×64 B scattered loads; 2×Vec8 → 4×256 B | rule (3 kernels) |
| keeping a whole activation row in registers (5 KiB/SG = 80 GRF) | spill 3.9–10.5 KB, up to 40 µs hot | rule |

## 4. Attempts that did not help on the original baseline (re-evaluate on a new baseline)

- **Software L2 prefetch with a lead of 1/2/4/8 rows** (`prefetch` with L2 hint, `.uc.ca`
  verified): DOWN 1024 thr 8.94 → 9.65/11.14/11.60/9.89 µs; hot also regressed — prefetch
  messages compete with demand loads. Earlier "router phase prefetches shared weights": +2.5 µs.
- **Idle sub-groups as L2 feeders**: +3.7 µs (GDN) / −0.2 µs (QSA); compute-SG prefetch of
  the second half: +3.4/+3.0 µs. Time only moved between phases (router 3.7→6.8 µs).
- **Before adding a pipeline, check whether the original already has lookahead**: a DOWN loop
  already did `next = fetch(h+1)` (row1 loads at ISA line 2828, first MAD at 2910); a
  "load the whole tile first" rewrite broke that overlap.

**Scope addendum (2026-11-16)**: this section measures a saturated demand stream. Preloading in the
idle window during AR/handoff can give different results; see `sync-fences-polling.md` §6. The FP8
mono fixed double-buffering, different layouts and cross-phase windows also require re-reading the
actual ISA. Do not turn this section into "SIMT or L2 prefetch never works".

## 5. Rule of thumb for INT4 GEMV in SIMT

Per 16 INT4 weights the SIMT loop still pays 10 HF→F32, 16 magic subtracts, 16 scale MULs,
16 FMAs even after format MOVs are minimized; INT4 NULL-weight cold cost ~2.2 µs/MB vs
0.37–0.48 µs/MB for an FP8 reference kernel. Halving bytes per weight therefore also halves
bytes per load instruction — size the batch in **bytes**, not in elements.
