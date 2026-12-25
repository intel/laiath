# Attempt log — persistent decode layer (B70, TP4, INT4, M=1), 2026-11-04 … 2026-11-08

Cold = read-only or dirty 128 MiB eviction as recorded; µs deltas are full-layer cold A/B
(GDN / QSA) unless marked standalone. E2E = same-service TPOT delta.

**Scope correction (2026-11-16)**: this table is only measurements on these bases. Do not generalize the failures of pipeline, M1 DPAS,
packing, or the trailing grid to all mono. New FP8 lessons and counter-examples are in the
[session 4/6 revision table](mono-evidence-and-corrections.md); untimed candidates are not listed as performance failures.

## Adopted (chronological)

| idea | result |
|---|---|
| router/shared overlap with topk | −0.127 ms E2E |
| QSA canonical one-shot AR with explicit LSC UC loads | −0.115 ms E2E |
| GDN two-hop AR specialization | −0.155 ms E2E |
| routed UP: issue K512 weight bank (512 B/SG) before consuming (v7) | −2.0 / −2.2 µs; −0.122 ms installed |
| QSA routed UP bank as 2×256 B instead of 4×128 B | QSA −2.14 µs; −0.034 ms |
| QSA QKV K1024 joint bank | −0.015 ms (same-period) |
| QSA front template early-exit + live attention-partition packing | QSA −10.2…−10.5 µs; −61.9 µs/step switch delta |

## Rejected

| idea | base | result | why |
|---|---|---|---|
| two-batch "load next / compute current" pipeline (O7, 11 variants incl. FENCE_SW, deferred scale convert, distributed scale, QKV two-batch) | per-batch load→compute | −0.8 … +4.0 µs, never stable | IGC waits/MOVs the future bank before current MADs |
| raw-dword banks kept until use | same | −0.31 / −3.96 µs | back-edge MOV waits future bank (fails hard gate) |
| fully straight-line double bank | same | −2.53 / −3.91 µs | QSA first bank immediately `sync.nop` (fails hard gate) |
| compute SGs prefetch second half | same | +3.39 / +3.05 µs | prefetch competes with demand loads |
| 14 idle SGs as L2 feeders | same | +3.73 / −0.24 µs | time only moved between phases |
| router phase prefetches shared weights | same | +2.48 / +0.50 µs | same |
| SLM activation publish / pre-permute | global activations | +4.1 / +3.5, +5.2 / +1.7 µs | extra scalar SLM reads |
| DPAS for M=1 | FMA | +17.7 / +5.5 µs | wrong regime |
| GDN 1024/128 → 512/256 (2 mappings) | 1024/128 | +12.1, +22.9 µs | waves doubled, instr +10%, spill |
| deferred RMS (x² in DOWN pass, rs after barrier) | norm phase + barrier | +36.3 / +26.0 µs | 64.8× feedback/RNE work, spill |
| 4 repairs of the deferred RMS | same | ≥ +5.6 µs | work amplification remains |
| SG-local redundant norm | barrier | +105 / +28.7 µs | redundant compute |
| reference 64-bit WG-row mailbox AR at TP4 | two-hop 15.2 µs | 64.3 µs | fan-out law |
| delete MLP-AR terminal grid | grid | +0.70 / +0.47 µs | no gain |
| carry next-phase (DOWN) weights in registers during UP | load at use | +17.8 µs | future MOV'd early, private 512→13312 B |
| INT4 load-time re-layout (pre-biased XOR8, dword order) | original layout | hot −23%, cold −0.99 / +0.52 µs | cold is MLP-bound |
| row-split replicated FP16 projection + in-kernel AllGather | replicated | AG 10.36 µs/call | 96 calls ≈ 1.0 ms > 0.8 ms saved |
| reference AR loop | two-hop | +0.848 ms E2E | private frames, integration |
| GDN one-shot AR | two-hop | +0.179 ms E2E | |
| K640 UP bank | K512 | +4.8 µs standalone | d16u32 scale loads |
| K640 with d32-pair scale read | K512 | standalone −2 µs, layer +1.17 µs | full-kernel rescheduling |
| whole-K2560 bank (v8) | v7 | UP +3.4, QKV +29.8 µs standalone | non-monotonic batch size |
| scale+weight co-issue (3 read styles, 4 layer candidates) | separate scale loads | +0.16 … +1.69 µs | standalone wins did not transfer |
| DOWN L2 prefetch lead 1/2/4/8 rows | native next-row lookahead | +0.7 … +2.7 µs | competes; native already overlaps |
| DOWN row-banks / wide banks; router wide reads; HC Cols2/3/4 (18 SOs) | originals | all ≥ 0 in full layer; HC +6.7…+8.0 µs | window shrank / time moved to norm/UP |
| attention: prefetch all 9 K/V, two-pass softmax, wide score reads | original | +8.6…+10.4, +3.6…+4.6, +0.7…+1.25 µs | |
| interlayer entry epoch, 4 variants | WG read + SLM broadcast | best −0.026 µs | not where the gap is |
| QSA HC cross-wait prefetch | original | +1.12 µs | |
| FP16 pair-packed AR (48 full SGs) | two-hop | standalone 15.45→9.09 µs; layer cold 214→519 µs | 2.4× bytes on the wire; 40-SG version DEVICE_LOST |

## Side finding (correctness)

The first nondeterministic op in this model's prefill was a oneDNN GPU GEMM (`aten.linear`,
X[512,10240]·W[336,10240], `jit:gemm:any`, oneDNN 3.12.3): 32 runs with frozen inputs → 31 distinct
output hashes (max L∞ 0.03125); with the primitive attribute `deterministic` → 1. Always isolate
library GEMMs before blaming a custom kernel for run-to-run differences.
