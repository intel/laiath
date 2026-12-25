---
name: iq2-xxs-gemv
description: >
  GGUF IQ2_XXS (2.0625 bpw codebook "i-quant") GEMV / small-M GEMM (M=1, 8, 16) on Intel
  Xe2 BMG (measured on B70), in BOTH ESIMD and sycl-tla, reaching 76/68/61% (ESIMD) and
  75.5/68/61% (sycl-tla) of DRAM roofline at N=K=4096. Use for any IQ2_XXS / IQ2_XS /
  iq-family codebook-lookup quant (grid table + sign index + parity), for "DPAS even at
  M=1" designs (weights as the DPAS B operand, lanes = output rows), for SLM-table lookup
  throughput questions, or when a sycl-tla port of an ESIMD kernel is slower and you need
  the parity playbook. Sub-skill of gemv-gguf-quant.
---

# IQ2_XXS GEMV / small-M GEMM (ESIMD + sycl-tla)

`y[M][N] = x[M][K] (fp16) · W[N][K]ᵀ`, W in GGUF **IQ2_XXS**. Unlike Q4_K..Q8_0 (parent
skill), the cost is not bit-unpacking but a **codebook lookup** (256-entry grid of 8 values
∈ {8,25,43}) plus 7-bit sign index with an implicit parity sign — per 32 weights only 8 B.

## Results (B70, 2600 MHz lock, N=K=4096, cold weights, % of 587.4 GB/s)

| kernel | M=1 | M=8 | M=16 |
|---|---|---|---|
| ESIMD (`assets/esimd_iq2_v4.cpp`) | 9.69 µs 76.3% | 11.15 µs 68.1% | 12.81 µs 61.0% |
| sycl-tla (`assets/sycltla_iq2_v1.cpp`) | 9.79 µs 75.5% | 11.15 µs 68.1% | 12.81 µs 61.0% |

Practical ceiling at this size (pure read of the same 4.33 MB): 8.75 µs = 84.5%.
Naive XVE fp32 baseline was 59 µs (12.5%). Build/run: `assets/reproduce.sh` (flags per binary).

## Read in this order (each level expands the previous one)

1. **This file** — the design in 8 lines and the rules that matter most.
2. [`references/design.md`](references/design.md) — the shared algorithm (format, DPAS
   mapping, SLM grid gather = VNNI, ALU signs, persistent row blocks, reductions, harness).
3. Implementation-specific lessons — read the one you are writing:
   - [`references/esimd.md`](references/esimd.md) — ESIMD knobs, final configs, ESIMD traps.
   - [`references/sycl-tla.md`](references/sycl-tla.md) — CuTe atoms, inline-vISA pieces,
     IGC/SYCL traps, and the **parity playbook** (how sycl-tla was brought from
     71/65.6% to 75.5/68.1%).
4. [`references/attempt-log.md`](references/attempt-log.md) — every attempt, good and bad,
   with numbers (check here before re-trying an idea).
5. Method (general, not IQ2-specific): how the bottlenecks were found from ISA dumps,
   SWSB slack, `%tsc` timestamps and ablations —
   `kernel_basic_skills/hw-profile-and-asm-analysis/references/isa-slack-tsc-ablation.md`.
   Measured HW numbers used here (SLM gather rate, DPAS latency, SLM size, ...):
   `skills/HW/bmg-b70/SKILL.md` → "Micro-architecture measurements".

## The design in 8 lines

1. **DPAS even at M=1**: dequantized weights are the DPAS **B** operand (16 lanes = 16
   output rows), x is **A** (RepeatCount = M; M=16 → 2 tiles). XVE does only integer work.
2. One **transposed 2D block load** = 16 rows × 8 dwords = 4 groups (lo, hi) with lane = row.
3. **fp16 grid table in SLM** (4 KB); one VS=4 gather returns `[kp][row]` (SoA) — already
   the VNNI B rows, no byte→half conversion.
4. **Signs on the ALU**: `S = s7 | s7<<15`; dword kp `^= (S<<(15-2kp)) & 0x80008000`;
   parity sign = `cbit(s7) << 31`. Group scale applied **after** the DPAS (1 FMA/row/m).
5. **Persistent** WG = KT threads along K × RB blocks of 16 rows; 2-slot register ring.
6. **LATE1**: block 1 requested only after block 0 arrived (start-up DRAM burst was the
   biggest M>1 loss).
7. K reduction: keep all partials + one final reduction (M=1; ESIMD M=8) or split-barrier
   per-block reduction deferred by one block (M=16; sycl-tla M=8 with rotating reducers).
8. d repacked `[N/16][K/256][16]` (same bytes) so a block's 16 scales are one 32 B load.

## Rules that cost the most time to learn

- **Lock the clock before any probe or A/B** (`tools/lock_freq.sh 2600`): unlocked, the SLM
  gather probe read 3.6 lanes/clk/core instead of 7.5 and sent the design the wrong way.
- **`#if X == ...` on a C++ `constexpr` silently evaluates to 0** — use macros (hit twice).
- **sycl-tla codegen is chaotic** here: one knob moves ±0.3 µs through scheduling alone.
  Use small knob grids (`assets/tools/grid_m1_example.sh`), not single A/B steps.
- **Diff against the ESIMD twin with ablations** (loads-only / no-dequant / no-DPAS /
  no-reduction) and an **L2-resident run** (`COPIES=1`): they localize the gap to one phase.
- **Earlier / deeper prefetch is not free**: refill-before-compute, NRING=3, deeper L2
  prefetch all lost at M=1 — DRAM request timing matters more than outstanding count.

## Assets

| file | what |
|---|---|
| `assets/esimd_iq2_v4.cpp` | final ESIMD kernel (all knobs as macros; header comment = design) |
| `assets/sycltla_iq2_v1.cpp` | final sycl-tla kernel (SYCL SPMD + CuTe atoms + inline vISA pieces) |
| `assets/iq2_common.hpp` | format, fp64 reference (llama.cpp `dequantize_row_iq2_xxs`), rotation, timing, check, `tsc_report()` |
| `assets/iq2_tables.h` | `iq2xxs_grid` (from llama.cpp `ggml-common.h`, MIT) |
| `assets/build.sh`, `run.sh`, `reproduce.sh` | AOT bmg build (sycl-tla path via `$SYCLTLA`), runner, all 6 final configs |
| `assets/probes/` | `lut_probe` (lookup throughput variants), `alu_probe`, `dpas_probe` (latency/throughput), `tsc_probe` (`%tsc` in SYCL + ESIMD inline asm) |
| `assets/tools/` | `isa_stats.py` (opcode histogram, issue cycles, code size), `isa_slack.py` (SWSB producer→wait slack), `send_order.sh` (send/DPAS order), `grid_m1_example.sh` |
