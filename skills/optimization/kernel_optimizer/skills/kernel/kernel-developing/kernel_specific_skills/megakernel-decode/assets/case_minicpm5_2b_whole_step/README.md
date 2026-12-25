# Whole-step decode megakernel, MiniCPM5-2B Q4_K_M, 1 × B70 (assets)

Analysis, numbers and attempt log: [`../../references/case-minicpm5-2b-whole-step-b70.md`](../../references/case-minicpm5-2b-whole-step-b70.md).

| file | what |
|---|---|
| `mega_simt.hpp` | the kernel (plain SYCL SIMT, 32 WG × 512, GRF 256): 42 layers + final norm + lm_head + argmax in one launch. Every `MEGA_*` knob defaults to the shipped M7 configuration; the others are the off-by-default experiments named in the attempt log |
| `proto.cpp` | standalone prototype: random Q4_K / Q6_K SoA weights of the real shapes, synthetic paged bf16 KV, CPU reference of the first layers and the lm_head argmax, then the device time of the whole step and per-stage cumulative stops |
| `laiath_entry.cpp` | how the LAIATH engine calls it (layer descriptors, pinned token readback, embedding H2D in the same call). Not built here: it needs the engine's queue and weight layout |
| `build.sh` | builds `out/proto` with `-DMEGA_SIMT`; extra flags go to icpx (`-DMEGA_TS` = in-kernel stage timestamps, or any knob) |
| `run.sh` | `run.sh [pos] [nl_check] [iters]`; `ZE_AFFINITY_MASK` picks the card (use an idle one) |
| `reproduce.sh` | rebuilds the shipped configuration and runs pos 3600 (4k) and 7800 (8k) |
| `tools/spill.sh` | build with the IGC shader dump and print the real `.spill size`, GRF mode and instruction count per kernel (the dump stays under `out/igc_dump/`) |

Reproduced 2026-12-07 (oneAPI 2026.1, B70, clock not locked, idle card): spill 0, 16518 instructions,
GRF 256; correctness PASS at both positions; 42 layers + lm_head **4.20 ms (pos 3600) / 4.79 ms
(pos 7800)** per token, device only. The M7 numbers in the case file are 4.29 / 4.78 ms (mean of 5
interleaved rounds).

Source: written for the LAIATH engine (Intel), 2026-12-06/07; same license as this repository.
Changes when copied here: the header comment lines of `mega_simt.hpp`, `proto.cpp` and
`laiath_entry.cpp` (line count kept), the include name in `laiath_entry.cpp`, and the dump directory of
`tools/spill.sh` (no system temp dir). The engine copy is the same kernel without the experiment
knobs `MEGA_FLAGBAR`, `MEGA_CPI`, `MEGA_EPI*`.
