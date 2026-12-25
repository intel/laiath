# Q4_K MoE gate_up: versions and intermediate techniques (reference code)

Copied from LAIATH (`laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_pf_v1.hpp`, main b1733aa67),
Copyright (C) 2026 Intel Corporation, Apache-2.0. These are study copies and are not integrated into LAIATH.
Each file is an **experiment header**: template OPT bits select the techniques below, and many other bits select
ablations or rejected variants. The comment block next to each OPT definition explains every bit. The numbers,
and what each step does, are in `../../references/q4k-gateup-86pct.md`.

`BEST` below = `128 | 4096 | (1<<26) | (1<<29)` (v3 + E2 + msb + mbat). % is of peak at the measured clock
(B70, 2800 MHz lock, 290 W cap). All versions from E2 on are bitwise equal on act / asum / out to the E2 row, except MIL:
it changes the min-term summation order (act rel_l2 2.7e-5, out 1.0e-6 vs E2; the error vs f64 is unchanged).

| technique | file | how to select | m=16384 % (box) |
|---|---|---|---|
| shipped base (OPT 26) | `base_opt26.hpp` | `launch_gate_up_kq_v1<false, false, 26>` | 55.9 |
| E1 `% 3` → bit table (no urem call / drains) | `v3_e2_msb_mbat.hpp` | v1 OPT `26 \| 64` | 57.1 (−2% cycles vs base) |
| v3 64-pair tile + E2 + moved staging (msb) + mbat | `v3_e2_msb_mbat.hpp` | `launch_gate_up_kq_v3<false, false, BEST>` | 72.6 |
| min term interleaved after each sub-block (MIL) + lazy B dequant to free 16 GRF (LZB) | `v3_min_interleave_mil_lzb.hpp` | `launch_gate_up_kq_v3<false, false, BEST, 131072 \| 32768 \| 256>` | 74.5 (alone; worse once stacked on BT) |
| BT block-top reorder (scale gathers + x fetch first, branch-free rescale) | `v3_bt_pks_xf.hpp` | `<…, BEST \| 1, 0>` (local bit numbering, see header) | 74.4 (77.6 on the 230 W box) |
| PKS packed 256 B scale records (**layout change, not recommended**) + XF | `v3_bt_pks_xf.hpp` | OPT2 `4 \| 128` on `BEST \| 1` | 81–83 (230 W box) |
| GSR: PKS records built in-kernel per tile (layout unchanged) | `v3_gsr_inkernel_scale_repack.hpp` | OPT3 `512` on BT | 80.2 (230 W box) |
| non-persistent BT + XF + C7 (16 half-step pipeline) + start stagger | `v3_bt_xf_c7_stagger_nonpersistent.hpp` | AO `E_BT \| E_XF \| E_C7 \| E_DST` = `(1<<22) \| (1<<24) \| (1<<26) \| (1<<25)` on BEST | 80.7 |
| persistent v3p (atomic tile tickets, next-tile x staged in block 7, batched epilogue) | `v3p_persistent_bt_c7.hpp` | `launch_gate_up_kq_v3p<(1<<17) \| (1<<23), 0>`, 32 WGs | 77.0 |
| **g_b7 = persistent + BT + C7 (recommended)** | `v3p_persistent_bt_c7.hpp` | `launch_gate_up_kq_v3p<(1<<17) \| (1<<23), 9>` (GOPT 1 = BT, 8 = C7) | **86.3** |
| g_pb7 = g_b7 + PKS (**layout change, not recommended**) | `v3p_persistent_bt_c7.hpp` | GOPT `13` (1 BT + 4 PKS + 8 C7) | 89.1 |
| in-kernel timestamp build, K-rotated thread classes (phase study) | `v3p_persistent_bt_c7.hpp` | timestamps: DOPT bit `1<<22` (TS) of `launch_gate_up_kq_v3p`; K-rotated: `launch_gate_up_kq_v3k` (comment block above it) | (study only) |

Notes:
- **qh plane pointer.** Q4_K does not use `qh`. PKS rows expect the packed 256 B scale records there, and GSR
  expects a per-matrix workspace there (16 MB + 32 KB per matrix). See the comment next to each bit.
- **Codegen trap.** The MIL step written as an unrolled `for` loop with a constant-folded `if` was 11% slower than
  the straight-line form in `v3_min_interleave_mil_lzb.hpp`, with the same semantics and no spill.
- **Check every edit with the ISA gate.** Run
  `../../../../kernel_basic_skills/hw-profile-and-asm-analysis/assets/stall-and-isa-tools/gate.py`. It
  requires 256 GRF, no spill, 0 call and 0 null drain, and reports the RA type and bank-conflict count. Part of
  the gain depends on IGC choosing a bank-conflict-aware RA.
- Weight-layout policy: `../../../../../../optimization-strategy/references/weight-layout-policy.md`.
