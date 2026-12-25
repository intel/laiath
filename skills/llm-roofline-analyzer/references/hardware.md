# Hardware reference for the Roofline skills

Mirror of the xpu skills Roofline reference (`intel-sandbox/ecosystem.framework.xpu.skills`, `skills/Roofline/llm-roofline-analyzer-single-card/references/hardware.md`, `main` at `3311560`), shared with the three xpu Roofline skills. Internal-only devices are in `an internal-only file` (`<embargo>` = `embargo/` at the repository root).

## 1. Source of truth: kernel_optimizer HW skills

Every number here is copied from the kernel_optimizer HW skills. When the two disagree, kernel_optimizer wins: update this file and record its commit.

| Device | kernel_optimizer file | Commit read |
|---|---|---|
| Arc Pro B70 (Xe2 BMG-G31, 32 Xe) | `skills/HW/bmg-b70/SKILL.md` | `main`, 2026-12-08 |
| Arc B390 (Xe3 Panther Lake-H, 12 Xe) | `skills/HW/xe3-ptl-12xe-b390/SKILL.md` | `main`, 2026-12-08 |

In this repository the kernel_optimizer HW skills are mirrored under `skills/optimization/kernel_optimizer/` (for example `skills/optimization/kernel_optimizer/skills/HW/bmg-b70/SKILL.md`).

For a device that is not listed, ask the user for the same fields (section 3). Never borrow another device's numbers.

## 2. Which number goes into the roofline

| Field | Use | Do not use |
|---|---|---|
| Memory bandwidth | **measured sustained read** (the kernel_optimizer roofline denominator) | spec peak, unless the report labels it "spec" |
| Compute | **per data type**, at the **locked benchmark clock** | one FP16 number for every precision; the turbo clock |
| Clock under load | the kernel_optimizer power-limit table (sustained prefill, large GEMM) | the lock value, when the file says the lock does not hold under that load |
| Capacity | physical capacity in GiB (Golden Unit Rule) | the decimal label |

- **Raw roofline:** measured BW, plus the per-dtype peak at the locked clock.
- **Calibrated tier (optional):** the per-dtype peak × the clock under load ÷ the locked clock, or the measured kernel efficiency from the HW file. Label which one you used. Report it next to the raw and penalized numbers; never replace them with it.
- **Bandwidth does not scale with the core clock.** It is DRAM-bound.

## 3. Per-device table

Peaks are dense XMX (DPAS) TFLOPS at the locked clock unless marked. "—" means the kernel_optimizer file has no native instruction or rate for this type. A weight in that format is then converted to a format that has one (section 4).

| Field | Arc Pro B70 | Arc B390 (PTL-H 12 Xe) |
|---|---|---|
| Architecture | Xe2 (Battlemage) dGPU, 32 Xe, 256 EU | Xe3 (Panther Lake-H) iGPU, 12 Xe |
| Locked clock (benchmark point) | 2600 MHz (2800 turbo does not hold under DPAS load: 2400–2500) | 2100 MHz (turbo 2500) |
| BF16 / FP16 XMX | **155** (154.9 Windows, 156.4 Linux); paper 183.5 @2800 | **50.4** (measured 51); 60 @2500 |
| INT8 XMX | 2 × FP16 | 2 × FP16 |
| FP8 / FP4 XMX | — | — |
| XVE FP16 | 38.7 (XMX/4); clpeak 40.8 | 12.6 (XMX/4); 15 @2500 |
| Memory | 32 GB GDDR6, 256-bit | UMA LPDDR5x; this repo's SKU1: 28 GB |
| BW spec | 608 GB/s | 135 GB/s (this repo's figure; not in kernel_optimizer) |
| **BW measured read (denominator)** | **587 GB/s** (Linux); 581 (Windows); 600 on an 8×B70 host | **105 GB/s** (104–105) |
| Ridge, BF16 (measured BW) | 155 × 10³ / 587 = **264 FLOP/B** | 50.4 × 10³ / 105 = **480 FLOP/B** |
| L3 / LLC | ~26 MB measured (24 MB IP) | 16 MB |
| Clock under sustained load | 2600 holds (230 W TBP) | PL2 for the first ~32 s: 1650–1690 MHz (~30 TF); then PL1: 1420–1450 MHz (~26 TF) |
| Multi-card (from the same file) | XCCL all-reduce bus BW 20.9–21.4 GB/s (16–64 MiB); P2P copy 22.6 / 28.5 GB/s | — |

Notes:
- **B70 BW changed from 550 to 587 GB/s** to match kernel_optimizer. Older evidence in the xpu Roofline skills was computed at 550 GB/s (for example multi-card §3.3.1, the §4.2 calibration, and the worked examples). To compare with those percentages, scale by 550 / 587 = 0.937.
- **PTL "30 TF measured"** ([`workflow-and-checklist.md`](workflow-and-checklist.md) Step 7, measured anchor) is the PL2 tier. A prefill longer than ~32 s ends in the PL1 tier (~26 TF). Name the tier you used.

## 4. Instruction support → GEMM rate

For every GEMM, pick the MMA format with the rule in [`quantization-precision.md`](quantization-precision.md) §3 (the wider of the two operands). Then look the rate up here:

| MMA format | B70 / B390 (Xe2 / Xe3) |
|---|---|
| BF16 / FP16 | native |
| INT8 | native, 2× FP16 |
| FP8 (E4M3 / E5M2) | none: dequantize to FP16, FP16 rate |
| FP4 (E2M1) | none: dequantize to FP16, FP16 rate |
| MX block scale (E8M0 per 32) | — |
| Mixed W4A8 | — |

A weight format with no native MMA still saves memory bandwidth (fewer bytes per weight). It does not raise the compute ceiling.

## 5. SKU variants

When a device ships in several core / memory configurations:

1. Compute scales with the Xe-core count: `peak(cores) = peak(ref) × cores / ref_cores` at the same clock.
2. Bandwidth comes from that SKU's own sheet. If only the SKU's spec peak is known, derive the denominator as `spec_peak(SKU) × measured_read(ref) / spec_peak(ref)`, and label it **derived, not measured**.
3. Capacity comes from that SKU's sheet. If it is unknown, ask the user.
4. Report the reference SKU first and the other SKUs as extra columns. Never mix one SKU's compute with another SKU's bandwidth unless the user says the memory is the same; then add it as a sensitivity row.

## 6. Adding a device

Copy these fields from the kernel_optimizer HW skill, with its commit:
- locked clock;
- per-dtype XMX peaks and the XVE peak;
- spec and measured read BW;
- capacity;
- L3;
- the instruction table (section 4);
- the clock under sustained load.

If the device is internal only (under `embargo/` in kernel_optimizer), put it in its own `hardware-<device>.md` with the internal-only notice and attribution under `an internal-only file`, never in this file.
