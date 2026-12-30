---
name: roofline
description: >
  Points to the deterministic, script-driven roofline calculation used by
  director_agent. Use whenever a role needs a kernel's arithmetic
  intensity, ridge point, or roofline estimate against this platform's HW
  numbers -- computed once (by director_agent) and read from the trace
  directory's roofline.json everywhere else, never recomputed downstream.
---

# Roofline Calculation

The actual formulas live in `workflow/tools/roofline_calc.py`, not duplicated
here as prose -- this file only describes the contract, so the script and
this doc can never drift apart.

## Contract

```
python workflow/tools/roofline_calc.py <input_contract.json> <hw_numbers.json>
```

- `<input_contract.json>`: an Input Contract's `meta`
  (`workflow/contracts/input_contract.schema.json`) -- specifically its
  `kernel`, `precision`, and `io_buffers` fields.
- `<hw_numbers.json>`: this platform's measured peaks, e.g. for the current
  B70 box (locked 2600 MHz):
  ```json
  {
    "xve_tflops": 38.7,
    "xmx_tflops": 154.9,
    "bw_gbps": 581.0,
    "precision_scale": { "fp32": 0.5, "int8": 2.0 }
  }
  ```
  Optional `"xmx_scale": {"fp8": 2, "fp4": 4, "int8": 1}` gives the XMX rate
  of non-fp16 types relative to fp16 on platforms with native low-precision
  DPAS; without it those types fall back to the XVE-scaled peak.
  Sourced from the resolved `skills/HW/<platform>/SKILL.md`'s locked-clock
  numbers (`skills/HW/xe3-ptl-12xe-b390/SKILL.md` @2100 MHz when the
  contract declares `Xe3-PTL 12XE`; `skills/HW/bmg-b70/SKILL.md` @2600 MHz
  when it declares `Xe2-BMG B70`; `skills/HW/bmg-b60/SKILL.md` @2400 MHz for
  `Xe2-BMG B60`; `skills/HW/bmg-b65/SKILL.md` @2000 MHz for `Xe2-BMG B65`), with
  `bw_gbps` replaced by whatever `tools/bw_probe/bw_probe.exe` actually measured on
  this run (bandwidth is clock-independent, not looked up from the HW
  skill).
- Output (stdout, one JSON object): `{ai, ridge_point, roofline_ms,
  compute_ms, compute_ms_xmx, compute_ms_xve, memory_ms, bound,
  kernel_roofline_roi, inputs_used}`.

## Who computes it, who reads it

**`director_agent` runs this script exactly once per workflow run** (as
part of its HW-check pipeline) and writes the result to
`<TRACE_DIR>/roofline.json`. Every other role that needs a roofline number
reads that file directly:

- `benchmark_agent` — to reject a reproduced baseline that already beats
  the roofline;
- `verify_agent` — to compute each node's own `roofline_pct` and derive its
  `kernel_roofline_roi.tier`;
- `design_agent` — `bound` + `roofline_ms` + the best node's
  `roofline_pct`/`tier` (via the driver's `roi_guard`), for base-node
  selection strategy only (see "The ROI object and the dead-on-best guard"
  below);
- `impl_agent` — `bound` + `roofline_ms` only (never the ROI
  classification), to orient the implementation toward the right lever
  class.

No role other than `director_agent` re-invokes `roofline_calc.py` or
recomputes these numbers by hand -- one source of truth per run, computed
deterministically.

## The ROI object and the dead-on-best guard -- who may use what

`kernel_roofline_roi: {category, low_min_pct, mid_min_pct}` classifies how much
realistic optimization headroom this specific kernel/run has left. Named
`kernel_roofline_roi` (not just `roi`) to keep it distinct from the unrelated,
per-run `search_phase` concept (`early`/`mid`/`late`) `design_agent`
self-reports on every `design_result` -- this field is a static fact about the
kernel's own roofline headroom, not about how far into its budget the run
currently is. Note `tier` (derived on each node by `verify_agent`, see
`verify_result.schema.json`) encodes ROI *potential*, not achievement: `"low"`
means the node is already near the roofline ceiling (little further ROI
available); `"high"` means lots of realistic headroom remains. `report.html`
(`workflow/tools/generate_report.py`) renders it for a human.

**`design_agent` MAY read the roofline and the per-node
`roofline_pct`/`kernel_roofline_roi` fields -- but only for base-node
selection strategy, never to reduce effort.** The driver hands it the current
best node's `tier` every attempt as `roi_guard.best_tier`, and the tiered
selection strategy (`high` = keep attacking best; `mid` = may revisit macro
forks; `low` = diversify via the ledger) is documented in
`workflow/roles/design_agent.md` and `structural-direction-management/SKILL.md`.
The "full effort" rule is unchanged and unconditional: roofline data steers
*where* attempts are spent, never *how hard* each attempt is. The dead-on-best
hard guard is a driver-enforced **cap, not a floor**: base_node_id must NOT
be the best node once 3 CONSECUTIVE attempts have been built on it (the
streak breaks on departure and resets on return, so the best node can be
re-attacked for up to 3 fresh attempts again) -- below the cap, sticking with
the best node is design_agent's preference (ROI `high` leans that way), never
a mandate. This prevents the stagnation failure mode of endlessly
re-attacking the same best node -- see `workflow/roles/design_agent.md`'s
"Roofline access + the dead-on-best hard guard" section. Separately, `tier`
also drives a deterministic, driver-side proportional cap on ledger follow-up
budget for regressed `macro`-direction nodes (the driver's `anchorTier` uses
the same best-node tier the guard keys on -- one source, two consumers) --
see `docs/design-loop-tree-search.md`.

**`impl_agent` gets `bound` + `roofline_ms` only.** The ROI classification
(`category`/`low_min_pct`/`mid_min_pct`/`tier`) is a planning signal that
belongs to the design layer and the driver; it is deliberately withheld from
the implementer (see `workflow/roles/impl_agent.md`'s "Roofline access").
`impl_agent` also never sees raw `verify.hw_profile` fields -- its only window
into measured profile data is `DESIGN_RESULT.profiling_summary`
(`design_agent`'s distillation).

## Latency floor (5 us per serialized grid-wide sync)

Below a few microseconds a kernel is pure latency and `roofline_pct` stops
meaning anything: a 0.25 us rmsnorm roofline run at 5 us reads 5% and is done. The floor is
**5 us x the serialized grid-wide syncs of one call** -- a kernel launch on
the critical path or an in-kernel barrier across all work-groups
(`LATENCY_FLOOR_US_PER_SYNC` in `roofline_calc.py`, same on every platform
measured so far).

- **Single op:** 1 sync; at or under 5 us is "low" ROI whatever the
  `roofline_pct`. Further gain needs fusion with neighbours upstream.
- **Several ops:** roofline = summed memory / XVE / XMX work as usual; floor
  = 5 us x dependency levels needing a grid-wide sync (`director_agent`,
  `--sync-stages N`). Low ROI at `max(roofline_ms x 100 / low_min_pct, floor)`.
- **Per node:** `verify_agent` counts the node's real syncs (`--tier ...
  --sync-count S`); the floor uses `min(estimate, S)`, so a math-equivalent
  restructuring that drops a sync lowers that node's floor.

`roofline.json` keeps `table_category` / `table_low_min_pct` /
`table_mid_min_pct` and records `latency_floor`; when the floor is above the
table's low-ROI latency the thresholds are lowered to it, and a kernel whose
roofline is under the floor gets `category: "latency_floor"`. A "low" tier
still only steers base choice and the ledger cap, never effort or stopping.

## The compute model

- **The current script's XMX gate**: a matmul whose shape inference succeeds is priced at
  XMX peak only when the inferred `M >= 4`; for smaller M, the real `2*M*N*K` FLOPs are priced
  at XVE peak.
  **Superseded (2026-11-16)**: the old explanation "DPAS is necessarily inefficient below this
  threshold" was too strong; FP8 mono already has a real M1 DPAS counter-example. This is an
  assumption of the current estimation model, not a hardware capability limit or a dispatch ban.
  A reference for a small-M specialization must match the real layout/repeat/effective
  throughput. Do not just substitute the full XMX peak, and do not privately change the
  workflow's fixed result to chase a higher percentage.
- **Non-matmul XVE op-counting**: `OP_KIND_FORMULAS` maps known `op_kind`s
  (rmsnorm, layernorm, softmax, gelu/silu/sigmoid/tanh, relu, generic
  elementwise) to a per-output-element `(mac_ops, nonlinear_ops, other_ops)`
  tuple, using the rule: a fused multiply-add = 1 op, a nonlinear
  transcendental (exp/rsqrt/sigmoid/tanh/softmax-style) = 10 ops, anything
  else = 2 ops. Unknown `op_kind`s fall back to a flat keyword-matched
  heuristic, tagged `"fallback_generic_*"` in `inputs_used.op_kind_formula_used`
  so a guess is always visible as a guess.
- **Precision calibration**: the nonlinear-classified op count is priced
  against the XVE peak scaled by `precision_scale["fp32"]` (nonlinear units
  commonly compute in float internally regardless of declared dtype); the
  mac/other counts are priced against the peak scaled by the contract's own
  declared dtype. These sum into one `compute_ms_xve` (same ALU path, do not
  overlap with each other) which then combines with `compute_ms_xmx` via
  `max()` (XMX and XVE phases within one kernel are assumed to overlap) into
  `compute_ms`.
- **Bytes**: every declared `input_bins`/`output_bins` entry's `shape *
  dtype-width`, EXCEPT entries tagged `"intermediate": true` (new, optional,
  default false) -- scratch/workspace buffers that never round-trip through
  memory in a well-fused kernel are excluded from `memory_ms`.

## Attention-decode hybrid path (`ATTENTION_DECODE_OP_KINDS`) + the generalized-M XMX gate

Op kinds listed in `ATTENTION_DECODE_OP_KINDS` take the hybrid early return in the roofline computation instead of the generic 2-input/1-output matmul-shape heuristic.
Their hidden axes (e.g. cached `context_len`) are required on the contract; a kernel with a batched effective M must use it for its own XMX gate.

Read [`references/attention-decode-hybrid-path.md`](references/attention-decode-hybrid-path.md) for the full hybrid-path and generalized-M XMX gate text.

### Quantized attention (`sdp_prefill_quant`): the XVE work the quantization adds

SageAttention-class kernels and FP8 attention with dynamic scales do extra
XVE work that a plain attention does not; leaving it out understates
`compute_ms_xve` and can flip the bound. `op_kind: "sdp_prefill_quant"` takes
the prefill path above and adds (a) per-half XMX pricing and (b) a quant term:

- `axes.qk_dtype` / `axes.pv_dtype` (default: the contract dtype): QK^T is
  priced at the XMX peak of `qk_dtype`, PV at the peak of `pv_dtype` (e.g. fp8
  QK + bf16 PV, or fp4 QK).
- Q / K / V quantization, per element of each quantized tensor: amax
  contribution (other) + scale multiply (mac) + convert (other) = 1 mac + 2
  other; `axes.smooth_k` adds the K mean (reduction add + subtract, 2 other per
  K element); `axes.smooth_v` adds the V mean + subtract (2 other per V
  element) and the add-back (1 other per output element); `axes.qk_rotation`
  (Hadamard over D, as in rotation-based Sage variants) adds log2(D) butterfly
  stages (other) + 1 sign/normalize multiply (mac) per Q and K element.
  Priced at the contract (input) dtype. Defaults: Q and K on when
  `qk_dtype` differs from the contract dtype, V when `pv_dtype` differs;
  override with `quant_q` / `quant_k` / `quant_v` (false when the caller hands
  in already-quantized tensors).
- P quantization, per (query, key) score, causally scaled: scale multiply
  (mac) + fp32 -> `pv_dtype` convert (other); `axes.p_dynamic_scale` adds the
  per-block P amax (other). Priced at the **fp32** XVE peak (P is the fp32
  softmax output). Default on when `pv_dtype` differs from the contract dtype
  (`quant_p` overrides).

The softmax term is unchanged (`OP_KIND_FORMULAS["softmax"]`). Set the
contract dtype to the dtype the kernel *receives* (bf16 for `sageattn()`
style entry points that quantize inside the call; fp8 for a kernel fed with
pre-quantized fp8 tensors), because the mac/other part of the softmax is
priced at that dtype's XVE rate. Two consequences worth knowing:

- At hd128 on parts whose XVE:XMX ratio is low, an fp8 attention is XVE-bound
  (softmax + P quantization exceed the fp8 QK + PV time), while the same shape
  in bf16 is XMX-bound. Grade an fp8 attention against `max(T_xmx, T_xve,
  T_mem)` from the tool, never against "the fp8 XMX peak" or "the bf16 peak".
- An implementation that replaces exp by an integer approximation (Schraudolph
  `fast_exp`) can beat this XVE floor: the floor prices the exact op, and the
  approximation is a numerics trade, so report it as such.

### Every operator gets all three terms

Report `compute_ms_xmx`, `compute_ms_xve` and `memory_ms` for every operator
(the three numbers `roofline.json` already carries), name the binding term,
and grade against `roofline_ms` -- also outside the workflow (skill
benchmarks, platform bring-up tables). Do not pick one peak by hand: a
"% of XMX peak" for an XVE-bound kernel, or a "% of DRAM" for a kernel whose
XVE dequant term dominates (very low-bit GEMV), is the wrong denominator.
Build a minimal contract and call the calculator's functions instead (an
example driver for a whole platform tracker lives with the platform's
internal roofline notes).

### Two XMX peak constants circulate -- use the right denominator

- **Locked-clock skill figure** (`skills/HW/<platform>/SKILL.md`, e.g. bmg-b70
  155 TFLOPS @2600 MHz): authoritative for director_agent's HW gate (±20%
  band) and any cross-box or cross-time comparison.
- **Flat-135 TFLOPS** suite convention (`xe2-sdp-kernels/assets/
  sdp_perf_all.cpp` methodology): exists ONLY so historical %-of-floor tables
  inside that asset tree stay comparable row-to-row. Never quote a flat-135
  percentage against a tool-computed roofline_ms, and vice versa -- mixing
  denominators is how a real kernel gets reported both "75%" and "50%"
  (the 2026-08-18 lesson family).

Live probed values legitimately wander inside the band (132-158 TFLOPS
observed across rebuilds/driver states); they validate the gate, they do not
replace the canonical figure for reporting.

### Locked vs measured clock -- the two denominators every run reports

The skill figures are peaks at a **locked** clock. A power-capped GPU often
does not run the real workload there, even when "locked" (a B70 locked at
2300 MHz was held near 1967 MHz by PL2 under GEMM load). Measured on an
unlocked Xe3 PTL 12XE iGPU (PL1 65 W, PL2 70 W, tau ~32 s), 7.7K-token LLM
prefill:

| State | Throttle flag | Median clock | Effective XMX peak (38 TF @2100) |
|---|---|---:|---:|
| short-term limit | PL2 ~99% | 1646-1692 MHz | ~30 TF |
| long-term limit (after ~32 s of load) | PL1 100% | 1420-1450 MHz | ~26 TF |

Throughput followed the clock (-14% clock, -11% tok/s); per-clock
efficiency was the same (~73%) in both states. The XMX-heavy optimized
build ran ~1440 MHz where the XVE-heavy baseline ran ~1700 MHz under the
same PL1 cap. So `roofline_calc.py` reports both:

- **`roofline_nominal`** (= top-level `roofline_ms`): the skill figure at
  the skill clock. For cross-box / cross-time comparison and the HW gate.
- **`roofline_measured`**: compute peaks scaled by `measured_clock_mhz /
  nominal_clock_mhz`, bandwidth unscaled. If the clock is locked and holds,
  it equals the lock target's roofline; if not locked, it uses the clock
  sampled during the measured window. verify_agent recomputes it per node
  with `--rescale <roofline.json> <act_freq_mhz>` (the median sampled only
  during that node's timed loop, `tools/freq_sampler/freq_sampler.py`) and
  grades `roofline_pct` (ROI tier, roofline-ceiling stop) against it;
  `roofline_pct_nominal` is reported next to it.

Rules: never quote a % of roofline without the clock it was measured at;
compare A/B only inside one power state (`power_state` from the sampler; a
`mixed` window is re-measured); for a memory-bound kernel the two views
coincide on the memory side, so the clock matters only through the
compute term.

## Model-level context: glue segments, M tiers, avoidable casts

Moved to references/model-level-context-and-v1-simplifications.md: the M tiers (D, V, T / P) and how a glue kernel is graded at each, glue-segment byte counting, avoidable casts and the model-level prefill bound.

## Known v1 simplifications (see the script's own docstring for detail)

Moved to references/model-level-context-and-v1-simplifications.md: the documented v1 limits (mono accounting, M/N/K heuristic, op-kind formulas, XMX precision scaling, ROI ratio buckets, no communication term).

## Related Skills

| Skill | Relevance |
|---|---|
| `xe3-ptl-12xe-b390` (`skills/HW/...`) | Source of the `hw_numbers.json` peaks when the contract declares `Xe3-PTL 12XE` |
| `bmg-b70` (`skills/HW/...`) | Source of the `hw_numbers.json` peaks when the contract declares `Xe2-BMG B70` |
| `bmg-b60` (`skills/HW/...`) | Source of the `hw_numbers.json` peaks when the contract declares `Xe2-BMG B60` |
| `bmg-b65` (`skills/HW/...`) | Source of the `hw_numbers.json` peaks when the contract declares `Xe2-BMG B65` |
| Internal platform | Peaks and ceilings in `an internal-only file` |
| `intel-gpu-kernel-opt` | Roofline classification thresholds, general methodology |
| `megakernel-decode` (`kernel_specific_skills/`) | Worked whole-layer roofline (`decoder_layer_decode`: streamed weights incl. the active-expert union + KV for attention layers, the selected KV + indexer keys for sparse-attention layers, or 2x the fixed recurrent state for GDN layers (`axes.mixer`; `axes.mixer_bytes` overrides), plus a TP comm term) |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
