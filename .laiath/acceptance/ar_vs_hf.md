---
type: reference
---
# ar_vs_hf design record (tier 2b)

## Requirement
N1: the engine output stays close to the BF16 HF model. Rule (catalog `quality-me-2b`, `skills/test/modelenable-tier-run.md` section 2b-2): 2b-1 self-consistency within the 2b1 bounds, and 2b-2 KL mean, KL p99 and top-1 Wilson lo95 against BF16 HF within the per-quant bounds of `workloads/modelenable/thresholds.json`. Reference level none = NOT_RUN, never a PASS.

## Key technique
Axis A4: every layer kind (full attention, recurrent, MoE) is exercised. The reference is the BF16 HF model read teacher-forced over the same token ids as the engine; the engine is never its own reference. Per-layer hidden-state cosine and NMSE by layer type are diagnostics that name the first layer where the error jumps; they never decide a verdict.

## Trade-off
rejected: a per-layer cosine gate; a correct quantized engine moves per-layer cosine by quant type and layer kind, so a fixed floor either fails correct code or hides a real error.
Bounds come from `workloads/modelenable/thresholds.json`, one set per quant type, loose: the tier catches clear errors only.

## Catches
N1 @ A4 layer kind math: tier 2b `quality-me-2b` KL mean and KL p99
N1 @ A4 final token: tier 2b `quality-me-2b` top-1 Wilson lo95
N1 @ A4 recurrent carrier precision: tier 2b `quality-me-2b` (late-layer collapse shows in the per-layer diagnostics)

## Negative control
Feed distributions with one position perturbed past the KL bound and require the 2b-2 verdict to FAIL; the driver is `workloads/modelenable/me_2b.py`.

## Cases
Spec: `.laiath/acceptance/ar_vs_hf.md`
Q: catalog `quality-me-2b`, commands in `skills/test/modelenable-tier-run.md` (section 2b). Needs the BF16 HF reference and a GPU, no ULT.
