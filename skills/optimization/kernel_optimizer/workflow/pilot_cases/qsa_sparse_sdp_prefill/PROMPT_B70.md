# Handoff — launch kernel_optimizer on `qsa_sparse_sdp_prefill` (B70 box)

Copy-paste the block below to the agent on the B70 machine.

---

You are on the Xe2-BMG B70 box (32 GB VRAM). Launch the kernel_optimizer
workflow on the new QSA-shape sparse SDP pilot and run it to completion.

## Context

- Repo: `kernel_optimizer` (pull latest `main` first — it contains the pilot
  `workflow/pilot_cases/qsa_sparse_sdp_prefill/` and the strategy skill
  `skills/kernel/kernel-developing/kernel_specific_skills/dsa-qsa-sparse-attention/`).
- Kernel: `qsa_sparse_sdp_chunk_prefill` — sparse SDP over per-query random
  4-token block selections, exact Qwen3.8-Flash-Next QSA shapes:
  Q [4096, 24, 256] bf16 (last-4096 chunk of a 128K context),
  K/V [131072, 2, 256] bf16 UNPAGED,
  block_indices [4096, 512] int32 (one frozen random causal draw),
  output [4096, 24, 256] bf16. Memory-bound by construction (~12 FLOP/B).
- Baseline: eager PyTorch chunked gather + softmax (documented baseline-only
  count warmup=3 / iters=10). Buffers are NOT in git — generate them on this
  box.

## Steps (in order)

1. `git -C <repo> pull origin main`
2. `cd workflow/pilot_cases/qsa_sparse_sdp_prefill`
3. `launch_pytorch_xpu.bat gen_pilot_data.py` — materializes `buffers/`
   (~350 MB), the frozen reference `output.bin`, and
   `baseline_measurement.json` (runs on XPU; a few minutes at full size).
   Do NOT use SMOKE=1 for the real run (it is only a script sanity check).
4. `python fix_contract_paths.py` — absolutizes `input_contract.json` paths
   for this machine (paths are stored relative so the case is
   machine-independent in git).
5. Read BEFORE designing anything:
   `skills/kernel/kernel-developing/kernel_specific_skills/dsa-qsa-sparse-attention/SKILL.md`
   (the strategy this pilot executes — Form A: sorted-run coalescing +
   control-flow uniform-base loads + SLM + DPAS; GQA-group M-tile; head_dim
   half-split) and the resolved `skills/HW/bmg-b70/SKILL.md`.
6. Launch the workflow following the kernel_optimizer skill's Input Contract
   procedure, with:
   - Input Contract: `<abs path>/workflow/pilot_cases/qsa_sparse_sdp_prefill/input_contract.json`
   - Run id: `qsa_sparse_sdp_b70_v1`
   - Budget 16, mode `exhaust_budget_pick_best` (already in the contract).
7. Discipline (role files already mandate this, restate for safety): every
   measurement process runs under a 180 s hard kill; measurements MUST be on
   the XPU device (no CPU fallback); buffer sweep total footprint must stay
   under ~16 GB VRAM.
8. After the run finishes (integrate phase or budget exhaustion):
   run `workflow/copy_agent_transcripts.sh`, then report: final_status,
   best node id + speedup_over_original_baseline + roofline_pct, and the
   integrated commit sha if integrated.

## Success criteria

- Functional: ULT correctness PASS at max_rel_err <= 0.05 vs the frozen
  reference.
- Perf: a candidate whose speedup_over_original_baseline clears 1.1x with
  roofline% reported against the ~16.4 GB KV-traffic roofline (~28 ms-class
  on the 581 GB/s B70; the eager baseline sits far above it).
