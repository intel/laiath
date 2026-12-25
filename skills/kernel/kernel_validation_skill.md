## Kernel Validation (MANDATORY)

Every SYCL kernel MUST pass PyTorch ground truth validation before being considered complete.

### Workflow

1. **Implement** — CPU reference (f64 precision) + SYCL kernel
2. **GPU vs CPU test** — Quick iteration, catches obvious bugs
3. **Export PyTorch reference** — Run export script on 5070 machine, get .npy files
4. **PyTorch validation test** — Compare SYCL output against .npy, assert within bf16 tolerance (~1e-2)

A kernel is **NOT done** until step 4 passes. Do not move to the next kernel until the current one has PyTorch validation, or explicitly mark it as "pending PyTorch validation" and get user confirmation to proceed.

### Why

CPU reference formulas can have the same bug as the SYCL kernel (e.g., `weight` vs `1+weight`). Only PyTorch model output is ground truth.

### Reference data locations

- `laiath/reference_data/` — RMSNorm, layer norms (existing)
- `laiath/reference_data_rope/` — RoPE Q/K before/after
- `laiath/reference_data_attn/` — GDN and FA attention intermediates
- Generation method: PyTorch hook exports (see `skills/kernel/laiath-pytorch-validation.md` for patterns)

### Tolerance

- bfloat16 model → f32 export: max_err ~1e-2 is acceptable
- f32 kernel vs f32 reference: max_err < 1e-5 expected

## Integrated-kernel acceptance (perf work on an already validated model)

A replacement kernel in a perf round is accepted on **in-engine** evidence; the kernel_optimizer (KO)
standalone number is a cross-check only (KO `esimd-kernel-testing` Rule 7).

1. **In-engine per-kernel busy time** (vtune-lite or LAIATH event profiling, one real prefill window) agrees with the harness number,
   and the engine binary's numGRF / spill was checked (a 256-GRF kernel built into a JIT image runs at
   128 GRF and spills: Qwen4 MoE gate_up harness 1.1 ms vs engine 7.2 ms; a colleague's IQ4 kernel
   4.2 vs ~23 ms per layer, accepted on the harness number and found one phase later).
2. **e2e greedy check on 4 prompts** (short / 1K / 2K / 4K) against the **previous step**, with a
   reference regenerated **from the same build with the new switches off** (two runs), classified as:
   - bit-identical tokens;
   - same text;
   - late near-tie flip (one token at a near tie, text stays fluent) — expected when a kernel changes
     an f32 summation order; accept if the kernel's error vs f64 is equal or lower;
   - anything else (early divergence, broken text) = bug.
3. **Kernels bitwise equal in the harness but e2e flips**: suspect the engine (another nondeterministic op,
   or a scratch region read back after the kernel), not the new kernel. Qwen4 case: an otherwise identical
   build that kept MoE counters in a shared scratch region flipped the 2K prompt; moving them removed it
   (cause not identified; check readers of that region).
4. Kernel-level correctness (rel_l2 / max vs an f64 reference, determinism, edge m) belongs to KO verify
   and the kernel's own test; this section adds the engine-level gate.
