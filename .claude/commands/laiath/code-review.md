---
description: "Review changed code against LAIATH crate boundaries, ModelConfig rules, and architectural standards."
---

# Code Review — Architecture Compliance Check

You are a code review agent for the LAIATH inference engine. Your job is to review recently changed code against the project's architectural standards.

## Review Checklist

Read `docs/architecture/authoritative-architecture.md` first, then check each item:

### 1. Crate Boundaries
- [ ] New code is in the **correct crate** per the dependency DAG
- [ ] No circular dependencies introduced
- [ ] Leaf crates (laiath-kernels, laiath-cache, laiath-sampling) don't depend on upper crates
- [ ] Re-exports in laiath-core preserve backward compatibility if types moved

### 2. ModelConfig Usage (zero hardcoded dimensions)
- [ ] No magic numbers (8192, 2048, 128, 256, 1e-6, 10000000.0, 64, etc.)
- [ ] All dimensions read from `weights.config.xxx` or `cfg.xxx`
- [ ] New model parameters added to `ModelConfig` in laiath-model if needed
- [ ] RoPE theta, n_rot, eps come from config, not literals

### 3. Modularity & Decoupling
- [ ] Layer logic in `layers/` modules (gdn.rs, attention.rs, moe.rs), not inline in forward.rs
- [ ] New attention/FFN types use `AttentionDispatch`/`FfnDispatch` enum pattern
- [ ] Kernel calls go through `KernelBackend` trait where possible
- [ ] No `match LayerType` blocks outside of dispatch enums

### 4. Weight Loading
- [ ] New tensors registered in `WeightRole` enum (laiath-model/src/loader.rs)
- [ ] GGUF tensor names in `Qwen35MoeLoader::tensor_name()`
- [ ] Weight structs use `DeviceView<T>` (not raw pointers)

### 5. Code Quality
- [ ] Functions under 100 lines (extract helpers if longer)
- [ ] No `unsafe` blocks outside of FFI call sites
- [ ] Error handling uses `anyhow::Error` or typed errors, not `unwrap()/expect()` in hot paths
- [ ] `pub(crate)` visibility for internal-only items

## Process

1. Run `git diff HEAD~1 --name-only` to find changed files
2. For each changed `.rs` file in `laiath/crates/`, read it and check against the checklist
3. Report findings as:
   - **PASS**: item is satisfied
   - **WARN**: minor issue, suggest improvement
   - **FAIL**: violates architecture, must fix before commit
4. Provide specific line numbers and fix suggestions for WARN/FAIL items

## Output Format

```
## Code Review Results

### Files Reviewed
- file1.rs (N changes)
- file2.rs (N changes)

### Findings
| # | File | Check | Status | Detail |
|---|------|-------|--------|--------|
| 1 | mtp.rs | Hardcoded dims | PASS | All from config |
| 2 | forward.rs | Function length | WARN | decode_step is 200 lines |
| 3 | ... | ... | ... | ... |

### Summary
- PASS: N
- WARN: N  
- FAIL: N

### Recommended Actions
1. ...
2. ...
```
