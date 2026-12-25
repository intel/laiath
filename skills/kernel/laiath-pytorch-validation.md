# LAIATH PyTorch Validation Skill

End-to-end methodology for validating SYCL GPU kernels against PyTorch ground truth. This is the project's #1 quality rule.

---

## Core Rule

**Every SYCL kernel MUST pass PyTorch ground truth validation before being marked complete.**

CPU-vs-GPU tests are necessary but NOT sufficient — both implementations can share the same formula bug (e.g., RMSNorm `weight` vs `1+weight`).

---

## Validation Workflow

```
1. Implement kernel (CPU reference + SYCL)
2. GPU-vs-CPU function test (quick iteration)
3. Export PyTorch reference data (run script on 5070 machine or local CPU)
4. Write PyTorch validation test in pytorch_reference_test.rs
5. Assert max_err within tolerance
6. Kernel validation gate hook verifies all kernels have tests
```

---

## Reference Data Generation

### For Model-Dependent Kernels (RMSNorm, RoPE, Attention, GDN)
Generate on the 5070 NVIDIA machine with full bf16 model. Each script follows the same pattern: load model via `transformers`, register forward hooks or monkey-patch target functions, run a short forward pass, save captured tensors as `.npy`. Generate ad-hoc with:

```python
# Pattern: export_reference_tensors (RMSNorm, layer outputs, embed, logits)
# Load Qwen3.5-35B-A3B bf16, hook each DecoderLayer output + final norm + lm_head,
# run forward on a fixed prompt, save per-layer hidden_state .npy files.

# Pattern: export_rope_reference (Q/K before/after RoPE)
# Monkey-patch transformers.models.qwen3_moe.modeling_qwen3_moe.apply_rotary_pos_emb
# to capture (q, k) before and (q_rot, k_rot) after. Save 4 .npy files.

# Pattern: export_gdn_recurrence (GDN exact args/outputs)
# Monkey-patch chunk_gated_delta_rule/fused_recurrent to capture all positional args
# (q, k, v, alpha, beta, initial_state, output_final_state). Save per-arg .npy.

# Pattern: export_fa_attention (FA submodule outputs + RoPE + SDPA)
# Hook all submodules of a target FA layer, plus monkey-patch apply_rotary_pos_emb
# and scaled_dot_product_attention. Save each hook capture as .npy.
```

All scripts use `--model` and `--output` args, deterministic seeds, and bf16→f32 cast before save.

### For Pure Math Kernels (SiLU, Add, Mul, SwiGLU, Softmax)
Generate locally with numpy (f64 precision = ground truth for simple operations):
```python
import numpy as np
np.random.seed(42)
x = np.random.randn(4096).astype(np.float32)
expected = (x.astype(np.float64) / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)
np.save('silu_input.npy', x)
np.save('silu_expected.npy', expected)
```

### For GGUF-Spec Kernels (Dequant Q8_0/Q4_0/Q4_K)
Use Rust CPU reference (f64) as golden — the spec IS the formula:
```rust
let mut expected = vec![0.0f32; nrows];
laiath_core::reference::dequant::dequant_matvec_q4_0(&weight, &input, &mut expected, nrows, ncols);
```

---

## Tolerance Thresholds

| Source | Max Error | Reason |
|--------|-----------|--------|
| bf16 model → f32 export | ~1e-2 | bfloat16 quantization |
| f32 kernel vs f32 numpy | < 1e-5 | Same precision, only FP rounding |
| f32 kernel vs f64 CPU ref | < 1e-6 | f32 accumulation error |
| GDN state (5 steps) | ~4e-2 | Recurrent accumulation from bf16 |
| E2E logits | top-1 match | Functional correctness |

---

## Reference Data Directories

| Directory | Contents | Generation Method |
|-----------|----------|------------------|
| `reference_data/` | RMSNorm, layer outputs, embed, logits | Hook DecoderLayer outputs + final norm + lm_head on Qwen3.5-35B-A3B bf16 |
| `reference_data_rope/` | RoPE Q/K before/after | Monkey-patch `apply_rotary_pos_emb`, capture (q,k) → (q_rot,k_rot) |
| `reference_data_gdn_v2/` | GDN recurrence exact args/outputs | Monkey-patch `chunk_gated_delta_rule`/`fused_recurrent`, capture all args |
| `reference_data_fa/` | FA submodule outputs + RoPE | Hook all FA layer submodules + patch RoPE + SDPA |
| `reference_data_elementwise/` | silu/add/mul/swiglu/softmax | Local numpy (f64 precision) |
| `reference_data_dequant/` | Q8_0/Q4_0/Q4_K test vectors | Local numpy (f64 precision) |

---

## .npy Reader (Rust)

Minimal NumPy format v1.0/v2.0 reader in `pytorch_reference_test.rs`:
```rust
fn load_npy_f32(path: &Path) -> Vec<f32> { ... }
fn load_npy_i32(path: &Path) -> Vec<i32> { ... }
fn load_npy_u8(path: &Path) -> Vec<u8> { ... }
fn parse_npy_shape(path: &Path) -> Vec<usize> { ... }
```

---

## Monkey-Patching for PyTorch Exports

### Capture Exact Function Inputs/Outputs
```python
# Patch the actual computation function, not the module
def make_wrapper(original_fn, fn_name):
    def wrapper(*args, **kwargs):
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                save_tensor(f"call_{fn_name}_arg{i}", arg)
        result = original_fn(*args, **kwargs)
        if isinstance(result, tuple):
            for i, r in enumerate(result):
                if isinstance(r, torch.Tensor):
                    save_tensor(f"call_{fn_name}_out{i}", r)
        return result
    return wrapper
```

### Key Discovery: GDN Recurrence Formula
Discovered via PyTorch export + reverse engineering:
- Q/K are L2-normalized inside the recurrence (not before)
- Output scaled by 1/sqrt(s_k)
- Gate g is in log-space (exp(g) = decay factor)
- Without this discovery, kernel would have been 2.56x off

### Key Discovery: FA Gate Interleaving
q_proj output [8192] is NOT `[query:4096, gate:4096]` but interleaved per head:
```python
qg = q_proj.reshape(seq, 16, 2, 256)
query = qg[:, :, 0, :]   # [seq, 16, 256]
gate  = qg[:, :, 1, :]   # [seq, 16, 256]
```

---

## Kernel Validation Gate Hook

Automated enforcement in `.claude/hooks/kernel-validation-gate.py`:
- Triggers on `TaskUpdate(status=completed)`
- Scans all SYCL FFI functions in `sycl/*.cpp`
- Cross-checks `pytorch_reference_test.rs` for matching kernel names
- Blocks completion if any kernel lacks a test
- Escape: include `PENDING_PYTORCH_VALIDATION` in task description
