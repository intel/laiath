# LAIATH Test Suite Skill

Complete test runner for LAIATH LLM inference engine. Covers unit tests, GPU kernel validation, PyTorch reference tests, and 30 E2E inference tests.

**Gate rule**: ALL tests must pass before any commit or PR. Fix every failure regardless of cause.

---

## Environment Setup

```bash
export ONEAPI_BIN="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin"
export PATH="$ONEAPI_BIN:$PATH"
cd <repo>/laiath
```

## Quick Run — Full Suite

```bash
# 1. Unit tests (fast, no GPU, ~1s)
cargo test --workspace

# 2. GPU kernel tests (sequential to avoid concurrent GPU alloc failures)
cargo test --workspace --features sycl \
  --test gpu_attention_test \
  --test gpu_elementwise_test \
  --test gpu_gdn_test \
  --test pytorch_reference_test \
  -- --test-threads=1

# 3. Decode divergence (layer-by-layer GPU vs CPU, ~2min)
cargo test -p laiath-core --features sycl --test decode_divergence_test \
  -- --test-threads=1

# 4. 30 E2E inference tests (10 single-turn + 10 multi-turn + 10 thinking, ~4min)
cargo test -p laiath-core --features sycl --test e2e_30_test \
  -- --test-threads=1
```

---

## Test Inventory

### 1. Unit Tests (38 tests, ~1s)

**Run**: `cargo test --workspace`  
**Location**: `laiath-core/src/` (inline `#[test]` modules)

| Module | Tests | What it checks |
|--------|-------|----------------|
| `reference::dequant` | 6 | Q4_0 / Q8_0 / Q5_K / Q6_K roundtrip + matvec correctness |
| `reference::elementwise` | 4 | RMSNorm, RoPE NeoX, SiLU, Softmax CPU reference |
| `reference::attention` | 3 | GQA attention (basic, grouped, single-token) CPU reference |
| `reference::gated_delta_net` | 2 | GDN gate decay, single-token zero state |
| `reference::moe` | 2 | Expert FFN identity, top-k router |
| `model::tokenizer` | 3 | encode, decode, roundtrip |
| `model::gguf` | 3 | GGUF header/tensor parse, metadata |
| `scheduler` | 6 | Chunked prefill, completion, capacity, decode priority |
| `memory` | 2 | Block pool ref-counting, snapshot |

### 2. GPU Kernel Tests (11 tests, ~1s GPU)

**Run**: See above with `--test-threads=1`  
**Location**: `laiath-kernels/tests/`

| Test file | Tests | Kernel tested |
|-----------|-------|---------------|
| `gpu_elementwise_test` | 7 | add, RMSNorm, RoPE, SwiGLU, softmax (small + large), softmax_causal |
| `gpu_attention_test` | 2 | GQA attention basic (seq=8, q=2, kv=1, dim=64); Qwen dims (seq=16, q=16, kv=2, dim=256) |
| `gpu_gdn_test` | 2 | GDN recurrence single-token; multi-token |

**Known issue**: Must use `--test-threads=1`. Parallel GPU tests fail with `AllocFailed` due to concurrent `malloc_shared`.

### 3. PyTorch Reference Tests (18 tests, ~0.3s GPU)

**Run**: `cargo test -p laiath-kernels --features sycl --test pytorch_reference_test -- --test-threads=1`  
**Location**: `laiath-kernels/tests/pytorch_reference_test.rs`

Tests GPU kernel output against `.npy` reference data exported from PyTorch bf16 model.

| Test | Kernel | Tolerance |
|------|--------|-----------|
| `test_rms_norm_pytorch` | laiath_rms_norm | max_err < 1e-2 |
| `test_rope_neox_q_pytorch` | laiath_rope_neox | max_err < 1e-2 |
| `test_rope_neox_k_pytorch` | laiath_rope_neox | max_err < 1e-2 |
| `test_softmax_pytorch` | laiath_softmax | max_err < 1e-4 |
| `test_gqa_attention_pytorch` | laiath_gqa_attention | max_err < 3e-3 |
| `test_q8_0_matvec_pytorch` | laiath_dequant_matvec_q8_0 | max_err < 1e-2 |
| `test_q4_k_matvec_pytorch` | laiath_dequant_matvec_q4_k | max_err < 1e-2 |
| `test_q5_k_matvec_pytorch` | laiath_dequant_matvec_q5_k | max_err < 1e-2 |
| `test_q6_k_matvec_pytorch` | laiath_dequant_matvec_q6_k | max_err < 1e-2 |
| `test_gdn_recurrence_pytorch` | laiath_gated_delta_net | max_err < 3e-3 |
| `test_swiglu_pytorch` | laiath_swiglu | max_err < 1e-5 |
| `test_conv1d_pytorch` | laiath_conv1d_depthwise | max_err < 1e-4 |
| E2E: q5_k, q6_k, sigmoid, etc. | Multiple | Covered by E2E layer-by-layer (cos>0.995) |

### 4. Decode Divergence Test (1 test, ~2min)

**Run**: `cargo test -p laiath-core --features sycl --test decode_divergence_test -- --test-threads=1`

Runs 40-layer forward pass, dumps hidden state after each layer, checks GPU vs CPU reference cosine similarity > 0.99 for all layers.

Requires: GGUF model at path from `LAIATH_GGUF_PATH` env (or default path).

### 5. E2E 30 Tests (3 groups × 10 tests, ~4min)

**Run**: `cargo test -p laiath-core --features sycl --test e2e_30_test -- --test-threads=1`  
**Location**: `laiath-core/tests/e2e_30_test.rs`

Full inference pipeline: GGUF load → tokenize → prefill → decode → validate output semantics.

#### Single-turn (10 tests)
| # | Prompt | Expected behavior |
|---|--------|-------------------|
| 1 | "What is the capital of France?" | Contains "Paris" |
| 2 | "What is 2 + 2?" | Contains "4" |
| 3 | "Name one primary color." | Blue / Red / Yellow |
| 4 | "Is water wet? Yes or no." | "Yes" |
| 5 | "What planet do we live on?" | "Earth" |
| 6 | "What is the square root of 9?" | "3" |
| 7 | "What language is spoken in Japan?" | "Japanese" |
| 8 | "How many days in a week?" | "7" or "seven" |
| 9 | "What is the opposite of hot?" | "cold" |
| 10 | "What color is the sky?" | "blue" |

#### Multi-turn (10 tests)
Multi-turn conversations: each test sends 2–3 messages and verifies contextual coherence (model remembers earlier turns).

| # | Conversation pattern | Check |
|---|---------------------|-------|
| 1–5 | Fact → follow-up question | Answer references earlier fact |
| 6–10 | Correction → acknowledge → restate | Model accepts correction |

#### Thinking mode (10 tests)
Same prompts as single-turn but with `enable_thinking=true`. Validates:
- Output contains `<think>...</think>` block
- Correct final answer after `</think>`
- EOS token appears after reasoning

---

## Failure Triage

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `AllocFailed` in GPU tests | Concurrent GPU memory allocation | Add `--test-threads=1` |
| `STATUS_DLL_NOT_FOUND` | SYCL runtime not in PATH | `export PATH="$ONEAPI_BIN:$PATH"` |
| `STATUS_HEAP_CORRUPTION` in elementwise | Parallel GPU test corruption | Add `--test-threads=1` |
| GQA attention max_err > 0.1 with small head_dim | Phase 3 hardcoded `16` instead of `dims_per_thread` | Fixed in attention.cpp |
| E2E test `OUT_OF_RESOURCES` | Parallel model loading (3× 21GB) | Add `--test-threads=1` |
| PyTorch reference tests skip | Missing `.npy` files in `reference_data*/` | Re-export with `scripts/export_*.py` |

---

## Pre-Commit Checklist

Before any commit or PR, ALL of the following must pass:

```bash
# Step 1: Unit tests
cargo test --workspace
# Expected: 38 passed, 0 failed

# Step 2: GPU kernel + PyTorch reference
cargo test --workspace --features sycl \
  --test gpu_attention_test --test gpu_elementwise_test \
  --test gpu_gdn_test --test pytorch_reference_test \
  -- --test-threads=1
# Expected: 11 + 18 = 29 passed, 0 failed

# Step 3: Decode divergence
cargo test -p laiath-core --features sycl --test decode_divergence_test \
  -- --test-threads=1
# Expected: 1 passed, 0 failed

# Step 4: 30 E2E tests
cargo test -p laiath-core --features sycl --test e2e_30_test \
  -- --test-threads=1
# Expected: 3 passed (10 single + 10 multi + 10 thinking), 0 failed

# Total: 97 tests, 0 failures
```

Any failure — even pre-existing — must be fixed before merge.

---

## Step 5: Token Rate Benchmark (regression gate)

After all 97 tests pass, run the decode throughput benchmark.

### Why 200 tokens

Short outputs (2-20 tokens) give unreliable tok/s due to:
- GPU warmup / cold cache on first decode step
- Small sample size amplifies per-step variance
- Measured 5% upward bias at 20 tokens vs 200 tokens

**200 decode tokens** gives stable measurements (std < 0.1 tok/s across runs).

### Setup

```bash
cargo build --release --features sycl
export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
```

### Run Benchmark (3 runs, report median)

```bash
# Create benchmark prompt (forces ~200 token output)
mkdir -p .laiath/tmp
cat > .laiath/tmp/bench_perf.txt << 'INPUT'
Tell me a detailed story about a cat who learns to fly. Make it at least 200 words.
/quit
INPUT

cd target/release

# Run 3 times — report the median tok/s
for i in 1 2 3; do
  echo "=== Run $i ==="
  ./laiath-bench.exe \
    "<share>/Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf" \
    --full-load --max-tokens 200 < .laiath/tmp/bench_perf.txt 2>&1 | grep "tok/s"
done
```

### Expected Output

```
[51 prompt tokens, 200 generated, prefill 2.8s, decode 11.6s, 17.11 tok/s]
```

Key fields:
- **200 generated**: confirms sufficient decode steps
- **decode Xs**: pure decode time (excludes prefill)
- **tok/s**: `(generated - 1) / decode_time` — pure decode throughput

### Baseline (Intel Arc 140V, 16GB, full-load mode, 200 tokens)

| Metric | Baseline | Regression threshold |
|--------|:--------:|:--------------------:|
| Decode tok/s (median of 3 runs) | **17.1 tok/s** | < 15.0 tok/s |
| Decode ms/token | ~58 ms | > 67 ms |
| Prefill @ 51 tokens | ~2.8s | > 4.0s |
| Model load (full-load) | ~19s | > 30s |

### Pass / Fail Criteria

- **PASS**: Median decode tok/s across 3 runs >= 15.0 tok/s (12% margin below baseline)
- **FAIL**: Any run shows < 13.0 tok/s, or median < 15.0 tok/s
- Report all 3 values: `Run 1: X.XX, Run 2: X.XX, Run 3: X.XX, Median: X.XX`

### Quick Sanity Check (optional, for development)

For fast iteration during kernel development, use a shorter test:

```bash
mkdir -p .laiath/tmp
cat > .laiath/tmp/bench_quick.txt << 'INPUT'
Write a haiku about the moon.
/quit
INPUT
./laiath-bench.exe model.gguf --full-load --max-tokens 30 < .laiath/tmp/bench_quick.txt
```

This gives ~20 decode tokens. Use for directional checks only, not for official regression gate.

### Troubleshooting

| Issue | Solution |
|-------|----------|
| `STATUS_DLL_NOT_FOUND` | Set PATH to include oneAPI bin directory |
| tok/s much lower than baseline | Close GPU-heavy apps; check thermal throttling |
| Prefill regression but decode OK | Check DPAS kernel (seq >= 64 path) |
| Decode regression but prefill OK | Check dequant-matvec kernels with the host trace (per-kernel device time) |
| High variance across runs | Ensure no other GPU workloads; try 5 runs |

---

## Full Pre-Commit Checklist (summary)

```bash
# All 5 steps must pass before commit/PR:
# Step 1: cargo test --workspace                          → 38+ unit tests
# Step 2: cargo test --workspace --features sycl ...      → 29 GPU tests
# Step 3: cargo test ... --test decode_divergence_test    → 1 divergence test
# Step 4: cargo test ... --test e2e_30_test               → 30 E2E tests
# Step 5: laiath-bench.exe --max-tokens 200 (3 runs)     → median >= 15.0 tok/s
# Total: 97+ tests + benchmark, 0 failures, no tok/s regression
```
