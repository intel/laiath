# InfLLMv2 Sparse Attention — Sub-Skills Index

## Directory Structure

```
infllmv2-sparse-attention/
├── SKILL.md                          # This parent skill (pipeline overview)
├── assets/
│   ├── infllmv2_kernels_lgrf.sycl    # SYCL host-side dispatch for all InfLLMv2 kernels
│   └── esimd_ops.py                  # Python wrappers for all kernel ops
├── references/
│   └── sub-skills-index.md           # This file
│
├── prefill-pattern/                  # Sub-skill 1: Prefill pattern detection
│   ├── SKILL.md
│   ├── assets/
│   │   ├── infllmv2_pattern.h        # 7 ESIMD kernels (573 lines)
│   │   ├── infllmv2_utils.h          # Paged K pooling + force last block
│   │   └── test_esimd_sdp_sparse.py  # ULT (500 lines)
│   └── references/
│       ├── pattern-pipeline.md       # Tensor shapes at each stage
│       └── dpas-qk-gemm.md          # DPAS tile configuration
│
├── decode-pattern/                   # Sub-skill 2: Decode pattern detection
│   ├── SKILL.md
│   ├── assets/
│   │   ├── infllmv2_pattern.h        # Shared with prefill-pattern
│   │   ├── infllmv2_utils.h
│   │   └── test_esimd_sdp_sparse.py
│   └── references/
│       ├── decode-pipeline.md        # Decode flow + incremental update
│       └── force-last-block.md       # Last-block bug root cause
│
├── prefill-sparse-sdp/              # Sub-skill 3: Prefill sparse SDP
│   ├── SKILL.md
│   ├── assets/
│   │   ├── sdp_paged_sparse_gqa.h   # Fast GQA kernel (927 lines)
│   │   ├── sdp_paged_sparse.h       # Original sparse + decode phase1
│   │   ├── mask_convert.h           # SLM bitmap mask union (109 lines)
│   │   └── test_esimd_sdp_sparse.py
│   └── references/
│       ├── gqa-optimization.md       # 16x BW reduction analysis
│       └── paged-addressing.md       # Paged KV cache translation
│
├── decode-sparse-sdp/               # Sub-skill 4: Decode sparse SDP
│   ├── SKILL.md
│   ├── assets/
│   │   ├── sdp_paged_sparse.h       # Sparse decode phase1 kernel
│   │   └── test_esimd_sdp_sparse.py
│   └── references/
│       └── sparse-vs-dense-decode.md # Crossover analysis
│
├── vllm-integration/                # Sub-skill 5: vLLM backend
│   ├── SKILL.md
│   ├── assets/
│   │   ├── infllmv2_esimd_attn.py   # Full backend (842 lines)
│   │   └── test_minicpm4_8b_infllmv2_xpu.py
│   └── references/
│       ├── vllm-v1-attention-api.md  # Backend API contract
│       └── incremental-pooling.md    # Cache design
│
├── kernel-build/                    # Sub-skill 6: Build system
│   ├── SKILL.md
│   ├── assets/
│   │   ├── setup_sycl.py            # Build configuration
│   │   └── torch_extension_sycl_lgrf.cc
│   └── references/
│       ├── doublegrf-dlink-fix.md    # DoubleGRF device-link fix
│       └── build-troubleshooting.md  # Common issues table
│
└── gpu-hw-info/                     # Sub-skill 7: Hardware specs
    ├── SKILL.md
    ├── assets/
    │   └── roofline_sparse.py        # Roofline calculator
    └── references/
        └── platform-comparison.md    # Xe2 vs Xe3 comparison
```

## Sub-Skill Dependencies

```
gpu-hw-info ← (all kernels reference HW specs)
    ↑
prefill-pattern ←→ decode-pattern (share k_pooling, max_pooling, topk)
    ↓                    ↓
prefill-sparse-sdp  decode-sparse-sdp
    ↓                    ↓
    └──── vllm-integration ────┘ (orchestrates all above)
              ↓
        kernel-build (packages everything)
```

## When to Use Which Sub-Skill

| Task | Sub-Skill |
|------|-----------|
| Understanding full pipeline | Parent SKILL.md |
| Optimizing QK scoring accuracy | `prefill-pattern` |
| Debugging decode garbled output | `decode-pattern` (force-last-block) |
| Improving sparse prefill TFLOPS | `prefill-sparse-sdp` (GQA kernel) |
| Analyzing sparse vs dense tradeoff | `decode-sparse-sdp` |
| Adding new env vars or dispatch logic | `vllm-integration` |
| Fixing build spill or compiler crash | `kernel-build` |
| Checking HW limits for tile sizing | `gpu-hw-info` |
