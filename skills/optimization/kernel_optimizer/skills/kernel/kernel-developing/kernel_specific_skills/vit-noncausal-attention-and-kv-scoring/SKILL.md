---
name: vit-noncausal-attention-and-kv-scoring
description: >
  Two unrelated production-mined kernel families that both get miscategorized by
  name-pattern-matching against causal decode attention: (1) ViT non-causal
  (bidirectional, full-KV, no early-exit) flash attention for vision encoders,
  covering Q-tile/KV-full memory decoupling ("K2" scheme) for huge image-patch
  counts, dual-DPAS-dtype softmax precision, idle-lane barrier participation,
  and hardware zero-fill exploitation for padded head_dim; and (2) TriAttention,
  a KV-cache token-importance/eviction SCORING kernel that despite its name has
  no Q/K/V GEMM, no softmax, and no DPAS at all. Use this skill when writing or
  reviewing a non-causal/bidirectional attention kernel, or when a file/symbol
  named "*attention*"/"*noncausal*" turns out not to behave like standard SDP.
  design_agent and impl_agent both read this; it is kernel-family-specific
  knowledge, not toolchain mechanics.
---

# ViT Non-Causal Flash Attention, and the TriAttention Naming Trap

the production sycl/ directory has at least **three** distinct kernels with
"noncausal"/"attention"-adjacent names — `attention_noncausal.cpp` (a GQA
decode variant, covered by `sdp-paged-decode-prefill-cascade`),
`vit_flash_attn_noncausal.h`/`_lgrf.cpp` (a genuinely new kernel family, this
file's main subject), and `triattention_ffi.cpp`/`triattention_kernel.cpp`
(not an attention mechanism at all — a KV-eviction scorer). Confirm which of
these three a given file actually is before assuming naming implies shared
structure with standard causal SDP.

---

## 1. ViT non-causal flash attention

`vit_flash_attn_noncausal.h`/`_lgrf.cpp` implements bidirectional (no causal
mask, no early-exit KV-range skip) attention for a vision encoder (used by
Qwen3.5/3.6-VL-style models). Plain MHA (no GQA): 16 heads, head_dim=72
(padded to 80 in-register only — host-side Q/K/V/O buffers stay 72-wide).

### Q-tile / full-KV memory decoupling ("K2" scheme)

Because non-causal attention can never skip any KV range (every query
attends to every key), a naive kernel that keeps full-P-length Q, K, V, and O
resident is expensive for large image-patch counts (P can reach 65536 for a
4096x4096 image). The fix: **shrink only the Q/O tile size**, while K/V stay
fully P-resident (they must be, since nothing can be skipped) — documented as
saving roughly 432MB of residency for the P=65536 case. This is the opposite
tradeoff from a causal decode kernel, where the *KV* side is the one usually
tiled/paged — here Q/O is the tileable side and K/V is the fixed cost.

### Dual-DPAS-dtype pattern (precision-matched to what each matmul needs)

Mirrors the pattern already used by the existing `sdp_hd256_bf16io_causal.h`
reference this kernel derives from: the QK matmul accumulates in **bf16
inputs → fp32 accumulate** (softmax needs the wider dynamic range/precision),
while the S@V matmul accumulates in **fp16 → fp16** ("native compensation" —
fp16's own rounding behavior is treated as adequate for the value-weighted
sum, and matching the reference's precision choice per matmul avoids
introducing a numerically-inconsistent third precision scheme).

### Idle-lane barrier participation

With `HD_BLKS=5` output tiles per row but 8 threads available, 3 threads have
no S@V work for a given tile but must still execute the workgroup `barrier()`
call — a barrier is not optional even for lanes with nothing to do; skipping
it for "idle" lanes would deadlock the threads that do have work.

### Hardware zero-fill exploitation for padded head_dim

Rather than writing explicit code to zero the padded columns 72..80, this
kernel configures the LSC 2D block-load's **pitch** to the real 72-wide
row stride — the hardware then zero-fills the padded columns automatically
as a side effect of the pitch mismatch, with no extra instructions. Combined
with height-clamped OOB-row dropping on the store path (for the ragged final
Q-tile, when P isn't an exact multiple of the tile size), this avoids two
separate categories of boundary-handling code that a naive port would need.

**Generalizable takeaway**: when porting a fixed-head_dim SDP kernel to a
different head_dim that doesn't divide evenly into hardware-friendly tile
sizes, check whether the load/store hardware's own pitch/stride
configuration can absorb the padding for free before writing explicit
zero-fill or bounds-check code.

---

## 2. TriAttention: a KV-cache eviction scorer, not an attention mechanism

`triattention_ffi.cpp`/`triattention_kernel.cpp` computes a frequency-domain
trigonometric relevance score per cached KV token, used to decide which
tokens to evict from a KV cache (cites arxiv.org/abs/2604.04921). Despite the
name, it contains:

- **No Q/K/V GEMM, no softmax, no DPAS at all.**
- A `Q_mean * conj(K_rot)` complex product per cached token, amplitude/phase
  extraction from that product, and a custom polynomial `fast_cos` swept
  across candidate relative-position "offsets" to produce a per-token
  importance score.
- Scalar-per-lane math wrapped in `simd<>` containers (not real SIMD
  parallelism at the reduction level), no SLM at all.
- Its own header comments explicitly flag unimplemented "Optimization
  Opportunities" TODOs — this is, by its own admission, the least-optimized
  kernel in the whole production sycl/ directory.

**Do not use this file as a reference for attention-kernel structure** — if a
design_agent proposal references "triattention" expecting SDP-like
structure (QK^T, softmax, S@V), that's a naming-collision error; redirect to
`sdp-paged-decode-prefill-cascade` or the ViT kernel above instead. This file
is useful only as a worked example of a *different* operation class
(per-token importance scoring for cache eviction), and mainly as a contrast
case for what genuinely unoptimized kernel code looks like next to the
heavily-tuned attention/GEMM/GEMV files elsewhere in the same codebase.

---

## Cross-references

- `sdp-paged-decode-prefill-cascade` — causal/decode-focused SDP patterns;
  read that skill (not this one) for paged-KV decode, cascade, or
  multi-query batched decode kernels.
- `cross-arch-hw-optimization-patterns` section 2 — the general LSC-2D-load /
  hardware-zero-fill and memory-access patterns this file's padding trick is
  an instance of.
