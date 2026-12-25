# Moving per-step host work into SYCL kernels (decode metadata, sampling, n-gram)

Source: `csrc/qwen38/metadata_sycl.cpp`, `mamba_metadata_sycl.cpp`, `greedy_sycl.cpp`, `ngram.cpp`,
`torch_bindings.cpp` (copied in [`../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/`](../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/README.md)). Goal: everything a FULL-graph decode step needs is produced on
the device, with no host sync.

| work | SYCL design | result |
|---|---|---|
| batched metadata copies | one launch copies up to 32 fields; the copy plan is a by-value struct; one WG per field; vec4 path when 16 B aligned; alias checks before submit | replaces many tiny copies |
| Mamba/align block-table gather | index arithmetic + INT32 gather on device for M=1–8, extra=0–7; unsupported layouts return None before submit | graph-safe decode metadata |
| greedy argmax across TP ranks | each rank emits a 256 B packet (local max + global id); ranks gather packets, not logits; one SG32 does a max over `order32<<32 \| ~lane` (NaN first, ties → lower rank / lower token); int32 or int64 out; TP4/TP8 | no full-vocab gather |
| n-gram speculative lookup | device-side multi-head hash with `mul_hi` magic division by vocab size, EOS reset; table read **directly from pinned host USM** (zero copy), ≤8 chunks, 160 elements per SG | lookup ~50 µs |
| tensor-flag checks | one native call checks defined/conj/neg for all tensors | 24 tensors 6.72 → 3.87 µs; E2E 25.94 → 25.68 ms (−1%) |

Patterns worth reusing:
- **Order-preserving key packing** for argmax/top-k: map FP16/FP32 to an unsigned order key
  (negative → invert all bits, positive → flip sign bit, normalize ±0), pack `(key << idxbits) | (MAX − id)`
  and do a single `reduce_over_group(max)`. MoE top-k over 512 experts: 16 registers per lane of an SG32,
  one reduction per round, 3.93 µs vs 5.43 µs for a cached-chunk variant.
- **Device-side prefix scan instead of a host sync** for grouped GEMM: one WG does an int64
  `exclusive_scan_over_group` over 512 expert counts; grid uses a static upper bound
  `ceil(m/8) + E − 1`; each tile finds its expert by binary search; invalid counts write NaN.
- Validate these paths by graph replay with changed inputs (stale-value bugs only show up there).
- After mono's device work has been compressed, still check the in-order driver path of input H2D and
  the actual worker environment. Attribute environment gains and kernel gains independently; see
  [copy and run evidence](mono-host-copy-and-provenance.md).
