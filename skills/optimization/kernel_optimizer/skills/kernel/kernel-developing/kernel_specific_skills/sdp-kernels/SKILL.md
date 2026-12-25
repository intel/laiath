---
name: sdp-kernels
description: Use this skill when writing, optimizing, benchmarking, or debugging Flash Attention SDP kernels (prefill full-dense or decode full-dense) on Intel Xe2 (Lunar Lake/LNL, Battlemage/BMG) or Xe3 (Panther Lake/PTL, Panther Lake-H/PTLH) GPUs using SYCL ESIMD. Covers the complete optimization journey from scalar loops to DPAS, GQA layout, two-phase decode, perf testing methodology, and the cross-platform hardware constraints that govern all of them. Per-platform measured numbers (SLM/L3 sizes, clocks, peaks) come from the resolved skills/HW/<platform>/SKILL.md, never from this file.
---

# ESIMD Flash Attention — SDP Prefill & Decode (Full Dense)

Specialized knowledge for GQA flash attention on Intel Xe2 (LNL/BMG) and Xe3 (PTL/PTLH). The SDP structure, GQA layout, two-phase decode, DPAS/VNNI contracts, and testing methodology below are cross-platform (the Xe3 skill set confirms the Xe2 SD=8/RC=8 DPAS convention applies unchanged on Xe3); only the per-platform measured numbers differ, and those come from the resolved `skills/HW/<platform>/SKILL.md`. Reference files hold detail; this file holds critical rules and workflow.

---

## Quick-Reference Rules (must follow every time)

### Hardware limits
- **Max WG threads = 32** when `doubleGRF` is on. Never set nd_range WG size > 32. (Per-platform GRF/SLM/L3 numbers live in the resolved `skills/HW/<platform>/SKILL.md` — `references/hardware-constraints.md` holds the cross-platform rules plus the BMG worked example.)
- **Always compile with `doubleGRF`** — mandatory for SDP tile sizes. Do not remove.
- **Barriers**: every thread in WG must execute the same number of `barrier()` calls. Unequal counts = GPU hang (silent, infinite stall). See `references/hardware-constraints.md`.

### Inner-loop rules
- **No `if`, no `?:`** inside the KV iteration loop body. Move all runtime conditionals to host.
- **Pre-compute loop counts on host** (e.g. causal `kvSeqOutLoopCount` based on max q-pos in WG).
- **Use `index +=` increments** — never recompute full coordinate expressions each iteration.
- **More XVE + XMX parallelism lowers frequency** — minimize XVE ops in hot loop.
- **Separate last iteration** from main loop to handle boundary masking without branches.

### API namespace
- Use `sycl::ext::intel::experimental::esimd` for `lsc_load_2d`, `lsc_prefetch_2d`, `config_2d_mem_access`.
- Use `sycl::ext::intel::esimd::xmx::dpas` for DPAS.
- Use `sycl::ext::intel::esimd::block_load<T,N>` for 1D contiguous loads.
- See `references/lsc-memory-ops.md` for full API.

### Scale ownership — check before writing ANY test/probe harness
- Every asset in this skill's table **self-scales**: `attnScoreMul =
  (1/sqrt(HD)) * log2e` is baked into the kernel, applied to the raw
  QK^T score. Feed these kernels **RAW Q** — do not pre-scale it on the
  host, and do not scale it again anywhere else.
- `normAlpha` is a **per-(head,dim) float array** (`[headQ, HD]`), not a
  scalar — for ops with no extra per-channel scale, pass an array of all
  `1.0f`, not a single float `1.0f` reused everywhere.
- Getting this wrong (e.g. host-prescaling Q by `1/sqrt(HD)` in ADDITION
  to the kernel's own scaling) divides scores by `HD` instead of
  `sqrt(HD)`, collapsing softmax toward uniform — this manufactures a
  "wrong output" verdict on a correct kernel and was mistaken for a
  second, independent correctness bug in a past debugging session before
  being traced back to double-scaling.

### DPAS / VNNI
- DPAS signature: `dpas<8, 8>(acc, B_vnni, A_rowmaj)` — B first, A second.
- For S×V: softmax weights must be VNNI-packed (interleave pairs of fp16 before DPAS).
- Use `exp2()` with `attnScoreMul = (1/sqrt(HD)) * log2e` — faster than `exp()`.
- See `references/kernel-patterns.md`.

### kv_len alignment
- **kv_len does NOT need to be chunk_size-aligned.** Use `valid_t` clamping:
  ```cpp
  int valid_t = min(sp_blk_size, max(0, kv_len - kvLogicalOffset));
  for (int t = 0; t < valid_t; t++) { ... }
  ```
- Use **ceiling** division: `chunk_num = (kv_len + chunk_size - 1) / chunk_size`.

### GQA layout
- Q: `[q_len, headQ, HD]` — stride between tokens: `headQ * HD * sizeof(fp16)`
- K/V: `[kv_len, headKv, HD]` — stride: `headKv * HD * sizeof(fp16)`
- Decode Q: `[headQ, HD]` (single token)
- `group_size = headQ / headKv`; each kv_head serves group_size q_heads.

### Two prefill thread-tile patterns — PICK BY group_size, don't default to one

Prefill kernels in this skill's assets use one of two thread-tile shapes.
**They are not interchangeable, and neither is a strict upgrade of the
other** — picking the wrong one for your `group_size` either can't express
the GQA mapping at all, or leaves bandwidth on the table. See
`references/thread-tile-patterns.md` for the full derivation, the exact
bug each wrong choice produces, and validated numbers.

| | **Pattern A** — 1 query × 16 heads/thread | **Pattern B** — 16 queries × 1 head/thread |
|---|---|---|
| Asset | `flash.attn.b.mha128.gqa.precomputed.h` | `flash.attn.b.mha128.h` (headQ==headKv only) / `gqa_transposed.h` (generalized, any ratio) |
| Requires | **`group_size == 16` EXACTLY** — the "16" in the tile *is* the group size, hardcoded | any `group_size` (1, 2, 4, 8, 16, ...) — the "16" is just query-tile granularity, unrelated to the ratio |
| KV bandwidth | best possible: 1 KV load shared across all `group_size=16` Q-heads | `group_size`x redundant KV reads (each Q-head-workgroup in the group re-reads independently) |
| Causal mask lanes mean | 16 heads (same query) — boundary is IDENTICAL across all 16 lanes | 16 queries (same head) — boundary is DISTINCT per lane (`history+qpos+lane`) |
| Validated roofline (32K causal, flat 135TF) | 80.9% at 32:2 (native group_size=16) | 75.4-75.5% at 32:8 (group_size=4), contiguous and paged |
| If you use it at the wrong ratio | **silently WRONG output** (~99% mismatch) — heads spill across kv-group boundaries, not a crash, not a perf issue | works correctly at any ratio, just leaves the `group_size`x KV-bandwidth gap unaddressed (still often 70-80% roofline) |

**Decision rule**: `group_size == 16` → Pattern A. Any other `group_size`
→ Pattern B (`gqa_transposed.h`/`gqa_transposed_paged.h` for the
already-generalized, paged-KV-capable version). Do NOT try to "fix"
Pattern A for a different ratio by changing `groupSize` in its formula —
every other `16` in that kernel's tile/softmax/output code assumes the
same value; only Pattern B's shape is ratio-agnostic by construction.

### Performance testing
- **Cache-bust** (N_BUF=4) for memory-bound kernels (decode, mask_convert) — rotate buffer sets every iteration.
- **Warmup**: 5 iters minimum; 20 preferred for stable frequency.
- **Iteration count**: 100 iters minimum; 1000 for compute-bound kernels.
- **Random non-zero init** — avoid all-zero inputs (hide NaN bugs, unrealistic cache perf).
- See `references/perf-testing.md`.

### Correctness testing
- Check **NaN count** before computing max_diff (NaN denominator silently passes threshold).
- Common NaN source: `fp32SoftMaxTemp` (softmax denominator) → 0 when all scores are -inf.
- CPU reference threshold: `thresh = (scale <= 0.1f) ? 0.1f : scale * 1.5f`.
- See `references/correctness-testing.md`.

### Compile command
```bash
icpx <src>.cpp -o <out>.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device <ptl|bmg> -options -doubleGRF" -O3
```
- `<ptl|bmg>` follows the resolved platform (`ptl` for Xe3-PTL contracts, `bmg` for Xe2-BMG) — never hardcode a device target.
- Do **not** use `-doubleGRF` as a top-level flag — it must be inside `-Xs "..."`.
- Spill warning `warning: ... spilled ... bytes` → reduce tile sizes.

### SPIR-V linker errors
- Cause: runtime `if` in kernel that can be moved to host.
- Fix: `if constexpr` (template param) or dispatch multiple template instantiations from host.

---

## Workflow

1. **Write kernel** following inner-loop rules above.
2. **Compile** — check for spill warnings. Any spill > 0 causes significant regression.
3. **Correctness test** at small sizes (q=512, kv=1024). Check NaN. Check max_diff.
4. **Corner cases**: q not 16-aligned, kv not chunk-aligned, kv not 8-aligned, kv < chunk_size.
5. **Benchmark** at production sizes with 5 warmup + 100 iters, N_BUF=4 for BW-bound.
6. **Iterate**: reduce XVE ops, verify barrier symmetry, check frequency stability.

---

## Assets (ready to compile)

```bash
icpx <file>.cpp -o <file>.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device <ptl|bmg> -options -doubleGRF" -O3
```

| Asset | Purpose | Pattern | GQA ratio | Perf |
|-------|---------|---------|-----------|------|
| `assets/flash.attn.b.mha128.gqa.precomputed.h` | **Production prefill**, causal/non-causal template | A: 1 query × 16 heads/thread | `group_size==16` ONLY (e.g. 32:2) | 83–86% roofline |
| `assets/decode_sdp_gqa.h` | **Production decode** full-dense, two-phase | (decode-specific, not A/B) | any (Q_HEAD_PER_T param) | 65–78% roofline |
| `assets/flash.attn.b.mha128.h` | Ships with headQ==headKv; shape generalizes to any ratio (see `gqa_transposed.h`) — NOT "legacy", just a narrower config of a general pattern | B: 16 queries × 1 head/thread | any (ships at 1:1) | ~60% roofline at 1:1 |
| `assets/gqa_transposed.h` | **Pattern B generalized to real GQA** — validated fix for group_size≠16 (e.g. 32:8) | B, GQA-generalized | any ratio | 75.4% roofline (32:8, causal, 32K, contiguous) |
| `assets/gqa_transposed_paged.h` | Same as above + `page_size=64` paged KV (base-address-only addressing) | B, GQA-generalized, paged | any ratio | 75.5% roofline — paging costs nothing |
| `assets/sdp_perf_all.cpp` | **Unified perf test** — all 5 kernels, sections 1–5 | — | — | run directly |
| `assets/sdp_correctness_all.cpp` | **Unified correctness** — 86 test cases, 6 sections | — | — | run directly |

Expected: `sdp_correctness_all.exe` → `86/86 PASSED -- ALL PASSED`

---

## Related Skills

| Skill | When to use |
|-------|------------|
| `sdp-bf16` | BF16 and bf16io (hybrid) flash attention kernels — bf16 ALU limits, V conversion interleaving, mixed-precision strategies |
| `xe2-kernel-testing` | General correctness/perf testing patterns for any Xe2 ESIMD kernel |
| `sycl-esimd-build` | Compilation flags, doubleGRF, spill detection |
| `sycl-tla-sdp-prefill` | The sycl-tla (CUTLASS-for-SYCL) prefill SDP equivalent, used when the contract's backend is `sycl-tla`; includes B70 head-to-head numbers vs these ESIMD kernels |

---

## Reference files

| File | Contents |
|------|----------|
| `references/thread-tile-patterns.md` | **Read before choosing a prefill kernel** — the two thread-tile patterns (1q×16h vs 16q×1h), which `group_size` each is valid for, and why picking wrong is a silent-wrong-answer bug, not a crash |
| `references/hardware-constraints.md` | Cross-platform WG/GRF/barrier/frequency limits (+ BMG worked example; per-platform numbers from `skills/HW/<platform>/`) |
| `references/kernel-patterns.md` | DPAS tile layout, VNNI packing, online softmax, SLM ping-pong, coord patterns |
| `references/lsc-memory-ops.md` | Full LSC API: `lsc_load_2d`, `lsc_prefetch_2d`, `block_load`, `lsc_scatter`, cache hints |
| `references/perf-testing.md` | Cache-bust boilerplate, timing harness, random init, NaN check |
| `references/correctness-testing.md` | CPU reference pattern, thresholds, corner case list |
| `references/optimization-history.md` | Full story from 0.0004T scalar → 86% roofline DPAS |
| `references/code-index.md` | Per-file annotations, dispatch shapes, parameter summary |
