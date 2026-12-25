# Weights shared with the framework: layout changes under a megakernel, and reading Layout-B

A megakernel usually reads the framework's own weight tensors in place (no second copy: a 35B MoE
at TP2 has ~15 GiB of routed experts a rank). That makes the weight **layout** part of the
contract with every other kernel library that touches the same tensors. This page is the case
where that contract broke, how it was fixed, and how to read the new layout at full speed.

Case: Qwen3.5 / Qwen3.6 MoE decode monokernels in sgl-kernel-xpu (`--enable-xpu-monokernel` in
SGLang), 2×Arc Pro B70, TP2, block-FP8 (128×128) experts, oneAPI 2026.1 / IGC 2.38, 2026-12.
Public references (github.com/sgl-project/sgl-kernel-xpu): PR #643 (the layout change), issue #669
(the regression), PR #671 (the fix this page describes).

## 1. The trap: in-place relayout keeps the pointer

- **Symptom.** With the monokernels on, GSM8K drops from 196/200 to 1/200; outputs repeat the
  question or one number until the token limit. Monokernels off: correct. Same at concurrency 1,
  with and without MTP. No error, no NaN, no warning; both ranks log that the monokernels run.
  `--moe-runner-backend=triton` (does not call the library's `fused_experts`) also hides it.
- **Cause.** The kernel library's Xe2 MoE GEMM switched to "Layout-B" and its `fused_experts`
  converts `w13` / `w2` **in place at its first call**: the data is transposed and
  `w.set_(storage, offset, (E, N, K), (N*K, 1, N))` keeps the same storage and `data_ptr()`
  (or, when the storage is shared, rebinds `w.data` to a new buffer). The megakernel had checked
  `is_contiguous()` and cached raw pointers when its descriptor was built, before the first
  prefill. After the first prefill ran the standard MoE, every decode step read the transposed
  bytes as `[E][N][K]`. Every MoE layer (and the MTP drafter's layer) was wrong; attention, GDN,
  shared expert and router were fine, which is why the output is fluent garbage, not NaN.
- **Why tests missed it.** The kernel's own tests build weights and call the megakernel directly;
  nothing runs the library's standard MoE on the same tensors first. The end-to-end test that
  would catch it was run with the previous kernel release.

**Rules** (they apply to any tensor a megakernel shares with a framework kernel: experts, KV
caches, conv / SSM states, scales):

1. **Fix the layout yourself before taking pointers.** Call the library's own prepare hook
   (here `sgl_kernel.prepare_moe_weights(w13, w2, use_fp8_w8a8=True)`) when the descriptor is
   built. It is idempotent, so the standard path's later conversion becomes a no-op, and both
   paths read one copy.
2. **Check strides, not `is_contiguous()`.** Accept exactly one layout (here `stride == (N*K, 1,
   N)`, `data_ptr % 64 == 0`) and fail with a message that names the prepare hook. A contiguity
   check passes on the old layout and says nothing about what another kernel does later.
3. **A cached raw pointer is a promise about the bytes behind it.** If any other code may mutate
   or rebind the tensor after the descriptor is built (lazy conversion, `.data =` rebinding,
   weight reload), either own the conversion (rule 1) or re-validate strides and `data_ptr()`
   before use. Nothing may change under a captured graph either
   ([toolchain-and-integration-traps.md](toolchain-and-integration-traps.md), second family).
4. **Test the shared path, not just the kernel.** One test must run the framework's standard op
   on the same tensors *before* the megakernel, and the release E2E (GSM8K, acceptance length)
   must run with the kernel library version that ships.

## 2. Reading Layout-B: same registers, different load

Layout-B stores an expert's `[N][K]` matrix as K rows of N bytes (N contiguous), which is the
DPAS B-operand order. The decode kernels kept their compute unchanged by loading the **same
register contents** as before: lane = output row n, 16 consecutive K bytes per `uint4`.

The Xe2 2D block load with the 8-bit VNNI transform does exactly that:

```cpp
// 16 columns n0 + lane x 32 K rows k0 .. +31 of a [K rows][pitch = N bytes] fp8 matrix.
// Result dword i of a lane = K rows 4i .. 4i+3 of its column (byte j = row 4i + j):
// the same bytes as two 16-B loads of row n in the [N][K] layout.
v8u r = __builtin_IB_subgroup_block_read_flat_transform_u8_k32(
    (intptr_t)base, /*width-1*/ N - 1, /*height-1*/ K - 1, /*pitch-1*/ N - 1, v2i{n0, k0});
```

`..._k32v2` (16 dwords: two adjacent 16-column tiles) and `..._k32v4` (32 dwords: four tiles, a
whole 64-B line of each K row) load wider blocks; tile t occupies dwords 8t .. 8t+7. Helpers with
the declarations: [../assets/layout_b/layout_b_loads.hpp](../assets/layout_b/layout_b_loads.hpp).
Requirements used: base 64-B aligned (the library's Layout-B allocator guarantees it; check it in
the descriptor), pitch = N bytes (512 or 2048 here), x offset a multiple of 4 bytes.

Since the registers are unchanged, `fp8x2_lo/hi` conversion, the permuted activations and the
DPAS calls of the batched paths stay as they were; only the address code changes. The scale
tables (`[E][N/128][K/128]`) do not change with the weight layout.

## 3. Performance: read whole 64-B lines per work-group

Plain bandwidth probe first ([../assets/layout_b/layout_probe.cpp](../assets/layout_b/layout_probe.cpp),
B70 card 0, random incompressible weights, 160 layers × 8 experts, one row, the monokernel's
32 WG × 32 SG split):

| read pattern | GB/s | µs per layer |
|---|---|---|
| [N][K], lane reads 16 B chunks of a row (the old kernel's pattern) | 523–534 | 23.5–24.0 |
| Layout-B, lane reads 16 B of a K row, 64 B per K row per WG | 603 | 20.9 |

So Layout-B is not slower in principle at M = 1. A first constant-filled run gave 653 / 890 GB/s,
above the 608 GB/s peak: memset data compresses (see `skills/HW/bmg-b70/SKILL.md`).

Monokernel, per-layer device time against the old-layout release (bf16; fp16 within the same
range), rows 2/4/8 = batched decode (the spec-decode verify kernels share this MoE code):

| step | batched gate/up and down tiling | worst rows 2/4/8 | rows 1 |
|---|---|---|---|
| 1 | one `k32` load per 16-column tile (16 B of each K row) | +10.5% | +2.9% |
| 2 | `k32v2`: both 16-column tiles of a task in one load (32 B a K row) | +5.0% | +2.6% |
| 3 | step 2 + down projection as `k32v4` blocks (64 cols × 32 K) | GDN +11.3% | — (reverted) |
| 4 | step 2 for down; gate/up tasks of 64 columns (`k32v4`, a whole line), K split in two rounds inside the WG | −2.6 … +2.5% | +2.5% |

What made the difference (step 1 → 4): in step 1 a batched gate/up task covered 32 columns, so
the other half of every 64-B line belonged to the neighbouring task on **another WG**: each line
was fetched into two Xe cores' L1, and each K row cost a 16-B send. Making one task own the whole
line (64 columns) and splitting K into two rounds inside the WG kept the registers per SG
unchanged (4 tiles × 64 K = 16 `uint4`), kept the WGs' task counts within one task of each other,
and removed the remaining loss. The single-row path (16 columns per SG, the 4 SGs of a line in
one WG, K split in quarters across SGs and summed in SLM) was within 3% from the start.

Negative result kept: step 3 (down projection with full-line `k32v4` blocks of 32 K instead of
two `k32v2` of 64 K) was slower (GDN rows 4 +11.3% vs +4.5%) although it reads the same bytes in
fewer sends; it was reverted and not root-caused. Measure each stage separately.

End to end (SGLang, TP2): GSM8K back to the base level (0.9575 / 0.9650 for MTP off / k=3, base
0.9625 / 0.9650), TPOT MTP off within -0.5 … +2.8% of the old-layout release. One trap there: the
MTP k=3 TPOT cells of the CI (first 3 prompts, greedy) showed +6.2% / +4.9%, reproducible to 0.1%.
The new tiling changes the fp32 summation order, so greedy outputs diverge after some tokens, and
with MTP TPOT = step time / accepted tokens, so a different token stream means a different TPOT.
The step time from the server log (accept length / throughput) was unchanged (11.64 vs 11.63 ms),
and over all 32 prompts of the set TPOT was -1.1% / -0.1%. When a change alters the numerics,
compare spec-decode TPOT over many prompts and check the step time, not a few-prompt median.

## 4. Checklist for a megakernel on library-owned weights

- [ ] The descriptor builder calls the library's prepare / relayout hook first and keeps the
      tensors (not copies) alive with the descriptor.
- [ ] The C++ side checks dtype, shape, **all strides** and alignment, and its message names the hook.
- [ ] A test converts through the hook and checks values (`view(torch.uint8)` equality), that a
      second call keeps `data_ptr()`, and that the other layout is refused.
- [ ] A test or the E2E runs the library's standard op on the same tensors before the megakernel.
- [ ] Wide loads: one WG (better one SG) owns whole 64-B lines of each row it reads; compare
      against the previous layout per cell, rows 1/2/4/8, both dtypes.
- [ ] If the change alters the summation order, compare MTP / spec-decode TPOT over many prompts
      (or the step time), not a few greedy prompts whose token streams now differ.
