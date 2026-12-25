# Safety contract for SYCL ops called from vLLM (graph capture, streams, reloads)

Mined from `csrc/qwen38/*` (the files cited across these skills are copied in [`../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/`](../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/README.md)) and the public
[`moe_shared_fused_decode_xe2.cpp`](https://github.com/vllm-project/vllm-xpu-kernels/blob/fa29c975f7abda9b7c1affe27b7856559c687341/csrc/xpu/grouped_gemm/xe_2/moe_shared_fused_decode_xe2.cpp) (2026-10) and their review fixes. Each item fixed or prevents a real bug.

## 1. Validate everything, then submit; never fall back after submitting

- `try_*` entry points check device, dtype, shape, stride, alignment (2D block loads: 64 B base;
  some M2 paths 4 B), in-order queue, architecture (`intel_gpu_bmg_g31`, cached per device in a
  thread_local — cache only immutable capabilities), and aliasing **before the first submit**, and
  return `std::nullopt`/`None` so Python takes the old path.
- Mark the line in source: "validation boundary is above this line; never return false after it".
  After the first submit, errors propagate; no replay, no silent fallback (half the work may be queued).
- Export capability/ABI constants (`abi_version`, `*_abi_version`, `HC_PREFILL_MAX_M`, control words)
  so vLLM can decide before graph capture.

## 2. Alias checks by physical byte ranges

- Span = `data_ptr + Σ (size_i − 1) · stride_i · elem`; reject overlap write↔write and write↔read.
- If ATen's overlap check says TooHard, fall back to the whole storage range.
- Two independently wrapped tensors (e.g. via DLPack) can share an allocation — do not trust storage
  identity alone. Conversely, do **not** reject disjoint views of one flat storage (vLLM packs
  parameters that way; a too-strict check broke legal in-place use).

## 3. Lifetimes across multi-stage submits

`recordStream` every owner tensor **before the first submit**: if stage 3 fails to submit, stages 1–2
may still be running and unwinding must not free their memory. Pinned host tables need
`getHostAllocator(kXPU)->record_event`.

## 4. Workspaces

- Key scratch by **(device, stream, M[, width])** and publish a cache entry only after it is fully built.
  Bug fixed: keyed by M only, two streams with the same M shared one scratch buffer; a device switch
  could return a stale buffer.
- Size tile-maps by the real worst case: MoE tile-map capacity must be `M · topK` routed rows, not
  `min(R, E)` — one expert with several M-tiles overflowed.
- Grids rounded up (e.g. to 64) must guard the tail (`if (c >= K) return;`).
- Check int64 address-span overflow for head-count × stride products.

## 5. Reusing output slots without the GIL

A cached output slot is reusable only if its TensorImpl and storage have `use_count() == 1`; return a
`shallow_copy_and_detach` so a caller holding the result (or a view) bumps the count — no Python refcount
inspection needed.

## 6. Derived weights and reloads

- Converted weight copies (re-layout, scale fold) carry a snapshot: TensorImpl identity, data pointer,
  sizes/strides, **version counter**. Rebuild when any changes; clear the old witness before rebuilding
  so a half-failed conversion cannot look like a cache hit.
- `refresh_weights`: validate all live weights first, then `copy_` into the existing derived buffers —
  graph-captured addresses stay valid across layer-wise reload.

## 7. Trusted vs untrusted metadata ABIs

- Untrusted path: copy metadata to host and validate before launching state-mutating kernels.
- Trusted path (scheduler guarantees values): no copy, no sync, but shape/alias checks still run.
- Report device-side out-of-range without a host sync: `at::_assert_async`, or write NaN to outputs
  (MoE prefill with invalid counts).

## 8. FP8 E4M3 special encodings

0x7f / 0xff are NaN in E4M3 — an old decoder returned ±480. Fix with the carry trick
`nan = (mag + 0x00010001) & 0x00800080` (packed 2×16 bit) or an explicit 0x7e00; test all 256 encodings.

## 9. Tests that caught real bugs

- Independent CPU FP64/FP32 reference (not the old kernel). The reference itself can be wrong: BF16 huge
  logits underflow in softmax → several tied zeros; use raw-logit top-k as the reference.
- Graph: mutate inputs, weights, norm weights in place for 3 rounds, then replay; alternate M2–8 on one
  owner/stream (66 replays) and check earlier eager outputs were not overwritten.
- Non-default streams (distinct scratch per stream), reload-then-replay (addresses unchanged), lazy
  negative views, expanded workspaces, partial aliasing, mixed devices.
- Real inputs: dump layer inputs from an actual FULL-graph replay and compare bitwise (576 cases; exclude
  padding).
- The reference path itself diverged at token 67 in generation — a single GSM question flipping is not
  attributable to a kernel.

Mono has more specific contracts for packed weight arguments, direct-greedy eligibility, fresh-control
re-entry with a shared sticky health, and epoch wraparound; see the
[mono math/sync contract](../../../kernel_specific_skills/sycl-persistent-decode-layer/references/mono-correctness-contract.md).
Do not mistake a local diagnostic mirror assumed in some test for a guarantee of shared failure
propagation.
