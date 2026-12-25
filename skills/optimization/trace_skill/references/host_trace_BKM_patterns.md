# Host Trace BKM — Detailed Overhead Patterns & Copy-Paste Prompt Catalog

Companion reference for [`../host_trace_BKM.md`](../host_trace_BKM.md). Contains full user prompts and session evidence for the 4 canonical host-overhead patterns (§§ 3.1–3.4) and the copy-paste prompt catalog (§§ 5.1–5.4).

---

## 3 — Common host overhead patterns + fixes (Full Details)

### 3.1 Redundant H↔D syncs (most common, violates invariant I2)

**Symptom**: host wait appears > 1 time per decode round in trace (theoretically only the trailing 4-byte argmax D→H is allowed).

```text
Trace shows <N> H↔D syncs per decode round, violating invariant I2
(only 1 D→H argmax per step).

Audit each sync:
- D→H: does host really need this value? (Often only used for log /
  next-step shape — can stay on device.)
- H→D: are we transferring the same constant every step? (Should be
  pushed to device once.)
- q.wait(): forced wait after some kernel? Why?

Give a fix per item: (a) delete (b) move to prefill (c) device-side compute.

After the fix, re-test with LAIATH_TRACE_KERNELS=1; wall-clock must drop.
```

> Real-world evidence: `"the host sync must be removed, I don't think such copy need host side wait. why have 60 memcpys? explain to me before trying"`

---

### 3.2 GDN / conv1d with multiple D→H state backups

**Symptom**: rollback / re-verify path calls `gdn_save_conv_state` + `gdn_state.copy_to_host` + `conv_state_new.copy_to_host`, each tens of MB; host drags hundreds of ms.

```text
Suspect GDN save-states host copy drags verify. Add timestamps at:
1. gdn_save_conv_state
2. buf.gdn_state.copy_to_host
3. buf.conv_state_new.copy_to_host

Run 1 iter, see which is slowest.

If it's copy_to_host: switch to D→D snapshot (see GpuSessionCache D→D clone
— keeps everything on device).
```

> Real-world evidence: `"add D→H timing around gdn_save_conv_state + buf.gdn_state.copy_to_host + buf.conv_state_new.copy_to_host to see if those 3 D→H's eat the 920ms"`

---

### 3.3 Per-matmul malloc / per-token reallocation

**Symptom**: trace shows host alloc count = thousands per iter (one per matmul) instead of dozens.

```text
Suspect per-matmul malloc. Please:
1. Add an alloc_count counter, reset after warmup, count 1-iter alloc calls.
2. List top 5 most-frequent alloc stacks (Backtrace::capture).
3. Move pool-able buffers to startup pre-allocation.
```

---

### 3.4 K-quant implicit footprint amplification (page table thrashing)

**Symptom**: device time matches, but K-quant decode wall-clock is 20–40% slower than Q4_0 due to extra sub-block scale buffers + strides triggering TLB misses, page faults, and OS page reclamation under low system RAM.

```text
K-quant decode wall-clock lags Q4_0 but device time matches. Suspect
host-side memory footprint:

1. Capture once with VTune CPU thread on L0 driver.
2. Sample working set with GetProcessMemoryInfo before / after; dump
   pre/post-prefill.
3. Check whether page fault / VirtualAlloc call frequency rose noticeably.

Notes:
- The probe must be lightweight (don't call GetProcessMemoryInfo in
  a loop); only sample once each at: before-warmup, decode-start, decode-end.
- 2 iter + 20s cooldown is enough; don't waste time with 3 iter.
```

---

### 3.5 Per-request chunk scratch re-allocation (spare-scratch gate unreachable for the arch)

**Symptom**: the first prefill chunk of every request is ~100 ms slower than the second; GPU timeline shows a
long idle before the first chunk's kernels. Seen on MiniCPM5-2B (llama arch, dense), Arc Pro B65, prefill of
8145 tokens at chunk 4096: `take_or_alloc_chunk_scratch -> ScratchBuffers::alloc_soa` took 99.5-101 ms on chunk 1
of every request, 0 ms on chunk 2 (timer-confirmed).

**Cause**: the chunk scratch is released at the prefill-to-decode transition and the spare-scratch offer keeps it
only when `dgpu_tiers_active()`, which is set only for MoE models, so the dense path never reused it.

**Fix** (measured, uncommitted at the time): a process-wide keep flag set by the arch's prefill path, the offer
gate becomes `dgpu_tiers_active() || keep`, and the alloc closure tries the spare first. Result on the B65:
about 6,860 -> 7,710 tok/s (+11%, window -130 ms), greedy text and top-8 logprobs bit-identical. Cost: about
+1 GB GPU memory held between requests (decode 2.18 -> 3.17 GB, peak unchanged 3.19 GB) - a residency decision.

```text
Prefill chunk 1 is ~100 ms slower than chunk 2 on every request. Please:
1. Time the scratch alloc call of each chunk (Instant::now around it, q.wait first).
2. Read the spare-scratch offer gate and check it is reachable for THIS arch (not only for MoE / tiered models).
3. If not, reuse the spare for this arch and report the extra resident GPU memory between requests.
```
Lesson: before copying another arch's reuse path, check that its gate is reachable for the arch at hand.

**Rule (R, reproduced on a second model)**: Qwen4-35B-A3B (`qwen4moe`, MoE), Arc Pro B70, 4K prefill:
per-request scratch allocation ~103 ms; process-wide scratch reuse took the prefill 1155 -> 1033 ms. Treat
per-request scratch allocation as a prefill bug on every arch: check the spare is kept and reused first.

---

### 3.6 Decode host-submit bound on a fast dGPU (same build device bound on an iGPU)

**Symptom**: decode at short context is far under its bandwidth roofline while the kernels look fine.
MiniCPM5-2B decode at ctx 1024: on the Arc Pro B65, 717 kernel launches per token at 16-17 us each = 12.3 ms of a
13.8 ms step (73.1 tok/s, 18.5% of the bound); on a PTL iGPU the same build is device bound (device time 19.6 ms
per step vs 19.5 ms wall), because the slower GPU hides the same launch count behind device time.

**Check first**: compare device time per step with wall time per step. Wall >> device = launch / submit bound:
fewer launches (fusion, graph replay, batching small kernels) before any kernel tuning. A kernel win cannot show
on a launch-bound step.

---

### 3.7 CPU-side embedding lookup and request overhead outside the chunk timers

**Symptom**: request window longer than the sum of chunk walls. MiniCPM5-2B on the B65: `embed_lookup` on the CPU
~13 ms (chunk 1) / ~8 ms (chunk 2) plus a 3.3 ms hidden upload and 42-43 tiny copies at chunk start; outside the
chunk timers ~41 ms per request (radix mid-prefill insert ~18 ms, memtrace leak warnings ~16 ms). Not fixed at
the time; listed so a profile of another arch checks these first.

---

### 3.8 Prefill zero state as a host upload (use a device memset)

**Symptom**: idle GPU before layer 0 of a cold request; a large blocking H2D of zeros. Qwen4-35B-A3B on B70:
the cold GDN recurrent + conv state was built on the host and uploaded (63 MB, 26 ms); a device memset
(`laiath_zero`) took the 4K prefill 432 -> 416 ms. Same for a zero PLE conv state (0.45 -> 0.40 ms; the rest is
the allocation). A host-side "is the state all zero" scan over fresh vectors cost 0.58-0.78 ms and was mostly
page faults, not the loop (a vectorised OR-of-bits check only reached 0.58).

### 3.9 Per-request large device allocations (arena + views)

**Symptom**: host time in `gpu.alloc` per request (GDN arena 7 ms; per-FA-layer block-table buffers ~0.75 ms).
**Fix**: one arena allocated once, kept between requests, and views into it (`borrow_bytes`-style), reused
across requests: GDN arena reuse 416 -> 409 ms; block-table arena `[pf_pre]` 3.0-3.5 -> 1.3-1.8 ms.
**Trap**: the view stride must keep the kernels' alignment. A block-table arena with an unaligned per-rank
stride broke decode (`idx_attn_decode` rc -4); rounding the stride up to 16 entries fixed it. Run the
decode quality check after every arena change, not only prefill.

### 3.10 Pageable H2D of gathered rows (gather straight into pinned memory)

**Symptom**: 1.4-3.7 ms stalls in layer 0 on blocking copies from pageable host memory (PLE rows, embedding
rows). **Fix**: the host gathers the rows directly into pinned host buffers kept between requests and issues
async copies (`LAIATH_Q4M_PF_PIN`). Upload only what the device needs: packed quantized rows plus a
device dequant instead of host-dequantized f32 (PLE 21 -> 2.9 MB per 4K chunk; host f64 dequant of the
embedding cost up to +100 ms when the CPU was loaded).
**WAR rule** (write it on the buffer's struct field): a reused pinned buffer may be rewritten only after the
device has consumed the previous copy; here the next write comes after the next chunk's blocking positions
upload, which orders it.

### 3.11 "Looks like a host loop" — time it first

Before rewriting host code, time it with fine `LAIATH_PF_LAYER_TIMING` timers: on Qwen4 the first blocking
small table upload waited 0.86-2.8 ms, which was first-use residency of new allocations or queued work, not
the upload; the 4 GDN arena memsets were 0.16 ms in total. All measured pre-prefill items together were
~1.5 ms, inside the 5-rep noise, and were not pursued (estimate before fixing).

## 5 — Copy-Paste Prompt Templates (Full Catalog)

### 5.1 Switch to host trace (standard entry)

```text
Current verify wall-clock = <>ms, device sum = <>ms, gap = <>ms (>10%).
Switching to host trace (vtune-lite can't see this).

Steps:
1. Disable vtune-lite. Enable LAIATH_TRACE_KERNELS=1.
2. Run 1 warmup + 2 iter, 60s cooldown.
3. Produce .tree.txt; find top 5 host spans inside verify (excluding device).
4. Report: span name + wall-clock + call frequency + whether it runs on every token.

After the run, disable LAIATH_TRACE_KERNELS=1 (don't ship to mainline).
```

### 5.2 Surgical single-point sync localization

```text
.tree.txt shows <span_name> wall-clock = <>ms, with ~<N> kernel submits
inside. Add q.wait() + Instant::now() per submit, run 1 iter, find
slowest segment.

git checkout this file immediately after the run (probe too heavy to keep).
```

### 5.3 Host-overhead audit checklist

```text
Audit current decode_step_fast line-by-line:
1. Is each D→H copy necessary? Only the trailing 4-byte argmax is
   allowed; everything else should be D→D.
2. Is each H→D copy happening per step? Constants should be uploaded
   once during prefill.
3. For each q.wait(), explain why it's needed; remove every avoidable one.

List all calls violating invariant I2 + their fixes.
```

### 5.4 Cross-process / daemon scenarios

```text
Current is <vllm-xpu / sglang / daemon / Python framework> cross-process,
vtune-lite doesn't apply.

Use instead:
1. LAIATH_TRACE_KERNELS=1 (if LAIATH mainline applies)
2. VTune host thread (attach to L0 driver)
3. Per-process Instant::now() timestamps; align across processes via RDTSC

Don't try vtune-lite on multi-process — data missing / sync misaligned.
```
