# Wiring a TP kernel into a one-process-per-GPU serving engine

For integration_agent and anyone hooking a TP kernel (an in-kernel all-reduce, a TP
megakernel) into vLLM / SGLang on XPU. The golden ULT already proved the kernel across
processes with the same IPC mechanics ([harness.md](harness.md)); what remains is the engine's
side. Observation-graded unless stated: these come from our TP2 monokernel integrations (vLLM,
SGLang) and from one internal integration (case 3, `an internal-only file`).

## Cross-rank buffers

- Either Level Zero IPC (the ULT's recipe: `zeMemAllocDevice`, `zeMemGetIpcHandle`, fd over a
  Unix socket with SCM_RIGHTS, pid/fd rewrite in the handle, `zeMemOpenIpcHandle`) or the
  framework's symmetric memory (torch `symm_mem`, measured the same 5.9 us / 4.3 us / 14.6 GB/s
  as our IPC on B70; needs SYS_PTRACE in containers; its own device barrier wedged a B70 once --
  use only its buffers). The kernel only sees pointers; both work.
- Allocate, export and open BEFORE any graph capture, on the owner stream; refuse to do it while
  capturing (case 3 enforces this in code).
- Check the mapping with a device kernel, not a memcpy (a copy engine may not reach the peer
  mapping). A STORE round trip (peer writes a word, owner reads its own memory) is the check
  that matched our measurements; a load-based cookie check returned 0 through IPC on 59 while
  case 3 relies on it -- verify on the target box which one holds.

## Rank agreement

- Every setup step (config validation, native setup, weight binding, IPC allocation, socket
  setup, mapping) ends with an all-gather of each rank's error list and raises on any error: a
  one-sided failure otherwise deadlocks the first in-kernel all-reduce (case 3 `agree()`).
- The per-step dispatch decision (special kernel vs standard path) must be the same on every
  rank: decide from host-known shapes and metadata structure only (rows, prefill present,
  uniform spec width), never from data.

## Standard path stays

- Keep the standard kernels for every shape the TP kernel does not serve: prefill, mixed
  prefill+decode, rows above its maximum, piecewise graph modes. Config mismatches (TP size,
  dtype, model shape) fail loudly at startup; only per-step shape mismatches fall back.
- Verify (spec decode) is its own predicate with a uniform width; do not widen the plain-decode
  predicate to cover it.

## Graph capture

- No per-step host scalar: tags/epochs/launch counters in a device tensor advanced by the
  kernel. A host-computed value is recorded once and replays unchanged -- the oneCCL Arc
  all-reduce failed in XPU graphs exactly this way (keep its ARC path off, `CCL_..._ARC=0`).
- Metadata derived from per-step inputs (positions, slot mappings, block tables of draft
  steps) must be recomputed on device inside the graph; case 3's test poisons the outputs,
  replays, and compares with a fresh host build.

## Failure handling

- Sticky health word per rank, first failure wins: encode layer and wait site
  (`((layer+1)<<8) | point`). Copy it to pinned host asynchronously after sampled steps and
  all-reduce (MAX) it every N steps; on failure gather and decode both ranks' codes (the first
  failing rank and the waiting rank report different wait points).
- A failed run that killed spinning kernels may have reset a GPU: check the PCIe link before
  the next benchmark ([preflight.md](preflight.md)).

## End-to-end checks (the last gate)

Both ranks pass, outputs identical across ranks, no rank hangs, every declared output
(including in-place KV writes) matches; then accuracy (e.g. GSM8K) and TPOT A/B against the
standard path with short warm-up requests first.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
