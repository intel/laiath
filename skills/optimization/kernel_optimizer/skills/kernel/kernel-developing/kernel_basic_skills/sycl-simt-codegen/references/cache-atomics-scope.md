# Cache hints, uncached loads, atomics and scopes in SYCL SIMT (Xe2)

## 1. Polling a flag written by another WG or another GPU

- **On this round's stack, `sycl::atomic_ref<...>::load()` is lowered to an `atomic_or` RMW** (a concrete ISA fact). In one in-kernel
  all-reduce: UC plain-load polling 15.66 µs vs atomic-load polling 32.45 µs (same mapping).
  Counter-example: converting *both* counters and payloads to explicit L1-UC loads gave 19.81 µs,
  slower than the tuned two-hop at 16.58 µs — RMW is not the only cost; measure the full protocol.
- **Use the explicit LSC builtin for UC loads** (e.g. `__builtin_IB_lsc_load_global_uint(ptr, 0, 2)`
  style, L1 uncached). `annotated_ptr` / property-based hints were lost after the pointer went
  through a generic address space in the full kernel: L1 served stale lines, a counter stalled at
  1–31 and the health check fired. The standalone probe (global AS) emitted `.uc.ca` and hid the bug.
- Epoch words written by a previous launch can be read with a plain L1-UC load once per WG and
  broadcast via SLM. Making every SG read the epoch itself (removing the SLM round trip and two WG
  barriers) was +0.55…+1.56 µs — 64 readers per WG instead of 1. *observation*

## 2. Activations and weights

- Leave the default cache policy on streamed activations: `.uc.ca` raised a stage from 9–11 µs to
  18–21 µs; default ≈ `.ca.ca`. *observation*
- **Superseded (2026-11-16)**: the old "Software L2 prefetch of weights did not help" refers only to
  the demand-stream baseline in `inflight-and-load-shape.md` §4. For the beneficial measurements in
  AR/handoff idle windows, see `sync-fences-polling.md` §6. The hint by itself guarantees neither
  overlap nor payload visibility.

## 3. Cross-GPU (P2P) mailboxes

- Layout matters more than atomic width: two atomic32 words in **AoS** order took 124.5 µs; the same
  bytes in **SoA** order 65.3 µs; one atomic64 66.1 µs. Keep tag words and data words contiguous by kind.
- Sending with a plain store and receiving with an atomic (tag-checked) was faster than atomic send
  (59.4 vs 66.1 µs; in a packed variant 10.8–11.0 vs 16 µs); an explicit-UC receive was slower (20 µs).
- BMG P2P exposes access but **not peer atomics** (L0 P2P flags=1 across cards): no atomic RMW on
  peer memory. Remote writes are plain stores or relaxed `atomic_ref` *stores* (the reference
  protocol's `mb_send`); RMWs/polling (system scope where another device writes the word) run only on
  the receiver's *local* mailbox. Keep counters/health on device scope. More: `sync-fences-polling.md` §5.
- Details and the fan-out scaling law: `kernel_specific_skills/sycl-persistent-decode-layer/references/in-kernel-allreduce.md`.

## 4. Every wait must be bounded

Every flag/tag/counter wait needs a threshold and a sticky diagnostic. Distinguish "report after the
threshold and keep waiting" from "guaranteed exit after a coordinated abort". **Correction
(2026-11-16)**: the former does not guarantee that the kernel exits within the bound, so not every
bounded diagnostic can be reported as bounded completion. Never consume data that has not arrived
after a timeout. Check the actual contract separately for tag wraparound, alternating phases, a
delayed rank, changing payloads and fault injection; see the mono math/sync contract linked from
`sync-fences-polling.md` §3.
