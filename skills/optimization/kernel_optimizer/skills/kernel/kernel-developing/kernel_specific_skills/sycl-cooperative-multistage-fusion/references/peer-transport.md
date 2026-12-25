# Push-based P2P transport for a custom TP4/TP8 decode all-reduce (SYCL)

Code: `csrc/qwen38/peer_sycl.cpp`, `peer_sycl_stage.h`, `peer_general*.{cpp,h}` (copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md)).
Protocol rules, TP2 measurements and a runnable two-GPU demo: [`../../in-kernel-p2p-allreduce/`](../../in-kernel-p2p-allreduce/SKILL.md).

## Design

- Each rank **pushes** its slice into a buffer on every peer (Level Zero IPC handles), then raises a
  flag on each peer. Buffers are double-buffered by epoch parity so two consecutive graph replays never
  overwrite each other.
- Before writing the flag: `lsc_fence.ugm.clean.sysrel`; after all flags are seen: `invalidate.sysacq`.
- Flags are written with volatile plain stores — L0 P2P on BMG grants read/write access but **no peer
  atomics** (checked at init: P2P property flags; refuse the path otherwise).
- The verified implementation of the fixed payload/epoch cohort does the corresponding system
  fence only in the WG leader (160 producers each doing fence/send took ~109 µs). It must also
  cover publication from the actual writer to the leader. Do not read this as "any number of
  writers need only a leader fence"; see the mono math/sync contract.
- Summation reproduces XCCL: starting rank rotates every 120 elements, FP16 accumulation step by step.
- Bounded waits with diagnostic status, never releasing (see `cooperative-launch-and-roles.md` §2).

## Result

M1 communication XCCL 15.9 → 11.8 µs; B1 TPOT 11.513 → 11.001 ms (−4.45%). Kept **opt-in, default off**
because full-model outputs differed from the XCCL path in end-to-end checks — a custom collective has to
match not just numerics of the sum but every side effect of the library it replaces.

## Related measurements

- Fan-out scaling of one-shot multi-peer writes, mailbox layout, packing: `sycl-persistent-decode-layer/references/in-kernel-allreduce.md`.
- Fusing peer communication with norm: 20.52 vs 16.16 µs separate — fusion lost.
- Sending DOWN in early chunks: 47.53 vs 40.64 µs — lost.

## TP2 one-shot custom all-reduce (`csrc/xpu/custom_ar/custom_ar.cpp`, copied in `../../sycl-persistent-decode-layer/assets/source/`)

- One 256-thread WG per 4 KB slot; epoch kept on the device (`own_epoch[w]`) so the launch needs no host
  arguments and is graph-capturable; data double-buffered by epoch parity; wait condition `>= e` (the peer
  may already be in e+1).
- Writer: data stores → system-scope release fence → leader writes the flag with a plain volatile store.
  Reader: leader spins (acquire) on its **local** flag. Each slot's flag owns a full 64 B line.
- 2026-11-16 supplement: the writer release and leader acquire above must cover the real
  writers and the other readers. A hand-off of global payload inside a WG cannot be replaced by
  an SLM barrier that covers only WorkgroupMemory; see
  [mono contract](../../sycl-persistent-decode-layer/references/mono-correctness-contract.md).
- Source-comment measurements (2× B70 across sockets): `atomic_ref::store` to peer memory ≈ 2 µs per WG and
  serialized; several flags in one 64 B line serialize ≈ 0.5 µs per WG; the fence itself is free.
- Both ranks add rank0 + rank1 in FP32 in the same order → bit-identical (tested bitwise against XCCL).
  Spin bound 2^30 then write an error word. IPC import modes raw / pidfd_getfd / fd replacement, cookie check.
- Uses `syclex::nd_launch` (no event): ~4 µs less host time than `queue::parallel_for`.
- Qwen4 TP2 (FP16, width 5120, incl. input copy/clone and consumer): custom 5.87 µs vs XCCL 10.91 µs; 129 ARs
  ⇒ ≤0.65 ms/token. TP=2 only, ≤1 MB (Python default cap 128 KB); not enabled globally. In-place XCCL alone:
  −1.30 ms graph-off, −0.01 ms graph-on.
