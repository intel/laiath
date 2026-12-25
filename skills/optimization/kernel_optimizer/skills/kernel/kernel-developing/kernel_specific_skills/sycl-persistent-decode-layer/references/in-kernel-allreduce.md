# In-kernel cross-GPU all-reduce over P2P mailboxes (SYCL, 4×B70)

Conditions: 4× Arc Pro B70 on one Linux host (PCIe P2P via IPC-imported allocations), 32 WGs,
hidden size 2560 FP16 unless stated, 100/1000-iteration slope, 3 pairs × 4 ranks, every rank
checked bit-exact against an independent fixed-order oracle.

## 1. Fan-out law (the dominant fact)

| ranks resident | peers written per rank | µs (2560 cols) |
|---:|---:|---:|
| 2 (TP2, any of the 6 GPU pairs) | 1 | 3.8–4.3 |
| 4 | 1 | 4.01 |
| 4 | 2 | 28.36 |
| 4 | 3 | 66.15 |

- Local skeleton only (no peer messages) 0.25 µs; with a full grid 1.1 µs.
- Send-only (no receive) still ~70 µs; local-read-only 0.7 µs ⇒ the cost is in concurrent
  multi-peer remote writes / their convergence, not local polling.
- ~25 variants (atomic vs plain store, UC/cached receive, peer order, runtime loops, wider
  packets, address coloring, fences, relaxed vs release) did not remove it.
- **Consequence**: a TP2 one-shot design (4 µs) becomes ~66 µs at TP4. Budget per-AR cost from a
  TP4 measurement. This is a protocol-path property, *not* a proven hardware TP4 floor — a
  different microbenchmark reached 10.67 µs one-shot at TP4.

## 2. Protocols that are in production

| layer | protocol | µs |
|---|---|---:|
| GDN (1024 thr) | FP16 **two-hop** (pairwise exchange, 2 rounds), specialized | 15.19 |
| sparse-attention (512 thr) | canonical one-shot with explicit LSC UC loads | 8.6 |

Two-hop specialization −0.155 ms E2E; GDN one-shot +0.179 ms E2E; QSA one-shot −0.115 ms E2E.
Choose per layer type and per thread config; measure integrated.

## 3. Message format and layout

- Tag + data in one word (tag16|data16 pairs → 64-bit) lets the receiver validate without a
  separate flag. Two atomic32 words: **AoS 124.5 µs vs SoA 65.3 µs** for identical bytes.
- Plain store send + atomic receive: 59.4 vs 66.1 µs (atomic send). Three-round XOR matching:
  30.7 µs; two rounds of single-peer forwarding: 38.0 µs; full-grid release/relaxed: 95–105 µs.
- **FP16 pair packing** (two FP16 inputs per 64-bit word with two tags; lossless): standalone
  GDN AR 15.45 → 9.09 µs (11.87 with the attention-publish grid kept). Integrated in the real
  TP4 layer it **lost**: hot 153.7→177.1 µs, cold 214.3→518.9 µs. Bytes sent per rank per AR:
  two-hop 15 KiB, reference FP32 60 KiB, pair (40 SG) 30 KiB, pair (48 SG) 36 KiB = 2.4× two-hop.
  Compare *bytes on the wire*, not per-column format.

## 4. Correctness and failure contract

- Fixed reduction order rank0→1→2→3 in FP32, one final FP16 rounding ⇒ all ranks bit-identical.
- WAR protection of mailboxes by epoch parity (two regions) + cross-rank dependency, not by tags.
- **Partial-lane SGs in the communication phase caused `UR_RESULT_ERROR_DEVICE_LOST`**: with 40
  pairs, SG2 had 8 active lanes; all 32 WGs on all ranks stopped before send. Padding to 48 pairs
  (8 dummies, full SGs) passed 8 replays on 4 ranks. Root cause (IGC vs HW) not isolated.
- Every wait bounded with sticky health; stress: tag 65535 wrap, alternating stages, rank2
  delayed 2 ms, 16 varying payloads, injected fault exiting within the bound.

2026-11-16 clarification: the exit here is this protocol's coordinated-failure contract. Other cooperative transports
may just keep waiting after an over-limit diagnostic; do not call both bounded completion. The actual writer/reader
release/acquire and leader→WG global visibility are covered separately in [mono contract](mono-correctness-contract.md).

## 5. Integration lessons

- Standalone-faster ≠ integrated-faster: a reference loop AR (11.2 vs 18.7 µs standalone) raised
  private_size to 11.6–38.3 KB and cost +0.848 ms E2E. Cold mailboxes were not the cause
  (one-shot hot 9.84 vs evicted 10.46 µs).
- Small in-kernel AllGather concurrent with the weight stream: 10.36 µs exposed per call (3 pairs)
  — row-splitting a replicated FP16 projection to save bytes only pays if AG ≤ ~5 µs.
- Allocation attribute matters at TP2 (flags0 4.02 vs BIAS_UNCACHED 6.22 µs), not at TP4.
