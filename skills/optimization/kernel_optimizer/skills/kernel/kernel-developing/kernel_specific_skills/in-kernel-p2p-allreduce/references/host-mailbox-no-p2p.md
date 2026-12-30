# Choosing the transport: P2P, or a mailbox in host memory

Do not assume a transport; run [`../assets/pick_transport.sh`](../assets/pick_transport.sh) on the target and
use what it names. All three keep the kernels resident (no kernel exit, no CPU relay thread) and use the same
word format and fixed-order add ([protocol.md](protocol.md)).

| transport | mailbox | needs P2P | send / poll | how the peer gets it |
|---|---|---|---|---|
| `p2p` | each GPU's device memory | yes | uncached store into the peer / system-scope atomic load of own memory | device-memory IPC handle |
| `hostipc` | host USM allocated by rank 0 | no | `lsc_*.ugm.uc.uc` both ways | host-allocation IPC handle |
| `memfd` | a `memfd` page mapped by both | no | `lsc_*.ugm.uc.uc` both ways | each process imports its own mapping (`zexDriverImportExternalPointer`) |

On a host mailbox poll **uncached**: a system-scope `atomic_ref` load of host memory timed out in every run.

## Which works where

| platform | `p2p` | `hostipc` | `memfd` |
|---|---|---|---|
| 2×Arc Pro B70, cards on different CPU root ports, kernel 7.2.3 (`xe`), compute runtime 25.44.36015.5 | pass | pass | import succeeds, first kernel access = `DEVICE_LOST` (also with compute runtime 26.27) |
| Core Ultra 9 275HX + 2×Arc Pro B60, no P2P (another team) | unavailable (peer access false, IPC open fails) | not tried yet | reported working with their own implementation; this file's `memfd` path not yet run there |

## Measured: all-reduce stress on the B70 box

1,000,000 back-to-back all-reduces per size, fp32 values as 8 B tagged words, every element checked against
the exact sum, clocks not locked, one run per cell (2026-12-25):

| payload per direction | `p2p` | `hostipc` |
|---|---|---|
| 4 KB | 2.96 µs, 0 wrong | 1.84 µs, 0 wrong |
| 8 KB | 2.87 µs, 0 wrong | 1.70 µs, 0 wrong |
| 16 KB | 2.89 µs, 0 wrong | 1.75 µs, 0 wrong |
| 16 KB, 5,000,000 calls with 8 CPU threads streaming memory | 2.88 µs, 0 wrong | 1.52 µs, 0 wrong |

Negative control (`CORRUPT=1`: one deliberately wrong value) is reported as exactly 1 wrong value on both.

Limits of these numbers: the time barely depends on the size because every sub-group sends and waits for its own
words only, all in parallel; there is no compute between the calls and no model around them. They are a
back-to-back floor, not a layer's cost.

**Do not read this as "a host mailbox is faster than P2P".** A P2P send is one posted write and a poll of local
memory; a host mailbox also needs a PCIe read round trip, so P2P should have the lower latency. Two likely reasons
for the result here, neither isolated yet: the cards sit on different CPU root ports (peer kernel writes measured
3.9 GB/s), and the `p2p` path polls with four scalar system-scope atomic loads while `hostipc` polls with one
uncached 4-word load. Let the picker decide per machine.

## Reported on the no-P2P platform (their implementation of `memfd`; not reproduced by us)

TP2 megakernel in SGLang with correct output, poll ~2–3 µs per all-reduce, single-batch TPOT 20.0 → 13.4 ms.

## Traps

- A two-process GPU test whose one side crashes can leave the other as an **orphan spinning on the card** (the
  next test then hangs). Give each process `alarm()` and check `ps` afterwards.
- Cap every spin so a missing write ends the kernel with an error instead of a hang.
