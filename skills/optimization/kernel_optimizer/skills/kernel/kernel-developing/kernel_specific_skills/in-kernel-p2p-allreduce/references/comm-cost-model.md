# Communication cost: library models vs in-kernel measurement (TP2, 4 KB messages)

Case: Qwen3.6-35B-A3B decode, B = 1, TP2 on 2×B70 (box A); 2 all-reduces per layer of [1, 2048]
fp16 = 4 KB each. Every model below is "comm = α × (number of α) + transfer + bubble"; at 4 KB the
transfer (~0.2 µs at 21 GB/s) is negligible, so the models differ only in how many α they charge
and whether they add a bubble.

| model | α charged | bubble | parameters | per layer |
|---|---|---|---|---|
| A1 single α per call | 1 per AR | none | α 5 µs, 20 GB/s | 10.4 µs |
| A2 same, measured parameters | 1 per AR | none | α 7 µs, 21 GB/s | 14.4 µs |
| B ring all-reduce | 2(N−1) = 2 per AR | none | α 5 µs | 20.4 µs |
| C1 no graph | 1 per AR | one more (α + transfer) per AR | α 5 µs, 64 GB/s | 20.2 µs |
| C2 same, measured parameters | 1 per AR | same | α 7 µs, 21 GB/s | 29.1 µs |
| D1 graph on | 1 per step | 0.5 ms per step, spread over 40 layers | α 5 µs, 64 GB/s | 12.8 µs |
| D2 same, measured parameters | 1 per step | same | α 7 µs, 21 GB/s | 13.2 µs |
| **measured: vLLM XCCL, graph on** | | | trace, 9.6 + 8.4 µs | **18.0 µs** |
| **measured: in-kernel push AR** | | | two-card 154.9 − no-comm 147.4 | **~7.5 µs** (±3) |
| PCIe floor | | | one-way write 3.7 µs × 2 | 7.4 µs |

- α = 7 µs is the profiled median of an XCCL all-reduce of [1, 2048] fp16; 21 GB/s is the measured
  all-reduce bus bandwidth (16–64 MiB messages; P2P copy 22.6 / 28.5 GB/s by direction). 64 GB/s is
  the PCIe 5.0 x16 nominal value.
- In model D ~95% is the spread 0.5 ms graph bubble (12.5 µs/layer), so the α count hardly matters.
- XCCL (18 µs) sits between A2 and B: each call pays 1–2 α.
- The in-kernel version is outside all of them: no library call, no separate kernel launch, no
  staging buffer, no flag/ack round trip, one step instead of the ring's two, write-only across PCIe.
  What remains is one PCIe one-way latency per all-reduce.

## Which number to put in a layer roofline

State the model with the percentage. The worked case used A2 (14.4 µs/layer) → TP2 attn+MoE layer
roofline 122.2 µs at 32K context; switching to D2 gives 121.0 µs and does not change any
conclusion. For a megakernel target, the PCIe floor (2 × one-way latency of the box, measured with
`assets/p2p_latency_probe.cpp`) is the honest lower bound of the comm term; the library models
describe what a separate collective costs.

## Where α comes from (why the library pays it and the kernel does not)

| part of α | library collective | in-kernel push |
|---|---|---|
| API call | mostly gone under graphs | none |
| kernel launch | wait for compute kernels to drain → launch comm kernel → launch next | none, comm runs inside the compute kernel |
| buffer / DMA setup | staging buffers, copy engine, separate reduce | registers → peer memory with store instructions |
| protocol sync | "buffer free / data ready" flags + fences, often a round trip | tag inside each data word; tags only grow, no clearing, no ack |
| algorithm steps | ring: reduce-scatter + all-gather = 2 steps at N = 2 | 1 step: both push the full 4 KB, add locally |

A P2P custom all-reduce as a separate kernel did not get this benefit: at TP2 graph-on it was slower
than XCCL (TPOT 7.68 vs 6.71 ms) — typical custom all-reduces use a flag barrier and read the peer
buffer, which is cheap on NVLink and pays round trips on PCIe (inferred, implementation not checked
line by line).
