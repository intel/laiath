# BMG B70 — Multi-card and multi-GPU measurements

Extracted from `SKILL.md` for `bmg-b70` (full text, unchanged).

## Multi-card (2×B70, PCIe 5.0 x16 P2P)

Measured for the TP2 decode megakernel; how to use these numbers is in
`kernel_specific_skills/in-kernel-p2p-allreduce/SKILL.md`. Box A: two B70 reporting PCIe topology
NODE (2026-10-26); box B: two B70 on different CPU root ports (this box, 2026-10-31 / 11-22).

| Quantity | Measured | Probe / note |
|---|---|---|
| Peer access / peer atomics | supported / **not supported** (`atomics_supported` = 0) | both boxes |
| Kernel-to-kernel one-way push latency | 3.7 µs (box A); 4.7–4.8 µs (box B, 64 floats, no fence); 9.9–10.0 µs (box B, 2048 floats + system release fence before the flag) | `in-kernel-p2p-allreduce/assets/p2p_latency_probe.cpp` |
| In-kernel all-reduce of 2048 fp32 (64 rows per WG, 32 WG) | ~3.7–4 µs (box A); ~4.3–4.4 µs (box B) | megakernel; `p2p_allreduce_demo.cpp` |
| Large-message all-reduce bus BW (XCCL, 16–64 MiB) | 20.9–21.4 GB/s; P2P copy 22.6 / 28.5 GB/s by direction | box A |
| Polling peer memory from a kernel | hung | box A |
| 8-byte peer store | can arrive as two 4-byte halves (torn) | box B only, under load in the full kernel |
| L1-uncached plain-load polling of own memory for peer-written data | works on box A; **hangs on box B** (inbound P2P writes do not refresh L2) — use atomic loads | |

After GT resets one GPU's link fell to PCIe Gen2 (box A): per-layer time of the P2P megakernel
+15%. Check `/sys/bus/pci/devices/<bdf>/current_link_speed` (32.0 GT/s) before multi-card timing.

## Multi-GPU / persistent-kernel measurements (Linux 8× B70 host, 2026-11)

Different box from the table above; **clock not locked** (default governor), SYCL SIMT probes,
32 WGs, SIMD16. Source and method: `kernel_specific_skills/sycl-persistent-decode-layer/`.

| Quantity | Measured | Probe / note |
|---|---|---|
| Stream read bandwidth used as roofline denominator | 600.24 GB/s | accurate-roofline probe, long stream |
| Best SIMT INT4 GEMV stage (4.224 MB, cold read-only) | ~456 GB/s | routed-MoE UP, 512 B/SG in flight |
| No-compute read of the same small working sets | ~500–530 GB/s | cold read-only |
| Cold time of a 4 MB stage after dirty vs read-only 128 MiB eviction | ~2× apart (e.g. 18.3 vs 9.3 µs) | fixture effect, mechanism not isolated |
| 32-WG grid barrier, full round (1024 thr/128 GRF; 512/256) | 0.627 µs; 0.582 µs | slope of 512 vs 32 rounds, with bounded wait + health |
| same, last arrival → all released | 0.468 µs; 0.464 µs | |
| In-kernel P2P one-shot AR, 2560 FP16 cols, 2 GPUs (any of 6 pairs) | 3.8–4.3 µs | IPC-imported mailboxes, 64-bit tag+data |
| same protocol, 4 GPUs resident, 1 / 2 / 3 peers per rank | 4.0 / 28.4 / 66.2 µs | superlinear in fan-out; not a proven HW floor |
| In-kernel AllGather (small, concurrent with weight stream), exposed | 10.36 µs/call | 4 GPUs |
| L2 used for "fits in L2" judgments | ~24 MiB | 44 MB layer working set does not fit |
| `atomic_ref::load` | compiles to `atomic_or` RMW | ISA |
| Plain SYCL vec read, 2×256 MiB random-value buffers rotated, 64 reps | 600.99–601.04 GB/s (591 at 64 MiB) | random data (not compressible), XOR-checked, READ only |
| 4096 WG × 256 thr read of 512 MiB | 597.2 GB/s | ⇒ 32 resident WGs already saturate |
| Effective BW of "read S bytes then 32-WG grid barrier", S = 256K/1M/4M/7M/16M/64M | 170 / 375 / 498 / 515 / 563 / 589 GB/s | 4 GiB pool rotated (cold), 2 warmup + 3×7 median; one launch reading 256 KiB ≈ 120 GB/s |
| Grid barrier, S=0 stream probe (512/GRF256; 1024/GRF128) | 0.762; 0.827 µs | leader `fetch_add(release)` + relaxed spin; a barrier between two streams costs 0.8–1.9 µs incl. DRAM ramp |
| P2P one-way store + peer poll (4 GPUs, IPC) | 1.35–1.42 µs | slope (N=1000 − N=100)/900; a Gen4×16 link adds ~0.07 µs |
| One-shot AR 2560 / AR 336 / two-hop AR 2560 (32 WG incl. grid), microbench | 10.67 / 5.85 / 17.93 µs | same; XCCL FP16 AR 5120 B 17.80 µs, all-gather 124 KB 26.78 µs |
| Peer atomics over P2P | not supported (L0 P2P flags=1 across cards, 3 same card) | IPC memory must be uncached (BIAS_UNCACHED) |
| Max threads/WG at GRF 256 | 512 (1024 rejected) | resident capacity 32 WGs × 512 thr |

**Reading the two multi-GPU tables together** (different boxes, methods and allocations; not
reconciled by a common experiment):
- One-way latency: 3.7 / 4.7–4.8 µs above is a two-GPU ping-pong (one message, wait for the
  reply); 1.35–1.42 µs here is the slope of N repeated store + poll rounds on 4 GPUs. They measure
  different things; use the ping-pong number for a single dependent hand-off.
- Polling: plain L1-UC polling hung on box B with default allocation flags; on the 8×B70 host the
  IPC mailboxes were allocated `BIAS_UNCACHED` and UC polling worked (at TP2 that allocation cost
  4.02 → 6.22 µs per all-reduce). Test the combination on the target box.
