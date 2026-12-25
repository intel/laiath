# TP2 example: row-parallel GEMV with the all-reduce inside the kernel

Files:
- `tp2_gemv_allreduce_slot.cpp` -- `kernel_slot.cpp` for the multi-process TP golden ULT:
  y[N] fp32 = W[N,K] fp16 x x[K] fp16, K split over 2 ranks, ONE kernel per rank per call that
  computes the partial and all-reduces it through the peer's mailbox (stores only, 2 x 16-bit
  tagged words, parity double buffer, bounded waits). Mailboxes from `ult_tp_alloc_symmetric`.
- `gen_tp2_gemv_case.py <out_dir> [--n 4096 --k 4096 --tp 2]` -- rank shards, unsharded tensors
  (`full_path`), reference `y_ref.bin` (numpy fp32), and `contract_meta.json` (fusion_scope
  one_kernel, platform.tp size 2).
- `run_tp2_example.sh <gpu_ids> [ko_root]` -- generate, check shards, build the kernel and profile
  ULTs from the kernel_optimizer templates, run the ULT, count launches.

Reproduce (needs oneAPI 2025.3+ and level-zero-dev headers, 2 B60/B70 cards):

```bash
bash run_tp2_example.sh 2,3 /path/to/kernel_optimizer
```

Expected (59 box, 2x B70, 2026-12-04, observation; host driver 25.48 and container driver
26.27): `TP_SHARDS_OK=1`; `ULT_TP_IPC ... store=OK` and `load=OK` on both pairs;
`ULT_CORRECTNESS: PASS` (worst 4.4e-5), `ULT_RANK_IDENTITY: PASS`, `latency_ms` 0.155-0.167,
`COUNT_LAUNCHES: kernels_per_call=1`; `ULT_TP_RANK` lines in `b_kernel/ult_rank*.log` show
rank r on card `gpu_ids[r]` (mask `3,2`: rank 0 on the cc:00.0 card). Before 2026-12-04 the
harness narrowed each rank's mask to its own card: load=WRONG (25.48), a hang (26.27), 0.217 ms.

Performance note: a no-communication variant of the same GEMV ran 0.033 ms (local box), so
~0.18 ms is the per-row mailbox handshake (4096 rows, one tagged exchange each). It is a
functional example of the harness and the protocol, not a fast all-reduce: batch the payload
(vector stores + one ready word per WG, `in-kernel-p2p-allreduce/references/protocol.md`) for
speed. The host epoch argument makes it NOT capture-safe (see the slot header).
