# Long-prompt round (31K prompt, 4096-row chunks): gate_up integration, down latency hiding, a tail-write bug

Evidence grade **O** (one model, one card type) unless marked. Qwen4-35B-A3B UD-Q4_K_M, one Arc Pro B70,
drivers 25.44 (local box, 230 W cap) and 25.48 (box 59, 290 W cap); "local" and "59" below name the box. Prefill of a 30,876-token prompt in 4096-row chunks, 2026-12-23. Kernels: LAIATH
`laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_pf_v1_lgrf.cpp`, `esimd_qwen4moe_moe_pf_gb7.hpp`,
`esimd_qwen4moe_moe_dn_p.hpp` and the routed TUs `esimd_qwen4moe_moe_{kq,q5k,iq4}_prefill.cpp` (the new files
come with the LAIATH Qwen4 DFlash2 round-2 integration PR; env switches below are default off there).

## 1. Q4_K gate_up g_b7 in the engine (`LAIATH_MOE_GU_B7=1`)

The g_b7 kernel of [`q4k-gateup-86pct.md`](q4k-gateup-86pct.md) wired into the engine:

| check | result |
|---|---|
| layer call, m = 4096 / 2204 (ULT, real layers) | 4.048 -> 3.831 ms (-5.4%) / -3.7% |
| accuracy vs the f32-activation m=1 decode reference (layers 8/19/31, 384 rows) | rel_l2 mean 2.790e-3 / 2.919e-3 / 2.971e-3, equal to the old kernel to 4 digits |
| B7 vs the old kernel | rel_l2 1.9e-4, only from bf16 activation-rounding flips |
| run to run, rows vs m | bitwise |
| e2e prefill (59, 2nd request) | -25..-30 ms |

The first ULT compared B7 against the old kernel with a threshold taken from a study and failed (1.4-1.9e-4 vs
1.6e-6 expected). The fix was the test, not the kernel: compare **both** kernels against an independent f32
reference and accept B7 when its error equals the old kernel's (`deterministic-reduction-and-bit-identity` §4).

## 2. Down: latency hiding, same arithmetic (`LAIATH_MOE_DN_P=2`, kept)

HW matrix of the v1 Q5_K down at m = 4096 (unitrace `-q`): XVE 51% active, LSC hit 72.5%, stall sampling Active 48
/ SBID 29 / Pipe 10 / Send 7. ISA (AOT bmg-g31, 256 GRF, spill 0): the activation tile 2D load was issued right
before its decode + DPAS, and all four group DPAS pairs wrote one temp behind a `jmpi` each, so XMX and ALU ran
serialized.

DN_P changes only the schedule (the per-output arithmetic is unchanged, bitwise target):
1. branch-free groups with one DPAS temp per group;
2. activation tile + activation sums loaded one sub-block ahead;
3. weight quants (`qs`) loaded one step ahead.

| variant (whole layer call, m = 4096) | ms |
|---|---|
| v1 | 3.854 |
| opt 1 / **2** / 3 | 3.809 / **3.786** / 3.792 |
| opt 6 / 7 (7 spills 1088 B) | 3.939 / 4.188 |

- Down kernel alone 1.196 -> 1.059 ms per instance (-11%); Send stall halved. Q6_K down with the same change:
  -1..-2% per layer call. All variants bitwise equal to v1 (3 layers x 5 m x 2 reps).
- e2e only -16 ms (local, Q5_K + Q6_K), well below the -37 ms the ULT predicted. The engine thread was mostly
  spinning in a D2H wait (gdb samples), so prefill was not host-submission bound; the shortfall stayed
  unexplained. Predict the e2e gain, then check it.

## 3. Tried, not kept (base named per row)

| attempt | base | result | why |
|---|---|---|---|
| down + combine fused by a last-arriver ticket, slot-order combine (bitwise) | DN_P down + separate combine (575 us) | down +540..640 us | each token's 8 down rows finish at scattered times; when the last arriver sums them only ~9% are still in L3; the fence costs ~235 us. Column-slice co-launch: -41..+6 us. Contrast: at decode m = 2..8 the advice in `moe-hybrid-decode-patterns` §5 still holds (ticket instead of spin); at prefill m the rows fall out of L3 first |
| Q5_K gate_up on the g_b7 kernel | v1 Q5_K gate_up + OPT26 | -0.8%, numerics change (rel_l2 1e-4 class) | SBID ~30% on the `qh` load; not worth a numerics change |
| Q5_K / IQ4_XS gate_up OPT bits (modulo fix, OPT26 loads) | default | slower (4.652 -> 4.683..5.216 ms Q5_K; 5.248 -> 5.386 IQ4) | - |
| 6K / 8K row chunks | 4K chunk | refused | the engine's speculative-decode memory check does not admit them on a 32 GB card |

After this round the MoE down was still the largest owned lever: ~433 ms at ~48 TF/s vs ~84 TF/s for the B7
gate_up (unitrace `-d`, local 31K profile). The dense Q8_0 -> bf16 oneDNN GEMM was at ~88% of the clock-scaled XMX
peak (no headroom).

## 4. Correctness: the rank pass wrote past an exact-size scratch (DEVICE_LOST at some m only)

Routing v2's top-k rank pass (`TopkKernel`, `LAIATH_MOE_RT_V2`, default on) wrote all 512 rank slots of every
64-token routing chunk, including the slots of tokens >= m in the last, partial chunk. The `pos` region it writes is
the **last** region of the Q4_K routed scratch, and the engine allocated that scratch at exactly the formula size
(grow-only). So for m % 64 != 0 the pass wrote up to 63 x 8 x 4 B past the end.

- Usually silent: the write lands in allocation padding. It faults only when the scratch size is a whole number of
  64 KiB pages. m = 3919 gave 318,636,032 B = 4862 x 64 KiB and a 1536 B overflow -> GPU page fault ->
  `UR_RESULT_ERROR_DEVICE_LOST` at the next sync. Up to m = 4096 there are 48 such m (727, 781, 1205, 2535, 3121,
  3919, 3973, ...). The crash depends on m only, not on the prompt text.
- The same line was in the Q5_K and IQ4_XS routed TUs. In the IQ4_XS layout `pos` is not the last region, so the
  overflow only clobbered `xinv` before x prep rewrote it (silent).
- Fix: guard both rank writes with `token < m`. Dead-slot ranks were never read (placement reads `pos` only for
  t < m), so outputs stay bitwise and no work is added.
- Test that catches it: allocate the scratch at the exact size plus a 4 KiB sentinel (`0xA5`) after the end, run
  m = 65 and m = 3919, check the sentinel. The unfixed kernel wrote 1790 sentinel bytes at m = 65.
- Not the same class as the fused down + combine hang (an inter-WG spin, see `SKILL.md` rule 4 history): this was a
  plain out-of-bounds write, present since routing v2 landed.

Rule (O): a kernel that rounds work up to a tile (64 tokens, 32 pairs, a 16-row block) must either guard the tail
writes or the caller must pad the buffer to the rounded size. Test with exact-size buffers and a tail sentinel;
padding in the allocator hides the bug in every ordinary run.
