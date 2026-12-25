// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// kernel_slot.cpp -- Design Loop node 12 candidate (run tq_sdp_decode_b70_1), base = node 11
// Node 12 = node 11 (default DYN=0 ORDER=2 P0_RANK_ITEMS=128, phase-1 hot loop UNTOUCHED) + "split-K merge
//   diet": the phase-1 epilogue folds z into O in fp32, l-normalizes, and stores the chunk partial as fp16
//   (layout [HKV][ROWS][NPART][D], a row's partials contiguous); phase 2 is a WG-per-(h,row) kernel that
//   issues ALL its loads (stats, one 2D fp16 partial block of NPART/P2_PSPLIT rows x P2D dims, q/k_new/v_new
//   slices) before any math, shares the new-token scores through SLM, and reduces split partials in a fixed
//   order (deterministic). Knobs: PART_FP16 0|1 (0 = node-11 fp32 path, bit-identical control),
//   P2Q 8|16 (dim parts per row), P2_PSPLIT 1|2|4 (threads splitting the partials), P2_WG 0|1.
// ============================================================================
// ============================================================================
// kernel_slot.cpp -- Design Loop node 11 candidate (run tq_sdp_decode_b70_1), base = node 8
// Node 11 = node 8 + "dynamic page-ticket work distribution" (sweep). Code lineage: the node-10 impl
//   session (same design, crashed before reporting) left this delta on node 8 in scratch/impl_node10; node 11
//   re-verified it from scratch and extended it. Knobs (all compile-time #defines, #ifndef-guarded):
//   DYN 0|1, UNIT_PAGES 1|2|4, FIRST_STATIC 0..16, ORDER 0|1|2|3, TICKET_AHEAD 0|1, NWG_PER_HEAD (x8),
//   PF2_DIST, plus node-11 internals DYN_BF 0|1, P0_RANK_ITEMS, DYN_DIAG 0|1.
//   DYN=1: persistent WGs (NWG_PER_HEAD per KV head); each sub-stream parity has its own ticket counter
//     dctr[h][sp] (reset by phase 0); a unit = UNIT_PAGES whole pages; FIRST_STATIC units static, then tickets,
//     next unit resolved one unit ahead (s==0: atomic at unit tile TK_A, page list at TK_B, SLM publish before the
//     RAW arrive of tile TK_P, everyone reads after that tile's RAW wait; no extra barrier, no spin-wait).
//   ORDER (phase 0 builds an order list [phys id | valid tokens] per position): 1 = sorted by physical id,
//     2 = sorted + staggered (rank r -> chunk r % NCHUNK, slot r / NCHUNK), 3 = identity via the list (attribution).
//     Ranks are computed on P0_RANK_ITEMS extra phase-0 items (one 256-wide compare + cbit per page).
// MEASURED (impl, golden ULT, B70 locked, ms):
//   DYN=0 (control): 0.07606-0.07617, BIT-IDENTICAL to node 8 (phase 1 68.8 us, phase 2 5.57, phase 0 1.96)
//   DYN=1 UP=1 TA=1 NWG=64: FS=4 (static through the ticket path) 0.0820 deterministic; FS=2 0.0815; FS=0 0.0802
//     -> FAIL ULT_DETERMINISM (bytes_diff ~65): which units a WG folds depends on timing, so the split-K
//        summation order changes per call. Any DYN=1 config that hands out real tickets is nondeterministic.
//   DYN=1: UP=2 FS=0 0.0800; TICKET_AHEAD=0 0.0805; NWG_PER_HEAD=48 0.0961; ORDER=2 FS=0 0.0793 (all nondet.)
//   DYN_BF=1 (predicated stages) FS=4 0.0850 / FS=0 0.0843 (worse than branched: masked sends every tile)
//   DYN_DIAG (FS=4, static map): stream start spread 0.8%, first stream ends at 89.6% of the phase-1 span,
//     p10/p50/p90 92.4/95.2/98.0% -> mean idle ~5% (~3.5 us), first-to-last ~7 us. FS=0: 91.7/95.3/97.8/99.5%,
//     and EVERY stream still took exactly 4 units: page-granular tickets cannot rebalance a ~7 us spread.
//   ORDER (DYN=0): first form (per-tile indexed pnt[] read + serial 16x256 rank loop in 16 phase-0 items)
//     cost +4 us (indexed read, attributed with ORDER=3) and +6.9 us (phase 0 8.86 us); fixed: one scalar
//     (partial-slot, tokens) per chunk + parallel rank items. ORDER=3 0.0764-0.0766 (bit-identical to node 8);
//     ORDER=1 0.07609-0.07625 (phase 1 68.1 us); ORDER=2 R64 0.0757-0.0759, R128 0.07537-0.07549, R256 0.07537-0.07542;
//     ORDER=1 PF2_DIST=2 0.0779; ORDER=2 PF2_DIST=0 0.0792.
// Shipped default: DYN=0 ORDER=2 P0_RANK_ITEMS=128 (deterministic; node-8 phase 1/2 unchanged).
// ============================================================================
// Node 8 header follows.
// ============================================================================
// kernel_slot.cpp -- Design Loop node 8 candidate (run tq_sdp_decode_b70_1)
// Node 8 = node 7 default (= node-6 schedule, QK_AHEAD=0) + "token-interleaved dual
// sub-streams per chunk (skip-self intra-WG split-K)" (sweep, quantized-kv-fused-sdp 1.0):
//   SPB       token sub-streams per (chunk, slice). 1 = node 7 exactly. 2 = each chunk gets
//             SPB groups of NSLICE slice threads; group sp walks its own share of the chunk's
//             16-token tiles with its own online-softmax state, its own S/A/alpha SLM region
//             and its own WAR/RAW named-barrier pair (ids 1+2k / 2+2k, k = sg*SPB + sp), so
//             the 4-thread lock-step the far stream depends on is kept per sub-stream.
//             WG = NSLICE*SPB*WG_CHUNKS threads (<= 32 under doubleGRF).
//   SPB_MODE  0 = interleaved (sub-stream sp takes chunk tiles SPB*i+sp; the WG still walks one
//             contiguous region), 1 = contiguous halves (sp takes tiles [sp*HT, sp*HT+HT)).
//   SPB_MERGE 0 = skip-self SLM fold at chunk end: sp>0 stage (m,l,z) + O per M-tile in the
//             chunk's (now free) S/A regions, sp=0 folds them into its live registers
//             (O = O*exp2(m0-M) + Ob*exp2(m1-M)) and writes ONE partial (NCHUNK partials).
//             1 = attribution: every sub-stream writes its own partial, phase 2 merges
//             NCHUNK*SPB partials.
//   PF2_DIST  far stream distance in the sub-stream's own tiles (owner = local tile % NSLICE).
// Shipped default: SPB=2 SPB_MODE=0 SPB_MERGE=0 WG_CHUNKS=1 KLUT_KIND=0 PF2_DIST=1 (8-thread WG, 16128 B SLM,
//   128 WGs = 4 WG/core = 32 doubleGRF thr/core, 128 partials). Fold barrier = chunk-wide named barrier (8 thr)
//   with an SLM fence before each arrive (without the fence: nondeterministic output).
// MEASURED (impl, golden ULT, B70, ms; phase 1 us via vtune-lite):
//   SPB=1 (control): 0.07780/0.07786/0.07788/0.07790, BIT-IDENTICAL to node 7, phase 1 ~70
//   SPB=2 W2 K1 PF2=2: 0.07754-0.07789, phase 1 70.1 (hot-KV ABL_HOT phase 1 47.9 vs node 7 ~65)
//   SPB=2 W2 K1: PF2_DIST 0/1/3 = 0.0796/0.0767/0.0791; PF2_L1 0/1 (dist 1) 0.0792/0.0778; PF2_ROWS=32 dist1/2 0.0781/0.0804
//   SPB_MODE=1 (contiguous halves) 0.0793 (phase 1 71.4); SPB_MERGE=1 0.0856 (phase 1 76.0, phase 2 7.0)
//   CHUNK_PAGES=8 0.0873 (phase 1 79.8, phase 2 4.8); W1 K0 CP=2 0.0863 (phase 2 9.8)
//   W1 K0: PF2_DIST 0/1/2 = 0.0803/0.07614-0.07627/0.0768 (phase 1 68.5 at dist 1, hot 47.6); W2 K0 PF2=1 0.0767
//   output vs node 7: 62/12288 bf16 elements differ, max abs 0.00195 (split-K order change), max_rel_err 0.00437
// Node 7 header follows.
// ============================================================================
// ============================================================================
// kernel_slot.cpp -- Design Loop node 7 candidate (run tq_sdp_decode_b70_1)
// Node 7 = node 6 (default config) + "QK-ahead 3-stage tile skew" (sweep):
//   QK_AHEAD 0  node-6 schedule exactly (control)
//            1  QK(i+1) (K-LUT gathers + 12 DPAS) emitted inside tile i's split-RAW
//               window: fence+arrive(RAW_i) -> issue_next loads -> QK(i+1) -> wait(RAW_i)
//            2  QK(i+1) emitted after wait(RAW_i), in the same block as the S_i read/sum +
//               softmax(i) (unguarded: one throw-away QK at the chunk's last tile) so IGC
//               can interleave the DPAS chain with the exp2/row-tree XVE work
//   K_LEAD   tiles between the K (packed 3-bit) load issue and the QK that consumes it.
//            QK_AHEAD=0 -> 1 only (node 6). QK_AHEAD>0 -> 2 (default: K(i+2) issued in window i
//            into the ring set QK(i) freed one window earlier; 2 sets suffice) or 1 (K(i+1)
//            issued in window i and consumed right away: exposed-latency control).
//            Scales/V keep node 6's timing (tile i+1 in window i).
//   PF2_DIST far L2 stream distance (unchanged knob; node-6 optimum 2)
//   XCHG_SKIP (diagnostic only, output INVALID): keep every load/LUT gather/DPAS/A-alpha
//            store+read, drop the S-partial SLM store, both named-barrier pairs and the S read;
//            the owned rows' score = 4 x this thread's own partial (register-only fake S).
// Two accumulator sets (acc0/acc1, 384 fp32 each) ping-pong by compile-time tile parity.
// S slot, A/alpha ping-pong and the WAR arrive(i) <-> wait(i+1) / RAW pairings are unchanged.
// Impl additions: QKA_SLOTS (2 = spill-free early store of S_{i+1} into a 2nd S slot; 1 = design-literal register
//   hold -> 1792 B spill, 0.197 ms), QK_AHEAD=3 (attribution: node-6 order on the 2-slot layout), QK_LD_ORDER,
//   RAW_FENCE, FORCE_WAR (attribution knobs). Every QK-ahead config is BIT-IDENTICAL to node 6's output.
// MEASURED (impl, golden ULT, B70, ms; node 6 control re-run 0.07782):
//   QK_AHEAD=0 (default) 0.07790/0.07788 (bit-identical, phase 1 69.9 us)
//   QK_AHEAD=1 K_LEAD=2 0.1096 (phase 1 101 us); K_LEAD=1 0.0962 (87.9 us); +PF2_DIST=3 0.0953; QK_LD_ORDER=1 0.1082,
//     +PF2_DIST=3 0.0933, +PF2_DIST=0 0.0926 (best QK-ahead config); PF2_DIST=4 0.0979; PF2_WHAT=6 0.1016/0.1071
//   QK_AHEAD=2 0.1122 (+FORCE_WAR 0.1139, +PF2_DIST=3 0.1026, PF2_DIST=0 0.1202); QK_AHEAD=3 0.1063, K_LEAD=1 0.0948
//   attribution: QK_AHEAD=0 S_SLOTS=2 (no WAR) 0.0965 but +FORCE_WAR 0.0778; same w/o far stream 0.0900 vs node-6
//     w/o far stream 0.0920 -> the far L2/L1 stream only pays while the 4 slice threads stay lock-stepped by the
//     WAR barrier; every QK-ahead schedule loosens that and loses the stream's ~14 us. SLM_PAD=12288 on node 6: 0.0778
//     (the +12 KB/WG of the 2nd slot is not the cost). XCHG_SKIP=1 at QK_AHEAD=0: 0.0824 (exchange+barriers removed
//     -> slower, not faster: the exchange chain does not own phase 1).
// Node 6 header follows.
// ============================================================================
// ============================================================================
// kernel_slot.cpp -- Design Loop node 6 candidate (run tq_sdp_decode_b70_1)
// Node 6 = node 5 (best config P0_MODE=0 P2_MODE=0) + "12-bit code-quad K LUT
// (4096 x 4 fp16, VS=2 slm_gather -> 2 VNNI rows per address) shared by
// WG_CHUNKS independent 4-thread chunk sub-groups per WG" (sweep):
//   KLUT_KIND 0  node-5 6-bit 64-entry half2 LUT, VS=1 (control)
//             1  12-bit 4096 x {half2,half2} LUT (32 KB), VS=2 gathers (k_btile's KLUT_KIND=1
//                path, unchanged since node 1)
//   WG_CHUNKS 1|2|4  WG = WG_CHUNKS sub-groups of NSLICE slice threads; sub-group sg owns
//                chunk (group/HKV)*WG_CHUNKS + sg of the same head. One shared LUT (built by
//                all threads, ONE full barrier() before any sub-group early exit); each
//                sub-group has its own S/A/alpha region (SG_BYTES) and its own named barrier
//                pair (WAR 1+2sg, RAW 2+2sg, NSLICE producers=consumers). The tile loop uses
//                no full barrier. Total chunk count unchanged -> WG_CHUNKS=1 == node 5.
//   The S_SLOTS=1 8 KB grid assert is replaced by a residency budget:
//   ceil(NWG/32) * SLM_TOTAL <= 153600 B (node 2's proven co-resident per-core SLM).
// Impl additions: KLUT_MSG32 (one SIMD32 VS=2 gather per 3-byte group; the B-row order
//   [0,2,1,3] it produces is absorbed by a one-time dword-column swap of the resident Q A tiles),
//   LUT_LATE_BAR (LUT-visible barrier after the tile-0 load issue), KLUT_ABL (diagnostics).
// MEASURED (impl, golden ULT, B70 2600 MHz lock, ms / phase-1 us):
//   control K0 W1 (= node 5)            0.07884 / 70.8     K0 W2 0.07986 / 71.8   K0 W4 0.08081
//   K1 W2 two SIMD16 VS=2 msgs          0.09326 / 84.9     K1 W4 0.09361  K1 W1 (3 WG/core) 0.1273
//   K1 W2 KLUT_MSG32                    0.07830 / 70.2     + LUT_LATE_BAR 0.07784 / 69.9 (default)
//   RES_PROBE: K1W2 / K1W4 = 16 thr/core (all 128 chunks co-resident); K1W1 40.96 KB -> 3 WG/core
//   attribution: KLUT_ABL=1 (offsets in one 256 B bank row) 83.9 us -> bank conflicts ~1 us;
//   KLUT_ABL=2 (no LUT build) 83.2 us -> build ~1.6 us; the rest was the SLM message COUNT.
// ============================================================================
// ============================================================================
// kernel_slot.cpp -- Design Loop node 5 candidate (run tq_sdp_decode_b70_1)
// Node 5 = node 4 + "single-launch fused decode: phase-0 FWHT-Q folded into the
// phase-1 WG prologue + phase-2 split-K merge folded into phase 1 via a
// self-resetting atomic last-arriver ticket tree" (sweep). The phase-1 tile
// loop (LUT-gather K-as-B, V nibble magic + VFOLD, reduce-scatter exchange,
// split named barriers, ping-pong ring, far stream) is node 4's, unchanged.
//   P0_MODE 0  separate phase-0 FWHT-Q kernel (node 4 control)
//           1  each phase-1 thread runs the full 256-pt FWHT of the head's 24 q
//              rows in its prologue (bit-identical to phase 0) and keeps its
//              64-dim slice as the resident DPAS A tiles; no SLM, no barrier
//           2  slice-local: stride 1..32 stages on the thread's own 64 dims,
//              the stride-64/128 stages as a 4-point Hadamard across the 4
//              slice threads through SLM (P0_RB rows per round, aliased onto
//              the S-exchange region; bit-identical to phase 0)
//   P2_MODE 0  separate phase-2 merge kernel (node 4 control)
//           1  in-kernel single-level merge: after its partial store every WG
//              takes an atomic ticket on counter[h]; only the last of the
//              head's NCHUNK arrivers proceeds and merges all chunk partials +
//              the 3 MTP tokens and writes the bf16 output (no spin-wait)
//           2  two-level ticket tree: last arriver of each MERGE_GROUP-chunk
//              group writes a group partial (O, m, l, z); last group of the
//              head merges the NG group partials + MTP tokens -> output
//   Counters are self-resetting (the last arriver stores 0), zeroed once at
//   alloc. Early-exit chunks (past seq_len) still take the ticket.
// MEASURED on B70 (impl, golden ULT, 2600 MHz lock): the folds do NOT pay on this box.
//   P0_MODE=0 P2_MODE=0 (default): 0.0790 ms (node 4 0.0797 same session) -- the gain is the
//     2D-view fwht_stage (node 4's 1-D stride-2H selects were scalarized; phase 0 2.87 -> 1.96 us)
//   P0_MODE=4 (DPAS fold, bit-exact): 0.0793 ms (prologue +1.0 us, phase-1 body +2.1 us vs 1.96 saved)
//   P0_MODE=4 P2_MODE=2 MERGE_GROUP=8 (one launch): 0.0864 ms; MG=4 0.0916; MG=16 0.0927; P2_MODE=1 0.1247
//   Tail probe (KV walk skipped): one ticket = +2.1 us, 8-source level-1 merge = +6.2 us, level 2 +
//   MTP + output = +5.2 us, vs the separate phase-2 kernel 3.95 us: one merger WG (4 threads,
//   latency-bound ~32 GB/s) cannot match a 768-item merge kernel spread over all 32 Xe cores.
// Node 4 header follows.
// ============================================================================
// ============================================================================
// kernel_slot.cpp -- Design Loop node 4 candidate (run tq_sdp_decode_b70_1)
// Node 4 = node 3 + "phase-1 hot-loop instruction diet: persistent 2D payloads
// + per-page tile walk, copy-free ping-pong register ring, u32 scale loads with
// uniform head shift, -1024 nibble offset folded into the z correction via the
// exact fp16 A" (sweep; every item is a compile-time attribution toggle):
//   DIET_PAYLOAD  persistent config_2d_mem_access payloads (set_y per tile only)
//                 + rolling (row, tile-in-page, page) counters, page id re-read
//                 only at a page crossing; far scale rows via 1D prefetch
//   DIET_RING     copy-free ping-pong K/V/scale register sets (loop unrolled x2,
//                 compile-time parity); V(i+1) issued right after PV(i-1)
//   DIET_SCALE    k_scale/v_scale/v_zero rows as 16 u32 {h0,h1}, uniform shift
//   DIET_VFOLD    V B-tile = 1024+n (no hf subtract); z -= 1024*sum(A_fp16)
//   DIET_ROWS     (internal) per-row products instead of replicate() broadcasts
// DPAS body, exchange protocol, barriers, memory schedule (far stream at
// PF2_DIST tiles, near prefetch PF_DIST) and phases 0/2 are node 3's.
// Node 3 header follows.
// ============================================================================
// ============================================================================
// kernel_slot.cpp -- Design Loop node 3 candidate (run tq_sdp_decode_b70_1)
// Node 3 = node 2 + "decoupled far-ahead L2 KV stream: WG-deduplicated
// full-head-row 2D prefetch PF2_DIST tiles ahead (+ prologue burst), near
// per-slice L1 prefetch kept as a knob".
// Delta vs node 2 (device math, sync schedule, SLM layout, phase 0/2, host
// code unchanged; only the memory-request schedule changes):
//   * FAR stream: for tile j = i + PF2_DIST exactly ONE thread of the WG
//     (round-robin, owner = (j / (PF2_ROWS/16)) % NSLICE) issues line-aligned
//     L2-only (L1 uncached, L2 cached) 2D prefetches of the head's full rows:
//     K 2 x 64 B (bytes h*64 .. h*64+127 of the 192 B row -> covers the head's
//     96 B), V 2 x 64 B (the head's 128 B), and the 64 B k_scale/v_scale/v_zero
//     rows of the tile; PF2_ROWS tokens per message (16 = every tile, 32 = every
//     other tile). Issued inside node 2's split-RAW arrive/wait window
//     (PF2_POS=0) or at the top of the tile before QK (PF2_POS=1).
//   * PROLOGUE burst: right after the chunk's page ids are loaded (before the
//     LUT build / Q A-tile loads / first barrier), the far prefetches of tiles
//     0..PF2_DIST-1 with the same ownership.
//   * row of tile j from the chunk's already-resolved phys window (never a
//     per-token block_table read, never beyond the chunk).
//   * PF2_DIST=0 compiles the far stream out = node 2 exactly.
// Node 2 header (still accurate for everything else):
// Node 2 = node 1 + "8KB-SLM full-residency reduce-scatter: single S slot +
// split-phase named barriers (arrive/wait) so 8 WGs x 4 thr fit per Xe core".
// Delta vs node 1 (everything else byte-for-byte the same semantics):
//   * default S_SLOTS=1 -> SLM_TOTAL = 8192 B exactly (static_assert'ed), so
//     the 8 KB allocation grid gives 8 WG x 4 doubleGRF thr per Xe core
//   * SYNC_MODE 0: single S slot + 2 full barriers/tile (node-1 S_SLOTS=1 control)
//     SYNC_MODE 1: WAR sync on the single S slot is a split named barrier
//                  (NB 1: arrive after this thread's S rows are read+consumed,
//                  wait just before the next tile's S store) -- the RAW sync
//                  stays one full barrier()
//     SYNC_MODE 2: mode 1 + split RAW (NB 2: fence+arrive after the S store,
//                  next-tile 2D loads/prefetch issued in the window, wait
//                  before reading S)
//   * RES_PROBE=1 (diagnostic only): live-WG atomic counter -> max co-resident
//     phase-1 WGs printed at free time
// kernel: tq_sdp_decode_paged_k3v4_mtp3  (K3V4 TQ paged MTP decode, seq_q=3,
//         GQA 16:2, head_dim=256, 64K cached context), Xe2-BMG B70.
//
// Pattern (design_agent, node 1, sweep): "register-direct DPAS fused TQ-K3V4
// decode: dim-sliced cooperative WG, K-as-B via SLM half2 LUT gather, V-as-B
// nibble magic, all 24 query rows per B tile, single-queue chained phases".
//
// Base: node 0 is the PyTorch reference (baseline_tq_sdp.py) -- no C++ source
// to delta, so this slot starts from the empty stub; the algorithm semantics
// (FWHT-on-Q with attn_scale/D, MSB-first 3-bit K codes, hi/lo nibble V, the
// MTP new-token causal rule, output layout) come from the reference, the
// phase-2 merge semantics from seed_ptl_run6_node26.
//
// Structure (3 kernels chained on the caller's in-order queue, no host waits,
// no host read of seq_lens):
//   phase0  q -> qh = fp16(FWHT(q))  [Hkv][24 rows][256]  (24 rows = 3 sq x 8 g)
//   phase1  one WG of NSLICE threads per (kv_head, chunk of CHUNK_PAGES pages);
//           thread s owns head_dim slice [s*DS,(s+1)*DS) for ALL 24 query rows:
//           * Q slice resident in GRF as ready DPAS A tiles (never reloaded)
//           * K tile = DPAS B with lane = token: transposed 2D load of the
//             slice's packed bytes, 6-bit code-pair (KLUT_KIND=0, 64 x half2,
//             VS=1) or 12-bit code-quad (KLUT_KIND=1, 4096 x 2 x half2, VS=2)
//             SLM LUT gather -> SoA result IS the VNNI B row; k_scale and
//             attn_scale/D*log2e applied to the score row after DPAS
//           * partial scores (24 x 16 per tile) summed across the NSLICE slice
//             threads through a 2-slot ping-pong SLM exchange, ONE barrier per
//             XCHG_TOKENS tokens
//           * online softmax (exp2 domain), lazy O rescale only when a row max
//             grows
//           * V tile = DPAS B with lane = dim: 2D VNNI u16 load (token pairs
//             land in one dword), nibble -> fp16 via (0x6400|n) - 1024 (exact),
//             v_scale folded into A = P*vs, v_zero as per-row sum P*vz
//           * O accumulates inside the DPAS accumulator (acc = dpas(acc,..));
//             nibble dim permutation undone at the partial store
//   phase2  merge the chunk partials + the 3 bf16 MTP tokens (causal), bf16 out
//
// Tunables (compile-time -D, see tunable_interface): NSLICE, CHUNK_PAGES,
// XCHG_TOKENS, KLUT_KIND (+ internal PF_DIST prefetch distance in tiles).
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <functional>
#include <utility>
#include <algorithm>
#include "ult_config.h"

// ---- node 10: dynamic page-ticket work distribution (sweep knobs) ----
#ifndef DYN
#define DYN 0             // node 11 default 0 (DYN=1 configs fail ULT_DETERMINISM). node 10: 0 = node 8's static chunk map exactly (control); 1 = dynamic page-ticket pulls
#endif
#ifndef UNIT_PAGES
#define UNIT_PAGES 1      // node 10: pages (256 tokens) per ticket / work unit (1|2|4; whole pages only)
#endif
#ifndef FIRST_STATIC
#define FIRST_STATIC 2    // node 10: units each WG takes statically (positions w*FS.. of the order list) before pulling tickets
#endif
#ifndef ORDER
#define ORDER 2           // node 11 default 2. node 10: 0 = hand out logical pages 0..n-1; 1 = pages sorted by physical block id (phase 0 rank list); node 11: 2 = physical sort, staggered (rank r -> chunk r%NCHUNK); 3 = logical order via the order-list path (attribution)
#endif
#ifndef TICKET_AHEAD
#define TICKET_AHEAD 1    // node 10: 1 = next ticket fetched when a unit starts (latency hidden); 0 = fetched+consumed in the publish tile
#endif
#ifndef NWG_PER_HEAD
#define NWG_PER_HEAD 64   // node 10 (DYN=1): persistent WGs per KV head = phase-2 partials per head (multiple of 8)
#endif
#ifndef DYN_BF
#define DYN_BF 0          // node 11 (DYN=1): 1 = branch-free ticket stages (masked atomic/gather/SLM scatter + selects, one basic
                          //   block per step); 0 = node-10 form (if-guarded stages, 4 extra branch sites per tile)
#endif
#ifndef DYN_DIAG
#define DYN_DIAG 0        // node 10 diagnostic: 1 = per-stream rdtsc start/end + unit count -> KSLOT_DIAG line at free time
#endif
#ifndef SPB
#define SPB 2             // node 8: token sub-streams per (chunk, slice): 1 = node 7, 2 = dual sub-streams
#endif
#ifndef SPB_MODE
#define SPB_MODE 0        // node 8: 0 = interleaved tiles (SPB*i+sp), 1 = contiguous halves
#endif
#ifndef SPB_MERGE
#define SPB_MERGE 0       // node 8: 0 = in-WG skip-self SLM fold (one partial per chunk), 1 = one partial per sub-stream
#endif
#ifndef NSLICE
#define NSLICE 4          // threads per WG = head_dim slices (4 or 8)
#endif
#ifndef CHUNK_PAGES
#define CHUNK_PAGES 4     // pages (256 tokens) per WG = split-K granularity (node 2 best at SYNC_MODE 2)
#endif
#ifndef XCHG_TOKENS
#define XCHG_TOKENS 16    // tokens per score exchange / barrier (16, 32, 64)
#endif
#ifndef KLUT_KIND
#define KLUT_KIND 0       // node 8 default 0 (with SPB=2, WG_CHUNKS=1). 0: 6-bit 64-entry half2 LUT (VS=1, node-5 control); 1: 12-bit 4096-entry (VS=2) -- node 6 default (measured best with WG_CHUNKS=2)
#endif
#ifndef KLUT_ABL
#define KLUT_ABL 0        // node 6 diagnostic only: 1 = KLUT_KIND=1 offsets confined to 256 B (bank-conflict attribution); 2 = LUT build skipped (build-cost attribution); output invalid
#endif
#ifndef KLUT_MSG32
#define KLUT_MSG32 1      // node 6 (KLUT_KIND=1 only): 1 = one SIMD32 VS=2 gather per 3-byte group (8 msgs/tile) with the
                          //   B-row permutation absorbed by a one-time Q A-tile column swap; 0 = 2 SIMD16 VS=2 gathers (16 msgs/tile)
#endif
#ifndef LUT_LATE_BAR
#define LUT_LATE_BAR 1    // node 6: 1 = the LUT-visible barrier moves after the tile-0 K/V/scale load issue (overlaps the LUT build; default)
#endif
#ifndef WG_CHUNKS
#define WG_CHUNKS 1       // node 8 default 1 (SPB=2 -> 8-thread WG, 16 KB SLM). node 6: independent NSLICE-thread chunk sub-groups per WG sharing one K LUT (1|2|4); default 2 (best with KLUT_KIND=1)
#endif
#ifndef RING
#define RING 1            // 1-deep register ring for the next tile's K/V loads (mode 1)
#endif
#ifndef PF_L1
#define PF_L1 1            // prefetch into L1 (1) or L2 only (0)
#endif
#ifndef PF_DIST
#define PF_DIST 0         // tiles ahead for the near per-slice L1/L2 prefetch of K/V (0 = off; node 2 = 2). Node 3 best: 0 (replaced by the far stream at PF2_DIST=2, PF2_L1=2)
#endif
#ifndef PF2_DIST
#define PF2_DIST 1        // node 8 default 1 (sub-stream tiles; SPB=2 optimum). node 3: tiles ahead for the far, WG-deduplicated, line-aligned full-row stream (0 = off = node 2). Best measured: 2 with PF2_L1=2
#endif
#ifndef PF2_ROWS
#define PF2_ROWS 16       // node 3: token rows per far prefetch message (16 = every tile, 32 = every other tile)
#endif
#ifndef PF2_POS
#define PF2_POS 0         // node 3 internal: 0 = far issue inside the split-RAW window, 1 = top of tile (before QK)
#endif
#ifndef PF2_L1
#define PF2_L1 2          // node 3 internal: far-stream L1 hint 0 = uncached (design: L2-only), 1 = streaming, 2 = cached (L2 cached always). Best: 2
#endif
#ifndef PF2_OWN
#define PF2_OWN 0         // node 3 internal: 0 = one owner thread per far tile (round-robin); 1 = the tile's 7 messages
                          //   split across the NSLICE threads (msg m by thread m % NSLICE) -- still each line once per WG
#endif
#ifndef PF2_WHAT
#define PF2_WHAT 7        // node 3 diagnostic: far-stream content bitmask 1 = K rows, 2 = V rows, 4 = scale rows
#endif

#ifndef DIET_PAYLOAD
#define DIET_PAYLOAD 1    // node 4: persistent 2D payloads + rolling page/row counters (0 = node-3 load_2d per message)
#endif
#ifndef DIET_RING
#define DIET_RING 1       // node 4: copy-free ping-pong K/V/scale sets, tile loop unrolled x2 (0 = node-3 style copies)
#endif
#ifndef DIET_SCALE
#define DIET_SCALE 1      // node 4: scales as 16 u32 {h0,h1} + uniform head shift (0 = half x32 + select<16,2>(h))
#endif
#ifndef DIET_VFOLD
#define DIET_VFOLD 1      // node 4: V B-tile keeps 1024+n; -1024*sum(A_fp16) folded into z (0 = exact hf subtract)
#endif
#ifndef DIET_TREE
#define DIET_TREE 1       // node 4 internal: row-max/row-sum tree level 1 as 16-lane row-pair ops (0 = node-3 tree)
#endif
#ifndef PV_EARLY
#define PV_EARLY 0        // node 4 internal: 1 = PV(i-1) + V(i+1) issue right after the RAW wait (before the softmax); 0 = at tile end
#endif
#ifndef P0_MODE
#define P0_MODE 0         // node 5: 0 = separate phase-0 kernel (measured best), 1 = redundant per-thread FWHT, 2 = slice-local + SLM 4-pt exchange,
                          //   3 = in-prologue DPAS phase 0 via a private qh scratch, 4 = register-direct DPAS slice fold (bit-exact, ~tie)
#endif
#ifndef P2_MODE
#define P2_MODE 0         // node 5: 0 = separate phase-2 kernel (measured best), 1 = single-level last-arriver merge, 2 = two-level ticket tree
#endif
#ifndef MERGE_GROUP
#define MERGE_GROUP 8     // node 5: chunks per level-1 merge group (P2_MODE=2), must divide NCHUNK
#endif
#ifndef P2_ABL
#define P2_ABL 0          // node 5 diagnostic only (output invalid): 1 = tickets, no merges; 2 = level-1 merge only; 3 = merges compiled in, never executed
#endif
#ifndef P0_DIAG
#define P0_DIAG 0         // node 5 diagnostic only: 1 = run the P0 fold, then overwrite qa from qh (needs qh -> P0 kernel kept)
#endif
#ifndef P0_RB
#define P0_RB 6           // node 5 internal: q rows per SLM exchange round for P0_MODE=2 (divides 24)
#endif
#ifndef QK_AHEAD
#define QK_AHEAD 0        // node 7 (default 0 = best measured; QK-ahead falsified, see header): 0 = node-6 schedule; 1 = QK(i+1) inside the RAW window; 2 = QK(i+1) after the RAW wait, with softmax(i)
#endif
#ifndef K_LEAD
#define K_LEAD (QK_AHEAD > 0 ? 2 : 1)   // node 7: K load lead in tiles (QK_AHEAD=0 -> 1 only)
#endif
#ifndef QKA_SLOTS
#define QKA_SLOTS 2       // node 7 (QK_AHEAD>0): 2 = S_{i+1} stored right after QK(i+1) into a 2nd S slot (no accumulator
                          //   set held across softmax/PV; WAR wait moves with the store); 1 = design-literal form: QK(i+1)
                          //   held in registers until step i+1's store into the single slot (measured: 1792 B spill)
#endif
#ifndef RAW_FENCE
#define RAW_FENCE 0       // node 7 impl-internal: 0 = node-6 global_coherent|local_barrier fence before the RAW arrive; 1 = SLM-only fence
#endif
#ifndef XCHG_SKIP
#define XCHG_SKIP 0       // node 7 diagnostic only (output invalid): no S store / RAW+WAR barriers / S read
#endif
#ifndef DIET_ROWS
#define DIET_ROWS 1       // node 4 internal: per-row score/A/z products, no materialized replicate() (0 = node-3 form)
#endif

// ---- node 12: split-K merge diet --------------------------------------------
#ifndef PART_FP16
#define PART_FP16 1       // node 12: 1 = z-folded, l-normalized fp16 partials + new phase 2; 0 = node-11 fp32 partials + old phase 2 (control)
#endif
#ifndef P2_PSPLIT
#define P2_PSPLIT 1       // node 12 (PART_FP16=1): threads splitting one (h,row,dim-part)'s NPART partials (fixed-order SLM reduce). Measured best 1 (P2Q=8)
#endif
#ifndef P2_WG
#define P2_WG 1           // node 12 (PART_FP16=1): 1 = one WG per (h,row): new-token scores split over the WG + SLM share; 0 = each thread computes them whole (P2_PSPLIT must be 1)
#endif

namespace tq_k3v4_node12 {

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using half = sycl::half;

// ---- fixed problem axes (from the contract) --------------------------------
constexpr int D = 256;
constexpr int HKV = 2;
constexpr int HQ = 16;
constexpr int GROUP = HQ / HKV;        // 8
constexpr int SQ = 3;
constexpr int ROWS = SQ * GROUP;       // 24 query rows per KV head
constexpr int MT = ROWS / 8;           // 3 DPAS M-tiles
constexpr int PAGE = 256;
constexpr int KBYTES = D * 3 / 8;      // 96
constexpr int VBYTES = D / 2;          // 128
constexpr int MAX_PAGES = 256;   // block_table width (checked against ULT_IN_SIZES at alloc)
constexpr int NPHYS = 256;       // physical pages in k_packed/v_packed (checked at alloc)
constexpr int NCHUNK = MAX_PAGES / CHUNK_PAGES;
// ---- node 8: token sub-streams ----
static_assert(SPB == 1 || SPB == 2, "SPB 1|2");
static_assert(SPB_MODE == 0 || SPB_MODE == 1, "SPB_MODE 0|1");
constexpr int CT = CHUNK_PAGES * PAGE / 16;            // 16-token tiles per chunk
static_assert(CT % SPB == 0, "SPB must divide the chunk tile count");
constexpr int HT = CT / SPB;                           // tiles per sub-stream (full chunk)
constexpr int TSTEP = (SPB_MODE == 0) ? SPB : 1;       // chunk-tile stride between a sub-stream's tiles
static_assert(TSTEP <= 16, "a roll advance crosses at most one page");
constexpr bool SPB_FOLD = (SPB > 1 && SPB_MERGE == 0); // in-WG skip-self fold
static_assert(!SPB_FOLD || SPB == 2, "the fold stages one source sub-stream");
// ---- node 10: dynamic distribution geometry ----
constexpr int NWGH = DYN ? NWG_PER_HEAD : NCHUNK;      // phase-1 WGs per KV head (WG_CHUNKS=1 when DYN)
constexpr int UP = UNIT_PAGES;
constexpr int RM = 2 * UP - 1;                         // page ring (2 units) index mask
constexpr int UT = UP * PAGE / 16 / SPB;               // sub-stream tiles per unit
constexpr int TK_P = UT - (PF2_DIST > 1 ? PF2_DIST : 1) - 2;   // unit tile where the next unit is published (read after the RAW wait):
                                                       // before rr (tile i+2) and rf (tile i+PF2_DIST+1) cross into the next unit
constexpr int TK_A = TICKET_AHEAD ? 0 : TK_P;          // unit tile where the ticket atomic is issued (s == 0)
constexpr int TK_B = TICKET_AHEAD ? (TK_P - 2 >= 1 ? TK_P - 2 : 1) : TK_P;   // unit tile where s == 0 loads the unit's page list
static_assert(UP == 1 || UP == 2 || UP == 4, "UNIT_PAGES 1|2|4");
static_assert(!DYN || (SPB == 2 && SPB_MODE == 0 && WG_CHUNKS == 1), "DYN=1 is built on node 8's SPB=2 interleaved WG_CHUNKS=1 skeleton");
static_assert(!DYN || (NWG_PER_HEAD % 8 == 0 && NWG_PER_HEAD >= 8 && NWG_PER_HEAD <= 128), "NWG_PER_HEAD multiple of 8, 8..128");
static_assert(!DYN || (TK_P >= 2 && TK_B <= TK_P && TK_A <= TK_B), "ticket stages must fit inside one unit");
static_assert(FIRST_STATIC >= 0 && FIRST_STATIC <= 16, "FIRST_STATIC 0..16");
constexpr int NPART = DYN ? NWG_PER_HEAD : ((SPB > 1 && SPB_MERGE == 1) ? NCHUNK * SPB : NCHUNK);   // phase-2 partials per head

// ---- slice geometry ----------------------------------------------------------
constexpr int DS = D / NSLICE;         // dims per thread
constexpr int KSTEPS = DS / 16;        // QK K-steps per thread
constexpr int KDW = DS * 3 / 32;       // packed K dwords per token in the slice
constexpr int CW = DS / 4;             // packed V u16 columns per token in the slice
constexpr int NJ = DS / 16;            // PV N-tiles per thread
constexpr int XT = XCHG_TOKENS / 16;   // tiles per exchange
static_assert(NSLICE == 4 || NSLICE == 8, "NSLICE must be 4 or 8");
static_assert(XCHG_TOKENS == 16 || XCHG_TOKENS == 32 || XCHG_TOKENS == 64, "XCHG_TOKENS 16/32/64");
static_assert(MAX_PAGES % CHUNK_PAGES == 0, "CHUNK_PAGES must divide the page count");
static_assert(CHUNK_PAGES >= 1 && CHUNK_PAGES <= 16, "CHUNK_PAGES 1..16");
static_assert(KDW * 32 == DS * 3, "K slice must be whole dwords");
static_assert(PF2_ROWS == 16 || PF2_ROWS == 32, "PF2_ROWS 16|32");
static_assert(PF2_DIST >= 0 && PF2_DIST <= 64, "PF2_DIST 0..64");
constexpr int PF2_STEP = PF2_ROWS / 16;   // tiles covered per far message

// ---- SLM layout --------------------------------------------------------------
constexpr uint32_t LUT_BYTES = KLUT_KIND == 0 ? 64u * 4u : 4096u * 8u;
static_assert(WG_CHUNKS == 1 || WG_CHUNKS == 2 || WG_CHUNKS == 4, "WG_CHUNKS 1|2|4");
static_assert(NCHUNK % WG_CHUNKS == 0, "WG_CHUNKS must divide the chunk count");
static_assert(WG_CHUNKS == 1 || (P0_MODE == 0 && P2_MODE == 0),
              "WG_CHUNKS>1 implemented for the separate phase-0/phase-2 kernels only (node 5 best config)");
constexpr uint32_t XCH_OFF = LUT_BYTES;
constexpr uint32_t TILE_S_BYTES = ROWS * 16 * 4;   // 1536 B fp32 partial S tile
constexpr uint32_t SLM_BYTES = XCH_OFF + 2u * NSLICE * XT * TILE_S_BYTES;
static_assert(SLM_BYTES <= 65536, "SLM per WG must fit the 64 KB Xe-core SLM");

constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG_BIG = -1.0e30f;

// ---- small helpers -------------------------------------------------------------
// Runtime bit masks (kernel arguments): IGC cannot bound values masked by
// runtime constants, so the offset chains stay 32-bit (no 16-bit narrowing +
// repack movs -- the gemv-gguf-quant/iq2-xxs MASKARG lesson).
struct KMasks {
  uint32_t mFC, mC0, m3C, mF0, m0C, mFF0, m78, mF;
};

template <int SH>
ESIMD_INLINE simd<uint32_t, 16> shv(simd<uint32_t, 16> x) {
  if constexpr (SH > 0) return x << SH;
  else if constexpr (SH < 0) return x >> (-SH);
  else return x;
}

// dword holding slice byte K for all 16 tokens (lanes): kr[w*16 + t]
template <int K>
ESIMD_INLINE simd<uint32_t, 16> kdw(simd<uint32_t, KDW * 16>& kr) {
  return kr.template select<16, 1>((K >> 2) * 16);
}

// DPAS B tile (16 dims x 16 tokens, VNNI: dword row r = dim pair, lane = token)
// for K-step KS of this thread's slice, via the SLM code LUT. Offsets are
// computed straight from the little-endian dwords of the transposed load:
// slice byte k sits in dword k>>2 at bit 8*(k&3); codes are MSB-first.
template <int KS>
ESIMD_INLINE simd<half, 256> k_btile(simd<uint32_t, KDW * 16>& kr, const KMasks& mk) {
  simd<uint32_t, 128> B;
#pragma unroll
  for (int gg = 0; gg < 2; ++gg) {
    simd<uint32_t, 16> D0, D1, D2;
    constexpr int O0 = 6 * KS;
    if (gg == 0) { D0 = kdw<O0 + 0>(kr); D1 = kdw<O0 + 1>(kr); D2 = kdw<O0 + 2>(kr); }
    else         { D0 = kdw<O0 + 3>(kr); D1 = kdw<O0 + 4>(kr); D2 = kdw<O0 + 5>(kr); }
    // bit positions of the group's 3 bytes inside their dwords
    constexpr int PA0 = 8 * ((O0 + 0) & 3), PA1 = 8 * ((O0 + 1) & 3), PA2 = 8 * ((O0 + 2) & 3);
    constexpr int PB0 = 8 * ((O0 + 3) & 3), PB1 = 8 * ((O0 + 4) & 3), PB2 = 8 * ((O0 + 5) & 3);
#if KLUT_KIND == 0
    simd<uint32_t, 64> off;
    if (gg == 0) {
      off.select<16, 1>(0)  = shv<-PA0>(D0) & mk.mFC;                                        // c0 c1
      off.select<16, 1>(16) = (shv<6 - PA0>(D0) & mk.mC0) | (shv<-(PA1 + 2)>(D1) & mk.m3C);  // c2 c3
      off.select<16, 1>(32) = (shv<4 - PA1>(D1) & mk.mF0) | (shv<-(PA2 + 4)>(D2) & mk.m0C);  // c4 c5
      off.select<16, 1>(48) = shv<2 - PA2>(D2) & mk.mFC;                                     // c6 c7
    } else {
      off.select<16, 1>(0)  = shv<-PB0>(D0) & mk.mFC;
      off.select<16, 1>(16) = (shv<6 - PB0>(D0) & mk.mC0) | (shv<-(PB1 + 2)>(D1) & mk.m3C);
      off.select<16, 1>(32) = (shv<4 - PB1>(D1) & mk.mF0) | (shv<-(PB2 + 4)>(D2) & mk.m0C);
      off.select<16, 1>(48) = shv<2 - PB2>(D2) & mk.mFC;
    }
    B.select<64, 1>(64 * gg) = slm_gather<uint32_t, 64>(off);
#else
    // 12-bit quad index * 8: oa = (b0<<7) | ((b1>>1)&0x78) ; ob = ((b1&15)<<11) | (b2<<3)
    simd<uint32_t, 16> oa, ob;
    if (gg == 0) {
      oa = (shv<7 - PA0>(D0) & mk.mFF0 /*0x7F80*/) | (shv<-(PA1 + 1)>(D1) & mk.m78);
      ob = (shv<11 - PA1>(D1) & mk.mF /*0x7800*/) | (shv<3 - PA2>(D2) & mk.m0C /*0x7F8*/);
    } else {
      oa = (shv<7 - PB0>(D0) & mk.mFF0) | (shv<-(PB1 + 1)>(D1) & mk.m78);
      ob = (shv<11 - PB1>(D1) & mk.mF) | (shv<3 - PB2>(D2) & mk.m0C);
    }
#if KLUT_MSG32
    // node 6: one SIMD32 VS=2 message per 3-byte group: lanes 0-15 = oa (dims 0..3), 16-31 = ob (dims 4..7).
    // SoA result = physical B rows [R0, R2, R1, R3] of the group; the resident Q A tiles carry the same
    // dword-column swap (1<->2, 5<->6), done once in the prologue, so the dot product is unchanged.
    simd<uint32_t, 32> o2;
    o2.select<16, 1>(0) = oa;
    o2.select<16, 1>(16) = ob;
    B.select<64, 1>(64 * gg) = slm_gather<uint32_t, 64, 2>(o2);
#else
    B.select<32, 1>(64 * gg) = slm_gather<uint32_t, 32, 2>(oa);
    B.select<32, 1>(64 * gg + 32) = slm_gather<uint32_t, 32, 2>(ob);
#endif
#endif
  }
  return B.bit_cast_view<half>();
}

// DPAS B tile for PV N-tile J (16 dims x 16 tokens, VNNI: dword row = token
// pair, lane = dim). vr32[kp*CW + c] = {token 2kp u16 col c, token 2kp+1 u16 col c}
// u16 col c = dims 4c..4c+3 with nibble shift sh -> dim 4c + (sh ^ 1).
template <int J>
ESIMD_INLINE simd<half, 256> v_btile(simd<uint32_t, 8 * CW>& vr32) {
  simd<uint32_t, 128> B;
#if NSLICE == 4
  B = ((vr32 >> (4 * J)) & 0x000F000Fu) | 0x64006400u;
#else
#pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
      simd<uint32_t, 8> r = vr32.template select<8, 1>(kp * 8);
      B.select<8, 1>(kp * 16) = ((r >> (8 * J)) & 0x000F000Fu) | 0x64006400u;
      B.select<8, 1>(kp * 16 + 8) = ((r >> (8 * J + 4)) & 0x000F000Fu) | 0x64006400u;
    }
#endif
  simd<half, 256> Bh = B.bit_cast_view<half>();
#if !DIET_VFOLD
  Bh = Bh - half(1024.0f);   // exact: (1024 + n) - 1024 = n, n in 0..15
#endif                       // DIET_VFOLD: B = 1024 + n, the -1024*sum(A) term lives in z
  return Bh;
}

// physical row of tile i's first token (page ids resolved once per chunk)
ESIMD_INLINE int tile_row(simd<int32_t, CHUNK_PAGES>& phys, int i) {
  return phys[i >> 4] * PAGE + ((i & 15) << 4);
}

// ---------------------------------------------------------------------------
// phase 0: qh[h][r][d] = fp16(FWHT(q[sq][h*8+g][:])), r = sq*8 + g
// ---------------------------------------------------------------------------
// node 5: 2D-view butterfly. View cur as [N/(2H)][2H]; lower half = cols 0..H-1, upper = cols H..2H-1.
// Regions <2H;H,1> are legal SIMD16 regions for every H (node 4's 1-D stride-2H selects were
// scalarized for H>=8 -- harmless in the 48-item phase-0 kernel, catastrophic in a 512-thread
// prologue). Per element the math is the same a+b / a-b, so the result is bit-identical.
template <int H, int N>
ESIMD_INLINE void fwht_stage(simd<float, N>& cur) {
  constexpr int NB = N / (2 * H);
  auto v = cur.template bit_cast_view<float, NB, 2 * H>();
  simd<float, N / 2> a = v.template select<NB, 1, H, 1>(0, 0);
  simd<float, N / 2> b = v.template select<NB, 1, H, 1>(0, H);
  v.template select<NB, 1, H, 1>(0, 0) = a + b;
  v.template select<NB, 1, H, 1>(0, H) = a - b;
}

#ifndef P0_RANK_ITEMS
#define P0_RANK_ITEMS 128 // node 11 (ORDER 1|2): extra phase-0 items computing the physical-order ranks (MAX_PAGES/this pages each)
#endif
static_assert(MAX_PAGES % P0_RANK_ITEMS == 0, "P0_RANK_ITEMS must divide MAX_PAGES");
struct Phase0 {
  const bf16* q;
  half* qh;
  // node 10 (DYN=1 only): ticket counter reset + the per-call page order list
  const int32_t* block_table;
  const int32_t* seq_lens;
  int32_t* olist;     // [2][MAX_PAGES]: [0] physical page id of order position p, [1] valid tokens of that page
  uint32_t* dctr;     // [HKV][SPB] ticket counters
  void operator()(sycl::id<1> id) const SYCL_ESIMD_KERNEL {
    const int item = (int)id[0];          // h*24 + r
    if constexpr (DYN || ORDER) {                   // node 11: ORDER=1 also builds the order list for the static (DYN=0) map
      // phase 1 starts only after this kernel (in-order queue): plain stores suffice for the reset
      if constexpr (DYN) { if (item == 0) block_store<uint32_t, 4>(dctr, simd<uint32_t, 4>(0u)); }
      constexpr int PPI = 16;                       // order positions per item, items 0..15
      if constexpr (ORDER == 1 || ORDER == 2) {     // node 11: ranks on P0_RANK_ITEMS extra items, one 256-wide compare per page
        if (item >= HKV * ROWS) {
          const int seq_len = seq_lens[0];
          int n_pages = (seq_len + PAGE - 1) / PAGE;
          if (n_pages > MAX_PAGES) n_pages = MAX_PAGES;
          simd<int32_t, MAX_PAGES> all = block_load<int32_t, MAX_PAGES>(block_table);
          all.merge(simd<int32_t, MAX_PAGES>(0), (all < 0) | (all >= NPHYS));
          simd<int32_t, MAX_PAGES> li(0, 1);
          simd_mask<MAX_PAGES> aact = li < n_pages;
          constexpr int PPR = MAX_PAGES / P0_RANK_ITEMS;
          const int lb = (item - HKV * ROWS) * PPR;
#pragma unroll
          for (int k = 0; k < PPR; ++k) {
            const int lk = lb + k;
            int pk = block_table[lk];
            pk = (pk < 0 || pk >= NPHYS || lk >= n_pages) ? 0 : pk;
            simd_mask<MAX_PAGES> before = ((all < pk) | ((all == pk) & (li < lk))) & aact;
            int rk = 0;
#pragma unroll
            for (int c = 0; c < MAX_PAGES / 32; ++c) {
              simd_mask<32> mc = before.template select<32, 1>(32 * c);
              rk += (int)cbit(pack_mask(mc));
            }
            const int rs = (ORDER == 2 && n_pages == MAX_PAGES) ? (rk % NCHUNK) * CHUNK_PAGES + rk / NCHUNK : rk;
            int nt = seq_len - lk * PAGE;
            nt = nt < 0 ? 0 : (nt > PAGE ? PAGE : nt);
            const int pos = (lk < n_pages) ? rs : lk;
            olist[pos] = pk;
            olist[MAX_PAGES + pos] = nt;
          }
          return;
        }
      }
      if (!(ORDER == 1 || ORDER == 2) && item < MAX_PAGES / PPI) {
        const int seq_len = seq_lens[0];
        int n_pages = (seq_len + PAGE - 1) / PAGE;
        if (n_pages > MAX_PAGES) n_pages = MAX_PAGES;
        simd<int32_t, PPI> lp(item * PPI, 1);       // logical pages of this item
        simd<int32_t, PPI> ph = block_load<int32_t, PPI>(block_table + item * PPI);
        ph.merge(simd<int32_t, PPI>(0), (ph < 0) | (ph >= NPHYS));   // never an out-of-range page
        simd_mask<PPI> act = lp < n_pages;
        ph.merge(simd<int32_t, PPI>(0), !act);
        simd<int32_t, PPI> nt = simd<int32_t, PPI>(seq_len) - lp * PAGE;
        nt.merge(simd<int32_t, PPI>(0), nt < 0);
        nt.merge(simd<int32_t, PPI>(PAGE), nt > PAGE);
        simd<int32_t, PPI> pos = lp;                 // ORDER 0: identity
        if constexpr (false) {                      // node 11: superseded by the per-item rank path above (was ORDER 1|2 here)
          // rank among the active pages by (physical id, logical id): a permutation of 0..n_pages-1
          simd<int32_t, MAX_PAGES> all = block_load<int32_t, MAX_PAGES>(block_table);
          all.merge(simd<int32_t, MAX_PAGES>(0), (all < 0) | (all >= NPHYS));
          simd<int32_t, MAX_PAGES> li(0, 1);
          simd_mask<MAX_PAGES> aact = li < n_pages;
#pragma unroll
          for (int k = 0; k < PPI; ++k) {
            const int pk = ph[k], lk = item * PPI + k;
            simd_mask<MAX_PAGES> before = ((all < pk) | ((all == pk) & (li < lk))) & aact;
            simd<int32_t, MAX_PAGES> one = 0;
            one.merge(simd<int32_t, MAX_PAGES>(1), before);
            const int rk = reduce<int32_t>(one, std::plus<>());
            // node 11 ORDER=2: physical rank r -> chunk (r % NCHUNK), slot (r / NCHUNK): co-walking WGs read
            //   physically adjacent pages at the same time (stagger) instead of 4-page-strided ones (ORDER=1)
            const int rs = (ORDER == 2 && n_pages == MAX_PAGES) ? (rk % NCHUNK) * CHUNK_PAGES + rk / NCHUNK : rk;
            if (lk < n_pages) pos[k] = rs;
          }
        }
        simd<uint32_t, PPI> off = simd<uint32_t, PPI>(pos) * 4u;
        scatter<int32_t, PPI>(olist, off, ph);
        scatter<int32_t, PPI>(olist + MAX_PAGES, off, nt);
      }
    }
    const int h = item / ROWS, r = item % ROWS;
    const int sq = r / GROUP, g = r % GROUP;
    const bf16* src = q + ((size_t)sq * HQ + h * GROUP + g) * D;
    simd<bf16, D> qb = block_load<bf16, D>(src);
    simd<float, D> x = qb;
    fwht_stage<1, D>(x); fwht_stage<2, D>(x); fwht_stage<4, D>(x); fwht_stage<8, D>(x);
    fwht_stage<16, D>(x); fwht_stage<32, D>(x); fwht_stage<64, D>(x); fwht_stage<128, D>(x);
    simd<half, D> xh = x;
    block_store<half, D>(qh + (size_t)item * D, xh);
  }
};


// ---------------------------------------------------------------------------
// node 5: phase-0 fold (FWHT-Q in the phase-1 prologue)
// qa layout (same as node 4's load_2d from qh): qa[(mt*KSTEPS+ks)*128 + m*16 + d]
//   = fp16(FWHT(q_row(mt*8+m)))[s*DS + 16*ks + d]
// ---------------------------------------------------------------------------
template <int R>
ESIMD_INLINE void qa_put_row(simd<half, 128 * MT * KSTEPS>& qa, simd<half, DS> xs) {
  constexpr int mt = R / 8, m = R % 8;
#pragma unroll
  for (int ks = 0; ks < KSTEPS; ++ks)
    qa.template select<16, 1>((mt * KSTEPS + ks) * 128 + m * 16) = xs.template select<16, 1>(16 * ks);
}

// P0_MODE 1: full 256-pt FWHT per row (exactly phase 0's code), keep the own slice
template <int R>
ESIMD_INLINE void q_fold_full_row(const bf16* q, int h, int s, simd<half, 128 * MT * KSTEPS>& qa) {
  constexpr int sq = R / GROUP, g = R % GROUP;
  simd<bf16, D> qb = block_load<bf16, D>(q + ((size_t)sq * HQ + h * GROUP + g) * D);
  simd<float, D> x = qb;
  fwht_stage<1, D>(x); fwht_stage<2, D>(x); fwht_stage<4, D>(x); fwht_stage<8, D>(x);
  fwht_stage<16, D>(x); fwht_stage<32, D>(x); fwht_stage<64, D>(x); fwht_stage<128, D>(x);
  simd<half, D> xh = x;
  simd<half, DS> xs = xh.template select<DS, 1>(s * DS);
  qa_put_row<R>(qa, xs);
}
template <int... Rs>
ESIMD_INLINE void q_fold_full_rows(const bf16* q, int h, int s, simd<half, 128 * MT * KSTEPS>& qa,
                                   std::integer_sequence<int, Rs...>) {
  (q_fold_full_row<Rs>(q, h, s, qa), ...);
}

// P0_MODE 2: slice-local stride 1..DS/2 stages, cross-slice stride DS..D/2 stages via SLM.
// Valid for NSLICE = 4 (stride 64 = slice bit 0, stride 128 = slice bit 1).
constexpr uint32_t P0X_OFF = XCH_OFF;                    // [NSLICE][P0_RB][DS] fp32
constexpr uint32_t P0X_SLICE = (uint32_t)P0_RB * DS * 4;  // bytes per thread region
template <int RD>
ESIMD_INLINE void q_fold_slice_round(const bf16* q, int h, int s, simd<half, 128 * MT * KSTEPS>& qa) {
  constexpr int RB = P0_RB;
  simd<float, RB * DS> xl;
#pragma unroll
  for (int i = 0; i < RB; ++i) {
    const int r = RD * RB + i;
    const int sq = r / GROUP, g = r % GROUP;
    simd<bf16, DS> qb = block_load<bf16, DS>(q + ((size_t)sq * HQ + h * GROUP + g) * D + s * DS);
    xl.template select<DS, 1>(i * DS) = qb;
  }
  // stride 1..DS/2 stages: pairs never cross a DS block, so the RB rows transform in one vector
  fwht_stage<1, RB * DS>(xl); fwht_stage<2, RB * DS>(xl); fwht_stage<4, RB * DS>(xl);
  fwht_stage<8, RB * DS>(xl); fwht_stage<16, RB * DS>(xl); fwht_stage<32, RB * DS>(xl);
#pragma unroll
  for (int c = 0; c < RB * DS / 64; ++c)
    slm_block_store<float, 64>(P0X_OFF + (uint32_t)s * P0X_SLICE + c * 256, xl.template select<64, 1>(c * 64));
  barrier();
  // x[t] = slice t's stage-32 output. stage 64: y[t] = t&1 ? x[t-1]-x[t] : x[t]+x[t+1]
  // stage 128: z[s] = s&2 ? y[s-2]-y[s] : y[s]+y[s+2]   (lower +/- upper, exactly phase 0's order)
  const uint32_t ra = P0X_OFF + (uint32_t)(s & ~1) * P0X_SLICE;
  const uint32_t rb = P0X_OFF + (uint32_t)(s | 1) * P0X_SLICE;
  const uint32_t rc = P0X_OFF + (uint32_t)((s ^ 2) & ~1) * P0X_SLICE;
  const uint32_t rd = P0X_OFF + (uint32_t)((s ^ 2) | 1) * P0X_SLICE;
  simd<float, RB * DS> A, B, C, E;
#pragma unroll
  for (int c = 0; c < RB * DS / 64; ++c) {
    A.template select<64, 1>(c * 64) = slm_block_load<float, 64>(ra + c * 256);
    B.template select<64, 1>(c * 64) = slm_block_load<float, 64>(rb + c * 256);
    C.template select<64, 1>(c * 64) = slm_block_load<float, 64>(rc + c * 256);
    E.template select<64, 1>(c * 64) = slm_block_load<float, 64>(rd + c * 256);
  }
  simd<float, RB * DS> ys, ys2, z;
  if (s & 1) { ys = A - B; ys2 = C - E; }
  else       { ys = A + B; ys2 = C + E; }
  if (s & 2) z = ys2 - ys;
  else       z = ys + ys2;
  simd<half, RB * DS> zh = z;
#pragma unroll
  for (int i = 0; i < RB; ++i) {
    const int r = RD * RB + i;
    simd<half, DS> xs = zh.template select<DS, 1>(i * DS);
    const int mt = r / 8, m = r % 8;
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks)
      qa.template select<16, 1>((mt * KSTEPS + ks) * 128 + m * 16) = xs.template select<16, 1>(16 * ks);
  }
}

// ---------------------------------------------------------------------------
// node 5: in-kernel split-K merge (phase-2 fold)
// Source partial j: O block [ROWS][D] fp32 at srcO + j*ROWS*D (natural dims, no v_zero term),
// stats [3][32] fp32 at srcS + j*96 (m, l, z of the 24 rows). Thread s owns dims [s*DS, s*DS+DS).
// ---------------------------------------------------------------------------
constexpr int ST_STRIDE = 96;                       // floats per partial's stats record
constexpr auto P2_STP = sycl::ext::oneapi::experimental::properties{
    cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>};
constexpr uint32_t TKT_OFF = XCH_OFF;               // SLM: ticket broadcast (16 B)
constexpr uint32_t SN_OFF = XCH_OFF + 256;          // SLM: new-token score exchange (NSLICE*128 B)
#if P2_MODE == 2
static_assert(NCHUNK % MERGE_GROUP == 0, "MERGE_GROUP must divide NCHUNK");
constexpr int NGRP = NCHUNK / MERGE_GROUP;
#else
constexpr int NGRP = 1;
#endif
constexpr int NCTR = NGRP + 1;                       // counters per head: [groups..., head]

template <int NSRC, bool FINAL>
ESIMD_INLINE void merge_partials(const float* srcO, const float* srcS, int nvalid, int s, int h,
                                 float* dstO, float* dstS, const bf16* q, const bf16* k_new,
                                 const bf16* v_new, bf16* out, float newscale) {
  namespace ex = sycl::ext::oneapi::experimental;
  constexpr auto LDP = ex::properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
  constexpr auto STP = ex::properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>};
  simd<float, ROWS> M = NEG_BIG;
  simd<float, ROWS> sn0, sn1, sn2;
  if constexpr (FINAL) {
    // new (unquantized) MTP token scores, phase-2 math: (q*newscale) . k_new[t], t <= sq.
    // Thread s computes rows s*RO .. s*RO+RO-1, then the 24x3 scores are exchanged through SLM.
    constexpr int RO_ = ROWS / NSLICE;
    simd<float, 3 * D> kf;
#pragma unroll
    for (int t = 0; t < SQ; ++t) {
      simd<bf16, D> kb = block_load<bf16, D>(k_new + ((size_t)t * HKV + h) * D);
      kf.template select<D, 1>(t * D) = kb;
    }
    simd<float, 32> snb = NEG_BIG;
#pragma unroll
    for (int i = 0; i < RO_; ++i) {
      const int r = s * RO_ + i;
      const int sq = r / GROUP, g = r % GROUP;
      simd<bf16, D> qb = block_load<bf16, D>(q + ((size_t)sq * HQ + h * GROUP + g) * D);
      simd<float, D> qf = qb;
      qf *= newscale;
#pragma unroll
      for (int t = 0; t < SQ; ++t) {
        simd<float, D> pr = qf * simd<float, D>(kf.template select<D, 1>(t * D));
        const float dv = reduce<float>(pr, std::plus<>());
        snb[t * 8 + i] = (t <= sq) ? dv : NEG_BIG;
      }
    }
    slm_block_store<float, 32>(SN_OFF + (uint32_t)s * 128, snb);
    barrier();
    simd<float, 32 * NSLICE> all = slm_block_load<float, 32 * NSLICE>(SN_OFF);
#pragma unroll
    for (int s2 = 0; s2 < NSLICE; ++s2) {
      sn0.template select<RO_, 1>(s2 * RO_) = all.template select<RO_, 1>(s2 * 32 + 0);
      sn1.template select<RO_, 1>(s2 * RO_) = all.template select<RO_, 1>(s2 * 32 + 8);
      sn2.template select<RO_, 1>(s2 * RO_) = all.template select<RO_, 1>(s2 * 32 + 16);
    }
    M = max<float>(max<float>(sn0, sn1), sn2);
  }
  // pass 1: running max over the valid sources
#pragma unroll 8
  for (int j = 0; j < NSRC; ++j) {
    simd<float, 32> mv = block_load<float, 32>(srcS + (size_t)j * ST_STRIDE, LDP);
    simd<float, ROWS> m24 = mv.template select<ROWS, 1>(0);
    m24.merge(simd<float, ROWS>(NEG_BIG), simd_mask<ROWS>(j >= nvalid));
    M = max<float>(M, m24);
  }
  // pass 2: weighted sums
  simd<float, ROWS * DS> acc = 0.0f;
  simd<float, ROWS> L = 0.0f, Z = 0.0f;
#pragma unroll 2
  for (int j = 0; j < NSRC; ++j) {
    const float* sp = srcS + (size_t)j * ST_STRIDE;
    simd<float, 32> mv = block_load<float, 32>(sp, LDP);
    simd<float, 32> lv = block_load<float, 32>(sp + 32, LDP);
    simd<float, 32> zv = block_load<float, 32>(sp + 64, LDP);
    simd<float, ROWS> w = exp2(simd<float, ROWS>(mv.template select<ROWS, 1>(0)) - M);
    w.merge(simd<float, ROWS>(0.0f), simd_mask<ROWS>(j >= nvalid));
    L += w * simd<float, ROWS>(lv.template select<ROWS, 1>(0));
    Z += w * simd<float, ROWS>(zv.template select<ROWS, 1>(0));
    const float* op = srcO + (size_t)j * ROWS * D + s * DS;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      simd<float, DS> o = block_load<float, DS>(op + (size_t)r * D, LDP);
      acc.template select<DS, 1>(r * DS) += o * (float)w[r];
    }
  }
  if constexpr (!FINAL) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      block_store<float, DS>(dstO + (size_t)r * D + s * DS, acc.template select<DS, 1>(r * DS), STP);
    if (s == 0) {
      simd<float, 32> t = 0.0f;
      t.template select<ROWS, 1>(0) = M;
      block_store<float, 32>(dstS, t, STP);
      t.template select<ROWS, 1>(0) = L;
      block_store<float, 32>(dstS + 32, t, STP);
      t.template select<ROWS, 1>(0) = Z;
      block_store<float, 32>(dstS + 64, t, STP);
    }
  } else {
    simd<float, ROWS> wn0 = exp2(sn0 - M), wn1 = exp2(sn1 - M), wn2 = exp2(sn2 - M);
    L += wn0 + wn1 + wn2;
    simd<float, ROWS> inv = 1.0f / L;
    simd<float, 3 * DS> vf;
#pragma unroll
    for (int t = 0; t < SQ; ++t) {
      simd<bf16, DS> vb = block_load<bf16, DS>(v_new + ((size_t)t * HKV + h) * D + s * DS);
      vf.template select<DS, 1>(t * DS) = vb;
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int sq = r / GROUP, g = r % GROUP;
      simd<float, DS> a = acc.template select<DS, 1>(r * DS) + (float)Z[r];
      a += simd<float, DS>(vf.template select<DS, 1>(0)) * (float)wn0[r];
      a += simd<float, DS>(vf.template select<DS, 1>(DS)) * (float)wn1[r];
      a += simd<float, DS>(vf.template select<DS, 1>(2 * DS)) * (float)wn2[r];
      simd<float, DS> res = a * (float)inv[r];
      simd<bf16, DS> rb = res;
      block_store<bf16, DS>(out + ((size_t)sq * HQ + h * GROUP + g) * D + s * DS, rb);
    }
  }
}

// High-MLP merge for NSRC <= 16: all stats loaded once; O processed in tiles of
// MRB rows x MSG sources whose MRB*MSG loads are all issued into one buffer before any FMA
// (the streaming form above let IGC keep only ~3 loads in flight -> ~64 serialized L2 trips).
#ifndef MRB
#define MRB 6     // node 5 internal: merge rows per tile
#endif
#ifndef MSG
#define MSG 4     // node 5 internal: merge sources per tile (MRB*MSG loads of DS floats in flight)
#endif
#ifndef MPF
#define MPF 0     // node 5 internal (1 measured slower: tail probe 24.8 vs 16.3 us): 1 = after the ticket, L1-invalidate + prefetch every source row into L1, then cached loads
#endif
template <int NSRC, bool FINAL>
ESIMD_INLINE void merge_partials_mlp(const float* srcO, const float* srcS, int nvalid, int s, int h,
                                     float* dstO, float* dstS, const bf16* q, const bf16* k_new,
                                     const bf16* v_new, bf16* out, float newscale) {
  namespace ex = sycl::ext::oneapi::experimental;
  constexpr auto LDP = ex::properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
  constexpr auto STP = ex::properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::write_back>};
  constexpr int SGN = NSRC < MSG ? NSRC : MSG;
  static_assert(NSRC % SGN == 0 && ROWS % MRB == 0, "merge tiling");
#if MPF
  // no stale L1 lines may survive from an earlier call's merge on this core
  fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::local>();
  constexpr auto PFP = ex::properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
#pragma unroll
  for (int j = 0; j < NSRC; ++j)
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      prefetch<float, DS>(srcO + (size_t)j * ROWS * D + (size_t)r * D + s * DS, PFP);
  constexpr auto LDO = ex::properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
#else
  constexpr auto LDO = LDP;
#endif
  // ---- stats of every source, one round ----
  simd<float, NSRC * ST_STRIDE> st;
#pragma unroll
  for (int j = 0; j < NSRC; ++j)
#pragma unroll
    for (int k = 0; k < 3; ++k)
      st.template select<32, 1>(j * ST_STRIDE + k * 32) = block_load<float, 32>(srcS + (size_t)j * ST_STRIDE + k * 32, LDP);
  simd<float, ROWS> M = NEG_BIG;
  simd<float, ROWS> sn0, sn1, sn2;
  if constexpr (FINAL) {
    constexpr int RO_ = ROWS / NSLICE;
    simd<float, 3 * D> kf;
#pragma unroll
    for (int t = 0; t < SQ; ++t) {
      simd<bf16, D> kb = block_load<bf16, D>(k_new + ((size_t)t * HKV + h) * D);
      kf.template select<D, 1>(t * D) = kb;
    }
    simd<float, 32> snb = NEG_BIG;
#pragma unroll
    for (int i = 0; i < RO_; ++i) {
      const int r = s * RO_ + i;
      const int sq = r / GROUP, g = r % GROUP;
      simd<bf16, D> qb = block_load<bf16, D>(q + ((size_t)sq * HQ + h * GROUP + g) * D);
      simd<float, D> qf = qb;
      qf *= newscale;
#pragma unroll
      for (int t = 0; t < SQ; ++t) {
        simd<float, D> pr = qf * simd<float, D>(kf.template select<D, 1>(t * D));
        const float dv = reduce<float>(pr, std::plus<>());
        snb[t * 8 + i] = (t <= sq) ? dv : NEG_BIG;
      }
    }
    slm_block_store<float, 32>(SN_OFF + (uint32_t)s * 128, snb);
    barrier();
    simd<float, 32 * NSLICE> all = slm_block_load<float, 32 * NSLICE>(SN_OFF);
#pragma unroll
    for (int s2 = 0; s2 < NSLICE; ++s2) {
      sn0.template select<RO_, 1>(s2 * RO_) = all.template select<RO_, 1>(s2 * 32 + 0);
      sn1.template select<RO_, 1>(s2 * RO_) = all.template select<RO_, 1>(s2 * 32 + 8);
      sn2.template select<RO_, 1>(s2 * RO_) = all.template select<RO_, 1>(s2 * 32 + 16);
    }
    M = max<float>(max<float>(sn0, sn1), sn2);
  }
#pragma unroll
  for (int j = 0; j < NSRC; ++j) {
    simd<float, ROWS> m24 = st.template select<ROWS, 1>(j * ST_STRIDE);
    m24.merge(simd<float, ROWS>(NEG_BIG), simd_mask<ROWS>(j >= nvalid));
    M = max<float>(M, m24);
  }
  simd<float, NSRC * ROWS> W;
  simd<float, ROWS> L = 0.0f, Z = 0.0f;
#pragma unroll
  for (int j = 0; j < NSRC; ++j) {
    simd<float, ROWS> w = exp2(simd<float, ROWS>(st.template select<ROWS, 1>(j * ST_STRIDE)) - M);
    w.merge(simd<float, ROWS>(0.0f), simd_mask<ROWS>(j >= nvalid));
    W.template select<ROWS, 1>(j * ROWS) = w;
    L += w * simd<float, ROWS>(st.template select<ROWS, 1>(j * ST_STRIDE + 32));
    Z += w * simd<float, ROWS>(st.template select<ROWS, 1>(j * ST_STRIDE + 64));
  }
  simd<float, ROWS> wn0, wn1, wn2, inv;
  simd<float, 3 * DS> vf;
  if constexpr (FINAL) {
    wn0 = exp2(sn0 - M); wn1 = exp2(sn1 - M); wn2 = exp2(sn2 - M);
    L += wn0 + wn1 + wn2;
    inv = 1.0f / L;
#pragma unroll
    for (int t = 0; t < SQ; ++t) {
      simd<bf16, DS> vb = block_load<bf16, DS>(v_new + ((size_t)t * HKV + h) * D + s * DS);
      vf.template select<DS, 1>(t * DS) = vb;
    }
  } else if (s == 0) {
    simd<float, 32> t = 0.0f;
    t.template select<ROWS, 1>(0) = M;
    block_store<float, 32>(dstS, t, STP);
    t.template select<ROWS, 1>(0) = L;
    block_store<float, 32>(dstS + 32, t, STP);
    t.template select<ROWS, 1>(0) = Z;
    block_store<float, 32>(dstS + 64, t, STP);
  }
  // ---- O tiles ----
#pragma unroll
  for (int rb = 0; rb < ROWS / MRB; ++rb) {
    simd<float, MRB * DS> a = 0.0f;
#pragma unroll
    for (int jg = 0; jg < NSRC / SGN; ++jg) {
      simd<float, SGN * MRB * DS> buf;
#pragma unroll
      for (int jj = 0; jj < SGN; ++jj)
#pragma unroll
        for (int r = 0; r < MRB; ++r)
          buf.template select<DS, 1>((jj * MRB + r) * DS) = block_load<float, DS>(
              srcO + (size_t)(jg * SGN + jj) * ROWS * D + (size_t)(rb * MRB + r) * D + s * DS, LDO);
#pragma unroll
      for (int jj = 0; jj < SGN; ++jj)
#pragma unroll
        for (int r = 0; r < MRB; ++r)
          a.template select<DS, 1>(r * DS) += simd<float, DS>(buf.template select<DS, 1>((jj * MRB + r) * DS)) *
                                              (float)W[(jg * SGN + jj) * ROWS + rb * MRB + r];
    }
#pragma unroll
    for (int r = 0; r < MRB; ++r) {
      const int row = rb * MRB + r;
      if constexpr (!FINAL) {
        block_store<float, DS>(dstO + (size_t)row * D + s * DS, a.template select<DS, 1>(r * DS), STP);
      } else {
        const int sq = row / GROUP, g = row % GROUP;
        simd<float, DS> o = a.template select<DS, 1>(r * DS) + (float)Z[row];
        o += simd<float, DS>(vf.template select<DS, 1>(0)) * (float)wn0[row];
        o += simd<float, DS>(vf.template select<DS, 1>(DS)) * (float)wn1[row];
        o += simd<float, DS>(vf.template select<DS, 1>(2 * DS)) * (float)wn2[row];
        simd<float, DS> res = o * (float)inv[row];
        simd<bf16, DS> rbv = res;
        block_store<bf16, DS>(out + ((size_t)sq * HQ + h * GROUP + g) * D + s * DS, rbv);
      }
    }
  }
}

// P0_MODE 3: phase 0 inside the WG prologue, through memory. Thread s transforms rows s, s+4, ...
// (full 256-pt FWHT, phase 0's exact math) and stores them to the qh scratch -- every WG of
// head h writes bit-identical bytes, so concurrent writers are benign. After a group-scope
// fence + barrier, qa is loaded with node 4's exact load_2d, so the hot loop's register
// dataflow is unchanged from node 4.
#ifndef P0_DPAS
#define P0_DPAS 1   // node 5 internal (P0_MODE 3): 1 = low 4 stages as one DPAS per 16-dim group (H16 B tile), 0 = butterflies
#endif
// FWHT_256 = H16 (x) H16. Low stages (stride 1..8, inside a 16-dim group) = right-multiply of the
// [8 rows x 16] group tile by the Sylvester H16 -> one dpas<8,8,float,float,bf16,bf16> per group
// (bf16 x +-1 products are exact; the fp32 16-term sum is exact for bf16 inputs of normal range,
// i.e. the same values phase 0's 4 butterfly stages produce). High stages (stride 16..128 = group
// stride 1..8) are whole-tile fp32 butterflies in phase 0's order. One M-tile (8 rows) per thread.
ESIMD_INLINE void q_fold_to_qh_dpas(const bf16* q, half* qh, int h, int s) {
  if (s < MT) {
    const int mt = s;
    simd<uint32_t, 256> i(0, 1);
    simd<uint32_t, 256> k = ((i >> 5) << 1) | (i & 1u);
    simd<uint32_t, 256> n = (i >> 1) & 15u;
    simd<uint32_t, 256> par = cbit(simd<uint32_t, 256>(k & n)) & 1u;
    simd<uint16_t, 256> hb = 0x3F80;
    hb.merge(simd<uint16_t, 256>(0xBF80), par != 0u);
    simd<bf16, 256> H16 = hb.bit_cast_view<bf16>();
    const bf16* qb = q + ((size_t)mt * HQ + h * GROUP) * D;   // rows sq=mt, q heads h*8..h*8+7: pitch D
    simd<float, 16 * 128> Y;
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      simd<bf16, 128> A = load_2d<bf16, 16, 8, 1, false, false>(qb, D * 2 - 1, 8 - 1, D * 2 - 1, g * 16, 0);
      Y.template select<128, 1>(g * 128) =
          xmx::dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(0.0f), H16, A);
    }
#pragma unroll
    for (int HH = 1; HH < 16; HH <<= 1)
#pragma unroll
      for (int g = 0; g < 16; ++g)
        if ((g & HH) == 0) {
          simd<float, 128> a = Y.template select<128, 1>(g * 128);
          simd<float, 128> b = Y.template select<128, 1>((g + HH) * 128);
          Y.template select<128, 1>(g * 128) = a + b;
          Y.template select<128, 1>((g + HH) * 128) = a - b;
        }
    half* ob = qh + ((size_t)h * ROWS + mt * 8) * D;
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      simd<half, 128> yh = Y.template select<128, 1>(g * 128);
      store_2d<half, 16, 8>(ob, D * 2 - 1, 8 - 1, D * 2 - 1, g * 16, 0, yh);
    }
  }
}
#ifndef P0K_DPAS
#define P0K_DPAS 0   // node 5 internal: 1 = phase-0 kernel as 6 DPAS threads (measured 2.19 us vs 1.96 us for 48 butterfly items -> off)
#endif
struct Phase0Dpas {
  const bf16* q;
  half* qh;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int t = (int)it.get_global_id(0);   // h * MT + mt
    q_fold_to_qh_dpas(q, qh, t / MT, t % MT);
  }
};
// P0_MODE 4: register-direct DPAS fold. Thread s needs dims [64s, 64s+64) = output groups 4s..4s+3
// (g = 4a + b). Per M-tile: Y1[g] = group tile x H16 (one DPAS each, = phase 0's stride-1..8 stages);
// stride-16/32 stages (group bits b) as full butterflies; stride-64/128 stages (group bits a)
// evaluated only for a = s, in phase 0's exact lower +/- upper order. Output tile [8 rows x 16]
// = qa A tile (mt, ks=b) directly.
ESIMD_INLINE void q_fold_dpas_direct(const bf16* q, int h, int s, simd<half, 128 * MT * KSTEPS>& qa) {
  static_assert(NSLICE == 4 && KSTEPS == 4, "P0_MODE 4 assumes NSLICE=4 (64-dim slices)");
  simd<uint32_t, 256> i(0, 1);
  simd<uint32_t, 256> k = ((i >> 5) << 1) | (i & 1u);
  simd<uint32_t, 256> n = (i >> 1) & 15u;
  simd<uint32_t, 256> par = cbit(simd<uint32_t, 256>(k & n)) & 1u;
  simd<uint16_t, 256> hb = 0x3F80;
  hb.merge(simd<uint16_t, 256>(0xBF80), par != 0u);
  simd<bf16, 256> H16 = hb.bit_cast_view<bf16>();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const bf16* qb = q + ((size_t)mt * HQ + h * GROUP) * D;
    simd<float, 16 * 128> Y;
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      simd<bf16, 128> A = load_2d<bf16, 16, 8, 1, false, false>(qb, D * 2 - 1, 8 - 1, D * 2 - 1, g * 16, 0);
      Y.template select<128, 1>(g * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(simd<float, 128>(0.0f), H16, A);
    }
    // group stride 1, 2 (dim stride 16, 32): full butterflies, phase-0 order
#pragma unroll
    for (int HH = 1; HH < 4; HH <<= 1)
#pragma unroll
      for (int g = 0; g < 16; ++g)
        if ((g & HH) == 0) {
          simd<float, 128> a = Y.template select<128, 1>(g * 128);
          simd<float, 128> b = Y.template select<128, 1>((g + HH) * 128);
          Y.template select<128, 1>(g * 128) = a + b;
          Y.template select<128, 1>((g + HH) * 128) = a - b;
        }
    // group stride 4 (a bit 0) then 8 (a bit 1), only for a = s:
    //   y[t] = t&1 ? Z[t-1]-Z[t] : Z[t]+Z[t+1];  z[s] = s&2 ? y[s-2]-y[s] : y[s]+y[s+2]
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      simd<float, 128> z;
      // Z[a] = Y[4a+b]
      auto Z = [&](int a) SYCL_ESIMD_FUNCTION -> simd<float, 128> { return Y.template select<128, 1>((4 * a + b) * 128); };
      if (s == 0)      { simd<float, 128> y0 = Z(0) + Z(1), y2 = Z(2) + Z(3); z = y0 + y2; }
      else if (s == 1) { simd<float, 128> y1 = Z(0) - Z(1), y3 = Z(2) - Z(3); z = y1 + y3; }
      else if (s == 2) { simd<float, 128> y0 = Z(0) + Z(1), y2 = Z(2) + Z(3); z = y0 - y2; }
      else             { simd<float, 128> y1 = Z(0) - Z(1), y3 = Z(2) - Z(3); z = y1 - y3; }
      qa.template select<128, 1>((mt * KSTEPS + b) * 128) = z;
    }
  }
}
ESIMD_INLINE void q_fold_to_qh(const bf16* q, half* qh, int h, int s) {
#pragma unroll 1
  for (int r = s; r < ROWS; r += NSLICE) {
    const int sq = r / GROUP, g = r % GROUP;
    simd<bf16, D> qb = block_load<bf16, D>(q + ((size_t)sq * HQ + h * GROUP + g) * D);
    simd<float, D> x = qb;
    fwht_stage<1, D>(x); fwht_stage<2, D>(x); fwht_stage<4, D>(x); fwht_stage<8, D>(x);
    fwht_stage<16, D>(x); fwht_stage<32, D>(x); fwht_stage<64, D>(x); fwht_stage<128, D>(x);
    simd<half, D> xh = x;
    block_store<half, D>(qh + ((size_t)h * ROWS + r) * D, xh);
  }
}

// ---------------------------------------------------------------------------
// phase 1: KV walk, partial (O, m, l, z) per (head, chunk, row)
// ---------------------------------------------------------------------------
// QK partial for one 16-token tile: acc[mt] = Q_slice[mt] . K_slice^T
// (explicit per-step templates: a runtime-looking `if (ks==..)` chain inside a
//  pragma-unrolled loop was NOT unrolled by the compiler -- measured)
template <int KS>
ESIMD_INLINE void qk_step(simd<float, 384>& accs, simd<uint32_t, KDW * 16>& kr,
                          simd<half, 128 * MT * KSTEPS>& qa, const KMasks& mk) {
  simd<half, 256> Bk = k_btile<KS>(kr, mk);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
    accs.select<128, 1>(mt * 128) = xmx::dpas<8, 8, float, float, half, half>(
        simd<float, 128>(accs.select<128, 1>(mt * 128)), Bk,
        simd<half, 128>(qa.select<128, 1>((mt * KSTEPS + KS) * 128)));
}
ESIMD_INLINE void qk_tile(simd<float, 384>& accs, simd<uint32_t, KDW * 16>& kr,
                          simd<half, 128 * MT * KSTEPS>& qa, const KMasks& mk) {
  accs = 0.0f;
  qk_step<0>(accs, kr, qa, mk);
  if constexpr (KSTEPS > 1) qk_step<(KSTEPS > 1 ? 1 : 0)>(accs, kr, qa, mk);
  if constexpr (KSTEPS > 2) qk_step<(KSTEPS > 2 ? 2 : 0)>(accs, kr, qa, mk);
  if constexpr (KSTEPS > 3) qk_step<(KSTEPS > 3 ? 3 : 0)>(accs, kr, qa, mk);
}

// PV for one tile: O[mt][j] += A[mt] . Vn[j]
template <int J>
ESIMD_INLINE void pv_step(simd<float, 128 * MT * NJ>& O, simd<uint32_t, 8 * CW>& vrx,
                          simd<half, 128 * MT>& pa) {
  simd<half, 256> Bv = v_btile<J>(vrx);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
    O.select<128, 1>((mt * NJ + J) * 128) = xmx::dpas<8, 8, float, float, half, half>(
        simd<float, 128>(O.select<128, 1>((mt * NJ + J) * 128)), Bv,
        simd<half, 128>(pa.select<128, 1>(mt * 128)));
}
ESIMD_INLINE void pv_tile(simd<float, 128 * MT * NJ>& O, simd<uint32_t, 8 * CW>& vrx,
                          simd<half, 128 * MT>& pa) {
  pv_step<0>(O, vrx, pa);
  if constexpr (NJ > 1) pv_step<(NJ > 1 ? 1 : 0)>(O, vrx, pa);
  if constexpr (NJ > 2) pv_step<(NJ > 2 ? 2 : 0)>(O, vrx, pa);
  if constexpr (NJ > 3) pv_step<(NJ > 3 ? 3 : 0)>(O, vrx, pa);
}

ESIMD_INLINE void rescale_rows(simd<float, 128 * MT * NJ>& O, simd<float, ROWS> alpha) {
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    simd<float, 128> ab = alpha.replicate_vs_w_hs<8, 1, 16, 0>(mt * 8);
#pragma unroll
    for (int j = 0; j < NJ; ++j) O.select<128, 1>((mt * NJ + j) * 128) *= ab;
  }
}

// generic row reductions over [NR][16]
template <int NR>
ESIMD_INLINE simd<float, NR> rmax16(simd<float, NR * 16>& s) {
  auto s2 = s.template bit_cast_view<float, NR, 16>();
  simd<float, NR * 8> a;
#if DIET_TREE
  if constexpr (NR % 2 == 0) {   // level 1 as 16-lane row-pair ops: <16;8,1> spans 2 GRFs (legal, no mov)
#pragma unroll
    for (int p = 0; p < NR / 2; ++p)
      a.template select<16, 1>(16 * p) = max<float>(simd<float, 16>(s2.template select<2, 1, 8, 1>(2 * p, 0)),
                                                    simd<float, 16>(s2.template select<2, 1, 8, 1>(2 * p, 8)));
  } else
#endif
  {
    a = s2.template select<NR, 1, 8, 1>(0, 0);
    a = max<float>(a, simd<float, NR * 8>(s2.template select<NR, 1, 8, 1>(0, 8)));
  }
  auto a2 = a.template bit_cast_view<float, NR, 8>();
  simd<float, NR * 4> b = a2.template select<NR, 1, 4, 1>(0, 0);
  b = max<float>(b, simd<float, NR * 4>(a2.template select<NR, 1, 4, 1>(0, 4)));
  auto b2 = b.template bit_cast_view<float, NR, 4>();
  simd<float, NR * 2> c = b2.template select<NR, 1, 2, 1>(0, 0);
  c = max<float>(c, simd<float, NR * 2>(b2.template select<NR, 1, 2, 1>(0, 2)));
  simd<float, NR> d = c.template select<NR, 2>(0);
  return max<float>(d, simd<float, NR>(c.template select<NR, 2>(1)));
}
template <int NR>
ESIMD_INLINE simd<float, NR> rsum16(simd<float, NR * 16>& s) {
  auto s2 = s.template bit_cast_view<float, NR, 16>();
  simd<float, NR * 8> a;
#if DIET_TREE
  if constexpr (NR % 2 == 0) {
#pragma unroll
    for (int p = 0; p < NR / 2; ++p)
      a.template select<16, 1>(16 * p) = s2.template select<2, 1, 8, 1>(2 * p, 0) + s2.template select<2, 1, 8, 1>(2 * p, 8);
  } else
#endif
  a = s2.template select<NR, 1, 8, 1>(0, 0) + s2.template select<NR, 1, 8, 1>(0, 8);
  auto a2 = a.template bit_cast_view<float, NR, 8>();
  simd<float, NR * 4> b = a2.template select<NR, 1, 4, 1>(0, 0) + a2.template select<NR, 1, 4, 1>(0, 4);
  auto b2 = b.template bit_cast_view<float, NR, 4>();
  simd<float, NR * 2> c = b2.template select<NR, 1, 2, 1>(0, 0) + b2.template select<NR, 1, 2, 1>(0, 2);
  return c.template select<NR, 2>(0) + c.template select<NR, 2>(1);
}

// online-softmax step on NR rows of scores (already scaled+masked):
// updates (m, l, z) and returns P (fp32) relative to the new m; alpha = rescale factor
template <int NR>
ESIMD_INLINE simd<float, NR * 16> softmax_rows(simd<float, NR * 16>& S, simd<float, 16> vz,
                                               simd<float, NR>& m, simd<float, NR>& l,
                                               simd<float, NR>& z, simd<float, NR>& alpha) {
  simd<float, NR> tmax = rmax16<NR>(S);
  simd<float, NR> mnew = max<float>(m, tmax);
  alpha = exp2(m - mnew);
  alpha.merge(simd<float, NR>(1.0f), tmax <= m);   // exactly 1 when the row max did not grow
  m = mnew;
  simd<float, NR * 16> P = exp2(S - simd<float, NR * 16>(m.template replicate_vs_w_hs<NR, 1, 16, 0>(0)));
  simd<float, NR * 16> Pz = P * vz.template replicate<NR>();
  l = l * alpha + rsum16<NR>(P);
  z = z * alpha + rsum16<NR>(Pz);
  return P;
}

#ifndef XCHG_MODE
#define XCHG_MODE 1   // 0: all-reduce (every thread sums all partials, redundant softmax)
                      // 1: reduce-scatter (thread s owns ROWS/NSLICE rows' softmax, A broadcast)
#endif
static_assert(!ORDER || XCHG_MODE == 1 || DYN, "node 11: ORDER on the static map is wired for the XCHG_MODE=1 path only");
#if XCHG_MODE == 1
static_assert(XCHG_TOKENS == 16, "XCHG_MODE 1 pipelines one tile per barrier (XCHG_TOKENS=16)");
#endif
constexpr int RO = ROWS / NSLICE;                       // rows owned per thread (mode 1)
#ifndef S_SLOTS
#define S_SLOTS (QK_AHEAD > 0 && QKA_SLOTS == 2 ? 2 : 1)     // mode 1: 1 = single S slot (8 KB SLM -> 8 WG/core); 2 = ping-pong (14.3 KB -> 16 KB grid, 4 WG/core)
#endif
#ifndef SYNC_MODE
#define SYNC_MODE 2   // 0: full barriers only; 1: split named-barrier WAR (S_SLOTS=1); 2: 1 + split named-barrier RAW
#endif
#ifndef WAR_FENCE
#define WAR_FENCE 1   // SLM fence before the WAR arrive (orders this thread's S reads before the signal)
#endif
#ifndef RES_PROBE
#define RES_PROBE 0   // diagnostic only: max co-resident phase-1 WGs via a live-WG atomic counter
#endif
static_assert(S_SLOTS == 1 || S_SLOTS == 2, "S_SLOTS 1|2");
static_assert(QK_AHEAD >= 0 && QK_AHEAD <= 3, "QK_AHEAD 0..3");
static_assert(K_LEAD == 1 || K_LEAD == 2, "K_LEAD 1|2");
static_assert(QK_AHEAD > 0 || K_LEAD == 1, "QK_AHEAD=0 is the node-6 schedule: K_LEAD must be 1");
static_assert(QK_AHEAD == 0 || (XCHG_MODE == 1 && SYNC_MODE == 2 && DIET_RING && DIET_PAYLOAD),
              "QK_AHEAD>0 is implemented on the node-6 default path (reduce-scatter, split RAW, ping-pong ring)");
static_assert(XCHG_SKIP == 0 || (XCHG_MODE == 1 && SYNC_MODE == 2), "XCHG_SKIP on the split-RAW path only");
static_assert(SYNC_MODE >= 0 && SYNC_MODE <= 2, "SYNC_MODE 0..2");
constexpr bool QKE = (QK_AHEAD > 0 && QKA_SLOTS == 2);           // node 7: early S store into the 2nd slot
static_assert(!QKE || S_SLOTS == 2, "QKA_SLOTS=2 needs S_SLOTS=2");
static_assert(QK_AHEAD == 0 || QKE || S_SLOTS == 1, "QKA_SLOTS=1 keeps the single S slot");
static_assert(QK_AHEAD != 3 || QKE, "QK_AHEAD=3 needs QKA_SLOTS=2");
// node 7: with the early store into the 2nd slot, S_{i+1} overwrites S_{i-1}. QK_AHEAD=1 stores inside the RAW_i
// window (before wait(RAW_i)) -> needs the WAR barrier; QK_AHEAD=2/3 store after wait(RAW_i), and every thread's
// arrive(RAW_i) already follows its read of S_{i-1} -> the WAR barrier is redundant and dropped.
#ifndef QK_LD_ORDER
#define QK_LD_ORDER 1     // node 7 impl (QK_AHEAD=1): 0 = issue_next loads, then QK(i+1); 1 = QK(i+1)+S store first, then the loads
#endif                    //   (the in-window gathers/dpas otherwise sit behind sync.allrd on just-issued global loads)
#ifndef FORCE_WAR
#define FORCE_WAR 0       // node 7 impl attribution: 1 = keep the (redundant) WAR named barrier with 2 S slots
#endif
static_assert(!(QK_AHEAD == 1 && QK_LD_ORDER == 1 && K_LEAD == 1), "K_LEAD=1 loads K(i+1) in window i: it must precede QK(i+1) (QK_LD_ORDER=0)");
static_assert(!(FORCE_WAR && QK_AHEAD == 3), "QK_AHEAD=3 stores after its own WAR arrive: FORCE_WAR unsupported");
constexpr bool QKE_WAR = QKE && (QK_AHEAD == 1 || FORCE_WAR);
constexpr bool USE_WAR_NB = (((S_SLOTS == 1 || FORCE_WAR) && !QKE) || QKE_WAR) && (SYNC_MODE >= 1);   // split WAR on the single S slot
constexpr bool USE_RAW_NB = (SYNC_MODE == 2);                     // split RAW (S/A/alpha visibility)
constexpr bool USE_NB = USE_WAR_NB || USE_RAW_NB;
constexpr uint8_t NB_WAR = 1, NB_RAW = 2;   // id 0 is left to barrier(); node 6: sub-group sg uses NB_WAR+2sg / NB_RAW+2sg
static_assert(WG_CHUNKS == 1 || (XCHG_MODE == 1 && SYNC_MODE == 2),
              "WG_CHUNKS>1: the tile loop may only use per-sub-group named barriers (no full barrier())");
// node 8: one WAR/RAW pair per (chunk sub-group, sub-stream) k = sg*SPB + sp, plus one fold barrier per chunk
constexpr int NSTREAM = WG_CHUNKS * SPB;                 // sub-stream groups per WG
constexpr int WG_THREADS = NSLICE * SPB * WG_CHUNKS;
static_assert(WG_THREADS <= 32, "doubleGRF: <= 32 threads per WG");
static_assert(SPB == 1 || (XCHG_MODE == 1 && SYNC_MODE == 2 && DIET_RING && DIET_PAYLOAD && QK_AHEAD == 0 && !XCHG_SKIP &&
                           P0_MODE == 0 && P2_MODE == 0 && PF_DIST == 0 && PF2_OWN == 0 && PF2_POS == 0),
              "SPB>1 is implemented on the node-7 default path only");
constexpr uint8_t NB_FOLD = (uint8_t)(1 + 2 * NSTREAM);  // + sg
constexpr int NB_COUNT = USE_NB ? 2 * NSTREAM + 1 + (SPB_FOLD ? WG_CHUNKS : 0) : 0;
static_assert(NB_COUNT <= 32, "<= 32 named barriers");
ESIMD_INLINE void nb_arrive(uint8_t id) { __esimd_nbarrier_arrive(id, 0, NSLICE, NSLICE); }
ESIMD_INLINE void nb_wait(uint8_t id) { __esimd_nbarrier(0, id, NSLICE); }
// node 8: chunk-wide (all SPB sub-streams) fold barrier
ESIMD_INLINE void nb_sync_chunk(uint8_t id) {
  fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();   // SLM stores visible before the signal
  __esimd_nbarrier_arrive(id, 0, NSLICE * SPB, NSLICE * SPB);
  __esimd_nbarrier(0, id, NSLICE * SPB);
}
constexpr int SPAR = S_SLOTS;   // number of S buffers in mode 1
constexpr uint32_t A_OFF = XCH_OFF + (XCHG_MODE == 1 ? (uint32_t)SPAR : 2u) * NSLICE * XT * TILE_S_BYTES;  // [2][24x16 half]
constexpr uint32_t AL_OFF = A_OFF + 2u * ROWS * 16 * 2;                // [2][24 float] (+pad)
constexpr uint32_t SLM_BYTES1 = AL_OFF + 2u * 32 * 4;
#ifndef SLM_PAD
#define SLM_PAD 0     // diagnostic only (residency probe): extra unused SLM bytes per WG
#endif
// node 6: WG_CHUNKS independent NSLICE-thread chunk sub-groups per WG share ONE K LUT
// SLM = [LUT][sub-group 0: S slot | A ping-pong | alpha ping-pong][sub-group 1] ...
constexpr uint32_t SG_BYTES = SLM_BYTES1 - XCH_OFF;          // per-sub-group exchange region (7936 B at S_SLOTS=1)
static_assert(SG_BYTES % 256 == 0, "sub-group regions stay 256 B aligned");
// node 10: one 64 B next-unit publish slot per sub-stream (DYN only) after the exchange regions
constexpr uint32_t TKD_OFF = (XCHG_MODE == 1 ? XCH_OFF + (uint32_t)NSTREAM * SG_BYTES : SLM_BYTES);
constexpr uint32_t SLM_TOTAL = TKD_OFF + (DYN ? (uint32_t)NSTREAM * 64u : 0u) + SLM_PAD;
// node 8 fold staging (aliased onto the chunk's SPB contiguous sub-stream regions once every thread of the
// chunk has left its tile loop): per round one M-tile of O (NSLICE x 512 fp32) + the stats records
constexpr uint32_t FOLD_O_BYTES = (uint32_t)NSLICE * 128 * NJ * 4;
constexpr uint32_t FOLD_ST_OFF = FOLD_O_BYTES;                       // [SPB][3][32] fp32 (m, l, z per sub-stream)
static_assert(!SPB_FOLD || FOLD_ST_OFF + (uint32_t)SPB * 3 * 128 <= (uint32_t)SPB * SG_BYTES,
              "fold staging must fit the chunk's sub-stream regions");
// node 12: after the fold, the writers publish the merged l, z of their owned rows here so every writer
// thread can z-fold + l-normalize all 24 rows of its dim slice before the fp16 partial store
constexpr uint32_t LZ_OFF = FOLD_ST_OFF + (uint32_t)SPB * 384;      // [2][32] fp32 (l, z of the 24 rows)
static_assert(!PART_FP16 || (SPB_FOLD && XCHG_MODE == 1 && P2_MODE == 0 && !DYN),
              "PART_FP16=1 is wired for node 11's default skeleton (SPB=2 fold, XCHG_MODE=1, P2_MODE=0, DYN=0)");
static_assert(!PART_FP16 || LZ_OFF + 256 <= (uint32_t)SPB * SG_BYTES, "l/z exchange must fit the chunk's regions");
static_assert(SLM_TOTAL <= 65536, "SLM per WG must fit the 64 KB per-WG SLM limit");
// node 6: residency budget instead of node 2's 8 KB grid assert. Launch = HKV*NCHUNK/WG_CHUNKS WGs
// over 32 Xe cores; all of them must be co-resident inside the 153.6 KB/core proven by node 2's probe.
constexpr int NWG1 = DYN ? HKV * NWGH : HKV * NCHUNK / WG_CHUNKS;
constexpr int WG_PER_CORE = (NWG1 + 31) / 32;
static_assert(SLM_PAD > 0 || (uint64_t)WG_PER_CORE * SLM_TOTAL <= 153600u,
              "all phase-1 WGs must fit the proven 153.6 KB/core co-resident SLM budget");

struct Phase1 {
  const uint8_t* k_packed;
  const uint8_t* v_packed;
  const half* k_scale;
  const half* v_scale;
  const half* v_zero;
  const float* key_centroids;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const half* qh;
  float* opart;     // [HKV][NCHUNK][ROWS][D]   unnormalized O (without the v_zero term)
  float* stats;     // P2_MODE 0: [HKV][3][ROWS][NCHUNK] chunk-contiguous; P2_MODE>0: [HKV][NCHUNK][3][32]
  float kscale_c;   // attn_scale / D * log2e
  KMasks mk;
  uint32_t* res_ctr;   // RES_PROBE only: [0] live WGs, [1] max live WGs
  // ---- node 5 (P0/P2 folds) ----
  const bf16* q;       // raw bf16 q [SQ][HQ][D] (P0 fold + MTP new-token scores)
  const bf16* k_new;
  const bf16* v_new;
  bf16* out;
  float* gpart;        // P2_MODE 2: [HKV][NGRP][ROWS][D] group partial O
  float* gstats;       // P2_MODE 2: [HKV][NGRP][3][32]
  uint32_t* ctr;       // P2_MODE>0: [HKV][NCTR] self-resetting tickets
  float newscale;      // attn_scale * log2e (new tokens)
  // ---- node 10 (DYN) ----
  const int32_t* olist;   // [2][MAX_PAGES] order list from phase 0 (phys id, valid tokens)
  uint32_t* dctr;         // [HKV][SPB] ticket counters (reset by phase 0)
  uint32_t* diag;         // DYN_DIAG: [HKV][NWGH][SPB][8] u32

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    slm_init<SLM_TOTAL>();
    if constexpr (USE_NB) named_barrier_init<(USE_NB ? NB_COUNT : 1)>();
    const int wg = (int)it.get_group(0);
    const int lid = (int)it.get_local_id(0);
    // node 6: WG = WG_CHUNKS sub-groups of NSLICE slice threads; sub-group sg owns chunk cg*WG_CHUNKS+sg
    // node 8: lid = (sg * SPB + sp) * NSLICE + s
    const int kst = (WG_CHUNKS == 1 && SPB == 1) ? 0 : lid / NSLICE;   // sub-stream group index in the WG
    const int sg = SPB == 1 ? kst : kst / SPB;
    const int sp = SPB == 1 ? 0 : kst % SPB;
    const int s = (WG_CHUNKS == 1 && SPB == 1) ? lid : lid % NSLICE;
    const int h = wg % HKV;              // head fastest: both heads of a chunk adjacent (shared K lines)
    const int chunk = (wg / HKV) * WG_CHUNKS + sg;
    const uint32_t sgb = (uint32_t)kst * SG_BYTES;          // this sub-stream's exchange region offset
    const uint8_t nbw = (uint8_t)(NB_WAR + 2 * kst), nbr = (uint8_t)(NB_RAW + 2 * kst);
    // node 8: chunk tile of this sub-stream's local tile j
    auto gtile = [&](int j) SYCL_ESIMD_FUNCTION -> int {
      if constexpr (SPB == 1) return j;
      else if constexpr (SPB_MODE == 0) return j * SPB + sp;
      else return sp * HT + j;
    };
    (void)sp; (void)gtile;
    (void)nbw; (void)nbr; (void)sgb;
    // K code LUT -> SLM, built cooperatively by all NSLICE*WG_CHUNKS threads of the WG
    auto build_lut = [&]() SYCL_ESIMD_FUNCTION {
      constexpr int NTHR = WG_THREADS;
      simd<float, 8> cent = block_load<float, 8>(key_centroids + h * 8);
      simd<half, 8> ch = cent;
      simd<uint32_t, 8> cb = ch.bit_cast_view<uint16_t>();
      simd<uint32_t, 64> pair;
#pragma unroll
      for (int a = 0; a < 8; ++a)
        pair.select<8, 1>(a * 8) = simd<uint32_t, 8>(cb[a]) | (cb << 16);
#if KLUT_KIND == 0
      if (lid == 0) slm_block_store<uint32_t, 64>(0, pair);
#else
#pragma unroll
      for (int k = 0; k < 64 / NTHR; ++k) {
        const int ih = lid + k * NTHR;
        simd<uint32_t, 128> e;
        const uint32_t pv = pair[ih];
        e.select<64, 2>(0) = pv;
        e.select<64, 2>(1) = pair;
#pragma unroll
        for (int c = 0; c < 2; ++c)
          slm_block_store<uint32_t, 64>((uint32_t)ih * 512u + c * 256u, e.select<64, 1>(c * 64));
      }
#endif
    };

    const int seq_len = seq_lens[0];
    int n_pages = (seq_len + PAGE - 1) / PAGE;
    if (n_pages > MAX_PAGES) n_pages = MAX_PAGES;
    const int p0 = chunk * CHUNK_PAGES;
#if P2_MODE == 0
    if (!DYN && p0 >= n_pages) {                    // uniform per sub-group (per WG when WG_CHUNKS=1); node 10: DYN WGs never exit early
      if constexpr (WG_CHUNKS > 1) {                // the shared LUT + its one full barrier still need this sub-group
        build_lut();
        barrier();
      }
      return;
    }
#endif
    // node 5: an inactive chunk (past seq_len) must still take the merge ticket -> wrap, not return
    if (DYN || p0 < n_pages) {                      // uniform for the whole WG
    const int tok_begin = p0 * PAGE;
    int tok_end = (p0 + CHUNK_PAGES) * PAGE;
    if (tok_end > seq_len) tok_end = seq_len;
    if constexpr (ORDER && !DYN) {                 // node 11: order positions < n_pages are active, each with its own pnt
      const int pe = (p0 + CHUNK_PAGES < n_pages) ? p0 + CHUNK_PAGES : n_pages;
      tok_end = pe * PAGE;
    }
#ifdef TAIL_PROBE   // diagnostic only: skip the KV walk -> kernel = launch + prologue + tickets + merges
    const int ntiles = 0;
#else
    const int ntiles_c = (tok_end - tok_begin + 15) >> 4;   // chunk tiles
    int ntiles;                                              // node 8: this sub-stream's tiles (uniform per group)
    if constexpr (SPB == 1) ntiles = ntiles_c;
    else if constexpr (SPB_MODE == 0) ntiles = ntiles_c > sp ? (ntiles_c - sp + SPB - 1) / SPB : 0;
    else { int v = ntiles_c - sp * HT; ntiles = v < 0 ? 0 : (v > HT ? HT : v); }
#endif
#if RES_PROBE
    if (s == 0 && sp == 0) {
      simd<uint32_t, 1> o0(0u), o1(4u);
      simd<uint32_t, 1> old = atomic_update<atomic_op::inc, uint32_t, 1>(res_ctr, o0, simd_mask<1>(1));
      simd<uint32_t, 1> cur = old + 1u;
      atomic_update<atomic_op::umax, uint32_t, 1>(res_ctr, o1, cur, simd_mask<1>(1));
    }
#endif

    // physical page ids of this chunk, resolved once (never per token)
    simd<int32_t, CHUNK_PAGES> phys = 0;
    simd<int32_t, CHUNK_PAGES> pnt = PAGE;          // node 11 (ORDER=1, DYN=0): valid tokens per chunk page
    if constexpr (!DYN && !ORDER) phys = block_load<int32_t, CHUNK_PAGES>(block_table + p0);
    if constexpr (!DYN && ORDER) {                   // node 11: static chunk over phase 0's physical-order list
      phys = block_load<int32_t, CHUNK_PAGES>(olist + p0);
      pnt = block_load<int32_t, CHUNK_PAGES>(olist + MAX_PAGES + p0);
    }
    (void)pnt;
    // node 11: only the sequence's last logical page can be partial -> one scalar (slot, tokens) pair per chunk,
    //   no per-tile indexed register read (ORDER path)
    int pp_slot = -1, pp_nt = PAGE;
    if constexpr (!DYN && ORDER) {
#pragma unroll
      for (int c = 0; c < CHUNK_PAGES; ++c)
        if (pnt[c] < PAGE) { pp_slot = c; pp_nt = pnt[c]; }
    }
    (void)pp_slot; (void)pp_nt;
#ifdef ABL_HOT   // diagnostic only (never in a shipped config): every WG reads page 0 -> cache-hot KV
    phys = 0;
#endif
    // ---- node 10: dynamic page-ticket stream state (per sub-stream; every value below is uniform per sub-stream) ----
    //   unit u = order positions [u*UP, u*UP+UP) of phase 0's list; this sub-stream walks the parity-sp tiles of each.
    //   units k < nstat are static (u = w*FIRST_STATIC + k); later units come from ticket counter dctr[h][sp].
    //   The next unit is resolved one unit ahead: s==0 issues the atomic at unit tile TK_A, loads the unit's page
    //   list at TK_B, publishes it to its SLM slot before the RAW arrive of tile TK_P; all 4 threads read it after
    //   that tile's RAW wait (the barrier the tile body already has) -> no extra barrier, no spin-wait.
    simd<int32_t, 2 * UP> rph = 0, rnt = 0;          // 2-unit page ring: physical id, valid tokens
    int k_u = 0, ui = 0, nstat = 0;
    simd<uint32_t, 1> tk = 0u;
    simd<int32_t, 16> nxt = 0;
    const uint32_t tkoff = TKD_OFF + (uint32_t)kst * 64u;
    const int nunits = (n_pages + UP - 1) / UP;
    auto load_unit = [&](int u) SYCL_ESIMD_FUNCTION -> simd<int32_t, 16> {
      simd<int32_t, 16> r = 0;
      if (u >= 0 && u < nunits) {                      // anything else = exhausted (also a safety stop)
        r.template select<UP, 1>(0) = block_load<int32_t, UP>(olist + u * UP);
        r.template select<UP, 1>(4) = block_load<int32_t, UP>(olist + MAX_PAGES + u * UP);
        r[8] = 1;
      }
      return r;
    };
    (void)load_unit; (void)tkoff; (void)nxt; (void)tk;
    if constexpr (DYN) {
      nstat = nunits - chunk * FIRST_STATIC;
      nstat = nstat < 0 ? 0 : (nstat > FIRST_STATIC ? FIRST_STATIC : nstat);
      simd<int32_t, 16> u0;
      if (nstat > 0) {                                 // uniform per WG (depends on w only)
        u0 = load_unit(chunk * FIRST_STATIC);
      } else {
        if (s == 0) {
          tk = atomic_update<atomic_op::inc, uint32_t, 1>(dctr, simd<uint32_t, 1>((uint32_t)(h * SPB + sp) * 4u), simd_mask<1>(1));
          u0 = load_unit(NWGH * FIRST_STATIC + (int)tk[0]);
          slm_block_store<int32_t, 16>(tkoff, u0);
        }
        barrier();                                     // both sub-streams take this branch together
        u0 = slm_block_load<int32_t, 16>(tkoff);
      }
      rph.template select<UP, 1>(0) = u0.template select<UP, 1>(0);
      rnt.template select<UP, 1>(0) = u0.template select<UP, 1>(4);
      ntiles = u0[8] ? (1 << 30) : 0;                 // open-ended until the exhausted ticket is read
    }
    auto dyn_roll = [&](int j, int& y, int& nt) SYCL_ESIMD_FUNCTION {   // DYN: row / valid tokens of local tile j (prologue)
      const int g = gtile(j), pg = g >> 4, t = g & 15;
      y = rph[pg & RM] * PAGE + (t << 4);
      nt = rnt[pg & RM] - (t << 4);
    };
    (void)dyn_roll;

    namespace ex = sycl::ext::oneapi::experimental;
    constexpr unsigned KW = HKV * KBYTES - 1, VW = HKV * VBYTES - 1, SH = NPHYS * PAGE - 1;
#if PF2_DIST > 0
    // ---- far L2-only stream (node 3): one owner thread per tile, full head rows, line-aligned ----
#if PF2_L1 == 2
    constexpr auto pf2p = ex::properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
#elif PF2_L1 == 1
    constexpr auto pf2p = ex::properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::cached>};
#else
    constexpr auto pf2p = ex::properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
#endif
    constexpr unsigned SCW = 63, SCH = NPHYS * PAGE / 16 - 1;   // scale arrays viewed as [tokens/16][64 B]
#if PF2_OWN == 0
    auto far_issue = [&](int j) SYCL_ESIMD_FUNCTION {
      int y = 0, ntj = 0;
      if constexpr (DYN) dyn_roll(j, y, ntj);
      else y = tile_row(phys, gtile(j));
      if constexpr (PF2_WHAT & 1) {
        prefetch_2d<uint32_t, 16, PF2_ROWS, 1>((const uint32_t*)k_packed, KW, SH, KW, h * 16, y, pf2p);
        prefetch_2d<uint32_t, 16, PF2_ROWS, 1>((const uint32_t*)k_packed, KW, SH, KW, h * 16 + 16, y, pf2p);
      }
      if constexpr (PF2_WHAT & 2) {
        prefetch_2d<uint32_t, 16, PF2_ROWS, 1>((const uint32_t*)v_packed, VW, SH, VW, h * 32, y, pf2p);
        prefetch_2d<uint32_t, 16, PF2_ROWS, 1>((const uint32_t*)v_packed, VW, SH, VW, h * 32 + 16, y, pf2p);
      }
      if constexpr (PF2_WHAT & 4) {
        prefetch_2d<uint32_t, 16, PF2_STEP, 1>((const uint32_t*)k_scale, SCW, SCH, SCW, 0, y >> 4, pf2p);
        prefetch_2d<uint32_t, 16, PF2_STEP, 1>((const uint32_t*)v_scale, SCW, SCH, SCW, 0, y >> 4, pf2p);
        prefetch_2d<uint32_t, 16, PF2_STEP, 1>((const uint32_t*)v_zero, SCW, SCH, SCW, 0, y >> 4, pf2p);
      }
    };
    // owner of far tile j (only multiples of PF2_STEP are issued)
    auto far_mine = [&](int j) SYCL_ESIMD_FUNCTION -> bool {
      if constexpr (PF2_STEP == 1) return (j & (NSLICE - 1)) == s;
      else return ((j & 1) == 0) && (((j >> 1) & (NSLICE - 1)) == s);
    };
#else
    // split ownership: thread s issues messages {s, s+NSLICE, ...} of the 7 per far tile.
    // Per-thread fixed message pick (base pointer / x / pitch) resolved once, outside the loop.
    static_assert(NSLICE == 4, "PF2_OWN=1 assumes NSLICE=4");
    const uint32_t* fa_base = (const uint32_t*)(s < 2 ? (const void*)k_packed : (const void*)v_packed);
    const unsigned fa_w = s < 2 ? KW : VW;
    const int fa_x = s < 2 ? h * 16 + 16 * s : h * 32 + 16 * (s - 2);
    const uint32_t* fb_base = (const uint32_t*)(s == 0 ? (const void*)k_scale : (s == 1 ? (const void*)v_scale : (const void*)v_zero));
    auto far_issue = [&](int j) SYCL_ESIMD_FUNCTION {
      const int y = tile_row(phys, j);
      prefetch_2d<uint32_t, 16, PF2_ROWS, 1>(fa_base, fa_w, SH, fa_w, fa_x, y, pf2p);
      if (s < 3) prefetch_2d<uint32_t, 16, PF2_STEP, 1>(fb_base, SCW, SCH, SCW, 0, y >> 4, pf2p);
    };
    auto far_mine = [&](int j) SYCL_ESIMD_FUNCTION -> bool {
      if constexpr (PF2_STEP == 1) return true;
      else return (j & 1) == 0;
    };
#endif
    {
      const int npro = PF2_DIST < ntiles ? PF2_DIST : ntiles;
#if PF2_OWN == 0
      for (int t = s * PF2_STEP; t < npro; t += NSLICE * PF2_STEP) far_issue(t);   // prologue burst
#else
      for (int t = 0; t < npro; t += PF2_STEP) far_issue(t);                       // prologue burst (split msgs)
#endif
    }
#endif

    // ---- K code LUT -> SLM (node 6: shared by the WG's sub-groups, cooperative store) ----
    if (KLUT_ABL != 2 || seq_len < 0) build_lut();   // KLUT_ABL=2: diagnostic only, LUT build skipped (output invalid)

    // ---- resident Q slice: A tiles [mt][ks] (8 rows x 16 dims, row-major) ----
    simd<half, 128 * MT * KSTEPS> qa;
#if P0_MODE == 4
    q_fold_dpas_direct(q, h, s, qa);
#elif P0_MODE == 1
    q_fold_full_rows(q, h, s, qa, std::make_integer_sequence<int, ROWS>{});
#elif P0_MODE == 2
    if (P0_DIAG != 2 || seq_len < 0) {     // P0_DIAG=2: compiled in, never executed (code-layout probe)
    static_assert(NSLICE == 4 && ROWS % P0_RB == 0, "P0_MODE=2 needs NSLICE=4 and P0_RB | 24");
    static_assert(P0X_OFF + NSLICE * P0X_SLICE <= SLM_TOTAL, "P0_MODE=2 exchange must fit the WG SLM");
    q_fold_slice_round<0>(q, h, s, qa); barrier();
    q_fold_slice_round<1>(q, h, s, qa);
    if constexpr (ROWS / P0_RB > 2) { barrier(); q_fold_slice_round<(ROWS / P0_RB > 2 ? 2 : 0)>(q, h, s, qa); }
    if constexpr (ROWS / P0_RB > 3) { barrier(); q_fold_slice_round<(ROWS / P0_RB > 3 ? 3 : 0)>(q, h, s, qa); }
    static_assert(ROWS / P0_RB <= 4 && ROWS / P0_RB >= 2, "P0_RB in {6, 8, 12}");
    // the last round's SLM reads complete before the LUT barrier below (WAR vs the S exchange)
    }
#endif
#if P0_MODE == 3
    // private per-WG fold region (64 WGs writing the same head rows contend on the same L2 lines)
    half* qpriv = const_cast<half*>(qh) + (size_t)wg * ROWS * D - (size_t)h * ROWS * D;   // so that [h] indexing lands on [wg]
#if P0_DPAS
    q_fold_to_qh_dpas(q, qpriv, h, s);
#else
    q_fold_to_qh(q, qpriv, h, s);
#endif
    fence<memory_kind::global, fence_flush_op::none, fence_scope::group>();
    barrier();
#endif
#if P0_MODE == 0 || P0_MODE == 3 || P0_DIAG >= 1
    {
#if P0_MODE == 3
      const half* qbase = qh + (size_t)wg * ROWS * D;
#else
      const half* qbase = qh + (size_t)h * ROWS * D;
#endif
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ks = 0; ks < KSTEPS; ++ks)
          qa.select<128, 1>((mt * KSTEPS + ks) * 128) = load_2d<half, 16, 8, 1, false, false>(
              qbase, D * 2 - 1, ROWS - 1, D * 2 - 1, s * DS + 16 * ks, 8 * mt);
    }
#endif

#if KLUT_KIND == 1 && KLUT_MSG32
    {   // node 6: match the SIMD32 VS=2 gather's physical B row order [0,2,1,3,4,6,5,7] per K-step
      constexpr int NQD = 64 * MT * KSTEPS;
      auto qd = qa.template bit_cast_view<uint32_t>();
      simd<uint32_t, NQD / 8> c1 = qd.template select<NQD / 8, 8>(1), c2 = qd.template select<NQD / 8, 8>(2);
      simd<uint32_t, NQD / 8> c5 = qd.template select<NQD / 8, 8>(5), c6 = qd.template select<NQD / 8, 8>(6);
      qd.template select<NQD / 8, 8>(1) = c2; qd.template select<NQD / 8, 8>(2) = c1;
      qd.template select<NQD / 8, 8>(5) = c6; qd.template select<NQD / 8, 8>(6) = c5;
    }
#endif
#if !(XCHG_MODE == 1 && LUT_LATE_BAR)
    barrier();   // LUT visible
#endif

    simd<float, 128 * MT * NJ> O = 0.0f;
    const int kx = h * (KBYTES / 4) + s * KDW;        // dword column of this slice in a K row
    const int vx = h * (VBYTES / 2) + s * CW;         // u16 column of this slice in a V row
    #if PF_L1
    constexpr auto pfp = ex::properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
#else
    constexpr auto pfp = ex::properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
#endif

#if PF_DIST > 0
#pragma unroll
    for (int i = 0; i < PF_DIST; ++i)
      if (i < ntiles) {
        const int y = tile_row(phys, i);
        prefetch_2d<uint32_t, KDW, 16, 1>((const uint32_t*)k_packed, KW, SH, KW, kx, y, pfp);
        prefetch_2d<uint16_t, CW, 16, 1>((const uint16_t*)v_packed, VW, SH, VW, vx, y, pfp);
      }
#endif

#if XCHG_MODE == 1
    // ======== reduce-scatter pipeline: one barrier per tile, PV one tile behind ========
    // Node 4 = node 3 + phase-1 hot-loop instruction diet (DIET_* toggles, all
    // attribution-separable; device math / exchange / barriers unchanged):
    //   DIET_PAYLOAD: persistent config_2d_mem_access payloads (built once, only
    //                 set_y per tile) + rolling (row, tile-in-page, page) counters
    //                 advanced per tile with the page id re-read only at a page
    //                 crossing (no phys[i>>4] indirect / descriptor rebuild per tile);
    //                 far scale rows via 1D prefetch (address only)
    //   DIET_RING   : copy-free ping-pong K/V/scale register sets, tile loop
    //                 unrolled x2 (parity is compile-time); V(i+1) is issued right
    //                 after PV(i-1) so 2 V sets suffice (was: vprev=vcur, vcur=vr_n)
    //   DIET_SCALE  : k_scale/v_scale/v_zero tile rows loaded as 16 u32 {h0,h1}
    //                 pairs, head picked by a uniform shift (no runtime-offset region)
    //   DIET_VFOLD  : V B-tile keeps 1024+n (no hf subtract); the -1024 offset is
    //                 folded into z via the exact fp16 A fed to the PV DPAS
    //   DIET_ROWS   : per-row (16-lane) score scale / max-subtract / A / z products
    //                 instead of materialized replicate() broadcasts; tail mask
    //                 applied as a merge on the scores only in the (uniform) tail branch
    simd<float, RO> mo = NEG_BIG, lo = 0.0f, zo = 0.0f;   // stats of the rows this thread owns
    namespace exn = sycl::ext::intel::experimental::esimd;
    using exn::config_2d_mem_access;

    // ---- K / V / scale register sets (2 sets: ping-pong when DIET_RING, cur/next otherwise) ----
    simd<uint32_t, KDW * 16> kb0, kb1;
    simd<uint32_t, 8 * CW> vb0 = 0, vb1 = 0;
#if DIET_SCALE
    using ScT = simd<uint32_t, 16>;
#else
    using ScT = simd<half, 32>;
#endif
    ScT ks0, vs0, vz0, ks1, vs1, vz1;
    auto ld_sc = [&](const half* base, int y) SYCL_ESIMD_FUNCTION -> ScT {
#if DIET_SCALE
      return block_load<uint32_t, 16>((const uint32_t*)base + y);   // 16 tokens x {head0, head1}
#else
      return block_load<half, 32>(base + (size_t)y * HKV);
#endif
    };
#if DIET_SCALE
    const uint32_t hsh = 16u * (uint32_t)h;
#endif
    auto sc_f = [&](ScT& u) SYCL_ESIMD_FUNCTION -> simd<float, 16> {
#if DIET_SCALE
      simd<uint32_t, 16> t = u >> hsh;                                   // uniform scalar shift
      return simd<float, 16>(t.template bit_cast_view<half>().template select<16, 2>(0));
#else
      return simd<float, 16>(u.template select<16, 2>(h));
#endif
    };

    // ---- row sources: rolling counters (DIET_PAYLOAD) or the per-tile phys lookup (node 3) ----
    struct Roll { int y; int t; int pg; int nt; };
    auto roll_at = [&](int j) SYCL_ESIMD_FUNCTION -> Roll {      // prologue only (j = local sub-stream tile)
      const int g = gtile(j);
      Roll r; r.t = g & 15; r.pg = g >> 4; r.nt = 0;
      if constexpr (DYN) { r.y = rph[r.pg & RM] * PAGE + (r.t << 4); r.nt = rnt[r.pg & RM]; }
      else r.y = (r.pg < CHUNK_PAGES ? phys[r.pg < CHUNK_PAGES ? r.pg : 0] : 0) * PAGE + (r.t << 4);
      return r;
    };
    auto roll_adv = [&](Roll& r) SYCL_ESIMD_FUNCTION {
      if constexpr (TSTEP == 1) {
        r.y += 16;
        if (++r.t == 16) {                     // page crossing: rare, WG-uniform
          r.t = 0; ++r.pg;
          r.y = (r.pg < CHUNK_PAGES ? phys[r.pg < CHUNK_PAGES ? r.pg : 0] : 0) * PAGE;
        }
      } else {                                 // node 8: interleaved sub-stream, TSTEP chunk tiles per advance
        r.y += 16 * TSTEP;
        r.t += TSTEP;
        if (r.t >= 16) {                       // page crossing: rare, uniform per sub-stream
          r.t -= 16; ++r.pg;
          if constexpr (DYN) { r.y = rph[r.pg & RM] * PAGE + (r.t << 4); r.nt = rnt[r.pg & RM]; }   // node 10: page ring
          else r.y = (r.pg < CHUNK_PAGES ? phys[r.pg < CHUNK_PAGES ? r.pg : 0] : 0) * PAGE + (r.t << 4);
        }
      }
    };
    Roll rr = roll_at(1);                      // ring stream: tile i+1
#if QK_AHEAD > 0 && K_LEAD == 2
    Roll rk = roll_at(2);                      // node 7: K stream, tile i+2
#endif
#if PF2_DIST > 0
    Roll rf = roll_at(PF2_DIST);               // far stream: tile i+PF2_DIST
#endif
#if PF_DIST > 0
    Roll rp = roll_at(PF_DIST);                // near prefetch: tile i+PF_DIST
#endif
    int yv = 0;                                // row of the V tile issued after PV
    int vcur = 16;                             // node 10 (DYN): valid tokens of the next tile to start
    if constexpr (DYN) { Roll r0 = roll_at(0); int v0 = r0.nt - (r0.t << 4); vcur = v0 < 0 ? 0 : (v0 > 16 ? 16 : v0); }

#if DIET_PAYLOAD
    config_2d_mem_access<uint32_t, KDW, 16, 1> pK((const uint32_t*)k_packed, KW, SH, KW, kx, 0);
    config_2d_mem_access<uint16_t, CW, 16, 1> pV((const uint16_t*)v_packed, VW, SH, VW, vx, 0);
    auto ldK = [&](int y) SYCL_ESIMD_FUNCTION -> simd<uint32_t, KDW * 16> {
      pK.set_y(y);
      return exn::lsc_load_2d<uint32_t, KDW, 16, 1, true, false>(pK);
    };
    auto ldV = [&](int y) SYCL_ESIMD_FUNCTION -> simd<uint32_t, 8 * CW> {
      pV.set_y(y);
      simd<uint16_t, 16 * CW> raw = exn::lsc_load_2d<uint16_t, CW, 16, 1, false, true>(pV);
      return raw.template bit_cast_view<uint32_t>();
    };
#if PF2_DIST > 0
    static_assert(PF2_OWN == 0, "DIET_PAYLOAD far stream implements PF2_OWN=0 only");
#if PF2_L1 == 2
    constexpr exn::cache_hint F1 = exn::cache_hint::cached;
#elif PF2_L1 == 1
    constexpr exn::cache_hint F1 = exn::cache_hint::streaming;
#else
    constexpr exn::cache_hint F1 = exn::cache_hint::uncached;
#endif
    config_2d_mem_access<uint32_t, 16, PF2_ROWS, 1> pFK0((const uint32_t*)k_packed, KW, SH, KW, h * 16, 0);
    config_2d_mem_access<uint32_t, 16, PF2_ROWS, 1> pFK1((const uint32_t*)k_packed, KW, SH, KW, h * 16 + 16, 0);
    config_2d_mem_access<uint32_t, 16, PF2_ROWS, 1> pFV0((const uint32_t*)v_packed, VW, SH, VW, h * 32, 0);
    config_2d_mem_access<uint32_t, 16, PF2_ROWS, 1> pFV1((const uint32_t*)v_packed, VW, SH, VW, h * 32 + 16, 0);
    auto far_p = [&](int y) SYCL_ESIMD_FUNCTION {
      if constexpr (PF2_WHAT & 1) {
        pFK0.set_y(y); exn::lsc_prefetch_2d<uint32_t, 16, PF2_ROWS, 1, false, false, F1, exn::cache_hint::cached>(pFK0);
        pFK1.set_y(y); exn::lsc_prefetch_2d<uint32_t, 16, PF2_ROWS, 1, false, false, F1, exn::cache_hint::cached>(pFK1);
      }
      if constexpr (PF2_WHAT & 2) {
        pFV0.set_y(y); exn::lsc_prefetch_2d<uint32_t, 16, PF2_ROWS, 1, false, false, F1, exn::cache_hint::cached>(pFV0);
        pFV1.set_y(y); exn::lsc_prefetch_2d<uint32_t, 16, PF2_ROWS, 1, false, false, F1, exn::cache_hint::cached>(pFV1);
      }
      if constexpr (PF2_WHAT & 4) {
        prefetch<uint32_t, 16 * PF2_STEP>((const uint32_t*)k_scale + y, pf2p);
        prefetch<uint32_t, 16 * PF2_STEP>((const uint32_t*)v_scale + y, pf2p);
        prefetch<uint32_t, 16 * PF2_STEP>((const uint32_t*)v_zero + y, pf2p);
      }
    };
#endif
#if PF_DIST > 0
#if PF_L1
    constexpr exn::cache_hint N1 = exn::cache_hint::cached;
#else
    constexpr exn::cache_hint N1 = exn::cache_hint::uncached;
#endif
    config_2d_mem_access<uint32_t, KDW, 16, 1> pPK((const uint32_t*)k_packed, KW, SH, KW, kx, 0);
    config_2d_mem_access<uint16_t, CW, 16, 1> pPV((const uint16_t*)v_packed, VW, SH, VW, vx, 0);
    auto near_p = [&](int y) SYCL_ESIMD_FUNCTION {
      pPK.set_y(y); exn::lsc_prefetch_2d<uint32_t, KDW, 16, 1, false, false, N1, exn::cache_hint::cached>(pPK);
      pPV.set_y(y); exn::lsc_prefetch_2d<uint16_t, CW, 16, 1, false, false, N1, exn::cache_hint::cached>(pPV);
    };
#endif
#else   // !DIET_PAYLOAD: node-3 per-message descriptors
    auto ldK = [&](int y) SYCL_ESIMD_FUNCTION -> simd<uint32_t, KDW * 16> {
      return load_2d<uint32_t, KDW, 16, 1, true, false>((const uint32_t*)k_packed, KW, SH, KW, kx, y);
    };
    auto ldV = [&](int y) SYCL_ESIMD_FUNCTION -> simd<uint32_t, 8 * CW> {
      simd<uint16_t, 16 * CW> raw = load_2d<uint16_t, CW, 16, 1, false, true>((const uint16_t*)v_packed, VW, SH, VW, vx, y);
      return raw.template bit_cast_view<uint32_t>();
    };
#endif
    // row of tile j for each stream
    auto row_r = [&](int j) SYCL_ESIMD_FUNCTION -> int {
#if DIET_PAYLOAD
      (void)j; return rr.y;
#else
      return tile_row(phys, j);
#endif
    };

    // ---- prologue: tile 0 into the "first" set (ring: set 0; cur/next: the next set) ----
    {
      int y = 0;
      if constexpr (DYN) y = roll_at(0).y;
      else y = tile_row(phys, gtile(0));
      if constexpr (DIET_RING) {
        kb0 = ldK(y); ks0 = ld_sc(k_scale, y); vs0 = ld_sc(v_scale, y); vz0 = ld_sc(v_zero, y);
        vb0 = ldV(y);
#if QK_AHEAD > 0 && K_LEAD == 2
        if (ntiles > 1) kb1 = ldK(tile_row(phys, 1));   // node 7: K runs 2 tiles ahead
#endif
      } else {
        kb1 = ldK(y); ks1 = ld_sc(k_scale, y); vs1 = ld_sc(v_scale, y); vz1 = ld_sc(v_zero, y);
        vb1 = ldV(y);
      }
    }
#if LUT_LATE_BAR
    barrier();   // node 6: LUT visible -- placed after tile 0's K/V/scale loads so their latency overlaps the LUT build
#endif
    // node 7: two QK accumulator sets, ping-pong by tile parity (acc[P] = S partial of tile i at step i)
    simd<float, 384> acc0, acc1;
#if QK_AHEAD > 0
    if (ntiles > 0) {
      qk_tile(acc0, kb0, qa, mk);   // prologue: QK(0)
#if QKA_SLOTS == 2 && !XCHG_SKIP
      const uint32_t slot0 = XCH_OFF + sgb + (uint32_t)s * TILE_S_BYTES;   // S_0 -> slot 0 (fresh, no WAR)
#pragma unroll
      for (int c = 0; c < 6; ++c) slm_block_store<float, 64>(slot0 + c * 256, acc0.select<64, 1>(c * 64));
#endif
    }
#endif

    // issue tile i+1's K/scales into the free set + far/near prefetch (inside the split-RAW window)
    auto issue_next = [&](auto Pc, int i) SYCL_ESIMD_FUNCTION {
      constexpr int P = decltype(Pc)::value;
      auto& Kn = (DIET_RING && P == 0) ? kb1 : (DIET_RING ? kb0 : kb1);
      auto& KSn = (DIET_RING && P == 0) ? ks1 : (DIET_RING ? ks0 : ks1);
      auto& VSn = (DIET_RING && P == 0) ? vs1 : (DIET_RING ? vs0 : vs1);
      auto& VZn = (DIET_RING && P == 0) ? vz1 : (DIET_RING ? vz0 : vz1);
#if PF2_DIST > 0 && PF2_POS == 0
      {
        const int jf = i + PF2_DIST;
#if DIET_PAYLOAD
        if (jf < ntiles && far_mine(jf)) far_p(rf.y);   // no barrier inside: predicates a prefetch only
        roll_adv(rf);
#else
        if (jf < ntiles && far_mine(jf)) far_issue(jf);
#endif
      }
#endif
#if QK_AHEAD > 0 && K_LEAD == 2
      {   // node 7: K(i+2) into the set QK(i) freed (ring set P), consumed by QK(i+2) in window i+1
        auto& Kf = (P == 0) ? kb0 : kb1;
        if (i + 2 < ntiles) Kf = ldK(rk.y);
        roll_adv(rk);
      }
#endif
      if (i + 1 < ntiles) {
        const int y = row_r(i + 1);
#if !(QK_AHEAD > 0 && K_LEAD == 2)
        Kn = ldK(y);
#else
        (void)Kn;
#endif
        KSn = ld_sc(k_scale, y); VSn = ld_sc(v_scale, y); VZn = ld_sc(v_zero, y);
        yv = y;
      }
#if DIET_PAYLOAD
      if constexpr (DYN) {                     // node 10: valid tokens of tile i+1 (rr still points at it)
        const int v1 = rr.nt - (rr.t << 4);
        vcur = v1 < 0 ? 0 : (v1 > 16 ? 16 : v1);
      }
      roll_adv(rr);
#endif
#if PF_DIST > 0
      if (i + PF_DIST < ntiles) {
#if DIET_PAYLOAD
        near_p(rp.y);
#else
        const int yp = tile_row(phys, i + PF_DIST);
        prefetch_2d<uint32_t, KDW, 16, 1>((const uint32_t*)k_packed, KW, SH, KW, kx, yp, pfp);
        prefetch_2d<uint16_t, CW, 16, 1>((const uint16_t*)v_packed, VW, SH, VW, vx, yp, pfp);
#endif
      }
#if DIET_PAYLOAD
      roll_adv(rp);
#endif
#endif
    };

    // Sync schedule per tile i (all conditions below are WG-uniform: ntiles is per-WG):
    //   QK(i) -> [WAR wait, i>=1] -> store S_i -> RAW (barrier | fence+arrive..window..wait)
    //   -> read+sum own rows of S_i -> softmax -> [WAR fence+arrive, i<ntiles-1]
    //   -> store A_i/alpha_i -> PV(i-1) -> issue V(i+1)
    // WAR pairing: arrive(i) <-> wait(i+1) for i = 0..ntiles-2 (exactly one arrive per wait).
    auto step = [&](auto Pc, int i) SYCL_ESIMD_FUNCTION {
      constexpr int P = decltype(Pc)::value;          // ring: tile parity; cur/next: always 0
      auto& Kc = (DIET_RING && P == 1) ? kb1 : kb0;
      auto& Kq = (P == 1) ? kb0 : kb1;                // node 7: K(i+1) (ring set P^1)
      auto& Acur = (P == 1) ? acc1 : acc0;            // node 7: S partial of tile i
      auto& Anext = (P == 1) ? acc0 : acc1;           // node 7: QK(i+1) target
      (void)Kc; (void)Kq; (void)Anext;
      auto& KSc = (DIET_RING && P == 1) ? ks1 : ks0;
      auto& VSc = (DIET_RING && P == 1) ? vs1 : vs0;
      auto& VZc = (DIET_RING && P == 1) ? vz1 : vz0;
      auto& Vpv = (DIET_RING && P == 0) ? vb1 : vb0;  // V(i-1): ring V[P^1]; cur/next: prev
      auto& Vld = (DIET_RING && P == 0) ? vb1 : (DIET_RING ? vb0 : vb1);   // V(i+1) target
      const int par = DIET_RING ? P : (i & 1);
      int valid = 0;
      if (i < ntiles) {                                   // uniform
        if constexpr (DYN) {
          valid = vcur;                                   // node 10: set by issue_next of step i-1 (or the prologue)
#if DYN_BF
          {                                               // node 11: same stages, predicated instead of branched
            const bool dyn_next = (k_u + 1 >= nstat);
            const bool doA = (s == 0) && (ui == TK_A) && dyn_next;
            simd<uint32_t, 1> tn = atomic_update<atomic_op::inc, uint32_t, 1>(
                dctr, simd<uint32_t, 1>((uint32_t)(h * SPB + sp) * 4u), simd_mask<1>(doA ? 1 : 0));
            tk.merge(tn, simd_mask<1>(doA ? 1 : 0));
            const bool doB = (s == 0) && (ui == TK_B);
            const int u = dyn_next ? NWGH * FIRST_STATIC + (int)tk[0] : chunk * FIRST_STATIC + k_u + 1;
            const bool uv = (u >= 0) && (u < nunits);
            const int uc = uv ? u : 0;
            simd<uint32_t, 16> ln(0, 1);
            simd<uint32_t, 16> go = (ln & 3u) + (uint32_t)(uc * UP) + ((ln >> 2) & 1u) * (uint32_t)MAX_PAGES;
            simd_mask<16> gm = ((ln & 3u) < (uint32_t)UP) & (ln < 8u);
            simd<int32_t, 16> gv = gather<int32_t, 16>(olist, go * 4u, gm & simd_mask<16>(doB ? 1 : 0));
            gv[8] = uv ? 1 : 0;
            simd_mask<16> wm = (gm | (ln == 8u)) & simd_mask<16>(doB ? 1 : 0);
            nxt.merge(gv, wm);
          }
#else
          if (s == 0) {                                   // node 10: next-unit ticket stages (s==0 only, no barrier)
            const bool dyn_next = (k_u + 1 >= nstat);
            if (ui == TK_A && dyn_next)
              tk = atomic_update<atomic_op::inc, uint32_t, 1>(dctr, simd<uint32_t, 1>((uint32_t)(h * SPB + sp) * 4u), simd_mask<1>(1));
            if (ui == TK_B)
              nxt = load_unit(dyn_next ? NWGH * FIRST_STATIC + (int)tk[0] : chunk * FIRST_STATIC + k_u + 1);
          }
#endif
        } else if constexpr (ORDER) {                     // node 11: per-page valid count (any position may be partial)
          const int g = gtile(i);
          int v = pp_nt - ((g & 15) << 4);
          v = v < 0 ? 0 : (v > 16 ? 16 : v);
          valid = ((g >> 4) == pp_slot) ? v : 16;
        } else {
        int v = tok_end - (tok_begin + 16 * gtile(i));
        valid = v > 16 ? 16 : v;
        }
        if constexpr (!DIET_RING) { kb0 = kb1; ks0 = ks1; vs0 = vs1; vz0 = vz1; }
#if PF2_DIST > 0 && PF2_POS == 1
        {
          const int jf = i + PF2_DIST;
#if DIET_PAYLOAD
          if (jf < ntiles && far_mine(jf)) far_p(rf.y);
#else
          if (jf < ntiles && far_mine(jf)) far_issue(jf);
#endif
        }
#endif
        if constexpr (!USE_RAW_NB) issue_next(Pc, i);
        if constexpr (QK_AHEAD == 0) qk_tile(Acur, Kc, qa, mk);   // node 6 schedule; else QK(i) ran one step earlier
#if !XCHG_SKIP
        if constexpr (!QKE) {
        if constexpr (USE_WAR_NB) {
          if (i >= 1) nb_wait(nbw);                    // every thread finished reading S_{i-1}
        }
        const uint32_t slot = XCH_OFF + sgb + (uint32_t)((par % SPAR) * NSLICE + s) * TILE_S_BYTES;
#pragma unroll
        for (int c = 0; c < 6; ++c)
          slm_block_store<float, 64>(slot + c * 256, Acur.select<64, 1>(c * 64));
        }
#endif
      }
      // node 7 (QKE): S_{i+1} -> slot par^1 once every thread has read S_{i-1} (same slot); WAR arrive(i-1) <-> this wait
      auto store_next = [&]() SYCL_ESIMD_FUNCTION {
#if !XCHG_SKIP
        if constexpr (QKE_WAR) { if (i >= 1) nb_wait(nbw); }
        const uint32_t slotn = XCH_OFF + sgb + (uint32_t)(((par ^ 1) % SPAR) * NSLICE + s) * TILE_S_BYTES;
#pragma unroll
        for (int c = 0; c < 6; ++c)
          slm_block_store<float, 64>(slotn + c * 256, Anext.select<64, 1>(c * 64));
#endif
      };
      (void)store_next;

      // RAW: S partials of tile i + A/alpha of tile i-1 visible to every thread
      if constexpr (USE_RAW_NB) {
#if !XCHG_SKIP
        if constexpr (DYN) {
#if DYN_BF
          {
            simd<uint32_t, 16> ln(0, 1);
            slm_scatter<int32_t, 16>(tkoff + ln * 4u, nxt, simd_mask<16>((i < ntiles && ui == TK_P && s == 0) ? 1 : 0));
          }
#else
          if (i < ntiles && ui == TK_P && s == 0) slm_block_store<int32_t, 16>(tkoff, nxt);   // published by this RAW arrive
#endif
        }
#if RAW_FENCE == 0
        fence<fence_mask::global_coherent_fence | fence_mask::local_barrier>();
#else
        fence<memory_kind::local>();                    // node 7 impl knob: SLM-only fence (S/A/alpha are SLM)
#endif
        nb_arrive(nbr);
#endif
        if (i < ntiles) {
          if constexpr (QK_AHEAD != 1 || QK_LD_ORDER == 0) issue_next(Pc, i);   // independent work in the window
          if constexpr (QK_AHEAD == 1) {
            if (i + 1 < ntiles) {
              qk_tile(Anext, Kq, qa, mk);                     // node 7: QK(i+1) fills the RAW window
              if constexpr (QKE) store_next();
            }
            if constexpr (QK_LD_ORDER == 1) issue_next(Pc, i);   // node 7: global loads after QK(i+1)+store
          }
        }
#if !XCHG_SKIP
        nb_wait(nbr);
#endif
        if constexpr (DYN) {
#if DYN_BF
          {                                               // node 11: unconditional 64 B SLM read, masked consume
            const bool doQ = (i < ntiles) && (ui == TK_P);
            simd<int32_t, 16> sl = slm_block_load<int32_t, 16>(tkoff);
            const bool ex = (sl[8] == 0) || (k_u + 1 >= nunits);
            ntiles = (doQ && ex) ? (k_u + 1) * UT : ntiles;
            simd<int32_t, 2 * UP> lane(0, 1), nph, nnt;
            nph.template select<UP, 1>(0) = sl.template select<UP, 1>(0);
            nph.template select<UP, 1>(UP) = sl.template select<UP, 1>(0);
            nnt.template select<UP, 1>(0) = sl.template select<UP, 1>(4);
            nnt.template select<UP, 1>(UP) = sl.template select<UP, 1>(4);
            simd_mask<2 * UP> half_k = ((lane / UP) == ((k_u + 1) & 1)) & simd_mask<2 * UP>((doQ && !ex) ? 1 : 0);
            rph.merge(nph, half_k);
            rnt.merge(nnt, half_k);
          }
#else
          if (i < ntiles && ui == TK_P) {                 // node 10: next unit -> page ring, or the stream's end
            simd<int32_t, 16> sl = slm_block_load<int32_t, 16>(tkoff);
            if (sl[8] == 0 || k_u + 1 >= nunits) {        // exhausted (k_u cap: a stream can never own more than every unit)
              ntiles = (k_u + 1) * UT;
            } else {
              simd<int32_t, 2 * UP> lane(0, 1), nph, nnt;
              nph.template select<UP, 1>(0) = sl.template select<UP, 1>(0);
              nph.template select<UP, 1>(UP) = sl.template select<UP, 1>(0);
              nnt.template select<UP, 1>(0) = sl.template select<UP, 1>(4);
              nnt.template select<UP, 1>(UP) = sl.template select<UP, 1>(4);
              simd_mask<2 * UP> half_k = (lane / UP) == ((k_u + 1) & 1);
              rph.merge(nph, half_k);
              rnt.merge(nnt, half_k);
            }
          }
#endif
        }
      } else {
        barrier();
      }

      auto pv_and_v = [&]() SYCL_ESIMD_FUNCTION {
        if (i >= 1) {
          // ---- PV of tile i-1 (all 24 rows): lazy rescale, then O += A . Vn ----
          const int pp = par ^ 1;
          simd<float, ROWS> al = slm_block_load<float, ROWS>(AL_OFF + sgb + (uint32_t)pp * 128);
          if ((al != 1.0f).any()) rescale_rows(O, al);
          simd<half, 128 * MT> pa = slm_block_load<half, 128 * MT>(A_OFF + sgb + (uint32_t)pp * (ROWS * 32));
          pv_tile(O, Vpv, pa);
        }
        if constexpr (!DIET_RING) vb0 = vb1;              // cur/next: V(i) becomes prev
        if (i + 1 < ntiles) Vld = ldV(yv);                // V(i+1): consumed by PV at step i+2
      };
      if constexpr (PV_EARLY) pv_and_v();
      simd<float, RO * 16> So;
      if (i < ntiles) {
        // ---- reduce-scatter: this thread's RO rows of tile i ----
        const uint32_t rb = XCH_OFF + sgb + (uint32_t)((par % SPAR) * NSLICE) * TILE_S_BYTES + (uint32_t)s * RO * 64;
#if XCHG_SKIP
        (void)rb;
        So = Acur.template select<RO * 16, 1>(s * RO * 16) * (float)NSLICE;   // register-only fake S
#else
        So = slm_block_load<float, RO * 16>(rb);
#pragma unroll
        for (int s2 = 1; s2 < NSLICE; ++s2)
          So += slm_block_load<float, RO * 16>(rb + (uint32_t)s2 * TILE_S_BYTES);
#endif
        if constexpr (QK_AHEAD == 2) qk_tile(Anext, Kq, qa, mk);   // node 7: QK(i+1) alongside softmax(i) (unguarded)
      }
#if S_SLOTS == 1
      if constexpr (!USE_WAR_NB) barrier();   // SYNC_MODE 0: blocking WAR
#endif
      if (i < ntiles) {
        simd<float, 16> ks = sc_f(KSc);
        simd<float, 16> vs = sc_f(VSc);
        simd<float, 16> vz = sc_f(VZc);
        ks *= kscale_c;
        simd<float, RO> alpha;
        simd<half, RO * 16> Ah;
#if DIET_ROWS
        if (valid < 16) {                                 // uniform; only the last tile of a sequence
          simd_mask<16> inv16 = simd<uint32_t, 16>(0, 1) >= (uint32_t)valid;
          ks.merge(simd<float, 16>(0.0f), inv16);        // LUT-decoded K is finite: S*0 = 0
          vs.merge(simd<float, 16>(0.0f), inv16);
          vz.merge(simd<float, 16>(0.0f), inv16);
#pragma unroll
          for (int r = 0; r < RO; ++r) {
            simd<float, 16> row = So.template select<16, 1>(16 * r) * ks;
            // node 10: DYN may walk an all-invalid tile first (mo == NEG_BIG): below NEG_BIG -> exp2 = 0, alpha = 1
            row.merge(simd<float, 16>((DYN || ORDER) ? -3.0e38f : NEG_BIG), inv16);
            So.template select<16, 1>(16 * r) = row;
          }
        } else {
#pragma unroll
          for (int r = 0; r < RO; ++r) So.template select<16, 1>(16 * r) *= ks;
        }
        simd<float, RO> tmax = rmax16<RO>(So);
        simd<float, RO> mnew = max<float>(mo, tmax);
        alpha = exp2(mo - mnew);
        alpha.merge(simd<float, RO>(1.0f), tmax <= mo);   // exactly 1 when the row max did not grow
        mo = mnew;
        simd<float, RO * 16> Pm, Pz;
#pragma unroll
        for (int r = 0; r < RO; ++r) {
          simd<float, 16> pr = exp2(So.template select<16, 1>(16 * r) - mo[r]);
          Pm.template select<16, 1>(16 * r) = pr;
          simd<half, 16> ah = pr * vs;
          Ah.template select<16, 1>(16 * r) = ah;
#if DIET_VFOLD
          Pz.template select<16, 1>(16 * r) = pr * vz - simd<float, 16>(ah) * 1024.0f;
#else
          Pz.template select<16, 1>(16 * r) = pr * vz;
#endif
        }
        lo = lo * alpha + rsum16<RO>(Pm);
        zo = zo * alpha + rsum16<RO>(Pz);
#else
        simd<float, 16> bias = 0.0f;
        if (valid < 16) {
          simd_mask<16> inv16 = simd<uint32_t, 16>(0, 1) >= (uint32_t)valid;
          ks.merge(simd<float, 16>(0.0f), inv16);
          bias.merge(simd<float, 16>(NEG_BIG), inv16);
          vs.merge(simd<float, 16>(0.0f), inv16);
          vz.merge(simd<float, 16>(0.0f), inv16);
        }
        So = So * ks.replicate<RO>() + bias.replicate<RO>();
#if DIET_VFOLD
        {
          simd<float, RO> tmax = rmax16<RO>(So);
          simd<float, RO> mnew = max<float>(mo, tmax);
          alpha = exp2(mo - mnew);
          alpha.merge(simd<float, RO>(1.0f), tmax <= mo);
          mo = mnew;
          simd<float, RO * 16> Pm = exp2(So - simd<float, RO * 16>(mo.template replicate_vs_w_hs<RO, 1, 16, 0>(0)));
          Ah = Pm * vs.replicate<RO>();
          simd<float, RO * 16> Pz = Pm * vz.template replicate<RO>() - simd<float, RO * 16>(Ah) * 1024.0f;
          lo = lo * alpha + rsum16<RO>(Pm);
          zo = zo * alpha + rsum16<RO>(Pz);
        }
#else
        {
          simd<float, RO * 16> Pm = softmax_rows<RO>(So, vz, mo, lo, zo, alpha);
          Ah = Pm * vs.replicate<RO>();
        }
#endif
#endif
        if constexpr (QK_AHEAD == 2 && QKE) {
          if (i + 1 < ntiles) store_next();               // node 7: S_{i+1} after softmax(i) (QK(i+1) ran before it)
        }
        if constexpr (USE_WAR_NB && !XCHG_SKIP) {
          if (QKE ? (i + 2 < ntiles) : (i < ntiles - 1)) {   // S_i fully consumed by this thread (paired with the next wait)
#if WAR_FENCE
            fence<memory_kind::local>();
#endif
            nb_arrive(nbw);
          }
        }
        slm_block_store<half, RO * 16>(A_OFF + sgb + (uint32_t)par * (ROWS * 32) + (uint32_t)s * RO * 32, Ah);
        slm_block_store<float, RO>(AL_OFF + sgb + (uint32_t)par * 128 + (uint32_t)s * RO * 4, alpha);
      }
      if constexpr (!PV_EARLY) pv_and_v();
      if constexpr (QK_AHEAD == 3) {                      // node 7 attribution: QK(i+1)+store at the very end of step i
        if (i + 1 < ntiles) { qk_tile(Anext, Kq, qa, mk); store_next(); }
      }
      if constexpr (DYN) {
#if DYN_BF
        ui += (i < ntiles) ? 1 : 0;                       // node 11: select form
        const bool wr = (ui == UT);
        ui = wr ? 0 : ui;
        k_u += wr ? 1 : 0;
#else
        if (i < ntiles) { if (++ui == UT) { ui = 0; ++k_u; } }
#endif
      }
    };

#if DYN_DIAG
    const uint64_t tsc0 = rdtsc();
#endif
#if DIET_RING
    for (int i = 0; i <= ntiles; i += 2) {              // node 10 (DYN): ntiles is set inside the loop at the last unit's TK_P
      step(std::integral_constant<int, 0>{}, i);
      if (i + 1 <= ntiles) step(std::integral_constant<int, 1>{}, i + 1);
    }
#if DYN_DIAG
    if (s == 0) {
      const uint64_t tsc1 = rdtsc();
      simd<uint32_t, 8> d = 0u;
      d[0] = (uint32_t)tsc0; d[1] = (uint32_t)(tsc0 >> 32); d[2] = (uint32_t)tsc1; d[3] = (uint32_t)(tsc1 >> 32);
      d[4] = (uint32_t)ntiles; d[5] = (uint32_t)nstat;
      block_store<uint32_t, 8>(diag + ((size_t)(h * NWGH + chunk) * SPB + sp) * 8, d);
    }
#endif
#else
    for (int i = 0; i <= ntiles; ++i) step(std::integral_constant<int, 0>{}, i);
#endif
    // ======== node 8: skip-self intra-chunk fold of the SPB sub-stream states ========
    int pidx = chunk;                                        // phase-2 partial index
#if PART_FP16
    simd<float, ROWS> lall = 1.0f, zall = 0.0f;              // node 12: merged l, z of all 24 rows (writers)
#endif
    if constexpr (SPB > 1 && SPB_MERGE == 1) pidx = chunk * SPB + sp;
    bool writer = true;
    if constexpr (SPB_FOLD) {
      const uint8_t nbf = (uint8_t)(NB_FOLD + sg);
      const uint32_t fbase = XCH_OFF + (uint32_t)(sg * SPB) * SG_BYTES;     // chunk's SPB contiguous regions
      nb_sync_chunk(nbf);                                   // every thread of the chunk left its tile loop
      {
        const uint32_t so = fbase + FOLD_ST_OFF + (uint32_t)sp * 384 + (uint32_t)s * RO * 4;
        slm_block_store<float, RO>(so, mo);
        if (sp > 0) {
          slm_block_store<float, RO>(so + 128, lo);
          slm_block_store<float, RO>(so + 256, zo);
        }
      }
      simd<float, ROWS> fa = 1.0f, fb = 0.0f;
      const uint32_t ob_off = fbase + (uint32_t)s * (128 * NJ * 4);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if (sp > 0) {
#pragma unroll
          for (int c = 0; c < 2 * NJ; ++c)
            slm_block_store<float, 64>(ob_off + c * 256, O.template select<64, 1>(mt * NJ * 128 + c * 64));
        }
        nb_sync_chunk(nbf);                                 // stats + O(mt) of the source visible
        if (sp == 0) {
          if (mt == 0) {
            simd<float, ROWS> m0 = slm_block_load<float, ROWS>(fbase + FOLD_ST_OFF);
            simd<float, ROWS> m1 = slm_block_load<float, ROWS>(fbase + FOLD_ST_OFF + 384);
            simd<float, ROWS> l1 = slm_block_load<float, ROWS>(fbase + FOLD_ST_OFF + 384 + 128);
            simd<float, ROWS> z1 = slm_block_load<float, ROWS>(fbase + FOLD_ST_OFF + 384 + 256);
            simd<float, ROWS> M = max<float>(m0, m1);
            fa = exp2(m0 - M);
            fb = exp2(m1 - M);
            simd<float, RO> fao = fa.template select<RO, 1>(s * RO);
            simd<float, RO> fbo = fb.template select<RO, 1>(s * RO);
            simd<float, RO> l1o = l1.template select<RO, 1>(s * RO);
            simd<float, RO> z1o = z1.template select<RO, 1>(s * RO);
            lo = lo * fao + l1o * fbo;
            zo = zo * fao + z1o * fbo;
            mo = M.template select<RO, 1>(s * RO);
          }
          simd<float, 128 * NJ> Ob;
#pragma unroll
          for (int c = 0; c < 2 * NJ; ++c)
            Ob.template select<64, 1>(c * 64) = slm_block_load<float, 64>(ob_off + c * 256);
          simd<float, 128> fat = fa.template replicate_vs_w_hs<8, 1, 16, 0>(mt * 8);
          simd<float, 128> fbt = fb.template replicate_vs_w_hs<8, 1, 16, 0>(mt * 8);
#pragma unroll
          for (int j = 0; j < NJ; ++j)
            O.template select<128, 1>((mt * NJ + j) * 128) =
                O.template select<128, 1>((mt * NJ + j) * 128) * fat + Ob.template select<128, 1>(j * 128) * fbt;
        }
        if (mt + 1 < MT) nb_sync_chunk(nbf);                // O(mt) consumed before the source overwrites it
      }
      writer = (sp == 0);
#if PART_FP16
      // node 12: publish the merged (l, z) of the owned rows; every chunk thread passes the same barrier
      if (sp == 0) {
        slm_block_store<float, RO>(fbase + LZ_OFF + (uint32_t)s * RO * 4, lo);
        slm_block_store<float, RO>(fbase + LZ_OFF + 128 + (uint32_t)s * RO * 4, zo);
      }
      nb_sync_chunk(nbf);
      if (sp == 0) {
        lall = slm_block_load<float, ROWS>(fbase + LZ_OFF);
        zall = slm_block_load<float, ROWS>(fbase + LZ_OFF + 128);
      }
#endif
    }
#if P2_MODE == 0
    // owned-row stats -> global [h][k][r][NPART]
    if (writer) {
      simd<uint32_t, RO> roff = (simd<uint32_t, RO>(0, 1) + (uint32_t)(s * RO)) * (uint32_t)(NPART * 4);
      float* sb = stats + (size_t)h * 3 * ROWS * NPART + pidx;
      scatter<float, RO>(sb, roff, mo);
      scatter<float, RO>(sb + ROWS * NPART, roff, lo);
#if !PART_FP16
      scatter<float, RO>(sb + 2 * ROWS * NPART, roff, zo);   // node 12: z is folded into the fp16 partial
#endif
    }
#else
    // owned-row stats -> global [h][chunk][3][32] (row-contiguous record per chunk, merged in-kernel)
    {
      simd<uint32_t, RO> roff = (simd<uint32_t, RO>(0, 1) + (uint32_t)(s * RO)) * 4u;
      float* sb = stats + (size_t)(h * NCHUNK + chunk) * ST_STRIDE;
      scatter<float, RO>(sb, roff, mo, P2_STP);
      scatter<float, RO>(sb + 32, roff, lo, P2_STP);
      scatter<float, RO>(sb + 64, roff, zo, P2_STP);
    }
#endif
#else
    // ======== all-reduce exchange (design default form): every thread sums all partials ========
    simd<float, ROWS> mrow = NEG_BIG, lrow = 0.0f, zrow = 0.0f;
    int par = 0;
    for (int g0 = 0; g0 < ntiles; g0 += XT) {
      simd<uint32_t, 8 * CW * XT> vr;
      simd<half, 32 * XT> ksr, vsr, vzr;
      int valid[XT];
#pragma unroll
      for (int x = 0; x < XT; ++x) {
        const int i = g0 + x;
        int v = tok_end - (tok_begin + 16 * i);
        valid[x] = v < 0 ? 0 : (v > 16 ? 16 : v);
        if (valid[x] > 0) {                       // uniform across the WG
          const int y = tile_row(phys, i);
          simd<uint32_t, KDW * 16> kr = load_2d<uint32_t, KDW, 16, 1, true, false>(
              (const uint32_t*)k_packed, KW, SH, KW, kx, y);
          simd<uint16_t, 16 * CW> vraw = load_2d<uint16_t, CW, 16, 1, false, true>(
              (const uint16_t*)v_packed, VW, SH, VW, vx, y);
          vr.select<8 * CW, 1>(x * 8 * CW) = vraw.bit_cast_view<uint32_t>();
          ksr.select<32, 1>(x * 32) = block_load<half, 32>(k_scale + (size_t)y * HKV);
          vsr.select<32, 1>(x * 32) = block_load<half, 32>(v_scale + (size_t)y * HKV);
          vzr.select<32, 1>(x * 32) = block_load<half, 32>(v_zero + (size_t)y * HKV);
#if PF_DIST > 0
          if (i + PF_DIST < ntiles) {
            const int yp = tile_row(phys, i + PF_DIST);
            prefetch_2d<uint32_t, KDW, 16, 1>((const uint32_t*)k_packed, KW, SH, KW, kx, yp, pfp);
            prefetch_2d<uint16_t, CW, 16, 1>((const uint16_t*)v_packed, VW, SH, VW, vx, yp, pfp);
          }
#endif
          simd<float, 384> accs;
          qk_tile(accs, kr, qa, mk);
          const uint32_t slot = XCH_OFF + ((uint32_t)(par * NSLICE + s) * XT + x) * TILE_S_BYTES;
#pragma unroll
          for (int c = 0; c < 6; ++c)
            slm_block_store<float, 64>(slot + c * 256, accs.select<64, 1>(c * 64));
        }
      }

      barrier();   // all slice partials of this group visible (ping-pong slot `par`)

#pragma unroll
      for (int x = 0; x < XT; ++x) {
        if (valid[x] > 0) {
          simd<float, ROWS * 16> S;
          {
            const uint32_t base = XCH_OFF + (uint32_t)(par * NSLICE) * XT * TILE_S_BYTES + x * TILE_S_BYTES;
#pragma unroll
            for (int c = 0; c < 6; ++c)
              S.select<64, 1>(c * 64) = slm_block_load<float, 64>(base + c * 256);
#pragma unroll
            for (int s2 = 1; s2 < NSLICE; ++s2) {
              const uint32_t b2 = base + (uint32_t)s2 * XT * TILE_S_BYTES;
#pragma unroll
              for (int c = 0; c < 6; ++c)
                S.select<64, 1>(c * 64) += slm_block_load<float, 64>(b2 + c * 256);
            }
          }
          simd<float, 16> ks = ksr.select<16, 2>(x * 32 + h);
          simd<float, 16> vs = vsr.select<16, 2>(x * 32 + h);
          simd<float, 16> vz = vzr.select<16, 2>(x * 32 + h);
          ks *= kscale_c;
          simd<float, 16> bias = 0.0f;
          if (valid[x] < 16) {
            simd_mask<16> inv16 = simd<uint32_t, 16>(0, 1) >= (uint32_t)valid[x];
            ks.merge(simd<float, 16>(0.0f), inv16);
            bias.merge(simd<float, 16>(NEG_BIG), inv16);
            vs.merge(simd<float, 16>(0.0f), inv16);
            vz.merge(simd<float, 16>(0.0f), inv16);
          }
          S = S * ks.replicate<ROWS>() + bias.replicate<ROWS>();
          simd<float, ROWS> alpha;
          simd<float, ROWS * 16> P = softmax_rows<ROWS>(S, vz, mrow, lrow, zrow, alpha);
          if ((alpha != 1.0f).any()) rescale_rows(O, alpha);
          simd<half, 128 * MT> pa = P * vs.replicate<ROWS>();
          simd<uint32_t, 8 * CW> vrx = vr.select<8 * CW, 1>(x * 8 * CW);
          pv_tile(O, vrx, pa);
        }
      }
      par ^= 1;
    }
    if (s == 0) {
      simd<uint32_t, 16> o16 = simd<uint32_t, 16>(0, 1) * (uint32_t)(NCHUNK * 4);
      simd<uint32_t, 8> o8 = (simd<uint32_t, 8>(0, 1) + 16u) * (uint32_t)(NCHUNK * 4);
      float* sb = stats + (size_t)h * 3 * ROWS * NCHUNK + chunk;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        simd<float, ROWS> v = k == 0 ? mrow : (k == 1 ? lrow : zrow);
        scatter<float, 16>(sb + k * ROWS * NCHUNK, o16, simd<float, 16>(v.select<16, 1>(0)));
        scatter<float, 8>(sb + k * ROWS * NCHUNK, o8, simd<float, 8>(v.select<8, 1>(16)));
      }
    }
#endif

#if RES_PROBE
    if (s == 0 && sp == 0) {
      simd<uint32_t, 1> o0(0u);
      atomic_update<atomic_op::dec, uint32_t, 1>(res_ctr, o0, simd_mask<1>(1));
    }
#endif
    // ---- write the chunk partial O slice, natural dim order (nibble permutation undone) ----
#if PART_FP16
    if (writer) {
    // node 12: fp16 partial [HKV][ROWS][NPART][D] = (O + z) / l, z folded in fp32 BEFORE the down-convert
    // (O carries the +1024 nibble offset, z the matching -1024*sum(A) term)
    half* ob16 = reinterpret_cast<half*>(opart) + ((size_t)h * ROWS * NPART + pidx) * D + s * DS;
    simd<float, ROWS> il = 1.0f / lall;
    il.merge(simd<float, ROWS>(0.0f), lall <= 0.0f);
#elif XCHG_MODE == 1
    if (writer) {
    float* ob = opart + ((size_t)(h * NPART + pidx) * ROWS) * D + s * DS;
#else
    {
    float* ob = opart + ((size_t)(h * NCHUNK + chunk) * ROWS) * D + s * DS;
#endif
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const int r = mt * 8 + m;
        simd<float, DS> rv;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#if NSLICE == 4
          rv.select<16, 4>(j ^ 1) = O.select<16, 1>((mt * NJ + j) * 128 + m * 16);
#else
          rv.select<8, 4>((2 * j) ^ 1) = O.select<8, 1>((mt * NJ + j) * 128 + m * 16);
          rv.select<8, 4>((2 * j + 1) ^ 1) = O.select<8, 1>((mt * NJ + j) * 128 + m * 16 + 8);
#endif
        }
#if PART_FP16
        simd<half, DS> rh = (rv + (float)zall[r]) * (float)il[r];
        block_store<half, DS>(ob16 + (size_t)r * NPART * D, rh);
#elif P2_MODE == 0
        block_store<float, DS>(ob + (size_t)r * D, rv);
#else
        block_store<float, DS>(ob + (size_t)r * D, rv, P2_STP);   // L1-uncached: lands in L2 for the merger
#endif
      }
    }
    }   // node 8: writer
    }   // node 5: end of the active-chunk body (p0 < n_pages)

#if P2_MODE > 0
    // ================= node 5: in-kernel split-K merge (phase-2 fold) =================
    static_assert(XCHG_MODE == 1, "P2_MODE>0 merges the reduce-scatter (XCHG_MODE=1) stats layout");
    // Legal cross-WG cooperation (esimd-codegen-hygiene 6a): an atomic ticket where only the
    // LAST arriver proceeds; nobody ever waits on another WG. Every barrier below is reached
    // by all NSLICE threads (the branch conditions are WG-uniform: `old` is broadcast via SLM).
    int nch = (n_pages + CHUNK_PAGES - 1) / CHUNK_PAGES;
    if (nch > NCHUNK) nch = NCHUNK;
    auto ticket = [&](uint32_t cidx, uint32_t target) SYCL_ESIMD_FUNCTION -> bool {
      fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();   // release: own partial stores visible GPU-wide
      barrier();                                                              // ... for all 4 threads before the inc
      if (s == 0) {
        simd<uint32_t, 1> off((uint32_t)(cidx * 4));
        simd<uint32_t, 1> old = atomic_update<atomic_op::inc, uint32_t, 1>(ctr, off, simd_mask<1>(1));
        slm_block_store<uint32_t, 4>(TKT_OFF, simd<uint32_t, 4>(old[0]));
      }
      barrier();
      const uint32_t old = slm_block_load<uint32_t, 4>(TKT_OFF)[0];
      const bool last = (old == target - 1u);
      if (last && s == 0) {   // self-reset for the next call (every arrival of this call is already counted)
        simd<uint32_t, 1> off((uint32_t)(cidx * 4));
        atomic_update<atomic_op::store, uint32_t, 1>(ctr, off, simd<uint32_t, 1>(0u), simd_mask<1>(1));
      }
      return last;
    };
#if P2_MODE == 1
    if (!ticket((uint32_t)(h * NCTR + NGRP), (uint32_t)NCHUNK)) return;           // WG-uniform
    merge_partials<NCHUNK, true>(opart + (size_t)h * NCHUNK * ROWS * D, stats + (size_t)h * NCHUNK * ST_STRIDE,
                                 nch, s, h, nullptr, nullptr, q, k_new, v_new, out, newscale);
#else
    {
      const int grp = chunk / MERGE_GROUP;
      if (!ticket((uint32_t)(h * NCTR + grp), (uint32_t)MERGE_GROUP)) return;      // WG-uniform
      if constexpr (P2_ABL == 1) return;
      if (P2_ABL == 3 && seq_len >= 0) return;   // diagnostic: merge code compiled in, never executed
      int nv = nch - grp * MERGE_GROUP;
      nv = nv < 0 ? 0 : (nv > MERGE_GROUP ? MERGE_GROUP : nv);
      const size_t c0 = (size_t)h * NCHUNK + (size_t)grp * MERGE_GROUP;
      merge_partials_mlp<MERGE_GROUP, false>(opart + c0 * ROWS * D, stats + c0 * ST_STRIDE, nv, s, h,
                                         gpart + ((size_t)h * NGRP + grp) * ROWS * D,
                                         gstats + ((size_t)h * NGRP + grp) * ST_STRIDE,
                                         q, k_new, v_new, out, newscale);
      if (!ticket((uint32_t)(h * NCTR + NGRP), (uint32_t)NGRP)) return;          // WG-uniform
      if constexpr (P2_ABL == 2) return;                                       // diagnostic: level 1 only
      merge_partials_mlp<NGRP, true>(gpart + (size_t)h * NGRP * ROWS * D, gstats + (size_t)h * NGRP * ST_STRIDE,
                                 NGRP, s, h, nullptr, nullptr, q, k_new, v_new, out, newscale);
    }
#endif
#endif
  }
};

// ---------------------------------------------------------------------------
// phase 2: merge chunk partials + the SQ new bf16 tokens (causal), bf16 output
// one work item per (head, row, P2D-dim part)
// ---------------------------------------------------------------------------
#ifndef P2Q
#define P2Q (PART_FP16 ? 8 : 16)   // phase-2 dim parts per (head,row): D/P2Q dims each
#endif
constexpr int P2D = D / P2Q;
#if PART_FP16
// node 12: one WG of P2T = P2Q*P2_PSPLIT threads per (head,row). Thread (qd, ps) owns dims [qd*P2D, +P2D) of
// partials [ps*NPP, +NPP). Every load (stats m/l, the 2D fp16 partial block, q/k_new slice, v_new slice)
// is issued before the first dependent op; scores of the SQ new tokens are summed over the WG via SLM;
// split partial sums are reduced by ps==0 in fixed ps order (deterministic).
constexpr int P2T = P2Q * P2_PSPLIT;
constexpr int NPP = NPART / P2_PSPLIT;                 // partials per thread
constexpr int P2H = NPP > 32 ? 32 : NPP;               // 2D block height (<= 32 rows per message)
constexpr int NMSG = NPP / P2H;
constexpr int SDW = P2_WG ? D / P2T : D;               // new-token score dims per thread
static_assert(P2Q == 4 || P2Q == 8 || P2Q == 16, "P2Q 4|8|16");
constexpr int P2W = P2D > 32 ? 32 : P2D;              // 2D block width (<= 32 halves = 64 B)
constexpr int NXB = P2D / P2W;                         // x-blocks per thread (P2Q=4 -> 2)
static_assert(P2_PSPLIT == 1 || P2_PSPLIT == 2 || P2_PSPLIT == 4, "P2_PSPLIT 1|2|4");
static_assert(NPP % P2H == 0, "partials per thread must tile into 2D blocks");
static_assert(P2T <= 32, "doubleGRF: <= 32 threads per WG");
static_assert(P2_WG == 1 || P2_PSPLIT == 1, "P2_PSPLIT>1 needs the WG form");
static_assert(SDW >= 8 && SDW % 8 == 0, "score slice >= 8 dims");
constexpr uint32_t P2_SC_OFF = 0;                                        // [P2T][4] fp32 score partials
constexpr uint32_t P2_ACC_OFF = 512;                                     // [P2_PSPLIT-1][P2Q][P2D] fp32
constexpr uint32_t P2_SLM = P2_ACC_OFF + (uint32_t)(P2_PSPLIT > 1 ? P2_PSPLIT - 1 : 1) * P2Q * P2D * 4;
static_assert(P2T * 16 <= (int)P2_ACC_OFF, "score region");
struct Phase2H {
  const half* opart;    // [HKV][ROWS][NPART][D] fp16, (O + z) / l
  const float* stats;   // [HKV][3][ROWS][NPART] (m, l planes used)
  const bf16* q;
  const bf16* k_new;
  const bf16* v_new;
  const int32_t* seq_lens;
  bf16* out;
  float newscale;   // attn_scale * log2e

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    slm_init<P2_SLM>();
    const int lid = (int)it.get_local_id(0);
    const int grp = (int)it.get_group(0);          // = h * ROWS + r
    const int qd = lid % P2Q, ps = lid / P2Q;
    const int r = grp % ROWS, h = grp / ROWS;
    const int sq = r / GROUP, g = r % GROUP;
    const int qhead = h * GROUP + g;

    // ---- issue every load first ----
    const int seq_len = seq_lens[0];
    const float* sb = stats + (size_t)h * 3 * ROWS * NPART + (size_t)r * NPART;
    simd<float, NPART> mv = block_load<float, NPART>(sb);
    simd<float, NPART> lv = block_load<float, NPART>(sb + ROWS * NPART);
    // own partial range again (address offset instead of a runtime register-region index)
    simd<float, NPP> mm = block_load<float, NPP>(sb + ps * NPP);
    simd<float, NPP> lm = block_load<float, NPP>(sb + ROWS * NPART + ps * NPP);
    simd<half, NPP * P2D> P;
    {
      const half* base = opart + (size_t)(h * ROWS + r) * NPART * D;   // this row's NPART x D block
#pragma unroll
      for (int xb = 0; xb < NXB; ++xb)
#pragma unroll
      for (int m = 0; m < NMSG; ++m)
        P.template select<P2H * P2W, 1>((xb * NMSG + m) * P2H * P2W) = load_2d<half, P2W, P2H, 1, false, false>(
            base, D * 2 - 1, NPART - 1, D * 2 - 1, qd * P2D + xb * P2W, ps * NPP + m * P2H);
    }
    const int sd0 = P2_WG ? lid * SDW : 0;
    simd<bf16, SDW> qb = block_load<bf16, SDW>(q + ((size_t)sq * HQ + qhead) * D + sd0);
    simd<bf16, SDW> kb0 = block_load<bf16, SDW>(k_new + ((size_t)0 * HKV + h) * D + sd0);
    simd<bf16, SDW> kb1 = block_load<bf16, SDW>(k_new + ((size_t)1 * HKV + h) * D + sd0);
    simd<bf16, SDW> kb2 = block_load<bf16, SDW>(k_new + ((size_t)2 * HKV + h) * D + sd0);
    simd<bf16, P2D> vn0 = block_load<bf16, P2D>(v_new + ((size_t)0 * HKV + h) * D + qd * P2D);
    simd<bf16, P2D> vn1 = block_load<bf16, P2D>(v_new + ((size_t)1 * HKV + h) * D + qd * P2D);
    simd<bf16, P2D> vn2 = block_load<bf16, P2D>(v_new + ((size_t)2 * HKV + h) * D + qd * P2D);

    // ---- new-token scores ----
    simd<float, SDW> qf = qb;
    qf *= newscale;
    simd<float, 4> sp4 = 0.0f;
    sp4[0] = reduce<float>(qf * simd<float, SDW>(kb0), std::plus<>());
    sp4[1] = reduce<float>(qf * simd<float, SDW>(kb1), std::plus<>());
    sp4[2] = reduce<float>(qf * simd<float, SDW>(kb2), std::plus<>());
    simd<float, SQ> sn;
    if constexpr (P2_WG) {
      slm_block_store<float, 4>(P2_SC_OFF + (uint32_t)lid * 16, sp4);
      barrier();
      simd<float, P2T * 4> all = slm_block_load<float, P2T * 4>(P2_SC_OFF);
#pragma unroll
      for (int t = 0; t < SQ; ++t) sn[t] = reduce<float>(simd<float, P2T>(all.template select<P2T, 4>(t)), std::plus<>());
    } else {
      sn = sp4.template select<SQ, 1>(0);
    }
    simd<int32_t, SQ> ti(0, 1);
    sn.merge(simd<float, SQ>(NEG_BIG), ti > sq);        // causal: query sq attends new tokens t <= sq

    // ---- weights ----
    int n_pages = (seq_len + PAGE - 1) / PAGE;
    n_pages = n_pages > MAX_PAGES ? MAX_PAGES : n_pages;
    const int npv = ((n_pages + CHUNK_PAGES - 1) / CHUNK_PAGES) * (NPART / NCHUNK);
    simd<int32_t, NPART> ci(0, 1);
    simd_mask<NPART> dead = ci >= npv;
    mv.merge(simd<float, NPART>(NEG_BIG), dead);
    float M = hmax<float>(mv);
    const float Mn = hmax<float>(sn);
    M = Mn > M ? Mn : M;
    simd<float, NPART> wl = exp2(mv - M) * lv;
    wl.merge(simd<float, NPART>(0.0f), dead);
    simd<float, SQ> wn = exp2(sn - M);
    const float L = reduce<float>(wl, std::plus<>()) + reduce<float>(wn, std::plus<>());
    simd<int32_t, NPP> cm = simd<int32_t, NPP>(0, 1) + ps * NPP;
    simd<float, NPP> wm = exp2(mm - M) * lm;
    wm.merge(simd<float, NPP>(0.0f), cm >= npv);

    // ---- weighted partial sum over this thread's NPP partials (fixed order) ----
    simd<float, P2D> acc = 0.0f;
#pragma unroll
    for (int c = 0; c < NPP; ++c) {
      const float wc = wm[c];
#pragma unroll
      for (int xb = 0; xb < NXB; ++xb) {
        simd<float, P2W> pf = P.template select<P2W, 1>((xb * NPP + c) * P2W);
        acc.template select<P2W, 1>(xb * P2W) += pf * wc;
      }
    }
    if constexpr (P2_PSPLIT > 1) {
      if (ps > 0) slm_block_store<float, P2D>(P2_ACC_OFF + (uint32_t)(((ps - 1) * P2Q + qd) * P2D * 4), acc);
      barrier();
      if (ps > 0) return;
#pragma unroll
      for (int k = 1; k < P2_PSPLIT; ++k)
        acc += slm_block_load<float, P2D>(P2_ACC_OFF + (uint32_t)(((k - 1) * P2Q + qd) * P2D * 4));
    }
    acc += simd<float, P2D>(vn0) * (float)wn[0];
    acc += simd<float, P2D>(vn1) * (float)wn[1];
    acc += simd<float, P2D>(vn2) * (float)wn[2];
    simd<float, P2D> res = acc * (1.0f / L);
    simd<bf16, P2D> rbf = res;
    block_store<bf16, P2D>(out + ((size_t)sq * HQ + qhead) * D + qd * P2D, rbf);
  }
};
#endif
struct Phase2 {
  const float* opart;
  const float* stats;
  const bf16* q;
  const bf16* k_new;
  const bf16* v_new;
  const int32_t* seq_lens;
  bf16* out;
  float newscale;   // attn_scale * log2e

  void operator()(sycl::id<1> id) const SYCL_ESIMD_KERNEL {
    const int item = (int)id[0];
    const int qd = item % P2Q;
    const int r = (item / P2Q) % ROWS;
    const int h = item / (P2Q * ROWS);
    const int sq = r / GROUP, g = r % GROUP;
    const int qhead = h * GROUP + g;

    const int seq_len = seq_lens[0];
    int n_pages = (seq_len + PAGE - 1) / PAGE;
    if (n_pages > MAX_PAGES) n_pages = MAX_PAGES;
    const int nch = (n_pages + CHUNK_PAGES - 1) / CHUNK_PAGES;

    // new (unquantized) MTP token scores: query sq attends t_new <= sq
    simd<bf16, D> qb = block_load<bf16, D>(q + ((size_t)sq * HQ + qhead) * D);
    simd<float, D> qf = qb;
    qf *= newscale;
    simd<float, SQ> sn = NEG_BIG;
#pragma unroll
    for (int t = 0; t < SQ; ++t) {
      if (t <= sq) {
        simd<bf16, D> kb = block_load<bf16, D>(k_new + ((size_t)t * HKV + h) * D);
        simd<float, D> kf = kb;
        simd<float, D> pr = qf * kf;
        sn[t] = reduce<float>(pr, std::plus<>());
      }
    }
    // chunk stats (chunk-contiguous per row); node 8: NPART partials, npv valid
    const int npv = DYN ? NPART : nch * (NPART / NCHUNK);   // node 10: every persistent WG writes its partial
    const float* sb = stats + (size_t)h * 3 * ROWS * NPART + (size_t)r * NPART;
    simd<float, NPART> mv = block_load<float, NPART>(sb);
    simd<float, NPART> lv = block_load<float, NPART>(sb + ROWS * NPART);
    simd<float, NPART> zv = block_load<float, NPART>(sb + 2 * ROWS * NPART);
    simd<int32_t, NPART> ci(0, 1);
    mv.merge(simd<float, NPART>(NEG_BIG), ci >= npv);
    float M = hmax<float>(mv);
    const float Mn = hmax<float>(sn);
    M = Mn > M ? Mn : M;
    simd<float, NPART> w = exp2(mv - M);
    simd<float, NPART> wl = w * lv, wz = w * zv;
    wl.merge(simd<float, NPART>(0.0f), ci >= npv);
    wz.merge(simd<float, NPART>(0.0f), ci >= npv);
    float L = reduce<float>(wl, std::plus<>());
    const float Z = reduce<float>(wz, std::plus<>());
    simd<float, P2D> acc = Z;
    const float* ob = opart + ((size_t)h * NPART * ROWS + r) * D + qd * P2D;
#pragma unroll
    for (int c0 = 0; c0 < NPART; c0 += 8) {
      if (c0 < npv) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          simd<float, P2D> o = block_load<float, P2D>(ob + (size_t)(c0 + k) * ROWS * D);
          const float wk = w[c0 + k];   // w = 0 past nch (partials pre-zeroed at alloc: finite)
          acc += o * wk;
        }
      }
    }
    simd<float, SQ> wn = exp2(sn - M);
#pragma unroll
    for (int t = 0; t < SQ; ++t) {
      if (t <= sq) {
        simd<bf16, P2D> vb = block_load<bf16, P2D>(v_new + ((size_t)t * HKV + h) * D + qd * P2D);
        simd<float, P2D> vf = vb;
        const float wt = wn[t];
        acc += vf * wt;
        L += wt;
      }
    }
    simd<float, P2D> res = acc * (1.0f / L);
    simd<bf16, P2D> rbf = res;
    block_store<bf16, P2D>(out + ((size_t)sq * HQ + qhead) * D + qd * P2D, rbf);
  }
};

}  // namespace tq_k3v4_node12

// ============================================================================
// exported entry points
// ============================================================================
using tq_k3v4_node12::bf16;
using tq_k3v4_node12::half;

struct TqScratch {
  sycl::half* qh = nullptr;      // P0_MODE 0 only: [HKV][24][256] fp16
  float* opart = nullptr;        // [HKV][NCHUNK][24][256] fp32
  float* stats = nullptr;        // P2_MODE 0: [HKV][3][24][NCHUNK]; P2_MODE>0: [HKV][NCHUNK][3][32]
  float* gpart = nullptr;        // P2_MODE 2: [HKV][NGRP][24][256] fp32
  float* gstats = nullptr;       // P2_MODE 2: [HKV][NGRP][3][32]
  uint32_t* ctr = nullptr;       // P2_MODE>0: [HKV][NCTR] self-resetting tickets
  uint32_t* res = nullptr;       // RES_PROBE only: live / max-live phase-1 WG counters
  int32_t* olist = nullptr;      // node 10 (DYN): [2][MAX_PAGES] order list (phys id, valid tokens), written by phase 0
  uint32_t* dctr = nullptr;      // node 10 (DYN): [HKV][SPB] ticket counters, reset by phase 0
  uint32_t* diag = nullptr;      // node 10 DYN_DIAG: [HKV][NWGH][SPB][8]
};
static TqScratch g_scr;

static inline float tq_attn_scale() { return 1.0f / 16.0f; }   // 1/sqrt(256)

static inline size_t tq_stats_floats() {
  using namespace tq_k3v4_node12;
#if P2_MODE == 0
  return (size_t)HKV * NPART * 3 * ROWS;
#else
  return (size_t)HKV * NCHUNK * ST_STRIDE;
#endif
}

#if P0_MODE == 0 || P0_DIAG
extern "C" void tq_sdp_decode_paged_k3v4_mtp3__phase0(sycl::queue& q, const bf16* qin, sycl::half* qh,
                                                      const int32_t* block_table, const int32_t* seq_lens,
                                                      int32_t* olist, uint32_t* dctr) {
  using namespace tq_k3v4_node12;
  q.submit([&](sycl::handler& cgh) {
#if P0K_DPAS
    static_assert(!DYN && !ORDER, "DYN/ORDER need the Phase0 butterfly kernel (counter reset + order list)");
    cgh.parallel_for<class tq_node12_phase0_fwhtq>(sycl::nd_range<1>(sycl::range<1>(HKV * MT), sycl::range<1>(1)),
                                                  Phase0Dpas{qin, qh});
#else
    cgh.parallel_for<class tq_node12_phase0_fwhtq>(sycl::range<1>(HKV * ROWS + ((ORDER == 1 || ORDER == 2) ? P0_RANK_ITEMS : 0)), Phase0{qin, qh, block_table, seq_lens, olist, dctr});
#endif
  });
}
#endif

// phase 1 = the KV walk; with P0_MODE!=0 it also does the FWHT-Q prologue and with
// P2_MODE!=0 the split-K merge + MTP tokens + bf16 output (then it is the whole op).
extern "C" void tq_sdp_decode_paged_k3v4_mtp3__phase1(
    sycl::queue& q, const bf16* qin, const uint8_t* k_packed, const uint8_t* v_packed,
    const sycl::half* k_scale, const sycl::half* v_scale, const sycl::half* v_zero,
    const float* key_centroids, const int32_t* block_table, const int32_t* seq_lens,
    const bf16* k_new, const bf16* v_new, bf16* out, const sycl::half* qh, float* opart,
    float* stats, float* gpart, float* gstats, uint32_t* ctr) {
  using namespace tq_k3v4_node12;
  const float kc = tq_attn_scale() / (float)D * LOG2E;
  const float ns = tq_attn_scale() * LOG2E;
  Phase1 k1{k_packed, v_packed, k_scale, v_scale, v_zero, key_centroids, block_table, seq_lens,
            qh, opart, stats, kc,
            KLUT_KIND == 0 ? KMasks{0xFCu, 0xC0u, 0x3Cu, 0xF0u, 0x0Cu, 0u, 0u, 0u}
#if KLUT_ABL == 1   // node 6 diagnostic only (output invalid): same ISA, every quad offset forced into the first 256 B (one SLM bank row)
                           : KMasks{0u, 0u, 0u, 0u, 0xF8u, 0x80u, 0x78u, 0u},
#else
                           : KMasks{0u, 0u, 0u, 0u, 0x7F8u, 0x7F80u, 0x78u, 0x7800u},
#endif
            g_scr.res, qin, k_new, v_new, out, gpart, gstats, ctr, ns, g_scr.olist, g_scr.dctr, g_scr.diag};
  q.submit([&](sycl::handler& cgh) {
#if P0_MODE != 0 && P2_MODE != 0
    cgh.parallel_for<class tq_node12_fused_decode>(
#else
    cgh.parallel_for<class tq_node12_phase1_kvwalk>(
#endif
        sycl::nd_range<1>(sycl::range<1>((size_t)HKV * NWGH * NSLICE * SPB), sycl::range<1>(WG_THREADS)), k1);
  });
}

#if P2_MODE == 0
extern "C" void tq_sdp_decode_paged_k3v4_mtp3__phase2(
    sycl::queue& q, const float* opart, const float* stats, const bf16* qin, const bf16* k_new,
    const bf16* v_new, const int32_t* seq_lens, bf16* out) {
  using namespace tq_k3v4_node12;
  const float ns = tq_attn_scale() * LOG2E;
  q.submit([&](sycl::handler& cgh) {
#if PART_FP16
    cgh.parallel_for<class tq_node12_phase2_merge>(
        sycl::nd_range<1>(sycl::range<1>((size_t)HKV * ROWS * P2T), sycl::range<1>(P2T)),
        Phase2H{reinterpret_cast<const half*>(opart), stats, qin, k_new, v_new, seq_lens, out, ns});
#else
    cgh.parallel_for<class tq_node12_phase2_merge>(
        sycl::range<1>(HKV * ROWS * P2Q), Phase2{opart, stats, qin, k_new, v_new, seq_lens, out, ns});
#endif
  });
}
#endif

// Main export: one launch per call in the default (P0_MODE!=0, P2_MODE!=0) config; the
// control configs chain the separate phase kernels on the caller's in-order queue. No waits.
extern "C" void tq_sdp_decode_paged_k3v4_mtp3(
    sycl::queue& q, const bf16* qin, const uint8_t* k_packed, const uint8_t* v_packed,
    const sycl::half* k_scale, const sycl::half* v_scale, const sycl::half* v_zero,
    const float* key_centroids, const int32_t* block_table, const int32_t* seq_lens,
    const bf16* k_new, const bf16* v_new, bf16* output, sycl::half* qh_buf, float* opart_buf,
    float* stats_buf, float* gpart_buf, float* gstats_buf, uint32_t* ctr_buf) {
#if P0_MODE == 0 || P0_DIAG
  tq_sdp_decode_paged_k3v4_mtp3__phase0(q, qin, qh_buf, block_table, seq_lens, g_scr.olist, g_scr.dctr);
#endif
  tq_sdp_decode_paged_k3v4_mtp3__phase1(q, qin, k_packed, v_packed, k_scale, v_scale, v_zero,
                                        key_centroids, block_table, seq_lens, k_new, v_new, output,
                                        qh_buf, opart_buf, stats_buf, gpart_buf, gstats_buf, ctr_buf);
#if P2_MODE == 0
  tq_sdp_decode_paged_k3v4_mtp3__phase2(q, opart_buf, stats_buf, qin, k_new, v_new, seq_lens,
                                        output);
#endif
}

// ============================================================================
// golden-ULT slot contract
// ============================================================================
void kernel_slot_run(sycl::queue& q, void** dev_ptrs, int n) {
  (void)n;
  tq_sdp_decode_paged_k3v4_mtp3(
      q, static_cast<const bf16*>(dev_ptrs[0]), static_cast<const uint8_t*>(dev_ptrs[1]),
      static_cast<const uint8_t*>(dev_ptrs[2]), static_cast<const sycl::half*>(dev_ptrs[3]),
      static_cast<const sycl::half*>(dev_ptrs[4]), static_cast<const sycl::half*>(dev_ptrs[5]),
      static_cast<const float*>(dev_ptrs[6]), static_cast<const int32_t*>(dev_ptrs[7]),
      static_cast<const int32_t*>(dev_ptrs[8]), static_cast<const bf16*>(dev_ptrs[9]),
      static_cast<const bf16*>(dev_ptrs[10]), static_cast<bf16*>(dev_ptrs[ULT_N_IN]), g_scr.qh,
      g_scr.opart, g_scr.stats, g_scr.gpart, g_scr.gstats, g_scr.ctr);
}

int kernel_slot_alloc_intermediates(sycl::queue& q) {
  using namespace tq_k3v4_node12;
  if (ULT_IN_SIZES[7] != (unsigned long long)MAX_PAGES * 4 ||
      ULT_IN_SIZES[1] != (unsigned long long)NPHYS * PAGE * HKV * KBYTES) {
    fprintf(stderr, "kernel_slot: buffer geometry != compiled MAX_PAGES/NPHYS\n");
    return 0;
  }
  int n = 0;
#if P0_MODE == 0 || P0_MODE == 3 || P0_DIAG
  g_scr.qh = sycl::malloc_device<sycl::half>((size_t)(P0_MODE == 3 ? HKV * NCHUNK : HKV) * ROWS * D, q);
  if (!g_scr.qh) { fprintf(stderr, "kernel_slot: qh alloc failed\n"); return 0; }
  ++n;
#endif
  // node 12: PART_FP16=1 -> the same element count as fp16 ([HKV][ROWS][NPART][D] half = half the bytes)
  const size_t opart_floats = PART_FP16 ? (size_t)HKV * NPART * ROWS * D / 2 : (size_t)HKV * NPART * ROWS * D;
  g_scr.opart = sycl::malloc_device<float>(opart_floats, q);
  g_scr.stats = sycl::malloc_device<float>(tq_stats_floats(), q);
  if (!g_scr.opart || !g_scr.stats) {
    fprintf(stderr, "kernel_slot: intermediate alloc failed\n");
    return 0;
  }
  n += 2;
  // pre-zero the partials once so a merge never multiplies uninitialized bits (w=0 lanes)
  q.memset(g_scr.opart, 0, sizeof(float) * opart_floats);
  q.memset(g_scr.stats, 0, sizeof(float) * tq_stats_floats());
#if P2_MODE == 2
  g_scr.gpart = sycl::malloc_device<float>((size_t)HKV * NGRP * ROWS * D, q);
  g_scr.gstats = sycl::malloc_device<float>((size_t)HKV * NGRP * ST_STRIDE, q);
  if (!g_scr.gpart || !g_scr.gstats) { fprintf(stderr, "kernel_slot: group alloc failed\n"); return 0; }
  q.memset(g_scr.gpart, 0, sizeof(float) * (size_t)HKV * NGRP * ROWS * D);
  q.memset(g_scr.gstats, 0, sizeof(float) * (size_t)HKV * NGRP * ST_STRIDE);
  n += 2;
#endif
#if P2_MODE > 0
  g_scr.ctr = sycl::malloc_device<uint32_t>((size_t)HKV * NCTR, q);
  if (!g_scr.ctr) { fprintf(stderr, "kernel_slot: counter alloc failed\n"); return 0; }
  q.memset(g_scr.ctr, 0, sizeof(uint32_t) * (size_t)HKV * NCTR);   // zeroed ONCE; self-resetting afterwards
  ++n;
#endif
#if ORDER && !DYN
  g_scr.olist = sycl::malloc_device<int32_t>(2 * MAX_PAGES, q);   // node 11: ORDER=1 static map
  if (!g_scr.olist) { fprintf(stderr, "kernel_slot: ORDER alloc failed\n"); return 0; }
  q.memset(g_scr.olist, 0, sizeof(int32_t) * 2 * MAX_PAGES);
  n += 1;
#endif
#if DYN
  g_scr.olist = sycl::malloc_device<int32_t>(2 * MAX_PAGES, q);
  g_scr.dctr = sycl::malloc_device<uint32_t>(HKV * SPB, q);
  if (!g_scr.olist || !g_scr.dctr) { fprintf(stderr, "kernel_slot: DYN alloc failed\n"); return 0; }
  q.memset(g_scr.olist, 0, sizeof(int32_t) * 2 * MAX_PAGES);
  q.memset(g_scr.dctr, 0, sizeof(uint32_t) * HKV * SPB);
  n += 2;
#endif
#if DYN_DIAG
  g_scr.diag = sycl::malloc_device<uint32_t>((size_t)HKV * NWGH * SPB * 8, q);
  q.memset(g_scr.diag, 0, sizeof(uint32_t) * (size_t)HKV * NWGH * SPB * 8);
#endif
#if RES_PROBE
  g_scr.res = sycl::malloc_device<uint32_t>(2, q);
  q.memset(g_scr.res, 0, 2 * sizeof(uint32_t));
#endif
  q.wait();
  printf("KSLOT_NODE12 PART_FP16=%d P2Q=%d P2_PSPLIT=%d P2_WG=%d\n", PART_FP16, P2Q, P2_PSPLIT, P2_WG);
  printf("KSLOT_NODE11 DYN=%d UNIT_PAGES=%d FIRST_STATIC=%d ORDER=%d TICKET_AHEAD=%d NWG_PER_HEAD=%d (NWGH=%d UT=%d TK_A/B/P=%d/%d/%d) SPB=%d SPB_MODE=%d SPB_MERGE=%d NPART=%d WG_THREADS=%d NB_COUNT=%d\n",
         DYN, UNIT_PAGES, FIRST_STATIC, ORDER, TICKET_AHEAD, NWG_PER_HEAD, NWGH, UT, TK_A, TK_B, TK_P, SPB, SPB_MODE, SPB_MERGE, NPART, WG_THREADS, NB_COUNT);
  printf("KSLOT_CONFIG QK_AHEAD=%d K_LEAD=%d XCHG_SKIP=%d P0_MODE=%d P2_MODE=%d MERGE_GROUP=%d NGRP=%d P0_RB=%d NSLICE=%d CHUNK_PAGES=%d XCHG_TOKENS=%d KLUT_KIND=%d PF_DIST=%d PF_L1=%d PF2_DIST=%d PF2_ROWS=%d PF2_POS=%d PF2_L1=%d XCHG_MODE=%d WG_CHUNKS=%d S_SLOTS=%d SYNC_MODE=%d DIET_PAYLOAD=%d DIET_RING=%d DIET_SCALE=%d DIET_VFOLD=%d DIET_ROWS=%d DIET_TREE=%d PV_EARLY=%d SLM=%u NWG=%d\n",
         QK_AHEAD, K_LEAD, XCHG_SKIP, P0_MODE, P2_MODE, MERGE_GROUP, NGRP, P0_RB, NSLICE, CHUNK_PAGES, XCHG_TOKENS, KLUT_KIND, PF_DIST, PF_L1, PF2_DIST, PF2_ROWS, PF2_POS, PF2_L1, XCHG_MODE, WG_CHUNKS, S_SLOTS, SYNC_MODE, DIET_PAYLOAD, DIET_RING, DIET_SCALE, DIET_VFOLD, DIET_ROWS, DIET_TREE, PV_EARLY, (unsigned)SLM_TOTAL, HKV * NCHUNK / WG_CHUNKS);
  return n;
}

void kernel_slot_free_intermediates(sycl::queue& q) {
  if (g_scr.qh) sycl::free(g_scr.qh, q);
  if (g_scr.opart) sycl::free(g_scr.opart, q);
  if (g_scr.stats) sycl::free(g_scr.stats, q);
  if (g_scr.gpart) sycl::free(g_scr.gpart, q);
  if (g_scr.gstats) sycl::free(g_scr.gstats, q);
  if (g_scr.ctr) {
    // diagnostic: every ticket must be back at 0 after the last call (self-reset check)
    uint32_t hc[64] = {0};
    const size_t nc = (size_t)tq_k3v4_node12::HKV * tq_k3v4_node12::NCTR;
    q.memcpy(hc, g_scr.ctr, sizeof(uint32_t) * (nc < 64 ? nc : 64)).wait();
    uint32_t bad = 0;
    for (size_t i = 0; i < (nc < 64 ? nc : 64); ++i) bad += hc[i] != 0;
    printf("KSLOT_TICKETS nonzero_after_run=%u of %zu\n", bad, nc);
    sycl::free(g_scr.ctr, q);
  }
  if (g_scr.olist) sycl::free(g_scr.olist, q);
  if (g_scr.dctr) {
    uint32_t hc[8] = {0};
    q.memcpy(hc, g_scr.dctr, sizeof(uint32_t) * tq_k3v4_node12::HKV * SPB).wait();
    printf("KSLOT_TICKETS_DYN last-call counters (tickets taken per head x parity):");
    for (int i = 0; i < tq_k3v4_node12::HKV * SPB; ++i) printf(" %u", hc[i]);
    printf("\n");
    sycl::free(g_scr.dctr, q);
  }
  if (g_scr.diag) {
    using namespace tq_k3v4_node12;
    const int ns_ = HKV * NWGH * SPB;
    std::vector<uint32_t> d((size_t)ns_ * 8);
    q.memcpy(d.data(), g_scr.diag, sizeof(uint32_t) * d.size()).wait();
    uint64_t smin = ~0ull, smax = 0, emin = ~0ull, emax = 0; uint32_t umin = ~0u, umax = 0; double usum = 0;
    std::vector<uint64_t> ends;
    for (int i = 0; i < ns_; ++i) {
      const uint64_t t0 = (uint64_t)d[i * 8] | ((uint64_t)d[i * 8 + 1] << 32), t1 = (uint64_t)d[i * 8 + 2] | ((uint64_t)d[i * 8 + 3] << 32);
      smin = t0 < smin ? t0 : smin; smax = t0 > smax ? t0 : smax; emin = t1 < emin ? t1 : emin; emax = t1 > emax ? t1 : emax;
      const uint32_t u = d[i * 8 + 4] / UT; umin = u < umin ? u : umin; umax = u > umax ? u : umax; usum += u; ends.push_back(t1);
    }
    std::sort(ends.begin(), ends.end());
    const double span = (double)(emax - smin);
    auto pct = [&](double f) { return (double)(ends[(size_t)(f * (ns_ - 1))] - smin) / span; };
    printf("KSLOT_DIAG streams=%d span_ticks=%llu start_spread=%.3f end_first=%.3f end_p10=%.3f end_p50=%.3f end_p90=%.3f (fractions of span) units/stream min=%u max=%u mean=%.2f\n",
           ns_, (unsigned long long)(emax - smin), (double)(smax - smin) / span, (double)(emin - smin) / span, pct(0.1), pct(0.5), pct(0.9), umin, umax, usum / ns_);
    sycl::free(g_scr.diag, q);
  }
  if (g_scr.res) {
    uint32_t h[2] = {0, 0};
    q.memcpy(h, g_scr.res, sizeof(h)).wait();
    // node 6: the counter counts active chunk sub-groups (one inc per sub-group's s==0 thread)
    printf("KSLOT_RES_PROBE max_live_chunks=%u (%.2f per Xe core of 32 = %.1f threads/core; WG_CHUNKS=%d -> %.2f WG/core) live_at_end=%u SLM_per_WG=%u\n",
           h[1], h[1] / 32.0, h[1] * (double)NSLICE / 32.0, WG_CHUNKS, h[1] / 32.0 / WG_CHUNKS, h[0], (unsigned)tq_k3v4_node12::SLM_TOTAL);
    sycl::free(g_scr.res, q);
  }
  g_scr = TqScratch{};
}
