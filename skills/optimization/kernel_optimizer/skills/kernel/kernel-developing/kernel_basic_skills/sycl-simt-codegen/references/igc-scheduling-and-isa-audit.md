# IGC scheduling traps in SIMT code, and how to audit the final ISA

## 1. Past pipeline failures: check whether IGC kept the overlap

Hard gate used in every attempt: *in the final ISA, the future bank's destination registers
must not be read, reformatted (MOV) or scoreboard-waited (`sync.nop {$N.dst}`, `$N.dst` on an
instruction) before the current batch's last MAD.* This was the gate for those candidates at the
time. It does not replace dependency analysis for other layouts, and it is not a necessary condition
for every beneficial overlap. What was actually observed for each candidate:

| attempt | evidence in final ISA |
|---|---|
| two-batch UP pipeline | future sends at rel. lines 7/9; byte reshuffle with `$13.dst/$2.dst` at 17/31; first MAD at 82 |
| raw-dword banks kept until use | loads at 12/13; MOVs with `$11.dst/$15.dst` at 14/18; MAD at 68 (loop back-edge PHI forces materialization) |
| fully straight-line double bank | GDN: 4 banks compliant; QSA: `sync.nop {$2.dst}` right after the first load (line 137229/137230) |
| carry next-phase weights in registers across a phase | 2D load at 131522, `sync.nop` at 131550, MOV at 131551, MAD only at 132652; private_size 512→13312 B, cold +17.8 µs |

- `asm volatile("" ::: "memory")` orders memory ops only; ALU and register formatting moved freely
  (next-batch loads landed at lines 327–409, first MAD at 40).
- A vISA `FENCE_SW` pulled the sends earlier **and** the future's formatting with them: +1.43 µs.
- Loop back-edges / conditional PHIs force the future bank to be MOV-materialized; straight-line
  code helps sometimes but not reliably.
- A large jump in `private_size` without spill is a signal that an in-register array got
  materialized to scratch.

**Superseded (2026-11-16)**: the old conclusion "real double-buffering requires switching to ESIMD"
goes beyond the evidence in the table. On the original INT4 baseline, issuing the whole batch first and
then computing was more beneficial. A separate FP8 mono baseline already has a fixed lookahead and
preloads between signal and wait. Keep both kinds of evidence, and decide by the selected ISA's
sends/dependencies/SBIDs and the full-layer gain. When stronger scheduling control is needed, ESIMD can
be evaluated, but migrating is not automatic acceptance.

## 2. Other codegen traps (symptom → cause → fix)

- **+10–20 µs, private_size jumps** → runtime index into a small array (`peer[r]`, bank select)
  creates alloca/scratch (2944→11648 B; +19.9 µs GDN, +10.3 µs QSA) → scalars + `select`, or
  constant indices after full unroll. Counter-example: removing a 1920 B private frame in a
  different all-reduce changed nothing (30–33 µs both) — private frames matter only on hot paths.
- **Making a loop bound `constexpr` slowed a kernel 2.8×** (11.21→31.38 µs; tag checks 34→102,
  atomic32 reads 96→168) → IGC unrolled a polling loop; keep runtime bounds on polling loops.
- **Template "early exit" changed the whole kernel**: −8.0 µs and 77346→70276 instructions; an
  identity control (same template, no early exit) was +0.12 µs → always build an identity control
  for CFG edits, because the gain/loss is often whole-kernel rescheduling, not the edited phase.
- **Rounding via a `volatile` private temporary** → scratch traffic; use a register RTE convert
  (private 96→0 B, 16.63→16.03 µs). *observation*

## 3. Final-ISA audit procedure

1. Dump: `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir>` at **build** time for AOT, run time
   for JIT. `IGC_ShaderDumpRegexFilter` matches the dump file name/hash, not the C++ kernel name.
2. IGC may emit several candidates (spill attempt + retry). **Byte-compare the `.text.<kernel>`
   section of each candidate's `.dat/.progbin` with the ELF section of the zebin actually loaded**;
   discard coordinates from unselected ISA.
3. Compare the selected **complete code section**, and check the ABI/argument layout and static
   resources. **Superseded (2026-11-16)**: the old "ignore immediate offsets of argument loads" can
   hide real memory-access changes. Only differences that are declared before the comparison and
   proven byte-by-byte not to affect execution (e.g. an already-located post-EOT shader ID) may be
   normalized. Keep the original hash, the normalization rule and the diff; do not widen the mask
   after a failure.
4. For every claim, record: GRF mode, `spill_size`, GRF-spilled declarations, `private_size`,
   static instruction count, opcode inventory, and the line numbers of the sends/waits you rely on.
5. For cache-hint / atomic contracts, check each site (`.uc`, `atomic_*.d32/.d64`, scope) in the
   full kernel's ISA — a standalone probe with a global-AS pointer may emit hints the full kernel
   loses after a generic-AS cast.
6. When a private/spill/SLM field is missing, record unknown; do not default to zero. Keep flag spill
   and GRF spill separate. The complete code of the math test must match the actual model JIT.
   Identical code and static resources still do not guarantee identical performance; the control
   dtype/shape must also be measured. Do not simply call a regression noise.

## 4. Kernels in one `.so` are compiled together (device-module co-compilation) — rule

With `-fsycl`, the device code of all translation units of one link is linked first and then split into
device modules by the default `-fsycl-device-code-split=auto`: **kernels with the same properties (in
practice the same GRF mode) land in one module and IGC compiles them together.** "One kernel per TU" does
not isolate anything. Effects measured on the Qwen4 indexer megakernel (2 × B70, decode, interleaved A/B;
[case](../../../kernel_specific_skills/megakernel-decode/references/case-qwen4-indexer-tp2-b70.md)):

| change | effect on an untouched kernel in the same module |
|---|---|
| an unused, never-launched co-run kernel added to the image | QSA layer 180 → 218 µs |
| a new long-context kernel sorted before the 32K front kernel: kernel argument offsets moved by 0x100 | front kernel ISA differs in 4328 lines; 32K +1.6 µs |
| the long-context kernel's select rewritten | front kernel ISA 13573 → 14637 lines; 32K +1.9 µs |

Fixes, both measured:
- `-fsycl-device-code-split=per_kernel`: one module per kernel, isolation works (adding the long kernel no
  longer moved anything), but the 32K layer went 147.8 → 150.1 µs because the back-half kernel got a
  different (worse) schedule of its own.
- **Put the kernel that changes into its own shared library** (one `icpx -shared` per group, linked
  through `-Wl,-rpath,'$ORIGIN'`): 32K stayed at 147.8 µs and the long kernel could be edited freely.
  Script: `megakernel-decode/assets/case_qwen4_indexer_tp2/build_split2.sh`.

How to check a build: `megakernel-decode/assets/case_qwen4_indexer_tp2/tools/zebin_modules.py lib.so`
lists every embedded device module (zstd-compressed offload images too) and its kernels. Large extensions
co-compile too: the vllm-xpu-kernels `_xpu_C` library at the head of PR #755 has 108 modules with 6 mono
kernels in one of them.

Consequences for A/B work: a change that "helps kernel B" may be a reschedule of kernel A. Build the
control with the same module composition, and freeze the module boundaries before tuning a kernel to the
last percent.

## 5. Where the reschedule happens, and a barrier that IGC respects — observation

Diagnosis (same case, long-context front kernel, two builds that differ only by one debug timestamp):
diff the three IGC dump layers after normalizing register and label numbers.

| layer (IGC dump file) | difference |
|---|---|
| LLVM after IGC passes (`*_codegen.ll`), order of load / store / call | 27 lines (the timestamp itself) |
| vISA (`.visaasm`) | 11.3K of 28K lines |
| final ISA (`.asm`) | almost every line |

So the order change comes from vISA emission and the finalizer (scheduling + register allocation), not
from LLVM code motion. A side-effecting store splits the finalizer's scheduling region:
- One timestamp at the I role's index entry: 128K 180.8 → 176.3 µs.
- A store that never executes in production, `if (p.stamps && lid == 0) p.stamps[slot] = clock();`
  (`Q4_SCHED_FENCE36` in the case patch), kept the gain: 128K 180.7 → 176.3 µs and 256K 203.1 → 196.5 µs,
  with the output checked against the reference.
- Counter-examples: the same barrier at four other sites of the back-half kernel and in the 32K front
  kernel: all within 1%. Section 1 above: a vISA `FENCE_SW` in another kernel cost +1.43 µs. The barrier
  is a tool for a site where the ISA shows a bad move, not a general speed-up.

Inline vISA can express the same barrier without a store: `asm volatile("fence_sw\n");` is a scheduling
fence that the finalizer does not move instructions across and that emits no instruction in the final
ISA. A compile-only check on B70 (oneAPI 2026.1): an independent load placed after a 24-deep dependent
`mad` chain was hoisted above the chain without the fence and stayed after it with the fence. It controls
segment boundaries only; order and registers inside a segment are still the finalizer's. Not yet measured
in a megakernel.
