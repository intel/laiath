# Stall-sampling and ISA tools (from the Q4_K MoE gate_up study, B70)

- `gate.py <dump_dir>`: ISA gate over `VC_asm*gate_up*.asm` from an `IGC_ShaderDumpEnable=1` dump. It prints
  numGRF, spill, `call`, null drains (`sync.allrd/allwr null`), dpas count, RA type (`//.RA type`) and
  `.BankConflicts`. Change the glob for other kernels.
- `stall.py <st.metrics.csv> <kernel.asm> <kernel-substring> <name> <out.txt>`: maps
  `unitrace --stall-sampling` per-IP samples onto the asm dump of the same JIT build. IP is the running sum of
  8 B (compacted) / 16 B instructions. It writes an annotated hot-loop listing and attributes SBID stalls to the
  instruction that produced the awaited token.
- `ts.py <ts.bin>`, `phase.py <ts.bin> <class-fn>`: analyze in-kernel timestamps. A timestamp build writes a u64
  clock per (WG, tile, thread, event). The scripts give per-phase cycles per block and the relative phase of
  threads on one EU. The array shape (64 WG × 96 tiles × 32 threads × 16 events) is hard-coded; adapt it.
Method: `../../references/stall-isa-method.md`.
