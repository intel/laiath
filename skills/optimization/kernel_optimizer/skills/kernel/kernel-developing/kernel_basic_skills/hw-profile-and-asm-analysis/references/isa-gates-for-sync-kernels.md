# ISA gates for kernels that synchronize through memory

A resident kernel that polls mailboxes or counters is correct only if *each* wait site compiles
to the intended load or atomic. A cached load spins forever on a stale line; a 64-bit atomic
where a 32-bit word was meant changes the protocol; a hidden spill changes the timing and the
register-resident preloads. Source and small probes do not prove what the final JIT kernel does.

Source: the release gates of the second decode megakernel family
(`kernel_specific_skills/megakernel-decode/references/case-qwen38-tp4-int4-awq.md`). The scripts
are copied in [`../assets/isa-gates/`](../assets/isa-gates/README.md) (`check_wait_load_isa.py`,
`check_atomic32_wait_sites.py`, `collect_inflight_resources.py`, `final_isa_artifact.py`). The IGC
behaviours below are as stated by those tools' authors; we have not reproduced them independently.

## What to check, per wait site

1. **Uncached wait loads, traced end to end.** Follow each intended wait load from LLVM IR
   (a load with `!lsc.cache.ctrl` = IGC cache code 2, i.e. L1 uncached / L3 cached, or an explicit
   `GenISA.LSCLoad` with that code) through its vISA id to the final LSC `send`. Fail if a
   kernel, an IR body, a send or the UC encoding is missing. Do **not** pass the gate by counting
   `.uc` occurrences in the whole dump: other loads can supply the count while a wait load
   lost its hint.
2. **Prefetches are not wait loads.** An `lsc_load ... .uc` with a null destination is a
   prefetch. Count those separately, and if prefetches are part of the design, require them
   explicitly.
3. **Atomic width and address space at every wait**: global IR → vISA → final send, `d32` vs `a64`
   and global vs generic per site. Kernels that mix 32- and 64-bit payload words need a separate
   proof for the 64-bit sites.
4. **GRF and spill bound to the code that actually runs.** IGC can dump a spilling allocation
   *and* a retry with the same kernel name and GRF count. The file-name suffix, or the absence of
   "(spilled)" in one dump, is not proof. Bind the dumped ISA to the kernel binary actually
   selected in the zebin (they hash and compare the code section). `private_size` is not the
   spill size; read the spilled declarations.
5. **Run on the full kernel and the real shapes.** Pass the complete dump of the kernel that is
   loaded, with the real kernel-name regex. One shape or a stand-alone probe does not cover the
   other shapes (row counts, variants).

## When to run

- After every rebuild that ships: a new SO keeps no proof from the old one, even with the same
  source SHA, because flags, compiler and include closure can differ.
- Together with the numerical, multi-GPU and end-to-end gates; the ISA gate does not replace them.
- Before attributing a hang or a slowdown to the protocol: first confirm the wait site still is
  what the source says.

## Related

- `resident-kernel-timing-methods.md` (layout noise, cumulative stops, diagnostic ring).
- `kernel_basic_skills/sycl-simt-codegen/references/igc-scheduling-and-isa-audit.md`: bytes in
  flight read off the selected final ISA, future-load hoisting, SBID reuse.
- `kernel_specific_skills/megakernel-decode/references/resident-grid-and-handoffs.md`: which
  loads must be uncached and why (atomic load = RMW).
- `kernel_toolchain_skills/sycl-esimd-build/references/errors-and-fixes.md` "Plain-SYCL traps in
  large persistent kernels".
