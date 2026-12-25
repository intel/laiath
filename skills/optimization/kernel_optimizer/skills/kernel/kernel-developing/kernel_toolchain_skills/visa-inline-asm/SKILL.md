---
name: visa-inline-asm
description: Use this skill when a SYCL, ESIMD or sycl-tla kernel on an Intel GPU needs an instruction, cache policy or register layout that the C++ API does not expose, and you consider writing vISA inline assembly (`asm volatile("{ ... }")`). Covers when inline vISA is worth it, the constraint letters (`rw`, `=rw`, `P`), `.decl ... alias=<%N,0>` register aliasing, execution size and mask fields, regions, LSC load/store cache-policy fields, host fallbacks, how to check the generated ISA with an IGC dump, and the known traps. Use for "inline asm", "vISA", "lsc_load cache hint", "asm volatile on Intel GPU", "register alias", "send cache control".
---

# vISA inline assembly in SYCL / ESIMD kernels

Internal platform notes: see `an internal-only file`.

IGC accepts vISA text inside `asm volatile("{ ... }")` in device code. Each statement is compiled with
the rest of the kernel: IGC still does register allocation and scheduling, so inline vISA is a way to
state one instruction exactly, not a way to hand-schedule a kernel.

## When it is worth it

Use it only when the C++ / ESIMD API cannot say what you need:

| Need | Typical vISA | C++ alternative to try first |
|---|---|---|
| A cache policy per level on a load or store (stream data past L2/L3, keep a table in L1) | `lsc_load.ugm.<L1>.<L2>[.<L3>]`, `lsc_store.ugm...` | ESIMD `cache_hint` properties, `lsc_load` / `lsc_store` |
| A lane-private wide load as one message (8 dwords per lane) | `lsc_load.ugm... (M1, 16) %0:d32x8 flat[%1]:a64` | sub-group block loads (same data for the whole sub-group only) |
| A conversion, packed math or matrix instruction without an intrinsic on your toolchain | `.decl` aliases + the instruction | ESIMD / `xmx` intrinsics, `sycl::ext::oneapi::experimental` |
| Fences with a specific scope | `lsc_fence.ugm.<op>.<scope>` | `atomic_fence`, ESIMD `fence<>` |

If an intrinsic exists, prefer it: it survives compiler changes, and IGC can schedule around it.
Measure before and after. Inline vISA that does not change the generated ISA is just risk.

## Syntax

```cpp
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               "lsc_load.ugm.ca.uc (M1, 16) %0:d32x8 flat[%1]:a64\n"
               "}\n"
               : "=rw"(v)          // output: the register block holding v for all lanes
               : "rw"(addr));      // input: a per-lane 64-bit address
#else
  /* host / fallback path */
#endif
```

- Braces `{ }` open a vISA scope, so `.decl` names inside one statement do not clash with others.
- Constraints: `rw` = the variable's whole register block (all lanes, SoA), `=rw` for outputs,
  `P` = an immediate (compile-time integer), usable as `%N` inside the text (for example `d32x%2`).
- Operands are SIMD: in a sub-group-16 SYCL kernel a `uint32_t __attribute__((ext_vector_type(8)))`
  value is 8 x 16 dwords, laid out dword-major (element j of all 16 lanes is contiguous).
- `(M1, 16)` = mask group 1, execution size 16. Use `M1_NM` for "no mask" (ignore the execution mask,
  for example in code that must also run for disabled lanes).

### Register aliases

To use a C++ variable with another element type or as a flat array, declare an alias:

```cpp
asm volatile("{\n"
  ".decl CA v_type=G type=UD num_elts=128 alias=<%0,0>\n"   // %0 viewed as 128 x u32
  ".decl AA v_type=G type=UD num_elts=128 alias=<%1,0>\n"
  ".decl BA v_type=G type=UD num_elts=128 alias=<%2,0>\n"
  "add (M1, 16) CA(0,0)<1> AA(0,0)<1;1,0> BA(0,0)<1;1,0>\n"  // elements 0..15
  "add (M1, 16) CA(0,16)<1> AA(0,16)<1;1,0> BA(0,16)<1;1,0>\n"  // elements 16..31
  "}\n" : "=rw"(c) : "rw"(a), "rw"(b));
```

- `type=` uses vISA type names: `UD`/`D` (32-bit), `UW`/`W`, `UB`/`B`, `F`, `HF`, `BF`, `DF`, `Q`/`UQ`.
- `num_elts` x type size must not exceed the aliased variable.
- Operand form `NAME(row, col)<stride>` for destinations and `NAME(row, col)<vstride;width,hstride>`
  for sources; `col` counts elements of the declared type. Writing every offset in the column field
  (as above) avoids depending on the GRF width.
- Scratch temporaries: `.decl T v_type=G type=F num_elts=256 align=GRF` (no alias) inside the braces.

### LSC loads and stores

`lsc_load.ugm.<cache fields> (M1, 16) DST:d32x<N> flat[ADDR]:a64`. The cache fields are per level
(`ca` cached, `uc` uncached, `st` streaming, `wb` / `wt` for stores). The number of levels the target's
vISA expects differs between GPU generations; a shorter list is accepted and padded silently, so
always confirm the policy in the ISA dump (below). `d32xN` = N dwords per lane (N = 1, 2, 3, 4, 8 on
current targets, subject to the per-message limit).

## Check the generated ISA

```bash
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=dump icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device <gpu>" k.cpp
grep -h "sendg\?\.ugm" dump/*.asm | grep -o "load.*\|store.*" | sort | uniq -c
```

The comment on each `send` line spells the message (`load.ugm.d32x8.a64.ovf.ca.uc...`). Confirm the
message count, the data size and each cache field. The `.visaasm` file in the same dump shows your
inline text after IGC's rewriting.

## Traps

1. **Address constraints.** A SIMD1 (scalar) send with a `"rw.u"` address can be packed into a
   sub-register that the send does not read (wrong results, no error). Use a per-lane address with
   `"rw"`, or `.decl XA ... align=GRF` plus a `mov` inside the asm for scalar addresses.
2. **Silent padding of cache fields** (see above). Spell every level the target defines.
3. **Masks.** `(M1, 16)` honours the execution mask: in divergent code disabled lanes keep their old
   register values. Use `M1_NM` when the instruction must run for all lanes.
4. **Execution size vs data.** With 16 lanes and a 128-element alias, one `(M1, 16)` instruction covers
   only 16 elements: loop over the column offset, or use a larger execution size the target allows.
5. **No host path.** Guard with `#if defined(__SYCL_DEVICE_ONLY__)` and give a C++ fallback, or the host
   compilation pass fails. Keep the fallback equivalent; tests compare the two.
6. **Target-specific text.** Instructions and fields differ between GPU generations. Put the vISA
   behind a target macro and keep a portable path.
7. **Register pressure.** `"rw"` operands are whole register blocks; hoisting many of them (for
   example per-lane addresses) can cause spills. Check IGC's "Spill memory used" line.

## Example

`assets/visa_inline_asm_demo.cpp`: a lane-private 8-dword LSC load with a cache policy, and an `add` on
aliased registers, each checked against plain C++, with timing. Build lines are in the file header.

## Where the patterns come from

Production kernels that use inline vISA for the reasons above: cache-policy loads and stores for
streamed K/V and scratch buffers, cross-work-group fences, packed conversions feeding DPAS, and
matrix instructions without an intrinsic. When you need an instruction, look for an existing use in
the kernel libraries you build against and copy its form, then verify with the ISA dump.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
