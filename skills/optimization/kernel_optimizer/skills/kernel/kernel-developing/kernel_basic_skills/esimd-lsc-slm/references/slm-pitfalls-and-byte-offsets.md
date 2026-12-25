# ESIMD LSC SLM — Common Pitfalls & Byte-Granular Offset Rules

Extracted from [`../SKILL.md`](../SKILL.md). Review before debugging any SLM hang, race, or silent corruption.

## Common Pitfalls

### 1. Forgetting `slm_init`

```cpp
// BAD: kernel uses SLM but no slm_init — undefined behavior or crash
[=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
    slm_block_store<half, 128>(0, data);  // UB: SLM not initialized
};

// GOOD: always init first
[=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
    slm_init<32768>();  // First statement
    slm_block_store<half, 128>(0, data);
};
```

### 2. Conditional Barriers Causing GPU Hang

```cpp
// BAD: some threads skip barrier — GPU deadlock
if (lid < 8) {
    // ... do work ...
    barrier();  // ONLY threads 0-7 hit this — HANG
}

// GOOD: all threads hit barrier unconditionally
if (lid < 8) {
    // ... do work ...
}
barrier();  // ALL threads hit this
```

A conditional barrier is the most common cause of GPU hangs in ESIMD kernels. The GPU will wait indefinitely for threads that never arrive.

### 3. Byte Offset vs Element Offset Confusion

```cpp
// BAD: element offset where byte offset is expected
slm_block_store<half, 128>(row * 128, data);  // WRONG: row*128 elements

// GOOD: byte offset
slm_block_store<half, 128>(row * 128 * (int)sizeof(half), data);  // CORRECT: bytes
```

All SLM operations use **byte offsets**. Multiply element indices by `sizeof(T)`.

### 4. SLM Size Exceeding Hardware Limit

```cpp
// BAD: 128 KB on BMG with other WGs needing SLM — reduced occupancy
slm_init<131072>();  // 128 KB — only 1 WG per XE core on BMG

// BETTER: minimize SLM footprint for higher occupancy
slm_init<65536>();   // 64 KB — allows 2 WGs per XE core (if SLM is the bottleneck)
```

### 5. Reading SLM Before Barrier After Write

```cpp
// BAD: race condition — may read stale data
slm_block_store<half, 128>(0, my_data);
auto other_data = slm_block_load<half, 128>(other_offset);  // RACE!

// GOOD: barrier between write and cross-thread read
slm_block_store<half, 128>(0, my_data);
barrier();
auto other_data = slm_block_load<half, 128>(other_offset);  // SAFE
```

### 6. `lsc_slm_scatter` Element-Major Layout Violation

Using address-major interleave (`select<16, 2>`) instead of element-major (`select<16, 1>(0)` then `select<16, 1>(16)`) when `NElts > 1` produces silent data corruption (systematic numerical errors, no crash).

---

## Offsets are BYTE-granular -- the row-stride trap

`slm_block_store/load<T, N>` address arguments count **bytes**, not elements.
A row of N bf16 halves occupies `2*N` bytes; writing rows at `mloc*N` instead
of `mloc*2*N` silently overlaps each row with half of its neighbour. Failure
signature: correct value *patterns* with amplitude stepping across the
overlapped rows, and a consumer that reads dense packed rows sees plausible
but wrong tiles. Verify staged bytes against a host-built expectation
(capture dump) instead of trusting downstream math.

Same-family rig hygiene: (1) debug capture regions in the device buffer must
never share a base or overlap each other (a 193-word dump into a 17-word
stride stomps neighbours; results look like register corruption);
(2) when reading captures back, remember the workgroup linear id layout
(e.g. `qi*HKV+gi`) -- reading item N while believing it is query N poisons
every conclusion downstream.
