# LAIATH UMA Memory Management Skill

Managing GPU shared memory on Intel iGPU (UMA architecture) for LLM inference with models larger than reported device memory.

---

## UMA Architecture (Intel Arc 140V)

```
System RAM (32 GB LPDDR5x)
  ├── CPU accessible (all 32 GB)
  ├── GPU shared memory (~18 GB physical limit, BIOS-controlled)
  │     ├── malloc_shared: allocates from shared pool (accessible by CPU + GPU)
  │     └── malloc_device: also from shared pool on iGPU (same as malloc_shared)
  └── Remaining: OS + application use
```

Key constraint: **Device reports 16 GB but physical shared memory limit is ~18 GB** (BIOS configurable).

---

## The Overcommit Trap

`malloc_shared` on Intel iGPU **overcommits virtual memory**:
- Allocation always succeeds (returns valid pointer)
- Physical pages allocated lazily on first access
- If physical limit exceeded: **kernel fails with `OUT_OF_RESOURCES`** at runtime
- This is NOT an allocation error — it's a kernel execution error

### Symptoms
```
[LAIATH] rope_neox error: level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)
```
Or worse: `Rust cannot catch foreign exceptions, aborting`

### Prevention: Budget Control
```rust
let budget_gb: f64 = env::var("LAIATH_RESIDENT_GB").unwrap_or("15.0").parse()?;
let budget_bytes = (budget_gb * 1024.0 * 1024.0 * 1024.0) as usize;

for layer in 0..n_layers {
    if used_bytes + estimate > budget_bytes { break; }
    layers.push(load_layer(layer));
    used_bytes += layer.arena.capacity();
}
```

---

## Memory Layout Strategy

### Layer Offloading Mode (default, safe)
```
GPU Resident:
  Global tensors:     913 MB  (embeddings, output, norms)
  Scratch buffers:    ~200 MB (forward pass intermediates)
  KV cache:           ~varies
  Total:              ~1.3 GB peak

Per forward-pass layer:
  Load:    ~500 MB (from CPU cache or GGUF file)
  Compute: run all kernels on this layer
  Release: drop DeviceArena → free 500 MB
  Repeat for next layer
```
Pro: Only ~1.3 GB GPU memory needed.
Con: ~150ms memcpy per layer per decode step = ~6s for 40 layers.

### Resident Mode (performance, requires more memory)
```
GPU Resident:
  Global tensors:     913 MB
  Resident layers:    30 × ~500 MB = 15.0 GB  (budget-controlled)
  Scratch + KV:       ~0.5 GB
  Total:              ~16.4 GB

On-demand layers:     10 × ~500 MB (loaded from CPU cache per forward pass)
```
Pro: 30/40 layers have zero memcpy overhead.
Con: Uses ~16.4 GB of 18 GB physical shared memory.

### Full Resident Mode (requires 24+ GB shared memory)
```
GPU Resident:         All 40 layers (20.5 GB) + global + scratch
  Total:              ~21.5 GB
```
Requires: BIOS shared memory ≥ 24 GB.

---

## DeviceArena Pattern

Avoid per-tensor `malloc_shared` (733 tensors = 733 allocations = slow + fragmented).
Instead: one arena per layer, sub-allocate with bump allocator.

```rust
pub struct DeviceArena {
    ptr: *mut u8,
    size: usize,   // total capacity
    offset: usize, // bump pointer
}

pub struct DeviceView<T> {
    ptr: *const T,
    len: usize,
    // No Drop — arena owns the memory
}
```

Per layer: 1 arena (~500 MB) holds all ~20 tensors for that layer.
Total: 41 allocations (1 global + 40 layers) vs 733 per-tensor allocations.

---

## Memory Budget Calculation

```
Available shared memory:         ~18 GB (BIOS)
- Global arena:                  -913 MB
- Scratch buffers:               -200 MB
- KV cache (40 tokens, 10 FA):  -100 MB
- Safety margin:                 -500 MB
= Layer budget:                  ~16.3 GB

Layer sizes:
  GDN layer:   ~503.5 MB
  FA layer:    ~496.8 MB
  Average:     ~500 MB

Layers that fit: 16300 / 500 ≈ 32 layers
Conservative (with margin): 30 layers (15.0 GB)
```

### Environment Variable Control
```bash
# Default: 15 GB
LAIATH_RESIDENT_GB=15.0 laiath-api.exe  # with the usual launch flags

# Aggressive: try 16 GB (may OOM on some systems)
LAIATH_RESIDENT_GB=16.0 laiath-api.exe  # with the usual launch flags

# Conservative: 12 GB (safe for 32 GB systems under load)
LAIATH_RESIDENT_GB=12.0 laiath-api.exe  # with the usual launch flags
```

---

## Weight Cache (CPU-side)

For on-demand layers, pre-load GGUF tensor data into CPU memory:
```rust
pub struct WeightCache {
    data: Vec<u8>,      // 20.5 GB of tensor data
    base_offset: u64,   // GGUF data_offset
}
```

Without: each layer load seeks GGUF file on NVMe (~450ms/layer).
With: memcpy from CPU memory to GPU shared memory (~150ms/layer).

The CPU cache uses ~20.5 GB of system RAM. On UMA, this competes with GPU shared memory for the same physical RAM pool. With 30 resident layers (15 GB) + CPU cache (20.5 GB), total = 35.5 GB > 32 GB system RAM. Solution: free CPU cache after all layers are resident.

---

## Debugging Memory Issues

### Check actual shared memory limit
```bash
# Intel GPU sysfs (Linux)
cat /sys/class/drm/card0/gt0/mem_RP0_freq_mhz

# Windows: check BIOS settings for "GPU Memory" or "Shared Memory"
# Or: watch for OUT_OF_RESOURCES errors at different budget levels
```

### Diagnose OOM
```
1. Set LAIATH_RESIDENT_GB=10 → works? → memory is the issue
2. Increase by 1 GB until failure → find physical limit
3. Set budget = (failure_point - 2 GB) for safety
```
