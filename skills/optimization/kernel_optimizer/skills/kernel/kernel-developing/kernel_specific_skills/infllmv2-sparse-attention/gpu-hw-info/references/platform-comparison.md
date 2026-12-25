# Xe2 vs Xe3 Platform Comparison for Sparse Attention

## Hardware Specifications

| Feature | BMG (Xe2 dGPU) | LNL (Xe2 iGPU) | PTL (Xe3 iGPU) | PTLH (Xe3 iGPU) |
|---------|----------------|-----------------|-----------------|-------------------|
| XE Cores | 20 | 8 | 12 | 12 |
| EUs / Core | 8 | 8 | 8 | 8 |
| Threads / EU | 8 | 8 | 8 | 8 |
| Total Threads | 1280 | 512 | 768 | 768 |
| Memory BW | 456 GB/s | 102 GB/s | 112 GB/s | 112 GB/s |
| Memory Type | GDDR6 | LPDDR5x | LPDDR5x | LPDDR5x |
| FP16 XMX | 163.8 TFLOPS | 65.5 TFLOPS | 99.6 TFLOPS | 99.6 TFLOPS |
| L3 Cache | 18 MB | 8 MB | 16 MB | 16 MB |
| SLM / Core | 160 KB | 160 KB | 192 KB | 192 KB |
| GRF | 128 regs (256 doubleGRF) | 128 regs (256 doubleGRF) | 128 regs (256 doubleGRF) | 128 regs (256 doubleGRF) |

## Implications for Sparse Attention

### Decode (Memory-Bandwidth Bound)

Decode performance is dominated by KV cache reads. Memory bandwidth is the critical factor.

| Platform | Peak BW | Expected Dense Decode BW (61% eff) | Relative |
|----------|---------|-------------------------------------|----------|
| BMG | 456 GB/s | ~278 GB/s | 1.0x |
| LNL | 102 GB/s | ~62 GB/s | 0.22x |
| PTL | 112 GB/s | ~68 GB/s | 0.24x |
| PTLH | 112 GB/s | ~68 GB/s | 0.24x |

**BMG is 4.0-4.5x faster than LNL/PTL for decode** due to GDDR6 bandwidth advantage.

For sparse decode, the gap narrows slightly because sparse reads a fixed 4 MB (fits better in cache), but pattern computation is still memory-bound for K pooling.

### Prefill (Compute Bound)

Prefill performance is dominated by DPAS (matrix multiply) throughput.

| Platform | FP16 XMX TFLOPS | Relative to BMG |
|----------|-----------------|-----------------|
| BMG | 163.8 | 1.0x |
| PTL | 99.6 | 0.61x |
| LNL | 65.5 | 0.40x |

- **BMG 1.6x faster than PTL** for compute-bound prefill
- **PTL 1.5x faster than LNL** due to more XE cores (12 vs 8)

### L3 Cache Impact

L3 determines how much KV cache can be served from cache vs memory:

```
KV tokens in L3 = L3_size / (num_kv_heads * head_dim * 2 bytes * 2 (K+V))
```

For MiniCPM4-8B (8 KV heads, HD=128):
| Platform | L3 | Cacheable KV Tokens |
|----------|-----|---------------------|
| BMG | 18 MB | ~9,216 tokens |
| LNL | 8 MB | ~4,096 tokens |
| PTL | 16 MB | ~8,192 tokens |

BMG and PTL can cache the full DENSE_LEN=8192 worth of KV data. LNL cannot, causing more memory traffic during dense decode at moderate sequence lengths.

For sparse attention with topk=64, sparse_block=64: 4 MB traffic per layer. Fits in all platforms' L3, but only for 1-2 layers (multi-layer sequential access evicts).

## Xe3 vs Xe2 Architectural Differences

Key similarities (source-compatible):
- **Same DPAS format**: Same instruction encoding, same systolic array dimensions
- **Same SLM limits**: 128 KB per XE core on all platforms
- **Same GRF**: 128 registers standard, 256 with doubleGRF
- **Same ESIMD API**: Identical intrinsics and programming model

Key differences:
- **More XE cores on Xe3**: PTL has 12 cores vs LNL's 8, giving 1.5x compute
- **Higher XMX throughput per core**: Xe3 cores achieve higher TFLOPS/core ratio
- **Same memory subsystem**: Both Xe2 iGPU and Xe3 iGPU use LPDDR5x (BW limited by platform, not architecture)

**For sparse attention kernels**: Xe2 and Xe3 use identical kernel code. Performance scales with core count (prefill) and memory bandwidth (decode).

## AOT Compilation Targets

| Platform | AOT Target | Example |
|----------|-----------|---------|
| BMG | `bmg-g21` | `TORCH_XPU_ARCH_LIST=bmg-g21` |
| LNL | `lnl-m` | `TORCH_XPU_ARCH_LIST=lnl-m` |
| PTL | `ptl-h` | `TORCH_XPU_ARCH_LIST=ptl-h` |
| PTLH | `ptl-h` | Same target as PTL |

Notes:
- DoubleGRF flag (`-Xs "-doubleGRF"`) is confirmed working on Xe2 (BMG, LNL). Xe3 (PTL) needs testing -- the flag should work but IGC behavior may differ.
- Multi-target build: `-fsycl-targets=spir64_gen -Xs "-device bmg-g21,lnl-m"` (comma-separated). May increase IGC crash risk.
- For development, single-target builds are more reliable.

## Source Compatibility

The same ESIMD kernel source files work across all platforms:
- `sdp_paged.h` -- prefill and decode SDP
- `sdp_paged_sparse.h` -- sparse decode SDP
- `sdp_paged_sparse_gqa.h` -- sparse prefill SDP
- `infllmv2_pattern.h` -- K pooling and topk
- `gdn_update.h` -- Gated Delta Network (hybrid model)

Only the AOT target in the build command changes. No `#ifdef` or platform-specific code paths needed.
