# SDP Flash Attention Performance Results

## Hardware
- Intel Battlemage (BMG, Xe2 discrete GPU)
- Peak: 135 TFLOPS FP16 XMX
- Practical BW: ~520 GB/s

## Kernel Variants
- **FP16 opt**: FP16 Q/K/V, FP16 DPAS, barrier+interleave optimization
- **BF16 pure**: BF16 Q/K/V, BF16 DPAS for both QK and SxV
- **BF16io**: BF16 input/output, hybrid -- BF16 DPAS for QK, FP16 DPAS for SxV (fastest)

## Tensor Layout
- Input/output: `[B, L, H, D]` (B=1, contiguous)
- Kernel internal: `[L, H, D]` (squeeze(0), zero-copy)
- Do NOT use `[B, H, L, D]` -- permute+contiguous adds ~5% overhead

## Correctness (rel_rms vs PyTorch SDPA on XPU, threshold < 0.05)

| Config | FP16 | BF16 | BF16io |
|--------|------|------|--------|
| 512x512 | 0.0009 | 0.0074 | 0.0027 |
| 1Kx1K | 0.0012 | 0.0100 | 0.0029 |
| 14Kx512 | 0.0009 | 0.0074 | 0.0027 |
| 14Kx14K | 0.0174 | 0.0388 | 0.0177 |

## Performance (B=1, H=32, D=128)

| Config | FP16 opt | BF16 | BF16io | torch SDPA FP16 | torch SDPA BF16 |
|--------|----------|------|--------|-----------------|-----------------|
| 8Kx8K | 10.0ms / 110T / 81% | 11.3ms / 97T / 72% | 9.5ms / 115T / 85% | 14.5ms / 76T / 56% | 14.0ms / 79T / 58% |
| 8Kx16K | 19.6ms / 112T / 83% | 22.5ms / 98T / 73% | 19.0ms / 116T / 86% | 28.9ms / 76T / 56% | 27.7ms / 79T / 59% |
| 14Kx512 | 1.4ms / 86T / 64% | 1.4ms / 82T / 61% | 1.2ms / 95T / 71% | 1.8ms / 65T / 48% | 1.8ms / 66T / 49% |
| 14Kx14K | 29.1ms / 111T / 82% | 33.1ms / 97T / 72% | 27.8ms / 116T / 86% | 39.8ms / 81T / 60% | 39.6ms / 82T / 60% |
| 16Kx16K | 39.4ms / 112T / 83% | 44.8ms / 98T / 73% | 37.8ms / 116T / 86% | 57.0ms / 77T / 57% | 54.8ms / 80T / 60% |

## Performance (B=1, H=12, D=128)

Head count scales linearly. H=12 is ~2.67x faster than H=32 (32/12 = 2.67).

| Config | FP16 opt | BF16io |
|--------|----------|--------|
| 8Kx8K | 3.7ms / 112T | 3.5ms / 118T |
| 16Kx16K | 14.6ms / 113T | 14.0ms / 118T |

## Roofline Analysis
- Large shapes (8K+): compute-bound, FP16 81-83%, BF16io 85-86% of peak
- Short KV (14Kx512): lower efficiency (64-71%) -- smaller compute-to-overhead ratio
- ESIMD kernels are 1.3-1.5x faster than torch SDPA across all shapes
- BF16io is consistently the fastest variant

## FLOPS Formula
```
FLOPs = 4 * B * H * q_len * kv_len * D
TFLOPS = FLOPs / time_seconds / 1e12
```
