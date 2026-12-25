# SDP Flash Attention Performance

## Expected Performance (BMG, B=1 H=32 D=128)

### Correctness (rel_rms vs PyTorch SDPA)

| Shape | FP16 | BF16 | BF16io |
|-------|------|------|--------|
| 512x512 | 0.0009 | 0.0074 | 0.0027 |
| 1Kx1K | 0.0013 | 0.0100 | 0.0029 |

### Performance (with doubleGRF, no spill)

| Shape | FP16 (ms/TF) | BF16 (ms/TF) | BF16io (ms/TF) | torch SDPA (ms/TF) |
|-------|-------------|-------------|---------------|-------------------|
| 8Kx8K | 13.8 / 79.7 | 13.6 / 81.1 | 13.1 / 83.9 | 19.1 / 57.4 |
| 8Kx16K | 27.4 / 80.2 | 27.0 / 81.4 | 26.5 / 83.0 | 38.2 / 57.6 |

### Performance (WITHOUT doubleGRF in dlink — broken)

| Shape | FP16 (ms/TF) | BF16 (ms/TF) | BF16io (ms/TF) |
|-------|-------------|-------------|---------------|
| 8Kx8K | 124.5 / 8.8 | 122.1 / 9.0 | 122.0 / 9.0 |
| 8Kx16K | 248.3 / 8.9 | 242.6 / 9.1 | 246.4 / 8.9 |

**9x slowdown without proper doubleGRF in dlink step.**

### Windows Reference (lightx2v_kernel_xpu, standalone DLL)

| Shape | FP16 (ms/TF) | BF16 (ms/TF) | BF16io (ms/TF) |
|-------|-------------|-------------|---------------|
| 8Kx8K | 10.0 / 110.3 | 11.3 / 96.9 | 9.5 / 115.2 |
| 8Kx16K | 19.6 / 112.3 | 22.5 / 97.8 | 19.0 / 115.8 |

Windows DLL uses standalone `icpx` AOT build (no PyTorch build system overhead).

## Roofline Analysis (BMG)

- **Peak FP16 TFLOPS**: 135.0
- **Peak memory BW**: 520 GB/s
- **BF16io achieved**: ~84 TFLOPS = **62% of peak** (Linux PyTorch ext)
- **BF16io achieved**: ~115 TFLOPS = **85% of peak** (Windows standalone DLL)

The Linux PyTorch extension path has some overhead vs standalone DLL compilation,
likely due to additional JIT target (`spir64`) in the dual-target build.

## FLOPs Formula

Standard attention FLOPs (B=1):
```
FLOPs = 4 * H * q_len * kv_len * D
```

For 8Kx8K, H=32, D=128: `4 * 32 * 8192 * 8192 * 128 = 1.10 TFLOPs`

## Quick Spill Check

If SDP kernels show ~9 TFLOPS instead of ~80 TFLOPS:
1. Check build log: `python setup_sycl.py install 2>&1 | grep -i spill`
2. Check dlink flags: `grep doubleGRF build/temp.*/build.ninja`
3. If missing from dlink, see `references/doublegrf-dlink-fix.md`
