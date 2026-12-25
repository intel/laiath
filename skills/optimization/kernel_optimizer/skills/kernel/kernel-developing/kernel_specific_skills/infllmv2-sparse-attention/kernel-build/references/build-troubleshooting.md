# Build Troubleshooting Guide

## Common Issues and Solutions

| Symptom | Error Message | Cause | Fix |
|---------|--------------|-------|-----|
| Missing compiler | `icpx: command not found` | oneAPI not sourced | `source ~/intel/oneapi/setvars.sh --force` |
| Missing triton | `ModuleNotFoundError: No module named 'triton'` | vLLM build reinstalls NVIDIA triton | `pip install triton-xpu==3.6.0` (must redo after every vLLM rebuild) |
| IGC crash | `ocloc returned exit code -11` or exit code 245 | IGC compiler crash on complex kernel | Simplify kernel, or use single target (`spir64_gen` only, avoid `spir64_gen,spir64` dual target) |
| 9x slowdown | Kernel runs at ~9 TFLOPS instead of ~80 TFLOPS | doubleGRF missing from device-link step | Ensure `esimd_build_extention.py` injects `-doubleGRF` into `-fsycl-link` step. See `doublegrf-dlink-fix.md` |
| 10KB spill | `scratch memory: 10240 bytes` in shader dump | Same as above -- doubleGRF dlink issue | Same fix as above |
| Type error in .sycl | `no member named 'ScalarType' in namespace 'torch'` | Wrong namespace in SYCL source | Use `at::ScalarType` not `torch::ScalarType` in `.sycl` files |
| Stale kernel behavior | Old kernel code runs despite source changes | Build cache not cleared | Run `python setup_sycl.py clean` before `python setup_sycl.py install` |
| Wrong GPU target | `ocloc: unsupported device` or silent wrong codegen | TORCH_XPU_ARCH_LIST not set | `export TORCH_XPU_ARCH_LIST=bmg-g21` for BMG |
| Undefined symbols at link | `undefined symbol: _Z...` in import | Missing TORCH_LIBRARY_FRAGMENT | Add function binding in `torch_extension_sycl_lgrf.cc` (or `_sycl.cc` for standard GRF) |
| develop mode fails | Extension not found after `setup.py develop` | SYCL extensions incompatible with develop mode | Use `python setup_sycl.py install` (not `develop`) |

## Build Commands

### Full Clean Build
```bash
source ~/intel/oneapi/setvars.sh --force
export TORCH_XPU_ARCH_LIST=bmg-g21
cd ~/vllm_env/vllm-kernel-custom
python setup_sycl.py clean
python setup_sycl.py install
```

### Verify Build Success
```python
import vllm_kernel_custom.common_ops as ops
import vllm_kernel_custom.common_ops_lgrf as ops_lgrf
print("Both extensions loaded successfully")
```

### Debug Build (with shader dumps)
```bash
export IGC_ShaderDumpEnable=1
export IGC_ShaderDumpEnableAll=1
python setup_sycl.py install 2>&1 | tee build.log
grep "scratch memory" build.log  # Check for spill
```

## Frequently Hit Sequences

### After vLLM Rebuild
```bash
# vLLM's setup.py often reinstalls nvidia triton, breaking triton-xpu
pip install triton-xpu==3.6.0
# Verify
python -c "import triton; print(triton.__version__)"  # Should print 3.6.0
```

### After Kernel Source Change
```bash
# Always clean first to avoid stale .o files
python setup_sycl.py clean && python setup_sycl.py install
```

### IGC Crash Workaround
If a kernel causes IGC to crash (SIGSEGV in ocloc):
1. Try single AOT target: ensure only `spir64_gen` in `-fsycl-targets`, not `spir64_gen,spir64`
2. Reduce kernel complexity: split large kernels, reduce template instantiations
3. Check IGC version: `ocloc compile --help` should show version. Update oneAPI if needed.
4. Set `IGC_ShaderDumpEnable=1` to get partial dumps before crash for diagnosis

### Linker Errors
If `undefined symbol` appears when importing the extension:
1. Check the function is declared in the `.sycl` file with `extern "C"` or proper name mangling
2. Check `torch_extension_sycl_lgrf.cc` (for lgrf extension) or `torch_extension_sycl.cc` (for standard) has the `TORCH_LIBRARY_FRAGMENT` entry
3. Ensure the `.sycl` file is listed in the correct extension's `sources` in `setup_sycl.py`
