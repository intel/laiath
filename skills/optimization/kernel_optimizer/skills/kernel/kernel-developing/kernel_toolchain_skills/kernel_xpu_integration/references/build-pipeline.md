# Build Pipeline Reference

## Prerequisites
- Miniforge3 (or Mambaforge/Miniconda)
- Intel oneAPI Base Toolkit 2025.2 (provides icx/icpx compiler, SYCL runtime)
- Intel GPU driver (verify with `sycl-ls`)

## Step 1: Conda Environment
```batch
conda create -n lightx2v_kernel python=3.11 -y
conda activate lightx2v_kernel
pip install cmake scikit-build setuptools==72
conda install -c conda-forge ninja -y
```
- `setuptools==72` pinned for scikit-build compatibility
- `ninja` from conda-forge (not pip) for Windows binary

## Step 2: PyTorch XPU
```batch
pip install --no-cache-dir torch==2.9.1+xpu torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
```
Pulls in: intel-sycl-rt, dpcpp-cpp-rt, intel-opencl-rt, onemkl-sycl-*, mkl, tbb

## Step 3: oneDNN
```batch
pip install onednn==2025.2.0 onednn_devel==2025.2.0
```
- `onednn`: runtime (dnnl.dll)
- `onednn_devel`: headers + import lib (dnnl.lib)
- Installs into `<conda_env>/Library/lib/` and `<conda_env>/Library/include/`

## Step 4: Initialize oneAPI + Build
```batch
call "C:\Program Files (x86)\intel\oneAPI\setvars.bat"
```

### ESIMD DLL (doubleGRF)
```batch
cd lgrf_uni
icpx sdp_kernels.cpp -shared -o esimd.unify.lgrf.dll -DBUILD_ESIMD_KERNEL_LIB ^
    -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg -options -doubleGRF"
```
Produces: `esimd.unify.lgrf.dll` + `esimd.unify.lgrf.lib`

### PYD (PyTorch extension)
```batch
cd <project_root>
build.bat
```
Produces: `sycl_kernels.cp311-win_amd64.pyd`

## Build Order
1. DLL first (ESIMD SDP kernels)
2. PYD second (links against DLL's import lib)
3. Tests last

## Incremental Build
- Skip DLL if `esimd.unify.lgrf.dll` exists (delete to force rebuild)
- Don't wipe `build/` directory -- ninja handles incremental PYD builds
- Full rebuild from scratch: delete `build/` dir and `esimd.unify.lgrf.dll`

## Proxy 
Set before any network operations:
```batch
set HTTPS_PROXY=http://<your-proxy-host>:<port>
set HTTP_PROXY=http://<your-proxy-host>:<port>
```
