#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Build one tile config of cute_h3x_torch.cpp into its own torch op library.
#   SYCLTLA=<sycl-tla checkout @ 2fc09973bfdf15755090fcb0e3b6ad236408a992> ./build.sh <name> [-DX_...=...]
#   -> cute_h3x_<name>.so, op torch.ops.cute_h3x_<name>.sdp(q, k, v, causal)
# Optional env: PY (python with torch-xpu, default python3), ONEAPI (default /opt/intel/oneapi/2026.1),
#               AOT_DEVICE (default bmg-g31 = B70; bmg-g21 = B60/B580), OUT_DIR (default: this dir).
# One config per .so, one .so per process (avoids SYCL kernel-name interposition between DSOs).
set -e
NAME=$1; shift
: "${SYCLTLA:?set SYCLTLA to a sycl-tla checkout at commit 2fc09973bfdf15755090fcb0e3b6ad236408a992}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python3}; ONEAPI=${ONEAPI:-/opt/intel/oneapi/2026.1}; AOT_DEVICE=${AOT_DEVICE:-bmg-g31}; OUT_DIR=${OUT_DIR:-$DIR}
# temp root, never the system temp dir (SDL): <LAIATH>/.laiath/tmp/run, else <kernel_optimizer>/.tmp/run
tmp_root() {
  local d="$1" ko=""
  while :; do
    if [ -f "$d/.laiath/scripts/laiath_tmp.py" ]; then echo "$d/.laiath/tmp/run"; return; fi
    if [ -z "$ko" ] && [ -f "$d/workflow/kernel_optimizer.workflow.js" ]; then ko="$d"; fi
    if [ "$d" = / ]; then echo "${ko:-$1}/.tmp/run"; return; fi
    d=$(dirname "$d")
  done
}
TMPROOT=$(tmp_root "$DIR"); mkdir -p "$TMPROOT"; export TMPDIR="$TMPROOT"   # icpx temp files too
source $ONEAPI/oneapi-vars.sh --force >/dev/null 2>&1
export PATH=$ONEAPI/bin/compiler:$ONEAPI/bin:$PATH
# doubleGRF needs BOTH this env var AND "-options -doubleGRF" below.
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"
export IGC_allowDecompose2DBlockFuncs=0
TD=$($PY -c "import torch,os;print(os.path.dirname(torch.__file__))")
PYINC=$($PY -c "import sysconfig;print(sysconfig.get_paths()['include'])")
icpx -std=gnu++20 -O3 -DNDEBUG -fPIC -shared -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device $AOT_DEVICE -options -doubleGRF" \
  -Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
  -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -DIGC_allowDecompose2DBlockFuncs=0 -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DX_NS=cute_h3x_$NAME "$@" \
  -I"$DIR/overlay" -I"$SYCLTLA/include" -I"$SYCLTLA/tools/util/include" -I"$SYCLTLA/examples/common" -I"$SYCLTLA/applications" \
  -I"$PYINC" -I"$TD/include" -I"$TD/include/torch/csrc/api/include" \
  -Wno-unknown-pragmas -Wno-unused-variable -Wno-unused-but-set-variable -Wno-unused-local-typedef \
  -Wno-uninitialized -Wno-reorder-ctor -Wno-logical-op-parentheses -Wno-unused-function -Wno-deprecated-copy \
  -L"$TD/lib" -ltorch -ltorch_python -ltorch_cpu -ltorch_xpu -lc10 -lc10_xpu -Wl,-rpath,"$TD/lib" \
  -o "$OUT_DIR/cute_h3x_$NAME.so" "$DIR/cute_h3x_torch.cpp"
# Spill check: any non-zero spill_size in the zebin metadata means the config is broken (5-10x slower).
BIN=$(mktemp -p "$TMPROOT"); objcopy -O binary --only-section=__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen "$OUT_DIR/cute_h3x_$NAME.so" "$BIN"
echo "BUILD OK $NAME  spill/private: $(strings "$BIN" | grep -E 'spill_size|private_size' | sort | uniq -c | tr '\n' ' ')"
rm -f "$BIN"
