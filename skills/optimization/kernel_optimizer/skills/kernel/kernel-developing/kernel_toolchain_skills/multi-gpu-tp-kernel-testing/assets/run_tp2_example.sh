#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# run_tp2_example.sh <gpu_ids e.g. 2,3> [ko_root] -- TP2 example on the multi-process golden ULT.
G=${1:?gpu ids}; KO=${2:-$(cd "$(dirname "$0")"/../../../../../.. && pwd)}
A=$(cd "$(dirname "$0")" && pwd); W=${WORK:-$PWD/tp2_example}; T=$KO/workflow/knowledge/templates/kernel_ult_cpp
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
set -u
mkdir -p $W && python3 $A/gen_tp2_gemv_case.py $W/data >/dev/null
python3 $KO/workflow/tools/check_tp_shards.py $W/data/contract_meta.json | tail -1
for fl in kernel profile; do
  D=$W/b_$fl; rm -rf $D; mkdir -p $D
  cp $T/ult_framework_tp.cpp.template $D/ult_framework.cpp; cp $T/build.sh $T/run_ult.sh $D/
  cp $A/tp2_gemv_allreduce_slot.cpp $D/kernel_slot.cpp
  python3 $KO/workflow/tools/gen_ult_config.py $W/data/contract_meta.json --warmup 20 --iters 200 \
      --l3-bytes 27262976 --out-dir $D --candidate-out-dir $D >/dev/null
  (cd $D && bash build.sh bmg std $fl > build.txt 2>&1) || { echo "BUILD FAIL ($fl)"; tail -20 $D/build.txt; exit 1; }
done
ZE_AFFINITY_MASK=$G ULT_TIMEOUT_S=120 bash $W/b_kernel/run_ult.sh | grep -E "ULT_TP_IPC|ULT_CORRECTNESS:|ULT_RANK_IDENTITY:|ULT_RESULT"
sleep 20   # let the previous rank group tear down
ZE_AFFINITY_MASK=$G ULT_TIMEOUT_S=120 python3 $KO/workflow/tools/count_launches.py $W/b_profile \
    --slot $W/b_profile/kernel_slot.cpp | head -1
