#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Compressed send/DPAS order of an IGC .asm dump: Dn = n consecutive dpas, G* = >=4 SLM gathers,
# L2D = 2D block load, load.ugm = other global loads. Shows where refills / gathers sit vs DPAS.
for f in "$@"; do
  echo "== $f"
  grep -oE "dpas|load_block2d|load\.slm|store\.slm|barrier|load\.ugm|store\.ugm" "$f" |
    awk '{if($0=="dpas"){d++} else {if(d){printf "D%d ",d; d=0}; s=($0=="load.slm")?"g":$0; printf "%s ", s}} END{print ""}' |
    sed 's/load_block2d/L2D/g; s/\(g \)\{4,\}/G* /g'
done
