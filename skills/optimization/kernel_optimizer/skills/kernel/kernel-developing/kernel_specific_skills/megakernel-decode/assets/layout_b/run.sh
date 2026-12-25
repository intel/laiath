#!/usr/bin/env bash
# Run on one idle Xe2 card (default card 0): the byte-truth check, then the bandwidth probe.
set -e
cd "$(dirname "$0")"
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
./layout_b_check
./layout_probe
