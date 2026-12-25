#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Rebuild the shipped configuration (the M7 kernel: every knob at its default) and print the numbers
# quoted in ../../references/case-minicpm5-2b-whole-step-b70.md: spill 0, correctness PASS, device
# time per token at pos 3600 (4k) and 7800 (8k). Clock is not locked; expect a few % spread.
set -e
cd "$(dirname "$0")"
bash build.sh
bash run.sh 3600 2 50
bash run.sh 7800 2 50
