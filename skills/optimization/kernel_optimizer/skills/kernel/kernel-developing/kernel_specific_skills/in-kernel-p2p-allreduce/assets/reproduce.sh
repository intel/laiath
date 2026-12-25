#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Rebuild everything and run the numbers quoted in ../SKILL.md (cost of one in-kernel all-reduce,
# one-way P2P latency). Compare with the "measured on" lines there; PCIe link speed matters
# (check /sys/bus/pci/devices/<bdf>/current_link_speed first).
set -e
cd "$(dirname "$0")"
bash build.sh
bash run.sh
