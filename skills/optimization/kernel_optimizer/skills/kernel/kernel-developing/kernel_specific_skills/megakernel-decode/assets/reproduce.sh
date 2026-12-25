#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Rebuild everything and run the number quoted in ../SKILL.md (cost of one cross-WG hand-off when
# all 32 WGs arrive together). Compare with the "measured on" line there.
set -e
cd "$(dirname "$0")"
bash build.sh
bash run.sh
