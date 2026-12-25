#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Print the skills tree with each SKILL.md's name, size and first description line, so a new
# lesson can be placed in the most specific existing skill (or a new sub-skill next to it).
# usage: skills/skill-update/tools/skill_tree.sh [skills_root] [grep-filter]
root=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
filter=${2:-.}
find "$root" -name SKILL.md | sort | while read -r f; do
  rel=${f#$root/}
  name=$(grep -m1 '^name:' "$f" | sed 's/name: *//')
  desc=$(awk '/^description:/{f=1; sub(/^description: *>? */,""); if ($0!="") {print; exit}; next} f{gsub(/^ +/,""); print; exit}' "$f")
  extra=""
  d=$(dirname "$f")
  [ -d "$d/assets" ] && extra="$extra assets/"
  [ -d "$d/references" ] && extra="$extra references/"
  printf '%-95s %5s lines%s\n    %s: %.150s\n' "$rel" "$(wc -l < "$f")" "$extra" "$name" "$desc"
done | grep -a -i -B1 -A1 -- "$filter" | grep -a -v "^--$"
