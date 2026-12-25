#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# WP0 / V01: topology and fit of the two B70 cards (read only). See README.md.
# Prints MC-TOPO card=<i> bdf=<b> numa=<n> link=<speed>x<width> max=<speed>x<width> root=<rp> per card,
# then MC-TOPO-FIT yes|no reason=<...>. `--selftest` checks the fit rule on two embedded fixtures.
set -u
BIN="${BIN:-$(python3 "$(cd "$(dirname "$0")/../../.." && pwd)/.laiath/scripts/laiath_tmp.py" --task-dir)/multicard-probes/bin}"

# fit_rule numa0 numa1 curw0 maxw0 curw1 maxw1 cap   (cap: 1 PASS, 0 FAIL, nobin = probe binary missing)
fit_rule() {
  if [ "$7" = "nobin" ]; then echo "no reason=no-probe-binary"
  elif [ "$7" != "1" ]; then echo "no reason=cap-not-pass"
  elif [ "$1" != "$2" ]; then echo "no reason=numa-differs($1,$2)"
  elif [ "$3" != "$4" ] || [ "$5" != "$6" ]; then echo "no reason=link-width-below-max"
  else echo "yes reason=ok"; fi
}

if [ "${1:-}" = "--selftest" ]; then
  # fixture 1: fits; fixture 2 (mutated numa of card 1): must not fit
  r1=$(fit_rule 0 0 16 16 16 16 1)
  r2=$(fit_rule 0 1 16 16 16 16 1)
  r3=$(fit_rule 0 0 4 16 16 16 1)
  r4=$(fit_rule 0 0 16 16 16 16 nobin)
  case "$r1" in yes*) ;; *) echo "SELFTEST FAIL fit fixture gave: $r1"; exit 1;; esac
  case "$r2" in no*) ;; *) echo "SELFTEST FAIL numa-differs fixture gave: $r2"; exit 1;; esac
  case "$r3" in no*) ;; *) echo "SELFTEST FAIL narrow-link fixture gave: $r3"; exit 1;; esac
  case "$r4" in "no reason=no-probe-binary") ;; *) echo "SELFTEST FAIL no-binary fixture gave: $r4"; exit 1;; esac
  echo "SELFTEST PASS"; exit 0
fi

rd() { cat "$1" 2>/dev/null | tr -d '\n'; }
first() { printf '%s' "$1" | cut -d' ' -f1; }

mapfile -t BDFS < <(lspci -D -d 8086:e223 2>/dev/null | awk '{print $1}')
echo "MC-TOPO cards_found=${#BDFS[@]}"
declare -a NUMA CW MW
i=0
for b in "${BDFS[@]}"; do
  d=/sys/bus/pci/devices/$b
  numa=$(rd $d/numa_node); cs=$(rd $d/current_link_speed); cwid=$(rd $d/current_link_width)
  ms=$(rd $d/max_link_speed); mwid=$(rd $d/max_link_width)
  real=$(readlink -f "$d")
  # path components that look like BDFs, in order: root port first, the device itself last
  mapfile -t chain < <(printf '%s\n' "$real" | tr '/' '\n' | grep -E '^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$')
  root=${chain[0]:-unknown}
  echo "MC-TOPO card=$i bdf=$b numa=$numa link=$(first "$cs")x$cwid max=$(first "$ms")x$mwid root=$root"
  nb=$(( ${#chain[@]} - 1 ))
  for ((k=0; k<nb; k++)); do
    br=${chain[$k]}
    acs=$(lspci -vvv -s "$br" 2>/dev/null | grep -i ACSCtl | head -n 1 | sed 's/^[ \t]*//')
    echo "MC-TOPO-BRIDGE card=$i bridge=$br acs=${acs:-none-visible(needs root or no ACS cap)}"
  done
  NUMA[$i]=$numa; CW[$i]=$cwid; MW[$i]=$mwid
  i=$((i+1))
done
echo "MC-TOPO-IOMMU groups=$(ls /sys/kernel/iommu_groups 2>/dev/null | wc -l) cmdline=$(grep -oE '(intel_iommu|amd_iommu|iommu)=[^ ]*' /proc/cmdline | tr '\n' ' ')"

if [ "$i" -lt 2 ]; then echo "MC-TOPO-FIT no reason=cards-found-$i"; exit 1; fi

cap=nobin
if [ -x "$BIN/mc_probe_events" ]; then
  out=$("$BIN/mc_probe_events" --only cap 2>&1); echo "$out"
  if printf '%s\n' "$out" | grep -q 'MC-PROBE cap PASS'; then cap=1; else cap=0; fi
fi
res=$(fit_rule "${NUMA[0]}" "${NUMA[1]}" "${CW[0]}" "${MW[0]}" "${CW[1]}" "${MW[1]}" "$cap")
echo "MC-TOPO-FIT $res"
case "$res" in yes*) exit 0;; *) exit 1;; esac
