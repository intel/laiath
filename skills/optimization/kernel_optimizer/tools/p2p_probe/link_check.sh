#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# link_check.sh -- PCIe link state of every Intel GPU card (or the cards given), no root needed.
#   usage: link_check.sh [card ...]        e.g. link_check.sh 1 3   (DRM card numbers)
# The GPU endpoint of a B60/B70 reports a virtual 2.5 GT/s x1 link (it sits behind the card's own
# PCIe switch); the real link is the switch's upstream port. Walk up from the endpoint to the first
# ancestor whose max width is > 1 and compare its current speed/width with the lower maximum of
# that port and the port above it (the slot).
# Prints one line per card and LINK_CHECK_OK=1|0. A degraded link (e.g. 5.0 GT/s after GT resets)
# makes P2P and H2D 5-10x slower with no kernel log line (multi-gpu-tp-kernel-testing/SKILL.md).
ok=1
cards=("$@")
if [ ${#cards[@]} -eq 0 ]; then
  for c in /sys/class/drm/card[0-9]*; do
    [ -e "$c/device/vendor" ] || continue
    [ "$(cat $c/device/vendor)" = "0x8086" ] || continue
    case "$(cat $c/device/class)" in 0x03*) cards+=("${c##*card}");; esac
  done
fi
for n in "${cards[@]}"; do
  ep=$(readlink -f /sys/class/drm/card$n/device)
  d=$ep; found=""
  while [ "$d" != "/" ] && [ -n "$d" ]; do
    if [ -r "$d/max_link_width" ] && [ "$(cat $d/max_link_width 2>/dev/null)" -gt 1 ] 2>/dev/null; then found=$d; break; fi
    d=$(dirname "$d")
  done
  if [ -z "$found" ]; then echo "card$n $(basename $ep) link=unknown"; ok=0; continue; fi
  cs=$(cat $found/current_link_speed); ms=$(cat $found/max_link_speed)
  cw=$(cat $found/current_link_width); mw=$(cat $found/max_link_width)
  # The link trains to the lower capability of its two ends: compare with the
  # port above (root / downstream port) too. A Gen5 x16 card in a Gen5 x8 slot
  # is healthy at x8; it is degraded only below min(card max, slot max).
  up=$(dirname "$found")
  if [ -r "$up/max_link_width" ]; then
    uw=$(cat $up/max_link_width); us=$(cat $up/max_link_speed)
    [ "$uw" -lt "$mw" ] 2>/dev/null && mw=$uw
    [ "${us%% *}" \< "${ms%% *}" ] && [ "$(printf '%s\n%s\n' "${us%% *}" "${ms%% *}" | sort -g | head -1)" = "${us%% *}" ] && ms=$us
  fi
  st=OK; { [ "$cs" != "$ms" ] || [ "$cw" != "$mw" ]; } && { st=DEGRADED; ok=0; }
  echo "card$n gpu=$(basename $ep) port=$(basename $found) current=\"$cs x$cw\" max=\"$ms x$mw\" $st"
done
echo "LINK_CHECK_OK=$ok"
