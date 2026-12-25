#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# lock_freq.sh — Linux GPU frequency lock (sysfs), Linux counterpart of the Windows lock
# ============================================================================
# Pins min=max=<mhz> on card0's gt0 freq0 domain via sysfs, then verifies by
# readback. Emits the SAME contract as the Windows lock script so the
# director_agent parsing is unchanged:
#   LOCK_OK <min> <max>          (exit 0)
#   LOCK_FAIL <reason> ...       (exit 1)
#
# Usage:
#   lock_freq.sh <mhz>            pin min=max=<mhz> on card0 (xpu0 scope)
#   lock_freq.sh <mhz> <card>     pin on card<card> (default 0)
#   lock_freq.sh restore          restore the default range (rpe..rp0)
#   lock_freq.sh [status [card]]  print current range + resolved clock
#
# Save / restore the ORIGINAL range (use these from any automated caller):
#   lock_freq.sh <mhz> [card] --save <state.json> [--watchdog-s <s>]
#       before writing, records the current {min,max} in <state.json> (an
#       existing state file is kept: the first saved range is the original);
#       --watchdog-s starts a detached timer that restores from <state.json>
#       after <s> seconds unless a restore ran first (covers a caller that
#       dies or hangs while the clock is locked).
#   lock_freq.sh restore [card] --from <state.json>
#       restores exactly the saved range (falls back to rpe..rp0 with a
#       RESTORE_FALLBACK note when the file is missing), stops the watchdog,
#       and removes <state.json> once the readback matches.
#   Exit contract unchanged: LOCK_OK <min> <max> (0) / LOCK_FAIL ... (1).
#
# Root requirement: the sysfs freq files are root-writable. The script tries
# a direct write first, then `sudo -n` (passwordless sudo). Recommended
# sudoers NOPASSWD entry for exactly these two paths (one per card):
#   <user> ALL=(root) NOPASSWD: /usr/bin/tee /sys/class/drm/card0/device/tile0/gt0/freq0/min_freq, /usr/bin/tee /sys/class/drm/card0/device/tile0/gt0/freq0/max_freq
#
# Why sysfs and not xpu-smi: xpu-smi can be broken independent of
# permissions (observed "Failed to initialize MMIOManager: Device not
# found" even as a render-group member). Sysfs is the guaranteed path on
# the xe driver.
# ============================================================================
set -euo pipefail

# ---- flag parsing (flags may appear anywhere; positionals keep their meaning)
SAVE_FILE=""; FROM_FILE=""; WATCHDOG_S=""; POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --save) SAVE_FILE="$2"; shift 2 ;;
    --from) FROM_FILE="$2"; shift 2 ;;
    --watchdog-s) WATCHDOG_S="$2"; shift 2 ;;
    *) POS+=("$1"); shift ;;
  esac
done
set -- "${POS[@]+"${POS[@]}"}"
CARD="${2:-0}"

# LOCK_FREQ_SYSFS: test hook only (points the script at a fake freq0 dir)
FREQ0="${LOCK_FREQ_SYSFS:-/sys/class/drm/card${CARD}/device/tile0/gt0/freq0}"

if [ ! -d "$FREQ0" ]; then
  echo "LOCK_FAIL $FREQ0 not found" >&2
  exit 1
fi

read_val() { cat "$FREQ0/$1" 2>/dev/null || echo "?"; }

set_freq() { # $1 = file, $2 = mhz  — direct write, fall back to sudo -n tee
  local f="$FREQ0/$1"
  if [ -w "$f" ]; then
    echo "$2" > "$f" 2>/dev/null && return 0
  fi
  # NOTE: no `sudo -n true` gate here — a narrow sudoers grant (tee on the
  # two freq files only) does NOT cover `true`; attempt the granted command
  # directly and judge by its own exit status.
  if command -v sudo >/dev/null 2>&1; then
    echo "$2" | sudo -n tee "$f" >/dev/null 2>&1 && return 0
  fi
  return 1
}

min_f=$(read_val min_freq)
max_f=$(read_val max_freq)
rp0_f=$(read_val rp0_freq)
rpe_f=$(read_val rpe_freq)
cur_f=$(read_val cur_freq)

if [ $# -eq 0 ] || [ "$1" = "status" ]; then
  echo "FREQ_STATUS min=$min_f max=$max_f rp0=$rp0_f rpe=$rpe_f resolved=$cur_f"
  exit 0
fi

json_field() { # $1 = file, $2 = key -> integer value
  sed -n "s/.*\"$2\"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p" "$1" | head -1
}

if [ "$1" = "restore" ]; then
  want_min="$rpe_f"; want_max="$rp0_f"
  if [ -n "$FROM_FILE" ]; then
    if [ -f "$FROM_FILE" ]; then
      want_min=$(json_field "$FROM_FILE" min_mhz); want_max=$(json_field "$FROM_FILE" max_mhz)
      wd=$(json_field "$FROM_FILE" watchdog_pid || true)
      if [ -n "${wd:-}" ] && [ "$wd" != "$$" ] && [ "$wd" != "$PPID" ]; then
        kill "$wd" 2>/dev/null || true
      fi
    else
      echo "RESTORE_FALLBACK no state file $FROM_FILE, restoring rpe..rp0" >&2
    fi
  fi
  if [ "$min_f" = "$want_min" ] && [ "$max_f" = "$want_max" ]; then
    # already at the wanted range (typical: the lock never took) -- no write needed
    [ -n "$FROM_FILE" ] && rm -f "$FROM_FILE"
    echo "LOCK_OK $min_f $max_f"
    exit 0
  fi
  # widen first (max to rp0), then set min, then the wanted max: every
  # intermediate state keeps min <= max, which the driver requires.
  if ! set_freq max_freq "$rp0_f" || ! set_freq min_freq "$want_min" || ! set_freq max_freq "$want_max"; then
    echo "LOCK_FAIL restore-write failed (root needed?)" >&2
    exit 1
  fi
  min_f=$(read_val min_freq); max_f=$(read_val max_freq)
  if [ "$min_f" = "$want_min" ] && [ "$max_f" = "$want_max" ]; then
    [ -n "$FROM_FILE" ] && rm -f "$FROM_FILE"
    echo "LOCK_OK $min_f $max_f"
    exit 0
  fi
  echo "LOCK_FAIL restore readback min=$min_f max=$max_f (want $want_min/$want_max)" >&2
  exit 1
fi

case "$1" in
  ''|*[!0-9]*) echo "LOCK_FAIL bad target '$1' (expect MHz number or 'restore')" >&2; exit 1 ;;
esac
TARGET="$1"

if [ "$TARGET" -gt "$rp0_f" ] 2>/dev/null; then
  echo "LOCK_FAIL target $TARGET exceeds rp0 $rp0_f (hardware max)" >&2
  exit 1
fi

SAVED_NOW=0
if [ -n "$SAVE_FILE" ] && [ ! -f "$SAVE_FILE" ]; then
  SAVED_NOW=1
  mkdir -p "$(dirname "$SAVE_FILE")"
  printf '{"os": "linux", "card": %s, "min_mhz": %s, "max_mhz": %s, "locked_mhz": %s, "saved_at": "%s"}\n' \
    "$CARD" "$min_f" "$max_f" "$TARGET" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$SAVE_FILE"
fi

# max first, then min (same ordering the driver requires on restore)
if ! set_freq max_freq "$TARGET" || ! set_freq min_freq "$TARGET"; then
  # nothing changed (typical: no root) -> drop the state file we just wrote,
  # so a later restore does not report a failure for a lock that never took.
  if [ "$SAVED_NOW" = 1 ] && [ "$(read_val min_freq)" = "$min_f" ] && [ "$(read_val max_freq)" = "$max_f" ]; then
    rm -f "$SAVE_FILE"
  fi
  echo "LOCK_FAIL write failed (root needed? see sudoers NOPASSWD note)" >&2
  exit 1
fi

min_f=$(read_val min_freq); max_f=$(read_val max_freq)
if [ "$min_f" = "$TARGET" ] && [ "$max_f" = "$TARGET" ]; then
  if [ -n "$WATCHDOG_S" ] && [ -n "$SAVE_FILE" ]; then
    self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
    nohup bash -c "sleep $WATCHDOG_S; [ -f '$SAVE_FILE' ] && '$self' restore '$CARD' --from '$SAVE_FILE'" \
      >/dev/null 2>&1 &
    wpid=$!
    sed -i "s/}\$/, \"watchdog_pid\": $wpid}/" "$SAVE_FILE"
  fi
  echo "LOCK_OK $TARGET $TARGET"
  exit 0
fi

echo "LOCK_FAIL readback min=$min_f max=$max_f (want $TARGET/$TARGET)" >&2
exit 1
