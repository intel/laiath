#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ============================================================================
# ko_exec.sh — run/put/get against a remote kernel_optimizer execution target
# ============================================================================
# Runs LOCALLY in Git Bash on the Windows session; talks to the remote Linux
# execution host (optionally inside a docker container) over ssh. Disables
# MSYS path conversion so remote paths/args survive Git Bash unmangled.
#
# Usage:
#   ko_exec.sh run <ssh_host> [container]                 # script on stdin
#   ko_exec.sh put <ssh_host> [container] <local> <remote_dir>
#   ko_exec.sh get <ssh_host> [container] <remote> <local_dir>
#
# container may be the empty string ("") to run directly on the host.
# ============================================================================
set -euo pipefail
export MSYS_NO_PATHCONV=1

ACTION="${1:?usage: ko_exec.sh <run|put|get> <ssh_host> [container] ...}"
HOST="${2:?usage: ko_exec.sh <run|put|get> <ssh_host> [container] ...}"
CONTAINER="${3-}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)

# HOST is passed to ssh as its own argv element (never string-concatenated
# into a shell command), so it can't inject a second shell command -- but ssh
# itself still parses a leading '-' as an option, e.g. a "-oProxyCommand=..."
# HOST value would run arbitrary local commands. Reject that shape outright.
case "$HOST" in
  -*) echo "ko_exec.sh: refusing ssh_host '$HOST' -- looks like an ssh option, not a host" >&2; exit 1 ;;
esac

# Wraps a remote shell command so it runs inside CONTAINER (if set) or
# directly on the host. %q-quotes CONTAINER so a container name containing
# shell metacharacters can't break out of the constructed remote command
# string -- every other call site below that embeds $CONTAINER in a remote
# command string MUST go through this same quoting, never interpolate it
# directly.
remote_cmd() { # $1 = command string to run remotely
  if [ -n "$CONTAINER" ]; then
    printf 'docker exec -i %q bash -s' "$CONTAINER"
  else
    printf 'bash -s'
  fi
}
qcontainer() { printf '%q' "$CONTAINER"; }

case "$ACTION" in
  run)
    # Reads the script from OUR stdin, forwards it through ssh's stdin to
    # `bash -s` (host) or `docker exec -i ... bash -s` (container); ssh's own
    # exit status is the remote command's exit status.
    exec ssh "${SSH_OPTS[@]}" "$HOST" "$(remote_cmd)"
    ;;
  put)
    LOCAL="${4:?usage: ko_exec.sh put <ssh_host> [container] <local> <remote_dir>}"
    REMOTE_DIR="${5:?usage: ko_exec.sh put <ssh_host> [container] <local> <remote_dir>}"
    BASE="$(basename "$LOCAL")"
    DIR="$(dirname "$LOCAL")"
    if [ -n "$CONTAINER" ]; then
      ssh "${SSH_OPTS[@]}" "$HOST" "docker exec $(qcontainer) mkdir -p $(printf '%q' "$REMOTE_DIR")"
      tar -C "$DIR" -cf - "$BASE" \
        | ssh "${SSH_OPTS[@]}" "$HOST" "docker exec -i $(qcontainer) tar -C $(printf '%q' "$REMOTE_DIR") -xf -"
    else
      ssh "${SSH_OPTS[@]}" "$HOST" "mkdir -p $(printf '%q' "$REMOTE_DIR")"
      tar -C "$DIR" -cf - "$BASE" \
        | ssh "${SSH_OPTS[@]}" "$HOST" "tar -C $(printf '%q' "$REMOTE_DIR") -xf -"
    fi
    # Strip CRLF from any uploaded .sh files -- same reasoning as this repo's
    # .gitattributes eol=lf rule, but for content that didn't come through git.
    ssh "${SSH_OPTS[@]}" "$HOST" "$(remote_cmd)" <<EOF
find $(printf '%q' "$REMOTE_DIR/$BASE") -name '*.sh' -exec sed -i 's/\r\$//' {} +
EOF
    ;;
  get)
    REMOTE="${4:?usage: ko_exec.sh get <ssh_host> [container] <remote> <local_dir>}"
    LOCAL_DIR="${5:?usage: ko_exec.sh get <ssh_host> [container] <remote> <local_dir>}"
    mkdir -p "$LOCAL_DIR"
    REMOTE_DIR="$(dirname "$REMOTE")"
    REMOTE_BASE="$(basename "$REMOTE")"
    if [ -n "$CONTAINER" ]; then
      ssh "${SSH_OPTS[@]}" "$HOST" "docker exec $(qcontainer) tar -C $(printf '%q' "$REMOTE_DIR") -cf - $(printf '%q' "$REMOTE_BASE")" \
        | tar -C "$LOCAL_DIR" -xf -
    else
      ssh "${SSH_OPTS[@]}" "$HOST" "tar -C $(printf '%q' "$REMOTE_DIR") -cf - $(printf '%q' "$REMOTE_BASE")" \
        | tar -C "$LOCAL_DIR" -xf -
    fi
    ;;
  *)
    echo "ko_exec.sh: unknown action '$ACTION' (expected run|put|get)" >&2
    exit 1
    ;;
esac
