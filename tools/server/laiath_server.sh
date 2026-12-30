#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# laiath_server.sh -- the one way for an agent to start, probe and stop laiath-api.
# Never hand-write a launch or a probe: this wraps lib_laiath_server.sh (library path,
# readiness wait, served model id from /v1/models, abort on the first non-200).
usage() {
    cat <<'USAGE'
usage: laiath_server.sh <start|probe|smoke|stop> [args]
  start [gguf]   launch laiath-api and wait for /ready; prints LAIATH_MODEL
  probe          one chat request with the served id; exit 3 no served id, 4 first non-200
  smoke <gguf>   start + one request + stop; writes the smoke marker on success
  stop           stop the server
env: LAIATH_WS (default <repo>/laiath), LAIATH_PORT, LAIATH_GGUF, LAIATH_MODEL_DIR
USAGE
}

case "${1:-}" in
    -h|--help|help|"") usage; [ -n "${1:-}" ] && exit 0; exit 2;;
esac

cmd="$1"; shift
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LAIATH_WS="${LAIATH_WS:-$(cd "$here/../.." && pwd)/laiath}"
# shellcheck source=lib_laiath_server.sh
. "$here/lib_laiath_server.sh" || exit 1

case "$cmd" in
    start)
        [ -n "${1:-}" ] && LAIATH_GGUF="$1"
        laiath_start;;
    probe) laiath_probe_once;;
    smoke) laiath_smoke "${1:-}";;
    stop) laiath_stop;;
    *) echo "laiath_server.sh: unknown subcommand '$cmd'" >&2; usage >&2; exit 2;;
esac
