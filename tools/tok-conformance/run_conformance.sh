#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Tier-B full-path conformance runner: starts the LAIATH engine with
# LAIATH_DUMP_PROMPT_IDS set, POSTs every corpus.jsonl request to
# /v1/chat/completions sequentially (concurrency 1, so dump-line order ==
# corpus-line order), stops the engine, and leaves the dumped ids file for
# compare.py. Single-server discipline + orphan_guard.
#
# Usage:
#   run_conformance.sh --gguf <path> --hf <dir> --model-key <key> [--port N]
#                       [--corpus <corpus.jsonl>] [--out <dump.jsonl>]
#
# Requires LAIATH_WS (workspace dir containing target/release/laiath-api.exe),
# the same convention as tools/server/lib_laiath_server.sh.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GGUF="" HF="" MODEL_KEY="" PORT="18090"
CORPUS="$HERE/corpus.jsonl"
OUT="$HERE/dump_prompt_ids.jsonl"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --gguf) GGUF="$2"; shift 2 ;;
        --hf) HF="$2"; shift 2 ;;
        --model-key) MODEL_KEY="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --corpus) CORPUS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) echo "[run_conformance] unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$GGUF" ] || [ -z "$HF" ] || [ -z "$MODEL_KEY" ]; then
    echo "[run_conformance] usage: --gguf <path> --hf <dir> --model-key <key> [--port N] [--corpus <path>] [--out <path>]" >&2
    exit 1
fi
if [ ! -f "$CORPUS" ]; then
    echo "[run_conformance] ERROR: corpus not found: $CORPUS (run corpus/make_corpus.py first)" >&2
    exit 1
fi

export LAIATH_WS="${LAIATH_WS:-$(cd "$(dirname "$0")/../../laiath" && pwd)}"
export LAIATH_GGUF="$GGUF"
export LAIATH_PORT="$PORT"
# Canonical serving env (minimal subset of capture_corpus.sh's recipe):
# thinking high by default is a serving-time knob on the client side, not the
# server — the server only needs ctx/concurrency/kv-dtype/mtp knobs.
export LAIATH_MAX_CTX="${LAIATH_MAX_CTX:-32768}"
export LAIATH_MAX_TOKENS="${LAIATH_MAX_TOKENS:-8192}"
export LAIATH_KV_DTYPE="${LAIATH_KV_DTYPE:-bf16}"
export LAIATH_CONCURRENCY=1  # required: dump-line order == corpus-line order
export LAIATH_BENCH_MTP="${LAIATH_BENCH_MTP:-off}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

# The engine is a native Windows process: it needs an ABSOLUTE Windows-style
# path (C:/...) for LAIATH_DUMP_PROMPT_IDS. A relative or msys (/c/...) path
# either lands under the engine's own cwd or fails std::fs, silently producing
# an empty dump. Normalise to a mixed (forward-slash) Windows absolute path.
: > "$OUT"                                  # create/truncate at the shell's cwd first
OUT_WIN="$(cygpath -m -a "$OUT" 2>/dev/null || echo "$OUT")"
export LAIATH_DUMP_PROMPT_IDS="$OUT_WIN"
: > "$LAIATH_DUMP_PROMPT_IDS" 2>/dev/null || true
LOG="$HERE/run_conformance.log"; : > "$LOG"

SERVER_LIB="$HERE/../server"
source "$SERVER_LIB/lib_laiath_server.sh"
source "$SERVER_LIB/lib_env.sh"

orphan_guard() {
    tasklist 2>/dev/null | grep -qi laiath-api && { taskkill //IM laiath-api.exe //F >/dev/null 2>&1 || true; sleep 2; }
}
trap 'laiath_stop >/dev/null 2>&1 || true; orphan_guard' EXIT
orphan_guard

laiath_start || { echo "[run_conformance] server failed to start" >&2; exit 1; }

if curl -s --max-time 5 "http://127.0.0.1:${LAIATH_PORT}/version" 2>/dev/null | grep -q '"diagnostics":false'; then
    echo "[run_conformance] server built without the diagnostics feature; LAIATH_DUMP_PROMPT_IDS is ignored. Rebuild laiath-engine and laiath-api with --features ...,diagnostics" >&2
    exit 1
fi

python - "$CORPUS" "$LAIATH_MODEL" "$LAIATH_BASE_URL" "$LOG" <<'PY'
import json, sys, urllib.request

corpus_path, model, base_url, log_path = sys.argv[1:5]

with open(corpus_path, encoding="utf-8") as f:
    reqs = [json.loads(line) for line in f if line.strip()]

ok = 0
with open(log_path, "a", encoding="utf-8") as log:
    for idx, req in enumerate(reqs):
        body = dict(req)
        body["model"] = model
        body.setdefault("max_tokens", 16)
        body.setdefault("temperature", 0.0)
        http_req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_req, timeout=300) as r:
                r.read()
            ok += 1
            print(f"[run_conformance] request#{idx} OK", flush=True)
        except Exception as e:
            print(f"[run_conformance] request#{idx} FAILED: {e}", file=sys.stderr, flush=True)
            log.write(f"request#{idx} FAILED: {e}\n")

print(f"[run_conformance] posted {len(reqs)} requests, {ok} succeeded", flush=True)
PY

laiath_stop

echo "[run_conformance] dump written to: $LAIATH_DUMP_PROMPT_IDS"
echo "[run_conformance] next: python compare.py --corpus \"$CORPUS\" --laiath-ids \"$LAIATH_DUMP_PROMPT_IDS\" --hf \"$HF\""
