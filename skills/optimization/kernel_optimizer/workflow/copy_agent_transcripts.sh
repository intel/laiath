#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Copies the raw per-agent reasoning transcripts (journal.jsonl + every
# agent-<id>.jsonl) that the harness writes OUTSIDE this repo -- under
# <claude-projects-dir>/<session-id>/subagents/workflows/<run_id>/ -- into
# this run's own sandbox directory (workflow/.runs/<run_id>/agent_transcripts/),
# so a run's I/O envelopes (workflow/.runs/<run_id>/trace/*.json, written by
# each agent itself per its role file), its attempt-tree memory
# (workflow/.runs/<run_id>/memory/), and its full conversation transcripts
# all live side by side under one run-scoped sandbox and don't require
# digging through the harness's internal session directory to review.
#
# A kernel_optimizer.workflow.js script cannot do this itself: Workflow
# scripts have no filesystem/Node.js API access. This is a post-run step the
# calling agent/session runs manually after each Workflow() invocation.
#
# Usage: copy_agent_transcripts.sh <harness_transcript_dir> <run_id>
#   harness_transcript_dir: the "Transcript dir" path printed by the
#     Workflow tool's launch result, e.g.
#     "<claude-projects-dir>/<session-id>/subagents/workflows/<run_id>"
#   run_id: the same run_id passed as args.run_id to the workflow (must
#     match the workflow/.runs/<run_id>/ sandbox the agents wrote into)
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "usage: $0 <harness_transcript_dir> <run_id>" >&2
  exit 1
fi
SRC="$1"
RUN_ID="$2"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.runs/$RUN_ID/agent_transcripts"
if [ ! -d "$SRC" ]; then
  echo "error: harness transcript dir not found: $SRC" >&2
  exit 1
fi
mkdir -p "$DEST"
cp "$SRC"/journal.jsonl "$DEST/" 2>/dev/null || echo "warning: no journal.jsonl found under $SRC" >&2
cp "$SRC"/agent-*.jsonl "$DEST/" 2>/dev/null || echo "warning: no agent-*.jsonl files found under $SRC" >&2
echo "Copied agent transcripts to $DEST"
