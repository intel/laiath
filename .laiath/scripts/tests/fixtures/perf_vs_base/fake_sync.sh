#!/bin/bash
# LAIATH_GPU_SYNC stand-in for the at-base-inline tests (test file only; runs from the repo root).
#
# Prints `SYNCED <LAIATH_SYNC_COMMIT>` and `EXEC cd <tree> && <LAIATH_CASE_CMD>`.
#   <tree> = this repo root (head), or, when LAIATH_SYNC_TREE=base, a `git worktree add --detach` of
#   LAIATH_SYNC_COMMIT under $FAKE_SYNC_WORKTREE_ROOT (reused on a second call).
#   FAKE_SYNC_FAIL_WORKTREE=1 -> print `SYNC-TREE-FALLBACK` and use the head tree for a base sync.
#   FAKE_SYNC_LOG=<file> -> append one line `tree=<tree> sync_tree=<base|head> fallback=<0|1>` per call.
# One `git worktree add` at most per call; no loop and no re-invocation.
head_tree="$(pwd)"
tree="$head_tree"
role="head"
fallback=0
if [ "${LAIATH_SYNC_TREE:-}" = "base" ]; then
  role="base"
  wt="${FAKE_SYNC_WORKTREE_ROOT:-$head_tree/../fake-sync-worktrees}/base-${LAIATH_SYNC_COMMIT}"
  if [ "${FAKE_SYNC_FAIL_WORKTREE:-}" = "1" ]; then
    fallback=1
  elif [ -d "$wt" ] || git worktree add -q --detach "$wt" "$LAIATH_SYNC_COMMIT" >/dev/null 2>&1; then
    tree="$(cd "$wt" && pwd)"
  else
    fallback=1
  fi
  if [ "$fallback" = "1" ]; then
    echo "SYNC-TREE-FALLBACK"
  fi
fi
if [ -n "${FAKE_SYNC_LOG:-}" ]; then
  echo "tree=$tree sync_tree=$role fallback=$fallback" >> "$FAKE_SYNC_LOG"
fi
echo "SYNCED ${LAIATH_SYNC_COMMIT}"
echo "EXEC cd '${tree}' && ${LAIATH_CASE_CMD}"
