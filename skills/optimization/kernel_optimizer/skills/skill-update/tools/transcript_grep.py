#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Search Claude Code JSONL transcripts (main sessions or workflow agent transcripts) for lessons.

usage: transcript_grep.py <file.jsonl | dir> <regex> [--role user|assistant|tool] [--ctx N] [--max M]

Prints one hit per message: timestamp, role, agent/session id, and N chars of context around
the match. Text, tool_use inputs and tool_result outputs are all searched.
Typical sources:
  ~/.claude/projects/<project-slug>/<session-id>.jsonl          main conversations (incl. compacted
                                                               summaries: grep "Summary:" / "continued")
  ~/.claude/projects/<project-slug>/<session-id>/subagents/...  subagent / workflow transcripts
  workflow/.runs/<run_id>/agent_transcripts/agent-*.jsonl      copied workflow agent transcripts
Useful regexes: user corrections "(\\u4e0d\\u8981|\\u522b|wrong|instead|actually|\\u4e0d\\u5bf9)" (Python re \\uXXXX escapes for the Chinese words "don't" / "don't" / "that's wrong"), results "(PASS|FAIL|% of|us )",
dead ends "(worse|slower|no effect|rejected|falsified)", traps "(trap|bug|silently|gotcha)".
"""
import glob, json, os, re, sys

def texts(msg):
    c = msg.get('content') if isinstance(msg, dict) else msg
    if isinstance(c, str):
        yield 'text', c
    elif isinstance(c, list):
        for b in c:
            if not isinstance(b, dict):
                continue
            t = b.get('type')
            if t == 'text':
                yield 'text', b.get('text', '')
            elif t == 'tool_use':
                yield 'tool_use', json.dumps(b.get('input', {}), ensure_ascii=False)
            elif t == 'tool_result':
                cc = b.get('content')
                if isinstance(cc, list):
                    cc = ' '.join(x.get('text', '') for x in cc if isinstance(x, dict))
                yield 'tool', str(cc)

def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    src, pat = a[0], re.compile(a[1], re.I)
    role = a[a.index('--role') + 1] if '--role' in a else None
    ctx = int(a[a.index('--ctx') + 1]) if '--ctx' in a else 160
    mx = int(a[a.index('--max') + 1]) if '--max' in a else 200
    files = sorted(glob.glob(os.path.join(src, '**', '*.jsonl'), recursive=True)) if os.path.isdir(src) else [src]
    hits = 0
    for f in files:
        for line in open(f, errors='replace'):
            try:
                e = json.loads(line)
            except Exception:
                continue
            msg = e.get('message')
            if not msg:
                continue
            r = msg.get('role', e.get('type'))
            for kind, t in texts(msg):
                kr = 'tool' if kind == 'tool' else r
                if role and kr != role:
                    continue
                for m in pat.finditer(t):
                    s, en = max(0, m.start() - ctx), min(len(t), m.end() + ctx)
                    snip = re.sub(r'\s+', ' ', t[s:en])
                    print(f"[{e.get('timestamp', '')[:19]}] {kr:9s} {os.path.basename(f)[:28]}: ...{snip}...")
                    hits += 1
                    break
                if hits >= mx:
                    print(f'(stopped at --max {mx})')
                    return

if __name__ == '__main__':
    main()
