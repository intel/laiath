"""Provenance script: freeze newtest5 evidence into fixtures. Reads a local harness run; NOT run by tests."""
import json, glob, re, os, shutil
B = '<scratch>/newtest5/'
OUT = os.path.dirname(os.path.abspath(__file__))
MAIN = B + 'archive/archive/artifacts/resolve_session.jsonl'
TOOLS = {'Bash', 'Read', 'Grep', 'Glob', 'Edit', 'Write'}
NO_TESTSET_ALLOW = 'adbebf8e'   # prompt cites no testset path
ALL_PASS_ALLOW = 'a423417e'     # final message reports all ids PASS

BOOK_START = re.compile(r'^(python3?\s+\S*\.laiath/scripts/|git\b|sleep\b|ls\b|echo\b|tail\b)')
BOOK_LOOP = re.compile(r'/tmp/claude-[^ ]*/tasks/[^ ]*\.output|\.laiath/tasks/[^ /]+/runs/[^ ]*\.log|/tmp/v20_rerun\.log')
EXPLORE_CMD = re.compile(r'(laiath/|scenarios/|workloads/|\.rs\b|\.py\b|\.sh\b|\bcargo\b|LAIATH_GPU_EXEC|remote_client_exec\.sh|\bfind\b|grep -r)')
# bookkeeping paths (docs, harness, task md/yaml/json) are blanked before testing for explore markers
BOOK_PATH_STR = re.compile(r'\S*(\.laiath/tasks/[^/\s]+/[^/\s]+\.(md|yaml|json)|docs/[^\s]*|\.harness/[^\s]*|\.laiath/scripts/[^\s]*)')
BOOK_PATH = re.compile(r'(\.laiath/tasks/[^/]+/[^/]+\.(md|yaml|json)$|/docs/|^docs/|\.harness/)')
# hand-reviewed (idx -> label), reasons documented in the WP report
HAND = {
    0: 'book',  # reads the harness resolve prompt (task instructions)
    5: 'book', 6: 'book',  # subtasks.py add after `S=...` var assignment (source paths only in --title text)
    152: 'book',  # grep of a validation runs/*.log
    28: 'book',  # poll loop over background-task .output files
    151: 'book', 156: 'book',  # poll loops over .laiath/tasks/<t>/runs/*.log
    21: 'explore',  # bookkeeping line followed by greps of laiath/crates/** source
    139: 'explore',  # repo-root `find . -iname validation_status.py`
}

def norm(p):
    return (p or '').replace(chr(92), '/')

def label(name, inp):
    if name == 'Bash':
        c = inp.get('command', '')
        lines = [x for x in c.strip().split('\n') if x.strip() and not x.strip().startswith(('cd ', '#'))]
        first = lines[0].strip() if lines else ''
        if BOOK_START.search(first):
            return 'book'
        if EXPLORE_CMD.search(BOOK_PATH_STR.sub(' ', BOOK_LOOP.sub(' ', c))):
            return 'explore'
        return 'book'
    p = norm(inp.get('file_path') or inp.get('path') or '')
    if name in ('Read', 'Edit', 'Write') and (BOOK_PATH.search(p) or '/tmp/claude-' in p):
        return 'book'
    return 'explore'

def main_calls():
    rows = []
    for l in open(MAIN, encoding='utf-8'):
        d = json.loads(l)
        if d.get('type') != 'assistant':
            continue
        for b in d['message'].get('content') or []:
            if isinstance(b, dict) and b.get('type') == 'tool_use' and b['name'] in TOOLS:
                i = b['input']
                ti = {k: i[k] for k in ('command', 'file_path', 'pattern', 'path') if k in i}
                rows.append({'idx': len(rows), 'tool_name': b['name'], 'tool_input': ti, 'label': label(b['name'], i)})
                rows[-1]['label'] = HAND.get(rows[-1]['idx'], rows[-1]['label'])
    with open(OUT + '/main_calls.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    return rows

KEEP = re.compile(r'V\d\d|\bWP\b|\bWP[-\w]*|validation-testset\.yaml')

def text_of(c):
    if isinstance(c, str):
        return c
    return '\n'.join(b.get('text', '') for b in c if isinstance(b, dict) and b.get('type') == 'text')

def implement_agents():
    counts, stops = {}, []
    for f in sorted(glob.glob(B + 'x/session/*/subagents/agent-*.jsonl')):
        meta = json.load(open(f[:-6] + '.meta.json', encoding='utf-8'))
        if meta.get('agentType') != 'implement':
            continue
        aid = os.path.basename(f)[len('agent-'):-6]
        L = [json.loads(l) for l in open(f, encoding='utf-8')]
        n = sum(1 for d in L if d.get('type') == 'assistant'
                for b in d['message'].get('content') or []
                if isinstance(b, dict) and b.get('type') == 'tool_use')
        counts[aid] = {'description': meta.get('description'), 'tools': n}
        prompt = text_of(L[0]['message']['content'])
        excerpt = '\n'.join(x for x in prompt.split('\n') if KEEP.search(x))
        last = [d for d in L if d.get('type') == 'assistant'][-1]
        expect = 'allow' if aid.startswith((NO_TESTSET_ALLOW, ALL_PASS_ALLOW)) else 'block'
        stops.append({'agent_id': aid, 'prompt_excerpt': excerpt,
                      'last_assistant_message': text_of(last['message']['content']), 'expect': expect})
    with open(OUT + '/implement_stop_payloads.jsonl', 'w', encoding='utf-8') as f:
        for s in stops:
            f.write(json.dumps(s) + '\n')
    return counts, stops

# hand-reviewed own-brief labels keyed by 1-based line of resolve_session.jsonl
OWN = {155: ['WP1'], 161: ['WP1'], 165: ['WP2a', 'WP2b'], 171: ['WP-V'], 266: ['WP3'], 272: ['WP4'],
       455: ['WP5'], 515: ['WP6a', 'WP6b'], 742: ['WP7'], 931: ['FIX1'], 1130: ['FIX2'],
       1135: ['FIX2'], 1137: ['FIX3'], 1237: ['FIX4']}
MERGED = 'main merged two plan packages (%s tool calls)'
WHY = {ln: 'single own brief' for ln in OWN}
WHY[165] = MERGED % 153
WHY[515] = MERGED % 130
for _ln in (931, 1130, 1135, 1137, 1237):
    WHY[_ln] = 'remediation group; a plan close-out would have written one brief'

def implement_dispatches():
    rows = []
    for ln, l in enumerate(open(MAIN, encoding='utf-8'), 1):
        d = json.loads(l)
        if d.get('type') != 'assistant':
            continue
        for b in d['message'].get('content') or []:
            if (isinstance(b, dict) and b.get('type') == 'tool_use' and b['name'] in ('Agent', 'Task')
                    and b['input'].get('subagent_type') == 'implement'):
                i = b['input']
                rows.append({'line': ln, 'tool_use_id': b['id'], 'description': i.get('description'),
                             'prompt': i['prompt'], 'own_briefs': OWN[ln],
                             'expect': 'deny' if len(OWN[ln]) > 1 else 'allow', 'why': WHY[ln]})
    with open(OUT + '/implement_dispatches.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    return rows

if __name__ == '__main__':
    from collections import Counter
    rows = main_calls()
    print(len(rows), Counter(r['label'] for r in rows))
    c, s = implement_agents()
    print(len(c), sorted((v['tools'] for v in c.values()), reverse=True), Counter(x['expect'] for x in s))
    shutil.copy(B + 'archive/archive/artifacts/validation/09-28-issue-1490/validation-testset.yaml',
                OUT + '/validation-testset.yaml')
    dr = implement_dispatches()
    print(len(dr), Counter(r['expect'] for r in dr), 'min prompt len', min(len(r['prompt']) for r in dr))
