# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Skills used in the run (plan K4/K5, part L K8): which skill each agent type reached, how (invoked / consulted /
developed) and how often.

A skill is a slash command (`.claude/commands/laiath/<n>.md`, named `laiath:<n>`) or a skill under `skills/`
(the dir of the nearest SKILL.md ancestor, else a flat `.md` file). Each answered call is classified per skill by
`classify_call` (strongest wins: developed > invoked > consulted, else the call is not counted): the `Skill` tool and a
skill script run as a command are `invoked`, a read of a skill doc is `consulted`, an Edit/Write of a skill file or a
command naming its `tests/` dir is `developed`; Grep/Glob and shell greps/listings are no usage. Calls that never ran or
got no result do not count. Units are `(aid, key, obj, t_min)` (collect.skill_units): a call counts only inside the unit's
window. Pure apart from the Resolver's stat/listdir calls; the Resolver is cached per repo.
"""
import functools
import glob
import os
import re
from pathlib import Path

FIGURES = ('invoked', 'consulted', 'developed')
_EDIT_TOOLS = ('Edit', 'Write', 'MultiEdit', 'NotebookEdit')
_TOOLS = frozenset(('Skill', 'Read', 'Bash') + _EDIT_TOOLS)
_RANK = {'consulted': 1, 'invoked': 2, 'developed': 3}
_SCRIPT_SUFFIX = ('.py', '.sh', '.ps1', '.bat', '.cmd', '.js')
_INTERPRETERS = frozenset(('python', 'python3', 'py', 'bash', 'sh', 'pwsh', 'powershell', 'node'))
_PYVER = re.compile(r'^python\d+(\.\d+)*$')
_READERS = frozenset(('cat', 'head', 'tail', 'sed', 'less', 'more', 'type', 'bat', 'get-content'))
_NOCOUNT = frozenset(('grep', 'egrep', 'fgrep', 'rg', 'find', 'ls', 'wc', 'git', 'diff', 'cp'))
_SEG_SPLIT = re.compile(r'\|\||&&|[;|\n]|(?<![<>&])&(?![>&])')
_ENV_ASSIGN = re.compile(r'^[A-Za-z_]\w*=')
_SUBSHELL = re.compile(r'^(\$\(|[({`])+')
_REF_WHAT = 160
_CMD_DIR = ('.claude', 'commands', 'laiath')
_CMD_DIRS = (_CMD_DIR,)
_CMD_NS = 'laiath'
_DEFS = ('.harness', 'skills', 'definitions')
_WILD = re.compile(r'[*?\[{]')
_DRIVE = re.compile(r'^[A-Za-z]:')
_LINENO = re.compile(r':\d+')
_HEREDOC = re.compile(r'(?<!<)<<(?!<)-?\s*[\'"]?([A-Za-z_]\w*)[\'"]?')
_TOKEN_SPLIT = re.compile(r'[\s;&|()<>"\'`=,{}\[\]]+')
_NAME_OK = re.compile(r'^[\w.-]+$')
_MISS = object()


def _posix(p):
    return p.replace('\\', '/')


def _normalise_cmd(name):
    """`laiath:<n>` for a command name `laiath:<n>`, else None."""
    ns, sep, bare = (name or '').partition(':')
    if sep and ns == _CMD_NS and bare:
        return _CMD_NS + ':' + bare
    return None


def _never_ran(agent, tid, res):
    import flow_state  # lazy: flow_state imports collect, collect imports this module lazily
    return flow_state._never_ran(agent, tid, res)


def _strip_heredocs(cmd):
    """Drop `<<EOF` / `<<'EOF'` / `<<-EOF` bodies (up to their terminator line) before tokenising."""
    out, pending = [], []
    for line in (cmd or '').split('\n'):
        if pending:
            if line.strip() == pending[0]:
                pending.pop(0)
            continue
        out.append(line)
        pending.extend(_HEREDOC.findall(line))
    return '\n'.join(out)


def _prefix(p):
    """Wildcard-free leading directory of a glob pattern ('' when it starts with a wildcard)."""
    p = _posix(p)
    m = _WILD.search(p)
    if not m:
        return p
    head = p[:m.start()]
    return head.rsplit('/', 1)[0] if '/' in head else ''


def _line_path(s):
    """Path part of a Grep/Glob result line or Bash token: drive stripped, cut at the first `:<digits>`."""
    s = (s or '').strip()
    if _DRIVE.match(s):
        s = s[2:]
    s = _LINENO.split(s, 1)[0]
    return _posix(s).strip().rstrip('.,;:')


def _is_absolute(p):
    return p.startswith(('/', '~', '$')) or bool(_DRIVE.match(p))


def _cut_absolute(p):
    """Cut an absolute path at its FIRST `.claude/commands/<laiath|legacy>/`, `.harness/skills/definitions/` or qualifying
    `skills/` segment (`skills/` right after `.claude` / `.harness` does not qualify); None when there is none."""
    s = '/' + p.lstrip('/')
    best = None
    for marker in ['/' + '/'.join(d) + '/' for d in _CMD_DIRS] + ['/.harness/skills/definitions/']:
        i = s.find(marker)
        if i >= 0 and (best is None or i < best):
            best = i
    j = s.find('/skills/')
    while j >= 0:
        if not s[:j].endswith(('/.claude', '/.harness')):
            if best is None or j < best:
                best = j
            break
        j = s.find('/skills/', j + 1)
    return None if best is None else s[best + 1:]


def _unquote(v):
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
        v = v[1:-1]
    return v.strip()


def _what(tool, inp):
    """Display text of one call for a ref: the skill name, the path, or the command (whitespace collapsed), cut to 160."""
    if tool == 'Skill':
        txt = inp.get('skill')
    elif tool == 'Bash':
        txt = ' '.join(str(inp.get('command') or '').split())
    else:
        txt = inp.get('file_path') or inp.get('notebook_path')
    return str(txt or '')[:_REF_WHAT]


def _is_script(path):
    return _line_path(path).lower().endswith(_SCRIPT_SUFFIX)


def _under_tests(path, key):
    """True when `path` lies in a `tests` dir below the skill dir `key` (a `cd` into the dir itself counts)."""
    p = _posix(path).lower()
    i = p.find(key.lower())
    return i >= 0 and 'tests' in p[i + len(key):].split('/')


def _prog_name(word):
    w = _posix(word.strip('"\'')).rsplit('/', 1)[-1].lower()
    return w[:-4] if w.endswith('.exe') else w


@functools.lru_cache(maxsize=512)
def _bash_segments(cmd):
    """[(words, sub, prog_i, pos)] per pipeline segment of a command: `words` = whitespace words, `sub[i]` = the path
    tokens inside word i, `prog_i` = index of the program word (after env assignments), `pos` = index of the script
    word an interpreter runs (first non-flag word after it), else None."""
    out = []
    for seg in _SEG_SPLIT.split(_strip_heredocs(cmd or '')):
        words = [w for w in seg.split() if w]
        if not words:
            continue
        words[0] = _SUBSHELL.sub('', words[0]) or words[0]
        i = 0
        while i < len(words) - 1 and _ENV_ASSIGN.match(words[i]):
            i += 1
        sub = [frozenset(x for x in (_line_path(_prefix(t)) for t in _TOKEN_SPLIT.split(w)) if '/' in x) for w in words]
        prog = _prog_name(words[i])
        pos = None
        if prog in _INTERPRETERS or _PYVER.match(prog):
            pos = next((j for j in range(i + 1, len(words)) if not words[j].startswith('-')), None)
        out.append((tuple(words), tuple(sub), i, pos))
    return tuple(out)


def _classify_bash(cmd, path, key):
    target = _line_path(_prefix(path))
    best = None
    for words, sub, i, pos in _bash_segments(cmd or ''):
        if not any(target in x for x in sub):
            continue
        prog = _prog_name(words[i])
        if prog in _NOCOUNT:
            continue
        if _under_tests(target, key):
            fig = 'developed'
        elif _is_script(target):
            at = pos if pos is not None else i
            fig = 'invoked' if target in sub[at] else None
        elif prog in _READERS:
            fig = 'consulted'
        else:
            fig = None
        if fig and _RANK[fig] > _RANK.get(best, 0):
            best = fig
    return best


def classify_call(tool, inp, skill_path, repo):
    """K8 figure of one call on one skill path: 'invoked' | 'consulted' | 'developed' | None (not counted).
    `skill_path` is the path as the call names it (ignored for the `Skill` tool); `repo` locates the skill dirs."""
    if tool == 'Skill':
        return 'invoked'
    if tool not in _TOOLS or not skill_path or not isinstance(skill_path, str):
        return None
    key = resolver(Path(repo)).resolve_path(skill_path)
    if key is None:
        return None
    if tool in _EDIT_TOOLS:
        return 'developed'
    if tool == 'Read':
        return None if _is_script(skill_path) or _under_tests(skill_path, key) else 'consulted'
    return _classify_bash((inp if isinstance(inp, dict) else {}).get('command'), skill_path, key)


class Resolver:
    """Maps a path / skill name to a skill key. Directory facts are memoised; no walk of `skills/`."""

    def __init__(self, repo):
        self.repo = Path(repo)
        self._roots = {_posix(str(self.repo)).rstrip('/').lower()}
        try:
            self._roots.add(_posix(str(self.repo.resolve())).rstrip('/').lower())
        except OSError:
            pass
        self._pc = {}        # raw path -> key | None
        self._dirs = {}      # repo-relative dir -> bool (holds a SKILL.md, any case)
        self._yaml = {}      # repo-relative yaml -> (name, source) | None
        self._reg = None     # registry name -> source skill key
        self._names = {}     # Skill tool name -> key | None
        self.memo = {}       # unit key -> (base agent, len(tu), len(results), [(t, skill, figure, tool, what)])
        self.signature = _signature(self.repo)

    # -- paths ------------------------------------------------------------------------------------------------------
    def resolve_path(self, path):
        if not path or not isinstance(path, str):
            return None
        hit = self._pc.get(path, _MISS)
        if hit is _MISS:
            hit = self._pc[path] = self._resolve(path)
        return hit

    def _resolve(self, path):
        p = _posix(path).strip()
        low = p.lower()
        for root in self._roots:
            if low.startswith(root + '/'):
                p = p[len(root) + 1:]
                break
        if _is_absolute(p):
            p = _cut_absolute(p)
            if p is None:
                return None
        parts = [x for x in p.split('/') if x and x != '.']
        if not parts or '..' in parts:
            return None
        return self._classify(parts, 0)

    def _classify(self, parts, depth):
        if parts[:3] in [list(d) for d in _CMD_DIRS]:
            if len(parts) == 4 and parts[3].endswith('.md') and len(parts[3]) > 3:
                return _CMD_NS + ':' + parts[3][:-3]
            return None
        if parts[:3] == list(_DEFS):
            if len(parts) < 5 or depth or not parts[-1].endswith(('.yaml', '.yml')):
                return None
            parsed = self._parse_yaml('/'.join(parts))
            if not parsed or not parsed[1]:
                return None
            src = [x for x in _posix(parsed[1]).split('/') if x and x != '.']
            return self._classify(src, depth + 1) if src and '..' not in src else None
        if parts[0] != 'skills' or len(parts) < 2:
            return None
        for k in range(len(parts), 1, -1):
            if self._has_skill_md('/'.join(parts[:k])):
                return '/'.join(parts[:k])
        if len(parts) >= 3 and parts[-1].lower().endswith('.md') and parts[-1].lower() != 'readme.md':
            return '/'.join(parts)
        return None

    def _has_skill_md(self, rel):
        v = self._dirs.get(rel)
        if v is None:
            try:
                v = any(n.lower() == 'skill.md' for n in os.listdir(self.repo / rel))
            except OSError:
                v = False
            self._dirs[rel] = v
        return v

    def _parse_yaml(self, rel):
        if rel not in self._yaml:
            val = None
            try:
                with open(self.repo / rel, encoding='utf-8', errors='replace') as f:
                    text = f.read()
                nm = re.search(r'^name:[ \t]*(.+?)[ \t]*$', text, re.M)
                sr = re.search(r'^source:[ \t]*(.+?)[ \t]*$', text, re.M)
                val = (_unquote(nm.group(1)) if nm else '', _unquote(sr.group(1)) if sr else '')
            except OSError:
                pass
            self._yaml[rel] = val
        return self._yaml[rel]

    # -- skill names (Skill tool) ----------------------------------------------------------------------------------
    def resolve_skill(self, name):
        if not name or not isinstance(name, str):
            return None
        name = name.strip()
        hit = self._names.get(name, _MISS)
        if hit is _MISS:
            hit = self._names[name] = self._resolve_name(name)
        return hit

    def _resolve_name(self, name):
        bare = name
        if ':' in name:
            ns, bare = name.split(':', 1)
            if _normalise_cmd(ns + ':' + bare) is None:
                return None
        if not _NAME_OK.match(bare):
            return None
        if any(os.path.isfile(self.repo.joinpath(*d) / (bare + '.md')) for d in _CMD_DIRS):
            return _CMD_NS + ':' + bare
        if ':' in name:
            return None
        src = self._registry().get(bare)
        if src:
            key = self.resolve_path(src)
            if key:
                return key
        for pat in ('skills/*/%s', 'skills/*/*/%s'):
            for hit in sorted(glob.glob(str(self.repo / (pat % bare)))):
                if os.path.isdir(hit):
                    rel = _posix(os.path.relpath(hit, self.repo))
                    key = self.resolve_path(rel)
                    if key:
                        return key
        return None

    def _registry(self):
        if self._reg is None:
            reg = {}
            base = self.repo.joinpath(*_DEFS)
            try:
                cats = sorted(os.listdir(base))
            except OSError:
                cats = []
            for cat in cats:
                try:
                    files = sorted(os.listdir(base / cat))
                except OSError:
                    continue
                for fn in files:
                    if fn.endswith(('.yaml', '.yml')):
                        parsed = self._parse_yaml('/'.join(_DEFS + (cat, fn)))
                        if parsed and parsed[0] and parsed[1]:
                            reg.setdefault(parsed[0], parsed[1])
            self._reg = reg
        return self._reg

    # -- per-unit counting ----------------------------------------------------------------------------------------
    def agent_calls(self, key, a):
        """[(t, skill, figure, tool, what)], one item per counted (call, skill) of one unit (K8); `t` is the call's
        tool_use time or None (no `seq`, or `seq` not aligned 1:1 with `tu`). A call that errored counts only for Bash
        (a script that exits non-zero still ran); a never-ran call (`flow_state._never_ran`) or one with no result is
        dropped. Memoised on (unit key, base agent, len(tu), len(results))."""
        n_tu, n_res = len(a.tu), len(a.results)
        base = getattr(a, 'base', a)
        m = self.memo.get(key)
        if m is not None and m[0] is base and m[1] == n_tu and m[2] == n_res:
            return m[3]
        seq = getattr(a, 'seq', None)
        aligned = isinstance(seq, list) and len(seq) == n_tu
        calls = []
        for k, (tid, (name, inp)) in enumerate(list(a.tu.items())):
            if name not in _TOOLS:
                continue
            res = a.results.get(tid)
            if not res or _never_ran(a, tid, res) or (res[0] and name != 'Bash'):
                continue
            t = seq[k][0] if aligned else None
            inp = inp if isinstance(inp, dict) else {}
            for skill, fig in sorted(self._call_skills(name, inp).items()):
                calls.append((t, skill, fig, name, _what(name, inp)))
        self.memo[key] = (base, n_tu, n_res, calls)
        return calls

    def _call_skills(self, name, inp):
        """{skill key: figure} one call reached (strongest figure per skill; a call with no figure is absent)."""
        out = {}
        if name == 'Skill':
            key = self.resolve_skill(inp.get('skill'))
            return {key: 'invoked'} if key else out
        paths = []
        if name in _EDIT_TOOLS:
            paths.append(inp.get('file_path') or inp.get('notebook_path'))
        elif name == 'Read':
            paths.append(inp.get('file_path'))
        elif name == 'Bash':
            for tok in _TOKEN_SPLIT.split(_strip_heredocs(inp.get('command') or '')):
                tok = _line_path(_prefix(tok))
                if '/' in tok:
                    paths.append(tok)
        for p in paths:
            if not isinstance(p, str):
                continue
            key = self.resolve_path(p)
            if not key:
                continue
            fig = classify_call(name, inp, p, self.repo)
            if fig and _RANK[fig] > _RANK.get(out.get(key), 0):
                out[key] = fig
        return out


def _signature(repo):
    """mtime signature of the dirs a Resolver's answers depend on (one-level listings, no recursion)."""
    sig = []
    watched = [repo.joinpath(*d) for d in _CMD_DIRS] + [repo / 'skills', repo.joinpath(*_DEFS)]
    for top in (repo / 'skills', repo.joinpath(*_DEFS)):
        try:
            watched += [top / n for n in sorted(os.listdir(top)) if (top / n).is_dir()]
        except OSError:
            pass
    for d in watched:
        try:
            sig.append((str(d), os.stat(d).st_mtime_ns))
        except OSError:
            sig.append((str(d), None))
    return tuple(sig)


_RESOLVERS = {}


def resolver(repo):
    """Module-level cache: one Resolver per repo, rebuilt only when the mtime signature changes (K5)."""
    key = str(repo)
    sig = _signature(Path(repo))
    r = _RESOLVERS.get(key)
    if r is None or r.signature != sig:
        r = _RESOLVERS[key] = Resolver(repo)
        r.signature = sig
    return r


def _unit_list(units):
    """Unit list `[(aid, key, obj, t_min)]`, or a `{aid: agent}` dict (= whole units, no window)."""
    if isinstance(units, dict):
        return [(aid, aid, a, None) for aid, a in units.items()]
    return list(units or ())


def _seg(key):
    tail = key.partition('#')[2]
    return int(tail) if tail.isdigit() else None


def _iter(units, repo):
    """(aid, key, obj, t, skill, figure, tool, what) of every counted call, calls outside a unit's window dropped."""
    r = resolver(Path(repo))
    for aid, key, a, t_min in _unit_list(units):
        for t, skill, fig, tool, what in r.agent_calls(key, a):
            if t_min is not None and (t is None or t < t_min):
                continue
            yield aid, key, a, t, skill, fig, tool, what


def _add(total, skill, typ, fig):
    by = total.setdefault(skill, {}).setdefault(typ or '?', dict.fromkeys(FIGURES, 0))
    by[fig] += 1


def _rows(total, refs=None):
    """`{skill: {type: {figure: n}}}` -> rows `[{skill, calls, invoked, consulted, developed, agents, refs?}]`; `calls` is
    the default figure (== invoked); rows by (-invoked, -consulted, skill), agents by (-invoked, -consulted, -developed,
    type). `refs` = `{skill: {figure: [ref]}}` adds the `refs` key."""
    rows = []
    for skill, by_type in total.items():
        ags = [dict(type=t, **{f: m[f] for f in FIGURES}) for t, m in by_type.items()]
        ags.sort(key=lambda x: (-x['invoked'], -x['consulted'], -x['developed'], x['type']))
        row = {'skill': skill}
        row.update({f: sum(x[f] for x in ags) for f in FIGURES})
        row['calls'] = row['invoked']
        row['agents'] = ags
        if refs is not None:
            row['refs'] = {f: refs.get(skill, {}).get(f, []) for f in FIGURES}
        rows.append(row)
    rows.sort(key=lambda x: (-x['invoked'], -x['consulted'], x['skill']))
    return rows


def section(units, repo):
    """K8 rows `[{skill, calls, invoked, consulted, developed, agents, refs}]`; a ref = `{aid, seg, type, tool, what, t}`,
    one per counted call, so `len(refs[f]) == row[f]`."""
    total, refs = {}, {}
    for aid, key, a, t, skill, fig, tool, what in _iter(units, repo):
        _add(total, skill, a.type, fig)
        refs.setdefault(skill, {}).setdefault(fig, []).append(
            {'aid': aid, 'seg': _seg(key), 'type': a.type or '?', 'tool': tool, 'what': what, 't': t})
    return _rows(total, refs)


def _stage_of(acts, aid, t):
    """K8: the node whose act holds the call; None -> the no-stage entry. A subagent call goes to its own act whose window
    `act.t <= t <= act.t_end` holds it (latest `act.t` wins); a MAIN call to the latest MAIN act with `act.t <= t`
    (main acts are points). Ties on `act.t` go to the earlier node in `acts` order."""
    if t is None:
        return None
    main = aid == 'MAIN'
    best, best_t = None, None
    for node, al in acts.items():
        for x in al or ():
            at = x.get('t')
            if x.get('aid') != aid or at is None or at > t:
                continue
            if not main:
                end = x.get('t_end')
                if t > (at if end is None else end):
                    continue
            if best_t is None or at > best_t:
                best, best_t = node, at
    return best


def by_stage(units, repo, acts, nodes):
    """Entries `[{node, label, calls, invoked, consulted, developed, skills: [section rows without refs]}]` (`calls` ==
    `invoked`, the row convention) in `nodes` order
    (`[(id, label)]`, nodes not listed follow in `acts` order), the no-stage entry (`node` None) last, only entries with a
    counted call. Every call counted by `section()` lands in exactly one entry (same `_iter` source, K8)."""
    per = {}
    for aid, _key, a, t, skill, fig, _tool, _w in _iter(units, repo):
        _add(per.setdefault(_stage_of(acts, aid, t), {}), skill, a.type, fig)
    order = [n for n, _l in nodes]
    order += [n for n in acts if n not in order]
    labels = dict(nodes)
    out = []
    for node in order + [None]:
        rows = _rows(per.get(node, {}))
        if rows:
            e = {'node': node, 'label': labels.get(node, node) if node is not None else 'No stage'}
            e.update({f: sum(x[f] for x in rows) for f in FIGURES})
            e['calls'] = e['invoked']
            e['skills'] = rows
            out.append(e)
    return out
