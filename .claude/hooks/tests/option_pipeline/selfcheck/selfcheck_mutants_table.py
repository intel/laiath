# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The single-point mutants of the self-check mutation run (item (b)): one table, data only.

Each row: (id, rules, target, old, new, note[, nth]). `target` is one of lib, auq, stop, conduct. `old` must occur in the
target file exactly once (or `nth` selects the 1-based occurrence); `new` replaces it. `rules` names the design rules
(sections 5 to 7: K-ids, S-stages, R-rows, constants) the mutant violates. Rows marked EQUIV in the note are expected to
be equivalent mutants (the reason is recorded in the mutation report). Stdlib only.
"""
from __future__ import annotations

M = []


def m(mid, rules, target, old, new, note="", nth=1):
    M.append((mid, tuple(rules.split()), target, old, new, note, nth))


# ---- constants and caps (design section 6) -------------------------------------------------------------
m("C01", "R6 LINEAGE_CAP", "lib", "LINEAGE_CAP = 3", "LINEAGE_CAP = 4", "lineage cap off by one up")
m("C02", "R6 LINEAGE_CAP", "lib", "LINEAGE_CAP = 3", "LINEAGE_CAP = 2", "lineage cap off by one down")
m("C03", "R7 SESSION_CAP", "lib", "SESSION_CAP = 5", "SESSION_CAP = 6", "AUQ session cap up")
m("C04", "R7 SESSION_CAP", "lib", "SESSION_CAP = 5", "SESSION_CAP = 4", "AUQ session cap down")
m("C05", "R5 PIPELINE_REL_LINEAGE", "lib", "PIPELINE_REL_LINEAGE = 3", "PIPELINE_REL_LINEAGE = 4", "R5 lineage cap up")
m("C06", "R5 PIPELINE_REL_LINEAGE", "lib", "PIPELINE_REL_LINEAGE = 3", "PIPELINE_REL_LINEAGE = 2", "R5 lineage cap down")
m("C07", "R5 PIPELINE_REL_SESSION", "lib", "PIPELINE_REL_SESSION = 5", "PIPELINE_REL_SESSION = 6", "R5 session cap up")
m("C08", "R5 PIPELINE_REL_SESSION", "lib", "PIPELINE_REL_SESSION = 5", "PIPELINE_REL_SESSION = 4", "R5 session cap down")
m("C09", "S3 STOP_KEY_CAP K31", "lib", "STOP_KEY_CAP = 1", "STOP_KEY_CAP = 2", "once-per-key becomes twice")
m("C10", "S3 STOP_SESSION_CAP", "lib", "STOP_SESSION_CAP = 3", "STOP_SESSION_CAP = 4", "Stop session cap up")
m("C11", "S3 STOP_SESSION_CAP", "lib", "STOP_SESSION_CAP = 3", "STOP_SESSION_CAP = 2", "Stop session cap down")
m("C12", "S3b TOOL_MIN", "lib", "TOOL_MIN = 5", "TOOL_MIN = 6", "S3b tool minimum up")
m("C13", "S3b TOOL_MIN", "lib", "TOOL_MIN = 5", "TOOL_MIN = 4", "S3b tool minimum down")
m("C14", "S3b SUBRET_MIN", "lib", "SUBRET_MIN = 2", "SUBRET_MIN = 3", "S3b subagent-return minimum up")
m("C15", "S3b SUBRET_MIN", "lib", "SUBRET_MIN = 2", "SUBRET_MIN = 1", "S3b subagent-return minimum down")
m("C16", "S3b PROSE_MIN", "lib", "PROSE_MIN = 2", "PROSE_MIN = 3", "S3b prose minimum up")
m("C17", "S3b PROSE_MIN", "lib", "PROSE_MIN = 2", "PROSE_MIN = 1", "S3b prose minimum down")
m("C18", "S3b K31 SUBRET_MIN_DECISION", "lib", "SUBRET_MIN_DECISION = 1", "SUBRET_MIN_DECISION = 2", "decision-word return minimum up")
m("C19", "K12 DECISIONS_MAX", "lib", "DECISIONS_MAX = 200", "DECISIONS_MAX = 201", "decisions map cap up")
m("C20", "K12 DECISIONS_MAX", "lib", "DECISIONS_MAX = 200", "DECISIONS_MAX = 199", "decisions map cap down")
m("C21", "7.3 LOCK_TIMEOUT_MS", "lib", "LOCK_TIMEOUT_MS = 200", "LOCK_TIMEOUT_MS = 0",
  "EQUIV unless the lock is contended for less than the poll interval (a free lock is taken at once)")
m("C22", "7.5 TAIL_BYTES", "lib", "TAIL_BYTES = 524288", "TAIL_BYTES = 1024", "transcript tail far too small")
m("C23", "7.7 OPTION_PIPELINE_ENABLED", "lib", "OPTION_PIPELINE_ENABLED = True", "OPTION_PIPELINE_ENABLED = False", "kill switch on")
m("C24", "K34 BASH_WRITES_ENABLED", "lib", "BASH_WRITES_ENABLED = True", "BASH_WRITES_ENABLED = False", "shell writes ignored")
m("C25", "K32 DECISIONS_MAX", "lib", "len(d) <= DECISIONS_MAX * 5", "len(d) <= DECISIONS_MAX", "state validation bound on the map")
m("C26", "7.2 STATE_MAX_BYTES", "lib", "os.path.getsize(path) > STATE_MAX_BYTES", "os.path.getsize(path) > STATE_MAX_BYTES * 1000",
  "oversized state accepted")
m("C27", "K34 BASH_CMDS_MAX", "lib", "if n > BASH_CMDS_MAX:", "if n > 3:", "shell commands parsed per window")
m("C28", "K34 BASH_CMD_CHARS", "lib", "bash_writes(cmd[:BASH_CMD_CHARS], cwd or base or \"\")", "bash_writes(cmd[:12], cwd or base or \"\")",
  "command text parsed only up to 12 characters")

# ---- question classification (5.2) -------------------------------------------------------------------------
m("Q01", "5.2 class-C", "lib", 'YES_RE = re.compile(r"^(?:yes|approve|confirm|ok)\\b", re.I)',
  'YES_RE = re.compile(r"^(?:yes|approve|ok)\\b", re.I)', "consent word confirm dropped")
m("Q02", "5.2 class-C", "lib", 'NO_RE = re.compile(r"^(?:no|stop|hold|cancel|reject)\\b", re.I)',
  'NO_RE = re.compile(r"^(?:no|stop|cancel|reject)\\b", re.I)', "refusal word hold dropped")
m("Q03", "5.2 class-C", "lib", 'YES_RE = re.compile(r"^(?:yes|approve|confirm|ok)\\b", re.I)',
  'YES_RE = re.compile(r"^(?:yes|approve|confirm|ok)", re.I)', "consent word boundary removed (A09 area)")
m("Q04", "5.2 class-C", "lib", "if len(labels) == 2 and YES_RE.match(labels[0]) and NO_RE.match(labels[1]):",
  "if len(labels) >= 2 and YES_RE.match(labels[0]) and NO_RE.match(labels[1]):", "C needs exactly two options")
m("Q05", "5.2 class-C", "lib", "if len(labels) == 2 and YES_RE.match(labels[0]) and NO_RE.match(labels[1]):",
  "if len(labels) == 2 and YES_RE.match(labels[1]) and NO_RE.match(labels[0]):", "yes/no order swapped")
m("Q06", "5.2 class-C", "lib", "if len(labels) == 2 and YES_RE.match(labels[0]) and NO_RE.match(labels[1]):",
  "if len(labels) == 2 and (YES_RE.match(labels[0]) or NO_RE.match(labels[1])):", "yes AND no weakened to OR")
m("Q07", "5.2 class-U", "lib", "(CRED_RE.search(text) and labels", "(labels", "credential word no longer required")
m("Q08", "5.2 class-U", "lib", "and all(FREE_START_RE.match(x) or FREE_ONLY_RE.match(x) for x in labels)",
  "and any(FREE_START_RE.match(x) or FREE_ONLY_RE.match(x) for x in labels)", "all options free-entry weakened to any")
m("Q09", "5.2 class-U", "lib", "and any(FREE_START_RE.match(x) for x in labels)):", "):", "an entry option is not required")
m("Q10", "5.2 class-U", "lib", "|passphrases?|api[ -]?keys?|private keys?|credentials?|secrets?)", "|api[ -]?keys?|private keys?|credentials?|secrets?)",
  "credential word passphrase dropped")
m("Q11", "5.2 class-order", "lib", 'for c in ("D", "C", "U"):', 'for c in ("C", "D", "U"):', "strictest class order: C before D")
m("Q12", "5.2 class-order", "lib", 'for c in ("D", "C", "U"):', 'for c in ("U", "C", "D"):', "strictest class order reversed")
m("Q13", "5.2 class-default", "lib", '            return c\n    return "D"', '            return c\n    return "C"', "empty question list is class D")
m("Q14", "5.2 class-order", "lib", 'if c in classes:', 'if c in classes[:1]:', "only the first question decides")
m("Q15", "5.2 tier-hint", "lib", 'return ("T2" if found else "T1"), found', 'return ("T1"), found', "hint never T2")
m("Q16", "5.2 tier-hint", "lib", 'return ("T2" if found else "T1"), found', 'return ("T2"), found', "hint always T2")
m("Q17", "5.2 tier-hint", "lib", 'r"\\b(?:push(?:es|ed|ing)?|force[- ]push\\w*|delet(?:e', 'r"\\b(?:force[- ]push\\w*|delet(?:e', "R2 term push dropped")
m("Q18", "5.2 tier-hint", "lib", 'B3_RE = re.compile(r"settings\\.json|\\bproduction\\b", re.I)', 'B3_RE = re.compile(r"settings\\.json", re.I)',
  "B3 term production dropped")
m("Q19", "5.2 tier-hint", "lib", "texts.extend(str(o.get(\"label\", \"\")) for o in q.get(\"options\", []) if isinstance(o, dict))",
  "pass", "option labels not scanned")
m("Q20", "5.2 tier-hint", "lib", 'texts.append(str(q.get("header", "") or ""))', "pass", "header not scanned")
m("Q21", "3 tier-floor", "lib", 'if reversibility == "R2" or blast == "B3":', 'if reversibility == "R2" and blast == "B3":', "T2 floor needs both")
m("Q22", "3 tier-floor", "lib", 'if reversibility == "R0" and blast == "B1":', 'if reversibility == "R0" or blast == "B1":', "T0 floor weakened")
m("Q23", "5.2 class-U", "lib", 'FREE_ONLY_RE = re.compile(r"^(?:skip|other|none|cancel)\\b", re.I)',
  'FREE_ONLY_RE = re.compile(r"^(?:other|none|cancel)\\b", re.I)', "free-only word skip dropped")

# ---- AskUserQuestion release order R3 to R8 (6) -------------------------------------------------------------------
# OP-1b: A01 to A05 (R3 consent shape release, R4 headless U shape release and their contexts) are removed: design 17 deletes
# the shape releases (an out-of-scope question has no shape release), so no line of the library carries those rules any more.
# A07 to A12 (R5 pipeline-record release) are removed: R5 is deleted from auq_decide.
# OP-1b: A13 to A17 (R6 lineage cap release, R7 session cap release) are removed: design 17 deletes the cap releases, so a
# question without a valid record is denied every time and no line of the library carries the R6 or R7 rows.
m("A18", "R8 deny", "lib", '    s["blocks"] = min(s["blocks"] + 1, 1000)                            # R8 (counter bounded by validate_state)\n', "    pass\n", "R8 session counter not incremented")
m("A19", "R8 deny", "lib", '        lb[lineage] = min(prev + 1, 1000)\n        n = lb[lineage]', '        n = prev + 1', "R8 lineage counter not kept")
m("A20", "R8 deny", "lib", "    else:\n        n = s[\"blocks\"]\n    return", "    else:\n        n = 1\n    return", "lineage-less block_n is constant (A01 area)")
m("A21", "R8 deny", "lib", '"rule": "R8", "block_n": n, "context": None, "write": True}', '"rule": "R8", "block_n": n, "context": None, "write": False}',
  "R8 counters not persisted")
m("A22", "R8 deny", "lib", '    return {"action": "deny", "released_by": "none", "rule": "R8"', '    return {"action": "allow", "released_by": "none", "rule": "R8"',
  "R8 allows instead of denying")
# OP-1b: A23 (R6 and R7 order) is removed with the two cap rows it swapped.

# ---- AUQ hook (6, 7.6, 7.7, 9) ---------------------------------------------------------------------------------------------
m("H01", "R2 kill-switch", "auq", "        if not L.OPTION_PIPELINE_ENABLED:\n            sys.exit(0)\n", "", "AUQ hook ignores the kill switch", )
m("H02", "R1 bypass", "auq", '        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":\n            if sid:\n                event("allow", "bypass", outcome="bypass")\n            sys.exit(0)\n',
  "", "AUQ hook ignores the bypass")
m("H03", "R1 bypass", "auq", 'if sid:\n                event("allow", "bypass", outcome="bypass")', 'if False:\n                event("allow", "bypass", outcome="bypass")',
  "AUQ bypass writes no event")
m("H04", "R2b sid", "auq", "        if sid is None:\n            sys.exit(0)  # R2b: nothing written, no state key exists\n", "", "AUQ hook proceeds without a usable session id")
m("H05", "5 H-equivalence", "auq", "h = headless_env or subagent ", "h = headless_env ", "a subagent payload is not headless-equivalent")
m("H06", "5 H-equivalence", "auq", "h = headless_env or subagent ", "h = headless_env and subagent ", "headless AND subagent")
m("H07", "7.4 state write", "auq", '                L.write_state(root, key_sid, state)                     # durable before anything is printed\n',
  '                pass\n', "AUQ state never persisted")
m("H08", "6 deny", "auq", '"permissionDecision": "deny",\n                                                     "permissionDecisionReason": reason}', '"permissionDecision": "ask",\n                                                     "permissionDecisionReason": reason}', "deny output changed to ask")
m("H09", "R8 deny-event", "auq", 'event("deny", "none", block_n=res["block_n"], **dict(common, outcome="scope-deny:" + gate["why"]))',
  'event("deny", "none", **dict(common, outcome="scope-deny:" + gate["why"]))', "headless deny event without block_n")
m("H22", "R8 deny-event", "auq", '(gate["per_question"][i] or gate["why"]), block_n=max(1, n))',
  '(gate["per_question"][i] or gate["why"]))', "interactive deny event without block_n")
m("H23", "R1-rework-13 per-question events", "auq", "            for i, q in enumerate(qdicts):\n", "            for i, q in enumerate(qdicts[:1]):\n",
  "one AUQ event per call instead of one per question")
# OP-1b: H10 (cap-release context) is removed: there is no cap release any more.
m("H11", "R5 pipeline-event", "auq", 'event("allow", "pipeline", key=record_id, **common)', 'event("allow", "pipeline", **common)', "pipeline event without key")
m("H12", "7.2 invalid-state", "auq", 'if st == "invalid":\n                    event("allow", "error", outcome="error:state-invalid")\n                    record_hook_error(NAME, ValueError("state file invalid, not overwritten"), payload, "note")\n                    sys.exit(0)',
  'if False:\n                    event("allow", "error", outcome="error:state-invalid")\n                    sys.exit(0)', "AUQ: invalid state not detected under the lock")
# H13 (invalid state re-checked under the lock) is removed: the hook reads the state once, under the lock, so there is no second read to re-check.
m("H14", "7.3 lock", "auq", 'except L.LockError:\n            event("allow", "error", outcome="lock-failed")\n            sys.exit(0)', 'except L.LockError:\n            event("allow", "error", outcome="lock-failed")\n            res = None',
  "AUQ lock failure falls through")
m("H15", "10 fail-open", "auq", '        hook_error(NAME, e, payload, "open")\n\n\nif __name__', '        hook_error(NAME, e, payload, "closed")\n\n\nif __name__', "catch-all fails closed")
m("H16", "10 fail-open", "auq", '        except Exception as e:\n            hook_error(NAME, e, None, "open")', '        except Exception as e:\n            raise',
  "stdin parse error crashes the hook (EQUIV: the outer handler fails open the same way)")
m("H17", "R5 record-read", "auq", "record_id = L.find_lineage_record(root, lineage, sid, tool_input=tool_input) if (lineage or tool_input) else None", "record_id = None",
  "no pipeline record is ever found")
m("H18", "R5 record-read", "auq", "record_id = L.find_lineage_record(root, lineage, sid, tool_input=tool_input) if (lineage or tool_input) else None",
  "record_id = L.find_lineage_record(root, lineage, None, tool_input=tool_input) if (lineage or tool_input) else None", "record of any session releases")
# OP-1b: H19 (cap-release event) and H21 (shape-release event) are removed with the cap and shape releases.

# ---- session id and state validation (7.2) -----------------------------------------------------------------------------
m("S01", "7.2 sid", "lib", 'SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")', 'SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_./-]{1,128}$")',
  "path separator accepted in a session id")
m("S02", "7.2 sid", "lib", 'SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")', 'SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,129}$")',
  "session id length bound up")
m("S03", "7.2 sid", "lib", 'SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")', 'SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{0,128}$")',
  "empty session id accepted (falls to a-fallback or empty name)")
m("S04", "R2b a-fallback", "lib", '    aid = payload.get("agent_id")\n    if isinstance(aid, str) and valid_session_id("a-" + aid):\n        return "a-" + aid\n',
  "", "no a-<agent_id> fallback")
m("S05", "R2b a-fallback", "lib", 'return "a-" + aid', 'return aid', "fallback id without the a- prefix")
m("S06", "7.2 state", "lib", 'if st.get("v") != 1 or isinstance(st.get("v"), bool):', 'if False:', "state version not checked")
m("S07", "7.2 state", "lib", "return isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= hi", "return isinstance(x, int) and not isinstance(x, bool) and x <= hi",
  "negative counters accepted")
m("S08", "7.2 state", "lib", "return isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= hi", "return isinstance(x, int) and not isinstance(x, bool) and 0 <= x",
  "counter upper bound dropped")
m("S09", "7.2 state", "lib", "return isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= hi", "return isinstance(x, int) and 0 <= x <= hi",
  "bool accepted as a counter")
m("S10", "7.2 state", "lib", "return isinstance(m, dict) and len(m) <= 1000 and all(", "return isinstance(m, dict) and all(", "counter map size bound dropped")
m("S11", "7.2 state", "lib", 'for k in ("chain_blocked", "s3b_blocked"):\n        if not isinstance(st.get(k), bool):\n            return False, "bad " + k',
  'for k in ("chain_blocked", "s3b_blocked"):\n        pass', "flag types not checked")
m("S12", "7.2 state", "lib", '    if not _int_in(st.get("decision_records")):\n        return False, "bad decision_records"\n', "", "decision_records not checked")
m("S13", "7.2 state", "lib", '        m = sc.get("marker")\n        if not (m is None or (isinstance(m, str) and len(m) <= 64)):', '        m = sc.get("marker")\n        if not (m is None or isinstance(m, str)):',
  "marker length not checked")
m("S14", "7.2 state", "lib", '    ok, _why = validate_state(st)\n    if not ok:\n        return None, "invalid"', "    ok, _why = True, ''", "state never validated")
m("S15", "7.2 state", "lib", "    except FileNotFoundError:\n        return empty_state(), \"missing\"\n    except (OSError, ValueError):\n        return None, \"invalid\"",
  "    except FileNotFoundError:\n        return empty_state(), \"missing\"\n    except (OSError, ValueError):\n        return empty_state(), \"missing\"", "corrupt state is overwritten as empty")
m("S16", "7.2 state", "lib", 'if not isinstance(s, dict) or not all(_int_in(s.get(k)) for k in ("blocks", "stop_blocks", "pipeline_releases")):',
  'if not isinstance(s, dict) or not all(_int_in(s.get(k)) for k in ("blocks", "stop_blocks")):', "pipeline_releases not validated")
m("S17", "7.2 state", "lib", '_int_in(v[2]) and v[2] >= 1 and (v[3] is None or isinstance(v[3], str))', '_int_in(v[2]) and (v[3] is None or isinstance(v[3], str))',
  "decision rev below 1 accepted")
m("S18", "7.3 lock", "lib", "os.O_CREAT | os.O_EXCL | os.O_WRONLY", "os.O_CREAT | os.O_WRONLY", "lock without O_EXCL (never held)", 2)
m("S19", "7.3 lock", "lib", "    finally:\n        _release_lock(path, own, token)", "    finally:\n        pass", "lock file not removed after use")
m("S20", "7.3 lock", "lib", "            if time.monotonic() >= deadline:\n                raise LockError(\"lock held\")", "            if time.monotonic() >= deadline:\n                os.unlink(path)",
  "stale lock is broken at the timeout")
m("S21", "7.4 write", "lib", "        os.replace(tmp, path)", "        os.rename(tmp, path + '.x')", "state replace goes to another name (state never durable)")
m("S22", "7.2 state", "lib", 'st["scope"] = {"marker": sc.get("marker"), "tool_use_total": sc.get("tool_use_total", 0),', 'st["scope"] = {"marker": None, "tool_use_total": sc.get("tool_use_total", 0),',
  "scope marker dropped on read")

# ---- Stop: S5 prose question (5.5) ------------------------------------------------------------------------------------------------------
m("P01", "S5 window", "lib", "S5_TAIL_LINES = 30", "S5_TAIL_LINES = 29", "S5 looks at 29 lines")
m("P02", "S5 window", "lib", "S5_TAIL_LINES = 30", "S5_TAIL_LINES = 31", "S5 looks at 31 lines")
m("P03", "S5 order", "lib", "for ln in reversed(lines[-S5_TAIL_LINES:]):", "for ln in lines[-S5_TAIL_LINES:]:", "S5 picks the first, not the last, matching line")
m("P04", "S5 fence", "lib", 'lines = [ln for ln in S5_FENCE_RE.sub("", text or "").split("\\n") if ln.strip()]\n    for ln in reversed',
  'lines = [ln for ln in (text or "").split("\\n") if ln.strip()]\n    for ln in reversed', "fenced code is scanned (s5_match)")
m("P19", "S5 fence", "lib", 'lines = [ln for ln in S5_FENCE_RE.sub("", text or "").split("\\n") if ln.strip()]\n    tail = lines',
  'lines = [ln for ln in (text or "").split("\\n") if ln.strip()]\n    tail = lines', "fenced code is scanned (s5_matches, the per-question gate)")
m("P05", "S5 question-mark", "lib", 'S5_QLINE_RE = re.compile(r"\\?[\\s)\\]}\\"\'`*_\\u2019\\u201d]*$")', 'S5_QLINE_RE = re.compile(r"\\?")', "question mark need not end the line")
m("P06", "S5 choice-word", "lib", "r\"\\b(?:which|should\\s+i|", "r\"\\b(?:should\\s+i|", "choice word which dropped")
m("P07", "S5 choice-word", "lib", "|want\\s+me\\s+to|let\\s+me\\s+know|", "|let\\s+me\\s+know|", "choice phrase want me to dropped")
m("P08", "S5 choice-word", "lib", "|how\\s+(?:do|would)\\s+you\\s+(?:want|like)|", "|", "choice phrase how do you want dropped (EQUIV: shadowed by the shorter alternative do you want)")
m("P09", "S5 choice-word", "lib", "|your\\s+(?:call|preference|choice)", "", "choice phrases your call/preference/choice dropped")
m("P10", "S5 choice-word", "lib", "|do\\s+they\\s+(?:want|prefer)|or\\s+do\\s+you)\\b", "|or\\s+do\\s+you)\\b", "choice phrase do they want dropped")
m("P11", "S5 bullet", "lib", 'sent = S5_BULLET_RE.sub("", ln).strip()\n        if _s5_line_hit(sent, after_deny):\n            return',
  'sent = ln.strip()\n        if _s5_line_hit(sent, after_deny):\n            return', "bullet prefix not stripped (s5_match: key and match)")
m("P20", "S5 bullet", "lib", 'sent = S5_BULLET_RE.sub("", ln).strip()\n        if _s5_line_hit(sent, after_deny):\n            prev',
  'sent = ln.strip()\n        if _s5_line_hit(sent, after_deny):\n            prev', "bullet prefix not stripped (s5_matches, the per-question gate)")
m("P12", "S5 key", "lib", "return sent[:300]", "return sent[:30]", "sentence kept at 30 characters")
m("P13", "S5 order", "lib", 'order = {"S5": 0, "V3": 1, "V4": 2}', 'order = {"S5": 2, "V3": 1, "V4": 0}', "violation order reversed (V4 first)")
m("P14", "S5 order", "lib", 'order = {"S5": 0, "V3": 1, "V4": 2}', 'order = {"S5": 1, "V3": 0, "V4": 2}', "V3 before S5")
m("P15", "S5 order", "lib", 'order = {"S5": 0, "V3": 1, "V4": 2}', 'order = {"S5": 0, "V3": 2, "V4": 1}', "V4 before V3")
m("P16", "S5 key", "lib", 'k = sentence_key(failing[0])\n        out["violations"].append({"code": "S5", "key": k or "qs-empty"',
  'k = None\n        out["violations"].append({"code": "S5", "key": k or "qs-empty"', "S5 key constant (one prose block per session)")
m("P21", "S5 last-failing", "lib", '            failing = (sentence, g["why"])           # the last failing one, as s5_match takes the last match',
  '            failing = failing or (sentence, g["why"])', "the first failing prose question is blamed, not the last")
m("P17", "S5 empty", "lib", 'S5_FENCE_RE = re.compile(r"```.*?```", re.S)', 'S5_FENCE_RE = re.compile(r"```[^`]*```")', "fence stripping misses nested backticks (EQUIV for tests without inner backticks)")
m("P18", "S5 choice-word", "lib", "|do\\s+you\\s+(?:want|prefer|need)|", "|do\\s+you\\s+(?:want|prefer)|", "choice phrase do you need dropped")

# ---- Stop: V3, V4 (5.3), scope (7.5, K32, K34) -------------------------------------------------------------------------------------------------------
m("V01", "V4 file-count", "lib", "elif tier == \"T0\" and (len(files) > 5 or len(dirs) > 1):", "elif tier == \"T0\" and (len(files) >= 5 or len(dirs) > 1):", "V4 file bound off by one")
m("V02", "V4 dir-count", "lib", "elif tier == \"T0\" and (len(files) > 5 or len(dirs) > 1):", "elif tier == \"T0\" and (len(files) > 5 or len(dirs) > 2):", "V4 directory bound off by one")
m("V03", "V4 file-count", "lib", "elif tier == \"T0\" and (len(files) > 5 or len(dirs) > 1):", "elif tier == \"T0\" and (len(files) > 5 and len(dirs) > 1):", "V4 files OR dirs weakened to AND")
m("V04", "V4 tier", "lib", "elif tier == \"T0\" and (len(files) > 5 or len(dirs) > 1):", "elif tier in (\"T0\", \"T1\") and (len(files) > 5 or len(dirs) > 1):", "V4 count rule applies to T1 too")
m("V05", "V4 tier", "lib", "elif tier == \"T0\" and (len(files) > 5 or len(dirs) > 1):", "elif (len(files) > 5 or len(dirs) > 1):", "V4 count rule applies to every tier")
m("V06", "V4 window", "lib", "        dirs = _top_dirs(files)\n        prev = i\n", "        dirs = _top_dirs(files)\n", "V4 window is never advanced (all files count for every block)")
m("V07", "V4 window", "lib", "window = [e for j, e in enumerate(entries) if prev < j < i and j >= start]", "window = [e for j, e in enumerate(entries) if j < i and j >= start]",
  "V4 window starts at the scope start every time")
m("V08", "V4 window", "lib", "window = [e for j, e in enumerate(entries) if prev < j < i and j >= start]", "window = [e for j, e in enumerate(entries) if prev < j <= i and j >= start]",
  "V4 window includes the block message itself (EQUIV: an assistant text entry holds no mutation tool call)")
m("V09", "V4 window", "lib", "window = [e for j, e in enumerate(entries) if prev < j < i and j >= start]", "window = [e for j, e in enumerate(entries) if prev < j < i]",
  "V4 window not bounded by the marker (EQUIV: prev starts at start-1, so j >= start is redundant)")
m("V10", "K34 bash-feed", "lib", "files = sorted(set(sfiles) | set(bfiles))", "files = sorted(set(sfiles))", "shell writes not counted in V4")
m("V11", "K34 bash-feed", "lib", "bash_n = len(set(bfiles) - set(sfiles))", "bash_n = 0", "shell-write note dropped from the V4 reason")
m("V12", "K31 sub-files", "lib", "        if sub_files:                       # subagent edits since the last Stop belong to the first block of this Stop\n",
  "        if False:\n", "subagent edits not counted in V4")
m("V13", "K31 sub-files", "lib", "            sub_files, sub_bash = [], set()\n", "            pass\n", "subagent edits counted for every block of the Stop")
m("V14", "K32 hook-owned", "lib", 'return rel.startswith(".laiath/.") or "/__pycache__/" in "/" + rel', 'return "/__pycache__/" in "/" + rel', "hook-owned state trees count as files")
m("V15", "K32 hook-owned", "lib", 'return rel.startswith(".laiath/.") or "/__pycache__/" in "/" + rel', 'return rel.startswith(".laiath/.")', "pycache counts as files")
m("V16", "K31 root-file", "lib", 'return sorted({f.split("/", 1)[0] for f in files if "/" in f})', 'return sorted({f.split("/", 1)[0] for f in files})',
  "a root file counts as a directory")
m("V17", "5.5 mut-tools", "lib", 'MUT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")', 'MUT_TOOLS = ("Edit", "Write", "MultiEdit")', "NotebookEdit not a mutation")
m("V18", "5.5 mut-tools", "lib", 'p = inp.get("file_path") or inp.get("notebook_path")', 'p = inp.get("file_path")', "notebook_path ignored")
m("V19", "5.5 rel-path K37", "lib", '    if b and p.startswith(b + "/"):\n        return p[len(b) + 1:]\n', "", "project base not stripped (an in-project absolute path becomes outside)")
m("V20", "5.5 rel-path K37", "lib", '    if p.startswith("/") or re.match(r"^[A-Za-z]:/", p) or p == ".." or p.startswith("../"):\n        return None\n', "",
  "an edit outside the project counts as a task file (A06)")
m("V71", "5.5 rel-path K37", "lib", ' or p == ".." or p.startswith("../"):\n        return None', ':\n        return None', "parent-relative edit paths count (A06)")
m("V72", "5.5 rel-path K37", "lib", ' or re.match(r"^[A-Za-z]:/", p) or p == ".."', ' or p == ".."', "drive-letter edit paths count (A06)")
m("V21", "V3 semantic", "lib", 'if len(set(ids)) != len(ids):\n        errs.append("alternative ids not unique")', 'if False:\n        errs.append("alternative ids not unique")',
  "duplicate alternative ids allowed")
m("V22", "V3 semantic", "lib", 'if d.get("chosen") not in ids:', 'if False:', "chosen need not be an alternative")
m("V23", "V3 semantic", "lib", 'if chosen_alt and str(t.get("reversibility")) < str(chosen_alt.get("reversibility")):', 'if chosen_alt and str(t.get("reversibility")) > str(chosen_alt.get("reversibility")):',
  "tier reversibility rule inverted")
m("V24", "V3 semantic", "lib", 'if chosen_alt and str(t.get("reversibility")) < str(chosen_alt.get("reversibility")):', 'if chosen_alt and str(t.get("reversibility")) <= str(chosen_alt.get("reversibility")):',
  "tier reversibility rule off by one")
m("V25", "V4 floor", "lib", 'if rank.get(t.get("level"), 0) < rank[floor]:', 'if rank.get(t.get("level"), 0) <= rank[floor]:', "V4 floor off by one")
m("V26", "V4 floor", "lib", 'if rank.get(t.get("level"), 0) < rank[floor]:', 'if False:', "V4 floor not enforced")
m("V27", "V3 pipeline_ref", "lib", 'if not resolve_pipeline_ref(root, obj["pipeline_ref"], sid):', 'if False:',
  "pipeline_ref not resolved")
m("V28", "V3 pipeline_ref", "lib", 'if not resolve_pipeline_ref(root, obj["pipeline_ref"], sid):', 'if not v3 and obj.get("pipeline_ref") and not resolve_pipeline_ref(root, obj["pipeline_ref"], None):',
  "pipeline_ref of any session resolves")
m("V29", "V3 dedup", "lib", "            if raw in seen:\n                continue\n            seen.add(raw)\n", "            seen.add(raw)\n", "identical blocks in one Stop are not de-duplicated")
m("V30", "V3 not-json", "lib", '                v3_list.append({"key": hash8(raw), "lineage": None, "tier": None, "errors": ["%s: not JSON" % label]})\n                continue',
  '                continue', "unparsable block ignored")
m("V31", "V3 key", "lib", "key = bid or hash8(obj)", "key = hash8(obj)", "key is the content hash, not the id")
m("V32", "V3 v-then-v4", "lib", "            if v4:\n                v4_list.append", "            if v4 and False:\n                v4_list.append", "semantic V4 floor never reported")
m("V33", "5.3 first-v3", "lib", 'out["violations"].append({"code": "V3", "key": v3_list[0]["key"]', 'out["violations"].append({"code": "V3", "key": v3_list[-1]["key"]', "V3 key of the last defect")
m("V34", "5.3 most-files-v4", "lib", 'top = max(v4_list, key=lambda v: (v["detail"] or (0, 0))[0])', 'top = v4_list[-1]', "V4 key of the last block, not of the one with the most files")
m("V35", "7.5 marker", "lib", "        if idx is None:\n            out[\"marker_found\"] = False\n", "        if False:\n            out[\"marker_found\"] = False\n", "marker-not-found path dropped (killed since N-05: the `marker_lost` feature is no longer reported)")
m("V35b", "7.5 marker N-05", "lib", '            out["features"].append("marker_lost")\n', '            out["features"].append("tail_truncated")\n',
  "lost marker reported as the size fact again (N-05: the two cannot be told apart)")
m("V36", "7.5 marker", "lib", "    start = idx + 1 if idx is not None else 0", "    start = idx if idx is not None else 0", "scope re-reads the marker entry")
m("V37", "7.5 marker", "lib", "    start = idx + 1 if idx is not None else 0", "    start = 0", "scope always the whole tail")
m("V38", "7.5 marker", "lib", "        if an[\"last_uuid\"] is not None:\n            sc[\"marker\"] = an[\"last_uuid\"]\n", "", "marker never advanced")
m("V39", "K34 bash-parse", "lib", '                elif name == "tee":', '                elif name == "tee-disabled":', "tee writes not parsed")
m("V40", "K34 bash-parse", "lib", "                    inplace = any(re.match(r\"^-[A-Za-z]*i\", a[0]) or a[0].startswith(\"--in-place\") for a in args)", "                    inplace = False",
  "sed -i writes not parsed")
m("V41", "K34 bash-parse", "lib", '                elif name == "cp":', '                elif name == "cp-disabled":', "cp writes not parsed")
m("V42", "K34 bash-parse", "lib", '                    elif len(nonopt) >= 2:\n                        targets.append((nonopt[-1][0], nonopt[-1][1], "cp"))',
  '                    elif len(nonopt) >= 2:\n                        targets.append((nonopt[0][0], nonopt[0][1], "cp"))', "cp counts the source, not the destination")
m("V43", "K34 bash-parse", "lib", '                elif name in ("mv", "git mv"):', '                elif name in ("git mv",):', "mv writes not parsed")
m("V44", "K34 bash-parse", "lib", '                    if val in _REDIR_WRITE or (val == ">&"', '                    if val in () or (val == ">&"', "redirect writes not parsed")
m("V45", "K34 bash-parse", "lib", '_REDIR_WRITE = {">", ">>", ">|", "&>", "&>>"}', '_REDIR_WRITE = {">", ">|", "&>", "&>>"}', "append redirect not parsed")
m("V46", "K34 bash-parse", "lib", "                if val.startswith(\"/dev/\"):\n                    continue\n", "", "writes to /dev/ counted")
m("V47", "K34 bash-parse", "lib", "                if dyn or val.startswith(\"~\") or not val:\n                    dynamic += 1\n                    continue\n", "", "dynamic targets (variables, ~) guessed as paths")
m("V48", "K34 bash-parse", "lib", '                if name in ("cd", "pushd", "popd"):', '                if name in ("cd-disabled", "pushd", "popd"):', "cd not tracked (relative targets resolve against the start dir)")
m("V49", "K34 bash-parse", "lib", '            while words and (words[0][0] in _WRAPPERS', '            while False and (words[0][0] in _WRAPPERS', "wrapper commands (sudo, env) not skipped")
m("V50", "K34 bash-parse", "lib", "                    if inplace:\n                        script_given", "                    if inplace and False:\n                        script_given", "sed -i targets dropped")
m("V51", "K34 bash-rel", "lib", "    if any(seg in BASH_IGNORED_DIRS for seg in rel.split(\"/\")):\n        return None\n", "", "writes under .git and other ignored dirs counted")
m("V52", "K34 bash-rel", "lib", "        if p.startswith(\"/\") or re.match(r\"^[A-Za-z]:/\", p):\n            return None                       # absolute and outside the project (or base unknown): never guessed\n",
  "        pass\n", "absolute paths outside the project counted")
m("V53", "K34 bash-feed", "lib", "            if b.get(\"type\") == \"tool_use\" and b.get(\"name\") in COUNTED_TOOLS and e.get(\"type\") == \"assistant\":", "            if b.get(\"type\") == \"tool_use\" and b.get(\"name\") in COUNTED_TOOLS:",
  "tool_use counted in any entry type (EQUIV: tool_use blocks appear only in assistant entries)")
m("V54", "S3b count", "lib", 'COUNTED_TOOLS = ("Agent", "Task", "Bash") + MUT_TOOLS', 'COUNTED_TOOLS = ("Agent", "Task") + MUT_TOOLS', "Bash calls not counted as tool calls")
m("V55", "S3b count", "lib", 'COUNTED_TOOLS = ("Agent", "Task", "Bash") + MUT_TOOLS', 'COUNTED_TOOLS = ("Agent", "Task", "Bash")', "mutation tools not counted")
m("V56", "S3b count", "lib", 'SUBAGENT_TOOLS = ("Agent", "Task")', 'SUBAGENT_TOOLS = ("Agent",)', "Task dispatches not matched to returns")
m("V57", "K31 returned", "lib", 'if "<agent-message" in c:', 'if False:', "background agent messages (string form) not read")
m("V58", "K31 returned", "lib", "elif b.get(\"type\") == \"text\" and isinstance(b.get(\"text\"), str) and \"<agent-message\" in b[\"text\"]:", "elif False:",
  "background agent messages (block form) not read")
m("V59", "K31 returned", "lib", "            if b.get(\"type\") == \"tool_result\" and b.get(\"tool_use_id\") in agent_ids:\n                out.append(_result_text(b))", "            if False:\n                out.append(_result_text(b))",
  "Agent tool results not read as returns")
m("V60", "K31 count", "lib", "elif b.get(\"type\") == \"tool_result\" and b.get(\"tool_use_id\") in agent_ids:\n                rets += 1", "elif False:\n                rets += 1",
  "subagent returns never counted")
m("V61", "K31 sub-read", "lib", "        off = offsets.get(name, 0) if isinstance(offsets.get(name, 0), int) else 0\n        if off > st.st_size:\n            off = 0\n",
  "        off = 0\n", "subagent offsets ignored (files re-read from 0 every Stop)")
m("V62", "K31 sub-read", "lib", "        if off > st.st_size:\n            off = 0\n", "", "offset beyond the file not reset (a truncated or replaced file is skipped)")
m("V63", "K31 sub-read", "lib", "        out[\"offsets\"][name] = off + cut + 1\n", "        out[\"offsets\"][name] = st.st_size\n", "offset past a partial last line (the line is lost)")
m("V64", "K31 sub-read", "lib", "                elif b.get(\"name\") == \"SubagentHandback\"", "                elif b.get(\"name\") == \"SubagentHandback-disabled\"", "handback messages not read")
m("V65", "K34 sub-bash", "lib", "                        if wf:                        # K34: a write-bearing command counts like a mutation call\n                            files.update(wf)\n                            bash_files.update(wf)\n                            out[\"tools\"] += 1",
  "                        if wf:\n                            files.update(wf)\n                            bash_files.update(wf)", "subagent Bash writes do not count as tool calls")
m("V66", "K34 sub-bash", "lib", "                            files.update(wf)\n                            bash_files.update(wf)\n", "                            pass\n", "subagent Bash writes not fed to V4")
m("V67", "K31 sub-read", "lib", "                    out[\"tools\"] += 1\n                elif b.get(\"name\") == \"Bash\"", "                    pass\n                elif b.get(\"name\") == \"Bash\"", "subagent mutation calls not counted as tool calls")

# ---- Stop: decision map, S3b, caps, chain (5.4, 5.6, 6, 7.4, K31, K32) ----------------------------------------------------------------
m("D01", "7.4 decisions", "lib", 'changed = prior is None or prior[1] != b["hash8"]', 'changed = prior is None', "a re-declared id never counts as changed")
m("D02", "7.4 decisions", "lib", 'rev = 1 if prior is None else old_rev + (1 if changed else 0)', 'rev = 1 if prior is None else old_rev', "rev never increments")
m("D03", "7.4 decisions", "lib", 'rev = 1 if prior is None else old_rev + (1 if changed else 0)', 'rev = 1 if prior is None else old_rev + 1', "rev increments on an unchanged block")
m("D04", "K32 supersedes", "lib", "if isinstance(declared, str) and declared != b[\"id\"]:\n            succ = declared", "if False:\n            succ = declared", "superseded_by not recorded in the map")
m("D05", "K32 supersedes", "lib", "if isinstance(declared, str) and declared != b[\"id\"]:", "if isinstance(declared, str):", "self-supersede accepted (EQUIV: the entry is still counted once by id)")
m("D06", "K32 supersedes", "lib", 'sup = [oid for oid, o in dec.items() if oid != b["id"] and len(o) > 3 and o[3] == b["id"]] if prior is None else []',
  'sup = []', "supersedes list never written")
m("D07", "K32 supersedes", "lib", 'if prior is None else []\n        if changed:', 'if True else []\n        if changed:', "supersedes list also on re-declared ids (EQUIV unless re-declared ids are named as successors)")
m("D08", "7.4 decisions", "lib", "        if changed:\n            b[\"rev\"], b[\"supersedes\"] = rev, sorted(sup)\n            new_blocks.append(b)\n            if b[\"correction\"]:\n                s4.append(b)",
  "        b[\"rev\"], b[\"supersedes\"] = rev, sorted(sup)\n        new_blocks.append(b)\n        if b[\"correction\"]:\n            s4.append(b)", "unchanged blocks re-appended to the ledger and S4")
m("D09", "S4", "lib", "            if b[\"correction\"]:\n                s4.append(b)", "            if False:\n                s4.append(b)", "no S4 event for a correction")
m("D10", "S4", "lib", '"correction": bool(obj.get("superseded_by") or obj.get("lesson"))', '"correction": bool(obj.get("superseded_by"))', "a lesson alone is not a correction")
m("D11", "S4", "lib", '"correction": bool(obj.get("superseded_by") or obj.get("lesson"))', '"correction": bool(obj.get("lesson"))', "superseded_by alone is not a correction")
m("D12", "K12 decisions-cap", "lib", "        if prior is not None or len(dec) < DECISIONS_MAX:\n            dec[b[\"id\"]] = [lin, b[\"hash8\"], rev, succ, b[\"tier\"] if b[\"tier\"] in (\"T0\", \"T1\", \"T2\") else None]\n        elif prior is None and b[\"tier\"] != \"T0\":\n            overflow += 1",
  "        dec[b[\"id\"]] = [lin, b[\"hash8\"], rev, succ, b[\"tier\"] if b[\"tier\"] in (\"T0\", \"T1\", \"T2\") else None]", "decisions map never capped")
m("D13", "K12 decisions-cap", "lib", "        elif prior is None and b[\"tier\"] != \"T0\":\n            overflow += 1\n", "        elif prior is None and b[\"tier\"] != \"T0\":\n            pass\n", "decisions beyond the cap not counted")
m("D14", "K12 decisions-cap", "lib", 'state["decision_records"] = min(1000, tier_records(dec) + overflow)', 'state["decision_records"] = min(1000, tier_records(dec))',
  "overflow dropped from decision_records")
m("D15", "K12 decisions-cap", "lib", 'state["decision_records"] = min(1000, tier_records(dec) + overflow)', 'state["decision_records"] = tier_records(dec) + overflow',
  "decision_records bound 1000 dropped")
m("D16", "K32 effective-count", "lib", "        if not (succ and succ != i and succ in dec):\n            n += 1", "        n += 1", "replaced ids count (stored)")
m("D17", "K32 effective-count", "lib", "        if not (succ and succ != i and succ in dec):", "        if not (succ and succ != i):", "an id with an unrecorded successor does not count")
m("D18", "K12 overflow", "lib", 'overflow = max(0, state["decision_records"] - tier_records(dec))', 'overflow = 0', "existing overflow forgotten between Stops")
m("D19", "7.4 counters", "lib", 'sc["tool_use_total"] = min(1000000, sc["tool_use_total"] + an["tool_inc"])', 'sc["tool_use_total"] = min(1000000, an["tool_inc"])', "tool counter not cumulative")
m("D20", "7.4 counters", "lib", 'sc["subagent_returns_total"] = min(1000000, sc["subagent_returns_total"] + an["subret_inc"])', 'sc["subagent_returns_total"] = min(1000000, an["subret_inc"])',
  "return counter not cumulative")
m("D21", "7.4 counters", "lib", 'sc["ret_decision"] = bool(sc.get("ret_decision")) or bool(an.get("ret_decision"))', 'sc["ret_decision"] = bool(an.get("ret_decision"))', "ret_decision flag not sticky")
m("D22", "7.4 counters", "lib", 'sc["prose_total"] = min(PROSE_TOTAL_MAX, sc.get("prose_total", 0) + int(an.get("prose_open", 0)))', 'sc["prose_total"] = min(PROSE_TOTAL_MAX, int(an.get("prose_open", 0)))',
  "prose total not cumulative")
m("D23", "7.4 counters", "lib", 'sc["choice_total"] = min(CHOICE_TOTAL_MAX, sc.get("choice_total", 0) + int(an.get("choices", 0)))', 'sc["choice_total"] = min(CHOICE_TOTAL_MAX, sc.get("choice_total", 0))',
  "choice total never grows")
m("D24", "7.5 transcript-missing", "lib", '    if an.get("transcript_ok", True):\n        if an["last_uuid"]', '    if True:\n        if an["last_uuid"]', "counters move when the transcript is unreadable")
m("D25", "7.4 offsets", "lib", '        if an.get("sub_offsets"):\n            so = dict(sc.get("sub_offsets") or {})', '        if False:\n            so = dict(sc.get("sub_offsets") or {})', "subagent offsets not persisted")
m("D26", "5.4 chain-reset", "lib", "    if not stop_hook_active:\n        state[\"chain_blocked\"] = False", "    if True:\n        state[\"chain_blocked\"] = False", "chain flag reset on every Stop")
m("D27", "5.4 chain-reset", "lib", "    if not stop_hook_active:\n        state[\"chain_blocked\"] = False", "    if False:\n        state[\"chain_blocked\"] = False", "chain flag never reset")
m("D28", "5.4 interactive", "lib", "        viols = [v for v in viols if v[\"code\"] in (\"S5\", \"S3b\", \"S8\")]\n", "        pass\n",
  "interactive Stop lets V3 and V4 block too (the S5/S3b/S8 filter is gone)")
m("D71", "5.4 interactive", "lib", "        viols = [v for v in viols if v[\"code\"] in (\"S5\", \"S3b\", \"S8\")]\n", "        viols = [v for v in viols if v[\"code\"] in (\"S3b\", \"S8\")]\n",
  "interactive Stop never blocks a prose question (S5 filtered out)")
m("D72", "5.4 interactive", "lib", "        viols = [v for v in viols if v[\"code\"] in (\"S5\", \"S3b\", \"S8\")]\n", "        viols = [v for v in viols if v[\"code\"] in (\"S5\", \"S8\")]\n",
  "interactive Stop never blocks on S3b (S3b filtered out)")
m("D29", "S3b bg", "lib", 'if (stored == 0 and not background_tasks', 'if (stored == 0', "background tasks do not defer the S3b tool/prose rule")
m("D30", "S3b bg", "lib", 'elif stored >= 1 and not background_tasks and sc["subagent_returns_total"] >= 1:', 'elif stored >= 1 and sc["subagent_returns_total"] >= 1:',
  "background tasks do not defer the incomplete-records rule")
m("D31", "S3b records", "lib", 'if (stored == 0 and not background_tasks', 'if (stored <= 1 and not background_tasks', "S3b first rule fires with one record")
m("D32", "S3b tools", "lib", 'and (sc["tool_use_total"] >= TOOL_MIN or sc["subagent_returns_total"] >= SUBRET_MIN', 'and (sc["tool_use_total"] > TOOL_MIN or sc["subagent_returns_total"] >= SUBRET_MIN', "tool minimum off by one")
m("D33", "S3b rets", "lib", 'sc["tool_use_total"] >= TOOL_MIN or sc["subagent_returns_total"] >= SUBRET_MIN', 'sc["tool_use_total"] >= TOOL_MIN or sc["subagent_returns_total"] > SUBRET_MIN', "return minimum off by one")
m("D34", "S3b ret-decision", "lib", "or (sc[\"subagent_returns_total\"] >= SUBRET_MIN_DECISION and sc.get(\"ret_decision\"))", "", "decision-word return rule dropped")
m("D35", "S3b ret-decision", "lib", "(sc[\"subagent_returns_total\"] >= SUBRET_MIN_DECISION and sc.get(\"ret_decision\"))", "(sc[\"subagent_returns_total\"] >= SUBRET_MIN_DECISION)",
  "decision-word flag not required")
m("D36", "S3b prose", "lib", 'or an["prose_n"] >= PROSE_MIN)):', 'or an["prose_n"] > PROSE_MIN)):', "prose minimum off by one")
m("D37", "S3b prose", "lib", 'or an["prose_n"] >= PROSE_MIN)):', ')):', "prose rule dropped")
m("D38", "K32 incomplete", "lib", "units = (sc.get(\"prose_total\", 0) + 1) // 2 + sc.get(\"choice_total\", 0)", "units = sc.get(\"prose_total\", 0) // 2 + sc.get(\"choice_total\", 0)", "units use floor for prose")
m("D39", "K32 incomplete", "lib", "units = (sc.get(\"prose_total\", 0) + 1) // 2 + sc.get(\"choice_total\", 0)", "units = sc.get(\"prose_total\", 0) + sc.get(\"choice_total\", 0)", "prose not halved")
m("D40", "K32 incomplete", "lib", "units = (sc.get(\"prose_total\", 0) + 1) // 2 + sc.get(\"choice_total\", 0)", "units = (sc.get(\"prose_total\", 0) + 1) // 2", "choices not counted")
m("D41", "K32 incomplete", "lib", "need = -(-units // 2)", "need = units // 2", "ceil(units/2) replaced by floor")
m("D42", "K32 incomplete", "lib", "if counted < need:", "if counted <= need:", "incomplete rule off by one")
m("D43", "K32 incomplete", "lib", 'elif stored >= 1 and not background_tasks', 'elif stored >= 2 and not background_tasks', "incomplete rule needs two records")
m("D44", "K32 incomplete", "lib", 'and sc["subagent_returns_total"] >= 1:', 'and sc["subagent_returns_total"] >= 2:', "incomplete rule needs two returns")
m("D45", "5.6 once-per-session", "lib", '            capped = state["s3b_blocked"]', '            capped = False', "S3b is not once per session")
m("D46", "5.6 key-cap", "lib", 'capped = state["stop_keys"].get(_vkey(v), 0) >= STOP_KEY_CAP', 'capped = state["stop_keys"].get(_vkey(v), 0) > STOP_KEY_CAP', "key cap compare > instead of >=")
m("D47", "5.6 first-uncapped", "lib", "        if not capped:\n            cand = v\n            break", "        if not capped:\n            cand = v", "last uncapped violation wins")
m("D48", "5.6 cap-event", "lib", "    if cand is None:\n        res.update(violation=viols[0], released_by=\"cap\"", "    if cand is None:\n        res.update(violation=viols[-1], released_by=\"cap\"", "cap event names the last violation")
m("D49", "5.6 chain", "lib", 'if cap_hit or state["chain_blocked"]:', 'if cap_hit:', "chain flag not consulted")
m("D50", "5.6 session-cap", "lib", 'cap_hit = fam.get(cand["code"], 0) >= STOP_SESSION_CAP', 'cap_hit = fam.get(cand["code"], 0) > STOP_SESSION_CAP',
  "session cap compare > instead of >=")
m("D51", "5.6 released-by", "lib", 'released_by="cap" if cap_hit else "chain"', 'released_by="cap"', "chain release reported as cap")
m("D52", "5.6 released-by", "lib", 'released_by="cap" if cap_hit else "chain"', 'released_by="chain" if cap_hit else "cap"',
  "cap and chain labels swapped")
m("D53", "5.6 counters", "lib", '    state["session"]["stop_blocks"] += 1\n    fam[cand["code"]]', '    fam[cand["code"]]', "session Stop counter not incremented")
m("D54", "5.6 counters", "lib", '    k = _vkey(cand)\n    state["stop_keys"][k] = state["stop_keys"].get(k, 0) + 1\n    if cand["code"] == "S5":\n', '    k = _vkey(cand)\n    if cand["code"] == "S5":\n', "key counter not incremented")
m("D55", "5.6 chain", "lib", '    fam[cand["code"]] = fam.get(cand["code"], 0) + 1\n    state["chain_blocked"] = True\n', '    fam[cand["code"]] = fam.get(cand["code"], 0) + 1\n', "chain flag never set")
m("D56", "5.6 s3b-flag", "lib", '    if cand["code"] == "S3b":\n        state["s3b_blocked"] = True\n', '', "S3b flag never set")
m("D57", "5.6 block", "lib", '    if cand["code"] == "S3b":\n        state["s3b_blocked"] = True\n    res.update(action="block", violation=cand, block_n=state["stop_keys"][k])', '    if cand["code"] == "S3b":\n        state["s3b_blocked"] = True\n    res.update(action="allow", violation=cand, block_n=state["stop_keys"][k])', "violation never blocks")
m("D58", "5.6 S3b-key", "lib", 'return "S3b" if v["code"] == "S3b" else "%s:%s" % (v["code"], v["key"])', 'return "%s:%s" % (v["code"], v["key"])', "S3b keyed by the key field (None)")
m("D59", "5.6 key", "lib", 'return "S3b" if v["code"] == "S3b" else "%s:%s" % (v["code"], v["key"])', 'return "S3b" if v["code"] == "S3b" else v["code"]', "keys collapse to the code (one block per code)")
m("D60", "5.6 s3b-skip", "lib", "    if not viols:\n        return res\n\n    def _open_flag(v):", "\n    def _open_flag(v):",
  "no early return without violations (the cap branch then reads viols[0] of an empty list: IndexError, the hook fails open)")
m("D61", "S3b order", "lib", "    viols = list(an[\"violations\"])\n    if (stored", "    viols = []\n    if (stored", "analysis violations dropped before the caps")
m("D62", "S3b order", "lib", "            viols.append({\"code\": \"S3b\", \"key\": \"S3b\", \"lineage\": None, \"tier\": None, \"errors\": [],\n                          \"tools\"", "            viols.insert(0, {\"code\": \"S3b\", \"key\": \"S3b\", \"lineage\": None, \"tier\": None, \"errors\": [],\n                          \"tools\"",
  "S3b evaluated before S5, V3 and V4")

# ---- Stop hook (5.4, 6, 7.4, 9) -------------------------------------------------------------------------------------------------------------
m("T01", "R2 kill-switch", "stop", "        if not L.OPTION_PIPELINE_ENABLED:\n            sys.exit(0)\n", "", "Stop hook ignores the kill switch")
m("T02", "R1 bypass", "stop", '        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":\n            if sid:\n                _event(L, root, sid, "S3", "allow", "bypass", headless, subagent, started, outcome="bypass")\n            sys.exit(0)\n',
  "", "Stop hook ignores the bypass")
m("T03", "R1 bypass", "stop", 'if sid:\n                _event(L, root, sid, "S3", "allow", "bypass"', 'if False:\n                _event(L, root, sid, "S3", "allow", "bypass"', "Stop bypass writes no event")
m("T04", "R2b sid", "stop", "        if sid is None:\n            sys.exit(0)  # R2b: nothing written, no state key exists\n", "", "Stop hook proceeds without a usable session id")
m("T05", "5.4 headless", "stop", 'headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"\n        subagent', 'headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1" or True\n        subagent',
  "Stop treats every run as headless")
m("T06", "5.4 headless", "stop", 'headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"\n        subagent', 'headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1" or "agent_id" in payload\n        subagent',
  "a subagent Stop payload is headless (A10 area)")
m("T07", "S3b bg", "stop", 'res = L.stop_decide(state, an, headless, bool(payload.get("stop_hook_active")),\n                                    bg if isinstance(bg, list) else bool(bg),', 'res = L.stop_decide(state, an, headless, bool(payload.get("stop_hook_active")),\n                                    False,',
  "background_tasks ignored")
m("T08", "5.4 chain", "stop", 'bool(payload.get("stop_hook_active")),\n                                    bg if isinstance(bg, list) else bool(bg),', 'True,\n                                    bg if isinstance(bg, list) else bool(bg),', "stop_hook_active always true")
m("T09", "5.4 chain", "stop", 'bool(payload.get("stop_hook_active")),\n                                    bg if isinstance(bg, list) else bool(bg),', 'False,\n                                    bg if isinstance(bg, list) else bool(bg),', "stop_hook_active always false")
m("T10", "7.4 write", "stop", "                L.write_state(root, sid, state)\n        except L.LockError:", "                pass\n        except L.LockError:", "Stop state never persisted")
m("T11", "7.4 ledger", "stop", "            L.append_ledger(root, sid, b[\"lineage\"], b[\"decision\"], rev=b.get(\"rev\"), supersedes=b.get(\"supersedes\"), headless=headless)", "            pass", "ledger never written")
m("T12", "7.4 ledger", "stop", "rev=b.get(\"rev\"), supersedes=b.get(\"supersedes\"), headless=headless)", "supersedes=b.get(\"supersedes\"), headless=headless)", "ledger rows without rev")
m("T13", "7.4 ledger", "stop", "rev=b.get(\"rev\"), supersedes=b.get(\"supersedes\"), headless=headless)", "rev=b.get(\"rev\"), headless=headless)", "ledger rows without supersedes")
m("T14", "S4", "stop", "        for b in res[\"s4\"]:\n            _event(L, root, sid, \"S4\"", "        for b in []:\n            _event(L, root, sid, \"S4\"", "no S4 event")
m("T15", "S6", "stop", "            _event(L, root, sid, \"S6\", \"allow\", \"none\", True, subagent, started,\n                   matched_features=_s6_features(feats, state, res), decision_records=res[\"stored\"], outcome=\"s6:allow\")",
  "            pass", "no S6 event at a non-blocking headless Stop")
# ---- W7 round 1: claim-channel suppression, once-text, S6 counters --------------------------------------
m("W01", "F-8 claim-channel", "lib", '        if not res["claim_decisions"]:\n            viols.append({"code": "S3b"', '        if True:\n            viols.append({"code": "S3b"',
  "the claim channel never suppresses S3b")
m("W02", "F-8 claim-channel", "lib", 'res["claim_decisions"] = res["claim_decision_n"] > 0\n', 'res["claim_decisions"] = True\n',
  "S3b is suppressed whenever its trigger holds, with or without a claim decision")
m("W03", "R1-w7reviewb-8 once-text", "lib", '        once = S3B_ONCE_TEXT', '        once = ""', "the S3b block reason has no once-per-session text")
m("W04", "R1-w7reviewb-8 once-text", "lib", '    if code == "S3b":\n        once = S3B_ONCE_TEXT', '    if True:\n        once = S3B_ONCE_TEXT',
  "the once-per-session text is also added to the S5 and V-code block reasons")
m("W05", "R1-w7reviewb-10 tier_records", "stop", 'min(state["decision_records"], res["stored"])', 'state["decision_records"]',
  "S6 tier_records is the uncapped state counter (can exceed the stored count)")
m("W06", "R1-w7reviewb-7 claim_decisions", "stop", '    if res.get("claim_decisions"):\n        f.append(', '    if False:\n        f.append(',
  "a suppressed S3b leaves no claim_decisions feature on the S6 row")
# ---- W7 round 2: every counted first-person form, its curly-apostrophe branch, and the narration lookaheads ------
m("W07", "S3b R2-w7review2b-4", "lib", r'i\s+picked" + _NARR_PICK', r'i\s+pickedX" + _NARR_PICK', "the form `I picked` is never counted")
m("W08", "S3b R2-w7review2b-4", "lib", r'i\s+opted\s+for|', r'i\s+optedX\s+for|', "the form `I opted for` is never counted")
m("W09", "S3b R2-w7review2b-4", "lib", r'i\s+will\s+go\s+with"', r'i\s+willX\s+go\s+with"', "the form `I will go with` is never counted")
m("W10", "S3b R2-w7review2b-4", "lib", r"we['\u2019]re\s+going\s+with", r"weX['\u2019]re\s+going\s+with", "the form `we're going with` is never counted")
m("W11", "S3b R2-w7review2b-4", "lib", r"\b(?:i['\u2019]ll", r"\b(?:i[']ll", "the curly apostrophe of `I'll go with` is not counted")
m("W12", "S3b R2-w7review2b-4", "lib", r"|i['\u2019]m\s+choosing", r"|i[']m\s+choosing", "the curly apostrophe of `I'm choosing` is not counted")
m("W13", "S3b R2-w7review2b-1", "lib", r'i\s+picked" + _NARR_PICK', r'i\s+picked"', "`I picked up the log` counts as a choice")
m("W14", "S3b R2-w7review2b-1", "lib", r'''\b(?:i['\u2019]ll\s+go\s+with" + _NARR_GO''', r'''\b(?:i['\u2019]ll\s+go\s+with"''', "`I'll go with you on that` counts as a choice")
m("W15", "S3b R2-w7review2b-1", "lib", r"(?:to|not|\w+ly)", r"(?:not|\w+ly)", "`I chose to read` counts as a choice")
m("W16", "S3b R2-w7review2b-1", "lib", r'i\s+picked" + _NARR_PICK', r'i\s+went\s+with|i\s+picked" + _NARR_PICK', "`I went with` (visit or choice, not told apart) counts again")
# HOOK-CHANGE-TRIAGE hook-message-contract: T16/T17 anchored the deleted stop_notice branch; verdict: TEST-WRONG; evidence: SID-009 M3/M4;
# action: mutants re-anchored on the S6 comment and now ADD the systemMessage back (the model expects none).
m("T16", "5.4 interactive", "stop", "            # OI-5: every interactive Stop leaves an event row, with or without a question; the event schema fixes the S6 action\n",
  "            if blocked is None and any(pv[\"code\"] in (\"V3\", \"V4\") for pv in res[\"pending\"]):\n                out = {\"systemMessage\": \"x\"}\n            # OI-5: every interactive Stop leaves an event row, with or without a question; the event schema fixes the S6 action\n",
  "interactive Stop shows a systemMessage for V3 and V4 again")
m("T17", "5.4 interactive", "stop", "            # OI-5: every interactive Stop leaves an event row, with or without a question; the event schema fixes the S6 action\n",
  "            if blocked is None and res[\"pending\"]:\n                out = {\"systemMessage\": \"x\"}\n            # OI-5: every interactive Stop leaves an event row, with or without a question; the event schema fixes the S6 action\n",
  "interactive Stop shows a systemMessage for any pending violation (S5, S3b too)")
m("T18", "5.4 interactive", "stop", '            for pv in res["pending"]:\n                if blocked is not None and pv is blocked:', '            for pv in []:\n                if blocked is not None and pv is blocked:',
  "interactive Stop writes no violation events (the per-violation allow events are gone)")
m("T19", "5.4 block-output", "stop", '**kw)\n            out = {"decision": "block", "reason": L.stop_reason(v)}',
  '**kw)\n            out = {"decision": "block", "reason": L.stop_reason(v), "systemMessage": "x"}', "headless block with a user copy (HOOK-CHANGE-TRIAGE verdict: TEST-WRONG: STOP_SYSTEM_BLOCK removed)")
m("T32", "5.4 block-output", "stop", '**kw)\n                out = {"decision": "block", "reason": L.stop_reason(v)}',
  '**kw)\n                out = {"decision": "block", "reason": L.stop_reason(v), "systemMessage": "x"}', "interactive block with a user copy (HOOK-CHANGE-TRIAGE verdict: TEST-WRONG: STOP_SYSTEM_BLOCK removed)")
m("T20", "5.4 block-event", "stop", "tier=v[\"tier\"], matched_features=f2, block_n=res[\"block_n\"], outcome=_outcome(v),\n                   key=None if v[\"code\"] == \"S3b\" else v[\"key\"], **kw)\n            out = {",
  "tier=v[\"tier\"], matched_features=f2, outcome=_outcome(v),\n                   key=None if v[\"code\"] == \"S3b\" else v[\"key\"], **kw)\n            out = {", "block event without block_n")
m("T21", "5.4 cap-event", "stop", "                _event(L, root, sid, L.violation_stage(v), \"allow\", res[\"released_by\"], True,", "                _event(L, root, sid, L.violation_stage(v), \"allow\", \"none\", True,", "cap or chain event reports released_by none")
m("T22", "5.4 S3b-event", "stop", '    return f, {"decision_records": res["stored"]}', '    return f, {}',
  "S3b block event without decision_records")
m("T23", "10 fail-open", "stop", '        hook_error(NAME, e, payload, "open")\n\n\ndef _code_features', '        hook_error(NAME, e, payload, "closed")\n\n\ndef _code_features', "catch-all fails closed")
m("T24", "10 fail-open", "stop", "        except L.LockError:\n            _event(L, root, sid, \"S3\", \"allow\", \"error\", headless, subagent, started, outcome=\"lock-failed\")      # OPT-G34\n            if vwarn:", "        except L.LockError:\n            pass\n            if vwarn:", "lock failure falls through")
# HOOK-CHANGE-TRIAGE hook-message-contract: the anchor now ends in _note(STATE_INVALID_MESSAGE) (SID-009 M3/M4, stdout print removed); earlier stop-gate.py wrapped STATE_INVALID_MESSAGE in system_cap; failure was "old text occurs 0 times"; verdict: TEST-WRONG; evidence: SID-009 M3 (200 B cap), stop-gate.py:162; action: anchor updated.
m("T25", "7.2 invalid-state", "stop", 'if status == "invalid":\n            _error_event(L, root, sid, headless, subagent, started, "state-invalid")\n            record_hook_error(NAME, ValueError("state file invalid, not overwritten"), payload, "note")\n            _note(STATE_INVALID_MESSAGE)\n            _quarantine_state(L, root, sid)\n            sys.exit(0)',
  'if False:\n            sys.exit(0)', "invalid state not detected before the lock")
m("T26", "7.5 transcript", "stop", "            try:\n                entries, truncated = L.read_tail(tp)\n                tr_ok = True\n            except OSError:\n                tr_ok = False",
  "            try:\n                entries, truncated = L.read_tail(tp)\n                tr_ok = True\n            except OSError:\n                raise", "unreadable transcript crashes the hook (fail-open by catch-all, EQUIV in outcome)")
m("T27", "7.5 subagents", "stop", "            except OSError:\n                sub = None                    # fail open: subagent transcripts stay unread this Stop (K31)", "            except OSError:\n                raise", "subagent read failure crashes the hook (EQUIV in outcome: catch-all allows)")
m("T28", "7.5 subagents", "stop", "sub = L.read_subagents(tp, peek[\"scope\"].get(\"sub_offsets\") or {}, L.project_dir())", "sub = None", "subagent transcripts never read")
m("T29", "7.5 last-message", "stop", 'last_message = last_message if isinstance(last_message, str) else ""', 'last_message = ""', "final message ignored (S5 reads the payload)")
m("T30", "7.5 transcript", "stop", "        tp = payload.get(\"transcript_path\")\n        if isinstance(tp, str) and tp:", "        tp = payload.get(\"transcript_path\")\n        if False:", "transcript path ignored")
m("T31", "7.5 marker", "stop", 'peek["scope"]["marker"], root, sid', 'None, root, sid', "marker not used (the whole tail is the scope every Stop)")

# ---- conduct hook (conduct items, 7.4 lessons) -------------------------------------------------------------------------------------------------
m("N01", "K31 lessons-limit", "conduct", "LESSONS_MAX = 3000", "LESSONS_MAX = 3001", "lessons block limit up")
m("N02", "K31 lessons-limit", "conduct", "LESSONS_MAX = 3000", "LESSONS_MAX = 2999", "lessons block limit down")
m("N03", "K31 entry-limit", "conduct", "ENTRY_MAX = 200", "ENTRY_MAX = 201", "entry limit up")
m("N04", "K31 entry-limit", "conduct", "ENTRY_MAX = 200", "ENTRY_MAX = 199", "entry limit down")
m("N05", "K31 lesson-count", "conduct", "LESSON_N = 10", "LESSON_N = 11", "lesson count up")
m("N06", "K31 lesson-count", "conduct", "LESSON_N = 10", "LESSON_N = 9", "lesson count down")
m("N07", "K31 trigger-count", "conduct", "TRIGGER_N = 10", "TRIGGER_N = 11", "trigger count up")
m("N08", "K31 trigger-count", "conduct", "TRIGGER_N = 10", "TRIGGER_N = 9", "trigger count down")
m("N09", "K31 header", "conduct", "    if lessons:                                   # no header without an entry (K31)", "    if True:                                   # no header without an entry (K31)",
  "LESSONS header printed without a lesson")
m("N10", "K31 order", "conduct", "[-LESSON_N:][::-1]", "[-LESSON_N:]", "lessons oldest first")
m("N11", "K31 order", "conduct", "[-TRIGGER_N:][::-1]", "[-TRIGGER_N:]", "triggers oldest first")
m("N12", "K31 order", "conduct", "[-LESSON_N:][::-1]", "[:LESSON_N][::-1]", "first ten lessons instead of the last ten")
m("N13", "7.4 triggers", "conduct", '                and not d.get("superseded_by")][-TRIGGER_N:]', '                ][-TRIGGER_N:]', "superseded decisions keep an open trigger")
m("N14", "K32 dedup", "conduct", "        if key in last:\n            order.remove(key)\n", "", "ledger rows not de-duplicated per (session, id)")
m("N15", "K32 dedup", "conduct", 'key = (str(row.get("session_id")), d["id"])', 'key = (None, d["id"])', "dedup ignores the session id")
m("N16", "K32 supersedes", "conduct", "            if isinstance(o, str) and o != d[\"id\"]:\n                gone.setdefault((key[0], o), d[\"id\"])", "            pass", "supersedes of a row ignored")
m("N17", "K32 supersedes K39", "conduct", "        elif k in gone:", "        elif False:", "replaced ids keep their trigger")
m("N39", "K39", "conduct", "        elif sb:\n            d = dict(d, superseded_by=None)", "        elif False:\n            d = dict(d, superseded_by=None)",
  "a trigger is closed by a successor that was never recorded (A08)")
m("N40", "K39", "conduct", "(k[0], sb) in last and (k[0], sb) not in gone", "(k[0], sb) not in gone", "successor existence not required (A08)")
m("N18", "7.7 conduct-text", "conduct", "text = full if headless else (sub if is_subagent else short)", "text = full", "everything gets the full text")
m("N19", "7.7 conduct-text", "conduct", "text = full if headless else (sub if is_subagent else short)", "text = full if headless else short", "SubagentStart (interactive) gets the short text, not the subagent text")
m("N20", "7.7 conduct-text", "conduct", "text = full if headless else (sub if is_subagent else short)", "text = short", "everything gets the short text")
m("N21", "7.7 session-id", "conduct", 'text += "\\nsession_id: " + (sid or "unavailable")', 'text += ""', "no session_id line")
m("N22", "7.7 session-id", "conduct", 'sid = L.effective_session_id(payload) if L.valid_session_id(payload.get("session_id")) else None', 'sid = L.effective_session_id(payload)',
  "a-<agent_id> fallback printed as the session id (A13/R2b area)")
m("N23", "R2 kill-switch", "conduct", "        if not L.OPTION_PIPELINE_ENABLED:\n            sys.exit(0)\n", "", "conduct hook ignores the kill switch (A07 area)")
m("N24", "R1 bypass", "conduct", '        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":\n            sys.exit(0)\n', "", "conduct hook ignores the bypass (A07 area)")
m("N25", "7.7 events", "conduct", 'EVENTS = ("SessionStart", "SubagentStart")', 'EVENTS = ("SessionStart",)', "SubagentStart not injected")
m("N26", "10 fail-open", "conduct", "        except Exception as e:\n            rec = record_hook_error(NAME, e, payload, \"open\")", "        except Exception as e:\n            raise", "ledger read failure crashes the hook (caught by the catch-all)")
m("N27", "K31 tail", "conduct", "LEDGER_TAIL_BYTES = 524288", "LEDGER_TAIL_BYTES = 64", "ledger tail far too small")
m("N28", "K31 lessons-limit", "conduct", "    return text if len(text) <= LESSONS_MAX else text[:LESSONS_MAX - 3] + \"...\"", "    return text", "lessons block not truncated")
m("N29", "K31 entry-limit", "conduct", "    return text if len(text) <= ENTRY_MAX else text[:ENTRY_MAX - 3] + \"...\"", "    return text", "entries not truncated")

# ---- ledger reader (7.4, K32) ------------------------------------------------------------------------------------------------------------------
m("L01", "K32 effective", "lib", "        if key in last:\n            order.remove(key)\n        order.append(key)\n        last[key] = r", "        order.append(key)\n        last[key] = r", "effective_ledger keeps the earlier position of a revised id (duplicates)")
m("L02", "K32 effective", "lib", "            if isinstance(o, str) and o != key[1]:\n                gone.add((key[0], o))", "            pass", "effective_ledger ignores supersedes")
m("L03", "K32 effective", "lib", "        if isinstance(sb, str) and sb != key[1] and (key[0], sb) in last and (key[0], sb) not in gone:\n            continue", "        pass", "effective_ledger ignores superseded_by")
m("L04", "K32 effective", "lib", "(key[0], sb) in last and (key[0], sb) not in gone:", "(key[0], sb) in last:", "a replacement that is itself gone still hides its predecessor")
m("L05", "K32 effective", "lib", "key = (str(r.get(\"session_id\")), d[\"id\"])\n        if key in last:", "key = (None, d[\"id\"])\n        if key in last:", "effective_ledger dedups across sessions")

# ---- defects found by this self-check (the mutant restores the defective code) -----------------------------------
m("V70", "K8 semantic", "lib", 'not {"feasibility", "reversibility-blast", "intent-scope"} <= set(dirs)',
  'set(dirs) < {"feasibility", "reversibility-blast", "intent-scope"}', "T2 direction check back to the proper-subset form (defect SC-1)")


# ---- decided ambiguities (DR-A01..DR-A14, K35..K41) --------------------------------------------------------------
# OP-1b: X01 (lineage-less deny text that names the session cap) is removed: the text no longer exists, there is no session cap.
m("X02", "K35", "lib", 'res.update(violation=viols[0], released_by="cap", block_n=state["stop_keys"].get(_vkey(viols[0]), 0))',
  'res.update(violation=viols[0], released_by="cap", block_n=0)', "a capped Stop key reports block_n 0 (A02)")
m("X03", "K36", "lib", '+ max(sum(len(PROSE_RE.findall(t)) for t in _rm), sum(len(PROSE_RE.findall(t)) for t in sub["texts"])))',
  '+ sum(len(PROSE_RE.findall(t)) for t in _rm) + sum(len(PROSE_RE.findall(t)) for t in sub["texts"]))',
  "a returned text counts twice in the S3b prose trigger (A03)")
m("X04", "K35", "lib", "            new_blocks.append(b)\n            if b[\"correction\"]:", "            new_blocks.append(b)\n            if b[\"correction\"] and prior is None:",
  "S4 only for a first version (A04)")
m("X05", "K35", "stop", '            for pv in res["pending"]:\n                if blocked is not None and pv is blocked:', '            for pv in res["pending"][:1]:\n                if blocked is not None and pv is blocked:',
  "interactive Stop reports only the first violation (A05)")
m("X06", "K38", "conduct", '        if os.environ.get("OPTION_PIPELINE_BYPASS") == "1":\n            sys.exit(0)', '        if False:\n            sys.exit(0)',
  "conduct text injected under the bypass env (A07)")
m("X07", "K40", "lib", 'NO_RE = re.compile(r"^(?:no|stop|hold|cancel|reject)\\b", re.I)', 'NO_RE = re.compile(r"^(?:no|stop|hold|cancel|reject)", re.I)',
  "refusal word boundary removed (A09)")
m("X08", "K38", "stop", '        headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"\n', '        headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1" or "agent_id" in payload\n',
  "a subagent Stop payload is headless without the env (A10)")
m("X09", "K36", "lib", 'RET_DECISION_RE = re.compile(r"(?<![\\w/.\\-])(?:decisions?|', 'RET_DECISION_RE = re.compile(r"(?:decisions?|', "returned-text decision words need no leading word bound (A11)")
m("X14", "K36", "lib", '(?:user\\s+)?confirmation)(?![\\w/\\-]|\\.\\w)", re.I)', '(?:user\\s+)?confirmation)", re.I)', "returned-text decision words need no trailing word bound (A11)")
m("X10", "K37", "lib", "targets += [(a[0], a[1], name) for a in nonopt]", "targets += [(a[0], a[1], name) for a in nonopt[-1:]]", "mv counts only the destination (A12)")
m("X11", "K38", "lib", '        return "a-" + aid\n    return None', '        return None\n    return None', "no fallback id for a subagent without a session id (A13)")
m("X12", "K38", "lib", 'if isinstance(aid, str) and valid_session_id("a-" + aid):', 'if isinstance(aid, str):', "an invalid agent id becomes a state key (A13)")
m("X13", "K35", "auq", 'event("allow", "bypass", outcome="bypass")', 'event("allow", "bypass", outcome="bypass", tier=tier)', "a bypass event carries the tier hint (A14)")


# ---- round 3 fixes (K42..K46) -------------------------------------------------------------------------------------
m("R01", "K42 LOCK_STALE_S", "lib", "LOCK_STALE_S = 10", "LOCK_STALE_S = 10 ** 9", "a stale lock is never broken")
m("R02", "K42", "lib", "    if -LOCK_STALE_S < age < LOCK_STALE_S or _lock_is_young(path, st):", "    if age < LOCK_STALE_S or _lock_is_young(path, st):",
  "a future-dated lock is never broken (a forged mtime keeps the backstop off)")
m("R03", "K42", "lib", "            if stat.S_ISDIR(got.st_mode):\n                os.rmdir(tmp)\n            else:\n                os.unlink(tmp)\n            return True",
  "            os.unlink(tmp)\n            return True", "a directory in the lock's place is not removed")
m("R04", "K42", "stop", "with L.locked(root, sid, on_break=_on_break):",
  "with L.locked(root, sid, on_break=None):", "the Stop hook writes no lock-broken event")
m("R05", "K42", "auq", "on_break=lambda age: event(\"allow\", \"error\", outcome=\"error:lock-broken\")", "on_break=None", "the AUQ hook writes no lock-broken event")
m("R06", "K43", "conduct", "text = full if headless else (sub if is_subagent else short)",
  "text = sub if is_subagent else (full if headless else short)", "a headless subagent gets the interactive relay text")
m("R07", "K46", "lib", "                if match(ent.name):\n                    hits += 1", "                if True:\n                    hits += 1", "the scan limit counts entries again")
m("R08", "K46", "lib", "    if not (isinstance(lineage_id, str) and LINEAGE_ID_RE.match(lineage_id)):\n        lineage_id = None",
  "    if False:\n        lineage_id = None", "an event carries an unchecked lineage id")
m("R09", "K46", "lib", "    if tier not in (\"T0\", \"T1\", \"T2\"):\n        tier = None\n    if n_options", "    if False:\n        tier = None\n    if n_options",
  "an event carries an unchecked tier")
m("R10", "K46", "lib", "key=lambda n: (_mtime(n), n), reverse=True)[:SUB_FILES_MAX]", "key=lambda n: (_mtime(n), n), reverse=False)[:SUB_FILES_MAX]",
  "the oldest subagent transcripts are read instead of the newest")
m("R11", "K46", "stop", "escalated_to_user=b[\"decision\"].get(\"escalated_to_user\") is True)", "escalated_to_user=False)", "S4 never sets escalated_to_user")
m("R12", "K46", "stop", "        if an.get(\"validator_errors\"):", "        if False:", "a validator fault stays silent")
m("R13", "K46", "stop", "        _stream.reconfigure(encoding=\"utf-8\", errors=\"replace\")", "        pass", "stdout encoding left to the platform")
m("R14", "K46", "conduct", "        _stream.reconfigure(encoding=\"utf-8\", errors=\"replace\")", "        pass", "conduct stdout encoding left to the platform")
m("R15", "K46", "auq", "        _stream.reconfigure(encoding=\"utf-8\", errors=\"replace\")", "        pass", "AUQ stdout encoding left to the platform")


# ---- round 3, executor C2: the lock covers only read, evaluate, increment and replace (design section 6, R3-A3-4) ------
_STOP_DECIDE = 'res = L.stop_decide(state, an, headless, bool(payload.get("stop_hook_active")),\n                                    bg if isinstance(bg, list) else bool(bg),'
m("Z01", "6 P6-lock-scope", "stop", _STOP_DECIDE,
  'L.read_tail(tp) if isinstance(tp, str) and tp else None\n                ' + _STOP_DECIDE,
  "the transcript tail is read again inside the lock")
m("Z02", "6 P6-lock-scope", "stop", _STOP_DECIDE,
  'L.read_subagents(tp, {}, L.project_dir()) if tr_ok else None\n                ' + _STOP_DECIDE,
  "the subagent transcripts are read inside the lock")
m("Z03", "6 P6-lock-scope", "stop", _STOP_DECIDE,
  'L.analyze_stop(last_message, entries, peek["scope"]["marker"], root, sid, L.project_dir(), transcript_ok=tr_ok, '
  'truncated=truncated, sub=sub, state=state)\n                ' + _STOP_DECIDE,
  "decision blocks are validated and pipeline_ref resolved inside the lock")
m("Z04", "6 P6-lock-scope", "auq", "r = L.auq_decide(state, lineage, cls, True, record_id is not None)",
  "r = L.auq_decide(state, lineage, cls, True, (L.find_lineage_record(root, lineage, sid) if lineage else None) is not None)",
  "the R5 pipeline record is read and validated inside the lock")

# ---- K44 round 4 (fix G): the linear deny-by-default Bash rule and the atomic lock ( ..4, ) -------------------------------------
m("G13", "K44 R4-RA-2", "gate", "    if tgt is None or tgt == \"-\":\n        cwd.stack, cwd.opt, cwd.unk = [], -1, True\n        return",
  "    if tgt is None or tgt == \"-\":\n        cwd.stack, cwd.opt, cwd.unk = [], -1, False\n        return", "`cd -` leaves a known directory")
m("G20", "K44 R4-RA-1", "gate", "        bare = \"events.jsonl\" in lc or \"ledger.jsonl\" in lc", "        bare = False",
  "the closed scope ignores a bare owned name")
m("G21", "K44 R4-RA-2", "gate", "        own_cwd = \".option-pipeline\" in str(payload.get(\"cwd\") or \"\").replace(\"\\\\\", \"/\")", "        own_cwd = False",
  "the closed scope ignores the payload working directory")
m("G22", "K44 R4-RA-1", "gate", "        if \".laiath\" in lc:", "        if False:",
  "the closed scope ignores globs aimed at .laiath")
m("G23", "K44 R4-RA-4", "lib", "                if len(cur) > 1024:", "                if len(cur) > 10 ** 9:", "the tracked cwd of a cd chain is not capped (quadratic)")
m("G24", "K42 R4-RA-4", "lib", "        return -1.0 <= d < LOCK_STALE_S", "        return False", "a live lock with a young monotonic stamp is never young")
m("G25", "K42 R4-RA-4", "lib", "        if _same_entry(got, expect):", "        if True:", "a replaced lock is deleted, not put back")
m("G26", "K42 R4-RA-4", "lib", "    if got.st_ino == own.st_ino and got.st_dev == own.st_dev:", "    if True:", "a holder releases a lock that is no longer its own")
# HOOK-CHANGE-TRIAGE 2026-12-24: TEST-WRONG: locked() now writes a local token variable (release compares it), so the G27 anchor follows the live line.
m("G27", "K42 R4-RA-4", "lib", "        os.write(fd, token)", "        pass", "the lock carries no monotonic token")
m("G28", "K42 R4-RA-4", "lib", "    if -LOCK_STALE_S < age < LOCK_STALE_S or _lock_is_young(path, st):", "    if -LOCK_STALE_S < age < LOCK_STALE_S:", "the break ignores the monotonic stamp")
m("G29", "K42 R4-RA-4", "lib", "        os.rename(path, tmp)\n    except OSError:\n        return False", "        os.unlink(path)\n        tmp = path\n    except OSError:\n        return False",
  "the lock is removed by path, not moved aside atomically")
m("G30", "K42 R4-RA-4", "lib", "        fd = os.open(brk, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)", "        fd = os.open(brk, os.O_CREAT | os.O_WRONLY, 0o644)",
  "breakers do not exclude each other")
m("G31", "K42 R4-RA-4", "lib", "        again = _stale_age(path)\n        if again is None or not _take_aside(path, again[0]):", "        again = first\n        if again is None or not _take_aside(path, again[0]):",
  "the stale entry is not re-examined under the breaker mutex")
# ---- round 4 fix D: the linear-parser clause of K46 (R3-A2-7) and the step-bound test --------------------------------
m("D70", "K34 K46", "lib", "            if direct:\n                lit.append(direct)\n",
  "            if direct:\n                lit.append(direct)\n                for _seen in lit:\n                    pass\n",
  "every write call re-scans the earlier results (quadratic parser; killed by the line-event step bound)")
# ---- round 5 fix G2: charged glob matching, operands after --, substitutions, glob removal, case, hint, shell scripts, ancestors (K44 R5-SA-1..6) ----
m("G32", "K44 R5-SA-1", "gate", "            if body[k] <= ch <= body[k + 2]:", "            if body[k] == ch or body[k + 2] == ch:",
  "a bracket range is compared by its two ends only")
m("G36", "K44 R5-SA-5", "gate", "    t = str(text).replace(\"\\\\\", \"/\").lower()      # R5-SA-5", "    t = str(text).replace(\"\\\\\", \"/\")      # R5-SA-5",
  "the write and edit predicate does not fold case")
m("G42", "K44 R5-SA-4", "gate", "            if a.endswith(\"regex\") or any(_gmatch(pat, smp) for smp in OWNED_SAMPLES):", "            if True:",
  "a `find -name` that cannot match an owned entry still counts as a hit")

# ---- round 6 fix G3: one global budget and deadline, overflow policy, abbreviations, awk, systemMessage, closed scope (K44 R6-TA-1..10) ----
def g3(i, rules, old, new, why):
    m("G%d" % i, rules, "gate", old, new, why)


g3(44, "K44 R6-TA-1 P7.7-budget", "    if _STEPS[0] > _LIMIT[0] or time.monotonic() > _DEADLINE[0]:", "    if _STEPS[0] > _LIMIT[0]:",
   "the charge point ignores the deadline")
g3(45, "K44 R6-TA-1 P7.7-budget", "            if self.steps + _STEPS[0] > lim or time.monotonic() > dl:", "            if self.steps + _STEPS[0] > lim:",
   "the scanner loop ignores the deadline")
g3(46, "K44 R6-TA-1 P7.7-budget", "(_HOOK_START[0] if _HOOK_START[0] is not None else time.monotonic()) + (DEADLINE_S", "time.monotonic() + (DEADLINE_S",
   "the deadline counts from the start of the analysis, not of the hook")
g3(47, "K44 R6-TA-1 P7.7-budget", "    _HOOK_START[0] = _T0                                  # the analysis", "    _HOOK_START[0] = None                                  # the analysis",
   "the hook does not start the clock at process start")
g3(48, "K44 R6-TA-1 P7.7-budget", "        _DEADLINE[0] = float(\"inf\")\n        _LITERAL[0] = False\n\n\ndef _opt_bash_violation", "        _LITERAL[0] = False\n\n\ndef _opt_bash_violation",
   "the deadline stays armed after the analysis")
g3(60, "K44 R6-TA-9", "        if \".laiath\" in cwdl:  ", "        if False and \".laiath\" in cwdl:  ",
   "the closed scope ignores a wildcard in a directory under .laiath")
g3(61, "K44 R6-TA-9", "        if wild_base and (lc.strip()", "        if False and (lc.strip()",
   "the closed scope ignores a wildcard base with a wildcard child")
g3(62, "K44 R6-TA-9", "        if \"cd\" in lc and (\"$\" in lc or \"`\" in lc or \"~\" in lc) and", "        if False and (\"$\" in lc or \"`\" in lc or \"~\" in lc) and",
   "the closed scope ignores an unresolved cd with a wildcard word")
g3(65, "K44 R6-TA-1 P7.7-linear", "            if feed and (pid, ckey) not in done:", "            if feed:",
   "the stdin-shell pass judges the same feed again for every shell of the pipeline")
g3(66, "K44 R6-TA-1 P7.7-linear", "                if (body, ckey) in done:\n                    continue", "                if False:\n                    continue",
   "the stdin-shell pass judges the same heredoc body again for every shell")
g3(67, "K44 R6-TA-1 P7.7-budget", "            for at in range(lo, hi):\n                _tick(1)\n                bodies.setdefault", "            for at in range(lo, hi):\n                bodies.setdefault",
   "the heredoc index loop is not charged")

m('U01', 'R1-rework-3 C9 supply-shape', 'lib',
  'return sum(1 for x in labs if FREE_START_RE.match(x)) == 1',
  'return sum(1 for x in labs if FREE_START_RE.match(x)) >= 1',
  'a menu with two supply labels is a supply shape')
m('U02', 'R1-rework-3 C9 record-alternatives', 'lib',
  'for a in alts if not (isinstance(a, dict) and a.get("id") == ASK_USER_ALT_ID)) <= 1',
  'for a in alts if not (isinstance(a, dict) and a.get("id") == ASK_USER_ALT_ID)) <= 2',
  'a class-U record may list two runnable alternatives')
m('U03', 'R1-rework-3 C9 medium', 'lib',
  'or (medium == "auq" and not supply_shape',
  'or (medium != "auq" and not supply_shape',
  'the label shape is checked for a prose question and not for a menu')
m('U04', 'R1-rework-3 C10 exit', 'lib',
  'or code == 0:',
  'or False:',
  'a probe that exited 0 counts as a failed access probe')
m('U05', 'R1-rework-3 C10 freshness', 'lib',
  'now - at > ACCESS_PROBE_MAX_AGE_S',
  'now - at > ACCESS_PROBE_MAX_AGE_S * 1000',
  'a stale probe is accepted')
m('U06', 'R1-rework-3 C10 target', 'lib',
  'if path.endswith(".git"):',
  'if False:',
  'the .git suffix of the target path is kept when the question is matched')
m('U07', 'R1-rework-24 recommended', 'lib',
  'if why is None and medium == "auq" and any(RECOMMENDED_RE',
  'if why is None and any(RECOMMENDED_RE',
  'a prose question is denied for a recommended label')
m('U08', 'R1-rework-16 V4 recorded-for', 'lib',
  'if d.get("recorded_for") or (isinstance(d.get("chosen_files"), int) and d["chosen_files"] > 0):',
  'if (isinstance(d.get("chosen_files"), int) and d["chosen_files"] > 0):',
  'a record written for a subagent is window-checked')
m('U09', 'R1-rework-16 V4 chosen-files', 'lib',
  'if d.get("recorded_for") or (isinstance(d.get("chosen_files"), int) and d["chosen_files"] > 0):',
  'if d.get("recorded_for"):',
  'a record that names its files is window-checked')
m('U10', 'R1-rework-17 V4 marker-lost', 'lib',
  'if cli_t0 and "marker_lost" not in out["features"]:',
  'if cli_t0:',
  'a lost scope marker no longer skips the V4 check')
m('U11', 'R1-rework-16 V4 subagent-files', 'lib',
  '(set(scope_s) | scope_b) - sub_own)',
  '(set(scope_s) | scope_b))',
  'subagent files are charged to a main record (no record call in the transcript)')
m('U12', 'R1-rework-16 V4 subagent-files', 'lib',
  'set(bash_touched(window, base))) - sub_own)',
  'set(bash_touched(window, base))))',
  'subagent files are charged to a main record (record call in the transcript)')
m('U13', 'R1-rework-15 V4 answered', 'lib',
  'not d.get("resolved_by"):',
  'True:',
  'a user-answered row is checked as a command T0 record')
m('U14', 'R1-rework-15 post-answer', 'auq',
  'if len(ids) != 1 or not answer:',
  'if len(ids) < 1 or not answer:',
  'a question that cites two ids records an answer')
m('U15', 'R1-rework-15 post-answer', 'auq',
  'labels=labels)',
  'labels=None)',
  'the option labels never reach the answer function')
m('U16', 'R1-rework-15 post-answer', 'lib',
  'answer not in [str(x).strip() for x in labels]',
  'answer in [str(x).strip() for x in labels]',
  'a class-U label answer is replaced and free text is stored')
m('U17', '7.4 triggers resolved_by', 'conduct',
  '                and not isinstance(d.get("resolved_by"), str)      # R1-r6-2: a string `resolved_by` (the user answered) closes the trigger, the audit\'s rule\n',
  '',
  'a user-answered record keeps an open trigger')
